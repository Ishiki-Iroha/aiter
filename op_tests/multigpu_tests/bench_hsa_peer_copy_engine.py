# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Screen explicit ROCr SDMA-engine peer copies for Stage1 values transport."""

from __future__ import annotations

import argparse
import ctypes
import statistics
import time

import torch
import torch.distributed as dist

from aiter.dist.device_communicators.vmm_allocator import load_hip_runtime
from aiter.dist.parallel_state import get_tp_group
from op_tests.multigpu_tests.bench_flydsl_moe_tp_gemm1_ag import (
    all_gather,
    build_tile_source_masks,
    build_tile_source_schedule,
    capture_graph,
    cleanup_distributed,
    make_local_inputs,
    make_w1,
    prepare_stage1_metadata,
    quantize,
    read_rank_data_ptrs,
    reorder_metadata_by_ready_stage,
    run_stage1_compute,
    signed_i32,
    setup_distributed,
)


class HsaAgent(ctypes.Structure):
    _fields_ = [("handle", ctypes.c_uint64)]


class HsaSignal(ctypes.Structure):
    _fields_ = [("handle", ctypes.c_uint64)]


class HsaPeerCopy:
    """Issue a set of peer pulls on explicitly selected SDMA engines."""

    _AGENT_INFO_DEVICE = 17
    _AMD_AGENT_INFO_BDFID = 0xA006
    _AMD_AGENT_INFO_DOMAIN = 0xA00F
    _DEVICE_TYPE_GPU = 1
    _SIGNAL_CONDITION_EQ = 0
    _WAIT_STATE_BLOCKED = 0
    _INFINITE = (1 << 64) - 1

    def __init__(
        self,
        rank_bdfs: tuple[tuple[int, int], ...],
        local_rank: int,
        peer_copies: tuple[tuple[tuple[int, ...], int, int], ...],
        source_order: tuple[int, ...],
    ):
        self.lib = ctypes.CDLL("libhsa-runtime64.so")
        self._configure_abi()
        self._check(self.lib.hsa_init(), "hsa_init")
        self.initialized = True
        self.signal = HsaSignal()
        self.staged_signals = []
        self.staged_final_signal = HsaSignal()
        try:
            agents = self._enumerate_gpu_agents()
            missing = [bdf for bdf in rank_bdfs if bdf not in agents]
            if missing:
                raise RuntimeError(f"HSA agents missing for rank BDFs {missing}")
            self.rank_agents = tuple(agents[bdf] for bdf in rank_bdfs)
            self.local_agent = self.rank_agents[local_rank]
            self.peer_copies = peer_copies
            self.sources = tuple(source_order)
            self.available_masks = {}
            self.preferred_masks = {}
            self.engines = {}
            for source in self.sources:
                available = ctypes.c_uint32()
                preferred = ctypes.c_uint32()
                self._check(
                    self.lib.hsa_amd_memory_copy_engine_status(
                        self.local_agent,
                        self.rank_agents[source],
                        ctypes.byref(available),
                    ),
                    f"copy_engine_status source={source}",
                )
                self._check(
                    self.lib.hsa_amd_memory_get_preferred_copy_engine(
                        self.local_agent,
                        self.rank_agents[source],
                        ctypes.byref(preferred),
                    ),
                    f"get_preferred_copy_engine source={source}",
                )
                available_mask = int(available.value)
                preferred_mask = int(preferred.value) & available_mask
                candidates = preferred_mask or available_mask
                if not candidates:
                    raise RuntimeError(f"no SDMA engine for source {source}")
                engine = candidates & -candidates
                self.available_masks[source] = available_mask
                self.preferred_masks[source] = preferred_mask
                self.engines[source] = engine
            self._check(
                self.lib.hsa_signal_create(
                    ctypes.c_int64(len(self.sources) * len(self.peer_copies)),
                    ctypes.c_uint32(0),
                    None,
                    ctypes.byref(self.signal),
                ),
                "hsa_signal_create",
            )
        except Exception:
            self.close()
            raise

    def _configure_abi(self):
        self.lib.hsa_init.argtypes = []
        self.lib.hsa_init.restype = ctypes.c_uint32
        self.lib.hsa_shut_down.argtypes = []
        self.lib.hsa_shut_down.restype = ctypes.c_uint32
        self.lib.hsa_agent_get_info.argtypes = [
            HsaAgent,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        self.lib.hsa_agent_get_info.restype = ctypes.c_uint32
        self._agent_callback_type = ctypes.CFUNCTYPE(
            ctypes.c_uint32, HsaAgent, ctypes.c_void_p
        )
        self.lib.hsa_iterate_agents.argtypes = [
            self._agent_callback_type,
            ctypes.c_void_p,
        ]
        self.lib.hsa_iterate_agents.restype = ctypes.c_uint32
        self.lib.hsa_signal_create.argtypes = [
            ctypes.c_int64,
            ctypes.c_uint32,
            ctypes.POINTER(HsaAgent),
            ctypes.POINTER(HsaSignal),
        ]
        self.lib.hsa_signal_create.restype = ctypes.c_uint32
        self.lib.hsa_signal_destroy.argtypes = [HsaSignal]
        self.lib.hsa_signal_destroy.restype = ctypes.c_uint32
        self.lib.hsa_signal_store_relaxed.argtypes = [HsaSignal, ctypes.c_int64]
        self.lib.hsa_signal_store_relaxed.restype = None
        self.lib.hsa_signal_wait_scacquire.argtypes = [
            HsaSignal,
            ctypes.c_int,
            ctypes.c_int64,
            ctypes.c_uint64,
            ctypes.c_int,
        ]
        self.lib.hsa_signal_wait_scacquire.restype = ctypes.c_int64
        self.lib.hsa_amd_memory_copy_engine_status.argtypes = [
            HsaAgent,
            HsaAgent,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        self.lib.hsa_amd_memory_copy_engine_status.restype = ctypes.c_uint32
        self.lib.hsa_amd_memory_get_preferred_copy_engine.argtypes = [
            HsaAgent,
            HsaAgent,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        self.lib.hsa_amd_memory_get_preferred_copy_engine.restype = (
            ctypes.c_uint32
        )
        self.lib.hsa_amd_memory_async_copy_on_engine.argtypes = [
            ctypes.c_void_p,
            HsaAgent,
            ctypes.c_void_p,
            HsaAgent,
            ctypes.c_size_t,
            ctypes.c_uint32,
            ctypes.POINTER(HsaSignal),
            HsaSignal,
            ctypes.c_int,
            ctypes.c_bool,
        ]
        self.lib.hsa_amd_memory_async_copy_on_engine.restype = ctypes.c_uint32

    @staticmethod
    def _check(status: int, operation: str):
        if int(status) != 0:
            raise RuntimeError(f"{operation} failed with HSA status {status}")

    def _enumerate_gpu_agents(self) -> dict[tuple[int, int], HsaAgent]:
        agents = {}

        def callback(agent, _data):
            device_type = ctypes.c_uint32()
            status = self.lib.hsa_agent_get_info(
                agent,
                self._AGENT_INFO_DEVICE,
                ctypes.byref(device_type),
            )
            if status or device_type.value != self._DEVICE_TYPE_GPU:
                return status
            bdf = ctypes.c_uint32()
            domain = ctypes.c_uint32()
            status = self.lib.hsa_agent_get_info(
                agent,
                self._AMD_AGENT_INFO_BDFID,
                ctypes.byref(bdf),
            )
            if status:
                return status
            status = self.lib.hsa_agent_get_info(
                agent,
                self._AMD_AGENT_INFO_DOMAIN,
                ctypes.byref(domain),
            )
            if not status:
                agents[(int(domain.value), int(bdf.value))] = agent
            return status

        callback_handle = self._agent_callback_type(callback)
        self._check(
            self.lib.hsa_iterate_agents(callback_handle, None),
            "hsa_iterate_agents",
        )
        return agents

    def start(self):
        self.lib.hsa_signal_store_relaxed(
            self.signal,
            ctypes.c_int64(len(self.sources) * len(self.peer_copies)),
        )
        for peer_ptrs, dst_ptr, bytes_per_source in self.peer_copies:
            for source in self.sources:
                self._check(
                    self.lib.hsa_amd_memory_async_copy_on_engine(
                        ctypes.c_void_p(
                            dst_ptr + source * bytes_per_source
                        ),
                        self.local_agent,
                        ctypes.c_void_p(peer_ptrs[source]),
                        self.rank_agents[source],
                        ctypes.c_size_t(bytes_per_source),
                        ctypes.c_uint32(0),
                        None,
                        self.signal,
                        ctypes.c_int(self.engines[source]),
                        ctypes.c_bool(True),
                    ),
                    f"async_copy_on_engine source={source}",
                )

    def wait(self):
        self._wait_signal(self.signal)

    def _wait_signal(self, signal: HsaSignal):
        while True:
            value = self.lib.hsa_signal_wait_scacquire(
                signal,
                self._SIGNAL_CONDITION_EQ,
                ctypes.c_int64(0),
                ctypes.c_uint64(self._INFINITE),
                self._WAIT_STATE_BLOCKED,
            )
            if value == 0:
                return
            if value < 0:
                raise RuntimeError(f"asynchronous HSA copy failed with {value}")

    def copy_and_wait(self):
        self.start()
        self.wait()

    def configure_staged(
        self,
        peer_copies: tuple[tuple[tuple[int, ...], int, int], ...],
        chunks: int,
        source_count: int,
        ready_ptr: int,
        ready_values_ptr: int,
    ):
        if self.staged_signals:
            raise RuntimeError("staged HSA transport is already configured")
        self.staged_peer_copies = peer_copies
        self.staged_chunks = chunks
        self.staged_source_count = source_count
        self.staged_ready_ptr = ready_ptr
        self.staged_ready_values_ptr = ready_values_ptr
        completion_count = len(self.sources) * len(peer_copies)
        for chunk in range(chunks):
            signal = HsaSignal()
            self._check(
                self.lib.hsa_signal_create(
                    ctypes.c_int64(completion_count),
                    ctypes.c_uint32(0),
                    None,
                    ctypes.byref(signal),
                ),
                f"hsa_signal_create staged chunk={chunk}",
            )
            self.staged_signals.append(signal)
        self._check(
            self.lib.hsa_signal_create(
                ctypes.c_int64(chunks),
                ctypes.c_uint32(0),
                None,
                ctypes.byref(self.staged_final_signal),
            ),
            "hsa_signal_create staged final",
        )

    def start_staged(self):
        if not self.staged_signals:
            raise RuntimeError("staged HSA transport is not configured")
        self.lib.hsa_signal_store_relaxed(
            self.staged_final_signal, ctypes.c_int64(self.staged_chunks)
        )
        completion_count = len(self.sources) * len(self.staged_peer_copies)
        for signal in self.staged_signals:
            self.lib.hsa_signal_store_relaxed(
                signal, ctypes.c_int64(completion_count)
            )
        for chunk, signal in enumerate(self.staged_signals):
            for peer_ptrs, dst_ptr, bytes_per_source in self.staged_peer_copies:
                if bytes_per_source % self.staged_chunks:
                    raise ValueError("staged chunks must divide each payload")
                chunk_bytes = bytes_per_source // self.staged_chunks
                for source in self.sources:
                    self._check(
                        self.lib.hsa_amd_memory_async_copy_on_engine(
                            ctypes.c_void_p(
                                dst_ptr
                                + (chunk * self.staged_source_count + source)
                                * chunk_bytes
                            ),
                            self.local_agent,
                            ctypes.c_void_p(
                                peer_ptrs[source] + chunk * chunk_bytes
                            ),
                            self.rank_agents[source],
                            ctypes.c_size_t(chunk_bytes),
                            ctypes.c_uint32(0),
                            None,
                            signal,
                            ctypes.c_int(self.engines[source]),
                            ctypes.c_bool(True),
                        ),
                        f"staged copy source={source} chunk={chunk}",
                    )
            dependency = (HsaSignal * 1)(signal)
            publish_engine = self.engines[self.sources[0]]
            self._check(
                self.lib.hsa_amd_memory_async_copy_on_engine(
                    ctypes.c_void_p(self.staged_ready_ptr),
                    self.local_agent,
                    ctypes.c_void_p(self.staged_ready_values_ptr + chunk * 4),
                    self.local_agent,
                    ctypes.c_size_t(4),
                    ctypes.c_uint32(1),
                    dependency,
                    self.staged_final_signal,
                    ctypes.c_int(publish_engine),
                    ctypes.c_bool(True),
                ),
                f"staged ready publish chunk={chunk}",
            )

    def wait_staged(self):
        self._wait_signal(self.staged_final_signal)

    def close(self):
        for signal in getattr(self, "staged_signals", ()):
            if signal.handle:
                self._check(
                    self.lib.hsa_signal_destroy(signal),
                    "hsa_signal_destroy staged",
                )
                signal.handle = 0
        staged_final = getattr(self, "staged_final_signal", HsaSignal())
        if staged_final.handle:
            self._check(
                self.lib.hsa_signal_destroy(staged_final),
                "hsa_signal_destroy staged final",
            )
            staged_final.handle = 0
        signal = getattr(self, "signal", HsaSignal())
        if signal.handle:
            self._check(self.lib.hsa_signal_destroy(signal), "hsa_signal_destroy")
            signal.handle = 0
        if getattr(self, "initialized", False):
            self._check(self.lib.hsa_shut_down(), "hsa_shut_down")
            self.initialized = False


def hip_device_bdf(hip, device: int) -> tuple[int, int]:
    hip.hipDeviceGetPCIBusId.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_int,
    ]
    hip.hipDeviceGetPCIBusId.restype = ctypes.c_int
    text = ctypes.create_string_buffer(64)
    status = hip.hipDeviceGetPCIBusId(text, len(text), device)
    if status:
        raise RuntimeError(f"hipDeviceGetPCIBusId failed with {status}")
    domain_text, bus_text, device_function = text.value.decode().split(":")
    device_text, function_text = device_function.split(".")
    bdf = (
        int(bus_text, 16) << 8
        | int(device_text, 16) << 3
        | int(function_text, 16)
    )
    return int(domain_text, 16), bdf


def gather_rank_bdfs(hip, local_rank: int, group, world: int):
    domain, bdf = hip_device_bdf(hip, local_rank)
    local = torch.tensor([domain, bdf], dtype=torch.int64, device="cuda")
    gathered = torch.empty(world * 2, dtype=torch.int64, device="cuda")
    dist.all_gather_into_tensor(gathered, local, group=group)
    values = gathered.cpu().tolist()
    return tuple(
        (int(values[2 * rank]), int(values[2 * rank + 1]))
        for rank in range(world)
    )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tp-size", type=int, default=8)
    parser.add_argument("--tokens", type=int, default=32768)
    parser.add_argument("--hidden", type=int, default=7168)
    parser.add_argument("--inter-dim", type=int, default=384)
    parser.add_argument("--experts", type=int, default=384)
    parser.add_argument("--topk", type=int, default=6)
    parser.add_argument("--tile-m", type=int, default=64)
    parser.add_argument("--tile-n", type=int, default=192)
    parser.add_argument("--tile-k", type=int, default=256)
    parser.add_argument("--gemm1-persist-m", type=int, default=1)
    parser.add_argument("--gemm-waves-per-eu", type=int, default=1)
    parser.add_argument("--ready-queue-workers", type=int, default=128)
    parser.add_argument("--p2p-chunks-per-source", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20260813)
    parser.add_argument("--with-gemm", action="store_true")
    parser.add_argument("--staged-ready", action="store_true")
    parser.add_argument("--staged-graph-replays", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()
    if args.tp_size <= 1 or args.tokens % args.tp_size:
        parser.error("tokens must divide tp-size > 1")
    if args.hidden <= 0 or args.rounds <= 0 or args.iterations <= 0:
        parser.error("hidden, rounds, and iterations must be positive")
    if args.hidden % args.tile_k or args.hidden % 32:
        parser.error("tile-k and MX block size must divide hidden")
    if args.staged_ready and (
        args.p2p_chunks_per_source <= 1
        or args.tp_size * args.p2p_chunks_per_source > 32
        or (args.tokens // args.tp_size) % args.p2p_chunks_per_source
    ):
        parser.error("staged-ready chunks must divide rows and fit int32 masks")
    if args.staged_graph_replays < 0:
        parser.error("staged-graph-replays must be non-negative")
    if args.staged_graph_replays and not args.staged_ready:
        parser.error("staged-graph-replays requires staged-ready")
    return args


def gather_rank_max(local_us: float, group, world: int) -> float:
    local_value = torch.tensor([local_us], dtype=torch.float64, device="cuda")
    all_values = torch.empty(world, dtype=torch.float64, device="cuda")
    dist.all_gather_into_tensor(all_values, local_value, group=group)
    return max(float(value) for value in all_values.cpu().tolist())


def time_bodies(bodies, args, device, group, world: int):
    for name, body in bodies.items():
        if name == "r":
            continue
        for _ in range(args.warmup):
            body()
    torch.cuda.synchronize(device)
    dist.barrier(group=group)
    samples = {name: [] for name in bodies}
    metric_order = tuple(bodies)
    for round_index in range(args.rounds):
        order = metric_order if round_index % 2 == 0 else metric_order[::-1]
        for name in order:
            torch.cuda.synchronize(device)
            dist.barrier(group=group)
            start = time.perf_counter_ns()
            for _ in range(args.iterations):
                bodies[name]()
            elapsed_us = (
                (time.perf_counter_ns() - start) / 1000.0 / args.iterations
            )
            samples[name].append(gather_rank_max(elapsed_us, group, world))
    return samples


def main():
    args = parse_args()
    rank, world, local_rank, device, group = setup_distributed(args.tp_size)
    transport = None
    try:
        local_rows = args.tokens // world
        hidden, topk_ids, topk_weights = make_local_inputs(
            args, rank, device
        )
        local_src, local_scale = quantize(hidden)
        global_src = all_gather(local_src.view(torch.uint8), use_custom=False)
        global_src = global_src.view(local_src.dtype)
        global_scale = all_gather(local_scale, use_custom=False)
        global_ids = all_gather(topk_ids, use_custom=False)
        global_weights = all_gather(topk_weights, use_custom=False)
        dst = torch.empty_like(global_src)
        scale_dst = torch.empty_like(global_scale)
        dst.view(torch.uint8).fill_(0xFF)
        scale_dst.view(torch.uint8).fill_(0xFF)
        dst.view(world, local_rows, args.hidden)[rank].copy_(local_src)
        scale_dst.view(world, local_rows, args.hidden // 32)[rank].copy_(
            local_scale
        )
        communicator = get_tp_group().device_communicator
        ca_comm = communicator.ca_comm if communicator is not None else None
        if ca_comm is None or ca_comm.disabled:
            raise RuntimeError("custom-AR IPC communicator is unavailable")
        ca_comm.register_input_buffer(local_src)
        ca_comm.register_input_buffer(local_scale)
        dist.barrier(group=group)
        hip = load_hip_runtime()
        value_peer_ptrs = read_rank_data_ptrs(
            hip,
            ca_comm.get_registered_input_buffer_rank_data(local_src),
            world,
        )
        scale_peer_ptrs = read_rank_data_ptrs(
            hip,
            ca_comm.get_registered_input_buffer_rank_data(local_scale),
            world,
        )
        rank_bdfs = gather_rank_bdfs(hip, local_rank, group, world)
        source_order = tuple((rank + offset) % world for offset in range(1, world))
        transport = HsaPeerCopy(
            rank_bdfs,
            rank,
            (
                (
                    value_peer_ptrs,
                    dst.data_ptr(),
                    local_src.numel() * local_src.element_size(),
                ),
                (
                    scale_peer_ptrs,
                    scale_dst.data_ptr(),
                    local_scale.numel() * local_scale.element_size(),
                ),
            ),
            source_order,
        )
        print(
            f"[HSA_ENGINE] rank={rank} "
            + " ".join(
                f"src{source}:avail=0x{transport.available_masks[source]:04x},"
                f"pref=0x{transport.preferred_masks[source]:04x},"
                f"use=0x{transport.engines[source]:04x}"
                for source in source_order
            ),
            flush=True,
        )
        torch.cuda.synchronize(device)
        dist.barrier(group=group)
        for _ in range(args.warmup):
            transport.copy_and_wait()
        dist.barrier(group=group)

        bodies = {"r": transport.copy_and_wait}
        stage1_ref = None
        outputs = {}
        if args.with_gemm:
            metadata = prepare_stage1_metadata(
                args, global_scale, global_ids, global_weights
            )
            w1, w1_scale = make_w1(args, rank, device)
            stage1_ref = run_stage1_compute(
                args, global_src, w1, w1_scale, metadata
            )
            torch.cuda.synchronize(device)
            outputs = {
                name: torch.empty_like(stage1_ref)
                for name in (
                    "g",
                    "independent",
                    "serial",
                )
            }

            def run_g(name: str):
                run_stage1_compute(
                    args,
                    global_src,
                    w1,
                    w1_scale,
                    metadata,
                    out=outputs[name],
                )

            def run_g_only():
                run_g("g")
                torch.cuda.synchronize(device)

            def run_independent():
                transport.start()
                run_g("independent")
                transport.wait()
                torch.cuda.synchronize(device)

            def run_serial():
                transport.copy_and_wait()
                run_g("serial")
                torch.cuda.synchronize(device)

            bodies.update(
                g=run_g_only,
                independent=run_independent,
                serial=run_serial,
            )

            if args.staged_ready:
                chunks = args.p2p_chunks_per_source
                rows_per_chunk = local_rows // chunks
                reordered_metadata = reorder_metadata_by_ready_stage(
                    args,
                    metadata,
                    global_scale,
                    rank=rank,
                    topk_ids=global_ids,
                )
                staged_dst = torch.empty_like(global_src)
                staged_scale_dst = torch.empty_like(global_scale)
                staged_dst.view(torch.uint8).fill_(0xFF)
                staged_scale_dst.view(torch.uint8).fill_(0xFF)
                local_value_layout = local_src.view(
                    chunks, rows_per_chunk, args.hidden
                )
                local_scale_layout = local_scale.view(
                    chunks, rows_per_chunk, args.hidden // 32
                )
                staged_value_layout = staged_dst.view(
                    chunks, world, rows_per_chunk, args.hidden
                )
                staged_scale_layout = staged_scale_dst.view(
                    chunks, world, rows_per_chunk, args.hidden // 32
                )
                staged_value_layout[:, rank].copy_(local_value_layout)
                staged_scale_layout[:, rank].copy_(local_scale_layout)

                local_ready_mask = sum(
                    1 << (rank * chunks + chunk)
                    for chunk in range(chunks)
                )
                cumulative_mask = local_ready_mask
                staged_ready_masks = []
                for chunk in range(chunks):
                    for source in source_order:
                        cumulative_mask |= 1 << (source * chunks + chunk)
                    staged_ready_masks.append(signed_i32(cumulative_mask))
                staged_ready_values = torch.tensor(
                    staged_ready_masks, dtype=torch.int32, device=device
                )
                staged_ready = torch.full(
                    (1,),
                    signed_i32(local_ready_mask),
                    dtype=torch.int32,
                    device=device,
                )
                transport.configure_staged(
                    (
                        (
                            value_peer_ptrs,
                            staged_dst.data_ptr(),
                            local_src.numel() * local_src.element_size(),
                        ),
                        (
                            scale_peer_ptrs,
                            staged_scale_dst.data_ptr(),
                            local_scale.numel() * local_scale.element_size(),
                        ),
                    ),
                    chunks,
                    world,
                    staged_ready.data_ptr(),
                    staged_ready_values.data_ptr(),
                )

                tile_source_masks = build_tile_source_masks(
                    reordered_metadata[0],
                    reordered_metadata[2].numel(),
                    tile_m=args.tile_m,
                    tokens=args.tokens,
                    tokens_per_source=local_rows,
                    source_count=world,
                    chunks_per_source=chunks,
                )
                dependency_order = tuple(
                    rank * chunks + chunk for chunk in range(chunks)
                ) + tuple(
                    source * chunks + chunk
                    for chunk in range(chunks)
                    for source in source_order
                )
                tile_schedule = build_tile_source_schedule(
                    tile_source_masks,
                    reordered_metadata[2],
                    dependency_order,
                    int(reordered_metadata[3][0].item()) // args.tile_m,
                    4,
                )
                valid_tiles = (
                    int(reordered_metadata[3][0].item()) // args.tile_m
                )
                scheduled_ids = tile_schedule.to(torch.int64)
                scheduled_valid = scheduled_ids < valid_tiles
                scheduled_masks = tile_source_masks[scheduled_ids]
                assigned = torch.zeros_like(scheduled_valid)
                stage_ids = []
                stage_counts = []
                stage_masks = []
                stage_ready_masks = [signed_i32(local_ready_mask)] + list(
                    staged_ready_masks
                )
                for stage_mask in stage_ready_masks:
                    ready_unsigned = stage_mask & 0xFFFFFFFF
                    eligible = (
                        (scheduled_masks & signed_i32(ready_unsigned))
                        == scheduled_masks
                    ) & scheduled_valid
                    stage_members = eligible & ~assigned
                    current_stage = scheduled_ids[stage_members].to(torch.int32)
                    if current_stage.numel():
                        stage_ids.append(current_stage)
                        stage_counts.append(int(current_stage.numel()))
                        stage_masks.append(stage_mask)
                    assigned |= stage_members
                if int(assigned.sum().item()) != valid_tiles:
                    raise RuntimeError("staged HSA schedule missed GEMM tiles")
                invalid_ids = scheduled_ids[~scheduled_valid].to(torch.int32)
                eligible_schedule = torch.cat((*stage_ids, invalid_ids))
                source_work_queue = torch.zeros(
                    32, dtype=torch.int32, device=device
                )
                staged_metadata = (*reordered_metadata[:4], staged_scale_dst)
                outputs.update(
                    {
                        name: torch.empty_like(stage1_ref)
                        for name in (
                            "staged_g",
                            "staged_fused",
                            "staged_serial",
                            *(
                                ("staged_graph",)
                                if args.staged_graph_replays
                                else ()
                            ),
                        )
                    }
                )

                def run_staged_g(name: str):
                    run_stage1_compute(
                        args,
                        staged_dst,
                        w1,
                        w1_scale,
                        staged_metadata,
                        source_ready=staged_ready,
                        tile_source_masks=tile_source_masks,
                        tile_schedule=eligible_schedule,
                        source_work_queue=source_work_queue,
                        chunk_major_a=True,
                        raw_chunk_major_scale=True,
                        eligible_queue=True,
                        queue_stage_counts=tuple(stage_counts),
                        queue_stage_masks=tuple(stage_masks),
                        source_work_count=valid_tiles,
                        out=outputs[name],
                    )

                def run_staged_r():
                    staged_ready.fill_(signed_i32(local_ready_mask))
                    torch.cuda.synchronize(device)
                    transport.start_staged()
                    transport.wait_staged()

                def run_staged_g_only():
                    staged_ready.fill_(signed_i32((1 << (world * chunks)) - 1))
                    run_staged_g("staged_g")
                    torch.cuda.synchronize(device)

                def run_staged_fused():
                    staged_ready.fill_(signed_i32(local_ready_mask))
                    torch.cuda.synchronize(device)
                    transport.start_staged()
                    run_staged_g("staged_fused")
                    transport.wait_staged()
                    torch.cuda.synchronize(device)

                def run_staged_serial():
                    run_staged_r()
                    run_staged_g("staged_serial")
                    torch.cuda.synchronize(device)

                run_staged_r()
                run_staged_fused()
                bodies.update(
                    staged_r=run_staged_r,
                    staged_g=run_staged_g_only,
                    staged_fused=run_staged_fused,
                    staged_serial=run_staged_serial,
                )
                if args.staged_graph_replays:
                    staged_ready.fill_(
                        signed_i32((1 << (world * chunks)) - 1)
                    )
                    torch.cuda.synchronize(device)
                    staged_graph = capture_graph(
                        lambda: run_staged_g("staged_graph"),
                        group,
                        warmup_replays=1,
                    )

                    def run_staged_graph_fused():
                        staged_ready.fill_(signed_i32(local_ready_mask))
                        torch.cuda.synchronize(device)
                        transport.start_staged()
                        staged_graph.replay()
                        transport.wait_staged()
                        torch.cuda.synchronize(device)

                    for _ in range(args.staged_graph_replays):
                        run_staged_graph_fused()
                    bodies["staged_graph_fused"] = run_staged_graph_fused
                if rank == 0:
                    print(
                        f"[HSA_STAGES] counts={stage_counts} "
                        f"masks={[hex(mask & 0xFFFFFFFF) for mask in stage_masks]}",
                        flush=True,
                    )
                    if args.staged_graph_replays:
                        print(
                            "[HSA_GRAPH_REPLAY] "
                            f"completed={args.staged_graph_replays}",
                            flush=True,
                        )

        samples = time_bodies(bodies, args, device, group, world)
        summaries = {
            name: {
                "median": statistics.median(values),
                "min": min(values),
                "max": max(values),
            }
            for name, values in samples.items()
        }

        torch.cuda.synchronize(device)
        mismatch = int(
            (
                dst.view(torch.uint8) != global_src.view(torch.uint8)
            ).sum().item()
        )
        mismatch += int(
            (
                scale_dst.view(torch.uint8)
                != global_scale.view(torch.uint8)
            ).sum().item()
        )
        if args.staged_ready:
            staged_values_logical = (
                staged_value_layout.permute(1, 0, 2, 3)
                .reshape_as(global_src)
            )
            staged_scales_logical = (
                staged_scale_layout.permute(1, 0, 2, 3)
                .reshape_as(global_scale)
            )
            mismatch += int(
                (
                    staged_values_logical.view(torch.uint8)
                    != global_src.view(torch.uint8)
                ).sum().item()
            )
            mismatch += int(
                (
                    staged_scales_logical.view(torch.uint8)
                    != global_scale.view(torch.uint8)
                ).sum().item()
            )
        output_mismatch = 0
        if stage1_ref is not None:
            output_mismatch = sum(
                int(
                    (
                        output.view(torch.uint8)
                        != stage1_ref.view(torch.uint8)
                    ).sum().item()
                )
                for output in outputs.values()
            )
        mismatch += output_mismatch
        mismatch_local = torch.tensor([mismatch], dtype=torch.int64, device=device)
        mismatch_all = torch.empty(world, dtype=torch.int64, device=device)
        dist.all_gather_into_tensor(mismatch_all, mismatch_local, group=group)
        if rank == 0:
            values = " ".join(
                f"{name}={data['median']:.3f}us"
                for name, data in summaries.items()
            )
            print(
                "[HSA_RESULT] "
                "policy=preferred "
                f"{values} "
                f"mismatches={int(mismatch_all.sum().item())}",
                flush=True,
            )
            if args.with_gemm:
                r_us = summaries["r"]["median"]
                g_us = summaries["g"]["median"]
                fused_us = summaries["independent"]["median"]
                hidden = (r_us + g_us - fused_us) / min(r_us, g_us)
                print(
                    "[HSA_OVERLAP] "
                    f"hidden={hidden * 100.0:.2f}% "
                    f"unhidden={(1.0 - hidden) * 100.0:.2f}% "
                    f"max_gap={fused_us - max(r_us, g_us):.3f}us",
                    flush=True,
                )
                if args.staged_ready:
                    staged_r_us = summaries["staged_r"]["median"]
                    staged_g_us = summaries["staged_g"]["median"]
                    staged_fused_us = summaries["staged_fused"]["median"]
                    staged_hidden = (
                        staged_r_us + staged_g_us - staged_fused_us
                    ) / min(staged_r_us, staged_g_us)
                    print(
                        "[HSA_STAGED_OVERLAP] "
                        f"hidden={staged_hidden * 100.0:.2f}% "
                        f"unhidden={(1.0 - staged_hidden) * 100.0:.2f}% "
                        f"max_gap={staged_fused_us - max(staged_r_us, staged_g_us):.3f}us",
                        flush=True,
                    )
                    if args.staged_graph_replays:
                        staged_graph_us = summaries[
                            "staged_graph_fused"
                        ]["median"]
                        print(
                            "[HSA_GRAPH_OVERLAP] "
                            f"fused={staged_graph_us:.3f}us "
                            f"vs_eager={staged_graph_us - staged_fused_us:+.3f}us "
                            f"ratio={staged_graph_us / staged_fused_us:.4f}x",
                            flush=True,
                        )
        if int(mismatch_all.sum().item()):
            raise AssertionError("HSA peer-copy destination mismatch")
    finally:
        if transport is not None:
            transport.close()
        cleanup_distributed(rank)


if __name__ == "__main__":
    main()
