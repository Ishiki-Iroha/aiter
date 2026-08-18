# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Screen explicit ROCr SDMA-engine peer copies for Stage1 values transport."""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import os
import statistics
import time

import torch
import torch.distributed as dist

from aiter.dist.device_communicators.vmm_allocator import load_hip_runtime
from aiter.dist.parallel_state import get_tp_group
from aiter.ops.flydsl.kernels.mega_moe.quant import (
    per_1x32_mx_quant_fp8_chunk_major_out,
)
from op_tests.multigpu_tests.bench_flydsl_moe_tp_gemm1_ag import (
    all_gather,
    build_tile_ready_stage_schedule,
    build_tile_source_masks,
    build_tile_source_masks_fused,
    build_tile_source_schedule,
    capture_graph,
    cleanup_distributed,
    make_local_inputs,
    make_w1,
    prepare_stage1_metadata,
    prepare_stage1_route_metadata,
    quantize,
    read_rank_data_ptrs,
    reorder_metadata_by_ready_stage,
    run_stage1_compute,
    setup_distributed,
    signed_i32,
)


class HsaAgent(ctypes.Structure):
    _fields_ = [("handle", ctypes.c_uint64)]


class HsaSignal(ctypes.Structure):
    _fields_ = [("handle", ctypes.c_uint64)]


class HsaIpcSignal(ctypes.Structure):
    _fields_ = [("handle", ctypes.c_uint32 * 8)]


HOST_CALLBACK_TYPE = ctypes.CFUNCTYPE(None, ctypes.c_void_p)


class NativeStagedSubmit:
    """Prepack staged HSA descriptors for a native HIP graph host node."""

    def __init__(
        self,
        library_path: str,
        transport: HsaPeerCopy,
        chunk_peer_ptrs=None,
        ready_values=None,
        source_group_split: int = 0,
    ):
        self.lib = ctypes.CDLL(library_path)
        self.callback_type = HOST_CALLBACK_TYPE
        self.callback = self.callback_type(
            ("hsa_staged_submit_callback", self.lib)
        )
        create = self.lib.hsa_staged_submit_create
        create.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_int,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_int,
        ]
        create.restype = ctypes.c_void_p
        source_count = len(transport.rank_agents)
        payload_count = len(transport.staged_peer_copies)
        sources = (ctypes.c_int * len(transport.sources))(*transport.sources)
        agents = (ctypes.c_uint64 * source_count)(
            *(agent.handle for agent in transport.rank_agents)
        )
        engines = (ctypes.c_uint32 * source_count)(
            *(transport.engines.get(source, 0) for source in range(source_count))
        )
        exact_peer_ptrs = []
        if chunk_peer_ptrs is not None:
            for payload_chunks in chunk_peer_ptrs:
                for pointers in payload_chunks:
                    exact_peer_ptrs.extend(pointers)
        else:
            for pointers, _dst, byte_count in transport.staged_peer_copies:
                chunk_bytes = byte_count // transport.staged_chunks
                for chunk in range(transport.staged_chunks):
                    exact_peer_ptrs.extend(
                        pointer + chunk * chunk_bytes
                        for pointer in pointers
                    )
        peer_ptrs = (ctypes.c_uint64 * len(exact_peer_ptrs))(
            *exact_peer_ptrs
        )
        destinations = (ctypes.c_uint64 * payload_count)(
            *(
                destination
                for _pointers, destination, _bytes in (
                    transport.staged_peer_copies
                )
            )
        )
        byte_counts = (ctypes.c_size_t * payload_count)(
            *(
                byte_count
                for _pointers, _destination, byte_count in (
                    transport.staged_peer_copies
                )
            )
        )
        signals = (ctypes.c_uint64 * transport.staged_chunks)(
            *(signal.handle for signal in transport.staged_signals)
        )
        common_available = (1 << 32) - 1
        used_engines = 0
        for source in transport.sources:
            common_available &= transport.available_masks[source]
            used_engines |= transport.engines[source]
        independent_engines = common_available & ~used_engines
        publish_engine = (
            independent_engines & -independent_engines
            if source_group_split
            else 0
        )
        ready_values_ptr = (
            ready_values.data_ptr()
            if ready_values is not None
            else transport.staged_ready_values_ptr
        )
        producer_signals = None
        if transport.producer_signals:
            producer_signals = (ctypes.c_uint64 * source_count)(
                *(signal.handle for signal in transport.producer_signals)
            )
        self.context = create(
            transport.staged_chunks,
            source_count,
            payload_count,
            transport.local_agent.handle,
            sources,
            len(transport.sources),
            agents,
            engines,
            peer_ptrs,
            destinations,
            byte_counts,
            transport.staged_ready_ptr,
            ready_values_ptr,
            source_group_split,
            publish_engine,
            signals,
            transport.staged_final_signal.handle,
            producer_signals,
            transport.local_rank,
        )
        if not self.context:
            raise RuntimeError("failed to create native staged HSA context")
        self.lib.hsa_staged_submit_status.argtypes = [ctypes.c_void_p]
        self.lib.hsa_staged_submit_status.restype = ctypes.c_int
        self.lib.hsa_staged_submit_destroy.argtypes = [ctypes.c_void_p]
        self.lib.hsa_staged_submit_destroy.restype = None

    def status(self) -> int:
        return int(self.lib.hsa_staged_submit_status(self.context))

    def close(self):
        if getattr(self, "context", None):
            self.lib.hsa_staged_submit_destroy(self.context)
            self.context = None


class HsaPeerCopy:
    """Issue a set of peer pulls on explicitly selected SDMA engines."""

    _AGENT_INFO_DEVICE = 17
    _AMD_AGENT_INFO_BDFID = 0xA006
    _AMD_AGENT_INFO_DOMAIN = 0xA00F
    _DEVICE_TYPE_GPU = 1
    _SIGNAL_CONDITION_EQ = 0
    _WAIT_STATE_BLOCKED = 0
    _INFINITE = (1 << 64) - 1
    _AMD_SIGNAL_IPC = 2

    def __init__(
        self,
        rank_bdfs: tuple[tuple[int, int], ...],
        local_rank: int,
        peer_copies: tuple[tuple[tuple[int, ...], int, int], ...],
        source_order: tuple[int, ...],
    ):
        hsa_library = ctypes.util.find_library("hsa-runtime64")
        if not hsa_library:
            for candidate in (
                "/opt/rocm/lib/libhsa-runtime64.so.1",
                "/usr/lib/x86_64-linux-gnu/libhsa-runtime64.so.1",
            ):
                if os.path.exists(candidate):
                    hsa_library = candidate
                    break
        if not hsa_library:
            raise RuntimeError("ROCr HSA runtime was not found")
        self.lib = ctypes.CDLL(hsa_library)
        self._configure_abi()
        self._check(self.lib.hsa_init(), "hsa_init")
        self.initialized = True
        self.signal = HsaSignal()
        self.staged_signals = []
        self.staged_final_signal = HsaSignal()
        self.producer_signal = HsaSignal()
        self.producer_signals = []
        self.local_rank = local_rank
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
        self.lib.hsa_amd_signal_create.argtypes = [
            ctypes.c_int64,
            ctypes.c_uint32,
            ctypes.POINTER(HsaAgent),
            ctypes.c_uint64,
            ctypes.POINTER(HsaSignal),
        ]
        self.lib.hsa_amd_signal_create.restype = ctypes.c_uint32
        self.lib.hsa_amd_ipc_signal_create.argtypes = [
            HsaSignal,
            ctypes.POINTER(HsaIpcSignal),
        ]
        self.lib.hsa_amd_ipc_signal_create.restype = ctypes.c_uint32
        self.lib.hsa_amd_ipc_signal_attach.argtypes = [
            ctypes.POINTER(HsaIpcSignal),
            ctypes.POINTER(HsaSignal),
        ]
        self.lib.hsa_amd_ipc_signal_attach.restype = ctypes.c_uint32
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

    def configure_ipc_producer_signals(self, group, device, world: int):
        if self.producer_signals:
            raise RuntimeError("producer IPC signals are already configured")
        self._check(
            self.lib.hsa_amd_signal_create(
                ctypes.c_int64(0),
                ctypes.c_uint32(0),
                None,
                ctypes.c_uint64(self._AMD_SIGNAL_IPC),
                ctypes.byref(self.producer_signal),
            ),
            "hsa_amd_signal_create producer",
        )
        ipc_handle = HsaIpcSignal()
        self._check(
            self.lib.hsa_amd_ipc_signal_create(
                self.producer_signal, ctypes.byref(ipc_handle)
            ),
            "hsa_amd_ipc_signal_create producer",
        )
        local_words = torch.tensor(
            list(ipc_handle.handle), dtype=torch.int64, device=device
        )
        gathered_words = torch.empty(
            world * len(ipc_handle.handle),
            dtype=torch.int64,
            device=device,
        )
        dist.all_gather_into_tensor(gathered_words, local_words, group=group)
        all_words = gathered_words.cpu().view(world, -1).tolist()
        for source in range(world):
            if source == self.local_rank:
                self.producer_signals.append(self.producer_signal)
                continue
            remote_handle = HsaIpcSignal()
            for index, word in enumerate(all_words[source]):
                remote_handle.handle[index] = int(word)
            signal = HsaSignal()
            self._check(
                self.lib.hsa_amd_ipc_signal_attach(
                    ctypes.byref(remote_handle), ctypes.byref(signal)
                ),
                f"hsa_amd_ipc_signal_attach source={source}",
            )
            self.producer_signals.append(signal)
        dist.barrier(group=group)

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
        for source, signal in enumerate(getattr(self, "producer_signals", ())):
            if source != getattr(self, "local_rank", -1) and signal.handle:
                self._check(
                    self.lib.hsa_signal_destroy(signal),
                    f"hsa_signal_destroy producer source={source}",
                )
                signal.handle = 0
        self.producer_signals = []
        producer_signal = getattr(self, "producer_signal", HsaSignal())
        if producer_signal.handle:
            self._check(
                self.lib.hsa_signal_destroy(producer_signal),
                "hsa_signal_destroy producer local",
            )
            producer_signal.handle = 0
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
    parser.add_argument(
        "--staged-graph-source-group-split", type=int, default=0
    )
    parser.add_argument("--seed", type=int, default=20260813)
    parser.add_argument("--with-gemm", action="store_true")
    parser.add_argument("--staged-ready", action="store_true")
    parser.add_argument("--staged-graph-replays", type=int, default=0)
    parser.add_argument(
        "--staged-graph-host-submit",
        action="store_true",
        help="capture HSA staged-copy submission as a HIP graph host node",
    )
    parser.add_argument(
        "--staged-graph-native-submit-lib",
        default="",
        help="native staged-submit callback library used by the graph host node",
    )
    parser.add_argument(
        "--staged-graph-live-quant",
        action="store_true",
        help="quant directly to registered chunk-major source/destination slots",
    )
    parser.add_argument(
        "--staged-graph-live-route",
        action="store_true",
        help="produce route/sort metadata inside each captured replay",
    )
    parser.add_argument(
        "--staged-graph-live-route-input",
        action="store_true",
        help="all-gather route ids/weights inside each captured replay",
    )
    parser.add_argument(
        "--staged-graph-live-route-ids",
        action="store_true",
        help=(
            "change route ids between generation replays and rebuild live "
            "per-tile dependency masks"
        ),
    )
    parser.add_argument(
        "--staged-graph-route-ag-blocks", type=int, default=16
    )
    parser.add_argument(
        "--staged-graph-submit-before-route",
        action="store_true",
        help="submit staged HSA after quant and overlap it with route sorting",
    )
    parser.add_argument(
        "--staged-graph-submit-before-route-ag",
        action="store_true",
        help="submit staged HSA before both route metadata AG and sorting",
    )
    parser.add_argument(
        "--staged-graph-generation-replays", type=int, default=0
    )
    parser.add_argument("--staged-graph-skew-us", type=float, default=0.0)
    parser.add_argument(
        "--staged-graph-producer-device-barrier",
        action="store_true",
        help="use only a captured custom-AR barrier after quant",
    )
    parser.add_argument(
        "--staged-graph-producer-ipc-signal",
        action="store_true",
        help="publish producer generations with IPC HSA signals",
    )
    parser.add_argument(
        "--staged-graph-consumer-ready-barrier",
        action="store_true",
        help="run a main-stream rank barrier after GEMM consumption",
    )
    parser.add_argument(
        "--staged-graph-overlap-consumer-barrier",
        action="store_true",
        help="start the ready-gated consumer barrier beside GEMM",
    )
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=3)
    parser.set_defaults(custom_ag_pad_ready_stage=-1)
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
    if args.staged_graph_host_submit and not args.staged_graph_replays:
        parser.error("staged-graph-host-submit requires staged-graph-replays")
    if args.staged_graph_native_submit_lib and not args.staged_graph_host_submit:
        parser.error("native staged submit requires staged-graph-host-submit")
    if args.staged_graph_source_group_split and (
        not args.staged_graph_native_submit_lib
        or not 1 <= args.staged_graph_source_group_split < args.tp_size - 1
    ):
        parser.error(
            "source group split requires native submit and must split remote ranks"
        )
    if args.staged_graph_live_quant and not args.staged_graph_native_submit_lib:
        parser.error("staged graph live quant requires native staged submit")
    if args.staged_graph_live_route and not args.staged_graph_live_quant:
        parser.error("staged graph live route requires live quant")
    if args.staged_graph_live_route_input and not args.staged_graph_live_route:
        parser.error("live route input requires live route")
    if args.staged_graph_live_route_ids and not args.staged_graph_live_route_input:
        parser.error("live route ids require live route input")
    if args.staged_graph_live_route_ids and not args.staged_graph_generation_replays:
        parser.error("live route ids require generation replays")
    if not 1 <= args.staged_graph_route_ag_blocks <= 128:
        parser.error("route AG blocks must be in [1, 128]")
    if (
        args.staged_graph_submit_before_route
        and not args.staged_graph_live_route_input
    ):
        parser.error("early staged submit requires live route input")
    if (
        args.staged_graph_submit_before_route_ag
        and not args.staged_graph_submit_before_route
    ):
        parser.error("submit before route AG requires early staged submit")
    if args.staged_graph_generation_replays < 0:
        parser.error("staged graph generation replays must be non-negative")
    if args.staged_graph_generation_replays and not args.staged_graph_live_quant:
        parser.error("generation replay requires staged graph live quant")
    if args.staged_graph_skew_us < 0:
        parser.error("staged graph skew must be non-negative")
    if (
        args.staged_graph_producer_device_barrier
        and not args.staged_graph_live_quant
    ):
        parser.error("producer device barrier requires staged graph live quant")
    if (
        args.staged_graph_producer_ipc_signal
        and not args.staged_graph_live_quant
    ):
        parser.error("producer IPC signal requires staged graph live quant")
    if (
        args.staged_graph_producer_ipc_signal
        and args.staged_graph_producer_device_barrier
    ):
        parser.error("select only one producer synchronization method")
    if (
        args.staged_graph_consumer_ready_barrier
        and not args.staged_graph_producer_ipc_signal
    ):
        parser.error("consumer ready barrier requires producer IPC signals")
    if (
        args.staged_graph_overlap_consumer_barrier
        and not args.staged_graph_consumer_ready_barrier
    ):
        parser.error("overlapped consumer barrier requires consumer barrier")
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
    native_submit = None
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
        if args.staged_graph_live_route_input:
            ca_comm.register_input_buffer(topk_ids)
            ca_comm.register_input_buffer(topk_weights)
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
        if args.staged_graph_producer_device_barrier:

            def run_device_barrier():
                ca_comm.barrier()
                torch.cuda.synchronize(device)

            bodies["device_barrier"] = run_device_barrier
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
                native_staged_ready_masks = staged_ready_masks
                native_staged_ready_values = staged_ready_values
                if args.staged_graph_source_group_split:
                    cumulative_mask = local_ready_mask
                    native_staged_ready_masks = []
                    split = args.staged_graph_source_group_split
                    for chunk in range(chunks):
                        for source in source_order[:split]:
                            cumulative_mask |= 1 << (source * chunks + chunk)
                        native_staged_ready_masks.append(
                            signed_i32(cumulative_mask)
                        )
                        for source in source_order[split:]:
                            cumulative_mask |= 1 << (source * chunks + chunk)
                        native_staged_ready_masks.append(
                            signed_i32(cumulative_mask)
                        )
                    native_staged_ready_values = torch.tensor(
                        native_staged_ready_masks,
                        dtype=torch.int32,
                        device=device,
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
                direct_chunk_peer_ptrs = None
                if args.staged_graph_live_quant:
                    direct_value_inputs = tuple(
                        staged_value_layout[chunk, rank]
                        for chunk in range(chunks)
                    )
                    direct_scale_inputs = tuple(
                        staged_scale_layout[chunk, rank]
                        for chunk in range(chunks)
                    )
                    for tensor in (*direct_value_inputs, *direct_scale_inputs):
                        ca_comm.register_input_buffer(tensor)
                    dist.barrier(group=group)
                    direct_chunk_peer_ptrs = (
                        tuple(
                            read_rank_data_ptrs(
                                hip,
                                ca_comm.get_registered_input_buffer_rank_data(
                                    tensor
                                ),
                                world,
                            )
                            for tensor in direct_value_inputs
                        ),
                        tuple(
                            read_rank_data_ptrs(
                                hip,
                                ca_comm.get_registered_input_buffer_rank_data(
                                    tensor
                                ),
                                world,
                            )
                            for tensor in direct_scale_inputs
                        ),
                    )
                    if args.staged_graph_producer_ipc_signal:
                        transport.configure_ipc_producer_signals(
                            group, device, world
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
                schedule_ready_masks = (
                    staged_ready_masks
                    if args.staged_graph_source_group_split
                    else native_staged_ready_masks
                )
                stage_ready_masks = [signed_i32(local_ready_mask)] + list(
                    schedule_ready_masks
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
                identity_schedule = torch.arange(
                    reordered_metadata[2].numel(),
                    dtype=torch.int32,
                    device=device,
                )
                live_queue_schedule = None
                if args.staged_graph_live_route_ids:
                    live_queue_schedule = build_tile_ready_stage_schedule(
                        tile_source_masks,
                        reordered_metadata[2],
                        reordered_metadata[3],
                        tuple(stage_ready_masks),
                        tile_m=args.tile_m,
                        experts=args.experts,
                    )
                source_work_queue = torch.zeros(
                    32, dtype=torch.int32, device=device
                )
                live_global_ids = None
                live_global_weights = None
                if args.staged_graph_live_route_input:
                    live_global_ids = torch.empty_like(global_ids)
                    live_global_weights = torch.empty_like(global_weights)

                    def run_route_ag():
                        ca_comm.all_gather_reg_limited_pair(
                            topk_ids.view(torch.float32),
                            live_global_ids.view(torch.float32),
                            topk_weights,
                            live_global_weights,
                            dim=0,
                            block_limit=args.staged_graph_route_ag_blocks,
                        )
                        torch.cuda.synchronize(device)

                    bodies["route_ag"] = run_route_ag
                staged_metadata = (*reordered_metadata[:4], staged_scale_dst)
                outputs.update(
                    {
                        name: torch.empty_like(stage1_ref)
                        for name in (
                            "staged_g",
                            "staged_fused",
                            "staged_serial",
                            *(
                                ("staged_dynamic_g",)
                                if args.staged_graph_live_route_ids
                                else ()
                            ),
                            *(
                                (
                                    "staged_graph",
                                    "staged_graph_all_ready",
                                )
                                if args.staged_graph_replays
                                and args.staged_graph_live_route_ids
                                else ("staged_graph",)
                                if args.staged_graph_replays
                                else ()
                            ),
                        )
                    }
                )

                def run_staged_g(
                    name: str,
                    route_metadata=None,
                    live_tile_source_masks=None,
                    live_tile_schedule=None,
                ):
                    current_metadata = staged_metadata
                    if route_metadata is not None:
                        current_metadata = (
                            *route_metadata,
                            staged_scale_dst,
                        )
                    current_tile_source_masks = tile_source_masks
                    current_tile_schedule = eligible_schedule
                    current_source_work_queue = source_work_queue
                    current_eligible_queue = True
                    current_stage_counts = tuple(stage_counts)
                    current_stage_masks = tuple(stage_masks)
                    current_source_work_count = valid_tiles
                    if live_tile_source_masks is not None:
                        current_tile_source_masks = live_tile_source_masks
                        current_tile_schedule = (
                            identity_schedule
                            if live_tile_schedule is None
                            else live_tile_schedule
                        )
                        current_source_work_queue = source_work_queue
                        current_eligible_queue = False
                        current_stage_counts = ()
                        current_stage_masks = ()
                        current_source_work_count = 0
                    run_stage1_compute(
                        args,
                        staged_dst,
                        w1,
                        w1_scale,
                        current_metadata,
                        source_ready=staged_ready,
                        tile_source_masks=current_tile_source_masks,
                        tile_schedule=current_tile_schedule,
                        source_work_queue=current_source_work_queue,
                        chunk_major_a=True,
                        raw_chunk_major_scale=True,
                        eligible_queue=current_eligible_queue,
                        queue_stage_counts=current_stage_counts,
                        queue_stage_masks=current_stage_masks,
                        source_work_count=current_source_work_count,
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

                def run_staged_dynamic_g_only():
                    staged_ready.fill_(signed_i32((1 << (world * chunks)) - 1))
                    run_staged_g(
                        "staged_dynamic_g",
                        route_metadata=reordered_metadata[:4],
                        live_tile_source_masks=tile_source_masks,
                        live_tile_schedule=live_queue_schedule,
                    )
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
                if args.staged_graph_live_route_ids:
                    bodies["staged_dynamic_g"] = run_staged_dynamic_g_only
                if args.staged_graph_replays:
                    if args.staged_graph_host_submit:
                        host_errors = []
                        if args.staged_graph_native_submit_lib:
                            native_submit = NativeStagedSubmit(
                                args.staged_graph_native_submit_lib,
                                transport,
                                chunk_peer_ptrs=direct_chunk_peer_ptrs,
                                ready_values=native_staged_ready_values,
                                source_group_split=(
                                    args.staged_graph_source_group_split
                                ),
                            )
                            host_callback_type = native_submit.callback_type
                            staged_submit_callback = native_submit.callback
                            staged_submit_context = native_submit.context
                        else:
                            host_callback_type = ctypes.CFUNCTYPE(
                                None, ctypes.c_void_p
                            )

                            def submit_staged_hsa(_user_data):
                                try:
                                    transport.start_staged()
                                except BaseException as error:
                                    host_errors.append(error)

                            staged_submit_callback = host_callback_type(
                                submit_staged_hsa
                            )
                            staged_submit_context = None
                        hip.hipLaunchHostFunc.argtypes = [
                            ctypes.c_void_p,
                            host_callback_type,
                            ctypes.c_void_p,
                        ]
                        hip.hipLaunchHostFunc.restype = ctypes.c_int
                        lifecycle_stream = None
                        if args.staged_graph_overlap_consumer_barrier:
                            lifecycle_stream = torch.cuda.Stream(device=device)

                        def gather_graph_route_inputs():
                            if args.staged_graph_live_route_input:
                                ca_comm.all_gather_reg_limited_pair(
                                    topk_ids.view(torch.float32),
                                    live_global_ids.view(torch.float32),
                                    topk_weights,
                                    live_global_weights,
                                    dim=0,
                                    block_limit=(
                                        args.staged_graph_route_ag_blocks
                                    ),
                                )

                        def prepare_graph_live_route(*, gather_route: bool):
                            live_route = None
                            live_tile_source_masks = None
                            live_tile_schedule = None
                            if args.staged_graph_live_route:
                                route_ids = global_ids
                                route_weights = global_weights
                                if args.staged_graph_live_route_input:
                                    if gather_route:
                                        gather_graph_route_inputs()
                                    route_ids = live_global_ids
                                    route_weights = live_global_weights
                                live_route = prepare_stage1_route_metadata(
                                    args,
                                    route_ids,
                                    route_weights,
                                    stage_order_rank=rank,
                                )
                                if args.staged_graph_live_route_ids:
                                    live_tile_source_masks = (
                                        build_tile_source_masks_fused(
                                            live_route[0],
                                            live_route[2].numel(),
                                            tile_m=args.tile_m,
                                            tokens=args.tokens,
                                            tokens_per_source=local_rows,
                                            source_count=world,
                                            chunks_per_source=chunks,
                                        )
                                    )
                                    live_tile_schedule = (
                                        build_tile_ready_stage_schedule(
                                            live_tile_source_masks,
                                            live_route[2],
                                            live_route[3],
                                            tuple(stage_ready_masks),
                                            tile_m=args.tile_m,
                                            experts=args.experts,
                                        )
                                    )
                            return (
                                live_route,
                                live_tile_source_masks,
                                live_tile_schedule,
                            )

                        def run_staged_graph_body():
                            live_route = None
                            live_tile_source_masks = None
                            live_tile_schedule = None
                            if args.staged_graph_submit_before_route:
                                if not args.staged_graph_submit_before_route_ag:
                                    gather_graph_route_inputs()
                            else:
                                (
                                    live_route,
                                    live_tile_source_masks,
                                    live_tile_schedule,
                                ) = prepare_graph_live_route(
                                    gather_route=True
                                )
                            if args.staged_graph_live_quant:
                                per_1x32_mx_quant_fp8_chunk_major_out(
                                    hidden,
                                    staged_dst,
                                    staged_scale_dst,
                                    rank=rank,
                                    source_count=world,
                                    chunks_per_source=chunks,
                                )
                            if args.staged_graph_producer_device_barrier:
                                ca_comm.barrier()
                            staged_ready.fill_(signed_i32(local_ready_mask))
                            status = hip.hipLaunchHostFunc(
                                ctypes.c_void_p(
                                    torch.cuda.current_stream().cuda_stream
                                ),
                                staged_submit_callback,
                                staged_submit_context,
                            )
                            if status:
                                raise RuntimeError(
                                    "hipLaunchHostFunc failed with "
                                    f"status {status}"
                                )
                            if args.staged_graph_submit_before_route:
                                if args.staged_graph_submit_before_route_ag:
                                    gather_graph_route_inputs()
                                (
                                    live_route,
                                    live_tile_source_masks,
                                    live_tile_schedule,
                                ) = prepare_graph_live_route(
                                    gather_route=False
                                )
                            if lifecycle_stream is not None:
                                current_stream = torch.cuda.current_stream()
                                lifecycle_stream.wait_stream(current_stream)
                                with torch.cuda.stream(lifecycle_stream):
                                    ca_comm.barrier_after_ready(
                                        staged_ready,
                                        signed_i32(
                                            (1 << (world * chunks)) - 1
                                        ),
                                    )
                            run_staged_g(
                                "staged_graph",
                                route_metadata=live_route,
                                live_tile_source_masks=live_tile_source_masks,
                                live_tile_schedule=live_tile_schedule,
                            )
                            if lifecycle_stream is not None:
                                torch.cuda.current_stream().wait_stream(
                                    lifecycle_stream
                                )
                            elif args.staged_graph_consumer_ready_barrier:
                                ca_comm.barrier()

                        staged_graph = capture_graph(
                            run_staged_graph_body,
                            group,
                            warmup_replays=1,
                        )

                        staged_graph_all_ready = None
                        if args.staged_graph_live_route_ids:

                            def run_staged_graph_all_ready_body():
                                if args.staged_graph_submit_before_route:
                                    if not args.staged_graph_submit_before_route_ag:
                                        gather_graph_route_inputs()
                                    live_route = None
                                    live_tile_source_masks = None
                                    live_tile_schedule = None
                                else:
                                    (
                                        live_route,
                                        live_tile_source_masks,
                                        live_tile_schedule,
                                    ) = prepare_graph_live_route(
                                        gather_route=True
                                    )
                                if args.staged_graph_live_quant:
                                    per_1x32_mx_quant_fp8_chunk_major_out(
                                        hidden,
                                        staged_dst,
                                        staged_scale_dst,
                                        rank=rank,
                                        source_count=world,
                                        chunks_per_source=chunks,
                                    )
                                if args.staged_graph_submit_before_route:
                                    if args.staged_graph_submit_before_route_ag:
                                        gather_graph_route_inputs()
                                    (
                                        live_route,
                                        live_tile_source_masks,
                                        live_tile_schedule,
                                    ) = prepare_graph_live_route(
                                        gather_route=False
                                    )
                                staged_ready.fill_(
                                    signed_i32(
                                        (1 << (world * chunks)) - 1
                                    )
                                )
                                run_staged_g(
                                    "staged_graph_all_ready",
                                    route_metadata=live_route,
                                    live_tile_source_masks=(
                                        live_tile_source_masks
                                    ),
                                    live_tile_schedule=live_tile_schedule,
                                )

                            staged_graph_all_ready = capture_graph(
                                run_staged_graph_all_ready_body,
                                group,
                                warmup_replays=1,
                            )

                        def run_staged_graph_fused():
                            staged_graph.replay()
                            torch.cuda.synchronize(device)
                            if host_errors:
                                raise RuntimeError(
                                    "HSA graph host submission failed"
                                ) from host_errors[0]
                            if native_submit is not None:
                                status = native_submit.status()
                                if status:
                                    raise RuntimeError(
                                        "native HSA graph submission failed "
                                        f"with status {status}"
                                    )

                        if staged_graph_all_ready is not None:

                            def run_staged_graph_all_ready():
                                staged_graph_all_ready.replay()
                                torch.cuda.synchronize(device)

                            bodies["staged_graph_all_ready"] = (
                                run_staged_graph_all_ready
                            )

                    else:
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
                            f"completed={args.staged_graph_replays} "
                            f"host_submit={args.staged_graph_host_submit} "
                            f"native_submit={bool(args.staged_graph_native_submit_lib)} "
                            f"live_quant={args.staged_graph_live_quant} "
                            f"live_route={args.staged_graph_live_route} "
                            "live_route_input="
                            f"{args.staged_graph_live_route_input} "
                            "live_route_ids="
                            f"{args.staged_graph_live_route_ids} "
                            "route_ag_blocks="
                            f"{args.staged_graph_route_ag_blocks} "
                            "submit_before_route="
                            f"{args.staged_graph_submit_before_route} "
                            "submit_before_route_ag="
                            f"{args.staged_graph_submit_before_route_ag} "
                            "producer_device_barrier="
                            f"{args.staged_graph_producer_device_barrier} "
                            "producer_ipc_signal="
                            f"{args.staged_graph_producer_ipc_signal} "
                            "consumer_ready_barrier="
                            f"{args.staged_graph_consumer_ready_barrier} "
                            "overlap_consumer_barrier="
                            f"{args.staged_graph_overlap_consumer_barrier} "
                            "source_group_split="
                            f"{args.staged_graph_source_group_split}",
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

        staged_expected_values = global_src
        staged_expected_scales = global_scale
        generation_stage1_ref = None
        if args.staged_graph_generation_replays:
            hidden_generation0 = hidden.clone()
            hidden_generation1 = hidden.neg()
            weight_generation0 = None
            weight_generation1 = None
            id_generation0 = None
            id_generation1 = None
            if args.staged_graph_live_route_input:
                weight_generation0 = topk_weights.clone()
                weight_generation1 = topk_weights.neg()
            if args.staged_graph_live_route_ids:
                id_generation0 = topk_ids.clone()
                id_generation1 = (topk_ids + 1) % args.experts
            slow_rank = world - 1
            for replay_index in range(
                args.staged_graph_generation_replays
            ):
                if rank == slow_rank and args.staged_graph_skew_us:
                    time.sleep(args.staged_graph_skew_us / 1_000_000.0)
                generation = (replay_index + rank) & 1
                hidden.copy_(
                    hidden_generation1
                    if generation
                    else hidden_generation0
                )
                if weight_generation0 is not None:
                    topk_weights.copy_(
                        weight_generation1
                        if generation
                        else weight_generation0
                    )
                if id_generation0 is not None:
                    topk_ids.copy_(
                        id_generation1 if generation else id_generation0
                    )
                staged_graph.replay()
            torch.cuda.synchronize(device)
            dist.barrier(group=group)

            final_local_src, final_local_scale = quantize(hidden)
            staged_expected_values = all_gather(
                final_local_src.view(torch.uint8), use_custom=False
            ).view(final_local_src.dtype)
            staged_expected_scales = all_gather(
                final_local_scale, use_custom=False
            )
            final_global_ids = global_ids
            final_global_weights = global_weights
            if args.staged_graph_live_route_input:
                final_global_ids = all_gather(topk_ids, use_custom=False)
                final_global_weights = all_gather(
                    topk_weights, use_custom=False
                )
            final_metadata = prepare_stage1_metadata(
                args,
                staged_expected_scales,
                final_global_ids,
                final_global_weights,
            )
            final_metadata = reorder_metadata_by_ready_stage(
                args,
                final_metadata,
                staged_expected_scales,
                rank=rank,
                topk_ids=final_global_ids,
            )
            generation_stage1_ref = run_stage1_compute(
                args,
                staged_expected_values,
                w1,
                w1_scale,
                final_metadata,
            )
            torch.cuda.synchronize(device)
            if not int(
                (
                    staged_expected_values.view(torch.uint8)
                    != global_src.view(torch.uint8)
                )
                .sum()
                .item()
            ):
                raise AssertionError(
                    "HSA generation replay did not change the payload"
                )
            if weight_generation0 is not None and not int(
                (
                    final_global_weights.view(torch.int32)
                    != global_weights.view(torch.int32)
                )
                .sum()
                .item()
            ):
                raise AssertionError(
                    "HSA generation replay did not change route weights"
                )
            if id_generation0 is not None and not int(
                (final_global_ids != global_ids).sum().item()
            ):
                raise AssertionError(
                    "HSA generation replay did not change route ids"
                )
            if rank == 0:
                print(
                    "[HSA_GENERATION_REPLAY] "
                    f"completed={args.staged_graph_generation_replays} "
                    f"slow_rank={slow_rank} "
                    f"skew_us={args.staged_graph_skew_us:g} "
                    f"status={native_submit.status()}",
                    flush=True,
                )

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
            staged_value_mismatch = int(
                (
                    staged_values_logical.view(torch.uint8)
                    != staged_expected_values.view(torch.uint8)
                ).sum().item()
            )
            staged_scale_mismatch = int(
                (
                    staged_scales_logical.view(torch.uint8)
                    != staged_expected_scales.view(torch.uint8)
                ).sum().item()
            )
            mismatch += staged_value_mismatch + staged_scale_mismatch
        else:
            staged_value_mismatch = 0
            staged_scale_mismatch = 0
        output_mismatch = 0
        if stage1_ref is not None:
            for name, output in outputs.items():
                expected_output = (
                    generation_stage1_ref
                    if name == "staged_graph"
                    and generation_stage1_ref is not None
                    else stage1_ref
                )
                output_mismatch += int(
                    (
                        output.view(torch.uint8)
                        != expected_output.view(torch.uint8)
                    )
                    .sum()
                    .item()
                )
        mismatch += output_mismatch
        if mismatch:
            print(
                "[HSA_MISMATCH] "
                f"rank={rank} values={staged_value_mismatch} "
                f"scales={staged_scale_mismatch} outputs={output_mismatch}",
                flush=True,
            )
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
                        if (
                            args.staged_graph_live_route_ids
                            and "staged_graph_all_ready" in summaries
                        ):
                            prep_g_us = summaries[
                                "staged_graph_all_ready"
                            ]["median"]
                            metadata_ag_us = summaries["route_ag"]["median"]
                            payload_exposed_us = max(
                                0.0, staged_graph_us - prep_g_us
                            )
                            total_comm_us = staged_r_us + metadata_ag_us
                            total_exposed_us = (
                                payload_exposed_us + metadata_ag_us
                            )
                            strict_unhidden = total_exposed_us / total_comm_us
                            target_us = (
                                prep_g_us
                                - metadata_ag_us
                                + 0.2 * total_comm_us
                            )
                            print(
                                "[HSA_LIVE_OVERLAP] "
                                f"prep_g={prep_g_us:.3f}us "
                                f"metadata_ag={metadata_ag_us:.3f}us "
                                "payload_exposed="
                                f"{payload_exposed_us:.3f}us "
                                f"total_comm={total_comm_us:.3f}us "
                                f"total_exposed={total_exposed_us:.3f}us "
                                f"unhidden={strict_unhidden * 100.0:.2f}% "
                                f"target={target_us:.3f}us "
                                "remaining="
                                f"{staged_graph_us - target_us:.3f}us",
                                flush=True,
                            )
        if int(mismatch_all.sum().item()):
            raise AssertionError("HSA peer-copy destination mismatch")
    finally:
        if native_submit is not None:
            native_submit.close()
        if transport is not None:
            transport.close()
        cleanup_distributed(rank)


if __name__ == "__main__":
    main()
