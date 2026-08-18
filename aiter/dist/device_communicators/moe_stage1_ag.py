# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""ROCr SDMA transport used by the MoE Stage1 AllGather pipeline."""

from __future__ import annotations

import ctypes
import ctypes.util
import fcntl
import os
import subprocess
from pathlib import Path

import torch
import torch.distributed as dist

from aiter.dist.device_communicators.vmm_allocator import load_hip_runtime


class HsaAgent(ctypes.Structure):
    _fields_ = [("handle", ctypes.c_uint64)]


class HsaSignal(ctypes.Structure):
    _fields_ = [("handle", ctypes.c_uint64)]


class HsaIpcSignal(ctypes.Structure):
    _fields_ = [("handle", ctypes.c_uint32 * 8)]


def read_rank_data_ptrs(hip, rank_data: int, world: int) -> tuple[int, ...]:
    """Copy a custom-AR ``RankData`` peer-pointer table to the host."""

    pointers = (ctypes.c_uint64 * world)()
    hip.hipMemcpy.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
    ]
    hip.hipMemcpy.restype = ctypes.c_int
    status = hip.hipMemcpy(
        ctypes.byref(pointers),
        ctypes.c_void_p(rank_data),
        ctypes.sizeof(pointers),
        2,
    )
    if status:
        raise RuntimeError(f"RankData device-to-host copy failed with {status}")
    return tuple(int(pointer) for pointer in pointers)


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


def gather_rank_bdfs(group, world: int) -> tuple[tuple[int, int], ...]:
    """Gather HIP device BDFs in process-group rank order."""

    hip = load_hip_runtime()
    domain, bdf = hip_device_bdf(hip, torch.cuda.current_device())
    local = torch.tensor([domain, bdf], dtype=torch.int64, device="cuda")
    gathered = torch.empty(world * 2, dtype=torch.int64, device="cuda")
    dist.all_gather_into_tensor(gathered, local, group=group)
    values = gathered.cpu().tolist()
    return tuple(
        (int(values[2 * rank]), int(values[2 * rank + 1]))
        for rank in range(world)
    )


def _native_source() -> Path:
    return (
        Path(__file__).resolve().parents[3]
        / "csrc"
        / "kernels"
        / "moe_stage1_ag"
        / "hsa_staged_submit.cpp"
    )


def native_submit_library() -> str:
    """Build the tiny torch-free host-node runtime once in AITER's JIT cache."""

    from aiter.jit.core import get_user_jit_dir

    source = _native_source()
    output = Path(get_user_jit_dir()) / "libmoe_stage1_ag_submit.so"
    lock_path = output.with_suffix(".lock")
    output.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if output.exists() and output.stat().st_mtime_ns >= source.stat().st_mtime_ns:
            return str(output)
        temporary = output.with_name(f"{output.name}.{os.getpid()}.tmp")
        rocm = Path(os.environ.get("ROCM_PATH", "/opt/rocm"))
        compiler = rocm / "bin" / "hipcc"
        command = [
            str(compiler),
            "-std=c++17",
            "-O3",
            "-shared",
            "-fPIC",
            str(source),
            f"-L{rocm / 'lib'}",
            "-lhsa-runtime64",
            "-o",
            str(temporary),
        ]
        try:
            subprocess.run(command, check=True, capture_output=True, text=True)
            os.replace(temporary, output)
        except subprocess.CalledProcessError as error:
            temporary.unlink(missing_ok=True)
            raise RuntimeError(
                "failed to build MoE Stage1 AG host runtime:\n"
                f"{error.stdout}\n{error.stderr}"
            ) from error
    return str(output)


class HsaStagedPeerCopy:
    """Own HSA agents, SDMA engines, and replay-safe producer signals."""

    _AGENT_INFO_DEVICE = 17
    _AMD_AGENT_INFO_BDFID = 0xA006
    _AMD_AGENT_INFO_DOMAIN = 0xA00F
    _DEVICE_TYPE_GPU = 1
    _AMD_SIGNAL_IPC = 2

    def __init__(
        self,
        rank_bdfs: tuple[tuple[int, int], ...],
        local_rank: int,
        source_order: tuple[int, ...],
        chunks: int,
    ):
        hsa_library = os.environ.get("AITER_HSA_RUNTIME_PATH")
        if not hsa_library:
            hsa_library = ctypes.util.find_library("hsa-runtime64")
        if not hsa_library:
            for candidate in (
                Path(os.environ.get("ROCM_PATH", "/opt/rocm"))
                / "lib"
                / "libhsa-runtime64.so.1",
                Path("/usr/lib/x86_64-linux-gnu/libhsa-runtime64.so.1"),
            ):
                if candidate.exists():
                    hsa_library = str(candidate)
                    break
        if not hsa_library:
            raise RuntimeError(
                "ROCr HSA runtime was not found; set AITER_HSA_RUNTIME_PATH"
            )
        self.lib = ctypes.CDLL(hsa_library)
        self._configure_abi()
        self._check(self.lib.hsa_init(), "hsa_init")
        self.initialized = True
        self.local_rank = int(local_rank)
        self.sources = tuple(int(source) for source in source_order)
        self.chunks = int(chunks)
        self.chunk_signals: list[HsaSignal] = []
        self.final_signal = HsaSignal()
        self.producer_signal = HsaSignal()
        self.producer_signals: list[HsaSignal] = []
        try:
            agents = self._enumerate_gpu_agents()
            missing = [bdf for bdf in rank_bdfs if bdf not in agents]
            if missing:
                raise RuntimeError(f"HSA agents missing for rank BDFs {missing}")
            self.rank_agents = tuple(agents[bdf] for bdf in rank_bdfs)
            self.local_agent = self.rank_agents[self.local_rank]
            self.available_masks: dict[int, int] = {}
            self.preferred_masks: dict[int, int] = {}
            self.engines: dict[int, int] = {}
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
                self.available_masks[source] = available_mask
                self.preferred_masks[source] = preferred_mask
                self.engines[source] = candidates & -candidates
            self._create_completion_signals()
        except Exception:
            self.close()
            raise

    def _configure_abi(self) -> None:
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

    @staticmethod
    def _check(status: int, operation: str) -> None:
        if int(status):
            raise RuntimeError(f"{operation} failed with HSA status {status}")

    def _enumerate_gpu_agents(self) -> dict[tuple[int, int], HsaAgent]:
        agents: dict[tuple[int, int], HsaAgent] = {}

        def callback(agent, _data):
            device_type = ctypes.c_uint32()
            status = self.lib.hsa_agent_get_info(
                agent, self._AGENT_INFO_DEVICE, ctypes.byref(device_type)
            )
            if status or device_type.value != self._DEVICE_TYPE_GPU:
                return status
            bdf = ctypes.c_uint32()
            domain = ctypes.c_uint32()
            status = self.lib.hsa_agent_get_info(
                agent, self._AMD_AGENT_INFO_BDFID, ctypes.byref(bdf)
            )
            if status:
                return status
            status = self.lib.hsa_agent_get_info(
                agent, self._AMD_AGENT_INFO_DOMAIN, ctypes.byref(domain)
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

    def _create_completion_signals(self) -> None:
        completion_count = len(self.sources) * 2
        for chunk in range(self.chunks):
            signal = HsaSignal()
            self._check(
                self.lib.hsa_signal_create(
                    ctypes.c_int64(completion_count), 0, None, ctypes.byref(signal)
                ),
                f"hsa_signal_create chunk={chunk}",
            )
            self.chunk_signals.append(signal)
        self._check(
            self.lib.hsa_signal_create(
                ctypes.c_int64(self.chunks),
                0,
                None,
                ctypes.byref(self.final_signal),
            ),
            "hsa_signal_create final",
        )

    def configure_ipc_producer_signals(
        self, group, device: torch.device, world: int
    ) -> None:
        if self.producer_signals:
            raise RuntimeError("producer IPC signals are already configured")
        self._check(
            self.lib.hsa_amd_signal_create(
                ctypes.c_int64(0),
                0,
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
            world * len(ipc_handle.handle), dtype=torch.int64, device=device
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

    def close(self) -> None:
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
        for signal in getattr(self, "chunk_signals", ()):
            if signal.handle:
                self._check(
                    self.lib.hsa_signal_destroy(signal),
                    "hsa_signal_destroy chunk",
                )
                signal.handle = 0
        final_signal = getattr(self, "final_signal", HsaSignal())
        if final_signal.handle:
            self._check(
                self.lib.hsa_signal_destroy(final_signal),
                "hsa_signal_destroy final",
            )
            final_signal.handle = 0
        if getattr(self, "initialized", False):
            self._check(self.lib.hsa_shut_down(), "hsa_shut_down")
            self.initialized = False


class NativeStagedSubmit:
    """Immutable HSA copy descriptors invoked by a capturable HIP host node."""

    def __init__(
        self,
        transport: HsaStagedPeerCopy,
        chunk_peer_ptrs: tuple[tuple[tuple[int, ...], ...], ...],
        destinations: tuple[int, ...],
        bytes_per_source: tuple[int, ...],
        ready: torch.Tensor,
        ready_values: torch.Tensor,
        source_group_split: int,
    ):
        self.lib = ctypes.CDLL(native_submit_library())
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
        payload_count = len(chunk_peer_ptrs)
        sources = (ctypes.c_int * len(transport.sources))(*transport.sources)
        agents = (ctypes.c_uint64 * source_count)(
            *(agent.handle for agent in transport.rank_agents)
        )
        engines = (ctypes.c_uint32 * source_count)(
            *(transport.engines.get(source, 0) for source in range(source_count))
        )
        flattened_peer_ptrs = [
            pointer
            for payload_chunks in chunk_peer_ptrs
            for chunk_pointers in payload_chunks
            for pointer in chunk_pointers
        ]
        peer_ptrs = (ctypes.c_uint64 * len(flattened_peer_ptrs))(
            *flattened_peer_ptrs
        )
        destination_array = (ctypes.c_uint64 * payload_count)(*destinations)
        byte_count_array = (ctypes.c_size_t * payload_count)(*bytes_per_source)
        signal_array = (ctypes.c_uint64 * transport.chunks)(
            *(signal.handle for signal in transport.chunk_signals)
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
        if source_group_split and not publish_engine:
            raise RuntimeError("no independent SDMA engine for ready publication")
        producer_signals = (ctypes.c_uint64 * source_count)(
            *(signal.handle for signal in transport.producer_signals)
        )
        self.context = create(
            transport.chunks,
            source_count,
            payload_count,
            transport.local_agent.handle,
            sources,
            len(transport.sources),
            agents,
            engines,
            peer_ptrs,
            destination_array,
            byte_count_array,
            ready.data_ptr(),
            ready_values.data_ptr(),
            source_group_split,
            publish_engine,
            signal_array,
            transport.final_signal.handle,
            producer_signals,
            transport.local_rank,
        )
        if not self.context:
            raise RuntimeError("failed to create native staged HSA context")
        self.lib.hsa_staged_submit_enqueue.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
        ]
        self.lib.hsa_staged_submit_enqueue.restype = ctypes.c_int
        self.lib.hsa_staged_submit_status.argtypes = [ctypes.c_void_p]
        self.lib.hsa_staged_submit_status.restype = ctypes.c_int
        self.lib.hsa_staged_submit_destroy.argtypes = [ctypes.c_void_p]
        self.lib.hsa_staged_submit_destroy.restype = None

    def enqueue(self, stream: torch.cuda.Stream | None = None) -> None:
        stream = torch.cuda.current_stream() if stream is None else stream
        status = self.lib.hsa_staged_submit_enqueue(
            self.context, int(stream.cuda_stream)
        )
        if status:
            raise RuntimeError(f"hipLaunchHostFunc failed with status {status}")

    def status(self) -> int:
        return int(self.lib.hsa_staged_submit_status(self.context))

    def close(self) -> None:
        if getattr(self, "context", None):
            self.lib.hsa_staged_submit_destroy(self.context)
            self.context = None


__all__ = [
    "HsaStagedPeerCopy",
    "NativeStagedSubmit",
    "gather_rank_bdfs",
    "native_submit_library",
    "read_rank_data_ptrs",
]
