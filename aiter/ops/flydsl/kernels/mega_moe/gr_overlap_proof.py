# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
"""Prepared GEMM1/relay overlap and source-ready dependency proofs.

The base mode checks whether real GEMM1 and relay workgroups can make progress
in one launch. Optional proof modes add source-ready handoff, destination
consumption, and low-overhead device-wide timeline markers.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as llvm_d
from flydsl.expr import arith
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import Vector as Vec

from .. import communication_ops_utils as comm_ops
from ..tensor_shim import _run_compiled
from .gemm1 import _LdsF32View, build_fused_gemm1
from .gemm_util import (
    _buffer_load,
    _buffer_store,
    _make_buffer,
    _make_buffer_from_addr,
)

STATE_ACTIVE_G = 0
STATE_ACTIVE_R = 1
STATE_OVERLAP_SEEN = 2
STATE_COMPLETED_G = 3
STATE_COMPLETED_R = 4
STATE_GEMM_TILES = 5
STATE_RELAY_PASSES = 6
STATE_WORK_HEAD = 7
STATE_WORDS = 8

TIMELINE_R_COPY_BEGIN = 0
TIMELINE_R_PUBLISH = 1
TIMELINE_G_BEGIN = 2
TIMELINE_G_END = 3
TIMELINE_EVENTS = 4


def _ceildiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _load_i32_agent_acquire(addr_i64):
    """Agent-scope acquire load used by the local one-GPU ready proof."""
    ptr = llvm_d.IntToPtrOp(
        llvm_d.PointerType.get(address_space=1), arith.unwrap(addr_i64)
    ).res
    return llvm_d.LoadOp(
        ir.IntegerType.get_signless(32),
        ptr,
        alignment=4,
        ordering=llvm_d.AtomicOrdering.acquire,
        syncscope=fx.rocdl.SyncScope.AgentOneAs,
    ).res


def _store_i32_agent_release(addr_i64, value):
    """Agent-scope release store used by the local one-GPU ready proof."""
    ptr = llvm_d.IntToPtrOp(
        llvm_d.PointerType.get(address_space=1), arith.unwrap(addr_i64)
    ).res
    llvm_d.StoreOp(
        arith.unwrap(value),
        ptr,
        alignment=4,
        ordering=llvm_d.AtomicOrdering.release,
        syncscope=fx.rocdl.SyncScope.AgentOneAs,
    )


def _atomic_add_i32_agent_acq_rel(addr_i64, value):
    """Agent-scope acq_rel counter used to join relay workgroups."""
    ptr = llvm_d.IntToPtrOp(
        llvm_d.PointerType.get(address_space=1), arith.unwrap(addr_i64)
    ).res
    return llvm_d.AtomicRMWOp(
        llvm_d.AtomicBinOp.add,
        ptr,
        arith.unwrap(value),
        llvm_d.AtomicOrdering.acq_rel,
        syncscope=fx.rocdl.SyncScope.AgentOneAs,
        alignment=4,
    ).res


def _read_global_timer():
    """Read the device-wide timer shared by workgroups on different CUs."""
    return llvm_d.call_intrinsic(
        ir.IntegerType.get_signless(64),
        "llvm.amdgcn.s.memrealtime",
        [],
        [],
        [],
    )


def _store_i64(addr_i64, value):
    ptr = llvm_d.IntToPtrOp(
        llvm_d.PointerType.get(address_space=1), arith.unwrap(addr_i64)
    ).res
    llvm_d.StoreOp(arith.unwrap(value), ptr, alignment=8)


def prepared_source_workspace_layout(
    payload_nbytes: int, *, consumer_count: int = 0, slot_count: int = 1
):
    """Return offsets and size for a prepared producer workspace."""
    payload_nbytes = int(payload_nbytes)
    consumer_count = int(consumer_count)
    slot_count = int(slot_count)
    if payload_nbytes <= 0 or payload_nbytes % 16:
        raise ValueError("producer payload must be positive and 16-byte aligned")
    if consumer_count < 0 or slot_count <= 0:
        raise ValueError("consumer_count and slot_count are outside their range")
    ready_offset = payload_nbytes
    consumer_done_offset = ready_offset + 4
    slot_stride = (
        (consumer_done_offset + 4 * consumer_count + 15) // 16 * 16
    )
    return {
        "ready_offset": ready_offset,
        "consumer_done_offset": consumer_done_offset,
        "slot_stride": slot_stride,
        "slot_count": slot_count,
        "total_bytes": slot_stride * slot_count,
    }


@functools.cache
def compile_prepared_source_publish(
    payload_nbytes: int,
    consumer_count: int = 0,
    slot_count: int = 1,
    total_threads: int = 256,
    epoch_from_tensor: bool = False,
):
    """Compile a one-WG local payload producer with system-scope publish."""
    payload_nbytes = int(payload_nbytes)
    total_threads = int(total_threads)
    layout = prepared_source_workspace_layout(
        payload_nbytes,
        consumer_count=consumer_count,
        slot_count=slot_count,
    )

    @flyc.kernel(
        name=(
            f"prepared_source_publish_b{payload_nbytes}_c{consumer_count}"
            f"s{slot_count}_t{total_threads}et{int(epoch_from_tensor)}_v3"
        ),
        known_block_size=[total_threads, 1, 1],
    )
    def kernel(
        src: fx.Tensor,
        workspace: fx.Tensor,
        epoch_value: fx.Tensor,
        epoch: fx.Int32,
        delay_ticks: fx.Int64,
    ):
        if const_expr(epoch_from_tensor):
            epoch_rsrc = _make_buffer(epoch_value, fx.Int32)
            current_epoch = fx.Int32(
                _buffer_load(epoch_rsrc, fx.Int32(0), fx.Int32)
            )
        else:
            current_epoch = epoch
        workspace_addr = fx.Int64(fx.ptrtoint(fx.get_iter(workspace)))
        slot_index = (current_epoch - fx.Int32(1)) % fx.Int32(slot_count)
        slot_addr = (
            workspace_addr
            + fx.Int64(slot_index) * fx.Int64(layout["slot_stride"])
        )
        if delay_ticks > fx.Int64(0):
            if fx.thread_idx.x == fx.Int32(0):
                delay_begin = _read_global_timer()
                delay_now = _read_global_timer()
                while delay_now - delay_begin < delay_ticks:
                    delay_now = _read_global_timer()
            fx.barrier()
        if const_expr(consumer_count > 0 and slot_count > 1):
            if current_epoch > fx.Int32(slot_count):
                if fx.thread_idx.x == fx.Int32(0):
                    previous_epoch = current_epoch - fx.Int32(slot_count)
                    consumer = fx.Int32(0)
                    while consumer < fx.Int32(consumer_count):
                        done_addr = (
                            slot_addr
                            + fx.Int64(layout["consumer_done_offset"])
                            + fx.Int64(consumer) * fx.Int64(4)
                        )
                        done_epoch = fx.Int32(
                            comm_ops.load_i32_system_acquire(done_addr)
                        )
                        while done_epoch != previous_epoch:
                            done_epoch = fx.Int32(
                                comm_ops.load_i32_system_acquire(done_addr)
                            )
                        consumer = consumer + fx.Int32(1)
                fx.barrier()
                comm_ops.fence_system_acquire()
        src_rsrc = _make_buffer(
            src, fx.Int32, 4, num_records_bytes=payload_nbytes
        )
        dst_rsrc = _make_buffer_from_addr(
            slot_addr,
            fx.Int32,
            4,
            num_records_bytes=payload_nbytes,
        )
        groups = payload_nbytes // 16
        for group in range(fx.thread_idx.x, groups, fx.Int32(total_threads)):
            value = _buffer_load(src_rsrc, group, fx.Int32, 4)
            _buffer_store(dst_rsrc, group, value, fx.Int32, 4)
        fx.rocdl.s_waitcnt(0)
        fx.barrier()
        if fx.thread_idx.x == fx.Int32(0):
            comm_ops.store_i32_system(
                slot_addr + fx.Int64(layout["ready_offset"]),
                fx.Int32(0),
                current_epoch,
            )

    @flyc.jit
    def launch(
        src: fx.Tensor,
        workspace: fx.Tensor,
        epoch_value: fx.Tensor,
        epoch: fx.Int32,
        delay_ticks: fx.Int64,
        stream: fx.Stream,
    ):
        kernel(src, workspace, epoch_value, epoch, delay_ticks).launch(
            grid=(1, 1, 1),
            block=(total_threads, 1, 1),
            stream=stream,
        )

    return launch


def prepared_source_publish_kernel(
    src,
    workspace,
    *,
    epoch: int = 1,
    consumer_count: int = 0,
    slot_count: int = 1,
    epoch_tensor=None,
    delay_ticks: int = 0,
    stream=None,
):
    """Copy a prepared local source and system-release its ready generation."""
    if src.dtype != torch.uint8 or workspace.dtype != torch.uint8:
        raise TypeError("producer source and workspace must use torch.uint8")
    if not src.is_contiguous() or not workspace.is_contiguous():
        raise ValueError("producer source and workspace must be contiguous")
    layout = prepared_source_workspace_layout(
        src.numel(), consumer_count=consumer_count, slot_count=slot_count
    )
    if workspace.numel() < layout["total_bytes"]:
        raise ValueError("workspace is smaller than the producer slot layout")
    if src.device != workspace.device:
        raise ValueError("producer source and workspace must share one device")
    if epoch_tensor is not None and (
        epoch_tensor.dtype != torch.int32
        or epoch_tensor.numel() < 1
        or epoch_tensor.device != src.device
    ):
        raise ValueError("producer epoch tensor must be one device int32")
    if stream is None:
        stream = torch.cuda.current_stream(src.device)
    delay_ticks = int(delay_ticks)
    if delay_ticks < 0:
        raise ValueError("producer delay_ticks must be non-negative")
    launch = compile_prepared_source_publish(
        src.numel(),
        int(consumer_count),
        int(slot_count),
        epoch_from_tensor=epoch_tensor is not None,
    )
    _run_compiled(
        launch,
        src,
        workspace,
        epoch_tensor if epoch_tensor is not None else workspace,
        fx.Int32(int(epoch)),
        fx.Int64(delay_ticks),
        fx.Stream(stream),
    )


@functools.cache
def compile_prepared_source_ready_publish(ready_offset: int):
    """Compile a one-thread system-release for a prepared source slot."""
    ready_offset = int(ready_offset)

    @flyc.kernel(
        name=f"prepared_source_ready_publish_o{ready_offset}_v1",
        known_block_size=[1, 1, 1],
    )
    def kernel(workspace: fx.Tensor, epoch: fx.Int32):
        workspace_addr = fx.Int64(fx.ptrtoint(fx.get_iter(workspace)))
        comm_ops.store_i32_system(
            workspace_addr + fx.Int64(ready_offset),
            fx.Int32(0),
            epoch,
        )

    @flyc.jit
    def launch(
        workspace: fx.Tensor,
        epoch: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(workspace, epoch).launch(
            grid=(1, 1, 1), block=(1, 1, 1), stream=stream
        )

    return launch


def prepared_source_ready_publish_kernel(
    workspace, *, ready_offset: int, epoch: int = 1, stream=None
):
    """System-release one ready generation after producer writes complete."""
    if workspace.dtype != torch.uint8 or not workspace.is_contiguous():
        raise ValueError("producer workspace must be contiguous uint8")
    ready_offset = int(ready_offset)
    if ready_offset < 0 or ready_offset + 4 > workspace.numel():
        raise ValueError("producer ready offset is outside workspace")
    if stream is None:
        stream = torch.cuda.current_stream(workspace.device)
    launch = compile_prepared_source_ready_publish(ready_offset)
    _run_compiled(
        launch,
        workspace,
        fx.Int32(int(epoch)),
        fx.Stream(stream),
    )


@functools.cache
def compile_prepared_source_ready_or(ready_offset: int):
    """Compile a one-thread system-scope ready-bit publication."""
    ready_offset = int(ready_offset)

    @flyc.kernel(
        name=f"prepared_source_ready_or_o{ready_offset}_v1",
        known_block_size=[1, 1, 1],
    )
    def kernel(workspace: fx.Tensor, source_bit: fx.Int32):
        workspace_addr = fx.Int64(fx.ptrtoint(fx.get_iter(workspace)))
        comm_ops.fence_system_release()
        comm_ops.atomic_add_system(
            workspace_addr + fx.Int64(ready_offset), source_bit
        )

    @flyc.jit
    def launch(
        workspace: fx.Tensor,
        source_bit: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(workspace, source_bit).launch(
            grid=(1, 1, 1), block=(1, 1, 1), stream=stream
        )

    return launch


def prepared_source_ready_or_kernel(
    workspace, *, ready_offset: int, source_bit: int, stream=None
):
    """Release-publish one unique source bit with a system-scope atomic RMW."""
    if workspace.dtype != torch.uint8 or not workspace.is_contiguous():
        raise ValueError("producer workspace must be contiguous uint8")
    ready_offset = int(ready_offset)
    source_bit = int(source_bit)
    if ready_offset < 0 or ready_offset + 4 > workspace.numel():
        raise ValueError("producer ready offset is outside workspace")
    if source_bit <= 0 or source_bit & (source_bit - 1):
        raise ValueError("source_bit must contain exactly one bit")
    if stream is None:
        stream = torch.cuda.current_stream(workspace.device)
    launch = compile_prepared_source_ready_or(ready_offset)
    _run_compiled(
        launch,
        workspace,
        fx.Int32(source_bit),
        fx.Stream(stream),
    )


@functools.cache
def compile_prepared_peer_pull(
    source_count: int,
    bytes_per_source: int,
    block_counts: tuple[int, ...],
    chunks_per_source: int,
    total_threads: int,
    chunk_major_dst: bool = False,
    cache_modifier: int = 0,
):
    """Compile a narrow peer-pull relay with one ready bit per source."""
    source_count = int(source_count)
    bytes_per_source = int(bytes_per_source)
    block_counts = tuple(int(count) for count in block_counts)
    chunks_per_source = int(chunks_per_source)
    total_threads = int(total_threads)
    cache_modifier = int(cache_modifier)
    groups_per_source = bytes_per_source // 16
    groups_per_chunk = groups_per_source // chunks_per_source
    kernel_name = (
        f"prepared_peer_pull_s{source_count}b{bytes_per_source}"
        f"r{'x'.join(map(str, block_counts))}"
        f"c{chunks_per_source}t{total_threads}"
        f"{'cm' if chunk_major_dst else ''}nt{cache_modifier}_v4"
    )

    @flyc.kernel(
        name=kernel_name,
        known_block_size=[total_threads, 1, 1],
    )
    def kernel(
        dst: fx.Tensor,
        ready_mask: fx.Tensor,
        source_done: fx.Tensor,
        started: fx.Tensor,
        peer_rank_data: fx.Int64,
        local_rank: fx.Int32,
    ):
        block = fx.block_idx.x
        source_slot = fx.Int32(0)
        source_block = block
        expected_blocks = fx.Int32(block_counts[0])
        block_begin = 0
        for slot, count in enumerate(block_counts):
            in_source = (block >= fx.Int32(block_begin)) & (
                block < fx.Int32(block_begin + count)
            )
            source_slot = in_source.select(fx.Int32(slot), source_slot)
            source_block = in_source.select(
                block - fx.Int32(block_begin), source_block
            )
            expected_blocks = in_source.select(
                fx.Int32(count), expected_blocks
            )
            block_begin += count
        source = (
            local_rank + fx.Int32(1) + source_slot
        ) % fx.Int32(source_count)
        if fx.thread_idx.x == fx.Int32(0):
            started_addr = fx.Int64(fx.ptrtoint(fx.get_iter(started)))
            _atomic_add_i32_agent_acq_rel(started_addr, fx.Int32(1))

        peer_ptrs_rsrc = _make_buffer_from_addr(
            peer_rank_data,
            fx.Int64,
            num_records_bytes=source_count * 8,
        )
        peer_source_addr = fx.Int64(
            _buffer_load(peer_ptrs_rsrc, source, fx.Int64)
        )
        src_rsrc = _make_buffer_from_addr(
            peer_source_addr,
            fx.Int32,
            4,
            num_records_bytes=bytes_per_source,
        )
        dst_rsrc = _make_buffer(
            dst,
            fx.Int32,
            4,
            num_records_bytes=source_count * bytes_per_source,
        )
        first = source_block * fx.Int32(total_threads) + fx.thread_idx.x
        step = expected_blocks * fx.Int32(total_threads)
        for chunk in range_constexpr(chunks_per_source):
            chunk_group_base = fx.Int32(chunk * groups_per_chunk)
            for chunk_group in range(first, groups_per_chunk, step):
                local_group = chunk_group_base + chunk_group
                value = _buffer_load(
                    src_rsrc,
                    local_group,
                    fx.Int32,
                    4,
                    cache_modifier=cache_modifier,
                )
                if const_expr(chunk_major_dst):
                    dst_group = (
                        (fx.Int32(chunk * source_count) + source)
                        * fx.Int32(groups_per_chunk)
                        + chunk_group
                    )
                else:
                    dst_group = (
                        source * fx.Int32(groups_per_source) + local_group
                    )
                _buffer_store(
                    dst_rsrc,
                    dst_group,
                    value,
                    fx.Int32,
                    4,
                    cache_modifier=cache_modifier,
                )

            fx.rocdl.s_waitcnt(0)
            fx.barrier()
            if fx.thread_idx.x == fx.Int32(0):
                dependency = (
                    source * fx.Int32(chunks_per_source) + fx.Int32(chunk)
                )
                done_addr = (
                    fx.Int64(fx.ptrtoint(fx.get_iter(source_done)))
                    + fx.Int64(dependency) * fx.Int64(4)
                )
                completed = fx.Int32(
                    _atomic_add_i32_agent_acq_rel(done_addr, fx.Int32(1))
                )
                if completed + fx.Int32(1) == expected_blocks:
                    comm_ops.fence_system_release()
                    ready_addr = fx.Int64(
                        fx.ptrtoint(fx.get_iter(ready_mask))
                    )
                    comm_ops.atomic_add_system(
                        ready_addr,
                        fx.Int32(1) << dependency,
                    )

    @flyc.jit
    def launch(
        dst: fx.Tensor,
        ready_mask: fx.Tensor,
        source_done: fx.Tensor,
        started: fx.Tensor,
        peer_rank_data: fx.Int64,
        local_rank: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            dst,
            ready_mask,
            source_done,
            started,
            peer_rank_data,
            local_rank,
        ).launch(
            grid=(sum(block_counts), 1, 1),
            block=(total_threads, 1, 1),
            stream=stream,
        )

    return launch


def prepared_peer_pull_kernel(
    dst,
    ready_mask,
    source_done,
    started,
    *,
    peer_rank_data: int,
    local_rank: int,
    source_count: int,
    bytes_per_source: int,
    blocks_per_source: int = 1,
    block_counts: tuple[int, ...] | None = None,
    chunks_per_source: int = 1,
    chunk_major_dst: bool = False,
    cache_modifier: int = 0,
    total_threads: int = 256,
    stream=None,
):
    """Pull every remote peer payload and publish its source-ready bit."""
    source_count = int(source_count)
    bytes_per_source = int(bytes_per_source)
    blocks_per_source = int(blocks_per_source)
    if block_counts is None:
        block_counts = (blocks_per_source,) * (source_count - 1)
    else:
        block_counts = tuple(int(count) for count in block_counts)
    chunks_per_source = int(chunks_per_source)
    total_threads = int(total_threads)
    local_rank = int(local_rank)
    peer_rank_data = int(peer_rank_data)
    if (
        blocks_per_source <= 0
        or chunks_per_source <= 0
        or total_threads <= 0
        or len(block_counts) != source_count - 1
        or any(count <= 0 for count in block_counts)
    ):
        raise ValueError("peer-pull launch geometry must be positive")
    if dst.dtype != torch.uint8 or not dst.is_contiguous():
        raise ValueError("peer-pull destination must be contiguous uint8")
    if ready_mask.dtype != torch.int32 or ready_mask.numel() < 1:
        raise ValueError("peer-pull ready mask must contain one int32 word")
    if (
        source_done.dtype != torch.int32
        or source_done.numel() < source_count * chunks_per_source
    ):
        raise ValueError(
            "peer-pull source_done must contain one word per source/chunk"
        )
    if not ready_mask.is_contiguous() or not source_done.is_contiguous():
        raise ValueError("peer-pull state tensors must be contiguous")
    if started.dtype != torch.int32 or started.numel() < 1:
        raise ValueError("peer-pull started counter must contain one int32 word")
    if not started.is_contiguous():
        raise ValueError("peer-pull started counter must be contiguous")
    if (
        dst.device != ready_mask.device
        or dst.device != source_done.device
        or dst.device != started.device
    ):
        raise ValueError("peer-pull buffers must share one device")
    if source_count <= 1 or source_count * chunks_per_source > 32:
        raise ValueError("peer-pull dependencies must fit in one int32 mask")
    if not 0 <= local_rank < source_count:
        raise ValueError("peer-pull local_rank is outside source_count")
    if bytes_per_source <= 0 or bytes_per_source % 16:
        raise ValueError("peer-pull bytes_per_source must be 16-byte aligned")
    if bytes_per_source % chunks_per_source:
        raise ValueError("peer-pull bytes must divide evenly into chunks")
    if dst.numel() < source_count * bytes_per_source:
        raise ValueError("peer-pull destination is smaller than all sources")
    if peer_rank_data <= 0:
        raise ValueError("peer-pull RankData address must be valid")
    if stream is None:
        stream = torch.cuda.current_stream(dst.device)
    launch = compile_prepared_peer_pull(
        source_count,
        bytes_per_source,
        block_counts,
        chunks_per_source,
        total_threads,
        bool(chunk_major_dst),
        int(cache_modifier),
    )
    _run_compiled(
        launch,
        dst,
        ready_mask,
        source_done,
        started,
        fx.Int64(peer_rank_data),
        fx.Int32(local_rank),
        fx.Stream(stream),
    )


@functools.cache
def compile_prepared_chunk_allgather(
    source_count: int,
    bytes_per_source: int,
    chunks_per_source: int,
    block_count: int,
    total_threads: int,
    cache_modifier: int,
):
    """Compile one fixed-grid, chunk-publishing prepared all-gather."""
    source_count = int(source_count)
    bytes_per_source = int(bytes_per_source)
    chunks_per_source = int(chunks_per_source)
    block_count = int(block_count)
    total_threads = int(total_threads)
    cache_modifier = int(cache_modifier)
    threads_per_source = total_threads // source_count
    groups_per_source = bytes_per_source // 16
    groups_per_chunk = groups_per_source // chunks_per_source
    @flyc.kernel(
        name=(
            f"prepared_chunk_ag_s{source_count}b{bytes_per_source}"
            f"c{chunks_per_source}g{block_count}t{total_threads}"
            f"nt{cache_modifier}_v2"
        ),
        known_block_size=[total_threads, 1, 1],
    )
    def kernel(
        dst: fx.Tensor,
        ready_mask: fx.Tensor,
        chunk_done: fx.Tensor,
        peer_rank_data: fx.Int64,
        local_rank: fx.Int32,
    ):
        block = fx.block_idx.x
        source = fx.thread_idx.x // fx.Int32(threads_per_source)
        lane = fx.thread_idx.x % fx.Int32(threads_per_source)
        peer_ptrs_rsrc = _make_buffer_from_addr(
            peer_rank_data,
            fx.Int64,
            num_records_bytes=source_count * 8,
        )
        peer_source_addr = fx.Int64(
            _buffer_load(peer_ptrs_rsrc, source, fx.Int64)
        )
        src_rsrc = _make_buffer_from_addr(
            peer_source_addr,
            fx.Int32,
            4,
            num_records_bytes=bytes_per_source,
        )
        dst_rsrc = _make_buffer(
            dst,
            fx.Int32,
            4,
            num_records_bytes=source_count * bytes_per_source,
        )
        first = block * fx.Int32(threads_per_source) + lane
        step = fx.Int32(block_count * threads_per_source)
        for chunk in range_constexpr(chunks_per_source):
            chunk_group_base = fx.Int32(chunk * groups_per_chunk)
            if source != local_rank:
                for chunk_group in range(first, groups_per_chunk, step):
                    value = _buffer_load(
                        src_rsrc,
                        chunk_group_base + chunk_group,
                        fx.Int32,
                        4,
                        cache_modifier=cache_modifier,
                    )
                    dst_group = (
                        (fx.Int32(chunk * source_count) + source)
                        * fx.Int32(groups_per_chunk)
                        + chunk_group
                    )
                    _buffer_store(
                        dst_rsrc,
                        dst_group,
                        value,
                        fx.Int32,
                        4,
                        cache_modifier=cache_modifier,
                    )
            fx.rocdl.s_waitcnt(0)
            fx.barrier()
            if fx.thread_idx.x == fx.Int32(0):
                done_addr = (
                    fx.Int64(fx.ptrtoint(fx.get_iter(chunk_done)))
                    + fx.Int64(chunk) * fx.Int64(4)
                )
                completed = fx.Int32(
                    _atomic_add_i32_agent_acq_rel(done_addr, fx.Int32(1))
                )
                if completed + fx.Int32(1) == fx.Int32(block_count):
                    comm_ops.fence_system_release()
                    ready_addr = fx.Int64(
                        fx.ptrtoint(fx.get_iter(ready_mask))
                    )
                    comm_ops.atomic_add_system(
                        ready_addr, fx.Int32(1 << chunk)
                    )

    @flyc.jit
    def launch(
        dst: fx.Tensor,
        ready_mask: fx.Tensor,
        chunk_done: fx.Tensor,
        peer_rank_data: fx.Int64,
        local_rank: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(dst, ready_mask, chunk_done, peer_rank_data, local_rank).launch(
            grid=(block_count, 1, 1),
            block=(total_threads, 1, 1),
            stream=stream,
        )

    return launch


def prepared_chunk_allgather_kernel(
    dst,
    ready_mask,
    chunk_done,
    *,
    peer_rank_data: int,
    local_rank: int,
    source_count: int,
    bytes_per_source: int,
    chunks_per_source: int,
    block_count: int = 80,
    total_threads: int = 512,
    cache_modifier: int = 0,
    stream=None,
):
    """Gather all prepared peers and publish one ready bit per K chunk."""
    source_count = int(source_count)
    bytes_per_source = int(bytes_per_source)
    chunks_per_source = int(chunks_per_source)
    block_count = int(block_count)
    total_threads = int(total_threads)
    if (
        source_count <= 1
        or chunks_per_source <= 0
        or chunks_per_source > 32
        or block_count <= 0
        or total_threads <= 0
        or total_threads % source_count
        or bytes_per_source <= 0
        or bytes_per_source % (16 * chunks_per_source)
    ):
        raise ValueError("chunk all-gather geometry is invalid")
    if dst.dtype != torch.uint8 or not dst.is_contiguous():
        raise ValueError("chunk all-gather destination must be contiguous uint8")
    if ready_mask.dtype != torch.int32 or ready_mask.numel() < 1:
        raise ValueError("chunk all-gather ready mask must be one int32 word")
    if chunk_done.dtype != torch.int32 or chunk_done.numel() < chunks_per_source:
        raise ValueError("chunk all-gather needs one completion word per chunk")
    if dst.numel() < source_count * bytes_per_source:
        raise ValueError("chunk all-gather destination is too small")
    if int(peer_rank_data) <= 0:
        raise ValueError("chunk all-gather RankData address must be valid")
    if not 0 <= int(local_rank) < source_count:
        raise ValueError("chunk all-gather local rank is invalid")
    if stream is None:
        stream = torch.cuda.current_stream(dst.device)
    launch = compile_prepared_chunk_allgather(
        source_count,
        bytes_per_source,
        chunks_per_source,
        block_count,
        total_threads,
        int(cache_modifier),
    )
    _run_compiled(
        launch,
        dst,
        ready_mask,
        chunk_done,
        fx.Int64(int(peer_rank_data)),
        fx.Int32(int(local_rank)),
        fx.Stream(stream),
    )


@functools.cache
def compile_prepared_peer_pull_started_wait(expected: int):
    """Compile a one-thread launch handshake for the peer-pull grid."""
    expected = int(expected)

    @flyc.kernel(
        name=f"prepared_peer_pull_started_wait_e{expected}_v1",
        known_block_size=[1, 1, 1],
    )
    def kernel(started: fx.Tensor):
        started_addr = fx.Int64(fx.ptrtoint(fx.get_iter(started)))
        value = fx.Int32(_load_i32_agent_acquire(started_addr))
        while value != fx.Int32(expected):
            value = fx.Int32(_load_i32_agent_acquire(started_addr))

    @flyc.jit
    def launch(started: fx.Tensor, stream: fx.Stream):
        kernel(started).launch(
            grid=(1, 1, 1), block=(1, 1, 1), stream=stream
        )

    return launch


def prepared_peer_pull_started_wait_kernel(
    started, *, expected: int, stream=None
):
    """Wait until every relay workgroup has begun before launching GEMM."""
    expected = int(expected)
    if started.dtype != torch.int32 or started.numel() < 1:
        raise ValueError("peer-pull started counter must contain one int32 word")
    if not started.is_contiguous() or expected <= 0:
        raise ValueError("peer-pull started wait arguments are invalid")
    if stream is None:
        stream = torch.cuda.current_stream(started.device)
    launch = compile_prepared_peer_pull_started_wait(expected)
    _run_compiled(launch, started, fx.Stream(stream))


@functools.cache
def compile_prepared_ready_mask_wait(expected_mask: int):
    """Compile a one-thread system-acquire wait for a cumulative ready mask."""
    expected_mask = int(expected_mask)

    @flyc.kernel(
        name=f"prepared_ready_mask_wait_m{expected_mask & 0xFFFFFFFF:x}_v3",
        known_block_size=[1, 1, 1],
    )
    def kernel(ready_mask: fx.Tensor):
        ready_addr = fx.Int64(fx.ptrtoint(fx.get_iter(ready_mask)))
        value = fx.Int32(comm_ops.load_i32_system_acquire(ready_addr))
        while (value & fx.Int32(expected_mask)) != fx.Int32(expected_mask):
            fx.rocdl.s_sleep(fx.Int32(127))
            value = fx.Int32(comm_ops.load_i32_system_acquire(ready_addr))

    @flyc.jit
    def launch(ready_mask: fx.Tensor, stream: fx.Stream):
        kernel(ready_mask).launch(
            grid=(1, 1, 1), block=(1, 1, 1), stream=stream
        )

    return launch


def prepared_ready_mask_wait_kernel(
    ready_mask, *, expected_mask: int, stream=None
):
    """Wait for a cumulative ready mask without occupying GEMM workgroups."""
    expected_mask = int(expected_mask)
    if ready_mask.dtype != torch.int32 or ready_mask.numel() < 1:
        raise ValueError("ready mask wait requires one int32 word")
    if not ready_mask.is_contiguous() or expected_mask == 0:
        raise ValueError("ready mask wait arguments are invalid")
    if stream is None:
        stream = torch.cuda.current_stream(ready_mask.device)
    launch = compile_prepared_ready_mask_wait(expected_mask)
    _run_compiled(launch, ready_mask, fx.Stream(stream))


@functools.cache
def compile_prepared_source_slot_acquire(
    consumer_count: int,
    slot_count: int,
    slot_stride: int,
    consumer_done_offset: int,
    epoch_from_tensor: bool,
):
    """Compile producer-side slot reuse backpressure."""

    @flyc.kernel(
        name=(
            f"prepared_source_slot_acquire_c{consumer_count}s{slot_count}"
            f"st{slot_stride}d{consumer_done_offset}et{int(epoch_from_tensor)}"
        ),
        known_block_size=[1, 1, 1],
    )
    def kernel(
        workspace: fx.Tensor,
        epoch_value: fx.Tensor,
        epoch: fx.Int32,
        delay_ticks: fx.Int64,
    ):
        if const_expr(epoch_from_tensor):
            epoch_rsrc = _make_buffer(epoch_value, fx.Int32)
            current_epoch = fx.Int32(
                _buffer_load(epoch_rsrc, fx.Int32(0), fx.Int32)
            )
        else:
            current_epoch = epoch
        workspace_addr = fx.Int64(fx.ptrtoint(fx.get_iter(workspace)))
        slot = (current_epoch - fx.Int32(1)) % fx.Int32(slot_count)
        slot_addr = workspace_addr + fx.Int64(slot) * fx.Int64(slot_stride)
        if delay_ticks > fx.Int64(0):
            delay_begin = _read_global_timer()
            delay_now = _read_global_timer()
            while delay_now - delay_begin < delay_ticks:
                delay_now = _read_global_timer()
        if current_epoch > fx.Int32(slot_count):
            previous_epoch = current_epoch - fx.Int32(slot_count)
            consumer = fx.Int32(0)
            while consumer < fx.Int32(consumer_count):
                done_addr = (
                    slot_addr
                    + fx.Int64(consumer_done_offset)
                    + fx.Int64(consumer) * fx.Int64(4)
                )
                done_epoch = fx.Int32(
                    comm_ops.load_i32_system_acquire(done_addr)
                )
                while done_epoch != previous_epoch:
                    done_epoch = fx.Int32(
                        comm_ops.load_i32_system_acquire(done_addr)
                    )
                consumer = consumer + fx.Int32(1)
            comm_ops.fence_system_acquire()

    @flyc.jit
    def launch(
        workspace: fx.Tensor,
        epoch_value: fx.Tensor,
        epoch: fx.Int32,
        delay_ticks: fx.Int64,
        stream: fx.Stream,
    ):
        kernel(workspace, epoch_value, epoch, delay_ticks).launch(
            grid=(1, 1, 1), block=(1, 1, 1), stream=stream
        )

    return launch


def prepared_source_slot_acquire_kernel(
    workspace,
    *,
    consumer_count: int,
    slot_count: int,
    slot_stride: int,
    consumer_done_offset: int,
    epoch: int = 1,
    epoch_tensor=None,
    delay_ticks: int = 0,
    stream=None,
):
    """Wait until every consumer has released the epoch-selected slot."""
    if workspace.dtype != torch.uint8 or not workspace.is_contiguous():
        raise ValueError("producer workspace must be contiguous uint8")
    if epoch_tensor is not None and (
        epoch_tensor.dtype != torch.int32
        or epoch_tensor.numel() < 1
        or epoch_tensor.device != workspace.device
    ):
        raise ValueError("producer epoch tensor must be one device int32")
    consumer_count = int(consumer_count)
    slot_count = int(slot_count)
    slot_stride = int(slot_stride)
    consumer_done_offset = int(consumer_done_offset)
    delay_ticks = int(delay_ticks)
    if (
        consumer_count <= 0
        or slot_count <= 0
        or slot_stride <= 0
        or consumer_done_offset < 0
        or delay_ticks < 0
    ):
        raise ValueError("producer slot acquire layout is invalid")
    if stream is None:
        stream = torch.cuda.current_stream(workspace.device)
    launch = compile_prepared_source_slot_acquire(
        consumer_count,
        slot_count,
        slot_stride,
        consumer_done_offset,
        epoch_tensor is not None,
    )
    _run_compiled(
        launch,
        workspace,
        epoch_tensor if epoch_tensor is not None else workspace,
        fx.Int32(int(epoch)),
        fx.Int64(delay_ticks),
        fx.Stream(stream),
    )


@functools.cache
def compile_prepared_source_slot_ready_publish(
    slot_count: int,
    slot_stride: int,
    ready_offset: int,
    epoch_from_tensor: bool,
):
    """Compile ready release for a device-selected producer slot."""

    @flyc.kernel(
        name=(
            f"prepared_source_slot_ready_s{slot_count}st{slot_stride}"
            f"r{ready_offset}et{int(epoch_from_tensor)}"
        ),
        known_block_size=[1, 1, 1],
    )
    def kernel(
        workspace: fx.Tensor,
        epoch_value: fx.Tensor,
        epoch: fx.Int32,
    ):
        if const_expr(epoch_from_tensor):
            epoch_rsrc = _make_buffer(epoch_value, fx.Int32)
            current_epoch = fx.Int32(
                _buffer_load(epoch_rsrc, fx.Int32(0), fx.Int32)
            )
        else:
            current_epoch = epoch
        workspace_addr = fx.Int64(fx.ptrtoint(fx.get_iter(workspace)))
        slot = (current_epoch - fx.Int32(1)) % fx.Int32(slot_count)
        comm_ops.store_i32_system(
            workspace_addr
            + fx.Int64(slot) * fx.Int64(slot_stride)
            + fx.Int64(ready_offset),
            fx.Int32(0),
            current_epoch,
        )

    @flyc.jit
    def launch(
        workspace: fx.Tensor,
        epoch_value: fx.Tensor,
        epoch: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(workspace, epoch_value, epoch).launch(
            grid=(1, 1, 1), block=(1, 1, 1), stream=stream
        )

    return launch


def prepared_source_slot_ready_publish_kernel(
    workspace,
    *,
    slot_count: int,
    slot_stride: int,
    ready_offset: int,
    epoch: int = 1,
    epoch_tensor=None,
    stream=None,
):
    """System-release ready for the epoch-selected source slot."""
    if workspace.dtype != torch.uint8 or not workspace.is_contiguous():
        raise ValueError("producer workspace must be contiguous uint8")
    if epoch_tensor is not None and (
        epoch_tensor.dtype != torch.int32
        or epoch_tensor.numel() < 1
        or epoch_tensor.device != workspace.device
    ):
        raise ValueError("producer epoch tensor must be one device int32")
    slot_count = int(slot_count)
    slot_stride = int(slot_stride)
    ready_offset = int(ready_offset)
    if slot_count <= 0 or slot_stride <= 0 or ready_offset < 0:
        raise ValueError("producer slot ready layout is invalid")
    if stream is None:
        stream = torch.cuda.current_stream(workspace.device)
    launch = compile_prepared_source_slot_ready_publish(
        slot_count, slot_stride, ready_offset, epoch_tensor is not None
    )
    _run_compiled(
        launch,
        workspace,
        epoch_tensor if epoch_tensor is not None else workspace,
        fx.Int32(int(epoch)),
        fx.Stream(stream),
    )


@functools.cache
def compile_prepared_source_slot_route_descriptors(
    slot_count: int,
    slot_stride: int,
    metadata_offset: int,
    tiles_per_source: int,
    tile_m: int,
    topk: int,
    expert_count: int,
    epoch_from_tensor: bool,
):
    """Compile source-local top-k to tile descriptor projection."""

    @flyc.kernel(
        name=(
            f"prepared_source_route_desc_s{slot_count}st{slot_stride}"
            f"m{metadata_offset}t{tiles_per_source}tm{tile_m}"
            f"k{topk}e{expert_count}et{int(epoch_from_tensor)}"
        ),
        known_block_size=[256, 1, 1],
    )
    def kernel(
        topk_ids: fx.Tensor,
        workspace: fx.Tensor,
        epoch_value: fx.Tensor,
        epoch: fx.Int32,
    ):
        if const_expr(epoch_from_tensor):
            epoch_rsrc = _make_buffer(epoch_value, fx.Int32)
            current_epoch = fx.Int32(
                _buffer_load(epoch_rsrc, fx.Int32(0), fx.Int32)
            )
        else:
            current_epoch = epoch
        slot = (current_epoch - fx.Int32(1)) % fx.Int32(slot_count)
        workspace_addr = fx.Int64(fx.ptrtoint(fx.get_iter(workspace)))
        descriptor_addr = (
            workspace_addr
            + fx.Int64(slot) * fx.Int64(slot_stride)
            + fx.Int64(metadata_offset)
        )
        descriptor_rsrc = _make_buffer_from_addr(
            descriptor_addr,
            fx.Int32,
            num_records_bytes=tiles_per_source * 8,
        )
        topk_rsrc = _make_buffer(topk_ids, fx.Int32)
        tile = fx.thread_idx.x
        if tile < fx.Int32(tiles_per_source):
            route = tile * fx.Int32(tile_m * topk)
            expert = fx.Int32(
                _buffer_load(topk_rsrc, route, fx.Int32)
            ) % fx.Int32(expert_count)
            _buffer_store(
                descriptor_rsrc,
                tile,
                tile * fx.Int32(tile_m),
                fx.Int32,
            )
            _buffer_store(
                descriptor_rsrc,
                fx.Int32(tiles_per_source) + tile,
                expert,
                fx.Int32,
            )

    @flyc.jit
    def launch(
        topk_ids: fx.Tensor,
        workspace: fx.Tensor,
        epoch_value: fx.Tensor,
        epoch: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(topk_ids, workspace, epoch_value, epoch).launch(
            grid=(1, 1, 1), block=(256, 1, 1), stream=stream
        )

    return launch


def prepared_source_slot_route_descriptors_kernel(
    topk_ids,
    workspace,
    *,
    slot_count: int,
    slot_stride: int,
    metadata_offset: int,
    tiles_per_source: int,
    tile_m: int,
    topk: int,
    expert_count: int,
    epoch: int = 1,
    epoch_tensor=None,
    stream=None,
):
    """Generate epoch-selected row/expert descriptors from source-local top-k."""
    if topk_ids.dtype != torch.int32 or not topk_ids.is_contiguous():
        raise ValueError("source route ids must be contiguous int32")
    if workspace.dtype != torch.uint8 or not workspace.is_contiguous():
        raise ValueError("producer workspace must be contiguous uint8")
    if topk_ids.device != workspace.device:
        raise ValueError("source route ids and workspace must share one device")
    if epoch_tensor is not None and (
        epoch_tensor.dtype != torch.int32
        or epoch_tensor.numel() < 1
        or epoch_tensor.device != workspace.device
    ):
        raise ValueError("producer epoch tensor must be one device int32")
    slot_count = int(slot_count)
    slot_stride = int(slot_stride)
    metadata_offset = int(metadata_offset)
    tiles_per_source = int(tiles_per_source)
    tile_m = int(tile_m)
    topk = int(topk)
    expert_count = int(expert_count)
    if (
        slot_count <= 0
        or slot_stride <= 0
        or metadata_offset < 0
        or metadata_offset % 4
        or not 0 < tiles_per_source <= 256
        or tile_m <= 0
        or topk <= 0
        or expert_count <= 0
        or topk_ids.numel() < tiles_per_source * tile_m * topk
        or metadata_offset + tiles_per_source * 8 > slot_stride
    ):
        raise ValueError("source route descriptor layout is invalid")
    if stream is None:
        stream = torch.cuda.current_stream(workspace.device)
    launch = compile_prepared_source_slot_route_descriptors(
        slot_count,
        slot_stride,
        metadata_offset,
        tiles_per_source,
        tile_m,
        topk,
        expert_count,
        epoch_tensor is not None,
    )
    _run_compiled(
        launch,
        topk_ids,
        workspace,
        epoch_tensor if epoch_tensor is not None else workspace,
        fx.Int32(int(epoch)),
        fx.Stream(stream),
    )


# fmt: off
@functools.cache
def compile_prepared_gr_overlap(
    *, model_dim: int, inter_dim: int, expert_offset: int = 0,
    sort_block_m: int = 32, tile_n: int = 256, tile_k: int = 256,
    num_waves: int = 4, relay_repeats: int = 1,
    pipe_weights: bool = True, mfma_amajor: bool = False,
    swizzle_a: bool = True, async_a_copy: bool = False,
    use_tile_resource: bool = True, waves_per_eu_hint: int = 2,
    b_cache_modifier: int = 0, swiglu_limit: float = 0.0,
    wait_ready: bool = False, publish_ready: bool = False,
    source_count: int = 1, sequential_sources: bool = False,
    record_timeline: bool = False, epoch_from_tensor: bool = False,
    parallel_source_relay: bool = False,
    peer_source_table: bool = False,
    peer_rank_data_table: bool = False,
    wait_peer_ready: bool = False,
    epoch_source_done: bool = False,
    peer_slot_count: int = 1,
    publish_consumer_done: bool = False,
    relay_descriptor_sources: int = 0,
    relay_metadata_offset: int = 0,
    relay_metadata_bytes_per_source: int = 0,
    relay_descriptor_tiles_per_source: int = 0,
    dynamic_g_queue: bool = False,
    donate_relay: bool = False,
):
    # fmt: on
    """Compile one binary containing persistent GEMM1 and relay-copy roles."""
    num_waves = int(num_waves)
    relay_repeats = int(relay_repeats)
    if num_waves <= 1:
        raise ValueError("num_waves must be greater than one")
    if not 1 <= waves_per_eu_hint <= 4:
        raise ValueError("waves_per_eu_hint must be in [1, 4]")
    if tile_n % num_waves or (2 * inter_dim) % tile_n:
        raise ValueError("tile_n must divide 2*inter_dim and num_waves")
    if tile_k != 256 or model_dim % tile_k:
        raise ValueError("the proof requires tile_k=256 dividing model_dim")
    if relay_repeats <= 0:
        raise ValueError("relay_repeats must be positive")
    if source_count <= 0:
        raise ValueError("source_count must be positive")
    if sequential_sources and relay_repeats != 1:
        raise ValueError("sequential source proof requires relay_repeats=1")
    if relay_descriptor_sources < 0 or relay_descriptor_sources > source_count:
        raise ValueError("relay descriptor source count is invalid")
    if relay_descriptor_sources and (
        relay_metadata_offset < 0
        or relay_metadata_offset % 4
        or relay_metadata_bytes_per_source <= 0
        or relay_metadata_bytes_per_source % 4
        or relay_descriptor_tiles_per_source <= 0
    ):
        raise ValueError("relay descriptor layout is invalid")
    if donate_relay and not dynamic_g_queue:
        raise ValueError("relay donation requires the dynamic GEMM queue")
    if dynamic_g_queue and (wait_ready or record_timeline):
        raise ValueError(
            "the first dynamic-queue proof excludes ready waits and timelines"
        )

    n_per_wave = tile_n // num_waves
    n_tiles = (2 * inter_dim) // tile_n
    m_repeat = sort_block_m // 16
    num_acc_n = n_per_wave // 16
    if num_acc_n % 2 or m_repeat % 2:
        raise ValueError("the selected M/N tile is incompatible with GEMM1")

    a_k_step_bytes = tile_k
    k_iters = model_dim // tile_k
    total_threads = num_waves * 64
    a_lds_size = sort_block_m * a_k_step_bytes
    a_lds_i32 = a_lds_size // 4
    cs_tile_n = tile_n // 2
    lds_pool_bytes = max(2 * a_lds_size, sort_block_m * cs_tile_n * 4)
    n_scale_bytes = sort_block_m * (model_dim // 32)

    @fx.struct
    class SharedStorage:
        pool: fx.Array[fx.Int8, lds_pool_bytes, 16]
        A_scale: fx.Array[fx.Int8, n_scale_bytes, 16]

    kernel_name = (
        f"prepared_gr_overlap_m{model_dim}_n{inter_dim}"
        f"_t{sort_block_m}x{tile_n}x{tile_k}_w{num_waves}"
        f"_rr{relay_repeats}_pw{int(pipe_weights)}ma{int(mfma_amajor)}"
        f"sw{int(swizzle_a)}aa{int(async_a_copy)}"
        f"tr{int(use_tile_resource)}wpe{waves_per_eu_hint}"
        f"_wr{int(wait_ready)}pr{int(publish_ready)}"
        f"s{source_count}ss{int(sequential_sources)}"
        f"tl{int(record_timeline)}et{int(epoch_from_tensor)}"
        f"mr{int(parallel_source_relay)}pt{int(peer_source_table)}"
        f"rd{int(peer_rank_data_table)}pwr{int(wait_peer_ready)}"
        f"esd{int(epoch_source_done)}ps{peer_slot_count}"
        f"pcd{int(publish_consumer_done)}"
        f"rds{relay_descriptor_sources}rmo{relay_metadata_offset}"
        f"rmp{relay_metadata_bytes_per_source}rdt{relay_descriptor_tiles_per_source}"
        f"dq{int(dynamic_g_queue)}dr{int(donate_relay)}"
        f"_v23"
    )

    @flyc.kernel(name=kernel_name, known_block_size=[total_threads, 1, 1])
    def kernel(
        out: fx.Tensor,
        x: fx.Tensor,
        w: fx.Tensor,
        scale_x: fx.Tensor,
        scale_w: fx.Tensor,
        tile_row_base: fx.Tensor,
        expert_ids: fx.Tensor,
        out_scale: fx.Tensor,
        relay_src: fx.Tensor,
        relay_dst: fx.Tensor,
        relay_peer_ptrs: fx.Tensor,
        relay_peer_rank_data: fx.Int64,
        state: fx.Tensor,
        ready: fx.Tensor,
        source_done: fx.Tensor,
        timeline: fx.Tensor,
        epoch_value: fx.Tensor,
        num_valid: fx.Int32,
        g_workers: fx.Int32,
        r_workers: fx.Int32,
        relay_stride: fx.Int32,
        relay_nbytes: fx.Int32,
        relay_value_nbytes: fx.Int32,
        relay_scale_nbytes: fx.Int32,
        epoch: fx.Int32,
        enable_wait: fx.Int32,
        enable_timeline: fx.Int32,
        enable_relay_descriptors: fx.Int32,
        peer_rank_offset: fx.Int32,
        peer_ready_offset: fx.Int64,
        peer_slot_stride: fx.Int64,
        peer_consumer_done_offset: fx.Int64,
    ):
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        a_buf = lds.pool
        a_scale_lds = lds.A_scale
        c_tile = _LdsF32View(fx.recast_iter(fx.Float32, lds.pool.ptr))

        w_rsrc = _make_buffer(w, fx.Int32, 4)
        sx_rsrc = _make_buffer(scale_x, fx.Int32, 4)
        sw_rsrc = _make_buffer(scale_w, fx.Int32)
        trb_rsrc = _make_buffer(tile_row_base, fx.Int32)
        expert_rsrc = _make_buffer(expert_ids, fx.Int32)
        relay_src_rsrc = _make_buffer(relay_src, fx.Int32, 4)
        relay_dst_rsrc = _make_buffer(relay_dst, fx.Int32, 4)
        relay_descriptor_rsrc = _make_buffer(relay_dst, fx.Int32)
        if const_expr(peer_rank_data_table):
            relay_peer_ptrs_rsrc = _make_buffer_from_addr(
                relay_peer_rank_data,
                fx.Int64,
                num_records_bytes=source_count * 8,
            )
        else:
            relay_peer_ptrs_rsrc = _make_buffer(
                relay_peer_ptrs, fx.Int64
            )
        if const_expr(use_tile_resource):
            out_rsrc = None
        else:
            out_rsrc = _make_buffer(
                out,
                fx.Int16,
                max_size=False,
                num_records_bytes=num_valid * fx.Int32(inter_dim),
            )
        scale_cols = (inter_dim // 32 + 7) // 8 * 8
        os_rsrc = _make_buffer(
            out_scale,
            fx.Int8,
            max_size=False,
            num_records_bytes=num_valid * fx.Int32(scale_cols) + fx.Int32(8192),
        )
        wave_id = fx.thread_idx.x // 64

        def resolve_relay_descriptor(m_tile):
            source = m_tile // fx.Int32(relay_descriptor_tiles_per_source)
            local_tile = (
                m_tile
                - source * fx.Int32(relay_descriptor_tiles_per_source)
            )
            tile_row_base = _buffer_load(trb_rsrc, m_tile, fx.Int32)
            expert = _buffer_load(expert_rsrc, m_tile, fx.Int32)
            if (source < fx.Int32(relay_descriptor_sources)) & (
                enable_relay_descriptors != fx.Int32(0)
            ):
                packet_word = fx.Int32(
                    relay_metadata_offset // 4
                ) + source * fx.Int32(relay_metadata_bytes_per_source // 4)
                local_row_base = _buffer_load(
                    relay_descriptor_rsrc,
                    packet_word + local_tile,
                    fx.Int32,
                )
                expert = _buffer_load(
                    relay_descriptor_rsrc,
                    packet_word
                    + fx.Int32(relay_descriptor_tiles_per_source)
                    + local_tile,
                    fx.Int32,
                )
                tile_row_base = (
                    source
                    * fx.Int32(
                        relay_descriptor_tiles_per_source * sort_block_m
                    )
                    + local_row_base
                )
            return tile_row_base, expert

        _, run_tile = build_fused_gemm1(
            x_tensor=x,
            w_rsrc=w_rsrc,
            sw_rsrc=sw_rsrc,
            sx_rsrc=sx_rsrc,
            out_rsrc=out_rsrc,
            os_rsrc=os_rsrc,
            trb_rsrc=trb_rsrc,
            expert_rsrc=expert_rsrc,
            out_tensor=out,
            a_buf=a_buf,
            a_scale_lds=a_scale_lds,
            c_tile=c_tile,
            model_dim=model_dim,
            inter_dim=inter_dim,
            sort_block_m=sort_block_m,
            tile_n=tile_n,
            num_waves=num_waves,
            n_per_wave=n_per_wave,
            wave_id=wave_id,
            m_repeat=m_repeat,
            num_acc_n=num_acc_n,
            a_k_step_bytes=a_k_step_bytes,
            total_threads=total_threads,
            k_iters=k_iters,
            a_lds_i32=a_lds_i32,
            n_tiles=n_tiles,
            expert_offset=expert_offset,
            b_cache_modifier=b_cache_modifier,
            swizzle_a=swizzle_a,
            pipe_weights=pipe_weights,
            mfma_amajor=mfma_amajor,
            async_a_copy=async_a_copy,
            use_tile_resource=use_tile_resource,
            swiglu_limit=swiglu_limit,
            descriptor_resolver=(
                resolve_relay_descriptor if relay_descriptor_sources else None
            ),
        )

        state_addr = fx.Int64(fx.ptrtoint(fx.get_iter(state)))
        ready_addr = fx.Int64(fx.ptrtoint(fx.get_iter(ready)))
        source_done_addr = fx.Int64(
            fx.ptrtoint(fx.get_iter(source_done))
        )
        timeline_addr = fx.Int64(fx.ptrtoint(fx.get_iter(timeline)))
        epoch_rsrc = _make_buffer(epoch_value, fx.Int32)

        def load_epoch():
            if const_expr(epoch_from_tensor):
                return fx.Int32(
                    _buffer_load(epoch_rsrc, fx.Int32(0), fx.Int32)
                )
            return epoch

        def state_addr_at(slot: int):
            return state_addr + fx.Int64(slot * 4)

        def state_add(slot: int, value: int):
            return comm_ops.atomic_add_agent(
                state_addr_at(slot), fx.Int32(value)
            )

        def mark_overlap_if_active(other_slot: int):
            other = fx.Int32(state_add(other_slot, 0))
            if other > fx.Int32(0):
                state_add(STATE_OVERLAP_SEEN, 1)

        def record_event(event: int, source, timestamp=None):
            slot = fx.Int64(event * source_count) + fx.Int64(source)
            if timestamp is None:
                timestamp = _read_global_timer()
            _store_i64(
                timeline_addr + slot * fx.Int64(8),
                timestamp,
            )

        wg = fx.block_idx.x
        relay_id = wg // relay_stride
        relay_slot = wg - relay_id * relay_stride
        is_relay = (relay_slot == fx.Int32(0)) & (relay_id < r_workers)

        def run_dynamic_g_work():
            if fx.thread_idx.x == fx.Int32(0):
                state_add(STATE_ACTIVE_G, 1)
                mark_overlap_if_active(STATE_ACTIVE_R)
            fx.barrier()

            total_work = (
                num_valid // fx.Int32(sort_block_m)
            ) * fx.Int32(n_tiles)
            work_scratch = fx.recast_iter(fx.Int32, a_buf.ptr)
            work_scratch_view = fx.make_view(
                work_scratch, fx.make_layout(1, 1)
            )
            consumer_active = fx.Int32(1) == fx.Int32(1)
            assigned = fx.Int32(0)
            while consumer_active:
                if fx.thread_idx.x == fx.Int32(0):
                    work = fx.Int32(
                        state_add(STATE_WORK_HEAD, 1)
                    )
                    fx.ptr_store(
                        Vec.from_elements([work], fx.Int32), work_scratch
                    )
                fx.barrier()
                work = Vec(work_scratch_view.load())[0]
                if fx.thread_idx.x == fx.Int32(0):
                    has_work = (work < total_work).select(
                        fx.Int32(1), fx.Int32(0)
                    )
                    fx.ptr_store(
                        Vec.from_elements([has_work], fx.Int32),
                        work_scratch,
                    )
                fx.barrier()
                has_work = Vec(work_scratch_view.load())[0]
                if has_work != fx.Int32(0):
                    run_tile(work)
                    assigned = assigned + fx.Int32(1)
                consumer_active = has_work != fx.Int32(0)

            fx.barrier()
            if fx.thread_idx.x == fx.Int32(0):
                state_add(STATE_GEMM_TILES, assigned)
                mark_overlap_if_active(STATE_ACTIVE_R)
                state_add(STATE_COMPLETED_G, 1)
                state_add(STATE_ACTIVE_G, -1)

        if is_relay:
            if fx.thread_idx.x == fx.Int32(0):
                state_add(STATE_ACTIVE_R, 1)
                mark_overlap_if_active(STATE_ACTIVE_G)
            fx.barrier()

            if const_expr(sequential_sources):
                value_groups_per_source = (
                    relay_value_nbytes
                    // fx.Int32(16 * source_count)
                )
                scale_groups_per_source = (
                    relay_scale_nbytes
                    // fx.Int32(16 * source_count)
                )
                scale_group_base = relay_value_nbytes // fx.Int32(16)
                metadata_groups_per_source = (
                    (relay_nbytes - relay_value_nbytes - relay_scale_nbytes)
                    // fx.Int32(16 * source_count)
                )
                metadata_group_base = (
                    relay_value_nbytes + relay_scale_nbytes
                ) // fx.Int32(16)
                for source_index in range_constexpr(source_count):
                    if const_expr(record_timeline):
                        if enable_timeline != fx.Int32(0):
                            if (
                                relay_id == fx.Int32(0)
                                and fx.thread_idx.x == fx.Int32(0)
                            ):
                                record_event(
                                    TIMELINE_R_COPY_BEGIN,
                                    source_index,
                                )
                    if const_expr(parallel_source_relay):
                        relay_lane = (
                            relay_id * fx.Int32(total_threads)
                            + fx.thread_idx.x
                        )
                        relay_step = r_workers * fx.Int32(total_threads)
                    else:
                        relay_lane = fx.thread_idx.x
                        relay_step = fx.Int32(total_threads)
                    if const_expr(peer_source_table):
                        peer_source_index = fx.Int32(source_index)
                        if const_expr(peer_rank_data_table):
                            peer_source_index = (
                                peer_source_index + peer_rank_offset
                            ) % fx.Int32(source_count)
                        peer_source_addr = fx.Int64(
                            _buffer_load(
                                relay_peer_ptrs_rsrc,
                                peer_source_index,
                                fx.Int64,
                            )
                        )
                        if const_expr(peer_slot_count > 1):
                            peer_slot = (
                                load_epoch() - fx.Int32(1)
                            ) % fx.Int32(peer_slot_count)
                            peer_source_addr = (
                                peer_source_addr
                                + fx.Int64(peer_slot) * peer_slot_stride
                        )
                        if const_expr(wait_peer_ready):
                            if enable_wait != fx.Int32(0):
                                producer_ready_addr = (
                                    peer_source_addr + peer_ready_offset
                                )
                                if fx.thread_idx.x == fx.Int32(0):
                                    producer_ready = fx.Int32(
                                        comm_ops.load_i32_system_acquire(
                                            producer_ready_addr
                                        )
                                    )
                                    expected_epoch = load_epoch()
                                    while producer_ready != expected_epoch:
                                        producer_ready = fx.Int32(
                                            comm_ops.load_i32_system_acquire(
                                                producer_ready_addr
                                            )
                                        )
                                fx.barrier()
                                comm_ops.fence_system_acquire()
                        peer_source_rsrc = _make_buffer_from_addr(
                            peer_source_addr,
                            fx.Int32,
                            4,
                            num_records_bytes=(
                                relay_nbytes // fx.Int32(source_count)
                            ),
                        )
                    value_begin = fx.Int32(source_index) * value_groups_per_source
                    for local_group in range(
                        relay_lane,
                        value_groups_per_source,
                        relay_step,
                    ):
                        value_group = value_begin + local_group
                        if const_expr(peer_source_table):
                            source_group = local_group
                            source_rsrc = peer_source_rsrc
                        else:
                            source_group = value_group
                            source_rsrc = relay_src_rsrc
                        value = _buffer_load(
                            source_rsrc, source_group, fx.Int32, 4
                        )
                        _buffer_store(
                            relay_dst_rsrc,
                            value_group,
                            value,
                            fx.Int32,
                            4,
                        )
                    scale_begin = (
                        scale_group_base
                        + fx.Int32(source_index) * scale_groups_per_source
                    )
                    for local_group in range(
                        relay_lane,
                        scale_groups_per_source,
                        relay_step,
                    ):
                        scale_group = scale_begin + local_group
                        if const_expr(peer_source_table):
                            source_group = (
                                value_groups_per_source + local_group
                            )
                            source_rsrc = peer_source_rsrc
                        else:
                            source_group = scale_group
                            source_rsrc = relay_src_rsrc
                        value = _buffer_load(
                            source_rsrc, source_group, fx.Int32, 4
                        )
                        _buffer_store(
                            relay_dst_rsrc,
                            scale_group,
                            value,
                            fx.Int32,
                            4,
                        )
                    metadata_begin = (
                        metadata_group_base
                        + fx.Int32(source_index) * metadata_groups_per_source
                    )
                    for local_group in range(
                        relay_lane,
                        metadata_groups_per_source,
                        relay_step,
                    ):
                        metadata_group = metadata_begin + local_group
                        if const_expr(peer_source_table):
                            source_group = (
                                value_groups_per_source
                                + scale_groups_per_source
                                + local_group
                            )
                            source_rsrc = peer_source_rsrc
                        else:
                            source_group = metadata_group
                            source_rsrc = relay_src_rsrc
                        value = _buffer_load(
                            source_rsrc, source_group, fx.Int32, 4
                        )
                        _buffer_store(
                            relay_dst_rsrc,
                            metadata_group,
                            value,
                            fx.Int32,
                            4,
                        )
                    fx.rocdl.s_waitcnt(0)
                    fx.barrier()
                    if fx.thread_idx.x == fx.Int32(0):
                        if const_expr(parallel_source_relay):
                            if const_expr(epoch_source_done):
                                expected_epoch = load_epoch()
                                worker_slot = (
                                    fx.Int32(source_index) * r_workers
                                    + relay_id
                                )
                                _store_i32_agent_release(
                                    source_done_addr
                                    + fx.Int64(worker_slot) * fx.Int64(4),
                                    expected_epoch,
                                )
                                is_publisher = relay_id == fx.Int32(0)
                                if is_publisher:
                                    worker = fx.Int32(0)
                                    while worker < r_workers:
                                        worker_ready_addr = (
                                            source_done_addr
                                            + fx.Int64(
                                                fx.Int32(source_index)
                                                * r_workers
                                                + worker
                                            )
                                            * fx.Int64(4)
                                        )
                                        worker_epoch = fx.Int32(
                                            _load_i32_agent_acquire(
                                                worker_ready_addr
                                            )
                                        )
                                        while worker_epoch != expected_epoch:
                                            worker_epoch = fx.Int32(
                                                _load_i32_agent_acquire(
                                                    worker_ready_addr
                                                )
                                            )
                                        worker = worker + fx.Int32(1)
                            else:
                                completed = fx.Int32(
                                    _atomic_add_i32_agent_acq_rel(
                                        source_done_addr
                                        + fx.Int64(source_index * 4),
                                        fx.Int32(1),
                                    )
                                )
                                is_publisher = (
                                    completed + fx.Int32(1) == r_workers
                                )
                            if is_publisher:
                                if const_expr(record_timeline):
                                    if enable_timeline != fx.Int32(0):
                                        record_event(
                                            TIMELINE_R_PUBLISH,
                                            source_index,
                                        )
                                if const_expr(publish_ready):
                                    _store_i32_agent_release(
                                        ready_addr
                                        + fx.Int64(source_index) * fx.Int64(4),
                                        load_epoch(),
                                    )
                                mark_overlap_if_active(STATE_ACTIVE_G)
                                state_add(STATE_RELAY_PASSES, 1)
                                if const_expr(publish_consumer_done):
                                    comm_ops.store_i32_system(
                                        peer_source_addr
                                        + peer_consumer_done_offset
                                        + fx.Int64(peer_rank_offset)
                                        * fx.Int64(4),
                                        fx.Int32(0),
                                        load_epoch(),
                                    )
                        else:
                            if const_expr(record_timeline):
                                if enable_timeline != fx.Int32(0):
                                    record_event(
                                        TIMELINE_R_PUBLISH,
                                        source_index,
                                    )
                            if const_expr(publish_ready):
                                _store_i32_agent_release(
                                    ready_addr
                                    + fx.Int64(source_index) * fx.Int64(4),
                                    load_epoch(),
                                )
                            mark_overlap_if_active(STATE_ACTIVE_G)
                            state_add(STATE_RELAY_PASSES, 1)
                    fx.barrier()
            else:
                groups = relay_nbytes // fx.Int32(16)
                first = relay_id * fx.Int32(total_threads) + fx.thread_idx.x
                step = r_workers * fx.Int32(total_threads)
                for _repeat in range_constexpr(relay_repeats):
                    for group in range(first, groups, step):
                        value = _buffer_load(
                            relay_src_rsrc, group, fx.Int32, 4
                        )
                        _buffer_store(
                            relay_dst_rsrc, group, value, fx.Int32, 4
                        )
                    fx.rocdl.s_waitcnt(0)
                    fx.barrier()
                    if fx.thread_idx.x == fx.Int32(0):
                        mark_overlap_if_active(STATE_ACTIVE_G)
                        state_add(STATE_RELAY_PASSES, 1)

            fx.barrier()
            if fx.thread_idx.x == fx.Int32(0):
                if const_expr(publish_ready and not sequential_sources):
                    _store_i32_agent_release(
                        ready_addr + fx.Int64(relay_id) * fx.Int64(4),
                        load_epoch(),
                    )
                mark_overlap_if_active(STATE_ACTIVE_G)
                state_add(STATE_COMPLETED_R, 1)
                state_add(STATE_ACTIVE_R, -1)
            if const_expr(donate_relay):
                run_dynamic_g_work()
        else:
            relay_before = relay_id + fx.Int32(1)
            relay_before = (relay_before < r_workers).select(
                relay_before, r_workers
            )
            g_worker = wg - relay_before

            if const_expr(dynamic_g_queue):
                run_dynamic_g_work()
            else:
                if fx.thread_idx.x == fx.Int32(0):
                    state_add(STATE_ACTIVE_G, 1)
                    mark_overlap_if_active(STATE_ACTIVE_R)
                fx.barrier()

                total_work = (
                    num_valid // fx.Int32(sort_block_m)
                ) * fx.Int32(n_tiles)
                tiles_per_source = (
                    num_valid // fx.Int32(sort_block_m * source_count)
                )
                for flat in range(g_worker, total_work, g_workers):
                    if const_expr(wait_ready):
                        m_tile = flat // fx.Int32(n_tiles)
                        source = m_tile // tiles_per_source
                        previous_flat = flat - g_workers
                        previous_m_tile = previous_flat // fx.Int32(n_tiles)
                        previous_source = previous_m_tile // tiles_per_source
                        source_changed = (flat == g_worker) | (
                            source != previous_source
                        )
                        if source_changed:
                            if enable_wait != fx.Int32(0):
                                source_ready_addr = (
                                    ready_addr
                                    + fx.Int64(source) * fx.Int64(4)
                                )
                                ready_value = fx.Int32(0)
                                if fx.thread_idx.x == fx.Int32(0):
                                    expected_epoch = load_epoch()
                                    ready_value = fx.Int32(
                                        _load_i32_agent_acquire(
                                            source_ready_addr
                                        )
                                    )
                                    while ready_value != expected_epoch:
                                        ready_value = fx.Int32(
                                            _load_i32_agent_acquire(
                                                source_ready_addr
                                            )
                                        )
                                fx.barrier()
                                if const_expr(record_timeline):
                                    if enable_timeline != fx.Int32(0):
                                        if fx.thread_idx.x == fx.Int32(0):
                                            record_event(
                                                TIMELINE_G_BEGIN,
                                                source,
                                            )
                    run_tile(flat)
                    if const_expr(record_timeline):
                        if enable_timeline != fx.Int32(0):
                            if fx.thread_idx.x == fx.Int32(0):
                                record_event(TIMELINE_G_END, source)

                fx.barrier()
                if fx.thread_idx.x == fx.Int32(0):
                    remaining = total_work - g_worker
                    assigned = (
                        remaining + g_workers - fx.Int32(1)
                    ) // g_workers
                    assigned = (g_worker < total_work).select(
                        assigned, fx.Int32(0)
                    )
                    state_add(STATE_GEMM_TILES, assigned)
                    mark_overlap_if_active(STATE_ACTIVE_R)
                    state_add(STATE_COMPLETED_G, 1)
                    state_add(STATE_ACTIVE_G, -1)

    @flyc.jit
    def launch(
        out: fx.Tensor,
        x: fx.Tensor,
        w: fx.Tensor,
        scale_x: fx.Tensor,
        scale_w: fx.Tensor,
        tile_row_base: fx.Tensor,
        expert_ids: fx.Tensor,
        out_scale: fx.Tensor,
        relay_src: fx.Tensor,
        relay_dst: fx.Tensor,
        relay_peer_ptrs: fx.Tensor,
        relay_peer_rank_data: fx.Int64,
        state: fx.Tensor,
        ready: fx.Tensor,
        source_done: fx.Tensor,
        timeline: fx.Tensor,
        epoch_value: fx.Tensor,
        num_valid: fx.Int32,
        g_workers: fx.Int32,
        r_workers: fx.Int32,
        relay_stride: fx.Int32,
        relay_nbytes: fx.Int32,
        relay_value_nbytes: fx.Int32,
        relay_scale_nbytes: fx.Int32,
        epoch: fx.Int32,
        enable_wait: fx.Int32,
        enable_timeline: fx.Int32,
        enable_relay_descriptors: fx.Int32,
        peer_rank_offset: fx.Int32,
        peer_ready_offset: fx.Int64,
        peer_slot_stride: fx.Int64,
        peer_consumer_done_offset: fx.Int64,
        launch_workers: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            out,
            x,
            w,
            scale_x,
            scale_w,
            tile_row_base,
            expert_ids,
            out_scale,
            relay_src,
            relay_dst,
            relay_peer_ptrs,
            relay_peer_rank_data,
            state,
            ready,
            source_done,
            timeline,
            epoch_value,
            num_valid,
            g_workers,
            r_workers,
            relay_stride,
            relay_nbytes,
            relay_value_nbytes,
            relay_scale_nbytes,
            epoch,
            enable_wait,
            enable_timeline,
            enable_relay_descriptors,
            peer_rank_offset,
            peer_ready_offset,
            peer_slot_stride,
            peer_consumer_done_offset,
            value_attrs={
                "rocdl.waves_per_eu": waves_per_eu_hint,
                "rocdl.flat_work_group_size": f"{total_threads},{total_threads}",
            },
        ).launch(
            grid=(fx.Int64(launch_workers), 1, 1),
            block=(total_threads, 1, 1),
            stream=stream,
        )

    return launch


# fmt: off
def prepared_gr_overlap_kernel(
    out, x, w, scale_x, scale_w, tile_row_base, expert_ids, out_scale,
    relay_src, relay_dst, state, ready, num_valid, stream, *,
    g_workers: int, r_workers: int, relay_stride: int,
    model_dim: int, inter_dim: int, expert_offset: int = 0,
    sort_block_m: int = 32, tile_n: int = 256, tile_k: int = 256,
    num_waves: int = 4, relay_repeats: int = 1,
    pipe_weights: bool = True, mfma_amajor: bool = False,
    swizzle_a: bool = True, async_a_copy: bool = False,
    use_tile_resource: bool = True, waves_per_eu_hint: int = 2,
    b_cache_modifier: int = 0, swiglu_limit: float = 0.0,
    wait_ready: bool = False, publish_ready: bool = False,
    source_count: int = 1, sequential_sources: bool = False,
    relay_value_nbytes: int | None = None,
    relay_scale_nbytes: int | None = None,
    timeline=None, record_timeline: bool = False,
    epoch: int = 1, epoch_tensor=None,
    source_done=None,
    relay_peer_ptrs=None,
    relay_peer_rank_data: int | None = None,
    peer_rank_offset: int = 0,
    peer_ready_offset: int | None = None,
    peer_slot_count: int = 1,
    peer_slot_stride: int = 0,
    peer_consumer_done_offset: int | None = None,
    epoch_source_done: bool = False,
    relay_descriptor_sources: int = 0,
    relay_metadata_offset: int = 0,
    relay_metadata_bytes_per_source: int = 0,
    relay_descriptor_tiles_per_source: int = 0,
    dynamic_g_queue: bool = False,
    donate_relay: bool = False,
    enable_wait: bool = True, enable_timeline: bool = True,
    enable_relay_descriptors: bool = True,
):
    # fmt: on
    """Launch the prepared overlap proof and return ``(out, out_scale)``."""
    num_valid = int(num_valid)
    g_workers = int(g_workers)
    r_workers = int(r_workers)
    relay_stride = int(relay_stride)
    if num_valid <= 0 or num_valid % int(sort_block_m):
        raise ValueError("num_valid must be positive and tile aligned")
    if g_workers < 0 or r_workers < 0 or g_workers + r_workers <= 0:
        raise ValueError("worker counts must be non-negative and not both zero")
    if relay_stride <= 0:
        raise ValueError("relay_stride must be positive")
    if r_workers and (r_workers - 1) * relay_stride >= g_workers + r_workers:
        raise ValueError("relay_stride does not place every requested R worker")
    if relay_src.dtype != torch.uint8 or relay_dst.dtype != torch.uint8:
        raise TypeError("relay tensors must use torch.uint8")
    if relay_src.numel() != relay_dst.numel() or relay_src.numel() % 16:
        raise ValueError("relay buffers must have equal 16-byte-aligned sizes")
    if state.dtype != torch.int32 or state.numel() < STATE_WORDS:
        raise ValueError(f"state must contain at least {STATE_WORDS} int32 words")
    if relay_peer_ptrs is not None and (
        relay_peer_ptrs.dtype != torch.int64
        or relay_peer_ptrs.numel() < int(source_count)
    ):
        raise ValueError(
            "relay_peer_ptrs must provide one int64 UVA pointer per source"
        )
    if relay_peer_ptrs is not None and relay_peer_rank_data is not None:
        raise ValueError(
            "relay_peer_ptrs and relay_peer_rank_data are mutually exclusive"
        )
    if relay_peer_rank_data is not None and int(relay_peer_rank_data) <= 0:
        raise ValueError("relay_peer_rank_data must be a valid device address")
    if peer_ready_offset is not None and (
        int(peer_ready_offset) < 0
        or (relay_peer_ptrs is None and relay_peer_rank_data is None)
    ):
        raise ValueError(
            "peer_ready_offset requires a peer source table and non-negative offset"
        )
    peer_slot_count = int(peer_slot_count)
    peer_slot_stride = int(peer_slot_stride)
    if peer_slot_count <= 0 or (
        peer_slot_count > 1 and peer_slot_stride <= 0
    ):
        raise ValueError("peer slot count/stride do not describe a valid layout")
    if peer_consumer_done_offset is not None and (
        int(peer_consumer_done_offset) < 0
        or not epoch_source_done
        or relay_peer_rank_data is None
    ):
        raise ValueError(
            "consumer_done requires epoch source completion and peer RankData"
        )
    peer_rank_offset = int(peer_rank_offset)
    if not 0 <= peer_rank_offset < int(source_count):
        raise ValueError("peer_rank_offset must be inside source_count")
    if ready.dtype != torch.int32 or ready.numel() < int(source_count):
        raise ValueError("ready must provide one int32 entry per source")
    relay_descriptor_sources = int(relay_descriptor_sources)
    relay_metadata_offset = int(relay_metadata_offset)
    relay_metadata_bytes_per_source = int(relay_metadata_bytes_per_source)
    relay_descriptor_tiles_per_source = int(relay_descriptor_tiles_per_source)
    if not 0 <= relay_descriptor_sources <= int(source_count):
        raise ValueError("relay descriptor source count is invalid")
    if relay_descriptor_sources and (
        relay_metadata_offset < 0
        or relay_metadata_offset % 4
        or relay_metadata_bytes_per_source <= 0
        or relay_metadata_bytes_per_source % 4
        or relay_descriptor_tiles_per_source <= 0
    ):
        raise ValueError("relay descriptor layout is invalid")
    if donate_relay and not dynamic_g_queue:
        raise ValueError("relay donation requires dynamic_g_queue=True")
    if dynamic_g_queue and (wait_ready or record_timeline):
        raise ValueError(
            "the first dynamic-queue proof excludes ready waits and timelines"
        )
    required_source_done = int(source_count) * (
        r_workers if epoch_source_done else 1
    )
    if sequential_sources and r_workers > 1 and (
        source_done is None
        or source_done.dtype != torch.int32
        or source_done.numel() < required_source_done
    ):
        raise ValueError(
            "multi-R relay source_done does not provide all required entries"
        )
    if epoch_tensor is not None and (
        epoch_tensor.dtype != torch.int32 or epoch_tensor.numel() < 1
    ):
        raise ValueError("epoch_tensor must provide at least one int32 entry")
    if num_valid % (int(sort_block_m) * int(source_count)):
        raise ValueError("num_valid must split into tile-aligned sources")
    if record_timeline:
        if not sequential_sources or g_workers != 1 or r_workers < 1:
            raise ValueError("timeline proof requires sequential 1G/N-R workers")
        if (
            timeline is None
            or timeline.dtype != torch.int64
            or timeline.numel() < TIMELINE_EVENTS * int(source_count)
        ):
            raise ValueError("timeline must provide four int64 entries per source")
    if relay_value_nbytes is None:
        relay_value_nbytes = relay_src.numel()
    relay_value_nbytes = int(relay_value_nbytes)
    if not 0 <= relay_value_nbytes <= relay_src.numel():
        raise ValueError("relay_value_nbytes is outside the relay buffer")
    if relay_scale_nbytes is None:
        relay_scale_nbytes = relay_src.numel() - relay_value_nbytes
    relay_scale_nbytes = int(relay_scale_nbytes)
    if not 0 <= relay_scale_nbytes <= relay_src.numel() - relay_value_nbytes:
        raise ValueError("relay_scale_nbytes is outside the relay buffer")
    relay_metadata_nbytes = (
        relay_src.numel() - relay_value_nbytes - relay_scale_nbytes
    )
    if sequential_sources and (
        relay_value_nbytes % (16 * int(source_count))
        or relay_scale_nbytes % (16 * int(source_count))
        or relay_metadata_nbytes % (16 * int(source_count))
    ):
        raise ValueError("each sequential source field must be 16-byte aligned")

    launch_workers = g_workers + r_workers
    # R-only still passes a non-zero loop stride to the dormant G branch.
    kernel_g_workers = max(g_workers, 1)
    launch = compile_prepared_gr_overlap(
        model_dim=model_dim,
        inter_dim=inter_dim,
        expert_offset=expert_offset,
        sort_block_m=sort_block_m,
        tile_n=tile_n,
        tile_k=tile_k,
        num_waves=num_waves,
        relay_repeats=relay_repeats,
        pipe_weights=pipe_weights,
        mfma_amajor=mfma_amajor,
        swizzle_a=swizzle_a,
        async_a_copy=async_a_copy,
        use_tile_resource=use_tile_resource,
        waves_per_eu_hint=waves_per_eu_hint,
        b_cache_modifier=b_cache_modifier,
        swiglu_limit=swiglu_limit,
        wait_ready=wait_ready,
        publish_ready=publish_ready,
        source_count=source_count,
        sequential_sources=sequential_sources,
        record_timeline=record_timeline,
        epoch_from_tensor=epoch_tensor is not None,
        parallel_source_relay=sequential_sources and r_workers > 1,
        peer_source_table=(
            relay_peer_ptrs is not None or relay_peer_rank_data is not None
        ),
        peer_rank_data_table=relay_peer_rank_data is not None,
        wait_peer_ready=peer_ready_offset is not None,
        epoch_source_done=bool(epoch_source_done),
        peer_slot_count=peer_slot_count,
        publish_consumer_done=peer_consumer_done_offset is not None,
        relay_descriptor_sources=relay_descriptor_sources,
        relay_metadata_offset=relay_metadata_offset,
        relay_metadata_bytes_per_source=relay_metadata_bytes_per_source,
        relay_descriptor_tiles_per_source=relay_descriptor_tiles_per_source,
        dynamic_g_queue=bool(dynamic_g_queue),
        donate_relay=bool(donate_relay),
    )
    _run_compiled(
        launch,
        out,
        x,
        w.view(torch.uint8),
        scale_x,
        scale_w.view(torch.uint8),
        tile_row_base,
        expert_ids,
        out_scale,
        relay_src,
        relay_dst,
        relay_peer_ptrs if relay_peer_ptrs is not None else state,
        fx.Int64(relay_peer_rank_data or 0),
        state,
        ready,
        source_done if source_done is not None else state,
        timeline if timeline is not None else state,
        epoch_tensor if epoch_tensor is not None else state,
        fx.Int32(num_valid),
        fx.Int32(kernel_g_workers),
        fx.Int32(r_workers),
        fx.Int32(relay_stride),
        fx.Int32(relay_src.numel()),
        fx.Int32(relay_value_nbytes),
        fx.Int32(relay_scale_nbytes),
        fx.Int32(epoch),
        fx.Int32(int(enable_wait)),
        fx.Int32(int(enable_timeline)),
        fx.Int32(int(enable_relay_descriptors)),
        fx.Int32(peer_rank_offset),
        fx.Int64(peer_ready_offset or 0),
        fx.Int64(peer_slot_stride),
        fx.Int64(peer_consumer_done_offset or 0),
        fx.Int32(launch_workers),
        stream,
    )
    return out, out_scale


def suggested_relay_stride(g_workers: int, r_workers: int) -> int:
    """Evenly interleave R workgroups among a fixed G/R launch grid."""
    if r_workers <= 0:
        return max(1, g_workers + 1)
    return max(1, _ceildiv(g_workers + r_workers, r_workers))


__all__ = [
    "STATE_ACTIVE_G",
    "STATE_ACTIVE_R",
    "STATE_COMPLETED_G",
    "STATE_COMPLETED_R",
    "STATE_GEMM_TILES",
    "STATE_OVERLAP_SEEN",
    "STATE_RELAY_PASSES",
    "STATE_WORK_HEAD",
    "STATE_WORDS",
    "TIMELINE_EVENTS",
    "TIMELINE_G_BEGIN",
    "TIMELINE_G_END",
    "TIMELINE_R_COPY_BEGIN",
    "TIMELINE_R_PUBLISH",
    "prepared_gr_overlap_kernel",
    "prepared_peer_pull_kernel",
    "prepared_peer_pull_started_wait_kernel",
    "prepared_ready_mask_wait_kernel",
    "prepared_source_publish_kernel",
    "prepared_source_ready_publish_kernel",
    "prepared_source_ready_or_kernel",
    "prepared_source_slot_acquire_kernel",
    "prepared_source_slot_route_descriptors_kernel",
    "prepared_source_slot_ready_publish_kernel",
    "prepared_source_workspace_layout",
    "suggested_relay_stride",
]
