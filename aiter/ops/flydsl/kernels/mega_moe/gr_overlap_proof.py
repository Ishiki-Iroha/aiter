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

from .. import communication_ops_utils as comm_ops
from ..tensor_shim import _run_compiled
from .gemm1 import _LdsF32View, build_fused_gemm1
from .gemm_util import _buffer_load, _buffer_store, _make_buffer

STATE_ACTIVE_G = 0
STATE_ACTIVE_R = 1
STATE_OVERLAP_SEEN = 2
STATE_COMPLETED_G = 3
STATE_COMPLETED_R = 4
STATE_GEMM_TILES = 5
STATE_RELAY_PASSES = 6
STATE_WORDS = 7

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
    record_timeline: bool = False,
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
        f"tl{int(record_timeline)}_v8"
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
        state: fx.Tensor,
        ready: fx.Tensor,
        timeline: fx.Tensor,
        num_valid: fx.Int32,
        g_workers: fx.Int32,
        r_workers: fx.Int32,
        relay_stride: fx.Int32,
        relay_nbytes: fx.Int32,
        relay_value_nbytes: fx.Int32,
        enable_wait: fx.Int32,
        enable_timeline: fx.Int32,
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
        )

        state_addr = fx.Int64(fx.ptrtoint(fx.get_iter(state)))
        ready_addr = fx.Int64(fx.ptrtoint(fx.get_iter(ready)))
        timeline_addr = fx.Int64(fx.ptrtoint(fx.get_iter(timeline)))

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
                    (relay_nbytes - relay_value_nbytes)
                    // fx.Int32(16 * source_count)
                )
                scale_group_base = relay_value_nbytes // fx.Int32(16)
                for source_index in range_constexpr(source_count):
                    if const_expr(record_timeline):
                        if enable_timeline != fx.Int32(0):
                            if fx.thread_idx.x == fx.Int32(0):
                                record_event(
                                    TIMELINE_R_COPY_BEGIN,
                                    source_index,
                                )
                    value_begin = fx.Int32(source_index) * value_groups_per_source
                    value_end = value_begin + value_groups_per_source
                    for group in range(
                        value_begin + fx.thread_idx.x,
                        value_end,
                        fx.Int32(total_threads),
                    ):
                        value = _buffer_load(
                            relay_src_rsrc, group, fx.Int32, 4
                        )
                        _buffer_store(
                            relay_dst_rsrc, group, value, fx.Int32, 4
                        )
                    scale_begin = (
                        scale_group_base
                        + fx.Int32(source_index) * scale_groups_per_source
                    )
                    scale_end = scale_begin + scale_groups_per_source
                    for group in range(
                        scale_begin + fx.thread_idx.x,
                        scale_end,
                        fx.Int32(total_threads),
                    ):
                        value = _buffer_load(
                            relay_src_rsrc, group, fx.Int32, 4
                        )
                        _buffer_store(
                            relay_dst_rsrc, group, value, fx.Int32, 4
                        )
                    fx.rocdl.s_waitcnt(0)
                    fx.barrier()
                    if fx.thread_idx.x == fx.Int32(0):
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
                                fx.Int32(1),
                            )
                        mark_overlap_if_active(STATE_ACTIVE_G)
                        state_add(STATE_RELAY_PASSES, 1)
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
                        fx.Int32(1),
                    )
                mark_overlap_if_active(STATE_ACTIVE_G)
                state_add(STATE_COMPLETED_R, 1)
                state_add(STATE_ACTIVE_R, -1)
        else:
            relay_before = relay_id + fx.Int32(1)
            relay_before = (relay_before < r_workers).select(
                relay_before, r_workers
            )
            g_worker = wg - relay_before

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
                                ready_value = fx.Int32(
                                    _load_i32_agent_acquire(
                                        source_ready_addr
                                    )
                                )
                                while ready_value != fx.Int32(1):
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
        state: fx.Tensor,
        ready: fx.Tensor,
        timeline: fx.Tensor,
        num_valid: fx.Int32,
        g_workers: fx.Int32,
        r_workers: fx.Int32,
        relay_stride: fx.Int32,
        relay_nbytes: fx.Int32,
        relay_value_nbytes: fx.Int32,
        enable_wait: fx.Int32,
        enable_timeline: fx.Int32,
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
            state,
            ready,
            timeline,
            num_valid,
            g_workers,
            r_workers,
            relay_stride,
            relay_nbytes,
            relay_value_nbytes,
            enable_wait,
            enable_timeline,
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
    timeline=None, record_timeline: bool = False,
    enable_wait: bool = True, enable_timeline: bool = True,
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
    if ready.dtype != torch.int32 or ready.numel() < int(source_count):
        raise ValueError("ready must provide one int32 entry per source")
    if num_valid % (int(sort_block_m) * int(source_count)):
        raise ValueError("num_valid must split into tile-aligned sources")
    if sequential_sources and r_workers not in (0, 1):
        raise ValueError("sequential source proof supports at most one R worker")
    if record_timeline:
        if not sequential_sources or g_workers != 1 or r_workers != 1:
            raise ValueError("timeline proof requires sequential 1G/1R workers")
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
    if sequential_sources and (
        relay_value_nbytes % (16 * int(source_count))
        or (relay_src.numel() - relay_value_nbytes)
        % (16 * int(source_count))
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
        state,
        ready,
        timeline if timeline is not None else state,
        fx.Int32(num_valid),
        fx.Int32(kernel_g_workers),
        fx.Int32(r_workers),
        fx.Int32(relay_stride),
        fx.Int32(relay_src.numel()),
        fx.Int32(relay_value_nbytes),
        fx.Int32(int(enable_wait)),
        fx.Int32(int(enable_timeline)),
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
    "STATE_WORDS",
    "TIMELINE_EVENTS",
    "TIMELINE_G_BEGIN",
    "TIMELINE_G_END",
    "TIMELINE_R_COPY_BEGIN",
    "TIMELINE_R_PUBLISH",
    "prepared_gr_overlap_kernel",
    "suggested_relay_stride",
]
