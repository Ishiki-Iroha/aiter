# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Benchmark the retained Pure-TP Stage1 input optimization.

The benchmark isolates two pipelines:

``V1``
    BF16 hidden/route AllGather followed by global MXFP8 quantization.
``C1``
    Source-local MXFP8 quantization followed by RCCL AllGather of the
    quantized values, scales, and unchanged route metadata.

``--with-gemm1`` appends the same global route/sort and GEMM1 implementation
to both inputs.  It is an end-to-end A/B check, not a fused GEMM path.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import statistics
import time
from datetime import datetime, timezone

os.environ.setdefault("AITER_CUSTOM_AR_MAX_SIZE", str(1024**3))

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from aiter import dtypes
from aiter.dist.communication_op import tensor_model_parallel_all_gather
from aiter.dist.device_communicators.vmm_allocator import load_hip_runtime
from aiter.dist.parallel_state import (
    ensure_model_parallel_initialized,
    get_dcp_group,
    get_dp_group,
    get_ep_group,
    get_pcp_group,
    get_pp_group,
    get_tp_group,
    init_distributed_environment,
    set_custom_all_reduce,
)
from aiter.fused_moe import moe_sorting
from aiter.ops.flydsl.kernels.mega_moe.gr_overlap_proof import (
    prepared_chunk_allgather_kernel,
    prepared_peer_pull_kernel,
    prepared_peer_pull_started_wait_kernel,
    prepared_ready_mask_wait_kernel,
    prepared_source_ready_publish_kernel,
)
from aiter.ops.flydsl.kernels.mega_moe.quant import (
    per_1x32_mx_quant,
    per_1x32_mx_quant_fp8_chunk_major_out,
    per_1x32_mx_quant_out,
)
from aiter.ops.flydsl.moe_kernels import flydsl_moe_stage1
from aiter.ops.quant import mxfp4_moe_sort_fwd
from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4

TARGET_M = 32768
TARGET_H = 7168
TARGET_EXPERTS = 384
TARGET_TOPK = 6
TARGET_TP = 8


def signed_i32(value: int) -> int:
    """Return the two's-complement int32 representation of a bitmask."""
    value = int(value) & 0xFFFFFFFF
    return value if value < (1 << 31) else value - (1 << 32)


def create_cu_masked_stream(
    device: torch.device, reserved_cus: int, *, reserved_subset: bool = False
):
    """Create a HIP stream over either the main or reserved CU subset."""
    cu_count = torch.cuda.get_device_properties(device).multi_processor_count
    reserved_cus = int(reserved_cus)
    active_cus = reserved_cus if reserved_subset else cu_count - reserved_cus
    first_cu = cu_count - reserved_cus if reserved_subset else 0
    if not 0 < active_cus < cu_count:
        raise ValueError("reserved CUs must leave a non-empty strict CU subset")
    word_count = (cu_count + 31) // 32
    mask_type = ctypes.c_uint32 * word_count
    mask = mask_type()
    for cu in range(first_cu, first_cu + active_cus):
        mask[cu // 32] |= 1 << (cu % 32)
    hip = load_hip_runtime()
    hip.hipExtStreamCreateWithCUMask.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    hip.hipExtStreamCreateWithCUMask.restype = ctypes.c_int
    stream_ptr = ctypes.c_void_p()
    status = hip.hipExtStreamCreateWithCUMask(
        ctypes.byref(stream_ptr),
        ctypes.c_uint32(word_count),
        mask,
    )
    if status != 0 or not stream_ptr.value:
        raise RuntimeError(f"hipExtStreamCreateWithCUMask failed with {status}")
    return (
        torch.cuda.ExternalStream(int(stream_ptr.value), device=device),
        hip,
        int(stream_ptr.value),
    )


def read_rank_data_ptrs(hip, rank_data: int, world: int) -> tuple[int, ...]:
    """Copy the IPC RankData pointer table to the host for SDMA peer pulls."""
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
    if status != 0:
        raise RuntimeError(f"RankData device-to-host copy failed with {status}")
    return tuple(int(pointer) for pointer in pointers)


def setup_distributed(expected_world: int):
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    if world != expected_world:
        raise ValueError(
            f"torchrun world size is {world}, but --tp-size={expected_world}"
        )

    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    set_custom_all_reduce(True)
    init_distributed_environment(
        world_size=world,
        rank=rank,
        local_rank=local_rank,
        distributed_init_method="env://",
        backend="nccl",
    )
    ensure_model_parallel_initialized(world, 1)
    group = get_tp_group().device_group
    dist.all_reduce(torch.zeros(1, dtype=torch.int32, device=device), group=group)
    torch.cuda.synchronize(device)
    return rank, world, local_rank, device, group


def cleanup_distributed(rank: int):
    if rank == 0:
        print("[STAGE] release distributed communicators", flush=True)
    for get_group in (
        get_tp_group,
        get_pcp_group,
        get_pp_group,
        get_dp_group,
        get_ep_group,
        get_dcp_group,
    ):
        group = get_group()
        communicator = group.device_communicator
        if communicator is not None:
            communicator.destroy()
            group.device_communicator = None
        if group.mq_broadcaster is not None:
            group.mq_broadcaster = None
    dist.destroy_process_group()


def barrier(group):
    torch.cuda.synchronize()
    dist.barrier(group=group)


def log_stage(rank: int, message: str):
    if rank == 0:
        print(f"[STAGE] {message}", flush=True)


def make_local_inputs(args, rank: int, device: torch.device):
    local_tokens = args.tokens // args.tp_size
    generator = torch.Generator(device=device)
    generator.manual_seed(args.seed + rank * 1009)
    hidden = torch.randn(
        (local_tokens, args.hidden),
        dtype=torch.bfloat16,
        device=device,
        generator=generator,
    ) / 4
    token = torch.arange(local_tokens, dtype=torch.int32, device=device)[:, None]
    slot = torch.arange(args.topk, dtype=torch.int32, device=device)[None, :]
    topk_ids = (token * 17 + slot * 29 + rank * 37) % args.experts
    raw_weights = torch.arange(
        1, args.topk + 1, dtype=torch.float32, device=device
    )[None, :].expand(local_tokens, -1)
    topk_weights = raw_weights / raw_weights.sum(dim=1, keepdim=True)
    return hidden.contiguous(), topk_ids.contiguous(), topk_weights.contiguous()


def all_gather(tensor: torch.Tensor, *, use_custom: bool):
    return tensor_model_parallel_all_gather(
        tensor, use_custom=use_custom, dim=0
    )


def quantize(hidden: torch.Tensor):
    return per_1x32_mx_quant(hidden, quant_mode="fp8")


def gather_quantized_payload(
    hidden_q: torch.Tensor,
    hidden_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
):
    # The gfx950 custom AG dispatcher has no byte/FP8 specialization.  RCCL
    # can move the quantized bytes directly; the uint8 view also avoids
    # depending on collective-library FP8 dtype registration.
    gathered_q_bytes = all_gather(hidden_q.view(torch.uint8), use_custom=False)
    gathered_scale = all_gather(hidden_scale, use_custom=False)
    gathered_ids = all_gather(topk_ids, use_custom=False)
    gathered_weights = all_gather(topk_weights, use_custom=False)
    return (
        gathered_q_bytes.view(torch.float8_e4m3fn),
        gathered_scale,
        gathered_ids,
        gathered_weights,
    )


def make_w1(args, rank: int, device: torch.device):
    """Build deterministic valid MXFP4 W1 without a BF16 staging copy."""
    nibble = (rank % 6) + 1
    packed = nibble | (nibble << 4)
    w1_bytes = torch.full(
        (args.experts, 2 * args.inter_dim, args.hidden // 2),
        packed,
        dtype=torch.uint8,
        device=device,
    )
    w1_q = w1_bytes.view(dtypes.fp4x2)
    w1_scale = torch.full(
        (args.experts * 2 * args.inter_dim, args.hidden // 32),
        127,
        dtype=torch.uint8,
        device=device,
    )
    w1 = shuffle_weight_a16w4(w1_q, 16, True).contiguous()
    w1_scale = shuffle_scale_a16w4(w1_scale, args.experts, True).contiguous()
    return w1, w1_scale


def prepare_stage1_metadata(
    args,
    hidden_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
):
    token_num = topk_ids.shape[0]
    if topk_weights.shape[0] != token_num or hidden_scale.shape[0] != token_num:
        raise ValueError(
            "Stage1 metadata tensors must have the same token dimension: "
            f"scale={hidden_scale.shape[0]}, ids={token_num}, "
            f"weights={topk_weights.shape[0]}"
        )
    route_metadata = prepare_stage1_route_metadata(
        args, topk_ids, topk_weights
    )
    (
        sorted_ids,
        sorted_weights,
        sorted_expert_ids,
        num_valid_ids,
    ) = route_metadata
    scale_sorted = mxfp4_moe_sort_fwd(
        hidden_scale,
        sorted_ids=sorted_ids,
        num_valid_ids=num_valid_ids,
        token_num=token_num,
        cols=args.hidden,
    ).contiguous()
    return (
        sorted_ids,
        sorted_weights,
        sorted_expert_ids,
        num_valid_ids,
        scale_sorted,
    )


def prepare_stage1_route_metadata(
    args,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    stage_order_rank: int = -1,
):
    """Build only production route/sort metadata, without A-scale sorting."""
    token_num = topk_ids.shape[0]
    if topk_weights.shape[0] != token_num:
        raise ValueError("Stage1 route tensors must have the same token dimension")
    (
        sorted_ids,
        sorted_weights,
        sorted_expert_ids,
        num_valid_ids,
        sorting_out,
    ) = moe_sorting(
        topk_ids,
        topk_weights,
        args.experts,
        args.hidden,
        torch.bfloat16,
        args.tile_m,
        stage_order_rank=stage_order_rank,
        stage_order_source_count=args.tp_size,
        stage_order_chunks_per_source=args.p2p_chunks_per_source,
        stage_order_pad_after_stage=(
            args.custom_ag_pad_ready_stage if stage_order_rank >= 0 else -1
        ),
        accumulate=False,
    )
    del sorting_out
    return (
        sorted_ids.to(torch.int32).contiguous(),
        sorted_weights.to(torch.float32).contiguous(),
        sorted_expert_ids.to(torch.int32).contiguous(),
        num_valid_ids.to(torch.int32).contiguous(),
    )


def reorder_metadata_by_ready_stage(
    args,
    metadata,
    hidden_scale: torch.Tensor,
    *,
    rank: int,
    topk_ids: torch.Tensor,
):
    """Keep expert-major order while grouping rows by payload arrival stage."""
    if args.p2p_chunks_per_source <= 1:
        raise ValueError("ready-stage route ordering requires multiple chunks")
    (
        sorted_ids,
        sorted_weights,
        sorted_expert_ids,
        num_valid_ids,
        _scale_sorted,
    ) = metadata
    row_experts = sorted_expert_ids.repeat_interleave(args.tile_m)
    active_rows = row_experts.numel()
    active_ids = torch.full(
        (active_rows,),
        args.tokens,
        dtype=torch.int32,
        device=sorted_ids.device,
    )
    active_weights = torch.zeros(
        active_rows,
        dtype=sorted_weights.dtype,
        device=sorted_weights.device,
    )
    copy_rows = min(active_rows, sorted_ids.numel())
    active_ids[:copy_rows].copy_(sorted_ids[:copy_rows])
    active_weights[:copy_rows].copy_(sorted_weights[:copy_rows])
    logical = active_ids & 0xFFFFFF
    route_slot = torch.bitwise_right_shift(active_ids, 24) & 0xFF
    candidate_route = (logical < args.tokens) & (route_slot < args.topk)
    row_index = torch.arange(
        active_rows, dtype=torch.int32, device=active_ids.device
    )
    within_prefix = row_index < num_valid_ids[0]
    route_row = within_prefix & candidate_route
    active_ids = torch.where(
        route_row,
        active_ids,
        torch.full_like(active_ids, args.tokens),
    )
    active_weights = torch.where(
        route_row, active_weights, torch.zeros_like(active_weights)
    )
    logical = active_ids & 0xFFFFFF
    valid = route_row & (logical < args.tokens)
    tokens_per_source = args.tokens // args.tp_size
    tokens_per_chunk = tokens_per_source // args.p2p_chunks_per_source
    source = torch.div(logical, tokens_per_source, rounding_mode="floor")
    local = logical % tokens_per_source
    chunk = torch.div(local, tokens_per_chunk, rounding_mode="floor")
    arrival_stage = torch.where(
        valid & (source == rank),
        torch.zeros_like(logical),
        torch.where(
            valid,
            chunk + 1,
            torch.full_like(logical, args.p2p_chunks_per_source + 1),
        ),
    )
    padded_expert = torch.where(
        within_prefix
        & (row_experts >= 0)
        & (row_experts < args.experts),
        row_experts,
        torch.full_like(row_experts, args.experts),
    )
    safe_token = torch.where(route_row, logical, torch.zeros_like(logical))
    safe_slot = torch.where(
        route_row, route_slot, torch.zeros_like(route_slot)
    )
    route_expert = topk_ids[
        safe_token.to(torch.int64), safe_slot.to(torch.int64)
    ]
    expert_key = torch.where(route_row, route_expert, padded_expert)
    route_slot = torch.bitwise_right_shift(active_ids, 24) & 0xFF
    route_key = logical * args.topk + route_slot
    stage_key = expert_key * (args.p2p_chunks_per_source + 2) + arrival_stage
    schedule_key = stage_key * (args.tokens * args.topk + 1) + route_key
    order = torch.argsort(
        schedule_key,
        stable=True,
    )
    reordered_ids = active_ids[order].contiguous()
    reordered_weights = active_weights[order].contiguous()
    reordered_scale = mxfp4_moe_sort_fwd(
        hidden_scale,
        sorted_ids=reordered_ids,
        num_valid_ids=num_valid_ids,
        token_num=args.tokens,
        cols=args.hidden,
    ).contiguous()
    return (
        reordered_ids,
        reordered_weights,
        sorted_expert_ids,
        num_valid_ids,
        reordered_scale,
    )


def pad_ready_stage_boundary(
    args,
    metadata,
    hidden_scale: torch.Tensor,
    *,
    rank: int,
    ready_stage: int,
):
    """Align one ready-stage boundary without adding expert GEMM tiles."""
    (
        sorted_ids,
        sorted_weights,
        sorted_expert_ids,
        _num_valid_ids,
        _scale_sorted,
    ) = metadata
    tile_experts = sorted_expert_ids.cpu().tolist()
    expert_tile_counts = [0] * args.experts
    for expert in tile_experts:
        if 0 <= expert < args.experts:
            expert_tile_counts[expert] += 1

    ids_by_expert = []
    weights_by_expert = []
    padded_experts = []
    row_base = 0
    tokens_per_source = args.tokens // args.tp_size
    invalid_id = torch.full(
        (args.tile_m,),
        args.tokens,
        dtype=sorted_ids.dtype,
        device=sorted_ids.device,
    )
    invalid_weight = torch.zeros(
        args.tile_m,
        dtype=sorted_weights.dtype,
        device=sorted_weights.device,
    )
    for expert, tile_count in enumerate(expert_tile_counts):
        row_count = tile_count * args.tile_m
        expert_ids = sorted_ids[row_base : row_base + row_count]
        expert_weights = sorted_weights[row_base : row_base + row_count]
        row_base += row_count
        if not row_count:
            continue
        logical = expert_ids & 0xFFFFFF
        valid_count = int((logical < args.tokens).sum().item())
        valid_ids = expert_ids[:valid_count]
        valid_weights = expert_weights[:valid_count]
        valid_logical = valid_ids & 0xFFFFFF
        source = torch.div(
            valid_logical,
            tokens_per_source,
            rounding_mode="floor",
        )
        source_local = valid_logical % tokens_per_source
        tokens_per_chunk = tokens_per_source // args.p2p_chunks_per_source
        chunk = torch.div(
            source_local,
            tokens_per_chunk,
            rounding_mode="floor",
        )
        arrival_stage = torch.where(
            source == rank,
            torch.zeros_like(source),
            chunk + 1,
        )
        prefix_count = int((arrival_stage <= ready_stage).sum().item())
        suffix_count = valid_count - prefix_count
        prefix_padded = (
            (prefix_count + args.tile_m - 1) // args.tile_m * args.tile_m
        )
        suffix_padded = (
            (suffix_count + args.tile_m - 1) // args.tile_m * args.tile_m
        )
        if prefix_padded + suffix_padded > row_count:
            ids_by_expert.append(expert_ids)
            weights_by_expert.append(expert_weights)
            padded_experts.extend([expert] * tile_count)
            continue
        expert_parts = [valid_ids[:prefix_count]]
        weight_parts = [valid_weights[:prefix_count]]
        if prefix_padded > prefix_count:
            expert_parts.append(invalid_id[: prefix_padded - prefix_count])
            weight_parts.append(
                invalid_weight[: prefix_padded - prefix_count]
            )
        expert_parts.append(valid_ids[prefix_count:])
        weight_parts.append(valid_weights[prefix_count:])
        if suffix_padded > suffix_count:
            expert_parts.append(invalid_id[: suffix_padded - suffix_count])
            weight_parts.append(
                invalid_weight[: suffix_padded - suffix_count]
            )
        ids_by_expert.append(torch.cat(expert_parts))
        weights_by_expert.append(torch.cat(weight_parts))
        padded_experts.extend(
            [expert] * ((prefix_padded + suffix_padded) // args.tile_m)
        )

    padded_ids = torch.cat(ids_by_expert)
    padded_weights = torch.cat(weights_by_expert)
    padded_valid_rows = padded_ids.numel()
    capacity_tiles = sorted_expert_ids.numel()
    valid_tiles = len(padded_experts)
    if valid_tiles > capacity_tiles:
        raise RuntimeError("ready-stage padding exceeded sort output capacity")
    tail_tiles = capacity_tiles - valid_tiles
    if tail_tiles:
        tail_rows = tail_tiles * args.tile_m
        padded_ids = torch.cat(
            (
                padded_ids,
                torch.full(
                    (tail_rows,),
                    args.tokens,
                    dtype=sorted_ids.dtype,
                    device=sorted_ids.device,
                ),
            )
        )
        padded_weights = torch.cat(
            (
                padded_weights,
                torch.zeros(
                    tail_rows,
                    dtype=sorted_weights.dtype,
                    device=sorted_weights.device,
                ),
            )
        )
        padded_experts.extend([args.experts] * tail_tiles)
    padded_ids = padded_ids.contiguous()
    padded_weights = padded_weights.contiguous()
    padded_expert_ids = torch.tensor(
        padded_experts,
        dtype=torch.int32,
        device=sorted_ids.device,
    )
    padded_num_valid_ids = _num_valid_ids.clone()
    padded_num_valid_ids[0] = padded_valid_rows
    padded_scale = mxfp4_moe_sort_fwd(
        hidden_scale,
        sorted_ids=padded_ids,
        num_valid_ids=padded_num_valid_ids,
        token_num=args.tokens,
        cols=args.hidden,
    ).contiguous()
    return (
        padded_ids,
        padded_weights,
        padded_expert_ids,
        padded_num_valid_ids,
        padded_scale,
    )


def build_tile_source_masks(
    sorted_ids: torch.Tensor,
    tile_count: int,
    *,
    tile_m: int,
    tokens: int,
    tokens_per_source: int,
    source_count: int,
    chunks_per_source: int = 1,
) -> torch.Tensor:
    """Return one source/chunk dependency mask per globally sorted GEMM tile."""
    dependency_count = source_count * chunks_per_source
    if dependency_count > 32:
        raise ValueError("tile dependency masks currently support at most 32 bits")
    if tokens_per_source % chunks_per_source:
        raise ValueError("tokens_per_source must divide evenly into chunks")
    padded_ids = torch.full(
        (tile_count * tile_m,),
        tokens,
        dtype=torch.int32,
        device=sorted_ids.device,
    )
    copy_count = min(sorted_ids.numel(), padded_ids.numel())
    padded_ids[:copy_count].copy_(sorted_ids[:copy_count])
    token_ids = padded_ids.reshape(tile_count, tile_m) & 0xFFFFFF
    valid = token_ids < tokens
    tokens_per_chunk = tokens_per_source // chunks_per_source
    dependencies = torch.div(token_ids, tokens_per_chunk, rounding_mode="floor")
    masks = torch.zeros(tile_count, dtype=torch.int64, device=sorted_ids.device)
    for dependency in range(dependency_count):
        present = torch.any(valid & (dependencies == dependency), dim=1)
        masks.bitwise_or_(present.to(torch.int64) * (1 << dependency))
    return masks.to(torch.int32).contiguous()


@triton.jit
def _build_tile_source_masks_kernel(
    sorted_ids,
    masks,
    tokens,
    sorted_count,
    tokens_per_chunk,
    TILE_M: tl.constexpr,
):
    tile = tl.program_id(0)
    row = tile * TILE_M + tl.arange(0, TILE_M)
    token_id = (
        tl.load(sorted_ids + row, mask=row < sorted_count, other=tokens)
        .to(tl.int32)
        & 0xFFFFFF
    )
    valid = token_id < tokens
    dependency = token_id // tokens_per_chunk
    dependency = tl.where(valid, dependency, 0)
    bits = tl.where(valid, 1 << dependency, 0)
    mask = tl.reduce(bits, axis=0, combine_fn=_bitwise_or)
    tl.store(masks + tile, mask)


@triton.jit
def _bitwise_or(left, right):
    return left | right


def build_tile_source_masks_fused(
    sorted_ids: torch.Tensor,
    tile_count: int,
    *,
    tile_m: int,
    tokens: int,
    tokens_per_source: int,
    source_count: int,
    chunks_per_source: int = 1,
) -> torch.Tensor:
    """Build live tile dependencies with one GPU kernel."""
    dependency_count = source_count * chunks_per_source
    if dependency_count > 32:
        raise ValueError("tile dependency masks currently support at most 32 bits")
    if tokens_per_source % chunks_per_source:
        raise ValueError("tokens_per_source must divide evenly into chunks")
    masks = torch.empty(tile_count, dtype=torch.int32, device=sorted_ids.device)
    _build_tile_source_masks_kernel[(tile_count,)](
        sorted_ids,
        masks,
        tokens,
        sorted_ids.numel(),
        tokens_per_source // chunks_per_source,
        TILE_M=tile_m,
        num_warps=1,
    )
    return masks


def build_tile_source_schedule(
    tile_source_masks: torch.Tensor,
    tile_expert_ids: torch.Tensor,
    dependency_order: tuple[int, ...],
    valid_tile_count: int,
    expert_batch: int,
) -> torch.Tensor:
    """Order by source inside small expert batches to retain weight locality."""
    tile_ids = torch.arange(
        tile_source_masks.numel(),
        dtype=torch.int32,
        device=tile_source_masks.device,
    )
    valid_tile = tile_ids < valid_tile_count
    dependency_count = len(dependency_order)
    source_priority = torch.full_like(tile_source_masks, dependency_count)
    for priority, dependency in enumerate(dependency_order):
        dependency_present = valid_tile & (
            (tile_source_masks & signed_i32(1 << dependency)) != 0
        )
        source_priority = torch.where(
            dependency_present, priority, source_priority
        )
    expert_batch_id = tile_expert_ids // expert_batch
    schedule_key = expert_batch_id * (dependency_count + 1) + source_priority
    invalid_key = torch.full_like(schedule_key, torch.iinfo(torch.int32).max)
    schedule_key = torch.where(valid_tile, schedule_key, invalid_key)
    return torch.argsort(schedule_key, stable=True).to(torch.int32).contiguous()


@triton.jit
def _build_tile_ready_stage_schedule_kernel(
    tile_source_masks,
    tile_expert_ids,
    num_valid_ids,
    tile_schedule,
    stage_mask_0,
    stage_mask_1,
    stage_mask_2,
    stage_mask_3,
    stage_mask_4,
    TILE_M: tl.constexpr,
    EXPERTS: tl.constexpr,
    STAGE_COUNT: tl.constexpr,
    BLOCK: tl.constexpr,
    TILE_COUNT: tl.constexpr,
):
    tile = tl.arange(0, BLOCK)
    in_range = tile < TILE_COUNT
    source_mask = tl.load(tile_source_masks + tile, mask=in_range, other=0)
    expert = tl.load(tile_expert_ids + tile, mask=in_range, other=EXPERTS)
    valid_rows = tl.load(num_valid_ids)
    valid = in_range & (tile * TILE_M < valid_rows) & (expert < EXPERTS)
    stage = tl.full((BLOCK,), STAGE_COUNT, tl.int32)
    if STAGE_COUNT >= 5:
        stage = tl.where(
            (source_mask & stage_mask_4) == source_mask, 4, stage
        )
    if STAGE_COUNT >= 4:
        stage = tl.where(
            (source_mask & stage_mask_3) == source_mask, 3, stage
        )
    if STAGE_COUNT >= 3:
        stage = tl.where(
            (source_mask & stage_mask_2) == source_mask, 2, stage
        )
    if STAGE_COUNT >= 2:
        stage = tl.where(
            (source_mask & stage_mask_1) == source_mask, 1, stage
        )
    stage = tl.where((source_mask & stage_mask_0) == source_mask, 0, stage)
    stage = tl.where(valid, stage, STAGE_COUNT)
    bucket_offset = 0
    for bucket in tl.static_range(0, STAGE_COUNT + 1):
        member = in_range & (stage == bucket)
        member_i32 = member.to(tl.int32)
        position = tl.cumsum(member_i32, axis=0) - member_i32
        count = tl.sum(member_i32, axis=0)
        tl.store(
            tile_schedule + bucket_offset + position,
            tile,
            mask=member,
        )
        bucket_offset += count


def build_tile_ready_stage_schedule(
    tile_source_masks: torch.Tensor,
    tile_expert_ids: torch.Tensor,
    num_valid_ids: torch.Tensor,
    stage_ready_masks: tuple[int, ...],
    *,
    tile_m: int,
    experts: int,
) -> torch.Tensor:
    """Stable stage-major schedule derived entirely from live device metadata."""
    if not 1 <= len(stage_ready_masks) <= 5:
        raise ValueError("ready-stage schedule currently supports 1 to 5 stages")
    masks = tuple(signed_i32(mask) for mask in stage_ready_masks)
    masks += (masks[-1],) * (5 - len(masks))
    tile_schedule = torch.empty_like(tile_source_masks)
    block = triton.next_power_of_2(tile_source_masks.numel())
    _build_tile_ready_stage_schedule_kernel[(1,)](
        tile_source_masks,
        tile_expert_ids,
        num_valid_ids,
        tile_schedule,
        *masks,
        TILE_M=tile_m,
        EXPERTS=experts,
        STAGE_COUNT=len(stage_ready_masks),
        BLOCK=block,
        TILE_COUNT=tile_source_masks.numel(),
        num_warps=8,
    )
    return tile_schedule


def remap_metadata_to_chunk_major(
    metadata,
    *,
    tokens: int,
    source_count: int,
    chunks_per_source: int,
):
    """Remap only A row IDs from source-major to chunk-major transport layout."""
    (
        sorted_ids,
        sorted_weights,
        sorted_expert_ids,
        num_valid_ids,
        scale_sorted,
    ) = metadata
    tokens_per_source = tokens // source_count
    tokens_per_chunk = tokens_per_source // chunks_per_source
    logical = sorted_ids & 0xFFFFFF
    valid = logical < tokens
    source = torch.div(logical, tokens_per_source, rounding_mode="floor")
    local = logical % tokens_per_source
    chunk = torch.div(local, tokens_per_chunk, rounding_mode="floor")
    chunk_offset = local % tokens_per_chunk
    physical = (
        (chunk * source_count + source) * tokens_per_chunk + chunk_offset
    )
    remapped = (sorted_ids & signed_i32(0xFF000000)) | torch.where(
        valid, physical, logical
    )
    return (
        remapped.to(torch.int32).contiguous(),
        sorted_weights,
        sorted_expert_ids,
        num_valid_ids,
        scale_sorted,
    )


def run_stage1_compute(
    args,
    hidden_q: torch.Tensor,
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    metadata,
    *,
    source_ready: torch.Tensor | None = None,
    tile_source_masks: torch.Tensor | None = None,
    tile_schedule: torch.Tensor | None = None,
    source_work_queue: torch.Tensor | None = None,
    chunk_major_a: bool = False,
    raw_chunk_major_scale: bool = False,
    eligible_queue: bool = False,
    queue_stage_counts: tuple[int, ...] = (),
    queue_stage_masks: tuple[int, ...] = (),
    source_work_count: int = 0,
    out: torch.Tensor | None = None,
    k_batch: int = 1,
    k_batch_ready: bool = False,
    k_major_a: bool = False,
    k_ready_chunks: int = 0,
    k_ready_sources: int = 1,
):
    (
        sorted_ids,
        _sorted_weights,
        sorted_expert_ids,
        num_valid_ids,
        scale_sorted,
    ) = metadata
    if source_work_queue is not None:
        source_work_queue.zero_()
    return flydsl_moe_stage1(
        a=hidden_q,
        w1=w1,
        out=out,
        sorted_token_ids=sorted_ids,
        sorted_expert_ids=sorted_expert_ids,
        num_valid_ids=num_valid_ids,
        topk=args.topk,
        tile_m=args.tile_m,
        tile_n=args.tile_n,
        tile_k=args.tile_k,
        a_dtype="fp8",
        b_dtype="fp4",
        out_dtype="bf16",
        act="silu",
        gate_mode="separated",
        w1_scale=w1_scale,
        a1_scale=scale_sorted,
        persist_m=args.gemm1_persist_m,
        k_batch=k_batch,
        waves_per_eu=args.gemm_waves_per_eu,
        source_ready=source_ready,
        tile_source_masks=tile_source_masks,
        tile_schedule=tile_schedule,
        source_work_queue=source_work_queue,
        source_count=(
            k_ready_sources * k_ready_chunks
            if k_ready_chunks
            else k_batch
            if k_batch_ready
            else args.tp_size * args.p2p_chunks_per_source
        ),
        source_ready_chunk_major_a=chunk_major_a,
        source_ready_chunk_major_scale=raw_chunk_major_scale,
        source_ready_source_count=args.tp_size,
        source_ready_chunks_per_source=args.p2p_chunks_per_source,
        source_ready_k_batch_wait=k_batch_ready,
        source_ready_k_major_a=k_major_a,
        source_ready_k_chunks=k_ready_chunks,
        source_ready_k_sources=k_ready_sources,
        source_work_count=source_work_count,
        source_ready_queue_workers=(
            args.ready_queue_workers if source_work_queue is not None else 0
        ),
        source_ready_queue_eligible=eligible_queue,
        source_ready_queue_stage_counts=queue_stage_counts,
        source_ready_queue_stage_masks=queue_stage_masks,
    )


def capture_graph(body, group, warmup_replays: int):
    barrier(group)
    body()
    barrier(group)
    graph = torch.cuda.CUDAGraph()
    with get_tp_group().graph_capture() as capture_context:
        with torch.cuda.graph(graph, stream=capture_context.stream):
            body()
    for _ in range(warmup_replays):
        graph.replay()
    barrier(group)
    return graph


def time_graph(graph, iterations: int, group, world: int):
    barrier(group)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        graph.replay()
    end.record()
    end.synchronize()
    local_us = start.elapsed_time(end) * 1000.0 / iterations
    local = torch.tensor([local_us], dtype=torch.float64, device="cuda")
    all_ranks = torch.empty(world, dtype=torch.float64, device="cuda")
    dist.all_gather_into_tensor(all_ranks, local, group=group)
    return [float(value) for value in all_ranks.cpu().tolist()]


def time_eager(body, iterations: int, group, world: int):
    barrier(group)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        body()
    end.record()
    end.synchronize()
    local_us = start.elapsed_time(end) * 1000.0 / iterations
    local = torch.tensor([local_us], dtype=torch.float64, device="cuda")
    all_ranks = torch.empty(world, dtype=torch.float64, device="cuda")
    dist.all_gather_into_tensor(all_ranks, local, group=group)
    return [float(value) for value in all_ranks.cpu().tolist()]


def summarize(samples_by_metric):
    result = {}
    for name, rounds in samples_by_metric.items():
        rank_max = [max(values) for values in rounds]
        result[name] = {
            "rank_max_us_by_round": rank_max,
            "median_rank_max_us": statistics.median(rank_max),
            "min_rank_max_us": min(rank_max),
            "max_rank_max_us": max(rank_max),
        }
    return result


def parse_args():
    parser = argparse.ArgumentParser(
        description="Pure-TP Stage1 BF16-vs-quantized AllGather benchmark"
    )
    parser.add_argument("--tp-size", type=int, default=TARGET_TP)
    parser.add_argument("--tokens", type=int, default=TARGET_M)
    parser.add_argument("--hidden", type=int, default=TARGET_H)
    parser.add_argument("--inter-dim", type=int, default=384)
    parser.add_argument("--experts", type=int, default=TARGET_EXPERTS)
    parser.add_argument("--topk", type=int, default=TARGET_TOPK)
    parser.add_argument("--tile-m", type=int, default=32)
    parser.add_argument("--tile-n", type=int, default=256)
    parser.add_argument("--tile-k", type=int, default=256)
    parser.add_argument(
        "--with-gemm1",
        action="store_true",
        help="append identical global sorting and FlyDSL GEMM1 tails",
    )
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--warmup-replays", type=int, default=2)
    parser.add_argument(
        "--direct-replay-skew-us",
        type=float,
        default=0.0,
        help=(
            "host delay applied to the final rank before each direct fused "
            "graph replay in a post-timing generation-skew stress"
        ),
    )
    parser.add_argument(
        "--direct-replay-skew-iterations",
        type=int,
        default=100,
        help="direct fused graph replays in the post-timing rank-skew stress",
    )
    parser.add_argument(
        "--eager-timing",
        action="store_true",
        help="time eager launches instead of capturing CUDA graphs",
    )
    parser.add_argument(
        "--source-schedule-expert-batch",
        type=int,
        default=4,
        help="expert locality group for source-ready tile scheduling",
    )
    parser.add_argument(
        "--ready-queue-workers",
        type=int,
        default=120,
        help="bounded dynamic GEMM workers per N tile",
    )
    parser.add_argument(
        "--relay-control-bytes-per-source",
        type=int,
        default=512 * 1024,
        help="dummy SDMA bytes per source for the control-dependency stage",
    )
    parser.add_argument("--gemm1-persist-m", type=int, default=1)
    parser.add_argument("--gemm-waves-per-eu", type=int, default=3)
    parser.add_argument(
        "--custom-ag-blocks",
        type=int,
        default=80,
        help="block cap for the registered custom all-gather overlap proof",
    )
    parser.add_argument(
        "--custom-ag-ready-stages",
        default="",
        help=(
            "comma-separated chunk indices that create eligible queue stages; "
            "empty selects every chunk"
        ),
    )
    parser.add_argument(
        "--custom-ag-natural-stage-order",
        action="store_true",
        help="keep expert-major tile order inside each eligible stage",
    )
    parser.add_argument(
        "--custom-ag-route-stage-order",
        action="store_true",
        help="group rows inside each expert by local/chunk payload arrival stage",
    )
    parser.add_argument(
        "--custom-ag-pad-ready-stage",
        type=int,
        default=-1,
        help=(
            "last arrival stage aligned to tile M without adding expert tiles; "
            "negative disables padding"
        ),
    )
    parser.add_argument(
        "--relay-prefetch-sources",
        type=int,
        default=1,
        help="peer sources completed before launching the ready-aware GEMM",
    )
    parser.add_argument(
        "--p2p-blocks-per-source",
        type=int,
        default=1,
        help="SM peer-pull workgroups assigned to each remote source",
    )
    parser.add_argument(
        "--p2p-blocks-by-source",
        default="",
        help="optional comma-separated WG counts in remote source arrival order",
    )
    parser.add_argument(
        "--p2p-chunks-per-source",
        type=int,
        default=1,
        help="ordered ready stages published while pulling each peer source",
    )
    parser.add_argument(
        "--gemm-reserved-cus",
        type=int,
        default=0,
        help="CUs excluded from the GEMM stream and left available to communication",
    )
    parser.add_argument(
        "--k-pipeline-batches",
        type=int,
        default=2,
        help="hidden-dimension transport/ready chunks",
    )
    parser.add_argument(
        "--k-pipeline-transport",
        choices=("custom", "fly", "peer", "sdma", "rccl"),
        default="custom",
        help="producer used by the hidden-dimension pipeline",
    )
    parser.add_argument(
        "--k-gemm-full-cus",
        action="store_true",
        help="run K-pipeline GEMM on an unmasked dedicated stream",
    )
    parser.add_argument(
        "--k-fly-blocks",
        type=int,
        default=80,
        help="fixed workgroups in the single-launch FlyDSL K all-gather",
    )
    parser.add_argument(
        "--k-fly-cache-modifier",
        type=int,
        default=0,
        help="buffer cache policy used by the FlyDSL K all-gather",
    )
    parser.add_argument(
        "--metrics",
        default="",
        help="optional comma-separated metric whitelist",
    )
    parser.add_argument("--seed", type=int, default=20260813)
    args = parser.parse_args()
    if args.tp_size <= 1 or args.tokens <= 0 or args.tokens % args.tp_size:
        parser.error("--tokens must be positive and divisible by --tp-size > 1")
    if args.hidden <= 0 or args.hidden % 32:
        parser.error("--hidden must be positive and divisible by 32")
    if args.inter_dim <= 0 or args.hidden % args.tile_k:
        parser.error("--inter-dim must be positive and --tile-k must divide hidden")
    if args.tile_m <= 0 or args.tile_n <= 0 or args.tile_k <= 0:
        parser.error("tile sizes must be positive")
    if args.experts <= 0 or args.topk <= 0 or args.topk > args.experts:
        parser.error("--experts/--topk must describe a valid top-k")
    if args.rounds <= 0 or args.iterations <= 0 or args.warmup_replays < 0:
        parser.error("rounds/iterations must be positive and warmup non-negative")
    if args.direct_replay_skew_us < 0:
        parser.error("--direct-replay-skew-us must be non-negative")
    if args.direct_replay_skew_iterations <= 0:
        parser.error("--direct-replay-skew-iterations must be positive")
    if args.direct_replay_skew_us and args.eager_timing:
        parser.error("direct replay skew stress requires graph timing")
    if args.source_schedule_expert_batch <= 0:
        parser.error("--source-schedule-expert-batch must be positive")
    if args.ready_queue_workers <= 0:
        parser.error("--ready-queue-workers must be positive")
    if args.gemm1_persist_m <= 0:
        parser.error("--gemm1-persist-m must be positive")
    if args.gemm_waves_per_eu <= 0:
        parser.error("--gemm-waves-per-eu must be positive")
    if not 1 <= args.custom_ag_blocks <= 128:
        parser.error("--custom-ag-blocks must be in [1, 128]")
    if args.p2p_blocks_per_source <= 0:
        parser.error("--p2p-blocks-per-source must be positive")
    if args.p2p_chunks_per_source <= 0:
        parser.error("--p2p-chunks-per-source must be positive")
    if args.custom_ag_pad_ready_stage >= args.p2p_chunks_per_source:
        parser.error("--custom-ag-pad-ready-stage must precede the final chunk")
    if (
        args.custom_ag_pad_ready_stage >= 0
        and not args.custom_ag_route_stage_order
    ):
        parser.error(
            "--custom-ag-pad-ready-stage requires --custom-ag-route-stage-order"
        )
    if args.gemm_reserved_cus < 0:
        parser.error("--gemm-reserved-cus must be non-negative")
    if args.k_fly_blocks <= 0:
        parser.error("--k-fly-blocks must be positive")
    if (
        args.k_pipeline_batches <= 1
        or args.hidden % args.k_pipeline_batches
        or (args.hidden // args.k_pipeline_batches) % args.tile_k
        or (
            (args.tp_size if args.k_pipeline_transport == "peer" else 1)
            * args.k_pipeline_batches
            > 32
        )
    ):
        parser.error(
            "K pipeline chunks must divide hidden into tile-K chunks and "
            "fit source-ready bits in int32"
        )
    if args.tp_size * args.p2p_chunks_per_source > 32:
        parser.error("source/chunk dependencies must fit in one int32 mask")
    if (args.tokens // args.tp_size) % args.p2p_chunks_per_source:
        parser.error("tokens per source must divide evenly into P2P chunks")
    if not 0 <= args.relay_prefetch_sources < args.tp_size:
        parser.error("--relay-prefetch-sources must be in [0, tp-size)")
    if (
        args.relay_control_bytes_per_source <= 0
        or args.relay_control_bytes_per_source % 16
    ):
        parser.error("--relay-control-bytes-per-source must be 16-byte aligned")
    args.metrics = tuple(
        value.strip() for value in args.metrics.split(",") if value.strip()
    )
    args.custom_ag_ready_stages = tuple(
        int(value.strip())
        for value in args.custom_ag_ready_stages.split(",")
        if value.strip()
    )
    if not args.custom_ag_ready_stages:
        args.custom_ag_ready_stages = tuple(
            range(args.p2p_chunks_per_source)
        )
    if (
        len(set(args.custom_ag_ready_stages))
        != len(args.custom_ag_ready_stages)
        or any(
            stage < 0 or stage >= args.p2p_chunks_per_source
            for stage in args.custom_ag_ready_stages
        )
        or args.p2p_chunks_per_source - 1
        not in args.custom_ag_ready_stages
    ):
        parser.error(
            "--custom-ag-ready-stages needs unique in-range chunks and the "
            "final chunk"
        )
    args.custom_ag_ready_stages = tuple(
        sorted(args.custom_ag_ready_stages)
    )
    args.p2p_blocks_by_source = tuple(
        int(value.strip())
        for value in args.p2p_blocks_by_source.split(",")
        if value.strip()
    )
    if args.p2p_blocks_by_source and (
        len(args.p2p_blocks_by_source) != args.tp_size - 1
        or any(count <= 0 for count in args.p2p_blocks_by_source)
    ):
        parser.error("--p2p-blocks-by-source needs tp-size-1 positive counts")
    if len(set(args.metrics)) != len(args.metrics):
        parser.error("--metrics entries must be unique")
    return args


def main():
    args = parse_args()
    rank, world, local_rank, device, group = setup_distributed(args.tp_size)
    graphs = {}
    holders = {}
    source_order = tuple((rank + offset) % world for offset in range(world))
    ring_source_order = tuple((rank - offset) % world for offset in range(world))
    dependency_count = world * args.p2p_chunks_per_source
    local_dependencies = tuple(
        rank * args.p2p_chunks_per_source + chunk
        for chunk in range(args.p2p_chunks_per_source)
    )
    dependency_order = local_dependencies + tuple(
        source * args.p2p_chunks_per_source + chunk
        for chunk in range(args.p2p_chunks_per_source)
        for source in source_order[1:]
    )
    rccl_chunk_metric_names = {
        "rccl_chunk_values_r",
        "rccl_chunk_values_serial",
        "gemm1_rccl_chunk_values",
        "gemm1_rccl_chunk_split",
    }
    ring_metric_names = {
        "ring_values_r",
        "ring_values_serial",
        "gemm1_ring_values",
    }
    k_pipeline_metric_names = {
        "k_values_r",
        "k_gemm_all_ready",
        "k_independent",
        "k_values_serial",
        "gemm1_k_values",
    }
    custom_ag_metric_names = {
        "custom_ag_values_r",
        "custom_ag_values_serial",
        "gemm1_custom_ag_independent",
        "gemm1_custom_ag_gfirst",
        "custom_ag_chunk_r",
        "custom_ag_chunk_serial",
        "gemm1_custom_ag_chunk",
        "custom_ag_chunk_queue_serial",
        "gemm1_custom_ag_chunk_queue",
        "gemm1_custom_ag_chunk_queue_quant",
        "custom_ag_chunk_qs_r",
        "custom_ag_chunk_qs_direct_r",
        "gemm1_custom_ag_chunk_queue_quant_qs_transport",
        "gemm1_custom_ag_chunk_queue_quant_qs_lds_consume",
        "gemm1_custom_ag_chunk_queue_quant_qs_direct_consume",
        "gemm1_custom_ag_chunk_queue_quant_qs_direct_route_consume",
        "custom_ag_chunk_queue_qs_lds_g",
        "custom_ag_chunk_queue_g",
    }
    custom_ag_eligible_metric_names = {
        "custom_ag_chunk_queue_serial",
        "gemm1_custom_ag_chunk_queue",
        "gemm1_custom_ag_chunk_queue_quant",
        "gemm1_custom_ag_chunk_queue_quant_qs_transport",
        "gemm1_custom_ag_chunk_queue_quant_qs_lds_consume",
        "gemm1_custom_ag_chunk_queue_quant_qs_direct_consume",
        "gemm1_custom_ag_chunk_queue_quant_qs_direct_route_consume",
        "custom_ag_chunk_queue_qs_lds_g",
        "custom_ag_chunk_queue_g",
    }
    ready_queue_metric_names = {
        "gemm1_ready_queue",
        "gemm1_relay_queue",
        *custom_ag_eligible_metric_names,
    }
    masked_gemm_metric_names = {"gemm1_ready_masked", *ready_queue_metric_names}
    ready_queue_requested = not args.metrics or bool(
        ready_queue_metric_names.intersection(args.metrics)
    )
    relay_metric_names = {
        "relay_control_r",
        "relay_control_serial",
        "gemm1_relay_no_wait",
        "gemm1_relay_wait",
        "relay_values_r",
        "relay_values_serial",
        "gemm1_relay_values",
        "gemm1_relay_queue",
        "p2p_values_r",
        "p2p_values_serial",
        "gemm1_p2p_no_wait",
        "gemm1_p2p_values",
        "gemm1_p2p_staged",
    }
    p2p_metric_names = {
        "p2p_values_r",
        "p2p_values_serial",
        "gemm1_p2p_no_wait",
        "gemm1_p2p_values",
        "gemm1_p2p_staged",
    }
    p2p_requested = not args.metrics or bool(
        p2p_metric_names.intersection(args.metrics)
    )
    p2p_staged_requested = not args.metrics or "gemm1_p2p_staged" in args.metrics
    rccl_chunk_requested = not args.metrics or bool(
        rccl_chunk_metric_names.intersection(args.metrics)
    )
    ring_requested = not args.metrics or bool(
        ring_metric_names.intersection(args.metrics)
    )
    k_pipeline_requested = not args.metrics or bool(
        k_pipeline_metric_names.intersection(args.metrics)
    )
    custom_ag_requested = not args.metrics or bool(
        custom_ag_metric_names.intersection(args.metrics)
    )
    selected_custom_ag_metrics = (
        custom_ag_metric_names
        if not args.metrics
        else custom_ag_metric_names.intersection(args.metrics)
    )
    custom_ag_eligible_requested = not args.metrics or bool(
        custom_ag_eligible_metric_names.intersection(args.metrics)
    )
    rccl_split_requested = not args.metrics or (
        "gemm1_rccl_chunk_split" in args.metrics
    )
    masked_gemm_requested = (
        rccl_chunk_requested
        or ring_requested
        or k_pipeline_requested
        or p2p_requested
        or bool(masked_gemm_metric_names.intersection(args.metrics))
    )
    masked_gemm_stream_ptr = 0
    masked_gemm_hip = None
    masked_relay_stream_ptr = 0
    masked_relay_hip = None
    k_pipeline_relay_stream_ptr = 0
    k_pipeline_relay_hip = None
    relay_requested = not args.metrics or bool(
        relay_metric_names.intersection(args.metrics)
    )
    stage_sort_requested = "route_prep_stage" in args.metrics
    try:
        log_stage(rank, "build deterministic source-local inputs")
        hidden, topk_ids, topk_weights = make_local_inputs(args, rank, device)
        local_q, local_scale = quantize(hidden)

        log_stage(rank, "correctness: C1 payload equals V1 global quantization")
        global_hidden_rccl = all_gather(hidden, use_custom=False)
        global_hidden_custom = all_gather(hidden, use_custom=True)
        global_q_ref, global_scale_ref = quantize(global_hidden_rccl)
        (
            global_q_candidate,
            global_scale_candidate,
            global_ids_candidate,
            global_weights_candidate,
        ) = gather_quantized_payload(local_q, local_scale, topk_ids, topk_weights)
        global_ids_ref = all_gather(topk_ids, use_custom=False)
        global_weights_ref = all_gather(topk_weights, use_custom=False)
        torch.cuda.synchronize()

        correctness = {
            "bf16_custom_vs_rccl_byte_mismatches": int(
                (
                    global_hidden_custom.view(torch.uint8)
                    != global_hidden_rccl.view(torch.uint8)
                ).sum().item()
            ),
            "quant_payload_byte_mismatches": int(
                (
                    global_q_candidate.view(torch.uint8)
                    != global_q_ref.view(torch.uint8)
                ).sum().item()
            ),
            "scale_byte_mismatches": int(
                (global_scale_candidate != global_scale_ref).sum().item()
            ),
            "route_id_mismatches": int(
                (global_ids_candidate != global_ids_ref).sum().item()
            ),
            "route_weight_bit_mismatches": int(
                (
                    global_weights_candidate.view(torch.int32)
                    != global_weights_ref.view(torch.int32)
                ).sum().item()
            ),
        }
        if any(correctness.values()):
            raise AssertionError(f"Stage1 input correctness failed: {correctness}")

        w1 = None
        w1_scale = None
        global_metadata = None
        stage1_ref = None
        if args.with_gemm1:
            log_stage(rank, "correctness: identical route/GEMM1 tails")
            w1, w1_scale = make_w1(args, rank, device)
            global_metadata = prepare_stage1_metadata(
                args, global_scale_ref, global_ids_ref, global_weights_ref
            )
            candidate_metadata = prepare_stage1_metadata(
                args,
                global_scale_candidate,
                global_ids_candidate,
                global_weights_candidate,
            )
            stage1_ref = run_stage1_compute(
                args, global_q_ref, w1, w1_scale, global_metadata
            )
            stage1_candidate = run_stage1_compute(
                args, global_q_candidate, w1, w1_scale, candidate_metadata
            )
            torch.cuda.synchronize()
            correctness["stage1_output_byte_mismatches"] = int(
                (
                    stage1_candidate.view(torch.uint8)
                    != stage1_ref.view(torch.uint8)
                ).sum().item()
            )
            if correctness["stage1_output_byte_mismatches"]:
                raise AssertionError(
                    f"Stage1 common tail mismatch: {correctness}"
                )
            if args.custom_ag_route_stage_order:
                global_metadata = reorder_metadata_by_ready_stage(
                    args,
                    global_metadata,
                    global_scale_ref,
                    rank=rank,
                    topk_ids=global_ids_ref,
                )
                if args.custom_ag_pad_ready_stage >= 0:
                    global_metadata = pad_ready_stage_boundary(
                        args,
                        global_metadata,
                        global_scale_ref,
                        rank=rank,
                        ready_stage=args.custom_ag_pad_ready_stage,
                    )
                    log_stage(
                        rank,
                        "ready-stage padding valid/capacity tiles="
                        f"{int(global_metadata[3][0].item()) // args.tile_m}/"
                        f"{global_metadata[2].numel()}",
                    )
                reordered_stage1 = run_stage1_compute(
                    args, global_q_ref, w1, w1_scale, global_metadata
                )
                torch.cuda.synchronize()
                correctness["route_stage_order_output_byte_mismatches"] = int(
                    (
                        reordered_stage1.view(torch.uint8)
                        != stage1_ref.view(torch.uint8)
                    )
                    .sum()
                    .item()
                )
                if correctness["route_stage_order_output_byte_mismatches"]:
                    raise AssertionError(
                        "Stage1 ready-stage route order mismatch: "
                        f"{correctness}"
                    )
            if stage_sort_requested:
                if not args.custom_ag_route_stage_order:
                    raise ValueError(
                        "route_prep_stage requires --custom-ag-route-stage-order"
                    )
                stage_route = prepare_stage1_route_metadata(
                    args,
                    global_ids_ref,
                    global_weights_ref,
                    stage_order_rank=rank,
                )
                torch.cuda.synchronize()
                valid_rows = int(stage_route[3][0].item())
                valid_tiles = valid_rows // args.tile_m
                expected_ids = global_metadata[0][:valid_rows]
                expected_tokens = expected_ids & 0xFFFFFF
                expected_slots = (
                    torch.bitwise_right_shift(expected_ids, 24) & 0xFF
                )
                route_rows = (expected_tokens < args.tokens) & (
                    expected_slots < args.topk
                )
                padding_rows = ~route_rows
                stage_correctness = {
                    "stage_sort_route_id_mismatches": int(
                        (
                            stage_route[0][:valid_rows][route_rows]
                            != expected_ids[route_rows]
                        )
                        .sum()
                        .item()
                    ),
                    "stage_sort_padding_token_mismatches": int(
                        (
                            (
                                stage_route[0][:valid_rows][padding_rows]
                                & 0xFFFFFF
                            )
                            != args.tokens
                        )
                        .sum()
                        .item()
                    ),
                    "stage_sort_weight_bit_mismatches": int(
                        (
                            stage_route[1][:valid_rows].view(torch.int32)
                            != global_metadata[1][:valid_rows].view(torch.int32)
                        )
                        .sum()
                        .item()
                    ),
                    "stage_sort_expert_mismatches": int(
                        (
                            stage_route[2][:valid_tiles]
                            != global_metadata[2][:valid_tiles]
                        )
                        .sum()
                        .item()
                    ),
                    "stage_sort_num_valid_mismatches": int(
                        (stage_route[3] != global_metadata[3]).sum().item()
                    ),
                }
                correctness.update(stage_correctness)
                if any(stage_correctness.values()):
                    raise AssertionError(
                        "Stage1 production stage-order sort mismatch: "
                        f"{stage_correctness}"
                    )
        def run_quant_local():
            holders["quant_local"] = quantize(hidden)

        def run_quant_global():
            holders["quant_global"] = quantize(global_hidden_rccl)

        def run_bf16_ag(use_custom: bool, key: str):
            holders[key] = all_gather(hidden, use_custom=use_custom)

        def run_quant_payload_ag():
            holders["ag_quant_payload_rccl"] = gather_quantized_payload(
                local_q, local_scale, topk_ids, topk_weights
            )

        def run_v1_input(use_custom: bool, key: str):
            gathered_hidden = all_gather(hidden, use_custom=use_custom)
            gathered_ids = all_gather(topk_ids, use_custom=use_custom)
            gathered_weights = all_gather(topk_weights, use_custom=use_custom)
            gathered_q, gathered_scale = quantize(gathered_hidden)
            holders[key] = (
                gathered_q,
                gathered_scale,
                gathered_ids,
                gathered_weights,
            )

        def run_c1_input_quant_rccl():
            source_q, source_scale = quantize(hidden)
            holders["c1_input_quant_rccl"] = gather_quantized_payload(
                source_q, source_scale, topk_ids, topk_weights
            )

        def run_route_prep():
            holders["route_prep"] = prepare_stage1_metadata(
                args, global_scale_ref, global_ids_ref, global_weights_ref
            )

        def run_route_prep_stage():
            holders["route_prep_stage"] = prepare_stage1_route_metadata(
                args,
                global_ids_ref,
                global_weights_ref,
                stage_order_rank=rank,
            )

        def run_route_prep_expert():
            holders["route_prep_expert"] = prepare_stage1_route_metadata(
                args, global_ids_ref, global_weights_ref
            )

        def run_gemm1_compute():
            holders["gemm1_compute"] = run_stage1_compute(
                args, global_q_ref, w1, w1_scale, global_metadata
            )

        source_ready_all = torch.full(
            (1,),
            signed_i32((1 << dependency_count) - 1),
            dtype=torch.int32,
            device=device,
        )
        local_ready_value = signed_i32(
            ((1 << args.p2p_chunks_per_source) - 1)
            << (rank * args.p2p_chunks_per_source)
        )
        tile_source_masks = None
        tile_schedule = None
        source_work_queue = None
        ring_tile_schedule = None
        tile_source_dependency_histogram = None
        scheduled_prefix_dependency_histogram = None
        scheduled_prefix_ready_after_chunk0 = None
        relay_stream = None
        relay_src = None
        relay_dst = None
        relay_initial_ready = None
        relay_hip = None
        relay_prefetch_event = None
        relay_x_dst = None
        relay_p2p_x_dst = None
        peer_rank_data = None
        p2p_done = None
        p2p_started = None
        p2p_stream = None
        p2p_stage_schedules = None
        p2p_stage_work_counts = None
        p2p_stage_ready_masks = None
        p2p_stage_out = None
        rccl_chunk_stream = None
        rccl_chunk_events = None
        rccl_chunk_x_dst = None
        rccl_chunk_metadata = None
        rccl_stage_schedules = None
        rccl_stage_work_counts = None
        rccl_split_out = None
        masked_gemm_stream = None
        ring_stream = None
        ring_x_dst = None
        k_pipeline_stream = None
        k_pipeline_gemm_stream = None
        k_pipeline_events = None
        k_pipeline_copy_streams = None
        k_pipeline_copy_events = None
        k_pipeline_ca_comm = None
        k_pipeline_custom_inputs = None
        k_pipeline_hip = None
        k_pipeline_peer_ptrs = None
        k_pipeline_ready = None
        k_pipeline_source_done = None
        k_pipeline_started = None
        k_pipeline_prepared = None
        local_q_kmajor = None
        k_pipeline_x_dst = None
        k_stage1_ref = None
        custom_ag_ca_comm = None
        custom_ag_dst = None
        custom_ag_stream = None
        custom_ag_ready = None
        custom_ag_g_ready = None
        custom_ag_g_work_queue = None
        custom_ag_chunk_inputs = None
        custom_ag_chunk_dst = None
        custom_ag_scale_chunk_inputs = None
        custom_ag_direct_chunk_inputs = None
        custom_ag_direct_scale_chunk_inputs = None
        custom_ag_scale_chunk_dst = None
        custom_ag_raw_scale_metadata = None
        custom_ag_chunk_events = None
        custom_ag_eligible_schedule = None
        custom_ag_eligible_stage_work_counts = None
        custom_ag_eligible_stage_ready_masks = None
        custom_ag_eligible_work_count = 0
        if global_metadata is not None:
            tile_source_masks = build_tile_source_masks(
                global_metadata[0],
                global_metadata[2].numel(),
                tile_m=args.tile_m,
                tokens=args.tokens,
                tokens_per_source=args.tokens // args.tp_size,
                source_count=args.tp_size,
                chunks_per_source=args.p2p_chunks_per_source,
            )
            tile_schedule = build_tile_source_schedule(
                tile_source_masks,
                global_metadata[2],
                dependency_order,
                int(global_metadata[3][0].item()) // args.tile_m,
                args.source_schedule_expert_batch,
            )
            if ready_queue_requested:
                source_work_queue = torch.zeros(
                    32, dtype=torch.int32, device=device
                )
            if ring_requested:
                if args.p2p_chunks_per_source != 1:
                    raise ValueError("ring source staging currently requires one chunk")
                ring_tile_schedule = build_tile_source_schedule(
                    tile_source_masks,
                    global_metadata[2],
                    ring_source_order,
                    int(global_metadata[3][0].item()) // args.tile_m,
                    args.source_schedule_expert_batch,
                )
                ring_stream = torch.cuda.Stream(device=device, priority=-1)
                ring_x_dst = torch.empty_like(global_q_ref)
                ring_x_dst.view(torch.uint8).fill_(0xFF)
            valid_tile_count = int(global_metadata[3][0].item()) // args.tile_m
            dependency_counts = [
                int(mask).bit_count()
                for mask in tile_source_masks[:valid_tile_count].cpu().tolist()
            ]
            tile_source_dependency_histogram = {
                str(count): dependency_counts.count(count)
                for count in sorted(set(dependency_counts))
            }
            prefix_tiles = min(
                valid_tile_count,
                torch.cuda.get_device_properties(device).multi_processor_count,
            )
            prefix_ids = tile_schedule[:prefix_tiles].to(torch.int64)
            prefix_dependency_counts = [
                int(mask).bit_count()
                for mask in tile_source_masks[prefix_ids].cpu().tolist()
            ]
            scheduled_prefix_dependency_histogram = {
                str(count): prefix_dependency_counts.count(count)
                for count in sorted(set(prefix_dependency_counts))
            }
            ready_after_chunk0 = int(local_ready_value) & 0xFFFFFFFF
            for source in range(args.tp_size):
                ready_after_chunk0 |= 1 << (
                    source * args.p2p_chunks_per_source
                )
            prefix_masks = [
                int(mask) & 0xFFFFFFFF
                for mask in tile_source_masks[prefix_ids].cpu().tolist()
            ]
            scheduled_prefix_ready_after_chunk0 = sum(
                (mask & ready_after_chunk0) == mask for mask in prefix_masks
            )
            log_stage(
                rank,
                "tile source dependencies all="
                f"{tile_source_dependency_histogram} first_cu="
                f"{scheduled_prefix_dependency_histogram} ready_after_c0="
                f"{scheduled_prefix_ready_after_chunk0}/{prefix_tiles}",
            )
            stage1_ready = run_stage1_compute(
                args,
                global_q_ref,
                w1,
                w1_scale,
                global_metadata,
                source_ready=source_ready_all,
                tile_source_masks=tile_source_masks,
                tile_schedule=tile_schedule,
            )
            torch.cuda.synchronize()
            correctness["gemm1_ready_output_byte_mismatches"] = int(
                (stage1_ready.view(torch.uint8) != stage1_ref.view(torch.uint8))
                .sum()
                .item()
            )
            if correctness["gemm1_ready_output_byte_mismatches"]:
                raise AssertionError(
                    f"Stage1 source-ready prologue mismatch: {correctness}"
                )
            if ready_queue_requested:
                stage1_ready_queue = run_stage1_compute(
                    args,
                    global_q_ref,
                    w1,
                    w1_scale,
                    global_metadata,
                    source_ready=source_ready_all,
                    tile_source_masks=tile_source_masks,
                    tile_schedule=tile_schedule,
                    source_work_queue=source_work_queue,
                )
                torch.cuda.synchronize()
                correctness["gemm1_ready_queue_output_byte_mismatches"] = int(
                    (
                        stage1_ready_queue.view(torch.uint8)
                        != stage1_ref.view(torch.uint8)
                    )
                    .sum()
                    .item()
                )
                if correctness["gemm1_ready_queue_output_byte_mismatches"]:
                    raise AssertionError(
                        f"Stage1 ready queue mismatch: {correctness}"
                    )

            if masked_gemm_requested and args.gemm_reserved_cus:
                (
                    masked_gemm_stream,
                    masked_gemm_hip,
                    masked_gemm_stream_ptr,
                ) = create_cu_masked_stream(device, args.gemm_reserved_cus)

            if k_pipeline_requested:
                k_batch = args.k_pipeline_batches
                k_dim = args.hidden // k_batch
                local_rows = args.tokens // args.tp_size
                local_q_kmajor = (
                    local_q.view(local_rows, k_batch, k_dim)
                    .permute(1, 0, 2)
                    .contiguous()
                )
                k_pipeline_prepared = (
                    global_q_ref.view(args.tokens, k_batch, k_dim)
                    .permute(1, 0, 2)
                    .contiguous()
                    .view_as(global_q_ref)
                )
                k_pipeline_x_dst = torch.empty_like(global_q_ref)
                k_pipeline_x_dst.view(torch.uint8).fill_(0xFF)
                k_pipeline_x_dst.view(
                    k_batch, args.tp_size, local_rows, k_dim
                )[:, rank].copy_(local_q_kmajor)
                k_pipeline_ready = torch.zeros(
                    1, dtype=torch.int32, device=device
                )
                k_pipeline_stream = torch.cuda.Stream(
                    device=device, priority=-1
                )
                k_pipeline_gemm_stream = torch.cuda.Stream(
                    device=device, priority=0
                )
                k_pipeline_events = [
                    torch.cuda.Event(enable_timing=True)
                    for _ in range(k_batch)
                ]
                if args.k_pipeline_transport in ("fly", "peer", "sdma"):
                    communicator = get_tp_group().device_communicator
                    ca_comm = (
                        communicator.ca_comm
                        if communicator is not None
                        else None
                    )
                    if ca_comm is None or ca_comm.disabled:
                        raise RuntimeError(
                            "custom-AR IPC communicator is unavailable"
                        )
                    ca_comm.register_input_buffer(local_q_kmajor)
                    dist.barrier(group=group)
                    k_rank_data = (
                        ca_comm.get_registered_input_buffer_rank_data(
                            local_q_kmajor
                        )
                    )
                    if args.k_pipeline_transport == "sdma":
                        k_pipeline_hip = load_hip_runtime()
                        k_pipeline_peer_ptrs = read_rank_data_ptrs(
                            k_pipeline_hip, k_rank_data, args.tp_size
                        )
                    else:
                        k_pipeline_peer_ptrs = k_rank_data
                if args.k_pipeline_transport == "sdma":
                    k_pipeline_hip.hipMemcpyAsync.argtypes = [
                        ctypes.c_void_p,
                        ctypes.c_void_p,
                        ctypes.c_size_t,
                        ctypes.c_int,
                        ctypes.c_void_p,
                    ]
                    k_pipeline_hip.hipMemcpyAsync.restype = ctypes.c_int
                    k_pipeline_hip.hipStreamWriteValue32.argtypes = [
                        ctypes.c_void_p,
                        ctypes.c_void_p,
                        ctypes.c_uint32,
                        ctypes.c_uint32,
                    ]
                    k_pipeline_hip.hipStreamWriteValue32.restype = ctypes.c_int
                    k_pipeline_copy_streams = [
                        torch.cuda.Stream(device=device, priority=-1)
                        for _ in range(args.tp_size)
                    ]
                    k_pipeline_copy_events = [
                        [
                            torch.cuda.Event()
                            for _ in range(args.tp_size)
                        ]
                        for _ in range(k_batch)
                    ]
                elif args.k_pipeline_transport == "peer":
                    if not args.gemm_reserved_cus:
                        raise ValueError(
                            "peer K pipeline requires --gemm-reserved-cus"
                        )
                    (
                        k_pipeline_stream,
                        k_pipeline_relay_hip,
                        k_pipeline_relay_stream_ptr,
                    ) = create_cu_masked_stream(
                        device,
                        args.gemm_reserved_cus,
                        reserved_subset=True,
                    )
                    k_pipeline_source_done = torch.zeros(
                        k_batch, dtype=torch.int32, device=device
                    )
                    k_pipeline_started = torch.zeros(
                        1, dtype=torch.int32, device=device
                    )
                elif args.k_pipeline_transport == "fly":
                    if not args.gemm_reserved_cus:
                        raise ValueError(
                            "FlyDSL K pipeline requires --gemm-reserved-cus"
                        )
                    (
                        k_pipeline_stream,
                        k_pipeline_relay_hip,
                        k_pipeline_relay_stream_ptr,
                    ) = create_cu_masked_stream(
                        device,
                        args.gemm_reserved_cus,
                        reserved_subset=True,
                    )
                    if not args.k_gemm_full_cus:
                        k_pipeline_gemm_stream = masked_gemm_stream
                    k_pipeline_source_done = torch.zeros(
                        k_batch, dtype=torch.int32, device=device
                    )
                elif args.k_pipeline_transport == "custom":
                    if not args.gemm_reserved_cus:
                        raise ValueError(
                            "custom K pipeline requires --gemm-reserved-cus"
                        )
                    communicator = get_tp_group().device_communicator
                    k_pipeline_ca_comm = (
                        communicator.ca_comm
                        if communicator is not None
                        else None
                    )
                    if (
                        k_pipeline_ca_comm is None
                        or k_pipeline_ca_comm.disabled
                    ):
                        raise RuntimeError(
                            "custom-AR communicator is unavailable"
                        )
                    k_pipeline_custom_inputs = [
                        local_q_kmajor[batch].view(torch.float16)
                        for batch in range(k_batch)
                    ]
                    for custom_input in k_pipeline_custom_inputs:
                        k_pipeline_ca_comm.register_input_buffer(custom_input)
                    dist.barrier(group=group)
                    (
                        k_pipeline_stream,
                        k_pipeline_relay_hip,
                        k_pipeline_relay_stream_ptr,
                    ) = create_cu_masked_stream(
                        device,
                        args.gemm_reserved_cus,
                        reserved_subset=True,
                    )
                    if not args.k_gemm_full_cus:
                        k_pipeline_gemm_stream = masked_gemm_stream
                k_stage1_ref = stage1_ref

            if rccl_chunk_requested:
                rccl_chunk_stream = torch.cuda.Stream(
                    device=device, priority=-1
                )
                rccl_chunk_events = [
                    torch.cuda.Event()
                    for _ in range(args.p2p_chunks_per_source)
                ]
                rccl_chunk_x_dst = torch.empty_like(global_q_ref)
                rccl_chunk_x_dst.view(torch.uint8).fill_(0xFF)
                rccl_chunk_metadata = global_metadata
                scheduled_ids = tile_schedule.to(torch.int64)
                scheduled_valid = scheduled_ids < valid_tile_count
                scheduled_masks = tile_source_masks[scheduled_ids]
                assigned = torch.zeros_like(scheduled_valid)
                rccl_stage_schedules = []
                rccl_stage_work_counts = []
                stage_ready_mask = int(local_ready_value) & 0xFFFFFFFF
                for chunk in range(args.p2p_chunks_per_source):
                    for source in range(args.tp_size):
                        stage_ready_mask |= 1 << (
                            source * args.p2p_chunks_per_source + chunk
                        )
                    ready_now = (
                        (
                            scheduled_masks
                            & signed_i32(stage_ready_mask)
                        )
                        == scheduled_masks
                    ) & scheduled_valid
                    stage_members = ready_now & ~assigned
                    stage_ids = scheduled_ids[stage_members].to(torch.int32)
                    stage_schedule = tile_schedule.clone()
                    stage_schedule[: stage_ids.numel()].copy_(stage_ids)
                    rccl_stage_schedules.append(stage_schedule)
                    rccl_stage_work_counts.append(stage_ids.numel())
                    assigned |= stage_members
                if int(assigned.sum().item()) != valid_tile_count:
                    raise RuntimeError("RCCL stage partition missed GEMM tiles")
                rccl_split_out = torch.empty_like(stage1_ref)

            if custom_ag_requested:
                communicator = get_tp_group().device_communicator
                custom_ag_ca_comm = (
                    communicator.ca_comm
                    if communicator is not None
                    else None
                )
                if custom_ag_ca_comm is None or custom_ag_ca_comm.disabled:
                    raise RuntimeError(
                        "custom-AR IPC communicator is unavailable"
                    )
                custom_ag_ca_comm.register_input_buffer(local_q)
                custom_tokens_per_chunk = (
                    local_q.shape[0] // args.p2p_chunks_per_source
                )
                custom_ag_chunk_inputs = tuple(
                    local_q[
                        chunk
                        * custom_tokens_per_chunk : (chunk + 1)
                        * custom_tokens_per_chunk
                    ]
                    for chunk in range(args.p2p_chunks_per_source)
                )
                for chunk_input in custom_ag_chunk_inputs[1:]:
                    custom_ag_ca_comm.register_input_buffer(chunk_input)
                custom_ag_ca_comm.register_input_buffer(local_scale)
                custom_ag_scale_chunk_inputs = tuple(
                    local_scale[
                        chunk
                        * custom_tokens_per_chunk : (chunk + 1)
                        * custom_tokens_per_chunk
                    ]
                    for chunk in range(args.p2p_chunks_per_source)
                )
                for chunk_input in custom_ag_scale_chunk_inputs[1:]:
                    custom_ag_ca_comm.register_input_buffer(chunk_input)
                dist.barrier(group=group)
                custom_ag_dst = torch.empty_like(global_q_ref)
                custom_ag_chunk_dst = torch.empty_like(global_q_ref)
                custom_ag_scale_chunk_dst = torch.empty_like(
                    global_scale_ref
                )
                direct_value_layout = custom_ag_chunk_dst.view(
                    args.p2p_chunks_per_source,
                    args.tp_size,
                    custom_tokens_per_chunk,
                    args.hidden,
                )
                direct_scale_layout = custom_ag_scale_chunk_dst.view(
                    args.p2p_chunks_per_source,
                    args.tp_size,
                    custom_tokens_per_chunk,
                    args.hidden // 32,
                )
                custom_ag_direct_chunk_inputs = tuple(
                    direct_value_layout[chunk, rank]
                    for chunk in range(args.p2p_chunks_per_source)
                )
                custom_ag_direct_scale_chunk_inputs = tuple(
                    direct_scale_layout[chunk, rank]
                    for chunk in range(args.p2p_chunks_per_source)
                )
                for direct_input in (
                    *custom_ag_direct_chunk_inputs,
                    *custom_ag_direct_scale_chunk_inputs,
                ):
                    custom_ag_ca_comm.register_input_buffer(direct_input)
                dist.barrier(group=group)
                custom_ag_raw_scale_metadata = (
                    *global_metadata[:4],
                    custom_ag_scale_chunk_dst,
                )
                custom_ag_stream = torch.cuda.Stream(
                    device=device, priority=-1
                )
                custom_ag_ready = torch.zeros(
                    1, dtype=torch.int32, device=device
                )
                custom_ag_g_ready = torch.full(
                    (1,),
                    signed_i32((1 << dependency_count) - 1),
                    dtype=torch.int32,
                    device=device,
                )
                custom_ag_g_work_queue = torch.zeros(
                    32, dtype=torch.int32, device=device
                )
                custom_ag_chunk_events = tuple(
                    torch.cuda.Event()
                    for _ in range(args.p2p_chunks_per_source)
                )
                if custom_ag_eligible_requested:
                    scheduled_ids = (
                        torch.arange(
                            tile_schedule.numel(),
                            dtype=torch.int64,
                            device=device,
                        )
                        if args.custom_ag_natural_stage_order
                        else tile_schedule.to(torch.int64)
                    )
                    scheduled_valid = scheduled_ids < valid_tile_count
                    scheduled_masks = tile_source_masks[scheduled_ids]
                    assigned = torch.zeros_like(scheduled_valid)
                    stage_ids = []
                    stage_work_counts = []
                    stage_ready_masks = []
                    stage_ready_mask = int(local_ready_value) & 0xFFFFFFFF
                    ready_masks = [stage_ready_mask]
                    for chunk in range(args.p2p_chunks_per_source):
                        for source in range(args.tp_size):
                            stage_ready_mask |= 1 << (
                                source * args.p2p_chunks_per_source + chunk
                            )
                        if chunk in args.custom_ag_ready_stages:
                            ready_masks.append(stage_ready_mask)
                    for stage_ready_mask in ready_masks:
                        ready_now = (
                            (
                                scheduled_masks
                                & signed_i32(stage_ready_mask)
                            )
                            == scheduled_masks
                        ) & scheduled_valid
                        stage_members = ready_now & ~assigned
                        current_stage_ids = scheduled_ids[stage_members].to(
                            torch.int32
                        )
                        if current_stage_ids.numel():
                            stage_ids.append(current_stage_ids)
                            stage_work_counts.append(current_stage_ids.numel())
                            stage_ready_masks.append(
                                signed_i32(stage_ready_mask)
                            )
                        assigned |= stage_members
                    if int(assigned.sum().item()) != valid_tile_count:
                        raise RuntimeError(
                            "custom-AG ready-stage partition missed GEMM tiles"
                        )
                    invalid_ids = scheduled_ids[~scheduled_valid].to(
                        torch.int32
                    )
                    ordered_ids = torch.cat((*stage_ids, invalid_ids))
                    custom_ag_eligible_schedule = tile_schedule.clone()
                    custom_ag_eligible_schedule.copy_(ordered_ids)
                    custom_ag_eligible_stage_work_counts = tuple(
                        int(count) for count in stage_work_counts
                    )
                    custom_ag_eligible_stage_ready_masks = tuple(
                        int(mask) for mask in stage_ready_masks
                    )
                    custom_ag_eligible_work_count = valid_tile_count
                    log_stage(
                        rank,
                        "custom-AG eligible stage work="
                        f"{custom_ag_eligible_stage_work_counts}",
                    )

            if relay_requested:
                relay_stream = torch.cuda.Stream(device=device, priority=-1)
                relay_bytes = (
                    args.relay_control_bytes_per_source * args.tp_size
                )
                relay_src = (
                    global_q_ref.view(torch.uint8).reshape(-1)[:relay_bytes]
                    .clone()
                    .contiguous()
                )
                relay_dst = torch.empty_like(relay_src)
                control_begin = rank * args.relay_control_bytes_per_source
                control_end = control_begin + args.relay_control_bytes_per_source
                relay_dst[control_begin:control_end].copy_(
                    relay_src[control_begin:control_end]
                )
                relay_initial_ready = torch.full(
                    (1,),
                    local_ready_value,
                    dtype=torch.int32,
                    device=device,
                )
                relay_hip = load_hip_runtime()
                relay_hip.hipStreamWriteValue32.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_uint32,
                    ctypes.c_uint32,
                ]
                relay_hip.hipStreamWriteValue32.restype = ctypes.c_int
                relay_prefetch_event = torch.cuda.Event()
                relay_x_dst = torch.empty_like(global_q_ref)
                local_rows = args.tokens // args.tp_size
                local_begin = rank * local_rows
                local_end = local_begin + local_rows
                relay_x_dst[local_begin:local_end].copy_(
                    global_q_ref[local_begin:local_end]
                )
                if p2p_requested:
                    if p2p_staged_requested and args.p2p_chunks_per_source != 1:
                        raise ValueError("P2P source staging currently requires one chunk")
                    communicator = get_tp_group().device_communicator
                    ca_comm = (
                        communicator.ca_comm
                        if communicator is not None
                        else None
                    )
                    if ca_comm is None or ca_comm.disabled:
                        raise RuntimeError(
                            "custom-AR IPC communicator is unavailable"
                        )
                    ca_comm.register_input_buffer(local_q)
                    dist.barrier(group=group)
                    peer_rank_data = (
                        ca_comm.get_registered_input_buffer_rank_data(local_q)
                    )
                    if int(peer_rank_data) <= 0:
                        raise RuntimeError("registered peer RankData is unavailable")
                    p2p_done = torch.zeros(
                        dependency_count, dtype=torch.int32, device=device
                    )
                    p2p_started = torch.zeros(
                        1, dtype=torch.int32, device=device
                    )
                    if args.gemm_reserved_cus:
                        (
                            p2p_stream,
                            masked_relay_hip,
                            masked_relay_stream_ptr,
                        ) = create_cu_masked_stream(
                            device,
                            args.gemm_reserved_cus,
                            reserved_subset=True,
                        )
                    else:
                        p2p_stream = torch.cuda.Stream(
                            device=device, priority=-1
                        )
                    relay_p2p_x_dst = torch.empty_like(global_q_ref)
                    relay_p2p_x_dst.view(torch.uint8).fill_(0xFF)
                    relay_p2p_x_dst[local_begin:local_end].copy_(local_q)
                    if p2p_staged_requested:
                        scheduled_ids = tile_schedule.to(torch.int64)
                        scheduled_valid = scheduled_ids < valid_tile_count
                        scheduled_masks = tile_source_masks[scheduled_ids]
                        assigned = torch.zeros_like(scheduled_valid)
                        p2p_stage_schedules = []
                        p2p_stage_work_counts = []
                        p2p_stage_ready_masks = []
                        cumulative_mask = 0
                        for source in source_order:
                            cumulative_mask |= 1 << source
                            ready_now = (
                                (
                                    scheduled_masks
                                    & signed_i32(cumulative_mask)
                                )
                                == scheduled_masks
                            ) & scheduled_valid
                            stage_members = ready_now & ~assigned
                            stage_ids = scheduled_ids[stage_members].to(torch.int32)
                            stage_schedule = tile_schedule.clone()
                            stage_schedule[: stage_ids.numel()].copy_(stage_ids)
                            p2p_stage_schedules.append(stage_schedule)
                            p2p_stage_work_counts.append(stage_ids.numel())
                            p2p_stage_ready_masks.append(
                                signed_i32(cumulative_mask)
                            )
                            assigned |= stage_members
                        if int(assigned.sum().item()) != valid_tile_count:
                            raise RuntimeError("P2P source partition missed GEMM tiles")
                        p2p_stage_out = torch.empty_like(stage1_ref)
                    dist.barrier(group=group)

        def reset_rccl_chunk_relay():
            source_ready_all.fill_(local_ready_value)
            tokens_per_chunk = (
                args.tokens
                // args.tp_size
                // args.p2p_chunks_per_source
            )
            dst_layout = rccl_chunk_x_dst.view(
                args.p2p_chunks_per_source,
                args.tp_size,
                tokens_per_chunk,
                args.hidden,
            )
            src_layout = local_q.view(
                args.p2p_chunks_per_source,
                tokens_per_chunk,
                args.hidden,
            )
            for chunk in range(args.p2p_chunks_per_source):
                dst_layout[chunk, rank].copy_(src_layout[chunk])

        k_timeline_active = False
        k_timeline_events = {
            name: torch.cuda.Event(enable_timing=True)
            for name in ("origin", "r_begin", "r_end", "g_begin", "g_end")
        }

        def reset_k_pipeline():
            if args.k_pipeline_transport == "peer":
                k_batch = args.k_pipeline_batches
                k_dim = args.hidden // k_batch
                local_rows = args.tokens // args.tp_size
                k_pipeline_x_dst.view(
                    k_batch, args.tp_size, local_rows, k_dim
                )[:, rank].copy_(local_q_kmajor)
                k_pipeline_ready.fill_(
                    signed_i32(
                        sum(
                            1 << (rank * k_batch + batch)
                            for batch in range(k_batch)
                        )
                    )
                )
                k_pipeline_source_done.zero_()
                k_pipeline_started.zero_()
            elif args.k_pipeline_transport == "fly":
                k_pipeline_ready.zero_()
                k_pipeline_source_done.zero_()
            else:
                k_pipeline_ready.zero_()

        def k_chunk_source_mask(batch: int) -> int:
            ready_sources = (
                args.tp_size
                if args.k_pipeline_transport == "peer"
                else 1
            )
            return sum(
                1 << (source * args.k_pipeline_batches + batch)
                for source in range(ready_sources)
            )

        def launch_k_pipeline():
            k_batch = args.k_pipeline_batches
            k_dim = args.hidden // k_batch
            if args.k_pipeline_transport == "fly":
                prepared_chunk_allgather_kernel(
                    k_pipeline_x_dst.view(torch.uint8),
                    k_pipeline_ready,
                    k_pipeline_source_done,
                    peer_rank_data=k_pipeline_peer_ptrs,
                    local_rank=rank,
                    source_count=args.tp_size,
                    bytes_per_source=(
                        local_q_kmajor.numel()
                        * local_q_kmajor.element_size()
                    ),
                    chunks_per_source=k_batch,
                    block_count=args.k_fly_blocks,
                    cache_modifier=args.k_fly_cache_modifier,
                    stream=k_pipeline_stream,
                )
                return
            if args.k_pipeline_transport == "peer":
                prepared_peer_pull_kernel(
                    k_pipeline_x_dst.view(torch.uint8),
                    k_pipeline_ready,
                    k_pipeline_source_done,
                    k_pipeline_started,
                    peer_rank_data=k_pipeline_peer_ptrs,
                    local_rank=rank,
                    source_count=args.tp_size,
                    bytes_per_source=(
                        local_q_kmajor.numel()
                        * local_q_kmajor.element_size()
                    ),
                    blocks_per_source=args.p2p_blocks_per_source,
                    block_counts=(
                        args.p2p_blocks_by_source
                        if args.p2p_blocks_by_source
                        else None
                    ),
                    chunks_per_source=k_batch,
                    chunk_major_dst=True,
                    cache_modifier=2,
                    stream=k_pipeline_stream,
                )
                return
            dst_layout = k_pipeline_x_dst.view(
                k_batch, args.tokens, k_dim
            )
            published_mask = 0
            with torch.cuda.stream(k_pipeline_stream):
                for batch in range(k_batch):
                    if args.k_pipeline_transport == "rccl":
                        dist.all_gather_into_tensor(
                            dst_layout[batch].view(torch.uint8),
                            local_q_kmajor[batch].view(torch.uint8),
                            group=group,
                        )
                    elif args.k_pipeline_transport == "custom":
                        k_pipeline_ca_comm.all_gather_reg(
                            k_pipeline_custom_inputs[batch],
                            out=dst_layout[batch].view(torch.float16),
                            dim=0,
                        )
                    elif args.k_pipeline_transport == "sdma":
                        chunk_bytes = (
                            local_q_kmajor[batch].numel()
                            * local_q_kmajor.element_size()
                        )
                        dst_batch_ptr = dst_layout[batch].data_ptr()
                        for source in source_order:
                            copy_stream = k_pipeline_copy_streams[source]
                            status = k_pipeline_hip.hipMemcpyAsync(
                                ctypes.c_void_p(
                                    dst_batch_ptr + source * chunk_bytes
                                ),
                                ctypes.c_void_p(
                                    k_pipeline_peer_ptrs[source]
                                    + batch * chunk_bytes
                                ),
                                chunk_bytes,
                                4,
                                ctypes.c_void_p(copy_stream.cuda_stream),
                            )
                            if status != 0:
                                raise RuntimeError(
                                    "K-pipeline peer copy failed with "
                                    f"{status} for source {source}"
                                )
                            k_pipeline_copy_events[batch][source].record(
                                copy_stream
                            )
                        for source in source_order:
                            k_pipeline_stream.wait_event(
                                k_pipeline_copy_events[batch][source]
                            )
                    published_mask |= k_chunk_source_mask(batch)
                    if args.k_pipeline_transport in ("custom", "rccl"):
                        prepared_source_ready_publish_kernel(
                            k_pipeline_ready.view(torch.uint8),
                            ready_offset=0,
                            epoch=signed_i32(published_mask),
                            stream=k_pipeline_stream,
                        )
                    elif args.k_pipeline_transport == "sdma":
                        status = k_pipeline_hip.hipStreamWriteValue32(
                            ctypes.c_void_p(k_pipeline_stream.cuda_stream),
                            ctypes.c_void_p(k_pipeline_ready.data_ptr()),
                            ctypes.c_uint32(published_mask),
                            ctypes.c_uint32(0),
                        )
                        if status != 0:
                            raise RuntimeError(
                                "K-pipeline ready write failed with "
                                f"{status} for batch {batch}"
                            )
                    k_pipeline_events[batch].record(k_pipeline_stream)

        def start_k_pipeline(*, wait_first: bool = False):
            current = torch.cuda.current_stream(device)
            if k_timeline_active:
                k_timeline_events["origin"].record(current)
            reset_k_pipeline()
            k_pipeline_stream.wait_stream(current)
            if args.k_pipeline_transport in ("custom", "fly"):
                k_pipeline_gemm_stream.wait_stream(current)
            if args.k_pipeline_transport == "sdma":
                for copy_stream in k_pipeline_copy_streams:
                    copy_stream.wait_stream(current)
            if k_timeline_active:
                k_timeline_events["r_begin"].record(k_pipeline_stream)
            launch_k_pipeline()
            if k_timeline_active:
                k_timeline_events["r_end"].record(k_pipeline_stream)
            if wait_first:
                if args.k_pipeline_transport == "peer":
                    prepared_peer_pull_started_wait_kernel(
                        k_pipeline_started,
                        expected=(
                            sum(args.p2p_blocks_by_source)
                            if args.p2p_blocks_by_source
                            else args.p2p_blocks_per_source
                            * (args.tp_size - 1)
                        ),
                        stream=current,
                    )
                elif args.k_pipeline_transport == "custom":
                    k_pipeline_gemm_stream.wait_event(k_pipeline_events[0])
                elif args.k_pipeline_transport == "fly":
                    prepared_ready_mask_wait_kernel(
                        k_pipeline_ready,
                        expected_mask=1,
                        stream=k_pipeline_gemm_stream,
                    )
                else:
                    current.wait_event(k_pipeline_events[0])
            return current

        def run_k_stage1(a, *, ready, out=None):
            return run_stage1_compute(
                args,
                a,
                w1,
                w1_scale,
                global_metadata,
                source_ready=ready,
                tile_source_masks=tile_source_masks,
                tile_schedule=tile_schedule,
                out=out,
                k_batch=1,
                k_major_a=True,
                k_ready_chunks=args.k_pipeline_batches,
                k_ready_sources=(
                    args.tp_size
                    if args.k_pipeline_transport == "peer"
                    else 1
                ),
            )

        def run_k_stage1_on_gemm_stream(a, *, out=None):
            if args.k_pipeline_transport in ("custom", "fly"):
                current = torch.cuda.current_stream(device)
                with torch.cuda.stream(k_pipeline_gemm_stream):
                    if k_timeline_active:
                        k_timeline_events["g_begin"].record(
                            k_pipeline_gemm_stream
                        )
                    result = run_k_stage1(
                        a, ready=k_pipeline_ready, out=out
                    )
                    if k_timeline_active:
                        k_timeline_events["g_end"].record(
                            k_pipeline_gemm_stream
                        )
                current.wait_stream(k_pipeline_gemm_stream)
                return result
            if masked_gemm_stream is None:
                if k_timeline_active:
                    k_timeline_events["g_begin"].record()
                result = run_k_stage1(a, ready=k_pipeline_ready, out=out)
                if k_timeline_active:
                    k_timeline_events["g_end"].record()
                return result
            current = torch.cuda.current_stream(device)
            masked_gemm_stream.wait_stream(current)
            with torch.cuda.stream(masked_gemm_stream):
                if k_timeline_active:
                    k_timeline_events["g_begin"].record(
                        masked_gemm_stream
                    )
                result = run_k_stage1(
                    a, ready=k_pipeline_ready, out=out
                )
                if k_timeline_active:
                    k_timeline_events["g_end"].record(masked_gemm_stream)
            current.wait_stream(masked_gemm_stream)
            return result

        def run_k_values_r():
            current = start_k_pipeline()
            current.wait_stream(k_pipeline_stream)
            holders["k_values_r"] = k_pipeline_x_dst

        def run_k_gemm_all_ready():
            k_pipeline_ready.fill_(
                signed_i32(
                    (
                        1
                        << (
                            (
                                args.tp_size
                                if args.k_pipeline_transport == "peer"
                                else 1
                            )
                            * args.k_pipeline_batches
                        )
                    )
                    - 1
                )
            )
            if args.k_pipeline_transport in ("custom", "fly"):
                k_pipeline_gemm_stream.wait_stream(
                    torch.cuda.current_stream(device)
                )
            holders["k_gemm_all_ready"] = run_k_stage1_on_gemm_stream(
                k_pipeline_prepared
            )

        def run_k_values_serial():
            current = start_k_pipeline()
            current.wait_stream(k_pipeline_stream)
            if args.k_pipeline_transport == "custom":
                k_pipeline_gemm_stream.wait_event(k_pipeline_events[-1])
            elif args.k_pipeline_transport == "fly":
                k_pipeline_gemm_stream.wait_stream(k_pipeline_stream)
            holders["k_values_serial"] = run_k_stage1_on_gemm_stream(
                k_pipeline_x_dst
            )

        def run_k_independent():
            if args.k_pipeline_transport not in ("custom", "fly"):
                raise RuntimeError(
                    "independent K overlap requires custom or FlyDSL transport"
                )
            current = start_k_pipeline()
            with torch.cuda.stream(k_pipeline_gemm_stream):
                holders["k_independent"] = run_stage1_compute(
                    args, global_q_ref, w1, w1_scale, global_metadata
                )
            current.wait_stream(k_pipeline_gemm_stream)
            current.wait_stream(k_pipeline_stream)

        def run_gemm1_k_values():
            current = start_k_pipeline(wait_first=True)
            holders["gemm1_k_values"] = run_k_stage1_on_gemm_stream(
                k_pipeline_x_dst
            )
            current.wait_stream(k_pipeline_stream)

        def launch_rccl_chunk_relay():
            tokens_per_chunk = (
                args.tokens
                // args.tp_size
                // args.p2p_chunks_per_source
            )
            dst_layout = rccl_chunk_x_dst.view(
                args.p2p_chunks_per_source,
                args.tp_size * tokens_per_chunk,
                args.hidden,
            )
            src_layout = local_q.view(
                args.p2p_chunks_per_source,
                tokens_per_chunk,
                args.hidden,
            )
            published_mask = int(local_ready_value) & 0xFFFFFFFF
            with torch.cuda.stream(rccl_chunk_stream):
                for chunk in range(args.p2p_chunks_per_source):
                    dist.all_gather_into_tensor(
                        dst_layout[chunk].view(torch.uint8),
                        src_layout[chunk].view(torch.uint8),
                        group=group,
                    )
                    for source in range(args.tp_size):
                        published_mask |= 1 << (
                            source * args.p2p_chunks_per_source + chunk
                        )
                    prepared_source_ready_publish_kernel(
                        source_ready_all.view(torch.uint8),
                        ready_offset=0,
                        epoch=signed_i32(published_mask),
                        stream=rccl_chunk_stream,
                    )
                    rccl_chunk_events[chunk].record(rccl_chunk_stream)

        def start_rccl_chunk_relay(*, wait_prefetch: bool = False):
            current = torch.cuda.current_stream(device)
            reset_rccl_chunk_relay()
            rccl_chunk_stream.wait_stream(current)
            launch_rccl_chunk_relay()
            if wait_prefetch:
                current.wait_event(rccl_chunk_events[0])
            return current

        def run_ready_stage1_on_gemm_stream(
            a,
            metadata,
            *,
            chunk_major_a: bool = False,
            schedule=None,
            work_count: int = 0,
            out=None,
            join: bool = True,
        ):
            selected_schedule = tile_schedule if schedule is None else schedule
            if masked_gemm_stream is None:
                return run_stage1_compute(
                    args,
                    a,
                    w1,
                    w1_scale,
                    metadata,
                    source_ready=source_ready_all,
                    tile_source_masks=tile_source_masks,
                    tile_schedule=selected_schedule,
                    chunk_major_a=chunk_major_a,
                    source_work_count=work_count,
                    out=out,
                )
            current = torch.cuda.current_stream(device)
            masked_gemm_stream.wait_stream(current)
            with torch.cuda.stream(masked_gemm_stream):
                result = run_stage1_compute(
                    args,
                    a,
                    w1,
                    w1_scale,
                    metadata,
                    source_ready=source_ready_all,
                    tile_source_masks=tile_source_masks,
                    tile_schedule=selected_schedule,
                    chunk_major_a=chunk_major_a,
                    source_work_count=work_count,
                    out=out,
                )
            if join:
                current.wait_stream(masked_gemm_stream)
            return result

        def run_rccl_chunk_values_r():
            current = start_rccl_chunk_relay()
            current.wait_stream(rccl_chunk_stream)
            holders["rccl_chunk_values_r"] = rccl_chunk_x_dst

        def run_rccl_chunk_values_serial():
            current = start_rccl_chunk_relay()
            current.wait_stream(rccl_chunk_stream)
            holders["rccl_chunk_values_serial"] = (
                run_ready_stage1_on_gemm_stream(
                    rccl_chunk_x_dst,
                    rccl_chunk_metadata,
                    chunk_major_a=True,
                )
            )

        def run_gemm1_rccl_chunk_values():
            current = start_rccl_chunk_relay(wait_prefetch=True)
            holders["gemm1_rccl_chunk_values"] = (
                run_ready_stage1_on_gemm_stream(
                    rccl_chunk_x_dst,
                    rccl_chunk_metadata,
                    chunk_major_a=True,
                )
            )
            current.wait_stream(rccl_chunk_stream)

        def run_gemm1_rccl_chunk_split():
            if masked_gemm_stream is None:
                raise RuntimeError(
                    "split RCCL/GEMM proof requires --gemm-reserved-cus"
                )
            current = start_rccl_chunk_relay()
            masked_gemm_stream.wait_stream(current)
            with torch.cuda.stream(masked_gemm_stream):
                for stage, (schedule, work_count) in enumerate(
                    zip(rccl_stage_schedules, rccl_stage_work_counts)
                ):
                    masked_gemm_stream.wait_event(rccl_chunk_events[stage])
                    if work_count:
                        run_stage1_compute(
                            args,
                            rccl_chunk_x_dst,
                            w1,
                            w1_scale,
                            rccl_chunk_metadata,
                            source_ready=source_ready_all,
                            tile_source_masks=tile_source_masks,
                            tile_schedule=schedule,
                            chunk_major_a=True,
                            source_work_count=work_count,
                            out=rccl_split_out,
                        )
            current.wait_stream(masked_gemm_stream)
            current.wait_stream(rccl_chunk_stream)
            holders["gemm1_rccl_chunk_split"] = rccl_split_out

        def reset_ring_relay():
            source_ready_all.fill_(signed_i32(1 << rank))
            rows_per_source = args.tokens // args.tp_size
            begin = rank * rows_per_source
            ring_x_dst[begin : begin + rows_per_source].copy_(local_q)

        def launch_ring_relay():
            rows_per_source = args.tokens // args.tp_size
            next_rank = (rank + 1) % args.tp_size
            previous_rank = (rank - 1) % args.tp_size
            send_buffer = local_q.view(torch.uint8)
            published_mask = 1 << rank
            works = []
            with torch.cuda.stream(ring_stream):
                for step in range(1, args.tp_size):
                    source = (rank - step) % args.tp_size
                    begin = source * rows_per_source
                    recv_buffer = ring_x_dst[
                        begin : begin + rows_per_source
                    ].view(torch.uint8)
                    works.extend(
                        dist.batch_isend_irecv(
                            [
                                dist.P2POp(
                                    dist.isend,
                                    send_buffer,
                                    next_rank,
                                    group=group,
                                ),
                                dist.P2POp(
                                    dist.irecv,
                                    recv_buffer,
                                    previous_rank,
                                    group=group,
                                ),
                            ]
                        )
                    )
                    published_mask |= 1 << source
                    prepared_source_ready_publish_kernel(
                        source_ready_all.view(torch.uint8),
                        ready_offset=0,
                        epoch=signed_i32(published_mask),
                        stream=ring_stream,
                    )
                    send_buffer = recv_buffer
            holders["ring_works"] = works

        def start_ring_relay():
            current = torch.cuda.current_stream(device)
            reset_ring_relay()
            ring_stream.wait_stream(current)
            launch_ring_relay()
            return current

        def join_ring_relay(current):
            current.wait_stream(ring_stream)

        def run_ring_values_r():
            current = start_ring_relay()
            join_ring_relay(current)
            holders["ring_values_r"] = ring_x_dst

        def run_ring_values_serial():
            current = start_ring_relay()
            join_ring_relay(current)
            holders["ring_values_serial"] = run_ready_stage1_on_gemm_stream(
                ring_x_dst,
                global_metadata,
                schedule=ring_tile_schedule,
            )

        def run_gemm1_ring_values():
            current = start_ring_relay()
            holders["gemm1_ring_values"] = run_ready_stage1_on_gemm_stream(
                ring_x_dst,
                global_metadata,
                schedule=ring_tile_schedule,
            )
            join_ring_relay(current)

        def start_custom_ag():
            current = torch.cuda.current_stream(device)
            custom_ag_stream.wait_stream(current)
            with torch.cuda.stream(custom_ag_stream):
                holders["custom_ag_values_r"] = (
                    custom_ag_ca_comm.all_gather_reg_limited(
                        local_q.view(torch.float16),
                        out=custom_ag_dst.view(torch.float16),
                        dim=0,
                        block_limit=args.custom_ag_blocks,
                    )
                )
            return current

        def run_custom_ag_values_r():
            current = start_custom_ag()
            current.wait_stream(custom_ag_stream)

        def run_custom_ag_values_serial():
            current = start_custom_ag()
            current.wait_stream(custom_ag_stream)
            holders["custom_ag_values_serial"] = run_stage1_compute(
                args, custom_ag_dst, w1, w1_scale, global_metadata
            )

        def run_gemm1_custom_ag_independent():
            current = start_custom_ag()
            holders["gemm1_custom_ag_independent"] = run_stage1_compute(
                args, global_q_ref, w1, w1_scale, global_metadata
            )
            current.wait_stream(custom_ag_stream)

        def run_gemm1_custom_ag_gfirst():
            current = torch.cuda.current_stream(device)
            holders["gemm1_custom_ag_gfirst"] = run_stage1_compute(
                args, global_q_ref, w1, w1_scale, global_metadata
            )
            with torch.cuda.stream(custom_ag_stream):
                holders["custom_ag_values_r"] = (
                    custom_ag_ca_comm.all_gather_reg_limited(
                        local_q.view(torch.float16),
                        out=custom_ag_dst.view(torch.float16),
                        dim=0,
                        block_limit=args.custom_ag_blocks,
                    )
                )
            current.wait_stream(custom_ag_stream)

        def start_custom_ag_chunk(*, wait_prefetch: bool = False):
            current = torch.cuda.current_stream(device)
            custom_ag_ready.fill_(local_ready_value)
            tokens_per_chunk = (
                local_q.shape[0] // args.p2p_chunks_per_source
            )
            dst_layout = custom_ag_chunk_dst.view(
                args.p2p_chunks_per_source,
                args.tp_size,
                tokens_per_chunk,
                args.hidden,
            )
            src_layout = local_q.view(
                args.p2p_chunks_per_source,
                tokens_per_chunk,
                args.hidden,
            )
            dst_layout[:, rank].copy_(src_layout)
            custom_ag_stream.wait_stream(current)
            published_mask = int(local_ready_value) & 0xFFFFFFFF
            with torch.cuda.stream(custom_ag_stream):
                for chunk, chunk_input in enumerate(custom_ag_chunk_inputs):
                    custom_ag_ca_comm.all_gather_reg_limited(
                        chunk_input.view(torch.float16),
                        out=dst_layout[chunk].view(torch.float16),
                        dim=0,
                        block_limit=args.custom_ag_blocks,
                    )
                    for source in range(args.tp_size):
                        published_mask |= 1 << (
                            source * args.p2p_chunks_per_source + chunk
                        )
                    prepared_source_ready_publish_kernel(
                        custom_ag_ready.view(torch.uint8),
                        ready_offset=0,
                        epoch=signed_i32(published_mask),
                        stream=custom_ag_stream,
                    )
                    custom_ag_chunk_events[chunk].record(custom_ag_stream)
            if wait_prefetch:
                current.wait_event(custom_ag_chunk_events[0])
            return current

        def start_custom_ag_chunk_qs(*, direct: bool = False):
            current = torch.cuda.current_stream(device)
            custom_ag_ready.fill_(local_ready_value)
            tokens_per_chunk = (
                local_q.shape[0] // args.p2p_chunks_per_source
            )
            value_dst_layout = custom_ag_chunk_dst.view(
                args.p2p_chunks_per_source,
                args.tp_size,
                tokens_per_chunk,
                args.hidden,
            )
            scale_dst_layout = custom_ag_scale_chunk_dst.view(
                args.p2p_chunks_per_source,
                args.tp_size,
                tokens_per_chunk,
                args.hidden // 32,
            )
            if direct:
                value_inputs = custom_ag_direct_chunk_inputs
                scale_inputs = custom_ag_direct_scale_chunk_inputs
            else:
                value_src_layout = local_q.view(
                    args.p2p_chunks_per_source,
                    tokens_per_chunk,
                    args.hidden,
                )
                scale_src_layout = local_scale.view(
                    args.p2p_chunks_per_source,
                    tokens_per_chunk,
                    args.hidden // 32,
                )
                value_dst_layout[:, rank].copy_(value_src_layout)
                scale_dst_layout[:, rank].copy_(scale_src_layout)
                value_inputs = custom_ag_chunk_inputs
                scale_inputs = custom_ag_scale_chunk_inputs
            custom_ag_stream.wait_stream(current)
            published_mask = int(local_ready_value) & 0xFFFFFFFF
            with torch.cuda.stream(custom_ag_stream):
                for chunk, (value_input, scale_input) in enumerate(
                    zip(
                        value_inputs,
                        scale_inputs,
                        strict=True,
                    )
                ):
                    custom_ag_ca_comm.all_gather_reg_limited_pair(
                        value_input.view(torch.float16).view(-1),
                        value_dst_layout[chunk].view(torch.float16).view(-1),
                        scale_input.view(torch.float16).view(-1),
                        scale_dst_layout[chunk].view(torch.float16).view(-1),
                        dim=0,
                        block_limit=args.custom_ag_blocks,
                    )
                    for source in range(args.tp_size):
                        published_mask |= 1 << (
                            source * args.p2p_chunks_per_source + chunk
                        )
                    prepared_source_ready_publish_kernel(
                        custom_ag_ready.view(torch.uint8),
                        ready_offset=0,
                        epoch=signed_i32(published_mask),
                        stream=custom_ag_stream,
                    )
                    custom_ag_chunk_events[chunk].record(custom_ag_stream)
            return current

        def run_custom_ag_chunk_r():
            current = start_custom_ag_chunk()
            current.wait_stream(custom_ag_stream)
            holders["custom_ag_chunk_r"] = custom_ag_chunk_dst

        def run_custom_ag_chunk_qs_r():
            current = start_custom_ag_chunk_qs()
            current.wait_stream(custom_ag_stream)
            holders["custom_ag_chunk_qs_r"] = (
                custom_ag_chunk_dst,
                custom_ag_scale_chunk_dst,
            )

        def run_custom_ag_chunk_qs_direct_r():
            per_1x32_mx_quant_fp8_chunk_major_out(
                hidden,
                custom_ag_chunk_dst,
                custom_ag_scale_chunk_dst,
                rank=rank,
                source_count=args.tp_size,
                chunks_per_source=args.p2p_chunks_per_source,
            )
            current = start_custom_ag_chunk_qs(direct=True)
            current.wait_stream(custom_ag_stream)
            holders["custom_ag_chunk_qs_direct_r"] = (
                custom_ag_chunk_dst,
                custom_ag_scale_chunk_dst,
            )

        def run_custom_ag_chunk_serial():
            current = start_custom_ag_chunk()
            current.wait_stream(custom_ag_stream)
            holders["custom_ag_chunk_serial"] = run_stage1_compute(
                args,
                custom_ag_chunk_dst,
                w1,
                w1_scale,
                global_metadata,
                source_ready=custom_ag_ready,
                tile_source_masks=tile_source_masks,
                tile_schedule=tile_schedule,
                chunk_major_a=True,
            )

        def run_gemm1_custom_ag_chunk():
            current = start_custom_ag_chunk(wait_prefetch=True)
            holders["gemm1_custom_ag_chunk"] = run_stage1_compute(
                args,
                custom_ag_chunk_dst,
                w1,
                w1_scale,
                global_metadata,
                source_ready=custom_ag_ready,
                tile_source_masks=tile_source_masks,
                tile_schedule=tile_schedule,
                chunk_major_a=True,
            )
            current.wait_stream(custom_ag_stream)

        def run_custom_ag_chunk_queue_serial():
            current = start_custom_ag_chunk()
            current.wait_stream(custom_ag_stream)
            holders["custom_ag_chunk_queue_serial"] = run_stage1_compute(
                args,
                custom_ag_chunk_dst,
                w1,
                w1_scale,
                global_metadata,
                source_ready=custom_ag_ready,
                tile_source_masks=tile_source_masks,
                tile_schedule=custom_ag_eligible_schedule,
                source_work_queue=source_work_queue,
                chunk_major_a=True,
                eligible_queue=True,
                queue_stage_counts=custom_ag_eligible_stage_work_counts,
                queue_stage_masks=custom_ag_eligible_stage_ready_masks,
                source_work_count=custom_ag_eligible_work_count,
            )

        def run_custom_ag_chunk_queue_g():
            custom_ag_g_ready.fill_(
                signed_i32((1 << dependency_count) - 1)
            )
            holders["custom_ag_chunk_queue_g"] = run_stage1_compute(
                args,
                custom_ag_chunk_dst,
                w1,
                w1_scale,
                global_metadata,
                source_ready=custom_ag_g_ready,
                tile_source_masks=tile_source_masks,
                tile_schedule=custom_ag_eligible_schedule,
                source_work_queue=custom_ag_g_work_queue,
                chunk_major_a=True,
                eligible_queue=True,
                queue_stage_counts=custom_ag_eligible_stage_work_counts,
                queue_stage_masks=custom_ag_eligible_stage_ready_masks,
                source_work_count=custom_ag_eligible_work_count,
            )

        def run_gemm1_custom_ag_chunk_queue():
            current = start_custom_ag_chunk()
            holders["gemm1_custom_ag_chunk_queue"] = run_stage1_compute(
                args,
                custom_ag_chunk_dst,
                w1,
                w1_scale,
                global_metadata,
                source_ready=custom_ag_ready,
                tile_source_masks=tile_source_masks,
                tile_schedule=custom_ag_eligible_schedule,
                source_work_queue=source_work_queue,
                chunk_major_a=True,
                eligible_queue=True,
                queue_stage_counts=custom_ag_eligible_stage_work_counts,
                queue_stage_masks=custom_ag_eligible_stage_ready_masks,
                source_work_count=custom_ag_eligible_work_count,
            )
            current.wait_stream(custom_ag_stream)

        def run_gemm1_custom_ag_chunk_queue_quant():
            # Quantize directly into the stable, IPC-registered custom-AG
            # source.  This first production-shaped gate deliberately keeps
            # the already-prepared scale/route metadata in GEMM so it measures
            # only the live-quant critical-path increment.
            per_1x32_mx_quant_out(
                hidden,
                local_q,
                local_scale,
                quant_mode="fp8",
            )
            current = start_custom_ag_chunk()
            holders["gemm1_custom_ag_chunk_queue_quant"] = (
                run_stage1_compute(
                    args,
                    custom_ag_chunk_dst,
                    w1,
                    w1_scale,
                    global_metadata,
                    source_ready=custom_ag_ready,
                    tile_source_masks=tile_source_masks,
                    tile_schedule=custom_ag_eligible_schedule,
                    source_work_queue=source_work_queue,
                    chunk_major_a=True,
                    eligible_queue=True,
                    queue_stage_counts=(
                        custom_ag_eligible_stage_work_counts
                    ),
                    queue_stage_masks=(
                        custom_ag_eligible_stage_ready_masks
                    ),
                    source_work_count=custom_ag_eligible_work_count,
                )
            )
            current.wait_stream(custom_ag_stream)

        def run_gemm1_custom_ag_chunk_queue_quant_qs_transport():
            # The paired collective transports the live values and scales in
            # one CTA grid and publishes ready only after both destinations
            # are visible.  GEMM still uses the prepared sorted scale in this
            # narrow transport-cost gate; the next step replaces it.
            per_1x32_mx_quant_out(
                hidden,
                local_q,
                local_scale,
                quant_mode="fp8",
            )
            current = start_custom_ag_chunk_qs()
            holders[
                "gemm1_custom_ag_chunk_queue_quant_qs_transport"
            ] = run_stage1_compute(
                args,
                custom_ag_chunk_dst,
                w1,
                w1_scale,
                global_metadata,
                source_ready=custom_ag_ready,
                tile_source_masks=tile_source_masks,
                tile_schedule=custom_ag_eligible_schedule,
                source_work_queue=source_work_queue,
                chunk_major_a=True,
                eligible_queue=True,
                queue_stage_counts=custom_ag_eligible_stage_work_counts,
                queue_stage_masks=custom_ag_eligible_stage_ready_masks,
                source_work_count=custom_ag_eligible_work_count,
            )
            current.wait_stream(custom_ag_stream)

        def run_gemm1_custom_ag_chunk_queue_quant_qs_lds_consume():
            per_1x32_mx_quant_out(
                hidden,
                local_q,
                local_scale,
                quant_mode="fp8",
            )
            current = start_custom_ag_chunk_qs()
            holders[
                "gemm1_custom_ag_chunk_queue_quant_qs_lds_consume"
            ] = run_stage1_compute(
                args,
                custom_ag_chunk_dst,
                w1,
                w1_scale,
                custom_ag_raw_scale_metadata,
                source_ready=custom_ag_ready,
                tile_source_masks=tile_source_masks,
                tile_schedule=custom_ag_eligible_schedule,
                source_work_queue=source_work_queue,
                chunk_major_a=True,
                raw_chunk_major_scale=True,
                eligible_queue=True,
                queue_stage_counts=custom_ag_eligible_stage_work_counts,
                queue_stage_masks=custom_ag_eligible_stage_ready_masks,
                source_work_count=custom_ag_eligible_work_count,
            )
            current.wait_stream(custom_ag_stream)

        def run_gemm1_custom_ag_chunk_queue_quant_qs_direct_consume():
            # Write this rank directly into the chunk-major AG destination.
            # Those slots are also the registered source for peer ranks, so
            # the paired collective only needs to fill the remote slots.
            per_1x32_mx_quant_fp8_chunk_major_out(
                hidden,
                custom_ag_chunk_dst,
                custom_ag_scale_chunk_dst,
                rank=rank,
                source_count=args.tp_size,
                chunks_per_source=args.p2p_chunks_per_source,
            )
            current = start_custom_ag_chunk_qs(direct=True)
            holders[
                "gemm1_custom_ag_chunk_queue_quant_qs_direct_consume"
            ] = run_stage1_compute(
                args,
                custom_ag_chunk_dst,
                w1,
                w1_scale,
                custom_ag_raw_scale_metadata,
                source_ready=custom_ag_ready,
                tile_source_masks=tile_source_masks,
                tile_schedule=custom_ag_eligible_schedule,
                source_work_queue=source_work_queue,
                chunk_major_a=True,
                raw_chunk_major_scale=True,
                eligible_queue=True,
                queue_stage_counts=custom_ag_eligible_stage_work_counts,
                queue_stage_masks=custom_ag_eligible_stage_ready_masks,
                source_work_count=custom_ag_eligible_work_count,
            )
            current.wait_stream(custom_ag_stream)

        def run_gemm1_custom_ag_chunk_queue_quant_qs_direct_route_consume():
            live_route = prepare_stage1_route_metadata(
                args,
                global_ids_ref,
                global_weights_ref,
                stage_order_rank=rank,
            )
            per_1x32_mx_quant_fp8_chunk_major_out(
                hidden,
                custom_ag_chunk_dst,
                custom_ag_scale_chunk_dst,
                rank=rank,
                source_count=args.tp_size,
                chunks_per_source=args.p2p_chunks_per_source,
            )
            current = start_custom_ag_chunk_qs(direct=True)
            holders[
                "gemm1_custom_ag_chunk_queue_quant_qs_direct_route_consume"
            ] = run_stage1_compute(
                args,
                custom_ag_chunk_dst,
                w1,
                w1_scale,
                (*live_route, custom_ag_scale_chunk_dst),
                source_ready=custom_ag_ready,
                tile_source_masks=tile_source_masks,
                tile_schedule=custom_ag_eligible_schedule,
                source_work_queue=source_work_queue,
                chunk_major_a=True,
                raw_chunk_major_scale=True,
                eligible_queue=True,
                queue_stage_counts=custom_ag_eligible_stage_work_counts,
                queue_stage_masks=custom_ag_eligible_stage_ready_masks,
                source_work_count=custom_ag_eligible_work_count,
            )
            current.wait_stream(custom_ag_stream)

        def run_custom_ag_chunk_queue_qs_lds_g():
            custom_ag_g_ready.fill_(
                signed_i32((1 << dependency_count) - 1)
            )
            holders["custom_ag_chunk_queue_qs_lds_g"] = run_stage1_compute(
                args,
                custom_ag_chunk_dst,
                w1,
                w1_scale,
                custom_ag_raw_scale_metadata,
                source_ready=custom_ag_g_ready,
                tile_source_masks=tile_source_masks,
                tile_schedule=custom_ag_eligible_schedule,
                source_work_queue=custom_ag_g_work_queue,
                chunk_major_a=True,
                raw_chunk_major_scale=True,
                eligible_queue=True,
                queue_stage_counts=custom_ag_eligible_stage_work_counts,
                queue_stage_masks=custom_ag_eligible_stage_ready_masks,
                source_work_count=custom_ag_eligible_work_count,
            )

        def reset_control_relay():
            source_ready_all.copy_(relay_initial_ready, non_blocking=True)

        def launch_source_relay(
            src: torch.Tensor,
            dst: torch.Tensor,
            bytes_per_source: int,
        ):
            stream_ptr = ctypes.c_void_p(relay_stream.cuda_stream)
            published_mask = (
                (1 << args.p2p_chunks_per_source) - 1
            ) << (rank * args.p2p_chunks_per_source)
            for arrival_index, source in enumerate(source_order[1:], start=1):
                value_begin = source * bytes_per_source
                status = relay_hip.hipMemcpyAsync(
                    ctypes.c_void_p(dst.data_ptr() + value_begin),
                    ctypes.c_void_p(src.data_ptr() + value_begin),
                    bytes_per_source,
                    4,
                    stream_ptr,
                )
                if status != 0:
                    raise RuntimeError(f"payload hipMemcpyAsync failed with {status}")
                published_mask |= (
                    (1 << args.p2p_chunks_per_source) - 1
                ) << (source * args.p2p_chunks_per_source)
                status = relay_hip.hipStreamWriteValue32(
                    stream_ptr,
                    ctypes.c_void_p(source_ready_all.data_ptr()),
                    ctypes.c_uint32(published_mask & 0xFFFFFFFF),
                    ctypes.c_uint32(0),
                )
                if status != 0:
                    raise RuntimeError(
                        f"ready hipStreamWriteValue32 failed with {status}"
                    )
                if arrival_index == args.relay_prefetch_sources:
                    relay_prefetch_event.record(relay_stream)

        def launch_control_relay():
            launch_source_relay(
                relay_src,
                relay_dst,
                args.relay_control_bytes_per_source,
            )

        def launch_values_relay():
            launch_source_relay(
                global_q_ref.view(torch.uint8).reshape(-1),
                relay_x_dst.view(torch.uint8).reshape(-1),
                global_q_ref.numel() // args.tp_size,
            )

        def launch_p2p_values_relay():
            bytes_per_source = local_q.numel()
            prepared_peer_pull_kernel(
                relay_p2p_x_dst.view(torch.uint8),
                source_ready_all,
                p2p_done,
                p2p_started,
                peer_rank_data=peer_rank_data,
                local_rank=rank,
                source_count=args.tp_size,
                bytes_per_source=bytes_per_source,
                blocks_per_source=args.p2p_blocks_per_source,
                block_counts=(
                    args.p2p_blocks_by_source
                    if args.p2p_blocks_by_source
                    else None
                ),
                chunks_per_source=args.p2p_chunks_per_source,
                stream=p2p_stream,
            )

        def start_control_relay(*, wait_prefetch: bool = False):
            current = torch.cuda.current_stream(device)
            reset_control_relay()
            relay_stream.wait_stream(current)
            launch_control_relay()
            if wait_prefetch and args.relay_prefetch_sources:
                current.wait_event(relay_prefetch_event)
            return current

        def run_relay_control_r():
            current = start_control_relay()
            current.wait_stream(relay_stream)
            holders["relay_control_r"] = relay_dst

        def run_relay_control_serial():
            current = start_control_relay()
            current.wait_stream(relay_stream)
            holders["relay_control_serial"] = run_stage1_compute(
                args,
                global_q_ref,
                w1,
                w1_scale,
                global_metadata,
                source_ready=source_ready_all,
                tile_source_masks=tile_source_masks,
                tile_schedule=tile_schedule,
            )

        def run_gemm1_relay_wait():
            current = start_control_relay(wait_prefetch=True)
            holders["gemm1_relay_wait"] = run_stage1_compute(
                args,
                global_q_ref,
                w1,
                w1_scale,
                global_metadata,
                source_ready=source_ready_all,
                tile_source_masks=tile_source_masks,
                tile_schedule=tile_schedule,
            )
            current.wait_stream(relay_stream)

        def run_gemm1_relay_no_wait():
            current = start_control_relay()
            holders["gemm1_relay_no_wait"] = run_stage1_compute(
                args, global_q_ref, w1, w1_scale, global_metadata
            )
            current.wait_stream(relay_stream)

        def start_values_relay(*, wait_prefetch: bool = False):
            current = torch.cuda.current_stream(device)
            reset_control_relay()
            relay_stream.wait_stream(current)
            launch_values_relay()
            if wait_prefetch and args.relay_prefetch_sources:
                current.wait_event(relay_prefetch_event)
            return current

        def run_relay_values_r():
            current = start_values_relay()
            current.wait_stream(relay_stream)
            holders["relay_values_r"] = relay_x_dst

        def run_relay_values_serial():
            current = start_values_relay()
            current.wait_stream(relay_stream)
            holders["relay_values_serial"] = run_stage1_compute(
                args,
                relay_x_dst,
                w1,
                w1_scale,
                global_metadata,
                source_ready=source_ready_all,
                tile_source_masks=tile_source_masks,
                tile_schedule=tile_schedule,
            )

        def run_gemm1_relay_values():
            current = start_values_relay(wait_prefetch=True)
            holders["gemm1_relay_values"] = run_stage1_compute(
                args,
                relay_x_dst,
                w1,
                w1_scale,
                global_metadata,
                source_ready=source_ready_all,
                tile_source_masks=tile_source_masks,
                tile_schedule=tile_schedule,
            )
            current.wait_stream(relay_stream)

        def run_gemm1_relay_queue():
            current = start_values_relay(wait_prefetch=True)
            holders["gemm1_relay_queue"] = run_stage1_compute(
                args,
                relay_x_dst,
                w1,
                w1_scale,
                global_metadata,
                source_ready=source_ready_all,
                tile_source_masks=tile_source_masks,
                tile_schedule=tile_schedule,
                source_work_queue=source_work_queue,
            )
            current.wait_stream(relay_stream)

        def start_p2p_values_relay(*, wait_prefetch: bool = False):
            current = torch.cuda.current_stream(device)
            reset_control_relay()
            p2p_done.zero_()
            p2p_started.zero_()
            p2p_stream.wait_stream(current)
            launch_p2p_values_relay()
            return current

        def join_p2p_values_relay(current):
            current.wait_stream(p2p_stream)

        def run_p2p_values_r():
            current = start_p2p_values_relay()
            join_p2p_values_relay(current)
            holders["p2p_values_r"] = relay_p2p_x_dst

        def run_p2p_values_serial():
            current = start_p2p_values_relay()
            join_p2p_values_relay(current)
            holders["p2p_values_serial"] = (
                run_ready_stage1_on_gemm_stream(
                    relay_p2p_x_dst, global_metadata
                )
            )

        def run_gemm1_p2p_values():
            current = start_p2p_values_relay(wait_prefetch=True)
            holders["gemm1_p2p_values"] = (
                run_ready_stage1_on_gemm_stream(
                    relay_p2p_x_dst, global_metadata
                )
            )
            join_p2p_values_relay(current)

        def run_gemm1_p2p_no_wait():
            current = start_p2p_values_relay()
            if masked_gemm_stream is None:
                holders["gemm1_p2p_no_wait"] = run_stage1_compute(
                    args, global_q_ref, w1, w1_scale, global_metadata
                )
            else:
                masked_gemm_stream.wait_stream(current)
                with torch.cuda.stream(masked_gemm_stream):
                    holders["gemm1_p2p_no_wait"] = run_stage1_compute(
                        args, global_q_ref, w1, w1_scale, global_metadata
                    )
                current.wait_stream(masked_gemm_stream)
            join_p2p_values_relay(current)

        def run_gemm1_p2p_staged():
            if masked_gemm_stream is None:
                raise RuntimeError(
                    "staged P2P/GEMM proof requires --gemm-reserved-cus"
                )
            current = start_p2p_values_relay()
            masked_gemm_stream.wait_stream(current)
            with torch.cuda.stream(masked_gemm_stream):
                for stage, (schedule, work_count, ready_mask) in enumerate(
                    zip(
                        p2p_stage_schedules,
                        p2p_stage_work_counts,
                        p2p_stage_ready_masks,
                    )
                ):
                    if stage:
                        prepared_ready_mask_wait_kernel(
                            source_ready_all,
                            expected_mask=ready_mask,
                            stream=masked_gemm_stream,
                        )
                    if work_count:
                        run_stage1_compute(
                            args,
                            relay_p2p_x_dst,
                            w1,
                            w1_scale,
                            global_metadata,
                            source_ready=source_ready_all,
                            tile_source_masks=tile_source_masks,
                            tile_schedule=schedule,
                            source_work_count=work_count,
                            out=p2p_stage_out,
                        )
            current.wait_stream(masked_gemm_stream)
            join_p2p_values_relay(current)
            holders["gemm1_p2p_staged"] = p2p_stage_out

        def run_gemm1_ready():
            holders["gemm1_ready"] = run_stage1_compute(
                args,
                global_q_ref,
                w1,
                w1_scale,
                global_metadata,
                source_ready=source_ready_all,
                tile_source_masks=tile_source_masks,
                tile_schedule=tile_schedule,
            )

        def run_gemm1_ready_queue():
            holders["gemm1_ready_queue"] = run_stage1_compute(
                args,
                global_q_ref,
                w1,
                w1_scale,
                global_metadata,
                source_ready=source_ready_all,
                tile_source_masks=tile_source_masks,
                tile_schedule=tile_schedule,
                source_work_queue=source_work_queue,
            )

        def run_gemm1_ready_masked():
            holders["gemm1_ready_masked"] = run_ready_stage1_on_gemm_stream(
                global_q_ref, global_metadata
            )

        if global_metadata is not None and k_pipeline_requested:
            run_k_gemm_all_ready()
            run_k_values_serial()
            if args.k_pipeline_transport in ("custom", "fly"):
                run_k_independent()
            run_gemm1_k_values()
            torch.cuda.synchronize()
            k_timeline_active = True
            run_gemm1_k_values()
            torch.cuda.synchronize()
            k_timeline_active = False
            if rank == 0:
                origin = k_timeline_events["origin"]
                timeline_us = {
                    name: origin.elapsed_time(k_timeline_events[name])
                    * 1000.0
                    for name in ("r_begin", "r_end", "g_begin", "g_end")
                }
                if args.k_pipeline_transport == "custom":
                    timeline_us.update(
                        {
                            f"ready_{batch}": origin.elapsed_time(event)
                            * 1000.0
                            for batch, event in enumerate(k_pipeline_events)
                        }
                    )
                print(
                    "[K_TIMELINE] "
                    + " ".join(
                        f"{name}={value:.3f}us"
                        for name, value in timeline_us.items()
                    ),
                    flush=True,
                )
            k_batch = args.k_pipeline_batches
            k_dim = args.hidden // k_batch
            k_logical = (
                k_pipeline_x_dst.view(k_batch, args.tokens, k_dim)
                .permute(1, 0, 2)
                .reshape(args.tokens, args.hidden)
            )
            correctness["k_values_byte_mismatches"] = int(
                (
                    k_logical.view(torch.uint8)
                    != global_q_ref.view(torch.uint8)
                )
                .sum()
                .item()
            )
            correctness["k_ready_mismatches"] = int(
                (
                    k_pipeline_ready
                    != signed_i32(
                        (
                            1
                            << (
                                (
                                    args.tp_size
                                    if args.k_pipeline_transport == "peer"
                                    else 1
                                )
                                * k_batch
                            )
                        )
                        - 1
                    )
                )
                .sum()
                .item()
            )
            for name in (
                "k_gemm_all_ready",
                "k_values_serial",
                "gemm1_k_values",
            ):
                correctness[f"{name}_output_byte_mismatches"] = int(
                    (
                        holders[name].view(torch.uint8)
                        != k_stage1_ref.view(torch.uint8)
                    )
                    .sum()
                    .item()
                )
            if args.k_pipeline_transport in ("custom", "fly"):
                correctness[
                    "k_independent_output_byte_mismatches"
                ] = int(
                    (
                        holders["k_independent"].view(torch.uint8)
                        != stage1_ref.view(torch.uint8)
                    )
                    .sum()
                    .item()
                )
            k_correctness_keys = (
                "k_values_byte_mismatches",
                "k_ready_mismatches",
                "k_gemm_all_ready_output_byte_mismatches",
                "k_values_serial_output_byte_mismatches",
                "gemm1_k_values_output_byte_mismatches",
            )
            if any(correctness[key] for key in k_correctness_keys):
                raise AssertionError(
                    f"Stage1 K-pipeline dependency mismatch: {correctness}"
                )
            if correctness.get("k_independent_output_byte_mismatches", 0):
                raise AssertionError(
                    f"Stage1 independent K overlap mismatch: {correctness}"
                )

        if global_metadata is not None and ring_requested:
            run_ring_values_serial()
            torch.cuda.synchronize()
            correctness["ring_values_byte_mismatches"] = int(
                (
                    ring_x_dst.view(torch.uint8)
                    != global_q_ref.view(torch.uint8)
                )
                .sum()
                .item()
            )
            correctness["gemm1_ring_values_output_byte_mismatches"] = int(
                (
                    holders["ring_values_serial"].view(torch.uint8)
                    != stage1_ref.view(torch.uint8)
                )
                .sum()
                .item()
            )
            if (
                correctness["ring_values_byte_mismatches"]
                or correctness["gemm1_ring_values_output_byte_mismatches"]
            ):
                raise AssertionError(
                    f"Stage1 ring dependency mismatch: {correctness}"
                )

        if global_metadata is not None and custom_ag_requested:
            custom_ag_dst.view(torch.uint8).fill_(0xFF)
            custom_ag_chunk_dst.view(torch.uint8).fill_(0xFF)
            custom_ag_scale_chunk_dst.view(torch.uint8).fill_(0xFF)
            if "custom_ag_chunk_queue_qs_lds_g" in selected_custom_ag_metrics:
                tokens_per_chunk = (
                    args.tokens // args.tp_size // args.p2p_chunks_per_source
                )
                custom_ag_chunk_dst.copy_(
                    global_q_ref.view(
                        args.tp_size,
                        args.p2p_chunks_per_source,
                        tokens_per_chunk,
                        args.hidden,
                    )
                    .permute(1, 0, 2, 3)
                    .reshape_as(custom_ag_chunk_dst)
                )
                custom_ag_scale_chunk_dst.copy_(
                    global_scale_ref.view(
                        args.tp_size,
                        args.p2p_chunks_per_source,
                        tokens_per_chunk,
                        args.hidden // 32,
                    )
                    .permute(1, 0, 2, 3)
                    .reshape_as(custom_ag_scale_chunk_dst)
                )
            custom_correctness_bodies = {
                "custom_ag_values_r": run_custom_ag_values_r,
                "custom_ag_values_serial": run_custom_ag_values_serial,
                "gemm1_custom_ag_independent": run_gemm1_custom_ag_independent,
                "gemm1_custom_ag_gfirst": run_gemm1_custom_ag_gfirst,
                "custom_ag_chunk_r": run_custom_ag_chunk_r,
                "custom_ag_chunk_serial": run_custom_ag_chunk_serial,
                "gemm1_custom_ag_chunk": run_gemm1_custom_ag_chunk,
                "custom_ag_chunk_queue_serial": (
                    run_custom_ag_chunk_queue_serial
                ),
                "custom_ag_chunk_queue_g": run_custom_ag_chunk_queue_g,
                "gemm1_custom_ag_chunk_queue": (
                    run_gemm1_custom_ag_chunk_queue
                ),
                "gemm1_custom_ag_chunk_queue_quant": (
                    run_gemm1_custom_ag_chunk_queue_quant
                ),
                "custom_ag_chunk_qs_r": run_custom_ag_chunk_qs_r,
                "custom_ag_chunk_qs_direct_r": (
                    run_custom_ag_chunk_qs_direct_r
                ),
                "gemm1_custom_ag_chunk_queue_quant_qs_transport": (
                    run_gemm1_custom_ag_chunk_queue_quant_qs_transport
                ),
                "gemm1_custom_ag_chunk_queue_quant_qs_lds_consume": (
                    run_gemm1_custom_ag_chunk_queue_quant_qs_lds_consume
                ),
                "gemm1_custom_ag_chunk_queue_quant_qs_direct_consume": (
                    run_gemm1_custom_ag_chunk_queue_quant_qs_direct_consume
                ),
                "gemm1_custom_ag_chunk_queue_quant_qs_direct_route_consume": (
                    run_gemm1_custom_ag_chunk_queue_quant_qs_direct_route_consume
                ),
                "custom_ag_chunk_queue_qs_lds_g": (
                    run_custom_ag_chunk_queue_qs_lds_g
                ),
            }
            for name, body in custom_correctness_bodies.items():
                if name in selected_custom_ag_metrics:
                    body()
            torch.cuda.synchronize()
            whole_ag_metrics = {
                "custom_ag_values_r",
                "custom_ag_values_serial",
                "gemm1_custom_ag_independent",
                "gemm1_custom_ag_gfirst",
            }
            if whole_ag_metrics.intersection(selected_custom_ag_metrics):
                correctness["custom_ag_values_byte_mismatches"] = int(
                    (
                        custom_ag_dst.view(torch.uint8)
                        != global_q_ref.view(torch.uint8)
                    )
                    .sum()
                    .item()
                )
                if correctness["custom_ag_values_byte_mismatches"]:
                    raise AssertionError(
                        f"Stage1 custom-AG values mismatch: {correctness}"
                    )
            chunk_ag_metrics = {
                "custom_ag_chunk_r",
                "custom_ag_chunk_serial",
                "gemm1_custom_ag_chunk",
                "custom_ag_chunk_queue_serial",
                "custom_ag_chunk_queue_g",
                "gemm1_custom_ag_chunk_queue",
                "gemm1_custom_ag_chunk_queue_quant",
                "custom_ag_chunk_qs_r",
                "custom_ag_chunk_qs_direct_r",
                "gemm1_custom_ag_chunk_queue_quant_qs_transport",
                "gemm1_custom_ag_chunk_queue_quant_qs_lds_consume",
                "gemm1_custom_ag_chunk_queue_quant_qs_direct_consume",
                "gemm1_custom_ag_chunk_queue_quant_qs_direct_route_consume",
                "custom_ag_chunk_queue_qs_lds_g",
            }
            if chunk_ag_metrics.intersection(selected_custom_ag_metrics):
                custom_tokens_per_chunk = (
                    local_q.shape[0] // args.p2p_chunks_per_source
                )
                custom_ag_chunk_logical = (
                    custom_ag_chunk_dst.view(
                        args.p2p_chunks_per_source,
                        args.tp_size,
                        custom_tokens_per_chunk,
                        args.hidden,
                    )
                    .permute(1, 0, 2, 3)
                    .reshape(args.tokens, args.hidden)
                )
                correctness["custom_ag_chunk_values_byte_mismatches"] = int(
                    (
                        custom_ag_chunk_logical.view(torch.uint8)
                        != global_q_ref.view(torch.uint8)
                    )
                    .sum()
                    .item()
                )
                if correctness["custom_ag_chunk_values_byte_mismatches"]:
                    raise AssertionError(
                        f"Stage1 custom-AG chunk values mismatch: {correctness}"
                    )
            qs_metrics = {
                "custom_ag_chunk_qs_r",
                "custom_ag_chunk_qs_direct_r",
                "gemm1_custom_ag_chunk_queue_quant_qs_transport",
                "gemm1_custom_ag_chunk_queue_quant_qs_lds_consume",
                "gemm1_custom_ag_chunk_queue_quant_qs_direct_consume",
                "gemm1_custom_ag_chunk_queue_quant_qs_direct_route_consume",
                "custom_ag_chunk_queue_qs_lds_g",
            }
            if qs_metrics.intersection(selected_custom_ag_metrics):
                custom_tokens_per_chunk = (
                    local_scale.shape[0] // args.p2p_chunks_per_source
                )
                custom_ag_scale_chunk_logical = (
                    custom_ag_scale_chunk_dst.view(
                        args.p2p_chunks_per_source,
                        args.tp_size,
                        custom_tokens_per_chunk,
                        args.hidden // 32,
                    )
                    .permute(1, 0, 2, 3)
                    .reshape(args.tokens, args.hidden // 32)
                )
                correctness["custom_ag_chunk_scale_byte_mismatches"] = int(
                    (
                        custom_ag_scale_chunk_logical.view(torch.uint8)
                        != global_scale_ref.view(torch.uint8)
                    )
                    .sum()
                    .item()
                )
                if correctness["custom_ag_chunk_scale_byte_mismatches"]:
                    raise AssertionError(
                        f"Stage1 custom-AG chunk scale mismatch: {correctness}"
                    )
            for name in {
                "custom_ag_values_serial",
                "gemm1_custom_ag_independent",
                "gemm1_custom_ag_gfirst",
                "custom_ag_chunk_serial",
                "gemm1_custom_ag_chunk",
                "custom_ag_chunk_queue_serial",
                "custom_ag_chunk_queue_g",
                "gemm1_custom_ag_chunk_queue",
                "gemm1_custom_ag_chunk_queue_quant",
                "gemm1_custom_ag_chunk_queue_quant_qs_transport",
                "gemm1_custom_ag_chunk_queue_quant_qs_lds_consume",
                "gemm1_custom_ag_chunk_queue_quant_qs_direct_consume",
                "gemm1_custom_ag_chunk_queue_quant_qs_direct_route_consume",
                "custom_ag_chunk_queue_qs_lds_g",
            }.intersection(selected_custom_ag_metrics):
                correctness[f"{name}_output_byte_mismatches"] = int(
                    (
                        holders[name].view(torch.uint8)
                        != stage1_ref.view(torch.uint8)
                    )
                    .sum()
                    .item()
                )
                if correctness[f"{name}_output_byte_mismatches"]:
                    raise AssertionError(
                        f"Stage1 custom-AG overlap mismatch: {correctness}"
                    )
            if (
                "gemm1_custom_ag_chunk_queue_quant"
                in selected_custom_ag_metrics
                or "gemm1_custom_ag_chunk_queue_quant_qs_transport"
                in selected_custom_ag_metrics
                or "gemm1_custom_ag_chunk_queue_quant_qs_lds_consume"
                in selected_custom_ag_metrics
            ):
                local_rows = local_scale.shape[0]
                local_scale_ref = global_scale_ref[
                    rank * local_rows : (rank + 1) * local_rows
                ]
                correctness["custom_ag_live_quant_scale_byte_mismatches"] = (
                    int(
                        (
                            local_scale.view(torch.uint8)
                            != local_scale_ref.view(torch.uint8)
                        )
                        .sum()
                        .item()
                    )
                )
                if correctness[
                    "custom_ag_live_quant_scale_byte_mismatches"
                ]:
                    raise AssertionError(
                        "Stage1 custom-AG live quant scale mismatch: "
                        f"{correctness}"
                    )

        if global_metadata is not None and rccl_chunk_requested:
            run_rccl_chunk_values_serial()
            torch.cuda.synchronize()
            tokens_per_chunk = (
                args.tokens
                // args.tp_size
                // args.p2p_chunks_per_source
            )
            rccl_logical = (
                rccl_chunk_x_dst.view(
                    args.p2p_chunks_per_source,
                    args.tp_size,
                    tokens_per_chunk,
                    args.hidden,
                )
                .permute(1, 0, 2, 3)
                .reshape(args.tokens, args.hidden)
            )
            correctness["rccl_chunk_values_byte_mismatches"] = int(
                (
                    rccl_logical.view(torch.uint8)
                    != global_q_ref.view(torch.uint8)
                )
                .sum()
                .item()
            )
            correctness["rccl_chunk_ready_mismatches"] = int(
                (
                    source_ready_all
                    != signed_i32((1 << dependency_count) - 1)
                )
                .sum()
                .item()
            )
            correctness[
                "gemm1_rccl_chunk_values_output_byte_mismatches"
            ] = int(
                (
                    holders["rccl_chunk_values_serial"].view(torch.uint8)
                    != stage1_ref.view(torch.uint8)
                )
                .sum()
                .item()
            )
            if any(
                correctness[key]
                for key in (
                    "rccl_chunk_values_byte_mismatches",
                    "rccl_chunk_ready_mismatches",
                    "gemm1_rccl_chunk_values_output_byte_mismatches",
                )
            ):
                raise AssertionError(
                    f"Stage1 RCCL-chunk dependency mismatch: {correctness}"
                )
            if rccl_split_requested:
                run_gemm1_rccl_chunk_split()
                torch.cuda.synchronize()
                correctness[
                    "gemm1_rccl_chunk_split_output_byte_mismatches"
                ] = int(
                    (
                        holders["gemm1_rccl_chunk_split"].view(torch.uint8)
                        != stage1_ref.view(torch.uint8)
                    )
                    .sum()
                    .item()
                )
                if correctness[
                    "gemm1_rccl_chunk_split_output_byte_mismatches"
                ]:
                    raise AssertionError(
                        f"Stage1 RCCL split mismatch: {correctness}"
                    )

        if global_metadata is not None and relay_requested:
            relay_dst.fill_(0xFF)
            control_begin = rank * args.relay_control_bytes_per_source
            control_end = control_begin + args.relay_control_bytes_per_source
            relay_dst[control_begin:control_end].copy_(
                relay_src[control_begin:control_end]
            )
            run_gemm1_relay_wait()
            torch.cuda.synchronize()
            correctness["relay_control_byte_mismatches"] = int(
                (relay_dst != relay_src).sum().item()
            )
            correctness["relay_control_ready_mismatches"] = int(
                (
                    source_ready_all
                    != signed_i32((1 << dependency_count) - 1)
                )
                .sum()
                .item()
            )
            correctness["gemm1_relay_wait_output_byte_mismatches"] = int(
                (
                    holders["gemm1_relay_wait"].view(torch.uint8)
                    != stage1_ref.view(torch.uint8)
                )
                .sum()
                .item()
            )
            if any(
                correctness[key]
                for key in (
                    "relay_control_byte_mismatches",
                    "relay_control_ready_mismatches",
                    "gemm1_relay_wait_output_byte_mismatches",
                )
            ):
                raise AssertionError(
                    f"Stage1 relay-control dependency mismatch: {correctness}"
                )

            local_value_bytes = global_q_ref.numel() // args.tp_size
            relay_x_flat = relay_x_dst.view(torch.uint8).reshape(-1)
            relay_x_flat.fill_(0xFF)
            local_value_begin = rank * local_value_bytes
            local_value_end = local_value_begin + local_value_bytes
            relay_x_flat[local_value_begin:local_value_end].copy_(
                global_q_ref.view(torch.uint8).reshape(-1)[
                    local_value_begin:local_value_end
                ]
            )
            run_gemm1_relay_values()
            if "gemm1_relay_queue" in args.metrics or not args.metrics:
                relay_x_flat.fill_(0xFF)
                relay_x_flat[local_value_begin:local_value_end].copy_(
                    global_q_ref.view(torch.uint8).reshape(-1)[
                        local_value_begin:local_value_end
                    ]
                )
                run_gemm1_relay_queue()
            torch.cuda.synchronize()
            correctness["relay_values_byte_mismatches"] = int(
                (
                    relay_x_dst.view(torch.uint8)
                    != global_q_ref.view(torch.uint8)
                )
                .sum()
                .item()
            )
            correctness["gemm1_relay_values_output_byte_mismatches"] = int(
                (
                    holders["gemm1_relay_values"].view(torch.uint8)
                    != stage1_ref.view(torch.uint8)
                )
                .sum()
                .item()
            )
            if "gemm1_relay_queue" in args.metrics or not args.metrics:
                correctness[
                    "gemm1_relay_queue_output_byte_mismatches"
                ] = int(
                    (
                        holders["gemm1_relay_queue"].view(torch.uint8)
                        != stage1_ref.view(torch.uint8)
                    )
                    .sum()
                    .item()
                )
            if (
                correctness["relay_values_byte_mismatches"]
                or correctness["gemm1_relay_values_output_byte_mismatches"]
                or correctness.get(
                    "gemm1_relay_queue_output_byte_mismatches", 0
                )
            ):
                raise AssertionError(
                    f"Stage1 relay-values dependency mismatch: {correctness}"
                )

            if p2p_requested:
                run_p2p_values_serial()
                torch.cuda.synchronize()
                correctness["p2p_values_byte_mismatches"] = int(
                    (
                        relay_p2p_x_dst.view(torch.uint8)
                        != global_q_ref.view(torch.uint8)
                    )
                    .sum()
                    .item()
                )
                correctness["gemm1_p2p_values_output_byte_mismatches"] = int(
                    (
                        holders["p2p_values_serial"].view(torch.uint8)
                        != stage1_ref.view(torch.uint8)
                    )
                    .sum()
                    .item()
                )
                if (
                    correctness["p2p_values_byte_mismatches"]
                    or correctness[
                        "gemm1_p2p_values_output_byte_mismatches"
                    ]
                ):
                    raise AssertionError(
                        f"Stage1 P2P-values dependency mismatch: {correctness}"
                    )
                if p2p_staged_requested:
                    run_gemm1_p2p_staged()
                    torch.cuda.synchronize()
                    correctness[
                        "gemm1_p2p_staged_output_byte_mismatches"
                    ] = int(
                        (
                            holders["gemm1_p2p_staged"].view(torch.uint8)
                            != stage1_ref.view(torch.uint8)
                        )
                        .sum()
                        .item()
                    )
                    if correctness[
                        "gemm1_p2p_staged_output_byte_mismatches"
                    ]:
                        raise AssertionError(
                            f"Stage1 staged P2P mismatch: {correctness}"
                        )

        def run_route_gemm1():
            metadata = prepare_stage1_metadata(
                args, global_scale_ref, global_ids_ref, global_weights_ref
            )
            holders["route_gemm1"] = run_stage1_compute(
                args, global_q_ref, w1, w1_scale, metadata
            )

        def run_v1_full(use_custom: bool, key: str):
            gathered_hidden = all_gather(hidden, use_custom=use_custom)
            gathered_ids = all_gather(topk_ids, use_custom=use_custom)
            gathered_weights = all_gather(topk_weights, use_custom=use_custom)
            gathered_q, gathered_scale = quantize(gathered_hidden)
            metadata = prepare_stage1_metadata(
                args, gathered_scale, gathered_ids, gathered_weights
            )
            holders[key] = run_stage1_compute(
                args, gathered_q, w1, w1_scale, metadata
            )

        def run_c1_full():
            source_q, source_scale = quantize(hidden)
            gathered_q, gathered_scale, gathered_ids, gathered_weights = (
                gather_quantized_payload(
                    source_q, source_scale, topk_ids, topk_weights
                )
            )
            metadata = prepare_stage1_metadata(
                args, gathered_scale, gathered_ids, gathered_weights
            )
            holders["c1_quant_rccl"] = run_stage1_compute(
                args, gathered_q, w1, w1_scale, metadata
            )

        bodies = {
            "quant_local": run_quant_local,
            "quant_global": run_quant_global,
            "ag_bf16_rccl": lambda: run_bf16_ag(False, "ag_bf16_rccl"),
            "ag_bf16_custom": lambda: run_bf16_ag(True, "ag_bf16_custom"),
            "ag_quant_payload_rccl": run_quant_payload_ag,
            "v1_input_rccl": lambda: run_v1_input(False, "v1_input_rccl"),
            "v1_input_custom": lambda: run_v1_input(True, "v1_input_custom"),
            "c1_input_quant_rccl": run_c1_input_quant_rccl,
        }
        if args.with_gemm1:
            bodies.update(
                route_prep=run_route_prep,
                route_prep_expert=run_route_prep_expert,
                route_prep_stage=run_route_prep_stage,
                gemm1_compute=run_gemm1_compute,
                gemm1_ready=run_gemm1_ready,
                gemm1_ready_queue=run_gemm1_ready_queue,
                gemm1_ready_masked=run_gemm1_ready_masked,
                k_values_r=run_k_values_r,
                k_gemm_all_ready=run_k_gemm_all_ready,
                k_independent=run_k_independent,
                k_values_serial=run_k_values_serial,
                gemm1_k_values=run_gemm1_k_values,
                ring_values_r=run_ring_values_r,
                ring_values_serial=run_ring_values_serial,
                gemm1_ring_values=run_gemm1_ring_values,
                custom_ag_values_r=run_custom_ag_values_r,
                custom_ag_values_serial=run_custom_ag_values_serial,
                gemm1_custom_ag_independent=run_gemm1_custom_ag_independent,
                gemm1_custom_ag_gfirst=run_gemm1_custom_ag_gfirst,
                custom_ag_chunk_r=run_custom_ag_chunk_r,
                custom_ag_chunk_serial=run_custom_ag_chunk_serial,
                gemm1_custom_ag_chunk=run_gemm1_custom_ag_chunk,
                custom_ag_chunk_queue_serial=run_custom_ag_chunk_queue_serial,
                custom_ag_chunk_queue_g=run_custom_ag_chunk_queue_g,
                gemm1_custom_ag_chunk_queue=run_gemm1_custom_ag_chunk_queue,
                gemm1_custom_ag_chunk_queue_quant=(
                    run_gemm1_custom_ag_chunk_queue_quant
                ),
                custom_ag_chunk_qs_r=run_custom_ag_chunk_qs_r,
                custom_ag_chunk_qs_direct_r=run_custom_ag_chunk_qs_direct_r,
                gemm1_custom_ag_chunk_queue_quant_qs_transport=(
                    run_gemm1_custom_ag_chunk_queue_quant_qs_transport
                ),
                gemm1_custom_ag_chunk_queue_quant_qs_lds_consume=(
                    run_gemm1_custom_ag_chunk_queue_quant_qs_lds_consume
                ),
                gemm1_custom_ag_chunk_queue_quant_qs_direct_consume=(
                    run_gemm1_custom_ag_chunk_queue_quant_qs_direct_consume
                ),
                gemm1_custom_ag_chunk_queue_quant_qs_direct_route_consume=(
                    run_gemm1_custom_ag_chunk_queue_quant_qs_direct_route_consume
                ),
                custom_ag_chunk_queue_qs_lds_g=(
                    run_custom_ag_chunk_queue_qs_lds_g
                ),
                rccl_chunk_values_r=run_rccl_chunk_values_r,
                rccl_chunk_values_serial=run_rccl_chunk_values_serial,
                gemm1_rccl_chunk_values=run_gemm1_rccl_chunk_values,
                gemm1_rccl_chunk_split=run_gemm1_rccl_chunk_split,
                relay_control_r=run_relay_control_r,
                relay_control_serial=run_relay_control_serial,
                gemm1_relay_no_wait=run_gemm1_relay_no_wait,
                gemm1_relay_wait=run_gemm1_relay_wait,
                relay_values_r=run_relay_values_r,
                relay_values_serial=run_relay_values_serial,
                gemm1_relay_values=run_gemm1_relay_values,
                gemm1_relay_queue=run_gemm1_relay_queue,
                p2p_values_r=run_p2p_values_r,
                p2p_values_serial=run_p2p_values_serial,
                gemm1_p2p_no_wait=run_gemm1_p2p_no_wait,
                gemm1_p2p_values=run_gemm1_p2p_values,
                gemm1_p2p_staged=run_gemm1_p2p_staged,
                route_gemm1=run_route_gemm1,
                v1_0_custom=lambda: run_v1_full(True, "v1_0_custom"),
                v1_0_rccl=lambda: run_v1_full(False, "v1_0_rccl"),
                c1_quant_rccl=run_c1_full,
            )
        if args.metrics:
            missing_metrics = sorted(set(args.metrics) - set(bodies))
            if missing_metrics:
                raise ValueError(
                    f"unknown --metrics entries {missing_metrics}; "
                    f"available metrics are {sorted(bodies)}"
                )
            bodies = {name: bodies[name] for name in args.metrics}

        # Capture multi-stream communication graphs before the single-stream
        # G-only diagnostic.  Reversing this order makes ROCm graph capture
        # inherit a conservative dependency on the shared capture stream and
        # serializes the later custom-AG/GEMM graph, even with disjoint state.
        if "custom_ag_chunk_queue_g" in bodies:
            custom_ag_g_body = bodies.pop("custom_ag_chunk_queue_g")
            bodies["custom_ag_chunk_queue_g"] = custom_ag_g_body

        for name, body in bodies.items():
            if args.eager_timing:
                log_stage(rank, f"warm eager {name}")
                for _ in range(args.warmup_replays + 1):
                    body()
                barrier(group)
                graphs[name] = body
            else:
                log_stage(rank, f"capture {name}")
                graphs[name] = capture_graph(body, group, args.warmup_replays)

        full_metrics = (
            "v1_0_custom",
            "v1_0_rccl",
            "c1_quant_rccl",
        )
        captured_full_metrics = [name for name in full_metrics if name in graphs]
        if captured_full_metrics and not args.eager_timing:
            log_stage(rank, "validate captured end-to-end graph outputs")
            barrier(group)
            for name in captured_full_metrics:
                graphs[name].replay()
            barrier(group)
            for name in captured_full_metrics:
                mismatch_key = f"{name}_graph_output_byte_mismatches"
                correctness[mismatch_key] = int(
                    (
                        holders[name].view(torch.uint8)
                        != stage1_ref.view(torch.uint8)
                    ).sum().item()
                )
                if correctness[mismatch_key]:
                    raise AssertionError(
                        f"Stage1 {name} graph output mismatch: {correctness}"
                    )

        samples_by_metric = {name: [] for name in graphs}
        metric_order = list(graphs)
        for round_index in range(args.rounds):
            log_stage(rank, f"timing round {round_index + 1}/{args.rounds}")
            order = (
                metric_order
                if round_index % 2 == 0
                else list(reversed(metric_order))
            )
            for name in order:
                timer = time_eager if args.eager_timing else time_graph
                samples_by_metric[name].append(
                    timer(graphs[name], args.iterations, group, world)
                )

        direct_replay_metric = next(
            (
                name
                for name in (
                    "gemm1_custom_ag_chunk_queue_quant_qs_direct_route_consume",
                    "gemm1_custom_ag_chunk_queue_quant_qs_direct_consume",
                )
                if name in graphs
            ),
            "gemm1_custom_ag_chunk_queue_quant_qs_direct_consume",
        )
        direct_replay_q_ref = global_q_ref
        direct_replay_scale_ref = global_scale_ref
        direct_replay_stage1_ref = stage1_ref
        if (
            direct_replay_metric in graphs
            and args.direct_replay_skew_us > 0
        ):
            slow_rank = world - 1
            log_stage(
                rank,
                "stress direct fused generation skew: "
                f"rank {slow_rank} delayed {args.direct_replay_skew_us:g} us "
                f"for {args.direct_replay_skew_iterations} replays",
            )
            hidden_generation0 = hidden.clone()
            hidden_generation1 = hidden.neg()
            torch.cuda.synchronize(device)
            barrier(group)
            for replay_index in range(args.direct_replay_skew_iterations):
                if rank == slow_rank:
                    time.sleep(args.direct_replay_skew_us / 1_000_000.0)
                generation = (replay_index + rank) & 1
                hidden.copy_(
                    hidden_generation1
                    if generation
                    else hidden_generation0
                )
                graphs[direct_replay_metric].replay()
            torch.cuda.synchronize(device)
            barrier(group)

            final_local_q, final_local_scale = quantize(hidden)
            (
                direct_replay_q_ref,
                direct_replay_scale_ref,
                final_global_ids,
                final_global_weights,
            ) = gather_quantized_payload(
                final_local_q,
                final_local_scale,
                topk_ids,
                topk_weights,
            )
            direct_replay_metadata = prepare_stage1_metadata(
                args,
                direct_replay_scale_ref,
                final_global_ids,
                final_global_weights,
            )
            if args.custom_ag_route_stage_order:
                direct_replay_metadata = reorder_metadata_by_ready_stage(
                    args,
                    direct_replay_metadata,
                    direct_replay_scale_ref,
                    rank=rank,
                    topk_ids=final_global_ids,
                )
            direct_replay_stage1_ref = run_stage1_compute(
                args,
                direct_replay_q_ref,
                w1,
                w1_scale,
                direct_replay_metadata,
            )
            torch.cuda.synchronize(device)
            if not int(
                (
                    direct_replay_q_ref.view(torch.uint8)
                    != global_q_ref.view(torch.uint8)
                )
                .sum()
                .item()
            ):
                raise AssertionError(
                    "direct replay skew final generation did not change payload"
                )

        if direct_replay_metric in graphs:
            log_stage(rank, "validate final direct fused replay state")
            barrier(group)
            direct_tokens_per_chunk = (
                local_q.shape[0] // args.p2p_chunks_per_source
            )
            direct_values_logical = (
                custom_ag_chunk_dst.view(
                    args.p2p_chunks_per_source,
                    args.tp_size,
                    direct_tokens_per_chunk,
                    args.hidden,
                )
                .permute(1, 0, 2, 3)
                .reshape(args.tokens, args.hidden)
            )
            direct_scales_logical = (
                custom_ag_scale_chunk_dst.view(
                    args.p2p_chunks_per_source,
                    args.tp_size,
                    direct_tokens_per_chunk,
                    args.hidden // 32,
                )
                .permute(1, 0, 2, 3)
                .reshape(args.tokens, args.hidden // 32)
            )
            replay_checks = {
                "direct_replay_values_byte_mismatches": int(
                    (
                        direct_values_logical.view(torch.uint8)
                        != direct_replay_q_ref.view(torch.uint8)
                    )
                    .sum()
                    .item()
                ),
                "direct_replay_scale_byte_mismatches": int(
                    (
                        direct_scales_logical.view(torch.uint8)
                        != direct_replay_scale_ref.view(torch.uint8)
                    )
                    .sum()
                    .item()
                ),
                "direct_replay_output_byte_mismatches": int(
                    (
                        holders[direct_replay_metric].view(torch.uint8)
                        != direct_replay_stage1_ref.view(torch.uint8)
                    )
                    .sum()
                    .item()
                ),
                "direct_replay_ready_mismatches": int(
                    (
                        custom_ag_ready
                        != signed_i32((1 << dependency_count) - 1)
                    )
                    .sum()
                    .item()
                ),
            }
            queue_head_expected = torch.tensor(
                [
                    (
                        (count + args.ready_queue_workers - 1)
                        // args.ready_queue_workers
                    )
                    * args.ready_queue_workers
                    for _ in range(args.inter_dim // args.tile_n)
                    for count in custom_ag_eligible_stage_work_counts
                ],
                dtype=torch.int32,
                device=device,
            )
            replay_checks["direct_replay_queue_mismatches"] = int(
                (
                    source_work_queue[: queue_head_expected.numel()]
                    != queue_head_expected
                )
                .sum()
                .item()
            )
            correctness.update(replay_checks)
            if any(replay_checks.values()):
                raise AssertionError(
                    f"Stage1 direct replay state mismatch: {correctness}"
                )

        summary = summarize(samples_by_metric)
        local_tokens = args.tokens // world
        bf16_bytes = local_tokens * args.hidden * 2
        quant_bytes = (
            local_tokens * args.hidden
            + local_tokens * (args.hidden // 32)
            + local_tokens * args.topk * 4
            + local_tokens * args.topk * 4
        )
        record = {
            "schema": "flydsl_moe_tp_gemm1_ag_input_v1",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "rank": rank,
            "local_rank": local_rank,
            "config": {
                "device": torch.cuda.get_device_name(device),
                "gfx": torch.cuda.get_device_properties(device).gcnArchName,
                "tp": world,
                "tokens": args.tokens,
                "tokens_per_rank": local_tokens,
                "hidden": args.hidden,
                "inter_dim_rank": args.inter_dim,
                "experts": args.experts,
                "topk": args.topk,
                "with_gemm1": args.with_gemm1,
                "metrics": list(args.metrics),
                "rounds": args.rounds,
                "iterations": args.iterations,
                "warmup_replays": args.warmup_replays,
                "direct_replay_skew_us": args.direct_replay_skew_us,
                "direct_replay_skew_iterations": (
                    args.direct_replay_skew_iterations
                ),
                "eager_timing": args.eager_timing,
                "source_schedule_expert_batch": (
                    args.source_schedule_expert_batch
                ),
                "ready_queue_workers": args.ready_queue_workers,
                "relay_control_bytes_per_source": (
                    args.relay_control_bytes_per_source
                ),
                "gemm1_persist_m": args.gemm1_persist_m,
                "gemm_waves_per_eu": args.gemm_waves_per_eu,
                "custom_ag_blocks": args.custom_ag_blocks,
                "custom_ag_ready_stages": list(
                    args.custom_ag_ready_stages
                ),
                "custom_ag_natural_stage_order": (
                    args.custom_ag_natural_stage_order
                ),
                "custom_ag_route_stage_order": (
                    args.custom_ag_route_stage_order
                ),
                "custom_ag_pad_ready_stage": (
                    args.custom_ag_pad_ready_stage
                ),
                "custom_ag_eligible_stage_work_counts": (
                    custom_ag_eligible_stage_work_counts
                ),
                "custom_ag_eligible_stage_ready_masks": (
                    custom_ag_eligible_stage_ready_masks
                ),
                "relay_prefetch_sources": args.relay_prefetch_sources,
                "p2p_blocks_per_source": args.p2p_blocks_per_source,
                "p2p_blocks_by_source": list(args.p2p_blocks_by_source),
                "p2p_chunks_per_source": args.p2p_chunks_per_source,
                "k_pipeline_batches": args.k_pipeline_batches,
                "k_pipeline_transport": args.k_pipeline_transport,
                "k_gemm_full_cus": args.k_gemm_full_cus,
                "k_fly_blocks": args.k_fly_blocks,
                "k_fly_cache_modifier": args.k_fly_cache_modifier,
                "gemm_reserved_cus": args.gemm_reserved_cus,
                "rccl_stage_work_counts": rccl_stage_work_counts,
                "p2p_stage_work_counts": p2p_stage_work_counts,
                "tile_source_dependency_histogram": (
                    tile_source_dependency_histogram
                ),
                "scheduled_prefix_dependency_histogram": (
                    scheduled_prefix_dependency_histogram
                ),
                "scheduled_prefix_ready_after_chunk0": (
                    scheduled_prefix_ready_after_chunk0
                ),
                "tile": [args.tile_m, args.tile_n, args.tile_k],
                "bf16_source_bytes": bf16_bytes,
                "quantized_source_bytes_including_routes": quant_bytes,
                "payload_ratio": quant_bytes / bf16_bytes,
            },
            "correctness": correctness,
            "local_us_by_round": {
                name: [round_values[rank] for round_values in rounds]
                for name, rounds in samples_by_metric.items()
            },
        }
        for owner in range(world):
            if rank == owner:
                print("[RANK_JSON] " + json.dumps(record, sort_keys=True), flush=True)
            dist.barrier(group=group)

        if rank == 0:
            report = {
                "schema": "flydsl_moe_tp_gemm1_ag_input_summary_v1",
                "config": record["config"],
                "correctness": correctness,
                "summary": summary,
            }
            print("[SUMMARY_JSON] " + json.dumps(report, sort_keys=True), flush=True)
            values = " ".join(
                f"{name}={data['median_rank_max_us']:.3f}us"
                for name, data in summary.items()
            )
            print(f"[RESULT_PROFILE] {values}", flush=True)

        barrier(group)
        graphs.clear()
        holders.clear()
        gc.collect()
        torch.cuda.synchronize()
        dist.barrier(group=group)
    finally:
        if k_pipeline_relay_stream_ptr:
            torch.cuda.synchronize(device)
            status = k_pipeline_relay_hip.hipStreamDestroy(
                ctypes.c_void_p(k_pipeline_relay_stream_ptr)
            )
            if status != 0 and rank == 0:
                print(
                    f"[WARN] K-pipeline hipStreamDestroy failed with {status}",
                    flush=True,
                )
        if masked_relay_stream_ptr:
            torch.cuda.synchronize(device)
            status = masked_relay_hip.hipStreamDestroy(
                ctypes.c_void_p(masked_relay_stream_ptr)
            )
            if status != 0 and rank == 0:
                print(
                    f"[WARN] relay hipStreamDestroy failed with {status}",
                    flush=True,
                )
        if masked_gemm_stream_ptr:
            torch.cuda.synchronize(device)
            status = masked_gemm_hip.hipStreamDestroy(
                ctypes.c_void_p(masked_gemm_stream_ptr)
            )
            if status != 0 and rank == 0:
                print(
                    f"[WARN] hipStreamDestroy failed with {status}",
                    flush=True,
                )
        cleanup_distributed(rank)


if __name__ == "__main__":
    main()
