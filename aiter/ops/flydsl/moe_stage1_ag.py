# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Production DP/TP AllGather + ready-aware MoE Stage1 backend."""

from __future__ import annotations

import atexit
import functools
import logging
from dataclasses import dataclass, replace

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from aiter import ActivationType, QuantType, dtypes
from aiter.dist.device_communicators.moe_stage1_ag import (
    HsaStagedPeerCopy,
    NativeStagedSubmit,
    gather_rank_bdfs,
    read_rank_data_ptrs,
)
from aiter.dist.device_communicators.vmm_allocator import load_hip_runtime
from aiter.ops.flydsl.kernels.mega_moe.quant import (
    per_1x32_mx_quant_fp8_chunk_major_out,
)
from aiter.ops.flydsl.moe_stage1_ready import (
    PreparedStage1Input,
    Stage1ReadyPlanV2,
)

logger = logging.getLogger("aiter")

TP_AG_READY_V1_KID = (
    "flydsl_moe1_afp8_wfp4_bf16_t64x384x256_tpag_v1"
)
TP_AG_READY_V2_KID = (
    "flydsl_moe1_afp8_wfp4_bf16_t64x384x256_tpag_v2"
)
TP_AG_READY_V2_N_PARTITIONS = 2
TP_AG_READY_V2_MIN_GLOBAL_TOKENS = 2048


def signed_i32(value: int) -> int:
    value = int(value) & 0xFFFFFFFF
    return value if value < (1 << 31) else value - (1 << 32)


@triton.jit
def _bitwise_or(left, right):
    return left | right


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


def build_tile_source_masks(
    sorted_ids: torch.Tensor,
    tile_count: int,
    *,
    tile_m: int,
    tokens: int,
    tokens_per_source: int,
    source_count: int,
    chunks_per_source: int,
) -> torch.Tensor:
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


@dataclass(frozen=True)
class TpStage1AgConfig:
    hidden: int
    experts: int
    topk: int
    chunks_per_source: int = 4
    queue_workers: int = 256
    source_group_split: int = 4
    route_ag_blocks: int = 16
    slot_count: int = 2
    min_global_tokens: int = 32768

    def validate(self, world: int) -> None:
        if world != 8:
            raise ValueError("TP_AG_READY_V2 currently requires exactly 8 ranks")
        if self.hidden != 7168 or self.experts != 384 or self.topk != 6:
            raise ValueError(
                "TP_AG_READY_V2 supports only H=7168, E=384, topk=6"
            )
        if world * self.chunks_per_source > 32:
            raise ValueError("ready dependencies must fit one int32 mask")
        if not 1 <= self.source_group_split <= world - 1:
            raise ValueError(
                "source_group_split must be a positive sources-per-ready group size"
            )
        if self.slot_count < 2:
            raise ValueError("at least two workspace slots are required")
        if self.min_global_tokens < TP_AG_READY_V2_MIN_GLOBAL_TOKENS:
            raise ValueError(
                "TP_AG_READY_V2 requires min_global_tokens >= "
                f"{TP_AG_READY_V2_MIN_GLOBAL_TOKENS} so Stage2 uses a "
                "block_m=64-compatible kernel"
            )


class _TpStage1AgSlot:
    def __init__(
        self,
        backend: TpStage1AgBackend,
        padded_rows: int,
    ):
        self.backend = backend
        self.config = backend.config
        self.group = backend.group
        self.ca_comm = backend.ca_comm
        self.rank = backend.rank
        self.world = backend.world
        self.device = backend.device
        self.padded_rows = int(padded_rows)
        self.global_rows = self.padded_rows * self.world
        chunks = self.config.chunks_per_source
        if self.padded_rows % chunks:
            raise ValueError("padded rows must divide evenly into transport chunks")
        rows_per_chunk = self.padded_rows // chunks

        self.hidden_padded = torch.empty(
            (self.padded_rows, self.config.hidden),
            dtype=torch.bfloat16,
            device=self.device,
        )
        self.values = torch.empty(
            (self.global_rows, self.config.hidden),
            dtype=dtypes.fp8,
            device=self.device,
        )
        self.scales = torch.empty(
            (self.global_rows, self.config.hidden // 32),
            dtype=torch.uint8,
            device=self.device,
        )
        self.value_layout = self.values.view(
            chunks, self.world, rows_per_chunk, self.config.hidden
        )
        self.scale_layout = self.scales.view(
            chunks,
            self.world,
            rows_per_chunk,
            self.config.hidden // 32,
        )
        self.local_topk_ids = torch.empty(
            (self.padded_rows, self.config.topk),
            dtype=torch.int32,
            device=self.device,
        )
        self.local_topk_weights = torch.empty(
            (self.padded_rows, self.config.topk),
            dtype=torch.float32,
            device=self.device,
        )
        self.global_topk_ids = torch.empty(
            (self.global_rows, self.config.topk),
            dtype=torch.int32,
            device=self.device,
        )
        self.global_topk_weights = torch.empty(
            (self.global_rows, self.config.topk),
            dtype=torch.float32,
            device=self.device,
        )
        self.work_queue = torch.zeros(32, dtype=torch.int32, device=self.device)
        partitions = TP_AG_READY_V2_N_PARTITIONS
        max_sorted_rows = (
            self.global_rows * self.config.topk
            + self.config.experts * 64
            - self.config.topk
        )
        tile_capacity = (max_sorted_rows + 63) // 64
        self.expert_queue_state = torch.zeros(
            2 * partitions + tile_capacity * partitions,
            dtype=torch.int32,
            device=self.device,
        )
        self.expert_cursor = self.expert_queue_state[:partitions]
        self.completed_tiles = self.expert_queue_state[
            partitions : 2 * partitions
        ]
        self.tile_claimed = self.expert_queue_state[2 * partitions :].view(
            tile_capacity, partitions
        )

        local_ready_mask = sum(
            1 << (self.rank * chunks + chunk) for chunk in range(chunks)
        )
        self.local_ready_mask = signed_i32(local_ready_mask)
        cumulative_mask = local_ready_mask
        published_masks: list[int] = []
        stage_masks = [self.local_ready_mask]
        group_size = self.config.source_group_split
        for chunk in range(chunks):
            for group_begin in range(0, len(backend.source_order), group_size):
                for source in backend.source_order[
                    group_begin : group_begin + group_size
                ]:
                    cumulative_mask |= 1 << (source * chunks + chunk)
                published_masks.append(signed_i32(cumulative_mask))
            stage_masks.append(signed_i32(cumulative_mask))
        self.schedule_stage_masks = tuple(stage_masks)
        self.full_ready_mask = signed_i32((1 << (self.world * chunks)) - 1)
        self.ready = torch.full(
            (1,), self.local_ready_mask, dtype=torch.int32, device=self.device
        )
        self.ready_values = torch.tensor(
            published_masks, dtype=torch.int32, device=self.device
        )

        registered = [self.local_topk_ids, self.local_topk_weights]
        registered.extend(self.value_layout[chunk, self.rank] for chunk in range(chunks))
        registered.extend(self.scale_layout[chunk, self.rank] for chunk in range(chunks))
        for tensor in registered:
            self.ca_comm.register_input_buffer(tensor)
        dist.barrier(group=self.group.device_group)

        hip = load_hip_runtime()
        value_peer_ptrs = tuple(
            read_rank_data_ptrs(
                hip,
                self.ca_comm.get_registered_input_buffer_rank_data(
                    self.value_layout[chunk, self.rank]
                ),
                self.world,
            )
            for chunk in range(chunks)
        )
        scale_peer_ptrs = tuple(
            read_rank_data_ptrs(
                hip,
                self.ca_comm.get_registered_input_buffer_rank_data(
                    self.scale_layout[chunk, self.rank]
                ),
                self.world,
            )
            for chunk in range(chunks)
        )
        self.transport = HsaStagedPeerCopy(
            backend.rank_bdfs,
            self.rank,
            backend.source_order,
            chunks,
        )
        self.transport.configure_ipc_producer_signals(
            self.group.device_group, self.device, self.world
        )
        self.native_submit = NativeStagedSubmit(
            self.transport,
            (value_peer_ptrs, scale_peer_ptrs),
            (self.values.data_ptr(), self.scales.data_ptr()),
            (
                self.padded_rows * self.config.hidden,
                self.padded_rows * (self.config.hidden // 32),
            ),
            self.ready,
            self.ready_values,
            self.config.source_group_split,
        )
        self.lifecycle_stream = torch.cuda.Stream(device=self.device)
        self._lifecycle_started = False

    def begin(
        self,
        hidden_local: torch.Tensor,
        topk_weights_local: torch.Tensor,
        topk_ids_local: torch.Tensor,
        *,
        submit_transport: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        local_rows = hidden_local.shape[0]
        if hidden_local.dtype != torch.bfloat16 or hidden_local.shape[1] != self.config.hidden:
            raise TypeError("TP_AG_READY_V2 requires contiguous BF16 [M, 7168] input")
        if local_rows > self.padded_rows:
            raise ValueError("local rows exceed the selected workspace bucket")
        if topk_ids_local.shape != (local_rows, self.config.topk):
            raise ValueError("local topk IDs have the wrong shape")
        if topk_weights_local.shape != (local_rows, self.config.topk):
            raise ValueError("local topk weights have the wrong shape")

        self.hidden_padded[:local_rows].copy_(hidden_local)
        if local_rows < self.padded_rows:
            # A zero MXFP8 row carries the minimum e8m0 scale and can amplify
            # otherwise harmless padding differences into Inf/NaN in the GUGU
            # epilogue.  Padding routes have exactly-zero weights, so copying a
            # finite real row keeps their GEMM numerically benign without
            # changing any logical token output.  A DPA rank can legitimately
            # receive no requests; use a finite non-zero row in that case.
            if local_rows:
                self.hidden_padded[local_rows:].copy_(
                    hidden_local[:1].expand(self.padded_rows - local_rows, -1)
                )
            else:
                self.hidden_padded.fill_(1.0)
        self.local_topk_ids.zero_()
        self.local_topk_weights.zero_()
        self.local_topk_ids[:local_rows].copy_(topk_ids_local)
        self.local_topk_weights[:local_rows].copy_(topk_weights_local)
        per_1x32_mx_quant_fp8_chunk_major_out(
            self.hidden_padded,
            self.values,
            self.scales,
            rank=self.rank,
            source_count=self.world,
            chunks_per_source=self.config.chunks_per_source,
        )
        self.ready.fill_(self.local_ready_mask)
        self.work_queue.zero_()
        self.expert_queue_state.zero_()
        if submit_transport:
            self.native_submit.enqueue()
        self.ca_comm.all_gather_reg_limited_pair(
            self.local_topk_ids.view(torch.float32),
            self.global_topk_ids.view(torch.float32),
            self.local_topk_weights,
            self.global_topk_weights,
            dim=0,
            block_limit=self.config.route_ag_blocks,
        )
        return self.global_topk_weights, self.global_topk_ids

    def serialize_transport(self) -> None:
        """Wait for the full payload using the production lifecycle barrier."""

        self.ca_comm.barrier_after_ready(self.ready, self.full_ready_mask)
        self._lifecycle_started = False
        self._lifecycle_completed_inline = True

    def prepare(
        self,
        *,
        metadata,
        sorted_ids: torch.Tensor,
        sorted_weights: torch.Tensor,
        sorted_expert_ids: torch.Tensor,
        num_valid_ids: torch.Tensor,
    ) -> PreparedStage1Input:
        del sorted_weights
        if int(metadata.block_m) != 64:
            raise ValueError("TP_AG_READY_V2 requires sort block_m=64")
        tile_source_masks = build_tile_source_masks(
            sorted_ids,
            sorted_expert_ids.numel(),
            tile_m=64,
            tokens=self.global_rows,
            tokens_per_source=self.padded_rows,
            source_count=self.world,
            chunks_per_source=self.config.chunks_per_source,
        )
        if tile_source_masks.numel() != self.tile_claimed.shape[0]:
            raise ValueError("sorting tile capacity changed after workspace allocation")
        plan = Stage1ReadyPlanV2(
            ready=self.ready,
            tile_source_masks=tile_source_masks,
            expert_cursor=self.expert_cursor,
            completed_tiles=self.completed_tiles,
            tile_claimed=self.tile_claimed,
            source_count=self.world,
            chunks_per_source=self.config.chunks_per_source,
            queue_workers=self.config.queue_workers,
        )
        if not getattr(self, "_lifecycle_completed_inline", False):
            current_stream = torch.cuda.current_stream(self.device)
            self.lifecycle_stream.wait_stream(current_stream)
            with torch.cuda.stream(self.lifecycle_stream):
                self.ca_comm.barrier_after_ready(self.ready, self.full_ready_mask)
            self._lifecycle_started = True
        return PreparedStage1Input(
            values=self.values,
            scales=self.scales,
            load_sorted_ids=sorted_ids,
            ready_plan=plan,
        )

    def finish(self) -> None:
        if self._lifecycle_started:
            torch.cuda.current_stream(self.device).wait_stream(self.lifecycle_stream)
            self._lifecycle_started = False
        self._lifecycle_completed_inline = False

    def close(self) -> None:
        native_submit = getattr(self, "native_submit", None)
        if native_submit is not None:
            native_submit.close()
            self.native_submit = None
        transport = getattr(self, "transport", None)
        if transport is not None:
            transport.close()
            self.transport = None


class _TpStage1AgWorkspaceSet:
    def __init__(self, backend: TpStage1AgBackend, padded_rows: int):
        self.slots = tuple(
            _TpStage1AgSlot(backend, padded_rows)
            for _ in range(backend.config.slot_count)
        )
        self.index = 0

    def acquire(self) -> _TpStage1AgSlot:
        slot = self.slots[self.index]
        self.index = (self.index + 1) % len(self.slots)
        return slot

    def close(self) -> None:
        for slot in self.slots:
            slot.close()


class TpStage1AgBackend:
    """Shared, shape-bucketed local-to-global MoE backend for one DP group."""

    def __init__(self, group, config: TpStage1AgConfig):
        self.group = group
        self.config = config
        self.world = int(group.world_size)
        self.rank = int(group.rank_in_group)
        self.device = group.device
        config.validate(self.world)
        communicator = group.device_communicator
        self.ca_comm = communicator.ca_comm if communicator is not None else None
        if self.ca_comm is None or self.ca_comm.disabled:
            raise RuntimeError("TP_AG_READY_V2 requires the custom-AR IPC communicator")
        self.rank_bdfs = gather_rank_bdfs(group.device_group, self.world)
        self.source_order = tuple(
            (self.rank + offset) % self.world for offset in range(1, self.world)
        )
        self._workspaces: dict[int, _TpStage1AgWorkspaceSet] = {}
        self._reported_active = False

    def padded_rows(self, local_rows: int, sizes: list[int] | None) -> int:
        max_rows = max(sizes) if sizes else local_rows
        # The stage-ordered Opus sort works on 16-token packs inside every
        # transport chunk.  Padding only to ``chunks_per_source`` is sufficient
        # for the SDMA layout but rejects uneven eager-DP token counts in the
        # sort launcher.  Keep one fixed physical stride per source and round
        # it to the common transport/sort alignment.
        alignment = self.config.chunks_per_source * 16
        return max(
            alignment,
            ((int(max_rows) + alignment - 1) // alignment) * alignment,
        )

    def supports(self, local_rows: int, sizes: list[int] | None = None) -> bool:
        logical_global_rows = sum(sizes) if sizes else local_rows * self.world
        return logical_global_rows >= self.config.min_global_tokens

    def _workspace(self, padded_rows: int) -> _TpStage1AgSlot:
        workspace_set = self._workspaces.get(padded_rows)
        if workspace_set is None:
            workspace_set = _TpStage1AgWorkspaceSet(self, padded_rows)
            self._workspaces[padded_rows] = workspace_set
        return workspace_set.acquire()

    @staticmethod
    def _metadata_transform(
        metadata,
        *,
        activation: ActivationType,
        hidden_pad: int,
        intermediate_pad: int,
    ):
        from aiter.fused_moe import _flydsl_stage1_wrapper

        if metadata.run_1stage or metadata.stage2 is None:
            raise ValueError("TP_AG_READY_V2 requires a two-stage MoE configuration")
        return replace(
            metadata,
            stage1=functools.partial(
                _flydsl_stage1_wrapper,
                kernelName=TP_AG_READY_V2_KID,
                activation=activation,
                inter_dim_pad=intermediate_pad,
                model_dim_pad=hidden_pad,
            ),
            block_m=64,
            ksplit=1,
            run_1stage=False,
            has_bias=False,
            fuse_quant="fp8",
            prequant=True,
        )

    def apply(
        self,
        hidden_local: torch.Tensor,
        topk_weights_local: torch.Tensor,
        topk_ids_local: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        *,
        sizes: list[int] | None,
        activation: ActivationType,
        quant_type: QuantType,
        w1_scale: torch.Tensor,
        w2_scale: torch.Tensor,
        hidden_pad: int,
        intermediate_pad: int,
        swiglu_limit: float | None,
        gate_mode: str,
        beta: float | None = None,
        linear_beta: float | None = None,
        _transport_mode: str = "overlap",
    ) -> torch.Tensor:
        if quant_type != QuantType.per_1x32 or w1.dtype != dtypes.fp4x2:
            raise TypeError("TP_AG_READY_V2 requires MXFP8 activation/MXFP4 weight")
        if gate_mode != "interleave":
            raise ValueError("TP_AG_READY_V2 requires interleaved gate/up weights")
        if not self._reported_active:
            if self.rank == 0:
                logger.info(
                    "Using TP_AG_READY_V2 for DP MoE: world=%d, H=%d, E=%d, "
                    "topk=%d, chunks/source=%d, KID=%s",
                    self.world,
                    self.config.hidden,
                    self.config.experts,
                    self.config.topk,
                    self.config.chunks_per_source,
                    TP_AG_READY_V2_KID,
                )
            self._reported_active = True
        if _transport_mode not in ("overlap", "serial", "all_ready"):
            raise ValueError(f"invalid Stage1 AG transport mode: {_transport_mode}")
        padded_rows = self.padded_rows(hidden_local.shape[0], sizes)
        slot = self._workspace(padded_rows)
        global_weights, global_ids = slot.begin(
            hidden_local,
            topk_weights_local,
            topk_ids_local,
            submit_transport=_transport_mode != "all_ready",
        )
        if _transport_mode == "serial":
            slot.serialize_transport()
        elif _transport_mode == "all_ready":
            # Measurement-only path: both ping-pong slots must already contain
            # the same steady-state remote payload from overlap-mode priming.
            slot.ready.fill_(slot.full_ready_mask)

        from aiter.fused_moe import _fused_moe_impl

        transform = functools.partial(
            self._metadata_transform,
            activation=activation,
            hidden_pad=hidden_pad,
            intermediate_pad=intermediate_pad,
        )
        try:
            output = _fused_moe_impl(
                hidden_states=hidden_local,
                w1=w1,
                w2=w2,
                topk_weight=global_weights,
                topk_ids=global_ids,
                activation=activation,
                quant_type=quant_type,
                w1_scale=w1_scale,
                w2_scale=w2_scale,
                dtype=hidden_local.dtype,
                hidden_pad=hidden_pad,
                intermediate_pad=intermediate_pad,
                swiglu_limit=swiglu_limit,
                beta=beta,
                linear_beta=linear_beta,
                gate_mode=gate_mode,
                _q_dtype_a=dtypes.fp8,
                _metadata_transform=transform,
                _prepare_stage1=slot.prepare,
                _sorting_extra_args={
                    "stage_order_rank": self.rank,
                    "stage_order_source_count": self.world,
                    "stage_order_chunks_per_source": self.config.chunks_per_source,
                },
            )
        finally:
            slot.finish()
        return output

    def close(self) -> None:
        for workspace in self._workspaces.values():
            workspace.close()
        self._workspaces.clear()


_BACKENDS: dict[tuple[str, int, TpStage1AgConfig], TpStage1AgBackend] = {}


def get_tp_stage1_ag_backend(group, config: TpStage1AgConfig) -> TpStage1AgBackend:
    key = (group.unique_name, torch.cuda.current_device(), config)
    backend = _BACKENDS.get(key)
    if backend is None:
        backend = TpStage1AgBackend(group, config)
        _BACKENDS[key] = backend
    return backend


def close_tp_stage1_ag_backends() -> None:
    while _BACKENDS:
        _key, backend = _BACKENDS.popitem()
        try:
            backend.close()
        except Exception:
            logger.exception("failed to close TP Stage1 AG backend")


atexit.register(close_tp_stage1_ag_backends)


__all__ = [
    "TP_AG_READY_V1_KID",
    "TP_AG_READY_V2_KID",
    "TP_AG_READY_V2_MIN_GLOBAL_TOKENS",
    "TpStage1AgBackend",
    "TpStage1AgConfig",
    "build_tile_ready_stage_schedule",
    "build_tile_source_masks",
    "close_tp_stage1_ag_backends",
    "get_tp_stage1_ag_backend",
]
