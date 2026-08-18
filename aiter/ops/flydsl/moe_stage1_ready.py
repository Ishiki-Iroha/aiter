# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Structured inputs for the ready-aware FlyDSL MoE Stage1 path.

The production TP AllGather + Stage1 path has one supported scheduling mode.
Keep that mode behind a small structured interface instead of exposing every
experimental ready/layout switch at model call sites.  The low-level keyword
mapping remains available temporarily so existing benchmarks keep working.
"""

from dataclasses import dataclass
from typing import Any

import torch


def _require_int32_contiguous(name: str, tensor: torch.Tensor) -> None:
    if tensor.dtype != torch.int32:
        raise TypeError(f"{name} must be int32, got {tensor.dtype}")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


@dataclass(frozen=True, eq=False)
class Stage1ReadyPlan:
    """Runtime tensors and static geometry for ``TP_AG_READY_V1``.

    ``source_count`` counts communicating ranks.  The kernel dependency count
    is ``source_count * chunks_per_source`` and must fit in the single int32
    ready mask used by the v1 protocol.
    """

    ready: torch.Tensor
    tile_source_masks: torch.Tensor
    tile_schedule: torch.Tensor
    work_queue: torch.Tensor
    source_count: int
    chunks_per_source: int
    queue_workers: int
    stage_counts: tuple[int, ...]
    stage_masks: tuple[int, ...]

    def __post_init__(self) -> None:
        tensors = {
            "ready": self.ready,
            "tile_source_masks": self.tile_source_masks,
            "tile_schedule": self.tile_schedule,
            "work_queue": self.work_queue,
        }
        for name, tensor in tensors.items():
            _require_int32_contiguous(name, tensor)

        device = self.ready.device
        for name, tensor in tensors.items():
            if tensor.device != device:
                raise ValueError(
                    f"{name} must be on ready device {device}, got {tensor.device}"
                )

        if self.ready.numel() != 1:
            raise ValueError("ready must contain exactly one int32 bitmask")
        if self.tile_source_masks.numel() == 0:
            raise ValueError("tile_source_masks must not be empty")
        if self.tile_schedule.numel() != self.tile_source_masks.numel():
            raise ValueError(
                "tile_schedule and tile_source_masks must have the same size"
            )
        if self.work_queue.numel() == 0:
            raise ValueError("work_queue must not be empty")

        if self.source_count <= 1:
            raise ValueError("source_count must be greater than one")
        if self.chunks_per_source <= 0:
            raise ValueError("chunks_per_source must be positive")
        if self.dependency_count > 32:
            raise ValueError(
                "source_count * chunks_per_source must fit in one int32 mask"
            )
        if self.queue_workers <= 0:
            raise ValueError("queue_workers must be positive")

        if len(self.stage_masks) != len(self.stage_counts):
            raise ValueError("stage_masks and stage_counts must have the same length")
        if len(self.stage_counts) == 1:
            raise ValueError(
                "TP_AG_READY_V1 requires either dynamic scheduling or at least "
                "two static ready stages"
            )
        if any(count <= 0 for count in self.stage_counts):
            raise ValueError("stage_counts must be positive")
        if any(mask <= 0 for mask in self.stage_masks):
            raise ValueError("stage_masks must be positive")

        full_mask = (1 << self.dependency_count) - 1
        if any(mask & ~full_mask for mask in self.stage_masks):
            raise ValueError("stage_masks contain bits outside the dependency mask")
        for previous, current in zip(self.stage_masks, self.stage_masks[1:]):
            if previous & current != previous:
                raise ValueError("stage_masks must form a cumulative ready sequence")

    @property
    def dependency_count(self) -> int:
        return self.source_count * self.chunks_per_source

    @property
    def mode(self) -> str:
        return (
            "tp_ag_ready_v1_static"
            if self.stage_counts
            else "tp_ag_ready_v1_dynamic"
        )

    @property
    def queue_eligible(self) -> bool:
        return bool(self.stage_counts)

    @property
    def source_work_count(self) -> int:
        return sum(self.stage_counts)

    def as_flydsl_kwargs(self) -> dict[str, Any]:
        """Map the v1 plan to the existing low-level Stage1 keyword ABI."""

        return {
            "source_ready": self.ready,
            "tile_source_masks": self.tile_source_masks,
            "tile_schedule": self.tile_schedule,
            "source_work_queue": self.work_queue,
            "source_count": self.dependency_count,
            "source_ready_chunk_major_a": True,
            "source_ready_chunk_major_scale": True,
            "source_ready_source_count": self.source_count,
            "source_ready_chunks_per_source": self.chunks_per_source,
            "source_ready_k_batch_wait": False,
            "source_ready_k_major_a": False,
            "source_ready_k_chunks": 0,
            "source_ready_k_sources": 1,
            "source_work_count": self.source_work_count,
            "source_ready_queue_workers": self.queue_workers,
            "source_ready_queue_eligible": self.queue_eligible,
            "source_ready_queue_stage_counts": self.stage_counts,
            "source_ready_queue_stage_masks": self.stage_masks,
        }


@dataclass(frozen=True, eq=False)
class Stage1ReadyPlanV2:
    """Expert-major cyclic eligible queue for ``TP_AG_READY_V2``.

    Queue tensors are contiguous views into one packed int32 allocation in the
    order ``cursor[P] / completed[P] / claimed[T,P]``. ``P`` is the Stage1
    N-grid size and ``T`` is the expert-major tile capacity.  Cursors preserve
    the ordinary fast tile order; claim flags let workers skip unavailable
    tiles and safely revisit them after more communication becomes ready.
    """

    ready: torch.Tensor
    tile_source_masks: torch.Tensor
    expert_cursor: torch.Tensor
    completed_tiles: torch.Tensor
    tile_claimed: torch.Tensor
    source_count: int
    chunks_per_source: int
    queue_workers: int

    def __post_init__(self) -> None:
        tensors = {
            "ready": self.ready,
            "tile_source_masks": self.tile_source_masks,
            "expert_cursor": self.expert_cursor,
            "completed_tiles": self.completed_tiles,
            "tile_claimed": self.tile_claimed,
        }
        for name, tensor in tensors.items():
            _require_int32_contiguous(name, tensor)
        device = self.ready.device
        if any(tensor.device != device for tensor in tensors.values()):
            raise ValueError("all TP_AG_READY_V2 tensors must share one device")
        if self.ready.numel() != 1:
            raise ValueError("ready must contain exactly one int32 bitmask")
        if self.tile_source_masks.numel() == 0:
            raise ValueError("tile_source_masks must not be empty")
        partitions = self.expert_cursor.numel()
        if partitions <= 0:
            raise ValueError("expert queue must contain at least one N partition")
        if self.completed_tiles.numel() != partitions:
            raise ValueError("cursor/completed must contain one value per N partition")
        if self.tile_claimed.shape != (
            self.tile_source_masks.numel(),
            partitions,
        ):
            raise ValueError("tile_claimed must have shape [tile capacity, N partitions]")
        if self.source_count <= 1 or self.chunks_per_source <= 0:
            raise ValueError("invalid TP_AG_READY_V2 source geometry")
        if self.dependency_count > 32:
            raise ValueError("TP_AG_READY_V2 dependencies must fit one int32 mask")
        if self.queue_workers <= 0:
            raise ValueError("queue_workers must be positive")

        base = self.expert_cursor.data_ptr()
        expected_ptrs = (
            base + partitions * 4,
            base + 2 * partitions * 4,
        )
        actual_ptrs = (
            self.completed_tiles.data_ptr(),
            self.tile_claimed.data_ptr(),
        )
        if actual_ptrs != expected_ptrs:
            raise ValueError("TP_AG_READY_V2 queue views must use the packed ABI")

    @property
    def dependency_count(self) -> int:
        return self.source_count * self.chunks_per_source

    @property
    def n_partitions(self) -> int:
        return self.expert_cursor.numel()

    @property
    def mode(self) -> str:
        return "tp_ag_ready_v2_expert_eligible"

    def as_flydsl_kwargs(self) -> dict[str, Any]:
        return {
            "source_ready": self.ready,
            "tile_source_masks": self.tile_source_masks,
            # The V2 specialization consumes claimed tile IDs directly.  This
            # required legacy pointer is never loaded by the kernel.
            "tile_schedule": self.tile_source_masks,
            "source_work_queue": self.expert_cursor,
            "source_count": self.dependency_count,
            "source_ready_chunk_major_a": True,
            "source_ready_chunk_major_scale": True,
            "source_ready_source_count": self.source_count,
            "source_ready_chunks_per_source": self.chunks_per_source,
            "source_ready_k_batch_wait": False,
            "source_ready_k_major_a": False,
            "source_ready_k_chunks": 0,
            "source_ready_k_sources": 1,
            "source_work_count": self.tile_source_masks.numel(),
            "source_ready_queue_workers": self.queue_workers,
            "source_ready_queue_eligible": False,
            "source_ready_queue_stage_counts": (),
            "source_ready_queue_stage_masks": (),
            "source_ready_queue_mode": "expert_eligible_v2",
        }


@dataclass(frozen=True, eq=False)
class PreparedStage1Input:
    """Prequantized Stage1 payload with physical load-row metadata.

    Stage2 must continue to use its original logical ``sorted_ids``.  Only
    Stage1 consumes ``load_sorted_ids`` from this object.
    """

    values: torch.Tensor
    scales: torch.Tensor
    load_sorted_ids: torch.Tensor
    ready_plan: Stage1ReadyPlan | Stage1ReadyPlanV2 | None = None

    def __post_init__(self) -> None:
        if self.values.ndim != 2:
            raise ValueError("values must be a 2D Stage1 activation tensor")
        if self.scales.ndim != 2:
            raise ValueError("scales must be a 2D Stage1 scale tensor")
        if self.load_sorted_ids.ndim != 1:
            raise ValueError("load_sorted_ids must be one-dimensional")
        _require_int32_contiguous("load_sorted_ids", self.load_sorted_ids)
        if not self.values.is_contiguous():
            raise ValueError("values must be contiguous")
        if not self.scales.is_contiguous():
            raise ValueError("scales must be contiguous")

        device = self.values.device
        if self.scales.device != device or self.load_sorted_ids.device != device:
            raise ValueError("prepared Stage1 tensors must be on the same device")
        if self.ready_plan is not None and self.ready_plan.ready.device != device:
            raise ValueError(
                "ready plan and prepared Stage1 tensors must share a device"
            )


__all__ = ["PreparedStage1Input", "Stage1ReadyPlan", "Stage1ReadyPlanV2"]
