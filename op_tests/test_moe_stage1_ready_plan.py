# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import importlib

import pytest
import torch

from aiter import ActivationType
from aiter.ops.flydsl.moe_stage1_ready import (
    PreparedStage1Input,
    Stage1ReadyPlan,
)


def _make_plan(**overrides):
    values = {
        "ready": torch.zeros(1, dtype=torch.int32),
        "tile_source_masks": torch.ones(8, dtype=torch.int32),
        "tile_schedule": torch.arange(8, dtype=torch.int32),
        "work_queue": torch.zeros(4, dtype=torch.int32),
        "source_count": 2,
        "chunks_per_source": 2,
        "queue_workers": 4,
        "stage_counts": (3, 5),
        "stage_masks": (0b0001, 0b1111),
    }
    values.update(overrides)
    return Stage1ReadyPlan(**values)


def _dummy_stage1_args():
    return {
        "a": torch.empty((4, 32), dtype=torch.uint8),
        "w1": torch.empty((2, 64, 16), dtype=torch.uint8),
        "sorted_token_ids": torch.arange(8, dtype=torch.int32),
        "sorted_expert_ids": torch.arange(8, dtype=torch.int32),
        "num_valid_ids": torch.tensor([8], dtype=torch.int32),
    }


def test_stage1_ready_plan_maps_to_existing_kernel_abi():
    plan = _make_plan()

    assert plan.mode == "tp_ag_ready_v1"
    assert plan.dependency_count == 4
    assert plan.source_work_count == 8
    mapped = plan.as_flydsl_kwargs()
    assert mapped["source_ready"] is plan.ready
    assert mapped["tile_source_masks"] is plan.tile_source_masks
    assert mapped["tile_schedule"] is plan.tile_schedule
    assert mapped["source_work_queue"] is plan.work_queue
    assert {
        key: value
        for key, value in mapped.items()
        if not isinstance(value, torch.Tensor)
    } == {
        "source_count": 4,
        "source_ready_chunk_major_a": True,
        "source_ready_chunk_major_scale": True,
        "source_ready_source_count": 2,
        "source_ready_chunks_per_source": 2,
        "source_ready_k_batch_wait": False,
        "source_ready_k_major_a": False,
        "source_ready_k_chunks": 0,
        "source_ready_k_sources": 1,
        "source_work_count": 8,
        "source_ready_queue_workers": 4,
        "source_ready_queue_eligible": True,
        "source_ready_queue_stage_counts": (3, 5),
        "source_ready_queue_stage_masks": (0b0001, 0b1111),
    }


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"chunks_per_source": 17}, "fit in one int32 mask"),
        ({"stage_counts": (8,)}, "at least two ready stages"),
        ({"stage_masks": (0b0010, 0b0001)}, "cumulative ready sequence"),
        (
            {"tile_schedule": torch.arange(7, dtype=torch.int32)},
            "must have the same size",
        ),
    ],
)
def test_stage1_ready_plan_rejects_invalid_geometry(overrides, message):
    with pytest.raises(ValueError, match=message):
        _make_plan(**overrides)


def test_prepared_stage1_input_keeps_physical_load_ids_separate():
    plan = _make_plan()
    physical_load_ids = torch.arange(7, -1, -1, dtype=torch.int32)
    prepared = PreparedStage1Input(
        values=torch.empty((8, 32), dtype=torch.uint8),
        scales=torch.empty((8, 1), dtype=torch.uint8),
        load_sorted_ids=physical_load_ids,
        ready_plan=plan,
    )

    assert prepared.load_sorted_ids is physical_load_ids
    assert not torch.equal(prepared.load_sorted_ids, plan.tile_schedule)
    assert prepared.ready_plan is plan


def test_flydsl_stage1_resolves_plan_once_and_preserves_plain_defaults(monkeypatch):
    moe_kernels = importlib.import_module("aiter.ops.flydsl.moe_kernels")

    def capture_impl(**kwargs):
        return kwargs

    monkeypatch.setattr(moe_kernels, "_flydsl_moe_stage1_impl", capture_impl)
    args = _dummy_stage1_args()
    plan = _make_plan()

    fused_kwargs = moe_kernels.flydsl_moe_stage1(**args, ready_plan=plan)
    for name, value in plan.as_flydsl_kwargs().items():
        actual = fused_kwargs[name]
        if isinstance(value, torch.Tensor):
            assert actual is value
        else:
            assert actual == value

    plain_kwargs = moe_kernels.flydsl_moe_stage1(**args)
    assert plain_kwargs["source_ready"] is None
    assert plain_kwargs["tile_source_masks"] is None
    assert plain_kwargs["tile_schedule"] is None
    assert plain_kwargs["source_work_queue"] is None
    assert plain_kwargs["source_count"] == 0
    assert plain_kwargs["source_ready_queue_workers"] == 0
    assert plain_kwargs["source_ready_queue_eligible"] is False

    with pytest.raises(ValueError, match="cannot be combined"):
        moe_kernels.flydsl_moe_stage1(
            **args,
            ready_plan=plan,
            source_ready=plan.ready,
        )


def test_flydsl_fused_moe_wrapper_forwards_ready_plan(monkeypatch):
    fused_moe = importlib.import_module("aiter.fused_moe")
    moe_kernels = importlib.import_module("aiter.ops.flydsl.moe_kernels")
    flydsl_ops = importlib.import_module("aiter.ops.flydsl")
    plan = _make_plan()
    captured = {}

    monkeypatch.setattr(
        moe_kernels,
        "get_flydsl_kernel_params",
        lambda _name: {
            "tile_m": 32,
            "tile_n": 256,
            "tile_k": 256,
            "a_dtype": "fp8",
            "b_dtype": "fp4",
            "out_dtype": "bf16",
            "gate_mode": "interleave",
        },
    )

    def capture_stage1(**kwargs):
        captured.update(kwargs)
        return kwargs["a"]

    monkeypatch.setattr(flydsl_ops, "flydsl_moe_stage1", capture_stage1)
    args = _dummy_stage1_args()
    fused_moe._flydsl_stage1_wrapper(
        args["a"],
        args["w1"],
        args["w1"],
        args["sorted_token_ids"],
        args["sorted_expert_ids"],
        args["num_valid_ids"],
        None,
        2,
        kernelName="test_stage1",
        activation=ActivationType.Silu,
        ready_plan=plan,
    )

    assert captured["ready_plan"] is plan
