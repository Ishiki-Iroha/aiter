# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
import importlib

import pytest
import torch

from aiter import ActivationType, QuantType, dtypes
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

    assert plan.mode == "tp_ag_ready_v1_static"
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
        (
            {"stage_counts": (8,), "stage_masks": (0b1111,)},
            "at least two static ready stages",
        ),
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


def test_stage1_ready_plan_supports_dynamic_device_schedule():
    plan = _make_plan(stage_counts=(), stage_masks=())

    assert plan.mode == "tp_ag_ready_v1_dynamic"
    assert plan.source_work_count == 0
    assert plan.queue_eligible is False
    mapped = plan.as_flydsl_kwargs()
    assert mapped["source_ready_queue_eligible"] is False
    assert mapped["source_work_count"] == 0
    assert mapped["source_ready_queue_stage_counts"] == ()
    assert mapped["source_ready_queue_stage_masks"] == ()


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


def test_fused_moe_2stages_uses_physical_ids_only_for_stage1(monkeypatch):
    fused_moe = importlib.import_module("aiter.fused_moe")
    moe_kernels = importlib.import_module("aiter.ops.flydsl.moe_kernels")
    flydsl_ops = importlib.import_module("aiter.ops.flydsl")

    token_num, model_dim, inter_dim, experts, topk = 4, 32, 32, 2, 2
    logical_sorted_ids = torch.arange(token_num * topk, dtype=torch.int32)
    physical_load_ids = torch.tensor([3, 2, 1, 0, 3, 2, 1, 0], dtype=torch.int32)
    sorted_expert_ids = torch.zeros(token_num * topk, dtype=torch.int32)
    num_valid_ids = torch.tensor([token_num * topk], dtype=torch.int32)
    sorted_weights = torch.ones(token_num * topk, dtype=torch.float32)
    plan = _make_plan()
    prepared = PreparedStage1Input(
        values=torch.empty((token_num, model_dim), dtype=dtypes.fp8),
        scales=torch.empty(
            (token_num, model_dim // 32), dtype=dtypes.fp8_e8m0
        ),
        load_sorted_ids=physical_load_ids,
        ready_plan=plan,
    )
    hidden_states = torch.empty((token_num, model_dim), dtype=torch.bfloat16)
    w1 = torch.empty(
        (experts, 2 * inter_dim, model_dim // 2), dtype=dtypes.fp4x2
    )
    w2 = torch.empty((experts, model_dim, inter_dim // 2), dtype=dtypes.fp4x2)
    w1_scale = torch.empty(
        (experts, 2 * inter_dim, model_dim // 32), dtype=dtypes.fp8_e8m0
    )
    w2_scale = torch.empty(
        (experts, model_dim, inter_dim // 32), dtype=dtypes.fp8_e8m0
    )
    moe_out = torch.empty((token_num, model_dim), dtype=torch.bfloat16)
    stage1_out = torch.empty(
        (token_num, topk, inter_dim), dtype=torch.float8_e4m3fn
    )
    stage1_out_scale = torch.empty(
        (token_num * topk, inter_dim // 32), dtype=dtypes.fp8_e8m0
    )
    captured = {}

    def capture_stage1(**kwargs):
        captured["stage1"] = kwargs
        return stage1_out, stage1_out_scale

    def capture_stage2(
        inter_states,
        _w1,
        _w2,
        sorted_token_ids,
        _sorted_expert_ids,
        _num_valid_ids,
        out,
        _topk,
        **_kwargs,
    ):
        captured["stage2_inter"] = inter_states
        captured["stage2_ids"] = sorted_token_ids
        captured["stage2_out"] = out

    metadata = fused_moe.MOEMetadata(
        stage1=functools.partial(
            fused_moe._flydsl_stage1_wrapper, kernelName="prepared_stage1_test"
        ),
        stage2=capture_stage2,
        block_m=32,
        ksplit=1,
        fuse_quant="fp8",
        skip_inter_quant=True,
    )
    monkeypatch.setattr(fused_moe, "get_2stage_cfgs", lambda *_args, **_kwargs: metadata)
    monkeypatch.setattr(
        moe_kernels,
        "get_flydsl_kernel_params",
        lambda _name: {
            "tile_m": 32,
            "tile_n": 256,
            "tile_k": 256,
            "a_dtype": "fp8",
            "b_dtype": "fp4",
            "out_dtype": "fp8",
            "gate_mode": "interleave",
        },
    )
    monkeypatch.setattr(flydsl_ops, "flydsl_moe_stage1", capture_stage1)

    def unexpected_quant(*_args, **_kwargs):
        raise AssertionError("prepared Stage1 input must skip activation quantization")

    monkeypatch.setattr(
        fused_moe, "fused_dynamic_mxfp8_quant_moe_sort", unexpected_quant
    )

    result = fused_moe.fused_moe_2stages(
        hidden_states,
        w1,
        w2,
        topk,
        logical_sorted_ids,
        sorted_weights,
        sorted_expert_ids,
        num_valid_ids,
        moe_out,
        True,
        32,
        activation=ActivationType.Silu,
        quant_type=QuantType.per_1x32,
        q_dtype_a=dtypes.fp8,
        q_dtype_w=dtypes.fp4x2,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        _prepared_stage1=prepared,
    )

    assert result is moe_out
    assert captured["stage1"]["a"] is prepared.values
    assert captured["stage1"]["a1_scale"] is prepared.scales
    assert captured["stage1"]["sorted_token_ids"] is physical_load_ids
    assert captured["stage1"]["ready_plan"] is plan
    assert captured["stage2_inter"] is stage1_out
    assert captured["stage2_ids"] is logical_sorted_ids
    assert captured["stage2_out"] is moe_out
