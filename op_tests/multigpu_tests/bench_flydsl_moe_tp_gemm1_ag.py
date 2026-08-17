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
import gc
import json
import os
import statistics
from datetime import datetime, timezone

os.environ.setdefault("AITER_CUSTOM_AR_MAX_SIZE", str(1024**3))

import torch
import torch.distributed as dist

from aiter import dtypes
from aiter.dist.communication_op import tensor_model_parallel_all_gather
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
from aiter.ops.flydsl.kernels.mega_moe.quant import per_1x32_mx_quant
from aiter.ops.flydsl.moe_kernels import flydsl_moe_stage1
from aiter.ops.quant import mxfp4_moe_sort_fwd
from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4

TARGET_M = 32768
TARGET_H = 7168
TARGET_EXPERTS = 384
TARGET_TOPK = 6
TARGET_TP = 8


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
    )
    del sorting_out
    sorted_ids = sorted_ids.to(torch.int32).contiguous()
    sorted_weights = sorted_weights.to(torch.float32).contiguous()
    sorted_expert_ids = sorted_expert_ids.to(torch.int32).contiguous()
    num_valid_ids = num_valid_ids.to(torch.int32).contiguous()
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


def run_stage1_compute(
    args,
    hidden_q: torch.Tensor,
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    metadata,
):
    (
        sorted_ids,
        _sorted_weights,
        sorted_expert_ids,
        num_valid_ids,
        scale_sorted,
    ) = metadata
    return flydsl_moe_stage1(
        a=hidden_q,
        w1=w1,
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
        persist_m=0,
        waves_per_eu=3,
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
    args.metrics = tuple(
        value.strip() for value in args.metrics.split(",") if value.strip()
    )
    if len(set(args.metrics)) != len(args.metrics):
        parser.error("--metrics entries must be unique")
    return args


def main():
    args = parse_args()
    rank, world, local_rank, device, group = setup_distributed(args.tp_size)
    graphs = {}
    holders = {}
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

        def run_gemm1_compute():
            holders["gemm1_compute"] = run_stage1_compute(
                args, global_q_ref, w1, w1_scale, global_metadata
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
                gemm1_compute=run_gemm1_compute,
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

        for name, body in bodies.items():
            log_stage(rank, f"capture {name}")
            graphs[name] = capture_graph(body, group, args.warmup_replays)

        full_metrics = (
            "v1_0_custom",
            "v1_0_rccl",
            "c1_quant_rccl",
        )
        captured_full_metrics = [name for name in full_metrics if name in graphs]
        if captured_full_metrics:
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
                samples_by_metric[name].append(
                    time_graph(graphs[name], args.iterations, group, world)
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
        cleanup_distributed(rank)


if __name__ == "__main__":
    main()
