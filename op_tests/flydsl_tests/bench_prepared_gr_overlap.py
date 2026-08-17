# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Prepared GEMM1/relay single-kernel overlap proof benchmark."""

from __future__ import annotations

import argparse
import json
import statistics

import torch

from aiter import dtypes
from aiter.ops.flydsl.kernels.mega_moe.gemm1 import gemm1_kernel
from aiter.ops.flydsl.kernels.mega_moe.gr_overlap_proof import (
    STATE_ACTIVE_G,
    STATE_ACTIVE_R,
    STATE_COMPLETED_G,
    STATE_COMPLETED_R,
    STATE_GEMM_TILES,
    STATE_OVERLAP_SEEN,
    STATE_RELAY_PASSES,
    STATE_WORK_HEAD,
    STATE_WORDS,
    prepared_gr_overlap_kernel,
    suggested_relay_stride,
)
from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=4096)
    parser.add_argument("--model-dim", type=int, default=256)
    parser.add_argument("--inter-dim", type=int, default=256)
    parser.add_argument("--experts", type=int, default=16)
    parser.add_argument("--sort-block-m", type=int, default=32)
    parser.add_argument("--tile-n", type=int, default=256)
    parser.add_argument("--tile-k", type=int, default=256)
    parser.add_argument("--num-waves", type=int, default=4)
    parser.add_argument("--waves-per-eu", type=int, default=2)
    parser.add_argument("--g-workers", type=int, default=32)
    parser.add_argument("--r-workers", type=int, default=8)
    parser.add_argument(
        "--relay-stride",
        type=int,
        default=0,
        help="zero chooses an even interleave automatically",
    )
    parser.add_argument("--relay-bytes", type=int, default=4 * 1024 * 1024)
    parser.add_argument("--relay-repeats", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--warmup-replays", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20260814)
    parser.add_argument("--allow-oversubscribe", action="store_true")
    args = parser.parse_args()

    if args.rows <= 0 or args.rows % args.sort_block_m:
        parser.error("--rows must be positive and divisible by --sort-block-m")
    if args.model_dim <= 0 or args.model_dim % args.tile_k:
        parser.error("--tile-k must divide --model-dim")
    if args.tile_k != 256:
        parser.error("the proof currently requires --tile-k=256")
    if args.inter_dim <= 0 or (2 * args.inter_dim) % args.tile_n:
        parser.error("--tile-n must divide 2*--inter-dim")
    if args.tile_n % args.num_waves:
        parser.error("--num-waves must divide --tile-n")
    if args.experts <= 0:
        parser.error("--experts must be positive")
    if args.g_workers <= 0 or args.r_workers <= 0:
        parser.error("both G and R worker counts must be positive")
    if args.relay_bytes <= 0 or args.relay_bytes % 16:
        parser.error("--relay-bytes must be positive and divisible by 16")
    if args.relay_repeats <= 0:
        parser.error("--relay-repeats must be positive")
    if args.rounds <= 0 or args.iterations <= 0 or args.warmup_replays < 0:
        parser.error("rounds/iterations must be positive and warmup non-negative")
    return args


def make_weight(args, device):
    nibble = (
        torch.arange(args.experts, dtype=torch.uint8, device=device) % 6 + 1
    )
    packed = nibble | (nibble << 4)
    weight_bytes = packed[:, None, None].expand(
        args.experts, 2 * args.inter_dim, args.model_dim // 2
    ).contiguous()
    weight = shuffle_weight_a16w4(
        weight_bytes.view(dtypes.fp4x2), 16, True
    ).contiguous()
    weight_scale = torch.full(
        (args.experts * 2 * args.inter_dim, args.model_dim // 32),
        127,
        dtype=torch.uint8,
        device=device,
    )
    weight_scale = shuffle_scale_a16w4(
        weight_scale, args.experts, True
    ).contiguous()
    return weight, weight_scale


def make_inputs(args, device):
    # Vary rows and experts so a missing, duplicated, or misrouted GEMM tile
    # cannot pass merely because every prepared tile contains the same values.
    row_bits = (
        torch.arange(args.rows, dtype=torch.int32, device=device) % 8 + 0x30
    ).to(torch.uint8)
    x = row_bits[:, None].expand(args.rows, args.model_dim).contiguous().view(
        torch.float8_e4m3fn
    )
    x_scale = torch.full(
        (args.rows, args.model_dim // 32),
        127,
        dtype=torch.uint8,
        device=device,
    )
    m_tiles = args.rows // args.sort_block_m
    tile_row_base = (
        torch.arange(m_tiles, dtype=torch.int32, device=device)
        * args.sort_block_m
    )
    expert_ids = (
        torch.arange(m_tiles, dtype=torch.int32, device=device) % args.experts
    )
    generator = torch.Generator(device=device).manual_seed(args.seed)
    relay_src = torch.randint(
        0,
        256,
        (args.relay_bytes,),
        dtype=torch.uint8,
        device=device,
        generator=generator,
    )
    relay_dst = torch.empty_like(relay_src)
    return x, x_scale, tile_row_base, expert_ids, relay_src, relay_dst


def make_outputs(args, device):
    out = torch.empty(
        (args.rows, args.inter_dim),
        dtype=torch.float8_e4m3fn,
        device=device,
    )
    scale_cols = ((args.inter_dim // 32) + 7) // 8 * 8
    out_scale = torch.zeros(
        (args.rows, scale_cols), dtype=torch.uint8, device=device
    )
    return out, out_scale


def capture(body, warmup_replays):
    torch.cuda.synchronize()
    body()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    with torch.cuda.graph(graph, stream=stream):
        body()
    for _ in range(warmup_replays):
        graph.replay()
    torch.cuda.synchronize()
    return graph


def time_graph(graph, iterations):
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000.0 / iterations


def summarize(samples):
    return {
        name: {
            "median_us": statistics.median(values),
            "min_us": min(values),
            "max_us": max(values),
            "samples_us": values,
        }
        for name, values in samples.items()
    }


def main():
    args = parse_args()
    torch.cuda.set_device(0)
    device = torch.device("cuda", 0)
    cu_count = torch.cuda.get_device_properties(device).multi_processor_count
    n_tiles = (2 * args.inter_dim) // args.tile_n
    total_work = (args.rows // args.sort_block_m) * n_tiles
    g_workers = min(args.g_workers, total_work)
    r_workers = args.r_workers
    launch_workers = g_workers + r_workers
    if launch_workers > cu_count and not args.allow_oversubscribe:
        raise ValueError(
            f"G+R workers ({launch_workers}) exceed CU count ({cu_count}); "
            "use --allow-oversubscribe only for an explicit stress test"
        )
    relay_stride = args.relay_stride or suggested_relay_stride(
        g_workers, r_workers
    )
    if (r_workers - 1) * relay_stride >= launch_workers:
        raise ValueError(
            f"relay_stride={relay_stride} does not place all {r_workers} R workers"
        )

    x, x_scale, tile_row_base, expert_ids, relay_src, relay_dst = make_inputs(
        args, device
    )
    weight, weight_scale = make_weight(args, device)
    native_out, native_scale = make_outputs(args, device)
    g_out, g_scale = make_outputs(args, device)
    gr_out, gr_scale = make_outputs(args, device)
    dynamic_out, dynamic_scale = make_outputs(args, device)
    donation_out, donation_scale = make_outputs(args, device)
    state_g = torch.zeros(STATE_WORDS, dtype=torch.int32, device=device)
    state_r = torch.zeros_like(state_g)
    state_gr = torch.zeros_like(state_g)
    state_dynamic = torch.zeros_like(state_g)
    state_donation = torch.zeros_like(state_g)
    ready_all = torch.ones(1, dtype=torch.int32, device=device)

    common = {
        "model_dim": args.model_dim,
        "inter_dim": args.inter_dim,
        "sort_block_m": args.sort_block_m,
        "tile_n": args.tile_n,
        "tile_k": args.tile_k,
        "num_waves": args.num_waves,
        "waves_per_eu_hint": args.waves_per_eu,
        "relay_repeats": args.relay_repeats,
        "source_count": 1,
    }

    def run_native():
        gemm1_kernel(
            native_out,
            x,
            weight,
            x_scale,
            weight_scale,
            tile_row_base,
            expert_ids,
            native_scale,
            args.rows,
            torch.cuda.current_stream(),
            model_dim=args.model_dim,
            inter_dim=args.inter_dim,
            sort_block_m=args.sort_block_m,
            tile_n=args.tile_n,
            tile_k=args.tile_k,
            num_waves=args.num_waves,
            grid_mult=1,
            waves_per_eu_hint=args.waves_per_eu,
            num_cu=g_workers,
        )

    def run_g_only():
        prepared_gr_overlap_kernel(
            g_out,
            x,
            weight,
            x_scale,
            weight_scale,
            tile_row_base,
            expert_ids,
            g_scale,
            relay_src,
            relay_dst,
            state_g,
            ready_all,
            args.rows,
            torch.cuda.current_stream(),
            g_workers=g_workers,
            r_workers=0,
            relay_stride=g_workers + 1,
            **common,
        )

    def run_r_only():
        prepared_gr_overlap_kernel(
            gr_out,
            x,
            weight,
            x_scale,
            weight_scale,
            tile_row_base,
            expert_ids,
            gr_scale,
            relay_src,
            relay_dst,
            state_r,
            ready_all,
            args.rows,
            torch.cuda.current_stream(),
            g_workers=0,
            r_workers=r_workers,
            relay_stride=1,
            **common,
        )

    def run_gr():
        prepared_gr_overlap_kernel(
            gr_out,
            x,
            weight,
            x_scale,
            weight_scale,
            tile_row_base,
            expert_ids,
            gr_scale,
            relay_src,
            relay_dst,
            state_gr,
            ready_all,
            args.rows,
            torch.cuda.current_stream(),
            g_workers=g_workers,
            r_workers=r_workers,
            relay_stride=relay_stride,
            **common,
        )

    def reset_work_head(state):
        state[STATE_WORK_HEAD : STATE_WORK_HEAD + 1].zero_()

    def run_dynamic_gr():
        reset_work_head(state_dynamic)
        prepared_gr_overlap_kernel(
            dynamic_out,
            x,
            weight,
            x_scale,
            weight_scale,
            tile_row_base,
            expert_ids,
            dynamic_scale,
            relay_src,
            relay_dst,
            state_dynamic,
            ready_all,
            args.rows,
            torch.cuda.current_stream(),
            g_workers=g_workers,
            r_workers=r_workers,
            relay_stride=relay_stride,
            dynamic_g_queue=True,
            **common,
        )

    def run_donation_gr():
        reset_work_head(state_donation)
        prepared_gr_overlap_kernel(
            donation_out,
            x,
            weight,
            x_scale,
            weight_scale,
            tile_row_base,
            expert_ids,
            donation_scale,
            relay_src,
            relay_dst,
            state_donation,
            ready_all,
            args.rows,
            torch.cuda.current_stream(),
            g_workers=g_workers,
            r_workers=r_workers,
            relay_stride=relay_stride,
            dynamic_g_queue=True,
            donate_relay=True,
            **common,
        )

    # Eager correctness uses fresh state and deterministic output-scale padding.
    native_scale.zero_()
    run_native()
    torch.cuda.synchronize()

    g_scale.zero_()
    state_g.zero_()
    run_g_only()
    torch.cuda.synchronize()
    g_state = state_g.cpu().tolist()

    relay_dst.zero_()
    state_r.zero_()
    run_r_only()
    torch.cuda.synchronize()
    r_state = state_r.cpu().tolist()

    gr_scale.zero_()
    relay_dst.zero_()
    state_gr.zero_()
    run_gr()
    torch.cuda.synchronize()
    gr_state = state_gr.cpu().tolist()

    dynamic_scale.zero_()
    relay_dst.zero_()
    state_dynamic.zero_()
    run_dynamic_gr()
    torch.cuda.synchronize()
    dynamic_state = state_dynamic.cpu().tolist()

    donation_scale.zero_()
    relay_dst.zero_()
    state_donation.zero_()
    run_donation_gr()
    torch.cuda.synchronize()
    donation_state = state_donation.cpu().tolist()

    correctness = {
        "g_output_byte_mismatches": int(
            (g_out.view(torch.uint8) != native_out.view(torch.uint8)).sum().item()
        ),
        "g_scale_byte_mismatches": int((g_scale != native_scale).sum().item()),
        "gr_output_byte_mismatches": int(
            (gr_out.view(torch.uint8) != native_out.view(torch.uint8)).sum().item()
        ),
        "gr_scale_byte_mismatches": int((gr_scale != native_scale).sum().item()),
        "dynamic_output_byte_mismatches": int(
            (dynamic_out.view(torch.uint8) != native_out.view(torch.uint8))
            .sum()
            .item()
        ),
        "dynamic_scale_byte_mismatches": int(
            (dynamic_scale != native_scale).sum().item()
        ),
        "donation_output_byte_mismatches": int(
            (donation_out.view(torch.uint8) != native_out.view(torch.uint8))
            .sum()
            .item()
        ),
        "donation_scale_byte_mismatches": int(
            (donation_scale != native_scale).sum().item()
        ),
        "relay_byte_mismatches": int((relay_dst != relay_src).sum().item()),
        "g_active_final": g_state[STATE_ACTIVE_G],
        "r_active_final": r_state[STATE_ACTIVE_R],
        "gr_active_g_final": gr_state[STATE_ACTIVE_G],
        "gr_active_r_final": gr_state[STATE_ACTIVE_R],
        "dynamic_active_g_final": dynamic_state[STATE_ACTIVE_G],
        "dynamic_active_r_final": dynamic_state[STATE_ACTIVE_R],
        "donation_active_g_final": donation_state[STATE_ACTIVE_G],
        "donation_active_r_final": donation_state[STATE_ACTIVE_R],
        "g_completed_mismatch": int(
            g_state[STATE_COMPLETED_G] != g_workers
        ),
        "r_completed_mismatch": int(
            r_state[STATE_COMPLETED_R] != r_workers
        ),
        "gr_completed_g_mismatch": int(
            gr_state[STATE_COMPLETED_G] != g_workers
        ),
        "gr_completed_r_mismatch": int(
            gr_state[STATE_COMPLETED_R] != r_workers
        ),
        "dynamic_completed_g_mismatch": int(
            dynamic_state[STATE_COMPLETED_G] != g_workers
        ),
        "dynamic_completed_r_mismatch": int(
            dynamic_state[STATE_COMPLETED_R] != r_workers
        ),
        "donation_completed_g_mismatch": int(
            donation_state[STATE_COMPLETED_G] != launch_workers
        ),
        "donation_completed_r_mismatch": int(
            donation_state[STATE_COMPLETED_R] != r_workers
        ),
        "g_tile_count_mismatch": int(
            g_state[STATE_GEMM_TILES] != total_work
        ),
        "gr_tile_count_mismatch": int(
            gr_state[STATE_GEMM_TILES] != total_work
        ),
        "dynamic_tile_count_mismatch": int(
            dynamic_state[STATE_GEMM_TILES] != total_work
        ),
        "donation_tile_count_mismatch": int(
            donation_state[STATE_GEMM_TILES] != total_work
        ),
        "dynamic_work_head_mismatch": int(
            dynamic_state[STATE_WORK_HEAD] != total_work + g_workers
        ),
        "donation_work_head_mismatch": int(
            donation_state[STATE_WORK_HEAD] != total_work + launch_workers
        ),
        "r_pass_count_mismatch": int(
            r_state[STATE_RELAY_PASSES]
            != r_workers * args.relay_repeats
        ),
        "gr_pass_count_mismatch": int(
            gr_state[STATE_RELAY_PASSES]
            != r_workers * args.relay_repeats
        ),
        "gr_overlap_not_seen": int(
            gr_state[STATE_OVERLAP_SEEN] <= 0
        ),
        "dynamic_overlap_not_seen": int(
            dynamic_state[STATE_OVERLAP_SEEN] <= 0
        ),
        "donation_overlap_not_seen": int(
            donation_state[STATE_OVERLAP_SEEN] <= 0
        ),
    }
    if any(correctness.values()):
        raise AssertionError(
            f"prepared G||R proof correctness failed: {correctness}; "
            f"g_state={g_state}, r_state={r_state}, gr_state={gr_state}, "
            f"dynamic_state={dynamic_state}, donation_state={donation_state}"
        )

    graphs = {
        "g_native": capture(run_native, args.warmup_replays),
        "g_worker_only": capture(run_g_only, args.warmup_replays),
        "r_worker_only": capture(run_r_only, args.warmup_replays),
        "prepared_g_parallel_r": capture(run_gr, args.warmup_replays),
        "dynamic_fixed_roles": capture(run_dynamic_gr, args.warmup_replays),
        "relay_to_g_donation": capture(run_donation_gr, args.warmup_replays),
    }
    samples = {name: [] for name in graphs}
    order = list(graphs)
    for round_index in range(args.rounds):
        round_order = order if round_index % 2 == 0 else list(reversed(order))
        for name in round_order:
            samples[name].append(time_graph(graphs[name], args.iterations))
    summary = summarize(samples)

    g_native_us = summary["g_native"]["median_us"]
    g_worker_us = summary["g_worker_only"]["median_us"]
    r_worker_us = summary["r_worker_only"]["median_us"]
    gr_us = summary["prepared_g_parallel_r"]["median_us"]
    dynamic_us = summary["dynamic_fixed_roles"]["median_us"]
    donation_us = summary["relay_to_g_donation"]["median_us"]
    overlap_saved_us = g_worker_us + r_worker_us - gr_us
    analysis = {
        "g_integration_overhead_ratio": g_worker_us / g_native_us - 1.0,
        "overlap_saved_us": overlap_saved_us,
        "shorter_role_hidden_fraction": overlap_saved_us
        / min(g_worker_us, r_worker_us),
        "gr_over_ideal_us": gr_us - max(g_worker_us, r_worker_us),
        "gr_vs_g_worker_slowdown_ratio": gr_us / g_worker_us - 1.0,
        "dynamic_queue_vs_static_ratio": dynamic_us / gr_us - 1.0,
        "donation_vs_dynamic_improvement_ratio": 1.0 - donation_us / dynamic_us,
        "donation_vs_static_improvement_ratio": 1.0 - donation_us / gr_us,
    }
    report = {
        "config": {
            **vars(args),
            "device": torch.cuda.get_device_name(device),
            "gfx": torch.cuda.get_device_properties(device).gcnArchName,
            "cu_count": cu_count,
            "effective_g_workers": g_workers,
            "effective_r_workers": r_workers,
            "effective_relay_stride": relay_stride,
            "launch_workers": launch_workers,
            "total_gemm_work": total_work,
            "logical_relay_bytes": args.relay_bytes * args.relay_repeats,
        },
        "correctness": correctness,
        "state": {
            "g": g_state,
            "r": r_state,
            "gr": gr_state,
            "dynamic": dynamic_state,
            "donation": donation_state,
        },
        "summary": summary,
        "analysis": analysis,
    }
    print("[SUMMARY_JSON] " + json.dumps(report, sort_keys=True), flush=True)
    print(
        "[RESULT] "
        f"g_native={g_native_us:.3f}us "
        f"g_worker={g_worker_us:.3f}us "
        f"r_worker={r_worker_us:.3f}us "
        f"g_parallel_r={gr_us:.3f}us "
        f"dynamic_fixed={dynamic_us:.3f}us "
        f"donation={donation_us:.3f}us "
        f"donation_gain={analysis['donation_vs_dynamic_improvement_ratio']:.4f} "
        f"g_overhead={analysis['g_integration_overhead_ratio']:.4f} "
        f"hidden={analysis['shorter_role_hidden_fraction']:.4f} "
        f"union_over_ideal={analysis['gr_over_ideal_us']:.3f}us",
        flush=True,
    )


if __name__ == "__main__":
    main()
