# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Short source-pipeline R -> ready -> G dependency microbenchmark."""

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
    STATE_WORDS,
    TIMELINE_EVENTS,
    TIMELINE_G_BEGIN,
    TIMELINE_G_END,
    TIMELINE_R_COPY_BEGIN,
    TIMELINE_R_PUBLISH,
    prepared_gr_overlap_kernel,
)
from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dim", type=int, default=7168)
    parser.add_argument("--inter-dim", type=int, default=128)
    parser.add_argument("--tile-m", type=int, default=32)
    parser.add_argument("--tile-n", type=int, default=256)
    parser.add_argument("--tile-k", type=int, default=256)
    parser.add_argument("--num-waves", type=int, default=4)
    parser.add_argument("--waves-per-eu", type=int, default=2)
    parser.add_argument("--sources", type=int, choices=(1, 2, 4, 8), default=2)
    parser.add_argument(
        "--tiles-per-source", type=int, choices=(1, 2, 4, 8), default=1
    )
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--epoch-replays", type=int, default=0)
    parser.add_argument("--graph-replays", type=int, default=0)
    parser.add_argument("--relay-device", type=int, default=-1)
    parser.add_argument("--r-workers", type=int, choices=(1, 2, 4, 8), default=1)
    parser.add_argument("--peer-table", action="store_true")
    parser.add_argument("--compute-device", type=int, default=0)
    args = parser.parse_args()
    if args.tile_m != 32:
        parser.error("the micro proof currently requires --tile-m=32")
    if args.tile_k != 256 or args.model_dim % args.tile_k:
        parser.error("--tile-k=256 must divide --model-dim")
    if 2 * args.inter_dim != args.tile_n:
        parser.error("one work tile requires 2*--inter-dim == --tile-n")
    if args.tile_n % args.num_waves:
        parser.error("--num-waves must divide --tile-n")
    if args.samples <= 0:
        parser.error("--samples must be positive")
    if args.epoch_replays < 0:
        parser.error("--epoch-replays must be non-negative")
    if args.graph_replays < 0:
        parser.error("--graph-replays must be non-negative")
    if not 0 <= args.compute_device < torch.cuda.device_count():
        parser.error("--compute-device is outside the visible GPU range")
    if args.relay_device < 0:
        args.relay_device = args.compute_device
    if not 0 <= args.relay_device < torch.cuda.device_count():
        parser.error("--relay-device is outside the visible GPU range")
    if (
        args.relay_device != args.compute_device
        and not torch.cuda.can_device_access_peer(
            args.compute_device, args.relay_device
        )
    ):
        parser.error("compute GPU cannot access --relay-device")
    if args.r_workers > 1 and (args.epoch_replays or args.graph_replays):
        parser.error("multi-R epoch replay requires epoch-tagged source_done")
    if args.peer_table and args.relay_device != args.compute_device:
        parser.error("--peer-table and --relay-device are mutually exclusive")
    if args.peer_table and args.sources != torch.cuda.device_count():
        parser.error("--peer-table requires one visible GPU per source")
    return args


def make_weight(args, device):
    packed = 0x11
    weight_bytes = torch.full(
        (1, 2 * args.inter_dim, args.model_dim // 2),
        packed,
        dtype=torch.uint8,
        device=device,
    )
    weight = shuffle_weight_a16w4(
        weight_bytes.view(dtypes.fp4x2), 16, True
    ).contiguous()
    weight_scale = torch.full(
        (2 * args.inter_dim, args.model_dim // 32),
        127,
        dtype=torch.uint8,
        device=device,
    )
    weight_scale = shuffle_scale_a16w4(weight_scale, 1, True).contiguous()
    return weight, weight_scale


def make_payload(args, device):
    rows = args.tile_m * args.sources * args.tiles_per_source
    value_bytes = rows * args.model_dim
    scale_bytes = rows * (args.model_dim // 32)
    total_bytes = value_bytes + scale_bytes
    if total_bytes % 16:
        raise ValueError("the packed value/scale payload must be 16-byte aligned")

    row_bits = (
        torch.arange(rows, dtype=torch.int32, device=device) % 8 + 0x30
    ).to(torch.uint8)
    values = row_bits[:, None].expand(
        rows, args.model_dim
    ).contiguous()
    scales = torch.full(
        (rows, args.model_dim // 32),
        127,
        dtype=torch.uint8,
        device=device,
    )
    packed_src = torch.empty(total_bytes, dtype=torch.uint8, device=device)
    packed_src[:value_bytes].copy_(values.view(-1))
    packed_src[value_bytes:].copy_(scales.view(-1))
    packed_dst = torch.empty_like(packed_src)

    x_src = packed_src[:value_bytes].view(
        rows, args.model_dim
    ).view(torch.float8_e4m3fn)
    scale_src = packed_src[value_bytes:].view(
        rows, args.model_dim // 32
    )
    x_dst = packed_dst[:value_bytes].view(
        rows, args.model_dim
    ).view(torch.float8_e4m3fn)
    scale_dst = packed_dst[value_bytes:].view(
        rows, args.model_dim // 32
    )
    return {
        "packed_src": packed_src,
        "packed_dst": packed_dst,
        "x_src": x_src,
        "scale_src": scale_src,
        "x_dst": x_dst,
        "scale_dst": scale_dst,
        "value_bytes": value_bytes,
        "scale_bytes": scale_bytes,
    }


def make_outputs(args, device):
    rows = args.tile_m * args.sources * args.tiles_per_source
    out = torch.empty(
        (rows, args.inter_dim),
        dtype=torch.float8_e4m3fn,
        device=device,
    )
    scale_cols = ((args.inter_dim // 32) + 7) // 8 * 8
    out_scale = torch.zeros(
        (rows, scale_cols), dtype=torch.uint8, device=device
    )
    return out, out_scale


def percentile(values, fraction):
    ordered = sorted(values)
    index = min(len(ordered) - 1, int((len(ordered) - 1) * fraction))
    return ordered[index]


def summarize(samples):
    return {
        name: {
            "median_us": statistics.median(values),
            "min_us": min(values),
            "p95_us": percentile(values, 0.95),
            "max_us": max(values),
        }
        for name, values in samples.items()
    }


def main():
    args = parse_args()
    torch.cuda.set_device(args.compute_device)
    device = torch.device("cuda", args.compute_device)
    work_tiles = args.sources * args.tiles_per_source
    rows = args.tile_m * work_tiles
    payload = make_payload(args, device)
    relay_src = payload["packed_src"]
    peer_source_payloads = None
    relay_peer_ptrs = None
    if args.relay_device != args.compute_device:
        relay_device = torch.device("cuda", args.relay_device)
        relay_src = payload["packed_src"].to(relay_device)
        torch.cuda.synchronize(relay_device)
    elif args.peer_table:
        value_bytes_per_source = payload["value_bytes"] // args.sources
        scale_bytes_per_source = payload["scale_bytes"] // args.sources
        peer_source_payloads = []
        peer_ptr_values = []
        for source in range(args.sources):
            source_payload = torch.cat(
                (
                    payload["packed_src"].narrow(
                        0,
                        source * value_bytes_per_source,
                        value_bytes_per_source,
                    ),
                    payload["packed_src"].narrow(
                        0,
                        payload["value_bytes"]
                        + source * scale_bytes_per_source,
                        scale_bytes_per_source,
                    ),
                )
            ).contiguous()
            source_device_index = (
                args.compute_device + source
            ) % args.sources
            if source_device_index != args.compute_device:
                source_device = torch.device("cuda", source_device_index)
                source_payload = source_payload.to(source_device)
                torch.cuda.synchronize(source_device)
            peer_source_payloads.append(source_payload)
            peer_ptr_values.append(source_payload.data_ptr())
        relay_peer_ptrs = torch.tensor(
            peer_ptr_values,
            dtype=torch.int64,
            device=device,
        )
    weight, weight_scale = make_weight(args, device)
    tile_row_base = (
        torch.arange(work_tiles, dtype=torch.int32, device=device)
        * args.tile_m
    )
    expert_ids = torch.zeros(
        work_tiles, dtype=torch.int32, device=device
    )
    ready = torch.zeros(args.sources, dtype=torch.int32, device=device)
    source_done = torch.zeros(
        args.sources, dtype=torch.int32, device=device
    )
    epoch_value = torch.ones(1, dtype=torch.int32, device=device)
    state = torch.zeros(STATE_WORDS, dtype=torch.int32, device=device)
    timeline = torch.zeros(
        (TIMELINE_EVENTS, args.sources), dtype=torch.int64, device=device
    )
    native_out, native_scale = make_outputs(args, device)
    work_out, work_scale = make_outputs(args, device)

    common = {
        "model_dim": args.model_dim,
        "inter_dim": args.inter_dim,
        "sort_block_m": args.tile_m,
        "tile_n": args.tile_n,
        "tile_k": args.tile_k,
        "num_waves": args.num_waves,
        "waves_per_eu_hint": args.waves_per_eu,
        "relay_repeats": 1,
        "source_count": args.sources,
        "sequential_sources": True,
        "relay_value_nbytes": payload["value_bytes"],
    }

    def run_native():
        gemm1_kernel(
            native_out,
            payload["x_src"],
            weight,
            payload["scale_src"],
            weight_scale,
            tile_row_base,
            expert_ids,
            native_scale,
            rows,
            torch.cuda.current_stream(),
            model_dim=args.model_dim,
            inter_dim=args.inter_dim,
            sort_block_m=args.tile_m,
            tile_n=args.tile_n,
            tile_k=args.tile_k,
            num_waves=args.num_waves,
            grid_mult=1,
            waves_per_eu_hint=args.waves_per_eu,
            num_cu=1,
        )

    def launch_proof(
        *,
        x,
        scale_x,
        g_workers,
        r_workers,
        wait_ready,
        publish_ready,
        record_timeline=False,
        epoch=1,
        epoch_tensor=None,
        enable_wait=True,
        enable_timeline=True,
    ):
        prepared_gr_overlap_kernel(
            work_out,
            x,
            weight,
            scale_x,
            weight_scale,
            tile_row_base,
            expert_ids,
            work_scale,
            relay_src,
            payload["packed_dst"],
            state,
            ready,
            rows,
            torch.cuda.current_stream(),
            g_workers=g_workers,
            r_workers=r_workers,
            relay_stride=1 if r_workers > 1 else 2,
            wait_ready=wait_ready,
            publish_ready=publish_ready,
            timeline=timeline,
            record_timeline=record_timeline,
            epoch=epoch,
            epoch_tensor=epoch_tensor,
            source_done=source_done,
            relay_peer_ptrs=relay_peer_ptrs,
            enable_wait=enable_wait,
            enable_timeline=enable_timeline,
            **common,
        )

    def g_only_no_wait():
        launch_proof(
            x=payload["x_src"],
            scale_x=payload["scale_src"],
            g_workers=1,
            r_workers=0,
            wait_ready=False,
            publish_ready=False,
        )

    def r_only_publish():
        launch_proof(
            x=payload["x_dst"],
            scale_x=payload["scale_dst"],
            g_workers=0,
            r_workers=args.r_workers,
            wait_ready=True,
            publish_ready=True,
        )

    def g_only_ready():
        launch_proof(
            x=payload["x_src"],
            scale_x=payload["scale_src"],
            g_workers=1,
            r_workers=0,
            wait_ready=True,
            publish_ready=False,
        )

    def g_only_ready_disabled():
        launch_proof(
            x=payload["x_src"],
            scale_x=payload["scale_src"],
            g_workers=1,
            r_workers=0,
            wait_ready=True,
            publish_ready=False,
            enable_wait=False,
        )

    def g_only_wait_dst():
        launch_proof(
            x=payload["x_dst"],
            scale_x=payload["scale_dst"],
            g_workers=1,
            r_workers=0,
            wait_ready=True,
            publish_ready=True,
        )

    def independent_gr():
        launch_proof(
            x=payload["x_src"],
            scale_x=payload["scale_src"],
            g_workers=1,
            r_workers=args.r_workers,
            wait_ready=False,
            publish_ready=False,
        )

    def serial_rg():
        r_only_publish()
        g_only_wait_dst()

    def fused_rg():
        launch_proof(
            x=payload["x_dst"],
            scale_x=payload["scale_dst"],
            g_workers=1,
            r_workers=args.r_workers,
            wait_ready=True,
            publish_ready=True,
        )

    def fused_rg_epoch():
        launch_proof(
            x=payload["x_dst"],
            scale_x=payload["scale_dst"],
            g_workers=1,
            r_workers=args.r_workers,
            wait_ready=True,
            publish_ready=True,
            epoch_tensor=epoch_value,
        )

    def fused_rg_timed():
        launch_proof(
            x=payload["x_dst"],
            scale_x=payload["scale_dst"],
            g_workers=1,
            r_workers=args.r_workers,
            wait_ready=True,
            publish_ready=True,
            record_timeline=True,
        )

    def fused_rg_timeline_disabled():
        launch_proof(
            x=payload["x_dst"],
            scale_x=payload["scale_dst"],
            g_workers=1,
            r_workers=args.r_workers,
            wait_ready=True,
            publish_ready=True,
            record_timeline=True,
            enable_timeline=False,
        )

    def prepare(*, ready_value):
        state.zero_()
        ready.fill_(ready_value)
        source_done.zero_()
        timeline.zero_()
        payload["x_dst"].view(torch.uint8).fill_(0xFF)
        payload["scale_dst"].zero_()
        work_scale.zero_()

    # Compile and construct the native reference before checking the chain.
    native_scale.zero_()
    run_native()
    torch.cuda.synchronize()

    prepare(ready_value=0)
    fused_rg_timed()
    torch.cuda.synchronize()
    fused_state = state.cpu().tolist()
    first_timeline = timeline.cpu()
    correctness = {
        "value_dst_byte_mismatches": int(
            (
                payload["x_dst"].view(torch.uint8)
                != payload["x_src"].view(torch.uint8)
            ).sum().item()
        ),
        "scale_dst_byte_mismatches": int(
            (payload["scale_dst"] != payload["scale_src"]).sum().item()
        ),
        "output_byte_mismatches": int(
            (work_out.view(torch.uint8) != native_out.view(torch.uint8))
            .sum()
            .item()
        ),
        "output_scale_byte_mismatches": int(
            (work_scale != native_scale).sum().item()
        ),
        "ready_mismatches": int((ready != 1).sum().item()),
        "active_g_final": fused_state[STATE_ACTIVE_G],
        "active_r_final": fused_state[STATE_ACTIVE_R],
        "completed_g_mismatch": int(fused_state[STATE_COMPLETED_G] != 1),
        "completed_r_mismatch": int(
            fused_state[STATE_COMPLETED_R] != args.r_workers
        ),
        "gemm_tile_count_mismatch": int(
            fused_state[STATE_GEMM_TILES] != work_tiles
        ),
        "relay_pass_count_mismatch": int(
            fused_state[STATE_RELAY_PASSES] != args.sources
        ),
        "overlap_not_seen": int(fused_state[STATE_OVERLAP_SEEN] <= 0),
        "timeline_zero_entries": int((first_timeline == 0).sum().item()),
        "timeline_local_order_mismatches": sum(
            int(
                not (
                    first_timeline[TIMELINE_R_COPY_BEGIN, source]
                    < first_timeline[TIMELINE_R_PUBLISH, source]
                    and first_timeline[TIMELINE_G_BEGIN, source]
                    < first_timeline[TIMELINE_G_END, source]
                )
            )
            for source in range(args.sources)
        ),
        "timeline_dependency_order_mismatches": sum(
            int(
                first_timeline[TIMELINE_R_PUBLISH, source]
                > first_timeline[TIMELINE_G_BEGIN, source]
            )
            for source in range(args.sources)
        ),
    }
    if any(correctness.values()):
        raise AssertionError(
            f"single-chain dependency correctness failed: {correctness}; "
            f"state={fused_state}"
        )

    def collect_replay_report(replays, total_us):
        replay_state = state.cpu().tolist()
        report = {
            "replays": replays,
            "total_us": total_us,
            "average_us": total_us / replays,
            "ready_mismatches": int((ready != replays).sum().item()),
            "value_dst_byte_mismatches": int(
                (
                    payload["x_dst"].view(torch.uint8)
                    != payload["x_src"].view(torch.uint8)
                ).sum().item()
            ),
            "scale_dst_byte_mismatches": int(
                (payload["scale_dst"] != payload["scale_src"]).sum().item()
            ),
            "output_byte_mismatches": int(
                (
                    work_out.view(torch.uint8)
                    != native_out.view(torch.uint8)
                ).sum().item()
            ),
            "output_scale_byte_mismatches": int(
                (work_scale != native_scale).sum().item()
            ),
            "active_g_final": replay_state[STATE_ACTIVE_G],
            "active_r_final": replay_state[STATE_ACTIVE_R],
            "completed_g_mismatch": int(
                replay_state[STATE_COMPLETED_G] != replays
            ),
            "completed_r_mismatch": int(
                replay_state[STATE_COMPLETED_R] != replays
            ),
            "gemm_tile_count_mismatch": int(
                replay_state[STATE_GEMM_TILES] != work_tiles * replays
            ),
            "relay_pass_count_mismatch": int(
                replay_state[STATE_RELAY_PASSES]
                != args.sources * replays
            ),
        }
        failures = {
            name: value
            for name, value in report.items()
            if name not in {"replays", "total_us", "average_us"} and value
        }
        if failures:
            raise AssertionError(
                f"epoch replay correctness failed: {failures}; "
                f"state={replay_state}"
            )
        return report

    if args.epoch_replays or args.graph_replays:
        # Compile and warm the exact epoch-tensor binary outside replay timing.
        prepare(ready_value=0)
        epoch_value.fill_(1)
        fused_rg_epoch()
        torch.cuda.synchronize()

    epoch_replay = None
    if args.epoch_replays:
        prepare(ready_value=0)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for replay_epoch in range(1, args.epoch_replays + 1):
            epoch_value.fill_(replay_epoch)
            fused_rg_epoch()
        end.record()
        end.synchronize()
        epoch_replay = collect_replay_report(
            args.epoch_replays,
            start.elapsed_time(end) * 1000.0,
        )

    graph_replay = None
    if args.graph_replays:
        prepare(ready_value=0)
        epoch_value.zero_()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            epoch_value.add_(1)
            fused_rg_epoch()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(args.graph_replays):
            graph.replay()
        end.record()
        end.synchronize()
        graph_replay = collect_replay_report(
            args.graph_replays,
            start.elapsed_time(end) * 1000.0,
        )

    metrics = {
        "g_tile": (g_only_no_wait, lambda: prepare(ready_value=1)),
        "g_ready_disabled": (
            g_only_ready_disabled,
            lambda: prepare(ready_value=1),
        ),
        "g_ready": (g_only_ready, lambda: prepare(ready_value=1)),
        "r_tile": (r_only_publish, lambda: prepare(ready_value=0)),
        "gr_independent": (independent_gr, lambda: prepare(ready_value=1)),
        "rg_serial": (serial_rg, lambda: prepare(ready_value=0)),
        "rg_fused": (fused_rg, lambda: prepare(ready_value=0)),
        "rg_fused_timeline_disabled": (
            fused_rg_timeline_disabled,
            lambda: prepare(ready_value=0),
        ),
        "rg_fused_timed": (
            fused_rg_timed,
            lambda: prepare(ready_value=0),
        ),
    }

    # Warm each exact binary/role combination once. Resets are outside timing.
    for body, reset in metrics.values():
        reset()
        torch.cuda.synchronize()
        body()
        torch.cuda.synchronize()

    samples = {name: [] for name in metrics}
    timeline_samples = []
    order = list(metrics)
    for sample_index in range(args.samples):
        sample_order = order if sample_index % 2 == 0 else list(reversed(order))
        for name in sample_order:
            body, reset = metrics[name]
            reset()
            torch.cuda.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            body()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) * 1000.0)
            if name == "rg_fused_timed":
                timeline_samples.append(timeline.cpu().tolist())

    summary = summarize(samples)
    g_us = summary["g_tile"]["median_us"]
    g_ready_disabled_us = summary["g_ready_disabled"]["median_us"]
    g_ready_us = summary["g_ready"]["median_us"]
    r_us = summary["r_tile"]["median_us"]
    independent_us = summary["gr_independent"]["median_us"]
    serial_us = summary["rg_serial"]["median_us"]
    fused_us = summary["rg_fused"]["median_us"]
    fused_timeline_disabled_us = summary[
        "rg_fused_timeline_disabled"
    ]["median_us"]
    fused_timed_us = summary["rg_fused_timed"]["median_us"]
    serial_sum_us = g_us + r_us
    hidden_us = serial_sum_us - fused_us
    copy_per_source_us = r_us / args.sources
    gemm_per_source_us = g_us / args.sources
    pipeline_ideal_us = (
        copy_per_source_us
        + gemm_per_source_us
        + (args.sources - 1) * max(copy_per_source_us, gemm_per_source_us)
    )
    speedup_vs_serial = serial_us / fused_us - 1.0
    speedup = serial_us / fused_us
    theoretical_speedup = serial_us / max(g_us, r_us)
    unhidden_comm_ratio = max(
        0.0,
        min(1.0, (fused_us - g_us) / r_us),
    )
    hidden_comm_ratio = 1.0 - unhidden_comm_ratio
    p95_speedup = (
        summary["rg_serial"]["p95_us"]
        / summary["rg_fused"]["p95_us"]
    )
    p95_unhidden_comm_ratio = max(
        0.0,
        min(
            1.0,
            (
                summary["rg_fused"]["p95_us"]
                - summary["g_tile"]["p95_us"]
            )
            / summary["r_tile"]["p95_us"],
        ),
    )
    p95_hidden_comm_ratio = 1.0 - p95_unhidden_comm_ratio
    ready_tax_samples = [
        enabled - disabled
        for enabled, disabled in zip(
            samples["g_ready"],
            samples["g_ready_disabled"],
        )
    ]
    ready_tax_ratio_samples = [
        enabled / disabled - 1.0
        for enabled, disabled in zip(
            samples["g_ready"],
            samples["g_ready_disabled"],
        )
    ]
    ready_tax_us = statistics.median(ready_tax_samples)
    ready_tax_ratio = statistics.median(ready_tax_ratio_samples)
    timeline_pairs = []
    for copy_source in range(1, args.sources):
        for gemm_source in range(copy_source):
            pair_overlap_ticks = []
            for trace in timeline_samples:
                r_begin = trace[TIMELINE_R_COPY_BEGIN][copy_source]
                r_end = trace[TIMELINE_R_PUBLISH][copy_source]
                g_begin = trace[TIMELINE_G_BEGIN][gemm_source]
                g_end = trace[TIMELINE_G_END][gemm_source]
                pair_overlap_ticks.append(
                    max(0, min(r_end, g_end) - max(r_begin, g_begin))
                )
            timeline_pairs.append(
                {
                    "copy_source": copy_source,
                    "gemm_source": gemm_source,
                    "overlap_sample_ratio": sum(
                        ticks > 0 for ticks in pair_overlap_ticks
                    )
                    / args.samples,
                    "median_overlap_ticks": statistics.median(
                        pair_overlap_ticks
                    ),
                }
            )

    timeline_copy_windows = []
    for copy_source in range(1, args.sources):
        total_overlap_ticks = []
        copy_ticks = []
        for trace in timeline_samples:
            r_begin = trace[TIMELINE_R_COPY_BEGIN][copy_source]
            r_end = trace[TIMELINE_R_PUBLISH][copy_source]
            copy_ticks.append(r_end - r_begin)
            total_overlap_ticks.append(
                sum(
                    max(
                        0,
                        min(r_end, trace[TIMELINE_G_END][gemm_source])
                        - max(
                            r_begin,
                            trace[TIMELINE_G_BEGIN][gemm_source],
                        ),
                    )
                    for gemm_source in range(copy_source)
                )
            )
        overlap_count = sum(ticks > 0 for ticks in total_overlap_ticks)
        median_copy_ticks = statistics.median(copy_ticks)
        median_overlap_ticks = statistics.median(total_overlap_ticks)
        timeline_copy_windows.append(
            {
                "copy_source": copy_source,
                "any_prior_gemm_overlap_sample_ratio": (
                    overlap_count / args.samples
                ),
                "median_copy_ticks": median_copy_ticks,
                "median_overlap_ticks": median_overlap_ticks,
                "median_copy_covered_ratio": (
                    median_overlap_ticks / median_copy_ticks
                ),
            }
        )
    all_copy_windows_overlap = all(
        item["any_prior_gemm_overlap_sample_ratio"] >= 0.95
        for item in timeline_copy_windows
    )
    timeline_median_offsets = {}
    event_names = {
        "r_copy_begin": TIMELINE_R_COPY_BEGIN,
        "r_publish": TIMELINE_R_PUBLISH,
        "g_begin": TIMELINE_G_BEGIN,
        "g_end": TIMELINE_G_END,
    }
    for event_name, event in event_names.items():
        timeline_median_offsets[event_name] = [
            statistics.median(
                trace[event][source]
                - trace[TIMELINE_R_COPY_BEGIN][0]
                for trace in timeline_samples
            )
            for source in range(args.sources)
        ]
    timeline_overhead_samples = [
        enabled - disabled
        for enabled, disabled in zip(
            samples["rg_fused_timed"],
            samples["rg_fused_timeline_disabled"],
        )
    ]
    timeline_overhead_ratio_samples = [
        enabled / disabled - 1.0
        for enabled, disabled in zip(
            samples["rg_fused_timed"],
            samples["rg_fused_timeline_disabled"],
        )
    ]
    timeline_overhead_us = statistics.median(timeline_overhead_samples)
    timeline_overhead_ratio = statistics.median(
        timeline_overhead_ratio_samples
    )
    replay_reports = [
        item for item in (epoch_replay, graph_replay) if item is not None
    ]
    for replay_report in replay_reports:
        replay_average_us = replay_report["average_us"]
        replay_unhidden = max(
            0.0,
            min(1.0, (replay_average_us - g_us) / r_us),
        )
        replay_report["hidden_comm_ratio"] = 1.0 - replay_unhidden
        replay_report["unhidden_comm_ratio"] = replay_unhidden
        replay_report["speedup"] = serial_us / replay_average_us
        replay_report["overhead_vs_fused_ratio"] = (
            replay_average_us / fused_us - 1.0
        )
        replay_report["performance_pass"] = (
            replay_report["hidden_comm_ratio"] >= 0.80
            and replay_report["speedup"] >= 1.50
            and replay_report["overhead_vs_fused_ratio"] <= 0.02
        )
    replay_pass = (
        all(item["performance_pass"] for item in replay_reports)
        if replay_reports
        else None
    )
    if args.sources == 1 and args.tiles_per_source == 1:
        micro_pass = fused_us < serial_us and fused_us - independent_us <= 15.0
    elif args.sources == 1:
        micro_pass = abs(ready_tax_ratio) <= 0.05
        if args.tiles_per_source >= 8:
            micro_pass = micro_pass and abs(ready_tax_us) <= 1.0
    elif args.sources == 8 and args.tiles_per_source > 1:
        micro_pass = (
            hidden_comm_ratio >= 0.80
            and speedup >= 1.50
            and p95_speedup >= speedup - 0.05
        )
    elif args.sources == 2:
        micro_pass = fused_us <= serial_us * 0.90
    else:
        micro_pass = fused_us <= serial_us * 0.85
    analysis = {
        "dependency_tax_vs_independent_us": fused_us - independent_us,
        "dependency_tax_vs_independent_ratio": fused_us / independent_us - 1.0,
        "fused_saved_vs_two_kernel_serial_us": serial_us - fused_us,
        "fused_saved_vs_role_sum_us": hidden_us,
        "role_sum_saved_fraction": hidden_us / min(g_us, r_us),
        "fused_beats_serial": fused_us < serial_us,
        "speedup": speedup,
        "speedup_vs_two_kernel_serial_ratio": speedup_vs_serial,
        "theoretical_speedup": theoretical_speedup,
        "hidden_comm_ratio": hidden_comm_ratio,
        "unhidden_comm_ratio": unhidden_comm_ratio,
        "p95_speedup": p95_speedup,
        "p95_hidden_comm_ratio": p95_hidden_comm_ratio,
        "p95_unhidden_comm_ratio": p95_unhidden_comm_ratio,
        "pipeline_ideal_estimate_us": pipeline_ideal_us,
        "pipeline_over_ideal_estimate_us": fused_us - pipeline_ideal_us,
        "ready_tax_us": ready_tax_us,
        "ready_tax_ratio": ready_tax_ratio,
        "ready_tax_per_tile_us": ready_tax_us / args.tiles_per_source,
        "g_ready_disabled_us": g_ready_disabled_us,
        "ready_tax_paired": summarize(
            {"ready_tax": ready_tax_samples}
        )["ready_tax"],
        "timeline_disabled_us": fused_timeline_disabled_us,
        "timeline_overhead_us": timeline_overhead_us,
        "timeline_overhead_paired": summarize(
            {"timeline_overhead": timeline_overhead_samples}
        )["timeline_overhead"],
        "timeline_overhead_ratio": timeline_overhead_ratio,
        "all_copy_windows_overlap": all_copy_windows_overlap,
        "timeline_copy_windows": timeline_copy_windows,
        "timeline_pairs": timeline_pairs,
        "timeline_median_offsets": timeline_median_offsets,
        "replay_pass": replay_pass,
        "micro_pass": (
            replay_pass if replay_pass is not None else micro_pass
        )
        and abs(timeline_overhead_ratio) <= 0.05
        and all_copy_windows_overlap,
    }
    report = {
        "config": {
            **vars(args),
            "device": torch.cuda.get_device_name(device),
            "gfx": torch.cuda.get_device_properties(device).gcnArchName,
            "value_bytes": payload["value_bytes"],
            "scale_bytes": payload["scale_bytes"],
            "payload_bytes": payload["packed_src"].numel(),
            "g_work_tiles": work_tiles,
            "g_workers": 1,
            "r_workers": args.r_workers,
        },
        "correctness": correctness,
        "state": fused_state,
        "epoch_replay": epoch_replay,
        "graph_replay": graph_replay,
        "summary": summary,
        "analysis": analysis,
    }
    print("[SUMMARY_JSON] " + json.dumps(report, sort_keys=True), flush=True)
    print(
        f"[RESULT_{args.sources}_SOURCE_{args.tiles_per_source}_TILES] "
        f"g={g_us:.3f}us "
        f"g_ready_disabled={g_ready_disabled_us:.3f}us "
        f"g_ready={g_ready_us:.3f}us "
        f"ready_tax={ready_tax_ratio:.4f} "
        f"r={r_us:.3f}us "
        f"independent={independent_us:.3f}us "
        f"serial={serial_us:.3f}us "
        f"fused={fused_us:.3f}us "
        f"timeline_disabled={fused_timeline_disabled_us:.3f}us "
        f"timed={fused_timed_us:.3f}us "
        f"timeline_overhead={timeline_overhead_ratio:.4f} "
        f"dependency_tax={analysis['dependency_tax_vs_independent_us']:.3f}us "
        f"role_sum_saved={analysis['role_sum_saved_fraction']:.4f} "
        f"hidden_comm={hidden_comm_ratio:.4f} "
        f"unhidden_comm={unhidden_comm_ratio:.4f} "
        f"speedup={speedup:.4f}x "
        f"p95_speedup={p95_speedup:.4f}x "
        f"theoretical_speedup={theoretical_speedup:.4f}x "
        f"speedup_vs_serial={speedup_vs_serial:.4f} "
        f"over_pipeline_ideal={analysis['pipeline_over_ideal_estimate_us']:.3f}us "
        f"all_copy_windows_overlap={int(all_copy_windows_overlap)} "
        f"beats_serial={int(analysis['fused_beats_serial'])} "
        f"replay_pass={replay_pass} "
        f"pass={int(analysis['micro_pass'])}",
        flush=True,
    )


if __name__ == "__main__":
    main()
