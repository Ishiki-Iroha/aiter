# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Eight-rank prepared peer-pull R -> ready -> G pipeline benchmark."""

from __future__ import annotations

import argparse
import json
import os
import statistics

os.environ.setdefault("AITER_CUSTOM_AR_MAX_SIZE", str(1024**3))

import torch
import torch.distributed as dist

from aiter import dtypes
from aiter.dist.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    ensure_model_parallel_initialized,
    get_tp_group,
    init_distributed_environment,
    set_custom_all_reduce,
)
from aiter.ops.flydsl.kernels.mega_moe.gemm1 import gemm1_kernel
from aiter.ops.flydsl.kernels.mega_moe.quant import (
    per_1x32_mx_quant,
    per_1x32_mx_quant_fp8_slot_out,
    per_1x32_mx_quant_out,
)
from aiter.ops.flydsl.kernels.mega_moe.gr_overlap_proof import (
    STATE_ACTIVE_G,
    STATE_ACTIVE_R,
    STATE_COMPLETED_G,
    STATE_COMPLETED_R,
    STATE_GEMM_TILES,
    STATE_OVERLAP_SEEN,
    STATE_RELAY_PASSES,
    STATE_WORDS,
    prepared_gr_overlap_kernel,
    prepared_source_ready_publish_kernel,
    prepared_source_slot_acquire_kernel,
    prepared_source_slot_route_descriptors_kernel,
    prepared_source_slot_ready_publish_kernel,
    prepared_source_publish_kernel,
    prepared_source_workspace_layout,
)
from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4
from op_tests.flydsl_tests.bench_gr_dependency_micro import (
    make_outputs,
    make_weight,
    percentile,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dim", type=int, default=7168)
    parser.add_argument("--inter-dim", type=int, default=128)
    parser.add_argument("--tile-m", type=int, default=32)
    parser.add_argument("--tile-n", type=int, default=256)
    parser.add_argument("--tile-k", type=int, default=256)
    parser.add_argument("--tiles-per-source", type=int, default=8)
    parser.add_argument("--num-waves", type=int, default=4)
    parser.add_argument("--waves-per-eu", type=int, default=2)
    parser.add_argument("--r-workers", type=int, choices=(1, 2, 4, 8), default=2)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--producer-ready", action="store_true")
    parser.add_argument("--epoch-source-done", action="store_true")
    parser.add_argument("--epoch-replays", type=int, default=0)
    parser.add_argument("--graph-replays", type=int, default=0)
    parser.add_argument("--buffer-slots", type=int, choices=(1, 2), default=1)
    parser.add_argument("--skew-rank", type=int, default=-1)
    parser.add_argument("--skew-us", type=float, default=0.0)
    parser.add_argument("--real-quant-producer", action="store_true")
    parser.add_argument("--direct-quant-slot", action="store_true")
    parser.add_argument("--dynamic-quant-slot", action="store_true")
    parser.add_argument("--transport-route-metadata", action="store_true")
    parser.add_argument("--consume-route-descriptor-source0", action="store_true")
    parser.add_argument("--consume-route-descriptors-all", action="store_true")
    parser.add_argument("--generate-route-descriptors", action="store_true")
    parser.add_argument("--route-experts", type=int, default=8)
    parser.add_argument("--experts", type=int, default=384)
    parser.add_argument("--topk", type=int, default=6)
    args = parser.parse_args()
    if args.tile_m != 32 or args.tile_k != 256:
        parser.error("the proof requires --tile-m=32 and --tile-k=256")
    if args.model_dim % args.tile_k:
        parser.error("--tile-k must divide --model-dim")
    if 2 * args.inter_dim != args.tile_n:
        parser.error("the proof requires one N tile per M tile")
    if args.samples <= 0 or args.warmups < 0:
        parser.error("--samples must be positive and --warmups non-negative")
    if args.epoch_replays < 0 or args.graph_replays < 0:
        parser.error("replay counts must be non-negative")
    if (args.epoch_replays or args.graph_replays) and not (
        args.producer_ready and args.epoch_source_done
    ):
        parser.error(
            "replay requires --producer-ready and --epoch-source-done"
        )
    if (args.epoch_replays or args.graph_replays) and args.buffer_slots < 2:
        parser.error("queued epoch replay requires --buffer-slots=2")
    if args.skew_us < 0:
        parser.error("--skew-us must be non-negative")
    if args.skew_us and not 0 <= args.skew_rank < 8:
        parser.error("--skew-rank must select one of the eight ranks")
    if args.direct_quant_slot and not args.real_quant_producer:
        parser.error("--direct-quant-slot requires --real-quant-producer")
    if args.dynamic_quant_slot and not args.direct_quant_slot:
        parser.error("--dynamic-quant-slot requires --direct-quant-slot")
    if args.dynamic_quant_slot and args.buffer_slots < 2:
        parser.error("--dynamic-quant-slot requires --buffer-slots=2")
    if args.direct_quant_slot and args.epoch_replays:
        parser.error("direct quant currently supports graph replay, not eager replay")
    if args.direct_quant_slot and args.graph_replays and not args.dynamic_quant_slot:
        parser.error("graph replay requires --dynamic-quant-slot")
    if args.direct_quant_slot and args.skew_us and not args.dynamic_quant_slot:
        parser.error(
            "direct quant skew requires --dynamic-quant-slot"
        )
    if args.experts <= 0 or not 0 < args.topk <= args.experts:
        parser.error("--experts/--topk must describe a valid top-k")
    if (
        args.consume_route_descriptor_source0
        or args.consume_route_descriptors_all
    ) and not args.transport_route_metadata:
        parser.error(
            "route descriptor consume requires route metadata transport"
        )
    if args.generate_route_descriptors and not (
        args.consume_route_descriptors_all and args.dynamic_quant_slot
    ):
        parser.error(
            "--generate-route-descriptors requires all-source consume and dynamic slots"
        )
    if not 0 < args.route_experts <= args.experts:
        parser.error("--route-experts must be inside the global expert count")
    return args


def setup_distributed():
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    if world != 8:
        raise ValueError(f"this proof requires world size 8, got {world}")
    torch.cuda.set_device(local_rank)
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
    dist.all_reduce(
        torch.zeros(1, dtype=torch.int32, device=local_rank), group=group
    )
    torch.cuda.synchronize(local_rank)
    return rank, world, local_rank, torch.device("cuda", local_rank), group


def cleanup_distributed():
    if dist.is_initialized():
        destroy_model_parallel()
        destroy_distributed_environment()


def source_fields(args, source_rank, device):
    rows = args.tile_m * args.tiles_per_source
    row_bits = (
        (torch.arange(rows, dtype=torch.int32, device=device) + source_rank) % 8
        + 0x30
    ).to(torch.uint8)
    values = row_bits[:, None].expand(rows, args.model_dim).contiguous()
    scales = torch.full(
        (rows, args.model_dim // 32),
        127,
        dtype=torch.uint8,
        device=device,
    )
    return values, scales


def make_routed_weight(args, device, expert_count):
    if expert_count == 1:
        return make_weight(args, device)
    nibble = (
        torch.arange(expert_count, dtype=torch.uint8, device=device) % 6 + 1
    )
    packed = nibble | (nibble << 4)
    weight_bytes = packed[:, None, None].expand(
        expert_count, 2 * args.inter_dim, args.model_dim // 2
    ).contiguous()
    weight = shuffle_weight_a16w4(
        weight_bytes.view(dtypes.fp4x2), 16, True
    ).contiguous()
    weight_scale = torch.full(
        (expert_count * 2 * args.inter_dim, args.model_dim // 32),
        127,
        dtype=torch.uint8,
        device=device,
    )
    weight_scale = shuffle_scale_a16w4(
        weight_scale, expert_count, True
    ).contiguous()
    return weight, weight_scale


def make_rank_payload(args, rank, world, device, group):
    source_order = [(rank + slot) % world for slot in range(world)]
    source_rows = args.tile_m * args.tiles_per_source
    local_hidden = None
    if args.real_quant_producer:
        row = torch.arange(source_rows, dtype=torch.int32, device=device)[:, None]
        col = torch.arange(args.model_dim, dtype=torch.int32, device=device)[None, :]
        local_hidden = (
            ((row * 17 + col * 13 + rank * 19) % 257 - 128)
            .to(torch.bfloat16)
            .div_(64)
            .contiguous()
        )
        local_q_ref, local_scale_ref = per_1x32_mx_quant(
            local_hidden, quant_mode="fp8"
        )
        gathered_values = torch.empty(
            world * local_q_ref.numel(), dtype=torch.uint8, device=device
        )
        gathered_scales = torch.empty(
            world * local_scale_ref.numel(), dtype=torch.uint8, device=device
        )
        dist.all_gather_into_tensor(
            gathered_values, local_q_ref.view(torch.uint8).reshape(-1), group=group
        )
        dist.all_gather_into_tensor(
            gathered_scales, local_scale_ref.reshape(-1), group=group
        )
        gathered_values = gathered_values.view(
            world, source_rows, args.model_dim
        )
        gathered_scales = gathered_scales.view(
            world, source_rows, args.model_dim // 32
        )
        values = torch.cat(
            [gathered_values[source] for source in source_order], dim=0
        )
        scales = torch.cat(
            [gathered_scales[source] for source in source_order], dim=0
        )
        local_values_2d = local_q_ref.view(torch.uint8)
        local_scales_2d = local_scale_ref
    else:
        fields = [source_fields(args, source, device) for source in source_order]
        values = torch.cat([field[0] for field in fields], dim=0)
        scales = torch.cat([field[1] for field in fields], dim=0)
        local_values_2d, local_scales_2d = source_fields(args, rank, device)

    local_route_ids = torch.empty(0, dtype=torch.int32, device=device)
    local_route_weights = torch.empty(0, dtype=torch.float32, device=device)
    local_route = torch.empty(0, dtype=torch.uint8, device=device)
    routes = torch.empty(0, dtype=torch.uint8, device=device)
    route_tile_experts = torch.zeros(
        world * args.tiles_per_source, dtype=torch.int32, device=device
    )
    descriptor_nbytes = 0
    if args.transport_route_metadata:
        token = torch.arange(source_rows, dtype=torch.int32, device=device)[:, None]
        slot = torch.arange(args.topk, dtype=torch.int32, device=device)[None, :]
        local_route_ids = (
            (token * 17 + slot * 29 + rank * 37) % args.experts
        ).contiguous()
        raw_weights = torch.arange(
            1, args.topk + 1, dtype=torch.float32, device=device
        )[None, :].expand(source_rows, -1)
        local_route_weights = (
            raw_weights / raw_weights.sum(dim=1, keepdim=True)
        ).contiguous()
        gathered_ids = torch.empty(
            world * local_route_ids.numel(), dtype=torch.int32, device=device
        )
        gathered_weights = torch.empty(
            world * local_route_weights.numel(), dtype=torch.float32, device=device
        )
        dist.all_gather_into_tensor(
            gathered_ids, local_route_ids.reshape(-1), group=group
        )
        dist.all_gather_into_tensor(
            gathered_weights, local_route_weights.reshape(-1), group=group
        )
        gathered_ids = gathered_ids.view(world, source_rows, args.topk)
        gathered_weights = gathered_weights.view(world, source_rows, args.topk)
        route_packets = []
        local_tile_rows = (
            torch.arange(
                args.tiles_per_source, dtype=torch.int32, device=device
            )
            * args.tile_m
        )
        tile_token = (
            torch.arange(
                args.tiles_per_source, dtype=torch.int64, device=device
            )
            * args.tile_m
        )
        consume_descriptors = (
            args.consume_route_descriptor_source0
            or args.consume_route_descriptors_all
        )
        descriptor_nbytes = args.tiles_per_source * 8 if consume_descriptors else 0
        tile_experts_by_source = []
        for source in source_order:
            fields = []
            tile_experts = (
                gathered_ids[source, tile_token, 0] % args.route_experts
                if args.generate_route_descriptors
                else torch.zeros(
                    args.tiles_per_source, dtype=torch.int32, device=device
                )
            ).to(torch.int32).contiguous()
            tile_experts_by_source.append(tile_experts)
            if consume_descriptors:
                descriptor_bytes = (
                    torch.cat((local_tile_rows, tile_experts))
                    .view(torch.uint8)
                    .reshape(-1)
                )
                fields.append(descriptor_bytes)
            fields.extend(
                (
                    gathered_ids[source].view(torch.uint8).reshape(-1),
                    gathered_weights[source].view(torch.uint8).reshape(-1),
                )
            )
            route_packets.append(
                torch.cat(fields)
            )
        route_tile_experts = torch.cat(tile_experts_by_source).contiguous()
        routes = torch.cat(route_packets).contiguous()
        local_fields = []
        if consume_descriptors:
            local_tile_experts = (
                local_route_ids[tile_token, 0] % args.route_experts
                if args.generate_route_descriptors
                else torch.zeros(
                    args.tiles_per_source, dtype=torch.int32, device=device
                )
            ).to(torch.int32).contiguous()
            local_descriptor_bytes = (
                torch.cat((local_tile_rows, local_tile_experts))
                .view(torch.uint8)
                .reshape(-1)
            )
            local_fields.append(local_descriptor_bytes)
        local_fields.extend(
            (
                local_route_ids.view(torch.uint8).reshape(-1),
                local_route_weights.view(torch.uint8).reshape(-1),
            )
        )
        local_route = torch.cat(local_fields).contiguous()

    packed_src = torch.cat(
        (values.view(-1), scales.view(-1), routes)
    ).contiguous()
    packed_dst = torch.empty_like(packed_src)

    rows = values.shape[0]
    value_bytes = values.numel()
    scale_bytes = scales.numel()
    route_offset = value_bytes + scale_bytes
    x_src = packed_src[:value_bytes].view(rows, args.model_dim).view(
        torch.float8_e4m3fn
    )
    scale_src = packed_src[value_bytes:route_offset].view(
        rows, args.model_dim // 32
    )
    x_dst = packed_dst[:value_bytes].view(rows, args.model_dim).view(
        torch.float8_e4m3fn
    )
    scale_dst = packed_dst[value_bytes:route_offset].view(
        rows, args.model_dim // 32
    )

    local_values = local_values_2d.reshape(-1)
    local_scales = local_scales_2d.reshape(-1)
    local_scale_end = local_values.numel() + local_scales.numel()
    local_source = torch.cat(
        (local_values, local_scales, local_route)
    ).contiguous()
    local_q_out = local_source[: local_values.numel()].view(
        local_values_2d.shape
    ).view(torch.float8_e4m3fn)
    local_scale_out = local_source[local_values.numel() : local_scale_end].view(
        local_scales_2d.shape
    )
    source_layout = prepared_source_workspace_layout(
        local_source.numel(),
        consumer_count=world if args.buffer_slots > 1 else 0,
        slot_count=args.buffer_slots,
    )
    local_workspace = torch.empty(
        source_layout["total_bytes"], dtype=torch.uint8, device=device
    )
    local_workspace.zero_()
    local_workspace[: local_source.numel()].copy_(local_source)
    for slot_index in range(args.buffer_slots):
        slot_base = slot_index * source_layout["slot_stride"]
        local_workspace[
            slot_base + local_scale_end : slot_base + local_source.numel()
        ].copy_(local_route)
    slot_q_out = local_workspace[: local_values.numel()].view(
        local_values_2d.shape
    ).view(torch.float8_e4m3fn)
    slot_scale_out = local_workspace[
        local_values.numel() : local_scale_end
    ].view(local_scales_2d.shape)
    workspace_words = local_workspace.view(torch.int32)
    producer_ready = torch.as_strided(
        workspace_words,
        (args.buffer_slots,),
        (source_layout["slot_stride"] // 4,),
        storage_offset=source_layout["ready_offset"] // 4,
    )
    consumer_done = torch.as_strided(
        workspace_words,
        (args.buffer_slots, world if args.buffer_slots > 1 else 0),
        (source_layout["slot_stride"] // 4, 1),
        storage_offset=source_layout["consumer_done_offset"] // 4,
    )
    return {
        "packed_src": packed_src,
        "packed_dst": packed_dst,
        "local_workspace": local_workspace,
        "local_source": local_source,
        "local_hidden": local_hidden,
        "local_q_out": local_q_out,
        "local_scale_out": local_scale_out,
        "local_route": local_route,
        "local_route_ids": local_route_ids,
        "local_route_weights": local_route_weights,
        "local_route_offset": local_scale_end,
        "slot_q_out": slot_q_out,
        "slot_scale_out": slot_scale_out,
        "producer_ready": producer_ready,
        "consumer_done": consumer_done,
        "producer_ready_offset": source_layout["ready_offset"],
        "producer_consumer_done_offset": source_layout[
            "consumer_done_offset"
        ],
        "producer_slot_stride": source_layout["slot_stride"],
        "x_src": x_src,
        "scale_src": scale_src,
        "x_dst": x_dst,
        "scale_dst": scale_dst,
        "value_bytes": value_bytes,
        "scale_bytes": scale_bytes,
        "route_offset": route_offset,
        "route_bytes": routes.numel(),
        "metadata_bytes_per_source": local_route.numel(),
        "descriptor_nbytes": descriptor_nbytes,
        "route_tile_experts": route_tile_experts,
        "source_order": source_order,
    }


def median_summary(values):
    return {
        "median_us": statistics.median(values),
        "p95_us": percentile(values, 0.95),
        "min_us": min(values),
        "max_us": max(values),
    }


def main():
    args = parse_args()
    rank, world, local_rank, device, group = setup_distributed()
    try:
        args.sources = world
        payload = make_rank_payload(args, rank, world, device, group)
        rows = args.tile_m * args.tiles_per_source * world
        work_tiles = args.tiles_per_source * world
        weight_experts = args.route_experts if args.generate_route_descriptors else 1
        weight, weight_scale = make_routed_weight(
            args, device, weight_experts
        )
        native_tile_row_base = (
            torch.arange(work_tiles, dtype=torch.int32, device=device)
            * args.tile_m
        )
        tile_row_base = native_tile_row_base.clone()
        native_expert_ids = (
            payload["route_tile_experts"].clone()
            if args.generate_route_descriptors
            else torch.zeros(work_tiles, dtype=torch.int32, device=device)
        )
        expert_ids = native_expert_ids.clone()
        ready = torch.zeros(world, dtype=torch.int32, device=device)
        source_done = torch.zeros(
            world * (args.r_workers if args.epoch_source_done else 1),
            dtype=torch.int32,
            device=device,
        )
        state = torch.zeros(STATE_WORDS, dtype=torch.int32, device=device)
        epoch_value = torch.zeros(1, dtype=torch.int32, device=device)
        native_out, native_scale = make_outputs(args, device)
        work_out, work_scale = make_outputs(args, device)

        communicator = get_tp_group().device_communicator
        ca_comm = communicator.ca_comm if communicator is not None else None
        if ca_comm is None or ca_comm.disabled:
            raise RuntimeError("the custom-AR IPC communicator is unavailable")
        ca_comm.register_input_buffer(payload["local_workspace"])
        peer_rank_data = ca_comm.get_registered_input_buffer_rank_data(
            payload["local_workspace"]
        )
        dist.barrier(group=group)

        common = {
            "model_dim": args.model_dim,
            "inter_dim": args.inter_dim,
            "sort_block_m": args.tile_m,
            "tile_n": args.tile_n,
            "tile_k": args.tile_k,
            "num_waves": args.num_waves,
            "waves_per_eu_hint": args.waves_per_eu,
            "relay_repeats": 1,
            "source_count": world,
            "sequential_sources": True,
            "relay_value_nbytes": payload["value_bytes"],
            "relay_scale_nbytes": payload["scale_bytes"],
            "relay_peer_rank_data": peer_rank_data,
            "peer_rank_offset": rank,
            "epoch_source_done": args.epoch_source_done,
            "peer_ready_offset": (
                payload["producer_ready_offset"]
                if args.producer_ready
                else None
            ),
            "peer_slot_count": args.buffer_slots,
            "peer_slot_stride": payload["producer_slot_stride"],
            "peer_consumer_done_offset": (
                payload["producer_consumer_done_offset"]
                if args.buffer_slots > 1
                else None
            ),
            "relay_descriptor_sources": (
                world
                if args.consume_route_descriptors_all
                else (1 if args.consume_route_descriptor_source0 else 0)
            ),
            "relay_metadata_offset": payload["route_offset"],
            "relay_metadata_bytes_per_source": payload[
                "metadata_bytes_per_source"
            ],
            "relay_descriptor_tiles_per_source": args.tiles_per_source,
        }
        producer_stream = torch.cuda.Stream(device=device)
        producer_delay_ticks = (
            int(round(args.skew_us * 100.0))
            if rank == args.skew_rank
            else 0
        )

        def launch(
            *,
            x,
            scale_x,
            g_workers,
            r_workers,
            wait,
            publish,
            epoch=1,
            epoch_tensor=None,
            runtime_wait=True,
            consume_descriptors=False,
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
                payload["packed_src"],
                payload["packed_dst"],
                state,
                ready,
                rows,
                torch.cuda.current_stream(device),
                g_workers=g_workers,
                r_workers=r_workers,
                relay_stride=1 if r_workers > 1 else 2,
                wait_ready=wait,
                publish_ready=publish,
                source_done=source_done,
                epoch=epoch,
                epoch_tensor=epoch_tensor,
                enable_wait=runtime_wait,
                enable_relay_descriptors=consume_descriptors,
                **common,
            )

        def g_only():
            launch(
                x=payload["x_src"],
                scale_x=payload["scale_src"],
                g_workers=1,
                r_workers=0,
                wait=False,
                publish=False,
            )

        def r_only():
            launch(
                x=payload["x_dst"],
                scale_x=payload["scale_dst"],
                g_workers=0,
                r_workers=args.r_workers,
                wait=True,
                publish=True,
            )

        def g_wait_dst():
            launch(
                x=payload["x_dst"],
                scale_x=payload["scale_dst"],
                g_workers=1,
                r_workers=0,
                wait=True,
                publish=True,
                consume_descriptors=(
                    args.consume_route_descriptor_source0
                    or args.consume_route_descriptors_all
                ),
            )

        def fused_rg(epoch=1, epoch_tensor=None, *, runtime_wait=True):
            launch(
                x=payload["x_dst"],
                scale_x=payload["scale_dst"],
                g_workers=1,
                r_workers=args.r_workers,
                wait=True,
                publish=True,
                epoch=epoch,
                epoch_tensor=epoch_tensor,
                runtime_wait=runtime_wait,
                consume_descriptors=(
                    (
                        args.consume_route_descriptor_source0
                        or args.consume_route_descriptors_all
                    )
                    and runtime_wait
                ),
            )

        def publish_local_source(
            epoch=1, *, epoch_tensor=None, wait_current=True
        ):
            if wait_current:
                current_stream = torch.cuda.current_stream(device)
                producer_stream.wait_stream(current_stream)
            use_dynamic_slot = (
                args.dynamic_quant_slot and epoch_tensor is not None
            )
            if use_dynamic_slot:
                prepared_source_slot_acquire_kernel(
                    payload["local_workspace"],
                    consumer_count=world,
                    slot_count=args.buffer_slots,
                    slot_stride=payload["producer_slot_stride"],
                    consumer_done_offset=payload[
                        "producer_consumer_done_offset"
                    ],
                    epoch_tensor=epoch_tensor,
                    delay_ticks=producer_delay_ticks,
                    stream=producer_stream,
                )
                per_1x32_mx_quant_fp8_slot_out(
                    payload["local_hidden"],
                    payload["local_workspace"],
                    epoch_tensor,
                    slot_count=args.buffer_slots,
                    slot_stride=payload["producer_slot_stride"],
                    scale_offset=payload["local_q_out"].numel(),
                    stream=producer_stream,
                )
                if args.generate_route_descriptors:
                    prepared_source_slot_route_descriptors_kernel(
                        payload["local_route_ids"],
                        payload["local_workspace"],
                        slot_count=args.buffer_slots,
                        slot_stride=payload["producer_slot_stride"],
                        metadata_offset=payload["local_route_offset"],
                        tiles_per_source=args.tiles_per_source,
                        tile_m=args.tile_m,
                        topk=args.topk,
                        expert_count=args.route_experts,
                        epoch_tensor=epoch_tensor,
                        stream=producer_stream,
                    )
                prepared_source_slot_ready_publish_kernel(
                    payload["local_workspace"],
                    slot_count=args.buffer_slots,
                    slot_stride=payload["producer_slot_stride"],
                    ready_offset=payload["producer_ready_offset"],
                    epoch_tensor=epoch_tensor,
                    stream=producer_stream,
                )
            elif args.real_quant_producer:
                per_1x32_mx_quant_out(
                    payload["local_hidden"],
                    (
                        payload["slot_q_out"]
                        if args.direct_quant_slot
                        else payload["local_q_out"]
                    ),
                    (
                        payload["slot_scale_out"]
                        if args.direct_quant_slot
                        else payload["local_scale_out"]
                    ),
                    quant_mode="fp8",
                    stream=producer_stream,
                )
                if args.generate_route_descriptors:
                    prepared_source_slot_route_descriptors_kernel(
                        payload["local_route_ids"],
                        payload["local_workspace"],
                        slot_count=args.buffer_slots,
                        slot_stride=payload["producer_slot_stride"],
                        metadata_offset=payload["local_route_offset"],
                        tiles_per_source=args.tiles_per_source,
                        tile_m=args.tile_m,
                        topk=args.topk,
                        expert_count=args.route_experts,
                        epoch=epoch,
                        stream=producer_stream,
                    )
            if use_dynamic_slot:
                pass
            elif args.direct_quant_slot:
                prepared_source_ready_publish_kernel(
                    payload["local_workspace"],
                    ready_offset=payload["producer_ready_offset"],
                    epoch=epoch,
                    stream=producer_stream,
                )
            else:
                prepared_source_publish_kernel(
                    payload["local_source"],
                    payload["local_workspace"],
                    epoch=epoch,
                    consumer_count=(world if args.buffer_slots > 1 else 0),
                    slot_count=args.buffer_slots,
                    epoch_tensor=epoch_tensor,
                    delay_ticks=producer_delay_ticks,
                    stream=producer_stream,
                )
            done = torch.cuda.Event()
            done.record(producer_stream)
            return done

        def communication():
            if args.producer_ready:
                producer_done = publish_local_source()
                r_only()
                torch.cuda.current_stream(device).wait_event(producer_done)
            else:
                r_only()

        def serial():
            communication()
            g_wait_dst()

        def fused(
            epoch=1, *, epoch_tensor=None, producer_wait_current=True
        ):
            if args.producer_ready:
                producer_done = publish_local_source(
                    epoch,
                    epoch_tensor=epoch_tensor,
                    wait_current=producer_wait_current,
                )
                fused_rg(epoch, epoch_tensor)
                torch.cuda.current_stream(device).wait_event(producer_done)
            else:
                fused_rg(epoch, epoch_tensor)

        def reset():
            payload["packed_dst"].fill_(0xFF)
            if args.producer_ready:
                payload["local_workspace"].fill_(0xFF)
                for slot_index in range(args.buffer_slots):
                    slot_base = slot_index * payload["producer_slot_stride"]
                    payload["local_workspace"][
                        slot_base
                        + payload["local_route_offset"]
                        + (
                            payload["descriptor_nbytes"]
                            if args.generate_route_descriptors
                            else 0
                        ) :
                        slot_base + payload["local_source"].numel()
                    ].copy_(
                        payload["local_route"][
                            payload["descriptor_nbytes"]
                            if args.generate_route_descriptors
                            else 0 :
                        ]
                    )
                payload["producer_ready"].zero_()
                payload["consumer_done"].zero_()
            ready.zero_()
            source_done.zero_()
            state.zero_()

        def rank_barrier():
            torch.cuda.synchronize(device)
            dist.barrier(group=group)
            torch.cuda.synchronize(device)

        def measure(fn):
            reset()
            rank_barrier()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            end.synchronize()
            elapsed = start.elapsed_time(end) * 1000.0
            rank_barrier()
            return elapsed

        if args.producer_ready:
            reset()
            if args.direct_quant_slot:
                per_1x32_mx_quant_out(
                    payload["local_hidden"],
                    payload["slot_q_out"],
                    payload["slot_scale_out"],
                    quant_mode="fp8",
                    stream=producer_stream,
                )
                if args.generate_route_descriptors:
                    prepared_source_slot_route_descriptors_kernel(
                        payload["local_route_ids"],
                        payload["local_workspace"],
                        slot_count=args.buffer_slots,
                        slot_stride=payload["producer_slot_stride"],
                        metadata_offset=payload["local_route_offset"],
                        tiles_per_source=args.tiles_per_source,
                        tile_m=args.tile_m,
                        topk=args.topk,
                        expert_count=args.route_experts,
                        epoch=1,
                        stream=producer_stream,
                    )
                prepared_source_ready_publish_kernel(
                    payload["local_workspace"],
                    ready_offset=payload["producer_ready_offset"],
                    epoch=1,
                    stream=producer_stream,
                )
            else:
                prepared_source_publish_kernel(
                    payload["local_source"],
                    payload["local_workspace"],
                    epoch=1,
                    consumer_count=(world if args.buffer_slots > 1 else 0),
                    slot_count=args.buffer_slots,
                    delay_ticks=producer_delay_ticks,
                    stream=producer_stream,
                )
            producer_stream.synchronize()
            rank_barrier()

        gemm1_kernel(
            native_out,
            payload["x_src"],
            weight,
            payload["scale_src"],
            weight_scale,
            native_tile_row_base,
            native_expert_ids,
            native_scale,
            rows,
            torch.cuda.current_stream(device),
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
        rank_barrier()

        communication_name = "pr" if args.producer_ready else "r"
        modes = (
            ("g", g_only),
            (communication_name, communication),
            ("serial", serial),
            ("fused", fused),
        )
        for _ in range(args.warmups):
            for _, fn in modes:
                measure(fn)

        samples = {name: [] for name, _ in modes}
        for _ in range(args.samples):
            for name, fn in modes:
                samples[name].append(measure(fn))

        reset()
        rank_barrier()
        if args.consume_route_descriptors_all:
            work_index = torch.arange(
                work_tiles, dtype=torch.int32, device=device
            )
            source_index = work_index // args.tiles_per_source
            local_tile = work_index % args.tiles_per_source
            tile_row_base.copy_(
                ((source_index + 1) % world)
                * (args.tiles_per_source * args.tile_m)
                + local_tile * args.tile_m
            )
            if args.generate_route_descriptors:
                expert_ids.copy_(
                    (native_expert_ids + 1) % args.route_experts
                )
        elif args.consume_route_descriptor_source0:
            tile_row_base[: args.tiles_per_source].add_(
                (world - 1) * args.tile_m * args.tiles_per_source
            )
        fused()
        torch.cuda.synchronize(device)
        expected_state = {
            "active_g": int(state[STATE_ACTIVE_G].item()),
            "active_r": int(state[STATE_ACTIVE_R].item()),
            "completed_g_mismatch": abs(
                int(state[STATE_COMPLETED_G].item()) - 1
            ),
            "completed_r_mismatch": abs(
                int(state[STATE_COMPLETED_R].item()) - args.r_workers
            ),
            "gemm_tiles_mismatch": abs(
                int(state[STATE_GEMM_TILES].item()) - work_tiles
            ),
            "relay_passes_mismatch": abs(
                int(state[STATE_RELAY_PASSES].item()) - world
            ),
            "overlap_not_seen": int(state[STATE_OVERLAP_SEEN].item() == 0),
            "ready_mismatches": int((ready != 1).sum().item()),
            "source_done_mismatches": int(
                (
                    source_done
                    != (1 if args.epoch_source_done else args.r_workers)
                )
                .sum()
                .item()
            ),
            "value_dst_byte_mismatches": int(
                (
                    payload["packed_dst"][: payload["value_bytes"]]
                    != payload["packed_src"][: payload["value_bytes"]]
                )
                .sum()
                .item()
            ),
            "scale_dst_byte_mismatches": int(
                (
                    payload["packed_dst"][
                        payload["value_bytes"] : payload["route_offset"]
                    ]
                    != payload["packed_src"][
                        payload["value_bytes"] : payload["route_offset"]
                    ]
                )
                .sum()
                .item()
            ),
            "route_dst_byte_mismatches": int(
                (
                    payload["packed_dst"][payload["route_offset"] :]
                    != payload["packed_src"][payload["route_offset"] :]
                )
                .sum()
                .item()
            ),
            "output_byte_mismatches": int(
                (work_out.view(torch.uint8) != native_out.view(torch.uint8))
                .sum()
                .item()
            ),
            "output_scale_byte_mismatches": int(
                (work_scale != native_scale).sum().item()
            ),
            "producer_payload_byte_mismatches": (
                int(
                    (
                        payload["local_workspace"][
                            : payload["producer_ready_offset"]
                        ]
                        != payload["local_source"]
                    )
                    .sum()
                    .item()
                )
                if args.producer_ready
                else 0
            ),
            "producer_ready_mismatches": (
                int(
                    (
                        payload["producer_ready"]
                        != torch.tensor(
                            [1] + [0] * (args.buffer_slots - 1),
                            dtype=torch.int32,
                            device=device,
                        )
                    )
                    .sum()
                    .item()
                )
                if args.producer_ready
                else 0
            ),
            "consumer_done_mismatches": (
                int(
                    (
                        payload["consumer_done"]
                        != torch.tensor(
                            [[1] * world]
                            + [[0] * world] * (args.buffer_slots - 1),
                            dtype=torch.int32,
                            device=device,
                        )
                    )
                    .sum()
                    .item()
                )
                if args.buffer_slots > 1
                else 0
            ),
        }

        epoch_replay = None
        if args.epoch_replays:
            reset()
            rank_barrier()
            replay_start = torch.cuda.Event(enable_timing=True)
            replay_end = torch.cuda.Event(enable_timing=True)
            replay_start.record()
            producer_stream.wait_stream(torch.cuda.current_stream(device))
            for replay_epoch in range(1, args.epoch_replays + 1):
                fused(replay_epoch, producer_wait_current=False)
            replay_end.record()
            replay_end.synchronize()
            replay_us = replay_start.elapsed_time(replay_end) * 1000.0
            replay_rank_max = torch.tensor(
                [replay_us], dtype=torch.float64, device=device
            )
            dist.all_reduce(
                replay_rank_max, op=dist.ReduceOp.MAX, group=group
            )
            replay_epoch = args.epoch_replays
            replay_slot = (replay_epoch - 1) % args.buffer_slots
            expected_slot_epochs = []
            for slot in range(args.buffer_slots):
                if replay_epoch <= slot:
                    expected_slot_epochs.append(0)
                else:
                    expected_slot_epochs.append(
                        replay_epoch
                        - ((replay_epoch - 1 - slot) % args.buffer_slots)
                    )
            expected_slot_epochs_tensor = torch.tensor(
                expected_slot_epochs, dtype=torch.int32, device=device
            )
            expected_state.update(
                {
                    "replay_active_g": int(state[STATE_ACTIVE_G].item()),
                    "replay_active_r": int(state[STATE_ACTIVE_R].item()),
                    "replay_completed_g_mismatch": abs(
                        int(state[STATE_COMPLETED_G].item()) - replay_epoch
                    ),
                    "replay_completed_r_mismatch": abs(
                        int(state[STATE_COMPLETED_R].item())
                        - replay_epoch * args.r_workers
                    ),
                    "replay_gemm_tiles_mismatch": abs(
                        int(state[STATE_GEMM_TILES].item())
                        - replay_epoch * work_tiles
                    ),
                    "replay_relay_passes_mismatch": abs(
                        int(state[STATE_RELAY_PASSES].item())
                        - replay_epoch * world
                    ),
                    "replay_overlap_not_seen": int(
                        state[STATE_OVERLAP_SEEN].item() == 0
                    ),
                    "replay_ready_mismatches": int(
                        (ready != replay_epoch).sum().item()
                    ),
                    "replay_source_done_mismatches": int(
                        (source_done != replay_epoch).sum().item()
                    ),
                    "replay_producer_ready_mismatches": int(
                        (
                            payload["producer_ready"]
                            != expected_slot_epochs_tensor
                        )
                        .sum()
                        .item()
                    ),
                    "replay_consumer_done_mismatches": int(
                        (
                            payload["consumer_done"]
                            != expected_slot_epochs_tensor[:, None]
                        )
                        .sum()
                        .item()
                    ),
                    "replay_producer_payload_byte_mismatches": int(
                        (
                            payload["local_workspace"].narrow(
                                0,
                                replay_slot
                                * payload["producer_slot_stride"],
                                payload["producer_ready_offset"],
                            )
                            != payload["local_source"]
                        )
                        .sum()
                        .item()
                    ),
                    "replay_value_dst_byte_mismatches": int(
                        (
                            payload["packed_dst"]
                            != payload["packed_src"]
                        )
                        .sum()
                        .item()
                    ),
                    "replay_output_byte_mismatches": int(
                        (
                            work_out.view(torch.uint8)
                            != native_out.view(torch.uint8)
                        )
                        .sum()
                        .item()
                    ),
                    "replay_output_scale_byte_mismatches": int(
                        (work_scale != native_scale).sum().item()
                    ),
                }
            )
            epoch_replay = {
                "replays": replay_epoch,
                "rank_max_total_ms": replay_rank_max.item() / 1000.0,
                "rank_max_average_us": replay_rank_max.item() / replay_epoch,
            }

        graph_replay = None
        if args.graph_replays:
            reset()
            epoch_value.fill_(1)
            if args.dynamic_quant_slot:
                publish_local_source(epoch_tensor=epoch_value)
            else:
                producer_stream.wait_stream(torch.cuda.current_stream(device))
                prepared_source_publish_kernel(
                    payload["local_source"],
                    payload["local_workspace"],
                    epoch=1,
                    consumer_count=world,
                    slot_count=args.buffer_slots,
                    epoch_tensor=epoch_value,
                    delay_ticks=producer_delay_ticks,
                    stream=producer_stream,
                )
            producer_stream.synchronize()
            rank_barrier()
            fused_rg(epoch_tensor=epoch_value, runtime_wait=False)
            torch.cuda.synchronize(device)

            reset()
            epoch_value.zero_()
            rank_barrier()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                epoch_value.add_(1)
                fused(epoch_tensor=epoch_value)
            rank_barrier()

            graph_start = torch.cuda.Event(enable_timing=True)
            graph_end = torch.cuda.Event(enable_timing=True)
            graph_start.record()
            for _ in range(args.graph_replays):
                graph.replay()
            graph_end.record()
            graph_end.synchronize()
            graph_us = graph_start.elapsed_time(graph_end) * 1000.0
            graph_rank_max = torch.tensor(
                [graph_us], dtype=torch.float64, device=device
            )
            dist.all_reduce(
                graph_rank_max, op=dist.ReduceOp.MAX, group=group
            )

            graph_epoch = args.graph_replays
            graph_slot = (graph_epoch - 1) % args.buffer_slots
            graph_slot_epochs = []
            for slot in range(args.buffer_slots):
                if graph_epoch <= slot:
                    graph_slot_epochs.append(0)
                else:
                    graph_slot_epochs.append(
                        graph_epoch
                        - ((graph_epoch - 1 - slot) % args.buffer_slots)
                    )
            graph_slot_epochs_tensor = torch.tensor(
                graph_slot_epochs, dtype=torch.int32, device=device
            )
            expected_state.update(
                {
                    "graph_epoch_mismatch": abs(
                        int(epoch_value.item()) - graph_epoch
                    ),
                    "graph_active_g": int(state[STATE_ACTIVE_G].item()),
                    "graph_active_r": int(state[STATE_ACTIVE_R].item()),
                    "graph_completed_g_mismatch": abs(
                        int(state[STATE_COMPLETED_G].item()) - graph_epoch
                    ),
                    "graph_completed_r_mismatch": abs(
                        int(state[STATE_COMPLETED_R].item())
                        - graph_epoch * args.r_workers
                    ),
                    "graph_gemm_tiles_mismatch": abs(
                        int(state[STATE_GEMM_TILES].item())
                        - graph_epoch * work_tiles
                    ),
                    "graph_relay_passes_mismatch": abs(
                        int(state[STATE_RELAY_PASSES].item())
                        - graph_epoch * world
                    ),
                    "graph_overlap_not_seen": int(
                        state[STATE_OVERLAP_SEEN].item() == 0
                    ),
                    "graph_ready_mismatches": int(
                        (ready != graph_epoch).sum().item()
                    ),
                    "graph_source_done_mismatches": int(
                        (source_done != graph_epoch).sum().item()
                    ),
                    "graph_producer_ready_mismatches": int(
                        (
                            payload["producer_ready"]
                            != graph_slot_epochs_tensor
                        )
                        .sum()
                        .item()
                    ),
                    "graph_consumer_done_mismatches": int(
                        (
                            payload["consumer_done"]
                            != graph_slot_epochs_tensor[:, None]
                        )
                        .sum()
                        .item()
                    ),
                    "graph_producer_payload_byte_mismatches": int(
                        (
                            payload["local_workspace"].narrow(
                                0,
                                graph_slot
                                * payload["producer_slot_stride"],
                                payload["producer_ready_offset"],
                            )
                            != payload["local_source"]
                        )
                        .sum()
                        .item()
                    ),
                    "graph_value_dst_byte_mismatches": int(
                        (
                            payload["packed_dst"]
                            != payload["packed_src"]
                        )
                        .sum()
                        .item()
                    ),
                    "graph_output_byte_mismatches": int(
                        (
                            work_out.view(torch.uint8)
                            != native_out.view(torch.uint8)
                        )
                        .sum()
                        .item()
                    ),
                    "graph_output_scale_byte_mismatches": int(
                        (work_scale != native_scale).sum().item()
                    ),
                }
            )
            graph_replay = {
                "replays": graph_epoch,
                "rank_max_total_ms": graph_rank_max.item() / 1000.0,
                "rank_max_average_us": graph_rank_max.item() / graph_epoch,
            }
        correctness_tensor = torch.tensor(
            list(expected_state.values()), dtype=torch.int64, device=device
        )
        dist.all_reduce(correctness_tensor, op=dist.ReduceOp.SUM, group=group)
        correctness = dict(
            zip(expected_state, correctness_tensor.cpu().tolist(), strict=True)
        )

        local_samples = torch.tensor(
            [samples[name] for name, _ in modes],
            dtype=torch.float64,
            device=device,
        )
        gathered = [torch.empty_like(local_samples) for _ in range(world)]
        dist.all_gather(gathered, local_samples, group=group)

        if rank == 0:
            all_rank_samples = torch.stack(gathered).cpu()
            rank_summaries = []
            for source_rank in range(world):
                medians = {
                    name: statistics.median(
                        all_rank_samples[source_rank, index].tolist()
                    )
                    for index, (name, _) in enumerate(modes)
                }
                hidden = 1.0 - max(
                    0.0,
                    min(
                        1.0,
                        (medians["fused"] - medians["g"])
                        / medians[communication_name],
                    ),
                )
                rank_summaries.append(
                    {
                        "rank": source_rank,
                        **{f"{name}_median_us": value for name, value in medians.items()},
                        "hidden_comm_ratio": hidden,
                        "speedup": medians["serial"] / medians["fused"],
                    }
                )

            rank_max_samples = all_rank_samples.max(dim=0).values
            rank_max = {
                name: rank_max_samples[index].tolist()
                for index, (name, _) in enumerate(modes)
            }
            rank_max_summary = {
                name: median_summary(values) for name, values in rank_max.items()
            }
            rank_max_hidden_samples = [
                1.0
                - max(0.0, min(1.0, (fused_us - g_us) / communication_us))
                for g_us, communication_us, fused_us in zip(
                    rank_max["g"],
                    rank_max[communication_name],
                    rank_max["fused"],
                    strict=True,
                )
            ]
            rank_max_speedups = [
                serial_us / fused_us
                for serial_us, fused_us in zip(
                    rank_max["serial"], rank_max["fused"], strict=True
                )
            ]
            worst_rank_hidden = min(
                item["hidden_comm_ratio"] for item in rank_summaries
            )
            worst_rank_speedup = min(item["speedup"] for item in rank_summaries)
            analysis = {
                "rank_max_hidden_comm_ratio": statistics.median(
                    rank_max_hidden_samples
                ),
                "rank_max_unhidden_comm_ratio": 1.0
                - statistics.median(rank_max_hidden_samples),
                "rank_max_speedup": statistics.median(rank_max_speedups),
                "rank_max_p05_speedup": percentile(rank_max_speedups, 0.05),
                "worst_rank_hidden_comm_ratio": worst_rank_hidden,
                "worst_rank_speedup": worst_rank_speedup,
            }
            analysis["pass"] = bool(
                not any(correctness.values())
                and analysis["rank_max_hidden_comm_ratio"] >= 0.80
                and analysis["rank_max_speedup"] >= 1.50
                and worst_rank_hidden >= 0.80
                and worst_rank_speedup >= 1.50
            )
            result = {
                "config": {
                    **vars(args),
                    "world": world,
                    "payload_bytes_per_rank": payload["local_workspace"].numel(),
                    "source_order": payload["source_order"],
                },
                "rank_max_summary": rank_max_summary,
                "rank_summaries": rank_summaries,
                "analysis": analysis,
                "correctness_sum_all_ranks": correctness,
                "epoch_replay": epoch_replay,
                "graph_replay": graph_replay,
            }
            print("[DISTRIBUTED_SUMMARY_JSON] " + json.dumps(result), flush=True)
            print(
                "[RESULT_8_RANK] "
                f"hidden={analysis['rank_max_hidden_comm_ratio']:.4f} "
                f"unhidden={analysis['rank_max_unhidden_comm_ratio']:.4f} "
                f"speedup={analysis['rank_max_speedup']:.4f}x "
                f"worst_rank_hidden={worst_rank_hidden:.4f} "
                f"worst_rank_speedup={worst_rank_speedup:.4f}x "
                f"pass={int(analysis['pass'])}",
                flush=True,
            )
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
