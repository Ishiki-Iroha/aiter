// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

#include <hip/hip_runtime_api.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <cstddef>
#include <cstdint>
#include <thread>
#include <vector>

namespace {

struct StagedSubmitContext
{
    int chunks;
    int source_count;
    int payload_count;
    hsa_agent_t local_agent;
    std::vector<int> sources;
    std::vector<hsa_agent_t> source_agents;
    std::vector<uint32_t> engines;
    std::vector<uint64_t> peer_ptrs;
    std::vector<uint64_t> dst_ptrs;
    std::vector<size_t> bytes_per_source;
    uint64_t ready_ptr;
    uint64_t ready_values_ptr;
    std::vector<hsa_signal_t> chunk_signals;
    std::vector<hsa_signal_t> group_signals;
    hsa_signal_t final_signal;
    std::vector<hsa_signal_t> producer_signals;
    int local_rank;
    int source_group_split = 0;
    uint32_t publish_engine = 0;
    int64_t generation = 0;
    int status = 0;
};

void record_status(StagedSubmitContext* context, hsa_status_t status)
{
    if(status != HSA_STATUS_SUCCESS && context->status == 0)
        context->status = static_cast<int>(status);
}

} // namespace

extern "C" void* hsa_staged_submit_create(
    int chunks,
    int source_count,
    int payload_count,
    uint64_t local_agent_handle,
    const int* sources,
    int remote_source_count,
    const uint64_t* source_agent_handles,
    const uint32_t* engines,
    const uint64_t* peer_ptrs,
    const uint64_t* dst_ptrs,
    const size_t* bytes_per_source,
    uint64_t ready_ptr,
    uint64_t ready_values_ptr,
    int source_group_split,
    uint32_t publish_engine,
    const uint64_t* chunk_signal_handles,
    uint64_t final_signal_handle,
    const uint64_t* producer_signal_handles,
    int local_rank)
{
    if(chunks <= 0 || source_count <= 1 || payload_count <= 0 ||
       remote_source_count <= 0 || local_rank < 0 ||
       local_rank >= source_count)
        return nullptr;
    auto* context = new StagedSubmitContext();
    context->chunks = chunks;
    context->source_count = source_count;
    context->payload_count = payload_count;
    context->local_agent = hsa_agent_t{local_agent_handle};
    context->sources.assign(sources, sources + remote_source_count);
    context->source_agents.reserve(source_count);
    context->engines.assign(engines, engines + source_count);
    for(int source = 0; source < source_count; ++source)
        context->source_agents.push_back(
            hsa_agent_t{source_agent_handles[source]});
    context->peer_ptrs.assign(
        peer_ptrs, peer_ptrs + payload_count * chunks * source_count);
    context->dst_ptrs.assign(dst_ptrs, dst_ptrs + payload_count);
    context->bytes_per_source.assign(
        bytes_per_source, bytes_per_source + payload_count);
    context->ready_ptr = ready_ptr;
    context->ready_values_ptr = ready_values_ptr;
    context->source_group_split = source_group_split;
    context->publish_engine = publish_engine;
    context->chunk_signals.reserve(chunks);
    for(int chunk = 0; chunk < chunks; ++chunk)
        context->chunk_signals.push_back(
            hsa_signal_t{chunk_signal_handles[chunk]});
    context->final_signal = hsa_signal_t{final_signal_handle};
    context->local_rank = local_rank;
    if(source_group_split > 0)
    {
        if(source_group_split >= remote_source_count || publish_engine == 0)
        {
            delete context;
            return nullptr;
        }
        context->group_signals.reserve(chunks * 2);
        for(int index = 0; index < chunks * 2; ++index)
        {
            hsa_signal_t signal{};
            if(hsa_signal_create(0, 0, nullptr, &signal) != HSA_STATUS_SUCCESS)
            {
                for(const hsa_signal_t created : context->group_signals)
                    hsa_signal_destroy(created);
                delete context;
                return nullptr;
            }
            context->group_signals.push_back(signal);
        }
    }
    if(producer_signal_handles != nullptr)
    {
        context->producer_signals.reserve(source_count);
        for(int source = 0; source < source_count; ++source)
            context->producer_signals.push_back(
                hsa_signal_t{producer_signal_handles[source]});
    }
    return context;
}

extern "C" void hsa_staged_submit_callback(void* data)
{
    auto* context = static_cast<StagedSubmitContext*>(data);
    if(context == nullptr)
        return;
    context->status = 0;
    const bool grouped = context->source_group_split > 0;
    hsa_signal_store_relaxed(
        context->final_signal, context->chunks * (grouped ? 2 : 1));
    const int completion_count =
        static_cast<int>(context->sources.size()) * context->payload_count;
    for(const hsa_signal_t signal : context->chunk_signals)
        hsa_signal_store_relaxed(signal, completion_count);
    if(grouped)
    {
        for(int chunk = 0; chunk < context->chunks; ++chunk)
        {
            hsa_signal_store_relaxed(
                context->group_signals[chunk * 2],
                context->source_group_split * context->payload_count);
            hsa_signal_store_relaxed(
                context->group_signals[chunk * 2 + 1],
                (static_cast<int>(context->sources.size()) -
                 context->source_group_split) * context->payload_count);
        }
    }

    std::vector<uint8_t> producer_ready;
    int pending_producers = 0;
    if(!context->producer_signals.empty())
    {
        const int64_t generation = ++context->generation;
        hsa_signal_store_screlease(
            context->producer_signals[context->local_rank], generation);
        producer_ready.resize(context->source_count, 0);
        pending_producers = static_cast<int>(context->sources.size());
    }

    for(int chunk = 0; chunk < context->chunks; ++chunk)
    {
        const hsa_signal_t chunk_signal = context->chunk_signals[chunk];
        auto completion_for = [&](int source_index) {
            if(!grouped)
                return chunk_signal;
            return context->group_signals[
                chunk * 2 +
                (source_index < context->source_group_split ? 0 : 1)];
        };
        auto submit_source = [&](int source, hsa_signal_t completion) {
            for(int payload = 0; payload < context->payload_count; ++payload)
            {
                const size_t payload_bytes =
                    context->bytes_per_source[payload];
                if(payload_bytes % context->chunks != 0)
                {
                    context->status = -1;
                    return;
                }
                const size_t chunk_bytes = payload_bytes / context->chunks;
                const uint64_t destination =
                    context->dst_ptrs[payload] +
                    static_cast<uint64_t>(
                        chunk * context->source_count + source) *
                        chunk_bytes;
                const uint64_t source_ptr = context->peer_ptrs[
                    (payload * context->chunks + chunk) *
                        context->source_count +
                    source];
                record_status(
                    context,
                    hsa_amd_memory_async_copy_on_engine(
                        reinterpret_cast<void*>(destination),
                        context->local_agent,
                        reinterpret_cast<const void*>(source_ptr),
                        context->source_agents[source],
                        chunk_bytes,
                        0,
                        nullptr,
                        completion,
                        static_cast<hsa_amd_sdma_engine_id_t>(
                            context->engines[source]),
                        true));
            }
        };
        if(chunk == 0 && !context->producer_signals.empty())
        {
            while(pending_producers != 0)
            {
                bool progressed = false;
                for(int source_index = 0;
                    source_index < static_cast<int>(context->sources.size());
                    ++source_index)
                {
                    const int source = context->sources[source_index];
                    if(producer_ready[source])
                        continue;
                    if(hsa_signal_load_scacquire(
                           context->producer_signals[source]) <
                       context->generation)
                        continue;
                    submit_source(source, completion_for(source_index));
                    producer_ready[source] = 1;
                    --pending_producers;
                    progressed = true;
                }
                if(!progressed)
                    std::this_thread::yield();
            }
        }
        else
        {
            for(int source_index = 0;
                source_index < static_cast<int>(context->sources.size());
                ++source_index)
            {
                submit_source(
                    context->sources[source_index],
                    completion_for(source_index));
            }
        }
        if(grouped)
        {
            const hsa_signal_t first_dependency =
                context->group_signals[chunk * 2];
            record_status(
                context,
                hsa_amd_memory_async_copy_on_engine(
                    reinterpret_cast<void*>(context->ready_ptr),
                    context->local_agent,
                    reinterpret_cast<const void*>(
                        context->ready_values_ptr +
                        static_cast<uint64_t>(chunk * 2) * sizeof(int32_t)),
                    context->local_agent,
                    sizeof(int32_t),
                    1,
                    &first_dependency,
                    context->final_signal,
                    static_cast<hsa_amd_sdma_engine_id_t>(
                        context->publish_engine),
                    true));
        }
        if(context->status != 0)
            return;
        const hsa_signal_t dependency = grouped
            ? context->group_signals[chunk * 2 + 1]
            : chunk_signal;
        const int publish_source = context->sources.front();
        const int ready_index = grouped ? chunk * 2 + 1 : chunk;
        record_status(
            context,
            hsa_amd_memory_async_copy_on_engine(
                reinterpret_cast<void*>(context->ready_ptr),
                context->local_agent,
                reinterpret_cast<const void*>(
                    context->ready_values_ptr +
                    static_cast<uint64_t>(ready_index) * sizeof(int32_t)),
                context->local_agent,
                sizeof(int32_t),
                1,
                &dependency,
                context->final_signal,
                static_cast<hsa_amd_sdma_engine_id_t>(
                    grouped ? context->publish_engine
                            : context->engines[publish_source]),
                true));
    }
}

extern "C" int hsa_staged_submit_enqueue(void* data, uint64_t stream)
{
    // HIP represents the legacy/default stream with a null handle.  It is a
    // valid hipLaunchHostFunc target, so only the callback context is required
    // to be non-null here.
    if(data == nullptr)
        return static_cast<int>(hipErrorInvalidValue);
    return static_cast<int>(hipLaunchHostFunc(
        reinterpret_cast<hipStream_t>(stream),
        hsa_staged_submit_callback,
        data));
}

extern "C" int hsa_staged_submit_status(void* data)
{
    auto* context = static_cast<StagedSubmitContext*>(data);
    return context == nullptr ? -1 : context->status;
}

extern "C" void hsa_staged_submit_destroy(void* data)
{
    auto* context = static_cast<StagedSubmitContext*>(data);
    if(context == nullptr)
        return;
    for(const hsa_signal_t signal : context->group_signals)
        hsa_signal_destroy(signal);
    delete context;
}
