// Copyright (c) 2026 LightSeek Foundation
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "full_cache_benchmark.h"

namespace tokenspeed::benchmark {

enum class WaitingQueueMode {
    // All max_batch_size request slots are occupied by active decodes while
    // waiting_requests prompts stay queued. Waiting requests must never trigger
    // CacheCoordinator::Admit.
    kFullSlots,
    // Request slots are open, but the Device KV pool is 100% occupied by the
    // active decode batch with zero free or evictable pages, so waiting prompts
    // hit sustained KV capacity rejection on every round.
    kKvFull,
    // P-role short-prefill-first with chunk yield enabled: one ongoing long
    // resident prefill advances chunk-by-chunk while waiting_requests
    // bootstrapped prompts share a context_tokens cached prefix plus an
    // uncached suffix longer than the yield budget, so nothing can carry.
    kShortPrefillYield,
};

struct WaitingQueueConfig {
    std::int32_t active_requests;
    std::int32_t waiting_requests;
    std::int32_t context_tokens;
    std::int32_t decode_tokens;
    std::int32_t num_rounds;
    WaitingQueueMode mode;

    static constexpr std::int32_t kPageSize = 16;
    static constexpr std::int32_t kWaitingPromptTokens = 64;
    static constexpr std::int32_t kMaxAdmissionReserveTokens = 8192;
    static constexpr std::int32_t kOpenExtraSlots = 8;
    static constexpr std::int32_t kShortPrefillChunkTokens = 8192;
    static constexpr std::int32_t kShortPrefillYieldTokens = 4096;
    static constexpr std::int32_t kShortPrefillUncachedSuffixTokens = 5000;

    std::int64_t ResidentPromptTokens() const {
        return std::int64_t{kShortPrefillChunkTokens} * (std::int64_t{num_rounds} + 3);
    }

    void Validate() const {
        Require(
            active_requests > 0 && waiting_requests > 0 && context_tokens > 0 && decode_tokens > 0 && num_rounds > 0,
            "sizes must be positive");
        Require(context_tokens % kPageSize == 0, "context_tokens must be page aligned");
        // Synthetic token IDs start at 1, so drawing at most INT32_MAX - 1
        // tokens keeps next_token_ <= INT32_MAX without signed overflow.
        constexpr std::int64_t kMaxSyntheticTokens = std::numeric_limits<std::int32_t>::max() - 1;
        if (mode == WaitingQueueMode::kShortPrefillYield) {
            Require(active_requests == 1, "short_prefill_yield runs one ongoing resident prefill");
            const std::int64_t resident_tokens = ResidentPromptTokens();
            Require(resident_tokens <= std::numeric_limits<std::int32_t>::max(), "resident prompt must fit int32");
            const std::int64_t waiting_suffix_tokens =
                std::int64_t{waiting_requests} * kShortPrefillUncachedSuffixTokens;
            Require(waiting_suffix_tokens <= kMaxSyntheticTokens, "synthetic token IDs must fit int32");
            const std::int64_t seed_and_resident = std::int64_t{context_tokens} + 1 + resident_tokens;
            Require(seed_and_resident <= kMaxSyntheticTokens - waiting_suffix_tokens,
                    "synthetic token IDs must fit int32");
            return;
        }
        const std::int64_t max_new_tokens = MaxNewTokens();
        if (mode == WaitingQueueMode::kKvFull) {
            Require(max_new_tokens <= kPageSize, "kv_full max_new_tokens must fit inside one reserved decode page");
        }
        const std::int64_t waiting_tokens = std::int64_t{waiting_requests} * kWaitingPromptTokens;
        Require(waiting_tokens <= kMaxSyntheticTokens, "synthetic token IDs must fit int32");
        const std::int64_t remaining_tokens = kMaxSyntheticTokens - waiting_tokens;
        const std::int64_t max_active_prompt =
            std::int64_t{context_tokens} + (mode == WaitingQueueMode::kFullSlots ? kPageSize - 1 : 0);
        const std::int64_t active_tokens_per_request = max_active_prompt + max_new_tokens;
        Require(active_tokens_per_request <= remaining_tokens / active_requests, "synthetic token IDs must fit int32");
    }

    std::int32_t PromptTokens(std::int32_t request) const {
        if (mode == WaitingQueueMode::kKvFull) {
            return context_tokens;
        }
        return context_tokens + request % kPageSize;
    }

    std::int64_t MaxNewTokens() const {
        const std::int64_t base_round_tokens = (std::int64_t{num_rounds} + 2) * decode_tokens;
        if (mode == WaitingQueueMode::kKvFull) {
            // Keep max_new_tokens within one reserved decode page (kPageSize)
            // after prefill + the setup decode round so active requests neither
            // need new pages nor become retraction victims during kv_full.
            return base_round_tokens;
        }
        // Account for full-slots setup: up to kMaxAdmissionReserveTokens - 1
        // before the final reserve round (+1 round), ceil(kPageSize /
        // decode_tokens) extra-page rounds, and num_rounds measured rounds.
        const std::int64_t extra_page_rounds = kPageSize / decode_tokens + (kPageSize % decode_tokens != 0 ? 1 : 0);
        return std::int64_t{kMaxAdmissionReserveTokens} + base_round_tokens + (extra_page_rounds - 1) * decode_tokens;
    }
};

inline SchedulerConfig MakeWaitingQueueSchedulerConfig(const WaitingQueueConfig& workload) {
    workload.Validate();
    if (workload.mode == WaitingQueueMode::kShortPrefillYield) {
        const std::int64_t seed_pages =
            (std::int64_t{workload.context_tokens} + WaitingQueueConfig::kPageSize) / WaitingQueueConfig::kPageSize + 2;
        const std::int64_t resident_pages =
            (workload.ResidentPromptTokens() + WaitingQueueConfig::kPageSize - 1) / WaitingQueueConfig::kPageSize + 2;
        const std::int64_t total_pages = seed_pages + resident_pages + 64;
        Require(total_pages < std::numeric_limits<std::int32_t>::max(), "page count must fit int32");

        SchedulerConfig config{};
        config.prefix_granularity = WaitingQueueConfig::kPageSize;
        config.device_allocator.total_pages = static_cast<std::int32_t>(total_pages);
        config.host_allocator.total_pages = 1;
        config.snapshot_allocator.total_pages = 1;
        config.max_retracted_requests = 0;
        config.max_scheduled_tokens = WaitingQueueConfig::kShortPrefillChunkTokens;
        config.max_batch_size = 64;
        config.max_resident_requests = config.max_batch_size;
        config.decode_input_tokens = 1;
        config.overlap_schedule_depth = 0;
        config.disable_l2_cache = true;
        config.enable_l3_storage = false;
        config.enable_kv_cache_events = false;
        config.prefill_scheduling_policy = PrefillSchedulingPolicyKind::kShortPrefillFirst;
        config.prefill_chunk_yield_tokens = WaitingQueueConfig::kShortPrefillYieldTokens;
        config.enable_mixed_prefill_decode = false;
        config.role = Role::kP;
        config.disable_prefix_cache = false;
        config.prefix_replay_tokens = 1;
        config.checkpoint_retention_requests = 0;
        config.cache_groups.push_back(CacheGroupConfig{
            .group_id = "full_attention",
            .block_granularity = WaitingQueueConfig::kPageSize,
            .total_pages = config.device_allocator.total_pages,
            .attn_kind = AttnKind::kFull,
            .transfer_policy = CacheTransferPolicy::FullSuffix,
        });
        return config;
    }
    const std::int64_t pages_per_request = (std::int64_t{workload.context_tokens} + WaitingQueueConfig::kPageSize +
                                            workload.MaxNewTokens() + workload.decode_tokens) /
                                               WaitingQueueConfig::kPageSize +
                                           2;
    const std::int64_t total_pages = pages_per_request * workload.active_requests + 16;
    Require(total_pages < std::numeric_limits<std::int32_t>::max(), "page count must fit int32");
    const std::int64_t max_scheduled_tokens = std::int64_t{workload.active_requests} *
                                              (std::int64_t{workload.context_tokens} + WaitingQueueConfig::kPageSize);
    Require(max_scheduled_tokens <= std::numeric_limits<std::int32_t>::max(), "max_scheduled_tokens must fit int32");

    SchedulerConfig config{};
    config.prefix_granularity = WaitingQueueConfig::kPageSize;
    config.device_allocator.total_pages = static_cast<std::int32_t>(total_pages);
    config.host_allocator.total_pages = 1;
    config.snapshot_allocator.total_pages = 1;
    config.max_retracted_requests = 0;
    config.max_scheduled_tokens = static_cast<std::int32_t>(max_scheduled_tokens);
    config.max_batch_size = workload.mode == WaitingQueueMode::kFullSlots
                                ? workload.active_requests
                                : workload.active_requests + WaitingQueueConfig::kOpenExtraSlots;
    config.max_resident_requests = config.max_batch_size;
    config.decode_input_tokens = workload.decode_tokens;
    config.overlap_schedule_depth = 0;
    config.disable_l2_cache = true;
    config.enable_l3_storage = false;
    config.enable_kv_cache_events = false;
    config.enable_short_prefill_first = false;
    config.enable_mixed_prefill_decode = true;
    config.role = Role::kFused;
    config.disable_prefix_cache = false;
    config.prefix_replay_tokens = 1;
    config.checkpoint_retention_requests = 0;
    config.cache_groups.push_back(CacheGroupConfig{
        .group_id = "full_attention",
        .block_granularity = WaitingQueueConfig::kPageSize,
        .total_pages = config.device_allocator.total_pages,
        .attn_kind = AttnKind::kFull,
    });
    return config;
}

struct WaitingQueueSample {
    Duration plan;
    Duration advance;
};

class WaitingQueueWorkload {
public:
    explicit WaitingQueueWorkload(WaitingQueueConfig config)
        : config_(config),
          scheduler_(MakeWaitingQueueSchedulerConfig(config)),
          active_ids_{},
          filler_refs_{},
          generated_tokens_(0),
          rounds_run_(0),
          next_token_(1) {
        if (config_.mode == WaitingQueueMode::kShortPrefillYield) {
            setupShortPrefillYield();
            return;
        }
        // 1. Prefill active requests so they enter steady-state decoding.
        std::vector<RequestSpec> active_specs;
        active_specs.reserve(static_cast<std::size_t>(config_.active_requests));
        for (std::int32_t i = 0; i < config_.active_requests; ++i) {
            const std::int32_t prompt_len = config_.PromptTokens(i);
            std::vector<std::int32_t> tokens(static_cast<std::size_t>(prompt_len));
            std::iota(tokens.begin(), tokens.end(), next_token_);
            next_token_ += prompt_len;
            active_ids_.push_back("active-" + std::to_string(i));
            active_specs.push_back(RequestSpec{.request_id = active_ids_.back(),
                                               .tokens = std::move(tokens),
                                               .max_new_tokens = static_cast<std::int32_t>(config_.MaxNewTokens())});
        }
        scheduler_.SubmitRequests(active_specs);
        const ExecutionPlan prefill =
            scheduler_.NextExecutionPlan({.allow_prefill = true, .apply_prefill_watermark = false});
        const ForwardBatch* batch = test::FindForwardBatch(prefill);
        Require(batch != nullptr && batch->NumExtends() == active_ids_.size(),
                "all active prompts must prefill in the first plan");
        scheduler_.Advance(makeResults(1));
        generated_tokens_ = 1;

        if (config_.mode == WaitingQueueMode::kFullSlots) {
            // Decode past admission reserve so every measured round exercises
            // CacheCoordinator::Admit for the active batch.
            const std::int32_t admitted_blocks = scheduler_.ActiveLcmBlocks();
            while (scheduler_.ActiveLcmBlocks() == admitted_blocks) {
                Require(generated_tokens_ < WaitingQueueConfig::kMaxAdmissionReserveTokens,
                        "active block tables must grow once the admission reserve is consumed");
                decodeOneRound(0);
            }
            for (std::int32_t tokens = 0; tokens < WaitingQueueConfig::kPageSize; tokens += config_.decode_tokens) {
                decodeOneRound(0);
            }
        } else {
            // Transition active requests from PrefillDone to Decoding, then pin
            // every leftover Device page so the pool has zero free or evictable
            // blocks while active requests decode within their admission reserve.
            decodeOneRound(0);
            BlockPool& device_pool = SchedulerTestAccess::Pool(scheduler_);
            while (device_pool.NumEmptyLcmBlocks() > 0) {
                filler_refs_.push_back(device_pool.AcquireBlock(0));
            }
            Require(device_pool.NumEmptyLcmBlocks() == 0, "kv_full mode must leave zero free Device pages");
        }

        // 2. Enqueue `waiting_requests` disjoint prompts behind the active batch.
        std::vector<RequestSpec> waiting_specs;
        waiting_specs.reserve(static_cast<std::size_t>(config_.waiting_requests));
        for (std::int32_t i = 0; i < config_.waiting_requests; ++i) {
            std::vector<std::int32_t> tokens(static_cast<std::size_t>(WaitingQueueConfig::kWaitingPromptTokens));
            std::iota(tokens.begin(), tokens.end(), next_token_);
            next_token_ += WaitingQueueConfig::kWaitingPromptTokens;
            waiting_specs.push_back(RequestSpec{
                .request_id = "waiting-" + std::to_string(i), .tokens = std::move(tokens), .max_new_tokens = 16});
        }
        scheduler_.SubmitRequests(waiting_specs);
        Require(scheduler_.WaitingSize() == static_cast<std::size_t>(config_.waiting_requests),
                "all waiting requests must remain queued after submission");
        Require(scheduler_.DecodingSize() == static_cast<std::size_t>(config_.active_requests),
                "all active requests must be decoding");
    }

    // Marked noinline so Callgrind collects the P-role short-prefill-first
    // chunk-yield round as one bounded step and the perf guard can bootstrap
    // short_prefill_yield cases independently of older base binaries.
    [[gnu::noinline]] WaitingQueueSample RunShortPrefillYieldStep() {
        WaitingQueueSample sample;
        ExecutionPlan plan;
        sample.plan = Measure(
            [&] { plan = scheduler_.NextExecutionPlan({.allow_prefill = true, .apply_prefill_watermark = false}); });
        const ForwardBatch* batch = test::FindForwardBatch(plan);
        Require(batch != nullptr && batch->NumExtends() == 1U && batch->request_ids[0] == active_ids_[0],
                "only the ongoing resident chunk must advance while waiting prompts cannot carry");
        Require(scheduler_.WaitingSize() == static_cast<std::size_t>(config_.waiting_requests),
                "waiting queue size must remain constant");
        ExecutionEvent result;
        result.With(forward::ExtendResult{.request_id = active_ids_[0], .tokens = {}});
        sample.advance = Measure([&] { scheduler_.Advance(std::move(result)); });
        return sample;
    }

    WaitingQueueSample RunRound() {
        Require(rounds_run_ < config_.num_rounds, "no decode rounds left");
        WaitingQueueSample sample = config_.mode == WaitingQueueMode::kShortPrefillYield
                                        ? RunShortPrefillYieldStep()
                                        : decodeOneRound(static_cast<std::size_t>(config_.waiting_requests));
        ++rounds_run_;
        return sample;
    }

    std::size_t WaitingSize() const { return scheduler_.WaitingSize(); }

private:
    void setupShortPrefillYield() {
        auto bootstrap = [&](const std::string& id) {
            ExecutionEvent ev;
            ev.With(pd::BootstrappedEvent{id});
            scheduler_.Advance(std::move(ev));
        };

        // 1. Populate the Device prefix cache with a shared context_tokens prefix.
        std::vector<std::int32_t> shared(static_cast<std::size_t>(config_.context_tokens));
        std::iota(shared.begin(), shared.end(), next_token_);
        next_token_ += config_.context_tokens;
        std::vector<std::int32_t> seed_tokens = shared;
        seed_tokens.push_back(next_token_++);
        scheduler_.SubmitRequests({RequestSpec{.request_id = "seed", .tokens = std::move(seed_tokens)}});
        bootstrap("seed");
        bool seed_done = false;
        while (!seed_done) {
            const ExecutionPlan plan =
                scheduler_.NextExecutionPlan({.allow_prefill = true, .apply_prefill_watermark = false});
            if (plan.remote_decode) {
                for (const std::string& id : plan.remote_decode->request_ids) {
                    ExecutionEvent ev;
                    ev.With(pd::SucceededEvent{id});
                    scheduler_.Advance(std::move(ev));
                    seed_done = true;
                }
            }
            if (const ForwardBatch* batch = test::FindForwardBatch(plan)) {
                for (std::size_t i = 0; i < batch->NumExtends(); ++i) {
                    const bool complete =
                        batch->extend_prefix_lens[i] + batch->input_lengths[i] == batch->prefill_lengths[i];
                    ExecutionEvent ev;
                    ev.With(forward::ExtendResult{
                        .request_id = batch->request_ids[i],
                        .tokens = complete ? std::vector<std::int32_t>{1} : std::vector<std::int32_t>{}});
                    scheduler_.Advance(std::move(ev));
                }
            }
        }

        // 2. Start one long disjoint resident prefill so it stays Prefilling
        // across every measured round.
        const auto resident_len = static_cast<std::int32_t>(config_.ResidentPromptTokens());
        std::vector<std::int32_t> resident_tokens(static_cast<std::size_t>(resident_len));
        std::iota(resident_tokens.begin(), resident_tokens.end(), next_token_);
        next_token_ += resident_len;
        active_ids_.push_back("resident-0");
        scheduler_.SubmitRequests({RequestSpec{.request_id = active_ids_[0], .tokens = std::move(resident_tokens)}});
        bootstrap(active_ids_[0]);
        {
            const ExecutionPlan plan =
                scheduler_.NextExecutionPlan({.allow_prefill = true, .apply_prefill_watermark = false});
            const ForwardBatch* batch = test::FindForwardBatch(plan);
            Require(batch != nullptr && batch->NumExtends() == 1U && batch->request_ids[0] == active_ids_[0],
                    "resident prompt must start prefilling in setup");
            ExecutionEvent ev;
            ev.With(forward::ExtendResult{.request_id = active_ids_[0], .tokens = {}});
            scheduler_.Advance(std::move(ev));
        }

        // 3. Queue waiting_requests bootstrapped prompts sharing the cached
        // prefix plus a 5000-token disjoint uncached suffix (> yield_tokens).
        std::vector<RequestSpec> waiting_specs;
        waiting_specs.reserve(static_cast<std::size_t>(config_.waiting_requests));
        for (std::int32_t i = 0; i < config_.waiting_requests; ++i) {
            std::vector<std::int32_t> tokens;
            tokens.reserve(static_cast<std::size_t>(config_.context_tokens) +
                           static_cast<std::size_t>(WaitingQueueConfig::kShortPrefillUncachedSuffixTokens));
            tokens.insert(tokens.end(), shared.begin(), shared.end());
            for (std::int32_t j = 0; j < WaitingQueueConfig::kShortPrefillUncachedSuffixTokens; ++j) {
                tokens.push_back(next_token_++);
            }
            waiting_specs.push_back(RequestSpec{
                .request_id = "waiting-" + std::to_string(i), .tokens = std::move(tokens), .max_new_tokens = 1});
        }
        scheduler_.SubmitRequests(waiting_specs);
        ExecutionEvent bootstrap_waiting;
        for (std::int32_t i = 0; i < config_.waiting_requests; ++i) {
            bootstrap_waiting.With(pd::BootstrappedEvent{"waiting-" + std::to_string(i)});
        }
        scheduler_.Advance(std::move(bootstrap_waiting));
        Require(scheduler_.WaitingSize() == static_cast<std::size_t>(config_.waiting_requests),
                "all waiting requests must remain queued after submission");
        Require(scheduler_.PrefillSize() == 1U, "resident prompt must be prefilling");
    }
    WaitingQueueSample decodeOneRound(std::size_t expected_waiting) {
        WaitingQueueSample sample;
        ExecutionPlan plan;
        sample.plan = Measure(
            [&] { plan = scheduler_.NextExecutionPlan({.allow_prefill = true, .apply_prefill_watermark = false}); });
        const ForwardBatch* batch = test::FindForwardBatch(plan);
        Require(batch != nullptr && batch->NumExtends() == 0 && batch->request_ids.size() == active_ids_.size(),
                "every active request must decode while waiting requests stay blocked");
        Require(scheduler_.WaitingSize() == expected_waiting, "waiting queue size must remain constant");
        ExecutionEvent results = makeResults(config_.decode_tokens);
        sample.advance = Measure([&] { scheduler_.Advance(std::move(results)); });
        generated_tokens_ += config_.decode_tokens;
        return sample;
    }

    ExecutionEvent makeResults(std::int32_t accepted) {
        ExecutionEvent event;
        for (const auto& id : active_ids_) {
            std::vector<std::int32_t> tokens(static_cast<std::size_t>(accepted));
            std::iota(tokens.begin(), tokens.end(), next_token_);
            next_token_ += accepted;
            event.With(forward::ExtendResult{.request_id = id, .tokens = std::move(tokens)});
        }
        return event;
    }

    WaitingQueueConfig config_;
    Scheduler scheduler_;
    std::vector<std::string> active_ids_;
    std::vector<CacheBlockRef> filler_refs_;
    std::int32_t generated_tokens_;
    std::int32_t rounds_run_;
    std::int32_t next_token_;
};

}  // namespace tokenspeed::benchmark
