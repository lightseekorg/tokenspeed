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

#include <chrono>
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
    // hit sustained KV capacity rejection on every round and stop after the
    // first blocked candidate.
    kKvFull,
    // Request slots are open and exactly one free Device page remains while
    // every waiting prompt requires more pages than that single free page, so
    // no prompt fits yet the scan cannot stop early (preserving head-of-line
    // bypass) and must scale linearly rather than quadratically across the
    // waiting queue.
    kKvOneFreePage,
    // Same full-KV pressure as kKvFull, under kShortPrefillFirst with
    // kWaitTime aging and all queued prompts overdue: heap construction stays
    // O(N) and admission stops after the first capacity-blocked prompt.
    kShortPrefillKvFull,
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

    bool IsKvConstrained() const {
        return mode == WaitingQueueMode::kKvFull || mode == WaitingQueueMode::kKvOneFreePage ||
               mode == WaitingQueueMode::kShortPrefillKvFull;
    }

    void Validate() const {
        Require(
            active_requests > 0 && waiting_requests > 0 && context_tokens > 0 && decode_tokens > 0 && num_rounds > 0,
            "sizes must be positive");
        Require(context_tokens % kPageSize == 0, "context_tokens must be page aligned");
        const std::int64_t max_new_tokens = MaxNewTokens();
        if (IsKvConstrained()) {
            Require(max_new_tokens <= kPageSize,
                    "kv-constrained max_new_tokens must fit inside one reserved decode page");
        }
        // Synthetic token IDs start at 1, so drawing at most INT32_MAX - 1
        // tokens keeps next_token_ <= INT32_MAX without signed overflow.
        constexpr std::int64_t kMaxSyntheticTokens = std::numeric_limits<std::int32_t>::max() - 1;
        const std::int64_t waiting_tokens = std::int64_t{waiting_requests} * kWaitingPromptTokens;
        Require(waiting_tokens <= kMaxSyntheticTokens, "synthetic token IDs must fit int32");
        const std::int64_t remaining_tokens = kMaxSyntheticTokens - waiting_tokens;
        const std::int64_t max_active_prompt =
            std::int64_t{context_tokens} + (mode == WaitingQueueMode::kFullSlots ? kPageSize - 1 : 0);
        const std::int64_t active_tokens_per_request = max_active_prompt + max_new_tokens;
        Require(active_tokens_per_request <= remaining_tokens / active_requests, "synthetic token IDs must fit int32");
    }

    std::int32_t PromptTokens(std::int32_t request) const {
        if (IsKvConstrained()) {
            return context_tokens;
        }
        return context_tokens + request % kPageSize;
    }

    std::int64_t MaxNewTokens() const {
        const std::int64_t base_round_tokens = (std::int64_t{num_rounds} + 2) * decode_tokens;
        if (IsKvConstrained()) {
            // Keep max_new_tokens within one reserved decode page (kPageSize)
            // after prefill + the setup decode round so active requests neither
            // need new pages nor become retraction victims during kv_full /
            // kv_one_free_page.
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
    if (workload.mode == WaitingQueueMode::kShortPrefillKvFull) {
        config.prefill_scheduling_policy = PrefillSchedulingPolicyKind::kShortPrefillFirst;
        config.short_prefill_aging = ShortPrefillAging::kWaitTime;
        config.short_prefill_wait_seconds = 60;
    }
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
            // leftover Device pages until the exact target free count (0 for
            // kv_full, 1 for kv_one_free_page) remains while active requests
            // decode within their admission reserve.
            const std::int32_t target_free_pages = config_.mode == WaitingQueueMode::kKvOneFreePage ? 1 : 0;
            decodeOneRound(0);
            BlockPool& device_pool = SchedulerTestAccess::Pool(scheduler_);
            Require(device_pool.NumEmptyLcmBlocks() >= target_free_pages,
                    "kv-constrained setup requires at least target_free_pages empty Device pages");
            while (device_pool.NumEmptyLcmBlocks() > target_free_pages) {
                filler_refs_.push_back(device_pool.AcquireBlock(0));
            }
            Require(device_pool.NumEmptyLcmBlocks() == target_free_pages,
                    "kv-constrained setup must leave the exact target free Device pages");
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
        if (config_.mode == WaitingQueueMode::kShortPrefillKvFull) {
            const auto overdue_at = std::chrono::steady_clock::now() - std::chrono::seconds{70};
            for (std::int32_t i = 0; i < config_.waiting_requests; ++i) {
                SchedulerTestAccess::SetSubmissionTime(scheduler_, "waiting-" + std::to_string(i), overdue_at);
            }
        }
        Require(scheduler_.WaitingSize() == static_cast<std::size_t>(config_.waiting_requests),
                "all waiting requests must remain queued after submission");
        Require(scheduler_.DecodingSize() == static_cast<std::size_t>(config_.active_requests),
                "all active requests must be decoding");
    }

    WaitingQueueSample RunRound() {
        Require(rounds_run_ < config_.num_rounds, "no decode rounds left");
        WaitingQueueSample sample = decodeOneRound(static_cast<std::size_t>(config_.waiting_requests));
        ++rounds_run_;
        return sample;
    }

    // Separate noinline entry point for kv_one_free_page so Callgrind can
    // toggle on it and the perf guard can bootstrap kv_one_free_page cases when
    // a base binary only supports full_slots and kv_full.
    [[gnu::noinline]] WaitingQueueSample RunKvOneFreePageRound() {
        Require(config_.mode == WaitingQueueMode::kKvOneFreePage,
                "RunKvOneFreePageRound requires kv_one_free_page mode");
        return RunRound();
    }

    [[gnu::noinline]] WaitingQueueSample RunShortPrefillKvFullRound() {
        Require(config_.mode == WaitingQueueMode::kShortPrefillKvFull,
                "RunShortPrefillKvFullRound requires short_prefill_kv_full mode");
        return RunRound();
    }

    std::size_t WaitingSize() const { return scheduler_.WaitingSize(); }

private:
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
