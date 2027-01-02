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

// Microbenchmark comparing KV-cache event tracking modes across plain
// Full-only, Full + State, and Full + State + SWA layouts:
//   - off:         enable_kv_cache_events = false
//   - flat:        enable_kv_cache_events = true, per_group_events = false
//   - per_group:   enable_kv_cache_events = true, per_group_events = true

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "scheduler/execution_event.h"
#include "scheduler/scheduler.h"

namespace tokenspeed::benchmark {
namespace {

constexpr std::int32_t kPageTokens = 16;
constexpr std::int32_t kDevicePages = 1025;  // 1024 usable pages + null page
constexpr std::int32_t kNumRequests = 266;
constexpr std::int32_t kPasses = 5;

enum class LayoutKind { kHistoryOnly, kHistoryState, kHistoryStateWindow };
enum class EventMode { kOff, kFlat, kPerGroup };

struct WorkloadPrompt {
    std::vector<std::int32_t> tokens;
    std::int32_t decode_steps{4};
};

std::vector<WorkloadPrompt> BuildPrompts() {
    std::mt19937 rng(42);
    std::vector<std::vector<std::int32_t>> shared_prefixes;
    for (int p = 0; p < 16; ++p) {
        const std::size_t len = static_cast<std::size_t>(4 + (p % 6)) * static_cast<std::size_t>(kPageTokens);
        std::vector<std::int32_t> prefix(len);
        for (std::size_t i = 0; i < len; ++i) {
            prefix[i] = 1000 + p * 500 + static_cast<std::int32_t>(i);
        }
        shared_prefixes.push_back(std::move(prefix));
    }
    std::vector<WorkloadPrompt> prompts;
    prompts.reserve(static_cast<std::size_t>(kNumRequests));
    for (std::int32_t r = 0; r < kNumRequests; ++r) {
        const auto& base = shared_prefixes[static_cast<std::size_t>(rng() % shared_prefixes.size())];
        const std::size_t suffix_len =
            static_cast<std::size_t>(2 + (rng() % 8)) * static_cast<std::size_t>(kPageTokens);
        std::vector<std::int32_t> tokens = base;
        tokens.reserve(base.size() + suffix_len);
        const std::int32_t salt = 100000 + r * 1000;
        for (std::size_t i = 0; i < suffix_len; ++i) {
            tokens.push_back(salt + static_cast<std::int32_t>(i));
        }
        prompts.push_back(WorkloadPrompt{.tokens = std::move(tokens), .decode_steps = 4});
    }
    return prompts;
}

SchedulerConfig MakeConfig(LayoutKind layout, EventMode mode) {
    SchedulerConfig cfg;
    cfg.prefix_granularity = kPageTokens;
    cfg.device_allocator.total_pages = kDevicePages;
    cfg.host_allocator.total_pages = 0;
    cfg.snapshot_allocator.total_pages = 1;
    cfg.disable_l2_cache = true;
    cfg.enable_l3_storage = false;
    cfg.max_scheduled_tokens = 512;
    cfg.max_batch_size = 16;
    cfg.max_resident_requests = 16;
    cfg.decode_input_tokens = 1;
    cfg.overlap_schedule_depth = 0;
    cfg.enable_kv_cache_events = (mode != EventMode::kOff);
    cfg.per_group_events = (mode == EventMode::kPerGroup);
    cfg.cache_groups.push_back(CacheGroupConfig{.group_id = "full_attention",
                                                .block_granularity = kPageTokens,
                                                .total_pages = kDevicePages,
                                                .cache_blocks_per_lcm_block = 1,
                                                .attn_kind = AttnKind::kFull});
    if (layout == LayoutKind::kHistoryState || layout == LayoutKind::kHistoryStateWindow) {
        cfg.cache_groups.push_back(CacheGroupConfig{.group_id = "linear_attention",
                                                    .block_granularity = 0,
                                                    .total_pages = kDevicePages,
                                                    .cache_blocks_per_lcm_block = 1,
                                                    .attn_kind = AttnKind::kState});
    }
    if (layout == LayoutKind::kHistoryStateWindow) {
        cfg.cache_groups.push_back(CacheGroupConfig{.group_id = "sliding_attention",
                                                    .block_granularity = kPageTokens,
                                                    .total_pages = kDevicePages,
                                                    .cache_blocks_per_lcm_block = 1,
                                                    .attn_kind = AttnKind::kSlidingWindow,
                                                    .sliding_window_tokens = 64});
    }
    return cfg;
}

struct CellStats {
    double plan_mean_us{0};
    double plan_p50_us{0};
    double drain_mean_us{0};
    double drain_p99_us{0};
    std::uint64_t rounds{0};
    std::uint64_t stored_events{0};
    std::uint64_t removed_events{0};
    std::uint64_t total_batch_bytes{0};
};

double Percentile(std::vector<double>& samples, double q) {
    if (samples.empty()) return 0.0;
    std::sort(samples.begin(), samples.end());
    const auto idx = static_cast<std::size_t>(q * static_cast<double>(samples.size() - 1));
    return samples[idx];
}

CellStats MeasureCell(LayoutKind layout, EventMode mode, const std::vector<WorkloadPrompt>& prompts) {
    using Clock = std::chrono::steady_clock;
    std::vector<double> plan_us;
    std::vector<double> drain_us;
    CellStats stats;

    for (std::int32_t pass = 0; pass < kPasses; ++pass) {
        Scheduler sched(MakeConfig(layout, mode));
        std::size_t next_submit = 0;
        std::vector<std::int32_t> remaining_decode(prompts.size(), 0);
        for (std::size_t i = 0; i < prompts.size(); ++i) {
            remaining_decode[i] = prompts[i].decode_steps;
        }
        std::int32_t next_tok = 9000000;

        while (next_submit < prompts.size() || sched.RunningSize() > 0 || sched.WaitingSize() > 0) {
            if (next_submit < prompts.size() && sched.WaitingSize() < 8) {
                std::vector<RequestSpec> batch;
                while (next_submit < prompts.size() && batch.size() < 4) {
                    const std::size_t idx = next_submit++;
                    batch.push_back(RequestSpec{.request_id = std::to_string(idx),
                                                .tokens = prompts[idx].tokens,
                                                .max_new_tokens = prompts[idx].decode_steps + 1});
                }
                sched.SubmitRequests(batch);
            }
            const auto t0 = Clock::now();
            ExecutionPlan plan = sched.NextExecutionPlan(
                Scheduler::PlanOptions{.allow_prefill = true, .apply_prefill_watermark = false});
            const auto t1 = Clock::now();
            const KvEventBatch drained = sched.DrainKvEventBatch();
            const auto t2 = Clock::now();

            if (pass > 0) {
                plan_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
                drain_us.push_back(std::chrono::duration<double, std::micro>(t2 - t1).count());
                ++stats.rounds;
                stats.total_batch_bytes += drained.ByteSize();
                for (const std::uint8_t is_stored : drained.Stored()) {
                    if (is_stored) {
                        ++stats.stored_events;
                    } else {
                        ++stats.removed_events;
                    }
                }
            }

            ExecutionEvent ev;
            for (const Operation& op : plan.Operations()) {
                const auto* batch = std::get_if<ForwardBatch>(&op);
                if (batch == nullptr) continue;
                for (std::size_t row = 0; row < batch->request_ids.size(); ++row) {
                    const std::string& rid = batch->request_ids[row];
                    const auto idx = static_cast<std::size_t>(std::stoul(rid));
                    const bool is_extend = row < batch->NumExtends();
                    if (!is_extend || batch->CompletesPrompt(row)) {
                        ev.With(forward::ExtendResult{.request_id = rid, .tokens = {next_tok++}});
                        if (--remaining_decode[idx] <= 0) {
                            ev.With(forward::Finish{.request_id = rid});
                        }
                    } else {
                        ev.With(forward::ExtendResult{.request_id = rid, .tokens = {}});
                    }
                }
            }
            sched.Advance(ev);
        }
    }

    if (!plan_us.empty()) {
        stats.plan_mean_us = std::accumulate(plan_us.begin(), plan_us.end(), 0.0) / static_cast<double>(plan_us.size());
        stats.plan_p50_us = Percentile(plan_us, 0.50);
    }
    if (!drain_us.empty()) {
        stats.drain_mean_us =
            std::accumulate(drain_us.begin(), drain_us.end(), 0.0) / static_cast<double>(drain_us.size());
        stats.drain_p99_us = Percentile(drain_us, 0.99);
    }
    return stats;
}

std::string_view LayoutName(LayoutKind layout) {
    switch (layout) {
        case LayoutKind::kHistoryOnly:
            return "history_only";
        case LayoutKind::kHistoryState:
            return "history_state";
        case LayoutKind::kHistoryStateWindow:
            return "history_state_window";
    }
    return "unknown";
}

std::string_view ModeName(EventMode mode) {
    switch (mode) {
        case EventMode::kOff:
            return "off";
        case EventMode::kFlat:
            return "flat";
        case EventMode::kPerGroup:
            return "per_group";
    }
    return "unknown";
}

}  // namespace
}  // namespace tokenspeed::benchmark

int main() {
    using tokenspeed::benchmark::BuildPrompts;
    using tokenspeed::benchmark::CellStats;
    using tokenspeed::benchmark::EventMode;
    using tokenspeed::benchmark::LayoutKind;
    using tokenspeed::benchmark::LayoutName;
    using tokenspeed::benchmark::MeasureCell;
    using tokenspeed::benchmark::ModeName;
    using tokenspeed::benchmark::WorkloadPrompt;
    const std::vector<WorkloadPrompt> prompts = BuildPrompts();
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "layout,mode,rounds,plan_mean_us,plan_p50_us,drain_mean_us,drain_p99_us,stored,removed,batch_bytes\n";
    for (const LayoutKind layout :
         {LayoutKind::kHistoryOnly, LayoutKind::kHistoryState, LayoutKind::kHistoryStateWindow}) {
        for (const EventMode mode : {EventMode::kOff, EventMode::kFlat, EventMode::kPerGroup}) {
            const CellStats stats = MeasureCell(layout, mode, prompts);
            std::cout << LayoutName(layout) << "," << ModeName(mode) << "," << stats.rounds << "," << stats.plan_mean_us
                      << "," << stats.plan_p50_us << "," << stats.drain_mean_us << "," << stats.drain_p99_us << ","
                      << stats.stored_events << "," << stats.removed_events << "," << stats.total_batch_bytes << "\n";
        }
    }
    return 0;
}
