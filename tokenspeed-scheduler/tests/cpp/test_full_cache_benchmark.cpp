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

#include "decode_round_benchmark.h"
#include "full_cache_benchmark.h"
#include "hit_and_pinned_benchmark.h"
#include "host_stats_benchmark.h"
#include "waiting_queue_benchmark.h"

namespace tokenspeed::benchmark {
namespace {

// Measure reads the thread CPU clock just outside its wall-clock reads, so a
// call's CPU time may exceed its wall time by about what those reads take.
constexpr double kClockReadsMs = 0.05;

// `duration` sums `calls` measured calls, and neither clock may report more
// time than the other allows.
void ExpectConsistent(const Duration& duration, int calls, const char* phase) {
    {
        INFO(phase);
        CHECK(duration.wall_ms >= 0);
    }
    {
        INFO(phase);
        CHECK(duration.cpu_ms >= 0);
    }
    {
        INFO(phase);
        CHECK(duration.cpu_ms <= duration.wall_ms + calls * kClockReadsMs);
    }
}

// As ExpectConsistent, for calls that do real work, so both clocks advance.
void ExpectMeasured(const Duration& duration, int calls, const char* phase) {
    ExpectConsistent(duration, calls, phase);
    {
        INFO(phase);
        CHECK(duration.wall_ms > 0);
    }
    {
        INFO(phase);
        CHECK(duration.cpu_ms > 0);
    }
}

TEST_CASE("FullCacheBenchmark.RestoresRealPrefixesAfterCacheAndSchedulerAdmissions") {
    for (int percent : {0, 30, 60, 90}) {
        INFO(percent);
        // Include a short final history and evict across history boundaries.
        const FullCacheConfig config{
            .pool_pages = 257, .page_size = 4, .request_tokens = 80, .batch_size = 4, .hit_percent = percent};
        FullCacheWorkload workload(config, false, CacheLayout::kSequential);
        for (int repeat = 0; repeat < 3; ++repeat) {
            const auto cache = workload.RunCacheSample();
            const auto scheduler = workload.RunSchedulerSample();
            CHECK(cache.hit_tokens == static_cast<std::uint64_t>(config.HitTokens()) * config.batch_size);
            CHECK(scheduler.hit_tokens == cache.hit_tokens);
            CHECK(cache.evicted_pages == config.EvictedPages());
            CHECK(scheduler.evicted_pages == cache.evicted_pages);
            CHECK(scheduler.admitted == static_cast<std::size_t>(config.batch_size));
            // The cache phases sum one call per request.
            ExpectMeasured(cache.hash, config.batch_size, "hash");
            ExpectMeasured(cache.prepare_keys, config.batch_size, "prepare_keys");
            ExpectMeasured(cache.probe, config.batch_size, "probe");
            ExpectMeasured(cache.admit, config.batch_size, "admit");
            ExpectMeasured(scheduler.submit, 1, "submit");
            ExpectMeasured(scheduler.plan, 1, "plan");
            CHECK(CacheCoordinatorTestAccess::BoundaryTreeMismatches(workload.Coordinator()).empty());
            for (const auto& hashes : workload.Histories()) {
                const auto probe = workload.Coordinator().Prober().ProbePrefix(hashes);
                CHECK(probe.device.num_common_tokens == std::ssize(hashes) * config.page_size);
            }
        }
    }
}

TEST_CASE("FullCacheBenchmark.LifecycleRestoresPrefixesWithAndWithoutEvents") {
    for (bool events : {false, true}) {
        for (int percent : {0, 30, 60, 90}) {
            const FullCacheConfig config{257, 4, 80, 4, percent};
            FullCacheWorkload workload(config, events, CacheLayout::kSequential);
            for (int repeat = 0; repeat < 3; ++repeat) {
                const auto sample = workload.RunLifecycleSample();
                CHECK(sample.published_prompt_pages == config.EvictedPages() - config.batch_size);
                CHECK((sample.stored_event_blocks > 0) == events);
                ExpectMeasured(sample.submit, 1, "submit");
                ExpectMeasured(sample.first_plan, 1, "first_plan");
                ExpectMeasured(sample.advance, 1, "advance");
                ExpectMeasured(sample.publish_plan, 1, "publish_plan");
                ExpectMeasured(sample.finish, 1, "finish");
                ExpectMeasured(sample.cleanup_plan, 1, "cleanup_plan");
                // Without KV events the drain may find nothing to do.
                if (events) {
                    ExpectMeasured(sample.events, 1, "events");
                } else {
                    ExpectConsistent(sample.events, 1, "events");
                }
                CHECK(CacheCoordinatorTestAccess::BoundaryTreeMismatches(workload.Coordinator()).empty());
                for (const auto& hashes : workload.Histories()) {
                    CHECK(workload.Coordinator().Prober().ProbePrefix(hashes).device.num_common_tokens ==
                          std::ssize(hashes) * config.page_size);
                }
            }
        }
    }
}

TEST_CASE("FullCacheBenchmark.ShuffledPhysicalPagesRestoreTheSamePrefixes") {
    for (int percent : {0, 30, 60, 90}) {
        const FullCacheConfig config{257, 4, 80, 4, percent};
        FullCacheWorkload workload(config, true, CacheLayout::kShuffled);
        for (int repeat = 0; repeat < 3; ++repeat) {
            const auto sample = workload.RunLifecycleSample();
            CHECK(sample.published_prompt_pages == config.EvictedPages() - config.batch_size);
            CHECK(CacheCoordinatorTestAccess::BoundaryTreeMismatches(workload.Coordinator()).empty());
            for (const auto& hashes : workload.Histories()) {
                CHECK(workload.Coordinator().Prober().ProbePrefix(hashes).device.num_common_tokens ==
                      std::ssize(hashes) * config.page_size);
            }
        }
    }
}

TEST_CASE("FullCacheBenchmark.AlignsFractionalHitRatesToFullPages") {
    const FullCacheConfig config{
        .pool_pages = 3770160, .page_size = 64, .request_tokens = 131072, .batch_size = 16, .hit_percent = 30};
    CHECK(config.HitTokens() == 39296);
    CHECK(config.EvictedPages() == 22960);
    CHECK_NOTHROW(config.Validate());
    CHECK_THROWS_AS((FullCacheConfig{100, 64, 131072, 16, 30}.Validate()), std::runtime_error);
}

TEST_CASE("DecodeRoundBenchmark.MeasuresRoundsWhoseTablesGrow") {
    // Two tokens per round: every request crosses a page every other round.
    const DecodeRoundConfig config{
        .page_size = 4, .context_tokens = 32, .num_requests = 3, .decode_tokens = 2, .num_rounds = 10};
    DecodeRoundWorkload workload(config);
    const std::int32_t blocks_before = workload.ActiveLcmBlocks();
    const std::int32_t tokens_before = workload.RequestTokens(0);
    for (std::int32_t round = 0; round < config.num_rounds; ++round) {
        INFO(round);
        const DecodeRoundSample sample = workload.RunRound();
        ExpectMeasured(sample.plan, 1, "plan");
        ExpectMeasured(sample.advance, 1, "advance");
    }
    CHECK(workload.RequestTokens(0) == tokens_before + config.num_rounds * config.decode_tokens);
    // 20 more tokens per request: five pages each.
    CHECK(workload.ActiveLcmBlocks() == blocks_before + config.num_requests * 5);
    CHECK_THROWS_AS(workload.RunRound(), std::runtime_error);
}

TEST_CASE("DecodeRoundBenchmark.StaggersPageCrossingsAcrossRequests") {
    const DecodeRoundConfig config{
        .page_size = 16, .context_tokens = 64, .num_requests = 20, .decode_tokens = 1, .num_rounds = 1};
    CHECK(config.PromptTokens(0) == 64);
    CHECK(config.PromptTokens(5) == 69);
    CHECK(config.PromptTokens(16) == 64);
    CHECK_THROWS_AS((DecodeRoundConfig{16, 60, 1, 1, 1}.Validate()), std::runtime_error);
}

TEST_CASE("HostStatsBenchmark.ValidatesCountsAcrossQueryAndMutationSamples") {
    const HostStatsConfig config{.entries_per_group = 64, .num_groups = 4, .pinned_entries = 32};
    HostStatsWorkload workload(config);
    for (int repeat = 0; repeat < 3; ++repeat) {
        const auto query = workload.RunQuerySample(200);
        CHECK(query.host_total_blocks == workload.ExpectedTotalBlocks());
        CHECK(query.host_free_blocks == workload.ExpectedFreeBlocks());
        CHECK(query.host_cached_entries == 256);
        CHECK(query.host_pinned_entries == 32);
        CHECK(query.checksum > 0U);
        ExpectConsistent(query.query, 200, "host_query");

        const auto mutate = workload.RunMutationSample(4);
        CHECK(mutate.host_cached_entries == 256);
        CHECK(mutate.host_pinned_entries == 32);
        CHECK(mutate.checksum > 0U);
        ExpectMeasured(mutate.mutate, 4, "host_mutate");
    }
    CHECK_THROWS_AS((HostStatsConfig{0, 4, 0}.Validate()), std::runtime_error);
    CHECK_THROWS_AS((HostStatsConfig{16, 4, 65}.Validate()), std::runtime_error);
    // Boundary pin count: extra pins go to higher-indexed groups so group 0
    // keeps its tail probe entry unpinned whenever pinned_entries < TotalEntries().
    HostStatsWorkload boundary(HostStatsConfig{.entries_per_group = 4, .num_groups = 4, .pinned_entries = 13});
    const auto boundary_mutate = boundary.RunMutationSample(2);
    CHECK(boundary_mutate.host_cached_entries == 16);
    CHECK(boundary_mutate.host_pinned_entries == 13);
}

TEST_CASE("WaitingQueueBenchmark.DecodesActiveBatchWhileWaitingPromptsStayQueued") {
    for (const auto mode : {WaitingQueueMode::kFullSlots, WaitingQueueMode::kKvFull}) {
        const WaitingQueueConfig config{.active_requests = 4,
                                        .waiting_requests = 16,
                                        .context_tokens = 64,
                                        .decode_tokens = 2,
                                        .num_rounds = 4,
                                        .mode = mode};
        WaitingQueueWorkload workload(config);
        for (int round = 0; round < config.num_rounds; ++round) {
            const auto sample = workload.RunRound();
            ExpectMeasured(sample.plan, 1, "waiting_plan");
            ExpectMeasured(sample.advance, 1, "waiting_advance");
            CHECK(workload.WaitingSize() == 16U);
        }
        CHECK_THROWS_AS(workload.RunRound(), std::runtime_error);
    }
    const WaitingQueueConfig yield_config{.active_requests = 1,
                                          .waiting_requests = 16,
                                          .context_tokens = 256,
                                          .decode_tokens = 1,
                                          .num_rounds = 3,
                                          .mode = WaitingQueueMode::kShortPrefillYield};
    WaitingQueueWorkload yield_workload(yield_config);
    for (int round = 0; round < yield_config.num_rounds; ++round) {
        const auto sample = yield_workload.RunRound();
        ExpectMeasured(sample.plan, 1, "short_prefill_yield_plan");
        ExpectMeasured(sample.advance, 1, "short_prefill_yield_advance");
        CHECK(yield_workload.WaitingSize() == 16U);
    }
    CHECK_THROWS_AS(yield_workload.RunRound(), std::runtime_error);
}

TEST_CASE("WaitingQueueBenchmark.ValidatesSyntheticTokenBudgetsWithoutOverflow") {
    // Waiting requests consume kWaitingPromptTokens (64), not context_tokens.
    CHECK_NOTHROW((WaitingQueueConfig{.active_requests = 1,
                                      .waiting_requests = 16384,
                                      .context_tokens = 131072,
                                      .decode_tokens = 1,
                                      .num_rounds = 1,
                                      .mode = WaitingQueueMode::kFullSlots}
                       .Validate()));
    // 33,554,432 waiting prompts * 64 tokens exceeds INT32_MAX - 1 even with a 16-token active context.
    CHECK_THROWS_AS((WaitingQueueConfig{.active_requests = 1,
                                        .waiting_requests = 33554432,
                                        .context_tokens = 16,
                                        .decode_tokens = 1,
                                        .num_rounds = 1,
                                        .mode = WaitingQueueMode::kFullSlots}
                         .Validate()),
                    std::runtime_error);
    // Extreme round/active/decode bounds must reject cleanly without int32 or int64 overflow.
    const std::int32_t kMaxInt32 = std::numeric_limits<std::int32_t>::max();
    for (const auto mode : {WaitingQueueMode::kFullSlots, WaitingQueueMode::kKvFull}) {
        CHECK_THROWS_AS((WaitingQueueConfig{.active_requests = 1,
                                            .waiting_requests = 1,
                                            .context_tokens = 16,
                                            .decode_tokens = 1,
                                            .num_rounds = kMaxInt32,
                                            .mode = mode}
                             .Validate()),
                        std::runtime_error);
        CHECK_THROWS_AS((WaitingQueueConfig{.active_requests = kMaxInt32,
                                            .waiting_requests = 1,
                                            .context_tokens = 16,
                                            .decode_tokens = kMaxInt32,
                                            .num_rounds = kMaxInt32,
                                            .mode = mode}
                             .Validate()),
                        std::runtime_error);
    }
    CHECK_THROWS_AS((WaitingQueueConfig{.active_requests = 2,
                                        .waiting_requests = 1,
                                        .context_tokens = 16,
                                        .decode_tokens = 1,
                                        .num_rounds = 1,
                                        .mode = WaitingQueueMode::kShortPrefillYield}
                         .Validate()),
                    std::runtime_error);
    CHECK_THROWS_AS((WaitingQueueConfig{.active_requests = 1,
                                        .waiting_requests = 1,
                                        .context_tokens = 16,
                                        .decode_tokens = 1,
                                        .num_rounds = kMaxInt32,
                                        .mode = WaitingQueueMode::kShortPrefillYield}
                         .Validate()),
                    std::runtime_error);
    // Full-slots MaxNewTokens covers setup overshoot + extra page rounds + num_rounds.
    const WaitingQueueConfig small_decode{.active_requests = 1,
                                          .waiting_requests = 1,
                                          .context_tokens = 16,
                                          .decode_tokens = 1,
                                          .num_rounds = 5,
                                          .mode = WaitingQueueMode::kFullSlots};
    CHECK(small_decode.MaxNewTokens() >=
          WaitingQueueConfig::kMaxAdmissionReserveTokens + WaitingQueueConfig::kPageSize + 5);
}

TEST_CASE("HitAndPinnedBenchmark.ReacquiresMirroredHitsAndRejectsAllPinnedPool") {
    const HitAndPinnedConfig hit_config{
        .branches = 8,
        .pages_per_branch = 4,
        .query_pages = 4,
        .mode = HitAndPinnedMode::kHitReacquire,
    };
    HitAndPinnedWorkload hit_workload(hit_config);
    for (int repeat = 0; repeat < 3; ++repeat) {
        const auto sample = hit_workload.RunSample(4);
        CHECK(sample.cached_device_pages == 32);
        CHECK(sample.pinned_device_pages == 0);
        CHECK(sample.potentially_evictable_device_pages == 32);
        CHECK(sample.cached_host_pages == 32);
        CHECK(sample.checksum > 0U);
        ExpectConsistent(sample.step, 1, "hit_reacquire");
    }

    const HitAndPinnedConfig pinned_config{
        .branches = 8,
        .pages_per_branch = 4,
        .query_pages = 2,
        .mode = HitAndPinnedMode::kAllPinnedReject,
    };
    HitAndPinnedWorkload pinned_workload(pinned_config);
    CHECK(pinned_workload.UsesPinnedEntryBound());
    CHECK(pinned_workload.PotentiallyEvictableDevicePages() == 32);
    for (int repeat = 0; repeat < 3; ++repeat) {
        const auto sample = pinned_workload.RunSample(4);
        CHECK(sample.cached_device_pages == 32);
        CHECK(sample.pinned_device_pages == 32);
        // The pinned-entry bound rejects before touching available_order.
        CHECK(sample.potentially_evictable_device_pages == 32);
        CHECK(sample.cached_host_pages == 32);
        CHECK(sample.checksum > 0U);
        ExpectConsistent(sample.step, 1, "all_pinned_reject");
    }

    CHECK_THROWS_AS((HitAndPinnedConfig{0, 4, 4, HitAndPinnedMode::kHitReacquire}.Validate()), std::runtime_error);
    CHECK_THROWS_AS((HitAndPinnedConfig{4, 4, 5, HitAndPinnedMode::kHitReacquire}.Validate()), std::runtime_error);
    CHECK_NOTHROW((HitAndPinnedConfig{4, 4, 5, HitAndPinnedMode::kAllPinnedReject}.Validate()));
    CHECK_NOTHROW((HitAndPinnedConfig{4, 4, 16, HitAndPinnedMode::kAllPinnedReject}.Validate()));
    CHECK_THROWS_AS((HitAndPinnedConfig{4, 4, 17, HitAndPinnedMode::kAllPinnedReject}.Validate()), std::runtime_error);
    CHECK_NOTHROW((HitAndPinnedConfig{4, 4, 5, HitAndPinnedMode::kAllPinnedRejectWriteThrough}.Validate()));
    CHECK_NOTHROW((HitAndPinnedConfig{4, 4, 16, HitAndPinnedMode::kAllPinnedRejectWriteThrough}.Validate()));
    CHECK_THROWS_AS((HitAndPinnedConfig{4, 4, 17, HitAndPinnedMode::kAllPinnedRejectWriteThrough}.Validate()),
                    std::runtime_error);
}

TEST_CASE("HitAndPinnedBenchmark.WriteThroughAllPinnedLazilySuspendsAvailableOrder") {
    for (const HitAndPinnedConfig wt_config : {
             HitAndPinnedConfig{
                 .branches = 8,
                 .pages_per_branch = 4,
                 .query_pages = 2,
                 .mode = HitAndPinnedMode::kAllPinnedRejectWriteThrough,
             },
             // Queries larger than one branch still trigger lazy suspension as
             // long as they fit the total pool capacity.
             HitAndPinnedConfig{
                 .branches = 4,
                 .pages_per_branch = 4,
                 .query_pages = 5,
                 .mode = HitAndPinnedMode::kAllPinnedRejectWriteThrough,
             },
             HitAndPinnedConfig{
                 .branches = 4,
                 .pages_per_branch = 4,
                 .query_pages = 16,
                 .mode = HitAndPinnedMode::kAllPinnedRejectWriteThrough,
             },
         }) {
        INFO(wt_config.query_pages);
        HitAndPinnedWorkload wt_workload(wt_config);
        CHECK_FALSE(wt_workload.UsesPinnedEntryBound());
        CHECK(wt_workload.PotentiallyEvictableDevicePages() == wt_config.TotalPages());
        for (int repeat = 0; repeat < 3; ++repeat) {
            const auto sample = wt_workload.RunSample(4);
            CHECK(sample.cached_device_pages == wt_config.TotalPages());
            CHECK(sample.pinned_device_pages == wt_config.TotalPages());
            // Sample 1 lazily suspends every pinned entry out of
            // available_order so subsequent rejections stay O(groups).
            CHECK(sample.potentially_evictable_device_pages == 0);
            CHECK(sample.cached_host_pages == wt_config.TotalPages());
            CHECK(sample.checksum > 0U);
            ExpectConsistent(sample.step, 1, "all_pinned_reject_write_through");
        }
    }
}

}  // namespace
}  // namespace tokenspeed::benchmark
