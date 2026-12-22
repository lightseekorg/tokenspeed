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
    EXPECT_GE(duration.wall_ms, 0) << phase;
    EXPECT_GE(duration.cpu_ms, 0) << phase;
    EXPECT_LE(duration.cpu_ms, duration.wall_ms + calls * kClockReadsMs) << phase;
}

// As ExpectConsistent, for calls that do real work, so both clocks advance.
void ExpectMeasured(const Duration& duration, int calls, const char* phase) {
    ExpectConsistent(duration, calls, phase);
    EXPECT_GT(duration.wall_ms, 0) << phase;
    EXPECT_GT(duration.cpu_ms, 0) << phase;
}

TEST(FullCacheBenchmark, RestoresRealPrefixesAfterCacheAndSchedulerAdmissions) {
    for (int percent : {0, 30, 60, 90}) {
        SCOPED_TRACE(percent);
        // Include a short final history and evict across history boundaries.
        const FullCacheConfig config{
            .pool_pages = 257, .page_size = 4, .request_tokens = 80, .batch_size = 4, .hit_percent = percent};
        FullCacheWorkload workload(config, false, CacheLayout::kSequential);
        for (int repeat = 0; repeat < 3; ++repeat) {
            const auto cache = workload.RunCacheSample();
            const auto scheduler = workload.RunSchedulerSample();
            EXPECT_EQ(cache.hit_tokens, static_cast<std::uint64_t>(config.HitTokens()) * config.batch_size);
            EXPECT_EQ(scheduler.hit_tokens, cache.hit_tokens);
            EXPECT_EQ(cache.evicted_pages, config.EvictedPages());
            EXPECT_EQ(scheduler.evicted_pages, cache.evicted_pages);
            EXPECT_EQ(scheduler.admitted, config.batch_size);
            // The cache phases sum one call per request.
            ExpectMeasured(cache.hash, config.batch_size, "hash");
            ExpectMeasured(cache.prepare_keys, config.batch_size, "prepare_keys");
            ExpectMeasured(cache.probe, config.batch_size, "probe");
            ExpectMeasured(cache.admit, config.batch_size, "admit");
            ExpectMeasured(scheduler.submit, 1, "submit");
            ExpectMeasured(scheduler.plan, 1, "plan");
            EXPECT_TRUE(CacheCoordinatorTestAccess::BoundaryTreeMismatches(workload.Coordinator()).empty());
            for (const auto& hashes : workload.Histories()) {
                const auto probe = workload.Coordinator().Prober().ProbePrefix(hashes);
                EXPECT_EQ(probe.device.num_common_tokens, hashes.size() * config.page_size);
            }
        }
    }
}

TEST(FullCacheBenchmark, LifecycleRestoresPrefixesWithAndWithoutEvents) {
    for (bool events : {false, true}) {
        for (int percent : {0, 30, 60, 90}) {
            const FullCacheConfig config{257, 4, 80, 4, percent};
            FullCacheWorkload workload(config, events, CacheLayout::kSequential);
            for (int repeat = 0; repeat < 3; ++repeat) {
                const auto sample = workload.RunLifecycleSample();
                EXPECT_EQ(sample.published_prompt_pages, config.EvictedPages() - config.batch_size);
                EXPECT_EQ(sample.stored_event_blocks > 0, events);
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
                EXPECT_TRUE(CacheCoordinatorTestAccess::BoundaryTreeMismatches(workload.Coordinator()).empty());
                for (const auto& hashes : workload.Histories()) {
                    EXPECT_EQ(workload.Coordinator().Prober().ProbePrefix(hashes).device.num_common_tokens,
                              hashes.size() * config.page_size);
                }
            }
        }
    }
}

TEST(FullCacheBenchmark, ShuffledPhysicalPagesRestoreTheSamePrefixes) {
    for (int percent : {0, 30, 60, 90}) {
        const FullCacheConfig config{257, 4, 80, 4, percent};
        FullCacheWorkload workload(config, true, CacheLayout::kShuffled);
        for (int repeat = 0; repeat < 3; ++repeat) {
            const auto sample = workload.RunLifecycleSample();
            EXPECT_EQ(sample.published_prompt_pages, config.EvictedPages() - config.batch_size);
            EXPECT_TRUE(CacheCoordinatorTestAccess::BoundaryTreeMismatches(workload.Coordinator()).empty());
            for (const auto& hashes : workload.Histories()) {
                EXPECT_EQ(workload.Coordinator().Prober().ProbePrefix(hashes).device.num_common_tokens,
                          hashes.size() * config.page_size);
            }
        }
    }
}

TEST(FullCacheBenchmark, AlignsFractionalHitRatesToFullPages) {
    const FullCacheConfig config{
        .pool_pages = 3770160, .page_size = 64, .request_tokens = 131072, .batch_size = 16, .hit_percent = 30};
    EXPECT_EQ(config.HitTokens(), 39296);
    EXPECT_EQ(config.EvictedPages(), 22960);
    EXPECT_NO_THROW(config.Validate());
    EXPECT_THROW((FullCacheConfig{100, 64, 131072, 16, 30}.Validate()), std::runtime_error);
}

TEST(DecodeRoundBenchmark, MeasuresRoundsWhoseTablesGrow) {
    // Two tokens per round: every request crosses a page every other round.
    const DecodeRoundConfig config{
        .page_size = 4, .context_tokens = 32, .num_requests = 3, .decode_tokens = 2, .num_rounds = 10};
    DecodeRoundWorkload workload(config);
    const std::int32_t blocks_before = workload.ActiveLcmBlocks();
    const std::int32_t tokens_before = workload.RequestTokens(0);
    for (std::int32_t round = 0; round < config.num_rounds; ++round) {
        SCOPED_TRACE(round);
        const DecodeRoundSample sample = workload.RunRound();
        ExpectMeasured(sample.plan, 1, "plan");
        ExpectMeasured(sample.advance, 1, "advance");
    }
    EXPECT_EQ(workload.RequestTokens(0), tokens_before + config.num_rounds * config.decode_tokens);
    // 20 more tokens per request: five pages each.
    EXPECT_EQ(workload.ActiveLcmBlocks(), blocks_before + config.num_requests * 5);
    EXPECT_THROW(workload.RunRound(), std::runtime_error);
}

TEST(DecodeRoundBenchmark, StaggersPageCrossingsAcrossRequests) {
    const DecodeRoundConfig config{
        .page_size = 16, .context_tokens = 64, .num_requests = 20, .decode_tokens = 1, .num_rounds = 1};
    EXPECT_EQ(config.PromptTokens(0), 64);
    EXPECT_EQ(config.PromptTokens(5), 69);
    EXPECT_EQ(config.PromptTokens(16), 64);
    EXPECT_THROW((DecodeRoundConfig{16, 60, 1, 1, 1}.Validate()), std::runtime_error);
}

TEST(HostStatsBenchmark, ValidatesCountsAcrossQueryAndMutationSamples) {
    const HostStatsConfig config{.entries_per_group = 64, .num_groups = 4, .pinned_entries = 32};
    HostStatsWorkload workload(config);
    for (int repeat = 0; repeat < 3; ++repeat) {
        const auto query = workload.RunQuerySample(200);
        EXPECT_EQ(query.host_total_blocks, workload.ExpectedTotalBlocks());
        EXPECT_EQ(query.host_free_blocks, workload.ExpectedFreeBlocks());
        EXPECT_EQ(query.host_cached_entries, 256);
        EXPECT_EQ(query.host_pinned_entries, 32);
        EXPECT_GT(query.checksum, 0U);
        ExpectConsistent(query.query, 200, "host_query");

        const auto mutate = workload.RunMutationSample(4);
        EXPECT_EQ(mutate.host_cached_entries, 256);
        EXPECT_EQ(mutate.host_pinned_entries, 32);
        EXPECT_GT(mutate.checksum, 0U);
        ExpectMeasured(mutate.mutate, 4, "host_mutate");
    }
    EXPECT_THROW((HostStatsConfig{0, 4, 0}.Validate()), std::runtime_error);
    EXPECT_THROW((HostStatsConfig{16, 4, 65}.Validate()), std::runtime_error);
    // Boundary pin count: extra pins go to higher-indexed groups so group 0
    // keeps its tail probe entry unpinned whenever pinned_entries < TotalEntries().
    HostStatsWorkload boundary(HostStatsConfig{.entries_per_group = 4, .num_groups = 4, .pinned_entries = 13});
    const auto boundary_mutate = boundary.RunMutationSample(2);
    EXPECT_EQ(boundary_mutate.host_cached_entries, 16);
    EXPECT_EQ(boundary_mutate.host_pinned_entries, 13);
}

TEST(WaitingQueueBenchmark, DecodesActiveBatchWhileWaitingPromptsStayQueued) {
    for (const auto mode : {WaitingQueueMode::kFullSlots, WaitingQueueMode::kKvFull, WaitingQueueMode::kKvOneFreePage,
                            WaitingQueueMode::kShortPrefillKvFull}) {
        const WaitingQueueConfig config{.active_requests = 4,
                                        .waiting_requests = 16,
                                        .context_tokens = 64,
                                        .decode_tokens = 2,
                                        .num_rounds = 4,
                                        .mode = mode};
        WaitingQueueWorkload workload(config);
        for (int round = 0; round < config.num_rounds; ++round) {
            const auto sample = mode == WaitingQueueMode::kKvOneFreePage        ? workload.RunKvOneFreePageRound()
                                : mode == WaitingQueueMode::kShortPrefillKvFull ? workload.RunShortPrefillKvFullRound()
                                                                                : workload.RunRound();
            ExpectMeasured(sample.plan, 1, "waiting_plan");
            ExpectMeasured(sample.advance, 1, "waiting_advance");
            EXPECT_EQ(workload.WaitingSize(), 16U);
        }
        EXPECT_THROW(workload.RunRound(), std::runtime_error);
    }
}

TEST(WaitingQueueBenchmark, ValidatesSyntheticTokenBudgetsWithoutOverflow) {
    // Waiting requests consume kWaitingPromptTokens (64), not context_tokens.
    EXPECT_NO_THROW((WaitingQueueConfig{.active_requests = 1,
                                        .waiting_requests = 16384,
                                        .context_tokens = 131072,
                                        .decode_tokens = 1,
                                        .num_rounds = 1,
                                        .mode = WaitingQueueMode::kFullSlots}
                         .Validate()));
    // 33,554,432 waiting prompts * 64 tokens exceeds INT32_MAX - 1 even with a 16-token active context.
    EXPECT_THROW((WaitingQueueConfig{.active_requests = 1,
                                     .waiting_requests = 33554432,
                                     .context_tokens = 16,
                                     .decode_tokens = 1,
                                     .num_rounds = 1,
                                     .mode = WaitingQueueMode::kFullSlots}
                      .Validate()),
                 std::runtime_error);
    // Extreme round/active/decode bounds must reject cleanly without int32 or int64 overflow.
    const std::int32_t kMaxInt32 = std::numeric_limits<std::int32_t>::max();
    for (const auto mode : {WaitingQueueMode::kFullSlots, WaitingQueueMode::kKvFull, WaitingQueueMode::kKvOneFreePage,
                            WaitingQueueMode::kShortPrefillKvFull}) {
        EXPECT_THROW((WaitingQueueConfig{.active_requests = 1,
                                         .waiting_requests = 1,
                                         .context_tokens = 16,
                                         .decode_tokens = 1,
                                         .num_rounds = kMaxInt32,
                                         .mode = mode}
                          .Validate()),
                     std::runtime_error);
        EXPECT_THROW((WaitingQueueConfig{.active_requests = kMaxInt32,
                                         .waiting_requests = 1,
                                         .context_tokens = 16,
                                         .decode_tokens = kMaxInt32,
                                         .num_rounds = kMaxInt32,
                                         .mode = mode}
                          .Validate()),
                     std::runtime_error);
    }
    // Full-slots MaxNewTokens covers setup overshoot + extra page rounds + num_rounds.
    const WaitingQueueConfig small_decode{.active_requests = 1,
                                          .waiting_requests = 1,
                                          .context_tokens = 16,
                                          .decode_tokens = 1,
                                          .num_rounds = 5,
                                          .mode = WaitingQueueMode::kFullSlots};
    EXPECT_GE(small_decode.MaxNewTokens(),
              WaitingQueueConfig::kMaxAdmissionReserveTokens + WaitingQueueConfig::kPageSize + 5);
}

TEST(HitAndPinnedBenchmark, ReacquiresMirroredHitsAndRejectsAllPinnedPool) {
    const HitAndPinnedConfig hit_config{
        .branches = 8,
        .pages_per_branch = 4,
        .query_pages = 4,
        .mode = HitAndPinnedMode::kHitReacquire,
    };
    HitAndPinnedWorkload hit_workload(hit_config);
    for (int repeat = 0; repeat < 3; ++repeat) {
        const auto sample = hit_workload.RunSample(4);
        EXPECT_EQ(sample.cached_device_pages, 32);
        EXPECT_EQ(sample.pinned_device_pages, 0);
        EXPECT_EQ(sample.potentially_evictable_device_pages, 32);
        EXPECT_EQ(sample.cached_host_pages, 32);
        EXPECT_GT(sample.checksum, 0U);
        ExpectConsistent(sample.step, 1, "hit_reacquire");
    }

    const HitAndPinnedConfig pinned_config{
        .branches = 8,
        .pages_per_branch = 4,
        .query_pages = 2,
        .mode = HitAndPinnedMode::kAllPinnedReject,
    };
    HitAndPinnedWorkload pinned_workload(pinned_config);
    EXPECT_TRUE(pinned_workload.ReusesDevicePins());
    EXPECT_EQ(pinned_workload.PotentiallyEvictableDevicePages(), 32);
    for (int repeat = 0; repeat < 3; ++repeat) {
        const auto sample = pinned_workload.RunSample(4);
        EXPECT_EQ(sample.cached_device_pages, 32);
        EXPECT_EQ(sample.pinned_device_pages, 32);
        // Write-back with pin reuse short-circuits via pinned counters before
        // touching available_order.
        EXPECT_EQ(sample.potentially_evictable_device_pages, 32);
        EXPECT_EQ(sample.cached_host_pages, 32);
        EXPECT_GT(sample.checksum, 0U);
        ExpectConsistent(sample.step, 1, "all_pinned_reject");
    }

    EXPECT_THROW((HitAndPinnedConfig{0, 4, 4, HitAndPinnedMode::kHitReacquire}.Validate()), std::runtime_error);
    EXPECT_THROW((HitAndPinnedConfig{4, 4, 5, HitAndPinnedMode::kHitReacquire}.Validate()), std::runtime_error);
    EXPECT_NO_THROW((HitAndPinnedConfig{4, 4, 5, HitAndPinnedMode::kAllPinnedReject}.Validate()));
    EXPECT_NO_THROW((HitAndPinnedConfig{4, 4, 16, HitAndPinnedMode::kAllPinnedReject}.Validate()));
    EXPECT_THROW((HitAndPinnedConfig{4, 4, 17, HitAndPinnedMode::kAllPinnedReject}.Validate()), std::runtime_error);
    EXPECT_NO_THROW((HitAndPinnedConfig{4, 4, 5, HitAndPinnedMode::kAllPinnedRejectWriteThrough}.Validate()));
    EXPECT_NO_THROW((HitAndPinnedConfig{4, 4, 16, HitAndPinnedMode::kAllPinnedRejectWriteThrough}.Validate()));
    EXPECT_THROW((HitAndPinnedConfig{4, 4, 17, HitAndPinnedMode::kAllPinnedRejectWriteThrough}.Validate()),
                 std::runtime_error);
}

TEST(HitAndPinnedBenchmark, WriteThroughAllPinnedLazilySuspendsAvailableOrder) {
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
        SCOPED_TRACE(wt_config.query_pages);
        HitAndPinnedWorkload wt_workload(wt_config);
        EXPECT_FALSE(wt_workload.ReusesDevicePins());
        EXPECT_EQ(wt_workload.PotentiallyEvictableDevicePages(), wt_config.TotalPages());
        for (int repeat = 0; repeat < 3; ++repeat) {
            const auto sample = wt_workload.RunSample(4);
            EXPECT_EQ(sample.cached_device_pages, wt_config.TotalPages());
            EXPECT_EQ(sample.pinned_device_pages, wt_config.TotalPages());
            // Without pin reuse, sample 1 lazily suspends every pinned entry out of
            // available_order so subsequent rejections stay O(groups).
            EXPECT_EQ(sample.potentially_evictable_device_pages, 0);
            EXPECT_EQ(sample.cached_host_pages, wt_config.TotalPages());
            EXPECT_GT(sample.checksum, 0U);
            ExpectConsistent(sample.step, 1, "all_pinned_reject_write_through");
        }
    }
}

}  // namespace
}  // namespace tokenspeed::benchmark
