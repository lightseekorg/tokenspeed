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

// How a local prefill chunk is cut (scheduler/operations/prefill_chunk.h):
// the junction cut, the bounded-replay budget debit and final-window rule,
// the mixed-mode reserve and the budget a chunk gives way with, all as pure
// arithmetic on the coordinator's facts.

#include "scheduler_test.h"

#include <cstdint>
#include <vector>

#include "cache/core/block_pool.h"
#include "cache/core/cache_types.h"
#include "cache/coordinator/cache_coordinator.h"
#include "scheduler/operations/prefill_chunk.h"

namespace tokenspeed::test {
namespace {

TEST_CASE("ChunkKeepingFinalWindowTest.NeverLeavesAShortFinalChunk") {
    constexpr std::int32_t kW = 8;
    // Completing chunk: unchanged.
    CHECK(ChunkKeepingFinalWindow(30, 30, kW) == 30);
    // Remainder at least a window: unchanged.
    CHECK(ChunkKeepingFinalWindow(64, 72, kW) == 64);
    CHECK(ChunkKeepingFinalWindow(64, 100, kW) == 64);
    // Remainder inside (0, W): shorten so exactly W remain.
    CHECK(ChunkKeepingFinalWindow(64, 70, kW) == 62);
    CHECK(ChunkKeepingFinalWindow(10, 11, kW) == 3);
    // Everything left must go in one chunk and does not fit: wait.
    CHECK(ChunkKeepingFinalWindow(4, 6, kW) == 0);
    CHECK(ChunkKeepingFinalWindow(0, 6, kW) == 0);
    // No replayable group: identity.
    CHECK(ChunkKeepingFinalWindow(64, 70, 0) == 64);
}

// full (closed, g=4) + replayable swa (window 8) + replayable tail (window 2):
// the coordinator's replay window is the largest replayable window, 8.
std::vector<CacheGroupSpec> ReplayableSpecs() {
    return {
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
        CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                       .sliding_window = 8,
                       .replayable = true,
                       .cache_blocks_per_lcm_block = 1,
                       .block_granularity = 4},
        CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                       .sliding_window = 2,
                       .replayable = true,
                       .cache_blocks_per_lcm_block = 1,
                       .block_granularity = 2}};
}

std::vector<CacheGroupSpec> FullOnlySpecs() {
    return {CacheGroupSpec{
        .attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4}};
}

TEST_CASE("CoordinatorReplayTest.WindowIsTheLargestDeclaredAndAHitReplaysAtMostAWindow") {
    BlockPool pool(16, {1, 1, 1});
    const CacheCoordinator coord =
        MakeCoordinator(ReplayableSpecs(), 4, pool, /*enable_l3_storage=*/false, nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr, false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    CHECK(coord.ReplayWindowTokens() == 8);
    CHECK(coord.ReplayTokens(0) == 0);
    CHECK(coord.ReplayTokens(5) == 5);
    CHECK(coord.ReplayTokens(8) == 8);
    CHECK(coord.ReplayTokens(64) == 8);

    BlockPool plain_pool(16, {1});
    const CacheCoordinator plain =
        MakeCoordinator(FullOnlySpecs(), 4, plain_pool, /*enable_l3_storage=*/false, nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr, false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    CHECK(plain.ReplayWindowTokens() == 0);
    CHECK(plain.ReplayTokens(64) == 0);
}

TEST_CASE("PrefillChunkTokensTest.DebitsTheHitReplayAndKeepsTheFinalWindow") {
    BlockPool pool(64, {1, 1, 1});
    const CacheCoordinator coord =
        MakeCoordinator(ReplayableSpecs(), 4, pool, /*enable_l3_storage=*/false, nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr, false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    // A hit at 16 re-feeds 8 tokens first: 40 of budget leave 32 for new
    // tokens; a hit shorter than the window re-feeds only itself.
    CHECK(PrefillChunkTokens(coord, /*first_pos=*/16, /*resumes_hit=*/true, 100, 40, 0) == 32);
    CHECK(PrefillChunkTokens(coord, /*first_pos=*/4, /*resumes_hit=*/true, 100, 40, 0) == 36);
    // Nothing left for a new token: wait for a fresher budget.
    CHECK(PrefillChunkTokens(coord, /*first_pos=*/16, /*resumes_hit=*/true, 100, 8, 0) == 0);
    // A later chunk starts where the previous one ended and re-feeds nothing.
    CHECK(PrefillChunkTokens(coord, /*first_pos=*/16, /*resumes_hit=*/false, 100, 40, 0) == 40);
    // The final chunk is never shorter than the window: 70 unscheduled under
    // a budget of 64 leaves 62 so that 8 remain; the remainder itself fits.
    CHECK(PrefillChunkTokens(coord, /*first_pos=*/0, /*resumes_hit=*/true, 70, 64, 0) == 62);
    CHECK(PrefillChunkTokens(coord, /*first_pos=*/62, /*resumes_hit=*/false, 8, 64, 0) == 8);
    // A junction cuts the chunk at any token, under the debited budget.
    CHECK(PrefillChunkTokens(coord, /*first_pos=*/16, /*resumes_hit=*/true, 100, 40, /*junction_tokens=*/27) == 11);
    // A junction inside the final window cannot be honored without leaving a
    // short final chunk: the chunk passes it and completes the prompt instead
    // of waiting forever; when the whole remainder does not fit the budget
    // yet, it waits like any other final window.
    CHECK(PrefillChunkTokens(coord, /*first_pos=*/48, /*resumes_hit=*/false, /*unscheduled=*/8, 64,
                             /*junction_tokens=*/52) == 8);
    CHECK(PrefillChunkTokens(coord, /*first_pos=*/48, /*resumes_hit=*/false, /*unscheduled=*/8, 6,
                             /*junction_tokens=*/52) == 0);

    // Without replayable groups the helper is min(budget, unscheduled), cut
    // at a pending junction.
    BlockPool plain_pool(16, {1});
    const CacheCoordinator plain =
        MakeCoordinator(FullOnlySpecs(), 4, plain_pool, /*enable_l3_storage=*/false, nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr, false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    CHECK(PrefillChunkTokens(plain, 16, true, 100, 40, 0) == 40);
    CHECK(PrefillChunkTokens(plain, 16, true, 30, 40, 0) == 30);
    CHECK(PrefillChunkTokens(plain, 16, false, 100, 40, /*junction_tokens=*/21) == 5);
    {
        INFO("a junction already passed");
        CHECK(PrefillChunkTokens(plain, 21, false, 95, 40, /*junction_tokens=*/21) == 40);
    }
    // A State group adds no alignment: chunks are cut by budget alone.
    BlockPool state_pool(16, {1, 1});
    const std::vector<CacheGroupSpec> with_state = {
        FullOnlySpecs()[0],
        CacheGroupSpec{.attn_kind = AttnKind::kState,
                       .sliding_window = 0,
                       .cache_blocks_per_lcm_block = 1,
                       .block_granularity = 0},
    };
    const CacheCoordinator hybrid =
        MakeCoordinator(with_state, 4, state_pool, /*enable_l3_storage=*/false, nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr, false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    CHECK(PrefillChunkTokens(hybrid, 3, false, 100, 7, 0) == 7);
    CHECK(PrefillChunkTokens(hybrid, 3, false, 5, 7, 0) == 5);
}

// A chunk that cannot finish gives way to whole prompts behind it
// (SchedulerConfig::prefill_chunk_yield_tokens): it ends on the last page at
// least the yielded tokens before its budget's end.
TEST_CASE("YieldingChunkBudgetTest.AChunkThatCannotFinishEndsOnAPageBeforeTheYield") {
    BlockPool plain_pool(16, {1});
    const CacheCoordinator plain =
        MakeCoordinator(FullOnlySpecs(), 4, plain_pool, /*enable_l3_storage=*/false, nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr, false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    // (first_pos, resumes_hit, unscheduled, budget, yield)
    {
        INFO("nothing to yield");
        CHECK(YieldingChunkBudget(plain, 16, false, 100, 40, 0) == 40);
    }
    {
        INFO("the chunk finishes within the budget");
        CHECK(YieldingChunkBudget(plain, 16, false, 40, 40, 12) == 40);
    }
    {
        INFO("16 + 40 - 10 = 46, down to the page at 44");
        CHECK(YieldingChunkBudget(plain, 16, false, 100, 40, 10) == 28);
    }
    {
        INFO("a whole page yields exactly");
        CHECK(YieldingChunkBudget(plain, 16, false, 100, 40, 8) == 32);
    }
    {
        INFO("from inside a page, still ending at 44");
        CHECK(YieldingChunkBudget(plain, 17, false, 100, 40, 10) == 27);
    }
    {
        INFO("a hit's first chunk without replay");
        CHECK(YieldingChunkBudget(plain, 0, true, 100, 40, 10) == 28);
    }
    // A cut leaving less than a page of new tokens takes the whole budget.
    CHECK(YieldingChunkBudget(plain, 16, false, 100, 8, 4) == 4);
    {
        INFO("17 + 8 - 4 = 21: the page at 20 leaves 3");
        CHECK(YieldingChunkBudget(plain, 17, false, 100, 8, 4) == 8);
    }
    CHECK(YieldingChunkBudget(plain, 16, false, 100, 8, 8) == 8);
    // Every end such a budget allows is a page for PrefillChunkTokens too.
    CHECK(PrefillChunkTokens(plain, 17, false, 100, YieldingChunkBudget(plain, 17, false, 100, 40, 10), 0) == 27);

    // A hit's replay window comes out of the budget first: it counts towards
    // whether the chunk finishes, and the window rides on top of the new
    // tokens that end on a page.
    BlockPool pool(64, {1, 1, 1});
    const CacheCoordinator replay =
        MakeCoordinator(ReplayableSpecs(), 4, pool, /*enable_l3_storage=*/false, nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr, false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    {
        INFO("36 + 8 replayed > 40: 16 + 40 - 8 - 10 = 38");
        CHECK(YieldingChunkBudget(replay, 16, true, 36, 40, 10) == 28);
    }
    {
        INFO("ends on the page at 36");
        CHECK(PrefillChunkTokens(replay, 16, true, 36, 28, 0) == 20);
    }
    {
        INFO("32 + 8 replayed fit");
        CHECK(YieldingChunkBudget(replay, 16, true, 32, 40, 10) == 40);
    }
    {
        INFO("a later chunk replays nothing");
        CHECK(YieldingChunkBudget(replay, 16, false, 100, 40, 10) == 28);
    }
    // The least a chunk computes here is MinPrefillChunkTokens = 16.
    {
        INFO("16 new tokens, 32 - 16");
        CHECK(YieldingChunkBudget(replay, 16, true, 100, 36, 10) == 24);
    }
    {
        INFO("12 new tokens would be too few");
        CHECK(YieldingChunkBudget(replay, 16, true, 100, 36, 14) == 36);
    }

    // Restricted State groups: a chunk holds whole checkpoint segments.
    std::vector<CacheGroupSpec> restricted = FullOnlySpecs();
    restricted.push_back(CacheGroupSpec{.attn_kind = AttnKind::kState,
                                        .cache_blocks_per_lcm_block = 1,
                                        .block_granularity = 0,
                                        .checkpoint_granularity = 8});
    BlockPool restricted_pool(16, {1, 1});
    const CacheCoordinator aligned = MakeCoordinator(restricted, 4, restricted_pool, /*enable_l3_storage=*/false,
                                                     nullptr, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr, false,
                                                     /*write_back_evictions=*/false,
                                                     /*checkpoint_retention_requests=*/0);
    {
        INFO("8 + 40 - 10 = 38, down to the segment at 32");
        CHECK(YieldingChunkBudget(aligned, 8, false, 100, 40, 10) == 24);
    }
    CHECK(PrefillChunkTokens(aligned, 8, false, 100, 24, 0) == 24);
    {
        INFO("one segment");
        CHECK(YieldingChunkBudget(aligned, 8, false, 100, 16, 8) == 8);
    }
    {
        INFO("less than a segment: the whole budget");
        CHECK(YieldingChunkBudget(aligned, 8, false, 100, 16, 9) == 16);
    }
}

TEST_CASE("MaxYieldTokensTest.MatchesLargestYieldAcceptedByYieldingChunkBudget") {
    const auto check_exact_bound = [](const CacheCoordinator& coord, std::int32_t first_pos, bool resumes_hit,
                                      std::int32_t unscheduled, std::int32_t budget, std::int32_t expected) {
        INFO("first_pos=" << first_pos << " resumes_hit=" << resumes_hit << " unscheduled=" << unscheduled
                          << " budget=" << budget);
        const std::int32_t max_yield = MaxYieldTokens(coord, first_pos, resumes_hit, unscheduled, budget);
        CHECK(max_yield == expected);
        if (max_yield > 0) {
            const std::int32_t chunk_budget =
                YieldingChunkBudget(coord, first_pos, resumes_hit, unscheduled, budget, max_yield);
            CHECK(chunk_budget < budget);
            CHECK(budget - chunk_budget >= max_yield);
        }
        CHECK(YieldingChunkBudget(coord, first_pos, resumes_hit, unscheduled, budget, max_yield + 1) == budget);
    };

    BlockPool plain_pool(16, {1});
    const CacheCoordinator plain =
        MakeCoordinator(FullOnlySpecs(), 4, plain_pool, /*enable_l3_storage=*/false, nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr, false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    // Partially spent round: 12 tokens left with 4-token pages yields at most 8.
    check_exact_bound(plain, /*first_pos=*/0, /*resumes_hit=*/true, /*unscheduled=*/40, /*budget=*/12, 8);
    // Only one page left: cannot yield without dropping below one page.
    check_exact_bound(plain, /*first_pos=*/0, /*resumes_hit=*/true, /*unscheduled=*/40, /*budget=*/4, 0);
    // Unaligned first_pos=17, align=4: min_end=24, so 17 + 12 - 24 = 5.
    check_exact_bound(plain, /*first_pos=*/17, /*resumes_hit=*/false, /*unscheduled=*/100, /*budget=*/12, 5);
    // Unaligned first_pos=17, budget=8: min_end=24, 17 + 8 - 24 = 1.
    check_exact_bound(plain, /*first_pos=*/17, /*resumes_hit=*/false, /*unscheduled=*/100, /*budget=*/8, 1);
    // Finishes within budget: cannot yield.
    check_exact_bound(plain, /*first_pos=*/16, /*resumes_hit=*/false, /*unscheduled=*/12, /*budget=*/12, 0);

    // Replayable SWA (window=8, page=4, MinPrefillChunkTokens=16):
    // hit at 16 replays 8 tokens and keeps >= 16 new tokens (min_end=32).
    BlockPool pool(64, {1, 1, 1});
    const CacheCoordinator replay =
        MakeCoordinator(ReplayableSpecs(), 4, pool, /*enable_l3_storage=*/false, nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr, false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    check_exact_bound(replay, /*first_pos=*/16, /*resumes_hit=*/true, /*unscheduled=*/100, /*budget=*/36, 12);
    check_exact_bound(replay, /*first_pos=*/16, /*resumes_hit=*/true, /*unscheduled=*/100, /*budget=*/24, 0);
    check_exact_bound(replay, /*first_pos=*/16, /*resumes_hit=*/true, /*unscheduled=*/32, /*budget=*/40, 0);

    // Restricted State checkpoint granularity (align=lcm(4, 8)=8).
    std::vector<CacheGroupSpec> restricted = FullOnlySpecs();
    restricted.push_back(CacheGroupSpec{.attn_kind = AttnKind::kState,
                                        .cache_blocks_per_lcm_block = 1,
                                        .block_granularity = 0,
                                        .checkpoint_granularity = 8});
    BlockPool restricted_pool(16, {1, 1});
    const CacheCoordinator aligned = MakeCoordinator(restricted, 4, restricted_pool, /*enable_l3_storage=*/false,
                                                     nullptr, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr, false,
                                                     /*write_back_evictions=*/false,
                                                     /*checkpoint_retention_requests=*/0);
    check_exact_bound(aligned, /*first_pos=*/8, /*resumes_hit=*/false, /*unscheduled=*/100, /*budget=*/16, 8);
    check_exact_bound(aligned, /*first_pos=*/8, /*resumes_hit=*/false, /*unscheduled=*/100, /*budget=*/8, 0);
}

TEST_CASE("PrefillStateCheckpointTest.LongPromptsLeaveAReusablePageBeforeTheirReplayTail") {
    auto specs = FullOnlySpecs();
    specs.push_back(
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0});
    BlockPool pool(64, {1, 1});
    const CacheCoordinator hybrid = MakeCoordinator(specs, 4, pool, false, nullptr, /*disk_pool=*/nullptr, nullptr,
                                                    false, /*write_back_evictions=*/false,
                                                    /*checkpoint_retention_requests=*/0);
    CHECK(PrefillStateCheckpointTokens(hybrid, 26, 8, 0) == 24);
    {
        INFO("leave the last logits token");
        CHECK(PrefillStateCheckpointTokens(hybrid, 24, 8, 0) == 20);
    }
    {
        INFO("a prompt within one budget needs none");
        CHECK(PrefillStateCheckpointTokens(hybrid, 8, 8, 0) == 0);
    }
    {
        INFO("leave the configured replay tail");
        CHECK(PrefillStateCheckpointTokens(hybrid, 26, 8, 7) == 16);
    }
    {
        INFO("no positive checkpoint fits");
        CHECK(PrefillStateCheckpointTokens(hybrid, 4, 2, 8) == 0);
    }

    BlockPool plain_pool(64, {1});
    const CacheCoordinator plain =
        MakeCoordinator(FullOnlySpecs(), 4, plain_pool, false, nullptr, /*disk_pool=*/nullptr, nullptr, false,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    {
        INFO("no State group, no checkpoint");
        CHECK(PrefillStateCheckpointTokens(plain, 26, 8, 0) == 0);
    }

    auto replay_specs = ReplayableSpecs();
    replay_specs.push_back(specs.back());
    BlockPool replay_pool(64, {1, 1, 1, 1});
    const CacheCoordinator replay = MakeCoordinator(replay_specs, 4, replay_pool, false, nullptr, /*disk_pool=*/nullptr,
                                                    nullptr, false, /*write_back_evictions=*/false,
                                                    /*checkpoint_retention_requests=*/0);
    {
        INFO("leave the largest replayable window");
        CHECK(PrefillStateCheckpointTokens(replay, 30, 16, 0) == 20);
    }
}

TEST_CASE("MinPrefillChunkTokensTest.ReservesReplayPlusAWindowOrPage") {
    BlockPool pool(16, {1, 1, 1});
    // W = 8 > P = 4: replay plus another window.
    CHECK(MinPrefillChunkTokens(MakeCoordinator(ReplayableSpecs(), 4, pool, /*enable_l3_storage=*/false, nullptr,
                                                /*disk_pool=*/nullptr,
                                                /*snapshot_pool=*/nullptr, false, /*write_back_evictions=*/false,
                                                /*checkpoint_retention_requests=*/0)) == 16);
    // W = 8 < P = 16: replay plus one prefix page, so an aligned chunk fits.
    BlockPool wide_pool(16, {1, 1, 1});
    CHECK(MinPrefillChunkTokens(MakeCoordinator(ReplayableSpecs(), 16, wide_pool, /*enable_l3_storage=*/false, nullptr,
                                                /*disk_pool=*/nullptr,
                                                /*snapshot_pool=*/nullptr, false, /*write_back_evictions=*/false,
                                                /*checkpoint_retention_requests=*/0)) == 24);
    BlockPool plain_pool(16, {1});
    CHECK(MinPrefillChunkTokens(MakeCoordinator(FullOnlySpecs(), 4, plain_pool, /*enable_l3_storage=*/false, nullptr,
                                                /*disk_pool=*/nullptr,
                                                /*snapshot_pool=*/nullptr, false, /*write_back_evictions=*/false,
                                                /*checkpoint_retention_requests=*/0)) == 0);
    // A State group reserves nothing: its chunks are cut by budget alone.
    BlockPool state_pool(16, {1, 1});
    const std::vector<CacheGroupSpec> with_state = {
        FullOnlySpecs()[0],
        CacheGroupSpec{.attn_kind = AttnKind::kState,
                       .sliding_window = 0,
                       .cache_blocks_per_lcm_block = 1,
                       .block_granularity = 0},
    };
    CHECK(MinPrefillChunkTokens(MakeCoordinator(with_state, 4, state_pool, /*enable_l3_storage=*/false, nullptr,
                                                /*disk_pool=*/nullptr,
                                                /*snapshot_pool=*/nullptr, false, /*write_back_evictions=*/false,
                                                /*checkpoint_retention_requests=*/0)) == 0);
}

}  // namespace
}  // namespace tokenspeed::test
