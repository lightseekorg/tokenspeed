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

// What a scheduled step asks the coordinator for, per cache group
// (scheduler/operations/group_demands.h): dense or sparse page shapes for the
// token-spanned groups, a StateStep for a State group's two slots, and the
// reserve each History group holds beyond the tokens it computes.

#include "scheduler_test.h"

#include <cstdint>
#include <limits>
#include <vector>

#include "cache/core/cache_config.h"
#include "cache/core/cache_types.h"
#include "scheduler/operations/group_demands.h"

namespace tokenspeed::test {
namespace {

CacheGroupConfig Group(const char* id, AttnKind kind) {
    CacheGroupConfig group;
    group.group_id = id;
    group.block_granularity = kind == AttnKind::kState ? 0 : 4;
    group.total_pages = 8;
    group.attn_kind = kind;
    if (kind == AttnKind::kSlidingWindow) {
        group.sliding_window_tokens = 8;
    }
    return group;
}

TEST_CASE("MakeGroupDemandsTest.HistoryGroupsTakeThePrototypeAndStateGroupsTheStep") {
    const std::vector<CacheGroupConfig> groups = {
        Group("full", AttnKind::kFull),
        Group("state", AttnKind::kState),
    };
    std::vector<BlockTable> tables(2);
    const std::vector<GroupDemand> demands =
        MakeGroupDemands(tables, groups, GroupDemand{.extent = DenseGrowth{6}, .reserve_tokens = 3},
                         StateStep{StateStep::Kind::kRelease});
    REQUIRE(demands.size() == 2u);
    CHECK(demands[0].table == &tables[0]);
    CHECK(demands[0].extent == (GroupExtent{DenseGrowth{6}}));
    CHECK(demands[0].reserve_tokens == 3);
    CHECK(demands[1].table == &tables[1]);
    CHECK(demands[1].extent == (GroupExtent{StateStep{StateStep::Kind::kRelease}}));
    {
        INFO("a State group's slots hold no token reserve");
        CHECK(demands[1].reserve_tokens == 0);
    }
}

TEST_CASE("ReservePrefillDemandsTest.EachKindHoldsItsOwnShareOfTheRound") {
    const std::vector<CacheGroupConfig> groups = {
        Group("full", AttnKind::kFull),
        Group("swa", AttnKind::kSlidingWindow),
        Group("state", AttnKind::kState),
    };
    std::vector<BlockTable> tables(3);
    // A first chunk that does not complete the prompt: full history prepays
    // the prompt headroom, the window holds nothing yet.
    std::vector<GroupDemand> demands =
        MakeGroupDemands(tables, groups, GroupDemand{.extent = DenseGrowth{6}}, StateStep{StateStep::Kind::kRotate});
    ReservePrefillDemands(
        demands, groups,
        PrefillReserve{.decode_input_tokens = 2, .completes_prefill = false, .prompt_headroom_tokens = 30});
    CHECK(demands[0].reserve_tokens == 30);
    CHECK(demands[1].reserve_tokens == 0);
    CHECK(demands[2].reserve_tokens == 0);
    CHECK(demands[0].extent == (GroupExtent{DenseGrowth{6}}));
    CHECK(demands[1].extent == (GroupExtent{DenseGrowth{6}}));
    CHECK(demands[2].extent == (GroupExtent{StateStep{StateStep::Kind::kRotate}}));
    // The completing chunk: every History group holds the decode slot; the
    // State group's step costs its fresh slot and nothing beyond.
    demands =
        MakeGroupDemands(tables, groups, GroupDemand{.extent = DenseGrowth{6}}, StateStep{StateStep::Kind::kRotate});
    ReservePrefillDemands(
        demands, groups,
        PrefillReserve{.decode_input_tokens = 2, .completes_prefill = true, .prompt_headroom_tokens = 0});
    CHECK(demands[0].reserve_tokens == 2);
    CHECK(demands[1].reserve_tokens == 2);
    CHECK(demands[2].reserve_tokens == 0);
}

TEST_CASE("ReservePrefillDemandsTest.SlidingWindowPrepaysUnrecycledGrowthUpToItsLookback") {
    // Window 8 and 4-token blocks: a token reads a 7-token lookback, the most
    // growth recycling can fall behind by, and 7 + 4 prompt tokens after the
    // hit slide every hit page out before the first decode.
    CacheGroupConfig swa = Group("swa", AttnKind::kSlidingWindow);
    CacheGroupConfig replayable = swa;
    replayable.replayable = true;
    const struct {
        const char* name;
        bool replayable;
        bool completes_prefill;
        std::int32_t prompt_headroom_tokens;
        std::int32_t hit_tokens;
        std::int32_t prompt_after_hit_tokens;
        std::int32_t later_chunk_tokens;
        std::int32_t expected;
    } cases[] = {
        {"nothing unrecycled", false, false, 30, 0, 10, 0, 0},
        {"later chunk below the lookback", false, false, 30, 0, 10, 5, 5},
        {"hit capped by the lookback", false, false, 30, 20, 10, 0, 7},
        {"capped by the prompt headroom", false, false, 4, 20, 10, 0, 4},
        {"never below the decode slot", false, true, 30, 1, 10, 0, 2},
        {"hit slides out within the prompt", false, false, 30, 20, 11, 5, 5},
        {"replayable intermediate chunk skips prepay", true, false, 30, 20, 10, 5, 0},
        {"replayable completing chunk keeps decode slot", true, true, 30, 20, 10, 0, 2},
    };
    std::vector<BlockTable> tables(1);
    for (const auto& c : cases) {
        INFO(c.name);
        const std::vector<CacheGroupConfig> groups = {c.replayable ? replayable : swa};
        std::vector<GroupDemand> demands = MakeGroupDemands(tables, groups, GroupDemand{.extent = DenseGrowth{6}},
                                                            StateStep{StateStep::Kind::kRotate});
        ReservePrefillDemands(demands, groups,
                              PrefillReserve{.decode_input_tokens = 2,
                                             .completes_prefill = c.completes_prefill,
                                             .prompt_headroom_tokens = c.prompt_headroom_tokens,
                                             .swa_hit_tokens = c.hit_tokens,
                                             .swa_later_chunk_tokens = c.later_chunk_tokens,
                                             .swa_prompt_after_hit_tokens = c.prompt_after_hit_tokens});
        CHECK(demands[0].reserve_tokens == c.expected);
    }
}

TEST_CASE("ReservePrefillDemandsTest.AWindowNearInt32MaxStillCountsTheHit") {
    // Its lookback plus a block passes INT32_MAX; the prompt's 10 tokens
    // after the hit are far short of it, so the hit counts toward the prepay.
    CacheGroupConfig swa = Group("swa", AttnKind::kSlidingWindow);
    swa.sliding_window_tokens = std::numeric_limits<std::int32_t>::max();
    const std::vector<CacheGroupConfig> groups = {swa};
    std::vector<BlockTable> tables(1);
    std::vector<GroupDemand> demands =
        MakeGroupDemands(tables, groups, GroupDemand{.extent = DenseGrowth{6}}, StateStep{StateStep::Kind::kRotate});
    ReservePrefillDemands(demands, groups,
                          PrefillReserve{.decode_input_tokens = 2,
                                         .completes_prefill = false,
                                         .prompt_headroom_tokens = 30,
                                         .swa_hit_tokens = 20,
                                         .swa_prompt_after_hit_tokens = 10});
    CHECK(demands[0].reserve_tokens == 20);
}

TEST_CASE("ShapeReplayablePrefillDemandsTest.ShapesOnlyReplayableGroupsPastExistingTable") {
    CacheGroupConfig full = Group("full", AttnKind::kFull);
    CacheGroupConfig swa = Group("swa", AttnKind::kSlidingWindow);
    CacheGroupConfig replayable = Group("replayable", AttnKind::kSlidingWindow);
    replayable.replayable = true;
    CacheGroupConfig state = Group("state", AttnKind::kState);
    const std::vector<CacheGroupConfig> groups = {full, swa, replayable, state};

    // Empty tables, extent=20 with window=8, grain=4 -> retained [13, 20), first_block=3 > 0.
    std::vector<BlockTable> tables(groups.size());
    std::vector<GroupDemand> demands =
        MakeGroupDemands(tables, groups, GroupDemand{.extent = DenseGrowth{20}}, StateStep{StateStep::Kind::kRotate});
    ShapeReplayablePrefillDemands(demands, groups, 20);
    CHECK(demands[0].extent == (GroupExtent{DenseGrowth{20}}));
    CHECK(demands[1].extent == (GroupExtent{DenseGrowth{20}}));
    CHECK(demands[2].extent == (GroupExtent{SparseSuffix{.extent_tokens = 20, .first_block = 3, .head_blocks = 0}}));
    CHECK(demands[3].extent == (GroupExtent{StateStep{StateStep::Kind::kRotate}}));

    // When the suffix starts at block 0 (extent=10 -> retained [3, 10), first_block=0 == NumBlocks),
    // the demand stays dense so ReplayedDemands / dense placement handle it without overlap.
    demands =
        MakeGroupDemands(tables, groups, GroupDemand{.extent = DenseGrowth{10}}, StateStep{StateStep::Kind::kRotate});
    ShapeReplayablePrefillDemands(demands, groups, 10);
    CHECK(demands[2].extent == (GroupExtent{DenseGrowth{10}}));
}

}  // namespace
}  // namespace tokenspeed::test
