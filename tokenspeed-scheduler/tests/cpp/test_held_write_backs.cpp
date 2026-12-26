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

#include "scheduler/held_write_backs.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cache/tier/transfer.h"

namespace tokenspeed::test {
namespace {

WriteBackOperation MakeStore(std::uint32_t op_id, std::size_t num_transfers, bool source_pinned) {
    WriteBackOperation op;
    op.op_id = op_id;
    op.source_pinned = source_pinned;
    op.transfers.reserve(num_transfers);
    for (std::size_t i = 0; i < num_transfers; ++i) {
        const auto base = static_cast<std::int32_t>(op_id) * 100 + static_cast<std::int32_t>(i);
        op.transfers.push_back(CacheTransfer{
            .group_id = 0,
            .source_page = base,
            .destination_page = base + 1000,
            .content_hash = "h_" + std::to_string(op_id) + "_" + std::to_string(i),
            .page_offset = static_cast<std::int32_t>(i),
        });
    }
    return op;
}

WriteBackOperation MakePinnedStore(std::uint32_t op_id, std::size_t num_transfers) {
    return MakeStore(op_id, num_transfers, /*source_pinned=*/true);
}

WriteBackOperation MakeStreamOrderedStore(std::uint32_t op_id, std::size_t num_transfers) {
    return MakeStore(op_id, num_transfers, /*source_pinned=*/false);
}

std::vector<std::uint32_t> OpIdsOf(const std::vector<WriteBackOperation>& ops) {
    std::vector<std::uint32_t> ids;
    ids.reserve(ops.size());
    for (const WriteBackOperation& op : ops) {
        ids.push_back(op.op_id);
    }
    return ids;
}

HeldWriteBacks::FlushContext DecodeOnlyContext(std::int64_t plan_calls, std::size_t held_before_plan) {
    return HeldWriteBacks::FlushContext{
        .plan_calls = plan_calls,
        .held_before_plan = held_before_plan,
        .has_forward = true,
        .has_extends = false,
        .capacity_blocked = false,
        .has_other_cache_work = false,
    };
}

TEST(HeldWriteBacksTest, EmptyHoldEdgeCases) {
    HeldWriteBacks held{/*max_plans=*/4, /*max_blocks=*/16};
    EXPECT_TRUE(held.Empty());
    EXPECT_EQ(held.Size(), 0u);
    EXPECT_EQ(held.HeldBlocks(), 0u);
    EXPECT_FALSE(held.HeldSincePlan().has_value());

    // Flushing while empty with no stream-ordered stores returns empty regardless of triggers.
    const auto idle_empty = held.FlushIfReady({}, HeldWriteBacks::FlushContext{.plan_calls = 1,
                                                                               .held_before_plan = 0,
                                                                               .has_forward = false,
                                                                               .has_extends = true,
                                                                               .capacity_blocked = true,
                                                                               .has_other_cache_work = true});
    EXPECT_TRUE(idle_empty.empty());
    EXPECT_TRUE(held.Empty());
    EXPECT_EQ(held.HeldBlocks(), 0u);
    EXPECT_FALSE(held.HeldSincePlan().has_value());

    // Flushing while empty passes stream-ordered stores through unchanged.
    std::vector<WriteBackOperation> stream_ordered;
    stream_ordered.push_back(MakeStreamOrderedStore(/*op_id=*/10, /*num_transfers=*/2));
    stream_ordered.push_back(MakeStreamOrderedStore(/*op_id=*/11, /*num_transfers=*/1));
    const auto passthrough = held.FlushIfReady(std::move(stream_ordered), DecodeOnlyContext(/*plan_calls=*/2, 0));
    EXPECT_EQ(OpIdsOf(passthrough), (std::vector<std::uint32_t>{10, 11}));
    EXPECT_FALSE(passthrough[0].source_pinned);
    EXPECT_FALSE(passthrough[1].source_pinned);
    EXPECT_TRUE(held.Empty());

    // Zero limits also pass stream-ordered stores through cleanly when empty.
    HeldWriteBacks immediate{/*max_plans=*/0, /*max_blocks=*/0};
    std::vector<WriteBackOperation> immediate_stream;
    immediate_stream.push_back(MakeStreamOrderedStore(/*op_id=*/20, /*num_transfers=*/1));
    const auto immediate_out =
        immediate.FlushIfReady(std::move(immediate_stream), DecodeOnlyContext(/*plan_calls=*/1, 0));
    EXPECT_EQ(OpIdsOf(immediate_out), (std::vector<std::uint32_t>{20}));
    EXPECT_TRUE(immediate.Empty());
}

TEST(HeldWriteBacksTest, HoldsUnderLimitsOnDecodeOnlyPlans) {
    HeldWriteBacks held{/*max_plans=*/4, /*max_blocks=*/10};

    held.Hold(MakePinnedStore(/*op_id=*/1, /*num_transfers=*/2), /*plan_calls=*/10);
    EXPECT_FALSE(held.Empty());
    EXPECT_EQ(held.Size(), 1u);
    EXPECT_EQ(held.HeldBlocks(), 2u);
    EXPECT_EQ(held.HeldSincePlan(), 10);

    // Age 0 < 4, blocks 2 < 10: stays held on a decode-only plan.
    EXPECT_TRUE(held.FlushIfReady({}, DecodeOnlyContext(/*plan_calls=*/10, /*held_before_plan=*/0)).empty());
    EXPECT_EQ(held.Size(), 1u);

    // Second store at plan 12 keeps the oldest held_since_plan (10) and accumulates blocks.
    const std::size_t before_plan_12 = held.Size();
    held.Hold(MakePinnedStore(/*op_id=*/2, /*num_transfers=*/3), /*plan_calls=*/12);
    EXPECT_TRUE(held.FlushIfReady({}, DecodeOnlyContext(/*plan_calls=*/12, before_plan_12)).empty());
    EXPECT_EQ(held.Size(), 2u);
    EXPECT_EQ(held.HeldBlocks(), 5u);
    EXPECT_EQ(held.HeldSincePlan(), 10);

    // Plan 13 (age 3 < 4, blocks 5 < 10) still holds both stores.
    EXPECT_TRUE(held.FlushIfReady({}, DecodeOnlyContext(/*plan_calls=*/13, held.Size())).empty());
    EXPECT_EQ(held.Size(), 2u);
    EXPECT_EQ(held.HeldBlocks(), 5u);
    EXPECT_EQ(held.HeldSincePlan(), 10);
}

TEST(HeldWriteBacksTest, FlushesAtPlanAgeLimitMeasuredFromOldest) {
    HeldWriteBacks held{/*max_plans=*/3, /*max_blocks=*/100};

    // Finish store between plan 5 and plan 6 stamps plan_calls = 5.
    held.Hold(MakePinnedStore(/*op_id=*/1, /*num_transfers=*/2), /*plan_calls=*/5);
    EXPECT_TRUE(held.FlushIfReady({}, DecodeOnlyContext(/*plan_calls=*/6, /*held_before_plan=*/1)).empty());

    // Newer publication at plan 7 does not reset the oldest start plan.
    const std::size_t before_plan_7 = held.Size();
    held.Hold(MakePinnedStore(/*op_id=*/2, /*num_transfers=*/1), /*plan_calls=*/7);
    EXPECT_TRUE(held.FlushIfReady({}, DecodeOnlyContext(/*plan_calls=*/7, before_plan_7)).empty());
    EXPECT_EQ(held.HeldSincePlan(), 5);

    // Plan 8 hits age 8 - 5 == 3 == max_plans: flushes all held stores and resets counters.
    const auto flushed = held.FlushIfReady({}, DecodeOnlyContext(/*plan_calls=*/8, held.Size()));
    EXPECT_EQ(OpIdsOf(flushed), (std::vector<std::uint32_t>{1, 2}));
    EXPECT_EQ(flushed[0].transfers.size(), 2u);
    EXPECT_EQ(flushed[1].transfers.size(), 1u);
    EXPECT_TRUE(flushed[0].source_pinned);
    EXPECT_TRUE(flushed[1].source_pinned);
    EXPECT_TRUE(held.Empty());
    EXPECT_EQ(held.Size(), 0u);
    EXPECT_EQ(held.HeldBlocks(), 0u);
    EXPECT_FALSE(held.HeldSincePlan().has_value());
}

TEST(HeldWriteBacksTest, FlushesAtBlockLimit) {
    HeldWriteBacks held{/*max_plans=*/100, /*max_blocks=*/5};

    held.Hold(MakePinnedStore(/*op_id=*/1, /*num_transfers=*/2), /*plan_calls=*/1);
    EXPECT_TRUE(held.FlushIfReady({}, DecodeOnlyContext(/*plan_calls=*/1, /*held_before_plan=*/0)).empty());

    const std::size_t before_plan_2 = held.Size();
    held.Hold(MakePinnedStore(/*op_id=*/2, /*num_transfers=*/2), /*plan_calls=*/2);
    EXPECT_TRUE(held.FlushIfReady({}, DecodeOnlyContext(/*plan_calls=*/2, before_plan_2)).empty());
    EXPECT_EQ(held.HeldBlocks(), 4u);

    // Reaching exactly max_blocks (5) flushes immediately despite age 2 < 100.
    const std::size_t before_plan_3 = held.Size();
    held.Hold(MakePinnedStore(/*op_id=*/3, /*num_transfers=*/1), /*plan_calls=*/3);
    const auto flushed = held.FlushIfReady({}, DecodeOnlyContext(/*plan_calls=*/3, before_plan_3));
    EXPECT_EQ(OpIdsOf(flushed), (std::vector<std::uint32_t>{1, 2, 3}));
    EXPECT_TRUE(held.Empty());
    EXPECT_EQ(held.HeldBlocks(), 0u);

    // A single store exceeding max_blocks flushes in the same plan it starts.
    held.Hold(MakePinnedStore(/*op_id=*/4, /*num_transfers=*/7), /*plan_calls=*/4);
    const auto overshot = held.FlushIfReady({}, DecodeOnlyContext(/*plan_calls=*/4, /*held_before_plan=*/0));
    EXPECT_EQ(OpIdsOf(overshot), (std::vector<std::uint32_t>{4}));
    EXPECT_TRUE(held.Empty());
}

TEST(HeldWriteBacksTest, FlushesImmediatelyWhenCapacityBlocked) {
    HeldWriteBacks held{/*max_plans=*/100, /*max_blocks=*/100};

    // Prior finish store plus newly pinned publication in the blocked round.
    held.Hold(MakePinnedStore(/*op_id=*/1, /*num_transfers=*/2), /*plan_calls=*/1);
    const std::size_t before_plan_2 = held.Size();
    held.Hold(MakePinnedStore(/*op_id=*/2, /*num_transfers=*/2), /*plan_calls=*/2);

    const auto flushed = held.FlushIfReady({}, HeldWriteBacks::FlushContext{.plan_calls = 2,
                                                                            .held_before_plan = before_plan_2,
                                                                            .has_forward = true,
                                                                            .has_extends = false,
                                                                            .capacity_blocked = true,
                                                                            .has_other_cache_work = false});
    EXPECT_EQ(OpIdsOf(flushed), (std::vector<std::uint32_t>{1, 2}));
    EXPECT_TRUE(held.Empty());
    EXPECT_EQ(held.HeldBlocks(), 0u);
    EXPECT_FALSE(held.HeldSincePlan().has_value());
}

TEST(HeldWriteBacksTest, FlushesOnPlanTriggersAndZeroLimits) {
    // No forward (idle / paused / frozen round).
    {
        HeldWriteBacks held{/*max_plans=*/100, /*max_blocks=*/100};
        held.Hold(MakePinnedStore(/*op_id=*/1, /*num_transfers=*/1), /*plan_calls=*/1);
        const auto flushed = held.FlushIfReady({}, HeldWriteBacks::FlushContext{.plan_calls = 1,
                                                                                .held_before_plan = 0,
                                                                                .has_forward = false,
                                                                                .has_extends = false,
                                                                                .capacity_blocked = false,
                                                                                .has_other_cache_work = false});
        EXPECT_EQ(OpIdsOf(flushed), (std::vector<std::uint32_t>{1}));
        EXPECT_TRUE(held.Empty());
    }

    // Plan builds extends.
    {
        HeldWriteBacks held{/*max_plans=*/100, /*max_blocks=*/100};
        held.Hold(MakePinnedStore(/*op_id=*/2, /*num_transfers=*/1), /*plan_calls=*/1);
        const auto flushed = held.FlushIfReady({}, HeldWriteBacks::FlushContext{.plan_calls = 1,
                                                                                .held_before_plan = 0,
                                                                                .has_forward = true,
                                                                                .has_extends = true,
                                                                                .capacity_blocked = false,
                                                                                .has_other_cache_work = false});
        EXPECT_EQ(OpIdsOf(flushed), (std::vector<std::uint32_t>{2}));
        EXPECT_TRUE(held.Empty());
    }

    // Plan has other cache work (snapshot store, load-back, restore, or state commit).
    {
        HeldWriteBacks held{/*max_plans=*/100, /*max_blocks=*/100};
        held.Hold(MakePinnedStore(/*op_id=*/3, /*num_transfers=*/1), /*plan_calls=*/1);
        const auto flushed = held.FlushIfReady({}, HeldWriteBacks::FlushContext{.plan_calls = 1,
                                                                                .held_before_plan = 0,
                                                                                .has_forward = true,
                                                                                .has_extends = false,
                                                                                .capacity_blocked = false,
                                                                                .has_other_cache_work = true});
        EXPECT_EQ(OpIdsOf(flushed), (std::vector<std::uint32_t>{3}));
        EXPECT_TRUE(held.Empty());
    }

    // Zero limits never hold across plans, even on a pure decode-only plan at age 0.
    {
        HeldWriteBacks held{/*max_plans=*/0, /*max_blocks=*/0};
        held.Hold(MakePinnedStore(/*op_id=*/4, /*num_transfers=*/1), /*plan_calls=*/1);
        EXPECT_FALSE(held.Empty());
        const auto flushed = held.FlushIfReady({}, DecodeOnlyContext(/*plan_calls=*/1, /*held_before_plan=*/0));
        EXPECT_EQ(OpIdsOf(flushed), (std::vector<std::uint32_t>{4}));
        EXPECT_TRUE(held.Empty());
    }
}

TEST(HeldWriteBacksTest, PreservesThreeStageDeterministicMergeOrder) {
    // Full 3-stage merge: prior held -> stream-ordered -> newly pinned in this plan.
    {
        HeldWriteBacks held{/*max_plans=*/100, /*max_blocks=*/100};
        const WriteBackOperation prior_0 = MakePinnedStore(/*op_id=*/10, /*num_transfers=*/2);
        const WriteBackOperation prior_1 = MakePinnedStore(/*op_id=*/11, /*num_transfers=*/1);
        const WriteBackOperation stream_0 = MakeStreamOrderedStore(/*op_id=*/20, /*num_transfers=*/3);
        const WriteBackOperation stream_1 = MakeStreamOrderedStore(/*op_id=*/21, /*num_transfers=*/2);
        const WriteBackOperation newly_0 = MakePinnedStore(/*op_id=*/30, /*num_transfers=*/1);
        const WriteBackOperation newly_1 = MakePinnedStore(/*op_id=*/31, /*num_transfers=*/2);

        held.Hold(prior_0, /*plan_calls=*/1);
        held.Hold(prior_1, /*plan_calls=*/1);
        const std::size_t held_before_plan = held.Size();
        ASSERT_EQ(held_before_plan, 2u);

        std::vector<WriteBackOperation> stream_ordered;
        stream_ordered.push_back(stream_0);
        stream_ordered.push_back(stream_1);

        held.Hold(newly_0, /*plan_calls=*/2);
        held.Hold(newly_1, /*plan_calls=*/2);

        // Non-empty stream_ordered triggers emission on an otherwise decode-only plan.
        const auto emitted =
            held.FlushIfReady(std::move(stream_ordered), DecodeOnlyContext(/*plan_calls=*/2, held_before_plan));
        EXPECT_EQ(OpIdsOf(emitted), (std::vector<std::uint32_t>{10, 11, 20, 21, 30, 31}));
        ASSERT_EQ(emitted.size(), 6u);
        EXPECT_TRUE(emitted[0].source_pinned);
        EXPECT_TRUE(emitted[1].source_pinned);
        EXPECT_FALSE(emitted[2].source_pinned);
        EXPECT_FALSE(emitted[3].source_pinned);
        EXPECT_TRUE(emitted[4].source_pinned);
        EXPECT_TRUE(emitted[5].source_pinned);
        EXPECT_EQ(emitted[0].transfers, prior_0.transfers);
        EXPECT_EQ(emitted[1].transfers, prior_1.transfers);
        EXPECT_EQ(emitted[2].transfers, stream_0.transfers);
        EXPECT_EQ(emitted[3].transfers, stream_1.transfers);
        EXPECT_EQ(emitted[4].transfers, newly_0.transfers);
        EXPECT_EQ(emitted[5].transfers, newly_1.transfers);
        EXPECT_TRUE(held.Empty());
        EXPECT_EQ(held.HeldBlocks(), 0u);
        EXPECT_FALSE(held.HeldSincePlan().has_value());
    }

    // Prior held + stream-ordered with no newly pinned stores in this plan.
    {
        HeldWriteBacks held{/*max_plans=*/100, /*max_blocks=*/100};
        held.Hold(MakePinnedStore(/*op_id=*/10, /*num_transfers=*/1), /*plan_calls=*/1);
        const std::size_t held_before_plan = held.Size();
        std::vector<WriteBackOperation> stream_ordered;
        stream_ordered.push_back(MakeStreamOrderedStore(/*op_id=*/20, /*num_transfers=*/1));
        const auto emitted =
            held.FlushIfReady(std::move(stream_ordered), DecodeOnlyContext(/*plan_calls=*/2, held_before_plan));
        EXPECT_EQ(OpIdsOf(emitted), (std::vector<std::uint32_t>{10, 20}));
        EXPECT_TRUE(held.Empty());
    }

    // Stream-ordered + newly pinned with no prior held stores.
    {
        HeldWriteBacks held{/*max_plans=*/100, /*max_blocks=*/100};
        const std::size_t held_before_plan = held.Size();
        ASSERT_EQ(held_before_plan, 0u);
        std::vector<WriteBackOperation> stream_ordered;
        stream_ordered.push_back(MakeStreamOrderedStore(/*op_id=*/20, /*num_transfers=*/1));
        held.Hold(MakePinnedStore(/*op_id=*/30, /*num_transfers=*/1), /*plan_calls=*/2);
        const auto emitted =
            held.FlushIfReady(std::move(stream_ordered), DecodeOnlyContext(/*plan_calls=*/2, held_before_plan));
        EXPECT_EQ(OpIdsOf(emitted), (std::vector<std::uint32_t>{20, 30}));
        EXPECT_TRUE(held.Empty());
    }

    // Prior held + newly pinned with no stream-ordered stores (extend triggers flush).
    {
        HeldWriteBacks held{/*max_plans=*/100, /*max_blocks=*/100};
        held.Hold(MakePinnedStore(/*op_id=*/10, /*num_transfers=*/1), /*plan_calls=*/1);
        const std::size_t held_before_plan = held.Size();
        held.Hold(MakePinnedStore(/*op_id=*/30, /*num_transfers=*/1), /*plan_calls=*/2);
        const auto emitted = held.FlushIfReady({}, HeldWriteBacks::FlushContext{.plan_calls = 2,
                                                                                .held_before_plan = held_before_plan,
                                                                                .has_forward = true,
                                                                                .has_extends = true,
                                                                                .capacity_blocked = false,
                                                                                .has_other_cache_work = false});
        EXPECT_EQ(OpIdsOf(emitted), (std::vector<std::uint32_t>{10, 30}));
        EXPECT_TRUE(held.Empty());
    }
}

TEST(HeldWriteBacksTest, ResetsAgeAndBlockCountersAfterFlush) {
    HeldWriteBacks held{/*max_plans=*/3, /*max_blocks=*/5};

    // Cycle 1: block-limit flush at plan 11.
    held.Hold(MakePinnedStore(/*op_id=*/1, /*num_transfers=*/3), /*plan_calls=*/10);
    EXPECT_TRUE(held.FlushIfReady({}, DecodeOnlyContext(/*plan_calls=*/10, /*held_before_plan=*/0)).empty());
    held.Hold(MakePinnedStore(/*op_id=*/2, /*num_transfers=*/2), /*plan_calls=*/11);
    const auto cycle_1 = held.FlushIfReady({}, DecodeOnlyContext(/*plan_calls=*/11, /*held_before_plan=*/1));
    EXPECT_EQ(OpIdsOf(cycle_1), (std::vector<std::uint32_t>{1, 2}));
    EXPECT_TRUE(held.Empty());
    EXPECT_EQ(held.Size(), 0u);
    EXPECT_EQ(held.HeldBlocks(), 0u);
    EXPECT_FALSE(held.HeldSincePlan().has_value());

    // Cycle 2: 4 blocks at plan 12 must not inherit cycle 1's blocks (5) or age anchor (10).
    held.Hold(MakePinnedStore(/*op_id=*/3, /*num_transfers=*/4), /*plan_calls=*/12);
    EXPECT_EQ(held.HeldBlocks(), 4u);
    EXPECT_EQ(held.HeldSincePlan(), 12);
    EXPECT_TRUE(held.FlushIfReady({}, DecodeOnlyContext(/*plan_calls=*/12, /*held_before_plan=*/0)).empty());
    EXPECT_TRUE(held.FlushIfReady({}, DecodeOnlyContext(/*plan_calls=*/13, /*held_before_plan=*/1)).empty());
    EXPECT_TRUE(held.FlushIfReady({}, DecodeOnlyContext(/*plan_calls=*/14, /*held_before_plan=*/1)).empty());

    // Plan 15 hits age 15 - 12 == 3: flushes cycle 2 and resets again.
    const auto cycle_2 = held.FlushIfReady({}, DecodeOnlyContext(/*plan_calls=*/15, /*held_before_plan=*/1));
    EXPECT_EQ(OpIdsOf(cycle_2), (std::vector<std::uint32_t>{3}));
    EXPECT_TRUE(held.Empty());
    EXPECT_EQ(held.HeldBlocks(), 0u);
    EXPECT_FALSE(held.HeldSincePlan().has_value());

    // Cycle 3: fresh block-limit accumulation works cleanly after an age-limit flush.
    held.Hold(MakePinnedStore(/*op_id=*/4, /*num_transfers=*/2), /*plan_calls=*/20);
    EXPECT_TRUE(held.FlushIfReady({}, DecodeOnlyContext(/*plan_calls=*/20, /*held_before_plan=*/0)).empty());
    held.Hold(MakePinnedStore(/*op_id=*/5, /*num_transfers=*/3), /*plan_calls=*/21);
    const auto cycle_3 = held.FlushIfReady({}, DecodeOnlyContext(/*plan_calls=*/21, /*held_before_plan=*/1));
    EXPECT_EQ(OpIdsOf(cycle_3), (std::vector<std::uint32_t>{4, 5}));
    EXPECT_TRUE(held.Empty());
}

TEST(HeldWriteBacksTest, EnforcesPreconditionsOnLimitsAndInputs) {
    EXPECT_THROW((HeldWriteBacks{/*max_plans=*/-1, /*max_blocks=*/0}), std::runtime_error);
    EXPECT_THROW((HeldWriteBacks{/*max_plans=*/0, /*max_blocks=*/-1}), std::runtime_error);
    EXPECT_THROW((HeldWriteBacks{/*max_plans=*/4, /*max_blocks=*/0}), std::runtime_error);
    EXPECT_THROW((HeldWriteBacks{/*max_plans=*/0, /*max_blocks=*/4}), std::runtime_error);

    HeldWriteBacks held{/*max_plans=*/4, /*max_blocks=*/16};
    EXPECT_THROW(held.Hold(MakeStreamOrderedStore(/*op_id=*/1, /*num_transfers=*/1), /*plan_calls=*/1),
                 std::runtime_error);
    EXPECT_THROW(held.Hold(MakePinnedStore(/*op_id=*/1, /*num_transfers=*/1), /*plan_calls=*/-1), std::runtime_error);
    EXPECT_THROW(held.FlushIfReady({}, DecodeOnlyContext(/*plan_calls=*/1, /*held_before_plan=*/1)),
                 std::runtime_error);

    held.Hold(MakePinnedStore(/*op_id=*/1, /*num_transfers=*/1), /*plan_calls=*/5);
    EXPECT_THROW(held.Hold(MakePinnedStore(/*op_id=*/2, /*num_transfers=*/1), /*plan_calls=*/4), std::runtime_error);
    EXPECT_THROW(held.FlushIfReady({}, DecodeOnlyContext(/*plan_calls=*/4, /*held_before_plan=*/1)),
                 std::runtime_error);
    EXPECT_THROW(held.FlushIfReady({}, DecodeOnlyContext(/*plan_calls=*/5, /*held_before_plan=*/2)),
                 std::runtime_error);
}

}  // namespace
}  // namespace tokenspeed::test
