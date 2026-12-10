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

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "cache/prefix/segmented_location_index.h"
#include "integration_test_helper.h"
#include "scheduler/capacity_model.h"

namespace tokenspeed::test {
namespace {

constexpr std::uint32_t kHostGroup = 0;
constexpr std::uint32_t kIndexGroup = 8;
constexpr std::int64_t kLiteHistoryBytesPerPage = 6 * 147456;

SchedulerConfig MixedConfig(std::int32_t independent_pages, Role role = Role::kFused) {
    SchedulerConfig config;
    config.role = role;
    config.prefix_granularity = 2;
    config.max_scheduled_tokens = 32;
    config.max_batch_size = 4;
    config.max_resident_requests = 4;
    config.device_allocator.total_pages = 33;
    config.disable_l2_cache = true;
    config.snapshot_allocator.total_pages = 1;
    config.cache_groups.push_back(CacheGroupConfig{
        .group_id = "full_attention",
        .block_granularity = 2,
        .total_pages = independent_pages + 1,
        .attn_kind = AttnKind::kFull,
        .transfer_policy = CacheTransferPolicy::FullSuffix,
        .independent_pool = true,
    });
    for (int i = 0; i < 7; ++i) {
        config.cache_groups.push_back(CacheGroupConfig{
            .group_id = "linear_attention_" + std::to_string(i),
            .total_pages = 33,
            .attn_kind = AttnKind::kState,
            .transfer_policy = CacheTransferPolicy::LatestSnapshot,
        });
    }
    config.cache_groups.push_back(CacheGroupConfig{
        .group_id = "dsa_index_k",
        .block_granularity = 2,
        .total_pages = 129,
        .cache_blocks_per_lcm_block = 4,
        .attn_kind = AttnKind::kFull,
        .transfer_policy = CacheTransferPolicy::FullSuffix,
    });
    config.cache_groups.push_back(CacheGroupConfig{
        .group_id = "draft_swa",
        .block_granularity = 2,
        .total_pages = 129,
        .cache_blocks_per_lcm_block = 4,
        .attn_kind = AttnKind::kSlidingWindow,
        .sliding_window_tokens = 8,
        .transfer_policy = CacheTransferPolicy::FullSuffix,
    });
    return config;
}

void ExpectHistoryPages(const ForwardBatch& batch, std::int32_t usable_pages) {
    const auto pages = batch.BlockTables().at("full_attention").front();
    ASSERT_FALSE(pages.empty());
    for (std::int32_t page : pages) {
        EXPECT_GE(page, 1);
        EXPECT_LE(page, usable_pages);
    }
}

TEST(IndependentPoolTest, LocationIndexUsesOnlyItsIndependentParent) {
    constexpr std::int32_t shared_parents = 1 << 16;
    constexpr std::int32_t independent_pages = 1 << 16;
    BlockPool pool{shared_parents, {1}};
    pool.RegisterIndependentGroup(kHostGroup, independent_pages);
    SegmentedLocationIndex<int> index{pool.Packing(kHostGroup), pool.LocationParentCount(kHostGroup), 0,
                                      pool.FirstLocationParentId(kHostGroup)};
    const CacheBlockLocation first{shared_parents + 1, 0};
    const CacheBlockLocation last{shared_parents + 1, independent_pages - 1};
    index.Set(first, 11);
    index.Set(last, 17);
    EXPECT_EQ(index.DirectoryCount(), 1u);
    EXPECT_EQ(index.Find(first), 11);
    EXPECT_EQ(index.Find(last), 17);
    EXPECT_EQ(index.Find({1, 0}), 0);
    EXPECT_EQ(index.Find({shared_parents, 0}), 0);
    EXPECT_EQ(index.Find({shared_parents + 2, 0}), 0);
    EXPECT_THROW(index.Set({1, 0}, 23), std::runtime_error);
    EXPECT_THROW(index.Set({shared_parents, 0}, 23), std::runtime_error);
}

TEST(IndependentPoolTest, HostCapacityDoesNotChangeGpuParentsOrPageIds) {
    for (std::int64_t gib : {48, 128}) {
        const auto usable = static_cast<std::int32_t>((gib << 30) / kLiteHistoryBytesPerPage - 1);
        const auto config = MixedConfig(usable);
        const CapacityModel capacity{config};
        std::vector<std::int64_t> demand(config.cache_groups.size(), 0);
        demand[kHostGroup] = usable;
        EXPECT_EQ(capacity.LcmBlocksNeededFor(demand), 0);
        demand[kIndexGroup] = 8;
        EXPECT_EQ(capacity.LcmBlocksNeededFor(demand), 2);

        Scheduler scheduler{config};
        BlockPool& pool = SchedulerTestAccess::Pool(scheduler);
        const auto pages = pool.AcquireBlocks(kHostGroup, 4);
        ASSERT_EQ(pages.size(), 4u);
        for (std::size_t i = 0; i < pages.size(); ++i) {
            EXPECT_EQ(pool.ResolveCacheBlockId(kHostGroup, pages[i]->Location()), i + 1);
        }
        EXPECT_EQ(scheduler.TotalLcmBlocks(), 32);
        EXPECT_EQ(scheduler.EmptyLcmBlocks(), 32);
        EXPECT_EQ(scheduler.CacheGroupAvailablePages("dsa_index_k"), 128);
        EXPECT_EQ(scheduler.CacheGroupAvailablePages("full_attention"), usable - 4);
    }
}

class IndependentDecodeAdmissionTest : public ::testing::TestWithParam<bool> {};

TEST_P(IndependentDecodeAdmissionTest, EitherPoolCanBlockPdLanding) {
    auto config = MixedConfig(12, Role::kD);
    config.disable_prefix_cache = true;
    Scheduler scheduler{config};
    BlockPool& pool = SchedulerTestAccess::Pool(scheduler);
    const bool exhaust_host = GetParam();
    const auto group = exhaust_host ? kHostGroup : kIndexGroup;
    auto held = pool.AcquireBlocks(group, pool.NumAvailableSlots(group));
    ASSERT_FALSE(held.empty());
    EXPECT_EQ(scheduler.EmptyLcmBlocks(), exhaust_host ? 32 : 0);
    EXPECT_EQ(scheduler.CacheGroupAvailablePages("full_attention"), exhaust_host ? 0 : 12);

    const Scheduler::PlanOptions options{.allow_prefill = true, .apply_prefill_watermark = false};
    scheduler.SubmitRequests({RequestSpec{.request_id = "pd", .tokens = {1, 2, 3, 4}, .max_new_tokens = 2}});
    scheduler.Advance(ExecutionEvent{}.With(pd::BootstrappedEvent{"pd"}));
    EXPECT_FALSE(scheduler.NextExecutionPlan(options).remote_prefill.has_value());
    EXPECT_EQ(scheduler.WaitingSize(), 1u);

    held.clear();
    const auto landing = scheduler.NextExecutionPlan(options);
    ASSERT_TRUE(landing.remote_prefill.has_value());
    EXPECT_EQ(landing.remote_prefill->request_ids, std::vector<std::string>{"pd"});
    ExpectHistoryPages(*landing.remote_prefill, 12);
    EXPECT_EQ(landing.remote_prefill->BlockTables().size(), 10u);
    scheduler.Advance(ExecutionEvent{}.With(pd::RemotePrefillDoneEvent{"pd", 42}));
    scheduler.Advance(ExecutionEvent{}.With(forward::Finish{.request_id = "pd"}));
    EXPECT_EQ(scheduler.CacheGroupAvailablePages("full_attention"), 12);
    EXPECT_EQ(scheduler.EmptyLcmBlocks(), 32);
}

INSTANTIATE_TEST_SUITE_P(Pressure, IndependentDecodeAdmissionTest, ::testing::Bool());

class IndependentPoolLifecycleTest : public SchedulerTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        auto config = MixedConfig(9);
        SetTestSnapshotPool(config);
        return config;
    }

    void SubmitPrompt(const std::string& id, std::int32_t pages, std::int32_t start) {
        auto spec = MakeRequestSpec(id, pages, start);
        spec.max_new_tokens = 3;
        Submit(spec);
    }
};

TEST_F(IndependentPoolLifecycleTest, ReusesPrefixAndEvictsIndependentPagesUnderPressure) {
    SubmitPrompt("first", 4, 1);
    const auto first_plan = PlanOnce();
    const auto* first = FindForwardBatch(first_plan);
    ASSERT_EQ(first->request_ids, std::vector<std::string>{"first"});
    ExpectHistoryPages(*first, 9);
    const auto first_pages = first->BlockTables().at("full_attention").front();
    SendForwardDone("first", {42});
    SendFinish("first");

    SubmitPrompt("hit", 5, 1);
    const auto hit_plan = PlanOnce();
    const auto* hit = FindForwardBatch(hit_plan);
    ASSERT_EQ(hit->request_ids, std::vector<std::string>{"hit"});
    ASSERT_GT(hit->extend_prefix_lens.front(), 0);
    EXPECT_EQ(hit->BlockTables().at("full_attention").front().front(), first_pages.front());
    SendForwardDone("hit", {43});
    SendFinish("hit");

    auto& index = SchedulerTestAccess::Coordinator(*scheduler_).GroupPrefixIndex(kHostGroup);
    const auto& pool = SchedulerTestAccess::Pool(*scheduler_);
    const auto old_entries = index.NumEntries(pool);
    ASSERT_GT(old_entries, 0u);
    const auto free = scheduler_->CacheGroupAvailablePages("full_attention");
    ASSERT_LT(free, 5);
    ASSERT_GT(scheduler_->EmptyLcmBlocks(), 10);

    SubmitPrompt("cold", 5, 101);
    const auto cold_plan = PlanOnce();
    const auto* cold = FindForwardBatch(cold_plan);
    ASSERT_EQ(cold->request_ids, std::vector<std::string>{"cold"});
    EXPECT_EQ(cold->extend_prefix_lens, std::vector<std::int32_t>{0});
    ExpectHistoryPages(*cold, 9);
    EXPECT_LT(index.NumEntries(pool), old_entries);
    SendForwardDone("cold", {44});
    SendFinish("cold");
    EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 0);
    EXPECT_TRUE(scheduler_->ClearCache());
    EXPECT_EQ(scheduler_->CacheGroupAvailablePages("full_attention"), 9);
    EXPECT_EQ(scheduler_->EmptyLcmBlocks(), 32);
}

class IndependentPoolRetractionTest : public IndependentPoolLifecycleTest {
protected:
    SchedulerConfig MakeConfig() override {
        auto config = IndependentPoolLifecycleTest::MakeConfig();
        config.debug_force_retraction_interval = 1;
        config.debug_force_retraction_max_per_request = 1;
        return config;
    }
};

TEST_F(IndependentPoolRetractionTest, SnapshotsAndRestoresPagesAlongsideGpuState) {
    SubmitPrompt("r", 3, 1);
    bool stored = false;
    bool restored = false;
    bool decoded = false;
    for (int i = 0; i < 12 && !decoded; ++i) {
        const auto plan = PlanOnce();
        ASSERT_TRUE(plan.aborts.empty());
        if (const auto* store = FindSnapshotStore(plan)) {
            ASSERT_FALSE(store->group_ids.empty());
            EXPECT_TRUE(std::ranges::find(store->group_ids.front(), kHostGroup) != store->group_ids.front().end());
            EXPECT_TRUE(std::ranges::find(store->group_ids.front(), 1u) != store->group_ids.front().end());
            EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 0);
            stored = true;
        }
        if (const auto* restore = FindRestore(plan)) {
            ASSERT_TRUE(stored);
            ASSERT_FALSE(restore->group_ids.empty());
            bool history_restored = false;
            for (std::size_t j = 0; j < restore->group_ids.front().size(); ++j) {
                if (restore->group_ids.front()[j] == kHostGroup) {
                    EXPECT_GE(restore->dst_pages.front()[j], 1);
                    EXPECT_LE(restore->dst_pages.front()[j], 9);
                    history_restored = true;
                }
            }
            EXPECT_TRUE(history_restored);
            restored = true;
        }
        AckImageStores(plan);
        AckRestores(plan);
        if (const auto* batch = FindForwardBatch(plan); !batch->request_ids.empty()) {
            EXPECT_EQ(batch->request_ids, std::vector<std::string>{"r"});
            ExpectHistoryPages(*batch, 9);
            SendForwardDone("r", {42 + i});
            decoded = restored && batch->NumExtends() == 0;
        }
    }
    ASSERT_TRUE(decoded);
    SendFinish("r");
    EXPECT_TRUE(scheduler_->ClearCache());
    EXPECT_EQ(scheduler_->CacheGroupAvailablePages("full_attention"), 9);
}

TEST(IndependentPoolTest, RejectsMissingLivePageAndShardedOrNonFullGroups) {
    auto config = MixedConfig(0);
    EXPECT_THROW(Scheduler{config}, std::invalid_argument);
    config = MixedConfig(9);
    config.cache_groups.front().shard_count = 2;
    EXPECT_THROW(Scheduler{config}, std::invalid_argument);
    config.cache_groups.front().shard_count = 1;
    config.cache_groups.front().attn_kind = AttnKind::kSlidingWindow;
    EXPECT_THROW(Scheduler{config}, std::invalid_argument);
}

}  // namespace
}  // namespace tokenspeed::test
