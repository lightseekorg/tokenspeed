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
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory_resource>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "cache/coordinator/admission_planner.h"
#include "cache/coordinator/lone_request_admission.h"
#include "cache/coordinator/parent_fit_eviction.h"
#include "cache/prefix/prefix_hasher.h"
#include "cache/prefix/segmented_location_index.h"
#include "cache_test_access.h"
#include "integration_test_helper.h"
#include "scheduler/capacity_model.h"
#include "scheduler/operations/group_demands.h"

namespace tokenspeed::test {
namespace {

constexpr std::uint32_t kHostGroup = 0;
constexpr std::uint32_t kFirstStateGroup = 1;
constexpr std::uint32_t kIndexGroup = 8;
constexpr std::uint32_t kSwaGroup = 9;
constexpr std::int64_t kLiteHistoryBytesPerPage = 6 * 147456;

SchedulerConfig MixedConfig(std::int32_t l1_mapped_host_blocks, Role role = Role::kFused) {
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
        .total_pages = l1_mapped_host_blocks + 1,
        .attn_kind = AttnKind::kFull,
        .transfer_policy = CacheTransferPolicy::FullSuffix,
        .l1_mapped_host_pool = true,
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
    const auto tables = batch.BlockTables();
    const auto& pages = tables.at("full_attention").front();
    ASSERT_FALSE(pages.empty());
    for (std::int32_t page : pages) {
        EXPECT_GE(page, 1);
        EXPECT_LE(page, usable_pages);
    }
}

TEST(IndependentPoolTest, LocationIndexUsesOnlyItsL1MappedHostParent) {
    constexpr std::int32_t kSharedParents = 1 << 16;
    constexpr std::int32_t kL1MappedHostBlocks = 1 << 16;
    BlockPool pool{kSharedParents, {1}};
    pool.RegisterL1MappedHostGroup(kHostGroup, kL1MappedHostBlocks);
    const BlockPool::LocationParentRange parents = pool.LocationParents(kHostGroup);
    EXPECT_EQ(parents.first, kSharedParents + 1);
    EXPECT_EQ(parents.count, 1);
    SegmentedLocationIndex<int> index{pool.LocationSlotCount(kHostGroup), parents.count, 0, parents.first};
    const CacheBlockLocation first{kSharedParents + 1, 0};
    const CacheBlockLocation last{kSharedParents + 1, kL1MappedHostBlocks - 1};
    index.Set(first, 11);
    index.Set(last, 17);
    EXPECT_EQ(index.DirectoryCount(), 1u);
    EXPECT_EQ(index.Find(first), 11);
    EXPECT_EQ(index.Find(last), 17);
    EXPECT_EQ(index.Find({1, 0}), 0);
    EXPECT_EQ(index.Find({kSharedParents, 0}), 0);
    EXPECT_EQ(index.Find({kSharedParents + 2, 0}), 0);
    EXPECT_THROW(index.Set({1, 0}, 23), std::runtime_error);
    EXPECT_THROW(index.Set({kSharedParents, 0}, 23), std::runtime_error);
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
    std::vector<std::int32_t> original_host_pages;
    for (int i = 0; i < 12 && !decoded; ++i) {
        const auto plan = PlanOnce();
        ASSERT_TRUE(plan.aborts.empty());
        if (const auto* store = FindSnapshotStore(plan)) {
            ASSERT_FALSE(store->group_ids.empty());
            EXPECT_TRUE(std::ranges::find(store->group_ids.front(), kHostGroup) == store->group_ids.front().end())
                << "L1 mapped host pages stay in place instead of copying to snapshot_pool_";
            EXPECT_TRUE(std::ranges::find(store->group_ids.front(), kFirstStateGroup) !=
                        store->group_ids.front().end());
            EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 0);
            EXPECT_LT(scheduler_->CacheGroupAvailablePages("full_attention"), 9)
                << "in-place Host data pages remain pinned while retracted";
            stored = true;
        }
        if (const auto* restore = FindRestore(plan)) {
            ASSERT_TRUE(stored);
            ASSERT_FALSE(restore->group_ids.empty());
            EXPECT_TRUE(std::ranges::find(restore->group_ids.front(), kHostGroup) == restore->group_ids.front().end())
                << "L1 mapped host pages restore in place without snapshot transfers";
            EXPECT_TRUE(std::ranges::find(restore->group_ids.front(), kFirstStateGroup) !=
                        restore->group_ids.front().end());
            restored = true;
        }
        AckImageStores(plan);
        AckRestores(plan);
        if (const auto* batch = FindForwardBatch(plan); !batch->request_ids.empty()) {
            EXPECT_EQ(batch->request_ids, std::vector<std::string>{"r"});
            ExpectHistoryPages(*batch, 9);
            const auto host_pages = batch->BlockTables().at("full_attention").front();
            if (original_host_pages.empty()) {
                original_host_pages = host_pages;
            } else if (restored) {
                ASSERT_GE(host_pages.size(), 3u);
                // Full completed prefix pages retain their exact in-place Host page IDs.
                for (std::size_t p = 0; p < 3; ++p) {
                    EXPECT_EQ(host_pages[p], original_host_pages[p]);
                }
            }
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

using IndependentVictimMember = std::tuple<std::uint32_t, std::int32_t, std::int32_t, bool, bool>;

class WalkIndependentPlanner final : public AdmissionPlanner {
public:
    using AdmissionPlanner::AdmissionPlanner;

protected:
    std::optional<std::vector<VictimCandidate>> candidatesThroughParentFit(
        std::span<const BlockPlacementDemand>, const AdmissionCandidateConstraints&) const override {
        return std::nullopt;
    }
};

class CountingIndependentPlanner final : public AdmissionPlanner {
public:
    using AdmissionPlanner::AdmissionPlanner;
    static inline std::size_t shortcuts = 0;

protected:
    std::optional<std::vector<VictimCandidate>> candidatesThroughParentFit(
        std::span<const BlockPlacementDemand> block_demands,
        const AdmissionCandidateConstraints& constraints) const override {
        std::optional<std::vector<VictimCandidate>> through_fit =
            AdmissionPlanner::candidatesThroughParentFit(block_demands, constraints);
        shortcuts += through_fit.has_value() ? 1 : 0;
        return through_fit;
    }
};

std::vector<std::vector<IndependentVictimMember>> IndependentVictimsOf(const AdmissionPlan& plan) {
    std::vector<std::vector<IndependentVictimMember>> victims;
    for (const VictimSet& set : plan.eviction.victims) {
        std::vector<IndependentVictimMember>& members = victims.emplace_back();
        for (const VictimSet::Member& member : set.members) {
            members.emplace_back(member.group_id, member.location.lcm_block_id, member.location.slot_index,
                                 member.in_stranded_suffix, member.is_request_reclaim);
        }
    }
    return victims;
}

std::vector<std::vector<std::pair<std::int32_t, std::int32_t>>> IndependentCopyInsOf(const AdmissionPlan& plan) {
    std::vector<std::vector<std::pair<std::int32_t, std::int32_t>>> copy_ins;
    for (const std::vector<CopyInReservation>& group : plan.copy_ins) {
        std::vector<std::pair<std::int32_t, std::int32_t>>& reservations = copy_ins.emplace_back();
        for (const CopyInReservation& reservation : group) {
            reservations.emplace_back(reservation.slot, reservation.bucket);
        }
    }
    return copy_ins;
}

std::vector<BlockPlacementDemand> MakeZeroDemands(const CacheStore& store) {
    std::vector<BlockPlacementDemand> demands(store.Groups().size());
    for (std::size_t i = 0; i < store.Groups().size(); ++i) {
        demands[i].blocks_by_bucket.assign(static_cast<std::size_t>(store.Groups()[i].Allocator().ShardCount()), 0);
    }
    return demands;
}

struct SimpleVictimMember {
    std::uint32_t group_id;
    CacheBlockLocation location;
};

struct SimpleVictimSet {
    std::vector<SimpleVictimMember> members;
};

// Brute-force all-groups walk + Minimize reference (without pool filtering or
// parent-fit shortcut) for parity verification when evicts_segments == false.
std::vector<std::pair<std::uint32_t, CacheBlockLocation>> BruteForceAllGroupsEviction(
    const CacheStore& store, const BlockPool& pool, std::span<const BlockPlacementDemand> block_demands,
    CheckpointAging aging, const AdmissionCandidateConstraints& constraints) {
    CacheEvictionPlan plan{pool, store.Groups()};
    CacheEvictionCandidates all_candidates{store.Groups(), pool, aging};
    std::vector<SimpleVictimSet> victims;
    std::pmr::monotonic_buffer_resource arena;
    CacheEvictionCandidates::LocationSet selected{&arena};
    const bool fits = plan.SelectUntilFits(block_demands, [&] {
        const auto candidate = all_candidates.Next(
            constraints.request_reclaim_candidates, constraints.protected_locations,
            constraints.request_reclaim_locations, [&](CacheBlockLocation loc) { return selected.contains(loc); });
        if (!candidate) {
            return false;
        }
        selected.insert(candidate->location);
        plan.Remove(candidate->group_id, candidate->location);
        victims.push_back(SimpleVictimSet{.members = {{candidate->group_id, candidate->location}}});
        return true;
    });
    if (!fits) {
        return {};
    }
    victims = plan.Minimize(std::move(victims), block_demands);
    std::vector<std::pair<std::uint32_t, CacheBlockLocation>> flat;
    flat.reserve(victims.size());
    for (const SimpleVictimSet& set : victims) {
        for (const SimpleVictimMember& member : set.members) {
            flat.emplace_back(member.group_id, member.location);
        }
    }
    return flat;
}

TEST(IndependentPoolTest, ShadowShortfallSeparatesSharedAndL1MappedHostPools) {
    Scheduler scheduler{MixedConfig(/*l1_mapped_host_blocks=*/12)};
    CacheCoordinator& coordinator = SchedulerTestAccess::Coordinator(scheduler);
    const CacheStore& store = CacheCoordinatorTestAccess::Store(coordinator);
    BlockPool& pool = SchedulerTestAccess::Pool(scheduler);

    auto host_held = pool.AcquireBlocks(kHostGroup, 10);
    auto gpu_held = pool.AcquireBlocks(kIndexGroup, 128);  // all 32 shared LCM parents
    ASSERT_EQ(host_held.size(), 10u);
    ASSERT_EQ(gpu_held.size(), 128u);
    ASSERT_EQ(pool.NumEmptyLcmBlocks(), 0);
    ASSERT_EQ(pool.NumAvailableSlots(kHostGroup), 2);

    auto demands = MakeZeroDemands(store);
    demands[kHostGroup].any_bucket_blocks = 5;   // needs 3 more Host blocks
    demands[kIndexGroup].any_bucket_blocks = 8;  // needs 2 shared LCM parents

    ShadowOccupancy shadow{pool, store.Groups()};
    EXPECT_EQ(shadow.L1MappedHostGroupShortfall(kHostGroup, demands[kHostGroup]), 3);
    EXPECT_EQ(shadow.SharedParentShortfall(demands), 2);
    EXPECT_EQ(shadow.ParentShortfall(demands), 5);

    // Removing a Host block reduces only the L1 mapped host shortfall.
    shadow.Remove(kHostGroup, host_held[0]->Location());
    EXPECT_EQ(shadow.L1MappedHostGroupShortfall(kHostGroup, demands[kHostGroup]), 2);
    EXPECT_EQ(shadow.SharedParentShortfall(demands), 2);
    EXPECT_EQ(shadow.ParentShortfall(demands), 4);

    // Removing 4 GPU pages in one parent empties it and reduces only the shared shortfall.
    const std::int32_t first_parent = gpu_held[0]->Location().lcm_block_id;
    std::vector<CacheBlockLocation> emptied;
    for (const CacheBlockRef& block : gpu_held) {
        if (block->Location().lcm_block_id == first_parent) {
            emptied.push_back(block->Location());
            shadow.Remove(kIndexGroup, block->Location());
        }
    }
    ASSERT_EQ(emptied.size(), 4u);
    EXPECT_EQ(shadow.L1MappedHostGroupShortfall(kHostGroup, demands[kHostGroup]), 2);
    EXPECT_EQ(shadow.SharedParentShortfall(demands), 1);
    EXPECT_EQ(shadow.ParentShortfall(demands), 3);

    // Restoring both restores the exact initial shortfalls.
    shadow.Restore(kHostGroup, host_held[0]->Location());
    for (const CacheBlockLocation loc : emptied) {
        shadow.Restore(kIndexGroup, loc);
    }
    EXPECT_EQ(shadow.L1MappedHostGroupShortfall(kHostGroup, demands[kHostGroup]), 3);
    EXPECT_EQ(shadow.SharedParentShortfall(demands), 2);
    EXPECT_EQ(shadow.ParentShortfall(demands), 5);
}

TEST(IndependentPoolTest, SharedShortfallSkipsLargeIdleIndependentPoolAndUsesParentFit) {
    constexpr std::int32_t kTotalHostPages = 16384;
    constexpr std::int32_t kCachedHostPages = 12000;  // exceeds PreScanUntil's kMaxRetainedEntries = 8192
    Scheduler scheduler{MixedConfig(kTotalHostPages)};
    CacheCoordinator& coordinator = SchedulerTestAccess::Coordinator(scheduler);
    const CacheStore& store = CacheCoordinatorTestAccess::Store(coordinator);
    BlockPool& pool = SchedulerTestAccess::Pool(scheduler);

    // Populate 12,000 old Host pages in independent Group 0, leaving 4,384 free pages.
    {
        auto host_blocks = pool.AcquireBlocks(kHostGroup, kCachedHostPages);
        ASSERT_EQ(host_blocks.size(), static_cast<std::size_t>(kCachedHostPages));
        for (std::int32_t i = 0; i < kCachedHostPages; ++i) {
            coordinator.GroupPrefixIndex(kHostGroup)
                .Register(pool, host_blocks[static_cast<std::size_t>(i)],
                          CacheKey{.group_id = kHostGroup, .content_hash = ContentHash{"host_" + std::to_string(i)}},
                          /*access_epoch=*/static_cast<std::uint64_t>(i) + 1, /*logical_block_index=*/i,
                          CacheBoundaryKind::kChunk, nullptr, nullptr);
        }
    }

    // Fill all 32 shared GPU LCM parents with newer cached dsa_index_k blocks.
    {
        auto gpu_blocks = pool.AcquireBlocks(kIndexGroup, 128);
        ASSERT_EQ(gpu_blocks.size(), 128u);
        for (std::int32_t i = 0; i < 128; ++i) {
            coordinator.GroupPrefixIndex(kIndexGroup)
                .Register(pool, gpu_blocks[static_cast<std::size_t>(i)],
                          CacheKey{.group_id = kIndexGroup, .content_hash = ContentHash{"gpu_" + std::to_string(i)}},
                          /*access_epoch=*/50000 + static_cast<std::uint64_t>(i), /*logical_block_index=*/i,
                          CacheBoundaryKind::kChunk, nullptr, nullptr);
        }
    }
    ASSERT_EQ(pool.NumEmptyLcmBlocks(), 0);
    ASSERT_EQ(pool.NumAvailableSlots(kHostGroup), kTotalHostPages - kCachedHostPages);

    // Demand fits easily on Host (independent_shortfall == 0) but needs 2 shared GPU parents.
    auto block_demands = MakeZeroDemands(store);
    block_demands[kHostGroup].any_bucket_blocks = 8;
    block_demands[kIndexGroup].any_bucket_blocks = 8;

    std::pmr::monotonic_buffer_resource arena;
    const CacheEvictionCandidates::LocationSet empty_locations{&arena};
    const ParentFitOutcome outcome =
        PlanParentFitEviction(store, pool, block_demands, CheckpointAging{}, empty_locations, {}, empty_locations,
                              /*expand_state_siblings=*/false);
    ASSERT_EQ(outcome.status, ParentFitStatus::kFit);
    EXPECT_LE(outcome.eviction.block_candidates, 16u) << "idle Host independent pool must not be scanned";
    EXPECT_EQ(outcome.eviction.group_scans, 1u);
    ASSERT_EQ(outcome.eviction.entries.size(), 8u);
    for (const ParentFitEviction::Entry& entry : outcome.eviction.entries) {
        EXPECT_NE(entry.trigger.group_id, kHostGroup) << "no Host independent page may be evicted";
        EXPECT_EQ(entry.trigger.group_id, kIndexGroup);
    }

    // Verify AdmissionPlanner takes the parent-fit fast path, matches the walk,
    // and leaves all 12,000 Host pages untouched on commit.
    std::vector<BlockTable> tables(static_cast<std::size_t>(coordinator.NumGroups()));
    std::vector<GroupDemand> demands;
    demands.reserve(tables.size());
    for (std::size_t i = 0; i < tables.size(); ++i) {
        if (coordinator.GroupIsState(i)) {
            demands.push_back(GroupDemand{.table = &tables[i], .extent = StateStep{StateStep::Kind::kRotate}});
        } else {
            demands.push_back(GroupDemand{.table = &tables[i], .extent = DenseGrowth{8}});
        }
    }
    CountingIndependentPlanner::shortcuts = 0;
    const auto shortcut = planAdmissionWith<CountingIndependentPlanner>(
        store, CheckpointAging{}, coordinator.Prober().ProbePrefix({}), demands, std::nullopt, std::nullopt, {}, {},
        /*evicts_segments=*/false, nullptr);
    const auto walk = planAdmissionWith<WalkIndependentPlanner>(
        store, CheckpointAging{}, coordinator.Prober().ProbePrefix({}), demands, std::nullopt, std::nullopt, {}, {},
        /*evicts_segments=*/false, nullptr);
    ASSERT_TRUE(shortcut.has_value());
    ASSERT_TRUE(walk.has_value());
    EXPECT_EQ(CountingIndependentPlanner::shortcuts, 1u);
    EXPECT_EQ(IndependentVictimsOf(*shortcut), IndependentVictimsOf(*walk));
    for (const VictimSet& set : shortcut->eviction.victims) {
        for (const VictimSet::Member& member : set.members) {
            EXPECT_NE(member.group_id, kHostGroup);
        }
    }

    const auto admitted = coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, RequestProgress{}, {},
                                            std::nullopt, std::nullopt, {}, {});
    ASSERT_TRUE(admitted.has_value());
    EXPECT_EQ(coordinator.GroupPrefixIndex(kHostGroup).NumEntries(pool), static_cast<std::size_t>(kCachedHostPages));
    EXPECT_LT(coordinator.GroupPrefixIndex(kIndexGroup).NumEntries(pool), 128u);
}

TEST(IndependentPoolTest, IndependentShortfallSkipsIdleSharedGroupsAndUsesParentFit) {
    constexpr std::int32_t kTotalHostPages = 64;
    Scheduler scheduler{MixedConfig(kTotalHostPages)};
    CacheCoordinator& coordinator = SchedulerTestAccess::Coordinator(scheduler);
    const CacheStore& store = CacheCoordinatorTestAccess::Store(coordinator);
    BlockPool& pool = SchedulerTestAccess::Pool(scheduler);

    // Populate shared GPU groups with very old cached entries while keeping 20+ empty parents.
    {
        auto index_blocks = pool.AcquireBlocks(kIndexGroup, 16);
        auto swa_blocks = pool.AcquireBlocks(kSwaGroup, 8);
        auto state_blocks = pool.AcquireBlocks(kFirstStateGroup, 2);
        for (std::size_t i = 0; i < index_blocks.size(); ++i) {
            coordinator.GroupPrefixIndex(kIndexGroup)
                .Register(pool, index_blocks[i],
                          CacheKey{.group_id = kIndexGroup, .content_hash = ContentHash{"idx_" + std::to_string(i)}},
                          /*access_epoch=*/i + 1, static_cast<std::int32_t>(i), CacheBoundaryKind::kChunk, nullptr,
                          nullptr);
        }
        for (std::size_t i = 0; i < swa_blocks.size(); ++i) {
            coordinator.GroupPrefixIndex(kSwaGroup).Register(
                pool, swa_blocks[i],
                CacheKey{.group_id = kSwaGroup, .content_hash = ContentHash{"swa_" + std::to_string(i)}},
                /*access_epoch=*/i + 1, static_cast<std::int32_t>(i), CacheBoundaryKind::kChunk, nullptr, nullptr);
        }
        for (std::size_t i = 0; i < state_blocks.size(); ++i) {
            coordinator.GroupPrefixIndex(kFirstStateGroup)
                .Register(
                    pool, state_blocks[i],
                    CacheKey{.group_id = kFirstStateGroup, .content_hash = ContentHash{"st_" + std::to_string(i)}},
                    /*access_epoch=*/i + 1, -1, CacheBoundaryKind::kEndpoint, nullptr, nullptr);
        }
    }
    // Fill independent Host Group 0 completely with newer entries (epochs 100..163).
    std::vector<CacheBlockLocation> host_locations;
    {
        auto host_blocks = pool.AcquireBlocks(kHostGroup, kTotalHostPages);
        ASSERT_EQ(host_blocks.size(), static_cast<std::size_t>(kTotalHostPages));
        for (std::int32_t i = 0; i < kTotalHostPages; ++i) {
            host_locations.push_back(host_blocks[static_cast<std::size_t>(i)]->Location());
            coordinator.GroupPrefixIndex(kHostGroup)
                .Register(pool, host_blocks[static_cast<std::size_t>(i)],
                          CacheKey{.group_id = kHostGroup, .content_hash = ContentHash{"h_" + std::to_string(i)}},
                          /*access_epoch=*/100 + static_cast<std::uint64_t>(i), i, CacheBoundaryKind::kChunk, nullptr,
                          nullptr);
        }
    }
    ASSERT_GT(pool.NumEmptyLcmBlocks(), 20);
    ASSERT_EQ(pool.NumAvailableSlots(kHostGroup), 0);

    // Demand needs 4 Host pages (independent_shortfall == 4) and 1 shared parent (shared_shortfall == 0).
    auto block_demands = MakeZeroDemands(store);
    block_demands[kHostGroup].any_bucket_blocks = 4;
    block_demands[kIndexGroup].any_bucket_blocks = 4;

    std::pmr::monotonic_buffer_resource arena;
    const CacheEvictionCandidates::LocationSet empty_locations{&arena};
    const ParentFitOutcome outcome =
        PlanParentFitEviction(store, pool, block_demands, CheckpointAging{}, empty_locations, {}, empty_locations,
                              /*expand_state_siblings=*/false);
    ASSERT_EQ(outcome.status, ParentFitStatus::kFit);
    EXPECT_EQ(outcome.eviction.group_scans, 1u) << "only independent Group 0 should be scanned";
    EXPECT_EQ(outcome.eviction.block_candidates, 4u) << "only the 4 oldest Group 0 entries should be scanned";
    ASSERT_EQ(outcome.eviction.entries.size(), 4u);
    for (std::size_t i = 0; i < 4; ++i) {
        EXPECT_EQ(outcome.eviction.entries[i].trigger.group_id, kHostGroup);
        EXPECT_EQ(outcome.eviction.entries[i].trigger.location, host_locations[i]);
    }

    // Shared-group request reclaims (e.g. a cached draft_swa or State reclaim)
    // must neither force kIneligible nor trigger shared-group scanning when
    // shared_shortfall == 0.
    {
        std::vector<CacheEvictionCandidates::Candidate> shared_reclaims;
        CacheEvictionCandidates::LocationSet shared_reclaim_locs{&arena};
        coordinator.GroupPrefixIndex(kSwaGroup).ForEachEntry(pool, [&](const CacheKey&, const auto& snap) {
            if (shared_reclaims.empty()) {
                shared_reclaim_locs.insert(snap.location);
                shared_reclaims.push_back(
                    CacheEvictionCandidates::MakeCandidate(store.Groups()[kSwaGroup], snap.location, snap.metadata));
            }
        });
        coordinator.GroupPrefixIndex(kFirstStateGroup).ForEachEntry(pool, [&](const CacheKey&, const auto& snap) {
            if (shared_reclaims.size() == 1) {
                shared_reclaim_locs.insert(snap.location);
                shared_reclaims.push_back(CacheEvictionCandidates::MakeCandidate(store.Groups()[kFirstStateGroup],
                                                                                 snap.location, snap.metadata));
            }
        });
        ASSERT_EQ(shared_reclaims.size(), 2u);
        CacheEvictionCandidates::Sort(shared_reclaims);
        const ParentFitOutcome with_reclaims =
            PlanParentFitEviction(store, pool, block_demands, CheckpointAging{}, empty_locations, shared_reclaims,
                                  shared_reclaim_locs, /*expand_state_siblings=*/false);
        ASSERT_EQ(with_reclaims.status, ParentFitStatus::kFit);
        EXPECT_EQ(with_reclaims.eviction.group_scans, 1u);
        EXPECT_EQ(with_reclaims.eviction.block_candidates, 4u);
        ASSERT_EQ(with_reclaims.eviction.entries.size(), 4u);
        for (std::size_t i = 0; i < 4; ++i) {
            EXPECT_EQ(with_reclaims.eviction.entries[i].trigger.group_id, kHostGroup);
            EXPECT_EQ(with_reclaims.eviction.entries[i].trigger.location, host_locations[i]);
        }
        AdmissionCandidateConstraints reclaim_constraints{&arena};
        reclaim_constraints.request_reclaim_candidates = shared_reclaims;
        for (const auto& c : shared_reclaims) {
            reclaim_constraints.request_reclaim_locations.insert(c.location);
        }
        const auto brute =
            BruteForceAllGroupsEviction(store, pool, block_demands, CheckpointAging{}, reclaim_constraints);
        ASSERT_EQ(brute.size(), 4u);
        for (std::size_t i = 0; i < 4; ++i) {
            EXPECT_EQ(brute[i].first, kHostGroup);
            EXPECT_EQ(brute[i].second, host_locations[i]);
        }
    }

    // Verify AdmissionPlanner fast path + walk parity and zero GPU victims on commit.
    std::vector<BlockTable> tables(static_cast<std::size_t>(coordinator.NumGroups()));
    std::vector<GroupDemand> demands;
    demands.reserve(tables.size());
    for (std::size_t i = 0; i < tables.size(); ++i) {
        if (coordinator.GroupIsState(i)) {
            demands.push_back(GroupDemand{.table = &tables[i], .extent = StateStep{StateStep::Kind::kRotate}});
        } else {
            demands.push_back(GroupDemand{.table = &tables[i], .extent = DenseGrowth{8}});
        }
    }
    CountingIndependentPlanner::shortcuts = 0;
    const auto shortcut = planAdmissionWith<CountingIndependentPlanner>(
        store, CheckpointAging{}, coordinator.Prober().ProbePrefix({}), demands, std::nullopt, std::nullopt, {}, {},
        /*evicts_segments=*/false, nullptr);
    const auto walk = planAdmissionWith<WalkIndependentPlanner>(
        store, CheckpointAging{}, coordinator.Prober().ProbePrefix({}), demands, std::nullopt, std::nullopt, {}, {},
        /*evicts_segments=*/false, nullptr);
    ASSERT_TRUE(shortcut.has_value());
    ASSERT_TRUE(walk.has_value());
    EXPECT_EQ(CountingIndependentPlanner::shortcuts, 1u);
    EXPECT_EQ(IndependentVictimsOf(*shortcut), IndependentVictimsOf(*walk));
    ASSERT_EQ(shortcut->eviction.victims.size(), 4u);
    for (const VictimSet& set : shortcut->eviction.victims) {
        for (const VictimSet::Member& member : set.members) {
            EXPECT_EQ(member.group_id, kHostGroup);
        }
    }

    const auto admitted = coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, RequestProgress{}, {},
                                            std::nullopt, std::nullopt, {}, {});
    ASSERT_TRUE(admitted.has_value());
    EXPECT_EQ(coordinator.GroupPrefixIndex(kIndexGroup).NumEntries(pool), 16u);
    EXPECT_EQ(coordinator.GroupPrefixIndex(kSwaGroup).NumEntries(pool), 8u);
    EXPECT_EQ(coordinator.GroupPrefixIndex(kFirstStateGroup).NumEntries(pool), 2u);
    EXPECT_EQ(coordinator.GroupPrefixIndex(kHostGroup).NumEntries(pool), static_cast<std::size_t>(kTotalHostPages - 4));
}

TEST(IndependentPoolTest, JointShortfallStopsPreScanAtGroupShortfallAndMatchesWalk) {
    constexpr std::int32_t kTotalHostPages = 12000;
    constexpr std::int32_t kCachedHostPages = 11998;  // 2 free pages left
    Scheduler scheduler{MixedConfig(kTotalHostPages)};
    CacheCoordinator& coordinator = SchedulerTestAccess::Coordinator(scheduler);
    const CacheStore& store = CacheCoordinatorTestAccess::Store(coordinator);
    BlockPool& pool = SchedulerTestAccess::Pool(scheduler);

    // Fill Host independent Group 0 with 11,998 old entries in distinct epochs 1..11998.
    std::vector<CacheBlockLocation> host_locations;
    host_locations.reserve(kCachedHostPages);
    {
        auto host_blocks = pool.AcquireBlocks(kHostGroup, kCachedHostPages);
        ASSERT_EQ(host_blocks.size(), static_cast<std::size_t>(kCachedHostPages));
        for (std::int32_t i = 0; i < kCachedHostPages; ++i) {
            host_locations.push_back(host_blocks[static_cast<std::size_t>(i)]->Location());
            coordinator.GroupPrefixIndex(kHostGroup)
                .Register(pool, host_blocks[static_cast<std::size_t>(i)],
                          CacheKey{.group_id = kHostGroup, .content_hash = ContentHash{"jh_" + std::to_string(i)}},
                          /*access_epoch=*/static_cast<std::uint64_t>(i) + 1, i, CacheBoundaryKind::kChunk, nullptr,
                          nullptr);
        }
    }
    // Fill all 32 shared GPU LCM parents with newer dsa_index_k entries (epochs 50000..50127).
    {
        auto gpu_blocks = pool.AcquireBlocks(kIndexGroup, 128);
        ASSERT_EQ(gpu_blocks.size(), 128u);
        for (std::int32_t i = 0; i < 128; ++i) {
            coordinator.GroupPrefixIndex(kIndexGroup)
                .Register(pool, gpu_blocks[static_cast<std::size_t>(i)],
                          CacheKey{.group_id = kIndexGroup, .content_hash = ContentHash{"jg_" + std::to_string(i)}},
                          /*access_epoch=*/50000 + static_cast<std::uint64_t>(i), i, CacheBoundaryKind::kChunk, nullptr,
                          nullptr);
        }
    }
    ASSERT_EQ(pool.NumEmptyLcmBlocks(), 0);
    ASSERT_EQ(pool.NumAvailableSlots(kHostGroup), 2);

    // Demand needs 5 Host pages (independent_shortfall == 3) and 8 GPU blocks (shared_shortfall == 2 parents).
    auto block_demands = MakeZeroDemands(store);
    block_demands[kHostGroup].any_bucket_blocks = 5;
    block_demands[kIndexGroup].any_bucket_blocks = 8;

    // 1) PreScanUntil with PreScanAction::kNextGroup stops scanning Group 0 after
    //    only 3 entries instead of walking all 11,998 Host pages.
    {
        CacheEvictionCandidates candidates{store.Groups(), pool, CheckpointAging{}};
        ShadowOccupancy maximum{pool, store.Groups()};
        std::int64_t host_short = maximum.L1MappedHostGroupShortfall(kHostGroup, block_demands[kHostGroup]);
        std::int64_t shared_short = maximum.SharedParentShortfall(block_demands);
        ASSERT_EQ(host_short, 3);
        ASSERT_EQ(shared_short, 2);
        std::size_t host_entries_scanned = 0;
        const bool ok = candidates.PreScanUntil(
            [&](std::uint32_t group_id, std::span<const PrefixCacheIndex::EvictionCandidate> entries) {
                if (pool.IsL1MappedHostGroup(group_id)) {
                    for (const auto& entry : entries) {
                        ++host_entries_scanned;
                        maximum.Remove(group_id, entry.location);
                        if (--host_short == 0) {
                            return shared_short == 0 ? CacheEvictionCandidates::PreScanAction::kFit
                                                     : CacheEvictionCandidates::PreScanAction::kNextGroup;
                        }
                    }
                    return CacheEvictionCandidates::PreScanAction::kContinue;
                }
                for (const auto& entry : entries) {
                    maximum.Remove(group_id, entry.location);
                }
                shared_short = maximum.SharedParentShortfall(block_demands);
                if (shared_short == 0) {
                    return host_short == 0 ? CacheEvictionCandidates::PreScanAction::kFit
                                           : CacheEvictionCandidates::PreScanAction::kNextGroup;
                }
                return CacheEvictionCandidates::PreScanAction::kContinue;
            },
            [&](std::uint32_t group_id) {
                return pool.IsL1MappedHostGroup(group_id) ? host_short > 0 : shared_short > 0;
            });
        EXPECT_TRUE(ok);
        EXPECT_EQ(host_entries_scanned, 3u) << "PreScanUntil must leave Group 0 immediately once its shortfall hits 0";

        // Replaying candidates after an early kNextGroup preserves exact epoch order past the 3 retained snapshots.
        std::pmr::monotonic_buffer_resource replay_arena;
        const CacheEvictionCandidates::LocationSet empty{&replay_arena};
        for (std::size_t i = 0; i < 6; ++i) {
            const auto next = candidates.Next({}, empty, empty, [](CacheBlockLocation) { return false; });
            ASSERT_TRUE(next.has_value());
            EXPECT_EQ(next->group_id, kHostGroup);
            EXPECT_EQ(next->location, host_locations[i]);
        }
    }

    // 2) PlanParentFitEviction scans only the tiny needed prefix of Group 0 + GPU
    //    and matches the brute-force all-groups walk + Minimize bit-for-bit.
    std::pmr::monotonic_buffer_resource arena;
    AdmissionCandidateConstraints empty_constraints{&arena};
    const ParentFitOutcome outcome =
        PlanParentFitEviction(store, pool, block_demands, CheckpointAging{}, empty_constraints.protected_locations, {},
                              empty_constraints.request_reclaim_locations, /*expand_state_siblings=*/false);
    ASSERT_EQ(outcome.status, ParentFitStatus::kFit);
    EXPECT_LE(outcome.eviction.block_candidates, 24u)
        << "PlanParentFitEviction must stop scanning Group 0 once its shortfall is covered";

    std::vector<std::pair<std::uint32_t, CacheBlockLocation>> parent_fit_victims;
    {
        CacheEvictionPlan plan{pool, store.Groups()};
        std::vector<SimpleVictimSet> sets;
        for (const ParentFitEviction::Entry& entry : outcome.eviction.entries) {
            plan.Remove(entry.trigger.group_id, entry.trigger.location);
            sets.push_back(SimpleVictimSet{.members = {{entry.trigger.group_id, entry.trigger.location}}});
        }
        sets = plan.Minimize(std::move(sets), block_demands);
        for (const SimpleVictimSet& set : sets) {
            for (const SimpleVictimMember& m : set.members) {
                parent_fit_victims.emplace_back(m.group_id, m.location);
            }
        }
    }
    const auto brute_force =
        BruteForceAllGroupsEviction(store, pool, block_demands, CheckpointAging{}, empty_constraints);
    EXPECT_EQ(parent_fit_victims, brute_force);

    // 3) Full AdmissionPlanner shortcut vs WalkIndependentPlanner parity on joint shortfall.
    std::vector<BlockTable> tables(static_cast<std::size_t>(coordinator.NumGroups()));
    std::vector<GroupDemand> demands;
    demands.reserve(tables.size());
    for (std::size_t i = 0; i < tables.size(); ++i) {
        if (coordinator.GroupIsState(i)) {
            demands.push_back(GroupDemand{.table = &tables[i], .extent = StateStep{StateStep::Kind::kRotate}});
        } else {
            demands.push_back(GroupDemand{.table = &tables[i], .extent = DenseGrowth{10}});
        }
    }
    CountingIndependentPlanner::shortcuts = 0;
    const auto shortcut = planAdmissionWith<CountingIndependentPlanner>(
        store, CheckpointAging{}, coordinator.Prober().ProbePrefix({}), demands, std::nullopt, std::nullopt, {}, {},
        /*evicts_segments=*/false, nullptr);
    const auto walk = planAdmissionWith<WalkIndependentPlanner>(
        store, CheckpointAging{}, coordinator.Prober().ProbePrefix({}), demands, std::nullopt, std::nullopt, {}, {},
        /*evicts_segments=*/false, nullptr);
    ASSERT_TRUE(shortcut.has_value());
    ASSERT_TRUE(walk.has_value());
    EXPECT_EQ(CountingIndependentPlanner::shortcuts, 1u);
    EXPECT_EQ(IndependentVictimsOf(*shortcut), IndependentVictimsOf(*walk));

    std::size_t host_victims = 0;
    std::size_t shared_victims = 0;
    for (const VictimSet& set : shortcut->eviction.victims) {
        for (const VictimSet::Member& member : set.members) {
            if (member.group_id == kHostGroup) {
                ++host_victims;
            } else {
                ++shared_victims;
            }
        }
    }
    EXPECT_EQ(host_victims, 3u);
    EXPECT_GT(shared_victims, 0u);

    // 4) Impossible admission when GPU is fully protected returns kImpossible cleanly.
    CacheEvictionCandidates::LocationSet all_gpu_protected{&arena};
    coordinator.GroupPrefixIndex(kIndexGroup).ForEachEntry(pool, [&](const CacheKey&, const auto& snap) {
        all_gpu_protected.insert(snap.location);
    });
    const ParentFitOutcome impossible =
        PlanParentFitEviction(store, pool, block_demands, CheckpointAging{}, all_gpu_protected, {},
                              empty_constraints.request_reclaim_locations, /*expand_state_siblings=*/false);
    EXPECT_EQ(impossible.status, ParentFitStatus::kImpossible);
}

TEST(IndependentPoolTest, RandomizedMixedPoolParentFitMatchesWalkWithStateAgingAndReclaims) {
    constexpr std::int32_t kPage = 2;
    for (const std::int32_t gpu_shards : {1, 2}) {
        SchedulerConfig config = MixedConfig(/*l1_mapped_host_blocks=*/26);
        config.device_allocator.total_pages = 25;  // 24 usable shared LCM parents
        config.checkpoint_retention_requests = 2;
        config.checkpoint_retention_leaf_distance = 0;
        for (CacheGroupConfig& group : config.cache_groups) {
            if (!group.l1_mapped_host_pool) {
                group.total_pages = 24 * group.cache_blocks_per_lcm_block + 1;
            }
            if (group.group_id == "dsa_index_k") {
                group.shard_count = gpu_shards;
            }
        }
        Scheduler scheduler{config};
        CacheCoordinator& coordinator = SchedulerTestAccess::Coordinator(scheduler);
        const BlockPool& pool = SchedulerTestAccess::Pool(scheduler);

        struct Req {
            std::vector<std::int32_t> tokens;
            std::vector<std::string> hashes;
            std::vector<BlockTable> tables;
            std::int32_t hit_pages{0};
            std::int32_t computed{0};
            std::uint64_t access_epoch{0};
        };

        std::mt19937 random(20261212u + static_cast<std::uint32_t>(gpu_shards));
        const auto pick = [&](std::size_t size) { return static_cast<std::size_t>(random() % size); };
        std::vector<std::vector<std::int32_t>> histories;
        std::vector<Req> active;
        std::int32_t next_token = 1;
        CountingIndependentPlanner::shortcuts = 0;
        std::size_t shared_only_evictions = 0;
        std::size_t independent_only_evictions = 0;
        std::size_t joint_evictions = 0;

        const auto admit_req = [&](Req& req, std::int32_t tokens, StateStep state_step) -> bool {
            const bool first_chunk = req.computed == 0;
            const std::span<const std::string> probed =
                first_chunk ? std::span<const std::string>{req.hashes}.first(
                                  static_cast<std::size_t>(req.tokens.size() - 1) / kPage)
                            : std::span<const std::string>{};
            std::vector<GroupDemand> demands;
            demands.reserve(req.tables.size());
            for (std::size_t i = 0; i < req.tables.size(); ++i) {
                if (coordinator.GroupIsState(i)) {
                    demands.push_back(GroupDemand{.table = &req.tables[i], .extent = state_step, .reserve_tokens = 0});
                } else {
                    demands.push_back(
                        GroupDemand{.table = &req.tables[i], .extent = DenseGrowth{tokens}, .reserve_tokens = 0});
                }
            }
            const std::optional<std::int32_t> computed =
                first_chunk ? std::nullopt : std::optional<std::int32_t>{req.computed};
            const auto plan = [&]<typename Planner>(std::optional<std::int32_t> copy_in_point) {
                return planAdmissionWith<Planner>(
                    coordinator.Store(), coordinator.History().CheckpointAgingFor(CacheTier::kDevice),
                    coordinator.Prober().ProbePrefix(probed), demands, computed, copy_in_point, /*shapes=*/{},
                    /*planned_claim_locations=*/{}, /*evicts_segments=*/false, nullptr);
            };
            const auto expect_same_plan = [&](std::optional<std::int32_t> copy_in_point) {
                const auto shortcut = plan.template operator()<CountingIndependentPlanner>(copy_in_point);
                const auto walk = plan.template operator()<WalkIndependentPlanner>(copy_in_point);
                EXPECT_EQ(shortcut.has_value(), walk.has_value());
                if (shortcut && walk) {
                    EXPECT_EQ(IndependentVictimsOf(*shortcut), IndependentVictimsOf(*walk));
                    EXPECT_EQ(IndependentCopyInsOf(*shortcut), IndependentCopyInsOf(*walk));
                    if (!copy_in_point) {
                        bool has_host = false;
                        bool has_shared = false;
                        for (const VictimSet& set : shortcut->eviction.victims) {
                            for (const VictimSet::Member& member : set.members) {
                                has_host = has_host || member.group_id == kHostGroup;
                                has_shared = has_shared || member.group_id != kHostGroup;
                            }
                        }
                        if (has_host && has_shared) {
                            ++joint_evictions;
                        } else if (has_host) {
                            ++independent_only_evictions;
                        } else if (has_shared) {
                            ++shared_only_evictions;
                        }
                    }
                }
                return walk.has_value();
            };
            const bool fits = expect_same_plan(std::nullopt);
            const auto prompt_tokens = static_cast<std::int32_t>(req.tokens.size());
            if (prompt_tokens % kPage != 0) {
                expect_same_plan(prompt_tokens);
            }
            const auto result = coordinator.Admit(
                coordinator.Prober().ProbePrefix(probed), demands,
                first_chunk ? RequestProgress{} : RequestProgress{.num_computed_tokens = req.computed}, {},
                std::nullopt, first_chunk ? std::nullopt : std::optional<std::uint64_t>{req.access_epoch}, {}, {});
            EXPECT_EQ(result.has_value(), fits);
            if (!result) {
                return false;
            }
            if (first_chunk) {
                req.hit_pages = result->device_prefix_tokens / kPage;
                req.computed = result->device_prefix_tokens;
                req.access_epoch = result->access_epoch;
            }
            req.computed += tokens;
            return true;
        };

        const auto finish_req = [&](Req& req, bool publish_state) {
            const std::int32_t pages = req.computed / kPage;
            if (req.hit_pages < pages) {
                const std::size_t covered_tokens = static_cast<std::size_t>(pages) * static_cast<std::size_t>(kPage);
                const RequestProgress progress{
                    .completed_pages =
                        CompletedPages{
                            .tokens = std::span<const std::int32_t>{req.tokens}.first(covered_tokens),
                            .prefix_hashes = std::span<const std::string>{req.hashes}.first(pages),
                            .first_new_prefix_page = req.hit_pages,
                            .publish_state = publish_state,
                            .boundary_kind = CacheBoundaryKind::kEndpoint,
                            .stream_completed_to_host = false,
                        },
                    .num_computed_tokens = req.computed,
                };
                coordinator.CacheCompletedBlocks(req.tables, progress, req.access_epoch);
            }
            req.tables.clear();
        };

        for (int step = 0; step < 3000; ++step) {
            const std::uint32_t action = random() % 10;
            if (action < 4 && active.size() < 4) {
                Req req;
                if (!histories.empty() && random() % 2 == 0) {
                    const std::size_t recent = std::min<std::size_t>(histories.size(), 8);
                    const auto& base = histories[histories.size() - 1 - pick(recent)];
                    const std::size_t prefix_pages =
                        (random() % 2 == 0) ? (base.size() / kPage) : (1 + pick(base.size() / kPage));
                    req.tokens.assign(base.begin(), base.begin() + static_cast<std::ptrdiff_t>(prefix_pages * kPage));
                }
                req.tokens.push_back(-next_token++);
                const std::size_t tail = (random() % 2 == 0) ? 0 : 1;
                const auto length = req.tokens.size() + kPage * (1 + pick(5)) + tail;
                while (req.tokens.size() < length) {
                    req.tokens.push_back(next_token++);
                }
                if (tail == 0) {
                    req.tokens.resize((req.tokens.size() / kPage) * kPage);
                }
                const TokenContainer container(req.tokens);
                req.hashes = ComputePrefixHashes(container.FullPrefixPages(kPage, false), "");
                req.tables.resize(static_cast<std::size_t>(coordinator.NumGroups()));
                const std::int32_t chunk = kPage * (1 + static_cast<std::int32_t>(pick(3)));
                const std::int32_t hit =
                    coordinator.Prober()
                        .ProbePrefix(std::span<const std::string>{req.hashes}.first((req.tokens.size() - 1) / kPage))
                        .device.num_common_tokens;
                if (admit_req(req, std::min<std::int32_t>(chunk, static_cast<std::int32_t>(req.tokens.size()) - hit),
                              StateStep{StateStep::Kind::kRotate})) {
                    active.push_back(std::move(req));
                }
            } else if (action < 8 && !active.empty()) {
                const std::size_t index = pick(active.size());
                Req& req = active[index];
                const std::int32_t remaining = static_cast<std::int32_t>(req.tokens.size()) - req.computed;
                const StateStep state_step =
                    (random() % 2 == 0) ? StateStep{StateStep::Kind::kRelease} : StateStep{StateStep::Kind::kRotate};
                if (remaining == 0 ||
                    !admit_req(req, std::min<std::int32_t>(remaining, kPage * (1 + pick(3))), state_step)) {
                    if (random() % 4 != 0) {
                        const bool publish_state = req.computed >= kPage && req.computed % kPage == 0;
                        finish_req(req, publish_state);
                        histories.push_back(req.tokens);
                    }
                    active.erase(active.begin() + static_cast<std::ptrdiff_t>(index));
                }
            } else {
                std::vector<std::pair<std::uint32_t, CacheBlockLocation>> cached;
                for (std::uint32_t g = 0; g < static_cast<std::uint32_t>(coordinator.NumGroups()); ++g) {
                    coordinator.GroupPrefixIndex(static_cast<std::int32_t>(g))
                        .ForEachEntry(pool, [&](const CacheKey&, const auto& snapshot) {
                            if (!snapshot.pinned) cached.emplace_back(g, snapshot.location);
                        });
                }
                for (int i = 0; i < 3 && !cached.empty(); ++i) {
                    const auto [g, location] = cached[pick(cached.size())];
                    CacheCoordinatorTestAccess::EvictCachedBlock(coordinator, g, location);
                }
            }
            if (HasFailure()) {
                FAIL() << "shards=" << gpu_shards << " step=" << step;
            }
        }
        for (Req& req : active) {
            req.tables.clear();
        }
        EXPECT_GT(CountingIndependentPlanner::shortcuts, 100u);
        EXPECT_GT(shared_only_evictions, 10u);
        EXPECT_GT(independent_only_evictions, 10u);
        EXPECT_GT(joint_evictions, 10u);
    }
}

TEST(IndependentPoolTest, SegmentedLocationIndexRejectsInvalidBounds) {
    EXPECT_THROW((SegmentedLocationIndex<int>{/*packing=*/0, /*parents=*/1, 0, /*first_parent=*/1}),
                 std::runtime_error);
    EXPECT_THROW((SegmentedLocationIndex<int>{/*packing=*/-1, /*parents=*/1, 0, /*first_parent=*/1}),
                 std::runtime_error);
    EXPECT_THROW((SegmentedLocationIndex<int>{/*packing=*/1, /*parents=*/-1, 0, /*first_parent=*/1}),
                 std::runtime_error);
    EXPECT_THROW((SegmentedLocationIndex<int>{/*packing=*/1, /*parents=*/1, 0, /*first_parent=*/0}),
                 std::runtime_error);
    EXPECT_THROW((SegmentedLocationIndex<int>{/*packing=*/1, /*parents=*/1, 0, /*first_parent=*/-2}),
                 std::runtime_error);
    SegmentedLocationIndex<int> empty_index{/*packing=*/4, /*parents=*/0, 0, /*first_parent=*/1};
    EXPECT_EQ(empty_index.Find({1, 0}), 0);
}

TEST(IndependentPoolTest, BlockPoolDeDisguiseWideBitmapAndCrossPoolGuards) {
    constexpr std::int32_t kSharedParents = 4;
    constexpr std::int32_t kL1MappedHostBlocks = 130;  // spans > 2 inline 64-bit bitmap words
    constexpr std::uint32_t kSharedGroup = 1;
    BlockPool pool{kSharedParents, {1, 4}};
    pool.RegisterL1MappedHostGroup(kHostGroup, kL1MappedHostBlocks);
    pool.RegisterGroup(kSharedGroup, 4, 1);

    EXPECT_EQ(pool.NumLcmBlocks(), kSharedParents);
    EXPECT_TRUE(pool.HasL1MappedHostGroups());
    EXPECT_TRUE(pool.IsL1MappedHostGroup(kHostGroup));
    EXPECT_FALSE(pool.IsL1MappedHostGroup(kSharedGroup));
    EXPECT_EQ(pool.L1MappedHostBlockCount(kHostGroup), kL1MappedHostBlocks);

    const BlockPool::LocationParentRange host_range = pool.LocationParents(kHostGroup);
    const BlockPool::LocationParentRange shared_range = pool.LocationParents(kSharedGroup);
    EXPECT_EQ(host_range.first, kSharedParents + 1);
    EXPECT_EQ(host_range.count, 1);
    EXPECT_EQ(shared_range.first, 1);
    EXPECT_EQ(shared_range.count, kSharedParents);
    EXPECT_TRUE(pool.IsL1MappedHostParent(host_range.first));
    EXPECT_FALSE(pool.IsL1MappedHostParent(1));

    // Cross-pool guards must fail loudly.
    EXPECT_THROW(pool.Packing(kHostGroup), std::runtime_error);
    EXPECT_THROW(pool.MinimumParentOccupancy(kHostGroup), std::runtime_error);
    EXPECT_THROW(pool.OccupiedLocations(host_range.first), std::runtime_error);
    EXPECT_THROW(pool.RegisterGroup(kHostGroup, 1, 1), std::runtime_error);
    EXPECT_THROW(pool.ResolveCacheBlockId(kSharedGroup, {host_range.first, 0}), std::runtime_error);
    EXPECT_THROW(pool.ResolveCacheBlockId(kHostGroup, {1, 0}), std::runtime_error);
    EXPECT_THROW(pool.AcquireBlockAt(kHostGroup, {host_range.first, 0}), std::runtime_error);

    // Wide bitmap acquire / release / recycle across 64-slot word boundaries.
    auto all_blocks = pool.AcquireBlocks(kHostGroup, kL1MappedHostBlocks);
    ASSERT_EQ(all_blocks.size(), static_cast<std::size_t>(kL1MappedHostBlocks));
    EXPECT_EQ(pool.NumAvailableSlots(kHostGroup), 0);
    EXPECT_EQ(pool.NumOccupiedSlots(), kL1MappedHostBlocks);
    EXPECT_EQ(pool.NumEmptyLcmBlocks(), kSharedParents);
    for (std::int32_t s = 0; s < kL1MappedHostBlocks; ++s) {
        const CacheBlockLocation loc{host_range.first, s};
        EXPECT_TRUE(pool.IsOccupied(loc));
        EXPECT_EQ(pool.ResolveCacheBlockId(kHostGroup, loc), s + 1);
    }
    for (const std::int32_t released_slot : {0, 63, 64, 129}) {
        all_blocks[static_cast<std::size_t>(released_slot)].reset();
        EXPECT_FALSE(pool.IsOccupied({host_range.first, released_slot}));
    }
    EXPECT_EQ(pool.NumAvailableSlots(kHostGroup), 4);
    EXPECT_EQ(pool.NumOccupiedSlots(), kL1MappedHostBlocks - 4);
    auto reacquired = pool.AcquireBlocks(kHostGroup, 4);
    ASSERT_EQ(reacquired.size(), 4u);
    EXPECT_EQ(pool.NumAvailableSlots(kHostGroup), 0);
    EXPECT_EQ(pool.NumOccupiedSlots(), kL1MappedHostBlocks);
    for (const std::int32_t released_slot : {0, 63, 64, 129}) {
        EXPECT_TRUE(pool.IsOccupied({host_range.first, released_slot}));
    }
    reacquired.clear();
    all_blocks.clear();
    EXPECT_EQ(pool.NumOccupiedSlots(), 0);
    EXPECT_EQ(pool.NumAvailableSlots(kHostGroup), kL1MappedHostBlocks);
}

TEST(IndependentPoolTest, RejectsGdsEvictionAndHostL2CacheWithL1MappedHostPool) {
    {
        auto config = MixedConfig(12);
        config.prefix_cache_evict_policy = "gds";
        EXPECT_THROW(Scheduler{config}, std::invalid_argument);
    }
    {
        auto config = MixedConfig(12);
        config.disable_l2_cache = false;
        config.host_allocator.total_pages = 33;
        config.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        config = WithHostPackingFromDevice(config);
        EXPECT_THROW(Scheduler{config}, std::invalid_argument);
    }
    {
        auto config = MixedConfig(12);
        config.disable_l2_cache = false;
        config.host_allocator.total_pages = 33;
        config.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteBack;
        config.evict_host_tail_checkpoints_first = true;
        config = WithHostPackingFromDevice(config);
        EXPECT_THROW(Scheduler{config}, std::invalid_argument);
    }
    {
        Scheduler scheduler{MixedConfig(12)};
        CacheCoordinator& coordinator = SchedulerTestAccess::Coordinator(scheduler);
        PrefixCacheEvictionConfig gds;
        gds.policy = PrefixCacheEvictionConfig::Policy::kGds;
        EXPECT_THROW(coordinator.ConfigureEviction(std::move(gds)), std::invalid_argument);
    }
}

TEST(IndependentPoolTest, PrefillWatermarkEnforcesL1MappedHostActiveRatioAndDeduplicatesPrefix) {
    constexpr std::int32_t kHostBlocks = 10;
    SchedulerConfig config = MixedConfig(kHostBlocks);
    config.device_allocator.total_pages = 65;  // 64 shared LCM parents (low shared utilization)
    for (CacheGroupConfig& group : config.cache_groups) {
        if (!group.l1_mapped_host_pool) {
            group.total_pages = 64 * group.cache_blocks_per_lcm_block + 1;
        }
    }
    Scheduler scheduler{config};
    CacheCoordinator& coordinator = SchedulerTestAccess::Coordinator(scheduler);
    const Scheduler::PlanOptions no_watermark{.allow_prefill = true, .apply_prefill_watermark = false};

    // First, publish a 6-block prefix so two live requests can share it.
    const std::vector<std::int32_t> shared_prefix = MakeAlignedTokens(6, /*granularity=*/2, /*start=*/1);
    scheduler.SubmitRequests({RequestSpec{.request_id = "seed", .tokens = shared_prefix, .max_new_tokens = 1}});
    ASSERT_FALSE(FindForwardBatch(scheduler.NextExecutionPlan(no_watermark))->request_ids.empty());
    scheduler.Advance(ExecutionEvent{}
                          .With(forward::ExtendResult{.request_id = "seed", .tokens = {1001}})
                          .With(forward::Finish{.request_id = "seed"}));
    EXPECT_EQ(coordinator.ActiveL1MappedHostBlocks(kHostGroup), 0);

    // Admit two requests sharing the 6-block prefix + 1 unique block each = 8 distinct blocks (8/10 = 0.8 <= 0.9).
    // Without deduplication this would look like 14 > 9 blocks and falsely close the gate.
    auto req_a_tokens = shared_prefix;
    req_a_tokens.push_back(2001);
    auto req_b_tokens = shared_prefix;
    req_b_tokens.push_back(3001);
    scheduler.SubmitRequests({RequestSpec{.request_id = "a", .tokens = req_a_tokens},
                              RequestSpec{.request_id = "b", .tokens = req_b_tokens}});
    ASSERT_EQ(FindForwardBatch(scheduler.NextExecutionPlan(no_watermark))->request_ids.size(), 2u);
    scheduler.Advance(ExecutionEvent{}
                          .With(forward::ExtendResult{.request_id = "a", .tokens = {2002}})
                          .With(forward::ExtendResult{.request_id = "b", .tokens = {3002}}));
    EXPECT_EQ(coordinator.ActiveL1MappedHostBlocks(kHostGroup), 8);

    // Waiting request sees prefill gate OPEN at 0.80 active ratio.
    scheduler.SubmitRequests(
        {RequestSpec{.request_id = "waiter", .tokens = MakeAlignedTokens(1, /*granularity=*/2, /*start=*/9000)}});
    EXPECT_TRUE(scheduler.ProbePrefillGate().wants_prefill);

    // Advance a and b with decode steps that allocate 2 more distinct Host blocks -> 10/10 = 1.0 > 0.9 watermark,
    // while shared LCM usage stays tiny (< 0.4).
    const Scheduler::PlanOptions decode_only{.allow_prefill = false, .apply_prefill_watermark = false};
    for (int step = 0; step < 2; ++step) {
        const auto plan = scheduler.NextExecutionPlan(decode_only);
        ASSERT_FALSE(FindForwardBatch(plan)->request_ids.empty());
        scheduler.Advance(ExecutionEvent{}
                              .With(forward::ExtendResult{.request_id = "a", .tokens = {2010 + step}})
                              .With(forward::ExtendResult{.request_id = "b", .tokens = {3010 + step}}));
    }
    EXPECT_EQ(coordinator.ActiveL1MappedHostBlocks(kHostGroup), 10);
    EXPECT_LT(static_cast<float>(scheduler.ActiveLcmBlocks()) / static_cast<float>(scheduler.TotalLcmBlocks()), 0.5F);
    EXPECT_FALSE(scheduler.ProbePrefillGate().wants_prefill);

    // Finishing both requests drops active blocks to 0 and reopens the gate.
    scheduler.Advance(
        ExecutionEvent{}.With(forward::Finish{.request_id = "a"}).With(forward::Finish{.request_id = "b"}));
    EXPECT_EQ(coordinator.ActiveL1MappedHostBlocks(kHostGroup), 0);
    EXPECT_TRUE(scheduler.ProbePrefillGate().wants_prefill);
}

TEST(IndependentPoolTest, VictimRankingFollowsBottleneckPool) {
    const auto make_two_group_config = [](std::int32_t host_blocks, std::int32_t shared_parents) {
        SchedulerConfig config;
        config.role = Role::kFused;
        config.prefix_granularity = 2;
        config.max_scheduled_tokens = 32;
        config.max_batch_size = 4;
        config.max_resident_requests = 4;
        config.device_allocator.total_pages = shared_parents + 1;
        config.disable_l2_cache = true;
        config.disable_prefix_cache = true;
        config.cache_groups.push_back(CacheGroupConfig{
            .group_id = "full_attention",
            .block_granularity = 2,
            .total_pages = host_blocks + 1,
            .attn_kind = AttnKind::kFull,
            .l1_mapped_host_pool = true,
        });
        config.cache_groups.push_back(CacheGroupConfig{
            .group_id = "gpu_kv",
            .block_granularity = 2,
            .total_pages = shared_parents * 8 + 1,
            .cache_blocks_per_lcm_block = 8,
            .attn_kind = AttnKind::kFull,
        });
        SetTestSnapshotPool(config);
        config.snapshot_allocator.total_pages = 33;
        return WithHostPackingFromDevice(config);
    };

    const auto run_scenario = [&](bool l1_mapped_host_short_only) -> std::string {
        SchedulerConfig config = make_two_group_config(
            /*host_blocks=*/l1_mapped_host_short_only ? 12 : 64,
            /*shared_parents=*/l1_mapped_host_short_only ? 32 : 2);
        Scheduler scheduler{config};
        const Scheduler::PlanOptions prefill_options{.allow_prefill = true, .apply_prefill_watermark = false};
        const Scheduler::PlanOptions decode_options{.allow_prefill = false, .apply_prefill_watermark = false};
        const auto admit_and_finish_prefill = [&](const RequestSpec& spec) {
            scheduler.SubmitRequests({spec});
            const auto plan = scheduler.NextExecutionPlan(prefill_options);
            const auto* batch = FindForwardBatch(plan);
            EXPECT_NE(batch, nullptr);
            EXPECT_TRUE(std::ranges::find(batch->request_ids, spec.request_id) != batch->request_ids.end());
            scheduler.Advance(
                ExecutionEvent{}.With(forward::ExtendResult{.request_id = spec.request_id, .tokens = {9}}));
        };

        // `anchor` (2 prompt tokens + 2 max_new_tokens = 2 blocks) pins 2 slots of shared Parent 1 and stays exempt
        // from retraction because its reserve covers its remaining generation.
        admit_and_finish_prefill(RequestSpec{.request_id = "anchor", .tokens = {1, 2}, .max_new_tokens = 2});
        // `host_heavy` (10 prompt tokens + 1 decode reserve = 6 blocks) fills the remaining 6 slots of Parent 1
        // beside `anchor`: releasable = {shared_lcm_blocks: 0, l1_mapped_host_blocks: 6}.
        admit_and_finish_prefill(
            RequestSpec{.request_id = "host_heavy", .tokens = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19}});
        // `gpu_heavy` (6 prompt tokens + 1 decode reserve = 4 blocks) opens Parent 2 alone (4/8 slots):
        // releasable = {shared_lcm_blocks: 1, l1_mapped_host_blocks: 4}.
        admit_and_finish_prefill(RequestSpec{.request_id = "gpu_heavy", .tokens = {30, 31, 32, 33, 34, 35}});

        // Run one decode step so `host_heavy` and `gpu_heavy` transition to Decoding with 0 available tokens in
        // their last block (still holding 6 and 4 blocks respectively; Parent 1 is 8/8 full, Parent 2 is 4/8).
        {
            const auto decode_plan = scheduler.NextExecutionPlan(decode_options);
            const auto* batch = FindForwardBatch(decode_plan);
            EXPECT_NE(batch, nullptr);
            ExecutionEvent ev;
            for (const std::string& rid : batch->request_ids) {
                ev.With(forward::ExtendResult{.request_id = rid, .tokens = {10}});
            }
            scheduler.Advance(std::move(ev));
        }

        // Ask for a 10-token reserve (5 new blocks) on both decodes:
        //   - l1_mapped_host_short_only: Host has 0 free blocks (needs 5), GPU has 30 empty parents -> Host-only!
        //   - !l1_mapped_host_short_only: Host has 52 free blocks, GPU has 0 empty parents + 4 holes -> GPU-only!
        scheduler.Advance(ExecutionEvent{}
                              .With(forward::UpdateReserveNumTokens{.request_id = "host_heavy",
                                                                    .reserve_num_tokens_in_next_schedule_event = 10})
                              .With(forward::UpdateReserveNumTokens{.request_id = "gpu_heavy",
                                                                    .reserve_num_tokens_in_next_schedule_event = 10}));
        const auto plan = scheduler.NextExecutionPlan(decode_options);
        const SnapshotStoreBatch* store = nullptr;
        for (const auto& op : plan.Operations()) {
            if (const auto* cache_op = std::get_if<CacheOperation>(&op)) {
                if (const auto* batch = std::get_if<SnapshotStoreBatch>(cache_op)) {
                    store = batch;
                    break;
                }
            }
        }
        if (l1_mapped_host_short_only) {
            EXPECT_EQ(store, nullptr)
                << "Host-only shortfall must abort instead of taking a GPU-only snapshot that frees 0 Host data pages";
            EXPECT_FALSE(plan.aborts.empty());
            if (!plan.aborts.empty()) {
                EXPECT_EQ(plan.aborts.front().reason, AbortReason::kImageDoesNotFit);
                return plan.aborts.front().request_id;
            }
            return std::string{};
        }
        EXPECT_TRUE(plan.aborts.empty());
        EXPECT_NE(store, nullptr);
        if (store != nullptr) {
            EXPECT_TRUE(std::ranges::find(store->group_ids.front(), kHostGroup) == store->group_ids.front().end());
            return store->request_ids.front();
        }
        return std::string{};
    };

    EXPECT_EQ(run_scenario(/*l1_mapped_host_short_only=*/true), "host_heavy");
    EXPECT_EQ(run_scenario(/*l1_mapped_host_short_only=*/false), "gpu_heavy");
}

TEST(IndependentPoolTest, NoProgressAbortDetailIncludesL1MappedHostPoolSummary) {
    SchedulerConfig config = MixedConfig(/*l1_mapped_host_blocks=*/6);
    Scheduler scheduler{config};
    // Pin 4 of the 6 L1 mapped host blocks externally so a valid 3-block prompt cannot be admitted alone.
    auto pinned = SchedulerTestAccess::Pool(scheduler).AcquireBlocks(kHostGroup, 4);
    ASSERT_EQ(pinned.size(), 4u);
    const Scheduler::PlanOptions options{.allow_prefill = true, .apply_prefill_watermark = false};
    scheduler.SubmitRequests(
        {RequestSpec{.request_id = "blocked", .tokens = MakeAlignedTokens(2, /*granularity=*/2, /*start=*/1)}});
    std::optional<SchedulerAbort> abort;
    for (std::int64_t round = 0; round < Scheduler::kNoProgressAbortPlans + 2; ++round) {
        const auto plan = scheduler.NextExecutionPlan(options);
        if (!plan.aborts.empty()) {
            abort = plan.aborts.front();
            break;
        }
    }
    ASSERT_TRUE(abort.has_value());
    EXPECT_EQ(abort->request_id, "blocked");
    EXPECT_EQ(abort->reason, AbortReason::kNoProgress);
    EXPECT_NE(abort->detail.find("l1_mapped_host full_attention=2/6"), std::string::npos) << abort->detail;
}

TEST(IndependentPoolTest, EffectiveOccupancyReflectsL1MappedHostBottleneck) {
    // 100 shared GPU LCM parents, 10 L1 mapped host blocks -> 8 Host blocks = 80% while GPU is lightly used.
    SchedulerConfig config = MixedConfig(/*l1_mapped_host_blocks=*/10);
    config.device_allocator.total_pages = 101;
    config.max_scheduled_tokens = 32;
    for (auto& group : config.cache_groups) {
        if (!group.l1_mapped_host_pool) {
            group.total_pages = 1 + 100 * group.cache_blocks_per_lcm_block;
        }
    }
    Scheduler scheduler{config};
    EXPECT_EQ(scheduler.EffectiveActiveLcmBlocks(), 0);
    EXPECT_EQ(scheduler.EffectiveEmptyLcmBlocks(), 100);

    // Admit one 14-token prompt (7 blocks of 2 tokens => 7/10 = 70% of L1 mapped host pool).
    const Scheduler::PlanOptions options{.allow_prefill = true, .apply_prefill_watermark = false};
    scheduler.SubmitRequests(
        {RequestSpec{.request_id = "r1", .tokens = MakeAlignedTokens(7, /*granularity=*/2, /*start=*/1)}});
    const auto plan = scheduler.NextExecutionPlan(options);
    const auto* batch = FindForwardBatch(plan);
    ASSERT_NE(batch, nullptr);
    ASSERT_EQ(batch->request_ids, std::vector<std::string>{"r1"});

    // Shared GPU active blocks are small (<< 80), while L1 mapped host holds 7 prompt + 1 decode reserve = 8/10 (80%).
    EXPECT_LT(scheduler.ActiveLcmBlocks(), 20);
    EXPECT_EQ(scheduler.EffectiveActiveLcmBlocks(), 80);
    EXPECT_EQ(scheduler.TotalLcmBlocks() - scheduler.EffectiveEmptyLcmBlocks(), 80);

    // Finish the request so blocks stay published in prefix cache (0 active, 70% resident).
    scheduler.Advance(ExecutionEvent{}
                          .With(forward::ExtendResult{.request_id = "r1", .tokens = {99}})
                          .With(forward::Finish{.request_id = "r1"}));
    (void)scheduler.NextExecutionPlan(options);
    EXPECT_EQ(scheduler.ActiveLcmBlocks(), 0);
    EXPECT_EQ(scheduler.EffectiveActiveLcmBlocks(), 0);
    EXPECT_EQ(scheduler.TotalLcmBlocks() - scheduler.EffectiveEmptyLcmBlocks(), 70);

    // Clear cache -> both effective gauges return to completely empty.
    ASSERT_TRUE(scheduler.ClearCache());
    EXPECT_EQ(scheduler.EffectiveActiveLcmBlocks(), 0);
    EXPECT_EQ(scheduler.EffectiveEmptyLcmBlocks(), 100);
}

TEST(IndependentPoolTest, RejectsPeerConfigWithL1MappedHostPoolOnDecodeRole) {
    SchedulerConfig config = MixedConfig(/*l1_mapped_host_blocks=*/16);
    config.role = Role::kD;
    config.peer_config = PeerConfig{};
    EXPECT_THROW(config.Validate(), std::invalid_argument);
}

TEST(IndependentPoolTest, CacheStoreRejectsHostTierAndTailCheckpointPolicyWithL1MappedHostGroup) {
    const std::array<CacheGroupSpec, 2> specs = {{
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull,
            .cache_blocks_per_lcm_block = 1,
            .block_granularity = 2,
            .l1_mapped_host_blocks = 8,
        },
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull,
            .cache_blocks_per_lcm_block = 2,
            .block_granularity = 2,
        },
    }};
    BlockPool device_pool{8, std::vector<std::int32_t>{1, 2}};
    BlockPool host_pool{8, std::vector<std::int32_t>{1, 2}};
    EXPECT_THROW(
        (void)MakeCoordinator(specs, /*prefix_granularity=*/2, device_pool, /*enable_l3_storage=*/false, &host_pool,
                              /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                              /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0),
        std::runtime_error);

    BlockPool clean_pool{8, std::vector<std::int32_t>{1, 2}};
    CacheCoordinator coordinator =
        MakeCoordinator(specs, /*prefix_granularity=*/2, clean_pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr,
                        /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    PrefixCacheEvictionConfig tail_first = PrefixCacheEvictionConfig::Lru();
    tail_first.evict_host_tail_checkpoints_first = true;
    EXPECT_THROW(coordinator.Store().ConfigureEviction(tail_first), std::invalid_argument);
}

TEST(IndependentPoolTest, EffectiveAvailableAndAdmissionCurveReflectL1MappedHostBottleneck) {
    // 100 shared GPU LCM parents, 10 L1 mapped host blocks -> L1 Host is the bottleneck.
    SchedulerConfig config = MixedConfig(/*l1_mapped_host_blocks=*/10);
    config.device_allocator.total_pages = 101;
    config.max_scheduled_tokens = 32;
    for (auto& group : config.cache_groups) {
        if (!group.l1_mapped_host_pool) {
            group.total_pages = 1 + 100 * group.cache_blocks_per_lcm_block;
        }
    }
    Scheduler scheduler{config};
    EXPECT_EQ(scheduler.EffectiveAvailableLcmBlocks(), 100);

    const std::vector<std::int64_t> curve = scheduler.AdmissionCapacityCurve(/*token_step=*/2);
    ASSERT_FALSE(curve.empty());
    for (std::size_t i = 0; i < curve.size(); ++i) {
        EXPECT_LE(curve[i], scheduler.TotalLcmBlocks());
        if (i > 0) {
            EXPECT_GE(curve[i], curve[i - 1]);
        }
    }
    // At the max single-request extent, L1 demand saturates the projected curve near TotalLcmBlocks().
    EXPECT_GE(curve.back(), 80);

    // Admit one 14-token prompt (7 prompt + 1 decode reserve = 8/10 pinned L1 blocks -> 20% available).
    const Scheduler::PlanOptions options{.allow_prefill = true, .apply_prefill_watermark = false};
    scheduler.SubmitRequests(
        {RequestSpec{.request_id = "r1", .tokens = MakeAlignedTokens(7, /*granularity=*/2, /*start=*/1)}});
    ASSERT_NE(FindForwardBatch(scheduler.NextExecutionPlan(options)), nullptr);
    EXPECT_GT(scheduler.AvailableLcmBlocks(), 80);
    EXPECT_EQ(scheduler.EffectiveAvailableLcmBlocks(), 20);

    // Finish the request: its 7 published L1 blocks remain resident in prefix cache,
    // but are unpinned and evictable, so EffectiveAvailableLcmBlocks() returns to 100.
    scheduler.Advance(ExecutionEvent{}
                          .With(forward::ExtendResult{.request_id = "r1", .tokens = {99}})
                          .With(forward::Finish{.request_id = "r1"}));
    (void)scheduler.NextExecutionPlan(options);
    EXPECT_EQ(scheduler.TotalLcmBlocks() - scheduler.EffectiveEmptyLcmBlocks(), 70);
    EXPECT_EQ(scheduler.EffectiveAvailableLcmBlocks(), 100);
}

TEST(IndependentPoolTest, LoneRequestRecoverySkipsGpuCompactionOnL1MappedHostOnlyShortfall) {
    SchedulerConfig config = MixedConfig(/*l1_mapped_host_blocks=*/6);
    Scheduler scheduler{config};
    auto pinned = SchedulerTestAccess::Pool(scheduler).AcquireBlocks(kHostGroup, 4);
    ASSERT_EQ(pinned.size(), 4u);
    const Scheduler::PlanOptions options{.allow_prefill = true, .apply_prefill_watermark = false};
    scheduler.SubmitRequests(
        {RequestSpec{.request_id = "blocked", .tokens = MakeAlignedTokens(2, /*granularity=*/2, /*start=*/1)}});
    (void)scheduler.NextExecutionPlan(options);
    EXPECT_EQ(scheduler.GetHostCacheStats().lone_compactions, 0u);
}

TEST(IndependentPoolTest, SegmentedLocationIndexForEachParentSliceHonorsFirstParent) {
    constexpr std::int32_t kFirstParent = 17;
    constexpr std::int32_t kPacking = 64;
    SegmentedLocationIndex<std::int32_t> index{kPacking, /*parents=*/1, /*empty=*/-1, kFirstParent};
    index.Set(CacheBlockLocation{.lcm_block_id = kFirstParent, .slot_index = 3}, 303);
    index.Set(CacheBlockLocation{.lcm_block_id = kFirstParent, .slot_index = 41}, 410);

    std::vector<std::pair<std::int32_t, std::int32_t>> visited;
    const auto collect = [&](std::int32_t base_slot, const std::int32_t* values, std::int32_t count) {
        for (std::int32_t i = 0; i < count; ++i) {
            if (values[i] != -1) {
                visited.emplace_back(base_slot + i, values[i]);
            }
        }
        return true;
    };

    EXPECT_TRUE(index.ForEachParentSlice(1, collect));
    EXPECT_TRUE(visited.empty());
    EXPECT_TRUE(index.ForEachParentSlice(kFirstParent + 1, collect));
    EXPECT_TRUE(visited.empty());

    EXPECT_TRUE(index.ForEachParentSlice(kFirstParent, collect));
    EXPECT_EQ(visited, (std::vector<std::pair<std::int32_t, std::int32_t>>{{3, 303}, {41, 410}}));
}

TEST(IndependentPoolTest, SharedTiersKeepHostBoundaryPinsWithoutMappedHostCounts) {
    BlockPool device(2, {1});
    BlockPool host(2, {1});
    BlockPool disk(2, {1});
    BoundaryTree tree(BoundaryTree::Config{.prefix_granularity = 8,
                                           .closed_blocks_per_page = 1,
                                           .num_state_groups = 0,
                                           .has_prefix_closed_groups = true,
                                           .has_host_tier = true,
                                           .has_disk_tier = true,
                                           .queue_dead_candidates = true},
                      /*checkpoints=*/nullptr);
    PrefixCacheIndex index(0);
    index.TrackBoundaries(tree, device, &host, &disk, /*state=*/false, /*closed=*/true);
    const CacheKey key{.group_id = 0, .content_hash = ContentHash{"page"}, .page_offset = 0};
    for (BlockPool* pool : {&device, &host, &disk}) {
        CacheBlockRef block = pool->AcquireBlock(0);
        index.Register(*pool, block, key, /*access_epoch=*/1, /*logical_block_index=*/0, CacheBoundaryKind::kChunk,
                       /*newly_cached=*/nullptr, /*session=*/nullptr);
        const auto* node = tree.Find(key.content_hash);
        ASSERT_NE(node, nullptr);
        EXPECT_THROW(index.NumTrackedPinnedEntries(*pool), std::runtime_error);
        EXPECT_EQ(index.NumPinnedEntries(*pool), 1);
        EXPECT_EQ(node->PinnedHostEntries(), pool == &host ? 1 : 0);

        CacheBlockRef hit = index.Find(*pool, key);
        ASSERT_TRUE(hit);
        block.reset();
        EXPECT_EQ(node->PinnedHostEntries(), pool == &host ? 1 : 0);
        hit.reset();
        EXPECT_EQ(node->PinnedHostEntries(), 0);
        EXPECT_EQ(index.NumPinnedEntries(*pool), 0);
    }
}

TEST(IndependentPoolTest, PrefixCacheIndexTracksPinnedEntryCountAcrossPinLifecycle) {
    BlockPool pool{/*num_lcm_blocks=*/4, {1}};
    pool.RegisterL1MappedHostGroup(kHostGroup, /*usable_blocks=*/8);
    {
        PrefixCacheIndex index(kHostGroup);
        const auto make_key = [](std::string_view name) {
            return CacheKey{.group_id = kHostGroup, .content_hash = ContentHash{name}, .page_offset = 0};
        };
        // The O(1) tracked count must always equal the exact owner walk.
        const auto pinned = [&] {
            EXPECT_EQ(index.NumTrackedPinnedEntries(pool), index.NumPinnedEntries(pool));
            return index.NumTrackedPinnedEntries(pool);
        };

        EXPECT_EQ(pinned(), 0);

        // Registering keeps the entry pinned until the caller's ref drops.
        CacheBlockRef a = pool.AcquireBlock(kHostGroup);
        ASSERT_TRUE(a);
        index.Register(pool, a, make_key("a"), /*access_epoch=*/1, /*logical_block_index=*/0, CacheBoundaryKind::kChunk,
                       /*newly_cached=*/nullptr, /*session=*/nullptr);
        EXPECT_EQ(pinned(), 1);

        // Deduplicating an already-pinned entry does not double count.
        CacheBlockRef a_dup = pool.AcquireBlock(kHostGroup);
        ASSERT_TRUE(a_dup);
        index.Register(pool, a_dup, make_key("a"), /*access_epoch=*/2, /*logical_block_index=*/0,
                       CacheBoundaryKind::kChunk,
                       /*newly_cached=*/nullptr, /*session=*/nullptr);
        EXPECT_EQ(pinned(), 1);

        a.reset();
        EXPECT_EQ(pinned(), 1);
        a_dup.reset();
        EXPECT_EQ(pinned(), 0);

        // Find() pins an unpinned entry and decrements once released.
        {
            CacheBlockRef found = index.Find(pool, make_key("a"));
            ASSERT_TRUE(found);
            EXPECT_EQ(pinned(), 1);
            CacheBlockRef found2 = index.Find(pool, make_key("a"));
            ASSERT_TRUE(found2);
            EXPECT_EQ(pinned(), 1);
        }
        EXPECT_EQ(pinned(), 0);

        // Relocate preserves pinned accounting across the block swap.
        CacheBlockRef b = pool.AcquireBlock(kHostGroup);
        ASSERT_TRUE(b);
        const CacheBlockLocation old_loc = b->Location();
        index.Register(pool, b, make_key("b"), /*access_epoch=*/3, /*logical_block_index=*/1, CacheBoundaryKind::kChunk,
                       /*newly_cached=*/nullptr, /*session=*/nullptr);
        EXPECT_EQ(pinned(), 1);
        {
            CacheBlockRef moved = pool.AcquireBlock(kHostGroup);
            ASSERT_TRUE(moved);
            index.Relocate(pool, old_loc, moved);
            EXPECT_EQ(pinned(), 1);
            b.reset();
            EXPECT_EQ(pinned(), 1);
        }
        EXPECT_EQ(pinned(), 0);

        // Invalidate while pinned cleanly decrements the counter without underflow on later release.
        CacheBlockRef held = index.Find(pool, make_key("b"));
        ASSERT_TRUE(held);
        EXPECT_EQ(pinned(), 1);
        EXPECT_TRUE(index.Invalidate(pool, make_key("b")));
        EXPECT_EQ(index.NumTrackedPinnedEntries(pool), 0);
        held.reset();
        EXPECT_EQ(pinned(), 0);
        index.Invalidate(pool);
    }
}

TEST(IndependentPoolTest, RejectsNonZeroSnapshotHostPackingForL1MappedHostGroup) {
    SchedulerConfig config = MixedConfig(/*l1_mapped_host_blocks=*/12);
    SetTestSnapshotPool(config);
    config = WithHostPackingFromDevice(config);
    EXPECT_EQ(config.host_group_packing[kHostGroup], 0);
    EXPECT_NO_THROW(config.Validate());

    config.host_group_packing[kHostGroup] = 1;
    EXPECT_THROW(config.Validate(), std::invalid_argument);
}

TEST(IndependentPoolTest, GpuOnlySnapshotCopiesPublishedWritableTailAndKeepsFullPagesInPlace) {
    for (const bool disable_prefix_cache : {false, true}) {
        SchedulerConfig config = MixedConfig(/*l1_mapped_host_blocks=*/16);
        config.disable_prefix_cache = disable_prefix_cache;
        config.debug_force_retraction_interval = 1;
        config.debug_force_retraction_max_per_request = 1;
        SetTestSnapshotPool(config);
        config = WithHostPackingFromDevice(config);
        Scheduler scheduler{config};
        const Scheduler::PlanOptions options{.allow_prefill = true, .apply_prefill_watermark = false};

        // 4 prompt tokens + 1 decode step => retracted in Decoding at 5 computed tokens:
        // with prefix_granularity=2, slots 0 and 1 are full pages and slot 2 is a partial writable tail.
        scheduler.SubmitRequests({RequestSpec{
            .request_id = "tail_req",
            .tokens = {1, 2, 3, 4},
            .max_new_tokens = 4,
        }});

        std::vector<std::int32_t> pages_before_retract;
        bool stored = false;
        bool restored = false;
        bool decoded_after_restore = false;
        std::vector<std::pair<std::int32_t, std::int32_t>> restore_host_copies;

        for (int step = 0; step < 12 && !decoded_after_restore; ++step) {
            const auto plan = scheduler.NextExecutionPlan(options);
            ASSERT_TRUE(plan.aborts.empty());
            if (const auto* store = FindSnapshotStore(plan)) {
                ASSERT_FALSE(store->group_ids.empty());
                EXPECT_TRUE(std::ranges::find(store->group_ids.front(), kHostGroup) == store->group_ids.front().end());
                EXPECT_EQ(scheduler.ActiveLcmBlocks(), 0);
                stored = true;
            }
            if (const auto* restore = FindRestore(plan)) {
                ASSERT_TRUE(stored);
                EXPECT_TRUE(std::ranges::find(restore->group_ids.front(), kHostGroup) ==
                            restore->group_ids.front().end());
                if (const auto it = plan.pages_to_copy.find("full_attention"); it != plan.pages_to_copy.end()) {
                    restore_host_copies = it->second;
                }
                restored = true;
            }
            for (const auto& op : plan.Operations()) {
                if (const auto* cache_op = std::get_if<CacheOperation>(&op)) {
                    if (const auto* batch = std::get_if<SnapshotStoreBatch>(cache_op)) {
                        for (std::uint32_t id : batch->op_ids) {
                            scheduler.Advance(ExecutionEvent{}.With(cache::SnapshotDone{.op_id = id}));
                        }
                    } else if (const auto* batch = std::get_if<SnapshotRestoreBatch>(cache_op)) {
                        for (std::uint32_t id : batch->op_ids) {
                            scheduler.Advance(ExecutionEvent{}.With(cache::RestoreDone{.op_id = id}));
                        }
                    }
                }
            }
            if (const auto* batch = FindForwardBatch(plan); batch != nullptr && !batch->request_ids.empty()) {
                const auto host_pages = batch->BlockTables().at("full_attention").front();
                if (!stored) {
                    pages_before_retract = host_pages;
                } else if (restored) {
                    ASSERT_GE(pages_before_retract.size(), 3u);
                    ASSERT_GE(host_pages.size(), 3u);
                    // Full pages (slots 0 and 1) stay in place without copy.
                    EXPECT_EQ(host_pages[0], pages_before_retract[0]);
                    EXPECT_EQ(host_pages[1], pages_before_retract[1]);
                    // Retraction publishes the completed prefix (including the partial tail at slot 2)
                    // regardless of disable_prefix_cache, so restore must CoW slot 2 to a fresh Host page
                    // so the indexed tail stays immutable.
                    ASSERT_EQ(restore_host_copies.size(), 1u);
                    EXPECT_EQ(restore_host_copies.front().first, pages_before_retract[2]);
                    EXPECT_EQ(restore_host_copies.front().second, host_pages[2]);
                    EXPECT_NE(host_pages[2], pages_before_retract[2]);
                    decoded_after_restore = true;
                }
                scheduler.Advance(
                    ExecutionEvent{}.With(forward::ExtendResult{.request_id = "tail_req", .tokens = {100 + step}}));
            }
        }
        ASSERT_TRUE(decoded_after_restore);

        // When prefix caching is enabled, verify the published tail page stayed immutable and hittable.
        if (!disable_prefix_cache) {
            scheduler.SubmitRequests({RequestSpec{
                .request_id = "tail_hitter",
                .tokens = {1, 2, 3, 4, 100, 999},
                .max_new_tokens = 2,
            }});
            const auto hit_plan = scheduler.NextExecutionPlan(options);
            const auto* hit_batch = FindForwardBatch(hit_plan);
            ASSERT_NE(hit_batch, nullptr);
            ASSERT_EQ(hit_batch->request_ids, std::vector<std::string>{"tail_hitter"});
            EXPECT_EQ(hit_batch->extend_prefix_lens, std::vector<std::int32_t>{5});
            const auto hitter_pages = hit_batch->BlockTables().at("full_attention").front();
            EXPECT_EQ(hitter_pages[0], pages_before_retract[0]);
            EXPECT_EQ(hitter_pages[1], pages_before_retract[1]);
            const auto copies_it = hit_plan.pages_to_copy.find("full_attention");
            ASSERT_NE(copies_it, hit_plan.pages_to_copy.end());
            ASSERT_EQ(copies_it->second.size(), 1u);
            EXPECT_EQ(copies_it->second.front().first, pages_before_retract[2]);
            EXPECT_EQ(copies_it->second.front().second, hitter_pages[2]);
            scheduler.Advance(
                ExecutionEvent{}.With(forward::ExtendResult{.request_id = "tail_hitter", .tokens = {200}}));
            scheduler.Advance(ExecutionEvent{}.With(forward::Finish{.request_id = "tail_hitter"}));
        }

        scheduler.Advance(ExecutionEvent{}.With(forward::Finish{.request_id = "tail_req"}));
        (void)scheduler.NextExecutionPlan(options);
        EXPECT_TRUE(scheduler.ClearCache());
        EXPECT_EQ(scheduler.CacheGroupAvailablePages("full_attention"), 16);
    }
}

TEST(IndependentPoolTest, LoneRequestRestorePreservesRetainedInPlaceHostBlocks) {
    SchedulerConfig config = MixedConfig(/*l1_mapped_host_blocks=*/6);
    config.disable_prefix_cache = false;
    SetTestSnapshotPool(config);
    config = WithHostPackingFromDevice(config);
    Scheduler scheduler{config};
    CacheCoordinator& coordinator = SchedulerTestAccess::Coordinator(scheduler);
    BlockPool& pool = SchedulerTestAccess::Pool(scheduler);
    LoneRequestAdmission lone{coordinator};

    const auto make_tables = [&]() {
        std::vector<BlockTable> tables(config.cache_groups.size());
        std::vector<GroupDemand> demands =
            MakeGroupDemands(tables, config.cache_groups, GroupDemand{.extent = DenseGrowth{5}},
                             StateStep{.kind = StateStep::Kind::kRotate});
        auto admitted =
            coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, RequestProgress{}, /*copy_in_blocks=*/{},
                              /*copy_in_point=*/std::nullopt, /*request_access_epoch=*/std::nullopt,
                              /*session_id=*/{}, /*cache_group_id=*/{});
        EXPECT_TRUE(admitted.has_value());
        return std::pair{std::move(tables), admitted->access_epoch};
    };

    // Case 1: Unpublished unique writable tail (5 tokens => slots 0, 1 full, slot 2 partial) stays in place
    // with zero pages_to_copy and zero new Host allocations, even when the Host pool has 0 free blocks.
    {
        auto [tables, access_epoch] = make_tables();
        const std::vector<std::int32_t> original_host_pages(tables[kHostGroup].PageIds().begin(),
                                                            tables[kHostGroup].PageIds().end());
        ASSERT_EQ(original_host_pages.size(), 3u);

        std::vector<std::vector<ImageSlot>> no_host_l2(config.cache_groups.size());
        auto taken = coordinator.TakeImage(tables, /*num_tokens=*/5, no_host_l2);
        ASSERT_TRUE(taken.has_value());
        for (const BlockTransfer& transfer : taken->store_pairs) {
            EXPECT_NE(transfer.group_id, kHostGroup);
        }
        // Release the request's live tables and pin every remaining Host page so 0 Host pages are free.
        tables.clear();
        auto host_pin = pool.AcquireBlocks(kHostGroup, pool.NumAvailableSlots(kHostGroup));
        ASSERT_EQ(pool.NumAvailableSlots(kHostGroup), 0);

        std::vector<BlockTable> restored_tables(config.cache_groups.size());
        std::vector<GroupDemand> restore_demands = MakeGroupDemands(
            restored_tables, config.cache_groups, GroupDemand{.extent = DenseGrowth{0}, .reserve_tokens = 1},
            StateStep{.kind = StateStep::Kind::kKeep});
        auto restored = lone.Restore(taken->image, restore_demands, /*copy_in_point=*/std::nullopt, access_epoch);
        ASSERT_TRUE(restored.has_value());
        EXPECT_TRUE(restored->pages_to_copy[kHostGroup].empty());
        EXPECT_TRUE(restored->new_page_ids[kHostGroup].empty());
        EXPECT_EQ(std::vector<std::int32_t>(restored_tables[kHostGroup].PageIds().begin(),
                                            restored_tables[kHostGroup].PageIds().end()),
                  original_host_pages);
        for (const BlockTransfer& transfer : restored->snapshot_pairs) {
            EXPECT_NE(transfer.group_id, kHostGroup);
        }
    }

    // Case 2: Published partial tail CoWs via pages_to_copy while full pages stay in place under lone restore.
    {
        auto [tables, access_epoch] = make_tables();
        const std::vector<std::int32_t> original_host_pages(tables[kHostGroup].PageIds().begin(),
                                                            tables[kHostGroup].PageIds().end());
        ASSERT_EQ(original_host_pages.size(), 3u);

        const std::vector<std::int32_t> tokens = {11, 12, 13, 14, 15};
        const std::array<std::span<const std::int32_t>, 2> full_pages{
            std::span<const std::int32_t>(tokens).subspan(0, 2),
            std::span<const std::int32_t>(tokens).subspan(2, 2),
        };
        const std::vector<std::string> hashes = ComputePrefixHashes(full_pages, "");
        ASSERT_EQ(hashes.size(), 2u);
        const ContentHash tail_hash =
            HashPrefixPage(std::span<const std::int32_t>(tokens).subspan(4, 1), ContentHash{hashes.back()});
        const CompletedPages completed{
            .tokens = tokens,
            .prefix_hashes = hashes,
            .first_new_prefix_page = 0,
            .tail = TailPublication{.tail_tokens = 1, .hash = tail_hash},
            .publish_state = true,
            .stream_completed_to_host = false,
        };
        coordinator.CacheCompletedBlocks(
            tables, RequestProgress{.completed_pages = completed, .num_computed_tokens = 5}, access_epoch);

        std::vector<std::vector<ImageSlot>> no_host_l2(config.cache_groups.size());
        auto taken = coordinator.TakeImage(tables, /*num_tokens=*/5, no_host_l2);
        ASSERT_TRUE(taken.has_value());
        tables.clear();
        EXPECT_EQ(coordinator.ActiveL1MappedHostBlocks(kHostGroup), 3);

        // Leave exactly 1 free Host block for the published tail's CoW copy.
        auto host_pin = pool.AcquireBlocks(kHostGroup, pool.NumAvailableSlots(kHostGroup) - 1);
        ASSERT_EQ(pool.NumAvailableSlots(kHostGroup), 1);

        std::vector<BlockTable> restored_tables(config.cache_groups.size());
        std::vector<GroupDemand> restore_demands = MakeGroupDemands(
            restored_tables, config.cache_groups, GroupDemand{.extent = DenseGrowth{0}, .reserve_tokens = 1},
            StateStep{.kind = StateStep::Kind::kKeep});
        auto restored = lone.Restore(taken->image, restore_demands, /*copy_in_point=*/std::nullopt, access_epoch);
        ASSERT_TRUE(restored.has_value());
        EXPECT_EQ(restored_tables[kHostGroup].PageIds()[0], original_host_pages[0]);
        EXPECT_EQ(restored_tables[kHostGroup].PageIds()[1], original_host_pages[1]);
        EXPECT_NE(restored_tables[kHostGroup].PageIds()[2], original_host_pages[2]);
        ASSERT_EQ(restored->pages_to_copy[kHostGroup].size(), 1u);
        EXPECT_EQ(restored->pages_to_copy[kHostGroup].front().first, original_host_pages[2]);
        EXPECT_EQ(restored->pages_to_copy[kHostGroup].front().second, restored_tables[kHostGroup].PageIds()[2]);
        // The image and live table share two full pages and hold different tails.
        EXPECT_EQ(coordinator.ActiveL1MappedHostBlocks(kHostGroup), 4);
        taken.reset();
        EXPECT_EQ(coordinator.ActiveL1MappedHostBlocks(kHostGroup), 3);
    }
    EXPECT_TRUE(scheduler.ClearCache());
    EXPECT_EQ(scheduler.CacheGroupAvailablePages("full_attention"), 6);
}

TEST(IndependentPoolTest, AbortingRetractedRequestFreesPinnedInPlaceHostPages) {
    SchedulerConfig config = MixedConfig(/*l1_mapped_host_blocks=*/10);
    config.debug_force_retraction_interval = 1;
    config.debug_force_retraction_max_per_request = 1;
    SetTestSnapshotPool(config);
    config = WithHostPackingFromDevice(config);
    Scheduler scheduler{config};
    const Scheduler::PlanOptions options{.allow_prefill = true, .apply_prefill_watermark = false};

    scheduler.SubmitRequests({RequestSpec{
        .request_id = "victim",
        .tokens = MakeAlignedTokens(3, /*granularity=*/2, /*start=*/1),
        .max_new_tokens = 4,
    }});

    bool retracted = false;
    for (int step = 0; step < 6 && !retracted; ++step) {
        const auto plan = scheduler.NextExecutionPlan(options);
        for (const auto& op : plan.Operations()) {
            if (const auto* cache_op = std::get_if<CacheOperation>(&op)) {
                if (const auto* store = std::get_if<SnapshotStoreBatch>(cache_op)) {
                    for (std::uint32_t id : store->op_ids) {
                        scheduler.Advance(ExecutionEvent{}.With(cache::SnapshotDone{.op_id = id}));
                    }
                    retracted = true;
                    break;
                }
            }
        }
        if (retracted) {
            break;
        }
        if (const auto* batch = FindForwardBatch(plan); batch != nullptr && !batch->request_ids.empty()) {
            scheduler.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "victim", .tokens = {50}}));
        }
    }
    ASSERT_TRUE(retracted);
    EXPECT_EQ(scheduler.ActiveLcmBlocks(), 0);
    EXPECT_LT(scheduler.CacheGroupAvailablePages("full_attention"), 10);

    // Abort while Retracted: in-place Host pins must release immediately and ClearCache must succeed.
    scheduler.Advance(ExecutionEvent{}.With(forward::Abort{.request_id = "victim"}));
    (void)scheduler.NextExecutionPlan(options);
    EXPECT_TRUE(scheduler.ClearCache());
    EXPECT_EQ(scheduler.CacheGroupAvailablePages("full_attention"), 10);
    EXPECT_EQ(scheduler.EmptyLcmBlocks(), 32);
}

TEST(IndependentPoolTest, HostShortfallAbortsRetractedInPlaceRequestBeforeLiveDecode) {
    SchedulerConfig config;
    config.role = Role::kFused;
    config.prefix_granularity = 2;
    config.max_scheduled_tokens = 32;
    config.max_batch_size = 4;
    config.max_resident_requests = 4;
    config.device_allocator.total_pages = 33;
    config.disable_l2_cache = true;
    config.disable_prefix_cache = true;
    config.debug_force_retraction_interval = 3;
    config.debug_force_retraction_max_per_request = 1;
    config.cache_groups.push_back(CacheGroupConfig{
        .group_id = "full_attention",
        .block_granularity = 2,
        .total_pages = 13,  // 12 usable L1 mapped host blocks
        .attn_kind = AttnKind::kFull,
        .l1_mapped_host_pool = true,
    });
    config.cache_groups.push_back(CacheGroupConfig{
        .group_id = "gpu_kv",
        .block_granularity = 2,
        .total_pages = 33,
        .cache_blocks_per_lcm_block = 1,
        .attn_kind = AttnKind::kFull,
    });
    SetTestSnapshotPool(config);
    config = WithHostPackingFromDevice(config);
    Scheduler scheduler{config};
    const Scheduler::PlanOptions prefill_options{.allow_prefill = true, .apply_prefill_watermark = false};
    const Scheduler::PlanOptions decode_options{.allow_prefill = false, .apply_prefill_watermark = false};

    // Plan 1: admit r1 (4 tokens -> 3 blocks), r2 (6 tokens -> 4 blocks), and r3 (8 tokens -> 5 blocks) together so
    // they consume all 12 Host blocks (no declared max_new_tokens headroom).
    scheduler.SubmitRequests({
        RequestSpec{
            .request_id = "r1",
            .tokens = MakeAlignedTokens(2, /*granularity=*/2, /*start=*/1),
            .max_new_tokens = 0,
        },
        RequestSpec{
            .request_id = "r2",
            .tokens = MakeAlignedTokens(3, /*granularity=*/2, /*start=*/101),
            .max_new_tokens = 0,
        },
        RequestSpec{
            .request_id = "r3",
            .tokens = MakeAlignedTokens(4, /*granularity=*/2, /*start=*/201),
            .max_new_tokens = 0,
        },
    });
    {
        const auto plan = scheduler.NextExecutionPlan(prefill_options);
        const auto* batch = FindForwardBatch(plan);
        ASSERT_NE(batch, nullptr);
        ASSERT_EQ(batch->request_ids.size(), 3u);
        scheduler.Advance(ExecutionEvent{}
                              .With(forward::ExtendResult{.request_id = "r1", .tokens = {300}})
                              .With(forward::ExtendResult{.request_id = "r2", .tokens = {301}})
                              .With(forward::ExtendResult{.request_id = "r3", .tokens = {302}}));
    }
    EXPECT_EQ(scheduler.CacheGroupAvailablePages("full_attention"), 0);

    // Plan 2: decode #1 moves r1, r2, r3 into Decoding (5, 7, 9 computed tokens in 3, 4, 5 Host blocks).
    {
        const auto plan = scheduler.NextExecutionPlan(decode_options);
        const auto* batch = FindForwardBatch(plan);
        ASSERT_NE(batch, nullptr);
        ASSERT_EQ(batch->request_ids.size(), 3u);
        scheduler.Advance(ExecutionEvent{}
                              .With(forward::ExtendResult{.request_id = "r1", .tokens = {310}})
                              .With(forward::ExtendResult{.request_id = "r2", .tokens = {311}})
                              .With(forward::ExtendResult{.request_id = "r3", .tokens = {312}}));
    }
    EXPECT_EQ(scheduler.CacheGroupAvailablePages("full_attention"), 0);

    // Plan 3: forced retraction suspends oldest Decoding request r1 (5 computed tokens -> 3 in-place Host blocks
    // pinned, including its published partial tail), while live r2 and r3 run decode #2 to fill their 4 and 5 blocks
    // completely (8 and 10 computed tokens).
    {
        const auto plan = scheduler.NextExecutionPlan(decode_options);
        ASSERT_TRUE(plan.aborts.empty());
        bool retracted_r1 = false;
        for (const auto& op : plan.Operations()) {
            if (const auto* cache_op = std::get_if<CacheOperation>(&op)) {
                if (const auto* store = std::get_if<SnapshotStoreBatch>(cache_op)) {
                    ASSERT_EQ(store->request_ids, std::vector<std::string>{"r1"});
                    for (std::uint32_t id : store->op_ids) {
                        scheduler.Advance(ExecutionEvent{}.With(cache::SnapshotDone{.op_id = id}));
                    }
                    retracted_r1 = true;
                }
            }
        }
        ASSERT_TRUE(retracted_r1);
        const auto* batch = FindForwardBatch(plan);
        ASSERT_NE(batch, nullptr);
        EXPECT_EQ(batch->request_ids, (std::vector<std::string>{"r2", "r3"}));
        scheduler.Advance(ExecutionEvent{}
                              .With(forward::ExtendResult{.request_id = "r2", .tokens = {321}})
                              .With(forward::ExtendResult{.request_id = "r3", .tokens = {322}}));
    }
    EXPECT_EQ(scheduler.CacheGroupAvailablePages("full_attention"), 0);

    // Plan 4: r1's restore cannot allocate a CoW Host page with 0 free Host blocks so r1 stays Retracted; both r2 and
    // r3 need +1 Host block for their next decode step, so both are offered alongside retracted r1. Even though live
    // decode r3 holds more Host blocks (5 vs 3), Host shortfall must abort retracted r1 first.
    {
        const auto plan = scheduler.NextExecutionPlan(decode_options);
        ASSERT_EQ(plan.aborts.size(), 1u);
        EXPECT_EQ(plan.aborts.front().request_id, "r1");
        EXPECT_EQ(plan.aborts.front().reason, AbortReason::kImageDoesNotFit);
        const auto* batch = FindForwardBatch(plan);
        ASSERT_NE(batch, nullptr);
        EXPECT_EQ(batch->request_ids, std::vector<std::string>{"r2"});
        scheduler.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "r2", .tokens = {331}}));
    }
    // Plan 5: both live decodes r2 and r3 survive and decode together on the freed Host pages.
    {
        const auto plan = scheduler.NextExecutionPlan(decode_options);
        EXPECT_TRUE(plan.aborts.empty());
        const auto* batch = FindForwardBatch(plan);
        ASSERT_NE(batch, nullptr);
        EXPECT_EQ(batch->request_ids, (std::vector<std::string>{"r2", "r3"}));
        scheduler.Advance(ExecutionEvent{}
                              .With(forward::ExtendResult{.request_id = "r2", .tokens = {341}})
                              .With(forward::ExtendResult{.request_id = "r3", .tokens = {342}}));
    }
    scheduler.Advance(
        ExecutionEvent{}.With(forward::Finish{.request_id = "r2"}).With(forward::Finish{.request_id = "r3"}));
    (void)scheduler.NextExecutionPlan(decode_options);
    EXPECT_TRUE(scheduler.ClearCache());
    EXPECT_EQ(scheduler.CacheGroupAvailablePages("full_attention"), 12);
}

// One Host history group and one GPU group isolate W8 growth at page boundaries.
class MappedHostW8Test : public SchedulerTestSuite {
protected:
    static SchedulerConfig W8Config(Role role, std::int32_t host_pages, std::int32_t gpu_pages) {
        SchedulerConfig config;
        config.role = role;
        config.prefix_granularity = 128;
        config.decode_input_tokens = 8;
        config.max_scheduled_tokens = 2048;
        config.max_batch_size = 8;
        config.max_resident_requests = 8;
        if (role == Role::kD) {
            config.max_remote_admissions_per_round = 8;
        }
        config.disable_l2_cache = true;
        config.disable_prefix_cache = true;
        config.device_allocator.total_pages = gpu_pages + 1;
        config.cache_groups.push_back(CacheGroupConfig{
            .group_id = "full_attention",
            .block_granularity = 128,
            .total_pages = host_pages + 1,
            .attn_kind = AttnKind::kFull,
            .transfer_policy = CacheTransferPolicy::FullSuffix,
            .l1_mapped_host_pool = true,
        });
        config.cache_groups.push_back(CacheGroupConfig{
            .group_id = "gpu_kv",
            .block_granularity = 128,
            .total_pages = gpu_pages + 1,
            .cache_blocks_per_lcm_block = 1,
            .attn_kind = AttnKind::kFull,
            .transfer_policy = CacheTransferPolicy::FullSuffix,
        });
        SetTestSnapshotPool(config);
        return config;
    }

    void StartDecode(const std::vector<std::int32_t>& prompt_lengths) {
        std::vector<std::string> ids;
        for (const auto length : prompt_lengths) {
            const auto& id = ids.emplace_back("r" + std::to_string(ids.size()));
            Submit(RequestSpec{.request_id = id, .tokens = std::vector<std::int32_t>(length, 42), .max_new_tokens = 0});
            if (Config().role == Role::kD) {
                scheduler_->Advance(ExecutionEvent{}.With(pd::BootstrappedEvent{id}));
            }
        }
        const auto prefill = PlanOnce();
        const auto* prompts = Config().role == Role::kD ? FindRemoteAdmission(prefill) : FindForwardBatch(prefill);
        ASSERT_NE(prompts, nullptr);
        ASSERT_EQ(prompts->request_ids, ids);
        for (const auto& id : ids) {
            if (Config().role == Role::kD) {
                scheduler_->Advance(ExecutionEvent{}.With(pd::RemotePrefillDoneEvent{id, 300}));
            } else {
                SendForwardDone(id, {300});
            }
        }
        const auto decode = PlanOnce();
        ASSERT_NE(FindForwardBatch(decode), nullptr);
        ASSERT_EQ(FindForwardBatch(decode)->request_ids, ids);
        for (const auto& id : ids) {
            SendForwardDone(id, {301});
        }
    }
};

class MappedHostIdleRestoreTest : public MappedHostW8Test, public ::testing::WithParamInterface<Role> {
    SchedulerConfig MakeConfig() override {
        auto config = W8Config(GetParam(), /*host_pages=*/6, /*gpu_pages=*/32);
        config.debug_force_retraction_interval = 1;
        config.debug_force_retraction_max_per_request = 1;
        return config;
    }
};

TEST_P(MappedHostIdleRestoreTest, RestoresFeasibleImageBeyondNormalScanBeforeAborting) {
    // Each step accepts one token. The first four images end at 121 tokens:
    // CoW plus the next W8 window needs two pages. The fifth ends at 115
    // and can resume with just the one free page for its private tail.
    ASSERT_NO_FATAL_FAILURE(StartDecode({120, 119, 118, 117, 110}));
    for (int i = 0; i < 5; ++i) {
        const auto plan = PlanOnce();
        ASSERT_TRUE(plan.aborts.empty());
        ASSERT_EQ(FindRestore(plan), nullptr);
        ASSERT_NE(FindSnapshotStore(plan), nullptr);
        AckImageStores(plan);
        if (const auto* batch = FindForwardBatch(plan)) {
            for (const auto& id : batch->request_ids) {
                SendForwardDone(id, {302 + i});
            }
        }
    }
    ASSERT_EQ(scheduler_->RetractedSize(), 5u);
    ASSERT_EQ(scheduler_->CacheGroupAvailablePages("full_attention"), 1);
    const auto plan = PlanOnce();
    EXPECT_TRUE(plan.aborts.empty());
    ASSERT_NE(FindRestore(plan), nullptr);
    EXPECT_EQ(FindRestore(plan)->request_ids, std::vector<std::string>{"r4"});
    AckRestores(plan);
    const auto resumed = PlanOnce();
    ASSERT_NE(FindForwardBatch(resumed), nullptr);
    EXPECT_EQ(FindForwardBatch(resumed)->request_ids, std::vector<std::string>{"r4"});
    EXPECT_TRUE(resumed.aborts.empty());
    EXPECT_EQ(scheduler_->RetractedSize(), 4u);

    // Finishing the fifth request frees the two pages needed by the oldest
    // waiter. The next plan must start at the head again.
    SendForwardDone("r4", {308});
    SendFinish("r4");
    const auto next = PlanOnce();
    EXPECT_TRUE(next.aborts.empty());
    ASSERT_NE(FindRestore(next), nullptr);
    EXPECT_EQ(FindRestore(next)->request_ids, std::vector<std::string>{"r0"});
    AckRestores(next);
    EXPECT_EQ(scheduler_->RetractedSize(), 3u);
}

INSTANTIATE_TEST_SUITE_P(Roles, MappedHostIdleRestoreTest, ::testing::Values(Role::kD, Role::kFused));

class MappedHostSnapshotLimitTest : public MappedHostW8Test {
    SchedulerConfig MakeConfig() override {
        auto config = W8Config(Role::kD, /*host_pages=*/12, /*gpu_pages=*/6);
        config.snapshot_allocator.total_pages = 3;  // Two usable snapshot blocks plus the null block.
        return config;
    }
};

TEST_F(MappedHostSnapshotLimitTest, SpareHistoryPagesCannotBackAnOversizedSnapshot) {
    // Each resident needs three GPU blocks to suspend. Both need a fourth
    // block to run the next W8 step, exhausting GPU capacity alone.
    ASSERT_NO_FATAL_FAILURE(StartDecode({376, 376}));
    ASSERT_EQ(scheduler_->SnapshotPoolFreeBlocks(), 2);
    ASSERT_GE(scheduler_->CacheGroupAvailablePages("full_attention"), 3);
    const auto pressure = PlanOnce();
    EXPECT_EQ(FindSnapshotStore(pressure), nullptr);
    ASSERT_EQ(pressure.aborts.size(), 1u);
    EXPECT_EQ(pressure.aborts.front().reason, AbortReason::kImageDoesNotFit);
    EXPECT_EQ(scheduler_->SnapshotPoolFreeBlocks(), 2);
    const auto* batch = FindForwardBatch(pressure);
    ASSERT_NE(batch, nullptr);
    ASSERT_EQ(batch->request_ids.size(), 1u);
    const auto& survivor = batch->request_ids.front();
    EXPECT_NE(survivor, pressure.aborts.front().request_id);
    SendForwardDone(survivor, {302});
    SendFinish(survivor);
    EXPECT_TRUE(scheduler_->ClearCache());
    EXPECT_EQ(scheduler_->CacheGroupAvailablePages("full_attention"), 12);
}

class MappedHostStoreAckTest : public MappedHostW8Test, public ::testing::WithParamInterface<bool> {
    SchedulerConfig MakeConfig() override {
        auto config = W8Config(Role::kD, /*host_pages=*/7, /*gpu_pages=*/6);
        config.overlap_schedule_depth = 1;
        return config;
    }
};

TEST_P(MappedHostStoreAckTest, NewPromptWaitsForHostCapacityOnEitherSideOfStoreAck) {
    // The next W8 window crosses the third page for both requests. GPU
    // pressure retracts r0 while r1 takes the last Host page.
    ASSERT_NO_FATAL_FAILURE(StartDecode({376, 376}));
    const auto pressure = PlanOnce();
    ASSERT_TRUE(pressure.aborts.empty());
    ASSERT_NE(FindSnapshotStore(pressure), nullptr);
    ASSERT_EQ(FindSnapshotStore(pressure)->request_ids, std::vector<std::string>{"r0"});
    ASSERT_NE(FindForwardBatch(pressure), nullptr);
    ASSERT_EQ(FindForwardBatch(pressure)->request_ids, std::vector<std::string>{"r1"});
    const bool store_landed = GetParam();
    if (store_landed) {
        AckImageStores(pressure);
    }
    Submit(RequestSpec{.request_id = "new", .tokens = std::vector<std::int32_t>(160, 99), .max_new_tokens = 0});
    scheduler_->Advance(ExecutionEvent{}.With(pd::BootstrappedEvent{"new"}));
    const auto next = PlanOnce();
    EXPECT_TRUE(next.aborts.empty());
    EXPECT_FALSE(next.remote_prefill.has_value());
    ASSERT_NE(FindForwardBatch(next), nullptr);
    EXPECT_EQ(FindForwardBatch(next)->request_ids, std::vector<std::string>{"r1"});
    if (!store_landed) {
        AckImageStores(pressure);
    }
    SendForwardDone("r1", {302});
    SendForwardDone("r1", {303});
    SendFinish("r1");
    const auto restore = PlanOnce();
    ASSERT_TRUE(restore.aborts.empty());
    ASSERT_NE(FindRestore(restore), nullptr);
    EXPECT_EQ(FindRestore(restore)->request_ids, std::vector<std::string>{"r0"});
    AckRestores(restore);
}

INSTANTIATE_TEST_SUITE_P(AckTiming, MappedHostStoreAckTest, ::testing::Bool());

class IndependentPoolReadmissionHostShortfallTest : public ::testing::TestWithParam<Role> {};

TEST_P(IndependentPoolReadmissionHostShortfallTest, AbortsNewestHolderAndRestoresOldestWithoutDeadlock) {
    const Role role = GetParam();
    SchedulerConfig config;
    config.role = role;
    config.prefix_granularity = 2;
    config.max_scheduled_tokens = 32;
    config.max_batch_size = 4;
    config.max_resident_requests = 4;
    if (role == Role::kD) {
        config.max_remote_admissions_per_round = 4;
    }
    config.device_allocator.total_pages = 33;
    config.disable_l2_cache = true;
    config.disable_prefix_cache = true;
    config.debug_force_retraction_interval = 1;
    config.debug_force_retraction_max_per_request = 1;
    config.cache_groups.push_back(CacheGroupConfig{
        .group_id = "full_attention",
        .block_granularity = 2,
        .total_pages = 7,  // 6 usable L1 mapped host blocks
        .attn_kind = AttnKind::kFull,
        .transfer_policy = CacheTransferPolicy::FullSuffix,
        .l1_mapped_host_pool = true,
    });
    config.cache_groups.push_back(CacheGroupConfig{
        .group_id = "gpu_kv",
        .block_granularity = 2,
        .total_pages = 33,
        .cache_blocks_per_lcm_block = 1,
        .attn_kind = AttnKind::kFull,
        .transfer_policy = CacheTransferPolicy::FullSuffix,
    });
    SetTestSnapshotPool(config);
    config = WithHostPackingFromDevice(config);
    Scheduler scheduler{config};
    const Scheduler::PlanOptions prefill_options{.allow_prefill = true, .apply_prefill_watermark = false};
    const Scheduler::PlanOptions decode_options{.allow_prefill = false, .apply_prefill_watermark = false};

    // Admit r1 and r2 (4 prompt tokens each -> 3 Host blocks each, filling all 6 Host blocks).
    scheduler.SubmitRequests({
        RequestSpec{.request_id = "r1", .tokens = {1, 2, 3, 4}, .max_new_tokens = 0},
        RequestSpec{.request_id = "r2", .tokens = {101, 102, 103, 104}, .max_new_tokens = 0},
    });
    if (role == Role::kD) {
        scheduler.Advance(ExecutionEvent{}.With(pd::BootstrappedEvent{"r1"}).With(pd::BootstrappedEvent{"r2"}));
        const auto plan = scheduler.NextExecutionPlan(prefill_options);
        ASSERT_TRUE(plan.remote_prefill.has_value());
        ASSERT_EQ(plan.remote_prefill->request_ids, (std::vector<std::string>{"r1", "r2"}));
        scheduler.Advance(
            ExecutionEvent{}.With(pd::RemotePrefillDoneEvent{"r1", 300}).With(pd::RemotePrefillDoneEvent{"r2", 301}));
    } else {
        const auto plan = scheduler.NextExecutionPlan(prefill_options);
        const auto* batch = FindForwardBatch(plan);
        ASSERT_NE(batch, nullptr);
        ASSERT_EQ(batch->request_ids, (std::vector<std::string>{"r1", "r2"}));
        scheduler.Advance(ExecutionEvent{}
                              .With(forward::ExtendResult{.request_id = "r1", .tokens = {300}})
                              .With(forward::ExtendResult{.request_id = "r2", .tokens = {301}}));
    }
    ASSERT_EQ(scheduler.CacheGroupAvailablePages("full_attention"), 0);

    // Decode #1: both r1 and r2 enter Decoding (5 computed tokens in 3 Host blocks each).
    {
        const auto plan = scheduler.NextExecutionPlan(decode_options);
        ASSERT_TRUE(plan.aborts.empty());
        const auto* batch = FindForwardBatch(plan);
        ASSERT_NE(batch, nullptr);
        ASSERT_EQ(batch->request_ids, (std::vector<std::string>{"r1", "r2"}));
        scheduler.Advance(ExecutionEvent{}
                              .With(forward::ExtendResult{.request_id = "r1", .tokens = {310}})
                              .With(forward::ExtendResult{.request_id = "r2", .tokens = {311}}));
    }

    // Forced retraction #1: r1 retracts first (epoch 0, pinning 3 Host blocks with published partial tail);
    // r2 runs decode #2 (to 6 computed tokens in its 3 Host blocks).
    {
        const auto plan = scheduler.NextExecutionPlan(decode_options);
        ASSERT_TRUE(plan.aborts.empty());
        const auto* store = FindSnapshotStore(plan);
        ASSERT_NE(store, nullptr);
        ASSERT_EQ(store->request_ids, std::vector<std::string>{"r1"});
        for (std::uint32_t id : store->op_ids) {
            scheduler.Advance(ExecutionEvent{}.With(cache::SnapshotDone{.op_id = id}));
        }
        const auto* batch = FindForwardBatch(plan);
        ASSERT_NE(batch, nullptr);
        ASSERT_EQ(batch->request_ids, std::vector<std::string>{"r2"});
        scheduler.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "r2", .tokens = {321}}));
    }

    // Forced retraction #2: r2 retracts next (epoch 1, pinning 3 Host blocks); r1's restore is blocked on
    // Host shortfall while r2's snapshot store is emitted.
    {
        const auto plan = scheduler.NextExecutionPlan(decode_options);
        ASSERT_TRUE(plan.aborts.empty());
        EXPECT_EQ(FindRestore(plan), nullptr);
        const auto* store = FindSnapshotStore(plan);
        ASSERT_NE(store, nullptr);
        ASSERT_EQ(store->request_ids, std::vector<std::string>{"r2"});
        for (std::uint32_t id : store->op_ids) {
            scheduler.Advance(ExecutionEvent{}.With(cache::SnapshotDone{.op_id = id}));
        }
    }
    ASSERT_EQ(scheduler.ActiveLcmBlocks(), 0);
    ASSERT_EQ(scheduler.CacheGroupAvailablePages("full_attention"), 0);

    // Idle readmission Host shortfall: both r1 and r2 are landed Retracted pinning all 6 Host blocks and
    // neither can allocate its +1 Host block (CoW tail for r1, decode reserve for r2). Recovery must
    // immediately abort newest holder r2 and restore oldest holder r1 in the very same plan (no deadlock on
    // Role::kD, no 4096-round kNoProgress stall aborting r1 on Role::kFused).
    {
        const auto plan = scheduler.NextExecutionPlan(decode_options);
        ASSERT_EQ(plan.aborts.size(), 1u);
        EXPECT_EQ(plan.aborts.front().request_id, "r2");
        EXPECT_EQ(plan.aborts.front().reason, AbortReason::kImageDoesNotFit);
        const auto* restore = FindRestore(plan);
        ASSERT_NE(restore, nullptr);
        ASSERT_EQ(restore->request_ids, std::vector<std::string>{"r1"});
        for (std::uint32_t id : restore->op_ids) {
            scheduler.Advance(ExecutionEvent{}.With(cache::RestoreDone{.op_id = id}));
        }
    }

    // r1 resumes decoding cleanly and releases all Host pages on finish.
    {
        const auto plan = scheduler.NextExecutionPlan(decode_options);
        EXPECT_TRUE(plan.aborts.empty());
        const auto* batch = FindForwardBatch(plan);
        ASSERT_NE(batch, nullptr);
        EXPECT_EQ(batch->request_ids, std::vector<std::string>{"r1"});
        scheduler.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "r1", .tokens = {330}}));
        scheduler.Advance(ExecutionEvent{}.With(forward::Finish{.request_id = "r1"}));
    }
    (void)scheduler.NextExecutionPlan(decode_options);
    EXPECT_TRUE(scheduler.ClearCache());
    EXPECT_EQ(scheduler.CacheGroupAvailablePages("full_attention"), 6);
}

TEST_P(IndependentPoolReadmissionHostShortfallTest, LoneRetractedHolderAbortsCleanlyAndUnblocksWaitingPrompt) {
    const Role role = GetParam();
    SchedulerConfig config;
    config.role = role;
    config.prefix_granularity = 2;
    config.max_scheduled_tokens = 32;
    config.max_batch_size = 2;
    config.max_resident_requests = 2;
    config.device_allocator.total_pages = 33;
    config.disable_l2_cache = true;
    config.disable_prefix_cache = true;
    config.debug_force_retraction_interval = 1;
    config.debug_force_retraction_max_per_request = 1;
    config.cache_groups.push_back(CacheGroupConfig{
        .group_id = "full_attention",
        .block_granularity = 2,
        .total_pages = 4,  // 3 usable L1 mapped host blocks (exact fit for 4-token prompt + 1 decode reserve)
        .attn_kind = AttnKind::kFull,
        .transfer_policy = CacheTransferPolicy::FullSuffix,
        .l1_mapped_host_pool = true,
    });
    config.cache_groups.push_back(CacheGroupConfig{
        .group_id = "gpu_kv",
        .block_granularity = 2,
        .total_pages = 33,
        .cache_blocks_per_lcm_block = 1,
        .attn_kind = AttnKind::kFull,
        .transfer_policy = CacheTransferPolicy::FullSuffix,
    });
    SetTestSnapshotPool(config);
    config = WithHostPackingFromDevice(config);
    Scheduler scheduler{config};
    const Scheduler::PlanOptions options{.allow_prefill = true, .apply_prefill_watermark = false};

    // Admit lone request r1 using all 3 Host blocks, advance into Decoding (5 tokens with partial tail).
    scheduler.SubmitRequests({RequestSpec{.request_id = "r1", .tokens = {1, 2, 3, 4}, .max_new_tokens = 0}});
    if (role == Role::kD) {
        scheduler.Advance(ExecutionEvent{}.With(pd::BootstrappedEvent{"r1"}));
        const auto plan = scheduler.NextExecutionPlan(options);
        ASSERT_TRUE(plan.remote_prefill.has_value());
        scheduler.Advance(ExecutionEvent{}.With(pd::RemotePrefillDoneEvent{"r1", 400}));
    } else {
        const auto plan = scheduler.NextExecutionPlan(options);
        ASSERT_NE(FindForwardBatch(plan), nullptr);
        scheduler.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "r1", .tokens = {400}}));
    }
    {
        const auto plan = scheduler.NextExecutionPlan(options);
        const auto* batch = FindForwardBatch(plan);
        ASSERT_NE(batch, nullptr);
        ASSERT_EQ(batch->request_ids, std::vector<std::string>{"r1"});
        scheduler.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "r1", .tokens = {401}}));
    }
    const auto snapshot_capacity = scheduler.SnapshotPoolFreeBlocks();
    // Forced retraction suspends r1, pinning all 3 Host blocks including its published partial tail.
    {
        const auto plan = scheduler.NextExecutionPlan(options);
        const auto* store = FindSnapshotStore(plan);
        ASSERT_NE(store, nullptr);
        ASSERT_EQ(store->request_ids, std::vector<std::string>{"r1"});
        for (std::uint32_t id : store->op_ids) {
            scheduler.Advance(ExecutionEvent{}.With(cache::SnapshotDone{.op_id = id}));
        }
    }
    ASSERT_EQ(scheduler.CacheGroupAvailablePages("full_attention"), 0);

    // Only the three GPU blocks consume snapshot capacity. Spare snapshot
    // blocks cannot serve the mapped Host tail copy needed on restore.
    EXPECT_EQ(scheduler.SnapshotPoolFreeBlocks(), snapshot_capacity - 3);
    ASSERT_GT(scheduler.SnapshotPoolFreeBlocks(), 0);

    // Queue a smaller waiting prompt r2 behind lone Retracted holder r1.
    scheduler.SubmitRequests({RequestSpec{.request_id = "r2", .tokens = {50, 51}, .max_new_tokens = 0}});
    if (role == Role::kD) {
        scheduler.Advance(ExecutionEvent{}.With(pd::BootstrappedEvent{"r2"}));
    }

    EXPECT_EQ(scheduler.ActiveLcmBlocks(), 0);
    EXPECT_EQ(scheduler.EffectiveActiveLcmBlocks(), scheduler.TotalLcmBlocks());
    EXPECT_EQ(scheduler.EffectiveAvailableLcmBlocks(), 0);
    if (role == Role::kFused) {
        EXPECT_FALSE(scheduler.ProbePrefillGate().wants_prefill);
    }

    // r1's restore needs 3 in-place + 1 CoW = 4 Host blocks (> 3 total). Lone-holder Host shortfall must
    // abort r1 cleanly with kImageDoesNotFit, unpinning its published Host blocks so r2 can evict and admit.
    {
        const auto plan = scheduler.NextExecutionPlan(options);
        ASSERT_EQ(plan.aborts.size(), 1u);
        EXPECT_EQ(plan.aborts.front().request_id, "r1");
        EXPECT_EQ(plan.aborts.front().reason, AbortReason::kImageDoesNotFit);
        EXPECT_EQ(scheduler.RetractedSize(), 0u);
    }

    EXPECT_EQ(scheduler.SnapshotPoolFreeBlocks(), snapshot_capacity);
    EXPECT_EQ(scheduler.EffectiveActiveLcmBlocks(), 0);
    if (role == Role::kFused) {
        EXPECT_TRUE(scheduler.ProbePrefillGate().wants_prefill);
    }

    // Next plan admits waiting prompt r2 cleanly on the freed Host pages.
    {
        const auto plan = scheduler.NextExecutionPlan(options);
        EXPECT_TRUE(plan.aborts.empty());
        if (role == Role::kD) {
            ASSERT_TRUE(plan.remote_prefill.has_value());
            EXPECT_EQ(plan.remote_prefill->request_ids, std::vector<std::string>{"r2"});
            scheduler.Advance(ExecutionEvent{}.With(pd::RemotePrefillDoneEvent{"r2", 500}));
        } else {
            const auto* batch = FindForwardBatch(plan);
            ASSERT_NE(batch, nullptr);
            EXPECT_EQ(batch->request_ids, std::vector<std::string>{"r2"});
            scheduler.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "r2", .tokens = {500}}));
        }
        scheduler.Advance(ExecutionEvent{}.With(forward::Finish{.request_id = "r2"}));
    }
    (void)scheduler.NextExecutionPlan(options);
    EXPECT_TRUE(scheduler.ClearCache());
    EXPECT_EQ(scheduler.CacheGroupAvailablePages("full_attention"), 3);
}

INSTANTIATE_TEST_SUITE_P(Roles, IndependentPoolReadmissionHostShortfallTest, ::testing::Values(Role::kD, Role::kFused));

TEST(IndependentPoolTest, ReadmissionHostShortfallAbortsMidPrefillBeforeNewerStreamingDecode) {
    SchedulerConfig config;
    config.role = Role::kFused;
    config.prefix_granularity = 2;
    config.max_scheduled_tokens = 3;  // forces 5-token prompt p1 into chunk 1 (3 tokens -> partial tail) + chunk 2
    config.max_batch_size = 4;
    config.max_resident_requests = 4;
    config.device_allocator.total_pages = 5;  // 4 shared GPU LCM blocks
    config.disable_l2_cache = true;
    config.disable_prefix_cache = true;
    config.debug_force_retraction_interval = 1;  // only targets Decoding requests
    config.debug_force_retraction_max_per_request = 1;
    config.cache_groups.push_back(CacheGroupConfig{
        .group_id = "full_attention",
        .block_granularity = 2,
        .total_pages = 7,  // 6 usable L1 mapped host blocks: p1(2) + d1(2) + d2(2)
        .attn_kind = AttnKind::kFull,
        .l1_mapped_host_pool = true,
    });
    config.cache_groups.push_back(CacheGroupConfig{
        .group_id = "gpu_kv",
        .block_granularity = 2,
        .total_pages = 5,
        .cache_blocks_per_lcm_block = 1,
        .attn_kind = AttnKind::kFull,
    });
    SetTestSnapshotPool(config);
    config.snapshot_allocator.total_pages = 16;  // hold GPU images for p1, d1, and d2 concurrently
    config = WithHostPackingFromDevice(config);
    Scheduler scheduler{config};
    const Scheduler::PlanOptions prefill_options{.allow_prefill = true, .apply_prefill_watermark = false};
    const Scheduler::PlanOptions decode_options{.allow_prefill = false, .apply_prefill_watermark = false};

    // Plan 1: admit d1 (2 tokens -> 2 GPU + 2 Host blocks). d1 enters PrefillDone (not Decoding yet).
    scheduler.SubmitRequests({RequestSpec{.request_id = "d1", .tokens = {1, 2}, .max_new_tokens = 0}});
    {
        const auto plan = scheduler.NextExecutionPlan(prefill_options);
        const auto* batch = FindForwardBatch(plan);
        ASSERT_NE(batch, nullptr);
        ASSERT_EQ(batch->request_ids, std::vector<std::string>{"d1"});
        scheduler.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "d1", .tokens = {10}}));
    }
    // Plan 2: admit p1 chunk 1 (3 of 5 tokens -> 2 GPU + 2 Host with partial tail; total 4/4 GPU, 4/6 Host).
    scheduler.SubmitRequests({RequestSpec{.request_id = "p1", .tokens = {21, 22, 23, 24, 25}, .max_new_tokens = 0}});
    {
        const auto plan = scheduler.NextExecutionPlan(prefill_options);
        const auto* batch = FindForwardBatch(plan);
        ASSERT_NE(batch, nullptr);
        ASSERT_EQ(batch->request_ids, std::vector<std::string>{"p1"});
        scheduler.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "p1", .tokens = {}}));
    }
    // Plan 3: submit d2 (2 tokens -> 2 GPU + 2 Host). p1 chunk 2 fails on GPU-only shortfall (0 free GPU,
    // 2 free Host), d1 runs decode #1 (3 tokens -> partial tail, entering Decoding with HasGeneratedOutput=true),
    // and p1 is retracted as mid-prefill (epoch 0, !ResumesGeneration, pinning 2 Host blocks with published
    // partial tail). Keep p1's snapshot store in flight across Plan 4 so d2 admits before p1 lands.
    std::vector<std::uint32_t> p1_store_ops;
    scheduler.SubmitRequests({RequestSpec{.request_id = "d2", .tokens = {51, 52}, .max_new_tokens = 0}});
    {
        const auto plan = scheduler.NextExecutionPlan(prefill_options);
        ASSERT_TRUE(plan.aborts.empty());
        const auto* store = FindSnapshotStore(plan);
        ASSERT_NE(store, nullptr);
        ASSERT_EQ(store->request_ids, std::vector<std::string>{"p1"});
        p1_store_ops = store->op_ids;
        const auto* batch = FindForwardBatch(plan);
        ASSERT_NE(batch, nullptr);
        ASSERT_EQ(batch->request_ids, std::vector<std::string>{"d1"});
        scheduler.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "d1", .tokens = {11}}));
    }

    // Plan 4: forced retraction suspends streaming d1 (epoch 1, ResumesGeneration, pinning 2 Host blocks with
    // published partial tail) and d2 admits into the freed GPU + remaining 2 Host blocks (total 6/6 Host).
    {
        const auto plan = scheduler.NextExecutionPlan(prefill_options);
        ASSERT_TRUE(plan.aborts.empty());
        const auto* store = FindSnapshotStore(plan);
        ASSERT_NE(store, nullptr);
        ASSERT_EQ(store->request_ids, std::vector<std::string>{"d1"});
        for (std::uint32_t id : p1_store_ops) {
            scheduler.Advance(ExecutionEvent{}.With(cache::SnapshotDone{.op_id = id}));
        }
        for (std::uint32_t id : store->op_ids) {
            scheduler.Advance(ExecutionEvent{}.With(cache::SnapshotDone{.op_id = id}));
        }
        const auto* batch = FindForwardBatch(plan);
        ASSERT_NE(batch, nullptr);
        ASSERT_EQ(batch->request_ids, std::vector<std::string>{"d2"});
        scheduler.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "d2", .tokens = {20}}));
    }
    ASSERT_EQ(scheduler.CacheGroupAvailablePages("full_attention"), 0);

    // Plan 5: d2 runs decode #1 (3 tokens -> partial tail, entering Decoding); both d1 and p1 restores need
    // +1 CoW Host block and are Host-blocked with 0 free Host blocks.
    {
        const auto plan = scheduler.NextExecutionPlan(decode_options);
        ASSERT_TRUE(plan.aborts.empty());
        EXPECT_EQ(FindRestore(plan), nullptr);
        const auto* batch = FindForwardBatch(plan);
        ASSERT_NE(batch, nullptr);
        ASSERT_EQ(batch->request_ids, std::vector<std::string>{"d2"});
        scheduler.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "d2", .tokens = {21}}));
    }
    // Plan 6: forced retraction suspends streaming d2 (epoch 2, ResumesGeneration, pinning 2 Host blocks with
    // published partial tail).
    {
        const auto plan = scheduler.NextExecutionPlan(decode_options);
        ASSERT_TRUE(plan.aborts.empty());
        const auto* store = FindSnapshotStore(plan);
        ASSERT_NE(store, nullptr);
        ASSERT_EQ(store->request_ids, std::vector<std::string>{"d2"});
        for (std::uint32_t id : store->op_ids) {
            scheduler.Advance(ExecutionEvent{}.With(cache::SnapshotDone{.op_id = id}));
        }
    }
    ASSERT_EQ(scheduler.ActiveLcmBlocks(), 0);
    ASSERT_EQ(scheduler.CacheGroupAvailablePages("full_attention"), 0);

    // Plan 7: all three (p1 epoch 0 mid-prefill, d1 epoch 1 streaming, d2 epoch 2 streaming) are landed
    // Retracted and Host-blocked. Recovery must abort mid-prefill p1 (!ResumesGeneration) BEFORE newer
    // streaming decodes d2/d1, restore d1 in the same round, and keep d2 alive.
    {
        const auto plan = scheduler.NextExecutionPlan(decode_options);
        ASSERT_EQ(plan.aborts.size(), 1u);
        EXPECT_EQ(plan.aborts.front().request_id, "p1");
        EXPECT_EQ(plan.aborts.front().reason, AbortReason::kImageDoesNotFit);
        const auto* restore = FindRestore(plan);
        ASSERT_NE(restore, nullptr);
        ASSERT_EQ(restore->request_ids, std::vector<std::string>{"d1"});
        for (std::uint32_t id : restore->op_ids) {
            scheduler.Advance(ExecutionEvent{}.With(cache::RestoreDone{.op_id = id}));
        }
    }
    // Plan 8: d1 decodes while surviving streaming request d2 restores alongside it on the remaining freed Host block.
    {
        const auto plan = scheduler.NextExecutionPlan(decode_options);
        EXPECT_TRUE(plan.aborts.empty());
        const auto* batch = FindForwardBatch(plan);
        ASSERT_NE(batch, nullptr);
        EXPECT_EQ(batch->request_ids, std::vector<std::string>{"d1"});
        const auto* restore = FindRestore(plan);
        ASSERT_NE(restore, nullptr);
        ASSERT_EQ(restore->request_ids, std::vector<std::string>{"d2"});
        for (std::uint32_t id : restore->op_ids) {
            scheduler.Advance(ExecutionEvent{}.With(cache::RestoreDone{.op_id = id}));
        }
        scheduler.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "d1", .tokens = {12}}));
        scheduler.Advance(ExecutionEvent{}.With(forward::Finish{.request_id = "d1"}));
    }
    // Plan 9: d2 resumes decoding cleanly and finishes.
    {
        const auto plan = scheduler.NextExecutionPlan(decode_options);
        EXPECT_TRUE(plan.aborts.empty());
        const auto* batch = FindForwardBatch(plan);
        ASSERT_NE(batch, nullptr);
        EXPECT_EQ(batch->request_ids, std::vector<std::string>{"d2"});
        scheduler.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "d2", .tokens = {23}}));
        scheduler.Advance(ExecutionEvent{}.With(forward::Finish{.request_id = "d2"}));
    }
    (void)scheduler.NextExecutionPlan(decode_options);
    EXPECT_TRUE(scheduler.ClearCache());
    EXPECT_EQ(scheduler.CacheGroupAvailablePages("full_attention"), 6);
}

TEST(IndependentPoolTest, ReadmissionHostShortfallDoesNotAbortWhileLiveDecodeMakesProgress) {
    SchedulerConfig config;
    config.role = Role::kFused;
    config.prefix_granularity = 2;
    config.max_scheduled_tokens = 32;
    config.max_batch_size = 4;
    config.max_resident_requests = 4;
    config.device_allocator.total_pages = 33;
    config.disable_l2_cache = true;
    config.disable_prefix_cache = true;
    config.debug_force_retraction_interval = 3;  // fires on Plan 3 (r1); Plans 4 & 5 have no forced retraction
    config.debug_force_retraction_max_per_request = 1;
    config.cache_groups.push_back(CacheGroupConfig{
        .group_id = "full_attention",
        .block_granularity = 2,
        .total_pages = 8,  // 7 usable L1 mapped host blocks: r1(3) + r3(4)
        .attn_kind = AttnKind::kFull,
        .l1_mapped_host_pool = true,
    });
    config.cache_groups.push_back(CacheGroupConfig{
        .group_id = "gpu_kv",
        .block_granularity = 2,
        .total_pages = 33,
        .cache_blocks_per_lcm_block = 1,
        .attn_kind = AttnKind::kFull,
    });
    SetTestSnapshotPool(config);
    config = WithHostPackingFromDevice(config);
    Scheduler scheduler{config};
    const Scheduler::PlanOptions prefill_options{.allow_prefill = true, .apply_prefill_watermark = false};
    const Scheduler::PlanOptions decode_options{.allow_prefill = false, .apply_prefill_watermark = false};

    // r1 (4 tokens, 3 Host blocks) + r3 (4 tokens + 4-token reserve, 4 Host blocks) fill all 7 Host blocks.
    scheduler.SubmitRequests({
        RequestSpec{.request_id = "r1", .tokens = {1, 2, 3, 4}, .max_new_tokens = 0},
        RequestSpec{.request_id = "r3", .tokens = {201, 202, 203, 204}, .max_new_tokens = 4},
    });
    // Plan 1: prefill both.
    {
        const auto plan = scheduler.NextExecutionPlan(prefill_options);
        const auto* batch = FindForwardBatch(plan);
        ASSERT_NE(batch, nullptr);
        ASSERT_EQ(batch->request_ids, (std::vector<std::string>{"r1", "r3"}));
        scheduler.Advance(ExecutionEvent{}
                              .With(forward::ExtendResult{.request_id = "r1", .tokens = {300}})
                              .With(forward::ExtendResult{.request_id = "r3", .tokens = {302}}));
    }
    ASSERT_EQ(scheduler.CacheGroupAvailablePages("full_attention"), 0);

    // Plan 2: decode #1 moves both into Decoding.
    {
        const auto plan = scheduler.NextExecutionPlan(decode_options);
        const auto* batch = FindForwardBatch(plan);
        ASSERT_NE(batch, nullptr);
        ASSERT_EQ(batch->request_ids, (std::vector<std::string>{"r1", "r3"}));
        scheduler.Advance(ExecutionEvent{}
                              .With(forward::ExtendResult{.request_id = "r1", .tokens = {310}})
                              .With(forward::ExtendResult{.request_id = "r3", .tokens = {312}}));
    }
    // Plan 3 (interval=3): forced retraction suspends r1 (5 tokens, 3 Host blocks pinned with published partial
    // tail); live r3 runs decode #2 (6 tokens).
    {
        const auto plan = scheduler.NextExecutionPlan(decode_options);
        ASSERT_TRUE(plan.aborts.empty());
        const auto* store = FindSnapshotStore(plan);
        ASSERT_NE(store, nullptr);
        ASSERT_EQ(store->request_ids, std::vector<std::string>{"r1"});
        for (std::uint32_t id : store->op_ids) {
            scheduler.Advance(ExecutionEvent{}.With(cache::SnapshotDone{.op_id = id}));
        }
        const auto* batch = FindForwardBatch(plan);
        ASSERT_NE(batch, nullptr);
        ASSERT_EQ(batch->request_ids, std::vector<std::string>{"r3"});
        scheduler.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "r3", .tokens = {322}}));
    }

    // Plans 4 & 5: r1 is landed Retracted and Host-blocked (0 free Host blocks, needs +1 CoW block), with zero
    // transfers in flight, while live r3 continues decoding on its own reserve. Recovery must NOT abort r1
    // prematurely while live work is making progress.
    for (int step = 0; step < 2; ++step) {
        const auto plan = scheduler.NextExecutionPlan(decode_options);
        ASSERT_TRUE(plan.aborts.empty());
        EXPECT_EQ(FindRestore(plan), nullptr);
        const auto* batch = FindForwardBatch(plan);
        ASSERT_NE(batch, nullptr);
        EXPECT_EQ(batch->request_ids, std::vector<std::string>{"r3"});
        scheduler.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "r3", .tokens = {332 + step}}));
    }
    // r3 finishes and frees its 4 Host blocks; r1 survives and restores cleanly without any abort.
    scheduler.Advance(ExecutionEvent{}.With(forward::Finish{.request_id = "r3"}));
    {
        const auto restore_plan = scheduler.NextExecutionPlan(decode_options);
        ASSERT_TRUE(restore_plan.aborts.empty());
        const auto* restore = FindRestore(restore_plan);
        ASSERT_NE(restore, nullptr);
        ASSERT_EQ(restore->request_ids, std::vector<std::string>{"r1"});
        for (std::uint32_t id : restore->op_ids) {
            scheduler.Advance(ExecutionEvent{}.With(cache::RestoreDone{.op_id = id}));
        }
    }
    {
        const auto decode_plan = scheduler.NextExecutionPlan(decode_options);
        ASSERT_TRUE(decode_plan.aborts.empty());
        const auto* batch = FindForwardBatch(decode_plan);
        ASSERT_NE(batch, nullptr);
        EXPECT_EQ(batch->request_ids, std::vector<std::string>{"r1"});
        scheduler.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "r1", .tokens = {400}}));
        scheduler.Advance(ExecutionEvent{}.With(forward::Finish{.request_id = "r1"}));
    }
    (void)scheduler.NextExecutionPlan(decode_options);
    EXPECT_TRUE(scheduler.ClearCache());
    EXPECT_EQ(scheduler.CacheGroupAvailablePages("full_attention"), 7);
}

TEST(IndependentPoolTest, RetractedHostShortfallPrefersVictimThatReleasesHostPages) {
    SchedulerConfig config;
    config.role = Role::kFused;
    config.prefix_granularity = 2;
    config.max_scheduled_tokens = 32;
    config.max_batch_size = 4;
    config.max_resident_requests = 4;
    config.device_allocator.total_pages = 33;
    config.disable_l2_cache = true;
    config.disable_prefix_cache = false;
    config.debug_force_retraction_interval = 3;
    config.debug_force_retraction_max_per_request = 1;
    config.cache_groups.push_back(CacheGroupConfig{
        .group_id = "full_attention",
        .block_granularity = 2,
        .total_pages = 7,  // 6 usable L1 mapped host blocks
        .attn_kind = AttnKind::kFull,
        .l1_mapped_host_pool = true,
    });
    config.cache_groups.push_back(CacheGroupConfig{
        .group_id = "gpu_kv",
        .block_granularity = 2,
        .total_pages = 33,
        .cache_blocks_per_lcm_block = 1,
        .attn_kind = AttnKind::kFull,
    });
    SetTestSnapshotPool(config);
    config.snapshot_allocator.total_pages = 16;
    config = WithHostPackingFromDevice(config);
    Scheduler scheduler{config};
    const Scheduler::PlanOptions prefill_options{.allow_prefill = true, .apply_prefill_watermark = false};
    const Scheduler::PlanOptions decode_options{.allow_prefill = false, .apply_prefill_watermark = false};

    std::vector<std::uint32_t> pending_stores;
    // 1. Run r_private ({1,2,3} + decode 200 -> 4 computed tokens = 2 exact full pages), then force-retract (epoch 0).
    scheduler.SubmitRequests({RequestSpec{.request_id = "r_private", .tokens = {1, 2, 3}, .max_new_tokens = 0}});
    {
        const auto plan = scheduler.NextExecutionPlan(prefill_options);
        ASSERT_NE(FindForwardBatch(plan), nullptr);
        scheduler.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "r_private", .tokens = {200}}));
    }
    {
        const auto plan = scheduler.NextExecutionPlan(decode_options);
        ASSERT_NE(FindForwardBatch(plan), nullptr);
        scheduler.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "r_private", .tokens = {201}}));
    }
    {
        const auto plan = scheduler.NextExecutionPlan(decode_options);
        const auto* store = FindSnapshotStore(plan);
        ASSERT_NE(store, nullptr);
        ASSERT_EQ(store->request_ids, std::vector<std::string>{"r_private"});
        pending_stores.insert(pending_stores.end(), store->op_ids.begin(), store->op_ids.end());
    }

    // 2. Run r_shared ({101,102,103} + decode 300 -> 4 computed tokens = 2 exact full pages), then force-retract
    // (epoch 1).
    scheduler.SubmitRequests({RequestSpec{.request_id = "r_shared", .tokens = {101, 102, 103}, .max_new_tokens = 0}});
    {
        const auto plan = scheduler.NextExecutionPlan(prefill_options);
        ASSERT_NE(FindForwardBatch(plan), nullptr);
        scheduler.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "r_shared", .tokens = {300}}));
    }
    {
        const auto plan = scheduler.NextExecutionPlan(decode_options);
        ASSERT_NE(FindForwardBatch(plan), nullptr);
        scheduler.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "r_shared", .tokens = {301}}));
    }
    {
        const auto plan = scheduler.NextExecutionPlan(decode_options);
        const auto* store = FindSnapshotStore(plan);
        ASSERT_NE(store, nullptr);
        ASSERT_EQ(store->request_ids, std::vector<std::string>{"r_shared"});
        pending_stores.insert(pending_stores.end(), store->op_ids.begin(), store->op_ids.end());
    }

    // 3. Advance one idle plan (plan 7) so r_active's prefill (plan 8) and decode #1 (plan 9, still PrefillDone)
    // do not fall on a forced-retraction boundary at plan 10. Admit r_active sharing both of r_shared's published
    // Host pages ({101,102},{103,300}) plus 2 new Host blocks (6/6 used, 0 free), advance decode #1, then land stores.
    (void)scheduler.NextExecutionPlan(decode_options);
    scheduler.SubmitRequests(
        {RequestSpec{.request_id = "r_active", .tokens = {101, 102, 103, 300, 105, 106}, .max_new_tokens = 0}});
    {
        const auto plan = scheduler.NextExecutionPlan(prefill_options);
        const auto* batch = FindForwardBatch(plan);
        ASSERT_NE(batch, nullptr);
        ASSERT_EQ(batch->request_ids, std::vector<std::string>{"r_active"});
        scheduler.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "r_active", .tokens = {400}}));
    }
    {
        const auto plan = scheduler.NextExecutionPlan(decode_options);
        const auto* batch = FindForwardBatch(plan);
        ASSERT_NE(batch, nullptr);
        ASSERT_EQ(batch->request_ids, std::vector<std::string>{"r_active"});
        scheduler.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "r_active", .tokens = {401}}));
    }
    for (std::uint32_t op_id : pending_stores) {
        scheduler.Advance(ExecutionEvent{}.With(cache::SnapshotDone{.op_id = op_id}));
    }
    ASSERT_EQ(scheduler.CacheGroupAvailablePages("full_attention"), 0);

    // 4. r_active now demands +2 Host blocks (4-token reserve). Newer Retracted r_shared shares all its Host
    // pages with r_active (0 releasable), whereas older Retracted r_private releases 2 Host pages.
    // chooseVictim must abort r_private and spare r_shared.
    scheduler.Advance(ExecutionEvent{}.With(
        forward::UpdateReserveNumTokens{.request_id = "r_active", .reserve_num_tokens_in_next_schedule_event = 4}));
    {
        const auto plan = scheduler.NextExecutionPlan(decode_options);
        ASSERT_EQ(plan.aborts.size(), 1u);
        EXPECT_EQ(plan.aborts.front().request_id, "r_private");
        EXPECT_EQ(plan.aborts.front().reason, AbortReason::kImageDoesNotFit);
        EXPECT_EQ(scheduler.RetractedSize(), 1u);
        const auto* batch = FindForwardBatch(plan);
        ASSERT_NE(batch, nullptr);
        EXPECT_EQ(batch->request_ids, std::vector<std::string>{"r_active"});
        scheduler.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "r_active", .tokens = {402}}));
        scheduler.Advance(ExecutionEvent{}.With(forward::Finish{.request_id = "r_active"}));
    }

    // 5. Surviving r_shared restores cleanly and completes.
    {
        const auto plan = scheduler.NextExecutionPlan(decode_options);
        ASSERT_TRUE(plan.aborts.empty());
        const auto* restore = FindRestore(plan);
        ASSERT_NE(restore, nullptr);
        ASSERT_EQ(restore->request_ids, std::vector<std::string>{"r_shared"});
        for (std::uint32_t op_id : restore->op_ids) {
            scheduler.Advance(ExecutionEvent{}.With(cache::RestoreDone{.op_id = op_id}));
        }
    }
    {
        const auto plan = scheduler.NextExecutionPlan(decode_options);
        const auto* batch = FindForwardBatch(plan);
        ASSERT_NE(batch, nullptr);
        EXPECT_EQ(batch->request_ids, std::vector<std::string>{"r_shared"});
        scheduler.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "r_shared", .tokens = {302}}));
        scheduler.Advance(ExecutionEvent{}.With(forward::Finish{.request_id = "r_shared"}));
    }
    (void)scheduler.NextExecutionPlan(decode_options);
    EXPECT_TRUE(scheduler.ClearCache());
    EXPECT_EQ(scheduler.CacheGroupAvailablePages("full_attention"), 6);
}

TEST(IndependentPoolTest, RetractedHostShortfallBreaksMutualSharingTieWithoutDeadlock) {
    SchedulerConfig config;
    config.role = Role::kFused;
    config.prefix_granularity = 2;
    config.max_scheduled_tokens = 32;
    config.max_batch_size = 4;
    config.max_resident_requests = 4;
    config.device_allocator.total_pages = 33;
    config.disable_l2_cache = true;
    config.disable_prefix_cache = false;
    config.debug_force_retraction_interval = 3;
    config.debug_force_retraction_max_per_request = 1;
    config.cache_groups.push_back(CacheGroupConfig{
        .group_id = "full_attention",
        .block_granularity = 2,
        .total_pages = 6,  // 5 usable L1 mapped host blocks (capacity = 6 tokens)
        .attn_kind = AttnKind::kFull,
        .l1_mapped_host_pool = true,
    });
    config.cache_groups.push_back(CacheGroupConfig{
        .group_id = "gpu_kv",
        .block_granularity = 2,
        .total_pages = 33,
        .cache_blocks_per_lcm_block = 1,
        .attn_kind = AttnKind::kFull,
    });
    SetTestSnapshotPool(config);
    config.snapshot_allocator.total_pages = 16;
    config = WithHostPackingFromDevice(config);
    Scheduler scheduler{config};
    const Scheduler::PlanOptions prefill_options{.allow_prefill = true, .apply_prefill_watermark = false};
    const Scheduler::PlanOptions decode_options{.allow_prefill = false, .apply_prefill_watermark = false};

    std::vector<std::uint32_t> pending_stores;
    // 1. Run r1 ({1,2,3} + decode 200 -> 4 computed tokens = 2 exact full pages), stamp 8-token reserve (4 blocks
    // so restore needs 2 + 4 = 6 > 5 Host blocks), and force-retract (epoch 0).
    scheduler.SubmitRequests({RequestSpec{.request_id = "r1", .tokens = {1, 2, 3}, .max_new_tokens = 0}});
    {
        const auto plan = scheduler.NextExecutionPlan(prefill_options);
        ASSERT_NE(FindForwardBatch(plan), nullptr);
        scheduler.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "r1", .tokens = {200}}));
    }
    {
        const auto plan = scheduler.NextExecutionPlan(decode_options);
        ASSERT_NE(FindForwardBatch(plan), nullptr);
        scheduler.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "r1", .tokens = {201}}));
        scheduler.Advance(ExecutionEvent{}.With(
            forward::UpdateReserveNumTokens{.request_id = "r1", .reserve_num_tokens_in_next_schedule_event = 8}));
    }
    {
        const auto plan = scheduler.NextExecutionPlan(decode_options);
        const auto* store = FindSnapshotStore(plan);
        ASSERT_NE(store, nullptr);
        ASSERT_EQ(store->request_ids, std::vector<std::string>{"r1"});
        pending_stores.insert(pending_stores.end(), store->op_ids.begin(), store->op_ids.end());
    }

    // 2. Run r2 with identical tokens ({1,2,3} + decode 200); on retraction its published full pages canonicalize
    // onto r1's exact 2 Host blocks so both r1 and r2 mutually share 100% of their retained Host blocks (0 releasable
    // each).
    scheduler.SubmitRequests({RequestSpec{.request_id = "r2", .tokens = {1, 2, 3}, .max_new_tokens = 0}});
    {
        const auto plan = scheduler.NextExecutionPlan(prefill_options);
        ASSERT_NE(FindForwardBatch(plan), nullptr);
        scheduler.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "r2", .tokens = {200}}));
    }
    {
        const auto plan = scheduler.NextExecutionPlan(decode_options);
        ASSERT_NE(FindForwardBatch(plan), nullptr);
        scheduler.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "r2", .tokens = {201}}));
        scheduler.Advance(ExecutionEvent{}.With(
            forward::UpdateReserveNumTokens{.request_id = "r2", .reserve_num_tokens_in_next_schedule_event = 8}));
    }
    {
        const auto plan = scheduler.NextExecutionPlan(decode_options);
        const auto* store = FindSnapshotStore(plan);
        ASSERT_NE(store, nullptr);
        ASSERT_EQ(store->request_ids, std::vector<std::string>{"r2"});
        pending_stores.insert(pending_stores.end(), store->op_ids.begin(), store->op_ids.end());
    }
    for (std::uint32_t op_id : pending_stores) {
        scheduler.Advance(ExecutionEvent{}.With(cache::SnapshotDone{.op_id = op_id}));
    }

    // 3. Neither r1 nor r2 can release a Host page on its own and neither fits on restore (6 > 5).
    // Fallback tie-break must abort newer r2 first, then r1, with zero deadlock and clean pool drain.
    {
        const auto plan = scheduler.NextExecutionPlan(decode_options);
        ASSERT_EQ(plan.aborts.size(), 2u);
        EXPECT_EQ(plan.aborts[0].request_id, "r2");
        EXPECT_EQ(plan.aborts[0].reason, AbortReason::kImageDoesNotFit);
        EXPECT_EQ(plan.aborts[1].request_id, "r1");
        EXPECT_EQ(plan.aborts[1].reason, AbortReason::kImageDoesNotFit);
        EXPECT_EQ(scheduler.RetractedSize(), 0u);
    }
    EXPECT_TRUE(scheduler.ClearCache());
    EXPECT_EQ(scheduler.CacheGroupAvailablePages("full_attention"), 5);
}

TEST(IndependentPoolTest, MixedModeDecodeProgressesWhenNewPromptsSealedByRetractedRequest) {
    SchedulerConfig config;
    config.role = Role::kFused;
    config.enable_mixed_prefill_decode = true;
    config.state_checkpoint_in_forward = true;
    config.prefix_granularity = 4;
    // Exact boundary allowed by Validate(): max_scheduled_tokens == checkpoint_granularity,
    // so reserving MinPrefillChunkTokens(8) for a sealed Submitted prompt leaves < decode_input_tokens(2)
    // and would starve all resident decodes into a permanent deadlock.
    config.max_scheduled_tokens = 8;
    config.decode_input_tokens = 2;
    config.max_batch_size = 4;
    config.max_resident_requests = 4;
    config.device_allocator.total_pages = 33;
    config.disable_l2_cache = true;
    config.disable_prefix_cache = false;
    config.debug_force_retraction_interval = 3;
    config.debug_force_retraction_max_per_request = 1;
    config.cache_groups.push_back(CacheGroupConfig{
        .group_id = "full_attention",
        .block_granularity = 4,
        .total_pages = 6,  // 5 usable Host pages: r1 pins 2, r2 takes 3 (incl. copy-in) -> 0 free
        .attn_kind = AttnKind::kFull,
        .l1_mapped_host_pool = true,
    });
    config.cache_groups.push_back(CacheGroupConfig{
        .group_id = "linear_attention_0",
        .block_granularity = 0,
        .total_pages = 33,
        .cache_blocks_per_lcm_block = 1,
        .attn_kind = AttnKind::kState,
        .checkpoint_granularity = 8,
    });
    config.cache_groups.push_back(CacheGroupConfig{
        .group_id = "gpu_kv",
        .block_granularity = 4,
        .total_pages = 32 * 4 + 1,
        .cache_blocks_per_lcm_block = 4,
        .attn_kind = AttnKind::kFull,
    });
    SetTestSnapshotPool(config);
    config.snapshot_allocator.total_pages = 16;
    config = WithHostPackingFromDevice(config);
    Scheduler scheduler{config};
    const Scheduler::PlanOptions mixed_options{.allow_prefill = true, .apply_prefill_watermark = false};

    // 1. Run r1 (5 tokens -> 2 Host pages) to Decoding, then force-retract at plan 3 (pins 2 Host pages in place).
    std::vector<std::uint32_t> pending_stores;
    scheduler.SubmitRequests({RequestSpec{.request_id = "r1", .tokens = {1, 2, 3, 4, 5}, .max_new_tokens = 0}});
    {
        const auto plan = scheduler.NextExecutionPlan(mixed_options);
        ASSERT_NE(FindForwardBatch(plan), nullptr);
        scheduler.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "r1", .tokens = {200}}));
    }
    {
        const auto plan = scheduler.NextExecutionPlan(mixed_options);
        ASSERT_NE(FindForwardBatch(plan), nullptr);
        scheduler.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "r1", .tokens = {201}}));
    }
    {
        const auto plan = scheduler.NextExecutionPlan(mixed_options);
        const auto* store = FindSnapshotStore(plan);
        ASSERT_NE(store, nullptr);
        ASSERT_EQ(store->request_ids, std::vector<std::string>{"r1"});
        pending_stores.insert(pending_stores.end(), store->op_ids.begin(), store->op_ids.end());
    }

    // 2. While r1's snapshot store is still in flight, admit r2 (distinct 5 tokens -> fills remaining 3 Host pages),
    // then land r1's store and submit a waiting prompt r_wait.
    scheduler.SubmitRequests({RequestSpec{.request_id = "r2", .tokens = {11, 12, 13, 14, 15}, .max_new_tokens = 0}});
    {
        const auto plan = scheduler.NextExecutionPlan(mixed_options);
        const auto* batch = FindForwardBatch(plan);
        ASSERT_NE(batch, nullptr);
        ASSERT_EQ(batch->request_ids, std::vector<std::string>{"r2"});
        scheduler.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "r2", .tokens = {300}}));
    }
    for (std::uint32_t op_id : pending_stores) {
        scheduler.Advance(ExecutionEvent{}.With(cache::SnapshotDone{.op_id = op_id}));
    }
    ASSERT_EQ(scheduler.CacheGroupAvailablePages("full_attention"), 0);
    scheduler.SubmitRequests(
        {RequestSpec{.request_id = "r_wait", .tokens = {21, 22, 23, 24, 25}, .max_new_tokens = 0}});

    // 3. r1's restore fails (host_avail == 0) and seals new_prompts_sealed, while r_wait is Submitted.
    // Mixed mode must NOT reserve MinPrefillChunkTokens for sealed r_wait: r2 must decode immediately.
    {
        const auto plan = scheduler.NextExecutionPlan(mixed_options);
        const auto* batch = FindForwardBatch(plan);
        ASSERT_NE(batch, nullptr) << "Resident decode r2 must not be starved by sealed Submitted prompt r_wait";
        EXPECT_EQ(batch->request_ids, std::vector<std::string>{"r2"});
        scheduler.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "r2", .tokens = {301}}));
        scheduler.Advance(ExecutionEvent{}.With(forward::Finish{.request_id = "r2"}));
    }

    // 4. After r2 finishes, r1 restores; both r1 and r_wait then run and drain cleanly with zero leaks.
    {
        const auto plan = scheduler.NextExecutionPlan(mixed_options);
        const auto* restore = FindRestore(plan);
        ASSERT_NE(restore, nullptr);
        ASSERT_EQ(restore->request_ids, std::vector<std::string>{"r1"});
        for (std::uint32_t op_id : restore->op_ids) {
            scheduler.Advance(ExecutionEvent{}.With(cache::RestoreDone{.op_id = op_id}));
        }
    }
    bool r1_finished = false;
    bool r_wait_finished = false;
    for (int step = 0; step < 8 && !(r1_finished && r_wait_finished); ++step) {
        const auto plan = scheduler.NextExecutionPlan(mixed_options);
        const auto* batch = FindForwardBatch(plan);
        ASSERT_NE(batch, nullptr);
        ExecutionEvent ev;
        for (const std::string& rid : batch->request_ids) {
            if (rid == "r1") {
                ev.With(forward::ExtendResult{.request_id = "r1", .tokens = {202}})
                    .With(forward::Finish{.request_id = "r1"});
                r1_finished = true;
            } else if (rid == "r_wait") {
                ev.With(forward::ExtendResult{.request_id = "r_wait", .tokens = {400}})
                    .With(forward::Finish{.request_id = "r_wait"});
                r_wait_finished = true;
            }
        }
        scheduler.Advance(std::move(ev));
    }
    EXPECT_TRUE(r1_finished);
    EXPECT_TRUE(r_wait_finished);
    (void)scheduler.NextExecutionPlan(mixed_options);
    EXPECT_TRUE(scheduler.ClearCache());
    EXPECT_EQ(scheduler.CacheGroupAvailablePages("full_attention"), 5);
}

}  // namespace
}  // namespace tokenspeed::test
