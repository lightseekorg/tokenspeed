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

#include "parameterized_test.h"
#include "scheduler_test.h"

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
#include <variant>
#include <vector>

#include "cache/coordinator/admission_planner.h"
#include "cache/coordinator/device_eviction_planner.h"
#include "cache/coordinator/parent_fit_eviction.h"
#include "cache/prefix/prefix_hasher.h"
#include "cache/prefix/segmented_location_index.h"
#include "cache_test_access.h"
#include "integration_test_helper.h"
#include "scheduler/capacity_model.h"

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
    REQUIRE_FALSE(pages.empty());
    for (std::int32_t page : pages) {
        CHECK(page >= 1);
        CHECK(page <= usable_pages);
    }
}

TEST_CASE("IndependentPoolTest.EvictionWatermarkReclaimsMappedBlocksIndependentlyOfSharedParents") {
    Scheduler scheduler{MixedConfig(/*l1_mapped_host_blocks=*/10)};
    auto& cache = SchedulerTestAccess::Coordinator(scheduler);
    auto& device = SchedulerTestAccess::Pool(scheduler);
    for (int i = 0; i < 10; ++i) {
        auto block = device.AcquireBlock(kHostGroup);
        cache.CacheDeviceBlock(block, {.group_id = kHostGroup, .content_hash = ContentHash{std::to_string(i)}}, 0,
                               CacheBoundaryKind::kChunk, i + 1);
    }
    cache.ConfigureEvictionWatermark(std::vector<std::int64_t>(cache.NumGroups(), 1), 0.8, 1.0);
    cache.ReclaimDeviceCapacity();
    CHECK(device.NumFreeSlots(kHostGroup) == 2);
    CHECK(device.NumEmptyLcmBlocks() == 32);
    CHECK(cache.DeviceEvictions().watermark.blocks == 2u);
}

TEST_CASE("IndependentPoolTest.SharedWatermarkBackoffDoesNotDelayMappedReclamation") {
    BlockPool pool{2, {1, 2, 1}};
    const std::array specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .block_granularity = 2, .l1_mapped_host_blocks = 4},
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = 2},
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .block_granularity = 2}};
    auto cache = MakeCoordinator(specs, 2, pool, false, nullptr, nullptr, nullptr, false, false, 0);
    // Two unpinned slots would fund group 2's parent if both were in the same parent.
    auto shared = pool.AcquireBlocks(1, 4);
    REQUIRE(shared.size() == 4u);
    for (int i = 0; i < 4; ++i) {
        cache.CacheDeviceBlock(shared[i], {.group_id = 1, .content_hash = ContentHash{std::to_string(i)}}, 0,
                               CacheBoundaryKind::kChunk, i + 1);
        if (shared[i]->Location().slot_index == 0) shared[i].reset();
    }
    cache.ConfigureEvictionWatermark(std::array<std::int64_t, 3>{1, 0, 1}, 0.75, 1.0);
    // Fail on rounds 1 and 3. Even during the 1- and 3-round delays, the
    // independent pool must recover its one missing block on every call.
    int publication = 0;
    for (int round = 1; round <= 7; ++round) {
        INFO(round);
        if (round == 4) shared.clear();
        while (pool.NumFreeSlots(kHostGroup) > 0) {
            auto block = pool.AcquireBlock(kHostGroup);
            const CacheKey key{.group_id = kHostGroup,
                               .content_hash = ContentHash{"mapped-" + std::to_string(publication++)}};
            cache.CacheDeviceBlock(block, key, 0, CacheBoundaryKind::kChunk, round);
        }
        cache.ReclaimDeviceCapacity();
        CHECK(pool.NumFreeSlots(kHostGroup) == 1);
        CHECK(pool.NumEmptyLcmBlocks() == (round == 7 ? 1 : 0));
    }
}

TEST_CASE("IndependentPoolTest.LocationIndexUsesOnlyItsL1MappedHostParent") {
    constexpr std::int32_t kSharedParents = 1 << 16;
    constexpr std::int32_t kL1MappedHostBlocks = 1 << 16;
    BlockPool pool{kSharedParents, {1}};
    pool.RegisterL1MappedHostGroup(kHostGroup, kL1MappedHostBlocks);
    const BlockPool::LocationParentRange parents = pool.LocationParents(kHostGroup);
    CHECK(parents.first == kSharedParents + 1);
    CHECK(parents.count == 1);
    SegmentedLocationIndex<int> index{pool.LocationSlotCount(kHostGroup), parents.count, 0, parents.first};
    const CacheBlockLocation first{kSharedParents + 1, 0};
    const CacheBlockLocation last{kSharedParents + 1, kL1MappedHostBlocks - 1};
    index.Set(first, 11);
    index.Set(last, 17);
    CHECK(index.DirectoryCount() == 1u);
    CHECK(index.Find(first) == 11);
    CHECK(index.Find(last) == 17);
    CHECK(index.Find({1, 0}) == 0);
    CHECK(index.Find({kSharedParents, 0}) == 0);
    CHECK(index.Find({kSharedParents + 2, 0}) == 0);
    CHECK_THROWS_AS(index.Set({1, 0}, 23), std::runtime_error);
    CHECK_THROWS_AS(index.Set({kSharedParents, 0}, 23), std::runtime_error);
}

TEST_CASE("IndependentPoolTest.HostCapacityDoesNotChangeGpuParentsOrPageIds") {
    for (std::int64_t gib : {48, 128}) {
        const auto usable = static_cast<std::int32_t>((gib << 30) / kLiteHistoryBytesPerPage - 1);
        const auto config = MixedConfig(usable);
        const CapacityModel capacity{config};
        std::vector<std::int64_t> demand(config.cache_groups.size(), 0);
        demand[kHostGroup] = usable;
        CHECK(capacity.LcmBlocksNeededFor(demand) == 0);
        demand[kIndexGroup] = 8;
        CHECK(capacity.LcmBlocksNeededFor(demand) == 2);

        Scheduler scheduler{config};
        BlockPool& pool = SchedulerTestAccess::Pool(scheduler);
        const auto pages = pool.AcquireBlocks(kHostGroup, 4);
        REQUIRE(pages.size() == 4u);
        for (std::size_t i = 0; i < pages.size(); ++i) {
            CHECK(pool.ResolveCacheBlockId(kHostGroup, pages[i]->Location()) == static_cast<std::int32_t>(i + 1));
        }
        CHECK(scheduler.TotalLcmBlocks() == 32);
        CHECK(scheduler.EmptyLcmBlocks() == 32);
        CHECK(scheduler.CacheGroupAvailablePages("dsa_index_k") == 128);
        CHECK(scheduler.CacheGroupAvailablePages("full_attention") == usable - 4);
    }
}

class IndependentDecodeAdmissionTest : public scheduler_test::Fixture, public scheduler_test::Parameter<bool> {};

const auto kIndependentDecodeAdmissionTestCases =
    scheduler_test::NumberedCases<IndependentDecodeAdmissionTest::ParamType>(std::array{false, true});

PARAMETERIZED_TEST_CASE(IndependentDecodeAdmissionTest, EitherPoolCanBlockPdLanding, "Pressure") {
    auto config = MixedConfig(12, Role::kD);
    config.disable_prefix_cache = true;
    Scheduler scheduler{config};
    BlockPool& pool = SchedulerTestAccess::Pool(scheduler);
    const bool exhaust_host = GetParam();
    const auto group = exhaust_host ? kHostGroup : kIndexGroup;
    auto held = pool.AcquireBlocks(group, pool.NumAvailableSlots(group));
    REQUIRE_FALSE(held.empty());
    CHECK(scheduler.EmptyLcmBlocks() == (exhaust_host ? 32 : 0));
    CHECK(scheduler.CacheGroupAvailablePages("full_attention") == (exhaust_host ? 0 : 12));

    const Scheduler::PlanOptions options{.allow_prefill = true, .apply_prefill_watermark = false};
    scheduler.SubmitRequests({RequestSpec{.request_id = "pd", .tokens = {1, 2, 3, 4}, .max_new_tokens = 2}});
    scheduler.Advance(ExecutionEvent{}.With(pd::BootstrappedEvent{"pd"}));
    CHECK_FALSE(scheduler.NextExecutionPlan(options).remote_prefill.has_value());
    CHECK(scheduler.WaitingSize() == 1u);

    held.clear();
    const auto landing = scheduler.NextExecutionPlan(options);
    REQUIRE(landing.remote_prefill.has_value());
    CHECK(landing.remote_prefill->request_ids == std::vector<std::string>{"pd"});
    ExpectHistoryPages(*landing.remote_prefill, 12);
    CHECK(landing.remote_prefill->BlockTables().size() == 10u);
    scheduler.Advance(ExecutionEvent{}.With(pd::RemotePrefillDoneEvent{"pd", 42}));
    scheduler.Advance(ExecutionEvent{}.With(forward::Finish{.request_id = "pd"}));
    CHECK(scheduler.CacheGroupAvailablePages("full_attention") == 12);
    CHECK(scheduler.EmptyLcmBlocks() == 32);
}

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

TEST_CASE_METHOD(scheduler_test::Prepared<IndependentPoolLifecycleTest>,
                 "IndependentPoolLifecycleTest.ReusesPrefixAndEvictsIndependentPagesUnderPressure") {
    SubmitPrompt("first", 4, 1);
    const auto first_plan = PlanOnce();
    const auto* first = FindForwardBatch(first_plan);
    REQUIRE(first->request_ids == std::vector<std::string>{"first"});
    ExpectHistoryPages(*first, 9);
    const auto first_pages = first->BlockTables().at("full_attention").front();
    SendForwardDone("first", {42});
    SendFinish("first");

    SubmitPrompt("hit", 5, 1);
    const auto hit_plan = PlanOnce();
    const auto* hit = FindForwardBatch(hit_plan);
    REQUIRE(hit->request_ids == std::vector<std::string>{"hit"});
    REQUIRE(hit->extend_prefix_lens.front() > 0);
    CHECK(hit->BlockTables().at("full_attention").front().front() == first_pages.front());
    SendForwardDone("hit", {43});
    SendFinish("hit");

    auto& index = SchedulerTestAccess::Coordinator(*scheduler_).GroupPrefixIndex(kHostGroup);
    const auto& pool = SchedulerTestAccess::Pool(*scheduler_);
    const auto old_entries = index.NumEntries(pool);
    REQUIRE(old_entries > 0);
    const auto free = scheduler_->CacheGroupAvailablePages("full_attention");
    REQUIRE(free < 5);
    REQUIRE(scheduler_->EmptyLcmBlocks() > 10);

    SubmitPrompt("cold", 5, 101);
    const auto cold_plan = PlanOnce();
    const auto* cold = FindForwardBatch(cold_plan);
    REQUIRE(cold->request_ids == std::vector<std::string>{"cold"});
    CHECK(cold->extend_prefix_lens == std::vector<std::int32_t>{0});
    ExpectHistoryPages(*cold, 9);
    CHECK(index.NumEntries(pool) < old_entries);
    SendForwardDone("cold", {44});
    SendFinish("cold");
    CHECK(scheduler_->ActiveLcmBlocks() == 0);
    CHECK(scheduler_->ClearCache());
    CHECK(scheduler_->CacheGroupAvailablePages("full_attention") == 9);
    CHECK(scheduler_->EmptyLcmBlocks() == 32);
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

TEST_CASE_METHOD(scheduler_test::Prepared<IndependentPoolRetractionTest>,
                 "IndependentPoolRetractionTest.SnapshotsAndRestoresPagesAlongsideGpuState") {
    SubmitPrompt("r", 3, 1);
    bool stored = false;
    bool restored = false;
    bool decoded = false;
    for (int i = 0; i < 12 && !decoded; ++i) {
        const auto plan = PlanOnce();
        REQUIRE(plan.aborts.empty());
        if (const auto* store = FindSnapshotStore(plan)) {
            REQUIRE_FALSE(store->group_ids.empty());
            CHECK(std::ranges::find(store->group_ids.front(), kHostGroup) != store->group_ids.front().end());
            CHECK(std::ranges::find(store->group_ids.front(), kFirstStateGroup) != store->group_ids.front().end());
            CHECK(scheduler_->ActiveLcmBlocks() == 0);
            stored = true;
        }
        if (const auto* restore = FindRestore(plan)) {
            REQUIRE(stored);
            REQUIRE_FALSE(restore->group_ids.empty());
            bool history_restored = false;
            for (std::size_t j = 0; j < restore->group_ids.front().size(); ++j) {
                if (restore->group_ids.front()[j] == kHostGroup) {
                    CHECK(restore->dst_pages.front()[j] >= 1);
                    CHECK(restore->dst_pages.front()[j] <= 9);
                    history_restored = true;
                }
            }
            CHECK(history_restored);
            restored = true;
        }
        AckImageStores(plan);
        AckRestores(plan);
        if (const auto* batch = FindForwardBatch(plan); !batch->request_ids.empty()) {
            CHECK(batch->request_ids == std::vector<std::string>{"r"});
            ExpectHistoryPages(*batch, 9);
            SendForwardDone("r", {42 + i});
            decoded = restored && batch->NumExtends() == 0;
        }
    }
    REQUIRE(decoded);
    SendFinish("r");
    CHECK(scheduler_->ClearCache());
    CHECK(scheduler_->CacheGroupAvailablePages("full_attention") == 9);
}

TEST_CASE("IndependentPoolTest.RejectsMissingLivePageAndShardedOrNonFullGroups") {
    auto config = MixedConfig(0);
    CHECK_THROWS_AS(Scheduler{config}, std::invalid_argument);
    config = MixedConfig(9);
    config.cache_groups.front().shard_count = 2;
    CHECK_THROWS_AS(Scheduler{config}, std::invalid_argument);
    config.cache_groups.front().shard_count = 1;
    config.cache_groups.front().attn_kind = AttnKind::kSlidingWindow;
    CHECK_THROWS_AS(Scheduler{config}, std::invalid_argument);
}

using IndependentVictimMember = std::tuple<std::uint32_t, std::int32_t, std::int32_t, bool, bool>;

class WalkIndependentPlanner final : public DeviceEvictionPlanner {
public:
    using DeviceEvictionPlanner::DeviceEvictionPlanner;

protected:
    std::optional<std::vector<VictimCandidate>> candidatesThroughParentFit(
        std::span<const BlockPlacementDemand>, const AdmissionCandidateConstraints&) const override {
        return std::nullopt;
    }
};

class CountingIndependentPlanner final : public DeviceEvictionPlanner {
public:
    using DeviceEvictionPlanner::DeviceEvictionPlanner;
    static inline std::size_t shortcuts = 0;

protected:
    std::optional<std::vector<VictimCandidate>> candidatesThroughParentFit(
        std::span<const BlockPlacementDemand> block_demands,
        const AdmissionCandidateConstraints& constraints) const override {
        std::optional<std::vector<VictimCandidate>> through_fit =
            DeviceEvictionPlanner::candidatesThroughParentFit(block_demands, constraints);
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

TEST_CASE("IndependentPoolTest.ShadowShortfallSeparatesSharedAndL1MappedHostPools") {
    Scheduler scheduler{MixedConfig(/*l1_mapped_host_blocks=*/12)};
    CacheCoordinator& coordinator = SchedulerTestAccess::Coordinator(scheduler);
    const CacheStore& store = CacheCoordinatorTestAccess::Store(coordinator);
    BlockPool& pool = SchedulerTestAccess::Pool(scheduler);

    auto host_held = pool.AcquireBlocks(kHostGroup, 10);
    auto gpu_held = pool.AcquireBlocks(kIndexGroup, 128);  // all 32 shared LCM parents
    REQUIRE(host_held.size() == 10u);
    REQUIRE(gpu_held.size() == 128u);
    REQUIRE(pool.NumEmptyLcmBlocks() == 0);
    REQUIRE(pool.NumAvailableSlots(kHostGroup) == 2);

    auto demands = MakeZeroDemands(store);
    demands[kHostGroup].any_bucket_blocks = 5;   // needs 3 more Host blocks
    demands[kIndexGroup].any_bucket_blocks = 8;  // needs 2 shared LCM parents

    ShadowOccupancy shadow{pool, store.Groups()};
    CHECK(shadow.L1MappedHostGroupShortfall(kHostGroup, demands[kHostGroup]) == 3);
    CHECK(shadow.SharedParentShortfall(demands) == 2);
    CHECK(shadow.ParentShortfall(demands) == 5);

    // Removing a Host block reduces only the L1 mapped host shortfall.
    shadow.Remove(kHostGroup, host_held[0]->Location());
    CHECK(shadow.L1MappedHostGroupShortfall(kHostGroup, demands[kHostGroup]) == 2);
    CHECK(shadow.SharedParentShortfall(demands) == 2);
    CHECK(shadow.ParentShortfall(demands) == 4);

    // Removing 4 GPU pages in one parent empties it and reduces only the shared shortfall.
    const std::int32_t first_parent = gpu_held[0]->Location().lcm_block_id;
    std::vector<CacheBlockLocation> emptied;
    for (const CacheBlockRef& block : gpu_held) {
        if (block->Location().lcm_block_id == first_parent) {
            emptied.push_back(block->Location());
            shadow.Remove(kIndexGroup, block->Location());
        }
    }
    REQUIRE(emptied.size() == 4u);
    CHECK(shadow.L1MappedHostGroupShortfall(kHostGroup, demands[kHostGroup]) == 2);
    CHECK(shadow.SharedParentShortfall(demands) == 1);
    CHECK(shadow.ParentShortfall(demands) == 3);

    // Restoring both restores the exact initial shortfalls.
    shadow.Restore(kHostGroup, host_held[0]->Location());
    for (const CacheBlockLocation loc : emptied) {
        shadow.Restore(kIndexGroup, loc);
    }
    CHECK(shadow.L1MappedHostGroupShortfall(kHostGroup, demands[kHostGroup]) == 3);
    CHECK(shadow.SharedParentShortfall(demands) == 2);
    CHECK(shadow.ParentShortfall(demands) == 5);
}

TEST_CASE("IndependentPoolTest.SharedShortfallSkipsLargeIdleIndependentPoolAndUsesParentFit") {
    constexpr std::int32_t kTotalHostPages = 16384;
    constexpr std::int32_t kCachedHostPages = 12000;  // exceeds PreScanUntil's kMaxRetainedEntries = 8192
    Scheduler scheduler{MixedConfig(kTotalHostPages)};
    CacheCoordinator& coordinator = SchedulerTestAccess::Coordinator(scheduler);
    CacheStore& store = CacheCoordinatorTestAccess::Store(coordinator);
    BlockPool& pool = SchedulerTestAccess::Pool(scheduler);

    // Populate 12,000 old Host pages in independent Group 0, leaving 4,384 free pages.
    {
        auto host_blocks = pool.AcquireBlocks(kHostGroup, kCachedHostPages);
        REQUIRE(host_blocks.size() == static_cast<std::size_t>(kCachedHostPages));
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
        REQUIRE(gpu_blocks.size() == 128u);
        for (std::int32_t i = 0; i < 128; ++i) {
            coordinator.GroupPrefixIndex(kIndexGroup)
                .Register(pool, gpu_blocks[static_cast<std::size_t>(i)],
                          CacheKey{.group_id = kIndexGroup, .content_hash = ContentHash{"gpu_" + std::to_string(i)}},
                          /*access_epoch=*/50000 + static_cast<std::uint64_t>(i), /*logical_block_index=*/i,
                          CacheBoundaryKind::kChunk, nullptr, nullptr);
        }
    }
    REQUIRE(pool.NumEmptyLcmBlocks() == 0);
    REQUIRE(pool.NumAvailableSlots(kHostGroup) == kTotalHostPages - kCachedHostPages);

    // Demand fits easily on Host (independent_shortfall == 0) but needs 2 shared GPU parents.
    auto block_demands = MakeZeroDemands(store);
    block_demands[kHostGroup].any_bucket_blocks = 8;
    block_demands[kIndexGroup].any_bucket_blocks = 8;

    std::pmr::monotonic_buffer_resource arena;
    const CacheEvictionCandidates::LocationSet empty_locations{&arena};
    const ParentFitOutcome outcome =
        PlanParentFitEviction(store, pool, block_demands, CheckpointAging{}, empty_locations, {}, empty_locations,
                              /*expand_state_siblings=*/false);
    REQUIRE(outcome.status == ParentFitStatus::kFit);
    {
        INFO("idle Host independent pool must not be scanned");
        CHECK(outcome.eviction.block_candidates <= 16u);
    }
    CHECK(outcome.eviction.group_scans == 1u);
    REQUIRE(outcome.eviction.entries.size() == 8u);
    for (const ParentFitEviction::Entry& entry : outcome.eviction.entries) {
        {
            INFO("no Host independent page may be evicted");
            CHECK(entry.trigger.group_id != kHostGroup);
        }
        CHECK(entry.trigger.group_id == kIndexGroup);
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
    const CountingIndependentPlanner counting_evictions{store, coordinator.Evictor().GdsRanker(), CheckpointAging{},
                                                        /*evicts_segments=*/false};
    const WalkIndependentPlanner walk_evictions{store, coordinator.Evictor().GdsRanker(), CheckpointAging{},
                                                /*evicts_segments=*/false};
    const AdmissionPlanOutcome shortcut_outcome =
        planAdmissionWith(store, counting_evictions, coordinator.Prober().ProbePrefix({}), demands, std::nullopt,
                          std::nullopt, {}, {}, nullptr);
    const AdmissionPlanOutcome walk_outcome =
        planAdmissionWith(store, walk_evictions, coordinator.Prober().ProbePrefix({}), demands, std::nullopt,
                          std::nullopt, {}, {}, nullptr);
    const auto* shortcut = std::get_if<AdmissionPlan>(&shortcut_outcome);
    const auto* walk = std::get_if<AdmissionPlan>(&walk_outcome);
    REQUIRE(shortcut != nullptr);
    REQUIRE(walk != nullptr);
    CHECK(CountingIndependentPlanner::shortcuts == 1u);
    CHECK(IndependentVictimsOf(*shortcut) == IndependentVictimsOf(*walk));
    for (const VictimSet& set : shortcut->eviction.victims) {
        for (const VictimSet::Member& member : set.members) {
            CHECK(member.group_id != kHostGroup);
        }
    }

    const AdmissionOutcome admitted = coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands,
                                                        RequestProgress{}, {}, std::nullopt, std::nullopt, {}, {});
    REQUIRE(std::holds_alternative<AdmissionResult>(admitted));
    CHECK(coordinator.GroupPrefixIndex(kHostGroup).NumEntries(pool) == static_cast<std::size_t>(kCachedHostPages));
    CHECK(coordinator.GroupPrefixIndex(kIndexGroup).NumEntries(pool) < 128);
}

TEST_CASE("IndependentPoolTest.IndependentShortfallSkipsIdleSharedGroupsAndUsesParentFit") {
    constexpr std::int32_t kTotalHostPages = 64;
    Scheduler scheduler{MixedConfig(kTotalHostPages)};
    CacheCoordinator& coordinator = SchedulerTestAccess::Coordinator(scheduler);
    CacheStore& store = CacheCoordinatorTestAccess::Store(coordinator);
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
        REQUIRE(host_blocks.size() == static_cast<std::size_t>(kTotalHostPages));
        for (std::int32_t i = 0; i < kTotalHostPages; ++i) {
            host_locations.push_back(host_blocks[static_cast<std::size_t>(i)]->Location());
            coordinator.GroupPrefixIndex(kHostGroup)
                .Register(pool, host_blocks[static_cast<std::size_t>(i)],
                          CacheKey{.group_id = kHostGroup, .content_hash = ContentHash{"h_" + std::to_string(i)}},
                          /*access_epoch=*/100 + static_cast<std::uint64_t>(i), i, CacheBoundaryKind::kChunk, nullptr,
                          nullptr);
        }
    }
    REQUIRE(pool.NumEmptyLcmBlocks() > 20);
    REQUIRE(pool.NumAvailableSlots(kHostGroup) == 0);

    // Demand needs 4 Host pages (independent_shortfall == 4) and 1 shared parent (shared_shortfall == 0).
    auto block_demands = MakeZeroDemands(store);
    block_demands[kHostGroup].any_bucket_blocks = 4;
    block_demands[kIndexGroup].any_bucket_blocks = 4;

    std::pmr::monotonic_buffer_resource arena;
    const CacheEvictionCandidates::LocationSet empty_locations{&arena};
    const ParentFitOutcome outcome =
        PlanParentFitEviction(store, pool, block_demands, CheckpointAging{}, empty_locations, {}, empty_locations,
                              /*expand_state_siblings=*/false);
    REQUIRE(outcome.status == ParentFitStatus::kFit);
    {
        INFO("only independent Group 0 should be scanned");
        CHECK(outcome.eviction.group_scans == 1u);
    }
    {
        INFO("only the 4 oldest Group 0 entries should be scanned");
        CHECK(outcome.eviction.block_candidates == 4u);
    }
    REQUIRE(outcome.eviction.entries.size() == 4u);
    for (std::size_t i = 0; i < 4; ++i) {
        CHECK(outcome.eviction.entries[i].trigger.group_id == kHostGroup);
        CHECK(outcome.eviction.entries[i].trigger.location == host_locations[i]);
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
        REQUIRE(shared_reclaims.size() == 2u);
        CacheEvictionCandidates::Sort(shared_reclaims);
        const ParentFitOutcome with_reclaims =
            PlanParentFitEviction(store, pool, block_demands, CheckpointAging{}, empty_locations, shared_reclaims,
                                  shared_reclaim_locs, /*expand_state_siblings=*/false);
        REQUIRE(with_reclaims.status == ParentFitStatus::kFit);
        CHECK(with_reclaims.eviction.group_scans == 1u);
        CHECK(with_reclaims.eviction.block_candidates == 4u);
        REQUIRE(with_reclaims.eviction.entries.size() == 4u);
        for (std::size_t i = 0; i < 4; ++i) {
            CHECK(with_reclaims.eviction.entries[i].trigger.group_id == kHostGroup);
            CHECK(with_reclaims.eviction.entries[i].trigger.location == host_locations[i]);
        }
        AdmissionCandidateConstraints reclaim_constraints{&arena};
        reclaim_constraints.request_reclaim_candidates = shared_reclaims;
        for (const auto& c : shared_reclaims) {
            reclaim_constraints.request_reclaim_locations.insert(c.location);
        }
        const auto brute =
            BruteForceAllGroupsEviction(store, pool, block_demands, CheckpointAging{}, reclaim_constraints);
        REQUIRE(brute.size() == 4u);
        for (std::size_t i = 0; i < 4; ++i) {
            CHECK(brute[i].first == kHostGroup);
            CHECK(brute[i].second == host_locations[i]);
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
    const CountingIndependentPlanner counting_evictions{store, coordinator.Evictor().GdsRanker(), CheckpointAging{},
                                                        /*evicts_segments=*/false};
    const WalkIndependentPlanner walk_evictions{store, coordinator.Evictor().GdsRanker(), CheckpointAging{},
                                                /*evicts_segments=*/false};
    const AdmissionPlanOutcome shortcut_outcome =
        planAdmissionWith(store, counting_evictions, coordinator.Prober().ProbePrefix({}), demands, std::nullopt,
                          std::nullopt, {}, {}, nullptr);
    const AdmissionPlanOutcome walk_outcome =
        planAdmissionWith(store, walk_evictions, coordinator.Prober().ProbePrefix({}), demands, std::nullopt,
                          std::nullopt, {}, {}, nullptr);
    const auto* shortcut = std::get_if<AdmissionPlan>(&shortcut_outcome);
    const auto* walk = std::get_if<AdmissionPlan>(&walk_outcome);
    REQUIRE(shortcut != nullptr);
    REQUIRE(walk != nullptr);
    CHECK(CountingIndependentPlanner::shortcuts == 1u);
    CHECK(IndependentVictimsOf(*shortcut) == IndependentVictimsOf(*walk));
    REQUIRE(shortcut->eviction.victims.size() == 4u);
    for (const VictimSet& set : shortcut->eviction.victims) {
        for (const VictimSet::Member& member : set.members) {
            CHECK(member.group_id == kHostGroup);
        }
    }

    const AdmissionOutcome admitted = coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands,
                                                        RequestProgress{}, {}, std::nullopt, std::nullopt, {}, {});
    REQUIRE(std::holds_alternative<AdmissionResult>(admitted));
    CHECK(coordinator.GroupPrefixIndex(kIndexGroup).NumEntries(pool) == 16u);
    CHECK(coordinator.GroupPrefixIndex(kSwaGroup).NumEntries(pool) == 8u);
    CHECK(coordinator.GroupPrefixIndex(kFirstStateGroup).NumEntries(pool) == 2u);
    CHECK(coordinator.GroupPrefixIndex(kHostGroup).NumEntries(pool) == static_cast<std::size_t>(kTotalHostPages - 4));
}

TEST_CASE("IndependentPoolTest.JointShortfallStopsPreScanAtGroupShortfallAndMatchesWalk") {
    constexpr std::int32_t kTotalHostPages = 12000;
    constexpr std::int32_t kCachedHostPages = 11998;  // 2 free pages left
    Scheduler scheduler{MixedConfig(kTotalHostPages)};
    CacheCoordinator& coordinator = SchedulerTestAccess::Coordinator(scheduler);
    CacheStore& store = CacheCoordinatorTestAccess::Store(coordinator);
    BlockPool& pool = SchedulerTestAccess::Pool(scheduler);

    // Fill Host independent Group 0 with 11,998 old entries in distinct epochs 1..11998.
    std::vector<CacheBlockLocation> host_locations;
    host_locations.reserve(kCachedHostPages);
    {
        auto host_blocks = pool.AcquireBlocks(kHostGroup, kCachedHostPages);
        REQUIRE(host_blocks.size() == static_cast<std::size_t>(kCachedHostPages));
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
        REQUIRE(gpu_blocks.size() == 128u);
        for (std::int32_t i = 0; i < 128; ++i) {
            coordinator.GroupPrefixIndex(kIndexGroup)
                .Register(pool, gpu_blocks[static_cast<std::size_t>(i)],
                          CacheKey{.group_id = kIndexGroup, .content_hash = ContentHash{"jg_" + std::to_string(i)}},
                          /*access_epoch=*/50000 + static_cast<std::uint64_t>(i), i, CacheBoundaryKind::kChunk, nullptr,
                          nullptr);
        }
    }
    REQUIRE(pool.NumEmptyLcmBlocks() == 0);
    REQUIRE(pool.NumAvailableSlots(kHostGroup) == 2);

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
        REQUIRE(host_short == 3);
        REQUIRE(shared_short == 2);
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
        CHECK(ok);
        {
            INFO("PreScanUntil must leave Group 0 immediately once its shortfall hits 0");
            CHECK(host_entries_scanned == 3u);
        }

        // Replaying candidates after an early kNextGroup preserves exact epoch order past the 3 retained snapshots.
        std::pmr::monotonic_buffer_resource replay_arena;
        const CacheEvictionCandidates::LocationSet empty{&replay_arena};
        for (std::size_t i = 0; i < 6; ++i) {
            const auto next = candidates.Next({}, empty, empty, [](CacheBlockLocation) { return false; });
            REQUIRE(next.has_value());
            CHECK(next->group_id == kHostGroup);
            CHECK(next->location == host_locations[i]);
        }
    }

    // 2) PlanParentFitEviction scans only the tiny needed prefix of Group 0 + GPU
    //    and matches the brute-force all-groups walk + Minimize bit-for-bit.
    std::pmr::monotonic_buffer_resource arena;
    AdmissionCandidateConstraints empty_constraints{&arena};
    const ParentFitOutcome outcome =
        PlanParentFitEviction(store, pool, block_demands, CheckpointAging{}, empty_constraints.protected_locations, {},
                              empty_constraints.request_reclaim_locations, /*expand_state_siblings=*/false);
    REQUIRE(outcome.status == ParentFitStatus::kFit);
    {
        INFO("PlanParentFitEviction must stop scanning Group 0 once its shortfall is covered");
        CHECK(outcome.eviction.block_candidates <= 24u);
    }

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
    CHECK(parent_fit_victims == brute_force);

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
    const CountingIndependentPlanner counting_evictions{store, coordinator.Evictor().GdsRanker(), CheckpointAging{},
                                                        /*evicts_segments=*/false};
    const WalkIndependentPlanner walk_evictions{store, coordinator.Evictor().GdsRanker(), CheckpointAging{},
                                                /*evicts_segments=*/false};
    const AdmissionPlanOutcome shortcut_outcome =
        planAdmissionWith(store, counting_evictions, coordinator.Prober().ProbePrefix({}), demands, std::nullopt,
                          std::nullopt, {}, {}, nullptr);
    const AdmissionPlanOutcome walk_outcome =
        planAdmissionWith(store, walk_evictions, coordinator.Prober().ProbePrefix({}), demands, std::nullopt,
                          std::nullopt, {}, {}, nullptr);
    const auto* shortcut = std::get_if<AdmissionPlan>(&shortcut_outcome);
    const auto* walk = std::get_if<AdmissionPlan>(&walk_outcome);
    REQUIRE(shortcut != nullptr);
    REQUIRE(walk != nullptr);
    CHECK(CountingIndependentPlanner::shortcuts == 1u);
    CHECK(IndependentVictimsOf(*shortcut) == IndependentVictimsOf(*walk));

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
    CHECK(host_victims == 3u);
    CHECK(shared_victims > 0u);

    // 4) Impossible admission when GPU is fully protected returns kImpossible cleanly.
    CacheEvictionCandidates::LocationSet all_gpu_protected{&arena};
    coordinator.GroupPrefixIndex(kIndexGroup).ForEachEntry(pool, [&](const CacheKey&, const auto& snap) {
        all_gpu_protected.insert(snap.location);
    });
    const ParentFitOutcome impossible =
        PlanParentFitEviction(store, pool, block_demands, CheckpointAging{}, all_gpu_protected, {},
                              empty_constraints.request_reclaim_locations, /*expand_state_siblings=*/false);
    CHECK(impossible.status == ParentFitStatus::kImpossible);
}

TEST_CASE("IndependentPoolTest.RandomizedMixedPoolParentFitMatchesWalkWithStateAgingAndReclaims") {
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
                const Planner evictions{coordinator.Store(), coordinator.Evictor().GdsRanker(),
                                        coordinator.History().CheckpointAgingFor(CacheTier::kDevice),
                                        /*evicts_segments=*/false};
                return planAdmissionWith(coordinator.Store(), evictions, coordinator.Prober().ProbePrefix(probed),
                                         demands, computed, copy_in_point, /*shapes=*/{},
                                         /*planned_claim_locations=*/{}, nullptr);
            };
            const auto expect_same_plan = [&](std::optional<std::int32_t> copy_in_point) {
                const AdmissionPlanOutcome shortcut_outcome =
                    plan.template operator()<CountingIndependentPlanner>(copy_in_point);
                const AdmissionPlanOutcome walk_outcome =
                    plan.template operator()<WalkIndependentPlanner>(copy_in_point);
                const auto* shortcut = std::get_if<AdmissionPlan>(&shortcut_outcome);
                const auto* walk = std::get_if<AdmissionPlan>(&walk_outcome);
                CHECK((shortcut != nullptr) == (walk != nullptr));
                if (shortcut != nullptr && walk != nullptr) {
                    CHECK(IndependentVictimsOf(*shortcut) == IndependentVictimsOf(*walk));
                    CHECK(IndependentCopyInsOf(*shortcut) == IndependentCopyInsOf(*walk));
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
                return walk != nullptr;
            };
            const bool fits = expect_same_plan(std::nullopt);
            const auto prompt_tokens = static_cast<std::int32_t>(req.tokens.size());
            if (prompt_tokens % kPage != 0) {
                expect_same_plan(prompt_tokens);
            }
            const AdmissionOutcome outcome = coordinator.Admit(
                coordinator.Prober().ProbePrefix(probed), demands,
                first_chunk ? RequestProgress{} : RequestProgress{.num_computed_tokens = req.computed}, {},
                std::nullopt, first_chunk ? std::nullopt : std::optional<std::uint64_t>{req.access_epoch}, {}, {});
            const auto* result = std::get_if<AdmissionResult>(&outcome);
            CHECK((result != nullptr) == fits);
            if (result == nullptr) {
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
            CAPTURE(gpu_shards, step);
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
        }
        for (Req& req : active) {
            req.tables.clear();
        }
        CHECK(CountingIndependentPlanner::shortcuts > 100u);
        CHECK(shared_only_evictions > 10u);
        CHECK(independent_only_evictions > 10u);
        CHECK(joint_evictions > 10u);
    }
}

TEST_CASE("IndependentPoolTest.SegmentedLocationIndexRejectsInvalidBounds") {
    CHECK_THROWS_AS((SegmentedLocationIndex<int>{/*packing=*/0, /*parents=*/1, 0, /*first_parent=*/1}),
                    std::runtime_error);
    CHECK_THROWS_AS((SegmentedLocationIndex<int>{/*packing=*/-1, /*parents=*/1, 0, /*first_parent=*/1}),
                    std::runtime_error);
    CHECK_THROWS_AS((SegmentedLocationIndex<int>{/*packing=*/1, /*parents=*/-1, 0, /*first_parent=*/1}),
                    std::runtime_error);
    CHECK_THROWS_AS((SegmentedLocationIndex<int>{/*packing=*/1, /*parents=*/1, 0, /*first_parent=*/0}),
                    std::runtime_error);
    CHECK_THROWS_AS((SegmentedLocationIndex<int>{/*packing=*/1, /*parents=*/1, 0, /*first_parent=*/-2}),
                    std::runtime_error);
    SegmentedLocationIndex<int> empty_index{/*packing=*/4, /*parents=*/0, 0, /*first_parent=*/1};
    CHECK(empty_index.Find({1, 0}) == 0);
}

TEST_CASE("IndependentPoolTest.BlockPoolDeDisguiseWideBitmapAndCrossPoolGuards") {
    constexpr std::int32_t kSharedParents = 4;
    constexpr std::int32_t kL1MappedHostBlocks = 130;  // spans > 2 inline 64-bit bitmap words
    constexpr std::uint32_t kSharedGroup = 1;
    BlockPool pool{kSharedParents, {1, 4}};
    pool.RegisterL1MappedHostGroup(kHostGroup, kL1MappedHostBlocks);
    pool.RegisterGroup(kSharedGroup, 4, 1);

    CHECK(pool.NumLcmBlocks() == kSharedParents);
    CHECK(pool.HasL1MappedHostGroups());
    CHECK(pool.IsL1MappedHostGroup(kHostGroup));
    CHECK_FALSE(pool.IsL1MappedHostGroup(kSharedGroup));
    CHECK(pool.L1MappedHostBlockCount(kHostGroup) == kL1MappedHostBlocks);

    const BlockPool::LocationParentRange host_range = pool.LocationParents(kHostGroup);
    const BlockPool::LocationParentRange shared_range = pool.LocationParents(kSharedGroup);
    CHECK(host_range.first == kSharedParents + 1);
    CHECK(host_range.count == 1);
    CHECK(shared_range.first == 1);
    CHECK(shared_range.count == kSharedParents);
    CHECK(pool.IsL1MappedHostParent(host_range.first));
    CHECK_FALSE(pool.IsL1MappedHostParent(1));

    // Cross-pool guards must fail loudly.
    CHECK_THROWS_AS(pool.Packing(kHostGroup), std::runtime_error);
    CHECK_THROWS_AS(pool.MinimumParentOccupancy(kHostGroup), std::runtime_error);
    CHECK_THROWS_AS(pool.OccupiedLocations(host_range.first), std::runtime_error);
    CHECK_THROWS_AS(pool.RegisterGroup(kHostGroup, 1, 1), std::runtime_error);
    CHECK_THROWS_AS(pool.ResolveCacheBlockId(kSharedGroup, {host_range.first, 0}), std::runtime_error);
    CHECK_THROWS_AS(pool.ResolveCacheBlockId(kHostGroup, {1, 0}), std::runtime_error);
    CHECK_THROWS_AS(pool.AcquireBlockAt(kHostGroup, {host_range.first, 0}), std::runtime_error);

    // Wide bitmap acquire / release / recycle across 64-slot word boundaries.
    auto all_blocks = pool.AcquireBlocks(kHostGroup, kL1MappedHostBlocks);
    REQUIRE(all_blocks.size() == static_cast<std::size_t>(kL1MappedHostBlocks));
    CHECK(pool.NumAvailableSlots(kHostGroup) == 0);
    CHECK(pool.NumOccupiedSlots() == kL1MappedHostBlocks);
    CHECK(pool.NumEmptyLcmBlocks() == kSharedParents);
    for (std::int32_t s = 0; s < kL1MappedHostBlocks; ++s) {
        const CacheBlockLocation loc{host_range.first, s};
        CHECK(pool.IsOccupied(loc));
        CHECK(pool.ResolveCacheBlockId(kHostGroup, loc) == s + 1);
    }
    for (const std::int32_t released_slot : {0, 63, 64, 129}) {
        all_blocks[static_cast<std::size_t>(released_slot)].reset();
        CHECK_FALSE(pool.IsOccupied({host_range.first, released_slot}));
    }
    CHECK(pool.NumAvailableSlots(kHostGroup) == 4);
    CHECK(pool.NumOccupiedSlots() == kL1MappedHostBlocks - 4);
    auto reacquired = pool.AcquireBlocks(kHostGroup, 4);
    REQUIRE(reacquired.size() == 4u);
    CHECK(pool.NumAvailableSlots(kHostGroup) == 0);
    CHECK(pool.NumOccupiedSlots() == kL1MappedHostBlocks);
    for (const std::int32_t released_slot : {0, 63, 64, 129}) {
        CHECK(pool.IsOccupied({host_range.first, released_slot}));
    }
    reacquired.clear();
    all_blocks.clear();
    CHECK(pool.NumOccupiedSlots() == 0);
    CHECK(pool.NumAvailableSlots(kHostGroup) == kL1MappedHostBlocks);
}

TEST_CASE("IndependentPoolTest.RejectsGdsEvictionAndHostL2CacheWithL1MappedHostPool") {
    {
        auto config = MixedConfig(12);
        config.prefix_cache_evict_policy = "gds";
        CHECK_THROWS_AS(Scheduler{config}, std::invalid_argument);
    }
    {
        auto config = MixedConfig(12);
        config.disable_l2_cache = false;
        config.host_allocator.total_pages = 33;
        config.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        config = WithHostPackingFromDevice(config);
        CHECK_THROWS_AS(Scheduler{config}, std::invalid_argument);
    }
    {
        auto config = MixedConfig(12);
        config.disable_l2_cache = false;
        config.host_allocator.total_pages = 33;
        config.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteBack;
        config.evict_host_tail_checkpoints_first = true;
        config = WithHostPackingFromDevice(config);
        CHECK_THROWS_AS(Scheduler{config}, std::invalid_argument);
    }
    {
        Scheduler scheduler{MixedConfig(12)};
        CacheCoordinator& coordinator = SchedulerTestAccess::Coordinator(scheduler);
        PrefixCacheEvictionConfig gds;
        gds.policy = PrefixCacheEvictionConfig::Policy::kGds;
        CHECK_THROWS_AS(coordinator.ConfigureEviction(std::move(gds)), std::invalid_argument);
    }
}

TEST_CASE("IndependentPoolTest.PrefillWatermarkEnforcesL1MappedHostActiveRatioAndDeduplicatesPrefix") {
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
    REQUIRE_FALSE(FindForwardBatch(scheduler.NextExecutionPlan(no_watermark))->request_ids.empty());
    scheduler.Advance(ExecutionEvent{}
                          .With(forward::ExtendResult{.request_id = "seed", .tokens = {1001}})
                          .With(forward::Finish{.request_id = "seed"}));
    CHECK(coordinator.ActiveL1MappedHostBlocks(kHostGroup) == 0);

    // Admit two requests sharing the 6-block prefix + 1 unique block each = 8 distinct blocks (8/10 = 0.8 <= 0.9).
    // Without deduplication this would look like 14 > 9 blocks and falsely close the gate.
    auto req_a_tokens = shared_prefix;
    req_a_tokens.push_back(2001);
    auto req_b_tokens = shared_prefix;
    req_b_tokens.push_back(3001);
    scheduler.SubmitRequests({RequestSpec{.request_id = "a", .tokens = req_a_tokens},
                              RequestSpec{.request_id = "b", .tokens = req_b_tokens}});
    REQUIRE(FindForwardBatch(scheduler.NextExecutionPlan(no_watermark))->request_ids.size() == 2u);
    scheduler.Advance(ExecutionEvent{}
                          .With(forward::ExtendResult{.request_id = "a", .tokens = {2002}})
                          .With(forward::ExtendResult{.request_id = "b", .tokens = {3002}}));
    CHECK(coordinator.ActiveL1MappedHostBlocks(kHostGroup) == 8);

    // Waiting request sees prefill gate OPEN at 0.80 active ratio.
    scheduler.SubmitRequests(
        {RequestSpec{.request_id = "waiter", .tokens = MakeAlignedTokens(1, /*granularity=*/2, /*start=*/9000)}});
    CHECK(scheduler.ProbePrefillGate().wants_prefill);

    // Advance a and b with decode steps that allocate 2 more distinct Host blocks -> 10/10 = 1.0 > 0.9 watermark,
    // while shared LCM usage stays tiny (< 0.4).
    const Scheduler::PlanOptions decode_only{.allow_prefill = false, .apply_prefill_watermark = false};
    for (int step = 0; step < 2; ++step) {
        const auto plan = scheduler.NextExecutionPlan(decode_only);
        REQUIRE_FALSE(FindForwardBatch(plan)->request_ids.empty());
        scheduler.Advance(ExecutionEvent{}
                              .With(forward::ExtendResult{.request_id = "a", .tokens = {2010 + step}})
                              .With(forward::ExtendResult{.request_id = "b", .tokens = {3010 + step}}));
    }
    CHECK(coordinator.ActiveL1MappedHostBlocks(kHostGroup) == 10);
    CHECK(static_cast<float>(scheduler.ActiveLcmBlocks()) / static_cast<float>(scheduler.TotalLcmBlocks()) < 0.5F);
    CHECK_FALSE(scheduler.ProbePrefillGate().wants_prefill);

    // Finishing both requests drops active blocks to 0 and reopens the gate.
    scheduler.Advance(
        ExecutionEvent{}.With(forward::Finish{.request_id = "a"}).With(forward::Finish{.request_id = "b"}));
    CHECK(coordinator.ActiveL1MappedHostBlocks(kHostGroup) == 0);
    CHECK(scheduler.ProbePrefillGate().wants_prefill);
}

TEST_CASE("IndependentPoolTest.VictimRankingFollowsBottleneckPool") {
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
            CHECK(batch != nullptr);
            CHECK(std::ranges::find(batch->request_ids, spec.request_id) != batch->request_ids.end());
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
            CHECK(batch != nullptr);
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
        CHECK(store != nullptr);
        return store != nullptr ? store->request_ids.front() : std::string{};
    };

    CHECK(run_scenario(/*l1_mapped_host_short_only=*/true) == "host_heavy");
    CHECK(run_scenario(/*l1_mapped_host_short_only=*/false) == "gpu_heavy");
}

TEST_CASE("IndependentPoolTest.NoProgressAbortDetailIncludesL1MappedHostPoolSummary") {
    SchedulerConfig config = MixedConfig(/*l1_mapped_host_blocks=*/6);
    Scheduler scheduler{config};
    // Pin 4 of the 6 L1 mapped host blocks externally so a valid 3-block prompt cannot be admitted alone.
    auto pinned = SchedulerTestAccess::Pool(scheduler).AcquireBlocks(kHostGroup, 4);
    REQUIRE(pinned.size() == 4u);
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
    REQUIRE(abort.has_value());
    CHECK(abort->request_id == "blocked");
    CHECK(abort->reason == AbortReason::kNoProgress);
    {
        INFO(abort->detail);
        CHECK(abort->detail.find("l1_mapped_host full_attention=2/6") != std::string::npos);
    }
}

TEST_CASE("IndependentPoolTest.EffectiveOccupancyReflectsL1MappedHostBottleneck") {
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
    CHECK(scheduler.EffectiveActiveLcmBlocks() == 0);
    CHECK(scheduler.EffectiveEmptyLcmBlocks() == 100);

    // Admit one 14-token prompt (7 blocks of 2 tokens => 7/10 = 70% of L1 mapped host pool).
    const Scheduler::PlanOptions options{.allow_prefill = true, .apply_prefill_watermark = false};
    scheduler.SubmitRequests(
        {RequestSpec{.request_id = "r1", .tokens = MakeAlignedTokens(7, /*granularity=*/2, /*start=*/1)}});
    const auto plan = scheduler.NextExecutionPlan(options);
    const auto* batch = FindForwardBatch(plan);
    REQUIRE(batch != nullptr);
    REQUIRE(batch->request_ids == std::vector<std::string>{"r1"});

    // Shared GPU active blocks are small (<< 80), while L1 mapped host holds 7 prompt + 1 decode reserve = 8/10 (80%).
    CHECK(scheduler.ActiveLcmBlocks() < 20);
    CHECK(scheduler.EffectiveActiveLcmBlocks() == 80);
    CHECK(scheduler.TotalLcmBlocks() - scheduler.EffectiveEmptyLcmBlocks() == 80);

    // Finish the request so blocks stay published in prefix cache (0 active, 70% resident).
    scheduler.Advance(ExecutionEvent{}
                          .With(forward::ExtendResult{.request_id = "r1", .tokens = {99}})
                          .With(forward::Finish{.request_id = "r1"}));
    (void)scheduler.NextExecutionPlan(options);
    CHECK(scheduler.ActiveLcmBlocks() == 0);
    CHECK(scheduler.EffectiveActiveLcmBlocks() == 0);
    CHECK(scheduler.TotalLcmBlocks() - scheduler.EffectiveEmptyLcmBlocks() == 70);

    // Clear cache -> both effective gauges return to completely empty.
    REQUIRE(scheduler.ClearCache());
    CHECK(scheduler.EffectiveActiveLcmBlocks() == 0);
    CHECK(scheduler.EffectiveEmptyLcmBlocks() == 100);
}

TEST_CASE("IndependentPoolTest.RejectsPeerConfigWithL1MappedHostPoolOnDecodeRole") {
    SchedulerConfig config = MixedConfig(/*l1_mapped_host_blocks=*/16);
    config.role = Role::kD;
    config.peer_config = PeerConfig{};
    CHECK_THROWS_AS(config.Validate(), std::invalid_argument);
}

TEST_CASE("IndependentPoolTest.CacheStoreRejectsHostTierAndTailCheckpointPolicyWithL1MappedHostGroup") {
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
    CHECK_THROWS_AS(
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
    CHECK_THROWS_AS(coordinator.ConfigureEviction(tail_first), std::invalid_argument);
}

TEST_CASE("IndependentPoolTest.EffectiveAvailableAndAdmissionCurveReflectL1MappedHostBottleneck") {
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
    CHECK(scheduler.EffectiveAvailableLcmBlocks() == 100);

    const std::vector<std::int64_t> curve = scheduler.AdmissionCapacityCurve(/*token_step=*/2);
    REQUIRE_FALSE(curve.empty());
    for (std::size_t i = 0; i < curve.size(); ++i) {
        CHECK(curve[i] <= scheduler.TotalLcmBlocks());
        if (i > 0) {
            CHECK(curve[i] >= curve[i - 1]);
        }
    }
    // At the max single-request extent, L1 demand saturates the projected curve near TotalLcmBlocks().
    CHECK(curve.back() >= 80);

    // Admit one 14-token prompt (7 prompt + 1 decode reserve = 8/10 pinned L1 blocks -> 20% available).
    const Scheduler::PlanOptions options{.allow_prefill = true, .apply_prefill_watermark = false};
    scheduler.SubmitRequests(
        {RequestSpec{.request_id = "r1", .tokens = MakeAlignedTokens(7, /*granularity=*/2, /*start=*/1)}});
    REQUIRE(FindForwardBatch(scheduler.NextExecutionPlan(options)) != nullptr);
    CHECK(scheduler.AvailableLcmBlocks() > 80);
    CHECK(scheduler.EffectiveAvailableLcmBlocks() == 20);

    // Finish the request: its 7 published L1 blocks remain resident in prefix cache,
    // but are unpinned and evictable, so EffectiveAvailableLcmBlocks() returns to 100.
    scheduler.Advance(ExecutionEvent{}
                          .With(forward::ExtendResult{.request_id = "r1", .tokens = {99}})
                          .With(forward::Finish{.request_id = "r1"}));
    (void)scheduler.NextExecutionPlan(options);
    CHECK(scheduler.TotalLcmBlocks() - scheduler.EffectiveEmptyLcmBlocks() == 70);
    CHECK(scheduler.EffectiveAvailableLcmBlocks() == 100);
}

TEST_CASE("IndependentPoolTest.LoneRequestRecoverySkipsGpuCompactionOnL1MappedHostOnlyShortfall") {
    SchedulerConfig config = MixedConfig(/*l1_mapped_host_blocks=*/6);
    Scheduler scheduler{config};
    auto pinned = SchedulerTestAccess::Pool(scheduler).AcquireBlocks(kHostGroup, 4);
    REQUIRE(pinned.size() == 4u);
    const Scheduler::PlanOptions options{.allow_prefill = true, .apply_prefill_watermark = false};
    scheduler.SubmitRequests(
        {RequestSpec{.request_id = "blocked", .tokens = MakeAlignedTokens(2, /*granularity=*/2, /*start=*/1)}});
    (void)scheduler.NextExecutionPlan(options);
    CHECK(scheduler.GetHostCacheStats().lone_compactions == 0u);
}

TEST_CASE("IndependentPoolTest.SegmentedLocationIndexForEachParentSliceHonorsFirstParent") {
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

    CHECK(index.ForEachParentSlice(1, collect));
    CHECK(visited.empty());
    CHECK(index.ForEachParentSlice(kFirstParent + 1, collect));
    CHECK(visited.empty());

    CHECK(index.ForEachParentSlice(kFirstParent, collect));
    CHECK(visited == (std::vector<std::pair<std::int32_t, std::int32_t>>{{3, 303}, {41, 410}}));
}

TEST_CASE("IndependentPoolTest.SharedTiersTrackPinnedEntriesAndHostBoundaryPins") {
    BlockPool device(2, {1});
    BlockPool host(2, {1});
    BlockPool disk(2, {1});
    BoundaryTree tree(BoundaryTree::Config{.prefix_granularity = 8,
                                           .closed_blocks_per_page = 1,
                                           .num_state_groups = 0,
                                           .has_prefix_closed_groups = true,
                                           .has_host_tier = true,
                                           .has_disk_tier = true,
                                           .queue_dead_candidates = true,
                                           .checkpoint_retention_enabled = false},
                      /*checkpoints=*/nullptr);
    PrefixCacheIndex index(0);
    index.TrackBoundaries(tree, device, &host, &disk, /*state=*/false, /*closed=*/true);
    const CacheKey key{.group_id = 0, .content_hash = ContentHash{"page"}, .page_offset = 0};
    for (BlockPool* pool : {&device, &host, &disk}) {
        CacheBlockRef block = pool->AcquireBlock(0);
        index.Register(*pool, block, key, /*access_epoch=*/1, /*logical_block_index=*/0, CacheBoundaryKind::kChunk,
                       /*newly_cached=*/nullptr, /*session=*/nullptr);
        const auto* node = tree.Find(key.content_hash);
        REQUIRE(node != nullptr);
        CHECK(index.NumPinnedEntries(*pool) == 1);
        CHECK(node->PinnedHostEntries() == (pool == &host ? 1 : 0));

        CacheBlockRef hit = index.Find(*pool, key);
        REQUIRE(hit);
        block.reset();
        CHECK(index.NumPinnedEntries(*pool) == 1);
        CHECK(node->PinnedHostEntries() == (pool == &host ? 1 : 0));
        hit.reset();
        CHECK(node->PinnedHostEntries() == 0);
        CHECK(index.NumPinnedEntries(*pool) == 0);
    }
}

TEST_CASE("IndependentPoolTest.PrefixCacheIndexTracksPinnedEntryCountAcrossPinLifecycle") {
    BlockPool pool{/*num_lcm_blocks=*/4, {1}};
    pool.RegisterL1MappedHostGroup(kHostGroup, /*usable_blocks=*/8);
    {
        PrefixCacheIndex index(kHostGroup);
        const auto make_key = [](std::string_view name) {
            return CacheKey{.group_id = kHostGroup, .content_hash = ContentHash{name}, .page_offset = 0};
        };
        const auto pinned = [&] { return index.NumPinnedEntries(pool); };

        CHECK(pinned() == 0);

        // Registering keeps the entry pinned until the caller's ref drops.
        CacheBlockRef a = pool.AcquireBlock(kHostGroup);
        REQUIRE(a);
        index.Register(pool, a, make_key("a"), /*access_epoch=*/1, /*logical_block_index=*/0, CacheBoundaryKind::kChunk,
                       /*newly_cached=*/nullptr, /*session=*/nullptr);
        CHECK(pinned() == 1);

        // Deduplicating an already-pinned entry does not double count.
        CacheBlockRef a_dup = pool.AcquireBlock(kHostGroup);
        REQUIRE(a_dup);
        index.Register(pool, a_dup, make_key("a"), /*access_epoch=*/2, /*logical_block_index=*/0,
                       CacheBoundaryKind::kChunk,
                       /*newly_cached=*/nullptr, /*session=*/nullptr);
        CHECK(pinned() == 1);

        a.reset();
        CHECK(pinned() == 1);
        a_dup.reset();
        CHECK(pinned() == 0);

        // Find() pins an unpinned entry and decrements once released.
        {
            CacheBlockRef found = index.Find(pool, make_key("a"));
            REQUIRE(found);
            CHECK(pinned() == 1);
            CacheBlockRef found2 = index.Find(pool, make_key("a"));
            REQUIRE(found2);
            CHECK(pinned() == 1);
        }
        CHECK(pinned() == 0);

        // Relocate preserves pinned accounting across the block swap.
        CacheBlockRef b = pool.AcquireBlock(kHostGroup);
        REQUIRE(b);
        const CacheBlockLocation old_loc = b->Location();
        index.Register(pool, b, make_key("b"), /*access_epoch=*/3, /*logical_block_index=*/1, CacheBoundaryKind::kChunk,
                       /*newly_cached=*/nullptr, /*session=*/nullptr);
        CHECK(pinned() == 1);
        {
            CacheBlockRef moved = pool.AcquireBlock(kHostGroup);
            REQUIRE(moved);
            index.Relocate(pool, old_loc, moved);
            CHECK(pinned() == 1);
            b.reset();
            CHECK(pinned() == 1);
        }
        CHECK(pinned() == 0);

        // Invalidate while pinned cleanly decrements the counter without underflow on later release.
        CacheBlockRef held = index.Find(pool, make_key("b"));
        REQUIRE(held);
        CHECK(pinned() == 1);
        CHECK(index.Invalidate(pool, make_key("b")));
        CHECK(index.NumPinnedEntries(pool) == 0);
        held.reset();
        CHECK(pinned() == 0);
        index.Invalidate(pool);
    }
}

TEST_CASE("IndependentPoolTest.AdmissionOutcomeReportsSharedMappedMixedAndZeroShortfalls") {
    SchedulerConfig config = MixedConfig(/*l1_mapped_host_blocks=*/10);
    config.max_batch_size = 1;
    config.max_resident_requests = 1;
    Scheduler scheduler{config};
    CacheCoordinator& coordinator = SchedulerTestAccess::Coordinator(scheduler);
    BlockPool& pool = SchedulerTestAccess::Pool(scheduler);

    const auto make_demands = [&](std::vector<BlockTable>& tables, std::int32_t tokens, StateStep::Kind state_kind) {
        std::vector<GroupDemand> demands;
        demands.reserve(tables.size());
        for (std::size_t i = 0; i < tables.size(); ++i) {
            if (coordinator.GroupIsState(i)) {
                demands.push_back(GroupDemand{.table = &tables[i], .extent = StateStep{state_kind}});
            } else {
                demands.push_back(GroupDemand{.table = &tables[i], .extent = DenseGrowth{tokens}});
            }
        }
        return demands;
    };

    // 1) Shared-only shortfall: shared GPU parents exhausted, L1-mapped Host pool free.
    {
        std::vector<CacheBlockRef> shared_pins =
            pool.AcquireBlocks(kIndexGroup, pool.NumEmptyLcmBlocks() * pool.Packing(kIndexGroup));
        REQUIRE(pool.NumEmptyLcmBlocks() == 0);
        REQUIRE(pool.NumFreeSlots(kHostGroup) == 10);

        std::vector<BlockTable> tables(static_cast<std::size_t>(coordinator.NumGroups()));
        const auto demands = make_demands(tables, /*tokens=*/4, StateStep::Kind::kRotate);
        const AdmissionOutcome outcome = coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands,
                                                           RequestProgress{}, {}, std::nullopt, std::nullopt, {}, {});
        const auto* shortfall = std::get_if<AdmissionShortfall>(&outcome);
        REQUIRE(shortfall != nullptr);
        CHECK(shortfall->shared);
        CHECK_FALSE(shortfall->l1_mapped_host);
        CHECK_FALSE(shortfall->L1MappedHostOnly());
    }

    // 2) L1-mapped-Host-only shortfall: Host pool exhausted, shared GPU parents free.
    {
        std::vector<CacheBlockRef> host_pins = pool.AcquireBlocks(kHostGroup, 10);
        REQUIRE(pool.NumFreeSlots(kHostGroup) == 0);
        REQUIRE(pool.NumEmptyLcmBlocks() > 0);

        std::vector<BlockTable> tables(static_cast<std::size_t>(coordinator.NumGroups()));
        const auto demands = make_demands(tables, /*tokens=*/4, StateStep::Kind::kRotate);
        const AdmissionOutcome outcome = coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands,
                                                           RequestProgress{}, {}, std::nullopt, std::nullopt, {}, {});
        const auto* shortfall = std::get_if<AdmissionShortfall>(&outcome);
        REQUIRE(shortfall != nullptr);
        CHECK_FALSE(shortfall->shared);
        CHECK(shortfall->l1_mapped_host);
        CHECK(shortfall->L1MappedHostOnly());
    }

    // 3) Mixed shortfall: both shared GPU parents and L1-mapped Host blocks exhausted.
    {
        std::vector<CacheBlockRef> shared_pins =
            pool.AcquireBlocks(kIndexGroup, pool.NumEmptyLcmBlocks() * pool.Packing(kIndexGroup));
        std::vector<CacheBlockRef> host_pins = pool.AcquireBlocks(kHostGroup, 10);
        REQUIRE(pool.NumEmptyLcmBlocks() == 0);
        REQUIRE(pool.NumFreeSlots(kHostGroup) == 0);

        std::vector<BlockTable> tables(static_cast<std::size_t>(coordinator.NumGroups()));
        const auto demands = make_demands(tables, /*tokens=*/4, StateStep::Kind::kRotate);
        const AdmissionOutcome outcome = coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands,
                                                           RequestProgress{}, {}, std::nullopt, std::nullopt, {}, {});
        const auto* shortfall = std::get_if<AdmissionShortfall>(&outcome);
        REQUIRE(shortfall != nullptr);
        CHECK(shortfall->shared);
        CHECK(shortfall->l1_mapped_host);
        CHECK_FALSE(shortfall->L1MappedHostOnly());
    }

    // 4) After a failed growth reports a shared shortfall, a subsequent zero-growth
    // publication still succeeds and registers the page.
    {
        std::vector<BlockTable> tables(static_cast<std::size_t>(coordinator.NumGroups()));
        const auto initial_demands = make_demands(tables, /*tokens=*/4, StateStep::Kind::kRotate);
        const AdmissionOutcome first = coordinator.Admit(coordinator.Prober().ProbePrefix({}), initial_demands,
                                                         RequestProgress{}, {}, std::nullopt, std::nullopt, {}, {});
        const auto* admitted = std::get_if<AdmissionResult>(&first);
        REQUIRE(admitted != nullptr);

        std::vector<CacheBlockRef> shared_pins =
            pool.AcquireBlocks(kIndexGroup, pool.NumEmptyLcmBlocks() * pool.Packing(kIndexGroup));
        const auto growth_demands = make_demands(tables, /*tokens=*/16, StateStep::Kind::kRelease);
        const AdmissionOutcome failed_growth =
            coordinator.Admit(coordinator.Prober().ProbePrefix({}), growth_demands, RequestProgress{}, {}, std::nullopt,
                              admitted->access_epoch, {}, {});
        const auto* failed_shortfall = std::get_if<AdmissionShortfall>(&failed_growth);
        REQUIRE(failed_shortfall != nullptr);
        CHECK(*failed_shortfall == (AdmissionShortfall{.shared = true, .l1_mapped_host = false}));

        const std::vector<std::int32_t> tokens = MakeAlignedTokens(/*num_pages=*/2, /*granularity=*/2, /*start=*/1);
        const std::vector<std::string> hashes = scheduler.PrefixHashesForTokens(tokens);
        const auto publish_only = make_demands(tables, /*tokens=*/0, StateStep::Kind::kKeep);
        const RequestProgress publish_progress{
            .completed_pages = CompletedPages{.tokens = tokens,
                                              .prefix_hashes = hashes,
                                              .first_new_prefix_page = 0,
                                              .publish_state = false,
                                              .boundary_kind = CacheBoundaryKind::kChunk},
            .num_computed_tokens = 4,
        };
        const AdmissionOutcome published =
            coordinator.Admit(coordinator.Prober().ProbePrefix({}), publish_only, publish_progress, {}, std::nullopt,
                              admitted->access_epoch, {}, {});
        REQUIRE(std::holds_alternative<AdmissionResult>(published));
        CHECK(coordinator.GroupPrefixIndex(kHostGroup)
                  .Contains(pool, CacheKey{.group_id = kHostGroup, .content_hash = ContentHash{hashes.front()}}));
        coordinator.Free(tables);
    }

    // 5) Non-capacity wait (resident request-pool slots full while KV capacity is ample)
    // does not trigger capacity retraction or abort.
    {
        const Scheduler::PlanOptions options{.allow_prefill = true, .apply_prefill_watermark = false};
        scheduler.SubmitRequests({
            RequestSpec{.request_id = "resident", .tokens = MakeAlignedTokens(2, 2, 100), .max_new_tokens = 4},
            RequestSpec{.request_id = "slot-wait", .tokens = MakeAlignedTokens(2, 2, 200), .max_new_tokens = 4},
        });
        const ExecutionPlan plan = scheduler.NextExecutionPlan(options);
        const ForwardBatch* batch = FindForwardBatch(plan);
        REQUIRE(batch != nullptr);
        CHECK(batch->request_ids == (std::vector<std::string>{"resident"}));
        CHECK(plan.aborts.empty());
        CHECK(plan.Operations().size() == 1u);
        CHECK(scheduler.WaitingSize() == 1u);
    }
}

}  // namespace
}  // namespace tokenspeed::test
