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
#include <limits>
#include <memory>
#include <memory_resource>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "cache/coordinator/admission_planner.h"
#include "cache/coordinator/device_eviction_planner.h"
#include "cache/coordinator/tier_eviction_planner.h"
#include "cache/prefix/prefix_hasher.h"
#include "cache_test_access.h"
#include "integration_test_helper.h"

namespace tokenspeed::test {
namespace {

constexpr std::int32_t kPage = 8;

// The walk alone: what the parent-fit shortcut must reproduce.
class WalkPlanner final : public DeviceEvictionPlanner {
public:
    using DeviceEvictionPlanner::DeviceEvictionPlanner;

protected:
    bool useDeviceSegmentOrder() const override { return false; }

    std::optional<std::vector<VictimCandidate>> candidatesThroughParentFit(
        std::span<const BlockPlacementDemand>, const AdmissionCandidateConstraints&) const override {
        return std::nullopt;
    }
};

// The planner admissions use, counting the plans the shortcut selected.
class CountingPlanner final : public DeviceEvictionPlanner {
public:
    using DeviceEvictionPlanner::DeviceEvictionPlanner;
    static inline std::size_t shortcuts = 0;

protected:
    bool useDeviceSegmentOrder() const override {
        const bool ranked = DeviceEvictionPlanner::useDeviceSegmentOrder();
        if (ranked) ++shortcuts;
        return ranked;
    }

    std::optional<std::vector<VictimCandidate>> candidatesThroughParentFit(
        std::span<const BlockPlacementDemand> block_demands,
        const AdmissionCandidateConstraints& constraints) const override {
        std::optional<std::vector<VictimCandidate>> through_fit =
            DeviceEvictionPlanner::candidatesThroughParentFit(block_demands, constraints);
        shortcuts += through_fit.has_value() ? 1 : 0;
        return through_fit;
    }
};

TEST_CASE("DeviceEvictionPlannerTest.RejectsInt64MaxDemandWithoutRoundingOverflow") {
    BlockPool pool(2, {4});
    const std::array specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 4, .block_granularity = kPage}};
    auto cache = MakeCoordinator(specs, kPage, pool, false, nullptr, nullptr, nullptr, false, false, 0);
    const DeviceEvictionPlanner planner{cache.Store(), cache.Evictor().GdsRanker(), CheckpointAging{},
                                        /*evicts_segments=*/false};
    std::array<BlockPlacementDemand, 1> demand{};
    demand[0].any_bucket_blocks = std::numeric_limits<std::int64_t>::max();
    CHECK_FALSE(planner.CouldFitAfterEviction(demand, [](std::size_t) { return 0; }, nullptr));
}

TEST_CASE("EvictionWatermarkTest.FractionAppliesToTheRemainingDeficitAndHonorsPins") {
    BlockPool pool(40, {1});
    const std::array specs{CacheGroupSpec{.attn_kind = AttnKind::kFull, .block_granularity = kPage}};
    auto cache = MakeCoordinator(specs, kPage, pool, false, nullptr, nullptr, nullptr, false, false, 0);
    const std::array<std::int64_t, 1> reference{40};
    CHECK_THROWS_AS(cache.ConfigureEvictionWatermark(reference, 1.0, 0.5), std::runtime_error);
    CHECK_THROWS_AS(cache.ConfigureEvictionWatermark(reference, 0.9, 0.0), std::runtime_error);
    auto blocks = pool.AcquireBlocks(0, 40);
    for (int i = 0; i < 40; ++i) {
        cache.CacheDeviceBlock(blocks[i], {.group_id = 0, .content_hash = ContentHash{std::to_string(i)}}, 0,
                               CacheBoundaryKind::kChunk, i + 1);
    }
    cache.ConfigureEvictionWatermark(reference, 0.9, 0.5);
    cache.ReclaimDeviceCapacity();
    CHECK(pool.NumEmptyLcmBlocks() == 0);
    blocks.resize(1);
    for (const int expected : {2, 3, 4, 4}) {
        cache.ReclaimDeviceCapacity();
        CHECK(pool.NumEmptyLcmBlocks() == expected);
    }
    CHECK(cache.DeviceEvictions().watermark.blocks == 4u);
    CHECK(cache.GroupPrefixIndex(0).Contains(pool, {.group_id = 0, .content_hash = ContentHash{"0"}}));
    CHECK_FALSE(cache.GroupPrefixIndex(0).Contains(pool, {.group_id = 0, .content_hash = ContentHash{"1"}}));
}

TEST_CASE("EvictionWatermarkTest.ReclaimsOnlyAvailableCapacityWhenTheTargetIsUnreachable") {
    BlockPool pool(10, {1});
    const std::array specs{CacheGroupSpec{.attn_kind = AttnKind::kFull, .block_granularity = kPage}};
    auto cache = MakeCoordinator(specs, kPage, pool, false, nullptr, nullptr, nullptr, false, false, 0);
    auto live = pool.AcquireBlocks(0, 9);
    auto victim = pool.AcquireBlock(0);
    cache.CacheDeviceBlock(victim, {.group_id = 0, .content_hash = ContentHash{"cached"}}, 0, CacheBoundaryKind::kChunk,
                           1);
    victim.reset();
    cache.ReclaimDeviceCapacity();
    CHECK(pool.NumEmptyLcmBlocks() == 0);
    cache.ConfigureEvictionWatermark(std::array<std::int64_t, 1>{10}, 0.6, 0.5);
    cache.ReclaimDeviceCapacity();
    CHECK(pool.NumEmptyLcmBlocks() == 1);
    CHECK(cache.DeviceEvictions().watermark.blocks == 1u);
}

TEST_CASE("EvictionWatermarkTest.SharedParentsAndGroupHolesFundTheSameReserve") {
    BlockPool pool(8, {4, 2});
    const std::array specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull,
                       .cache_blocks_per_lcm_block = 4,
                       .block_granularity = kPage,
                       .shard_count = 2},
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = kPage}};
    auto cache = MakeCoordinator(specs, kPage, pool, false, nullptr, nullptr, nullptr, false, false, 0);
    // Both groups need one parent's worth. Two holes together with the
    // one shared empty parent cannot satisfy both groups yet.
    auto filled = pool.AcquireBlocks(0, 26);
    for (int i = 0; i < 26; ++i) {
        cache.CacheDeviceBlock(filled[i], {.group_id = 0, .content_hash = ContentHash{std::to_string(i)}}, 0,
                               CacheBoundaryKind::kChunk, i + 1);
    }
    filled.clear();
    REQUIRE(pool.NumEmptyLcmBlocks() == 1);
    REQUIRE(pool.NumFreeSlots(0) == 2);
    cache.ConfigureEvictionWatermark(std::array<std::int64_t, 2>{4, 2}, 0.75, 1.0);
    cache.ReclaimDeviceCapacity();
    CHECK(pool.NumEmptyLcmBlocks() == 1);
    CHECK(pool.NumFreeSlots(0) == 4);
    cache.ReclaimDeviceCapacity();
    CHECK(cache.DeviceEvictions().watermark.blocks == 2u);
}

class EvictionWatermarkSchedulerTest : public SchedulerTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        auto config = SchedulerTestSuite::MakeConfig();
        config.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteBack;
        config.device_allocator.total_pages = config.cache_groups[0].total_pages = 21;
        config.kv_cache_proactive_eviction_watermark = 0.9;
        config.kv_cache_proactive_eviction_fraction = 1.0;
        return config;
    }

    void FillDeviceCache() {
        auto& cache = SchedulerTestAccess::Coordinator(*scheduler_);
        auto& pool = SchedulerTestAccess::Pool(*scheduler_);
        for (int i = 0; i < 18; ++i) {
            auto block = pool.AcquireBlock(0);
            cache.CacheDeviceBlock(block, {.group_id = 0, .content_hash = ContentHash{std::to_string(i)}}, 0,
                                   CacheBoundaryKind::kChunk, i + 1);
        }
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<EvictionWatermarkSchedulerTest>,
                 "EvictionWatermarkSchedulerTest.RejectsAnIncompletePair") {
    auto config = Config();
    config.kv_cache_proactive_eviction_fraction.reset();
    CHECK_THROWS_AS(config.Validate(), std::invalid_argument);
    config.kv_cache_proactive_eviction_watermark.reset();
    CHECK_NOTHROW(config.Validate());
    config.kv_cache_proactive_eviction_fraction = 0.5;
    CHECK_THROWS_AS(config.Validate(), std::invalid_argument);
}

TEST_CASE_METHOD(scheduler_test::Prepared<EvictionWatermarkSchedulerTest>,
                 "EvictionWatermarkSchedulerTest.RequiresPrefixCachingAndValidRatios") {
    auto config = Config();
    config.disable_prefix_cache = true;
    CHECK_THROWS_AS(config.Validate(), std::invalid_argument);
    config.disable_prefix_cache = false;
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    for (double watermark : {0.0, 1.0, nan}) {
        config.kv_cache_proactive_eviction_watermark = watermark;
        CHECK_THROWS_AS(config.Validate(), std::invalid_argument);
    }
    config.kv_cache_proactive_eviction_watermark = 0.9;
    for (double fraction : {0.0, 1.1, nan}) {
        config.kv_cache_proactive_eviction_fraction = fraction;
        CHECK_THROWS_AS(config.Validate(), std::invalid_argument);
    }
    config.kv_cache_proactive_eviction_fraction = 1.0;
    CHECK_NOTHROW(config.Validate());
}

TEST_CASE_METHOD(scheduler_test::Prepared<EvictionWatermarkSchedulerTest>,
                 "EvictionWatermarkSchedulerTest.ReclaimsAfterAdmissionAndDrainsInTheSamePlan") {
    FillDeviceCache();
    auto& cache = SchedulerTestAccess::Coordinator(*scheduler_);
    auto& pool = SchedulerTestAccess::Pool(*scheduler_);
    Submit(MakeRequestSpec("new", 1));
    auto plan = PlanOnce();
    REQUIRE(FindForwardBatch(plan) != nullptr);
    CHECK(cache.DeviceEvictions().admission.blocks == 0u);
    CHECK(cache.DeviceEvictions().watermark.blocks == 2u);
    CHECK(pool.NumEmptyLcmBlocks() == 2);
    REQUIRE(ExtractCacheOpsOfKind<WriteBackBatch>(plan).size() == 1u);
    const CacheKey first{.group_id = 0, .content_hash = ContentHash{"0"}};
    CHECK_FALSE(cache.GroupPrefixIndex(0).Contains(*cache.Store().HostPool(), first));
    AckWriteBacks(plan);
    CHECK(cache.GroupPrefixIndex(0).Contains(*cache.Store().HostPool(), first));
    SendForwardDone("new", {1});
    SendFinish("new");
}

TEST_CASE("EvictionWatermarkTest.RecordsBlockingPinsOnBothSuccessfulAndFailedPlans") {
    for (const bool spare : {false, true}) {
        INFO(spare);
        BlockPool device(3, {1});
        BlockPool host(3, {1});
        const std::array specs{CacheGroupSpec{.attn_kind = AttnKind::kFull, .block_granularity = kPage}};
        auto cache = MakeCoordinator(specs, kPage, device, false, &host, nullptr, nullptr, false, true, 0);
        auto& tree = cache.Store().Boundaries();
        const std::vector<std::string> hashes{"parent", "leaf"};
        const auto publication =
            tree.LinkPublication(CompletedPages{.prefix_hashes = hashes, .first_new_prefix_page = 0});
        auto parent = device.AcquireBlock(0);
        auto leaf = device.AcquireBlock(0);
        auto other = device.AcquireBlock(0);
        cache.CacheDeviceBlock(parent, {.group_id = 0, .content_hash = ContentHash{"parent"}}, 0,
                               CacheBoundaryKind::kChunk, 1);
        cache.CacheDeviceBlock(leaf, {.group_id = 0, .content_hash = ContentHash{"leaf"}}, 1, CacheBoundaryKind::kChunk,
                               2);
        parent.reset();
        // The parent passes the capacity bound, but its pinned leaf blocks
        // the whole segment. Only the unrelated block can fund the reserve.
        if (spare) {
            cache.CacheDeviceBlock(other, {.group_id = 0, .content_hash = ContentHash{"other"}}, 0,
                                   CacheBoundaryKind::kChunk, 3);
            other.reset();
        }
        cache.ConfigureEvictionWatermark(std::array<std::int64_t, 1>{1}, 0.75, 1.0);
        cache.ReclaimDeviceCapacity();
        CHECK(cache.DeviceEvictions().watermark.blocks == (spare ? 1u : 0u));
        CHECK(tree.IsDeviceSubtreePinned(tree.Find(ContentHash{"parent"})));
        leaf.reset();
        CHECK_FALSE(tree.IsDeviceSubtreePinned(tree.Find(ContentHash{"parent"})));
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<EvictionWatermarkSchedulerTest>,
                 "EvictionWatermarkSchedulerTest.ReclaimsDuringRemotePrefillOnDecodeRank") {
    config_.role = Role::kD;
    config_.cache_groups[0].transfer_policy = CacheTransferPolicy::FullSuffix;
    scheduler_ = std::make_unique<Scheduler>(config_);
    FillDeviceCache();
    Submit(MakeRequestSpec("remote", 1));
    scheduler_->Advance(ExecutionEvent{}.With(pd::BootstrappedEvent{"remote"}));
    const auto plan = PlanOnce();
    REQUIRE(plan.remote_prefill);
    CHECK(scheduler_->GetHostCacheStats().device_evictions.watermark.blocks > 0u);
    CHECK(ExtractCacheOpsOfKind<WriteBackBatch>(plan).size() == 1u);
    AckWriteBacks(plan);
    scheduler_->Advance(ExecutionEvent{}.With(pd::RemotePrefillDoneEvent{"remote", 42}));
    SendFinish("remote");
}

TEST_CASE_METHOD(scheduler_test::Prepared<EvictionWatermarkSchedulerTest>,
                 "EvictionWatermarkSchedulerTest.SupersededBlockIsReclaimedWithoutAHostWrite") {
    auto& cache = SchedulerTestAccess::Coordinator(*scheduler_);
    auto& pool = SchedulerTestAccess::Pool(*scheduler_);
    const auto live = pool.AcquireBlocks(0, 17);
    auto block = pool.AcquireBlock(0);
    const CacheKey key{.group_id = 0, .content_hash = ContentHash{"superseded"}};
    cache.CacheDeviceBlock(block, key, 0, CacheBoundaryKind::kChunk, CacheStore::kSupersededAccessEpoch);
    block.reset();
    Submit(MakeRequestSpec("new", 1));
    const auto plan = PlanOnce();
    REQUIRE(FindForwardBatch(plan) != nullptr);
    CHECK(cache.DeviceEvictions().admission.blocks == 0u);
    CHECK(cache.DeviceEvictions().request_reclaim.blocks == 1u);
    CHECK_FALSE(cache.GroupPrefixIndex(0).Contains(pool, key));
    CHECK(ExtractCacheOpsOfKind<WriteBackBatch>(plan).empty());
    SendForwardDone("new", {1});
    SendFinish("new");
}

TEST_CASE_METHOD(scheduler_test::Prepared<EvictionWatermarkSchedulerTest>,
                 "EvictionWatermarkSchedulerTest.PublicationsPinTheirDeviceSourcesBeforeReclamation") {
    for (const bool shared : {false, true}) {
        INFO(shared);
        config_.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        if (shared) {
            config_.max_retracted_requests = 0;
            config_.snapshot_allocator.total_pages = 1;
            config_.shared_l2_config = SharedL2Config{.max_writes_in_flight = 1, .max_keys_per_write = 1};
        }
        scheduler_ = std::make_unique<Scheduler>(config_);
        FillDeviceCache();
        auto& cache = SchedulerTestAccess::Coordinator(*scheduler_);
        // A released publication queues only a key. It is also the oldest victim.
        const CacheKey key{.group_id = 0, .content_hash = ContentHash{"0"}};
        cache.Host().QueueStore(key);
        Submit(MakeRequestSpec("new", 1));
        if (shared) {
            std::vector<SharedL2Answer> answers;
            for (const auto& lookup : scheduler_->StartSharedL2Lookups()) {
                answers.push_back(SharedL2Answer{.request_id = lookup.request_id});
            }
            scheduler_->ApplySharedL2Answers(answers);
        }
        const auto plan = PlanOnce();
        CHECK(cache.DeviceEvictions().watermark.blocks > 0u);
        CHECK(cache.GroupPrefixIndex(0).Contains(SchedulerTestAccess::Pool(*scheduler_), key));
        if (shared) {
            const auto operations = ExtractCacheOpsOfKind<SharedL2Operation>(plan);
            REQUIRE(operations.size() == 1u);
            const auto& write = std::get<SharedL2WriteOperation>(std::get<SharedL2Operation>(operations.front()));
            CHECK(write.keys == std::vector<CacheKey>{key});
            scheduler_->Advance(ExecutionEvent{}.With(cache::SharedL2WriteDone{.op_id = write.op_id}));
        } else {
            AckWriteBacks(plan);
            CHECK(cache.Host().ContainsHostCachedBlock(key));
        }
        SendForwardDone("new", {1});
        SendFinish("new");
    }
}

TEST_CASE("DeviceSegmentAdmissionTest.AllPinnedPoolRejectsBeforeScanningAndRetriesAfterRelease") {
    BlockPool device(1, {1});
    BlockPool host(1, {1});
    const std::array specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPage}};
    auto cache = MakeCoordinator(specs, kPage, device, /*enable_l3_storage=*/false, &host,
                                 /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                 /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true,
                                 /*checkpoint_retention_requests=*/0);
    REQUIRE(cache.Store().Boundaries().RanksDeviceSegments());
    auto pin = device.AcquireBlock(0);
    REQUIRE(pin);
    const CacheKey key{.group_id = 0, .content_hash = ContentHash{"held"}, .page_offset = 0};
    cache.CacheDeviceBlock(pin, key, /*logical_block_index=*/0, CacheBoundaryKind::kChunk, /*access_epoch=*/1);
    std::vector<BlockTable> tables(1);

    // The capacity bound rejects the request before the scan can record a pin.
    const AdmissionOutcome rejected = AdmitOutcomeForTest(cache, tables, kPage);
    const auto* shortfall = std::get_if<AdmissionShortfall>(&rejected);
    REQUIRE(shortfall != nullptr);
    const auto& tree = cache.Store().Boundaries();
    CHECK_FALSE(tree.IsDeviceSubtreePinned(tree.Find(key.content_hash)));
    CHECK(shortfall->shared);
    CHECK_FALSE(shortfall->l1_mapped_host);
    CHECK(tables[0].NumBlocks() == 0);

    pin.reset();
    const AdmissionOutcome admitted = AdmitOutcomeForTest(cache, tables, kPage);
    REQUIRE(std::holds_alternative<AdmissionResult>(admitted));
    cache.Free(tables);
}

TEST_CASE("DeviceSegmentAdmissionTest.IneligibleWriteBackLayoutsStillEvictThroughTheBlockWalk") {
    const auto check = [](int page, const std::vector<CacheGroupSpec>& specs) {
        const auto parents = static_cast<std::int32_t>(specs.size());
        const std::vector<std::int32_t> packing(specs.size(), 1);
        BlockPool device(parents, packing);
        BlockPool host(parents, packing);
        auto cache = MakeCoordinator(specs, page, device, false, &host, nullptr, nullptr, false, true, 0);
        REQUIRE_FALSE(cache.Store().Boundaries().RanksDeviceSegments());
        const CacheKey key{.group_id = 0, .content_hash = ContentHash{"old"}};
        auto block = device.AcquireBlock(0);
        cache.CacheDeviceBlock(block, key, 0, CacheBoundaryKind::kChunk, 1);
        // A cold request needs one parent per group, including the cached one.
        std::vector<BlockTable> tables(specs.size());
        // On an unranked layout the walk discovers the pin and sets it aside.
        const auto& index = cache.GroupPrefixIndex(0);
        REQUIRE(index.PotentiallyEvictableEntries(device) == 1u);
        REQUIRE_FALSE(AdmitForTest(cache, tables, 1));
        CHECK(index.PotentiallyEvictableEntries(device) == 0u);
        block.reset();
        CHECK(index.PotentiallyEvictableEntries(device) == 1u);
        REQUIRE(AdmitForTest(cache, tables, 1));
        CHECK_FALSE(index.Contains(device, key));
        cache.Free(tables);
    };
    const CacheGroupSpec full{.attn_kind = AttnKind::kFull, .block_granularity = kPage};
    check(33, {CacheGroupSpec{.attn_kind = AttnKind::kFull, .block_granularity = 1}});
    check(kPage, {full, CacheGroupSpec{.attn_kind = AttnKind::kState}});
    for (const int sink : {0, 1}) {
        INFO(sink);
        check(kPage, {full, CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                                           .sliding_window = kPage,
                                           .sink_tokens = sink,
                                           .block_granularity = kPage}});
    }
}

class PinnedDeviceSubtreeTest : public SchedulerTestSuite {
    SchedulerConfig MakeConfig() override {
        auto config = SchedulerTestSuite::MakeConfig();
        config.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteBack;
        config.device_allocator.total_pages = config.cache_groups[0].total_pages = 3;
        return config;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<PinnedDeviceSubtreeTest>,
                 "PinnedDeviceSubtreeTest.PlanningReportsPinsWithoutUpdatingTheTree") {
    auto& cache = SchedulerTestAccess::Coordinator(*scheduler_);
    auto& device = SchedulerTestAccess::Pool(*scheduler_);
    const auto& tree = cache.Store().Boundaries();
    const CacheKey held{.group_id = 0, .content_hash = ContentHash{"held"}};
    auto pin = device.AcquireBlock(0);
    auto other = device.AcquireBlock(0);
    cache.CacheDeviceBlock(pin, held, 0, CacheBoundaryKind::kChunk, 1);
    cache.CacheDeviceBlock(other, {.group_id = 0, .content_hash = ContentHash{"other"}}, 0, CacheBoundaryKind::kChunk,
                           2);
    other.reset();
    std::vector<BlockTable> tables(1);
    const std::array demands{GroupDemand{.table = &tables[0], .extent = DenseGrowth{PrefixGranularity()}}};
    const auto prefix = cache.Prober().ProbePrefix({});
    const AdmissionPlanner planner{cache.Store(), demands, std::nullopt, std::nullopt, prefix, {}, {}, nullptr};
    const DeviceEvictionPlanner evictions{cache.Store(), cache.Evictor().GdsRanker(), CheckpointAging{},
                                          /*evicts_segments=*/true};
    std::pmr::monotonic_buffer_resource resource;
    const auto attempt = planner.Plan(evictions, &resource);
    REQUIRE(attempt.decisions);
    REQUIRE(attempt.discovered_pins.size() == 1u);
    CHECK(attempt.discovered_pins.front().node == tree.Find(held.content_hash));
    CHECK_FALSE(tree.IsDeviceSubtreePinned(tree.Find(held.content_hash)));

    REQUIRE(AdmitForTest(cache, tables, PrefixGranularity()));
    CHECK(tree.IsDeviceSubtreePinned(tree.Find(held.content_hash)));
    cache.Free(tables);
}

TEST_CASE_METHOD(scheduler_test::Prepared<PinnedDeviceSubtreeTest>,
                 "PinnedDeviceSubtreeTest.AReleasedDescendantUnblocksItsAncestorsAcrossPlans") {
    auto& cache = SchedulerTestAccess::Coordinator(*scheduler_);
    auto& device = SchedulerTestAccess::Pool(*scheduler_);
    auto& tree = cache.Store().Boundaries();
    const std::vector<std::string> hashes{"parent", "leaf"};
    const auto publication = tree.LinkPublication(CompletedPages{.prefix_hashes = hashes, .first_new_prefix_page = 0});
    auto parent = device.AcquireBlock(0);
    auto leaf = device.AcquireBlock(0);
    cache.CacheDeviceBlock(parent, {.group_id = 0, .content_hash = ContentHash{"parent"}}, 0, CacheBoundaryKind::kChunk,
                           1);
    cache.CacheDeviceBlock(leaf, {.group_id = 0, .content_hash = ContentHash{"leaf"}}, 1, CacheBoundaryKind::kChunk, 2);
    parent.reset();
    std::vector<BlockTable> tables(1);
    REQUIRE_FALSE(AdmitForTest(cache, tables, PrefixGranularity()));
    PlanOnce();
    CHECK(tree.IsDeviceSubtreePinned(tree.Find(ContentHash{"parent"})));
    REQUIRE_FALSE(AdmitForTest(cache, tables, PrefixGranularity()));
    leaf.reset();
    PlanOnce();
    CHECK_FALSE(tree.IsDeviceSubtreePinned(tree.Find(ContentHash{"parent"})));
    REQUIRE(std::holds_alternative<AdmissionResult>(AdmitOutcomeForTest(cache, tables, PrefixGranularity())));
    cache.Free(tables);
}

TEST_CASE("DeviceSegmentAdmissionTest.RemovingAnIntermediateMemberBreaksOnlyItsPinnedPath") {
    BlockPool device(4, {1});
    BlockPool host(4, {1});
    const std::array specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPage}};
    auto cache = MakeCoordinator(specs, kPage, device, false, &host, nullptr, nullptr, false, true, 0);
    auto& tree = cache.Store().Boundaries();
    const std::vector<std::string> hashes{"root", "middle", "leaf"};
    const auto publication = tree.LinkPublication(CompletedPages{.prefix_hashes = hashes, .first_new_prefix_page = 0});
    auto blocks = device.AcquireBlocks(0, 4);
    for (int i = 0; i < 4; ++i) {
        const CacheKey key{.group_id = 0, .content_hash = ContentHash{i == 3 ? "other" : hashes[i]}};
        cache.CacheDeviceBlock(blocks[i], key, i == 3 ? 0 : i, CacheBoundaryKind::kChunk, 1);
    }
    blocks[0].reset();
    blocks[1].reset();
    std::vector<BlockTable> tables(1);
    REQUIRE_FALSE(AdmitForTest(cache, tables, kPage));
    REQUIRE(tree.IsDeviceSubtreePinned(tree.Find(ContentHash{"root"})));
    REQUIRE(cache.GroupPrefixIndex(0).Invalidate(device, {.group_id = 0, .content_hash = ContentHash{"middle"}}));
    CHECK_FALSE(tree.IsDeviceSubtreePinned(tree.Find(ContentHash{"root"})));
    CHECK(tree.IsDeviceSubtreePinned(tree.Find(ContentHash{"leaf"})));
    CHECK(tree.IsDeviceSubtreePinned(tree.Find(ContentHash{"other"})));
    REQUIRE(AdmitForTest(cache, tables, 2 * kPage));
    cache.Free(tables);
}

TEST_CASE("DeviceSegmentAdmissionTest.ARemainingPinnedBranchRestoresTheSharedAncestorPin") {
    for (const bool remove_released : {false, true}) {
        INFO(remove_released);
        BlockPool device(4, {1});
        BlockPool host(4, {1});
        const std::array specs{
            CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPage}};
        auto cache = MakeCoordinator(specs, kPage, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true,
                                     /*checkpoint_retention_requests=*/0);
        auto& tree = cache.Store().Boundaries();
        const std::vector<std::string> left{"root", "a"};
        const std::vector<std::string> right{"root", "b", "tip"};
        const auto first = tree.LinkPublication(CompletedPages{.prefix_hashes = left, .first_new_prefix_page = 0});
        const auto second = tree.LinkPublication(CompletedPages{.prefix_hashes = right, .first_new_prefix_page = 1});
        const auto add = [&](const std::string& hash, int position, std::uint64_t epoch) {
            auto block = device.AcquireBlock(0);
            cache.CacheDeviceBlock(block, {.group_id = 0, .content_hash = ContentHash{hash}}, position,
                                   CacheBoundaryKind::kChunk, epoch);
            return block;
        };
        // The first branch pins the root. Only the second branch stays pinned on retry.
        add("root", 0, 3);
        auto a = add("a", 1, 1);
        add("b", 1, 2);
        auto tip = add("tip", 2, 2);
        std::vector<BlockTable> tables(1);
        REQUIRE_FALSE(AdmitForTest(cache, tables, 2 * kPage));
        const auto* root = tree.Find(ContentHash{"root"});
        REQUIRE(tree.IsDeviceSubtreePinned(root));
        a.reset();
        if (remove_released) {
            REQUIRE(cache.GroupPrefixIndex(0).Invalidate(device, {.group_id = 0, .content_hash = ContentHash{"a"}}));
        }
        CHECK_FALSE(tree.IsDeviceSubtreePinned(root));
        REQUIRE(tree.IsDeviceSubtreePinned(tree.Find(ContentHash{"b"})));
        REQUIRE_FALSE(AdmitForTest(cache, tables, 2 * kPage));
        CHECK(tree.IsDeviceSubtreePinned(root));
        tip.reset();
        CHECK_FALSE(tree.IsDeviceSubtreePinned(root));
        REQUIRE(AdmitForTest(cache, tables, 2 * kPage));
        cache.Free(tables);
    }
}

TEST_CASE("DeviceSegmentAdmissionTest.AProtectedHitIsLocalToOneProbe") {
    BlockPool device(1, {1});
    BlockPool host(1, {1});
    const std::array specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPage}};
    auto cache = MakeCoordinator(specs, kPage, device, false, &host, nullptr, nullptr, false, true, 0);
    const std::vector<std::string> hashes{"shared"};
    auto block = device.AcquireBlock(0);
    cache.CacheDeviceBlock(block, {.group_id = 0, .content_hash = ContentHash{"shared"}}, 0, CacheBoundaryKind::kChunk,
                           1);
    block.reset();
    std::vector<BlockTable> tables(1);
    auto probe = cache.Prober().ProbePrefix(hashes);
    REQUIRE(probe.device.num_common_tokens == kPage);
    const bool admitted =
        AdmitForTest(cache, tables, std::move(probe), GroupDemand{.extent = DenseGrowth{kPage}}).has_value();
    CHECK_FALSE(admitted);
    REQUIRE(AdmitForTest(cache, tables, kPage));
    cache.Free(tables);
}

TEST_CASE("DeviceSegmentAdmissionTest.AProtectedDescendantBlocksItsPathButLeavesASiblingAvailable") {
    BlockPool device(4, {1});
    BlockPool host(4, {1});
    const std::array specs{CacheGroupSpec{.attn_kind = AttnKind::kFull, .block_granularity = kPage}};
    auto cache = MakeCoordinator(specs, kPage, device, false, &host, nullptr, nullptr, false, true, 0);
    auto& tree = cache.Store().Boundaries();
    const std::vector<std::string> branch{"root", "middle", "tip"};
    const std::vector<std::string> sibling{"root", "sibling"};
    const auto left = tree.LinkPublication(CompletedPages{.prefix_hashes = branch, .first_new_prefix_page = 0});
    const auto right = tree.LinkPublication(CompletedPages{.prefix_hashes = sibling, .first_new_prefix_page = 1});
    const auto add = [&](const std::string& hash, int position, std::uint64_t epoch) {
        auto block = device.AcquireBlock(0);
        cache.CacheDeviceBlock(block, {.group_id = 0, .content_hash = ContentHash{hash}}, position,
                               CacheBoundaryKind::kChunk, epoch);
        return block->Location();
    };
    add("root", 0, 1);
    add("middle", 1, 2);
    const auto tip = add("tip", 2, 3);
    const auto other = add("sibling", 1, 4);
    std::vector<BlockTable> tables(1);
    const std::array demands{GroupDemand{.table = &tables[0], .extent = DenseGrowth{kPage}}};
    const std::array claims{std::pair{0u, tip}};
    const auto outcome =
        planAdmission(cache.Store(), cache.Evictor().GdsRanker(), CheckpointAging{}, cache.Prober().ProbePrefix({}),
                      demands, std::nullopt, std::nullopt, {}, claims, /*evicts_segments=*/true);
    const auto* plan = std::get_if<AdmissionPlan>(&outcome);
    REQUIRE(plan != nullptr);
    REQUIRE(plan->eviction.victims.size() == 1u);
    REQUIRE(plan->eviction.victims.front().members.size() == 1u);
    CHECK(plan->eviction.victims.front().members.front().location == other);
    CHECK_FALSE(tree.IsDeviceSubtreePinned(tree.Find(ContentHash{"root"})));
    REQUIRE(AdmitForTest(cache, tables, 4 * kPage));
    cache.Free(tables);
}

TEST_CASE("DeviceSegmentAdmissionTest.RemovingPinnedEntriesDropsBorrowedBlockers") {
    BlockPool device(3, {1});
    BlockPool host(3, {1});
    const std::array specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPage}};
    auto cache = MakeCoordinator(specs, kPage, device, false, &host, nullptr, nullptr, false, true, 0);
    auto& tree = cache.Store().Boundaries();
    const std::vector<std::string> hashes{"parent", "reused"};
    const auto publication = tree.LinkPublication(CompletedPages{.prefix_hashes = hashes, .first_new_prefix_page = 0});
    auto parent = device.AcquireBlock(0);
    cache.CacheDeviceBlock(parent, {.group_id = 0, .content_hash = ContentHash{"parent"}}, 0, CacheBoundaryKind::kChunk,
                           1);
    parent.reset();
    const CacheKey key{.group_id = 0, .content_hash = ContentHash{"reused"}};
    auto pin = device.AcquireBlock(0);
    cache.CacheDeviceBlock(pin, key, 1, CacheBoundaryKind::kChunk, 1);
    std::vector<BlockTable> tables(1);
    // The unpinned parent passes the capacity bound, but its child blocks the segment.
    REQUIRE_FALSE(AdmitForTest(cache, tables, 2 * kPage));
    const auto* root = tree.Find(ContentHash{"parent"});
    REQUIRE(tree.IsDeviceSubtreePinned(root));
    // Touching the held entry changes its rank without dropping its registration.
    cache.CacheDeviceBlock(pin, key, 1, CacheBoundaryKind::kChunk, 3);
    CHECK(tree.IsDeviceSubtreePinned(tree.Find(key.content_hash)));
    REQUIRE(cache.GroupPrefixIndex(0).Invalidate(device, key));
    CHECK_FALSE(tree.IsDeviceSubtreePinned(root));
    CHECK_FALSE(tree.IsDeviceSubtreePinned(tree.Find(key.content_hash)));
    auto replacement = device.AcquireBlock(0);
    REQUIRE(replacement);
    cache.CacheDeviceBlock(replacement, key, 1, CacheBoundaryKind::kChunk, 4);
    REQUIRE_FALSE(AdmitForTest(cache, tables, kPage));
    CHECK(tree.IsDeviceSubtreePinned(root));
    CHECK(tree.IsDeviceSubtreePinned(tree.Find(key.content_hash)));
    replacement.reset();
    REQUIRE(AdmitForTest(cache, tables, kPage));
    cache.Free(tables);
}

// DeepSeek V4.1's layout in miniature: two cached full-history groups and two
// replayable windows that never cache, so a prefill needs empty parents.
SchedulerConfig FourGroupConfig(std::int32_t parents, std::int32_t shards, bool write_back) {
    SchedulerConfig config{};
    config.prefix_granularity = kPage;
    config.device_allocator.total_pages = parents + 1;
    config.host_allocator.total_pages = 1;
    config.snapshot_allocator.total_pages = 1;
    config.max_retracted_requests = 0;
    config.max_scheduled_tokens = 64;
    config.max_batch_size = 8;
    config.max_resident_requests = 8;
    config.decode_input_tokens = 1;
    config.overlap_schedule_depth = 0;
    config.disable_l2_cache = true;
    config.enable_l3_storage = false;
    config.enable_kv_cache_events = false;
    config.role = Role::kFused;
    config.disable_prefix_cache = false;
    config.prefix_replay_tokens = kPage;
    config.checkpoint_retention_requests = 0;
    const auto group = [&](const char* id, std::int32_t granularity, std::int32_t packing, std::int32_t group_shards,
                           std::optional<std::int32_t> window) {
        config.cache_groups.push_back(CacheGroupConfig{
            .group_id = id,
            .block_granularity = granularity,
            .total_pages = parents * packing + 1,
            .cache_blocks_per_lcm_block = packing,
            .attn_kind = window ? AttnKind::kSlidingWindow : AttnKind::kFull,
            .sliding_window_tokens = window,
            .replayable = window.has_value(),
            .shard_count = group_shards,
        });
    };
    group("swa", 4, 1, 1, 8);
    group("global_r2", 8, 4, shards, std::nullopt);
    group("global_r1", 4, 6, shards, std::nullopt);
    group("compressor_tail", 2, 5, 1, 2);
    if (write_back) {
        config.host_allocator.total_pages = parents + 1;
        config.disable_l2_cache = false;
        config.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteBack;
    }
    return WithHostPackingFromDevice(config);
}

using Member = std::tuple<std::uint32_t, std::int32_t, std::int32_t, bool, bool>;

std::vector<std::vector<std::pair<std::int32_t, std::int32_t>>> CopyInsOf(const AdmissionPlan& plan) {
    std::vector<std::vector<std::pair<std::int32_t, std::int32_t>>> copy_ins;
    for (const std::vector<CopyInReservation>& group : plan.copy_ins) {
        std::vector<std::pair<std::int32_t, std::int32_t>>& reservations = copy_ins.emplace_back();
        for (const CopyInReservation& reservation : group) {
            reservations.emplace_back(reservation.slot, reservation.bucket);
        }
    }
    return copy_ins;
}

std::vector<std::vector<Member>> VictimsOf(const AdmissionPlan& plan) {
    std::vector<std::vector<Member>> victims;
    for (const VictimSet& set : plan.eviction.victims) {
        std::vector<Member>& members = victims.emplace_back();
        for (const VictimSet::Member& member : set.members) {
            members.emplace_back(member.group_id, member.location.lcm_block_id, member.location.slot_index,
                                 member.in_stranded_suffix, member.is_request_reclaim);
        }
    }
    return victims;
}

TEST_CASE("DeviceSegmentAdmissionTest.PinnedChainKeepsAnInterleavedSiblingInVictimOrder") {
    BlockPool device(6, {1});
    BlockPool host(6, {1});
    const std::array specs{CacheGroupSpec{.attn_kind = AttnKind::kFull, .block_granularity = kPage}};
    auto cache = MakeCoordinator(specs, kPage, device, false, &host, nullptr, nullptr, false, true, 0);
    auto& tree = cache.Store().Boundaries();
    const std::vector<std::string> left{"root", "middle", "tip"};
    const std::vector<std::string> right{"root", "sibling", "tail"};
    const auto first = tree.LinkPublication(CompletedPages{.prefix_hashes = left, .first_new_prefix_page = 0});
    const auto second = tree.LinkPublication(CompletedPages{.prefix_hashes = right, .first_new_prefix_page = 1});
    const auto add = [&](const std::string& hash, int position, std::uint64_t epoch) {
        auto block = device.AcquireBlock(0);
        cache.CacheDeviceBlock(block, {.group_id = 0, .content_hash = ContentHash{hash}}, position,
                               CacheBoundaryKind::kChunk, epoch);
        return block;
    };
    // The pin skips middle immediately. The shared root ranks after the
    // sibling, so the scan must still remember it is blocked.
    add("root", 0, 4);
    add("middle", 1, 2);
    auto pin = add("tip", 2, 1);
    add("sibling", 1, 3);
    add("tail", 2, 6);
    add("other", 0, 5);

    BlockTable table;
    const std::array demands{GroupDemand{.table = &table, .extent = DenseGrowth{3 * kPage}}};
    const auto plan = [&]<typename Planner>() {
        const Planner evictions{cache.Store(), cache.Evictor().GdsRanker(), CheckpointAging{},
                                /*evicts_segments=*/true};
        return planAdmissionWith(cache.Store(), evictions, cache.Prober().ProbePrefix({}), demands, std::nullopt,
                                 std::nullopt, {}, {}, nullptr);
    };
    const auto expected_outcome = plan.template operator()<WalkPlanner>();
    const auto* expected = std::get_if<AdmissionPlan>(&expected_outcome);
    REQUIRE(expected != nullptr);
    for (int attempt = 0; attempt < 2; ++attempt) {
        const auto ranked_outcome = plan.template operator()<DeviceEvictionPlanner>();
        const auto* ranked = std::get_if<AdmissionPlan>(&ranked_outcome);
        REQUIRE(ranked != nullptr);
        CHECK(VictimsOf(*ranked) == VictimsOf(*expected));
    }
}

struct Request {
    std::vector<std::int32_t> tokens;
    std::vector<std::string> hashes;
    std::vector<BlockTable> tables;
    std::int32_t hit_pages{0};
    std::int32_t computed{0};
    std::uint64_t access_epoch{0};
};

class ParentFitEvictionTest : public scheduler_test::Fixture,
                              public scheduler_test::Parameter<std::tuple<std::int32_t, bool>> {
protected:
    ParentFitEvictionTest()
        : scheduler_{FourGroupConfig(/*parents=*/40, std::get<0>(GetParam()), std::get<1>(GetParam()))} {}

    CacheCoordinator& Coordinator() { return SchedulerTestAccess::Coordinator(scheduler_); }
    const BlockPool& Pool() { return SchedulerTestAccess::Pool(scheduler_); }

    // Plans one admission with the shortcut and with the walk alone, expects
    // the same plan, and commits it.
    bool Admit(Request& request, std::int32_t tokens) {
        const bool first_chunk = request.computed == 0;
        const std::span<const std::string> probed =
            first_chunk ? std::span<const std::string>{request.hashes}.first(
                              static_cast<std::size_t>(request.tokens.size() - 1) / kPage)
                        : std::span<const std::string>{};
        std::vector<GroupDemand> demands;
        for (BlockTable& table : request.tables) {
            demands.push_back(GroupDemand{.table = &table, .extent = DenseGrowth{tokens}, .reserve_tokens = 0});
        }
        const std::optional<std::int32_t> computed =
            first_chunk ? std::nullopt : std::optional<std::int32_t>{request.computed};
        // Admit plans the demands its replay window reshapes.
        const std::vector<GroupDemand> replayed =
            Coordinator().Store().ReplayedDemands(Coordinator().Prober().ProbePrefix(probed), demands);
        const auto plan = [&]<typename Planner>(std::optional<std::int32_t> copy_in_point) {
            const Planner evictions{Coordinator().Store(), Coordinator().Evictor().GdsRanker(),
                                    Coordinator().History().CheckpointAgingFor(CacheTier::kDevice),
                                    /*evicts_segments=*/std::get<1>(GetParam())};
            return planAdmissionWith(Coordinator().Store(), evictions, Coordinator().Prober().ProbePrefix(probed),
                                     replayed.empty() ? demands : replayed, computed, copy_in_point, /*shapes=*/{},
                                     /*planned_claim_locations=*/{}, nullptr);
        };
        const auto expect_same_plan = [&](std::optional<std::int32_t> copy_in_point) {
            const AdmissionPlanOutcome shortcut_outcome = plan.template operator()<CountingPlanner>(copy_in_point);
            const AdmissionPlanOutcome walk_outcome = plan.template operator()<WalkPlanner>(copy_in_point);
            const auto* shortcut = std::get_if<AdmissionPlan>(&shortcut_outcome);
            const auto* walk = std::get_if<AdmissionPlan>(&walk_outcome);
            CHECK((shortcut != nullptr) == (walk != nullptr));
            if (shortcut != nullptr && walk != nullptr) {
                CHECK(VictimsOf(*shortcut) == VictimsOf(*walk));
                CHECK(CopyInsOf(*shortcut) == CopyInsOf(*walk));
            }
            return walk != nullptr;
        };
        const bool fits = expect_same_plan(std::nullopt);
        // A prompt ending inside a page also reserves copy-in blocks, in
        // pairs whose bucket the fit chooses.
        const auto prompt_tokens = static_cast<std::int32_t>(request.tokens.size());
        if (prompt_tokens % kPage != 0) {
            expect_same_plan(prompt_tokens);
        }

        const AdmissionOutcome outcome = Coordinator().Admit(
            Coordinator().Prober().ProbePrefix(probed), demands,
            first_chunk ? RequestProgress{} : RequestProgress{.num_computed_tokens = request.computed}, {},
            std::nullopt, first_chunk ? std::nullopt : std::optional<std::uint64_t>{request.access_epoch},
            /*session_id=*/{}, /*cache_group_id=*/{});
        const auto* result = std::get_if<AdmissionResult>(&outcome);
        CHECK((result != nullptr) == fits);
        if (result == nullptr) {
            return false;
        }
        if (first_chunk) {
            request.hit_pages = result->device_prefix_tokens / kPage;
            request.computed = result->device_prefix_tokens;
            request.access_epoch = result->access_epoch;
        }
        request.computed += tokens;
        return true;
    }

    // Publishes the request's pages past its hit, then releases its blocks.
    void Finish(Request& request) {
        const std::int32_t pages = request.computed / kPage;
        if (request.hit_pages < pages) {
            CacheCompletedBlocksForTest(Coordinator(), request.tables,
                                        std::span<const std::string>{request.hashes}.first(pages), request.access_epoch,
                                        request.hit_pages, request.computed, CacheBoundaryKind::kEndpoint,
                                        /*stream_completed_to_host=*/false,
                                        /*publish_state=*/false);
        }
        request.tables.clear();
    }

    Scheduler scheduler_;
};

const auto kParentFitEvictionTestCases = scheduler_test::NumberedCases<ParentFitEvictionTest::ParamType>(
    std::array{std::tuple{1, false}, std::tuple{1, true}, std::tuple{2, false}, std::tuple{2, true}});

PARAMETERIZED_TEST_CASE(ParentFitEvictionTest, SelectsWhatTheWalkSelects, "Shards") {
    std::mt19937 random(20261118U + static_cast<std::uint32_t>(std::get<0>(GetParam())));
    std::vector<std::vector<std::int32_t>> histories;
    std::vector<Request> active;
    std::int32_t next_token = 1;
    CountingPlanner::shortcuts = 0;
    for (int step = 0; step < 20000; ++step) {
        CAPTURE(step);
        const auto pick = [&](std::size_t size) { return static_cast<std::size_t>(random() % size); };
        const std::uint32_t action = random() % 10;
        if (action < 4 && active.size() < 6) {
            // A new prompt, half of them continuing an earlier one.
            Request request;
            if (!histories.empty() && random() % 2 == 0) {
                const std::vector<std::int32_t>& base = histories[pick(histories.size())];
                request.tokens.assign(
                    base.begin(), base.begin() + static_cast<std::ptrdiff_t>((1 + pick(base.size() / kPage)) * kPage));
            }
            request.tokens.push_back(-next_token++);
            const auto length = request.tokens.size() + kPage * (1 + pick(10)) + pick(kPage);
            while (request.tokens.size() < length) {
                request.tokens.push_back(next_token++);
            }
            const TokenContainer container(request.tokens);
            request.hashes = ComputePrefixHashes(container.FullPrefixPages(kPage, false), "");
            request.tables.resize(static_cast<std::size_t>(Coordinator().NumGroups()));
            const std::int32_t chunk = kPage * (1 + static_cast<std::int32_t>(pick(4)));
            const std::int32_t hit = Coordinator()
                                         .Prober()
                                         .ProbePrefix(std::span<const std::string>{request.hashes}.first(
                                             (request.tokens.size() - 1) / kPage))
                                         .device.num_common_tokens;
            if (Admit(request, std::min<std::int32_t>(chunk, static_cast<std::int32_t>(request.tokens.size()) - hit))) {
                active.push_back(std::move(request));
            }
        } else if (action < 8 && !active.empty()) {
            // The next chunk of a request in flight, or its finish.
            const std::size_t index = pick(active.size());
            Request& request = active[index];
            const std::int32_t remaining = static_cast<std::int32_t>(request.tokens.size()) - request.computed;
            if (remaining == 0 || !Admit(request, std::min<std::int32_t>(remaining, kPage * (1 + pick(4))))) {
                if (random() % 4 != 0) {
                    Finish(request);
                    histories.push_back(request.tokens);
                }
                active.erase(active.begin() + static_cast<std::ptrdiff_t>(index));
            }
        } else {
            // Scattered evictions mix the epochs inside parents.
            std::vector<std::pair<std::uint32_t, CacheBlockLocation>> cached;
            for (std::uint32_t g = 0; g < static_cast<std::uint32_t>(Coordinator().NumGroups()); ++g) {
                Coordinator().GroupPrefixIndex(g).ForEachEntry(Pool(), [&](const CacheKey&, const auto& snapshot) {
                    if (!snapshot.pinned) cached.emplace_back(g, snapshot.location);
                });
            }
            for (int i = 0; i < 3 && !cached.empty(); ++i) {
                const auto [g, location] = cached[pick(cached.size())];
                CacheCoordinatorTestAccess::EvictCachedBlock(Coordinator(), g, location);
            }
        }
        if (std::get<1>(GetParam())) Coordinator().TakeEvictedSegments();
    }
    for (Request& request : active) {
        request.tables.clear();
    }
    // Guards against a vacuous comparison: the shortcut must have run.
    CHECK(CountingPlanner::shortcuts > 1000u);
}

// Hybrid State + packed-KV + replayable-SWA layout (in miniature) to verify
// that Device parent-fit eviction matches the full candidate walk with
// multiple State groups, checkpoint aging (StaysAged), StateStep::kRelease
// (pure-hole demand), StateStep::kRotate (reclaim + empty parent), and
// mixed-epoch packed parents.
struct HybridDeviceParam {
    std::int32_t shards;
    std::int64_t checkpoint_retention_requests;
};

SchedulerConfig HybridFiveGroupConfig(std::int32_t parents, std::int32_t host_parents, std::int32_t shards,
                                      std::int64_t checkpoint_retention_requests) {
    SchedulerConfig config{};
    config.prefix_granularity = kPage;
    config.device_allocator.total_pages = parents + 1;
    config.host_allocator.total_pages = host_parents + 1;
    config.snapshot_allocator.total_pages = 1;
    config.max_retracted_requests = 0;
    config.max_scheduled_tokens = 64;
    config.max_batch_size = 8;
    config.max_resident_requests = 8;
    config.decode_input_tokens = 1;
    config.overlap_schedule_depth = 0;
    config.disable_l2_cache = host_parents == 0;
    config.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
    config.enable_l3_storage = false;
    config.enable_kv_cache_events = false;
    config.role = Role::kFused;
    config.disable_prefix_cache = false;
    config.prefix_replay_tokens = kPage;
    config.checkpoint_retention_requests = checkpoint_retention_requests;
    config.checkpoint_retention_leaf_distance = 0;
    const auto add_history = [&](const char* id, std::int32_t granularity, std::int32_t packing,
                                 std::int32_t group_shards, std::optional<std::int32_t> window) {
        config.cache_groups.push_back(CacheGroupConfig{
            .group_id = id,
            .block_granularity = granularity,
            .total_pages = parents * packing + 1,
            .cache_blocks_per_lcm_block = packing,
            .attn_kind = window ? AttnKind::kSlidingWindow : AttnKind::kFull,
            .sliding_window_tokens = window,
            .replayable = window.has_value(),
            .shard_count = group_shards,
        });
        if (host_parents > 0) {
            config.host_group_packing.push_back(packing);
        }
    };
    const auto add_state = [&](const char* id) {
        config.cache_groups.push_back(CacheGroupConfig{
            .group_id = id,
            .block_granularity = 0,
            .total_pages = parents + 1,
            .cache_blocks_per_lcm_block = 1,
            .attn_kind = AttnKind::kState,
            .shard_count = 1,
        });
        if (host_parents > 0) {
            config.host_group_packing.push_back(1);
        }
    };
    add_history("swa", 4, 1, 1, 8);
    add_history("full", 8, 4, shards, std::nullopt);
    add_history("packed", 4, 8, shards, std::nullopt);
    add_state("state_0");
    add_state("state_1");
    return WithNoStoreHold(std::move(config));
}

class HybridParentFitEvictionTest : public scheduler_test::Fixture,
                                    public scheduler_test::Parameter<HybridDeviceParam> {
protected:
    HybridParentFitEvictionTest()
        : scheduler_{HybridFiveGroupConfig(/*parents=*/48, /*host_parents=*/0, GetParam().shards,
                                           GetParam().checkpoint_retention_requests)} {}

    CacheCoordinator& Coordinator() { return SchedulerTestAccess::Coordinator(scheduler_); }
    const BlockPool& Pool() { return SchedulerTestAccess::Pool(scheduler_); }

    bool Admit(Request& request, std::int32_t tokens, StateStep state_step) {
        const bool first_chunk = request.computed == 0;
        const std::span<const std::string> probed =
            first_chunk ? std::span<const std::string>{request.hashes}.first(
                              static_cast<std::size_t>(request.tokens.size() - 1) / kPage)
                        : std::span<const std::string>{};
        std::vector<GroupDemand> demands;
        demands.reserve(request.tables.size());
        for (std::size_t i = 0; i < request.tables.size(); ++i) {
            if (Coordinator().GroupIsState(i)) {
                demands.push_back(GroupDemand{.table = &request.tables[i], .extent = state_step, .reserve_tokens = 0});
            } else {
                demands.push_back(
                    GroupDemand{.table = &request.tables[i], .extent = DenseGrowth{tokens}, .reserve_tokens = 0});
            }
        }
        const std::optional<std::int32_t> computed =
            first_chunk ? std::nullopt : std::optional<std::int32_t>{request.computed};
        const std::vector<GroupDemand> replayed =
            Coordinator().Store().ReplayedDemands(Coordinator().Prober().ProbePrefix(probed), demands);
        const auto plan = [&]<typename Planner>(std::optional<std::int32_t> copy_in_point) {
            const Planner evictions{Coordinator().Store(), Coordinator().Evictor().GdsRanker(),
                                    Coordinator().History().CheckpointAgingFor(CacheTier::kDevice),
                                    /*evicts_segments=*/false};
            return planAdmissionWith(Coordinator().Store(), evictions, Coordinator().Prober().ProbePrefix(probed),
                                     replayed.empty() ? demands : replayed, computed, copy_in_point, /*shapes=*/{},
                                     /*planned_claim_locations=*/{}, nullptr);
        };
        const auto expect_same_plan = [&](std::optional<std::int32_t> copy_in_point) {
            const AdmissionPlanOutcome shortcut_outcome = plan.template operator()<CountingPlanner>(copy_in_point);
            const AdmissionPlanOutcome walk_outcome = plan.template operator()<WalkPlanner>(copy_in_point);
            const auto* shortcut = std::get_if<AdmissionPlan>(&shortcut_outcome);
            const auto* walk = std::get_if<AdmissionPlan>(&walk_outcome);
            CHECK((shortcut != nullptr) == (walk != nullptr));
            if (shortcut != nullptr && walk != nullptr) {
                CHECK(VictimsOf(*shortcut) == VictimsOf(*walk));
                CHECK(CopyInsOf(*shortcut) == CopyInsOf(*walk));
            }
            return walk != nullptr;
        };
        const bool fits = expect_same_plan(std::nullopt);
        const auto prompt_tokens = static_cast<std::int32_t>(request.tokens.size());
        if (prompt_tokens % kPage != 0) {
            expect_same_plan(prompt_tokens);
        }

        const AdmissionOutcome outcome = Coordinator().Admit(
            Coordinator().Prober().ProbePrefix(probed), demands,
            first_chunk ? RequestProgress{} : RequestProgress{.num_computed_tokens = request.computed}, {},
            std::nullopt, first_chunk ? std::nullopt : std::optional<std::uint64_t>{request.access_epoch},
            /*session_id=*/{}, /*cache_group_id=*/{});
        const auto* result = std::get_if<AdmissionResult>(&outcome);
        CHECK((result != nullptr) == fits);
        if (result == nullptr) {
            return false;
        }
        if (first_chunk) {
            request.hit_pages = result->device_prefix_tokens / kPage;
            request.computed = result->device_prefix_tokens;
            request.access_epoch = result->access_epoch;
        }
        request.computed += tokens;
        return true;
    }

    void Finish(Request& request, bool publish_state) {
        const std::int32_t pages = request.computed / kPage;
        if (request.hit_pages < pages) {
            const std::size_t covered_tokens = static_cast<std::size_t>(pages) * static_cast<std::size_t>(kPage);
            const RequestProgress progress{
                .completed_pages =
                    CompletedPages{
                        .tokens = std::span<const std::int32_t>{request.tokens}.first(covered_tokens),
                        .prefix_hashes = std::span<const std::string>{request.hashes}.first(pages),
                        .first_new_prefix_page = request.hit_pages,
                        .publish_state = publish_state,
                        .boundary_kind = CacheBoundaryKind::kEndpoint,
                        .stream_completed_to_host = false,
                    },
                .num_computed_tokens = request.computed,
            };
            Coordinator().CacheCompletedBlocks(request.tables, progress, request.access_epoch);
        }
        request.tables.clear();
    }

    Scheduler scheduler_;
};

const auto kHybridParentFitEvictionTestCases = scheduler_test::NumberedCases<HybridParentFitEvictionTest::ParamType>(
    std::array{HybridDeviceParam{1, 0}, HybridDeviceParam{2, 0}, HybridDeviceParam{1, 2}, HybridDeviceParam{2, 2}});

PARAMETERIZED_TEST_CASE(HybridParentFitEvictionTest, SelectsWhatTheWalkSelectsWithStateAndAging,
                        "HybridShardsAndAging") {
    const HybridDeviceParam param = GetParam();
    std::mt19937 random(20261210 +
                        static_cast<std::uint32_t>(param.shards * 100 + param.checkpoint_retention_requests));
    std::vector<std::vector<std::int32_t>> histories;
    std::vector<Request> active;
    std::int32_t next_token = 1;
    CountingPlanner::shortcuts = 0;
    std::size_t aged_device_steps = 0;
    for (int step = 0; step < 12000; ++step) {
        CAPTURE(step);
        const auto pick = [&](std::size_t size) { return static_cast<std::size_t>(random() % size); };
        const std::uint32_t action = random() % 10;
        if (action < 4 && active.size() < 6) {
            Request request;
            if (!histories.empty() && random() % 2 == 0) {
                const std::size_t recent = std::min<std::size_t>(histories.size(), 8);
                const std::vector<std::int32_t>& base = histories[histories.size() - 1 - pick(recent)];
                const std::size_t prefix_pages =
                    (random() % 2 == 0) ? (base.size() / kPage) : (1 + pick(base.size() / kPage));
                request.tokens.assign(base.begin(), base.begin() + static_cast<std::ptrdiff_t>(prefix_pages * kPage));
            }
            request.tokens.push_back(-next_token++);
            // Half page-aligned (publish full State checkpoints), half mid-page
            // (exercise copy-in pairs too).
            const std::size_t tail = (random() % 2 == 0) ? 0 : pick(kPage);
            const auto length = request.tokens.size() + kPage * (1 + pick(6)) + tail;
            while (request.tokens.size() < length) {
                request.tokens.push_back(next_token++);
            }
            if (tail == 0) {
                request.tokens.resize((request.tokens.size() / kPage) * kPage);
            }
            const TokenContainer container(request.tokens);
            request.hashes = ComputePrefixHashes(container.FullPrefixPages(kPage, false), "");
            request.tables.resize(static_cast<std::size_t>(Coordinator().NumGroups()));
            const std::int32_t chunk = kPage * (1 + static_cast<std::int32_t>(pick(3)));
            const std::int32_t hit = Coordinator()
                                         .Prober()
                                         .ProbePrefix(std::span<const std::string>{request.hashes}.first(
                                             (request.tokens.size() - 1) / kPage))
                                         .device.num_common_tokens;
            if (Admit(request, std::min<std::int32_t>(chunk, static_cast<std::int32_t>(request.tokens.size()) - hit),
                      StateStep{StateStep::Kind::kRotate})) {
                active.push_back(std::move(request));
            }
        } else if (action < 8 && !active.empty()) {
            const std::size_t index = pick(active.size());
            Request& request = active[index];
            const std::int32_t remaining = static_cast<std::int32_t>(request.tokens.size()) - request.computed;
            // Alternate kRotate (allocates a State block and reclaims slot 0)
            // and kRelease (zero State demand: pure-hole admission).
            const StateStep state_step =
                (random() % 2 == 0) ? StateStep{StateStep::Kind::kRelease} : StateStep{StateStep::Kind::kRotate};
            if (remaining == 0 ||
                !Admit(request, std::min<std::int32_t>(remaining, kPage * (1 + pick(3))), state_step)) {
                if (random() % 4 != 0) {
                    const bool publish_state = request.computed >= kPage && request.computed % kPage == 0;
                    Finish(request, publish_state);
                    histories.push_back(request.tokens);
                }
                active.erase(active.begin() + static_cast<std::ptrdiff_t>(index));
            }
        } else {
            std::vector<std::pair<std::uint32_t, CacheBlockLocation>> cached;
            for (std::uint32_t g = 0; g < static_cast<std::uint32_t>(Coordinator().NumGroups()); ++g) {
                Coordinator().GroupPrefixIndex(g).ForEachEntry(Pool(), [&](const CacheKey&, const auto& snapshot) {
                    if (!snapshot.pinned) cached.emplace_back(g, snapshot.location);
                });
            }
            for (int i = 0; i < 3 && !cached.empty(); ++i) {
                const auto [g, location] = cached[pick(cached.size())];
                CacheCoordinatorTestAccess::EvictCachedBlock(Coordinator(), g, location);
            }
        }
        const CheckpointAging dev_aging = Coordinator().History().CheckpointAgingFor(CacheTier::kDevice);
        if (dev_aging.tree != nullptr && dev_aging.cutoff_epoch > 0) {
            bool has_aged = false;
            for (std::int32_t d = dev_aging.tree->LeafDistance() + 1; d <= CheckpointTree::kMaxDistance; ++d) {
                dev_aging.tree->ForEachAged(CacheTier::kDevice, d, [&](const ContentHash&) { has_aged = true; });
            }
            if (has_aged) {
                ++aged_device_steps;
            }
        }
    }
    for (Request& request : active) {
        request.tables.clear();
    }
    CHECK(CountingPlanner::shortcuts > 500u);
    if (param.checkpoint_retention_requests > 0) {
        CHECK(aged_device_steps > 20u);
    }
}

// Host-side differential harness: compares TierEvictionPlanner's parent-fit
// FitWhole against the full candidate walk, including State sibling expansion,
// Host checkpoint aging, multi-shard buckets, pinned parents, and partial
// batch placement fallback.
class WalkTierPlanner final : public TierEvictionPlanner {
public:
    using TierEvictionPlanner::TierEvictionPlanner;

protected:
    ParentFitOutcome planParentFit(std::span<const BlockPlacementDemand>) const override {
        return {.status = ParentFitStatus::kIneligible};
    }
};

class CountingTierPlanner final : public TierEvictionPlanner {
public:
    using TierEvictionPlanner::TierEvictionPlanner;
    static inline std::size_t shortcuts = 0;

protected:
    ParentFitOutcome planParentFit(std::span<const BlockPlacementDemand> block_demands) const override {
        ParentFitOutcome outcome = TierEvictionPlanner::planParentFit(block_demands);
        if (outcome.status == ParentFitStatus::kFit) {
            ++shortcuts;
        }
        return outcome;
    }
};

using TierMember = std::tuple<std::uint32_t, std::int32_t, std::int32_t>;

std::vector<std::vector<TierMember>> TierVictimsOf(std::span<const TierEvictionPlanner::VictimSet> victims) {
    std::vector<std::vector<TierMember>> out;
    out.reserve(victims.size());
    for (const TierEvictionPlanner::VictimSet& set : victims) {
        std::vector<TierMember>& members = out.emplace_back();
        for (const TierEvictionPlanner::Member& member : set.members) {
            members.emplace_back(member.group_id, member.location.lcm_block_id, member.location.slot_index);
        }
    }
    return out;
}

class HostParentFitEvictionTest : public scheduler_test::Fixture, public scheduler_test::Parameter<std::int32_t> {
protected:
    HostParentFitEvictionTest()
        : scheduler_{HybridFiveGroupConfig(/*parents=*/32, /*host_parents=*/36, GetParam(),
                                           /*checkpoint_retention_requests=*/2)} {}

    CacheCoordinator& Coordinator() { return SchedulerTestAccess::Coordinator(scheduler_); }
    BlockPool& HostPool() { return *CacheCoordinatorTestAccess::Store(Coordinator()).HostPool(); }

    Scheduler scheduler_;
};

const auto kHostParentFitEvictionTestCases =
    scheduler_test::NumberedCases<HostParentFitEvictionTest::ParamType>(std::array{1, 2});

PARAMETERIZED_TEST_CASE(HostParentFitEvictionTest, TierPlannerMatchesWalkOnHybridHostPool, "HostShards") {
    const std::int32_t shards = GetParam();
    std::mt19937 random(20261211 + static_cast<std::uint32_t>(shards));
    const auto pick = [&](std::size_t size) { return static_cast<std::size_t>(random() % size); };

    CacheCoordinator& coordinator = Coordinator();
    CacheStore& store = CacheCoordinatorTestAccess::Store(coordinator);
    BlockPool& host_pool = HostPool();

    // Group indices from HybridFiveGroupConfig: 0=swa (replayable), 1=full,
    // 2=packed, 3=state_0, 4=state_1.
    constexpr std::array<std::uint32_t, 4> kHostGroups{1, 2, 3, 4};
    std::vector<std::vector<std::int32_t>> prompt_histories;
    std::int32_t next_token = 1;
    std::vector<CacheBlockRef> pinned_holds;

    // Seed Host with multi-branch checkpoints and packed KV pages across mixed epochs.
    const auto put_host_boundary = [&](const std::string& hash, std::uint64_t epoch, std::int32_t logical_index,
                                       bool include_state, bool pin_some) {
        for (const std::uint32_t g : kHostGroups) {
            if (!include_state && store.GroupIsState(g)) {
                continue;
            }
            const std::int32_t bucket = store.GroupIsState(g) ? 0 : static_cast<std::int32_t>(pick(shards));
            CacheBlockRef ref = coordinator.Host().AcquireHostBlock(g, bucket);
            if (!ref) {
                continue;
            }
            coordinator.GroupPrefixIndex(static_cast<std::int32_t>(g))
                .Register(host_pool, ref, CacheKey{.group_id = g, .content_hash = ContentHash{hash}}, epoch,
                          store.GroupIsState(g) ? -1 : logical_index, CacheBoundaryKind::kEndpoint,
                          /*newly_cached=*/nullptr, /*session=*/nullptr);
            if (pin_some && random() % 10 == 0 && pinned_holds.size() < 4) {
                pinned_holds.push_back(std::move(ref));
            }
        }
    };

    CountingTierPlanner::shortcuts = 0;
    std::size_t aged_host_steps = 0;
    for (int step = 0; step < 600; ++step) {
        CAPTURE(step);
        if (step < 40 || random() % 3 == 0) {
            // Create or branch a prompt, admit+publish on Device so
            // CheckpointTree observes the chain and AdmissionHistory advances
            // the Host aging cutoff, then mirror the pages and checkpoint onto Host.
            std::vector<std::int32_t> tokens;
            if (!prompt_histories.empty() && random() % 3 != 0) {
                const std::size_t recent = std::min<std::size_t>(prompt_histories.size(), 6);
                const auto& base = prompt_histories[prompt_histories.size() - 1 - pick(recent)];
                const std::size_t prefix_pages = base.size() / kPage;
                tokens.assign(base.begin(), base.begin() + static_cast<std::ptrdiff_t>(prefix_pages * kPage));
            }
            tokens.push_back(-next_token++);
            const std::size_t length = tokens.size() + kPage * (1 + pick(2));
            while (tokens.size() < length) {
                tokens.push_back(next_token++);
            }
            tokens.resize((tokens.size() / kPage) * kPage);
            const TokenContainer container(tokens);
            const std::vector<std::string> hashes = ComputePrefixHashes(container.FullPrefixPages(kPage, false), "");
            std::uint64_t epoch = 0;
            {
                std::vector<BlockTable> tables(static_cast<std::size_t>(coordinator.NumGroups()));
                const auto probed = coordinator.Prober().ProbePrefix(hashes);
                const std::int32_t hit = probed.device.num_common_tokens;
                const std::int32_t remaining = static_cast<std::int32_t>(tokens.size()) - hit;
                if (remaining > 0) {
                    if (const auto admitted =
                            AdmitForTest(coordinator, tables, coordinator.Prober().ProbePrefix(hashes),
                                         GroupDemand{.extent = DenseGrowth{remaining}}, RequestProgress{})) {
                        epoch = admitted->access_epoch;
                        const std::int32_t hit_pages = admitted->device_prefix_tokens / kPage;
                        if (hit_pages < static_cast<std::int32_t>(hashes.size())) {
                            const RequestProgress progress{
                                .completed_pages =
                                    CompletedPages{
                                        .tokens = tokens,
                                        .prefix_hashes = hashes,
                                        .first_new_prefix_page = hit_pages,
                                        .publish_state = true,
                                        .boundary_kind = CacheBoundaryKind::kEndpoint,
                                        .stream_completed_to_host = false,
                                    },
                                .num_computed_tokens = static_cast<std::int32_t>(tokens.size()),
                            };
                            coordinator.CacheCompletedBlocks(tables, progress, epoch);
                        }
                    }
                }
            }
            if (epoch == 0) {
                epoch = CacheCoordinatorTestAccess::NextAccessEpoch(coordinator);
            }
            for (std::size_t p = 0; p < hashes.size(); ++p) {
                const bool is_end = (p + 1 == hashes.size());
                put_host_boundary(hashes[p], epoch, static_cast<std::int32_t>(p), is_end, /*pin_some=*/step >= 30);
            }
            prompt_histories.push_back(std::move(tokens));
        }
        const CheckpointAging host_aging = coordinator.History().CheckpointAgingFor(CacheTier::kHost);
        if (host_aging.tree != nullptr && host_aging.cutoff_epoch > 0) {
            bool has_aged_host = false;
            for (std::int32_t d = host_aging.tree->LeafDistance() + 1; d <= CheckpointTree::kMaxDistance; ++d) {
                host_aging.tree->ForEachAged(CacheTier::kHost, d, [&](const ContentHash&) { has_aged_host = true; });
            }
            if (has_aged_host) {
                ++aged_host_steps;
            }
        }
        if (!pinned_holds.empty() && random() % 4 == 0) {
            pinned_holds.erase(pinned_holds.begin() + static_cast<std::ptrdiff_t>(pick(pinned_holds.size())));
        }

        // Mix epochs inside Host parents by scattering random single-entry evictions.
        if (random() % 3 == 0) {
            std::vector<CacheKey> evictable;
            for (const std::uint32_t g : kHostGroups) {
                coordinator.GroupPrefixIndex(static_cast<std::int32_t>(g))
                    .ForEachEntry(host_pool, [&](const CacheKey& key, const auto& snap) {
                        if (!snap.pinned) evictable.push_back(key);
                    });
            }
            for (int k = 0; k < 2 && !evictable.empty(); ++k) {
                CacheCoordinatorTestAccess::EvictHostCachedBlock(coordinator, evictable[pick(evictable.size())]);
            }
        }

        // Build a random Host placement batch (covering small pure-hole demands,
        // cross-group parent demands, and oversized batches that trigger partial
        // placement fallback).
        const std::size_t batch_size = 1 + pick(20);
        std::vector<std::uint32_t> req_groups;
        std::vector<std::int32_t> req_buckets;
        req_groups.reserve(batch_size);
        req_buckets.reserve(batch_size);
        for (std::size_t r = 0; r < batch_size; ++r) {
            const std::uint32_t g = kHostGroups[pick(kHostGroups.size())];
            const std::int32_t b = store.GroupIsState(g) ? 0 : static_cast<std::int32_t>(pick(shards));
            req_groups.push_back(g);
            req_buckets.push_back(b);
        }

        // 1) Compare single-shot FitWhole (shortcut) vs Fit (walk) on the whole batch.
        std::vector<BlockPlacementDemand> full_demand = EmptyBlockDemands(store);
        for (std::size_t r = 0; r < batch_size; ++r) {
            ++full_demand[req_groups[r]].blocks_by_bucket[req_buckets[r]];
        }
        CountingTierPlanner fast_whole{store, coordinator.History(), host_pool, CacheTier::kHost};
        WalkTierPlanner walk_whole{store, coordinator.History(), host_pool, CacheTier::kHost};
        const bool fast_ok = fast_whole.FitWhole(full_demand);
        const bool walk_ok = walk_whole.Fit(full_demand);
        {
            INFO("step " << step);
            REQUIRE(fast_ok == walk_ok);
        }
        if (fast_ok && walk_ok) {
            fast_whole.Minimize(full_demand);
            walk_whole.Minimize(full_demand);
            {
                INFO("step " << step);
                REQUIRE(TierVictimsOf(fast_whole.Victims()) == TierVictimsOf(walk_whole.Victims()));
            }
        }

        // 2) Compare AcquireHostBlocks's whole-first-then-row-fallback strategy
        //    against pure row-by-row WalkTierPlanner::Fit (exact parity on partial
        //    placements too).
        std::vector<std::size_t> fast_accepted;
        std::vector<std::vector<TierMember>> fast_victims;
        {
            CountingTierPlanner whole{store, coordinator.History(), host_pool, CacheTier::kHost};
            if (whole.FitWhole(full_demand)) {
                fast_accepted.resize(batch_size);
                std::iota(fast_accepted.begin(), fast_accepted.end(), 0);
                whole.Minimize(full_demand);
                fast_victims = TierVictimsOf(whole.Victims());
            } else {
                TierEvictionPlanner rows{store, coordinator.History(), host_pool, CacheTier::kHost};
                std::vector<BlockPlacementDemand> inc = EmptyBlockDemands(store);
                for (std::size_t r = 0; r < batch_size; ++r) {
                    auto& count = inc[req_groups[r]].blocks_by_bucket[req_buckets[r]];
                    ++count;
                    if (rows.Fit(inc))
                        fast_accepted.push_back(r);
                    else
                        --count;
                }
                rows.Minimize(inc);
                fast_victims = TierVictimsOf(rows.Victims());
            }
        }
        std::vector<std::size_t> walk_accepted;
        std::vector<std::vector<TierMember>> walk_victims;
        {
            WalkTierPlanner rows{store, coordinator.History(), host_pool, CacheTier::kHost};
            std::vector<BlockPlacementDemand> inc = EmptyBlockDemands(store);
            for (std::size_t r = 0; r < batch_size; ++r) {
                auto& count = inc[req_groups[r]].blocks_by_bucket[req_buckets[r]];
                ++count;
                if (rows.Fit(inc))
                    walk_accepted.push_back(r);
                else
                    --count;
            }
            rows.Minimize(inc);
            walk_victims = TierVictimsOf(rows.Victims());
        }
        {
            INFO("step " << step);
            REQUIRE(fast_accepted == walk_accepted);
        }
        {
            INFO("step " << step);
            REQUIRE(fast_victims == walk_victims);
        }
    }
    pinned_holds.clear();
    CHECK(CountingTierPlanner::shortcuts > 100u);
    CHECK(aged_host_steps > 50u);
}

// Only parent-fit eviction reads the per-parent entry counts and order. A
// write-back Device evicts by segments, a Host pool with spill tails is never
// eligible, and GDS plans both tiers by itself, so none of them pays for the
// tracking; asking for a plan there must send the caller to the candidate
// walk, not report that nothing can be evicted.
TEST_CASE("ParentFitEvictionPackedTest.TracksParentsOnlyWhereParentFitCanPlan") {
    constexpr std::int32_t kParents = 4;
    constexpr std::int32_t kPacking = 2;
    struct Case {
        const char* name{nullptr};
        bool write_back{false};
        bool gds{false};
        bool back_to_lru{false};
        std::optional<HostTailConfig> host_tails;
        ParentFitStatus device_status{};
        ParentFitStatus host_status{};
    };
    const HostTailConfig tails{.group = 0, .parts = 2, .tail_slots_per_parent = 2};
    const std::array cases{
        Case{.name = "write_through", .device_status = ParentFitStatus::kFit, .host_status = ParentFitStatus::kFit},
        Case{.name = "write_back",
             .write_back = true,
             .device_status = ParentFitStatus::kIneligible,
             .host_status = ParentFitStatus::kFit},
        Case{.name = "host_tails",
             .write_back = true,
             .host_tails = tails,
             .device_status = ParentFitStatus::kIneligible,
             .host_status = ParentFitStatus::kIneligible},
        Case{.name = "gds",
             .gds = true,
             .device_status = ParentFitStatus::kIneligible,
             .host_status = ParentFitStatus::kIneligible},
        Case{.name = "gds_then_lru",
             .gds = true,
             .back_to_lru = true,
             .device_status = ParentFitStatus::kFit,
             .host_status = ParentFitStatus::kFit},
        Case{.name = "write_back_gds_then_lru",
             .write_back = true,
             .gds = true,
             .back_to_lru = true,
             .device_status = ParentFitStatus::kIneligible,
             .host_status = ParentFitStatus::kFit},
    };
    for (const Case& c : cases) {
        INFO(c.name);
        BlockPool pool(kParents, {kPacking, 1, 1});
        BlockPool host_pool(kParents, {kPacking, 1, 1}, c.host_tails);
        const std::array specs{
            CacheGroupSpec{
                .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = kPacking, .block_granularity = 4},
            CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                           .sliding_window = 4,
                           .replayable = true,
                           .cache_blocks_per_lcm_block = 1,
                           .block_granularity = 4},
            // GDS needs a State group.
            CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1},
        };
        CacheCoordinator coordinator =
            MakeCoordinator(specs, /*prefix_granularity=*/4, pool, /*enable_l3_storage=*/false, &host_pool,
                            /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                            /*write_back_evictions=*/c.write_back, /*checkpoint_retention_requests=*/0);
        if (c.gds) coordinator.ConfigureEviction(PrefixCacheEvictionConfig::Gds(PrefillCost{1.0, 0.0}));
        const CacheStore& store = CacheCoordinatorTestAccess::Store(coordinator);
        PrefixCacheIndex& index = coordinator.GroupPrefixIndex(0);
        if (c.gds) {
            // The counts of a large Host pool take hundreds of MiB: GDS must
            // give their storage back, not only empty them.
            CHECK(index.EntriesByParent(pool).data() == nullptr);
            CHECK(index.EntriesByParent(host_pool).data() == nullptr);
        }
        if (c.back_to_lru) coordinator.ConfigureEviction(PrefixCacheEvictionConfig::Lru());

        const auto plan = [&](BlockPool& tier) {
            for (std::int32_t p = 0; p < kParents; ++p) {
                for (std::int32_t s = 0; s < kPacking; ++s) {
                    CacheBlockRef block = tier.AcquireBlock(/*group_id=*/0);
                    if (!block) break;  // spill slots leave fewer whole parents
                    const std::string hash = std::to_string(p) + "-" + std::to_string(s);
                    index.Register(tier, block, CacheKey{.group_id = 0, .content_hash = ContentHash{hash}},
                                   /*access_epoch=*/static_cast<std::uint64_t>(p) + 1, p * kPacking + s,
                                   CacheBoundaryKind::kEndpoint, nullptr, nullptr);
                }
            }
            std::vector<BlockPlacementDemand> demands = EmptyBlockDemands(store);
            demands[1].any_bucket_blocks = tier.NumEmptyLcmBlocks() + 1;
            std::pmr::monotonic_buffer_resource arena;
            const CacheEvictionCandidates::LocationSet empty{&arena};
            return PlanParentFitEviction(store, tier, demands, CheckpointAging{}, empty, {}, empty,
                                         /*expand_state_siblings=*/false)
                .status;
        };
        CHECK(plan(pool) == c.device_status);
        CHECK(plan(host_pool) == c.host_status);
        CHECK(index.EntriesByParent(pool).empty() == (c.device_status != ParentFitStatus::kFit));
        CHECK(index.EntriesByParent(host_pool).empty() == (c.host_status != ParentFitStatus::kFit));
    }
}

// Verifies that EmptiableParents skips 90%+ oldest pinned parents in O(1) on
// steady-state admissions, restores newly unpinned parents at their current
// epoch, handles all-pinned kImpossible without leaking pins, and matches
// WalkPlanner bit-for-bit for both packing == 1 and packing > 1.
TEST_CASE("ParentFitEvictionPinnedTest.SkipsOldestPinnedParentsAndMatchesWalkForSingleAndPackedGroups") {
    for (const std::int32_t packing : {1, 4}) {
        INFO("packing=" + std::to_string(packing));
        constexpr std::int32_t kParents = 200;
        constexpr std::int32_t kPinnedParents = 180;  // 90% oldest pinned
        constexpr std::int32_t kEvictParents = 4;

        BlockPool pool(kParents, {packing, 1});
        const std::array specs{
            CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = packing, .block_granularity = 4},
            CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                           .sliding_window = 4,
                           .replayable = true,
                           .cache_blocks_per_lcm_block = 1,
                           .block_granularity = 4},
        };
        CacheCoordinator coordinator = MakeCoordinator(specs, /*prefix_granularity=*/4, pool,
                                                       /*enable_l3_storage=*/false, /*host_pool=*/nullptr,
                                                       /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                                       /*stream_device_cache_to_host=*/false,
                                                       /*write_back_evictions=*/false,
                                                       /*checkpoint_retention_requests=*/0);
        CacheStore& store = CacheCoordinatorTestAccess::Store(coordinator);

        // Fill all kParents with group 0 at strictly increasing epochs 1..kParents.
        std::vector<std::vector<CacheBlockRef>> parent_refs(static_cast<std::size_t>(kParents));
        std::vector<std::vector<CacheKey>> parent_keys(static_cast<std::size_t>(kParents));
        for (std::int32_t p = 0; p < kParents; ++p) {
            std::vector<CacheBlockRef> blocks = pool.AcquireBlocks(/*group_id=*/0, packing);
            REQUIRE(static_cast<std::int32_t>(blocks.size()) == packing);
            for (std::int32_t s = 0; s < packing; ++s) {
                const CacheKey key{.group_id = 0,
                                   .content_hash = ContentHash{"p-" + std::to_string(p) + "-s-" + std::to_string(s)},
                                   .page_offset = 0};
                coordinator.GroupPrefixIndex(0).Register(
                    pool, blocks[static_cast<std::size_t>(s)], key, /*access_epoch=*/static_cast<std::uint64_t>(p) + 1,
                    /*logical_block_index=*/p * packing + s, CacheBoundaryKind::kEndpoint, nullptr, nullptr);
                parent_keys[static_cast<std::size_t>(p)].push_back(key);
            }
            if (p < kPinnedParents) {
                // Keep one slot pinned in each of the oldest 90% parents.
                parent_refs[static_cast<std::size_t>(p)].push_back(std::move(blocks.front()));
            }
        }
        REQUIRE(pool.NumEmptyLcmBlocks() == 0);

        // Demand empty parents via replayable group 1 so EmptiableParents must empty kEvictParents parents.
        std::vector<BlockTable> tables(2);
        const std::array demands{
            GroupDemand{.table = &tables[0], .extent = DenseGrowth{0}},
            GroupDemand{.table = &tables[1], .extent = DenseGrowth{kEvictParents * 4}},
        };

        const auto compare_with_walk = [&] {
            const CountingPlanner counting_evictions{store, /*gds_ranker=*/nullptr, CheckpointAging{},
                                                     /*evicts_segments=*/false};
            const WalkPlanner walk_evictions{store, /*gds_ranker=*/nullptr, CheckpointAging{},
                                             /*evicts_segments=*/false};
            AdmissionPlanOutcome shortcut_outcome =
                planAdmissionWith(store, counting_evictions, coordinator.Prober().ProbePrefix({}), demands,
                                  std::nullopt, std::nullopt, {}, {}, nullptr);
            const AdmissionPlanOutcome walk_outcome =
                planAdmissionWith(store, walk_evictions, coordinator.Prober().ProbePrefix({}), demands, std::nullopt,
                                  std::nullopt, {}, {}, nullptr);
            auto* shortcut = std::get_if<AdmissionPlan>(&shortcut_outcome);
            const auto* walk = std::get_if<AdmissionPlan>(&walk_outcome);
            CHECK((shortcut != nullptr) == (walk != nullptr));
            if (shortcut != nullptr && walk != nullptr) {
                CHECK(VictimsOf(*shortcut) == VictimsOf(*walk));
            }
            return shortcut != nullptr ? std::optional<AdmissionPlan>{std::move(*shortcut)} : std::nullopt;
        };

        // Plan #1 discovers and suspends the 180 oldest pinned parents; matches walk bit-for-bit.
        CountingPlanner::shortcuts = 0;
        const auto plan1 = compare_with_walk();
        REQUIRE(plan1.has_value());
        CHECK(CountingPlanner::shortcuts == 1u);

        // Plan #2 (steady-state) must skip all 180 pinned parents in O(1) and scan only the 4 evicted parents.
        std::pmr::monotonic_buffer_resource arena;
        const CacheEvictionCandidates::LocationSet empty{&arena};
        std::vector<BlockPlacementDemand> block_demands = EmptyBlockDemands(store);
        block_demands[1].any_bucket_blocks = kEvictParents;
        const ParentFitOutcome steady = PlanParentFitEviction(store, pool, block_demands, CheckpointAging{}, empty, {},
                                                              empty, /*expand_state_siblings=*/false);
        REQUIRE(steady.status == ParentFitStatus::kFit);
        CHECK(steady.eviction.block_candidates == static_cast<std::size_t>(kEvictParents * packing));

        // Touch pinned parent #5 to a newer epoch (5000) while suspended, then unpin both parent #5 and parent #10.
        // Parent #10 (epoch 11) must now be evicted FIRST, while parent #5 (epoch 5000) must NOT be evicted!
        coordinator.GroupPrefixIndex(0).Register(pool, parent_refs[5][0], parent_keys[5][0], /*access_epoch=*/5000, 0,
                                                 CacheBoundaryKind::kEndpoint, nullptr, nullptr);
        const std::int32_t unpinned_old_parent = parent_refs[10][0]->Location().lcm_block_id;
        const std::int32_t touched_parent = parent_refs[5][0]->Location().lcm_block_id;
        parent_refs[5].clear();
        parent_refs[10].clear();

        const auto plan_after_unpin = compare_with_walk();
        REQUIRE(plan_after_unpin.has_value());
        bool evicted_old = false;
        bool evicted_touched = false;
        for (const VictimSet& set : plan_after_unpin->eviction.victims) {
            for (const VictimSet::Member& member : set.members) {
                if (member.location.lcm_block_id == unpinned_old_parent) evicted_old = true;
                if (member.location.lcm_block_id == touched_parent) evicted_touched = true;
            }
        }
        {
            INFO("newly unpinned oldest parent must be resumed and evicted");
            CHECK(evicted_old);
        }
        {
            INFO("touched-while-suspended parent must resume at its updated epoch 5000");
            CHECK_FALSE(evicted_touched);
        }

        // Pin every remaining parent -> kImpossible must still suspend pins cleanly so a retry scans 0 candidates.
        std::vector<CacheBlockRef> all_remaining_pins;
        for (std::int32_t p = 0; p < kParents; ++p) {
            if (parent_refs[static_cast<std::size_t>(p)].empty()) {
                all_remaining_pins.push_back(
                    coordinator.GroupPrefixIndex(0).Find(pool, parent_keys[static_cast<std::size_t>(p)][0]));
            }
        }
        const ParentFitOutcome impossible1 = PlanParentFitEviction(store, pool, block_demands, CheckpointAging{}, empty,
                                                                   {}, empty, /*expand_state_siblings=*/false);
        CHECK(impossible1.status == ParentFitStatus::kImpossible);
        CHECK(impossible1.eviction.group_scans == 1u);
        const ParentFitOutcome impossible2 = PlanParentFitEviction(store, pool, block_demands, CheckpointAging{}, empty,
                                                                   {}, empty, /*expand_state_siblings=*/false);
        CHECK(impossible2.status == ParentFitStatus::kImpossible);
        CHECK(impossible2.eviction.group_scans == 0u);
        CHECK(impossible2.eviction.block_candidates == 0u);
        {
            INFO("ScopedPinSuspender must suspend discovered pins in available_order even on kImpossible");
            CHECK(coordinator.GroupPrefixIndex(0).PotentiallyEvictableEntries(pool) ==
                  static_cast<std::size_t>(kParents * (packing - 1)));
        }

        all_remaining_pins.clear();
        parent_refs.clear();
    }
}

// Verifies exact Before tie-breaking across a packing == 1 group and a
// packing > 1 group sharing identical newest_access_epoch values, with
// protected locations and unpublished private occupants interleaved.
TEST_CASE("ParentFitEvictionPinnedTest.MixedPackingTieBreakingAndPrivateOccupantsMatchWalk") {
    constexpr std::int32_t kParents = 24;
    BlockPool pool(kParents, {1, 4, 1});
    const std::array specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 4, .block_granularity = 4},
        CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                       .sliding_window = 4,
                       .replayable = true,
                       .cache_blocks_per_lcm_block = 1,
                       .block_granularity = 4},
    };
    CacheCoordinator coordinator =
        MakeCoordinator(specs, /*prefix_granularity=*/4, pool, false, nullptr, nullptr, nullptr, false, false, 0);
    CacheStore& store = CacheCoordinatorTestAccess::Store(coordinator);

    // Interleave group 0 (packing 1) and group 1 (packing 4) at identical epochs 1 and 2.
    std::vector<CacheBlockLocation> g0_locs;
    std::vector<CacheBlockRef> private_occupants;
    for (int i = 0; i < 8; ++i) {
        const std::uint64_t epoch = i < 4 ? 1 : 2;
        CacheBlockRef b0 = pool.AcquireBlock(0);
        REQUIRE(b0);
        g0_locs.push_back(b0->Location());
        coordinator.GroupPrefixIndex(0).Register(
            pool, b0, CacheKey{.group_id = 0, .content_hash = ContentHash{"g0-" + std::to_string(i)}}, epoch, i,
            CacheBoundaryKind::kEndpoint, nullptr, nullptr);

        // Allocate a packed group-1 parent: make i == 0 hold an unpublished private slot alongside 2 cached slots.
        const int cached_slots = (i == 0) ? 2 : 4;
        std::vector<CacheBlockRef> b1 = pool.AcquireBlocks(1, cached_slots + (i == 0 ? 1 : 0));
        REQUIRE(static_cast<int>(b1.size()) == cached_slots + (i == 0 ? 1 : 0));
        for (int s = 0; s < cached_slots; ++s) {
            coordinator.GroupPrefixIndex(1).Register(
                pool, b1[static_cast<std::size_t>(s)],
                CacheKey{.group_id = 1,
                         .content_hash = ContentHash{"g1-" + std::to_string(i) + "-" + std::to_string(s)}},
                epoch, i * 4 + s, CacheBoundaryKind::kEndpoint, nullptr, nullptr);
        }
        if (i == 0) {
            private_occupants.push_back(std::move(b1.back()));
        }
    }
    // Fill remaining parents with group 0 at epoch 3 so pool is completely full.
    while (pool.NumEmptyLcmBlocks() > 0) {
        CacheBlockRef b0 = pool.AcquireBlock(0);
        const int idx = static_cast<int>(g0_locs.size());
        g0_locs.push_back(b0->Location());
        coordinator.GroupPrefixIndex(0).Register(
            pool, b0, CacheKey{.group_id = 0, .content_hash = ContentHash{"g0-fill-" + std::to_string(idx)}}, 3, idx,
            CacheBoundaryKind::kEndpoint, nullptr, nullptr);
    }

    // Protect two of the oldest group-0 entries; demand 5 empty parents via group 2.
    std::vector<BlockTable> tables(3);
    const std::array demands{
        GroupDemand{.table = &tables[0], .extent = DenseGrowth{0}},
        GroupDemand{.table = &tables[1], .extent = DenseGrowth{0}},
        GroupDemand{.table = &tables[2], .extent = DenseGrowth{5 * 4}},
    };
    const std::array<std::pair<std::uint32_t, CacheBlockLocation>, 2> protected_claims{
        std::pair{0u, g0_locs[0]},
        std::pair{0u, g0_locs[2]},
    };

    const auto check_parity = [&] {
        const CountingPlanner counting_evictions{store, /*gds_ranker=*/nullptr, CheckpointAging{},
                                                 /*evicts_segments=*/false};
        const WalkPlanner walk_evictions{store, /*gds_ranker=*/nullptr, CheckpointAging{},
                                         /*evicts_segments=*/false};
        const AdmissionPlanOutcome shortcut_outcome =
            planAdmissionWith(store, counting_evictions, coordinator.Prober().ProbePrefix({}), demands, std::nullopt,
                              std::nullopt, {}, protected_claims, nullptr);
        const AdmissionPlanOutcome walk_outcome =
            planAdmissionWith(store, walk_evictions, coordinator.Prober().ProbePrefix({}), demands, std::nullopt,
                              std::nullopt, {}, protected_claims, nullptr);
        const auto* shortcut = std::get_if<AdmissionPlan>(&shortcut_outcome);
        const auto* walk = std::get_if<AdmissionPlan>(&walk_outcome);
        REQUIRE(shortcut != nullptr);
        REQUIRE(walk != nullptr);
        CHECK(VictimsOf(*shortcut) == VictimsOf(*walk));
    };

    // Pass 1 suspends the mixed-private group-1 parent (i == 0); Pass 2 reuses suspension; both match WalkPlanner.
    check_parity();
    check_parity();

    // Release the unpublished private occupant -> BlockPool::ParentReleaseHook resumes the group-1 parent,
    // and the very next plan must include it in exact walk order!
    private_occupants.clear();
    check_parity();
}

}  // namespace
}  // namespace tokenspeed::test
