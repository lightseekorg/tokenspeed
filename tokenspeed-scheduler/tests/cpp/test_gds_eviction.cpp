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
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include "scheduler_test.h"

#include <array>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <tuple>
#include <unordered_set>

#include "cache/coordinator/admission_planner.h"

#include "cache/coordinator/gds_planner.h"
#include "cache/coordinator/gds_tiered.h"
#include "cache/coordinator/recovery_route.h"
#include "fsm/forward_states.h"
#include "cache/prefix/prefix_hasher.h"
#include "cache_test_access.h"
#include "cache/tier/transfer_manager.h"
#include "scheduler/operations/prefill_chunk.h"

namespace tokenspeed::test {
namespace {
constexpr std::int32_t kPage = 4;
struct Point {
    std::vector<std::int32_t> tokens;
    std::vector<std::string> hashes;
    std::optional<TailPublication> tail;
    explicit Point(std::int32_t size) : tokens(static_cast<std::size_t>(size)) {
        std::iota(tokens.begin(), tokens.end(), 1);
        Rehash();
    }
    void Rehash() {
        hashes.clear();
        tail.reset();
        const auto size = tokens.size();
        ContentHash prior;
        for (std::size_t i = 0; i + kPage <= tokens.size(); i += kPage) {
            prior = HashPrefixPage(std::span{tokens}.subspan(i, kPage), prior);
            hashes.push_back(prior.ToString());
        }
        if (size % kPage)
            tail = TailPublication{.tail_tokens = static_cast<std::int32_t>(size % kPage),
                                   .hash = HashPrefixPage(std::span{tokens}.subspan(hashes.size() * kPage), prior)};
    }
    ContentHash Hash() const { return tail ? tail->hash : ContentHash{hashes.back()}; }
};
std::vector<CacheGroupSpec> Specs() {
    return {{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPage},
            {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0}};
}
void PublishPoint(CacheCoordinator& cache, const Point& point) {
    std::vector<BlockTable> tables(cache.NumGroups());
    auto admitted = AdmitForTest(cache, tables, static_cast<std::int32_t>(point.tokens.size()));
    REQUIRE(admitted);
    cache.CacheCompletedBlocks(
        tables,
        RequestProgress{.completed_pages = CompletedPages{.tokens = point.tokens,
                                                          .prefix_hashes = point.hashes,
                                                          .tail = point.tail,
                                                          .publish_state = true,
                                                          .boundary_kind = CacheBoundaryKind::kEndpoint,
                                                          .stream_completed_to_host = true},
                        .num_computed_tokens = static_cast<std::int32_t>(point.tokens.size())},
        admitted->access_epoch);
    cache.Free(tables);
}

// The independent per-key query is the matcher-facing route contract.
void CheckIndexedRoute(CacheCoordinator& cache, const Point& point) {
    const auto& store = CacheCoordinatorTestAccess::Store(cache);
    std::vector<ContentHash> hashes;
    for (const auto& hash : point.hashes) hashes.emplace_back(hash);
    const auto contains = [&](const CacheKey& key, CacheTier tier) {
        const auto* pool = tier == CacheTier::kDevice ? &store.DevicePool() : store.HostPool();
        return pool && store.Groups()[key.group_id].Index().Contains(*pool, key);
    };
    auto expected = ResolveRecoveryRoute(store, hashes, point.Hash(), static_cast<std::int32_t>(point.tokens.size()),
                                         store.HostPool() != nullptr, true, contains);
    const auto actual = ResolveBoundaryRecovery(store, point.Hash());
    CHECK(actual.ready == expected.has_value());
    CHECK(actual.device_ready == (expected && expected->device_only));
    if (!expected)
        expected = ResolveRecoveryRoute(store, hashes, point.Hash(), static_cast<std::int32_t>(point.tokens.size()),
                                        store.HostPool() != nullptr, true, [&](const CacheKey& key, CacheTier tier) {
                                            return contains(key, tier) ||
                                                   (tier == CacheTier::kHost && store.HasReservedHostKey(key));
                                        });
    CHECK(actual.pending == (!actual.ready && expected.has_value()));
}

class GdsEviction : public scheduler_test::Fixture {
protected:
    BlockPool device{64, {1, 1}};
    BlockPool host{64, {1, 1}};
    CacheCoordinator cache;
    std::pmr::monotonic_buffer_resource arena;
    std::vector<CacheBlockRef> pins;

    GdsEviction() : GdsEviction(false, false) {}
    GdsEviction(bool write_back, bool stream)
        : cache{MakeCoordinator(Specs(), kPage, device, false, (write_back || stream) ? &host : nullptr, nullptr,
                                nullptr, stream, write_back, 0)} {
        cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({0.25, 0}));
    }
    void Publish(const Point& point) {
        std::vector<BlockTable> tables(2);
        auto admitted = AdmitForTest(cache, tables, static_cast<std::int32_t>(point.tokens.size()));
        REQUIRE(admitted);
        cache.CacheCompletedBlocks(
            tables,
            RequestProgress{.completed_pages = CompletedPages{.tokens = point.tokens,
                                                              .prefix_hashes = point.hashes,
                                                              .tail = point.tail,
                                                              .publish_state = true,
                                                              .boundary_kind = CacheBoundaryKind::kEndpoint,
                                                              .stream_completed_to_host = true},
                            .num_computed_tokens = static_cast<std::int32_t>(point.tokens.size())},
            admitted->access_epoch);
        cache.Free(tables);
    }
    void CheckProductionAttribution() {
        const Point parent{16}, produced{32};
        Publish(parent);
        Use(parent);
        auto stats = std::make_shared<CheckpointProductionStats>();
        auto receipt = std::make_shared<CheckpointLifecycle>(stats, 1);
        {
            std::vector<BlockTable> tables(2);
            auto admission = AdmitForTest(cache, tables, 32);
            REQUIRE(admission);
            std::vector<CacheBlockRef> extra{CacheBlockRef{}, device.AcquireBlock(1)};
            receipt->Materialize();
            cache.CacheCompletedBlocks(tables,
                                       {.completed_pages = CompletedPages{.tokens = produced.tokens,
                                                                          .prefix_hashes = produced.hashes,
                                                                          .state_checkpoint_pages = 8,
                                                                          .state_checkpoint_blocks = extra,
                                                                          .checkpoint_lifecycle = receipt},
                                        .num_computed_tokens = 32},
                                       admission->access_epoch);
            cache.Free(tables);
        }
        REQUIRE(Holds(produced));
        CHECK(stats->published == 1u);
        Fill();
        std::vector<CacheBlockRef> host_pins;
        while (host.NumEmptyLcmBlocks()) host_pins.push_back(host.AcquireBlock(0));
        CHECK_FALSE(Plan(1000));
        CHECK(stats->fresh_rejected == 0u);
        {
            auto preview = Plan(1);
            REQUIRE(preview);
        }
        CHECK(stats->fresh_rejected == 0u);
        auto plan = Plan(1);
        REQUIRE(plan);
        CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
        CHECK_FALSE(Holds(produced));
        CHECK(Holds(parent));
        CHECK(stats->fresh_rejected == 1u);
        CHECK(stats->rejected_extra_blocks == 1u);
        CHECK(stats->rejected_unmeasured == 1u);
        receipt->RejectFresh();
        CHECK(stats->fresh_rejected == 1u);
        CHECK_THAT(cache.GdsWatermark(), Catch::Matchers::WithinULP(static_cast<double>(0), 4));
    }
    void Use(const Point& point) {
        auto acquired = CacheCoordinatorTestAccess::MatchPromptPrefix(
            cache, PromptPrefix{.prefix_hashes = point.hashes,
                                .tokens = point.tokens,
                                .max_tokens = static_cast<std::int32_t>(point.tokens.size())});
    }
    void Fill() {
        while (device.NumEmptyLcmBlocks() > 0) pins.push_back(device.AcquireBlock(0));
    }
    std::optional<PlannedEviction> Plan(std::int64_t count) {
        auto& store = CacheCoordinatorTestAccess::Store(cache);
        CacheEvictionPlan capacity{device, store.Groups()};
        AdmissionCandidateConstraints constraints{&arena};
        std::array<BlockPlacementDemand, 2> demand{};
        for (auto& group : demand) group.blocks_by_bucket = {0};
        demand[1].any_bucket_blocks = count;
        return PlanGdsEviction(store, cache.Evictor().GdsRanker(), constraints, demand, capacity, &arena);
    }
    bool Holds(const Point& point) {
        return cache.GroupPrefixIndex(1).Contains(device, CacheKey{.group_id = 1, .content_hash = point.Hash()});
    }
    std::size_t Blocks(const PlannedEviction& plan) {
        std::size_t count = 0;
        for (const auto& set : plan.victims) count += set.members.size();
        return count;
    }
};

TEST_CASE("GdsAdmission.NoEvictionStillPublishesAndAllocates") {
    for (const auto& config : {PrefixCacheEvictionConfig::Lru(), PrefixCacheEvictionConfig::Gds({0.25, 0})}) {
        INFO((config.policy == PrefixCacheEvictionConfig::Policy::kGds ? "gds" : "lru"));
        BlockPool device{16, {1, 1}};
        auto cache = MakeCoordinator(Specs(), kPage, device, false, nullptr, nullptr, nullptr, false, false, 0);
        cache.ConfigureEviction(config);
        std::vector<BlockTable> tables(2);
        const Point point{4};
        auto first = AdmitForTest(cache, tables, 4);
        REQUIRE(first);
        const CacheBlockLocation published = tables[0].Blocks().front()->Location();
        const RequestProgress progress{.completed_pages = CompletedPages{.tokens = point.tokens,
                                                                         .prefix_hashes = point.hashes,
                                                                         .publish_state = true,
                                                                         .boundary_kind = CacheBoundaryKind::kEndpoint},
                                       .num_computed_tokens = 4};
        auto next = AdmitForTest(cache, tables, GroupDemand{.extent = DenseGrowth{4}}, progress);
        REQUIRE(next);
        CHECK(tables[0].NumBlocks() == 2);
        CHECK(tables[0].Blocks().front()->Location() == published);
        REQUIRE(next->new_page_ids.size() == 2u);
        CHECK(next->new_page_ids[0].size() == 1u);
        CHECK(cache.Prober().ProbePrefix(point.hashes).device.num_common_tokens == 4);
        CHECK_THAT(cache.GdsWatermark(), Catch::Matchers::WithinULP(static_cast<double>(0), 4));
        CHECK(cache.GdsStats().committed_plans == 0u);
        cache.Free(tables);
        CHECK(cache.Prober().ProbePrefix(point.hashes).device.num_common_tokens == 4);
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<GdsEviction>,
                 "GdsEviction.AdmissionCommitsGdsMetadataWithoutPhysicalVictims") {
    std::vector<BlockTable> tables(2);
    auto first = AdmitForTest(cache, tables, 4);
    REQUIRE(first);
    const std::array demands{
        GroupDemand{.table = &tables[0], .extent = DenseGrowth{4}},
        GroupDemand{.table = &tables[1], .extent = StateStep{StateStep::Kind::kKeep}},
    };
    // Exercise commit independently of selection: logical metadata remains
    // work even when the plan removes no physical Device blocks.
    AdmissionPlan plan{.prefix = cache.Prober().ProbePrefix({})};
    plan.eviction.gds = MakeGdsEvictionCommit();
    plan.eviction.gds->stats.watermark = 0.8;
    plan.eviction.gds->stats.committed_plans = 1;
    auto result = CacheCoordinatorTestAccess::CommitAdmission(
        cache, std::move(plan), demands, RequestProgress{.num_computed_tokens = 4}, first->access_epoch);
    CHECK(tables[0].NumBlocks() == 2);
    REQUIRE(result.new_page_ids.size() == 2u);
    CHECK(result.new_page_ids[0].size() == 1u);
    CHECK_THAT(cache.GdsWatermark(), Catch::Matchers::WithinULP(static_cast<double>(0.8), 4));
    CHECK(cache.GdsStats().committed_plans == 1u);
    cache.Free(tables);
}

TEST_CASE_METHOD(scheduler_test::Prepared<GdsEviction>,
                 "GdsEviction.EvictionWatermarkUsesCheckpointPolicyWithoutARequest") {
    Point r4{16}, r8{32};
    Publish(r4);
    Publish(r8);
    Use(r4);
    Use(r8);
    Fill();
    cache.ConfigureEvictionWatermark(std::array<std::int64_t, 2>{1, 1}, 0.98, 1.0);
    cache.ReclaimDeviceCapacity();
    CHECK(cache.GdsStats().committed_plans == 1u);
    CHECK(device.NumEmptyLcmBlocks() >= 2);
    CHECK(cache.DeviceEvictions().watermark.blocks > 0u);
    CHECK(cache.DeviceEvictions().admission.blocks == 0u);
}

TEST_CASE_METHOD(scheduler_test::Prepared<GdsEviction>,
                 "GdsEviction.SharedPrefixChangesTheSizeWithoutRefreshingTheStamp") {
    Point r4{16}, r8{32};
    Publish(r4);
    Publish(r8);
    Use(r4);
    Use(r8);
    Fill();
    auto first = Plan(1);
    REQUIRE(first);
    CHECK(Blocks(*first) == 5u);
    CHECK_THAT(cache.GdsWatermark(), Catch::Matchers::WithinULP(static_cast<double>(0), 4));
    CacheCoordinatorTestAccess::CommitVictims(cache, *first);
    CHECK(Holds(r4));
    CHECK_FALSE(Holds(r8));
    CHECK_THAT(cache.GdsWatermark(), Catch::Matchers::WithinULP(static_cast<double>(0.8), 4));
    Fill();
    auto second = Plan(1);
    REQUIRE(second);
    CHECK(Blocks(*second) == 5u);
    CHECK_THAT(second->gds->stats.watermark, Catch::Matchers::WithinULP(static_cast<double>(0.8), 4));
}

TEST_CASE_METHOD(scheduler_test::Prepared<GdsEviction>, "GdsEviction.EvictsMiddleStateWithoutDiscardingSharedKV") {
    struct DebugScores {
        spdlog::level::level_enum previous{spdlog::get_level()};
        DebugScores() { spdlog::set_level(spdlog::level::debug); }
        ~DebugScores() { spdlog::set_level(previous); }
    } debug_scores;
    Point r4{16}, r6{24}, r8{32};
    Publish(r4);
    Publish(r6);
    Publish(r8);
    Use(r6);
    CacheCoordinatorTestAccess::Store(cache).Checkpoints().CommitWatermark(2);
    Use(r4);
    Use(r8);
    Fill();
    auto plan = Plan(1);
    REQUIRE(plan);
    REQUIRE(Blocks(*plan) == 1u);
    const auto choice =
        std::ranges::find(plan->gds->trace, GdsScoreObservation::Cause::kEviction, &GdsScoreObservation::cause);
    REQUIRE(choice != plan->gds->trace.end());
    CHECK(choice->hash == r6.Hash());
    CHECK(choice->tokens == 24);
    CHECK(choice->fallback_tokens == 16);
    CHECK_THAT(choice->relief, Catch::Matchers::WithinULP(static_cast<double>(1), 4));
    CHECK_THAT(choice->score, Catch::Matchers::WithinULP(static_cast<double>(2), 4));
    // Observing the prospective choice neither advances time nor evicts it.
    CHECK(Holds(r6));
    CHECK_THAT(cache.GdsWatermark(), Catch::Matchers::WithinULP(static_cast<double>(2), 4));
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
    CHECK(Holds(r4));
    CHECK_FALSE(Holds(r6));
    CHECK(Holds(r8));
    CHECK_THAT(cache.GdsWatermark(), Catch::Matchers::WithinULP(static_cast<double>(2), 4));
    Fill();
    auto after = Plan(1);
    REQUIRE(after);
    CHECK(Blocks(*after) == 5u);
    CHECK_THAT(after->gds->stats.watermark, Catch::Matchers::WithinULP(static_cast<double>(2.8), 4));
    // Reproducing the middle state interns the existing KV identities.
    pins.clear();
    Publish(r6);
    Fill();
    auto republished = Plan(1);
    REQUIRE(republished);
    CHECK(Blocks(*republished) == 3u);
    CHECK_THAT(republished->gds->stats.watermark, Catch::Matchers::WithinULP(static_cast<double>(2 + 2.0 / 3), 4));
}

TEST_CASE_METHOD(scheduler_test::Prepared<GdsEviction>,
                 "GdsEviction.MovedPlansCommitEachLogicalDecisionOnceAcrossSeveralBlocks") {
    const Point parent{16}, child{32};
    Publish(parent);
    Publish(child);
    Use(parent);
    Use(child);
    Fill();
    {
        auto discarded = Plan(1);
        REQUIRE(discarded);
        auto moved = std::move(*discarded);
        discarded.reset();
    }
    CHECK(Holds(parent));
    CHECK(Holds(child));
    CHECK(device.NumEmptyLcmBlocks() == 0);
    CHECK(cache.GdsStats().committed_plans == 0u);
    CHECK_THAT(cache.GdsWatermark(), Catch::Matchers::WithinULP(static_cast<double>(0), 4));

    auto selected = Plan(1);
    REQUIRE(selected);
    auto moved = std::move(*selected);
    selected.reset();
    CacheCoordinatorTestAccess::CommitVictims(cache, moved);
    CHECK(Holds(parent));
    CHECK_FALSE(Holds(child));
    CHECK(device.NumEmptyLcmBlocks() == 5);
    CHECK(cache.GdsStats().committed_plans == 1u);
    CHECK(cache.GdsStats().evicted_units == 1u);
    CHECK_THAT(cache.GdsWatermark(), Catch::Matchers::WithinULP(static_cast<double>(0.8), 4));

    Fill();
    auto next = Plan(1);
    REQUIRE(next);
    CacheCoordinatorTestAccess::CommitVictims(cache, *next);
    CHECK_FALSE(Holds(parent));
    CHECK(device.NumEmptyLcmBlocks() == 5);
    CHECK(cache.GdsStats().committed_plans == 2u);
    CHECK(cache.GdsStats().evicted_units == 2u);
    CHECK_THAT(cache.GdsWatermark(), Catch::Matchers::WithinULP(static_cast<double>(0.8), 4));
}

TEST_CASE_METHOD(scheduler_test::Prepared<GdsEviction>,
                 "GdsEviction.UnpublishedMiddleCheckpointChangesScoringWithoutMutatingTheIndex") {
    Point r4{16}, r6{24}, r8{32};
    Publish(r4);
    Publish(r8);
    auto& store = CacheCoordinatorTestAccess::Store(cache);
    store.Checkpoints().CommitWatermark(2);
    Use(r4);
    Use(r8);
    std::vector<BlockTable> tables(2);
    const auto producer = AdmitForTest(cache, tables, 24);
    REQUIRE(producer);
    const CheckpointPublication publication{.tokens = r6.tokens, .prefix_hashes = r6.hashes, .publish_state = true};
    std::array<GroupDemand, 2> demands{GroupDemand{.table = &tables[0], .extent = DenseGrowth{4}},
                                       GroupDemand{.table = &tables[1], .extent = StateStep{StateStep::Kind::kRotate}}};
    const auto before_points = store.Checkpoints().Size();
    AdmissionCandidateConstraints constraints{&arena};
    constraints.publication = std::make_unique<PublicationPreview>(store, demands, publication);
    for (const auto& [tier, location] : constraints.publication->Protected())
        constraints.protected_locations.insert(location);
    Fill();
    CacheEvictionPlan capacity{device, store.Groups()};
    std::array<BlockPlacementDemand, 2> demand{};
    for (auto& group : demand) group.blocks_by_bucket = {0};
    demand[1].any_bucket_blocks = 1;
    auto plan = PlanGdsEviction(store, cache.Evictor().GdsRanker(), constraints, demand, capacity, &arena);
    REQUIRE(plan);
    CHECK(Blocks(*plan) == 3u);
    CHECK_THAT(plan->gds->stats.watermark, Catch::Matchers::WithinULP(static_cast<double>(2 + 2.0 / 3), 4));
    CHECK_FALSE(Holds(r6));
    CHECK_THAT(cache.GdsWatermark(), Catch::Matchers::WithinULP(static_cast<double>(2), 4));
    CHECK(store.Checkpoints().Size() == before_points);
    for (const auto& set : plan->victims)
        for (const auto& member : set.members) CHECK_FALSE(constraints.protected_locations.contains(member.location));
    demand[1].any_bucket_blocks = 64;
    CacheEvictionPlan impossible{device, store.Groups()};
    CHECK_FALSE(PlanGdsEviction(store, cache.Evictor().GdsRanker(), constraints, demand, impossible, &arena));
    CHECK(cache.GdsStats().evicted_units == 0u);
    CHECK_FALSE(Holds(r6));
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
    cache.CacheCompletedBlocks(tables, {.completed_pages = publication, .num_computed_tokens = 24},
                               producer->access_epoch);
    CHECK(Holds(r6));
    CHECK(ResolveBoundaryRecovery(store, r6.Hash()).ready);
    cache.Free(tables);
}

TEST_CASE_METHOD(scheduler_test::Prepared<GdsEviction>,
                 "GdsEviction.PublicationPreviewHandlesExactTailsWithoutClaimingIncompleteState") {
    Point longer{23}, middle{21};
    Publish(longer);
    auto& store = CacheCoordinatorTestAccess::Store(cache);
    std::vector<BlockTable> tables(2);
    REQUIRE(AdmitForTest(cache, tables, 21));
    const CheckpointPublication publication{.tokens = middle.tokens,
                                            .prefix_hashes = middle.hashes,
                                            .first_new_prefix_page = 1,
                                            .tail = middle.tail,
                                            .publish_state = true};
    std::array<GroupDemand, 2> demands{GroupDemand{.table = &tables[0], .extent = DenseGrowth{0}},
                                       GroupDemand{.table = &tables[1], .extent = StateStep{StateStep::Kind::kKeep}}};
    const PublicationPreview preview{store, demands, publication};
    CHECK(preview.Holds(middle.Hash()));
    CHECK_FALSE(preview.Holds(longer.Hash()));
    // The first page is an existing route dependency outside the new publication.
    const CacheKey first{.group_id = 0, .content_hash = ContentHash{middle.hashes.front()}};
    const auto location = store.LocationOf(device, 0, first);
    REQUIRE(location);
    const auto dependency = std::pair{CacheTier::kDevice, *location};
    CHECK(std::ranges::find(preview.Protected(), dependency) != preview.Protected().end());
    CHECK_FALSE(Holds(middle));
    cache.Free(tables);
    const PublicationPreview missing{store, demands, publication};
    CHECK_FALSE(missing.Holds(middle.Hash()));
    CHECK(store.Checkpoints().RecoveryPoints().size() == 1u);

    Publish(middle);
    const auto points = store.Checkpoints().RecoveryPoints();
    const auto existing = std::ranges::find(points, longer.Hash(), &CheckpointTree::RecoveryPoint::hash);
    REQUIRE(existing != points.end());
    CHECK(existing->parent == middle.Hash());
}

TEST_CASE("CheckpointMaterialization.OutputBecomesMaterializedOnlyAtItsComputedFrontier") {
    BlockPool pool{4, {1}};
    auto stats = std::make_shared<CheckpointProductionStats>();
    fsm::CacheProgress progress;
    progress.state_checkpoint_tokens = 16;
    progress.state_checkpoint_blocks.push_back(pool.AcquireBlock(0));
    progress.checkpoint_lifecycle = std::make_shared<CheckpointLifecycle>(stats, 1);
    CHECK_FALSE(progress.TakeMaterializedCheckpoint(12));
    CHECK(pool.NumEmptyLcmBlocks() == 3);
    auto materialized = progress.TakeMaterializedCheckpoint(20);
    REQUIRE(materialized);
    CHECK(materialized->tokens == 16);
    CHECK(materialized->computed_tokens == 20);
    CHECK(stats->allocated == 1u);
    CHECK(stats->materialized == 1u);
    CHECK(stats->published == 0u);
    CHECK_FALSE(progress.TakeMaterializedCheckpoint(24));
    materialized.reset();
    CHECK(stats->cancelled == 1u);
    CHECK(pool.NumEmptyLcmBlocks() == 4);
}

TEST_CASE("CheckpointMaterialization.RetriedPublicationDoesNotDuplicateLifecycleEvents") {
    auto stats = std::make_shared<CheckpointProductionStats>();
    auto output = std::make_shared<CheckpointLifecycle>(stats, 2);
    output->Materialize();
    output->Materialize();
    output->Publish();
    output->Publish();
    output.reset();
    CHECK(stats->allocated == 1u);
    CHECK(stats->extra_blocks == 2u);
    CHECK(stats->materialized == 1u);
    CHECK(stats->published == 1u);
    CHECK(stats->cancelled == 0u);
}

TEST_CASE_METHOD(scheduler_test::Prepared<GdsEviction>, "GdsEviction.FreshLossChargesPublishedProductionOnlyAtCommit") {
    CheckProductionAttribution();
}

TEST_CASE_METHOD(scheduler_test::Prepared<GdsEviction>, "GdsEviction.RejectsFreshRetentionWithoutAdvancingWatermark") {
    Point r4{16}, r8{32};
    Publish(r4);
    Use(r4);
    Publish(r8);
    Fill();
    auto plan = Plan(1);
    REQUIRE(plan);
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
    CHECK_FALSE(Holds(r8));
    CHECK(Holds(r4));
    CHECK_THAT(cache.GdsWatermark(), Catch::Matchers::WithinULP(static_cast<double>(0), 4));
}

TEST_CASE_METHOD(scheduler_test::Prepared<GdsEviction>,
                 "GdsEviction.FailedPressureAndReadOnlyProbesDoNotChangeTheCache") {
    Point r4{16}, r8{32};
    Publish(r4);
    Publish(r8);
    Use(r4);
    Use(r8);
    Fill();
    for (int retry = 0; retry < 3; ++retry) {
        CHECK_FALSE(Plan(12));
        CHECK(cache.Prober().ProbePrefix(r8.hashes).device.num_common_tokens == 32);
        CHECK(Holds(r4));
        CHECK(Holds(r8));
        CHECK_THAT(cache.GdsWatermark(), Catch::Matchers::WithinULP(static_cast<double>(0), 4));
    }
    auto plan = Plan(1);
    REQUIRE(plan);
    CHECK_THAT(plan->gds->stats.watermark, Catch::Matchers::WithinULP(static_cast<double>(0.8), 4));
}

TEST_CASE_METHOD(scheduler_test::Prepared<GdsEviction>, "GdsEviction.PinnedStateCannotBeUsedToFundCapacity") {
    Point r4{16}, r8{32};
    Publish(r4);
    Publish(r8);
    Use(r4);
    Use(r8);
    auto held = CacheCoordinatorTestAccess::MatchPrefix(cache, r8.hashes);
    Fill();
    auto plan = Plan(1);
    REQUIRE(plan);
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
    CHECK_FALSE(Holds(r4));
    CHECK(Holds(r8));
}

TEST_CASE_METHOD(scheduler_test::Prepared<GdsEviction>, "GdsEviction.SamePageTailsUseTokenLineage") {
    Point shorter{17}, longer{19};
    Publish(longer);
    Publish(shorter);
    Use(longer);
    Use(shorter);
    Fill();
    auto plan = Plan(1);
    REQUIRE(plan);
    // Both own a State and a tail block. The deeper point gains only two tokens.
    CHECK(Blocks(*plan) == 2u);
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
    CHECK(Holds(shorter));
    CHECK_FALSE(Holds(longer));
    CHECK_THAT(cache.GdsWatermark(), Catch::Matchers::WithinULP(static_cast<double>(0.25), 4));
}

TEST_CASE_METHOD(scheduler_test::Prepared<GdsEviction>, "GdsEviction.RepeatedPressurePlansReuseResidentDependencies") {
    for (int pages = 1; pages <= 16; ++pages) Publish(Point{pages * kPage});
    Fill();
    for (int repeat = 0; repeat < 8; ++repeat) {
        auto plan = Plan(3);
        REQUIRE(plan);
        CHECK(Blocks(*plan) > 0);
    }
    CHECK_THAT(cache.GdsWatermark(), Catch::Matchers::WithinULP(static_cast<double>(0), 4));
    CheckIndexedRoute(cache, Point{64});
}

TEST_CASE_METHOD(scheduler_test::Prepared<GdsEviction>,
                 "GdsEviction.ResidencyChangesOnlyRefreshAffectedRecoveryPoints") {
    Point r4{16}, r8{32}, branch{32};
    branch.tokens[0] = -1;
    branch.Rehash();
    Publish(r4);
    Publish(r8);
    Publish(branch);
    auto& store = CacheCoordinatorTestAccess::Store(cache);
    const CacheKey key{.group_id = 0, .content_hash = ContentHash{r8.hashes[5]}};
    const auto location = store.LocationOf(device, 0, key);
    REQUIRE(location);
    REQUIRE(CacheCoordinatorTestAccess::EvictAloneInto(cache, 0, *location,
                                                       &CacheEvictor::DeviceEvictionStats::admission, nullptr));
    CHECK_FALSE(ResolveBoundaryRecovery(store, r8.Hash()).ready);
    CHECK(ResolveBoundaryRecovery(store, r4.Hash()).ready);
    CHECK(ResolveBoundaryRecovery(store, branch.Hash()).ready);
    CheckIndexedRoute(cache, r4);
    CheckIndexedRoute(cache, r8);
    CheckIndexedRoute(cache, branch);
    auto replacement = device.AcquireBlock(0);
    cache.GroupPrefixIndex(0).Register(device, replacement, key, 1, 5, CacheBoundaryKind::kChunk, nullptr, nullptr);
    CheckIndexedRoute(cache, r8);
    CHECK(ResolveBoundaryRecovery(store, r8.Hash()).device_ready);
}

TEST_CASE_METHOD(scheduler_test::Prepared<GdsEviction>,
                 "GdsEviction.ClearDropsRangesAndRepublicationHasNoStaleDependencies") {
    const Point point{27};
    Publish(point);
    CheckIndexedRoute(cache, point);
    REQUIRE(cache.ClearCache());
    const auto& store = CacheCoordinatorTestAccess::Store(cache);
    CHECK(cache.GdsStats().dependency_points == 0u);
    CHECK(cache.GdsStats().dependency_ranges == 0u);
    CHECK(cache.GdsStats().dependency_leaves == 0u);
    Publish(point);
    CheckIndexedRoute(cache, point);
    CHECK(ResolveBoundaryRecovery(store, point.Hash()).device_ready);
}

TEST_CASE_METHOD(scheduler_test::Prepared<GdsEviction>, "GdsEviction.MultipleBranchVictimsUpdateSharedRangeCapacity") {
    Point shared{16}, left{32}, right{32};
    right.tokens[16] = -1;
    right.Rehash();
    Publish(shared);
    Publish(left);
    Publish(right);
    Use(shared);
    Use(left);
    Use(right);
    CheckIndexedRoute(cache, shared);
    CheckIndexedRoute(cache, left);
    CheckIndexedRoute(cache, right);
    Fill();
    auto plan = Plan(11);
    REQUIRE(plan);
    CHECK(Blocks(*plan) == 15u);
    CHECK_THAT(plan->gds->stats.watermark, Catch::Matchers::WithinULP(static_cast<double>(0.8), 4));
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
    CHECK_FALSE(Holds(shared));
    CHECK_FALSE(Holds(left));
    CHECK_FALSE(Holds(right));
    CHECK(cache.GdsStats().dependency_ranges == 0u);
}

class GdsWriteBack : public GdsEviction {
protected:
    GdsWriteBack() : GdsEviction(true, false) {}
    TierTransferManager transfers{cache};
    void CompareHostLoss(int incoming_tokens, int resident_tokens, bool reject_incoming, bool fresh) {
        Point incoming{incoming_tokens}, resident{resident_tokens};
        incoming.tokens[0] = 100;
        incoming.Rehash();
        Publish(incoming);
        Publish(resident);
        if (!fresh) Use(incoming);
        Use(resident);
        auto& store = CacheCoordinatorTestAccess::Store(cache);
        auto production = std::make_shared<CheckpointProductionStats>();
        auto receipt = std::make_shared<CheckpointLifecycle>(production, 1);
        receipt->Materialize();
        receipt->Publish();
        store.Checkpoints().AttachProduction(incoming.Hash(), receipt);
        const CacheKey state{.group_id = 1, .content_hash = resident.Hash()};
        {
            auto block = host.AcquireBlock(1);
            cache.Host().CacheHostBlock(block, state, std::nullopt);
        }
        REQUIRE(CacheCoordinatorTestAccess::EvictAloneInto(cache, 1, *store.LocationOf(device, 1, state),
                                                           &CacheEvictor::DeviceEvictionStats::admission, nullptr));
        Fill();
        std::vector<CacheBlockRef> host_pins;
        while (host.NumEmptyLcmBlocks()) host_pins.push_back(host.AcquireBlock(0));
        AdmissionCandidateConstraints constraints{&arena};
        // These history copies remain on Device; pressure asks to release
        // the incoming point, not to migrate the resident point's suffix.
        for (const auto& hash : resident.hashes) {
            const CacheKey key{.group_id = 0, .content_hash = ContentHash{hash}};
            constraints.protected_locations.insert(*store.LocationOf(device, 0, key));
        }
        std::array<BlockPlacementDemand, 2> demand{};
        for (auto& group : demand) group.blocks_by_bucket = {0};
        demand[1].any_bucket_blocks = 1;
        CacheEvictionPlan capacity{device, store.Groups()};
        auto plan = PlanGdsEviction(store, cache.Evictor().GdsRanker(), constraints, demand, capacity, &arena);
        REQUIRE(plan);
        CHECK(cache.GdsStats().logical_evictions == 0u);
        CHECK(production->fresh_rejected == 0u);
        CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
        CHECK(production->fresh_rejected == (fresh && reject_incoming ? 1u : 0u));
        CHECK(production->rejected_extra_blocks == production->fresh_rejected);
        CHECK(production->rejected_unmeasured == production->fresh_rejected);
        auto op = transfers.StartEvictionStores();
        if (reject_incoming)
            CHECK_FALSE(op);
        else {
            REQUIRE(op);
            transfers.CompleteWriteBack(op->op_id);
        }
        CHECK(cache.Prober().ProbePrefix(incoming.hashes).host.num_common_tokens ==
              (reject_incoming ? 0 : incoming_tokens));
        CHECK(cache.Prober().ProbePrefix(resident.hashes).host.num_common_tokens ==
              (reject_incoming ? resident_tokens : 0));
        CHECK(cache.GdsStats().logical_evictions == (fresh ? 0u : 1u));
        CHECK(cache.GdsStats().logical_rejections == (fresh ? 1u : 0u));
        if (fresh) {
            CHECK_THAT(cache.GdsStats().host_watermark, Catch::Matchers::WithinULP(static_cast<double>(0), 4));
        }
        CHECK_THAT(cache.GdsWatermark(), Catch::Matchers::WithinULP(static_cast<double>(0), 4));
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<GdsWriteBack>,
                 "GdsWriteBack.PublicationPreviewProtectsHistoryAvailableOnlyOnHost") {
    const Point point{kPage};
    const auto& store = CacheCoordinatorTestAccess::Store(cache);
    std::vector<BlockTable> tables(2);
    REQUIRE(AdmitForTest(cache, tables, kPage));
    const CheckpointPublication publication{
        .tokens = point.tokens, .prefix_hashes = point.hashes, .first_new_prefix_page = 1, .publish_state = true};
    const std::array demands{GroupDemand{.table = &tables[0]}, GroupDemand{.table = &tables[1]}};
    const PublicationPreview missing{store, demands, publication};
    CHECK_FALSE(missing.Holds(point.Hash()));

    auto history = host.AcquireBlock(0);
    REQUIRE(history);
    cache.Host().CacheHostBlock(history, {.group_id = 0, .content_hash = point.Hash()}, std::nullopt);
    const PublicationPreview preview{store, demands, publication};
    CHECK(preview.Holds(point.Hash()));
    const auto dependency = std::pair{CacheTier::kHost, history->Location()};
    CHECK(std::ranges::find(preview.Protected(), dependency) != preview.Protected().end());
    cache.Free(tables);
}

TEST_CASE_METHOD(scheduler_test::Prepared<GdsWriteBack>, "GdsWriteBack.ZeroWatermarkDemandDoesNotCommitAnEmptyPlan") {
    const Point point{16};
    Publish(point);
    Fill();
    cache.ConfigureEvictionWatermark(std::array<std::int64_t, 2>{0, 0}, 0.95, 1.0);
    cache.ReclaimDeviceCapacity();
    CHECK(cache.GdsStats().committed_plans == 0u);
    CHECK(Holds(point));
}

TEST_CASE_METHOD(scheduler_test::Prepared<GdsWriteBack>,
                 "GdsWriteBack.FreshLossChargesPublishedProductionOnlyAtCommit") {
    CompareHostLoss(16, 32, true, true);
}

TEST_CASE_METHOD(scheduler_test::Prepared<GdsWriteBack>,
                 "GdsWriteBack.WriteBackBecomesRecoverableOnlyAfterAckAndKeepsDeviceSourceUnpinned") {
    Point r4{16}, r8{32};
    Publish(r4);
    Publish(r8);
    Use(r4);
    Use(r8);
    Fill();
    auto plan = Plan(1);
    REQUIRE(plan);
    auto moved = std::move(*plan);
    plan.reset();
    CacheCoordinatorTestAccess::CommitVictims(cache, moved);
    CHECK(cache.GdsStats().committed_plans == 1u);
    CHECK(device.NumEmptyLcmBlocks() == 1);
    auto op = transfers.StartEvictionStores();
    REQUIRE(op);
    CHECK_FALSE(op->source_pinned);
    CHECK(op->transfers.size() == 1u);
    CHECK(cache.Prober().ProbePrefix(r8.hashes).host.num_common_tokens == 16);
    CHECK_THAT(cache.GdsWatermark(), Catch::Matchers::WithinULP(static_cast<double>(0), 4));
    transfers.CompleteWriteBack(op->op_id);
    CHECK(cache.Prober().ProbePrefix(r8.hashes).host.num_common_tokens == 32);
    CHECK(Holds(r4));
    // R8's Host State still needs Device KV. Removing R4 must preserve it.
    Fill();
    auto middle = Plan(1);
    REQUIRE(middle);
    REQUIRE(Blocks(*middle) == 1u);
    CacheCoordinatorTestAccess::CommitVictims(cache, *middle);
    CHECK(Holds(r4));
    auto suffix = transfers.StartEvictionStores();
    REQUIRE(suffix);
    CHECK(cache.Prober().ProbePrefix(r8.hashes).host.num_common_tokens == 16);
    transfers.CompleteWriteBack(suffix->op_id);
    CHECK(cache.Prober().ProbePrefix(r8.hashes).host.num_common_tokens == 32);
    CHECK(cache.GdsStats().logical_evictions == 0u);
    CHECK(cache.GdsStats().committed_plans == 2u);
}

TEST_CASE_METHOD(scheduler_test::Prepared<GdsWriteBack>,
                 "GdsWriteBack.AdmissionPreviewPreservesTheNewPointDuringRequiredMigration") {
    Point r4{16}, r6{24}, r8{32};
    Publish(r4);
    Publish(r8);
    std::vector<BlockTable> tables(2);
    REQUIRE(AdmitForTest(cache, tables, 24));
    Fill();
    const RequestProgress progress{
        .completed_pages =
            CheckpointPublication{.tokens = r6.tokens, .prefix_hashes = r6.hashes, .publish_state = true},
        .num_computed_tokens = 24};
    auto admitted = AdmitForTest(cache, tables, GroupDemand{.extent = DenseGrowth{4}}, progress);
    REQUIRE(admitted);
    CHECK(Holds(r6));
    const auto& store = CacheCoordinatorTestAccess::Store(cache);
    CHECK(ResolveBoundaryRecovery(store, r6.Hash()).ready);
    auto stores = transfers.StartEvictionStores();
    REQUIRE(stores);
    transfers.CompleteWriteBack(stores->op_id);
    CHECK(ResolveBoundaryRecovery(store, r6.Hash()).ready);
    const auto stats = cache.GdsStats();
    CHECK(stats.ready_units + stats.pending_units + stats.broken_units == stats.dependency_points);
    CHECK(stats.host_copies_reserved > 0u);
    cache.Free(tables);
}

TEST_CASE_METHOD(scheduler_test::Prepared<GdsWriteBack>,
                 "GdsWriteBack.PendingWriteBackProtectsSharedHistoryAcrossAdmissions") {
    Point r4{16}, r8{32};
    Publish(r4);
    Publish(r8);
    Use(r4);
    Use(r8);
    Fill();
    auto first = Plan(1);
    REQUIRE(first);
    CacheCoordinatorTestAccess::CommitVictims(cache, *first);
    auto op = transfers.StartEvictionStores();
    REQUIRE(op);
    CHECK_FALSE(op->source_pinned);
    Fill();
    auto second = Plan(1);
    REQUIRE(second);
    REQUIRE(Blocks(*second) == 1u);
    CacheCoordinatorTestAccess::CommitVictims(cache, *second);
    CHECK(Holds(r4));
    auto suffix = transfers.StartEvictionStores();
    REQUIRE(suffix);
    CHECK(cache.Prober().ProbePrefix(r8.hashes).host.num_common_tokens == 16);
    transfers.CompleteWriteBack(op->op_id);
    CHECK(cache.Prober().ProbePrefix(r8.hashes).host.num_common_tokens == 16);
    transfers.CompleteWriteBack(suffix->op_id);
    CHECK(cache.Prober().ProbePrefix(r8.hashes).host.num_common_tokens == 32);
}

TEST_CASE_METHOD(scheduler_test::Prepared<GdsWriteBack>, "GdsWriteBack.ImportedHostStateProtectsSharedDeviceHistory") {
    Point r4{16}, r8{32};
    Publish(r8);
    Use(r8);
    {
        auto metadata = cache.TrackRecoveryMetadata(
            PromptPrefix{.prefix_hashes = r4.hashes, .tokens = r4.tokens, .max_tokens = 16}, 16);
        auto state = host.AcquireBlock(1);
        cache.Host().CacheHostBlock(state, CacheKey{.group_id = 1, .content_hash = r4.Hash()}, std::nullopt);
    }
    REQUIRE(cache.Prober().ProbePrefix(r4.hashes).host.num_common_tokens == 16);
    Fill();
    auto plan = Plan(1);
    REQUIRE(plan);
    CHECK(Blocks(*plan) == 1u);
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
    CHECK(cache.Prober().ProbePrefix(r4.hashes).host.num_common_tokens == 16);
}

TEST_CASE_METHOD(scheduler_test::Prepared<GdsEviction>,
                 "GdsEviction.CancelledImportDropsItsMetadataWithoutChangingResidency") {
    const Point point{19};
    auto& tree = CacheCoordinatorTestAccess::Store(cache).Checkpoints();
    {
        auto metadata = cache.TrackRecoveryMetadata(
            PromptPrefix{.prefix_hashes = point.hashes, .tokens = point.tokens, .max_tokens = 19}, 19);
        CHECK(tree.Size() == 1u);
        CHECK(cache.Prober().ProbePrefix(point.hashes).device.num_common_tokens == 0);
        CHECK_THAT(cache.GdsWatermark(), Catch::Matchers::WithinULP(static_cast<double>(0), 4));
    }
    CHECK(tree.Size() == 0u);
    CHECK(tree.PrefixSegments() == 0u);
}

TEST_CASE_METHOD(scheduler_test::Prepared<GdsWriteBack>, "GdsWriteBack.EvictionCountsOnlyCopiesStillOnTheOtherTier") {
    const Point point{8};
    Publish(point);
    const CacheKey first{.group_id = 0, .content_hash = ContentHash{point.hashes.front()}};
    const CacheKey last{.group_id = 0, .content_hash = ContentHash{point.hashes.back()}};
    for (const auto& key : {first, last}) {
        auto block = host.AcquireBlock(0);
        cache.Host().CacheHostBlock(block, key, std::nullopt);
    }

    REQUIRE(CacheCoordinatorTestAccess::EvictHostCachedBlock(cache, first));
    const auto location = CacheCoordinatorTestAccess::DeviceLocationOf(cache, 0, last);
    REQUIRE(location);
    REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 0, *location));
    CHECK(cache.DeviceEvictions().admission.host_resident == 1u);
    REQUIRE(CacheCoordinatorTestAccess::EvictHostCachedBlock(cache, last));
    CHECK(cache.Evictor().HostEvictions().lru.blocks == 2u);
    CHECK(cache.Evictor().HostEvictions().lru.device_resident == 1u);
}

TEST_CASE_METHOD(scheduler_test::Prepared<GdsWriteBack>,
                 "GdsWriteBack.HostSuffixChangesInvalidateAndRepairIndexedRoutes") {
    const Point point{32};
    Publish(point);
    auto& store = CacheCoordinatorTestAccess::Store(cache);
    const CacheKey seventh{.group_id = 0, .content_hash = ContentHash{point.hashes[6]}};
    const CacheKey eighth{.group_id = 0, .content_hash = ContentHash{point.hashes[7]}};
    {
        auto block = host.AcquireBlock(0);
        cache.Host().CacheHostBlock(block, seventh, std::nullopt);
    }
    REQUIRE(CacheCoordinatorTestAccess::EvictAloneInto(cache, 0, *store.LocationOf(device, 0, seventh),
                                                       &CacheEvictor::DeviceEvictionStats::admission, nullptr));
    CHECK_FALSE(ResolveBoundaryRecovery(store, point.Hash()).ready);
    CheckIndexedRoute(cache, point);
    {
        auto block = host.AcquireBlock(0);
        cache.Host().CacheHostBlock(block, eighth, std::nullopt);
    }
    CHECK(ResolveBoundaryRecovery(store, point.Hash()).ready);
    CHECK_FALSE(ResolveBoundaryRecovery(store, point.Hash()).device_ready);
    CheckIndexedRoute(cache, point);
    REQUIRE(CacheCoordinatorTestAccess::EvictHostCachedBlock(cache, seventh));
    CheckIndexedRoute(cache, point);
    CHECK_FALSE(ResolveBoundaryRecovery(store, point.Hash()).ready);
}

TEST_CASE("PersistentRecovery.SlidingSinkAndPartialTailsMatchKeyBasedRoutes") {
    for (int window : {1, 3, 9}) {
        for (int grain : {1, 2, 4}) {
            auto specs = Specs();
            specs.push_back(CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                                           .sliding_window = window,
                                           .sink_tokens = window >= kPage ? 2 : 0,
                                           .cache_blocks_per_lcm_block = 1,
                                           .block_granularity = grain});
            BlockPool device{128, {1, 1, 1}}, host{128, {1, 1, 1}};
            auto cache = MakeCoordinator(specs, kPage, device, false, &host, nullptr, nullptr, false, true, 0);
            cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({0.25, 0}));
            for (int tokens : {15, 16, 19, 24, 27}) {
                const Point point{tokens};
                PublishPoint(cache, point);
                CheckIndexedRoute(cache, point);
            }
            REQUIRE(cache.ClearCache());
            CHECK(cache.GdsStats().dependency_ranges == 0u);
        }
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<GdsWriteBack>,
                 "GdsWriteBack.HostWithoutCapacityRequiresJointLogicalEviction") {
    Point r4{16}, r8{32};
    Publish(r4);
    Publish(r8);
    Use(r4);
    Use(r8);
    Fill();
    std::vector<CacheBlockRef> host_pins;
    while (host.NumEmptyLcmBlocks() > 0) host_pins.push_back(host.AcquireBlock(0));
    auto plan = Plan(1);
    REQUIRE(plan);
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
    CHECK_FALSE(transfers.StartEvictionStores());
    CHECK(device.NumEmptyLcmBlocks() == 5);
    CHECK_THAT(cache.GdsWatermark(), Catch::Matchers::WithinULP(static_cast<double>(0), 4));
    CHECK(cache.GdsStats().host_watermark > 0);
    CHECK(cache.GdsStats().logical_evictions == 1u);
    CHECK(Holds(r4));
    CHECK(cache.Prober().ProbePrefix(r8.hashes).device.num_common_tokens == 16);
}

TEST_CASE_METHOD(scheduler_test::Prepared<GdsEviction>, "GdsEviction.SupersededRetentionHintDoesNotOverrideDeviceGds") {
    Point r4{16}, r8{32};
    Publish(r4);
    Publish(r8);
    Use(r4);
    Use(r8);
    cache.SetCheckpointDemotion(true);
    const std::array keys{CacheKey{.group_id = 1, .content_hash = r4.Hash()}};
    CHECK(cache.DemoteEntries(keys) == 0);
    Fill();
    auto plan = Plan(1);
    REQUIRE(plan);
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
    CHECK(Holds(r4));
    CHECK_FALSE(Holds(r8));
}

TEST_CASE_METHOD(scheduler_test::Prepared<GdsWriteBack>, "GdsWriteBack.AdmissionProtectsHostHitsBeforeTheyBecomePins") {
    Point hit{16}, other{32};
    other.tokens[0] = 100;
    other.Rehash();
    Publish(hit);
    Publish(other);
    Use(hit);
    Use(other);
    auto& store = CacheCoordinatorTestAccess::Store(cache);
    const CacheKey state{.group_id = 1, .content_hash = hit.Hash()};
    {
        auto block = host.AcquireBlock(1);
        cache.Host().CacheHostBlock(block, state, std::nullopt);
    }
    REQUIRE(CacheCoordinatorTestAccess::EvictAloneInto(cache, 1, *store.LocationOf(device, 1, state),
                                                       &CacheEvictor::DeviceEvictionStats::admission, nullptr));
    Fill();
    std::vector<CacheBlockRef> host_pins;
    while (host.NumEmptyLcmBlocks()) host_pins.push_back(host.AcquireBlock(0));
    auto prefix = cache.Prober().ProbePrefix(hit.hashes);
    std::array<GroupDemand, 2> groups{};
    auto constraints = BuildAdmissionCandidateConstraints(store, groups, std::nullopt, prefix, {}, &arena, nullptr);
    CHECK(constraints.host_protected_locations.contains(*store.LocationOf(host, 1, state)));
    std::array<BlockPlacementDemand, 2> demand{};
    for (auto& group : demand) group.blocks_by_bucket = {0};
    demand[1].any_bucket_blocks = 1;
    CacheEvictionPlan capacity{device, store.Groups()};
    auto plan = PlanGdsEviction(store, cache.Evictor().GdsRanker(), constraints, demand, capacity, &arena);
    REQUIRE(plan);
    auto acquired = CacheCoordinatorTestAccess::MatchPrefix(cache, hit.hashes);
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
    CHECK(acquired.host.num_common_tokens == 16);
    CHECK(cache.GroupPrefixIndex(1).Contains(host, state));
}

TEST_CASE_METHOD(scheduler_test::Prepared<GdsWriteBack>, "GdsWriteBack.HostFullCanCancelCheaperIncomingMigration") {
    CompareHostLoss(16, 32, true, false);
}

TEST_CASE_METHOD(scheduler_test::Prepared<GdsWriteBack>,
                 "GdsWriteBack.HostFullCanEvictCheaperResidentAndReserveMigration") {
    CompareHostLoss(32, 16, false, false);
}

TEST_CASE_METHOD(scheduler_test::Prepared<GdsWriteBack>,
                 "GdsWriteBack.HostPressureRejectsCheaperFreshMigrationWithoutAging") {
    CompareHostLoss(16, 32, true, true);
}

TEST_CASE_METHOD(scheduler_test::Prepared<GdsWriteBack>, "GdsWriteBack.UnreservedWriteBackIsNotARecoveryPromise") {
    Point point{16};
    Publish(point);
    auto& store = CacheCoordinatorTestAccess::Store(cache);
    const CacheKey state{.group_id = 1, .content_hash = point.Hash()};
    CacheEvictor::EvictedSegment optional;
    REQUIRE(CacheCoordinatorTestAccess::EvictAloneInto(cache, 1, *store.LocationOf(device, 1, state),
                                                       &CacheEvictor::DeviceEvictionStats::admission, &optional));
    REQUIRE(optional.members.size() == 1u);
    CHECK(store.PendingHostKeys().contains(state));
    CHECK_FALSE(store.HasReservedHostKey(state));
    CHECK_FALSE(ResolveBoundaryRecovery(store, point.Hash()).pending);
    CHECK(cache.Prober().ProbePrefix(point.hashes).host.num_common_tokens == 0);
}

TEST_CASE_METHOD(scheduler_test::Prepared<GdsWriteBack>,
                 "GdsWriteBack.OverlayChangesBothTiersWithoutChangingTheLiveIndex") {
    Point point{19};
    Publish(point);
    auto& store = CacheCoordinatorTestAccess::Store(cache);
    const CacheKey state{.group_id = 1, .content_hash = point.Hash()};
    RecoveryOverlay overlay;
    overlay.added_host.insert(state);
    overlay.removed_dev.insert(state);
    CHECK(ResolveBoundaryRecovery(store, point.Hash(), &overlay).ready);
    CHECK_FALSE(ResolveBoundaryRecovery(store, point.Hash(), &overlay).device_ready);
    overlay.added_host.erase(state);
    overlay.removed_host.insert(state);
    CHECK_FALSE(ResolveBoundaryRecovery(store, point.Hash(), &overlay).ready);
    CHECK(ResolveBoundaryRecovery(store, point.Hash()).device_ready);
    CHECK(Holds(point));
}

TEST_CASE_METHOD(scheduler_test::Prepared<GdsWriteBack>,
                 "GdsWriteBack.HostOnlyPressureUsesTheSameLogicalRetentionDecision") {
    Point point{16};
    Publish(point);
    Use(point);
    Fill();
    auto migration = Plan(5);
    REQUIRE(migration);
    CacheCoordinatorTestAccess::CommitVictims(cache, *migration);
    auto op = transfers.StartEvictionStores();
    REQUIRE(op);
    transfers.CompleteWriteBack(op->op_id);
    REQUIRE(cache.Prober().ProbePrefix(point.hashes).host.num_common_tokens == 16);
    std::vector<CacheBlockRef> host_pins;
    while (host.NumEmptyLcmBlocks()) host_pins.push_back(host.AcquireBlock(0));
    const std::array<std::uint32_t, 1> groups{1};
    const std::array<std::int32_t, 1> buckets{0};
    const auto before = cache.GdsStats();
    auto allocated = cache.Host().AcquireHostBlocks(groups, buckets);
    REQUIRE(allocated.blocks.size() == 1u);
    CHECK(allocated.blocks[0]);
    CHECK(cache.Prober().ProbePrefix(point.hashes).host.num_common_tokens == 0);
    CHECK(cache.GdsStats().logical_evictions == 1u);
    CHECK(cache.GdsStats().host_watermark > 0);
    CHECK(cache.GdsStats().committed_plans == before.committed_plans + 1);
    CHECK_THAT(cache.GdsWatermark(), Catch::Matchers::WithinULP(static_cast<double>(before.watermark), 4));
}

TEST_CASE_METHOD(scheduler_test::Prepared<GdsWriteBack>,
                 "GdsWriteBack.FailedJointPlanLeavesResidencyAndWatermarksUntouched") {
    Point point{19};
    Publish(point);
    Use(point);
    Fill();
    std::vector<CacheBlockRef> host_pins;
    while (host.NumEmptyLcmBlocks()) host_pins.push_back(host.AcquireBlock(0));
    const auto before = cache.GdsStats();
    auto impossible = Plan(64);
    CHECK_FALSE(impossible);
    CHECK(Holds(point));
    CHECK(cache.GdsStats().logical_evictions == before.logical_evictions);
    CHECK(cache.GdsStats().watermark == before.watermark);
    CHECK(cache.GdsStats().host_watermark == before.host_watermark);
    CHECK_FALSE(transfers.StartEvictionStores());
}

TEST_CASE("GdsCapacityCompleteness.PinnedStateDoesNotReserveUnownedHistory") {
    for (bool write_back : {false, true}) {
        for (bool gds : {false, true}) {
            INFO("write_back=" << write_back << " gds=" << gds);
            BlockPool device{16, {1, 1}}, host{16, {1, 1}};
            auto cache =
                MakeCoordinator(Specs(), kPage, device, false, &host, nullptr, nullptr, !write_back, write_back, 0);
            if (gds) cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({0.25, 0}));
            const Point point{16};
            PublishPoint(cache, point);
            auto state = cache.GroupPrefixIndex(1).Find(device, CacheKey{.group_id = 1, .content_hash = point.Hash()});
            REQUIRE(state);
            std::vector<CacheBlockRef> device_pins, host_pins;
            while (device.NumEmptyLcmBlocks()) device_pins.push_back(device.AcquireBlock(0));
            while (host.NumEmptyLcmBlocks()) host_pins.push_back(host.AcquireBlock(0));
            std::vector<BlockTable> tables(2);
            const auto admission = AdmitForTest(cache, tables, kPage);
            // Legacy write-back keeps the whole segment while its State is
            // held. Its write-through path can already reclaim this history.
            if (!gds && write_back) {
                CHECK_FALSE(admission);
                continue;
            }
            REQUIRE(admission);
            CHECK(cache.GroupPrefixIndex(1).Contains(device, CacheKey{.group_id = 1, .content_hash = point.Hash()}));
            if (gds) {
                CHECK(cache.GdsStats().fallback_blocks > 0u);
                CHECK(cache.GdsStats().fallback_units == 1u);
                CHECK_THAT(cache.GdsWatermark(), Catch::Matchers::WithinULP(static_cast<double>(0), 4));
                CHECK_THAT(cache.GdsStats().host_watermark, Catch::Matchers::WithinULP(static_cast<double>(0), 4));
            }
            TierTransferManager transfers{cache};
            CHECK_FALSE(transfers.StartEvictionStores());
            cache.Free(tables);
        }
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<GdsWriteBack>,
                 "GdsWriteBack.PhysicalFallbackAccountsForSharedLossesAndPreservesProtectedKeys") {
    const Point r4{16}, r8{32};
    Publish(r4);
    Publish(r8);
    auto s4 = cache.GroupPrefixIndex(1).Find(device, CacheKey{.group_id = 1, .content_hash = r4.Hash()});
    auto s8 = cache.GroupPrefixIndex(1).Find(device, CacheKey{.group_id = 1, .content_hash = r8.Hash()});
    REQUIRE(s4);
    REQUIRE(s8);
    Fill();
    std::vector<CacheBlockRef> host_pins;
    while (host.NumEmptyLcmBlocks()) host_pins.push_back(host.AcquireBlock(0));
    auto& store = CacheCoordinatorTestAccess::Store(cache);
    const CacheKey protected_key{.group_id = 0, .content_hash = ContentHash{r4.hashes.front()}};
    AdmissionCandidateConstraints constraints{&arena};
    constraints.protected_locations.insert(*store.LocationOf(device, 0, protected_key));
    std::array<BlockPlacementDemand, 2> demand{};
    for (auto& group : demand) group.blocks_by_bucket = {0};
    demand[1].any_bucket_blocks = 8;
    CacheEvictionPlan impossible{device, store.Groups()};
    CHECK_FALSE(PlanGdsEviction(store, cache.Evictor().GdsRanker(), constraints, demand, impossible, &arena));
    CHECK(cache.GdsStats().fallback_units == 0u);
    CHECK(cache.Prober().ProbePrefix(r8.hashes).device.num_common_tokens == 32);

    demand[1].any_bucket_blocks = 7;
    CacheEvictionPlan capacity{device, store.Groups()};
    auto plan = PlanGdsEviction(store, cache.Evictor().GdsRanker(), constraints, demand, capacity, &arena);
    REQUIRE(plan);
    CHECK(cache.GdsStats().fallback_units == 0u);
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
    CHECK(device.NumEmptyLcmBlocks() == 7);
    CHECK(cache.GroupPrefixIndex(0).Contains(device, protected_key));
    CHECK(Holds(r4));
    CHECK(Holds(r8));
    CHECK(cache.GdsStats().fallback_units == 2u);
    CHECK(cache.GdsStats().fallback_blocks == 7u);
    CHECK_FALSE(ResolveBoundaryRecovery(store, r4.Hash()).Available());
    CHECK_FALSE(ResolveBoundaryRecovery(store, r8.Hash()).Available());
    CHECK_THAT(cache.GdsWatermark(), Catch::Matchers::WithinULP(static_cast<double>(0), 4));
    CHECK_THAT(cache.GdsStats().host_watermark, Catch::Matchers::WithinULP(static_cast<double>(0), 4));
    CHECK_FALSE(transfers.StartEvictionStores());
}

TEST_CASE_METHOD(scheduler_test::Prepared<GdsWriteBack>,
                 "GdsWriteBack.PhysicalFallbackRetainsInitialSafeDeviceReleases") {
    Point a{32}, b{16};
    b.tokens[0] = 100;
    b.Rehash();
    Publish(a);
    Publish(b);
    auto held_state = cache.GroupPrefixIndex(1).Find(device, {.group_id = 1, .content_hash = a.Hash()});
    REQUIRE(held_state);
    std::vector<CacheBlockRef> host_pins;
    const auto publish_host = [&](const CacheKey& key) {
        auto block = host.AcquireBlock(key.group_id);
        cache.Host().CacheHostBlock(block, key, std::nullopt);
        host_pins.push_back(std::move(block));
    };
    for (const auto& hash : b.hashes) publish_host({.group_id = 0, .content_hash = ContentHash{hash}});
    publish_host({.group_id = 1, .content_hash = b.Hash()});
    while (host.NumEmptyLcmBlocks()) host_pins.push_back(host.AcquireBlock(0));
    Fill();

    // B's five Device copies are safe. A's held State prevents ordinary
    // ranking, so one more unit requires the exceptional physical fallback.
    auto plan = Plan(6);
    REQUIRE(plan);
    const auto& result = *plan->gds->tiered;
    CHECK(result.losses == std::vector<ContentHash>{a.Hash()});
    CHECK(result.stats.fallback_blocks == 1u);
    CHECK(result.host_copies.empty());
    CHECK(result.host_removals.empty());
    CHECK(result.fresh_rejections.empty());
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
    CHECK(device.NumEmptyLcmBlocks() == 6);
    CHECK(cache.Prober().ProbePrefix(b.hashes).host.num_common_tokens == 16);
    CHECK_FALSE(ResolveBoundaryRecovery(CacheCoordinatorTestAccess::Store(cache), a.Hash()).Available());
    CHECK_THAT(cache.GdsWatermark(), Catch::Matchers::WithinULP(static_cast<double>(0), 4));
    CHECK_THAT(cache.GdsStats().host_watermark, Catch::Matchers::WithinULP(static_cast<double>(0), 4));
}

TEST_CASE("GdsCapacityCompleteness.EveryFeasibleLegacyAdmissionAlsoFitsGds") {
    for (bool write_back : {false, true}) {
        for (int hold_mask = 0; hold_mask < 8; ++hold_mask) {
            for (int tokens : {4, 16, 40}) {
                bool lru_fits = false;
                for (bool gds : {false, true}) {
                    INFO("write_back=" << write_back << " held=" << hold_mask << " tokens=" << tokens
                                       << " gds=" << gds);
                    BlockPool device{64, {1, 1}}, host{16, {1, 1}};
                    auto cache = MakeCoordinator(Specs(), kPage, device, false, &host, nullptr, nullptr, !write_back,
                                                 write_back, 0);
                    if (gds) cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({0.25, 0}));
                    std::array<Point, 3> points{Point{11}, Point{23}, Point{32}};
                    points[2].tokens.back() = 100;
                    points[2].Rehash();
                    for (const auto& point : points) PublishPoint(cache, point);
                    std::vector<CacheBlockRef> held, device_pins, host_pins;
                    for (std::size_t i = 0; i < points.size(); ++i)
                        if (hold_mask & (1 << i))
                            held.push_back(cache.GroupPrefixIndex(1).Find(
                                device, CacheKey{.group_id = 1, .content_hash = points[i].Hash()}));
                    while (device.NumEmptyLcmBlocks()) device_pins.push_back(device.AcquireBlock(0));
                    while (host.NumEmptyLcmBlocks()) host_pins.push_back(host.AcquireBlock(0));
                    std::vector<BlockTable> tables(2);
                    const auto admission = AdmitForTest(cache, tables, tokens);
                    if (!gds) {
                        lru_fits = admission.has_value();
                    } else if (lru_fits) {
                        CHECK(admission);
                    }
                    cache.Free(tables);
                }
            }
        }
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<GdsWriteBack>,
                 "GdsWriteBack.CompactionMayRemoveADuplicateButNeverTheLastRoute") {
    Point point{16};
    Publish(point);
    auto& store = CacheCoordinatorTestAccess::Store(cache);
    const CacheKey state{.group_id = 1, .content_hash = point.Hash()};
    AdmissionCandidateConstraints constraints{&arena};
    CHECK_FALSE(PlanTieredCompaction(store, constraints, state, &arena));
    {
        auto block = host.AcquireBlock(1);
        cache.Host().CacheHostBlock(block, state, std::nullopt);
    }
    auto safe = PlanTieredCompaction(store, constraints, state, &arena);
    REQUIRE(safe);
    CacheCoordinatorTestAccess::CommitVictims(cache, *safe);
    CHECK_FALSE(Holds(point));
    CHECK(cache.Prober().ProbePrefix(point.hashes).host.num_common_tokens == 16);
    CHECK(cache.GdsStats().logical_evictions == 0u);
    CHECK_FALSE(transfers.StartEvictionStores());
}

TEST_CASE_METHOD(scheduler_test::Prepared<GdsWriteBack>, "GdsWriteBack.SupersededHintDoesNotOverrideHostGds") {
    Point point{16};
    Publish(point);
    const CacheKey key{.group_id = 1, .content_hash = point.Hash()};
    {
        auto block = host.AcquireBlock(1);
        cache.Host().CacheHostBlock(block, key, std::nullopt);
    }
    cache.SetCheckpointDemotion(true);
    CHECK(cache.DemoteEntries(std::span{&key, 1}) == 0);
    CHECK_FALSE(cache.GroupPrefixIndex(1).Inspect(host, key)->metadata.demoted);
    CHECK_FALSE(cache.GroupPrefixIndex(1).Inspect(device, key)->metadata.demoted);
}

class GdsWriteThrough : public GdsEviction {
protected:
    GdsWriteThrough() : GdsEviction(false, true) {}
    TierTransferManager transfers{cache};
};

TEST_CASE("GdsHostPlacement.RejectionsDoNotHideOtherBucketsOrCapacityInTheNextPlan") {
    for (const bool allow_loss : {false, true}) {
        INFO(allow_loss);
        auto specs = Specs();
        specs[0].cache_blocks_per_lcm_block = 2;
        specs[0].shard_count = 2;
        BlockPool device{16, {2, 1}}, host{8, {2, 1}};
        auto cache = MakeCoordinator(specs, kPage, device, false, &host, nullptr, nullptr, false, false, 0);
        cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({0.25, 0}));
        // Only one KV slot in bucket 1 is free. Neither bucket 0 nor State
        // can use it, and all occupied slots have live owners.
        auto kv_pin = host.AcquireBlocksInBuckets(0, std::array<std::int32_t, 1>{0});
        REQUIRE(kv_pin.size() == 1u);
        std::vector<CacheBlockRef> state_pins;
        while (host.NumEmptyLcmBlocks()) state_pins.push_back(host.AcquireBlock(1));
        const std::array<std::uint32_t, 6> groups{1, 1, 0, 0, 1, 0};
        const std::array<std::int32_t, 6> buckets{0, 0, 0, 1, 0, 1};
        const auto allocate = [&](auto group_ids, auto owners) {
            return allow_loss ? cache.Host().AcquireHostBlocks(group_ids, owners)
                              : cache.Host().AcquireHostCopies(group_ids, owners);
        };
        auto placed = allocate(std::span{groups}, std::span{buckets});
        REQUIRE(placed.blocks.size() == groups.size());
        CHECK(placed.stats.allocated == 1u);
        CHECK(placed.stats.unallocated == 5u);
        for (std::size_t i = 0; i < groups.size(); ++i) CHECK(bool(placed.blocks[i]) == (i == 3));
        CHECK(cache.GdsStats().host_copy_rejections == (allow_loss ? 0u : 5u));
        CHECK(cache.GdsStats().logical_evictions == 0u);
        CHECK_THAT(cache.GdsStats().host_watermark, Catch::Matchers::WithinULP(static_cast<double>(0), 4));

        // A refusal belongs to one plan: releasing an owner makes the same
        // group/bucket demand succeed on the next call.
        REQUIRE_FALSE(state_pins.empty());
        state_pins.pop_back();
        auto retry = allocate(std::span{groups}.first(1), std::span{buckets}.first(1));
        REQUIRE(retry.stats.allocated == 1u);
        CHECK(retry.blocks.front());
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<GdsWriteThrough>,
                 "GdsWriteThrough.OptionalCopyCannotEvictAnotherPointsOnlyHostRoute") {
    Point old{16}, incoming{20};
    incoming.tokens[0] = 100;
    incoming.Rehash();
    Publish(old);
    auto copy = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
    REQUIRE(copy);
    REQUIRE(copy->source_pinned);
    transfers.CompleteWriteBack(copy->op_id);
    auto& store = CacheCoordinatorTestAccess::Store(cache);
    const CacheKey key{.group_id = 1, .content_hash = old.Hash()};
    REQUIRE(CacheCoordinatorTestAccess::EvictAloneInto(cache, 1, *store.LocationOf(device, 1, key),
                                                       &CacheEvictor::DeviceEvictionStats::admission, nullptr));
    std::vector<CacheBlockRef> host_pins;
    while (host.NumEmptyLcmBlocks()) host_pins.push_back(host.AcquireBlock(0));
    Publish(incoming);
    auto optional = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
    if (optional) transfers.CompleteWriteBack(optional->op_id);
    CHECK(Holds(incoming));
    CHECK(cache.Prober().ProbePrefix(old.hashes).host.num_common_tokens == 16);
    CHECK(cache.GdsStats().logical_evictions == 0u);
    CHECK(cache.GdsStats().host_copy_rejections > 0u);
}

TEST_CASE("GdsHostPlacement.SuccessfulSegmentsAndRollbackPreserveDeviceHeldMixedTierState") {
    for (const bool allow_loss : {false, true}) {
        for (const bool prefix : {false, true}) {
            INFO("allow_loss=" << allow_loss << " prefix=" << prefix);
            auto specs = Specs();
            specs.push_back(specs.back());
            BlockPool device{64, {1, 1, 1}}, host{7, {1, 1, 1}};
            auto cache = MakeCoordinator(specs, kPage, device, false, &host, nullptr, nullptr, false, false, 0);
            cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({0.25, 0}));
            const Point old{16};
            Point other{20};
            other.tokens[0] = 100;
            other.Rehash();
            PublishPoint(cache, old);
            PublishPoint(cache, other);
            const CacheKey required{.group_id = 1, .content_hash = old.Hash()};
            std::vector<CacheKey> copies{required};
            for (const auto& hash : old.hashes) copies.push_back({.group_id = 0, .content_hash = ContentHash{hash}});
            for (const std::uint32_t group : {1u, 2u})
                copies.push_back({.group_id = group, .content_hash = other.Hash()});
            for (const auto& key : copies) {
                auto block = host.AcquireBlock(key.group_id);
                REQUIRE(block);
                cache.Host().CacheHostBlock(block, key, std::nullopt);
            }
            auto& store = CacheCoordinatorTestAccess::Store(cache);
            REQUIRE(CacheCoordinatorTestAccess::EvictAloneInto(cache, required.group_id,
                                                               *store.LocationOf(device, required.group_id, required),
                                                               &CacheEvictor::DeviceEvictionStats::admission, nullptr));
            // State is split across tiers. A live Device State owner forbids
            // logical loss even when Host placement is allowed to choose it.
            auto held = cache.GroupPrefixIndex(2).Find(device, {.group_id = 2, .content_hash = old.Hash()});
            REQUIRE(held);
            REQUIRE(ResolveBoundaryRecovery(store, old.Hash()).ready);
            REQUIRE_FALSE(ResolveBoundaryRecovery(store, old.Hash()).device_ready);
            const std::array<std::uint32_t, 11> groups{};
            const std::array<std::int32_t, 11> buckets{};
            const std::array<std::size_t, 3> ends{2, 7, 11};
            // Six copies are redundant. After two successful rows, a five-row
            // segment must roll back. The final four fit unless prefix stops.
            auto selected =
                PlanTieredHostAllocation(store, cache.Evictor().GdsRanker(), groups, buckets, ends, allow_loss, prefix);
            std::vector<bool> expected(groups.size(), !prefix);
            std::fill(expected.begin(), expected.begin() + 2, true);
            std::fill(expected.begin() + 2, expected.begin() + 7, false);
            CHECK(selected.accepted == expected);
            CHECK(selected.accepted_segments == (prefix ? 1u : 2u));
            REQUIRE(selected.plan->host_removals.size() == (prefix ? 2u : 6u));
            CHECK(selected.plan->device_removals.empty());
            CHECK(selected.plan->losses.empty());
            CHECK(selected.plan->fresh_rejections.empty());
            CHECK_THAT(selected.plan->stats.watermark, Catch::Matchers::WithinULP(static_cast<double>(0), 4));
            CHECK_THAT(selected.plan->stats.host_watermark, Catch::Matchers::WithinULP(static_cast<double>(0), 4));
            CHECK(selected.plan->stats.host_copy_rejections == (allow_loss ? 0u : prefix ? 9u : 5u));
            for (const auto& key : copies) CHECK(cache.Host().ContainsHostCachedBlock(key));

            std::pmr::monotonic_buffer_resource arena;
            auto victims = TieredVictims(selected.plan, &arena);
            CacheCoordinatorTestAccess::CommitVictims(cache, victims);
            CHECK(cache.Host().ContainsHostCachedBlock(required));
            CHECK(host.NumEmptyLcmBlocks() == (prefix ? 2 : 6));
            CHECK(cache.Prober().ProbePrefix(old.hashes).host.num_common_tokens == 16);
            CHECK(cache.Prober().ProbePrefix(other.hashes).device.num_common_tokens == 20);
            CheckIndexedRoute(cache, old);
            CheckIndexedRoute(cache, other);
            CHECK(cache.GdsStats().logical_evictions == 0u);
            CHECK(cache.GdsStats().logical_rejections == 0u);
        }
    }
}

TEST_CASE("GdsHostPlacement.OptionalRowsRespectPackedParentsAndBucketsAfterRollback") {
    auto specs = Specs();
    specs[0].cache_blocks_per_lcm_block = 2;
    specs[0].shard_count = 2;
    BlockPool device{16, {2, 1}}, host{2, {2, 1}};
    auto cache = MakeCoordinator(specs, kPage, device, false, &host, nullptr, nullptr, false, false, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({0.25, 0}));
    const Point point{16};
    PublishPoint(cache, point);
    const CacheKey state{.group_id = 1, .content_hash = point.Hash()};
    {
        const std::array<std::int32_t, 2> buckets{0, 1};
        auto blocks = host.AcquireBlocksInBuckets(0, buckets);
        REQUIRE(blocks.size() == 2u);
        for (std::size_t i = 0; i < blocks.size(); ++i)
            cache.Host().CacheHostBlock(blocks[i], {.group_id = 0, .content_hash = ContentHash{point.hashes[i]}},
                                        std::nullopt);
        auto block = host.AcquireBlock(1);
        REQUIRE(block);
        cache.Host().CacheHostBlock(block, state, std::nullopt);
    }
    auto& store = CacheCoordinatorTestAccess::Store(cache);
    REQUIRE(CacheCoordinatorTestAccess::EvictAloneInto(cache, 1, *store.LocationOf(device, 1, state),
                                                       &CacheEvictor::DeviceEvictionStats::admission, nullptr));
    const std::array<std::uint32_t, 3> groups{0, 1, 0};
    const std::array<std::int32_t, 3> buckets{0, 0, 1};
    // The first accepted KV row occupies half a parent. Removing the other
    // duplicate cannot fund State, but can fund the last row's other bucket.
    auto placed = cache.Host().AcquireHostCopies(groups, buckets);
    REQUIRE(placed.blocks.size() == 3u);
    REQUIRE(placed.blocks[0]);
    CHECK_FALSE(placed.blocks[1]);
    REQUIRE(placed.blocks[2]);
    CHECK(store.Groups()[0].Allocator().BucketOf(placed.blocks[0]->Location()) == 0);
    CHECK(store.Groups()[0].Allocator().BucketOf(placed.blocks[2]->Location()) == 1);
    CHECK(placed.blocks[0]->Location().lcm_block_id == placed.blocks[2]->Location().lcm_block_id);
    CHECK(placed.stats.allocated == 2u);
    CHECK(placed.stats.unallocated == 1u);
    CHECK(host.NumEmptyLcmBlocks() == 0);
    CHECK(cache.Host().ContainsHostCachedBlock(state));
    CHECK(cache.Prober().ProbePrefix(point.hashes).host.num_common_tokens == 16);
    CheckIndexedRoute(cache, point);
    CHECK(cache.GdsStats().host_copy_rejections == 1u);
    CHECK(cache.GdsStats().logical_evictions == 0u);
    CHECK_THAT(cache.GdsStats().host_watermark, Catch::Matchers::WithinULP(static_cast<double>(0), 4));
}

TEST_CASE_METHOD(scheduler_test::Prepared<GdsWriteThrough>,
                 "GdsWriteThrough.SourceRemainsPinnedUntilAckAndCopiesAreNotResubmitted") {
    Point point{19};
    Publish(point);
    auto copy = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
    REQUIRE(copy);
    CHECK(copy->source_pinned);
    CHECK_FALSE(transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication));
    Fill();
    CHECK_FALSE(Plan(1));
    transfers.CompleteWriteBack(copy->op_id);
    auto plan = Plan(1);
    REQUIRE(plan);
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
    CHECK(cache.GdsStats().logical_evictions == 0u);
    CHECK_FALSE(transfers.StartEvictionStores());
    CHECK(ResolveBoundaryRecovery(CacheCoordinatorTestAccess::Store(cache), point.Hash()).ready);
}

TEST_CASE("CheckpointMaterialization.TailResumeAndExtraOutputFailureKeepTheSameTarget") {
    const std::array groups{
        CacheGroupConfig{.group_id = "state", .attn_kind = AttnKind::kState},
        CacheGroupConfig{
            .group_id = "window", .attn_kind = AttnKind::kSlidingWindow, .sliding_window_tokens = 5, .sink_tokens = 2}};
    const auto interior = PlanCheckpointMaterialization(16, 8, 12, 0, 16, 4, {true}, groups);
    CHECK(interior.NeedsExtraOutput());
    CHECK(interior.checkpoint_offset == 8);
    CHECK(interior.groups[0].extra_blocks == 1);
    CHECK(interior.groups[1].history_begin == 12);
    CHECK(interior.groups[1].history_end == 16);
    CHECK(interior.groups[1].sink_end == 2);
    const auto fallback = interior.WithoutExtraOutput();
    CHECK(fallback.target_tokens == 16);
    CHECK(fallback.chunk_tokens == 8);
    CHECK_FALSE(fallback.NeedsExtraOutput());
    CHECK(fallback.groups[0].extra_blocks == 0);
    CHECK(fallback.groups[1].history_begin == 12);
    const auto tail_resume = PlanCheckpointMaterialization(16, 9, 12, 0, 16, 4, {true}, groups);
    CHECK(tail_resume.chunk_tokens == 7);
    CHECK_FALSE(tail_resume.NeedsExtraOutput());
    const auto budget_cut = PlanCheckpointMaterialization(24, 8, 15, 0, 16, 4, {true}, groups);
    CHECK(budget_cut.chunk_tokens == 12);
    CHECK_FALSE(budget_cut.NeedsExtraOutput());
}

class GdsSafeDeviceCopies : public scheduler_test::Fixture,
                            public scheduler_test::Parameter<std::tuple<bool, bool, bool>> {};

const auto kGdsSafeDeviceCopiesCases = scheduler_test::NumberedCases<GdsSafeDeviceCopies::ParamType>(
    std::array{std::tuple{false, false, false}, std::tuple{false, false, true}, std::tuple{false, true, false},
               std::tuple{false, true, true}, std::tuple{true, false, false}, std::tuple{true, false, true},
               std::tuple{true, true, false}, std::tuple{true, true, true}});

PARAMETERIZED_TEST_CASE(GdsSafeDeviceCopies, ReclaimsExistingRouteBeforeMigrationOrLogicalLoss, "TierModes") {
    const auto [write_back, full_host, fresh] = GetParam();
    BlockPool device{64, {1, 1}}, host{64, {1, 1}};
    auto cache = MakeCoordinator(Specs(), kPage, device, false, &host, nullptr, nullptr, false, write_back, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({0.25, 0}));
    Point a{32}, b{16};
    b.tokens[0] = 100;
    b.Rehash();
    PublishPoint(cache, a);
    PublishPoint(cache, b);
    if (!fresh)
        for (const auto* point : {&a, &b}) {
            auto used = CacheCoordinatorTestAccess::MatchPromptPrefix(
                cache, PromptPrefix{.prefix_hashes = point->hashes,
                                    .tokens = point->tokens,
                                    .max_tokens = static_cast<std::int32_t>(point->tokens.size())});
            REQUIRE(used.device.num_common_tokens == std::ssize(point->tokens));
        }

    std::vector<CacheBlockRef> host_pins;
    const auto publish_host = [&](const CacheKey& key) {
        auto block = host.AcquireBlock(key.group_id);
        cache.Host().CacheHostBlock(block, key, std::nullopt);
        if (full_host) host_pins.push_back(std::move(block));
    };
    for (const auto& hash : b.hashes) publish_host({.group_id = 0, .content_hash = ContentHash{hash}});
    const CacheKey b_state{.group_id = 1, .content_hash = b.Hash()};
    publish_host(b_state);
    // A's same-key copy is insufficient: the later Host history is missing.
    // The deeper candidate must be rejected before finding B's complete route.
    const CacheKey a_history{.group_id = 0, .content_hash = ContentHash{a.hashes[5]}};
    publish_host(a_history);
    if (full_host)
        while (host.NumEmptyLcmBlocks()) host_pins.push_back(host.AcquireBlock(0));
    auto& store = CacheCoordinatorTestAccess::Store(cache);
    RecoveryOverlay trial;
    trial.removed_dev.insert(a_history);
    REQUIRE_FALSE(ResolveBoundaryRecovery(store, a.Hash(), &trial).Available());

    std::vector<CacheBlockRef> device_pins;
    while (device.NumEmptyLcmBlocks()) device_pins.push_back(device.AcquireBlock(0));
    std::pmr::monotonic_buffer_resource arena;
    AdmissionCandidateConstraints constraints{&arena};
    std::array<BlockPlacementDemand, 2> demand{};
    for (auto& group : demand) group.blocks_by_bucket = {0};
    demand[1].any_bucket_blocks = 1;
    auto plan = PlanTieredDeviceEviction(store, cache.Evictor().GdsRanker(), constraints, demand, &arena);
    REQUIRE(plan);
    const auto& result = *plan->gds->tiered;
    CHECK(result.losses.empty());
    CHECK(result.host_copies.empty());
    CHECK(result.host_removals.empty());
    CHECK(result.fresh_rejections.empty());
    REQUIRE(result.device_removals.size() == 1u);
    CHECK(result.device_removals[0].key == b_state);
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
    CHECK(cache.Prober().ProbePrefix(a.hashes).device.num_common_tokens == 32);
    CHECK(cache.Prober().ProbePrefix(b.hashes).host.num_common_tokens == 16);
    CHECK_FALSE(store.Groups()[1].Index().Contains(device, b_state));
    CHECK(store.Groups()[1].Index().Contains(host, b_state));
    CHECK(device.NumEmptyLcmBlocks() >= 1);
    CHECK_THAT(cache.GdsWatermark(), Catch::Matchers::WithinULP(static_cast<double>(0), 4));
    CHECK_THAT(cache.GdsStats().host_watermark, Catch::Matchers::WithinULP(static_cast<double>(0), 4));
    CHECK(cache.GdsStats().logical_rejections == 0u);
    CHECK(cache.GdsStats().logical_evictions == 0u);
}

TEST_CASE("GdsCost.ValidatesExplicitCoefficientsAndWidensTokenArithmetic") {
    CHECK_THROWS_AS(PrefixCacheEvictionConfig::Parse("gds", std::nullopt), std::invalid_argument);
    CHECK_THROWS_AS(PrefixCacheEvictionConfig::Gds({0, 1}), std::invalid_argument);
    CHECK_THROWS_AS(PrefixCacheEvictionConfig::Gds({1, -1}), std::invalid_argument);
    CHECK_THROWS_AS(PrefixCacheEvictionConfig::Gds({std::numeric_limits<double>::infinity(), 0}),
                    std::invalid_argument);
    CHECK_THROWS_AS(PrefixCacheEvictionConfig::Gds({1, std::numeric_limits<double>::quiet_NaN()}),
                    std::invalid_argument);
    const PrefillCost cost{1, 2};
    CHECK_THAT(cost.Between(1000000, 1000001),
               Catch::Matchers::WithinULP(static_cast<double>(1 + 2.0 * 2000001 / 200000), 4));
}

TEST_CASE_METHOD(scheduler_test::Prepared<GdsWriteBack>,
                 "GdsWriteBack.DiscardingPlannedEvictionReleasesTieredPlanThroughCustomDeleter") {
    std::weak_ptr<const TieredGdsPlan> weak_plan;
    {
        auto raw_plan = std::make_shared<TieredGdsPlan>();
        raw_plan->stats.watermark = 3.5;
        raw_plan->stats.committed_plans = 1;
        weak_plan = raw_plan;
        PlannedEviction discarded = TieredVictims(std::move(raw_plan), &arena);
        REQUIRE(discarded.gds);
        CHECK_FALSE(weak_plan.expired());
    }
    CHECK(weak_plan.expired());
    CHECK_THAT(cache.GdsWatermark(), Catch::Matchers::WithinULP(static_cast<double>(0.0), 4));
    CHECK(cache.GdsStats().committed_plans == 0u);
}

}  // namespace
}  // namespace tokenspeed::test
