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

#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include "scheduler_test.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory_resource>
#include <numeric>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#include "cache/coordinator/gds_planner.h"
#include "cache/coordinator/gds_rank_worker.h"
#include "cache/coordinator/gds_tiered.h"
#include "cache/coordinator/recovery_route.h"
#include "cache/coordinator/tier_eviction_planner.h"
#include "cache/prefix/prefix_hasher.h"
#include "cache/prefix/prefix_mutation.h"
#include "cache_test_access.h"

namespace tokenspeed::test {
namespace {

constexpr std::int32_t kPage = 4;

struct TestChain {
    std::vector<std::int32_t> tokens;
    std::vector<std::string> hashes;

    static TestChain Make(std::int32_t seed_base, std::int32_t num_pages) {
        TestChain chain;
        chain.tokens.resize(static_cast<std::size_t>(num_pages) * kPage);
        std::iota(chain.tokens.begin(), chain.tokens.end(), seed_base);
        ContentHash prior;
        for (std::int32_t p = 0; p < num_pages; ++p) {
            prior = HashPrefixPage(std::span{chain.tokens}.subspan(static_cast<std::size_t>(p) * kPage, kPage), prior);
            chain.hashes.push_back(prior.ToString());
        }
        return chain;
    }

    TestChain Prefix(std::int32_t num_pages) const {
        TestChain out;
        out.tokens.assign(tokens.begin(), tokens.begin() + num_pages * kPage);
        out.hashes.assign(hashes.begin(), hashes.begin() + num_pages);
        return out;
    }

    ContentHash Hash() const { return ContentHash{hashes.back()}; }
};

std::vector<CacheGroupSpec> HybridSpecs() {
    return {{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPage},
            {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0}};
}

void PublishChain(CacheCoordinator& cache, const TestChain& chain) {
    std::vector<BlockTable> tables(cache.NumGroups());
    auto admitted = AdmitForTest(cache, tables, static_cast<std::int32_t>(chain.tokens.size()));
    REQUIRE(admitted);
    cache.CacheCompletedBlocks(
        tables,
        RequestProgress{.completed_pages = CompletedPages{.tokens = chain.tokens,
                                                          .prefix_hashes = chain.hashes,
                                                          .publish_state = true,
                                                          .boundary_kind = CacheBoundaryKind::kEndpoint},
                        .num_computed_tokens = static_cast<std::int32_t>(chain.tokens.size())},
        admitted->access_epoch);
    cache.Free(tables);
}

void CopyChainToHost(CacheCoordinator& cache, BlockPool& host, const TestChain& chain) {
    for (const auto& h : chain.hashes) {
        const CacheKey kv_key{.group_id = 0, .content_hash = ContentHash{h}};
        if (!cache.Host().ContainsHostCachedBlock(kv_key)) {
            auto blk = host.AcquireBlock(0);
            cache.Host().CacheHostBlock(blk, kv_key, std::nullopt);
        }
    }
    const CacheKey state_key{.group_id = 1, .content_hash = chain.Hash()};
    if (!cache.Host().ContainsHostCachedBlock(state_key)) {
        auto blk = host.AcquireBlock(1);
        cache.Host().CacheHostBlock(blk, state_key, std::nullopt);
    }
}

void CopyChainToDisk(CacheCoordinator& cache, BlockPool& disk, const TestChain& chain) {
    for (const auto& h : chain.hashes) {
        const CacheKey kv_key{.group_id = 0, .content_hash = ContentHash{h}};
        if (!cache.Disk().ContainsDiskCachedBlock(kv_key)) {
            auto blk = disk.AcquireBlock(0);
            cache.Disk().CacheDiskBlock(blk, kv_key, {});
        }
    }
    const CacheKey state_key{.group_id = 1, .content_hash = chain.Hash()};
    if (!cache.Disk().ContainsDiskCachedBlock(state_key)) {
        auto blk = disk.AcquireBlock(1);
        cache.Disk().CacheDiskBlock(blk, state_key, {});
    }
}

std::vector<CacheBlockRef> DrainEmptyBlocks(BlockPool& pool) {
    std::vector<CacheBlockRef> pins;
    while (pool.NumEmptyLcmBlocks() > 0) {
        pins.push_back(pool.AcquireBlock(0));
    }
    return pins;
}

TEST_CASE("GdsAsyncRankerTest.ConfigDivisorValidation") {
    const PrefillCost valid_cost{1.0, 0.0};
    CHECK_NOTHROW(PrefixCacheEvictionConfig::Gds(valid_cost, {}, 1024.0, 64.0));
    CHECK_NOTHROW(PrefixCacheEvictionConfig::Gds(valid_cost, {}, 1.5, 2.0));

    CHECK_THROWS_AS(PrefixCacheEvictionConfig::Gds(valid_cost, {}, 1.0, 64.0), std::invalid_argument);
    CHECK_THROWS_AS(PrefixCacheEvictionConfig::Gds(valid_cost, {}, 0.5, 64.0), std::invalid_argument);
    CHECK_THROWS_AS(PrefixCacheEvictionConfig::Gds(valid_cost, {}, 1024.0, 1.0), std::invalid_argument);
    CHECK_THROWS_AS(PrefixCacheEvictionConfig::Gds(valid_cost, {}, std::numeric_limits<double>::quiet_NaN(), 64.0),
                    std::invalid_argument);
    CHECK_THROWS_AS(PrefixCacheEvictionConfig::Gds(valid_cost, {}, 1024.0, std::numeric_limits<double>::infinity()),
                    std::invalid_argument);
}

TEST_CASE("GdsAsyncRankerTest.UnifiedReplicaAwareOrderingHostDiskUnbacked") {
    const auto specs = HybridSpecs();
    BlockPool device{64, {1, 1}};
    BlockPool host{64, {1, 1}};
    BlockPool disk{64, {1, 1}};
    auto cache =
        MakeCoordinator(specs, kPage, device, false, &host, &disk, nullptr, false, /*write_back_evictions=*/true, 0);
    // Use explicit divisors K_host = 100.0, K_disk = 10.0 and tiny Disk block cost so benefit stays clearly positive.
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}, {0.01, 0.01}, 100.0, 10.0));

    const auto host_backed = TestChain::Make(100, 3);
    const auto disk_backed = TestChain::Make(200, 3);
    const auto unbacked = TestChain::Make(300, 3);

    PublishChain(cache, host_backed);
    PublishChain(cache, disk_backed);
    PublishChain(cache, unbacked);
    CopyChainToHost(cache, host, host_backed);
    CopyChainToDisk(cache, disk, disk_backed);

    auto& store = CacheCoordinatorTestAccess::Store(cache);
    auto snap = cache.Evictor().GdsRanker()->SyncAndSnapshot();
    REQUIRE(snap);
    REQUIRE(snap->device_ranked.size() == 3u);

    // Unified device_ranked must order kHostBacked < kDiskBacked < kUnbacked for equal-length checkpoints.
    CHECK(snap->device_ranked[0].hash == host_backed.Hash());
    CHECK(snap->device_ranked[0].kind == GdsActionKind::kHostBacked);
    CHECK(snap->device_ranked[1].hash == disk_backed.Hash());
    CHECK(snap->device_ranked[1].kind == GdsActionKind::kDiskBacked);
    CHECK(snap->device_ranked[2].hash == unbacked.Hash());
    CHECK(snap->device_ranked[2].kind == GdsActionKind::kUnbacked);
    CHECK(snap->device_ranked[0].score < snap->device_ranked[1].score);
    CHECK(snap->device_ranked[1].score < snap->device_ranked[2].score);

    // Under Device pressure, the Host-backed checkpoint's Device copies are released first
    // without losing any checkpoint or advancing the Device watermark.
    auto pins = DrainEmptyBlocks(device);
    std::pmr::monotonic_buffer_resource arena;
    AdmissionCandidateConstraints constraints{&arena};
    auto demands = EmptyBlockDemands(store);
    demands[0].any_bucket_blocks = 2;
    auto plan = PlanTieredDeviceEviction(store, cache.Evictor().GdsRanker(), constraints, demands, &arena);
    REQUIRE(plan.has_value());
    REQUIRE((plan->gds && plan->gds->tiered));
    CHECK_THAT(plan->gds->tiered->stats.watermark, Catch::Matchers::WithinULP(static_cast<double>(0.0), 4));
    CHECK(plan->gds->tiered->stats.logical_evictions == 0u);
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);

    // Host-backed point's Device State was released, while unbacked remains untouched on Device.
    CHECK_FALSE(
        store.Groups()[1].Index().Contains(device, CacheKey{.group_id = 1, .content_hash = host_backed.Hash()}));
    CHECK(store.Groups()[1].Index().Contains(device, CacheKey{.group_id = 1, .content_hash = unbacked.Hash()}));
}

TEST_CASE("GdsAsyncRankerTest.UnifiedQueueHotBackedCanOutrankCheapColdUnbacked") {
    const auto specs = HybridSpecs();
    BlockPool device{64, {1, 1}};
    BlockPool host{64, {1, 1}};
    auto cache =
        MakeCoordinator(specs, kPage, device, false, &host, nullptr, nullptr, false, /*write_back_evictions=*/false, 0);
    // With K_host = 2.0 and a positive quadratic term, a long Host-backed checkpoint has higher
    // effective score C(0, 32) / 2.0 / s than a short unbacked checkpoint C(0, 4) / s.
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({0.01, 1000.0}, {}, 2.0, 64.0));

    const auto short_unbacked = TestChain::Make(100, 1);
    const auto long_host_backed = TestChain::Make(500, 8);
    PublishChain(cache, short_unbacked);
    PublishChain(cache, long_host_backed);
    CopyChainToHost(cache, host, long_host_backed);

    auto snap = cache.Evictor().GdsRanker()->SyncAndSnapshot();
    REQUIRE(snap);
    REQUIRE(snap->device_ranked.size() == 2u);

    // In the unified queue, the cheap unbacked checkpoint ranks lower than the much higher-value Host-backed one.
    CHECK(snap->device_ranked[0].hash == short_unbacked.Hash());
    CHECK(snap->device_ranked[0].kind == GdsActionKind::kUnbacked);
    CHECK(snap->device_ranked[1].hash == long_host_backed.Hash());
    CHECK(snap->device_ranked[1].kind == GdsActionKind::kHostBacked);
    CHECK(snap->device_ranked[0].score < snap->device_ranked[1].score);
}

TEST_CASE("GdsAsyncRankerTest.StaleSnapshotInterceptsPinLostHostCopyAndNewSharedBranch") {
    const auto specs = HybridSpecs();
    BlockPool device{64, {1, 1}};
    BlockPool host{64, {1, 1}};
    auto cache =
        MakeCoordinator(specs, kPage, device, false, &host, nullptr, nullptr, false, /*write_back_evictions=*/false, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}));

    // 3 checkpoints before freezing the snapshot:
    // - A: Host-backed (lowest score), will be PINNED on Device while snapshot is stale.
    // - B: Host-backed (second lowest), its Host backup will be EVICTED while snapshot is stale.
    // - D_parent: unbacked, will gain a new child D_child while snapshot is stale (making D_parent's KV shared).
    // - E: unbacked fallback candidate that remains freely evictable.
    const auto chain_a = TestChain::Make(100, 2);
    const auto chain_b = TestChain::Make(200, 2);
    const auto chain_d_full = TestChain::Make(300, 4);
    const auto chain_d_parent = chain_d_full.Prefix(2);
    const auto chain_e = TestChain::Make(400, 2);

    PublishChain(cache, chain_a);
    PublishChain(cache, chain_b);
    PublishChain(cache, chain_d_parent);
    PublishChain(cache, chain_e);
    CopyChainToHost(cache, host, chain_a);
    CopyChainToHost(cache, host, chain_b);

    auto& store = CacheCoordinatorTestAccess::Store(cache);
    // Flush & publish the clean snapshot BEFORE entering the frozen round.
    REQUIRE(cache.Evictor().GdsRanker()->SyncAndSnapshot());

    // Pin the round to the snapshot BEFORE live mutations happen!
    const auto round_guard = cache.BeginPlanningRound(/*flush_on_end=*/true);

    // 1. Live mutation: pin chain_a's State & KV blocks on Device.
    auto pin_a_state = store.Groups()[1].Index().Find(device, CacheKey{.group_id = 1, .content_hash = chain_a.Hash()});
    auto pin_a_kv0 =
        store.Groups()[0].Index().Find(device, CacheKey{.group_id = 0, .content_hash = ContentHash{chain_a.hashes[0]}});
    auto pin_a_kv1 =
        store.Groups()[0].Index().Find(device, CacheKey{.group_id = 0, .content_hash = ContentHash{chain_a.hashes[1]}});
    REQUIRE((pin_a_state && pin_a_kv0 && pin_a_kv1));

    // 2. Live mutation: evict chain_b's Host State copy (snapshot still thinks chain_b is kHostBacked!).
    REQUIRE(CacheCoordinatorTestAccess::EvictHostCachedBlock(cache,
                                                             CacheKey{.group_id = 1, .content_hash = chain_b.Hash()}));

    // 3. Live mutation: publish child checkpoint chain_d_full under chain_d_parent (snapshot still thinks
    //    chain_d_parent is a leaf owning its 2 KV pages exclusively!).
    PublishChain(cache, chain_d_full);

    // Drain remaining free Device blocks and request 2 KV blocks under the stale snapshot.
    auto filler = DrainEmptyBlocks(device);
    std::pmr::monotonic_buffer_resource arena;
    AdmissionCandidateConstraints constraints{&arena};
    // Protect chain_e's first KV block to also verify protected_locations interception.
    const auto prot_loc =
        store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{chain_e.hashes[0]}});
    REQUIRE(prot_loc.has_value());
    constraints.protected_locations.insert(*prot_loc);

    auto demands = EmptyBlockDemands(store);
    demands[0].any_bucket_blocks = 2;
    auto plan = PlanTieredDeviceEviction(store, cache.Evictor().GdsRanker(), constraints, demands, &arena);
    REQUIRE(plan.has_value());

    // Collect every victim location planned on Device.
    std::unordered_set<CacheBlockLocation, CacheBlockLocationHash> victim_locs;
    for (const auto& set : plan->victims) {
        for (const auto& m : set.members) victim_locs.insert(m.location);
    }

    // Invariant 1: No pinned block of chain_a is ever selected.
    const auto loc_a_state = store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = chain_a.Hash()});
    const auto loc_a_kv0 =
        store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{chain_a.hashes[0]}});
    const auto loc_a_kv1 =
        store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{chain_a.hashes[1]}});
    REQUIRE((loc_a_state && loc_a_kv0 && loc_a_kv1));
    CHECK_FALSE(victim_locs.contains(*loc_a_state));
    CHECK_FALSE(victim_locs.contains(*loc_a_kv0));
    CHECK_FALSE(victim_locs.contains(*loc_a_kv1));

    // Invariant 2: Protected location of chain_e is never selected.
    CHECK_FALSE(victim_locs.contains(*prot_loc));

    // Invariant 3: chain_b (whose Host backup vanished while snapshot was stale) must NOT be treated
    // as a safe copy release.
    const auto loc_b_state = store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = chain_b.Hash()});
    REQUIRE(loc_b_state.has_value());
    CHECK_FALSE(victim_locs.contains(*loc_b_state));

    // Invariant 4: Shared prefix KV of chain_d_parent (now required by chain_d_full) must NOT be evicted
    // while chain_d_full survives.
    const auto loc_d_kv0 =
        store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{chain_d_parent.hashes[0]}});
    const auto loc_d_kv1 =
        store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{chain_d_parent.hashes[1]}});
    REQUIRE((loc_d_kv0.has_value() && loc_d_kv1.has_value()));
    const auto loc_d_child_state =
        store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = chain_d_full.Hash()});
    REQUIRE(loc_d_child_state.has_value());
    if (!victim_locs.contains(*loc_d_child_state)) {
        CHECK_FALSE(victim_locs.contains(*loc_d_kv0));
        CHECK_FALSE(victim_locs.contains(*loc_d_kv1));
    }

    // Committing the plan must succeed cleanly with zero pinned/broken invariants.
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
    CHECK(CacheCoordinatorTestAccess::BoundaryTreeMismatches(cache).empty());
}

TEST_CASE("GdsAsyncRankerTest.MirroredRanksPinExactEpochDeterministically") {
    const auto specs = HybridSpecs();
    BlockPool dev0{64, {1, 1}}, host0{64, {1, 1}};
    BlockPool dev1{64, {1, 1}}, host1{64, {1, 1}};
    auto rank0 =
        MakeCoordinator(specs, kPage, dev0, false, &host0, nullptr, nullptr, false, /*write_back_evictions=*/true, 0);
    auto rank1 =
        MakeCoordinator(specs, kPage, dev1, false, &host1, nullptr, nullptr, false, /*write_back_evictions=*/true, 0);
    const auto gds_cfg = PrefixCacheEvictionConfig::Gds({0.5, 0.01});
    rank0.ConfigureEviction(gds_cfg);
    rank1.ConfigureEviction(gds_cfg);

    const std::array chains{TestChain::Make(100, 3), TestChain::Make(200, 4), TestChain::Make(300, 2),
                            TestChain::Make(400, 5)};
    for (const auto& c : chains) {
        PublishChain(rank0, c);
        PublishChain(rank1, c);
    }
    CopyChainToHost(rank0, host0, chains[0]);
    CopyChainToHost(rank1, host1, chains[0]);

    auto& store0 = CacheCoordinatorTestAccess::Store(rank0);
    auto& store1 = CacheCoordinatorTestAccess::Store(rank1);

    // Flush the same logical epoch on both ranks.
    const std::uint64_t target_epoch = rank0.Evictor().GdsRanker()->FlushAsync();
    REQUIRE(rank1.Evictor().GdsRanker()->FlushAsync() == target_epoch);

    // Intentionally push rank0 ahead with an extra mutation batch and wait for it to finish,
    // while keeping target_epoch inside rank0's ring buffer.
    const auto extra_chain = TestChain::Make(900, 2);
    PublishChain(rank0, extra_chain);
    const auto newer_epoch = rank0.Evictor().GdsRanker()->SyncAndSnapshot()->epoch;
    REQUIRE(newer_epoch > target_epoch);

    // SnapshotAt(target_epoch) on both ranks must return bit-identical rankings despite rank0
    // having already completed newer_epoch!
    auto snap0 = rank0.Evictor().GdsRanker()->SnapshotAt(target_epoch);
    auto snap1 = rank1.Evictor().GdsRanker()->SnapshotAt(target_epoch);
    REQUIRE((snap0 && snap1));
    CHECK(snap0->epoch == target_epoch);
    CHECK(snap1->epoch == target_epoch);
    REQUIRE(snap0->device_ranked.size() == snap1->device_ranked.size());
    for (std::size_t i = 0; i < snap0->device_ranked.size(); ++i) {
        CHECK(snap0->device_ranked[i].hash == snap1->device_ranked[i].hash);
        CHECK(snap0->device_ranked[i].kind == snap1->device_ranked[i].kind);
        CHECK_THAT(snap0->device_ranked[i].score,
                   Catch::Matchers::WithinULP(static_cast<double>(snap1->device_ranked[i].score), 4));
        CHECK(snap0->device_ranked[i].sequence == snap1->device_ranked[i].sequence);
    }

    // Now synchronize extra_chain onto rank1 as well, and verify full BeginRound/Plan/Commit matches bit-for-bit.
    PublishChain(rank1, extra_chain);
    REQUIRE(rank1.Evictor().GdsRanker()->SyncAndSnapshot()->epoch == newer_epoch);

    auto pins0 = DrainEmptyBlocks(dev0);
    auto pins1 = DrainEmptyBlocks(dev1);
    {
        const auto g0 = rank0.BeginPlanningRound(/*flush_on_end=*/true);
        const auto g1 = rank1.BeginPlanningRound(/*flush_on_end=*/true);
        std::pmr::monotonic_buffer_resource a0, a1;
        AdmissionCandidateConstraints c0{&a0}, c1{&a1};
        auto d0 = EmptyBlockDemands(store0);
        auto d1 = EmptyBlockDemands(store1);
        d0[0].any_bucket_blocks = 5;
        d1[0].any_bucket_blocks = 5;
        auto p0 = PlanTieredDeviceEviction(store0, rank0.Evictor().GdsRanker(), c0, d0, &a0);
        auto p1 = PlanTieredDeviceEviction(store1, rank1.Evictor().GdsRanker(), c1, d1, &a1);
        REQUIRE((p0.has_value() && p1.has_value()));
        REQUIRE(p0->gds->tiered->device_removals.size() == p1->gds->tiered->device_removals.size());
        for (std::size_t i = 0; i < p0->gds->tiered->device_removals.size(); ++i) {
            CHECK(p0->gds->tiered->device_removals[i].key == p1->gds->tiered->device_removals[i].key);
            CHECK(p0->gds->tiered->device_removals[i].group == p1->gds->tiered->device_removals[i].group);
        }
        CHECK_THAT(p0->gds->tiered->stats.watermark,
                   Catch::Matchers::WithinULP(static_cast<double>(p1->gds->tiered->stats.watermark), 4));
        CHECK_THAT(p0->gds->tiered->stats.host_watermark,
                   Catch::Matchers::WithinULP(static_cast<double>(p1->gds->tiered->stats.host_watermark), 4));
        CacheCoordinatorTestAccess::CommitVictims(rank0, *p0);
        CacheCoordinatorTestAccess::CommitVictims(rank1, *p1);
    }
    CHECK_THAT(store0.Checkpoints().Watermark(),
               Catch::Matchers::WithinULP(static_cast<double>(store1.Checkpoints().Watermark()), 4));
    CHECK_THAT(store0.Checkpoints().HostWatermark(),
               Catch::Matchers::WithinULP(static_cast<double>(store1.Checkpoints().HostWatermark()), 4));
}

TEST_CASE("GdsAsyncRankerTest.LeafEvictionPromotesParentIntoUnifiedHeap") {
    const auto specs = HybridSpecs();
    BlockPool device{32, {1, 1}};
    auto cache = MakeCoordinator(specs, kPage, device, false, nullptr, nullptr, nullptr, false, false, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}));

    // Publish R1 (2 pages) and descendant R2 (4 pages) on the same prefix lineage.
    // R1 starts as an interior checkpoint (exclusive KV = 0, only 1 State block).
    const auto chain_full = TestChain::Make(100, 4);
    const auto chain_r1 = chain_full.Prefix(2);
    PublishChain(cache, chain_r1);
    PublishChain(cache, chain_full);

    auto& store = CacheCoordinatorTestAccess::Store(cache);
    REQUIRE(cache.Evictor().GdsRanker()->SyncAndSnapshot());

    auto pins = DrainEmptyBlocks(device);
    // Demand 4 KV blocks: R2 only owns 2 exclusive KV pages, so the planner MUST drop R2,
    // dynamically promote R1 (now owning its 2 KV pages), and then drop R1 — all with 0 fallback blocks!
    std::pmr::monotonic_buffer_resource arena;
    AdmissionCandidateConstraints constraints{&arena};
    auto demands = EmptyBlockDemands(store);
    demands[0].any_bucket_blocks = 4;
    auto plan = PlanTieredDeviceEviction(store, cache.Evictor().GdsRanker(), constraints, demands, &arena);
    REQUIRE(plan.has_value());
    REQUIRE((plan->gds && plan->gds->tiered));
    CHECK(plan->gds->tiered->stats.fallback_blocks == 0u);
    CHECK(plan->gds->tiered->stats.logical_evictions + plan->gds->tiered->stats.logical_rejections == 2u);
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
    CHECK(device.NumEmptyLcmBlocks() == 6);  // 4 KV + 2 State blocks released
}

TEST_CASE("GdsAsyncRankerTest.PlanTieredHostAllocationSyncRetryPreviewMatchesCommit") {
    const auto specs = HybridSpecs();
    BlockPool device{64, {1, 1}};
    BlockPool host{12, {1, 1}};
    auto cache =
        MakeCoordinator(specs, kPage, device, false, &host, nullptr, nullptr, false, /*write_back_evictions=*/true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}));

    // Establish an empty initial snapshot, then enter a round so snapshot lags behind newly cached Host blocks.
    REQUIRE(cache.Evictor().GdsRanker()->SyncAndSnapshot());
    const auto round_guard = cache.BeginPlanningRound(/*flush_on_end=*/true);

    // Publish 3 independent 3-page chains and copy them to Host (filling all 12 Host blocks!).
    for (int i = 0; i < 3; ++i) {
        const auto c = TestChain::Make(100 * (i + 1), 3);
        PublishChain(cache, c);
        CopyChainToHost(cache, host, c);
    }
    REQUIRE(host.NumEmptyLcmBlocks() == 0);

    // Ask for 2 boundaries (each 2 KV + 1 State = 3 rows, total 6 rows) while the round-start snapshot is empty.
    // PlanTieredHostAllocation must detect pending events, run SyncAndSnapshot(), and produce identical
    // preview (NumHostBoundariesThatFit) and commit (AcquireHostBoundaries) counts.
    const std::vector<std::uint32_t> groups{0, 0, 1, 0, 0, 1};
    const std::vector<std::int32_t> buckets{0, 0, 0, 0, 0, 0};
    const std::vector<HostCache::HostSegmentRows> boundaries{{.first_row = 0, .past_end_row = 3},
                                                             {.first_row = 3, .past_end_row = 6}};

    const std::size_t preview_count = cache.Host().NumHostBoundariesThatFit(groups, buckets, boundaries);
    CHECK(preview_count == 2u);

    auto batch = cache.Host().AcquireHostBoundaries(groups, buckets, boundaries);
    CHECK(batch.stats.allocated == 6u);
    CHECK(batch.stats.unallocated == 0u);
    CHECK(CacheCoordinatorTestAccess::BoundaryTreeMismatches(cache).empty());
}

TEST_CASE("GdsAsyncRankerTest.BoundaryRecoveryReflectsEvictionsAndGdsStats") {
    const auto specs = HybridSpecs();
    BlockPool device{64, {1, 1}};
    BlockPool host{64, {1, 1}};
    auto cache =
        MakeCoordinator(specs, kPage, device, false, &host, nullptr, nullptr, false, /*write_back_evictions=*/true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}));

    const auto c1 = TestChain::Make(100, 3);
    const auto c2 = TestChain::Make(200, 3);
    PublishChain(cache, c1);
    PublishChain(cache, c2);
    CopyChainToHost(cache, host, c1);

    auto& store = CacheCoordinatorTestAccess::Store(cache);
    const auto loc_c1_state = store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = c1.Hash()});
    REQUIRE(loc_c1_state.has_value());
    REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *loc_c1_state));

    const auto loc_c2_kv0 =
        store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{c2.hashes[0]}});
    REQUIRE(loc_c2_kv0.has_value());
    REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 0, *loc_c2_kv0));

    const auto r1 = ResolveBoundaryRecovery(store, c1.Hash());
    CHECK(r1.ready);
    CHECK_FALSE(r1.device_ready);

    const auto r2 = ResolveBoundaryRecovery(store, c2.Hash());
    CHECK_FALSE(r2.ready);
    CHECK_FALSE(r2.device_ready);

    const auto stats = cache.GdsStats();
    CHECK(stats.ready_units == 1u);
    CHECK(stats.device_ready_units == 0u);
    CHECK(stats.broken_units == 1u);
    CHECK(stats.dependency_points == 2u);
}

TEST_CASE("GdsAsyncRankerTest.PromotedNonStrictLeafParentDoesNotBreakLowerTierChildOnWbFailure") {
    const auto specs = HybridSpecs();
    BlockPool device{32, {1, 1}};
    BlockPool host{16, {1, 1}};
    auto cache =
        MakeCoordinator(specs, kPage, device, false, &host, nullptr, nullptr, false, /*write_back_evictions=*/true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}));

    // Lineage: parent P (2 pages) -> child C (4 pages).
    const auto chain_c = TestChain::Make(100, 4);
    const auto chain_p = chain_c.Prefix(2);
    // Independent fallback chain so the Device demand can be satisfied cleanly once P's shared KV is protected.
    const auto chain_other = TestChain::Make(500, 4);
    PublishChain(cache, chain_p);
    PublishChain(cache, chain_c);
    PublishChain(cache, chain_other);

    // Back ONLY C's exclusive suffix (pages 2, 3) and C's State on Host, so C still relies on P's Device KV
    // prefix (pages 0, 1).
    for (std::size_t p = 2; p < chain_c.hashes.size(); ++p) {
        auto blk = host.AcquireBlock(0);
        cache.Host().CacheHostBlock(blk, CacheKey{.group_id = 0, .content_hash = ContentHash{chain_c.hashes[p]}},
                                    std::nullopt);
    }
    {
        auto blk = host.AcquireBlock(1);
        cache.Host().CacheHostBlock(blk, CacheKey{.group_id = 1, .content_hash = chain_c.Hash()}, std::nullopt);
    }
    // Pin all remaining Host capacity so WB migration of promoted parent P MUST fail!
    auto host_pins = DrainEmptyBlocks(host);
    auto dev_pins = DrainEmptyBlocks(device);

    auto& store = CacheCoordinatorTestAccess::Store(cache);
    REQUIRE(cache.Evictor().GdsRanker()->SyncAndSnapshot());

    // Request 4 KV blocks on Device:
    // 1. C's kHostBacked releases C's State + pages 2,3 (2 KV blocks) and promotes P as a non-strict-leaf.
    // 2. P attempts WB migration of pages 0,1 to Host -> fails (Host full/pinned) -> falls back to logical drop.
    // 3. P MUST NOT drop pages 0,1 (shared with live Host child C); it may drop only P's own State, and the
    //    remaining 2 KV blocks come from chain_other.
    std::pmr::monotonic_buffer_resource arena;
    AdmissionCandidateConstraints constraints{&arena};
    auto demands = EmptyBlockDemands(store);
    demands[0].any_bucket_blocks = 4;
    auto plan = PlanTieredDeviceEviction(store, cache.Evictor().GdsRanker(), constraints, demands, &arena);
    REQUIRE(plan.has_value());
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);

    // Child C's recovery route must remain intact (pages 0,1 still on Device, pages 2,3 + State on Host)!
    CHECK(store.Groups()[0].Index().Contains(device,
                                             CacheKey{.group_id = 0, .content_hash = ContentHash{chain_p.hashes[0]}}));
    CHECK(store.Groups()[0].Index().Contains(device,
                                             CacheKey{.group_id = 0, .content_hash = ContentHash{chain_p.hashes[1]}}));
    CHECK(ResolveBoundaryRecovery(store, chain_c.Hash()).Available());
    CHECK(CacheCoordinatorTestAccess::BoundaryTreeMismatches(cache).empty());
}

TEST_CASE("GdsAsyncRankerTest.PostDropHostCleanupPreservesLiveLowerTierDescendantHostKv") {
    const auto specs = HybridSpecs();
    BlockPool device{32, {1, 1}};
    BlockPool host{32, {1, 1}};
    // WB disabled so Device eviction of P goes straight to logical drop -> markCheckpointDropped(P) ->
    // evictCheckpointExclusiveHostBlocks(P).
    auto cache =
        MakeCoordinator(specs, kPage, device, false, &host, nullptr, nullptr, false, /*write_back_evictions=*/false, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}));

    // Lineage: parent P (2 pages) -> child C (4 pages).
    const auto chain_c = TestChain::Make(100, 4);
    const auto chain_p = chain_c.Prefix(2);
    PublishChain(cache, chain_p);
    PublishChain(cache, chain_c);
    // Put full C (pages 0..3 + C State) on Host, and evict C off Device so C lives ONLY on Host
    // (making P's lower-tier reachability come exclusively from descendant C!).
    CopyChainToHost(cache, host, chain_c);
    auto& store = CacheCoordinatorTestAccess::Store(cache);
    {
        const auto c_state = store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = chain_c.Hash()});
        REQUIRE(c_state.has_value());
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *c_state));
        for (std::size_t p = 2; p < chain_c.hashes.size(); ++p) {
            const auto kv_loc =
                store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{chain_c.hashes[p]}});
            REQUIRE(kv_loc.has_value());
            REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 0, *kv_loc));
        }
    }

    REQUIRE(cache.Evictor().GdsRanker()->SyncAndSnapshot());
    auto dev_pins = DrainEmptyBlocks(device);

    // Demand 1 State block on Device to logically drop P (Device-only State).
    std::pmr::monotonic_buffer_resource arena;
    AdmissionCandidateConstraints constraints{&arena};
    auto demands = EmptyBlockDemands(store);
    demands[1].any_bucket_blocks = 1;
    auto plan = PlanTieredDeviceEviction(store, cache.Evictor().GdsRanker(), constraints, demands, &arena);
    REQUIRE(plan.has_value());
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);

    // P's Host KV prefix (pages 0,1) is still needed by live Host descendant C and MUST NOT be evicted!
    CHECK(
        cache.Host().ContainsHostCachedBlock(CacheKey{.group_id = 0, .content_hash = ContentHash{chain_p.hashes[0]}}));
    CHECK(
        cache.Host().ContainsHostCachedBlock(CacheKey{.group_id = 0, .content_hash = ContentHash{chain_p.hashes[1]}}));
    CHECK(ResolveBoundaryRecovery(store, chain_c.Hash()).Available());
    CHECK(CacheCoordinatorTestAccess::BoundaryTreeMismatches(cache).empty());
}

TEST_CASE("GdsAsyncRankerTest.ConsumeUnbackedUnitDoesNotPartiallyEvictPageWithPinnedGroup") {
    // 2 Full KV groups (groups 0 and 1) + 1 State group (group 2).
    const std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPage},
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPage},
        {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    BlockPool device{32, {1, 1, 1}};
    BlockPool host{32, {1, 1, 1}};
    auto cache =
        MakeCoordinator(specs, kPage, device, false, &host, nullptr, nullptr, false, /*write_back_evictions=*/true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}));

    // Publish chain A (2 pages, lower score -> popped first) and chain B (4 pages, fallback victim).
    const auto chain_a = TestChain::Make(100, 2);
    const auto chain_b = TestChain::Make(300, 4);
    PublishChain(cache, chain_a);
    PublishChain(cache, chain_b);

    auto& store = CacheCoordinatorTestAccess::Store(cache);
    REQUIRE(cache.Evictor().GdsRanker()->SyncAndSnapshot());

    // Protect group 1 on chain A's leaf page (page 1), leaving group 0 on page 1 and both groups on page 0
    // unprotected. Neither group 0 on page 1 nor either group on page 0 may be removed from Device.
    const auto prot_g1_p1 =
        store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = ContentHash{chain_a.hashes[1]}});
    REQUIRE(prot_g1_p1.has_value());

    auto dev_pins = DrainEmptyBlocks(device);
    std::pmr::monotonic_buffer_resource arena;
    AdmissionCandidateConstraints constraints{&arena};
    constraints.protected_locations.insert(*prot_g1_p1);

    auto demands = EmptyBlockDemands(store);
    demands[0].any_bucket_blocks = 2;
    auto plan = PlanTieredDeviceEviction(store, cache.Evictor().GdsRanker(), constraints, demands, &arena);
    REQUIRE(plan.has_value());
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);

    // Group 0 on page 1 and both groups on ancestor page 0 of chain A must remain intact on Device
    // (no partial-page eviction and no ancestor eviction ahead of a protected leaf page).
    CHECK(store.Groups()[0].Index().Contains(device,
                                             CacheKey{.group_id = 0, .content_hash = ContentHash{chain_a.hashes[1]}}));
    CHECK(store.Groups()[1].Index().Contains(device,
                                             CacheKey{.group_id = 1, .content_hash = ContentHash{chain_a.hashes[1]}}));
    CHECK(store.Groups()[0].Index().Contains(device,
                                             CacheKey{.group_id = 0, .content_hash = ContentHash{chain_a.hashes[0]}}));
    CHECK(store.Groups()[1].Index().Contains(device,
                                             CacheKey{.group_id = 1, .content_hash = ContentHash{chain_a.hashes[0]}}));
    CHECK(ResolveBoundaryRecovery(store, chain_a.Hash()).Available());
    CHECK(CacheCoordinatorTestAccess::BoundaryTreeMismatches(cache).empty());
}

TEST_CASE("GdsAsyncRankerTest.HostRollbackRestoresPromotedHostHeapAndTrace") {
    const auto specs = HybridSpecs();
    BlockPool device{64, {1, 1}};
    // Tight Host pool: 8 blocks total = 2 (HP pages 0,1) + 1 (HP state) + 2 (HC pages 2,3) + 1 (HC state)
    // + 2 (1-page high-score HH: 1 KV + 1 State) -> 0 free Host blocks.
    BlockPool host{8, {1, 1}};
    auto cache =
        MakeCoordinator(specs, kPage, device, false, &host, nullptr, nullptr, false, /*write_back_evictions=*/true, 0);
    // Super-linear prefill cost so a long checkpoint has higher benefit/block than a short one.
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({0.01, 10.0}));

    // Host lineage: HP (2 pages) -> HC (3 pages) on Host only (evict their Device copies).
    const auto chain_hc = TestChain::Make(100, 3);
    const auto chain_hp = chain_hc.Prefix(2);
    // Pin a high-score Host block occupying the remaining Host capacity so WB for a 4-page incoming chain
    // can evict HC (promoting HP onto promoted_host_ and appending to trace_), then still fails to fund
    // and must roll back!
    PublishChain(cache, chain_hp);
    PublishChain(cache, chain_hc);
    CopyChainToHost(cache, host, chain_hp);
    CopyChainToHost(cache, host, chain_hc);
    auto& store = CacheCoordinatorTestAccess::Store(cache);
    // Remove HP and HC from Device so they are Host-only checkpoints.
    {
        for (const auto& h : {chain_hc.Hash(), chain_hp.Hash()}) {
            const auto loc = store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = h});
            REQUIRE(loc.has_value());
            REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *loc));
        }
        for (auto it = chain_hc.hashes.rbegin(); it != chain_hc.hashes.rend(); ++it) {
            const auto loc = store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{*it}});
            REQUIRE(loc.has_value());
            REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 0, *loc));
        }
    }
    // Pin the remaining 3 Host blocks so Host has 0 free blocks and max evictable Host blocks (HC + HP) = 5.
    auto host_pins = DrainEmptyBlocks(host);
    REQUIRE(host_pins.size() == 3u);

    // Publish an incoming Device chain needing 6 Host blocks (1 State + 5 KV > 5 evictable Host blocks!)
    // to satisfy a 6-block Device demand. Attempting WB for this chain will pop HC, promote HP into
    // promoted_host_, pop HP, append Host trace observations, fail to fit 6 blocks in 5 evictable Host
    // slots, and call rollbackHostState()!
    const auto chain_dev_big = TestChain::Make(500, 6);
    PublishChain(cache, chain_dev_big);
    REQUIRE(cache.Evictor().GdsRanker()->SyncAndSnapshot());

    auto dev_pins = DrainEmptyBlocks(device);
    std::pmr::monotonic_buffer_resource arena;
    AdmissionCandidateConstraints constraints{&arena};
    auto demands = EmptyBlockDemands(store);
    demands[0].any_bucket_blocks = 6;
    auto plan = PlanTieredDeviceEviction(store, cache.Evictor().GdsRanker(), constraints, demands, &arena);
    REQUIRE(plan.has_value());
    REQUIRE((plan->gds && plan->gds->tiered));

    // Verify rolled-back Host eviction observations for HC and HP did NOT leak into trace_!
    for (const auto& obs : plan->gds->tiered->trace) {
        if (obs.tier == CacheTier::kHost) {
            CHECK(obs.hash != chain_hc.Hash());
            CHECK(obs.hash != chain_hp.Hash());
        }
    }
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
    // Both HC and HP must remain completely intact on Host after rollback!
    CHECK(ResolveBoundaryRecovery(store, chain_hc.Hash()).Available());
    CHECK(ResolveBoundaryRecovery(store, chain_hp.Hash()).Available());
    CHECK(CacheCoordinatorTestAccess::BoundaryTreeMismatches(cache).empty());

    // Now test rollbackHostState() followed immediately by a second fundHost() on the SAME consumer:
    // Segment 0 asks for 6 Host rows (exceeds the 5 evictable Host blocks -> pops HC, promotes HP into
    // promoted_host_, pops HP, fails, and rolls back). Segment 1 (prefix = false) then asks for 2 Host
    // rows -> must pop HC cleanly (NOT a stale promoted HP while HC is live!) and leave HP intact!
    REQUIRE(cache.Evictor().GdsRanker()->SyncAndSnapshot());
    const std::vector<std::uint32_t> groups{0, 0, 0, 0, 0, 0, 0, 0};
    const std::vector<std::int32_t> buckets{0, 0, 0, 0, 0, 0, 0, 0};
    const std::vector<std::size_t> segment_ends{6, 8};
    auto host_alloc = PlanTieredHostAllocation(store, cache.Evictor().GdsRanker(), groups, buckets, segment_ends,
                                               /*allow_logical_loss=*/true, /*prefix=*/false);
    REQUIRE(host_alloc.plan);
    CHECK(host_alloc.accepted_segments == 1u);
    CHECK_FALSE(host_alloc.accepted[0]);
    CHECK(host_alloc.accepted[6]);
    CHECK(host_alloc.accepted[7]);
    // Only HC should be lost and observed in trace_; HP must NOT be evicted or present in trace_!
    CHECK(host_alloc.plan->losses.size() == 1u);
    CHECK(host_alloc.plan->losses[0] == chain_hc.Hash());
    for (const auto& obs : host_alloc.plan->trace) {
        CHECK(obs.hash != chain_hp.Hash());
    }
}

TEST_CASE("GdsAsyncRankerTest.MirrorStateRecyclesAndCompactsErasedBoundaryNodes") {
    const auto specs = HybridSpecs();
    BlockPool device{2500, {1, 1}};
    auto cache = MakeCoordinator(specs, kPage, device, false, nullptr, nullptr, nullptr, false, false, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}));
    auto& store = CacheCoordinatorTestAccess::Store(cache);

    auto evict_chain = [&](const TestChain& c) {
        if (const auto loc = store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = c.Hash()})) {
            REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *loc));
        }
        for (auto it = c.hashes.rbegin(); it != c.hashes.rend(); ++it) {
            if (const auto loc =
                    store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{*it}})) {
                REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 0, *loc));
            }
        }
    };

    // Phase 1: High churn of 1,500 distinct 2-page chains (3,000 boundaries) published & evicted one by one.
    // Free-list recycling must keep bnode_table_size O(1) rather than growing to 3,000.
    for (int i = 0; i < 1500; ++i) {
        const auto c = TestChain::Make(10000 + i * 100, 2);
        PublishChain(cache, c);
        evict_chain(c);
    }
    auto snap1 = cache.Evictor().GdsRanker()->SyncAndSnapshot();
    REQUIRE(snap1);
    CHECK(snap1->total_boundary_nodes == 0u);
    CHECK(snap1->bnode_table_size < 64u);

    // Phase 2: Transient spike of 650 concurrent 2-page chains (1,300 live boundaries > compaction threshold 1,024),
    // followed by evicting all except 1 chain. Compaction must shrink bnode_table_size back down!
    std::vector<TestChain> spike;
    spike.reserve(650);
    for (int i = 0; i < 650; ++i) {
        spike.push_back(TestChain::Make(500000 + i * 100, 2));
        PublishChain(cache, spike.back());
    }
    auto snap_peak = cache.Evictor().GdsRanker()->SyncAndSnapshot();
    REQUIRE(snap_peak);
    CHECK(snap_peak->total_boundary_nodes == 1300u);

    for (std::size_t i = 1; i < spike.size(); ++i) {
        evict_chain(spike[i]);
    }
    auto snap_after = cache.Evictor().GdsRanker()->SyncAndSnapshot();
    REQUIRE(snap_after);
    CHECK(snap_after->total_boundary_nodes == 2u);
    CHECK(snap_after->bnode_table_size < 64u);
    CHECK(snap_after->total_checkpoints == 1u);
}

TEST_CASE("GdsAsyncRankerTest.SlidingWindowGroupRouteAvailabilityAndHostUsage") {
    // 1 Full KV group (group 0) + 1 non-replayable SWA group (group 1, window = 2 pages = 8 tokens)
    // + 1 State group (group 2).
    const std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPage},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 2 * kPage,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = kPage},
        {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    BlockPool device{64, {1, 1, 1}};
    BlockPool host{64, {1, 1, 1}};
    auto cache =
        MakeCoordinator(specs, kPage, device, false, &host, nullptr, nullptr, false, /*write_back_evictions=*/true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}));

    // Publish 4-page chain (16 tokens; active SWA window covers pages 2 and 3).
    const auto chain = TestChain::Make(100, 4);
    PublishChain(cache, chain);
    // Copy Full KV (group 0), SWA KV (group 1), and State (group 2) to Host.
    for (const auto& h : chain.hashes) {
        for (std::uint32_t g : {0u, 1u}) {
            auto blk = host.AcquireBlock(g);
            cache.Host().CacheHostBlock(blk, CacheKey{.group_id = g, .content_hash = ContentHash{h}}, std::nullopt);
        }
    }
    {
        auto blk = host.AcquireBlock(2);
        cache.Host().CacheHostBlock(blk, CacheKey{.group_id = 2, .content_hash = chain.Hash()}, std::nullopt);
    }

    auto& store = CacheCoordinatorTestAccess::Store(cache);
    // Case A: Evict the SWA block (group 1) at page 3 (inside the active window) from Device ONLY.
    // Full KV (group 0) and State (group 2) remain on Device, and page 3 is still backed on Host.
    const auto swa_dev_p3 =
        store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = ContentHash{chain.hashes[3]}});
    REQUIRE(swa_dev_p3.has_value());
    REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *swa_dev_p3));

    auto snap_a = cache.Evictor().GdsRanker()->SyncAndSnapshot();
    REQUIRE(snap_a);
    const auto meta_a = snap_a->ckpt_meta.find(chain.Hash());
    REQUIRE(meta_a != snap_a->ckpt_meta.end());
    CHECK_FALSE(meta_a->second.device_ready);
    CHECK(meta_a->second.available);
    // Checkpoint must be ranked in host_ranked, and page 3 must NOT be misclassified as host_unused!
    const bool in_host_ranked = std::any_of(snap_a->host_ranked.begin(), snap_a->host_ranked.end(),
                                            [&](const GdsRankedUnit& u) { return u.hash == chain.Hash(); });
    CHECK(in_host_ranked);
    const bool p3_marked_unused = std::any_of(
        snap_a->host_unused.begin(), snap_a->host_unused.end(), [&](const GdsRankSnapshot::HostUnusedEntry& e) {
            return e.hash == ContentHash{chain.hashes[3]} && e.group_id == GdsRankSnapshot::kAllGroups;
        });
    CHECK_FALSE(p3_marked_unused);

    // Case B: Now also evict the SWA block (group 1) at page 3 from Host -> route is completely broken!
    REQUIRE(CacheCoordinatorTestAccess::EvictHostCachedBlock(
        cache, CacheKey{.group_id = 1, .content_hash = ContentHash{chain.hashes[3]}}));
    auto snap_b = cache.Evictor().GdsRanker()->SyncAndSnapshot();
    REQUIRE(snap_b);
    const auto meta_b = snap_b->ckpt_meta.find(chain.Hash());
    REQUIRE(meta_b != snap_b->ckpt_meta.end());
    CHECK_FALSE(meta_b->second.device_ready);
    CHECK_FALSE(meta_b->second.available);
    const bool in_host_ranked_b = std::any_of(snap_b->host_ranked.begin(), snap_b->host_ranked.end(),
                                              [&](const GdsRankedUnit& u) { return u.hash == chain.Hash(); });
    CHECK_FALSE(in_host_ranked_b);
}

TEST_CASE("GdsAsyncRankerTest.VisitGdsHostCleaningCandidatesSkipsCheckpointEvictedInSameRound") {
    const auto specs = HybridSpecs();
    BlockPool device{32, {1, 1}};
    BlockPool host{32, {1, 1}};
    BlockPool disk{32, {1, 1}};
    auto cache =
        MakeCoordinator(specs, kPage, device, false, &host, &disk, nullptr, false, /*write_back_evictions=*/true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}, {0.01, 0.01}));

    const auto c1 = TestChain::Make(100, 3);
    const auto c2 = TestChain::Make(200, 3);
    PublishChain(cache, c1);
    PublishChain(cache, c2);
    CopyChainToHost(cache, host, c1);
    CopyChainToHost(cache, host, c2);

    auto& store = CacheCoordinatorTestAccess::Store(cache);
    // Remove Device copies of c1 and c2 so both become Host-only cleaning candidates.
    for (const auto& c : {c1, c2}) {
        const auto st = store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = c.Hash()});
        REQUIRE(st.has_value());
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *st));
        for (auto it = c.hashes.rbegin(); it != c.hashes.rend(); ++it) {
            const auto kv = store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{*it}});
            REQUIRE(kv.has_value());
            REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 0, *kv));
        }
    }
    auto snap = cache.Evictor().GdsRanker()->SyncAndSnapshot();
    REQUIRE(snap);
    REQUIRE(snap->cleaning_ranked.size() == 2u);

    // Pin the planning round to the snapshot where BOTH c1 and c2 are in cleaning_ranked.
    const auto round_guard = cache.BeginPlanningRound(/*flush_on_end=*/true);

    // Evict ONLY c1's Host State block (leaving c1's Host KV blocks intact so c1's BoundaryTree::Node
    // remains alive while c1 is removed from CheckpointTree and RecoveryIndex!).
    REQUIRE(
        CacheCoordinatorTestAccess::EvictHostCachedBlock(cache, CacheKey{.group_id = 1, .content_hash = c1.Hash()}));
    REQUIRE(store.Boundaries().Find(c1.Hash()) != nullptr);
    REQUIRE_FALSE(store.Checkpoints().Contains(c1.Hash()));

    // VisitGdsHostCleaningCandidates must skip c1 without throwing std::out_of_range and yield c2.
    std::vector<ContentHash> visited;
    CHECK_NOTHROW(
        VisitGdsHostCleaningCandidates(store, cache.Evictor().GdsRanker(), [&](const HostCleaningCandidate& cand) {
            visited.push_back(cand.hash);
            return true;
        }));
    REQUIRE(visited.size() == 1u);
    CHECK(visited[0] == c2.Hash());
}

TEST_CASE("GdsAsyncRankerTest.ParentDevicePagesWriteBackAfterChildMovedToHostInEarlierPlan") {
    // Reproduces the multi-turn session scenario:
    // parent P (2 pages) -> child C (4 pages), write-back ON, Host with ample free blocks.
    // C's State and pages 2-3 are on Host. Planning 2 Device blocks at a time across 3 separate
    // committed plans must write back P's shared Device pages 0-1 to Host on the 3rd plan
    // with 0 fallback blocks and 0 lost routes, keeping both P and C available.
    const auto specs = HybridSpecs();
    BlockPool device{16, {1, 1}};
    BlockPool host{16, {1, 1}};
    auto cache =
        MakeCoordinator(specs, kPage, device, false, &host, nullptr, nullptr, false, /*write_back_evictions=*/true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}));

    const auto chain_c = TestChain::Make(100, 4);
    const auto chain_p = chain_c.Prefix(2);
    PublishChain(cache, chain_p);
    PublishChain(cache, chain_c);

    // Back C's State and suffix pages 2-3 on Host (leaving 13 of 16 Host blocks free).
    for (std::size_t p = 2; p < chain_c.hashes.size(); ++p) {
        auto blk = host.AcquireBlock(0);
        cache.Host().CacheHostBlock(blk, CacheKey{.group_id = 0, .content_hash = ContentHash{chain_c.hashes[p]}},
                                    std::nullopt);
    }
    {
        auto blk = host.AcquireBlock(1);
        cache.Host().CacheHostBlock(blk, CacheKey{.group_id = 1, .content_hash = chain_c.Hash()}, std::nullopt);
    }

    auto& store = CacheCoordinatorTestAccess::Store(cache);
    std::vector<CacheBlockRef> held_dev = DrainEmptyBlocks(device);

    std::size_t total_host_copies = 0;
    for (int step = 0; step < 3; ++step) {
        REQUIRE(cache.Evictor().GdsRanker()->SyncAndSnapshot());
        std::pmr::monotonic_buffer_resource arena;
        AdmissionCandidateConstraints constraints{&arena};
        auto demands = EmptyBlockDemands(store);
        demands[0].any_bucket_blocks = 2;
        auto plan = PlanTieredDeviceEviction(store, cache.Evictor().GdsRanker(), constraints, demands, &arena);
        {
            INFO("step=" << step);
            REQUIRE(plan.has_value());
        }
        REQUIRE((plan->gds && plan->gds->tiered));
        {
            INFO("step=" << step);
            CHECK(plan->gds->tiered->stats.fallback_blocks == 0u);
        }
        {
            INFO("step=" << step);
            CHECK(plan->gds->tiered->losses.empty());
        }
        if (step == 2) {
            CHECK(plan->gds->tiered->host_copies.size() == 2u);
        }
        total_host_copies += plan->gds->tiered->host_copies.size();
        CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
        auto newly_freed = DrainEmptyBlocks(device);
        for (auto& b : newly_freed) held_dev.push_back(std::move(b));
    }

    // All 3 of P's blocks (State + pages 0, 1) must have been written back to Host across plans 2-3,
    // with both P and C still 100% recoverable and BoundaryTree consistent.
    CHECK(total_host_copies == 3u);
    CHECK(ResolveBoundaryRecovery(store, chain_p.Hash()).Available());
    CHECK(ResolveBoundaryRecovery(store, chain_c.Hash()).Available());
    CHECK(CacheCoordinatorTestAccess::BoundaryTreeMismatches(cache).empty());
}

TEST_CASE("GdsAsyncRankerTest.SlidingWindowSinkBlockRouteAvailabilityAndHostUsage") {
    // 1 Full KV group (group 0) + 1 non-replayable SWA group with attention sink (group 1,
    // window = 2 pages = 8 tokens, sink_tokens = 4 -> KeptHeadBlocks() == 1 at page 0)
    // + 1 State group (group 2).
    const std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPage},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 2 * kPage,
         .sink_tokens = kPage,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = kPage},
        {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    BlockPool device{64, {1, 1, 1}};
    BlockPool host{64, {1, 1, 1}};
    auto cache =
        MakeCoordinator(specs, kPage, device, false, &host, nullptr, nullptr, false, /*write_back_evictions=*/true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}));

    // Publish 4-page chain (16 tokens): active SWA window covers pages 2-3, sink covers page 0 (below win_first).
    const auto chain = TestChain::Make(200, 4);
    PublishChain(cache, chain);
    for (const auto& h : chain.hashes) {
        for (std::uint32_t g : {0u, 1u}) {
            auto blk = host.AcquireBlock(g);
            cache.Host().CacheHostBlock(blk, CacheKey{.group_id = g, .content_hash = ContentHash{h}}, std::nullopt);
        }
    }
    {
        auto blk = host.AcquireBlock(2);
        cache.Host().CacheHostBlock(blk, CacheKey{.group_id = 2, .content_hash = chain.Hash()}, std::nullopt);
    }

    auto& store = CacheCoordinatorTestAccess::Store(cache);
    // Case A: Evict the SWA sink block (group 1, page 0, strictly below win_first) from Device ONLY.
    // The trailing window (pages 2-3), Full KV, and State remain on Device, while page 0 is still on Host.
    // swa_sink_first_missing_dev must lower split to 0, clearing device_ready while keeping available == true!
    const auto swa_dev_sink =
        store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = ContentHash{chain.hashes[0]}});
    REQUIRE(swa_dev_sink.has_value());
    REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *swa_dev_sink));

    auto snap_a = cache.Evictor().GdsRanker()->SyncAndSnapshot();
    REQUIRE(snap_a);
    const auto meta_a = snap_a->ckpt_meta.find(chain.Hash());
    REQUIRE(meta_a != snap_a->ckpt_meta.end());
    CHECK_FALSE(meta_a->second.device_ready);
    CHECK(meta_a->second.available);
    const bool in_host_ranked_a = std::any_of(snap_a->host_ranked.begin(), snap_a->host_ranked.end(),
                                              [&](const GdsRankedUnit& u) { return u.hash == chain.Hash(); });
    CHECK(in_host_ranked_a);
    const bool sink_marked_unused = std::any_of(
        snap_a->host_unused.begin(), snap_a->host_unused.end(), [&](const GdsRankSnapshot::HostUnusedEntry& e) {
            return e.hash == ContentHash{chain.hashes[0]} && e.group_id == GdsRankSnapshot::kAllGroups;
        });
    CHECK_FALSE(sink_marked_unused);

    // Case B: Now also evict the SWA sink block (group 1, page 0) from Host -> swa_sink_last_missing_ram must
    // mark the route unavailable and omit the checkpoint from host_ranked!
    REQUIRE(CacheCoordinatorTestAccess::EvictHostCachedBlock(
        cache, CacheKey{.group_id = 1, .content_hash = ContentHash{chain.hashes[0]}}));
    auto snap_b = cache.Evictor().GdsRanker()->SyncAndSnapshot();
    REQUIRE(snap_b);
    const auto meta_b = snap_b->ckpt_meta.find(chain.Hash());
    REQUIRE(meta_b != snap_b->ckpt_meta.end());
    CHECK_FALSE(meta_b->second.device_ready);
    CHECK_FALSE(meta_b->second.available);
    const bool in_host_ranked_b = std::any_of(snap_b->host_ranked.begin(), snap_b->host_ranked.end(),
                                              [&](const GdsRankedUnit& u) { return u.hash == chain.Hash(); });
    CHECK_FALSE(in_host_ranked_b);
}

TEST_CASE("GdsAsyncRankerTest.HostDiskBackedStrictlyPrecedesHostUnbacked") {
    const auto specs = HybridSpecs();
    BlockPool device{64, {1, 1}};
    BlockPool host{64, {1, 1}};
    BlockPool disk{64, {1, 1}};
    auto cache =
        MakeCoordinator(specs, kPage, device, false, &host, &disk, nullptr, false, /*write_back_evictions=*/true, 0);
    // Strong quadratic prefill cost so the long Disk-backed chain has MUCH higher g/s_H density
    // than the short unbacked chain — yet kHostDiskBacked must STILL be consumed strictly before
    // kHostUnbacked (zero logical loss!).
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({0.01, 1000.0}, {0.01, 0.01}));

    const auto long_disk_backed = TestChain::Make(100, 8);
    const auto short_unbacked = TestChain::Make(500, 1);

    PublishChain(cache, long_disk_backed);
    PublishChain(cache, short_unbacked);
    CopyChainToHost(cache, host, long_disk_backed);
    CopyChainToHost(cache, host, short_unbacked);
    CopyChainToDisk(cache, disk, long_disk_backed);

    // Clear Device so both checkpoints live on Host only (long_disk_backed also has a Disk copy).
    auto& store = CacheCoordinatorTestAccess::Store(cache);
    for (const auto& chain : {long_disk_backed, short_unbacked}) {
        const auto s_loc = store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = chain.Hash()});
        REQUIRE(s_loc);
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *s_loc));
        for (const auto& h : chain.hashes) {
            const auto kv_loc = store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{h}});
            REQUIRE(kv_loc);
            REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 0, *kv_loc));
        }
    }

    auto snap = cache.Evictor().GdsRanker()->SyncAndSnapshot();
    REQUIRE(snap);
    REQUIRE(snap->host_backed_ranked.size() == 1u);
    CHECK(snap->host_backed_ranked[0].hash == long_disk_backed.Hash());
    CHECK(snap->host_backed_ranked[0].kind == GdsActionKind::kHostDiskBacked);
    REQUIRE(snap->host_ranked.size() == 1u);
    CHECK(snap->host_ranked[0].hash == short_unbacked.Hash());
    CHECK(snap->host_ranked[0].kind == GdsActionKind::kHostLogical);
    CHECK(snap->host_backed_ranked[0].score > snap->host_ranked[0].score);

    // Drain free Host blocks, then allocate 2 Host blocks with allow_logical_loss = true.
    // Must release long_disk_backed's Host blocks (State + deepest KV page) without touching short_unbacked!
    auto host_pins = DrainEmptyBlocks(host);
    const std::array<std::uint32_t, 2> groups{0, 0};
    const std::array<std::int32_t, 2> buckets{0, 0};
    const std::array<std::size_t, 1> ends{2};
    auto alloc = PlanTieredHostAllocation(store, cache.Evictor().GdsRanker(), groups, buckets, ends,
                                          /*allow_logical_loss=*/true, /*prefix=*/true);
    REQUIRE(alloc.accepted_segments == 1u);
    REQUIRE(alloc.plan);
    CHECK(alloc.plan->stats.logical_evictions == 0u);
    CHECK(alloc.plan->stats.host_clean_copies_released == 2u);
    CHECK_THAT(alloc.plan->stats.host_watermark, Catch::Matchers::WithinULP(static_cast<double>(0.0), 4));
    CHECK(alloc.plan->losses.empty());

    std::pmr::monotonic_buffer_resource arena;
    auto victims = TieredVictims(alloc.plan, &arena);
    CacheCoordinatorTestAccess::CommitVictims(cache, victims);

    // short_unbacked is completely intact on Host; exactly 2 Disk-backed blocks of long_disk_backed
    // were released (minimized to the exact KV demand) and both routes remain fully recoverable.
    CHECK(cache.Host().ContainsHostCachedBlock(CacheKey{.group_id = 1, .content_hash = short_unbacked.Hash()}));
    CHECK(cache.Host().ContainsHostCachedBlock(
        CacheKey{.group_id = 0, .content_hash = ContentHash{short_unbacked.hashes[0]}}));
    CHECK(alloc.plan->host_removals.size() == 2u);
    for (const auto& rem : alloc.plan->host_removals) {
        REQUIRE(rem.key.has_value());
        CHECK(rem.key->content_hash != short_unbacked.Hash());
    }
    CHECK(ResolveBoundaryRecovery(store, long_disk_backed.Hash()).Available());
    CHECK(ResolveBoundaryRecovery(store, short_unbacked.Hash()).Available());
}

TEST_CASE("GdsAsyncRankerTest.HostDiskBackedParentPromotionAndRollback") {
    const auto specs = HybridSpecs();
    BlockPool device{64, {1, 1}};
    BlockPool host{64, {1, 1}};
    BlockPool disk{64, {1, 1}};
    auto cache =
        MakeCoordinator(specs, kPage, device, false, &host, &disk, nullptr, false, /*write_back_evictions=*/true, 0);
    // Parent P (2 pages) -> Child C (4 pages), both Host + Disk, cleared off Device.
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}, {0.01, 0.01}));
    const auto chain_c = TestChain::Make(100, 4);
    const auto chain_p = chain_c.Prefix(2);
    PublishChain(cache, chain_p);
    PublishChain(cache, chain_c);
    CopyChainToHost(cache, host, chain_p);
    CopyChainToHost(cache, host, chain_c);
    CopyChainToDisk(cache, disk, chain_p);
    CopyChainToDisk(cache, disk, chain_c);

    auto& store = CacheCoordinatorTestAccess::Store(cache);
    for (const auto& h : {chain_c.Hash(), chain_p.Hash()}) {
        const auto s_loc = store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = h});
        REQUIRE(s_loc);
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *s_loc));
    }
    for (const auto& h : chain_c.hashes) {
        const auto kv_loc = store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{h}});
        REQUIRE(kv_loc);
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 0, *kv_loc));
    }

    auto host_pins = DrainEmptyBlocks(host);
    // Segment 1 asks for 10 blocks (exceeds total 6 Host blocks -> must fail and ROLL BACK!),
    // Segment 2 asks for 5 blocks (C's 3 blocks + promoted P's 2 blocks -> must SUCCEED losslessly!).
    const std::vector<std::uint32_t> groups(15, 0u);
    const std::vector<std::int32_t> buckets(15, 0);
    const std::array<std::size_t, 2> ends{10, 15};
    auto alloc = PlanTieredHostAllocation(store, cache.Evictor().GdsRanker(), groups, buckets, ends,
                                          /*allow_logical_loss=*/false, /*prefix=*/false);
    REQUIRE(alloc.plan);
    CHECK(alloc.accepted_segments == 1u);
    for (std::size_t i = 0; i < 10; ++i) CHECK_FALSE(alloc.accepted[i]);
    for (std::size_t i = 10; i < 15; ++i) CHECK(alloc.accepted[i]);
    CHECK(alloc.plan->stats.logical_evictions == 0u);
    CHECK(alloc.plan->stats.host_clean_copies_released == 5u);
    CHECK_THAT(alloc.plan->stats.host_watermark, Catch::Matchers::WithinULP(static_cast<double>(0.0), 4));

    std::pmr::monotonic_buffer_resource arena;
    auto victims = TieredVictims(alloc.plan, &arena);
    CacheCoordinatorTestAccess::CommitVictims(cache, victims);
    CHECK(ResolveBoundaryRecovery(store, chain_p.Hash()).Available());
    CHECK(ResolveBoundaryRecovery(store, chain_c.Hash()).Available());
}

TEST_CASE("GdsAsyncRankerTest.CleaningRankedCoversSharedDirtyAncestorAndSkipsClean") {
    const auto specs = HybridSpecs();
    BlockPool device{64, {1, 1}};
    BlockPool host{64, {1, 1}};
    BlockPool disk{64, {1, 1}};
    auto cache =
        MakeCoordinator(specs, kPage, device, false, &host, &disk, nullptr, false, /*write_back_evictions=*/true, 0);
    // High disk_block_costs so old `extra_read_cost < benefit` filter would wrongly kill short children.
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}, {50.0, 50.0}));

    // Shared 2-page prefix P, branched into two 3-page children C1 and C2.
    TestChain c1 = TestChain::Make(100, 3);
    TestChain c2 = c1.Prefix(2);
    {
        std::vector<std::int32_t> page3{900, 901, 902, 903};
        c2.tokens.insert(c2.tokens.end(), page3.begin(), page3.end());
        const auto h3 = HashPrefixPage(page3, ContentHash{c2.hashes.back()});
        c2.hashes.push_back(h3.ToString());
    }
    PublishChain(cache, c1);
    PublishChain(cache, c2);
    CopyChainToHost(cache, host, c1);
    CopyChainToHost(cache, host, c2);

    // Move both off Device.
    auto& store = CacheCoordinatorTestAccess::Store(cache);
    for (const auto& h : {c1.Hash(), c2.Hash()}) {
        const auto s_loc = store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = h});
        REQUIRE(s_loc);
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *s_loc));
    }
    for (const auto& chain : {c1, c2}) {
        for (const auto& h : chain.hashes) {
            if (const auto kv_loc =
                    store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{h}})) {
                REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 0, *kv_loc));
            }
        }
    }

    // Copy ONLY C1's and C2's exclusive tails (page 2 + State) to Disk, leaving shared ancestor
    // pages 0-1 DIRTY on Host (`host_kv_users == 2` on pages 0-1, `total_host_units == 0` for C1/C2!).
    for (const auto& chain : {c1, c2}) {
        auto kv_blk = disk.AcquireBlock(0);
        cache.Disk().CacheDiskBlock(kv_blk, CacheKey{.group_id = 0, .content_hash = ContentHash{chain.hashes[2]}}, {});
        auto st_blk = disk.AcquireBlock(1);
        cache.Disk().CacheDiskBlock(st_blk, CacheKey{.group_id = 1, .content_hash = chain.Hash()}, {});
    }

    auto snap_dirty = cache.Evictor().GdsRanker()->SyncAndSnapshot();
    REQUIRE(snap_dirty);
    // Both C1 and C2 MUST enter cleaning_ranked because their full recovery suffix still has dirty shared ancestors!
    CHECK(snap_dirty->cleaning_ranked.size() == 2u);

    std::vector<HostCleaningCandidate> emitted;
    VisitGdsHostCleaningCandidates(store, cache.Evictor().GdsRanker(), [&](HostCleaningCandidate cand) {
        emitted.push_back(std::move(cand));
        return true;
    });
    REQUIRE_FALSE(emitted.empty());
    // Emitted dirty keys must be strictly ascending in boundary_tokens and contain only pages 0-1.
    REQUIRE(emitted[0].keys.size() == 2u);
    REQUIRE(emitted[0].key_boundary_tokens.size() == 2u);
    CHECK(emitted[0].key_boundary_tokens[0] < emitted[0].key_boundary_tokens[1]);

    // Now copy the shared ancestor pages 0-1 to Disk too -> route_dirty_blocks == 0 -> cleaning_ranked empty!
    CopyChainToDisk(cache, disk, c1.Prefix(2));
    auto snap_clean = cache.Evictor().GdsRanker()->SyncAndSnapshot();
    REQUIRE(snap_clean);
    CHECK(snap_clean->cleaning_ranked.empty());
}

TEST_CASE("GdsAsyncRankerTest.ExportListingFromDiskRefreshesCheckpointStampAndClearsFresh") {
    const auto specs = HybridSpecs();
    BlockPool device{64, {1, 1}};
    BlockPool host{64, {1, 1}};
    BlockPool disk{64, {1, 1}};
    auto cache =
        MakeCoordinator(specs, kPage, device, false, &host, &disk, nullptr, false, /*write_back_evictions=*/true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}, {0.01, 0.01}));

    const auto chain = TestChain::Make(100, 2);
    PublishChain(cache, chain);
    CopyChainToDisk(cache, disk, chain);

    // Evict from Device so checkpoint lives ONLY on Disk.
    auto& store = CacheCoordinatorTestAccess::Store(cache);
    const auto s_loc = store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = chain.Hash()});
    REQUIRE(s_loc);
    REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *s_loc));
    for (const auto& h : chain.hashes) {
        const auto kv_loc = store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{h}});
        REQUIRE(kv_loc);
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 0, *kv_loc));
    }

    // Advance Device & Host watermarks so a refresh is observable.
    store.Checkpoints().CommitWatermark(7.5);
    store.Checkpoints().CommitHostWatermark(3.25);

    const auto before = store.Checkpoints().RecoveryPoints();
    REQUIRE(before.size() == 1u);
    CHECK(before[0].fresh);
    CHECK_THAT(before[0].stamp, Catch::Matchers::WithinULP(static_cast<double>(0.0), 4));
    CHECK_THAT(before[0].host_stamp, Catch::Matchers::WithinULP(static_cast<double>(0.0), 4));

    // ExportListing on a Disk-only prefix must refresh stamp/host_stamp and clear fresh via RecordUseExisting.
    PromptPrefix prefix{.prefix_hashes = chain.hashes,
                        .tokens = chain.tokens,
                        .max_tokens = static_cast<std::int32_t>(chain.tokens.size())};
    auto listed = cache.Storage().ListWithDisk(prefix, cache.Disk().PrefixHits(prefix));
    auto exported = cache.ExportListing(listed);
    CHECK(exported.num_tokens > 0);

    const auto after = store.Checkpoints().RecoveryPoints();
    REQUIRE(after.size() == 1u);
    CHECK_FALSE(after[0].fresh);
    CHECK_THAT(after[0].stamp, Catch::Matchers::WithinULP(static_cast<double>(7.5), 4));
    CHECK_THAT(after[0].host_stamp, Catch::Matchers::WithinULP(static_cast<double>(3.25), 4));
}

TEST_CASE("GdsAsyncRankerTest.MirroredHostDiskBackedAndCleaningDeterminism") {
    const auto specs = HybridSpecs();
    auto run_rank = [&]() {
        BlockPool device{64, {1, 1}};
        BlockPool host{64, {1, 1}};
        BlockPool disk{64, {1, 1}};
        auto cache = MakeCoordinator(specs, kPage, device, false, &host, &disk, nullptr, false,
                                     /*write_back_evictions=*/true, 0);
        cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}, {0.01, 0.01}));
        const auto c1 = TestChain::Make(100, 3);
        const auto c2 = TestChain::Make(200, 2);
        const auto c3 = TestChain::Make(300, 4);
        for (const auto& c : {c1, c2, c3}) {
            PublishChain(cache, c);
            CopyChainToHost(cache, host, c);
        }
        CopyChainToDisk(cache, disk, c1);
        CopyChainToDisk(cache, disk, c2);
        auto& store = CacheCoordinatorTestAccess::Store(cache);
        for (const auto& c : {c1, c2, c3}) {
            const auto s_loc = store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = c.Hash()});
            CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *s_loc);
            for (const auto& h : c.hashes) {
                const auto kv_loc =
                    store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{h}});
                CacheCoordinatorTestAccess::EvictCachedBlock(cache, 0, *kv_loc);
            }
        }
        auto snap = cache.Evictor().GdsRanker()->SyncAndSnapshot();
        auto host_pins = DrainEmptyBlocks(host);
        const std::array<std::uint32_t, 3> groups{0, 0, 0};
        const std::array<std::int32_t, 3> buckets{0, 0, 0};
        const std::array<std::size_t, 1> ends{3};
        auto alloc = PlanTieredHostAllocation(store, cache.Evictor().GdsRanker(), groups, buckets, ends,
                                              /*allow_logical_loss=*/true, true);
        return std::tuple{snap, alloc.plan};
    };

    auto [snap1, plan1] = run_rank();
    auto [snap2, plan2] = run_rank();
    REQUIRE(snap1->host_backed_ranked.size() == snap2->host_backed_ranked.size());
    for (std::size_t i = 0; i < snap1->host_backed_ranked.size(); ++i) {
        CHECK(snap1->host_backed_ranked[i].hash == snap2->host_backed_ranked[i].hash);
        CHECK_THAT(snap1->host_backed_ranked[i].score,
                   Catch::Matchers::WithinULP(static_cast<double>(snap2->host_backed_ranked[i].score), 4));
    }
    REQUIRE(snap1->cleaning_ranked.size() == snap2->cleaning_ranked.size());
    for (std::size_t i = 0; i < snap1->cleaning_ranked.size(); ++i) {
        CHECK(snap1->cleaning_ranked[i].hash == snap2->cleaning_ranked[i].hash);
        CHECK_THAT(snap1->cleaning_ranked[i].score,
                   Catch::Matchers::WithinULP(static_cast<double>(snap2->cleaning_ranked[i].score), 4));
    }
    REQUIRE(plan1->host_removals.size() == plan2->host_removals.size());
    for (std::size_t i = 0; i < plan1->host_removals.size(); ++i) {
        CHECK(plan1->host_removals[i].key == plan2->host_removals[i].key);
    }
}

TEST_CASE("GdsAsyncRankerTest.ActiveSetProtectsHostAncestorOfDiskOnlyEndpoint") {
    const auto specs = HybridSpecs();
    BlockPool device{64, {1, 1}};
    BlockPool host{64, {1, 1}};
    BlockPool disk{64, {1, 1}};
    auto cache =
        MakeCoordinator(specs, kPage, device, false, &host, &disk, nullptr, false, /*write_back_evictions=*/true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}, {0.01, 0.01}));

    // 3-page chain C: pages 0-1 live on Host ONLY (dirty), while page 2 + State live on Disk ONLY.
    // C's endpoint BNode has 0 Device/Host/Promise blocks (not in active_mem_ckpts!), yet C still
    // depends on pages 0-1 on Host. Active-set folding must NOT mark pages 0-1 as host_unused!
    const auto chain = TestChain::Make(100, 3);
    PublishChain(cache, chain);
    for (int p = 0; p < 2; ++p) {
        auto blk = host.AcquireBlock(0);
        cache.Host().CacheHostBlock(blk, CacheKey{.group_id = 0, .content_hash = ContentHash{chain.hashes[p]}},
                                    std::nullopt);
    }
    {
        auto kv2 = disk.AcquireBlock(0);
        cache.Disk().CacheDiskBlock(kv2, CacheKey{.group_id = 0, .content_hash = ContentHash{chain.hashes[2]}}, {});
        auto st = disk.AcquireBlock(1);
        cache.Disk().CacheDiskBlock(st, CacheKey{.group_id = 1, .content_hash = chain.Hash()}, {});
    }
    auto& store = CacheCoordinatorTestAccess::Store(cache);
    const auto s_loc = store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = chain.Hash()});
    REQUIRE(s_loc);
    REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *s_loc));
    for (const auto& h : chain.hashes) {
        const auto kv_loc = store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{h}});
        REQUIRE(kv_loc);
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 0, *kv_loc));
    }

    auto snap = cache.Evictor().GdsRanker()->SyncAndSnapshot();
    REQUIRE(snap);
    {
        INFO("Host ancestors of a Disk-only endpoint must never become false orphans");
        CHECK(snap->host_unused.empty());
    }
    CHECK(ResolveBoundaryRecovery(store, chain.Hash()).Available());
}

TEST_CASE("GdsAsyncRankerTest.ActiveSetIsolatesDiskOnlyCheckpointsAndCleanReserveIsFast") {
    const auto specs = HybridSpecs();
    BlockPool device{64, {1, 1}};
    BlockPool host{256, {1, 1}};
    BlockPool disk{2048, {1, 1}};
    auto cache =
        MakeCoordinator(specs, kPage, device, false, &host, &disk, nullptr, false, /*write_back_evictions=*/true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}, {0.01, 0.01}));
    auto& store = CacheCoordinatorTestAccess::Store(cache);

    // Populate 200 pure Disk-only checkpoints (600 Disk-only BNodes, 0 memory blocks).
    for (int i = 0; i < 200; ++i) {
        const auto c = TestChain::Make(1000 + i * 16, 3);
        PublishChain(cache, c);
        CopyChainToDisk(cache, disk, c);
        const auto s_loc = store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = c.Hash()});
        REQUIRE(s_loc);
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *s_loc));
        for (const auto& h : c.hashes) {
            const auto kv_loc = store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{h}});
            REQUIRE(kv_loc);
            REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 0, *kv_loc));
        }
    }
    // Add 3 memory-active checkpoints on Host + Disk (for CleanReserveStatus check) plus 1 dirty
    // multi-page Host checkpoint (proving normal dirty Host chains stay on O(N_mem) active-set!).
    for (int i = 0; i < 3; ++i) {
        const auto c = TestChain::Make(50000 + i * 16, 2);
        PublishChain(cache, c);
        CopyChainToHost(cache, host, c);
        CopyChainToDisk(cache, disk, c);
    }
    {
        const auto dirty_c = TestChain::Make(60000, 3);
        PublishChain(cache, dirty_c);
        CopyChainToHost(cache, host, dirty_c);
    }

    auto snap = cache.Evictor().GdsRanker()->SyncAndSnapshot();
    REQUIRE(snap);
    CHECK(snap->total_checkpoints == 204u);
    // ckpt_meta must contain ONLY the 4 memory-active checkpoints, NOT the 200 Disk-only ones!
    CHECK(snap->ckpt_meta.size() == 4u);
    CHECK(snap->disk_recoverable_units == 200u);

    // Drain empty Host blocks and verify GDS CleanReserveStatus O(DiskCommonParents) path works accurately
    // including pin sensitivity.
    auto host_pins = DrainEmptyBlocks(host);
    CHECK(cache.Host().CleanReserveStatus(/*target_parents=*/9).meets_target);
    CHECK_FALSE(cache.Host().CleanReserveStatus(/*target_parents=*/10).meets_target);
    {
        // Pin one clean Host block -> clean parent count drops from 9 to 8.
        const auto c0 = TestChain::Make(50000, 2);
        auto pinned = store.AcquireHostCachedBlock(CacheKey{.group_id = 1, .content_hash = c0.Hash()});
        REQUIRE(pinned);
        CHECK_FALSE(cache.Host().CleanReserveStatus(/*target_parents=*/9).meets_target);
        CHECK(cache.Host().CleanReserveStatus(/*target_parents=*/8).meets_target);
    }
    CHECK(cache.Host().CleanReserveStatus(/*target_parents=*/9).meets_target);
}

TEST_CASE("GdsAsyncRankerTest.DiskGdsProtectsSharedAncestorAndEvictsLeafFirst") {
    const auto specs = HybridSpecs();
    BlockPool device{64, {1, 1}};
    BlockPool host{64, {1, 1}};
    BlockPool disk{32, {1, 1}};
    auto cache =
        MakeCoordinator(specs, kPage, device, false, &host, &disk, nullptr, false, /*write_back_evictions=*/true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}, {0.01, 0.01}));
    auto& store = CacheCoordinatorTestAccess::Store(cache);

    // Shared 2-page ancestor P -> two 3-page children C1 (older) and C2 (newer).
    // Give P the oldest access epoch on Disk (published first) so block-level LRU would wrongly
    // evict P's page 0 and cascade-break BOTH C1 and C2!
    const auto c1 = TestChain::Make(100, 3);
    const auto p = c1.Prefix(2);
    TestChain c2 = p;
    {
        std::vector<std::int32_t> page3{900, 901, 902, 903};
        c2.tokens.insert(c2.tokens.end(), page3.begin(), page3.end());
        c2.hashes.push_back(HashPrefixPage(page3, ContentHash{c2.hashes.back()}).ToString());
    }
    PublishChain(cache, p);
    PublishChain(cache, c1);
    PublishChain(cache, c2);
    // Copy to Disk in ascending epoch order: P first, then C1, then C2.
    auto copy_with_epoch = [&](const TestChain& chain, std::uint64_t epoch) {
        PrefixCacheIndex::CachedBlockMetadata meta{};
        meta.eviction.last_access_epoch = epoch;
        for (const auto& h : chain.hashes) {
            const CacheKey kv{.group_id = 0, .content_hash = ContentHash{h}};
            if (!cache.Disk().ContainsDiskCachedBlock(kv)) {
                auto blk = disk.AcquireBlock(0);
                cache.Disk().CacheDiskBlock(blk, kv, meta);
            }
        }
        const CacheKey st{.group_id = 1, .content_hash = chain.Hash()};
        if (!cache.Disk().ContainsDiskCachedBlock(st)) {
            auto blk = disk.AcquireBlock(1);
            cache.Disk().CacheDiskBlock(blk, st, meta);
        }
    };
    copy_with_epoch(p, 1);
    copy_with_epoch(c1, 2);
    copy_with_epoch(c2, 3);

    // Evict everything from Device so P, C1, C2 live on Disk ONLY.
    for (const auto& h : {c2.Hash(), c1.Hash(), p.Hash()}) {
        const auto s_loc = store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = h});
        REQUIRE(s_loc);
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *s_loc));
    }
    for (const auto& chain : {c1, c2}) {
        for (const auto& h : chain.hashes) {
            if (const auto kv_loc =
                    store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{h}})) {
                REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 0, *kv_loc));
            }
        }
    }

    // Fill remaining Disk space and request 2 Disk blocks -> GDS Disk heap must evict leaf C1
    // (lower sequence than C2, both equal score), while keeping shared ancestor P and C2 100% intact!
    auto disk_pins = DrainEmptyBlocks(disk);
    const std::array<std::uint32_t, 2> groups{0, 1};
    const std::array<std::int32_t, 2> buckets{0, 0};
    auto batch = cache.Disk().AcquireDiskBlocksPrefix(groups, buckets);
    CHECK(batch.allocated == 2u);

    CHECK_FALSE(cache.Disk().ContainsDiskCachedBlock(CacheKey{.group_id = 1, .content_hash = c1.Hash()}));
    CHECK(cache.Disk().ContainsDiskCachedBlock(CacheKey{.group_id = 0, .content_hash = ContentHash{p.hashes[0]}}));
    CHECK(cache.Disk().ContainsDiskCachedBlock(CacheKey{.group_id = 0, .content_hash = ContentHash{p.hashes[1]}}));
    CHECK(ResolveBoundaryRecovery(store, p.Hash()).Available());
    CHECK(ResolveBoundaryRecovery(store, c2.Hash()).Available());
}

TEST_CASE("GdsAsyncRankerTest.DiskGdsEvictsMemBackedBeforeDiskUnbacked") {
    const auto specs = HybridSpecs();
    BlockPool device{64, {1, 1}};
    BlockPool host{64, {1, 1}};
    BlockPool disk{32, {1, 1}};
    auto cache =
        MakeCoordinator(specs, kPage, device, false, &host, &disk, nullptr, false, /*write_back_evictions=*/true, 0);
    // Strong quadratic cost so long_mem_backed has MUCH higher g/s_disk than short_disk_only,
    // yet kDiskMemBacked must be evicted strictly before kDiskUnbacked (zero checkpoint loss!).
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({0.01, 1000.0}, {0.01, 0.01}));
    auto& store = CacheCoordinatorTestAccess::Store(cache);

    const auto long_mem_backed = TestChain::Make(100, 6);
    const auto short_disk_only = TestChain::Make(500, 1);
    PublishChain(cache, long_mem_backed);
    PublishChain(cache, short_disk_only);
    CopyChainToHost(cache, host, long_mem_backed);
    CopyChainToDisk(cache, disk, long_mem_backed);
    CopyChainToDisk(cache, disk, short_disk_only);

    // Clear Device so long_mem_backed lives on Host+Disk and short_disk_only lives on Disk ONLY.
    for (const auto& chain : {long_mem_backed, short_disk_only}) {
        const auto s_loc = store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = chain.Hash()});
        REQUIRE(s_loc);
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *s_loc));
        for (const auto& h : chain.hashes) {
            const auto kv_loc = store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{h}});
            REQUIRE(kv_loc);
            REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 0, *kv_loc));
        }
    }

    auto disk_pins = DrainEmptyBlocks(disk);
    const std::array<std::uint32_t, 2> groups{1, 0};
    const std::array<std::int32_t, 2> buckets{0, 0};
    auto batch = cache.Disk().AcquireDiskBlocksPrefix(groups, buckets);
    CHECK(batch.allocated == 2u);

    // long_mem_backed's Disk copy was evicted first; short_disk_only remains intact on Disk AND both
    // checkpoints remain 100% recoverable (zero checkpoint loss!).
    CHECK_FALSE(cache.Disk().ContainsDiskCachedBlock(CacheKey{.group_id = 1, .content_hash = long_mem_backed.Hash()}));
    CHECK(cache.Disk().ContainsDiskCachedBlock(CacheKey{.group_id = 1, .content_hash = short_disk_only.Hash()}));
    CHECK(ResolveBoundaryRecovery(store, long_mem_backed.Hash()).Available());
    CHECK(ResolveBoundaryRecovery(store, short_disk_only.Hash()).Available());
}

TEST_CASE("GdsAsyncRankerTest.DiskGdsNeverTreatsHostDependentDiskKvAsOrphan") {
    const auto specs = HybridSpecs();
    BlockPool device{64, {1, 1}};
    BlockPool host{64, {1, 1}};
    BlockPool disk{32, {1, 1}};
    auto cache =
        MakeCoordinator(specs, kPage, device, false, &host, &disk, nullptr, false, /*write_back_evictions=*/true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}, {0.01, 0.01}));
    auto& store = CacheCoordinatorTestAccess::Store(cache);

    // Chain A (3 pages): pages 0-1 on Disk ONLY (zero Disk checkpoints in A's subtree!),
    // page 2 + State on Host ONLY (oldest epoch on Disk!).
    // Chain B (2 pages): Disk-only leaf checkpoint (newer epoch on Disk!).
    const auto chain_a = TestChain::Make(100, 3);
    const auto chain_b = TestChain::Make(500, 2);
    PublishChain(cache, chain_a);
    PublishChain(cache, chain_b);

    {
        PrefixCacheIndex::CachedBlockMetadata old_meta{};
        old_meta.eviction.last_access_epoch = 1;
        for (int p = 0; p < 2; ++p) {
            auto blk = disk.AcquireBlock(0);
            cache.Disk().CacheDiskBlock(blk, CacheKey{.group_id = 0, .content_hash = ContentHash{chain_a.hashes[p]}},
                                        old_meta);
        }
        auto kv2 = host.AcquireBlock(0);
        cache.Host().CacheHostBlock(kv2, CacheKey{.group_id = 0, .content_hash = ContentHash{chain_a.hashes[2]}},
                                    std::nullopt);
        auto st = host.AcquireBlock(1);
        cache.Host().CacheHostBlock(st, CacheKey{.group_id = 1, .content_hash = chain_a.Hash()}, std::nullopt);
    }
    {
        PrefixCacheIndex::CachedBlockMetadata new_meta{};
        new_meta.eviction.last_access_epoch = 100;
        for (const auto& h : chain_b.hashes) {
            auto blk = disk.AcquireBlock(0);
            cache.Disk().CacheDiskBlock(blk, CacheKey{.group_id = 0, .content_hash = ContentHash{h}}, new_meta);
        }
        auto st = disk.AcquireBlock(1);
        cache.Disk().CacheDiskBlock(st, CacheKey{.group_id = 1, .content_hash = chain_b.Hash()}, new_meta);
    }

    // Evict both chains off Device.
    for (const auto& chain : {chain_a, chain_b}) {
        const auto s_loc = store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = chain.Hash()});
        REQUIRE(s_loc);
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *s_loc));
        for (const auto& h : chain.hashes) {
            const auto kv_loc = store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{h}});
            REQUIRE(kv_loc);
            REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 0, *kv_loc));
        }
    }

    // Request 1 Disk KV block when Disk is full: GDS must NOT treat chain_a's Disk KV as an orphan
    // (because Host State still depends on it -> HasAnyCkptInSubtree() == true) and must evict
    // Disk leaf chain_b instead!
    auto disk_pins = DrainEmptyBlocks(disk);
    const std::array<std::uint32_t, 1> groups{0};
    const std::array<std::int32_t, 1> buckets{0};
    auto batch = cache.Disk().AcquireDiskBlocksPrefix(groups, buckets);
    CHECK(batch.allocated == 1u);

    CHECK(
        cache.Disk().ContainsDiskCachedBlock(CacheKey{.group_id = 0, .content_hash = ContentHash{chain_a.hashes[0]}}));
    CHECK(
        cache.Disk().ContainsDiskCachedBlock(CacheKey{.group_id = 0, .content_hash = ContentHash{chain_a.hashes[1]}}));
    CHECK(ResolveBoundaryRecovery(store, chain_a.Hash()).Available());
    CHECK_FALSE(cache.Disk().ContainsDiskCachedBlock(CacheKey{.group_id = 1, .content_hash = chain_b.Hash()}));
}

TEST_CASE("GdsAsyncRankerTest.DiskGdsPromotesParentAfterLeafEvictionAndMatchesMirroredRanks") {
    const auto specs = HybridSpecs();
    auto run_disk_evict = [&]() {
        BlockPool device{64, {1, 1}};
        BlockPool host{64, {1, 1}};
        BlockPool disk{32, {1, 1}};
        auto cache = MakeCoordinator(specs, kPage, device, false, &host, &disk, nullptr, false,
                                     /*write_back_evictions=*/true, 0);
        cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}, {0.01, 0.01}));
        auto& store = CacheCoordinatorTestAccess::Store(cache);

        // Parent P (2 pages) -> Child C (4 pages) on Disk only.
        const auto c = TestChain::Make(100, 4);
        const auto p = c.Prefix(2);
        PublishChain(cache, p);
        PublishChain(cache, c);
        CopyChainToDisk(cache, disk, p);
        CopyChainToDisk(cache, disk, c);
        for (const auto& h : {c.Hash(), p.Hash()}) {
            const auto s_loc = store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = h});
            CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *s_loc);
        }
        for (const auto& h : c.hashes) {
            const auto kv_loc = store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{h}});
            CacheCoordinatorTestAccess::EvictCachedBlock(cache, 0, *kv_loc);
        }

        auto disk_pins = DrainEmptyBlocks(disk);
        // First request 3 blocks (evicts C: State + pages 2-3, promoting P!).
        const std::array<std::uint32_t, 3> g1{0, 0, 1};
        const std::array<std::int32_t, 3> b1{0, 0, 0};
        auto batch1 = cache.Disk().AcquireDiskBlocksPrefix(g1, b1);
        CHECK(batch1.allocated == 3u);
        CHECK_FALSE(cache.Disk().ContainsDiskCachedBlock(CacheKey{.group_id = 1, .content_hash = c.Hash()}));
        CHECK(cache.Disk().ContainsDiskCachedBlock(CacheKey{.group_id = 1, .content_hash = p.Hash()}));

        // Second request 2 more blocks -> promoted P must now be evicted!
        const std::array<std::uint32_t, 2> g2{0, 1};
        const std::array<std::int32_t, 2> b2{0, 0};
        auto batch2 = cache.Disk().AcquireDiskBlocksPrefix(g2, b2);
        CHECK(batch2.allocated == 2u);
        CHECK_FALSE(cache.Disk().ContainsDiskCachedBlock(CacheKey{.group_id = 1, .content_hash = p.Hash()}));
        return std::pair{cache.Disk().NumDiskCachedBlocks(), batch2.allocated};
    };

    const auto r1 = run_disk_evict();
    const auto r2 = run_disk_evict();
    CHECK(r1 == r2);
}

TEST_CASE("GdsAsyncRankerTest.HostDiskBackedRanksInteriorAncestorsFirstThenGdsScore") {
    const auto specs = HybridSpecs();
    BlockPool device{64, {1, 1}};
    BlockPool host{64, {1, 1}};
    BlockPool disk{64, {1, 1}};
    auto cache =
        MakeCoordinator(specs, kPage, device, false, &host, &disk, nullptr, false, /*write_back_evictions=*/true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}, {0.01, 0.01}));
    auto& store = CacheCoordinatorTestAccess::Store(cache);

    // Older leaf session A (4 pages, score = 4*kPage / 5 = 0.8*kPage) published first.
    const auto older_leaf_a = TestChain::Make(100, 4);
    // Newer session B: interior parent P (3 pages, State-only score = 3*kPage, is_host_leaf == false)
    // -> active leaf C (4 pages, 1-page delta over 2 blocks => score = 0.5*kPage, is_host_leaf == true).
    const auto newer_leaf_c = TestChain::Make(500, 4);
    const auto newer_interior_p = newer_leaf_c.Prefix(3);

    PublishChain(cache, older_leaf_a);
    PublishChain(cache, newer_interior_p);
    PublishChain(cache, newer_leaf_c);
    CopyChainToHost(cache, host, older_leaf_a);
    CopyChainToHost(cache, host, newer_interior_p);
    CopyChainToHost(cache, host, newer_leaf_c);

    // Clear Device so all checkpoints live on Host only (host_watermark == 0.0).
    for (const auto& h : {older_leaf_a.Hash(), newer_leaf_c.Hash(), newer_interior_p.Hash()}) {
        const auto s_loc = store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = h});
        REQUIRE(s_loc);
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *s_loc));
    }
    for (const auto& chain : {older_leaf_a, newer_leaf_c}) {
        for (const auto& h : chain.hashes) {
            if (const auto kv_loc =
                    store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{h}})) {
                REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 0, *kv_loc));
            }
        }
    }

    // Before Disk backup: all dirty Host routes enter cleaning_ranked ordered by GDS score.
    auto snap_dirty = cache.Evictor().GdsRanker()->SyncAndSnapshot();
    REQUIRE(snap_dirty);
    REQUIRE(snap_dirty->cleaning_ranked.size() >= 2u);
    CHECK(snap_dirty->cleaning_ranked[0].score <= snap_dirty->cleaning_ranked[1].score);

    // After backing both onto Disk:
    // 1. Superseded interior checkpoint (is_host_leaf == false) MUST rank strictly first, even when
    //    published later and carrying a higher GDS score than both frontier leaves.
    // 2. Among active frontier leaves (is_host_leaf == true), rank by ascending GDS score
    //    (newer_leaf_c < older_leaf_a), NOT by publication/access order.
    CopyChainToDisk(cache, disk, older_leaf_a);
    CopyChainToDisk(cache, disk, newer_interior_p);
    CopyChainToDisk(cache, disk, newer_leaf_c);
    auto snap_backed = cache.Evictor().GdsRanker()->SyncAndSnapshot();
    REQUIRE(snap_backed);
    REQUIRE(snap_backed->host_backed_ranked.size() == 3u);
    CHECK(snap_backed->host_backed_ranked[0].hash == newer_interior_p.Hash());
    CHECK_FALSE(snap_backed->host_backed_ranked[0].is_host_leaf);
    CHECK(snap_backed->host_backed_ranked[1].hash == newer_leaf_c.Hash());
    CHECK(snap_backed->host_backed_ranked[1].is_host_leaf);
    CHECK(snap_backed->host_backed_ranked[2].hash == older_leaf_a.Hash());
    CHECK(snap_backed->host_backed_ranked[2].is_host_leaf);
    CHECK(snap_backed->host_backed_ranked[1].score < snap_backed->host_backed_ranked[2].score);
    CHECK(snap_backed->host_backed_ranked[0].score > snap_backed->host_backed_ranked[2].score);
}

TEST_CASE("GdsAsyncRankerTest.HostCleanEvictsColdestSessionAndMinimizesCollateralDamage") {
    // Packed multi-block LCM parents: 2 KV blocks per LCM parent (group 0), 2 State blocks per LCM parent (group 1).
    const std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = kPage},
        {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 2, .block_granularity = 0},
    };
    BlockPool device{64, {2, 2}};
    BlockPool host{64, {2, 2}};
    BlockPool disk{64, {2, 2}};
    auto cache =
        MakeCoordinator(specs, kPage, device, false, &host, &disk, nullptr, false, /*write_back_evictions=*/true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}, {0.01, 0.01}));
    auto& store = CacheCoordinatorTestAccess::Store(cache);

    // Cold session A (2 pages, oldest LRU epoch) vs Hot session B (4 pages, newer LRU epoch).
    const auto cold_a = TestChain::Make(100, 2);
    const auto hot_b = TestChain::Make(500, 4);
    PublishChain(cache, cold_a);
    PublishChain(cache, hot_b);
    CopyChainToHost(cache, host, cold_a);
    CopyChainToHost(cache, host, hot_b);
    CopyChainToDisk(cache, disk, cold_a);
    CopyChainToDisk(cache, disk, hot_b);

    // Move both off Device so all their Host blocks are clean Disk-backed copies.
    for (const auto& chain : {cold_a, hot_b}) {
        const auto s_loc = store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = chain.Hash()});
        REQUIRE(s_loc);
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *s_loc));
        for (const auto& h : chain.hashes) {
            const auto kv_loc = store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{h}});
            REQUIRE(kv_loc);
            REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 0, *kv_loc));
        }
    }

    // Drain free Host blocks (including sub-block slots in group 0), then request 2 KV blocks (1 full KV LCM parent).
    // Must evict ONLY cold_a's KV blocks (freeing 1 KV parent), leaving hot_b 100% intact on Host
    // and NOT stripping cold_a's or hot_b's State blocks (minimized away!).
    std::vector<CacheBlockRef> host_pins;
    while (auto blk = host.AcquireBlock(0)) host_pins.push_back(std::move(blk));
    const std::array<std::uint32_t, 2> groups{0, 0};
    const std::array<std::int32_t, 2> buckets{0, 0};
    const std::array<std::size_t, 1> ends{2};
    auto alloc = PlanTieredHostAllocation(store, cache.Evictor().GdsRanker(), groups, buckets, ends,
                                          /*allow_logical_loss=*/true, /*prefix=*/true);
    REQUIRE(alloc.accepted_segments == 1u);
    REQUIRE(alloc.plan);
    CHECK(alloc.plan->stats.logical_evictions == 0u);
    CHECK(alloc.plan->stats.host_clean_copies_released == 2u);
    CHECK_THAT(alloc.plan->stats.host_watermark, Catch::Matchers::WithinULP(static_cast<double>(0.0), 4));

    std::pmr::monotonic_buffer_resource arena;
    auto victims = TieredVictims(alloc.plan, &arena);
    CacheCoordinatorTestAccess::CommitVictims(cache, victims);

    CHECK(cache.Host().ContainsHostCachedBlock(CacheKey{.group_id = 1, .content_hash = cold_a.Hash()}));
    CHECK(cache.Host().ContainsHostCachedBlock(CacheKey{.group_id = 1, .content_hash = hot_b.Hash()}));
    for (const auto& h : hot_b.hashes) {
        CHECK(cache.Host().ContainsHostCachedBlock(CacheKey{.group_id = 0, .content_hash = ContentHash{h}}));
    }
    CHECK(ResolveBoundaryRecovery(store, cold_a.Hash()).Available());
    CHECK(ResolveBoundaryRecovery(store, hot_b.Hash()).Available());
}

TEST_CASE("GdsAsyncRankerTest.HostCleanEvictsDeepestFirstAndPreservesRootPrefix") {
    // Packed multi-block LCM parents: 2 KV blocks per parent (group 0), 2 State blocks per parent (group 1).
    const std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = kPage},
        {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 2, .block_granularity = 0},
    };
    BlockPool device{64, {2, 2}};
    BlockPool host{64, {2, 2}};
    BlockPool disk{64, {2, 2}};
    auto cache =
        MakeCoordinator(specs, kPage, device, false, &host, &disk, nullptr, false, /*write_back_evictions=*/true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}, {0.01, 0.01}));
    auto& store = CacheCoordinatorTestAccess::Store(cache);

    // Multi-turn chain: turn 1 (pages 0..1) -> turn 2 (pages 0..3), all clean on Host + Disk.
    const auto turn2 = TestChain::Make(200, 4);
    const auto turn1 = turn2.Prefix(2);
    PublishChain(cache, turn1);
    PublishChain(cache, turn2);
    CopyChainToHost(cache, host, turn1);
    CopyChainToHost(cache, host, turn2);
    CopyChainToDisk(cache, disk, turn1);
    CopyChainToDisk(cache, disk, turn2);

    // Move both turns off Device so Host holds clean Disk-backed copies.
    for (const auto& h : {turn2.Hash(), turn1.Hash()}) {
        const auto s_loc = store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = h});
        REQUIRE(s_loc);
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *s_loc));
    }
    for (auto it = turn2.hashes.rbegin(); it != turn2.hashes.rend(); ++it) {
        const auto kv_loc = store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{*it}});
        REQUIRE(kv_loc);
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 0, *kv_loc));
    }

    // Drain free Host blocks, then request 4 KV blocks (2 full KV LCM parents: 1 freed by the
    // 2 clean State blocks sharing a State parent, and 1 that MUST come from KV pages).
    // Clean Host eviction MUST evict deepest-first (pages 3 and 2), NEVER Page 0!
    std::vector<CacheBlockRef> host_pins;
    while (auto blk = host.AcquireBlock(0)) host_pins.push_back(std::move(blk));
    const std::array<std::uint32_t, 4> groups{0, 0, 0, 0};
    const std::array<std::int32_t, 4> buckets{0, 0, 0, 0};
    const std::array<std::size_t, 1> ends{4};
    auto alloc = PlanTieredHostAllocation(store, cache.Evictor().GdsRanker(), groups, buckets, ends,
                                          /*allow_logical_loss=*/true, /*prefix=*/true);
    REQUIRE(alloc.accepted_segments == 1u);
    REQUIRE(alloc.plan);
    CHECK(alloc.plan->stats.logical_evictions == 0u);
    CHECK_THAT(alloc.plan->stats.host_watermark, Catch::Matchers::WithinULP(static_cast<double>(0.0), 4));

    std::pmr::monotonic_buffer_resource arena;
    auto victims = TieredVictims(alloc.plan, &arena);
    CacheCoordinatorTestAccess::CommitVictims(cache, victims);

    // Root pages 0 and 1 (shared prefix + turn1) MUST remain intact on Host!
    CHECK(cache.Host().ContainsHostCachedBlock(CacheKey{.group_id = 0, .content_hash = ContentHash{turn2.hashes[0]}}));
    CHECK(cache.Host().ContainsHostCachedBlock(CacheKey{.group_id = 0, .content_hash = ContentHash{turn2.hashes[1]}}));
    // Deepest pages 2 and 3 were cleanly offloaded to Disk!
    CHECK_FALSE(
        cache.Host().ContainsHostCachedBlock(CacheKey{.group_id = 0, .content_hash = ContentHash{turn2.hashes[2]}}));
    CHECK_FALSE(
        cache.Host().ContainsHostCachedBlock(CacheKey{.group_id = 0, .content_hash = ContentHash{turn2.hashes[3]}}));
    // Both turns remain 100% recoverable (turn1 from Host, turn2 from Host+Disk).
    CHECK(ResolveBoundaryRecovery(store, turn1.Hash()).Available());
    CHECK(ResolveBoundaryRecovery(store, turn2.Hash()).Available());
}

TEST_CASE("GdsAsyncRankerTest.HostUnusedDoesNotEvictSharedKvPrefixUsedByHostOnlyCheckpoint") {
    const auto specs = HybridSpecs();
    BlockPool device{32, {1, 1}};
    BlockPool host{32, {1, 1}};
    auto cache = MakeCoordinator(specs, kPage, device, false, &host, nullptr, nullptr, false, true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}));
    auto& store = CacheCoordinatorTestAccess::Store(cache);

    // Multi-turn chain: turn1 (pages 0..1) on Host-only, turn2 (pages 0..3) on Device + Host.
    const auto turn2 = TestChain::Make(300, 4);
    const auto turn1 = turn2.Prefix(2);
    PublishChain(cache, turn1);
    PublishChain(cache, turn2);
    CopyChainToHost(cache, host, turn1);
    CopyChainToHost(cache, host, turn2);

    // Remove turn1's State from Device so turn1 is a live Host-only checkpoint whose shared
    // KV prefix (pages 0..1) also happens to sit on Device for turn2.
    const auto t1_dev_st = store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = turn1.Hash()});
    REQUIRE(t1_dev_st);
    REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *t1_dev_st));

    auto snap = cache.Evictor().GdsRanker()->SyncAndSnapshot();
    REQUIRE(snap);
    // Shared KV pages 0 and 1 MUST NOT appear in host_unused while Host-only turn1 depends on them.
    for (int i = 0; i < 2; ++i) {
        const ContentHash h{turn2.hashes[i]};
        for (const auto& u : snap->host_unused) {
            {
                INFO("Shared Host KV page " << i << " must not be classified as host_unused");
                CHECK_FALSE((u.hash == h && u.group_id == GdsRankSnapshot::kAllGroups));
            }
        }
    }
}

TEST_CASE("GdsAsyncRankerTest.HostCleanEvictsInteriorAncestorsBeforeActiveLeafFrontiers") {
    const auto specs = HybridSpecs();
    BlockPool device{32, {1, 1}};
    BlockPool host{32, {1, 1}};
    BlockPool disk{32, {1, 1}};
    auto cache = MakeCoordinator(specs, kPage, device, false, &host, &disk, nullptr, false, true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}, {0.01, 0.01}));
    auto& store = CacheCoordinatorTestAccess::Store(cache);

    // Session A: turn1 (interior) -> turn2 (active leaf), both clean on Host + Disk.
    const auto turn2 = TestChain::Make(400, 4);
    const auto turn1 = turn2.Prefix(2);
    PublishChain(cache, turn1);
    PublishChain(cache, turn2);
    CopyChainToHost(cache, host, turn1);
    CopyChainToHost(cache, host, turn2);
    CopyChainToDisk(cache, disk, turn1);
    CopyChainToDisk(cache, disk, turn2);

    // Move both turns off Device so Host holds clean Disk-backed checkpoints.
    for (const auto& h : {turn2.Hash(), turn1.Hash()}) {
        const auto s_loc = store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = h});
        REQUIRE(s_loc);
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *s_loc));
    }
    for (auto it = turn2.hashes.rbegin(); it != turn2.hashes.rend(); ++it) {
        const auto kv_loc = store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{*it}});
        REQUIRE(kv_loc);
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 0, *kv_loc));
    }

    // Drain free Host blocks and request 1 State block: MUST offload interior turn1's State first,
    // leaving active frontier leaf turn2's State and all shared KV pages warm on Host!
    std::vector<CacheBlockRef> host_pins;
    while (auto blk = host.AcquireBlock(1)) host_pins.push_back(std::move(blk));
    const std::array<std::uint32_t, 1> groups{1};
    const std::array<std::int32_t, 1> buckets{0};
    const std::array<std::size_t, 1> ends{1};
    auto alloc = PlanTieredHostAllocation(store, cache.Evictor().GdsRanker(), groups, buckets, ends,
                                          /*allow_logical_loss=*/true, /*prefix=*/true);
    REQUIRE(alloc.accepted_segments == 1u);
    REQUIRE(alloc.plan);
    CHECK(alloc.plan->stats.logical_evictions == 0u);
    CHECK_THAT(alloc.plan->stats.host_watermark, Catch::Matchers::WithinULP(static_cast<double>(0.0), 4));

    std::pmr::monotonic_buffer_resource arena;
    auto victims = TieredVictims(alloc.plan, &arena);
    CacheCoordinatorTestAccess::CommitVictims(cache, victims);

    CHECK_FALSE(cache.Host().ContainsHostCachedBlock(CacheKey{.group_id = 1, .content_hash = turn1.Hash()}));
    CHECK(cache.Host().ContainsHostCachedBlock(CacheKey{.group_id = 1, .content_hash = turn2.Hash()}));
    for (const auto& h : turn2.hashes) {
        CHECK(cache.Host().ContainsHostCachedBlock(CacheKey{.group_id = 0, .content_hash = ContentHash{h}}));
    }
}

TEST_CASE("GdsAsyncRankerTest.LatestSnapshotIsNonBlockingAndDoesNotAdvanceAppliedEpoch") {
    const auto specs = HybridSpecs();
    BlockPool device{32, {1, 1}};
    auto cache = MakeCoordinator(specs, kPage, device, false, nullptr, nullptr, nullptr, false, false, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}));

    const auto c1 = TestChain::Make(100, 2);
    PublishChain(cache, c1);
    auto snap1 = cache.Evictor().GdsRanker()->SyncAndSnapshot();
    REQUIRE(snap1);

    // Publish another chain without calling SyncAndSnapshot(); LatestSnapshot() must return
    // immediately (non-null) without forcing a synchronous drain on the caller thread.
    const auto c2 = TestChain::Make(200, 2);
    PublishChain(cache, c2);
    auto latest = cache.Evictor().GdsRanker()->LatestSnapshot();
    REQUIRE(latest);
    CHECK(latest->epoch >= snap1->epoch);

    auto snap2 = cache.Evictor().GdsRanker()->SyncAndSnapshot();
    REQUIRE(snap2);
    CHECK(snap2->epoch > snap1->epoch);
    CHECK(snap2->total_checkpoints == 2u);
}

namespace {

enum class CkptMetaCompare {
    kExact,
    // Requires every entry in a.ckpt_meta to match b.ckpt_meta while ignoring
    // entries present only in b.ckpt_meta, because full-tree reference
    // snapshots populate ckpt_meta for Disk-only checkpoints that the
    // active-set production path omits.
    kOmitFullTreeOnly,
};

std::vector<std::string> SnapshotMismatches(const GdsRankSnapshot& a, const GdsRankSnapshot& b,
                                            CkptMetaCompare ckpt_meta_mode) {
    std::vector<std::string> diffs;
    const auto near_eq = [](double x, double y) { return x == y || std::abs(x - y) <= 1e-9; };
    const auto check_eq = [&](const char* name, auto lhs, auto rhs) {
        if (lhs != rhs) {
            diffs.push_back(std::string(name) + ": " + std::to_string(lhs) + " != " + std::to_string(rhs));
        }
    };
    check_eq("total_checkpoints", a.total_checkpoints, b.total_checkpoints);
    check_eq("total_boundary_nodes", a.total_boundary_nodes, b.total_boundary_nodes);
    check_eq("ready_units", a.ready_units, b.ready_units);
    check_eq("device_ready_units", a.device_ready_units, b.device_ready_units);
    check_eq("pending_units", a.pending_units, b.pending_units);
    check_eq("disk_recoverable_units", a.disk_recoverable_units, b.disk_recoverable_units);
    check_eq("broken_units", a.broken_units, b.broken_units);
    check_eq("device_indexed_blocks", a.device_indexed_blocks, b.device_indexed_blocks);
    check_eq("host_indexed_blocks", a.host_indexed_blocks, b.host_indexed_blocks);

    const auto check_ranked = [&](const char* label, const std::vector<GdsRankedUnit>& lhs,
                                  const std::vector<GdsRankedUnit>& rhs) {
        if (lhs.size() != rhs.size()) {
            diffs.push_back(std::string(label) + ".size: " + std::to_string(lhs.size()) +
                            " != " + std::to_string(rhs.size()));
            return;
        }
        for (std::size_t i = 0; i < lhs.size(); ++i) {
            const auto& u = lhs[i];
            const auto& v = rhs[i];
            if (u.kind != v.kind || u.hash != v.hash || u.parent_hash != v.parent_hash || u.ordinary != v.ordinary ||
                u.fresh != v.fresh || u.device_ready != v.device_ready || u.mixed_tier != v.mixed_tier ||
                u.is_host_leaf != v.is_host_leaf || u.tokens != v.tokens || u.fallback_tokens != v.fallback_tokens ||
                u.sequence != v.sequence || u.depth_tokens != v.depth_tokens || !near_eq(u.stamp, v.stamp) ||
                !near_eq(u.host_stamp, v.host_stamp) || !near_eq(u.benefit, v.benefit) ||
                !near_eq(u.size_blocks, v.size_blocks) || !near_eq(u.score, v.score)) {
                diffs.push_back(std::string(label) + "[" + std::to_string(i) + "] mismatch for " + u.hash.ToString());
            }
        }
    };
    check_ranked("device_ranked", a.device_ranked, b.device_ranked);
    check_ranked("host_backed_ranked", a.host_backed_ranked, b.host_backed_ranked);
    check_ranked("host_ranked", a.host_ranked, b.host_ranked);

    if (a.cleaning_ranked.size() != b.cleaning_ranked.size()) {
        diffs.push_back("cleaning_ranked.size mismatch");
    } else {
        for (std::size_t i = 0; i < a.cleaning_ranked.size(); ++i) {
            const auto& u = a.cleaning_ranked[i];
            const auto& v = b.cleaning_ranked[i];
            if (u.hash != v.hash || u.sequence != v.sequence || u.tokens != v.tokens || !near_eq(u.score, v.score)) {
                diffs.push_back("cleaning_ranked[" + std::to_string(i) + "] mismatch");
            }
        }
    }

    if (a.device_orphans != b.device_orphans) {
        diffs.push_back("device_orphans mismatch");
    }

    if (a.host_unused.size() != b.host_unused.size()) {
        diffs.push_back("host_unused.size mismatch");
    } else {
        for (std::size_t i = 0; i < a.host_unused.size(); ++i) {
            const auto& u = a.host_unused[i];
            const auto& v = b.host_unused[i];
            if (u.hash != v.hash || u.group_id != v.group_id || u.depth_tokens != v.depth_tokens ||
                u.dead_orphan != v.dead_orphan) {
                diffs.push_back("host_unused[" + std::to_string(i) + "] mismatch");
            }
        }
    }

    if (ckpt_meta_mode == CkptMetaCompare::kExact && a.ckpt_meta.size() != b.ckpt_meta.size()) {
        diffs.push_back("ckpt_meta.size: " + std::to_string(a.ckpt_meta.size()) +
                        " != " + std::to_string(b.ckpt_meta.size()));
    } else {
        for (const auto& [hash, u] : a.ckpt_meta) {
            const auto it = b.ckpt_meta.find(hash);
            if (it == b.ckpt_meta.end()) {
                diffs.push_back("ckpt_meta missing " + hash.ToString());
                continue;
            }
            const auto& v = it->second;
            if (u.parent_hash != v.parent_hash || u.tokens != v.tokens || u.fallback_tokens != v.fallback_tokens ||
                !near_eq(u.stamp, v.stamp) || !near_eq(u.host_stamp, v.host_stamp) || !near_eq(u.benefit, v.benefit) ||
                u.sequence != v.sequence || u.fresh != v.fresh || u.available != v.available ||
                u.device_ready != v.device_ready) {
                diffs.push_back("ckpt_meta mismatch for " + hash.ToString());
            }
        }
    }
    return diffs;
}

void ExpectSnapshotsMatch(const GdsRankSnapshot& a, const GdsRankSnapshot& b, CkptMetaCompare ckpt_meta_mode) {
    CHECK(a.epoch == b.epoch);
    CHECK(a.disk_route_losses == b.disk_route_losses);
    const auto diffs = SnapshotMismatches(a, b, ckpt_meta_mode);
    if (!diffs.empty()) {
        std::string msg = "snapshots diverged:";
        for (const auto& d : diffs) msg += "\n  - " + d;
        FAIL_CHECK(msg);
    }
}

void ExpectSnapshotsEquivalent(const GdsRankSnapshot& prod, const GdsRankSnapshot& full_tree) {
    ExpectSnapshotsMatch(prod, full_tree, CkptMetaCompare::kOmitFullTreeOnly);
}

}  // namespace

TEST_CASE("GdsAsyncRankerTest.EqualEpochWithDifferentBatchTimingIsBitExact") {
    // Regression test for TP8 determinism under adversarial worker timing:
    // Rank 1 synchronizes immediately after a Disk erase batch (epoch E3), whereas Rank 2
    // submits epoch E3 and epoch E4 back-to-back behind a large backlog. Both ranks must
    // receive exact epoch E3 from SnapshotAt(E3) and bit-identical snapshots at epoch E4.
    const auto specs = HybridSpecs();
    for (int iter = 0; iter < 20; ++iter) {
        BlockPool dev1{64, {1, 1}}, host1{64, {1, 1}}, disk1{64, {1, 1}};
        BlockPool dev2{64, {1, 1}}, host2{64, {1, 1}}, disk2{64, {1, 1}};
        auto c1 = MakeCoordinator(specs, kPage, dev1, false, &host1, &disk1, nullptr, false, true, 0);
        auto c2 = MakeCoordinator(specs, kPage, dev2, false, &host2, &disk2, nullptr, false, true, 0);
        c1.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}, {0.01, 0.01}));
        c2.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}, {0.01, 0.01}));
        auto& s1 = CacheCoordinatorTestAccess::Store(c1);
        auto& s2 = CacheCoordinatorTestAccess::Store(c2);

        const auto chain_a = TestChain::Make(100 + iter * 1000, 4);
        const auto chain_b = TestChain::Make(500 + iter * 1000, 4);
        const auto chain_c = TestChain::Make(900 + iter * 1000, 1);

        auto setup_rank = [&](CacheCoordinator& c, BlockPool& dev, BlockPool& disk, CacheStore& s) {
            PublishChain(c, chain_a);
            PublishChain(c, chain_b);
            CopyChainToDisk(c, disk, chain_a);
            CopyChainToDisk(c, disk, chain_b);
            // Leave B's Page 0 on Device + Disk; move B's Pages 1..3 and State to Disk only.
            const auto st_loc = s.LocationOf(dev, 1, CacheKey{.group_id = 1, .content_hash = chain_b.Hash()});
            REQUIRE(st_loc);
            REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(c, 1, *st_loc));
            for (int p = 3; p >= 1; --p) {
                const auto kv_loc =
                    s.LocationOf(dev, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{chain_b.hashes[p]}});
                REQUIRE(kv_loc);
                REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(c, 0, *kv_loc));
            }
        };
        setup_rank(c1, dev1, disk1, s1);
        setup_rank(c2, dev2, disk2, s2);
        REQUIRE(c1.Evictor().GdsRanker()->SyncAndSnapshot());
        REQUIRE(c2.Evictor().GdsRanker()->SyncAndSnapshot());

        // Backlog batch (epoch E2): push identical watermark updates on both ranks without waiting.
        for (int k = 0; k < 2000; ++k) {
            PrefixMutationEvent ev;
            ev.kind = PrefixMutationKind::kWatermarkUpdate;
            ev.value1 = static_cast<double>(k) * 1e-4;
            ev.value2 = static_cast<double>(k) * 1e-4;
            c1.Evictor().GdsRanker()->PushEvent(ev);
            c2.Evictor().GdsRanker()->PushEvent(ev);
        }
        const auto e2_1 = c1.Evictor().GdsRanker()->FlushAsync();
        const auto e2_2 = c2.Evictor().GdsRanker()->FlushAsync();
        REQUIRE(e2_1 == e2_2);

        // Epoch E3: Disk-erase B's Page 0 (still present on Device, so route stays alive).
        const CacheKey b_p0{.group_id = 0, .content_hash = ContentHash{chain_b.hashes[0]}};
        REQUIRE(c1.Disk().DropUnreadableEntry(b_p0));
        REQUIRE(c2.Disk().DropUnreadableEntry(b_p0));
        const auto e3_1 = c1.Evictor().GdsRanker()->FlushAsync();
        const auto e3_2 = c2.Evictor().GdsRanker()->FlushAsync();
        REQUIRE(e3_1 == e3_2);

        // Rank 1 waits at E3 BEFORE E4 is submitted; Rank 2 immediately submits E4.
        auto snap3_1 = c1.Evictor().GdsRanker()->SnapshotAt(e3_1);
        REQUIRE(snap3_1);
        CHECK(snap3_1->epoch == e3_1);

        // Epoch E4: ordinary publish on both ranks.
        PublishChain(c1, chain_c);
        PublishChain(c2, chain_c);
        const auto e4_1 = c1.Evictor().GdsRanker()->FlushAsync();
        const auto e4_2 = c2.Evictor().GdsRanker()->FlushAsync();
        REQUIRE(e4_1 == e4_2);

        auto snap3_2 = c2.Evictor().GdsRanker()->SnapshotAt(e3_2);
        REQUIRE(snap3_2);
        CHECK(snap3_2->epoch == e3_2);
        ExpectSnapshotsMatch(*snap3_1, *snap3_2, CkptMetaCompare::kExact);

        auto snap4_1 = c1.Evictor().GdsRanker()->SnapshotAt(e4_1);
        auto snap4_2 = c2.Evictor().GdsRanker()->SnapshotAt(e4_2);
        REQUIRE(snap4_1);
        REQUIRE(snap4_2);
        ExpectSnapshotsMatch(*snap4_1, *snap4_2, CkptMetaCompare::kExact);
    }
}

TEST_CASE("GdsAsyncRankerTest.BrokenDiskOnlyOnLargeTreeUpdatesCountsAndRouteLosses") {
    // Tree has >512 boundary nodes (513-page chain + 1-page Disk-only chain = 514 boundaries).
    // Dropping the 1-page Disk-only checkpoint's KV via DropUnreadableEntry must be observed
    // incrementally at any tree size (no <=512 threshold).
    const auto specs = HybridSpecs();
    BlockPool device{600, {1, 1}};
    BlockPool host{64, {1, 1}};
    BlockPool disk{64, {1, 1}};
    auto cache = MakeCoordinator(specs, kPage, device, false, &host, &disk, nullptr, false, true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}, {0.01, 0.01}));
    auto& store = CacheCoordinatorTestAccess::Store(cache);

    const auto big_chain = TestChain::Make(1000, 513);
    const auto small_disk = TestChain::Make(900000, 1);
    PublishChain(cache, big_chain);
    PublishChain(cache, small_disk);
    CopyChainToDisk(cache, disk, small_disk);

    // Evict small_disk completely off Device so it is purely Disk-only.
    {
        const auto st = store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = small_disk.Hash()});
        REQUIRE(st);
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *st));
        const auto kv =
            store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{small_disk.hashes[0]}});
        REQUIRE(kv);
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 0, *kv));
    }

    auto snap_before = cache.Evictor().GdsRanker()->SyncAndSnapshot();
    REQUIRE(snap_before);
    CHECK(snap_before->total_boundary_nodes > 512u);
    CHECK(snap_before->disk_recoverable_units == 1u);
    CHECK(snap_before->broken_units == 0u);
    CHECK(snap_before->disk_route_losses == 0u);
    ExpectSnapshotsEquivalent(*snap_before, *cache.Evictor().GdsRanker()->SnapshotFullTreeForTest());

    REQUIRE(
        cache.Disk().DropUnreadableEntry(CacheKey{.group_id = 0, .content_hash = ContentHash{small_disk.hashes[0]}}));

    auto snap_after = cache.Evictor().GdsRanker()->SyncAndSnapshot();
    REQUIRE(snap_after);
    CHECK(snap_after->disk_recoverable_units == 0u);
    CHECK(snap_after->broken_units == 1u);
    CHECK(snap_after->disk_route_losses == 1u);
    ExpectSnapshotsEquivalent(*snap_after, *cache.Evictor().GdsRanker()->SnapshotFullTreeForTest());
}

TEST_CASE("GdsAsyncRankerTest.DeviceAncestorOfPureDiskEndpointIsRankedWithoutFallback") {
    // Page 0 sits on Device + Disk; Pages 1..3 and State sit on Disk only.
    // Unified active-set Disk-frontier expansion must rank the Disk endpoint in device_ranked
    // so Device capacity planning evicts Page 0 via GDS instead of falling back to lossy fallback.
    const auto specs = HybridSpecs();
    BlockPool device{32, {1, 1}};
    BlockPool host{32, {1, 1}};
    BlockPool disk{32, {1, 1}};
    auto cache = MakeCoordinator(specs, kPage, device, false, &host, &disk, nullptr, false, true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}, {0.01, 0.01}));
    auto& store = CacheCoordinatorTestAccess::Store(cache);

    const auto chain = TestChain::Make(100, 4);
    PublishChain(cache, chain);
    CopyChainToDisk(cache, disk, chain);

    // Evict State and Pages 1..3 from Device, leaving only Page 0 on Device.
    {
        const auto st = store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = chain.Hash()});
        REQUIRE(st);
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *st));
        for (int p = 3; p >= 1; --p) {
            const auto kv =
                store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{chain.hashes[p]}});
            REQUIRE(kv);
            REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 0, *kv));
        }
    }

    auto snap = cache.Evictor().GdsRanker()->SyncAndSnapshot();
    REQUIRE(snap);
    ExpectSnapshotsEquivalent(*snap, *cache.Evictor().GdsRanker()->SnapshotFullTreeForTest());
    const bool found_endpoint = std::any_of(snap->device_ranked.begin(), snap->device_ranked.end(),
                                            [&](const GdsRankedUnit& u) { return u.hash == chain.Hash(); });
    CHECK(found_endpoint);

    auto dev_pins = DrainEmptyBlocks(device);
    std::pmr::monotonic_buffer_resource arena;
    AdmissionCandidateConstraints constraints{&arena};
    auto demands = EmptyBlockDemands(store);
    demands[0].any_bucket_blocks = 1;
    auto plan = PlanTieredDeviceEviction(store, cache.Evictor().GdsRanker(), constraints, demands, &arena);
    REQUIRE(plan.has_value());
    REQUIRE((plan->gds && plan->gds->tiered));
    CHECK(plan->gds->tiered->stats.fallback_blocks == 0u);
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
    CHECK(ResolveBoundaryRecovery(store, chain.Hash()).Available());
}

TEST_CASE("GdsAsyncRankerTest.WideWeightDoesNotOverflowCapacityUnits") {
    // Weights exceeding INT32_MAX (e.g., coprime group packing LCM > 2^31-1) must not truncate
    // dev_kv_units / host_kv_units / dev_state_units / host_state_units to signed 32-bit int.
    GdsRankConfig cfg;
    cfg.prefix_granularity = kPage;
    cfg.num_groups = 2;
    cfg.num_state_groups = 1;
    cfg.group_is_state = {false, true};
    cfg.group_is_prefix_closed = {true, false};
    cfg.group_is_sliding = {false, false};
    cfg.group_is_replayable = {false, false};
    cfg.group_sliding_window = {0, 0};
    cfg.group_sink_blocks = {0, 0};
    cfg.group_blocks_per_boundary = {1, 1};
    cfg.group_block_granularity = {kPage, 0};
    cfg.device_group_weights = {3'000'000'000LL, 3'000'000'000LL};
    cfg.device_scale = 3'000'000'000LL;
    cfg.host_group_weights = {3'000'000'000LL, 3'000'000'000LL};
    cfg.host_scale = 3'000'000'000LL;
    cfg.host_group_packing = {1, 1};
    cfg.has_host_tier = true;
    cfg.has_disk_tier = false;
    cfg.write_back_evictions = true;
    cfg.prefill_cost = {1.0, 0.0};

    GdsRankWorker worker(cfg);
    const auto chain = TestChain::Make(42, 1);
    const ContentHash h{chain.hashes[0]};

    worker.PushEvent(
        PrefixMutationEvent{.kind = PrefixMutationKind::kBoundaryLink, .hash = h, .tokens = kPage, .tail_tokens = 0});
    worker.PushEvent(PrefixMutationEvent{.kind = PrefixMutationKind::kEntryRegister,
                                         .tier = CacheTier::kDevice,
                                         .key = CacheKey{.group_id = 0, .content_hash = h}});
    worker.PushEvent(PrefixMutationEvent{.kind = PrefixMutationKind::kEntryRegister,
                                         .tier = CacheTier::kDevice,
                                         .key = CacheKey{.group_id = 1, .content_hash = h}});
    worker.PushEvent(PrefixMutationEvent{
        .kind = PrefixMutationKind::kCheckpointObserve, .flag = false, .hash = h, .tokens = kPage, .sequence = 1});

    auto snap_dev = worker.SyncAndSnapshot();
    REQUIRE(snap_dev);
    REQUIRE(snap_dev->device_ranked.size() == 1u);
    CHECK_THAT(snap_dev->device_ranked[0].size_blocks, Catch::Matchers::WithinULP(static_cast<double>(2.0), 4));
    CHECK(snap_dev->device_ranked[0].score > 0.0);

    // Move to Host-only and verify 64-bit host_kv_units & host_state_units.
    worker.PushEvent(PrefixMutationEvent{.kind = PrefixMutationKind::kEntryRegister,
                                         .tier = CacheTier::kHost,
                                         .key = CacheKey{.group_id = 0, .content_hash = h}});
    worker.PushEvent(PrefixMutationEvent{.kind = PrefixMutationKind::kEntryRegister,
                                         .tier = CacheTier::kHost,
                                         .key = CacheKey{.group_id = 1, .content_hash = h}});
    worker.PushEvent(PrefixMutationEvent{.kind = PrefixMutationKind::kEntryErase,
                                         .tier = CacheTier::kDevice,
                                         .key = CacheKey{.group_id = 0, .content_hash = h}});
    worker.PushEvent(PrefixMutationEvent{.kind = PrefixMutationKind::kEntryErase,
                                         .tier = CacheTier::kDevice,
                                         .key = CacheKey{.group_id = 1, .content_hash = h}});

    auto snap_host = worker.SyncAndSnapshot();
    REQUIRE(snap_host);
    REQUIRE(snap_host->host_ranked.size() == 1u);
    CHECK_THAT(snap_host->host_ranked[0].size_blocks, Catch::Matchers::WithinULP(static_cast<double>(2.0), 4));
    CHECK(snap_host->host_ranked[0].score > 0.0);
    ExpectSnapshotsEquivalent(*snap_host, *worker.SnapshotFullTreeForTest());
}

TEST_CASE("GdsAsyncRankerTest.UnifiedActiveSetMatchesFullTreeOracle") {
    // Differential property test comparing production unified O(N_mem) buildSnapshot() against
    // the test-only full-tree oracle across mixed Device/Host/Disk, dirty/clean Host ancestors,
    // broken Disk routes, shared vs sole pure-Disk owners, and both non-SWA and SWA models.
    auto run_scenario = [](bool use_swa) {
        std::vector<CacheGroupSpec> specs;
        if (!use_swa) {
            specs = HybridSpecs();
        } else {
            specs = {
                {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPage},
                {.attn_kind = AttnKind::kSlidingWindow,
                 .sliding_window = 2 * kPage,
                 .cache_blocks_per_lcm_block = 1,
                 .block_granularity = kPage},
                {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
            };
        }
        const std::uint32_t state_g = use_swa ? 2u : 1u;
        const std::vector<std::int32_t> packing =
            use_swa ? std::vector<std::int32_t>{1, 1, 1} : std::vector<std::int32_t>{1, 1};
        BlockPool device{128, packing};
        BlockPool host{128, packing};
        BlockPool disk{128, packing};
        auto cache = MakeCoordinator(specs, kPage, device, false, &host, &disk, nullptr, false, true, 0);
        cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds(
            {1.0, 0.0}, use_swa ? std::vector<double>{0.01, 0.01, 0.01} : std::vector<double>{0.01, 0.01}));
        auto& store = CacheCoordinatorTestAccess::Store(cache);

        auto copy_to_host = [&](const TestChain& c, int from_page = 0) {
            for (int p = from_page; p < static_cast<int>(c.hashes.size()); ++p) {
                for (std::uint32_t g = 0; g < state_g; ++g) {
                    CacheKey k{.group_id = g, .content_hash = ContentHash{c.hashes[p]}};
                    if (!cache.Host().ContainsHostCachedBlock(k)) {
                        auto blk = host.AcquireBlock(g);
                        cache.Host().CacheHostBlock(blk, k, std::nullopt);
                    }
                }
            }
            CacheKey sk{.group_id = state_g, .content_hash = c.Hash()};
            if (!cache.Host().ContainsHostCachedBlock(sk)) {
                auto blk = host.AcquireBlock(state_g);
                cache.Host().CacheHostBlock(blk, sk, std::nullopt);
            }
        };
        auto copy_to_disk = [&](const TestChain& c, int from_page = 0) {
            for (int p = from_page; p < static_cast<int>(c.hashes.size()); ++p) {
                for (std::uint32_t g = 0; g < state_g; ++g) {
                    CacheKey k{.group_id = g, .content_hash = ContentHash{c.hashes[p]}};
                    if (!cache.Disk().ContainsDiskCachedBlock(k)) {
                        auto blk = disk.AcquireBlock(g);
                        cache.Disk().CacheDiskBlock(blk, k, {});
                    }
                }
            }
            CacheKey sk{.group_id = state_g, .content_hash = c.Hash()};
            if (!cache.Disk().ContainsDiskCachedBlock(sk)) {
                auto blk = disk.AcquireBlock(state_g);
                cache.Disk().CacheDiskBlock(blk, sk, {});
            }
        };
        auto evict_dev_suffix = [&](const TestChain& c, int from_page) {
            if (const auto loc =
                    store.LocationOf(device, state_g, CacheKey{.group_id = state_g, .content_hash = c.Hash()})) {
                REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, state_g, *loc));
            }
            for (int p = static_cast<int>(c.hashes.size()) - 1; p >= from_page; --p) {
                for (std::uint32_t g = 0; g < state_g; ++g) {
                    if (const auto loc = store.LocationOf(
                            device, g, CacheKey{.group_id = g, .content_hash = ContentHash{c.hashes[p]}})) {
                        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, g, *loc));
                    }
                }
            }
        };
        auto evict_host_suffix = [&](const TestChain& c, int from_page) {
            CacheKey sk{.group_id = state_g, .content_hash = c.Hash()};
            if (cache.Host().ContainsHostCachedBlock(sk)) {
                REQUIRE(CacheCoordinatorTestAccess::EvictHostCachedBlock(cache, sk));
            }
            for (int p = static_cast<int>(c.hashes.size()) - 1; p >= from_page; --p) {
                for (std::uint32_t g = 0; g < state_g; ++g) {
                    CacheKey k{.group_id = g, .content_hash = ContentHash{c.hashes[p]}};
                    if (cache.Host().ContainsHostCachedBlock(k)) {
                        REQUIRE(CacheCoordinatorTestAccess::EvictHostCachedBlock(cache, k));
                    }
                }
            }
        };
        auto check_equiv = [&]() {
            auto act = cache.Evictor().GdsRanker()->SyncAndSnapshot();
            auto full = cache.Evictor().GdsRanker()->SnapshotFullTreeForTest();
            REQUIRE(act);
            REQUIRE(full);
            ExpectSnapshotsEquivalent(*act, *full);
        };

        // 1) Branching tree: shared prefix P0 (page 0) -> branch A (pages 1..3) & branch B (pages 1..4).
        const auto chain_a = TestChain::Make(100, 4);
        TestChain chain_b;
        chain_b.tokens.assign(chain_a.tokens.begin(), chain_a.tokens.begin() + kPage);
        for (int t = 0; t < 4 * kPage; ++t) chain_b.tokens.push_back(7000 + t);
        {
            ContentHash prior;
            for (int p = 0; p < 5; ++p) {
                prior = HashPrefixPage(std::span{chain_b.tokens}.subspan(static_cast<std::size_t>(p) * kPage, kPage),
                                       prior);
                chain_b.hashes.push_back(prior.ToString());
            }
        }
        const auto chain_a_mid = chain_a.Prefix(2);

        PublishChain(cache, chain_a_mid);
        PublishChain(cache, chain_a);
        PublishChain(cache, chain_b);
        check_equiv();

        // 2) Copy A_mid and A to Disk only (leaving page 0 on Device+Host clean, pages 1..3 on Disk only).
        copy_to_host(chain_a, 0);
        copy_to_disk(chain_a_mid, 0);
        copy_to_disk(chain_a, 0);
        evict_dev_suffix(chain_a, 1);
        evict_dev_suffix(chain_a_mid, 1);
        evict_host_suffix(chain_a, 1);
        evict_host_suffix(chain_a_mid, 1);
        check_equiv();

        // 3) Copy B to Disk (skipping page 0 on Disk so page 0 is dirty on Host if we drop page 0 Disk),
        //    and move B's suffix off Device/Host.
        copy_to_disk(chain_b, 1);
        evict_dev_suffix(chain_b, 1);
        check_equiv();

        // 4) Drop page 0 from Disk -> page 0 is now Device+Host ONLY (dirty Host ancestor of pure-Disk A_mid/A/B!).
        REQUIRE(
            cache.Disk().DropUnreadableEntry(CacheKey{.group_id = 0, .content_hash = ContentHash{chain_a.hashes[0]}}));
        check_equiv();

        // 5) Evict page 0 from Device -> page 0 is dirty Host-only ancestor of pure-Disk A_mid, A, B!
        evict_dev_suffix(chain_a, 0);
        check_equiv();

        // 6) Re-copy page 0 KV to Disk (now clean Host ancestor shared by 3 pure-Disk checkpoints),
        //    then break A_mid and B on Disk so A becomes the SOLE available pure-Disk owner of page 0 Host KV!
        for (std::uint32_t g = 0; g < state_g; ++g) {
            CacheKey k{.group_id = g, .content_hash = ContentHash{chain_a.hashes[0]}};
            if (!cache.Disk().ContainsDiskCachedBlock(k)) {
                auto blk = disk.AcquireBlock(g);
                cache.Disk().CacheDiskBlock(blk, k, {});
            }
        }
        check_equiv();
        REQUIRE(cache.Disk().DropUnreadableEntry(CacheKey{.group_id = state_g, .content_hash = chain_a_mid.Hash()}));
        REQUIRE(
            cache.Disk().DropUnreadableEntry(CacheKey{.group_id = 0, .content_hash = ContentHash{chain_b.hashes[2]}}));
        check_equiv();

        // 7) Also add an independent 2-page chain C with Device-only page 0 and Disk-only page 1 + State.
        const auto chain_c = TestChain::Make(50000, 2);
        PublishChain(cache, chain_c);
        copy_to_disk(chain_c, 0);
        evict_dev_suffix(chain_c, 1);
        check_equiv();
    };

    run_scenario(/*use_swa=*/false);
    run_scenario(/*use_swa=*/true);
}

TEST_CASE("GdsAsyncRankerTest.TwoHostSegmentsResumesCleanSuffixWithoutLogicalLoss") {
    // A02: Host full, Device empty. A is Host-only (1 page + State), B is clean on Host+Disk
    // (4 pages + State). Requesting 2 blocks split across {1, 2} segments must resume B's
    // remaining clean pages on segment 2 instead of spilling into logical eviction of A.
    const auto specs = HybridSpecs();
    BlockPool device{32, {1, 1}};
    BlockPool host{7, {1, 1}};
    BlockPool disk{32, {1, 1}};
    auto cache = MakeCoordinator(specs, kPage, device, false, &host, &disk, nullptr, false, true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}, {0.01, 0.01}));
    auto& store = CacheCoordinatorTestAccess::Store(cache);

    const auto chain_a = TestChain::Make(100, 1);
    const auto chain_b = TestChain::Make(500, 4);
    PublishChain(cache, chain_a);
    PublishChain(cache, chain_b);
    CopyChainToHost(cache, host, chain_a);
    CopyChainToHost(cache, host, chain_b);
    CopyChainToDisk(cache, disk, chain_b);

    // Evict both A and B off Device so both are Host-resident.
    for (const auto& c : {chain_a, chain_b}) {
        const auto st = store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = c.Hash()});
        REQUIRE(st);
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *st));
        for (auto it = c.hashes.rbegin(); it != c.hashes.rend(); ++it) {
            const auto kv = store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{*it}});
            REQUIRE(kv);
            REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 0, *kv));
        }
    }
    REQUIRE(host.NumEmptyLcmBlocks() == 0);
    REQUIRE(cache.Evictor().GdsRanker()->SyncAndSnapshot());

    const std::array<std::uint32_t, 2> groups{0, 0};
    const std::array<std::int32_t, 2> buckets{0, 0};
    const std::array<std::size_t, 2> ends{1, 2};
    auto alloc = PlanTieredHostAllocation(store, cache.Evictor().GdsRanker(), groups, buckets, ends,
                                          /*allow_logical_loss=*/true, /*prefix=*/true);
    REQUIRE(alloc.accepted_segments == 2u);
    REQUIRE(alloc.plan);
    CHECK(alloc.plan->stats.logical_evictions == 0u);
    CHECK_THAT(alloc.plan->stats.host_watermark, Catch::Matchers::WithinULP(static_cast<double>(0.0), 4));

    std::pmr::monotonic_buffer_resource arena;
    auto victims = TieredVictims(alloc.plan, &arena);
    CacheCoordinatorTestAccess::CommitVictims(cache, victims);
    CHECK(ResolveBoundaryRecovery(store, chain_a.Hash()).Available());
    CHECK(ResolveBoundaryRecovery(store, chain_b.Hash()).Available());
}

TEST_CASE("GdsAsyncRankerTest.DirtyStateCleanKvUsesSharedCleanBeforeLogicalLoss") {
    // A03 + P0-2: Two branches share 3 clean Host+Disk pages (0..2), while their leaf pages
    // and States are dirty on Host only. With allow_loss=true, Stage 3 must reclaim the
    // deepest shared clean page (page 2) instead of logically dropping a branch or page 0.
    const auto specs = HybridSpecs();
    BlockPool device{32, {1, 1}};
    BlockPool host{7, {1, 1}};
    BlockPool disk{32, {1, 1}};
    auto cache = MakeCoordinator(specs, kPage, device, false, &host, &disk, nullptr, false, true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}, {0.01, 0.01}));
    auto& store = CacheCoordinatorTestAccess::Store(cache);

    const auto branch_a = TestChain::Make(100, 4);
    TestChain branch_b;
    branch_b.tokens.assign(branch_a.tokens.begin(), branch_a.tokens.begin() + 3 * kPage);
    for (int t = 0; t < kPage; ++t) branch_b.tokens.push_back(9000 + t);
    {
        ContentHash prior;
        for (int p = 0; p < 4; ++p) {
            prior =
                HashPrefixPage(std::span{branch_b.tokens}.subspan(static_cast<std::size_t>(p) * kPage, kPage), prior);
            branch_b.hashes.push_back(prior.ToString());
        }
    }

    PublishChain(cache, branch_a);
    PublishChain(cache, branch_b);
    CopyChainToHost(cache, host, branch_a);
    CopyChainToHost(cache, host, branch_b);
    // Persist ONLY shared pages 0..2 KV to Disk (leaf page 3 + both States stay dirty on Host).
    for (int p = 0; p < 3; ++p) {
        auto blk = disk.AcquireBlock(0);
        cache.Disk().CacheDiskBlock(blk, CacheKey{.group_id = 0, .content_hash = ContentHash{branch_a.hashes[p]}}, {});
    }
    // Evict both branches off Device so Host holds them.
    for (const auto& c : {branch_a, branch_b}) {
        const auto st = store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = c.Hash()});
        REQUIRE(st);
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *st));
        for (auto it = c.hashes.rbegin(); it != c.hashes.rend(); ++it) {
            if (const auto kv =
                    store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{*it}})) {
                REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 0, *kv));
            }
        }
    }
    REQUIRE(host.NumEmptyLcmBlocks() == 0);
    REQUIRE(cache.Evictor().GdsRanker()->SyncAndSnapshot());

    const std::array<std::uint32_t, 1> groups{0};
    const std::array<std::int32_t, 1> buckets{0};
    const std::array<std::size_t, 1> ends{1};
    auto alloc = PlanTieredHostAllocation(store, cache.Evictor().GdsRanker(), groups, buckets, ends,
                                          /*allow_logical_loss=*/true, /*prefix=*/true);
    REQUIRE(alloc.accepted_segments == 1u);
    REQUIRE(alloc.plan);
    CHECK(alloc.plan->stats.logical_evictions == 0u);
    CHECK_THAT(alloc.plan->stats.host_watermark, Catch::Matchers::WithinULP(static_cast<double>(0.0), 4));

    std::pmr::monotonic_buffer_resource arena;
    auto victims = TieredVictims(alloc.plan, &arena);
    CacheCoordinatorTestAccess::CommitVictims(cache, victims);
    CHECK(ResolveBoundaryRecovery(store, branch_a.Hash()).Available());
    CHECK(ResolveBoundaryRecovery(store, branch_b.Hash()).Available());
    // Deepest shared clean page (page 2) is released before page 0!
    CHECK(
        cache.Host().ContainsHostCachedBlock(CacheKey{.group_id = 0, .content_hash = ContentHash{branch_a.hashes[0]}}));
    CHECK_FALSE(
        cache.Host().ContainsHostCachedBlock(CacheKey{.group_id = 0, .content_hash = ContentHash{branch_a.hashes[2]}}));
}

TEST_CASE("GdsAsyncRankerTest.DiskMemBackedProtectsDiskOnlyKvAndEvictsBackupCheckpoint") {
    // A04: A has Device State + Disk-only KV + Disk State; B has full Device+Disk 4-page chain.
    // Full Disk requesting 2 blocks may release A's redundant Disk State but MUST preserve A's
    // unique Disk KV and take the remaining block from B.
    const auto specs = HybridSpecs();
    BlockPool device{32, {1, 1}};
    BlockPool host{32, {1, 1}};
    BlockPool disk{7, {1, 1}};
    auto cache = MakeCoordinator(specs, kPage, device, false, &host, &disk, nullptr, false, true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}, {0.01, 0.01}));
    auto& store = CacheCoordinatorTestAccess::Store(cache);

    const auto chain_a = TestChain::Make(100, 1);
    const auto chain_b = TestChain::Make(500, 4);
    PublishChain(cache, chain_a);
    PublishChain(cache, chain_b);
    CopyChainToDisk(cache, disk, chain_a);
    CopyChainToDisk(cache, disk, chain_b);
    // Evict A's KV from Device (leaving A's State on Device, A's KV Disk-only).
    const auto a_dev_kv =
        store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{chain_a.hashes[0]}});
    REQUIRE(a_dev_kv);
    REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 0, *a_dev_kv));
    REQUIRE(disk.NumEmptyLcmBlocks() == 0);

    const std::array<std::uint32_t, 2> groups{0, 0};
    const std::array<std::int32_t, 2> buckets{0, 0};
    auto batch = cache.Disk().AcquireDiskBlocksPrefix(groups, buckets);
    CHECK(batch.allocated == 2u);
    CHECK(
        cache.Disk().ContainsDiskCachedBlock(CacheKey{.group_id = 0, .content_hash = ContentHash{chain_a.hashes[0]}}));
    CHECK(ResolveBoundaryRecovery(store, chain_a.Hash()).Available());
    CHECK(ResolveBoundaryRecovery(store, chain_b.Hash()).Available());
}

TEST_CASE("GdsAsyncRankerTest.DiskGdsDoesNotFallbackToUnguardedLruOnPartialHistory") {
    // A05: Two Host checkpoints C1 and C2 share Disk-only Page 0 KV (no Disk State at all).
    // Full Disk under GDS must NOT let block-level LRU evict shared ancestor Page 0 and
    // cascade-break both live Host checkpoints.
    const auto specs = HybridSpecs();
    BlockPool device{32, {1, 1}};
    BlockPool host{32, {1, 1}};
    BlockPool disk{1, {1, 1}};
    auto cache = MakeCoordinator(specs, kPage, device, false, &host, &disk, nullptr, false, true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}, {0.01, 0.01}));
    auto& store = CacheCoordinatorTestAccess::Store(cache);

    const auto branch_a = TestChain::Make(100, 2);
    TestChain branch_b;
    branch_b.tokens.assign(branch_a.tokens.begin(), branch_a.tokens.begin() + kPage);
    for (int t = 0; t < kPage; ++t) branch_b.tokens.push_back(8000 + t);
    {
        ContentHash prior;
        for (int p = 0; p < 2; ++p) {
            prior =
                HashPrefixPage(std::span{branch_b.tokens}.subspan(static_cast<std::size_t>(p) * kPage, kPage), prior);
            branch_b.hashes.push_back(prior.ToString());
        }
    }
    PublishChain(cache, branch_a);
    PublishChain(cache, branch_b);
    CopyChainToHost(cache, host, branch_a);
    CopyChainToHost(cache, host, branch_b);
    // Put shared Page 0 on Disk only; keep Page 1 + States on Host only.
    {
        auto dkv = disk.AcquireBlock(0);
        cache.Disk().CacheDiskBlock(dkv, CacheKey{.group_id = 0, .content_hash = ContentHash{branch_a.hashes[0]}}, {});
        REQUIRE(CacheCoordinatorTestAccess::EvictHostCachedBlock(
            cache, CacheKey{.group_id = 0, .content_hash = ContentHash{branch_a.hashes[0]}}));
    }
    for (const auto& c : {branch_a, branch_b}) {
        const auto dst = store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = c.Hash()});
        REQUIRE(dst);
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *dst));
        for (auto it = c.hashes.rbegin(); it != c.hashes.rend(); ++it) {
            if (const auto dkv =
                    store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{*it}})) {
                REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 0, *dkv));
            }
        }
    }
    REQUIRE(disk.NumEmptyLcmBlocks() == 0);

    const std::array<std::uint32_t, 1> groups{0};
    const std::array<std::int32_t, 1> buckets{0};
    auto batch = cache.Disk().AcquireDiskBlocksPrefix(groups, buckets);
    CHECK(batch.allocated == 0u);
    CHECK(ResolveBoundaryRecovery(store, branch_a.Hash()).Available());
    CHECK(ResolveBoundaryRecovery(store, branch_b.Hash()).Available());
}

TEST_CASE("GdsAsyncRankerTest.DiskHeapSurvivesAvoidRetryAndNonDiskChildRemoval") {
    // A06: (1) Avoiding all Disk victims and retrying without avoid must preserve all candidates.
    // (2) Removing a Device-only child checkpoint must promote its Disk-only parent into the heap.
    const auto specs = HybridSpecs();
    BlockPool device{32, {1, 1}};
    BlockPool host{32, {1, 1}};
    BlockPool disk{3, {1, 1}};
    auto cache = MakeCoordinator(specs, kPage, device, false, &host, &disk, nullptr, false, true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}, {0.01, 0.01}));
    auto& store = CacheCoordinatorTestAccess::Store(cache);

    const auto child = TestChain::Make(100, 3);
    const auto parent = child.Prefix(2);
    PublishChain(cache, parent);
    PublishChain(cache, child);
    CopyChainToDisk(cache, disk, parent);
    // Evict parent from Device so parent is Disk-only while child stays Device-only.
    {
        const auto pst = store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = parent.Hash()});
        REQUIRE(pst);
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *pst));
    }
    REQUIRE(disk.NumEmptyLcmBlocks() == 0);

    // While child lives on Device, parent is not an all-tier leaf -> cannot evict parent.
    const std::array<std::uint32_t, 1> groups{0};
    const std::array<std::int32_t, 1> buckets{0};
    CHECK(cache.Disk().AcquireDiskBlocksPrefix(groups, buckets).allocated == 0u);

    // Now evict Device-only child -> BoundaryTree observer must auto-promote Disk parent!
    {
        const auto cst = store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = child.Hash()});
        REQUIRE(cst);
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *cst));
    }

    // First attempt avoids all victims -> 0 allocated, heap must NOT lose parent!
    auto declined =
        cache.Disk().AcquireDiskBlocksPrefix(groups, buckets, [](std::uint32_t, CacheBlockLocation) { return true; });
    CHECK(declined.allocated == 0u);
    CHECK(declined.declined_eviction);

    // Second attempt without avoid -> must succeed and allocate 1 block by evicting parent!
    auto ok = cache.Disk().AcquireDiskBlocksPrefix(groups, buckets);
    CHECK(ok.allocated == 1u);
}

TEST_CASE("GdsAsyncRankerTest.DiskRouteLossCountedWhenDeviceCopyIsUnusable") {
    // A08 residual: Page 0 Disk-only, Page 1 Device+Disk, Page 2 + State Disk-only.
    // Erasing Page 1 from Disk breaks the route (Device lacks Page 0) and must increment disk_route_losses.
    const auto specs = HybridSpecs();
    BlockPool device{32, {1, 1}};
    BlockPool host{32, {1, 1}};
    BlockPool disk{32, {1, 1}};
    auto cache = MakeCoordinator(specs, kPage, device, false, &host, &disk, nullptr, false, true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}, {0.01, 0.01}));
    auto& store = CacheCoordinatorTestAccess::Store(cache);

    const auto chain = TestChain::Make(100, 3);
    PublishChain(cache, chain);
    CopyChainToDisk(cache, disk, chain);
    // Evict State, Page 2, and Page 0 from Device, leaving ONLY Page 1 on Device + Disk.
    {
        const auto st = store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = chain.Hash()});
        REQUIRE(st);
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *st));
        for (int p : {2, 0}) {
            const auto kv =
                store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{chain.hashes[p]}});
            REQUIRE(kv);
            REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 0, *kv));
        }
    }
    auto snap_before = cache.Evictor().GdsRanker()->SyncAndSnapshot();
    REQUIRE(snap_before);
    CHECK(snap_before->disk_route_losses == 0u);
    CHECK(snap_before->broken_units == 0u);

    REQUIRE(cache.Disk().DropUnreadableEntry(CacheKey{.group_id = 0, .content_hash = ContentHash{chain.hashes[1]}}));
    auto snap_after = cache.Evictor().GdsRanker()->SyncAndSnapshot();
    REQUIRE(snap_after);
    CHECK(snap_after->broken_units == 1u);
    CHECK(snap_after->disk_route_losses == 1u);
}

TEST_CASE("GdsAsyncRankerTest.DeviceOnlyPageZeroWithDiskSuffixMigratesWithoutLogicalLoss") {
    // A09 residual: Page 0 is on Device ONLY (not on Disk!), Pages 1..3 + State are Disk-only.
    // Under write-back with free Host capacity, evicting Page 0 must write back Page 0 to Host
    // without requiring State to be on Device, keeping 0 logical evictions and a valid route.
    const auto specs = HybridSpecs();
    BlockPool device{32, {1, 1}};
    BlockPool host{32, {1, 1}};
    BlockPool disk{32, {1, 1}};
    auto cache = MakeCoordinator(specs, kPage, device, false, &host, &disk, nullptr, false, true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}, {0.01, 0.01}));
    auto& store = CacheCoordinatorTestAccess::Store(cache);

    const auto chain = TestChain::Make(100, 4);
    PublishChain(cache, chain);
    // Persist ONLY Pages 1..3 KV and State to Disk (Page 0 stays Device-only!).
    for (int p = 1; p < 4; ++p) {
        auto blk = disk.AcquireBlock(0);
        cache.Disk().CacheDiskBlock(blk, CacheKey{.group_id = 0, .content_hash = ContentHash{chain.hashes[p]}}, {});
    }
    {
        auto blk = disk.AcquireBlock(1);
        cache.Disk().CacheDiskBlock(blk, CacheKey{.group_id = 1, .content_hash = chain.Hash()}, {});
    }
    // Evict State and Pages 1..3 from Device so Page 0 is Device-only.
    {
        const auto st = store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = chain.Hash()});
        REQUIRE(st);
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *st));
        for (int p = 3; p >= 1; --p) {
            const auto kv =
                store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{chain.hashes[p]}});
            REQUIRE(kv);
            REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 0, *kv));
        }
    }
    REQUIRE(cache.Evictor().GdsRanker()->SyncAndSnapshot());

    auto dev_pins = DrainEmptyBlocks(device);
    std::pmr::monotonic_buffer_resource arena;
    AdmissionCandidateConstraints constraints{&arena};
    auto demands = EmptyBlockDemands(store);
    demands[0].any_bucket_blocks = 1;
    auto plan = PlanTieredDeviceEviction(store, cache.Evictor().GdsRanker(), constraints, demands, &arena);
    REQUIRE(plan.has_value());
    REQUIRE((plan->gds && plan->gds->tiered));
    CHECK(plan->gds->tiered->stats.fallback_blocks == 0u);
    CHECK(plan->gds->tiered->stats.logical_evictions == 0u);
    REQUIRE(plan->gds->tiered->host_copies.size() == 1u);
    CHECK(plan->gds->tiered->host_copies[0] == (CacheKey{.group_id = 0, .content_hash = ContentHash{chain.hashes[0]}}));
}

TEST_CASE("GdsAsyncRankerTest.DiskOnlyTailLogicalAncestorMatchesFullTreeBenefit") {
    // Gemini P1-1: 6-token Disk-only tail parent and 8-token Device child are siblings in
    // BoundaryTree (both hang off page 0) but parent->child in CheckpointTree. Production
    // snapshot must pull in the Disk-only tail logical ancestor and match full-tree benefit.
    const auto specs = HybridSpecs();
    BlockPool device{32, {1, 1}};
    BlockPool host{32, {1, 1}};
    BlockPool disk{32, {1, 1}};
    auto cache = MakeCoordinator(specs, kPage, device, false, &host, &disk, nullptr, false, true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}, {0.01, 0.01}));
    auto& store = CacheCoordinatorTestAccess::Store(cache);

    const auto full_chain = TestChain::Make(100, 2);  // 8 tokens
    const std::vector<std::int32_t> tail_tokens(full_chain.tokens.begin(), full_chain.tokens.begin() + 6);
    const ContentHash p0_hash{full_chain.hashes[0]};
    const ContentHash tail_hash = HashPrefixPage(std::span{tail_tokens}.subspan(kPage, 2), p0_hash);

    // Publish 6-token tail checkpoint.
    {
        const std::vector<std::string> full_page_hashes{full_chain.hashes[0]};
        const TailPublication tail_pub{.tail_tokens = 2, .hash = tail_hash};
        std::vector<BlockTable> tables(cache.NumGroups());
        auto admitted = AdmitForTest(cache, tables, 6);
        REQUIRE(admitted);
        cache.CacheCompletedBlocks(
            tables,
            RequestProgress{.completed_pages = CompletedPages{.tokens = tail_tokens,
                                                              .prefix_hashes = full_page_hashes,
                                                              .tail = tail_pub,
                                                              .publish_state = true,
                                                              .boundary_kind = CacheBoundaryKind::kEndpoint},
                            .num_computed_tokens = 6},
            admitted->access_epoch);
        cache.Free(tables);
    }
    // Copy 6-token tail + page 0 to Disk and evict tail KV & State from Device.
    {
        auto d0 = disk.AcquireBlock(0);
        cache.Disk().CacheDiskBlock(d0, CacheKey{.group_id = 0, .content_hash = p0_hash}, {});
        auto dt = disk.AcquireBlock(0);
        cache.Disk().CacheDiskBlock(dt, CacheKey{.group_id = 0, .content_hash = tail_hash}, {});
        auto ds = disk.AcquireBlock(1);
        cache.Disk().CacheDiskBlock(ds, CacheKey{.group_id = 1, .content_hash = tail_hash}, {});
        const auto st = store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = tail_hash});
        REQUIRE(st);
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *st));
        if (const auto kv = store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = tail_hash})) {
            REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 0, *kv));
        }
        const auto tail_rec = ResolveBoundaryRecovery(store, tail_hash);
        REQUIRE(tail_rec.Available());
        REQUIRE_FALSE(tail_rec.ready);
    }

    // Now publish 8-token full-page child on Device.
    PublishChain(cache, full_chain);

    auto act = cache.Evictor().GdsRanker()->SyncAndSnapshot();
    auto full = cache.Evictor().GdsRanker()->SnapshotFullTreeForTest();
    REQUIRE(act);
    REQUIRE(full);
    ExpectSnapshotsEquivalent(*act, *full);
    const auto mit = act->ckpt_meta.find(full_chain.Hash());
    REQUIRE(mit != act->ckpt_meta.end());
    CHECK(mit->second.fallback_tokens == 6);
}

TEST_CASE("GdsAsyncRankerTest.HostLosslessMinimizePreservesContiguousPrefix") {
    // Gemini P2-2: With packing=2 on Host KV, page 2 shares a parent with a pinned slot while
    // pages 0 and 1 fill one parent. Minimizing removals for 1 parent (2 slots) must NOT
    // restore page 2 while leaving pages 0 & 1 removed (no shallow prefix hole).
    const std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = kPage},
        {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    BlockPool device{16, {2, 1}};
    BlockPool host{3, {2, 1}};
    BlockPool disk{16, {2, 1}};
    auto cache = MakeCoordinator(specs, kPage, device, false, &host, &disk, nullptr, false, true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}, {0.01, 0.01}));
    auto& store = CacheCoordinatorTestAccess::Store(cache);

    const auto chain = TestChain::Make(100, 3);
    PublishChain(cache, chain);
    CopyChainToHost(cache, host, chain);
    CopyChainToDisk(cache, disk, chain);
    // Pin the remaining slot in page 2's parent so freeing page 2 alone cannot free a parent.
    auto host_pin = host.AcquireBlock(0);
    REQUIRE(host_pin);
    REQUIRE(host.NumEmptyLcmBlocks() == 0);

    // Move chain off Device so it is Host-only (clean on Disk).
    {
        const auto st = store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = chain.Hash()});
        REQUIRE(st);
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *st));
        for (auto it = chain.hashes.rbegin(); it != chain.hashes.rend(); ++it) {
            const auto kv = store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{*it}});
            REQUIRE(kv);
            REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 0, *kv));
        }
    }
    REQUIRE(cache.Evictor().GdsRanker()->SyncAndSnapshot());

    const std::array<std::uint32_t, 2> groups{0, 0};
    const std::array<std::int32_t, 2> buckets{0, 0};
    const std::array<std::size_t, 1> ends{2};
    auto alloc = PlanTieredHostAllocation(store, cache.Evictor().GdsRanker(), groups, buckets, ends,
                                          /*allow_logical_loss=*/false, /*prefix=*/true);
    REQUIRE(alloc.accepted_segments == 1u);
    REQUIRE(alloc.plan);

    std::pmr::monotonic_buffer_resource arena;
    auto victims = TieredVictims(alloc.plan, &arena);
    CacheCoordinatorTestAccess::CommitVictims(cache, victims);
    const bool p0 =
        cache.Host().ContainsHostCachedBlock(CacheKey{.group_id = 0, .content_hash = ContentHash{chain.hashes[0]}});
    const bool p1 =
        cache.Host().ContainsHostCachedBlock(CacheKey{.group_id = 0, .content_hash = ContentHash{chain.hashes[1]}});
    const bool p2 =
        cache.Host().ContainsHostCachedBlock(CacheKey{.group_id = 0, .content_hash = ContentHash{chain.hashes[2]}});
    // If page 0 or page 1 was evicted, page 2 must NOT remain cached as an island!
    if (!p0 || !p1) {
        CHECK_FALSE(p2);
    }
}

TEST_CASE("GdsAsyncRankerTest.SwaPromiseReadinessMatchesDirectResolution") {
    // Gemini P2-4: Verify both directions of SWA + Promise readiness against ResolveBoundaryRecovery:
    // (a) SWA KV has Promise only -> pending_units == 1, ready_units == 0.
    // (b) State on Device + Promise + published Host KV -> ready_units == 1, pending_units == 0.
    GdsRankConfig cfg;
    cfg.prefix_granularity = kPage;
    cfg.num_groups = 3;
    cfg.num_state_groups = 1;
    cfg.group_is_state = {false, false, true};
    cfg.group_is_prefix_closed = {true, false, false};
    cfg.group_is_sliding = {false, true, false};
    cfg.group_is_replayable = {false, false, false};
    cfg.group_sliding_window = {0, kPage, 0};
    cfg.group_sink_blocks = {0, 0, 0};
    cfg.group_blocks_per_boundary = {1, 1, 1};
    cfg.group_block_granularity = {kPage, kPage, 0};
    cfg.device_group_weights = {1, 1, 1};
    cfg.device_scale = 1;
    cfg.host_group_weights = {1, 1, 1};
    cfg.host_scale = 1;
    cfg.host_group_packing = {1, 1, 1};
    cfg.has_host_tier = true;
    cfg.has_disk_tier = false;
    cfg.write_back_evictions = true;
    cfg.prefill_cost = {1.0, 0.0};

    GdsRankWorker worker(cfg);
    const auto chain = TestChain::Make(42, 1);
    const ContentHash h{chain.hashes[0]};

    // Case A: Full KV + State published on Host, SWA KV has Promise ONLY -> pending, NOT ready!
    worker.PushEvent(
        PrefixMutationEvent{.kind = PrefixMutationKind::kBoundaryLink, .hash = h, .tokens = kPage, .tail_tokens = 0});
    worker.PushEvent(PrefixMutationEvent{.kind = PrefixMutationKind::kEntryRegister,
                                         .tier = CacheTier::kHost,
                                         .key = CacheKey{.group_id = 0, .content_hash = h}});
    worker.PushEvent(PrefixMutationEvent{
        .kind = PrefixMutationKind::kHostPromise, .flag = true, .key = CacheKey{.group_id = 1, .content_hash = h}});
    worker.PushEvent(PrefixMutationEvent{.kind = PrefixMutationKind::kEntryRegister,
                                         .tier = CacheTier::kHost,
                                         .key = CacheKey{.group_id = 2, .content_hash = h}});
    worker.PushEvent(PrefixMutationEvent{
        .kind = PrefixMutationKind::kCheckpointObserve, .flag = false, .hash = h, .tokens = kPage, .sequence = 1});

    auto snap_a = worker.SyncAndSnapshot();
    REQUIRE(snap_a);
    CHECK(snap_a->ready_units == 0u);
    CHECK(snap_a->pending_units == 1u);
    ExpectSnapshotsEquivalent(*snap_a, *worker.SnapshotFullTreeForTest());

    // Case B: Publish SWA KV on Host, move State to Device + add write-back Promise on State -> ready, NOT pending!
    worker.PushEvent(PrefixMutationEvent{.kind = PrefixMutationKind::kEntryRegister,
                                         .tier = CacheTier::kHost,
                                         .key = CacheKey{.group_id = 1, .content_hash = h}});
    worker.PushEvent(PrefixMutationEvent{
        .kind = PrefixMutationKind::kHostPromise, .flag = false, .key = CacheKey{.group_id = 1, .content_hash = h}});
    worker.PushEvent(PrefixMutationEvent{.kind = PrefixMutationKind::kEntryErase,
                                         .tier = CacheTier::kHost,
                                         .key = CacheKey{.group_id = 2, .content_hash = h}});
    worker.PushEvent(PrefixMutationEvent{.kind = PrefixMutationKind::kEntryRegister,
                                         .tier = CacheTier::kDevice,
                                         .key = CacheKey{.group_id = 2, .content_hash = h}});
    worker.PushEvent(PrefixMutationEvent{
        .kind = PrefixMutationKind::kHostPromise, .flag = true, .key = CacheKey{.group_id = 2, .content_hash = h}});

    auto snap_b = worker.SyncAndSnapshot();
    REQUIRE(snap_b);
    CHECK(snap_b->ready_units == 1u);
    CHECK(snap_b->pending_units == 0u);
    ExpectSnapshotsEquivalent(*snap_b, *worker.SnapshotFullTreeForTest());
}

TEST_CASE("GdsAsyncRankerTest.DiskGdsMinimizeNeverRestoresChildAfterEvictingParent") {
    // Regression: Disk-only chain P (5 pages) -> C (6 pages), requesting 5 KV blocks.
    // Evicting C promotes P; once P (5 pages) is evicted, Minimize() MUST NOT restore C
    // while keeping P evicted (which would leave C's State on Disk unrecoverable).
    const auto specs = HybridSpecs();
    BlockPool device{64, {1, 1}};
    BlockPool host{64, {1, 1}};
    BlockPool disk{32, {1, 1}};
    auto cache =
        MakeCoordinator(specs, kPage, device, false, &host, &disk, nullptr, false, /*write_back_evictions=*/true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}, {0.01, 0.01}));
    auto& store = CacheCoordinatorTestAccess::Store(cache);

    const auto c = TestChain::Make(100, 6);
    const auto p = c.Prefix(5);
    PublishChain(cache, p);
    PublishChain(cache, c);
    CopyChainToDisk(cache, disk, p);
    CopyChainToDisk(cache, disk, c);
    for (const auto& h : {c.Hash(), p.Hash()}) {
        const auto s_loc = store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = h});
        REQUIRE(s_loc);
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *s_loc));
    }
    for (const auto& h : c.hashes) {
        const auto kv_loc = store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{h}});
        REQUIRE(kv_loc);
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 0, *kv_loc));
    }
    REQUIRE(ResolveBoundaryRecovery(store, c.Hash()).Available());

    auto disk_pins = DrainEmptyBlocks(disk);
    const std::array<std::uint32_t, 5> g{0, 0, 0, 0, 0};
    const std::array<std::int32_t, 5> b{0, 0, 0, 0, 0};
    CHECK(cache.Disk().AcquireDiskBlocksPrefix(g, b).allocated == 5u);

    const bool c_state = cache.Disk().ContainsDiskCachedBlock(CacheKey{.group_id = 1, .content_hash = c.Hash()});
    CHECK((!c_state || ResolveBoundaryRecovery(store, c.Hash()).Available()));
    CHECK_FALSE(c_state);
}

TEST_CASE("GdsAsyncRankerTest.DiskGdsPurgesStaleInteriorEntriesAndClearsOnRetainingStorage") {
    // Regression: in a multi-turn Disk-only chain, interior Disk checkpoints must be purged from
    // GdsDiskEvictionIndex rather than remaining stale across PlanPrefix() calls, and
    // ClearCacheRetainingStorage() must clear the Disk GDS eviction index.
    const auto specs = HybridSpecs();
    BlockPool device{64, {1, 1}};
    BlockPool host{64, {1, 1}};
    BlockPool disk{64, {1, 1}};
    auto cache =
        MakeCoordinator(specs, kPage, device, false, &host, &disk, nullptr, false, /*write_back_evictions=*/true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}, {0.01, 0.01}));
    auto& store = CacheCoordinatorTestAccess::Store(cache);

    const auto full = TestChain::Make(200, 12);
    for (int len = 1; len <= 12; ++len) {
        const auto sub = full.Prefix(len);
        PublishChain(cache, sub);
        CopyChainToDisk(cache, disk, sub);
    }
    // Evict everything off Device so all 12 checkpoints are Disk-only (only len=12 is a leaf).
    for (int len = 12; len >= 1; --len) {
        const auto sub = full.Prefix(len);
        const auto s_loc = store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = sub.Hash()});
        REQUIRE(s_loc);
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *s_loc));
    }
    for (const auto& h : full.hashes) {
        const auto kv_loc = store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{h}});
        if (kv_loc) {
            REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 0, *kv_loc));
        }
    }

    // Trigger one declined PlanPrefix() to drain any remaining pre-child leaf entries.
    {
        auto disk_pins = DrainEmptyBlocks(disk);
        const std::array<std::uint32_t, 1> g{0};
        const std::array<std::int32_t, 1> b{0};
        auto declined =
            cache.Disk().AcquireDiskBlocksPrefix(g, b, [](std::uint32_t, CacheBlockLocation) { return true; });
        CHECK(declined.allocated == 0u);
        CHECK(declined.declined_eviction);
    }
    // Only the single true leaf (len=12) should remain tracked in the Disk GDS heap!
    CHECK(cache.Disk().GdsTrackedLeaves() == 1u);

    // ClearCacheRetainingStorage() must also clear the Disk GDS heap and tracked leaves.
    cache.ClearCacheRetainingStorage();
    CHECK(cache.Disk().GdsTrackedLeaves() == 0u);
    CHECK(cache.Disk().GdsHeapSize() == 0u);
}

TEST_CASE("GdsAsyncRankerTest.SwaMultiPageDevicePrefixDoesNotFalseMissOnCoveredPages") {
    // Regression: swaFirstMissingInPage() returns `hi` when a page is fully covered;
    // taking `min(first_miss, hi)` without checking `< hi` turned every earlier covered page's
    // `hi` (and an empty sink `sink_end == 0`) into a false miss, collapsing `split` and
    // misclassifying live Host blocks as `host_unused`.
    const std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPage},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 4 * kPage,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = kPage},
        {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    BlockPool device{64, {1, 1, 1}};
    BlockPool host{64, {1, 1, 1}};
    BlockPool disk{64, {1, 1, 1}};
    auto cache =
        MakeCoordinator(specs, kPage, device, false, &host, &disk, nullptr, false, /*write_back_evictions=*/true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}, {0.01, 0.01, 0.01}));
    auto& store = CacheCoordinatorTestAccess::Store(cache);

    // 4-page chain (16 tokens; active SWA window covers pages 0..3).
    // Keep pages 0..2 on Device ONLY, and move page 3's SWA KV + State to Host ONLY
    // (page 3 Full KV is on Device + Host; pages 0..2 are NOT on Host).
    const auto chain = TestChain::Make(100, 4);
    PublishChain(cache, chain);
    for (std::uint32_t g : {0u, 1u}) {
        auto blk = host.AcquireBlock(g);
        cache.Host().CacheHostBlock(blk, CacheKey{.group_id = g, .content_hash = ContentHash{chain.hashes[3]}},
                                    std::nullopt);
    }
    {
        auto blk = host.AcquireBlock(2);
        cache.Host().CacheHostBlock(blk, CacheKey{.group_id = 2, .content_hash = chain.Hash()}, std::nullopt);
    }
    for (std::uint32_t g : {2u, 1u}) {
        const auto dev_loc =
            store.LocationOf(device, g, CacheKey{.group_id = g, .content_hash = ContentHash{chain.hashes[3]}});
        REQUIRE(dev_loc);
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, g, *dev_loc));
    }

    const auto direct = ResolveBoundaryRecovery(store, chain.Hash());
    REQUIRE(direct.Available());
    REQUIRE(direct.ready);

    auto snap = cache.Evictor().GdsRanker()->SyncAndSnapshot();
    REQUIRE(snap);
    CHECK(snap->ready_units == 1u);
    CHECK(snap->broken_units == 0u);
    CHECK(snap->host_unused.empty());
    ExpectSnapshotsEquivalent(*snap, *cache.Evictor().GdsRanker()->SnapshotFullTreeForTest());

    // Part B: Copy all 4 pages + State to Disk, evict Device + Host so chain is Disk-only
    // with `sink_blocks == 0`, then break and repair page 0's SWA block on Disk to exercise
    // evaluateCkptAvailable() with empty sink and multi-page SWA window.
    for (const auto& h : chain.hashes) {
        for (std::uint32_t g : {0u, 1u}) {
            auto blk = disk.AcquireBlock(g);
            cache.Disk().CacheDiskBlock(blk, CacheKey{.group_id = g, .content_hash = ContentHash{h}}, {});
        }
    }
    {
        auto blk = disk.AcquireBlock(2);
        cache.Disk().CacheDiskBlock(blk, CacheKey{.group_id = 2, .content_hash = chain.Hash()}, {});
    }
    for (const auto& h : chain.hashes) {
        for (std::uint32_t g : {0u, 1u}) {
            if (const auto dev_loc =
                    store.LocationOf(device, g, CacheKey{.group_id = g, .content_hash = ContentHash{h}})) {
                REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, g, *dev_loc));
            }
            if (cache.Host().ContainsHostCachedBlock(CacheKey{.group_id = g, .content_hash = ContentHash{h}})) {
                REQUIRE(CacheCoordinatorTestAccess::EvictHostCachedBlock(
                    cache, CacheKey{.group_id = g, .content_hash = ContentHash{h}}));
            }
        }
    }
    REQUIRE(
        CacheCoordinatorTestAccess::EvictHostCachedBlock(cache, CacheKey{.group_id = 2, .content_hash = chain.Hash()}));

    auto snap_disk = cache.Evictor().GdsRanker()->SyncAndSnapshot();
    REQUIRE(snap_disk);
    CHECK(snap_disk->disk_recoverable_units == 1u);
    CHECK(snap_disk->broken_units == 0u);
    CHECK(snap_disk->disk_route_losses == 0u);
    ExpectSnapshotsEquivalent(*snap_disk, *cache.Evictor().GdsRanker()->SnapshotFullTreeForTest());

    REQUIRE(cache.Disk().DropUnreadableEntry(CacheKey{.group_id = 1, .content_hash = ContentHash{chain.hashes[0]}}));
    auto snap_broken = cache.Evictor().GdsRanker()->SyncAndSnapshot();
    REQUIRE(snap_broken);
    CHECK(snap_broken->broken_units == 1u);
    CHECK(snap_broken->disk_route_losses == 1u);

    auto repaired_blk = disk.AcquireBlock(1);
    cache.Disk().CacheDiskBlock(repaired_blk, CacheKey{.group_id = 1, .content_hash = ContentHash{chain.hashes[0]}},
                                {});
    auto snap_repaired = cache.Evictor().GdsRanker()->SyncAndSnapshot();
    REQUIRE(snap_repaired);
    CHECK(snap_repaired->disk_recoverable_units == 1u);
    CHECK(snap_repaired->broken_units == 0u);
    ExpectSnapshotsEquivalent(*snap_repaired, *cache.Evictor().GdsRanker()->SnapshotFullTreeForTest());
}

TEST_CASE("GdsAsyncRankerTest.DiskGdsMinimizeNeverRestoresSiblingLeafSharingEvictedPrefix") {
    // Regression: two Disk-only sibling leaves C1, C2 share a 3-page prefix P0..P2 with NO
    // checkpoint at P2. Requesting 3 KV blocks evicts C1 (1 private KV) then C2 (1 private KV +
    // 3 shared KV pages). Minimize() must NOT restore C1 after C2 evicted the shared prefix P0..P2.
    const auto specs = HybridSpecs();
    BlockPool device{64, {1, 1}};
    BlockPool host{64, {1, 1}};
    BlockPool disk{32, {1, 1}};
    auto cache =
        MakeCoordinator(specs, kPage, device, false, &host, &disk, nullptr, false, /*write_back_evictions=*/true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}, {0.01, 0.01}));
    auto& store = CacheCoordinatorTestAccess::Store(cache);

    const auto c1 = TestChain::Make(100, 4);
    TestChain c2 = c1.Prefix(3);
    {
        std::vector<std::int32_t> page4{900, 901, 902, 903};
        c2.tokens.insert(c2.tokens.end(), page4.begin(), page4.end());
        c2.hashes.push_back(HashPrefixPage(page4, ContentHash{c2.hashes.back()}).ToString());
    }
    // Publish ONLY leaves C1 and C2 (no checkpoint at the fork P2).
    PublishChain(cache, c1);
    PublishChain(cache, c2);
    CopyChainToDisk(cache, disk, c1);
    CopyChainToDisk(cache, disk, c2);

    // Move both leaves off Device so they are Disk-only.
    for (const auto& h : {c1.Hash(), c2.Hash()}) {
        const auto s_loc = store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = h});
        REQUIRE(s_loc);
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *s_loc));
    }
    for (const auto& chain : {c1, c2}) {
        for (const auto& h : chain.hashes) {
            if (const auto kv_loc =
                    store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{h}})) {
                REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 0, *kv_loc));
            }
        }
    }
    REQUIRE(ResolveBoundaryRecovery(store, c1.Hash()).Available());
    REQUIRE(ResolveBoundaryRecovery(store, c2.Hash()).Available());

    auto disk_pins = DrainEmptyBlocks(disk);
    const std::array<std::uint32_t, 3> g{0, 0, 0};
    const std::array<std::int32_t, 3> b{0, 0, 0};
    CHECK(cache.Disk().AcquireDiskBlocksPrefix(g, b).allocated == 3u);

    // Neither C1 nor C2 may be left with a Disk State whose shared prefix was evicted.
    for (const auto& h : {c1.Hash(), c2.Hash()}) {
        const bool has_state = cache.Disk().ContainsDiskCachedBlock(CacheKey{.group_id = 1, .content_hash = h});
        CHECK((!has_state || ResolveBoundaryRecovery(store, h).Available()));
    }
    CHECK_FALSE(cache.Disk().ContainsDiskCachedBlock(CacheKey{.group_id = 1, .content_hash = c1.Hash()}));
    CHECK_FALSE(cache.Disk().ContainsDiskCachedBlock(CacheKey{.group_id = 1, .content_hash = c2.Hash()}));
}

TEST_CASE("GdsAsyncRankerTest.DiskGdsMinimizeRestoresSiblingLeafWhenDeviceHoldsSharedPrefix") {
    // Regression: same forkless sibling topology as above (C1, C2 sharing P0..P2 with no
    // checkpoint at P2), EXCEPT Device still retains the 3 shared prefix pages P0..P2 while
    // each leaf's private page 3 and State live on Disk only. When C2's group alone covers
    // the 3-block KV demand (page 3 + P0..P2 on Disk = 4 KV blocks), Minimize() should
    // restore C1 because Device(P0..P2) + Disk(C1) remains fully recoverable!
    const auto specs = HybridSpecs();
    BlockPool device{64, {1, 1}};
    BlockPool host{64, {1, 1}};
    BlockPool disk{32, {1, 1}};
    auto cache =
        MakeCoordinator(specs, kPage, device, false, &host, &disk, nullptr, false, /*write_back_evictions=*/true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}, {0.01, 0.01}));
    auto& store = CacheCoordinatorTestAccess::Store(cache);

    const auto c1 = TestChain::Make(100, 4);
    TestChain c2 = c1.Prefix(3);
    {
        std::vector<std::int32_t> page4{900, 901, 902, 903};
        c2.tokens.insert(c2.tokens.end(), page4.begin(), page4.end());
        c2.hashes.push_back(HashPrefixPage(page4, ContentHash{c2.hashes.back()}).ToString());
    }
    PublishChain(cache, c1);
    PublishChain(cache, c2);
    CopyChainToDisk(cache, disk, c1);
    CopyChainToDisk(cache, disk, c2);

    // Evict ONLY each leaf's State and private page 3 from Device; keep shared P0..P2 on Device!
    for (const auto& chain : {c1, c2}) {
        const auto s_loc = store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = chain.Hash()});
        REQUIRE(s_loc);
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *s_loc));
        const auto kv3_loc =
            store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{chain.hashes[3]}});
        REQUIRE(kv3_loc);
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 0, *kv3_loc));
    }
    REQUIRE(ResolveBoundaryRecovery(store, c1.Hash()).Available());
    REQUIRE(ResolveBoundaryRecovery(store, c2.Hash()).Available());

    auto disk_pins = DrainEmptyBlocks(disk);
    const std::array<std::uint32_t, 3> g{0, 0, 0};
    const std::array<std::int32_t, 3> b{0, 0, 0};
    CHECK(cache.Disk().AcquireDiskBlocksPrefix(g, b).allocated == 3u);

    // Exactly one sibling (C1, restored by Minimize) must survive and remain fully recoverable!
    const bool c1_state = cache.Disk().ContainsDiskCachedBlock(CacheKey{.group_id = 1, .content_hash = c1.Hash()});
    const bool c2_state = cache.Disk().ContainsDiskCachedBlock(CacheKey{.group_id = 1, .content_hash = c2.Hash()});
    CHECK(c1_state);
    CHECK_FALSE(c2_state);
    CHECK(ResolveBoundaryRecovery(store, c1.Hash()).Available());
    CHECK_FALSE(ResolveBoundaryRecovery(store, c2.Hash()).Available());
}

TEST_CASE("GdsAsyncRankerTest.DiskGdsMinimizeLargeSiblingFanoutReusesDevicePrefix") {
    // Regression: S = 128 sibling leaves share a D = 256-page forkless prefix cached on both
    // Device and Disk, with 1 private KV block + 1 State block per leaf on Disk only (packing=1
    // unified LCM pool, so each leaf frees 1 KV parent and 1 State parent). Requesting 255 KV
    // blocks pops all 128 leaves (first 127 free 127 KV parents < 255; the 128th frees 1 + 256
    // = 257 KV parents >= 255), then Minimize() restores all 127 earlier siblings in O(S + D)
    // by reusing memoized Device prefix coverage across siblings.
    constexpr int kSharedPages = 256;
    constexpr int kNumSiblings = 128;
    const auto specs = HybridSpecs();
    BlockPool device{2048, {1, 1}};
    BlockPool host{64, {1, 1}};
    BlockPool disk{1024, {1, 1}};
    auto cache =
        MakeCoordinator(specs, kPage, device, false, &host, &disk, nullptr, false, /*write_back_evictions=*/true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}, {0.01, 0.01}));
    auto& store = CacheCoordinatorTestAccess::Store(cache);

    const auto shared = TestChain::Make(100, kSharedPages);
    std::vector<TestChain> leaves;
    leaves.reserve(kNumSiblings);
    for (int i = 0; i < kNumSiblings; ++i) {
        TestChain leaf = shared;
        const std::int32_t base_tok = 100000 + i * kPage;
        std::vector<std::int32_t> tail_page{base_tok, base_tok + 1, base_tok + 2, base_tok + 3};
        leaf.tokens.insert(leaf.tokens.end(), tail_page.begin(), tail_page.end());
        leaf.hashes.push_back(HashPrefixPage(tail_page, ContentHash{shared.hashes.back()}).ToString());
        PublishChain(cache, leaf);
        CopyChainToDisk(cache, disk, leaf);
        // Evict ONLY the leaf's State and private page from Device; keep all 256 shared pages on Device!
        const auto s_loc = store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = leaf.Hash()});
        REQUIRE(s_loc);
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *s_loc));
        const auto kv_loc =
            store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{leaf.hashes.back()}});
        REQUIRE(kv_loc);
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 0, *kv_loc));
        leaves.push_back(std::move(leaf));
    }

    auto disk_pins = DrainEmptyBlocks(disk);
    const std::vector<std::uint32_t> g(255, 0u);
    const std::vector<std::int32_t> b(255, 0);
    CHECK(cache.Disk().AcquireDiskBlocksPrefix(g, b).allocated == 255u);

    int surviving = 0;
    for (const auto& leaf : leaves) {
        const bool has_state =
            cache.Disk().ContainsDiskCachedBlock(CacheKey{.group_id = 1, .content_hash = leaf.Hash()});
        if (has_state) {
            ++surviving;
            CHECK(ResolveBoundaryRecovery(store, leaf.Hash()).Available());
        }
    }
    CHECK(surviving == kNumSiblings - 1);
}

TEST_CASE("GdsAsyncRankerTest.DiskGdsMinimizeLargeDiskOnlySiblingFanoutRejectsAllInLinearTime") {
    // Regression: same S = 128 sibling leaves sharing a D = 256-page forkless prefix, EXCEPT
    // the shared prefix is Disk-only (evicted from Device too). Requesting 255 blocks pops all
    // 128 leaves; Minimize() checks all 127 earlier siblings (since 258 >= 255 fits without any
    // single sibling) and must reject every one in O(S + D) using monotonic `route_failed` /
    // `hit_kept` memos rather than invalidating across rejected leaf siblings.
    constexpr int kSharedPages = 256;
    constexpr int kNumSiblings = 128;
    const auto specs = HybridSpecs();
    BlockPool device{2048, {1, 1}};
    BlockPool host{64, {1, 1}};
    BlockPool disk{1024, {1, 1}};
    auto cache =
        MakeCoordinator(specs, kPage, device, false, &host, &disk, nullptr, false, /*write_back_evictions=*/true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}, {0.01, 0.01}));
    auto& store = CacheCoordinatorTestAccess::Store(cache);

    const auto shared = TestChain::Make(100, kSharedPages);
    std::vector<TestChain> leaves;
    leaves.reserve(kNumSiblings);
    for (int i = 0; i < kNumSiblings; ++i) {
        TestChain leaf = shared;
        const std::int32_t base_tok = 200000 + i * kPage;
        std::vector<std::int32_t> tail_page{base_tok, base_tok + 1, base_tok + 2, base_tok + 3};
        leaf.tokens.insert(leaf.tokens.end(), tail_page.begin(), tail_page.end());
        leaf.hashes.push_back(HashPrefixPage(tail_page, ContentHash{shared.hashes.back()}).ToString());
        PublishChain(cache, leaf);
        CopyChainToDisk(cache, disk, leaf);
        const auto s_loc = store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = leaf.Hash()});
        REQUIRE(s_loc);
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *s_loc));
        const auto kv_loc =
            store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{leaf.hashes.back()}});
        REQUIRE(kv_loc);
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 0, *kv_loc));
        leaves.push_back(std::move(leaf));
    }
    // Evict all 256 shared prefix pages from Device so the entire tree is Disk-only.
    for (auto it = shared.hashes.rbegin(); it != shared.hashes.rend(); ++it) {
        const auto kv_loc = store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{*it}});
        REQUIRE(kv_loc);
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 0, *kv_loc));
    }

    auto disk_pins = DrainEmptyBlocks(disk);
    const std::vector<std::uint32_t> g(255, 0u);
    const std::vector<std::int32_t> b(255, 0);
    CHECK(cache.Disk().AcquireDiskBlocksPrefix(g, b).allocated == 255u);

    int surviving = 0;
    for (const auto& leaf : leaves) {
        const bool has_state =
            cache.Disk().ContainsDiskCachedBlock(CacheKey{.group_id = 1, .content_hash = leaf.Hash()});
        CHECK((!has_state || ResolveBoundaryRecovery(store, leaf.Hash()).Available()));
        if (has_state) ++surviving;
    }
    CHECK(surviving == 0);
}

TEST_CASE("GdsAsyncRankerTest.DiskKvWriteBeforeStateTransitionsDiskOnlyOkAndCoalescesRepair") {
    // Regression: writing Disk KV pages before tip State must stay fast and transition
    // disk_only_ok once State arrives; repairing multiple Disk KV pages under a broken
    // Disk-only checkpoint in one batch must coalesce and restore disk_recoverable_units.
    const auto specs = HybridSpecs();
    BlockPool device{64, {1, 1}};
    BlockPool host{64, {1, 1}};
    BlockPool disk{256, {1, 1}};
    auto cache =
        MakeCoordinator(specs, kPage, device, false, &host, &disk, nullptr, false, /*write_back_evictions=*/true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}, {0.01, 0.01}));
    auto& store = CacheCoordinatorTestAccess::Store(cache);

    const auto chain = TestChain::Make(100, 16);
    PublishChain(cache, chain);

    // Phase 1: Write all 16 KV pages to Disk BEFORE Disk State exists.
    for (const auto& h : chain.hashes) {
        auto blk = disk.AcquireBlock(0);
        cache.Disk().CacheDiskBlock(blk, CacheKey{.group_id = 0, .content_hash = ContentHash{h}}, {});
    }
    auto snap_no_state = cache.Evictor().GdsRanker()->SyncAndSnapshot();
    REQUIRE(snap_no_state);
    CHECK(snap_no_state->ready_units == 1u);
    CHECK(snap_no_state->disk_recoverable_units == 0u);
    ExpectSnapshotsEquivalent(*snap_no_state, *cache.Evictor().GdsRanker()->SnapshotFullTreeForTest());

    // Now write tip State to Disk and evict from Device -> checkpoint transitions cleanly to disk_only_ok.
    {
        auto blk = disk.AcquireBlock(1);
        cache.Disk().CacheDiskBlock(blk, CacheKey{.group_id = 1, .content_hash = chain.Hash()}, {});
    }
    {
        const auto s_loc = store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = chain.Hash()});
        REQUIRE(s_loc);
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *s_loc));
        for (const auto& h : chain.hashes) {
            const auto kv_loc = store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{h}});
            REQUIRE(kv_loc);
            REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 0, *kv_loc));
        }
    }
    auto snap_disk = cache.Evictor().GdsRanker()->SyncAndSnapshot();
    REQUIRE(snap_disk);
    CHECK(snap_disk->disk_recoverable_units == 1u);
    CHECK(snap_disk->broken_units == 0u);
    CHECK(snap_disk->disk_route_losses == 0u);
    ExpectSnapshotsEquivalent(*snap_disk, *cache.Evictor().GdsRanker()->SnapshotFullTreeForTest());

    // Phase 2: Break two Disk KV pages (pages 5 and 10), sync, then repair both in a single batch.
    REQUIRE(cache.Disk().DropUnreadableEntry(CacheKey{.group_id = 0, .content_hash = ContentHash{chain.hashes[5]}}));
    REQUIRE(cache.Disk().DropUnreadableEntry(CacheKey{.group_id = 0, .content_hash = ContentHash{chain.hashes[10]}}));
    auto snap_broken = cache.Evictor().GdsRanker()->SyncAndSnapshot();
    REQUIRE(snap_broken);
    CHECK(snap_broken->disk_recoverable_units == 0u);
    CHECK(snap_broken->broken_units == 1u);
    CHECK(snap_broken->disk_route_losses == 1u);

    for (int idx : {5, 10}) {
        auto blk = disk.AcquireBlock(0);
        cache.Disk().CacheDiskBlock(blk, CacheKey{.group_id = 0, .content_hash = ContentHash{chain.hashes[idx]}}, {});
    }
    auto snap_repaired = cache.Evictor().GdsRanker()->SyncAndSnapshot();
    REQUIRE(snap_repaired);
    CHECK(snap_repaired->disk_recoverable_units == 1u);
    CHECK(snap_repaired->broken_units == 0u);
    ExpectSnapshotsEquivalent(*snap_repaired, *cache.Evictor().GdsRanker()->SnapshotFullTreeForTest());

    // Phase 3: Mid-batch flush barrier — repair followed by another erase in the same batch.
    REQUIRE(cache.Disk().DropUnreadableEntry(CacheKey{.group_id = 0, .content_hash = ContentHash{chain.hashes[5]}}));
    REQUIRE(cache.Evictor().GdsRanker()->SyncAndSnapshot());
    {
        auto blk = disk.AcquireBlock(0);
        cache.Disk().CacheDiskBlock(blk, CacheKey{.group_id = 0, .content_hash = ContentHash{chain.hashes[5]}}, {});
        REQUIRE(
            cache.Disk().DropUnreadableEntry(CacheKey{.group_id = 0, .content_hash = ContentHash{chain.hashes[12]}}));
    }
    auto snap_rebroken = cache.Evictor().GdsRanker()->SyncAndSnapshot();
    REQUIRE(snap_rebroken);
    CHECK(snap_rebroken->disk_recoverable_units == 0u);
    CHECK(snap_rebroken->broken_units == 1u);
    ExpectSnapshotsEquivalent(*snap_rebroken, *cache.Evictor().GdsRanker()->SnapshotFullTreeForTest());
}

TEST_CASE("GdsAsyncRankerTest.PendingUnitsIncludesPromisePlusDiskRouteAndClearsOnPublish") {
    // Regression: when a checkpoint's only recovery route uses BOTH an in-flight Host Promise
    // and Disk data (no published Dev|Host|Disk route without Promise), ResolveBoundaryRecovery
    // marks both `pending` and `disk_recoverable`; GdsRankWorker must match and clear `pending_units`
    // once the Host block publishes.
    const auto specs = HybridSpecs();
    BlockPool device{32, {1, 1}};
    BlockPool host{32, {1, 1}};
    BlockPool disk{32, {1, 1}};
    auto cache = MakeCoordinator(specs, kPage, device, false, &host, &disk, nullptr, false, true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}, {0.01, 0.01}));
    auto& store = CacheCoordinatorTestAccess::Store(cache);

    const auto chain = TestChain::Make(100, 3);
    PublishChain(cache, chain);
    // Persist ONLY pages 1..2 KV and State to Disk; leave page 0 Device-only.
    for (int p = 1; p < 3; ++p) {
        auto blk = disk.AcquireBlock(0);
        cache.Disk().CacheDiskBlock(blk, CacheKey{.group_id = 0, .content_hash = ContentHash{chain.hashes[p]}}, {});
    }
    {
        auto blk = disk.AcquireBlock(1);
        cache.Disk().CacheDiskBlock(blk, CacheKey{.group_id = 1, .content_hash = chain.Hash()}, {});
    }
    // Evict State and pages 1..2 from Device so page 0 is Device-only.
    {
        const auto st = store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = chain.Hash()});
        REQUIRE(st);
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *st));
        for (int p = 2; p >= 1; --p) {
            const auto kv =
                store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{chain.hashes[p]}});
            REQUIRE(kv);
            REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 0, *kv));
        }
    }
    REQUIRE(cache.Evictor().GdsRanker()->SyncAndSnapshot());

    // Evict page 0 with write-back -> creates a live reserved Host Promise for page 0 while
    // pages 1..2 + State live on Disk only.
    auto dev_pins = DrainEmptyBlocks(device);
    std::pmr::monotonic_buffer_resource arena;
    AdmissionCandidateConstraints constraints{&arena};
    auto demands = EmptyBlockDemands(store);
    demands[0].any_bucket_blocks = 1;
    auto plan = PlanTieredDeviceEviction(store, cache.Evictor().GdsRanker(), constraints, demands, &arena);
    REQUIRE(plan.has_value());
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);

    const auto rec_pending = ResolveBoundaryRecovery(store, chain.Hash());
    CHECK(rec_pending.Available());
    CHECK_FALSE(rec_pending.ready);
    CHECK(rec_pending.pending);
    CHECK(rec_pending.disk_recoverable);

    auto snap_pending = cache.Evictor().GdsRanker()->SyncAndSnapshot();
    REQUIRE(snap_pending);
    CHECK(snap_pending->ready_units == 0u);
    CHECK(snap_pending->pending_units == 1u);
    CHECK(snap_pending->disk_recoverable_units == 1u);
    CHECK(snap_pending->broken_units == 0u);
    ExpectSnapshotsEquivalent(*snap_pending, *cache.Evictor().GdsRanker()->SnapshotFullTreeForTest());

    // Publish page 0 on Host and settle the pending write-back -> route no longer needs Promise.
    {
        auto host_blk = host.AcquireBlock(0);
        cache.Host().CacheHostBlock(host_blk, CacheKey{.group_id = 0, .content_hash = ContentHash{chain.hashes[0]}},
                                    std::nullopt);
        auto evicted = cache.TakeEvictedSegments();
        CHECK_FALSE(evicted.empty());
    }
    const auto rec_pub = ResolveBoundaryRecovery(store, chain.Hash());
    CHECK(rec_pub.Available());
    CHECK_FALSE(rec_pub.ready);
    CHECK_FALSE(rec_pub.pending);
    CHECK(rec_pub.disk_recoverable);

    auto snap_pub = cache.Evictor().GdsRanker()->SyncAndSnapshot();
    REQUIRE(snap_pub);
    CHECK(snap_pub->ready_units == 0u);
    CHECK(snap_pub->pending_units == 0u);
    CHECK(snap_pub->disk_recoverable_units == 1u);
    ExpectSnapshotsEquivalent(*snap_pub, *cache.Evictor().GdsRanker()->SnapshotFullTreeForTest());

    // Part B: SWA + Promise + Disk route on GdsRankWorker (also verifies that a published Disk
    // copy on the same page prevents false `pending_units`).
    GdsRankConfig cfg;
    cfg.prefix_granularity = kPage;
    cfg.num_groups = 3;
    cfg.num_state_groups = 1;
    cfg.group_is_state = {false, false, true};
    cfg.group_is_prefix_closed = {true, false, false};
    cfg.group_is_sliding = {false, true, false};
    cfg.group_is_replayable = {false, false, false};
    cfg.group_sliding_window = {0, 2 * kPage, 0};
    cfg.group_sink_blocks = {0, 0, 0};
    cfg.group_blocks_per_boundary = {1, 1, 1};
    cfg.group_block_granularity = {kPage, kPage, 0};
    cfg.device_group_weights = {1, 1, 1};
    cfg.device_scale = 1;
    cfg.host_group_weights = {1, 1, 1};
    cfg.host_scale = 1;
    cfg.host_group_packing = {1, 1, 1};
    cfg.has_host_tier = true;
    cfg.has_disk_tier = true;
    cfg.write_back_evictions = true;
    cfg.prefill_cost = {1.0, 0.0};

    GdsRankWorker worker(cfg);
    const auto swa_chain = TestChain::Make(300, 2);
    const ContentHash h0{swa_chain.hashes[0]};
    const ContentHash h1{swa_chain.hashes[1]};
    worker.PushEvent(
        PrefixMutationEvent{.kind = PrefixMutationKind::kBoundaryLink, .hash = h0, .tokens = kPage, .tail_tokens = 0});
    worker.PushEvent(PrefixMutationEvent{
        .kind = PrefixMutationKind::kBoundaryLink, .hash = h1, .parent = h0, .tokens = 2 * kPage, .tail_tokens = 0});
    // Page 0: Full KV on Host, SWA KV has Host Promise ONLY. Page 1: Full KV + SWA KV + State on Disk ONLY.
    worker.PushEvent(PrefixMutationEvent{.kind = PrefixMutationKind::kEntryRegister,
                                         .tier = CacheTier::kHost,
                                         .key = CacheKey{.group_id = 0, .content_hash = h0}});
    worker.PushEvent(PrefixMutationEvent{
        .kind = PrefixMutationKind::kHostPromise, .flag = true, .key = CacheKey{.group_id = 1, .content_hash = h0}});
    for (std::uint32_t g : {0u, 1u, 2u}) {
        worker.PushEvent(PrefixMutationEvent{.kind = PrefixMutationKind::kEntryRegister,
                                             .tier = CacheTier::kDisk,
                                             .key = CacheKey{.group_id = g, .content_hash = h1}});
    }
    worker.PushEvent(PrefixMutationEvent{
        .kind = PrefixMutationKind::kCheckpointObserve, .flag = false, .hash = h1, .tokens = 2 * kPage, .sequence = 1});

    auto swa_pending = worker.SyncAndSnapshot();
    REQUIRE(swa_pending);
    CHECK(swa_pending->ready_units == 0u);
    CHECK(swa_pending->pending_units == 1u);
    CHECK(swa_pending->disk_recoverable_units == 1u);
    ExpectSnapshotsEquivalent(*swa_pending, *worker.SnapshotFullTreeForTest());

    // Add Disk copy of page 0 SWA KV while keeping Host Promise -> published Host|Disk route now exists!
    worker.PushEvent(PrefixMutationEvent{.kind = PrefixMutationKind::kEntryRegister,
                                         .tier = CacheTier::kDisk,
                                         .key = CacheKey{.group_id = 1, .content_hash = h0}});
    auto swa_covered = worker.SyncAndSnapshot();
    REQUIRE(swa_covered);
    CHECK(swa_covered->ready_units == 0u);
    CHECK(swa_covered->pending_units == 0u);
    CHECK(swa_covered->disk_recoverable_units == 1u);
    ExpectSnapshotsEquivalent(*swa_covered, *worker.SnapshotFullTreeForTest());
}

// Rebuilds a fresh GdsRankWorker strictly from live CacheStore state (BoundaryTree,
// PrefixCacheIndex across configured tiers, reserved PendingHostKeys, CheckpointTree,
// and watermarks), sharing no MirrorState or mutation history with the live worker.
std::shared_ptr<const GdsRankSnapshot> BuildLiveStateOracleSnapshot(const CacheCoordinator& cache) {
    const CacheStore& store = cache.Store();
    GdsRankWorker oracle(cache.Evictor().GdsRanker()->Config());

    oracle.Emit(PrefixMutationEvent{
        .kind = PrefixMutationKind::kWatermarkUpdate,
        .value1 = store.Checkpoints().Watermark(),
        .value2 = store.Checkpoints().HostWatermark(),
    });

    std::vector<const BoundaryTree::Node*> stack;
    for (const BoundaryTree::Node* root = store.Boundaries().FirstRoot(); root != nullptr; root = root->next_sibling) {
        stack.push_back(root);
    }
    while (!stack.empty()) {
        const BoundaryTree::Node* node = stack.back();
        stack.pop_back();
        oracle.Emit(PrefixMutationEvent{
            .kind = PrefixMutationKind::kBoundaryLink,
            .hash = node->hash,
            .parent = node->parent ? node->parent->hash : ContentHash{},
            .tokens = node->boundary_tokens,
            .tail_tokens = node->tail_tokens,
        });
        for (const BoundaryTree::Node* child = node->first_child; child != nullptr; child = child->next_sibling) {
            stack.push_back(child);
        }
    }

    const std::array<std::pair<CacheTier, const BlockPool*>, kNumCacheTiers> tiers{{
        {CacheTier::kDevice, &store.DevicePool()},
        {CacheTier::kHost, store.HostPool()},
        {CacheTier::kDisk, store.DiskPool()},
    }};
    for (const CacheGroup& group : store.Groups()) {
        for (const auto& [tier, pool] : tiers) {
            if (pool == nullptr) continue;
            group.Index().ForEachEntry(
                *pool, [&](const CacheKey& key, const PrefixCacheIndex::CachedBlockSnapshot& snap) {
                    const bool demoted =
                        tier != CacheTier::kDisk &&
                        (snap.metadata.demoted || (snap.metadata.session && snap.metadata.session->demoted));
                    oracle.Emit(PrefixMutationEvent{
                        .kind = PrefixMutationKind::kEntryRegister,
                        .tier = tier,
                        .flag = demoted,
                        .key = key,
                    });
                });
        }
    }

    for (const CacheKey& key : store.PendingHostKeys()) {
        if (store.HasReservedHostKey(key)) {
            oracle.Emit(PrefixMutationEvent{
                .kind = PrefixMutationKind::kHostPromise,
                .flag = true,
                .key = key,
            });
        }
    }

    // Observe shorter ancestors first so parent links resolve regardless of publication order.
    auto points = store.Checkpoints().RecoveryPoints();
    std::ranges::sort(points, [](const CheckpointTree::RecoveryPoint& a, const CheckpointTree::RecoveryPoint& b) {
        if (a.tokens != b.tokens) return a.tokens < b.tokens;
        return a.sequence < b.sequence;
    });
    for (const auto& pt : points) {
        oracle.Emit(PrefixMutationEvent{
            .kind = PrefixMutationKind::kCheckpointObserve,
            .flag = pt.fresh,
            .hash = pt.hash,
            .parent = pt.parent ? *pt.parent : ContentHash{},
            .tokens = pt.tokens,
            .sequence = pt.sequence,
            .value1 = pt.stamp,
            .value2 = pt.host_stamp,
        });
    }

    return oracle.SyncAndSnapshot();
}

void ExpectMatchesOracle(const GdsRankSnapshot& prod_snap, const GdsRankSnapshot& oracle_snap, const char* stage) {
    const auto diffs = SnapshotMismatches(prod_snap, oracle_snap, CkptMetaCompare::kExact);
    if (!diffs.empty()) {
        std::string msg = std::string(stage) + " diverged from live-state oracle:";
        for (const auto& d : diffs) msg += "\n  - " + d;
        FAIL_CHECK(msg);
    }
}

class DroppingPrefixMutationSink final : public PrefixMutationSink {
public:
    DroppingPrefixMutationSink(PrefixMutationSink* downstream, PrefixMutationKind dropped_kind) noexcept
        : downstream_{downstream}, dropped_kind_{dropped_kind} {}

    void Emit(PrefixMutationEvent event) noexcept override {
        if (event.kind == dropped_kind_) {
            ++dropped_count_;
            return;
        }
        if (downstream_) downstream_->Emit(std::move(event));
    }

    std::size_t DroppedCount() const noexcept { return dropped_count_; }

private:
    PrefixMutationSink* downstream_{nullptr};
    PrefixMutationKind dropped_kind_;
    std::size_t dropped_count_{0};
};

class ScopedPrefixMutationSink {
public:
    ScopedPrefixMutationSink(CheckpointTree& checkpoints, PrefixMutationSink* replacement) noexcept
        : checkpoints_{checkpoints}, previous_{checkpoints.PrefixMutations()} {
        checkpoints_.SetPrefixMutationSink(replacement);
    }
    ScopedPrefixMutationSink(const ScopedPrefixMutationSink&) = delete;
    ScopedPrefixMutationSink& operator=(const ScopedPrefixMutationSink&) = delete;
    ~ScopedPrefixMutationSink() { checkpoints_.SetPrefixMutationSink(previous_); }

private:
    CheckpointTree& checkpoints_;
    PrefixMutationSink* previous_{nullptr};
};

TEST_CASE("GdsAsyncRankerTest.LiveStateOracleMatchesIncrementalMirrorAcrossLifecycle") {
    const auto specs = HybridSpecs();
    BlockPool device{64, {1, 1}};
    BlockPool host{64, {1, 1}};
    BlockPool disk{64, {1, 1}};
    auto cache =
        MakeCoordinator(specs, kPage, device, false, &host, &disk, nullptr, false, /*write_back_evictions=*/true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}, {0.01, 0.01}));
    auto& store = CacheCoordinatorTestAccess::Store(cache);

    // 1. Child inserted before parent, then middle checkpoint inserted between them.
    const auto full = TestChain::Make(100, 6);
    const auto parent = full.Prefix(2);
    const auto mid = full.Prefix(4);
    PublishChain(cache, full);
    PublishChain(cache, parent);
    PublishChain(cache, mid);
    REQUIRE(store.Checkpoints().FindRecoveryPoint(full.Hash())->parent == mid.Hash());
    REQUIRE(store.Checkpoints().FindRecoveryPoint(mid.Hash())->parent == parent.Hash());
    {
        auto prod = cache.Evictor().GdsRanker()->SyncAndSnapshot();
        auto oracle = BuildLiveStateOracleSnapshot(cache);
        REQUIRE((prod && oracle));
        ExpectMatchesOracle(*prod, *oracle, "child-before-parent");
    }

    // 2. Middle checkpoint removal reparents child directly under parent.
    {
        const auto mid_state = store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = mid.Hash()});
        REQUIRE(mid_state.has_value());
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *mid_state));
        REQUIRE_FALSE(store.Checkpoints().Contains(mid.Hash()));
        REQUIRE(store.Checkpoints().FindRecoveryPoint(full.Hash())->parent == parent.Hash());
        auto prod = cache.Evictor().GdsRanker()->SyncAndSnapshot();
        auto oracle = BuildLiveStateOracleSnapshot(cache);
        REQUIRE((prod && oracle));
        ExpectMatchesOracle(*prod, *oracle, "middle-remove-reparent");
    }

    // 3. Producer last release updates stamps while preserving fresh=true; acquire clears fresh.
    {
        const auto fresh_chain = TestChain::Make(500, 2);
        std::vector<BlockTable> tables(cache.NumGroups());
        auto admitted = AdmitForTest(cache, tables, static_cast<std::int32_t>(fresh_chain.tokens.size()));
        REQUIRE(admitted);
        cache.CacheCompletedBlocks(
            tables,
            RequestProgress{.completed_pages = CompletedPages{.tokens = fresh_chain.tokens,
                                                              .prefix_hashes = fresh_chain.hashes,
                                                              .publish_state = true,
                                                              .boundary_kind = CacheBoundaryKind::kEndpoint},
                            .num_computed_tokens = static_cast<std::int32_t>(fresh_chain.tokens.size())},
            admitted->access_epoch);
        store.Checkpoints().CommitWatermark(4.25);
        store.Checkpoints().CommitHostWatermark(1.75);
        cache.Free(tables);

        const auto rp_after_release = store.Checkpoints().FindRecoveryPoint(fresh_chain.Hash());
        REQUIRE(rp_after_release.has_value());
        CHECK(rp_after_release->fresh);
        CHECK_THAT(rp_after_release->stamp, Catch::Matchers::WithinULP(static_cast<double>(4.25), 4));
        CHECK_THAT(rp_after_release->host_stamp, Catch::Matchers::WithinULP(static_cast<double>(1.75), 4));
        {
            auto prod = cache.Evictor().GdsRanker()->SyncAndSnapshot();
            auto oracle = BuildLiveStateOracleSnapshot(cache);
            REQUIRE((prod && oracle));
            ExpectMatchesOracle(*prod, *oracle, "last-release-fresh");
        }

        const auto acquired = CacheCoordinatorTestAccess::MatchPromptPrefix(
            cache, PromptPrefix{.prefix_hashes = fresh_chain.hashes,
                                .tokens = fresh_chain.tokens,
                                .max_tokens = static_cast<std::int32_t>(fresh_chain.tokens.size())});
        CHECK(acquired.device.num_common_tokens == static_cast<std::int32_t>(fresh_chain.tokens.size()));
        const auto rp_after_acquire = store.Checkpoints().FindRecoveryPoint(fresh_chain.Hash());
        REQUIRE(rp_after_acquire.has_value());
        CHECK_FALSE(rp_after_acquire->fresh);
        {
            auto prod = cache.Evictor().GdsRanker()->SyncAndSnapshot();
            auto oracle = BuildLiveStateOracleSnapshot(cache);
            REQUIRE((prod && oracle));
            ExpectMatchesOracle(*prod, *oracle, "after-acquire-not-fresh");
        }
    }

    // 4. Overlapping reserved PendingHostStore transitions (0 -> 1 -> 2 -> 1 -> 0).
    {
        const auto prom_chain = TestChain::Make(700, 2);
        PublishChain(cache, prom_chain);
        for (const auto& h : prom_chain.hashes) {
            auto blk = host.AcquireBlock(0);
            cache.Host().CacheHostBlock(blk, CacheKey{.group_id = 0, .content_hash = ContentHash{h}}, std::nullopt);
        }
        auto* state_node = store.Boundaries().Find(prom_chain.Hash());
        REQUIRE(state_node != nullptr);
        const CacheKey state_key{.group_id = 1, .content_hash = prom_chain.Hash()};

        CacheEvictor::PendingHostStore p1(cache.Evictor(), *state_node, state_key, /*checkpoint=*/true,
                                          /*reserved=*/true);
        const auto dev_state = store.LocationOf(device, 1, state_key);
        REQUIRE(dev_state.has_value());
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *dev_state));
        REQUIRE(store.HasReservedHostKey(state_key));
        {
            auto prod = cache.Evictor().GdsRanker()->SyncAndSnapshot();
            auto oracle = BuildLiveStateOracleSnapshot(cache);
            REQUIRE((prod && oracle));
            CHECK(prod->pending_units == 1u);
            ExpectMatchesOracle(*prod, *oracle, "host-promise-0-to-1");
        }

        CacheEvictor::PendingHostStore p2(cache.Evictor(), *state_node, state_key, /*checkpoint=*/true,
                                          /*reserved=*/true);
        REQUIRE(store.HasReservedHostKey(state_key));
        {
            auto prod = cache.Evictor().GdsRanker()->SyncAndSnapshot();
            auto oracle = BuildLiveStateOracleSnapshot(cache);
            REQUIRE((prod && oracle));
            CHECK(prod->pending_units == 1u);
            ExpectMatchesOracle(*prod, *oracle, "host-promise-1-to-2");
        }

        p1.reset();
        REQUIRE(store.HasReservedHostKey(state_key));
        REQUIRE(store.Checkpoints().Contains(prom_chain.Hash()));
        {
            auto prod = cache.Evictor().GdsRanker()->SyncAndSnapshot();
            auto oracle = BuildLiveStateOracleSnapshot(cache);
            REQUIRE((prod && oracle));
            CHECK(prod->pending_units == 1u);
            ExpectMatchesOracle(*prod, *oracle, "host-promise-2-to-1");
        }

        p2.reset();
        REQUIRE_FALSE(store.HasReservedHostKey(state_key));
        REQUIRE_FALSE(store.Checkpoints().Contains(prom_chain.Hash()));
        {
            auto prod = cache.Evictor().GdsRanker()->SyncAndSnapshot();
            auto oracle = BuildLiveStateOracleSnapshot(cache);
            REQUIRE((prod && oracle));
            CHECK(prod->pending_units == 0u);
            ExpectMatchesOracle(*prod, *oracle, "host-promise-1-to-0");
        }
    }

    // 5. ClearCache clears MirrorState without stopping the worker, and re-publish matches oracle.
    REQUIRE(cache.ClearCache());
    {
        auto prod = cache.Evictor().GdsRanker()->SyncAndSnapshot();
        auto oracle = BuildLiveStateOracleSnapshot(cache);
        REQUIRE((prod && oracle));
        CHECK(prod->total_checkpoints == 0u);
        CHECK(prod->total_boundary_nodes == 0u);
        ExpectMatchesOracle(*prod, *oracle, "after-clear-cache");
    }
    {
        const auto repub_child = TestChain::Make(900, 4);
        const auto repub_parent = repub_child.Prefix(2);
        PublishChain(cache, repub_child);
        PublishChain(cache, repub_parent);
        CopyChainToHost(cache, host, repub_parent);
        CopyChainToDisk(cache, disk, repub_child);
        store.Checkpoints().CommitWatermark(2.5);
        store.Checkpoints().CommitHostWatermark(1.25);
        auto prod = cache.Evictor().GdsRanker()->SyncAndSnapshot();
        auto oracle = BuildLiveStateOracleSnapshot(cache);
        REQUIRE((prod && oracle));
        CHECK(prod->total_checkpoints == 2u);
        ExpectMatchesOracle(*prod, *oracle, "after-republish");
    }

    // 6. Multi-epoch exact snapshots match live-state oracles captured at each submitted epoch.
    {
        const auto ep_a = TestChain::Make(1100, 3);
        PublishChain(cache, ep_a);
        const std::uint64_t e1 = cache.Evictor().GdsRanker()->FlushAsync();
        const auto oracle_e1 = BuildLiveStateOracleSnapshot(cache);

        const auto ep_b = TestChain::Make(1200, 2);
        PublishChain(cache, ep_b);
        CopyChainToHost(cache, host, ep_a);
        store.Checkpoints().CommitWatermark(5.5);
        const std::uint64_t e2 = cache.Evictor().GdsRanker()->FlushAsync();
        const auto oracle_e2 = BuildLiveStateOracleSnapshot(cache);

        const auto ep_b_state = store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = ep_b.Hash()});
        REQUIRE(ep_b_state.has_value());
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *ep_b_state));
        const auto ep_c = TestChain::Make(1300, 5);
        PublishChain(cache, ep_c);
        const std::uint64_t e3 = cache.Evictor().GdsRanker()->FlushAsync();
        const auto oracle_e3 = BuildLiveStateOracleSnapshot(cache);

        REQUIRE(e1 < e2);
        REQUIRE(e2 < e3);
        REQUIRE_FALSE(SnapshotMismatches(*oracle_e1, *oracle_e2, CkptMetaCompare::kExact).empty());
        REQUIRE_FALSE(SnapshotMismatches(*oracle_e2, *oracle_e3, CkptMetaCompare::kExact).empty());

        const auto snap_e3 = cache.Evictor().GdsRanker()->SnapshotAt(e3);
        const auto snap_e1 = cache.Evictor().GdsRanker()->SnapshotAt(e1);
        const auto snap_e2 = cache.Evictor().GdsRanker()->SnapshotAt(e2);
        REQUIRE((snap_e1 && snap_e2 && snap_e3));
        CHECK(snap_e1->epoch == e1);
        CHECK(snap_e2->epoch == e2);
        CHECK(snap_e3->epoch == e3);
        ExpectMatchesOracle(*snap_e1, *oracle_e1, "multi-epoch-e1");
        ExpectMatchesOracle(*snap_e2, *oracle_e2, "multi-epoch-e2");
        ExpectMatchesOracle(*snap_e3, *oracle_e3, "multi-epoch-e3");
    }
}

TEST_CASE("GdsAsyncRankerTest.LiveStateOracleDetectsDroppedMutations") {
    const auto specs = HybridSpecs();

    // Case A: Dropping kCheckpointReparent causes parent/fallback/benefit divergence.
    {
        BlockPool device{64, {1, 1}};
        auto cache = MakeCoordinator(specs, kPage, device, false, nullptr, nullptr, nullptr, false, false, 0);
        cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}));
        auto& store = CacheCoordinatorTestAccess::Store(cache);

        DroppingPrefixMutationSink dropping_sink(cache.Evictor().GdsRanker(), PrefixMutationKind::kCheckpointReparent);
        ScopedPrefixMutationSink guard(store.Checkpoints(), &dropping_sink);

        const auto child = TestChain::Make(2000, 4);
        const auto parent = child.Prefix(2);
        PublishChain(cache, child);
        PublishChain(cache, parent);

        CHECK(dropping_sink.DroppedCount() >= 1u);
        auto prod = cache.Evictor().GdsRanker()->SyncAndSnapshot();
        auto oracle = BuildLiveStateOracleSnapshot(cache);
        REQUIRE((prod && oracle));
        REQUIRE(oracle->ckpt_meta.contains(child.Hash()));
        CHECK(oracle->ckpt_meta.at(child.Hash()).parent_hash == parent.Hash());
        CHECK_FALSE(SnapshotMismatches(*prod, *oracle, CkptMetaCompare::kExact).empty());
    }

    // Case B: Dropping kHostPromise causes pending/broken divergence via CacheEvictor::PendingHostStore.
    {
        BlockPool device{64, {1, 1}};
        BlockPool host{64, {1, 1}};
        auto cache = MakeCoordinator(specs, kPage, device, false, &host, nullptr, nullptr, false,
                                     /*write_back_evictions=*/true, 0);
        cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}));
        auto& store = CacheCoordinatorTestAccess::Store(cache);

        DroppingPrefixMutationSink dropping_sink(cache.Evictor().GdsRanker(), PrefixMutationKind::kHostPromise);
        ScopedPrefixMutationSink guard(store.Checkpoints(), &dropping_sink);

        const auto chain = TestChain::Make(2100, 2);
        PublishChain(cache, chain);
        for (const auto& h : chain.hashes) {
            auto blk = host.AcquireBlock(0);
            cache.Host().CacheHostBlock(blk, CacheKey{.group_id = 0, .content_hash = ContentHash{h}}, std::nullopt);
        }
        auto* state_node = store.Boundaries().Find(chain.Hash());
        REQUIRE(state_node != nullptr);
        const CacheKey state_key{.group_id = 1, .content_hash = chain.Hash()};

        CacheEvictor::PendingHostStore pending(cache.Evictor(), *state_node, state_key, /*checkpoint=*/true,
                                               /*reserved=*/true);
        const auto dev_state = store.LocationOf(device, 1, state_key);
        REQUIRE(dev_state.has_value());
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *dev_state));

        CHECK(dropping_sink.DroppedCount() == 1u);
        auto prod = cache.Evictor().GdsRanker()->SyncAndSnapshot();
        auto oracle = BuildLiveStateOracleSnapshot(cache);
        REQUIRE((prod && oracle));
        CHECK(oracle->pending_units == 1u);
        CHECK(oracle->broken_units == 0u);
        CHECK_FALSE(SnapshotMismatches(*prod, *oracle, CkptMetaCompare::kExact).empty());
    }
}

TEST_CASE("GdsAsyncRankerTest.MultiCycleConfigureEvictionLruGdsRoundTrip") {
    const auto specs = HybridSpecs();
    BlockPool device{64, {1, 1}};
    BlockPool host{64, {1, 1}};
    BlockPool disk{64, {1, 1}};
    auto cache = MakeCoordinator(specs, kPage, device, false, &host, &disk, nullptr, false,
                                 /*write_back_evictions=*/true, 0);
    auto& store = CacheCoordinatorTestAccess::Store(cache);

    // Initial LRU: no rank worker, no mutation sink, no Disk GDS observer.
    CHECK(cache.Evictor().GdsRanker() == nullptr);
    CHECK(store.Checkpoints().PrefixMutations() == nullptr);
    CHECK(cache.Disk().GdsTrackedLeaves() == 0u);
    const auto lru_chain_1 = TestChain::Make(3000, 2);
    PublishChain(cache, lru_chain_1);
    CopyChainToHost(cache, host, lru_chain_1);
    CopyChainToDisk(cache, disk, lru_chain_1);
    CHECK(cache.Disk().GdsTrackedLeaves() == 0u);
    CHECK(cache.Disk().GdsHeapSize() == 0u);
    REQUIRE(cache.ClearCache());

    const auto gds_cfg = PrefixCacheEvictionConfig::Gds({1.0, 0.0}, {0.01, 0.01});
    for (int cycle = 0; cycle < 2; ++cycle) {
        // LRU -> GDS.
        cache.ConfigureEviction(gds_cfg);
        REQUIRE(cache.Evictor().GdsRanker() != nullptr);
        CHECK(store.Checkpoints().PrefixMutations() == cache.Evictor().GdsRanker());

        const auto gds_chain = TestChain::Make(3100 + cycle * 100, 3);
        PublishChain(cache, gds_chain);
        CopyChainToHost(cache, host, gds_chain);
        CopyChainToDisk(cache, disk, gds_chain);
        CHECK(cache.Disk().GdsTrackedLeaves() == 1u);
        auto prod = cache.Evictor().GdsRanker()->SyncAndSnapshot();
        auto oracle = BuildLiveStateOracleSnapshot(cache);
        REQUIRE((prod && oracle));
        CHECK(prod->total_checkpoints == 1u);
        CHECK(SnapshotMismatches(*prod, *oracle, CkptMetaCompare::kExact).empty());
        REQUIRE(cache.ClearCache());

        // GDS -> LRU.
        cache.ConfigureEviction(PrefixCacheEvictionConfig::Lru());
        CHECK(cache.Evictor().GdsRanker() == nullptr);
        CHECK(store.Checkpoints().PrefixMutations() == nullptr);
        CHECK(cache.Disk().GdsTrackedLeaves() == 0u);
        CHECK(cache.Disk().GdsHeapSize() == 0u);

        const auto lru_chain = TestChain::Make(3500 + cycle * 100, 2);
        PublishChain(cache, lru_chain);
        CopyChainToHost(cache, host, lru_chain);
        CopyChainToDisk(cache, disk, lru_chain);
        CHECK(cache.Disk().GdsTrackedLeaves() == 0u);
        CHECK(cache.Disk().GdsHeapSize() == 0u);
        REQUIRE(cache.ClearCache());
    }
}

TEST_CASE("GdsAsyncRankerTest.ClearCacheAndRetainingStorageKeepWorkerAlive") {
    const auto specs = HybridSpecs();
    BlockPool device{64, {1, 1}};
    BlockPool host{64, {1, 1}};
    BlockPool disk{64, {1, 1}};
    auto cache = MakeCoordinator(specs, kPage, device, false, &host, &disk, nullptr, false,
                                 /*write_back_evictions=*/true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}, {0.01, 0.01}));
    auto& store = CacheCoordinatorTestAccess::Store(cache);
    GdsRankWorker* const worker = cache.Evictor().GdsRanker();
    REQUIRE(worker != nullptr);

    const auto chain_a = TestChain::Make(4000, 2);
    PublishChain(cache, chain_a);
    CopyChainToHost(cache, host, chain_a);
    CopyChainToDisk(cache, disk, chain_a);
    REQUIRE(worker->SyncAndSnapshot()->total_checkpoints == 1u);
    CHECK(cache.GdsStats().dependency_points == 1u);

    REQUIRE(cache.ClearCache());
    CHECK(cache.Evictor().GdsRanker() == worker);
    CHECK(store.Checkpoints().PrefixMutations() == worker);
    CHECK(worker->SyncAndSnapshot()->total_checkpoints == 0u);
    CHECK(cache.GdsStats().dependency_points == 0u);

    const auto chain_b = TestChain::Make(4100, 3);
    PublishChain(cache, chain_b);
    CopyChainToHost(cache, host, chain_b);
    CopyChainToDisk(cache, disk, chain_b);
    {
        auto prod = worker->SyncAndSnapshot();
        auto oracle = BuildLiveStateOracleSnapshot(cache);
        REQUIRE((prod && oracle));
        CHECK(prod->total_checkpoints == 1u);
        CHECK(SnapshotMismatches(*prod, *oracle, CkptMetaCompare::kExact).empty());
    }

    REQUIRE(cache.CacheIsClearableRetainingStorage({}));
    cache.ClearCacheRetainingStorage();
    CHECK(cache.Evictor().GdsRanker() == worker);
    CHECK(store.Checkpoints().PrefixMutations() == worker);
    CHECK(worker->SyncAndSnapshot()->total_checkpoints == 0u);
    CHECK(cache.Disk().GdsTrackedLeaves() == 0u);

    const auto chain_c = TestChain::Make(4200, 2);
    PublishChain(cache, chain_c);
    CopyChainToHost(cache, host, chain_c);
    CopyChainToDisk(cache, disk, chain_c);
    {
        auto prod = worker->SyncAndSnapshot();
        auto oracle = BuildLiveStateOracleSnapshot(cache);
        REQUIRE((prod && oracle));
        CHECK(prod->total_checkpoints == 1u);
        CHECK(cache.Disk().GdsTrackedLeaves() == 1u);
        CHECK(SnapshotMismatches(*prod, *oracle, CkptMetaCompare::kExact).empty());
    }
}

TEST_CASE("GdsAsyncRankerTest.TeardownWithUndrainedSegmentsAndQueuedEventsIsSafe") {
    const auto specs = HybridSpecs();
    for (int iter = 0; iter < 8; ++iter) {
        std::size_t mutations_during_teardown = 0;
        bool in_teardown = false;
        {
            BlockPool device{64, {1, 1}};
            BlockPool host{64, {1, 1}};
            BlockPool disk{64, {1, 1}};
            auto cache = MakeCoordinator(specs, kPage, device, false, &host, &disk, nullptr, false,
                                         /*write_back_evictions=*/true, 0);
            cache.SetCacheMutationSink([&](const CacheKey&, CacheMutation) {
                if (in_teardown) ++mutations_during_teardown;
            });
            cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}, {0.01, 0.01}));
            auto& store = CacheCoordinatorTestAccess::Store(cache);

            const auto chain_a = TestChain::Make(5000 + iter * 100, 3);
            const auto chain_b = TestChain::Make(5500 + iter * 100, 2);
            PublishChain(cache, chain_a);
            CopyChainToHost(cache, host, chain_a);
            CopyChainToDisk(cache, disk, chain_a);
            PublishChain(cache, chain_b);

            // Trigger a GDS eviction that records a reserved write-back segment
            // and leave it undrained while queuing extra async batches.
            auto pins = DrainEmptyBlocks(device);
            std::pmr::monotonic_buffer_resource arena;
            AdmissionCandidateConstraints constraints{&arena};
            auto demands = EmptyBlockDemands(store);
            demands[0].any_bucket_blocks = 2;
            auto plan = PlanTieredDeviceEviction(store, cache.Evictor().GdsRanker(), constraints, demands, &arena);
            REQUIRE(plan);
            CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
            pins.clear();

            for (int k = 0; k < 64; ++k) {
                cache.Evictor().GdsRanker()->PushEvent(PrefixMutationEvent{
                    .kind = PrefixMutationKind::kWatermarkUpdate,
                    .value1 = static_cast<double>(k) * 1e-3,
                    .value2 = static_cast<double>(k) * 1e-3,
                });
                cache.Evictor().GdsRanker()->FlushAsync();
            }
            in_teardown = true;
        }
        CHECK(mutations_during_teardown == 0u);
    }
}

TEST_CASE("GdsAsyncRankerTest.PlanningRoundFlushOnEndAndLatestStatsSemantics") {
    const auto specs = HybridSpecs();
    BlockPool device{64, {1, 1}};
    BlockPool host{64, {1, 1}};
    auto cache = MakeCoordinator(specs, kPage, device, false, &host, nullptr, nullptr, false,
                                 /*write_back_evictions=*/true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}));
    GdsRankWorker* const worker = cache.Evictor().GdsRanker();
    REQUIRE(worker != nullptr);

    // PreparePrefetch path (flush_on_end=false) must not flush pending events.
    const auto chain_a = TestChain::Make(6000, 2);
    {
        const auto guard = cache.BeginPlanningRound(/*flush_on_end=*/false);
        PublishChain(cache, chain_a);
    }
    CHECK(worker->HasPendingEvents());
    // LatestGdsStats is non-blocking and must not flush pending events.
    const auto latest_before = cache.LatestGdsStats();
    CHECK(latest_before.dependency_points == 0u);
    CHECK(worker->HasPendingEvents());

    // NextExecutionPlan path (flush_on_end=true) flushes pending events on exit.
    {
        const auto guard = cache.BeginPlanningRound(/*flush_on_end=*/true);
        const auto chain_b = TestChain::Make(6100, 2);
        PublishChain(cache, chain_b);
    }
    CHECK_FALSE(worker->HasPendingEvents());
    CHECK(cache.GdsStats().dependency_points == 2u);
}

TEST_CASE("GdsAsyncRankerTest.GdsPlannersFailExplicitlyOnNullRanker") {
    const auto specs = HybridSpecs();
    BlockPool device{8, {1, 1}};
    BlockPool host{8, {1, 1}};
    BlockPool disk{8, {1, 1}};
    auto cache = MakeCoordinator(specs, kPage, device, false, &host, &disk, nullptr, false,
                                 /*write_back_evictions=*/true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}, {0.01, 0.01}));
    const CacheStore& store = cache.Store();

    std::pmr::monotonic_buffer_resource arena;
    AdmissionCandidateConstraints constraints{&arena};
    auto demands = EmptyBlockDemands(store);
    demands[0].any_bucket_blocks = 1;
    CHECK_THROWS_AS((void)PlanTieredDeviceEviction(store, nullptr, constraints, demands, &arena), std::runtime_error);
    CacheEvictionPlan capacity{device, store.Groups()};
    CHECK_THROWS_AS((void)PlanGdsEviction(store, nullptr, constraints, demands, capacity, &arena), std::runtime_error);

    auto host_pins = DrainEmptyBlocks(host);
    const std::array<std::uint32_t, 1> host_groups{0};
    const std::array<std::int32_t, 1> host_buckets{0};
    const std::array<std::size_t, 1> segment_ends{1};
    CHECK_THROWS_AS((void)PlanTieredHostAllocation(store, nullptr, host_groups, host_buckets, segment_ends,
                                                   /*allow_logical_loss=*/true, /*prefix=*/true),
                    std::runtime_error);
    host_pins.clear();

    CHECK_THROWS_AS(VisitGdsHostCleaningCandidates(store, nullptr, [](const HostCleaningCandidate&) { return true; }),
                    std::runtime_error);
}

TEST_CASE("GdsAsyncRankerTest.BranchingTreePartialClearPreservesSharedDeviceAncestorUntilAllBranchesClear") {
    const auto specs = HybridSpecs();
    BlockPool device{32, {1, 1}};
    BlockPool host{32, {1, 1}};
    auto cache = MakeCoordinator(specs, kPage, device, false, &host, nullptr, nullptr, false,
                                 /*write_back_evictions=*/true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}));
    auto& store = CacheCoordinatorTestAccess::Store(cache);

    // Build shared prefix p0 -> p1 with checkpoint at p0, branching into:
    //   Branch A: p0 -> p1 -> a0 -> a1 (checkpoint at a1, older)
    //   Branch B: p0 -> p1 -> b0 -> b1 (checkpoint at b1, newer)
    // All pages mirrored to Host so backed Device eviction walks bottom-up through live children.
    const auto branch_a = TestChain::Make(5000, 4);
    TestChain branch_b = branch_a.Prefix(2);
    for (int i = 0; i < 2 * kPage; ++i) branch_b.tokens.push_back(9000 + i);
    ContentHash prior{branch_b.hashes.back()};
    for (int p = 2; p < 4; ++p) {
        prior = HashPrefixPage(std::span{branch_b.tokens}.subspan(static_cast<std::size_t>(p) * kPage, kPage), prior);
        branch_b.hashes.push_back(prior.ToString());
    }
    const auto root_ckpt = branch_a.Prefix(1);

    PublishChain(cache, root_ckpt);
    PublishChain(cache, branch_a);
    PublishChain(cache, branch_b);
    CopyChainToHost(cache, host, root_ckpt);
    CopyChainToHost(cache, host, branch_a);
    CopyChainToHost(cache, host, branch_b);
    const auto pins = DrainEmptyBlocks(device);

    // Keep root_ckpt hottest and branch_b hotter than branch_a so eviction order is
    // strictly branch_a -> branch_b -> shared fork p1 -> root_ckpt.
    store.Checkpoints().CommitWatermark(10.0);
    store.Checkpoints().RecordUse(branch_b.Hash());
    store.Checkpoints().CommitWatermark(20.0);
    store.Checkpoints().RecordUse(root_ckpt.Hash());
    REQUIRE(cache.Evictor().GdsRanker()->SyncAndSnapshot());

    const auto* p0 = store.Boundaries().Find(ContentHash{branch_a.hashes[0]});
    const auto* p1 = store.Boundaries().Find(ContentHash{branch_a.hashes[1]});
    REQUIRE(p0 != nullptr);
    REQUIRE(p1 != nullptr);
    CHECK(p1->ChildrenWithDevCkpt() == 2);
    CHECK(CacheCoordinatorTestAccess::BoundaryTreeMismatches(cache).empty());

    // Case 1: Pin a0 so branch_a is only partially clearable. Evicting enough blocks to clear
    // branch_b must still STOP below shared fork p1 because a0 keeps p1's other child live.
    {
        const CacheKey a0_key{.group_id = 0, .content_hash = ContentHash{branch_a.hashes[2]}};
        const CacheBlockRef pin_a0 = store.Groups()[0].Index().Find(device, a0_key);
        REQUIRE(pin_a0);

        std::pmr::monotonic_buffer_resource arena;
        AdmissionCandidateConstraints constraints{&arena};
        auto demands = EmptyBlockDemands(store);
        // Demand 5 blocks: a1(State+KV)=2 + b1(State+KV)+b0(KV)=3 = 5 blocks, without touching p1.
        demands[0].any_bucket_blocks = 5;
        auto plan = PlanTieredDeviceEviction(store, cache.Evictor().GdsRanker(), constraints, demands, &arena);
        REQUIRE(plan.has_value());
        REQUIRE((plan->gds && plan->gds->tiered));
        const auto p1_loc = store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = p1->hash});
        REQUIRE(p1_loc.has_value());
        for (const auto& m : plan->gds->tiered->device_removals) {
            {
                INFO("shared fork p1 must not be evicted while branch A has pinned a0");
                CHECK(m.location != *p1_loc);
            }
        }
    }

    // Case 2: Unpinned — demand 7 blocks forces clearing branch_a (3 blocks), branch_b (3 blocks),
    // AND climbing into shared fork p1 (1 block) once both child branches are cleared in the same plan!
    {
        std::pmr::monotonic_buffer_resource arena;
        AdmissionCandidateConstraints constraints{&arena};
        auto demands = EmptyBlockDemands(store);
        demands[0].any_bucket_blocks = 7;
        auto plan = PlanTieredDeviceEviction(store, cache.Evictor().GdsRanker(), constraints, demands, &arena);
        REQUIRE(plan.has_value());
        REQUIRE((plan->gds && plan->gds->tiered));
        const auto p1_loc = store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = p1->hash});
        REQUIRE(p1_loc.has_value());
        const bool evicted_p1 = std::ranges::any_of(plan->gds->tiered->device_removals,
                                                    [&](const auto& m) { return m.location == *p1_loc; });
        {
            INFO("shared fork p1 must be evicted once both child branches clear");
            CHECK(evicted_p1);
        }
    }
}

TEST_CASE("GdsAsyncRankerTest.BranchingTreeOffDeviceGapAndPartialClearRespectOrReachability") {
    const auto specs = HybridSpecs();
    BlockPool device{32, {1, 1}};
    BlockPool host{32, {1, 1}};
    auto cache = MakeCoordinator(specs, kPage, device, false, &host, nullptr, nullptr, false,
                                 /*write_back_evictions=*/true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}));
    auto& store = CacheCoordinatorTestAccess::Store(cache);

    // Shared prefix p0 -> p1 (checkpoint at p0), branching into:
    //   Branch A: p0 -> p1 -> a0 -> a1 (checkpoint at a1, older)
    //   Branch B: p0 -> p1 -> b0 -> b1 (checkpoint at b1, newer)
    const auto branch_a = TestChain::Make(5000, 4);
    TestChain branch_b = branch_a.Prefix(2);
    for (int i = 0; i < 2 * kPage; ++i) branch_b.tokens.push_back(9000 + i);
    ContentHash prior{branch_b.hashes.back()};
    for (int p = 2; p < 4; ++p) {
        prior = HashPrefixPage(std::span{branch_b.tokens}.subspan(static_cast<std::size_t>(p) * kPage, kPage), prior);
        branch_b.hashes.push_back(prior.ToString());
    }
    const auto root_ckpt = branch_a.Prefix(1);

    PublishChain(cache, root_ckpt);
    PublishChain(cache, branch_a);
    PublishChain(cache, branch_b);
    CopyChainToHost(cache, host, root_ckpt);
    CopyChainToHost(cache, host, branch_a);
    CopyChainToHost(cache, host, branch_b);

    // Evict shared fork p1 from Device to create an off-Device gap between p0 (on Device)
    // and both Device-bearing branches A and B.
    const auto p1_loc =
        store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{branch_a.hashes[1]}});
    REQUIRE(p1_loc.has_value());
    REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 0, *p1_loc));

    const auto pins = DrainEmptyBlocks(device);

    store.Checkpoints().CommitWatermark(10.0);
    store.Checkpoints().RecordUse(branch_b.Hash());
    store.Checkpoints().CommitWatermark(20.0);
    store.Checkpoints().RecordUse(root_ckpt.Hash());
    REQUIRE(cache.Evictor().GdsRanker()->SyncAndSnapshot());

    const auto* p0 = store.Boundaries().Find(ContentHash{branch_a.hashes[0]});
    const auto* p1 = store.Boundaries().Find(ContentHash{branch_a.hashes[1]});
    REQUIRE(p0 != nullptr);
    REQUIRE(p1 != nullptr);
    CHECK_FALSE(p1->OnDevice());
    CHECK(p1->ChildrenWithDevCkpt() == 2);
    CHECK(p1->HasDevCkptInSubtree());
    CHECK(p0->ChildrenWithDevCkpt() == 1);
    CHECK(CacheCoordinatorTestAccess::BoundaryTreeMismatches(cache).empty());

    // Case 1: Pin a0 so branch A cannot clear completely. Even after clearing branch B across
    // the off-Device gap at p1, p0 must NOT be promoted/evicted as a Device leaf!
    {
        const CacheKey a0_key{.group_id = 0, .content_hash = ContentHash{branch_a.hashes[2]}};
        const CacheBlockRef pin_a0 = store.Groups()[0].Index().Find(device, a0_key);
        REQUIRE(pin_a0);

        std::pmr::monotonic_buffer_resource arena;
        AdmissionCandidateConstraints constraints{&arena};
        auto demands = EmptyBlockDemands(store);
        demands[0].any_bucket_blocks = 5;
        auto plan = PlanTieredDeviceEviction(store, cache.Evictor().GdsRanker(), constraints, demands, &arena);
        REQUIRE(plan.has_value());
        REQUIRE((plan->gds && plan->gds->tiered));
        const auto p0_kv = store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = p0->hash});
        REQUIRE(p0_kv.has_value());
        for (const auto& m : plan->gds->tiered->device_removals) {
            {
                INFO("p0 KV must not be evicted while branch A has pinned a0 under gap p1");
                CHECK(m.location != *p0_kv);
            }
        }
    }

    // Case 2: Unpinned — clearing both branch A and branch B propagates through the off-Device
    // gap at p1 to make p0 a Device leaf in the same plan and evict p0's KV!
    {
        std::pmr::monotonic_buffer_resource arena;
        AdmissionCandidateConstraints constraints{&arena};
        auto demands = EmptyBlockDemands(store);
        // a1(State+KV)+a0(KV)=3 + b1(State+KV)+b0(KV)=3 + p0(State+KV)=2 -> 8 blocks total.
        demands[0].any_bucket_blocks = 8;
        auto plan = PlanTieredDeviceEviction(store, cache.Evictor().GdsRanker(), constraints, demands, &arena);
        REQUIRE(plan.has_value());
        REQUIRE((plan->gds && plan->gds->tiered));
        const auto p0_kv = store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = p0->hash});
        REQUIRE(p0_kv.has_value());
        const bool evicted_p0_kv = std::ranges::any_of(plan->gds->tiered->device_removals,
                                                       [&](const auto& m) { return m.location == *p0_kv; });
        {
            INFO("p0 must become a Device leaf once both branches clear across gap p1");
            CHECK(evicted_p0_kv);
        }
    }
}

TEST_CASE("GdsAsyncRankerTest.BlockKeyPageOffsetAboveUint16MaxDoesNotAlias") {
    // Regression test: page_offset values > UINT16_MAX (e.g. 65536, INT32_MAX) must not wrap
    // and alias lower page_offsets (such as 0) in MirrorState::block_flags or blockMask().
    GdsRankConfig cfg;
    cfg.prefix_granularity = kPage;
    cfg.num_groups = 2;
    cfg.num_state_groups = 1;
    cfg.group_is_state = {false, true};
    cfg.group_is_prefix_closed = {true, false};
    cfg.group_is_sliding = {false, false};
    cfg.group_is_replayable = {false, false};
    cfg.group_sliding_window = {0, 0};
    cfg.group_sink_blocks = {0, 0};
    cfg.group_blocks_per_boundary = {3, 1};
    cfg.group_block_granularity = {kPage, 0};
    cfg.device_group_weights = {1, 1};
    cfg.device_scale = 1;
    cfg.host_group_weights = {1, 1};
    cfg.host_scale = 1;
    cfg.host_group_packing = {1, 1};
    cfg.has_host_tier = true;
    cfg.has_disk_tier = true;
    cfg.write_back_evictions = true;
    cfg.prefill_cost = {1.0, 0.0};
    cfg.disk_block_costs = {0.01, 0.01};

    GdsRankWorker worker(cfg);
    const auto chain = TestChain::Make(6100, 1);
    const ContentHash h{chain.hashes[0]};
    constexpr std::int32_t kWrappedOffset = 65536;  // static_cast<uint16_t>(65536) == 0
    constexpr std::int32_t kMaxOffset = std::numeric_limits<std::int32_t>::max();

    worker.PushEvent(
        PrefixMutationEvent{.kind = PrefixMutationKind::kBoundaryLink, .hash = h, .tokens = kPage, .tail_tokens = 0});
    worker.PushEvent(PrefixMutationEvent{
        .kind = PrefixMutationKind::kEntryRegister,
        .tier = CacheTier::kDevice,
        .key = CacheKey{.group_id = 0, .content_hash = h, .page_offset = 0},
    });
    worker.PushEvent(PrefixMutationEvent{
        .kind = PrefixMutationKind::kEntryRegister,
        .tier = CacheTier::kDevice,
        .key = CacheKey{.group_id = 0, .content_hash = h, .page_offset = kWrappedOffset},
    });
    worker.PushEvent(PrefixMutationEvent{
        .kind = PrefixMutationKind::kEntryRegister,
        .tier = CacheTier::kDevice,
        .key = CacheKey{.group_id = 0, .content_hash = h, .page_offset = kMaxOffset},
    });
    worker.PushEvent(PrefixMutationEvent{
        .kind = PrefixMutationKind::kEntryRegister,
        .tier = CacheTier::kDevice,
        .key = CacheKey{.group_id = 1, .content_hash = h, .page_offset = 0},
    });
    worker.PushEvent(PrefixMutationEvent{
        .kind = PrefixMutationKind::kCheckpointObserve,
        .flag = false,
        .hash = h,
        .tokens = kPage,
        .sequence = 1,
    });

    auto snap_dev = worker.SyncAndSnapshot();
    REQUIRE(snap_dev);
    CHECK(snap_dev->device_indexed_blocks == 4u);
    CHECK(snap_dev->device_ready_units == 1u);
    CHECK(snap_dev->ready_units == 1u);
    REQUIRE(snap_dev->device_ranked.size() == 1u);
    CHECK_THAT(snap_dev->device_ranked[0].size_blocks, Catch::Matchers::WithinULP(static_cast<double>(4.0), 4));
    ExpectSnapshotsEquivalent(*snap_dev, *worker.SnapshotFullTreeForTest());

    // Place page_offset 0, kMaxOffset, and State on Host+Disk, and kWrappedOffset on Disk only.
    for (const std::int32_t off : {0, kMaxOffset}) {
        worker.PushEvent(PrefixMutationEvent{
            .kind = PrefixMutationKind::kEntryRegister,
            .tier = CacheTier::kHost,
            .key = CacheKey{.group_id = 0, .content_hash = h, .page_offset = off},
        });
        worker.PushEvent(PrefixMutationEvent{
            .kind = PrefixMutationKind::kEntryRegister,
            .tier = CacheTier::kDisk,
            .key = CacheKey{.group_id = 0, .content_hash = h, .page_offset = off},
        });
    }
    worker.PushEvent(PrefixMutationEvent{
        .kind = PrefixMutationKind::kEntryRegister,
        .tier = CacheTier::kDisk,
        .key = CacheKey{.group_id = 0, .content_hash = h, .page_offset = kWrappedOffset},
    });
    worker.PushEvent(PrefixMutationEvent{
        .kind = PrefixMutationKind::kEntryRegister,
        .tier = CacheTier::kHost,
        .key = CacheKey{.group_id = 1, .content_hash = h, .page_offset = 0},
    });
    worker.PushEvent(PrefixMutationEvent{
        .kind = PrefixMutationKind::kEntryRegister,
        .tier = CacheTier::kDisk,
        .key = CacheKey{.group_id = 1, .content_hash = h, .page_offset = 0},
    });

    // Drop Device for kWrappedOffset; page_offset 0 must remain intact on Device and the
    // checkpoint must transition to Disk-recoverable.
    worker.PushEvent(PrefixMutationEvent{
        .kind = PrefixMutationKind::kEntryErase,
        .tier = CacheTier::kDevice,
        .key = CacheKey{.group_id = 0, .content_hash = h, .page_offset = kWrappedOffset},
    });
    auto snap_disk = worker.SyncAndSnapshot();
    REQUIRE(snap_disk);
    CHECK(snap_disk->device_indexed_blocks == 3u);
    CHECK(snap_disk->host_indexed_blocks == 3u);
    CHECK(snap_disk->device_ready_units == 0u);
    CHECK(snap_disk->ready_units == 0u);
    CHECK(snap_disk->disk_recoverable_units == 1u);
    CHECK(snap_disk->broken_units == 0u);
    CHECK(snap_disk->disk_route_losses == 0u);
    ExpectSnapshotsEquivalent(*snap_disk, *worker.SnapshotFullTreeForTest());

    // Drop Disk for kWrappedOffset; exercises blockMask() on kEntryErase(kDisk).
    // With 16-bit truncation this would read page_offset 0's kBitHost and miss the route loss.
    worker.PushEvent(PrefixMutationEvent{
        .kind = PrefixMutationKind::kEntryErase,
        .tier = CacheTier::kDisk,
        .key = CacheKey{.group_id = 0, .content_hash = h, .page_offset = kWrappedOffset},
    });
    auto snap_broken = worker.SyncAndSnapshot();
    REQUIRE(snap_broken);
    CHECK(snap_broken->device_indexed_blocks == 3u);
    CHECK(snap_broken->host_indexed_blocks == 3u);
    CHECK(snap_broken->disk_recoverable_units == 0u);
    CHECK(snap_broken->broken_units == 1u);
    CHECK(snap_broken->disk_route_losses == 1u);
    ExpectSnapshotsEquivalent(*snap_broken, *worker.SnapshotFullTreeForTest());

    // Re-registering Device for kWrappedOffset restores full Device readiness without re-adding
    // page_offset 0 or kMaxOffset.
    worker.PushEvent(PrefixMutationEvent{
        .kind = PrefixMutationKind::kEntryRegister,
        .tier = CacheTier::kDevice,
        .key = CacheKey{.group_id = 0, .content_hash = h, .page_offset = kWrappedOffset},
    });
    auto snap_restored = worker.SyncAndSnapshot();
    REQUIRE(snap_restored);
    CHECK(snap_restored->device_indexed_blocks == 4u);
    CHECK(snap_restored->device_ready_units == 1u);
    CHECK(snap_restored->broken_units == 0u);
    ExpectSnapshotsEquivalent(*snap_restored, *worker.SnapshotFullTreeForTest());
}

TEST_CASE("GdsAsyncRankerTest.BlockKeyGroupIdAboveUint16MaxDoesNotAlias") {
    // Regression test: group_id values > UINT16_MAX (e.g. 65536) must not wrap and alias
    // group_id 0 in MirrorState::block_flags or blockMask().
    constexpr std::uint32_t kWrappedGroup = 65536u;
    constexpr std::uint32_t kStateGroup = 65537u;
    constexpr std::size_t kNumGroups = static_cast<std::size_t>(kStateGroup) + 1u;

    GdsRankConfig cfg;
    cfg.prefix_granularity = kPage;
    cfg.num_groups = kNumGroups;
    cfg.num_state_groups = 1;
    cfg.group_is_state.assign(kNumGroups, false);
    cfg.group_is_prefix_closed.assign(kNumGroups, false);
    cfg.group_is_sliding.assign(kNumGroups, false);
    cfg.group_is_replayable.assign(kNumGroups, false);
    cfg.group_sliding_window.assign(kNumGroups, 0);
    cfg.group_sink_blocks.assign(kNumGroups, 0);
    cfg.group_blocks_per_boundary.assign(kNumGroups, 0);
    cfg.group_block_granularity.assign(kNumGroups, kPage);
    cfg.device_group_weights.assign(kNumGroups, 0);
    cfg.host_group_weights.assign(kNumGroups, 0);
    cfg.host_group_packing.assign(kNumGroups, 1);
    cfg.disk_block_costs.assign(kNumGroups, 0.0);

    for (const std::uint32_t kv_g : {0u, kWrappedGroup}) {
        cfg.group_is_prefix_closed[kv_g] = true;
        cfg.group_blocks_per_boundary[kv_g] = 1;
        cfg.device_group_weights[kv_g] = 1;
        cfg.host_group_weights[kv_g] = 1;
        cfg.disk_block_costs[kv_g] = 0.01;
    }
    cfg.group_is_state[kStateGroup] = true;
    cfg.group_blocks_per_boundary[kStateGroup] = 1;
    cfg.group_block_granularity[kStateGroup] = 0;
    cfg.device_group_weights[kStateGroup] = 1;
    cfg.host_group_weights[kStateGroup] = 1;
    cfg.disk_block_costs[kStateGroup] = 0.01;

    cfg.device_scale = 1;
    cfg.host_scale = 1;
    cfg.has_host_tier = true;
    cfg.has_disk_tier = true;
    cfg.write_back_evictions = true;
    cfg.prefill_cost = {1.0, 0.0};

    GdsRankWorker worker(cfg);
    const auto chain = TestChain::Make(6200, 1);
    const ContentHash h{chain.hashes[0]};

    worker.PushEvent(
        PrefixMutationEvent{.kind = PrefixMutationKind::kBoundaryLink, .hash = h, .tokens = kPage, .tail_tokens = 0});
    for (const std::uint32_t gid : {0u, kWrappedGroup, kStateGroup}) {
        worker.PushEvent(PrefixMutationEvent{
            .kind = PrefixMutationKind::kEntryRegister,
            .tier = CacheTier::kDevice,
            .key = CacheKey{.group_id = gid, .content_hash = h, .page_offset = 0},
        });
    }
    worker.PushEvent(PrefixMutationEvent{
        .kind = PrefixMutationKind::kCheckpointObserve,
        .flag = false,
        .hash = h,
        .tokens = kPage,
        .sequence = 1,
    });

    auto snap_dev = worker.SyncAndSnapshot();
    REQUIRE(snap_dev);
    CHECK(snap_dev->device_indexed_blocks == 3u);
    CHECK(snap_dev->device_ready_units == 1u);
    CHECK(snap_dev->ready_units == 1u);
    REQUIRE(snap_dev->device_ranked.size() == 1u);
    CHECK_THAT(snap_dev->device_ranked[0].size_blocks, Catch::Matchers::WithinULP(static_cast<double>(3.0), 4));
    ExpectSnapshotsEquivalent(*snap_dev, *worker.SnapshotFullTreeForTest());

    // Place group 0 and State on Host+Disk, and kWrappedGroup on Disk only, then drop Device+Disk
    // for kWrappedGroup to verify isolation across updateBlockMask() and blockMask().
    for (const std::uint32_t gid : {0u, kStateGroup}) {
        worker.PushEvent(PrefixMutationEvent{
            .kind = PrefixMutationKind::kEntryRegister,
            .tier = CacheTier::kHost,
            .key = CacheKey{.group_id = gid, .content_hash = h, .page_offset = 0},
        });
        worker.PushEvent(PrefixMutationEvent{
            .kind = PrefixMutationKind::kEntryRegister,
            .tier = CacheTier::kDisk,
            .key = CacheKey{.group_id = gid, .content_hash = h, .page_offset = 0},
        });
    }
    worker.PushEvent(PrefixMutationEvent{
        .kind = PrefixMutationKind::kEntryRegister,
        .tier = CacheTier::kDisk,
        .key = CacheKey{.group_id = kWrappedGroup, .content_hash = h, .page_offset = 0},
    });
    worker.PushEvent(PrefixMutationEvent{
        .kind = PrefixMutationKind::kEntryErase,
        .tier = CacheTier::kDevice,
        .key = CacheKey{.group_id = kWrappedGroup, .content_hash = h, .page_offset = 0},
    });
    auto snap_disk = worker.SyncAndSnapshot();
    REQUIRE(snap_disk);
    CHECK(snap_disk->device_indexed_blocks == 2u);
    CHECK(snap_disk->host_indexed_blocks == 2u);
    CHECK(snap_disk->device_ready_units == 0u);
    CHECK(snap_disk->disk_recoverable_units == 1u);
    CHECK(snap_disk->disk_route_losses == 0u);
    ExpectSnapshotsEquivalent(*snap_disk, *worker.SnapshotFullTreeForTest());

    worker.PushEvent(PrefixMutationEvent{
        .kind = PrefixMutationKind::kEntryErase,
        .tier = CacheTier::kDisk,
        .key = CacheKey{.group_id = kWrappedGroup, .content_hash = h, .page_offset = 0},
    });
    auto snap_broken = worker.SyncAndSnapshot();
    REQUIRE(snap_broken);
    CHECK(snap_broken->device_indexed_blocks == 2u);
    CHECK(snap_broken->host_indexed_blocks == 2u);
    CHECK(snap_broken->disk_recoverable_units == 0u);
    CHECK(snap_broken->broken_units == 1u);
    CHECK(snap_broken->disk_route_losses == 1u);
    ExpectSnapshotsEquivalent(*snap_broken, *worker.SnapshotFullTreeForTest());
}

}  // namespace
}  // namespace tokenspeed::test
