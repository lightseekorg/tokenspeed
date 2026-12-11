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
#include <cmath>
#include <limits>
#include <memory_resource>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#include "cache/coordinator/gds_rank_worker.h"
#include "cache/coordinator/gds_tiered.h"
#include "cache/coordinator/recovery_route.h"
#include "cache/coordinator/tier_eviction_planner.h"
#include "cache/prefix/prefix_hasher.h"
#include "cache_test_access.h"

namespace tokenspeed::test {
namespace {

constexpr std::int32_t kPage = 4;

struct TestChain {
    std::vector<std::int32_t> tokens;
    std::vector<std::string> hashes;

    static TestChain Make(std::int32_t seed_base, std::int32_t num_pages) {
        TestChain chain;
        chain.tokens.resize(static_cast<std::size_t>(num_pages * kPage));
        std::iota(chain.tokens.begin(), chain.tokens.end(), seed_base);
        ContentHash prior;
        for (std::int32_t p = 0; p < num_pages; ++p) {
            prior = HashPrefixPage(std::span{chain.tokens}.subspan(static_cast<std::size_t>(p * kPage), kPage), prior);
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
    ASSERT_TRUE(admitted);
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

TEST(GdsAsyncRankerTest, ConfigDivisorValidation) {
    const PrefillCost valid_cost{1.0, 0.0};
    EXPECT_NO_THROW(PrefixCacheEvictionConfig::Gds(valid_cost, {}, 1024.0, 64.0));
    EXPECT_NO_THROW(PrefixCacheEvictionConfig::Gds(valid_cost, {}, 1.5, 2.0));

    EXPECT_THROW(PrefixCacheEvictionConfig::Gds(valid_cost, {}, 1.0, 64.0), std::invalid_argument);
    EXPECT_THROW(PrefixCacheEvictionConfig::Gds(valid_cost, {}, 0.5, 64.0), std::invalid_argument);
    EXPECT_THROW(PrefixCacheEvictionConfig::Gds(valid_cost, {}, 1024.0, 1.0), std::invalid_argument);
    EXPECT_THROW(PrefixCacheEvictionConfig::Gds(valid_cost, {}, std::numeric_limits<double>::quiet_NaN(), 64.0),
                 std::invalid_argument);
    EXPECT_THROW(PrefixCacheEvictionConfig::Gds(valid_cost, {}, 1024.0, std::numeric_limits<double>::infinity()),
                 std::invalid_argument);
}

TEST(GdsAsyncRankerTest, UnifiedReplicaAwareOrderingHostDiskUnbacked) {
    const auto specs = HybridSpecs();
    BlockPool device{64, {1, 1}};
    BlockPool host{64, {1, 1}};
    BlockPool disk{64, {1, 1}};
    auto cache = MakeCoordinator(specs, kPage, device, false, &host, &disk, nullptr, false, /*write_back=*/true, 0);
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
    auto snap = store.GdsRanker()->SyncAndSnapshot();
    ASSERT_TRUE(snap);
    ASSERT_EQ(snap->device_ranked.size(), 3u);

    // Unified device_ranked must order kHostBacked < kDiskBacked < kUnbacked for equal-length checkpoints.
    EXPECT_EQ(snap->device_ranked[0].hash, host_backed.Hash());
    EXPECT_EQ(snap->device_ranked[0].kind, GdsActionKind::kHostBacked);
    EXPECT_EQ(snap->device_ranked[1].hash, disk_backed.Hash());
    EXPECT_EQ(snap->device_ranked[1].kind, GdsActionKind::kDiskBacked);
    EXPECT_EQ(snap->device_ranked[2].hash, unbacked.Hash());
    EXPECT_EQ(snap->device_ranked[2].kind, GdsActionKind::kUnbacked);
    EXPECT_LT(snap->device_ranked[0].score, snap->device_ranked[1].score);
    EXPECT_LT(snap->device_ranked[1].score, snap->device_ranked[2].score);

    // Under Device pressure, the Host-backed checkpoint's Device copies are released first
    // without losing any checkpoint or advancing the Device watermark.
    auto pins = DrainEmptyBlocks(device);
    std::pmr::monotonic_buffer_resource arena;
    AdmissionCandidateConstraints constraints{&arena};
    auto demands = EmptyBlockDemands(store);
    demands[0].any_bucket_blocks = 2;
    auto plan = PlanTieredDeviceEviction(store, constraints, demands, &arena);
    ASSERT_TRUE(plan.has_value());
    ASSERT_TRUE(plan->gds && plan->gds->tiered);
    EXPECT_DOUBLE_EQ(plan->gds->tiered->stats.watermark, 0.0);
    EXPECT_EQ(plan->gds->tiered->stats.logical_evictions, 0u);
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);

    // Host-backed point's Device State was released, while unbacked remains untouched on Device.
    EXPECT_FALSE(
        store.Groups()[1].Index().Contains(device, CacheKey{.group_id = 1, .content_hash = host_backed.Hash()}));
    EXPECT_TRUE(store.Groups()[1].Index().Contains(device, CacheKey{.group_id = 1, .content_hash = unbacked.Hash()}));
}

TEST(GdsAsyncRankerTest, UnifiedQueueHotBackedCanOutrankCheapColdUnbacked) {
    const auto specs = HybridSpecs();
    BlockPool device{64, {1, 1}};
    BlockPool host{64, {1, 1}};
    auto cache = MakeCoordinator(specs, kPage, device, false, &host, nullptr, nullptr, false, /*write_back=*/false, 0);
    // With K_host = 2.0 and a positive quadratic term, a long Host-backed checkpoint has higher
    // effective score C(0, 32) / 2.0 / s than a short unbacked checkpoint C(0, 4) / s.
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({0.01, 1000.0}, {}, 2.0, 64.0));

    const auto short_unbacked = TestChain::Make(100, 1);
    const auto long_host_backed = TestChain::Make(500, 8);
    PublishChain(cache, short_unbacked);
    PublishChain(cache, long_host_backed);
    CopyChainToHost(cache, host, long_host_backed);

    auto& store = CacheCoordinatorTestAccess::Store(cache);
    auto snap = store.GdsRanker()->SyncAndSnapshot();
    ASSERT_TRUE(snap);
    ASSERT_EQ(snap->device_ranked.size(), 2u);

    // In the unified queue, the cheap unbacked checkpoint ranks lower than the much higher-value Host-backed one.
    EXPECT_EQ(snap->device_ranked[0].hash, short_unbacked.Hash());
    EXPECT_EQ(snap->device_ranked[0].kind, GdsActionKind::kUnbacked);
    EXPECT_EQ(snap->device_ranked[1].hash, long_host_backed.Hash());
    EXPECT_EQ(snap->device_ranked[1].kind, GdsActionKind::kHostBacked);
    EXPECT_LT(snap->device_ranked[0].score, snap->device_ranked[1].score);
}

TEST(GdsAsyncRankerTest, StaleSnapshotInterceptsPinLostHostCopyAndNewSharedBranch) {
    const auto specs = HybridSpecs();
    BlockPool device{64, {1, 1}};
    BlockPool host{64, {1, 1}};
    auto cache = MakeCoordinator(specs, kPage, device, false, &host, nullptr, nullptr, false, /*write_back=*/false, 0);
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
    ASSERT_TRUE(store.GdsRanker()->SyncAndSnapshot());

    // Pin the round to the snapshot BEFORE live mutations happen!
    const auto round_guard = store.BeginGdsPlanningRound();

    // 1. Live mutation: pin chain_a's State & KV blocks on Device.
    auto pin_a_state = store.Groups()[1].Index().Find(device, CacheKey{.group_id = 1, .content_hash = chain_a.Hash()});
    auto pin_a_kv0 =
        store.Groups()[0].Index().Find(device, CacheKey{.group_id = 0, .content_hash = ContentHash{chain_a.hashes[0]}});
    auto pin_a_kv1 =
        store.Groups()[0].Index().Find(device, CacheKey{.group_id = 0, .content_hash = ContentHash{chain_a.hashes[1]}});
    ASSERT_TRUE(pin_a_state && pin_a_kv0 && pin_a_kv1);

    // 2. Live mutation: evict chain_b's Host State copy (snapshot still thinks chain_b is kHostBacked!).
    ASSERT_TRUE(CacheCoordinatorTestAccess::EvictHostCachedBlock(
        cache, CacheKey{.group_id = 1, .content_hash = chain_b.Hash()}));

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
    ASSERT_TRUE(prot_loc.has_value());
    constraints.protected_locations.insert(*prot_loc);

    auto demands = EmptyBlockDemands(store);
    demands[0].any_bucket_blocks = 2;
    auto plan = PlanTieredDeviceEviction(store, constraints, demands, &arena);
    ASSERT_TRUE(plan.has_value());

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
    ASSERT_TRUE(loc_a_state && loc_a_kv0 && loc_a_kv1);
    EXPECT_FALSE(victim_locs.contains(*loc_a_state));
    EXPECT_FALSE(victim_locs.contains(*loc_a_kv0));
    EXPECT_FALSE(victim_locs.contains(*loc_a_kv1));

    // Invariant 2: Protected location of chain_e is never selected.
    EXPECT_FALSE(victim_locs.contains(*prot_loc));

    // Invariant 3: chain_b (whose Host backup vanished while snapshot was stale) must NOT be treated
    // as a safe copy release.
    const auto loc_b_state = store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = chain_b.Hash()});
    ASSERT_TRUE(loc_b_state.has_value());
    EXPECT_FALSE(victim_locs.contains(*loc_b_state));

    // Invariant 4: Shared prefix KV of chain_d_parent (now required by chain_d_full) must NOT be evicted
    // while chain_d_full survives.
    const auto loc_d_kv0 =
        store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{chain_d_parent.hashes[0]}});
    const auto loc_d_kv1 =
        store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{chain_d_parent.hashes[1]}});
    ASSERT_TRUE(loc_d_kv0.has_value() && loc_d_kv1.has_value());
    const auto loc_d_child_state =
        store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = chain_d_full.Hash()});
    ASSERT_TRUE(loc_d_child_state.has_value());
    if (!victim_locs.contains(*loc_d_child_state)) {
        EXPECT_FALSE(victim_locs.contains(*loc_d_kv0));
        EXPECT_FALSE(victim_locs.contains(*loc_d_kv1));
    }

    // Committing the plan must succeed cleanly with zero pinned/broken invariants.
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
    EXPECT_TRUE(CacheCoordinatorTestAccess::BoundaryTreeMismatches(cache).empty());
}

TEST(GdsAsyncRankerTest, MirroredRanksPinExactEpochDeterministically) {
    const auto specs = HybridSpecs();
    BlockPool dev0{64, {1, 1}}, host0{64, {1, 1}};
    BlockPool dev1{64, {1, 1}}, host1{64, {1, 1}};
    auto rank0 = MakeCoordinator(specs, kPage, dev0, false, &host0, nullptr, nullptr, false, /*write_back=*/true, 0);
    auto rank1 = MakeCoordinator(specs, kPage, dev1, false, &host1, nullptr, nullptr, false, /*write_back=*/true, 0);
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
    const std::uint64_t target_epoch = store0.GdsRanker()->FlushAsync();
    ASSERT_EQ(store1.GdsRanker()->FlushAsync(), target_epoch);

    // Intentionally push rank0 ahead with an extra mutation batch and wait for it to finish,
    // while keeping target_epoch inside rank0's ring buffer.
    const auto extra_chain = TestChain::Make(900, 2);
    PublishChain(rank0, extra_chain);
    const auto newer_epoch = store0.GdsRanker()->SyncAndSnapshot()->epoch;
    ASSERT_GT(newer_epoch, target_epoch);

    // SnapshotAt(target_epoch) on both ranks must return bit-identical rankings despite rank0
    // having already completed newer_epoch!
    auto snap0 = store0.GdsRanker()->SnapshotAt(target_epoch);
    auto snap1 = store1.GdsRanker()->SnapshotAt(target_epoch);
    ASSERT_TRUE(snap0 && snap1);
    EXPECT_EQ(snap0->epoch, target_epoch);
    EXPECT_EQ(snap1->epoch, target_epoch);
    ASSERT_EQ(snap0->device_ranked.size(), snap1->device_ranked.size());
    for (std::size_t i = 0; i < snap0->device_ranked.size(); ++i) {
        EXPECT_EQ(snap0->device_ranked[i].hash, snap1->device_ranked[i].hash);
        EXPECT_EQ(snap0->device_ranked[i].kind, snap1->device_ranked[i].kind);
        EXPECT_DOUBLE_EQ(snap0->device_ranked[i].score, snap1->device_ranked[i].score);
        EXPECT_EQ(snap0->device_ranked[i].sequence, snap1->device_ranked[i].sequence);
    }

    // Now synchronize extra_chain onto rank1 as well, and verify full BeginRound/Plan/Commit matches bit-for-bit.
    PublishChain(rank1, extra_chain);
    ASSERT_EQ(store1.GdsRanker()->SyncAndSnapshot()->epoch, newer_epoch);

    auto pins0 = DrainEmptyBlocks(dev0);
    auto pins1 = DrainEmptyBlocks(dev1);
    {
        const auto g0 = store0.BeginGdsPlanningRound();
        const auto g1 = store1.BeginGdsPlanningRound();
        std::pmr::monotonic_buffer_resource a0, a1;
        AdmissionCandidateConstraints c0{&a0}, c1{&a1};
        auto d0 = EmptyBlockDemands(store0);
        auto d1 = EmptyBlockDemands(store1);
        d0[0].any_bucket_blocks = 5;
        d1[0].any_bucket_blocks = 5;
        auto p0 = PlanTieredDeviceEviction(store0, c0, d0, &a0);
        auto p1 = PlanTieredDeviceEviction(store1, c1, d1, &a1);
        ASSERT_TRUE(p0.has_value() && p1.has_value());
        ASSERT_EQ(p0->gds->tiered->device_removals.size(), p1->gds->tiered->device_removals.size());
        for (std::size_t i = 0; i < p0->gds->tiered->device_removals.size(); ++i) {
            EXPECT_EQ(p0->gds->tiered->device_removals[i].key, p1->gds->tiered->device_removals[i].key);
            EXPECT_EQ(p0->gds->tiered->device_removals[i].group, p1->gds->tiered->device_removals[i].group);
        }
        EXPECT_DOUBLE_EQ(p0->gds->tiered->stats.watermark, p1->gds->tiered->stats.watermark);
        EXPECT_DOUBLE_EQ(p0->gds->tiered->stats.host_watermark, p1->gds->tiered->stats.host_watermark);
        CacheCoordinatorTestAccess::CommitVictims(rank0, *p0);
        CacheCoordinatorTestAccess::CommitVictims(rank1, *p1);
    }
    EXPECT_DOUBLE_EQ(store0.Checkpoints().Watermark(), store1.Checkpoints().Watermark());
    EXPECT_DOUBLE_EQ(store0.Checkpoints().HostWatermark(), store1.Checkpoints().HostWatermark());
}

TEST(GdsAsyncRankerTest, LeafEvictionPromotesParentIntoUnifiedHeap) {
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
    ASSERT_TRUE(store.GdsRanker()->SyncAndSnapshot());

    auto pins = DrainEmptyBlocks(device);
    // Demand 4 KV blocks: R2 only owns 2 exclusive KV pages, so the planner MUST drop R2,
    // dynamically promote R1 (now owning its 2 KV pages), and then drop R1 — all with 0 fallback blocks!
    std::pmr::monotonic_buffer_resource arena;
    AdmissionCandidateConstraints constraints{&arena};
    auto demands = EmptyBlockDemands(store);
    demands[0].any_bucket_blocks = 4;
    auto plan = PlanTieredDeviceEviction(store, constraints, demands, &arena);
    ASSERT_TRUE(plan.has_value());
    ASSERT_TRUE(plan->gds && plan->gds->tiered);
    EXPECT_EQ(plan->gds->tiered->stats.fallback_blocks, 0u);
    EXPECT_EQ(plan->gds->tiered->stats.logical_evictions + plan->gds->tiered->stats.logical_rejections, 2u);
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
    EXPECT_EQ(device.NumEmptyLcmBlocks(), 6);  // 4 KV + 2 State blocks released
}

TEST(GdsAsyncRankerTest, PlanTieredHostAllocationSyncRetryPreviewMatchesCommit) {
    const auto specs = HybridSpecs();
    BlockPool device{64, {1, 1}};
    BlockPool host{12, {1, 1}};
    auto cache = MakeCoordinator(specs, kPage, device, false, &host, nullptr, nullptr, false, /*write_back=*/true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}));

    auto& store = CacheCoordinatorTestAccess::Store(cache);
    // Establish an empty initial snapshot, then enter a round so snapshot lags behind newly cached Host blocks.
    ASSERT_TRUE(store.GdsRanker()->SyncAndSnapshot());
    const auto round_guard = store.BeginGdsPlanningRound();

    // Publish 3 independent 3-page chains and copy them to Host (filling all 12 Host blocks!).
    for (int i = 0; i < 3; ++i) {
        const auto c = TestChain::Make(100 * (i + 1), 3);
        PublishChain(cache, c);
        CopyChainToHost(cache, host, c);
    }
    ASSERT_EQ(host.NumEmptyLcmBlocks(), 0);

    // Ask for 2 boundaries (each 2 KV + 1 State = 3 rows, total 6 rows) while the round-start snapshot is empty.
    // PlanTieredHostAllocation must detect pending events, run SyncAndSnapshot(), and produce identical
    // preview (NumHostBoundariesThatFit) and commit (AcquireHostBoundaries) counts.
    const std::vector<std::uint32_t> groups{0, 0, 1, 0, 0, 1};
    const std::vector<std::int32_t> buckets{0, 0, 0, 0, 0, 0};
    const std::vector<HostCache::HostSegmentRows> boundaries{{.first_row = 0, .past_end_row = 3},
                                                             {.first_row = 3, .past_end_row = 6}};

    const std::size_t preview_count = cache.Host().NumHostBoundariesThatFit(groups, buckets, boundaries);
    EXPECT_EQ(preview_count, 2u);

    auto batch = cache.Host().AcquireHostBoundaries(groups, buckets, boundaries);
    EXPECT_EQ(batch.stats.allocated, 6u);
    EXPECT_EQ(batch.stats.unallocated, 0u);
    EXPECT_TRUE(CacheCoordinatorTestAccess::BoundaryTreeMismatches(cache).empty());
}

TEST(GdsAsyncRankerTest, RecoveryIndexLazyDirtyLeafFlushMatchesImmediate) {
    const auto specs = HybridSpecs();
    BlockPool device{64, {1, 1}};
    BlockPool host{64, {1, 1}};
    auto cache = MakeCoordinator(specs, kPage, device, false, &host, nullptr, nullptr, false, /*write_back=*/true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}));

    const auto c1 = TestChain::Make(100, 3);
    const auto c2 = TestChain::Make(200, 3);
    PublishChain(cache, c1);
    PublishChain(cache, c2);
    CopyChainToHost(cache, host, c1);

    auto& store = CacheCoordinatorTestAccess::Store(cache);
    // Perform multiple mutations without querying RecoveryDependencies() in between so dirty leaves accumulate:
    // - Evict c1's Device State (c1 remains Memory-ready via its Host backup, no longer device_ready).
    // - Evict c2's first KV page (c2's State stays on Device, so c2 remains registered but becomes broken).
    const auto loc_c1_state = store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = c1.Hash()});
    ASSERT_TRUE(loc_c1_state.has_value());
    ASSERT_TRUE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *loc_c1_state));

    const auto loc_c2_kv0 =
        store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{c2.hashes[0]}});
    ASSERT_TRUE(loc_c2_kv0.has_value());
    ASSERT_TRUE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 0, *loc_c2_kv0));

    // Lazy flush must trigger transparently on At() / GetStats() / Leaves() / View.
    const auto& r1 = store.RecoveryDependencies().At(c1.Hash());
    EXPECT_TRUE(r1.ready);
    EXPECT_FALSE(r1.device_ready);

    const auto& r2 = store.RecoveryDependencies().At(c2.Hash());
    EXPECT_FALSE(r2.ready);
    EXPECT_FALSE(r2.device_ready);

    const auto stats = store.RecoveryDependencies().GetStats();
    EXPECT_GE(stats.points, 1u);
    EXPECT_FALSE(store.RecoveryDependencies().Leaves().empty());
}

}  // namespace
}  // namespace tokenspeed::test
