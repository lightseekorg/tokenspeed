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

TEST(GdsAsyncRankerTest, KeepsDistinctPageOffsetsWithinLargePrefix) {
    auto specs = HybridSpecs();
    specs[0].block_granularity = 1;
    BlockPool device{4, {1, 1}};
    auto cache = MakeCoordinator(specs, 65537, device, false, nullptr, nullptr, nullptr, false, false, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({0.5, 0.01}));
    auto* worker = CacheCoordinatorTestAccess::Store(cache).GdsRanker();
    const ContentHash hash{"prefix"};
    for (const int offset : {0, 65536}) {
        worker->PushEvent(
            {.kind = GdsMutationKind::kEntryRegister, .key = {.content_hash = hash, .page_offset = offset}});
    }
    EXPECT_EQ(worker->SyncAndSnapshot()->device_indexed_blocks, 2u);
}

TEST(GdsAsyncRankerTest, ShutdownDrainsSubmittedEpochsAcrossRingWrap) {
    GdsRankWorker worker({});
    ContentHash parent;
    for (std::uint64_t i = 1; i <= 32; ++i) {
        ContentHash hash{std::to_string(i)};
        worker.PushEvent({.kind = GdsMutationKind::kBoundaryLink,
                          .hash = hash,
                          .parent = parent,
                          .tokens = static_cast<std::int32_t>(i)});
        EXPECT_EQ(worker.FlushAsync(), i);
        parent = hash;
    }
    worker.Shutdown();
    EXPECT_EQ(worker.SnapshotAt(32)->total_boundary_nodes, 32u);
    EXPECT_EQ(worker.SnapshotAt(31)->total_boundary_nodes, 31u);
    EXPECT_THROW(worker.SnapshotAt(1), std::out_of_range);
    EXPECT_THROW(worker.SnapshotAt(33), std::out_of_range);
}

TEST(GdsAsyncRankerTest, MirroredRanksPinExactEpochDeterministically) {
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
    auto cache =
        MakeCoordinator(specs, kPage, device, false, &host, nullptr, nullptr, false, /*write_back_evictions=*/true, 0);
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
    auto cache =
        MakeCoordinator(specs, kPage, device, false, &host, nullptr, nullptr, false, /*write_back_evictions=*/true, 0);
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

TEST(GdsAsyncRankerTest, PromotedNonStrictLeafParentDoesNotBreakLowerTierChildOnWbFailure) {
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
    ASSERT_TRUE(store.GdsRanker()->SyncAndSnapshot());

    // Request 4 KV blocks on Device:
    // 1. C's kHostBacked releases C's State + pages 2,3 (2 KV blocks) and promotes P as a non-strict-leaf.
    // 2. P attempts WB migration of pages 0,1 to Host -> fails (Host full/pinned) -> falls back to logical drop.
    // 3. P MUST NOT drop pages 0,1 (shared with live Host child C); it may drop only P's own State, and the
    //    remaining 2 KV blocks come from chain_other.
    std::pmr::monotonic_buffer_resource arena;
    AdmissionCandidateConstraints constraints{&arena};
    auto demands = EmptyBlockDemands(store);
    demands[0].any_bucket_blocks = 4;
    auto plan = PlanTieredDeviceEviction(store, constraints, demands, &arena);
    ASSERT_TRUE(plan.has_value());
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);

    // Child C's recovery route must remain intact (pages 0,1 still on Device, pages 2,3 + State on Host)!
    EXPECT_TRUE(store.Groups()[0].Index().Contains(
        device, CacheKey{.group_id = 0, .content_hash = ContentHash{chain_p.hashes[0]}}));
    EXPECT_TRUE(store.Groups()[0].Index().Contains(
        device, CacheKey{.group_id = 0, .content_hash = ContentHash{chain_p.hashes[1]}}));
    EXPECT_TRUE(store.RecoveryDependencies().At(chain_c.Hash()).Available());
    EXPECT_TRUE(CacheCoordinatorTestAccess::BoundaryTreeMismatches(cache).empty());
}

TEST(GdsAsyncRankerTest, PostDropHostCleanupPreservesLiveLowerTierDescendantHostKv) {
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
    // (making liveLowerSubtreeCkpts(P) == 1, exclusively from descendant C!).
    CopyChainToHost(cache, host, chain_c);
    auto& store = CacheCoordinatorTestAccess::Store(cache);
    {
        const auto c_state = store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = chain_c.Hash()});
        ASSERT_TRUE(c_state.has_value());
        ASSERT_TRUE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *c_state));
        for (std::size_t p = 2; p < chain_c.hashes.size(); ++p) {
            const auto kv_loc =
                store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{chain_c.hashes[p]}});
            ASSERT_TRUE(kv_loc.has_value());
            ASSERT_TRUE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 0, *kv_loc));
        }
    }

    ASSERT_TRUE(store.GdsRanker()->SyncAndSnapshot());
    auto dev_pins = DrainEmptyBlocks(device);

    // Demand 1 State block on Device to logically drop P (Device-only State).
    std::pmr::monotonic_buffer_resource arena;
    AdmissionCandidateConstraints constraints{&arena};
    auto demands = EmptyBlockDemands(store);
    demands[1].any_bucket_blocks = 1;
    auto plan = PlanTieredDeviceEviction(store, constraints, demands, &arena);
    ASSERT_TRUE(plan.has_value());
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);

    // P's Host KV prefix (pages 0,1) is still needed by live Host descendant C and MUST NOT be evicted!
    EXPECT_TRUE(
        cache.Host().ContainsHostCachedBlock(CacheKey{.group_id = 0, .content_hash = ContentHash{chain_p.hashes[0]}}));
    EXPECT_TRUE(
        cache.Host().ContainsHostCachedBlock(CacheKey{.group_id = 0, .content_hash = ContentHash{chain_p.hashes[1]}}));
    EXPECT_TRUE(store.RecoveryDependencies().At(chain_c.Hash()).Available());
    EXPECT_TRUE(CacheCoordinatorTestAccess::BoundaryTreeMismatches(cache).empty());
}

TEST(GdsAsyncRankerTest, ConsumeUnbackedUnitDoesNotPartiallyEvictPageWithPinnedGroup) {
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
    ASSERT_TRUE(store.GdsRanker()->SyncAndSnapshot());

    // Protect group 1 on chain A's leaf page (page 1), leaving group 0 on page 1 and both groups on page 0
    // unprotected. Neither group 0 on page 1 nor either group on page 0 may be removed from Device.
    const auto prot_g1_p1 =
        store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = ContentHash{chain_a.hashes[1]}});
    ASSERT_TRUE(prot_g1_p1.has_value());

    auto dev_pins = DrainEmptyBlocks(device);
    std::pmr::monotonic_buffer_resource arena;
    AdmissionCandidateConstraints constraints{&arena};
    constraints.protected_locations.insert(*prot_g1_p1);

    auto demands = EmptyBlockDemands(store);
    demands[0].any_bucket_blocks = 2;
    auto plan = PlanTieredDeviceEviction(store, constraints, demands, &arena);
    ASSERT_TRUE(plan.has_value());
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);

    // Group 0 on page 1 and both groups on ancestor page 0 of chain A must remain intact on Device
    // (no partial-page eviction and no ancestor eviction ahead of a protected leaf page).
    EXPECT_TRUE(store.Groups()[0].Index().Contains(
        device, CacheKey{.group_id = 0, .content_hash = ContentHash{chain_a.hashes[1]}}));
    EXPECT_TRUE(store.Groups()[1].Index().Contains(
        device, CacheKey{.group_id = 1, .content_hash = ContentHash{chain_a.hashes[1]}}));
    EXPECT_TRUE(store.Groups()[0].Index().Contains(
        device, CacheKey{.group_id = 0, .content_hash = ContentHash{chain_a.hashes[0]}}));
    EXPECT_TRUE(store.Groups()[1].Index().Contains(
        device, CacheKey{.group_id = 1, .content_hash = ContentHash{chain_a.hashes[0]}}));
    EXPECT_TRUE(store.RecoveryDependencies().At(chain_a.Hash()).Available());
    EXPECT_TRUE(CacheCoordinatorTestAccess::BoundaryTreeMismatches(cache).empty());
}

TEST(GdsAsyncRankerTest, HostRollbackRestoresPromotedHostHeapAndTrace) {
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
            ASSERT_TRUE(loc.has_value());
            ASSERT_TRUE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *loc));
        }
        for (auto it = chain_hc.hashes.rbegin(); it != chain_hc.hashes.rend(); ++it) {
            const auto loc = store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{*it}});
            ASSERT_TRUE(loc.has_value());
            ASSERT_TRUE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 0, *loc));
        }
    }
    // Pin the remaining 3 Host blocks so Host has 0 free blocks and max evictable Host blocks (HC + HP) = 5.
    auto host_pins = DrainEmptyBlocks(host);
    ASSERT_EQ(host_pins.size(), 3u);

    // Publish an incoming Device chain needing 6 Host blocks (1 State + 5 KV > 5 evictable Host blocks!)
    // to satisfy a 6-block Device demand. Attempting WB for this chain will pop HC, promote HP into
    // promoted_host_, pop HP, append Host trace observations, fail to fit 6 blocks in 5 evictable Host
    // slots, and call rollbackHostState()!
    const auto chain_dev_big = TestChain::Make(500, 6);
    PublishChain(cache, chain_dev_big);
    ASSERT_TRUE(store.GdsRanker()->SyncAndSnapshot());

    auto dev_pins = DrainEmptyBlocks(device);
    std::pmr::monotonic_buffer_resource arena;
    AdmissionCandidateConstraints constraints{&arena};
    auto demands = EmptyBlockDemands(store);
    demands[0].any_bucket_blocks = 6;
    auto plan = PlanTieredDeviceEviction(store, constraints, demands, &arena);
    ASSERT_TRUE(plan.has_value());
    ASSERT_TRUE(plan->gds && plan->gds->tiered);

    // Verify rolled-back Host eviction observations for HC and HP did NOT leak into trace_!
    for (const auto& obs : plan->gds->tiered->trace) {
        if (obs.tier == CacheTier::kHost) {
            EXPECT_NE(obs.hash, chain_hc.Hash());
            EXPECT_NE(obs.hash, chain_hp.Hash());
        }
    }
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
    // Both HC and HP must remain completely intact on Host after rollback!
    EXPECT_TRUE(store.RecoveryDependencies().At(chain_hc.Hash()).Available());
    EXPECT_TRUE(store.RecoveryDependencies().At(chain_hp.Hash()).Available());
    EXPECT_TRUE(CacheCoordinatorTestAccess::BoundaryTreeMismatches(cache).empty());

    // Now test rollbackHostState() followed immediately by a second fundHost() on the SAME consumer:
    // Segment 0 asks for 6 Host rows (exceeds the 5 evictable Host blocks -> pops HC, promotes HP into
    // promoted_host_, pops HP, fails, and rolls back). Segment 1 (prefix = false) then asks for 2 Host
    // rows -> must pop HC cleanly (NOT a stale promoted HP while HC is live!) and leave HP intact!
    ASSERT_TRUE(store.GdsRanker()->SyncAndSnapshot());
    const std::vector<std::uint32_t> groups{0, 0, 0, 0, 0, 0, 0, 0};
    const std::vector<std::int32_t> buckets{0, 0, 0, 0, 0, 0, 0, 0};
    const std::vector<std::size_t> segment_ends{6, 8};
    auto host_alloc =
        PlanTieredHostAllocation(store, groups, buckets, segment_ends, /*allow_logical_loss=*/true, /*prefix=*/false);
    ASSERT_TRUE(host_alloc.plan);
    EXPECT_EQ(host_alloc.accepted_segments, 1u);
    EXPECT_FALSE(host_alloc.accepted[0]);
    EXPECT_TRUE(host_alloc.accepted[6]);
    EXPECT_TRUE(host_alloc.accepted[7]);
    // Only HC should be lost and observed in trace_; HP must NOT be evicted or present in trace_!
    EXPECT_EQ(host_alloc.plan->losses.size(), 1u);
    EXPECT_EQ(host_alloc.plan->losses[0], chain_hc.Hash());
    for (const auto& obs : host_alloc.plan->trace) {
        EXPECT_NE(obs.hash, chain_hp.Hash());
    }
}

TEST(GdsAsyncRankerTest, MirrorStateRecyclesAndCompactsErasedBoundaryNodes) {
    const auto specs = HybridSpecs();
    BlockPool device{2500, {1, 1}};
    auto cache = MakeCoordinator(specs, kPage, device, false, nullptr, nullptr, nullptr, false, false, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}));
    auto& store = CacheCoordinatorTestAccess::Store(cache);

    auto evict_chain = [&](const TestChain& c) {
        if (const auto loc = store.LocationOf(device, 1, CacheKey{.group_id = 1, .content_hash = c.Hash()})) {
            ASSERT_TRUE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *loc));
        }
        for (auto it = c.hashes.rbegin(); it != c.hashes.rend(); ++it) {
            if (const auto loc =
                    store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{*it}})) {
                ASSERT_TRUE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 0, *loc));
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
    auto snap1 = store.GdsRanker()->SyncAndSnapshot();
    ASSERT_TRUE(snap1);
    EXPECT_EQ(snap1->total_boundary_nodes, 0u);
    EXPECT_LT(snap1->bnode_table_size, 64u);

    // Phase 2: Transient spike of 650 concurrent 2-page chains (1,300 live boundaries > compaction threshold 1,024),
    // followed by evicting all except 1 chain. Compaction must shrink bnode_table_size back down!
    std::vector<TestChain> spike;
    spike.reserve(650);
    for (int i = 0; i < 650; ++i) {
        spike.push_back(TestChain::Make(500000 + i * 100, 2));
        PublishChain(cache, spike.back());
    }
    auto snap_peak = store.GdsRanker()->SyncAndSnapshot();
    ASSERT_TRUE(snap_peak);
    EXPECT_EQ(snap_peak->total_boundary_nodes, 1300u);

    for (std::size_t i = 1; i < spike.size(); ++i) {
        evict_chain(spike[i]);
    }
    auto snap_after = store.GdsRanker()->SyncAndSnapshot();
    ASSERT_TRUE(snap_after);
    EXPECT_EQ(snap_after->total_boundary_nodes, 2u);
    EXPECT_LT(snap_after->bnode_table_size, 64u);
    EXPECT_EQ(snap_after->total_checkpoints, 1u);
}

TEST(GdsAsyncRankerTest, SlidingWindowGroupRouteAvailabilityAndHostUsage) {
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
    ASSERT_TRUE(swa_dev_p3.has_value());
    ASSERT_TRUE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *swa_dev_p3));

    auto snap_a = store.GdsRanker()->SyncAndSnapshot();
    ASSERT_TRUE(snap_a);
    const auto meta_a = snap_a->ckpt_meta.find(chain.Hash());
    ASSERT_NE(meta_a, snap_a->ckpt_meta.end());
    EXPECT_FALSE(meta_a->second.device_ready);
    EXPECT_TRUE(meta_a->second.available);
    // Checkpoint must be ranked in host_ranked, and page 3 must NOT be misclassified as host_unused!
    const bool in_host_ranked = std::any_of(snap_a->host_ranked.begin(), snap_a->host_ranked.end(),
                                            [&](const GdsRankedUnit& u) { return u.hash == chain.Hash(); });
    EXPECT_TRUE(in_host_ranked);
    const bool p3_marked_unused = std::any_of(
        snap_a->host_unused.begin(), snap_a->host_unused.end(), [&](const GdsRankSnapshot::HostUnusedEntry& e) {
            return e.hash == ContentHash{chain.hashes[3]} && e.group_id == GdsRankSnapshot::kAllGroups;
        });
    EXPECT_FALSE(p3_marked_unused);

    // Case B: Now also evict the SWA block (group 1) at page 3 from Host -> route is completely broken!
    ASSERT_TRUE(CacheCoordinatorTestAccess::EvictHostCachedBlock(
        cache, CacheKey{.group_id = 1, .content_hash = ContentHash{chain.hashes[3]}}));
    auto snap_b = store.GdsRanker()->SyncAndSnapshot();
    ASSERT_TRUE(snap_b);
    const auto meta_b = snap_b->ckpt_meta.find(chain.Hash());
    ASSERT_NE(meta_b, snap_b->ckpt_meta.end());
    EXPECT_FALSE(meta_b->second.device_ready);
    EXPECT_FALSE(meta_b->second.available);
    const bool in_host_ranked_b = std::any_of(snap_b->host_ranked.begin(), snap_b->host_ranked.end(),
                                              [&](const GdsRankedUnit& u) { return u.hash == chain.Hash(); });
    EXPECT_FALSE(in_host_ranked_b);
}

TEST(GdsAsyncRankerTest, VisitGdsHostCleaningCandidatesSkipsCheckpointEvictedInSameRound) {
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
        ASSERT_TRUE(st.has_value());
        ASSERT_TRUE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *st));
        for (auto it = c.hashes.rbegin(); it != c.hashes.rend(); ++it) {
            const auto kv = store.LocationOf(device, 0, CacheKey{.group_id = 0, .content_hash = ContentHash{*it}});
            ASSERT_TRUE(kv.has_value());
            ASSERT_TRUE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 0, *kv));
        }
    }
    auto snap = store.GdsRanker()->SyncAndSnapshot();
    ASSERT_TRUE(snap);
    ASSERT_EQ(snap->cleaning_ranked.size(), 2u);

    // Pin the planning round to the snapshot where BOTH c1 and c2 are in cleaning_ranked.
    const auto round_guard = store.BeginGdsPlanningRound();

    // Evict ONLY c1's Host State block (leaving c1's Host KV blocks intact so c1's BoundaryTree::Node
    // remains alive while c1 is removed from CheckpointTree and RecoveryIndex!).
    ASSERT_TRUE(
        CacheCoordinatorTestAccess::EvictHostCachedBlock(cache, CacheKey{.group_id = 1, .content_hash = c1.Hash()}));
    ASSERT_NE(store.Boundaries().Find(c1.Hash()), nullptr);
    ASSERT_FALSE(store.Checkpoints().Contains(c1.Hash()));

    // VisitGdsHostCleaningCandidates must skip c1 without throwing std::out_of_range and yield c2.
    std::vector<ContentHash> visited;
    EXPECT_NO_THROW(VisitGdsHostCleaningCandidates(store, [&](HostCleaningCandidate cand) {
        visited.push_back(cand.hash);
        return true;
    }));
    ASSERT_EQ(visited.size(), 1u);
    EXPECT_EQ(visited[0], c2.Hash());
}

TEST(GdsAsyncRankerTest, ParentDevicePagesWriteBackAfterChildMovedToHostInEarlierPlan) {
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
        ASSERT_TRUE(store.GdsRanker()->SyncAndSnapshot());
        std::pmr::monotonic_buffer_resource arena;
        AdmissionCandidateConstraints constraints{&arena};
        auto demands = EmptyBlockDemands(store);
        demands[0].any_bucket_blocks = 2;
        auto plan = PlanTieredDeviceEviction(store, constraints, demands, &arena);
        ASSERT_TRUE(plan.has_value()) << "step=" << step;
        ASSERT_TRUE(plan->gds && plan->gds->tiered);
        EXPECT_EQ(plan->gds->tiered->stats.fallback_blocks, 0u) << "step=" << step;
        EXPECT_TRUE(plan->gds->tiered->losses.empty()) << "step=" << step;
        if (step == 2) {
            EXPECT_EQ(plan->gds->tiered->host_copies.size(), 2u);
        }
        total_host_copies += plan->gds->tiered->host_copies.size();
        CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
        auto newly_freed = DrainEmptyBlocks(device);
        for (auto& b : newly_freed) held_dev.push_back(std::move(b));
    }

    // All 3 of P's blocks (State + pages 0, 1) must have been written back to Host across plans 2-3,
    // with both P and C still 100% recoverable and BoundaryTree consistent.
    EXPECT_EQ(total_host_copies, 3u);
    EXPECT_TRUE(store.RecoveryDependencies().At(chain_p.Hash()).Available());
    EXPECT_TRUE(store.RecoveryDependencies().At(chain_c.Hash()).Available());
    EXPECT_TRUE(CacheCoordinatorTestAccess::BoundaryTreeMismatches(cache).empty());
}

TEST(GdsAsyncRankerTest, SlidingWindowSinkBlockRouteAvailabilityAndHostUsage) {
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
    ASSERT_TRUE(swa_dev_sink.has_value());
    ASSERT_TRUE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 1, *swa_dev_sink));

    auto snap_a = store.GdsRanker()->SyncAndSnapshot();
    ASSERT_TRUE(snap_a);
    const auto meta_a = snap_a->ckpt_meta.find(chain.Hash());
    ASSERT_NE(meta_a, snap_a->ckpt_meta.end());
    EXPECT_FALSE(meta_a->second.device_ready);
    EXPECT_TRUE(meta_a->second.available);
    const bool in_host_ranked_a = std::any_of(snap_a->host_ranked.begin(), snap_a->host_ranked.end(),
                                              [&](const GdsRankedUnit& u) { return u.hash == chain.Hash(); });
    EXPECT_TRUE(in_host_ranked_a);
    const bool sink_marked_unused = std::any_of(
        snap_a->host_unused.begin(), snap_a->host_unused.end(), [&](const GdsRankSnapshot::HostUnusedEntry& e) {
            return e.hash == ContentHash{chain.hashes[0]} && e.group_id == GdsRankSnapshot::kAllGroups;
        });
    EXPECT_FALSE(sink_marked_unused);

    // Case B: Now also evict the SWA sink block (group 1, page 0) from Host -> swa_sink_last_missing_ram must
    // mark the route unavailable and omit the checkpoint from host_ranked!
    ASSERT_TRUE(CacheCoordinatorTestAccess::EvictHostCachedBlock(
        cache, CacheKey{.group_id = 1, .content_hash = ContentHash{chain.hashes[0]}}));
    auto snap_b = store.GdsRanker()->SyncAndSnapshot();
    ASSERT_TRUE(snap_b);
    const auto meta_b = snap_b->ckpt_meta.find(chain.Hash());
    ASSERT_NE(meta_b, snap_b->ckpt_meta.end());
    EXPECT_FALSE(meta_b->second.device_ready);
    EXPECT_FALSE(meta_b->second.available);
    const bool in_host_ranked_b = std::any_of(snap_b->host_ranked.begin(), snap_b->host_ranked.end(),
                                              [&](const GdsRankedUnit& u) { return u.hash == chain.Hash(); });
    EXPECT_FALSE(in_host_ranked_b);
}

}  // namespace
}  // namespace tokenspeed::test
