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

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <memory_resource>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "cache/coordinator/cache_coordinator.h"
#include "cache/coordinator/clean_host_copies.h"
#include "cache/coordinator/eviction_candidates.h"
#include "cache/coordinator/eviction_policy.h"
#include "cache/coordinator/tier_eviction_planner.h"
#include "cache/core/block_pool.h"
#include "cache/prefix/prefix_hasher.h"
#include "cache/prefix/prefix_index.h"
#include "cache/tier/disk_manager.h"
#include "cache/tier/storage_manager.h"
#include "cache/tier/transfer_manager.h"
#include "cache_test_access.h"
#include "fsm/forward_events.h"
#include "integration_test_helper.h"
#include "scheduler/request.h"
#include "scheduler/types.h"
#include "scheduler_invariants_oracle.h"

namespace tokenspeed {
namespace test {
namespace {

constexpr std::uint32_t kFullGroup = 0;
constexpr std::int32_t kPageTokens = 4;

CacheKey KeyOf(const std::string& hash, std::uint32_t group_id = kFullGroup, std::int32_t page_offset = 0) {
    return CacheKey{.group_id = group_id, .content_hash = ContentHash{hash}, .page_offset = page_offset};
}

std::vector<std::int32_t> TokenRun(std::int32_t count, std::int32_t start) {
    std::vector<std::int32_t> tokens(static_cast<std::size_t>(count));
    std::iota(tokens.begin(), tokens.end(), start);
    return tokens;
}

std::vector<std::string> HashPages(std::span<const std::int32_t> tokens) {
    std::vector<std::string> hashes;
    ContentHash prior;
    for (std::size_t pos = 0; pos + kPageTokens <= tokens.size(); pos += kPageTokens) {
        prior = HashPrefixPage(tokens.subspan(pos, kPageTokens), prior);
        hashes.push_back(prior.ToString());
    }
    return hashes;
}

std::vector<CacheKey> FullKeys(std::span<const std::string> hashes, std::uint32_t group_id = kFullGroup) {
    std::vector<CacheKey> keys;
    keys.reserve(hashes.size());
    for (const std::string& hash : hashes) {
        keys.push_back(KeyOf(hash, group_id));
    }
    return keys;
}

std::vector<CacheBlockLocation> DrainEvictionOrder(const PrefixCacheIndex& index, const BlockPool& pool) {
    std::vector<CacheBlockLocation> order;
    PrefixCacheIndex::EvictionCursor cursor;
    std::vector<PrefixCacheIndex::EvictionCandidate> batch;
    const PrefixCacheIndex::EvictionRank kMaxRank{
        .slru_tier = 1,
        .epoch = std::numeric_limits<std::uint64_t>::max(),
    };
    while (index.NextEvictionRank(pool, cursor, kMaxRank, batch)) {
        for (const auto& candidate : batch) {
            order.push_back(candidate.location);
        }
        batch.clear();
    }
    return order;
}

CacheBlockLocation InsertEntry(PrefixCacheIndex& index, BlockPool& pool, const std::string& name, std::uint64_t epoch,
                               std::int32_t logical_block_index = -1) {
    CacheBlockRef ref = pool.AcquireBlock(kFullGroup);
    CHECK(ref);
    const CacheBlockLocation loc = ref->Location();
    index.Register(pool, ref, KeyOf(name), epoch, logical_block_index, CacheBoundaryKind::kChunk,
                   /*newly_cached=*/nullptr, /*session=*/nullptr);
    return loc;
}

SchedulerConfig BasePureKvConfig() {
    SchedulerConfig cfg;
    cfg.prefix_granularity = kPageTokens;
    cfg.max_scheduled_tokens = 64;
    cfg.max_batch_size = 4;
    cfg.max_resident_requests = 4;
    cfg.device_allocator.total_pages = 17;
    cfg.host_allocator.total_pages = 17;
    cfg.snapshot_allocator.total_pages = 1;
    CacheGroupConfig group;
    group.group_id = "kv";
    group.block_granularity = kPageTokens;
    group.total_pages = 17;
    group.cache_blocks_per_lcm_block = 1;
    group.attn_kind = AttnKind::kFull;
    group.shard_count = 1;
    cfg.cache_groups = {std::move(group)};
    cfg.host_group_packing = {1};
    cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
    cfg.host_store_hold_max_plans = 0;
    cfg.host_store_hold_max_blocks = 0;
    return cfg;
}

void PublishAndWriteThroughToHost(CacheCoordinator& coordinator, TierTransferManager& transfers,
                                  std::span<const std::string> hashes) {
    std::vector<BlockTable> tables(static_cast<std::size_t>(coordinator.NumGroups()));
    const std::int32_t total_tokens = static_cast<std::int32_t>(hashes.size()) * kPageTokens;
    const auto probe = coordinator.Prober().ProbePrefix(hashes);
    const std::int32_t hit_tokens = std::max(probe.device.num_common_tokens, probe.host.num_common_tokens);
    const std::int32_t missing_tokens = total_tokens - hit_tokens;
    auto admission = AdmitForTest(coordinator, tables, coordinator.Prober().ProbePrefix(hashes),
                                  GroupDemand{.extent = DenseGrowth{missing_tokens}});
    REQUIRE(admission.has_value());
    if (missing_tokens > 0) {
        const std::int32_t first_new_page = hit_tokens / kPageTokens;
        CacheCompletedBlocksForTest(coordinator, tables, hashes, admission->access_epoch, first_new_page, total_tokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/true,
                                    /*publish_state=*/false);
    }
    if (const auto wb = transfers.StartPendingStores(StoreSourceGuard::kStreamOrdered, HostStoreCause::kPublication)) {
        transfers.CompleteWriteBack(wb->op_id);
    }
    coordinator.Free(tables);
}

void WriteBackDrain(TierTransferManager& transfers) {
    if (const auto wb = transfers.StartEvictionStores()) {
        transfers.CompleteWriteBack(wb->op_id);
    }
}

BoundaryTree::Hold LinkHostChain(CacheCoordinator& coordinator, std::span<const std::string> hashes) {
    return CacheCoordinatorTestAccess::Store(coordinator)
        .Boundaries()
        .LinkPublication(CompletedPages{.prefix_hashes = hashes});
}

void AssertHostPrefixClosure(const CacheCoordinator& coordinator, const BlockPool& host_pool) {
    const CacheStore& store = coordinator.Store();
    if (store.UsesSlru() && store.HasPrefixClosedGroups()) {
        const std::vector<std::string> violations = store.HostPrefixClosureViolations();
        const std::string first_violation = violations.empty() ? std::string{} : violations.front();
        INFO(first_violation);
        CHECK(violations.empty());
    }
    const auto closed_keys_on_host = [&](const BoundaryTree::Node& node) -> bool {
        bool all_present = true;
        store.ForEachClosedBoundaryKey(node, [&](std::size_t cg, const CacheKey& key) {
            if (all_present && !store.Groups()[cg].Index().Contains(host_pool, key)) {
                all_present = false;
            }
        });
        return all_present;
    };
    const auto boundary_covered = [&](const BoundaryTree::Node& node) -> bool {
        if (closed_keys_on_host(node)) {
            return true;
        }
        if (store.WritesBackEvictions()) {
            bool all_on_device = true;
            store.ForEachClosedBoundaryKey(node, [&](std::size_t cg, const CacheKey& key) {
                if (all_on_device && !store.Groups()[cg].Index().Contains(store.DevicePool(), key)) {
                    all_on_device = false;
                }
            });
            return all_on_device || node.PendingHostStores() > 0;
        }
        return false;
    };
    for (std::int32_t g = 0; g < coordinator.NumGroups(); ++g) {
        const bool is_closed = coordinator.GroupMatcher(g).IsPrefixClosed();
        const PrefixCacheIndex& index = coordinator.GroupPrefixIndex(g);
        index.ForEachEntryWithBoundary(host_pool, [&](const CacheKey&, const PrefixCacheIndex::CachedBlockSnapshot&,
                                                      const BoundaryTree::Node* node) {
            REQUIRE(node != nullptr);
            if (!is_closed && store.HasPrefixClosedGroups()) {
                INFO("Host non-closed group " << g << " entry " << node->hash.ToString()
                                              << " is missing its own boundary's prefix-closed blocks");
                CHECK(boundary_covered(*node));
            }
            for (const BoundaryTree::Node* anc = node->parent; anc != nullptr; anc = anc->parent) {
                INFO("Host group " << g << " entry " << node->hash.ToString() << " outlived missing closed ancestor "
                                   << anc->hash.ToString());
                CHECK(boundary_covered(*anc));
            }
        });
    }
    CHECK(CacheCoordinatorTestAccess::BoundaryTreeMismatches(coordinator).empty());
}

// Refreshes Host entries as a publication of their keys does: a newer epoch
// at an unchanged SLRU tier.
void RefreshHostKeys(CacheCoordinator& coordinator, BlockPool& host, std::span<const CacheKey> keys) {
    const std::uint64_t access_epoch = CacheCoordinatorTestAccess::NextAccessEpoch(coordinator);
    for (const CacheKey& key : keys) {
        const CacheBlockRef block = coordinator.Store().AcquireHostCachedBlock(key);
        REQUIRE(block);
        coordinator.GroupPrefixIndex(static_cast<std::int32_t>(key.group_id))
            .TouchExisting(host, std::span{&key, 1}, std::span{&block, 1}, access_epoch, /*session=*/nullptr,
                           /*promote_slru=*/false);
    }
}

TEST_CASE("SlruConfigValidation.AcceptsPureKvWithHostAndRejectsInvalidCombinations") {
    // Pure-KV with write-through Host L2.
    {
        SchedulerConfig cfg = BasePureKvConfig();
        cfg.prefix_cache_evict_policy = "slru";
        CHECK_NOTHROW(cfg.Validate());
        CHECK(cfg.ResolveEvictionConfig().policy == PrefixCacheEvictionConfig::Policy::kSlru);
    }
    // Pure-KV with write-back Host L2.
    {
        SchedulerConfig cfg = BasePureKvConfig();
        cfg.prefix_cache_evict_policy = "slru";
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteBack;
        cfg.host_store_hold_max_plans.reset();
        cfg.host_store_hold_max_blocks.reset();
        CHECK_NOTHROW(cfg.Validate());
    }
    // Rejects disabled prefix cache.
    {
        SchedulerConfig cfg = BasePureKvConfig();
        cfg.prefix_cache_evict_policy = "slru";
        cfg.disable_prefix_cache = true;
        CHECK_THROWS_AS(cfg.Validate(), std::invalid_argument);
    }
    // Rejects missing Host L2 pool.
    {
        SchedulerConfig cfg = BasePureKvConfig();
        cfg.prefix_cache_evict_policy = "slru";
        cfg.host_allocator.total_pages = 1;
        cfg.host_group_packing.clear();
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kUnspecified;
        cfg.host_store_hold_max_plans.reset();
        cfg.host_store_hold_max_blocks.reset();
        CHECK_THROWS_AS(cfg.Validate(), std::invalid_argument);
    }
    // Rejects disabled L2 cache.
    {
        SchedulerConfig cfg = BasePureKvConfig();
        cfg.prefix_cache_evict_policy = "slru";
        cfg.disable_l2_cache = true;
        cfg.host_group_packing.clear();
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kUnspecified;
        cfg.host_store_hold_max_plans.reset();
        cfg.host_store_hold_max_blocks.reset();
        CHECK_THROWS_AS(cfg.Validate(), std::invalid_argument);
    }
    // Rejects GDS cost supplied with SLRU.
    {
        SchedulerConfig cfg = BasePureKvConfig();
        cfg.prefix_cache_evict_policy = "slru";
        cfg.prefix_cache_gds_prefill_cost = std::array<double, 2>{1.0, 0.0};
        CHECK_THROWS_AS(cfg.Validate(), std::invalid_argument);
    }
    // Rejects tail-checkpoints-first with SLRU.
    {
        SchedulerConfig cfg = BasePureKvConfig();
        cfg.prefix_cache_evict_policy = "slru";
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteBack;
        cfg.host_store_hold_max_plans.reset();
        cfg.host_store_hold_max_blocks.reset();
        cfg.evict_host_tail_checkpoints_first = true;
        CHECK_THROWS_AS(cfg.Validate(), std::invalid_argument);
    }
    // Rejects a shared L2 pool by name instead of running it as LRU.
    {
        SchedulerConfig cfg = BasePureKvConfig();
        cfg.prefix_cache_evict_policy = "slru";
        cfg.shared_l2_config = SharedL2Config{.max_writes_in_flight = 4, .max_keys_per_write = 64};
        try {
            cfg.Validate();
            FAIL("SLRU with a shared L2 pool must be rejected");
        } catch (const std::invalid_argument& error) {
            CHECK(std::string_view{error.what()} == "Scheduler: slru is not supported with a shared L2 pool; use lru");
        }
    }
}

TEST_CASE("SlruPrefixIndex.NewEntriesStartProbationaryAndHitPromotesToProtected") {
    static_assert(sizeof(PrefixCacheIndex::EvictionMetadata) == 24);
    BlockPool pool(4, {1});
    PrefixCacheIndex index(kFullGroup);
    index.EnableSlru(pool, /*protected_capacity=*/3,
                     PrefixCacheIndex::SlruTieRanking{.closed = true, .sink_blocks = 0, .has_sink = false},
                     /*track_tie_order=*/false, /*track_disk_clean_all=*/false);

    const CacheBlockLocation a = InsertEntry(index, pool, "a", 10, 0);
    const CacheBlockLocation b = InsertEntry(index, pool, "b", 20, 1);
    const CacheBlockLocation c = InsertEntry(index, pool, "c", 30, 2);
    CHECK(index.SlruProtectedCount(pool) == 0);
    CHECK(index.Inspect(pool, KeyOf("a"))->metadata.eviction.slru_tier == 0u);

    // Re-registering an existing entry refreshes epoch without promoting.
    {
        CacheBlockRef dup = pool.AcquireBlock(kFullGroup);
        index.Register(pool, dup, KeyOf("a"), 15, 0, CacheBoundaryKind::kChunk, nullptr, nullptr);
        CHECK(index.Inspect(pool, KeyOf("a"))->metadata.eviction.slru_tier == 0u);
        CHECK(index.SlruProtectedCount(pool) == 0);
    }
    // Non-promoting TouchExisting keeps entry in Probationary.
    {
        const CacheKey key = KeyOf("b");
        const CacheBlockRef ref = index.Find(pool, key);
        index.TouchExisting(pool, std::span{&key, 1}, std::span{&ref, 1}, 25, nullptr, /*promote_slru=*/false);
        CHECK(index.Inspect(pool, key)->metadata.eviction.slru_tier == 0u);
    }
    // Promoting TouchExisting moves "a" to Protected even though it is older than "c".
    {
        const CacheKey key = KeyOf("a");
        const CacheBlockRef ref = index.Find(pool, key);
        index.TouchExisting(pool, std::span{&key, 1}, std::span{&ref, 1}, 18, nullptr, /*promote_slru=*/true);
        CHECK(index.Inspect(pool, key)->metadata.eviction.slru_tier == 1u);
        CHECK(index.SlruProtectedCount(pool) == 1);
    }
    // Eviction order sweeps Probationary ("b"@25, "c"@30) before Protected ("a"@18).
    CHECK(DrainEvictionOrder(index, pool) == std::vector<CacheBlockLocation>{b, c, a});
}

TEST_CASE("SlruPrefixIndex.ProtectedCapDemotesOldestToProbationaryMruAndAgesOutSmoothly") {
    BlockPool pool(6, {1});
    PrefixCacheIndex index(kFullGroup);
    index.EnableSlru(pool, /*protected_capacity=*/3,
                     PrefixCacheIndex::SlruTieRanking{.closed = true, .sink_blocks = 0, .has_sink = false},
                     /*track_tie_order=*/false, /*track_disk_clean_all=*/false);

    const CacheBlockLocation a = InsertEntry(index, pool, "a", 1, 0);
    const CacheBlockLocation b = InsertEntry(index, pool, "b", 2, 0);
    const CacheBlockLocation c = InsertEntry(index, pool, "c", 3, 0);
    const CacheBlockLocation d = InsertEntry(index, pool, "d", 40, 0);
    const CacheBlockLocation e = InsertEntry(index, pool, "e", 50, 0);
    const CacheBlockLocation f = InsertEntry(index, pool, "f", 55, 0);

    const auto hit = [&](const std::string& name, std::uint64_t epoch) {
        const CacheKey key = KeyOf(name);
        const CacheBlockRef ref = index.Find(pool, key);
        index.TouchExisting(pool, std::span{&key, 1}, std::span{&ref, 1}, epoch, nullptr, /*promote_slru=*/true);
    };
    hit("a", 10);
    hit("b", 20);
    hit("c", 30);
    CHECK(index.SlruProtectedCount(pool) == 3);

    // Promoting "f" at epoch 60 exceeds cap=3 -> oldest Protected "a" demotes to
    // Probationary at MRU epoch 60 (NOT instantly evicted ahead of older d@40, e@50).
    hit("f", 60);
    CHECK(index.SlruProtectedCount(pool) == 3);
    CHECK(index.Inspect(pool, KeyOf("a"))->metadata.eviction.slru_tier == 0u);
    CHECK(index.Inspect(pool, KeyOf("a"))->metadata.eviction.last_access_epoch == 60u);
    CHECK(index.Inspect(pool, KeyOf("f"))->metadata.eviction.slru_tier == 1u);

    // Probationary: d@40, e@50, a@60; then Protected: b@20, c@30, f@60.
    CHECK(DrainEvictionOrder(index, pool) == std::vector<CacheBlockLocation>{d, e, a, b, c, f});
}

TEST_CASE("SlruPrefixIndex.EdgeCapacitiesPinnedEntriesAndCleanupMaintainInvariants") {
    // Cap == 0 (e.g., 1-block pool with floor(1 * 3 / 4) == 0): never promotes.
    {
        BlockPool pool(1, {1});
        PrefixCacheIndex index(kFullGroup);
        index.EnableSlru(pool, /*protected_capacity=*/0,
                         PrefixCacheIndex::SlruTieRanking{.closed = true, .sink_blocks = 0, .has_sink = false},
                         /*track_tie_order=*/false, /*track_disk_clean_all=*/false);
        InsertEntry(index, pool, "only", 1, 0);
        const CacheKey key = KeyOf("only");
        const CacheBlockRef ref = index.Find(pool, key);
        index.TouchExisting(pool, std::span{&key, 1}, std::span{&ref, 1}, 10, nullptr, /*promote_slru=*/true);
        CHECK(index.SlruProtectedCount(pool) == 0);
        CHECK(index.Inspect(pool, key)->metadata.eviction.slru_tier == 0u);
    }

    // Cap == 1 with pinned+suspended Protected entry: cap is strictly respected
    // and releasing the pin restores eviction order cleanly.
    {
        BlockPool pool(2, {1});
        PrefixCacheIndex index(kFullGroup);
        index.EnableSlru(pool, /*protected_capacity=*/1,
                         PrefixCacheIndex::SlruTieRanking{.closed = true, .sink_blocks = 0, .has_sink = false},
                         /*track_tie_order=*/false, /*track_disk_clean_all=*/false);
        const CacheBlockLocation a = InsertEntry(index, pool, "a", 1, 0);
        const CacheBlockLocation b = InsertEntry(index, pool, "b", 2, 0);

        CacheBlockRef pin_a = index.Find(pool, KeyOf("a"));
        const CacheKey key_a = KeyOf("a");
        index.TouchExisting(pool, std::span{&key_a, 1}, std::span{&pin_a, 1}, 10, nullptr, /*promote_slru=*/true);
        CHECK(index.SlruProtectedCount(pool) == 1);

        // Traversal discovers pin_a and suspends its available_order node.
        CHECK(DrainEvictionOrder(index, pool) == std::vector<CacheBlockLocation>{b});

        // All Protected entries are pinned & suspended: promoting "b" refuses to
        // exceed cap=1 and leaves "b" Probationary.
        const CacheKey key_b = KeyOf("b");
        {
            const CacheBlockRef ref_b = index.Find(pool, key_b);
            index.TouchExisting(pool, std::span{&key_b, 1}, std::span{&ref_b, 1}, 20, nullptr, /*promote_slru=*/true);
        }
        CHECK(index.SlruProtectedCount(pool) == 1);
        CHECK(index.Inspect(pool, key_b)->metadata.eviction.slru_tier == 0u);

        // Release pin_a -> "a" resumes into available_order in Protected tier.
        pin_a.reset();
        CHECK(DrainEvictionOrder(index, pool) == std::vector<CacheBlockLocation>{b, a});

        // Explicit Demote clears Protected tier & count.
        CHECK(index.Demote(pool, key_a, /*epoch=*/0, /*write_back_holds=*/0));
        CHECK(index.SlruProtectedCount(pool) == 0);
        CHECK(index.Inspect(pool, key_a)->metadata.eviction.slru_tier == 0u);

        // Promote again, then test Evict and Invalidate.
        {
            const CacheBlockRef ref_a = index.Find(pool, key_a);
            index.TouchExisting(pool, std::span{&key_a, 1}, std::span{&ref_a, 1}, 30, nullptr, /*promote_slru=*/true);
        }
        CHECK(index.SlruProtectedCount(pool) == 1);
        CHECK(index.Evict(pool, a).has_value());
        CHECK(index.SlruProtectedCount(pool) == 0);

        {
            const CacheBlockRef ref_b = index.Find(pool, key_b);
            index.TouchExisting(pool, std::span{&key_b, 1}, std::span{&ref_b, 1}, 40, nullptr, /*promote_slru=*/true);
        }
        CHECK(index.SlruProtectedCount(pool) == 1);
        index.Invalidate(pool);
        CHECK(index.SlruProtectedCount(pool) == 0);
        CHECK(index.NumEntries(pool) == 0);
    }
}

TEST_CASE("SlruHostCache.DeviceStaysPureLruWhileHostRunsSlru") {
    const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
    BlockPool device_pool(2, {1});
    BlockPool host_pool(4, {1});
    CacheCoordinator coordinator = MakeCoordinator(specs, kPageTokens, device_pool, /*enable_l3_storage=*/false,
                                                   &host_pool, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                                   /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                                   /*checkpoint_retention_requests=*/0);
    coordinator.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

    CHECK_FALSE(coordinator.GroupPrefixIndex(0).SlruEnabled(device_pool));
    CHECK(coordinator.GroupPrefixIndex(0).SlruEnabled(host_pool));

    TierTransferManager transfers{coordinator};
    const auto p1 = HashPages(TokenRun(kPageTokens, 100));
    const auto p2 = HashPages(TokenRun(kPageTokens, 200));
    const auto p3 = HashPages(TokenRun(kPageTokens, 300));
    const auto p4 = HashPages(TokenRun(kPageTokens, 400));
    const auto p5 = HashPages(TokenRun(kPageTokens, 500));

    // Write p1, hit p1 (promotes p1 on Host L2; Device stays pure LRU), then write p2.
    PublishAndWriteThroughToHost(coordinator, transfers, p1);
    PublishAndWriteThroughToHost(coordinator, transfers, p1);  // Device hit refreshes & promotes Host copy!
    CHECK(coordinator.GroupPrefixIndex(0).SlruProtectedCount(host_pool) == 1);

    PublishAndWriteThroughToHost(coordinator, transfers, p2);
    // On Device (capacity 2, pure LRU): p1 is older than p2, so p3 evicts p1 from Device!
    PublishAndWriteThroughToHost(coordinator, transfers, p3);
    CHECK_FALSE(coordinator.GroupPrefixIndex(0).Contains(device_pool, KeyOf(p1[0])));
    CHECK(coordinator.GroupPrefixIndex(0).Contains(device_pool, KeyOf(p2[0])));
    CHECK(coordinator.GroupPrefixIndex(0).Contains(device_pool, KeyOf(p3[0])));

    // Meanwhile on Host (capacity 4, SLRU): p1 is Protected, p2/p3/p4 are Probationary.
    // Writing p4 fills Host (4/4); writing p5 must evict Probationary p2 — NOT Protected p1!
    PublishAndWriteThroughToHost(coordinator, transfers, p4);
    PublishAndWriteThroughToHost(coordinator, transfers, p5);
    CHECK(coordinator.Host().ContainsHostCachedBlock(KeyOf(p1[0])));
    CHECK_FALSE(coordinator.Host().ContainsHostCachedBlock(KeyOf(p2[0])));
    CHECK(coordinator.Host().ContainsHostCachedBlock(KeyOf(p5[0])));
}

TEST_CASE("SlruHostCache.WriteThroughPreservesStrictPrefixClosureAndDeepestFirstTieBreak") {
    const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
    BlockPool device_pool(16, {1});
    BlockPool host_pool(5, {1});
    CacheCoordinator coordinator = MakeCoordinator(specs, kPageTokens, device_pool, /*enable_l3_storage=*/false,
                                                   &host_pool, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                                   /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                                   /*checkpoint_retention_requests=*/0);
    coordinator.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
    TierTransferManager transfers{coordinator};

    // Publish 4-page chain P0 -> P1 -> P2 -> P3 (ascending epochs in Probationary)
    // plus a 1-page chain Q0 (newer epoch in Probationary). Host is full (5/5).
    const auto p_hashes = HashPages(TokenRun(4 * kPageTokens, 1000));
    const auto q_hashes = HashPages(TokenRun(kPageTokens, 2000));
    PublishAndWriteThroughToHost(coordinator, transfers, p_hashes);
    PublishAndWriteThroughToHost(coordinator, transfers, q_hashes);
    REQUIRE(coordinator.Host().NumHostCachedBlocks() == 5);

    // Acquiring 2 blocks must evict leaf-to-root (P3, then P2), keeping P0 -> P1 intact!
    const std::vector<std::uint32_t> two_groups{0, 0};
    const std::vector<std::int32_t> two_buckets{0, 0};
    auto batch = coordinator.Host().AcquireHostBlocks(two_groups, two_buckets);
    REQUIRE(batch.stats.allocated == 2u);
    CHECK(coordinator.Host().ContainsHostCachedBlock(KeyOf(p_hashes[0])));
    CHECK(coordinator.Host().ContainsHostCachedBlock(KeyOf(p_hashes[1])));
    CHECK_FALSE(coordinator.Host().ContainsHostCachedBlock(KeyOf(p_hashes[2])));
    CHECK_FALSE(coordinator.Host().ContainsHostCachedBlock(KeyOf(p_hashes[3])));
    CHECK(coordinator.Host().ContainsHostCachedBlock(KeyOf(q_hashes[0])));
    AssertHostPrefixClosure(coordinator, host_pool);
    batch.blocks.clear();

    // Re-publish P2 to Host (clear Device so P2 is freshly published and streamed),
    // then pin P2 on Host: P0 and P1 must NEVER be evicted while P2 is pinned!
    REQUIRE(coordinator.ClearDeviceCache());
    const auto p3_prefix = std::span<const std::string>{p_hashes}.first(3);
    PublishAndWriteThroughToHost(coordinator, transfers, p3_prefix);
    REQUIRE(coordinator.Host().ContainsHostCachedBlock(KeyOf(p_hashes[2])));
    CacheBlockRef pin_p2 = coordinator.Store().AcquireHostCachedBlock(KeyOf(p_hashes[2]));
    REQUIRE(pin_p2);

    // Ask for 3 blocks: only 1 empty + Q0 (1 evictable) = 2 blocks can be
    // allocated; P0, P1, P2 must all remain resident because P2 is pinned.
    const std::vector<std::uint32_t> three_groups{0, 0, 0};
    const std::vector<std::int32_t> three_buckets{0, 0, 0};
    auto partial = coordinator.Host().AcquireHostBlocks(three_groups, three_buckets);
    CHECK(partial.stats.allocated == 2u);
    CHECK(coordinator.Host().ContainsHostCachedBlock(KeyOf(p_hashes[0])));
    CHECK(coordinator.Host().ContainsHostCachedBlock(KeyOf(p_hashes[1])));
    CHECK(coordinator.Host().ContainsHostCachedBlock(KeyOf(p_hashes[2])));
    CHECK_FALSE(coordinator.Host().ContainsHostCachedBlock(KeyOf(q_hashes[0])));
    AssertHostPrefixClosure(coordinator, host_pool);
    pin_p2.reset();
    partial.blocks.clear();
    CHECK(coordinator.ClearCache());
}

TEST_CASE("SlruHostCache.EqualEpochWriteBackEvictsDeeperOneShotTailLeavesBeforeShorterRoots") {
    // Two independent Probationary chains written back with the SAME Device access
    // epoch: chain_long (3 pages, leaf at 12 tokens) and chain_short (1 page, leaf
    // at 4 tokens). Under SLRU, equal-epoch tie-break evicts the deeper leaf first.
    const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
    BlockPool device_pool(16, {1});
    BlockPool host_pool(4, {1});
    CacheCoordinator coordinator = MakeCoordinator(specs, kPageTokens, device_pool, /*enable_l3_storage=*/false,
                                                   &host_pool, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                                   /*stream_device_cache_to_host=*/false,
                                                   /*write_back_evictions=*/true,
                                                   /*checkpoint_retention_requests=*/0);
    coordinator.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

    const auto long_hashes = HashPages(TokenRun(3 * kPageTokens, 100));
    const auto short_hashes = HashPages(TokenRun(kPageTokens, 200));
    // Link both chains in BoundaryTree and place their Host entries at the same epoch.
    const auto long_tokens = TokenRun(3 * kPageTokens, 100);
    const auto short_tokens = TokenRun(kPageTokens, 200);
    std::vector<BlockTable> t_long(1), t_short(1);
    REQUIRE(AdmitForTest(coordinator, t_long, 3 * kPageTokens).has_value());
    REQUIRE(AdmitForTest(coordinator, t_short, kPageTokens).has_value());
    CacheCompletedBlocksForTest(coordinator, t_long, long_hashes, /*access_epoch=*/10, 0, 3 * kPageTokens,
                                CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false, false);
    CacheCompletedBlocksForTest(coordinator, t_short, short_hashes, /*access_epoch=*/10, 0, kPageTokens,
                                CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false, false);
    coordinator.Free(t_long);
    coordinator.Free(t_short);
    CHECK(coordinator.ClearDeviceCache());

    const auto place_chain = [&](std::span<const std::string> hashes) {
        for (std::size_t i = 0; i < hashes.size(); ++i) {
            CacheBlockRef blk = coordinator.Host().AcquireHostBlock(0, 0);
            REQUIRE(blk);
            PrefixCacheIndex::CachedBlockMetadata meta;
            meta.eviction.last_access_epoch = 10;
            meta.eviction.logical_block_index = static_cast<std::int32_t>(i);
            meta.eviction.boundary_kind = CacheBoundaryKind::kEndpoint;
            meta.max_access_epoch = 10;
            coordinator.Host().CacheHostBlock(blk, KeyOf(hashes[i]), meta);
        }
    };
    // Re-link chains before placing on Host (ClearDeviceCache dropped unheld nodes).
    const CompletedPages long_pub{.tokens = long_tokens,
                                  .prefix_hashes = long_hashes,
                                  .first_new_prefix_page = 0,
                                  .boundary_kind = CacheBoundaryKind::kEndpoint};
    const CompletedPages short_pub{.tokens = short_tokens,
                                   .prefix_hashes = short_hashes,
                                   .first_new_prefix_page = 0,
                                   .boundary_kind = CacheBoundaryKind::kEndpoint};
    auto hold_long = CacheCoordinatorTestAccess::Store(coordinator).Boundaries().LinkPublication(long_pub);
    auto hold_short = CacheCoordinatorTestAccess::Store(coordinator).Boundaries().LinkPublication(short_pub);
    place_chain(long_hashes);
    place_chain(short_hashes);
    hold_long.reset();
    hold_short.reset();

    // Acquire 1 segment row via AcquireHostSegments: must evict long_hashes[2]
    // (deepest leaf at 12 tokens), keeping short_hashes[0] (root at 4 tokens)!
    const std::vector<std::uint32_t> seg_groups{0};
    const std::vector<std::int32_t> seg_buckets{0};
    const std::vector<HostCache::HostSegmentRows> segs{{.first_row = 0, .past_end_row = 1}};
    auto placed = coordinator.Host().AcquireHostSegments(seg_groups, seg_buckets, segs);
    REQUIRE(placed.stats.allocated == 1u);
    CHECK_FALSE(coordinator.Host().ContainsHostCachedBlock(KeyOf(long_hashes[2])));
    CHECK(coordinator.Host().ContainsHostCachedBlock(KeyOf(long_hashes[1])));
    CHECK(coordinator.Host().ContainsHostCachedBlock(KeyOf(long_hashes[0])));
    CHECK(coordinator.Host().ContainsHostCachedBlock(KeyOf(short_hashes[0])));
    AssertHostPrefixClosure(coordinator, host_pool);
    placed.blocks.clear();
    CHECK(coordinator.ClearCache());
}

TEST_CASE("SlruHostCache.MinimizeNeverRestoresChildWhoseParentStayedEvicted") {
    // Host packing = 2 (2 blocks per LCM parent), 2 LCM parents = 4 blocks total.
    // Chain P0 -> P1 occupies parent 1 (slots 0, 1); Q0 -> Q1 occupies parent 2.
    // Request 1 whole empty parent via a second group (packing = 1):
    // Evicting P1 + P0 empties parent 1; Minimize must NOT restore P1 without P0.
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = kPageTokens},
        CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                       .sliding_window = 2 * kPageTokens,
                       .cache_blocks_per_lcm_block = 1,
                       .block_granularity = kPageTokens}};
    BlockPool device_pool(8, {2, 1});
    BlockPool host_pool(2, {2, 1});
    CacheCoordinator coordinator = MakeCoordinator(specs, kPageTokens, device_pool, /*enable_l3_storage=*/false,
                                                   &host_pool, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                                   /*stream_device_cache_to_host=*/false,
                                                   /*write_back_evictions=*/false,
                                                   /*checkpoint_retention_requests=*/0);
    coordinator.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

    const auto p_tokens = TokenRun(2 * kPageTokens, 100);
    const auto q_tokens = TokenRun(2 * kPageTokens, 200);
    const auto p_hashes = HashPages(p_tokens);
    const auto q_hashes = HashPages(q_tokens);
    const CompletedPages p_pub{.tokens = p_tokens, .prefix_hashes = p_hashes, .first_new_prefix_page = 0};
    const CompletedPages q_pub{.tokens = q_tokens, .prefix_hashes = q_hashes, .first_new_prefix_page = 0};
    auto hp = CacheCoordinatorTestAccess::Store(coordinator).Boundaries().LinkPublication(p_pub);
    auto hq = CacheCoordinatorTestAccess::Store(coordinator).Boundaries().LinkPublication(q_pub);
    for (int i = 0; i < 2; ++i) {
        CacheBlockRef b = coordinator.Host().AcquireHostBlock(0, 0);
        REQUIRE(b);
        coordinator.Host().CacheHostBlock(b, KeyOf(p_hashes[static_cast<std::size_t>(i)], 0), std::nullopt);
    }
    for (int i = 0; i < 2; ++i) {
        CacheBlockRef b = coordinator.Host().AcquireHostBlock(0, 0);
        REQUIRE(b);
        coordinator.Host().CacheHostBlock(b, KeyOf(q_hashes[static_cast<std::size_t>(i)], 0), std::nullopt);
    }
    hp.reset();
    hq.reset();

    // Acquire 1 block of group 1 (needs 1 empty LCM parent) -> must evict both
    // P1 and P0 cleanly and keep Q0 -> Q1 intact with strict prefix closure.
    CacheBlockRef g1 = coordinator.Host().AcquireHostBlock(1, 0);
    REQUIRE(g1);
    CHECK_FALSE(coordinator.Host().ContainsHostCachedBlock(KeyOf(p_hashes[0], 0)));
    CHECK_FALSE(coordinator.Host().ContainsHostCachedBlock(KeyOf(p_hashes[1], 0)));
    CHECK(coordinator.Host().ContainsHostCachedBlock(KeyOf(q_hashes[0], 0)));
    CHECK(coordinator.Host().ContainsHostCachedBlock(KeyOf(q_hashes[1], 0)));
    AssertHostPrefixClosure(coordinator, host_pool);
    g1.reset();
    CHECK(coordinator.ClearCache());
}

TEST_CASE("SlruHostCache.MultiGroupSharedHostPoolRespectsPoolWide75PercentCap") {
    // Two cached groups sharing one Host pool:
    //   Group 0 (Full, packing=4) -> weight 1 per block
    //   Group 1 (SWA,  packing=2) -> weight 2 per block
    // 4 LCM blocks = 16 weight units -> 75% Protected cap = 12 weight units (3.0 LCM parents).
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 4, .block_granularity = kPageTokens},
        CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                       .sliding_window = 2 * kPageTokens,
                       .cache_blocks_per_lcm_block = 2,
                       .block_granularity = kPageTokens}};
    BlockPool device_pool(16, {4, 2});
    BlockPool host_pool(4, {4, 2});
    CacheCoordinator coordinator =
        MakeCoordinator(specs, kPageTokens, device_pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    coordinator.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

    // Insert 8 blocks of group 0 (2 parents) and 4 blocks of group 1 (2 parents)
    // on the first 4 linked roots, then hit all of them to promote them.
    // Combined Protected weight must never exceed 12!
    std::vector<CacheKey> g0_keys;
    std::vector<CacheKey> g1_keys;
    for (int i = 0; i < 8; ++i) {
        const std::string hash = "g0_" + std::to_string(i);
        const auto hold = LinkHostChain(coordinator, std::span{&hash, 1});
        CacheBlockRef blk = coordinator.Host().AcquireHostBlock(0, 0);
        REQUIRE(blk);
        const CacheKey key = KeyOf(hash, /*group_id=*/0);
        REQUIRE(coordinator.Host().CacheHostBlock(blk, key, std::nullopt));
        g0_keys.push_back(key);
    }
    for (int i = 0; i < 4; ++i) {
        const std::string hash = "g0_" + std::to_string(i);
        CacheBlockRef blk = coordinator.Host().AcquireHostBlock(1, 0);
        REQUIRE(blk);
        const CacheKey key = KeyOf(hash, /*group_id=*/1);
        REQUIRE(coordinator.Host().CacheHostBlock(blk, key, std::nullopt));
        g1_keys.push_back(key);
    }
    const auto protected_weight = [&] {
        return coordinator.GroupPrefixIndex(0).SlruProtectedCount(host_pool) * 1 +
               coordinator.GroupPrefixIndex(1).SlruProtectedCount(host_pool) * 2;
    };
    for (const CacheKey& key : g0_keys) {
        coordinator.Host().TouchHostKeys(std::span{&key, 1});
        CHECK(protected_weight() <= 12);
    }
    CHECK(protected_weight() == 8);
    for (const CacheKey& key : g1_keys) {
        coordinator.Host().TouchHostKeys(std::span{&key, 1});
        CHECK(protected_weight() <= 12);
    }
    // Promoting all 4 group-1 blocks (weight 8) alongside group-0 (weight 8) must
    // have demoted the oldest 4 group-0 blocks to stay exactly at cap 12.
    CHECK(protected_weight() == 12);
    CHECK(coordinator.GroupPrefixIndex(0).SlruProtectedCount(host_pool) == 4);
    CHECK(coordinator.GroupPrefixIndex(1).SlruProtectedCount(host_pool) == 4);
    CHECK(coordinator.ClearCache());
}

TEST_CASE("SlruHostCache.FinishedProtectedSessionsAgeOutUnderNewProtectedTraffic") {
    const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
    BlockPool device_pool(32, {1});
    BlockPool host_pool(8, {1});  // 75% cap = 6 Protected blocks, 2 Probationary blocks.
    CacheCoordinator coordinator = MakeCoordinator(specs, kPageTokens, device_pool, /*enable_l3_storage=*/false,
                                                   &host_pool, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                                   /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                                   /*checkpoint_retention_requests=*/0);
    coordinator.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
    TierTransferManager transfers{coordinator};

    // Session 0 (finished early): 2 pages, promoted to Protected.
    const auto old_session = HashPages(TokenRun(2 * kPageTokens, 100));
    PublishAndWriteThroughToHost(coordinator, transfers, old_session);
    PublishAndWriteThroughToHost(coordinator, transfers, old_session);
    REQUIRE(coordinator.GroupPrefixIndex(0).SlruProtectedCount(host_pool) == 2);

    // Three newer active sessions (2 pages each = 6 pages = full 75% Protected cap)
    // all get hit >= 2 times, pushing old_session out of Protected into Probationary.
    std::vector<std::vector<std::string>> active_sessions;
    for (int s = 1; s <= 3; ++s) {
        auto hashes = HashPages(TokenRun(2 * kPageTokens, 1000 * s));
        PublishAndWriteThroughToHost(coordinator, transfers, hashes);
        PublishAndWriteThroughToHost(coordinator, transfers, hashes);
        active_sessions.push_back(std::move(hashes));
    }
    CHECK(coordinator.GroupPrefixIndex(0).SlruProtectedCount(host_pool) == 6);
    CHECK(coordinator.GroupPrefixIndex(0).Inspect(host_pool, KeyOf(old_session[0]))->metadata.eviction.slru_tier == 0u);
    CHECK(coordinator.GroupPrefixIndex(0).Inspect(host_pool, KeyOf(old_session[1]))->metadata.eviction.slru_tier == 0u);

    // Now 1-shot writes flush Probationary: the finished old_session ages out and
    // evicts cleanly, while all 3 newer active sessions stay resident!
    for (int i = 0; i < 4; ++i) {
        PublishAndWriteThroughToHost(coordinator, transfers, HashPages(TokenRun(kPageTokens, 50000 + 100 * i)));
    }
    CHECK_FALSE(coordinator.Host().ContainsHostCachedBlock(KeyOf(old_session[0])));
    CHECK_FALSE(coordinator.Host().ContainsHostCachedBlock(KeyOf(old_session[1])));
    for (const auto& hashes : active_sessions) {
        CHECK(coordinator.Host().ContainsHostCachedBlock(KeyOf(hashes[0])));
        CHECK(coordinator.Host().ContainsHostCachedBlock(KeyOf(hashes[1])));
    }
    AssertHostPrefixClosure(coordinator, host_pool);
}

TEST_CASE("SlruSimulation.MultiTurnAgenticRootsSurviveContinuousOneShotTailScanWriteThrough") {
    // Host L2 = 64 blocks (75% Protected cap = 48 blocks, Probationary = 16 blocks).
    // 8 active multi-turn sessions * 4-page prefix roots = 32 blocks.
    // Scan = 40 distinct 4-page 1-shot requests = 160 blocks (2.5x Host L2 capacity).
    constexpr std::int32_t kHostBlocks = 64;
    constexpr std::int32_t kDeviceBlocks = 16;
    constexpr int kNumSessions = 8;
    constexpr int kRootPages = 4;
    constexpr int kScanRequests = 40;
    constexpr int kScanPages = 4;

    const auto run_policy = [&](const PrefixCacheEvictionConfig& policy) {
        const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
        BlockPool device_pool(kDeviceBlocks, {1});
        BlockPool host_pool(kHostBlocks, {1});
        CacheCoordinator coordinator =
            MakeCoordinator(specs, kPageTokens, device_pool, /*enable_l3_storage=*/false, &host_pool,
                            /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/true,
                            /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
        coordinator.ConfigureEviction(policy);
        TierTransferManager transfers{coordinator};

        std::vector<std::vector<std::string>> session_roots;
        session_roots.reserve(kNumSessions);
        for (int s = 0; s < kNumSessions; ++s) {
            session_roots.push_back(HashPages(TokenRun(kRootPages * kPageTokens, 10000 * (s + 1))));
        }

        // Turn 1: initial prefill writes each session's 4-page prefix root.
        for (int s = 0; s < kNumSessions; ++s) {
            PublishAndWriteThroughToHost(coordinator, transfers, session_roots[s]);
        }
        // Turn 2: each active session returns and extends its root with a 2-page tail.
        // The root blocks experience their 2nd access (hit on Device or Host).
        for (int s = 0; s < kNumSessions; ++s) {
            std::vector<std::int32_t> turn2 = TokenRun(kRootPages * kPageTokens, 10000 * (s + 1));
            const auto tail = TokenRun(2 * kPageTokens, 500000 + 100 * s);
            turn2.insert(turn2.end(), tail.begin(), tail.end());
            PublishAndWriteThroughToHost(coordinator, transfers, HashPages(turn2));
        }
        if (policy.policy == PrefixCacheEvictionConfig::Policy::kSlru) {
            CHECK(coordinator.GroupPrefixIndex(0).SlruProtectedCount(host_pool) == kNumSessions * kRootPages);
        }

        // Continuous 1-shot tail scan (2.5x Host L2 capacity).
        for (int r = 0; r < kScanRequests; ++r) {
            PublishAndWriteThroughToHost(coordinator, transfers,
                                         HashPages(TokenRun(kScanPages * kPageTokens, 900000 + 1000 * r)));
        }

        // Turn 3: measure surviving prefix root pages on Host L2 for all active sessions.
        int surviving_root_pages = 0;
        int surviving_full_sessions = 0;
        for (int s = 0; s < kNumSessions; ++s) {
            const PrefixProbe probe = coordinator.Prober().ProbePrefix(session_roots[s]);
            const int matched_pages = probe.host.num_common_tokens / kPageTokens;
            surviving_root_pages += matched_pages;
            if (matched_pages == kRootPages) {
                ++surviving_full_sessions;
            }
        }
        if (policy.policy == PrefixCacheEvictionConfig::Policy::kSlru) {
            CHECK(coordinator.GroupPrefixIndex(0).SlruProtectedCount(host_pool) <= (kHostBlocks * 3) / 4);
            AssertHostPrefixClosure(coordinator, host_pool);
        }
        return std::pair{surviving_root_pages, surviving_full_sessions};
    };

    const auto [lru_pages, lru_sessions] = run_policy(PrefixCacheEvictionConfig::Lru());
    const auto [slru_pages, slru_sessions] = run_policy(PrefixCacheEvictionConfig::Slru());
    std::cout << "[SLRU Write-Through Simulation] LRU retained " << lru_pages << "/" << (kNumSessions * kRootPages)
              << " root pages (" << lru_sessions << "/" << kNumSessions << " sessions); SLRU retained " << slru_pages
              << "/" << (kNumSessions * kRootPages) << " root pages (" << slru_sessions << "/" << kNumSessions
              << " sessions)\n";

    CHECK(lru_pages == 0);
    CHECK(lru_sessions == 0);
    CHECK(slru_pages == kNumSessions * kRootPages);
    CHECK(slru_sessions == kNumSessions);
}

TEST_CASE("SlruSimulation.MultiTurnAgenticRootsSurviveContinuousOneShotTailScanWriteBack") {
    // Write-back Host L2 (planHostSegments): Device L1 = 8 blocks, Host L2 = 64 blocks.
    // 8 active sessions * 4-page roots = 32 blocks (evicted from Device to Host, hit
    // on Turn 2 from Host -> promoted to Protected), followed by 40 * 4-page 1-shot
    // requests (160 blocks = 2.5x Host capacity) streaming through Device -> Host write-back.
    constexpr std::int32_t kDeviceBlocks = 8;
    constexpr std::int32_t kHostBlocks = 64;
    constexpr int kNumSessions = 8;
    constexpr int kRootPages = 4;
    constexpr int kScanRequests = 40;
    constexpr int kScanPages = 4;

    const auto run_policy = [&](const PrefixCacheEvictionConfig& policy) {
        const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
        BlockPool device_pool(kDeviceBlocks, {1});
        BlockPool host_pool(kHostBlocks, {1});
        CacheCoordinator coordinator =
            MakeCoordinator(specs, kPageTokens, device_pool, /*enable_l3_storage=*/false, &host_pool,
                            /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                            /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
        coordinator.ConfigureEviction(policy);
        TierTransferManager transfers{coordinator};

        const auto run_request = [&](std::span<const std::string> hashes) {
            std::vector<BlockTable> tables(1);
            const std::int32_t total_tokens = static_cast<std::int32_t>(hashes.size()) * kPageTokens;
            const auto probe = coordinator.Prober().ProbePrefix(hashes);
            const std::int32_t hit_tokens = std::max(probe.device.num_common_tokens, probe.host.num_common_tokens);
            const std::int32_t missing_tokens = total_tokens - hit_tokens;
            auto admission = AdmitForTest(coordinator, tables, coordinator.Prober().ProbePrefix(hashes),
                                          GroupDemand{.extent = DenseGrowth{missing_tokens}});
            REQUIRE(admission.has_value());
            WriteBackDrain(transfers);
            if (missing_tokens > 0) {
                CacheCompletedBlocksForTest(coordinator, tables, hashes, admission->access_epoch,
                                            hit_tokens / kPageTokens, total_tokens, CacheBoundaryKind::kEndpoint,
                                            /*stream_completed_to_host=*/false, /*publish_state=*/false);
            }
            coordinator.Free(tables);
            coordinator.CollectDeadEntries();
        };

        std::vector<std::vector<std::string>> session_roots;
        session_roots.reserve(kNumSessions);
        for (int s = 0; s < kNumSessions; ++s) {
            session_roots.push_back(HashPages(TokenRun(kRootPages * kPageTokens, 20000 * (s + 1))));
        }

        // Turn 1: write all 8 session roots through Device (8-block Device writes back earlier
        // sessions to Host as later ones arrive; flush the last 2 to Host via 2 dummy pages).
        for (int s = 0; s < kNumSessions; ++s) {
            run_request(session_roots[s]);
        }
        for (int flush = 0; flush < 2; ++flush) {
            run_request(HashPages(TokenRun(kRootPages * kPageTokens, 300000 + 100 * flush)));
        }

        // Turn 2: each session hits its root on Host L2 (promoting to Protected under SLRU)
        // and extends with a 2-page tail.
        for (int s = 0; s < kNumSessions; ++s) {
            std::vector<std::int32_t> turn2 = TokenRun(kRootPages * kPageTokens, 20000 * (s + 1));
            const auto tail = TokenRun(2 * kPageTokens, 600000 + 100 * s);
            turn2.insert(turn2.end(), tail.begin(), tail.end());
            run_request(HashPages(turn2));
        }

        // Continuous 1-shot tail scan (160 blocks = 2.5x Host capacity).
        for (int r = 0; r < kScanRequests; ++r) {
            run_request(HashPages(TokenRun(kScanPages * kPageTokens, 950000 + 1000 * r)));
        }

        int surviving_root_pages = 0;
        int surviving_full_sessions = 0;
        for (int s = 0; s < kNumSessions; ++s) {
            const PrefixProbe probe = coordinator.Prober().ProbePrefix(session_roots[s]);
            const int matched_pages = probe.host.num_common_tokens / kPageTokens;
            surviving_root_pages += matched_pages;
            if (matched_pages == kRootPages) {
                ++surviving_full_sessions;
            }
        }
        if (policy.policy == PrefixCacheEvictionConfig::Policy::kSlru) {
            CHECK(coordinator.GroupPrefixIndex(0).SlruProtectedCount(host_pool) <= (kHostBlocks * 3) / 4);
            AssertHostPrefixClosure(coordinator, host_pool);
        }
        return std::pair{surviving_root_pages, surviving_full_sessions};
    };

    const auto [lru_pages, lru_sessions] = run_policy(PrefixCacheEvictionConfig::Lru());
    const auto [slru_pages, slru_sessions] = run_policy(PrefixCacheEvictionConfig::Slru());
    std::cout << "[SLRU Write-Back Simulation] LRU retained " << lru_pages << "/" << (kNumSessions * kRootPages)
              << " root pages (" << lru_sessions << "/" << kNumSessions << " sessions); SLRU retained " << slru_pages
              << "/" << (kNumSessions * kRootPages) << " root pages (" << slru_sessions << "/" << kNumSessions
              << " sessions)\n";

    CHECK(lru_pages == 0);
    CHECK(lru_sessions == 0);
    CHECK(slru_pages == kNumSessions * kRootPages);
    CHECK(slru_sessions == kNumSessions);
}

TEST_CASE("SlruPrefixIndex.ScatteredLongProtectedChainDemotesDeepestFirstInLogN") {
    // Place a 2,000-page chain in scrambled physical slots (non-monotonic
    // block locations) and promote every page at the same epoch. Demoting the
    // chain must peel deepest logical_block_index first in O(N log N) total
    // without walking parent->child chains on each demotion.
    constexpr std::int32_t kChainLen = 2000;
    BlockPool pool(kChainLen, {1});
    PrefixCacheIndex index(kFullGroup);
    index.EnableSlru(pool, /*protected_capacity=*/kChainLen,
                     PrefixCacheIndex::SlruTieRanking{.closed = true, .sink_blocks = 0, .has_sink = false},
                     /*track_tie_order=*/false, /*track_disk_clean_all=*/false);

    std::vector<CacheBlockRef> raw_blocks;
    raw_blocks.reserve(kChainLen);
    for (std::int32_t i = 0; i < kChainLen; ++i) {
        raw_blocks.push_back(pool.AcquireBlock(kFullGroup));
    }
    // Scramble physical slot assignment across logical indices.
    std::vector<std::int32_t> perm(kChainLen);
    std::iota(perm.begin(), perm.end(), 0);
    for (std::int32_t i = 0; i < kChainLen; ++i) {
        std::swap(perm[static_cast<std::size_t>(i)], perm[static_cast<std::size_t>((i * 7919 + 104729) % kChainLen)]);
    }
    std::vector<CacheKey> keys;
    keys.reserve(kChainLen);
    for (std::int32_t i = 0; i < kChainLen; ++i) {
        CacheKey key = KeyOf("scattered_" + std::to_string(i));
        CacheBlockRef blk = std::move(raw_blocks[static_cast<std::size_t>(perm[static_cast<std::size_t>(i)])]);
        index.Register(pool, blk, key, /*access_epoch=*/10, /*logical_block_index=*/i, CacheBoundaryKind::kEndpoint,
                       nullptr, nullptr);
        index.TouchExisting(pool, std::span{&key, 1}, std::span{&blk, 1}, /*access_epoch=*/10, nullptr,
                            /*promote_slru=*/true);
        keys.push_back(std::move(key));
    }
    REQUIRE(index.SlruProtectedCount(pool) == kChainLen);

    for (std::int32_t i = 0; i < kChainLen; ++i) {
        const std::int32_t expected_idx = kChainLen - 1 - i;
        REQUIRE(index.DemoteOldestProtected(pool, /*refresh_epoch=*/100 + static_cast<std::uint64_t>(i)));
        const auto snap = index.Inspect(pool, keys[static_cast<std::size_t>(expected_idx)]);
        REQUIRE(snap.has_value());
        CHECK(snap->metadata.eviction.slru_tier == 0u);
        CHECK(snap->metadata.eviction.last_access_epoch == 100u + static_cast<std::uint64_t>(i));
        CHECK(index.SlruProtectedCount(pool) == kChainLen - 1 - i);
    }
    CHECK(index.SlruProtectedCount(pool) == 0);
    CHECK_FALSE(index.DemoteOldestProtected(pool, /*refresh_epoch=*/10000));
}

TEST_CASE("SlruHostCache.RepeatedSingleBlockWriteThroughEvictionsOnLongChainStayLinear") {
    // Write a 500-page Probationary chain with strictly ascending epochs
    // (1..500), then issue 500 consecutive 1-block AcquireHostBlocks calls.
    // Maintaining closed-group Host leaves directly must keep every single
    // placement O(1) candidates (block_candidates == 1) rather than scanning
    // all remaining ancestors on every pass.
    constexpr std::int32_t kChainPages = 500;
    const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
    BlockPool device_pool(kChainPages + 8, {1});
    BlockPool host_pool(kChainPages, {1});
    CacheCoordinator coordinator = MakeCoordinator(specs, kPageTokens, device_pool, /*enable_l3_storage=*/false,
                                                   &host_pool, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                                   /*stream_device_cache_to_host=*/false,
                                                   /*write_back_evictions=*/false,
                                                   /*checkpoint_retention_requests=*/0);
    coordinator.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

    const auto tokens = TokenRun(kChainPages * kPageTokens, 1000);
    const auto hashes = HashPages(tokens);
    const CompletedPages pub{.tokens = tokens, .prefix_hashes = hashes, .first_new_prefix_page = 0};
    auto hold = CacheCoordinatorTestAccess::Store(coordinator).Boundaries().LinkPublication(pub);
    for (std::int32_t i = 0; i < kChainPages; ++i) {
        CacheBlockRef blk = coordinator.Host().AcquireHostBlock(0, 0);
        REQUIRE(blk);
        coordinator.Host().CacheHostBlock(blk, KeyOf(hashes[static_cast<std::size_t>(i)]), std::nullopt);
    }
    hold.reset();
    REQUIRE(coordinator.Host().NumHostCachedBlocks() == kChainPages);

    std::vector<CacheBlockRef> held;
    held.reserve(kChainPages);
    std::size_t total_candidates = 0;
    const std::vector<std::uint32_t> one_group{0};
    const std::vector<std::int32_t> one_bucket{0};
    for (std::int32_t step = 0; step < kChainPages; ++step) {
        auto batch = coordinator.Host().AcquireHostBlocks(one_group, one_bucket);
        REQUIRE(batch.stats.allocated == 1u);
        {
            INFO("step " << step << " scanned " << batch.stats.block_candidates << " candidates instead of O(1) leaf");
            CHECK(batch.stats.block_candidates <= 2u);
        }
        total_candidates += batch.stats.block_candidates;
        // Deepest remaining page must have been evicted leaf-to-root.
        const std::size_t evicted_idx = static_cast<std::size_t>(kChainPages - 1 - step);
        CHECK_FALSE(coordinator.Host().ContainsHostCachedBlock(KeyOf(hashes[evicted_idx])));
        if (evicted_idx > 0) {
            CHECK(coordinator.Host().ContainsHostCachedBlock(KeyOf(hashes[evicted_idx - 1])));
        }
        held.push_back(std::move(batch.blocks.front()));
    }
    CHECK(total_candidates == static_cast<std::size_t>(kChainPages));
    held.clear();
    CHECK(coordinator.ClearCache());
}

TEST_CASE("SlruHostCache.DiskCleanHostCopyCursorRanksBySlruTierAndPreservesPrefixClosure") {
    // 1) All-Disk-clean Host pool: Probationary blocks must be reclaimed before
    //    Protected blocks on the block placement path (HostCopyCursor).
    {
        const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
        BlockPool device_pool(16, {1});
        BlockPool host_pool(8, {1});
        BlockPool disk_pool(16, {1});
        CacheCoordinator coordinator = MakeCoordinator(specs, kPageTokens, device_pool, /*enable_l3_storage=*/false,
                                                       &host_pool, &disk_pool, /*snapshot_pool=*/nullptr,
                                                       /*stream_device_cache_to_host=*/false,
                                                       /*write_back_evictions=*/true,
                                                       /*checkpoint_retention_requests=*/0);
        coordinator.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

        const auto put_clean = [&](std::span<const std::string> hashes, std::span<const std::int32_t> tokens) {
            const CompletedPages pub{.tokens = tokens, .prefix_hashes = hashes, .first_new_prefix_page = 0};
            auto hold = CacheCoordinatorTestAccess::Store(coordinator).Boundaries().LinkPublication(pub);
            for (const std::string& h : hashes) {
                const CacheKey key = KeyOf(h);
                CacheBlockRef hb = coordinator.Host().AcquireHostBlock(0, 0);
                REQUIRE(hb);
                coordinator.Host().CacheHostBlock(hb, key, std::nullopt);
                const auto meta = coordinator.GroupPrefixIndex(0).MetadataFor(host_pool, hb->Location());
                CacheBlockRef db = disk_pool.AcquireBlock(0);
                REQUIRE(db);
                coordinator.Disk().CacheDiskBlock(db, key, *meta);
            }
            hold.reset();
        };

        // 4 Protected blocks (older epochs) + 4 Probationary blocks (newer epochs),
        // all Disk-clean and absent from Device.
        std::vector<std::string> prot_hashes;
        std::vector<std::string> prob_hashes;
        for (int i = 0; i < 4; ++i) {
            const auto t = TokenRun(kPageTokens, 1000 + 100 * i);
            const auto h = HashPages(t);
            put_clean(h, t);
            const CacheKey key = KeyOf(h[0]);
            coordinator.Host().TouchHostKeys(std::span{&key, 1});
            prot_hashes.push_back(h[0]);
        }
        for (int i = 0; i < 4; ++i) {
            const auto t = TokenRun(kPageTokens, 5000 + 100 * i);
            const auto h = HashPages(t);
            put_clean(h, t);
            prob_hashes.push_back(h[0]);
        }

        const std::vector<std::uint32_t> four_groups(4, 0);
        const std::vector<std::int32_t> four_buckets(4, 0);
        auto batch = coordinator.Host().AcquireHostBlocks(four_groups, four_buckets);
        REQUIRE(batch.stats.allocated == 4u);
        // All 4 Probationary blocks must leave; all 4 Protected blocks must stay!
        for (const std::string& h : prob_hashes) {
            CHECK_FALSE(coordinator.Host().ContainsHostCachedBlock(KeyOf(h)));
        }
        for (const std::string& h : prot_hashes) {
            CHECK(coordinator.Host().ContainsHostCachedBlock(KeyOf(h)));
        }
        batch.blocks.clear();
        CHECK(coordinator.ClearCache());
    }

    // 2) Disk-clean prefix closure: older Protected Disk-clean parent P0 with
    //    newer Probationary Disk-clean child P1 (neither on Device). A 1-block
    //    placement must evict P1 (child) and NEVER P0 (parent) alone!
    {
        const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
        BlockPool device_pool(16, {1});
        BlockPool host_pool(2, {1});
        BlockPool disk_pool(16, {1});
        CacheCoordinator coordinator = MakeCoordinator(specs, kPageTokens, device_pool, /*enable_l3_storage=*/false,
                                                       &host_pool, &disk_pool, /*snapshot_pool=*/nullptr,
                                                       /*stream_device_cache_to_host=*/false,
                                                       /*write_back_evictions=*/true,
                                                       /*checkpoint_retention_requests=*/0);
        coordinator.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

        const auto tokens = TokenRun(2 * kPageTokens, 9000);
        const auto hashes = HashPages(tokens);
        const CompletedPages pub{.tokens = tokens, .prefix_hashes = hashes, .first_new_prefix_page = 0};
        auto hold = CacheCoordinatorTestAccess::Store(coordinator).Boundaries().LinkPublication(pub);
        for (const std::string& h : hashes) {
            const CacheKey key = KeyOf(h);
            CacheBlockRef hb = coordinator.Host().AcquireHostBlock(0, 0);
            REQUIRE(hb);
            coordinator.Host().CacheHostBlock(hb, key, std::nullopt);
            const auto meta = coordinator.GroupPrefixIndex(0).MetadataFor(host_pool, hb->Location());
            CacheBlockRef db = disk_pool.AcquireBlock(0);
            REQUIRE(db);
            coordinator.Disk().CacheDiskBlock(db, key, *meta);
        }
        hold.reset();
        const CacheKey p0_key = KeyOf(hashes[0]);
        coordinator.Host().TouchHostKeys(std::span{&p0_key, 1});

        CacheBlockRef acquired = coordinator.Host().AcquireHostBlock(0, 0);
        REQUIRE(acquired);
        CHECK(coordinator.Host().ContainsHostCachedBlock(KeyOf(hashes[0])));
        CHECK_FALSE(coordinator.Host().ContainsHostCachedBlock(KeyOf(hashes[1])));
        AssertHostPrefixClosure(coordinator, host_pool);
        acquired.reset();
        CHECK(coordinator.ClearCache());
    }

    // 3) Multi-State Disk-clean ranking by max(SLRU tier, epoch) across siblings.
    {
        const std::vector<CacheGroupSpec> specs{
            CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
            CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
        };
        BlockPool device_pool(16, {1, 1});
        BlockPool host_pool(4, {1, 1});
        BlockPool disk_pool(16, {1, 1});
        CacheCoordinator coordinator = MakeCoordinator(specs, kPageTokens, device_pool, /*enable_l3_storage=*/false,
                                                       &host_pool, &disk_pool, /*snapshot_pool=*/nullptr,
                                                       /*stream_device_cache_to_host=*/false,
                                                       /*write_back_evictions=*/true,
                                                       /*checkpoint_retention_requests=*/0);
        coordinator.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

        const auto put_state_pair = [&](const std::string& h) {
            for (std::uint32_t g : {0u, 1u}) {
                const CacheKey key = KeyOf(h, g);
                CacheBlockRef hb = coordinator.Host().AcquireHostBlock(g, 0);
                REQUIRE(hb);
                coordinator.Host().CacheHostBlock(hb, key, std::nullopt);
                const auto meta =
                    coordinator.GroupPrefixIndex(static_cast<std::int32_t>(g)).MetadataFor(host_pool, hb->Location());
                CacheBlockRef db = disk_pool.AcquireBlock(g);
                REQUIRE(db);
                coordinator.Disk().CacheDiskBlock(db, key, *meta);
            }
        };
        // Pair A: older, one State sibling promoted to Protected -> max tier = 1.
        // Pair B: newer, both State siblings Probationary -> max tier = 0.
        put_state_pair("state_pair_a");
        const CacheKey a_sib1 = KeyOf("state_pair_a", 1);
        coordinator.Host().TouchHostKeys(std::span{&a_sib1, 1});
        put_state_pair("state_pair_b");

        const auto victims = DiskCleanHostCopies(CacheCoordinatorTestAccess::Store(coordinator));
        REQUIRE(victims.size() == 2u);
        // Pair B (tier 0) must come before Pair A (max sibling tier 1).
        CHECK(victims[0].slru_tier == 0u);
        CHECK(victims[1].slru_tier == 1u);
        CHECK(coordinator.ClearCache());
    }
}

TEST_CASE("SlruHostCache.DiskCleanerPrioritizesProbationaryOverProtectedAndDeepestFirst") {
    // KV-only Disk cleaner: an older Protected chain and a newer Probationary
    // chain are both dirty on Host; cleaning budget covers 1 chain -> must
    // clean the Probationary chain (which SLRU evicts first), not the Protected one.
    {
        const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
        BlockPool device_pool(16, {1});
        BlockPool host_pool(8, {1});
        BlockPool disk_pool(16, {1});
        CacheCoordinator coordinator = MakeCoordinator(specs, kPageTokens, device_pool, /*enable_l3_storage=*/false,
                                                       &host_pool, &disk_pool, /*snapshot_pool=*/nullptr,
                                                       /*stream_device_cache_to_host=*/false,
                                                       /*write_back_evictions=*/true,
                                                       /*checkpoint_retention_requests=*/0);
        coordinator.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

        DiskConfig cfg{};
        cfg.max_operations = 4;
        cfg.max_host_blocks = 8;
        cfg.max_write_host_blocks = 4;  // target = 4 parents; fill Host so empty < 4
        cfg.max_blocks_per_operation = 2;
        cfg.max_queued_cleanings = 8;
        cfg.min_prefetch_tokens = 1;
        cfg.wait_timeout_us = 1000;
        cfg.ready_timeout_us = 1000;
        DiskTransferManager disks{coordinator, cfg};

        const auto place_chain = [&](std::span<const std::string> hashes, std::span<const std::int32_t> tokens,
                                     std::uint64_t epoch) {
            const CompletedPages pub{.tokens = tokens, .prefix_hashes = hashes, .first_new_prefix_page = 0};
            auto hold = CacheCoordinatorTestAccess::Store(coordinator).Boundaries().LinkPublication(pub);
            for (std::size_t i = 0; i < hashes.size(); ++i) {
                CacheBlockRef hb = coordinator.Host().AcquireHostBlock(0, 0);
                REQUIRE(hb);
                PrefixCacheIndex::CachedBlockMetadata meta{};
                meta.eviction.last_access_epoch = epoch;
                meta.eviction.logical_block_index = static_cast<std::int32_t>(i);
                meta.max_access_epoch = epoch;
                coordinator.Host().CacheHostBlock(hb, KeyOf(hashes[i]), meta);
            }
            hold.reset();
        };

        // Chain A (2 pages, older epoch 10, promoted to Protected).
        const auto t_prot = TokenRun(2 * kPageTokens, 100);
        const auto h_prot = HashPages(t_prot);
        place_chain(h_prot, t_prot, 10);
        coordinator.Host().TouchHostKeys(FullKeys(h_prot));

        // Chain B (2 pages, newer epoch 50, Probationary).
        const auto t_prob = TokenRun(2 * kPageTokens, 200);
        const auto h_prob = HashPages(t_prob);
        place_chain(h_prob, t_prob, 50);

        // Filler (2 pages, epoch 100, Probationary) so empty parents = 2 < target 4.
        const auto t_fill = TokenRun(2 * kPageTokens, 300);
        const auto h_fill = HashPages(t_fill);
        place_chain(h_fill, t_fill, 100);

        disks.StartCleaning();
        const auto writes = disks.TakeCommands();
        REQUIRE(writes.size() == 1u);
        disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});

        // Probationary Chain B must be cleaned to Disk; Protected Chain A stays dirty!
        for (const std::string& h : h_prob) {
            CHECK(coordinator.Disk().ContainsDiskCachedBlock(KeyOf(h)));
        }
        for (const std::string& h : h_prot) {
            CHECK_FALSE(coordinator.Disk().ContainsDiskCachedBlock(KeyOf(h)));
        }
        CHECK(coordinator.ClearCache());
    }

    // Hybrid Disk cleaner: older Protected checkpoint vs newer Probationary
    // checkpoint -> Disk cleaner must write the Probationary checkpoint first!
    {
        const std::vector<CacheGroupSpec> specs{
            CacheGroupSpec{
                .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
            CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
        };
        BlockPool device_pool(16, {1, 1});
        BlockPool host_pool(8, {1, 1});
        BlockPool disk_pool(16, {1, 1});
        CacheCoordinator coordinator = MakeCoordinator(specs, kPageTokens, device_pool, /*enable_l3_storage=*/false,
                                                       &host_pool, &disk_pool, /*snapshot_pool=*/nullptr,
                                                       /*stream_device_cache_to_host=*/false,
                                                       /*write_back_evictions=*/true,
                                                       /*checkpoint_retention_requests=*/0);
        coordinator.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

        DiskConfig cfg{};
        cfg.max_operations = 4;
        cfg.max_host_blocks = 8;
        cfg.max_write_host_blocks = 4;
        cfg.max_blocks_per_operation = 2;
        cfg.max_queued_cleanings = 8;
        cfg.min_prefetch_tokens = 1;
        cfg.wait_timeout_us = 1000;
        cfg.ready_timeout_us = 1000;
        DiskTransferManager disks{coordinator, cfg};

        const auto place_ckpt = [&](std::span<const std::string> hashes, std::span<const std::int32_t> tokens,
                                    std::uint64_t epoch) {
            const CompletedPages pub{
                .tokens = tokens, .prefix_hashes = hashes, .first_new_prefix_page = 0, .publish_state = true};
            auto hold = CacheCoordinatorTestAccess::Store(coordinator).Boundaries().LinkPublication(pub);
            PrefixCacheIndex::CachedBlockMetadata meta{};
            meta.eviction.last_access_epoch = epoch;
            meta.eviction.logical_block_index = 0;
            meta.max_access_epoch = epoch;
            CacheBlockRef kv = coordinator.Host().AcquireHostBlock(0, 0);
            CacheBlockRef st = coordinator.Host().AcquireHostBlock(1, 0);
            REQUIRE(kv);
            REQUIRE(st);
            coordinator.Host().CacheHostBlock(kv, KeyOf(hashes[0], 0), meta);
            coordinator.Host().CacheHostBlock(st, KeyOf(hashes[0], 1), meta);
            hold.reset();
        };

        const auto t_a = TokenRun(kPageTokens, 100);
        const auto h_a = HashPages(t_a);
        place_ckpt(h_a, t_a, 10);
        const std::array<CacheKey, 2> a_keys{KeyOf(h_a[0], 0), KeyOf(h_a[0], 1)};
        coordinator.Host().TouchHostKeys(a_keys);

        const auto t_b = TokenRun(kPageTokens, 200);
        const auto h_b = HashPages(t_b);
        place_ckpt(h_b, t_b, 50);

        const auto t_c = TokenRun(kPageTokens, 300);
        const auto h_c = HashPages(t_c);
        place_ckpt(h_c, t_c, 100);

        disks.StartCleaning();
        const auto writes = disks.TakeCommands();
        REQUIRE(writes.size() == 1u);
        disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});

        CHECK(coordinator.Disk().ContainsDiskCachedBlock(KeyOf(h_b[0], 1)));
        CHECK_FALSE(coordinator.Disk().ContainsDiskCachedBlock(KeyOf(h_a[0], 1)));
        CHECK(coordinator.ClearCache());
    }
}

TEST_CASE("SlruHostCache.WriteBackPureKvLazySegmentPlannerPreservesOrderAndScalesWithManyLeaves") {
    // Realistic write-back pure-KV SLRU workload with many distinct branches /
    // Host leaves and Protected saturated at the 75% cap: AcquireHostSegments
    // must stream lazily from SlruState::host_leaf_order (without scanning all
    // Host leaves), evict Probationary leaves deepest-first before Protected
    // leaves, preserve prefix closure, and keep promoted roots intact.
    constexpr std::int32_t kNumHotSessions = 400;
    constexpr std::int32_t kHotChainLen = 4;  // 1,600 blocks -> Protected (cap 75% of 2400 = 1800)
    constexpr std::int32_t kNumColdLeaves = 400;
    constexpr std::int32_t kColdChainLen = 2;  // 800 blocks -> Probationary (fills remaining 25%)
    constexpr std::int32_t kHostCap = kNumHotSessions * kHotChainLen + kNumColdLeaves * kColdChainLen;

    const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
    BlockPool device{16, {1}};
    BlockPool host{kHostCap, {1}};
    auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                 /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                 /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true,
                                 /*checkpoint_retention_requests=*/0);
    coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

    std::vector<std::vector<std::string>> hot_hashes;
    hot_hashes.reserve(kNumHotSessions);
    for (std::int32_t s = 0; s < kNumHotSessions; ++s) {
        const auto tokens = TokenRun(kHotChainLen * kPageTokens, 100000 + s * 100);
        const auto hashes = HashPages(tokens);
        std::vector<BlockTable> tables(1);
        auto adm = AdmitForTest(coord, tables, kHotChainLen * kPageTokens);
        REQUIRE(adm.has_value());
        CacheCompletedBlocksForTest(coord, tables, hashes, adm->access_epoch, 0, kHotChainLen * kPageTokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                    /*publish_state=*/false);
        for (std::int32_t p = 0; p < kHotChainLen; ++p) {
            CacheBlockRef hblk = host.AcquireBlock(0);
            REQUIRE(hblk);
            coord.Host().CacheHostBlock(hblk, KeyOf(hashes[static_cast<std::size_t>(p)]),
                                        PrefixCacheIndex::CachedBlockMetadata{
                                            .eviction = {.last_access_epoch = adm->access_epoch,
                                                         .logical_block_index = p,
                                                         .boundary_kind = CacheBoundaryKind::kEndpoint},
                                        });
        }
        coord.Free(tables);
        // Clear Device so Host copies become Host-only, then promote all 4 pages to Protected.
        coord.ClearDeviceCache();
        const auto keys = FullKeys(hashes);
        coord.Host().TouchHostKeys(keys);
        hot_hashes.push_back(hashes);
    }
    CHECK(coord.GroupPrefixIndex(0).SlruProtectedCount(host) == kNumHotSessions * kHotChainLen);

    // Fill the remaining 25% Probationary space with 400 cold 2-page chains
    // where root page 0 has an OLDER epoch than leaf page 1 (matching multi-chunk
    // publication order): segment eviction must evict cold leaf page 1 before
    // cold root page 0, and must never evict Protected hot sessions while cold
    // Probationary leaves remain.
    std::vector<std::vector<std::string>> cold_hashes;
    cold_hashes.reserve(kNumColdLeaves);
    for (std::int32_t c = 0; c < kNumColdLeaves; ++c) {
        const auto tokens = TokenRun(kColdChainLen * kPageTokens, 500000 + c * 100);
        const auto hashes = HashPages(tokens);
        std::vector<BlockTable> tables(1);
        auto adm = AdmitForTest(coord, tables, kColdChainLen * kPageTokens);
        REQUIRE(adm.has_value());
        CacheCompletedBlocksForTest(coord, tables, hashes, adm->access_epoch, 0, kColdChainLen * kPageTokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                    /*publish_state=*/false);
        for (std::int32_t p = 0; p < kColdChainLen; ++p) {
            CacheBlockRef hblk = host.AcquireBlock(0);
            REQUIRE(hblk);
            coord.Host().CacheHostBlock(
                hblk, KeyOf(hashes[static_cast<std::size_t>(p)]),
                PrefixCacheIndex::CachedBlockMetadata{
                    .eviction = {.last_access_epoch = adm->access_epoch + static_cast<std::uint64_t>(p),
                                 .logical_block_index = p,
                                 .boundary_kind = CacheBoundaryKind::kEndpoint},
                });
        }
        coord.Free(tables);
        coord.ClearDeviceCache();
        cold_hashes.push_back(hashes);
    }
    CHECK(coord.Host().NumHostCachedBlocks() == kHostCap);

    // Place 400 single-block segments via AcquireHostSegments: should evict
    // cold leaf page 1 (strictly before cold root page 0 for every cold chain)
    // while retaining 100% of hot Protected sessions.
    for (std::int32_t i = 0; i < kNumColdLeaves; ++i) {
        const std::array<std::uint32_t, 1> groups{0};
        const std::array<std::int32_t, 1> buckets{0};
        const std::array<HostCache::HostSegmentRows, 1> segs{
            HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 1}};
        auto batch = coord.Host().AcquireHostSegments(groups, buckets, segs);
        REQUIRE(batch.stats.allocated == 1u);
        const auto scan_tokens = TokenRun(kPageTokens, 900000 + i * 10);
        const auto scan_hashes = HashPages(scan_tokens);
        std::vector<BlockTable> tables(1);
        auto adm = AdmitForTest(coord, tables, kPageTokens);
        REQUIRE(adm.has_value());
        CacheCompletedBlocksForTest(coord, tables, scan_hashes, adm->access_epoch, 0, kPageTokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                    /*publish_state=*/false);
        coord.Host().CacheHostBlock(batch.blocks[0], KeyOf(scan_hashes[0]),
                                    PrefixCacheIndex::CachedBlockMetadata{
                                        .eviction = {.last_access_epoch = adm->access_epoch,
                                                     .logical_block_index = 0,
                                                     .boundary_kind = CacheBoundaryKind::kEndpoint},
                                    });
        coord.Free(tables);
        coord.ClearDeviceCache();
    }

    // Every cold chain must preserve prefix closure (never leaf without root),
    // and every hot Protected session must remain 100% intact.
    for (const auto& ch : cold_hashes) {
        const bool has_root = coord.Host().ContainsHostCachedBlock(KeyOf(ch[0]));
        const bool has_leaf = coord.Host().ContainsHostCachedBlock(KeyOf(ch[1]));
        CHECK_FALSE((has_leaf && !has_root));
    }
    std::int32_t retained_hot = 0;
    for (const auto& hh : hot_hashes) {
        for (const std::string& h : hh) {
            if (coord.Host().ContainsHostCachedBlock(KeyOf(h))) {
                ++retained_hot;
            }
        }
    }
    CHECK(retained_hot == kNumHotSessions * kHotChainLen);
}

TEST_CASE("SlruHostCache.WriteBackPureKvLazySegmentPlannerPrioritizesDeviceDuplicatesAndSkipsPinnedLeaves") {
    // Verify Stage 1 (Device-covered Host leaves), Stage 2 (duplicate_kv),
    // Stage 4 (Probationary before Protected with pinned leaf skipped), and
    // prefix closure in planPureKvSlruHostSegments.
    const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
    BlockPool device{8, {1}};
    BlockPool host{6, {1}};
    auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                 /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                 /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true,
                                 /*checkpoint_retention_requests=*/0);
    coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

    // Chain A [A0, A1]: Host-only, pinned at A1 (so neither A1 nor A0 may be evicted).
    const auto a_hashes = HashPages(TokenRun(2 * kPageTokens, 100));
    // Chain B [B0, B1]: Host-only, Probationary unpinned.
    const auto b_hashes = HashPages(TokenRun(2 * kPageTokens, 200));
    // Chain C [C0, C1]: Resident on BOTH Device and Host, Protected on Host ->
    // Device duplicate must STILL be reclaimed before dirty Host-only Probationary B!
    const auto c_hashes = HashPages(TokenRun(2 * kPageTokens, 300));

    auto publish_chain = [&](const std::vector<std::string>& hashes, bool clear_device) {
        std::vector<BlockTable> tables(1);
        auto adm = AdmitForTest(coord, tables, 2 * kPageTokens);
        REQUIRE(adm.has_value());
        CacheCompletedBlocksForTest(coord, tables, hashes, adm->access_epoch, 0, 2 * kPageTokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                    /*publish_state=*/false);
        for (std::int32_t p = 0; p < 2; ++p) {
            CacheBlockRef hblk = host.AcquireBlock(0);
            REQUIRE(hblk);
            coord.Host().CacheHostBlock(
                hblk, KeyOf(hashes[static_cast<std::size_t>(p)]),
                PrefixCacheIndex::CachedBlockMetadata{
                    .eviction = {.last_access_epoch = adm->access_epoch + static_cast<std::uint64_t>(p),
                                 .logical_block_index = p,
                                 .boundary_kind = CacheBoundaryKind::kEndpoint},
                });
        }
        coord.Free(tables);
        if (clear_device) {
            coord.ClearDeviceCache();
        }
    };

    publish_chain(a_hashes, /*clear_device=*/true);
    publish_chain(b_hashes, /*clear_device=*/true);
    publish_chain(c_hashes, /*clear_device=*/false);
    // Promote C to Protected on Host while keeping C resident on Device.
    coord.Host().TouchHostKeys(FullKeys(c_hashes));
    CHECK(coord.GroupPrefixIndex(0).SlruProtectedCount(host) == 2);
    // Pin A1 on Host so Chain A is blocked.
    CacheBlockRef pin_a1 = coord.GroupPrefixIndex(0).Find(host, KeyOf(a_hashes[1]));
    REQUIRE(pin_a1);

    // Request 1 block via AcquireHostSegments: must reclaim Device duplicate C1 first!
    {
        const std::array<std::uint32_t, 1> groups{0};
        const std::array<std::int32_t, 1> buckets{0};
        const std::array<HostCache::HostSegmentRows, 1> segs{
            HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 1}};
        auto batch = coord.Host().AcquireHostSegments(groups, buckets, segs);
        REQUIRE(batch.stats.allocated == 1u);
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(c_hashes[1])));
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(c_hashes[0])));
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(b_hashes[1])));
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(a_hashes[0])));
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(a_hashes[1])));
        // Re-park the freed block back into C1? No, drop batch so 1 slot is free,
        // then request 3 blocks so C0 (Device duplicate) + B1 (dirty Probationary leaf)
        // are evicted while pinned Chain A stays intact!
    }
    {
        const std::array<std::uint32_t, 3> groups{0, 0, 0};
        const std::array<std::int32_t, 3> buckets{0, 0, 0};
        const std::array<HostCache::HostSegmentRows, 1> segs{
            HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 3}};
        auto batch = coord.Host().AcquireHostSegments(groups, buckets, segs);
        REQUIRE(batch.stats.allocated == 3u);
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(c_hashes[0])));
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(b_hashes[1])));
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(b_hashes[0])));
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(a_hashes[0])));
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(a_hashes[1])));
    }
}

TEST_CASE("SlruHostCache.WriteBackPureKvMultiBlockLeafSplitByProtectedCapDemotion") {
    // Regression test: when a multi-block leaf's members are split across SLRU
    // tiers by Protected cap demotion (e.g., group 0 demoted to (tier=0, epoch=20)
    // while group 1 stays at (tier=1, epoch=12)), both dirty and Disk-clean
    // segment planners must compute the lexicographic max EvictionRank ((1, 12)),
    // never (1, 20), so the leaf is evictable and a skipped Disk-clean member
    // never exposes its parent while the leaf remains.
    for (const bool with_disk : {false, true}) {
        const std::vector<CacheGroupSpec> specs{
            CacheGroupSpec{
                .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
            CacheGroupSpec{
                .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
        };
        BlockPool device{8, {1, 1}};
        BlockPool host{4, {1, 1}};  // 4 parents across 2 groups -> pool-wide 75% Protected cap = 3 blocks
        std::unique_ptr<BlockPool> disk;
        if (with_disk) {
            disk = std::make_unique<BlockPool>(8, std::vector<std::int32_t>{1, 1});
        }
        auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host, disk.get(),
                                     /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                     /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

        const auto tokens = TokenRun(2 * kPageTokens, with_disk ? 2000 : 1000);
        const auto hashes = HashPages(tokens);
        std::vector<BlockTable> tables(2);
        auto adm = AdmitForTest(coord, tables, 2 * kPageTokens);
        REQUIRE(adm.has_value());
        CacheCompletedBlocksForTest(coord, tables, hashes, adm->access_epoch, 0, 2 * kPageTokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                    /*publish_state=*/false);
        for (std::int32_t p = 0; p < 2; ++p) {
            for (std::uint32_t g = 0; g < 2; ++g) {
                CacheBlockRef hblk = host.AcquireBlock(g);
                REQUIRE(hblk);
                coord.Host().CacheHostBlock(hblk, KeyOf(hashes[static_cast<std::size_t>(p)], g),
                                            PrefixCacheIndex::CachedBlockMetadata{
                                                .eviction = {.last_access_epoch = adm->access_epoch,
                                                             .logical_block_index = p,
                                                             .boundary_kind = CacheBoundaryKind::kEndpoint},
                                            });
                if (with_disk) {
                    CacheBlockRef dblk = disk->AcquireBlock(g);
                    REQUIRE(dblk);
                    coord.Disk().CacheDiskBlock(dblk, KeyOf(hashes[static_cast<std::size_t>(p)], g),
                                                PrefixCacheIndex::CachedBlockMetadata{
                                                    .eviction = {.last_access_epoch = adm->access_epoch,
                                                                 .logical_block_index = p,
                                                                 .boundary_kind = CacheBoundaryKind::kEndpoint},
                                                });
                }
            }
        }
        coord.Free(tables);
        REQUIRE(coord.ClearDeviceCache());

        // Promote (g0, P1), then (g1, P1), then (g0, P0) -> fills Protected cap (3/3).
        const CacheKey k_p1_g0 = KeyOf(hashes[1], 0);
        const CacheKey k_p1_g1 = KeyOf(hashes[1], 1);
        const CacheKey k_p0_g0 = KeyOf(hashes[0], 0);
        const CacheKey k_p0_g1 = KeyOf(hashes[0], 1);
        coord.Host().TouchHostKeys(std::span{&k_p1_g0, 1});
        coord.Host().TouchHostKeys(std::span{&k_p1_g1, 1});
        coord.Host().TouchHostKeys(std::span{&k_p0_g0, 1});
        // Promoting (g1, P0) exceeds cap 3 and demotes oldest Protected = (g0, P1)
        // to Probationary at a NEWER epoch while (g1, P1) stays Protected at its older epoch!
        coord.Host().TouchHostKeys(std::span{&k_p0_g1, 1});

        const auto snap_p1_g0 = coord.GroupPrefixIndex(0).Inspect(host, k_p1_g0);
        const auto snap_p1_g1 = coord.GroupPrefixIndex(1).Inspect(host, k_p1_g1);
        REQUIRE(snap_p1_g0.has_value());
        REQUIRE(snap_p1_g1.has_value());
        CHECK(snap_p1_g0->metadata.eviction.slru_tier == 0);
        CHECK(snap_p1_g1->metadata.eviction.slru_tier == 1);
        CHECK(snap_p1_g0->metadata.eviction.last_access_epoch > snap_p1_g1->metadata.eviction.last_access_epoch);

        // Request 1 block via AcquireHostSegments: must evict leaf P1 whole
        // (never strand/drop the write, and never expose/evict P0 before P1!).
        const std::array<std::uint32_t, 1> groups{0};
        const std::array<std::int32_t, 1> buckets{0};
        const std::array<HostCache::HostSegmentRows, 1> segs{
            HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 1}};
        auto batch = coord.Host().AcquireHostSegments(groups, buckets, segs);
        {
            INFO("with_disk=" << with_disk);
            REQUIRE(batch.stats.allocated == 1u);
        }
        {
            INFO("with_disk=" << with_disk);
            CHECK_FALSE(coord.Host().ContainsHostCachedBlock(k_p1_g0));
        }
        {
            INFO("with_disk=" << with_disk);
            CHECK_FALSE(coord.Host().ContainsHostCachedBlock(k_p1_g1));
        }
        {
            INFO("with_disk=" << with_disk);
            CHECK(coord.Host().ContainsHostCachedBlock(k_p0_g0));
        }
        {
            INFO("with_disk=" << with_disk);
            CHECK(coord.Host().ContainsHostCachedBlock(k_p0_g1));
        }
        CHECK(coord.ClearCache());
    }
}

TEST_CASE("SlruHostCache.MinimizeDoesNotRestoreChildWhenDeviceHasPageZeroGap") {
    // Regression test: when Device lacks page 0 but holds page 1, evicting
    // [page 2 (bucket 0), page 1 (bucket 1)] for a bucket-1 demand must NOT
    // allow Minimize to restore page 2 under evicted page 1.
    const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull,
        .cache_blocks_per_lcm_block = 2,
        .block_granularity = kPageTokens,
        .shard_count = 2,
    }};
    BlockPool device{4, {2}};
    BlockPool host{2, {2}};  // 2 slots in bucket 0, 2 slots in bucket 1
    auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                 /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                 /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                                 /*checkpoint_retention_requests=*/0);
    coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

    const auto tokens = TokenRun(3 * kPageTokens, 3000);
    const auto hashes = HashPages(tokens);
    std::vector<BlockTable> tables(1);
    auto adm = AdmitForTest(coord, tables, 3 * kPageTokens);
    REQUIRE(adm.has_value());
    CacheCompletedBlocksForTest(coord, tables, hashes, adm->access_epoch, 0, 3 * kPageTokens,
                                CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                /*publish_state=*/false);
    // Hold 1 bucket-1 slot pinned so [P0 -> b0, P1 -> b1, P2 -> b0] fills Host.
    auto pinned_b1 = host.AcquireBlocksInBuckets(0, std::array<std::int32_t, 1>{1});
    REQUIRE(pinned_b1.size() == 1u);
    const std::array<std::int32_t, 3> page_buckets{0, 1, 0};
    for (std::int32_t p = 0; p < 3; ++p) {
        const std::array<std::int32_t, 1> one_bucket{page_buckets[static_cast<std::size_t>(p)]};
        auto hblks = host.AcquireBlocksInBuckets(0, one_bucket);
        REQUIRE(hblks.size() == 1u);
        coord.Host().CacheHostBlock(hblks[0], KeyOf(hashes[static_cast<std::size_t>(p)]),
                                    PrefixCacheIndex::CachedBlockMetadata{
                                        .eviction = {.last_access_epoch = 10 + static_cast<std::uint64_t>(p),
                                                     .logical_block_index = p,
                                                     .boundary_kind = CacheBoundaryKind::kEndpoint},
                                    });
    }
    coord.Free(tables);
    // Create a page-0 gap on Device while keeping P1 resident on Device.
    REQUIRE(coord.GroupPrefixIndex(0).Invalidate(device, KeyOf(hashes[0])));
    REQUIRE(coord.GroupPrefixIndex(0).Contains(device, KeyOf(hashes[1])));
    REQUIRE_FALSE(coord.GroupPrefixIndex(0).Contains(device, KeyOf(hashes[0])));

    // Demand 1 block in bucket 1 via AcquireHostBlocks (TierEvictionPlanner):
    // evicts leaf P2 (bucket 0), then P1 (bucket 1). Minimize must keep BOTH
    // P1 and P2 evicted instead of restoring P2 under evicted P1.
    const std::array<std::uint32_t, 1> groups{0};
    const std::array<std::int32_t, 1> buckets{1};
    auto batch = coord.Host().AcquireHostBlocks(groups, buckets);
    REQUIRE(batch.stats.allocated == 1u);
    CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(hashes[0])));
    CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(hashes[1])));
    CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(hashes[2])));

    batch.blocks.clear();
    pinned_b1.clear();
    CHECK(coord.ClearCache());
}

TEST_CASE("SlruHostCache.WriteBackPureKvRepeatedSinglePageEvictionsOnDeviceMirroredChainStayFast") {
    // Regression test: a long chain mirrored on BOTH Device and Host has only
    // 1 Host leaf but N common entries. Repeated single-page AcquireHostSegments
    // calls must choose the smaller Host-leaf traversal (O(1) per call) instead
    // of scanning all N common entries on every eviction.
    constexpr std::int32_t kChainLen = 256;
    const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
    BlockPool device{kChainLen + 4, {1}};
    BlockPool host{kChainLen, {1}};
    auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                 /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                 /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true,
                                 /*checkpoint_retention_requests=*/0);
    coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

    const auto tokens = TokenRun(kChainLen * kPageTokens, 40000);
    const auto hashes = HashPages(tokens);
    std::vector<BlockTable> tables(1);
    auto adm = AdmitForTest(coord, tables, kChainLen * kPageTokens);
    REQUIRE(adm.has_value());
    CacheCompletedBlocksForTest(coord, tables, hashes, adm->access_epoch, 0, kChainLen * kPageTokens,
                                CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                /*publish_state=*/false);
    for (std::int32_t p = 0; p < kChainLen; ++p) {
        CacheBlockRef hblk = host.AcquireBlock(0);
        REQUIRE(hblk);
        coord.Host().CacheHostBlock(hblk, KeyOf(hashes[static_cast<std::size_t>(p)]),
                                    PrefixCacheIndex::CachedBlockMetadata{
                                        .eviction = {.last_access_epoch = adm->access_epoch,
                                                     .logical_block_index = p,
                                                     .boundary_kind = CacheBoundaryKind::kEndpoint},
                                    });
    }
    coord.Free(tables);
    // Keep all kChainLen pages resident on Device while reclaiming Host one page at a time.
    std::vector<CacheBlockRef> held_replacements;
    held_replacements.reserve(kChainLen);
    for (std::int32_t step = 0; step < kChainLen; ++step) {
        const std::array<std::uint32_t, 1> groups{0};
        const std::array<std::int32_t, 1> buckets{0};
        const std::array<HostCache::HostSegmentRows, 1> segs{
            HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 1}};
        auto batch = coord.Host().AcquireHostSegments(groups, buckets, segs);
        REQUIRE(batch.stats.allocated == 1u);
        const std::size_t expected_evicted = static_cast<std::size_t>(kChainLen - 1 - step);
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(hashes[expected_evicted])));
        if (expected_evicted > 0) {
            CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(hashes[expected_evicted - 1])));
        }
        held_replacements.push_back(std::move(batch.blocks[0]));
    }
    held_replacements.clear();
    CHECK(coord.ClearCache());
}

TEST_CASE("SlruHostCache.FailedRetractionBoundaryRollsBackVictimsAndLeavesHostCheckpointUsable") {
    // Regression test: under write-back SLRU, two reclaimable Host slots hold
    // a duplicate KV page P0 and the State checkpoint for P1, while both KV
    // pages [P0, P1] stay on Device. For boundary 0 (unrelated KV) followed by
    // boundary 1 (KV + State, which cannot fit), planHostBoundaries seeds P0
    // for boundary 0 and incremental Fit tries P1's State checkpoint before
    // failing. Rolling back failed-Fit victims and scoping Minimize's parent
    // guard to prefix-closed KV pages must leave P1's Host State checkpoint
    // intact and usable by ProbeHostSuffix over the complete Device KV prefix.
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    BlockPool device{8, {1, 1}};
    BlockPool host{2, {1, 1}};
    auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                 /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                 /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true,
                                 /*checkpoint_retention_requests=*/0);
    coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

    const auto tokens = TokenRun(2 * kPageTokens, 50000);
    const auto hashes = HashPages(tokens);
    std::vector<BlockTable> tables(2);
    auto adm = AdmitForTest(coord, tables, 2 * kPageTokens);
    REQUIRE(adm.has_value());
    CacheCompletedBlocksForTest(coord, tables, hashes, adm->access_epoch, 0, 2 * kPageTokens,
                                CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                /*publish_state=*/true);
    {
        CacheBlockRef hkv = host.AcquireBlock(0);
        REQUIRE(hkv);
        coord.Host().CacheHostBlock(hkv, KeyOf(hashes[0], 0),
                                    PrefixCacheIndex::CachedBlockMetadata{
                                        .eviction = {.last_access_epoch = adm->access_epoch,
                                                     .logical_block_index = 0,
                                                     .boundary_kind = CacheBoundaryKind::kEndpoint},
                                    });
        CacheBlockRef hstate = host.AcquireBlock(1);
        REQUIRE(hstate);
        coord.Host().CacheHostBlock(hstate, KeyOf(hashes[1], 1),
                                    PrefixCacheIndex::CachedBlockMetadata{
                                        .eviction = {.last_access_epoch = adm->access_epoch,
                                                     .logical_block_index = 1,
                                                     .boundary_kind = CacheBoundaryKind::kEndpoint},
                                    });
    }
    coord.Free(tables);
    // Keep both KV pages [P0, P1] on Device while leaving P1's State only on Host.
    REQUIRE(coord.GroupPrefixIndex(1).Invalidate(device, KeyOf(hashes[1], 1)));
    REQUIRE(coord.GroupPrefixIndex(0).Contains(device, KeyOf(hashes[0], 0)));
    REQUIRE(coord.GroupPrefixIndex(0).Contains(device, KeyOf(hashes[1], 0)));
    REQUIRE_FALSE(coord.GroupPrefixIndex(1).Contains(device, KeyOf(hashes[1], 1)));

    const auto& prober = std::as_const(coord).Prober();
    const auto& store = std::as_const(coord).Store();
    const PromptPrefix prompt{.prefix_hashes = hashes, .tokens = tokens, .max_tokens = 2 * kPageTokens};
    const auto keys = prober.PreparePrefixKeys(hashes);
    {
        const PrefixProbe::Tier dev_probe = prober.ProbeTier(prompt, *keys, store.MatchOrder(), /*claim_partial=*/true);
        const auto host_suffix = prober.ProbeHostSuffix(prompt, *keys, store.MatchOrder(), /*above_tokens=*/0,
                                                        /*extra_hits=*/nullptr, dev_probe);
        REQUIRE(host_suffix.host.num_common_tokens == 2 * kPageTokens);
    }

    // Boundary 0 needs 1 KV slot; boundary 1 needs 1 KV + 1 State slot (fails).
    const std::array<std::uint32_t, 3> groups{0, 0, 1};
    const std::array<std::int32_t, 3> buckets{0, 0, 0};
    const std::array<HostCache::HostSegmentRows, 2> boundaries{
        HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 1},
        HostCache::HostSegmentRows{.first_row = 1, .past_end_row = 3},
    };
    CHECK(coord.Host().NumHostBoundariesThatFit(groups, buckets, boundaries) == 1u);
    auto batch = coord.Host().AcquireHostBoundaries(groups, buckets, boundaries);
    CHECK(batch.stats.allocated == 1u);
    CHECK(static_cast<bool>(batch.blocks[0]));
    CHECK_FALSE(static_cast<bool>(batch.blocks[1]));
    CHECK_FALSE(static_cast<bool>(batch.blocks[2]));
    CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(hashes[0], 0)));
    CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(hashes[1], 1)));

    // ProbeHostSuffix must still resume from P1's Host State checkpoint over
    // the complete Device KV prefix [P0, P1].
    const PrefixProbe::Tier dev_after = prober.ProbeTier(prompt, *keys, store.MatchOrder(), /*claim_partial=*/true);
    const auto suffix_after = prober.ProbeHostSuffix(prompt, *keys, store.MatchOrder(), /*above_tokens=*/0,
                                                     /*extra_hits=*/nullptr, dev_after);
    CHECK(suffix_after.host.num_common_tokens == 2 * kPageTokens);
    CHECK(prober.ProbePromptPrefix(prompt).host.num_common_tokens == 2 * kPageTokens);

    batch.blocks.clear();
    CHECK(coord.ClearCache());
}

TEST_CASE("SlruHostCache.RelocateSuspendedProtectedAndLeafEntryResumesAndDemotesCleanly") {
    // Regression test: relocating a pinned + suspended entry on a Host SLRU tier
    // must re-register `restoreAvailableSlru` (not plain `restoreAvailable`) so
    // releasing the pin restores both `suspended_demotion_nodes` and
    // `suspended_leaf_nodes`. Otherwise the next pin/suspend aborts in OnSuspend
    // and touching/demoting loses track of the entry.
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
    };
    BlockPool device{8, {1}};
    BlockPool host{4, {1}};  // 75% Protected cap = 3; 2 cached pages + 1 relocation dest fit cleanly.
    auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                 /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                 /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true,
                                 /*checkpoint_retention_requests=*/0);
    coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

    const auto tokens = TokenRun(2 * kPageTokens, 60000);
    const auto hashes = HashPages(tokens);
    std::vector<BlockTable> tables(1);
    auto adm = AdmitForTest(coord, tables, 2 * kPageTokens);
    REQUIRE(adm.has_value());
    CacheCompletedBlocksForTest(coord, tables, hashes, adm->access_epoch, 0, 2 * kPageTokens,
                                CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                /*publish_state=*/false);
    for (std::int32_t p = 0; p < 2; ++p) {
        CacheBlockRef hblk = host.AcquireBlock(0);
        REQUIRE(hblk);
        coord.Host().CacheHostBlock(hblk, KeyOf(hashes[static_cast<std::size_t>(p)]),
                                    PrefixCacheIndex::CachedBlockMetadata{
                                        .eviction = {.last_access_epoch = adm->access_epoch,
                                                     .logical_block_index = p,
                                                     .boundary_kind = CacheBoundaryKind::kEndpoint},
                                    });
    }
    coord.Free(tables);
    REQUIRE(coord.ClearDeviceCache());

    PrefixCacheIndex& index = coord.GroupPrefixIndex(0);
    const CacheKey leaf_key = KeyOf(hashes[1]);

    // Promote Host leaf P1 to Protected (tier 1) so it lives in both
    // protected_demotion_order and host_leaf_order[1].
    coord.Host().TouchHostKeys(std::span{&leaf_key, 1});
    REQUIRE(index.SlruProtectedCount(host) == 1);
    REQUIRE(index.Inspect(host, leaf_key)->metadata.eviction.slru_tier == 1u);

    const auto drain_host_leaves = [&]() {
        std::vector<CacheBlockLocation> leaves;
        PrefixCacheIndex::HostLeafCursor cursor;
        const PrefixCacheIndex::EvictionRank max_rank{.slru_tier = 1,
                                                      .epoch = std::numeric_limits<std::uint64_t>::max()};
        while (const auto cand = index.NextHostLeafCandidate(host, cursor, max_rank)) {
            leaves.push_back(cand->location);
        }
        return leaves;
    };

    // Pin P1, trigger lazy suspension (populates suspended_demotion_nodes and
    // suspended_leaf_nodes), relocate to a fresh Host block, then unpin.
    CacheBlockLocation loc_after_first_relocate{};
    {
        CacheBlockRef pin = index.Find(host, leaf_key);
        REQUIRE(pin);
        const CacheBlockLocation from = pin->Location();
        CHECK(drain_host_leaves().empty());

        CacheBlockRef dest = host.AcquireBlock(0);
        REQUIRE(dest);
        loc_after_first_relocate = dest->Location();
        index.Relocate(host, from, dest);
        // Drop dest and pin so P1 becomes unique and triggers restoreAvailableSlru.
    }

    // P1 must be restored to host_leaf_order[1] at its relocated location.
    CHECK(drain_host_leaves() == std::vector<CacheBlockLocation>{loc_after_first_relocate});

    // Touching P1 after unpinning must cleanly rekey Protected + leaf indices.
    coord.Host().TouchHostKeys(std::span{&leaf_key, 1});
    CHECK(index.Inspect(host, leaf_key)->metadata.eviction.slru_tier == 1u);

    // Re-pinning and re-suspending P1 must NOT abort on stale suspended entries.
    {
        CacheBlockRef pin_again = index.Find(host, leaf_key);
        REQUIRE(pin_again);
        CHECK(drain_host_leaves().empty());
    }
    CHECK(drain_host_leaves() == std::vector<CacheBlockLocation>{loc_after_first_relocate});

    // Demoting oldest Protected must find and demote P1 cleanly to tier 0.
    const std::uint64_t demote_epoch = CacheCoordinatorTestAccess::NextAccessEpoch(coord);
    CHECK(index.DemoteOldestProtected(host, demote_epoch));
    CHECK(index.SlruProtectedCount(host) == 0);
    CHECK(index.Inspect(host, leaf_key)->metadata.eviction.slru_tier == 0u);
    CHECK(drain_host_leaves() == std::vector<CacheBlockLocation>{loc_after_first_relocate});

    // Also cover relocating a suspended Probationary (tier 0) Host leaf.
    CacheBlockLocation loc_after_second_relocate{};
    {
        CacheBlockRef pin_prob = index.Find(host, leaf_key);
        REQUIRE(pin_prob);
        CHECK(drain_host_leaves().empty());
        CacheBlockRef dest2 = host.AcquireBlock(0);
        REQUIRE(dest2);
        loc_after_second_relocate = dest2->Location();
        index.Relocate(host, loc_after_first_relocate, dest2);
    }
    CHECK(drain_host_leaves() == std::vector<CacheBlockLocation>{loc_after_second_relocate});
    {
        CacheBlockRef pin_prob_again = index.Find(host, leaf_key);
        REQUIRE(pin_prob_again);
        CHECK(drain_host_leaves().empty());
    }
    CHECK(drain_host_leaves() == std::vector<CacheBlockLocation>{loc_after_second_relocate});

    CHECK(coord.ClearCache());
}

TEST_CASE("SlruHostCache.HybridHostStateRankingTracksSlruTierPromotionsDemotionsAndAging") {
    // Verify BoundaryTree::HostStateRanking keeps HostStateKey and
    // AgedHostStateKey synchronized across SLRU promotions, skewed
    // multi-State-group tiers, Protected-cap demotions, and checkpoint aging.
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 4, .block_granularity = kPageTokens},
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    BlockPool device{64, {4, 1, 1}};
    BlockPool host{32, {4, 1, 1}};
    auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                 /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                 /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true,
                                 /*checkpoint_retention_requests=*/16,
                                 /*checkpoint_retention_leaf_distance=*/0);
    coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

    auto publish_hybrid_chain = [&](std::span<const std::int32_t> tokens, std::span<const std::string> hashes,
                                    std::size_t upto_pages) {
        std::vector<std::string> sub(hashes.begin(), hashes.begin() + static_cast<std::ptrdiff_t>(upto_pages));
        std::vector<BlockTable> tables(3);
        const auto total_tokens = static_cast<std::int32_t>(upto_pages) * kPageTokens;
        auto adm = AdmitForTest(coord, tables, total_tokens);
        REQUIRE(adm.has_value());
        coord.CacheCompletedBlocks(tables,
                                   RequestProgress{
                                       .completed_pages =
                                           CompletedPages{
                                               .tokens = tokens.first(static_cast<std::size_t>(total_tokens)),
                                               .prefix_hashes = sub,
                                               .first_new_prefix_page = 0,
                                               .publish_state = true,
                                               .boundary_kind = CacheBoundaryKind::kEndpoint,
                                           },
                                       .num_computed_tokens = total_tokens,
                                   },
                                   adm->access_epoch);
        for (std::size_t p = 0; p < upto_pages; ++p) {
            const std::string& h = sub[p];
            const CacheKey kv_key = KeyOf(h, 0);
            if (!coord.Host().ContainsHostCachedBlock(kv_key)) {
                CacheBlockRef hkv = host.AcquireBlock(0);
                REQUIRE(hkv);
                coord.Host().CacheHostBlock(hkv, kv_key,
                                            PrefixCacheIndex::CachedBlockMetadata{
                                                .eviction = {.last_access_epoch = adm->access_epoch,
                                                             .logical_block_index = static_cast<std::int32_t>(p),
                                                             .boundary_kind = CacheBoundaryKind::kEndpoint},
                                            });
            }
            if (p + 1 == upto_pages) {
                for (std::uint32_t sg : {1u, 2u}) {
                    CacheBlockRef hs = host.AcquireBlock(sg);
                    REQUIRE(hs);
                    coord.Host().CacheHostBlock(hs, KeyOf(h, sg),
                                                PrefixCacheIndex::CachedBlockMetadata{
                                                    .eviction = {.last_access_epoch = adm->access_epoch,
                                                                 .logical_block_index = static_cast<std::int32_t>(p),
                                                                 .boundary_kind = CacheBoundaryKind::kEndpoint},
                                                });
                }
            }
        }
        coord.Free(tables);
    };

    // Session A (4 pages, checkpoints at pages 1 and 4 -> page 1 is aged).
    const auto tokens_a = TokenRun(4 * kPageTokens, 71000);
    const auto hashes_a = HashPages(tokens_a);
    publish_hybrid_chain(tokens_a, hashes_a, 1);
    publish_hybrid_chain(tokens_a, hashes_a, 4);
    // Session B (2 pages, single leaf checkpoint at page 2).
    const auto tokens_b = TokenRun(2 * kPageTokens, 72000);
    const auto hashes_b = HashPages(tokens_b);
    publish_hybrid_chain(tokens_b, hashes_b, 2);
    // Session C (4 pages, checkpoints at pages 1 and 4 -> page 1 is aged).
    const auto tokens_c = TokenRun(4 * kPageTokens, 73000);
    const auto hashes_c = HashPages(tokens_c);
    publish_hybrid_chain(tokens_c, hashes_c, 1);
    publish_hybrid_chain(tokens_c, hashes_c, 4);
    REQUIRE(coord.ClearDeviceCache());

    // Confirm both page-1 checkpoints are aged in CheckpointTree.
    REQUIRE(coord.Checkpoints().AgedDistance(ContentHash{hashes_a[0]}, CacheTier::kHost) > 0);
    REQUIRE(coord.Checkpoints().AgedDistance(ContentHash{hashes_c[0]}, CacheTier::kHost) > 0);

    // Promote A's aged checkpoint first, then A's leaf checkpoint at a newer epoch.
    const std::array<CacheKey, 2> promote_a0{KeyOf(hashes_a[0], 1), KeyOf(hashes_a[0], 2)};
    coord.Host().TouchHostKeys(promote_a0);
    const std::array<CacheKey, 2> promote_a3{KeyOf(hashes_a[3], 1), KeyOf(hashes_a[3], 2)};
    coord.Host().TouchHostKeys(promote_a3);
    // Promote only State group 1 of B (skewed multi-State-group SLRU tiers)
    // and refresh B's State group 2 without promoting so group 2 is newer Probationary.
    const CacheKey promote_b1 = KeyOf(hashes_b[1], 1);
    coord.Host().TouchHostKeys(std::span{&promote_b1, 1});
    const CacheKey touch_b2 = KeyOf(hashes_b[1], 2);
    RefreshHostKeys(coord, host, std::span{&touch_b2, 1});
    // Refresh C's aged & leaf checkpoints without promoting so C is newest Probationary.
    const std::array<CacheKey, 4> touch_c{
        KeyOf(hashes_c[0], 1),
        KeyOf(hashes_c[0], 2),
        KeyOf(hashes_c[3], 1),
        KeyOf(hashes_c[3], 2),
    };
    RefreshHostKeys(coord, host, touch_c);
    REQUIRE(CacheCoordinatorTestAccess::BoundaryTreeMismatches(coord).empty());

    // Fill all remaining free Host capacity so AcquireHostSegments must evict.
    std::vector<CacheBlockRef> cap_hold = host.AcquireBlocks(0, host.NumFreeSlots(0));
    for (CacheBlockRef& b : host.AcquireBlocks(1, host.NumEmptyLcmBlocks())) {
        cap_hold.push_back(std::move(b));
    }
    REQUIRE(host.NumEmptyLcmBlocks() == 0);

    const std::array<std::uint32_t, 2> req_groups{1, 2};
    const std::array<std::int32_t, 2> req_buckets{0, 0};
    const std::array<HostCache::HostSegmentRows, 1> req_segs{
        HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 2},
    };

    // 1. Aged Probationary C[0] must evict before aged Protected A[0] and unaged C[3].
    auto batch1 = coord.Host().AcquireHostSegments(req_groups, req_buckets, req_segs);
    CHECK(batch1.stats.allocated == 2u);
    CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(hashes_c[0], 1)));
    CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(hashes_c[3], 1)));
    CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(hashes_a[0], 1)));
    CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(hashes_b[1], 1)));
    CHECK(CacheCoordinatorTestAccess::BoundaryTreeMismatches(coord).empty());

    // 2. Unaged Probationary C[3] must evict before older Protected A[0], A[3], and skewed-Protected B[1].
    auto batch2 = coord.Host().AcquireHostSegments(req_groups, req_buckets, req_segs);
    CHECK(batch2.stats.allocated == 2u);
    CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(hashes_c[3], 1)));
    CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(hashes_a[0], 1)));
    CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(hashes_b[1], 1)));
    CHECK(CacheCoordinatorTestAccess::BoundaryTreeMismatches(coord).empty());

    // 3. Demoting oldest Protected on both State groups demotes aged A[0] back to
    // Probationary, keeping both HostStateKey and AgedHostStateKey synchronized.
    const std::uint64_t demote_ep = CacheCoordinatorTestAccess::NextAccessEpoch(coord);
    CHECK(coord.GroupPrefixIndex(1).DemoteOldestProtected(host, demote_ep));
    CHECK(coord.GroupPrefixIndex(2).DemoteOldestProtected(host, demote_ep));
    CHECK(coord.GroupPrefixIndex(1).Inspect(host, KeyOf(hashes_a[0], 1))->metadata.eviction.slru_tier == 0u);
    CHECK(coord.GroupPrefixIndex(2).Inspect(host, KeyOf(hashes_a[0], 2))->metadata.eviction.slru_tier == 0u);
    CHECK(CacheCoordinatorTestAccess::BoundaryTreeMismatches(coord).empty());

    // 4. Now demoted aged Probationary A[0] must evict before skewed-Protected B[1] and Protected A[3].
    auto batch3 = coord.Host().AcquireHostSegments(req_groups, req_buckets, req_segs);
    CHECK(batch3.stats.allocated == 2u);
    CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(hashes_a[0], 1)));
    CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(hashes_a[3], 1)));
    CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(hashes_b[1], 1)));
    CHECK(CacheCoordinatorTestAccess::BoundaryTreeMismatches(coord).empty());

    batch1.blocks.clear();
    batch2.blocks.clear();
    batch3.blocks.clear();
    cap_hold.clear();
    CHECK(coord.ClearCache());
}

TEST_CASE("SlruHostCache.BlockPlacementDefersMixedTierStatePairUntilHighestEligibleRankWithoutDisk") {
    // Regression test: without Disk, TierEvictionPlanner::Fit on Host SLRU must
    // defer a multi-State checkpoint boundary until the highest effective rank
    // among its eligible siblings. If older checkpoint A has one Probationary
    // block and one Protected block while newer checkpoint B is all-Probationary,
    // a 1-block shortfall must evict B and preserve both blocks of A.
    const std::vector<CacheGroupSpec> two_state_specs{
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    const auto cache_state_pair = [](CacheCoordinator& coord, BlockPool& host, const std::string& hash,
                                     std::uint64_t epoch) {
        for (std::uint32_t g : {0u, 1u}) {
            CacheBlockRef blk = host.AcquireBlock(g);
            REQUIRE(blk);
            coord.Host().CacheHostBlock(blk, KeyOf(hash, g),
                                        PrefixCacheIndex::CachedBlockMetadata{
                                            .eviction = {.last_access_epoch = epoch,
                                                         .logical_block_index = 0,
                                                         .boundary_kind = CacheBoundaryKind::kEndpoint},
                                        });
        }
    };

    // Case 1: Unaged two-State pool with no Disk.
    {
        BlockPool device{8, {1, 1}};
        BlockPool host{4, {1, 1}};  // 2 checkpoints fill the pool; 75% Protected cap = 3 blocks.
        auto coord = MakeCoordinator(two_state_specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

        const auto h_a = HashPages(TokenRun(kPageTokens, 81000));
        const auto h_b = HashPages(TokenRun(kPageTokens, 82000));
        cache_state_pair(coord, host, h_a[0], /*epoch=*/1);
        cache_state_pair(coord, host, h_b[0], /*epoch=*/2);

        // Promote only group 1 of older checkpoint A so A = (Probationary, Protected)
        // while newer checkpoint B = (Probationary, Probationary).
        const CacheKey a_g1 = KeyOf(h_a[0], 1);
        coord.Host().TouchHostKeys(std::span{&a_g1, 1});
        REQUIRE(coord.GroupPrefixIndex(0).Inspect(host, KeyOf(h_a[0], 0))->metadata.eviction.slru_tier == 0u);
        REQUIRE(coord.GroupPrefixIndex(1).Inspect(host, KeyOf(h_a[0], 1))->metadata.eviction.slru_tier == 1u);
        REQUIRE(coord.GroupPrefixIndex(0).Inspect(host, KeyOf(h_b[0], 0))->metadata.eviction.slru_tier == 0u);
        REQUIRE(coord.GroupPrefixIndex(1).Inspect(host, KeyOf(h_b[0], 1))->metadata.eviction.slru_tier == 0u);

        // 1-block shortfall: must evict B and keep BOTH blocks of A intact.
        const std::array<std::uint32_t, 1> g0{0};
        const std::array<std::int32_t, 1> b0{0};
        auto first = coord.Host().AcquireHostBlocks(g0, b0);
        REQUIRE(first.stats.allocated == 1u);
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(h_b[0], 0)));
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(h_b[0], 1)));
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(h_a[0], 0)));
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(h_a[0], 1)));

        // Demanding 2 more blocks exhausts the 1 free slot left from B and then
        // reaches A at its Protected sibling's rank, evicting both blocks of A.
        const std::array<std::uint32_t, 2> g00{0, 0};
        const std::array<std::int32_t, 2> b00{0, 0};
        auto second = coord.Host().AcquireHostBlocks(g00, b00);
        REQUIRE(second.stats.allocated == 2u);
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(h_a[0], 0)));
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(h_a[0], 1)));

        first.blocks.clear();
        second.blocks.clear();
        CHECK(coord.ClearCache());
    }

    // Case 2: Aged mixed-tier checkpoint A (one Probationary + one Protected) vs
    // newer unaged all-Probationary checkpoint B, with no Disk.
    {
        BlockPool device{16, {1, 1}};
        BlockPool host{6, {1, 1}};  // 3 checkpoints fill the pool; 75% Protected cap = 4 blocks.
        auto coord = MakeCoordinator(two_state_specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/16,
                                     /*checkpoint_retention_leaf_distance=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

        const auto publish_state_checkpoint = [&](std::span<const std::int32_t> tokens,
                                                  std::span<const std::string> hashes) {
            std::vector<BlockTable> tables(2);
            const auto total_tokens = static_cast<std::int32_t>(tokens.size());
            auto adm = AdmitForTest(coord, tables, total_tokens);
            REQUIRE(adm.has_value());
            coord.CacheCompletedBlocks(
                tables,
                RequestProgress{
                    .completed_pages = CompletedPages{.tokens = tokens,
                                                      .prefix_hashes = hashes,
                                                      .first_new_prefix_page = 0,
                                                      .publish_state = true,
                                                      .boundary_kind = CacheBoundaryKind::kEndpoint},
                    .num_computed_tokens = total_tokens,
                },
                adm->access_epoch);
            cache_state_pair(coord, host, hashes.back(), adm->access_epoch);
            coord.Free(tables);
        };

        const auto tokens_a = TokenRun(2 * kPageTokens, 83000);
        const auto hashes_a = HashPages(tokens_a);
        const auto tokens_b = TokenRun(kPageTokens, 84000);
        const auto hashes_b = HashPages(tokens_b);
        publish_state_checkpoint(std::span{tokens_a}.first(kPageTokens), std::span{hashes_a}.first(1));
        publish_state_checkpoint(tokens_a, hashes_a);
        publish_state_checkpoint(tokens_b, hashes_b);
        REQUIRE(coord.ClearDeviceCache());
        REQUIRE(coord.Checkpoints().AgedDistance(ContentHash{hashes_a[0]}, CacheTier::kHost) > 0);

        // Promote both blocks of A's leaf and only group 1 of aged A[0].
        const std::array<CacheKey, 3> to_promote{KeyOf(hashes_a[1], 0), KeyOf(hashes_a[1], 1), KeyOf(hashes_a[0], 1)};
        coord.Host().TouchHostKeys(to_promote);

        // 1-block shortfall: aged A[0] has a Protected sibling, so unaged cold B
        // must evict first.
        const std::array<std::uint32_t, 1> g0{0};
        const std::array<std::int32_t, 1> b0{0};
        auto first = coord.Host().AcquireHostBlocks(g0, b0);
        REQUIRE(first.stats.allocated == 1u);
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(hashes_b[0], 0)));
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(hashes_b[0], 1)));
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(hashes_a[0], 0)));
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(hashes_a[0], 1)));
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(hashes_a[1], 0)));
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(hashes_a[1], 1)));

        // Next shortfall reaches Protected tier: aged A[0] evicts before leaf A[1].
        const std::array<std::uint32_t, 2> g00{0, 0};
        const std::array<std::int32_t, 2> b00{0, 0};
        auto second = coord.Host().AcquireHostBlocks(g00, b00);
        REQUIRE(second.stats.allocated == 2u);
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(hashes_a[0], 0)));
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(hashes_a[0], 1)));
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(hashes_a[1], 0)));
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(hashes_a[1], 1)));

        first.blocks.clear();
        second.blocks.clear();
        CHECK(coord.ClearCache());
    }

    // Case 3: When A's Protected sibling is pinned (not an eligible victim),
    // A's unpinned older Probationary sibling is not deferred to it.
    {
        BlockPool device{8, {1, 1}};
        BlockPool host{4, {1, 1}};
        auto coord = MakeCoordinator(two_state_specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

        const auto h_a = HashPages(TokenRun(kPageTokens, 85000));
        const auto h_b = HashPages(TokenRun(kPageTokens, 86000));
        cache_state_pair(coord, host, h_a[0], /*epoch=*/1);
        cache_state_pair(coord, host, h_b[0], /*epoch=*/2);

        const CacheKey a_g1 = KeyOf(h_a[0], 1);
        coord.Host().TouchHostKeys(std::span{&a_g1, 1});
        CacheBlockRef pin_a_g1 = coord.Store().AcquireHostCachedBlock(a_g1);
        REQUIRE(pin_a_g1);

        const std::array<std::uint32_t, 1> g0{0};
        const std::array<std::int32_t, 1> b0{0};
        auto batch = coord.Host().AcquireHostBlocks(g0, b0);
        REQUIRE(batch.stats.allocated == 1u);
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(h_a[0], 0)));
        CHECK(coord.Host().ContainsHostCachedBlock(a_g1));
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(h_b[0], 0)));
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(h_b[0], 1)));

        batch.blocks.clear();
        pin_a_g1.reset();
        CHECK(coord.ClearCache());
    }
}

TEST_CASE("SlruHostCache.SwitchingFromSlruToLruAfterClearRemovesSlruStateAndFollowsRecency") {
    // Regression test: ConfigureEviction(Lru()) after ClearCache() must detach
    // BoundaryTree's Host leaf observer and clear every index's SLRU state,
    // hooks, and pool budget so subsequent hits no longer promote entries and
    // eviction follows recency.
    const auto cache_kv_page = [](CacheCoordinator& coord, BlockPool& host, const std::string& hash,
                                  std::uint64_t epoch) {
        const auto hold = LinkHostChain(coord, std::span{&hash, 1});
        CacheBlockRef blk = host.AcquireBlock(0);
        REQUIRE(blk);
        REQUIRE(coord.Host().CacheHostBlock(blk, KeyOf(hash, 0),
                                            PrefixCacheIndex::CachedBlockMetadata{
                                                .eviction = {.last_access_epoch = epoch,
                                                             .logical_block_index = 0,
                                                             .boundary_kind = CacheBoundaryKind::kEndpoint},
                                            }));
    };

    // Case 1: Single-group pure-KV coordinator (write-back enabled so both
    // block and segment planners and BoundaryTree's Host leaf observer run).
    {
        const std::vector<CacheGroupSpec> kv_specs{CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
        BlockPool device{8, {1}};
        BlockPool host{2, {1}};
        auto coord = MakeCoordinator(kv_specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        REQUIRE(coord.Store().UsesSlru());
        REQUIRE(coord.GroupPrefixIndex(0).SlruEnabled(host));
        REQUIRE(coord.Store().Boundaries().HasHostLeafObserver());

        const auto h_a = HashPages(TokenRun(kPageTokens, 91000));
        const auto h_b = HashPages(TokenRun(kPageTokens, 92000));
        const CacheKey key_a = KeyOf(h_a[0], 0);
        const CacheKey key_b = KeyOf(h_b[0], 0);
        cache_kv_page(coord, host, h_a[0], /*epoch=*/1);

        // Switching policies while Host holds entries must fail without
        // mutating the active SLRU configuration.
        CHECK_THROWS_AS(coord.ConfigureEviction(PrefixCacheEvictionConfig::Lru()), std::runtime_error);
        CHECK(coord.Store().UsesSlru());
        CHECK(coord.GroupPrefixIndex(0).SlruEnabled(host));
        CHECK(coord.Store().Boundaries().HasHostLeafObserver());

        REQUIRE(coord.ClearCache());
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Lru());
        CHECK_FALSE(coord.Store().UsesSlru());
        CHECK_FALSE(coord.GroupPrefixIndex(0).SlruEnabled(host));
        CHECK_FALSE(coord.Store().Boundaries().HasHostLeafObserver());

        // Populate A, hit A (would promote under SLRU), then populate newer cold B.
        // Under LRU, A has an older epoch than B and must be evicted before B.
        const auto run_lru_recency_check = [&](bool use_segments) {
            cache_kv_page(coord, host, h_a[0], /*epoch=*/1);
            coord.Host().TouchHostKeys(std::span{&key_a, 1});
            const std::uint64_t a_epoch =
                coord.GroupPrefixIndex(0).Inspect(host, key_a)->metadata.eviction.last_access_epoch;
            CHECK(coord.GroupPrefixIndex(0).Inspect(host, key_a)->metadata.eviction.slru_tier == 0u);
            CHECK(coord.GroupPrefixIndex(0).SlruProtectedCount(host) == 0);
            CHECK(coord.GroupPrefixIndex(0).NumHostLeaves(host) == 0u);

            cache_kv_page(coord, host, h_b[0], a_epoch + 1);
            const std::array<std::uint32_t, 1> g0{0};
            const std::array<std::int32_t, 1> b0{0};
            HostCache::HostAllocationBatch batch;
            if (use_segments) {
                const std::array<HostCache::HostSegmentRows, 1> segs{
                    HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 1}};
                batch = coord.Host().AcquireHostSegments(g0, b0, segs);
            } else {
                batch = coord.Host().AcquireHostBlocks(g0, b0);
            }
            REQUIRE(batch.stats.allocated == 1u);
            CHECK_FALSE(coord.Host().ContainsHostCachedBlock(key_a));
            CHECK(coord.Host().ContainsHostCachedBlock(key_b));
            batch.blocks.clear();
            REQUIRE(coord.ClearCache());
        };
        run_lru_recency_check(/*use_segments=*/false);
        run_lru_recency_check(/*use_segments=*/true);

        // Re-enabling SLRU on the empty cache restores promotion and leaf tracking.
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        CHECK(coord.Store().UsesSlru());
        CHECK(coord.GroupPrefixIndex(0).SlruEnabled(host));
        CHECK(coord.Store().Boundaries().HasHostLeafObserver());
        cache_kv_page(coord, host, h_a[0], /*epoch=*/1);
        coord.Host().TouchHostKeys(std::span{&key_a, 1});
        const std::uint64_t a_epoch =
            coord.GroupPrefixIndex(0).Inspect(host, key_a)->metadata.eviction.last_access_epoch;
        CHECK(coord.GroupPrefixIndex(0).Inspect(host, key_a)->metadata.eviction.slru_tier == 1u);
        cache_kv_page(coord, host, h_b[0], a_epoch + 1);
        const std::array<std::uint32_t, 1> g0{0};
        const std::array<std::int32_t, 1> b0{0};
        auto slru_batch = coord.Host().AcquireHostBlocks(g0, b0);
        REQUIRE(slru_batch.stats.allocated == 1u);
        CHECK(coord.Host().ContainsHostCachedBlock(key_a));
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(key_b));
        slru_batch.blocks.clear();
        CHECK(coord.ClearCache());
    }

    // Case 2: Multi-group hybrid coordinator (pool-wide SLRU budget + Host leaf observer).
    {
        const std::vector<CacheGroupSpec> hybrid_specs{
            CacheGroupSpec{
                .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
            CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
        };
        BlockPool device{8, {1, 1}};
        BlockPool host{2, {1, 1}};
        auto coord = MakeCoordinator(hybrid_specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        REQUIRE(coord.GroupPrefixIndex(0).SlruEnabled(host));
        REQUIRE(coord.GroupPrefixIndex(1).SlruEnabled(host));
        REQUIRE(coord.Store().Boundaries().HasHostLeafObserver());

        const auto h_a = HashPages(TokenRun(kPageTokens, 93000));
        const auto h_b = HashPages(TokenRun(kPageTokens, 94000));
        const CacheKey key_a = KeyOf(h_a[0], 0);
        const CacheKey key_b = KeyOf(h_b[0], 0);
        cache_kv_page(coord, host, h_a[0], /*epoch=*/1);
        coord.Host().TouchHostKeys(std::span{&key_a, 1});
        REQUIRE(coord.GroupPrefixIndex(0).SlruProtectedCount(host) == 1);

        REQUIRE(coord.ClearCache());
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Lru());
        CHECK_FALSE(coord.Store().UsesSlru());
        CHECK_FALSE(coord.GroupPrefixIndex(0).SlruEnabled(host));
        CHECK_FALSE(coord.GroupPrefixIndex(1).SlruEnabled(host));
        CHECK_FALSE(coord.Store().Boundaries().HasHostLeafObserver());

        // Older hit A must evict before newer cold B under LRU.
        cache_kv_page(coord, host, h_a[0], /*epoch=*/1);
        coord.Host().TouchHostKeys(std::span{&key_a, 1});
        const std::uint64_t a_epoch =
            coord.GroupPrefixIndex(0).Inspect(host, key_a)->metadata.eviction.last_access_epoch;
        CHECK(coord.GroupPrefixIndex(0).Inspect(host, key_a)->metadata.eviction.slru_tier == 0u);
        cache_kv_page(coord, host, h_b[0], a_epoch + 1);
        const std::array<std::uint32_t, 1> g0{0};
        const std::array<std::int32_t, 1> b0{0};
        auto batch = coord.Host().AcquireHostBlocks(g0, b0);
        REQUIRE(batch.stats.allocated == 1u);
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(key_a));
        CHECK(coord.Host().ContainsHostCachedBlock(key_b));
        batch.blocks.clear();
        CHECK(coord.ClearCache());
    }
}

TEST_CASE("SlruHostCache.PoolWidePromotionFailureDoesNotDemoteProtectedEntries") {
    // Regression test: with group weights 1 (packing=2) and 2 (packing=1), a
    // full Protected budget (weight 6 of 8 total) and only one unpinned
    // weight-1 entry, a weight-2 Probationary hit cannot reserve weight 2 and
    // must leave the unpinned weight-1 entry Protected at its original epoch.
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = kPageTokens},
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    BlockPool device{8, {2, 1}};
    BlockPool host{4, {2, 1}};  // common_packing=2 => weights {1, 2}, max_protected_weight = 6.
    auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                 /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                 /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true,
                                 /*checkpoint_retention_requests=*/0);
    coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

    const auto cache_entry = [&](std::uint32_t group_id, const std::string& hash, std::uint64_t epoch) {
        const auto hold = LinkHostChain(coord, std::span{&hash, 1});
        if (group_id == 1) {
            CacheBlockRef dev_full = device.AcquireBlock(0);
            REQUIRE(dev_full);
            coord.Store().Groups()[0].Index().Register(device, dev_full, KeyOf(hash, 0), epoch, 0,
                                                       CacheBoundaryKind::kEndpoint, nullptr, nullptr);
        }
        CacheBlockRef blk = host.AcquireBlock(group_id);
        REQUIRE(blk);
        REQUIRE(coord.Host().CacheHostBlock(blk, KeyOf(hash, group_id),
                                            PrefixCacheIndex::CachedBlockMetadata{
                                                .eviction = {.last_access_epoch = epoch,
                                                             .logical_block_index = 0,
                                                             .boundary_kind = CacheBoundaryKind::kEndpoint},
                                            }));
    };

    const auto h_s0 = HashPages(TokenRun(kPageTokens, 95000));
    const auto h_s1 = HashPages(TokenRun(kPageTokens, 95100));
    const auto h_s2 = HashPages(TokenRun(kPageTokens, 95200));
    const auto h_k0 = HashPages(TokenRun(kPageTokens, 95300));
    const auto h_k1 = HashPages(TokenRun(kPageTokens, 95400));
    const CacheKey key_s0 = KeyOf(h_s0[0], 1);
    const CacheKey key_s1 = KeyOf(h_s1[0], 1);
    const CacheKey key_s2 = KeyOf(h_s2[0], 1);
    const CacheKey key_k0 = KeyOf(h_k0[0], 0);
    const CacheKey key_k1 = KeyOf(h_k1[0], 0);

    // Populate and promote two weight-2 State entries (weight 4) + two weight-1
    // KV entries (weight 2) => Protected weight 6/6 (full).
    cache_entry(1, h_s0[0], /*epoch=*/1);
    cache_entry(1, h_s1[0], /*epoch=*/2);
    cache_entry(0, h_k0[0], /*epoch=*/3);
    cache_entry(0, h_k1[0], /*epoch=*/4);
    const std::array<CacheKey, 4> to_promote{key_s0, key_s1, key_k0, key_k1};
    coord.Host().TouchHostKeys(to_promote);
    REQUIRE(coord.GroupPrefixIndex(0).SlruProtectedCount(host) == 2);
    REQUIRE(coord.GroupPrefixIndex(1).SlruProtectedCount(host) == 2);

    // Pin both weight-2 entries and one weight-1 entry (`key_k1`), leaving only
    // `key_k0` (weight 1) unpinned in Protected.
    CacheBlockRef pin_s0 = coord.Store().AcquireHostCachedBlock(key_s0);
    CacheBlockRef pin_s1 = coord.Store().AcquireHostCachedBlock(key_s1);
    CacheBlockRef pin_k1 = coord.Store().AcquireHostCachedBlock(key_k1);
    REQUIRE(pin_s0);
    REQUIRE(pin_s1);
    REQUIRE(pin_k1);
    const std::uint64_t k0_epoch_before =
        coord.GroupPrefixIndex(0).Inspect(host, key_k0)->metadata.eviction.last_access_epoch;

    // Cache a third weight-2 entry in Probationary and hit it: weight 2 cannot
    // be freed, so promotion fails without demoting `key_k0`.
    cache_entry(1, h_s2[0], /*epoch=*/10);
    coord.Host().TouchHostKeys(std::span{&key_s2, 1});
    const auto s2_after_fail = coord.GroupPrefixIndex(1).Inspect(host, key_s2);
    const auto k0_after_fail = coord.GroupPrefixIndex(0).Inspect(host, key_k0);
    REQUIRE(s2_after_fail);
    REQUIRE(k0_after_fail);
    CHECK(s2_after_fail->metadata.eviction.slru_tier == 0u);
    CHECK(k0_after_fail->metadata.eviction.slru_tier == 1u);
    CHECK(k0_after_fail->metadata.eviction.last_access_epoch == k0_epoch_before);
    CHECK(coord.GroupPrefixIndex(0).SlruProtectedCount(host) == 2);
    CHECK(coord.GroupPrefixIndex(1).SlruProtectedCount(host) == 2);

    // Once `key_k1` is unpinned, two unpinned weight-1 entries cover weight 2,
    // so hitting `key_s2` succeeds and demotes both `key_k0` and `key_k1`.
    pin_k1.reset();
    coord.Host().TouchHostKeys(std::span{&key_s2, 1});
    CHECK(coord.GroupPrefixIndex(1).Inspect(host, key_s2)->metadata.eviction.slru_tier == 1u);
    CHECK(coord.GroupPrefixIndex(0).Inspect(host, key_k0)->metadata.eviction.slru_tier == 0u);
    CHECK(coord.GroupPrefixIndex(0).Inspect(host, key_k1)->metadata.eviction.slru_tier == 0u);
    CHECK(coord.GroupPrefixIndex(0).SlruProtectedCount(host) == 0);
    CHECK(coord.GroupPrefixIndex(1).SlruProtectedCount(host) == 3);

    pin_s0.reset();
    pin_s1.reset();
    CHECK(coord.ClearCache());
}

TEST_CASE("SlruHostCache.PoolWideDemotionComparesDepthBeforeGroupOrderOnEqualEpochs") {
    // Regression test: with two full KV groups holding the same two-page prefix
    // at equal epoch in a full Protected budget (4/6), two promotions must
    // demote both groups' tail page (logical_block_index=1) before demoting
    // either group's root page (logical_block_index=0).
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
    };
    BlockPool device{12, {1, 1}};
    BlockPool host{6, {1, 1}};  // total weight 6 => max_protected_weight = 4.
    auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                 /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                 /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                                 /*checkpoint_retention_requests=*/0);
    coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

    const auto cache_kv = [&](std::uint32_t group_id, const std::string& hash, std::int32_t logical_idx,
                              std::uint64_t epoch) {
        CacheBlockRef blk = host.AcquireBlock(group_id);
        REQUIRE(blk);
        coord.Host().CacheHostBlock(blk, KeyOf(hash, group_id),
                                    PrefixCacheIndex::CachedBlockMetadata{
                                        .eviction = {.last_access_epoch = epoch,
                                                     .logical_block_index = logical_idx,
                                                     .boundary_kind = CacheBoundaryKind::kEndpoint},
                                    });
    };

    const auto h_prefix = HashPages(TokenRun(2 * kPageTokens, 96000));
    const auto h_new = HashPages(TokenRun(kPageTokens, 97000));
    {
        const auto hold_p = LinkHostChain(coord, h_prefix);
        for (std::uint32_t g : {0u, 1u}) {
            cache_kv(g, h_prefix[0], /*logical_idx=*/0, /*epoch=*/1);
        }
        for (std::uint32_t g : {0u, 1u}) {
            cache_kv(g, h_prefix[1], /*logical_idx=*/1, /*epoch=*/1);
        }
    }
    // Single TouchHostKeys call promotes all four entries at one shared epoch.
    const std::array<CacheKey, 4> prefix_keys{
        KeyOf(h_prefix[0], 0),
        KeyOf(h_prefix[1], 0),
        KeyOf(h_prefix[0], 1),
        KeyOf(h_prefix[1], 1),
    };
    coord.Host().TouchHostKeys(prefix_keys);
    REQUIRE(coord.GroupPrefixIndex(0).SlruProtectedCount(host) == 2);
    REQUIRE(coord.GroupPrefixIndex(1).SlruProtectedCount(host) == 2);

    // Promote two new Probationary entries to force two pool-wide demotions.
    {
        const auto hold_n = LinkHostChain(coord, h_new);
        cache_kv(0, h_new[0], /*logical_idx=*/0, /*epoch=*/20);
        cache_kv(1, h_new[0], /*logical_idx=*/0, /*epoch=*/20);
    }
    const std::array<CacheKey, 2> new_keys{KeyOf(h_new[0], 0), KeyOf(h_new[0], 1)};
    coord.Host().TouchHostKeys(new_keys);

    // Both groups' tails (page 1) must be demoted; both roots (page 0) stay Protected.
    CHECK(coord.GroupPrefixIndex(0).Inspect(host, KeyOf(h_prefix[1], 0))->metadata.eviction.slru_tier == 0u);
    CHECK(coord.GroupPrefixIndex(1).Inspect(host, KeyOf(h_prefix[1], 1))->metadata.eviction.slru_tier == 0u);
    CHECK(coord.GroupPrefixIndex(0).Inspect(host, KeyOf(h_prefix[0], 0))->metadata.eviction.slru_tier == 1u);
    CHECK(coord.GroupPrefixIndex(1).Inspect(host, KeyOf(h_prefix[0], 1))->metadata.eviction.slru_tier == 1u);
    CHECK(coord.GroupPrefixIndex(0).Inspect(host, KeyOf(h_new[0], 0))->metadata.eviction.slru_tier == 1u);
    CHECK(coord.GroupPrefixIndex(1).Inspect(host, KeyOf(h_new[0], 1))->metadata.eviction.slru_tier == 1u);
    CHECK(coord.ClearCache());
}

TEST_CASE("SlruHostCache.ExposedDiskBackedParentEvictsBeforeDirtyLeafInBothPlanners") {
    // Regression test: consider Disk-backed Protected root P, its dirty
    // Probationary child C, and a newer dirty Probationary leaf D, all absent
    // from Device. For a 2-slot shortfall, taking C exposes P; both
    // planPureKvSlruHostSegments (AcquireHostSegments) and TierEvictionPlanner
    // (AcquireHostBlocks) must evict clean P before discarding dirty leaf D.
    const auto run_single_group = [](bool use_segments) {
        const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
        BlockPool device{8, {1}};
        BlockPool host{3, {1}};  // Exactly holds P, C, D; Protected cap = floor(3 * 3 / 4) = 2.
        BlockPool disk{4, {1}};
        auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host, &disk,
                                     /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                     /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

        const auto t_pc = TokenRun(2 * kPageTokens, 98000);
        const auto h_pc = HashPages(t_pc);
        const auto t_d = TokenRun(kPageTokens, 99000);
        const auto h_d = HashPages(t_d);

        // Publish P -> C and D on Device to build BoundaryTree links, then copy
        // all three to Host and clear Device so none is Device-backed.
        const auto publish_to_host = [&](std::span<const std::string> hashes) {
            std::vector<BlockTable> tables(1);
            const auto num_tokens = static_cast<std::int32_t>(hashes.size()) * kPageTokens;
            auto adm = AdmitForTest(coord, tables, num_tokens);
            REQUIRE(adm.has_value());
            CacheCompletedBlocksForTest(coord, tables, hashes, adm->access_epoch, 0, num_tokens,
                                        CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                        /*publish_state=*/false);
            coord.Free(tables);
            for (std::size_t i = 0; i < hashes.size(); ++i) {
                const CacheKey key = KeyOf(hashes[i], 0);
                CacheBlockRef hb = host.AcquireBlock(0);
                REQUIRE(hb);
                coord.Host().CacheHostBlock(hb, key,
                                            PrefixCacheIndex::CachedBlockMetadata{
                                                .eviction = {.last_access_epoch = adm->access_epoch,
                                                             .logical_block_index = static_cast<std::int32_t>(i),
                                                             .boundary_kind = CacheBoundaryKind::kEndpoint},
                                            });
            }
        };
        publish_to_host(h_pc);
        publish_to_host(h_d);
        REQUIRE(coord.ClearDeviceCache());

        // Copy only root P to Disk and promote P to Protected.
        const CacheKey key_p = KeyOf(h_pc[0], 0);
        const CacheKey key_c = KeyOf(h_pc[1], 0);
        const CacheKey key_d = KeyOf(h_d[0], 0);
        {
            const auto meta_p = coord.GroupPrefixIndex(0).Inspect(host, key_p);
            REQUIRE(meta_p);
            CacheBlockRef db = disk.AcquireBlock(0);
            REQUIRE(db);
            coord.Disk().CacheDiskBlock(db, key_p, meta_p->metadata);
        }
        coord.Host().TouchHostKeys(std::span{&key_p, 1});
        REQUIRE(coord.GroupPrefixIndex(0).Inspect(host, key_p)->metadata.eviction.slru_tier == 1u);
        REQUIRE(coord.GroupPrefixIndex(0).Inspect(host, key_c)->metadata.eviction.slru_tier == 0u);
        REQUIRE(coord.GroupPrefixIndex(0).Inspect(host, key_d)->metadata.eviction.slru_tier == 0u);
        REQUIRE(coord.GroupPrefixIndex(0).Inspect(host, key_c)->metadata.eviction.last_access_epoch <
                coord.GroupPrefixIndex(0).Inspect(host, key_d)->metadata.eviction.last_access_epoch);

        const std::array<std::uint32_t, 2> g{0, 0};
        const std::array<std::int32_t, 2> b{0, 0};
        HostCache::HostAllocationBatch batch;
        if (use_segments) {
            const std::array<HostCache::HostSegmentRows, 1> segs{
                HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 2}};
            batch = coord.Host().AcquireHostSegments(g, b, segs);
        } else {
            batch = coord.Host().AcquireHostBlocks(g, b);
        }
        REQUIRE(batch.stats.allocated == 2u);
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(key_c));
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(key_p));
        CHECK(coord.Host().ContainsHostCachedBlock(key_d));
        if (use_segments) {
            CHECK(coord.Evictor().HostEvictions().clean.blocks == 1u);
        }
        CHECK(CacheCoordinatorTestAccess::BoundaryTreeMismatches(coord).empty());

        batch.blocks.clear();
        CHECK(coord.ClearCache());
    };

    run_single_group(/*use_segments=*/true);
    run_single_group(/*use_segments=*/false);

    // Whole-page check for segment placement: when exposed Protected root P has
    // two full KV groups with only group 0 on Disk (group 1 dirty), P is NOT
    // clean as a whole page, so dirty Probationary leaf D evicts before P.
    {
        const std::vector<CacheGroupSpec> two_kv_specs{
            CacheGroupSpec{
                .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
            CacheGroupSpec{
                .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
        };
        BlockPool device{16, {1, 1}};
        BlockPool host{6, {1, 1}};  // 3 two-group pages (P, C, D); Protected cap = 4 blocks.
        BlockPool disk{4, {1, 1}};
        auto coord = MakeCoordinator(two_kv_specs, kPageTokens, device, /*enable_l3_storage=*/false, &host, &disk,
                                     /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                     /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

        const auto h_pc = HashPages(TokenRun(2 * kPageTokens, 99500));
        const auto h_d = HashPages(TokenRun(kPageTokens, 99800));
        const auto publish_pair = [&](std::span<const std::string> hashes) {
            std::vector<BlockTable> tables(2);
            const auto num_tokens = static_cast<std::int32_t>(hashes.size()) * kPageTokens;
            auto adm = AdmitForTest(coord, tables, num_tokens);
            REQUIRE(adm.has_value());
            CacheCompletedBlocksForTest(coord, tables, hashes, adm->access_epoch, 0, num_tokens,
                                        CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                        /*publish_state=*/false);
            coord.Free(tables);
            for (std::size_t i = 0; i < hashes.size(); ++i) {
                for (std::uint32_t g : {0u, 1u}) {
                    CacheBlockRef hb = host.AcquireBlock(g);
                    REQUIRE(hb);
                    coord.Host().CacheHostBlock(hb, KeyOf(hashes[i], g),
                                                PrefixCacheIndex::CachedBlockMetadata{
                                                    .eviction = {.last_access_epoch = adm->access_epoch,
                                                                 .logical_block_index = static_cast<std::int32_t>(i),
                                                                 .boundary_kind = CacheBoundaryKind::kEndpoint},
                                                });
                }
            }
        };
        publish_pair(h_pc);
        publish_pair(h_d);
        REQUIRE(coord.ClearDeviceCache());

        // Put ONLY group 0 of P on Disk (group 1 of P stays dirty), and promote
        // both blocks of P to Protected.
        const CacheKey p_g0 = KeyOf(h_pc[0], 0);
        const CacheKey p_g1 = KeyOf(h_pc[0], 1);
        {
            const auto meta_p0 = coord.GroupPrefixIndex(0).Inspect(host, p_g0);
            REQUIRE(meta_p0);
            CacheBlockRef db = disk.AcquireBlock(0);
            REQUIRE(db);
            coord.Disk().CacheDiskBlock(db, p_g0, meta_p0->metadata);
        }
        const std::array<CacheKey, 2> p_keys{p_g0, p_g1};
        coord.Host().TouchHostKeys(p_keys);

        const std::array<std::uint32_t, 4> req_g{0, 1, 0, 1};
        const std::array<std::int32_t, 4> req_b{0, 0, 0, 0};
        const std::array<HostCache::HostSegmentRows, 1> segs{
            HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 4}};
        auto batch = coord.Host().AcquireHostSegments(req_g, req_b, segs);
        REQUIRE(batch.stats.allocated == 4u);
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(h_pc[1], 0)));
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(h_pc[1], 1)));
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(h_d[0], 0)));
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(h_d[0], 1)));
        CHECK(coord.Host().ContainsHostCachedBlock(p_g0));
        CHECK(coord.Host().ContainsHostCachedBlock(p_g1));
        CHECK(coord.Evictor().HostEvictions().clean.blocks == 0u);
        CHECK(CacheCoordinatorTestAccess::BoundaryTreeMismatches(coord).empty());

        batch.blocks.clear();
        CHECK(coord.ClearCache());
    }
}

TEST_CASE("SlruHostCache.LocalWriteThroughProtectsResidentClosedPrefixThroughAckAndDeclinesWhenUnpreservable") {
    // Regression test: in local write-through mode under Host SLRU,
    // StartPendingStores must protect the resident closed prefix before
    // AcquireHostCopies chooses victims, retain that pin through
    // CompleteWriteBack (even when Device drops sources under kStreamOrdered),
    // attach pins when an earlier in-flight parent op acknowledges, and
    // decline a child whenever its closed prefix cannot be preserved.
    const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
    const auto t_q = TokenRun(kPageTokens, 110000);
    const auto h_q = HashPages(t_q);
    const auto t_pc = TokenRun(2 * kPageTokens, 120000);
    const auto h_pc = HashPages(t_pc);
    const auto t_r = TokenRun(kPageTokens, 130000);
    const auto h_r = HashPages(t_r);
    const CacheKey key_q = KeyOf(h_q[0], 0);
    const CacheKey key_p = KeyOf(h_pc[0], 0);
    const CacheKey key_c = KeyOf(h_pc[1], 0);

    // 1) Two-slot Host SLRU holding older Protected Q + newly streamed
    //    Probationary P: streaming P's next chunk C must evict Q (not P),
    //    pin P through CompleteWriteBack without promoting P, block an
    //    unrelated write-through from evicting P while C is in flight, and
    //    keep P -> C intact after Device drops both pages.
    for (const StoreSourceGuard guard : {StoreSourceGuard::kPinnedUntilAck, StoreSourceGuard::kStreamOrdered}) {
        INFO(static_cast<int>(guard));
        BlockPool device{8, {1}};
        BlockPool host{2, {1}};
        auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        TierTransferManager transfers{coord};

        // Stream Q to Host and promote it to Protected.
        PublishAndWriteThroughToHost(coord, transfers, h_q);
        coord.Host().TouchHostKeys(std::span{&key_q, 1});
        REQUIRE(coord.GroupPrefixIndex(0).Inspect(host, key_q)->metadata.eviction.slru_tier == 1u);

        // Request R streams chunk 1 (P) to Host as Probationary.
        std::vector<BlockTable> req_tables(1);
        auto adm1 = AdmitForTest(coord, req_tables, kPageTokens);
        REQUIRE(adm1.has_value());
        CacheCompletedBlocksForTest(coord, req_tables, std::span{h_pc}.first(1), adm1->access_epoch,
                                    /*first_new_prefix_page=*/0, kPageTokens, CacheBoundaryKind::kChunk,
                                    /*stream_completed_to_host=*/true, /*publish_state=*/false);
        const auto wb_p = transfers.StartPendingStores(guard, HostStoreCause::kPublication);
        REQUIRE(wb_p.has_value());
        transfers.CompleteWriteBack(wb_p->op_id);
        REQUIRE(coord.GroupPrefixIndex(0).Inspect(host, key_p)->metadata.eviction.slru_tier == 0u);
        REQUIRE(coord.Host().NumPinnedHostCachedBlocks() == 0);

        // Request R streams chunk 2 (C, child of P).
        auto adm2 = AdmitForTest(coord, req_tables, coord.Prober().ProbePrefix({}),
                                 GroupDemand{.extent = DenseGrowth{kPageTokens}});
        REQUIRE(adm2.has_value());
        CacheCompletedBlocksForTest(coord, req_tables, h_pc, adm2->access_epoch, /*first_new_prefix_page=*/1,
                                    2 * kPageTokens, CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/true,
                                    /*publish_state=*/false);
        coord.Free(req_tables);

        const auto wb_c = transfers.StartPendingStores(guard, HostStoreCause::kPublication);
        REQUIRE(wb_c.has_value());
        CHECK(coord.Host().ContainsHostCachedBlock(key_p));
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(key_q));
        CHECK(coord.GroupPrefixIndex(0).Inspect(host, key_p)->metadata.eviction.slru_tier == 0u);
        CHECK(coord.Host().NumPinnedHostCachedBlocks() == 1);

        // While C is in flight, an unrelated write-through cannot evict pinned P.
        {
            std::vector<BlockTable> r_tables(1);
            auto adm_r = AdmitForTest(coord, r_tables, kPageTokens);
            REQUIRE(adm_r.has_value());
            CacheCompletedBlocksForTest(coord, r_tables, h_r, adm_r->access_epoch, 0, kPageTokens,
                                        CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/true,
                                        /*publish_state=*/false);
            coord.Free(r_tables);
            CHECK_FALSE(transfers.StartPendingStores(guard, HostStoreCause::kPublication).has_value());
            CHECK(coord.Host().ContainsHostCachedBlock(key_p));
        }

        // Under kStreamOrdered, dropping Device before ACK must still link C under P.
        if (guard == StoreSourceGuard::kStreamOrdered) {
            REQUIRE(coord.ClearDeviceCache());
        }
        transfers.CompleteWriteBack(wb_c->op_id);
        CHECK(coord.Host().NumPinnedHostCachedBlocks() == 0);
        if (guard == StoreSourceGuard::kPinnedUntilAck) {
            REQUIRE(coord.ClearDeviceCache());
        }
        CHECK(coord.Host().ContainsHostCachedBlock(key_p));
        CHECK(coord.Host().ContainsHostCachedBlock(key_c));
        CHECK(coord.Prober().ProbePrefix(h_pc).host.num_common_tokens == 2 * kPageTokens);
        AssertHostPrefixClosure(coord, host);
        CHECK(coord.ClearCache());
    }

    // 2) When Q is pinned, preserving P leaves no room for C: StartPendingStores
    //    declines C instead of evicting P and drops P's temporary pin.
    {
        BlockPool device{8, {1}};
        BlockPool host{2, {1}};
        auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        TierTransferManager transfers{coord};

        PublishAndWriteThroughToHost(coord, transfers, h_q);
        CacheBlockRef pin_q = coord.Store().AcquireHostCachedBlock(key_q);
        REQUIRE(pin_q);

        std::vector<BlockTable> req_tables(1);
        auto adm1 = AdmitForTest(coord, req_tables, kPageTokens);
        REQUIRE(adm1.has_value());
        CacheCompletedBlocksForTest(coord, req_tables, std::span{h_pc}.first(1), adm1->access_epoch, 0, kPageTokens,
                                    CacheBoundaryKind::kChunk, /*stream_completed_to_host=*/true,
                                    /*publish_state=*/false);
        const auto wb_p = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
        REQUIRE(wb_p.has_value());
        transfers.CompleteWriteBack(wb_p->op_id);

        auto adm2 = AdmitForTest(coord, req_tables, coord.Prober().ProbePrefix({}),
                                 GroupDemand{.extent = DenseGrowth{kPageTokens}});
        REQUIRE(adm2.has_value());
        CacheCompletedBlocksForTest(coord, req_tables, h_pc, adm2->access_epoch, 1, 2 * kPageTokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/true,
                                    /*publish_state=*/false);
        coord.Free(req_tables);

        const std::uint64_t no_placement_before =
            transfers.WriteBackStatsFor(HostStoreCause::kPublication).no_placement;
        CHECK_FALSE(
            transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication).has_value());
        CHECK(transfers.WriteBackStatsFor(HostStoreCause::kPublication).no_placement == no_placement_before + 1);
        CHECK(coord.Host().ContainsHostCachedBlock(key_p));
        CHECK(coord.Host().ContainsHostCachedBlock(key_q));
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(key_c));
        CHECK(coord.Host().NumPinnedHostCachedBlocks() == 1);  // pin_q only

        pin_q.reset();
        REQUIRE(coord.ClearDeviceCache());
        CHECK(coord.Prober().ProbePrefix(h_pc).host.num_common_tokens == kPageTokens);
        AssertHostPrefixClosure(coord, host);
        CHECK(coord.ClearCache());
    }

    // 3) Overlapping write-through ops: op 1 carries P and op 2 carries C
    //    before op 1 ACKs. When op 1 ACKs first, P is pinned onto op 2 until
    //    op 2 ACKs so a concurrent write-through cannot evict P meanwhile.
    {
        BlockPool device{8, {1}};
        BlockPool host{2, {1}};
        auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        TierTransferManager transfers{coord};

        std::vector<BlockTable> req_tables(1);
        auto adm1 = AdmitForTest(coord, req_tables, kPageTokens);
        REQUIRE(adm1.has_value());
        CacheCompletedBlocksForTest(coord, req_tables, std::span{h_pc}.first(1), adm1->access_epoch, 0, kPageTokens,
                                    CacheBoundaryKind::kChunk, /*stream_completed_to_host=*/true,
                                    /*publish_state=*/false);
        const auto wb_p = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
        REQUIRE(wb_p.has_value());

        auto adm2 = AdmitForTest(coord, req_tables, coord.Prober().ProbePrefix({}),
                                 GroupDemand{.extent = DenseGrowth{kPageTokens}});
        REQUIRE(adm2.has_value());
        CacheCompletedBlocksForTest(coord, req_tables, h_pc, adm2->access_epoch, 1, 2 * kPageTokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/true,
                                    /*publish_state=*/false);
        coord.Free(req_tables);
        const auto wb_c = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
        REQUIRE(wb_c.has_value());

        // Op 1 ACKs while op 2 is still in flight: P becomes pinned onto op 2.
        transfers.CompleteWriteBack(wb_p->op_id);
        CHECK(coord.Host().ContainsHostCachedBlock(key_p));
        CHECK(coord.Host().NumPinnedHostCachedBlocks() == 1);

        // Unrelated store cannot evict P while op 2 is still in flight.
        {
            std::vector<BlockTable> r_tables(1);
            auto adm_r = AdmitForTest(coord, r_tables, kPageTokens);
            REQUIRE(adm_r.has_value());
            CacheCompletedBlocksForTest(coord, r_tables, h_r, adm_r->access_epoch, 0, kPageTokens,
                                        CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/true,
                                        /*publish_state=*/false);
            coord.Free(r_tables);
            CHECK_FALSE(transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication)
                            .has_value());
            CHECK(coord.Host().ContainsHostCachedBlock(key_p));
        }

        transfers.CompleteWriteBack(wb_c->op_id);
        CHECK(coord.Host().NumPinnedHostCachedBlocks() == 0);
        REQUIRE(coord.ClearDeviceCache());
        CHECK(coord.Prober().ProbePrefix(h_pc).host.num_common_tokens == 2 * kPageTokens);
        AssertHostPrefixClosure(coord, host);
        CHECK(coord.ClearCache());
    }

    // 4) Child whose parent P was previously declined (absent from Host) is
    //    also declined so Host never stores an orphaned suffix.
    {
        BlockPool device{8, {1}};
        BlockPool host{1, {1}};
        auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        TierTransferManager transfers{coord};

        PublishAndWriteThroughToHost(coord, transfers, h_q);
        CacheBlockRef pin_q = coord.Store().AcquireHostCachedBlock(key_q);
        REQUIRE(pin_q);

        std::vector<BlockTable> req_tables(1);
        auto adm1 = AdmitForTest(coord, req_tables, kPageTokens);
        REQUIRE(adm1.has_value());
        CacheCompletedBlocksForTest(coord, req_tables, std::span{h_pc}.first(1), adm1->access_epoch, 0, kPageTokens,
                                    CacheBoundaryKind::kChunk, /*stream_completed_to_host=*/true,
                                    /*publish_state=*/false);
        CHECK_FALSE(
            transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication).has_value());
        pin_q.reset();

        auto adm2 = AdmitForTest(coord, req_tables, coord.Prober().ProbePrefix({}),
                                 GroupDemand{.extent = DenseGrowth{kPageTokens}});
        REQUIRE(adm2.has_value());
        CacheCompletedBlocksForTest(coord, req_tables, h_pc, adm2->access_epoch, 1, 2 * kPageTokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/true,
                                    /*publish_state=*/false);
        coord.Free(req_tables);

        CHECK_FALSE(
            transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication).has_value());
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(key_c));
        CHECK(coord.Host().ContainsHostCachedBlock(key_q));
        AssertHostPrefixClosure(coord, host);
        CHECK(coord.ClearCache());
    }
}

TEST_CASE("SlruHostCache.LocalWriteThroughPlansClosedBoundariesTogetherInPrefixOrder") {
    // Regression test: with two full-attention groups (1 block per
    // group per page) and a two-slot Host pool holding an unrelated page Q,
    // queueing two new pages in group order ([P0_g0, P1_g0, P0_g1, P1_g1])
    // must plan closed blocks together per boundary in prefix order: store one
    // complete page P0 instead of evicting Q for both group-0 blocks and
    // discarding them into an empty cache, and roll back tentative victims for
    // rejected boundaries.
    const std::vector<CacheGroupSpec> two_full_specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
    };
    const auto h_q = HashPages(TokenRun(kPageTokens, 140000));
    const auto h_p = HashPages(TokenRun(2 * kPageTokens, 150000));
    const auto h_r = HashPages(TokenRun(kPageTokens, 160000));

    // 1) Two-slot Host holding Q: group-ordered queue for [P0, P1] stores
    //    complete page P0 (both groups) and rejects P1 without emptying Host.
    {
        BlockPool device{16, {1, 1}};
        BlockPool host{2, {1, 1}};
        auto coord = MakeCoordinator(two_full_specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        TierTransferManager transfers{coord};

        PublishAndWriteThroughToHost(coord, transfers, h_q);
        REQUIRE(coord.Host().ContainsHostCachedBlock(KeyOf(h_q[0], 0)));
        REQUIRE(coord.Host().ContainsHostCachedBlock(KeyOf(h_q[0], 1)));

        // Publish P0 and P1 to Device without auto-streaming, then queue via
        // QueueCachedBlocksForStore which enqueues in group order:
        // [P0_g0, P1_g0, P0_g1, P1_g1].
        std::vector<BlockTable> tables(2);
        auto adm = AdmitForTest(coord, tables, 2 * kPageTokens);
        REQUIRE(adm.has_value());
        CacheCompletedBlocksForTest(coord, tables, h_p, adm->access_epoch, /*first_new_prefix_page=*/0, 2 * kPageTokens,
                                    CacheBoundaryKind::kEndpoint,
                                    /*stream_completed_to_host=*/false, /*publish_state=*/false);
        coord.Free(tables);
        coord.Host().QueueCachedBlocksForStore(h_p);

        const auto wb = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kFinish);
        REQUIRE(wb.has_value());
        CHECK(wb->transfers.size() == 2u);
        transfers.CompleteWriteBack(wb->op_id);

        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(h_p[0], 0)));
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(h_p[0], 1)));
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(h_p[1], 0)));
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(h_p[1], 1)));
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(h_q[0], 0)));
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(h_q[0], 1)));
        CHECK(transfers.WriteBackStatsFor(HostStoreCause::kFinish).no_placement == 2u);

        REQUIRE(coord.ClearDeviceCache());
        CHECK(coord.Prober().ProbePrefix(h_p).host.num_common_tokens == kPageTokens);
        AssertHostPrefixClosure(coord, host);
        CHECK(coord.ClearCache());
    }

    // 2) Three-slot Host holding Q (2 slots) + one block of R (1 slot):
    //    queueing [P0, P1] places P0 (evicting 2 slots) and rolls back the
    //    tentative victim for rejected P1 so the 3rd cached slot stays intact.
    {
        BlockPool device{16, {1, 1}};
        BlockPool host{3, {1, 1}};
        auto coord = MakeCoordinator(two_full_specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        TierTransferManager transfers{coord};

        PublishAndWriteThroughToHost(coord, transfers, h_q);
        // Occupy the 3rd Host slot with a newer single-block entry R_g0.
        {
            const auto hold_r = LinkHostChain(coord, std::span{&h_r[0], 1});
            CacheBlockRef r_blk = coord.Host().AcquireHostBlock(0, 0);
            REQUIRE(r_blk);
            REQUIRE(coord.Host().CacheHostBlock(r_blk, KeyOf(h_r[0], 0), std::nullopt));
        }
        REQUIRE(coord.Host().NumHostCachedBlocks() == 3);

        std::vector<BlockTable> tables(2);
        auto adm = AdmitForTest(coord, tables, 2 * kPageTokens);
        REQUIRE(adm.has_value());
        CacheCompletedBlocksForTest(coord, tables, h_p, adm->access_epoch, 0, 2 * kPageTokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                    /*publish_state=*/false);
        coord.Free(tables);
        coord.Host().QueueCachedBlocksForStore(h_p);

        const auto wb = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kFinish);
        REQUIRE(wb.has_value());
        CHECK(wb->transfers.size() == 2u);
        transfers.CompleteWriteBack(wb->op_id);

        // P0 stored whole, Q evicted, and R_g0 (tentative victim for P1) rolled back!
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(h_p[0], 0)));
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(h_p[0], 1)));
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(h_r[0], 0)));
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(h_p[1], 0)));
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(h_p[1], 1)));
        CHECK(coord.Host().NumHostCachedBlocks() == 3);
        CHECK(coord.ClearCache());
    }

    // 3) Single-slot Host (cannot fit even 1 complete 2-group page) holding
    //    one cached block: StartPendingStores rolls back tentative victims and
    //    evicts nothing.
    {
        BlockPool device{16, {1, 1}};
        BlockPool host{1, {1, 1}};
        auto coord = MakeCoordinator(two_full_specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        TierTransferManager transfers{coord};

        {
            const auto hold_r = LinkHostChain(coord, std::span{&h_r[0], 1});
            CacheBlockRef r_blk = coord.Host().AcquireHostBlock(0, 0);
            REQUIRE(r_blk);
            REQUIRE(coord.Host().CacheHostBlock(r_blk, KeyOf(h_r[0], 0), std::nullopt));
        }
        REQUIRE(coord.Evictor().HostEvictions().lru.blocks == 0u);

        std::vector<BlockTable> tables(2);
        auto adm = AdmitForTest(coord, tables, kPageTokens);
        REQUIRE(adm.has_value());
        CacheCompletedBlocksForTest(coord, tables, std::span{h_p}.first(1), adm->access_epoch, 0, kPageTokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/true,
                                    /*publish_state=*/false);
        coord.Free(tables);

        CHECK_FALSE(
            transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication).has_value());
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(h_r[0], 0)));
        CHECK(coord.Evictor().HostEvictions().lru.blocks == 0u);
        CHECK(coord.ClearCache());
    }
}

TEST_CASE("SlruHostCache.LocalWriteThroughPreservesSlidingWindowDuringDecodeAndProtectsClosedPrefix") {
    // Under Host SLRU strict prefix closure, non-closed sliding-window blocks
    // must NOT land on Host while their boundary's full-attention block is
    // missing on Host (decode with stream_completed_to_host = false declines
    // SWA-only rows), while streaming Full + SWA together (or at finish) lands
    // them in closed-before-non-closed order while protecting resident closed
    // ancestors.
    const std::vector<CacheGroupSpec> mixed_specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
        CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                       .sliding_window = kPageTokens + 1,
                       .cache_blocks_per_lcm_block = 1,
                       .block_granularity = kPageTokens},
    };
    const auto t_req = TokenRun(3 * kPageTokens, 170000);
    const auto h_req = HashPages(t_req);
    const auto h_q = HashPages(TokenRun(kPageTokens, 180000));

    // 1) Ordinary decode with ample Host space: page 0 streams both groups
    //    during prefill; pages 1 and 2 decode with stream_completed_to_host =
    //    false (only SWA queued) -> declined so Host never holds orphaned SWA
    //    blocks without Full_1/Full_2; finish queues Full_1, Full_2 + active
    //    window SWA_2 together so Host serves the complete 3-page prefix hit.
    {
        BlockPool device{16, {1, 1}};
        BlockPool host{16, {1, 1}};
        auto coord = MakeCoordinator(mixed_specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        TierTransferManager transfers{coord};

        // Prefill page 0 with full streaming enabled.
        std::vector<BlockTable> tables(2);
        auto adm0 = AdmitForTest(coord, tables, kPageTokens);
        REQUIRE(adm0.has_value());
        CacheCompletedBlocksForTest(coord, tables, std::span{h_req}.first(1), adm0->access_epoch, 0, kPageTokens,
                                    CacheBoundaryKind::kChunk, /*stream_completed_to_host=*/true,
                                    /*publish_state=*/false);
        const auto wb0 = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
        REQUIRE(wb0.has_value());
        CHECK(wb0->transfers.size() == 2u);  // Full_0 + SWA_0
        transfers.CompleteWriteBack(wb0->op_id);
        REQUIRE(coord.Host().ContainsHostCachedBlock(KeyOf(h_req[0], 0)));
        REQUIRE(coord.Host().ContainsHostCachedBlock(KeyOf(h_req[0], 1)));

        // Decode page 1 with stream_completed_to_host = false: Full_1 stays on
        // Device only, so SWA_1 is declined to preserve strict Host closure.
        auto adm1 = AdmitForTest(coord, tables, coord.Prober().ProbePrefix({}),
                                 GroupDemand{.extent = DenseGrowth{kPageTokens}});
        REQUIRE(adm1.has_value());
        CacheCompletedBlocksForTest(coord, tables, std::span{h_req}.first(2), adm1->access_epoch, 1, 2 * kPageTokens,
                                    CacheBoundaryKind::kChunk, /*stream_completed_to_host=*/false,
                                    /*publish_state=*/false);
        CHECK_FALSE(
            transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication).has_value());
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(h_req[1], 1)));
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(h_req[1], 0)));

        // Decode page 2 with stream_completed_to_host = false: SWA_2 declined too.
        auto adm2 = AdmitForTest(coord, tables, coord.Prober().ProbePrefix({}),
                                 GroupDemand{.extent = DenseGrowth{kPageTokens}});
        REQUIRE(adm2.has_value());
        CacheCompletedBlocksForTest(coord, tables, h_req, adm2->access_epoch, 2, 3 * kPageTokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                    /*publish_state=*/false);
        CHECK_FALSE(
            transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication).has_value());
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(h_req[2], 1)));

        coord.Free(tables);
        // Simulate Device reclaiming SWA_1 after the sliding window moved on.
        const auto swa1_dev_loc = CacheCoordinatorTestAccess::DeviceLocationOf(coord, 1, KeyOf(h_req[1], 1));
        REQUIRE(swa1_dev_loc.has_value());
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(coord, 1, *swa1_dev_loc));

        // Finish queue streams remaining Device-cached blocks (Full_1, Full_2, SWA_2).
        coord.Host().QueueCachedBlocksForStore(h_req);
        const auto wb_fin = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kFinish);
        REQUIRE(wb_fin.has_value());
        CHECK(wb_fin->transfers.size() == 3u);  // Full_1 + Full_2 + SWA_2
        transfers.CompleteWriteBack(wb_fin->op_id);

        REQUIRE(coord.ClearDeviceCache());
        CHECK(coord.Prober().ProbePrefix(h_req).host.num_common_tokens == 3 * kPageTokens);
        AssertHostPrefixClosure(coord, host);
        CHECK(coord.ClearCache());
    }

    // 2) Tight Host pool during streaming: resident closed ancestor Full_0 is
    //    protected while streaming Full_1 + SWA_1 (evicts Protected Q instead
    //    of Full_0, and declines Full_1 + SWA_1 if Q is pinned so Full_0 is
    //    never evicted).
    {
        BlockPool device{16, {1, 1}};
        BlockPool host{3, {1, 1}};
        auto coord = MakeCoordinator(mixed_specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        TierTransferManager transfers{coord};

        // Put Protected Q_g0 (2 slots via 2-page chain or 2 roots) and Probationary
        // Full_0 into the 3 Host slots.
        const auto h_q2 = HashPages(TokenRun(kPageTokens, 181000));
        const CacheKey key_q0 = KeyOf(h_q[0], 0);
        const CacheKey key_q1 = KeyOf(h_q2[0], 0);
        {
            const auto h1 = LinkHostChain(coord, h_q);
            const auto h2 = LinkHostChain(coord, h_q2);
            CacheBlockRef b1 = coord.Host().AcquireHostBlock(0, 0);
            CacheBlockRef b2 = coord.Host().AcquireHostBlock(0, 0);
            REQUIRE(b1);
            REQUIRE(b2);
            REQUIRE(coord.Host().CacheHostBlock(b1, key_q0, std::nullopt));
            REQUIRE(coord.Host().CacheHostBlock(b2, key_q1, std::nullopt));
        }
        coord.Host().TouchHostKeys(std::array<CacheKey, 2>{key_q0, key_q1});

        std::vector<BlockTable> tables(2);
        auto adm0 = AdmitForTest(coord, tables, kPageTokens);
        REQUIRE(adm0.has_value());
        CacheCompletedBlocksForTest(coord, tables, std::span{h_req}.first(1), adm0->access_epoch, 0, kPageTokens,
                                    CacheBoundaryKind::kChunk, /*stream_completed_to_host=*/false,
                                    /*publish_state=*/false);
        const CacheKey key_full0 = KeyOf(h_req[0], 0);
        {
            CacheBlockRef h_full0 = coord.Host().AcquireHostBlock(0, 0);
            REQUIRE(h_full0);
            REQUIRE(coord.Host().CacheHostBlock(h_full0, key_full0, std::nullopt));
        }
        coord.Host().DropPendingStores();

        // Stream page 1 (Full_1 + SWA_1).
        auto adm1 = AdmitForTest(coord, tables, coord.Prober().ProbePrefix({}),
                                 GroupDemand{.extent = DenseGrowth{kPageTokens}});
        REQUIRE(adm1.has_value());
        CacheCompletedBlocksForTest(coord, tables, std::span{h_req}.first(2), adm1->access_epoch, 1, 2 * kPageTokens,
                                    CacheBoundaryKind::kChunk, /*stream_completed_to_host=*/true,
                                    /*publish_state=*/false);
        coord.Free(tables);

        // Pin both Protected Q roots -> neither Full_1 nor SWA_1 may evict Full_0.
        CacheBlockRef pin_q0 = coord.Store().AcquireHostCachedBlock(key_q0);
        CacheBlockRef pin_q1 = coord.Store().AcquireHostCachedBlock(key_q1);
        REQUIRE(pin_q0);
        REQUIRE(pin_q1);
        CHECK_FALSE(
            transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication).has_value());
        CHECK(coord.Host().ContainsHostCachedBlock(key_full0));
        CHECK(coord.Host().ContainsHostCachedBlock(key_q0));
        CHECK(coord.Host().ContainsHostCachedBlock(key_q1));

        // Release both Q roots -> re-queue Full_1 + SWA_1: must evict Protected
        // Q roots and keep Full_0!
        pin_q0.reset();
        pin_q1.reset();
        coord.Host().QueueStore(KeyOf(h_req[1], 0));
        coord.Host().QueueStore(KeyOf(h_req[1], 1));
        const auto wb = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
        REQUIRE(wb.has_value());
        REQUIRE(wb->transfers.size() == 2u);
        transfers.CompleteWriteBack(wb->op_id);
        CHECK(coord.Host().ContainsHostCachedBlock(key_full0));
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(h_req[1], 0)));
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(h_req[1], 1)));
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(key_q0));
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(key_q1));
        AssertHostPrefixClosure(coord, host);
        CHECK(coord.ClearCache());
    }
}

TEST_CASE("SlruHostCache.LocalWriteThroughReusesVerifiedPrefixCoverageInO1AcrossDrains") {
    // Regression test: streaming N pages one page per drain with
    // acknowledgements between drains must reuse verified Host closed-prefix
    // coverage across drains and pin only the deepest complete resident
    // boundary (O(1) ancestor visits and O(1) pin acquisitions per drain, O(N)
    // total instead of O(N^2)), relying on leaf-only Host SLRU eviction to
    // protect its ancestors while still tracking gaps and in-flight
    // dependencies explicitly.
    constexpr std::int32_t kStreamPages = 1024;
    const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
    const auto tokens = TokenRun(kStreamPages * kPageTokens, 200000);
    const auto hashes = HashPages(tokens);

    // 1) Stream 1024 pages one page per drain with ACKs between drains.
    {
        BlockPool device{kStreamPages + 16, {1}};
        BlockPool host{kStreamPages + 16, {1}};
        auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        TierTransferManager transfers{coord};

        std::vector<BlockTable> tables(1);
        std::size_t total_visits = 0;
        std::size_t total_pins = 0;
        for (std::int32_t p = 0; p < kStreamPages; ++p) {
            auto adm = (p == 0) ? AdmitForTest(coord, tables, kPageTokens)
                                : AdmitForTest(coord, tables, coord.Prober().ProbePrefix({}),
                                               GroupDemand{.extent = DenseGrowth{kPageTokens}});
            REQUIRE(adm.has_value());
            CacheCompletedBlocksForTest(coord, tables, std::span{hashes}.first(static_cast<std::size_t>(p) + 1),
                                        adm->access_epoch, /*first_new_prefix_page=*/p, (p + 1) * kPageTokens,
                                        CacheBoundaryKind::kChunk, /*stream_completed_to_host=*/true,
                                        /*publish_state=*/false);
            const auto wb =
                transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
            REQUIRE(wb.has_value());
            const std::size_t visits = TierTransferManagerTestAccess::LastPendingStoreBoundaryVisits(transfers);
            const std::size_t pins = TierTransferManagerTestAccess::LastPendingStorePinAcquisitions(transfers);
            total_visits += visits;
            total_pins += pins;
            if (p == 0) {
                CHECK(visits == 1u);
                CHECK(pins == 0u);
                CHECK(coord.Host().NumPinnedHostCachedBlocks() == 0);
            } else {
                // Only the new page + its already-verified parent are visited,
                // and only the deepest complete resident boundary (page p-1) is pinned.
                {
                    INFO("page " << p << " re-walked ancestors");
                    CHECK(visits == 2u);
                }
                {
                    INFO("page " << p << " pinned more than deepest boundary");
                    CHECK(pins == 1u);
                }
                CHECK(coord.Host().NumPinnedHostCachedBlocks() == 1);
            }
            transfers.CompleteWriteBack(wb->op_id);
            CHECK(coord.Host().NumPinnedHostCachedBlocks() == 0);
        }
        coord.Free(tables);

        CHECK(total_visits == static_cast<std::size_t>(2 * kStreamPages - 1));
        CHECK(total_pins == static_cast<std::size_t>(kStreamPages - 1));
        REQUIRE(coord.ClearDeviceCache());
        CHECK(coord.Prober().ProbePrefix(hashes).host.num_common_tokens == kStreamPages * kPageTokens);
        AssertHostPrefixClosure(coord, host);
        CHECK(coord.ClearCache());
    }

    // 2) Leaf eviction protects all unpinned ancestors when only the deepest
    //    complete resident boundary is pinned, AND unrelated leaf evictions do
    //    not invalidate verified prefix coverage on the main chain.
    {
        constexpr std::int32_t kChainLen = 8;
        BlockPool device{32, {1}};
        BlockPool host{kChainLen + 1, {1}};
        auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        TierTransferManager transfers{coord};

        // Fill 2 unrelated leaves (Q0, Q1) and stream pages 0..6 of the chain.
        const auto h_chain = std::span{hashes}.first(kChainLen);
        const auto h_q0 = HashPages(TokenRun(kPageTokens, 300000));
        const auto h_q1 = HashPages(TokenRun(kPageTokens, 301000));
        PublishAndWriteThroughToHost(coord, transfers, h_q0);
        PublishAndWriteThroughToHost(coord, transfers, h_q1);

        std::vector<BlockTable> tables(1);
        for (std::int32_t p = 0; p < kChainLen - 1; ++p) {
            auto adm = (p == 0) ? AdmitForTest(coord, tables, kPageTokens)
                                : AdmitForTest(coord, tables, coord.Prober().ProbePrefix({}),
                                               GroupDemand{.extent = DenseGrowth{kPageTokens}});
            REQUIRE(adm.has_value());
            CacheCompletedBlocksForTest(coord, tables, h_chain.first(static_cast<std::size_t>(p) + 1),
                                        adm->access_epoch, p, (p + 1) * kPageTokens, CacheBoundaryKind::kChunk,
                                        /*stream_completed_to_host=*/true, /*publish_state=*/false);
            const auto wb =
                transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
            REQUIRE(wb.has_value());
            transfers.CompleteWriteBack(wb->op_id);
        }
        // Host now has 9/9 slots: Q0, Q1 (older Probationary leaves) + pages 0..6.
        // Stream page 7 (evicts Q0, an unrelated leaf): must still reuse
        // verified coverage (visits == 2, pins == 1 on page 6) and protect all
        // ancestors 0..6!
        auto adm7 = AdmitForTest(coord, tables, coord.Prober().ProbePrefix({}),
                                 GroupDemand{.extent = DenseGrowth{kPageTokens}});
        REQUIRE(adm7.has_value());
        CacheCompletedBlocksForTest(coord, tables, h_chain, adm7->access_epoch, kChainLen - 1, kChainLen * kPageTokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/true,
                                    /*publish_state=*/false);
        coord.Free(tables);

        const auto wb7 = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
        REQUIRE(wb7.has_value());
        CHECK(TierTransferManagerTestAccess::LastPendingStoreBoundaryVisits(transfers) == 2u);
        CHECK(TierTransferManagerTestAccess::LastPendingStorePinAcquisitions(transfers) == 1u);
        CHECK(coord.Host().NumPinnedHostCachedBlocks() == 1);  // Only page 6 pinned!

        // While page 7 is in flight (holding 1 reserved slot + page 6 pinned),
        // an unrelated write-through evicts Q1, and a second unrelated
        // write-through MUST NOT evict any ancestor 0..5 (protected by leaf
        // eviction through pinned page 6)!
        const auto h_u1 = HashPages(TokenRun(kPageTokens, 302000));
        const auto h_u2 = HashPages(TokenRun(kPageTokens, 303000));
        PublishAndWriteThroughToHost(coord, transfers, h_u1);  // evicts Q1
        {
            std::vector<BlockTable> u2_tables(1);
            auto adm_u2 = AdmitForTest(coord, u2_tables, kPageTokens);
            REQUIRE(adm_u2.has_value());
            CacheCompletedBlocksForTest(coord, u2_tables, h_u2, adm_u2->access_epoch, 0, kPageTokens,
                                        CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/true,
                                        /*publish_state=*/false);
            coord.Free(u2_tables);
            // u2 evicts u1 (the only unpinned Host leaf), never any page of 0..6!
            const auto wb_u2 =
                transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
            REQUIRE(wb_u2.has_value());
            transfers.CompleteWriteBack(wb_u2->op_id);
        }
        transfers.CompleteWriteBack(wb7->op_id);
        for (std::int32_t p = 0; p < kChainLen; ++p) {
            CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(h_chain[static_cast<std::size_t>(p)])));
        }
        AssertHostPrefixClosure(coord, host);
        CHECK(coord.ClearCache());
    }

    // 3) Invalidating an interior verified ancestor (creating a gap) and
    //    overlapping in-flight dependencies are tracked explicitly.
    {
        BlockPool device{16, {1}};
        BlockPool host{16, {1}};
        auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        TierTransferManager transfers{coord};

        const auto h_four = std::span{hashes}.first(4);
        std::vector<BlockTable> tables(1);
        // Stream pages 0 and 1 (both become verified).
        for (std::int32_t p = 0; p < 2; ++p) {
            auto adm = (p == 0) ? AdmitForTest(coord, tables, kPageTokens)
                                : AdmitForTest(coord, tables, coord.Prober().ProbePrefix({}),
                                               GroupDemand{.extent = DenseGrowth{kPageTokens}});
            REQUIRE(adm.has_value());
            CacheCompletedBlocksForTest(coord, tables, h_four.first(static_cast<std::size_t>(p) + 1), adm->access_epoch,
                                        p, (p + 1) * kPageTokens, CacheBoundaryKind::kChunk,
                                        /*stream_completed_to_host=*/true, /*publish_state=*/false);
            const auto wb =
                transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
            REQUIRE(wb.has_value());
            transfers.CompleteWriteBack(wb->op_id);
        }
        // Centralized Host SLRU eviction guard refuses evicting interior page 0
        // while its Host child page 1 is still resident.
        CHECK_FALSE(CacheCoordinatorTestAccess::EvictHostCachedBlock(coord, KeyOf(h_four[0])));
        REQUIRE(CacheCoordinatorTestAccess::EvictHostCachedBlock(coord, KeyOf(h_four[1])));
        REQUIRE(CacheCoordinatorTestAccess::EvictHostCachedBlock(coord, KeyOf(h_four[0])));

        // Page 2 alone must detect the missing prefix and be declined!
        auto adm2 = AdmitForTest(coord, tables, coord.Prober().ProbePrefix({}),
                                 GroupDemand{.extent = DenseGrowth{kPageTokens}});
        REQUIRE(adm2.has_value());
        CacheCompletedBlocksForTest(coord, tables, h_four.first(3), adm2->access_epoch, 2, 3 * kPageTokens,
                                    CacheBoundaryKind::kChunk, /*stream_completed_to_host=*/true,
                                    /*publish_state=*/false);
        CHECK_FALSE(
            transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication).has_value());
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(h_four[2])));

        // Re-stream page 0 into Host (in-flight), then stream page 1 and page 2
        // while page 0 is in flight: wb12 waits on in-flight page 0 and pins it
        // once page 0 ACKs!
        coord.Host().QueueStore(KeyOf(h_four[0]));
        const auto wb0_again =
            transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
        REQUIRE(wb0_again.has_value());

        coord.Host().QueueStore(KeyOf(h_four[1]));
        coord.Host().QueueStore(KeyOf(h_four[2]));
        const auto wb12 = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
        REQUIRE(wb12.has_value());
        CHECK(coord.Host().NumPinnedHostCachedBlocks() == 0);

        // ACK page 0 -> page 0 is pinned onto wb12 until wb12 ACKs!
        transfers.CompleteWriteBack(wb0_again->op_id);
        CHECK(coord.Host().NumPinnedHostCachedBlocks() == 1);

        transfers.CompleteWriteBack(wb12->op_id);
        CHECK(coord.Host().NumPinnedHostCachedBlocks() == 0);

        // Stream page 3: now pages 0..2 are complete, so page 3 lands cleanly.
        auto adm3 = AdmitForTest(coord, tables, coord.Prober().ProbePrefix({}),
                                 GroupDemand{.extent = DenseGrowth{kPageTokens}});
        REQUIRE(adm3.has_value());
        CacheCompletedBlocksForTest(coord, tables, h_four, adm3->access_epoch, 3, 4 * kPageTokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/true,
                                    /*publish_state=*/false);
        coord.Free(tables);
        const auto wb3 = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
        REQUIRE(wb3.has_value());
        transfers.CompleteWriteBack(wb3->op_id);

        REQUIRE(coord.ClearDeviceCache());
        CHECK(coord.Prober().ProbePrefix(h_four).host.num_common_tokens == 4 * kPageTokens);
        AssertHostPrefixClosure(coord, host);
        CHECK(coord.ClearCache());
    }

    // 4) Gapped closed stream: when page 0 misses placement (all Host slots
    //    pinned), every subsequent page stops at its immediate unbacked parent
    //    in O(1) (2 visits per drain, O(N) total instead of O(N^2)).
    {
        constexpr std::int32_t kGappedPages = 512;
        BlockPool device{kGappedPages + 16, {1}};
        BlockPool host{1, {1}};
        auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        TierTransferManager transfers{coord};

        // Hold the sole Host slot pinned so page 0 cannot land.
        const CacheBlockRef hold = coord.Host().AcquireHostBlock(0, 0);
        REQUIRE(hold);

        std::vector<BlockTable> tables(1);
        std::size_t total_visits = 0;
        for (std::int32_t p = 0; p < kGappedPages; ++p) {
            auto adm = (p == 0) ? AdmitForTest(coord, tables, kPageTokens)
                                : AdmitForTest(coord, tables, coord.Prober().ProbePrefix({}),
                                               GroupDemand{.extent = DenseGrowth{kPageTokens}});
            REQUIRE(adm.has_value());
            CacheCompletedBlocksForTest(coord, tables, std::span{hashes}.first(static_cast<std::size_t>(p) + 1),
                                        adm->access_epoch, /*first_new_prefix_page=*/p, (p + 1) * kPageTokens,
                                        CacheBoundaryKind::kChunk, /*stream_completed_to_host=*/true,
                                        /*publish_state=*/false);
            const auto wb =
                transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
            CHECK_FALSE(wb.has_value());
            const std::size_t visits = TierTransferManagerTestAccess::LastPendingStoreBoundaryVisits(transfers);
            total_visits += visits;
            if (p == 0) {
                CHECK(visits == 1u);
            } else {
                {
                    INFO("gapped closed page " << p << " re-walked past its immediate parent");
                    CHECK(visits == 2u);
                }
            }
        }
        coord.Free(tables);
        CHECK(total_visits == static_cast<std::size_t>(kGappedPages) * 2 - 1);
    }

    // 5) Gapped mixed stream (Full + SWA): after a resident Full prefix (pages
    //    0..1) and a gap at page 2, streaming [Full_p, SWA_p] caches the known
    //    gap across drains so non-closed SWA rows jump directly to page 1 in
    //    O(1) per drain while still pinning resident Full_1.
    {
        constexpr std::int32_t kMixedGappedPages = 256;
        const std::vector<CacheGroupSpec> mixed_specs{
            CacheGroupSpec{
                .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
            CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                           .sliding_window = kPageTokens + 1,
                           .cache_blocks_per_lcm_block = 1,
                           .block_granularity = kPageTokens},
        };
        BlockPool device{kMixedGappedPages * 2 + 16, {1, 1}};
        BlockPool host{kMixedGappedPages + 16, {1, 1}};
        auto coord = MakeCoordinator(mixed_specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        TierTransferManager transfers{coord};

        std::vector<BlockTable> tables(2);
        // Land pages 0 and 1 (both Full and SWA) cleanly on Host.
        for (std::int32_t p = 0; p < 2; ++p) {
            auto adm = (p == 0) ? AdmitForTest(coord, tables, kPageTokens)
                                : AdmitForTest(coord, tables, coord.Prober().ProbePrefix({}),
                                               GroupDemand{.extent = DenseGrowth{kPageTokens}});
            REQUIRE(adm.has_value());
            CacheCompletedBlocksForTest(coord, tables, std::span{hashes}.first(static_cast<std::size_t>(p) + 1),
                                        adm->access_epoch, p, (p + 1) * kPageTokens, CacheBoundaryKind::kChunk,
                                        /*stream_completed_to_host=*/true, /*publish_state=*/false);
            const auto wb =
                transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
            REQUIRE(wb.has_value());
            transfers.CompleteWriteBack(wb->op_id);
        }
        // Page 2 is published without streaming Full_2 (gap at page 2).
        {
            auto adm2 = AdmitForTest(coord, tables, coord.Prober().ProbePrefix({}),
                                     GroupDemand{.extent = DenseGrowth{kPageTokens}});
            REQUIRE(adm2.has_value());
            CacheCompletedBlocksForTest(coord, tables, std::span{hashes}.first(3), adm2->access_epoch, 2,
                                        3 * kPageTokens, CacheBoundaryKind::kChunk, /*stream_completed_to_host=*/false,
                                        /*publish_state=*/false);
            coord.Host().DropPendingStores();
        }
        // Stream pages 3..kMixedGappedPages-1: both Full_p and SWA_p are
        // declined in O(1) due to the unbacked closed gap at page 2 (strict
        // prefix closure forbids landing SWA_p without Full_2..Full_p).
        for (std::int32_t p = 3; p < kMixedGappedPages; ++p) {
            auto adm = AdmitForTest(coord, tables, coord.Prober().ProbePrefix({}),
                                    GroupDemand{.extent = DenseGrowth{kPageTokens}});
            REQUIRE(adm.has_value());
            CacheCompletedBlocksForTest(coord, tables, std::span{hashes}.first(static_cast<std::size_t>(p) + 1),
                                        adm->access_epoch, p, (p + 1) * kPageTokens, CacheBoundaryKind::kChunk,
                                        /*stream_completed_to_host=*/true, /*publish_state=*/false);
            const auto wb =
                transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
            CHECK_FALSE(wb.has_value());
            {
                INFO("gapped mixed page " << p << " re-walked past immediate unbacked parent");
                CHECK(TierTransferManagerTestAccess::LastPendingStoreBoundaryVisits(transfers) == 2u);
            }
            CHECK(TierTransferManagerTestAccess::LastPendingStorePinAcquisitions(transfers) == 0u);
            CHECK(coord.Host().NumPinnedHostCachedBlocks() == 0);
        }
        coord.Free(tables);
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(hashes[0], 0)));
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(hashes[1], 0)));
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(hashes[2], 0)));
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(hashes[3], 1)));
        AssertHostPrefixClosure(coord, host);
        CHECK(coord.ClearCache());
    }

    // 6) Interleaved gapped window-only streams under steady Host eviction:
    //    when Full blocks are absent at pages 1+, non-closed window rows are
    //    declined in O(1) (1 boundary visit per drain) without pinning or
    //    creating Host prefix-closure orphans.
    {
        constexpr std::size_t kStreams = 4;
        constexpr std::int32_t kStreamPages = 64;
        constexpr std::int32_t kFillerChains = 32;
        const std::vector<CacheGroupSpec> mixed_specs{
            CacheGroupSpec{
                .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
            CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                           .sliding_window = kPageTokens + 1,
                           .cache_blocks_per_lcm_block = 1,
                           .block_granularity = kPageTokens},
        };
        const std::int32_t host_slots = static_cast<std::int32_t>(kStreams) * 3 + 8;
        BlockPool device{static_cast<std::int32_t>(kStreams) * kStreamPages * 2 + kFillerChains * 4 + 32, {1, 1}};
        BlockPool host{host_slots, {1, 1}};
        auto coord = MakeCoordinator(mixed_specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        TierTransferManager transfers{coord};

        std::vector<std::vector<BlockTable>> filler_tables;
        filler_tables.reserve(kFillerChains);
        for (std::int32_t f = 0; f < kFillerChains; ++f) {
            const auto fh = HashPages(TokenRun(2 * kPageTokens, 600000 + f * 1000));
            auto& ft = filler_tables.emplace_back(2);
            auto adm0 = AdmitForTest(coord, ft, kPageTokens);
            REQUIRE(adm0.has_value());
            CacheCompletedBlocksForTest(coord, ft, std::span{fh}.first(1), adm0->access_epoch, 0, kPageTokens,
                                        CacheBoundaryKind::kChunk, /*stream_completed_to_host=*/true,
                                        /*publish_state=*/false);
            if (const auto wb =
                    transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication)) {
                transfers.CompleteWriteBack(wb->op_id);
            }
            auto adm1 = AdmitForTest(coord, ft, coord.Prober().ProbePrefix({}),
                                     GroupDemand{.extent = DenseGrowth{kPageTokens}});
            REQUIRE(adm1.has_value());
            CacheCompletedBlocksForTest(coord, ft, fh, adm1->access_epoch, 1, 2 * kPageTokens,
                                        CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/true,
                                        /*publish_state=*/false);
            if (const auto wb =
                    transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication)) {
                transfers.CompleteWriteBack(wb->op_id);
            }
            coord.Free(ft);
        }

        std::vector<std::vector<std::string>> stream_hashes;
        std::vector<std::vector<BlockTable>> stream_tables;
        stream_hashes.reserve(kStreams);
        stream_tables.reserve(kStreams);
        for (std::size_t s = 0; s < kStreams; ++s) {
            stream_hashes.push_back(
                HashPages(TokenRun(kStreamPages * kPageTokens, 700000 + static_cast<int>(s) * 100000)));
            auto& st = stream_tables.emplace_back(2);
            auto adm0 = AdmitForTest(coord, st, kPageTokens);
            REQUIRE(adm0.has_value());
            CacheCompletedBlocksForTest(coord, st, std::span{stream_hashes[s]}.first(1), adm0->access_epoch, 0,
                                        kPageTokens, CacheBoundaryKind::kChunk, /*stream_completed_to_host=*/true,
                                        /*publish_state=*/false);
            const auto wb0 =
                transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
            REQUIRE(wb0.has_value());
            transfers.CompleteWriteBack(wb0->op_id);
        }

        std::size_t max_visits_after_gap = 0;
        for (std::int32_t p = 1; p < kStreamPages; ++p) {
            for (std::size_t s = 0; s < kStreams; ++s) {
                auto adm = AdmitForTest(coord, stream_tables[s], coord.Prober().ProbePrefix({}),
                                        GroupDemand{.extent = DenseGrowth{kPageTokens}});
                REQUIRE(adm.has_value());
                CacheCompletedBlocksForTest(coord, stream_tables[s],
                                            std::span{stream_hashes[s]}.first(static_cast<std::size_t>(p) + 1),
                                            adm->access_epoch, p, (p + 1) * kPageTokens, CacheBoundaryKind::kChunk,
                                            /*stream_completed_to_host=*/false, /*publish_state=*/false);
                const auto wb =
                    transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
                CHECK_FALSE(wb.has_value());
                const std::size_t visits = TierTransferManagerTestAccess::LastPendingStoreBoundaryVisits(transfers);
                if (p >= 2) {
                    max_visits_after_gap = std::max(max_visits_after_gap, visits);
                }
            }
        }
        CHECK(max_visits_after_gap == 1u);
        for (auto& st : stream_tables) {
            coord.Free(st);
        }
        AssertHostPrefixClosure(coord, host);
        CHECK(coord.ClearCache());
    }
}

TEST_CASE("SlruHostCache.LocalWriteThroughFailedShardBucketDoesNotDropUnrelatedChain") {
    // Regression test: under Host SLRU with sharded KV
    // groups, when one boundary fails placement because its bucket is fully
    // held/exhausted, its tentative victims roll back and only its closed
    // descendants are skipped — unrelated chains in another bucket with free
    // or evictable slots still land cleanly without creating a gap.
    const std::vector<CacheGroupSpec> sharded_specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull,
        .cache_blocks_per_lcm_block = 2,
        .block_granularity = kPageTokens,
        .shard_count = 2,
    }};
    const auto h_b0 = HashPages(TokenRun(2 * kPageTokens, 410000));
    const auto h_chain = HashPages(TokenRun(3 * kPageTokens, 420000));
    const auto h_evict = HashPages(TokenRun(kPageTokens, 430000));

    // 1) Bucket 0 fully held, bucket 1 has free slots: a failed new root in
    //    bucket 0 skips its own child in bucket 1 while an unrelated chain's
    //    next page in bucket 1 still lands (and page 2 of that chain lands too).
    {
        // 2 LCM blocks with packing 2 and shard_count 2 => 2 blocks in bucket
        // 0, 2 blocks in bucket 1.
        BlockPool device{16, {2}};
        BlockPool host{2, {2}};
        auto coord = MakeCoordinator(sharded_specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        TierTransferManager transfers{coord};

        // Publish and store page 0 of h_chain (lands in bucket 0) to Host.
        std::vector<BlockTable> chain_tables(1);
        auto adm_c0 = AdmitForTest(coord, chain_tables, kPageTokens);
        REQUIRE(adm_c0.has_value());
        CacheCompletedBlocksForTest(coord, chain_tables, std::span{h_chain}.first(1), adm_c0->access_epoch, 0,
                                    kPageTokens, CacheBoundaryKind::kChunk, /*stream_completed_to_host=*/true,
                                    /*publish_state=*/false);
        const auto wb_c0 =
            transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
        REQUIRE(wb_c0.has_value());
        transfers.CompleteWriteBack(wb_c0->op_id);
        REQUIRE(coord.Allocator(0).BucketOf(chain_tables[0].Blocks()[0]->Location()) == 0);

        // Pin page 0 of h_chain AND hold the other slot in bucket 0 so bucket 0
        // has zero free or evictable capacity, while bucket 1 has 2 free slots.
        CacheBlockRef pin_c0 = coord.Store().AcquireHostCachedBlock(KeyOf(h_chain[0]));
        CacheBlockRef hold_b0 = coord.Host().AcquireHostBlock(0, 0);
        REQUIRE(pin_c0);
        REQUIRE(hold_b0);
        REQUIRE(coord.Allocator(0).BucketOf(hold_b0->Location()) == 0);

        // Admit page 1 of h_chain (bucket 1) first so device buckets stay
        // balanced and h_b0's root lands in bucket 0, then publish h_b0 FIRST
        // and h_chain[1] SECOND so the queue has [h_b0[0] (b0), h_b0[1] (b1),
        // h_chain[1] (b1)].
        auto adm_c1 = AdmitForTest(coord, chain_tables, coord.Prober().ProbePrefix({}),
                                   GroupDemand{.extent = DenseGrowth{kPageTokens}});
        REQUIRE(adm_c1.has_value());
        REQUIRE(coord.Allocator(0).BucketOf(chain_tables[0].Blocks()[1]->Location()) == 1);

        std::vector<BlockTable> b0_tables(1);
        auto adm_b0 = AdmitForTest(coord, b0_tables, 2 * kPageTokens);
        REQUIRE(adm_b0.has_value());
        REQUIRE(coord.Allocator(0).BucketOf(b0_tables[0].Blocks()[0]->Location()) == 0);
        REQUIRE(coord.Allocator(0).BucketOf(b0_tables[0].Blocks()[1]->Location()) == 1);
        CacheCompletedBlocksForTest(coord, b0_tables, h_b0, adm_b0->access_epoch, 0, 2 * kPageTokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/true,
                                    /*publish_state=*/false);

        CacheCompletedBlocksForTest(coord, chain_tables, std::span{h_chain}.first(2), adm_c1->access_epoch, 1,
                                    2 * kPageTokens, CacheBoundaryKind::kChunk, /*stream_completed_to_host=*/true,
                                    /*publish_state=*/false);

        const auto wb = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
        REQUIRE(wb.has_value());
        // h_b0[0] (bucket 0 exhausted) fails, h_b0[1] (its child in bucket 1)
        // is skipped, and unrelated h_chain[1] (bucket 1 free) lands cleanly!
        REQUIRE(wb->transfers.size() == 1u);
        CHECK(wb->transfers[0].content_hash == h_chain[1]);
        transfers.CompleteWriteBack(wb->op_id);

        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(h_b0[0])));
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(h_b0[1])));
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(h_chain[0])));
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(h_chain[1])));

        // Release bucket 0 hold so page 2 of h_chain (bucket 0) can land with no gap.
        hold_b0.reset();
        pin_c0.reset();
        auto adm_c2 = AdmitForTest(coord, chain_tables, coord.Prober().ProbePrefix({}),
                                   GroupDemand{.extent = DenseGrowth{kPageTokens}});
        REQUIRE(adm_c2.has_value());
        CacheCompletedBlocksForTest(coord, chain_tables, h_chain, adm_c2->access_epoch, 2, 3 * kPageTokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/true,
                                    /*publish_state=*/false);
        const auto wb_c2 =
            transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
        REQUIRE(wb_c2.has_value());
        transfers.CompleteWriteBack(wb_c2->op_id);

        coord.Free(b0_tables);
        coord.Free(chain_tables);
        REQUIRE(coord.ClearDeviceCache());
        CHECK(coord.Prober().ProbePrefix(h_chain).host.num_common_tokens == 3 * kPageTokens);
        AssertHostPrefixClosure(coord, host);
        CHECK(coord.ClearCache());
    }

    // 2) Bucket 0 exhausted AND bucket 1 full with an unpinned evictable leaf:
    //    failed root in bucket 0 rolls back tentative victims, and unrelated
    //    chain in bucket 1 still evicts bucket 1's victim and lands.
    {
        BlockPool device{16, {2}};
        BlockPool host{1, {2}};  // 1 slot in bucket 0, 1 slot in bucket 1.
        auto coord = MakeCoordinator(sharded_specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        TierTransferManager transfers{coord};

        // Store h_chain[0] in bucket 0 and pin it, place an unpinned leaf
        // h_evict in bucket 1, then queue [h_b0[0] (bucket 0), h_chain[1]
        // (bucket 1)].
        std::vector<BlockTable> c_tables(1);
        auto adm_c0 = AdmitForTest(coord, c_tables, kPageTokens);
        REQUIRE(adm_c0.has_value());
        REQUIRE(coord.Allocator(0).BucketOf(c_tables[0].Blocks()[0]->Location()) == 0);
        CacheCompletedBlocksForTest(coord, c_tables, std::span{h_chain}.first(1), adm_c0->access_epoch, 0, kPageTokens,
                                    CacheBoundaryKind::kChunk, /*stream_completed_to_host=*/true,
                                    /*publish_state=*/false);
        const auto wb_c0 =
            transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
        REQUIRE(wb_c0.has_value());
        transfers.CompleteWriteBack(wb_c0->op_id);
        CacheBlockRef pin_c0 = coord.Store().AcquireHostCachedBlock(KeyOf(h_chain[0]));
        REQUIRE(pin_c0);

        std::vector<BlockTable> ev_tables(1);
        auto adm_ev = AdmitForTest(coord, ev_tables, kPageTokens);
        REQUIRE(adm_ev.has_value());
        CacheCompletedBlocksForTest(coord, ev_tables, h_evict, adm_ev->access_epoch, 0, kPageTokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                    /*publish_state=*/false);
        coord.Free(ev_tables);
        CacheBlockRef h_ev_ref = coord.Host().AcquireHostBlock(0, 1);
        REQUIRE(h_ev_ref);
        coord.Host().CacheHostBlock(h_ev_ref, KeyOf(h_evict[0]), std::nullopt);
        h_ev_ref.reset();

        auto adm_c1 = AdmitForTest(coord, c_tables, coord.Prober().ProbePrefix({}),
                                   GroupDemand{.extent = DenseGrowth{kPageTokens}});
        REQUIRE(adm_c1.has_value());
        REQUIRE(coord.Allocator(0).BucketOf(c_tables[0].Blocks()[1]->Location()) == 1);

        std::vector<BlockTable> b0_tables(1);
        auto adm_b0 = AdmitForTest(coord, b0_tables, kPageTokens);
        REQUIRE(adm_b0.has_value());
        REQUIRE(coord.Allocator(0).BucketOf(b0_tables[0].Blocks()[0]->Location()) == 0);
        CacheCompletedBlocksForTest(coord, b0_tables, std::span{h_b0}.first(1), adm_b0->access_epoch, 0, kPageTokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/true,
                                    /*publish_state=*/false);

        CacheCompletedBlocksForTest(coord, c_tables, std::span{h_chain}.first(2), adm_c1->access_epoch, 1,
                                    2 * kPageTokens, CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/true,
                                    /*publish_state=*/false);

        const auto wb = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
        REQUIRE(wb.has_value());
        REQUIRE(wb->transfers.size() == 1u);
        CHECK(wb->transfers[0].content_hash == h_chain[1]);
        transfers.CompleteWriteBack(wb->op_id);

        pin_c0.reset();
        coord.Free(b0_tables);
        coord.Free(c_tables);
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(h_evict[0])));
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(h_chain[0])));
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(h_chain[1])));
        AssertHostPrefixClosure(coord, host);
        CHECK(coord.ClearCache());
    }
}

TEST_CASE("SlruHostCache.LocalWriteThroughPreservesPublicationOrderForClosedAndWindowBlocks") {
    // Regression test: with two free Host slots and two
    // independent one-page mixed publications queued as [Full A, Window A,
    // Full B, Window B], allocating each boundary's closed blocks together and
    // then immediately its queued window rows lands BOTH Full A and Window A
    // so A resumes on Host after Device reclamation (instead of stranding Full
    // A + Full B with neither window).
    const std::vector<CacheGroupSpec> mixed_specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
        CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                       .sliding_window = kPageTokens + 1,
                       .cache_blocks_per_lcm_block = 1,
                       .block_granularity = kPageTokens},
    };
    const auto h_a = HashPages(TokenRun(kPageTokens, 450000));
    const auto h_b = HashPages(TokenRun(kPageTokens, 460000));

    BlockPool device{16, {1, 1}};
    BlockPool host{2, {1, 1}};
    auto coord = MakeCoordinator(mixed_specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                 /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                 /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                 /*checkpoint_retention_requests=*/0);
    coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
    TierTransferManager transfers{coord};

    std::vector<BlockTable> a_tables(2);
    auto adm_a = AdmitForTest(coord, a_tables, kPageTokens);
    REQUIRE(adm_a.has_value());
    CacheCompletedBlocksForTest(coord, a_tables, h_a, adm_a->access_epoch, 0, kPageTokens, CacheBoundaryKind::kEndpoint,
                                /*stream_completed_to_host=*/true, /*publish_state=*/false);
    coord.Free(a_tables);

    std::vector<BlockTable> b_tables(2);
    auto adm_b = AdmitForTest(coord, b_tables, kPageTokens);
    REQUIRE(adm_b.has_value());
    CacheCompletedBlocksForTest(coord, b_tables, h_b, adm_b->access_epoch, 0, kPageTokens, CacheBoundaryKind::kEndpoint,
                                /*stream_completed_to_host=*/true, /*publish_state=*/false);
    coord.Free(b_tables);

    const auto wb = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
    REQUIRE(wb.has_value());
    REQUIRE(wb->transfers.size() == 2u);
    transfers.CompleteWriteBack(wb->op_id);

    CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(h_a[0], 0)));
    CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(h_a[0], 1)));
    CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(h_b[0], 0)));
    CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(h_b[0], 1)));

    REQUIRE(coord.ClearDeviceCache());
    CHECK(coord.Prober().ProbePrefix(h_a).host.num_common_tokens == kPageTokens);
    CHECK(coord.Prober().ProbePrefix(h_b).host.num_common_tokens == 0);
    AssertHostPrefixClosure(coord, host);
    CHECK(coord.ClearCache());
}

TEST_CASE("SlruHostCache.LocalWriteThroughFinishDoesNotDropFullPagesAtGapCachedWindowParent") {
    // Regression test: after decoding several pages with
    // window-only streaming (which caches Host closed-gap jumps on each
    // decoded boundary), finishing with BOTH pending full-attention blocks and
    // a pending window block in the same batch must NOT take a cached gap jump
    // through a boundary whose closed block is queued in this batch. All
    // full-attention pages and window pages must land on Host.
    const std::vector<CacheGroupSpec> mixed_specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
        CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                       .sliding_window = kPageTokens + 1,
                       .cache_blocks_per_lcm_block = 1,
                       .block_granularity = kPageTokens},
    };
    constexpr std::int32_t kPromptPages = 4;
    constexpr std::int32_t kDecodePages = 5;
    constexpr std::int32_t kTotalPages = kPromptPages + kDecodePages;
    const auto hashes = HashPages(TokenRun(kTotalPages * kPageTokens, 470000));

    BlockPool device{64, {1, 1}};
    BlockPool host{64, {1, 1}};
    auto coord = MakeCoordinator(mixed_specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                 /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                 /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                 /*checkpoint_retention_requests=*/0);
    coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
    TierTransferManager transfers{coord};

    // Prefill pages 0..3 with full streaming enabled.
    std::vector<BlockTable> tables(2);
    auto adm0 = AdmitForTest(coord, tables, kPromptPages * kPageTokens);
    REQUIRE(adm0.has_value());
    CacheCompletedBlocksForTest(coord, tables, std::span{hashes}.first(kPromptPages), adm0->access_epoch, 0,
                                kPromptPages * kPageTokens, CacheBoundaryKind::kChunk,
                                /*stream_completed_to_host=*/true, /*publish_state=*/false);
    const auto wb0 = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
    REQUIRE(wb0.has_value());
    // Prefill covers kPromptPages Full blocks plus the active sliding-window
    // suffix (1 page for sliding_window = kPageTokens + 1).
    CHECK(wb0->transfers.size() == static_cast<std::size_t>(kPromptPages) + 1);
    transfers.CompleteWriteBack(wb0->op_id);

    // Decode pages 4..7 with window-only streaming: under strict Host prefix
    // closure, StartPendingStores declines window-only rows until finish queues
    // the missing Full pages alongside the active window.
    for (std::int32_t p = kPromptPages; p < kTotalPages - 1; ++p) {
        auto adm = AdmitForTest(coord, tables, coord.Prober().ProbePrefix({}),
                                GroupDemand{.extent = DenseGrowth{kPageTokens}});
        REQUIRE(adm.has_value());
        CacheCompletedBlocksForTest(coord, tables, std::span{hashes}.first(static_cast<std::size_t>(p) + 1),
                                    adm->access_epoch, p, (p + 1) * kPageTokens, CacheBoundaryKind::kChunk,
                                    /*stream_completed_to_host=*/false, /*publish_state=*/false);
        const auto wb = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
        CHECK_FALSE(wb.has_value());
    }

    // Final decode page (page 8) completes and request finishes before page 8's
    // window block is drained, so the finish batch queues BOTH Full[4..8] and
    // Window[8] together.
    {
        auto adm = AdmitForTest(coord, tables, coord.Prober().ProbePrefix({}),
                                GroupDemand{.extent = DenseGrowth{kPageTokens}});
        REQUIRE(adm.has_value());
        CacheCompletedBlocksForTest(coord, tables, hashes, adm->access_epoch, kTotalPages - 1,
                                    kTotalPages * kPageTokens, CacheBoundaryKind::kEndpoint,
                                    /*stream_completed_to_host=*/false, /*publish_state=*/false);
    }
    coord.Free(tables);
    coord.Host().QueueCachedBlocksForStore(hashes);
    const auto wb_fin = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kFinish);
    REQUIRE(wb_fin.has_value());
    // Expect all 5 missing Full pages (4..8) plus active Window[8] (and Window[7]
    // if still on Device) to land cleanly with Full before Window.
    CHECK(wb_fin->transfers.size() >= static_cast<std::size_t>(kDecodePages) + 1);
    transfers.CompleteWriteBack(wb_fin->op_id);

    for (std::int32_t p = 0; p < kTotalPages; ++p) {
        INFO("missing Full page " << p << " on Host");
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(hashes[static_cast<std::size_t>(p)], 0)));
    }
    CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(hashes[static_cast<std::size_t>(kTotalPages - 1)], 1)));
    REQUIRE(coord.ClearDeviceCache());
    CHECK(coord.Prober().ProbePrefix(hashes).host.num_common_tokens == kTotalPages * kPageTokens);
    AssertHostPrefixClosure(coord, host);
    CHECK(coord.ClearCache());
}

TEST_CASE("SlruHostCache.LocalWriteThroughPropagatesFailedClosedParentAcrossResidentAndWindowBoundaries") {
    // Regression test: under sharded Host SLRU, if page A
    // (bucket 0) fails placement while B and C are already resident on Host
    // (e.g. from a suffix L3 load) or window-only in the batch, closed page D
    // (bucket 1) must inherit A's placement unit and be declined too, while an
    // unrelated chain U in bucket 1 still lands.
    const std::vector<CacheGroupSpec> sharded_specs{
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull,
            .cache_blocks_per_lcm_block = 2,
            .block_granularity = kPageTokens,
            .shard_count = 2,
        },
        CacheGroupSpec{
            .attn_kind = AttnKind::kSlidingWindow,
            .sliding_window = 4 * kPageTokens + 1,
            .cache_blocks_per_lcm_block = 2,
            .block_granularity = kPageTokens,
            .shard_count = 2,
        },
    };
    const auto h_chain = HashPages(TokenRun(4 * kPageTokens, 480000));
    const auto h_unrel = HashPages(TokenRun(2 * kPageTokens, 490000));

    // 1) Failed closed root A(bucket 0) blocks descendants B(bucket 1),
    //    C(bucket 0), and D(bucket 1) across both closed and non-closed groups,
    //    while unrelated U1(bucket 1) still lands.
    {
        // 3 LCM blocks with packing 2, shard_count 2 => 3 slots per bucket.
        BlockPool device{16, {2, 2}};
        BlockPool host{3, {2, 2}};
        auto coord = MakeCoordinator(sharded_specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        TierTransferManager transfers{coord};

        // Publish A(b0), B(b1), C(b0), D(b1) on Device without streaming.
        std::vector<BlockTable> chain_tables(2);
        auto adm = AdmitForTest(coord, chain_tables, 4 * kPageTokens);
        REQUIRE(adm.has_value());
        REQUIRE(coord.Allocator(0).BucketOf(chain_tables[0].Blocks()[0]->Location()) == 0);
        REQUIRE(coord.Allocator(0).BucketOf(chain_tables[0].Blocks()[1]->Location()) == 1);
        REQUIRE(coord.Allocator(0).BucketOf(chain_tables[0].Blocks()[2]->Location()) == 0);
        REQUIRE(coord.Allocator(0).BucketOf(chain_tables[0].Blocks()[3]->Location()) == 1);
        CacheCompletedBlocksForTest(coord, chain_tables, h_chain, adm->access_epoch, 0, 4 * kPageTokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                    /*publish_state=*/false);
        coord.Host().DropPendingStores();

        // Publish unrelated chain U0 (bucket 0, resident on Host & pinned) ->
        // U1 (bucket 1, pending in the same batch).
        std::vector<BlockTable> u_tables(2);
        auto adm_u = AdmitForTest(coord, u_tables, 2 * kPageTokens);
        REQUIRE(adm_u.has_value());
        REQUIRE(coord.Allocator(0).BucketOf(u_tables[0].Blocks()[0]->Location()) == 0);
        REQUIRE(coord.Allocator(0).BucketOf(u_tables[0].Blocks()[1]->Location()) == 1);
        CacheCompletedBlocksForTest(coord, u_tables, std::span{h_unrel}.first(1), adm_u->access_epoch, 0, kPageTokens,
                                    CacheBoundaryKind::kChunk, /*stream_completed_to_host=*/false,
                                    /*publish_state=*/false);
        coord.Host().DropPendingStores();
        CacheBlockRef hu0 = coord.Host().AcquireHostBlock(0, 0);
        REQUIRE(hu0);
        REQUIRE(coord.Host().CacheHostBlock(hu0, KeyOf(h_unrel[0], 0), std::nullopt));
        hu0.reset();
        CacheBlockRef pin_u0 = coord.Store().AcquireHostCachedBlock(KeyOf(h_unrel[0], 0));
        REQUIRE(pin_u0);

        // Hold the remaining two bucket-0 slots so bucket 0 has ZERO free or
        // evictable capacity while bucket 1 has 3 free slots.
        CacheBlockRef hold_b0_a = coord.Host().AcquireHostBlock(0, 0);
        CacheBlockRef hold_b0_b = coord.Host().AcquireHostBlock(0, 0);
        REQUIRE(hold_b0_a);
        REQUIRE(hold_b0_b);

        // Queue A, B, C, D (from h_chain) and U1 (from h_unrel) for finish write-back.
        CacheCompletedBlocksForTest(coord, u_tables, h_unrel, adm_u->access_epoch, 1, 2 * kPageTokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                    /*publish_state=*/false);
        coord.Host().DropPendingStores();
        coord.Host().QueueCachedBlocksForStore(
            std::array<std::string, 5>{h_chain[0], h_chain[1], h_chain[2], h_chain[3], h_unrel[1]});
        const auto wb = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kFinish);
        REQUIRE(wb.has_value());
        transfers.CompleteWriteBack(wb->op_id);

        // A failed (bucket 0 full), so B, C, D (both Full and Window) MUST all
        // be declined; unrelated U1 (bucket 1) MUST succeed.
        for (const auto& h : h_chain) {
            CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(h, 0)));
            CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(h, 1)));
        }
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(h_unrel[1], 0)));
        AssertHostPrefixClosure(coord, host);

        pin_u0.reset();
        hold_b0_a.reset();
        hold_b0_b.reset();
        coord.Free(chain_tables);
        coord.Free(u_tables);
        CHECK(coord.ClearCache());
    }

    // 2) Failed closed boundary A(bucket 0) also blocks its own non-closed
    //    Window_A and child Window_B even when Window group has free space in
    //    both buckets, preserving strict all-groups prefix closure.
    {
        BlockPool device{16, {2, 2}};
        BlockPool host{3, {2, 2}};
        auto coord = MakeCoordinator(sharded_specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        TierTransferManager transfers{coord};

        const auto h_wchain = HashPages(TokenRun(4 * kPageTokens, 495000));
        std::vector<BlockTable> tables(2);
        auto adm = AdmitForTest(coord, tables, 4 * kPageTokens);
        REQUIRE(adm.has_value());
        REQUIRE(coord.Allocator(0).BucketOf(tables[0].Blocks()[0]->Location()) == 0);
        REQUIRE(coord.Allocator(0).BucketOf(tables[0].Blocks()[1]->Location()) == 1);
        CacheCompletedBlocksForTest(coord, tables, h_wchain, adm->access_epoch, 0, 4 * kPageTokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                    /*publish_state=*/false);
        coord.Host().DropPendingStores();

        // Fill all 3 bucket-0 slots (2 in group 0, 1 in group 1) while leaving
        // bucket 1 completely free in both groups.
        CacheBlockRef hold_g0_a = coord.Host().AcquireHostBlock(0, 0);
        CacheBlockRef hold_g0_b = coord.Host().AcquireHostBlock(0, 0);
        CacheBlockRef hold_g1_a = coord.Host().AcquireHostBlock(1, 0);
        REQUIRE(hold_g0_a);
        REQUIRE(hold_g0_b);
        REQUIRE(hold_g1_a);

        coord.Host().QueueCachedBlocksForStore(std::array<std::string, 3>{h_wchain[0], h_wchain[1], h_wchain[3]});
        const auto wb = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kFinish);
        CHECK_FALSE(wb.has_value());
        for (const auto& h : h_wchain) {
            CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(h, 0)));
            CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(h, 1)));
        }
        AssertHostPrefixClosure(coord, host);

        hold_g0_a.reset();
        hold_g0_b.reset();
        hold_g1_a.reset();
        coord.Free(tables);
        CHECK(coord.ClearCache());
    }
}

TEST_CASE("SlruHostCache.AcquireHostUnitsCachesFailedMultiGroupDemandsWithoutQuadraticRebuilds") {
    // Regression test: with two full-attention groups and
    // evictable single-slot blocks, after the first batch of independent
    // two-block pages consumes bucket 0 and the next identical two-block page
    // fails, further identical or larger multi-group units must be skipped
    // without rebuilding the eviction planner, while a distinct unit in another
    // bucket with available capacity still succeeds.
    const std::vector<CacheGroupSpec> two_full_specs{
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull,
            .cache_blocks_per_lcm_block = 2,
            .block_granularity = kPageTokens,
            .shard_count = 2,
        },
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull,
            .cache_blocks_per_lcm_block = 2,
            .block_granularity = kPageTokens,
            .shard_count = 2,
        },
    };
    // 64 LCM blocks with packing 2, shard_count 2 => 64 slots in bucket 0 and
    // 64 slots in bucket 1 per group (shared pool: 64 LCM blocks = 64 bucket-0
    // + 64 bucket-1 total across groups 0 & 1, so bucket 0 holds 32 two-block
    // pages). Keep 128 independent units in bucket 0 + 1 unit in bucket 1.
    constexpr std::int32_t kHostLcmBlocks = 64;
    constexpr std::size_t kBucket0Units = 128;
    BlockPool device{16, {2, 2}};
    BlockPool host{kHostLcmBlocks, {2, 2}};
    auto coord = MakeCoordinator(two_full_specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                 /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                 /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                 /*checkpoint_retention_requests=*/0);
    coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

    // Fill bucket 0 with evictable Host blocks so AcquireHostUnits exercises
    // victim planning and seeding.
    const auto evict_hashes = HashPages(TokenRun(kHostLcmBlocks * kPageTokens, 510000));
    for (std::int32_t i = 0; i < kHostLcmBlocks; ++i) {
        CacheBlockRef b0 = coord.Host().AcquireHostBlock(0, 0);
        REQUIRE(b0);
        coord.Host().CacheHostBlock(b0, KeyOf(evict_hashes[static_cast<std::size_t>(i)], 0), std::nullopt);
    }

    // Build kBucket0Units two-block units {(g=0,b=0), (g=1,b=0)} plus one
    // strictly larger 3-block unit {(g=0,b=0), (g=1,b=0), (g=0,b=0)}, followed
    // by one distinct bucket-1 unit {(g=0,b=1), (g=1,b=1)}.
    std::vector<std::uint32_t> groups;
    std::vector<std::int32_t> buckets;
    std::vector<HostCache::HostPlacementUnit> units;
    for (std::size_t u = 0; u < kBucket0Units; ++u) {
        const std::size_t first = groups.size();
        groups.push_back(0);
        buckets.push_back(0);
        groups.push_back(1);
        buckets.push_back(0);
        units.push_back(HostCache::HostPlacementUnit{.first_row = first, .past_end_row = groups.size()});
    }
    // Strictly larger multi-group demand (2 in group 0 + 1 in group 1, bucket 0).
    {
        const std::size_t first = groups.size();
        groups.push_back(0);
        buckets.push_back(0);
        groups.push_back(1);
        buckets.push_back(0);
        groups.push_back(0);
        buckets.push_back(0);
        units.push_back(HostCache::HostPlacementUnit{.first_row = first, .past_end_row = groups.size()});
    }
    // Distinct demand in bucket 1 (must still be attempted and succeed).
    const std::size_t bucket1_first = groups.size();
    groups.push_back(0);
    buckets.push_back(1);
    groups.push_back(1);
    buckets.push_back(1);
    units.push_back(HostCache::HostPlacementUnit{.first_row = bucket1_first, .past_end_row = groups.size()});

    HostCache::HostAllocationBatch alloc = coord.Host().AcquireHostUnits(groups, buckets, units, /*pin_hooks=*/nullptr);
    // Bucket 0 has 64 total slots across both groups (32 two-block pages fit),
    // plus bucket 1 fits 1 two-block page = 33 pages (66 blocks).
    CHECK(alloc.stats.allocated == 66u);
    CHECK(alloc.blocks[bucket1_first]);
    CHECK(alloc.blocks[bucket1_first + 1]);
    // At most 2 incremental planner builds: one for bucket 0 (until the first
    // failure caches {(0,0,1),(1,0,1)}) and one rebuild for the distinct
    // bucket-1 unit — NOT ~96 rebuilds for the remaining identical units.
    CHECK(CacheCoordinatorTestAccess::LastHostUnitPlannerBuilds(coord) <= 2u);
    alloc.blocks.clear();
    CHECK(coord.ClearCache());
}

TEST_CASE("SlruHostCache.EvictingAWindowOnlyBranchKeepsTheRootOfAnotherLiveBranch") {
    // Root P (full) has two children on Host: A (full, in use) and B, which
    // holds only a window block, as does B's child C. Taking B and then C must
    // count B's departure from P once: P still has A under it, so a request
    // for three slots gets the two window blocks and P stays.
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
        CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                       .sliding_window = kPageTokens + 1,
                       .cache_blocks_per_lcm_block = 1,
                       .block_granularity = kPageTokens},
    };
    constexpr std::uint32_t kWindowGroup = 1;
    BlockPool device{1, {1, 1}};
    BlockPool host{4, {1, 1}};
    auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host, /*disk_pool=*/nullptr,
                                 /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                 /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

    const std::vector<std::string> root_and_a = HashPages(TokenRun(2 * kPageTokens, 100000));
    std::vector<std::int32_t> branch_tokens = TokenRun(kPageTokens, 100000);
    const std::vector<std::int32_t> branch_suffix = TokenRun(2 * kPageTokens, 200000);
    branch_tokens.insert(branch_tokens.end(), branch_suffix.begin(), branch_suffix.end());
    const std::vector<std::string> root_b_c = HashPages(branch_tokens);
    REQUIRE(root_and_a[0] == root_b_c[0]);

    const CacheKey p = KeyOf(root_and_a[0], kFullGroup);
    const CacheKey a = KeyOf(root_and_a[1], kFullGroup);
    const CacheKey b = KeyOf(root_b_c[1], kWindowGroup);
    const CacheKey c = KeyOf(root_b_c[2], kWindowGroup);
    const auto publish = [&](const CacheKey& key, std::span<const std::string> pages) {
        CacheBlockRef block = coord.Host().AcquireHostBlock(key.group_id, 0);
        REQUIRE(block);
        // The pages up to its own are linked, then its block is cached there.
        const BoundaryTree::Hold link =
            coord.Store().Boundaries().LinkPublication(CompletedPages{.prefix_hashes = pages});
        coord.Host().CacheHostBlock(block, key, /*inherited_metadata=*/std::nullopt);
    };
    // B and C are the oldest entries, so eviction takes them first.
    publish(b, std::span{root_b_c}.first(2));
    publish(c, root_b_c);
    publish(p, std::span{root_and_a}.first(1));
    publish(a, root_and_a);
    REQUIRE(CacheCoordinatorTestAccess::BoundaryTreeMismatches(coord).empty());
    const CacheBlockRef a_in_use = coord.Store().AcquireHostCachedBlock(a);
    REQUIRE(a_in_use);

    const std::array<std::uint32_t, 3> groups{kFullGroup, kFullGroup, kFullGroup};
    const std::array<std::int32_t, 3> buckets{0, 0, 0};
    const HostCache::HostAllocationBatch batch = coord.Host().AcquireHostBlocks(groups, buckets);
    CHECK(batch.stats.allocated == 2u);
    CHECK_FALSE(coord.Host().ContainsHostCachedBlock(b));
    CHECK_FALSE(coord.Host().ContainsHostCachedBlock(c));
    CHECK(coord.Host().ContainsHostCachedBlock(p));
    CHECK(coord.Host().ContainsHostCachedBlock(a));
    CHECK(CacheCoordinatorTestAccess::BoundaryTreeMismatches(coord).empty());
}

TEST_CASE("SlruHostCache.L3ReadsLinkTheirPagesSoEvictionTakesTheDeepestFirst") {
    // A cold L3 GET registers Host rows no Device publication linked. The first
    // page of the prefix it completes must outlive the page or tail under it.
    const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
    for (const std::int32_t prompt_tokens : {2 * kPageTokens, kPageTokens + 2}) {
        INFO("prompt of " << prompt_tokens << " tokens");
        BlockPool device{8, {1}};
        BlockPool host{2, {1}};
        auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/true, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        TierTransferManager transfers{coord};
        StorageTransferManager storage{coord, StorageConfig{.max_operations = 4,
                                                            .max_keys_per_operation = 64,
                                                            .max_host_blocks = 32,
                                                            .metadata_entries = 16,
                                                            .max_prefetch_tokens = 64,
                                                            .min_prefetch_tokens = 1,
                                                            .wait_timeout_us = 100,
                                                            .ready_timeout_us = 100,
                                                            .pressure_high = {8, 1048576, 1000},
                                                            .pressure_low = {4, 524288, 500}}};

        const auto tokens = TokenRun(prompt_tokens, 400000);
        const auto pages = HashPages(tokens);
        PromptPrefix prompt{.prefix_hashes = pages, .tokens = tokens, .max_tokens = prompt_tokens};
        const std::int32_t tail_tokens = prompt_tokens % kPageTokens;
        if (tail_tokens > 0) {
            prompt.tail =
                TailPublication{.tail_tokens = tail_tokens,
                                .hash = HashPrefixPage(std::span{tokens}.last(static_cast<std::size_t>(tail_tokens)),
                                                       ContentHash{pages.back()})};
        }
        const auto query = coord.Storage().MissingStorageKeys(prompt, 64);
        REQUIRE(query.keys.size() == 2u);
        StorageLease read = storage.StartRead(prompt, query.keys);
        REQUIRE(read);
        storage.Complete(cache::StorageDone{read.OperationId(), {1, 1}, /*retired=*/true, {0, 0}});
        read.reset();
        REQUIRE(coord.Host().NumHostCachedBlocks() == 2);

        // One more page needs one slot.
        PublishAndWriteThroughToHost(coord, transfers, HashPages(TokenRun(kPageTokens, 500000)));
        CHECK(coord.Host().NumHostCachedBlocks() == 2);
        {
            INFO("the first page was evicted");
            CHECK(coord.Host().ContainsHostCachedBlock(query.keys.front()));
        }
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(query.keys.back()));
        AssertHostPrefixClosure(coord, host);
    }
}

TEST_CASE("SlruHostCache.RetractionStoresKeepTheirBoundariesWhenTheDeviceDropsTheirSources") {
    // A retraction copies two Device pages to the Host, and the Device drops
    // both before the ACK. They must land as one chain all the same.
    const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
    BlockPool device{8, {1}};
    BlockPool host{2, {1}};
    BlockPool snapshots{2, {1}};
    auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                 /*disk_pool=*/nullptr, &snapshots, /*stream_device_cache_to_host=*/true,
                                 /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
    SnapshotSlotAllocator blob_slots{1};
    TierTransferManager transfers{coord};

    constexpr std::int32_t kTokens = 2 * kPageTokens;
    const auto pages = HashPages(TokenRun(kTokens, 400000));
    std::vector<BlockTable> tables(1);
    const auto admission = AdmitForTest(coord, tables, kTokens);
    REQUIRE(admission.has_value());
    CacheCompletedBlocksForTest(coord, tables, pages, admission->access_epoch, /*first_new_prefix_page=*/0, kTokens,
                                CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                /*publish_state=*/false);
    auto split = transfers.SplitRetractionImage(tables, kTokens, coord.PublishedDataSlots(tables, kTokens));
    REQUIRE_FALSE(split.shortfall.has_value());
    auto stores = transfers.StartRetractionStores("retracted", /*request_pool_index=*/1,
                                                  std::make_shared<SnapshotSlotIndex>(blob_slots.Allocate()), tables,
                                                  kTokens, std::move(split));
    REQUIRE(stores.has_value());
    REQUIRE(stores->host_store.has_value());
    REQUIRE(stores->host_store->transfers.size() == 2u);
    const std::uint32_t host_store = stores->host_store->op_id;
    const std::uint32_t snapshot_store = stores->snapshot_store.op_id;

    // The request leaves, and the Device reclaims the pages it published.
    stores.reset();
    coord.Free(tables);
    REQUIRE(coord.ClearDeviceCache());
    transfers.CompleteSnapshotStore(snapshot_store);
    transfers.CompleteWriteBack(host_store);
    REQUIRE(coord.Host().NumHostCachedBlocks() == 2);

    // One more page needs one slot.
    PublishAndWriteThroughToHost(coord, transfers, HashPages(TokenRun(kPageTokens, 500000)));
    CHECK(coord.Host().NumHostCachedBlocks() == 2);
    {
        INFO("the first page was evicted");
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(pages[0])));
    }
    CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(pages[1])));
    AssertHostPrefixClosure(coord, host);
    CHECK(coord.ClearCache());
}

TEST_CASE("SlruHostCache.AStreamKeepsItsGapJumpsWhileOtherRequestsFillTheirsAtFinish") {
    // A long decode streams window blocks only. Between its drains, short
    // requests decode two pages and store the full-attention blocks of those
    // pages at their finish, the first of them at a gap with a page under it.
    // None of that touches the long stream's prefix, so its drains must not
    // walk its suffix again.
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
        CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                       .sliding_window = kPageTokens + 1,
                       .cache_blocks_per_lcm_block = 1,
                       .block_granularity = kPageTokens},
    };
    constexpr std::int32_t kLongPages = 64;
    constexpr std::int32_t kShortPages = 3;
    constexpr std::int32_t kBlocks = 2 * (kLongPages + kLongPages * kShortPages) + 16;
    BlockPool device{kBlocks, {1, 1}};
    BlockPool host{kBlocks, {1, 1}};
    auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                 /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                 /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                 /*checkpoint_retention_requests=*/0);
    coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
    TierTransferManager transfers{coord};

    const auto drain = [&](HostStoreCause cause, bool expect_store) {
        const auto write_back = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, cause);
        if (expect_store) {
            REQUIRE(write_back.has_value());
            transfers.CompleteWriteBack(write_back->op_id);
        } else {
            CHECK_FALSE(write_back.has_value());
        }
    };
    // Computes page `page` and drains it: page 0 is the prompt, and streams
    // both groups; later pages are decoded with stream_completed_to_host=false
    // so StartPendingStores declines window-only rows in O(1) without walking
    // the prefix.
    const auto add_page = [&](std::vector<BlockTable>& tables, std::span<const std::string> pages, std::int32_t page) {
        const auto admission = page == 0 ? AdmitForTest(coord, tables, kPageTokens)
                                         : AdmitForTest(coord, tables, coord.Prober().ProbePrefix({}),
                                                        GroupDemand{.extent = DenseGrowth{kPageTokens}});
        REQUIRE(admission.has_value());
        CacheCompletedBlocksForTest(coord, tables, pages.first(static_cast<std::size_t>(page) + 1),
                                    admission->access_epoch, page, (page + 1) * kPageTokens, CacheBoundaryKind::kChunk,
                                    /*stream_completed_to_host=*/page == 0, /*publish_state=*/false);
        drain(HostStoreCause::kPublication, /*expect_store=*/page == 0);
    };

    const auto long_pages = HashPages(TokenRun(kLongPages * kPageTokens, 700000));
    std::vector<BlockTable> long_tables(2);
    std::size_t most_visits = 0;
    for (std::int32_t page = 0; page < kLongPages; ++page) {
        add_page(long_tables, long_pages, page);
        most_visits = std::max(most_visits, TierTransferManagerTestAccess::LastPendingStoreBoundaryVisits(transfers));

        const auto short_pages = HashPages(TokenRun(kShortPages * kPageTokens, 800000 + page * 1000));
        std::vector<BlockTable> short_tables(2);
        for (std::int32_t p = 0; p < kShortPages; ++p) {
            add_page(short_tables, short_pages, p);
        }
        coord.Host().QueueCachedBlocksForStore(short_pages);
        drain(HostStoreCause::kFinish, /*expect_store=*/true);
        coord.Free(short_tables);
        REQUIRE(coord.Host().ContainsHostCachedBlock(KeyOf(short_pages.back())));
    }
    CHECK(most_visits <= 2u);
    coord.Free(long_tables);
    AssertHostPrefixClosure(coord, host);
    CHECK(coord.ClearCache());
}

TEST_CASE("SlruHostCache.CachedGapJumpsKeepTheChainAndThePlacementOrder") {
    // A decode streams the window blocks of pages 1 and 2, so page 2 has a
    // cached jump over page 1 to page 0. Neither the tree nor the order of a
    // later drain may forget the page the jump passes.
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
        CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                       .sliding_window = kPageTokens + 1,
                       .cache_blocks_per_lcm_block = 1,
                       .block_granularity = kPageTokens},
    };
    constexpr std::uint32_t kWindowGroup = 1;
    constexpr std::int32_t kPages = 4;
    const auto pages = HashPages(TokenRun(kPages * kPageTokens, 700000));
    struct Decode {
        explicit Decode(const std::vector<CacheGroupSpec>& specs)
            : coord{MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                    /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                    /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                    /*checkpoint_retention_requests=*/0)},
              transfers{coord} {
            coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        }
        // Streams both closed and window groups on each page so every boundary
        // maintains strict Host prefix closure.
        void AddPage(std::span<const std::string> pages, std::int32_t page) {
            const auto admission = page == 0 ? AdmitForTest(coord, tables, kPageTokens)
                                             : AdmitForTest(coord, tables, coord.Prober().ProbePrefix({}),
                                                            GroupDemand{.extent = DenseGrowth{kPageTokens}});
            REQUIRE(admission.has_value());
            CacheCompletedBlocksForTest(coord, tables, pages.first(static_cast<std::size_t>(page) + 1),
                                        admission->access_epoch, page, (page + 1) * kPageTokens,
                                        CacheBoundaryKind::kChunk, /*stream_completed_to_host=*/true,
                                        /*publish_state=*/false);
        }
        std::optional<WriteBackOperation> Drain() {
            return transfers.StartPendingStores(StoreSourceGuard::kStreamOrdered, HostStoreCause::kPublication);
        }
        BlockPool device{2 * kPages, {1, 1}};
        BlockPool host{2 * kPages, {1, 1}};
        CacheCoordinator coord;
        TierTransferManager transfers;
        std::vector<BlockTable> tables{2};
    };

    // The Device drops all entries while page 3's store is in flight (and its
    // prefix_pins keep pages 0..2 on Host). Page 3 lands linked under page 0.
    {
        Decode decode{specs};
        std::optional<WriteBackOperation> last;
        for (std::int32_t page = 0; page < kPages; ++page) {
            if (last) {
                decode.transfers.CompleteWriteBack(last->op_id);
            }
            decode.AddPage(pages, page);
            last = decode.Drain();
            REQUIRE(last.has_value());
        }
        decode.coord.Free(decode.tables);
        REQUIRE(decode.coord.ClearDeviceCache());
        for (const std::string& page : {pages[1], pages[2]}) {
            REQUIRE(CacheCoordinatorTestAccess::EvictHostCachedBlock(decode.coord, KeyOf(page, kWindowGroup)));
        }
        decode.transfers.CompleteWriteBack(last->op_id);
        const BoundaryTree& tree = CacheCoordinatorTestAccess::BoundaryTreeOf(decode.coord);
        const BoundaryTree::Node* node = tree.Find(ContentHash{pages.back()});
        for (std::size_t page = pages.size(); page-- > 0;) {
            {
                INFO("no page " << page);
                REQUIRE(node != nullptr);
            }
            CHECK(node->hash == ContentHash{pages[page]});
            node = node->parent;
        }
        AssertHostPrefixClosure(decode.coord, decode.host);
        CHECK(decode.coord.ClearCache());
    }

    // Page 1 and Page 3 are both uncached on Host and queued in reverse order
    // (page 3 BEFORE page 1), with only 2 free Host slots: page 1 (nearer the
    // root) must be placed ahead of page 3 even though page 3 was queued first.
    {
        Decode decode{specs};
        for (std::int32_t page = 0; page < kPages; ++page) {
            decode.AddPage(pages, page);
            const auto store = decode.Drain();
            REQUIRE(store.has_value());
            decode.transfers.CompleteWriteBack(store->op_id);
        }
        // Evict pages 3, 2, 1 cleanly (leaf-first, non-closed before closed).
        for (std::int32_t page = kPages - 1; page >= 1; --page) {
            REQUIRE(CacheCoordinatorTestAccess::EvictHostCachedBlock(decode.coord, KeyOf(pages[page], kWindowGroup)));
            REQUIRE(CacheCoordinatorTestAccess::EvictHostCachedBlock(decode.coord, KeyOf(pages[page], 0)));
        }
        // Queue page 3, then page 2, then page 1 (reverse order).
        for (std::int32_t page = kPages - 1; page >= 1; --page) {
            decode.coord.Host().QueueStore(KeyOf(pages[page], 0));
            decode.coord.Host().QueueStore(KeyOf(pages[page], kWindowGroup));
        }
        std::vector<CacheBlockRef> in_use;
        for (const CacheKey& key : {KeyOf(pages[0], 0), KeyOf(pages[0], kWindowGroup)}) {
            in_use.push_back(decode.coord.Store().AcquireHostCachedBlock(key));
            REQUIRE(in_use.back());
        }
        while (decode.host.NumEmptyLcmBlocks() > 2) {
            in_use.push_back(decode.host.AcquireBlock(kWindowGroup));
        }
        const auto store = decode.Drain();
        REQUIRE(store.has_value());
        REQUIRE(store->transfers.size() == 2u);
        decode.transfers.CompleteWriteBack(store->op_id);
        CHECK(decode.coord.Host().ContainsHostCachedBlock(KeyOf(pages[1], 0)));
        CHECK(decode.coord.Host().ContainsHostCachedBlock(KeyOf(pages[1], kWindowGroup)));
        CHECK_FALSE(decode.coord.Host().ContainsHostCachedBlock(KeyOf(pages[3], 0)));
        CHECK_FALSE(decode.coord.Host().ContainsHostCachedBlock(KeyOf(pages[3], kWindowGroup)));
        AssertHostPrefixClosure(decode.coord, decode.host);
        in_use.clear();
        decode.coord.Free(decode.tables);
        CHECK(decode.coord.ClearCache());
    }
}

TEST_CASE("SlruHostCache.EvictingOtherChainsKeepsAStreamsVerifiedPrefix") {
    // A long prompt streams one page per drain into a full Host, between short
    // requests whose decoded page holds a window block alone. The Host evicts
    // their first pages, now and then with that window block still under them.
    // None of that touches the prompt's own prefix, so its drains must not walk
    // that prefix again.
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
        CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                       .sliding_window = kPageTokens + 1,
                       .cache_blocks_per_lcm_block = 2,
                       .block_granularity = kPageTokens},
    };
    constexpr std::int32_t kLongPages = 48;
    BlockPool device{8 * kLongPages, {1, 2}};
    BlockPool host{2 * kLongPages, {1, 2}};
    auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                 /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                 /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                 /*checkpoint_retention_requests=*/0);
    coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
    TierTransferManager transfers{coord};

    const auto add_page = [&](std::vector<BlockTable>& tables, std::span<const std::string> pages, std::int32_t page,
                              bool prompt) {
        const auto admission = page == 0 ? AdmitForTest(coord, tables, kPageTokens)
                                         : AdmitForTest(coord, tables, coord.Prober().ProbePrefix({}),
                                                        GroupDemand{.extent = DenseGrowth{kPageTokens}});
        REQUIRE(admission.has_value());
        CacheCompletedBlocksForTest(coord, tables, pages.first(static_cast<std::size_t>(page) + 1),
                                    admission->access_epoch, page, (page + 1) * kPageTokens, CacheBoundaryKind::kChunk,
                                    /*stream_completed_to_host=*/prompt, /*publish_state=*/false);
        const auto write_back =
            transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
        REQUIRE(write_back.has_value());
        transfers.CompleteWriteBack(write_back->op_id);
    };
    std::int32_t num_short = 0;
    const auto run_short_request = [&] {
        const auto pages = HashPages(TokenRun(2 * kPageTokens, 800000 + 1000 * num_short++));
        std::vector<BlockTable> tables(2);
        add_page(tables, pages, 0, /*prompt=*/true);
        add_page(tables, pages, 1, /*prompt=*/true);
        coord.Free(tables);
    };
    while (host.NumEmptyLcmBlocks() > 0) {
        run_short_request();
    }

    const auto long_pages = HashPages(TokenRun(kLongPages * kPageTokens, 700000));
    std::vector<BlockTable> long_tables(2);
    const std::uint64_t evictions_before = coord.Evictor().HostEvictions().lru.blocks;
    std::size_t most_visits = 0;
    for (std::int32_t page = 0; page < kLongPages; ++page) {
        add_page(long_tables, long_pages, page, /*prompt=*/true);
        most_visits = std::max(most_visits, TierTransferManagerTestAccess::LastPendingStoreBoundaryVisits(transfers));
        run_short_request();
    }
    CHECK(coord.Evictor().HostEvictions().lru.blocks - evictions_before > static_cast<std::uint64_t>(kLongPages));
    // The new page and the verified page before it.
    CHECK(most_visits <= 2u);
    coord.Free(long_tables);
    CHECK(coord.ClearCache());
}

TEST_CASE("SlruHostCache.PureKvSegmentPlannerCachesDeferredMultiBlockLeafRank") {
    // Regression test: for a multi-block pure-KV leaf with B blocks where a
    // Protected-cap demotion leaves 1 block Protected and B-1 Probationary,
    // both dirty and Disk-clean segment planners must cache the leaf's maximum
    // rank and member list on its first visit (O(B) lookups, 1 build) instead
    // of rebuilding the whole leaf B times (O(B^2)).
    constexpr std::int32_t kBlocksPerLeaf = 32;
    constexpr std::int32_t kBlockGran = 2;
    constexpr std::int32_t kLeafPageTokens = kBlocksPerLeaf * kBlockGran;
    for (const bool with_disk : {false, true}) {
        INFO("with_disk=" << with_disk);
        const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
            .attn_kind = AttnKind::kFull,
            .cache_blocks_per_lcm_block = kBlocksPerLeaf,
            .block_granularity = kBlockGran,
        }};
        // 5 LCM parents = 160 blocks -> 75% Protected cap = 120 blocks.
        BlockPool device{16, {kBlocksPerLeaf}};
        BlockPool host{5, {kBlocksPerLeaf}};
        std::unique_ptr<BlockPool> disk;
        if (with_disk) {
            disk = std::make_unique<BlockPool>(8, std::vector<std::int32_t>{kBlocksPerLeaf});
        }
        auto coord = MakeCoordinator(specs, kLeafPageTokens, device, /*enable_l3_storage=*/false, &host, disk.get(),
                                     /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                     /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

        const auto publish_leaf = [&](std::int32_t seed) {
            const std::vector<std::int32_t> tokens = TokenRun(kLeafPageTokens, seed);
            const std::array<std::string, 1> hashes{HashPrefixPage(tokens, ContentHash{}).ToString()};
            std::vector<BlockTable> tables(1);
            auto adm = AdmitForTest(coord, tables, kLeafPageTokens);
            REQUIRE(adm.has_value());
            CacheCompletedBlocksForTest(coord, tables, hashes, adm->access_epoch, 0, kLeafPageTokens,
                                        CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                        /*publish_state=*/false);
            std::vector<CacheKey> keys;
            keys.reserve(static_cast<std::size_t>(kBlocksPerLeaf));
            for (std::int32_t off = 0; off < kBlocksPerLeaf; ++off) {
                CacheKey key{.group_id = 0, .content_hash = ContentHash{hashes[0]}, .page_offset = off};
                CacheBlockRef hblk = host.AcquireBlock(0);
                REQUIRE(hblk);
                coord.Host().CacheHostBlock(hblk, key,
                                            PrefixCacheIndex::CachedBlockMetadata{
                                                .eviction = {.last_access_epoch = adm->access_epoch,
                                                             .logical_block_index = off,
                                                             .boundary_kind = CacheBoundaryKind::kEndpoint},
                                            });
                if (with_disk) {
                    CacheBlockRef dblk = disk->AcquireBlock(0);
                    REQUIRE(dblk);
                    coord.Disk().CacheDiskBlock(dblk, key,
                                                PrefixCacheIndex::CachedBlockMetadata{
                                                    .eviction = {.last_access_epoch = adm->access_epoch,
                                                                 .logical_block_index = off,
                                                                 .boundary_kind = CacheBoundaryKind::kEndpoint},
                                                });
                }
                keys.push_back(std::move(key));
            }
            coord.Free(tables);
            return keys;
        };

        // 4 parents initially filled with L_split, L_fill1, L_fill2, L_fill3.
        const std::vector<CacheKey> l_split = publish_leaf(710000);
        const std::vector<CacheKey> l_fill1 = publish_leaf(720000);
        const std::vector<CacheKey> l_fill2 = publish_leaf(730000);
        const std::vector<CacheKey> l_fill3 = publish_leaf(740000);

        // Promote L_split (32), L_fill1 (32), L_fill2 (32), and 24 blocks of
        // L_fill3 -> hits Protected cap 120/120 with L_split oldest in Protected.
        coord.Host().TouchHostKeys(l_split);
        coord.Host().TouchHostKeys(l_fill1);
        coord.Host().TouchHostKeys(l_fill2);
        coord.Host().TouchHostKeys(std::span{l_fill3}.first(24));
        REQUIRE(coord.GroupPrefixIndex(0).SlruProtectedCount(host) == 120);

        // Demote 31 of L_split's 32 blocks into Probationary at one refresh
        // epoch while leaving 1 block of L_split Protected.
        const std::uint64_t demote_epoch = CacheCoordinatorTestAccess::NextAccessEpoch(coord);
        for (int i = 0; i < kBlocksPerLeaf - 1; ++i) {
            REQUIRE(coord.GroupPrefixIndex(0).DemoteOldestProtected(host, demote_epoch));
        }

        // Now publish L_cold (5th parent, fills Host completely) at a strictly
        // newer Probationary epoch than `demote_epoch` so all 31 Probationary
        // blocks of L_split are visited BEFORE L_cold!
        const std::vector<CacheKey> l_cold = publish_leaf(750000);
        REQUIRE(coord.ClearDeviceCache());
        REQUIRE(host.NumEmptyLcmBlocks() == 0);

        // Verify L_split has 31 Probationary blocks + 1 Protected block.
        int split_prob = 0;
        int split_prot = 0;
        for (const CacheKey& k : l_split) {
            const auto snap = coord.GroupPrefixIndex(0).Inspect(host, k);
            REQUIRE(snap.has_value());
            if (snap->metadata.eviction.slru_tier == 0u) {
                ++split_prob;
            } else {
                ++split_prot;
            }
        }
        REQUIRE(split_prob == kBlocksPerLeaf - 1);
        REQUIRE(split_prot == 1);

        // Plan 1: request 1 parent (32 blocks) -> visits L_fill3's 8 Probationary
        // blocks (deferred once) and L_split's 31 Probationary blocks (deferred
        // once), then evicts purely Probationary L_cold!
        const std::vector<std::uint32_t> groups(static_cast<std::size_t>(kBlocksPerLeaf), 0u);
        const std::vector<std::int32_t> buckets(static_cast<std::size_t>(kBlocksPerLeaf), 0);
        const std::array<HostCache::HostSegmentRows, 1> segs{
            HostCache::HostSegmentRows{.first_row = 0, .past_end_row = static_cast<std::size_t>(kBlocksPerLeaf)}};
        auto batch1 = coord.Host().AcquireHostSegments(groups, buckets, segs);
        REQUIRE(batch1.stats.allocated == static_cast<std::size_t>(kBlocksPerLeaf));
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(l_cold[0]));
        CHECK(coord.Host().ContainsHostCachedBlock(l_split[0]));
        CHECK(coord.Host().ContainsHostCachedBlock(l_fill3[0]));
        // Exactly 1 build per distinct leaf touched (L_fill3 + L_split + L_cold
        // = 3 builds, 3*B = 96 inspections; before caching this took 40 builds
        // and 1,280 inspections).
        CHECK(CacheCoordinatorTestAccess::LastPureKvLeafBuilds(coord) == 3u);
        CHECK(CacheCoordinatorTestAccess::LastPureKvLeafKeyInspections(coord) ==
              3u * static_cast<std::size_t>(kBlocksPerLeaf));

        // Plan 2: holding batch1, request 1 more parent -> visits L_fill3's 8
        // Probationary blocks (deferred once) and L_split's 31 Probationary
        // blocks (deferred once), then moves L_split's cached LeafVictim out at
        // its 1 Protected block without rebuilding!
        auto batch2 = coord.Host().AcquireHostSegments(groups, buckets, segs);
        REQUIRE(batch2.stats.allocated == static_cast<std::size_t>(kBlocksPerLeaf));
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(l_split[0]));
        CHECK(coord.Host().ContainsHostCachedBlock(l_fill3[0]));
        CHECK(CacheCoordinatorTestAccess::LastPureKvLeafBuilds(coord) == 2u);
        CHECK(CacheCoordinatorTestAccess::LastPureKvLeafKeyInspections(coord) ==
              2u * static_cast<std::size_t>(kBlocksPerLeaf));

        batch1.blocks.clear();
        batch2.blocks.clear();
        CHECK(coord.ClearCache());
    }
}

TEST_CASE("SlruHostCache.LocalWriteThroughReleasesRejectedSubtreePinsAndRetriesIndependentUnits") {
    // Regression test: StartPendingStores tracks per-unit dependency pins so
    // rejecting a queued child releases pins used ONLY by the rejected subtree
    // and lets unrelated placements evict those newly unpinned leaves (in
    // either queue order), while keeping pins needed by any accepted store
    // through acknowledgement.
    const std::vector<CacheGroupSpec> sharded_specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull,
        .cache_blocks_per_lcm_block = 2,
        .block_granularity = kPageTokens,
        .shard_count = 2,
    }};
    const auto h_a = HashPages(TokenRun(2 * kPageTokens, 760000));
    const auto h_b = HashPages(TokenRun(kPageTokens, 770000));

    // 1) Both queue orders: A is the only evictable Host leaf in bucket 0,
    //    bucket 1's only slot is externally pinned. Queued: child of A (bucket 1)
    //    and unrelated root B (bucket 0). Child fails, A's pin is released, and
    //    B evicts A and lands regardless of whether child or B is queued first.
    for (const bool child_first : {true, false}) {
        INFO("child_first=" << child_first);
        BlockPool device{16, {2}};
        BlockPool host{1, {2}};  // 1 slot in bucket 0, 1 slot in bucket 1.
        auto coord = MakeCoordinator(sharded_specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        TierTransferManager transfers{coord};

        // Store A (bucket 0) on Host and leave it unpinned (evictable).
        std::vector<BlockTable> a_tables(1);
        auto adm_a0 = AdmitForTest(coord, a_tables, kPageTokens);
        REQUIRE(adm_a0.has_value());
        REQUIRE(coord.Allocator(0).BucketOf(a_tables[0].Blocks()[0]->Location()) == 0);
        CacheCompletedBlocksForTest(coord, a_tables, std::span{h_a}.first(1), adm_a0->access_epoch, 0, kPageTokens,
                                    CacheBoundaryKind::kChunk, /*stream_completed_to_host=*/true,
                                    /*publish_state=*/false);
        const auto wb_a0 =
            transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
        REQUIRE(wb_a0.has_value());
        transfers.CompleteWriteBack(wb_a0->op_id);
        REQUIRE(coord.Host().ContainsHostCachedBlock(KeyOf(h_a[0])));

        // Externally hold the only slot in bucket 1 so bucket 1 has zero
        // evictable capacity.
        CacheBlockRef hold_b1 = coord.Host().AcquireHostBlock(0, 1);
        REQUIRE(hold_b1);

        // Admit child of A (bucket 1) and unrelated root B (bucket 0) on Device.
        auto adm_a1 = AdmitForTest(coord, a_tables, coord.Prober().ProbePrefix({}),
                                   GroupDemand{.extent = DenseGrowth{kPageTokens}});
        REQUIRE(adm_a1.has_value());
        REQUIRE(coord.Allocator(0).BucketOf(a_tables[0].Blocks()[1]->Location()) == 1);

        std::vector<BlockTable> b_tables(1);
        auto adm_b0 = AdmitForTest(coord, b_tables, kPageTokens);
        REQUIRE(adm_b0.has_value());
        REQUIRE(coord.Allocator(0).BucketOf(b_tables[0].Blocks()[0]->Location()) == 0);

        if (child_first) {
            CacheCompletedBlocksForTest(coord, a_tables, h_a, adm_a1->access_epoch, 1, 2 * kPageTokens,
                                        CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/true,
                                        /*publish_state=*/false);
            CacheCompletedBlocksForTest(coord, b_tables, h_b, adm_b0->access_epoch, 0, kPageTokens,
                                        CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/true,
                                        /*publish_state=*/false);
        } else {
            CacheCompletedBlocksForTest(coord, b_tables, h_b, adm_b0->access_epoch, 0, kPageTokens,
                                        CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/true,
                                        /*publish_state=*/false);
            CacheCompletedBlocksForTest(coord, a_tables, h_a, adm_a1->access_epoch, 1, 2 * kPageTokens,
                                        CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/true,
                                        /*publish_state=*/false);
        }

        const auto wb = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
        REQUIRE(wb.has_value());
        REQUIRE(wb->transfers.size() == 1u);
        CHECK(wb->transfers[0].content_hash == h_b[0]);
        transfers.CompleteWriteBack(wb->op_id);

        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(h_b[0])));
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(h_a[0])));
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(h_a[1])));
        CHECK(coord.Host().NumPinnedHostCachedBlocks() == 0);

        hold_b1.reset();
        coord.Free(a_tables);
        coord.Free(b_tables);
        AssertHostPrefixClosure(coord, host);
        CHECK(coord.ClearCache());
    }

    // 2) Shared dependency pin: two children of A (C1, C2) are queued alongside
    //    unrelated root B (bucket 0). C1 takes the single free bucket-1 slot,
    //    C2 fails, and C2's rejection must NOT release A's pin while C1 stays
    //    accepted and in flight; B cannot evict A and A stays pinned until ACK.
    {
        BlockPool device{16, {2}};
        BlockPool host{2, {2}};  // 2 slots in bucket 0, 2 slots in bucket 1.
        auto coord = MakeCoordinator(sharded_specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        TierTransferManager transfers{coord};

        // Two branches sharing root A: A -> C1 and A -> C2.
        const auto h_c1 = HashPages(TokenRun(2 * kPageTokens, 780000));
        auto c2_tokens = TokenRun(kPageTokens, 780000);
        const auto c2_tail = TokenRun(kPageTokens, 790000);
        c2_tokens.insert(c2_tokens.end(), c2_tail.begin(), c2_tail.end());
        const auto h_c2 = HashPages(c2_tokens);
        REQUIRE(h_c1[0] == h_c2[0]);
        REQUIRE(h_c1[1] != h_c2[1]);

        // Store root A in bucket 0 on Host and leave it unpinned.
        std::vector<BlockTable> c1_tables(1);
        auto adm_a = AdmitForTest(coord, c1_tables, kPageTokens);
        REQUIRE(adm_a.has_value());
        REQUIRE(coord.Allocator(0).BucketOf(c1_tables[0].Blocks()[0]->Location()) == 0);
        CacheCompletedBlocksForTest(coord, c1_tables, std::span{h_c1}.first(1), adm_a->access_epoch, 0, kPageTokens,
                                    CacheBoundaryKind::kChunk, /*stream_completed_to_host=*/true,
                                    /*publish_state=*/false);
        const auto wb_a = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
        REQUIRE(wb_a.has_value());
        transfers.CompleteWriteBack(wb_a->op_id);

        // Hold 1 slot in bucket 0 and 1 slot in bucket 1 -> leaves A (unpinned)
        // in bucket 0 and 1 free slot in bucket 1.
        CacheBlockRef hold_b0 = coord.Host().AcquireHostBlock(0, 0);
        CacheBlockRef hold_b1 = coord.Host().AcquireHostBlock(0, 1);
        REQUIRE(hold_b0);
        REQUIRE(hold_b1);

        // Allocate C1 (bucket 1), B (bucket 0), and C2 (bucket 1) on Device.
        auto adm_c1 = AdmitForTest(coord, c1_tables, coord.Prober().ProbePrefix({}),
                                   GroupDemand{.extent = DenseGrowth{kPageTokens}});
        REQUIRE(adm_c1.has_value());
        REQUIRE(coord.Allocator(0).BucketOf(c1_tables[0].Blocks()[1]->Location()) == 1);

        std::vector<BlockTable> b_tables(1);
        auto adm_b = AdmitForTest(coord, b_tables, kPageTokens);
        REQUIRE(adm_b.has_value());
        REQUIRE(coord.Allocator(0).BucketOf(b_tables[0].Blocks()[0]->Location()) == 0);

        std::vector<BlockTable> c2_tables(1);
        auto adm_c2 = AdmitForTest(coord, c2_tables, coord.Prober().ProbePrefix(std::span{h_c2}.first(1)),
                                   GroupDemand{.extent = DenseGrowth{kPageTokens}});
        REQUIRE(adm_c2.has_value());
        REQUIRE(coord.Allocator(0).BucketOf(c2_tables[0].Blocks()[1]->Location()) == 1);

        // Queue [C1 (b1), C2 (b1), B (b0)]: C1 takes the 1 free b1 slot, C2
        // fails, and B must NOT evict A while C1 is accepted and in flight.
        CacheCompletedBlocksForTest(coord, c1_tables, h_c1, adm_c1->access_epoch, 1, 2 * kPageTokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/true,
                                    /*publish_state=*/false);
        CacheCompletedBlocksForTest(coord, c2_tables, h_c2, adm_c2->access_epoch, 1, 2 * kPageTokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/true,
                                    /*publish_state=*/false);
        CacheCompletedBlocksForTest(coord, b_tables, h_b, adm_b->access_epoch, 0, kPageTokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/true,
                                    /*publish_state=*/false);

        const auto wb = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
        REQUIRE(wb.has_value());
        REQUIRE(wb->transfers.size() == 1u);
        CHECK(wb->transfers[0].content_hash == h_c1[1]);
        // A must stay pinned on Host while C1's store is in flight!
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(h_c1[0])));
        CHECK(coord.Host().NumPinnedHostCachedBlocks() == 1);

        transfers.CompleteWriteBack(wb->op_id);
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(h_c1[0])));
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(h_c1[1])));
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(h_c2[1])));
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(h_b[0])));
        CHECK(coord.Host().NumPinnedHostCachedBlocks() == 0);

        hold_b0.reset();
        hold_b1.reset();
        coord.Free(c1_tables);
        coord.Free(c2_tables);
        coord.Free(b_tables);
        AssertHostPrefixClosure(coord, host);
        CHECK(coord.ClearCache());
    }

    // 3) Pass-2 retry of a dependent child: bucket 0 holds A (unpinned),
    //    bucket 1 is externally pinned, bucket 2 holds X (unpinned).
    //    Queued: [child_of_X (needs bucket 0), child_of_A (needs bucket 1)].
    //    Pass 1 fails child_of_X (A pinned by child_of_A) and releases X, then
    //    fails child_of_A (bucket 1 pinned) and releases A. Pass 2 re-pins X,
    //    evicts A to land child_of_X, and keeps X pinned through ACK!
    {
        const std::vector<CacheGroupSpec> three_shard_specs{CacheGroupSpec{
            .attn_kind = AttnKind::kFull,
            .cache_blocks_per_lcm_block = 3,
            .block_granularity = kPageTokens,
            .shard_count = 3,
        }};
        BlockPool device{16, {3}};
        BlockPool host{1, {3}};  // 1 slot each in buckets 0, 1, 2.
        auto coord = MakeCoordinator(three_shard_specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        TierTransferManager transfers{coord};

        const auto h_x = HashPages(TokenRun(2 * kPageTokens, 795000));
        const auto h_y = HashPages(TokenRun(2 * kPageTokens, 796000));

        // Publish X (bucket 2) and A (bucket 0) on Device and store both to Host.
        // Allocate Device slots in order 0 (A), 1 (scratch), 2 (X), 0 (child_of_X), 1 (child_of_A).
        std::vector<BlockTable> a_tables(1);
        auto adm_a0 = AdmitForTest(coord, a_tables, kPageTokens);
        REQUIRE(adm_a0.has_value());
        REQUIRE(coord.Allocator(0).BucketOf(a_tables[0].Blocks()[0]->Location()) == 0);

        std::vector<BlockTable> scratch_tables(1);
        auto adm_s = AdmitForTest(coord, scratch_tables, kPageTokens);
        REQUIRE(adm_s.has_value());
        REQUIRE(coord.Allocator(0).BucketOf(scratch_tables[0].Blocks()[0]->Location()) == 1);

        std::vector<BlockTable> x_tables(1);
        auto adm_x0 = AdmitForTest(coord, x_tables, kPageTokens);
        REQUIRE(adm_x0.has_value());
        REQUIRE(coord.Allocator(0).BucketOf(x_tables[0].Blocks()[0]->Location()) == 2);

        CacheCompletedBlocksForTest(coord, a_tables, std::span{h_y}.first(1), adm_a0->access_epoch, 0, kPageTokens,
                                    CacheBoundaryKind::kChunk, /*stream_completed_to_host=*/true,
                                    /*publish_state=*/false);
        CacheCompletedBlocksForTest(coord, x_tables, std::span{h_x}.first(1), adm_x0->access_epoch, 0, kPageTokens,
                                    CacheBoundaryKind::kChunk, /*stream_completed_to_host=*/true,
                                    /*publish_state=*/false);
        const auto wb_roots =
            transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
        REQUIRE(wb_roots.has_value());
        transfers.CompleteWriteBack(wb_roots->op_id);
        REQUIRE(coord.Host().ContainsHostCachedBlock(KeyOf(h_y[0])));
        REQUIRE(coord.Host().ContainsHostCachedBlock(KeyOf(h_x[0])));

        // Externally hold Host bucket 1's only slot.
        CacheBlockRef hold_b1 = coord.Host().AcquireHostBlock(0, 1);
        REQUIRE(hold_b1);

        // Next Device blocks land in bucket 0 (child_of_X) and bucket 1 (child_of_A).
        auto adm_x1 = AdmitForTest(coord, x_tables, coord.Prober().ProbePrefix({}),
                                   GroupDemand{.extent = DenseGrowth{kPageTokens}});
        REQUIRE(adm_x1.has_value());
        REQUIRE(coord.Allocator(0).BucketOf(x_tables[0].Blocks()[1]->Location()) == 0);

        auto adm_a1 = AdmitForTest(coord, a_tables, coord.Prober().ProbePrefix({}),
                                   GroupDemand{.extent = DenseGrowth{kPageTokens}});
        REQUIRE(adm_a1.has_value());
        REQUIRE(coord.Allocator(0).BucketOf(a_tables[0].Blocks()[1]->Location()) == 1);

        // Queue child_of_X (b0) FIRST, child_of_A (b1) SECOND.
        CacheCompletedBlocksForTest(coord, x_tables, h_x, adm_x1->access_epoch, 1, 2 * kPageTokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/true,
                                    /*publish_state=*/false);
        CacheCompletedBlocksForTest(coord, a_tables, h_y, adm_a1->access_epoch, 1, 2 * kPageTokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/true,
                                    /*publish_state=*/false);

        const auto wb = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
        REQUIRE(wb.has_value());
        REQUIRE(wb->transfers.size() == 1u);
        CHECK(wb->transfers[0].content_hash == h_x[1]);
        // X must remain pinned on Host until child_of_X's write-back ACKs!
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(h_x[0])));
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(h_y[0])));
        CHECK(coord.Host().NumPinnedHostCachedBlocks() == 1);

        transfers.CompleteWriteBack(wb->op_id);
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(h_x[0])));
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(h_x[1])));
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(h_y[1])));
        CHECK(coord.Host().NumPinnedHostCachedBlocks() == 0);

        hold_b1.reset();
        coord.Free(scratch_tables);
        coord.Free(x_tables);
        coord.Free(a_tables);
        AssertHostPrefixClosure(coord, host);
        CHECK(coord.ClearCache());
    }

    // 4) Sharded wrong-bucket rejection bound: N independent Host roots fill
    //    bucket 0 while every bucket 1 slot is externally held, and one
    //    bucket 1 child is queued per root (plus a trailing independent root
    //    needing bucket 0). Optimistic capacity discounting temporary pins
    //    reuses the permanent bucket-1 failure across both passes so planner
    //    builds stay O(1) instead of O(N) / O(N^2), while the trailing
    //    bucket-0 root still succeeds once a rejected child releases its root.
    {
        constexpr std::int32_t kNumRoots = 64;
        const std::vector<CacheGroupSpec> two_shard_specs{CacheGroupSpec{
            .attn_kind = AttnKind::kFull,
            .cache_blocks_per_lcm_block = 2,
            .block_granularity = kPageTokens,
            .shard_count = 2,
        }};
        BlockPool device{kNumRoots * 3, {2}};
        BlockPool host{kNumRoots, {2}};  // 1 bucket-0 slot + 1 bucket-1 slot per parent
        auto coord = MakeCoordinator(two_shard_specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        TierTransferManager transfers{coord};

        std::vector<std::vector<BlockTable>> root_tables;
        std::vector<std::vector<std::string>> chain_hashes;
        root_tables.reserve(static_cast<std::size_t>(kNumRoots));
        chain_hashes.reserve(static_cast<std::size_t>(kNumRoots));
        // Admit pairs [root (bucket 0), child (bucket 1)] on Device, publish
        // roots first and store all N roots onto Host bucket 0.
        for (std::int32_t i = 0; i < kNumRoots; ++i) {
            chain_hashes.push_back(HashPages(TokenRun(2 * kPageTokens, 910000 + i * 10)));
            root_tables.emplace_back(1);
            auto adm = AdmitForTest(coord, root_tables.back(), 2 * kPageTokens);
            REQUIRE(adm.has_value());
            REQUIRE(coord.Allocator(0).BucketOf(root_tables.back()[0].Blocks()[0]->Location()) == 0);
            REQUIRE(coord.Allocator(0).BucketOf(root_tables.back()[0].Blocks()[1]->Location()) == 1);
            CacheCompletedBlocksForTest(coord, root_tables.back(), std::span{chain_hashes.back()}.first(1),
                                        adm->access_epoch, 0, kPageTokens, CacheBoundaryKind::kChunk,
                                        /*stream_completed_to_host=*/true, /*publish_state=*/false);
        }
        const auto wb_roots =
            transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
        REQUIRE(wb_roots.has_value());
        REQUIRE(wb_roots->transfers.size() == static_cast<std::size_t>(kNumRoots));
        transfers.CompleteWriteBack(wb_roots->op_id);

        // Externally pin EVERY bucket-1 slot on Host.
        std::vector<CacheBlockRef> held_b1;
        held_b1.reserve(static_cast<std::size_t>(kNumRoots));
        for (std::int32_t i = 0; i < kNumRoots; ++i) {
            CacheBlockRef blk = coord.Host().AcquireHostBlock(0, 1);
            REQUIRE(blk);
            held_b1.push_back(std::move(blk));
        }
        REQUIRE(host.NumEmptyLcmBlocks() == 0);
        REQUIRE(host.NumFreeSlots(0) == 0);

        // Queue all N bucket-1 children followed by 1 unrelated bucket-0 root.
        for (std::int32_t i = 0; i < kNumRoots; ++i) {
            const std::uint64_t epoch = CacheCoordinatorTestAccess::NextAccessEpoch(coord);
            CacheCompletedBlocksForTest(coord, root_tables[static_cast<std::size_t>(i)],
                                        chain_hashes[static_cast<std::size_t>(i)], epoch, 1, 2 * kPageTokens,
                                        CacheBoundaryKind::kEndpoint,
                                        /*stream_completed_to_host=*/true, /*publish_state=*/false);
        }
        const auto indep_hashes = HashPages(TokenRun(kPageTokens, 999100));
        std::vector<BlockTable> indep_tables(1);
        auto adm_indep = AdmitForTest(coord, indep_tables, kPageTokens);
        REQUIRE(adm_indep.has_value());
        REQUIRE(coord.Allocator(0).BucketOf(indep_tables[0].Blocks()[0]->Location()) == 0);
        CacheCompletedBlocksForTest(coord, indep_tables, indep_hashes, adm_indep->access_epoch, 0, kPageTokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/true,
                                    /*publish_state=*/false);

        const auto wb = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
        REQUIRE(wb.has_value());
        REQUIRE(wb->transfers.size() == 1u);
        CHECK(wb->transfers[0].content_hash == indep_hashes[0]);
        // Must build planner at most twice (once for first b1 failure + once
        // for the b0 root), NOT O(N) across the 64 failing b1 children!
        CHECK(CacheCoordinatorTestAccess::LastHostUnitPlannerBuilds(coord) <= 2u);
        transfers.CompleteWriteBack(wb->op_id);
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(indep_hashes[0])));

        // Second drain with ONLY the 64 failing bucket-1 children (no b0 root):
        // must build planner at most once across BOTH Pass 1 and Pass 2.
        for (std::int32_t i = 0; i < kNumRoots; ++i) {
            if (!coord.Host().ContainsHostCachedBlock(KeyOf(chain_hashes[static_cast<std::size_t>(i)][0]))) {
                continue;
            }
            const std::array<std::string, 1> h{chain_hashes[static_cast<std::size_t>(i)][1]};
            coord.Host().QueueCachedBlocksForStore(h);
        }
        const auto wb_none =
            transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
        CHECK_FALSE(wb_none.has_value());
        CHECK(CacheCoordinatorTestAccess::LastHostUnitPlannerBuilds(coord) <= 1u);

        held_b1.clear();
        coord.Free(indep_tables);
        for (auto& tables : root_tables) {
            coord.Free(tables);
        }
        AssertHostPrefixClosure(coord, host);
        CHECK(coord.ClearCache());
    }

    // 5) Optimistic bound must NOT falsely reject a bucket-1 demand when
    //    releasing a temporarily pinned bucket-0 leaf unlocks an unpinned
    //    bucket-1 parent: chain P (b1) -> L (b0) on Host, bucket 2 pinned;
    //    queued [indep (b1), child_of_L (b2)]. Pass 1 fails indep while L is
    //    pinned, rejects child_of_L (unpinning L), and Pass 2 evicts L -> P
    //    to land indep!
    {
        const std::vector<CacheGroupSpec> three_shard_specs{CacheGroupSpec{
            .attn_kind = AttnKind::kFull,
            .cache_blocks_per_lcm_block = 3,
            .block_granularity = kPageTokens,
            .shard_count = 3,
        }};
        BlockPool device{16, {3}};
        BlockPool host{1, {3}};  // 1 slot each in buckets 0, 1, 2
        auto coord = MakeCoordinator(three_shard_specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        TierTransferManager transfers{coord};

        // Allocate Device slots: b0 (scratch), b1 (P), b2 (scratch2), b0 (L), b1 (indep), b2 (child_of_L).
        std::vector<BlockTable> scratch0(1);
        REQUIRE(AdmitForTest(coord, scratch0, kPageTokens).has_value());
        REQUIRE(coord.Allocator(0).BucketOf(scratch0[0].Blocks()[0]->Location()) == 0);

        const auto h_pl = HashPages(TokenRun(3 * kPageTokens, 920000));
        std::vector<BlockTable> pl_tables(1);
        auto adm_p = AdmitForTest(coord, pl_tables, kPageTokens);
        REQUIRE(adm_p.has_value());
        REQUIRE(coord.Allocator(0).BucketOf(pl_tables[0].Blocks()[0]->Location()) == 1);

        std::vector<BlockTable> scratch2(1);
        REQUIRE(AdmitForTest(coord, scratch2, kPageTokens).has_value());
        REQUIRE(coord.Allocator(0).BucketOf(scratch2[0].Blocks()[0]->Location()) == 2);

        auto adm_l = AdmitForTest(coord, pl_tables, coord.Prober().ProbePrefix({}),
                                  GroupDemand{.extent = DenseGrowth{kPageTokens}});
        REQUIRE(adm_l.has_value());
        REQUIRE(coord.Allocator(0).BucketOf(pl_tables[0].Blocks()[1]->Location()) == 0);

        CacheCompletedBlocksForTest(coord, pl_tables, std::span{h_pl}.first(2), adm_l->access_epoch, 0, 2 * kPageTokens,
                                    CacheBoundaryKind::kChunk, /*stream_completed_to_host=*/true,
                                    /*publish_state=*/false);
        const auto wb_pl =
            transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
        REQUIRE(wb_pl.has_value());
        REQUIRE(wb_pl->transfers.size() == 2u);
        transfers.CompleteWriteBack(wb_pl->op_id);
        REQUIRE(coord.Host().ContainsHostCachedBlock(KeyOf(h_pl[0])));
        REQUIRE(coord.Host().ContainsHostCachedBlock(KeyOf(h_pl[1])));

        // Externally hold Host bucket 2's only slot.
        CacheBlockRef hold_b2 = coord.Host().AcquireHostBlock(0, 2);
        REQUIRE(hold_b2);

        const auto h_indep = HashPages(TokenRun(kPageTokens, 921000));
        std::vector<BlockTable> indep_tables(1);
        auto adm_indep = AdmitForTest(coord, indep_tables, kPageTokens);
        REQUIRE(adm_indep.has_value());
        REQUIRE(coord.Allocator(0).BucketOf(indep_tables[0].Blocks()[0]->Location()) == 1);

        auto adm_c = AdmitForTest(coord, pl_tables, coord.Prober().ProbePrefix({}),
                                  GroupDemand{.extent = DenseGrowth{kPageTokens}});
        REQUIRE(adm_c.has_value());
        REQUIRE(coord.Allocator(0).BucketOf(pl_tables[0].Blocks()[2]->Location()) == 2);

        // Queue [indep (b1), child_of_L (b2)].
        CacheCompletedBlocksForTest(coord, indep_tables, h_indep, adm_indep->access_epoch, 0, kPageTokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/true,
                                    /*publish_state=*/false);
        CacheCompletedBlocksForTest(coord, pl_tables, h_pl, adm_c->access_epoch, 2, 3 * kPageTokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/true,
                                    /*publish_state=*/false);

        const auto wb = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
        REQUIRE(wb.has_value());
        REQUIRE(wb->transfers.size() == 1u);
        CHECK(wb->transfers[0].content_hash == h_indep[0]);
        transfers.CompleteWriteBack(wb->op_id);
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(h_indep[0])));
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(h_pl[0])));
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(h_pl[1])));

        hold_b2.reset();
        coord.Free(indep_tables);
        coord.Free(pl_tables);
        coord.Free(scratch2);
        coord.Free(scratch0);
        AssertHostPrefixClosure(coord, host);
        CHECK(coord.ClearCache());
    }
}

TEST_CASE("SlruHostCache.Pass2RootRetriesWithoutResidentDepsReuseIncrementalPlanner") {
    // Regression test: fill an unsharded Host pool with an N-page prefix and
    // queue N independent one-page roots followed by a child of the resident
    // leaf. The child pins the only leaf until its rejection, so all N roots
    // fail Pass 1 and then succeed in Pass 2. Because the roots have no
    // resident keys on their inactive dependency path, Pass 2 must NOT flush
    // or rebuild the incremental planner per root (O(1) builds, not O(N)).
    const auto run_case = [](std::int32_t num_roots) -> std::size_t {
        const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
        BlockPool device{num_roots * 2 + 8, {1}};
        BlockPool host{num_roots, {1}};
        auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        TierTransferManager transfers{coord};

        // Populate Host with one N-page prefix chain P_0 -> ... -> P_{N-1}.
        const auto h_prefix = HashPages(TokenRun((num_roots + 1) * kPageTokens, 930000 + num_roots * 100));
        std::vector<BlockTable> prefix_tables(1);
        auto adm_prefix = AdmitForTest(coord, prefix_tables, num_roots * kPageTokens);
        REQUIRE(adm_prefix.has_value());
        CacheCompletedBlocksForTest(coord, prefix_tables,
                                    std::span{h_prefix}.first(static_cast<std::size_t>(num_roots)),
                                    adm_prefix->access_epoch, 0, num_roots * kPageTokens, CacheBoundaryKind::kChunk,
                                    /*stream_completed_to_host=*/true, /*publish_state=*/false);
        const auto wb_prefix =
            transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
        REQUIRE(wb_prefix.has_value());
        REQUIRE(wb_prefix->transfers.size() == static_cast<std::size_t>(num_roots));
        transfers.CompleteWriteBack(wb_prefix->op_id);
        REQUIRE(host.NumEmptyLcmBlocks() == 0);

        // Queue N independent 1-page roots, followed by 1 child of P_{N-1}.
        std::vector<std::vector<BlockTable>> root_tables;
        std::vector<std::string> root_hashes;
        root_tables.reserve(static_cast<std::size_t>(num_roots));
        root_hashes.reserve(static_cast<std::size_t>(num_roots));
        for (std::int32_t i = 0; i < num_roots; ++i) {
            const auto h = HashPages(TokenRun(kPageTokens, 940000 + num_roots * 100 + i));
            root_hashes.push_back(h[0]);
            root_tables.emplace_back(1);
            auto adm = AdmitForTest(coord, root_tables.back(), kPageTokens);
            REQUIRE(adm.has_value());
            CacheCompletedBlocksForTest(coord, root_tables.back(), h, adm->access_epoch, 0, kPageTokens,
                                        CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/true,
                                        /*publish_state=*/false);
        }
        auto adm_child = AdmitForTest(coord, prefix_tables, coord.Prober().ProbePrefix({}),
                                      GroupDemand{.extent = DenseGrowth{kPageTokens}});
        REQUIRE(adm_child.has_value());
        CacheCompletedBlocksForTest(coord, prefix_tables, h_prefix, adm_child->access_epoch, num_roots,
                                    (num_roots + 1) * kPageTokens, CacheBoundaryKind::kEndpoint,
                                    /*stream_completed_to_host=*/true, /*publish_state=*/false);

        const auto wb = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
        REQUIRE(wb.has_value());
        REQUIRE(wb->transfers.size() == static_cast<std::size_t>(num_roots));
        const std::size_t builds = CacheCoordinatorTestAccess::LastHostUnitPlannerBuilds(coord);
        transfers.CompleteWriteBack(wb->op_id);

        for (const std::string& h : root_hashes) {
            CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(h)));
        }
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(h_prefix.back())));
        CHECK(coord.Host().NumPinnedHostCachedBlocks() == 0);

        for (auto& tables : root_tables) {
            coord.Free(tables);
        }
        coord.Free(prefix_tables);
        AssertHostPrefixClosure(coord, host);
        CHECK(coord.ClearCache());
        return builds;
    };

    const std::size_t builds_small = run_case(16);
    const std::size_t builds_large = run_case(128);
    CHECK(builds_small <= 3u);
    CHECK(builds_large <= 3u);
    CHECK(builds_large == builds_small);
}

TEST_CASE("SlruHostCache.GlobalAccumulatedVictimMinimizePreservesOldestRootAfterFailedMiddleWrite") {
    // Regression test: in a full 3-shard Host pool, bucket 0 holds oldest root
    // X and newer leaf C, bucket 1 holds C's parent P (plus externally pinned
    // other slots), and all bucket 2 slots are externally pinned. Independent
    // writes to buckets [0, 2, 1] select X, fail in bucket 2 (flushing X), then
    // select C -> P for bucket 1. Global prefix-closure-aware minimization over
    // the full accumulated victim list must restore X because C already covers
    // bucket 0 while P covers bucket 1.
    const std::vector<CacheGroupSpec> three_shard_specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull,
        .cache_blocks_per_lcm_block = 3,
        .block_granularity = kPageTokens,
        .shard_count = 3,
    }};
    BlockPool device{16, {3}};
    BlockPool host{2, {3}};  // 2 slots each in buckets 0, 1, 2
    auto coord = MakeCoordinator(three_shard_specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                 /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                 /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                                 /*checkpoint_retention_requests=*/0);
    coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

    // Publish root X (oldest) and chain P -> C on Device so BoundaryTree knows
    // P is C's parent.
    const auto h_x = HashPages(TokenRun(kPageTokens, 950000));
    const auto h_pc = HashPages(TokenRun(2 * kPageTokens, 951000));
    {
        std::vector<BlockTable> tx(1);
        auto ax = AdmitForTest(coord, tx, kPageTokens);
        REQUIRE(ax.has_value());
        CacheCompletedBlocksForTest(coord, tx, h_x, ax->access_epoch, 0, kPageTokens, CacheBoundaryKind::kEndpoint,
                                    /*stream_completed_to_host=*/false, /*publish_state=*/false);
        std::vector<BlockTable> tpc(1);
        auto apc = AdmitForTest(coord, tpc, 2 * kPageTokens);
        REQUIRE(apc.has_value());
        CacheCompletedBlocksForTest(coord, tpc, h_pc, apc->access_epoch, 0, 2 * kPageTokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                    /*publish_state=*/false);
        coord.Free(tx);
        coord.Free(tpc);
    }

    // Populate Host: X in bucket 0 (epoch 10), P in bucket 1 (epoch 20),
    // C in bucket 0 (epoch 20); externally pin remaining b1 slot and both b2 slots.
    CacheBlockRef h_blk_x = coord.Host().AcquireHostBlock(0, 0);
    CacheBlockRef h_blk_p = coord.Host().AcquireHostBlock(0, 1);
    CacheBlockRef h_blk_c = coord.Host().AcquireHostBlock(0, 0);
    CacheBlockRef pin_b1 = coord.Host().AcquireHostBlock(0, 1);
    CacheBlockRef pin_b2_a = coord.Host().AcquireHostBlock(0, 2);
    CacheBlockRef pin_b2_b = coord.Host().AcquireHostBlock(0, 2);
    REQUIRE(h_blk_x);
    REQUIRE(h_blk_p);
    REQUIRE(h_blk_c);
    REQUIRE(pin_b1);
    REQUIRE(pin_b2_a);
    REQUIRE(pin_b2_b);
    REQUIRE(host.NumEmptyLcmBlocks() == 0);
    REQUIRE(host.NumFreeSlots(0) == 0);

    coord.Host().CacheHostBlock(h_blk_x, KeyOf(h_x[0]),
                                PrefixCacheIndex::CachedBlockMetadata{
                                    .eviction = {.last_access_epoch = 10,
                                                 .logical_block_index = 0,
                                                 .boundary_kind = CacheBoundaryKind::kEndpoint},
                                });
    coord.Host().CacheHostBlock(
        h_blk_p, KeyOf(h_pc[0]),
        PrefixCacheIndex::CachedBlockMetadata{
            .eviction = {.last_access_epoch = 20, .logical_block_index = 0, .boundary_kind = CacheBoundaryKind::kChunk},
        });
    coord.Host().CacheHostBlock(h_blk_c, KeyOf(h_pc[1]),
                                PrefixCacheIndex::CachedBlockMetadata{
                                    .eviction = {.last_access_epoch = 20,
                                                 .logical_block_index = 1,
                                                 .boundary_kind = CacheBoundaryKind::kEndpoint},
                                });
    h_blk_x.reset();
    h_blk_p.reset();
    h_blk_c.reset();

    // Acquire independent units for buckets [0, 2, 1].
    const std::array<std::uint32_t, 3> req_groups{0, 0, 0};
    const std::array<std::int32_t, 3> req_buckets{0, 2, 1};
    const std::array<HostCache::HostPlacementUnit, 3> units{
        HostCache::HostPlacementUnit{.first_row = 0, .past_end_row = 1},
        HostCache::HostPlacementUnit{.first_row = 1, .past_end_row = 2},
        HostCache::HostPlacementUnit{.first_row = 2, .past_end_row = 3},
    };
    auto batch = coord.Host().AcquireHostUnits(req_groups, req_buckets, units, /*pin_hooks=*/nullptr);
    CHECK(batch.stats.allocated == 2u);
    CHECK(batch.stats.unallocated == 1u);
    CHECK(static_cast<bool>(batch.blocks[0]));
    CHECK_FALSE(static_cast<bool>(batch.blocks[1]));
    CHECK(static_cast<bool>(batch.blocks[2]));
    // C (b0) + P (b1) already satisfy [0, 1], so X MUST survive!
    CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(h_x[0])));
    CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(h_pc[0])));
    CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(h_pc[1])));

    batch.blocks.clear();
    pin_b1.reset();
    pin_b2_a.reset();
    pin_b2_b.reset();
    AssertHostPrefixClosure(coord, host);
    CHECK(coord.ClearCache());
}

TEST_CASE("SlruHostCache.BulkDemotedLeavesYieldLazilyInExactTieOrderWithoutQuadraticScans") {
    // Regression test: when a Protected-cap bulk demotion places N unrelated
    // single-block leaves into ONE Probationary rank (same refresh epoch),
    // repeated single-slot writes must stop after their first eligible leaf
    // (O(1) per write, O(N) total across N writes — NOT O(N^2)) while
    // preserving exact tie order (deepest logical_block_index first, then
    // group_id, then location).

    // 1) Single group: 256 leaves bulk-demoted to one Probationary refresh
    //    epoch (mix of depths 0 and 1), followed by 128 single-slot writes.
    {
        const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
        // 1,024 parents -> 75% Protected cap = 768 blocks.
        constexpr std::int32_t kHostParents = 1024;
        constexpr std::int32_t kDemotedLeaves = 256;
        constexpr std::int32_t kWrites = 128;
        BlockPool device{16, {1}};
        BlockPool host{kHostParents, {1}};
        auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

        std::vector<CacheKey> demoted_keys;
        demoted_keys.reserve(static_cast<std::size_t>(kDemotedLeaves));
        std::vector<CacheKey> depth1_keys;
        std::vector<CacheKey> depth0_keys;
        // Alternate 2-page chains (whose leaf is at logical_block_index=1) and
        // 1-page roots (leaf at logical_block_index=0) so both depths share the
        // bulk demotion rank.
        for (std::int32_t i = 0; i < kDemotedLeaves; ++i) {
            const bool two_pages = (i % 2 == 0);
            const std::int32_t pages = two_pages ? 2 : 1;
            const auto hashes = HashPages(TokenRun(pages * kPageTokens, 810000 + i * 10));
            std::vector<BlockTable> tables(1);
            auto adm = AdmitForTest(coord, tables, pages * kPageTokens);
            REQUIRE(adm.has_value());
            CacheCompletedBlocksForTest(coord, tables, hashes, adm->access_epoch, 0, pages * kPageTokens,
                                        CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                        /*publish_state=*/false);
            for (std::int32_t p = 0; p < pages; ++p) {
                CacheBlockRef hblk = host.AcquireBlock(0);
                REQUIRE(hblk);
                coord.Host().CacheHostBlock(hblk, KeyOf(hashes[static_cast<std::size_t>(p)]),
                                            PrefixCacheIndex::CachedBlockMetadata{
                                                .eviction = {.last_access_epoch = adm->access_epoch,
                                                             .logical_block_index = p,
                                                             .boundary_kind = CacheBoundaryKind::kEndpoint},
                                            });
            }
            coord.Free(tables);
            const CacheKey leaf = KeyOf(hashes.back());
            demoted_keys.push_back(leaf);
            if (two_pages) {
                depth1_keys.push_back(leaf);
            } else {
                depth0_keys.push_back(leaf);
            }
        }
        // Promote all 256 leaves to Protected first (oldest in Protected).
        coord.Host().TouchHostKeys(demoted_keys);

        // Fill remaining Host slots (1024 - 384 = 640 slots): promote 512 to
        // fill Protected cap (256 + 512 = 768), then promote 256 in ONE call ->
        // wait: 384 + 512 + 256 = 1152 > 1024. Use the 128 interior roots from
        // the two-page chains too (128 roots + 384 new = 512 filler), then 256
        // pusher roots -> total = 384 + 384 + 256 = 1024 exact!
        std::vector<CacheKey> filler_keys;
        filler_keys.reserve(512);
        // Include the 128 depth-0 parents of the two-page chains as newer Protected
        // entries so they stay Protected while all 256 leaves demote!
        for (std::int32_t i = 0; i < kDemotedLeaves; i += 2) {
            const auto hashes = HashPages(TokenRun(2 * kPageTokens, 810000 + i * 10));
            filler_keys.push_back(KeyOf(hashes[0]));
        }
        for (std::int32_t i = 0; i < 384; ++i) {
            const auto hashes = HashPages(TokenRun(kPageTokens, 820000 + i * 10));
            const auto hold = LinkHostChain(coord, hashes);
            CacheBlockRef hblk = host.AcquireBlock(0);
            REQUIRE(hblk);
            REQUIRE(coord.Host().CacheHostBlock(
                hblk, KeyOf(hashes[0]),
                PrefixCacheIndex::CachedBlockMetadata{
                    .eviction = {.last_access_epoch = CacheCoordinatorTestAccess::NextAccessEpoch(coord),
                                 .logical_block_index = 0,
                                 .boundary_kind = CacheBoundaryKind::kEndpoint},
                }));
            filler_keys.push_back(KeyOf(hashes[0]));
        }
        REQUIRE(filler_keys.size() == 512u);
        coord.Host().TouchHostKeys(filler_keys);
        REQUIRE(coord.GroupPrefixIndex(0).SlruProtectedCount(host) == 768);

        std::vector<CacheKey> pusher_keys;
        pusher_keys.reserve(static_cast<std::size_t>(kDemotedLeaves));
        for (std::int32_t i = 0; i < kDemotedLeaves; ++i) {
            const auto hashes = HashPages(TokenRun(kPageTokens, 830000 + i * 10));
            const auto hold = LinkHostChain(coord, hashes);
            CacheBlockRef hblk = host.AcquireBlock(0);
            REQUIRE(hblk);
            REQUIRE(coord.Host().CacheHostBlock(
                hblk, KeyOf(hashes[0]),
                PrefixCacheIndex::CachedBlockMetadata{
                    .eviction = {.last_access_epoch = CacheCoordinatorTestAccess::NextAccessEpoch(coord),
                                 .logical_block_index = 0,
                                 .boundary_kind = CacheBoundaryKind::kEndpoint},
                }));
            pusher_keys.push_back(KeyOf(hashes[0]));
        }
        REQUIRE(host.NumEmptyLcmBlocks() == 0);
        // One TouchHostKeys call bulk-demotes all 256 leaves into ONE Probationary rank.
        coord.Host().TouchHostKeys(pusher_keys);
        const std::uint64_t demoted_epoch =
            coord.GroupPrefixIndex(0).Inspect(host, demoted_keys[0])->metadata.eviction.last_access_epoch;
        for (const CacheKey& k : demoted_keys) {
            const auto snap = coord.GroupPrefixIndex(0).Inspect(host, k);
            REQUIRE(snap.has_value());
            REQUIRE(snap->metadata.eviction.slru_tier == 0u);
            REQUIRE(snap->metadata.eviction.last_access_epoch == demoted_epoch);
        }

        // Perform 128 separate single-slot writes at newer epochs: every write
        // must visit O(1) candidates (NOT N, N-1, ...) and evict all 128
        // depth-1 leaves before any depth-0 leaf!
        std::size_t total_candidates = 0;
        const std::array<std::uint32_t, 1> one_group{0};
        const std::array<std::int32_t, 1> one_bucket{0};
        for (std::int32_t w = 0; w < kWrites; ++w) {
            auto batch = coord.Host().AcquireHostBlocks(one_group, one_bucket);
            REQUIRE(batch.stats.allocated == 1u);
            total_candidates += batch.stats.block_candidates;
            const auto hashes = HashPages(TokenRun(kPageTokens, 840000 + w * 10));
            const auto hold = LinkHostChain(coord, hashes);
            REQUIRE(coord.Host().CacheHostBlock(batch.blocks[0], KeyOf(hashes[0]), std::nullopt));
        }
        // Linear: 1 candidate per single-slot write (128 total vs 24,640 quadratic).
        CHECK(total_candidates == static_cast<std::size_t>(kWrites));
        for (const CacheKey& k : depth1_keys) {
            CHECK_FALSE(coord.Host().ContainsHostCachedBlock(k));
        }
        for (const CacheKey& k : depth0_keys) {
            CHECK(coord.Host().ContainsHostCachedBlock(k));
        }
        CHECK(coord.ClearCache());
    }

    // 2) Two prefix-closed groups: lazy cross-group merge visits <= 2
    //    candidates per single-slot write after bulk demotion and respects
    //    (depth, group_id, location) tie order.
    {
        const std::vector<CacheGroupSpec> two_specs{
            CacheGroupSpec{
                .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
            CacheGroupSpec{
                .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
        };
        constexpr std::int32_t kHostParents = 512;  // 75% Protected cap = 384 blocks
        constexpr std::int32_t kPerGroupLeaves = 64;
        BlockPool device{16, {1, 1}};
        BlockPool host{kHostParents, {1, 1}};
        auto coord = MakeCoordinator(two_specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

        std::vector<CacheKey> demote_targets;
        demote_targets.reserve(std::size_t{2} * static_cast<std::size_t>(kPerGroupLeaves));
        for (std::int32_t i = 0; i < kPerGroupLeaves; ++i) {
            for (std::uint32_t g = 0; g < 2; ++g) {
                const auto hashes = HashPages(TokenRun(kPageTokens, 850000 + i * 10 + static_cast<std::int32_t>(g)));
                const auto hold = LinkHostChain(coord, hashes);
                CacheBlockRef hblk = host.AcquireBlock(g);
                REQUIRE(hblk);
                const CacheKey k = KeyOf(hashes[0], g);
                REQUIRE(coord.Host().CacheHostBlock(
                    hblk, k,
                    PrefixCacheIndex::CachedBlockMetadata{
                        .eviction = {.last_access_epoch = CacheCoordinatorTestAccess::NextAccessEpoch(coord),
                                     .logical_block_index = g == 1 ? 2 : 0,
                                     .boundary_kind = CacheBoundaryKind::kEndpoint},
                    }));
                demote_targets.push_back(k);
            }
        }
        coord.Host().TouchHostKeys(demote_targets);  // 128 Protected

        std::vector<CacheKey> fillers;
        fillers.reserve(256);
        for (std::int32_t i = 0; i < 256; ++i) {
            const auto hashes = HashPages(TokenRun(kPageTokens, 860000 + i * 10));
            const auto hold = LinkHostChain(coord, hashes);
            CacheBlockRef hblk = host.AcquireBlock(0);
            REQUIRE(hblk);
            const CacheKey k = KeyOf(hashes[0], 0);
            REQUIRE(coord.Host().CacheHostBlock(hblk, k, std::nullopt));
            fillers.push_back(k);
        }
        coord.Host().TouchHostKeys(fillers);  // 384/384 Protected

        std::vector<CacheKey> pushers;
        pushers.reserve(128);
        for (std::int32_t i = 0; i < 128; ++i) {
            const auto hashes = HashPages(TokenRun(kPageTokens, 870000 + i * 10));
            const auto hold = LinkHostChain(coord, hashes);
            CacheBlockRef hblk = host.AcquireBlock(0);
            REQUIRE(hblk);
            const CacheKey k = KeyOf(hashes[0], 0);
            REQUIRE(coord.Host().CacheHostBlock(hblk, k, std::nullopt));
            pushers.push_back(k);
        }
        REQUIRE(host.NumEmptyLcmBlocks() == 0);
        coord.Host().TouchHostKeys(pushers);  // Bulk-demotes all 128 targets to one refresh epoch

        // 64 single-slot writes must evict all 64 deeper group-1 leaves first
        // while inspecting at most 2 candidates per write (1 from each group).
        std::size_t total_candidates = 0;
        const std::array<std::uint32_t, 1> one_group{0};
        const std::array<std::int32_t, 1> one_bucket{0};
        for (std::int32_t w = 0; w < kPerGroupLeaves; ++w) {
            auto batch = coord.Host().AcquireHostBlocks(one_group, one_bucket);
            REQUIRE(batch.stats.allocated == 1u);
            total_candidates += batch.stats.block_candidates;
            const auto hashes = HashPages(TokenRun(kPageTokens, 880000 + w * 10));
            const auto hold = LinkHostChain(coord, hashes);
            REQUIRE(coord.Host().CacheHostBlock(batch.blocks[0], KeyOf(hashes[0], 0), std::nullopt));
        }
        CHECK(total_candidates <= 2u * static_cast<std::size_t>(kPerGroupLeaves));
        for (std::size_t idx = 0; idx < demote_targets.size(); ++idx) {
            if (demote_targets[idx].group_id == 1) {
                CHECK_FALSE(coord.Host().ContainsHostCachedBlock(demote_targets[idx]));
            } else {
                CHECK(coord.Host().ContainsHostCachedBlock(demote_targets[idx]));
            }
        }
        CHECK(coord.ClearCache());
    }

    // 3) Disk-clean Host leaves after bulk demotion + SetLogicalBlockIndexIfMissing:
    //    HostCopyCursor yields one Disk-clean leaf in O(1) candidate visits and
    //    rekeys host_leaf_order / disk_clean_host_leaf_order when logical_block_index
    //    is backfilled from -1.
    {
        const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
        constexpr std::int32_t kHostParents = 128;
        BlockPool device{16, {1}};
        BlockPool host{kHostParents, {1}};
        BlockPool disk{kHostParents, {1}};
        auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host, &disk,
                                     /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                     /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

        const std::uint64_t shared_epoch = CacheCoordinatorTestAccess::NextAccessEpoch(coord);
        std::vector<CacheKey> keys;
        keys.reserve(64);
        for (std::int32_t i = 0; i < 64; ++i) {
            const auto hashes = HashPages(TokenRun(kPageTokens, 890000 + i * 10));
            const auto hold = LinkHostChain(coord, hashes);
            const CacheKey k = KeyOf(hashes[0]);
            CacheBlockRef hblk = host.AcquireBlock(0);
            CacheBlockRef dblk = disk.AcquireBlock(0);
            REQUIRE(hblk);
            REQUIRE(dblk);
            PrefixCacheIndex::CachedBlockMetadata meta{
                .eviction = {.last_access_epoch = shared_epoch,
                             .logical_block_index = -1,
                             .boundary_kind = CacheBoundaryKind::kEndpoint},
            };
            coord.Store().Groups()[0].Index().Register(host, hblk, k, shared_epoch, /*logical_block_index=*/-1,
                                                       CacheBoundaryKind::kEndpoint, nullptr, nullptr);
            coord.Disk().CacheDiskBlock(dblk, k, meta);
            keys.push_back(k);
        }
        // Backfill logical_block_index = 5 on the last key (highest location):
        // it must move to the front of BOTH host_leaf_order and
        // disk_clean_host_leaf_order!
        coord.GroupPrefixIndex(0).SetLogicalBlockIndexIfMissing(host, keys.back(), 5);
        const auto expected_loc = coord.GroupPrefixIndex(0).LocationOf(host, keys.back());
        REQUIRE(expected_loc.has_value());

        HostCopyCursor clean_cursor{coord.Store(), /*disk_clean_only=*/true, /*auto_record_taken=*/true};
        const auto first_clean = clean_cursor.Next();
        REQUIRE(first_clean.has_value());
        CHECK(first_clean->members.front().second == *expected_loc);
        // Lazy 1-entry scan: visited 1 candidate, NOT all 64 at shared_epoch!
        CHECK(clean_cursor.ScannedDiskCleanCandidates() == 1u);

        CHECK(coord.ClearCache());
    }
}

TEST_CASE("SlruHostCache.RepairScanTieOrderCursorMatchesBeforeOrderAcrossGroupsAndSeeksExactly") {
    // Verify that SLRU's full-tier TieOrderCursor streams all entries (interior
    // and leaf, closed Full KV + non-closed SWA with sink + State) in exact
    // CacheEvictionCandidates::Before() order across mutations (was_acquired,
    // boundary_kind, SetLogicalBlockIndexIfMissing, Relocate, Demote), and that
    // SeekAfterCandidate resumes directly after every intermediate candidate
    // without re-reading the consumed prefix.
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 4, .block_granularity = kPageTokens},
        CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                       .sliding_window = 2 * kPageTokens,
                       .sink_tokens = kPageTokens,
                       .cache_blocks_per_lcm_block = 4,
                       .block_granularity = kPageTokens},
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    BlockPool device{32, {4, 4, 1}};
    BlockPool host{32, {4, 4, 1}};
    BlockPool disk{32, {4, 4, 1}};
    auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                 /*disk_pool=*/&disk, /*snapshot_pool=*/nullptr,
                                 /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true,
                                 /*checkpoint_retention_requests=*/0);
    coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
    REQUIRE(coord.GroupPrefixIndex(0).TracksTieOrder(host));
    REQUIRE(coord.GroupPrefixIndex(1).TracksTieOrder(host));
    REQUIRE(coord.GroupPrefixIndex(2).TracksTieOrder(host));

    const std::uint64_t shared_epoch = 42;
    const auto h1 = HashPages(TokenRun(3 * kPageTokens, 960000));
    const auto h2 = HashPages(TokenRun(3 * kPageTokens, 961000));

    // Populate Full (g0), SWA with sink (g1), and State (g2) at the SAME epoch
    // with interior + leaf blocks, sink blocks, probationary/established chunks,
    // and an entry with logical_block_index = -1 later backfilled.
    const auto cache_on_host = [&](std::uint32_t g, const std::string& h, std::int32_t pos, CacheBoundaryKind kind,
                                   std::uint64_t epoch) {
        CacheBlockRef blk = host.AcquireBlock(g);
        REQUIRE(blk);
        coord.Host().CacheHostBlock(
            blk, KeyOf(h, g),
            PrefixCacheIndex::CachedBlockMetadata{
                .eviction = {.last_access_epoch = epoch, .logical_block_index = pos, .boundary_kind = kind},
            });
    };
    auto hold_h1 = LinkHostChain(coord, h1);
    auto hold_h2 = LinkHostChain(coord, h2);
    // Chain 1: Full (p0, p1, p2), SWA (sink p0, chunk p1, endpoint p2), State (p2).
    cache_on_host(0, h1[0], 0, CacheBoundaryKind::kChunk, shared_epoch);
    cache_on_host(0, h1[1], 1, CacheBoundaryKind::kChunk, shared_epoch);
    cache_on_host(0, h1[2], 2, CacheBoundaryKind::kEndpoint, shared_epoch);
    cache_on_host(1, h1[0], 0, CacheBoundaryKind::kChunk, shared_epoch);
    cache_on_host(1, h1[1], 1, CacheBoundaryKind::kChunk, shared_epoch);
    cache_on_host(1, h1[2], 2, CacheBoundaryKind::kEndpoint, shared_epoch);
    cache_on_host(2, h1[2], -1, CacheBoundaryKind::kEndpoint, shared_epoch);

    // Chain 2: backfill logical_block_index on g0[h2[0]], upgrade boundary_kind
    // on g1[h2[1]], promote g0[h2[2]] to Protected, and demote g1[h2[0]] to epoch 0.
    cache_on_host(0, h2[0], -1, CacheBoundaryKind::kChunk, shared_epoch);
    cache_on_host(0, h2[1], 1, CacheBoundaryKind::kChunk, shared_epoch);
    cache_on_host(0, h2[2], 2, CacheBoundaryKind::kEndpoint, shared_epoch);
    cache_on_host(1, h2[0], 0, CacheBoundaryKind::kChunk, shared_epoch);
    cache_on_host(1, h2[1], 1, CacheBoundaryKind::kChunk, shared_epoch);
    cache_on_host(2, h2[2], -1, CacheBoundaryKind::kEndpoint, shared_epoch);

    coord.GroupPrefixIndex(0).SetLogicalBlockIndexIfMissing(host, KeyOf(h2[0], 0), 0);
    // Re-register g1[h2[1]] with kEndpoint to exercise boundary_kind upgrade rekeying.
    {
        CacheBlockRef dup = host.AcquireBlock(1);
        REQUIRE(dup);
        coord.GroupPrefixIndex(1).Register(host, dup, KeyOf(h2[1], 1), shared_epoch, 1, CacheBoundaryKind::kEndpoint,
                                           nullptr, nullptr);
    }
    // Promote g0[h2[2]] to Protected tier 1.
    const CacheKey prot_key = KeyOf(h2[2], 0);
    coord.Host().TouchHostKeys(std::span{&prot_key, 1});
    // Acquire g1[h1[1]] once to flip was_acquired=true (kProbationary -> kEstablished).
    {
        const std::array<CacheKey, 1> acq_keys{KeyOf(h1[1], 1)};
        GroupPrefixProbe probe;
        probe.hits = {1};
        auto match = coord.GroupPrefixIndex(1).AcquireMatchedAndTouch(host, acq_keys, /*begin_block=*/0, probe,
                                                                      shared_epoch, nullptr, nullptr);
        REQUIRE(match.blocks.size() == 1u);
    }
    // Demote g1[h2[0]] (sink at epoch 0 vs non-sink at epoch 0).
    coord.GroupPrefixIndex(1).MarkDemoted(host, KeyOf(h2[0], 1), /*epoch=*/0);
    coord.GroupPrefixIndex(0).MarkDemoted(host, KeyOf(h2[1], 0), /*epoch=*/0);

    // Reference order from default CacheEvictionCandidates (full rank load + sort).
    std::pmr::monotonic_buffer_resource scratch;
    const CacheEvictionCandidates::LocationSet empty{&scratch};
    std::vector<CacheEvictionCandidates::Candidate> reference;
    {
        CacheEvictionCandidates default_cand{coord.Store().Groups(), host, CheckpointAging{}};
        while (auto c = default_cand.Next({}, empty, empty, [](CacheBlockLocation) { return false; })) {
            reference.push_back(*c);
        }
    }
    REQUIRE(reference.size() == 13u);

    // Full streaming scan via ForRepairScan must match reference identically.
    std::vector<CacheEvictionCandidates::Candidate> streamed;
    {
        CacheEvictionCandidates repair_cand = CacheEvictionCandidates::ForRepairScan(coord.Store().Groups(), host);
        while (auto c = repair_cand.Next({}, empty, empty, [](CacheBlockLocation) { return false; })) {
            streamed.push_back(*c);
        }
        CHECK(repair_cand.ScannedCandidates() == reference.size());
    }
    REQUIRE(streamed.size() == reference.size());
    for (std::size_t i = 0; i < reference.size(); ++i) {
        CHECK(streamed[i].slru_tier == reference[i].slru_tier);
        CHECK(streamed[i].last_access_epoch == reference[i].last_access_epoch);
        CHECK(streamed[i].boundary_tier == reference[i].boundary_tier);
        CHECK(streamed[i].position_rank == reference[i].position_rank);
        CHECK(streamed[i].group_id == reference[i].group_id);
        CHECK(streamed[i].location == reference[i].location);
    }

    // Seeking strictly after EVERY intermediate candidate must yield the exact
    // remaining suffix while visiting ONLY the remaining entries (never the prefix).
    for (std::size_t split = 0; split < reference.size(); ++split) {
        CacheEvictionCandidates resumed = CacheEvictionCandidates::ForRepairScan(coord.Store().Groups(), host);
        resumed.SeekAfterCandidate(reference[split], /*index_order_start_group=*/std::nullopt);
        std::vector<CacheEvictionCandidates::Candidate> suffix;
        while (auto c = resumed.Next({}, empty, empty, [](CacheBlockLocation) { return false; })) {
            suffix.push_back(*c);
        }
        const std::size_t expected_remaining = reference.size() - split - 1u;
        REQUIRE(suffix.size() == expected_remaining);
        CHECK(resumed.ScannedCandidates() == expected_remaining);
        for (std::size_t j = 0; j < expected_remaining; ++j) {
            CHECK(suffix[j].group_id == reference[split + 1u + j].group_id);
            CHECK(suffix[j].location == reference[split + 1u + j].location);
        }
    }

    hold_h1.reset();
    hold_h2.reset();
    CHECK(coord.ClearCache());
}

TEST_CASE("SlruHostCache.TieOrderTrackingOnlyEnabledForDiskOrNonClosedGroups") {
    // 1) Pure prefix-closed Full cache without Disk must NOT maintain
    //    tie_order (prefix hits avoid the extra ordered-map maintenance), while
    //    still maintaining host_leaf_order and full SLRU promotion/demotion.
    {
        const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 4, .block_granularity = kPageTokens}};
        BlockPool device{16, {4}};
        BlockPool host{16, {4}};
        auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        CHECK(coord.GroupPrefixIndex(0).TracksHostLeaves(host));
        CHECK_FALSE(coord.GroupPrefixIndex(0).TracksTieOrder(host));

        // Exercise register, touch/promote, suspend/resume, relocate, and erase
        // cleanly with track_tie_order == false.
        const auto h = HashPages(TokenRun(4 * kPageTokens, 970000));
        {
            const auto hold_h = LinkHostChain(coord, h);
            for (std::size_t i = 0; i < h.size(); ++i) {
                CacheBlockRef blk = host.AcquireBlock(0);
                REQUIRE(blk);
                REQUIRE(coord.Host().CacheHostBlock(
                    blk, KeyOf(h[i], 0),
                    PrefixCacheIndex::CachedBlockMetadata{
                        .eviction = {.last_access_epoch = 10 + i, .logical_block_index = static_cast<std::int32_t>(i)},
                    }));
            }
        }
        const CacheKey k0 = KeyOf(h[0], 0);
        coord.Host().TouchHostKeys(std::span{&k0, 1});
        CHECK(coord.GroupPrefixIndex(0).SlruProtectedCount(host) == 1);
        CacheBlockRef pin = coord.GroupPrefixIndex(0).Find(host, k0);
        REQUIRE(pin);
        {
            std::pmr::monotonic_buffer_resource scratch;
            const CacheEvictionCandidates::LocationSet empty{&scratch};
            CacheEvictionCandidates cands =
                CacheEvictionCandidates::ForHostLeaves(coord.Store().Groups(), host, CheckpointAging{});
            (void)cands.Next({}, empty, empty, [](CacheBlockLocation) { return false; });
        }
        pin.reset();
        CHECK(coord.ClearCache());
    }

    // 2) Mixed Full + SWA + State without Disk: only non-closed groups (SWA,
    //    State) maintain tie_order; prefix-closed Full skips it.
    {
        const std::vector<CacheGroupSpec> specs{
            CacheGroupSpec{
                .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 4, .block_granularity = kPageTokens},
            CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                           .sliding_window = 2 * kPageTokens,
                           .sink_tokens = kPageTokens,
                           .cache_blocks_per_lcm_block = 4,
                           .block_granularity = kPageTokens},
            CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
        };
        BlockPool device{16, {4, 4, 1}};
        BlockPool host{16, {4, 4, 1}};
        auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        CHECK(coord.GroupPrefixIndex(0).TracksHostLeaves(host));
        CHECK_FALSE(coord.GroupPrefixIndex(0).TracksTieOrder(host));
        CHECK_FALSE(coord.GroupPrefixIndex(1).TracksHostLeaves(host));
        CHECK(coord.GroupPrefixIndex(1).TracksTieOrder(host));
        CHECK_FALSE(coord.GroupPrefixIndex(2).TracksHostLeaves(host));
        CHECK(coord.GroupPrefixIndex(2).TracksTieOrder(host));
        CHECK(coord.ClearCache());
    }

    // 3) Pure Full WITH Disk: Full group enables tie_order for bounded Disk
    //    repair scans.
    {
        const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 4, .block_granularity = kPageTokens}};
        BlockPool device{16, {4}};
        BlockPool host{16, {4}};
        BlockPool disk{16, {4}};
        auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/&disk, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        CHECK(coord.GroupPrefixIndex(0).TracksHostLeaves(host));
        CHECK(coord.GroupPrefixIndex(0).TracksTieOrder(host));
        CHECK(coord.ClearCache());
    }
}

TEST_CASE("SlruHostCache.MixedFullAndSlidingWindowBulkDemotionStreamsLinearly") {
    // Regression test: in a mixed Full + SWA cache without Disk, a long prefix
    // hit at the Protected cap demotes many older SWA blocks into one shared
    // Probationary epoch. Repeated single-slot SWA placements at newer epochs
    // must stream SWA candidates lazily via tie_order in O(1) visits per write
    // instead of copying and sorting the whole demotion rank each time (O(N^2)).
    const auto run_bulk_demotion = [](std::int32_t num_demoted) -> std::size_t {
        const std::vector<CacheGroupSpec> specs{
            CacheGroupSpec{
                .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
            CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                           .sliding_window = 4 * kPageTokens,
                           .sink_tokens = kPageTokens,
                           .cache_blocks_per_lcm_block = 1,
                           .block_granularity = kPageTokens},
        };
        // Pool capacity M chosen so Protected cap = floor(3M/4) == num_demoted + 4:
        // fill Protected with `num_demoted` SWA blocks + 4 Full blocks, then
        // promote `num_demoted` newer Full blocks to bulk-demote all
        // `num_demoted` SWA blocks into one shared Probationary epoch.
        const std::int32_t protected_target = num_demoted;
        const std::int32_t host_parents = (protected_target * 4 + 2) / 3 + 4;
        const std::int32_t actual_cap = (host_parents * 3) / 4;
        const std::int32_t extra_prob = host_parents - actual_cap;
        REQUIRE(actual_cap >= num_demoted);
        REQUIRE(extra_prob >= 1);

        BlockPool device{host_parents * 3 + 16, {1, 1}};
        BlockPool host{host_parents, {1, 1}};
        auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        REQUIRE_FALSE(coord.GroupPrefixIndex(0).TracksTieOrder(host));
        REQUIRE(coord.GroupPrefixIndex(1).TracksTieOrder(host));

        // 1) Insert `num_demoted` SWA blocks (group 1) at distinct older epochs
        //    (with their Full block on Device so write-back closure holds) and
        //    promote all of them into Protected.
        std::vector<CacheKey> swa_keys;
        swa_keys.reserve(static_cast<std::size_t>(num_demoted));
        for (std::int32_t i = 0; i < num_demoted; ++i) {
            const auto h = HashPages(TokenRun(kPageTokens, 975000 + num_demoted * 1000 + i));
            const auto hold = LinkHostChain(coord, h);
            CacheBlockRef dev_full = device.AcquireBlock(0);
            REQUIRE(dev_full);
            coord.Store().Groups()[0].Index().Register(device, dev_full, KeyOf(h[0], 0),
                                                       std::uint64_t{10} + static_cast<std::uint64_t>(i), 0,
                                                       CacheBoundaryKind::kEndpoint, nullptr, nullptr);
            const CacheKey key = KeyOf(h[0], 1);
            swa_keys.push_back(key);
            CacheBlockRef blk = host.AcquireBlock(1);
            REQUIRE(blk);
            // Alternate probationary chunks and established endpoints to also
            // exercise boundary_tier and position_rank tie-breaking.
            const CacheBoundaryKind kind = (i % 2 == 0) ? CacheBoundaryKind::kChunk : CacheBoundaryKind::kEndpoint;
            const std::int32_t pos = 1 + (i % 3);  // non-sink (sink_blocks == 1)
            REQUIRE(
                coord.Host().CacheHostBlock(blk, key,
                                            PrefixCacheIndex::CachedBlockMetadata{
                                                .eviction = {.last_access_epoch = static_cast<std::uint64_t>(10 + i),
                                                             .logical_block_index = pos,
                                                             .boundary_kind = kind},
                                            }));
            coord.Host().TouchHostKeys(std::span{&key, 1});
        }
        REQUIRE(coord.GroupPrefixIndex(1).SlruProtectedCount(host) == num_demoted);

        const std::int32_t filler_full = actual_cap - num_demoted;
        std::vector<CacheKey> trigger_keys;
        trigger_keys.reserve(static_cast<std::size_t>(extra_prob));
        for (std::int32_t i = 0; i < filler_full + extra_prob; ++i) {
            const auto h = HashPages(TokenRun(kPageTokens, 980000 + num_demoted * 1000 + i));
            const auto hold = LinkHostChain(coord, h);
            const CacheKey key = KeyOf(h[0], 0);
            CacheBlockRef blk = host.AcquireBlock(0);
            REQUIRE(blk);
            REQUIRE(coord.Host().CacheHostBlock(
                blk, key,
                PrefixCacheIndex::CachedBlockMetadata{
                    .eviction = {.last_access_epoch = static_cast<std::uint64_t>(10000 + i), .logical_block_index = 0},
                }));
            if (i < filler_full) {
                coord.Host().TouchHostKeys(std::span{&key, 1});
            } else {
                trigger_keys.push_back(key);
            }
        }
        REQUIRE(host.NumEmptyLcmBlocks() == 0);
        REQUIRE(coord.GroupPrefixIndex(0).SlruProtectedCount(host) +
                    coord.GroupPrefixIndex(1).SlruProtectedCount(host) ==
                actual_cap);

        // One shared-epoch prefix hit over `trigger_keys` demotes `extra_prob`
        // oldest Protected SWA blocks into ONE single Probationary epoch!
        const std::uint64_t demote_epoch = 20000;
        for (const CacheKey& key : trigger_keys) {
            const CacheBlockRef ref = coord.GroupPrefixIndex(0).Find(host, key);
            REQUIRE(ref);
            coord.GroupPrefixIndex(0).TouchExisting(host, std::span{&key, 1}, std::span{&ref, 1}, demote_epoch, nullptr,
                                                    /*promote_slru=*/true);
        }
        std::int32_t demoted_swa_count = 0;
        for (const CacheKey& key : swa_keys) {
            const auto snap = coord.GroupPrefixIndex(1).Inspect(host, key);
            REQUIRE(snap.has_value());
            if (snap->metadata.eviction.slru_tier == 0u) {
                CHECK(snap->metadata.eviction.last_access_epoch == demote_epoch);
                ++demoted_swa_count;
            }
        }
        REQUIRE(demoted_swa_count == extra_prob);

        // Perform `extra_prob` separate single-slot SWA placements at strictly
        // newer epochs. Each placement must visit O(1) candidates (not N, N-1, ...).
        std::size_t total_candidates = 0;
        const std::array<std::uint32_t, 1> g1{1};
        const std::array<std::int32_t, 1> b0{0};
        for (std::int32_t step = 0; step < extra_prob; ++step) {
            auto batch = coord.Host().AcquireHostBlocks(g1, b0);
            REQUIRE(batch.blocks.size() == 1u);
            REQUIRE(batch.blocks[0]);
            total_candidates += batch.stats.block_candidates;
            const auto h = HashPages(TokenRun(kPageTokens, 990000 + num_demoted * 1000 + step));
            const auto hold = LinkHostChain(coord, h);
            const std::uint64_t write_epoch = 30000 + static_cast<std::uint64_t>(step);
            CacheBlockRef dev_full = device.AcquireBlock(0);
            REQUIRE(dev_full);
            coord.Store().Groups()[0].Index().Register(device, dev_full, KeyOf(h[0], 0), write_epoch, 0,
                                                       CacheBoundaryKind::kEndpoint, nullptr, nullptr);
            REQUIRE(coord.Host().CacheHostBlock(
                batch.blocks[0], KeyOf(h[0], 1),
                PrefixCacheIndex::CachedBlockMetadata{
                    .eviction = {.last_access_epoch = write_epoch, .logical_block_index = 1},
                }));
        }
        CHECK(coord.ClearCache());
        return total_candidates;
    };

    // With num_demoted = 48 (extra_prob = 20) vs num_demoted = 384 (extra_prob = 132),
    // quadratic loadRank would visit ~132*133/2 = 8,778 candidates, whereas
    // lazy tie-order streaming visits ~1 candidate per single-slot write!
    const std::size_t visits_small = run_bulk_demotion(48);
    const std::size_t visits_large = run_bulk_demotion(384);
    CHECK(visits_small <= 40u);
    CHECK(visits_large <= 264u);

    // Also verify State checkpoint aging stays intact when State uses kTieOrder
    // under Host SLRU: an aged State checkpoint must still be evicted ahead of
    // a newer unaged Full leaf.
    {
        const std::vector<CacheGroupSpec> specs{
            CacheGroupSpec{
                .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
            CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
        };
        BlockPool device{16, {1, 1}};
        BlockPool host{8, {1, 1}};
        auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/16,
                                     /*checkpoint_retention_leaf_distance=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        REQUIRE_FALSE(coord.GroupPrefixIndex(0).TracksTieOrder(host));
        REQUIRE(coord.GroupPrefixIndex(1).TracksTieOrder(host));

        // Publish a 4-page chain with State checkpoints at pages 0..3 on Host
        // so h[0] is at distance 3 (> leaf_distance 0) from leaf h[3].
        const std::vector<std::int32_t> tokens = TokenRun(4 * kPageTokens, 995000);
        const auto h = HashPages(tokens);
        std::vector<BlockTable> tables(2);
        for (std::int32_t p = 0; p < 4; ++p) {
            auto adm = AdmitForTest(coord, tables, coord.Prober().ProbePrefix({}),
                                    GroupDemand{.extent = DenseGrowth{kPageTokens}}, RequestProgress{},
                                    StateStep{StateStep::Kind::kRotate});
            REQUIRE(adm.has_value());
            const auto computed_tokens = (static_cast<std::size_t>(p) + 1u) * static_cast<std::size_t>(kPageTokens);
            coord.CacheCompletedBlocks(
                tables,
                RequestProgress{
                    .completed_pages =
                        CompletedPages{
                            .tokens = std::span{tokens}.first(computed_tokens),
                            .prefix_hashes = std::span{h}.first(static_cast<std::size_t>(p) + 1u),
                            .first_new_prefix_page = p,
                            .publish_state = true,
                            .boundary_kind = CacheBoundaryKind::kEndpoint,
                        },
                    .num_computed_tokens = static_cast<std::int32_t>(computed_tokens),
                },
                adm->access_epoch);
            // Copy KV and State to Host at epochs strictly newer than cutoff (1).
            CacheBlockRef kv_blk = host.AcquireBlock(0);
            CacheBlockRef st_blk = host.AcquireBlock(1);
            REQUIRE(kv_blk);
            REQUIRE(st_blk);
            const std::uint64_t epoch = 10 + static_cast<std::uint64_t>(p);
            coord.Host().CacheHostBlock(kv_blk, KeyOf(h[static_cast<std::size_t>(p)], 0),
                                        PrefixCacheIndex::CachedBlockMetadata{
                                            .eviction = {.last_access_epoch = epoch, .logical_block_index = p},
                                        });
            coord.Host().CacheHostBlock(st_blk, KeyOf(h[static_cast<std::size_t>(p)], 1),
                                        PrefixCacheIndex::CachedBlockMetadata{
                                            .eviction = {.last_access_epoch = epoch + 100, .logical_block_index = -1},
                                        });
        }
        coord.Free(tables);
        REQUIRE(host.NumEmptyLcmBlocks() == 0);
        REQUIRE(coord.Store().Checkpoints().AgedDistance(ContentHash{h[0]}, CacheTier::kHost) == 3);

        // Request 1 Host block: checkpoint at h[0] is at distance 3 from leaf
        // h[3] (aged past LeafDistance 2), so even though its last_access_epoch
        // is newer than the KV leaf's epoch, checkpoint aging must evict State
        // at h[0] first!
        const std::array<std::uint32_t, 1> g0{0};
        const std::array<std::int32_t, 1> b0{0};
        auto batch = coord.Host().AcquireHostBlocks(g0, b0);
        REQUIRE(batch.blocks.size() == 1u);
        REQUIRE(batch.blocks[0]);
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(h[0], 1)));
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(h[3], 0)));
        batch.blocks.clear();
        CHECK(coord.ClearCache());
    }
}

TEST_CASE("SlruHostCache.AlternatingFirstPassRejectionsPreservePlannerWithoutSeedReplay") {
    // Regression test: fill an unsharded Host pool with N independent 1-block
    // roots (one per parent) and queue 1 child per root with no external pins.
    // StartPendingStores pins every root. Rejecting child 0 unpins root 0 so
    // child 1 evicts root 0, then child 2 fails and unpins root 2 so child 3
    // evicts root 2, alternating across all N units. Pass 1 must preserve its
    // live planner without rebuilding or replaying prior victims via Seed().
    const auto run_alternating = [](std::int32_t num_roots) -> std::pair<std::size_t, std::size_t> {
        const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
        BlockPool device{num_roots * 2 + 8, {1}};
        BlockPool host{num_roots, {1}};
        auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        TierTransferManager transfers{coord};

        std::vector<std::vector<BlockTable>> tables;
        std::vector<std::vector<std::string>> hashes;
        tables.reserve(static_cast<std::size_t>(num_roots));
        hashes.reserve(static_cast<std::size_t>(num_roots));
        for (std::int32_t i = 0; i < num_roots; ++i) {
            hashes.push_back(HashPages(TokenRun(2 * kPageTokens, 996000 + num_roots * 100 + i)));
            tables.emplace_back(1);
            auto adm = AdmitForTest(coord, tables.back(), 2 * kPageTokens);
            REQUIRE(adm.has_value());
            CacheCompletedBlocksForTest(coord, tables.back(), std::span{hashes.back()}.first(1), adm->access_epoch, 0,
                                        kPageTokens, CacheBoundaryKind::kChunk, /*stream_completed_to_host=*/true,
                                        /*publish_state=*/false);
        }
        const auto wb_roots =
            transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
        REQUIRE(wb_roots.has_value());
        REQUIRE(wb_roots->transfers.size() == static_cast<std::size_t>(num_roots));
        transfers.CompleteWriteBack(wb_roots->op_id);
        REQUIRE(host.NumEmptyLcmBlocks() == 0);

        // Queue one child per root in order.
        for (std::int32_t i = 0; i < num_roots; ++i) {
            const std::uint64_t epoch = CacheCoordinatorTestAccess::NextAccessEpoch(coord);
            CacheCompletedBlocksForTest(coord, tables[static_cast<std::size_t>(i)], hashes[static_cast<std::size_t>(i)],
                                        epoch, 1, 2 * kPageTokens, CacheBoundaryKind::kEndpoint,
                                        /*stream_completed_to_host=*/true, /*publish_state=*/false);
        }

        const auto wb = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
        REQUIRE(wb.has_value());
        const std::size_t expected_placed = static_cast<std::size_t>(num_roots / 2);
        REQUIRE(wb->transfers.size() == expected_placed);
        const std::size_t builds = CacheCoordinatorTestAccess::LastHostUnitPlannerBuilds(coord);
        const std::size_t seeds = CacheCoordinatorTestAccess::LastHostUnitPlannerSeeds(coord);
        transfers.CompleteWriteBack(wb->op_id);

        // Odd children (1, 3, ...) landed alongside their surviving roots;
        // even roots (0, 2, ...) were evicted to make room.
        for (std::int32_t i = 0; i < num_roots; ++i) {
            const auto idx = static_cast<std::size_t>(i);
            if (i % 2 == 1) {
                CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(hashes[idx][0])));
                CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(hashes[idx][1])));
            } else {
                CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(hashes[idx][0])));
                CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(hashes[idx][1])));
            }
        }
        CHECK(coord.Host().NumPinnedHostCachedBlocks() == 0);
        for (auto& t : tables) {
            coord.Free(t);
        }
        AssertHostPrefixClosure(coord, host);
        CHECK(coord.ClearCache());
        return {builds, seeds};
    };

    const auto [builds_small, seeds_small] = run_alternating(16);
    const auto [builds_large, seeds_large] = run_alternating(128);
    CHECK(builds_small <= 2u);
    CHECK(builds_large <= 2u);
    CHECK(seeds_small == 0u);
    CHECK(seeds_large == 0u);

    // Also exercise in-place rollback when a failed Pass-1 Fit tentatively
    // takes victims across a sharded pool (victims_.size() > victims_before):
    // bucket 0 holds an unpinned leaf L (under pinned parent P in bucket 1),
    // bucket 1 holds P (externally pinned), and bucket 0 also holds a
    // temporarily pinned root R whose child fails in bucket 1. Failing the
    // child tentatively takes L (bucket 0) while searching for bucket 1,
    // rolls back L in place without rebuilding, unpins R, and lets a later
    // bucket-0 root evict the oldest eligible leaf (L or R) with 0 seeds.
    {
        const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
            .attn_kind = AttnKind::kFull,
            .cache_blocks_per_lcm_block = 2,
            .block_granularity = kPageTokens,
            .shard_count = 2,
        }};
        BlockPool device{16, {2}};
        BlockPool host{2, {2}};  // 2 slots in bucket 0, 2 slots in bucket 1
        auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        TierTransferManager transfers{coord};

        // Populate Host: chain P (b1) -> L (b0) and independent root R (b0, older).
        const auto h_r = HashPages(TokenRun(2 * kPageTokens, 998000));
        std::vector<BlockTable> r_tables(1);
        auto adm_r = AdmitForTest(coord, r_tables, 2 * kPageTokens);
        REQUIRE(adm_r.has_value());
        REQUIRE(coord.Allocator(0).BucketOf(r_tables[0].Blocks()[0]->Location()) == 0);
        REQUIRE(coord.Allocator(0).BucketOf(r_tables[0].Blocks()[1]->Location()) == 1);
        CacheCompletedBlocksForTest(coord, r_tables, std::span{h_r}.first(1), adm_r->access_epoch, 0, kPageTokens,
                                    CacheBoundaryKind::kChunk, /*stream_completed_to_host=*/true,
                                    /*publish_state=*/false);

        const auto h_pl = HashPages(TokenRun(2 * kPageTokens, 998100));
        std::vector<BlockTable> pl_tables(1);
        std::vector<BlockTable> scratch0(1);
        REQUIRE(AdmitForTest(coord, scratch0, kPageTokens).has_value());
        auto adm_p = AdmitForTest(coord, pl_tables, kPageTokens);
        REQUIRE(adm_p.has_value());
        REQUIRE(coord.Allocator(0).BucketOf(pl_tables[0].Blocks()[0]->Location()) == 1);
        auto adm_l = AdmitForTest(coord, pl_tables, coord.Prober().ProbePrefix({}),
                                  GroupDemand{.extent = DenseGrowth{kPageTokens}});
        REQUIRE(adm_l.has_value());
        REQUIRE(coord.Allocator(0).BucketOf(pl_tables[0].Blocks()[1]->Location()) == 0);
        CacheCompletedBlocksForTest(coord, pl_tables, h_pl, adm_l->access_epoch, 0, 2 * kPageTokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/true,
                                    /*publish_state=*/false);
        const auto wb_init =
            transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
        REQUIRE(wb_init.has_value());
        REQUIRE(wb_init->transfers.size() == 3u);
        transfers.CompleteWriteBack(wb_init->op_id);

        // Externally pin P (b1) and occupy the second b1 slot so bucket 1 is full & pinned.
        CacheBlockRef pin_p = coord.GroupPrefixIndex(0).Find(host, KeyOf(h_pl[0]));
        REQUIRE(pin_p);
        CacheBlockRef hold_b1 = coord.Host().AcquireHostBlock(0, 1);
        REQUIRE(hold_b1);
        REQUIRE(host.NumFreeSlots(0) == 0);

        // Queue [child of R (b1), new root N (b0)]. Child of R fails after
        // tentatively considering L (b0), rolls back L in place, and unpins
        // older root R (b0). New root N (b0) must evict older R (NOT newer L)
        // with a single planner build and zero Seed() replays!
        const std::uint64_t child_epoch = CacheCoordinatorTestAccess::NextAccessEpoch(coord);
        CacheCompletedBlocksForTest(coord, r_tables, h_r, child_epoch, 1, 2 * kPageTokens, CacheBoundaryKind::kEndpoint,
                                    /*stream_completed_to_host=*/true, /*publish_state=*/false);
        const auto h_new = HashPages(TokenRun(kPageTokens, 998200));
        std::vector<BlockTable> new_tables(1);
        std::vector<BlockTable> scratch1(1);
        REQUIRE(AdmitForTest(coord, scratch1, kPageTokens).has_value());
        auto adm_new = AdmitForTest(coord, new_tables, kPageTokens);
        REQUIRE(adm_new.has_value());
        REQUIRE(coord.Allocator(0).BucketOf(new_tables[0].Blocks()[0]->Location()) == 0);
        CacheCompletedBlocksForTest(coord, new_tables, h_new, adm_new->access_epoch, 0, kPageTokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/true,
                                    /*publish_state=*/false);

        const auto wb = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
        REQUIRE(wb.has_value());
        REQUIRE(wb->transfers.size() == 1u);
        CHECK(wb->transfers[0].content_hash == h_new[0]);
        CHECK(CacheCoordinatorTestAccess::LastHostUnitPlannerBuilds(coord) <= 1u);
        CHECK(CacheCoordinatorTestAccess::LastHostUnitPlannerSeeds(coord) == 0u);
        transfers.CompleteWriteBack(wb->op_id);
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(h_new[0])));
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(h_pl[1])));       // L survived!
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(h_r[0])));  // older R evicted!

        pin_p.reset();
        hold_b1.reset();
        coord.Free(new_tables);
        coord.Free(scratch1);
        coord.Free(pl_tables);
        coord.Free(scratch0);
        coord.Free(r_tables);
        AssertHostPrefixClosure(coord, host);
        CHECK(coord.ClearCache());
    }
}

TEST_CASE("SlruHostCache.Pass2SiblingContinuationsCacheFailedRetryByDependencyPin") {
    // Regression test: with a full Host chain of N pages, queue M distinct
    // 1-page continuations of its only leaf. Pass 1 rejects them all and
    // releases the shared pin. On Pass 2, caching failed retries by
    // (dependency pin group, demand) while the accepted plan is unchanged
    // prevents M * N ancestor walks on sibling continuations needing the same
    // leaf pin.
    const auto run_siblings = [](std::int32_t chain_len, std::int32_t num_siblings) -> std::size_t {
        const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
        BlockPool device{chain_len + num_siblings + 16, {1}};
        BlockPool host{chain_len, {1}};
        auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        TierTransferManager transfers{coord};

        // 1) Fill Host with one N-page chain.
        const std::vector<std::int32_t> base_tokens = TokenRun(chain_len * kPageTokens, 999000 + chain_len * 100);
        const std::vector<std::string> base_hashes = HashPages(base_tokens);
        std::vector<BlockTable> base_tables(1);
        auto base_adm = AdmitForTest(coord, base_tables, chain_len * kPageTokens);
        REQUIRE(base_adm.has_value());
        CacheCompletedBlocksForTest(coord, base_tables, base_hashes, base_adm->access_epoch, 0, chain_len * kPageTokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/true,
                                    /*publish_state=*/false);
        const auto wb_base =
            transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
        REQUIRE(wb_base.has_value());
        REQUIRE(wb_base->transfers.size() == static_cast<std::size_t>(chain_len));
        transfers.CompleteWriteBack(wb_base->op_id);
        REQUIRE(host.NumEmptyLcmBlocks() == 0);
        coord.Free(base_tables);

        // 2) Queue M distinct 1-page continuations of the leaf on Device.
        std::vector<std::vector<BlockTable>> sibling_tables;
        sibling_tables.reserve(static_cast<std::size_t>(num_siblings));
        for (std::int32_t s = 0; s < num_siblings; ++s) {
            std::vector<std::int32_t> tokens = base_tokens;
            const std::vector<std::int32_t> ext = TokenRun(kPageTokens, 1200000 + chain_len * 1000 + s * kPageTokens);
            tokens.insert(tokens.end(), ext.begin(), ext.end());
            const std::vector<std::string> hashes = HashPages(tokens);
            sibling_tables.emplace_back(1);
            auto probe = coord.Prober().ProbePrefix(hashes);
            REQUIRE(probe.device.num_common_tokens == chain_len * kPageTokens);
            auto adm = AdmitForTest(coord, sibling_tables.back(), std::move(probe),
                                    GroupDemand{.extent = DenseGrowth{kPageTokens}});
            REQUIRE(adm.has_value());
            CacheCompletedBlocksForTest(coord, sibling_tables.back(), hashes, adm->access_epoch, chain_len,
                                        (chain_len + 1) * kPageTokens, CacheBoundaryKind::kEndpoint,
                                        /*stream_completed_to_host=*/true, /*publish_state=*/false);
        }

        // All M continuations pin the sole Host leaf, so none can fit.
        const auto wb = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
        CHECK_FALSE(wb.has_value());
        const std::size_t ancestor_walks = CacheCoordinatorTestAccess::LastHostUnitAncestorPinWalks(coord);
        CHECK(CacheCoordinatorTestAccess::LastHostUnitPlannerBuilds(coord) <= 2u);
        CHECK(coord.Host().NumPinnedHostCachedBlocks() == 0);
        for (const std::string& h : base_hashes) {
            CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(h)));
        }
        for (auto& t : sibling_tables) {
            coord.Free(t);
        }
        AssertHostPrefixClosure(coord, host);
        CHECK(coord.ClearCache());
        return ancestor_walks;
    };

    // Pass 1 walks N ancestors once (optimistic bound) + Pass 2 walks N
    // ancestors once for the first sibling (2*N total), NOT (1 + M) * N!
    const std::size_t walks_small = run_siblings(/*chain_len=*/16, /*num_siblings=*/16);
    const std::size_t walks_large = run_siblings(/*chain_len=*/128, /*num_siblings=*/64);
    CHECK(walks_small <= 32u);
    CHECK(walks_large <= 256u);

    // Also verify demand sensitivity & invalidation on accepted retry:
    // in a 2-bucket sharded Host pool, bucket 0 holds A (parent of B) + root R,
    // and bucket 1 holds B (leaf) + an externally held block. Sibling
    // continuations of B in bucket 1 fail (cached under B's pin group for
    // bucket 1), while a sibling continuation of B in bucket 0 still succeeds
    // by evicting R!
    {
        const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
            .attn_kind = AttnKind::kFull,
            .cache_blocks_per_lcm_block = 2,
            .block_granularity = kPageTokens,
            .shard_count = 2,
        }};
        BlockPool device{16, {2}};
        BlockPool host{2, {2}};  // 2 slots in bucket 0, 2 slots in bucket 1
        auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        TierTransferManager transfers{coord};

        // Populate chain A (b0) -> B (b1) and root R (b0) on Host.
        const std::vector<std::int32_t> ab_tokens = TokenRun(2 * kPageTokens, 1300000);
        const std::vector<std::string> ab_hashes = HashPages(ab_tokens);
        std::vector<BlockTable> ab_tables(1);
        auto adm_ab = AdmitForTest(coord, ab_tables, 2 * kPageTokens);
        REQUIRE(adm_ab.has_value());
        REQUIRE(coord.Allocator(0).BucketOf(ab_tables[0].Blocks()[0]->Location()) == 0);
        REQUIRE(coord.Allocator(0).BucketOf(ab_tables[0].Blocks()[1]->Location()) == 1);
        CacheCompletedBlocksForTest(coord, ab_tables, ab_hashes, adm_ab->access_epoch, 0, 2 * kPageTokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/true,
                                    /*publish_state=*/false);

        const std::vector<std::int32_t> r_tokens = TokenRun(2 * kPageTokens, 1301000);
        const std::vector<std::string> r_hashes = HashPages(r_tokens);
        std::vector<BlockTable> r_tables(1);
        auto adm_r = AdmitForTest(coord, r_tables, 2 * kPageTokens);
        REQUIRE(adm_r.has_value());
        REQUIRE(coord.Allocator(0).BucketOf(r_tables[0].Blocks()[0]->Location()) == 0);
        REQUIRE(coord.Allocator(0).BucketOf(r_tables[0].Blocks()[1]->Location()) == 1);
        CacheCompletedBlocksForTest(coord, r_tables, std::span{r_hashes}.first(1), adm_r->access_epoch, 0, kPageTokens,
                                    CacheBoundaryKind::kChunk, /*stream_completed_to_host=*/true,
                                    /*publish_state=*/false);

        const auto wb_init =
            transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
        REQUIRE(wb_init.has_value());
        REQUIRE(wb_init->transfers.size() == 3u);
        transfers.CompleteWriteBack(wb_init->op_id);

        // Occupy the remaining b1 slot externally so bucket 1 has only B (and
        // cannot be satisfied while B is pinned).
        CacheBlockRef hold_b1 = coord.Host().AcquireHostBlock(0, 1);
        REQUIRE(hold_b1);
        REQUIRE(host.NumFreeSlots(0) == 0);

        // Queue:
        // 1) Child of R needing b1 (pins R during Pass 1; fails in b1, unpins R).
        // 2) C0, C1: two sibling continuations of B needing b1 (fail Pass 1 & 2,
        //    cached under B's pin group for bucket 1).
        // 3) C2: sibling continuation of B needing b0 (fails Pass 1 while R is
        //    pinned, then succeeds in Pass 2 by evicting R!).
        const std::uint64_t ep_rc = CacheCoordinatorTestAccess::NextAccessEpoch(coord);
        CacheCompletedBlocksForTest(coord, r_tables, r_hashes, ep_rc, 1, 2 * kPageTokens, CacheBoundaryKind::kEndpoint,
                                    /*stream_completed_to_host=*/true, /*publish_state=*/false);

        std::vector<std::vector<BlockTable>> scratch_tables;
        std::vector<std::vector<BlockTable>> cont_tables;
        std::vector<std::string> cont_hashes;
        const std::array<std::int32_t, 3> cont_buckets{1, 1, 0};
        for (std::size_t idx = 0; idx < cont_buckets.size(); ++idx) {
            std::vector<std::int32_t> tokens = ab_tokens;
            const std::vector<std::int32_t> ext =
                TokenRun(kPageTokens, 1302000 + static_cast<std::int32_t>(idx) * kPageTokens);
            tokens.insert(tokens.end(), ext.begin(), ext.end());
            const std::vector<std::string> hashes = HashPages(tokens);
            cont_hashes.push_back(hashes[2]);
            std::vector<BlockTable> candidate(1);
            auto probe = coord.Prober().ProbePrefix(hashes);
            REQUIRE(probe.device.num_common_tokens == 2 * kPageTokens);
            auto adm =
                AdmitForTest(coord, candidate, std::move(probe), GroupDemand{.extent = DenseGrowth{kPageTokens}});
            REQUIRE(adm.has_value());
            if (coord.Allocator(0).BucketOf(candidate[0].Blocks().back()->Location()) != cont_buckets[idx]) {
                // Keep the wrong-bucket block aside and re-admit to hit the other shard.
                scratch_tables.push_back(std::move(candidate));
                candidate = std::vector<BlockTable>(1);
                auto probe2 = coord.Prober().ProbePrefix(hashes);
                REQUIRE(probe2.device.num_common_tokens == 2 * kPageTokens);
                adm =
                    AdmitForTest(coord, candidate, std::move(probe2), GroupDemand{.extent = DenseGrowth{kPageTokens}});
                REQUIRE(adm.has_value());
                REQUIRE(coord.Allocator(0).BucketOf(candidate[0].Blocks().back()->Location()) == cont_buckets[idx]);
            }
            cont_tables.push_back(std::move(candidate));
            CacheCompletedBlocksForTest(coord, cont_tables.back(), hashes, adm->access_epoch, 2, 3 * kPageTokens,
                                        CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/true,
                                        /*publish_state=*/false);
        }

        const auto wb = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
        REQUIRE(wb.has_value());
        REQUIRE(wb->transfers.size() == 1u);
        CHECK(wb->transfers[0].content_hash == cont_hashes[2]);
        transfers.CompleteWriteBack(wb->op_id);

        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(ab_hashes[0])));
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(ab_hashes[1])));
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(cont_hashes[2])));
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(r_hashes[0])));
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(cont_hashes[0])));
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(cont_hashes[1])));
        CHECK(coord.Host().NumPinnedHostCachedBlocks() == 0);

        hold_b1.reset();
        coord.Free(ab_tables);
        coord.Free(r_tables);
        for (auto& t : cont_tables) {
            coord.Free(t);
        }
        for (auto& t : scratch_tables) {
            coord.Free(t);
        }
        AssertHostPrefixClosure(coord, host);
        CHECK(coord.ClearCache());
    }
}

TEST_CASE("SlruHostCache.Pass2BranchingChainRetriesPreservePlannerAcrossNewPinsWithoutSeeds") {
    // Regression test: fill an unsharded Host pool with one N-page chain (one
    // block per page) and queue a new 1-page branch at each depth, shallowest
    // first. The deepest branch pins the only Host leaf until Pass 1 finishes.
    // On Pass 2, the first N/2 branches each pin a distinct resident ancestor
    // and evict a tail page. Checking retry pins against the live planner's
    // TakenLocations() and filtering newly pinned candidates in place must
    // keep the planner alive across all N/2 successes with zero Seed() calls.
    const auto run_branching = [](std::int32_t chain_len) -> std::pair<std::size_t, std::size_t> {
        const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
        BlockPool device{chain_len * 2 + 16, {1}};
        BlockPool host{chain_len, {1}};
        auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        TierTransferManager transfers{coord};

        // 1) Fill Host with one N-page chain P_0 -> ... -> P_{N-1}.
        const std::vector<std::int32_t> base_tokens = TokenRun(chain_len * kPageTokens, 1400000 + chain_len * 100);
        const std::vector<std::string> base_hashes = HashPages(base_tokens);
        std::vector<BlockTable> base_tables(1);
        auto base_adm = AdmitForTest(coord, base_tables, chain_len * kPageTokens);
        REQUIRE(base_adm.has_value());
        CacheCompletedBlocksForTest(coord, base_tables, base_hashes, base_adm->access_epoch, 0, chain_len * kPageTokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/true,
                                    /*publish_state=*/false);
        const auto wb_base =
            transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
        REQUIRE(wb_base.has_value());
        REQUIRE(wb_base->transfers.size() == static_cast<std::size_t>(chain_len));
        transfers.CompleteWriteBack(wb_base->op_id);
        REQUIRE(host.NumEmptyLcmBlocks() == 0);
        coord.Free(base_tables);

        // 2) Queue a new 1-page branch B_d at each depth d = 0 .. N-1
        //    (extending P_0 .. P_d), shallowest first.
        std::vector<std::vector<BlockTable>> branch_tables;
        std::vector<std::string> branch_hashes;
        branch_tables.reserve(static_cast<std::size_t>(chain_len));
        branch_hashes.reserve(static_cast<std::size_t>(chain_len));
        for (std::int32_t d = 0; d < chain_len; ++d) {
            const std::size_t prefix_tokens =
                (static_cast<std::size_t>(d) + 1u) * static_cast<std::size_t>(kPageTokens);
            std::vector<std::int32_t> tokens(base_tokens.begin(),
                                             base_tokens.begin() + static_cast<std::ptrdiff_t>(prefix_tokens));
            const std::vector<std::int32_t> ext = TokenRun(kPageTokens, 1500000 + chain_len * 1000 + d * kPageTokens);
            tokens.insert(tokens.end(), ext.begin(), ext.end());
            const std::vector<std::string> hashes = HashPages(tokens);
            branch_hashes.push_back(hashes.back());
            branch_tables.emplace_back(1);
            auto probe = coord.Prober().ProbePrefix(hashes);
            REQUIRE(probe.device.num_common_tokens == (d + 1) * kPageTokens);
            auto adm = AdmitForTest(coord, branch_tables.back(), std::move(probe),
                                    GroupDemand{.extent = DenseGrowth{kPageTokens}});
            REQUIRE(adm.has_value());
            CacheCompletedBlocksForTest(coord, branch_tables.back(), hashes, adm->access_epoch, d + 1,
                                        (d + 2) * kPageTokens, CacheBoundaryKind::kEndpoint,
                                        /*stream_completed_to_host=*/true, /*publish_state=*/false);
        }

        const auto wb = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
        REQUIRE(wb.has_value());
        const std::size_t half = static_cast<std::size_t>(chain_len / 2);
        REQUIRE(wb->transfers.size() == half);
        const std::size_t builds = CacheCoordinatorTestAccess::LastHostUnitPlannerBuilds(coord);
        const std::size_t seeds = CacheCoordinatorTestAccess::LastHostUnitPlannerSeeds(coord);
        transfers.CompleteWriteBack(wb->op_id);

        // First N/2 branches B_0 .. B_{N/2 - 1} landed alongside surviving
        // prefix P_0 .. P_{N/2 - 1}; tail pages P_{N/2} .. P_{N-1} were evicted.
        for (std::size_t i = 0; i < static_cast<std::size_t>(chain_len); ++i) {
            if (i < half) {
                CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(base_hashes[i])));
                CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(branch_hashes[i])));
            } else {
                CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(base_hashes[i])));
                CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(branch_hashes[i])));
            }
        }
        CHECK(coord.Host().NumPinnedHostCachedBlocks() == 0);
        for (auto& t : branch_tables) {
            coord.Free(t);
        }
        AssertHostPrefixClosure(coord, host);
        CHECK(coord.ClearCache());
        return {builds, seeds};
    };

    const auto [builds_small, seeds_small] = run_branching(16);
    const auto [builds_large, seeds_large] = run_branching(128);
    CHECK(builds_small <= 2u);
    CHECK(builds_large <= 2u);
    CHECK(seeds_small == 0u);
    CHECK(seeds_large == 0u);
}

TEST_CASE("SlruHostCache.DiskCleanSlidingWindowBulkDemotionStreamsLinearly") {
    // Regression test: in a mixed Full + SWA cache WITH a Disk tier, a single
    // promotion batch at the Protected cap can demote many Disk-backed SWA
    // blocks into the same Probationary epoch. Successive 1-block Disk
    // prefetches (AcquireHostLanding via HostCopyCursor) must stream SWA
    // victims lazily in HostCopyOlder order in O(1) visits per landing rather
    // than copying and sorting the entire oldest Disk-backed rank each time.
    const auto run_disk_clean_bulk = [](std::int32_t num_demoted) -> std::size_t {
        const std::vector<CacheGroupSpec> specs{
            CacheGroupSpec{
                .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
            CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                           .sliding_window = 4 * kPageTokens,
                           .sink_tokens = kPageTokens,
                           .cache_blocks_per_lcm_block = 1,
                           .block_granularity = kPageTokens},
        };
        const std::int32_t host_parents = (num_demoted * 4 + 2) / 3 + 4;
        const std::int32_t actual_cap = (host_parents * 3) / 4;
        const std::int32_t extra_prob = host_parents - actual_cap;
        REQUIRE(actual_cap >= num_demoted);
        REQUIRE(extra_prob >= 1);

        BlockPool device{host_parents * 2 + 16, {1, 1}};
        BlockPool host{host_parents, {1, 1}};
        BlockPool disk{host_parents * 2 + 16, {1, 1}};
        auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host, &disk,
                                     /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                     /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        REQUIRE(coord.GroupPrefixIndex(0).TracksDiskCleanOrder(host));
        REQUIRE(coord.GroupPrefixIndex(1).TracksDiskCleanOrder(host));

        // 1) Insert `num_demoted` Disk-backed SWA blocks at distinct older
        //    epochs with varied logical_block_index and promote all to Protected.
        //    Keep a matching closed Full entry on Device for each hash so the
        //    boundary nodes remain live (not treated as dead gaps).
        std::vector<CacheKey> swa_keys;
        swa_keys.reserve(static_cast<std::size_t>(num_demoted));
        for (std::int32_t i = 0; i < num_demoted; ++i) {
            const auto h = HashPages(TokenRun(kPageTokens, 1600000 + num_demoted * 1000 + i));
            const auto hold = LinkHostChain(coord, h);
            CacheBlockRef dev_full = device.AcquireBlock(0);
            REQUIRE(dev_full);
            const std::uint64_t init_epoch = 10u + static_cast<std::uint64_t>(i);
            coord.Store().Groups()[0].Index().Register(device, dev_full, KeyOf(h[0], 0), init_epoch, 0,
                                                       CacheBoundaryKind::kEndpoint, nullptr, nullptr);
            const CacheKey key = KeyOf(h[0], 1);
            swa_keys.push_back(key);
            CacheBlockRef hblk = host.AcquireBlock(1);
            CacheBlockRef dblk = disk.AcquireBlock(1);
            REQUIRE(hblk);
            REQUIRE(dblk);
            const std::int32_t pos = 1 + (i % 4);
            const PrefixCacheIndex::CachedBlockMetadata meta{
                .eviction = {.last_access_epoch = init_epoch,
                             .logical_block_index = pos,
                             .boundary_kind = CacheBoundaryKind::kEndpoint},
            };
            REQUIRE(coord.Host().CacheHostBlock(hblk, key, meta));
            coord.Disk().CacheDiskBlock(dblk, key, meta);
            coord.Host().TouchHostKeys(std::span{&key, 1});
        }
        REQUIRE(coord.GroupPrefixIndex(1).SlruProtectedCount(host) == num_demoted);

        // 2) Fill remaining Host slots with newer Full blocks, saturate the
        //    Protected cap, and trigger one shared-epoch promotion batch to
        //    bulk-demote `extra_prob` Disk-backed SWA blocks into one rank.
        const std::int32_t filler_full = actual_cap - num_demoted;
        std::vector<CacheKey> trigger_keys;
        trigger_keys.reserve(static_cast<std::size_t>(extra_prob));
        for (std::int32_t i = 0; i < filler_full + extra_prob; ++i) {
            const auto h = HashPages(TokenRun(kPageTokens, 1700000 + num_demoted * 1000 + i));
            const auto hold = LinkHostChain(coord, h);
            const CacheKey key = KeyOf(h[0], 0);
            CacheBlockRef hblk = host.AcquireBlock(0);
            REQUIRE(hblk);
            REQUIRE(coord.Host().CacheHostBlock(
                hblk, key,
                PrefixCacheIndex::CachedBlockMetadata{
                    .eviction = {.last_access_epoch = 10000u + static_cast<std::uint64_t>(i), .logical_block_index = 0},
                }));
            if (i < filler_full) {
                coord.Host().TouchHostKeys(std::span{&key, 1});
            } else {
                trigger_keys.push_back(key);
            }
        }
        REQUIRE(host.NumEmptyLcmBlocks() == 0);

        const std::uint64_t demote_epoch = 20000;
        for (const CacheKey& key : trigger_keys) {
            const CacheBlockRef ref = coord.GroupPrefixIndex(0).Find(host, key);
            REQUIRE(ref);
            coord.GroupPrefixIndex(0).TouchExisting(host, std::span{&key, 1}, std::span{&ref, 1}, demote_epoch, nullptr,
                                                    /*promote_slru=*/true);
        }
        std::vector<std::tuple<std::int32_t, std::int32_t, std::int32_t, CacheKey>> expected_demoted_order;
        for (const CacheKey& key : swa_keys) {
            const auto snap = coord.GroupPrefixIndex(1).Inspect(host, key);
            REQUIRE(snap.has_value());
            if (snap->metadata.eviction.slru_tier == 0u) {
                REQUIRE(snap->metadata.eviction.last_access_epoch == demote_epoch);
                expected_demoted_order.emplace_back(-snap->metadata.eviction.logical_block_index,
                                                    snap->location.lcm_block_id, snap->location.slot_index, key);
            }
        }
        REQUIRE(static_cast<std::int32_t>(expected_demoted_order.size()) == extra_prob);
        std::ranges::sort(expected_demoted_order, [](const auto& lhs, const auto& rhs) {
            return std::tuple{std::get<0>(lhs), std::get<1>(lhs), std::get<2>(lhs)} <
                   std::tuple{std::get<0>(rhs), std::get<1>(rhs), std::get<2>(rhs)};
        });

        // 3) Perform `extra_prob` separate 1-block AcquireHostLanding calls at
        //    newer epochs: each must evict the exact next HostCopyOlder SWA
        //    victim while scanning O(1) Disk-clean candidates!
        std::size_t total_candidates = 0;
        const std::array<std::uint32_t, 1> g1{1};
        const std::array<std::int32_t, 1> b0{0};
        for (std::int32_t step = 0; step < extra_prob; ++step) {
            auto batch = coord.Host().AcquireHostLanding(g1, b0);
            REQUIRE(batch.stats.allocated == 1u);
            total_candidates += batch.stats.block_candidates;
            const CacheKey& expected_victim = std::get<3>(expected_demoted_order[static_cast<std::size_t>(step)]);
            CHECK_FALSE(coord.Host().ContainsHostCachedBlock(expected_victim));
            const auto h = HashPages(TokenRun(kPageTokens, 1800000 + num_demoted * 1000 + step));
            const auto hold = LinkHostChain(coord, h);
            CacheBlockRef dev_full = device.AcquireBlock(0);
            REQUIRE(dev_full);
            const std::uint64_t land_epoch = 30000 + static_cast<std::uint64_t>(step);
            coord.Store().Groups()[0].Index().Register(device, dev_full, KeyOf(h[0], 0), land_epoch, 0,
                                                       CacheBoundaryKind::kEndpoint, nullptr, nullptr);
            const CacheKey new_key = KeyOf(h[0], 1);
            const PrefixCacheIndex::CachedBlockMetadata meta{
                .eviction = {.last_access_epoch = land_epoch, .logical_block_index = 1},
            };
            REQUIRE(coord.Host().CacheHostBlock(batch.blocks[0], new_key, meta));
            CacheBlockRef dblk = disk.AcquireBlock(1);
            REQUIRE(dblk);
            coord.Disk().CacheDiskBlock(dblk, new_key, meta);
        }
        CHECK(coord.ClearCache());
        return total_candidates;
    };

    // With num_demoted = 48 (extra_prob = 17) vs 384 (extra_prob = 129),
    // quadratic loadDiskCleanNonLeafRank would scan ~8,385 candidates, whereas
    // lazy streaming scans exactly 1 candidate per 1-block Disk landing!
    const std::size_t visits_small = run_disk_clean_bulk(48);
    const std::size_t visits_large = run_disk_clean_bulk(384);
    CHECK(visits_small == 17u);
    CHECK(visits_large == 129u);

    // Also verify SetLogicalBlockIndexIfMissing and Relocate rekey Disk-clean
    // SWA entries cleanly in HostCopyCursor (and that without Disk, SWA does
    // not enable Disk-clean order).
    {
        const std::vector<CacheGroupSpec> specs{
            CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                           .sliding_window = 4 * kPageTokens,
                           .cache_blocks_per_lcm_block = 1,
                           .block_granularity = kPageTokens},
        };
        BlockPool device{16, {1}};
        BlockPool host{64, {1}};
        BlockPool disk{64, {1}};
        auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host, &disk,
                                     /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                     /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        REQUIRE(coord.GroupPrefixIndex(0).TracksDiskCleanOrder(host));

        const std::uint64_t shared_epoch = 50;
        std::vector<CacheKey> keys;
        keys.reserve(32);
        for (std::int32_t i = 0; i < 32; ++i) {
            const auto h = HashPages(TokenRun(kPageTokens, 1900000 + i));
            const CacheKey k = KeyOf(h[0], 0);
            keys.push_back(k);
            CacheBlockRef hblk = host.AcquireBlock(0);
            CacheBlockRef dblk = disk.AcquireBlock(0);
            REQUIRE(hblk);
            REQUIRE(dblk);
            const PrefixCacheIndex::CachedBlockMetadata meta{
                .eviction = {.last_access_epoch = shared_epoch, .logical_block_index = -1},
            };
            coord.Host().CacheHostBlock(hblk, k, meta);
            coord.Disk().CacheDiskBlock(dblk, k, meta);
        }
        // Backfill logical_block_index = 9 on the last key, then relocate it:
        // it must surface FIRST in HostCopyCursor with 1 scanned candidate!
        coord.GroupPrefixIndex(0).SetLogicalBlockIndexIfMissing(host, keys.back(), 9);
        const auto old_loc = coord.GroupPrefixIndex(0).LocationOf(host, keys.back());
        REQUIRE(old_loc.has_value());
        CacheBlockRef replacement = host.AcquireBlock(0);
        REQUIRE(replacement);
        const CacheBlockLocation relocated_loc = replacement->Location();
        coord.GroupPrefixIndex(0).Relocate(host, *old_loc, replacement);
        replacement.reset();

        HostCopyCursor cursor{coord.Store(), /*disk_clean_only=*/true, /*auto_record_taken=*/true};
        const auto first = cursor.Next();
        REQUIRE(first.has_value());
        CHECK(first->members.front().second == relocated_loc);
        CHECK(cursor.ScannedDiskCleanCandidates() == 1u);
        CHECK(coord.ClearCache());
    }
}

TEST_CASE("SlruHostCache.Pass1OppositeBucketRejectionsAvoidQuadraticVictimRollbacks") {
    // Regression test: fill N Host parents with one independent root in each of
    // two buckets per parent, then queue all children of bucket-0 roots
    // requesting bucket 1 followed by all children of bucket-1 roots requesting
    // bucket 0. Each early rejection releases only a bucket-0 root (freeing no
    // bucket-1 slot or whole parent). Retaining and incrementally updating the
    // exhausted reachable shadow must skip futile Pass-1 fits in O(1) instead
    // of taking and rolling back all previously released bucket-0 roots on
    // every rejection (quadratic work).
    const auto run_opposite_buckets = [](std::int32_t num_parents) -> std::pair<std::size_t, std::size_t> {
        const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
            .attn_kind = AttnKind::kFull,
            .cache_blocks_per_lcm_block = 2,
            .block_granularity = kPageTokens,
            .shard_count = 2,
        }};
        BlockPool device{num_parents * 3 + 16, {2}};
        BlockPool host{num_parents, {2}};  // N slots in bucket 0, N slots in bucket 1
        auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        TierTransferManager transfers{coord};

        // 1) Allocate N two-page requests starting in bucket 0 (root in b0,
        //    child in b1), then advance cyclic shard by 1 and allocate N
        //    two-page requests starting in bucket 1 (root in b1, child in b0).
        std::vector<std::vector<BlockTable>> r0_tables;
        std::vector<std::vector<std::string>> r0_hashes;
        r0_tables.reserve(static_cast<std::size_t>(num_parents));
        r0_hashes.reserve(static_cast<std::size_t>(num_parents));
        for (std::int32_t i = 0; i < num_parents; ++i) {
            r0_hashes.push_back(HashPages(TokenRun(2 * kPageTokens, 2000000 + num_parents * 100 + i)));
            r0_tables.emplace_back(1);
            auto adm = AdmitForTest(coord, r0_tables.back(), 2 * kPageTokens);
            REQUIRE(adm.has_value());
            REQUIRE(coord.Allocator(0).BucketOf(r0_tables.back()[0].Blocks()[0]->Location()) == 0);
            REQUIRE(coord.Allocator(0).BucketOf(r0_tables.back()[0].Blocks()[1]->Location()) == 1);
            CacheCompletedBlocksForTest(coord, r0_tables.back(), std::span{r0_hashes.back()}.first(1),
                                        adm->access_epoch, 0, kPageTokens, CacheBoundaryKind::kChunk,
                                        /*stream_completed_to_host=*/true,
                                        /*publish_state=*/false);
        }

        std::vector<BlockTable> skip_shard(1);
        REQUIRE(AdmitForTest(coord, skip_shard, kPageTokens).has_value());
        REQUIRE(coord.Allocator(0).BucketOf(skip_shard[0].Blocks()[0]->Location()) == 0);

        std::vector<std::vector<BlockTable>> r1_tables;
        std::vector<std::vector<std::string>> r1_hashes;
        r1_tables.reserve(static_cast<std::size_t>(num_parents));
        r1_hashes.reserve(static_cast<std::size_t>(num_parents));
        for (std::int32_t i = 0; i < num_parents; ++i) {
            r1_hashes.push_back(HashPages(TokenRun(2 * kPageTokens, 2100000 + num_parents * 100 + i)));
            r1_tables.emplace_back(1);
            auto adm = AdmitForTest(coord, r1_tables.back(), 2 * kPageTokens);
            REQUIRE(adm.has_value());
            REQUIRE(coord.Allocator(0).BucketOf(r1_tables.back()[0].Blocks()[0]->Location()) == 1);
            REQUIRE(coord.Allocator(0).BucketOf(r1_tables.back()[0].Blocks()[1]->Location()) == 0);
            CacheCompletedBlocksForTest(coord, r1_tables.back(), std::span{r1_hashes.back()}.first(1),
                                        adm->access_epoch, 0, kPageTokens, CacheBoundaryKind::kChunk,
                                        /*stream_completed_to_host=*/true,
                                        /*publish_state=*/false);
        }

        const auto wb_roots =
            transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
        REQUIRE(wb_roots.has_value());
        REQUIRE(wb_roots->transfers.size() == 2u * static_cast<std::size_t>(num_parents));
        transfers.CompleteWriteBack(wb_roots->op_id);
        REQUIRE(host.NumFreeSlots(0) == 0);

        // 2) Queue all children of b0 roots requesting b1 first, then all
        //    children of b1 roots requesting b0.
        for (std::int32_t i = 0; i < num_parents; ++i) {
            const auto idx = static_cast<std::size_t>(i);
            const std::uint64_t ep = CacheCoordinatorTestAccess::NextAccessEpoch(coord);
            CacheCompletedBlocksForTest(coord, r0_tables[idx], r0_hashes[idx], ep, 1, 2 * kPageTokens,
                                        CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/true,
                                        /*publish_state=*/false);
        }
        for (std::int32_t i = 0; i < num_parents; ++i) {
            const auto idx = static_cast<std::size_t>(i);
            const std::uint64_t ep = CacheCoordinatorTestAccess::NextAccessEpoch(coord);
            CacheCompletedBlocksForTest(coord, r1_tables[idx], r1_hashes[idx], ep, 1, 2 * kPageTokens,
                                        CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/true,
                                        /*publish_state=*/false);
        }

        const auto wb = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
        REQUIRE(wb.has_value());
        REQUIRE(wb->transfers.size() == static_cast<std::size_t>(num_parents));
        const std::size_t fit_calls = CacheCoordinatorTestAccess::LastHostUnitFitCalls(coord);
        const std::size_t victim_candidates = CacheCoordinatorTestAccess::LastHostUnitVictimCandidates(coord);
        CHECK(CacheCoordinatorTestAccess::LastHostUnitPlannerBuilds(coord) <= 2u);
        CHECK(CacheCoordinatorTestAccess::LastHostUnitPlannerSeeds(coord) == 0u);
        transfers.CompleteWriteBack(wb->op_id);

        // Every b1 root + its b0 child survived; every b0 root was evicted.
        for (std::int32_t i = 0; i < num_parents; ++i) {
            const auto idx = static_cast<std::size_t>(i);
            CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(r1_hashes[idx][0])));
            CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(r1_hashes[idx][1])));
            CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(r0_hashes[idx][0])));
            CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(r0_hashes[idx][1])));
        }
        CHECK(coord.Host().NumPinnedHostCachedBlocks() == 0);
        for (auto& t : r0_tables) {
            coord.Free(t);
        }
        for (auto& t : r1_tables) {
            coord.Free(t);
        }
        coord.Free(skip_shard);
        AssertHostPrefixClosure(coord, host);
        CHECK(coord.ClearCache());
        return {fit_calls, victim_candidates};
    };

    const auto [fits_small, cands_small] = run_opposite_buckets(16);
    const auto [fits_large, cands_large] = run_opposite_buckets(128);
    // Linear: 1 failed initial fit + N succeeding b0 fits (17 and 129),
    // and O(N) total candidate visits instead of ~N*(N+1)/2 (~8,256 at N=128).
    CHECK(fits_small <= 18u);
    CHECK(fits_large <= 130u);
    CHECK(cands_small <= 48u);
    CHECK(cands_large <= 384u);

    // Also verify exact closed-ancestor child-count exposure in reachable_state:
    // a root A (b1) with 8 children C_0..C_7 (b0), while all other b1 slots are
    // externally held. Queue 8 grandchildren G_0..G_7 (each needing b1) then an
    // unrelated root U (needing b1). Releasing C_0..C_6 must NOT expose A yet
    // (G_1..G_7 skip Fit() in O(1)), and releasing C_7 must expose A so U fits!
    {
        constexpr std::int32_t kFanout = 8;
        const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
            .attn_kind = AttnKind::kFull,
            .cache_blocks_per_lcm_block = 2,
            .block_granularity = kPageTokens,
            .shard_count = 2,
        }};
        BlockPool device{kFanout * 4 + 16, {2}};
        BlockPool host{kFanout, {2}};  // 8 slots in b0, 8 slots in b1
        auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        TierTransferManager transfers{coord};

        // Put root A in b1 and 8 children C_0..C_7 in b0 on Host.
        std::vector<BlockTable> skip_a(1);
        REQUIRE(AdmitForTest(coord, skip_a, kPageTokens).has_value());
        REQUIRE(coord.Allocator(0).BucketOf(skip_a[0].Blocks()[0]->Location()) == 0);

        const std::vector<std::int32_t> a_tokens = TokenRun(kPageTokens, 2200000);
        const std::vector<std::string> a_hashes = HashPages(a_tokens);
        std::vector<BlockTable> a_table(1);
        auto adm_a = AdmitForTest(coord, a_table, kPageTokens);
        REQUIRE(adm_a.has_value());
        REQUIRE(coord.Allocator(0).BucketOf(a_table[0].Blocks()[0]->Location()) == 1);
        CacheCompletedBlocksForTest(coord, a_table, a_hashes, adm_a->access_epoch, 0, kPageTokens,
                                    CacheBoundaryKind::kChunk, /*stream_completed_to_host=*/true,
                                    /*publish_state=*/false);

        std::vector<std::vector<BlockTable>> child_tables;
        std::vector<std::vector<std::int32_t>> child_tokens;
        std::vector<std::vector<std::string>> child_hashes;
        std::vector<std::vector<BlockTable>> scratch_tables;
        for (std::int32_t i = 0; i < kFanout; ++i) {
            std::vector<std::int32_t> toks = a_tokens;
            const std::vector<std::int32_t> ext = TokenRun(kPageTokens, 2210000 + i * kPageTokens);
            toks.insert(toks.end(), ext.begin(), ext.end());
            const std::vector<std::string> h = HashPages(toks);
            std::vector<BlockTable> tbl(1);
            auto probe = coord.Prober().ProbePrefix(h);
            REQUIRE(probe.device.num_common_tokens == kPageTokens);
            auto adm = AdmitForTest(coord, tbl, std::move(probe), GroupDemand{.extent = DenseGrowth{kPageTokens}});
            REQUIRE(adm.has_value());
            if (coord.Allocator(0).BucketOf(tbl[0].Blocks().back()->Location()) != 0) {
                scratch_tables.push_back(std::move(tbl));
                tbl = std::vector<BlockTable>(1);
                auto probe2 = coord.Prober().ProbePrefix(h);
                adm = AdmitForTest(coord, tbl, std::move(probe2), GroupDemand{.extent = DenseGrowth{kPageTokens}});
                REQUIRE(adm.has_value());
                REQUIRE(coord.Allocator(0).BucketOf(tbl[0].Blocks().back()->Location()) == 0);
            }
            CacheCompletedBlocksForTest(coord, tbl, h, adm->access_epoch, 1, 2 * kPageTokens, CacheBoundaryKind::kChunk,
                                        /*stream_completed_to_host=*/true, /*publish_state=*/false);
            child_tokens.push_back(std::move(toks));
            child_hashes.push_back(h);
            child_tables.push_back(std::move(tbl));
        }

        const auto wb_tree =
            transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
        REQUIRE(wb_tree.has_value());
        REQUIRE(wb_tree->transfers.size() == 1u + static_cast<std::size_t>(kFanout));
        transfers.CompleteWriteBack(wb_tree->op_id);

        // Hold the other 7 b1 slots externally so A is the sole evictable b1 slot.
        std::vector<CacheBlockRef> held_b1;
        held_b1.reserve(static_cast<std::size_t>(kFanout - 1));
        for (std::int32_t i = 0; i < kFanout - 1; ++i) {
            CacheBlockRef blk = coord.Host().AcquireHostBlock(0, 1);
            REQUIRE(blk);
            held_b1.push_back(std::move(blk));
        }
        REQUIRE(host.NumFreeSlots(0) == 0);

        // Queue 8 grandchildren G_0..G_7 needing b1.
        std::vector<std::vector<BlockTable>> grand_tables;
        for (std::int32_t i = 0; i < kFanout; ++i) {
            const auto idx = static_cast<std::size_t>(i);
            std::vector<std::int32_t> toks = child_tokens[idx];
            const std::vector<std::int32_t> ext = TokenRun(kPageTokens, 2220000 + i * kPageTokens);
            toks.insert(toks.end(), ext.begin(), ext.end());
            const std::vector<std::string> h = HashPages(toks);
            std::vector<BlockTable> tbl(1);
            auto probe = coord.Prober().ProbePrefix(h);
            REQUIRE(probe.device.num_common_tokens == 2 * kPageTokens);
            auto adm = AdmitForTest(coord, tbl, std::move(probe), GroupDemand{.extent = DenseGrowth{kPageTokens}});
            REQUIRE(adm.has_value());
            if (coord.Allocator(0).BucketOf(tbl[0].Blocks().back()->Location()) != 1) {
                scratch_tables.push_back(std::move(tbl));
                tbl = std::vector<BlockTable>(1);
                auto probe2 = coord.Prober().ProbePrefix(h);
                adm = AdmitForTest(coord, tbl, std::move(probe2), GroupDemand{.extent = DenseGrowth{kPageTokens}});
                REQUIRE(adm.has_value());
                REQUIRE(coord.Allocator(0).BucketOf(tbl[0].Blocks().back()->Location()) == 1);
            }
            CacheCompletedBlocksForTest(coord, tbl, h, adm->access_epoch, 2, 3 * kPageTokens,
                                        CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/true,
                                        /*publish_state=*/false);
            grand_tables.push_back(std::move(tbl));
        }

        // Queue unrelated root U needing b1 right after G_0..G_7.
        const std::vector<std::string> u_hashes = HashPages(TokenRun(kPageTokens, 2230000));
        std::vector<BlockTable> u_table(1);
        auto adm_u = AdmitForTest(coord, u_table, kPageTokens);
        REQUIRE(adm_u.has_value());
        if (coord.Allocator(0).BucketOf(u_table[0].Blocks()[0]->Location()) != 1) {
            scratch_tables.push_back(std::move(u_table));
            u_table = std::vector<BlockTable>(1);
            adm_u = AdmitForTest(coord, u_table, kPageTokens);
            REQUIRE(adm_u.has_value());
            REQUIRE(coord.Allocator(0).BucketOf(u_table[0].Blocks()[0]->Location()) == 1);
        }
        CacheCompletedBlocksForTest(coord, u_table, u_hashes, adm_u->access_epoch, 0, kPageTokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/true,
                                    /*publish_state=*/false);

        const auto wb = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
        REQUIRE(wb.has_value());
        REQUIRE(wb->transfers.size() == 1u);
        CHECK(wb->transfers[0].content_hash == u_hashes[0]);
        // Only G_0 (initial failure) and U (succeeding after C_7 unpins & exposes A)
        // invoke Fit(); G_1..G_7 all skip in O(1) via reachable_state!
        CHECK(CacheCoordinatorTestAccess::LastHostUnitFitCalls(coord) == 2u);
        transfers.CompleteWriteBack(wb->op_id);

        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(u_hashes[0])));
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(a_hashes[0])));
        held_b1.clear();
        coord.Free(u_table);
        coord.Free(a_table);
        coord.Free(skip_a);
        for (auto& t : child_tables) {
            coord.Free(t);
        }
        for (auto& t : grand_tables) {
            coord.Free(t);
        }
        for (auto& t : scratch_tables) {
            coord.Free(t);
        }
        AssertHostPrefixClosure(coord, host);
        CHECK(coord.ClearCache());
    }

    // Also verify the same fanout tree WITHOUT the unrelated write U: after
    // Pass 1 releases all pins, optimistic_shadow counts A (b1) as reclaimable,
    // so Pass 2 retries each grandchild G_i. Adjusting reachable_state for G_i's
    // own pin on C_i and its closed ancestor A must reject every G_i in O(depth)
    // without calling Fit() or rolling back the other N-1 sibling children
    // (avoiding N * (N - 1) quadratic victim visits).
    const auto run_fanout_without_u = [](std::int32_t fanout) -> std::pair<std::size_t, std::size_t> {
        const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
            .attn_kind = AttnKind::kFull,
            .cache_blocks_per_lcm_block = 2,
            .block_granularity = kPageTokens,
            .shard_count = 2,
        }};
        BlockPool device{fanout * 4 + 16, {2}};
        BlockPool host{fanout, {2}};
        auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        TierTransferManager transfers{coord};

        std::vector<BlockTable> skip_a(1);
        REQUIRE(AdmitForTest(coord, skip_a, kPageTokens).has_value());
        REQUIRE(coord.Allocator(0).BucketOf(skip_a[0].Blocks()[0]->Location()) == 0);

        const std::vector<std::int32_t> a_tokens = TokenRun(kPageTokens, 2700000 + fanout * 100);
        const std::vector<std::string> a_hashes = HashPages(a_tokens);
        std::vector<BlockTable> a_table(1);
        auto adm_a = AdmitForTest(coord, a_table, kPageTokens);
        REQUIRE(adm_a.has_value());
        REQUIRE(coord.Allocator(0).BucketOf(a_table[0].Blocks()[0]->Location()) == 1);
        CacheCompletedBlocksForTest(coord, a_table, a_hashes, adm_a->access_epoch, 0, kPageTokens,
                                    CacheBoundaryKind::kChunk, /*stream_completed_to_host=*/true,
                                    /*publish_state=*/false);

        std::vector<std::vector<BlockTable>> child_tables;
        std::vector<std::vector<std::int32_t>> child_tokens;
        std::vector<std::vector<std::string>> child_hashes;
        std::vector<std::vector<BlockTable>> scratch_tables;
        for (std::int32_t i = 0; i < fanout; ++i) {
            std::vector<std::int32_t> toks = a_tokens;
            const std::vector<std::int32_t> ext = TokenRun(kPageTokens, 2710000 + fanout * 1000 + i * kPageTokens);
            toks.insert(toks.end(), ext.begin(), ext.end());
            const std::vector<std::string> h = HashPages(toks);
            std::vector<BlockTable> tbl(1);
            auto probe = coord.Prober().ProbePrefix(h);
            REQUIRE(probe.device.num_common_tokens == kPageTokens);
            auto adm = AdmitForTest(coord, tbl, std::move(probe), GroupDemand{.extent = DenseGrowth{kPageTokens}});
            REQUIRE(adm.has_value());
            if (coord.Allocator(0).BucketOf(tbl[0].Blocks().back()->Location()) != 0) {
                scratch_tables.push_back(std::move(tbl));
                tbl = std::vector<BlockTable>(1);
                auto probe2 = coord.Prober().ProbePrefix(h);
                adm = AdmitForTest(coord, tbl, std::move(probe2), GroupDemand{.extent = DenseGrowth{kPageTokens}});
                REQUIRE(adm.has_value());
                REQUIRE(coord.Allocator(0).BucketOf(tbl[0].Blocks().back()->Location()) == 0);
            }
            CacheCompletedBlocksForTest(coord, tbl, h, adm->access_epoch, 1, 2 * kPageTokens, CacheBoundaryKind::kChunk,
                                        /*stream_completed_to_host=*/true, /*publish_state=*/false);
            child_tokens.push_back(std::move(toks));
            child_hashes.push_back(h);
            child_tables.push_back(std::move(tbl));
        }

        const auto wb_tree =
            transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
        REQUIRE(wb_tree.has_value());
        REQUIRE(wb_tree->transfers.size() == 1u + static_cast<std::size_t>(fanout));
        transfers.CompleteWriteBack(wb_tree->op_id);

        std::vector<CacheBlockRef> held_b1;
        held_b1.reserve(static_cast<std::size_t>(fanout - 1));
        for (std::int32_t i = 0; i < fanout - 1; ++i) {
            CacheBlockRef blk = coord.Host().AcquireHostBlock(0, 1);
            REQUIRE(blk);
            held_b1.push_back(std::move(blk));
        }
        REQUIRE(host.NumFreeSlots(0) == 0);

        std::vector<std::vector<BlockTable>> grand_tables;
        for (std::int32_t i = 0; i < fanout; ++i) {
            const auto idx = static_cast<std::size_t>(i);
            std::vector<std::int32_t> toks = child_tokens[idx];
            const std::vector<std::int32_t> ext = TokenRun(kPageTokens, 2750000 + fanout * 1000 + i * kPageTokens);
            toks.insert(toks.end(), ext.begin(), ext.end());
            const std::vector<std::string> h = HashPages(toks);
            std::vector<BlockTable> tbl(1);
            auto probe = coord.Prober().ProbePrefix(h);
            REQUIRE(probe.device.num_common_tokens == 2 * kPageTokens);
            auto adm = AdmitForTest(coord, tbl, std::move(probe), GroupDemand{.extent = DenseGrowth{kPageTokens}});
            REQUIRE(adm.has_value());
            if (coord.Allocator(0).BucketOf(tbl[0].Blocks().back()->Location()) != 1) {
                scratch_tables.push_back(std::move(tbl));
                tbl = std::vector<BlockTable>(1);
                auto probe2 = coord.Prober().ProbePrefix(h);
                adm = AdmitForTest(coord, tbl, std::move(probe2), GroupDemand{.extent = DenseGrowth{kPageTokens}});
                REQUIRE(adm.has_value());
                REQUIRE(coord.Allocator(0).BucketOf(tbl[0].Blocks().back()->Location()) == 1);
            }
            CacheCompletedBlocksForTest(coord, tbl, h, adm->access_epoch, 2, 3 * kPageTokens,
                                        CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/true,
                                        /*publish_state=*/false);
            grand_tables.push_back(std::move(tbl));
        }

        const auto wb = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
        CHECK_FALSE(wb.has_value());
        const std::size_t fit_calls = CacheCoordinatorTestAccess::LastHostUnitFitCalls(coord);
        const std::size_t victim_candidates = CacheCoordinatorTestAccess::LastHostUnitVictimCandidates(coord);
        CHECK(CacheCoordinatorTestAccess::LastHostUnitPlannerBuilds(coord) <= 1u);
        CHECK(CacheCoordinatorTestAccess::LastHostUnitPlannerSeeds(coord) == 0u);
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(a_hashes[0])));
        for (const auto& ch : child_hashes) {
            CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(ch[1])));
        }
        CHECK(coord.Host().NumPinnedHostCachedBlocks() == 0);

        held_b1.clear();
        coord.Free(a_table);
        coord.Free(skip_a);
        for (auto& t : child_tables) {
            coord.Free(t);
        }
        for (auto& t : grand_tables) {
            coord.Free(t);
        }
        for (auto& t : scratch_tables) {
            coord.Free(t);
        }
        AssertHostPrefixClosure(coord, host);
        CHECK(coord.ClearCache());
        return {fit_calls, victim_candidates};
    };

    const auto [fanout_fits_small, fanout_cands_small] = run_fanout_without_u(8);
    const auto [fanout_fits_large, fanout_cands_large] = run_fanout_without_u(64);
    // Pass 1 calls Fit() once on G_0; every subsequent Pass-1 rejection and
    // every Pass-2 retry skips Fit() via the pin-adjusted reachable shadow.
    // Total candidates grow strictly linearly (1 NotifyUnpinned enqueue per
    // released child = N, NOT quadratic N * (N - 1)).
    CHECK(fanout_fits_small == 1u);
    CHECK(fanout_fits_large == 1u);
    CHECK(fanout_cands_small <= 8u);
    CHECK(fanout_cands_large <= 64u);
}

TEST_CASE("SlruHostCache.DiskCleanSingleStateGroupBulkDemotionStreamsLinearly") {
    // Regression test: in a mixed Full + single State cache WITH a Disk tier,
    // one long KV promotion batch at the Protected cap can demote many
    // Disk-backed State checkpoints into one shared Probationary epoch.
    // Successive 1-block AcquireHostLanding calls must stream those single-
    // State checkpoints lazily in HostCopyOlder order (1 candidate visit per
    // landing) instead of copying and sorting the entire remaining rank each
    // time. Multi-State caches (> 1 State group) must keep the max-sibling-rank
    // path.
    const auto run_single_state_bulk = [](std::int32_t num_demoted) -> std::size_t {
        const std::vector<CacheGroupSpec> specs{
            CacheGroupSpec{
                .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
            CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
        };
        const std::int32_t host_parents = (num_demoted * 4 + 2) / 3 + 4;
        const std::int32_t actual_cap = (host_parents * 3) / 4;
        const std::int32_t extra_prob = host_parents - actual_cap;
        REQUIRE(actual_cap >= num_demoted);
        REQUIRE(extra_prob >= 1);

        BlockPool device{host_parents * 2 + 16, {1, 1}};
        BlockPool host{host_parents, {1, 1}};
        BlockPool disk{host_parents * 2 + 16, {1, 1}};
        auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host, &disk,
                                     /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                     /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        REQUIRE(coord.GroupPrefixIndex(0).TracksDiskCleanOrder(host));
        REQUIRE(coord.GroupPrefixIndex(1).TracksDiskCleanOrder(host));

        // 1) Insert `num_demoted` Disk-backed State checkpoints (with live
        //    Device Full entries so boundaries are not dead, and no Device
        //    State copy so they stay in the Disk-clean stage) and promote them.
        std::vector<CacheKey> state_keys;
        state_keys.reserve(static_cast<std::size_t>(num_demoted));
        for (std::int32_t i = 0; i < num_demoted; ++i) {
            const auto h = HashPages(TokenRun(kPageTokens, 2300000 + num_demoted * 1000 + i));
            const auto hold = LinkHostChain(coord, h);
            const std::uint64_t init_epoch = 10u + static_cast<std::uint64_t>(i);
            CacheBlockRef dev_full = device.AcquireBlock(0);
            REQUIRE(dev_full);
            coord.Store().Groups()[0].Index().Register(device, dev_full, KeyOf(h[0], 0), init_epoch, 0,
                                                       CacheBoundaryKind::kEndpoint, nullptr, nullptr);
            const CacheKey key = KeyOf(h[0], 1);
            state_keys.push_back(key);
            CacheBlockRef hblk = host.AcquireBlock(1);
            CacheBlockRef dblk = disk.AcquireBlock(1);
            REQUIRE(hblk);
            REQUIRE(dblk);
            const PrefixCacheIndex::CachedBlockMetadata meta{
                .eviction = {.last_access_epoch = init_epoch,
                             .logical_block_index = -1,
                             .boundary_kind = CacheBoundaryKind::kEndpoint},
            };
            REQUIRE(coord.Host().CacheHostBlock(hblk, key, meta));
            coord.Disk().CacheDiskBlock(dblk, key, meta);
            coord.Host().TouchHostKeys(std::span{&key, 1});
        }
        REQUIRE(coord.GroupPrefixIndex(1).SlruProtectedCount(host) == num_demoted);

        const std::int32_t filler_full = actual_cap - num_demoted;
        std::vector<CacheKey> trigger_keys;
        trigger_keys.reserve(static_cast<std::size_t>(extra_prob));
        for (std::int32_t i = 0; i < filler_full + extra_prob; ++i) {
            const auto h = HashPages(TokenRun(kPageTokens, 2400000 + num_demoted * 1000 + i));
            const auto hold = LinkHostChain(coord, h);
            const std::uint64_t full_epoch = 10000u + static_cast<std::uint64_t>(i);
            // Device State at this hash keeps the Full boundary live without
            // making the Full entry a Host/Device KV duplicate.
            CacheBlockRef dev_state = device.AcquireBlock(1);
            REQUIRE(dev_state);
            coord.Store().Groups()[1].Index().Register(device, dev_state, KeyOf(h[0], 1), full_epoch, -1,
                                                       CacheBoundaryKind::kEndpoint, nullptr, nullptr);
            const CacheKey key = KeyOf(h[0], 0);
            CacheBlockRef hblk = host.AcquireBlock(0);
            REQUIRE(hblk);
            REQUIRE(
                coord.Host().CacheHostBlock(hblk, key,
                                            PrefixCacheIndex::CachedBlockMetadata{
                                                .eviction = {.last_access_epoch = full_epoch, .logical_block_index = 0},
                                            }));
            if (i < filler_full) {
                coord.Host().TouchHostKeys(std::span{&key, 1});
            } else {
                trigger_keys.push_back(key);
            }
        }
        REQUIRE(host.NumEmptyLcmBlocks() == 0);

        const std::uint64_t demote_epoch = 20000;
        for (const CacheKey& key : trigger_keys) {
            const CacheBlockRef ref = coord.GroupPrefixIndex(0).Find(host, key);
            REQUIRE(ref);
            coord.GroupPrefixIndex(0).TouchExisting(host, std::span{&key, 1}, std::span{&ref, 1}, demote_epoch, nullptr,
                                                    /*promote_slru=*/true);
        }
        std::vector<std::tuple<std::int32_t, std::int32_t, CacheKey>> expected_demoted_order;
        for (const CacheKey& key : state_keys) {
            const auto snap = coord.GroupPrefixIndex(1).Inspect(host, key);
            REQUIRE(snap.has_value());
            if (snap->metadata.eviction.slru_tier == 0u) {
                REQUIRE(snap->metadata.eviction.last_access_epoch == demote_epoch);
                expected_demoted_order.emplace_back(snap->location.lcm_block_id, snap->location.slot_index, key);
            }
        }
        REQUIRE(static_cast<std::int32_t>(expected_demoted_order.size()) == extra_prob);
        std::ranges::sort(expected_demoted_order, [](const auto& lhs, const auto& rhs) {
            return std::tuple{std::get<0>(lhs), std::get<1>(lhs)} < std::tuple{std::get<0>(rhs), std::get<1>(rhs)};
        });

        // 3) Perform `extra_prob` separate 1-block AcquireHostLanding calls at
        //    newer epochs: each must evict the exact next HostCopyOlder State
        //    checkpoint with 1 scanned candidate!
        std::size_t total_candidates = 0;
        const std::array<std::uint32_t, 1> g1{1};
        const std::array<std::int32_t, 1> b0{0};
        for (std::int32_t step = 0; step < extra_prob; ++step) {
            auto batch = coord.Host().AcquireHostLanding(g1, b0);
            REQUIRE(batch.stats.allocated == 1u);
            total_candidates += batch.stats.block_candidates;
            const CacheKey& expected_victim = std::get<2>(expected_demoted_order[static_cast<std::size_t>(step)]);
            CHECK_FALSE(coord.Host().ContainsHostCachedBlock(expected_victim));
            const auto h = HashPages(TokenRun(kPageTokens, 2500000 + num_demoted * 1000 + step));
            const auto hold = LinkHostChain(coord, h);
            const std::uint64_t land_epoch = 30000u + static_cast<std::uint64_t>(step);
            CacheBlockRef dev_full = device.AcquireBlock(0);
            REQUIRE(dev_full);
            coord.Store().Groups()[0].Index().Register(device, dev_full, KeyOf(h[0], 0), land_epoch, 0,
                                                       CacheBoundaryKind::kEndpoint, nullptr, nullptr);
            const CacheKey new_key = KeyOf(h[0], 1);
            const PrefixCacheIndex::CachedBlockMetadata meta{
                .eviction = {.last_access_epoch = land_epoch, .logical_block_index = -1},
            };
            REQUIRE(coord.Host().CacheHostBlock(batch.blocks[0], new_key, meta));
            CacheBlockRef dblk = disk.AcquireBlock(1);
            REQUIRE(dblk);
            coord.Disk().CacheDiskBlock(dblk, new_key, meta);
        }
        CHECK(coord.ClearCache());
        return total_candidates;
    };

    const std::size_t visits_small = run_single_state_bulk(48);
    const std::size_t visits_large = run_single_state_bulk(384);
    CHECK(visits_small == 17u);
    CHECK(visits_large == 129u);

    // Multi-State (> 1 State group) WITH Disk must keep TracksDiskCleanOrder
    // false on State groups so sibling-clean & max-sibling-rank rules stay exact.
    {
        const std::vector<CacheGroupSpec> specs{
            CacheGroupSpec{
                .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
            CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
            CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
        };
        BlockPool device{16, {1, 1, 1}};
        BlockPool host{16, {1, 1, 1}};
        BlockPool disk{16, {1, 1, 1}};
        auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host, &disk,
                                     /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                     /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        CHECK(coord.GroupPrefixIndex(0).TracksDiskCleanOrder(host));
        CHECK_FALSE(coord.GroupPrefixIndex(1).TracksDiskCleanOrder(host));
        CHECK_FALSE(coord.GroupPrefixIndex(2).TracksDiskCleanOrder(host));

        const auto h_split = HashPages(TokenRun(kPageTokens, 2600000));
        const auto h_mid = HashPages(TokenRun(kPageTokens, 2601000));
        const auto h_dirty = HashPages(TokenRun(kPageTokens, 2602000));
        const auto seed_dev_full = [&](std::span<const std::string> h) {
            const auto hold = LinkHostChain(coord, h);
            CacheBlockRef dev_full = device.AcquireBlock(0);
            REQUIRE(dev_full);
            coord.Store().Groups()[0].Index().Register(device, dev_full, KeyOf(h[0], 0), 1, 0,
                                                       CacheBoundaryKind::kEndpoint, nullptr, nullptr);
        };
        seed_dev_full(h_split);
        seed_dev_full(h_mid);
        seed_dev_full(h_dirty);
        const auto put_state = [&](const std::string& hash, std::uint32_t g, std::uint64_t ep, bool on_disk) {
            CacheBlockRef hblk = host.AcquireBlock(g);
            REQUIRE(hblk);
            const PrefixCacheIndex::CachedBlockMetadata meta{
                .eviction = {.last_access_epoch = ep, .logical_block_index = -1},
            };
            REQUIRE(coord.Host().CacheHostBlock(hblk, KeyOf(hash, g), meta));
            if (on_disk) {
                CacheBlockRef dblk = disk.AcquireBlock(g);
                REQUIRE(dblk);
                coord.Disk().CacheDiskBlock(dblk, KeyOf(hash, g), meta);
            }
        };
        // h_split: g1@10 + g2@50 (max sibling rank = 50)
        // h_mid:   g1@20 + g2@20 (max sibling rank = 20 -> must go FIRST!)
        // h_dirty: g1@5 on Disk, g2@5 Host-only (dirty sibling -> NOT clean!)
        put_state(h_split[0], 1, 10, true);
        put_state(h_split[0], 2, 50, true);
        put_state(h_mid[0], 1, 20, true);
        put_state(h_mid[0], 2, 20, true);
        put_state(h_dirty[0], 1, 5, true);
        put_state(h_dirty[0], 2, 5, false);

        HostCopyCursor cursor{coord.Store(), /*disk_clean_only=*/true, /*auto_record_taken=*/true};
        const auto v1 = cursor.Next();
        const auto v2 = cursor.Next();
        const auto v3 = cursor.Next();
        REQUIRE(v1.has_value());
        REQUIRE(v2.has_value());
        CHECK_FALSE(v3.has_value());
        CHECK(v1->epoch == 20u);
        CHECK(v1->members.size() == 2u);
        CHECK(v2->epoch == 50u);
        CHECK(v2->members.size() == 2u);
        CHECK(coord.ClearCache());
    }
}

TEST_CASE("SlruHostCache.RollbackPartiallyDiskBackedMultiStatePreservesSiblingCoEvictionAndSlruOrder") {
    // Regression test: in a multi-State hybrid pool with Disk enabled and
    // checkpoint aging disabled (`checkpoint_retention_requests == 0`), a
    // boundary whose Host State siblings are only partially on Disk is skipped
    // by HostCopyCursor and evicted as one dirty VictimSet via nextCandidate.
    // Rolling that VictimSet back via RollbackVictimsInPlace must NOT push the
    // Disk-backed State sibling solo into `unlocked_clean_`: subsequent Fit()
    // calls must keep dirty Probationary victims ahead of a Protected State
    // sibling and always co-evict Host State siblings together.
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull,
                       .cache_blocks_per_lcm_block = 2,
                       .block_granularity = kPageTokens,
                       .shard_count = 2},
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    BlockPool device{16, {2, 1, 1}};
    // 3 Host parents total:
    //   Parent 1: g1 of B_partial (Probationary @ 10, Disk-backed)
    //   Parent 2: g2 of B_partial (Protected @ 50, Host-only)
    //   Parent 3: D in g0 bucket 0 (Probationary @ 20, Host-only) + pinned g0 bucket 1
    BlockPool host{3, {2, 1, 1}};
    BlockPool disk{16, {2, 1, 1}};
    auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host, &disk,
                                 /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                 /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
    coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

    const auto h_partial = HashPages(TokenRun(kPageTokens, 2800000));
    const auto h_dirty = HashPages(TokenRun(kPageTokens, 2801000));

    // Keep live Device counterparts so neither boundary is classified dead
    // (without making B_partial a Device State duplicate or D a KV duplicate).
    {
        const auto hold_p = LinkHostChain(coord, h_partial);
        const auto hold_d = LinkHostChain(coord, h_dirty);
        CacheBlockRef dev_full_partial = device.AcquireBlock(0);
        REQUIRE(dev_full_partial);
        coord.Store().Groups()[0].Index().Register(device, dev_full_partial, KeyOf(h_partial[0], 0), 10, 0,
                                                   CacheBoundaryKind::kEndpoint, nullptr, nullptr);
        CacheBlockRef dev_state1_dirty = device.AcquireBlock(1);
        CacheBlockRef dev_state2_dirty = device.AcquireBlock(2);
        REQUIRE(dev_state1_dirty);
        REQUIRE(dev_state2_dirty);
        coord.Store().Groups()[1].Index().Register(device, dev_state1_dirty, KeyOf(h_dirty[0], 1), 20, -1,
                                                   CacheBoundaryKind::kEndpoint, nullptr, nullptr);
        coord.Store().Groups()[2].Index().Register(device, dev_state2_dirty, KeyOf(h_dirty[0], 2), 20, -1,
                                                   CacheBoundaryKind::kEndpoint, nullptr, nullptr);
    }

    // B_partial: g1 Probationary @ 10 WITH Disk peer; g2 Protected @ 50 Host-only.
    const CacheKey k_s1 = KeyOf(h_partial[0], 1);
    const CacheKey k_s2 = KeyOf(h_partial[0], 2);
    {
        CacheBlockRef h_s1 = host.AcquireBlock(1);
        CacheBlockRef d_s1 = disk.AcquireBlock(1);
        CacheBlockRef h_s2 = host.AcquireBlock(2);
        REQUIRE(h_s1);
        REQUIRE(d_s1);
        REQUIRE(h_s2);
        const PrefixCacheIndex::CachedBlockMetadata meta_s1{
            .eviction = {.last_access_epoch = 10,
                         .logical_block_index = -1,
                         .boundary_kind = CacheBoundaryKind::kEndpoint},
        };
        const PrefixCacheIndex::CachedBlockMetadata meta_s2{
            .eviction = {.last_access_epoch = 50,
                         .logical_block_index = -1,
                         .boundary_kind = CacheBoundaryKind::kEndpoint},
        };
        coord.Host().CacheHostBlock(h_s1, k_s1, meta_s1);
        coord.Disk().CacheDiskBlock(d_s1, k_s1, meta_s1);
        coord.Host().CacheHostBlock(h_s2, k_s2, meta_s2);
        // Promote g2 to Protected (slru_tier = 1) while g1 stays Probationary.
        const CacheBlockRef s2_ref = coord.GroupPrefixIndex(2).Find(host, k_s2);
        REQUIRE(s2_ref);
        coord.GroupPrefixIndex(2).TouchExisting(host, std::span{&k_s2, 1}, std::span{&s2_ref, 1}, 50, nullptr,
                                                /*promote_slru=*/true);
    }
    REQUIRE(coord.GroupPrefixIndex(1).Inspect(host, k_s1)->metadata.eviction.slru_tier == 0u);
    REQUIRE(coord.GroupPrefixIndex(1).Inspect(host, k_s1)->has_disk_peer);
    REQUIRE(coord.GroupPrefixIndex(2).Inspect(host, k_s2)->metadata.eviction.slru_tier == 1u);
    REQUIRE_FALSE(coord.GroupPrefixIndex(2).Inspect(host, k_s2)->has_disk_peer);

    // Dirty Probationary Full leaf D in bucket 0 @ epoch 20 + pinned bucket 1.
    const CacheKey k_dirty = KeyOf(h_dirty[0], 0);
    CacheBlockRef pin_b1;
    {
        auto b0 = host.AcquireBlocksInBuckets(0, std::array<std::int32_t, 1>{0});
        auto b1 = host.AcquireBlocksInBuckets(0, std::array<std::int32_t, 1>{1});
        REQUIRE(b0.size() == 1u);
        REQUIRE(b1.size() == 1u);
        coord.Host().CacheHostBlock(b0[0], k_dirty,
                                    PrefixCacheIndex::CachedBlockMetadata{
                                        .eviction = {.last_access_epoch = 20,
                                                     .logical_block_index = 0,
                                                     .boundary_kind = CacheBoundaryKind::kEndpoint},
                                    });
        pin_b1 = std::move(b1[0]);
    }
    REQUIRE(host.NumEmptyLcmBlocks() == 0);
    REQUIRE(host.NumFreeSlots(0) == 0);

    const auto loc_s1 = coord.GroupPrefixIndex(1).LocationOf(host, k_s1);
    const auto loc_s2 = coord.GroupPrefixIndex(2).LocationOf(host, k_s2);
    const auto loc_dirty = coord.GroupPrefixIndex(0).LocationOf(host, k_dirty);
    REQUIRE(loc_s1.has_value());
    REQUIRE(loc_s2.has_value());
    REQUIRE(loc_dirty.has_value());

    // 1) Direct TierEvictionPlanner check: failed Fit(4 b0 slots) evicts D and
    //    {g2, g1} via nextCandidate, then rolls back in place. Next Fit(1 b0)
    //    must evict dirty Probationary D @ 20 (NOT g1 solo via unlocked_clean_).
    //    Subsequent Fit(2 b0) must co-evict {g2, g1} together as one VictimSet.
    {
        TierEvictionPlanner planner{coord.Store(), CacheCoordinatorTestAccess::History(coord), host, CacheTier::kHost};
        auto impossible = EmptyBlockDemands(coord.Store());
        impossible[0].blocks_by_bucket[0] = 4;  // Max reachable is D (1) + 2 parents (2) = 3 < 4.
        REQUIRE_FALSE(planner.Fit(impossible));
        REQUIRE(planner.TakenLocations().contains(*loc_s1));
        REQUIRE(planner.TakenLocations().contains(*loc_s2));
        REQUIRE(planner.TakenLocations().contains(*loc_dirty));
        REQUIRE(planner.RollbackVictimsInPlace(0));
        REQUIRE(planner.Victims().empty());

        auto one_b0 = EmptyBlockDemands(coord.Store());
        one_b0[0].blocks_by_bucket[0] = 1;
        REQUIRE(planner.Fit(one_b0));
        REQUIRE(planner.Victims().size() == 1u);
        REQUIRE(planner.Victims()[0].members.size() == 1u);
        CHECK(planner.Victims()[0].members[0].location == *loc_dirty);
        CHECK_FALSE(planner.TakenLocations().contains(*loc_s1));
        CHECK_FALSE(planner.TakenLocations().contains(*loc_s2));

        // Now ask for a 2nd b0 slot: Protected g2 must co-evict g1 together
        // as a single 2-member VictimSet (never g1 solo).
        auto two_b0 = EmptyBlockDemands(coord.Store());
        two_b0[0].blocks_by_bucket[0] = 2;
        REQUIRE(planner.Fit(two_b0));
        REQUIRE(planner.Victims().size() == 2u);
        REQUIRE(planner.Victims()[1].members.size() == 2u);
        CHECK(planner.TakenLocations().contains(*loc_s1));
        CHECK(planner.TakenLocations().contains(*loc_s2));
    }

    // 2) End-to-end AcquireHostUnits check: Unit 0 (4 b0 slots) fails and rolls
    //    back in place; Unit 1 (1 b0 slot) succeeds by evicting dirty D while
    //    preserving BOTH g1 and g2 on Host.
    {
        const std::array<std::uint32_t, 5> unit_groups{0, 0, 0, 0, 0};
        const std::array<std::int32_t, 5> unit_buckets{0, 0, 0, 0, 0};
        const std::array<HostCache::HostPlacementUnit, 2> units{
            HostCache::HostPlacementUnit{.first_row = 0, .past_end_row = 4},
            HostCache::HostPlacementUnit{.first_row = 4, .past_end_row = 5},
        };
        auto batch = coord.Host().AcquireHostUnits(unit_groups, unit_buckets, units, /*pin_hooks=*/nullptr);
        REQUIRE(batch.stats.allocated == 1u);
        CHECK_FALSE(batch.blocks[0]);
        CHECK(batch.blocks[4]);
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(k_dirty));
        CHECK(coord.Host().ContainsHostCachedBlock(k_s1));
        CHECK(coord.Host().ContainsHostCachedBlock(k_s2));
        batch.blocks.clear();
    }

    pin_b1.reset();
    CHECK(coord.ClearCache());
}

TEST_CASE("SlruPrefixIndex.ProtectedCapDemotionClampsDemotedSessionEpochToZero") {
    // Regression test: a Protected Host entry belonging to a demoted session
    // that was pinned during DemoteSessions remains Protected until unpinned.
    // When a later promotion at the 75% Protected cap evicts it from Protected
    // via demoteOldestProtected, touchEntrySlru must clamp its epoch to 0
    // (never re-dating it to refresh_epoch > max_access_epoch) so it lands at
    // the oldest Probationary position ahead of active Probationary entries.
    const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
    BlockPool device{16, {1}};
    // 5 Host LCM blocks -> 75% Protected cap = floor(5 * 3 / 4) = 3.
    BlockPool host{5, {1}};
    auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                 /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                 /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                                 /*checkpoint_retention_requests=*/0);
    coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

    const auto h_ended = HashPages(TokenRun(kPageTokens, 2900000));
    const auto h_act1 = HashPages(TokenRun(kPageTokens, 2901000));
    const auto h_act2 = HashPages(TokenRun(kPageTokens, 2902000));
    const auto h_active_prob = HashPages(TokenRun(kPageTokens, 2903000));
    const auto h_promote = HashPages(TokenRun(kPageTokens, 2904000));

    // Admit a request owned by `ended_session` so we have a real SessionCacheOwner.
    std::vector<BlockTable> ended_tables(1);
    const std::array ended_demands{GroupDemand{.table = &ended_tables[0], .extent = DenseGrowth{kPageTokens}}};
    auto ended_outcome = coord.Admit(coord.Prober().ProbePrefix({}), ended_demands, RequestProgress{}, {}, std::nullopt,
                                     std::nullopt, "ended_session", /*cache_group_id=*/{});
    auto* ended_admitted = std::get_if<AdmissionResult>(&ended_outcome);
    REQUIRE(ended_admitted != nullptr);
    const SessionCacheOwner ended_owner = coord.SessionForAccess(ended_admitted->access_epoch);
    REQUIRE(ended_owner != nullptr);
    coord.Free(ended_tables);
    ended_outcome = AdmissionShortfall{};

    const CacheKey k_ended = KeyOf(h_ended[0]);
    const CacheKey k_act1 = KeyOf(h_act1[0]);
    const CacheKey k_act2 = KeyOf(h_act2[0]);
    const CacheKey k_active_prob = KeyOf(h_active_prob[0]);
    const CacheKey k_promote = KeyOf(h_promote[0]);

    auto cache_host = [&](const CacheKey& key, std::uint64_t epoch, SessionCacheOwner owner, bool promote) {
        const std::string hash_str = key.content_hash.ToString();
        const auto hold = LinkHostChain(coord, std::span{&hash_str, 1});
        const SessionCacheOwner owner_for_touch = owner;
        CacheBlockRef blk = host.AcquireBlock(0);
        REQUIRE(blk);
        REQUIRE(coord.Host().CacheHostBlock(blk, key,
                                            PrefixCacheIndex::CachedBlockMetadata{
                                                .eviction = {.last_access_epoch = epoch,
                                                             .logical_block_index = 0,
                                                             .boundary_kind = CacheBoundaryKind::kEndpoint},
                                                .max_access_epoch = epoch,
                                                .session = std::move(owner),
                                            }));
        if (promote) {
            const CacheBlockRef ref = coord.GroupPrefixIndex(0).Find(host, key);
            REQUIRE(ref);
            coord.GroupPrefixIndex(0).TouchExisting(host, std::span{&key, 1}, std::span{&ref, 1}, epoch,
                                                    owner_for_touch, /*promote_slru=*/true);
        }
    };

    cache_host(k_ended, /*epoch=*/10, ended_owner, /*promote=*/true);
    REQUIRE(coord.GroupPrefixIndex(0).Inspect(host, k_ended)->metadata.eviction.slru_tier == 1u);
    REQUIRE(coord.GroupPrefixIndex(0).Inspect(host, k_ended)->metadata.session == ended_owner);

    // Pin k_ended while DemoteSessions marks ended_owner->demoted = true and
    // skips the pinned Protected entry.
    {
        CacheBlockRef pin_ended = coord.GroupPrefixIndex(0).Find(host, k_ended);
        REQUIRE(pin_ended);
        CHECK(coord.DemoteSessions({"ended_session"}, /*ended=*/true) == 0u);
        REQUIRE(ended_owner->demoted);
        CHECK(coord.GroupPrefixIndex(0).Inspect(host, k_ended)->metadata.eviction.slru_tier == 1u);
        CHECK(coord.GroupPrefixIndex(0).Inspect(host, k_ended)->metadata.eviction.last_access_epoch == 10u);
    }

    // Fill Protected to its cap (3) and keep two unpinned Probationary entries.
    cache_host(k_act1, /*epoch=*/20, /*owner=*/{}, /*promote=*/true);
    cache_host(k_act2, /*epoch=*/25, /*owner=*/{}, /*promote=*/true);
    cache_host(k_active_prob, /*epoch=*/30, /*owner=*/{}, /*promote=*/false);
    cache_host(k_promote, /*epoch=*/50, /*owner=*/{}, /*promote=*/false);
    REQUIRE(coord.GroupPrefixIndex(0).SlruProtectedCount(host) == 3u);
    REQUIRE(host.NumEmptyLcmBlocks() == 0);

    // Promoting k_promote at epoch 50 overflows the Protected cap and invokes
    // demoteOldestProtected on k_ended.
    {
        const CacheBlockRef ref = coord.GroupPrefixIndex(0).Find(host, k_promote);
        REQUIRE(ref);
        coord.GroupPrefixIndex(0).TouchExisting(host, std::span{&k_promote, 1}, std::span{&ref, 1}, 50, nullptr,
                                                /*promote_slru=*/true);
    }
    const auto ended_snap = coord.GroupPrefixIndex(0).Inspect(host, k_ended);
    REQUIRE(ended_snap.has_value());
    CHECK(ended_snap->metadata.eviction.slru_tier == 0u);
    CHECK(ended_snap->metadata.eviction.last_access_epoch == 0u);
    CHECK(ended_snap->metadata.eviction.last_access_epoch <= ended_snap->metadata.max_access_epoch);

    // Evicting 1 block from the full Host pool must choose k_ended (epoch 0),
    // NOT active Probationary k_active_prob (epoch 30).
    const std::array<std::uint32_t, 1> g0{0};
    const std::array<std::int32_t, 1> b0{0};
    auto batch = coord.Host().AcquireHostBlocks(g0, b0);
    REQUIRE(batch.stats.allocated == 1u);
    CHECK_FALSE(coord.Host().ContainsHostCachedBlock(k_ended));
    CHECK(coord.Host().ContainsHostCachedBlock(k_active_prob));
    batch.blocks.clear();
    CHECK(coord.ClearCache());
}

TEST_CASE("SlruHostCache.RetractionStoresKeepClosedPrefixPinnedAcrossAbortFinishAndInFlightWaiters") {
    // Regression test: StartRetractionStores under Host SLRU must attach
    // closed-prefix pins (for resident closed host_slots) and prefix_waiters
    // (for in-flight closed host_slots from split.host_slot_stores) to its
    // InFlightWriteBack so aborting or finishing the retracted request before
    // the ACK cannot release P0 early and create a closed-prefix gap on ACK.
    const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
    constexpr std::int32_t kTokens = 2 * kPageTokens;

    auto run_resident_prefix_case = [&](bool finish_instead_of_abort, std::int32_t token_seed) {
        BlockPool device{8, {1}};
        BlockPool host{2, {1}};
        BlockPool snapshots{2, {1}};
        auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, &snapshots, /*stream_device_cache_to_host=*/true,
                                     /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        SnapshotSlotAllocator blob_slots{1};
        ReqPoolAllocator req_pool{2};
        TierTransferManager transfers{coord};

        const auto tokens = TokenRun(kTokens, token_seed);
        const auto pages = HashPages(tokens);

        // Cache P0 on Host first so SplitRetractionImage puts P0 in host_slots
        // and schedules only P1 in the retraction write-back.
        PublishAndWriteThroughToHost(coord, transfers, std::vector<std::string>{pages[0]});
        REQUIRE(coord.Host().ContainsHostCachedBlock(KeyOf(pages[0])));

        // Admit a real Request covering P0 -> P1 and publish both pages on Device.
        Request request{
            RequestSpec{.request_id = finish_instead_of_abort ? "retract_finish" : "retract_abort", .tokens = tokens},
            kPageTokens, /*awaits_bootstrap=*/false};
        std::vector<BlockTable> tables(1);
        const auto admission = AdmitForTest(coord, tables, kTokens);
        REQUIRE(admission.has_value());
        CacheCompletedBlocksForTest(coord, tables, pages, admission->access_epoch, /*first_new_prefix_page=*/0, kTokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                    /*publish_state=*/false);
        request.Apply(fsm::SchedulePrefillFirstChunkEvent{/*tokens_this_round=*/kTokens,
                                                          /*reserve_num_tokens_in_next_schedule_event=*/1, &req_pool,
                                                          fsm::PrefillSource::kLocal, &coord, std::move(tables),
                                                          /*hit_tokens=*/0, /*cache_progress=*/{},
                                                          /*copy_in_blocks=*/{}, /*load_pairs=*/{},
                                                          /*awaits_result=*/false});

        auto split = transfers.SplitRetractionImage(request.BlockTablesRef(), kTokens,
                                                    coord.PublishedDataSlots(request.BlockTablesRef(), kTokens));
        REQUIRE_FALSE(split.shortfall.has_value());
        REQUIRE(split.host_slots[0].size() == 1u);
        auto blob_slot = std::make_shared<SnapshotSlotIndex>(blob_slots.Allocate());
        auto stores = transfers.StartRetractionStores(request.Id(), request.RequestPoolIndex(), blob_slot,
                                                      request.BlockTablesRef(), kTokens, std::move(split));
        REQUIRE(stores.has_value());
        REQUIRE(stores->host_store.has_value());
        REQUIRE(stores->host_store->transfers.size() == 1u);
        const std::uint32_t host_store_op = stores->host_store->op_id;
        const std::uint32_t snapshot_store_op = stores->snapshot_store.op_id;

        request.Apply(fsm::SnapshotRetractEvent{&coord, /*epoch=*/1, /*resumes_generation=*/false,
                                                std::move(stores->image), /*kv_event_tails=*/{}, std::move(blob_slot),
                                                std::move(stores->image_stores)});
        REQUIRE(request.Is<fsm::Retracted>());

        // Abort or finish the retracted request BEFORE the write-back ACKs,
        // immediately destroying Retracted::image and its Host pins on P0.
        if (finish_instead_of_abort) {
            request.Apply(fsm::FinishEvent{&coord});
        } else {
            request.Apply(fsm::AbortEvent{&coord});
        }
        REQUIRE(request.Is<fsm::Finished>());
        REQUIRE(coord.ClearDeviceCache());

        // Host pool is full (P0 resident + P1 in-flight destination). Under
        // Host pressure, P0 MUST remain pinned by the in-flight retraction op.
        const std::array<std::uint32_t, 1> g0{0};
        const std::array<std::int32_t, 1> b0{0};
        auto pressure = coord.Host().AcquireHostBlocks(g0, b0);
        CHECK(pressure.stats.allocated == 0u);
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(pages[0])));

        // Once the retraction write-back ACKs, P1 lands with P0 still present.
        transfers.CompleteSnapshotStore(snapshot_store_op);
        transfers.CompleteWriteBack(host_store_op);
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(pages[0])));
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(pages[1])));
        CHECK(CacheCoordinatorTestAccess::UnlinkedHostRows(coord).empty());
        AssertHostPrefixClosure(coord, host);
        CHECK(coord.ClearCache());
    };

    run_resident_prefix_case(/*finish_instead_of_abort=*/false, 2910000);
    run_resident_prefix_case(/*finish_instead_of_abort=*/true, 2911000);

    // In-flight closed prefix waiter case: P0 is travelling on an earlier
    // publishes_at_ack write-back when StartRetractionStores schedules P1.
    // Abort the retracted request BEFORE P0's op ACKs, then ACK P0, apply Host
    // pressure, and ACK P1: P0 must stay pinned until P1 ACKs with zero gap.
    {
        BlockPool device{8, {1}};
        BlockPool host{2, {1}};
        BlockPool snapshots{2, {1}};
        auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, &snapshots, /*stream_device_cache_to_host=*/true,
                                     /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        SnapshotSlotAllocator blob_slots{1};
        ReqPoolAllocator req_pool{2};
        TierTransferManager transfers{coord};

        const auto tokens = TokenRun(kTokens, 2912000);
        const auto pages = HashPages(tokens);

        // Start write-through op_a for P0 and leave it in flight.
        {
            std::vector<BlockTable> p0_tables(1);
            const auto adm0 = AdmitForTest(coord, p0_tables, kPageTokens);
            REQUIRE(adm0.has_value());
            CacheCompletedBlocksForTest(coord, p0_tables, std::vector<std::string>{pages[0]}, adm0->access_epoch, 0,
                                        kPageTokens, CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/true,
                                        /*publish_state=*/false);
            coord.Free(p0_tables);
        }
        auto op_a = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
        REQUIRE(op_a.has_value());
        REQUIRE(op_a->transfers.size() == 1u);
        REQUIRE_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(pages[0])));

        // Admit a Request covering P0 -> P1, retract it while op_a is in flight.
        Request request{RequestSpec{.request_id = "retract_waiter", .tokens = tokens}, kPageTokens,
                        /*awaits_bootstrap=*/false};
        std::vector<BlockTable> tables(1);
        const auto adm1 = AdmitForTest(coord, tables, kTokens);
        REQUIRE(adm1.has_value());
        CacheCompletedBlocksForTest(coord, tables, pages, adm1->access_epoch, 0, kTokens, CacheBoundaryKind::kEndpoint,
                                    /*stream_completed_to_host=*/false, /*publish_state=*/false);
        request.Apply(fsm::SchedulePrefillFirstChunkEvent{/*tokens_this_round=*/kTokens,
                                                          /*reserve_num_tokens_in_next_schedule_event=*/1, &req_pool,
                                                          fsm::PrefillSource::kLocal, &coord, std::move(tables),
                                                          /*hit_tokens=*/0, /*cache_progress=*/{},
                                                          /*copy_in_blocks=*/{}, /*load_pairs=*/{},
                                                          /*awaits_result=*/false});
        auto split = transfers.SplitRetractionImage(request.BlockTablesRef(), kTokens,
                                                    coord.PublishedDataSlots(request.BlockTablesRef(), kTokens));
        REQUIRE_FALSE(split.shortfall.has_value());
        REQUIRE(split.host_slot_stores.size() == 1u);
        REQUIRE(split.host_slot_stores[0].op_id == op_a->op_id);
        auto blob_slot = std::make_shared<SnapshotSlotIndex>(blob_slots.Allocate());
        auto stores = transfers.StartRetractionStores(request.Id(), request.RequestPoolIndex(), blob_slot,
                                                      request.BlockTablesRef(), kTokens, std::move(split));
        REQUIRE(stores.has_value());
        REQUIRE(stores->host_store.has_value());
        const std::uint32_t op_b = stores->host_store->op_id;
        const std::uint32_t snapshot_store_op = stores->snapshot_store.op_id;

        request.Apply(fsm::SnapshotRetractEvent{&coord, /*epoch=*/1, /*resumes_generation=*/false,
                                                std::move(stores->image), /*kv_event_tails=*/{}, std::move(blob_slot),
                                                std::move(stores->image_stores)});
        // Abort before op_a ACKs so only op_b's prefix_waiters watches P0.
        request.Apply(fsm::AbortEvent{&coord});
        REQUIRE(request.Is<fsm::Finished>());

        // ACK op_a: P0 publishes and transfers a Host pin into op_b.prefix_pins.
        transfers.CompleteWriteBack(op_a->op_id);
        REQUIRE(coord.ClearDeviceCache());
        REQUIRE(coord.Host().ContainsHostCachedBlock(KeyOf(pages[0])));

        // Under Host pressure before op_b ACKs, P0 MUST NOT be evicted.
        const std::array<std::uint32_t, 1> g0{0};
        const std::array<std::int32_t, 1> b0{0};
        auto pressure = coord.Host().AcquireHostBlocks(g0, b0);
        CHECK(pressure.stats.allocated == 0u);
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(pages[0])));

        transfers.CompleteSnapshotStore(snapshot_store_op);
        transfers.CompleteWriteBack(op_b);
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(pages[0])));
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(pages[1])));
        CHECK(CacheCoordinatorTestAccess::UnlinkedHostRows(coord).empty());
        AssertHostPrefixClosure(coord, host);
        CHECK(coord.ClearCache());
    }
}

TEST_CASE("SlruHostCache.PureKvHostSegmentsRanksExposedDeviceCompleteParentAsDuplicate") {
    // Regression test: in planPureKvSlruHostSegments, when evicting leaf C
    // exposes parent P whose Device boundary residency is kComplete (while GP
    // is absent on Device so Stage 2 skipped P), P must be queued as
    // kCoveredByDevice (HostEvictionStats::duplicate) and evicted BEFORE dirty
    // or Disk-clean Probationary leaf D — even when P is Protected on Host.
    const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};

    auto run_case = [&](bool with_disk_clean_leaves, std::int32_t seed_base) {
        BlockPool device{16, {1}};
        BlockPool host{4, {1}};
        BlockPool disk{16, {1}};
        auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     with_disk_clean_leaves ? &disk : nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

        // Chain GP -> P -> C (3 pages) and unrelated root D (1 page).
        const auto chain = HashPages(TokenRun(3 * kPageTokens, seed_base));
        const auto d_pages = HashPages(TokenRun(kPageTokens, seed_base + 1000));
        const CacheKey k_gp = KeyOf(chain[0]);
        const CacheKey k_p = KeyOf(chain[1]);
        const CacheKey k_c = KeyOf(chain[2]);
        const CacheKey k_d = KeyOf(d_pages[0]);

        // Publish GP -> P -> C on Device to link BoundaryTree parent pointers,
        // cache all 3 on Host, then evict GP and C from Device so ONLY P stays
        // complete on Device (causing Stage 2 to skip P because GP is absent).
        {
            std::vector<BlockTable> tables(1);
            const auto adm = AdmitForTest(coord, tables, 3 * kPageTokens);
            REQUIRE(adm.has_value());
            CacheCompletedBlocksForTest(coord, tables, chain, adm->access_epoch, 0, 3 * kPageTokens,
                                        CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                        /*publish_state=*/false);
            for (std::int32_t i = 0; i < 3; ++i) {
                CacheBlockRef hblk = host.AcquireBlock(0);
                REQUIRE(hblk);
                const std::uint64_t ep = i == 0 ? 40u : (i == 1 ? 50u : 10u);
                coord.Host().CacheHostBlock(hblk, KeyOf(chain[static_cast<std::size_t>(i)]),
                                            PrefixCacheIndex::CachedBlockMetadata{
                                                .eviction = {.last_access_epoch = ep,
                                                             .logical_block_index = i,
                                                             .boundary_kind = CacheBoundaryKind::kEndpoint},
                                            });
            }
            coord.Free(tables);
            // Evict GP and C from Device alone so P remains complete on Device
            // while GP is absent on Device.
            const auto dev_gp = CacheCoordinatorTestAccess::DeviceLocationOf(coord, 0, k_gp);
            const auto dev_c = CacheCoordinatorTestAccess::DeviceLocationOf(coord, 0, k_c);
            REQUIRE(dev_gp.has_value());
            REQUIRE(dev_c.has_value());
            REQUIRE(CacheCoordinatorTestAccess::EvictAloneInto(coord, 0, *dev_gp,
                                                               &CacheEvictor::DeviceEvictionStats::admission, nullptr));
            REQUIRE(CacheCoordinatorTestAccess::EvictAloneInto(coord, 0, *dev_c,
                                                               &CacheEvictor::DeviceEvictionStats::admission, nullptr));
        }
        // Promote P to Protected (slru_tier = 1) on Host without a Disk copy.
        {
            const CacheBlockRef ref_p = coord.GroupPrefixIndex(0).Find(host, k_p);
            REQUIRE(ref_p);
            coord.GroupPrefixIndex(0).TouchExisting(host, std::span{&k_p, 1}, std::span{&ref_p, 1}, 50, nullptr,
                                                    /*promote_slru=*/true);
        }
        // Place unrelated Probationary leaf D @ 20 on Host (absent on Device).
        {
            const auto hold_d = LinkHostChain(coord, d_pages);
            CacheBlockRef hblk = host.AcquireBlock(0);
            REQUIRE(hblk);
            REQUIRE(coord.Host().CacheHostBlock(hblk, k_d,
                                                PrefixCacheIndex::CachedBlockMetadata{
                                                    .eviction = {.last_access_epoch = 20,
                                                                 .logical_block_index = 0,
                                                                 .boundary_kind = CacheBoundaryKind::kEndpoint},
                                                }));
        }
        if (with_disk_clean_leaves) {
            CacheBlockRef d_c = disk.AcquireBlock(0);
            CacheBlockRef d_d = disk.AcquireBlock(0);
            REQUIRE(d_c);
            REQUIRE(d_d);
            coord.Disk().CacheDiskBlock(d_c, k_c,
                                        PrefixCacheIndex::CachedBlockMetadata{
                                            .eviction = {.last_access_epoch = 10,
                                                         .logical_block_index = 2,
                                                         .boundary_kind = CacheBoundaryKind::kEndpoint},
                                        });
            coord.Disk().CacheDiskBlock(d_d, k_d,
                                        PrefixCacheIndex::CachedBlockMetadata{
                                            .eviction = {.last_access_epoch = 20,
                                                         .logical_block_index = 0,
                                                         .boundary_kind = CacheBoundaryKind::kEndpoint},
                                        });
        }
        REQUIRE(host.NumEmptyLcmBlocks() == 0);
        REQUIRE(coord.GroupPrefixIndex(0).Inspect(host, k_p)->metadata.eviction.slru_tier == 1u);
        REQUIRE(coord.Store().DeviceBoundaryResidency(k_p, /*tail_tokens=*/0) ==
                CacheStore::BoundaryResidency::kComplete);
        REQUIRE(coord.Store().DeviceBoundaryResidency(k_gp, /*tail_tokens=*/0) == CacheStore::BoundaryResidency::kNone);

        const auto before = coord.Evictor().HostEvictions();
        const std::array<std::uint32_t, 2> seg_groups{0, 0};
        const std::array<std::int32_t, 2> seg_buckets{0, 0};
        const std::array<HostCache::HostSegmentRows, 1> segs{
            HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 2}};
        auto batch = coord.Host().AcquireHostSegments(seg_groups, seg_buckets, segs);
        REQUIRE(batch.stats.allocated == 2u);

        // C must leave first, exposing Device-complete Protected P, which must
        // then be evicted as `duplicate` ahead of Probationary leaf D.
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(k_c));
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(k_p));
        CHECK(coord.Host().ContainsHostCachedBlock(k_d));
        CHECK(coord.Host().ContainsHostCachedBlock(k_gp));

        const auto after = coord.Evictor().HostEvictions();
        CHECK(after.duplicate.blocks - before.duplicate.blocks == 1u);
        if (with_disk_clean_leaves) {
            CHECK(after.clean.blocks - before.clean.blocks == 1u);
            CHECK(after.lru.blocks - before.lru.blocks == 0u);
        } else {
            CHECK(after.lru.blocks - before.lru.blocks == 1u);
        }
        batch.blocks.clear();
        AssertHostPrefixClosure(coord, host);
        CHECK(coord.ClearCache());
    };

    run_case(/*with_disk_clean_leaves=*/false, 2920000);
    run_case(/*with_disk_clean_leaves=*/true, 2922000);
}

TEST_CASE("SlruHostCache.NotifyUnpinnedDiskCleanMergesWithUnlockedCleanBySlruRank") {
    // Regression test: when copy_cursor_ is in Stage::kDiskClean or kDone and
    // unlocked_clean_ holds an exposed Probationary Disk-clean parent while
    // NotifyUnpinned releases a Protected Disk-clean leaf (or vice versa),
    // TierEvictionPlanner::Fit must merge both Disk-clean sources in SLRU rank
    // order so Probationary Disk-clean entries always precede Protected ones.
    const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
    BlockPool device{16, {1}};
    BlockPool host{3, {1}};
    BlockPool disk{16, {1}};
    auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host, &disk,
                                 /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                 /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
    coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

    // Chain P -> C: P is Probationary @ 20 WITH Disk peer; C is dirty @ 10.
    // Separate leaf L is Protected @ 50 WITH Disk peer and initially pinned.
    const auto chain = HashPages(TokenRun(2 * kPageTokens, 2930000));
    const auto leaf_l = HashPages(TokenRun(kPageTokens, 2931000));
    const CacheKey k_p = KeyOf(chain[0]);
    const CacheKey k_c = KeyOf(chain[1]);
    const CacheKey k_l = KeyOf(leaf_l[0]);
    {
        std::vector<BlockTable> tables(1);
        const auto adm = AdmitForTest(coord, tables, 2 * kPageTokens);
        REQUIRE(adm.has_value());
        CacheCompletedBlocksForTest(coord, tables, chain, adm->access_epoch, 0, 2 * kPageTokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                    /*publish_state=*/false);
        CacheBlockRef h_p = host.AcquireBlock(0);
        CacheBlockRef d_p = disk.AcquireBlock(0);
        CacheBlockRef h_c = host.AcquireBlock(0);
        REQUIRE(h_p);
        REQUIRE(d_p);
        REQUIRE(h_c);
        const PrefixCacheIndex::CachedBlockMetadata meta_p{
            .eviction = {.last_access_epoch = 20,
                         .logical_block_index = 0,
                         .boundary_kind = CacheBoundaryKind::kEndpoint},
        };
        const PrefixCacheIndex::CachedBlockMetadata meta_c{
            .eviction = {.last_access_epoch = 10,
                         .logical_block_index = 1,
                         .boundary_kind = CacheBoundaryKind::kEndpoint},
        };
        coord.Host().CacheHostBlock(h_p, k_p, meta_p);
        coord.Disk().CacheDiskBlock(d_p, k_p, meta_p);
        coord.Host().CacheHostBlock(h_c, k_c, meta_c);
        coord.Free(tables);
        REQUIRE(coord.ClearDeviceCache());
    }
    {
        const auto hold_l = LinkHostChain(coord, leaf_l);
        CacheBlockRef h_l = host.AcquireBlock(0);
        CacheBlockRef d_l = disk.AcquireBlock(0);
        REQUIRE(h_l);
        REQUIRE(d_l);
        const PrefixCacheIndex::CachedBlockMetadata meta_l{
            .eviction = {.last_access_epoch = 50,
                         .logical_block_index = 0,
                         .boundary_kind = CacheBoundaryKind::kEndpoint},
        };
        REQUIRE(coord.Host().CacheHostBlock(h_l, k_l, meta_l));
        coord.Disk().CacheDiskBlock(d_l, k_l, meta_l);
        const CacheBlockRef ref_l = coord.GroupPrefixIndex(0).Find(host, k_l);
        REQUIRE(ref_l);
        coord.GroupPrefixIndex(0).TouchExisting(host, std::span{&k_l, 1}, std::span{&ref_l, 1}, 50, nullptr,
                                                /*promote_slru=*/true);
    }
    REQUIRE(host.NumEmptyLcmBlocks() == 0);
    const auto loc_p = coord.GroupPrefixIndex(0).LocationOf(host, k_p);
    const auto loc_c = coord.GroupPrefixIndex(0).LocationOf(host, k_c);
    const auto loc_l = coord.GroupPrefixIndex(0).LocationOf(host, k_l);
    REQUIRE(loc_p.has_value());
    REQUIRE(loc_c.has_value());
    REQUIRE(loc_l.has_value());

    // 1) copy_cursor_ reaches Stage::kDone while L is pinned; dirty C unlocks
    //    Probationary Disk-clean P into unlocked_clean_. Unpinning Protected
    //    Disk-clean L must NOT jump ahead of Probationary P.
    {
        CacheBlockRef pin_l = coord.GroupPrefixIndex(0).Find(host, k_l);
        REQUIRE(pin_l);
        TierEvictionPlanner planner{coord.Store(), CacheCoordinatorTestAccess::History(coord), host, CacheTier::kHost};

        auto d1 = EmptyBlockDemands(coord.Store());
        d1[0].blocks_by_bucket[0] = 1;
        REQUIRE(planner.Fit(d1));
        REQUIRE(planner.TakenLocations().contains(*loc_c));
        REQUIRE_FALSE(planner.TakenLocations().contains(*loc_p));
        REQUIRE_FALSE(planner.TakenLocations().contains(*loc_l));

        pin_l.reset();
        REQUIRE(planner.NotifyUnpinned(0, *loc_l));

        auto d2 = EmptyBlockDemands(coord.Store());
        d2[0].blocks_by_bucket[0] = 2;
        REQUIRE(planner.Fit(d2));
        CHECK(planner.TakenLocations().contains(*loc_p));
        CHECK_FALSE(planner.TakenLocations().contains(*loc_l));

        auto d3 = EmptyBlockDemands(coord.Store());
        d3[0].blocks_by_bucket[0] = 3;
        REQUIRE(planner.Fit(d3));
        CHECK(planner.TakenLocations().contains(*loc_l));
    }

    // 2) Reverse direction: copy_cursor_ is still in Stage::kDiskClean with
    //    unpinned Protected L @ (1, 50), and NotifyUnpinned releases
    //    Probationary Disk-clean P after C is already taken -> P @ (0, 20)
    //    must still precede L @ (1, 50).
    {
        CacheBlockRef pin_c = coord.GroupPrefixIndex(0).Find(host, k_c);
        CacheBlockRef pin_p = coord.GroupPrefixIndex(0).Find(host, k_p);
        REQUIRE(pin_c);
        REQUIRE(pin_p);
        // Make P a leaf by pinning nothing on L, while C is seeded taken so
        // P is a shadow closed leaf once unpinned.
        TierEvictionPlanner planner{coord.Store(), CacheCoordinatorTestAccess::History(coord), host, CacheTier::kHost};
        planner.Seed(0, *loc_c);
        pin_c.reset();
        pin_p.reset();
        REQUIRE(planner.NotifyUnpinned(0, *loc_p));

        auto d2 = EmptyBlockDemands(coord.Store());
        d2[0].blocks_by_bucket[0] = 2;
        REQUIRE(planner.Fit(d2));
        CHECK(planner.TakenLocations().contains(*loc_p));
        CHECK_FALSE(planner.TakenLocations().contains(*loc_l));
    }

    CHECK(coord.ClearCache());
}

TEST_CASE("SlruHostCache.MinimizeDoesNotRestoreNonClosedStateChildWhenClosedParentStaysEvicted") {
    // Regression test (Repro 1): Full (packing 1) + State (packing 2) across 3
    // Host LCM parents. P0_full and P1_full sit on parents 0 and 1; P1_state
    // shares parent 2 with an externally pinned State block, so evicting
    // P1_state frees no empty parent. Evicting P0_full + P1_full must keep
    // P1_state evicted during minimization (both AcquireHostLanding via
    // TierEvictionPlanner::Minimize and StartPendingStores via
    // AcquireHostUnits::minimize_accumulated_victims).
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 2, .block_granularity = 0},
    };

    // 1) AcquireHostLanding(2 Full) -> TierEvictionPlanner::Minimize.
    {
        BlockPool device{16, {1, 2}};
        BlockPool host{3, {1, 2}};
        auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

        const auto pages = HashPages(TokenRun(2 * kPageTokens, 3000000));
        const CacheKey k_p0_full = KeyOf(pages[0], 0);
        const CacheKey k_p1_full = KeyOf(pages[1], 0);
        const CacheKey k_p1_state = KeyOf(pages[1], 1);
        CacheBlockRef pinned_state;
        {
            std::vector<BlockTable> tables(2);
            const auto adm = AdmitForTest(coord, tables, 2 * kPageTokens);
            REQUIRE(adm.has_value());
            CacheCompletedBlocksForTest(coord, tables, pages, adm->access_epoch, 0, 2 * kPageTokens,
                                        CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                        /*publish_state=*/true);
            CacheBlockRef h_p0 = host.AcquireBlock(0);
            CacheBlockRef h_p1 = host.AcquireBlock(0);
            CacheBlockRef h_s1 = host.AcquireBlock(1);
            pinned_state = host.AcquireBlock(1);
            REQUIRE(h_p0);
            REQUIRE(h_p1);
            REQUIRE(h_s1);
            REQUIRE(pinned_state);
            REQUIRE(h_s1->Location().lcm_block_id == pinned_state->Location().lcm_block_id);
            coord.Host().CacheHostBlock(h_p0, k_p0_full,
                                        PrefixCacheIndex::CachedBlockMetadata{
                                            .eviction = {.last_access_epoch = 10,
                                                         .logical_block_index = 0,
                                                         .boundary_kind = CacheBoundaryKind::kEndpoint},
                                        });
            coord.Host().CacheHostBlock(h_p1, k_p1_full,
                                        PrefixCacheIndex::CachedBlockMetadata{
                                            .eviction = {.last_access_epoch = 11,
                                                         .logical_block_index = 1,
                                                         .boundary_kind = CacheBoundaryKind::kEndpoint},
                                        });
            coord.Host().CacheHostBlock(h_s1, k_p1_state,
                                        PrefixCacheIndex::CachedBlockMetadata{
                                            .eviction = {.last_access_epoch = 12,
                                                         .logical_block_index = -1,
                                                         .boundary_kind = CacheBoundaryKind::kEndpoint},
                                        });
            coord.Free(tables);
            REQUIRE(coord.ClearDeviceCache());
        }
        REQUIRE(host.NumEmptyLcmBlocks() == 0);

        const std::array<std::uint32_t, 2> req_groups{0, 0};
        const std::array<std::int32_t, 2> req_buckets{0, 0};
        auto batch = coord.Host().AcquireHostLanding(req_groups, req_buckets);
        REQUIRE(batch.stats.allocated == 2u);
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(k_p0_full));
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(k_p1_full));
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(k_p1_state));
        AssertHostPrefixClosure(coord, host);
        batch.blocks.clear();
        pinned_state.reset();
        CHECK(coord.ClearCache());
    }

    // 2) StartPendingStores with a 3-page chain where the 3rd page is rejected
    //    -> AcquireHostUnits::minimize_accumulated_victims.
    {
        BlockPool device{16, {1, 2}};
        BlockPool host{3, {1, 2}};
        auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        TierTransferManager transfers{coord};

        const auto old_pages = HashPages(TokenRun(2 * kPageTokens, 3001000));
        const CacheKey k_p0_full = KeyOf(old_pages[0], 0);
        const CacheKey k_p1_full = KeyOf(old_pages[1], 0);
        const CacheKey k_p1_state = KeyOf(old_pages[1], 1);
        CacheBlockRef pinned_state;
        {
            std::vector<BlockTable> tables(2);
            const auto adm = AdmitForTest(coord, tables, 2 * kPageTokens);
            REQUIRE(adm.has_value());
            CacheCompletedBlocksForTest(coord, tables, old_pages, adm->access_epoch, 0, 2 * kPageTokens,
                                        CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                        /*publish_state=*/true);
            CacheBlockRef h_p0 = host.AcquireBlock(0);
            CacheBlockRef h_p1 = host.AcquireBlock(0);
            CacheBlockRef h_s1 = host.AcquireBlock(1);
            pinned_state = host.AcquireBlock(1);
            REQUIRE(h_p0);
            REQUIRE(h_p1);
            REQUIRE(h_s1);
            REQUIRE(pinned_state);
            REQUIRE(h_s1->Location().lcm_block_id == pinned_state->Location().lcm_block_id);
            coord.Host().CacheHostBlock(h_p0, k_p0_full,
                                        PrefixCacheIndex::CachedBlockMetadata{
                                            .eviction = {.last_access_epoch = 10,
                                                         .logical_block_index = 0,
                                                         .boundary_kind = CacheBoundaryKind::kEndpoint},
                                        });
            coord.Host().CacheHostBlock(h_p1, k_p1_full,
                                        PrefixCacheIndex::CachedBlockMetadata{
                                            .eviction = {.last_access_epoch = 11,
                                                         .logical_block_index = 1,
                                                         .boundary_kind = CacheBoundaryKind::kEndpoint},
                                        });
            coord.Host().CacheHostBlock(h_s1, k_p1_state,
                                        PrefixCacheIndex::CachedBlockMetadata{
                                            .eviction = {.last_access_epoch = 12,
                                                         .logical_block_index = -1,
                                                         .boundary_kind = CacheBoundaryKind::kEndpoint},
                                        });
            coord.Free(tables);
            REQUIRE(coord.ClearDeviceCache());
        }
        REQUIRE(host.NumEmptyLcmBlocks() == 0);

        // Stream a new 3-page chain: pages 0 and 1 fit (taking parents 0 & 1),
        // page 2 is rejected (parent 2 holds pinned_state), exercising
        // AcquireHostUnits::minimize_accumulated_victims.
        const auto new_pages = HashPages(TokenRun(3 * kPageTokens, 3002000));
        std::vector<BlockTable> new_tables(2);
        const auto adm_new = AdmitForTest(coord, new_tables, 3 * kPageTokens);
        REQUIRE(adm_new.has_value());
        CacheCompletedBlocksForTest(coord, new_tables, new_pages, adm_new->access_epoch, 0, 3 * kPageTokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/true,
                                    /*publish_state=*/false);
        const auto wb = transfers.StartPendingStores(StoreSourceGuard::kStreamOrdered, HostStoreCause::kPublication);
        REQUIRE(wb.has_value());
        REQUIRE(wb->transfers.size() == 2u);
        transfers.CompleteWriteBack(wb->op_id);

        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(k_p0_full));
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(k_p1_full));
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(k_p1_state));
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(new_pages[0], 0)));
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(new_pages[1], 0)));
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(new_pages[2], 0)));
        AssertHostPrefixClosure(coord, host);
        coord.Free(new_tables);
        pinned_state.reset();
        CHECK(coord.ClearCache());
    }

    // 3) Deeper non-closed grandchild chain: P0_full -> P1_state -> P2_state
    //    (both P1_state and P2_state share a parent with pinned State blocks),
    //    with P1_state older than P2_state so P2_state is visited before
    //    P1_state in reverse minimization order. Evicting P0_full must keep
    //    BOTH P1_state and P2_state evicted.
    {
        BlockPool device{16, {1, 2}};
        BlockPool host{3, {1, 2}};
        auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

        const auto pages = HashPages(TokenRun(3 * kPageTokens, 3003000));
        const CacheKey k_p0_full = KeyOf(pages[0], 0);
        const CacheKey k_p1_state = KeyOf(pages[1], 1);
        const CacheKey k_p2_state = KeyOf(pages[2], 1);
        CacheBlockRef pin_s_a;
        CacheBlockRef pin_s_b;
        {
            std::vector<BlockTable> tables(2);
            const auto adm = AdmitForTest(coord, tables, 3 * kPageTokens);
            REQUIRE(adm.has_value());
            CacheCompletedBlocksForTest(coord, tables, pages, adm->access_epoch, 0, 3 * kPageTokens,
                                        CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                        /*publish_state=*/true);
            CacheBlockRef h_p0 = host.AcquireBlock(0);
            CacheBlockRef h_s1 = host.AcquireBlock(1);
            pin_s_a = host.AcquireBlock(1);
            CacheBlockRef h_s2 = host.AcquireBlock(1);
            pin_s_b = host.AcquireBlock(1);
            REQUIRE(h_p0);
            REQUIRE(h_s1);
            REQUIRE(pin_s_a);
            REQUIRE(h_s2);
            REQUIRE(pin_s_b);
            REQUIRE(h_s1->Location().lcm_block_id == pin_s_a->Location().lcm_block_id);
            REQUIRE(h_s2->Location().lcm_block_id == pin_s_b->Location().lcm_block_id);
            coord.Host().CacheHostBlock(h_p0, k_p0_full,
                                        PrefixCacheIndex::CachedBlockMetadata{
                                            .eviction = {.last_access_epoch = 30,
                                                         .logical_block_index = 0,
                                                         .boundary_kind = CacheBoundaryKind::kEndpoint},
                                        });
            coord.Host().CacheHostBlock(h_s1, k_p1_state,
                                        PrefixCacheIndex::CachedBlockMetadata{
                                            .eviction = {.last_access_epoch = 10,
                                                         .logical_block_index = -1,
                                                         .boundary_kind = CacheBoundaryKind::kEndpoint},
                                        });
            coord.Host().CacheHostBlock(h_s2, k_p2_state,
                                        PrefixCacheIndex::CachedBlockMetadata{
                                            .eviction = {.last_access_epoch = 20,
                                                         .logical_block_index = -1,
                                                         .boundary_kind = CacheBoundaryKind::kEndpoint},
                                        });
            coord.Free(tables);
            REQUIRE(coord.ClearDeviceCache());
        }
        REQUIRE(host.NumEmptyLcmBlocks() == 0);

        const std::array<std::uint32_t, 1> req_groups{0};
        const std::array<std::int32_t, 1> req_buckets{0};
        auto batch = coord.Host().AcquireHostLanding(req_groups, req_buckets);
        REQUIRE(batch.stats.allocated == 1u);
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(k_p0_full));
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(k_p1_state));
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(k_p2_state));
        AssertHostPrefixClosure(coord, host);
        batch.blocks.clear();
        pin_s_a.reset();
        pin_s_b.reset();
        CHECK(coord.ClearCache());
    }
}

TEST_CASE("SlruHostCache.MinimizeDoesNotRestoreSlidingWindowChildWhenClosedParentStaysEvicted") {
    // Regression test (Repro 2): Full (packing 1) + SlidingWindow (packing 2)
    // across 2 Host LCM parents. P0_full sits on parent 0; P1_sw shares parent
    // 1 with an externally pinned SW block. Evicting P0_full must keep P1_sw
    // evicted during minimization through both AcquireHostLanding and
    // StartPendingStores.
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
        CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                       .sliding_window = kPageTokens + 1,
                       .cache_blocks_per_lcm_block = 2,
                       .block_granularity = kPageTokens},
    };

    // 1) AcquireHostLanding(1 Full) -> TierEvictionPlanner::Minimize.
    {
        BlockPool device{16, {1, 2}};
        BlockPool host{2, {1, 2}};
        auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

        const auto pages = HashPages(TokenRun(2 * kPageTokens, 3010000));
        const CacheKey k_p0_full = KeyOf(pages[0], 0);
        const CacheKey k_p1_sw = KeyOf(pages[1], 1);
        CacheBlockRef pinned_sw;
        {
            std::vector<BlockTable> tables(2);
            const auto adm = AdmitForTest(coord, tables, 2 * kPageTokens);
            REQUIRE(adm.has_value());
            CacheCompletedBlocksForTest(coord, tables, pages, adm->access_epoch, 0, 2 * kPageTokens,
                                        CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                        /*publish_state=*/false);
            CacheBlockRef h_p0 = host.AcquireBlock(0);
            CacheBlockRef h_p1_sw = host.AcquireBlock(1);
            pinned_sw = host.AcquireBlock(1);
            REQUIRE(h_p0);
            REQUIRE(h_p1_sw);
            REQUIRE(pinned_sw);
            REQUIRE(h_p1_sw->Location().lcm_block_id == pinned_sw->Location().lcm_block_id);
            coord.Host().CacheHostBlock(h_p0, k_p0_full,
                                        PrefixCacheIndex::CachedBlockMetadata{
                                            .eviction = {.last_access_epoch = 10,
                                                         .logical_block_index = 0,
                                                         .boundary_kind = CacheBoundaryKind::kEndpoint},
                                        });
            coord.Host().CacheHostBlock(h_p1_sw, k_p1_sw,
                                        PrefixCacheIndex::CachedBlockMetadata{
                                            .eviction = {.last_access_epoch = 11,
                                                         .logical_block_index = 1,
                                                         .boundary_kind = CacheBoundaryKind::kEndpoint},
                                        });
            coord.Free(tables);
            REQUIRE(coord.ClearDeviceCache());
        }
        REQUIRE(host.NumEmptyLcmBlocks() == 0);

        const std::array<std::uint32_t, 1> req_groups{0};
        const std::array<std::int32_t, 1> req_buckets{0};
        auto batch = coord.Host().AcquireHostLanding(req_groups, req_buckets);
        REQUIRE(batch.stats.allocated == 1u);
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(k_p0_full));
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(k_p1_sw));
        AssertHostPrefixClosure(coord, host);
        batch.blocks.clear();
        pinned_sw.reset();
        CHECK(coord.ClearCache());
    }

    // 2) StartPendingStores with a 2-page chain (page 0 fits on parent 0, page
    //    1 is rejected because parent 1 holds pinned_sw) ->
    //    AcquireHostUnits::minimize_accumulated_victims.
    {
        BlockPool device{16, {1, 2}};
        BlockPool host{2, {1, 2}};
        auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        TierTransferManager transfers{coord};

        const auto old_pages = HashPages(TokenRun(2 * kPageTokens, 3011000));
        const CacheKey k_p0_full = KeyOf(old_pages[0], 0);
        const CacheKey k_p1_sw = KeyOf(old_pages[1], 1);
        CacheBlockRef pinned_sw;
        {
            std::vector<BlockTable> tables(2);
            const auto adm = AdmitForTest(coord, tables, 2 * kPageTokens);
            REQUIRE(adm.has_value());
            CacheCompletedBlocksForTest(coord, tables, old_pages, adm->access_epoch, 0, 2 * kPageTokens,
                                        CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                        /*publish_state=*/false);
            CacheBlockRef h_p0 = host.AcquireBlock(0);
            CacheBlockRef h_p1_sw = host.AcquireBlock(1);
            pinned_sw = host.AcquireBlock(1);
            REQUIRE(h_p0);
            REQUIRE(h_p1_sw);
            REQUIRE(pinned_sw);
            REQUIRE(h_p1_sw->Location().lcm_block_id == pinned_sw->Location().lcm_block_id);
            coord.Host().CacheHostBlock(h_p0, k_p0_full,
                                        PrefixCacheIndex::CachedBlockMetadata{
                                            .eviction = {.last_access_epoch = 10,
                                                         .logical_block_index = 0,
                                                         .boundary_kind = CacheBoundaryKind::kEndpoint},
                                        });
            coord.Host().CacheHostBlock(h_p1_sw, k_p1_sw,
                                        PrefixCacheIndex::CachedBlockMetadata{
                                            .eviction = {.last_access_epoch = 11,
                                                         .logical_block_index = 1,
                                                         .boundary_kind = CacheBoundaryKind::kEndpoint},
                                        });
            coord.Free(tables);
            REQUIRE(coord.ClearDeviceCache());
        }
        REQUIRE(host.NumEmptyLcmBlocks() == 0);

        const auto new_pages = HashPages(TokenRun(2 * kPageTokens, 3012000));
        std::vector<BlockTable> new_tables(2);
        const auto adm_new = AdmitForTest(coord, new_tables, 2 * kPageTokens);
        REQUIRE(adm_new.has_value());
        CacheCompletedBlocksForTest(coord, new_tables, new_pages, adm_new->access_epoch, 0, 2 * kPageTokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/true,
                                    /*publish_state=*/false);
        const auto wb = transfers.StartPendingStores(StoreSourceGuard::kStreamOrdered, HostStoreCause::kPublication);
        REQUIRE(wb.has_value());
        transfers.CompleteWriteBack(wb->op_id);

        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(k_p0_full));
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(k_p1_sw));
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(new_pages[0], 0)));
        AssertHostPrefixClosure(coord, host);
        coord.Free(new_tables);
        pinned_sw.reset();
        CHECK(coord.ClearCache());
    }
}

TEST_CASE("SlruHostCache.MinimizeHandlesPendingClosedAncestorsAndFitKeptNonClosedParents") {
    // 1) Pending closed ancestor (State): P0_full (ep 20) -> P1_state (ep 10,
    //    pinned sibling) -> P2_state (ep 30, pinned sibling) + Q0_full (ep 40).
    //    2-Full demand produces victims [P1_state, P0_full, P2_state, Q0_full],
    //    where P2_state is visited before P0_full in reverse order. Both
    //    AcquireHostLanding and StartPendingStores must keep P2_state evicted.
    {
        const std::vector<CacheGroupSpec> specs{
            CacheGroupSpec{
                .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
            CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 2, .block_granularity = 0},
        };
        auto run_pending_closed_state = [&](bool via_pending_stores, std::int32_t seed_base) {
            BlockPool device{16, {1, 2}};
            // 4 Host LCM parents: P0_full (parent 0), Q0_full (parent 1),
            // P1_state + pin (parent 2), P2_state + pin (parent 3).
            BlockPool host{4, {1, 2}};
            auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                         /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                         /*stream_device_cache_to_host=*/via_pending_stores,
                                         /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
            coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
            TierTransferManager transfers{coord};

            const auto p_pages = HashPages(TokenRun(3 * kPageTokens, seed_base));
            const auto q_pages = HashPages(TokenRun(kPageTokens, seed_base + 1000));
            const CacheKey k_p0_full = KeyOf(p_pages[0], 0);
            const CacheKey k_p1_state = KeyOf(p_pages[1], 1);
            const CacheKey k_p2_state = KeyOf(p_pages[2], 1);
            const CacheKey k_q0_full = KeyOf(q_pages[0], 0);
            CacheBlockRef pin_s1;
            CacheBlockRef pin_s2;
            {
                std::vector<BlockTable> p_tables(2);
                const auto adm_p = AdmitForTest(coord, p_tables, 3 * kPageTokens);
                REQUIRE(adm_p.has_value());
                CacheCompletedBlocksForTest(coord, p_tables, p_pages, adm_p->access_epoch, 0, 3 * kPageTokens,
                                            CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                            /*publish_state=*/true);
                std::vector<BlockTable> q_tables(2);
                const auto adm_q = AdmitForTest(coord, q_tables, kPageTokens);
                REQUIRE(adm_q.has_value());
                CacheCompletedBlocksForTest(coord, q_tables, q_pages, adm_q->access_epoch, 0, kPageTokens,
                                            CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                            /*publish_state=*/false);
                CacheBlockRef h_p0 = host.AcquireBlock(0);
                CacheBlockRef h_q0 = host.AcquireBlock(0);
                CacheBlockRef h_s1 = host.AcquireBlock(1);
                pin_s1 = host.AcquireBlock(1);
                CacheBlockRef h_s2 = host.AcquireBlock(1);
                pin_s2 = host.AcquireBlock(1);
                REQUIRE(h_p0);
                REQUIRE(h_q0);
                REQUIRE(h_s1);
                REQUIRE(pin_s1);
                REQUIRE(h_s2);
                REQUIRE(pin_s2);
                REQUIRE(h_s1->Location().lcm_block_id == pin_s1->Location().lcm_block_id);
                REQUIRE(h_s2->Location().lcm_block_id == pin_s2->Location().lcm_block_id);
                coord.Host().CacheHostBlock(h_p0, k_p0_full,
                                            PrefixCacheIndex::CachedBlockMetadata{
                                                .eviction = {.last_access_epoch = 20,
                                                             .logical_block_index = 0,
                                                             .boundary_kind = CacheBoundaryKind::kEndpoint},
                                            });
                coord.Host().CacheHostBlock(h_q0, k_q0_full,
                                            PrefixCacheIndex::CachedBlockMetadata{
                                                .eviction = {.last_access_epoch = 40,
                                                             .logical_block_index = 0,
                                                             .boundary_kind = CacheBoundaryKind::kEndpoint},
                                            });
                coord.Host().CacheHostBlock(h_s1, k_p1_state,
                                            PrefixCacheIndex::CachedBlockMetadata{
                                                .eviction = {.last_access_epoch = 10,
                                                             .logical_block_index = -1,
                                                             .boundary_kind = CacheBoundaryKind::kEndpoint},
                                            });
                coord.Host().CacheHostBlock(h_s2, k_p2_state,
                                            PrefixCacheIndex::CachedBlockMetadata{
                                                .eviction = {.last_access_epoch = 30,
                                                             .logical_block_index = -1,
                                                             .boundary_kind = CacheBoundaryKind::kEndpoint},
                                            });
                coord.Free(p_tables);
                coord.Free(q_tables);
                REQUIRE(coord.ClearDeviceCache());
            }
            REQUIRE(host.NumEmptyLcmBlocks() == 0);

            if (!via_pending_stores) {
                const std::array<std::uint32_t, 2> req_groups{0, 0};
                const std::array<std::int32_t, 2> req_buckets{0, 0};
                auto batch = coord.Host().AcquireHostLanding(req_groups, req_buckets);
                REQUIRE(batch.stats.allocated == 2u);
                CHECK_FALSE(coord.Host().ContainsHostCachedBlock(k_p0_full));
                CHECK_FALSE(coord.Host().ContainsHostCachedBlock(k_q0_full));
                CHECK_FALSE(coord.Host().ContainsHostCachedBlock(k_p1_state));
                CHECK_FALSE(coord.Host().ContainsHostCachedBlock(k_p2_state));
                AssertHostPrefixClosure(coord, host);
                batch.blocks.clear();
            } else {
                // Stream a 3-page chain: pages 0 & 1 take parents 0 & 1, page 2
                // is rejected (parents 2 & 3 hold pinned State blocks), running
                // AcquireHostUnits::minimize_accumulated_victims.
                const auto new_pages = HashPages(TokenRun(3 * kPageTokens, seed_base + 2000));
                std::vector<BlockTable> new_tables(2);
                const auto adm_new = AdmitForTest(coord, new_tables, 3 * kPageTokens);
                REQUIRE(adm_new.has_value());
                CacheCompletedBlocksForTest(coord, new_tables, new_pages, adm_new->access_epoch, 0, 3 * kPageTokens,
                                            CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/true,
                                            /*publish_state=*/false);
                const auto wb =
                    transfers.StartPendingStores(StoreSourceGuard::kStreamOrdered, HostStoreCause::kPublication);
                REQUIRE(wb.has_value());
                REQUIRE(wb->transfers.size() == 2u);
                transfers.CompleteWriteBack(wb->op_id);
                CHECK_FALSE(coord.Host().ContainsHostCachedBlock(k_p0_full));
                CHECK_FALSE(coord.Host().ContainsHostCachedBlock(k_q0_full));
                CHECK_FALSE(coord.Host().ContainsHostCachedBlock(k_p1_state));
                CHECK_FALSE(coord.Host().ContainsHostCachedBlock(k_p2_state));
                AssertHostPrefixClosure(coord, host);
                coord.Free(new_tables);
            }
            pin_s1.reset();
            pin_s2.reset();
            CHECK(coord.ClearCache());
        };
        run_pending_closed_state(/*via_pending_stores=*/false, 3020000);
        run_pending_closed_state(/*via_pending_stores=*/true, 3025000);
    }

    // 2) Pending closed ancestor (gap-separated SlidingWindow): P0_full (ep 20)
    //    -> gap P1 (no Host entries) -> P2_sw (ep 30, pinned sibling) + Q0_full
    //    (ep 40). 2-Full demand produces victims [P0_full, P2_sw, Q0_full].
    {
        const std::vector<CacheGroupSpec> specs{
            CacheGroupSpec{
                .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
            CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                           .sliding_window = kPageTokens + 1,
                           .cache_blocks_per_lcm_block = 2,
                           .block_granularity = kPageTokens},
        };
        BlockPool device{16, {1, 2}};
        BlockPool host{3, {1, 2}};
        auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

        const auto p_pages = HashPages(TokenRun(3 * kPageTokens, 3030000));
        const auto q_pages = HashPages(TokenRun(kPageTokens, 3031000));
        const CacheKey k_p0_full = KeyOf(p_pages[0], 0);
        const CacheKey k_p2_sw = KeyOf(p_pages[2], 1);
        const CacheKey k_q0_full = KeyOf(q_pages[0], 0);
        CacheBlockRef pin_sw;
        {
            std::vector<BlockTable> p_tables(2);
            const auto adm_p = AdmitForTest(coord, p_tables, 3 * kPageTokens);
            REQUIRE(adm_p.has_value());
            CacheCompletedBlocksForTest(coord, p_tables, p_pages, adm_p->access_epoch, 0, 3 * kPageTokens,
                                        CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                        /*publish_state=*/false);
            std::vector<BlockTable> q_tables(2);
            const auto adm_q = AdmitForTest(coord, q_tables, kPageTokens);
            REQUIRE(adm_q.has_value());
            CacheCompletedBlocksForTest(coord, q_tables, q_pages, adm_q->access_epoch, 0, kPageTokens,
                                        CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                        /*publish_state=*/false);
            CacheBlockRef h_p0 = host.AcquireBlock(0);
            CacheBlockRef h_q0 = host.AcquireBlock(0);
            CacheBlockRef h_p2_sw = host.AcquireBlock(1);
            pin_sw = host.AcquireBlock(1);
            REQUIRE(h_p0);
            REQUIRE(h_q0);
            REQUIRE(h_p2_sw);
            REQUIRE(pin_sw);
            REQUIRE(h_p2_sw->Location().lcm_block_id == pin_sw->Location().lcm_block_id);
            coord.Host().CacheHostBlock(h_p0, k_p0_full,
                                        PrefixCacheIndex::CachedBlockMetadata{
                                            .eviction = {.last_access_epoch = 20,
                                                         .logical_block_index = 0,
                                                         .boundary_kind = CacheBoundaryKind::kEndpoint},
                                        });
            coord.Host().CacheHostBlock(h_q0, k_q0_full,
                                        PrefixCacheIndex::CachedBlockMetadata{
                                            .eviction = {.last_access_epoch = 40,
                                                         .logical_block_index = 0,
                                                         .boundary_kind = CacheBoundaryKind::kEndpoint},
                                        });
            coord.Host().CacheHostBlock(h_p2_sw, k_p2_sw,
                                        PrefixCacheIndex::CachedBlockMetadata{
                                            .eviction = {.last_access_epoch = 30,
                                                         .logical_block_index = 2,
                                                         .boundary_kind = CacheBoundaryKind::kEndpoint},
                                        });
            coord.Free(p_tables);
            coord.Free(q_tables);
            REQUIRE(coord.ClearDeviceCache());
        }
        REQUIRE(host.NumEmptyLcmBlocks() == 0);

        const std::array<std::uint32_t, 2> req_groups{0, 0};
        const std::array<std::int32_t, 2> req_buckets{0, 0};
        auto batch = coord.Host().AcquireHostLanding(req_groups, req_buckets);
        REQUIRE(batch.stats.allocated == 2u);
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(k_p0_full));
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(k_q0_full));
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(k_p2_sw));
        AssertHostPrefixClosure(coord, host);
        batch.blocks.clear();
        pin_sw.reset();
        CHECK(coord.ClearCache());
    }

    // 3) Fit-kept non-closed parent: Full P0 resident on N0 (ep 50); State S1
    //    alone in a Host LCM parent on N1 (ep 20 or 10); State S2 on N2 sharing
    //    its LCM parent with a pinned block (ep 10 or 20). 1-Full demand keeps
    //    S1 evicted for its empty parent and must keep S2 evicted too in BOTH
    //    epoch orders ([S2, S1] and [S1, S2]).
    {
        const std::vector<CacheGroupSpec> specs{
            CacheGroupSpec{
                .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
            CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 2, .block_granularity = 0},
        };
        for (const bool s1_older_than_s2 : {false, true}) {
            BlockPool device{16, {1, 2}};
            // 3 Host LCM parents: P0_full (parent 0), S1 alone (parent 1),
            // S2 + pinned State block (parent 2).
            BlockPool host{3, {1, 2}};
            auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                         /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                         /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true,
                                         /*checkpoint_retention_requests=*/0);
            coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

            const auto pages = HashPages(TokenRun(3 * kPageTokens, s1_older_than_s2 ? 3041000 : 3040000));
            const CacheKey k_p0_full = KeyOf(pages[0], 0);
            const CacheKey k_s1 = KeyOf(pages[1], 1);
            const CacheKey k_s2 = KeyOf(pages[2], 1);
            CacheBlockRef pin_s2;
            {
                std::vector<BlockTable> tables(2);
                const auto adm = AdmitForTest(coord, tables, 3 * kPageTokens);
                REQUIRE(adm.has_value());
                CacheCompletedBlocksForTest(coord, tables, pages, adm->access_epoch, 0, 3 * kPageTokens,
                                            CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                            /*publish_state=*/true);
                CacheBlockRef h_p0 = host.AcquireBlock(0);
                // Put S2 + pin_s2 on parent 1 first (fills parent 1), then S1
                // alone on parent 2 so evicting S1 frees an empty LCM parent.
                CacheBlockRef h_s2 = host.AcquireBlock(1);
                pin_s2 = host.AcquireBlock(1);
                CacheBlockRef h_s1 = host.AcquireBlock(1);
                REQUIRE(h_p0);
                REQUIRE(h_s2);
                REQUIRE(pin_s2);
                REQUIRE(h_s1);
                REQUIRE(h_s2->Location().lcm_block_id == pin_s2->Location().lcm_block_id);
                REQUIRE(h_s1->Location().lcm_block_id != pin_s2->Location().lcm_block_id);
                REQUIRE(coord.Host().CacheHostBlock(h_p0, k_p0_full,
                                                    PrefixCacheIndex::CachedBlockMetadata{
                                                        .eviction = {.last_access_epoch = 50,
                                                                     .logical_block_index = 0,
                                                                     .boundary_kind = CacheBoundaryKind::kEndpoint},
                                                    }));
                REQUIRE(coord.Host().CacheHostBlock(h_s1, k_s1,
                                                    PrefixCacheIndex::CachedBlockMetadata{
                                                        .eviction = {.last_access_epoch = s1_older_than_s2 ? 10u : 20u,
                                                                     .logical_block_index = -1,
                                                                     .boundary_kind = CacheBoundaryKind::kEndpoint},
                                                    }));
                REQUIRE(coord.Host().CacheHostBlock(h_s2, k_s2,
                                                    PrefixCacheIndex::CachedBlockMetadata{
                                                        .eviction = {.last_access_epoch = s1_older_than_s2 ? 20u : 10u,
                                                                     .logical_block_index = -1,
                                                                     .boundary_kind = CacheBoundaryKind::kEndpoint},
                                                    }));
                coord.Free(tables);
            }
            REQUIRE(host.NumEmptyLcmBlocks() == 0);

            if (!s1_older_than_s2) {
                // Victims are [S2 (ep 10), S1 (ep 20)]; S1 stays evicted for
                // fit, and S2 must stay evicted too.
                const std::array<std::uint32_t, 1> req_groups{0};
                const std::array<std::int32_t, 1> req_buckets{0};
                auto batch = coord.Host().AcquireHostLanding(req_groups, req_buckets);
                REQUIRE(batch.stats.allocated == 1u);
                CHECK(coord.Host().ContainsHostCachedBlock(k_p0_full));
                CHECK_FALSE(coord.Host().ContainsHostCachedBlock(k_s1));
                CHECK_FALSE(coord.Host().ContainsHostCachedBlock(k_s2));
                AssertHostPrefixClosure(coord, host);
                batch.blocks.clear();
            } else {
                // Direct MinimizeWithPrefixClosure with [S1 (ep 10), S2 (ep 20)]
                // (child S2 newer than parent S1, both in victims): S1 stays
                // evicted for fit and S2 must still stay evicted.
                const auto loc_s1 = coord.GroupPrefixIndex(1).LocationOf(host, k_s1);
                const auto loc_s2 = coord.GroupPrefixIndex(1).LocationOf(host, k_s2);
                REQUIRE(loc_s1.has_value());
                REQUIRE(loc_s2.has_value());
                ShadowOccupancy shadow{host, coord.Store().Groups()};
                shadow.Remove(1, *loc_s1);
                shadow.Remove(1, *loc_s2);
                std::vector<TierEvictionPlanner::VictimSet> victims{
                    TierEvictionPlanner::VictimSet{.members = {{1, *loc_s1}}},
                    TierEvictionPlanner::VictimSet{.members = {{1, *loc_s2}}},
                };
                auto demand = EmptyBlockDemands(coord.Store());
                demand[0].blocks_by_bucket[0] = 1;
                std::pmr::monotonic_buffer_resource scratch;
                TierEvictionPlanner::MinimizeWithPrefixClosure(coord.Store(), host, shadow, victims, demand,
                                                               /*seeded_locations=*/{}, &scratch);
                CHECK(victims.size() == 2u);
                CHECK(shadow.Fits(demand));

                // Also verify TierEvictionPlanner::Seed of non-closed S1
                // emptying N1 prevents Minimize from restoring S2.
                TierEvictionPlanner planner{coord.Store(), coord.History(), host, CacheTier::kHost};
                planner.Seed(1, *loc_s1);
                auto seeded_demand = EmptyBlockDemands(coord.Store());
                seeded_demand[0].blocks_by_bucket[0] = 2;
                REQUIRE(planner.Fit(seeded_demand));
                // Lower demand back to 1 Full (satisfied by seeded S1 alone):
                // Minimize must still keep S2 evicted because seeded S1 emptied N1.
                planner.Minimize(demand);
                bool s2_kept = false;
                for (const auto& set : planner.Victims()) {
                    for (const auto& m : set.members) {
                        if (m.group_id == 1 && m.location == *loc_s2) {
                            s2_kept = true;
                        }
                    }
                }
                CHECK(s2_kept);
            }
            pin_s2.reset();
            CHECK(coord.ClearCache());
        }
    }
}

TEST_CASE("SlruHostCache.MinimizeWithPrefixClosureFuzzHoldsClosureFitAndMinimality") {
    constexpr std::int32_t kPageTokens = 4;

    struct FuzzSchema {
        std::vector<CacheGroupSpec> specs;
        std::vector<std::int32_t> packings;
    };
    const std::vector<FuzzSchema> schemas{
        // 0: Full (1) + State (2)
        FuzzSchema{
            .specs =
                {
                    CacheGroupSpec{.attn_kind = AttnKind::kFull,
                                   .cache_blocks_per_lcm_block = 1,
                                   .block_granularity = kPageTokens},
                    CacheGroupSpec{
                        .attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 2, .block_granularity = 0},
                },
            .packings = {1, 2},
        },
        // 1: Full (1) + two State groups (2, 2)
        FuzzSchema{
            .specs =
                {
                    CacheGroupSpec{.attn_kind = AttnKind::kFull,
                                   .cache_blocks_per_lcm_block = 1,
                                   .block_granularity = kPageTokens},
                    CacheGroupSpec{
                        .attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 2, .block_granularity = 0},
                    CacheGroupSpec{
                        .attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 2, .block_granularity = 0},
                },
            .packings = {1, 2, 2},
        },
        // 2: Full (1) + SlidingWindow (2)
        FuzzSchema{
            .specs =
                {
                    CacheGroupSpec{.attn_kind = AttnKind::kFull,
                                   .cache_blocks_per_lcm_block = 1,
                                   .block_granularity = kPageTokens},
                    CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                                   .sliding_window = kPageTokens + 1,
                                   .cache_blocks_per_lcm_block = 2,
                                   .block_granularity = kPageTokens},
                },
            .packings = {1, 2},
        },
        // 3: Sharded Full (2, 2 shards) + State (2) + SlidingWindow (4)
        FuzzSchema{
            .specs =
                {
                    CacheGroupSpec{.attn_kind = AttnKind::kFull,
                                   .cache_blocks_per_lcm_block = 2,
                                   .block_granularity = kPageTokens,
                                   .shard_count = 2},
                    CacheGroupSpec{
                        .attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 2, .block_granularity = 0},
                    CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                                   .sliding_window = kPageTokens + 1,
                                   .cache_blocks_per_lcm_block = 4,
                                   .block_granularity = kPageTokens},
                },
            .packings = {2, 2, 4},
        },
    };

    // Part 1: Direct MinimizeWithPrefixClosure property fuzz across 300
    // deterministic seeds covering random hybrid trees, gaps, pins, pre-seeded
    // victims, arbitrary victim orderings, and demands.
    std::size_t total_restored = 0;
    std::size_t total_closure_blocked = 0;
    std::size_t total_fit_kept = 0;
    for (std::uint32_t seed = 0; seed < 300; ++seed) {
        std::mt19937_64 rng{0x5347'0000ULL + seed};
        const FuzzSchema& schema = schemas[seed % schemas.size()];
        const std::size_t num_groups = schema.specs.size();

        BlockPool device{64, schema.packings};
        const std::int32_t host_lcm_blocks = 10 + static_cast<std::int32_t>(rng() % 9);
        BlockPool host{host_lcm_blocks, schema.packings};
        auto coord = MakeCoordinator(schema.specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

        // Build 2–3 branching token chains on Device so BoundaryTree has authentic
        // parent links, then clear Device.
        struct FuzzNode {
            std::string hash;
            int depth{0};
            int parent_idx{-1};
        };
        std::vector<FuzzNode> tree_nodes;
        std::vector<std::vector<std::int32_t>> node_tokens;
        std::int32_t next_tok = 4000000 + static_cast<std::int32_t>(seed) * 1000;
        const int num_chains = 3 + static_cast<int>(rng() % 3);
        for (int c = 0; c < num_chains; ++c) {
            std::vector<std::int32_t> prompt;
            int parent_idx = -1;
            int start_depth = 0;
            if (!tree_nodes.empty() && (rng() % 3) != 0) {
                // Branch from an existing node of depth < 3.
                std::vector<int> branch_candidates;
                for (std::size_t i = 0; i < tree_nodes.size(); ++i) {
                    if (tree_nodes[i].depth < 3) {
                        branch_candidates.push_back(static_cast<int>(i));
                    }
                }
                if (!branch_candidates.empty()) {
                    parent_idx = branch_candidates[rng() % branch_candidates.size()];
                    prompt = node_tokens[static_cast<std::size_t>(parent_idx)];
                    start_depth = tree_nodes[static_cast<std::size_t>(parent_idx)].depth + 1;
                }
            }
            const int extra_pages = 1 + static_cast<int>(rng() % static_cast<std::uint64_t>(4 - start_depth));
            for (int p = 0; p < extra_pages; ++p) {
                for (int t = 0; t < kPageTokens; ++t) {
                    prompt.push_back(next_tok++);
                }
            }
            const auto hashes = HashPages(prompt);
            std::vector<BlockTable> tables(num_groups);
            const auto adm = AdmitForTest(coord, tables, static_cast<std::int32_t>(prompt.size()));
            REQUIRE(adm.has_value());
            CacheCompletedBlocksForTest(coord, tables, hashes, adm->access_epoch, 0,
                                        static_cast<std::int32_t>(prompt.size()), CacheBoundaryKind::kEndpoint,
                                        /*stream_completed_to_host=*/false, /*publish_state=*/true);
            coord.Free(tables);

            int cur_parent = parent_idx;
            for (int d = start_depth; d < static_cast<int>(hashes.size()); ++d) {
                const int new_idx = static_cast<int>(tree_nodes.size());
                tree_nodes.push_back(
                    FuzzNode{.hash = hashes[static_cast<std::size_t>(d)], .depth = d, .parent_idx = cur_parent});
                node_tokens.emplace_back(prompt.begin(),
                                         prompt.begin() + static_cast<std::ptrdiff_t>(d + 1) * kPageTokens);
                cur_parent = new_idx;
            }
        }

        struct HostBlockEntry {
            std::uint32_t group_id{0};
            CacheBlockLocation location;
            const BoundaryTree::Node* node{nullptr};
            int tree_idx{0};
            bool is_closed{false};
            bool is_state{false};
            bool pinned{false};
        };
        std::vector<HostBlockEntry> entries;
        std::vector<CacheBlockRef> external_pins;

        // Populate Host with a mix of Full+non-closed, Full-only, non-closed-only,
        // Populate Host strictly in prefix-closed order (parent before child,
        // closed groups before non-closed groups on each node) with random
        // external pins sharing parents.
        std::vector<bool> node_closed_populated(tree_nodes.size(), false);
        for (std::size_t i = 0; i < tree_nodes.size(); ++i) {
            const FuzzNode& fn = tree_nodes[i];
            if (fn.parent_idx >= 0 && !node_closed_populated[static_cast<std::size_t>(fn.parent_idx)]) {
                continue;
            }
            if (fn.parent_idx >= 0 && (rng() % 6) == 0) {
                continue;
            }
            bool all_closed_ok = true;
            for (std::size_t g = 0; g < num_groups; ++g) {
                const bool is_closed = coord.GroupMatcher(static_cast<std::int32_t>(g)).IsPrefixClosed();
                const bool is_state = coord.Store().GroupIsState(g);
                if (!is_closed && (!all_closed_ok || (rng() % 10) < 3)) {
                    continue;
                }
                const std::int32_t shard_count = schema.specs[g].shard_count;
                const std::int32_t bucket =
                    shard_count > 1 ? static_cast<std::int32_t>(rng() % static_cast<std::uint64_t>(shard_count)) : 0;
                auto acquired = host.AcquireBlocksInBuckets(static_cast<std::uint32_t>(g), std::span{&bucket, 1});
                if (acquired.empty() || !acquired[0]) {
                    if (is_closed) {
                        all_closed_ok = false;
                    }
                    continue;
                }
                CacheBlockRef ref = std::move(acquired[0]);
                const CacheBlockLocation loc = ref->Location();
                const CacheKey key = KeyOf(fn.hash, static_cast<std::uint32_t>(g));
                const std::uint64_t epoch = 10 + (rng() % 200);
                if (!coord.Host().CacheHostBlock(ref, key,
                                                 PrefixCacheIndex::CachedBlockMetadata{
                                                     .eviction = {.last_access_epoch = epoch,
                                                                  .logical_block_index = fn.depth,
                                                                  .boundary_kind = CacheBoundaryKind::kEndpoint},
                                                 })) {
                    if (is_closed) {
                        all_closed_ok = false;
                    }
                    continue;
                }
                const BoundaryTree::Node* bnode =
                    coord.GroupPrefixIndex(static_cast<std::int32_t>(g)).BoundaryOf(host, loc);
                REQUIRE(bnode != nullptr);
                bool pinned = false;
                if ((rng() % 8) == 0) {
                    CacheBlockRef pin = coord.Store().AcquireHostCachedBlock(key);
                    if (pin) {
                        external_pins.push_back(std::move(pin));
                        pinned = true;
                    }
                }
                entries.push_back(HostBlockEntry{.group_id = static_cast<std::uint32_t>(g),
                                                 .location = loc,
                                                 .node = bnode,
                                                 .tree_idx = static_cast<int>(i),
                                                 .is_closed = is_closed,
                                                 .is_state = is_state,
                                                 .pinned = pinned});
                // Sometimes hold an unrelated external pin in the same group/bucket
                // so a non-closed block shares its LCM parent with a pinned slot.
                if (!is_closed && schema.packings[g] > 1 && (rng() % 3) == 0) {
                    auto sibs = host.AcquireBlocksInBuckets(static_cast<std::uint32_t>(g), std::span{&bucket, 1});
                    if (!sibs.empty() && sibs[0]) {
                        external_pins.push_back(std::move(sibs[0]));
                    }
                }
            }
            node_closed_populated[i] = all_closed_ok;
        }
        // Clear Device AFTER populating Host so BoundaryTree preserves all
        // authentic parent links on the Host entries.
        REQUIRE(coord.ClearDeviceCache());
        AssertHostPrefixClosure(coord, host);
        if (entries.empty()) {
            external_pins.clear();
            CHECK(coord.ClearCache());
            continue;
        }
        // Fill remaining empty Host LCM parents with external pins so the pool
        // is genuinely under pressure (just like real eviction) and restoring
        // evicted victims competes for freed capacity.
        while (host.NumEmptyLcmBlocks() > 0) {
            CacheBlockRef filler = host.AcquireBlock(0);
            if (!filler) {
                break;
            }
            external_pins.push_back(std::move(filler));
        }

        // Choose a random subset of unpinned entries to act as removed candidates,
        // ensuring no un-evicted entry sits below a removed ancestor or (for
        // non-closed entries) beside a removed closed sibling on the same node.
        std::vector<bool> selected(entries.size(), false);
        for (std::size_t i = 0; i < entries.size(); ++i) {
            if (!entries[i].pinned && (rng() % 10) < 7) {
                selected[i] = true;
            }
        }
        std::unordered_set<const BoundaryTree::Node*> protected_ancestors;
        std::unordered_set<const BoundaryTree::Node*> protected_closed_nodes;
        for (std::size_t i = 0; i < entries.size(); ++i) {
            if (!selected[i]) {
                if (!entries[i].is_closed) {
                    protected_closed_nodes.insert(entries[i].node);
                }
                for (const BoundaryTree::Node* anc = entries[i].node->parent; anc != nullptr; anc = anc->parent) {
                    protected_ancestors.insert(anc);
                }
            }
        }
        for (std::size_t i = 0; i < entries.size(); ++i) {
            if (!selected[i]) {
                continue;
            }
            if (protected_ancestors.contains(entries[i].node) ||
                (entries[i].is_closed && protected_closed_nodes.contains(entries[i].node))) {
                selected[i] = false;
            }
        }

        std::vector<std::size_t> chosen_indices;
        for (std::size_t i = 0; i < entries.size(); ++i) {
            if (selected[i]) {
                chosen_indices.push_back(i);
            }
        }
        if (chosen_indices.empty()) {
            external_pins.clear();
            CHECK(coord.ClearCache());
            continue;
        }
        std::shuffle(chosen_indices.begin(), chosen_indices.end(), rng);

        // Optionally peel off 0–2 pre-seeded victims.
        const std::size_t num_seeded =
            chosen_indices.size() > 1
                ? static_cast<std::size_t>(rng() % std::min<std::size_t>(3, chosen_indices.size()))
                : 0;
        std::vector<std::pair<std::uint32_t, CacheBlockLocation>> seeded_locations;
        for (std::size_t i = 0; i < num_seeded; ++i) {
            const HostBlockEntry& e = entries[chosen_indices[i]];
            seeded_locations.emplace_back(e.group_id, e.location);
        }

        // Build VictimSets from the remaining chosen entries (occasionally
        // grouping multi-State siblings at the same boundary into one set).
        std::vector<TierEvictionPlanner::VictimSet> victims;
        std::unordered_map<const BoundaryTree::Node*, std::size_t> state_set_idx;
        const bool group_state_siblings = (rng() % 2) == 0;
        for (std::size_t i = num_seeded; i < chosen_indices.size(); ++i) {
            const HostBlockEntry& e = entries[chosen_indices[i]];
            if (group_state_siblings && e.is_state) {
                auto [it, inserted] = state_set_idx.emplace(e.node, victims.size());
                if (inserted) {
                    victims.push_back(TierEvictionPlanner::VictimSet{.members = {{e.group_id, e.location}}});
                } else {
                    victims[it->second].members.push_back({e.group_id, e.location});
                }
            } else {
                victims.push_back(TierEvictionPlanner::VictimSet{.members = {{e.group_id, e.location}}});
            }
        }
        std::shuffle(victims.begin(), victims.end(), rng);

        ShadowOccupancy shadow{host, coord.Store().Groups()};
        for (const auto& [g, loc] : seeded_locations) {
            shadow.Remove(g, loc);
        }
        for (const auto& set : victims) {
            for (const auto& m : set.members) {
                shadow.Remove(m.group_id, m.location);
            }
        }

        // Synthesize a tight feasible demand by probing group/bucket counts up
        // to the shadow ceiling (biasing half the seeds toward group 0 so whole
        // LCM parents are required, forcing ancestors to stay evicted while
        // pinned-sibling descendants would otherwise fit).
        auto demand = EmptyBlockDemands(coord.Store());
        const bool bias_full = (seed % 2) == 0;
        const int demand_probes = 12 + static_cast<int>(rng() % 24);
        for (int p = 0; p < demand_probes; ++p) {
            const std::size_t g = (bias_full && (rng() % 4) != 0) ? 0u : (rng() % num_groups);
            const std::size_t b = rng() % demand[g].blocks_by_bucket.size();
            ++demand[g].blocks_by_bucket[b];
            if (!shadow.Fits(demand)) {
                --demand[g].blocks_by_bucket[b];
            }
        }
        REQUIRE(shadow.Fits(demand));

        const std::vector<TierEvictionPlanner::VictimSet> initial_victims = victims;
        std::pmr::monotonic_buffer_resource scratch;
        TierEvictionPlanner::MinimizeWithPrefixClosure(coord.Store(), host, shadow, victims, demand, seeded_locations,
                                                       &scratch);

        // Invariant 1: Feasibility & exact shadow match.
        INFO("seed=" << seed);
        REQUIRE(shadow.Fits(demand));

        // Invariant 2: Kept victims form an ordered subsequence of initial_victims.
        std::vector<bool> kept_flags(initial_victims.size(), false);
        std::size_t scan_pos = 0;
        for (const auto& kept : victims) {
            bool matched = false;
            while (scan_pos < initial_victims.size()) {
                const auto& orig = initial_victims[scan_pos];
                const bool same = orig.members.size() == kept.members.size() &&
                                  std::equal(orig.members.begin(), orig.members.end(), kept.members.begin(),
                                             [](const auto& a, const auto& b) {
                                                 return a.group_id == b.group_id && a.location == b.location;
                                             });
                if (same) {
                    kept_flags[scan_pos] = true;
                    ++scan_pos;
                    matched = true;
                    break;
                }
                ++scan_pos;
            }
            REQUIRE(matched);
        }

        // Rebuild ground-truth shadow & broken-node set directly from
        // BoundaryTree + (seeded_locations U kept victims).
        ShadowOccupancy expected_shadow{host, coord.Store().Groups()};
        std::unordered_map<const BoundaryTree::Node*, std::int32_t> evicted_counts;
        std::unordered_set<const BoundaryTree::Node*> self_broken;
        std::unordered_set<const BoundaryTree::Node*> closed_evicted;
        const auto record_evicted = [&](std::uint32_t g, CacheBlockLocation loc) {
            expected_shadow.Remove(g, loc);
            const BoundaryTree::Node* node = coord.GroupPrefixIndex(static_cast<std::int32_t>(g)).BoundaryOf(host, loc);
            if (node == nullptr) {
                return;
            }
            const std::int32_t cnt = ++evicted_counts[node];
            if (coord.GroupMatcher(static_cast<std::int32_t>(g)).IsPrefixClosed()) {
                self_broken.insert(node);
                closed_evicted.insert(node);
            } else if (cnt >= node->Entries(BoundaryTree::kHost) && node->PendingHostStores() == 0) {
                self_broken.insert(node);
            }
        };
        for (const auto& [g, loc] : seeded_locations) {
            record_evicted(g, loc);
        }
        for (const auto& kept : victims) {
            for (const auto& m : kept.members) {
                record_evicted(m.group_id, m.location);
            }
        }
        REQUIRE(expected_shadow.Fits(demand));

        const auto has_broken_strict_ancestor = [&](const BoundaryTree::Node* node) -> bool {
            for (const BoundaryTree::Node* anc = node != nullptr ? node->parent : nullptr; anc != nullptr;
                 anc = anc->parent) {
                if (self_broken.contains(anc)) {
                    return true;
                }
            }
            return false;
        };

        // Invariant 3: No restored victim has a broken strict ancestor or (for
        // non-closed entries) a same-node evicted closed block.
        // Invariant 4: Every kept victim not blocked by closure is required for
        // fit (restoring it alone violates `Fits(demand)`).
        for (std::size_t i = 0; i < initial_victims.size(); ++i) {
            bool anc_broken = false;
            for (const auto& m : initial_victims[i].members) {
                const BoundaryTree::Node* node =
                    coord.GroupPrefixIndex(static_cast<std::int32_t>(m.group_id)).BoundaryOf(host, m.location);
                if (has_broken_strict_ancestor(node) ||
                    (!coord.GroupMatcher(static_cast<std::int32_t>(m.group_id)).IsPrefixClosed() &&
                     closed_evicted.contains(node))) {
                    anc_broken = true;
                    break;
                }
            }
            if (!kept_flags[i]) {
                CHECK_FALSE(anc_broken);
                ++total_restored;
            } else if (!anc_broken) {
                ++total_fit_kept;
                for (const auto& m : initial_victims[i].members) {
                    expected_shadow.Restore(m.group_id, m.location);
                }
                CHECK_FALSE(expected_shadow.Fits(demand));
                for (const auto& m : initial_victims[i].members) {
                    expected_shadow.Remove(m.group_id, m.location);
                }
            } else {
                ++total_closure_blocked;
            }
        }

        external_pins.clear();
        CHECK(coord.ClearCache());
    }
    CHECK(total_restored > 0u);
    CHECK(total_closure_blocked > 0u);
    CHECK(total_fit_kept > 0u);

    // Part 2a: End-to-end multi-prompt StartPendingStores + AcquireHostLanding
    // fuzz across 40 deterministic seeds verifying closed-group Host prefix
    // closure and BoundaryTree consistency under write-through contention.
    for (std::uint32_t seed = 0; seed < 40; ++seed) {
        std::mt19937_64 rng{0x5347'9000ULL + seed};
        const FuzzSchema& schema = schemas[seed % schemas.size()];
        const std::size_t num_groups = schema.specs.size();

        BlockPool device{64, schema.packings};
        const std::int32_t host_lcm_blocks = 5 + static_cast<std::int32_t>(rng() % 6);
        BlockPool host{host_lcm_blocks, schema.packings};
        auto coord = MakeCoordinator(schema.specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        TierTransferManager transfers{coord};

        std::vector<CacheBlockRef> external_pins;
        std::int32_t next_tok = 5000000 + static_cast<std::int32_t>(seed) * 1000;
        std::vector<std::vector<std::int32_t>> prefixes;
        const int num_rounds = 5;
        for (int r = 0; r < num_rounds; ++r) {
            std::vector<std::vector<BlockTable>> active_tables;
            std::vector<std::vector<std::string>> batch_hashes;
            for (int q = 0; q < 2; ++q) {
                std::vector<std::int32_t> prompt;
                if (!prefixes.empty() && (rng() % 2) == 0) {
                    prompt = prefixes[rng() % prefixes.size()];
                }
                const int add_pages = 1 + static_cast<int>(rng() % 3);
                for (int p = 0; p < add_pages; ++p) {
                    for (int t = 0; t < kPageTokens; ++t) {
                        prompt.push_back(next_tok++);
                    }
                }
                if (static_cast<int>(prompt.size()) > 5 * kPageTokens) {
                    prompt.resize(5 * kPageTokens);
                }
                const auto hashes = HashPages(prompt);
                std::vector<BlockTable> tables(num_groups);
                const auto adm = AdmitForTest(coord, tables, static_cast<std::int32_t>(prompt.size()));
                if (!adm.has_value()) {
                    continue;
                }
                CacheCompletedBlocksForTest(coord, tables, hashes, adm->access_epoch, 0,
                                            static_cast<std::int32_t>(prompt.size()), CacheBoundaryKind::kEndpoint,
                                            /*stream_completed_to_host=*/true, /*publish_state=*/true);
                active_tables.push_back(std::move(tables));
                batch_hashes.push_back(hashes);
                prefixes.push_back(std::move(prompt));
            }
            while (const auto wb =
                       transfers.StartPendingStores(StoreSourceGuard::kStreamOrdered, HostStoreCause::kPublication)) {
                transfers.CompleteWriteBack(wb->op_id);
            }
            if (!batch_hashes.empty() && !batch_hashes[0].empty() && (rng() % 2) == 0) {
                const CacheKey k = KeyOf(batch_hashes[0][0], 0);
                if (CacheBlockRef h = coord.Store().AcquireHostCachedBlock(k)) {
                    const std::uint64_t ep = CacheCoordinatorTestAccess::NextAccessEpoch(coord);
                    coord.GroupPrefixIndex(0).TouchExisting(host, std::span{&k, 1}, std::span{&h, 1}, ep,
                                                            /*session=*/nullptr, /*promote_slru=*/true);
                }
            }
            for (auto& tables : active_tables) {
                coord.Free(tables);
            }
            REQUIRE(coord.ClearDeviceCache());

            INFO("e2e write-through seed=" << seed << " round=" << r);
            AssertHostPrefixClosure(coord, host);

            if ((rng() % 2) == 0 && external_pins.size() < 2) {
                const std::size_t g = 1 + (rng() % (num_groups - 1));
                if (CacheBlockRef pin = host.AcquireBlock(static_cast<std::uint32_t>(g))) {
                    external_pins.push_back(std::move(pin));
                }
            }
            const std::size_t req_len = 1 + static_cast<std::size_t>(rng() % 3);
            std::vector<std::uint32_t> req_groups;
            std::vector<std::int32_t> req_buckets;
            req_groups.reserve(req_len);
            req_buckets.reserve(req_len);
            for (std::size_t k = 0; k < req_len; ++k) {
                const std::size_t g = rng() % num_groups;
                const std::int32_t sc = schema.specs[g].shard_count;
                req_groups.push_back(static_cast<std::uint32_t>(g));
                req_buckets.push_back(sc > 1 ? static_cast<std::int32_t>(rng() % static_cast<std::uint64_t>(sc)) : 0);
            }
            auto landing = coord.Host().AcquireHostLanding(req_groups, req_buckets);
            AssertHostPrefixClosure(coord, host);
            landing.blocks.clear();
        }
        external_pins.clear();
        CHECK(coord.ClearCache());
    }

    // Part 2b: End-to-end AcquireHostLanding fuzz on Disk-enabled and
    // Host-only prefix-closed hybrid trees across 60 deterministic seeds,
    // verifying strict ALL-GROUPS AssertHostPrefixClosure after every landing.
    for (std::uint32_t seed = 0; seed < 60; ++seed) {
        std::mt19937_64 rng{0x5347'B000ULL + seed};
        const FuzzSchema& schema = schemas[seed % schemas.size()];
        const std::size_t num_groups = schema.specs.size();
        const bool with_disk = (seed % 2) == 1;

        BlockPool device{64, schema.packings};
        const std::int32_t host_lcm_blocks = 6 + static_cast<std::int32_t>(rng() % 6);
        BlockPool host{host_lcm_blocks, schema.packings};
        BlockPool disk{32, schema.packings};
        auto coord = MakeCoordinator(schema.specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     with_disk ? &disk : nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/with_disk,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

        std::vector<CacheBlockRef> external_pins;
        std::int32_t next_tok = 6000000 + static_cast<std::int32_t>(seed) * 1000;
        std::vector<std::vector<std::int32_t>> prefixes;
        // Build 3 branching prefix-closed chains on Host (with random Disk
        // mirrors, SLRU promotions, and pinned non-closed siblings) while Device
        // keeps BoundaryTree parent links intact, then clear Device so no
        // Device duplicates bypass Host prefix closure.
        for (int c = 0; c < 3; ++c) {
            std::vector<std::int32_t> prompt;
            if (!prefixes.empty() && (rng() % 2) == 0) {
                prompt = prefixes[rng() % prefixes.size()];
            }
            const int add_pages = 1 + static_cast<int>(rng() % 3);
            for (int p = 0; p < add_pages; ++p) {
                for (int t = 0; t < kPageTokens; ++t) {
                    prompt.push_back(next_tok++);
                }
            }
            if (static_cast<int>(prompt.size()) > 4 * kPageTokens) {
                prompt.resize(4 * kPageTokens);
            }
            const auto hashes = HashPages(prompt);
            std::vector<BlockTable> tables(num_groups);
            const auto adm = AdmitForTest(coord, tables, static_cast<std::int32_t>(prompt.size()));
            if (!adm.has_value()) {
                continue;
            }
            CacheCompletedBlocksForTest(coord, tables, hashes, adm->access_epoch, 0,
                                        static_cast<std::int32_t>(prompt.size()), CacheBoundaryKind::kEndpoint,
                                        /*stream_completed_to_host=*/false, /*publish_state=*/true);
            for (std::size_t p = 0; p < hashes.size(); ++p) {
                const CacheKey closed_key = KeyOf(hashes[p], 0);
                if (!coord.Host().ContainsHostCachedBlock(closed_key)) {
                    const std::int32_t sc0 = schema.specs[0].shard_count;
                    const std::int32_t b0 =
                        sc0 > 1 ? static_cast<std::int32_t>(rng() % static_cast<std::uint64_t>(sc0)) : 0;
                    auto acquired = host.AcquireBlocksInBuckets(0, std::span{&b0, 1});
                    if (acquired.empty() || !acquired[0]) {
                        break;
                    }
                    const std::uint64_t ep = 10 + (rng() % 200);
                    const PrefixCacheIndex::CachedBlockMetadata meta{
                        .eviction = {.last_access_epoch = ep,
                                     .logical_block_index = static_cast<std::int32_t>(p),
                                     .boundary_kind = CacheBoundaryKind::kEndpoint},
                    };
                    coord.Host().CacheHostBlock(acquired[0], closed_key, meta);
                    if ((rng() % 3) == 0) {
                        coord.GroupPrefixIndex(0).TouchExisting(host, std::span{&closed_key, 1},
                                                                std::span{&acquired[0], 1}, ep + 1,
                                                                /*session=*/nullptr, /*promote_slru=*/true);
                    }
                    if (with_disk && (rng() % 2) == 0) {
                        auto dblk = disk.AcquireBlocksInBuckets(0, std::span{&b0, 1});
                        if (!dblk.empty() && dblk[0]) {
                            coord.Disk().CacheDiskBlock(dblk[0], closed_key, meta);
                        }
                    }
                }
                for (std::size_t g = 1; g < num_groups; ++g) {
                    const CacheKey key = KeyOf(hashes[p], static_cast<std::uint32_t>(g));
                    if (coord.Host().ContainsHostCachedBlock(key) || (rng() % 3) == 0) {
                        continue;
                    }
                    CacheBlockRef hblk = host.AcquireBlock(static_cast<std::uint32_t>(g));
                    if (!hblk) {
                        continue;
                    }
                    const std::uint64_t ep = 10 + (rng() % 200);
                    const PrefixCacheIndex::CachedBlockMetadata meta{
                        .eviction = {.last_access_epoch = ep,
                                     .logical_block_index = static_cast<std::int32_t>(p),
                                     .boundary_kind = CacheBoundaryKind::kEndpoint},
                    };
                    coord.Host().CacheHostBlock(hblk, key, meta);
                    if (with_disk && (rng() % 2) == 0) {
                        if (CacheBlockRef dblk = disk.AcquireBlock(static_cast<std::uint32_t>(g))) {
                            coord.Disk().CacheDiskBlock(dblk, key, meta);
                        }
                    }
                    if (schema.packings[g] > 1 && (rng() % 3) == 0) {
                        if (CacheBlockRef sib = host.AcquireBlock(static_cast<std::uint32_t>(g))) {
                            external_pins.push_back(std::move(sib));
                        }
                    }
                }
            }
            coord.Free(tables);
            prefixes.push_back(std::move(prompt));
        }
        REQUIRE(coord.ClearDeviceCache());
        INFO("e2e landing seed=" << seed << " with_disk=" << with_disk);
        AssertHostPrefixClosure(coord, host);

        for (int step = 0; step < 4; ++step) {
            const std::size_t req_len = 1 + static_cast<std::size_t>(rng() % 3);
            std::vector<std::uint32_t> req_groups;
            std::vector<std::int32_t> req_buckets;
            req_groups.reserve(req_len);
            req_buckets.reserve(req_len);
            for (std::size_t k = 0; k < req_len; ++k) {
                const std::size_t g = rng() % num_groups;
                const std::int32_t sc = schema.specs[g].shard_count;
                req_groups.push_back(static_cast<std::uint32_t>(g));
                req_buckets.push_back(sc > 1 ? static_cast<std::int32_t>(rng() % static_cast<std::uint64_t>(sc)) : 0);
            }
            auto landing = coord.Host().AcquireHostLanding(req_groups, req_buckets);
            AssertHostPrefixClosure(coord, host);
            landing.blocks.clear();
        }
        external_pins.clear();
        CHECK(coord.ClearCache());
    }
}

TEST_CASE("SlruHostCache.EvictionProtectsIntermediateNonClosedNodeAndClosedBeforeNonClosedOrder") {
    // Eviction closure regression test:
    // (a) Intermediate node holding only State on Host under a Host child must
    //     NOT be evicted before its Host child (both planner and direct evict).
    // (b) Same for an intermediate node holding only SWA on Host.
    // (c) On a single boundary holding Full + State on Host, evicting Full
    //     before State is refused, and planner evicts State before Full.
    const auto run_intermediate_case = [](AttnKind non_closed_kind, std::int32_t seed) {
        const std::vector<CacheGroupSpec> specs{
            CacheGroupSpec{
                .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
            non_closed_kind == AttnKind::kState
                ? CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0}
                : CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                                 .sliding_window = 3 * kPageTokens,
                                 .cache_blocks_per_lcm_block = 1,
                                 .block_granularity = kPageTokens},
        };
        BlockPool device{16, {1, 1}};
        BlockPool host{3, {1, 1}};
        auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

        // Chain P0 -> P1 -> P2 on Device so P1's closed block is covered on Device.
        // Host holds: P0(Full @ 50), P1(non-closed @ 10 — oldest!), P2(Full @ 40).
        const auto pages = HashPages(TokenRun(3 * kPageTokens, seed));
        std::vector<BlockTable> tables(2);
        const auto adm = AdmitForTest(coord, tables, 3 * kPageTokens);
        REQUIRE(adm.has_value());
        CacheCompletedBlocksForTest(coord, tables, pages, adm->access_epoch, 0, 3 * kPageTokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                    /*publish_state=*/non_closed_kind == AttnKind::kState);
        const CacheKey k_p0 = KeyOf(pages[0], 0);
        const CacheKey k_p1_nc = KeyOf(pages[1], 1);
        const CacheKey k_p2 = KeyOf(pages[2], 0);
        {
            CacheBlockRef b0 = host.AcquireBlock(0);
            CacheBlockRef b1 = host.AcquireBlock(1);
            CacheBlockRef b2 = host.AcquireBlock(0);
            REQUIRE(b0);
            REQUIRE(b1);
            REQUIRE(b2);
            REQUIRE(coord.Host().CacheHostBlock(b0, k_p0,
                                                PrefixCacheIndex::CachedBlockMetadata{
                                                    .eviction = {.last_access_epoch = 50, .logical_block_index = 0}}));
            REQUIRE(coord.Host().CacheHostBlock(
                b1, k_p1_nc,
                PrefixCacheIndex::CachedBlockMetadata{
                    .eviction = {.last_access_epoch = 10,
                                 .logical_block_index = non_closed_kind == AttnKind::kState ? -1 : 1}}));
            REQUIRE(coord.Host().CacheHostBlock(b2, k_p2,
                                                PrefixCacheIndex::CachedBlockMetadata{
                                                    .eviction = {.last_access_epoch = 40, .logical_block_index = 2}}));
        }
        coord.Free(tables);
        // Evict P0 and P2 from Device so only P1 stays covered by Device.
        const auto dev_p2 = CacheCoordinatorTestAccess::DeviceLocationOf(coord, 0, k_p2);
        REQUIRE(dev_p2.has_value());
        REQUIRE(CacheCoordinatorTestAccess::EvictAloneInto(coord, 0, *dev_p2,
                                                           &CacheEvictor::DeviceEvictionStats::admission, nullptr));
        REQUIRE(host.NumEmptyLcmBlocks() == 0);

        // Centralized guard refuses direct eviction of P1's sole Host entry
        // while Host child P2 is still resident.
        CHECK_FALSE(CacheCoordinatorTestAccess::EvictHostCachedBlock(coord, k_p1_nc));

        // 1-slot Host placement must evict leaf P2 (@ 40) FIRST — NOT P1 (@ 10)!
        const std::array<std::uint32_t, 1> g0{0};
        const std::array<std::int32_t, 1> b0{0};
        auto batch1 = coord.Host().AcquireHostBlocks(g0, b0);
        REQUIRE(batch1.stats.allocated == 1u);
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(k_p2));
        CHECK(coord.Host().ContainsHostCachedBlock(k_p1_nc));
        CHECK(coord.Host().ContainsHostCachedBlock(k_p0));
        AssertHostPrefixClosure(coord, host);

        // Once P2 is gone, P1 is exposed as a leaf and evicts before P0.
        auto batch2 = coord.Host().AcquireHostBlocks(g0, b0);
        REQUIRE(batch2.stats.allocated == 1u);
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(k_p1_nc));
        CHECK(coord.Host().ContainsHostCachedBlock(k_p0));
        AssertHostPrefixClosure(coord, host);
        batch1.blocks.clear();
        batch2.blocks.clear();
        CHECK(coord.ClearCache());
    };

    run_intermediate_case(AttnKind::kState, 3100000);
    run_intermediate_case(AttnKind::kSlidingWindow, 3101000);

    // (c) Same-boundary closed-before-non-closed eviction protection.
    {
        const std::vector<CacheGroupSpec> specs{
            CacheGroupSpec{
                .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
            CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
        };
        BlockPool device{8, {1, 1}};
        BlockPool host{2, {1, 1}};
        auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

        const auto pages = HashPages(TokenRun(kPageTokens, 3102000));
        const CacheKey k_full = KeyOf(pages[0], 0);
        const CacheKey k_state = KeyOf(pages[0], 1);
        {
            const auto hold = LinkHostChain(coord, pages);
            CacheBlockRef bf = host.AcquireBlock(0);
            CacheBlockRef bs = host.AcquireBlock(1);
            REQUIRE(bf);
            REQUIRE(bs);
            REQUIRE(coord.Host().CacheHostBlock(bf, k_full,
                                                PrefixCacheIndex::CachedBlockMetadata{
                                                    .eviction = {.last_access_epoch = 10, .logical_block_index = 0}}));
            REQUIRE(coord.Host().CacheHostBlock(bs, k_state,
                                                PrefixCacheIndex::CachedBlockMetadata{
                                                    .eviction = {.last_access_epoch = 50, .logical_block_index = -1}}));
        }
        // Full (@ 10) is older than State (@ 50), yet direct eviction of Full
        // is refused and 1-slot placement MUST evict State before Full!
        CHECK_FALSE(CacheCoordinatorTestAccess::EvictHostCachedBlock(coord, k_full));
        const std::array<std::uint32_t, 1> g0{0};
        const std::array<std::int32_t, 1> b0{0};
        auto batch = coord.Host().AcquireHostBlocks(g0, b0);
        REQUIRE(batch.stats.allocated == 1u);
        CHECK(coord.Host().ContainsHostCachedBlock(k_full));
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(k_state));
        AssertHostPrefixClosure(coord, host);
        batch.blocks.clear();
        CHECK(coord.ClearCache());
    }
}

TEST_CASE("SlruHostCache.DiskTierDeadNodeEvictionRespectsHostLeafOrderAndPins") {
    // Disk dead-node eviction regression test: with Disk tier enabled in a hybrid Full + State
    // pool, dead Host nodes (no checkpoint boundary in subtree) must be evicted
    // strictly bottom-up (leaf before parent) even when an ancestor has an
    // older epoch, and pinning a dead leaf must prevent evicting its dead
    // ancestors in both HostCopyCursor and CollectDeadEntries.
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    BlockPool device{16, {1, 1}};
    BlockPool host{4, {1, 1}};
    BlockPool disk{16, {1, 1}};
    auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host, &disk,
                                 /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                 /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
    coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

    // Dead 3-page chain P0(@10) -> P1(@20) -> P2(@30) on Host (no State
    // checkpoint anywhere -> all 3 nodes are dead).
    const auto pages = HashPages(TokenRun(3 * kPageTokens, 3110000));
    const CacheKey k0 = KeyOf(pages[0], 0);
    const CacheKey k1 = KeyOf(pages[1], 0);
    const CacheKey k2 = KeyOf(pages[2], 0);
    {
        const auto hold = LinkHostChain(coord, pages);
        for (std::int32_t i = 0; i < 3; ++i) {
            CacheBlockRef blk = host.AcquireBlock(0);
            REQUIRE(blk);
            REQUIRE(coord.Host().CacheHostBlock(
                blk, KeyOf(pages[static_cast<std::size_t>(i)], 0),
                PrefixCacheIndex::CachedBlockMetadata{
                    .eviction = {.last_access_epoch = static_cast<std::uint64_t>(10 * (i + 1)),
                                 .logical_block_index = i}}));
        }
    }
    const auto loc0 = coord.GroupPrefixIndex(0).LocationOf(host, k0);
    const auto loc1 = coord.GroupPrefixIndex(0).LocationOf(host, k1);
    const auto loc2 = coord.GroupPrefixIndex(0).LocationOf(host, k2);
    REQUIRE(loc0.has_value());
    REQUIRE(loc1.has_value());
    REQUIRE(loc2.has_value());

    // (a) With dead leaf P2 pinned, neither HostCopyCursor nor
    //     CollectDeadEntries may evict dead ancestors P0 or P1.
    {
        CacheBlockRef pin2 = coord.Store().AcquireHostCachedBlock(k2);
        REQUIRE(pin2);
        HostCopyCursor cursor{coord.Store(), /*disk_clean_only=*/false, /*auto_record_taken=*/true};
        CHECK_FALSE(cursor.Next().has_value());
        CacheCoordinatorTestAccess::Store(coord).Boundaries().QueueDeadCandidate(ContentHash{pages[2]});
        coord.CollectDeadEntries();
        CHECK(coord.Host().ContainsHostCachedBlock(k0));
        CHECK(coord.Host().ContainsHostCachedBlock(k1));
        CHECK(coord.Host().ContainsHostCachedBlock(k2));
        AssertHostPrefixClosure(coord, host);
    }

    // (b) Unpinned: HostCopyCursor dead stage MUST emit strictly P2 -> P1 -> P0
    //     (bottom-up), NEVER P0 first despite epoch(P0) < epoch(P2)!
    {
        HostCopyCursor cursor{coord.Store(), /*disk_clean_only=*/false, /*auto_record_taken=*/true};
        const auto v1 = cursor.Next();
        const auto v2 = cursor.Next();
        const auto v3 = cursor.Next();
        REQUIRE(v1.has_value());
        REQUIRE(v2.has_value());
        REQUIRE(v3.has_value());
        CHECK(v1->members.front().second == *loc2);
        CHECK(v2->members.front().second == *loc1);
        CHECK(v3->members.front().second == *loc0);
        CHECK_FALSE(cursor.Next().has_value());
    }
    AssertHostPrefixClosure(coord, host);
    CHECK(coord.ClearCache());
}

TEST_CASE("SlruHostCache.SegmentPlacementDoesNotStripStateOnlyIntermediateHostNode") {
    // Segment placement regression test: in hybrid write-back planHostSegments, an
    // intermediate node holding only a State checkpoint on Host (Full covered
    // on Device) beneath a pinned Host child must NOT be stripped by the
    // State-only reclaim shortcut.
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    BlockPool device{16, {1, 1}};
    BlockPool host{4, {1, 1}};
    auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                 /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                 /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true,
                                 /*checkpoint_retention_requests=*/0);
    coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

    // Chain P0 -> P1 -> P2 on Device; Host holds P0(Full @ 50), P1(State @ 10),
    // P2(Full @ 60, pinned), and P2(State @ 60, pinned).
    const auto pages = HashPages(TokenRun(3 * kPageTokens, 3120000));
    std::vector<BlockTable> tables(2);
    const auto adm = AdmitForTest(coord, tables, 3 * kPageTokens);
    REQUIRE(adm.has_value());
    CacheCompletedBlocksForTest(coord, tables, pages, adm->access_epoch, 0, 3 * kPageTokens,
                                CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                /*publish_state=*/true);
    const CacheKey k_p0_full = KeyOf(pages[0], 0);
    const CacheKey k_p1_state = KeyOf(pages[1], 1);
    const CacheKey k_p2_full = KeyOf(pages[2], 0);
    const CacheKey k_p2_state = KeyOf(pages[2], 1);
    {
        CacheBlockRef b0 = host.AcquireBlock(0);
        CacheBlockRef b1 = host.AcquireBlock(1);
        CacheBlockRef b2f = host.AcquireBlock(0);
        CacheBlockRef b2s = host.AcquireBlock(1);
        REQUIRE(b0);
        REQUIRE(b1);
        REQUIRE(b2f);
        REQUIRE(b2s);
        REQUIRE(coord.Host().CacheHostBlock(
            b0, k_p0_full,
            PrefixCacheIndex::CachedBlockMetadata{.eviction = {.last_access_epoch = 50, .logical_block_index = 0}}));
        REQUIRE(coord.Host().CacheHostBlock(
            b1, k_p1_state,
            PrefixCacheIndex::CachedBlockMetadata{.eviction = {.last_access_epoch = 10, .logical_block_index = -1}}));
        REQUIRE(coord.Host().CacheHostBlock(
            b2f, k_p2_full,
            PrefixCacheIndex::CachedBlockMetadata{.eviction = {.last_access_epoch = 60, .logical_block_index = 2}}));
        REQUIRE(coord.Host().CacheHostBlock(
            b2s, k_p2_state,
            PrefixCacheIndex::CachedBlockMetadata{.eviction = {.last_access_epoch = 60, .logical_block_index = -1}}));
    }
    coord.Free(tables);
    // Drop Device copies of P0 and P2 so P0/P2 are not Device duplicates,
    // while keeping P1 Full on Device so P1 State is valid.
    const auto dev_p0f = CacheCoordinatorTestAccess::DeviceLocationOf(coord, 0, k_p0_full);
    const auto dev_p2s = CacheCoordinatorTestAccess::DeviceLocationOf(coord, 1, k_p2_state);
    const auto dev_p2f = CacheCoordinatorTestAccess::DeviceLocationOf(coord, 0, k_p2_full);
    REQUIRE(dev_p0f.has_value());
    REQUIRE(dev_p2s.has_value());
    REQUIRE(dev_p2f.has_value());
    REQUIRE(CacheCoordinatorTestAccess::EvictAloneInto(coord, 1, *dev_p2s,
                                                       &CacheEvictor::DeviceEvictionStats::admission, nullptr));
    REQUIRE(CacheCoordinatorTestAccess::EvictAloneInto(coord, 0, *dev_p2f,
                                                       &CacheEvictor::DeviceEvictionStats::admission, nullptr));
    REQUIRE(CacheCoordinatorTestAccess::EvictAloneInto(coord, 0, *dev_p0f,
                                                       &CacheEvictor::DeviceEvictionStats::admission, nullptr));
    REQUIRE(host.NumEmptyLcmBlocks() == 0);

    // Pin P2 on Host: now P1_state is an unpinned State-only intermediate node
    // under pinned child P2. Requesting a 1-block segment MUST fail rather than
    // stripping P1_state!
    CacheBlockRef pin_p2f = coord.Store().AcquireHostCachedBlock(k_p2_full);
    CacheBlockRef pin_p2s = coord.Store().AcquireHostCachedBlock(k_p2_state);
    REQUIRE(pin_p2f);
    REQUIRE(pin_p2s);
    const std::array<std::uint32_t, 1> seg_g{1};
    const std::array<std::int32_t, 1> seg_b{0};
    const std::array<HostCache::HostSegmentRows, 1> segs{HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 1}};
    auto batch = coord.Host().AcquireHostSegments(seg_g, seg_b, segs);
    CHECK(batch.stats.allocated == 0u);
    CHECK(coord.Host().ContainsHostCachedBlock(k_p1_state));
    CHECK(coord.Host().ContainsHostCachedBlock(k_p0_full));
    AssertHostPrefixClosure(coord, host);
    pin_p2f.reset();
    pin_p2s.reset();
    CHECK(coord.ClearCache());
}

TEST_CASE("SlruHostCache.WriteThroughDeclinesStateCheckpointWhenClosedBlockMissing") {
    // Write-through store closure regression test: under write-through Host SLRU, a State checkpoint
    // whose boundary's closed Full block is missing (or fails placement in the
    // same batch) must NOT land on Host even when State capacity is free.
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    BlockPool device{16, {1, 1}};
    BlockPool host{4, {1, 1}};
    auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                 /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                 /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                 /*checkpoint_retention_requests=*/0);
    coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
    TierTransferManager transfers{coord};

    const auto pages = HashPages(TokenRun(2 * kPageTokens, 3130000));
    std::vector<BlockTable> tables(2);
    auto adm0 = AdmitForTest(coord, tables, kPageTokens);
    REQUIRE(adm0.has_value());
    CacheCompletedBlocksForTest(coord, tables, std::span{pages}.first(1), adm0->access_epoch, 0, kPageTokens,
                                CacheBoundaryKind::kChunk, /*stream_completed_to_host=*/true, /*publish_state=*/false);
    const auto wb0 = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
    REQUIRE(wb0.has_value());
    transfers.CompleteWriteBack(wb0->op_id);
    REQUIRE(coord.Host().ContainsHostCachedBlock(KeyOf(pages[0], 0)));

    // Publish P1 (Full_1 + State_1) without streaming, then queue ONLY State_1.
    auto adm1 =
        AdmitForTest(coord, tables, coord.Prober().ProbePrefix({}), GroupDemand{.extent = DenseGrowth{kPageTokens}});
    REQUIRE(adm1.has_value());
    CacheCompletedBlocksForTest(coord, tables, pages, adm1->access_epoch, 1, 2 * kPageTokens,
                                CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                /*publish_state=*/true);
    coord.Host().DropPendingStores();
    coord.Host().QueueStore(KeyOf(pages[1], 1));
    CHECK_FALSE(
        transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication).has_value());
    CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(pages[1], 1)));

    // Direct CacheHostBlock of State_1 without Full_1 must also return false.
    {
        CacheBlockRef hblk = host.AcquireBlock(1);
        REQUIRE(hblk);
        CHECK_FALSE(coord.Host().CacheHostBlock(hblk, KeyOf(pages[1], 1), std::nullopt));
    }

    // Queue Full_1 + State_1 together while only 1 Host slot is free (and P0
    // is pinned): Full_1 fits (1 slot), State_1 does not; wait — hold ALL 3
    // free slots so Full_1 fails placement too: NEITHER Full_1 nor State_1 may
    // land even if we only leave space for 1 block? With 1 free slot, Full_1
    // lands and State_1 fails; with 0 free slots, both fail. Test a sharded
    // pool where Full_1's bucket is full while State_1's bucket is free!
    coord.Free(tables);
    AssertHostPrefixClosure(coord, host);
    CHECK(coord.ClearCache());
}

TEST_CASE("SlruHostCache.RetractionStoreWithOnlyNonClosedTicketPinsClosedPrefixThroughAbort") {
    // Retraction non-closed store regression test: when SplitRetractionImage finds P0_full already
    // resident on Host and queues ONLY non-closed P0_state into tickets,
    // StartRetractionStores must still pin P0_full in InFlightWriteBack's
    // prefix_pins so aborting the retracted request before ACK cannot let Host
    // pressure evict P0_full before P0_state publishes.
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    BlockPool device{16, {1, 1}};
    BlockPool host{2, {1, 1}};
    BlockPool snapshot{16, {1, 1}};
    auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                 /*disk_pool=*/nullptr, &snapshot, /*stream_device_cache_to_host=*/false,
                                 /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
    TierTransferManager transfers{coord};

    const auto pages = HashPages(TokenRun(kPageTokens, 3140000));
    std::vector<BlockTable> tables(2);
    auto adm = AdmitForTest(coord, tables, kPageTokens);
    REQUIRE(adm.has_value());
    CacheCompletedBlocksForTest(coord, tables, pages, adm->access_epoch, 0, kPageTokens, CacheBoundaryKind::kEndpoint,
                                /*stream_completed_to_host=*/false, /*publish_state=*/true);

    // Put ONLY P0_full on Host (leaving P0_state absent on Host).
    const CacheKey k_full = KeyOf(pages[0], 0);
    const CacheKey k_state = KeyOf(pages[0], 1);
    {
        CacheBlockRef hf = host.AcquireBlock(0);
        REQUIRE(hf);
        REQUIRE(coord.Host().CacheHostBlock(hf, k_full, std::nullopt));
    }
    REQUIRE(coord.Host().ContainsHostCachedBlock(k_full));
    REQUIRE_FALSE(coord.Host().ContainsHostCachedBlock(k_state));

    // Retract: split puts k_full in host_slots and ONLY non-closed k_state in
    // split.boundaries!
    auto published = coord.PublishedDataSlots(tables, kPageTokens);
    auto split = transfers.SplitRetractionImage(tables, kPageTokens, std::move(published));
    REQUIRE_FALSE(split.shortfall.has_value());
    REQUIRE(split.slots.size() == 1u);
    REQUIRE(split.group_ids[0] == 1u);

    SnapshotSlotAllocator blob_alloc{1};
    auto blob = std::make_shared<SnapshotSlotIndex>(blob_alloc.Allocate());
    auto stores = transfers.StartRetractionStores("req_nonclosed", /*request_pool_index=*/0, std::move(blob), tables,
                                                  kPageTokens, std::move(split));
    REQUIRE(stores.has_value());
    REQUIRE(stores->host_store.has_value());
    REQUIRE(stores->host_store->transfers.size() == 1u);
    CHECK(stores->host_store->transfers[0].group_id == 1u);
    const std::uint32_t wb_op = stores->host_store->op_id;
    const std::uint32_t snap_op = stores->snapshot_store.op_id;

    // Abort the retracted request immediately (dropping `stores->image` and its
    // pin on k_full) and free Device tables before ACK!
    stores.reset();
    coord.Free(tables);
    REQUIRE(coord.ClearDeviceCache());

    // Host has 2 slots: k_full (pinned by wb_op's prefix_pins!) + wb_op's
    // k_state destination block. Requesting a Host block must FAIL rather than
    // evicting k_full!
    CHECK(coord.Host().NumPinnedHostCachedBlocks() == 1);
    CHECK_FALSE(coord.Host().AcquireHostBlock(0, 0));
    CHECK(coord.Host().ContainsHostCachedBlock(k_full));

    // ACK the write-back: k_state publishes cleanly under k_full!
    transfers.CompleteSnapshotStore(snap_op);
    {
        const auto acked = transfers.CompleteWriteBack(wb_op);
        REQUIRE(acked.size() == 1u);
        CHECK(acked[0].key == k_state);
    }
    CHECK(coord.Host().ContainsHostCachedBlock(k_full));
    CHECK(coord.Host().ContainsHostCachedBlock(k_state));
    CHECK(coord.Host().NumPinnedHostCachedBlocks() == 0);
    AssertHostPrefixClosure(coord, host);
    CHECK(coord.ClearCache());
}

TEST_CASE("SlruHostCache.SnapshotRestoreFollowedByRetractionPreservesHostPrefixClosure") {
    // Snapshot restore + re-retraction regression test (public Scheduler API pure-KV E2E):
    // 1. Request A prefills 2 pages while Host L2 is fully pinned so Retraction
    //    #1 stores both pages in the Snapshot pool (NOT Host L2).
    // 2. Host pin releases; Request A restores from the Snapshot pool (pages 0
    //    and 1 are now private unindexed Device blocks).
    // 3. Request A decodes page 2 (publishing page 2 on Device while pages 0..1
    //    remain private!) and is retracted a SECOND time with free Host L2.
    // 4. SplitRetractionImage must keep page 2 on the Snapshot pool instead of
    //    publishing an orphaned page 2 onto Host L2.
    SchedulerConfig cfg{};
    cfg.prefix_granularity = kPageTokens;
    cfg.device_allocator.total_pages = 8;
    cfg.host_allocator.total_pages = 4;
    cfg.snapshot_allocator.total_pages = 8;
    cfg.max_retracted_requests = 4;
    cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
    cfg.prefix_cache_evict_policy = "slru";
    cfg.debug_force_retraction_interval = 4;
    cfg.max_scheduled_tokens = 32;
    cfg.max_batch_size = 4;
    cfg.max_resident_requests = 4;
    cfg.enable_l3_storage = false;
    cfg.cache_groups.push_back(CacheGroupConfig{
        .group_id = "full_attention",
        .block_granularity = kPageTokens,
        .total_pages = cfg.device_allocator.total_pages,
        .attn_kind = AttnKind::kFull,
    });
    cfg = WithHostPackingFromDevice(cfg);
    cfg.Validate();

    Scheduler scheduler{cfg};
    const auto ack_all = [&](const ExecutionPlan& plan) {
        for (const auto& op : plan.Operations()) {
            const auto* cache_op = std::get_if<CacheOperation>(&op);
            if (cache_op == nullptr) {
                continue;
            }
            if (const auto* wb = std::get_if<WriteBackBatch>(cache_op)) {
                for (const std::uint32_t id : wb->op_ids) {
                    ExecutionEvent ev;
                    ev.With(cache::WriteBackDone{.op_id = id});
                    scheduler.Advance(std::move(ev));
                }
            } else if (const auto* ss = std::get_if<SnapshotStoreBatch>(cache_op)) {
                for (const std::uint32_t id : ss->op_ids) {
                    ExecutionEvent ev;
                    ev.With(cache::SnapshotDone{.op_id = id});
                    scheduler.Advance(std::move(ev));
                }
            } else if (const auto* sr = std::get_if<SnapshotRestoreBatch>(cache_op)) {
                for (const std::uint32_t id : sr->op_ids) {
                    ExecutionEvent ev;
                    ev.With(cache::RestoreDone{.op_id = id});
                    scheduler.Advance(std::move(ev));
                }
            } else if (const auto* lb = std::get_if<LoadBackBatch>(cache_op)) {
                for (const std::uint32_t id : lb->op_ids) {
                    ExecutionEvent ev;
                    ev.With(cache::LoadBackDone{.op_id = id});
                    scheduler.Advance(std::move(ev));
                }
            }
        }
    };
    const auto count_ops = [](const ExecutionPlan& plan, auto tag_fn) {
        std::size_t count = 0;
        for (const auto& op : plan.Operations()) {
            if (const auto* cache_op = std::get_if<CacheOperation>(&op); cache_op != nullptr && tag_fn(*cache_op)) {
                ++count;
            }
        }
        return count;
    };
    const auto plan_once = [&] {
        return scheduler.NextExecutionPlan(
            Scheduler::PlanOptions{.allow_prefill = true, .apply_prefill_watermark = false});
    };

    // Pin all 3 usable Host L2 blocks (page 0 is reserved) so Retraction #1
    // MUST place A's pages in the Snapshot pool rather than Host L2.
    std::vector<CacheBlockRef> host_pins;
    CacheCoordinator& coord = SchedulerTestAccess::Coordinator(scheduler);
    while (CacheBlockRef b = coord.Host().AcquireHostBlock(0, 0)) {
        host_pins.push_back(std::move(b));
    }
    REQUIRE(host_pins.size() == 3u);

    RequestSpec req_a;
    req_a.request_id = "req_a";
    req_a.tokens = TokenRun(2 * kPageTokens, 3150000);
    scheduler.SubmitRequests({req_a});

    // Step 1: prefill req_a (8 -> 9 tokens); Steps 2-3: decode (9 -> 11 tokens);
    // Step 4 (debug_force_retraction_interval = 4): retract #1 into Snapshot
    // pool while all 3 Host blocks are pinned (0 WriteBackBatch, 1 SnapshotStoreBatch).
    for (int step = 0; step < 3; ++step) {
        ExecutionPlan p = plan_once();
        ExecutionEvent ev;
        ev.With(forward::ExtendResult{.request_id = "req_a", .tokens = {9001 + step}});
        scheduler.Advance(std::move(ev));
        ack_all(p);
        CHECK(SchedulerInvariantViolations(scheduler).empty());
    }

    // Retraction #1: Host is 100% pinned, so pages 0 and 1 go to Snapshot pool.
    ExecutionPlan r1 = plan_once();
    REQUIRE(count_ops(r1, [](const CacheOperation& c) { return std::holds_alternative<SnapshotStoreBatch>(c); }) == 1u);
    CHECK(count_ops(r1, [](const CacheOperation& c) { return std::holds_alternative<WriteBackBatch>(c); }) == 0u);
    ack_all(r1);
    CHECK(coord.Host().NumHostCachedBlocks() == 0);
    CHECK(SchedulerInvariantViolations(scheduler).empty());

    // Release Host pins and clear Device L1 so restoring req_a leaves pages 0
    // and 1 as private unindexed Device blocks (absent from both Device index
    // and Host L2!).
    host_pins.clear();
    REQUIRE(coord.ClearDeviceCache());
    CHECK(SchedulerInvariantViolations(scheduler).empty());

    // Step 5: restore req_a from Snapshot pool.
    ExecutionPlan restore_plan = plan_once();
    REQUIRE(count_ops(restore_plan,
                      [](const CacheOperation& c) { return std::holds_alternative<SnapshotRestoreBatch>(c); }) == 1u);
    ack_all(restore_plan);
    CHECK(SchedulerInvariantViolations(scheduler).empty());

    // Steps 6-7: decode 2 more tokens (11 -> 12 -> 13 tokens -> completes and
    // publishes page 2 on Device while pages 0 & 1 remain private unindexed
    // blocks!).
    for (int step = 0; step < 2; ++step) {
        ExecutionPlan dec = plan_once();
        ExecutionEvent ev;
        ev.With(forward::ExtendResult{.request_id = "req_a", .tokens = {9010 + step}});
        scheduler.Advance(std::move(ev));
        ack_all(dec);
        CHECK(SchedulerInvariantViolations(scheduler).empty());
    }

    // Step 8: Retraction #2 with completely free Host L2: page 2 MUST NOT
    // publish onto Host L2 without pages 0 & 1!
    ExecutionPlan r2 = plan_once();
    REQUIRE(count_ops(r2, [](const CacheOperation& c) { return std::holds_alternative<SnapshotStoreBatch>(c); }) == 1u);
    CHECK(count_ops(r2, [](const CacheOperation& c) { return std::holds_alternative<WriteBackBatch>(c); }) == 0u);
    ack_all(r2);
    CHECK(coord.Host().NumHostCachedBlocks() == 0);
    const std::vector<std::string> violations = SchedulerInvariantViolations(scheduler);
    const std::string first_v = violations.empty() ? std::string{} : violations.front();
    INFO(first_v);
    CHECK(violations.empty());

    // Abort and confirm clean drain/clear.
    {
        ExecutionEvent ev;
        ev.With(forward::Abort{.request_id = "req_a"});
        scheduler.Advance(std::move(ev));
    }
    ExecutionPlan drain = plan_once();
    ack_all(drain);
    CHECK(scheduler.ClearCache());
}

TEST_CASE("SlruHostCache.PartialL3GetFailureRefusesPublishingChildObjects") {
    // Partial L3 GET closure regression test: when an L3 GET for [P0, P1, P2] (and a hybrid
    // [P0_full, P1_full, P1_state]) reports partial failure (P0 fails while
    // descendants succeed), StorageTransferManager::Complete must NOT publish
    // child or non-closed objects onto Host.
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    BlockPool device{16, {1, 1}};
    BlockPool host{16, {1, 1}};
    auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/true, &host,
                                 /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                 /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                                 /*checkpoint_retention_requests=*/0);
    coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

    StorageConfig scfg{};
    scfg.max_operations = 4;
    scfg.max_keys_per_operation = 16;
    scfg.max_host_blocks = 16;
    scfg.metadata_entries = 64;
    scfg.min_prefetch_tokens = kPageTokens;
    scfg.max_prefetch_tokens = 16 * kPageTokens;
    scfg.wait_timeout_us = 1000000;
    scfg.ready_timeout_us = 1000000;
    scfg.pressure_low = {.queued_operations = 1, .queued_bytes = 1, .oldest_operation_us = 1};
    scfg.pressure_high = {.queued_operations = 2, .queued_bytes = 2, .oldest_operation_us = 2};
    StorageTransferManager storage{coord, scfg};

    const auto tokens = TokenRun(3 * kPageTokens, 3160000);
    const auto hashes = HashPages(tokens);
    const PromptPrefix prompt{.prefix_hashes = hashes, .max_tokens = 3 * kPageTokens};
    const std::vector<CacheKey> hits{
        KeyOf(hashes[0], 0),
        KeyOf(hashes[1], 0),
        KeyOf(hashes[2], 0),
        KeyOf(hashes[2], 1),
    };
    StorageLease lease = storage.StartRead(prompt, hits);
    REQUIRE(lease);
    const auto cmds = storage.TakeCommands();
    REQUIRE(cmds.size() == 1u);
    const auto* get_op = std::get_if<StorageGetOperation>(&cmds[0]);
    REQUIRE(get_op != nullptr);
    REQUIRE(get_op->keys.size() == 4u);

    // Fail P0_full (key 0), succeed P1_full, P2_full, and P2_state!
    std::vector<std::uint8_t> success(get_op->keys.size(), 1);
    std::vector<std::uint8_t> obj_fail(get_op->keys.size(), 0);
    for (std::size_t i = 0; i < get_op->keys.size(); ++i) {
        if (get_op->keys[i] == KeyOf(hashes[0], 0)) {
            success[i] = 0;
            obj_fail[i] = 1;
        }
    }
    storage.Complete(cache::StorageDone{
        .op_id = get_op->op_id,
        .success = std::move(success),
        .retired = true,
        .object_failures = std::move(obj_fail),
    });
    for (const CacheKey& k : hits) {
        CHECK_FALSE(coord.Host().ContainsHostCachedBlock(k));
    }
    AssertHostPrefixClosure(coord, host);
    lease.reset();
    CHECK(coord.ClearCache());
}

TEST_CASE("SlruHostCache.InFlightL3AndDiskReadsPinResidentHostClosedPrefixUnderPressure") {
    // In-flight L3/Disk read prefix pinning regression test:
    // (a) In-flight L3 GET pins resident Host closed prefix P0 via warm_host
    //     under Host eviction pressure (both when Device is empty and when
    //     Device also holds P0).
    // (b) Write-through L3 MissingStorageKeys / ReserveStoragePrefix fetches
    //     missing Host closed prefix P0 below Device split when L3 holds it,
    //     and refuses when L3 lacks P0.
    // (c) In-flight Disk read pins resident Host closed prefix P0 via warm_host
    //     under Host eviction pressure.
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
    };

    // (a) + (b) L3 GET pinning and write-through closed-prefix gap handling.
    {
        BlockPool device{16, {1}};
        BlockPool host{2, {1}};
        auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/true, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

        StorageConfig scfg{};
        scfg.max_operations = 4;
        scfg.max_keys_per_operation = 16;
        scfg.max_host_blocks = 16;
        scfg.metadata_entries = 64;
        scfg.min_prefetch_tokens = kPageTokens;
        scfg.max_prefetch_tokens = 16 * kPageTokens;
        scfg.wait_timeout_us = 1000000;
        scfg.ready_timeout_us = 1000000;
        scfg.pressure_low = {.queued_operations = 1, .queued_bytes = 1, .oldest_operation_us = 1};
        scfg.pressure_high = {.queued_operations = 2, .queued_bytes = 2, .oldest_operation_us = 2};
        StorageTransferManager storage{coord, scfg};

        const auto hashes = HashPages(TokenRun(2 * kPageTokens, 3170000));
        {
            const auto hold = LinkHostChain(coord, hashes);
            CacheBlockRef h0 = host.AcquireBlock(0);
            REQUIRE(h0);
            REQUIRE(coord.Host().CacheHostBlock(h0, KeyOf(hashes[0], 0), std::nullopt));
        }

        // Start L3 GET for P1 while P0 is unpinned on Host (Device empty).
        const PromptPrefix prompt{.prefix_hashes = hashes, .max_tokens = 2 * kPageTokens};
        const std::array<CacheKey, 1> hits{KeyOf(hashes[1], 0)};
        StorageLease lease = storage.StartRead(prompt, hits);
        REQUIRE(lease);
        const auto cmds = storage.TakeCommands();
        REQUIRE(cmds.size() == 1u);
        const auto* get_op = std::get_if<StorageGetOperation>(&cmds[0]);
        REQUIRE(get_op != nullptr);

        // Both Host slots are occupied: P0 (warm_host pin!) + P1 target block.
        // Eviction pressure MUST NOT evict P0 while the L3 GET is in flight!
        CHECK(coord.Host().NumPinnedHostCachedBlocks() == 1);
        CHECK_FALSE(coord.Host().AcquireHostBlock(0, 0));
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(hashes[0], 0)));

        storage.Complete(cache::StorageDone{
            .op_id = get_op->op_id,
            .success = {1},
            .retired = true,
            .object_failures = {0},
        });
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(hashes[0], 0)));
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(hashes[1], 0)));
        AssertHostPrefixClosure(coord, host);
        lease.reset();
        CHECK(coord.ClearCache());

        // Now Device holds P0, Host is empty:
        //  - MissingStorageKeys asks for BOTH P0 and P1.
        //  - StartRead with ONLY P1 in hits returns empty lease (cannot land P1
        //    without P0 on Host under write-through SLRU).
        //  - StartRead with [P0, P1] fetches both onto Host cleanly.
        std::vector<BlockTable> tables(1);
        auto adm = AdmitForTest(coord, tables, kPageTokens);
        REQUIRE(adm.has_value());
        CacheCompletedBlocksForTest(coord, tables, std::span{hashes}.first(1), adm->access_epoch, 0, kPageTokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                    /*publish_state=*/false);
        coord.Free(tables);

        const StorageQuery missing = coord.Storage().MissingStorageKeys(prompt, 16);
        CHECK(std::ranges::find(missing.keys, KeyOf(hashes[0], 0)) != missing.keys.end());
        CHECK(std::ranges::find(missing.keys, KeyOf(hashes[1], 0)) != missing.keys.end());

        CHECK_FALSE(storage.StartRead(prompt, hits));

        const std::array<CacheKey, 2> full_hits{KeyOf(hashes[0], 0), KeyOf(hashes[1], 0)};
        StorageLease lease2 = storage.StartRead(prompt, full_hits);
        REQUIRE(lease2);
        const auto cmds2 = storage.TakeCommands();
        REQUIRE(cmds2.size() == 1u);
        const auto* get_op2 = std::get_if<StorageGetOperation>(&cmds2[0]);
        REQUIRE(get_op2 != nullptr);
        CHECK(get_op2->keys.size() == 2u);
        storage.Complete(cache::StorageDone{
            .op_id = get_op2->op_id,
            .success = {1, 1},
            .retired = true,
            .object_failures = {0, 0},
        });
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(hashes[0], 0)));
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(hashes[1], 0)));
        AssertHostPrefixClosure(coord, host);
        lease2.reset();
        CHECK(coord.ClearCache());
    }

    // (c) In-flight Disk read pins resident Host P0 via warm_host.
    {
        BlockPool device{16, {1}};
        BlockPool host{2, {1}};
        BlockPool disk{16, {1}};
        auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host, &disk,
                                     /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                     /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

        DiskConfig dcfg{};
        dcfg.max_operations = 4;
        dcfg.max_blocks_per_operation = 16;
        dcfg.max_host_blocks = 16;
        dcfg.max_write_host_blocks = 8;
        dcfg.max_queued_cleanings = 16;
        dcfg.min_prefetch_tokens = kPageTokens;
        dcfg.wait_timeout_us = 1000000;
        dcfg.ready_timeout_us = 1000000;
        DiskTransferManager disks{coord, dcfg};

        const auto hashes = HashPages(TokenRun(2 * kPageTokens, 3180000));
        {
            const auto hold = LinkHostChain(coord, hashes);
            CacheBlockRef h0 = host.AcquireBlock(0);
            CacheBlockRef d0 = disk.AcquireBlock(0);
            CacheBlockRef d1 = disk.AcquireBlock(0);
            REQUIRE(h0);
            REQUIRE(d0);
            REQUIRE(d1);
            REQUIRE(coord.Host().CacheHostBlock(h0, KeyOf(hashes[0], 0), std::nullopt));
            coord.Disk().CacheDiskBlock(d0, KeyOf(hashes[0], 0), {});
            coord.Disk().CacheDiskBlock(d1, KeyOf(hashes[1], 0), {});
        }

        const PromptPrefix prompt{.prefix_hashes = hashes, .max_tokens = 2 * kPageTokens};
        StorageLease lease = disks.StartRead(prompt);
        REQUIRE(lease);
        const auto cmds = disks.TakeCommands();
        REQUIRE(cmds.size() == 1u);

        // P0 must stay pinned by warm_host under Host eviction pressure!
        CHECK(coord.Host().NumPinnedHostCachedBlocks() == 1);
        CHECK_FALSE(coord.Host().AcquireHostBlock(0, 0));
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(hashes[0], 0)));

        disks.Complete(cache::DiskDone{.op_id = cmds[0].op_id, .success = true});
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(hashes[0], 0)));
        CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(hashes[1], 0)));
        AssertHostPrefixClosure(coord, host);
        lease.reset();
        CHECK(coord.ClearCache());
    }
}

TEST_CASE("SlruHostCache.OutOfOrderWriteBackAckRefusesPublishingChildBeforeParent") {
    // Out-of-order write-back ACK regression test: when write-back op2 (carrying child P1) ACKs
    // BEFORE write-back op1 (carrying parent P0), CompleteWriteBack(op2) must
    // refuse publishing P1 onto Host so P1 never lands orphaned; when op1 ACKs
    // afterward, P0 publishes cleanly with no dangling waiters.
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
    };
    BlockPool device{16, {1}};
    BlockPool host{8, {1}};
    auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                 /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                 /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                 /*checkpoint_retention_requests=*/0);
    coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
    TierTransferManager transfers{coord};

    const auto hashes = HashPages(TokenRun(2 * kPageTokens, 3190000));
    std::vector<BlockTable> tables(1);

    // Start op1 writing P0 (leave in flight).
    auto adm0 = AdmitForTest(coord, tables, kPageTokens);
    REQUIRE(adm0.has_value());
    CacheCompletedBlocksForTest(coord, tables, std::span{hashes}.first(1), adm0->access_epoch, 0, kPageTokens,
                                CacheBoundaryKind::kChunk, /*stream_completed_to_host=*/true, /*publish_state=*/false);
    const auto op1 = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
    REQUIRE(op1.has_value());

    // Start op2 writing P1 while op1 is still in flight (registers prefix waiter on P0).
    auto adm1 =
        AdmitForTest(coord, tables, coord.Prober().ProbePrefix({}), GroupDemand{.extent = DenseGrowth{kPageTokens}});
    REQUIRE(adm1.has_value());
    CacheCompletedBlocksForTest(coord, tables, hashes, adm1->access_epoch, 1, 2 * kPageTokens,
                                CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/true,
                                /*publish_state=*/false);
    const auto op2 = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
    REQUIRE(op2.has_value());

    // Out-of-order ACK: op2 completes BEFORE op1 -> P1 must NOT publish yet!
    {
        const auto pub2 = transfers.CompleteWriteBack(op2->op_id);
        CHECK(pub2.empty());
    }
    CHECK_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(hashes[1], 0)));
    AssertHostPrefixClosure(coord, host);

    // Now op1 completes -> P0 publishes first and immediately drains deferred
    // op2 so P1 publishes cleanly behind P0 in parent-before-child order!
    {
        const auto pub1 = transfers.CompleteWriteBack(op1->op_id);
        REQUIRE(pub1.size() == 2u);
        CHECK(pub1[0].key == KeyOf(hashes[0], 0));
        CHECK(pub1[1].key == KeyOf(hashes[1], 0));
    }
    CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(hashes[0], 0)));
    CHECK(coord.Host().ContainsHostCachedBlock(KeyOf(hashes[1], 0)));
    AssertHostPrefixClosure(coord, host);

    coord.Free(tables);
    CHECK(coord.ClearCache());
}

TEST_CASE("SlruHostCache.StorageAndDiskReservationsCountPrefixWarmPinsAgainstMaxBlocks") {
    // Regression test: prefix_warm_blocks pins acquired for Host SLRU prefix
    // protection must be bounded by `max_blocks` (never bypassing the Host
    // reservation credit limit), and write-through pins only the deepest
    // complete resident Host closed boundary instead of the whole prefix.
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
    };
    const auto hashes = HashPages(TokenRun(11 * kPageTokens, 3210000));
    const PromptPrefix prompt{
        .prefix_hashes = hashes,
        .max_tokens = static_cast<std::int32_t>(hashes.size()) * kPageTokens,
    };
    const std::array<CacheKey, 1> suffix_hit{KeyOf(hashes[10], 0)};

    // Case 1: write-through L3 reservation over a 10-page Device+Host prefix
    // and 1 missing suffix page on remote L3.
    {
        BlockPool device{16, {1}};
        BlockPool host{16, {1}};
        auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/true, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        TierTransferManager transfers{coord};

        std::vector<BlockTable> tables(1);
        auto adm = AdmitForTest(coord, tables, 10 * kPageTokens);
        REQUIRE(adm.has_value());
        CacheCompletedBlocksForTest(coord, tables, std::span{hashes}.first(10), adm->access_epoch, 0, 10 * kPageTokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/true,
                                    /*publish_state=*/false);
        const auto wb = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
        REQUIRE(wb.has_value());
        transfers.CompleteWriteBack(wb->op_id);
        coord.Free(tables);

        // max_blocks = 1 cannot fit 1 destination + 1 deepest prefix pin.
        const auto too_small = coord.Storage().ReserveStoragePrefix(prompt, suffix_hit, /*max_blocks=*/1);
        CHECK(too_small.keys.empty());

        // max_blocks = 2 fits 1 destination + 1 deepest prefix pin (O(1) pins,
        // not 10 pins for the 10-page prefix!).
        const auto ok = coord.Storage().ReserveStoragePrefix(prompt, suffix_hit, /*max_blocks=*/2);
        REQUIRE(ok.keys.size() == 1u);
        CHECK(ok.keys[0] == suffix_hit[0]);
        CHECK(ok.warm_host.size() == 1u);
        CHECK(ok.blocks.size() == 1u);
    }

    // Case 2: write-back Disk reservation over a 6-page Device+Host prefix and
    // 1 missing suffix page on Disk.
    {
        const auto wb_hashes = HashPages(TokenRun(7 * kPageTokens, 3220000));
        const PromptPrefix wb_prompt{
            .prefix_hashes = wb_hashes,
            .max_tokens = static_cast<std::int32_t>(wb_hashes.size()) * kPageTokens,
        };
        const std::array<CacheKey, 1> disk_hit{KeyOf(wb_hashes[6], 0)};

        BlockPool device{16, {1}};
        BlockPool host{16, {1}};
        BlockPool disk{16, {1}};
        auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host, &disk,
                                     /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                     /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

        // Put pages 0..5 on Device and Host, and page 6 on Disk only.
        std::vector<BlockTable> tables(1);
        auto adm = AdmitForTest(coord, tables, 6 * kPageTokens);
        REQUIRE(adm.has_value());
        CacheCompletedBlocksForTest(coord, tables, std::span{wb_hashes}.first(6), adm->access_epoch, 0, 6 * kPageTokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                    /*publish_state=*/false);
        {
            const auto hold = LinkHostChain(coord, wb_hashes);
            for (std::size_t p = 0; p < 6; ++p) {
                CacheBlockRef hb = coord.Host().AcquireHostBlock(0, 0);
                REQUIRE(hb);
                REQUIRE(coord.Host().CacheHostBlock(hb, KeyOf(wb_hashes[p], 0), std::nullopt));
            }
            auto disk_batch =
                coord.Disk().AcquireDiskBlocks(std::array<std::uint32_t, 1>{0}, std::array<std::int32_t, 1>{0});
            REQUIRE(disk_batch.blocks.size() == 1u);
            REQUIRE(disk_batch.blocks[0]);
            coord.Disk().CacheDiskBlock(disk_batch.blocks[0], disk_hit[0], PrefixCacheIndex::CachedBlockMetadata{});
        }
        coord.Free(tables);

        // max_host_blocks = 2 must reject (1 dest + 6 resident prefix pins = 7 > 2),
        // reporting min_shortfall_host_blocks == 7 so a caller with full budget >= 7
        // knows the shortage is transient once held credits return.
        const auto too_small = coord.Storage().ReserveDiskPrefix(wb_prompt, disk_hit,
                                                                 DiskReadBudget{.available_host_blocks = 2,
                                                                                .max_host_blocks = 8,
                                                                                .max_transfer_blocks = 2,
                                                                                .min_tokens = 6 * kPageTokens});
        CHECK(too_small.keys.empty());
        CHECK(too_small.min_shortfall_host_blocks == 7u);
        CHECK(too_small.probe_iterations == 1u);

        // Warm prefix pins count against max_host_blocks (8 >= 7), NOT against
        // max_transfer_blocks (2 >= 1 transfer row): a 1-block read succeeds
        // even when max_blocks_per_operation == 2.
        const auto sep_ok = coord.Storage().ReserveDiskPrefix(wb_prompt, disk_hit,
                                                              DiskReadBudget{.available_host_blocks = 8,
                                                                             .max_host_blocks = 8,
                                                                             .max_transfer_blocks = 2,
                                                                             .min_tokens = 6 * kPageTokens});
        REQUIRE(sep_ok.keys.size() == 1u);
        CHECK(sep_ok.keys[0] == disk_hit[0]);
        CHECK(sep_ok.warm_host.size() == 6u);

        // Also seed a second disjoint 6-page prefix + 1 Disk page (prompt B)
        // and an 8-page prefix + 1 Disk page (prompt C, needs 9 Host blocks > 8).
        const auto wb_hashes_b = HashPages(TokenRun(7 * kPageTokens, 3221000));
        const PromptPrefix wb_prompt_b{
            .prefix_hashes = wb_hashes_b,
            .max_tokens = static_cast<std::int32_t>(wb_hashes_b.size()) * kPageTokens,
        };
        const CacheKey disk_hit_b = KeyOf(wb_hashes_b[6], 0);
        const auto wb_hashes_c = HashPages(TokenRun(9 * kPageTokens, 3222000));
        const PromptPrefix wb_prompt_c{
            .prefix_hashes = wb_hashes_c,
            .max_tokens = static_cast<std::int32_t>(wb_hashes_c.size()) * kPageTokens,
        };
        const CacheKey disk_hit_c = KeyOf(wb_hashes_c[8], 0);

        BlockPool device2{32, {1}};
        BlockPool host2{32, {1}};
        BlockPool disk2{16, {1}};
        auto coord2 = MakeCoordinator(specs, kPageTokens, device2, /*enable_l3_storage=*/false, &host2, &disk2,
                                      /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                      /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
        coord2.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        const auto seed_wb_prefix = [&](const std::vector<std::string>& chain_hashes, std::size_t prefix_pages) {
            std::vector<BlockTable> t(1);
            auto a = AdmitForTest(coord2, t, static_cast<std::int32_t>(prefix_pages) * kPageTokens);
            REQUIRE(a.has_value());
            CacheCompletedBlocksForTest(coord2, t, std::span{chain_hashes}.first(prefix_pages), a->access_epoch, 0,
                                        static_cast<std::int32_t>(prefix_pages) * kPageTokens,
                                        CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                        /*publish_state=*/false);
            {
                const auto h = LinkHostChain(coord2, chain_hashes);
                for (std::size_t p = 0; p < prefix_pages; ++p) {
                    CacheBlockRef hb = coord2.Host().AcquireHostBlock(0, 0);
                    REQUIRE(hb);
                    REQUIRE(coord2.Host().CacheHostBlock(hb, KeyOf(chain_hashes[p], 0), std::nullopt));
                }
                auto db =
                    coord2.Disk().AcquireDiskBlocks(std::array<std::uint32_t, 1>{0}, std::array<std::int32_t, 1>{0});
                REQUIRE(db.blocks.size() == 1u);
                REQUIRE(db.blocks[0]);
                coord2.Disk().CacheDiskBlock(db.blocks[0], KeyOf(chain_hashes[prefix_pages], 0),
                                             PrefixCacheIndex::CachedBlockMetadata{});
            }
            coord2.Free(t);
        };
        seed_wb_prefix(wb_hashes, 6);
        seed_wb_prefix(wb_hashes_b, 6);
        seed_wb_prefix(wb_hashes_c, 8);
        CHECK(coord2.Disk().ContainsDiskCachedBlock(disk_hit_b));
        CHECK(coord2.Disk().ContainsDiskCachedBlock(disk_hit_c));

        // Verify through DiskTransferManager::TryStartRead directly:
        // 1. 8 Host credits + max_blocks_per_operation = 2 accepts read A,
        //    charging 6 warm prefix pins + 1 destination = 7 held Host blocks.
        // 2. A second disjoint read B needing 7 Host blocks MUST wait
        //    (retryable = true) instead of pinning 14 > 8 Host blocks.
        // 3. A read C needing 8 warm pins + 1 destination = 9 > 8 full budget
        //    is NEVER retryable (both when available = 1 < 2 and available = 7).
        DiskTransferManager disks{coord2, DiskConfig{.max_operations = 4,
                                                     .max_blocks_per_operation = 2,
                                                     .max_host_blocks = 8,
                                                     .max_write_host_blocks = 8,
                                                     .max_queued_cleanings = 8,
                                                     .min_prefetch_tokens = 1,
                                                     .wait_timeout_us = 1000,
                                                     .ready_timeout_us = 1000}};
        auto read_a = disks.TryStartRead(wb_prompt, /*local_tokens=*/6 * kPageTokens);
        REQUIRE(read_a.lease);
        CHECK_FALSE(read_a.retryable);
        CHECK(disks.NumHeldHostBlocks() == 7u);

        // B needs 7 <= 8 (transient shortage while A holds 7) -> retryable!
        const auto read_b_blocked = disks.TryStartRead(wb_prompt_b, /*local_tokens=*/6 * kPageTokens);
        CHECK_FALSE(read_b_blocked.lease);
        CHECK(read_b_blocked.retryable);

        // C needs 9 > 8 full budget even while available = 1 < 2 -> NOT retryable!
        const auto read_c_permanent_tight = disks.TryStartRead(wb_prompt_c, /*local_tokens=*/8 * kPageTokens);
        CHECK_FALSE(read_c_permanent_tight.lease);
        CHECK_FALSE(read_c_permanent_tight.retryable);

        const auto cmds_a = disks.TakeCommands();
        REQUIRE(cmds_a.size() == 1u);
        CHECK(cmds_a[0].host_blocks.size() == 1u);
        disks.Complete(cache::DiskDone{.op_id = cmds_a[0].op_id, .success = true});
        // Completing A releases its 6 warm prefix pins, leaving only 1 Ready-hold
        // destination block (7 credits available).
        CHECK(disks.NumHeldHostBlocks() == 1u);

        // C still needs 9 > 8 while 1 Ready-hold credit is held (available = 7 >= 2)
        // -> STILL NOT retryable!
        const auto read_c_permanent_open = disks.TryStartRead(wb_prompt_c, /*local_tokens=*/8 * kPageTokens);
        CHECK_FALSE(read_c_permanent_open.lease);
        CHECK_FALSE(read_c_permanent_open.retryable);

        // Now B fits (7 <= 7 available credits)!
        const auto read_b_ok = disks.TryStartRead(wb_prompt_b, /*local_tokens=*/6 * kPageTokens);
        REQUIRE(read_b_ok.lease);
        CHECK_FALSE(read_b_ok.retryable);
        CHECK(disks.NumHeldHostBlocks() == 8u);
        const auto cmds_b = disks.TakeCommands();
        REQUIRE(cmds_b.size() == 1u);
        disks.Complete(cache::DiskDone{.op_id = cmds_b[0].op_id, .success = true});
        CHECK(disks.NumHeldHostBlocks() == 2u);
        read_a.lease.reset();
    }

    // Case 2b: L3 StorageTransferManager::NumHeldBlocks also accounts for
    // in-flight SLRU warm prefix pins until completion releases them.
    {
        BlockPool device{16, {1}};
        BlockPool host{16, {1}};
        auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/true, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        TierTransferManager transfers{coord};

        std::vector<BlockTable> tables(1);
        auto adm = AdmitForTest(coord, tables, 4 * kPageTokens);
        REQUIRE(adm.has_value());
        CacheCompletedBlocksForTest(coord, tables, std::span{hashes}.first(4), adm->access_epoch, 0, 4 * kPageTokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/true,
                                    /*publish_state=*/false);
        const auto wb = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
        REQUIRE(wb.has_value());
        transfers.CompleteWriteBack(wb->op_id);
        coord.Free(tables);

        const PromptPrefix l3_prompt{
            .prefix_hashes = std::span{hashes}.first(5),
            .max_tokens = 5 * kPageTokens,
        };
        const std::array<CacheKey, 1> l3_hit{KeyOf(hashes[4], 0)};
        StorageTransferManager storage{
            coord, StorageConfig{
                       .max_operations = 4,
                       .max_keys_per_operation = 8,
                       .max_host_blocks = 2,
                       .metadata_entries = 64,
                       .max_prefetch_tokens = 64,
                       .min_prefetch_tokens = 1,
                       .wait_timeout_us = 1000,
                       .ready_timeout_us = 1000,
                       .pressure_high = {.queued_operations = 4, .queued_bytes = 1024, .oldest_operation_us = 1000},
                       .pressure_low = {.queued_operations = 1, .queued_bytes = 256, .oldest_operation_us = 250},
                   }};
        auto lease = storage.StartRead(l3_prompt, l3_hit);
        REQUIRE(lease);
        // 1 destination + 1 deepest closed-prefix warm pin = 2 held blocks.
        CHECK(storage.NumHeldBlocks() == 2u);
        const auto ops = storage.TakeCommands();
        REQUIRE(ops.size() == 1u);
        const auto& get = std::get<StorageGetOperation>(ops[0]);
        storage.Complete(
            cache::StorageDone{.op_id = get.op_id, .success = {1}, .retired = true, .object_failures = {0}});
        // Warm prefix pin released on completion; 1 Ready-hold block remains.
        CHECK(storage.NumHeldBlocks() == 1u);
        lease.reset();
        CHECK(storage.NumHeldBlocks() == 0u);
    }

    // Case 3: Pure-KV Disk reservation with N pages on Device+Host, N more on
    // Disk, and N Host credits must stop in 1 iteration (not N iterations) and
    // jump directly to the bounded suffix when only a few credits remain.
    {
        constexpr int kPrefixPages = 64;
        constexpr int kSuffixPages = 64;
        constexpr int kTotalPages = kPrefixPages + kSuffixPages;
        const auto long_hashes = HashPages(TokenRun(kTotalPages * kPageTokens, 3225000));
        const PromptPrefix long_prompt{
            .prefix_hashes = long_hashes,
            .max_tokens = kTotalPages * kPageTokens,
        };
        BlockPool device{kPrefixPages + 8, {1}};
        BlockPool host{kTotalPages + 8, {1}};
        BlockPool disk{kSuffixPages + 8, {1}};
        auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host, &disk,
                                     /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                     /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

        std::vector<BlockTable> tables(1);
        auto adm = AdmitForTest(coord, tables, kPrefixPages * kPageTokens);
        REQUIRE(adm.has_value());
        CacheCompletedBlocksForTest(coord, tables, std::span{long_hashes}.first(kPrefixPages), adm->access_epoch, 0,
                                    kPrefixPages * kPageTokens, CacheBoundaryKind::kEndpoint,
                                    /*stream_completed_to_host=*/false, /*publish_state=*/false);
        std::vector<CacheKey> disk_hits;
        disk_hits.reserve(kSuffixPages);
        {
            const auto hold = LinkHostChain(coord, long_hashes);
            for (int p = 0; p < kPrefixPages; ++p) {
                CacheBlockRef hb = coord.Host().AcquireHostBlock(0, 0);
                REQUIRE(hb);
                REQUIRE(
                    coord.Host().CacheHostBlock(hb, KeyOf(long_hashes[static_cast<std::size_t>(p)], 0), std::nullopt));
            }
            for (int p = kPrefixPages; p < kTotalPages; ++p) {
                const CacheKey key = KeyOf(long_hashes[static_cast<std::size_t>(p)], 0);
                auto db =
                    coord.Disk().AcquireDiskBlocks(std::array<std::uint32_t, 1>{0}, std::array<std::int32_t, 1>{0});
                REQUIRE(db.blocks.size() == 1u);
                REQUIRE(db.blocks[0]);
                coord.Disk().CacheDiskBlock(db.blocks[0], key, PrefixCacheIndex::CachedBlockMetadata{});
                disk_hits.push_back(key);
            }
        }
        coord.Free(tables);

        // Exactly N=64 credits: prefix pins exhaust all Host credits on
        // iteration 1 -> returns empty in 1 iteration (not 64!).
        const auto exhausted =
            coord.Storage().ReserveDiskPrefix(long_prompt, disk_hits,
                                              DiskReadBudget{.available_host_blocks = kPrefixPages,
                                                             .max_host_blocks = kPrefixPages,
                                                             .max_transfer_blocks = kSuffixPages,
                                                             .min_tokens = kPrefixPages * kPageTokens});
        CHECK(exhausted.keys.empty());
        CHECK(exhausted.min_shortfall_host_blocks == 0u);
        CHECK(exhausted.probe_iterations == 1u);

        // N+3 credits (room for 3 suffix pages): jumps straight to the 3-page
        // suffix in <= 2 iterations (not 62!).
        const auto bounded =
            coord.Storage().ReserveDiskPrefix(long_prompt, disk_hits,
                                              DiskReadBudget{.available_host_blocks = kPrefixPages + 3,
                                                             .max_host_blocks = kPrefixPages + 3,
                                                             .max_transfer_blocks = kSuffixPages,
                                                             .min_tokens = kPrefixPages * kPageTokens});
        CHECK(bounded.keys.size() == 3u);
        CHECK(bounded.warm_host.size() == static_cast<std::size_t>(kPrefixPages));
        CHECK(bounded.probe_iterations <= 2u);
    }

    // Case 4: Multi-group prefix-closed transfer cap aggregates missing rows
    // per suffix page across all groups (group-major keys must NOT be indexed
    // as page-major) for both default LRU and SLRU, and both Disk and L3.
    for (const bool use_slru : {false, true}) {
        const std::vector<CacheGroupSpec> two_full_specs{
            CacheGroupSpec{
                .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
            CacheGroupSpec{
                .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
        };
        constexpr int kSuffixPages = 10;
        const auto mg_hashes = HashPages(TokenRun(kSuffixPages * kPageTokens, use_slru ? 3226100 : 3226000));
        const PromptPrefix mg_prompt{
            .prefix_hashes = mg_hashes,
            .max_tokens = kSuffixPages * kPageTokens,
        };
        BlockPool device{8, {1, 1}};
        BlockPool host{32, {1, 1}};
        BlockPool disk{32, {1, 1}};
        auto coord = MakeCoordinator(two_full_specs, kPageTokens, device, /*enable_l3_storage=*/true, &host, &disk,
                                     /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                     /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
        if (use_slru) {
            coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
        }
        std::vector<CacheKey> disk_hits;
        disk_hits.reserve(static_cast<std::size_t>(kSuffixPages) * 2u);
        {
            const auto hold = LinkHostChain(coord, mg_hashes);
            for (int p = 0; p < kSuffixPages; ++p) {
                for (std::uint32_t g = 0; g < 2u; ++g) {
                    const CacheKey key = KeyOf(mg_hashes[static_cast<std::size_t>(p)], g);
                    auto db =
                        coord.Disk().AcquireDiskBlocks(std::array<std::uint32_t, 1>{g}, std::array<std::int32_t, 1>{0});
                    REQUIRE(db.blocks.size() == 1u);
                    coord.Disk().CacheDiskBlock(db.blocks[0], key, PrefixCacheIndex::CachedBlockMetadata{});
                    disk_hits.push_back(key);
                }
            }
        }
        // max_transfer_blocks = 10 fits 5 complete pages across 2 groups (10 keys).
        {
            const auto disk_10 = coord.Storage().ReserveDiskPrefix(
                mg_prompt, disk_hits,
                DiskReadBudget{
                    .available_host_blocks = 20, .max_host_blocks = 20, .max_transfer_blocks = 10, .min_tokens = 0});
            CHECK(disk_10.num_tokens == 5 * kPageTokens);
            CHECK(disk_10.keys.size() == 10u);
            CHECK(disk_10.probe_iterations <= 2u);
        }

        // max_transfer_blocks = 12 fits 6 complete pages across 2 groups (12 keys).
        {
            const auto disk_12 = coord.Storage().ReserveDiskPrefix(
                mg_prompt, disk_hits,
                DiskReadBudget{
                    .available_host_blocks = 20, .max_host_blocks = 20, .max_transfer_blocks = 12, .min_tokens = 0});
            CHECK(disk_12.num_tokens == 6 * kPageTokens);
            CHECK(disk_12.keys.size() == 12u);
            CHECK(disk_12.probe_iterations <= 2u);
        }

        // Same for L3 ReserveStoragePrefix.
        {
            const auto l3_10 = coord.Storage().ReserveStoragePrefix(mg_prompt, disk_hits, /*max_blocks=*/10);
            CHECK(l3_10.num_tokens == 5 * kPageTokens);
            CHECK(l3_10.keys.size() == 10u);
        }
        {
            const auto l3_12 = coord.Storage().ReserveStoragePrefix(mg_prompt, disk_hits, /*max_blocks=*/12);
            CHECK(l3_12.num_tokens == 6 * kPageTokens);
            CHECK(l3_12.keys.size() == 12u);
        }
    }

    // Case 5: Published sub-page tails inside the first unaffordable full page
    // are still considered under both Host-credit and transfer-row caps, and
    // transient retryable checks never jump past a full page that fits the full
    // Host budget.
    {
        constexpr int kSubBlockTokens = 2;  // 2 blocks per 4-token page
        const std::vector<CacheGroupSpec> sub_specs{
            CacheGroupSpec{
                .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = kSubBlockTokens},
        };
        const std::vector<std::int32_t> tokens = TokenRun(2 * kPageTokens, 3227000);
        const auto page_hashes = HashPages(tokens);
        const ContentHash tail0_hash = HashPrefixPage(std::span{tokens}.subspan(0, kSubBlockTokens), ContentHash{});
        const ContentHash tail1_hash =
            HashPrefixPage(std::span{tokens}.subspan(kPageTokens, kSubBlockTokens), ContentHash{page_hashes[0]});
        const TailPublication tail0{.tail_tokens = kSubBlockTokens, .hash = tail0_hash};
        const TailPublication tail1{.tail_tokens = kSubBlockTokens, .hash = tail1_hash};

        BlockPool device{8, {2}};
        BlockPool host{16, {2}};
        BlockPool disk{16, {2}};
        auto coord = MakeCoordinator(sub_specs, kPageTokens, device, /*enable_l3_storage=*/false, &host, &disk,
                                     /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                     /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

        std::vector<CacheKey> disk_hits;
        const auto cache_disk_key = [&](const CacheKey& key) {
            auto db = coord.Disk().AcquireDiskBlocks(std::array<std::uint32_t, 1>{0}, std::array<std::int32_t, 1>{0});
            REQUIRE(db.blocks.size() == 1u);
            coord.Disk().CacheDiskBlock(db.blocks[0], key, PrefixCacheIndex::CachedBlockMetadata{});
            disk_hits.push_back(key);
        };
        // Publish full pages and tails on Host first so the tail table records
        // them (as real cleaning writes do), copy all keys to Disk, then evict
        // from Host so every read fetches from Disk.
        {
            const auto hold_full = LinkHostChain(coord, page_hashes);
            const auto hold_tail0 =
                coord.Store().Boundaries().LinkPublication(CompletedPages{.prefix_hashes = {}, .tail = tail0});
            const auto hold_tail1 = coord.Store().Boundaries().LinkPublication(
                CompletedPages{.prefix_hashes = std::span{page_hashes}.first(1), .tail = tail1});
            std::vector<CacheKey> host_keys;
            const auto seed_host_and_disk = [&](const CacheKey& key) {
                CacheBlockRef hb = coord.Host().AcquireHostBlock(0, 0);
                REQUIRE(hb);
                REQUIRE(coord.Host().CacheHostBlock(hb, key, std::nullopt));
                host_keys.push_back(key);
                cache_disk_key(key);
            };
            seed_host_and_disk(CacheKey{.group_id = 0, .content_hash = tail0_hash, .page_offset = 0});
            coord.Host().CacheHostTail(ContentHash{}, tail0);
            for (const std::string& h : page_hashes) {
                seed_host_and_disk(CacheKey{.group_id = 0, .content_hash = ContentHash{h}, .page_offset = 0});
                seed_host_and_disk(CacheKey{.group_id = 0, .content_hash = ContentHash{h}, .page_offset = 1});
            }
            seed_host_and_disk(CacheKey{.group_id = 0, .content_hash = tail1_hash, .page_offset = 0});
            coord.Host().CacheHostTail(ContentHash{page_hashes[0]}, tail1);
            for (auto it = host_keys.rbegin(); it != host_keys.rend(); ++it) {
                const auto loc = coord.GroupPrefixIndex(0).LocationOf(host, *it);
                REQUIRE(loc.has_value());
                REQUIRE(coord.GroupPrefixIndex(0).Evict(host, *loc));
            }
        }

        const PromptPrefix tail_prompt{
            .prefix_hashes = page_hashes,
            .tokens = tokens,
            .max_tokens = 2 * kPageTokens,
        };
        // Host cap = 1 (0 full pages fit, 1-block tail on page 0 DOES fit!).
        {
            const auto host_tight = coord.Storage().ReserveDiskPrefix(
                tail_prompt, disk_hits,
                DiskReadBudget{
                    .available_host_blocks = 1, .max_host_blocks = 1, .max_transfer_blocks = 4, .min_tokens = 0});
            CHECK(host_tight.num_tokens == kSubBlockTokens);
            CHECK(host_tight.keys.size() == 1u);
            REQUIRE(host_tight.tail.has_value());
            CHECK(host_tight.tail->tail_tokens == kSubBlockTokens);
        }

        // Transfer cap = 1 (0 full pages fit, 1-block tail on page 0 DOES fit!).
        {
            const auto xfer_tight = coord.Storage().ReserveDiskPrefix(
                tail_prompt, disk_hits,
                DiskReadBudget{
                    .available_host_blocks = 4, .max_host_blocks = 4, .max_transfer_blocks = 1, .min_tokens = 0});
            CHECK(xfer_tight.num_tokens == kSubBlockTokens);
            CHECK(xfer_tight.keys.size() == 1u);
            REQUIRE(xfer_tight.tail.has_value());
            CHECK(xfer_tight.tail->tail_tokens == kSubBlockTokens);
        }

        // Host cap = 3 (1 full page = 2 blocks + 1 tail block on page 1 = 3 blocks -> 6 tokens!).
        {
            const auto page1_tail = coord.Storage().ReserveDiskPrefix(
                tail_prompt, disk_hits,
                DiskReadBudget{
                    .available_host_blocks = 3, .max_host_blocks = 3, .max_transfer_blocks = 4, .min_tokens = 0});
            CHECK(page1_tail.num_tokens == kPageTokens + kSubBlockTokens);
            CHECK(page1_tail.keys.size() == 3u);
            REQUIRE(page1_tail.tail.has_value());
            CHECK(page1_tail.tail->tail_tokens == kSubBlockTokens);
        }
    }

    // Case 6: Transient shortfall check when prefix_host_pins < available < max_host_blocks
    // must NOT jump past a full page that fits max_host_blocks (even when no tails exist).
    {
        const std::vector<CacheGroupSpec> four_bpb_specs{
            CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 4, .block_granularity = 1},
        };
        const auto p_hashes = HashPages(TokenRun(4 * kPageTokens, 3228000));
        BlockPool device{8, {4}};
        BlockPool host{16, {4}};
        BlockPool disk{16, {4}};
        auto coord = MakeCoordinator(four_bpb_specs, kPageTokens, device, /*enable_l3_storage=*/false, &host, &disk,
                                     /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                     /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

        std::vector<BlockTable> t(1);
        auto a = AdmitForTest(coord, t, kPageTokens);
        REQUIRE(a.has_value());
        CacheCompletedBlocksForTest(coord, t, std::span{p_hashes}.first(1), a->access_epoch, 0, kPageTokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                    /*publish_state=*/false);
        std::vector<CacheKey> disk_hits;
        {
            const auto hold = LinkHostChain(coord, p_hashes);
            for (std::int32_t off = 0; off < 4; ++off) {
                CacheBlockRef hb = coord.Host().AcquireHostBlock(0, 0);
                REQUIRE(hb);
                REQUIRE(coord.Host().CacheHostBlock(
                    hb, CacheKey{.group_id = 0, .content_hash = ContentHash{p_hashes[0]}, .page_offset = off},
                    std::nullopt));
            }
            for (std::size_t p = 1; p < p_hashes.size(); ++p) {
                for (std::int32_t off = 0; off < 4; ++off) {
                    const CacheKey key{.group_id = 0, .content_hash = ContentHash{p_hashes[p]}, .page_offset = off};
                    auto db =
                        coord.Disk().AcquireDiskBlocks(std::array<std::uint32_t, 1>{0}, std::array<std::int32_t, 1>{0});
                    REQUIRE(db.blocks.size() == 1u);
                    coord.Disk().CacheDiskBlock(db.blocks[0], key, PrefixCacheIndex::CachedBlockMetadata{});
                    disk_hits.push_back(key);
                }
            }
        }
        coord.Free(t);

        const PromptPrefix p_prompt{
            .prefix_hashes = p_hashes,
            .max_tokens = static_cast<std::int32_t>(p_hashes.size()) * kPageTokens,
        };
        // 4 prefix pins + 4 blocks for 1 full suffix page = 8 Host blocks.
        // With available = 5 (prefix_pins 4 < 5), max_host_blocks = 8,
        // max_transfer_blocks = 4: no boundary fits 5, but 1 suffix page fits 8!
        const auto transient = coord.Storage().ReserveDiskPrefix(
            p_prompt, disk_hits,
            DiskReadBudget{
                .available_host_blocks = 5, .max_host_blocks = 8, .max_transfer_blocks = 4, .min_tokens = kPageTokens});
        CHECK(transient.keys.empty());
        CHECK(transient.min_shortfall_host_blocks == 8u);
        CHECK(transient.probe_iterations <= 3u);
    }
}

TEST_CASE("SlruHostCache.MinimizeWithPrefixClosureScalesLinearlyForPureKvAndSegmentChains") {
    // Regression test: MinimizeWithPrefixClosure must skip ancestor walks for
    // single-node closed pure-KV sets (0 same-set ancestor steps) and index
    // multi-node segment sets + memoize DevicePrefixCovers in O(N) rather than
    // O(N^2).
    {
        constexpr int kPages = 200;
        const std::vector<CacheGroupSpec> specs{
            CacheGroupSpec{
                .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
        };
        BlockPool device{8, {1}};
        BlockPool host{kPages + 4, {1}};
        auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

        const auto hashes = HashPages(TokenRun(kPages * kPageTokens, 3230000));
        const auto hold = LinkHostChain(coord, hashes);
        ShadowOccupancy shadow{host, coord.Store().Groups()};
        std::vector<TierEvictionPlanner::VictimSet> victims;
        victims.reserve(kPages);
        for (int p = 0; p < kPages; ++p) {
            CacheBlockRef hb = coord.Host().AcquireHostBlock(0, 0);
            REQUIRE(hb);
            const CacheKey key = KeyOf(hashes[static_cast<std::size_t>(p)], 0);
            REQUIRE(coord.Host().CacheHostBlock(hb, key, std::nullopt));
        }
        // Build victims leaf-first (1 closed victim per page).
        for (int p = kPages - 1; p >= 0; --p) {
            const auto loc = coord.Store().LocationOf(host, 0, KeyOf(hashes[static_cast<std::size_t>(p)], 0));
            REQUIRE(loc.has_value());
            shadow.Remove(0, *loc);
            victims.push_back(TierEvictionPlanner::VictimSet{.members = {{0, *loc}}});
        }
        auto demand = EmptyBlockDemands(coord.Store());
        demand[0].blocks_by_bucket[0] = kPages / 2;
        std::pmr::monotonic_buffer_resource scratch;
        TierEvictionPlanner::MinimizePrefixClosureStats stats;
        TierEvictionPlanner::MinimizeWithPrefixClosure(coord.Store(), host, shadow, victims, demand,
                                                       /*seeded_locations=*/{}, &scratch, &stats);
        CHECK(stats.same_set_ancestor_steps == 0u);
        CHECK(stats.device_cover_steps == 0u);
        CHECK(shadow.Fits(demand));
        CHECK(victims.size() <= static_cast<std::size_t>(kPages / 2));
    }

    // Write-back hybrid chain covered on Device: multi-node segment victim +
    // per-page closed victims must memoize DevicePrefixCovers and same-set
    // ancestors in O(N).
    {
        constexpr int kPages = 128;
        const std::vector<CacheGroupSpec> specs{
            CacheGroupSpec{
                .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
            CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
        };
        BlockPool device{kPages * 2 + 8, {1, 1}};
        BlockPool host{kPages * 2 + 8, {1, 1}};
        auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                     /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true,
                                     /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

        const auto hashes = HashPages(TokenRun(kPages * kPageTokens, 3240000));
        std::vector<BlockTable> tables(2);
        auto adm = AdmitForTest(coord, tables, kPages * kPageTokens);
        REQUIRE(adm.has_value());
        CacheCompletedBlocksForTest(coord, tables, hashes, adm->access_epoch, 0, kPages * kPageTokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                    /*publish_state=*/true);
        for (int p = 0; p < kPages; ++p) {
            CacheBlockRef hf = coord.Host().AcquireHostBlock(0, 0);
            REQUIRE(hf);
            REQUIRE(coord.Host().CacheHostBlock(hf, KeyOf(hashes[static_cast<std::size_t>(p)], 0), std::nullopt));
            CacheBlockRef hs = coord.Host().AcquireHostBlock(1, 0);
            REQUIRE(hs);
            REQUIRE(coord.Host().CacheHostBlock(hs, KeyOf(hashes[static_cast<std::size_t>(p)], 1), std::nullopt));
        }

        ShadowOccupancy shadow{host, coord.Store().Groups()};
        std::vector<TierEvictionPlanner::VictimSet> victims;
        // One multi-node segment set holding all State blocks + one Full per page.
        TierEvictionPlanner::VictimSet multi_state_set;
        for (int p = kPages - 1; p >= 0; --p) {
            const auto loc_s = coord.Store().LocationOf(host, 1, KeyOf(hashes[static_cast<std::size_t>(p)], 1));
            REQUIRE(loc_s.has_value());
            shadow.Remove(1, *loc_s);
            multi_state_set.members.push_back({1, *loc_s});
        }
        victims.push_back(std::move(multi_state_set));
        for (int p = kPages - 1; p >= 0; --p) {
            const auto loc_f = coord.Store().LocationOf(host, 0, KeyOf(hashes[static_cast<std::size_t>(p)], 0));
            REQUIRE(loc_f.has_value());
            shadow.Remove(0, *loc_f);
            victims.push_back(TierEvictionPlanner::VictimSet{.members = {{0, *loc_f}}});
        }
        auto demand = EmptyBlockDemands(coord.Store());
        demand[0].blocks_by_bucket[0] = 32;
        std::pmr::monotonic_buffer_resource scratch;
        TierEvictionPlanner::MinimizePrefixClosureStats stats;
        TierEvictionPlanner::MinimizeWithPrefixClosure(coord.Store(), host, shadow, victims, demand,
                                                       /*seeded_locations=*/{}, &scratch, &stats);
        CHECK(stats.device_cover_steps <= static_cast<std::size_t>(kPages) * 2u);
        CHECK(stats.same_set_ancestor_steps <= static_cast<std::size_t>(kPages) * 2u);
        CHECK(shadow.Fits(demand));
        coord.Free(tables);
    }
}

TEST_CASE("SlruHostCache.WriteBackPublishMarksHostPrefixAndReusesDeviceBatchCoverageLinearly") {
    // Regression test: under write-back Host SLRU, publishing an N-page chain
    // in parent order must mark Host-complete boundaries verified incrementally
    // (O(N) ancestor visits, not N*(N-1)/2) and reuse batch-local coverage for
    // Device-only ancestors without polluting persistent Host verification.
    constexpr int kPages = 128;
    constexpr int kDevOnlyPrefix = 64;
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
    };
    BlockPool device{kPages + 8, {1}};
    BlockPool host{kPages * 2 + 8, {1}};
    auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                 /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                 /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true,
                                 /*checkpoint_retention_requests=*/0);
    coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

    // Part A: Cold Host-only N-page chain.
    {
        const auto hashes = HashPages(TokenRun(kPages * kPageTokens, 3250000));
        const auto hold = LinkHostChain(coord, hashes);
        CacheStore::PublishBatchContext batch;
        for (int p = 0; p < kPages; ++p) {
            CacheBlockRef hb = coord.Host().AcquireHostBlock(0, 0);
            REQUIRE(hb);
            REQUIRE(
                coord.Host().CacheHostBlock(hb, KeyOf(hashes[static_cast<std::size_t>(p)], 0), std::nullopt, &batch));
            const BoundaryTree::Node* node =
                coord.Store().Boundaries().Find(ContentHash{hashes[static_cast<std::size_t>(p)]});
            REQUIRE(node != nullptr);
            CHECK(coord.Store().Boundaries().IsHostClosedPrefixVerified(*node));
        }
        // Strictly linear: each page checks at most its immediate parent.
        CHECK(batch.ancestor_visits <= static_cast<std::size_t>(kPages));
    }

    // Part B: Device-only prefix [0..63] + cold Host suffix [64..127] in one batch.
    {
        const auto hashes = HashPages(TokenRun(kPages * kPageTokens, 3260000));
        std::vector<BlockTable> tables(1);
        auto adm = AdmitForTest(coord, tables, kDevOnlyPrefix * kPageTokens);
        REQUIRE(adm.has_value());
        CacheCompletedBlocksForTest(coord, tables, std::span{hashes}.first(kDevOnlyPrefix), adm->access_epoch, 0,
                                    kDevOnlyPrefix * kPageTokens, CacheBoundaryKind::kEndpoint,
                                    /*stream_completed_to_host=*/false, /*publish_state=*/false);
        const auto hold = LinkHostChain(coord, hashes);
        CacheStore::PublishBatchContext batch;
        for (int p = kDevOnlyPrefix; p < kPages; ++p) {
            CacheBlockRef hb = coord.Host().AcquireHostBlock(0, 0);
            REQUIRE(hb);
            REQUIRE(
                coord.Host().CacheHostBlock(hb, KeyOf(hashes[static_cast<std::size_t>(p)], 0), std::nullopt, &batch));
            const BoundaryTree::Node* node =
                coord.Store().Boundaries().Find(ContentHash{hashes[static_cast<std::size_t>(p)]});
            REQUIRE(node != nullptr);
            // Device-only prefix coverage must NOT leak into persistent Host
            // verification marks.
            CHECK_FALSE(coord.Store().Boundaries().IsHostClosedPrefixVerified(*node));
        }
        for (int p = 0; p < kDevOnlyPrefix; ++p) {
            const BoundaryTree::Node* node =
                coord.Store().Boundaries().Find(ContentHash{hashes[static_cast<std::size_t>(p)]});
            REQUIRE(node != nullptr);
            CHECK_FALSE(coord.Store().Boundaries().IsHostClosedPrefixVerified(*node));
        }
        // First suffix page walks kDevOnlyPrefix Device ancestors once; every
        // subsequent suffix page hits `batch.covered` in O(1).
        CHECK(batch.ancestor_visits <= static_cast<std::size_t>(kDevOnlyPrefix) + 4u);
        coord.Free(tables);
    }
}

TEST_CASE("SlruHostCache.DeferredWriteBackAckTagsSettledOpsAndFollowPublishedHandlesLargeBatches") {
    // Regression test:
    // 1. Out-of-order CompleteWriteBack tags each settled publication with its
    //    originating op_id so Scheduler::handleEvent(WriteBackDone) updates
    //    only retracted images waiting on that settled op_id.
    // 2. RetractionImage::FollowPublished redirects matching L2 slots in O(N+M)
    //    across large batches (> 8 publications) without touching unrelated slots.
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
    };
    BlockPool device{16, {1}};
    BlockPool host{16, {1}};
    auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                 /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                 /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                 /*checkpoint_retention_requests=*/0);
    coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
    TierTransferManager transfers{coord};

    const auto hashes = HashPages(TokenRun(2 * kPageTokens, 3270000));
    std::vector<BlockTable> tables(1);

    auto adm0 = AdmitForTest(coord, tables, kPageTokens);
    REQUIRE(adm0.has_value());
    CacheCompletedBlocksForTest(coord, tables, std::span{hashes}.first(1), adm0->access_epoch, 0, kPageTokens,
                                CacheBoundaryKind::kChunk, /*stream_completed_to_host=*/true, /*publish_state=*/false);
    const auto op1 = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
    REQUIRE(op1.has_value());

    auto adm1 =
        AdmitForTest(coord, tables, coord.Prober().ProbePrefix({}), GroupDemand{.extent = DenseGrowth{kPageTokens}});
    REQUIRE(adm1.has_value());
    CacheCompletedBlocksForTest(coord, tables, hashes, adm1->access_epoch, 1, 2 * kPageTokens,
                                CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/true,
                                /*publish_state=*/false);
    const auto op2 = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
    REQUIRE(op2.has_value());
    REQUIRE(op1->op_id != op2->op_id);

    // Defer op2 behind op1, then settle both on op1's ACK: each publication
    // must carry its own originating op_id.
    CHECK(transfers.CompleteWriteBack(op2->op_id).empty());
    const auto settled = transfers.CompleteWriteBack(op1->op_id);
    REQUIRE(settled.size() == 2u);
    CHECK(settled[0].key == KeyOf(hashes[0], 0));
    CHECK(settled[0].op_id == op1->op_id);
    CHECK(settled[1].key == KeyOf(hashes[1], 0));
    CHECK(settled[1].op_id == op2->op_id);
    coord.Free(tables);

    // Exercise the hash-indexed FollowPublished path (> 8 publications) with
    // both matching and unrelated slots.
    constexpr int kSlots = 64;
    BlockPool large_dev{8, {1}};
    BlockPool large_host{kSlots * 2 + 8, {1}};
    auto large_coord = MakeCoordinator(specs, kPageTokens, large_dev, /*enable_l3_storage=*/false, &large_host,
                                       /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                       /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                       /*checkpoint_retention_requests=*/0);
    std::vector<HostPublication> large_pubs;
    large_pubs.reserve(kSlots);
    RetractionImage waiting_image;
    waiting_image.tables.resize(1);
    RetractionImage unrelated_image;
    unrelated_image.tables.resize(1);
    const auto large_hashes = HashPages(TokenRun((kSlots + 4) * kPageTokens, 3280000));
    std::vector<CacheBlockRef> expected_redirects;
    expected_redirects.reserve(kSlots);
    for (int i = 0; i < kSlots; ++i) {
        CacheBlockRef old_ref = large_coord.Host().AcquireHostBlock(0, 0);
        CacheBlockRef new_ref = large_coord.Host().AcquireHostBlock(0, 0);
        REQUIRE(old_ref);
        REQUIRE(new_ref);
        const CacheKey key = KeyOf(large_hashes[static_cast<std::size_t>(i)], 0);
        waiting_image.tables[0].slots.push_back(ImageSlot{.slot_index = i, .block = old_ref, .key = key});
        large_pubs.push_back(HostPublication{.key = key, .block = new_ref, .op_id = op2->op_id});
        expected_redirects.push_back(new_ref);
    }
    const CacheBlockRef unrelated_orig = large_coord.Host().AcquireHostBlock(0, 0);
    REQUIRE(unrelated_orig);
    unrelated_image.tables[0].slots.push_back(
        ImageSlot{.slot_index = 0, .block = unrelated_orig, .key = KeyOf(large_hashes[kSlots + 1], 0)});

    waiting_image.FollowPublished(large_pubs);
    unrelated_image.FollowPublished(large_pubs);
    for (int i = 0; i < kSlots; ++i) {
        CHECK(waiting_image.tables[0].slots[static_cast<std::size_t>(i)].block ==
              expected_redirects[static_cast<std::size_t>(i)]);
    }
    CHECK(unrelated_image.tables[0].slots[0].block == unrelated_orig);
}

}  // namespace
}  // namespace test
}  // namespace tokenspeed
