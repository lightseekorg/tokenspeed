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

#pragma once

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "cache/allocator/group_allocator.h"
#include "cache/cache_group.h"
#include "cache/coordinator/cache_coordinator.h"
#include "cache/core/block_pool.h"
#include "cache/core/cache_types.h"
#include "cache/prefix/prefix_hasher.h"
#include "cache/prefix/prefix_matcher.h"
#include "cache/tier/transfer_manager.h"
#include "cache_test_access.h"
#include "prefix_hash_text.h"
#include "prefix_test_group.h"
#include "unit_test_helper.h"

namespace tokenspeed::test {

using token_span = std::span<const std::int32_t>;

inline std::vector<std::string> ContentHashes(const std::vector<std::vector<std::int32_t>>& pages) {
    std::vector<token_span> spans;
    spans.reserve(pages.size());
    for (const auto& p : pages) {
        spans.emplace_back(p.data(), p.size());
    }
    return ComputePrefixHashes(spans, "");
}

inline std::uint64_t NextTestAccessEpoch() {
    static std::uint64_t next_access_epoch = 0;
    return ++next_access_epoch;
}

inline CacheKey Key(const std::string& content_hash, std::uint32_t group_id, std::int32_t page_offset = 0) {
    return CacheKey{
        .group_id = group_id,
        .content_hash = ContentHash{content_hash},
        .page_offset = page_offset,
    };
}

// Cache then free, so the block is prefix-hittable via MatchPrefix.
inline std::int32_t CacheForGroup(CacheCoordinator& coordinator, BlockPool& pool, const std::string& content_hash,
                                  std::uint32_t group_id) {
    const CacheKey key = Key(content_hash, group_id);
    const std::int32_t group_index = static_cast<std::int32_t>(group_id);
    CacheBlockRef got = pool.AcquireBlock(group_id);
    const std::int32_t id = got->Location().lcm_block_id;
    coordinator.GroupPrefixIndex(group_index)
        .Register(pool, got, key, NextTestAccessEpoch(), /*logical_block_index=*/-1, CacheBoundaryKind::kChunk,
                  /*newly_cached=*/nullptr, /*session=*/nullptr);
    got.reset();
    return id;
}

inline CacheBlockLocation CacheBoundaryForGroup(CacheCoordinator& coordinator, BlockPool& pool,
                                                const std::string& content_hash, std::uint32_t group_id,
                                                std::uint64_t access_epoch, std::int32_t logical_block_index,
                                                CacheBoundaryKind boundary_kind = CacheBoundaryKind::kChunk) {
    const std::int32_t group_index = static_cast<std::int32_t>(group_id);
    CacheBlockRef block_ref = pool.AcquireBlock(group_id);
    _assert(static_cast<bool>(block_ref), "test cache block allocation failed");
    const CacheBlockLocation location = block_ref->Location();
    coordinator.GroupPrefixIndex(group_index)
        .Register(pool, block_ref, Key(content_hash, group_id), access_epoch, logical_block_index, boundary_kind,
                  /*newly_cached=*/nullptr, /*session=*/nullptr);
    block_ref.reset();
    return location;
}

inline std::vector<GroupDemand> FreshDemands(std::vector<BlockTable>& tables, std::span<const std::int32_t> tokens) {
    EXPECT_EQ(tables.size(), tokens.size());
    std::vector<GroupDemand> demands;
    demands.reserve(tables.size());
    for (std::size_t i = 0; i < tables.size(); ++i) {
        demands.push_back(GroupDemand{.table = &tables[i], .extent = DenseGrowth{tokens[i]}});
    }
    return demands;
}

inline std::optional<AdmissionResult> RestoreDemands(CacheCoordinator& coordinator, const RetractionImage& snapshot,
                                                     std::vector<BlockTable>& tables, std::vector<GroupDemand> demands,
                                                     std::uint64_t access_epoch) {
    for (std::size_t i = 0; i < tables.size(); ++i) {
        demands[i].table = &tables[i];
    }
    AdmissionOutcome outcome = coordinator.Restore(snapshot, demands, /*copy_in_point=*/std::nullopt, access_epoch);
    if (auto* result = std::get_if<AdmissionResult>(&outcome)) {
        return std::move(*result);
    }
    return std::nullopt;
}

inline std::vector<std::vector<ImageSlot>> NoHostSlots(std::int32_t num_groups) {
    return std::vector<std::vector<ImageSlot>>(static_cast<std::size_t>(num_groups));
}

class HostSlidingSuffixTest : public ::testing::Test {
protected:
    static constexpr std::int32_t kP = 4;

    void SetUp() override {
        std::vector<std::vector<std::int32_t>> pages;
        for (std::int32_t page = 0; page < 4; ++page) {
            pages.emplace_back(tokens_.begin() + page * kP, tokens_.begin() + (page + 1) * kP);
        }
        hashes_ = ContentHashes(pages);
        std::vector<BlockTable> tables(3);
        ASSERT_TRUE(AdmitForTest(coordinator_, tables, 16));
        CacheCompletedBlocksForTest(coordinator_, tables, hashes_,
                                    CacheCoordinatorTestAccess::NextAccessEpoch(coordinator_),
                                    /*first_new_prefix_page=*/0, /*num_computed_tokens=*/16,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                    /*publish_state=*/true);
        coordinator_.Free(tables);
        for (std::uint32_t group = 0; group < 3; ++group) {
            for (std::size_t page = group == 0 ? 0 : 3; page < 4; ++page) {
                CacheBlockRef copy = host_.AcquireBlock(group);
                coordinator_.Host().CacheHostBlock(copy, Key(hashes_[page], group), std::nullopt);
            }
            if (group != 0) {
                const auto location =
                    CacheCoordinatorTestAccess::DeviceLocationOf(coordinator_, group, Key(hashes_.back(), group));
                ASSERT_TRUE(location);
                ASSERT_TRUE(CacheCoordinatorTestAccess::EvictCachedBlock(coordinator_, group, *location));
            }
        }
    }

    void HoldHostCapacity() {
        held_ = host_.AcquireBlocks(0, host_.NumFreeSlots(0));
        for (CacheBlockRef& block : host_.AcquireBlocks(1, host_.NumEmptyLcmBlocks())) {
            held_.push_back(std::move(block));
        }
    }

    PromptPrefix Prompt() const { return {.prefix_hashes = hashes_, .tokens = tokens_, .max_tokens = 16}; }

    BlockPool device_{32, {4, 1, 4}};
    BlockPool host_{32, {4, 1, 4}};
    CacheCoordinator coordinator_{MakeCoordinator(
        std::vector<CacheGroupSpec>{
            {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 4, .block_granularity = kP},
            {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
            {.attn_kind = AttnKind::kSlidingWindow,
             .sliding_window = 3,
             .cache_blocks_per_lcm_block = 4,
             .block_granularity = kP}},
        kP, device_, /*enable_l3_storage=*/false, &host_, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0)};
    const std::vector<std::int32_t> tokens_{MakeTokens(16)};
    std::vector<std::string> hashes_{};
    std::vector<CacheBlockRef> held_{};
};

class BoundaryTreeCoordinatorFixture : public ::testing::Test {
protected:
    static constexpr std::int32_t kP = 4;
    static constexpr std::size_t kDevice = static_cast<std::size_t>(CacheTier::kDevice);
    using Node = BoundaryTree::Node;
    using CheckpointBoundaryCounts =
        std::array<std::int32_t, kNumCacheTiers>;  // checkpoint_boundaries_in_subtree by CacheTier

    BoundaryTreeCoordinatorFixture(bool write_back_evictions, std::int32_t full_shard_count,
                                   std::int32_t num_snapshot_pages)
        : pool_(/*num_lcm_blocks=*/32, {4, 1, 1, 1}),
          host_pool_(/*num_lcm_blocks=*/32, {4, 1, 1, 1}),
          snapshot_pool_(num_snapshot_pages, {4, 1, 1, 1}),
          coordinator_{MakeCoordinator(
              std::vector<CacheGroupSpec>{
                  {.attn_kind = AttnKind::kFull,
                   .cache_blocks_per_lcm_block = 4,
                   .block_granularity = kP,
                   .shard_count = full_shard_count},
                  {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
                  {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
                  {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0}},
              kP, pool_, /*enable_l3_storage=*/false, &host_pool_, /*disk_pool=*/nullptr,
              /*snapshot_pool=*/num_snapshot_pages > 0 ? &snapshot_pool_ : nullptr,
              /*stream_device_cache_to_host=*/false, write_back_evictions, /*checkpoint_retention_requests=*/0)} {}

    const BoundaryTree& Tree() const { return CacheCoordinatorTestAccess::BoundaryTreeOf(coordinator_); }

    const Node& NodeOf(const std::string& hash) const {
        const Node* node = Tree().Find(ContentHash{hash});
        _assert(node != nullptr, "the hash has a tree node");
        return *node;
    }

    // Whatever a test did, the tree ends in step with the indexes.
    void TearDown() override {
        const std::vector<std::string> mismatches = CacheCoordinatorTestAccess::BoundaryTreeMismatches(coordinator_);
        EXPECT_TRUE(mismatches.empty()) << mismatches.size() << " mismatches, first: " << mismatches.front();
    }

    // Admits a request over `tokens` and publishes all of them as a final
    // frontier: the full pages (hashes_), the tail at an unaligned end, and
    // every State group's checkpoint at the end, which the CheckpointTree
    // records. Returns the tail.
    std::optional<TailPublication> PublishFinal(std::vector<BlockTable>& tables,
                                                const std::vector<std::int32_t>& tokens) {
        const auto num_tokens = static_cast<std::int32_t>(tokens.size());
        EXPECT_TRUE(AdmitForTest(coordinator_, tables, num_tokens));
        std::vector<std::vector<std::int32_t>> pages;
        for (std::int32_t page = 0; page < num_tokens / kP; ++page) {
            pages.emplace_back(tokens.begin() + page * kP, tokens.begin() + (page + 1) * kP);
        }
        hashes_ = ContentHashes(pages);
        std::optional<TailPublication> tail;
        if (num_tokens % kP != 0) {
            tail = TailPublication{
                .tail_tokens = num_tokens % kP,
                .hash = ContentHash{HashPrefixPage(token_span(tokens).subspan(pages.size() * kP),
                                                   hashes_.empty() ? std::string{} : hashes_.back())},
            };
        }
        const RequestProgress progress{
            .completed_pages = CompletedPages{.tokens = tokens,
                                              .prefix_hashes = hashes_,
                                              .first_new_prefix_page = 0,
                                              .tail = tail,
                                              .publish_state = true,
                                              .boundary_kind = CacheBoundaryKind::kEndpoint},
            .num_computed_tokens = num_tokens,
        };
        coordinator_.CacheCompletedBlocks(tables, progress, CacheCoordinatorTestAccess::NextAccessEpoch(coordinator_));
        return tail;
    }

    // Registers a Host copy of a Device entry, as a write-through store's ACK
    // does.
    void StoreOnHost(const CacheKey& key) {
        CacheBlockRef block = host_pool_.AcquireBlock(key.group_id);
        coordinator_.Host().CacheHostBlock(block, key, std::nullopt);
    }

    // A planned Device eviction of the entry under `key`, with its cascade.
    void EvictOnDevice(const CacheKey& key) {
        const std::optional<CacheBlockLocation> location =
            CacheCoordinatorTestAccess::DeviceLocationOf(coordinator_, key.group_id, key);
        ASSERT_TRUE(location.has_value());
        ASSERT_TRUE(CacheCoordinatorTestAccess::EvictCachedBlock(coordinator_, key.group_id, *location));
    }

    // Two finished sessions over the same first two pages, A before B, each
    // ending in a tail of 2 with its checkpoint: s0 s1 a2 a3 tA and s0 s1 b2
    // b3 tB. B's publication touches s0 and s1, so A's own entries are the
    // oldest.
    void PublishTwoSessionsSharingTwoPages() {
        const std::vector<std::int32_t> a = MakeTokens(18);
        std::vector<std::int32_t> b = MakeTokens(18, 100);
        std::copy_n(a.begin(), 2 * kP, b.begin());
        std::vector<BlockTable> a_tables(4);
        a_tail_ = *PublishFinal(a_tables, a);
        a_hashes_ = hashes_;
        coordinator_.Free(a_tables);
        std::vector<BlockTable> b_tables(4);
        b_tail_ = *PublishFinal(b_tables, b);
        b_hashes_ = hashes_;
        coordinator_.Free(b_tables);
    }

    // Holds every free slot and every empty parent of `pool` (the Device's
    // or the Host's) but `spare_parents`, so a demand needing more is funded
    // by evictions.
    void HoldFreeCapacity(BlockPool& pool, std::int32_t spare_parents) {
        for (CacheBlockRef& block : pool.AcquireBlocks(0, pool.NumFreeSlots(0))) {
            held_.push_back(std::move(block));
        }
        for (CacheBlockRef& block : pool.AcquireBlocks(1, pool.NumEmptyLcmBlocks() - spare_parents)) {
            held_.push_back(std::move(block));
        }
        ASSERT_EQ(pool.NumFreeSlots(0), 0);
        ASSERT_EQ(pool.NumEmptyLcmBlocks(), spare_parents);
    }

    BlockPool pool_;
    BlockPool host_pool_;
    // The coordinator has a snapshot pool only when it has pages.
    BlockPool snapshot_pool_;
    CacheCoordinator coordinator_;
    std::vector<std::string> hashes_{};
    std::vector<std::string> a_hashes_{};
    std::vector<std::string> b_hashes_{};
    TailPublication a_tail_{};
    TailPublication b_tail_{};
    // Declared after the coordinator, so released before the pools.
    std::vector<CacheBlockRef> held_{};
};

// ---------------------------------------------------------------------------
// The write-back transaction on the K3 fixture: an admission under write-back
// records what its cache victims leave behind, the plan's drain
// (TierTransferManager::StartEvictionStores) places it on the Host and issues
// the stream-ordered copies, and each segment publishes, whole, at the last
// ACK it waits for (SettleEvictedSegment).
// ---------------------------------------------------------------------------
class WriteBackTransactionTest : public BoundaryTreeCoordinatorFixture {
protected:
    WriteBackTransactionTest() : WriteBackTransactionTest(/*full_shard_count=*/1, /*num_snapshot_pages=*/0) {}
    WriteBackTransactionTest(std::int32_t full_shard_count, std::int32_t num_snapshot_pages)
        : BoundaryTreeCoordinatorFixture(/*write_back_evictions=*/true, full_shard_count, num_snapshot_pages) {}

    // An admission of one Full block with no free Device slot: it evicts the
    // oldest segment. Then the plan's drain, whose op it returns (nullopt
    // when it copies nothing).
    std::optional<WriteBackOperation> EvictOldestAndDrain() {
        EvictOldest();
        return transfers_.StartEvictionStores();
    }

    void EvictOldest() {
        const std::size_t held_before = held_.size();
        HoldFreeCapacity(pool_, /*spare_parents=*/0);
        std::vector<BlockTable> tables(4);
        EXPECT_TRUE(AdmitForTest(coordinator_, tables, coordinator_.Prober().ProbePrefix({}),
                                 GroupDemand{.extent = DenseGrowth{kP}}, RequestProgress{},
                                 StateStep{.kind = StateStep::Kind::kKeep}));
        coordinator_.Free(tables);
        // The Device room it held goes back; Host room a test held stays held.
        held_.resize(held_before);
    }

    // Eight requests over `pages` publish tails one token past them without
    // a checkpoint: the per-prior cap drops the oldest tail under the last
    // page.
    void PublishEightTailsWithoutCheckpoints(const std::vector<std::string>& pages) {
        const auto page_tokens = static_cast<std::int32_t>(pages.size()) * kP;
        for (std::int32_t extra = 1; extra <= TailTable::kMaxTailsPerPrior; ++extra) {
            std::vector<std::int32_t> tokens = MakeTokens(page_tokens);
            tokens.push_back(1000 * extra);
            std::vector<BlockTable> tables(4);
            ASSERT_TRUE(AdmitForTest(coordinator_, tables, page_tokens + 1));
            coordinator_.CacheCompletedBlocks(
                tables,
                RequestProgress{
                    .completed_pages =
                        CompletedPages{
                            .prefix_hashes = pages,
                            .first_new_prefix_page = 0,
                            .tail =
                                TailPublication{.tail_tokens = 1,
                                                .hash = ContentHash{HashPrefixPage(
                                                    token_span(tokens).subspan(static_cast<std::size_t>(page_tokens)),
                                                    pages.back())}},
                            .boundary_kind = CacheBoundaryKind::kEndpoint},
                    .num_computed_tokens = page_tokens + 1},
                CacheCoordinatorTestAccess::NextAccessEpoch(coordinator_));
            coordinator_.Free(tables);
        }
    }

    // Every key a published boundary holds (ForEachBoundaryKey).
    std::vector<CacheKey> KeysOf(const std::vector<std::string>& pages, const std::optional<TailPublication>& tail) {
        std::vector<CacheKey> keys;
        for (const std::string& page : pages) {
            coordinator_.Store().ForEachBoundaryKey(Key(page, 0), 0, [&](std::size_t, const CacheKey& key) {
                // A page holds a checkpoint only at a natural point.
                if (!coordinator_.GroupIsState(key.group_id)) {
                    keys.push_back(key);
                }
            });
        }
        if (tail) {
            coordinator_.Store().ForEachBoundaryKey(Key(tail->hash.ToString(), 0), tail->tail_tokens,
                                                    [&](std::size_t, const CacheKey& key) { keys.push_back(key); });
        }
        return keys;
    }

    std::int32_t HostEntries(const std::vector<CacheKey>& keys) const {
        return static_cast<std::int32_t>(std::ranges::count_if(
            keys, [&](const CacheKey& key) { return coordinator_.Host().ContainsHostCachedBlock(key); }));
    }

    // The slot-state blob slot of a retraction image; it outlives transfers_,
    // whose snapshot store holds it until its ACK.
    SnapshotSlotAllocator blob_slots_{1};
    TierTransferManager transfers_{coordinator_};
};

}  // namespace tokenspeed::test
