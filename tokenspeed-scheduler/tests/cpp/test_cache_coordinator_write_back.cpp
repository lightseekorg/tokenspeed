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
#include <array>
#include "cache_coordinator_test_fixture.h"

#include <functional>
#include <limits>
#include <random>
#include <set>
#include <stdexcept>
#include <tuple>
#include <unordered_set>

namespace tokenspeed::test {
namespace {

// ---------------------------------------------------------------------------
// Restores whose claims pin the only cache they could evict -- the request's
// own pages above a page it claims, or its own checkpoint beside one -- each
// under write-through and under write-back (segment eviction).
// ---------------------------------------------------------------------------

// The image keeps page 3, already on the Host, in Host L2 and pages 0-2 in
// the snapshot pool. The restore claims page 3 from the Device and needs fresh
// blocks for pages 0-2 and the reserve, with one empty parent; the only cache
// on the Device is the request's own pages 0-2, the ancestors of page 3.
// Write-through evicts them block by block. Under write-back the segment of
// each holds the claimed page 3, so the claims leave no plan; claiming
// nothing, the restore copies page 3 back from Host L2 too and evicts pages
// 0-3 as one segment, which the plan's drain writes back: pages 0-2 are
// copied, page 3 rides the Host entry it has.
TEST_CASE("RestoreWriteBackTest.ARestoreEvictsItsOwnPagesAboveAPageItClaims") {
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
    };
    for (const bool write_back : {false, true}) {
        INFO(write_back);
        BlockPool pool(5, {1});
        BlockPool host_pool(8, {1});
        BlockPool snapshot_pool(8, {1});
        CacheCoordinator coordinator = MakeCoordinator(
            specs, 2, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, &snapshot_pool,
            /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/write_back,
            /*checkpoint_retention_requests=*/0);
        std::vector<BlockTable> tables(1);
        REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/8));
        const std::vector<std::string> hashes = ContentHashes({{1, 2}, {3, 4}, {5, 6}, {7, 8}});
        CacheCompletedBlocksForTest(coordinator, tables, hashes,
                                    CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                    /*first_new_prefix_page=*/0, /*num_computed_tokens=*/8,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                    /*publish_state=*/false);
        std::vector<std::vector<ImageSlot>> host_slots = coordinator.PublishedDataSlots(tables, /*num_tokens=*/8);
        REQUIRE(host_slots[0].size() == 4u);
        host_slots[0].erase(host_slots[0].begin(), host_slots[0].begin() + 3);
        CacheBlockRef host_block = coordinator.Host().AcquireHostBlock(0, /*bucket=*/0);
        coordinator.Host().CacheHostBlock(host_block, host_slots[0][0].key, std::nullopt);
        host_slots[0][0].block = std::move(host_block);
        auto image = coordinator.TakeImage(tables, /*num_tokens=*/8, host_slots);
        REQUIRE(image);
        image->store_pairs.clear();
        host_slots.clear();
        coordinator.Free(tables);
        REQUIRE(pool.NumEmptyLcmBlocks() == 1);
        REQUIRE(coordinator.GroupPrefixIndex(0).NumEntries(pool) == 4);

        std::vector<BlockTable> restored(1);
        std::vector<GroupDemand> demands{GroupDemand{.extent = DenseGrowth{0}, .reserve_tokens = 1}};
        const auto restore = RestoreDemands(coordinator, image->image, restored, demands, /*access_epoch=*/1);
        {
            INFO("the request's own pages are the room it needs");
            REQUIRE(restore);
        }
        CHECK(restored[0].NumBlocks() == 5);
        CHECK(restore->snapshot_pairs.size() == 3u);
        if (write_back) {
            {
                INFO("pages 0-3, one segment");
                CHECK(coordinator.DeviceEvictions().restore.blocks == 4u);
            }
            REQUIRE(restore->load_pairs.size() == 1u);
            {
                INFO("page 3, republished at the ACK");
                CHECK(restore->load_pairs[0].key == Key(hashes[3], 0));
            }
            CHECK(coordinator.GroupPrefixIndex(0).NumEntries(pool) == 0);
            TierTransferManager transfers(coordinator);
            const std::optional<WriteBackOperation> op = transfers.StartEvictionStores();
            REQUIRE(op.has_value());
            REQUIRE(op->transfers.size() == 3u);
            for (std::size_t row = 0; row < 3; ++row) {
                {
                    INFO("deepest page first");
                    CHECK(op->transfers[row].content_hash == hashes[2 - row]);
                }
            }
            const TierTransferManager::WriteBackStats& stats = transfers.WriteBackStatsFor(HostStoreCause::kEviction);
            CHECK(stats.blocks == (std::vector<std::uint64_t>{3}));
            {
                INFO("page 3");
                CHECK(stats.host_cached == 1u);
            }
            CHECK(stats.no_placement == 0u);
            CHECK(coordinator.DeviceEvictions().request_reclaim.blocks == 0u);
            transfers.CompleteWriteBack(op->op_id);
            coordinator.CollectDeadEntries();
            for (const std::string& hash : hashes) {
                {
                    INFO(hash);
                    CHECK(coordinator.Host().ContainsHostCachedBlock(Key(hash, 0)));
                }
            }
        } else {
            {
                INFO("pages 0-2");
                CHECK(coordinator.DeviceEvictions().restore.blocks == 3u);
            }
            {
                INFO("page 3 is claimed");
                CHECK(restore->load_pairs.empty());
            }
            CHECK(coordinator.GroupPrefixIndex(0).NumPinnedEntries(pool) == 1);
        }
        coordinator.Free(restored);
    }
}

// A request retracted at 4, the end of page 1, with a State group: the
// retraction put pages 0 and 1 and State slot 1 (the checkpoint at 4 it
// published) in Host L2, and slot 0 (the zero state it started from) in the
// snapshot pool. The restore claims pages 0 and 1 from the Device; slot 1 is
// the one the request keeps writing, so it is a fresh copy like slot 0, and
// with the reserve that is three blocks against two empty parents. The only
// other cache on the Device is the checkpoint at 4, beside the claimed page 1.
// Write-through evicts the checkpoint alone. Under write-back its segment
// holds page 1, so the claims leave no plan; claiming nothing, the restore
// copies pages 0 and 1 back from Host L2 too and evicts them with the
// checkpoint as one segment. The image's Host entries hold all three, so the
// plan's drain copies nothing: the segment rides them.
TEST_CASE("RestoreWriteBackTest.ARestoreEvictsItsOwnCheckpointBesideAPageItClaims") {
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    for (const bool write_back : {false, true}) {
        INFO(write_back);
        BlockPool pool(5, {1, 1});
        BlockPool host_pool(8, {1, 1});
        BlockPool snapshot_pool(8, {1, 1});
        CacheCoordinator coordinator = MakeCoordinator(
            specs, 2, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, &snapshot_pool,
            /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/write_back,
            /*checkpoint_retention_requests=*/0);
        std::vector<BlockTable> tables(2);
        REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/4));
        // Populate an unpublished slot 0 so the image also carries a snapshot-pool leg.
        REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/0));
        const std::vector<std::string> hashes = ContentHashes({{1, 2}, {3, 4}});
        CacheCompletedBlocksForTest(coordinator, tables, hashes,
                                    CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                    /*first_new_prefix_page=*/0, /*num_computed_tokens=*/4,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                    /*publish_state=*/true);
        std::vector<std::vector<ImageSlot>> host_slots = coordinator.PublishedDataSlots(tables, /*num_tokens=*/4);
        REQUIRE(host_slots[0].size() == 2u);
        REQUIRE(host_slots[1].size() == 1u);
        REQUIRE(host_slots[1][0].slot_index == 1);
        for (std::vector<ImageSlot>& slots : host_slots) {
            for (ImageSlot& slot : slots) {
                CacheBlockRef host_block = coordinator.Host().AcquireHostBlock(slot.key.group_id, /*bucket=*/0);
                coordinator.Host().CacheHostBlock(host_block, slot.key, std::nullopt);
                slot.block = std::move(host_block);
            }
        }
        auto image = coordinator.TakeImage(tables, /*num_tokens=*/4, host_slots);
        REQUIRE(image);
        {
            INFO("State slot 0");
            REQUIRE(image->store_pairs.size() == 1u);
        }
        image->store_pairs.clear();
        host_slots.clear();
        coordinator.Free(tables);
        REQUIRE(pool.NumEmptyLcmBlocks() == 2);

        std::vector<BlockTable> restored(2);
        std::vector<GroupDemand> demands{GroupDemand{.extent = DenseGrowth{0}, .reserve_tokens = 1},
                                         GroupDemand{.extent = StateStep{StateStep::Kind::kKeep}}};
        const auto restore = RestoreDemands(coordinator, image->image, restored, demands, /*access_epoch=*/1);
        {
            INFO("the request's own checkpoint is the room it needs");
            REQUIRE(restore);
        }
        CHECK(restored[0].NumBlocks() == 3);
        CHECK(restore->snapshot_pairs.size() == 1u);
        if (write_back) {
            {
                INFO("pages 0-1 and the checkpoint");
                CHECK(coordinator.DeviceEvictions().restore.blocks == 3u);
            }
            REQUIRE(restore->load_pairs.size() == 3u);
            CHECK(restore->load_pairs[0].key == Key(hashes[0], 0));
            CHECK(restore->load_pairs[1].key == Key(hashes[1], 0));
            {
                INFO("State slot 1 stays private");
                CHECK(restore->load_pairs[2].key.content_hash.empty());
            }
            CHECK(coordinator.GroupPrefixIndex(0).NumEntries(pool) == 0);
            CHECK(coordinator.GroupPrefixIndex(1).NumEntries(pool) == 0);
            TierTransferManager transfers(coordinator);
            CHECK_FALSE(transfers.StartEvictionStores().has_value());
            const TierTransferManager::WriteBackStats& stats = transfers.WriteBackStatsFor(HostStoreCause::kEviction);
            CHECK(stats.host_cached == 3u);
            CHECK(stats.no_placement == 0u);
            CHECK(coordinator.DeviceEvictions().request_reclaim.blocks == 0u);
        } else {
            {
                INFO("the checkpoint");
                CHECK(coordinator.DeviceEvictions().restore.blocks == 1u);
            }
            {
                INFO("State slot 1");
                REQUIRE(restore->load_pairs.size() == 1u);
            }
            CHECK(restore->load_pairs[0].key.content_hash.empty());
            CHECK(coordinator.GroupPrefixIndex(0).NumPinnedEntries(pool) == 2);
        }
        coordinator.Free(restored);
    }
}

// ---------------------------------------------------------------------------
// Dead prefix entries under the write-back policy: what no probe can resume
// from any more -- the pages no checkpoint boundary is left under on either
// tier, a tail the cap dropped, what lies at and under a gap (a page whose KV
// neither tier holds) -- is queued as evictions leave it and collected on both
// tiers, judged again when collected; an entry in use makes its root wait for
// the next collection. The K3 shape of BoundaryTreeCoordinatorFixture; each
// test calls CollectDeadEntries itself, as the scheduler does once per plan.
// ---------------------------------------------------------------------------
class DeadEntryTest : public BoundaryTreeCoordinatorFixture {
protected:
    DeadEntryTest()
        : BoundaryTreeCoordinatorFixture(/*write_back_evictions=*/true, /*full_shard_count=*/1,
                                         /*num_snapshot_pages=*/0) {}

    // PublishTwoSessionsSharingTwoPages, then the end of A as a write-back
    // leaves it: its last page and its tail with the checkpoints copied to
    // the Host and evicted from the Device, which keeps s0, s1 and a2, the
    // Device prefix the Host suffix continues.
    void LeaveTheEndOfAOnTheHost() {
        PublishTwoSessionsSharingTwoPages();
        StoreOnHost(Key(a_hashes_[3], 0));
        for (std::uint32_t group = 0; group < 4; ++group) {
            StoreOnHost(Key(a_tail_.hash.ToString(), group));
        }
        // The tail's KV block takes its checkpoints along.
        EvictOnDevice(Key(a_tail_.hash.ToString(), 0));
        EvictOnDevice(Key(a_hashes_[3], 0));
        REQUIRE(coordinator_.Host().NumHostCachedBlocks() == 5);
    }

    // A request resumes on the Device at the checkpoint another request
    // published at 4 (on p0) and computes to 8. Its next chunk publishes p1
    // without a checkpoint, acquires the blocks of one at 12 its forward
    // writes, and rotates the checkpoint at 4 out of slot 0; only that
    // checkpoint's parents fund the chunk, so it leaves as the request's own
    // reclaim. Its write-back cannot be placed, so no checkpoint boundary is left under p0, while the
    // request's table still holds p0 and p1. hashes_ become the request's first
    // three pages; returns the chunk's checkpoint blocks.
    std::vector<CacheBlockRef> DropTheCheckpointALiveRequestResumedAt(std::vector<BlockTable>& tables) {
        std::vector<BlockTable> publisher(4);
        PublishFinal(publisher, MakeTokens(kP));
        coordinator_.Free(publisher);
        const std::vector<std::int32_t> tokens = MakeTokens(4 * kP);
        hashes_ = ContentHashes({{tokens.begin(), tokens.begin() + kP},
                                 {tokens.begin() + kP, tokens.begin() + 2 * kP},
                                 {tokens.begin() + 2 * kP, tokens.begin() + 3 * kP}});
        PrefixProbe probe = coordinator_.Prober().ProbePromptPrefix(
            {.prefix_hashes = std::span<const std::string>(hashes_).first(1), .tokens = tokens, .max_tokens = kP});
        CHECK(probe.device.num_common_tokens == kP);
        const bool admitted =
            AdmitForTest(coordinator_, tables, std::move(probe), GroupDemand{.extent = DenseGrowth{kP}}).has_value();
        CHECK(admitted);
        // The chunk's Full block takes a spare parent, its three live slots
        // and three checkpoint blocks the other three and the three the
        // released checkpoint frees.
        HoldFreeCapacity(pool_, /*spare_parents=*/4);
        const RequestProgress progress{
            .completed_pages = CompletedPages{.prefix_hashes = std::span<const std::string>(hashes_).first(2),
                                              .first_new_prefix_page = 1,
                                              .boundary_kind = CacheBoundaryKind::kChunk},
            .num_computed_tokens = 2 * kP,
        };
        const CacheEvictor::DeviceEvictionStats before = coordinator_.DeviceEvictions();
        std::optional<AdmissionResult> chunk = AdmitForTest(
            coordinator_, tables, coordinator_.Prober().ProbePrefix({}), GroupDemand{.extent = DenseGrowth{kP}},
            progress, StateStep{.kind = StateStep::Kind::kRotate, .checkpoint = true});
        CHECK(chunk.has_value());
        {
            INFO("the three checkpoints at 4");
            CHECK(coordinator_.DeviceEvictions().request_reclaim.blocks - before.request_reclaim.blocks == 3u);
        }
        for (auto& segment : coordinator_.TakeEvictedSegments()) {
            coordinator_.Host().SettleEvictedSegment(std::move(segment), /*placed_on_host=*/false);
        }
        return chunk ? std::move(chunk->state_checkpoint_blocks) : std::vector<CacheBlockRef>{};
    }
};

// A session's only checkpoint boundary is its tail at 18 with its checkpoints;
// the Host holds a copy of everything it published. Eight later requests over
// its four pages end in tails of their own without a checkpoint, so the
// per-prior cap drops the session's tail from both tiers, and nothing under its
// pages resumes any more: a collection takes the pages from both tiers and the
// eight tails, KV that no checkpoint follows, from the Device. Each node's
// Device entry leaves first, so the Device evictions count the Host copies.
TEST_CASE_METHOD(scheduler_test::Prepared<DeadEntryTest>,
                 "DeadEntryTest.DroppingTheLastCheckpointCollectsItsDeadPagesOnBothTiers") {
    std::vector<BlockTable> tables(4);
    const TailPublication tail = *PublishFinal(tables, MakeTokens(18));
    coordinator_.Free(tables);
    const std::vector<std::string> pages = hashes_;
    for (const std::string& page : pages) {
        StoreOnHost(Key(page, 0));
    }
    for (std::uint32_t group = 0; group < 4; ++group) {
        StoreOnHost(Key(tail.hash.ToString(), group));
    }
    for (std::int32_t extra = 1; extra <= TailTable::kMaxTailsPerPrior; ++extra) {
        std::vector<std::int32_t> tokens = MakeTokens(4 * kP);
        tokens.push_back(1000 * extra);
        std::vector<BlockTable> other(4);
        REQUIRE(AdmitForTest(coordinator_, other, 4 * kP + 1));
        coordinator_.CacheCompletedBlocks(
            other,
            RequestProgress{
                .completed_pages =
                    CompletedPages{.prefix_hashes = pages,
                                   .first_new_prefix_page = 0,
                                   .tail = TailPublication{.tail_tokens = 1,
                                                           .hash = ContentHash{HashPrefixPage(
                                                               token_span(tokens).subspan(4 * kP), pages.back())}},
                                   .boundary_kind = CacheBoundaryKind::kEndpoint},
                .num_computed_tokens = 4 * kP + 1},
            CacheCoordinatorTestAccess::NextAccessEpoch(coordinator_));
        coordinator_.Free(other);
    }
    REQUIRE(coordinator_.TailCapEvictions() == 1);
    {
        INFO("the tail's Host entries left with it");
        REQUIRE(coordinator_.Host().NumHostCachedBlocks() == 4);
    }
    {
        INFO("four pages and eight tails");
        REQUIRE(Tree().Size() == 12u);
    }

    const CacheEvictor::HostEvictionStats before = coordinator_.Evictor().HostEvictions();
    coordinator_.CollectDeadEntries();
    CHECK(coordinator_.Host().NumHostCachedBlocks() == 0);
    CHECK(Tree().Size() == 0u);
    CHECK(coordinator_.NumTailEntries() == 0u);
    for (const std::string& page : pages) {
        CHECK_FALSE(coordinator_.GroupPrefixIndex(0).Contains(pool_, Key(page, 0)));
    }
    // The four pages and the eight tails' KV blocks on the Device, the pages
    // on the Host.
    const CacheEvictor::DeviceEvictionCounts& collected = coordinator_.DeviceEvictions().dead_entry_collection;
    CHECK(collected.blocks == 12u);
    CHECK(collected.host_resident == 4u);
    const CacheEvictor::HostEvictionCounts& host = coordinator_.Evictor().HostEvictions().dead_entry;
    CHECK(host.blocks - before.dead_entry.blocks == 4u);
    CHECK(host.device_resident - before.dead_entry.device_resident == 0u);
}

// Session A's turn k-1 ends in a checkpoint boundary at 18, turn k in one at
// 26; a write-back left the Device A's first three pages and the Host the rest
// of both turns, and B shares A's first two pages with its checkpoint boundary
// on the Device. One Host plan needs the room of both of A's checkpoint
// boundaries: their nodes go, and with the second the Host pages above both of
// them up to the Device's prefix. That leaves a2, on the Device, with no
// checkpoint boundary under it; the collection takes it, and the pages B's
// checkpoint boundary depends on stay.
TEST_CASE_METHOD(scheduler_test::Prepared<DeadEntryTest>,
                 "DeadEntryTest.TakingBothCheckpointBoundariesOfASessionCollectsThePagesAboveThem") {
    const std::vector<std::int32_t> a = MakeTokens(26);
    std::vector<std::int32_t> b = MakeTokens(18, 100);
    std::copy_n(a.begin(), 2 * kP, b.begin());
    std::vector<BlockTable> b_tables(4);
    PublishFinal(b_tables, b);
    coordinator_.Free(b_tables);
    std::vector<BlockTable> earlier_tables(4);
    const TailPublication earlier = *PublishFinal(earlier_tables, {a.begin(), a.begin() + 18});
    coordinator_.Free(earlier_tables);
    std::vector<BlockTable> later_tables(4);
    const TailPublication later = *PublishFinal(later_tables, a);
    coordinator_.Free(later_tables);
    for (std::size_t page = 3; page < 6; ++page) {
        StoreOnHost(Key(hashes_[page], 0));
    }
    for (const TailPublication& tail : {earlier, later}) {
        for (std::uint32_t group = 0; group < 4; ++group) {
            StoreOnHost(Key(tail.hash.ToString(), group));
        }
    }
    // Each tail's KV block takes its checkpoints along.
    EvictOnDevice(Key(later.hash.ToString(), 0));
    EvictOnDevice(Key(earlier.hash.ToString(), 0));
    for (std::size_t page = 6; page > 3; --page) {
        EvictOnDevice(Key(hashes_[page - 1], 0));
    }
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const std::vector<std::uint32_t> groups{1, 2, 3, 1, 2, 3};
    const std::vector<std::int32_t> buckets(groups.size(), 0);
    const std::array segments{HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 6}};
    const HostCache::HostAllocationBatch batch = coordinator_.Host().AcquireHostSegments(groups, buckets, segments);
    REQUIRE(batch.stats.allocated == 6u);
    CHECK(Tree().Find(earlier.hash) == nullptr);
    CHECK(Tree().Find(later.hash) == nullptr);
    for (std::size_t page = 3; page < 6; ++page) {
        {
            INFO("page " << page);
            CHECK(Tree().Find(ContentHash{hashes_[page]}) == nullptr);
        }
    }
    REQUIRE(coordinator_.GroupPrefixIndex(0).Contains(pool_, Key(hashes_[2], 0)));
    CHECK(NodeOf(hashes_[2]).checkpoint_boundaries_in_subtree == (CheckpointBoundaryCounts{0, 0}));

    const CacheEvictor::HostEvictionStats before = coordinator_.Evictor().HostEvictions();
    coordinator_.CollectDeadEntries();
    CHECK_FALSE(coordinator_.GroupPrefixIndex(0).Contains(pool_, Key(hashes_[2], 0)));
    CHECK(Tree().Find(ContentHash{hashes_[2]}) == nullptr);
    for (std::size_t page = 0; page < 2; ++page) {
        {
            INFO("page " << page);
            CHECK(coordinator_.GroupPrefixIndex(0).Contains(pool_, Key(hashes_[page], 0)));
        }
    }
    {
        INFO("s0, s1, b2, b3 and B's tail");
        CHECK(Tree().Size() == 5u);
    }
    {
        INFO("a2");
        CHECK(coordinator_.DeviceEvictions().dead_entry_collection.blocks == 1u);
    }
    CHECK(coordinator_.DeviceEvictions().dead_entry_collection.host_resident == 0u);
    {
        INFO("the Host plan took A's Host pages itself");
        CHECK(coordinator_.Evictor().HostEvictions().dead_entry.blocks - before.dead_entry.blocks == 0u);
    }
}

// A's tail leaves the Device, and with it the last checkpoint boundary under a2
// and a3. Before the next collection, session C publishes s0 s1 a2 c3 with a
// checkpoint boundary of its own: a2 is alive again, a3 is not. The collection
// takes a3 and keeps what C's checkpoint boundary depends on.
TEST_CASE_METHOD(scheduler_test::Prepared<DeadEntryTest>,
                 "DeadEntryTest.ACheckpointPublishedAboveADeadBranchLeavesTheBranchToCollect") {
    PublishTwoSessionsSharingTwoPages();
    EvictOnDevice(Key(a_tail_.hash.ToString(), 0));
    REQUIRE(NodeOf(a_hashes_[2]).checkpoint_boundaries_in_subtree == (CheckpointBoundaryCounts{0, 0}));
    const std::vector<std::int32_t> a = MakeTokens(18);
    std::vector<std::int32_t> c = MakeTokens(18, 200);
    std::copy_n(a.begin(), 3 * kP, c.begin());
    std::vector<BlockTable> c_tables(4);
    const TailPublication c_tail = *PublishFinal(c_tables, c);
    coordinator_.Free(c_tables);
    REQUIRE(NodeOf(a_hashes_[2]).checkpoint_boundaries_in_subtree == (CheckpointBoundaryCounts{1, 0}));
    REQUIRE(NodeOf(a_hashes_[3]).checkpoint_boundaries_in_subtree == (CheckpointBoundaryCounts{0, 0}));

    coordinator_.CollectDeadEntries();
    CHECK_FALSE(coordinator_.GroupPrefixIndex(0).Contains(pool_, Key(a_hashes_[3], 0)));
    CHECK(Tree().Find(ContentHash{a_hashes_[3]}) == nullptr);
    for (std::size_t page = 0; page < 4; ++page) {
        {
            INFO("page " << page);
            CHECK(coordinator_.GroupPrefixIndex(0).Contains(pool_, Key(hashes_[page], 0)));
        }
    }
    for (std::uint32_t group = 0; group < 4; ++group) {
        {
            INFO("group " << group);
            CHECK(coordinator_.GroupPrefixIndex(group).Contains(pool_, Key(c_tail.hash.ToString(), group)));
        }
    }
    {
        INFO("s0, s1, a2, c3, C's tail, b2, b3 and B's tail");
        CHECK(Tree().Size() == 8u);
    }
    {
        INFO("a3");
        CHECK(coordinator_.DeviceEvictions().dead_entry_collection.blocks == 1u);
    }
}

// The request's own reclaim drops the only checkpoint boundary under p0 while
// the request is live: its table holds every page of the dead subtree, so the
// collection takes nothing and the root waits. Once the request goes without
// publishing a checkpoint (an abort), the next collection takes both pages.
TEST_CASE_METHOD(scheduler_test::Prepared<DeadEntryTest>,
                 "DeadEntryTest.ARequestReclaimDropCollectsNothingUnderALiveRequest") {
    std::vector<BlockTable> tables(4);
    std::vector<CacheBlockRef> checkpoints = DropTheCheckpointALiveRequestResumedAt(tables);
    const CacheEvictor::DeviceEvictionCounts& collected = coordinator_.DeviceEvictions().dead_entry_collection;

    coordinator_.CollectDeadEntries();
    for (std::size_t page = 0; page < 2; ++page) {
        {
            INFO("page " << page);
            CHECK(coordinator_.GroupPrefixIndex(0).Contains(pool_, Key(hashes_[page], 0)));
        }
    }
    CHECK(collected.blocks == 0u);

    checkpoints.clear();
    coordinator_.Free(tables);
    coordinator_.CollectDeadEntries();
    for (std::size_t page = 0; page < 2; ++page) {
        {
            INFO("page " << page);
            CHECK_FALSE(coordinator_.GroupPrefixIndex(0).Contains(pool_, Key(hashes_[page], 0)));
        }
    }
    CHECK(collected.blocks == 2u);
    CHECK(Tree().Size() == 0u);
}

// The same drop, then the request's next chunk publishes p2 with the
// checkpoint at 12 its forward wrote, and its next point releases its hold on
// that checkpoint (as AdvanceRequestProgress does). The waiting root is no
// longer dead when collected, so it is dropped from the queue: the new
// checkpoint and its pages stay, also once the request finishes.
TEST_CASE_METHOD(scheduler_test::Prepared<DeadEntryTest>, "DeadEntryTest.ARevivedRootIsNotCollected") {
    std::vector<BlockTable> tables(4);
    std::vector<CacheBlockRef> checkpoints = DropTheCheckpointALiveRequestResumedAt(tables);
    coordinator_.CollectDeadEntries();
    held_.clear();
    const RequestProgress progress{
        .completed_pages = CompletedPages{.prefix_hashes = hashes_,
                                          .first_new_prefix_page = 2,
                                          .state_checkpoint_pages = 3,
                                          .state_checkpoint_blocks = checkpoints,
                                          .boundary_kind = CacheBoundaryKind::kChunk},
        .num_computed_tokens = 3 * kP,
    };
    REQUIRE(AdmitForTest(coordinator_, tables, coordinator_.Prober().ProbePrefix({}),
                         GroupDemand{.extent = DenseGrowth{kP}}, progress));
    checkpoints.clear();
    REQUIRE(NodeOf(hashes_[0]).checkpoint_boundaries_in_subtree == (CheckpointBoundaryCounts{1, 0}));

    for (const bool finished : {false, true}) {
        INFO(finished);
        if (finished) {
            coordinator_.Free(tables);
        }
        coordinator_.CollectDeadEntries();
        for (std::size_t page = 0; page < 3; ++page) {
            {
                INFO("page " << page);
                CHECK(coordinator_.GroupPrefixIndex(0).Contains(pool_, Key(hashes_[page], 0)));
            }
        }
        for (std::uint32_t group = 1; group <= 3; ++group) {
            {
                INFO("group " << group);
                CHECK(coordinator_.GroupPrefixIndex(group).Contains(pool_, Key(hashes_[2], group)));
            }
        }
        CHECK(coordinator_.DeviceEvictions().dead_entry_collection.blocks == 0u);
    }
}

// A's last page and tail are a Host suffix of the Device's s0 s1 a2. An
// admission's segment takes a2, the oldest Device page and the only one no
// other checkpoint boundary's segment shares, and the Host has no room to write
// it back: a2 becomes a gap, and nothing reaches the Host suffix any more. The
// collection takes it from the Host; B keeps its pages.
TEST_CASE_METHOD(scheduler_test::Prepared<DeadEntryTest>, "DeadEntryTest.AGapStrandsAndCollectsTheHostSuffixBelowIt") {
    LeaveTheEndOfAOnTheHost();
    HoldFreeCapacity(pool_, /*spare_parents=*/0);
    std::vector<BlockTable> tables(4);
    REQUIRE(AdmitForTest(coordinator_, tables, coordinator_.Prober().ProbePrefix({}),
                         GroupDemand{.extent = DenseGrowth{kP}}, RequestProgress{},
                         StateStep{.kind = StateStep::Kind::kKeep}));
    // The plan's drain finds no Host room for a2's segment: it is dropped.
    for (CacheEvictor::EvictedSegment& segment : coordinator_.TakeEvictedSegments()) {
        coordinator_.Host().SettleEvictedSegment(std::move(segment), /*placed_on_host=*/false);
    }
    REQUIRE_FALSE(coordinator_.GroupPrefixIndex(0).Contains(pool_, Key(a_hashes_[2], 0)));
    {
        INFO("a gap: the Host suffix hangs under it");
        REQUIRE(Tree().Find(ContentHash{a_hashes_[2]}) != nullptr);
    }
    CHECK(coordinator_.Host().NumHostCachedBlocks() == 5);

    const CacheEvictor::HostEvictionStats before = coordinator_.Evictor().HostEvictions();
    coordinator_.CollectDeadEntries();
    CHECK(coordinator_.Host().NumHostCachedBlocks() == 0);
    CHECK(Tree().Find(ContentHash{a_hashes_[2]}) == nullptr);
    {
        INFO("s0, s1, b2, b3 and B's tail");
        CHECK(Tree().Size() == 5u);
    }
    // The tail's KV block and a3; the group-1 checkpoint takes the others
    // along.
    const CacheEvictor::HostEvictionCounts& host = coordinator_.Evictor().HostEvictions().dead_entry;
    CHECK(host.blocks - before.dead_entry.blocks == 5u);
    CHECK(host.device_resident - before.dead_entry.device_resident == 0u);
    CHECK(coordinator_.DeviceEvictions().dead_entry_collection.blocks == 0u);
    coordinator_.Free(tables);
}

// A session over p0..p3 and a tail of 2, its checkpoint at 8 written back
// alone: the Host holds it over the Device's KV of p1, and the suffix past p1
// with the checkpoint boundary at 18, so a probe resumes at 18. Once the Device
// evicts p1's KV, no tier holds that page's KV, and nothing at or under it
// resumes -- its own checkpoints included, though the Host still holds them on
// the page and they and the checkpoint boundary under it keep p0 counted. The
// page is queued as a gap: the collection takes its subtree from the Host and
// then p0, which no checkpoint boundary is left under, from the Device.
TEST_CASE_METHOD(scheduler_test::Prepared<DeadEntryTest>,
                 "DeadEntryTest.APageWhoseKvLeftBothTiersCutsOffItsOwnCheckpoints") {
    const std::vector<std::int32_t> a = MakeTokens(18);
    std::vector<BlockTable> nested_tables(4);
    PublishFinal(nested_tables, {a.begin(), a.begin() + 2 * kP});
    coordinator_.Free(nested_tables);
    std::vector<BlockTable> tables(4);
    const TailPublication tail = *PublishFinal(tables, a);
    coordinator_.Free(tables);
    for (std::uint32_t group = 1; group < 4; ++group) {
        StoreOnHost(Key(hashes_[1], group));
    }
    for (std::size_t page = 2; page < 4; ++page) {
        StoreOnHost(Key(hashes_[page], 0));
    }
    for (std::uint32_t group = 0; group < 4; ++group) {
        StoreOnHost(Key(tail.hash.ToString(), group));
    }
    // The tail's KV block takes its checkpoints along, the checkpoint at 8
    // the other State groups' at its hash; p1's KV stays.
    EvictOnDevice(Key(tail.hash.ToString(), 0));
    for (std::size_t page = 4; page > 2; --page) {
        EvictOnDevice(Key(hashes_[page - 1], 0));
    }
    EvictOnDevice(Key(hashes_[1], 1));
    REQUIRE(coordinator_.Host().NumHostCachedBlocks() == 9);
    const PromptPrefix prompt{.prefix_hashes = hashes_, .tokens = a, .max_tokens = 18};
    REQUIRE(coordinator_.Prober().ProbePromptPrefix(prompt).host.num_common_tokens == 18);

    EvictOnDevice(Key(hashes_[1], 0));
    const PrefixProbe probe = coordinator_.Prober().ProbePromptPrefix(prompt);
    CHECK(probe.device.num_common_tokens == 0);
    CHECK(probe.host.num_common_tokens == 0);
    {
        INFO("the checkpoint at 8 and the checkpoint boundary at 18");
        REQUIRE(NodeOf(hashes_[0]).checkpoint_boundaries_in_subtree == (CheckpointBoundaryCounts{0, 2}));
    }

    const CacheEvictor::HostEvictionStats before = coordinator_.Evictor().HostEvictions();
    coordinator_.CollectDeadEntries();
    CHECK(coordinator_.Host().NumHostCachedBlocks() == 0);
    CHECK_FALSE(coordinator_.GroupPrefixIndex(0).Contains(pool_, Key(hashes_[0], 0)));
    CHECK(Tree().Size() == 0u);
    // The tail's KV block, p3 and p2; each State group's checkpoints at 18
    // and at 8, the group-1 ones taking the others along.
    CHECK(coordinator_.Evictor().HostEvictions().dead_entry.blocks - before.dead_entry.blocks == 9u);
    {
        INFO("p0");
        CHECK(coordinator_.DeviceEvictions().dead_entry_collection.blocks == 1u);
    }
    CHECK(coordinator_.DeviceEvictions().dead_entry_collection.host_resident == 0u);
}

// The same gap with a load reading A's last page off the Host: the collection
// takes the tail and passes over the page; the root waits, and the first
// collection after the load's ACK released the page takes it.
TEST_CASE_METHOD(scheduler_test::Prepared<DeadEntryTest>, "DeadEntryTest.PinnedDeadEntriesWaitForTheNextPlan") {
    LeaveTheEndOfAOnTheHost();
    CacheBlockRef load = coordinator_.Store().AcquireHostCachedBlock(Key(a_hashes_[3], 0));
    REQUIRE(static_cast<bool>(load));
    EvictOnDevice(Key(a_hashes_[2], 0));

    const CacheEvictor::HostEvictionStats before = coordinator_.Evictor().HostEvictions();
    for (std::int32_t plan = 0; plan < 2; ++plan) {
        coordinator_.CollectDeadEntries();
        {
            INFO("plan " << plan);
            CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(a_hashes_[3], 0)));
        }
        {
            INFO("plan " << plan);
            CHECK(coordinator_.Host().NumHostCachedBlocks() == 1);
        }
        {
            INFO("plan " << plan);
            CHECK(Tree().Find(ContentHash{a_hashes_[2]}) != nullptr);
        }
    }
    load.reset();
    coordinator_.CollectDeadEntries();
    CHECK(coordinator_.Host().NumHostCachedBlocks() == 0);
    CHECK(Tree().Find(ContentHash{a_hashes_[2]}) == nullptr);
    CHECK(Tree().Size() == 5u);
    // The tail's KV block and checkpoints, then a3.
    CHECK(coordinator_.Evictor().HostEvictions().dead_entry.blocks - before.dead_entry.blocks == 5u);
}

// A Device-only clear (ClearL1Cache) under write-back leaves the Device prefix
// of A's Host suffix gone, but Host L2 untouched: nothing it queued is
// collected.
TEST_CASE_METHOD(scheduler_test::Prepared<DeadEntryTest>, "DeadEntryTest.ClearL1CacheCollectsNothingOnHost") {
    LeaveTheEndOfAOnTheHost();
    REQUIRE(coordinator_.ClearDeviceCache());
    const CacheEvictor::HostEvictionStats before = coordinator_.Evictor().HostEvictions();
    coordinator_.CollectDeadEntries();
    CHECK(coordinator_.Host().NumHostCachedBlocks() == 5);
    CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(a_hashes_[3], 0)));
    for (std::uint32_t group = 0; group < 4; ++group) {
        {
            INFO("group " << group);
            CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(a_tail_.hash.ToString(), group)));
        }
    }
    CHECK(coordinator_.Evictor().HostEvictions().dead_entry.blocks - before.dead_entry.blocks == 0u);
    CHECK(coordinator_.DeviceEvictions().dead_entry_collection.blocks == 0u);
}

// After that clear B's end is a Host suffix too, under the gaps s0 and s1,
// and a load reads A's last page. Once the Host evicts A's checkpoints, no
// checkpoint boundary is left under a2; A's tail, which keeps its KV block, is
// queued. The climb from it stops at the page in use, and taking the tail
// leaves that page the deepest one of its branch, queued in turn: from it the
// collection climbs through a2 and the gaps above, so B's suffix under them
// goes as well, though B's checkpoint boundary is still there, and only the
// page in use waits.
TEST_CASE_METHOD(scheduler_test::Prepared<DeadEntryTest>,
                 "DeadEntryTest.TheCollectionClimbsThroughTheGapsAboveADeadRoot") {
    LeaveTheEndOfAOnTheHost();
    StoreOnHost(Key(b_hashes_[3], 0));
    for (std::uint32_t group = 0; group < 4; ++group) {
        StoreOnHost(Key(b_tail_.hash.ToString(), group));
    }
    EvictOnDevice(Key(b_tail_.hash.ToString(), 0));
    EvictOnDevice(Key(b_hashes_[3], 0));
    REQUIRE(coordinator_.ClearDeviceCache());
    CacheBlockRef load = coordinator_.Store().AcquireHostCachedBlock(Key(a_hashes_[3], 0));
    REQUIRE(static_cast<bool>(load));
    REQUIRE(CacheCoordinatorTestAccess::EvictHostCachedBlock(coordinator_, Key(a_tail_.hash.ToString(), 1)));
    REQUIRE(coordinator_.Host().NumHostCachedBlocks() == 7);
    REQUIRE(NodeOf(a_hashes_[2]).checkpoint_boundaries_in_subtree == (CheckpointBoundaryCounts{0, 0}));
    {
        INFO("B's checkpoint boundary");
        REQUIRE(NodeOf(a_hashes_[1]).checkpoint_boundaries_in_subtree == (CheckpointBoundaryCounts{0, 1}));
    }

    // The test access counted A's checkpoints under lru.
    const CacheEvictor::HostEvictionStats before = coordinator_.Evictor().HostEvictions();
    coordinator_.CollectDeadEntries();
    CHECK(coordinator_.Host().NumHostCachedBlocks() == 1);
    CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(a_hashes_[3], 0)));
    // A's tail block, B's last page, tail block and checkpoints.
    CHECK(coordinator_.Evictor().HostEvictions().dead_entry.blocks - before.dead_entry.blocks == 6u);

    load.reset();
    coordinator_.CollectDeadEntries();
    CHECK(coordinator_.Host().NumHostCachedBlocks() == 0);
    CHECK(Tree().Size() == 0u);
    {
        INFO("and a3");
        CHECK(coordinator_.Evictor().HostEvictions().dead_entry.blocks - before.dead_entry.blocks == 7u);
    }
}

// Only a prefix-closed group needs every page below a boundary. With State
// groups alone, a checkpoint at 8 resumes though nothing holds p0 any more
// (its own checkpoint left): p0 is no gap, and the collection keeps what
// hangs under it.
TEST_CASE("DeadEntryWithoutAClosedGroupTest.AStateCheckpointResumesPastAPageHoldingNothing") {
    constexpr std::int32_t kP = 4;
    BlockPool pool(/*num_lcm_blocks=*/8, {1});
    BlockPool host_pool(/*num_lcm_blocks=*/8, {1});
    CacheCoordinator coordinator = MakeCoordinator(
        std::vector<CacheGroupSpec>{{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1}}, kP, pool,
        /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
        /*stream_device_cache_to_host=*/false,
        /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
    const std::vector<std::int32_t> tokens = MakeTokens(3 * kP);
    const std::vector<std::string> hashes =
        ContentHashes({{tokens.begin(), tokens.begin() + kP}, {tokens.begin() + kP, tokens.begin() + 2 * kP}});
    // Checkpoints at 4 and at 8, from two requests.
    for (std::size_t pages = 1; pages <= 2; ++pages) {
        std::vector<BlockTable> tables(1);
        REQUIRE(AdmitForTest(coordinator, tables, static_cast<std::int32_t>(pages) * kP));
        CacheCompletedBlocksForTest(coordinator, tables, std::span<const std::string>(hashes).first(pages),
                                    CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                    /*first_new_prefix_page=*/0, static_cast<std::int32_t>(pages) * kP,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                    /*publish_state=*/true);
        coordinator.Free(tables);
    }
    REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(
        coordinator, 0, *CacheCoordinatorTestAccess::DeviceLocationOf(coordinator, 0, Key(hashes[0], 0))));
    {
        INFO("p1 hangs under p0");
        REQUIRE(CacheCoordinatorTestAccess::BoundaryTreeOf(coordinator).Find(ContentHash{hashes[0]}) != nullptr);
    }

    coordinator.CollectDeadEntries();
    CHECK(coordinator.GroupPrefixIndex(0).Contains(pool, Key(hashes[1], 0)));
    CHECK(coordinator.DeviceEvictions().dead_entry_collection.blocks == 0u);
    const PrefixProbe probe =
        coordinator.Prober().ProbePromptPrefix({.prefix_hashes = hashes, .tokens = tokens, .max_tokens = 2 * kP});
    CHECK(probe.device.num_common_tokens == 2 * kP);
}

}  // namespace

// ---------------------------------------------------------------------------
// The write-back transaction on the K3 fixture: an admission under write-back
// records what its cache victims leave behind, the plan's drain
// (TierTransferManager::StartEvictionStores) places it on the Host and issues
// the stream-ordered copies, and each segment publishes, whole, at the last
// ACK it waits for (SettleEvictedSegment).
// ---------------------------------------------------------------------------

TEST_CASE_METHOD(scheduler_test::Prepared<WriteBackTransactionTest>,
                 "WriteBackTransactionTest.RecordedKeysExtendPrefixBeforeThePlanDrainsThem") {
    const std::vector<std::int32_t> tokens = MakeTokens(18);
    std::vector<BlockTable> tables(4);
    PublishFinal(tables, tokens);
    coordinator_.Free(tables);
    const PromptPrefix prompt{.prefix_hashes = hashes_, .tokens = tokens, .max_tokens = 18};
    EvictOldest();
    const auto visible = coordinator_.Prober().ProbePromptPrefix(prompt);
    CHECK(std::max(visible.device.num_common_tokens, visible.host.num_common_tokens) == 0);
    CHECK(coordinator_.Prober().EvictionStoresExtendPrefix(prompt, visible));
    const auto store = transfers_.StartEvictionStores();
    REQUIRE(store);
    CHECK(coordinator_.Prober().EvictionStoresExtendPrefix(prompt, coordinator_.Prober().ProbePromptPrefix(prompt)));
    transfers_.CompleteWriteBack(store->op_id);
    const auto landed = coordinator_.Prober().ProbePromptPrefix(prompt);
    CHECK(landed.host.num_common_tokens == 18);
    CHECK_FALSE(coordinator_.Prober().EvictionStoresExtendPrefix(prompt, landed));
}

// A segment dropped before it settles releases what its members recorded: a
// probe no longer waits for their keys, and the tree nodes the stores held
// leave, tail hint included, once nothing else holds them.
TEST_CASE_METHOD(scheduler_test::Prepared<WriteBackTransactionTest>,
                 "WriteBackTransactionTest.ASegmentDroppedUnsettledReleasesItsStores") {
    const std::vector<std::int32_t> tokens = MakeTokens(18);
    std::vector<BlockTable> tables(4);
    const TailPublication tail = *PublishFinal(tables, tokens);
    coordinator_.Free(tables);
    const PromptPrefix prompt{.prefix_hashes = hashes_, .tokens = tokens, .max_tokens = 18};
    const std::size_t tails_before = coordinator_.NumTailEntries();
    EvictOldest();
    REQUIRE(NodeOf(tail.hash.ToString()).PendingHostStores() > 0);
    REQUIRE(coordinator_.Prober().EvictionStoresExtendPrefix(prompt, coordinator_.Prober().ProbePromptPrefix(prompt)));

    std::vector<CacheEvictor::EvictedSegment> segments = coordinator_.TakeEvictedSegments();
    REQUIRE_FALSE(segments.empty());
    segments.clear();
    CHECK_FALSE(
        coordinator_.Prober().EvictionStoresExtendPrefix(prompt, coordinator_.Prober().ProbePromptPrefix(prompt)));
    CHECK(Tree().Find(tail.hash) == nullptr);
    CHECK(coordinator_.NumTailEntries() == tails_before - 1);
}

TEST_CASE_METHOD(scheduler_test::Prepared<WriteBackTransactionTest>,
                 "WriteBackTransactionTest.RefusedPlacementReleasesExistingHostCopiesAtSettlement") {
    std::vector<BlockTable> tables(4);
    PublishFinal(tables, MakeTokens(18));
    coordinator_.Free(tables);
    const CacheKey key = Key(hashes_.front(), 0);
    StoreOnHost(key);
    EvictOldest();
    auto segments = coordinator_.TakeEvictedSegments();
    REQUIRE(segments.size() == 1u);
    REQUIRE(coordinator_.Host().NumPinnedHostCachedBlocks() == 1);

    // The drain still owns the segment array when it considers the next segment.
    CHECK(coordinator_.Host().SettleEvictedSegment(std::move(segments.front()), /*placed_on_host=*/false).empty());
    CHECK(coordinator_.Host().ContainsHostCachedBlock(key));
    CHECK(coordinator_.Host().NumPinnedHostCachedBlocks() == 0);
}

TEST_CASE_METHOD(scheduler_test::Prepared<WriteBackTransactionTest>,
                 "WriteBackTransactionTest.RefusedPlacementStopsWaitingForRecordedKeys") {
    const std::vector<std::int32_t> tokens = MakeTokens(16);
    std::vector<BlockTable> tables(4);
    PublishFinal(tables, tokens);
    coordinator_.Free(tables);
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const PromptPrefix prompt{.prefix_hashes = hashes_, .tokens = tokens, .max_tokens = 16};
    EvictOldest();
    CHECK(coordinator_.Prober().EvictionStoresExtendPrefix(prompt, coordinator_.Prober().ProbePromptPrefix(prompt)));
    CHECK_FALSE(transfers_.StartEvictionStores());
    const auto refused = coordinator_.Prober().ProbePromptPrefix(prompt);
    CHECK(std::max(refused.device.num_common_tokens, refused.host.num_common_tokens) == 0);
    CHECK_FALSE(coordinator_.Prober().EvictionStoresExtendPrefix(prompt, refused));
}

TEST_CASE_METHOD(scheduler_test::Prepared<WriteBackTransactionTest>,
                 "WriteBackTransactionTest.RefusedBorrowerKeepsTheOriginalStorePending") {
    const std::vector<std::int32_t> tokens = MakeTokens(18);
    std::vector<BlockTable> tables(4);
    PublishFinal(tables, tokens);
    const std::vector<std::string> pages = hashes_;
    coordinator_.Free(tables);
    const auto original = EvictOldestAndDrain();
    REQUIRE(original);

    std::vector<std::int32_t> branch = tokens;
    branch[16] = 9000;
    PublishFinal(tables, branch);
    coordinator_.Free(tables);
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    {
        INFO("the branch borrows earlier pages but cannot place its new tail");
        CHECK_FALSE(EvictOldestAndDrain());
    }
    CHECK(transfers_.WriteBackStatsFor(HostStoreCause::kEviction).no_placement > 0u);

    const PromptPrefix prompt{.prefix_hashes = pages, .tokens = tokens, .max_tokens = 18};
    const auto pending = coordinator_.Prober().ProbePromptPrefix(prompt);
    CHECK(std::max(pending.device.num_common_tokens, pending.host.num_common_tokens) == 0);
    CHECK(coordinator_.Prober().EvictionStoresExtendPrefix(prompt, pending));
    transfers_.CompleteWriteBack(original->op_id);
    CHECK(coordinator_.Prober().ProbePromptPrefix(prompt).host.num_common_tokens == 18);
}

TEST_CASE_METHOD(scheduler_test::Prepared<WriteBackTransactionTest>,
                 "WriteBackTransactionTest.SettledKeysDoNotDelayAColdPromptAfterCacheClear") {
    for (const bool repeat_record : {false, true}) {
        INFO(repeat_record);
        // Aligned checkpoints remain probe candidates after clearing both
        // tiers, so a stale pending-key set cannot hide behind a missing tail.
        const std::vector<std::int32_t> tokens = MakeTokens(16);
        std::vector<BlockTable> tables(4);
        PublishFinal(tables, tokens);
        coordinator_.Free(tables);
        const auto store = EvictOldestAndDrain();
        REQUIRE(store);
        if (repeat_record) {
            PublishFinal(tables, tokens);
            coordinator_.Free(tables);
            {
                INFO("the repeated segment borrows the first copy");
                CHECK_FALSE(EvictOldestAndDrain());
            }
        }
        transfers_.CompleteWriteBack(store->op_id);
        const PromptPrefix prompt{.prefix_hashes = hashes_, .tokens = tokens, .max_tokens = 16};
        CHECK(coordinator_.Prober().ProbePromptPrefix(prompt).host.num_common_tokens == 16);
        REQUIRE(coordinator_.ClearCache());
        const auto cold = coordinator_.Prober().ProbePromptPrefix(prompt);
        CHECK(std::max(cold.device.num_common_tokens, cold.host.num_common_tokens) == 0);
        CHECK_FALSE(coordinator_.Prober().EvictionStoresExtendPrefix(prompt, cold));
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<WriteBackTransactionTest>,
                 "WriteBackTransactionTest.PendingKeysExtendOnlyAUsableCheckpointWithinThePromptBound") {
    const std::vector<std::int32_t> tokens = MakeTokens(18);
    std::vector<BlockTable> tables(4);
    PublishFinal(tables, tokens);
    coordinator_.Free(tables);
    const PromptPrefix prompt{.prefix_hashes = hashes_, .tokens = tokens, .max_tokens = 18};
    CHECK_FALSE(
        coordinator_.Prober().EvictionStoresExtendPrefix(prompt, coordinator_.Prober().ProbePromptPrefix(prompt)));

    const auto store = EvictOldestAndDrain();
    REQUIRE(store);
    const auto visible = coordinator_.Prober().ProbePromptPrefix(prompt);
    CHECK(std::max(visible.device.num_common_tokens, visible.host.num_common_tokens) == 0);
    CHECK(coordinator_.Prober().EvictionStoresExtendPrefix(prompt, visible));

    auto shorter = prompt;
    shorter.max_tokens = 17;
    {
        INFO("KV alone cannot resume before the only State checkpoint");
        CHECK_FALSE(coordinator_.Prober().EvictionStoresExtendPrefix(shorter,
                                                                     coordinator_.Prober().ProbePromptPrefix(shorter)));
    }

    transfers_.CompleteWriteBack(store->op_id);
    const auto landed = coordinator_.Prober().ProbePromptPrefix(prompt);
    CHECK(landed.host.num_common_tokens == 18);
    CHECK_FALSE(coordinator_.Prober().EvictionStoresExtendPrefix(prompt, landed));
}

TEST_CASE_METHOD(scheduler_test::Prepared<WriteBackTransactionTest>,
                 "WriteBackTransactionTest.StandalonePrefixProberReadsPendingHostKeysFromStoreDirectly") {
    const PrefixProber standalone_prober{coordinator_.Store()};
    const std::vector<std::int32_t> tokens = MakeTokens(18);
    std::vector<BlockTable> tables(4);
    PublishFinal(tables, tokens);
    coordinator_.Free(tables);

    const PromptPrefix prompt{.prefix_hashes = hashes_, .tokens = tokens, .max_tokens = 18};
    CHECK_FALSE(standalone_prober.EvictionStoresExtendPrefix(prompt, standalone_prober.ProbePromptPrefix(prompt)));

    const auto store = EvictOldestAndDrain();
    REQUIRE(store);
    const auto visible = standalone_prober.ProbePromptPrefix(prompt);
    CHECK(std::max(visible.device.num_common_tokens, visible.host.num_common_tokens) == 0);
    CHECK(standalone_prober.EvictionStoresExtendPrefix(prompt, visible));

    transfers_.CompleteWriteBack(store->op_id);
    const auto landed = standalone_prober.ProbePromptPrefix(prompt);
    CHECK(landed.host.num_common_tokens == 18);
    CHECK_FALSE(standalone_prober.EvictionStoresExtendPrefix(prompt, landed));
}

TEST_CASE_METHOD(scheduler_test::Prepared<WriteBackTransactionTest>,
                 "WriteBackTransactionTest.PendingPrefixRemainsPendingUntilEveryBorrowedCopyLands") {
    for (const bool own_op_first : {true, false}) {
        INFO(own_op_first);
        std::vector<std::int32_t> tokens = MakeTokens(18, own_op_first ? 1 : 501);
        std::vector<BlockTable> tables(4);
        PublishFinal(tables, tokens);
        coordinator_.Free(tables);
        const auto first = EvictOldestAndDrain();
        REQUIRE(first);

        tokens[16] = 9000;
        PublishFinal(tables, tokens);
        coordinator_.Free(tables);
        const auto second = EvictOldestAndDrain();
        REQUIRE(second);
        const PromptPrefix prompt{.prefix_hashes = hashes_, .tokens = tokens, .max_tokens = 18};
        CHECK(
            coordinator_.Prober().EvictionStoresExtendPrefix(prompt, coordinator_.Prober().ProbePromptPrefix(prompt)));

        transfers_.CompleteWriteBack(own_op_first ? second->op_id : first->op_id);
        const auto partial = coordinator_.Prober().ProbePromptPrefix(prompt);
        CHECK(std::max(partial.device.num_common_tokens, partial.host.num_common_tokens) < 18);
        CHECK(coordinator_.Prober().EvictionStoresExtendPrefix(prompt, partial));

        transfers_.CompleteWriteBack(own_op_first ? first->op_id : second->op_id);
        const auto landed = coordinator_.Prober().ProbePromptPrefix(prompt);
        CHECK(landed.host.num_common_tokens == 18);
        CHECK_FALSE(coordinator_.Prober().EvictionStoresExtendPrefix(prompt, landed));
    }
}

// A block is recorded only once its eviction succeeded, and only once. A
// request reading A's group-3 checkpoint keeps A's whole segment out of the
// first admission, which takes B's (its tail's KV block and checkpoints
// leave through the group-1 checkpoint's cascade, recorded there and not
// again); A's segment, with the pages B's no longer needs, goes with the
// second admission once the request let go.
TEST_CASE_METHOD(scheduler_test::Prepared<WriteBackTransactionTest>,
                 "WriteBackTransactionTest.AVictimIsRecordedOnlyOnceEvicted") {
    PublishTwoSessionsSharingTwoPages();
    CacheBlockRef reader = coordinator_.GroupPrefixIndex(3).Find(pool_, Key(a_tail_.hash.ToString(), 3));
    REQUIRE(static_cast<bool>(reader));
    const auto record = [&] {
        HoldFreeCapacity(pool_, /*spare_parents=*/0);
        std::vector<BlockTable> tables(4);
        CHECK(AdmitForTest(coordinator_, tables, coordinator_.Prober().ProbePrefix({}),
                           GroupDemand{.extent = DenseGrowth{kP}}, RequestProgress{},
                           StateStep{.kind = StateStep::Kind::kKeep}));
        coordinator_.Free(tables);
        held_.clear();
        std::vector<CacheKey> keys;
        for (CacheEvictor::EvictedSegment& segment : coordinator_.TakeEvictedSegments()) {
            for (const CacheEvictor::EvictedBlock& member : segment.members) {
                keys.push_back(member.key);
            }
            // The plan's drain finds no Host room for it: no store holds a
            // node or shows on the Host for the next admission.
            coordinator_.Host().SettleEvictedSegment(std::move(segment), /*placed_on_host=*/false);
        }
        for (const CacheKey& key : keys) {
            if (const Node* node = Tree().Find(key.content_hash)) {
                CHECK(node->PendingHostStores() == 0);
            }
        }
        return keys;
    };
    const auto sorted = [](std::vector<CacheKey> keys) {
        std::ranges::sort(keys, {}, [](const CacheKey& key) {
            return std::tuple{key.content_hash.ToString(), key.group_id, key.page_offset};
        });
        return keys;
    };
    CHECK(sorted(record()) == sorted(KeysOf({b_hashes_[2], b_hashes_[3]}, b_tail_)));
    reader.reset();
    CHECK(sorted(record()) == sorted(KeysOf(a_hashes_, a_tail_)));
}

// Two segments of two plans: each publishes at its own op's ACK, whole,
// whichever ACK comes first.
TEST_CASE_METHOD(scheduler_test::Prepared<WriteBackTransactionTest>,
                 "WriteBackTransactionTest.AckOutOfOrderPublishesASegmentWhole") {
    for (const bool first_acked_first : {true, false}) {
        INFO(first_acked_first);
        std::vector<BlockTable> tables(4);
        const TailPublication x_tail = *PublishFinal(tables, MakeTokens(18, 100 * (first_acked_first ? 1 : 3)));
        const std::vector<CacheKey> x = KeysOf(hashes_, x_tail);
        coordinator_.Free(tables);
        const std::optional<WriteBackOperation> x_op = EvictOldestAndDrain();
        REQUIRE(x_op.has_value());
        const TailPublication y_tail = *PublishFinal(tables, MakeTokens(18, 100 * (first_acked_first ? 2 : 4)));
        const std::vector<CacheKey> y = KeysOf(hashes_, y_tail);
        coordinator_.Free(tables);
        const std::optional<WriteBackOperation> y_op = EvictOldestAndDrain();
        REQUIRE(y_op.has_value());
        REQUIRE(x_op->transfers.size() == 8u);
        REQUIRE(y_op->transfers.size() == 8u);

        transfers_.CompleteWriteBack(first_acked_first ? x_op->op_id : y_op->op_id);
        CHECK(HostEntries(x) == (first_acked_first ? 8 : 0));
        CHECK(HostEntries(y) == (first_acked_first ? 0 : 8));
        transfers_.CompleteWriteBack(first_acked_first ? y_op->op_id : x_op->op_id);
        CHECK(HostEntries(x) == 8);
        CHECK(HostEntries(y) == 8);
    }
}

// Y continues X's four pages, which X's write-back still carries: Y's segment
// borrows them from X's op and copies only its tail and checkpoints in its
// own. It publishes once both ops landed -- in either order -- and a repeated
// ACK changes nothing.
TEST_CASE_METHOD(scheduler_test::Prepared<WriteBackTransactionTest>,
                 "WriteBackTransactionTest.ASegmentPublishesOnlyAtItsLastAck") {
    for (const bool own_op_first : {true, false}) {
        INFO(own_op_first);
        const std::int32_t start = own_op_first ? 1 : 500;
        std::vector<BlockTable> tables(4);
        const TailPublication x_tail = *PublishFinal(tables, MakeTokens(18, start));
        const std::vector<CacheKey> x = KeysOf(hashes_, x_tail);
        coordinator_.Free(tables);
        const std::optional<WriteBackOperation> x_op = EvictOldestAndDrain();
        REQUIRE(x_op.has_value());
        std::vector<std::int32_t> y_tokens = MakeTokens(18, start);
        y_tokens[16] = 9000;
        const TailPublication y_tail = *PublishFinal(tables, y_tokens);
        coordinator_.Free(tables);
        const std::vector<CacheKey> y_own = KeysOf({}, y_tail);
        const std::optional<WriteBackOperation> y_op = EvictOldestAndDrain();
        REQUIRE(y_op.has_value());
        {
            INFO("the tail's KV block and its three checkpoints");
            CHECK(y_op->transfers.size() == 4u);
        }
        const TierTransferManager::WriteBackStats& stats = transfers_.WriteBackStatsFor(HostStoreCause::kEviction);
        {
            INFO("the four pages, borrowed");
            CHECK(stats.in_flight == (own_op_first ? 4u : 8u));
        }

        if (own_op_first) {
            {
                INFO("Y still waits for X's op");
                CHECK(transfers_.CompleteWriteBack(y_op->op_id).empty());
            }
            CHECK(HostEntries(y_own) == 0);
            {
                INFO("X's segment, then Y's");
                CHECK(transfers_.CompleteWriteBack(x_op->op_id).size() == 8u + 8u);
            }
        } else {
            CHECK(transfers_.CompleteWriteBack(x_op->op_id).size() == 8u);
            CHECK(HostEntries(y_own) == 0);
            CHECK(transfers_.CompleteWriteBack(y_op->op_id).size() == 8u);
        }
        CHECK(HostEntries(x) == 8);
        CHECK(HostEntries(y_own) == 4);
        const std::int32_t host_entries = coordinator_.Host().NumHostCachedBlocks();
        CHECK(transfers_.CompleteWriteBack(x_op->op_id).empty());
        CHECK(transfers_.CompleteWriteBack(y_op->op_id).empty());
        CHECK(coordinator_.Host().NumHostCachedBlocks() == host_entries);
    }
}

// Existing Host copies settle without transfers. The hit already refreshed
// the pages, while later Host publications retain their newer epochs.
TEST_CASE_METHOD(scheduler_test::Prepared<WriteBackTransactionTest>,
                 "WriteBackTransactionTest.ASegmentAlreadyOnTheHostSettlesWithoutAnOp") {
    const std::vector<std::int32_t> tokens = MakeTokens(18);
    std::vector<BlockTable> tables(4);
    const TailPublication tail = *PublishFinal(tables, tokens);
    coordinator_.Free(tables);
    const std::vector<CacheKey> keys = KeysOf(hashes_, tail);
    for (std::size_t page = 0; page < 4; ++page) {
        StoreOnHost(keys[page]);
    }
    CacheCoordinatorTestAccess::MatchPromptPrefix(
        coordinator_, PromptPrefix{.prefix_hashes = hashes_, .tokens = tokens, .max_tokens = 18});
    for (std::size_t member = 4; member < keys.size(); ++member) {
        StoreOnHost(keys[member]);
    }
    const auto epoch_on = [&](const BlockPool& pool, const CacheKey& key) {
        const PrefixCacheIndex& index = coordinator_.GroupPrefixIndex(static_cast<std::int32_t>(key.group_id));
        return index.MetadataFor(pool, index.Find(pool, key)->Location())->eviction.last_access_epoch;
    };
    std::vector<std::uint64_t> expected;
    for (std::size_t member = 0; member < keys.size(); ++member) {
        const std::uint64_t device = epoch_on(pool_, keys[member]);
        const std::uint64_t host = epoch_on(host_pool_, keys[member]);
        if (member < 4) {
            {
                INFO("member " << member);
                REQUIRE(device == host);
            }
        } else {
            {
                INFO("member " << member);
                REQUIRE(host >= device);
            }
        }
        expected.push_back(std::max(device, host));
    }

    CHECK_FALSE(EvictOldestAndDrain().has_value());
    const TierTransferManager::WriteBackStats& stats = transfers_.WriteBackStatsFor(HostStoreCause::kEviction);
    CHECK(stats.ops == 0u);
    CHECK(stats.host_cached == 8u);
    CHECK(stats.cancelled == 0u);
    CHECK_FALSE(transfers_.HasAnyInFlight());
    for (std::size_t member = 0; member < keys.size(); ++member) {
        {
            INFO("member " << member);
            CHECK(epoch_on(host_pool_, keys[member]) == expected[member]);
        }
    }
    CHECK(coordinator_.Host().NumPinnedHostCachedBlocks() == 0);
}

// Y continues X's four pages with a page and a tail of its own, and the Host
// already holds Y's page at 20: Y's segment holds that entry, borrows X's
// pages from X's op still in flight and copies only its tail and
// checkpoints. Nothing of Y publishes at its own ACK; X's lands it all.
TEST_CASE_METHOD(scheduler_test::Prepared<WriteBackTransactionTest>,
                 "WriteBackTransactionTest.MembersAlreadyOnTheHostBorrowedAndCopiedPublishTogether") {
    std::vector<BlockTable> tables(4);
    const TailPublication x_tail = *PublishFinal(tables, MakeTokens(18));
    const std::vector<CacheKey> x = KeysOf(hashes_, x_tail);
    coordinator_.Free(tables);
    const std::optional<WriteBackOperation> x_op = EvictOldestAndDrain();
    REQUIRE(x_op.has_value());
    std::vector<std::int32_t> y_tokens = MakeTokens(16);
    for (std::int32_t i = 0; i < 6; ++i) {
        y_tokens.push_back(700 + i);
    }
    const TailPublication y_tail = *PublishFinal(tables, y_tokens);
    coordinator_.Free(tables);
    StoreOnHost(Key(hashes_[4], 0));
    const std::vector<CacheKey> y_own = KeysOf({}, y_tail);
    const std::optional<WriteBackOperation> y_op = EvictOldestAndDrain();
    REQUIRE(y_op.has_value());
    CHECK(y_op->transfers.size() == 4u);
    const TierTransferManager::WriteBackStats& stats = transfers_.WriteBackStatsFor(HostStoreCause::kEviction);
    CHECK(stats.host_cached == 1u);
    CHECK(stats.in_flight == 4u);
    CHECK(stats.blocks == (std::vector<std::uint64_t>{5 + 1, 1 + 1, 1 + 1, 1 + 1}));
    CHECK(stats.ops == 2u);

    CHECK(transfers_.CompleteWriteBack(y_op->op_id).empty());
    CHECK(HostEntries(y_own) == 0);
    CHECK(transfers_.CompleteWriteBack(x_op->op_id).size() == 8u + 9u);
    CHECK(HostEntries(x) == 8);
    CHECK(HostEntries(y_own) == 4);
    CHECK(coordinator_.Host().NumHostCachedBlocks() == 8 + 1 + 4);
    CHECK(stats.cancelled == 0u);
}

// X's write-back is in flight when the same prompt publishes X's pages on
// the Device again and a publication store is queued for them: the store
// copies them itself rather than counting them in flight. An eviction
// write-back's tickets publish with their segment, which may wait for other
// ops or be cancelled, not at their own op's ACK. Both land on one Host
// entry per key.
TEST_CASE_METHOD(scheduler_test::Prepared<WriteBackTransactionTest>,
                 "WriteBackTransactionTest.APublicationStoreCopiesWhatAnEvictionWriteBackCarries") {
    std::vector<BlockTable> tables(4);
    const TailPublication x_tail = *PublishFinal(tables, MakeTokens(18));
    const std::vector<CacheKey> x = KeysOf(hashes_, x_tail);
    coordinator_.Free(tables);
    const std::optional<WriteBackOperation> x_op = EvictOldestAndDrain();
    REQUIRE(x_op.has_value());
    REQUIRE(x_op->transfers.size() == 8u);
    PublishFinal(tables, MakeTokens(18));
    coordinator_.Host().QueueCachedBlocksForStore(hashes_);
    const std::optional<WriteBackOperation> store =
        transfers_.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
    REQUIRE(store.has_value());
    {
        INFO("X's four pages");
        CHECK(store->transfers.size() == 4u);
    }
    CHECK(transfers_.WriteBackStatsFor(HostStoreCause::kPublication).in_flight == 0u);
    CHECK(transfers_.CompleteWriteBack(store->op_id).size() == 4u);
    CHECK(transfers_.CompleteWriteBack(x_op->op_id).size() == 8u);
    coordinator_.Free(tables);
    CHECK(HostEntries(x) == 8);
    CHECK(coordinator_.Host().NumHostCachedBlocks() == 8);
}

// X's write-back is in flight when eight tails without a checkpoint arrive
// under its last page and the per-prior cap drops X's tail: at the ACK the tail
// and its checkpoints are cancelled, and X's pages, which no checkpoint
// boundary depends on any more, with them. Nothing is published; the Host
// blocks the copy filled are free again; the eight tails stay.
TEST_CASE_METHOD(scheduler_test::Prepared<WriteBackTransactionTest>,
                 "WriteBackTransactionTest.ACappedTailIsNotPublishedAtItsAck") {
    std::vector<BlockTable> tables(4);
    const TailPublication tail = *PublishFinal(tables, MakeTokens(18));
    const std::vector<std::string> pages = hashes_;
    coordinator_.Free(tables);
    const std::optional<WriteBackOperation> op = EvictOldestAndDrain();
    REQUIRE(op.has_value());
    REQUIRE(op->transfers.size() == 8u);
    PublishEightTailsWithoutCheckpoints(pages);
    REQUIRE(coordinator_.TailCapEvictions() == 1);
    REQUIRE(coordinator_.NumTailEntries() == static_cast<std::size_t>(TailTable::kMaxTailsPerPrior));
    {
        INFO("held by the store");
        REQUIRE(Tree().Find(tail.hash) != nullptr);
    }

    CHECK(transfers_.CompleteWriteBack(op->op_id).empty());
    CHECK(transfers_.WriteBackStatsFor(HostStoreCause::kEviction).cancelled == 8u);
    CHECK(coordinator_.Host().NumHostCachedBlocks() == 0);
    CHECK(host_pool_.NumEmptyLcmBlocks() == 32);
    CHECK(Tree().Find(tail.hash) == nullptr);
    CHECK(coordinator_.NumTailEntries() == static_cast<std::size_t>(TailTable::kMaxTailsPerPrior));
}

// As above, the cap drops X's tail hint while X's write-back is out, but X
// is published again before the ACK: the hint is back -- the republished
// tail is the newest under the page, so the cap drops another -- and the
// settlement judges the hint as it then stands. Every member is published once,
// nothing is cancelled, and the store leaves no Host block or tree node hold
// behind.
TEST_CASE_METHOD(scheduler_test::Prepared<WriteBackTransactionTest>,
                 "WriteBackTransactionTest.ATailPublishedAgainBeforeTheAckIsPublished") {
    std::vector<BlockTable> tables(4);
    const std::vector<std::int32_t> tokens = MakeTokens(18);
    const TailPublication tail = *PublishFinal(tables, tokens);
    const std::vector<std::string> pages = hashes_;
    coordinator_.Free(tables);
    const std::optional<WriteBackOperation> op = EvictOldestAndDrain();
    REQUIRE(op.has_value());
    REQUIRE(op->transfers.size() == 8u);
    PublishEightTailsWithoutCheckpoints(pages);
    REQUIRE(coordinator_.TailCapEvictions() == 1);
    PublishFinal(tables, tokens);
    coordinator_.Free(tables);
    REQUIRE(coordinator_.TailCapEvictions() == 2);
    REQUIRE(coordinator_.NumTailEntries() == static_cast<std::size_t>(TailTable::kMaxTailsPerPrior));
    {
        INFO("the tail block and its three checkpoints");
        REQUIRE(NodeOf(tail.hash.ToString()).PendingHostStores() == 4);
    }

    CHECK(transfers_.CompleteWriteBack(op->op_id).size() == 8u);
    const TierTransferManager::WriteBackStats& stats = transfers_.WriteBackStatsFor(HostStoreCause::kEviction);
    CHECK(stats.ops == 1u);
    CHECK(stats.cancelled == 0u);
    CHECK(HostEntries(KeysOf(pages, tail)) == 8);
    CHECK(coordinator_.Host().NumHostCachedBlocks() == 8);
    CHECK(coordinator_.Host().NumPinnedHostCachedBlocks() == 0);
    {
        INFO("two KV parents and three checkpoint parents");
        CHECK(host_pool_.NumEmptyLcmBlocks() == 32 - 5);
    }
    for (const std::string& hash : {pages[0], pages[1], pages[2], pages[3], tail.hash.ToString()}) {
        CHECK(NodeOf(hash).PendingHostStores() == 0);
    }
    {
        INFO("the Device keeps the republished tail");
        CHECK(coordinator_.GroupPrefixIndex(0).Contains(pool_, Key(tail.hash.ToString(), 0)));
    }
}

// A request reading X's first page keeps it on the Device, so X's segment
// stops below it: p0 is a Device prefix the Host suffix continues. While the
// write-back is out, p0 serves the checkpoint boundary on its way; the cap
// cancels that checkpoint boundary, and its settlement queues what it leaves
// dead, so the next collection takes p0 -- with the pages and tails the capping
// requests left on the Device, none of which a checkpoint boundary depends on.
TEST_CASE_METHOD(scheduler_test::Prepared<WriteBackTransactionTest>,
                 "WriteBackTransactionTest.AStoreThatSettlesDeadIsCollected") {
    std::vector<BlockTable> tables(4);
    PublishFinal(tables, MakeTokens(18));
    const std::vector<std::string> pages = hashes_;
    coordinator_.Free(tables);
    CacheBlockRef reader = coordinator_.GroupPrefixIndex(0).Find(pool_, Key(pages[0], 0));
    const std::optional<WriteBackOperation> op = EvictOldestAndDrain();
    REQUIRE(op.has_value());
    {
        INFO("p1 to p3, the tail block and its checkpoints");
        REQUIRE(op->transfers.size() == 7u);
    }
    reader.reset();
    PublishEightTailsWithoutCheckpoints(pages);
    REQUIRE(coordinator_.TailCapEvictions() == 1);

    coordinator_.CollectDeadEntries();
    {
        INFO("the checkpoint boundary on its way still depends on it");
        CHECK(coordinator_.GroupPrefixIndex(0).Contains(pool_, Key(pages[0], 0)));
    }
    CHECK(transfers_.CompleteWriteBack(op->op_id).empty());
    coordinator_.CollectDeadEntries();
    for (const std::string& page : pages) {
        CHECK_FALSE(coordinator_.GroupPrefixIndex(0).Contains(pool_, Key(page, 0)));
    }
    {
        INFO("the pages and the eight tails");
        CHECK(coordinator_.DeviceEvictions().dead_entry_collection.blocks == 4u + 8u);
    }
    CHECK(Tree().Size() == 0u);
}

// A's segment -- a2, a3, the tail block and its checkpoints -- is still out
// when the next admission takes B with s0 and s1, which no checkpoint boundary
// on the Device shares any more, and the full Host drops B's segment: s1 is a
// gap above A's checkpoint boundary on its way. The collection takes nothing
// that has not landed and waits; A's segment publishes under the gap at its
// ACK, and the next collection takes it.
TEST_CASE_METHOD(scheduler_test::Prepared<WriteBackTransactionTest>,
                 "WriteBackTransactionTest.ASegmentLandingUnderAGapIsCollectedOnceItLands") {
    PublishTwoSessionsSharingTwoPages();
    const std::optional<WriteBackOperation> a_op = EvictOldestAndDrain();
    REQUIRE(a_op.has_value());
    REQUIRE(a_op->transfers.size() == 6u);
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    CHECK_FALSE(EvictOldestAndDrain().has_value());
    {
        INFO("B's, with s0 and s1");
        REQUIRE(transfers_.WriteBackStatsFor(HostStoreCause::kEviction).no_placement == 8u);
    }
    const CacheEvictor::HostEvictionStats before = coordinator_.Evictor().HostEvictions();
    coordinator_.CollectDeadEntries();
    CHECK(transfers_.CompleteWriteBack(a_op->op_id).size() == 6u);
    CHECK(coordinator_.Host().NumHostCachedBlocks() == 6);
    coordinator_.CollectDeadEntries();
    {
        INFO("nothing resumes under the gap");
        CHECK(coordinator_.Host().NumHostCachedBlocks() == 0);
    }
    {
        INFO("a2, a3, the tail block and its checkpoints");
        CHECK(coordinator_.Evictor().HostEvictions().dead_entry.blocks - before.dead_entry.blocks == 6u);
    }
    CHECK(Tree().Size() == 0u);
}

// X's tail block was on the Host already, so X's segment holds that entry
// instead of copying it. The cap drops X's tail meanwhile; the held entry
// cannot leave then, and leaves at the settlement, as a dead entry.
TEST_CASE_METHOD(scheduler_test::Prepared<WriteBackTransactionTest>,
                 "WriteBackTransactionTest.ACancelledMemberAlreadyOnTheHostLeavesIt") {
    std::vector<BlockTable> tables(4);
    const TailPublication tail = *PublishFinal(tables, MakeTokens(18));
    const std::vector<std::string> pages = hashes_;
    coordinator_.Free(tables);
    StoreOnHost(Key(tail.hash.ToString(), 0));
    const std::optional<WriteBackOperation> op = EvictOldestAndDrain();
    REQUIRE(op.has_value());
    REQUIRE(op->transfers.size() == 7u);
    PublishEightTailsWithoutCheckpoints(pages);
    {
        INFO("held by the store");
        REQUIRE(coordinator_.Host().ContainsHostCachedBlock(Key(tail.hash.ToString(), 0)));
    }
    CHECK(coordinator_.Evictor().HostEvictions().tail_cap.blocks == 0u);

    CHECK(transfers_.CompleteWriteBack(op->op_id).empty());
    CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(tail.hash.ToString(), 0)));
    CHECK(coordinator_.Evictor().HostEvictions().dead_entry.blocks == 1u);
    CHECK(coordinator_.Host().NumHostCachedBlocks() == 0);
    CHECK(transfers_.WriteBackStatsFor(HostStoreCause::kEviction).cancelled == 8u);
}

// One admission evicts X and Y; the Host has room for Y's segment alone, and
// the one entry it could otherwise evict is X's tail block, which X's own
// segment holds. X, the older, is dropped whole: its held entry stays as it
// was, and nothing else of X reaches the Host.
TEST_CASE_METHOD(scheduler_test::Prepared<WriteBackTransactionTest>,
                 "WriteBackTransactionTest.AMemberAlreadyOnTheHostSurvivesTheDrainsOwnPlanning") {
    std::vector<BlockTable> tables(4);
    const TailPublication x_tail = *PublishFinal(tables, MakeTokens(18));
    const std::vector<CacheKey> x = KeysOf(hashes_, x_tail);
    coordinator_.Free(tables);
    const TailPublication y_tail = *PublishFinal(tables, MakeTokens(18, 100));
    const std::vector<CacheKey> y = KeysOf(hashes_, y_tail);
    coordinator_.Free(tables);
    StoreOnHost(Key(x_tail.hash.ToString(), 0));
    // Y's two Full parents and three State parents.
    HoldFreeCapacity(host_pool_, /*spare_parents=*/5);
    HoldFreeCapacity(pool_, /*spare_parents=*/0);
    // A first chunk's live and checkpoint blocks (6 State blocks total).
    REQUIRE(AdmitForTest(coordinator_, tables, coordinator_.Prober().ProbePrefix({}),
                         GroupDemand{.extent = DenseGrowth{kP}}, RequestProgress{},
                         StateStep{.kind = StateStep::Kind::kRotate, .checkpoint = true}));
    coordinator_.Free(tables);
    const std::optional<WriteBackOperation> op = transfers_.StartEvictionStores();
    REQUIRE(op.has_value());
    {
        INFO("Y's");
        CHECK(op->transfers.size() == 8u);
    }
    const TierTransferManager::WriteBackStats& stats = transfers_.WriteBackStatsFor(HostStoreCause::kEviction);
    {
        INFO("X's but the held one");
        CHECK(stats.no_placement == 7u);
    }
    CHECK(stats.host_cached == 1u);
    CHECK(HostEntries(x) == 1);
    transfers_.CompleteWriteBack(op->op_id);
    CHECK(HostEntries(x) == 1);
    CHECK(HostEntries(y) == 8);
}

// The Device holds s0 s1 a2 of session A, the Host the rest of A, a3 and its
// tail with the checkpoints; the Host is full. An admission takes a2, the
// page that suffix continues, and records it for the Host. The Host plan
// passes A's suffix over -- with its parent on its way, it would arrive with
// nothing under it -- so a2's segment cannot be placed and is dropped. a2 is
// then a gap, and the collection takes the suffix it strands.
TEST_CASE_METHOD(scheduler_test::Prepared<WriteBackTransactionTest>,
                 "WriteBackTransactionTest.AnInFlightSegmentAboveKeepsItsHostSuffix") {
    PublishTwoSessionsSharingTwoPages();
    StoreOnHost(Key(a_hashes_[3], 0));
    for (std::uint32_t group = 0; group < 4; ++group) {
        StoreOnHost(Key(a_tail_.hash.ToString(), group));
    }
    EvictOnDevice(Key(a_tail_.hash.ToString(), 0));
    EvictOnDevice(Key(a_hashes_[3], 0));
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    CHECK_FALSE(EvictOldestAndDrain().has_value());
    const TierTransferManager::WriteBackStats& stats = transfers_.WriteBackStatsFor(HostStoreCause::kEviction);
    {
        INFO("a2");
        CHECK(stats.no_placement == 1u);
    }
    CHECK_FALSE(coordinator_.GroupPrefixIndex(0).Contains(pool_, Key(a_hashes_[2], 0)));
    {
        INFO("the Host plan took none of A's suffix");
        CHECK(coordinator_.Host().NumHostCachedBlocks() == 5);
    }
    coordinator_.CollectDeadEntries();
    CHECK(coordinator_.Host().NumHostCachedBlocks() == 0);
}

// X's checkpoints at 16 are on the Host alone, over the Device's KV of X's
// four pages; Y is on the Host alone, its entries newer; the Host is full. A
// request reading x2 keeps X's first three pages, so the admission takes x3 and
// records its KV for the Host, which X's Host checkpoint boundary keeps alive.
// The Host plan passes X's checkpoints over, older as they are -- the page on
// its way would arrive with no checkpoint boundary under it -- and takes Y:
// x3's KV lands under X's checkpoints, and X resumes at 16 on the Device's
// pages and the Host's.
TEST_CASE_METHOD(scheduler_test::Prepared<WriteBackTransactionTest>,
                 "WriteBackTransactionTest.AStoreOnItsWayKeepsTheHostCheckpointItArrivesUnder") {
    std::vector<BlockTable> tables(4);
    const std::vector<std::int32_t> x = MakeTokens(4 * kP);
    PublishFinal(tables, x);
    coordinator_.Free(tables);
    const std::vector<std::string> x_pages = hashes_;
    for (std::uint32_t group = 1; group <= 3; ++group) {
        StoreOnHost(Key(x_pages[3], group));
    }
    EvictOnDevice(Key(x_pages[3], 1));
    const TailPublication y_tail = *PublishFinal(tables, MakeTokens(18, 100));
    coordinator_.Free(tables);
    const std::vector<CacheKey> y = KeysOf(hashes_, y_tail);
    for (const CacheKey& key : y) {
        StoreOnHost(key);
    }
    EvictOnDevice(Key(y_tail.hash.ToString(), 0));
    for (std::size_t page = hashes_.size(); page > 0; --page) {
        EvictOnDevice(Key(hashes_[page - 1], 0));
    }
    CacheBlockRef reader = coordinator_.GroupPrefixIndex(0).Find(pool_, Key(x_pages[2], 0));
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);

    const std::optional<WriteBackOperation> op = EvictOldestAndDrain();
    REQUIRE(op.has_value());
    REQUIRE(op->transfers.size() == 1u);
    CHECK(op->transfers.front().content_hash == x_pages[3]);
    CHECK(HostEntries(y) == 0);
    {
        INFO("X's checkpoints");
        CHECK(coordinator_.Host().NumHostCachedBlocks() == 3);
    }
    CHECK(transfers_.CompleteWriteBack(op->op_id).size() == 1u);
    CHECK(transfers_.WriteBackStatsFor(HostStoreCause::kEviction).cancelled == 0u);
    reader.reset();
    std::vector<std::int32_t> next = x;
    next.push_back(77);
    const PrefixProbe probe =
        coordinator_.Prober().ProbePromptPrefix({.prefix_hashes = x_pages, .tokens = next, .max_tokens = 4 * kP});
    CHECK(probe.host.num_common_tokens == 4 * kP);
}

// One request publishes a checkpoint at 8 at a chunk end and its final one at
// 16, under one access epoch. The plan's first admission takes the nested
// checkpoint at 8 alone; the second the segment of the checkpoint boundary at
// 16, which now climbs through 8 to the root. Placed apart, the checkpoint at 8
// -- first in the drain's order at an equal epoch -- could reach the Host
// without the KV of its page; merged, the two arrive together or not at all:
// (a) with room for the checkpoints at 8 only, neither is copied; (b) with room
// for both, one op carries them and one ACK publishes them.
TEST_CASE_METHOD(scheduler_test::Prepared<WriteBackTransactionTest>,
                 "WriteBackTransactionTest.TwoAdmitsInOnePlanMergeDependentSegments") {
    for (const bool room_for_both : {false, true}) {
        INFO(room_for_both);
        const std::vector<std::int32_t> tokens = MakeTokens(16, room_for_both ? 100 : 1);
        const std::vector<std::string> pages = ContentHashes({{tokens.begin(), tokens.begin() + kP},
                                                              {tokens.begin() + kP, tokens.begin() + 2 * kP},
                                                              {tokens.begin() + 2 * kP, tokens.begin() + 3 * kP},
                                                              {tokens.begin() + 3 * kP, tokens.end()}});
        std::vector<BlockTable> tables(4);
        REQUIRE(AdmitForTest(coordinator_, tables, 2 * kP));
        const std::optional<AdmissionResult> second = AdmitForTest(
            coordinator_, tables, coordinator_.Prober().ProbePrefix({}), GroupDemand{.extent = DenseGrowth{2 * kP}},
            RequestProgress{
                .completed_pages = CompletedPages{.prefix_hashes = std::span<const std::string>(pages).first(2),
                                                  .first_new_prefix_page = 0,
                                                  .publish_state = true,
                                                  .boundary_kind = CacheBoundaryKind::kChunk},
                .num_computed_tokens = 2 * kP});
        REQUIRE(second.has_value());
        coordinator_.CacheCompletedBlocks(
            tables,
            RequestProgress{.completed_pages = CompletedPages{.prefix_hashes = pages,
                                                              .first_new_prefix_page = 2,
                                                              .publish_state = true,
                                                              .boundary_kind = CacheBoundaryKind::kEndpoint},
                            .num_computed_tokens = 4 * kP},
            second->access_epoch);
        coordinator_.Free(tables);
        REQUIRE(NodeOf(pages[1]).checkpoint_boundaries_in_subtree == (CheckpointBoundaryCounts{2, 0}));
        for (std::int32_t admission = 0; admission < 2; ++admission) {
            HoldFreeCapacity(pool_, /*spare_parents=*/0);
            REQUIRE(AdmitForTest(coordinator_, tables, coordinator_.Prober().ProbePrefix({}),
                                 GroupDemand{.extent = DenseGrowth{kP}}, RequestProgress{},
                                 StateStep{.kind = StateStep::Kind::kKeep}));
            coordinator_.Free(tables);
            held_.clear();
            REQUIRE(NodeOf(pages[1]).HasCheckpoint(kDevice) == false);
        }
        REQUIRE_FALSE(coordinator_.GroupPrefixIndex(0).Contains(pool_, Key(pages[1], 0)));
        const std::vector<CacheKey> keys = [&] {
            std::vector<CacheKey> all = KeysOf(pages, std::nullopt);
            for (const std::size_t page : {1, 3}) {
                for (std::uint32_t group = 1; group <= 3; ++group) {
                    all.push_back(Key(pages[page], group));
                }
            }
            return all;
        }();
        if (!room_for_both) {
            HoldFreeCapacity(host_pool_, /*spare_parents=*/3);
        }
        const std::optional<WriteBackOperation> op = transfers_.StartEvictionStores();
        held_.clear();
        const TierTransferManager::WriteBackStats& stats = transfers_.WriteBackStatsFor(HostStoreCause::kEviction);
        if (!room_for_both) {
            CHECK_FALSE(op.has_value());
            CHECK(stats.no_placement == 10u);
            CHECK(HostEntries(keys) == 0);
            continue;
        }
        REQUIRE(op.has_value());
        CHECK(op->transfers.size() == 10u);
        CHECK(HostEntries(keys) == 0);
        CHECK(transfers_.CompleteWriteBack(op->op_id).size() == 10u);
        CHECK(HostEntries(keys) == 10);
    }
}

// The nested checkpoint at 8 is evicted, published again and evicted again in
// one build. Its two segments hang under no segment's KV page, yet record the
// same keys: they are merged, and the drain copies each key once, the second
// segment's members sharing the first one's copies.
TEST_CASE_METHOD(scheduler_test::Prepared<WriteBackTransactionTest>,
                 "WriteBackTransactionTest.SegmentsRecordingOneKeyAreMergedAndCopyItOnce") {
    const auto publish = [&](std::int32_t num_tokens) {
        std::vector<BlockTable> tables(4);
        PublishFinal(tables, MakeTokens(num_tokens));
        coordinator_.Free(tables);
    };
    const auto evict_oldest = [&] {
        HoldFreeCapacity(pool_, /*spare_parents=*/0);
        std::vector<BlockTable> tables(4);
        REQUIRE(AdmitForTest(coordinator_, tables, coordinator_.Prober().ProbePrefix({}),
                             GroupDemand{.extent = DenseGrowth{kP}}, RequestProgress{},
                             StateStep{.kind = StateStep::Kind::kKeep}));
        coordinator_.Free(tables);
        held_.clear();
    };
    // Each time the checkpoint at 8 is the oldest entry, under the one at 16.
    for (std::int32_t round = 0; round < 2; ++round) {
        publish(8);
        publish(16);
        evict_oldest();
    }
    const std::string page = hashes_[1];
    std::vector<CacheKey> keys;
    for (std::uint32_t group = 1; group <= 3; ++group) {
        keys.push_back(Key(page, group));
    }
    {
        INFO("the three checkpoints at 8, twice");
        REQUIRE(coordinator_.DeviceEvictions().admission.blocks == 6u);
    }
    const std::optional<WriteBackOperation> op = transfers_.StartEvictionStores();
    REQUIRE(op.has_value());
    CHECK(op->transfers.size() == 3u);
    {
        INFO("the second three");
        CHECK(transfers_.WriteBackStatsFor(HostStoreCause::kEviction).in_flight == 3u);
    }
    transfers_.CompleteWriteBack(op->op_id);
    CHECK(HostEntries(keys) == 3);
    CHECK(NodeOf(page).PendingHostStores() == 0);
}

// A key published, evicted, published again from another block and evicted
// again in one build is copied once for both records: a Host with room for
// one block takes it, and the second record counts as in flight. On a Host
// whose one block another entry pins, the segment is dropped and both records
// count as no_placement.
TEST_CASE("EvictionWriteBackTest.AKeyEvictedTwiceInOneBuildIsCopiedOnce") {
    for (const std::int32_t free_host_blocks : {0, 1, 2}) {
        INFO(free_host_blocks);
        const std::vector<CacheGroupSpec> specs{
            CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
        };
        BlockPool pool(/*num_lcm_blocks=*/2, {1});
        BlockPool host_pool(std::max(free_host_blocks, 1), {1});
        CacheCoordinator coordinator = MakeCoordinator(
            specs, /*prefix_granularity=*/2, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
            /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
            /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
        TierTransferManager transfers(coordinator);
        CacheBlockRef pinned;
        if (free_host_blocks == 0) {
            pinned = host_pool.AcquireBlock(0);
            coordinator.Host().CacheHostBlock(pinned, Key(ContentHashes({{91, 92}})[0], 0), std::nullopt);
        }
        const std::vector<std::string> page = ContentHashes({{1, 2}});
        for (std::int32_t round = 0; round < 2; ++round) {
            std::vector<BlockTable> publisher(1);
            REQUIRE(AdmitForTest(coordinator, publisher, /*num_tokens=*/2));
            CacheCompletedBlocksForTest(coordinator, publisher, page,
                                        CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                        /*first_new_prefix_page=*/0, /*num_computed_tokens=*/2,
                                        CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                        /*publish_state=*/false);
            coordinator.Free(publisher);
            // Both Device blocks: the page leaves.
            std::vector<BlockTable> evictor(1);
            REQUIRE(AdmitForTest(coordinator, evictor, /*num_tokens=*/4));
            coordinator.Free(evictor);
        }
        REQUIRE(coordinator.DeviceEvictions().admission.blocks == 2u);
        const std::optional<WriteBackOperation> op = transfers.StartEvictionStores();
        const TierTransferManager::WriteBackStats& stats = transfers.WriteBackStatsFor(HostStoreCause::kEviction);
        if (free_host_blocks == 0) {
            CHECK_FALSE(op.has_value());
            CHECK(stats.no_placement == 2u);
            CHECK(stats.in_flight == 0u);
            CHECK_FALSE(coordinator.Host().ContainsHostCachedBlock(Key(page[0], 0)));
            continue;
        }
        REQUIRE(op.has_value());
        CHECK(op->transfers.size() == 1u);
        CHECK(stats.in_flight == 1u);
        transfers.CompleteWriteBack(op->op_id);
        CHECK(coordinator.Host().ContainsHostCachedBlock(Key(page[0], 0)));
    }
}

TEST_CASE("EvictionWriteBackTest.KeepsDifferentPageOffsetsOfOnePrefixWhenDeduplicating") {
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = 2},
    };
    BlockPool pool(/*num_lcm_blocks=*/2, {2});
    BlockPool host_pool(/*num_lcm_blocks=*/2, {2});
    CacheCoordinator coordinator =
        MakeCoordinator(specs, /*prefix_granularity=*/4, pool, /*enable_l3_storage=*/false, &host_pool,
                        /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                        /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
    TierTransferManager transfers(coordinator);
    const std::vector<std::string> prefix = ContentHashes({{1, 2, 3, 4}});
    for (int round = 0; round < 2; ++round) {
        std::vector<BlockTable> tables(1);
        REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/4));
        CacheCompletedBlocksForTest(coordinator, tables, prefix,
                                    CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                    /*first_new_prefix_page=*/0, /*num_computed_tokens=*/4,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                    /*publish_state=*/false);
        coordinator.Free(tables);
        REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/8));
        coordinator.Free(tables);
    }

    const std::optional<WriteBackOperation> op = transfers.StartEvictionStores();
    REQUIRE(op);
    REQUIRE(op->transfers.size() == 2u);
    CHECK(op->transfers[0].page_offset == 0);
    CHECK(op->transfers[1].page_offset == 1);
    CHECK(op->transfers[0].destination_page != op->transfers[1].destination_page);
    transfers.CompleteWriteBack(op->op_id);
    CacheKey first = Key(prefix.front(), 0);
    CacheKey second = first;
    second.page_offset = 1;
    CHECK(coordinator.Host().ContainsHostCachedBlock(first));
    CHECK(coordinator.Host().ContainsHostCachedBlock(second));
}

// The Host dropped X's last page after X was written back; X is published on
// the Device again and evicted again. Everything else of it is still on the
// Host and is held, not copied; the last page is copied a second time, a
// recopy.
TEST_CASE_METHOD(scheduler_test::Prepared<WriteBackTransactionTest>,
                 "WriteBackTransactionTest.AKeyWrittenBackBeforeCountsAsRecopied") {
    std::vector<BlockTable> tables(4);
    const std::vector<std::int32_t> tokens = MakeTokens(18);
    PublishFinal(tables, tokens);
    coordinator_.Free(tables);
    const std::optional<WriteBackOperation> first = EvictOldestAndDrain();
    REQUIRE(first.has_value());
    transfers_.CompleteWriteBack(first->op_id);
    REQUIRE(CacheCoordinatorTestAccess::EvictHostCachedBlock(coordinator_, Key(hashes_[3], 0)));
    PublishFinal(tables, tokens);
    coordinator_.Free(tables);
    const std::optional<WriteBackOperation> second = EvictOldestAndDrain();
    REQUIRE(second.has_value());
    REQUIRE(second->transfers.size() == 1u);
    CHECK(second->transfers.front().content_hash == hashes_[3]);
    const TierTransferManager::WriteBackStats& stats = transfers_.WriteBackStatsFor(HostStoreCause::kEviction);
    CHECK(stats.recopied == 1u);
    CHECK(stats.host_cached == 7u);
    CHECK(stats.blocks[0] == 5u + 1u);
    transfers_.CompleteWriteBack(second->op_id);
}

// The same through the Host's own reclaim. X's earlier turn is written back;
// Y and X's longer turn are published on the Device without acquiring X's
// input checkpoint. The duplicate pages leave first, then Host LRU reclaims
// the older X checkpoint and its tail. X's longer turn copies those pages again.
TEST_CASE_METHOD(scheduler_test::Prepared<WriteBackTransactionTest>,
                 "WriteBackTransactionTest.PagesOfAReclaimedHostCheckpointAreRecopied") {
    const std::vector<std::int32_t> tokens = MakeTokens(26);
    std::vector<BlockTable> tables(4);
    const TailPublication earlier = *PublishFinal(tables, {tokens.begin(), tokens.begin() + 18});
    coordinator_.Free(tables);
    const std::optional<WriteBackOperation> x_op = EvictOldestAndDrain();
    REQUIRE(x_op.has_value());
    REQUIRE(transfers_.CompleteWriteBack(x_op->op_id).size() == 8u);
    PublishFinal(tables, MakeTokens(18, 100));
    coordinator_.Free(tables);
    const TailPublication later = *PublishFinal(tables, tokens);
    const std::vector<std::string> pages = hashes_;
    coordinator_.Free(tables);

    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const CacheEvictor::HostEvictionStats before = coordinator_.Evictor().HostEvictions();
    const std::optional<WriteBackOperation> y_op = EvictOldestAndDrain();
    REQUIRE(y_op.has_value());
    CHECK(y_op->transfers.size() == 8u);
    const TierTransferManager::WriteBackStats& stats = transfers_.WriteBackStatsFor(HostStoreCause::kEviction);
    CHECK(coordinator_.Evictor().HostEvictions().duplicate_kv.blocks - before.duplicate_kv.blocks == 4u);
    {
        INFO("the older checkpoint and its tail leave after the four duplicate pages");
        CHECK(coordinator_.Evictor().HostEvictions().lru.blocks - before.lru.blocks == 4u);
    }
    CHECK(HostEntries(KeysOf({pages.begin(), pages.begin() + 4}, earlier)) == 0);
    transfers_.CompleteWriteBack(y_op->op_id);
    held_.clear();

    const std::optional<WriteBackOperation> op = EvictOldestAndDrain();
    REQUIRE(op.has_value());
    {
        INFO("six pages, the tail block and its checkpoints");
        CHECK(op->transfers.size() == 10u);
    }
    CHECK(stats.recopied == 4u);
    CHECK(stats.blocks == (std::vector<std::uint64_t>{4 + 1 + 4 + 1 + 6 + 1, 3, 3, 3}));
    CHECK(transfers_.CompleteWriteBack(op->op_id).size() == 10u);
    CHECK(HostEntries(KeysOf(pages, later)) == 10);
}

// A request publishes a checkpoint at 8 at a chunk end and its final one at
// 16. The first eviction writes back the nested checkpoints at 8 alone, the
// second the segment of the checkpoint boundary at 16, which then climbs
// through 8: the KV of page 8 is copied for the first time, no recopy, though
// the Host already holds the checkpoints at its hash.
TEST_CASE_METHOD(scheduler_test::Prepared<WriteBackTransactionTest>,
                 "WriteBackTransactionTest.AFirstCopyBesideWrittenBackCheckpointsIsNoRecopy") {
    const std::vector<std::int32_t> tokens = MakeTokens(16);
    const std::vector<std::string> pages = ContentHashes({{tokens.begin(), tokens.begin() + kP},
                                                          {tokens.begin() + kP, tokens.begin() + 2 * kP},
                                                          {tokens.begin() + 2 * kP, tokens.begin() + 3 * kP},
                                                          {tokens.begin() + 3 * kP, tokens.end()}});
    std::vector<BlockTable> tables(4);
    REQUIRE(AdmitForTest(coordinator_, tables, 2 * kP));
    const std::optional<AdmissionResult> second = AdmitForTest(
        coordinator_, tables, coordinator_.Prober().ProbePrefix({}), GroupDemand{.extent = DenseGrowth{2 * kP}},
        RequestProgress{.completed_pages = CompletedPages{.prefix_hashes = std::span<const std::string>(pages).first(2),
                                                          .first_new_prefix_page = 0,
                                                          .publish_state = true,
                                                          .boundary_kind = CacheBoundaryKind::kChunk},
                        .num_computed_tokens = 2 * kP});
    REQUIRE(second.has_value());
    coordinator_.CacheCompletedBlocks(
        tables,
        RequestProgress{.completed_pages = CompletedPages{.prefix_hashes = pages,
                                                          .first_new_prefix_page = 2,
                                                          .publish_state = true,
                                                          .boundary_kind = CacheBoundaryKind::kEndpoint},
                        .num_computed_tokens = 4 * kP},
        second->access_epoch);
    coordinator_.Free(tables);

    const std::optional<WriteBackOperation> first = EvictOldestAndDrain();
    REQUIRE(first.has_value());
    {
        INFO("the checkpoints at 8");
        REQUIRE(first->transfers.size() == 3u);
    }
    transfers_.CompleteWriteBack(first->op_id);
    const std::optional<WriteBackOperation> last = EvictOldestAndDrain();
    REQUIRE(last.has_value());
    {
        INFO("the four pages and the checkpoints at 16");
        REQUIRE(last->transfers.size() == 7u);
    }
    const TierTransferManager::WriteBackStats& stats = transfers_.WriteBackStatsFor(HostStoreCause::kEviction);
    CHECK(stats.recopied == 0u);
    CHECK(stats.blocks == (std::vector<std::uint64_t>{4, 2, 2, 2}));
    transfers_.CompleteWriteBack(last->op_id);
}

// A Host entry an eviction wrote back is the Device entry it was: the epoch
// of its last Device access, its logical block index and boundary kind, and
// never a prefix hit's.
TEST_CASE_METHOD(scheduler_test::Prepared<WriteBackTransactionTest>,
                 "WriteBackTransactionTest.HostEntriesInheritDeviceMetadata") {
    std::vector<BlockTable> tables(4);
    const TailPublication tail = *PublishFinal(tables, MakeTokens(18));
    coordinator_.Free(tables);
    const std::vector<CacheKey> keys = KeysOf(hashes_, tail);
    std::vector<PrefixCacheIndex::CachedBlockMetadata> device;
    for (const CacheKey& key : keys) {
        const PrefixCacheIndex& index = coordinator_.GroupPrefixIndex(static_cast<std::int32_t>(key.group_id));
        device.push_back(*index.MetadataFor(pool_, index.Find(pool_, key)->Location()));
    }
    const std::uint64_t next_epoch = CacheCoordinatorTestAccess::NextAccessEpoch(coordinator_);
    const std::optional<WriteBackOperation> op = EvictOldestAndDrain();
    REQUIRE(op.has_value());
    transfers_.CompleteWriteBack(op->op_id);
    for (std::size_t member = 0; member < keys.size(); ++member) {
        INFO(member);
        const PrefixCacheIndex& index = coordinator_.GroupPrefixIndex(static_cast<std::int32_t>(keys[member].group_id));
        const PrefixCacheIndex::CachedBlockMetadata host =
            *index.MetadataFor(host_pool_, index.Find(host_pool_, keys[member])->Location());
        CHECK(host.eviction.last_access_epoch == device[member].eviction.last_access_epoch);
        CHECK(host.eviction.last_access_epoch < next_epoch);
        CHECK(host.eviction.logical_block_index == device[member].eviction.logical_block_index);
        CHECK(host.eviction.logical_block_index != -1);
        CHECK(host.eviction.boundary_kind == device[member].eviction.boundary_kind);
        CHECK_FALSE(host.eviction.was_acquired);
    }
}

// The write-back transaction under KV parallelism: the fixture's Full group
// dealt over two shards, a block's bucket its slot % 2.
class ShardedWriteBackTransactionTest : public WriteBackTransactionTest {
protected:
    ShardedWriteBackTransactionTest() : WriteBackTransactionTest(/*full_shard_count=*/2, /*num_snapshot_pages=*/0) {}
};

// MembersAlreadyOnTheHostBorrowedAndCopiedPublishTogether with the members in
// other buckets than their Device copies. X's pages alternate buckets 0 and 1,
// and X's write-back carries them into Host blocks of the same buckets. The
// Device's bucket-0 slots are held before Y is admitted, so every Full block of
// Y lands in bucket 1, and the Host holds Y's page at 20 in bucket 0. Y's
// segment borrows X's pages and holds that entry, whatever their buckets, and
// copies only its tail and checkpoints, each row within one bucket; it
// publishes at X's ACK.
TEST_CASE_METHOD(scheduler_test::Prepared<ShardedWriteBackTransactionTest>,
                 "ShardedWriteBackTransactionTest.MembersInAnotherBucketThanTheirDeviceCopyAreNotCopied") {
    std::vector<BlockTable> tables(4);
    const TailPublication x_tail = *PublishFinal(tables, MakeTokens(18));
    const std::vector<CacheKey> x = KeysOf(hashes_, x_tail);
    coordinator_.Free(tables);
    const std::optional<WriteBackOperation> x_op = EvictOldestAndDrain();
    REQUIRE(x_op.has_value());
    // The bucket of each of X's pages on the Host.
    std::vector<std::int32_t> x_host_buckets;
    for (std::size_t page = 0; page < 4; ++page) {
        const auto row = std::ranges::find_if(x_op->transfers, [&](const CacheTransfer& transfer) {
            return transfer.group_id == 0 && transfer.content_hash == x[page].content_hash.ToString();
        });
        REQUIRE(row != x_op->transfers.end());
        x_host_buckets.push_back((row->destination_page - 1) % 2);
    }
    REQUIRE(x_host_buckets == (std::vector<std::int32_t>{0, 1, 0, 1}));
    // Six bucket-0 slots held in three parents leave six bucket-1 slots, as
    // many as Y's Full blocks.
    const std::size_t held_before = held_.size();
    for (CacheBlockRef& block : pool_.AcquireBlocksInBuckets(0, std::array<std::int32_t, 6>{})) {
        held_.push_back(std::move(block));
    }
    std::vector<std::int32_t> y_tokens = MakeTokens(16);
    for (std::int32_t i = 0; i < 6; ++i) {
        y_tokens.push_back(700 + i);
    }
    const TailPublication y_tail = *PublishFinal(tables, y_tokens);
    coordinator_.Free(tables);
    held_.resize(held_before);
    for (std::size_t page = 0; page < 5; ++page) {
        const std::optional<CacheBlockLocation> location =
            CacheCoordinatorTestAccess::DeviceLocationOf(coordinator_, 0, Key(hashes_[page], 0));
        REQUIRE(location.has_value());
        {
            INFO("page " << page);
            REQUIRE(coordinator_.Allocator(0).BucketOf(*location) == 1);
        }
    }
    CacheBlockRef page = host_pool_.AcquireBlocksInBuckets(0, std::array<std::int32_t, 1>{0}).front();
    coordinator_.Host().CacheHostBlock(page, Key(hashes_[4], 0), std::nullopt);
    page.reset();
    const std::vector<CacheKey> y_own = KeysOf({}, y_tail);
    const std::optional<WriteBackOperation> y_op = EvictOldestAndDrain();
    REQUIRE(y_op.has_value());
    {
        INFO("the tail's KV block and its three checkpoints");
        REQUIRE(y_op->transfers.size() == 4u);
    }
    for (const CacheTransfer& transfer : y_op->transfers) {
        CHECK(transfer.content_hash == y_tail.hash.ToString());
        const std::int32_t shards = coordinator_.Allocator(static_cast<std::int32_t>(transfer.group_id)).ShardCount();
        CHECK((transfer.source_page - 1) % shards == (transfer.destination_page - 1) % shards);
    }
    const TierTransferManager::WriteBackStats& stats = transfers_.WriteBackStatsFor(HostStoreCause::kEviction);
    CHECK(stats.host_cached == 1u);
    CHECK(stats.in_flight == 4u);
    CHECK(stats.ops == 2u);

    CHECK(transfers_.CompleteWriteBack(y_op->op_id).empty());
    CHECK(HostEntries(y_own) == 0);
    CHECK(transfers_.CompleteWriteBack(x_op->op_id).size() == 8u + 9u);
    CHECK(HostEntries(x) == 8);
    CHECK(HostEntries(y_own) == 4);
    CHECK(coordinator_.Host().NumHostCachedBlocks() == 8 + 1 + 4);
    CHECK(stats.cancelled == 0u);
}

// ---------------------------------------------------------------------------
// A restore under the write-back policy evicts cache for the tables it
// rebuilds through the admission planner, and records what it evicts as an
// admission does -- each victim set as one segment, every set it takes -- so
// the plan's drain (StartEvictionStores, called here where the scheduler calls
// it, right after the build) writes it back and the ACK publishes it on the
// Host. One Full group, a block per page of two tokens, and a snapshot pool
// for the retracted request's image.
// ---------------------------------------------------------------------------

// With the demand of an admission -- six blocks on a Device whose six parents
// hold two other prompts' pages, X's four and Y's two -- a restore records the
// same two segments, one per prompt with every page of it, and its drain
// copies the same rows into the same Host blocks; at the ACK every page is on
// the Host. Each path runs twice from the same start: once to read its
// records, once to drain them.
TEST_CASE("RestoreWriteBackTest.ARestoreWritesBackWhatItEvicts") {
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
    };
    const std::vector<std::string> x = ContentHashes({{1, 2}, {3, 4}, {5, 6}, {7, 8}});
    const std::vector<std::string> y = ContentHashes({{9, 10}, {11, 12}});
    // The admission's, then the restore's: the keys each recorded, segment by
    // segment, and the rows each drain copied.
    std::vector<std::vector<std::vector<CacheKey>>> recorded;
    std::vector<std::vector<CacheTransfer>> copied;
    for (const bool restore : {false, true}) {
        for (const bool drain : {false, true}) {
            INFO("restore " << restore << ", drain " << drain);
            BlockPool pool(6, {1});
            BlockPool host_pool(8, {1});
            BlockPool snapshot_pool(8, {1});
            CacheCoordinator coordinator = MakeCoordinator(
                specs, 2, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, &snapshot_pool,
                /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true,
                /*checkpoint_retention_requests=*/0);
            TierTransferManager transfers(coordinator);
            // A retracted request's five blocks, imaged into the snapshot pool.
            std::vector<BlockTable> tables(1);
            REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/10));
            auto image = coordinator.TakeImage(tables, /*num_tokens=*/10, NoHostSlots(1));
            REQUIRE(image);
            image->store_pairs.clear();
            coordinator.Free(tables);
            // X's four pages, then Y's two, fill the Device.
            REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/8));
            CacheCompletedBlocksForTest(coordinator, tables, x,
                                        CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                        /*first_new_prefix_page=*/0, /*num_computed_tokens=*/8,
                                        CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                        /*publish_state=*/false);
            coordinator.Free(tables);
            REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/4));
            CacheCompletedBlocksForTest(coordinator, tables, y,
                                        CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                        /*first_new_prefix_page=*/0, /*num_computed_tokens=*/4,
                                        CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                        /*publish_state=*/false);
            coordinator.Free(tables);
            REQUIRE(pool.NumEmptyLcmBlocks() == 0);

            // The image's five blocks and the reserve's one, or six fresh ones.
            if (restore) {
                std::vector<GroupDemand> demands{GroupDemand{.extent = DenseGrowth{0}, .reserve_tokens = 1}};
                REQUIRE(RestoreDemands(coordinator, image->image, tables, demands, /*access_epoch=*/1));
            } else {
                REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/12));
            }
            CHECK(coordinator.GroupPrefixIndex(0).NumEntries(pool) == 0);
            if (!drain) {
                std::vector<std::vector<CacheKey>>& segment_keys = recorded.emplace_back();
                for (CacheEvictor::EvictedSegment& segment : coordinator.TakeEvictedSegments()) {
                    std::vector<CacheKey>& member_keys = segment_keys.emplace_back();
                    for (const CacheEvictor::EvictedBlock& member : segment.members) {
                        member_keys.push_back(member.key);
                    }
                    coordinator.Host().SettleEvictedSegment(std::move(segment), /*placed_on_host=*/false);
                }
                coordinator.Free(tables);
                continue;
            }
            const std::optional<WriteBackOperation> op = transfers.StartEvictionStores();
            REQUIRE(op.has_value());
            copied.push_back(op->transfers);
            transfers.CompleteWriteBack(op->op_id);
            for (const std::vector<std::string>& prompt : {x, y}) {
                for (const std::string& hash : prompt) {
                    {
                        INFO(hash);
                        CHECK(coordinator.Host().ContainsHostCachedBlock(Key(hash, 0)));
                    }
                }
            }
            CHECK_FALSE(transfers.HasAnyInFlight());
            coordinator.Free(tables);
        }
    }
    REQUIRE(recorded.size() == 2u);
    // Deepest page first, X (the older) before Y.
    CHECK(recorded[0] == (std::vector<std::vector<CacheKey>>{
                             {Key(x[3], 0), Key(x[2], 0), Key(x[1], 0), Key(x[0], 0)},
                             {Key(y[1], 0), Key(y[0], 0)},
                         }));
    CHECK(recorded[1] == recorded[0]);
    REQUIRE(copied.size() == 2u);
    CHECK(copied[0].size() == 6u);
    CHECK(copied[1] == copied[0]);
}

// The Host holds pages 2 and 3, written back earlier, and the Device the
// pages 0 and 1 they continue. A restore that evicts pages 0 and 1 writes
// them back, so after its ACK the Host holds the whole chain and the
// collection of dead entries takes none of it. Dropped, they would leave
// pages 2 and 3 under a gap on both tiers, for the collection to take too.
TEST_CASE("RestoreWriteBackTest.ARestoreKeepsTheHostSuffixItsVictimsContinue") {
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
    };
    BlockPool pool(4, {1});
    BlockPool host_pool(8, {1});
    BlockPool snapshot_pool(8, {1});
    CacheCoordinator coordinator = MakeCoordinator(
        specs, 2, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, &snapshot_pool,
        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
    TierTransferManager transfers(coordinator);
    std::vector<BlockTable> tables(1);
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/6));
    auto image = coordinator.TakeImage(tables, /*num_tokens=*/6, NoHostSlots(1));
    REQUIRE(image);
    image->store_pairs.clear();
    coordinator.Free(tables);
    const std::vector<std::string> hashes = ContentHashes({{1, 2}, {3, 4}, {5, 6}, {7, 8}});
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/8));
    CacheCompletedBlocksForTest(coordinator, tables, hashes, CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                /*first_new_prefix_page=*/0, /*num_computed_tokens=*/8, CacheBoundaryKind::kEndpoint,
                                /*stream_completed_to_host=*/false, /*publish_state=*/false);
    coordinator.Free(tables);
    for (const std::string& hash : {hashes[2], hashes[3]}) {
        CacheBlockRef block = host_pool.AcquireBlock(0);
        coordinator.Host().CacheHostBlock(block, Key(hash, 0), std::nullopt);
        const std::optional<CacheBlockLocation> location =
            CacheCoordinatorTestAccess::DeviceLocationOf(coordinator, 0, Key(hash, 0));
        REQUIRE(location.has_value());
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(coordinator, 0, *location));
    }
    REQUIRE(pool.NumEmptyLcmBlocks() == 2);

    std::vector<GroupDemand> demands{GroupDemand{.extent = DenseGrowth{0}, .reserve_tokens = 1}};
    REQUIRE(RestoreDemands(coordinator, image->image, tables, demands, /*access_epoch=*/1));
    CHECK(coordinator.DeviceEvictions().restore.blocks == 2u);
    const std::optional<WriteBackOperation> op = transfers.StartEvictionStores();
    {
        INFO("the restore recorded pages 0 and 1");
        REQUIRE(op.has_value());
    }
    CHECK(op->transfers.size() == 2u);
    transfers.CompleteWriteBack(op->op_id);
    coordinator.CollectDeadEntries();
    for (const std::string& hash : hashes) {
        {
            INFO(hash);
            CHECK(coordinator.Host().ContainsHostCachedBlock(Key(hash, 0)));
        }
    }
    coordinator.Free(tables);
}

// The oldest entry a restore short of one block finds is a tail a turn's
// finish marked superseded (MarkSupersededStateInput). It leaves as the
// reclaim of the request that superseded it, as under an admission and under
// either write policy: recorded nowhere, written back never, and not counted
// as the restore's, so every block counted as evicted for the cache still
// lands in one outcome of the drain.
TEST_CASE("RestoreWriteBackTest.ARestoreDropsASupersededInputRatherThanWritingItBack") {
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
    };
    for (const bool write_back : {true, false}) {
        INFO(write_back);
        BlockPool pool(4, {1});
        BlockPool host_pool(8, {1});
        BlockPool snapshot_pool(8, {1});
        CacheCoordinator coordinator = MakeCoordinator(
            specs, 2, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, &snapshot_pool,
            /*stream_device_cache_to_host=*/!write_back, /*write_back_evictions=*/write_back,
            /*checkpoint_retention_requests=*/0);
        TierTransferManager transfers(coordinator);
        std::vector<BlockTable> tables(1);
        REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/2));
        auto image = coordinator.TakeImage(tables, /*num_tokens=*/2, NoHostSlots(1));
        REQUIRE(image);
        image->store_pairs.clear();
        coordinator.Free(tables);
        // Two pages and a one-token tail, the tail marked superseded once published.
        const std::vector<std::int32_t> tokens = MakeTokens(5);
        const std::vector<std::string> pages = ContentHashes({{tokens[0], tokens[1]}, {tokens[2], tokens[3]}});
        const TailPublication tail{.tail_tokens = 1,
                                   .hash = ContentHash{HashPrefixPage(token_span(tokens).subspan(4), pages.back())}};
        REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/5));
        const std::uint64_t epoch = CacheCoordinatorTestAccess::NextAccessEpoch(coordinator);
        coordinator.CacheCompletedBlocks(
            tables,
            RequestProgress{.completed_pages = CompletedPages{.prefix_hashes = pages,
                                                              .first_new_prefix_page = 0,
                                                              .tail = tail,
                                                              .boundary_kind = CacheBoundaryKind::kEndpoint},
                            .num_computed_tokens = 5},
            epoch);
        coordinator.Free(tables);
        coordinator.MarkSupersededStateInput(tail.hash, epoch);
        REQUIRE(pool.NumEmptyLcmBlocks() == 1);

        std::vector<GroupDemand> demands{GroupDemand{.extent = DenseGrowth{0}, .reserve_tokens = 1}};
        REQUIRE(RestoreDemands(coordinator, image->image, tables, demands, /*access_epoch=*/1));
        CHECK_FALSE(
            CacheCoordinatorTestAccess::DeviceLocationOf(coordinator, 0, Key(tail.hash.ToString(), 0)).has_value());
        const CacheEvictor::DeviceEvictionStats& evictions = coordinator.DeviceEvictions();
        CHECK(evictions.request_reclaim.blocks == 1u);
        CHECK(evictions.restore.blocks == 0u);
        {
            INFO("nothing was recorded");
            CHECK_FALSE(transfers.StartEvictionStores().has_value());
        }
        CHECK(coordinator.Host().NumHostCachedBlocks() == 0);
        const TierTransferManager::WriteBackStats& stats = transfers.WriteBackStatsFor(HostStoreCause::kEviction);
        std::uint64_t outcomes =
            stats.host_cached + stats.in_flight + stats.no_placement + coordinator.DeadEntriesNotWrittenBack();
        for (const std::uint64_t blocks : stats.blocks) {
            outcomes += blocks;
        }
        CHECK(outcomes == evictions.admission.blocks + evictions.stranded_suffix.blocks + evictions.restore.blocks);
        coordinator.Free(tables);
    }
}

// A restore whose only victim is a superseded tail adds a record that stays
// empty, and erases it before it returns. An admission later in the same
// plan then records the one segment the drain takes, dated by its newest
// member; and a cache clear before any drain finds no record left behind.
TEST_CASE("RestoreWriteBackTest.AnEmptyRestoreRecordDoesNotShiftTheAdmissionsEpochs") {
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
    };
    for (const bool admit_after_restore : {true, false}) {
        INFO(admit_after_restore);
        BlockPool pool(4, {1});
        BlockPool host_pool(8, {1});
        BlockPool snapshot_pool(8, {1});
        CacheCoordinator coordinator = MakeCoordinator(
            specs, 2, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, &snapshot_pool,
            /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
        std::vector<BlockTable> tables(1);
        REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/2));
        auto image = coordinator.TakeImage(tables, /*num_tokens=*/2, NoHostSlots(1));
        REQUIRE(image);
        image->store_pairs.clear();
        coordinator.Free(tables);
        const std::vector<std::int32_t> tokens = MakeTokens(5);
        const std::vector<std::string> pages = ContentHashes({{tokens[0], tokens[1]}, {tokens[2], tokens[3]}});
        const TailPublication tail{.tail_tokens = 1,
                                   .hash = ContentHash{HashPrefixPage(token_span(tokens).subspan(4), pages.back())}};
        REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/5));
        const std::uint64_t epoch = CacheCoordinatorTestAccess::NextAccessEpoch(coordinator);
        coordinator.CacheCompletedBlocks(
            tables,
            RequestProgress{.completed_pages = CompletedPages{.prefix_hashes = pages,
                                                              .first_new_prefix_page = 0,
                                                              .tail = tail,
                                                              .boundary_kind = CacheBoundaryKind::kEndpoint},
                            .num_computed_tokens = 5},
            epoch);
        coordinator.Free(tables);
        coordinator.MarkSupersededStateInput(tail.hash, epoch);

        std::vector<GroupDemand> demands{GroupDemand{.extent = DenseGrowth{0}, .reserve_tokens = 1}};
        REQUIRE(RestoreDemands(coordinator, image->image, tables, demands, /*access_epoch=*/1));
        REQUIRE(coordinator.DeviceEvictions().request_reclaim.blocks == 1u);
        if (!admit_after_restore) {
            CHECK(coordinator.ClearDeviceCache());
            coordinator.Free(tables);
            continue;
        }
        // One block on a full Device: page 1 leaves, a segment of its own.
        std::vector<BlockTable> admitted(1);
        REQUIRE(AdmitForTest(coordinator, admitted, /*num_tokens=*/2));
        std::vector<CacheEvictor::EvictedSegment> segments = coordinator.TakeEvictedSegments();
        REQUIRE(segments.size() == 1u);
        REQUIRE(segments[0].members.size() == 1u);
        CHECK(segments[0].members[0].key == Key(pages[1], 0));
        CHECK(segments[0].newest_access_epoch == epoch);
        coordinator.Host().SettleEvictedSegment(std::move(segments[0]), /*placed_on_host=*/false);
        coordinator.Free(admitted);
        coordinator.Free(tables);
    }
}

// A restore evicts X's four pages, and its write-back stays unacknowledged
// across three more plans, each draining and collecting dead entries as the
// scheduler does: the first admits a request that evicts Y's two pages and
// drains them in an op of its own, the other two drain nothing. Until the
// restore's ACK, the pending stores alone hold X's tree nodes -- neither tier
// holds X, the collection leaves it -- and nothing of X is published, while
// Y's segment publishes at its own ACK. Once both ACKs are in, no Host entry
// is pinned, no store is out, and the cache clears.
TEST_CASE("RestoreWriteBackTest.ARestoreRecordWaitsForItsAckAcrossPlans") {
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
    };
    BlockPool pool(6, {1});
    BlockPool host_pool(8, {1});
    BlockPool snapshot_pool(8, {1});
    CacheCoordinator coordinator = MakeCoordinator(
        specs, 2, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, &snapshot_pool,
        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
    TierTransferManager transfers(coordinator);
    const BoundaryTree& tree = CacheCoordinatorTestAccess::BoundaryTreeOf(coordinator);
    std::vector<BlockTable> tables(1);
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/6));
    auto image = coordinator.TakeImage(tables, /*num_tokens=*/6, NoHostSlots(1));
    REQUIRE(image);
    image->store_pairs.clear();
    coordinator.Free(tables);
    // X's four pages, then Y's two, fill the Device.
    const std::vector<std::string> x = ContentHashes({{1, 2}, {3, 4}, {5, 6}, {7, 8}});
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/8));
    CacheCompletedBlocksForTest(coordinator, tables, x, CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                /*first_new_prefix_page=*/0, /*num_computed_tokens=*/8, CacheBoundaryKind::kEndpoint,
                                /*stream_completed_to_host=*/false, /*publish_state=*/false);
    coordinator.Free(tables);
    const std::vector<std::string> y = ContentHashes({{9, 10}, {11, 12}});
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/4));
    CacheCompletedBlocksForTest(coordinator, tables, y, CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                /*first_new_prefix_page=*/0, /*num_computed_tokens=*/4, CacheBoundaryKind::kEndpoint,
                                /*stream_completed_to_host=*/false, /*publish_state=*/false);
    coordinator.Free(tables);
    REQUIRE(pool.NumEmptyLcmBlocks() == 0);

    // The image's three blocks and the reserve's one: X, the older, leaves.
    std::vector<BlockTable> restored(1);
    std::vector<GroupDemand> demands{GroupDemand{.extent = DenseGrowth{0}, .reserve_tokens = 1}};
    REQUIRE(RestoreDemands(coordinator, image->image, restored, demands, /*access_epoch=*/1));
    const std::optional<WriteBackOperation> restore_op = transfers.StartEvictionStores();
    REQUIRE(restore_op.has_value());
    REQUIRE(restore_op->transfers.size() == 4u);
    coordinator.CollectDeadEntries();

    // Two blocks on the full Device: Y leaves, in an op of its own.
    std::vector<BlockTable> admitted(1);
    REQUIRE(AdmitForTest(coordinator, admitted, /*num_tokens=*/4));
    const std::optional<WriteBackOperation> admission_op = transfers.StartEvictionStores();
    REQUIRE(admission_op.has_value());
    CHECK(admission_op->transfers.size() == 2u);
    coordinator.CollectDeadEntries();
    for (std::int32_t plan = 0; plan < 2; ++plan) {
        CHECK_FALSE(transfers.StartEvictionStores().has_value());
        coordinator.CollectDeadEntries();
    }
    for (const std::string& hash : x) {
        const BoundaryTree::Node* node = tree.Find(ContentHash{hash});
        {
            INFO(hash);
            REQUIRE(node != nullptr);
        }
        {
            INFO(hash);
            CHECK(node->PendingHostStores() == 1);
        }
        {
            INFO(hash);
            CHECK_FALSE(node->OnDevice());
        }
        {
            INFO(hash);
            CHECK_FALSE(coordinator.Host().ContainsHostCachedBlock(Key(hash, 0)));
        }
    }

    {
        INFO("Y's pages");
        CHECK(transfers.CompleteWriteBack(admission_op->op_id).size() == 2u);
    }
    {
        INFO("X's pages");
        CHECK(transfers.CompleteWriteBack(restore_op->op_id).size() == 4u);
    }
    for (const std::string& hash : x) {
        {
            INFO(hash);
            CHECK(coordinator.Host().ContainsHostCachedBlock(Key(hash, 0)));
        }
        {
            INFO(hash);
            CHECK(tree.Find(ContentHash{hash})->PendingHostStores() == 0);
        }
    }
    CHECK(coordinator.Host().NumPinnedHostCachedBlocks() == 0);
    CHECK_FALSE(transfers.HasAnyInFlight());
    coordinator.Free(restored);
    coordinator.Free(admitted);
    CHECK(coordinator.ClearCache());
}

// ARestoreWritesBackWhatItEvicts under KV parallelism, a parent holding one
// block of each bucket. X's pages fill the first parent, page j in bucket j,
// and the Host holds X's deepest page, written back earlier, in bucket 0. The
// image's two published pages ride Host entries in bucket 1, page 1's own
// bucket and not page 0's; page 0 is still cached on the Device, page 1 is
// not. With one bucket-1 hole left on the Device, the restore is short of
// room only in the bucket of the image's tail, yet X's pages leave deepest
// first, down to the one in that bucket, as one segment over every bucket
// they span: every member is written back, each copy within one bucket, X's
// deepest page as its Host entry. The restore claims page 0, copying nothing
// for it although its Host entry lies in another bucket, loads page 1 within
// bucket 1, and copies the tail onto the page X left in the tail's bucket,
// behind that page's write-back: both copies stay in that bucket.
class ShardedRestoreWriteBackTest : public scheduler_test::Fixture, public scheduler_test::Parameter<std::int32_t> {};

const auto kShardedRestoreWriteBackTestCases =
    scheduler_test::NumberedCases<ShardedRestoreWriteBackTest::ParamType>(std::array{2, 8});

PARAMETERIZED_TEST_CASE(ShardedRestoreWriteBackTest, ARestoreWritesBackWhatItEvicts, "KvShards") {
    const std::int32_t shards = GetParam();
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull,
                       .cache_blocks_per_lcm_block = shards,
                       .block_granularity = 2,
                       .shard_count = shards},
    };
    BlockPool pool(3, {shards});
    BlockPool host_pool(4, {shards});
    BlockPool snapshot_pool(2, {shards});
    CacheCoordinator coordinator = MakeCoordinator(
        specs, 2, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, &snapshot_pool,
        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
    TierTransferManager transfers(coordinator);
    const GroupAllocator& allocator = coordinator.Allocator(0);
    std::vector<std::vector<std::int32_t>> x_pages;
    for (std::int32_t page = 0; page < shards; ++page) {
        x_pages.push_back({2 * page + 1, 2 * page + 2});
    }
    const std::vector<std::string> x = ContentHashes(x_pages);
    std::vector<BlockTable> tables(1);
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/2 * shards));
    CacheCompletedBlocksForTest(coordinator, tables, x, CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                /*first_new_prefix_page=*/0, /*num_computed_tokens=*/2 * shards,
                                CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                /*publish_state=*/false);
    coordinator.Free(tables);
    CacheBlockRef written_back = host_pool.AcquireBlocksInBuckets(0, std::array<std::int32_t, 1>{0}).front();
    coordinator.Host().CacheHostBlock(written_back, Key(x.back(), 0), std::nullopt);
    written_back.reset();

    const std::vector<std::string> image_pages = ContentHashes({{101, 102}, {103, 104}});
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/5));
    CacheCompletedBlocksForTest(coordinator, tables, image_pages,
                                CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                /*first_new_prefix_page=*/0, /*num_computed_tokens=*/5, CacheBoundaryKind::kChunk,
                                /*stream_completed_to_host=*/false, /*publish_state=*/false);
    std::vector<std::int32_t> image_buckets;
    for (const CacheBlockRef& block : tables[0].Blocks()) {
        image_buckets.push_back(allocator.BucketOf(block->Location()));
    }
    REQUIRE(image_buckets == (std::vector<std::int32_t>{0, 1, 2 % shards}));
    const std::int32_t tail_bucket = image_buckets[2];
    const CacheBlockLocation page0 = tables[0].Blocks()[0]->Location();
    std::vector<std::vector<ImageSlot>> host_slots = coordinator.PublishedDataSlots(tables, /*num_tokens=*/5);
    REQUIRE(host_slots[0].size() == 2u);
    for (ImageSlot& slot : host_slots[0]) {
        CacheBlockRef host = host_pool.AcquireBlocksInBuckets(0, std::array<std::int32_t, 1>{1}).front();
        coordinator.Host().CacheHostBlock(host, slot.key, std::nullopt);
        slot.block = std::move(host);
    }
    auto image = coordinator.TakeImage(tables, /*num_tokens=*/5, host_slots);
    REQUIRE(image);
    image->store_pairs.clear();
    host_slots.clear();
    coordinator.Free(tables);
    const std::optional<CacheBlockLocation> page1 =
        CacheCoordinatorTestAccess::DeviceLocationOf(coordinator, 0, Key(image_pages[1], 0));
    REQUIRE(page1.has_value());
    REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(coordinator, 0, *page1));
    // Every Device hole and empty parent held but one bucket-1 hole.
    std::vector<CacheBlockRef> held = pool.AcquireBlocks(0, pool.NumFreeSlots(0) + shards * pool.NumEmptyLcmBlocks());
    held.erase(std::ranges::find_if(
        held, [&](const CacheBlockRef& block) { return allocator.BucketOf(block->Location()) == 1; }));

    std::vector<BlockTable> restored(1);
    std::vector<GroupDemand> demands{GroupDemand{.extent = DenseGrowth{0}, .reserve_tokens = 1}};
    const std::optional<AdmissionResult> restore =
        RestoreDemands(coordinator, image->image, restored, demands, /*access_epoch=*/1);
    REQUIRE(restore.has_value());
    CHECK(coordinator.DeviceEvictions().restore.blocks == static_cast<std::uint64_t>(shards - tail_bucket));
    {
        INFO("page 0 is claimed");
        CHECK(restored[0].Blocks()[0]->Location() == page0);
    }
    CHECK(allocator.BucketOf(image->image.tables[0].slots[0].block->Location()) != allocator.BucketOf(page0));
    {
        INFO("page 1 alone is loaded");
        REQUIRE(restore->load_pairs.size() == 1u);
    }
    CHECK(restore->load_pairs[0].key == Key(image_pages[1], 0));
    CHECK(allocator.BucketOf(restore->load_pairs[0].source->Location()) ==
          allocator.BucketOf(restore->load_pairs[0].destination->Location()));
    REQUIRE(restore->snapshot_pairs.size() == 1u);
    const BlockTransfer& tail_copy = restore->snapshot_pairs[0];
    CHECK(allocator.BucketOf(tail_copy.source->Location()) == allocator.BucketOf(tail_copy.destination->Location()));

    const std::optional<WriteBackOperation> op = transfers.StartEvictionStores();
    REQUIRE(op.has_value());
    {
        INFO("all but the deepest");
        CHECK(op->transfers.size() == static_cast<std::size_t>(shards - tail_bucket - 1));
    }
    CHECK(transfers.WriteBackStatsFor(HostStoreCause::kEviction).host_cached == 1u);
    for (const CacheTransfer& transfer : op->transfers) {
        // A page's bucket is (page id - 1) % shard_count (BucketOf).
        CHECK((transfer.source_page - 1) % shards == (transfer.destination_page - 1) % shards);
    }
    const auto tail_page_write_back =
        std::ranges::find(op->transfers, allocator.ResolveDeviceCacheBlockId(tail_copy.destination->Location()),
                          &CacheTransfer::source_page);
    {
        INFO("the tail lands on a page X's write-back reads");
        REQUIRE(tail_page_write_back != op->transfers.end());
    }
    CHECK((tail_page_write_back->destination_page - 1) % shards == allocator.BucketOf(tail_copy.source->Location()));
    transfers.CompleteWriteBack(op->op_id);
    for (std::int32_t page = 0; page < shards; ++page) {
        const CacheKey key = Key(x[static_cast<std::size_t>(page)], 0);
        {
            INFO("page " << page);
            CHECK(coordinator.Host().ContainsHostCachedBlock(key) == (page >= tail_bucket));
        }
        {
            INFO("page " << page);
            CHECK(CacheCoordinatorTestAccess::DeviceLocationOf(coordinator, 0, key).has_value() ==
                  (page < tail_bucket));
        }
    }
    CHECK_FALSE(transfers.HasAnyInFlight());
    coordinator.Free(restored);
}

// ---------------------------------------------------------------------------
// The eviction write-back across plans. A plan builds -- its admissions and
// restores evict and record segments -- then drains the records into one op
// (StartEvictionStores) and collects the dead entries (CollectDeadEntries),
// as Scheduler::NextExecutionPlan does; the runtime acknowledges each op any
// number of plans later. Until its last ACK, a segment's stores hold its tree
// nodes (PendingHostStores); a later drain borrows the block of a key a
// store still carries instead of copying it again; and the settlement at the
// last ACK publishes the members, or cancels those no probe could resume
// from any more.
// ---------------------------------------------------------------------------

// AnEvictionDrainBorrowsAnImagesTicket with an earlier eviction write-back's
// ticket. The same prompt is published on the Device again while its
// write-back is still out -- neither tier indexes it, so a later request
// computed it again -- and a later plan evicts it again. That plan's drain
// borrows every member from the op still out and issues no store of its own:
// the second segment waits for the first one's op, and the two hold the tree
// nodes together (PendingHostStores). The one ACK publishes both, in drain
// order, onto the same Host entries: each key crossed once, and nothing stays
// pinned or in flight.
TEST_CASE_METHOD(scheduler_test::Prepared<WriteBackTransactionTest>,
                 "WriteBackTransactionTest.ADrainBorrowingAnEarlierWriteBackIssuesNoStore") {
    const std::vector<std::int32_t> tokens = MakeTokens(18);
    std::vector<BlockTable> tables(4);
    const TailPublication tail = *PublishFinal(tables, tokens);
    const std::vector<std::string> pages = hashes_;
    const std::vector<CacheKey> keys = KeysOf(pages, tail);
    coordinator_.Free(tables);
    const std::optional<WriteBackOperation> op = EvictOldestAndDrain();
    REQUIRE(op.has_value());
    REQUIRE(op->transfers.size() == 8u);
    PublishFinal(tables, tokens);
    coordinator_.Free(tables);

    {
        INFO("every member borrowed");
        CHECK_FALSE(EvictOldestAndDrain().has_value());
    }
    const TierTransferManager::WriteBackStats& stats = transfers_.WriteBackStatsFor(HostStoreCause::kEviction);
    CHECK(stats.ops == 1u);
    CHECK(stats.in_flight == 8u);
    CHECK(stats.blocks == (std::vector<std::uint64_t>{5, 1, 1, 1}));
    for (const std::string& page : pages) {
        {
            INFO("a hold per segment");
            CHECK(NodeOf(page).PendingHostStores() == 2);
        }
    }
    {
        INFO("the tail block and its checkpoints, twice");
        CHECK(NodeOf(tail.hash.ToString()).PendingHostStores() == 2 * 4);
    }
    CHECK(HostEntries(keys) == 0);

    {
        INFO("the first segment, then the second");
        CHECK(transfers_.CompleteWriteBack(op->op_id).size() == 8u + 8u);
    }
    CHECK(transfers_.CompleteWriteBack(op->op_id).empty());
    CHECK(HostEntries(keys) == 8);
    CHECK(coordinator_.Host().NumHostCachedBlocks() == 8);
    {
        INFO("two KV parents and three checkpoint parents");
        CHECK(host_pool_.NumEmptyLcmBlocks() == 32 - 5);
    }
    CHECK(stats.cancelled == 0u);
    for (const std::string& hash : {pages[0], pages[1], pages[2], pages[3], tail.hash.ToString()}) {
        CHECK(NodeOf(hash).PendingHostStores() == 0);
    }
    CHECK(coordinator_.Host().NumPinnedHostCachedBlocks() == 0);
    CHECK_FALSE(transfers_.HasAnyInFlight());
}

// ASegmentPublishesOnlyAtItsLastAck's two ops, Y's own landing first. Eight
// tails without a checkpoint then arrive under the last page, and the
// per-prior cap drops X's tail and Y's while both segments are out. Each
// segment is judged at its last ACK, as the Host then stands: the settlement
// cancels a member no probe could resume from. X's settles first: its tail
// and checkpoints are cancelled, and its pages publish, Y's checkpoints still
// on their way under them. Y's then cancels all eight of its members: its
// own copies, landed as they were, and the pages it borrowed, which X's
// settlement just published. Once the next collection has run, nothing is
// left of either session or of the eight tails, and nothing stays pinned or
// in flight.
TEST_CASE_METHOD(scheduler_test::Prepared<WriteBackTransactionTest>,
                 "WriteBackTransactionTest.TheCapCancelsASegmentBetweenItsTwoAcks") {
    std::vector<BlockTable> tables(4);
    PublishFinal(tables, MakeTokens(18));
    const std::vector<std::string> pages = hashes_;
    coordinator_.Free(tables);
    const std::optional<WriteBackOperation> x_op = EvictOldestAndDrain();
    REQUIRE(x_op.has_value());
    std::vector<std::int32_t> y_tokens = MakeTokens(18);
    y_tokens[16] = 9000;
    PublishFinal(tables, y_tokens);
    coordinator_.Free(tables);
    const std::optional<WriteBackOperation> y_op = EvictOldestAndDrain();
    REQUIRE(y_op.has_value());
    REQUIRE(y_op->transfers.size() == 4u);
    {
        INFO("Y waits for X's op");
        CHECK(transfers_.CompleteWriteBack(y_op->op_id).empty());
    }

    PublishEightTailsWithoutCheckpoints(pages);
    REQUIRE(coordinator_.TailCapEvictions() == 2);
    transfers_.CompleteWriteBack(x_op->op_id);
    CHECK(transfers_.WriteBackStatsFor(HostStoreCause::kEviction).cancelled == 4u + 8u);
    coordinator_.CollectDeadEntries();
    CHECK(coordinator_.Host().NumHostCachedBlocks() == 0);
    CHECK(host_pool_.NumEmptyLcmBlocks() == 32);
    CHECK(Tree().Size() == 0u);
    CHECK(coordinator_.Host().NumPinnedHostCachedBlocks() == 0);
    CHECK_FALSE(transfers_.HasAnyInFlight());
}

// Random K3 sessions -- forked from earlier ones at random pages, resumed on
// what either tier holds, with a checkpoint at a chunk end now and then --
// published and evicted under pressure on a Device of 64 Full blocks, written
// back to a Host of 48 (16 and 12 parents at four Full blocks per parent) by
// each round's drain, the ACKs landing zero to three rounds late, out of order
// and now and then twice, the dead entries collected every round, and now and
// then eight tails without a checkpoint capping a session's own. A next turn
// that resumed at a tail checkpoint on the Device marks it superseded once it
// publishes, as the P role's finish does, so marked entries leave in segments
// beside recorded ones. After every round a hash has a tree node exactly while
// either tier holds an entry of it, a store is bringing one, or a node hangs
// under it, and every page or tail the Device holds has the page it follows
// there; every eviction an admission recorded or dropped lands in exactly one
// outcome of the drain; and once every ACK is in, no node holds a store and no
// Host entry is pinned. The parameter deals the Full group's pages over that
// many KV-parallel shards, so every copy row keeps its two ends in one bucket;
// a parent holds at least one Full block per shard, and the pools keep their
// Full capacity.
class WriteBackRandomTest : public scheduler_test::Fixture, public scheduler_test::Parameter<std::int32_t> {};

const auto kWriteBackRandomTestCases =
    scheduler_test::NumberedCases<WriteBackRandomTest::ParamType>(std::array{1, 2, 4, 8});

PARAMETERIZED_TEST_CASE(WriteBackRandomTest, TreeNodesLiveExactlyAsLongAsAnEntryOrAStore, "KvShards") {
    constexpr std::int32_t kP = 4;
    const std::int32_t packing = std::max(4, GetParam());
    BlockPool pool(/*num_lcm_blocks=*/64 / packing, {packing, 1, 1, 1});
    BlockPool host_pool(/*num_lcm_blocks=*/48 / packing, {packing, 1, 1, 1});
    CacheCoordinator coordinator = MakeCoordinator(
        std::vector<CacheGroupSpec>{
            {.attn_kind = AttnKind::kFull,
             .cache_blocks_per_lcm_block = packing,
             .block_granularity = kP,
             .shard_count = GetParam()},
            {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
            {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
            {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0}},
        kP, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
    TierTransferManager transfers{coordinator};
    std::mt19937 rng(20261029);
    std::vector<std::vector<std::int32_t>> sessions;
    // Every boundary ever published, with its tail tokens (0 for a page).
    std::vector<std::pair<std::string, std::int32_t>> boundaries;
    struct Ack {
        std::int32_t due;
        std::uint32_t op_id;
    };
    std::vector<Ack> acks;
    const auto land = [&](std::int32_t round, bool all) {
        std::vector<Ack> due;
        std::erase_if(acks, [&](const Ack& ack) {
            if (!all && ack.due > round) {
                return false;
            }
            due.push_back(ack);
            return true;
        });
        std::ranges::shuffle(due, rng);
        for (const Ack& ack : due) {
            transfers.CompleteWriteBack(ack.op_id);
            if (std::bernoulli_distribution(0.05)(rng)) {
                {
                    INFO("a repeated ACK");
                    CHECK(transfers.CompleteWriteBack(ack.op_id).empty());
                }
            }
        }
    };
    const BoundaryTree& tree = CacheCoordinatorTestAccess::BoundaryTreeOf(coordinator);
    const auto check_nodes = [&](std::int32_t round) {
        for (const auto& [hash, tail_tokens] : boundaries) {
            bool held = false;
            coordinator.Store().ForEachBoundaryKey(Key(hash, 0), tail_tokens, [&](std::size_t, const CacheKey& key) {
                held = held ||
                       coordinator.GroupPrefixIndex(static_cast<std::int32_t>(key.group_id)).Contains(pool, key) ||
                       coordinator.Host().ContainsHostCachedBlock(key);
            });
            const BoundaryTree::Node* node = tree.Find(ContentHash{hash});
            {
                INFO("round " << round);
                CHECK((node != nullptr) ==
                      (held || (node != nullptr && (node->PendingHostStores() > 0 || node->first_child != nullptr))));
            }
            if (node == nullptr) {
                {
                    INFO("round " << round << ": an entry without a node");
                    CHECK_FALSE(held);
                }
            }
            if (node != nullptr && node->parent != nullptr &&
                coordinator.GroupPrefixIndex(0).Contains(pool, Key(hash, 0))) {
                {
                    INFO("round " << round << ": a Device page or tail outlives the page it follows");
                    CHECK(coordinator.GroupPrefixIndex(0).Contains(pool, Key(node->parent->hash.ToString(), 0)));
                }
            }
        }
    };
    std::int32_t forks = 0;
    std::int32_t hits = 0;
    std::int32_t capped = 0;
    std::int32_t marked = 0;
    // Marked entries the admissions dropped (no request here reclaims its own
    // slots).
    std::uint64_t reclaimed_by_admissions = 0;
    for (std::int32_t round = 0; round < 300; ++round) {
        std::vector<std::int32_t> tokens =
            MakeTokens(std::uniform_int_distribution<std::int32_t>(2 * kP, 7 * kP - 1)(rng), 1000 * (round + 1));
        const double draw = std::uniform_real_distribution<double>(0, 1)(rng);
        if (!sessions.empty() && draw < 0.7) {
            // One of the last eight sessions, which the two tiers may still
            // hold.
            const std::vector<std::int32_t>& base =
                sessions[sessions.size() - 1 -
                         std::uniform_int_distribution<std::size_t>(
                             0, std::min<std::size_t>(sessions.size(), 8) - 1)(rng)];
            if (draw < 0.4 && base.size() < std::size_t{9} * kP) {
                // The session's next turn: all of it, and a few tokens more.
                tokens.resize(static_cast<std::size_t>(std::uniform_int_distribution<std::int32_t>(1, 2 * kP)(rng)));
                tokens.insert(tokens.begin(), base.begin(), base.end());
            } else {
                // A fork at some point of it.
                const auto shared = std::min<std::size_t>(
                    base.size(), static_cast<std::size_t>(std::uniform_int_distribution<std::int32_t>(
                                     kP, static_cast<std::int32_t>(tokens.size()) - 1)(rng)));
                std::copy_n(base.begin(), shared, tokens.begin());
            }
            ++forks;
        }
        const auto num_tokens = static_cast<std::int32_t>(tokens.size());
        const std::int32_t full_pages = num_tokens / kP;
        std::vector<std::vector<std::int32_t>> pages;
        for (std::int32_t page = 0; page < full_pages; ++page) {
            pages.emplace_back(tokens.begin() + page * kP, tokens.begin() + (page + 1) * kP);
        }
        const std::vector<std::string> hashes = ContentHashes(pages);
        std::optional<TailPublication> tail;
        if (num_tokens % kP != 0) {
            tail = TailPublication{
                .tail_tokens = num_tokens % kP,
                .hash = ContentHash{HashPrefixPage(
                    token_span(tokens).subspan(static_cast<std::size_t>(full_pages) * kP), hashes.back())}};
        }
        PrefixProbe probe =
            coordinator.Prober().ProbePromptPrefix({.prefix_hashes = std::span<const std::string>(hashes).first(
                                                        static_cast<std::size_t>((num_tokens - 1) / kP)),
                                                    .tokens = tokens,
                                                    .max_tokens = num_tokens - 1});
        const std::int32_t hit = std::max(probe.device.num_common_tokens, probe.host.num_common_tokens);
        // The Host suffix's full pages, which the Scheduler publishes on the
        // Device at admission (the Host keeps its copies).
        const std::int32_t device_full_pages = probe.device.full_page_tokens / kP;
        const std::int32_t extension_pages =
            std::max(probe.host.full_page_tokens - probe.device.full_page_tokens, 0) / kP;
        hits += hit > 0 ? 1 : 0;
        std::vector<BlockTable> tables(4);
        const std::uint64_t reclaimed_before = coordinator.DeviceEvictions().request_reclaim.blocks;
        const std::optional<AdmissionResult> admitted =
            AdmitForTest(coordinator, tables, std::move(probe), GroupDemand{.extent = DenseGrowth{num_tokens - hit}});
        reclaimed_by_admissions += coordinator.DeviceEvictions().request_reclaim.blocks - reclaimed_before;
        if (admitted) {
            for (std::int32_t page = 0; page < extension_pages; ++page) {
                coordinator.CacheFullBlocks(
                    tables,
                    std::span<const std::string>(hashes).subspan(static_cast<std::size_t>(device_full_pages) + page, 1),
                    admitted->access_epoch, device_full_pages + page, CacheBoundaryKind::kChunk);
            }
            coordinator.CacheCompletedBlocks(
                tables,
                RequestProgress{.completed_pages = CompletedPages{.prefix_hashes = hashes,
                                                                  .first_new_prefix_page = hit / kP,
                                                                  .tail = tail,
                                                                  .publish_state = true,
                                                                  .boundary_kind = CacheBoundaryKind::kEndpoint},
                                .num_computed_tokens = num_tokens},
                admitted->access_epoch);
            // As the P role's finish does under write-back: the end state
            // just published supersedes the tail checkpoint the session
            // resumed from on the Device.
            if (admitted->resumed_tail_hash) {
                coordinator.MarkSupersededStateInput(*admitted->resumed_tail_hash, admitted->access_epoch);
                ++marked;
            }
            for (const std::string& hash : hashes) {
                boundaries.emplace_back(hash, 0);
            }
            if (tail) {
                boundaries.emplace_back(tail->hash.ToString(), tail->tail_tokens);
            }
            sessions.push_back(tokens);
        }
        coordinator.Free(tables);
        // Now and then eight tails without a checkpoint after the last full
        // page of this session: the per-prior cap drops the session's own.
        if (admitted && full_pages > 0 && std::bernoulli_distribution(0.1)(rng)) {
            ++capped;
            for (std::int32_t extra = 1; extra <= TailTable::kMaxTailsPerPrior; ++extra) {
                std::vector<std::int32_t> other(tokens.begin(), tokens.begin() + full_pages * kP);
                other.push_back(100000 * (round + 1) + extra);
                std::vector<BlockTable> other_tables(4);
                if (AdmitForTest(coordinator, other_tables, full_pages * kP + 1)) {
                    const TailPublication other_tail{
                        .tail_tokens = 1,
                        .hash = ContentHash{HashPrefixPage(
                            token_span(other).subspan(static_cast<std::size_t>(full_pages) * kP), hashes.back())}};
                    coordinator.CacheCompletedBlocks(
                        other_tables,
                        RequestProgress{
                            .completed_pages = CompletedPages{.prefix_hashes = hashes,
                                                              .first_new_prefix_page = 0,
                                                              .tail = other_tail,
                                                              .boundary_kind = CacheBoundaryKind::kEndpoint},
                            .num_computed_tokens = full_pages * kP + 1},
                        CacheCoordinatorTestAccess::NextAccessEpoch(coordinator));
                    boundaries.emplace_back(other_tail.hash.ToString(), 1);
                }
                coordinator.Free(other_tables);
            }
        }
        // The plan's drain and collection; the ACKs of earlier plans land.
        if (const std::optional<WriteBackOperation> op = transfers.StartEvictionStores()) {
            for (const CacheTransfer& transfer : op->transfers) {
                REQUIRE(transfer.source_page > 0);
                // A page's bucket is (page id - 1) % shard_count (BucketOf).
                const std::int32_t shards =
                    coordinator.Allocator(static_cast<std::int32_t>(transfer.group_id)).ShardCount();
                {
                    INFO("round " << round);
                    CHECK((transfer.source_page - 1) % shards == (transfer.destination_page - 1) % shards);
                }
            }
            acks.push_back(
                Ack{.due = round + std::uniform_int_distribution<std::int32_t>(0, 3)(rng), .op_id = op->op_id});
        }
        coordinator.CollectDeadEntries();
        land(round, /*all=*/false);
        check_nodes(round);
    }
    land(/*round=*/0, /*all=*/true);
    coordinator.CollectDeadEntries();
    check_nodes(300);
    for (const auto& [hash, tail_tokens] : boundaries) {
        if (const BoundaryTree::Node* node = tree.Find(ContentHash{hash})) {
            CHECK(node->PendingHostStores() == 0);
        }
    }
    CHECK(coordinator.Host().NumPinnedHostCachedBlocks() == 0);
    CHECK_FALSE(transfers.HasAnyInFlight());

    // Every recorded or dropped eviction landed in one outcome. (A marked
    // entry evicted is counted as request reclaim, recorded nowhere.)
    const TierTransferManager::WriteBackStats& stats = transfers.WriteBackStatsFor(HostStoreCause::kEviction);
    const CacheEvictor::DeviceEvictionStats& device_evictions = coordinator.DeviceEvictions();
    std::uint64_t outcomes =
        stats.host_cached + stats.in_flight + stats.no_placement + coordinator.DeadEntriesNotWrittenBack();
    std::uint64_t copied = 0;
    for (const std::uint64_t blocks : stats.blocks) {
        outcomes += blocks;
        copied += blocks;
    }
    CHECK(outcomes == device_evictions.admission.blocks + device_evictions.stranded_suffix.blocks);
    // The run forked and continued sessions, resumed them, capped tails in
    // flight, and exercised cache pressure. Cancellation and re-copy counts
    // depend on replacement choices; the transaction cases check them exactly.
    CHECK(forks > 0);
    CHECK(hits > 0);
    CHECK(capped > 0);
    CHECK(marked > 0);
    {
        INFO("no marked checkpoint was evicted");
        CHECK(reclaimed_by_admissions > 0u);
    }
    CHECK(stats.ops > 0u);
    CHECK(stats.host_cached > 0u);
    CHECK(stats.in_flight > 0u);
    CHECK(stats.no_placement > 0u);
    CHECK(stats.cancelled <= copied);
    CHECK(stats.recopied <= copied);
    CHECK(coordinator.DeadEntriesNotWrittenBack() > 0u);
    // The collection counts under dead_entry too, so the Host plan's other
    // classes show it chose victims.
    const CacheEvictor::HostEvictionStats& host_evictions = coordinator.Evictor().HostEvictions();
    {
        INFO("the Host plan chose victims");
        CHECK(host_evictions.duplicate.blocks + host_evictions.superseded.blocks + host_evictions.lru.blocks +
                  host_evictions.duplicate_kv.blocks >
              0u);
    }
    CHECK(device_evictions.dead_entry_collection.blocks > 0u);
}

}  // namespace tokenspeed::test
