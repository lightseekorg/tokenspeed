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

#include "cache/coordinator/lone_request_admission.h"

namespace tokenspeed::test {
namespace {

// ---------------------------------------------------------------------------
// Retraction images: Snapshot records a request's data slots -- published
// ones as pinned Host L2 entries, the rest in the snapshot pool, each in its
// Device block's bucket -- and Restore rebuilds the identical shape.
// ---------------------------------------------------------------------------

// A request suspended at a point its next admission publishes and keeps
// writing past -- a prompt end at 5, before its first decode -- released the
// copy-in block it held for it; its restore reserves it again, in the bucket
// of the rebuilt block of the partial page [4, 5). The copy-in fills that
// block whole, so the plan zeroes none of it.
TEST_CASE("RetractionImageTest.ARestoreReservesTheCopyInBlockOfThePointItResumesAt") {
    BlockPool pool(4, {4});
    BlockPool host_pool(4, {4});
    BlockPool snapshot_pool(4, {4});
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 4, .block_granularity = 2, .shard_count = 2},
    };
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 2, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, &snapshot_pool,
                        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    std::vector<BlockTable> tables(1);
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/5));
    auto image = coordinator.TakeImage(tables, /*num_tokens=*/5, NoHostSlots(1));
    REQUIRE(image);
    image->store_pairs.clear();
    coordinator.Free(tables);

    std::vector<BlockTable> restored(1);
    std::vector<GroupDemand> demands{{.table = &restored[0], .extent = DenseGrowth{0}, .reserve_tokens = 1}};
    const AdmissionOutcome outcome = coordinator.Restore(image->image, demands, CopyInPoint{.tokens = 5},
                                                         CacheCoordinatorTestAccess::NextAccessEpoch(coordinator));
    const auto* restore = std::get_if<AdmissionResult>(&outcome);
    REQUIRE(restore != nullptr);
    REQUIRE(restore->copy_in_blocks.size() == 1u);
    REQUIRE(restore->copy_in_blocks[0].size() == 1u);
    const GroupAllocator& allocator = coordinator.Allocator(0);
    const CacheBlockRef& copy_in = restore->copy_in_blocks[0].front();
    CHECK(allocator.BucketOf(copy_in->Location()) == allocator.BucketOf(restored[0].Blocks()[2]->Location()));
    CHECK(std::ranges::count(restore->new_page_ids[0], allocator.ResolveCacheBlockId(*copy_in)) == 0);
    coordinator.Free(restored);
}

// A request suspended mid-prompt -- two of its five tokens computed -- is
// rebuilt as one block and grows the rest of its prompt: the block of the
// prompt end's partial page [4, 5) is part of the restore's growth, so the
// restore reserves its copy-in block beside it, as the first admission did,
// the two in one bucket.
TEST_CASE("RetractionImageTest.AMidPromptRestoreReservesTheCopyInBlockOfTheBlockItGrows") {
    BlockPool pool(4, {4});
    BlockPool host_pool(4, {4});
    BlockPool snapshot_pool(4, {4});
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 4, .block_granularity = 2, .shard_count = 2},
    };
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 2, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, &snapshot_pool,
                        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    std::vector<BlockTable> tables(1);
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/2));
    auto image = coordinator.TakeImage(tables, /*num_tokens=*/2, NoHostSlots(1));
    REQUIRE(image);
    image->store_pairs.clear();
    coordinator.Free(tables);
    REQUIRE(image->image.tables[0].num_blocks == 1);

    // The rest of the prompt and its decode slot: four tokens, two blocks.
    std::vector<BlockTable> restored(1);
    std::vector<GroupDemand> demands{{.table = &restored[0], .extent = DenseGrowth{0}, .reserve_tokens = 4}};
    const AdmissionOutcome outcome = coordinator.Restore(image->image, demands, CopyInPoint{.tokens = 5},
                                                         CacheCoordinatorTestAccess::NextAccessEpoch(coordinator));
    const auto* restore = std::get_if<AdmissionResult>(&outcome);
    REQUIRE(restore != nullptr);
    REQUIRE(restored[0].NumBlocks() == 3);
    REQUIRE(restore->copy_in_blocks.size() == 1u);
    REQUIRE(restore->copy_in_blocks[0].size() == 1u);
    const GroupAllocator& allocator = coordinator.Allocator(0);
    const CacheBlockRef& copy_in = restore->copy_in_blocks[0].front();
    REQUIRE(copy_in);
    CHECK(allocator.BucketOf(copy_in->Location()) == allocator.BucketOf(restored[0].Blocks()[2]->Location()));
    {
        INFO("the grown blocks are zeroed");
        CHECK(restore->new_page_ids[0].size() == 2u);
    }
    {
        INFO("the copy-in fills its block whole");
        CHECK(std::ranges::count(restore->new_page_ids[0], allocator.ResolveCacheBlockId(*copy_in)) == 0);
    }
    coordinator.Free(restored);
}

TEST_CASE("RetractionImageTest.PublishedSlotsRideHostCacheAndRestoreAsKeyedLoads") {
    BlockPool pool(8, {1});
    BlockPool host_pool(8, {1});
    BlockPool snapshot_pool(8, {1});
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
    };
    CacheCoordinator coordinator = MakeCoordinator(
        specs, 2, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, &snapshot_pool,
        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    std::vector<BlockTable> tables(1);
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/5));  // 3 blocks: two full pages + a tail
    const std::vector<std::string> hashes{"h0", "h1"};
    CacheFullBlocksForTest(coordinator, tables, hashes);

    // The two published pages name their keys; the unaligned tail does not.
    auto published = coordinator.PublishedDataSlots(tables, /*num_tokens=*/5);
    REQUIRE(published.size() == 1u);
    REQUIRE(published[0].size() == 2u);
    CHECK(published[0][0].slot_index == 0);
    CHECK(published[0][0].key == Key("h0", 0));
    CHECK(published[0][1].slot_index == 1);
    CHECK(published[0][1].key == Key("h1", 0));
    CHECK(published[0][0].block == tables[0].Blocks()[0]);

    // The transfer manager swaps the Host L2 block in for each published slot
    // (here: one already cached on Host, one freshly allocated for the store).
    // (as StartRetractionStores does: the published slot with its Host block
    // swapped in, keeping how the Device entry was published)
    CHECK(published[0][0].logical_block_index == 0);
    CHECK(published[0][1].logical_block_index == 1);
    std::vector<std::vector<ImageSlot>> host_slots(1);
    CacheBlockRef warm = coordinator.Host().AcquireHostBlock(0, /*bucket=*/0);
    coordinator.Host().CacheHostBlock(warm, Key("h0", 0), std::nullopt);
    host_slots[0].push_back(published[0][0]);
    host_slots[0][0].block = warm;
    CacheBlockRef fresh = coordinator.Host().AcquireHostBlock(0, /*bucket=*/0);
    host_slots[0].push_back(published[0][1]);
    host_slots[0][1].block = fresh;

    auto image = coordinator.TakeImage(tables, /*num_tokens=*/5, host_slots);
    REQUIRE(image);
    REQUIRE(image->image.tables[0].slots.size() == 3u);
    CHECK(image->image.tables[0].slots[0].InHostCache());
    CHECK(image->image.tables[0].slots[1].InHostCache());
    CHECK_FALSE(image->image.tables[0].slots[2].InHostCache());
    CHECK(image->image.tables[0].slots[2].slot_index == 2);
    {
        INFO("only the tail page is copied to the snapshot pool");
        REQUIRE(image->store_pairs.size() == 1u);
    }
    CHECK(image->store_pairs[0].source == tables[0].Blocks()[2]);
    CHECK(snapshot_pool.NumEmptyLcmBlocks() == 7);
    CHECK(image->image.tables[0].available_tokens == 1);

    // Publish the store's destination as its ACK would, then free the victim
    // (the store pairs and the published-slot listing hold Device refs only
    // until the transfer manager has resolved them).
    coordinator.Host().CacheHostBlock(fresh, Key("h1", 0), std::nullopt);
    warm.reset();
    fresh.reset();
    image->store_pairs.clear();
    published.clear();
    coordinator.Free(tables);
    {
        INFO("the image pins its Host L2 entries");
        CHECK(coordinator.Host().NumPinnedHostCachedBlocks() == 2);
    }
    // The victim's published Device blocks are gone from the Device index too,
    // so the restore must copy the published slots back from Host L2.
    REQUIRE(coordinator.ClearDeviceCache());

    std::vector<BlockTable> restored(1);
    std::vector<GroupDemand> demands{GroupDemand{.extent = DenseGrowth{0}, .reserve_tokens = 1}};
    auto restore = RestoreDemands(coordinator, image->image, restored, demands, /*access_epoch=*/1);
    REQUIRE(restore);
    CHECK(restored[0].NumBlocks() == 3);
    CHECK(restored[0].AvailableTokens() == 1);
    {
        INFO("the copies fill every rebuilt page; the reserve fits the tail");
        CHECK(restore->new_page_ids[0].empty());
    }
    REQUIRE(restore->load_pairs.size() == 2u);
    CHECK(restore->load_pairs[0].key == Key("h0", 0));
    CHECK(restore->load_pairs[1].key == Key("h1", 0));
    CHECK(restore->load_pairs[0].source.IsOwnedBy(host_pool));
    CHECK(restore->load_pairs[0].destination == restored[0].Blocks()[0]);
    // The rows carry how the entries were published before the retraction,
    // and the ACK's republication keeps that metadata.
    CHECK(restore->load_pairs[0].logical_block_index == 0);
    CHECK(restore->load_pairs[1].logical_block_index == 1);
    CHECK(restore->load_pairs[1].boundary_kind == CacheBoundaryKind::kChunk);
    coordinator.CacheDeviceBlock(restore->load_pairs[1].destination, restore->load_pairs[1].key,
                                 restore->load_pairs[1].logical_block_index, restore->load_pairs[1].boundary_kind,
                                 /*access_epoch=*/1);
    const auto republished = coordinator.GroupPrefixIndex(0).MetadataFor(pool, restored[0].Blocks()[1]->Location());
    REQUIRE(republished);
    CHECK(republished->eviction.logical_block_index == 1);
    CHECK(republished->eviction.boundary_kind == CacheBoundaryKind::kChunk);
    REQUIRE(restore->snapshot_pairs.size() == 1u);
    CHECK(restore->snapshot_pairs[0].key.content_hash.empty());
    CHECK(restore->snapshot_pairs[0].source.IsOwnedBy(snapshot_pool));
    CHECK(restore->snapshot_pairs[0].destination == restored[0].Blocks()[2]);

    coordinator.Free(restored);
    restore.reset();  // the copy pairs pin both ends until the runtime's ACK
    host_slots.clear();
    image.reset();
    {
        INFO("dropping the image unpins the Host entries");
        CHECK(coordinator.Host().NumPinnedHostCachedBlocks() == 0);
    }
    {
        INFO("they stay cached for ordinary reuse");
        CHECK(coordinator.Host().NumHostCachedBlocks() == 2);
    }
    CHECK(snapshot_pool.NumEmptyLcmBlocks() == 8);
}

TEST_CASE("RetractionImageTest.SnapshotRefusesWithoutMutationWhenThePoolCannotHoldTheImage") {
    BlockPool pool(8, {1, 1});
    BlockPool snapshot_pool(3, {1, 1});
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
    };
    CacheCoordinator coordinator = MakeCoordinator(specs, 2, pool, /*enable_l3_storage=*/false,
                                                   /*host_pool=*/nullptr, /*disk_pool=*/nullptr, &snapshot_pool,
                                                   /*stream_device_cache_to_host=*/false,
                                                   /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    std::vector<BlockTable> tables(2);
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/4));  // 2 + 2 blocks > 3 snapshot parents
    CacheBlockRef pinned = snapshot_pool.AcquireBlock(0);
    REQUIRE(pinned);

    CHECK_FALSE(coordinator.TakeImage(tables, /*num_tokens=*/4, NoHostSlots(2)));
    {
        INFO("the first group's blocks were not taken for a failing image");
        CHECK(snapshot_pool.NumEmptyLcmBlocks() == 2);
    }
    CHECK(snapshot_pool.NumOccupiedSlots() == 1);

    pinned.reset();
    {
        INFO("4 blocks never fit 3 parents");
        CHECK_FALSE(coordinator.TakeImage(tables, /*num_tokens=*/4, NoHostSlots(2)));
    }
    {
        INFO("1 + 1 blocks do");
        CHECK(coordinator.TakeImage(tables, /*num_tokens=*/2, NoHostSlots(2)));
    }
    coordinator.Free(tables);
}

TEST_CASE("RetractionImageTest.SnapshotIsRefusedWithoutASnapshotPool") {
    BlockPool pool(8, {1});
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
    };
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 2, pool, /*enable_l3_storage=*/false,
                        /*host_pool=*/nullptr, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    std::vector<BlockTable> tables(1);
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/4));
    CHECK_FALSE(coordinator.HasSnapshotPool());
    CHECK_FALSE(coordinator.TakeImage(tables, /*num_tokens=*/4, NoHostSlots(1)));
    coordinator.Free(tables);
}

TEST_CASE("RetractionImageTest.RestoreEvictsCacheOnlyBlocksAndFailsCleanlyWhenPinned") {
    BlockPool pool(4, {1});
    BlockPool snapshot_pool(8, {1});
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
    };
    CacheCoordinator coordinator = MakeCoordinator(specs, 2, pool, /*enable_l3_storage=*/false,
                                                   /*host_pool=*/nullptr, /*disk_pool=*/nullptr, &snapshot_pool,
                                                   /*stream_device_cache_to_host=*/false,
                                                   /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    std::vector<BlockTable> tables(1);
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/6));  // 3 of 4 Device parents
    auto image = coordinator.TakeImage(tables, /*num_tokens=*/6, NoHostSlots(1));
    REQUIRE(image);
    image->store_pairs.clear();  // resolved into the wire op; the Device sources are released
    coordinator.Free(tables);

    // Fill the Device pool with cache-only entries of another prompt: the
    // restore needs 3 + 1 reserve = 4 blocks, so it must evict them.
    for (std::int32_t i = 0; i < 4; ++i) {
        CacheForGroup(coordinator, pool, "other-" + std::to_string(i), /*group_id=*/0);
    }
    REQUIRE(pool.NumEmptyLcmBlocks() == 0);
    CacheBlockRef pin = coordinator.GroupPrefixIndex(0).Find(pool, Key("other-0", 0));
    REQUIRE(pin);

    std::vector<BlockTable> restored(1);
    std::vector<GroupDemand> demands{GroupDemand{.extent = DenseGrowth{0}, .reserve_tokens = 1}};
    {
        INFO("one pinned entry leaves only three evictable parents for four blocks");
        CHECK_FALSE(RestoreDemands(coordinator, image->image, restored, demands, /*access_epoch=*/1));
    }
    {
        INFO("a failed restore leaves nothing allocated");
        CHECK(restored[0].NumBlocks() == 0);
    }
    {
        INFO("and evicts nothing");
        CHECK(pool.NumEmptyLcmBlocks() == 0);
    }
    CHECK(coordinator.GroupPrefixIndex(0).NumEntries(pool) == 4);

    pin.reset();
    const auto restore = RestoreDemands(coordinator, image->image, restored, demands, /*access_epoch=*/1);
    REQUIRE(restore);
    CHECK(restored[0].NumBlocks() == 4);
    {
        INFO("the restore evicted the cache-only blocks");
        CHECK(coordinator.GroupPrefixIndex(0).NumEntries(pool) == 0);
    }
    REQUIRE(restore->new_page_ids.size() == 1u);
    {
        INFO("only the re-reserved page is zeroed; the copies fill the rest");
        CHECK(restore->new_page_ids[0].size() == 1u);
    }
    coordinator.Free(restored);
}

TEST_CASE("RetractionImageTest.RestoreClaimsStillCachedDeviceBlocksInsteadOfCopying") {
    BlockPool pool(8, {1});
    BlockPool host_pool(8, {1});
    BlockPool snapshot_pool(8, {1});
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
    };
    CacheCoordinator coordinator = MakeCoordinator(
        specs, 2, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, &snapshot_pool,
        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    std::vector<BlockTable> tables(1);
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/5));
    const std::vector<std::string> hashes{"h0", "h1"};
    CacheFullBlocksForTest(coordinator, tables, hashes);
    const std::vector<CacheBlockRef> original(tables[0].Blocks().begin(), tables[0].Blocks().end());

    std::vector<std::vector<ImageSlot>> host_slots = coordinator.PublishedDataSlots(tables, 5);
    for (ImageSlot& slot : host_slots[0]) {
        CacheBlockRef host = coordinator.Host().AcquireHostBlock(0, /*bucket=*/0);
        coordinator.Host().CacheHostBlock(host, slot.key, std::nullopt);
        slot.block = std::move(host);
    }
    auto image = coordinator.TakeImage(tables, /*num_tokens=*/5, host_slots);
    REQUIRE(image);
    image->store_pairs.clear();
    host_slots.clear();
    coordinator.Free(tables);
    // The victim's published blocks survive as cache-only Device entries (the
    // test's `original` copies keep the old tail block alive as well).
    REQUIRE(coordinator.GroupPrefixIndex(0).NumEntries(pool) == 2);
    REQUIRE(pool.NumEmptyLcmBlocks() == 5);

    // Fill the pool so that copying both published pages would not fit: the
    // restore needs only the tail page because it claims the two cached blocks
    // as a prefix hit would, and the reserve fits the imaged tail capacity.
    std::vector<CacheBlockRef> others = pool.AcquireBlocks(0, 4);
    REQUIRE(others.size() == 4u);
    std::vector<BlockTable> restored(1);
    std::vector<GroupDemand> demands{GroupDemand{.extent = DenseGrowth{0}, .reserve_tokens = 1}};
    auto restore = RestoreDemands(coordinator, image->image, restored, demands, /*access_epoch=*/1);
    REQUIRE(restore);
    {
        INFO("slot 0 is the still-cached canonical block");
        CHECK(restored[0].Blocks()[0] == original[0]);
    }
    CHECK(restored[0].Blocks()[1] == original[1]);
    {
        INFO("the tail page is a fresh block filled by the copy");
        CHECK(restored[0].Blocks()[2] != original[2]);
    }
    {
        INFO("nothing to copy from Host L2");
        CHECK(restore->load_pairs.empty());
    }
    REQUIRE(restore->snapshot_pairs.size() == 1u);
    {
        INFO("claimed and copied pages alike need no zeroing");
        CHECK(restore->new_page_ids[0].empty());
    }
    {
        INFO("the claims pin the entries");
        CHECK(coordinator.GroupPrefixIndex(0).NumPinnedEntries(pool) == 2);
    }
    coordinator.Free(restored);
}

// A restore claims a published slot wherever the Device caches its key, not
// necessarily where the victim held it. The victim (13 tokens, six published
// pages and a tail per group; group 0 packs two blocks per parent, group 1 one)
// held parents 1-4 and 5-11. Its pages left the Device, and a later request
// sharing them was placed beside cached pages, so the group-0 copies the
// restore claims sit one per parent (pages 2, 4, 6, 8, 22, 24) and bind six
// parents where a dense layout of the image needs four: group 1 finds no parent
// for its tail. Restore fails and the pool stays as it was. LoneRequestAdmission::Restore
// (no other request holds pages) plans again claiming nothing: every published slot is a keyed Host L2 row into a
// fresh block, group 0 in four parents. Page 0's old entries survive the plan
// (pages 2 and 5); at the ACK they stay the keys' entries and the tables keep
// their copies unindexed.
TEST_CASE("RetractionImageTest.ALoneRestoreDropsClaimsThatBindTooManyParents") {
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = 2},
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
    };
    for (const bool alone_variant : {false, true}) {
        INFO(alone_variant);
        BlockPool pool(12, {2, 1});
        BlockPool host_pool(16, {2, 1});
        BlockPool snapshot_pool(4, {2, 1});
        CacheCoordinator coordinator = MakeCoordinator(
            specs, 2, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, &snapshot_pool,
            /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
            /*checkpoint_retention_requests=*/0);
        LoneRequestAdmission lone{coordinator};
        const GroupAllocator& paged = coordinator.Allocator(0);
        const GroupAllocator& single = coordinator.Allocator(1);
        const std::vector<std::string> hashes = ContentHashes({{1, 2}, {3, 4}, {5, 6}, {7, 8}, {9, 10}, {11, 12}});
        std::vector<BlockTable> victim(2);
        REQUIRE(AdmitForTest(coordinator, victim, /*num_tokens=*/13));
        CHECK(paged.BlockTablePageIds(victim[0]) == (std::vector<std::int32_t>{1, 2, 3, 4, 5, 6, 7}));
        CHECK(single.BlockTablePageIds(victim[1]) == (std::vector<std::int32_t>{5, 6, 7, 8, 9, 10, 11}));
        CacheFullBlocksForTest(coordinator, victim, hashes);
        std::vector<std::vector<ImageSlot>> host_slots = coordinator.PublishedDataSlots(victim, /*num_tokens=*/13);
        for (std::vector<ImageSlot>& slots : host_slots) {
            for (ImageSlot& slot : slots) {
                CacheBlockRef host_block = coordinator.Host().AcquireHostBlock(slot.key.group_id, /*bucket=*/0);
                coordinator.Host().CacheHostBlock(host_block, slot.key, std::nullopt);
                slot.block = std::move(host_block);
            }
        }
        auto image = coordinator.TakeImage(victim, /*num_tokens=*/13, host_slots);
        REQUIRE(image);
        {
            INFO("only the tails go to the snapshot pool");
            REQUIRE(image->store_pairs.size() == 2u);
        }
        image->store_pairs.clear();
        host_slots.clear();
        coordinator.Free(victim);
        REQUIRE(coordinator.ClearDeviceCache());

        // Six group-0 parents, each a cached page beside a hole.
        std::vector<CacheBlockRef> holes;
        for (std::int32_t k = 0; k < 6; ++k) {
            std::vector<CacheBlockRef> pair = pool.AcquireBlocks(0, 2);
            REQUIRE(pair.size() == 2u);
            coordinator.GroupPrefixIndex(0).Register(pool, pair[0], Key("other-" + std::to_string(k), 0),
                                                     CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                                     /*logical_block_index=*/-1, CacheBoundaryKind::kChunk,
                                                     /*newly_cached=*/nullptr, /*session=*/nullptr);
            holes.push_back(std::move(pair[1]));
        }
        holes.clear();
        std::vector<BlockTable> later(2);
        REQUIRE(AdmitForTest(coordinator, later, /*num_tokens=*/12));
        CHECK(paged.BlockTablePageIds(later[0]) == (std::vector<std::int32_t>{2, 4, 6, 8, 22, 24}));
        CHECK(single.BlockTablePageIds(later[1]) == (std::vector<std::int32_t>{5, 6, 7, 8, 9, 10}));
        CacheFullBlocksForTest(coordinator, later, hashes);
        coordinator.Free(later);
        REQUIRE(pool.NumEmptyLcmBlocks() == 0);

        std::vector<BlockTable> restored(2);
        std::vector<GroupDemand> demands{
            GroupDemand{.table = &restored[0], .extent = DenseGrowth{0}, .reserve_tokens = 1},
            GroupDemand{.table = &restored[1], .extent = DenseGrowth{0}, .reserve_tokens = 1},
        };
        const std::uint64_t epoch = CacheCoordinatorTestAccess::NextAccessEpoch(coordinator);
        AdmissionOutcome outcome =
            alone_variant ? lone.Restore(image->image, demands, /*copy_in_point=*/std::nullopt, epoch)
                          : coordinator.Restore(image->image, demands, /*copy_in_point=*/std::nullopt, epoch);
        if (!alone_variant) {
            const auto* shortfall = std::get_if<AdmissionShortfall>(&outcome);
            {
                INFO("the claimed layout needs thirteen parents");
                REQUIRE(shortfall != nullptr);
            }
            CHECK(shortfall->shared);
            CHECK_FALSE(shortfall->l1_mapped_host);
            CHECK(restored[0].NumBlocks() == 0);
            CHECK(restored[1].NumBlocks() == 0);
            CHECK(coordinator.DeviceEvictions().restore.blocks == 0u);
            CHECK(coordinator.GroupPrefixIndex(0).NumEntries(pool) == 12);
            CHECK(coordinator.GroupPrefixIndex(1).NumEntries(pool) == 6);
            continue;
        }
        auto* restore = std::get_if<AdmissionResult>(&outcome);
        {
            INFO("a dense layout of the image needs eleven");
            REQUIRE(restore != nullptr);
        }
        CHECK(paged.BlockTablePageIds(restored[0]) == (std::vector<std::int32_t>{1, 23, 24, 19, 20, 21, 22}));
        CHECK(single.BlockTablePageIds(restored[1]) == (std::vector<std::int32_t>{9, 4, 8, 3, 7, 2, 6}));
        {
            INFO("the reserve fits the tails");
            CHECK((restore->new_page_ids[0].empty() && restore->new_page_ids[1].empty()));
        }
        {
            INFO("all the cache but page 0's old entries");
            CHECK(coordinator.DeviceEvictions().restore.blocks == 16u);
        }
        REQUIRE(restore->load_pairs.size() == 12u);
        for (std::uint32_t g = 0; g < 2; ++g) {
            for (std::size_t j = 0; j < hashes.size(); ++j) {
                const BlockTransfer& row = restore->load_pairs[g * hashes.size() + j];
                {
                    INFO(g << "/" << j);
                    CHECK(row.key == Key(hashes[j], g));
                }
                CHECK(row.source.IsOwnedBy(host_pool));
                CHECK(row.destination == restored[g].Blocks()[j]);
            }
        }
        REQUIRE(restore->snapshot_pairs.size() == 2u);
        for (std::uint32_t g = 0; g < 2; ++g) {
            CHECK(restore->snapshot_pairs[g].key.content_hash.empty());
            CHECK(restore->snapshot_pairs[g].destination == restored[g].Blocks()[6]);
        }
        CHECK(paged.ResolveCacheBlockId(*coordinator.GroupPrefixIndex(0).Find(pool, Key(hashes[0], 0))) == 2);
        CHECK(single.ResolveCacheBlockId(*coordinator.GroupPrefixIndex(1).Find(pool, Key(hashes[0], 1))) == 5);

        // The ACK republishes every keyed row, as CompleteSnapshotRestore does.
        for (BlockTransfer& row : restore->load_pairs) {
            coordinator.CacheDeviceBlock(row.destination, row.key, row.logical_block_index, row.boundary_kind,
                                         /*access_epoch=*/1);
        }
        {
            INFO("the old entry stays the key's");
            CHECK(paged.ResolveCacheBlockId(*coordinator.GroupPrefixIndex(0).Find(pool, Key(hashes[0], 0))) == 2);
        }
        CHECK(single.ResolveCacheBlockId(*coordinator.GroupPrefixIndex(1).Find(pool, Key(hashes[0], 1))) == 5);
        for (std::uint32_t g = 0; g < 2; ++g) {
            const PrefixCacheIndex& index = coordinator.GroupPrefixIndex(static_cast<std::int32_t>(g));
            {
                INFO("the table keeps its copy of page 0");
                CHECK_FALSE(index.KeyOf(pool, restored[g].Blocks()[0]));
            }
            for (std::size_t j = 1; j < hashes.size(); ++j) {
                {
                    INFO(g << "/" << j);
                    CHECK(index.KeyOf(pool, restored[g].Blocks()[j]) == Key(hashes[j], g));
                }
            }
            {
                INFO("the tail stays private");
                CHECK_FALSE(index.KeyOf(pool, restored[g].Blocks()[6]));
            }
            CHECK(index.NumEntries(pool) == 6);
        }
        CHECK(CacheCoordinatorTestAccess::BoundaryTreeMismatches(coordinator).empty());
        coordinator.Free(restored);
    }
}

TEST_CASE("RetractionImageTest.ShardedImageKeepsEveryCopyInItsBucket") {
    // packing 4, two owners: block v is owned by (v - 1) % 2 == slot % 2.
    BlockPool pool(4, {4});
    BlockPool host_pool(4, {4});
    BlockPool snapshot_pool(2, {4});
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 4, .block_granularity = 2, .shard_count = 2},
    };
    CacheCoordinator coordinator = MakeCoordinator(
        specs, 2, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, &snapshot_pool,
        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    const GroupAllocator& allocator = coordinator.Allocator(0);
    std::vector<BlockTable> tables(1);
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/10));  // 5 blocks, balanced over both buckets
    std::vector<std::int32_t> device_buckets;
    for (const CacheBlockRef& block : tables[0].Blocks()) {
        device_buckets.push_back(allocator.BucketOf(block->Location()));
    }
    CHECK(std::ranges::count(device_buckets, 0) == 3);
    CHECK(std::ranges::count(device_buckets, 1) == 2);

    // Published slots 0 and 1 take Host blocks in their own buckets.
    const std::vector<std::string> hashes{"h0", "h1"};
    CacheFullBlocksForTest(coordinator, tables, hashes);
    std::vector<std::vector<ImageSlot>> host_slots(1);
    std::vector<std::vector<ImageSlot>> published = coordinator.PublishedDataSlots(tables, 10);
    REQUIRE(published[0].size() == 2u);
    for (ImageSlot& slot : published[0]) {
        CacheBlockRef host = coordinator.Host().AcquireHostBlock(0, allocator.BucketOf(slot.block->Location()));
        REQUIRE(host);
        CHECK(allocator.BucketOf(host->Location()) == device_buckets[static_cast<std::size_t>(slot.slot_index)]);
        coordinator.Host().CacheHostBlock(host, slot.key, std::nullopt);
        slot.block = std::move(host);
        host_slots[0].push_back(std::move(slot));
    }
    auto image = coordinator.TakeImage(tables, /*num_tokens=*/10, host_slots);
    REQUIRE(image);
    for (const BlockTransfer& pair : image->store_pairs) {
        CHECK(allocator.BucketOf(pair.source->Location()) == allocator.BucketOf(pair.destination->Location()));
    }
    for (const ImageSlot& slot : image->image.tables[0].slots) {
        CHECK(allocator.BucketOf(slot.block->Location()) == device_buckets[static_cast<std::size_t>(slot.slot_index)]);
    }
    image->store_pairs.clear();
    coordinator.Free(tables);

    std::vector<BlockTable> restored(1);
    std::vector<GroupDemand> demands{GroupDemand{.extent = DenseGrowth{0}, .reserve_tokens = 1}};
    const auto restore = RestoreDemands(coordinator, image->image, restored, demands, /*access_epoch=*/1);
    REQUIRE(restore);
    for (const BlockTransfer& pair : restore->load_pairs) {
        CHECK(allocator.BucketOf(pair.source->Location()) == allocator.BucketOf(pair.destination->Location()));
    }
    for (const BlockTransfer& pair : restore->snapshot_pairs) {
        CHECK(allocator.BucketOf(pair.source->Location()) == allocator.BucketOf(pair.destination->Location()));
    }
    coordinator.Free(restored);
}

TEST_CASE("RetractionImageTest.BucketConstrainedRestoreFailsCleanlyWhileOtherBucketsHaveRoom") {
    // packing 2, two owners, two parents: the image holds two bucket-1 blocks,
    // so it needs both parents' slot 1, and a resident request pins one.
    BlockPool pool(2, {2});
    BlockPool snapshot_pool(2, {2});
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = 2, .shard_count = 2},
    };
    CacheCoordinator coordinator = MakeCoordinator(specs, 2, pool, /*enable_l3_storage=*/false,
                                                   /*host_pool=*/nullptr, /*disk_pool=*/nullptr, &snapshot_pool,
                                                   /*stream_device_cache_to_host=*/false,
                                                   /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    const GroupAllocator& allocator = coordinator.Allocator(0);
    std::vector<BlockTable> tables(1);
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/4));  // 2 blocks, one per bucket
    auto image = coordinator.TakeImage(tables, /*num_tokens=*/4, NoHostSlots(1));
    REQUIRE(image);
    image->store_pairs.clear();
    coordinator.Free(tables);

    // A resident holds slot 1 of parent 1 (bucket 1), leaving bucket 1 one
    // hole in parent 2 only: the image's bucket-0 block fits anywhere, but
    // nothing lets a bucket-1 block take a bucket-0 hole.
    std::vector<CacheBlockRef> resident = pool.AcquireBlocksInBuckets(0, std::array<std::int32_t, 1>{1});
    REQUIRE(resident.size() == 1u);
    std::vector<CacheBlockRef> resident_too = pool.AcquireBlocksInBuckets(0, std::array<std::int32_t, 1>{1});
    REQUIRE(resident_too.size() == 1u);
    {
        INFO("two bucket-0 holes remain");
        REQUIRE(pool.NumFreeSlots(0) == 2);
    }

    std::vector<BlockTable> restored(1);
    std::vector<GroupDemand> demands{GroupDemand{.extent = DenseGrowth{0}, .reserve_tokens = 0}};
    {
        INFO("the bucket-1 slot has no home although two holes are free");
        CHECK_FALSE(RestoreDemands(coordinator, image->image, restored, demands, /*access_epoch=*/1));
    }
    CHECK(restored[0].NumBlocks() == 0);
    {
        INFO("nothing was allocated");
        CHECK(pool.NumFreeSlots(0) == 2);
    }

    resident_too.clear();
    const auto restore = RestoreDemands(coordinator, image->image, restored, demands, /*access_epoch=*/1);
    REQUIRE(restore);
    for (const ImageSlot& slot : image->image.tables[0].slots) {
        CHECK(allocator.BucketOf(restored[0].Blocks()[static_cast<std::size_t>(slot.slot_index)]->Location()) ==
              allocator.BucketOf(slot.block->Location()));
    }
    coordinator.Free(restored);
}

TEST_CASE("RetractionImageTest.HostAllocationFollowsTheSourceBucket") {
    BlockPool pool(2, {2});
    BlockPool host_pool(2, {2});
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = 2, .shard_count = 2},
    };
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 2, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    const GroupAllocator& allocator = coordinator.Allocator(0);
    // Fill Host with evictable entries of bucket 0 and bucket 1 alike.
    for (std::int32_t i = 0; i < 4; ++i) {
        CacheBlockRef block = host_pool.AcquireBlocksInBuckets(0, std::array<std::int32_t, 1>{i % 2}).front();
        coordinator.Host().CacheHostBlock(block, Key("old-" + std::to_string(i), 0), std::nullopt);
    }
    REQUIRE(host_pool.NumEmptyLcmBlocks() == 0);

    const std::array<std::uint32_t, 2> groups{0, 0};
    const std::array<std::int32_t, 2> buckets{1, 1};
    HostCache::HostAllocationBatch batch = coordinator.Host().AcquireHostBlocks(groups, buckets);
    REQUIRE(batch.blocks[0]);
    REQUIRE(batch.blocks[1]);
    CHECK(allocator.BucketOf(batch.blocks[0]->Location()) == 1);
    CHECK(allocator.BucketOf(batch.blocks[1]->Location()) == 1);
    CHECK(batch.stats.group_scans == 1u);
    {
        INFO("only bucket-1 entries were evicted");
        CHECK(coordinator.Host().NumHostCachedBlocks() == 2);
    }
    CHECK(coordinator.Host().ContainsHostCachedBlock(Key("old-0", 0)));
    CHECK(coordinator.Host().ContainsHostCachedBlock(Key("old-2", 0)));
}

}  // namespace

// ---------------------------------------------------------------------------
// A retraction image's Host L2 leg is planned before anything is acquired or
// evicted for it (TierTransferManager::SplitRetractionImage): the published
// slots the Host serves already, the rest as rows by boundary, how many
// boundaries the Host takes (HostCache::NumHostBoundariesThatFit) and
// whether the snapshot pool holds what is left. The victim probe asks the
// split; StartRetractionStores carries out the same plan, so an image the
// split holds is always taken and one it refuses leaves the Host as it was.
// One Full group, a block per page of two tokens, unless a test says else.
// ---------------------------------------------------------------------------

// Four Host blocks hold other prompts' pages. The image has six published
// pages and a snapshot pool of one block: the Host could take four of them
// by evicting every entry, which leaves two for the pool. The split refuses
// the image on the Host's account, and every entry stays.
TEST_CASE("RetractionImageSplitTest.ARefusedImageLeavesTheHostAsItWas") {
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
    };
    BlockPool pool(8, {1});
    BlockPool host_pool(4, {1});
    BlockPool snapshot_pool(1, {1});
    CacheCoordinator coordinator = MakeCoordinator(
        specs, 2, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, &snapshot_pool,
        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    TierTransferManager transfers(coordinator);
    const std::vector<std::string> cached = ContentHashes({{91, 92}, {93, 94}, {95, 96}, {97, 98}});
    for (const std::string& hash : cached) {
        CacheBlockRef block = host_pool.AcquireBlock(0);
        coordinator.Host().CacheHostBlock(block, Key(hash, 0), std::nullopt);
    }
    std::vector<BlockTable> tables(1);
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/12));
    const std::vector<std::string> image_pages = ContentHashes({{1, 2}, {3, 4}, {5, 6}, {7, 8}, {9, 10}, {11, 12}});
    CacheCompletedBlocksForTest(coordinator, tables, image_pages,
                                CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                /*first_new_prefix_page=*/0, /*num_computed_tokens=*/12, CacheBoundaryKind::kEndpoint,
                                /*stream_completed_to_host=*/false, /*publish_state=*/false);

    const TierTransferManager::RetractionImageSplit split =
        transfers.SplitRetractionImage(tables, /*num_tokens=*/12, coordinator.PublishedDataSlots(tables, 12));
    CHECK(split.shortfall == ImageShortfall::kHostL2);
    CHECK(split.boundaries.size() == 6u);
    {
        INFO("the Host takes four pages by evicting all four entries");
        CHECK(split.num_host_boundaries == 4u);
    }
    for (const std::string& hash : cached) {
        {
            INFO(hash);
            CHECK(coordinator.Host().ContainsHostCachedBlock(Key(hash, 0)));
        }
    }
    CHECK(coordinator.Evictor().HostEvictions().lru.blocks == 0u);
    CHECK(host_pool.NumEmptyLcmBlocks() == 0);
    coordinator.Free(tables);
}

// Plan the Full row in the pinned parent's freeable slot, leaving the other
// parent available for State; choosing a placement before planning would block it.
TEST_CASE("RetractionImageSplitTest.JointPlanningPlacesTheImageBesidePinnedHistory") {
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 4, .block_granularity = 2},
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    for (const std::int32_t snapshot_parents : {1, 3}) {
        INFO(snapshot_parents);
        BlockPool pool(8, {4, 1});
        BlockPool host_pool(2, {4, 1});
        BlockPool snapshot_pool(snapshot_parents, {4, 1});
        CacheCoordinator coordinator = MakeCoordinator(
            specs, 2, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, &snapshot_pool,
            /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
        // Outlives the transfer manager, whose snapshot store holds a slot.
        SnapshotSlotAllocator blob_slots(1);
        TierTransferManager transfers(coordinator);
        const std::vector<std::string> cached =
            ContentHashes({{91, 92}, {93, 94}, {95, 96}, {97, 98}, {81, 82}, {83, 84}, {85, 86}, {87, 88}});
        CacheBlockRef pinned;
        for (const std::string& hash : cached) {
            CacheBlockRef block = host_pool.AcquireBlock(0);
            coordinator.Host().CacheHostBlock(block, Key(hash, 0), std::nullopt);
            if (hash == cached[4]) {
                pinned = std::move(block);
            }
        }
        REQUIRE(host_pool.NumEmptyLcmBlocks() == 0);
        std::vector<BlockTable> tables(2);
        REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/2));
        const std::vector<std::string> image_page = ContentHashes({{1, 2}});
        CacheCompletedBlocksForTest(coordinator, tables, image_page,
                                    CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                    /*first_new_prefix_page=*/0, /*num_computed_tokens=*/2,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                    /*publish_state=*/true);

        TierTransferManager::RetractionImageSplit split =
            transfers.SplitRetractionImage(tables, /*num_tokens=*/2, coordinator.PublishedDataSlots(tables, 2));
        REQUIRE(split.boundaries.size() == 1u);
        {
            INFO("one boundary: the Full row, then the State row");
            CHECK(split.group_ids == (std::vector<std::uint32_t>{0, 1}));
        }
        REQUIRE(split.num_host_boundaries == 1u);
        REQUIRE_FALSE(split.shortfall.has_value());
        const auto stores = transfers.StartRetractionStores(
            "image", /*request_pool_index=*/1, std::make_shared<SnapshotSlotIndex>(blob_slots.Allocate()), tables,
            /*num_tokens=*/2, std::move(split));
        REQUIRE(stores.has_value());
        REQUIRE(stores->host_store.has_value());
        CHECK(stores->host_store->transfers.size() == 2u);
        CHECK(transfers.WriteBackStatsFor(HostStoreCause::kRetraction).snapshot_fallback == 0u);
        for (std::size_t i = 0; i < cached.size(); ++i) {
            {
                INFO(i);
                CHECK(coordinator.Host().ContainsHostCachedBlock(Key(cached[i], 0)) == (i == 4 || i >= 6));
            }
        }
        CHECK(coordinator.Evictor().HostEvictions().lru.blocks == 5u);
        coordinator.Free(tables);
    }
}

// A Full group and two State groups, one block per parent each; the Host's
// four parents hold, oldest first, the State checkpoints of one hash in the
// first State group, a Full entry F, a Full entry G, and the second State
// group's checkpoint at that hash. The image's one page needs a Full block
// and both State blocks. The Full block's victim is the oldest parent, the
// first checkpoint, which takes its sibling along: two parents free. The
// first State block fits beside it, and the second takes F. G stays: the
// plan counts the sibling the cascade frees rather than taking another
// victim for its room.
TEST_CASE("RetractionImageSplitTest.ACheckpointVictimFreesItsStateSiblingInThePlan") {
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    BlockPool pool(8, {1, 1, 1});
    BlockPool host_pool(4, {1, 1, 1});
    BlockPool snapshot_pool(2, {1, 1, 1});
    CacheCoordinator coordinator = MakeCoordinator(
        specs, 2, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, &snapshot_pool,
        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    SnapshotSlotAllocator blob_slots(1);
    TierTransferManager transfers(coordinator);
    const std::vector<std::string> cached = ContentHashes({{91, 92}, {93, 94}, {95, 96}});
    const std::vector<CacheKey> host_keys{Key(cached[0], 1), Key(cached[1], 0), Key(cached[2], 0), Key(cached[0], 2)};
    for (const CacheKey& key : host_keys) {
        CacheBlockRef block = host_pool.AcquireBlock(key.group_id);
        coordinator.Host().CacheHostBlock(block, key, std::nullopt);
    }
    REQUIRE(host_pool.NumEmptyLcmBlocks() == 0);
    std::vector<BlockTable> tables(3);
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/2));
    CacheCompletedBlocksForTest(coordinator, tables, ContentHashes({{1, 2}}),
                                CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                /*first_new_prefix_page=*/0, /*num_computed_tokens=*/2, CacheBoundaryKind::kEndpoint,
                                /*stream_completed_to_host=*/false, /*publish_state=*/true);

    TierTransferManager::RetractionImageSplit split =
        transfers.SplitRetractionImage(tables, /*num_tokens=*/2, coordinator.PublishedDataSlots(tables, 2));
    REQUIRE(split.group_ids == (std::vector<std::uint32_t>{0, 1, 2}));
    REQUIRE(split.num_host_boundaries == 1u);
    REQUIRE_FALSE(split.shortfall.has_value());
    std::optional<TierTransferManager::RetractionStores> stores = transfers.StartRetractionStores(
        "image", /*request_pool_index=*/1, std::make_shared<SnapshotSlotIndex>(blob_slots.Allocate()), tables,
        /*num_tokens=*/2, std::move(split));
    REQUIRE(stores.has_value());
    CHECK_FALSE(coordinator.Host().ContainsHostCachedBlock(host_keys[0]));
    CHECK_FALSE(coordinator.Host().ContainsHostCachedBlock(host_keys[1]));
    {
        INFO("G is no victim");
        CHECK(coordinator.Host().ContainsHostCachedBlock(host_keys[2]));
    }
    CHECK_FALSE(coordinator.Host().ContainsHostCachedBlock(host_keys[3]));
    coordinator.Free(tables);
}

// An image waits for an earlier store that carries one of its pages, its own
// L2 leg and its tail leg; each wait lands with its own op's ACK, in whatever
// order the ACKs come, and nothing else has to record it.
TEST_CASE("RetractionImageSplitTest.EachStoreTheImageWaitsForLandsWithItsOwnAck") {
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
    };
    BlockPool pool(8, {1});
    BlockPool host_pool(4, {1});
    BlockPool snapshot_pool(2, {1});
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 2, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, &snapshot_pool,
                        /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    SnapshotSlotAllocator blob_slots(1);
    TierTransferManager transfers(coordinator);
    std::vector<BlockTable> tables(1);
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/4));
    const std::vector<std::string> pages = ContentHashes({{1, 2}, {3, 4}});
    const std::uint64_t epoch = CacheCoordinatorTestAccess::NextAccessEpoch(coordinator);
    // Page 0 streams to the Host on a store still in flight; page 1 does not.
    CacheCompletedBlocksForTest(coordinator, tables, std::span{pages}.first(1), epoch, /*first_new_prefix_page=*/0,
                                /*num_computed_tokens=*/2, CacheBoundaryKind::kChunk,
                                /*stream_completed_to_host=*/true, /*publish_state=*/false);
    const std::optional<WriteBackOperation> earlier =
        transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
    REQUIRE(earlier.has_value());
    CacheCompletedBlocksForTest(coordinator, tables, pages, epoch, /*first_new_prefix_page=*/1,
                                /*num_computed_tokens=*/4, CacheBoundaryKind::kEndpoint,
                                /*stream_completed_to_host=*/false, /*publish_state=*/false);

    TierTransferManager::RetractionImageSplit split =
        transfers.SplitRetractionImage(tables, /*num_tokens=*/4, coordinator.PublishedDataSlots(tables, 4));
    REQUIRE_FALSE(split.shortfall.has_value());
    const std::optional<TierTransferManager::RetractionStores> stores = transfers.StartRetractionStores(
        "image", /*request_pool_index=*/1, std::make_shared<SnapshotSlotIndex>(blob_slots.Allocate()), tables,
        /*num_tokens=*/4, std::move(split));
    REQUIRE(stores.has_value());
    REQUIRE(stores->host_store.has_value());
    std::vector<std::uint32_t> waited;
    for (const StoreWait& wait : stores->image_stores) {
        waited.push_back(wait.op_id);
    }
    CHECK(waited ==
          (std::vector<std::uint32_t>{earlier->op_id, stores->host_store->op_id, stores->snapshot_store.op_id}));
    const auto landed = [&stores] {
        std::vector<bool> out;
        for (const StoreWait& wait : stores->image_stores) {
            out.push_back(wait.Landed());
        }
        return out;
    };
    CHECK(landed() == (std::vector<bool>{false, false, false}));
    transfers.CompleteSnapshotStore(stores->snapshot_store.op_id);
    CHECK(landed() == (std::vector<bool>{false, false, true}));
    transfers.CompleteWriteBack(stores->host_store->op_id);
    CHECK(landed() == (std::vector<bool>{false, true, true}));
    transfers.CompleteWriteBack(earlier->op_id);
    CHECK(landed() == (std::vector<bool>{true, true, true}));
    coordinator.Free(tables);
}

// Reconsidering tentative placements lets the older Full parent leave for State
// while both image pages share the other freed parent. The newer checkpoint stays.
TEST_CASE("RetractionImageSplitTest.JointPlacementPreservesTheNewerCheckpoint") {
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = 2},
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    BlockPool pool(8, {2, 1});
    BlockPool host_pool(3, {2, 1});
    BlockPool snapshot_pool(1, {2, 1});
    CacheCoordinator coordinator = MakeCoordinator(
        specs, 2, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, &snapshot_pool,
        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    SnapshotSlotAllocator blob_slots(1);
    TierTransferManager transfers(coordinator);
    const std::vector<std::string> cached = ContentHashes({{91, 92}, {93, 94}, {95, 96}, {97, 98}});
    const std::vector<CacheKey> host_keys{Key(cached[0], 0), Key(cached[1], 1), Key(cached[2], 0), Key(cached[3], 1)};
    {
        // c and the second Full entry share a parent; w and q have one each.
        std::vector<CacheBlockRef> blocks{host_pool.AcquireBlock(0), host_pool.AcquireBlock(1),
                                          host_pool.AcquireBlock(0), host_pool.AcquireBlock(1)};
        for (std::size_t i = 0; i < host_keys.size(); ++i) {
            coordinator.Host().CacheHostBlock(blocks[i], host_keys[i], std::nullopt);
        }
    }
    REQUIRE(host_pool.NumEmptyLcmBlocks() == 0);
    std::vector<BlockTable> tables(2);
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/4));
    CacheCompletedBlocksForTest(coordinator, tables, ContentHashes({{1, 2}, {3, 4}}),
                                CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                /*first_new_prefix_page=*/0, /*num_computed_tokens=*/4, CacheBoundaryKind::kEndpoint,
                                /*stream_completed_to_host=*/false, /*publish_state=*/true);

    TierTransferManager::RetractionImageSplit split =
        transfers.SplitRetractionImage(tables, /*num_tokens=*/4, coordinator.PublishedDataSlots(tables, 4));
    REQUIRE(split.group_ids == (std::vector<std::uint32_t>{0, 0, 1}));
    REQUIRE(split.num_host_boundaries == 2u);
    REQUIRE_FALSE(split.shortfall.has_value());
    std::optional<TierTransferManager::RetractionStores> stores = transfers.StartRetractionStores(
        "image", /*request_pool_index=*/1, std::make_shared<SnapshotSlotIndex>(blob_slots.Allocate()), tables,
        /*num_tokens=*/4, std::move(split));
    REQUIRE(stores.has_value());
    CHECK_FALSE(coordinator.Host().ContainsHostCachedBlock(host_keys[0]));
    CHECK_FALSE(coordinator.Host().ContainsHostCachedBlock(host_keys[1]));
    CHECK_FALSE(coordinator.Host().ContainsHostCachedBlock(host_keys[2]));
    CHECK(coordinator.Host().ContainsHostCachedBlock(host_keys[3]));
    coordinator.Free(tables);
}

// Two Full groups A and B, two blocks per parent. The Host's parent X holds
// a pinned A entry and an unpinned one, Y a B entry, the oldest, and a free
// slot. One boundary needs an A block and a B block. The B block fits Y's
// free slot, so Y cannot go whole, though it is the oldest parent: the A
// block takes X's unpinned entry, as AcquireHostBlocks places the B block
// before it picks a victim. Taking Y would leave the B block without room.
TEST_CASE("RetractionImageSplitTest.ARowInFreeRoomKeepsItsParentFromGoingWhole") {
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = 2},
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = 2},
    };
    BlockPool pool(8, {2, 2});
    BlockPool host_pool(2, {2, 2});
    CacheCoordinator coordinator = MakeCoordinator(
        specs, 2, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    const std::vector<std::string> cached = ContentHashes({{91, 92}, {93, 94}, {95, 96}});
    CacheBlockRef pinned = host_pool.AcquireBlock(0);
    {
        CacheBlockRef x_entry = host_pool.AcquireBlock(0);
        CacheBlockRef y_entry = host_pool.AcquireBlock(1);
        coordinator.Host().CacheHostBlock(y_entry, Key(cached[0], 1), std::nullopt);
        coordinator.Host().CacheHostBlock(x_entry, Key(cached[1], 0), std::nullopt);
    }
    coordinator.Host().CacheHostBlock(pinned, Key(cached[2], 0), std::nullopt);
    REQUIRE(host_pool.NumEmptyLcmBlocks() == 0);

    const std::vector<std::uint32_t> group_ids{0, 1};
    const std::vector<std::int32_t> buckets{0, 0};
    const std::vector<HostCache::HostSegmentRows> boundaries{{.first_row = 0, .past_end_row = 2}};
    CHECK(coordinator.Host().NumHostBoundariesThatFit(group_ids, buckets, boundaries) == 1u);
    const HostCache::HostAllocationBatch batch =
        coordinator.Host().AcquireHostBoundaries(group_ids, buckets, boundaries);
    CHECK(batch.stats.allocated == 2u);
    {
        INFO("Y's entry is no victim");
        CHECK(coordinator.Host().ContainsHostCachedBlock(Key(cached[0], 1)));
    }
    CHECK_FALSE(coordinator.Host().ContainsHostCachedBlock(Key(cached[1], 0)));
    CHECK(coordinator.Host().ContainsHostCachedBlock(Key(cached[2], 0)));
    CHECK(coordinator.Evictor().HostEvictions().lru.blocks == 1u);
}

// A Full group and a State group, one block per parent each. The Host holds
// a State checkpoint, the oldest, and a Full entry. A Full block's victim is
// the older of the two: the State parent, whole, rather than the Full
// group's own younger entry.
TEST_CASE("RetractionImageSplitTest.AnOlderParentOfAnotherGroupBeatsAYoungerEntry") {
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    BlockPool pool(8, {1, 1});
    BlockPool host_pool(2, {1, 1});
    CacheCoordinator coordinator = MakeCoordinator(
        specs, 2, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    const std::vector<std::string> cached = ContentHashes({{91, 92}, {93, 94}});
    const std::vector<CacheKey> host_keys{Key(cached[0], 1), Key(cached[1], 0)};
    for (const CacheKey& key : host_keys) {
        CacheBlockRef block = host_pool.AcquireBlock(key.group_id);
        coordinator.Host().CacheHostBlock(block, key, std::nullopt);
    }
    REQUIRE(host_pool.NumEmptyLcmBlocks() == 0);

    const std::vector<std::uint32_t> group_ids{0};
    const std::vector<std::int32_t> buckets{0};
    const std::vector<HostCache::HostSegmentRows> boundaries{{.first_row = 0, .past_end_row = 1}};
    CHECK(coordinator.Host().NumHostBoundariesThatFit(group_ids, buckets, boundaries) == 1u);
    const HostCache::HostAllocationBatch batch =
        coordinator.Host().AcquireHostBoundaries(group_ids, buckets, boundaries);
    CHECK(batch.stats.allocated == 1u);
    CHECK_FALSE(coordinator.Host().ContainsHostCachedBlock(host_keys[0]));
    {
        INFO("the younger Full entry is no victim");
        CHECK(coordinator.Host().ContainsHostCachedBlock(host_keys[1]));
    }
}

// KV parallelism over two shards, two Full blocks per parent; the Host's one
// parent holds an entry in bucket 0, the older, and one in bucket 1. A block
// in bucket 1 takes the bucket-1 entry: the oldest of its own bucket, and one
// entry rather than the whole parent its newest occupant dates. The older
// bucket-0 entry stays.
TEST_CASE("RetractionImageSplitTest.ARowTakesTheOldestEntryOfItsBucketNotItsWholeParent") {
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = 2, .shard_count = 2},
    };
    BlockPool pool(4, {2});
    BlockPool host_pool(1, {2});
    CacheCoordinator coordinator = MakeCoordinator(
        specs, 2, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    const std::vector<std::string> cached = ContentHashes({{91, 92}, {93, 94}});
    for (std::int32_t bucket = 0; bucket < 2; ++bucket) {
        CacheBlockRef block = host_pool.AcquireBlocksInBuckets(0, std::array<std::int32_t, 1>{bucket}).front();
        coordinator.Host().CacheHostBlock(block, Key(cached[static_cast<std::size_t>(bucket)], 0), std::nullopt);
    }
    REQUIRE(host_pool.NumEmptyLcmBlocks() == 0);

    const std::vector<std::uint32_t> group_ids{0};
    const std::vector<std::int32_t> buckets{1};
    const std::vector<HostCache::HostSegmentRows> boundaries{{.first_row = 0, .past_end_row = 1}};
    CHECK(coordinator.Host().NumHostBoundariesThatFit(group_ids, buckets, boundaries) == 1u);
    const HostCache::HostAllocationBatch batch =
        coordinator.Host().AcquireHostBoundaries(group_ids, buckets, boundaries);
    REQUIRE(batch.stats.allocated == 1u);
    CHECK(coordinator.Allocator(0).BucketOf(batch.blocks.front()->Location()) == 1);
    {
        INFO("the bucket-0 entry is no victim");
        CHECK(coordinator.Host().ContainsHostCachedBlock(Key(cached[0], 0)));
    }
    CHECK_FALSE(coordinator.Host().ContainsHostCachedBlock(Key(cached[1], 0)));
}

// KV parallelism over two shards, two Full blocks per parent: a page's block
// lies in bucket page % 2, and its Host copy must too. Of the Host's two
// parents, one holds a pinned entry in bucket 0 and the other an unpinned
// one, each with bucket 1 free: the first page takes the unpinned entry's
// place (its parent empties, a parent for both buckets), the second page the
// other parent's bucket-1 block, and the third page finds no Host block in
// bucket 0 -- the Host takes two boundaries, though it has a free block in
// bucket 1 for the fourth. Without a snapshot pool block for the last two
// pages, the split refuses the image and nothing is evicted; with one, the
// retraction places exactly the first two pages, each beside its Device
// block's bucket, and the last two ride the pool as the split predicted.
TEST_CASE("RetractionImageSplitTest.OneFullHostBucketDecidesTheSplitBeforeAnyEviction") {
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = 2, .shard_count = 2},
    };
    for (const std::int32_t snapshot_parents : {0, 1}) {
        INFO(snapshot_parents);
        BlockPool pool(4, {2});
        BlockPool host_pool(2, {2});
        BlockPool snapshot_pool(snapshot_parents, {2});
        CacheCoordinator coordinator = MakeCoordinator(
            specs, 2, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, &snapshot_pool,
            /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
        // Outlives the transfer manager, whose snapshot store holds a slot.
        SnapshotSlotAllocator blob_slots(1);
        TierTransferManager transfers(coordinator);
        const std::vector<std::string> cached = ContentHashes({{91, 92}, {93, 94}});
        CacheBlockRef pinned = host_pool.AcquireBlocksInBuckets(0, std::array<std::int32_t, 1>{0}).front();
        coordinator.Host().CacheHostBlock(pinned, Key(cached[0], 0), std::nullopt);
        {
            CacheBlockRef unpinned = host_pool.AcquireBlocksInBuckets(0, std::array<std::int32_t, 1>{0}).front();
            coordinator.Host().CacheHostBlock(unpinned, Key(cached[1], 0), std::nullopt);
        }
        REQUIRE(host_pool.NumEmptyLcmBlocks() == 0);
        std::vector<BlockTable> tables(1);
        REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/8));
        const std::vector<std::string> image_pages = ContentHashes({{1, 2}, {3, 4}, {5, 6}, {7, 8}});
        CacheCompletedBlocksForTest(coordinator, tables, image_pages,
                                    CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                    /*first_new_prefix_page=*/0, /*num_computed_tokens=*/8,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                    /*publish_state=*/false);

        TierTransferManager::RetractionImageSplit split =
            transfers.SplitRetractionImage(tables, /*num_tokens=*/8, coordinator.PublishedDataSlots(tables, 8));
        CHECK(split.buckets == (std::vector<std::int32_t>{0, 1, 0, 1}));
        CHECK(split.num_host_boundaries == 2u);
        {
            INFO("the split evicts nothing");
            CHECK(coordinator.Host().ContainsHostCachedBlock(Key(cached[1], 0)));
        }
        if (snapshot_parents == 0) {
            CHECK(split.shortfall == ImageShortfall::kHostL2);
            coordinator.Free(tables);
            continue;
        }
        REQUIRE_FALSE(split.shortfall.has_value());
        std::optional<TierTransferManager::RetractionStores> stores = transfers.StartRetractionStores(
            "image", /*request_pool_index=*/1, std::make_shared<SnapshotSlotIndex>(blob_slots.Allocate()), tables,
            /*num_tokens=*/8, std::move(split));
        REQUIRE(stores.has_value());
        REQUIRE(stores->host_store.has_value());
        const std::vector<CacheTransfer>& copies = stores->host_store->transfers;
        REQUIRE(copies.size() == 2u);
        for (std::size_t page = 0; page < copies.size(); ++page) {
            CHECK(copies[page].content_hash == image_pages[page]);
            {
                INFO("page " << page << " keeps its owner");
                CHECK((copies[page].source_page - 1) % 2 == (copies[page].destination_page - 1) % 2);
            }
        }
        const TierTransferManager::WriteBackStats& stats = transfers.WriteBackStatsFor(HostStoreCause::kRetraction);
        CHECK(stats.snapshot_fallback == 2u);
        CHECK(stats.image_refused == 0u);
        {
            INFO("the last two pages ride the pool");
            CHECK(stores->snapshot_store.transfers.size() == 2u);
        }
        {
            INFO("the first page took its place");
            CHECK_FALSE(coordinator.Host().ContainsHostCachedBlock(Key(cached[1], 0)));
        }
        CHECK(coordinator.Host().ContainsHostCachedBlock(Key(cached[0], 0)));
        coordinator.Free(tables);
    }
}

// KV parallelism over two shards, two Full blocks per parent. Another request
// publishes the image's one page first, from a block in bucket 0; the
// victim's own block for that page lies in bucket 1, and its publication
// re-points the slot to the indexed block. The probe, made before that
// publication on PublishedDataSlotsAfter, reads the slot on the indexed block
// as well: the row goes to bucket 0, where the Host's one parent has a free
// block, not to bucket 1, which a pinned entry fills. The probe's split and
// the one made after the publication agree.
TEST_CASE("RetractionImageSplitTest.TheProbeCountsARowInTheBucketOfTheBlockItsPublicationDedupesOnto") {
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = 2, .shard_count = 2},
    };
    BlockPool pool(4, {2});
    BlockPool host_pool(1, {2});
    BlockPool snapshot_pool(1, {2});
    CacheCoordinator coordinator = MakeCoordinator(
        specs, 2, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, &snapshot_pool,
        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    TierTransferManager transfers(coordinator);
    const GroupAllocator& allocator = coordinator.Allocator(0);
    // Both compute the page. The publisher's block opens a parent at its
    // bucket-0 slot; the victim's takes that parent's bucket-1 hole, which
    // goes before a new parent.
    std::vector<BlockTable> publisher(1);
    REQUIRE(AdmitForTest(coordinator, publisher, /*num_tokens=*/2));
    std::vector<BlockTable> victim(1);
    REQUIRE(AdmitForTest(coordinator, victim, /*num_tokens=*/2));
    REQUIRE(allocator.BucketOf(publisher[0].Blocks()[0]->Location()) == 0);
    REQUIRE(allocator.BucketOf(victim[0].Blocks()[0]->Location()) == 1);
    const std::vector<std::string> page = ContentHashes({{1, 2}});
    CacheCompletedBlocksForTest(coordinator, publisher, page, CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                /*first_new_prefix_page=*/0, /*num_computed_tokens=*/2, CacheBoundaryKind::kEndpoint,
                                /*stream_completed_to_host=*/false, /*publish_state=*/false);
    CacheBlockRef pinned = host_pool.AcquireBlocksInBuckets(0, std::array<std::int32_t, 1>{1}).front();
    coordinator.Host().CacheHostBlock(pinned, Key(ContentHashes({{91, 92}})[0], 0), std::nullopt);

    const RequestProgress progress{
        .completed_pages =
            CompletedPages{
                .prefix_hashes = page,
                .first_new_prefix_page = 0,
                .boundary_kind = CacheBoundaryKind::kEndpoint,
            },
        .num_computed_tokens = 2,
    };
    const std::vector<std::vector<ImageSlot>> probed =
        coordinator.PublishedDataSlotsAfter(victim, /*num_tokens=*/2, progress);
    REQUIRE(probed[0].size() == 1u);
    {
        INFO("the block the publication leaves the slot on");
        CHECK(probed[0][0].block == publisher[0].Blocks()[0]);
    }
    const TierTransferManager::RetractionImageSplit probe =
        transfers.SplitRetractionImage(victim, /*num_tokens=*/2, probed);
    CHECK(probe.buckets == (std::vector<std::int32_t>{0}));
    CHECK(probe.num_host_boundaries == 1u);

    coordinator.CacheCompletedBlocks(victim, progress, CacheCoordinatorTestAccess::NextAccessEpoch(coordinator));
    REQUIRE(victim[0].Blocks()[0] == publisher[0].Blocks()[0]);
    const TierTransferManager::RetractionImageSplit retraction =
        transfers.SplitRetractionImage(victim, /*num_tokens=*/2, coordinator.PublishedDataSlots(victim, 2));
    CHECK(retraction.buckets == probe.buckets);
    CHECK(retraction.num_host_boundaries == probe.num_host_boundaries);
    CHECK(retraction.shortfall == probe.shortfall);
    coordinator.Free(victim);
    coordinator.Free(publisher);
}

// The boundaries go shallowest first whatever order the groups are declared
// in; K3 declares a State group before its Full group. A Full group and a
// State group, a block per page; the image's three pages publish the State
// checkpoint at the last one. The Host's one empty parent takes the first
// page's Full block, and the snapshot pool of four blocks the rest: the later
// pages' Full blocks and both State slots. Numbered in declaration order, the
// State checkpoint would put the last page first, whose two rows the one
// parent cannot take, and the pool could not hold the rest.
TEST_CASE("RetractionImageSplitTest.BoundariesGoShallowestFirstWhateverTheGroupOrder") {
    const CacheGroupSpec full{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2};
    const CacheGroupSpec state{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0};
    for (const bool state_first : {false, true}) {
        INFO(state_first);
        const std::vector<CacheGroupSpec> specs =
            state_first ? std::vector<CacheGroupSpec>{state, full} : std::vector<CacheGroupSpec>{full, state};
        const std::uint32_t full_group = state_first ? 1 : 0;
        BlockPool pool(8, {1, 1});
        BlockPool host_pool(1, {1, 1});
        BlockPool snapshot_pool(4, {1, 1});
        CacheCoordinator coordinator = MakeCoordinator(
            specs, 2, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, &snapshot_pool,
            /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
        // Outlives the transfer manager, whose snapshot store holds a slot.
        SnapshotSlotAllocator blob_slots(1);
        TierTransferManager transfers(coordinator);
        std::vector<BlockTable> tables(2);
        REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/6));
        const std::vector<std::string> image_pages = ContentHashes({{1, 2}, {3, 4}, {5, 6}});
        CacheCompletedBlocksForTest(coordinator, tables, image_pages,
                                    CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                    /*first_new_prefix_page=*/0, /*num_computed_tokens=*/6,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                    /*publish_state=*/true);

        TierTransferManager::RetractionImageSplit split =
            transfers.SplitRetractionImage(tables, /*num_tokens=*/6, coordinator.PublishedDataSlots(tables, 6));
        REQUIRE(split.boundaries.size() == 3u);
        for (std::size_t page = 0; page < split.boundaries.size(); ++page) {
            {
                INFO("boundary " << page);
                CHECK(split.slots[split.boundaries[page].first_row].key.content_hash == ContentHash{image_pages[page]});
            }
        }
        CHECK(split.num_host_boundaries == 1u);
        REQUIRE_FALSE(split.shortfall.has_value());
        std::optional<TierTransferManager::RetractionStores> stores = transfers.StartRetractionStores(
            "image", /*request_pool_index=*/1, std::make_shared<SnapshotSlotIndex>(blob_slots.Allocate()), tables,
            /*num_tokens=*/6, std::move(split));
        REQUIRE(stores.has_value());
        REQUIRE(stores->host_store.has_value());
        REQUIRE(stores->host_store->transfers.size() == 1u);
        CHECK(stores->host_store->transfers[0].content_hash == image_pages[0]);
        CHECK(stores->host_store->transfers[0].group_id == full_group);
        CHECK(transfers.WriteBackStatsFor(HostStoreCause::kRetraction).snapshot_fallback == 3u);
        coordinator.Free(tables);
    }
}

// Random images on random Hosts, placed block by block and, as under the
// write-back policy, by segments first. Per geometry -- a Full group alone or
// with State groups, its blocks dealt over one, two or eight KV-parallel shards
// (eight Full blocks and one State block per parent is K3's KVP8 shape) --
// each trial fills a Host of two to six parents with other prompts' entries,
// some pinned, and the Host's copies of none, some or all of the image's own
// pages (all of them: no row is left to copy), then splits an image of one to
// eight pages beside a snapshot pool of one to four parents. The split
// mutates nothing, and the plan of its first j boundaries counts min(j, k) of
// them, k the whole plan's count. An image the split holds is taken: the Host
// copies the rows of its first k boundaries, in order, and nothing else, the
// pool takes every later row, no image is refused, and no pinned entry or
// copy the image reuses moves. An image the split refuses is never taken, and
// leaves every Host entry where it was.
TEST_CASE("RetractionImageSplitTest.ProbeAndCommitAgreeOnEveryImage") {
    struct Geometry {
        std::int32_t shards;
        std::int32_t packing;
        std::int32_t num_state_groups;
    };
    std::mt19937 rng(20261026);
    std::size_t num_taken = 0;
    std::size_t num_taken_after_evicting = 0;
    std::size_t num_taken_with_pool_rows = 0;
    std::size_t num_refused = 0;
    std::size_t num_without_rows = 0;
    std::size_t num_short_of_the_host = 0;
    for (const bool place_by_segments : {false, true}) {
        for (const Geometry geometry :
             {Geometry{1, 1, 0}, Geometry{1, 2, 2}, Geometry{2, 2, 1}, Geometry{2, 4, 2}, Geometry{8, 8, 2}}) {
            std::vector<CacheGroupSpec> specs{CacheGroupSpec{.attn_kind = AttnKind::kFull,
                                                             .cache_blocks_per_lcm_block = geometry.packing,
                                                             .block_granularity = 2,
                                                             .shard_count = geometry.shards}};
            std::vector<std::int32_t> packings{geometry.packing};
            for (std::int32_t i = 0; i < geometry.num_state_groups; ++i) {
                specs.push_back(CacheGroupSpec{
                    .attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0});
                packings.push_back(1);
            }
            const auto num_groups = static_cast<std::uint32_t>(specs.size());
            for (std::int32_t trial = 0; trial < 120; ++trial) {
                INFO("by segments " << place_by_segments << ", shards " << geometry.shards << ", packing "
                                    << geometry.packing << ", State groups " << geometry.num_state_groups << ", trial "
                                    << trial);
                BlockPool pool(32, packings);
                BlockPool host_pool(2 + static_cast<std::int32_t>(rng() % 5), packings);
                BlockPool snapshot_pool(1 + static_cast<std::int32_t>(rng() % 4), packings);
                CacheCoordinator coordinator = MakeCoordinator(
                    specs, 2, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, &snapshot_pool,
                    /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/place_by_segments,
                    /*checkpoint_retention_requests=*/0);
                // Outlives the transfer manager, whose snapshot store holds a slot.
                SnapshotSlotAllocator blob_slots(1);
                TierTransferManager transfers(coordinator);
                std::vector<BlockTable> tables(num_groups);
                const auto num_pages = 1 + static_cast<std::int32_t>(rng() % 8);
                REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/2 * num_pages));
                std::vector<std::vector<std::int32_t>> page_tokens;
                for (std::int32_t page = 0; page < num_pages; ++page) {
                    page_tokens.push_back({1000 * trial + 2 * page + 1, 1000 * trial + 2 * page + 2});
                }
                CacheCompletedBlocksForTest(coordinator, tables, ContentHashes(page_tokens),
                                            CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                            /*first_new_prefix_page=*/0, /*num_computed_tokens=*/2 * num_pages,
                                            CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                            /*publish_state=*/geometry.num_state_groups > 0 && rng() % 2 == 0);
                const std::vector<std::vector<ImageSlot>> published =
                    coordinator.PublishedDataSlots(tables, 2 * num_pages);

                // The Host: the image's own pages (none, some or all of them, each
                // in its Device block's bucket) and other prompts' entries, in a
                // random order, while blocks are left. One in four is pinned.
                std::vector<CacheKey> host_keys;
                std::vector<CacheBlockRef> pinned;
                const std::uint32_t reuse = rng() % 3;
                std::vector<std::pair<CacheKey, std::int32_t>> placements;
                for (const std::vector<ImageSlot>& slots : published) {
                    for (const ImageSlot& slot : slots) {
                        if (reuse == 2 || (reuse == 1 && rng() % 2 == 0)) {
                            placements.emplace_back(slot.key,
                                                    coordinator.Allocator(static_cast<std::int32_t>(slot.key.group_id))
                                                        .BucketOf(slot.block->Location()));
                        }
                    }
                }
                // Other prompts' hashes repeat across groups, so a State entry may
                // have siblings at its hash.
                for (std::int32_t other = 0; other < 6 * geometry.packing; ++other) {
                    const std::uint32_t group_id = rng() % num_groups;
                    placements.emplace_back(Key("other" + std::to_string(rng() % (2 * geometry.packing)), group_id),
                                            static_cast<std::int32_t>(rng() % (group_id == 0 ? geometry.shards : 1)));
                }
                std::shuffle(placements.begin(), placements.end(), rng);
                for (const auto& [key, bucket] : placements) {
                    if (coordinator.Host().ContainsHostCachedBlock(key)) {
                        continue;
                    }
                    std::vector<CacheBlockRef> blocks =
                        host_pool.AcquireBlocksInBuckets(key.group_id, std::array<std::int32_t, 1>{bucket});
                    if (blocks.empty()) {
                        continue;
                    }
                    coordinator.Host().CacheHostBlock(blocks.front(), key, std::nullopt);
                    host_keys.push_back(key);
                    if (rng() % 4 == 0) {
                        pinned.push_back(std::move(blocks.front()));
                    }
                }
                const auto host_locations = [&] {
                    std::vector<std::optional<CacheBlockLocation>> locations;
                    for (const CacheKey& key : host_keys) {
                        const CacheBlockRef block = coordinator.Store().AcquireHostCachedBlock(key);
                        locations.push_back(block ? std::optional{block->Location()} : std::nullopt);
                    }
                    return locations;
                };
                const std::vector<std::optional<CacheBlockLocation>> before = host_locations();

                TierTransferManager::RetractionImageSplit split =
                    transfers.SplitRetractionImage(tables, 2 * num_pages, published);
                {
                    INFO("the split mutates nothing");
                    CHECK(host_locations() == before);
                }
                const std::size_t k = split.num_host_boundaries;
                REQUIRE(k <= split.boundaries.size());
                for (std::size_t j = 0; j <= split.boundaries.size(); ++j) {
                    const std::size_t num_rows = j == 0 ? 0 : split.boundaries[j - 1].past_end_row;
                    {
                        INFO(j << " boundaries");
                        CHECK(coordinator.Host().NumHostBoundariesThatFit(
                                  std::span(split.group_ids).first(num_rows), std::span(split.buckets).first(num_rows),
                                  std::span(split.boundaries).first(j)) == std::min(j, k));
                    }
                }
                num_without_rows += split.slots.empty() ? 1 : 0;
                num_short_of_the_host += k < split.boundaries.size() ? 1 : 0;
                if (split.shortfall) {
                    ++num_refused;
                    CHECK(host_locations() == before);
                    coordinator.Free(tables);
                    continue;
                }
                ++num_taken;
                const std::int32_t num_cached_before = coordinator.Host().NumHostCachedBlocks();
                const std::size_t num_host_rows = k == 0 ? 0 : split.boundaries[k - 1].past_end_row;
                std::vector<CacheTransfer> expected_copies;
                for (std::size_t row = 0; row < num_host_rows; ++row) {
                    expected_copies.push_back(
                        CacheTransfer{.group_id = split.group_ids[row],
                                      .content_hash = split.slots[row].key.content_hash.ToString(),
                                      .page_offset = split.slots[row].key.page_offset});
                }
                const std::size_t num_pool_rows = split.slots.size() - num_host_rows;
                std::optional<TierTransferManager::RetractionStores> stores = transfers.StartRetractionStores(
                    "image", /*request_pool_index=*/1, std::make_shared<SnapshotSlotIndex>(blob_slots.Allocate()),
                    tables, 2 * num_pages, std::move(split));
                REQUIRE(stores.has_value());
                std::vector<CacheTransfer> copies;
                if (stores->host_store) {
                    for (const CacheTransfer& copy : stores->host_store->transfers) {
                        copies.push_back(CacheTransfer{.group_id = copy.group_id,
                                                       .content_hash = copy.content_hash,
                                                       .page_offset = copy.page_offset});
                    }
                }
                CHECK(copies == expected_copies);
                const TierTransferManager::WriteBackStats& stats =
                    transfers.WriteBackStatsFor(HostStoreCause::kRetraction);
                CHECK(stats.snapshot_fallback == num_pool_rows);
                CHECK(stats.image_refused == 0u);
                num_taken_after_evicting += coordinator.Host().NumHostCachedBlocks() < num_cached_before ? 1 : 0;
                num_taken_with_pool_rows += num_pool_rows > 0 ? 1 : 0;
                const std::vector<std::optional<CacheBlockLocation>> after = host_locations();
                for (std::size_t i = 0; i < host_keys.size(); ++i) {
                    const bool is_pinned = std::ranges::any_of(
                        pinned, [&](const CacheBlockRef& block) { return block->Location() == before[i]; });
                    const bool reused = host_keys[i].content_hash.ToString().rfind("other", 0) != 0;
                    if (is_pinned || reused) {
                        {
                            INFO(host_keys[i].content_hash);
                            CHECK(after[i] == before[i]);
                        }
                    }
                }
                coordinator.Free(tables);
            }
        }
    }
    // Every case occurred.
    CHECK(num_taken > 0u);
    CHECK(num_taken_after_evicting > 0u);
    CHECK(num_taken_with_pool_rows > 0u);
    CHECK(num_refused > 0u);
    CHECK(num_without_rows > 0u);
    CHECK(num_short_of_the_host > 0u);
}

// ---------------------------------------------------------------------------
// A retraction image's Host L2 leg under the write-back policy
// (write_back_evictions): of the leading boundaries the Host can take, it takes
// room by whole segments first, as an eviction write-back does, then block by
// block for the boundaries the segment step drops
// (HostCache::NumHostBoundariesThatFit). The write-back transaction's
// K3 fixture with a snapshot pool. Unless a test says else, an image is a
// request's one page of Full KV published without a checkpoint: its leg is
// one Full block, and the rest of it rides the pool.
// ---------------------------------------------------------------------------
class ImageWriteBackTransactionTest : public WriteBackTransactionTest {
protected:
    ImageWriteBackTransactionTest() : WriteBackTransactionTest(/*full_shard_count=*/1, /*num_snapshot_pages=*/32) {}
};

// The Host holds two finished sessions over the same two pages and nothing
// else -- s0 s1 a2 a3 tA and s0 s1 b2 b3 tB with their checkpoints, s1 its
// least recently used entry -- and no room. By segments the leg takes a leaf
// of the Host's tree, A's own pages and tail, whole, and B still resumes from
// the Host. Block by block it would take s1, and the next collection both
// sessions under that gap.
TEST_CASE_METHOD(scheduler_test::Prepared<ImageWriteBackTransactionTest>,
                 "ImageWriteBackTransactionTest.AnImagesL2LegTakesAHostLeafNotAMiddlePage") {
    PublishTwoSessionsSharingTwoPages();
    const std::vector<CacheKey> a = KeysOf(a_hashes_, a_tail_);
    const std::vector<CacheKey> b = KeysOf(b_hashes_, b_tail_);
    StoreOnHost(a[1]);
    StoreOnHost(a[0]);
    for (std::size_t member = 2; member < a.size(); ++member) {
        StoreOnHost(a[member]);
    }
    for (std::size_t member = 2; member < b.size(); ++member) {
        StoreOnHost(b[member]);
    }
    REQUIRE(coordinator_.ClearDeviceCache());
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);

    std::vector<BlockTable> image(4);
    REQUIRE(AdmitForTest(coordinator_, image, kP));
    CacheCompletedBlocksForTest(coordinator_, image, ContentHashes({MakeTokens(kP, 900)}),
                                CacheCoordinatorTestAccess::NextAccessEpoch(coordinator_),
                                /*first_new_prefix_page=*/0, /*num_computed_tokens=*/kP, CacheBoundaryKind::kEndpoint,
                                /*stream_completed_to_host=*/false, /*publish_state=*/false);
    TierTransferManager::RetractionImageSplit split =
        transfers_.SplitRetractionImage(image, kP, coordinator_.PublishedDataSlots(image, kP));
    REQUIRE(split.group_ids == (std::vector<std::uint32_t>{0}));
    REQUIRE(split.num_host_boundaries == 1u);
    REQUIRE_FALSE(split.shortfall.has_value());
    const std::optional<TierTransferManager::RetractionStores> stores = transfers_.StartRetractionStores(
        "image", /*request_pool_index=*/1, std::make_shared<SnapshotSlotIndex>(blob_slots_.Allocate()), image, kP,
        std::move(split));
    REQUIRE(stores.has_value());
    coordinator_.Free(image);

    {
        INFO("a2, a3, A's tail block and its checkpoints");
        CHECK(coordinator_.Evictor().HostEvictions().lru.blocks == 6u);
    }
    coordinator_.CollectDeadEntries();
    {
        INFO("B resumes from the Host");
        CHECK(HostEntries(b) == 8);
    }
    {
        INFO("s0 and s1");
        CHECK(HostEntries(a) == 2);
    }
}

// A's write-back is in flight -- a2, a3, A's tail block and checkpoints,
// under s1 -- and the Host holds B with s0 and s1, all of one age, s1 and s0
// in its first blocks, and no room. s0 and s1 are no victim by segments: A
// would land under a gap. The leg takes B's own pages and tail; A publishes
// at its ACK and resumes from the Host. Block by block the leg would take s1,
// the first of the oldest entries.
TEST_CASE_METHOD(scheduler_test::Prepared<ImageWriteBackTransactionTest>,
                 "ImageWriteBackTransactionTest.AnImagesL2LegDoesNotCutAboveAnInFlightSegment") {
    const std::vector<std::int32_t> a_tokens = MakeTokens(18);
    std::vector<std::int32_t> b_tokens = MakeTokens(18, 100);
    std::copy_n(a_tokens.begin(), 2 * kP, b_tokens.begin());
    std::vector<BlockTable> tables(4);
    const TailPublication a_tail = *PublishFinal(tables, a_tokens);
    const std::vector<CacheKey> a = KeysOf(hashes_, a_tail);
    coordinator_.Free(tables);
    // Host copies of s1 and s0, made before B's publication touches them: B's
    // write-back publishes them at B's age, as its own blocks.
    StoreOnHost(a[1]);
    StoreOnHost(a[0]);
    const TailPublication b_tail = *PublishFinal(tables, b_tokens);
    const std::vector<CacheKey> b = KeysOf(hashes_, b_tail);
    coordinator_.Free(tables);
    const std::optional<WriteBackOperation> a_op = EvictOldestAndDrain();
    REQUIRE(a_op.has_value());
    {
        INFO("a2, a3, A's tail block and its checkpoints");
        REQUIRE(a_op->transfers.size() == 6u);
    }
    const std::optional<WriteBackOperation> b_op = EvictOldestAndDrain();
    REQUIRE(b_op.has_value());
    {
        INFO("B's own; s0 and s1 are on the Host");
        REQUIRE(b_op->transfers.size() == 6u);
    }
    REQUIRE(transfers_.CompleteWriteBack(b_op->op_id).size() == 8u);
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);

    std::vector<BlockTable> image(4);
    REQUIRE(AdmitForTest(coordinator_, image, kP));
    CacheCompletedBlocksForTest(coordinator_, image, ContentHashes({MakeTokens(kP, 900)}),
                                CacheCoordinatorTestAccess::NextAccessEpoch(coordinator_),
                                /*first_new_prefix_page=*/0, /*num_computed_tokens=*/kP, CacheBoundaryKind::kEndpoint,
                                /*stream_completed_to_host=*/false, /*publish_state=*/false);
    TierTransferManager::RetractionImageSplit split =
        transfers_.SplitRetractionImage(image, kP, coordinator_.PublishedDataSlots(image, kP));
    REQUIRE(split.num_host_boundaries == 1u);
    REQUIRE_FALSE(split.shortfall.has_value());
    const std::optional<TierTransferManager::RetractionStores> stores = transfers_.StartRetractionStores(
        "image", /*request_pool_index=*/1, std::make_shared<SnapshotSlotIndex>(blob_slots_.Allocate()), image, kP,
        std::move(split));
    REQUIRE(stores.has_value());
    coordinator_.Free(image);
    {
        INFO("s0 and s1");
        CHECK(HostEntries(b) == 2);
    }
    {
        INFO("b2, b3, B's tail block and its checkpoints");
        CHECK(coordinator_.Evictor().HostEvictions().lru.blocks == 6u);
    }

    CHECK(transfers_.CompleteWriteBack(a_op->op_id).size() == 6u);
    coordinator_.CollectDeadEntries();
    {
        INFO("A resumes from the Host");
        CHECK(HostEntries(a) == 8);
    }
    CHECK(transfers_.WriteBackStatsFor(HostStoreCause::kEviction).cancelled == 0u);
}

// As above, A's write-back is in flight under s1, but B's own entries have
// left the Host and a reader holds s0: the Host holds s0 and s1 alone, and no
// room, and no victim by segments is left. The leg falls back to single
// blocks and takes s1 -- the image comes before the cache. A still publishes
// at its ACK (its checkpoint boundary on its way counts on the Host, and its
// settlement does not look above its node), and the next collection takes it
// under the gap. Nothing stays pinned or in flight once the image's copies
// land and it is let go.
TEST_CASE_METHOD(scheduler_test::Prepared<ImageWriteBackTransactionTest>,
                 "ImageWriteBackTransactionTest.AnImagesL2LegFallsBackToSingleBlocksAboveAnInFlightSegment") {
    PublishTwoSessionsSharingTwoPages();
    const std::optional<WriteBackOperation> a_op = EvictOldestAndDrain();
    REQUIRE(a_op.has_value());
    REQUIRE(a_op->transfers.size() == 6u);
    const std::optional<WriteBackOperation> b_op = EvictOldestAndDrain();
    REQUIRE(b_op.has_value());
    {
        INFO("B with s0 and s1");
        REQUIRE(transfers_.CompleteWriteBack(b_op->op_id).size() == 8u);
    }
    REQUIRE(CacheCoordinatorTestAccess::EvictHostCachedBlock(coordinator_, Key(b_tail_.hash.ToString(), 1)));
    coordinator_.CollectDeadEntries();
    {
        INFO("s0 and s1");
        REQUIRE(coordinator_.Host().NumHostCachedBlocks() == 2);
    }
    CacheBlockRef reader = coordinator_.Store().AcquireHostCachedBlock(Key(b_hashes_[0], 0));
    REQUIRE(static_cast<bool>(reader));
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);

    std::vector<BlockTable> image(4);
    REQUIRE(AdmitForTest(coordinator_, image, kP));
    CacheCompletedBlocksForTest(coordinator_, image, ContentHashes({MakeTokens(kP, 900)}),
                                CacheCoordinatorTestAccess::NextAccessEpoch(coordinator_),
                                /*first_new_prefix_page=*/0, /*num_computed_tokens=*/kP, CacheBoundaryKind::kEndpoint,
                                /*stream_completed_to_host=*/false, /*publish_state=*/false);
    TierTransferManager::RetractionImageSplit split =
        transfers_.SplitRetractionImage(image, kP, coordinator_.PublishedDataSlots(image, kP));
    REQUIRE(split.num_host_boundaries == 1u);
    REQUIRE_FALSE(split.shortfall.has_value());
    std::optional<TierTransferManager::RetractionStores> stores = transfers_.StartRetractionStores(
        "image", /*request_pool_index=*/1, std::make_shared<SnapshotSlotIndex>(blob_slots_.Allocate()), image, kP,
        std::move(split));
    REQUIRE(stores.has_value());
    coordinator_.Free(image);
    {
        INFO("s1");
        CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(b_hashes_[1], 0)));
    }

    {
        INFO("A publishes");
        CHECK(transfers_.CompleteWriteBack(a_op->op_id).size() == 6u);
    }
    CHECK(transfers_.WriteBackStatsFor(HostStoreCause::kEviction).cancelled == 0u);
    const CacheEvictor::HostEvictionStats before = coordinator_.Evictor().HostEvictions();
    coordinator_.CollectDeadEntries();
    {
        INFO("a2, a3, A's tail block and its checkpoints, under the gap");
        CHECK(coordinator_.Evictor().HostEvictions().dead_entry.blocks - before.dead_entry.blocks == 6u);
    }

    reader.reset();
    REQUIRE(stores->host_store.has_value());
    transfers_.CompleteWriteBack(stores->host_store->op_id);
    transfers_.CompleteSnapshotStore(stores->snapshot_store.op_id);
    stores.reset();
    CHECK(coordinator_.Host().NumPinnedHostCachedBlocks() == 0);
    CHECK_FALSE(transfers_.HasAnyInFlight());
}

// An image's Host entries stay pinned until its restore. A first image's
// page lands on the Host first, its oldest Full entry; a session Y follows,
// on the Host alone, and the Host has no room. A second image's leg takes Y
// by segments. Then a session Z, on the Host alone, whose tail KV a reader
// holds. A third image's leg reclaims Z's unpinned State while retaining its
// KV. Neither step touches the earlier images' entries.
TEST_CASE_METHOD(scheduler_test::Prepared<ImageWriteBackTransactionTest>,
                 "ImageWriteBackTransactionTest.AnImagesL2LegLeavesAnotherImagesEntries") {
    std::vector<BlockTable> first(4);
    REQUIRE(AdmitForTest(coordinator_, first, kP));
    const std::vector<std::string> first_page = ContentHashes({MakeTokens(kP, 900)});
    CacheCompletedBlocksForTest(coordinator_, first, first_page,
                                CacheCoordinatorTestAccess::NextAccessEpoch(coordinator_),
                                /*first_new_prefix_page=*/0, /*num_computed_tokens=*/kP, CacheBoundaryKind::kEndpoint,
                                /*stream_completed_to_host=*/false, /*publish_state=*/false);
    TierTransferManager::RetractionImageSplit split =
        transfers_.SplitRetractionImage(first, kP, coordinator_.PublishedDataSlots(first, kP));
    REQUIRE_FALSE(split.shortfall.has_value());
    const std::optional<TierTransferManager::RetractionStores> first_image = transfers_.StartRetractionStores(
        "first", /*request_pool_index=*/1, std::make_shared<SnapshotSlotIndex>(blob_slots_.Allocate()), first, kP,
        std::move(split));
    REQUIRE(first_image.has_value());
    REQUIRE(first_image->host_store.has_value());
    transfers_.CompleteWriteBack(first_image->host_store->op_id);
    transfers_.CompleteSnapshotStore(first_image->snapshot_store.op_id);
    coordinator_.Free(first);
    const CacheKey first_key = Key(first_page[0], 0);
    const CacheBlockLocation first_location = coordinator_.Store().AcquireHostCachedBlock(first_key)->Location();

    std::vector<BlockTable> tables(4);
    const TailPublication y_tail = *PublishFinal(tables, MakeTokens(18, 300));
    const std::vector<CacheKey> y = KeysOf(hashes_, y_tail);
    coordinator_.Free(tables);
    for (const CacheKey& key : y) {
        StoreOnHost(key);
    }
    REQUIRE(coordinator_.ClearDeviceCache());
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);

    std::vector<BlockTable> second(4);
    REQUIRE(AdmitForTest(coordinator_, second, kP));
    const std::vector<std::string> second_page = ContentHashes({MakeTokens(kP, 950)});
    CacheCompletedBlocksForTest(coordinator_, second, second_page,
                                CacheCoordinatorTestAccess::NextAccessEpoch(coordinator_),
                                /*first_new_prefix_page=*/0, /*num_computed_tokens=*/kP, CacheBoundaryKind::kEndpoint,
                                /*stream_completed_to_host=*/false, /*publish_state=*/false);
    split = transfers_.SplitRetractionImage(second, kP, coordinator_.PublishedDataSlots(second, kP));
    REQUIRE(split.num_host_boundaries == 1u);
    REQUIRE_FALSE(split.shortfall.has_value());
    const std::optional<TierTransferManager::RetractionStores> second_image = transfers_.StartRetractionStores(
        "second", /*request_pool_index=*/2, std::make_shared<SnapshotSlotIndex>(blob_slots_.Allocate()), second, kP,
        std::move(split));
    REQUIRE(second_image.has_value());
    REQUIRE(second_image->host_store.has_value());
    transfers_.CompleteWriteBack(second_image->host_store->op_id);
    transfers_.CompleteSnapshotStore(second_image->snapshot_store.op_id);
    coordinator_.Free(second);
    {
        INFO("Y, whole");
        CHECK(HostEntries(y) == 0);
    }
    CHECK(coordinator_.Store().AcquireHostCachedBlock(first_key)->Location() == first_location);
    const CacheKey second_key = Key(second_page[0], 0);
    const CacheBlockLocation second_location = coordinator_.Store().AcquireHostCachedBlock(second_key)->Location();

    held_.clear();
    const TailPublication z_tail = *PublishFinal(tables, MakeTokens(18, 400));
    const std::vector<CacheKey> z = KeysOf(hashes_, z_tail);
    coordinator_.Free(tables);
    for (const CacheKey& key : z) {
        StoreOnHost(key);
    }
    REQUIRE(coordinator_.ClearDeviceCache());
    const CacheBlockRef reader = coordinator_.Store().AcquireHostCachedBlock(Key(z_tail.hash.ToString(), 0));
    REQUIRE(static_cast<bool>(reader));
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);

    std::vector<BlockTable> third(4);
    REQUIRE(AdmitForTest(coordinator_, third, kP));
    CacheCompletedBlocksForTest(coordinator_, third, ContentHashes({MakeTokens(kP, 990)}),
                                CacheCoordinatorTestAccess::NextAccessEpoch(coordinator_),
                                /*first_new_prefix_page=*/0, /*num_computed_tokens=*/kP, CacheBoundaryKind::kEndpoint,
                                /*stream_completed_to_host=*/false, /*publish_state=*/false);
    split = transfers_.SplitRetractionImage(third, kP, coordinator_.PublishedDataSlots(third, kP));
    REQUIRE(split.num_host_boundaries == 1u);
    REQUIRE_FALSE(split.shortfall.has_value());
    const std::optional<TierTransferManager::RetractionStores> third_image = transfers_.StartRetractionStores(
        "third", /*request_pool_index=*/3, std::make_shared<SnapshotSlotIndex>(blob_slots_.Allocate()), third, kP,
        std::move(split));
    REQUIRE(third_image.has_value());
    coordinator_.Free(third);
    for (const CacheKey& key : z) {
        CHECK(coordinator_.Host().ContainsHostCachedBlock(key) == (key.group_id == 0));
    }
    {
        INFO("Z's four pages and pinned tail KV remain");
        CHECK(HostEntries(z) == 5);
    }
    CHECK(coordinator_.Store().AcquireHostCachedBlock(first_key)->Location() == first_location);
    CHECK(coordinator_.Store().AcquireHostCachedBlock(second_key)->Location() == second_location);
}

// A retracted session's pages are cache on the Device once the victim lets
// go, and an admission of the same plan evicts them while the image's own
// write-back carries every one of them to the Host. The eviction's drain
// borrows that store's blocks -- they publish at its ACK -- and copies
// nothing: each block crosses once, and the segment publishes at the image
// store's ACK, on the same Host entries.
TEST_CASE_METHOD(scheduler_test::Prepared<ImageWriteBackTransactionTest>,
                 "ImageWriteBackTransactionTest.AnEvictionDrainBorrowsAnImagesTicket") {
    std::vector<BlockTable> image(4);
    const TailPublication tail = *PublishFinal(image, MakeTokens(18));
    const std::vector<CacheKey> keys = KeysOf(hashes_, tail);
    TierTransferManager::RetractionImageSplit split =
        transfers_.SplitRetractionImage(image, 18, coordinator_.PublishedDataSlots(image, 18));
    {
        INFO("four pages, the tail block and its checkpoints");
        REQUIRE(split.slots.size() == 8u);
    }
    REQUIRE_FALSE(split.shortfall.has_value());
    const std::optional<TierTransferManager::RetractionStores> stores = transfers_.StartRetractionStores(
        "image", /*request_pool_index=*/1, std::make_shared<SnapshotSlotIndex>(blob_slots_.Allocate()), image, 18,
        std::move(split));
    REQUIRE(stores.has_value());
    REQUIRE(stores->host_store.has_value());
    REQUIRE(stores->host_store->transfers.size() == 8u);
    coordinator_.Free(image);

    {
        INFO("nothing to copy");
        CHECK_FALSE(EvictOldestAndDrain().has_value());
    }
    const TierTransferManager::WriteBackStats& stats = transfers_.WriteBackStatsFor(HostStoreCause::kEviction);
    CHECK(stats.in_flight == 8u);
    CHECK(stats.ops == 0u);
    CHECK(stats.blocks == (std::vector<std::uint64_t>{0, 0, 0, 0}));
    {
        INFO("the image's entries, then the segment's, the same");
        CHECK(transfers_.CompleteWriteBack(stores->host_store->op_id).size() == 8u + 8u);
    }
    CHECK(HostEntries(keys) == 8);
    CHECK(coordinator_.Host().NumHostCachedBlocks() == 8);
    CHECK(stats.cancelled == 0u);
}

// X's eviction write-back is in flight when a request publishes X's prompt on
// the Device again and is retracted: its image's slots are keys that
// write-back carries, but those tickets publish only through X's segment,
// which may wait for other ops or be cancelled. The image borrows none of
// them: it takes Host blocks of its own and copies every slot. The per-prior
// cap then drops the prompt's tail, and X's segment is cancelled at its ACK;
// the image's copies land and publish all the same.
TEST_CASE_METHOD(scheduler_test::Prepared<ImageWriteBackTransactionTest>,
                 "ImageWriteBackTransactionTest.AnImageDoesNotBorrowAnEvictionWriteBacksTicket") {
    const std::vector<std::int32_t> tokens = MakeTokens(18);
    std::vector<BlockTable> tables(4);
    PublishFinal(tables, tokens);
    const std::vector<std::string> pages = hashes_;
    coordinator_.Free(tables);
    const std::optional<WriteBackOperation> x_op = EvictOldestAndDrain();
    REQUIRE(x_op.has_value());
    REQUIRE(x_op->transfers.size() == 8u);

    std::vector<BlockTable> image(4);
    const TailPublication tail = *PublishFinal(image, tokens);
    const std::vector<CacheKey> keys = KeysOf(pages, tail);
    TierTransferManager::RetractionImageSplit split =
        transfers_.SplitRetractionImage(image, 18, coordinator_.PublishedDataSlots(image, 18));
    {
        INFO("nothing borrowed");
        CHECK(split.host_slot_stores.empty());
    }
    REQUIRE(split.slots.size() == 8u);
    REQUIRE(split.num_host_boundaries == split.boundaries.size());
    REQUIRE_FALSE(split.shortfall.has_value());
    const std::optional<TierTransferManager::RetractionStores> stores = transfers_.StartRetractionStores(
        "image", /*request_pool_index=*/1, std::make_shared<SnapshotSlotIndex>(blob_slots_.Allocate()), image, 18,
        std::move(split));
    REQUIRE(stores.has_value());
    REQUIRE(stores->host_store.has_value());
    CHECK(stores->host_store->transfers.size() == 8u);
    CHECK(transfers_.WriteBackStatsFor(HostStoreCause::kRetraction).in_flight == 0u);
    coordinator_.Free(image);

    PublishEightTailsWithoutCheckpoints(pages);
    REQUIRE(coordinator_.TailCapEvictions() == 1);
    CHECK(transfers_.CompleteWriteBack(x_op->op_id).empty());
    CHECK(transfers_.WriteBackStatsFor(HostStoreCause::kEviction).cancelled == 8u);
    CHECK(transfers_.CompleteWriteBack(stores->host_store->op_id).size() == 8u);
    CHECK(HostEntries(keys) == 8);
    {
        INFO("the image's");
        CHECK(coordinator_.Host().NumPinnedHostCachedBlocks() == 8);
    }
}

// The segment step plans every boundary of an image and places the leading
// ones the Host has room for -- none, some or all of three, dropping them
// from the deepest. One Full group, a block per page, under the write-back
// policy; the Host holds the parameter's number of an older prompt's pages,
// alone, and no other room. The leg takes their places, a boundary each, and
// the pool takes the rest.
class ImageHostPrefixTest : public scheduler_test::Fixture, public scheduler_test::Parameter<std::int32_t> {};

const auto kImageHostPrefixTestCases =
    scheduler_test::NumberedCases<ImageHostPrefixTest::ParamType>(std::array{0, 2, 3});

PARAMETERIZED_TEST_CASE(ImageHostPrefixTest, TheSegmentStepPlacesTheBoundariesTheHostCanTake, "HostPrefixes") {
    const std::int32_t num_host_pages = GetParam();
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
    };
    BlockPool pool(8, {1});
    BlockPool host_pool(3, {1});
    BlockPool snapshot_pool(3, {1});
    CacheCoordinator coordinator = MakeCoordinator(
        specs, 2, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, &snapshot_pool,
        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
    // Outlives the transfer manager, whose snapshot store holds a slot.
    SnapshotSlotAllocator blob_slots(1);
    TierTransferManager transfers(coordinator);
    const std::vector<std::string> older = ContentHashes({{91, 92}, {93, 94}, {95, 96}});
    std::vector<BlockTable> tables(1);
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/6));
    CacheCompletedBlocksForTest(coordinator, tables, older, CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                /*first_new_prefix_page=*/0, /*num_computed_tokens=*/6, CacheBoundaryKind::kEndpoint,
                                /*stream_completed_to_host=*/false, /*publish_state=*/false);
    coordinator.Free(tables);
    std::vector<CacheBlockRef> held;
    for (std::int32_t page = 0; page < 3; ++page) {
        CacheBlockRef block = host_pool.AcquireBlock(0);
        if (page < num_host_pages) {
            coordinator.Host().CacheHostBlock(block, Key(older[static_cast<std::size_t>(page)], 0), std::nullopt);
        } else {
            held.push_back(std::move(block));
        }
    }
    REQUIRE(coordinator.ClearDeviceCache());

    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/6));
    const std::vector<std::string> image_pages = ContentHashes({{1, 2}, {3, 4}, {5, 6}});
    CacheCompletedBlocksForTest(coordinator, tables, image_pages,
                                CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                /*first_new_prefix_page=*/0, /*num_computed_tokens=*/6, CacheBoundaryKind::kEndpoint,
                                /*stream_completed_to_host=*/false, /*publish_state=*/false);
    TierTransferManager::RetractionImageSplit split =
        transfers.SplitRetractionImage(tables, /*num_tokens=*/6, coordinator.PublishedDataSlots(tables, 6));
    REQUIRE(split.boundaries.size() == 3u);
    CHECK(split.num_host_boundaries == static_cast<std::size_t>(num_host_pages));
    REQUIRE_FALSE(split.shortfall.has_value());
    const std::optional<TierTransferManager::RetractionStores> stores = transfers.StartRetractionStores(
        "image", /*request_pool_index=*/1, std::make_shared<SnapshotSlotIndex>(blob_slots.Allocate()), tables,
        /*num_tokens=*/6, std::move(split));
    REQUIRE(stores.has_value());
    std::vector<std::string> copied;
    if (stores->host_store) {
        for (const CacheTransfer& copy : stores->host_store->transfers) {
            copied.push_back(copy.content_hash);
        }
    }
    CHECK(copied == std::vector<std::string>(image_pages.begin(), image_pages.begin() + num_host_pages));
    CHECK(transfers.WriteBackStatsFor(HostStoreCause::kRetraction).snapshot_fallback ==
          static_cast<std::uint64_t>(3 - num_host_pages));
    {
        INFO("the older prompt's pages");
        CHECK(coordinator.Evictor().HostEvictions().lru.blocks == static_cast<std::uint64_t>(num_host_pages));
    }
    coordinator.Free(tables);
}

// Both steps in one image, the fallback planning against the Host the
// segment step leaves. One Full group, a block per page, under the write-back
// policy. The Host's five blocks hold an older prompt Z, z0 z1 z2, its last
// page read, and then a prompt Y, y0 y1, on the Host alone: z0 and z1 are the
// oldest entries, but no victim by segments, Z's leaf being in use. The
// image's three pages: by segments Y's two pages, a leaf at a time, make room
// for the first two; the fallback places the third in z0's place, its room
// counted beside the room Y left, and z1 stays.
TEST_CASE("ImageSegmentsThenBlocksTest.TheFallbackPlansOnTheHostTheSegmentsLeave") {
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
    };
    BlockPool pool(8, {1});
    BlockPool host_pool(5, {1});
    BlockPool snapshot_pool(1, {1});
    CacheCoordinator coordinator = MakeCoordinator(
        specs, 2, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, &snapshot_pool,
        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
    // Outlives the transfer manager, whose snapshot store holds a slot.
    SnapshotSlotAllocator blob_slots(1);
    TierTransferManager transfers(coordinator);
    const std::vector<std::string> z = ContentHashes({{91, 92}, {93, 94}, {95, 96}});
    const std::vector<std::string> y = ContentHashes({{81, 82}, {83, 84}});
    std::vector<BlockTable> tables(1);
    for (const std::vector<std::string>& prompt : {z, y}) {
        const auto num_tokens = 2 * static_cast<std::int32_t>(prompt.size());
        REQUIRE(AdmitForTest(coordinator, tables, num_tokens));
        CacheCompletedBlocksForTest(coordinator, tables, prompt,
                                    CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                    /*first_new_prefix_page=*/0, num_tokens, CacheBoundaryKind::kEndpoint,
                                    /*stream_completed_to_host=*/false, /*publish_state=*/false);
        coordinator.Free(tables);
        for (const std::string& page : prompt) {
            CacheBlockRef block = host_pool.AcquireBlock(0);
            coordinator.Host().CacheHostBlock(block, Key(page, 0), std::nullopt);
        }
    }
    REQUIRE(coordinator.ClearDeviceCache());
    REQUIRE(host_pool.NumEmptyLcmBlocks() == 0);
    const CacheBlockRef reader = coordinator.Store().AcquireHostCachedBlock(Key(z.back(), 0));

    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/6));
    CacheCompletedBlocksForTest(coordinator, tables, ContentHashes({{1, 2}, {3, 4}, {5, 6}}),
                                CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                /*first_new_prefix_page=*/0, /*num_computed_tokens=*/6, CacheBoundaryKind::kEndpoint,
                                /*stream_completed_to_host=*/false, /*publish_state=*/false);
    TierTransferManager::RetractionImageSplit split =
        transfers.SplitRetractionImage(tables, /*num_tokens=*/6, coordinator.PublishedDataSlots(tables, 6));
    REQUIRE(split.num_host_boundaries == 3u);
    REQUIRE_FALSE(split.shortfall.has_value());
    const std::optional<TierTransferManager::RetractionStores> stores = transfers.StartRetractionStores(
        "image", /*request_pool_index=*/1, std::make_shared<SnapshotSlotIndex>(blob_slots.Allocate()), tables,
        /*num_tokens=*/6, std::move(split));
    REQUIRE(stores.has_value());
    CHECK_FALSE(coordinator.Host().ContainsHostCachedBlock(Key(y[0], 0)));
    CHECK_FALSE(coordinator.Host().ContainsHostCachedBlock(Key(y[1], 0)));
    CHECK_FALSE(coordinator.Host().ContainsHostCachedBlock(Key(z[0], 0)));
    {
        INFO("the fallback counts the room Y left");
        CHECK(coordinator.Host().ContainsHostCachedBlock(Key(z[1], 0)));
    }
    CHECK(coordinator.Evictor().HostEvictions().lru.blocks == 3u);
    coordinator.Free(tables);
}

// Both Host policies fit the complete image while protecting the pinned checkpoint.
// The segment policy can reclaim its dead checkpoint before the shared block plan.
TEST_CASE("ImageSegmentsThenBlocksTest.BothPoliciesPlaceTheWholeImageWithAPinnedCheckpoint") {
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = 2},
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    for (const bool write_back_evictions : {false, true}) {
        INFO(write_back_evictions);
        BlockPool pool(8, {2, 1, 1});
        BlockPool host_pool(5, {2, 1, 1});
        BlockPool snapshot_pool(2, {2, 1, 1});
        CacheCoordinator coordinator = MakeCoordinator(
            specs, 2, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, &snapshot_pool,
            /*stream_device_cache_to_host=*/false, write_back_evictions, /*checkpoint_retention_requests=*/0);
        // Outlives the transfer manager, whose snapshot store holds a slot.
        SnapshotSlotAllocator blob_slots(1);
        TierTransferManager transfers(coordinator);
        const std::vector<std::string> cached = ContentHashes({{91, 92}, {93, 94}, {95, 96}, {97, 98}});
        const CacheKey z = Key(cached[0], 0);
        const CacheKey x = Key(cached[1], 0);
        const CacheKey x_checkpoint = Key(cached[1], 2);
        const CacheKey y = Key(cached[2], 0);
        const CacheKey w = Key(cached[3], 1);
        const CacheKey y_checkpoint = Key(cached[2], 1);
        CacheBlockRef pinned;
        for (const CacheKey& key : {z, x, x_checkpoint, y, w, y_checkpoint}) {
            CacheBlockRef block = host_pool.AcquireBlock(key.group_id);
            coordinator.Host().CacheHostBlock(block, key, std::nullopt);
            if (key.group_id == 2) {
                pinned = std::move(block);
            }
        }
        REQUIRE(host_pool.NumEmptyLcmBlocks() == 0);
        {
            INFO("beside y");
            REQUIRE(host_pool.NumFreeSlots(0) == 1);
        }
        std::vector<BlockTable> tables(3);
        REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/8));
        CacheCompletedBlocksForTest(coordinator, tables, ContentHashes({{1, 2}, {3, 4}, {5, 6}, {7, 8}}),
                                    CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                    /*first_new_prefix_page=*/0, /*num_computed_tokens=*/8,
                                    CacheBoundaryKind::kEndpoint,
                                    /*stream_completed_to_host=*/false, /*publish_state=*/true);

        TierTransferManager::RetractionImageSplit split =
            transfers.SplitRetractionImage(tables, /*num_tokens=*/8, coordinator.PublishedDataSlots(tables, 8));
        REQUIRE(split.group_ids == (std::vector<std::uint32_t>{0, 0, 0, 0, 1, 2}));
        REQUIRE(split.num_host_boundaries == 4u);
        REQUIRE_FALSE(split.shortfall.has_value());
        const std::optional<TierTransferManager::RetractionStores> stores = transfers.StartRetractionStores(
            "image", /*request_pool_index=*/1, std::make_shared<SnapshotSlotIndex>(blob_slots.Allocate()), tables,
            /*num_tokens=*/8, std::move(split));
        REQUIRE(stores.has_value());
        REQUIRE(stores->host_store.has_value());
        CHECK(stores->host_store->transfers.size() == 6u);
        CHECK(transfers.WriteBackStatsFor(HostStoreCause::kRetraction).snapshot_fallback == 0u);
        for (const CacheKey& key : {z, x, y, w, y_checkpoint}) {
            {
                INFO(key.content_hash << " " << key.group_id);
                CHECK_FALSE(coordinator.Host().ContainsHostCachedBlock(key));
            }
        }
        CHECK(coordinator.Host().ContainsHostCachedBlock(x_checkpoint));
        CHECK(coordinator.Evictor().HostEvictions().lru.blocks == (write_back_evictions ? 4u : 5u));
        CHECK(coordinator.Evictor().HostEvictions().dead_entry.blocks == (write_back_evictions ? 1u : 0u));
        coordinator.Free(tables);
    }
}

// The pinned Full entry stays; both policies place Full beside it and reserve
// the two empty parents for the State rows.
TEST_CASE("ImageSegmentsThenBlocksTest.BothPoliciesPlaceABoundaryWithPinnedHistory") {
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = 2},
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    for (const bool write_back_evictions : {false, true}) {
        INFO(write_back_evictions);
        BlockPool pool(8, {2, 1, 1});
        BlockPool host_pool(3, {2, 1, 1});
        BlockPool snapshot_pool(2, {2, 1, 1});
        CacheCoordinator coordinator = MakeCoordinator(
            specs, 2, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, &snapshot_pool,
            /*stream_device_cache_to_host=*/false, write_back_evictions, /*checkpoint_retention_requests=*/0);
        // Outlives the transfer manager, whose snapshot store holds a slot.
        SnapshotSlotAllocator blob_slots(1);
        TierTransferManager transfers(coordinator);
        const std::vector<std::string> cached = ContentHashes({{91, 92}, {93, 94}, {95, 96}});
        const CacheKey x = Key(cached[0], 0);
        const CacheKey v = Key(cached[1], 1);
        const CacheKey w_checkpoint = Key(cached[2], 1);
        const CacheKey w = Key(cached[2], 0);
        CacheBlockRef pinned;
        for (const CacheKey& key : {x, v, w_checkpoint, w}) {
            CacheBlockRef block = host_pool.AcquireBlock(key.group_id);
            coordinator.Host().CacheHostBlock(block, key, std::nullopt);
            if (key == x) {
                pinned = std::move(block);
            }
        }
        REQUIRE(host_pool.NumEmptyLcmBlocks() == 0);
        {
            INFO("w beside x");
            REQUIRE(host_pool.NumFreeSlots(0) == 0);
        }
        std::vector<BlockTable> tables(3);
        REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/2));
        CacheCompletedBlocksForTest(
            coordinator, tables, ContentHashes({{1, 2}}), CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
            /*first_new_prefix_page=*/0, /*num_computed_tokens=*/2, CacheBoundaryKind::kEndpoint,
            /*stream_completed_to_host=*/false, /*publish_state=*/true);

        TierTransferManager::RetractionImageSplit split =
            transfers.SplitRetractionImage(tables, /*num_tokens=*/2, coordinator.PublishedDataSlots(tables, 2));
        REQUIRE(split.group_ids == (std::vector<std::uint32_t>{0, 1, 2}));
        REQUIRE(split.num_host_boundaries == 1u);
        REQUIRE_FALSE(split.shortfall.has_value());
        const std::optional<TierTransferManager::RetractionStores> stores = transfers.StartRetractionStores(
            "image", /*request_pool_index=*/1, std::make_shared<SnapshotSlotIndex>(blob_slots.Allocate()), tables,
            /*num_tokens=*/2, std::move(split));
        REQUIRE(stores.has_value());
        REQUIRE(stores->host_store.has_value());
        CHECK(stores->host_store->transfers.size() == 3u);
        CHECK(transfers.WriteBackStatsFor(HostStoreCause::kRetraction).snapshot_fallback == 0u);
        for (const CacheKey& key : {v, w_checkpoint, w}) {
            {
                INFO(key.content_hash << " " << key.group_id);
                CHECK_FALSE(coordinator.Host().ContainsHostCachedBlock(key));
            }
        }
        CHECK(coordinator.Host().ContainsHostCachedBlock(x));
        CHECK(coordinator.Evictor().HostEvictions().dead_entry.blocks == (write_back_evictions ? 3u : 0u));
        CHECK(coordinator.Evictor().HostEvictions().lru.blocks == (write_back_evictions ? 0u : 3u));
        coordinator.Free(tables);
    }
}

// An earlier image page uses an existing hole; the remaining page and its
// State rows still fit without evicting either pinned Full entry.
TEST_CASE("ImageSegmentsThenBlocksTest.BothPoliciesPlaceMultipleBoundariesWithPinnedHistory") {
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = 2},
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    for (const bool write_back_evictions : {false, true}) {
        INFO(write_back_evictions);
        BlockPool pool(8, {2, 1, 1});
        BlockPool host_pool(4, {2, 1, 1});
        BlockPool snapshot_pool(2, {2, 1, 1});
        CacheCoordinator coordinator = MakeCoordinator(
            specs, 2, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, &snapshot_pool,
            /*stream_device_cache_to_host=*/false, write_back_evictions, /*checkpoint_retention_requests=*/0);
        // Outlives the transfer manager, whose snapshot store holds a slot.
        SnapshotSlotAllocator blob_slots(1);
        TierTransferManager transfers(coordinator);
        const std::vector<std::string> cached = ContentHashes({{91, 92}, {93, 94}, {95, 96}, {97, 98}});
        const CacheKey x = Key(cached[0], 0);
        const CacheKey v = Key(cached[1], 1);
        const CacheKey w_checkpoint = Key(cached[2], 1);
        const CacheKey w = Key(cached[2], 0);
        const CacheKey y = Key(cached[3], 0);
        std::vector<CacheBlockRef> pinned;
        for (const CacheKey& key : {x, v, w_checkpoint, w, y}) {
            CacheBlockRef block = host_pool.AcquireBlock(key.group_id);
            coordinator.Host().CacheHostBlock(block, key, std::nullopt);
            if (key == x || key == y) {
                pinned.push_back(std::move(block));
            }
        }
        REQUIRE(host_pool.NumEmptyLcmBlocks() == 0);
        {
            INFO("beside y");
            REQUIRE(host_pool.NumFreeSlots(0) == 1);
        }
        std::vector<BlockTable> tables(3);
        REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/4));
        CacheCompletedBlocksForTest(coordinator, tables, ContentHashes({{1, 2}, {3, 4}}),
                                    CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                    /*first_new_prefix_page=*/0, /*num_computed_tokens=*/4,
                                    CacheBoundaryKind::kEndpoint,
                                    /*stream_completed_to_host=*/false, /*publish_state=*/true);

        TierTransferManager::RetractionImageSplit split =
            transfers.SplitRetractionImage(tables, /*num_tokens=*/4, coordinator.PublishedDataSlots(tables, 4));
        REQUIRE(split.group_ids == (std::vector<std::uint32_t>{0, 0, 1, 2}));
        REQUIRE(split.num_host_boundaries == 2u);
        REQUIRE_FALSE(split.shortfall.has_value());
        const std::optional<TierTransferManager::RetractionStores> stores = transfers.StartRetractionStores(
            "image", /*request_pool_index=*/1, std::make_shared<SnapshotSlotIndex>(blob_slots.Allocate()), tables,
            /*num_tokens=*/4, std::move(split));
        REQUIRE(stores.has_value());
        REQUIRE(stores->host_store.has_value());
        CHECK(stores->host_store->transfers.size() == 4u);
        CHECK(transfers.WriteBackStatsFor(HostStoreCause::kRetraction).snapshot_fallback == 0u);
        for (const CacheKey& key : {v, w_checkpoint, w}) {
            {
                INFO(key.content_hash << " " << key.group_id);
                CHECK_FALSE(coordinator.Host().ContainsHostCachedBlock(key));
            }
        }
        CHECK(coordinator.Host().ContainsHostCachedBlock(x));
        CHECK(coordinator.Host().ContainsHostCachedBlock(y));
        CHECK(coordinator.Evictor().HostEvictions().dead_entry.blocks == (write_back_evictions ? 3u : 0u));
        CHECK(coordinator.Evictor().HostEvictions().lru.blocks == (write_back_evictions ? 0u : 3u));
        coordinator.Free(tables);
    }
}

// Under KV parallelism the leg's Host blocks lie in their Device blocks'
// buckets, placed by segments or by the fallback, as the split predicts. The
// write-back transaction's K3 fixture, its Full group dealt over the
// parameter's shards, with a snapshot pool. Two finished sessions, X and Y,
// three pages and a tail each, stay on the Device and are copied to the Host,
// which has no other room; a reader holds Y's tail checkpoint. An image's
// pages, one per bucket, need a Host block each. Its first leg takes only
// X's Host State copies. The second selects X's remaining history separately;
// the third uses Y's oldest KV entry of each bucket. Every leg must preserve
// its Device source buckets as the available victims change.
class ShardedImageWriteBackTest : public WriteBackTransactionTest, public scheduler_test::Parameter<std::int32_t> {
protected:
    ShardedImageWriteBackTest()
        : WriteBackTransactionTest(/*full_shard_count=*/GetParam(), /*num_snapshot_pages=*/32) {}
};

const auto kShardedImageWriteBackTestCases =
    scheduler_test::NumberedCases<ShardedImageWriteBackTest::ParamType>(std::array{2, 4});

PARAMETERIZED_TEST_CASE(ShardedImageWriteBackTest, AnImagesHostBlocksKeepTheirDeviceBlocksBuckets, "KvShards") {
    const std::int32_t shards = GetParam();
    std::vector<BlockTable> tables(4);
    const TailPublication x_tail = *PublishFinal(tables, MakeTokens(14));
    const std::vector<CacheKey> x = KeysOf(hashes_, x_tail);
    coordinator_.Free(tables);
    const TailPublication y_tail = *PublishFinal(tables, MakeTokens(14, 100));
    const std::vector<CacheKey> y = KeysOf(hashes_, y_tail);
    coordinator_.Free(tables);
    for (const std::vector<CacheKey>& session : {x, y}) {
        for (const CacheKey& key : session) {
            StoreOnHost(key);
        }
    }
    const CacheBlockRef reader = coordinator_.Store().AcquireHostCachedBlock(Key(y_tail.hash.ToString(), 1));
    REQUIRE(static_cast<bool>(reader));

    for (std::int32_t image_index = 0; image_index < 3; ++image_index) {
        INFO(image_index);
        HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
        std::vector<BlockTable> image(4);
        REQUIRE(AdmitForTest(coordinator_, image, shards * kP));
        std::vector<std::vector<std::int32_t>> image_tokens;
        for (std::int32_t page = 0; page < shards; ++page) {
            image_tokens.push_back(MakeTokens(kP, 900 + 50 * image_index + kP * page));
        }
        const std::vector<std::string> image_pages = ContentHashes(image_tokens);
        CacheCompletedBlocksForTest(coordinator_, image, image_pages,
                                    CacheCoordinatorTestAccess::NextAccessEpoch(coordinator_),
                                    /*first_new_prefix_page=*/0, /*num_computed_tokens=*/shards * kP,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                    /*publish_state=*/false);
        TierTransferManager::RetractionImageSplit split =
            transfers_.SplitRetractionImage(image, shards * kP, coordinator_.PublishedDataSlots(image, shards * kP));
        std::vector<std::int32_t> image_buckets;
        for (const CacheBlockRef& block : image[0].Blocks()) {
            image_buckets.push_back(coordinator_.Allocator(0).BucketOf(block->Location()));
        }
        REQUIRE(split.buckets == image_buckets);
        {
            INFO("a page per bucket");
            REQUIRE(std::set<std::int32_t>(image_buckets.begin(), image_buckets.end()).size() ==
                    static_cast<std::size_t>(shards));
        }
        REQUIRE(split.num_host_boundaries == static_cast<std::size_t>(shards));
        REQUIRE_FALSE(split.shortfall.has_value());
        const std::optional<TierTransferManager::RetractionStores> stores = transfers_.StartRetractionStores(
            "image", /*request_pool_index=*/1, std::make_shared<SnapshotSlotIndex>(blob_slots_.Allocate()), image,
            shards * kP, std::move(split));
        REQUIRE(stores.has_value());
        REQUIRE(stores->host_store.has_value());
        const std::vector<CacheTransfer>& copies = stores->host_store->transfers;
        REQUIRE(copies.size() == static_cast<std::size_t>(shards));
        for (std::size_t page = 0; page < copies.size(); ++page) {
            CHECK(copies[page].content_hash == image_pages[page]);
            // A page's bucket is (page id - 1) % shard_count (BucketOf).
            {
                INFO("page " << page);
                CHECK((copies[page].source_page - 1) % shards == (copies[page].destination_page - 1) % shards);
            }
        }
        transfers_.CompleteSnapshotStore(stores->snapshot_store.op_id);
        coordinator_.Free(image);
        CHECK(transfers_.WriteBackStatsFor(HostStoreCause::kRetraction).snapshot_fallback == 0u);
        {
            INFO("X's State leaves before its history");
            CHECK(coordinator_.Evictor().HostEvictions().duplicate.blocks == (image_index == 0 ? 3u : 7u));
        }
        CHECK(coordinator_.Evictor().HostEvictions().lru.blocks +
                  coordinator_.Evictor().HostEvictions().duplicate_kv.blocks ==
              (image_index == 2 ? static_cast<std::uint64_t>(shards) : 0u));
        CHECK(HostEntries(x) == (image_index == 0 ? 4 : 0));
        for (const auto& key : x) {
            CHECK(coordinator_.Host().ContainsHostCachedBlock(key) == (image_index == 0 && key.group_id == 0));
        }
        // Y's KV entries come first, one per slot of one parent: the first
        // `shards` are the oldest of each bucket.
        for (std::size_t i = 0; i < y.size(); ++i) {
            {
                INFO("Y's entry " << i);
                CHECK(coordinator_.Host().ContainsHostCachedBlock(y[i]) ==
                      (image_index != 2 || i >= static_cast<std::size_t>(shards)));
            }
        }
    }
}

// ASegmentPublishesOnlyAtItsLastAck's two ops: Y's segment borrows X's four
// pages from X's op and copies its tail and checkpoints in an op of its own,
// so it waits for both, in either ACK order. Between the two ACKs a request
// over Y's prompt is retracted. Y's own keys are then landed but unpublished,
// or on Y's op still out; an image borrows only from a store whose ACK
// publishes, so it copies them once more, and X's pages too while X's op is
// out. The segment publishes at its last ACK; the image's ACK merges each
// copy into the entry the segment published (the index redirects the
// publication), and the image follows it. One Host entry per key; once the
// image is let go nothing is pinned or in flight, and the extra copies' Host
// blocks are free again.
TEST_CASE_METHOD(scheduler_test::Prepared<ImageWriteBackTransactionTest>,
                 "ImageWriteBackTransactionTest.AnImageBetweenASegmentsTwoAcksCopiesItsKeysAgain") {
    for (const bool own_op_first : {true, false}) {
        INFO(own_op_first);
        std::vector<BlockTable> tables(4);
        const TailPublication x_tail = *PublishFinal(tables, MakeTokens(18));
        const std::vector<CacheKey> x = KeysOf(hashes_, x_tail);
        coordinator_.Free(tables);
        const std::optional<WriteBackOperation> x_op = EvictOldestAndDrain();
        REQUIRE(x_op.has_value());
        std::vector<std::int32_t> y_tokens = MakeTokens(18);
        y_tokens[16] = 9000;
        const TailPublication y_tail = *PublishFinal(tables, y_tokens);
        coordinator_.Free(tables);
        const std::vector<CacheKey> y_own = KeysOf({}, y_tail);
        const std::optional<WriteBackOperation> y_op = EvictOldestAndDrain();
        REQUIRE(y_op.has_value());
        REQUIRE(y_op->transfers.size() == 4u);
        CHECK((transfers_.CompleteWriteBack(own_op_first ? y_op->op_id : x_op->op_id).size()) ==
              (own_op_first ? 0u : 8u));
        CHECK(HostEntries(y_own) == 0);
        const std::int32_t empty_parents = host_pool_.NumEmptyLcmBlocks();
        const std::int32_t free_kv_slots = host_pool_.NumFreeSlots(0);

        std::vector<BlockTable> image(4);
        PublishFinal(image, y_tokens);
        TierTransferManager::RetractionImageSplit split =
            transfers_.SplitRetractionImage(image, 18, coordinator_.PublishedDataSlots(image, 18));
        {
            INFO("nothing borrowed");
            CHECK(split.host_slot_stores.empty());
        }
        REQUIRE(split.slots.size() == (own_op_first ? 8u : 4u));
        REQUIRE_FALSE(split.shortfall.has_value());
        std::optional<TierTransferManager::RetractionStores> stores = transfers_.StartRetractionStores(
            "image", /*request_pool_index=*/1, std::make_shared<SnapshotSlotIndex>(blob_slots_.Allocate()), image, 18,
            std::move(split));
        REQUIRE(stores.has_value());
        REQUIRE(stores->host_store.has_value());
        coordinator_.Free(image);

        CHECK((transfers_.CompleteWriteBack(own_op_first ? x_op->op_id : y_op->op_id).size()) ==
              (own_op_first ? 8u + 8u : 8u));
        CHECK(HostEntries(x) == 8);
        CHECK(HostEntries(y_own) == 4);
        CHECK(stores->host_store->transfers.size() == (own_op_first ? 8u : 4u));
        stores->image.FollowPublished(transfers_.CompleteWriteBack(stores->host_store->op_id));
        for (const ImageTable& table : stores->image.tables) {
            for (const ImageSlot& slot : table.slots) {
                if (slot.InHostCache()) {
                    CHECK(slot.block == coordinator_.Store().AcquireHostCachedBlock(slot.key));
                }
            }
        }
        transfers_.CompleteSnapshotStore(stores->snapshot_store.op_id);
        stores.reset();
        CHECK(coordinator_.Host().NumPinnedHostCachedBlocks() == 0);
        CHECK_FALSE(transfers_.HasAnyInFlight());
        CHECK(host_pool_.NumEmptyLcmBlocks() == empty_parents);
        CHECK(host_pool_.NumFreeSlots(0) == free_kv_slots);
        CHECK(coordinator_.Host().NumHostCachedBlocks() == 8 + 4);
        CHECK(transfers_.WriteBackStatsFor(HostStoreCause::kEviction).cancelled == 0u);
        REQUIRE(coordinator_.ClearCache());
    }
}

// Restore-only plans: a plan's one piece of work is a restore, which takes no
// forward, so nothing in the plan waits for its write-back, and the ACK may
// come any number of plans later. Five retracted requests' images, in the
// snapshot pool, are restored in five plans; each restore finds three Device
// parents spare and evicts the oldest of five finished sessions for the rest,
// recording it as one segment; every plan drains and collects as the scheduler
// does, and each op's ACK arrives one to five plans after its drain, out of
// order, while later plans run. Until its ACK a session's stores alone hold
// its tree nodes (PendingHostStores): neither tier holds it, and the
// collection leaves it. Each ACK publishes its segment once, whole; a repeated
// one publishes nothing. Once every ACK is in, the Host holds the five
// sessions, no entry is pinned, nothing is in flight, and the cache clears.
TEST_CASE_METHOD(scheduler_test::Prepared<ImageWriteBackTransactionTest>,
                 "ImageWriteBackTransactionTest.RestoreOnlyPlansPublishEachSegmentOnceAtItsLateAck") {
    std::vector<RetractionImage> images;
    for (std::int32_t request = 0; request < 5; ++request) {
        std::vector<BlockTable> tables(4);
        REQUIRE(AdmitForTest(coordinator_, tables, kP));
        std::optional<CacheCoordinator::ImageTaken> image = coordinator_.TakeImage(tables, kP, NoHostSlots(4));
        REQUIRE(image.has_value());
        image->store_pairs.clear();
        coordinator_.Free(tables);
        images.push_back(std::move(image->image));
    }
    std::vector<std::vector<CacheKey>> sessions;
    for (std::int32_t session = 0; session < 5; ++session) {
        std::vector<BlockTable> tables(4);
        const TailPublication tail = *PublishFinal(tables, MakeTokens(18, 100 * (session + 1)));
        sessions.push_back(KeysOf(hashes_, tail));
        coordinator_.Free(tables);
    }
    // Before which plan each restore's write-back is acknowledged: one to five
    // plans after the restore's own.
    const std::array<std::int32_t, 5> ack_plan{0 + 3, 1 + 1, 2 + 5, 3 + 2, 4 + 4};
    std::vector<WriteBackOperation> ops;
    for (std::int32_t plan = 0; plan <= 8; ++plan) {
        INFO(plan);
        std::vector<BlockTable> restored(4);
        for (std::size_t session = 0; session < ops.size(); ++session) {
            if (ack_plan[session] == plan) {
                {
                    INFO("session " << session);
                    CHECK(transfers_.CompleteWriteBack(ops[session].op_id).size() == 8u);
                }
                {
                    INFO("session " << session);
                    CHECK(transfers_.CompleteWriteBack(ops[session].op_id).empty());
                }
            }
        }
        if (plan < 5) {
            HoldFreeCapacity(pool_, /*spare_parents=*/3);
            REQUIRE(RestoreDemands(coordinator_, images[static_cast<std::size_t>(plan)], restored,
                                   {GroupDemand{.extent = DenseGrowth{0}, .reserve_tokens = 1},
                                    GroupDemand{.extent = StateStep{StateStep::Kind::kKeep}},
                                    GroupDemand{.extent = StateStep{StateStep::Kind::kKeep}},
                                    GroupDemand{.extent = StateStep{StateStep::Kind::kKeep}}},
                                   /*access_epoch=*/1));
        }
        std::optional<WriteBackOperation> op = transfers_.StartEvictionStores();
        REQUIRE(op.has_value() == (plan < 5));
        if (op) {
            CHECK(op->transfers.size() == 8u);
            ops.push_back(std::move(*op));
        }
        coordinator_.CollectDeadEntries();
        for (std::size_t session = 0; session < ops.size(); ++session) {
            const bool landed = ack_plan[session] <= plan;
            for (const CacheKey& key : sessions[session]) {
                const Node* node = Tree().Find(key.content_hash);
                {
                    INFO("session " << session);
                    REQUIRE(node != nullptr);
                }
                {
                    INFO("session " << session);
                    CHECK((node->PendingHostStores() > 0) == !landed);
                }
                {
                    INFO("session " << session);
                    CHECK_FALSE(node->OnDevice());
                }
                {
                    INFO("session " << session);
                    CHECK(coordinator_.Host().ContainsHostCachedBlock(key) == landed);
                }
            }
        }
        coordinator_.Free(restored);
    }
    CHECK(coordinator_.DeviceEvictions().restore.blocks == 5u * 8u);
    CHECK(coordinator_.Host().NumHostCachedBlocks() == 5 * 8);
    CHECK(coordinator_.Host().NumPinnedHostCachedBlocks() == 0);
    CHECK_FALSE(transfers_.HasAnyInFlight());
    CHECK(coordinator_.ClearCache());
}

TEST_CASE("RetractionImageTest.TwoRoundRestoreReportsRoundTwoShortfallWhenNoClaimsStillUnfit") {
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = 2},
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
    };
    BlockPool pool(12, {2, 1});
    BlockPool host_pool(16, {2, 1});
    BlockPool snapshot_pool(4, {2, 1});
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 2, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, &snapshot_pool,
                        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    LoneRequestAdmission lone{coordinator};
    const std::vector<std::string> hashes = ContentHashes({{1, 2}, {3, 4}, {5, 6}, {7, 8}, {9, 10}, {11, 12}});

    std::vector<BlockTable> victim(2);
    REQUIRE(AdmitForTest(coordinator, victim, /*num_tokens=*/13));
    CacheFullBlocksForTest(coordinator, victim, hashes);
    std::vector<std::vector<ImageSlot>> host_slots = coordinator.PublishedDataSlots(victim, /*num_tokens=*/13);
    for (std::vector<ImageSlot>& slots : host_slots) {
        for (ImageSlot& slot : slots) {
            CacheBlockRef host_block = coordinator.Host().AcquireHostBlock(slot.key.group_id, /*bucket=*/0);
            coordinator.Host().CacheHostBlock(host_block, slot.key, std::nullopt);
            slot.block = std::move(host_block);
        }
    }
    auto image = coordinator.TakeImage(victim, /*num_tokens=*/13, host_slots);
    REQUIRE(image);
    image->store_pairs.clear();
    host_slots.clear();
    coordinator.Free(victim);
    REQUIRE(coordinator.ClearDeviceCache());

    // Scatter the six claimable group-0 pages across six separate parents beside cached entries.
    std::vector<CacheBlockRef> holes;
    for (std::int32_t k = 0; k < 6; ++k) {
        std::vector<CacheBlockRef> pair = pool.AcquireBlocks(0, 2);
        REQUIRE(pair.size() == 2u);
        coordinator.GroupPrefixIndex(0).Register(pool, pair[0], Key("other-" + std::to_string(k), 0),
                                                 CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                                 /*logical_block_index=*/-1, CacheBoundaryKind::kChunk,
                                                 /*newly_cached=*/nullptr, /*session=*/nullptr);
        holes.push_back(std::move(pair[1]));
    }
    holes.clear();
    std::vector<BlockTable> later(2);
    REQUIRE(AdmitForTest(coordinator, later, /*num_tokens=*/12));
    CacheFullBlocksForTest(coordinator, later, hashes);
    coordinator.Free(later);
    REQUIRE(pool.NumEmptyLcmBlocks() == 0);

    // Pin two cached group-1 parents so both round 1 (claiming: 13 parents) and
    // round 2 (no claims: 11 parents > 10 unpinned) fail.
    std::vector<CacheBlockRef> extra_pins;
    extra_pins.push_back(coordinator.GroupPrefixIndex(1).Find(pool, Key(hashes[0], 1)));
    extra_pins.push_back(coordinator.GroupPrefixIndex(1).Find(pool, Key(hashes[1], 1)));
    REQUIRE(extra_pins[0]);
    REQUIRE(extra_pins[1]);

    std::vector<BlockTable> restored(2);
    std::vector<GroupDemand> demands{
        GroupDemand{.table = &restored[0], .extent = DenseGrowth{0}, .reserve_tokens = 1},
        GroupDemand{.table = &restored[1], .extent = DenseGrowth{0}, .reserve_tokens = 1},
    };
    const std::uint64_t epoch = CacheCoordinatorTestAccess::NextAccessEpoch(coordinator);

    const AdmissionOutcome both_rounds_fail =
        coordinator.RestoreWithoutClaimsIfUnfit(image->image, demands, /*copy_in_point=*/std::nullopt, epoch);
    const auto* round2_shortfall = std::get_if<AdmissionShortfall>(&both_rounds_fail);
    REQUIRE(round2_shortfall != nullptr);
    CHECK(*round2_shortfall == (AdmissionShortfall{.shared = true, .l1_mapped_host = false}));
    CHECK(restored[0].NumBlocks() == 0);
    CHECK(restored[1].NumBlocks() == 0);
    CHECK(coordinator.DeviceEvictions().restore.blocks == 0u);

    // Releasing the extra pins keeps round 1 unfit (13 > 12) while round 2 fits (11 <= 12).
    extra_pins.clear();
    const AdmissionOutcome single_round =
        coordinator.Restore(image->image, demands, /*copy_in_point=*/std::nullopt, epoch);
    const auto* round1_shortfall = std::get_if<AdmissionShortfall>(&single_round);
    REQUIRE(round1_shortfall != nullptr);
    CHECK(*round1_shortfall == (AdmissionShortfall{.shared = true, .l1_mapped_host = false}));

    const AdmissionOutcome second_round_fits =
        lone.Restore(image->image, demands, /*copy_in_point=*/std::nullopt, epoch);
    const auto* result = std::get_if<AdmissionResult>(&second_round_fits);
    REQUIRE(result != nullptr);
    CHECK(result->load_pairs.size() == 12u);
    coordinator.Free(restored);
}

}  // namespace tokenspeed::test
