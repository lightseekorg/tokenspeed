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

#include "scheduler_test.h"

#include <algorithm>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "cache/allocator/group_allocator.h"
#include "cache/core/block_pool.h"
#include "cache/core/cache_types.h"
#include "cache/prefix/prefix_hasher.h"
#include "prefix_test_group.h"

namespace tokenspeed::test {
namespace {

std::vector<std::int32_t> BlockIds(const std::vector<CacheBlockRef>& refs) {
    std::vector<std::int32_t> ids;
    ids.reserve(refs.size());
    for (const CacheBlockRef& ref : refs) {
        ids.push_back(ref ? ref->Location().lcm_block_id : 0);
    }
    return ids;
}

using token_span = std::span<const std::int32_t>;

CacheKey RealKey(const std::vector<std::int32_t>& tokens, std::uint32_t group_id) {
    std::vector<token_span> pages = {token_span(tokens.data(), tokens.size())};
    std::vector<std::string> hashes = ComputePrefixHashes(pages, "");
    return CacheKey{.group_id = group_id, .content_hash = ContentHash{std::move(hashes.front())}};
}

// Cache then free, so the page is prefix-hittable via MatchPrefix.
std::int32_t CacheOnePage(SwaManager& manager, BlockPool& pool, const CacheKey& key) {
    CacheBlockRef got = pool.AcquireBlock(manager.Id());
    const std::int32_t id = got->Location().lcm_block_id;
    manager.RegisterCachedBlock(pool, got, key);
    got.reset();
    return id;
}

TEST_CASE("SwaManagerTest.ConstructsWithWindow") {
    BlockPool pool(8, {1});
    SwaManager mgr(/*block_granularity=*/4, /*sliding_window=*/10);
    BlockTable table;
    CHECK(table.NumBlocks() == 0);
}

TEST_CASE("SwaManagerTest.MatchAllMissReturnsEmpty") {
    BlockPool pool(8, {1});
    SwaManager mgr(4, 10);
    std::vector<CacheKey> hashes = {RealKey({1, 2, 3, 4}, 0), RealKey({5, 6, 7, 8}, 0)};
    PrefixMatch m = mgr.Match(pool, hashes, 0, static_cast<std::int32_t>(hashes.size()));
    CHECK(m.NumHitBlocks() == 0);
    CHECK(m.blocks.empty());
    CHECK(pool.NumEmptyLcmBlocks() == 8);  // no hit, so nothing pinned
}

TEST_CASE("SwaManagerTest.MatchStopsAfterContiguousNeededFromRight") {
    // block_granularity 4, window 10 -> pages_needed = ceil(9/4) = 3.
    BlockPool pool(16, {1});
    SwaManager mgr(4, 10);
    CacheKey h0 = RealKey({0, 0, 0, 0}, 0);
    CacheKey h1 = RealKey({1, 1, 1, 1}, 0);
    CacheKey h2 = RealKey({2, 2, 2, 2}, 0);
    CacheKey h3 = RealKey({3, 3, 3, 3}, 0);
    CacheKey h4 = RealKey({4, 4, 4, 4}, 0);
    const std::int32_t b1 = CacheOnePage(mgr, pool, h1);
    const std::int32_t b2 = CacheOnePage(mgr, pool, h2);
    const std::int32_t b3 = CacheOnePage(mgr, pool, h3);

    std::vector<CacheKey> keys{h0, h1, h2, h3, h4};
    PrefixMatch m = mgr.Match(pool, keys, 0, 5);
    // Right->left: h4 miss; h3,h2,h1 hit -> run reaches 3, stop. run_end = 3.
    // Keep [0..3] -> [NULL, b1, b2, b3], so NumHitBlocks() is 3.
    REQUIRE(m.blocks.size() == 4u);
    CHECK_FALSE(m.blocks[0]);
    CHECK(m.blocks[1]->Location().lcm_block_id == b1);
    CHECK(m.blocks[2]->Location().lcm_block_id == b2);
    CHECK(m.blocks[3]->Location().lcm_block_id == b3);
    CHECK(m.NumHitBlocks() == 3);
}

TEST_CASE("SwaManagerTest.BoundedMatchEnforcesRunAgainstBoundedEnd") {
    // Tail 3-run {2,3,4}. Bounded to 4 the run {2,3} < pages_needed 3 with
    // holes at 0,1 -> the bounded overload re-scans and returns empty.
    BlockPool pool(16, {1});
    SwaManager mgr(4, 10);
    CacheKey h0 = RealKey({0, 0, 0, 0}, 0);
    CacheKey h1 = RealKey({1, 1, 1, 1}, 0);
    CacheKey h2 = RealKey({2, 2, 2, 2}, 0);
    CacheKey h3 = RealKey({3, 3, 3, 3}, 0);
    CacheKey h4 = RealKey({4, 4, 4, 4}, 0);
    CacheOnePage(mgr, pool, h2);
    CacheOnePage(mgr, pool, h3);
    CacheOnePage(mgr, pool, h4);
    std::vector<CacheKey> hashes{h0, h1, h2, h3, h4};

    PrefixMatch unbounded = mgr.Match(pool, hashes, 0, /*end_block=*/5);
    CHECK(unbounded.blocks.size() == 5u);
    CHECK(unbounded.NumHitBlocks() == 3);

    PrefixMatch bounded = mgr.Match(pool, hashes, 0, /*end_block=*/4);
    CHECK(bounded.blocks.empty());
    CHECK(bounded.NumHitBlocks() == 0);
}

TEST_CASE("SwaManagerTest.MatchTrimsTailAfterWindow") {
    // pages_needed = ceil((4-1)/4) = 1 -> any single hit (from the right) suffices.
    BlockPool pool(16, {1});
    SwaManager mgr(4, 4);
    CacheKey h0 = RealKey({0, 0, 0, 0}, 0);
    CacheKey h1 = RealKey({1, 1, 1, 1}, 0);
    CacheKey h2 = RealKey({2, 2, 2, 2}, 0);
    const std::int32_t b0 = CacheOnePage(mgr, pool, h0);
    const std::int32_t b2 = CacheOnePage(mgr, pool, h2);  // h1 left uncached

    // Right->left: h2 hits, run 1 >= pages_needed -> keep [0..2].
    std::vector<CacheKey> keys{h0, h1, h2};
    PrefixMatch m = mgr.Match(pool, keys, 0, 3);
    REQUIRE(m.blocks.size() == 3u);
    CHECK_FALSE(m.blocks[0]);
    CHECK_FALSE(m.blocks[1]);
    CHECK(m.blocks[2]->Location().lcm_block_id == b2);
    CHECK(m.NumHitBlocks() == 1);
    (void)b0;
}

TEST_CASE("SwaManagerTest.MatchAcceptsRunShorterThanContiguousNeeded") {
    // window 10 -> pages_needed 3, but prompt is only 2 pages, both cached.
    BlockPool pool(16, {1});
    SwaManager mgr(4, 10);
    CacheKey h0 = RealKey({0, 0, 0, 0}, 0);
    CacheKey h1 = RealKey({1, 1, 1, 1}, 0);
    const std::int32_t b0 = CacheOnePage(mgr, pool, h0);
    const std::int32_t b1 = CacheOnePage(mgr, pool, h1);

    // Run reaches the left end at 2 < 3; run > 0 -> accept, keep [b0, b1].
    std::vector<CacheKey> keys{h0, h1};
    PrefixMatch m = mgr.Match(pool, keys, 0, 2);
    REQUIRE(m.blocks.size() == 2u);
    CHECK(m.blocks[0]->Location().lcm_block_id == b0);
    CHECK(m.blocks[1]->Location().lcm_block_id == b1);
    CHECK(m.NumHitBlocks() == 2);
}

TEST_CASE("SwaManagerTest.MatchRequiresContiguityNotAnyHit") {
    // h2 miss splits runs {h3,h4} and {h0,h1}; neither reaches 3, so the
    // surviving run is the LEFT one: keep [0..1] = [b0, b1].
    BlockPool pool(16, {1});
    SwaManager mgr(4, 10);
    CacheKey h0 = RealKey({0, 0, 0, 0}, 0);
    CacheKey h1 = RealKey({1, 1, 1, 1}, 0);
    CacheKey h2 = RealKey({2, 2, 2, 2}, 0);
    CacheKey h3 = RealKey({3, 3, 3, 3}, 0);
    CacheKey h4 = RealKey({4, 4, 4, 4}, 0);
    const std::int32_t b0 = CacheOnePage(mgr, pool, h0);
    const std::int32_t b1 = CacheOnePage(mgr, pool, h1);
    CacheOnePage(mgr, pool, h3);
    CacheOnePage(mgr, pool, h4);  // h2 left uncached

    std::vector<CacheKey> keys{h0, h1, h2, h3, h4};
    PrefixMatch m = mgr.Match(pool, keys, 0, 5);
    REQUIRE(m.blocks.size() == 2u);
    CHECK(m.blocks[0]->Location().lcm_block_id == b0);
    CHECK(m.blocks[1]->Location().lcm_block_id == b1);
    CHECK(m.NumHitBlocks() == 2);
}

TEST_CASE("SwaManagerTest.SpeculativeHitsDoNotRefreshAccessEpoch") {
    BlockPool pool(7, {1});
    SwaManager mgr(4, 10);  // pages_needed = 3
    CacheKey h0 = RealKey({0, 0, 0, 0}, 0);
    CacheKey h1 = RealKey({1, 1, 1, 1}, 0);
    CacheKey h2 = RealKey({2, 2, 2, 2}, 0);
    CacheKey h3 = RealKey({3, 3, 3, 3}, 0);
    CacheKey h4 = RealKey({4, 4, 4, 4}, 0);
    const std::int32_t b0 = CacheOnePage(mgr, pool, h0);
    const std::int32_t b1 = CacheOnePage(mgr, pool, h1);
    const std::int32_t b3 = CacheOnePage(mgr, pool, h3);
    CacheOnePage(mgr, pool, h4);
    const CacheBlockLocation speculative_location{.lcm_block_id = b3, .slot_index = 0};
    const std::optional<PrefixCacheIndex::CachedBlockMetadata> before =
        mgr.CachedBlockMetadataFor(pool, speculative_location);
    REQUIRE(before);

    std::vector<CacheKey> keys{h0, h1, h2, h3, h4};
    PrefixMatch match = mgr.Match(pool, keys, 0, 5);
    REQUIRE(BlockIds(match.blocks) == (std::vector<std::int32_t>{b0, b1}));

    const std::optional<PrefixCacheIndex::CachedBlockMetadata> after =
        mgr.CachedBlockMetadataFor(pool, speculative_location);
    REQUIRE(after);
    CHECK(after->eviction.last_access_epoch == before->eviction.last_access_epoch);
}

// Pins the device-tier W=1 semantic: no lookback means every boundary is resumable,
// so the match covers the full bounded range with holes and claims no real page.
TEST_CASE("SwaManagerTest.MatchWindowOneCoversAllAsHoles") {
    BlockPool pool(8, {1});
    SwaManager mgr(4, /*sliding_window=*/1);  // pages_needed = 0
    CacheKey h0 = RealKey({0, 0, 0, 0}, 0);
    CacheOnePage(mgr, pool, h0);  // a real cached page must NOT shrink or anchor the match

    std::vector<CacheKey> keys{h0, CacheKey{.content_hash = ContentHash{"k1"}},
                               CacheKey{.content_hash = ContentHash{"k2"}}};
    PrefixMatch m = mgr.Match(pool, keys, 0, 3);
    CHECK(BlockIds(m.blocks) == (std::vector<std::int32_t>{0, 0, 0}));
    CHECK(m.NumHitBlocks() == 0);
}

TEST_CASE("SwaManagerTest.MatchPinsUntilResultDies") {
    BlockPool pool(8, {1});
    SwaManager mgr(4, 4);
    CacheKey h0 = RealKey({0, 0, 0, 0}, 0);
    CacheOnePage(mgr, pool, h0);
    CHECK(pool.NumEmptyLcmBlocks() == 7);

    std::vector<CacheKey> keys{h0};
    PrefixMatch m = mgr.Match(pool, keys, 0, 1);
    CHECK(m.NumHitBlocks() == 1);
    CHECK(m.blocks.front().use_count() == 2);
    CHECK(pool.NumEmptyLcmBlocks() == 7);
    m = {};
    CHECK(pool.NumEmptyLcmBlocks() == 7);
}

TEST_CASE("SwaManagerTest.ClaimHitBlocksSkipsNullHoles") {
    BlockPool pool(16, {1});
    SwaManager mgr(4, 10);  // pages_needed = 3
    CacheKey h0 = RealKey({0, 0, 0, 0}, 0);
    CacheKey h1 = RealKey({1, 1, 1, 1}, 0);
    CacheKey h2 = RealKey({2, 2, 2, 2}, 0);
    CacheKey h3 = RealKey({3, 3, 3, 3}, 0);
    CacheOnePage(mgr, pool, h1);
    CacheOnePage(mgr, pool, h2);
    CacheOnePage(mgr, pool, h3);
    std::int32_t free_before = pool.NumEmptyLcmBlocks();

    std::vector<CacheKey> keys{h0, h1, h2, h3};
    PrefixMatch m = mgr.Match(pool, keys, 0, 4);
    REQUIRE(m.blocks.size() == 4u);
    REQUIRE_FALSE(m.blocks[0]);
    REQUIRE(m.NumHitBlocks() == 3);

    BlockTable table;
    mgr.ClaimHitBlocks(table, std::move(m));

    // The null hole is preserved to keep logical-page slot alignment.
    CHECK(table.NumBlocks() == 4);
    CHECK_FALSE(table.Blocks()[0]);
    CHECK(table.Blocks()[1].use_count() == 2);
    CHECK(table.Blocks()[2].use_count() == 2);
    CHECK(table.Blocks()[3].use_count() == 2);
    CHECK(pool.NumEmptyLcmBlocks() == free_before);
}

TEST_CASE("SwaManagerTest.InheritedAcquireAndFreeWork") {
    BlockPool pool(8, {1});
    SwaManager mgr(4, 10);
    BlockTable table;

    REQUIRE(mgr.Acquire(pool, table, 8));  // 2 pages
    CHECK(table.NumBlocks() == 2);
    CHECK(pool.NumEmptyLcmBlocks() == 6);

    mgr.Free(table);
    CHECK(table.NumBlocks() == 0);
    CHECK(pool.NumEmptyLcmBlocks() == 8);
}

TEST_CASE("SwaManagerTest.InheritedCacheFullBlocksMakesPagesHittable") {
    BlockPool pool(8, {1});
    SwaManager mgr(4, 4);  // pages_needed = 1
    CacheKey h0 = RealKey({0, 0, 0, 0}, 0);

    BlockTable a;
    REQUIRE(mgr.Acquire(pool, a, 4));
    mgr.CacheFullBlocks(pool, a, std::vector<CacheKey>{h0});

    std::vector<CacheKey> keys{h0};
    PrefixMatch m = mgr.Match(pool, keys, 0, 1);
    CHECK(m.NumHitBlocks() == 1);
    CHECK(m.blocks.back()->Location().lcm_block_id == a.Blocks()[0]->Location().lcm_block_id);
}

TEST_CASE("BlockTableTest.EvictToNullReturnsOldBlockAndPunchesHole") {
    BlockPool pool(8, {1});
    SwaManager mgr(4, 4);
    BlockTable table;
    REQUIRE(mgr.Acquire(pool, table, 8));  // 2 real pages
    REQUIRE(table.NumBlocks() == 2);
    const std::int32_t page0 = table.Blocks()[0]->Location().lcm_block_id;

    CacheBlockRef old = table.EvictToNull(0);
    CHECK(old->Location().lcm_block_id == page0);  // returns the displaced ownership
    CHECK_FALSE(table.Blocks()[0]);                // slot is now a null hole
    CHECK(table.NumBlocks() == 2);                 // length unchanged (no shrink)
}

TEST_CASE("BlockTableTest.EvictToNullIsIdempotentOnNullSlot") {
    BlockPool pool(8, {1});
    SwaManager mgr(4, 4);
    BlockTable table;
    REQUIRE(mgr.Acquire(pool, table, 4));  // 1 real page
    table.EvictToNull(0).reset();          // first: punches hole
    CacheBlockRef again = table.EvictToNull(0);
    CHECK_FALSE(again);  // empty on already-null
    CHECK_FALSE(table.Blocks()[0]);
}

TEST_CASE("GroupAllocatorTest.BucketBalanceCountsKeptHeadAfterReclaim") {
    BlockPool pool(8, {4});
    pool.RegisterGroup(0, 4, 4);
    GroupAllocator allocator(4, 0, 4, /*kept_head_blocks=*/1);
    BlockTable table;
    REQUIRE(allocator.Acquire(pool, table, AcquirePlan{.num_blocks = 8}, 0, {}));
    allocator.ReclaimExpired(pool, table, 7);
    REQUIRE(table.ReclaimedPrefixBlocks() == 7);
    REQUIRE(table.Blocks()[0]);
    const auto head_bucket = allocator.BucketOf(table.Blocks()[0]->Location());

    // The live tail keeps a second parent open with a hole in the head bucket.
    REQUIRE(table.Blocks()[7]);
    REQUIRE(allocator.Acquire(pool, table, AcquirePlan{.num_blocks = 1}, 0, {}));
    REQUIRE(table.Blocks().back());
    CHECK(allocator.BucketOf(table.Blocks().back()->Location()) != head_bucket);
}

TEST_CASE("GroupAllocatorTest.BucketBalanceKeepsLiveSlotsAfterReclaimedPrefixAndInteriorHole") {
    BlockPool pool(8, {4});
    pool.RegisterGroup(0, 4, 4);
    GroupAllocator allocator(4, 0, 4, /*kept_head_blocks=*/0);
    BlockTable table;
    REQUIRE(allocator.Acquire(pool, table, AcquirePlan{.num_blocks = 3, .suffix_start = 64, .table_blocks_after = 67},
                              0, {}));
    REQUIRE(table.ReclaimedPrefixBlocks() == 64);
    table.EvictToNull(65).reset();
    REQUIRE(allocator.Acquire(pool, table, AcquirePlan{.num_blocks = 4}, 0, {}));
    std::vector<std::int32_t> buckets;
    for (const auto& ref : table.Blocks().subspan(67)) buckets.push_back(allocator.BucketOf(ref->Location()));
    std::sort(buckets.begin(), buckets.end());
    CHECK(buckets == (std::vector<std::int32_t>{0, 1, 1, 3}));
    const auto before = allocator.BlockTablePageIds(table);
    const auto occupied = pool.NumOccupiedSlots();
    CHECK_FALSE(allocator.Acquire(pool, table, AcquirePlan{.num_blocks = 100}, 0, {}));
    CHECK(allocator.BlockTablePageIds(table) == before);
    CHECK(pool.NumOccupiedSlots() == occupied);
    allocator.Free(table);
    CHECK(table.ReclaimedPrefixBlocks() == 0);
    REQUIRE(allocator.Acquire(pool, table, AcquirePlan{.num_blocks = 1}, 0, {}));
    CHECK(allocator.BucketOf(table.Blocks()[0]->Location()) == 0);
}

TEST_CASE("GroupAllocatorTest.ReclaimedSharedPrefixDoesNotCountTowardNewPlacement") {
    BlockPool pool(8, {4});
    pool.RegisterGroup(0, 4, 4);
    GroupAllocator allocator(4, 0, 4, /*kept_head_blocks=*/0);
    BlockTable owner;
    REQUIRE(allocator.Acquire(pool, owner, AcquirePlan{.num_blocks = 8}, 0, {}));
    const auto owner_ids = allocator.BlockTablePageIds(owner);
    PrefixMatch prefix;
    prefix.blocks.assign(owner.Blocks().begin(), owner.Blocks().end());
    BlockTable shared;
    allocator.ClaimHitBlocks(shared, std::move(prefix));
    allocator.ReclaimExpired(pool, shared, 6);
    REQUIRE(shared.ReclaimedPrefixBlocks() == 6);
    auto replaced = allocator.SwapInFreshBlock(pool, shared, 7, 0, std::nullopt);
    REQUIRE(replaced);
    CHECK(allocator.BucketOf(shared.Blocks()[7]->Location()) == 3);
    REQUIRE(allocator.Acquire(pool, shared, AcquirePlan{.num_blocks = 1}, 0, {}));
    CHECK(allocator.BucketOf(shared.Blocks()[8]->Location()) == 0);
    CHECK(allocator.BlockTablePageIds(owner) == owner_ids);
    allocator.Free(shared);
    allocator.Free(owner);
    replaced.reset();
    CHECK(pool.NumOccupiedSlots() == 0);
    CHECK(pool.NumEmptyLcmBlocks() == 8);
}

TEST_CASE("GroupAllocatorTest.ExpiredSlotBoundIncludesEveryReclaimableBlock") {
    BlockPool pool(6, {1});
    GroupAllocator allocator(/*cache_blocks_per_lcm_block=*/1, /*group_id=*/0, /*shard_count=*/1,
                             /*kept_head_blocks=*/0);
    PrefixCacheIndex index(/*group_id=*/0);
    std::vector<CacheBlockRef> blocks = pool.AcquireBlocks(0, 6);
    REQUIRE(blocks.size() == 6u);
    for (const std::int32_t slot : {2, 4}) {
        index.Register(pool, blocks[slot], CacheKey{.content_hash = ContentHash{std::to_string(slot)}},
                       /*access_epoch=*/1, slot, CacheBoundaryKind::kChunk, /*newly_cached=*/nullptr,
                       /*session=*/nullptr);
    }
    BlockTable table = BlockTable::FromBlocks(/*group_id=*/0, std::move(blocks), /*available_tokens=*/0);
    allocator.ReclaimExpired(pool, table, 1);
    table.EvictToNull(1).reset();
    CacheBlockRef cached_pin = table.Blocks()[2];
    CacheBlockRef uncached_pin = table.Blocks()[3];

    for (const bool pinned : {true, false}) {
        INFO(pinned);
        if (!pinned) {
            cached_pin.reset();
            uncached_pin.reset();
        }
        for (const std::int32_t expired_block_end : {0, 1, 2, 3, 4, 5, 6, 10}) {
            INFO(expired_block_end);
            std::vector<CacheBlockLocation> expected;
            std::int32_t cached = 0;
            for (std::int32_t slot = pinned ? 4 : 2; slot < std::min(expired_block_end, 6); ++slot) {
                expected.push_back(table.Blocks()[slot]->Location());
                cached += slot == 2 || slot == 4;
            }
            CHECK(allocator.ReclaimableBlockLocationsAt(index, table, expired_block_end) == expected);
            CHECK(allocator.BlocksReclaimableAt(index, table, expired_block_end, /*count_uncached=*/true) ==
                  std::ssize(expected));
            CHECK(allocator.BlocksReclaimableAt(index, table, expired_block_end, /*count_uncached=*/false) == cached);
            const auto slots = allocator.ExpiredBlockSlotsAt(table, expired_block_end);
            CHECK(std::ssize(slots) == std::max(std::min(expired_block_end, 6) - 1, 0));
            CHECK(slots.size() >= expected.size());
        }
    }
    allocator.ReclaimExpired(pool, table, 5);
    CHECK(allocator.ExpiredBlockSlotsAt(table, 3).empty());
    CHECK(allocator.ReclaimableBlockLocationsAt(index, table, 3).empty());
    CHECK(allocator.ReclaimableBlockLocationsAt(index, table, 10) == std::vector{table.Blocks()[5]->Location()});
    allocator.ReclaimExpired(pool, table, 10);
    CHECK(allocator.ExpiredBlockSlotsAt(table, 10).empty());
    CHECK(allocator.ReclaimableBlockLocationsAt(index, table, 10).empty());
}

TEST_CASE("SwaManagerTest.ReclaimExpiredMirrorsVllmBoundarySequence") {
    // Mirrors vLLM test_sliding_window_remove_skipped_blocks.
    // skipped = max(0, n - 4 + 1); skipped_blocks = skipped / 2.
    BlockPool pool(32, {1});
    SwaManager mgr(/*block_granularity=*/2, /*sliding_window=*/4);
    BlockTable table;
    REQUIRE(mgr.Acquire(pool, table, 10));  // 5 real pages (10 tokens / page 2)
    REQUIRE(table.NumBlocks() == 5);
    const std::int32_t p0 = table.Blocks()[0]->Location().lcm_block_id;
    const std::int32_t p1 = table.Blocks()[1]->Location().lcm_block_id;
    const std::int32_t p2 = table.Blocks()[2]->Location().lcm_block_id;
    const std::int32_t p3 = table.Blocks()[3]->Location().lcm_block_id;
    const std::int32_t p4 = table.Blocks()[4]->Location().lcm_block_id;

    // n=0: skipped 0 -> nothing freed.
    mgr.ReclaimExpired(pool, table, 0);
    CHECK(table.Blocks()[0]);

    // n=4: skipped 1, blocks 0 -> page 0 still holds an in-window token, no free.
    mgr.ReclaimExpired(pool, table, 4);
    CHECK(table.Blocks()[0]);

    // n=5: skipped 2, blocks 1 -> page 0 fully out -> punched to null.
    std::int32_t free_before5 = pool.NumEmptyLcmBlocks();
    mgr.ReclaimExpired(pool, table, 5);
    CHECK_FALSE(table.Blocks()[0]);
    CHECK(table.Blocks()[1]);
    CHECK(pool.NumEmptyLcmBlocks() == free_before5 + 1);  // p0 returned

    // n=6: skipped 3, blocks 1 -> page 1 still in window; no change.
    mgr.ReclaimExpired(pool, table, 6);
    CHECK_FALSE(table.Blocks()[0]);
    CHECK(table.Blocks()[1]);

    // n=7: skipped 4, blocks 2 -> page 1 punched; page 0 already null -> break.
    std::int32_t free_before7 = pool.NumEmptyLcmBlocks();
    mgr.ReclaimExpired(pool, table, 7);
    CHECK_FALSE(table.Blocks()[1]);
    CHECK(table.Blocks()[2]);
    CHECK(pool.NumEmptyLcmBlocks() == free_before7 + 1);  // only p1 returned

    // n=11: skipped 8, blocks 4 -> pages 2 and 3 punched; page 4 stays.
    std::int32_t free_before11 = pool.NumEmptyLcmBlocks();
    mgr.ReclaimExpired(pool, table, 11);
    CHECK_FALSE(table.Blocks()[2]);
    CHECK_FALSE(table.Blocks()[3]);
    CHECK(table.Blocks()[4]);
    CHECK(pool.NumEmptyLcmBlocks() == free_before11 + 2);  // p2, p3 returned
    CHECK(table.NumBlocks() == 5);                         // length never shrinks

    (void)p0;
    (void)p1;
    (void)p2;
    (void)p3;
    (void)p4;
}

TEST_CASE("SwaManagerTest.ReclaimExpiredEarlyReturnInsideWindow") {
    BlockPool pool(32, {1});
    SwaManager mgr(4, 16);  // big window
    BlockTable table;
    REQUIRE(mgr.Acquire(pool, table, 8));  // 2 pages, 8 tokens <= window
    std::int32_t free_before = pool.NumEmptyLcmBlocks();
    mgr.ReclaimExpired(pool, table, 8);  // skipped = 8 - 16 + 1 < 0 -> early return
    CHECK(table.Blocks()[0]);
    CHECK(pool.NumEmptyLcmBlocks() == free_before);
}

TEST_CASE("SwaManagerTest.ReclaimExpiredCapsToAllocatedBlocks") {
    BlockPool pool(32, {1});
    SwaManager mgr(4, 4);
    BlockTable table;
    REQUIRE(mgr.Acquire(pool, table, 8));  // 2 pages
    // skipped_blocks would exceed NumBlocks(); must cap, not go out of bounds.
    mgr.ReclaimExpired(pool, table, 1000);
    CHECK_FALSE(table.Blocks()[0]);
    CHECK_FALSE(table.Blocks()[1]);
    CHECK(table.NumBlocks() == 2);  // still 2 slots, both null
}

TEST_CASE("SwaManagerTest.ReclaimExpiredReleasesEverySlidOutBlock") {
    BlockPool pool(4, {1});
    SwaManager mgr(2, 4);
    BlockTable table;
    REQUIRE(mgr.Acquire(pool, table, 8));  // 4 pages
    REQUIRE(pool.NumEmptyLcmBlocks() == 0);

    mgr.ReclaimExpired(pool, table, 8);  // skipped 5, blocks 2 -> free pages 0,1

    REQUIRE_FALSE(table.Blocks()[0]);
    REQUIRE_FALSE(table.Blocks()[1]);
    CHECK(table.Blocks()[2]);
    CHECK(table.Blocks()[3]);
    CHECK(pool.NumEmptyLcmBlocks() == 2);
    CHECK(pool.AcquireBlocks(/*group_id=*/0, /*num=*/2).size() == 2u);
}

TEST_CASE("SwaManagerTest.ReclaimExpiredFreedCachedPageStaysPrefixReusable") {
    BlockPool pool(32, {1});
    SwaManager mgr(2, 4);
    BlockTable table;
    REQUIRE(mgr.Acquire(pool, table, 8));  // 4 pages
    const CacheKey h0 = RealKey({1, 1}, 0);
    mgr.CacheFullBlocks(pool, table, std::vector<CacheKey>{h0});
    const std::int32_t p0 = table.Blocks()[0]->Location().lcm_block_id;
    CHECK(mgr.ContainsCachedBlock(pool, table.Blocks()[0]->Location()));

    mgr.ReclaimExpired(pool, table, 8);  // frees pages 0,1; p0 returns with hash intact
    CHECK_FALSE(table.Blocks()[0]);
    CacheBlockRef hit = mgr.Match(pool, std::vector<CacheKey>{h0}, 0, 1).blocks.front();
    CHECK(hit->Location().lcm_block_id == p0);
}

TEST_CASE("SwaManagerTest.DroppingAnExtraPinMakesSlidCachedPageReclaimable") {
    BlockPool pool(2, {1});
    SwaManager mgr(/*block_granularity=*/4, /*sliding_window=*/4);
    BlockTable table;
    REQUIRE(mgr.Acquire(pool, table, 4));
    mgr.CacheFullBlocks(pool, table, std::vector<CacheKey>{RealKey({1, 2, 3, 4}, 0)});
    CacheBlockRef extra_pin = table.Blocks().front();
    const CacheBlockLocation location = extra_pin->Location();

    CHECK(mgr.ReclaimableBlockLocationsAt(table, /*num_computed_tokens=*/7).empty());
    extra_pin.reset();
    CHECK(mgr.ReclaimableBlockLocationsAt(table, /*num_computed_tokens=*/7) == std::vector{location});
}

TEST_CASE("SwaManagerTest.ReclaimExpiredLeavesAvailableCapacityUnchanged") {
    BlockPool pool(32, {1});
    SwaManager mgr(4, 4);
    BlockTable table;
    REQUIRE(mgr.Acquire(pool, table, 10));  // 3 pages, last partial: tail_avail = 2
    CHECK(table.AvailableTokens() == 2);
    mgr.ReclaimExpired(pool, table, 10);  // skipped 7, blocks 1 -> frees front full page
    CHECK_FALSE(table.Blocks()[0]);
    CHECK(table.AvailableTokens() == 2);  // tail untouched
}

TEST_CASE("SwaManagerTest.AcquireAdvancePairingKeepsPhysicalPagesBounded") {
    // Steady state: active pages stay bounded near ceil(window/block_granularity) = 2.
    BlockPool pool(64, {1});
    SwaManager mgr(2, 4);
    BlockTable table;
    std::int32_t n = 0;
    std::int32_t baseline_free = pool.NumEmptyLcmBlocks();
    for (int step = 0; step < 20; ++step) {
        n += 2;  // two new tokens -> one new page
        REQUIRE(mgr.Acquire(pool, table, 2));
        mgr.ReclaimExpired(pool, table, n);
    }
    std::int32_t active = baseline_free - pool.NumEmptyLcmBlocks();
    CHECK(active <= 3);
    // The table itself grows (holes accumulate), but physical pages are bounded.
    CHECK(table.NumBlocks() > 3);
}

}  // namespace
}  // namespace tokenspeed::test
