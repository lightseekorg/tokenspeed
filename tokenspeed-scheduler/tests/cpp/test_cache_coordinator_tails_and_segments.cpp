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

#include <limits>
#include <random>
#include <set>
#include <stdexcept>
#include <tuple>
#include <unordered_set>

namespace tokenspeed::test {
namespace {

// A node's checkpoint marks by tier, Device first.
std::array<bool, 2> CheckpointMarks(const BoundaryTree::Node& node) {
    return {node.HasCheckpoint(BoundaryTree::kDevice), node.HasCheckpoint(BoundaryTree::kHost)};
}

// ---------------------------------------------------------------------------
// Tail copies under page-cyclic sharding: a hitter's copy of a claimed tail
// block and an owner's copy-in each take a fresh block in the source block's
// bucket, so a hole in another bucket cannot hold them. The pool has three
// parents. Group 0 shards over `shard_count` buckets (slot s of a parent is
// bucket s % shard_count); group 1 is a State group whose every block takes a
// parent of its own.
// ---------------------------------------------------------------------------
class ShardedTailCopyTest : public scheduler_test::Fixture {
protected:
    static constexpr std::int32_t kP = 4;

    ShardedTailCopyTest(std::int32_t packing, std::int32_t block_granularity, std::int32_t shard_count)
        : pool_(/*num_lcm_blocks=*/3, {packing, 1}),
          coordinator_{MakeCoordinator(
              std::vector<CacheGroupSpec>{
                  CacheGroupSpec{.attn_kind = AttnKind::kFull,
                                 .cache_blocks_per_lcm_block = packing,
                                 .block_granularity = block_granularity,
                                 .shard_count = shard_count},
                  CacheGroupSpec{
                      .attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
              },
              kP, pool_, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
              /*snapshot_pool=*/nullptr,
              /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
              /*checkpoint_retention_requests=*/0)} {}

    // A group-0 block held outside any request, in `bucket`.
    std::vector<CacheBlockRef> Resident(std::int32_t bucket) {
        std::vector<CacheBlockRef> block = pool_.AcquireBlocksInBuckets(0, std::array<std::int32_t, 1>{bucket});
        CHECK(block.size() == 1u);
        return block;
    }

    // Group-0 blocks held outside any request until `bucket` has no free
    // slot, counting the slots of empty parents.
    std::vector<std::vector<CacheBlockRef>> FillBucket(std::int32_t bucket) {
        std::vector<std::vector<CacheBlockRef>> residents;
        while (pool_.FreeSlotsByBucket(0)[static_cast<std::size_t>(bucket)] > 0 || pool_.NumEmptyLcmBlocks() > 0) {
            residents.push_back(Resident(bucket));
            if (residents.back().empty()) {
                break;  // Resident's EXPECT has failed; do not spin
            }
        }
        return residents;
    }

    // The prompt's first three tokens published as a tail (no full page) at a
    // final point: the publisher writes them no more.
    RequestProgress FinalTailAtThree(bool publish_state) const {
        return RequestProgress{
            .completed_pages =
                CompletedPages{
                    .prefix_hashes = {},
                    .first_new_prefix_page = 0,
                    .tail = TailPublication{.tail_tokens = 3, .hash = ContentHash{tail_hash_}},
                    .owner_tail = OwnerTail::kFinal,
                    .publish_state = publish_state,
                    .boundary_kind = CacheBoundaryKind::kEndpoint,
                },
            .num_computed_tokens = 3,
        };
    }

    // The owner's first decode: it publishes the same tail and keeps writing
    // past it, spending the copy-in blocks its prompt admission reserved.
    std::optional<AdmissionResult> AdmitOwnerDecode(std::vector<BlockTable>& owner, bool publish_state,
                                                    std::vector<std::vector<CacheBlockRef>>& copy_in,
                                                    StateStep state_step) {
        RequestProgress progress = FinalTailAtThree(publish_state);
        progress.completed_pages->owner_tail = OwnerTail::kCopiedIn;
        return AdmitForTest(coordinator_, owner, coordinator_.Prober().ProbePrefix({}),
                            GroupDemand{.extent = DenseGrowth{1}}, progress, state_step, copy_in,
                            /*copy_in_point=*/std::nullopt);
    }

    // An owner's three-token prompt, admitted as the chunk that completes it:
    // it reserves the copy-in block of the prompt end at 3.
    std::optional<AdmissionResult> AdmitOwnerPrompt(std::vector<BlockTable>& owner, StateStep state_step) {
        return AdmitForTest(coordinator_, owner, coordinator_.Prober().ProbePrefix({}),
                            GroupDemand{.extent = DenseGrowth{3}}, RequestProgress{}, state_step, /*copy_in_blocks=*/{},
                            CopyInPoint{.tokens = 3});
    }

    std::int32_t BucketOf(const CacheBlockRef& block) const {
        return coordinator_.Allocator(0).BucketOf(block->Location());
    }

    std::optional<CacheBlockLocation> CachedTailBlock() const {
        return CacheCoordinatorTestAccess::DeviceLocationOf(coordinator_, 0, Key(tail_hash_, 0));
    }

    BlockPool pool_;
    CacheCoordinator coordinator_;
    const std::vector<std::int32_t> prompt_{1, 2, 3, 99};
    const std::string tail_hash_ = HashPrefixPage(token_span(prompt_.data(), 3), "");
};

class ShardedTailCopyPackingFourTest : public ShardedTailCopyTest {
protected:
    // Slots 0 and 2 are bucket 0, slots 1 and 3 bucket 1.
    ShardedTailCopyPackingFourTest()
        : ShardedTailCopyTest(/*packing=*/4, /*block_granularity=*/kP, /*shard_count=*/2) {}

    // An owner computes three tokens and publishes them as a tail, its block
    // in bucket 0 and its state checkpoint beside it. Sets `source` to the
    // tail block.
    void CacheTailInBucketZero(CacheBlockLocation& source) {
        std::vector<BlockTable> owner(2);
        REQUIRE(AdmitForTest(coordinator_, owner, 3));
        source = owner[0].Blocks()[0]->Location();
        CHECK(BucketOf(owner[0].Blocks()[0]) == 0);
        coordinator_.CacheCompletedBlocks(owner, FinalTailAtThree(/*publish_state=*/true),
                                          CacheCoordinatorTestAccess::NextAccessEpoch(coordinator_));
        coordinator_.Free(owner);
    }

    // A hitter's probe of the prompt: it matches the cached tail.
    PrefixProbe ProbeTail() {
        return coordinator_.Prober().ProbePromptPrefix(
            PromptPrefix{.prefix_hashes = {}, .tokens = prompt_, .max_tokens = 3});
    }

    // An unrelated full page cached from the block a dense growth takes next;
    // sets `location` to its block.
    void CacheUnrelatedPage(CacheBlockLocation& location) {
        std::vector<BlockTable> filler(2);
        REQUIRE(AdmitForTest(coordinator_, filler, coordinator_.Prober().ProbePrefix({}),
                             GroupDemand{.extent = DenseGrowth{kP}}, RequestProgress{},
                             StateStep{StateStep::Kind::kKeep}));
        location = filler[0].Blocks()[0]->Location();
        CacheFullBlocksForTest(coordinator_, filler, unrelated_page_);
        coordinator_.Free(filler);
    }

    std::optional<CacheBlockLocation> CachedUnrelatedPage() const {
        return CacheCoordinatorTestAccess::DeviceLocationOf(coordinator_, 0, Key(unrelated_page_[0], 0));
    }

    const std::vector<std::string> unrelated_page_ = ContentHashes({{5, 6, 7, 8}});
};

// A P-role publication must not deduplicate the physical pages still read
// by the transfer, for full pages and for a final partial page alike.
TEST_CASE_METHOD(scheduler_test::Prepared<ShardedTailCopyPackingFourTest>,
                 "ShardedTailCopyPackingFourTest.PreservedPublicationKeepsPrivateTransferSources") {
    for (const bool partial : {false, true}) {
        INFO(partial);
        std::vector<BlockTable> canonical(2);
        std::vector<BlockTable> source(2);
        const auto admit = [&](std::vector<BlockTable>& table) {
            return AdmitForTest(coordinator_, table, coordinator_.Prober().ProbePrefix({}),
                                GroupDemand{.extent = DenseGrowth{kP}}, RequestProgress{},
                                StateStep{StateStep::Kind::kKeep});
        };
        REQUIRE(admit(canonical));
        REQUIRE(admit(source));
        const auto source_page_ids = coordinator_.Allocator(0).BlockTablePageIds(source[0]);
        const CacheBlockLocation canonical_location = canonical[0].Blocks()[0]->Location();
        const CacheBlockLocation source_location = source[0].Blocks()[0]->Location();
        REQUIRE(source_location != canonical_location);
        RequestProgress progress = FinalTailAtThree(/*publish_state=*/false);
        const std::vector<std::string> hashes = ContentHashes({{1, 2, 3, 99}});
        if (!partial) {
            progress.completed_pages->prefix_hashes = hashes;
            progress.completed_pages->tail.reset();
            progress.num_computed_tokens = kP;
        }
        coordinator_.CacheCompletedBlocks(canonical, progress,
                                          CacheCoordinatorTestAccess::NextAccessEpoch(coordinator_));
        coordinator_.Free(canonical);
        progress.completed_pages->preserve_source_blocks = true;
        coordinator_.CacheCompletedBlocks(source, progress, CacheCoordinatorTestAccess::NextAccessEpoch(coordinator_));
        CHECK(source[0].Blocks()[0]->Location() == source_location);
        CHECK(coordinator_.Allocator(0).BlockTablePageIds(source[0]) == source_page_ids);
        CHECK((CacheCoordinatorTestAccess::DeviceLocationOf(
                  coordinator_, 0, Key(partial ? tail_hash_ : hashes.front(), 0))) == canonical_location);
        coordinator_.Free(source);
        coordinator_.ClearCache();
        CHECK(pool_.NumEmptyLcmBlocks() == 3);
    }
}

TEST_CASE("CacheCoordinatorPublicationTest.CompletedPublicationDeduplicatesOnlyWhenSourcesMayMove") {
    for (const bool preserve_sources : {false, true}) {
        for (const bool canonical_pinned : {false, true}) {
            INFO(preserve_sources);
            INFO(canonical_pinned);
            BlockPool pool(12, {1, 1});
            const std::array specs{
                CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
                CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0}};
            auto coordinator =
                MakeCoordinator(specs, 4, pool, false, nullptr, /*disk_pool=*/nullptr, nullptr, false, false,
                                /*checkpoint_retention_requests=*/0);
            const std::vector<std::string> hashes = ContentHashes({{1, 2, 3, 4}, {5, 6, 7, 8}});
            std::vector<BlockTable> canonical(2);
            std::vector<BlockTable> source(2);
            REQUIRE(AdmitForTest(coordinator, canonical, 8));
            REQUIRE(AdmitForTest(coordinator, source, 8));
            RequestProgress progress{.completed_pages = CompletedPages{.prefix_hashes = hashes, .publish_state = true},
                                     .num_computed_tokens = 8};
            coordinator.CacheCompletedBlocks(canonical, progress,
                                             CacheCoordinatorTestAccess::NextAccessEpoch(coordinator));
            const auto canonical_kv = coordinator.Allocator(0).BlockTablePageIds(canonical[0]);
            const auto canonical_state = coordinator.Allocator(1).BlockTablePageIds(canonical[1]);
            const auto source_kv = coordinator.Allocator(0).BlockTablePageIds(source[0]);
            const auto source_state = coordinator.Allocator(1).BlockTablePageIds(source[1]);
            REQUIRE(source_kv != canonical_kv);
            REQUIRE(source_state[1] != canonical_state[1]);
            if (!canonical_pinned) {
                coordinator.Free(canonical);
            }
            const auto empty_before = pool.NumEmptyLcmBlocks();
            progress.completed_pages->preserve_source_blocks = preserve_sources;
            coordinator.CacheCompletedBlocks(source, progress,
                                             CacheCoordinatorTestAccess::NextAccessEpoch(coordinator));
            CHECK(coordinator.Allocator(0).BlockTablePageIds(source[0]) ==
                  (preserve_sources ? source_kv : canonical_kv));
            CHECK(coordinator.Allocator(1).BlockTablePageIds(source[1]) ==
                  ((std::vector<std::int32_t>{source_state[0],
                                              preserve_sources ? source_state[1] : canonical_state[1]})));
            // The two KV pages and checkpoint occupy three physical parents,
            // independently of whether another request pins the canonical copy.
            CHECK(pool.NumEmptyLcmBlocks() - empty_before == (preserve_sources ? 0 : 3));
            CHECK(coordinator.Prober().ProbePrefix(hashes).device.num_common_tokens == 8);
            coordinator.Free(source);
            coordinator.Free(canonical);
            coordinator.ClearCache();
            CHECK(pool.NumEmptyLcmBlocks() == 12);
        }
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<ShardedTailCopyPackingFourTest>,
                 "ShardedTailCopyPackingFourTest.HitterCopyWaitsForAHoleInTheSourceBucket") {
    CacheBlockLocation source;
    CacheTailInBucketZero(source);
    // Group 0's two holes are both in bucket 1; the one empty parent left is
    // what the hitter's State live slot needs.
    std::vector<CacheBlockRef> resident = Resident(0);
    REQUIRE(pool_.FreeSlotsByBucket(0)[0] == 0);
    REQUIRE(pool_.FreeSlotsByBucket(0)[1] == 2);
    REQUIRE(pool_.NumEmptyLcmBlocks() == 1);

    REQUIRE(ProbeTail().device.num_common_tokens == 3);
    std::vector<BlockTable> hitter(2);
    {
        INFO("the copy of the bucket-0 tail block would take the State group's empty parent");
        CHECK_FALSE(AdmitForTest(coordinator_, hitter, ProbeTail(), GroupDemand{.extent = DenseGrowth{1}}));
    }
    CHECK(hitter[0].NumBlocks() == 0);
    {
        INFO("a refused admission takes nothing");
        CHECK(pool_.NumEmptyLcmBlocks() == 1);
    }

    // A bucket-0 hole lets the copy land beside its source.
    resident.clear();
    const auto admitted = AdmitForTest(coordinator_, hitter, ProbeTail(), GroupDemand{.extent = DenseGrowth{1}});
    REQUIRE(admitted);
    REQUIRE(admitted->pages_to_copy[0].size() == 1u);
    CHECK(admitted->pages_to_copy[0].front().first == coordinator_.Allocator(0).ResolveDeviceCacheBlockId(source));
    CHECK(BucketOf(hitter[0].Blocks()[0]) == 0);
    CHECK(pool_.NumEmptyLcmBlocks() == 0);
    coordinator_.Free(hitter);
}

TEST_CASE_METHOD(scheduler_test::Prepared<ShardedTailCopyPackingFourTest>,
                 "ShardedTailCopyPackingFourTest.HitterCopyIsFundedByAnEvictionInTheSourceBucket") {
    CacheBlockLocation source;
    CacheTailInBucketZero(source);
    // Bucket 0's only other slot holds an unrelated cached page; bucket 1
    // has a hole, and the one empty parent is the State live slot's.
    std::vector<CacheBlockRef> resident = Resident(1);
    CacheBlockLocation page;
    CacheUnrelatedPage(page);
    REQUIRE(coordinator_.Allocator(0).BucketOf(page) == 0);
    REQUIRE(pool_.FreeSlotsByBucket(0)[0] == 0);
    REQUIRE(pool_.FreeSlotsByBucket(0)[1] == 1);
    REQUIRE(pool_.NumEmptyLcmBlocks() == 1);

    std::vector<BlockTable> hitter(2);
    const auto admitted = AdmitForTest(coordinator_, hitter, ProbeTail(), GroupDemand{.extent = DenseGrowth{1}});
    {
        INFO("evicting the bucket-0 page makes room for the copy");
        REQUIRE(admitted);
    }
    REQUIRE(admitted->pages_to_copy[0].size() == 1u);
    CHECK(admitted->pages_to_copy[0].front().first == coordinator_.Allocator(0).ResolveDeviceCacheBlockId(source));
    {
        INFO("the copy lands in the evicted page's slot");
        CHECK(hitter[0].Blocks()[0]->Location() == page);
    }
    CHECK_FALSE(CachedUnrelatedPage().has_value());
    CHECK(pool_.NumEmptyLcmBlocks() == 0);
    coordinator_.Free(hitter);
}

TEST_CASE_METHOD(scheduler_test::Prepared<ShardedTailCopyPackingFourTest>,
                 "ShardedTailCopyPackingFourTest.HitterCopyIsNotFundedByAnEvictionInAnotherBucket") {
    CacheBlockLocation source;
    CacheTailInBucketZero(source);
    // Bucket 0 is full; the only cached entry to evict besides the hit is a
    // page in bucket 1, and the one empty parent is the State live slot's.
    std::vector<CacheBlockRef> resident = Resident(0);
    CacheBlockLocation page;
    CacheUnrelatedPage(page);
    REQUIRE(coordinator_.Allocator(0).BucketOf(page) == 1);
    REQUIRE(pool_.FreeSlotsByBucket(0)[0] == 0);
    REQUIRE(pool_.FreeSlotsByBucket(0)[1] == 1);
    REQUIRE(pool_.NumEmptyLcmBlocks() == 1);

    std::vector<BlockTable> hitter(2);
    {
        INFO("a bucket-1 hole cannot hold the copy of the bucket-0 tail block");
        CHECK_FALSE(AdmitForTest(coordinator_, hitter, ProbeTail(), GroupDemand{.extent = DenseGrowth{1}}));
    }
    {
        INFO("a refused admission evicts nothing");
        CHECK(CachedUnrelatedPage() == page);
    }
    CHECK(pool_.NumEmptyLcmBlocks() == 1);
}

// The owner's prompt admission takes its tail block and the copy-in block
// together, in one bucket: bucket 0's slots of the group's parent are held
// elsewhere, so the pair takes bucket 1's two holes, beside the State
// group's live parent; the remaining empty parent serves the first decode's
// rotation. The first decode copies the published block into the reserved
// one and acquires no KV block of its own.
TEST_CASE_METHOD(scheduler_test::Prepared<ShardedTailCopyPackingFourTest>,
                 "ShardedTailCopyPackingFourTest.OwnerReservesItsCopyInBlockBesideItsTailBlock") {
    const std::vector<CacheBlockRef> first = Resident(0);
    const std::vector<CacheBlockRef> second = Resident(0);
    REQUIRE(pool_.FreeSlotsByBucket(0)[0] == 0);
    REQUIRE(pool_.FreeSlotsByBucket(0)[1] == 2);
    REQUIRE(pool_.NumEmptyLcmBlocks() == 2);

    std::vector<BlockTable> owner(2);
    auto prompt = AdmitOwnerPrompt(owner, StateStep{StateStep::Kind::kRotate});
    {
        INFO("bucket 1 holds the pair; bucket 0 would need a parent the State group takes");
        REQUIRE(prompt);
    }
    REQUIRE(prompt->copy_in_blocks.size() == 2u);
    REQUIRE(prompt->copy_in_blocks[0].size() == 1u);
    {
        INFO("a State group moves off its published slot by rotation");
        CHECK(prompt->copy_in_blocks[1].empty());
    }
    const CacheBlockRef& copy_in = prompt->copy_in_blocks[0].front();
    const CacheBlockLocation published = owner[0].Blocks()[0]->Location();
    CHECK(BucketOf(owner[0].Blocks()[0]) == 1);
    CHECK(BucketOf(copy_in) == 1);
    const GroupAllocator& allocator = coordinator_.Allocator(0);
    {
        INFO("the copy-in fills its block whole: nothing zeroes it");
        CHECK(prompt->new_page_ids[0] == std::vector<std::int32_t>{allocator.ResolveDeviceCacheBlockId(published)});
    }
    CHECK(pool_.NumEmptyLcmBlocks() == 1);

    const auto decode =
        AdmitOwnerDecode(owner, /*publish_state=*/true, prompt->copy_in_blocks, StateStep{StateStep::Kind::kRotate});
    REQUIRE(decode);
    CHECK(pool_.NumEmptyLcmBlocks() == 0);
    const std::vector<std::pair<std::int32_t, std::int32_t>> copies{
        {allocator.ResolveDeviceCacheBlockId(published), allocator.ResolveCacheBlockId(*owner[0].Blocks()[0])}};
    CHECK(decode->pages_to_copy[0] == copies);
    CHECK(decode->new_page_ids[0].empty());
    {
        INFO("the owner writes on in the reserved block");
        CHECK(BucketOf(owner[0].Blocks()[0]) == 1);
    }
    {
        INFO("the published block is the tail's entry");
        CHECK(CachedTailBlock() == published);
    }
    CHECK(coordinator_.NumTailEntries() == 1u);
    coordinator_.Free(owner);
}

// Another request published the owner's tail first, from a block in the
// other bucket. The owner's publication finds the key held: it touches that
// entry, keeps writing its own block and copies nothing; its copy-in block
// goes back.
TEST_CASE_METHOD(scheduler_test::Prepared<ShardedTailCopyPackingFourTest>,
                 "ShardedTailCopyPackingFourTest.OwnerKeepsWritingItsBlockWhenTheTailIsPublishedAlready") {
    std::vector<BlockTable> owner(2);
    auto prompt = AdmitOwnerPrompt(owner, StateStep{StateStep::Kind::kKeep});
    REQUIRE(prompt);
    const CacheBlockLocation own = owner[0].Blocks()[0]->Location();
    REQUIRE(BucketOf(owner[0].Blocks()[0]) == 0);
    REQUIRE(BucketOf(prompt->copy_in_blocks[0].front()) == 0);
    std::vector<BlockTable> other(2);
    REQUIRE(AdmitForTest(coordinator_, other, coordinator_.Prober().ProbePrefix({}),
                         GroupDemand{.extent = DenseGrowth{3}}, RequestProgress{}, StateStep{StateStep::Kind::kKeep}));
    const CacheBlockLocation canonical = other[0].Blocks()[0]->Location();
    REQUIRE(BucketOf(other[0].Blocks()[0]) == 1);
    coordinator_.CacheCompletedBlocks(other, FinalTailAtThree(/*publish_state=*/false),
                                      CacheCoordinatorTestAccess::NextAccessEpoch(coordinator_));
    coordinator_.Free(other);

    const std::int64_t bucket_zero_holes = pool_.FreeSlotsByBucket(0)[0];
    const auto decode =
        AdmitOwnerDecode(owner, /*publish_state=*/false, prompt->copy_in_blocks, StateStep{StateStep::Kind::kKeep});
    REQUIRE(decode);
    {
        INFO("nothing to move off: the owner's block is not published");
        CHECK(decode->pages_to_copy[0].empty());
    }
    CHECK(owner[0].Blocks()[0]->Location() == own);
    {
        INFO("the other request's block stays the tail's entry");
        CHECK(CachedTailBlock() == canonical);
    }
    {
        INFO("the admission consumes the copy-in blocks it is handed");
        CHECK(prompt->copy_in_blocks[0].empty());
    }
    {
        INFO("the unused copy-in block went back");
        CHECK(pool_.FreeSlotsByBucket(0)[0] == bucket_zero_holes + 1);
    }
    coordinator_.Free(owner);
}

// The tail another request published first, from a block in the other
// bucket, leaves in the owner's first decode: the owner's State group shapes
// its two slots there and the only cache to evict is that tail's state
// checkpoint, whose eviction takes the tail along. The owner's publication
// then registers its own block and copies it into the copy-in block it
// reserved in that block's bucket.
TEST_CASE_METHOD(scheduler_test::Prepared<ShardedTailCopyPackingFourTest>,
                 "ShardedTailCopyPackingFourTest.OwnerCopiesInWhenItsAdmissionEvictsTheTailPublishedFirst") {
    std::vector<BlockTable> owner(2);
    auto prompt = AdmitOwnerPrompt(owner, StateStep{StateStep::Kind::kKeep});
    REQUIRE(prompt);
    const CacheBlockLocation own = owner[0].Blocks()[0]->Location();
    REQUIRE(BucketOf(owner[0].Blocks()[0]) == 0);
    REQUIRE(owner[1].NumBlocks() == 0);
    std::vector<BlockTable> other(2);
    REQUIRE(AdmitForTest(coordinator_, other, 3));
    const CacheBlockLocation canonical = other[0].Blocks()[0]->Location();
    REQUIRE(BucketOf(other[0].Blocks()[0]) == 1);
    coordinator_.CacheCompletedBlocks(other, FinalTailAtThree(/*publish_state=*/true),
                                      CacheCoordinatorTestAccess::NextAccessEpoch(coordinator_));
    coordinator_.Free(other);
    REQUIRE(CachedTailBlock() == canonical);
    REQUIRE(pool_.NumEmptyLcmBlocks() == 1);

    const auto decode = AdmitOwnerDecode(owner, /*publish_state=*/false, prompt->copy_in_blocks,
                                         StateStep{.kind = StateStep::Kind::kRotate, .checkpoint = true});
    REQUIRE(decode);
    const GroupAllocator& allocator = coordinator_.Allocator(0);
    REQUIRE(decode->pages_to_copy[0].size() == 1u);
    CHECK(decode->pages_to_copy[0].front().first == allocator.ResolveDeviceCacheBlockId(own));
    {
        INFO("the copy lands in the reserved block, beside its source");
        CHECK(BucketOf(owner[0].Blocks()[0]) == 0);
    }
    {
        INFO("the owner's block is the tail's entry now");
        CHECK(CachedTailBlock() == own);
    }
    CHECK(owner[1].NumBlocks() == 2);
    coordinator_.Free(owner);
}

// The fit chooses a pair's bucket against the shadow its victims leave, not
// the pool as it stands. Before any eviction bucket 1 has the one hole, but
// no victim can add a second there; the two cached pages in bucket 0 can
// leave, and once both have, bucket 0 holds the pair. A bucket fixed before
// the victims were chosen could never fit.
TEST_CASE_METHOD(scheduler_test::Prepared<ShardedTailCopyPackingFourTest>,
                 "ShardedTailCopyPackingFourTest.APairsBucketFollowsTheVictimsTheFitChooses") {
    const std::vector<std::string> pages = ContentHashes({{5, 6, 7, 8}, {9, 10, 11, 12}});
    std::vector<CacheBlockLocation> cached;
    for (std::size_t page = 0; page < pages.size(); ++page) {
        std::vector<BlockTable> filler(2);
        REQUIRE(AdmitForTest(coordinator_, filler, coordinator_.Prober().ProbePrefix({}),
                             GroupDemand{.extent = DenseGrowth{kP}}, RequestProgress{},
                             StateStep{StateStep::Kind::kKeep}));
        cached.push_back(filler[0].Blocks()[0]->Location());
        CacheFullBlocksForTest(coordinator_, filler, std::span<const std::string>(pages).subspan(page, 1));
        coordinator_.Free(filler);
    }
    REQUIRE(coordinator_.Allocator(0).BucketOf(cached[0]) == 0);
    REQUIRE(coordinator_.Allocator(0).BucketOf(cached[1]) == 0);
    const std::vector<CacheBlockRef> held = Resident(1);
    REQUIRE(pool_.FreeSlotsByBucket(0)[0] == 0);
    REQUIRE(pool_.FreeSlotsByBucket(0)[1] == 1);
    {
        INFO("the State group's two slots take both");
        REQUIRE(pool_.NumEmptyLcmBlocks() == 2);
    }

    std::vector<BlockTable> owner(2);
    auto prompt = AdmitOwnerPrompt(owner, StateStep{.kind = StateStep::Kind::kRotate, .checkpoint = true});
    REQUIRE(prompt);
    CHECK(BucketOf(owner[0].Blocks()[0]) == 0);
    CHECK(BucketOf(prompt->copy_in_blocks[0].front()) == 0);
    for (std::size_t page = 0; page < pages.size(); ++page) {
        {
            INFO("page " << page << " left for the pair");
            CHECK_FALSE(CacheCoordinatorTestAccess::DeviceLocationOf(coordinator_, 0, Key(pages[page], 0)).has_value());
        }
    }
    coordinator_.Free(owner);
}

// One slot per bucket in a parent: a tail block and its copy-in block take
// one bucket of two parents.
class ShardedTailCopyPackingTwoTest : public ShardedTailCopyTest {
protected:
    // Slot 0 is bucket 0, slot 1 bucket 1.
    ShardedTailCopyPackingTwoTest() : ShardedTailCopyTest(/*packing=*/2, /*block_granularity=*/kP, /*shard_count=*/2) {}
};

TEST_CASE_METHOD(scheduler_test::Prepared<ShardedTailCopyPackingTwoTest>,
                 "ShardedTailCopyPackingTwoTest.ATailBlockAndItsCopyInBlockShareABucketOfTwoParents") {
    // A parent of the group holds bucket 0's slot elsewhere: its bucket-1
    // hole and an empty parent's bucket-1 slot hold the pair.
    const std::vector<CacheBlockRef> held = Resident(0);
    REQUIRE(pool_.NumEmptyLcmBlocks() == 2);
    std::vector<BlockTable> owner(2);
    auto prompt = AdmitOwnerPrompt(owner, StateStep{StateStep::Kind::kKeep});
    REQUIRE(prompt);
    const CacheBlockRef& copy_in = prompt->copy_in_blocks[0].front();
    CHECK(BucketOf(owner[0].Blocks()[0]) == 1);
    CHECK(BucketOf(copy_in) == 1);
    CHECK(owner[0].Blocks()[0]->Location().lcm_block_id != copy_in->Location().lcm_block_id);
    {
        INFO("one parent opened: bucket 1's hole held the other block");
        CHECK(pool_.NumEmptyLcmBlocks() == 1);
    }
    coordinator_.Free(owner);
}

// A tail past a full page, each page two blocks: the tail is table slots 2
// and 3, published under the tail's hash at page offsets 0 and 1.
class ShardedTailCopyPastAPageTest : public ShardedTailCopyTest {
protected:
    // Slots 0 and 2 are bucket 0, slots 1 and 3 bucket 1.
    ShardedTailCopyPastAPageTest()
        : ShardedTailCopyTest(/*packing=*/4, /*block_granularity=*/kP / 2, /*shard_count=*/2) {}

    // Seven computed tokens: the full page, which this point does not
    // publish, and a three-token tail -- at a final point.
    RequestProgress FinalTailAtSeven() const {
        return RequestProgress{
            .completed_pages =
                CompletedPages{
                    .prefix_hashes = std::span<const std::string>(hashes_).first(1),
                    .first_new_prefix_page = 1,
                    .tail = TailPublication{.tail_tokens = 3, .hash = ContentHash{hashes_[1]}},
                    .owner_tail = OwnerTail::kFinal,
                    .boundary_kind = CacheBoundaryKind::kEndpoint,
                },
            .num_computed_tokens = 7,
        };
    }

    // The owner's first decode: it publishes the same point and keeps writing
    // past it, spending the copy-in blocks its prompt admission reserved.
    std::optional<AdmissionResult> AdmitOwnerDecode(std::vector<BlockTable>& owner,
                                                    std::vector<std::vector<CacheBlockRef>>& copy_in) {
        RequestProgress progress = FinalTailAtSeven();
        progress.completed_pages->owner_tail = OwnerTail::kCopiedIn;
        return AdmitForTest(coordinator_, owner, coordinator_.Prober().ProbePrefix({}),
                            GroupDemand{.extent = DenseGrowth{1}}, progress, StateStep{StateStep::Kind::kKeep}, copy_in,
                            /*copy_in_point=*/std::nullopt);
    }

    // The owner's seven-token prompt, admitted at once with the copy-in
    // blocks of its prompt end reserved.
    std::optional<AdmissionResult> AdmitOwnerPrompt(std::vector<BlockTable>& owner) {
        return AdmitForTest(coordinator_, owner, coordinator_.Prober().ProbePrefix({}),
                            GroupDemand{.extent = DenseGrowth{7}}, RequestProgress{}, StateStep{StateStep::Kind::kKeep},
                            /*copy_in_blocks=*/{}, CopyInPoint{.tokens = 7});
    }

    // The page's hash, then the tail's.
    const std::vector<std::string> hashes_ = ContentHashes({{1, 2, 3, 4}, {5, 6, 7}});
};

// Both tail slots are new to the owner's table: each takes its block and its
// copy-in block together, the two pairs in the two buckets the fit chose.
// The first decode copies each published block into its slot's copy-in block.
TEST_CASE_METHOD(scheduler_test::Prepared<ShardedTailCopyPastAPageTest>,
                 "ShardedTailCopyPastAPageTest.OwnerReservesACopyInBlockPerTailSlot") {
    std::vector<BlockTable> owner(2);
    auto prompt = AdmitOwnerPrompt(owner);
    REQUIRE(prompt);
    REQUIRE(prompt->copy_in_blocks[0].size() == 2u);
    for (std::int32_t slot : {2, 3}) {
        {
            INFO("slot " << slot);
            CHECK(BucketOf(prompt->copy_in_blocks[0][static_cast<std::size_t>(slot - 2)]) ==
                  BucketOf(owner[0].Blocks()[static_cast<std::size_t>(slot)]));
        }
    }
    {
        INFO("each pair took the emptier bucket");
        CHECK(BucketOf(owner[0].Blocks()[2]) != BucketOf(owner[0].Blocks()[3]));
    }
    const CacheBlockLocation first = owner[0].Blocks()[2]->Location();
    const CacheBlockLocation second = owner[0].Blocks()[3]->Location();

    const auto decode = AdmitOwnerDecode(owner, prompt->copy_in_blocks);
    REQUIRE(decode);
    const GroupAllocator& allocator = coordinator_.Allocator(0);
    const std::vector<std::pair<std::int32_t, std::int32_t>> copies{
        {allocator.ResolveDeviceCacheBlockId(first), allocator.ResolveCacheBlockId(*owner[0].Blocks()[2])},
        {allocator.ResolveDeviceCacheBlockId(second), allocator.ResolveCacheBlockId(*owner[0].Blocks()[3])},
    };
    CHECK(decode->pages_to_copy[0] == copies);
    CHECK(CacheCoordinatorTestAccess::DeviceLocationOf(coordinator_, 0, Key(hashes_[1], 0)) == first);
    CHECK(CacheCoordinatorTestAccess::DeviceLocationOf(coordinator_, 0, Key(hashes_[1], 0, /*page_offset=*/1)) ==
          second);
    coordinator_.Free(owner);
}

// Another request published the tail at both page offsets first: the owner
// keeps writing both its blocks, and copies neither.
TEST_CASE_METHOD(scheduler_test::Prepared<ShardedTailCopyPastAPageTest>,
                 "ShardedTailCopyPastAPageTest.OwnerKeepsItsTailBlocksWhenTheTailIsPublishedAlready") {
    std::vector<BlockTable> owner(2);
    auto prompt = AdmitOwnerPrompt(owner);
    REQUIRE(prompt);
    const CacheBlockLocation own_first = owner[0].Blocks()[2]->Location();
    const CacheBlockLocation own_second = owner[0].Blocks()[3]->Location();
    std::vector<BlockTable> other(2);
    REQUIRE(AdmitForTest(coordinator_, other, coordinator_.Prober().ProbePrefix({}),
                         GroupDemand{.extent = DenseGrowth{7}}, RequestProgress{}, StateStep{StateStep::Kind::kKeep}));
    const CacheBlockLocation canonical_first = other[0].Blocks()[2]->Location();
    const CacheBlockLocation canonical_second = other[0].Blocks()[3]->Location();
    coordinator_.CacheCompletedBlocks(other, FinalTailAtSeven(),
                                      CacheCoordinatorTestAccess::NextAccessEpoch(coordinator_));
    coordinator_.Free(other);

    const auto decode = AdmitOwnerDecode(owner, prompt->copy_in_blocks);
    REQUIRE(decode);
    CHECK(decode->pages_to_copy[0].empty());
    CHECK(owner[0].Blocks()[2]->Location() == own_first);
    CHECK(owner[0].Blocks()[3]->Location() == own_second);
    CHECK(CacheCoordinatorTestAccess::DeviceLocationOf(coordinator_, 0, Key(hashes_[1], 0)) == canonical_first);
    CHECK(CacheCoordinatorTestAccess::DeviceLocationOf(coordinator_, 0, Key(hashes_[1], 0, /*page_offset=*/1)) ==
          canonical_second);
    coordinator_.Free(owner);
}

// The same pool with group 0 unsharded: every block is in bucket 0.
class UnshardedTailCopyTest : public ShardedTailCopyTest {
protected:
    UnshardedTailCopyTest() : ShardedTailCopyTest(/*packing=*/4, /*block_granularity=*/kP, /*shard_count=*/1) {}
};

// The chunk that reaches a prompt end holds the copy-in block its first
// decode spends, so that chunk waits when the pool has no room for it -- not
// the first decode, which needs no block it did not reserve.
TEST_CASE_METHOD(scheduler_test::Prepared<UnshardedTailCopyTest>,
                 "UnshardedTailCopyTest.TheChunkReachingAPromptEndWaitsForItsCopyInBlock") {
    std::vector<std::vector<CacheBlockRef>> held = FillBucket(0);
    REQUIRE(held.size() == 12u);
    held.pop_back();
    {
        INFO("room for the tail block, not for its copy-in block");
        REQUIRE(pool_.FreeSlotsByBucket(0)[0] == 1);
    }

    std::vector<BlockTable> owner(2);
    CHECK_FALSE(AdmitOwnerPrompt(owner, StateStep{StateStep::Kind::kKeep}));
    {
        INFO("a failed admission changes nothing");
        CHECK(owner[0].NumBlocks() == 0);
    }
    {
        INFO("the same chunk fits when no admission after it keeps writing past its end");
        REQUIRE(AdmitForTest(coordinator_, owner, coordinator_.Prober().ProbePrefix({}),
                             GroupDemand{.extent = DenseGrowth{3}}, RequestProgress{},
                             StateStep{StateStep::Kind::kKeep}));
    }
    coordinator_.Free(owner);

    held.pop_back();
    const auto prompt = AdmitOwnerPrompt(owner, StateStep{StateStep::Kind::kKeep});
    REQUIRE(prompt);
    CHECK(prompt->copy_in_blocks[0].size() == 1u);
    CHECK(pool_.FreeSlotsByBucket(0)[0] == 0);
    coordinator_.Free(owner);
}

// A chunk end cut at a junction publishes the state there, under the tail's
// hash, and keeps its KV block unpublished (OwnerTail::kKept): the KV at a
// junction is cached already -- here it is not, as when that tail left both
// tiers after the probe. Such a State-only boundary is no hit, the probe
// needing the KV tail too, and it leaves like any cache once released.
TEST_CASE_METHOD(scheduler_test::Prepared<UnshardedTailCopyTest>,
                 "UnshardedTailCopyTest.AJunctionPublishesItsStateAndKeepsItsKvTail") {
    std::vector<BlockTable> owner(2);
    REQUIRE(AdmitForTest(coordinator_, owner, coordinator_.Prober().ProbePrefix({}),
                         GroupDemand{.extent = DenseGrowth{3}}, RequestProgress{},
                         StateStep{StateStep::Kind::kRotate}));
    const CacheBlockLocation kv_block = owner[0].Blocks()[0]->Location();
    const CacheBlockLocation state_block = owner[1].Blocks()[1]->Location();
    RequestProgress junction = FinalTailAtThree(/*publish_state=*/true);
    junction.completed_pages->owner_tail = OwnerTail::kKept;
    REQUIRE(AdmitForTest(coordinator_, owner, coordinator_.Prober().ProbePrefix({}),
                         GroupDemand{.extent = DenseGrowth{1}}, junction, StateStep{StateStep::Kind::kRotate}));
    {
        INFO("no KV block under the tail's hash");
        CHECK_FALSE(CachedTailBlock().has_value());
    }
    {
        INFO("the owner writes on in its KV block");
        CHECK(owner[0].Blocks()[0]->Location() == kv_block);
    }
    {
        INFO("the state is published under the tail's hash");
        CHECK(CacheCoordinatorTestAccess::DeviceLocationOf(coordinator_, 1, Key(tail_hash_, 1)) == state_block);
    }
    const PrefixProbe probe =
        coordinator_.Prober().ProbePromptPrefix(PromptPrefix{.prefix_hashes = {}, .tokens = prompt_, .max_tokens = 3});
    {
        INFO("no hit at the tail without its KV");
        CHECK(probe.device.num_common_tokens == 0);
    }
    coordinator_.Free(owner);

    // A prompt that needs all three parents -- two State blocks (live +
    // checkpoint) and a KV block -- takes the checkpoint's.
    std::vector<BlockTable> other(2);
    REQUIRE(AdmitForTest(coordinator_, other, coordinator_.Prober().ProbePrefix({}),
                         GroupDemand{.extent = DenseGrowth{3}}, RequestProgress{},
                         StateStep{.kind = StateStep::Kind::kRotate, .checkpoint = true}));
    CHECK_FALSE(CacheCoordinatorTestAccess::DeviceLocationOf(coordinator_, 1, Key(tail_hash_, 1)).has_value());
    coordinator_.Free(other);
}

TEST_CASE_METHOD(scheduler_test::Prepared<UnshardedTailCopyTest>,
                 "UnshardedTailCopyTest.OwnerCopiesInWhenItsAdmissionEvictsTheTailPublishedFirst") {
    std::vector<BlockTable> owner(2);
    auto prompt = AdmitOwnerPrompt(owner, StateStep{StateStep::Kind::kKeep});
    REQUIRE(prompt);
    const CacheBlockLocation own = owner[0].Blocks()[0]->Location();
    std::vector<BlockTable> other(2);
    REQUIRE(AdmitForTest(coordinator_, other, 3));
    coordinator_.CacheCompletedBlocks(other, FinalTailAtThree(/*publish_state=*/true),
                                      CacheCoordinatorTestAccess::NextAccessEpoch(coordinator_));
    coordinator_.Free(other);
    REQUIRE(pool_.NumEmptyLcmBlocks() == 1);

    // The owner's State group shapes its two slots: the tail's checkpoint
    // leaves, and the tail with it.
    const auto decode = AdmitOwnerDecode(owner, /*publish_state=*/false, prompt->copy_in_blocks,
                                         StateStep{.kind = StateStep::Kind::kRotate, .checkpoint = true});
    REQUIRE(decode);
    REQUIRE(decode->pages_to_copy[0].size() == 1u);
    CHECK(decode->pages_to_copy[0].front().first == coordinator_.Allocator(0).ResolveDeviceCacheBlockId(own));
    {
        INFO("the owner's block is published at the tail");
        CHECK(CachedTailBlock() == own);
    }
    coordinator_.Free(owner);
}

// ---------------------------------------------------------------------------
// Tail publication: the partial page at a final frontier is published under
// hash@T beside the full pages, and the entries of one tail live and die as
// a unit across groups.
// ---------------------------------------------------------------------------
class TailPublicationTest : public scheduler_test::Fixture {
protected:
    static constexpr std::int32_t kP = 4;
    // Group 0: full attention with 2-token blocks (two blocks per page);
    // group 1: full attention with 4-token blocks; group 2: a sliding window
    // of 3 tokens over 2-token blocks (lookback of one block).
    TailPublicationTest() : TailPublicationTest(/*with_host=*/false, /*write_back_evictions=*/false) {}
    // with_host gives the coordinator a Host tier of the same shape, which
    // only the test itself feeds; write_back_evictions (which needs it) the
    // write-back policy's eviction, with its collection of dead entries.
    TailPublicationTest(bool with_host, bool write_back_evictions)
        : pool_(/*num_lcm_blocks=*/64, {1, 1, 1}),
          host_pool_(/*num_lcm_blocks=*/64, {1, 1, 1}),
          coordinator_{MakeCoordinator(
              std::vector<CacheGroupSpec>{
                  CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
                  CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
                  CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                                 .sliding_window = 3,
                                 .cache_blocks_per_lcm_block = 1,
                                 .block_granularity = 2},
              },
              kP, pool_, /*enable_l3_storage=*/false, with_host ? &host_pool_ : nullptr, /*disk_pool=*/nullptr,
              /*snapshot_pool=*/nullptr,
              /*stream_device_cache_to_host=*/false, write_back_evictions, /*checkpoint_retention_requests=*/0)} {}

    // Admits a request over `tokens` and publishes everything below
    // num_computed_tokens as a final frontier. Returns the tail published.
    TailPublication PublishFinal(std::vector<BlockTable>& tables, const std::vector<std::int32_t>& tokens,
                                 std::int32_t num_computed_tokens) {
        CHECK(AdmitForTest(coordinator_, tables, static_cast<std::int32_t>(tokens.size())));
        const std::int32_t full_pages = num_computed_tokens / kP;
        std::vector<std::vector<std::int32_t>> pages;
        for (std::int32_t page = 0; page < full_pages; ++page) {
            pages.emplace_back(tokens.begin() + page * kP, tokens.begin() + (page + 1) * kP);
        }
        hashes_ = ContentHashes(pages);
        const std::int32_t tail_tokens = num_computed_tokens - full_pages * kP;
        TailPublication tail{
            .tail_tokens = tail_tokens,
            .hash = ContentHash{HashPrefixPage(
                token_span(tokens.data() + full_pages * kP, static_cast<std::size_t>(tail_tokens)),
                hashes_.empty() ? std::string{} : hashes_.back())},
        };
        const RequestProgress progress{
            .completed_pages = CompletedPages{.prefix_hashes = hashes_,
                                              .first_new_prefix_page = 0,
                                              .tail = tail,
                                              .owner_tail = OwnerTail::kFinal},
            .num_computed_tokens = num_computed_tokens,
        };
        coordinator_.CacheCompletedBlocks(tables, progress, CacheCoordinatorTestAccess::NextAccessEpoch(coordinator_));
        return tail;
    }

    // Nine requests sharing page 0 end at nine different offsets of page 1:
    // nine tails under one prior, so the ninth drops the first. before_ninth
    // sees the first eight tails just before the ninth is published, to pin
    // or store what the test needs then.
    std::vector<TailPublication> PublishNineTails(
        const std::function<void(const std::vector<TailPublication>&)>& before_ninth) {
        std::vector<TailPublication> tails;
        for (std::int32_t extra = 1; extra <= TailTable::kMaxTailsPerPrior + 1; ++extra) {
            std::vector<std::int32_t> tokens = MakeTokens(kP);
            for (std::int32_t i = 0; i < 3; ++i) {
                tokens.push_back(1000 * extra + i);
            }
            if (extra == TailTable::kMaxTailsPerPrior + 1) {
                before_ninth(tails);
            }
            std::vector<BlockTable> tables(3);
            tails.push_back(PublishFinal(tables, tokens, /*num_computed_tokens=*/kP + 3));
            coordinator_.Free(tables);
        }
        return tails;
    }

    bool Cached(std::uint32_t group, const std::string& hash, std::int32_t offset) const {
        return coordinator_.GroupPrefixIndex(static_cast<std::int32_t>(group))
            .Contains(pool_, Key(hash, group, offset));
    }

    BlockPool pool_;
    BlockPool host_pool_;
    CacheCoordinator coordinator_;
    std::vector<std::string> hashes_;
};

TEST_CASE_METHOD(scheduler_test::Prepared<TailPublicationTest>,
                 "TailPublicationTest.BoundaryKeyEnumerationPreservesBorrowedKeysAndNamespaces") {
    CacheKey boundary{
        .namespace_id = 7, .group_id = 99, .content_hash = ContentHash{std::string(64, 'h')}, .page_offset = 99};
    const CacheKey original = boundary;
    std::vector<CacheKey> borrowed;
    coordinator_.Store().ForEachBoundaryKey(boundary, /*tail_tokens=*/3, [&](std::size_t group, const CacheKey& key) {
        CHECK(key.group_id == group);
        CHECK(key.namespace_id == original.namespace_id);
        CHECK(key.content_hash == original.content_hash);
        borrowed.push_back(key);
    });
    CHECK(boundary == original);
    REQUIRE_FALSE(borrowed.empty());

    std::vector<CacheKey> temporary;
    coordinator_.Store().ForEachBoundaryKey(
        CacheKey{.namespace_id = original.namespace_id, .content_hash = original.content_hash}, /*tail_tokens=*/3,
        [&](std::size_t, const CacheKey& key) { temporary.push_back(key); });
    CHECK(temporary == borrowed);
}

TEST_CASE_METHOD(scheduler_test::Prepared<TailPublicationTest>,
                 "TailPublicationTest.PublishesThePartialPageUnderHashAtT") {
    std::vector<BlockTable> tables(3);
    // 11 computed tokens: two full pages, then rows [8, 11) of page 2.
    const TailPublication tail = PublishFinal(tables, MakeTokens(12), /*num_computed_tokens=*/11);
    REQUIRE(tail.tail_tokens == 3);
    REQUIRE(hashes_.size() == 2u);
    CHECK(coordinator_.NumTailEntries() == 1u);
    // Group 0 (g = 2): blocks [8,10) and the partial [10,11) -> offsets 0, 1.
    CHECK(Cached(0, tail.hash.ToString(), 0));
    CHECK(Cached(0, tail.hash.ToString(), 1));
    CHECK_FALSE(Cached(0, tail.hash.ToString(), 2));
    // Group 1 (g = 4): the single partial block.
    CHECK(Cached(1, tail.hash.ToString(), 0));
    CHECK_FALSE(Cached(1, tail.hash.ToString(), 1));
    // Group 2 (sliding, W = 3): the window behind 11 is rows [9, 11), which
    // the two tail blocks [8, 10) and [10, 11) hold -- one block more than a
    // page-aligned boundary's lookback.
    CHECK(Cached(2, tail.hash.ToString(), 1));
    CHECK(Cached(2, tail.hash.ToString(), 0));
    {
        INFO("the full pages are published as before");
        CHECK(Cached(0, hashes_[1], 1));
    }
    CHECK(coordinator_.Store().TailBlocksFor(0, 3) == 2);
    CHECK(coordinator_.Store().TailBlocksFor(1, 3) == 1);
    CHECK(coordinator_.Store().DeviceBoundaryResidency(Key(tail.hash.ToString(), 0), tail.tail_tokens) ==
          CacheStore::BoundaryResidency::kComplete);
    coordinator_.Free(tables);
}

TEST_CASE_METHOD(scheduler_test::Prepared<TailPublicationTest>,
                 "TailPublicationTest.AnAlignedFrontierPublishesNoTail") {
    std::vector<BlockTable> tables(3);
    REQUIRE(AdmitForTest(coordinator_, tables, 8));
    const std::vector<std::string> hashes = ContentHashes({{1, 2, 3, 4}, {5, 6, 7, 8}});
    CacheCompletedBlocksForTest(coordinator_, tables, hashes, CacheCoordinatorTestAccess::NextAccessEpoch(coordinator_),
                                /*first_new_prefix_page=*/0, /*num_computed_tokens=*/8, CacheBoundaryKind::kEndpoint,
                                /*stream_completed_to_host=*/false, /*publish_state=*/false);
    CHECK(coordinator_.NumTailEntries() == 0u);
    coordinator_.Free(tables);
}

TEST_CASE_METHOD(scheduler_test::Prepared<TailPublicationTest>,
                 "TailPublicationTest.EvictingOneTailBlockTakesItsCompanionsAndPrunesTheTable") {
    std::vector<BlockTable> tables(3);
    const TailPublication tail = PublishFinal(tables, MakeTokens(12), /*num_computed_tokens=*/11);
    coordinator_.Free(tables);  // cache-only: every tail block is evictable
    REQUIRE(coordinator_.NumTailEntries() == 1u);

    // Evicting group 1's partial block through the planner's path takes group
    // 0's two blocks and the sliding group's two blocks with it: a tail is
    // usable only whole.
    CacheBlockLocation location{};
    {
        const CacheBlockRef victim = coordinator_.GroupPrefixIndex(1).Find(pool_, Key(tail.hash.ToString(), 1, 0));
        REQUIRE(static_cast<bool>(victim));
        location = victim->Location();
    }
    REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(coordinator_, 1, location));
    CHECK_FALSE(Cached(0, tail.hash.ToString(), 0));
    CHECK_FALSE(Cached(0, tail.hash.ToString(), 1));
    CHECK_FALSE(Cached(2, tail.hash.ToString(), 1));
    CHECK_FALSE(Cached(2, tail.hash.ToString(), 0));
    // The victim and its four companions count under the same reason; there
    // is no Host tier to hold any of them.
    const CacheEvictor::DeviceEvictionCounts& evicted = coordinator_.DeviceEvictions().admission;
    CHECK(evicted.blocks == 5u);
    CHECK(evicted.host_resident == 0u);
    {
        INFO("no tier holds the hash any more");
        CHECK(coordinator_.NumTailEntries() == 0u);
    }
    {
        INFO("the full pages stay");
        CHECK(Cached(0, hashes_[1], 0));
    }
    CHECK(coordinator_.Store().DeviceBoundaryResidency(Key(tail.hash.ToString(), 0), tail.tail_tokens) ==
          CacheStore::BoundaryResidency::kNone);
}

// A companion pinned through a tail's cascade stays; once released it is the
// tail's last Device entry, and evicting it takes nothing else but the hint.
TEST_CASE_METHOD(scheduler_test::Prepared<TailPublicationTest>,
                 "TailPublicationTest.ACompanionPinnedThroughTheCascadeLaterLeavesAloneWithTheHint") {
    std::vector<BlockTable> tables(3);
    const TailPublication tail = PublishFinal(tables, MakeTokens(12), /*num_computed_tokens=*/11);
    coordinator_.Free(tables);
    CacheBlockRef pinned = coordinator_.GroupPrefixIndex(0).Find(pool_, Key(tail.hash.ToString(), 0, 0));
    REQUIRE(static_cast<bool>(pinned));
    CacheBlockLocation victim{};
    {
        const CacheBlockRef block = coordinator_.GroupPrefixIndex(1).Find(pool_, Key(tail.hash.ToString(), 1, 0));
        REQUIRE(static_cast<bool>(block));
        victim = block->Location();
    }
    REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(coordinator_, 1, victim));
    {
        INFO("pinned");
        CHECK(Cached(0, tail.hash.ToString(), 0));
    }
    CHECK_FALSE(Cached(0, tail.hash.ToString(), 1));
    CHECK_FALSE(Cached(2, tail.hash.ToString(), 0));
    CHECK_FALSE(Cached(2, tail.hash.ToString(), 1));
    CHECK(coordinator_.DeviceEvictions().admission.blocks == 4u);
    {
        INFO("the pinned entry keeps the hint");
        CHECK(coordinator_.NumTailEntries() == 1u);
    }

    const CacheBlockLocation last = pinned->Location();
    pinned.reset();
    REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(coordinator_, 0, last));
    CHECK_FALSE(Cached(0, tail.hash.ToString(), 0));
    CHECK(coordinator_.DeviceEvictions().admission.blocks == 5u);
    CHECK(coordinator_.NumTailEntries() == 0u);
    {
        INFO("the full pages stay");
        CHECK(Cached(0, hashes_[1], 0));
    }
    CHECK(Cached(1, hashes_[1], 0));
}

// A sliding group's acceptance is not monotone in T: it can hold the lookback
// behind a tail while the lookback behind the page boundary below it is gone.
// The probe judges it per candidate, so the tail stays resumable.
TEST_CASE_METHOD(scheduler_test::Prepared<TailPublicationTest>,
                 "TailPublicationTest.ASlidingGroupMissingThePageLookbackStillResumesAtTheTail") {
    std::vector<BlockTable> tables(3);
    const std::vector<std::int32_t> tokens = MakeTokens(12);
    const TailPublication tail = PublishFinal(tables, tokens, /*num_computed_tokens=*/11);
    coordinator_.Free(tables);
    // The sliding group (W=3 over 2-token blocks) needs the rows [T-2, T)
    // behind a boundary: behind the tail at 11 the blocks [8, 10) and
    // [10, 11), behind the page boundary 8 the block [6, 8). Evict the
    // latter alone.
    CacheBlockLocation location{};
    {
        const CacheBlockRef victim = coordinator_.GroupPrefixIndex(2).Find(pool_, Key(hashes_[1], 2, 1));
        REQUIRE(static_cast<bool>(victim));
        location = victim->Location();
    }
    REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(coordinator_, 2, location));
    CHECK(Cached(2, tail.hash.ToString(), 1));

    const PrefixProbe probe = coordinator_.Prober().ProbePromptPrefix(
        PromptPrefix{.prefix_hashes = hashes_, .tokens = tokens, .max_tokens = 11});
    CHECK(probe.device.num_common_tokens == 11);
    REQUIRE(probe.device.tail.has_value());
    CHECK(probe.device.tail->hash == tail.hash);
    CHECK(probe.device.tail->per_group[2].hits == (std::vector<std::uint8_t>{1, 1}));

    // Below the tail the page boundary 8 is not resumable for the sliding
    // group, and a sliding group publishes only its newest boundary's
    // lookback, so nothing below 8 is resumable either.
    const PrefixProbe below = coordinator_.Prober().ProbePromptPrefix(
        PromptPrefix{.prefix_hashes = hashes_, .tokens = tokens, .max_tokens = 10});
    CHECK(below.device.num_common_tokens == 0);
}

// Oracle: whatever the page size P, the block size g and the window W, a
// prompt resuming at an unaligned T must hold, in the sliding group, every
// block that intersects the window [T - W + 1, T) the first query after T
// attends -- the owner published them and the hitter claimed (or copied)
// them; blocks below the window stay holes.
TEST_CASE("SlidingWindowOracleTest.AHitterHoldsEveryBlockOfTheWindowBehindAnUnalignedBoundary") {
    std::mt19937 rng{11};
    for (std::int32_t trial = 0; trial < 160; ++trial) {
        const std::int32_t g = std::array{1, 2, 4}[rng() % 3];
        const std::int32_t P = g * static_cast<std::int32_t>(1 + rng() % 4);
        const std::int32_t W = 2 + static_cast<std::int32_t>(rng() % (3 * P));
        BlockPool pool(/*num_lcm_blocks=*/512, {1, 1});
        CacheCoordinator coord = MakeCoordinator(
            std::vector<CacheGroupSpec>{
                CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = P},
                CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                               .sliding_window = W,
                               .cache_blocks_per_lcm_block = 1,
                               .block_granularity = g},
            },
            P, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
            /*snapshot_pool=*/nullptr,
            /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
        // The owner computes L tokens and publishes its frontier T < L as a
        // final point, T unaligned.
        const std::int32_t T = P + 1 + static_cast<std::int32_t>(rng() % (3 * P));
        if (T % P == 0) {
            continue;
        }
        const std::int32_t L = T + 1 + static_cast<std::int32_t>(rng() % P);
        const std::vector<std::int32_t> tokens = MakeTokens(L, 1000 * (trial + 1));
        std::vector<BlockTable> owner(2);
        REQUIRE(AdmitForTest(coord, owner, L));
        std::vector<std::vector<std::int32_t>> pages;
        for (std::int32_t page = 0; page < T / P; ++page) {
            pages.emplace_back(tokens.begin() + page * P, tokens.begin() + (page + 1) * P);
        }
        const std::vector<std::string> hashes = ContentHashes(pages);
        const std::int32_t tail_tokens = T % P;
        const TailPublication tail{
            .tail_tokens = tail_tokens,
            .hash = ContentHash{HashPrefixPage(
                token_span(tokens.data() + (T / P) * P, static_cast<std::size_t>(tail_tokens)),
                hashes.empty() ? std::string{} : hashes.back())},
        };
        const RequestProgress progress{
            .completed_pages = CompletedPages{.prefix_hashes = hashes, .first_new_prefix_page = 0, .tail = tail},
            .num_computed_tokens = T,
        };
        coord.CacheCompletedBlocks(owner, progress, CacheCoordinatorTestAccess::NextAccessEpoch(coord));
        coord.Free(owner);

        // A prompt sharing exactly T tokens resumes there.
        std::vector<std::int32_t> prompt(tokens.begin(), tokens.begin() + T);
        prompt.push_back(7);
        const PrefixProbe probe =
            coord.Prober().ProbePromptPrefix(PromptPrefix{.prefix_hashes = hashes, .tokens = prompt, .max_tokens = T});
        {
            INFO("P=" << P << " g=" << g << " W=" << W << " T=" << T);
            REQUIRE(probe.device.num_common_tokens == T);
        }
        std::vector<BlockTable> hitter(2);
        {
            INFO("P=" << P << " g=" << g << " W=" << W << " T=" << T);
            REQUIRE(AdmitForTest(coord, hitter, PrefixProbe{probe}, GroupDemand{.extent = DenseGrowth{1}}));
        }
        const std::span<const CacheBlockRef> row = hitter[1].Blocks();
        const std::int32_t first_window_row = std::max(0, T - W + 1);
        for (std::int32_t block = 0; block * g < T; ++block) {
            const std::int32_t block_end = std::min((block + 1) * g, T);
            const bool in_window = block_end > first_window_row;
            REQUIRE(static_cast<std::size_t>(block) < row.size());
            {
                INFO("P=" << P << " g=" << g << " W=" << W << " T=" << T << " block " << block);
                CHECK(static_cast<bool>(row[static_cast<std::size_t>(block)]) == in_window);
            }
        }
        coord.Free(hitter);
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<TailPublicationTest>,
                 "TailPublicationTest.CapDropsTheLeastRecentlyUsedTailUnderOnePriorWithItsBlocks") {
    // Nine requests sharing page 0 and ending at nine different offsets of
    // page 1 publish nine tails under the same prior; the first tail is hit
    // by a probe before the ninth arrives.
    std::vector<std::vector<BlockTable>> tables;
    std::vector<TailPublication> tails;
    std::vector<std::vector<std::int32_t>> streams;
    for (std::int32_t extra = 1; extra <= TailTable::kMaxTailsPerPrior + 1; ++extra) {
        std::vector<std::int32_t> tokens = MakeTokens(kP);
        for (std::int32_t i = 0; i < 3; ++i) {
            tokens.push_back(1000 * extra + i);
        }
        if (extra == TailTable::kMaxTailsPerPrior + 1) {
            const auto hit = CacheCoordinatorTestAccess::MatchPromptPrefix(
                coordinator_, PromptPrefix{.prefix_hashes = hashes_, .tokens = streams.front(), .max_tokens = kP + 3});
            {
                INFO("the first tail is a hit");
                REQUIRE(hit.device.num_common_tokens == kP + 3);
            }
        }
        tables.emplace_back(3);
        tails.push_back(PublishFinal(tables.back(), tokens, /*num_computed_tokens=*/kP + 3));
        streams.push_back(std::move(tokens));
        coordinator_.Free(tables.back());
    }
    CHECK(coordinator_.NumTailEntries() == static_cast<std::size_t>(TailTable::kMaxTailsPerPrior));
    CHECK(coordinator_.TailCapEvictions() == 1);
    {
        INFO("the hit kept the first tail");
        CHECK(Cached(0, tails.front().hash.ToString(), 0));
    }
    {
        INFO("the least recently used tail's blocks left the index");
        CHECK_FALSE(Cached(0, tails[1].hash.ToString(), 0));
    }
    CHECK_FALSE(Cached(1, tails[1].hash.ToString(), 0));
    CHECK_FALSE(Cached(2, tails[1].hash.ToString(), 1));
    CHECK_FALSE(Cached(0, tails[1].hash.ToString(), 1));
    CHECK_FALSE(Cached(2, tails[1].hash.ToString(), 0));
    // The cap evicts the dropped tail's blocks itself: the three rows [4, 7)
    // in two blocks of group 0, one of group 1, and two of the sliding group
    // (its window behind 7 starts at row 5).
    CHECK(coordinator_.DeviceEvictions().tail_cap.blocks == 5u);
    {
        INFO("the pool never ran short");
        CHECK(coordinator_.DeviceEvictions().admission.blocks == 0u);
    }
    for (std::size_t i = 2; i < tails.size(); ++i) {
        {
            INFO("tail " << i);
            CHECK(Cached(0, tails[i].hash.ToString(), 0));
        }
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<TailPublicationTest>,
                 "TailPublicationTest.CapCountsOnlyTheBlocksItEvictsAndLeavesAPinnedCompanionIndexed") {
    // The ninth tail drops the first, whose first block in group 0 is still
    // referenced, as a request table would hold it.
    CacheBlockRef pinned;
    const std::vector<TailPublication> tails = PublishNineTails([&](const std::vector<TailPublication>& published) {
        pinned = coordinator_.GroupPrefixIndex(0).Find(pool_, Key(published.front().hash.ToString(), 0, 0));
    });
    REQUIRE(static_cast<bool>(pinned));
    CHECK(coordinator_.TailCapEvictions() == 1);
    {
        INFO("the pinned companion stays indexed");
        CHECK(Cached(0, tails.front().hash.ToString(), 0));
    }
    CHECK_FALSE(Cached(0, tails.front().hash.ToString(), 1));
    CHECK_FALSE(Cached(1, tails.front().hash.ToString(), 0));
    CHECK_FALSE(Cached(2, tails.front().hash.ToString(), 0));
    CHECK_FALSE(Cached(2, tails.front().hash.ToString(), 1));
    // Only the blocks the cap evicted count: group 0's second block, but not
    // its pinned first one.
    CHECK(coordinator_.DeviceEvictions().tail_cap.blocks == 4u);
    {
        INFO("the pool never ran short");
        CHECK(coordinator_.DeviceEvictions().admission.blocks == 0u);
    }

    // Released, it is an ordinary cache entry, left to the eviction order:
    // without write-back nothing collects dead entries.
    pinned.reset();
    coordinator_.CollectDeadEntries();
    CHECK(Cached(0, tails.front().hash.ToString(), 0));
}

// The tail cap with a Host tier: a dropped tail can never be matched again,
// so its Host entries leave with its Device blocks.
class TailCapHostTest : public TailPublicationTest {
protected:
    TailCapHostTest() : TailPublicationTest(/*with_host=*/true, /*write_back_evictions=*/false) {}

    // Copies every Device entry of a published tail to the Host, as a
    // write-through store's ACK publishes it. Returns how many it copied.
    std::int32_t StoreOnHost(const TailPublication& tail) {
        std::int32_t stored = 0;
        coordinator_.Store().ForEachBoundaryKey(
            CacheKey{.content_hash = tail.hash}, tail.tail_tokens, [&](std::size_t i, const CacheKey& key) {
                if (!coordinator_.GroupPrefixIndex(static_cast<std::int32_t>(i)).Contains(pool_, key)) {
                    return;
                }
                CacheBlockRef block = host_pool_.AcquireBlock(key.group_id);
                coordinator_.Host().CacheHostBlock(block, key, std::nullopt);
                ++stored;
            });
        return stored;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<TailCapHostTest>, "TailCapHostTest.CapDropsTheTailsHostEntriesToo") {
    // The two oldest tails are on the Host before the ninth arrives.
    const std::vector<TailPublication> tails = PublishNineTails([&](const std::vector<TailPublication>& published) {
        {
            INFO("two, one and two blocks in groups 0, 1 and 2");
            CHECK(StoreOnHost(published[0]) == 5);
        }
        CHECK(StoreOnHost(published[1]) == 5);
    });
    CHECK(coordinator_.TailCapEvictions() == 1);
    CHECK(coordinator_.NumTailEntries() == static_cast<std::size_t>(TailTable::kMaxTailsPerPrior));
    {
        INFO("only the second tail's five Host entries are left");
        CHECK(coordinator_.Host().NumHostCachedBlocks() == 5);
    }
    coordinator_.Store().ForEachBoundaryKey(
        CacheKey{.content_hash = tails[0].hash}, tails[0].tail_tokens, [&](std::size_t, const CacheKey& key) {
            {
                INFO("group " << key.group_id);
                CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(key));
            }
            {
                INFO("group " << key.group_id);
                CHECK_FALSE(Cached(key.group_id, tails[0].hash.ToString(), key.page_offset));
            }
        });
    coordinator_.Store().ForEachBoundaryKey(CacheKey{.content_hash = tails[1].hash}, tails[1].tail_tokens,
                                            [&](std::size_t, const CacheKey& key) {
                                                {
                                                    INFO("group " << key.group_id);
                                                    CHECK(coordinator_.Host().ContainsHostCachedBlock(key));
                                                }
                                            });
    // Each entry leaves after the Device's, so none is Device-resident.
    CHECK(coordinator_.Evictor().HostEvictions().tail_cap.blocks == 5u);
    CHECK(coordinator_.Evictor().HostEvictions().tail_cap.device_resident == 0u);
    {
        INFO("the Device side is unchanged");
        CHECK(coordinator_.DeviceEvictions().tail_cap.blocks == 5u);
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<TailCapHostTest>, "TailCapHostTest.CapLeavesAPinnedHostEntryOfTheTail") {
    // The two oldest tails are on the Host before the ninth arrives, and a
    // load-back reads the first one's group 0 block.
    CacheBlockRef held;
    const std::vector<TailPublication> tails = PublishNineTails([&](const std::vector<TailPublication>& published) {
        CHECK(StoreOnHost(published[0]) == 5);
        CHECK(StoreOnHost(published[1]) == 5);
        held = coordinator_.Store().AcquireHostCachedBlock(Key(published[0].hash.ToString(), 0));
    });
    REQUIRE(static_cast<bool>(held));
    CHECK(coordinator_.TailCapEvictions() == 1);
    {
        INFO("the load-back's source stays");
        CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(tails[0].hash.ToString(), 0)));
    }
    CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(tails[0].hash.ToString(), 0, /*page_offset=*/1)));
    CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(tails[0].hash.ToString(), 1)));
    CHECK(coordinator_.Host().NumHostCachedBlocks() == 6);
    {
        INFO("only the unpinned ones count: 1, 1 and 2");
        CHECK(coordinator_.Evictor().HostEvictions().tail_cap.blocks == 4u);
    }
    held.reset();
    {
        INFO("an ordinary entry again");
        CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(tails[0].hash.ToString(), 0)));
    }
}

// The tail cap under the write-back policy: what it leaves of a dropped tail
// because a block was in use is a dead entry, which no probe enumerates.
class TailCapWriteBackTest : public TailPublicationTest {
protected:
    TailCapWriteBackTest() : TailPublicationTest(/*with_host=*/true, /*write_back_evictions=*/true) {}
};

// CapCountsOnlyTheBlocksItEvictsAndLeavesAPinnedCompanionIndexed when writing
// back: the pinned companion waits, and the first collection once it is
// released takes it and the tail's node; nothing else is dead.
TEST_CASE_METHOD(scheduler_test::Prepared<TailCapWriteBackTest>,
                 "TailCapWriteBackTest.ACappedTailLeftoverIsCollectedOnceUnpinned") {
    CacheBlockRef pinned;
    const std::vector<TailPublication> tails = PublishNineTails([&](const std::vector<TailPublication>& published) {
        pinned = coordinator_.GroupPrefixIndex(0).Find(pool_, Key(published.front().hash.ToString(), 0, 0));
    });
    REQUIRE(static_cast<bool>(pinned));
    REQUIRE(coordinator_.TailCapEvictions() == 1);
    REQUIRE(Cached(0, tails.front().hash.ToString(), 0));
    const BoundaryTree& tree = CacheCoordinatorTestAccess::BoundaryTreeOf(coordinator_);
    const CacheEvictor::DeviceEvictionCounts& collected = coordinator_.DeviceEvictions().dead_entry_collection;

    coordinator_.CollectDeadEntries();
    {
        INFO("still in use");
        CHECK(Cached(0, tails.front().hash.ToString(), 0));
    }
    CHECK(collected.blocks == 0u);

    pinned.reset();
    coordinator_.CollectDeadEntries();
    CHECK_FALSE(Cached(0, tails.front().hash.ToString(), 0));
    CHECK(tree.Find(tails.front().hash) == nullptr);
    {
        INFO("the pinned companion alone");
        CHECK(collected.blocks == 1u);
    }
    CHECK(collected.host_resident == 0u);
    for (std::size_t i = 1; i < tails.size(); ++i) {
        {
            INFO("tail " << i);
            CHECK(Cached(0, tails[i].hash.ToString(), 0));
        }
    }
    {
        INFO("the prior page");
        CHECK(Cached(0, hashes_[0], 0));
    }
    CHECK(coordinator_.NumTailEntries() == static_cast<std::size_t>(TailTable::kMaxTailsPerPrior));
}

// The same leftover, never collected: an admission takes it as the oldest
// victim. No probe enumerates a tail without its hint, so it is not written
// back (a dead entry, not written back); the next victim, the second tail, is.
TEST_CASE_METHOD(scheduler_test::Prepared<TailCapWriteBackTest>, "TailCapWriteBackTest.ACappedTailIsNotWrittenBack") {
    CacheBlockRef pinned;
    const std::vector<TailPublication> tails = PublishNineTails([&](const std::vector<TailPublication>& published) {
        pinned = coordinator_.GroupPrefixIndex(0).Find(pool_, Key(published.front().hash.ToString(), 0, 0));
    });
    REQUIRE(Cached(0, tails.front().hash.ToString(), 0));
    pinned.reset();
    // One block per group, none free.
    const std::vector<CacheBlockRef> held = pool_.AcquireBlocks(0, pool_.NumEmptyLcmBlocks());
    std::vector<BlockTable> tables(3);
    REQUIRE(AdmitForTest(coordinator_, tables, 2));
    coordinator_.Free(tables);

    CHECK_FALSE(Cached(0, tails.front().hash.ToString(), 0));
    CHECK(coordinator_.DeadEntriesNotWrittenBack() == 1u);
    std::vector<CacheKey> recorded;
    for (CacheEvictor::EvictedSegment& segment : coordinator_.TakeEvictedSegments()) {
        for (const CacheEvictor::EvictedBlock& member : segment.members) {
            recorded.push_back(member.key);
        }
        // The plan's drain finds no Host room for it.
        coordinator_.Host().SettleEvictedSegment(std::move(segment), /*placed_on_host=*/false);
    }
    {
        INFO("the second tail's two, one and two blocks");
        CHECK(recorded.size() == 5u);
    }
    const BoundaryTree& tree = CacheCoordinatorTestAccess::BoundaryTreeOf(coordinator_);
    for (const CacheKey& key : recorded) {
        CHECK(key.content_hash == tails[1].hash);
        if (const BoundaryTree::Node* node = tree.Find(key.content_hash)) {
            {
                INFO("no store holds it once settled");
                CHECK(node->PendingHostStores() == 0);
            }
        }
    }
}

// ACappedTailIsNotWrittenBack under the empty prior, with the first tail's
// node started by a Host entry (an L3 GET's) before the tail's publication:
// that publication has no parent to link the node to, but gives it its
// boundary, so the admission still finds the capped tail dead.
TEST_CASE_METHOD(scheduler_test::Prepared<TailCapWriteBackTest>,
                 "TailCapWriteBackTest.ACappedTailWhoseNodeAHostEntryStartedIsNotWrittenBack") {
    const BoundaryTree& tree = CacheCoordinatorTestAccess::BoundaryTreeOf(coordinator_);
    std::vector<TailPublication> tails;
    CacheBlockRef pinned;
    for (std::int32_t extra = 1; extra <= TailTable::kMaxTailsPerPrior + 1; ++extra) {
        const std::vector<std::int32_t> tokens{1000 * extra, 1000 * extra + 1, 1000 * extra + 2};
        if (extra == 1) {
            CacheBlockRef block = host_pool_.AcquireBlock(1);
            coordinator_.Host().CacheHostBlock(block, Key(HashPrefixPage(token_span(tokens), std::string{}), 1),
                                               std::nullopt);
        }
        if (extra == TailTable::kMaxTailsPerPrior + 1) {
            pinned = coordinator_.GroupPrefixIndex(0).Find(pool_, Key(tails.front().hash.ToString(), 0, 0));
        }
        std::vector<BlockTable> tables(3);
        tails.push_back(PublishFinal(tables, tokens, /*num_computed_tokens=*/3));
        coordinator_.Free(tables);
        if (extra == 1) {
            const BoundaryTree::Node* node = tree.Find(tails.front().hash);
            REQUIRE(node != nullptr);
            CHECK(node->parent == nullptr);
            CHECK(node->boundary_tokens == 3);
            CHECK(node->tail_tokens == 3);
        }
    }
    REQUIRE(coordinator_.TailCapEvictions() == 1);
    REQUIRE(Cached(0, tails.front().hash.ToString(), 0));
    pinned.reset();
    // One block per group, none free.
    const std::vector<CacheBlockRef> held = pool_.AcquireBlocks(0, pool_.NumEmptyLcmBlocks());
    std::vector<BlockTable> tables(3);
    REQUIRE(AdmitForTest(coordinator_, tables, 2));
    coordinator_.Free(tables);

    CHECK_FALSE(Cached(0, tails.front().hash.ToString(), 0));
    CHECK(coordinator_.DeadEntriesNotWrittenBack() == 1u);
    for (CacheEvictor::EvictedSegment& segment : coordinator_.TakeEvictedSegments()) {
        for (const CacheEvictor::EvictedBlock& member : segment.members) {
            {
                INFO("the capped tail is not recorded");
                CHECK(member.key.content_hash != tails.front().hash);
            }
        }
        // The plan's drain finds no Host room for it.
        coordinator_.Host().SettleEvictedSegment(std::move(segment), /*placed_on_host=*/false);
    }
}

// A write-back of a tail is in flight when the cap drops the tail; the Host
// held one of its blocks already, and a load is reading that entry. The cap
// queues the tail, but the collection of that plan finds it still on its way
// to the Host, not dead. The settlement cancels the tail and cannot evict the
// entry in use -- without State groups no checkpoint boundary flips and the
// tail's node stays, so nothing but the settlement itself queues it again --
// and the first collection once the load let go takes it.
TEST_CASE_METHOD(scheduler_test::Prepared<TailCapWriteBackTest>,
                 "TailCapWriteBackTest.ACancelledTailInUseIsCollectedOnceReleased") {
    TierTransferManager transfers{coordinator_};
    std::vector<std::int32_t> tokens = MakeTokens(kP);
    for (std::int32_t i = 0; i < 3; ++i) {
        tokens.push_back(1000 + i);
    }
    std::vector<BlockTable> tables(3);
    const TailPublication tail = PublishFinal(tables, tokens, /*num_computed_tokens=*/kP + 3);
    coordinator_.Free(tables);
    {
        CacheBlockRef block = host_pool_.AcquireBlock(0);
        coordinator_.Host().CacheHostBlock(block, Key(tail.hash.ToString(), 0, 0), std::nullopt);
    }
    // The tail's five blocks are the oldest (with the prior page's window
    // block, a set of its own).
    std::vector<CacheBlockRef> held = pool_.AcquireBlocks(0, pool_.NumEmptyLcmBlocks());
    REQUIRE(AdmitForTest(coordinator_, tables, 2));
    coordinator_.Free(tables);
    held.clear();
    const std::optional<WriteBackOperation> op = transfers.StartEvictionStores();
    REQUIRE(op.has_value());
    {
        INFO("all but the one the Host held");
        REQUIRE(std::ranges::count(op->transfers, tail.hash.ToString(), &CacheTransfer::content_hash) == 4);
    }
    const CacheEvictor::HostEvictionStats before = coordinator_.Evictor().HostEvictions();
    CacheBlockRef load = coordinator_.Store().AcquireHostCachedBlock(Key(tail.hash.ToString(), 0, 0));
    for (std::int32_t extra = 2; extra <= TailTable::kMaxTailsPerPrior + 1; ++extra) {
        std::vector<std::int32_t> other = MakeTokens(kP);
        for (std::int32_t i = 0; i < 3; ++i) {
            other.push_back(1000 * extra + i);
        }
        PublishFinal(tables, other, /*num_computed_tokens=*/kP + 3);
        coordinator_.Free(tables);
    }
    REQUIRE(coordinator_.TailCapEvictions() == 1);
    // A plan's collection while the store is out: the tail it queued is not
    // dead yet.
    coordinator_.CollectDeadEntries();
    REQUIRE(CacheCoordinatorTestAccess::BoundaryTreeOf(coordinator_).Find(tail.hash) != nullptr);

    const std::vector<HostPublication> published = transfers.CompleteWriteBack(op->op_id);
    {
        INFO("the prior page's window block");
        CHECK(published.size() == 1u);
    }
    CHECK(std::ranges::none_of(published,
                               [&](const HostPublication& entry) { return entry.key.content_hash == tail.hash; }));
    {
        INFO("in use");
        CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(tail.hash.ToString(), 0, 0)));
    }
    coordinator_.CollectDeadEntries();
    CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(tail.hash.ToString(), 0, 0)));
    load.reset();
    coordinator_.CollectDeadEntries();
    CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(tail.hash.ToString(), 0, 0)));
    CHECK(coordinator_.Evictor().HostEvictions().dead_entry.blocks - before.dead_entry.blocks == 1u);
    CHECK(CacheCoordinatorTestAccess::BoundaryTreeOf(coordinator_).Find(tail.hash) == nullptr);
}

// ---------------------------------------------------------------------------
// A state checkpoint resumes only with every State group's block at its hash,
// so the blocks leave the Device together; the KV of its page stays. K3
// shape: P = 4, one Full group (one block per page, four per parent) and three
// State groups (one per parent), in a pool of exactly seven parents.
// ---------------------------------------------------------------------------
class StateCheckpointCascadeTest : public scheduler_test::Fixture {
protected:
    static constexpr std::int32_t kP = 4;

    StateCheckpointCascadeTest()
        : pool_(/*num_lcm_blocks=*/7, {4, 1, 1, 1}),
          coordinator_{MakeCoordinator(
              std::vector<CacheGroupSpec>{
                  {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 4, .block_granularity = kP},
                  {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
                  {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
                  {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0}},
              kP, pool_, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
              /*snapshot_pool=*/nullptr,
              /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
              /*checkpoint_retention_requests=*/0)},
          hashes_{ContentHashes({{1, 2, 3, 4}, {5, 6, 7, 8}, {9, 10, 11, 12}})} {}

    // A request over three pages publishes them with its checkpoint at their
    // end (hashes_[2]) and finishes: one Full parent holds the three pages,
    // three State parents the checkpoints, and the zero states' three parents
    // are empty again.
    void PublishCheckpointAndFinish() {
        std::vector<BlockTable> tables(4);
        REQUIRE(AdmitForTest(coordinator_, tables, 3 * kP));
        CacheCompletedBlocksForTest(coordinator_, tables, hashes_,
                                    CacheCoordinatorTestAccess::NextAccessEpoch(coordinator_),
                                    /*first_new_prefix_page=*/0, /*num_computed_tokens=*/3 * kP,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                    /*publish_state=*/true);
        coordinator_.Free(tables);
        REQUIRE(coordinator_.NumEmptyLcmBlocks() == 3);
    }

    bool Cached(std::uint32_t group, std::size_t page) const {
        return coordinator_.GroupPrefixIndex(static_cast<std::int32_t>(group))
            .Contains(pool_, Key(hashes_[page], group));
    }

    CacheBlockLocation CheckpointLocation(std::uint32_t group) const {
        const std::optional<CacheBlockLocation> location =
            CacheCoordinatorTestAccess::DeviceLocationOf(coordinator_, group, Key(hashes_[2], group));
        _assert(location.has_value(), "the checkpoint is published");
        return *location;
    }

    BlockPool pool_;
    CacheCoordinator coordinator_;
    std::vector<std::string> hashes_;
};

TEST_CASE_METHOD(scheduler_test::Prepared<StateCheckpointCascadeTest>,
                 "StateCheckpointCascadeTest.EvictingOneStateCheckpointEvictsTheOtherStateGroupsAtItsHash") {
    PublishCheckpointAndFinish();
    REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(coordinator_, 1, CheckpointLocation(1)));

    for (std::uint32_t group = 1; group <= 3; ++group) {
        {
            INFO("group " << group);
            CHECK_FALSE(Cached(group, 2));
        }
    }
    for (std::size_t page = 0; page < 3; ++page) {
        {
            INFO("a checkpoint takes no KV along: page " << page);
            CHECK(Cached(0, page));
        }
    }
    CHECK(coordinator_.Store().DeviceBoundaryResidency(Key(hashes_[2], 0), /*tail_tokens=*/0) ==
          CacheStore::BoundaryResidency::kPartial);
    {
        INFO("three State parents freed");
        CHECK(coordinator_.NumEmptyLcmBlocks() == 6);
    }
    // The checkpoint and the two it takes along count under the same reason.
    CHECK(coordinator_.DeviceEvictions().admission.blocks == 3u);
}

// The KV block of a page without checkpoints leaves alone; the KV block of
// the checkpoint's page takes every State group's checkpoint along.
TEST_CASE_METHOD(scheduler_test::Prepared<StateCheckpointCascadeTest>,
                 "StateCheckpointCascadeTest.EvictingAPagesKvBlockTakesOnlyTheCheckpointsAtItsHash") {
    PublishCheckpointAndFinish();
    const auto kv_location = [&](std::size_t page) {
        const std::optional<CacheBlockLocation> location =
            CacheCoordinatorTestAccess::DeviceLocationOf(coordinator_, 0, Key(hashes_[page], 0));
        _assert(location.has_value(), "the page is published");
        return *location;
    };
    REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(coordinator_, 0, kv_location(1)));
    CHECK_FALSE(Cached(0, 1));
    for (std::uint32_t group = 1; group <= 3; ++group) {
        {
            INFO("group " << group);
            CHECK(Cached(group, 2));
        }
    }
    CHECK(coordinator_.DeviceEvictions().admission.blocks == 1u);

    REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(coordinator_, 0, kv_location(2)));
    for (std::uint32_t group = 0; group <= 3; ++group) {
        {
            INFO("group " << group);
            CHECK_FALSE(Cached(group, 2));
        }
    }
    CHECK(Cached(0, 0));
    CHECK(coordinator_.DeviceEvictions().admission.blocks == 5u);
    {
        INFO("three State parents freed");
        CHECK(coordinator_.NumEmptyLcmBlocks() == 6);
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<StateCheckpointCascadeTest>,
                 "StateCheckpointCascadeTest.APinnedStateSiblingStaysWhenItsCheckpointIsEvicted") {
    PublishCheckpointAndFinish();
    // Group 3's checkpoint is held, as a request table resuming on it would.
    CacheBlockRef pinned = coordinator_.GroupPrefixIndex(3).Find(pool_, Key(hashes_[2], 3));
    REQUIRE(static_cast<bool>(pinned));

    REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(coordinator_, 2, CheckpointLocation(2)));
    CHECK_FALSE(Cached(1, 2));
    CHECK_FALSE(Cached(2, 2));
    {
        INFO("the pinned sibling stays indexed");
        CHECK(Cached(3, 2));
    }
    {
        INFO("group 2's checkpoint and group 1's");
        CHECK(coordinator_.DeviceEvictions().admission.blocks == 2u);
    }

    pinned.reset();
    {
        INFO("released, it is an ordinary cache entry again");
        CHECK(Cached(3, 2));
    }
    CHECK(coordinator_.NumEmptyLcmBlocks() == 5);
}

// A new request's six State blocks (a zero state and a live slot per group)
// need three parents beyond the three empty ones: the planner takes the three
// checkpoints, oldest-first group 1's, whose eviction takes the other two;
// their own planned evictions then find them gone, and the admission fits.
TEST_CASE_METHOD(scheduler_test::Prepared<StateCheckpointCascadeTest>,
                 "StateCheckpointCascadeTest.PlannedCheckpointVictimsLeaveTogether") {
    PublishCheckpointAndFinish();
    std::vector<BlockTable> tables(4);
    REQUIRE(AdmitForTest(coordinator_, tables, coordinator_.Prober().ProbePrefix({}),
                         GroupDemand{.extent = DenseGrowth{kP}}, RequestProgress{},
                         StateStep{.kind = StateStep::Kind::kRotate, .checkpoint = true}));

    for (std::size_t group = 1; group <= 3; ++group) {
        {
            INFO("group " << group);
            CHECK(tables[group].NumBlocks() == 2);
        }
        {
            INFO("group " << group);
            CHECK_FALSE(Cached(static_cast<std::uint32_t>(group), 2));
        }
    }
    for (std::size_t page = 0; page < 3; ++page) {
        {
            INFO("the Full group's hole funds its block: page " << page);
            CHECK(Cached(0, page));
        }
    }
    // Each checkpoint counts once: a planned eviction that finds its victim
    // already gone counts nothing.
    CHECK(coordinator_.DeviceEvictions().admission.blocks == 3u);
    coordinator_.Free(tables);
}

// A prefill in chunks: each chunk's rotation releases the request's slot 0.
// The third chunk's slot 0 is the checkpoint the second one published at 4;
// the pool's seven parents are all in use, so it funds the new live slots and
// is evicted -- counted as the request's own reclaim, not as an admission's
// victim. (The zero states the second chunk releases were never cached.)
TEST_CASE_METHOD(scheduler_test::Prepared<StateCheckpointCascadeTest>,
                 "StateCheckpointCascadeTest.RequestReclaimCountsApartFromAdmission") {
    std::vector<BlockTable> tables(4);
    REQUIRE(AdmitForTest(coordinator_, tables, kP));
    for (std::int32_t pages = 1; pages <= 2; ++pages) {
        const RequestProgress progress{
            .completed_pages = CompletedPages{.prefix_hashes = std::span<const std::string>(hashes_).first(
                                                  static_cast<std::size_t>(pages)),
                                              .first_new_prefix_page = pages - 1,
                                              .publish_state = true,
                                              .boundary_kind = CacheBoundaryKind::kChunk},
            .num_computed_tokens = pages * kP,
        };
        {
            INFO("chunk " << pages + 1);
            REQUIRE(AdmitForTest(coordinator_, tables, coordinator_.Prober().ProbePrefix({}),
                                 GroupDemand{.extent = DenseGrowth{kP}}, progress));
        }
    }

    for (std::uint32_t group = 1; group <= 3; ++group) {
        {
            INFO("group " << group);
            CHECK_FALSE(Cached(group, 0));
        }
        {
            INFO("the checkpoint at 8 is the new slot 0: group " << group);
            CHECK(Cached(group, 1));
        }
    }
    // The three State groups' checkpoints at 4, and nothing else.
    const CacheEvictor::DeviceEvictionStats& evictions = coordinator_.DeviceEvictions();
    CHECK(evictions.request_reclaim.blocks == 3u);
    CHECK(evictions.admission.blocks == 0u);
    coordinator_.Free(tables);
}

// ---------------------------------------------------------------------------
// An admission evicts its planned victims in plan order, prefetching for the
// victims a few places ahead (CacheEvictor::EvictPlanned). Here
// earlier victims' cascades take later ones first: a tail's block takes its
// companions in the other Full group and every State group's checkpoint at
// the tail, and a checkpoint takes the tail's KV blocks along. Each block
// counts once, and under AddressSanitizer, which poisons freed pooled
// entries, no eviction or prefetch reads a victim a cascade already took.
// P = 4: Full group 0 with 2-token blocks, Full group 1 with 4-token blocks,
// two State groups; one block per parent.
// ---------------------------------------------------------------------------
class PlannedVictimCascadeFixture : public scheduler_test::Fixture {
protected:
    static constexpr std::int32_t kP = 4;
    // Each session: two full pages and a tail of three tokens, cached as six
    // blocks of group 0, three of group 1 and one checkpoint per State group.
    static constexpr std::int32_t kSessionTokens = 2 * kP + 3;
    static constexpr std::int32_t kBlocksPerSession = 11;
    static constexpr std::int32_t kSessions = 6;
    static constexpr std::int32_t kParents = 96;

    // write_back evicts by segments, as under the write-back policy.
    explicit PlannedVictimCascadeFixture(bool write_back)
        : pool_(kParents, {1, 1, 1, 1}),
          host_pool_(kParents, {1, 1, 1, 1}),
          coordinator_{MakeCoordinator(
              std::vector<CacheGroupSpec>{
                  {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
                  {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kP},
                  {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
                  {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0}},
              kP, pool_, /*enable_l3_storage=*/false, write_back ? &host_pool_ : nullptr, /*disk_pool=*/nullptr,
              /*snapshot_pool=*/nullptr,
              /*stream_device_cache_to_host=*/false, write_back, /*checkpoint_retention_requests=*/0)} {}

    void TearDown() override {
        const std::vector<std::string> mismatches = CacheCoordinatorTestAccess::BoundaryTreeMismatches(coordinator_);
        if (!mismatches.empty()) {
            FAIL_CHECK(mismatches.size() << " mismatches, first: " << mismatches.front());
        }
    }

    // A finished session over kSessionTokens tokens from `first_token`: its
    // full pages, its tail and each State group's checkpoint at its end are
    // published, and its tables freed.
    void PublishSession(std::int32_t first_token) {
        const std::vector<std::int32_t> tokens = MakeTokens(kSessionTokens, first_token);
        std::vector<BlockTable> tables(4);
        REQUIRE(AdmitForTest(coordinator_, tables, kSessionTokens));
        const std::vector<std::string> hashes =
            ContentHashes({std::vector<std::int32_t>(tokens.begin(), tokens.begin() + kP),
                           std::vector<std::int32_t>(tokens.begin() + kP, tokens.begin() + 2 * kP)});
        const RequestProgress progress{
            .completed_pages =
                CompletedPages{.tokens = tokens,
                               .prefix_hashes = hashes,
                               .first_new_prefix_page = 0,
                               .tail = TailPublication{.tail_tokens = kSessionTokens - 2 * kP,
                                                       .hash = HashPrefixPage(token_span(tokens).subspan(2 * kP),
                                                                              ContentHash{hashes.back()})},
                               .publish_state = true,
                               .boundary_kind = CacheBoundaryKind::kEndpoint},
            .num_computed_tokens = kSessionTokens,
        };
        coordinator_.CacheCompletedBlocks(tables, progress, CacheCoordinatorTestAccess::NextAccessEpoch(coordinator_));
        coordinator_.Free(tables);
    }

    std::int32_t CachedBlocks() const {
        std::int32_t blocks = 0;
        for (std::int32_t group = 0; group < 4; ++group) {
            blocks += coordinator_.GroupPrefixIndex(group).NumEntries(pool_);
        }
        return blocks;
    }

    // A new request whose blocks need every cached block: the other free
    // parents are held.
    void AdmitOverEveryCachedBlock() {
        for (std::int32_t session = 0; session < kSessions; ++session) {
            PublishSession(1000 * (session + 1));
        }
        REQUIRE(CachedBlocks() == kSessions * kBlocksPerSession);
        const std::vector<CacheBlockRef> held = pool_.AcquireBlocks(0, pool_.NumEmptyLcmBlocks());
        // 41 + 21 Full blocks and two blocks per State group (live +
        // checkpoint): all 66 cached blocks.
        constexpr std::int32_t kRequestTokens = 82;
        std::vector<BlockTable> tables(4);
        REQUIRE(AdmitForTest(coordinator_, tables, coordinator_.Prober().ProbePrefix({}),
                             GroupDemand{.extent = DenseGrowth{kRequestTokens}}, RequestProgress{},
                             StateStep{.kind = StateStep::Kind::kRotate, .checkpoint = true}));
        CHECK(CachedBlocks() == 0);
        const CacheEvictor::DeviceEvictionStats& evicted = coordinator_.DeviceEvictions();
        {
            INFO("a victim a cascade took first counts once");
            CHECK(evicted.admission.blocks + evicted.stranded_suffix.blocks ==
                  static_cast<std::uint64_t>(kSessions * kBlocksPerSession));
        }
        coordinator_.Free(tables);
    }

    BlockPool pool_;
    BlockPool host_pool_;
    CacheCoordinator coordinator_;
};

class PlannedVictimCascadeTest : public PlannedVictimCascadeFixture {
protected:
    PlannedVictimCascadeTest() : PlannedVictimCascadeFixture(/*write_back=*/false) {}
};

class PlannedSegmentCascadeTest : public PlannedVictimCascadeFixture {
protected:
    PlannedSegmentCascadeTest() : PlannedVictimCascadeFixture(/*write_back=*/true) {}
};

TEST_CASE_METHOD(scheduler_test::Prepared<PlannedVictimCascadeTest>,
                 "PlannedVictimCascadeTest.VictimsACascadeTookFirstLeaveOnce") {
    AdmitOverEveryCachedBlock();
}

TEST_CASE_METHOD(scheduler_test::Prepared<PlannedSegmentCascadeTest>,
                 "PlannedSegmentCascadeTest.VictimsACascadeTookFirstLeaveOnce") {
    AdmitOverEveryCachedBlock();
}

// ---------------------------------------------------------------------------
// The boundary tree through the coordinator: a publication links its nodes
// before any group registers under them, and a node lives exactly while some
// tier holds its hash or a child hangs under it. K3 shape: P = 4, one Full
// group (one block per page, four per parent) and three State groups (one per
// parent), on the Device and the Host tier alike; the Host is fed only by the
// test. BoundaryTreeCoordinatorTest evicts block by block, as under
// write-through; SegmentEvictionTest (below) by segments, as under write-back.
// ---------------------------------------------------------------------------

class BoundaryTreeCoordinatorTest : public BoundaryTreeCoordinatorFixture {
protected:
    BoundaryTreeCoordinatorTest()
        : BoundaryTreeCoordinatorFixture(/*write_back_evictions=*/false, /*full_shard_count=*/1,
                                         /*num_snapshot_pages=*/0) {}
};

TEST_CASE_METHOD(scheduler_test::Prepared<BoundaryTreeCoordinatorTest>,
                 "BoundaryTreeCoordinatorTest.TreeNodesFollowPublication") {
    std::vector<BlockTable> tables(4);
    // 22 tokens: five pages and a tail of 2, the checkpoint under the tail.
    const std::optional<TailPublication> tail = PublishFinal(tables, MakeTokens(22));
    coordinator_.Free(tables);
    REQUIRE(tail.has_value());
    REQUIRE(hashes_.size() == 5u);

    CHECK(Tree().Size() == 6u);
    CHECK(NodeOf(hashes_[0]).parent == nullptr);
    for (std::size_t page = 0; page < hashes_.size(); ++page) {
        const Node& node = NodeOf(hashes_[page]);
        if (page > 0) {
            {
                INFO("page " << page);
                CHECK(node.parent == &NodeOf(hashes_[page - 1]));
            }
        }
        CHECK(node.boundary_tokens == static_cast<std::int32_t>(page + 1) * kP);
        CHECK(node.tail_tokens == 0);
        // The checkpoint at 22 is the only checkpoint boundary; every page
        // below counts it.
        {
            INFO("page " << page);
            CHECK_FALSE(node.HasCheckpoint(kDevice));
        }
        {
            INFO("page " << page);
            CHECK(node.checkpoint_boundaries_in_subtree == (CheckpointBoundaryCounts{1, 0}));
        }
    }
    const Node& tail_node = NodeOf(tail->hash.ToString());
    CHECK(tail_node.parent == &NodeOf(hashes_[4]));
    CHECK(tail_node.boundary_tokens == 22);
    CHECK(tail_node.tail_tokens == 2);
    CHECK(tail_node.HasCheckpoint(kDevice));
    CHECK(tail_node.checkpoint_boundaries_in_subtree == (CheckpointBoundaryCounts{1, 0}));
    {
        INFO("nothing on the Host");
        CHECK(Tree().FirstHostLeaf() == nullptr);
    }
}

// The in-forward checkpoint at 8 sits on a page the same publication
// hashes. Its nodes are linked before the State groups register, so it
// counts in its ancestors as it is published -- by a finish
// (CacheCompletedBlocks) and by the next chunk's admission alike.
TEST_CASE_METHOD(scheduler_test::Prepared<BoundaryTreeCoordinatorTest>,
                 "BoundaryTreeCoordinatorTest.ANewCheckpointCountsInItsAncestorsWhenItIsPublished") {
    for (const bool by_admission : {false, true}) {
        INFO(by_admission);
        const std::vector<std::int32_t> tokens = MakeTokens(12, by_admission ? 100 : 1);
        // The chunk [0, 12) writes the state at 8 into a block of its own.
        std::vector<BlockTable> tables(4);
        std::optional<AdmissionResult> chunk = AdmitForTest(
            coordinator_, tables, coordinator_.Prober().ProbePrefix({}), GroupDemand{.extent = DenseGrowth{12}},
            RequestProgress{}, StateStep{.kind = StateStep::Kind::kRotate, .checkpoint = true});
        REQUIRE(chunk.has_value());
        std::vector<CacheBlockRef> checkpoints = std::move(chunk->state_checkpoint_blocks);
        const std::vector<std::string> hashes = ContentHashes({{tokens.begin(), tokens.begin() + 4},
                                                               {tokens.begin() + 4, tokens.begin() + 8},
                                                               {tokens.begin() + 8, tokens.end()}});
        const RequestProgress progress{
            .completed_pages = CompletedPages{.prefix_hashes = hashes,
                                              .first_new_prefix_page = 0,
                                              .state_checkpoint_pages = 2,
                                              .state_checkpoint_blocks = checkpoints},
            .num_computed_tokens = 12,
        };
        if (by_admission) {
            REQUIRE(AdmitForTest(coordinator_, tables, coordinator_.Prober().ProbePrefix({}),
                                 GroupDemand{.extent = DenseGrowth{4}}, progress));
        } else {
            coordinator_.CacheCompletedBlocks(tables, progress,
                                              CacheCoordinatorTestAccess::NextAccessEpoch(coordinator_));
        }
        CHECK(NodeOf(hashes[1]).HasCheckpoint(kDevice));
        CHECK(NodeOf(hashes[1]).parent == &NodeOf(hashes[0]));
        CHECK(NodeOf(hashes[0]).checkpoint_boundaries_in_subtree == (CheckpointBoundaryCounts{1, 0}));
        CHECK(NodeOf(hashes[1]).checkpoint_boundaries_in_subtree == (CheckpointBoundaryCounts{1, 0}));
        {
            INFO("the page after the checkpoint");
            CHECK(NodeOf(hashes[2]).checkpoint_boundaries_in_subtree == (CheckpointBoundaryCounts{0, 0}));
        }
        coordinator_.Free(tables);
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<BoundaryTreeCoordinatorTest>,
                 "BoundaryTreeCoordinatorTest.ANodeLivesWhileEitherTierHoldsItsHash") {
    std::vector<BlockTable> tables(4);
    PublishFinal(tables, MakeTokens(12));  // three pages, the checkpoint under the last
    coordinator_.Free(tables);
    // The last page and its checkpoint are on the Host too.
    for (std::uint32_t group = 0; group < 4; ++group) {
        StoreOnHost(Key(hashes_[2], group));
    }
    const Node* last = &NodeOf(hashes_[2]);
    CHECK(last->OnHost());
    CHECK(NodeOf(hashes_[0]).checkpoint_boundaries_in_subtree == (CheckpointBoundaryCounts{1, 1}));
    CHECK(Tree().FirstHostLeaf() == last);

    // The Device evicts the page and, with it, the checkpoint: the Host keeps
    // the node, linked as it was.
    EvictOnDevice(Key(hashes_[2], 0));
    REQUIRE(Tree().Find(ContentHash{hashes_[2]}) == last);
    CHECK(last->parent == &NodeOf(hashes_[1]));
    CHECK(CheckpointMarks(*last) == (std::array<bool, 2>{false, true}));
    CHECK(NodeOf(hashes_[0]).checkpoint_boundaries_in_subtree == (CheckpointBoundaryCounts{0, 1}));

    // The Host evicts the checkpoint (its cascade takes every State group's)
    // and then the page: the node leaves, the pages below stay.
    REQUIRE(CacheCoordinatorTestAccess::EvictHostCachedBlock(coordinator_, Key(hashes_[2], 2)));
    CHECK(CheckpointMarks(*last) == (std::array<bool, 2>{false, false}));
    CHECK(NodeOf(hashes_[0]).checkpoint_boundaries_in_subtree == (CheckpointBoundaryCounts{0, 0}));
    CHECK(last->OnHost());
    REQUIRE(CacheCoordinatorTestAccess::EvictHostCachedBlock(coordinator_, Key(hashes_[2], 0)));
    CHECK(Tree().Find(ContentHash{hashes_[2]}) == nullptr);
    CHECK(Tree().Size() == 2u);
    CHECK(NodeOf(hashes_[1]).first_child == nullptr);
    CHECK(Tree().FirstHostLeaf() == nullptr);
}

TEST_CASE_METHOD(scheduler_test::Prepared<BoundaryTreeCoordinatorTest>,
                 "BoundaryTreeCoordinatorTest.AGapNodeKeepsItsChildrenLinked") {
    std::vector<BlockTable> tables(4);
    PublishFinal(tables, MakeTokens(12));
    coordinator_.Free(tables);

    // The middle page leaves the Device; the last page still hangs under it.
    EvictOnDevice(Key(hashes_[1], 0));
    const Node* gap = Tree().Find(ContentHash{hashes_[1]});
    REQUIRE(gap != nullptr);
    CHECK(coordinator_.Store().DeviceBoundaryResidency(Key(hashes_[1], 0), /*tail_tokens=*/0) ==
          CacheStore::BoundaryResidency::kNone);
    CHECK(gap->first_child == &NodeOf(hashes_[2]));
    CHECK(NodeOf(hashes_[2]).parent == gap);
    {
        INFO("it still counts the checkpoint below it");
        CHECK(gap->checkpoint_boundaries_in_subtree == (CheckpointBoundaryCounts{1, 0}));
    }
    // Nothing reaches the last page past the gap, but without write-back
    // nothing collects it either: it ages out through the eviction order.
    coordinator_.CollectDeadEntries();
    CHECK(coordinator_.GroupPrefixIndex(0).Contains(pool_, Key(hashes_[2], 0)));
    CHECK(coordinator_.DeviceEvictions().dead_entry_collection.blocks == 0u);

    // Once the page below leaves too, nothing hangs under the gap and it goes
    // with it.
    EvictOnDevice(Key(hashes_[2], 0));
    CHECK(Tree().Find(ContentHash{hashes_[2]}) == nullptr);
    CHECK(Tree().Find(ContentHash{hashes_[1]}) == nullptr);
    CHECK(Tree().Size() == 1u);
    CHECK(NodeOf(hashes_[0]).first_child == nullptr);
    CHECK(NodeOf(hashes_[0]).checkpoint_boundaries_in_subtree == (CheckpointBoundaryCounts{0, 0}));
}

TEST_CASE_METHOD(scheduler_test::Prepared<BoundaryTreeCoordinatorTest>,
                 "BoundaryTreeCoordinatorTest.ClearCacheEmptiesTheBoundaryTree") {
    std::vector<BlockTable> tables(4);
    PublishFinal(tables, MakeTokens(12));
    coordinator_.Free(tables);
    StoreOnHost(Key(hashes_[0], 0));
    for (std::uint32_t group = 0; group < 4; ++group) {
        StoreOnHost(Key(hashes_[2], group));
    }
    REQUIRE(Tree().Size() == 3u);

    REQUIRE(coordinator_.ClearCache());
    CHECK(Tree().Size() == 0u);
    CHECK(Tree().FirstHostLeaf() == nullptr);

    // The next publication starts the tree afresh.
    std::vector<BlockTable> next(4);
    PublishFinal(next, MakeTokens(8));
    coordinator_.Free(next);
    CHECK(Tree().Size() == 2u);
    CHECK(NodeOf(hashes_[1]).parent == &NodeOf(hashes_[0]));
    CHECK(NodeOf(hashes_[0]).checkpoint_boundaries_in_subtree == (CheckpointBoundaryCounts{1, 0}));
}

TEST_CASE_METHOD(scheduler_test::Prepared<BoundaryTreeCoordinatorTest>,
                 "BoundaryTreeCoordinatorTest.ClearDeviceCacheKeepsTheNodesHostEntriesNeed") {
    std::vector<BlockTable> tables(4);
    PublishFinal(tables, MakeTokens(16));  // four pages, the checkpoint under the last
    coordinator_.Free(tables);
    // The Host holds the first page and the last with its checkpoint.
    StoreOnHost(Key(hashes_[0], 0));
    for (std::uint32_t group = 0; group < 4; ++group) {
        StoreOnHost(Key(hashes_[3], group));
    }

    REQUIRE(coordinator_.ClearDeviceCache());
    {
        INFO("Host L2 is untouched");
        CHECK(coordinator_.Host().NumHostCachedBlocks() == 5);
    }
    // The two pages between hold nothing any more but link the last one.
    CHECK(Tree().Size() == 4u);
    for (std::size_t page = 1; page < 4; ++page) {
        {
            INFO("page " << page);
            CHECK(NodeOf(hashes_[page]).parent == &NodeOf(hashes_[page - 1]));
        }
    }
    for (const std::string& hash : hashes_) {
        CHECK(NodeOf(hash).checkpoint_boundaries_in_subtree == (CheckpointBoundaryCounts{0, 1}));
    }
    CHECK_FALSE(NodeOf(hashes_[1]).OnHost());
    // The first page is a Host leaf too: no child of it is on the Host.
    CHECK(Tree().FirstHostLeaf() == &NodeOf(hashes_[0]));
    CHECK(NodeOf(hashes_[0]).next_host_leaf == &NodeOf(hashes_[3]));
}

// The tail hint goes exactly when the last entry under the tail hash leaves
// either tier, as before the boundary tree (TailPublicationTest's
// EvictingOneTailBlockTakesItsCompanionsAndPrunesTheTable), and the tail's
// node goes with it.
TEST_CASE_METHOD(scheduler_test::Prepared<BoundaryTreeCoordinatorTest>,
                 "BoundaryTreeCoordinatorTest.TailHintPruningIsUnchangedWithoutPendingStores") {
    std::vector<BlockTable> first(4);
    const TailPublication device_only = *PublishFinal(first, MakeTokens(22));
    coordinator_.Free(first);
    std::vector<BlockTable> second(4);
    const TailPublication host_too = *PublishFinal(second, MakeTokens(22, 100));
    coordinator_.Free(second);
    StoreOnHost(Key(host_too.hash.ToString(), 0));
    REQUIRE(coordinator_.NumTailEntries() == 2u);

    // One block of a Device-only tail takes the rest; the hint and the node
    // leave with the last of them.
    EvictOnDevice(Key(device_only.hash.ToString(), 1));
    CHECK(coordinator_.Store().DeviceBoundaryResidency(Key(device_only.hash.ToString(), 0), device_only.tail_tokens) ==
          CacheStore::BoundaryResidency::kNone);
    CHECK(coordinator_.NumTailEntries() == 1u);
    CHECK(Tree().Find(device_only.hash) == nullptr);

    // The Host still holds the other tail's KV block: hint and node stay
    // until it leaves too.
    EvictOnDevice(Key(host_too.hash.ToString(), 0));
    CHECK(coordinator_.NumTailEntries() == 1u);
    REQUIRE(Tree().Find(host_too.hash) != nullptr);
    CHECK(NodeOf(host_too.hash.ToString()).OnHost());
    REQUIRE(CacheCoordinatorTestAccess::EvictHostCachedBlock(coordinator_, Key(host_too.hash.ToString(), 0)));
    CHECK(coordinator_.NumTailEntries() == 0u);
    CHECK(Tree().Find(host_too.hash) == nullptr);
    {
        INFO("both sessions' five pages stay on the Device");
        CHECK(Tree().Size() == 10u);
    }
}

// A Host entry no publication linked -- an L3 GET, or a store whose Device
// entry left before its ACK -- starts a node without a parent.
TEST_CASE_METHOD(scheduler_test::Prepared<BoundaryTreeCoordinatorTest>,
                 "BoundaryTreeCoordinatorTest.AHostEntryWithoutAPublicationStartsANodeOfItsOwn") {
    StoreOnHost(Key("orphan", 0));
    StoreOnHost(Key("orphan", 1));
    const Node& node = NodeOf("orphan");
    CHECK(node.parent == nullptr);
    CHECK(node.boundary_tokens == 0);
    CHECK(node.OnHost());
    CHECK(CheckpointMarks(node) == (std::array<bool, 2>{false, true}));
    CHECK(Tree().FirstHostLeaf() == &node);
    REQUIRE(CacheCoordinatorTestAccess::EvictHostCachedBlock(coordinator_, Key("orphan", 0)));
    REQUIRE(CacheCoordinatorTestAccess::EvictHostCachedBlock(coordinator_, Key("orphan", 1)));
    CHECK(Tree().Size() == 0u);
}

// A restore's republished Device entry whose node left while no tier held the
// hash starts a node without a parent, and its eviction takes the node along.
TEST_CASE_METHOD(scheduler_test::Prepared<BoundaryTreeCoordinatorTest>,
                 "BoundaryTreeCoordinatorTest.ARepublishedDeviceEntryWithoutANodeStartsOneOfItsOwn") {
    {
        CacheBlockRef page = pool_.AcquireBlock(0);
        coordinator_.CacheDeviceBlock(page, Key("restored", 0), /*logical_block_index=*/0, CacheBoundaryKind::kEndpoint,
                                      /*access_epoch=*/1);
        CacheBlockRef checkpoint = pool_.AcquireBlock(1);
        coordinator_.CacheDeviceBlock(checkpoint, Key("restored", 1), /*logical_block_index=*/-1,
                                      CacheBoundaryKind::kEndpoint, /*access_epoch=*/1);
    }
    const Node* node = Tree().Find(ContentHash{"restored"});
    REQUIRE(node != nullptr);
    CHECK(node->parent == nullptr);
    CHECK(node->boundary_tokens == 0);
    CHECK_FALSE(node->OnHost());
    CHECK(CheckpointMarks(*node) == (std::array<bool, 2>{true, false}));
    CHECK(node->checkpoint_boundaries_in_subtree == (CheckpointBoundaryCounts{1, 0}));
    // The page leaves the Device and takes the checkpoint along.
    EvictOnDevice(Key("restored", 0));
    CHECK(Tree().Size() == 0u);
}

// A request holds a page whose node an entry started without a parent -- a
// Host page (an L3 GET's, or a write-through ACK's after its Device entry
// left) its admission loaded and published on the Device, as a Host
// extension is -- and publishes the pages after it. The search for their
// parent goes on past that node, so the publication links it under the page
// before it too, which then counts the Host page and the Device checkpoint
// boundary at 12.
TEST_CASE_METHOD(scheduler_test::Prepared<BoundaryTreeCoordinatorTest>,
                 "BoundaryTreeCoordinatorTest.APublicationLinksTheNodeOfAPageItHolds") {
    const std::vector<std::int32_t> tokens = MakeTokens(12);
    const std::vector<std::string> hashes = ContentHashes({{tokens.begin(), tokens.begin() + 4},
                                                           {tokens.begin() + 4, tokens.begin() + 8},
                                                           {tokens.begin() + 8, tokens.end()}});
    StoreOnHost(Key(hashes[1], 0));
    std::vector<BlockTable> tables(4);
    REQUIRE(AdmitForTest(coordinator_, tables, 12));
    const std::uint64_t epoch = CacheCoordinatorTestAccess::NextAccessEpoch(coordinator_);
    for (std::int32_t page = 0; page < 2; ++page) {
        coordinator_.CacheFullBlocks(tables, std::span{hashes}.subspan(page, 1), epoch, /*first_prefix_page=*/page,
                                     CacheBoundaryKind::kChunk);
    }
    REQUIRE(NodeOf(hashes[1]).parent == nullptr);
    const RequestProgress progress{
        .completed_pages = CompletedPages{.prefix_hashes = hashes,
                                          .first_new_prefix_page = 2,
                                          .publish_state = true,
                                          .boundary_kind = CacheBoundaryKind::kEndpoint},
        .num_computed_tokens = 12,
    };
    coordinator_.CacheCompletedBlocks(tables, progress, CacheCoordinatorTestAccess::NextAccessEpoch(coordinator_));
    coordinator_.Free(tables);

    CHECK(NodeOf(hashes[0]).parent == nullptr);
    CHECK(NodeOf(hashes[1]).parent == &NodeOf(hashes[0]));
    CHECK(NodeOf(hashes[1]).boundary_tokens == 2 * kP);
    CHECK(NodeOf(hashes[2]).parent == &NodeOf(hashes[1]));
    CHECK(NodeOf(hashes[0]).checkpoint_boundaries_in_subtree == (CheckpointBoundaryCounts{1, 0}));
    CHECK(NodeOf(hashes[0]).children_on_host == 1);
    CHECK(Tree().FirstHostLeaf() == &NodeOf(hashes[1]));
}

// The Host's checkpoint at 8 (an L3 GET's, or a write-through ACK's after its
// Device entry left) starts a node without a parent. The publication of the
// pages through it links that node under the page before it, which then counts
// the Host checkpoint boundary and the Device checkpoint boundary at 12 under
// it, as it would had the publication come first.
TEST_CASE_METHOD(scheduler_test::Prepared<BoundaryTreeCoordinatorTest>,
                 "BoundaryTreeCoordinatorTest.APublicationLinksTheNodeAHostEntryStarted") {
    const std::vector<std::int32_t> tokens = MakeTokens(12);
    const std::vector<std::string> hashes = ContentHashes({{tokens.begin(), tokens.begin() + 4},
                                                           {tokens.begin() + 4, tokens.begin() + 8},
                                                           {tokens.begin() + 8, tokens.end()}});
    for (std::uint32_t group = 1; group <= 3; ++group) {
        StoreOnHost(Key(hashes[1], group));
    }
    REQUIRE(NodeOf(hashes[1]).parent == nullptr);
    std::vector<BlockTable> tables(4);
    PublishFinal(tables, tokens);
    coordinator_.Free(tables);
    REQUIRE(hashes_ == hashes);

    CHECK(NodeOf(hashes[1]).parent == &NodeOf(hashes[0]));
    CHECK(NodeOf(hashes[1]).boundary_tokens == 2 * kP);
    CHECK(NodeOf(hashes[2]).parent == &NodeOf(hashes[1]));
    CHECK(NodeOf(hashes[0]).checkpoint_boundaries_in_subtree == (CheckpointBoundaryCounts{1, 1}));
    CHECK(NodeOf(hashes[0]).children_on_host == 1);
    CHECK(Tree().FirstHostLeaf() == &NodeOf(hashes[1]));

    // Both checkpoint boundaries leave; the pages stay on the Device.
    EvictOnDevice(Key(hashes[2], 1));
    REQUIRE(CacheCoordinatorTestAccess::EvictHostCachedBlock(coordinator_, Key(hashes[1], 1)));
    CHECK(NodeOf(hashes[0]).checkpoint_boundaries_in_subtree == (CheckpointBoundaryCounts{0, 0}));
    CHECK(NodeOf(hashes[0]).children_on_host == 0);
    CHECK(Tree().Size() == 3u);
}

// A Host hit at 16 on the Device's pages 0 and 1: its admission publishes
// the Host's pages 2 and 3 on the Device one by one, with no publication to
// link them. They still hang under the pages before them, since some tier
// held each of them from its first publication on. The hit's checkpoints
// stay private, so the Host alone holds those at 16.
TEST_CASE_METHOD(scheduler_test::Prepared<BoundaryTreeCoordinatorTest>,
                 "BoundaryTreeCoordinatorTest.AHostExtensionKeepsItsPagesLinkedToTheirParents") {
    std::vector<std::int32_t> tokens = MakeTokens(16);
    std::vector<BlockTable> published(4);
    PublishFinal(published, tokens);
    coordinator_.Free(published);
    const std::vector<std::string> hashes = hashes_;
    for (const std::string& hash : hashes) {
        StoreOnHost(Key(hash, 0));
    }
    for (std::uint32_t group = 1; group <= 3; ++group) {
        StoreOnHost(Key(hashes[3], group));
    }
    // The Device keeps pages 0 and 1: page 3 takes its checkpoints along.
    EvictOnDevice(Key(hashes[3], 0));
    EvictOnDevice(Key(hashes[2], 0));

    tokens.push_back(77);
    PrefixProbe probe =
        coordinator_.Prober().ProbePromptPrefix({.prefix_hashes = hashes, .tokens = tokens, .max_tokens = 4 * kP});
    REQUIRE(probe.device.full_page_tokens == 2 * kP);
    REQUIRE(probe.host.num_common_tokens == 4 * kP);
    std::vector<BlockTable> tables(4);
    const std::optional<AdmissionResult> admitted =
        AdmitForTest(coordinator_, tables, std::move(probe), GroupDemand{.extent = DenseGrowth{1}});
    REQUIRE(admitted.has_value());
    for (std::int32_t page = 2; page < 4; ++page) {
        coordinator_.CacheFullBlocks(tables, std::span<const std::string>(hashes).subspan(page, 1),
                                     admitted->access_epoch, page, CacheBoundaryKind::kChunk);
    }

    CHECK(NodeOf(hashes[0]).parent == nullptr);
    for (std::size_t page = 1; page < hashes.size(); ++page) {
        {
            INFO("page " << page);
            CHECK(NodeOf(hashes[page]).parent == &NodeOf(hashes[page - 1]));
        }
        CHECK(NodeOf(hashes[page]).boundary_tokens == static_cast<std::int32_t>(page + 1) * kP);
    }
    CHECK(CheckpointMarks(NodeOf(hashes[3])) == (std::array<bool, 2>{false, true}));
    coordinator_.Free(tables);
}

// The same without a prefix-closed group, under either write policy: no
// group holds the first page, so only the link keeps its node, and it leaves
// with the last checkpoint boundary under it instead of staying behind for
// good.
TEST_CASE("BoundaryTreeStateOnlyTest.APageAboveALinkedNodeLeavesWithTheLastCheckpointUnderIt") {
    constexpr std::int32_t kP = 4;
    const std::vector<CacheGroupSpec> specs(
        3, CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1});
    for (const bool write_back_evictions : {false, true}) {
        INFO(write_back_evictions);
        BlockPool pool(/*num_lcm_blocks=*/8, {1, 1, 1});
        BlockPool host_pool(/*num_lcm_blocks=*/4, {1, 1, 1});
        CacheCoordinator coordinator = MakeCoordinator(
            specs, kP, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
            /*stream_device_cache_to_host=*/false, write_back_evictions, /*checkpoint_retention_requests=*/0);
        const BoundaryTree& tree = CacheCoordinatorTestAccess::BoundaryTreeOf(coordinator);
        const std::vector<std::string> hashes = ContentHashes({{1, 2, 3, 4}, {5, 6, 7, 8}, {9, 10, 11, 12}});
        for (std::uint32_t group = 0; group < 3; ++group) {
            CacheBlockRef block = host_pool.AcquireBlock(group);
            coordinator.Host().CacheHostBlock(block, Key(hashes[1], group), std::nullopt);
        }
        std::vector<BlockTable> tables(3);
        REQUIRE(AdmitForTest(coordinator, tables, 3 * kP));
        CacheCompletedBlocksForTest(coordinator, tables, hashes,
                                    CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                    /*first_new_prefix_page=*/0, /*num_computed_tokens=*/3 * kP,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                    /*publish_state=*/true);
        coordinator.Free(tables);
        REQUIRE(tree.Size() == 3u);
        CHECK(tree.Find(ContentHash{hashes[1]})->parent == tree.Find(ContentHash{hashes[0]}));
        CHECK(tree.Find(ContentHash{hashes[0]})->checkpoint_boundaries_in_subtree ==
              (std::array<std::int32_t, kNumCacheTiers>{1, 1, 0}));

        // The Device's checkpoint at 12 and then the Host's at 8 leave, each
        // taking the other groups' at its hash along.
        const std::optional<CacheBlockLocation> device_checkpoint =
            CacheCoordinatorTestAccess::DeviceLocationOf(coordinator, 0, Key(hashes[2], 0));
        REQUIRE(
            (device_checkpoint && CacheCoordinatorTestAccess::EvictCachedBlock(coordinator, 0, *device_checkpoint)));
        REQUIRE(CacheCoordinatorTestAccess::EvictHostCachedBlock(coordinator, Key(hashes[1], 0)));
        CHECK(coordinator.Host().NumHostCachedBlocks() == 0);
        CHECK(tree.Size() == 0u);
    }
}

// Without a prefix-closed group a publication may register nothing at all (a
// chunk end of State groups alone): the nodes it linked do not stay, whether
// a finish (CacheCompletedBlocks) or the next chunk's admission publishes it.
// The next publication that registers a checkpoint links the whole chain
// again.
TEST_CASE("BoundaryTreeStateOnlyTest.APublicationThatRegistersNothingLeavesNoNode") {
    constexpr std::int32_t kP = 4;
    for (const bool by_admission : {false, true}) {
        INFO(by_admission);
        BlockPool pool(/*num_lcm_blocks=*/8, {1});
        CacheCoordinator coordinator = MakeCoordinator(
            std::vector<CacheGroupSpec>{{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1}}, kP, pool,
            /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
            /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
        const BoundaryTree& tree = CacheCoordinatorTestAccess::BoundaryTreeOf(coordinator);
        std::vector<BlockTable> tables(1);
        REQUIRE(AdmitForTest(coordinator, tables, 8));
        const std::vector<std::string> hashes = ContentHashes({{1, 2, 3, 4}, {5, 6, 7, 8}});
        const RequestProgress chunk_end{
            .completed_pages = CompletedPages{.prefix_hashes = hashes,
                                              .first_new_prefix_page = 0,
                                              .publish_state = false,
                                              .boundary_kind = CacheBoundaryKind::kChunk},
            .num_computed_tokens = 8,
        };
        if (by_admission) {
            REQUIRE(AdmitForTest(coordinator, tables, GroupDemand{.extent = DenseGrowth{4}}, chunk_end));
        } else {
            coordinator.CacheCompletedBlocks(tables, chunk_end,
                                             CacheCoordinatorTestAccess::NextAccessEpoch(coordinator));
        }
        CHECK(tree.Size() == 0u);

        // The prompt end at 8 publishes the checkpoint over pages published
        // before.
        const RequestProgress prompt_end{
            .completed_pages = CompletedPages{.prefix_hashes = hashes,
                                              .first_new_prefix_page = 2,
                                              .publish_state = true,
                                              .boundary_kind = CacheBoundaryKind::kEndpoint},
            .num_computed_tokens = 8,
        };
        if (by_admission) {
            REQUIRE(AdmitForTest(coordinator, tables, GroupDemand{.extent = DenseGrowth{4}}, prompt_end));
        } else {
            coordinator.CacheCompletedBlocks(tables, prompt_end,
                                             CacheCoordinatorTestAccess::NextAccessEpoch(coordinator));
        }
        coordinator.Free(tables);
        REQUIRE(tree.Size() == 2u);
        CHECK(tree.Find(ContentHash{hashes[1]})->parent == tree.Find(ContentHash{hashes[0]}));
        CHECK(tree.Find(ContentHash{hashes[1]})->HasCheckpoint(static_cast<std::size_t>(CacheTier::kDevice)));
        CHECK(tree.Find(ContentHash{hashes[0]})->checkpoint_boundaries_in_subtree ==
              (std::array<std::int32_t, kNumCacheTiers>{1, 0, 0}));
        CHECK(tree.Find(ContentHash{hashes[1]})->checkpoint_boundaries_in_subtree ==
              (std::array<std::int32_t, kNumCacheTiers>{1, 0, 0}));
    }
}

// The scenario of SegmentEvictionTest.ALeafSegmentLeavesWholeWithItsCheckpoint
// without write-back: the planner takes one block at a time, as it did before
// segments. A's group-1 checkpoint alone funds the block; its eviction takes
// the rest of A's tail along, and a3 and a2 stay.
TEST_CASE_METHOD(scheduler_test::Prepared<BoundaryTreeCoordinatorTest>,
                 "BoundaryTreeCoordinatorTest.WriteThroughEvictsBlocksAsBefore") {
    PublishTwoSessionsSharingTwoPages();
    HoldFreeCapacity(pool_, /*spare_parents=*/0);
    std::vector<BlockTable> tables(4);
    REQUIRE(AdmitForTest(coordinator_, tables, coordinator_.Prober().ProbePrefix({}),
                         GroupDemand{.extent = DenseGrowth{kP}}, RequestProgress{},
                         StateStep{.kind = StateStep::Kind::kKeep}));

    for (std::uint32_t group = 0; group < 4; ++group) {
        {
            INFO("group " << group);
            CHECK_FALSE(coordinator_.GroupPrefixIndex(group).Contains(pool_, Key(a_tail_.hash.ToString(), group)));
        }
        {
            INFO("group " << group);
            CHECK(coordinator_.GroupPrefixIndex(group).Contains(pool_, Key(b_tail_.hash.ToString(), group)));
        }
    }
    for (std::size_t page = 0; page < 4; ++page) {
        {
            INFO("page " << page);
            CHECK(coordinator_.GroupPrefixIndex(0).Contains(pool_, Key(a_hashes_[page], 0)));
        }
        {
            INFO("page " << page);
            CHECK(coordinator_.GroupPrefixIndex(0).Contains(pool_, Key(b_hashes_[page], 0)));
        }
    }
    // A's tail: its KV block and three checkpoints.
    CHECK(coordinator_.DeviceEvictions().admission.blocks == 4u);
    coordinator_.Free(tables);
}

// ---------------------------------------------------------------------------
// Evicting Device cache by segments (write_back_evictions): a victim leaves
// with its checkpoint boundary, the pages only that checkpoint boundary depends
// on, and everything the Device holds under them, so no Device page outlives
// its parent. The K3 shape of BoundaryTreeCoordinatorFixture, its content
// published only through CacheCompletedBlocks so every entry is linked; each
// test holds the pool's free capacity, so its admission must evict.
// ---------------------------------------------------------------------------
class SegmentEvictionTest : public BoundaryTreeCoordinatorFixture {
protected:
    SegmentEvictionTest()
        : BoundaryTreeCoordinatorFixture(/*write_back_evictions=*/true, /*full_shard_count=*/1,
                                         /*num_snapshot_pages=*/0) {}
};

// A's checkpoint at its tail is the oldest candidate. Its segment climbs to a2,
// below the pages B shares, and leaves whole, deepest first: the tail's
// checkpoints and KV block, a3, a2. Nothing of it lies under the candidate.
TEST_CASE_METHOD(scheduler_test::Prepared<SegmentEvictionTest>,
                 "SegmentEvictionTest.ALeafSegmentLeavesWholeWithItsCheckpoint") {
    PublishTwoSessionsSharingTwoPages();
    HoldFreeCapacity(pool_, /*spare_parents=*/0);
    std::vector<BlockTable> tables(4);
    REQUIRE(AdmitForTest(coordinator_, tables, coordinator_.Prober().ProbePrefix({}),
                         GroupDemand{.extent = DenseGrowth{kP}}, RequestProgress{},
                         StateStep{.kind = StateStep::Kind::kKeep}));
    // The plan's drain finds no Host room: every segment is dropped.
    for (CacheEvictor::EvictedSegment& segment : coordinator_.TakeEvictedSegments()) {
        coordinator_.Host().SettleEvictedSegment(std::move(segment), /*placed_on_host=*/false);
    }

    for (std::uint32_t group = 0; group < 4; ++group) {
        {
            INFO("group " << group);
            CHECK_FALSE(coordinator_.GroupPrefixIndex(group).Contains(pool_, Key(a_tail_.hash.ToString(), group)));
        }
        {
            INFO("group " << group);
            CHECK(coordinator_.GroupPrefixIndex(group).Contains(pool_, Key(b_tail_.hash.ToString(), group)));
        }
    }
    for (std::size_t page = 0; page < 4; ++page) {
        {
            INFO("page " << page);
            CHECK(coordinator_.GroupPrefixIndex(0).Contains(pool_, Key(a_hashes_[page], 0)) == (page < 2));
        }
        {
            INFO("page " << page);
            CHECK(coordinator_.GroupPrefixIndex(0).Contains(pool_, Key(b_hashes_[page], 0)));
        }
    }
    {
        INFO("s0, s1, b2, b3 and tB");
        CHECK(Tree().Size() == 5u);
    }
    CHECK(NodeOf(b_hashes_[1]).checkpoint_boundaries_in_subtree == (CheckpointBoundaryCounts{1, 0}));
    // A's tail (its KV block and three checkpoints), a3 and a2.
    const CacheEvictor::DeviceEvictionStats& evictions = coordinator_.DeviceEvictions();
    CHECK(evictions.admission.blocks == 6u);
    CHECK(evictions.stranded_suffix.blocks == 0u);
    coordinator_.Free(tables);
}

// Once A's checkpoint boundary left, B's is the only one under s1 and s0: B's
// segment climbs to the root and takes the shared pages along, and the tree is
// empty.
TEST_CASE_METHOD(scheduler_test::Prepared<SegmentEvictionTest>,
                 "SegmentEvictionTest.ASharedPrefixLeavesWithItsLastSegment") {
    PublishTwoSessionsSharingTwoPages();
    HoldFreeCapacity(pool_, /*spare_parents=*/0);
    std::vector<BlockTable> first(4);
    REQUIRE(AdmitForTest(coordinator_, first, coordinator_.Prober().ProbePrefix({}),
                         GroupDemand{.extent = DenseGrowth{kP}}, RequestProgress{},
                         StateStep{.kind = StateStep::Kind::kKeep}));
    HoldFreeCapacity(pool_, /*spare_parents=*/0);
    std::vector<BlockTable> second(4);
    REQUIRE(AdmitForTest(coordinator_, second, coordinator_.Prober().ProbePrefix({}),
                         GroupDemand{.extent = DenseGrowth{kP}}, RequestProgress{},
                         StateStep{.kind = StateStep::Kind::kKeep}));
    // The plan's drain finds no Host room: every segment is dropped.
    for (CacheEvictor::EvictedSegment& segment : coordinator_.TakeEvictedSegments()) {
        coordinator_.Host().SettleEvictedSegment(std::move(segment), /*placed_on_host=*/false);
    }

    for (std::size_t page = 0; page < 4; ++page) {
        {
            INFO("page " << page);
            CHECK_FALSE(coordinator_.GroupPrefixIndex(0).Contains(pool_, Key(b_hashes_[page], 0)));
        }
    }
    for (std::uint32_t group = 0; group < 4; ++group) {
        {
            INFO("group " << group);
            CHECK_FALSE(coordinator_.GroupPrefixIndex(group).Contains(pool_, Key(b_tail_.hash.ToString(), group)));
        }
    }
    CHECK(Tree().Size() == 0u);
    // a2 and a3, then s0, s1, b2 and b3; each tail's KV block and three
    // checkpoints.
    CHECK(coordinator_.DeviceEvictions().admission.blocks == 14u);
    coordinator_.Free(first);
    coordinator_.Free(second);
}

// A checkpoint at 8 under a deeper one at 16, which the second publication left
// the older: the page at 8 still serves the deeper checkpoint boundary, so only
// the three checkpoints at 8 leave.
TEST_CASE_METHOD(scheduler_test::Prepared<SegmentEvictionTest>,
                 "SegmentEvictionTest.ANestedCheckpointLeavesWithoutItsPages") {
    std::vector<BlockTable> shorter(4);
    PublishFinal(shorter, MakeTokens(8));
    coordinator_.Free(shorter);
    std::vector<BlockTable> longer(4);
    PublishFinal(longer, MakeTokens(16));
    coordinator_.Free(longer);
    REQUIRE(NodeOf(hashes_[1]).checkpoint_boundaries_in_subtree == (CheckpointBoundaryCounts{2, 0}));
    HoldFreeCapacity(pool_, /*spare_parents=*/0);
    std::vector<BlockTable> tables(4);
    REQUIRE(AdmitForTest(coordinator_, tables, coordinator_.Prober().ProbePrefix({}),
                         GroupDemand{.extent = DenseGrowth{kP}}, RequestProgress{},
                         StateStep{.kind = StateStep::Kind::kKeep}));
    // The plan's drain finds no Host room: every segment is dropped.
    for (CacheEvictor::EvictedSegment& segment : coordinator_.TakeEvictedSegments()) {
        coordinator_.Host().SettleEvictedSegment(std::move(segment), /*placed_on_host=*/false);
    }

    for (std::uint32_t group = 1; group <= 3; ++group) {
        {
            INFO("group " << group);
            CHECK_FALSE(coordinator_.GroupPrefixIndex(group).Contains(pool_, Key(hashes_[1], group)));
        }
        {
            INFO("group " << group);
            CHECK(coordinator_.GroupPrefixIndex(group).Contains(pool_, Key(hashes_[3], group)));
        }
    }
    for (std::size_t page = 0; page < 4; ++page) {
        {
            INFO("page " << page);
            CHECK(coordinator_.GroupPrefixIndex(0).Contains(pool_, Key(hashes_[page], 0)));
        }
    }
    CHECK_FALSE(NodeOf(hashes_[1]).HasCheckpoint(kDevice));
    CHECK(NodeOf(hashes_[0]).checkpoint_boundaries_in_subtree == (CheckpointBoundaryCounts{1, 0}));
    {
        INFO("the three checkpoints at 8");
        CHECK(coordinator_.DeviceEvictions().admission.blocks == 3u);
    }
    coordinator_.Free(tables);
}

// A request reading A's group-3 checkpoint pins one member of A's checkpoint
// boundary: no part of A's segment may leave, so the planner passes over all of
// it to B's, and A's tail keeps its KV block, which one block at a time the
// group-1 checkpoint's eviction would have taken along.
TEST_CASE_METHOD(scheduler_test::Prepared<SegmentEvictionTest>,
                 "SegmentEvictionTest.APinnedCheckpointKeepsItsWholeSegment") {
    std::vector<BlockTable> a_tables(4);
    const TailPublication a_tail = *PublishFinal(a_tables, MakeTokens(18));
    const std::vector<std::string> a_hashes = hashes_;
    coordinator_.Free(a_tables);
    std::vector<BlockTable> b_tables(4);
    const TailPublication b_tail = *PublishFinal(b_tables, MakeTokens(18, 100));
    coordinator_.Free(b_tables);
    const CacheBlockRef pinned = coordinator_.GroupPrefixIndex(3).Find(pool_, Key(a_tail.hash.ToString(), 3));
    REQUIRE(static_cast<bool>(pinned));
    HoldFreeCapacity(pool_, /*spare_parents=*/0);
    std::vector<BlockTable> tables(4);
    REQUIRE(AdmitForTest(coordinator_, tables, coordinator_.Prober().ProbePrefix({}),
                         GroupDemand{.extent = DenseGrowth{kP}}, RequestProgress{},
                         StateStep{.kind = StateStep::Kind::kKeep}));

    for (std::uint32_t group = 0; group < 4; ++group) {
        {
            INFO("group " << group);
            CHECK(coordinator_.GroupPrefixIndex(group).Contains(pool_, Key(a_tail.hash.ToString(), group)));
        }
        {
            INFO("group " << group);
            CHECK_FALSE(coordinator_.GroupPrefixIndex(group).Contains(pool_, Key(b_tail.hash.ToString(), group)));
        }
    }
    for (std::size_t page = 0; page < 4; ++page) {
        {
            INFO("page " << page);
            CHECK(coordinator_.GroupPrefixIndex(0).Contains(pool_, Key(a_hashes[page], 0)));
        }
        {
            INFO("page " << page);
            CHECK_FALSE(coordinator_.GroupPrefixIndex(0).Contains(pool_, Key(hashes_[page], 0)));
        }
    }
    // B's four pages, and its tail's KV block and three checkpoints.
    CHECK(coordinator_.DeviceEvictions().admission.blocks == 8u);
    coordinator_.Free(tables);
}

// The new request resumes at 8 on A's first two Device pages and a Host
// checkpoint there, so those pages are hits it keeps: A's segment climbs no
// higher than a2. Had it taken a1 and a0, it could not have left at all.
TEST_CASE_METHOD(scheduler_test::Prepared<SegmentEvictionTest>,
                 "SegmentEvictionTest.TheSegmentClimbStopsAtProtectedHitPages") {
    const std::vector<std::int32_t> tokens = MakeTokens(18);
    std::vector<BlockTable> a_tables(4);
    const TailPublication a_tail = *PublishFinal(a_tables, tokens);
    coordinator_.Free(a_tables);
    for (std::uint32_t group = 1; group <= 3; ++group) {
        StoreOnHost(Key(hashes_[1], group));
    }
    // Six State blocks (each group's loaded checkpoint and live slot) and a
    // Full block: three spare parents, and the segment's three State parents
    // and three Full slots.
    HoldFreeCapacity(pool_, /*spare_parents=*/3);
    const std::vector<std::string> prompt_hashes{hashes_[0], hashes_[1]};
    PrefixProbe probe = coordinator_.Prober().ProbePromptPrefix(
        {.prefix_hashes = prompt_hashes, .tokens = tokens, .max_tokens = 2 * kP});
    REQUIRE(probe.device.num_common_tokens == 2 * kP);
    const CacheEvictor::DeviceEvictionStats before = coordinator_.DeviceEvictions();
    std::vector<BlockTable> tables(4);
    const std::optional<AdmissionResult> result =
        AdmitForTest(coordinator_, tables, std::move(probe), GroupDemand{.extent = DenseGrowth{kP}});
    REQUIRE(result);
    CHECK(result->device_prefix_tokens == 2 * kP);
    CHECK(result->load_pairs.size() == 3u);

    for (std::size_t page = 0; page < 4; ++page) {
        {
            INFO("page " << page);
            CHECK(coordinator_.GroupPrefixIndex(0).Contains(pool_, Key(hashes_[page], 0)) == (page < 2));
        }
    }
    for (std::uint32_t group = 0; group < 4; ++group) {
        {
            INFO("group " << group);
            CHECK_FALSE(coordinator_.GroupPrefixIndex(group).Contains(pool_, Key(a_tail.hash.ToString(), group)));
        }
    }
    // a2, a3, and the tail's KV block and three checkpoints.
    CHECK(coordinator_.DeviceEvictions().admission.blocks - before.admission.blocks == 6u);
    coordinator_.Free(tables);
}

// Two requests publish s0 and s1 at their chunk ends, then their own pages,
// tails and checkpoints at their finishes, so s1 and s0 are the oldest entries.
// Both checkpoint boundaries depend on them: they are passed over, and A's
// segment leaves without them.
TEST_CASE_METHOD(scheduler_test::Prepared<SegmentEvictionTest>,
                 "SegmentEvictionTest.APageTwoCheckpointBoundariesShareWaitsForTheLastOfThem") {
    const std::vector<std::int32_t> a = MakeTokens(18);
    std::vector<std::int32_t> b = MakeTokens(18, 100);
    std::copy_n(a.begin(), 2 * kP, b.begin());
    std::array<std::vector<BlockTable>, 2> tables{std::vector<BlockTable>(4), std::vector<BlockTable>(4)};
    std::array<std::vector<std::string>, 2> hashes;
    std::array<TailPublication, 2> tails;
    for (std::size_t r = 0; r < 2; ++r) {
        const std::vector<std::int32_t>& tokens = r == 0 ? a : b;
        REQUIRE(AdmitForTest(coordinator_, tables[r], 18));
        hashes[r] = ContentHashes({{tokens.begin(), tokens.begin() + 4},
                                   {tokens.begin() + 4, tokens.begin() + 8},
                                   {tokens.begin() + 8, tokens.begin() + 12},
                                   {tokens.begin() + 12, tokens.begin() + 16}});
        tails[r] =
            TailPublication{.tail_tokens = 2,
                            .hash = ContentHash{HashPrefixPage(token_span(tokens).subspan(4 * kP), hashes[r].back())}};
        CacheCompletedBlocksForTest(coordinator_, tables[r], std::span<const std::string>(hashes[r]).first(2),
                                    CacheCoordinatorTestAccess::NextAccessEpoch(coordinator_),
                                    /*first_new_prefix_page=*/0, /*num_computed_tokens=*/2 * kP,
                                    CacheBoundaryKind::kChunk, /*stream_completed_to_host=*/false,
                                    /*publish_state=*/false);
    }
    for (std::size_t r = 0; r < 2; ++r) {
        coordinator_.CacheCompletedBlocks(
            tables[r],
            RequestProgress{.completed_pages = CompletedPages{.prefix_hashes = hashes[r],
                                                              .first_new_prefix_page = 2,
                                                              .tail = tails[r],
                                                              .publish_state = true,
                                                              .boundary_kind = CacheBoundaryKind::kEndpoint},
                            .num_computed_tokens = 18},
            CacheCoordinatorTestAccess::NextAccessEpoch(coordinator_));
        coordinator_.Free(tables[r]);
    }
    REQUIRE(NodeOf(hashes[0][1]).checkpoint_boundaries_in_subtree == (CheckpointBoundaryCounts{2, 0}));
    HoldFreeCapacity(pool_, /*spare_parents=*/0);
    const CacheEvictor::DeviceEvictionStats before = coordinator_.DeviceEvictions();
    std::vector<BlockTable> next(4);
    REQUIRE(AdmitForTest(coordinator_, next, coordinator_.Prober().ProbePrefix({}),
                         GroupDemand{.extent = DenseGrowth{kP}}, RequestProgress{},
                         StateStep{.kind = StateStep::Kind::kKeep}));

    for (std::size_t page = 0; page < 4; ++page) {
        {
            INFO("page " << page);
            CHECK(coordinator_.GroupPrefixIndex(0).Contains(pool_, Key(hashes[0][page], 0)) == (page < 2));
        }
        {
            INFO("page " << page);
            CHECK(coordinator_.GroupPrefixIndex(0).Contains(pool_, Key(hashes[1][page], 0)));
        }
    }
    for (std::uint32_t group = 0; group < 4; ++group) {
        {
            INFO("group " << group);
            CHECK_FALSE(coordinator_.GroupPrefixIndex(group).Contains(pool_, Key(tails[0].hash.ToString(), group)));
        }
        {
            INFO("group " << group);
            CHECK(coordinator_.GroupPrefixIndex(group).Contains(pool_, Key(tails[1].hash.ToString(), group)));
        }
    }
    // A's third and fourth pages, and its tail's KV block and three
    // checkpoints.
    CHECK(coordinator_.DeviceEvictions().admission.blocks - before.admission.blocks == 6u);
    coordinator_.Free(next);
}

// A demand only the whole cache but one Full slot funds: 31 Full blocks from
// a pool of 32 parents whose free capacity is held. A's segment and B's leave
// s1 and s0, which both checkpoint boundaries depend on, for later; once the
// candidates run out, the shared pages are tried again without the checkpoint
// boundaries this plan already takes. s1 then leaves with everything under it
// (taking both segments in), and s0, its single slot not needed, stays. Block
// by block (write-through) the same admission fits; without the second try it
// would fail every time, the cache unchanged.
TEST_CASE_METHOD(scheduler_test::Prepared<SegmentEvictionTest>,
                 "SegmentEvictionTest.SharedPagesLeaveOnceEveryCheckpointBoundaryUnderThemLeaves") {
    PublishTwoSessionsSharingTwoPages();
    HoldFreeCapacity(pool_, /*spare_parents=*/0);
    std::vector<BlockTable> tables(4);
    REQUIRE(AdmitForTest(coordinator_, tables, coordinator_.Prober().ProbePrefix({}),
                         GroupDemand{.extent = DenseGrowth{31 * kP}}, RequestProgress{},
                         StateStep{.kind = StateStep::Kind::kKeep}));
    // The plan's drain finds no Host room: every segment is dropped.
    for (CacheEvictor::EvictedSegment& segment : coordinator_.TakeEvictedSegments()) {
        coordinator_.Host().SettleEvictedSegment(std::move(segment), /*placed_on_host=*/false);
    }

    for (std::size_t page = 0; page < 4; ++page) {
        {
            INFO("page " << page);
            CHECK(coordinator_.GroupPrefixIndex(0).Contains(pool_, Key(a_hashes_[page], 0)) == (page == 0));
        }
        {
            INFO("page " << page);
            CHECK(coordinator_.GroupPrefixIndex(0).Contains(pool_, Key(b_hashes_[page], 0)) == (page == 0));
        }
    }
    for (std::uint32_t group = 0; group < 4; ++group) {
        {
            INFO("group " << group);
            CHECK_FALSE(coordinator_.GroupPrefixIndex(group).Contains(pool_, Key(a_tail_.hash.ToString(), group)));
        }
        {
            INFO("group " << group);
            CHECK_FALSE(coordinator_.GroupPrefixIndex(group).Contains(pool_, Key(b_tail_.hash.ToString(), group)));
        }
    }
    {
        INFO("s0");
        CHECK(Tree().Size() == 1u);
    }
    // a2, a3, b2, b3 and s1; each tail's KV block and three checkpoints. The
    // segments keep their reason inside s1's set.
    const CacheEvictor::DeviceEvictionStats& evictions = coordinator_.DeviceEvictions();
    CHECK(evictions.admission.blocks == 13u);
    CHECK(evictions.stranded_suffix.blocks == 0u);
    coordinator_.Free(tables);
}

// The chunked prefill of StateCheckpointCascadeTest's
// RequestReclaimCountsApartFromAdmission, evicting by segments: the third
// chunk's released checkpoint at 4 leaves, the other groups' at its hash with
// it, as the request's own reclaim, and the page under it stays.
TEST_CASE_METHOD(scheduler_test::Prepared<SegmentEvictionTest>,
                 "SegmentEvictionTest.ReleasedCheckpointsCountAsTheRequestsOwnReclaim") {
    const std::vector<std::string> hashes = ContentHashes({{1, 2, 3, 4}, {5, 6, 7, 8}});
    std::vector<BlockTable> tables(4);
    REQUIRE(AdmitForTest(coordinator_, tables, kP));
    for (std::int32_t pages = 1; pages <= 2; ++pages) {
        if (pages == 2) {
            // The Full block takes the one spare parent; the three new live
            // slots need the released checkpoints' parents.
            HoldFreeCapacity(pool_, /*spare_parents=*/1);
        }
        const RequestProgress progress{
            .completed_pages = CompletedPages{.prefix_hashes = std::span<const std::string>(hashes).first(
                                                  static_cast<std::size_t>(pages)),
                                              .first_new_prefix_page = pages - 1,
                                              .publish_state = true,
                                              .boundary_kind = CacheBoundaryKind::kChunk},
            .num_computed_tokens = pages * kP,
        };
        {
            INFO("chunk " << pages + 1);
            REQUIRE(AdmitForTest(coordinator_, tables, coordinator_.Prober().ProbePrefix({}),
                                 GroupDemand{.extent = DenseGrowth{kP}}, progress));
        }
    }

    for (std::uint32_t group = 1; group <= 3; ++group) {
        {
            INFO("group " << group);
            CHECK_FALSE(coordinator_.GroupPrefixIndex(group).Contains(pool_, Key(hashes[0], group)));
        }
        {
            INFO("group " << group);
            CHECK(coordinator_.GroupPrefixIndex(group).Contains(pool_, Key(hashes[1], group)));
        }
    }
    // The three checkpoints at 4.
    const CacheEvictor::DeviceEvictionStats& evictions = coordinator_.DeviceEvictions();
    CHECK(evictions.request_reclaim.blocks == 3u);
    CHECK(evictions.admission.blocks == 0u);
    coordinator_.Free(tables);
}

TEST_CASE_METHOD(scheduler_test::Prepared<SegmentEvictionTest>,
                 "SegmentEvictionTest.AReleasedAlignedInputCanResumeAnotherBranchAfterWriteBack") {
    const std::vector<std::string> hashes = ContentHashes({{1, 2, 3, 4}, {5, 6, 7, 8}, {9, 10, 11, 12}});
    const auto prefix = std::span<const std::string>(hashes).first(2);
    std::vector<BlockTable> first(4);
    REQUIRE(AdmitForTest(coordinator_, first, 2 * kP));
    CacheCompletedBlocksForTest(coordinator_, first, prefix, CacheCoordinatorTestAccess::NextAccessEpoch(coordinator_),
                                /*first_new_prefix_page=*/0, /*num_computed_tokens=*/2 * kP,
                                CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                /*publish_state=*/true);
    coordinator_.Free(first);

    auto probe = coordinator_.Prober().ProbePrefix(prefix);
    REQUIRE(probe.device.num_common_tokens == 2 * kP);
    std::vector<BlockTable> next(4);
    const bool admitted =
        AdmitForTest(coordinator_, next, std::move(probe), GroupDemand{.extent = DenseGrowth{kP}}).has_value();
    REQUIRE(admitted);
    HoldFreeCapacity(pool_, /*spare_parents=*/0);
    // The rotation needs its old input's parents. The newer State at 12
    // cannot replace the checkpoint at 8 for a branch that diverges there.
    const RequestProgress progress{
        .completed_pages = CompletedPages{.prefix_hashes = hashes,
                                          .first_new_prefix_page = 2,
                                          .publish_state = true,
                                          .boundary_kind = CacheBoundaryKind::kEndpoint},
        .num_computed_tokens = 3 * kP,
    };
    REQUIRE(AdmitForTest(coordinator_, next, coordinator_.Prober().ProbePrefix({}),
                         GroupDemand{.extent = DenseGrowth{0}}, progress));
    CHECK(coordinator_.DeviceEvictions().request_reclaim.blocks == 3u);
    CHECK(coordinator_.Prober().ProbePrefix(prefix).device.kv_tokens == 2 * kP);
    CHECK(coordinator_.DeviceEvictions().request_reclaim_for_write_back == 3u);
    auto segments = coordinator_.TakeEvictedSegments();
    REQUIRE(segments.size() == 1u);
    REQUIRE(segments.front().members.size() == 3u);
    for (auto& member : segments.front().members) {
        CHECK(member.key.content_hash == ContentHash{hashes[1]});
        CHECK_FALSE(coordinator_.GroupPrefixIndex(member.key.group_id).Contains(pool_, member.key));
        CHECK(member.metadata.eviction.was_acquired);
        CHECK_FALSE(member.host_block);
        member.host_block = host_pool_.AcquireBlock(member.key.group_id);
        REQUIRE(member.host_block);
    }
    CHECK(coordinator_.Host().SettleEvictedSegment(std::move(segments.front()), /*placed_on_host=*/true).size() == 3u);
    const auto resumed = coordinator_.Prober().ProbePrefix(prefix);
    CHECK(resumed.device.num_common_tokens == 2 * kP);
    CHECK(resumed.host.num_common_tokens == 2 * kP);
    coordinator_.Free(next);
}

TEST_CASE_METHOD(scheduler_test::Prepared<SegmentEvictionTest>,
                 "SegmentEvictionTest.SettleEvictedSegmentReleasesMemberHostBlocksBeforeReturning") {
    const std::vector<std::int32_t> first_tokens = MakeTokens(2 * kP);
    std::vector<BlockTable> first(4);
    PublishFinal(first, first_tokens);
    coordinator_.Free(first);
    const std::vector<std::int32_t> second_tokens = MakeTokens(2 * kP, 100);
    std::vector<BlockTable> second(4);
    PublishFinal(second, second_tokens);
    coordinator_.Free(second);
    HoldFreeCapacity(pool_, /*spare_parents=*/0);
    std::vector<BlockTable> next(4);
    REQUIRE(AdmitForTest(coordinator_, next, coordinator_.Prober().ProbePrefix({}),
                         GroupDemand{.extent = DenseGrowth{kP}}));
    auto segments = coordinator_.TakeEvictedSegments();
    REQUIRE(segments.size() == 1u);
    const std::size_t num_members = segments.front().members.size();
    REQUIRE(num_members > 0u);
    for (auto& member : segments.front().members) {
        member.host_block = host_pool_.AcquireBlock(member.key.group_id);
        REQUIRE(member.host_block);
    }

    // Keep `segments` alive across settlement and inspect Host pin counts
    // inside the same full-expression as SettleEvictedSegment(...): under the
    // Itanium ABI, the caller destroys the by-value `segment` parameter only
    // at the semicolon, so clearing `published` inside this helper verifies
    // that SettleEvictedSegment released every member's Host block reference
    // before returning rather than relying on parameter destruction.
    CacheKey published_key{};
    const auto verify_placed_before_full_expression_ends = [&](std::vector<HostPublication> published) {
        REQUIRE(published.size() == num_members);
        published_key = published.front().key;
        CHECK(coordinator_.Host().NumPinnedHostCachedBlocks() == static_cast<std::int32_t>(num_members));
        published.clear();
        CHECK(coordinator_.Host().NumPinnedHostCachedBlocks() == 0);
    };
    verify_placed_before_full_expression_ends(
        coordinator_.Host().SettleEvictedSegment(std::move(segments.front()), /*placed_on_host=*/true));
    CHECK(coordinator_.Host().NumPinnedHostCachedBlocks() == 0);

    // Also verify the unplaced path releases both member Host block references
    // and preservation holds before SettleEvictedSegment returns.
    std::vector<BlockTable> third(4);
    REQUIRE(AdmitForTest(coordinator_, third, coordinator_.Prober().ProbePrefix({}),
                         GroupDemand{.extent = DenseGrowth{kP}}));
    auto unplaced_segments = coordinator_.TakeEvictedSegments();
    REQUIRE(unplaced_segments.size() == 1u);
    REQUIRE_FALSE(unplaced_segments.front().members.empty());
    CacheBlockRef host_pin = coordinator_.GroupPrefixIndex(published_key.group_id).Find(host_pool_, published_key);
    REQUIRE(host_pin);
    auto& unplaced_member = unplaced_segments.front().members.front();
    unplaced_member.host_block = host_pin;
    unplaced_member.preservation_holds =
        std::make_shared<std::vector<CacheBlockRef>>(std::vector<CacheBlockRef>{host_pin});
    host_pin.reset();
    REQUIRE(coordinator_.Host().NumPinnedHostCachedBlocks() == 1);
    const auto verify_unplaced_before_full_expression_ends = [&](const std::vector<HostPublication>& published) {
        CHECK(published.empty());
        CHECK(coordinator_.Host().NumPinnedHostCachedBlocks() == 0);
    };
    verify_unplaced_before_full_expression_ends(
        coordinator_.Host().SettleEvictedSegment(std::move(unplaced_segments.front()), /*placed_on_host=*/false));
    CHECK(coordinator_.Host().NumPinnedHostCachedBlocks() == 0);

    coordinator_.Free(third);
    coordinator_.Free(next);
}

TEST_CASE_METHOD(scheduler_test::Prepared<SegmentEvictionTest>,
                 "SegmentEvictionTest.AReleasedSupersededTailIsNotWrittenBack") {
    std::vector<BlockTable> first(4);
    const auto tail = *PublishFinal(first, MakeTokens(6));
    coordinator_.Free(first);
    const std::vector<std::int32_t> tokens = MakeTokens(8);
    const auto hashes = ContentHashes({{tokens.begin(), tokens.begin() + kP}});
    auto probe = coordinator_.Prober().ProbePromptPrefix({.prefix_hashes = hashes, .tokens = tokens, .max_tokens = 7});
    REQUIRE(probe.device.num_common_tokens == 6);
    std::vector<BlockTable> next(4);
    const auto admitted = AdmitForTest(coordinator_, next, std::move(probe), GroupDemand{.extent = DenseGrowth{2}});
    REQUIRE(admitted);
    coordinator_.MarkSupersededStateInput(tail.hash, admitted->access_epoch);
    HoldFreeCapacity(pool_, /*spare_parents=*/0);
    REQUIRE(AdmitForTest(coordinator_, next, coordinator_.Prober().ProbePrefix({}),
                         GroupDemand{.extent = DenseGrowth{0}}, RequestProgress{.num_computed_tokens = 8}));
    CHECK(coordinator_.DeviceEvictions().request_reclaim.blocks == 4u);
    CHECK(coordinator_.TakeEvictedSegments().empty());
    CHECK(coordinator_.DeviceEvictions().request_reclaim_for_write_back == 0u);
    coordinator_.Free(next);
}

// B resumes at A's tail at 18 (its KV block copied, its checkpoints claimed
// as slot 0) and computes to 24; the next chunk's rotation releases slot 0.
// That chunk needs three State parents for the new live slots and one Full
// slot, and nothing else is free: the released checkpoints' set holds the
// tail's KV block too, as their eviction takes it along, so the plan counts
// its slot and fits. Every block of the tail leaves as B's own reclaim.
TEST_CASE_METHOD(scheduler_test::Prepared<SegmentEvictionTest>,
                 "SegmentEvictionTest.AReleasedTailCheckpointLeavesWithItsTailsKvBlock") {
    std::vector<BlockTable> a_tables(4);
    const std::vector<std::int32_t> a = MakeTokens(18);
    const TailPublication a_tail = *PublishFinal(a_tables, a);
    coordinator_.Free(a_tables);
    std::vector<std::int32_t> b = MakeTokens(24, 100);
    std::copy_n(a.begin(), 18, b.begin());
    const std::vector<std::string> b_hashes = ContentHashes({{b.begin(), b.begin() + 4},
                                                             {b.begin() + 4, b.begin() + 8},
                                                             {b.begin() + 8, b.begin() + 12},
                                                             {b.begin() + 12, b.begin() + 16},
                                                             {b.begin() + 16, b.begin() + 20}});
    PrefixProbe probe =
        coordinator_.Prober().ProbePromptPrefix({.prefix_hashes = b_hashes, .tokens = b, .max_tokens = 23});
    REQUIRE(probe.device.num_common_tokens == 18);
    REQUIRE(probe.device.tail.has_value());
    std::vector<BlockTable> tables(4);
    const bool admitted =
        AdmitForTest(coordinator_, tables, std::move(probe), GroupDemand{.extent = DenseGrowth{6}}).has_value();
    REQUIRE(admitted);
    HoldFreeCapacity(pool_, /*spare_parents=*/0);
    REQUIRE(AdmitForTest(coordinator_, tables, coordinator_.Prober().ProbePrefix({}),
                         GroupDemand{.extent = DenseGrowth{kP}}, RequestProgress{.num_computed_tokens = 24}));

    for (std::uint32_t group = 0; group < 4; ++group) {
        {
            INFO("group " << group);
            CHECK_FALSE(coordinator_.GroupPrefixIndex(group).Contains(pool_, Key(a_tail.hash.ToString(), group)));
        }
    }
    for (std::size_t page = 0; page < 4; ++page) {
        {
            INFO("page " << page);
            CHECK(coordinator_.GroupPrefixIndex(0).Contains(pool_, Key(hashes_[page], 0)));
        }
    }
    // The tail's KV block and three checkpoints.
    const CacheEvictor::DeviceEvictionStats& evictions = coordinator_.DeviceEvictions();
    CHECK(evictions.request_reclaim.blocks == 4u);
    CHECK(evictions.admission.blocks == 0u);
    coordinator_.Free(tables);
}

// B resumes at A's tail at 18, as in AReleasedTailCheckpointLeavesWithItsTailsKvBlock,
// and its finish marks that tail superseded while B's table still holds its
// checkpoints (a fused finish publishes before the release). The mark only
// re-dates the tail's entries, to epoch 0. Once B releases them, the next
// admission that needs room takes them first and drops them as request
// reclaim, never written back.
TEST_CASE_METHOD(scheduler_test::Prepared<SegmentEvictionTest>,
                 "SegmentEvictionTest.AMarkUnderAHeldCheckpointTakesEffectOnceItIsReleased") {
    std::vector<BlockTable> a_tables(4);
    const std::vector<std::int32_t> a = MakeTokens(18);
    const TailPublication a_tail = *PublishFinal(a_tables, a);
    coordinator_.Free(a_tables);
    std::vector<std::int32_t> b = MakeTokens(24, 100);
    std::copy_n(a.begin(), 18, b.begin());
    const std::vector<std::string> b_hashes = ContentHashes({{b.begin(), b.begin() + 4},
                                                             {b.begin() + 4, b.begin() + 8},
                                                             {b.begin() + 8, b.begin() + 12},
                                                             {b.begin() + 12, b.begin() + 16},
                                                             {b.begin() + 16, b.begin() + 20}});
    PrefixProbe probe =
        coordinator_.Prober().ProbePromptPrefix({.prefix_hashes = b_hashes, .tokens = b, .max_tokens = 23});
    std::vector<BlockTable> tables(4);
    const std::optional<AdmissionResult> admitted =
        AdmitForTest(coordinator_, tables, std::move(probe), GroupDemand{.extent = DenseGrowth{6}});
    REQUIRE(admitted.has_value());
    REQUIRE(admitted->resumed_tail_hash == a_tail.hash);
    const auto metadata_of = [&](std::uint32_t group) {
        const CacheBlockRef block =
            coordinator_.GroupPrefixIndex(group).Find(pool_, Key(a_tail.hash.ToString(), group));
        return coordinator_.GroupPrefixIndex(group).MetadataFor(pool_, block->Location());
    };
    std::vector<PrefixCacheIndex::CachedBlockMetadata> before;
    for (std::uint32_t group = 0; group < 4; ++group) {
        before.push_back(*metadata_of(group));
        {
            INFO("group " << group);
            CHECK(before.back().eviction.last_access_epoch == admitted->access_epoch);
        }
    }

    coordinator_.MarkSupersededStateInput(a_tail.hash, admitted->access_epoch);
    for (std::uint32_t group = 0; group < 4; ++group) {
        const PrefixCacheIndex::CachedBlockMetadata after = *metadata_of(group);
        {
            INFO("group " << group);
            CHECK(after.eviction.last_access_epoch == 0u);
        }
        {
            INFO("group " << group);
            CHECK(after.eviction.logical_block_index == before[group].eviction.logical_block_index);
        }
        {
            INFO("group " << group);
            CHECK(after.eviction.boundary_kind == before[group].eviction.boundary_kind);
        }
        {
            INFO("group " << group);
            CHECK(after.eviction.was_acquired == before[group].eviction.was_acquired);
        }
    }

    coordinator_.Free(tables);
    HoldFreeCapacity(pool_, /*spare_parents=*/0);
    std::vector<BlockTable> next(4);
    REQUIRE(AdmitForTest(coordinator_, next, coordinator_.Prober().ProbePrefix({}),
                         GroupDemand{.extent = DenseGrowth{kP}}, RequestProgress{},
                         StateStep{.kind = StateStep::Kind::kKeep}));
    // The room needs A's four pages too. With the tail gone, no checkpoint
    // boundary lies under them on either tier, so they are dead and dropped as
    // well: nothing is written back.
    CHECK(coordinator_.TakeEvictedSegments().empty());
    for (std::uint32_t group = 0; group < 4; ++group) {
        {
            INFO("group " << group);
            CHECK_FALSE(coordinator_.GroupPrefixIndex(group).Contains(pool_, Key(a_tail.hash.ToString(), group)));
        }
    }
    // The tail's KV block and three checkpoints leave as the request's
    // reclaim, A's four pages as the admission's victims.
    const CacheEvictor::DeviceEvictionStats& evictions = coordinator_.DeviceEvictions();
    CHECK(evictions.request_reclaim.blocks == 4u);
    CHECK(evictions.admission.blocks == 4u);
    coordinator_.Free(next);
}

// C resumes at A's tail after B did, so the tail's entries carry C's epoch:
// B's finish leaves them unmarked, C's input until C finishes, and C's
// finish marks them.
TEST_CASE_METHOD(scheduler_test::Prepared<SegmentEvictionTest>,
                 "SegmentEvictionTest.AnEarlierFinishLeavesALaterHittersInputUnmarked") {
    std::vector<BlockTable> a_tables(4);
    const std::vector<std::int32_t> a = MakeTokens(18);
    const TailPublication a_tail = *PublishFinal(a_tables, a);
    coordinator_.Free(a_tables);
    std::vector<std::uint64_t> epochs;
    for (const std::int32_t start : {100, 200}) {
        std::vector<std::int32_t> next = MakeTokens(22, start);
        std::copy_n(a.begin(), 18, next.begin());
        const std::vector<std::string> next_hashes = ContentHashes({{next.begin(), next.begin() + 4},
                                                                    {next.begin() + 4, next.begin() + 8},
                                                                    {next.begin() + 8, next.begin() + 12},
                                                                    {next.begin() + 12, next.begin() + 16},
                                                                    {next.begin() + 16, next.begin() + 20}});
        PrefixProbe probe =
            coordinator_.Prober().ProbePromptPrefix({.prefix_hashes = next_hashes, .tokens = next, .max_tokens = 21});
        std::vector<BlockTable> tables(4);
        const std::optional<AdmissionResult> admitted =
            AdmitForTest(coordinator_, tables, std::move(probe), GroupDemand{.extent = DenseGrowth{4}});
        REQUIRE(admitted.has_value());
        REQUIRE(admitted->resumed_tail_hash == a_tail.hash);
        epochs.push_back(admitted->access_epoch);
        coordinator_.Free(tables);
    }
    REQUIRE(epochs[0] < epochs[1]);
    const auto epochs_now = [&] {
        std::vector<std::uint64_t> now;
        for (std::uint32_t group = 0; group < 4; ++group) {
            const CacheBlockRef block =
                coordinator_.GroupPrefixIndex(group).Find(pool_, Key(a_tail.hash.ToString(), group));
            now.push_back(
                coordinator_.GroupPrefixIndex(group).MetadataFor(pool_, block->Location())->eviction.last_access_epoch);
        }
        return now;
    };

    coordinator_.MarkSupersededStateInput(a_tail.hash, epochs[0]);
    {
        INFO("B's finish");
        CHECK(epochs_now() == std::vector<std::uint64_t>(4, epochs[1]));
    }
    coordinator_.MarkSupersededStateInput(a_tail.hash, epochs[1]);
    {
        INFO("C's finish");
        CHECK(epochs_now() == std::vector<std::uint64_t>(4, 0));
    }
}

// A's two pages, published without a checkpoint, are older than B's two and
// share a Full parent with them. A fresh request needs six State parents and
// a Full block, five parents are spare: A's set (a1, then a0 taking it in)
// frees no parent; B's segment frees its three State parents and, with A's,
// the shared Full parent. Restoring newest first, B's set is still needed and
// A's is not: it returns whole, where block by block a1 would stay evicted.
TEST_CASE_METHOD(scheduler_test::Prepared<SegmentEvictionTest>, "SegmentEvictionTest.TheRestorePassReturnsWholeSets") {
    const std::vector<std::int32_t> a = MakeTokens(2 * kP);
    const std::vector<std::string> a_hashes = ContentHashes({{a.begin(), a.begin() + kP}, {a.begin() + kP, a.end()}});
    std::vector<BlockTable> a_tables(4);
    REQUIRE(AdmitForTest(coordinator_, a_tables, 2 * kP));
    CacheCompletedBlocksForTest(coordinator_, a_tables, a_hashes,
                                CacheCoordinatorTestAccess::NextAccessEpoch(coordinator_),
                                /*first_new_prefix_page=*/0, /*num_computed_tokens=*/2 * kP,
                                CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                /*publish_state=*/false);
    coordinator_.Free(a_tables);
    std::vector<BlockTable> b_tables(4);
    PublishFinal(b_tables, MakeTokens(2 * kP, 100));
    coordinator_.Free(b_tables);
    HoldFreeCapacity(pool_, /*spare_parents=*/5);
    std::vector<BlockTable> tables(4);
    REQUIRE(AdmitForTest(coordinator_, tables, coordinator_.Prober().ProbePrefix({}),
                         GroupDemand{.extent = DenseGrowth{kP}}, RequestProgress{},
                         StateStep{.kind = StateStep::Kind::kRotate, .checkpoint = true}));

    for (const std::string& hash : a_hashes) {
        CHECK(coordinator_.GroupPrefixIndex(0).Contains(pool_, Key(hash, 0)));
    }
    for (const std::string& hash : hashes_) {
        CHECK_FALSE(coordinator_.GroupPrefixIndex(0).Contains(pool_, Key(hash, 0)));
    }
    for (std::uint32_t group = 1; group <= 3; ++group) {
        {
            INFO("group " << group);
            CHECK_FALSE(coordinator_.GroupPrefixIndex(group).Contains(pool_, Key(hashes_[1], group)));
        }
    }
    // B's two pages and three checkpoints.
    CHECK(coordinator_.DeviceEvictions().admission.blocks == 5u);
    coordinator_.Free(tables);
}

// A set that cannot leave passes over only the blocks that would expand to it
// again. X = x0 x1, its checkpoint at x1, is the oldest; A resumed at X and
// keeps running: its table holds x0, x1 and its chunk's page a2, and its next
// chunk released X's checkpoint from slot 0. B = x0 x1 b2 b3, newer, keeps its
// checkpoint on the Host alone. X's checkpoint is the first candidate: its
// segment cannot climb past x1 and holds a2, in use, so it stays -- but b2 and
// b3 beside a2 form sets of their own, and b3 alone funds the Full block a
// fresh request needs.
TEST_CASE_METHOD(scheduler_test::Prepared<SegmentEvictionTest>,
                 "SegmentEvictionTest.AFailedSetLeavesAnIdleBranchBesideItsPinsEvictable") {
    const std::vector<std::int32_t> x = MakeTokens(2 * kP);
    std::vector<BlockTable> x_tables(4);
    PublishFinal(x_tables, x);
    const std::vector<std::string> x_hashes = hashes_;
    coordinator_.Free(x_tables);

    std::vector<std::int32_t> a = x;
    const std::vector<std::int32_t> a_more = MakeTokens(kP, 200);
    a.insert(a.end(), a_more.begin(), a_more.end());
    const std::vector<std::string> a_hashes = ContentHashes(
        {{a.begin(), a.begin() + kP}, {a.begin() + kP, a.begin() + 2 * kP}, {a.begin() + 2 * kP, a.end()}});
    const std::vector<std::string> a_prompt{a_hashes[0], a_hashes[1]};
    PrefixProbe probe =
        coordinator_.Prober().ProbePromptPrefix({.prefix_hashes = a_prompt, .tokens = a, .max_tokens = 2 * kP});
    REQUIRE(probe.device.num_common_tokens == 2 * kP);
    std::vector<BlockTable> a_tables(4);
    const bool admitted =
        AdmitForTest(coordinator_, a_tables, std::move(probe), GroupDemand{.extent = DenseGrowth{kP}}).has_value();
    REQUIRE(admitted);
    REQUIRE(AdmitForTest(coordinator_, a_tables, coordinator_.Prober().ProbePrefix({}),
                         GroupDemand{.extent = DenseGrowth{kP}},
                         RequestProgress{.completed_pages = CompletedPages{.prefix_hashes = a_hashes,
                                                                           .first_new_prefix_page = 2,
                                                                           .publish_state = false,
                                                                           .boundary_kind = CacheBoundaryKind::kChunk},
                                         .num_computed_tokens = 3 * kP}));

    std::vector<std::int32_t> b = x;
    const std::vector<std::int32_t> b_more = MakeTokens(2 * kP, 300);
    b.insert(b.end(), b_more.begin(), b_more.end());
    std::vector<BlockTable> b_tables(4);
    PublishFinal(b_tables, b);
    const std::vector<std::string> b_hashes = hashes_;
    coordinator_.Free(b_tables);
    for (std::uint32_t group = 1; group <= 3; ++group) {
        StoreOnHost(Key(b_hashes[3], group));
    }
    EvictOnDevice(Key(b_hashes[3], 1));  // the State cascade takes groups 2 and 3 along
    REQUIRE(NodeOf(x_hashes[1]).checkpoint_boundaries_in_subtree == (CheckpointBoundaryCounts{1, 1}));
    REQUIRE(NodeOf(b_hashes[3]).checkpoint_boundaries_in_subtree == (CheckpointBoundaryCounts{0, 1}));
    REQUIRE(NodeOf(a_hashes[2]).parent == &NodeOf(x_hashes[1]));
    for (std::uint32_t group = 1; group <= 3; ++group) {
        const CacheBlockRef x_checkpoint = coordinator_.GroupPrefixIndex(group).Find(pool_, Key(x_hashes[1], group));
        {
            INFO("only the index holds X's checkpoint, group " << group);
            REQUIRE(x_checkpoint.use_count() == 2);
        }
        {
            INFO("X's checkpoint is older than B's pages, group " << group);
            REQUIRE(coordinator_.GroupPrefixIndex(group)
                        .MetadataFor(pool_, x_checkpoint->Location())
                        ->eviction.last_access_epoch <
                    coordinator_.GroupPrefixIndex(0)
                        .MetadataFor(
                            pool_, *CacheCoordinatorTestAccess::DeviceLocationOf(coordinator_, 0, Key(b_hashes[3], 0)))
                        ->eviction.last_access_epoch);
        }
    }

    HoldFreeCapacity(pool_, /*spare_parents=*/0);
    std::vector<BlockTable> tables(4);
    REQUIRE(AdmitForTest(coordinator_, tables, coordinator_.Prober().ProbePrefix({}),
                         GroupDemand{.extent = DenseGrowth{kP}}, RequestProgress{},
                         StateStep{.kind = StateStep::Kind::kKeep}));

    CHECK_FALSE(coordinator_.GroupPrefixIndex(0).Contains(pool_, Key(b_hashes[3], 0)));
    CHECK(coordinator_.GroupPrefixIndex(0).Contains(pool_, Key(b_hashes[2], 0)));
    for (std::uint32_t group = 1; group <= 3; ++group) {
        {
            INFO("group " << group);
            CHECK(coordinator_.GroupPrefixIndex(group).Contains(pool_, Key(x_hashes[1], group)));
        }
    }
    // b3; the setup's eviction of B's three Device checkpoints before it.
    const CacheEvictor::DeviceEvictionStats& evictions = coordinator_.DeviceEvictions();
    CHECK(evictions.admission.blocks == 4u);
    CHECK(evictions.stranded_suffix.blocks == 0u);
    CHECK(evictions.request_reclaim.blocks == 0u);
    coordinator_.Free(tables);
    coordinator_.Free(a_tables);

    // The rejected set's other branch stayed eligible above. A later plan
    // must also reconsider that set after its blocking owners release it.
    HoldFreeCapacity(pool_, /*spare_parents=*/0);
    std::vector<BlockTable> retry(4);
    REQUIRE(AdmitForTest(coordinator_, retry, coordinator_.Prober().ProbePrefix({}),
                         GroupDemand{.extent = DenseGrowth{kP}}, RequestProgress{},
                         StateStep{.kind = StateStep::Kind::kKeep}));
    CHECK_FALSE(coordinator_.GroupPrefixIndex(0).Contains(pool_, Key(a_hashes[2], 0)));
    for (std::uint32_t group = 1; group <= 3; ++group) {
        CHECK_FALSE(coordinator_.GroupPrefixIndex(group).Contains(pool_, Key(x_hashes[1], group)));
    }
    coordinator_.Free(retry);
}

// The same with nothing running: the hits an admission keeps hold a set back
// alike. X = x0 x1, its checkpoint at x1, is the oldest; C = x0 x1 c2 c3 and
// then B = x0 x1 b2 b3 keep their checkpoints on the Host alone. R, C's next
// turn, resumes at 16 on C's Device pages and its Host checkpoint, so x0 x1
// c2 c3 are hits it keeps and X's checkpoint is not. X's segment holds c2
// and c3 and stays, but B's branch beside them may leave: R's six State
// blocks take the six spare parents, and b3 alone funds its Full block.
TEST_CASE_METHOD(scheduler_test::Prepared<SegmentEvictionTest>,
                 "SegmentEvictionTest.KeptHitsLeaveAnIdleBranchBesideThemEvictable") {
    const std::vector<std::int32_t> x = MakeTokens(2 * kP);
    std::vector<BlockTable> x_tables(4);
    PublishFinal(x_tables, x);
    const std::vector<std::string> x_hashes = hashes_;
    coordinator_.Free(x_tables);
    std::array<std::vector<std::int32_t>, 2> branch;
    std::array<std::vector<std::string>, 2> branch_hashes;
    for (std::size_t s = 0; s < 2; ++s) {  // C, then B
        branch[s] = x;
        const std::vector<std::int32_t> more = MakeTokens(2 * kP, 300 + 100 * static_cast<std::int32_t>(s));
        branch[s].insert(branch[s].end(), more.begin(), more.end());
        std::vector<BlockTable> tables(4);
        PublishFinal(tables, branch[s]);
        branch_hashes[s] = hashes_;
        coordinator_.Free(tables);
        for (std::uint32_t group = 1; group <= 3; ++group) {
            StoreOnHost(Key(branch_hashes[s][3], group));
        }
        EvictOnDevice(Key(branch_hashes[s][3], 1));
    }
    const std::vector<std::string>& c_hashes = branch_hashes[0];
    const std::vector<std::string>& b_hashes = branch_hashes[1];
    REQUIRE(NodeOf(x_hashes[1]).checkpoint_boundaries_in_subtree == (CheckpointBoundaryCounts{1, 2}));

    std::vector<std::int32_t> r = branch[0];
    const std::vector<std::int32_t> r_more = MakeTokens(kP, 600);
    r.insert(r.end(), r_more.begin(), r_more.end());
    PrefixProbe probe =
        coordinator_.Prober().ProbePromptPrefix({.prefix_hashes = c_hashes, .tokens = r, .max_tokens = 4 * kP});
    REQUIRE(probe.device.num_common_tokens == 4 * kP);
    HoldFreeCapacity(pool_, /*spare_parents=*/6);
    std::vector<BlockTable> tables(4);
    const std::optional<AdmissionResult> result =
        AdmitForTest(coordinator_, tables, std::move(probe), GroupDemand{.extent = DenseGrowth{kP}});
    REQUIRE(result.has_value());
    CHECK(result->device_prefix_tokens == 4 * kP);
    {
        INFO("C's checkpoint from the Host");
        CHECK(result->load_pairs.size() == 3u);
    }

    CHECK_FALSE(coordinator_.GroupPrefixIndex(0).Contains(pool_, Key(b_hashes[3], 0)));
    CHECK(coordinator_.GroupPrefixIndex(0).Contains(pool_, Key(b_hashes[2], 0)));
    CHECK(coordinator_.GroupPrefixIndex(0).Contains(pool_, Key(c_hashes[3], 0)));
    for (std::uint32_t group = 1; group <= 3; ++group) {
        {
            INFO("group " << group);
            CHECK(coordinator_.GroupPrefixIndex(group).Contains(pool_, Key(x_hashes[1], group)));
        }
    }
    // b3; the setup's evictions of C's and B's three Device checkpoints each
    // before it.
    const CacheEvictor::DeviceEvictionStats& evictions = coordinator_.DeviceEvictions();
    CHECK(evictions.admission.blocks == 7u);
    CHECK(evictions.stranded_suffix.blocks == 0u);
    coordinator_.Free(tables);
}

// A session the Device holds with no checkpoint under it, its checkpoint on
// the Host alone: what a request leaves behind that resumed on the whole
// session from the Host (its admission publishes the pages it loads back on
// the Device, the checkpoint goes to its own slot) and was then aborted. No
// segment climbs, so each page the demand needs is a candidate of its own,
// deepest first, whose set takes the one under it over whole; the first two
// pages stay. The four that leave form one segment, deepest first, each held
// on the Host already.
TEST_CASE_METHOD(scheduler_test::Prepared<SegmentEvictionTest>,
                 "SegmentEvictionTest.ASessionWithoutADeviceCheckpointLeavesFromItsSuffix") {
    std::vector<BlockTable> published(4);
    PublishFinal(published, MakeTokens(6 * kP));
    coordinator_.Free(published);
    for (const std::string& hash : hashes_) {
        StoreOnHost(Key(hash, 0));
    }
    for (std::uint32_t group = 1; group <= 3; ++group) {
        StoreOnHost(Key(hashes_[5], group));
    }
    EvictOnDevice(Key(hashes_[5], 1));  // the State cascade takes groups 2 and 3 along
    for (const std::string& hash : hashes_) {
        REQUIRE(NodeOf(hash).OnDevice());
        REQUIRE(NodeOf(hash).checkpoint_boundaries_in_subtree == (CheckpointBoundaryCounts{0, 1}));
    }

    HoldFreeCapacity(pool_, /*spare_parents=*/0);
    const CacheEvictor::DeviceEvictionStats before = coordinator_.DeviceEvictions();
    std::vector<BlockTable> tables(4);
    REQUIRE(AdmitForTest(coordinator_, tables, coordinator_.Prober().ProbePrefix({}),
                         GroupDemand{.extent = DenseGrowth{4 * kP}}, RequestProgress{},
                         StateStep{.kind = StateStep::Kind::kKeep}));
    std::vector<CacheEvictor::EvictedSegment> segments = coordinator_.TakeEvictedSegments();
    REQUIRE(segments.size() == 1u);
    std::vector<std::string> order;
    for (const CacheEvictor::EvictedBlock& member : segments[0].members) {
        order.push_back(member.key.content_hash.ToString());
        {
            INFO("held on the Host since it was stored there");
            CHECK(static_cast<bool>(member.host_block));
        }
    }
    CHECK(order == (std::vector<std::string>{hashes_[5], hashes_[4], hashes_[3], hashes_[2]}));
    REQUIRE(coordinator_.Host().NumPinnedHostCachedBlocks() == 4);
    coordinator_.Host().SettleEvictedSegment(std::move(segments[0]), /*placed_on_host=*/true);
    CHECK(coordinator_.Host().NumPinnedHostCachedBlocks() == 0);

    for (std::size_t page = 0; page < 6; ++page) {
        {
            INFO("page " << page);
            CHECK(coordinator_.GroupPrefixIndex(0).Contains(pool_, Key(hashes_[page], 0)) == (page < 2));
        }
        {
            INFO("page " << page);
            CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_[page], 0)));
        }
    }
    // The last four pages, each a victim chosen for itself.
    const CacheEvictor::DeviceEvictionStats& evictions = coordinator_.DeviceEvictions();
    CHECK(evictions.admission.blocks - before.admission.blocks == 4u);
    CHECK(evictions.stranded_suffix.blocks == 0u);
    coordinator_.Free(tables);
}

// Without a State group nothing is a checkpoint boundary, and a candidate's set
// is its page and everything under it. A Full group of four blocks per parent
// in a pool of one parent; the finish published p2 and p3 after a chunk end
// published p0 and p1, so p1 is the oldest candidate past p0's suffix order.
TEST_CASE("SegmentEvictionWithoutStateTest.AMiddlePageTakesItsDeviceSuffix") {
    constexpr std::int32_t kP = 4;
    BlockPool pool(/*num_lcm_blocks=*/1, {4});
    BlockPool host_pool(/*num_lcm_blocks=*/1, {4});
    CacheCoordinator coordinator = MakeCoordinator(
        std::vector<CacheGroupSpec>{
            {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 4, .block_granularity = kP}},
        kP, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
    const std::vector<std::string> hashes =
        ContentHashes({{1, 2, 3, 4}, {5, 6, 7, 8}, {9, 10, 11, 12}, {13, 14, 15, 16}});
    std::vector<BlockTable> tables(1);
    REQUIRE(AdmitForTest(coordinator, tables, 4 * kP));
    CacheCompletedBlocksForTest(coordinator, tables, std::span<const std::string>(hashes).first(2),
                                CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                /*first_new_prefix_page=*/0, /*num_computed_tokens=*/2 * kP, CacheBoundaryKind::kChunk,
                                /*stream_completed_to_host=*/false, /*publish_state=*/false);
    CacheCompletedBlocksForTest(coordinator, tables, hashes, CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                /*first_new_prefix_page=*/2, /*num_computed_tokens=*/4 * kP,
                                CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                /*publish_state=*/false);
    coordinator.Free(tables);
    REQUIRE(pool.NumFreeSlots(0) == 0);

    std::vector<BlockTable> next(1);
    REQUIRE(AdmitForTest(coordinator, next, kP));
    // The plan's drain finds no Host room: the segment is dropped.
    for (CacheEvictor::EvictedSegment& segment : coordinator.TakeEvictedSegments()) {
        coordinator.Host().SettleEvictedSegment(std::move(segment), /*placed_on_host=*/false);
    }
    for (std::size_t page = 0; page < 4; ++page) {
        {
            INFO("page " << page);
            CHECK(coordinator.GroupPrefixIndex(0).Contains(pool, Key(hashes[page], 0)) == (page == 0));
        }
    }
    const CacheEvictor::DeviceEvictionStats& evictions = coordinator.DeviceEvictions();
    CHECK(evictions.admission.blocks == 1u);
    CHECK(evictions.stranded_suffix.blocks == 2u);
    // No page is left on the Device without its parent.
    CHECK(CacheCoordinatorTestAccess::BoundaryTreeOf(coordinator).Size() == 1u);
    coordinator.Free(next);
}

// p3 is the first candidate and its set is p3 alone; p2's set is p2 and p3,
// so it takes p3's set in whole, and p3 still counts as a victim chosen for
// itself, not as p2's stranded suffix.
TEST_CASE("SegmentEvictionWithoutStateTest.ASetAbsorbsTheSetsBelowIt") {
    constexpr std::int32_t kP = 4;
    BlockPool pool(/*num_lcm_blocks=*/1, {4});
    BlockPool host_pool(/*num_lcm_blocks=*/1, {4});
    CacheCoordinator coordinator = MakeCoordinator(
        std::vector<CacheGroupSpec>{
            {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 4, .block_granularity = kP}},
        kP, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
    const std::vector<std::string> hashes =
        ContentHashes({{1, 2, 3, 4}, {5, 6, 7, 8}, {9, 10, 11, 12}, {13, 14, 15, 16}});
    std::vector<BlockTable> tables(1);
    REQUIRE(AdmitForTest(coordinator, tables, 4 * kP));
    CacheCompletedBlocksForTest(coordinator, tables, hashes, CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                /*first_new_prefix_page=*/0, /*num_computed_tokens=*/4 * kP,
                                CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                /*publish_state=*/false);
    coordinator.Free(tables);

    std::vector<BlockTable> next(1);
    REQUIRE(AdmitForTest(coordinator, next, 2 * kP));
    for (std::size_t page = 0; page < 4; ++page) {
        {
            INFO("page " << page);
            CHECK(coordinator.GroupPrefixIndex(0).Contains(pool, Key(hashes[page], 0)) == (page < 2));
        }
    }
    const CacheEvictor::DeviceEvictionStats& evictions = coordinator.DeviceEvictions();
    CHECK(evictions.admission.blocks == 2u);
    CHECK(evictions.stranded_suffix.blocks == 0u);
    coordinator.Free(next);
}

// A sliding window's block only shortens which boundaries its prefix resumes
// at, so it leaves alone even when evicting by segments: the finish published
// the two window blocks behind 16 (window 8), the oldest candidates; the fresh
// request's two blocks take their parents, and no Full page goes.
TEST_CASE("SegmentEvictionWithoutStateTest.SlidingWindowBlocksStillLeaveAlone") {
    constexpr std::int32_t kP = 4;
    BlockPool pool(/*num_lcm_blocks=*/8, {1, 1});
    BlockPool host_pool(/*num_lcm_blocks=*/8, {1, 1});
    CacheCoordinator coordinator = MakeCoordinator(
        std::vector<CacheGroupSpec>{
            {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kP},
            {.attn_kind = AttnKind::kSlidingWindow,
             .sliding_window = 2 * kP,
             .cache_blocks_per_lcm_block = 1,
             .block_granularity = kP}},
        kP, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
    const std::vector<std::string> hashes =
        ContentHashes({{1, 2, 3, 4}, {5, 6, 7, 8}, {9, 10, 11, 12}, {13, 14, 15, 16}});
    std::vector<BlockTable> tables(2);
    REQUIRE(AdmitForTest(coordinator, tables, 4 * kP));
    CacheCompletedBlocksForTest(coordinator, tables, hashes, CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                /*first_new_prefix_page=*/0, /*num_computed_tokens=*/4 * kP,
                                CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                /*publish_state=*/false);
    coordinator.Free(tables);
    REQUIRE(coordinator.GroupPrefixIndex(1).NumEntries(pool) == 2);
    const std::vector<CacheBlockRef> held = pool.AcquireBlocks(0, pool.NumEmptyLcmBlocks());

    std::vector<BlockTable> next(2);
    REQUIRE(AdmitForTest(coordinator, next, kP));
    CHECK(coordinator.GroupPrefixIndex(1).NumEntries(pool) == 0);
    CHECK(coordinator.GroupPrefixIndex(0).NumEntries(pool) == 4);
    {
        INFO("the two window blocks");
        CHECK(coordinator.DeviceEvictions().admission.blocks == 2u);
    }
    coordinator.Free(next);
}

// Without a prefix-closed group the Device may hold nothing at a page above a
// checkpoint it holds: a State group keeps no entry for the pages before its
// checkpoint. A segment's climb stops below such a page, which the walk down
// would not enter: the checkpoint at 12 leaves alone. One State group in a
// pool of four blocks; the checkpoint holds one, the test two more, and a
// fresh request needs two.
TEST_CASE("SegmentEvictionWithoutAClosedGroupTest.TheClimbStopsBelowAPageTheDeviceDoesNotHold") {
    constexpr std::int32_t kP = 4;
    BlockPool pool(/*num_lcm_blocks=*/4, {1});
    BlockPool host_pool(/*num_lcm_blocks=*/4, {1});
    CacheCoordinator coordinator = MakeCoordinator(
        std::vector<CacheGroupSpec>{{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1}}, kP, pool,
        /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
    const BoundaryTree& tree = CacheCoordinatorTestAccess::BoundaryTreeOf(coordinator);
    const std::vector<std::string> hashes = ContentHashes({{1, 2, 3, 4}, {5, 6, 7, 8}, {9, 10, 11, 12}});
    std::vector<BlockTable> tables(1);
    REQUIRE(AdmitForTest(coordinator, tables, 3 * kP));
    CacheCompletedBlocksForTest(coordinator, tables, hashes, CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                /*first_new_prefix_page=*/0, /*num_computed_tokens=*/3 * kP,
                                CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                /*publish_state=*/true);
    coordinator.Free(tables);
    REQUIRE_FALSE(tree.Find(ContentHash{hashes[1]})->OnDevice());
    REQUIRE(tree.Find(ContentHash{hashes[0]})->checkpoint_boundaries_in_subtree ==
            (std::array<std::int32_t, kNumCacheTiers>{1, 0, 0}));
    const std::vector<CacheBlockRef> held = pool.AcquireBlocks(0, pool.NumEmptyLcmBlocks());

    std::vector<BlockTable> next(1);
    REQUIRE(AdmitForTest(coordinator, next, kP));
    // The plan's drain finds no Host room: the segment is dropped.
    std::vector<CacheEvictor::EvictedSegment> segments = coordinator.TakeEvictedSegments();
    REQUIRE(segments.size() == 1u);
    CHECK(segments[0].members.size() == 1u);
    coordinator.Host().SettleEvictedSegment(std::move(segments[0]), /*placed_on_host=*/false);
    CHECK_FALSE(coordinator.GroupPrefixIndex(0).Contains(pool, Key(hashes[2], 0)));
    const CacheEvictor::DeviceEvictionStats& evictions = coordinator.DeviceEvictions();
    CHECK(evictions.admission.blocks == 1u);
    CHECK(evictions.stranded_suffix.blocks == 0u);
    CHECK(tree.Size() == 0u);
    coordinator.Free(next);
}

// The same over the pages a sliding window left behind: a window of two pages
// keeps blocks at the last two of four pages, over the checkpoint at 16. The
// fresh request needs three parents, all held but those the cache fills: the
// checkpoint's segment climbs to the window's first page and no further, and
// takes in the two window blocks, chosen alone before it.
TEST_CASE("SegmentEvictionWithoutAClosedGroupTest.TheClimbStopsBelowAPageTheWindowLeftBehind") {
    constexpr std::int32_t kP = 4;
    BlockPool pool(/*num_lcm_blocks=*/8, {1, 1});
    BlockPool host_pool(/*num_lcm_blocks=*/8, {1, 1});
    CacheCoordinator coordinator = MakeCoordinator(
        std::vector<CacheGroupSpec>{{.attn_kind = AttnKind::kSlidingWindow,
                                     .sliding_window = 2 * kP,
                                     .cache_blocks_per_lcm_block = 1,
                                     .block_granularity = kP},
                                    {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1}},
        kP, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
    const BoundaryTree& tree = CacheCoordinatorTestAccess::BoundaryTreeOf(coordinator);
    const std::vector<std::string> hashes =
        ContentHashes({{1, 2, 3, 4}, {5, 6, 7, 8}, {9, 10, 11, 12}, {13, 14, 15, 16}});
    std::vector<BlockTable> tables(2);
    REQUIRE(AdmitForTest(coordinator, tables, 4 * kP));
    CacheCompletedBlocksForTest(coordinator, tables, hashes, CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                /*first_new_prefix_page=*/0, /*num_computed_tokens=*/4 * kP,
                                CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                /*publish_state=*/true);
    coordinator.Free(tables);
    REQUIRE(coordinator.GroupPrefixIndex(0).NumEntries(pool) == 2);
    REQUIRE_FALSE(tree.Find(ContentHash{hashes[1]})->OnDevice());
    REQUIRE(tree.Find(ContentHash{hashes[2]})->OnDevice());
    const std::vector<CacheBlockRef> held = pool.AcquireBlocks(0, pool.NumEmptyLcmBlocks());

    std::vector<BlockTable> next(2);
    REQUIRE(AdmitForTest(coordinator, next, kP));
    // The plan's drain finds no Host room: the segment is dropped.
    std::vector<CacheEvictor::EvictedSegment> segments = coordinator.TakeEvictedSegments();
    REQUIRE(segments.size() == 1u);
    CHECK(segments[0].members.size() == 3u);
    coordinator.Host().SettleEvictedSegment(std::move(segments[0]), /*placed_on_host=*/false);
    CHECK(coordinator.GroupPrefixIndex(0).NumEntries(pool) == 0);
    CHECK(coordinator.GroupPrefixIndex(1).NumEntries(pool) == 0);
    // The two window blocks and the checkpoint.
    const CacheEvictor::DeviceEvictionStats& evictions = coordinator.DeviceEvictions();
    CHECK(evictions.admission.blocks == 3u);
    CHECK(evictions.stranded_suffix.blocks == 0u);
    CHECK(tree.Size() == 0u);
    coordinator.Free(next);
}

// Two coordinators fed the same publications and admissions evict the same
// segments in the same order: every decision follows the tree's insertion order
// and the planner's keys, never an address. K3 shape in a pool of 16 parents,
// the Full group's pages dealt over the parameter's KV-parallel shards;
// sessions of 18 tokens fork from the first at varying pages.
class SegmentEvictionMirrorTest : public scheduler_test::Fixture, public scheduler_test::Parameter<std::int32_t> {};

const auto kSegmentEvictionMirrorTestCases =
    scheduler_test::NumberedCases<SegmentEvictionMirrorTest::ParamType>(std::array{1, 2, 4});

PARAMETERIZED_TEST_CASE(SegmentEvictionMirrorTest, EvictionSetsMatchOnTwoMirroredCoordinators, "KvShards") {
    constexpr std::int32_t kP = 4;
    const std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kFull,
         .cache_blocks_per_lcm_block = 4,
         .block_granularity = kP,
         .shard_count = GetParam()},
        {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
        {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
        {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0}};
    BlockPool first_pool(/*num_lcm_blocks=*/16, {4, 1, 1, 1});
    BlockPool second_pool(/*num_lcm_blocks=*/16, {4, 1, 1, 1});
    BlockPool first_host(/*num_lcm_blocks=*/1, {4, 1, 1, 1});
    BlockPool second_host(/*num_lcm_blocks=*/1, {4, 1, 1, 1});
    std::array<CacheCoordinator, 2> coordinators{
        MakeCoordinator(specs, kP, first_pool, /*enable_l3_storage=*/false, &first_host, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true,
                        /*checkpoint_retention_requests=*/0),
        MakeCoordinator(specs, kP, second_pool, /*enable_l3_storage=*/false, &second_host, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true,
                        /*checkpoint_retention_requests=*/0)};
    const std::array<BlockPool*, 2> pools{&first_pool, &second_pool};
    const std::vector<std::int32_t> trunk = MakeTokens(18);
    for (std::int32_t session = 0; session < 12; ++session) {
        std::vector<std::int32_t> tokens = MakeTokens(18, 100 * (session + 1));
        std::copy_n(trunk.begin(), session % 4 * kP, tokens.begin());
        std::vector<std::vector<std::int32_t>> pages;
        for (std::int32_t page = 0; page < 4; ++page) {
            pages.emplace_back(tokens.begin() + page * kP, tokens.begin() + (page + 1) * kP);
        }
        const std::vector<std::string> hashes = ContentHashes(pages);
        const TailPublication tail{
            .tail_tokens = 2, .hash = ContentHash{HashPrefixPage(token_span(tokens).subspan(4 * kP), hashes.back())}};
        std::array<std::optional<AdmissionResult>, 2> admitted;
        for (std::size_t c = 0; c < 2; ++c) {
            std::vector<BlockTable> tables(4);
            admitted[c] = AdmitForTest(coordinators[c], tables, 18);
            if (admitted[c]) {
                coordinators[c].CacheCompletedBlocks(
                    tables,
                    RequestProgress{.completed_pages = CompletedPages{.prefix_hashes = hashes,
                                                                      .first_new_prefix_page = 0,
                                                                      .tail = tail,
                                                                      .publish_state = true,
                                                                      .boundary_kind = CacheBoundaryKind::kEndpoint},
                                    .num_computed_tokens = 18},
                    CacheCoordinatorTestAccess::NextAccessEpoch(coordinators[c]));
            }
            coordinators[c].Free(tables);
        }
        {
            INFO("session " << session);
            REQUIRE(admitted[0].has_value() == admitted[1].has_value());
        }
        if (admitted[0]) {
            {
                INFO("session " << session);
                CHECK(admitted[0]->new_page_ids == admitted[1]->new_page_ids);
            }
        }
        const CacheEvictor::DeviceEvictionStats& lhs = coordinators[0].DeviceEvictions();
        const CacheEvictor::DeviceEvictionStats& rhs = coordinators[1].DeviceEvictions();
        {
            INFO("session " << session);
            CHECK(lhs.admission.blocks == rhs.admission.blocks);
        }
        {
            INFO("session " << session);
            CHECK(lhs.stranded_suffix.blocks == rhs.stranded_suffix.blocks);
        }
        {
            INFO("session " << session);
            CHECK(lhs.request_reclaim.blocks == rhs.request_reclaim.blocks);
        }
        for (std::size_t group = 0; group < specs.size(); ++group) {
            {
                INFO("session " << session);
                CHECK(coordinators[0].GroupPrefixIndex(static_cast<std::int32_t>(group)).NumEntries(*pools[0]) ==
                      coordinators[1].GroupPrefixIndex(static_cast<std::int32_t>(group)).NumEntries(*pools[1]));
            }
        }
        {
            INFO("session " << session);
            CHECK(pools[0]->NumEmptyLcmBlocks() == pools[1]->NumEmptyLcmBlocks());
        }
    }
    {
        INFO("the pool forced segment evictions");
        CHECK(coordinators[0].DeviceEvictions().admission.blocks > 0u);
    }
}

}  // namespace

}  // namespace tokenspeed::test
