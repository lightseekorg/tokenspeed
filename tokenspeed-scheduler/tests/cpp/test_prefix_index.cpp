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

#include "death_test.h"
#include "scheduler_test.h"
#include <spdlog/sinks/stdout_sinks.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "cache/core/block_pool.h"
#include "cache/prefix/flat_pointer_index.h"
#include "cache/prefix/prefix_index.h"
#include "cache/prefix/prefix_matcher.h"
#include "cache/tier/peer_exports.h"

namespace tokenspeed::test {
namespace {

constexpr std::uint32_t kGroupId = 0;

CacheKey KeyOf(const std::string& content_hash) {
    return CacheKey{.group_id = kGroupId, .content_hash = ContentHash{content_hash}, .page_offset = 0};
}

// Registers one freshly acquired block and drops the local reference, leaving
// the index as its only owner so the entry is evictable.
CacheBlockLocation Cache(PrefixCacheIndex& index, BlockPool& pool, const std::string& content_hash,
                         std::uint64_t access_epoch) {
    CacheBlockRef block = pool.AcquireBlock(kGroupId);
    CHECK(block);
    const CacheBlockLocation location = block->Location();
    index.Register(pool, block, KeyOf(content_hash), access_epoch, /*logical_block_index=*/-1,
                   CacheBoundaryKind::kChunk, /*newly_cached=*/nullptr, /*session=*/nullptr);
    return location;
}

// Walks the whole eviction order one access epoch at a time, exactly the way
// admission consumes it.
std::vector<CacheBlockLocation> DrainEvictionOrder(const PrefixCacheIndex& index, const BlockPool& pool) {
    std::vector<CacheBlockLocation> order;
    PrefixCacheIndex::EvictionCursor cursor;
    std::vector<PrefixCacheIndex::EvictionCandidate> batch;
    while (index.NextEvictionEpoch(pool, cursor, std::numeric_limits<std::uint64_t>::max(), batch)) {
        for (const PrefixCacheIndex::EvictionCandidate& candidate : batch) {
            order.push_back(candidate.location);
        }
        batch.clear();
    }
    return order;
}

TEST_CASE("PrefixCacheIndexEvictionOrderTest.DeliversTheOldestAccessEpochFirst") {
    BlockPool pool(3, {1});
    PrefixCacheIndex index(kGroupId);
    const CacheBlockLocation newest = Cache(index, pool, "newest", /*access_epoch=*/30);
    const CacheBlockLocation oldest = Cache(index, pool, "oldest", /*access_epoch=*/10);
    const CacheBlockLocation middle = Cache(index, pool, "middle", /*access_epoch=*/20);

    CHECK(DrainEvictionOrder(index, pool) == (std::vector<CacheBlockLocation>{oldest, middle, newest}));
}

TEST_CASE("PrefixCacheIndexInspectionTest.ReportsCurrentOwnershipWithoutPinningOrTouchingTheEntry") {
    BlockPool pool(2, {1});
    PrefixCacheIndex index(kGroupId);
    const CacheBlockLocation location = Cache(index, pool, "entry", /*access_epoch=*/10);
    const CacheKey key = KeyOf("entry");
    const auto initial = index.Inspect(pool, key);
    REQUIRE(initial);
    CHECK(initial->location == location);
    CHECK(initial->metadata.eviction.last_access_epoch == 10);
    CHECK_FALSE(initial->metadata.eviction.was_acquired);
    CHECK_FALSE(initial->pinned);

    auto holder = index.Find(pool, key);
    REQUIRE(holder);
    CHECK(holder.use_count() == 2);
    REQUIRE(index.Inspect(pool, key));
    CHECK(index.Inspect(pool, key)->pinned);
    CHECK(holder.use_count() == 2);
    index.Register(pool, holder, key, /*access_epoch=*/30, /*logical_block_index=*/-1, CacheBoundaryKind::kChunk,
                   /*newly_cached=*/nullptr, /*session=*/nullptr);
    CHECK(index.Inspect(pool, key)->metadata.eviction.last_access_epoch == 30);
    holder = {};
    CHECK_FALSE(index.Inspect(pool, key)->pinned);

    // Keeping a snapshot alive must not prevent actual eviction.
    CHECK(index.Evict(pool, location) == key);
    CHECK_FALSE(index.Inspect(pool, key));
}

TEST_CASE("PrefixCacheIndexInspectionTest.KeepsPoolsSeparateAndDoesNotClaimMissingKeys") {
    BlockPool device(1, {1});
    BlockPool host(1, {1});
    PrefixCacheIndex index(kGroupId);
    const auto location = Cache(index, device, "entry", /*access_epoch=*/7);
    REQUIRE(index.Inspect(device, KeyOf("entry")));
    CHECK(index.Inspect(device, KeyOf("entry"))->location == location);
    CHECK_FALSE(index.Inspect(host, KeyOf("entry")));
    CHECK_FALSE(index.Inspect(device, KeyOf("absent")));
}

TEST_CASE("PrefixCacheIndexInspectionTest.EvictionKeepsItsKeyAndMetadataAfterTheEntryIsGone") {
    BlockPool pool(1, {1});
    PrefixCacheIndex index(0);
    const auto key = KeyOf(std::string(64, 'a'));
    const auto location = Cache(index, pool, key.content_hash.ToString(), 17);
    {
        // A handle dropped without Evict, as when recording the eviction
        // throws, leaves the entry.
        const PrefixCacheIndex::EvictableEntry abandoned = index.FindEvictable(pool, location);
        REQUIRE(abandoned);
        CHECK(abandoned.key() == key);
    }
    CHECK(index.Contains(pool, key));
    CHECK(pool.NumEmptyLcmBlocks() == 0);
    PrefixCacheIndex::EvictableEntry evictable = index.FindEvictable(pool, location);
    REQUIRE(evictable);
    const PrefixCacheIndex::CachedBlockMetadata recorded = evictable.metadata();
    const CacheKey removed = index.Evict(std::move(evictable));
    // NOLINTNEXTLINE(bugprone-use-after-move): checks the moved-from state
    CHECK_FALSE(evictable);
    CHECK(removed == key);
    CHECK(recorded.eviction.last_access_epoch == 17);
    CHECK(pool.NumEmptyLcmBlocks() == 1);
    CHECK_FALSE(index.Contains(pool, location));
    const auto replacement = Cache(index, pool, "replacement", 18);
    CHECK(replacement == location);
    CHECK(removed == key);
    CHECK(index.KeyOf(pool, replacement) == KeyOf("replacement"));
}

// Evict refuses a handle by aborting, not throwing: its caller may have
// recorded the eviction already.
void ExpectEvictAborts(PrefixCacheIndex& index, PrefixCacheIndex::EvictableEntry& handle, const char* message) {
    scheduler_test::CheckDeath(
        [&] {
            // The default logger writes to stdout; the death test reads stderr.
            spdlog::set_default_logger(spdlog::stderr_logger_mt("fatal-check-test"));
            (void)index.Evict(std::move(handle));
        },
        message);
}

// An eviction handle finds only an entry the index alone owns, and refuses
// to act for one whose tier or block changed since it was found: an entry
// joined or left, the block got another owner, or it was evicted already.
TEST_CASE("PrefixCacheIndexInspectionTest.AnEvictionHandleRefusesAnEntryItCanNoLongerVouchFor") {
    BlockPool pool(4, {1});
    PrefixCacheIndex index(kGroupId);
    const auto first = Cache(index, pool, "first", 1);
    const auto second = Cache(index, pool, "second", 1);
    CHECK_FALSE(index.FindEvictable(pool, CacheBlockLocation{.lcm_block_id = 4, .slot_index = 0}));
    BlockPool other_pool(1, {1});
    CHECK_FALSE(index.FindEvictable(other_pool, first));
    {
        const CacheBlockRef holder = index.Find(pool, KeyOf("first"));
        CHECK_FALSE(index.FindEvictable(pool, first));
    }

    PrefixCacheIndex::EvictableEntry joined = index.FindEvictable(pool, first);
    REQUIRE(joined);
    Cache(index, pool, "third", 1);
    CHECK_THROWS_AS(joined.key(), std::runtime_error);
    ExpectEvictAborts(index, joined, "an eviction handle outlived a change to its tier");

    PrefixCacheIndex::EvictableEntry left = index.FindEvictable(pool, first);
    REQUIRE(left);
    REQUIRE(index.Evict(pool, second) == KeyOf("second"));
    CHECK_THROWS_AS(left.metadata(), std::runtime_error);

    PrefixCacheIndex::EvictableEntry pinned = index.FindEvictable(pool, first);
    REQUIRE(pinned);
    const CacheBlockRef holder = index.Find(pool, KeyOf("first"));
    ExpectEvictAborts(index, pinned, "an evictable entry stays unpinned until it is evicted");
    CHECK(index.Contains(pool, KeyOf("first")));

    BlockPool spare(1, {1});
    PrefixCacheIndex fresh(kGroupId);
    PrefixCacheIndex::EvictableEntry once = fresh.FindEvictable(spare, Cache(fresh, spare, "once", 1));
    const auto evicted_key = fresh.Evict(std::move(once));
    CHECK(evicted_key == KeyOf("once"));
    // NOLINTNEXTLINE(bugprone-use-after-move): checks the moved-from state
    CHECK_FALSE(once);
    CHECK_THROWS_AS(once.key(), std::runtime_error);
    ExpectEvictAborts(fresh, once, "an empty eviction handle has no entry");
    CHECK(fresh.NumEntries(spare) == 0);
}

// Relocate changes the tier as joining or leaving does: a handle found
// before it, whether for the moved entry or another one, no longer vouches
// for its entry, even once the moved entry is unpinned again.
TEST_CASE("PrefixCacheIndexInspectionTest.AnEvictionHandleRefusesAnEntryAfterARelocation") {
    BlockPool pool(4, {1});
    PrefixCacheIndex index(kGroupId);
    const auto moved = Cache(index, pool, "moved", 1);
    const auto other = Cache(index, pool, "other", 2);
    PrefixCacheIndex::EvictableEntry moved_handle = index.FindEvictable(pool, moved);
    PrefixCacheIndex::EvictableEntry other_handle = index.FindEvictable(pool, other);
    REQUIRE(moved_handle);
    REQUIRE(other_handle);
    CacheBlockRef copy = pool.AcquireBlock(kGroupId);
    const CacheBlockLocation to = copy->Location();
    index.Relocate(pool, moved, copy);
    copy.reset();
    {
        INFO("the moved entry is the index's alone again");
        REQUIRE(index.FindEvictable(pool, to));
    }

    CHECK_THROWS_AS(moved_handle.key(), std::runtime_error);
    ExpectEvictAborts(index, moved_handle, "an eviction handle outlived a change to its tier");
    CHECK_THROWS_AS(other_handle.metadata(), std::runtime_error);
    ExpectEvictAborts(index, other_handle, "an eviction handle outlived a change to its tier");
    CHECK(index.KeyOf(pool, to) == KeyOf("moved"));
    CHECK(index.KeyOf(pool, other) == KeyOf("other"));
}

// The handle shows the boundary-tree node the entry holds, still counting
// the entry: here two groups' entries under one hash, then the last of them,
// which takes the node along. An index never bound to a tree shows none.
TEST_CASE("PrefixCacheIndexInspectionTest.EvictionShowsTheTreeNodeStillCountingTheEntry") {
    BlockPool pool(2, {1, 1});
    BoundaryTree tree(BoundaryTree::Config{.prefix_granularity = 8,
                                           .closed_blocks_per_page = 2,
                                           .num_state_groups = 0,
                                           .has_prefix_closed_groups = true,
                                           .has_host_tier = false,
                                           .has_disk_tier = false,
                                           .queue_dead_candidates = false,
                                           .checkpoint_retention_enabled = false},
                      /*checkpoints=*/nullptr);
    std::vector<PrefixCacheIndex> indexes;
    indexes.reserve(2);
    std::vector<CacheBlockLocation> locations;
    for (std::uint32_t group = 0; group < 2; ++group) {
        PrefixCacheIndex& index = indexes.emplace_back(group);
        index.TrackBoundaries(tree, pool, /*host_pool=*/nullptr, /*disk_pool=*/nullptr, /*state=*/false,
                              /*closed=*/true);
        CacheBlockRef block = pool.AcquireBlock(group);
        locations.push_back(block->Location());
        index.Register(pool, block, CacheKey{.group_id = group, .content_hash = ContentHash{"page"}},
                       /*access_epoch=*/1,
                       /*logical_block_index=*/0, CacheBoundaryKind::kChunk, /*newly_cached=*/nullptr,
                       /*session=*/nullptr);
    }
    REQUIRE(tree.Find(ContentHash{"page"}) != nullptr);
    REQUIRE(tree.Find(ContentHash{"page"})->Entries(BoundaryTree::kDevice) == 2);

    for (std::uint32_t group = 0; group < 2; ++group) {
        PrefixCacheIndex::EvictableEntry evictable = indexes[group].FindEvictable(pool, locations[group]);
        {
            INFO("group " << group);
            REQUIRE(evictable);
        }
        const BoundaryTree::Node* node = evictable.boundary_node();
        {
            INFO("group " << group);
            REQUIRE(node != nullptr);
        }
        {
            INFO("group " << group);
            CHECK(node == tree.Find(evictable.key().content_hash));
        }
        {
            INFO("group " << group);
            CHECK(node->Entries(BoundaryTree::kDevice) == 2 - static_cast<std::int32_t>(group));
        }
        indexes[group].Evict(std::move(evictable));
    }
    CHECK(tree.Find(ContentHash{"page"}) == nullptr);

    BlockPool unbound_pool(1, {1});
    PrefixCacheIndex unbound(kGroupId);
    const CacheBlockLocation location = Cache(unbound, unbound_pool, "page", /*access_epoch=*/1);
    PrefixCacheIndex::EvictableEntry evictable = unbound.FindEvictable(unbound_pool, location);
    REQUIRE(evictable);
    CHECK(evictable.boundary_node() == nullptr);
    const auto evicted_key = unbound.Evict(std::move(evictable));
    CHECK(evicted_key == KeyOf("page"));
}

TEST_CASE("PrefixCacheIndexInspectionTest.PackedLocationsAcrossSegmentsSurviveEvictionAndReuse") {
    BlockPool pool(600, {2});
    PrefixCacheIndex index(0);
    std::vector<CacheBlockLocation> locations;
    for (int i = 0; i < 1200; ++i) locations.push_back(Cache(index, pool, std::to_string(i), 1));
    for (int i = 0; i < 1200; i += 2) {
        CHECK(index.Evict(pool, locations[i]) == KeyOf(std::to_string(i)));
        CHECK_FALSE(index.Contains(pool, locations[i]));
        CHECK(index.KeyOf(pool, locations[i + 1]) == KeyOf(std::to_string(i + 1)));
    }
    for (int i = 0; i < 600; ++i) {
        const auto location = Cache(index, pool, "new-" + std::to_string(i), 2);
        CHECK(index.KeyOf(pool, location) == KeyOf("new-" + std::to_string(i)));
    }
    CHECK(index.NumEntries(pool) == 1200);
}

TEST_CASE("SegmentedLocationIndex.SparseLargeLocationsAndEmptySegmentsCanBeReused") {
    SegmentedLocationIndex<int*> index(/*packing=*/64, /*parents=*/10000000, /*empty=*/nullptr, /*first_parent=*/1);
    int first = 1, last = 2;
    const CacheBlockLocation low{1, 0}, high{9000000, 63};
    index.Set(low, &first);
    index.Set(high, &last);
    CHECK(index.Find(low) == &first);
    CHECK(index.Find(high) == &last);
    CHECK(index.Find({0, 0}) == nullptr);
    CHECK(index.Find({9000000, 64}) == nullptr);
    CHECK(index.Find({10000001, 0}) == nullptr);
    index.Erase(high);
    CHECK(index.Find(high) == nullptr);
    CHECK(index.Find(low) == &first);
    index.Set(high, &first);
    CHECK(index.Find(high) == &first);
}

TEST_CASE("SegmentedLocationIndex.FindLiveUpdatesAnEntryInPlaceAndIsNullForAbsentOnes") {
    SegmentedLocationIndex<int> index(/*packing=*/1, /*parents=*/10000000, /*empty=*/0, /*first_parent=*/1);
    const CacheBlockLocation low{1, 0}, high{9000000, 0};
    CHECK(index.FindLive(high) == nullptr);
    CHECK(index.DirectoryCount() == 0u);
    index.Set(high, 5);
    REQUIRE(index.FindLive(high) != nullptr);
    *index.FindLive(high) = 6;
    CHECK(index.Find(high) == 6);
    // An absent neighbour in the same segment, an untouched segment, and
    // locations outside the index.
    CHECK(index.FindLive({9000001, 0}) == nullptr);
    CHECK(index.FindLive(low) == nullptr);
    CHECK(index.FindLive({0, 0}) == nullptr);
    CHECK(index.FindLive({10000001, 0}) == nullptr);
    index.Erase(high);
    CHECK(index.FindLive(high) == nullptr);
}

TEST_CASE("ContentHash.PreservesOpaqueBytesAndEmptyIdentity") {
    const std::vector<std::string> text{"",      std::string(64, '0'),   std::string(64, 'a'), std::string(64, 'A'),
                                        "entry", std::string("a\0b", 3), std::string(63, 'f'), std::string(64, 'x')};
    std::vector<ContentHash> hashes;
    for (const auto& value : text) {
        ContentHash hash(value);
        CHECK(hash.ToString() == value);
        CHECK(hash.empty() == value.empty());
        hashes.push_back(std::move(hash));
    }
    CHECK(hashes[0] != hashes[1]);
    CHECK(hashes[2] != hashes[3]);
    for (std::size_t i = 0; i < hashes.size(); ++i) {
        for (std::size_t j = i + 1; j < hashes.size(); ++j) {
            INFO(i << " " << j);
            CHECK(hashes[i] != hashes[j]);
        }
    }
    CHECK(ContentHash(ContentHash::Digest{}) == ContentHash(std::string(64, '0')));
}

TEST_CASE("ContentHash.CanonicalTextIsTheDigestFromEveryConstructor") {
    std::mt19937 random(41);
    for (int trial = 0; trial < 32; ++trial) {
        ContentHash::Digest digest;
        for (auto& byte : digest) byte = static_cast<std::uint8_t>(random());
        const ContentHash expected(digest);
        const std::string text = expected.ToString();
        REQUIRE(text.size() == 64u);
        CHECK((std::ranges::all_of(text, [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); })));
        // Characters in an array, as a string literal holds them.
        char characters[65];
        std::memcpy(characters, text.c_str(), sizeof(characters));
        for (const ContentHash& hash : {ContentHash(text), ContentHash(std::string(text)), ContentHash(characters),
                                        ContentHash(std::string_view(text))}) {
            CHECK(hash == expected);
            CHECK(hash.Hash() == expected.Hash());
            CHECK(hash.ToString() == text);
            CHECK_FALSE(hash.empty());
        }
    }
}

TEST_CASE("ContentHash.OpaqueKeysKeepTheirBytesAndEquality") {
    const std::string canonical =
        ContentHash(ContentHash::Digest{0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef}).ToString();
    std::string uppercase = canonical;
    std::ranges::transform(uppercase, uppercase.begin(), [](char c) { return c >= 'a' ? c - 'a' + 'A' : c; });
    std::string high_bit = canonical;
    high_bit[5] = static_cast<char>('0' | 0x80);
    const std::vector<std::string> opaque{"",
                                          "0",
                                          canonical.substr(0, 63),
                                          canonical + "0",
                                          canonical.substr(0, 62),
                                          uppercase,
                                          canonical.substr(0, 63) + "G",
                                          canonical.substr(0, 63) + "g",
                                          high_bit,
                                          std::string(64, '\0'),
                                          "not a digest"};
    for (const auto& text : opaque) {
        for (const ContentHash& hash :
             {ContentHash(text), ContentHash(std::string(text)), ContentHash(std::string_view(text))}) {
            CHECK(hash.ToString() == text);
            CHECK(hash == ContentHash(text));
            CHECK(hash != ContentHash(canonical));
            CHECK(hash.empty() == text.empty());
        }
    }
    {
        INFO("uppercase text is not the digest");
        CHECK(ContentHash(uppercase) != ContentHash(canonical));
    }
}

TEST_CASE("ContentHash.OneChangedCharacterStaysCanonicalExactlyForLowercaseDigits") {
    const ContentHash::Digest digest{0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54, 0x32, 0x10, 0x0f, 0x1e, 0x2d,
                                     0x3c, 0x4b, 0x5a, 0x69, 0x78, 0x87, 0x96, 0xa5, 0xb4, 0xc3, 0xd2,
                                     0xe1, 0xf0, 0x00, 0xff, 0x11, 0xee, 0x22, 0xdd, 0x33, 0xcc};
    const std::string canonical = ContentHash(digest).ToString();
    for (std::size_t position = 0; position < canonical.size(); ++position) {
        for (unsigned value = 0; value < 256; ++value) {
            auto text = canonical;
            text[position] = static_cast<char>(value);
            const ContentHash hash(text);
            const auto with_nibble = [&](int nibble) {
                auto changed = digest;
                auto& byte = changed[position / 2];
                byte =
                    static_cast<std::uint8_t>(position % 2 == 0 ? (byte & 0x0f) | nibble << 4 : (byte & 0xf0) | nibble);
                return changed;
            };
            int nibble = -1;
            if (value >= '0' && value <= '9') nibble = static_cast<int>(value - '0');
            if (value >= 'a' && value <= 'f') nibble = static_cast<int>(value - 'a' + 10);
            if (nibble < 0) {
                // Opaque: it keeps its bytes and equals no digest, not even
                // the one an uppercase digit would spell.
                {
                    INFO(position << " " << value);
                    CHECK(hash.ToString() == text);
                }
                {
                    INFO(position << " " << value);
                    CHECK(hash != ContentHash(digest));
                }
                if (value >= 'A' && value <= 'F') {
                    {
                        INFO(position << " " << value);
                        CHECK(hash != ContentHash(with_nibble(static_cast<int>(value - 'A' + 10))));
                    }
                }
                continue;
            }
            const auto changed = with_nibble(nibble);
            {
                INFO(position << " " << value);
                CHECK(hash == ContentHash(changed));
            }
            CHECK(hash.Hash() == ContentHash(changed).Hash());
        }
    }
}

TEST_CASE("ContentHash.EveryNoncanonicalByteRemainsOpaqueAtEveryPosition") {
    const std::string canonical(64, 'a');
    for (std::size_t position = 0; position < canonical.size(); ++position) {
        for (unsigned byte = 0; byte < 256; ++byte) {
            auto text = canonical;
            text[position] = static_cast<char>(byte);
            CHECK(ContentHash(text).ToString() == text);
        }
    }
}

// Indexes the handle of an object that already exists under the object's
// key; false, leaving the index unchanged, when the key is indexed already.
template <typename Index, typename Key, typename Handle>
bool IndexHandle(Index& index, const Key& key, Handle handle) {
    return index.FindOrInsert(key, [handle] { return handle; }).second;
}

TEST_CASE("FlatPointerIndex.CollidingKeysSurviveGrowthWrappedClustersAndChurn") {
    struct Entry {
        int key;
    };
    struct KeyOfEntry {
        const int& operator()(const Entry* entry) const { return entry->key; }
    };
    struct CollisionHash {
        struct is_avalanching {};
        std::size_t operator()(int) const { return 15; }
    };
    std::array<Entry, 256> entries{};
    FlatPointerIndex<const Entry*, int, KeyOfEntry, CollisionHash> index{/*empty=*/nullptr};
    std::map<int, const Entry*> expected;
    for (int i = 0; i < 256; ++i) {
        entries[i].key = i;
        REQUIRE(IndexHandle(index, entries[i].key, &entries[i]));
        expected.emplace(i, &entries[i]);
    }
    std::mt19937 random(8731);
    for (int step = 0; step < 4096; ++step) {
        const int key = random() % entries.size();
        if (random() % 2) {
            CHECK(IndexHandle(index, key, &entries[key]) == expected.emplace(key, &entries[key]).second);
        } else {
            const auto found = expected.find(key);
            const Entry* removed = found == expected.end() ? nullptr : found->second;
            CHECK(index.ExtractObject(key, entries[key]) == removed);
            expected.erase(key);
        }
        CHECK(index.size() == expected.size());
        if (step % 31 == 0) {
            for (int i = 0; i < 256; ++i) {
                const auto found = expected.find(i);
                CHECK(index.Find(i) == (found == expected.end() ? nullptr : found->second));
            }
        }
    }
    for (const auto& [key, entry] : expected) {
        CHECK(index.Find(key) == entry);
        CHECK(index.ExtractObject(key, *entry) == entry);
    }
    CHECK(index.empty());
    CHECK(index.ExtractObject(0, entries[0]) == nullptr);
    CHECK(IndexHandle(index, 0, &entries[0]));
    CHECK(index.Find(0) == &entries[0]);
}

// At every capacity, half the keys are homed at the last slot, a quarter at the
// one before it and a quarter at slot 3: clusters of equal and of mixed hashes
// wrap around the end of the table into the keys homed in front of it while
// the table grows.
TEST_CASE("FlatPointerIndex.ExtractObjectRemovesOnlyThatObjectAmongCollidingKeys") {
    struct Entry {
        int key;
    };
    struct KeyOfEntry {
        const int& operator()(const Entry* entry) const { return entry->key; }
    };
    struct WrappingHash {
        struct is_avalanching {};
        std::size_t operator()(int key) const {
            constexpr std::array<std::size_t, 4> kHomes{~std::size_t{0}, ~std::size_t{0} - 1, ~std::size_t{0}, 3};
            return kHomes[static_cast<std::size_t>(key) % kHomes.size()];
        }
    };
    using Index = FlatPointerIndex<const Entry*, int, KeyOfEntry, WrappingHash>;
    std::array<Entry, 300> entries{};
    Index index{/*empty=*/nullptr};
    const Entry absent{0};
    CHECK(index.ExtractObject(absent.key, absent) == nullptr);
    std::map<int, const Entry*> expected;
    for (int i = 0; i < 300; ++i) {
        entries[i].key = i;
        REQUIRE(IndexHandle(index, entries[i].key, &entries[i]));
        expected.emplace(i, &entries[i]);
    }
    const auto expect_contents = [&] {
        REQUIRE(index.size() == expected.size());
        for (int i = 0; i < 300; ++i) {
            const auto found = expected.find(i);
            {
                INFO(i);
                CHECK(index.Find(i) == (found == expected.end() ? nullptr : found->second));
            }
        }
    };

    // An equal key on another object names nothing; the indexed one stays.
    const Entry impostor{entries[120].key};
    CHECK(index.ExtractObject(impostor.key, impostor) == nullptr);
    expect_contents();
    // One object out of a cluster of equal hashes, taken from its middle.
    CHECK(index.ExtractObject(entries[120].key, entries[120]) == &entries[120]);
    expected.erase(120);
    expect_contents();
    CHECK(index.ExtractObject(entries[120].key, entries[120]) == nullptr);

    std::mt19937 random(5309);
    for (int step = 0; step < 6000; ++step) {
        const int key = static_cast<int>(random() % entries.size());
        const bool present = expected.contains(key);
        switch (random() % 3) {
            case 0:
                CHECK(IndexHandle(index, key, &entries[key]) == !present);
                expected.emplace(key, &entries[key]);
                break;
            case 1:
                CHECK(index.ExtractObject(entries[key].key, entries[key]) == (present ? &entries[key] : nullptr));
                expected.erase(key);
                break;
            default:
                CHECK(index.Find(key) == (present ? &entries[key] : nullptr));
                break;
        }
        if (step % 97 == 0) expect_contents();
    }
    expect_contents();
    for (const auto& [key, entry] : expected) CHECK(index.ExtractObject(key, *entry) == entry);
    CHECK(index.empty());
}

// The owning list's end() is the empty handle: every handle the index stores,
// returns or skips over compares against it as an iterator of the same list.
TEST_CASE("FlatPointerIndex.ListIteratorsUseTheListEndForAbsentKeys") {
    using List = std::list<int>;
    struct KeyOfNode {
        const int& operator()(List::iterator node) const { return *node; }
    };
    struct ShortHash {
        struct is_avalanching {};
        std::size_t operator()(int key) const { return static_cast<std::size_t>(key % 5); }
    };
    List nodes;
    FlatPointerIndex<List::iterator, int, KeyOfNode, ShortHash> index{nodes.end()};
    CHECK(index.Find(3) == nodes.end());
    for (int key = 0; key < 40; ++key) {
        nodes.push_back(key);
        REQUIRE(IndexHandle(index, key, std::prev(nodes.end())));
    }
    CHECK(index.Find(40) == nodes.end());
    for (auto node = nodes.begin(); node != nodes.end();) {
        if (*node % 3 == 0) {
            CHECK(index.ExtractObject(*node, *node) == node);
            node = nodes.erase(node);
        } else {
            ++node;
        }
    }
    for (int key = 0; key < 40; ++key) {
        const auto node = index.Find(key);
        if (key % 3 == 0) {
            {
                INFO(key);
                CHECK(node == nodes.end());
            }
        } else {
            {
                INFO(key);
                REQUIRE(node != nodes.end());
            }
            CHECK(*node == key);
        }
    }
}

// FindOrInsert creates an object only for an absent key. A creation that
// throws, also right after the table grew for it, leaves every handle as it
// was.
TEST_CASE("FlatPointerIndex.FindOrInsertCreatesOnlyAbsentKeysAndSurvivesAThrowingCreation") {
    using List = std::list<int>;
    struct KeyOfNode {
        const int& operator()(List::iterator node) const { return *node; }
    };
    struct ShortHash {
        struct is_avalanching {};
        std::size_t operator()(int key) const { return static_cast<std::size_t>(key % 7); }
    };
    List nodes;
    FlatPointerIndex<List::iterator, int, KeyOfNode, ShortHash> index{nodes.end()};
    int created = 0;
    const auto create = [&](int key) {
        return [&nodes, &created, key] {
            ++created;
            return nodes.insert(nodes.end(), key);
        };
    };
    for (int key = 0; key < 100; ++key) {
        const auto [node, inserted] = index.FindOrInsert(key, create(key));
        CHECK(inserted);
        CHECK(*node == key);
        const auto [again, inserted_again] = index.FindOrInsert(key, create(key));
        CHECK_FALSE(inserted_again);
        CHECK(again == node);
        CHECK_THROWS_AS(index.FindOrInsert(-1 - key, []() -> List::iterator { throw std::runtime_error("no node"); }),
                        std::runtime_error);
        CHECK(index.size() == static_cast<std::size_t>(key + 1));
        CHECK(index.Find(-1 - key) == nodes.end());
    }
    CHECK(created == 100);
    for (auto node = nodes.begin(); node != nodes.end(); ++node) {
        {
            INFO(*node);
            CHECK(index.Find(*node) == node);
        }
    }
}

// A non-avalanching integer hash (such as boost-style hash_combine over
// power-of-two strided page IDs) collapses low bits when masked directly, so
// FlatPointerIndex mixes it automatically unless the functor opts in with
// `struct is_avalanching {};`.
TEST_CASE("FlatPointerIndex.StridedNonAvalanchingHashSpreadsAcrossSlots") {
    static_assert(kIsAvalanchingHash<CacheKeyHash>);
    static_assert(kIsAvalanchingHash<std::hash<ContentHash>>);
    static_assert(kIsAvalanchingHash<std::hash<std::string>>);
    static_assert(kIsAvalanchingHash<std::hash<std::string_view>>);
    static_assert(!kIsAvalanchingHash<std::hash<int>>);
    static_assert(!kIsAvalanchingHash<std::hash<std::uint64_t>>);

    struct StridedKey {
        std::int32_t src{0};
        std::int32_t dst{0};
        bool operator==(const StridedKey&) const = default;
    };
    struct KeyOfEntry {
        const StridedKey& operator()(const StridedKey* entry) const { return *entry; }
    };
    struct BoostCombineHash {
        std::size_t operator()(const StridedKey& key) const noexcept {
            std::size_t seed = 0;
            seed ^= static_cast<std::size_t>(key.src) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
            seed ^= static_cast<std::size_t>(key.dst) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
            return seed;
        }
    };
    struct OptInRawHash : BoostCombineHash {
        struct is_avalanching {};
    };
    static_assert(!kIsAvalanchingHash<BoostCombineHash>);
    static_assert(kIsAvalanchingHash<OptInRawHash>);

    constexpr std::size_t kCapacity = 1024;
    constexpr std::int32_t kCount = 512;
    constexpr std::int32_t kStride = 256;
    using MixedIndex = FlatPointerIndex<const StridedKey*, StridedKey, KeyOfEntry, BoostCombineHash>;
    using RawIndex = FlatPointerIndex<const StridedKey*, StridedKey, KeyOfEntry, OptInRawHash>;

    std::vector<StridedKey> entries;
    entries.reserve(kCount);
    std::array<bool, kCapacity> mixed_homes{};
    std::array<bool, kCapacity> raw_homes{};
    MixedIndex index{/*empty=*/nullptr};
    for (std::int32_t i = 0; i < kCount; ++i) {
        entries.push_back(StridedKey{.src = i * kStride, .dst = (i + 3) * kStride});
        mixed_homes[MixedIndex::HomeSlot(entries.back(), kCapacity)] = true;
        raw_homes[RawIndex::HomeSlot(entries.back(), kCapacity)] = true;
    }
    // Without mixing, stride-256 keys collapse onto at most 1/64 of the table.
    CHECK(std::ranges::count(raw_homes, true) <= static_cast<std::ptrdiff_t>(kCapacity / 64));
    // With default splitmix64 mixing, 512 keys spread across well over a third
    // of the 1024 slots (expected ~402 distinct home slots).
    CHECK(std::ranges::count(mixed_homes, true) > 300);

    for (const StridedKey& entry : entries) {
        REQUIRE(IndexHandle(index, entry, &entry));
    }
    for (const StridedKey& entry : entries) {
        CHECK(index.Find(entry) == &entry);
    }
    for (const StridedKey& entry : entries) {
        CHECK(index.ExtractObject(entry, entry) == &entry);
    }
    CHECK(index.empty());
}

TEST_CASE("PrefixCacheIndexInspectionTest.CompleteDigestIdentitySurvivesCommonLeadingBytes") {
    BlockPool pool(32, {1});
    PrefixCacheIndex index(0);
    std::vector<CacheBlockLocation> locations;
    for (int i = 0; i < 16; ++i) {
        std::string hash(64, '0');
        hash.back() = "0123456789abcdef"[i];
        locations.push_back(Cache(index, pool, hash, i + 1));
    }
    for (int i = 15; i >= 0; --i) {
        std::string hash(64, '0');
        hash.back() = "0123456789abcdef"[i];
        CHECK(index.KeyOf(pool, locations[i]) == KeyOf(hash));
        CHECK(index.Evict(pool, locations[i]) == KeyOf(hash));
        CHECK_FALSE(index.Contains(pool, KeyOf(hash)));
    }
    CHECK(pool.NumEmptyLcmBlocks() == 32);
}

TEST_CASE("PrefixCacheIndexInspectionTest.LongDigestsKeepNamespacesAndOffsetsDistinctAfterEviction") {
    constexpr std::int32_t count = 128;
    BlockPool pool(count, {1});
    PrefixCacheIndex index(kGroupId);
    std::vector<CacheKey> keys;
    std::vector<CacheBlockLocation> locations;
    for (std::int32_t i = 0; i < count; ++i) {
        std::string digest(64, 'a');
        digest.back() = "0123456789abcdef"[i / 8];
        keys.push_back(CacheKey{.namespace_id = static_cast<CacheNamespaceId>(i % 2),
                                .group_id = kGroupId,
                                .content_hash = ContentHash{std::move(digest)},
                                .page_offset = (i / 2) % 4});
        CacheBlockRef block = pool.AcquireBlock(kGroupId);
        REQUIRE(block);
        locations.push_back(block->Location());
        index.Register(pool, block, keys.back(), static_cast<std::uint64_t>(i) + 1,
                       /*logical_block_index=*/i, CacheBoundaryKind::kChunk, /*newly_cached=*/nullptr,
                       /*session=*/nullptr);
    }

    for (std::int32_t i = 0; i < count; ++i) {
        const auto entry = index.Inspect(pool, keys[i]);
        REQUIRE(entry);
        CHECK(entry->location == locations[i]);
        CHECK(entry->metadata.eviction.logical_block_index == i);
        CacheKey missing = keys[i];
        missing.namespace_id += 2;
        CHECK_FALSE(index.Contains(pool, missing));
        missing = keys[i];
        missing.page_offset += 4;
        CHECK_FALSE(index.Contains(pool, missing));
        missing = keys[i];
        auto missing_hash = missing.content_hash.ToString();
        missing_hash.front() = 'b';
        missing.content_hash = ContentHash{std::move(missing_hash)};
        CHECK_FALSE(index.Contains(pool, missing));
    }

    std::vector<CacheBlockLocation> remaining;
    for (std::int32_t i = 0; i < count; ++i) {
        if (i % 2 == 0) {
            CHECK(index.Evict(pool, locations[i]) == keys[i]);
        } else {
            remaining.push_back(locations[i]);
        }
    }
    for (std::int32_t i = 0; i < count; ++i) {
        CHECK(index.Contains(pool, keys[i]) == (i % 2 != 0));
    }
    CHECK(DrainEvictionOrder(index, pool) == remaining);
}

TEST_CASE("PrefixCacheIndexEvictionOrderTest.DeliversOneEpochPerBatchSortedByLocation") {
    BlockPool pool(4, {1});
    PrefixCacheIndex index(kGroupId);
    Cache(index, pool, "later", /*access_epoch=*/9);
    const CacheBlockLocation first = Cache(index, pool, "same-a", /*access_epoch=*/7);
    const CacheBlockLocation second = Cache(index, pool, "same-b", /*access_epoch=*/7);
    const CacheBlockLocation third = Cache(index, pool, "same-c", /*access_epoch=*/7);

    PrefixCacheIndex::EvictionCursor cursor;
    std::vector<PrefixCacheIndex::EvictionCandidate> batch;
    REQUIRE(index.NextEvictionEpoch(pool, cursor, std::numeric_limits<std::uint64_t>::max(), batch));

    REQUIRE(batch.size() == 3u);
    CHECK(batch[0].location == first);
    CHECK(batch[1].location == second);
    CHECK(batch[2].location == third);
    CHECK(std::ranges::all_of(batch, [](const PrefixCacheIndex::EvictionCandidate& candidate) {
        return candidate.metadata.last_access_epoch == 7;
    }));
}

TEST_CASE("PrefixCacheIndexEvictionOrderTest.SkipsPinnedEntriesWithoutLosingTheRest") {
    BlockPool pool(3, {1});
    PrefixCacheIndex index(kGroupId);
    const CacheBlockLocation unpinned = Cache(index, pool, "unpinned", /*access_epoch=*/20);

    CacheBlockRef pinned = pool.AcquireBlock(kGroupId);
    REQUIRE(pinned);
    index.Register(pool, pinned, KeyOf("pinned"), /*access_epoch=*/10, /*logical_block_index=*/-1,
                   CacheBoundaryKind::kChunk, /*newly_cached=*/nullptr, /*session=*/nullptr);

    CHECK(DrainEvictionOrder(index, pool) == (std::vector<CacheBlockLocation>{unpinned}));

    pinned.reset();
    CHECK(DrainEvictionOrder(index, pool).size() == 2u);
}

TEST_CASE("PrefixCacheIndexEvictionOrderTest.EvictionCapacityBoundIncludesReleasedAndRepublishedEntries") {
    BlockPool pool(3, {1});
    BlockPool other_pool(3, {1});
    PrefixCacheIndex index(kGroupId);
    Cache(index, pool, "first", 1);
    Cache(index, pool, "second", 2);
    auto held = pool.AcquireBlock(kGroupId);
    REQUIRE(held);
    index.Register(pool, held, KeyOf("held"), 3, 0, CacheBoundaryKind::kEndpoint, nullptr, /*session=*/nullptr);
    CHECK(index.PotentiallyEvictableEntries(other_pool) == 0u);
    CHECK(index.PotentiallyEvictableEntries(pool) >= 2u);
    CHECK(DrainEvictionOrder(index, pool).size() == 2u);
    CHECK(index.PotentiallyEvictableEntries(pool) >= 2u);

    held.reset();
    CHECK(index.PotentiallyEvictableEntries(pool) >= 3u);
    CHECK(DrainEvictionOrder(index, pool).size() == 3u);
    held = index.Find(pool, KeyOf("held"));
    CHECK(DrainEvictionOrder(index, pool).size() == 2u);
    index.Register(pool, held, KeyOf("held"), 5, 0, CacheBoundaryKind::kEndpoint, nullptr, /*session=*/nullptr);
    held.reset();
    CHECK(index.PotentiallyEvictableEntries(pool) >= 3u);

    for (const CacheBlockLocation location : DrainEvictionOrder(index, pool)) {
        REQUIRE(index.Evict(pool, location));
    }
    CHECK(index.PotentiallyEvictableEntries(pool) == 0u);
    CHECK(pool.NumEmptyLcmBlocks() == 3);
}

TEST_CASE("PrefixCacheIndexEvictionOrderTest.ReleasedPinnedEntryUsesItsLatestPublishedEpoch") {
    BlockPool pool(3, {1});
    PrefixCacheIndex index(kGroupId);
    const auto middle = Cache(index, pool, "middle", 20);
    const auto last = Cache(index, pool, "last", 30);
    auto pinned = pool.AcquireBlock(kGroupId);
    const auto location = pinned->Location();
    index.Register(pool, pinned, KeyOf("pinned"), 40, 0, CacheBoundaryKind::kEndpoint, nullptr, /*session=*/nullptr);
    CHECK(DrainEvictionOrder(index, pool) == (std::vector<CacheBlockLocation>{middle, last}));
    index.Register(pool, pinned, KeyOf("pinned"), 10, 0, CacheBoundaryKind::kEndpoint, nullptr, /*session=*/nullptr);
    pinned.reset();
    CHECK(DrainEvictionOrder(index, pool) == (std::vector<CacheBlockLocation>{location, middle, last}));
    auto repinned = index.Find(pool, KeyOf("pinned"));
    CHECK(DrainEvictionOrder(index, pool) == (std::vector<CacheBlockLocation>{middle, last}));
    repinned.reset();
    CHECK(DrainEvictionOrder(index, pool) == (std::vector<CacheBlockLocation>{location, middle, last}));
}

TEST_CASE("PrefixCacheIndexEvictionOrderTest.MovingIndexKeepsReleasedEntriesEvictable") {
    BlockPool pool(2, {1});
    PrefixCacheIndex source(kGroupId);
    auto pinned = pool.AcquireBlock(kGroupId);
    const auto location = pinned->Location();
    source.Register(pool, pinned, KeyOf("pinned"), 10, 0, CacheBoundaryKind::kEndpoint, nullptr, /*session=*/nullptr);
    CHECK(DrainEvictionOrder(source, pool).empty());
    PrefixCacheIndex moved(std::move(source));
    PrefixCacheIndex assigned(kGroupId);
    Cache(assigned, pool, "discarded", 1);
    assigned = std::move(moved);
    pinned.reset();
    CHECK(DrainEvictionOrder(assigned, pool) == (std::vector<CacheBlockLocation>{location}));
    CHECK(assigned.Evict(pool, location));
    CHECK(pool.NumEmptyLcmBlocks() == 2);
}

TEST_CASE("PrefixCacheIndexEvictionOrderTest.ExternalObserverReleaseRestoresTheRemainingCacheOwner") {
    BlockPool pool(1, {1});
    PrefixCacheIndex index(kGroupId);
    auto block = pool.AcquireBlock(kGroupId);
    const auto location = block->Location();
    index.Register(pool, block, KeyOf("shared"), 10, 0, CacheBoundaryKind::kEndpoint, nullptr, /*session=*/nullptr);
    int external_notified = 0;
    {
        CacheBlockUniqueObserver external_observer;
        external_observer.Observe(block, [](void* count) noexcept { ++*static_cast<int*>(count); }, &external_notified);
        CHECK(DrainEvictionOrder(index, pool).empty());
        // Dropping the external observer and reference returns ownership to the
        // index and restores its suspended eviction-order entry.
    }
    block.reset();
    CHECK(external_notified == 0);
    CHECK(DrainEvictionOrder(index, pool) == (std::vector<CacheBlockLocation>{location}));
}

TEST_CASE("PrefixCacheIndexEvictionOrderTest.RejectsRegisteringSameBlockInSecondIndex") {
    BlockPool pool(1, {1});
    PrefixCacheIndex first(kGroupId);
    PrefixCacheIndex second(kGroupId);
    auto block = pool.AcquireBlock(kGroupId);
    first.Register(pool, block, KeyOf("exclusive"), 10, 0, CacheBoundaryKind::kEndpoint, nullptr, /*session=*/nullptr);
    CHECK_THROWS_AS(second.Register(pool, block, KeyOf("exclusive"), 20, 0, CacheBoundaryKind::kEndpoint, nullptr,
                                    /*session=*/nullptr),
                    std::runtime_error);
    CHECK(second.NumEntries(pool) == 0);
    CHECK(first.NumPinnedEntries(pool) == 1);
    block.reset();
    CHECK(first.NumPinnedEntries(pool) == 0);
}

TEST_CASE("PrefixCacheIndexEvictionOrderTest.RepeatedOwnershipAndEpochChangesMatchFullScan") {
    BlockPool pool(64, {1});
    PrefixCacheIndex index(kGroupId);
    std::vector<CacheBlockRef> pins(64);
    for (int i = 0; i < 64; ++i) {
        Cache(index, pool, std::to_string(i), i % 7);
    }
    std::mt19937 random(20261030);
    for (int iteration = 0; iteration < 600; ++iteration) {
        const auto slot = random() % pins.size();
        const auto key = KeyOf(std::to_string(slot));
        if (pins[slot]) {
            pins[slot].reset();
        } else if (iteration % 2 == 0) {
            auto match = index.AcquireMatched(pool, std::vector<CacheKey>{key}, 0, GroupPrefixProbe{.hits = {1}},
                                              random() % 13, nullptr);
            pins[slot] = std::move(match.blocks.front());
        } else {
            pins[slot] = index.Find(pool, key);
        }
        if (iteration % 3 == 0) {
            auto block = index.Find(pool, key);
            index.Register(pool, block, key, random() % 13, static_cast<std::int32_t>(slot),
                           CacheBoundaryKind::kEndpoint, nullptr, /*session=*/nullptr);
        }
        auto expected = index.EvictableCandidates(pool);
        std::ranges::sort(expected, [](const auto& lhs, const auto& rhs) {
            if (lhs.metadata.last_access_epoch != rhs.metadata.last_access_epoch) {
                return lhs.metadata.last_access_epoch < rhs.metadata.last_access_epoch;
            }
            if (lhs.location.lcm_block_id != rhs.location.lcm_block_id) {
                return lhs.location.lcm_block_id < rhs.location.lcm_block_id;
            }
            return lhs.location.slot_index < rhs.location.slot_index;
        });
        std::vector<CacheBlockLocation> expected_locations;
        for (const auto& candidate : expected) {
            expected_locations.push_back(candidate.location);
        }
        {
            INFO(iteration);
            CHECK(DrainEvictionOrder(index, pool) == expected_locations);
        }
    }
}

TEST_CASE("PrefixCacheIndexEvictionOrderTest.BoundedTraversalLeavesNewerEpochsForTheNextCall") {
    BlockPool pool(4, {1});
    PrefixCacheIndex index(kGroupId);
    CacheBlockRef pinned = pool.AcquireBlock(kGroupId);
    index.Register(pool, pinned, KeyOf("pinned"), 1, -1, CacheBoundaryKind::kChunk, nullptr, /*session=*/nullptr);
    const CacheBlockLocation first = Cache(index, pool, "first", 4);
    const CacheBlockLocation second = Cache(index, pool, "same-epoch", 4);
    const CacheBlockLocation later = Cache(index, pool, "later", 9);

    PrefixCacheIndex::EvictionCursor cursor;
    std::vector<PrefixCacheIndex::EvictionCandidate> batch;
    CHECK(index.PeekEvictionEpoch(pool, cursor) == 1u);
    CHECK(index.PeekEvictionEpoch(pool, cursor) == 1u);
    CHECK_FALSE(index.NextEvictionEpoch(pool, cursor, 3, batch));
    CHECK(batch.empty());
    CHECK(index.PeekEvictionEpoch(pool, cursor) == 4u);
    REQUIRE(index.NextEvictionEpoch(pool, cursor, 4, batch));
    REQUIRE(batch.size() == 2u);
    CHECK(batch[0].location == first);
    CHECK(batch[1].location == second);
    CHECK(index.PeekEvictionEpoch(pool, cursor) == 9u);
    batch.clear();
    CHECK_FALSE(index.NextEvictionEpoch(pool, cursor, 8, batch));
    CHECK(index.PeekEvictionEpoch(pool, cursor) == 9u);
    REQUIRE(index.NextEvictionEpoch(pool, cursor, 9, batch));
    REQUIRE(batch.size() == 1u);
    CHECK(batch[0].location == later);
    CHECK_FALSE(index.PeekEvictionEpoch(pool, cursor));
}

TEST_CASE("PrefixCacheIndexEvictionOrderTest.AZeroEpochAndAnAbsentTierAreDistinct") {
    BlockPool pool(1, {1});
    BlockPool empty_pool(1, {1});
    PrefixCacheIndex index(kGroupId);
    const CacheBlockLocation first = Cache(index, pool, "superseded", 0);
    PrefixCacheIndex::EvictionCursor cursor;
    CHECK(index.PeekEvictionEpoch(pool, cursor) == 0u);
    std::vector<PrefixCacheIndex::EvictionCandidate> batch;
    REQUIRE(index.NextEvictionEpoch(pool, cursor, 0, batch));
    REQUIRE(batch.size() == 1u);
    CHECK(batch[0].location == first);
    PrefixCacheIndex::EvictionCursor empty_cursor;
    CHECK_FALSE(index.PeekEvictionEpoch(empty_pool, empty_cursor));
    CHECK_FALSE(index.NextEvictionEpoch(empty_pool, empty_cursor, 0, batch));
    {
        INFO("an exhausted tier does not clear prior output");
        CHECK(batch.size() == 1u);
    }
}

TEST_CASE("PrefixCacheIndexEvictionOrderTest.SkipsKnownPinnedEpochsUntilTheirOwnersReleaseThem") {
    BlockPool pool(3, {1});
    PrefixCacheIndex index(kGroupId);
    const CacheBlockLocation held = Cache(index, pool, "held", 1);
    const CacheBlockLocation other = Cache(index, pool, "other", 8);
    CacheBlockRef owner = index.Find(pool, KeyOf("held"));
    CHECK(DrainEvictionOrder(index, pool) == (std::vector<CacheBlockLocation>{other}));

    {
        PrefixCacheIndex::EvictionCursor cursor;
        CHECK(index.PeekEvictionEpoch(pool, cursor) == 8u);
        std::vector<PrefixCacheIndex::EvictionCandidate> batch;
        CHECK_FALSE(index.NextEvictionEpoch(pool, cursor, 7, batch));
        CHECK(batch.empty());
        REQUIRE(index.NextEvictionEpoch(pool, cursor, 8, batch));
        REQUIRE(batch.size() == 1u);
        CHECK(batch.front().location == other);
        CHECK_FALSE(index.PeekEvictionEpoch(pool, cursor));
    }
    index.Register(pool, owner, KeyOf("held"), 3, -1, CacheBoundaryKind::kChunk, nullptr, /*session=*/nullptr);
    owner.reset();
    PrefixCacheIndex::EvictionCursor released;
    CHECK(index.PeekEvictionEpoch(pool, released) == 3u);
    CHECK(DrainEvictionOrder(index, pool) == (std::vector<CacheBlockLocation>{held, other}));
}

TEST_CASE("PrefixCacheIndexEvictionOrderTest.AnEpochBatchRanksAMovedEntryAtItsNewLocationWithoutHoldingItsSession") {
    BlockPool pool(4, {1});
    PrefixCacheIndex index(kGroupId);
    const auto session = std::make_shared<SessionCacheTag>();
    CacheBlockRef block = pool.AcquireBlock(kGroupId);
    const CacheBlockLocation from = block->Location();
    index.Register(pool, block, KeyOf("moved"), /*access_epoch=*/5, /*logical_block_index=*/3,
                   CacheBoundaryKind::kEndpoint, /*newly_cached=*/nullptr, session);
    block.reset();
    const CacheBlockLocation older = Cache(index, pool, "older", /*access_epoch=*/2);
    // Acquired at a newer epoch and released, then moved while no traversal
    // has set it aside: its order node is re-keyed in the live order.
    index.AcquireMatched(pool, std::vector<CacheKey>{KeyOf("moved")}, 0, GroupPrefixProbe{.hits = {1}},
                         /*access_epoch=*/7, session);
    CacheBlockRef copy = pool.AcquireBlock(kGroupId);
    const CacheBlockLocation to = copy->Location();
    index.Relocate(pool, from, copy);
    copy.reset();
    REQUIRE_FALSE(pool.IsOccupied(from));

    const auto session_owners = session.use_count();
    PrefixCacheIndex::EvictionCursor cursor;
    std::vector<PrefixCacheIndex::EvictionCandidate> batch;
    REQUIRE(index.NextEvictionEpoch(pool, cursor, std::numeric_limits<std::uint64_t>::max(), batch));
    REQUIRE(batch.size() == 1u);
    CHECK(batch[0].location == older);
    CHECK(batch[0].metadata.last_access_epoch == 2u);
    CHECK(batch[0].metadata.logical_block_index == -1);
    CHECK_FALSE(batch[0].metadata.was_acquired);
    REQUIRE(index.NextEvictionEpoch(pool, cursor, std::numeric_limits<std::uint64_t>::max(), batch));
    REQUIRE(batch.size() == 2u);
    CHECK(batch[1].location == to);
    CHECK(batch[1].metadata.last_access_epoch == 7u);
    CHECK(batch[1].metadata.logical_block_index == 3);
    CHECK(batch[1].metadata.boundary_kind == CacheBoundaryKind::kEndpoint);
    CHECK(batch[1].metadata.was_acquired);
    {
        INFO("a retained batch keeps no session alive");
        CHECK(session.use_count() == session_owners);
    }
    CHECK(index.MetadataFor(pool, to)->session == session);
    CHECK(index.Evict(pool, to) == KeyOf("moved"));
}

TEST_CASE("PrefixCacheIndexCommonOrderTest.DistinguishesAnAbsentCopyFromAnUntrackedPool") {
    BlockPool device(2, {1});
    BlockPool host(2, {1});
    BlockPool disk(2, {1});
    PrefixCacheIndex index(kGroupId);
    const auto location = Cache(index, device, "page", 1);
    const auto entry = index.FindEvictable(device, location);
    REQUIRE(entry);
    CHECK_FALSE(entry.TracksCommonEntries(host));
    index.TrackCommonEntries(device, host);
    index.TrackDiskCommonEntries(host, disk);
    CHECK(entry.TracksCommonEntries(host));
    CHECK_FALSE(entry.HasCommonCopy(host));
    const auto copy = Cache(index, host, "page", 2);
    CHECK(entry.HasCommonCopy(host));
    CHECK_FALSE(entry.HasCommonCopy(disk));
    CHECK_FALSE(entry.AcquireCommonCopy(disk));
    const auto peer = index.FindEvictable(host, copy);
    REQUIRE(peer);
    CHECK(peer.TracksCommonEntries(device));
    CHECK_FALSE(peer.TracksCommonEntries(disk));
    CHECK(index.Evict(host, copy) == KeyOf("page"));
    CHECK_FALSE(entry.HasCommonCopy(host));
    CHECK(entry.TracksCommonEntries(host));
}

TEST_CASE("PrefixCacheIndexDeviceOrderTest.RankTracksTiesRelocationAndRemoval") {
    BlockPool device(8, {2});
    BoundaryTree tree{BoundaryTree::Config{.prefix_granularity = 4,
                                           .closed_blocks_per_page = 2,
                                           .num_state_groups = 0,
                                           .has_prefix_closed_groups = true,
                                           .has_host_tier = false,
                                           .has_disk_tier = false,
                                           .queue_dead_candidates = false,
                                           .checkpoint_retention_enabled = false},
                      nullptr};
    tree.EnableDeviceSegmentRanking();
    PrefixCacheIndex index(kGroupId);
    index.TrackBoundaries(tree, device, /*host_pool=*/nullptr, /*disk_pool=*/nullptr, /*state=*/false, /*closed=*/true);
    std::vector<CacheKey> keys;
    for (const char* hash : {"a", "b", "c"}) {
        for (int offset = 0; offset < 2; ++offset) {
            CacheKey key = KeyOf(hash);
            key.page_offset = offset;
            keys.push_back(key);
            auto block = device.AcquireBlock(kGroupId);
            REQUIRE(block);
            index.Register(device, block, key, /*access_epoch=*/10, offset, CacheBoundaryKind::kChunk,
                           /*newly_cached=*/nullptr, /*session=*/nullptr);
        }
    }
    const auto check = [&] {
        for (const auto& [rank, segment] : tree.RankedDeviceSegments()) {
            const auto members = segment.node->DeviceMembers();
            REQUIRE_FALSE(members.empty());
            CHECK(rank == std::ranges::min_element(members, {}, &BoundaryTree::DeviceMember::Rank)->Rank());
        }
    };
    REQUIRE(tree.RankedDeviceSegments().size() == 3u);
    check();
    const auto touch = [&](int i, std::uint64_t epoch) {
        const auto match =
            index.AcquireMatched(device, keys, i, GroupPrefixProbe{.hits = {1}}, epoch, /*session=*/nullptr);
        REQUIRE(match.blocks.size() == 1u);
        CHECK(match.blocks.front());
        check();
    };
    // Refresh the non-leading member first, tie the epochs, then move the leader back.
    touch(0, 40);
    touch(1, 40);
    touch(1, 1);
    auto block = device.AcquireBlock(kGroupId);
    REQUIRE(block);
    const auto from = index.LocationOf(device, keys[1]);
    REQUIRE(from);
    index.Relocate(device, *from, block);
    check();
    block.reset();
    // Remove the last rekeyed boundary before rekeying another one.
    for (int i : {0, 1}) {
        const auto location = index.LocationOf(device, keys[i]);
        REQUIRE(location);
        CHECK(index.Evict(device, *location) == keys[i]);
    }
    touch(2, 45);
    touch(3, 45);
    touch(4, 4);
    check();
    CHECK(tree.RankedDeviceSegments().size() == 2u);
}

TEST_CASE("PrefixCacheIndexDeviceOrderTest.DestroyingAnIndexDetachesOnlyItsRankedDeviceMembers") {
    BlockPool device(2, {1});
    BlockPool host(2, {1});
    BoundaryTree tree{BoundaryTree::Config{.prefix_granularity = 4,
                                           .closed_blocks_per_page = 1,
                                           .num_state_groups = 0,
                                           .has_prefix_closed_groups = true,
                                           .has_host_tier = true,
                                           .has_disk_tier = false,
                                           .queue_dead_candidates = true,
                                           .checkpoint_retention_enabled = false},
                      nullptr};
    tree.EnableDeviceSegmentRanking();
    const std::vector<std::string> hashes{"shared"};
    const auto publication = tree.LinkPublication(CompletedPages{.prefix_hashes = hashes, .first_new_prefix_page = 0});
    const auto* node = tree.Find(ContentHash{"shared"});
    REQUIRE(node != nullptr);
    for (const std::uint64_t epoch : {5u, 17u}) {
        CacheBlockRef held;
        {
            PrefixCacheIndex index(kGroupId);
            index.TrackBoundaries(tree, device, &host, nullptr, /*state=*/false, /*closed=*/true);
            Cache(index, host, "shared", 1);
            CHECK(node->DeviceMembers().empty());
            Cache(index, device, "shared", epoch);
            index.Invalidate(host);
            REQUIRE(node->DeviceMembers().size() == 1u);
            REQUIRE(tree.RankedDeviceSegments().size() == 1u);
            CHECK(tree.RankedDeviceSegments().begin()->first.last_access_epoch == epoch);
            held = index.Find(device, KeyOf("shared"));
            REQUIRE(held);
        }
        CHECK(held.unique());
        CHECK(node->DeviceMembers().empty());
        CHECK(tree.RankedDeviceSegments().empty());
    }
}

TEST_CASE("PrefixCacheIndexCommonOrderTest.DeviceHitRefreshesOnlyMatchedPeersWithoutPinningThem") {
    for (const bool paired : {false, true}) {
        INFO(paired);
        BlockPool device(5, {1});
        BlockPool host(5, {1});
        PrefixCacheIndex index(kGroupId);
        if (paired) index.TrackCommonEntries(device, host);
        const std::vector<CacheKey> keys{KeyOf("past"), KeyOf("older"), KeyOf("skip"), KeyOf("newer"), KeyOf("absent")};
        for (const char* name : {"older", "newer", "absent"}) Cache(index, device, name, 5);
        const auto past = Cache(index, host, "past", 1);
        const auto older = Cache(index, host, "older", 2);
        const auto skip = Cache(index, host, "skip", 3);
        const auto newer = Cache(index, host, "newer", 30);
        const GroupPrefixProbe probe{.hits = {1, 0, 1, 1}};
        const auto acquired = index.AcquireMatchedAndTouch(device, keys, /*begin_block=*/1, probe, /*access_epoch=*/20,
                                                           /*session=*/nullptr, &host);
        REQUIRE(acquired.blocks.size() == probe.hits.size());
        CHECK_FALSE(acquired.blocks[1]);
        CHECK(index.NumPinnedEntries(device) == 3);
        CHECK(index.NumPinnedEntries(host) == 0);
        CHECK(index.MetadataFor(host, past)->eviction.last_access_epoch == 1u);
        CHECK(index.MetadataFor(host, older)->eviction.last_access_epoch == 20u);
        CHECK(index.MetadataFor(host, skip)->eviction.last_access_epoch == 3u);
        CHECK(index.MetadataFor(host, newer)->eviction.last_access_epoch == 30u);
        CHECK(index.NumEntries(host) == 4);
        CHECK(DrainEvictionOrder(index, host) == (std::vector<CacheBlockLocation>{past, skip, older, newer}));
    }
}

TEST_CASE("PrefixCacheIndexCommonOrderTest.TracksBothTiersAndUsesOnlySourceRecency") {
    BlockPool source(4, {1});
    BlockPool peer(4, {1});
    PrefixCacheIndex index(kGroupId);
    const auto a = Cache(index, source, "a", 10);
    const auto b = Cache(index, source, "b", 20);
    Cache(index, source, "source-only", 100);
    const auto peer_b = Cache(index, peer, "b", 90);
    index.TrackCommonEntries(source, peer);
    const auto common_keys = [&] {
        std::vector<std::string> keys;
        PrefixCacheIndex::CommonCursor cursor;
        while (const auto entry = index.NextCommonRecentEntry(source, cursor)) {
            keys.push_back(entry->key->content_hash.ToString());
        }
        return keys;
    };
    CHECK(common_keys() == (std::vector<std::string>{"b"}));
    const auto peer_a = Cache(index, peer, "a", 200);
    Cache(index, peer, "peer-only", 300);
    CHECK(common_keys() == (std::vector<std::string>{"b", "a"}));

    CacheBlockRef source_pin = index.Find(source, KeyOf("a"));
    CacheBlockRef peer_pin = index.Find(peer, KeyOf("b"));
    index.Register(source, source_pin, KeyOf("a"), 30, -1, CacheBoundaryKind::kChunk, nullptr, /*session=*/nullptr);
    CHECK(common_keys() == (std::vector<std::string>{"a", "b"}));
    {
        PrefixCacheIndex::CommonCursor cursor;
        const auto first = index.NextCommonRecentEntry(source, cursor);
        const auto second = index.NextCommonRecentEntry(source, cursor);
        REQUIRE(first);
        REQUIRE(second);
        CHECK(first->source.location == a);
        CHECK(first->peer.location == peer_a);
        CHECK(first->source.pinned);
        CHECK_FALSE(first->peer.pinned);
        CHECK(second->source.location == b);
        CHECK(second->peer.location == peer_b);
        CHECK_FALSE(second->source.pinned);
        CHECK(second->peer.pinned);
        // Borrowed snapshots must not prevent removing the peer copy.
        CHECK(index.Evict(peer, peer_a) == KeyOf("a"));
    }
    CHECK(common_keys() == (std::vector<std::string>{"b"}));
    Cache(index, peer, "a", 500);
    CHECK(common_keys() == (std::vector<std::string>{"a", "b"}));
    source_pin.reset();
    peer_pin.reset();
    CHECK(index.Evict(source, b) == KeyOf("b"));
    CHECK(common_keys() == (std::vector<std::string>{"a"}));
    Cache(index, source, "b", 0);
    CHECK(common_keys() == (std::vector<std::string>{"a", "b"}));
}

TEST_CASE("PrefixCacheIndexCommonOrderTest.KeepsEvictionAndCommonOrderCurrentWhenPinnedEntriesChangeAge") {
    BlockPool source(2, {1});
    BlockPool peer(2, {1});
    PrefixCacheIndex index(kGroupId);
    index.TrackCommonEntries(source, peer);
    const auto held = Cache(index, source, "held", 4);
    const auto other = Cache(index, source, "other", 7);
    Cache(index, peer, "held", 40);
    Cache(index, peer, "other", 70);

    CacheBlockRef pin = index.Find(source, KeyOf("held"));
    CHECK(DrainEvictionOrder(index, source) == (std::vector<CacheBlockLocation>{other}));
    index.Register(source, pin, KeyOf("held"), 9, -1, CacheBoundaryKind::kChunk, nullptr, /*session=*/nullptr);
    {
        PrefixCacheIndex::CommonCursor cursor;
        const auto first = index.NextCommonRecentEntry(source, cursor);
        const auto second = index.NextCommonRecentEntry(source, cursor);
        REQUIRE(first);
        REQUIRE(second);
        CHECK(*first->key == KeyOf("held"));
        CHECK(first->source.metadata.eviction.last_access_epoch == 9u);
        CHECK(first->peer.metadata.eviction.last_access_epoch == 40u);
        CHECK(first->source.pinned);
        CHECK_FALSE(first->peer.pinned);
        CHECK(*second->key == KeyOf("other"));
        CHECK_FALSE(index.NextCommonRecentEntry(source, cursor));
    }
    pin.reset();
    CHECK(DrainEvictionOrder(index, source) == (std::vector<CacheBlockLocation>{other, held}));

    // A superseded entry can move back to epoch zero while pinned. Releasing
    // its owner must restore that age to the eviction order as well.
    pin = index.Find(source, KeyOf("held"));
    CHECK(DrainEvictionOrder(index, source) == (std::vector<CacheBlockLocation>{other}));
    index.Register(source, pin, KeyOf("held"), 0, -1, CacheBoundaryKind::kChunk, nullptr, /*session=*/nullptr);
    pin.reset();
    CHECK(DrainEvictionOrder(index, source) == (std::vector<CacheBlockLocation>{held, other}));
    PrefixCacheIndex::CommonCursor cursor;
    const auto first = index.NextCommonRecentEntry(source, cursor);
    const auto second = index.NextCommonRecentEntry(source, cursor);
    REQUIRE(first);
    REQUIRE(second);
    CHECK(*first->key == KeyOf("other"));
    CHECK(*second->key == KeyOf("held"));
    CHECK(second->source.metadata.eviction.last_access_epoch == 0u);
    CHECK_FALSE(second->source.pinned);
    CHECK_FALSE(index.NextCommonRecentEntry(source, cursor));
}

// The common order follows a relocated source entry: the pair stays, listed
// at the new location, and leaves with the entry.
TEST_CASE("PrefixCacheIndexCommonOrderTest.KeepsTheCommonOrderCurrentWhenAnEntryMoves") {
    BlockPool source(3, {1});
    BlockPool peer(1, {1});
    PrefixCacheIndex index(kGroupId);
    index.TrackCommonEntries(source, peer);
    const CacheBlockLocation from = Cache(index, source, "moved", 4);
    Cache(index, source, "other", 7);
    Cache(index, peer, "moved", 40);
    CacheBlockRef pin = index.Find(source, KeyOf("moved"));
    CacheBlockRef copy = source.AcquireBlock(kGroupId);
    const CacheBlockLocation to = copy->Location();
    index.Relocate(source, from, copy);
    pin = std::move(copy);
    {
        PrefixCacheIndex::CommonCursor cursor;
        const auto common = index.NextCommonRecentEntry(source, cursor);
        REQUIRE(common);
        CHECK(*common->key == KeyOf("moved"));
        CHECK(common->source.location == to);
        CHECK(common->source.metadata.eviction.last_access_epoch == 4u);
        CHECK(common->source.pinned);
        CHECK_FALSE(index.NextCommonRecentEntry(source, cursor));
    }
    pin.reset();
    CHECK(index.Evict(source, to) == KeyOf("moved"));
    PrefixCacheIndex::CommonCursor cursor;
    CHECK_FALSE(index.NextCommonRecentEntry(source, cursor));
}

TEST_CASE("PrefixCacheIndexSnapshotTest.VisitsBothOwnershipKindsWithoutTouchingOrPinningEntries") {
    BlockPool pool(3, {1});
    BlockPool absent(1, {1});
    PrefixCacheIndex index(kGroupId);
    const auto old = Cache(index, pool, "old", 0);
    const auto held = Cache(index, pool, "held", 6);
    const auto recent = Cache(index, pool, "recent", 9);
    CacheBlockRef pin = index.Find(pool, KeyOf("held"));
    std::vector<std::string> seen;
    index.ForEachEntry(pool, [&](const CacheKey& key, const PrefixCacheIndex::CachedBlockSnapshot& entry) {
        seen.push_back(key.content_hash.ToString());
        CHECK(entry.pinned == (key == KeyOf("held")));
        CHECK_FALSE(entry.metadata.eviction.was_acquired);
        if (key == KeyOf("old")) {
            CHECK(entry.location == old);
            CHECK(entry.metadata.eviction.last_access_epoch == 0u);
        } else if (key == KeyOf("held")) {
            CHECK(entry.location == held);
            CHECK(entry.metadata.eviction.last_access_epoch == 6u);
        } else {
            CHECK(key == KeyOf("recent"));
            CHECK(entry.location == recent);
            CHECK(entry.metadata.eviction.last_access_epoch == 9u);
        }
    });
    std::ranges::sort(seen);
    CHECK(seen == (std::vector<std::string>{"held", "old", "recent"}));
    CHECK(pin.use_count() == 2u);
    CHECK(DrainEvictionOrder(index, pool) == (std::vector<CacheBlockLocation>{old, recent}));
    CHECK_FALSE(index.Evict(pool, held));
    pin = {};
    {
        CacheBlockRef block = index.Find(pool, KeyOf("held"));
        index.Register(pool, block, KeyOf("held"), 10, -1, CacheBoundaryKind::kChunk, nullptr, /*session=*/nullptr);
    }
    index.ForEachEntry(pool, [&](const CacheKey& key, const PrefixCacheIndex::CachedBlockSnapshot& entry) {
        CHECK_FALSE(entry.pinned);
        if (key == KeyOf("held")) {
            CHECK(entry.metadata.eviction.last_access_epoch == 10u);
        }
    });
    CHECK(index.Evict(pool, old) == KeyOf("old"));
    CHECK(index.Evict(pool, held) == KeyOf("held"));
    index.ForEachEntry(absent, [&](const CacheKey&, const PrefixCacheIndex::CachedBlockSnapshot&) {
        FAIL_CHECK("an absent tier contains no entries");
    });
}

TEST_CASE("PrefixCacheIndexEvictionOrderTest.SkipsPinnedEpochsAndReturnsTheWholeNextEpoch") {
    BlockPool pool(5, {1});
    PrefixCacheIndex index(kGroupId);
    std::vector<CacheBlockRef> pinned;
    for (std::uint64_t epoch : {1u, 2u, 3u}) {
        CacheBlockRef block = pool.AcquireBlock(kGroupId);
        index.Register(pool, block, KeyOf("pinned-" + std::to_string(epoch)), epoch,
                       /*logical_block_index=*/-1, CacheBoundaryKind::kChunk, /*newly_cached=*/nullptr,
                       /*session=*/nullptr);
        pinned.push_back(std::move(block));
    }
    const CacheBlockLocation first = Cache(index, pool, "first", /*access_epoch=*/3);
    const CacheBlockLocation second = Cache(index, pool, "second", /*access_epoch=*/3);
    PrefixCacheIndex::EvictionCursor cursor;
    std::vector<PrefixCacheIndex::EvictionCandidate> batch;
    REQUIRE(index.NextEvictionEpoch(pool, cursor, std::numeric_limits<std::uint64_t>::max(), batch));
    REQUIRE(batch.size() == 2u);
    CHECK(batch[0].location == first);
    CHECK(batch[1].location == second);
    batch.clear();
    CHECK_FALSE(index.NextEvictionEpoch(pool, cursor, std::numeric_limits<std::uint64_t>::max(), batch));
    CHECK(batch.empty());
}

TEST_CASE("PrefixCacheIndexEvictionOrderTest.ExhaustsTheMaximumEpochWithoutWrapping") {
    BlockPool pool(1, {1});
    PrefixCacheIndex index(kGroupId);
    Cache(index, pool, "last", std::numeric_limits<std::uint64_t>::max());
    PrefixCacheIndex::EvictionCursor cursor;
    std::vector<PrefixCacheIndex::EvictionCandidate> batch;
    REQUIRE(index.NextEvictionEpoch(pool, cursor, std::numeric_limits<std::uint64_t>::max(), batch));
    REQUIRE(batch.size() == 1u);
    batch.clear();
    CHECK_FALSE(index.NextEvictionEpoch(pool, cursor, std::numeric_limits<std::uint64_t>::max(), batch));
    CHECK(batch.empty());
}

TEST_CASE("PrefixCacheIndexEvictionOrderTest.ReRegisteringAtAnOlderEpochMovesTheEntryEarlier") {
    BlockPool pool(3, {1});
    PrefixCacheIndex index(kGroupId);
    CacheBlockRef refreshed = pool.AcquireBlock(kGroupId);
    REQUIRE(refreshed);
    const CacheBlockLocation moved = refreshed->Location();
    index.Register(pool, refreshed, KeyOf("moved"), /*access_epoch=*/30, /*logical_block_index=*/-1,
                   CacheBoundaryKind::kChunk, /*newly_cached=*/nullptr, /*session=*/nullptr);
    const CacheBlockLocation settled = Cache(index, pool, "settled", /*access_epoch=*/20);

    // A request that continues under its original epoch re-registers its pages
    // at an epoch older than entries published since, so the order cannot be
    // maintained by append alone.
    index.Register(pool, refreshed, KeyOf("moved"), /*access_epoch=*/5, /*logical_block_index=*/-1,
                   CacheBoundaryKind::kChunk, /*newly_cached=*/nullptr, /*session=*/nullptr);
    refreshed.reset();

    CHECK(DrainEvictionOrder(index, pool) == (std::vector<CacheBlockLocation>{moved, settled}));
}

TEST_CASE("PrefixCacheIndexEvictionOrderTest.AcquiringAMatchMovesTheEntryToTheRequestEpoch") {
    BlockPool pool(3, {1});
    PrefixCacheIndex index(kGroupId);
    const CacheBlockLocation matched = Cache(index, pool, "matched", /*access_epoch=*/10);
    const CacheBlockLocation untouched = Cache(index, pool, "untouched", /*access_epoch=*/20);

    const std::vector<CacheKey> keys{KeyOf("matched")};
    const GroupPrefixProbe probe{.hits = {1}};
    PrefixMatch match =
        index.AcquireMatched(pool, keys, /*begin_block=*/0, probe, /*access_epoch=*/40, /*session=*/nullptr);
    REQUIRE(match.blocks.size() == 1u);
    match.blocks.clear();

    CHECK(DrainEvictionOrder(index, pool) == (std::vector<CacheBlockLocation>{untouched, matched}));
}

// Hits re-keyed to a new epoch, and entries published under it, append at
// the end of the order and become its insertion hint. The order stays exact
// when that last entry leaves it right away (re-keyed again, evicted, or set
// aside by a traversal while pinned), and when appends and restores follow.
TEST_CASE("PrefixCacheIndexEvictionOrderTest.AppendsAtTheNewestEpochAndRemovesTheLastEntry") {
    BlockPool pool(10, {1});
    PrefixCacheIndex index(kGroupId);
    std::vector<CacheBlockLocation> cached;
    std::vector<CacheKey> keys;
    for (int i = 0; i < 6; ++i) {
        cached.push_back(Cache(index, pool, std::to_string(i), /*access_epoch=*/1 + i));
        keys.push_back(KeyOf(std::to_string(i)));
    }
    for (int i = 0; i < 4; ++i) {
        index.AcquireMatched(pool, std::vector<CacheKey>{keys[i]}, /*begin_block=*/0, GroupPrefixProbe{.hits = {1}},
                             /*access_epoch=*/10 + i, /*session=*/nullptr);
    }
    CHECK(DrainEvictionOrder(index, pool) ==
          (std::vector<CacheBlockLocation>{cached[4], cached[5], cached[0], cached[1], cached[2], cached[3]}));

    index.AcquireMatched(pool, std::vector<CacheKey>{keys[3]}, 0, GroupPrefixProbe{.hits = {1}}, 20, nullptr);
    const CacheBlockLocation evicted = Cache(index, pool, "evicted", 30);
    REQUIRE(index.Evict(pool, evicted));
    const CacheBlockLocation mid = Cache(index, pool, "mid", 15);
    CHECK(DrainEvictionOrder(index, pool) ==
          (std::vector<CacheBlockLocation>{cached[4], cached[5], cached[0], cached[1], cached[2], mid, cached[3]}));

    const CacheBlockLocation pinned = Cache(index, pool, "pinned", 40);
    CacheBlockRef pin = index.Find(pool, KeyOf("pinned"));
    CHECK(DrainEvictionOrder(index, pool) ==
          (std::vector<CacheBlockLocation>{cached[4], cached[5], cached[0], cached[1], cached[2], mid, cached[3]}));
    const CacheBlockLocation before_pinned = Cache(index, pool, "before-pinned", 35);
    const CacheBlockLocation appended = Cache(index, pool, "appended", 50);
    pin.reset();
    const std::vector<CacheBlockLocation> order = DrainEvictionOrder(index, pool);
    CHECK(order == (std::vector<CacheBlockLocation>{cached[4], cached[5], cached[0], cached[1], cached[2], mid,
                                                    cached[3], before_pinned, pinned, appended}));

    for (const CacheBlockLocation location : order) {
        REQUIRE(index.Evict(pool, location));
    }
    CHECK(index.NumEntries(pool) == 0);
    CHECK(index.PotentiallyEvictableEntries(pool) == 0u);
}

// Pages freed suffix first are reused, and published, in descending location
// order: each lands just before the previous one, inside the order or at its
// end.
TEST_CASE("PrefixCacheIndexEvictionOrderTest.PublishingInDescendingLocationOrderKeepsTheOrder") {
    BlockPool pool(10, {1});
    PrefixCacheIndex index(kGroupId);
    const CacheBlockLocation oldest = Cache(index, pool, "oldest", /*access_epoch=*/1);
    const CacheBlockLocation newest = Cache(index, pool, "newest", /*access_epoch=*/9);
    std::vector<CacheBlockRef> blocks;
    for (int i = 0; i < 8; ++i) {
        blocks.push_back(pool.AcquireBlock(kGroupId));
    }
    std::ranges::sort(blocks, {}, [](const CacheBlockRef& block) {
        const CacheBlockLocation location = block->Location();
        return std::pair{location.lcm_block_id, location.slot_index};
    });
    std::vector<CacheBlockLocation> locations;
    for (const CacheBlockRef& block : blocks) {
        locations.push_back(block->Location());
    }
    for (int i = 7; i >= 0; --i) {
        index.Register(pool, blocks[i], KeyOf(std::to_string(i)), /*access_epoch=*/i < 4 ? 5 : 10,
                       /*logical_block_index=*/i, CacheBoundaryKind::kChunk, /*newly_cached=*/nullptr,
                       /*session=*/nullptr);
    }
    blocks.clear();

    CHECK(DrainEvictionOrder(index, pool) ==
          (std::vector<CacheBlockLocation>{oldest, locations[0], locations[1], locations[2], locations[3], newest,
                                           locations[4], locations[5], locations[6], locations[7]}));
}

TEST_CASE("PrefixCacheIndexEvictionOrderTest.AcquiredOwnersRestoreOrderOnLastReleaseAndUnwind") {
    BlockPool pool(3, {1});
    PrefixCacheIndex index(kGroupId);
    const auto hit = Cache(index, pool, "hit", 10);
    const auto other = Cache(index, pool, "other", 20);
    const std::vector<CacheKey> keys{KeyOf("hit")};
    const GroupPrefixProbe probe{.hits = {1}};
    CacheBlockRef retained;
    try {
        auto match = index.AcquireMatched(pool, keys, 0, probe, 40, nullptr);
        retained = match.blocks.front();
        CHECK_FALSE(index.Evict(pool, hit));
        // NOLINTNEXTLINE(clang-analyzer-deadcode.DeadStores)
        auto older = index.AcquireMatched(pool, keys, 0, probe, 5, nullptr);
        throw 7;
    } catch (int) {  // NOLINT(bugprone-empty-catch): the throw only unwinds the matches above.
    }
    CHECK(DrainEvictionOrder(index, pool) == (std::vector<CacheBlockLocation>{other}));
    retained.reset();
    CHECK(DrainEvictionOrder(index, pool) == (std::vector<CacheBlockLocation>{hit, other}));
    CHECK(index.Evict(pool, hit) == KeyOf("hit"));
    CHECK(pool.NumEmptyLcmBlocks() == 2);
}

TEST_CASE("PrefixCacheIndexEvictionOrderTest.DestroyingIndexCancelsAnAcquiredOwnersNotification") {
    BlockPool pool(1, {1});
    PrefixMatch match;
    {
        PrefixCacheIndex index(kGroupId);
        Cache(index, pool, "hit", 10);
        match = index.AcquireMatched(pool, std::vector<CacheKey>{KeyOf("hit")}, 0, GroupPrefixProbe{.hits = {1}}, 20,
                                     nullptr);
        CHECK(match.blocks.front().use_count() == 2);
        CHECK(DrainEvictionOrder(index, pool).empty());
    }
    CHECK(match.blocks.front().use_count() == 1);
    CHECK(pool.NumEmptyLcmBlocks() == 0);
    match.blocks.clear();
    CHECK(pool.NumEmptyLcmBlocks() == 1);
}

TEST_CASE("PrefixCacheIndexInspectionTest.ProbeLocationsRecheckIdentityAfterSlotReuse") {
    BlockPool pool(2, {1});
    PrefixCacheIndex index(kGroupId);
    const auto original = Cache(index, pool, "hit", 10);
    const auto other = Cache(index, pool, "other", 20);
    const std::vector<CacheKey> keys{KeyOf("unused"), KeyOf("hit")};
    FullAttnMatcher matcher;
    const auto probe = matcher.Probe(index, pool, keys, 1, 2, nullptr);
    REQUIRE(probe.hits == (std::vector<std::uint8_t>{1}));
    // A probe is non-owning: it neither prevents eviction nor keeps the old
    // control object alive when the location is reused for another identity.
    REQUIRE(index.Evict(pool, original));
    CHECK(Cache(index, pool, "replacement", 30) == original);
    REQUIRE(index.Evict(pool, other));
    CHECK(Cache(index, pool, "hit", 40) == other);
    CHECK(index.MatchedLocations(pool, keys, 1, probe) == (std::vector<CacheBlockLocation>{other}));
    auto match = index.AcquireMatched(pool, keys, 1, probe, 50, nullptr);
    REQUIRE(match.blocks.size() == 1u);
    CHECK(match.blocks.front()->Location() == other);
    CHECK_FALSE(index.Evict(pool, other));
    match.blocks.clear();
    CHECK(index.Evict(pool, other) == KeyOf("hit"));
}

TEST_CASE("PrefixCacheIndexInspectionTest.ProbeLocationsDoNotConfusePoolsOrRelocatedEntries") {
    BlockPool device(3, {1});
    BlockPool host(3, {1});
    PrefixCacheIndex index(kGroupId);
    const auto from = Cache(index, device, "hit", 10);
    Cache(index, host, "other", 10);
    const auto host_hit = Cache(index, host, "hit", 20);
    const std::vector<CacheKey> keys{KeyOf("hit")};
    FullAttnMatcher matcher;
    const auto probe = matcher.Probe(index, device, keys, 0, 1, nullptr);
    auto copy = device.AcquireBlock(kGroupId);
    const auto to = copy->Location();
    index.Relocate(device, from, copy);
    copy.reset();
    CHECK(index.MatchedLocations(device, keys, 0, probe) == (std::vector<CacheBlockLocation>{to}));
    CHECK(index.MatchedLocations(host, keys, 0, probe) == (std::vector<CacheBlockLocation>{host_hit}));
    auto match = index.AcquireMatched(host, keys, 0, probe, 30, nullptr);
    REQUIRE(match.blocks.size() == 1u);
    CHECK(match.blocks.front().IsOwnedBy(host));
    CHECK(match.blocks.front()->Location() == host_hit);
}

TEST_CASE("PrefixCacheIndexEvictionOrderTest.EvictedEntriesLeaveTheOrder") {
    BlockPool pool(3, {1});
    PrefixCacheIndex index(kGroupId);
    const CacheBlockLocation evicted = Cache(index, pool, "evicted", /*access_epoch=*/10);
    const CacheBlockLocation kept = Cache(index, pool, "kept", /*access_epoch=*/20);

    REQUIRE(index.Evict(pool, evicted).has_value());

    CHECK(DrainEvictionOrder(index, pool) == (std::vector<CacheBlockLocation>{kept}));
    CHECK(index.NumEntries(pool) == 1);
}

// A lone request's compaction copies a published block and moves its entry
// onto the copy: the entry keeps its age, acquisition mark, pin and its hold
// on the boundary-tree node (which keeps its boundary), nothing is left at
// the old location, and the eviction order lists it where it is now once
// the pin goes.
TEST_CASE("PrefixCacheIndexEvictionOrderTest.RelocatesAnEntryOntoItsCopyWithItsAgePinAndHold") {
    BlockPool pool(4, {1});
    BoundaryTree tree(BoundaryTree::Config{.prefix_granularity = 8,
                                           .closed_blocks_per_page = 1,
                                           .num_state_groups = 0,
                                           .has_prefix_closed_groups = true,
                                           .has_host_tier = false,
                                           .has_disk_tier = false,
                                           .queue_dead_candidates = false,
                                           .checkpoint_retention_enabled = false},
                      /*checkpoints=*/nullptr);
    PrefixCacheIndex index(kGroupId);
    index.TrackBoundaries(tree, pool, /*host_pool=*/nullptr, /*disk_pool=*/nullptr, /*state=*/false,
                          /*closed=*/true);
    const std::vector<std::string> hashes{"moved"};
    BoundaryTree::Hold publication =
        tree.LinkPublication(CompletedPages{.prefix_hashes = hashes, .first_new_prefix_page = 0});
    const CacheBlockLocation from = Cache(index, pool, "moved", /*access_epoch=*/10);
    const CacheBlockLocation other = Cache(index, pool, "other", /*access_epoch=*/20);
    publication.reset();
    const BoundaryTree::Node* node = tree.Find(ContentHash{"moved"});
    REQUIRE(node != nullptr);
    REQUIRE(node->boundary_tokens == 8);

    // Pinned by a hit, and set aside by a traversal that found it pinned.
    CacheBlockRef pin =
        index
            .AcquireMatched(pool, std::vector<CacheKey>{KeyOf("moved")}, 0, GroupPrefixProbe{.hits = {1}},
                            /*access_epoch=*/10, /*session=*/nullptr)
            .blocks.front();
    CHECK(DrainEvictionOrder(index, pool) == (std::vector<CacheBlockLocation>{other}));
    CacheBlockRef copy = pool.AcquireBlock(kGroupId);
    const CacheBlockLocation to = copy->Location();
    index.Relocate(pool, from, copy);
    pin = std::move(copy);  // the pin follows; nothing holds the old block
    CHECK_FALSE(pool.IsOccupied(from));
    CHECK_FALSE(index.Contains(pool, from));
    CHECK(index.KeyOf(pool, to) == KeyOf("moved"));
    const auto moved = index.Inspect(pool, KeyOf("moved"));
    REQUIRE(moved);
    CHECK(moved->location == to);
    CHECK(moved->metadata.eviction.last_access_epoch == 10u);
    CHECK(moved->metadata.eviction.was_acquired);
    CHECK(moved->pinned);
    CHECK(tree.Find(ContentHash{"moved"}) == node);
    CHECK(node->Entries(BoundaryTree::kDevice) == 1);
    CHECK(node->boundary_tokens == 8);
    // Set aside while pinned; back in age order, at the new location, once
    // the pin goes.
    CHECK(DrainEvictionOrder(index, pool) == (std::vector<CacheBlockLocation>{other}));
    pin.reset();
    CHECK(DrainEvictionOrder(index, pool) == (std::vector<CacheBlockLocation>{to, other}));
    CHECK(index.Evict(pool, to) == KeyOf("moved"));
    CHECK(tree.Find(ContentHash{"moved"}) == nullptr);
}

TEST_CASE("PrefixCacheIndexEvictionOrderTest.MatchesTheEvictableSetSeenByAFullScan") {
    BlockPool pool(64, {1});
    PrefixCacheIndex index(kGroupId);
    std::vector<CacheBlockRef> pinned;
    for (int i = 0; i < 40; ++i) {
        // Interleave epochs so registration order and eviction order differ.
        const std::uint64_t access_epoch = static_cast<std::uint64_t>((i * 17) % 23 + 1);
        if (i % 5 == 0) {
            CacheBlockRef block = pool.AcquireBlock(kGroupId);
            REQUIRE(block);
            index.Register(pool, block, KeyOf("pinned-" + std::to_string(i)), access_epoch,
                           /*logical_block_index=*/-1, CacheBoundaryKind::kChunk, /*newly_cached=*/nullptr,
                           /*session=*/nullptr);
            pinned.push_back(std::move(block));
            continue;
        }
        Cache(index, pool, "entry-" + std::to_string(i), access_epoch);
    }

    std::vector<CacheBlockLocation> streamed = DrainEvictionOrder(index, pool);
    std::vector<CacheBlockLocation> scanned;
    for (const PrefixCacheIndex::EvictionCandidate& candidate : index.EvictableCandidates(pool)) {
        scanned.push_back(candidate.location);
    }
    REQUIRE(streamed.size() == scanned.size());

    const auto by_location = [](CacheBlockLocation lhs, CacheBlockLocation rhs) {
        return lhs.lcm_block_id != rhs.lcm_block_id ? lhs.lcm_block_id < rhs.lcm_block_id
                                                    : lhs.slot_index < rhs.slot_index;
    };
    std::ranges::sort(streamed, by_location);
    std::ranges::sort(scanned, by_location);
    CHECK(streamed == scanned);

    pinned.clear();
}

}  // namespace
}  // namespace tokenspeed::test

namespace tokenspeed::test {
TEST_CASE("PrefixCacheSessionTest.TouchExistingMergesOwnershipBeforeRefreshingDemotedCopies") {
    for (const bool demoted : {false, true}) {
        for (const std::string visitor_id : {"first", "second", ""}) {
            INFO(demoted);
            INFO(visitor_id);
            BlockPool device(1, {1});
            BlockPool host(1, {1});
            PrefixCacheIndex index(kGroupId);
            auto owner = std::make_shared<SessionCacheTag>();
            owner->id = "first";
            SessionCacheOwner visitor;
            if (visitor_id == "first") {
                visitor = owner;
            } else if (!visitor_id.empty()) {
                visitor = std::make_shared<SessionCacheTag>();
                visitor->id = visitor_id;
            }
            const std::vector<CacheKey> keys{KeyOf("entry")};
            auto host_block = host.AcquireBlock(kGroupId);
            index.Register(host, host_block, keys[0], 10, 0, CacheBoundaryKind::kChunk, nullptr, owner);
            host_block.reset();
            if (demoted) {
                owner->demoted = true;
                REQUIRE(index.DemoteSession(host, owner) == 1u);
            }
            const std::vector<CacheBlockRef> sources{device.AcquireBlock(kGroupId)};
            index.TouchExisting(host, keys, sources, 20, visitor);
            const auto entry = index.Inspect(host, keys[0]);
            REQUIRE(entry);
            CHECK_FALSE(entry->pinned);
            CHECK(entry->metadata.session == (visitor == owner ? owner : nullptr));
            CHECK(entry->metadata.eviction.last_access_epoch == (demoted && visitor == owner ? 0u : 20u));
            CHECK(index.DemoteSession(host, owner) == (!demoted && visitor == owner ? 1u : 0u));
            if (visitor != owner) {
                CHECK(index.Inspect(host, keys[0])->metadata.eviction.last_access_epoch == 20u);
            }
        }
    }
}

TEST_CASE("PrefixCacheSessionTest.TouchExistingKeepsNewerEpochsAndDoesNotInsertPinOrTouchMissingSources") {
    BlockPool device(2, {1});
    BlockPool host(3, {1});
    PrefixCacheIndex index(kGroupId);
    auto owner = std::make_shared<SessionCacheTag>();
    owner->id = "first";
    const std::vector<CacheKey> keys{KeyOf("present"), KeyOf("no-source"), KeyOf("absent")};
    for (std::size_t i = 0; i < 2; ++i) {
        auto block = host.AcquireBlock(kGroupId);
        index.Register(host, block, keys[i], 30, 0, CacheBoundaryKind::kChunk, nullptr, owner);
    }
    const std::vector<CacheBlockRef> sources{device.AcquireBlock(kGroupId), {}, device.AcquireBlock(kGroupId)};
    index.TouchExisting(host, keys, sources, 20, /*session=*/nullptr);
    const auto present = index.Inspect(host, keys[0]);
    const auto skipped = index.Inspect(host, keys[1]);
    REQUIRE(present);
    REQUIRE(skipped);
    CHECK(present->metadata.eviction.last_access_epoch == 30u);
    CHECK_FALSE(present->metadata.session);
    CHECK(skipped->metadata.eviction.last_access_epoch == 30u);
    CHECK(skipped->metadata.session == owner);
    CHECK_FALSE(index.Contains(host, keys[2]));
    CHECK(host.NumEmptyLcmBlocks() == 1);
    CHECK_FALSE(present->pinned);
    CHECK_FALSE(skipped->pinned);
    CHECK_FALSE(present->metadata.eviction.was_acquired);
    CHECK(sources[0].use_count() == 1);
    CHECK(sources[2].use_count() == 1);
}

TEST_CASE("PrefixCacheSessionTest.DemotionAgesExclusiveIdleBlocksButProtectsSharedAndActiveBlocks") {
    BlockPool pool(5, {1});
    PrefixCacheIndex index(kGroupId);
    auto first = std::make_shared<SessionCacheTag>();
    first->id = "first";
    auto second = std::make_shared<SessionCacheTag>();
    second->id = "second";
    auto publish = [&](const std::string& key, const SessionCacheOwner& session, std::uint64_t epoch) {
        auto block = pool.AcquireBlock(kGroupId);
        index.Register(pool, block, KeyOf(key), epoch, 0, CacheBoundaryKind::kChunk, nullptr, session);
        return block;
    };
    auto exclusive = publish("exclusive", first, 20);
    auto exclusive_location = exclusive->Location();
    exclusive = {};
    auto shared = publish("shared", first, 30);
    index.Register(pool, shared, KeyOf("shared"), 40, 0, CacheBoundaryKind::kChunk, nullptr, second);
    auto shared_location = shared->Location();
    shared = {};
    auto active = publish("active", first, 50);
    auto active_location = active->Location();
    auto other = publish("other", second, 10);
    auto other_location = other->Location();
    other = {};
    first->demoted = true;
    CHECK(index.DemoteSession(pool, first) == 1u);
    CHECK(index.MetadataFor(pool, exclusive_location)->eviction.last_access_epoch == 0u);
    CHECK(index.MetadataFor(pool, shared_location)->eviction.last_access_epoch == 40u);
    CHECK(index.MetadataFor(pool, active_location)->eviction.last_access_epoch == 50u);
    CHECK(index.MetadataFor(pool, other_location)->eviction.last_access_epoch == 10u);
    CHECK(DrainEvictionOrder(index, pool) ==
          (std::vector<CacheBlockLocation>{exclusive_location, other_location, shared_location}));
    CHECK_FALSE(index.Evict(pool, active_location).has_value());
    active = {};
    CHECK(index.DemoteSession(pool, first) == 1u);
    CHECK(index.DemoteSession(pool, first) == 0u);
    CHECK(index.Contains(pool, KeyOf("exclusive")));
    first->demoted = false;
    auto hit = index.AcquireMatched(pool, std::vector<CacheKey>{KeyOf("exclusive")}, 0, GroupPrefixProbe{.hits = {1}},
                                    60, first);
    CHECK(index.MetadataFor(pool, exclusive_location)->eviction.last_access_epoch == 60u);
    hit.blocks.clear();
    CHECK(DrainEvictionOrder(index, pool) ==
          (std::vector<CacheBlockLocation>{active_location, other_location, shared_location, exclusive_location}));
}

TEST_CASE("PrefixCacheIndexParentEntriesTest.MatchesAFullScanAcrossEveryEntryChange") {
    constexpr std::int32_t kParents = 6;
    constexpr std::int32_t kPacking = 4;
    BlockPool pool(kParents, {kPacking});
    PrefixCacheIndex index(kGroupId);
    index.TrackParentEntries(pool);
    std::mt19937 random(20261118);
    std::vector<std::string> keys;
    std::vector<CacheBlockRef> pins;
    // Blocks a request holds unpublished: occupied, never entries.
    std::vector<CacheBlockRef> private_blocks;
    for (int iteration = 0; iteration < 4000; ++iteration) {
        const bool has_room = pool.NumEmptyLcmBlocks() > 0 || pool.NumFreeSlots(kGroupId) > 0;
        const CacheKey key = KeyOf(keys.empty() ? std::string{} : keys[random() % keys.size()]);
        const std::optional<CacheBlockLocation> location = keys.empty() ? std::nullopt : index.LocationOf(pool, key);
        switch (random() % 8) {
            case 0:
            case 1:
                if (has_room) {
                    keys.push_back(std::to_string(iteration));
                    Cache(index, pool, keys.back(), random() % 9);
                }
                break;
            case 2:  // republished at another epoch, newer or older
                if (CacheBlockRef block = location ? index.Find(pool, key) : CacheBlockRef{}) {
                    index.Register(pool, block, key, random() % 9, -1, CacheBoundaryKind::kChunk, nullptr, nullptr);
                }
                break;
            case 3:  // a hit pins and touches it
                if (location) {
                    pins.push_back(index
                                       .AcquireMatched(pool, std::vector<CacheKey>{key}, 0,
                                                       GroupPrefixProbe{.hits = {1}}, random() % 9, nullptr)
                                       .blocks.front());
                }
                break;
            case 4:
                if (location) {
                    index.Demote(pool, key, random() % 3, /*write_back_holds=*/0);
                }
                break;
            case 5:
                if (location) {
                    index.Evict(pool, *location);
                }
                break;
            case 6:  // a compaction moves it onto a fresh block
                if (location && has_room) {
                    index.Relocate(pool, *location, pool.AcquireBlock(kGroupId));
                }
                break;
            default:
                if (!pins.empty() && random() % 2 == 0) {
                    pins.erase(pins.begin() + static_cast<std::ptrdiff_t>(random() % pins.size()));
                } else if (!private_blocks.empty() && random() % 2 == 0) {
                    private_blocks.pop_back();
                } else if (has_room) {
                    private_blocks.push_back(pool.AcquireBlock(kGroupId));
                }
                break;
        }
        std::vector<PrefixCacheIndex::ParentEntries> expected(kParents + 1);
        index.ForEachEntry(pool, [&](const CacheKey&, const PrefixCacheIndex::CachedBlockSnapshot& entry) {
            PrefixCacheIndex::ParentEntries& parent = expected[static_cast<std::size_t>(entry.location.lcm_block_id)];
            const std::uint64_t epoch = entry.metadata.eviction.last_access_epoch;
            if (parent.count++ == 0 || epoch > parent.newest_access_epoch) {
                parent.newest_access_epoch = epoch;
                parent.count_at_newest = 1;
            } else if (epoch == parent.newest_access_epoch) {
                ++parent.count_at_newest;
            }
        });
        const std::span<const PrefixCacheIndex::ParentEntries> tracked = index.EntriesByParent(pool);
        REQUIRE(tracked.size() == expected.size());
        for (std::size_t id = 1; id < expected.size(); ++id) {
            {
                INFO(iteration << " parent " << id);
                REQUIRE(tracked[id].count == expected[id].count);
            }
            if (expected[id].count > 0) {
                {
                    INFO(iteration << " parent " << id);
                    REQUIRE(tracked[id].newest_access_epoch == expected[id].newest_access_epoch);
                }
                {
                    INFO(iteration << " parent " << id);
                    REQUIRE(tracked[id].count_at_newest == expected[id].count_at_newest);
                }
            }
        }
        // Periodically drain NextParentEpoch (exercising lazy pin and
        // unpublished-occupant suspension + resumption) and verify exact
        // parity with a brute-force scan over all fully-cached unpinned parents.
        if (iteration % 7 == 0) {
            std::vector<std::pair<std::uint64_t, std::int32_t>> expected_emptiable;
            for (std::int32_t id = 1; id <= kParents; ++id) {
                const std::int32_t occupied = pool.OccupiedCount(id);
                if (occupied <= 0 || expected[static_cast<std::size_t>(id)].count != occupied) {
                    continue;
                }
                if (index.ParentIsFullyEvictable(pool, id, kPacking)) {
                    expected_emptiable.emplace_back(expected[static_cast<std::size_t>(id)].newest_access_epoch, id);
                }
            }
            std::ranges::sort(expected_emptiable);

            std::vector<std::pair<std::uint64_t, std::int32_t>> observed_emptiable;
            PrefixCacheIndex::ParentEvictionCursor cursor = index.MakeParentEvictionCursor(pool);
            std::vector<PrefixCacheIndex::EvictionCandidate> candidates;
            std::vector<PrefixCacheIndex::ParentCandidateSlice> slices;
            std::vector<std::pair<std::uint32_t, CacheBlockLocation>> discovered_pins;
            while (const auto epoch = index.NextParentEpoch(pool, cursor, std::numeric_limits<std::uint64_t>::max(),
                                                            candidates, slices, discovered_pins)) {
                for (const auto& slice : slices) {
                    REQUIRE(slice.count > 0u);
                    observed_emptiable.emplace_back(*epoch, candidates[slice.first].location.lcm_block_id);
                }
                candidates.clear();
                slices.clear();
            }
            std::ranges::sort(observed_emptiable);
            {
                INFO("iteration " << iteration);
                REQUIRE(observed_emptiable == expected_emptiable);
            }
        }
    }
    pins.clear();
    private_blocks.clear();
}

TEST_CASE("PrefixCacheIndexParentEntriesTest.PackedParentSuspensionHandlesPinRelocateInvalidateAndPrivateRelease") {
    constexpr std::uint32_t kGroupId = 0;
    constexpr std::int32_t kPacking = 4;
    BlockPool pool(/*num_lcm_blocks=*/3, {kPacking});
    PrefixCacheIndex index(kGroupId);
    index.TrackParentEntries(pool);

    const auto collect_parents = [&] {
        std::vector<std::pair<std::uint64_t, std::int32_t>> out;
        PrefixCacheIndex::ParentEvictionCursor cursor = index.MakeParentEvictionCursor(pool);
        std::vector<PrefixCacheIndex::EvictionCandidate> candidates;
        std::vector<PrefixCacheIndex::ParentCandidateSlice> slices;
        std::vector<std::pair<std::uint32_t, CacheBlockLocation>> pins;
        while (const auto epoch = index.NextParentEpoch(pool, cursor, std::numeric_limits<std::uint64_t>::max(),
                                                        candidates, slices, pins)) {
            for (const auto& slice : slices) {
                out.emplace_back(*epoch, candidates[slice.first].location.lcm_block_id);
            }
            candidates.clear();
            slices.clear();
        }
        return out;
    };

    // 1) Parent 1 holds a pinned entry at slot 0 and unpinned entry at slot 1.
    CacheBlockRef b0 = pool.AcquireBlock(kGroupId);
    CacheBlockRef b1 = pool.AcquireBlock(kGroupId);
    REQUIRE(b0->Location().lcm_block_id == 1);
    REQUIRE(b1->Location().lcm_block_id == 1);
    const CacheKey k0{.group_id = kGroupId, .content_hash = ContentHash{"k0"}};
    const CacheKey k1{.group_id = kGroupId, .content_hash = ContentHash{"k1"}};
    index.Register(pool, b0, k0, /*access_epoch=*/10, 0, CacheBoundaryKind::kChunk, nullptr, nullptr);
    index.Register(pool, b1, k1, /*access_epoch=*/20, 1, CacheBoundaryKind::kChunk, nullptr, nullptr);
    b1.reset();  // slot 1 unpinned; slot 0 stays pinned via b0.

    // First scan discovers pin on slot 0 and suspends parent 1.
    CHECK(collect_parents().empty());
    // While suspended, parent 1 is absent from parent_eviction_order so PeekParentEpoch is nullopt.
    CHECK_FALSE(index.PeekParentEpoch(index.MakeParentEvictionCursor(pool)).has_value());

    // Touch slot 0 to a newer epoch while parent 1 is suspended; epoch update must carry over on resume.
    index.Register(pool, b0, k0, /*access_epoch=*/50, 0, CacheBoundaryKind::kChunk, nullptr, nullptr);
    CHECK_FALSE(index.PeekParentEpoch(index.MakeParentEvictionCursor(pool)).has_value());

    // Relocate watched slot 0 to slot 2 inside the SAME parent 1 -> must resume parent 1 without dangling observer.
    CacheBlockRef b2 = pool.AcquireBlock(kGroupId);
    REQUIRE(b2->Location() == (CacheBlockLocation{1, 2}));
    index.Relocate(pool, {1, 0}, b2);
    b0.reset();  // Releases old slot 0 without touching parent 1's resumed state.
    // Still pinned by b2, so scan suspends parent 1 on pinned_slot == 2.
    CHECK(collect_parents().empty());
    CHECK_FALSE(index.PeekParentEpoch(index.MakeParentEvictionCursor(pool)).has_value());

    // Drop b2 -> CacheBlockUniqueObserver restores parent 1 at updated epoch 50.
    b2.reset();
    CHECK(collect_parents() == (std::vector<std::pair<std::uint64_t, std::int32_t>>{{50, 1}}));

    // 2) Add an unpublished private block into parent 1 -> scan suspends parent 1 waiting for release/register.
    CacheBlockRef priv = pool.AcquireBlock(kGroupId);
    REQUIRE(priv->Location().lcm_block_id == 1);
    CHECK(collect_parents().empty());
    CHECK_FALSE(index.PeekParentEpoch(index.MakeParentEvictionCursor(pool)).has_value());

    // Publishing `priv` as a fresh entry at epoch 60 completes parent 1 -> resumes parent 1!
    const CacheKey k2{.group_id = kGroupId, .content_hash = ContentHash{"k2"}};
    index.Register(pool, priv, k2, /*access_epoch=*/60, 2, CacheBoundaryKind::kChunk, nullptr, nullptr);
    priv.reset();
    CHECK(collect_parents() == (std::vector<std::pair<std::uint64_t, std::int32_t>>{{60, 1}}));

    // 3) Evict one cached entry so parent 1 has 2 free slots, acquire two unpublished private
    //    blocks, suspend parent 1, and verify only releasing the last private block resumes it.
    REQUIRE(index.Evict(pool, {1, 1}).has_value());
    CacheBlockRef priv2 = pool.AcquireBlock(kGroupId);
    CacheBlockRef priv3 = pool.AcquireBlock(kGroupId);
    REQUIRE(priv2->Location().lcm_block_id == 1);
    REQUIRE(priv3->Location().lcm_block_id == 1);
    CHECK(collect_parents().empty());
    CHECK_FALSE(index.PeekParentEpoch(index.MakeParentEvictionCursor(pool)).has_value());
    priv2.reset();  // One private occupant still remains -> stays suspended without spurious wake.
    CHECK_FALSE(index.PeekParentEpoch(index.MakeParentEvictionCursor(pool)).has_value());
    priv3.reset();  // Last private occupant leaves (remaining_occupied == parent.count) -> resumes!
    CHECK(collect_parents() == (std::vector<std::pair<std::uint64_t, std::int32_t>>{{60, 1}}));

    // 4) Suspend parent 1 on a pin, then Invalidate() the tier -> must leave parent_eviction_order empty with no
    // dangling refs.
    CacheBlockRef pin = index.Find(pool, k2);
    REQUIRE(pin);
    CHECK(collect_parents().empty());
    index.Invalidate(pool);
    CHECK_FALSE(index.PeekParentEpoch(index.MakeParentEvictionCursor(pool)).has_value());
    pin.reset();
    CHECK(pool.NumEmptyLcmBlocks() == 3);
}

TEST_CASE("PrefixCacheIndexParentEntriesTest.PackedParentInvalidatingWatchedSlotResumesAndClearsObserver") {
    constexpr std::uint32_t kGroupId = 0;
    constexpr std::int32_t kPacking = 4;
    BlockPool pool(/*num_lcm_blocks=*/2, {kPacking});
    PrefixCacheIndex index(kGroupId);
    index.TrackParentEntries(pool);

    const auto collect_parents = [&] {
        std::vector<std::pair<std::uint64_t, std::int32_t>> out;
        PrefixCacheIndex::ParentEvictionCursor cursor = index.MakeParentEvictionCursor(pool);
        std::vector<PrefixCacheIndex::EvictionCandidate> candidates;
        std::vector<PrefixCacheIndex::ParentCandidateSlice> slices;
        std::vector<std::pair<std::uint32_t, CacheBlockLocation>> pins;
        while (const auto epoch = index.NextParentEpoch(pool, cursor, std::numeric_limits<std::uint64_t>::max(),
                                                        candidates, slices, pins)) {
            for (const auto& slice : slices) {
                out.emplace_back(*epoch, candidates[slice.first].location.lcm_block_id);
            }
            candidates.clear();
            slices.clear();
        }
        return out;
    };

    // Case 1: Extra copy keeps b0's refcount above 1 across Invalidate(k0) so
    // finishRelease does not fire pin_observer and resuming parent 1 depends on
    // uncountInParent calling ParentEvictionOrder::OnSlotRemoved.
    CacheBlockRef b0 = pool.AcquireBlock(kGroupId);
    CacheBlockRef b0_extra = b0;
    CacheBlockRef b1 = pool.AcquireBlock(kGroupId);
    CacheBlockRef b2 = pool.AcquireBlock(kGroupId);
    REQUIRE(b0->Location() == (CacheBlockLocation{1, 0}));
    REQUIRE(b1->Location() == (CacheBlockLocation{1, 1}));
    REQUIRE(b2->Location() == (CacheBlockLocation{1, 2}));
    const CacheKey k0{.group_id = kGroupId, .content_hash = ContentHash{"watched-k0"}};
    const CacheKey k1{.group_id = kGroupId, .content_hash = ContentHash{"sibling-k1"}};
    const CacheKey k2{.group_id = kGroupId, .content_hash = ContentHash{"sibling-k2"}};
    index.Register(pool, b0, k0, /*access_epoch=*/30, 0, CacheBoundaryKind::kChunk, nullptr, nullptr);
    index.Register(pool, b1, k1, /*access_epoch=*/20, 1, CacheBoundaryKind::kChunk, nullptr, nullptr);
    index.Register(pool, b2, k2, /*access_epoch=*/10, 2, CacheBoundaryKind::kChunk, nullptr, nullptr);
    b1.reset();
    b2.reset();

    CHECK(collect_parents().empty());
    CHECK_FALSE(index.PeekParentEpoch(index.MakeParentEvictionCursor(pool)).has_value());

    REQUIRE(index.Invalidate(pool, k1));
    CHECK_FALSE(index.PeekParentEpoch(index.MakeParentEvictionCursor(pool)).has_value());

    REQUIRE(index.Invalidate(pool, k0));
    CHECK(index.PeekParentEpoch(index.MakeParentEvictionCursor(pool)) == std::optional<std::uint64_t>{10});

    // Re-suspend on unpublished occupant; dropping b0_extra (refcount 2 -> 1)
    // must keep parent 1 suspended until b0 is also released.
    CHECK(collect_parents().empty());
    CHECK_FALSE(index.PeekParentEpoch(index.MakeParentEvictionCursor(pool)).has_value());
    b0_extra.reset();
    CHECK_FALSE(index.PeekParentEpoch(index.MakeParentEvictionCursor(pool)).has_value());
    CHECK(collect_parents().empty());
    b0.reset();
    CHECK(collect_parents() == (std::vector<std::pair<std::uint64_t, std::int32_t>>{{10, 1}}));

    REQUIRE(index.Evict(pool, {1, 2}).has_value());
    REQUIRE(pool.NumEmptyLcmBlocks() == 2);

    // Case 2: Same refcount > 1 check without an intermediate scan.
    CacheBlockRef c0 = pool.AcquireBlock(kGroupId);
    CacheBlockRef c0_extra = c0;
    CacheBlockRef c1 = pool.AcquireBlock(kGroupId);
    const std::int32_t parent_id = c0->Location().lcm_block_id;
    REQUIRE(c1->Location().lcm_block_id == parent_id);
    const CacheKey m0{.group_id = kGroupId, .content_hash = ContentHash{"watched-m0"}};
    const CacheKey m1{.group_id = kGroupId, .content_hash = ContentHash{"sibling-m1"}};
    index.Register(pool, c0, m0, /*access_epoch=*/40, 0, CacheBoundaryKind::kChunk, nullptr, nullptr);
    index.Register(pool, c1, m1, /*access_epoch=*/15, 1, CacheBoundaryKind::kChunk, nullptr, nullptr);
    c1.reset();

    CHECK(collect_parents().empty());
    CHECK_FALSE(index.PeekParentEpoch(index.MakeParentEvictionCursor(pool)).has_value());

    REQUIRE(index.Invalidate(pool, m0));
    CHECK(index.PeekParentEpoch(index.MakeParentEvictionCursor(pool)) == std::optional<std::uint64_t>{15});
    c0_extra.reset();
    c0.reset();
    CHECK(collect_parents() == (std::vector<std::pair<std::uint64_t, std::int32_t>>{{15, parent_id}}));
}

TEST_CASE("PrefixCacheIndexParentEntriesTest.PackedIndexDestructionWithSuspendedPinnedParentIsClean") {
    BlockPool pool(/*num_lcm_blocks=*/2, {4});
    CacheBlockRef outliving_pin;
    {
        PrefixCacheIndex index(0);
        index.TrackParentEntries(pool);
        outliving_pin = pool.AcquireBlock(0);
        index.Register(pool, outliving_pin, CacheKey{.group_id = 0, .content_hash = ContentHash{"stay"}}, 1, 0,
                       CacheBoundaryKind::kChunk, nullptr, nullptr);
        PrefixCacheIndex::ParentEvictionCursor cursor = index.MakeParentEvictionCursor(pool);
        std::vector<PrefixCacheIndex::EvictionCandidate> candidates;
        std::vector<PrefixCacheIndex::ParentCandidateSlice> slices;
        std::vector<std::pair<std::uint32_t, CacheBlockLocation>> pins;
        CHECK_FALSE(index.NextParentEpoch(pool, cursor, 100, candidates, slices, pins).has_value());
        CHECK(pins.size() == 1u);
    }
    // Destroying outliving_pin after index death must not touch freed observer or pool hook.
    outliving_pin.reset();
    CHECK(pool.NumEmptyLcmBlocks() == 2);
}

TEST_CASE("PrefixCacheIndexTest.DestructionWithOutlivingRefsUnbindsPinnedCountersCleanly") {
    BlockPool device(2, {1});
    BlockPool host(2, {1});
    BoundaryTree tree(BoundaryTree::Config{.prefix_granularity = 8,
                                           .closed_blocks_per_page = 1,
                                           .num_state_groups = 0,
                                           .has_prefix_closed_groups = true,
                                           .has_host_tier = true,
                                           .has_disk_tier = false,
                                           .queue_dead_candidates = true,
                                           .checkpoint_retention_enabled = false},
                      /*checkpoints=*/nullptr);
    const CacheKey key{.group_id = 0, .content_hash = ContentHash{"outlive"}, .page_offset = 0};
    CacheBlockRef outliving_host;
    CacheBlockRef outliving_device;
    {
        PrefixCacheIndex index(0);
        index.TrackBoundaries(tree, device, &host, /*disk_pool=*/nullptr, /*state=*/false, /*closed=*/true);
        outliving_device = device.AcquireBlock(0);
        outliving_host = host.AcquireBlock(0);
        index.Register(device, outliving_device, key, /*access_epoch=*/1, /*logical_block_index=*/0,
                       CacheBoundaryKind::kChunk, /*newly_cached=*/nullptr, /*session=*/nullptr);
        index.Register(host, outliving_host, key, /*access_epoch=*/1, /*logical_block_index=*/0,
                       CacheBoundaryKind::kChunk, /*newly_cached=*/nullptr, /*session=*/nullptr);
        REQUIRE(index.NumPinnedEntries(device) == 1);
        REQUIRE(index.NumPinnedEntries(host) == 1);
        const auto* node = tree.Find(key.content_hash);
        REQUIRE(node != nullptr);
        CHECK(node->PinnedHostEntries() == 1);
    }
    CHECK(tree.Find(key.content_hash) == nullptr);
    outliving_host.reset();
    outliving_device.reset();
    CHECK(host.NumEmptyLcmBlocks() == 2);
    CHECK(device.NumEmptyLcmBlocks() == 2);
}

}  // namespace tokenspeed::test
