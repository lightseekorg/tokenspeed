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
    EXPECT_TRUE(block);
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

TEST(PrefixCacheIndexEvictionOrderTest, DeliversTheOldestAccessEpochFirst) {
    BlockPool pool(3, {1});
    PrefixCacheIndex index(kGroupId);
    const CacheBlockLocation newest = Cache(index, pool, "newest", /*access_epoch=*/30);
    const CacheBlockLocation oldest = Cache(index, pool, "oldest", /*access_epoch=*/10);
    const CacheBlockLocation middle = Cache(index, pool, "middle", /*access_epoch=*/20);

    EXPECT_EQ(DrainEvictionOrder(index, pool), (std::vector<CacheBlockLocation>{oldest, middle, newest}));
}

TEST(PrefixCacheIndexInspectionTest, ReportsCurrentOwnershipWithoutPinningOrTouchingTheEntry) {
    BlockPool pool(2, {1});
    PrefixCacheIndex index(kGroupId);
    const CacheBlockLocation location = Cache(index, pool, "entry", /*access_epoch=*/10);
    const CacheKey key = KeyOf("entry");
    const auto initial = index.Inspect(pool, key);
    ASSERT_TRUE(initial);
    EXPECT_EQ(initial->location, location);
    EXPECT_EQ(initial->metadata.eviction.last_access_epoch, 10);
    EXPECT_FALSE(initial->metadata.eviction.was_acquired);
    EXPECT_FALSE(initial->pinned);

    auto holder = index.Find(pool, key);
    ASSERT_TRUE(holder);
    EXPECT_EQ(holder.use_count(), 2);
    ASSERT_TRUE(index.Inspect(pool, key));
    EXPECT_TRUE(index.Inspect(pool, key)->pinned);
    EXPECT_EQ(holder.use_count(), 2);
    index.Register(pool, holder, key, /*access_epoch=*/30, /*logical_block_index=*/-1, CacheBoundaryKind::kChunk,
                   /*newly_cached=*/nullptr, /*session=*/nullptr);
    EXPECT_EQ(index.Inspect(pool, key)->metadata.eviction.last_access_epoch, 30);
    holder = {};
    EXPECT_FALSE(index.Inspect(pool, key)->pinned);

    // Keeping a snapshot alive must not prevent actual eviction.
    EXPECT_EQ(index.Evict(pool, location), key);
    EXPECT_FALSE(index.Inspect(pool, key));
}

TEST(PrefixCacheIndexInspectionTest, KeepsPoolsSeparateAndDoesNotClaimMissingKeys) {
    BlockPool device(1, {1});
    BlockPool host(1, {1});
    PrefixCacheIndex index(kGroupId);
    const auto location = Cache(index, device, "entry", /*access_epoch=*/7);
    ASSERT_TRUE(index.Inspect(device, KeyOf("entry")));
    EXPECT_EQ(index.Inspect(device, KeyOf("entry"))->location, location);
    EXPECT_FALSE(index.Inspect(host, KeyOf("entry")));
    EXPECT_FALSE(index.Inspect(device, KeyOf("absent")));
}

TEST(PrefixCacheIndexInspectionTest, EvictionKeepsItsKeyAndMetadataAfterTheEntryIsGone) {
    BlockPool pool(1, {1});
    PrefixCacheIndex index(0);
    const auto key = KeyOf(std::string(64, 'a'));
    const auto location = Cache(index, pool, key.content_hash.ToString(), 17);
    {
        // A handle dropped without Evict, as when recording the eviction
        // throws, leaves the entry.
        const PrefixCacheIndex::EvictableEntry abandoned = index.FindEvictable(pool, location);
        ASSERT_TRUE(abandoned);
        EXPECT_EQ(abandoned.key(), key);
    }
    EXPECT_TRUE(index.Contains(pool, key));
    EXPECT_EQ(pool.NumEmptyLcmBlocks(), 0);
    PrefixCacheIndex::EvictableEntry evictable = index.FindEvictable(pool, location);
    ASSERT_TRUE(evictable);
    const PrefixCacheIndex::CachedBlockMetadata recorded = evictable.metadata();
    const CacheKey removed = index.Evict(std::move(evictable));
    // NOLINTNEXTLINE(bugprone-use-after-move): checks the moved-from state
    EXPECT_FALSE(evictable);
    EXPECT_EQ(removed, key);
    EXPECT_EQ(recorded.eviction.last_access_epoch, 17);
    EXPECT_EQ(pool.NumEmptyLcmBlocks(), 1);
    EXPECT_FALSE(index.Contains(pool, location));
    const auto replacement = Cache(index, pool, "replacement", 18);
    EXPECT_EQ(replacement, location);
    EXPECT_EQ(removed, key);
    EXPECT_EQ(index.KeyOf(pool, replacement), KeyOf("replacement"));
}

// Evict refuses a handle by aborting, not throwing: its caller may have
// recorded the eviction already.
void ExpectEvictAborts(PrefixCacheIndex& index, PrefixCacheIndex::EvictableEntry& handle, const char* message) {
    EXPECT_DEATH(
        {
            // The default logger writes to stdout; the death test reads stderr.
            spdlog::set_default_logger(spdlog::stderr_logger_mt("fatal-check-test"));
            (void)index.Evict(std::move(handle));
        },
        message);
}

// An eviction handle finds only an entry the index alone owns, and refuses
// to act for one whose tier or block changed since it was found: an entry
// joined or left, the block got another owner, or it was evicted already.
TEST(PrefixCacheIndexInspectionTest, AnEvictionHandleRefusesAnEntryItCanNoLongerVouchFor) {
    BlockPool pool(4, {1});
    PrefixCacheIndex index(kGroupId);
    const auto first = Cache(index, pool, "first", 1);
    const auto second = Cache(index, pool, "second", 1);
    EXPECT_FALSE(index.FindEvictable(pool, CacheBlockLocation{.lcm_block_id = 4, .slot_index = 0}));
    BlockPool other_pool(1, {1});
    EXPECT_FALSE(index.FindEvictable(other_pool, first));
    {
        const CacheBlockRef holder = index.Find(pool, KeyOf("first"));
        EXPECT_FALSE(index.FindEvictable(pool, first));
    }

    PrefixCacheIndex::EvictableEntry joined = index.FindEvictable(pool, first);
    ASSERT_TRUE(joined);
    Cache(index, pool, "third", 1);
    EXPECT_THROW(joined.key(), std::runtime_error);
    ExpectEvictAborts(index, joined, "an eviction handle outlived a change to its tier");

    PrefixCacheIndex::EvictableEntry left = index.FindEvictable(pool, first);
    ASSERT_TRUE(left);
    ASSERT_EQ(index.Evict(pool, second), KeyOf("second"));
    EXPECT_THROW(left.metadata(), std::runtime_error);

    PrefixCacheIndex::EvictableEntry pinned = index.FindEvictable(pool, first);
    ASSERT_TRUE(pinned);
    const CacheBlockRef holder = index.Find(pool, KeyOf("first"));
    ExpectEvictAborts(index, pinned, "an evictable entry stays unpinned until it is evicted");
    EXPECT_TRUE(index.Contains(pool, KeyOf("first")));

    BlockPool spare(1, {1});
    PrefixCacheIndex fresh(kGroupId);
    PrefixCacheIndex::EvictableEntry once = fresh.FindEvictable(spare, Cache(fresh, spare, "once", 1));
    EXPECT_EQ(fresh.Evict(std::move(once)), KeyOf("once"));
    // NOLINTNEXTLINE(bugprone-use-after-move): checks the moved-from state
    EXPECT_FALSE(once);
    EXPECT_THROW(once.key(), std::runtime_error);
    ExpectEvictAborts(fresh, once, "an empty eviction handle has no entry");
    EXPECT_EQ(fresh.NumEntries(spare), 0);
}

// Relocate changes the tier as joining or leaving does: a handle found
// before it, whether for the moved entry or another one, no longer vouches
// for its entry, even once the moved entry is unpinned again.
TEST(PrefixCacheIndexInspectionTest, AnEvictionHandleRefusesAnEntryAfterARelocation) {
    BlockPool pool(4, {1});
    PrefixCacheIndex index(kGroupId);
    const auto moved = Cache(index, pool, "moved", 1);
    const auto other = Cache(index, pool, "other", 2);
    PrefixCacheIndex::EvictableEntry moved_handle = index.FindEvictable(pool, moved);
    PrefixCacheIndex::EvictableEntry other_handle = index.FindEvictable(pool, other);
    ASSERT_TRUE(moved_handle);
    ASSERT_TRUE(other_handle);
    CacheBlockRef copy = pool.AcquireBlock(kGroupId);
    const CacheBlockLocation to = copy->Location();
    index.Relocate(pool, moved, copy);
    copy.reset();
    ASSERT_TRUE(index.FindEvictable(pool, to)) << "the moved entry is the index's alone again";

    EXPECT_THROW(moved_handle.key(), std::runtime_error);
    ExpectEvictAborts(index, moved_handle, "an eviction handle outlived a change to its tier");
    EXPECT_THROW(other_handle.metadata(), std::runtime_error);
    ExpectEvictAborts(index, other_handle, "an eviction handle outlived a change to its tier");
    EXPECT_EQ(index.KeyOf(pool, to), KeyOf("moved"));
    EXPECT_EQ(index.KeyOf(pool, other), KeyOf("other"));
}

// The handle shows the boundary-tree node the entry holds, still counting
// the entry: here two groups' entries under one hash, then the last of them,
// which takes the node along. An index never bound to a tree shows none.
TEST(PrefixCacheIndexInspectionTest, EvictionShowsTheTreeNodeStillCountingTheEntry) {
    BlockPool pool(2, {1, 1});
    BoundaryTree tree(BoundaryTree::Config{.prefix_granularity = 8,
                                           .closed_blocks_per_page = 2,
                                           .num_state_groups = 0,
                                           .has_prefix_closed_groups = true,
                                           .has_host_tier = false,
                                           .has_disk_tier = false,
                                           .queue_dead_candidates = false},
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
    ASSERT_NE(tree.Find(ContentHash{"page"}), nullptr);
    ASSERT_EQ(tree.Find(ContentHash{"page"})->Entries(BoundaryTree::kDevice), 2);

    for (std::uint32_t group = 0; group < 2; ++group) {
        PrefixCacheIndex::EvictableEntry evictable = indexes[group].FindEvictable(pool, locations[group]);
        ASSERT_TRUE(evictable) << "group " << group;
        const BoundaryTree::Node* node = evictable.boundary_node();
        ASSERT_NE(node, nullptr) << "group " << group;
        EXPECT_EQ(node, tree.Find(evictable.key().content_hash)) << "group " << group;
        EXPECT_EQ(node->Entries(BoundaryTree::kDevice), 2 - static_cast<std::int32_t>(group)) << "group " << group;
        indexes[group].Evict(std::move(evictable));
    }
    EXPECT_EQ(tree.Find(ContentHash{"page"}), nullptr);

    BlockPool unbound_pool(1, {1});
    PrefixCacheIndex unbound(kGroupId);
    const CacheBlockLocation location = Cache(unbound, unbound_pool, "page", /*access_epoch=*/1);
    PrefixCacheIndex::EvictableEntry evictable = unbound.FindEvictable(unbound_pool, location);
    ASSERT_TRUE(evictable);
    EXPECT_EQ(evictable.boundary_node(), nullptr);
    EXPECT_EQ(unbound.Evict(std::move(evictable)), KeyOf("page"));
}

TEST(PrefixCacheIndexInspectionTest, PackedLocationsAcrossSegmentsSurviveEvictionAndReuse) {
    BlockPool pool(600, {2});
    PrefixCacheIndex index(0);
    std::vector<CacheBlockLocation> locations;
    for (int i = 0; i < 1200; ++i) locations.push_back(Cache(index, pool, std::to_string(i), 1));
    for (int i = 0; i < 1200; i += 2) {
        EXPECT_EQ(index.Evict(pool, locations[i]), KeyOf(std::to_string(i)));
        EXPECT_FALSE(index.Contains(pool, locations[i]));
        EXPECT_EQ(index.KeyOf(pool, locations[i + 1]), KeyOf(std::to_string(i + 1)));
    }
    for (int i = 0; i < 600; ++i) {
        const auto location = Cache(index, pool, "new-" + std::to_string(i), 2);
        EXPECT_EQ(index.KeyOf(pool, location), KeyOf("new-" + std::to_string(i)));
    }
    EXPECT_EQ(index.NumEntries(pool), 1200);
}

TEST(SegmentedLocationIndex, SparseLargeLocationsAndEmptySegmentsCanBeReused) {
    SegmentedLocationIndex<int*> index(/*packing=*/64, /*parents=*/10000000, /*empty=*/nullptr, /*first_parent=*/1);
    int first = 1, last = 2;
    const CacheBlockLocation low{1, 0}, high{9000000, 63};
    index.Set(low, &first);
    index.Set(high, &last);
    EXPECT_EQ(index.Find(low), &first);
    EXPECT_EQ(index.Find(high), &last);
    EXPECT_EQ(index.Find({0, 0}), nullptr);
    EXPECT_EQ(index.Find({9000000, 64}), nullptr);
    EXPECT_EQ(index.Find({10000001, 0}), nullptr);
    index.Erase(high);
    EXPECT_EQ(index.Find(high), nullptr);
    EXPECT_EQ(index.Find(low), &first);
    index.Set(high, &first);
    EXPECT_EQ(index.Find(high), &first);
}

TEST(ContentHash, PreservesOpaqueBytesAndEmptyIdentity) {
    const std::vector<std::string> text{"",      std::string(64, '0'),   std::string(64, 'a'), std::string(64, 'A'),
                                        "entry", std::string("a\0b", 3), std::string(63, 'f'), std::string(64, 'x')};
    std::vector<ContentHash> hashes;
    for (const auto& value : text) {
        ContentHash hash(value);
        EXPECT_EQ(hash.ToString(), value);
        EXPECT_EQ(hash.empty(), value.empty());
        hashes.push_back(std::move(hash));
    }
    EXPECT_NE(hashes[0], hashes[1]);
    EXPECT_NE(hashes[2], hashes[3]);
    for (std::size_t i = 0; i < hashes.size(); ++i) {
        for (std::size_t j = i + 1; j < hashes.size(); ++j) EXPECT_NE(hashes[i], hashes[j]) << i << " " << j;
    }
    EXPECT_EQ(ContentHash(ContentHash::Digest{}), ContentHash(std::string(64, '0')));
}

TEST(ContentHash, CanonicalTextIsTheDigestFromEveryConstructor) {
    std::mt19937 random(41);
    for (int trial = 0; trial < 32; ++trial) {
        ContentHash::Digest digest;
        for (auto& byte : digest) byte = static_cast<std::uint8_t>(random());
        const ContentHash expected(digest);
        const std::string text = expected.ToString();
        ASSERT_EQ(text.size(), 64u);
        EXPECT_TRUE(std::ranges::all_of(text, [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); }));
        // Characters in an array, as a string literal holds them.
        char characters[65];
        std::memcpy(characters, text.c_str(), sizeof(characters));
        for (const ContentHash& hash : {ContentHash(text), ContentHash(std::string(text)), ContentHash(characters),
                                        ContentHash(std::string_view(text))}) {
            EXPECT_EQ(hash, expected);
            EXPECT_EQ(hash.Hash(), expected.Hash());
            EXPECT_EQ(hash.ToString(), text);
            EXPECT_FALSE(hash.empty());
        }
    }
}

TEST(ContentHash, OpaqueKeysKeepTheirBytesAndEquality) {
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
            EXPECT_EQ(hash.ToString(), text);
            EXPECT_EQ(hash, ContentHash(text));
            EXPECT_NE(hash, ContentHash(canonical));
            EXPECT_EQ(hash.empty(), text.empty());
        }
    }
    EXPECT_NE(ContentHash(uppercase), ContentHash(canonical)) << "uppercase text is not the digest";
}

TEST(ContentHash, OneChangedCharacterStaysCanonicalExactlyForLowercaseDigits) {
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
                EXPECT_EQ(hash.ToString(), text) << position << " " << value;
                EXPECT_NE(hash, ContentHash(digest)) << position << " " << value;
                if (value >= 'A' && value <= 'F') {
                    EXPECT_NE(hash, ContentHash(with_nibble(static_cast<int>(value - 'A' + 10))))
                        << position << " " << value;
                }
                continue;
            }
            const auto changed = with_nibble(nibble);
            EXPECT_EQ(hash, ContentHash(changed)) << position << " " << value;
            EXPECT_EQ(hash.Hash(), ContentHash(changed).Hash());
        }
    }
}

TEST(ContentHash, EveryNoncanonicalByteRemainsOpaqueAtEveryPosition) {
    const std::string canonical(64, 'a');
    for (std::size_t position = 0; position < canonical.size(); ++position) {
        for (unsigned byte = 0; byte < 256; ++byte) {
            auto text = canonical;
            text[position] = static_cast<char>(byte);
            EXPECT_EQ(ContentHash(text).ToString(), text);
        }
    }
}

// Indexes the handle of an object that already exists under the object's
// key; false, leaving the index unchanged, when the key is indexed already.
template <typename Index, typename Key, typename Handle>
bool IndexHandle(Index& index, const Key& key, Handle handle) {
    return index.FindOrInsert(key, [handle] { return handle; }).second;
}

TEST(FlatPointerIndex, CollidingKeysSurviveGrowthWrappedClustersAndChurn) {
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
        ASSERT_TRUE(IndexHandle(index, entries[i].key, &entries[i]));
        expected.emplace(i, &entries[i]);
    }
    std::mt19937 random(8731);
    for (int step = 0; step < 4096; ++step) {
        const int key = random() % entries.size();
        if (random() % 2) {
            EXPECT_EQ(IndexHandle(index, key, &entries[key]), expected.emplace(key, &entries[key]).second);
        } else {
            const auto found = expected.find(key);
            const Entry* removed = found == expected.end() ? nullptr : found->second;
            EXPECT_EQ(index.ExtractObject(key, entries[key]), removed);
            expected.erase(key);
        }
        EXPECT_EQ(index.size(), expected.size());
        if (step % 31 == 0) {
            for (int i = 0; i < 256; ++i) {
                const auto found = expected.find(i);
                EXPECT_EQ(index.Find(i), found == expected.end() ? nullptr : found->second);
            }
        }
    }
    for (const auto& [key, entry] : expected) {
        EXPECT_EQ(index.Find(key), entry);
        EXPECT_EQ(index.ExtractObject(key, *entry), entry);
    }
    EXPECT_TRUE(index.empty());
    EXPECT_EQ(index.ExtractObject(0, entries[0]), nullptr);
    EXPECT_TRUE(IndexHandle(index, 0, &entries[0]));
    EXPECT_EQ(index.Find(0), &entries[0]);
}

// At every capacity, half the keys are homed at the last slot, a quarter at the
// one before it and a quarter at slot 3: clusters of equal and of mixed hashes
// wrap around the end of the table into the keys homed in front of it while
// the table grows.
TEST(FlatPointerIndex, ExtractObjectRemovesOnlyThatObjectAmongCollidingKeys) {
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
    EXPECT_EQ(index.ExtractObject(absent.key, absent), nullptr);
    std::map<int, const Entry*> expected;
    for (int i = 0; i < 300; ++i) {
        entries[i].key = i;
        ASSERT_TRUE(IndexHandle(index, entries[i].key, &entries[i]));
        expected.emplace(i, &entries[i]);
    }
    const auto expect_contents = [&] {
        ASSERT_EQ(index.size(), expected.size());
        for (int i = 0; i < 300; ++i) {
            const auto found = expected.find(i);
            EXPECT_EQ(index.Find(i), found == expected.end() ? nullptr : found->second) << i;
        }
    };

    // An equal key on another object names nothing; the indexed one stays.
    const Entry impostor{entries[120].key};
    EXPECT_EQ(index.ExtractObject(impostor.key, impostor), nullptr);
    expect_contents();
    // One object out of a cluster of equal hashes, taken from its middle.
    EXPECT_EQ(index.ExtractObject(entries[120].key, entries[120]), &entries[120]);
    expected.erase(120);
    expect_contents();
    EXPECT_EQ(index.ExtractObject(entries[120].key, entries[120]), nullptr);

    std::mt19937 random(5309);
    for (int step = 0; step < 6000; ++step) {
        const int key = static_cast<int>(random() % entries.size());
        const bool present = expected.contains(key);
        switch (random() % 3) {
            case 0:
                EXPECT_EQ(IndexHandle(index, key, &entries[key]), !present);
                expected.emplace(key, &entries[key]);
                break;
            case 1:
                EXPECT_EQ(index.ExtractObject(entries[key].key, entries[key]), present ? &entries[key] : nullptr);
                expected.erase(key);
                break;
            default:
                EXPECT_EQ(index.Find(key), present ? &entries[key] : nullptr);
                break;
        }
        if (step % 97 == 0) expect_contents();
    }
    expect_contents();
    for (const auto& [key, entry] : expected) EXPECT_EQ(index.ExtractObject(key, *entry), entry);
    EXPECT_TRUE(index.empty());
}

// The owning list's end() is the empty handle: every handle the index stores,
// returns or skips over compares against it as an iterator of the same list.
TEST(FlatPointerIndex, ListIteratorsUseTheListEndForAbsentKeys) {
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
    EXPECT_EQ(index.Find(3), nodes.end());
    for (int key = 0; key < 40; ++key) {
        nodes.push_back(key);
        ASSERT_TRUE(IndexHandle(index, key, std::prev(nodes.end())));
    }
    EXPECT_EQ(index.Find(40), nodes.end());
    for (auto node = nodes.begin(); node != nodes.end();) {
        if (*node % 3 == 0) {
            EXPECT_EQ(index.ExtractObject(*node, *node), node);
            node = nodes.erase(node);
        } else {
            ++node;
        }
    }
    for (int key = 0; key < 40; ++key) {
        const auto node = index.Find(key);
        if (key % 3 == 0) {
            EXPECT_EQ(node, nodes.end()) << key;
        } else {
            ASSERT_NE(node, nodes.end()) << key;
            EXPECT_EQ(*node, key);
        }
    }
}

// FindOrInsert creates an object only for an absent key. A creation that
// throws, also right after the table grew for it, leaves every handle as it
// was.
TEST(FlatPointerIndex, FindOrInsertCreatesOnlyAbsentKeysAndSurvivesAThrowingCreation) {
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
        EXPECT_TRUE(inserted);
        EXPECT_EQ(*node, key);
        const auto [again, inserted_again] = index.FindOrInsert(key, create(key));
        EXPECT_FALSE(inserted_again);
        EXPECT_EQ(again, node);
        EXPECT_THROW(index.FindOrInsert(-1 - key, []() -> List::iterator { throw std::runtime_error("no node"); }),
                     std::runtime_error);
        EXPECT_EQ(index.size(), static_cast<std::size_t>(key + 1));
        EXPECT_EQ(index.Find(-1 - key), nodes.end());
    }
    EXPECT_EQ(created, 100);
    for (auto node = nodes.begin(); node != nodes.end(); ++node) {
        EXPECT_EQ(index.Find(*node), node) << *node;
    }
}

// A non-avalanching integer hash (such as boost-style hash_combine over
// power-of-two strided page IDs) collapses low bits when masked directly, so
// FlatPointerIndex mixes it automatically unless the functor opts in with
// `struct is_avalanching {};`.
TEST(FlatPointerIndex, StridedNonAvalanchingHashSpreadsAcrossSlots) {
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
    EXPECT_LE(std::ranges::count(raw_homes, true), static_cast<std::ptrdiff_t>(kCapacity / 64));
    // With default splitmix64 mixing, 512 keys spread across well over a third
    // of the 1024 slots (expected ~402 distinct home slots).
    EXPECT_GT(std::ranges::count(mixed_homes, true), 300);

    for (const StridedKey& entry : entries) {
        ASSERT_TRUE(IndexHandle(index, entry, &entry));
    }
    for (const StridedKey& entry : entries) {
        EXPECT_EQ(index.Find(entry), &entry);
    }
    for (const StridedKey& entry : entries) {
        EXPECT_EQ(index.ExtractObject(entry, entry), &entry);
    }
    EXPECT_TRUE(index.empty());
}

TEST(PrefixCacheIndexInspectionTest, CompleteDigestIdentitySurvivesCommonLeadingBytes) {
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
        EXPECT_EQ(index.KeyOf(pool, locations[i]), KeyOf(hash));
        EXPECT_EQ(index.Evict(pool, locations[i]), KeyOf(hash));
        EXPECT_FALSE(index.Contains(pool, KeyOf(hash)));
    }
    EXPECT_EQ(pool.NumEmptyLcmBlocks(), 32);
}

TEST(PrefixCacheIndexInspectionTest, LongDigestsKeepNamespacesAndOffsetsDistinctAfterEviction) {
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
        ASSERT_TRUE(block);
        locations.push_back(block->Location());
        index.Register(pool, block, keys.back(), static_cast<std::uint64_t>(i) + 1,
                       /*logical_block_index=*/i, CacheBoundaryKind::kChunk, /*newly_cached=*/nullptr,
                       /*session=*/nullptr);
    }

    for (std::int32_t i = 0; i < count; ++i) {
        const auto entry = index.Inspect(pool, keys[i]);
        ASSERT_TRUE(entry);
        EXPECT_EQ(entry->location, locations[i]);
        EXPECT_EQ(entry->metadata.eviction.logical_block_index, i);
        CacheKey missing = keys[i];
        missing.namespace_id += 2;
        EXPECT_FALSE(index.Contains(pool, missing));
        missing = keys[i];
        missing.page_offset += 4;
        EXPECT_FALSE(index.Contains(pool, missing));
        missing = keys[i];
        auto missing_hash = missing.content_hash.ToString();
        missing_hash.front() = 'b';
        missing.content_hash = ContentHash{std::move(missing_hash)};
        EXPECT_FALSE(index.Contains(pool, missing));
    }

    std::vector<CacheBlockLocation> remaining;
    for (std::int32_t i = 0; i < count; ++i) {
        if (i % 2 == 0) {
            EXPECT_EQ(index.Evict(pool, locations[i]), keys[i]);
        } else {
            remaining.push_back(locations[i]);
        }
    }
    for (std::int32_t i = 0; i < count; ++i) {
        EXPECT_EQ(index.Contains(pool, keys[i]), i % 2 != 0);
    }
    EXPECT_EQ(DrainEvictionOrder(index, pool), remaining);
}

TEST(PrefixCacheIndexEvictionOrderTest, DeliversOneEpochPerBatchSortedByLocation) {
    BlockPool pool(4, {1});
    PrefixCacheIndex index(kGroupId);
    Cache(index, pool, "later", /*access_epoch=*/9);
    const CacheBlockLocation first = Cache(index, pool, "same-a", /*access_epoch=*/7);
    const CacheBlockLocation second = Cache(index, pool, "same-b", /*access_epoch=*/7);
    const CacheBlockLocation third = Cache(index, pool, "same-c", /*access_epoch=*/7);

    PrefixCacheIndex::EvictionCursor cursor;
    std::vector<PrefixCacheIndex::EvictionCandidate> batch;
    ASSERT_TRUE(index.NextEvictionEpoch(pool, cursor, std::numeric_limits<std::uint64_t>::max(), batch));

    ASSERT_EQ(batch.size(), 3u);
    EXPECT_EQ(batch[0].location, first);
    EXPECT_EQ(batch[1].location, second);
    EXPECT_EQ(batch[2].location, third);
    EXPECT_TRUE(std::ranges::all_of(batch, [](const PrefixCacheIndex::EvictionCandidate& candidate) {
        return candidate.metadata.last_access_epoch == 7;
    }));
}

TEST(PrefixCacheIndexEvictionOrderTest, SkipsPinnedEntriesWithoutLosingTheRest) {
    BlockPool pool(3, {1});
    PrefixCacheIndex index(kGroupId);
    const CacheBlockLocation unpinned = Cache(index, pool, "unpinned", /*access_epoch=*/20);

    CacheBlockRef pinned = pool.AcquireBlock(kGroupId);
    ASSERT_TRUE(pinned);
    index.Register(pool, pinned, KeyOf("pinned"), /*access_epoch=*/10, /*logical_block_index=*/-1,
                   CacheBoundaryKind::kChunk, /*newly_cached=*/nullptr, /*session=*/nullptr);

    EXPECT_EQ(DrainEvictionOrder(index, pool), (std::vector<CacheBlockLocation>{unpinned}));

    pinned.reset();
    EXPECT_EQ(DrainEvictionOrder(index, pool).size(), 2u);
}

TEST(PrefixCacheIndexEvictionOrderTest, EvictionCapacityBoundIncludesReleasedAndRepublishedEntries) {
    BlockPool pool(3, {1});
    BlockPool other_pool(3, {1});
    PrefixCacheIndex index(kGroupId);
    Cache(index, pool, "first", 1);
    Cache(index, pool, "second", 2);
    auto held = pool.AcquireBlock(kGroupId);
    ASSERT_TRUE(held);
    index.Register(pool, held, KeyOf("held"), 3, 0, CacheBoundaryKind::kEndpoint, nullptr, /*session=*/nullptr);
    EXPECT_EQ(index.PotentiallyEvictableEntries(other_pool), 0u);
    EXPECT_GE(index.PotentiallyEvictableEntries(pool), 2u);
    EXPECT_EQ(DrainEvictionOrder(index, pool).size(), 2u);
    EXPECT_GE(index.PotentiallyEvictableEntries(pool), 2u);

    held.reset();
    EXPECT_GE(index.PotentiallyEvictableEntries(pool), 3u);
    EXPECT_EQ(DrainEvictionOrder(index, pool).size(), 3u);
    held = index.Find(pool, KeyOf("held"));
    EXPECT_EQ(DrainEvictionOrder(index, pool).size(), 2u);
    index.Register(pool, held, KeyOf("held"), 5, 0, CacheBoundaryKind::kEndpoint, nullptr, /*session=*/nullptr);
    held.reset();
    EXPECT_GE(index.PotentiallyEvictableEntries(pool), 3u);

    for (const CacheBlockLocation location : DrainEvictionOrder(index, pool)) {
        ASSERT_TRUE(index.Evict(pool, location));
    }
    EXPECT_EQ(index.PotentiallyEvictableEntries(pool), 0u);
    EXPECT_EQ(pool.NumEmptyLcmBlocks(), 3);
}

TEST(PrefixCacheIndexEvictionOrderTest, ReleasedPinnedEntryUsesItsLatestPublishedEpoch) {
    BlockPool pool(3, {1});
    PrefixCacheIndex index(kGroupId);
    const auto middle = Cache(index, pool, "middle", 20);
    const auto last = Cache(index, pool, "last", 30);
    auto pinned = pool.AcquireBlock(kGroupId);
    const auto location = pinned->Location();
    index.Register(pool, pinned, KeyOf("pinned"), 40, 0, CacheBoundaryKind::kEndpoint, nullptr, /*session=*/nullptr);
    EXPECT_EQ(DrainEvictionOrder(index, pool), (std::vector<CacheBlockLocation>{middle, last}));
    index.Register(pool, pinned, KeyOf("pinned"), 10, 0, CacheBoundaryKind::kEndpoint, nullptr, /*session=*/nullptr);
    pinned.reset();
    EXPECT_EQ(DrainEvictionOrder(index, pool), (std::vector<CacheBlockLocation>{location, middle, last}));
    auto repinned = index.Find(pool, KeyOf("pinned"));
    EXPECT_EQ(DrainEvictionOrder(index, pool), (std::vector<CacheBlockLocation>{middle, last}));
    repinned.reset();
    EXPECT_EQ(DrainEvictionOrder(index, pool), (std::vector<CacheBlockLocation>{location, middle, last}));
}

TEST(PrefixCacheIndexEvictionOrderTest, MovingIndexKeepsReleasedEntriesEvictable) {
    BlockPool pool(2, {1});
    PrefixCacheIndex source(kGroupId);
    auto pinned = pool.AcquireBlock(kGroupId);
    const auto location = pinned->Location();
    source.Register(pool, pinned, KeyOf("pinned"), 10, 0, CacheBoundaryKind::kEndpoint, nullptr, /*session=*/nullptr);
    EXPECT_TRUE(DrainEvictionOrder(source, pool).empty());
    PrefixCacheIndex moved(std::move(source));
    PrefixCacheIndex assigned(kGroupId);
    Cache(assigned, pool, "discarded", 1);
    assigned = std::move(moved);
    pinned.reset();
    EXPECT_EQ(DrainEvictionOrder(assigned, pool), (std::vector<CacheBlockLocation>{location}));
    EXPECT_TRUE(assigned.Evict(pool, location));
    EXPECT_EQ(pool.NumEmptyLcmBlocks(), 2);
}

TEST(PrefixCacheIndexEvictionOrderTest, ExternalObserverReleaseRestoresTheRemainingCacheOwner) {
    BlockPool pool(1, {1});
    PrefixCacheIndex index(kGroupId);
    auto block = pool.AcquireBlock(kGroupId);
    const auto location = block->Location();
    index.Register(pool, block, KeyOf("shared"), 10, 0, CacheBoundaryKind::kEndpoint, nullptr, /*session=*/nullptr);
    int external_notified = 0;
    {
        CacheBlockUniqueObserver external_observer;
        external_observer.Observe(block, [](void* count) noexcept { ++*static_cast<int*>(count); }, &external_notified);
        EXPECT_TRUE(DrainEvictionOrder(index, pool).empty());
        // Dropping the external observer and reference returns ownership to the
        // index and restores its suspended eviction-order entry.
    }
    block.reset();
    EXPECT_EQ(external_notified, 0);
    EXPECT_EQ(DrainEvictionOrder(index, pool), (std::vector<CacheBlockLocation>{location}));
}

TEST(PrefixCacheIndexEvictionOrderTest, RejectsRegisteringSameBlockInSecondIndex) {
    BlockPool pool(1, {1});
    PrefixCacheIndex first(kGroupId);
    PrefixCacheIndex second(kGroupId);
    auto block = pool.AcquireBlock(kGroupId);
    first.Register(pool, block, KeyOf("exclusive"), 10, 0, CacheBoundaryKind::kEndpoint, nullptr, /*session=*/nullptr);
    EXPECT_THROW(second.Register(pool, block, KeyOf("exclusive"), 20, 0, CacheBoundaryKind::kEndpoint, nullptr,
                                 /*session=*/nullptr),
                 std::runtime_error);
    EXPECT_EQ(second.NumEntries(pool), 0);
    EXPECT_EQ(first.NumPinnedEntries(pool), 1);
    block.reset();
    EXPECT_EQ(first.NumPinnedEntries(pool), 0);
}

TEST(PrefixCacheIndexEvictionOrderTest, RepeatedOwnershipAndEpochChangesMatchFullScan) {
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
        EXPECT_EQ(DrainEvictionOrder(index, pool), expected_locations) << iteration;
    }
}

TEST(PrefixCacheIndexEvictionOrderTest, BoundedTraversalLeavesNewerEpochsForTheNextCall) {
    BlockPool pool(4, {1});
    PrefixCacheIndex index(kGroupId);
    CacheBlockRef pinned = pool.AcquireBlock(kGroupId);
    index.Register(pool, pinned, KeyOf("pinned"), 1, -1, CacheBoundaryKind::kChunk, nullptr, /*session=*/nullptr);
    const CacheBlockLocation first = Cache(index, pool, "first", 4);
    const CacheBlockLocation second = Cache(index, pool, "same-epoch", 4);
    const CacheBlockLocation later = Cache(index, pool, "later", 9);

    PrefixCacheIndex::EvictionCursor cursor;
    std::vector<PrefixCacheIndex::EvictionCandidate> batch;
    EXPECT_EQ(index.PeekEvictionEpoch(pool, cursor), 1u);
    EXPECT_EQ(index.PeekEvictionEpoch(pool, cursor), 1u);
    EXPECT_FALSE(index.NextEvictionEpoch(pool, cursor, 3, batch));
    EXPECT_TRUE(batch.empty());
    EXPECT_EQ(index.PeekEvictionEpoch(pool, cursor), 4u);
    ASSERT_TRUE(index.NextEvictionEpoch(pool, cursor, 4, batch));
    ASSERT_EQ(batch.size(), 2u);
    EXPECT_EQ(batch[0].location, first);
    EXPECT_EQ(batch[1].location, second);
    EXPECT_EQ(index.PeekEvictionEpoch(pool, cursor), 9u);
    batch.clear();
    EXPECT_FALSE(index.NextEvictionEpoch(pool, cursor, 8, batch));
    EXPECT_EQ(index.PeekEvictionEpoch(pool, cursor), 9u);
    ASSERT_TRUE(index.NextEvictionEpoch(pool, cursor, 9, batch));
    ASSERT_EQ(batch.size(), 1u);
    EXPECT_EQ(batch[0].location, later);
    EXPECT_FALSE(index.PeekEvictionEpoch(pool, cursor));
}

TEST(PrefixCacheIndexEvictionOrderTest, AZeroEpochAndAnAbsentTierAreDistinct) {
    BlockPool pool(1, {1});
    BlockPool empty_pool(1, {1});
    PrefixCacheIndex index(kGroupId);
    const CacheBlockLocation first = Cache(index, pool, "superseded", 0);
    PrefixCacheIndex::EvictionCursor cursor;
    EXPECT_EQ(index.PeekEvictionEpoch(pool, cursor), 0u);
    std::vector<PrefixCacheIndex::EvictionCandidate> batch;
    ASSERT_TRUE(index.NextEvictionEpoch(pool, cursor, 0, batch));
    ASSERT_EQ(batch.size(), 1u);
    EXPECT_EQ(batch[0].location, first);
    PrefixCacheIndex::EvictionCursor empty_cursor;
    EXPECT_FALSE(index.PeekEvictionEpoch(empty_pool, empty_cursor));
    EXPECT_FALSE(index.NextEvictionEpoch(empty_pool, empty_cursor, 0, batch));
    EXPECT_EQ(batch.size(), 1u) << "an exhausted tier does not clear prior output";
}

TEST(PrefixCacheIndexEvictionOrderTest, SkipsKnownPinnedEpochsUntilTheirOwnersReleaseThem) {
    BlockPool pool(3, {1});
    PrefixCacheIndex index(kGroupId);
    const CacheBlockLocation held = Cache(index, pool, "held", 1);
    const CacheBlockLocation other = Cache(index, pool, "other", 8);
    CacheBlockRef owner = index.Find(pool, KeyOf("held"));
    EXPECT_EQ(DrainEvictionOrder(index, pool), (std::vector<CacheBlockLocation>{other}));

    {
        PrefixCacheIndex::EvictionCursor cursor;
        EXPECT_EQ(index.PeekEvictionEpoch(pool, cursor), 8u);
        std::vector<PrefixCacheIndex::EvictionCandidate> batch;
        EXPECT_FALSE(index.NextEvictionEpoch(pool, cursor, 7, batch));
        EXPECT_TRUE(batch.empty());
        ASSERT_TRUE(index.NextEvictionEpoch(pool, cursor, 8, batch));
        ASSERT_EQ(batch.size(), 1u);
        EXPECT_EQ(batch.front().location, other);
        EXPECT_FALSE(index.PeekEvictionEpoch(pool, cursor));
    }
    index.Register(pool, owner, KeyOf("held"), 3, -1, CacheBoundaryKind::kChunk, nullptr, /*session=*/nullptr);
    owner.reset();
    PrefixCacheIndex::EvictionCursor released;
    EXPECT_EQ(index.PeekEvictionEpoch(pool, released), 3u);
    EXPECT_EQ(DrainEvictionOrder(index, pool), (std::vector<CacheBlockLocation>{held, other}));
}

TEST(PrefixCacheIndexEvictionOrderTest, AnEpochBatchRanksAMovedEntryAtItsNewLocationWithoutHoldingItsSession) {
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
    ASSERT_FALSE(pool.IsOccupied(from));

    const auto session_owners = session.use_count();
    PrefixCacheIndex::EvictionCursor cursor;
    std::vector<PrefixCacheIndex::EvictionCandidate> batch;
    ASSERT_TRUE(index.NextEvictionEpoch(pool, cursor, std::numeric_limits<std::uint64_t>::max(), batch));
    ASSERT_EQ(batch.size(), 1u);
    EXPECT_EQ(batch[0].location, older);
    EXPECT_EQ(batch[0].metadata.last_access_epoch, 2u);
    EXPECT_EQ(batch[0].metadata.logical_block_index, -1);
    EXPECT_FALSE(batch[0].metadata.was_acquired);
    ASSERT_TRUE(index.NextEvictionEpoch(pool, cursor, std::numeric_limits<std::uint64_t>::max(), batch));
    ASSERT_EQ(batch.size(), 2u);
    EXPECT_EQ(batch[1].location, to);
    EXPECT_EQ(batch[1].metadata.last_access_epoch, 7u);
    EXPECT_EQ(batch[1].metadata.logical_block_index, 3);
    EXPECT_EQ(batch[1].metadata.boundary_kind, CacheBoundaryKind::kEndpoint);
    EXPECT_TRUE(batch[1].metadata.was_acquired);
    EXPECT_EQ(session.use_count(), session_owners) << "a retained batch keeps no session alive";
    EXPECT_EQ(index.MetadataFor(pool, to)->session, session);
    EXPECT_EQ(index.Evict(pool, to), KeyOf("moved"));
}

TEST(PrefixCacheIndexCommonOrderTest, DistinguishesAnAbsentCopyFromAnUntrackedPool) {
    BlockPool device(2, {1});
    BlockPool host(2, {1});
    BlockPool disk(2, {1});
    PrefixCacheIndex index(kGroupId);
    const auto location = Cache(index, device, "page", 1);
    const auto entry = index.FindEvictable(device, location);
    ASSERT_TRUE(entry);
    EXPECT_FALSE(entry.TracksCommonEntries(host));
    index.TrackCommonEntries(device, host);
    index.TrackDiskCommonEntries(host, disk);
    EXPECT_TRUE(entry.TracksCommonEntries(host));
    EXPECT_FALSE(entry.HasCommonCopy(host));
    const auto copy = Cache(index, host, "page", 2);
    EXPECT_TRUE(entry.HasCommonCopy(host));
    EXPECT_FALSE(entry.HasCommonCopy(disk));
    EXPECT_FALSE(entry.AcquireCommonCopy(disk));
    const auto peer = index.FindEvictable(host, copy);
    ASSERT_TRUE(peer);
    EXPECT_TRUE(peer.TracksCommonEntries(device));
    EXPECT_FALSE(peer.TracksCommonEntries(disk));
    EXPECT_EQ(index.Evict(host, copy), KeyOf("page"));
    EXPECT_FALSE(entry.HasCommonCopy(host));
    EXPECT_TRUE(entry.TracksCommonEntries(host));
}

TEST(PrefixCacheIndexDeviceOrderTest, RankTracksTiesRelocationAndRemoval) {
    BlockPool device(8, {2});
    BoundaryTree tree{BoundaryTree::Config{.prefix_granularity = 4,
                                           .closed_blocks_per_page = 2,
                                           .num_state_groups = 0,
                                           .has_prefix_closed_groups = true,
                                           .has_host_tier = false,
                                           .has_disk_tier = false,
                                           .queue_dead_candidates = false},
                      nullptr};
    tree.EnableDeviceSegmentRanking(/*reuse_device_pins=*/true);
    PrefixCacheIndex index(kGroupId);
    index.TrackBoundaries(tree, device, /*host_pool=*/nullptr, /*disk_pool=*/nullptr, /*state=*/false, /*closed=*/true);
    std::vector<CacheKey> keys;
    for (const char* hash : {"a", "b", "c"}) {
        for (int offset = 0; offset < 2; ++offset) {
            CacheKey key = KeyOf(hash);
            key.page_offset = offset;
            keys.push_back(key);
            auto block = device.AcquireBlock(kGroupId);
            ASSERT_TRUE(block);
            index.Register(device, block, key, /*access_epoch=*/10, offset, CacheBoundaryKind::kChunk,
                           /*newly_cached=*/nullptr, /*session=*/nullptr);
        }
    }
    const auto check = [&] {
        for (const auto& [rank, segment] : tree.RankedDeviceSegments()) {
            const auto members = segment.node->DeviceMembers();
            ASSERT_FALSE(members.empty());
            EXPECT_EQ(rank, std::ranges::min_element(members, {}, &BoundaryTree::DeviceMember::Rank)->Rank());
        }
    };
    ASSERT_EQ(tree.RankedDeviceSegments().size(), 3u);
    check();
    const auto touch = [&](int i, std::uint64_t epoch) {
        const auto match =
            index.AcquireMatched(device, keys, i, GroupPrefixProbe{.hits = {1}}, epoch, /*session=*/nullptr);
        ASSERT_EQ(match.blocks.size(), 1u);
        EXPECT_TRUE(match.blocks.front());
        check();
    };
    // Refresh the non-leading member first, tie the epochs, then move the leader back.
    touch(0, 40);
    touch(1, 40);
    touch(1, 1);
    auto block = device.AcquireBlock(kGroupId);
    ASSERT_TRUE(block);
    const auto from = index.LocationOf(device, keys[1]);
    ASSERT_TRUE(from);
    index.Relocate(device, *from, block);
    check();
    block.reset();
    // Remove the last rekeyed boundary before rekeying another one.
    for (int i : {0, 1}) {
        const auto location = index.LocationOf(device, keys[i]);
        ASSERT_TRUE(location);
        EXPECT_EQ(index.Evict(device, *location), keys[i]);
    }
    touch(2, 45);
    touch(3, 45);
    touch(4, 4);
    check();
    EXPECT_EQ(tree.RankedDeviceSegments().size(), 2u);
}

TEST(PrefixCacheIndexDeviceOrderTest, DestroyingAnIndexDetachesOnlyItsRankedDeviceMembers) {
    BlockPool device(2, {1});
    BlockPool host(2, {1});
    BoundaryTree tree{BoundaryTree::Config{.prefix_granularity = 4,
                                           .closed_blocks_per_page = 1,
                                           .num_state_groups = 0,
                                           .has_prefix_closed_groups = true,
                                           .has_host_tier = true,
                                           .has_disk_tier = false,
                                           .queue_dead_candidates = true},
                      nullptr};
    tree.EnableDeviceSegmentRanking(/*reuse_device_pins=*/true);
    const std::vector<std::string> hashes{"shared"};
    const auto publication = tree.LinkPublication(CompletedPages{.prefix_hashes = hashes, .first_new_prefix_page = 0});
    const auto* node = tree.Find(ContentHash{"shared"});
    ASSERT_NE(node, nullptr);
    for (const std::uint64_t epoch : {5u, 17u}) {
        CacheBlockRef held;
        {
            PrefixCacheIndex index(kGroupId);
            index.TrackBoundaries(tree, device, &host, nullptr, /*state=*/false, /*closed=*/true);
            Cache(index, host, "shared", 1);
            EXPECT_TRUE(node->DeviceMembers().empty());
            Cache(index, device, "shared", epoch);
            index.Invalidate(host);
            ASSERT_EQ(node->DeviceMembers().size(), 1u);
            ASSERT_EQ(tree.RankedDeviceSegments().size(), 1u);
            EXPECT_EQ(tree.RankedDeviceSegments().begin()->first.last_access_epoch, epoch);
            held = index.Find(device, KeyOf("shared"));
            ASSERT_TRUE(held);
        }
        EXPECT_TRUE(held.unique());
        EXPECT_TRUE(node->DeviceMembers().empty());
        EXPECT_TRUE(tree.RankedDeviceSegments().empty());
    }
}

TEST(PrefixCacheIndexCommonOrderTest, DeviceHitRefreshesOnlyMatchedPeersWithoutPinningThem) {
    for (const bool paired : {false, true}) {
        SCOPED_TRACE(paired);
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
        ASSERT_EQ(acquired.blocks.size(), probe.hits.size());
        EXPECT_FALSE(acquired.blocks[1]);
        EXPECT_EQ(index.NumPinnedEntries(device), 3);
        EXPECT_EQ(index.NumPinnedEntries(host), 0);
        EXPECT_EQ(index.MetadataFor(host, past)->eviction.last_access_epoch, 1u);
        EXPECT_EQ(index.MetadataFor(host, older)->eviction.last_access_epoch, 20u);
        EXPECT_EQ(index.MetadataFor(host, skip)->eviction.last_access_epoch, 3u);
        EXPECT_EQ(index.MetadataFor(host, newer)->eviction.last_access_epoch, 30u);
        EXPECT_EQ(index.NumEntries(host), 4);
        EXPECT_EQ(DrainEvictionOrder(index, host), (std::vector<CacheBlockLocation>{past, skip, older, newer}));
    }
}

TEST(PrefixCacheIndexCommonOrderTest, TracksBothTiersAndUsesOnlySourceRecency) {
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
    EXPECT_EQ(common_keys(), (std::vector<std::string>{"b"}));
    const auto peer_a = Cache(index, peer, "a", 200);
    Cache(index, peer, "peer-only", 300);
    EXPECT_EQ(common_keys(), (std::vector<std::string>{"b", "a"}));

    CacheBlockRef source_pin = index.Find(source, KeyOf("a"));
    CacheBlockRef peer_pin = index.Find(peer, KeyOf("b"));
    index.Register(source, source_pin, KeyOf("a"), 30, -1, CacheBoundaryKind::kChunk, nullptr, /*session=*/nullptr);
    EXPECT_EQ(common_keys(), (std::vector<std::string>{"a", "b"}));
    {
        PrefixCacheIndex::CommonCursor cursor;
        const auto first = index.NextCommonRecentEntry(source, cursor);
        const auto second = index.NextCommonRecentEntry(source, cursor);
        ASSERT_TRUE(first);
        ASSERT_TRUE(second);
        EXPECT_EQ(first->source.location, a);
        EXPECT_EQ(first->peer.location, peer_a);
        EXPECT_TRUE(first->source.pinned);
        EXPECT_FALSE(first->peer.pinned);
        EXPECT_EQ(second->source.location, b);
        EXPECT_EQ(second->peer.location, peer_b);
        EXPECT_FALSE(second->source.pinned);
        EXPECT_TRUE(second->peer.pinned);
        // Borrowed snapshots must not prevent removing the peer copy.
        EXPECT_EQ(index.Evict(peer, peer_a), KeyOf("a"));
    }
    EXPECT_EQ(common_keys(), (std::vector<std::string>{"b"}));
    Cache(index, peer, "a", 500);
    EXPECT_EQ(common_keys(), (std::vector<std::string>{"a", "b"}));
    source_pin.reset();
    peer_pin.reset();
    EXPECT_EQ(index.Evict(source, b), KeyOf("b"));
    EXPECT_EQ(common_keys(), (std::vector<std::string>{"a"}));
    Cache(index, source, "b", 0);
    EXPECT_EQ(common_keys(), (std::vector<std::string>{"a", "b"}));
}

TEST(PrefixCacheIndexCommonOrderTest, KeepsEvictionAndCommonOrderCurrentWhenPinnedEntriesChangeAge) {
    BlockPool source(2, {1});
    BlockPool peer(2, {1});
    PrefixCacheIndex index(kGroupId);
    index.TrackCommonEntries(source, peer);
    const auto held = Cache(index, source, "held", 4);
    const auto other = Cache(index, source, "other", 7);
    Cache(index, peer, "held", 40);
    Cache(index, peer, "other", 70);

    CacheBlockRef pin = index.Find(source, KeyOf("held"));
    EXPECT_EQ(DrainEvictionOrder(index, source), (std::vector<CacheBlockLocation>{other}));
    index.Register(source, pin, KeyOf("held"), 9, -1, CacheBoundaryKind::kChunk, nullptr, /*session=*/nullptr);
    {
        PrefixCacheIndex::CommonCursor cursor;
        const auto first = index.NextCommonRecentEntry(source, cursor);
        const auto second = index.NextCommonRecentEntry(source, cursor);
        ASSERT_TRUE(first);
        ASSERT_TRUE(second);
        EXPECT_EQ(*first->key, KeyOf("held"));
        EXPECT_EQ(first->source.metadata.eviction.last_access_epoch, 9u);
        EXPECT_EQ(first->peer.metadata.eviction.last_access_epoch, 40u);
        EXPECT_TRUE(first->source.pinned);
        EXPECT_FALSE(first->peer.pinned);
        EXPECT_EQ(*second->key, KeyOf("other"));
        EXPECT_FALSE(index.NextCommonRecentEntry(source, cursor));
    }
    pin.reset();
    EXPECT_EQ(DrainEvictionOrder(index, source), (std::vector<CacheBlockLocation>{other, held}));

    // A superseded entry can move back to epoch zero while pinned. Releasing
    // its owner must restore that age to the eviction order as well.
    pin = index.Find(source, KeyOf("held"));
    EXPECT_EQ(DrainEvictionOrder(index, source), (std::vector<CacheBlockLocation>{other}));
    index.Register(source, pin, KeyOf("held"), 0, -1, CacheBoundaryKind::kChunk, nullptr, /*session=*/nullptr);
    pin.reset();
    EXPECT_EQ(DrainEvictionOrder(index, source), (std::vector<CacheBlockLocation>{held, other}));
    PrefixCacheIndex::CommonCursor cursor;
    const auto first = index.NextCommonRecentEntry(source, cursor);
    const auto second = index.NextCommonRecentEntry(source, cursor);
    ASSERT_TRUE(first);
    ASSERT_TRUE(second);
    EXPECT_EQ(*first->key, KeyOf("other"));
    EXPECT_EQ(*second->key, KeyOf("held"));
    EXPECT_EQ(second->source.metadata.eviction.last_access_epoch, 0u);
    EXPECT_FALSE(second->source.pinned);
    EXPECT_FALSE(index.NextCommonRecentEntry(source, cursor));
}

// The common order follows a relocated source entry: the pair stays, listed
// at the new location, and leaves with the entry.
TEST(PrefixCacheIndexCommonOrderTest, KeepsTheCommonOrderCurrentWhenAnEntryMoves) {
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
        ASSERT_TRUE(common);
        EXPECT_EQ(*common->key, KeyOf("moved"));
        EXPECT_EQ(common->source.location, to);
        EXPECT_EQ(common->source.metadata.eviction.last_access_epoch, 4u);
        EXPECT_TRUE(common->source.pinned);
        EXPECT_FALSE(index.NextCommonRecentEntry(source, cursor));
    }
    pin.reset();
    EXPECT_EQ(index.Evict(source, to), KeyOf("moved"));
    PrefixCacheIndex::CommonCursor cursor;
    EXPECT_FALSE(index.NextCommonRecentEntry(source, cursor));
}

TEST(PrefixCacheIndexSnapshotTest, VisitsBothOwnershipKindsWithoutTouchingOrPinningEntries) {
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
        EXPECT_EQ(entry.pinned, key == KeyOf("held"));
        EXPECT_FALSE(entry.metadata.eviction.was_acquired);
        if (key == KeyOf("old")) {
            EXPECT_EQ(entry.location, old);
            EXPECT_EQ(entry.metadata.eviction.last_access_epoch, 0u);
        } else if (key == KeyOf("held")) {
            EXPECT_EQ(entry.location, held);
            EXPECT_EQ(entry.metadata.eviction.last_access_epoch, 6u);
        } else {
            EXPECT_EQ(key, KeyOf("recent"));
            EXPECT_EQ(entry.location, recent);
            EXPECT_EQ(entry.metadata.eviction.last_access_epoch, 9u);
        }
    });
    std::ranges::sort(seen);
    EXPECT_EQ(seen, (std::vector<std::string>{"held", "old", "recent"}));
    EXPECT_EQ(pin.use_count(), 2u);
    EXPECT_EQ(DrainEvictionOrder(index, pool), (std::vector<CacheBlockLocation>{old, recent}));
    EXPECT_FALSE(index.Evict(pool, held));
    pin = {};
    {
        CacheBlockRef block = index.Find(pool, KeyOf("held"));
        index.Register(pool, block, KeyOf("held"), 10, -1, CacheBoundaryKind::kChunk, nullptr, /*session=*/nullptr);
    }
    index.ForEachEntry(pool, [&](const CacheKey& key, const PrefixCacheIndex::CachedBlockSnapshot& entry) {
        EXPECT_FALSE(entry.pinned);
        if (key == KeyOf("held")) {
            EXPECT_EQ(entry.metadata.eviction.last_access_epoch, 10u);
        }
    });
    EXPECT_EQ(index.Evict(pool, old), KeyOf("old"));
    EXPECT_EQ(index.Evict(pool, held), KeyOf("held"));
    index.ForEachEntry(absent, [&](const CacheKey&, const PrefixCacheIndex::CachedBlockSnapshot&) {
        ADD_FAILURE() << "an absent tier contains no entries";
    });
}

TEST(PrefixCacheIndexEvictionOrderTest, SkipsPinnedEpochsAndReturnsTheWholeNextEpoch) {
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
    ASSERT_TRUE(index.NextEvictionEpoch(pool, cursor, std::numeric_limits<std::uint64_t>::max(), batch));
    ASSERT_EQ(batch.size(), 2u);
    EXPECT_EQ(batch[0].location, first);
    EXPECT_EQ(batch[1].location, second);
    batch.clear();
    EXPECT_FALSE(index.NextEvictionEpoch(pool, cursor, std::numeric_limits<std::uint64_t>::max(), batch));
    EXPECT_TRUE(batch.empty());
}

TEST(PrefixCacheIndexEvictionOrderTest, ExhaustsTheMaximumEpochWithoutWrapping) {
    BlockPool pool(1, {1});
    PrefixCacheIndex index(kGroupId);
    Cache(index, pool, "last", std::numeric_limits<std::uint64_t>::max());
    PrefixCacheIndex::EvictionCursor cursor;
    std::vector<PrefixCacheIndex::EvictionCandidate> batch;
    ASSERT_TRUE(index.NextEvictionEpoch(pool, cursor, std::numeric_limits<std::uint64_t>::max(), batch));
    ASSERT_EQ(batch.size(), 1u);
    batch.clear();
    EXPECT_FALSE(index.NextEvictionEpoch(pool, cursor, std::numeric_limits<std::uint64_t>::max(), batch));
    EXPECT_TRUE(batch.empty());
}

TEST(PrefixCacheIndexEvictionOrderTest, ReRegisteringAtAnOlderEpochMovesTheEntryEarlier) {
    BlockPool pool(3, {1});
    PrefixCacheIndex index(kGroupId);
    CacheBlockRef refreshed = pool.AcquireBlock(kGroupId);
    ASSERT_TRUE(refreshed);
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

    EXPECT_EQ(DrainEvictionOrder(index, pool), (std::vector<CacheBlockLocation>{moved, settled}));
}

TEST(PrefixCacheIndexEvictionOrderTest, AcquiringAMatchMovesTheEntryToTheRequestEpoch) {
    BlockPool pool(3, {1});
    PrefixCacheIndex index(kGroupId);
    const CacheBlockLocation matched = Cache(index, pool, "matched", /*access_epoch=*/10);
    const CacheBlockLocation untouched = Cache(index, pool, "untouched", /*access_epoch=*/20);

    const std::vector<CacheKey> keys{KeyOf("matched")};
    const GroupPrefixProbe probe{.hits = {1}};
    PrefixMatch match =
        index.AcquireMatched(pool, keys, /*begin_block=*/0, probe, /*access_epoch=*/40, /*session=*/nullptr);
    ASSERT_EQ(match.blocks.size(), 1u);
    match.blocks.clear();

    EXPECT_EQ(DrainEvictionOrder(index, pool), (std::vector<CacheBlockLocation>{untouched, matched}));
}

// Hits re-keyed to a new epoch, and entries published under it, append at
// the end of the order and become its insertion hint. The order stays exact
// when that last entry leaves it right away (re-keyed again, evicted, or set
// aside by a traversal while pinned), and when appends and restores follow.
TEST(PrefixCacheIndexEvictionOrderTest, AppendsAtTheNewestEpochAndRemovesTheLastEntry) {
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
    EXPECT_EQ(DrainEvictionOrder(index, pool),
              (std::vector<CacheBlockLocation>{cached[4], cached[5], cached[0], cached[1], cached[2], cached[3]}));

    index.AcquireMatched(pool, std::vector<CacheKey>{keys[3]}, 0, GroupPrefixProbe{.hits = {1}}, 20, nullptr);
    const CacheBlockLocation evicted = Cache(index, pool, "evicted", 30);
    ASSERT_TRUE(index.Evict(pool, evicted));
    const CacheBlockLocation mid = Cache(index, pool, "mid", 15);
    EXPECT_EQ(DrainEvictionOrder(index, pool),
              (std::vector<CacheBlockLocation>{cached[4], cached[5], cached[0], cached[1], cached[2], mid, cached[3]}));

    const CacheBlockLocation pinned = Cache(index, pool, "pinned", 40);
    CacheBlockRef pin = index.Find(pool, KeyOf("pinned"));
    EXPECT_EQ(DrainEvictionOrder(index, pool),
              (std::vector<CacheBlockLocation>{cached[4], cached[5], cached[0], cached[1], cached[2], mid, cached[3]}));
    const CacheBlockLocation before_pinned = Cache(index, pool, "before-pinned", 35);
    const CacheBlockLocation appended = Cache(index, pool, "appended", 50);
    pin.reset();
    const std::vector<CacheBlockLocation> order = DrainEvictionOrder(index, pool);
    EXPECT_EQ(order, (std::vector<CacheBlockLocation>{cached[4], cached[5], cached[0], cached[1], cached[2], mid,
                                                      cached[3], before_pinned, pinned, appended}));

    for (const CacheBlockLocation location : order) {
        ASSERT_TRUE(index.Evict(pool, location));
    }
    EXPECT_EQ(index.NumEntries(pool), 0);
    EXPECT_EQ(index.PotentiallyEvictableEntries(pool), 0u);
}

// Pages freed suffix first are reused, and published, in descending location
// order: each lands just before the previous one, inside the order or at its
// end.
TEST(PrefixCacheIndexEvictionOrderTest, PublishingInDescendingLocationOrderKeepsTheOrder) {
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

    EXPECT_EQ(DrainEvictionOrder(index, pool),
              (std::vector<CacheBlockLocation>{oldest, locations[0], locations[1], locations[2], locations[3], newest,
                                               locations[4], locations[5], locations[6], locations[7]}));
}

TEST(PrefixCacheIndexEvictionOrderTest, AcquiredOwnersRestoreOrderOnLastReleaseAndUnwind) {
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
        EXPECT_FALSE(index.Evict(pool, hit));
        // NOLINTNEXTLINE(clang-analyzer-deadcode.DeadStores)
        auto older = index.AcquireMatched(pool, keys, 0, probe, 5, nullptr);
        throw 7;
    } catch (int) {  // NOLINT(bugprone-empty-catch): the throw only unwinds the matches above.
    }
    EXPECT_EQ(DrainEvictionOrder(index, pool), (std::vector<CacheBlockLocation>{other}));
    retained.reset();
    EXPECT_EQ(DrainEvictionOrder(index, pool), (std::vector<CacheBlockLocation>{hit, other}));
    EXPECT_EQ(index.Evict(pool, hit), KeyOf("hit"));
    EXPECT_EQ(pool.NumEmptyLcmBlocks(), 2);
}

TEST(PrefixCacheIndexEvictionOrderTest, DestroyingIndexCancelsAnAcquiredOwnersNotification) {
    BlockPool pool(1, {1});
    PrefixMatch match;
    {
        PrefixCacheIndex index(kGroupId);
        Cache(index, pool, "hit", 10);
        match = index.AcquireMatched(pool, std::vector<CacheKey>{KeyOf("hit")}, 0, GroupPrefixProbe{.hits = {1}}, 20,
                                     nullptr);
        EXPECT_EQ(match.blocks.front().use_count(), 2);
        EXPECT_TRUE(DrainEvictionOrder(index, pool).empty());
    }
    EXPECT_EQ(match.blocks.front().use_count(), 1);
    EXPECT_EQ(pool.NumEmptyLcmBlocks(), 0);
    match.blocks.clear();
    EXPECT_EQ(pool.NumEmptyLcmBlocks(), 1);
}

TEST(PrefixCacheIndexInspectionTest, ProbeLocationsRecheckIdentityAfterSlotReuse) {
    BlockPool pool(2, {1});
    PrefixCacheIndex index(kGroupId);
    const auto original = Cache(index, pool, "hit", 10);
    const auto other = Cache(index, pool, "other", 20);
    const std::vector<CacheKey> keys{KeyOf("unused"), KeyOf("hit")};
    FullAttnMatcher matcher;
    const auto probe = matcher.Probe(index, pool, keys, 1, 2, nullptr);
    ASSERT_EQ(probe.hits, (std::vector<std::uint8_t>{1}));
    // A probe is non-owning: it neither prevents eviction nor keeps the old
    // control object alive when the location is reused for another identity.
    ASSERT_TRUE(index.Evict(pool, original));
    EXPECT_EQ(Cache(index, pool, "replacement", 30), original);
    ASSERT_TRUE(index.Evict(pool, other));
    EXPECT_EQ(Cache(index, pool, "hit", 40), other);
    EXPECT_EQ(index.MatchedLocations(pool, keys, 1, probe), (std::vector<CacheBlockLocation>{other}));
    auto match = index.AcquireMatched(pool, keys, 1, probe, 50, nullptr);
    ASSERT_EQ(match.blocks.size(), 1u);
    EXPECT_EQ(match.blocks.front()->Location(), other);
    EXPECT_FALSE(index.Evict(pool, other));
    match.blocks.clear();
    EXPECT_EQ(index.Evict(pool, other), KeyOf("hit"));
}

TEST(PrefixCacheIndexInspectionTest, ProbeLocationsDoNotConfusePoolsOrRelocatedEntries) {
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
    EXPECT_EQ(index.MatchedLocations(device, keys, 0, probe), (std::vector<CacheBlockLocation>{to}));
    EXPECT_EQ(index.MatchedLocations(host, keys, 0, probe), (std::vector<CacheBlockLocation>{host_hit}));
    auto match = index.AcquireMatched(host, keys, 0, probe, 30, nullptr);
    ASSERT_EQ(match.blocks.size(), 1u);
    EXPECT_TRUE(match.blocks.front().IsOwnedBy(host));
    EXPECT_EQ(match.blocks.front()->Location(), host_hit);
}

TEST(PrefixCacheIndexEvictionOrderTest, EvictedEntriesLeaveTheOrder) {
    BlockPool pool(3, {1});
    PrefixCacheIndex index(kGroupId);
    const CacheBlockLocation evicted = Cache(index, pool, "evicted", /*access_epoch=*/10);
    const CacheBlockLocation kept = Cache(index, pool, "kept", /*access_epoch=*/20);

    ASSERT_TRUE(index.Evict(pool, evicted).has_value());

    EXPECT_EQ(DrainEvictionOrder(index, pool), (std::vector<CacheBlockLocation>{kept}));
    EXPECT_EQ(index.NumEntries(pool), 1);
}

// A lone request's compaction copies a published block and moves its entry
// onto the copy: the entry keeps its age, acquisition mark, pin and its hold
// on the boundary-tree node (which keeps its boundary), nothing is left at
// the old location, and the eviction order lists it where it is now once
// the pin goes.
TEST(PrefixCacheIndexEvictionOrderTest, RelocatesAnEntryOntoItsCopyWithItsAgePinAndHold) {
    BlockPool pool(4, {1});
    BoundaryTree tree(BoundaryTree::Config{.prefix_granularity = 8,
                                           .closed_blocks_per_page = 1,
                                           .num_state_groups = 0,
                                           .has_prefix_closed_groups = true,
                                           .has_host_tier = false,
                                           .has_disk_tier = false,
                                           .queue_dead_candidates = false},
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
    ASSERT_NE(node, nullptr);
    ASSERT_EQ(node->boundary_tokens, 8);

    // Pinned by a hit, and set aside by a traversal that found it pinned.
    CacheBlockRef pin =
        index
            .AcquireMatched(pool, std::vector<CacheKey>{KeyOf("moved")}, 0, GroupPrefixProbe{.hits = {1}},
                            /*access_epoch=*/10, /*session=*/nullptr)
            .blocks.front();
    EXPECT_EQ(DrainEvictionOrder(index, pool), (std::vector<CacheBlockLocation>{other}));
    CacheBlockRef copy = pool.AcquireBlock(kGroupId);
    const CacheBlockLocation to = copy->Location();
    index.Relocate(pool, from, copy);
    pin = std::move(copy);  // the pin follows; nothing holds the old block
    EXPECT_FALSE(pool.IsOccupied(from));
    EXPECT_FALSE(index.Contains(pool, from));
    EXPECT_EQ(index.KeyOf(pool, to), KeyOf("moved"));
    const auto moved = index.Inspect(pool, KeyOf("moved"));
    ASSERT_TRUE(moved);
    EXPECT_EQ(moved->location, to);
    EXPECT_EQ(moved->metadata.eviction.last_access_epoch, 10u);
    EXPECT_TRUE(moved->metadata.eviction.was_acquired);
    EXPECT_TRUE(moved->pinned);
    EXPECT_EQ(tree.Find(ContentHash{"moved"}), node);
    EXPECT_EQ(node->Entries(BoundaryTree::kDevice), 1);
    EXPECT_EQ(node->boundary_tokens, 8);
    // Set aside while pinned; back in age order, at the new location, once
    // the pin goes.
    EXPECT_EQ(DrainEvictionOrder(index, pool), (std::vector<CacheBlockLocation>{other}));
    pin.reset();
    EXPECT_EQ(DrainEvictionOrder(index, pool), (std::vector<CacheBlockLocation>{to, other}));
    EXPECT_EQ(index.Evict(pool, to), KeyOf("moved"));
    EXPECT_EQ(tree.Find(ContentHash{"moved"}), nullptr);
}

TEST(PrefixCacheIndexEvictionOrderTest, MatchesTheEvictableSetSeenByAFullScan) {
    BlockPool pool(64, {1});
    PrefixCacheIndex index(kGroupId);
    std::vector<CacheBlockRef> pinned;
    for (int i = 0; i < 40; ++i) {
        // Interleave epochs so registration order and eviction order differ.
        const std::uint64_t access_epoch = static_cast<std::uint64_t>((i * 17) % 23 + 1);
        if (i % 5 == 0) {
            CacheBlockRef block = pool.AcquireBlock(kGroupId);
            ASSERT_TRUE(block);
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
    ASSERT_EQ(streamed.size(), scanned.size());

    const auto by_location = [](CacheBlockLocation lhs, CacheBlockLocation rhs) {
        return lhs.lcm_block_id != rhs.lcm_block_id ? lhs.lcm_block_id < rhs.lcm_block_id
                                                    : lhs.slot_index < rhs.slot_index;
    };
    std::ranges::sort(streamed, by_location);
    std::ranges::sort(scanned, by_location);
    EXPECT_EQ(streamed, scanned);

    pinned.clear();
}

}  // namespace
}  // namespace tokenspeed::test

namespace tokenspeed::test {
TEST(PrefixCacheSessionTest, TouchExistingMergesOwnershipBeforeRefreshingDemotedCopies) {
    for (const bool demoted : {false, true}) {
        for (const std::string visitor_id : {"first", "second", ""}) {
            SCOPED_TRACE(demoted);
            SCOPED_TRACE(visitor_id);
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
                ASSERT_EQ(index.DemoteSession(host, owner), 1u);
            }
            const std::vector<CacheBlockRef> sources{device.AcquireBlock(kGroupId)};
            index.TouchExisting(host, keys, sources, 20, visitor);
            const auto entry = index.Inspect(host, keys[0]);
            ASSERT_TRUE(entry);
            EXPECT_FALSE(entry->pinned);
            EXPECT_EQ(entry->metadata.session, visitor == owner ? owner : nullptr);
            EXPECT_EQ(entry->metadata.eviction.last_access_epoch, demoted && visitor == owner ? 0u : 20u);
            EXPECT_EQ(index.DemoteSession(host, owner), !demoted && visitor == owner ? 1u : 0u);
            if (visitor != owner) {
                EXPECT_EQ(index.Inspect(host, keys[0])->metadata.eviction.last_access_epoch, 20u);
            }
        }
    }
}

TEST(PrefixCacheSessionTest, TouchExistingKeepsNewerEpochsAndDoesNotInsertPinOrTouchMissingSources) {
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
    ASSERT_TRUE(present);
    ASSERT_TRUE(skipped);
    EXPECT_EQ(present->metadata.eviction.last_access_epoch, 30u);
    EXPECT_FALSE(present->metadata.session);
    EXPECT_EQ(skipped->metadata.eviction.last_access_epoch, 30u);
    EXPECT_EQ(skipped->metadata.session, owner);
    EXPECT_FALSE(index.Contains(host, keys[2]));
    EXPECT_EQ(host.NumEmptyLcmBlocks(), 1);
    EXPECT_FALSE(present->pinned);
    EXPECT_FALSE(skipped->pinned);
    EXPECT_FALSE(present->metadata.eviction.was_acquired);
    EXPECT_EQ(sources[0].use_count(), 1);
    EXPECT_EQ(sources[2].use_count(), 1);
}

TEST(PrefixCacheSessionTest, DemotionAgesExclusiveIdleBlocksButProtectsSharedAndActiveBlocks) {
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
    EXPECT_EQ(index.DemoteSession(pool, first), 1u);
    EXPECT_EQ(index.MetadataFor(pool, exclusive_location)->eviction.last_access_epoch, 0u);
    EXPECT_EQ(index.MetadataFor(pool, shared_location)->eviction.last_access_epoch, 40u);
    EXPECT_EQ(index.MetadataFor(pool, active_location)->eviction.last_access_epoch, 50u);
    EXPECT_EQ(index.MetadataFor(pool, other_location)->eviction.last_access_epoch, 10u);
    EXPECT_EQ(DrainEvictionOrder(index, pool),
              (std::vector<CacheBlockLocation>{exclusive_location, other_location, shared_location}));
    EXPECT_FALSE(index.Evict(pool, active_location).has_value());
    active = {};
    EXPECT_EQ(index.DemoteSession(pool, first), 1u);
    EXPECT_EQ(index.DemoteSession(pool, first), 0u);
    EXPECT_TRUE(index.Contains(pool, KeyOf("exclusive")));
    first->demoted = false;
    auto hit = index.AcquireMatched(pool, std::vector<CacheKey>{KeyOf("exclusive")}, 0, GroupPrefixProbe{.hits = {1}},
                                    60, first);
    EXPECT_EQ(index.MetadataFor(pool, exclusive_location)->eviction.last_access_epoch, 60u);
    hit.blocks.clear();
    EXPECT_EQ(DrainEvictionOrder(index, pool),
              (std::vector<CacheBlockLocation>{active_location, other_location, shared_location, exclusive_location}));
}

TEST(PrefixCacheIndexParentEntriesTest, MatchesAFullScanAcrossEveryEntryChange) {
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
        ASSERT_EQ(tracked.size(), expected.size());
        for (std::size_t id = 1; id < expected.size(); ++id) {
            ASSERT_EQ(tracked[id].count, expected[id].count) << iteration << " parent " << id;
            if (expected[id].count > 0) {
                ASSERT_EQ(tracked[id].newest_access_epoch, expected[id].newest_access_epoch)
                    << iteration << " parent " << id;
                ASSERT_EQ(tracked[id].count_at_newest, expected[id].count_at_newest) << iteration << " parent " << id;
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
                    ASSERT_GT(slice.count, 0u);
                    observed_emptiable.emplace_back(*epoch, candidates[slice.first].location.lcm_block_id);
                }
                candidates.clear();
                slices.clear();
            }
            std::ranges::sort(observed_emptiable);
            ASSERT_EQ(observed_emptiable, expected_emptiable) << "iteration " << iteration;
        }
    }
    pins.clear();
    private_blocks.clear();
}

TEST(PrefixCacheIndexParentEntriesTest, PackedParentSuspensionHandlesPinRelocateInvalidateAndPrivateRelease) {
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
    ASSERT_EQ(b0->Location().lcm_block_id, 1);
    ASSERT_EQ(b1->Location().lcm_block_id, 1);
    const CacheKey k0{.group_id = kGroupId, .content_hash = ContentHash{"k0"}};
    const CacheKey k1{.group_id = kGroupId, .content_hash = ContentHash{"k1"}};
    index.Register(pool, b0, k0, /*access_epoch=*/10, 0, CacheBoundaryKind::kChunk, nullptr, nullptr);
    index.Register(pool, b1, k1, /*access_epoch=*/20, 1, CacheBoundaryKind::kChunk, nullptr, nullptr);
    b1.reset();  // slot 1 unpinned; slot 0 stays pinned via b0.

    // First scan discovers pin on slot 0 and suspends parent 1.
    EXPECT_TRUE(collect_parents().empty());
    // While suspended, parent 1 is absent from parent_order so PeekParentEpoch is nullopt.
    EXPECT_FALSE(index.PeekParentEpoch(index.MakeParentEvictionCursor(pool)).has_value());

    // Touch slot 0 to a newer epoch while parent 1 is suspended; epoch update must carry over on resume.
    index.Register(pool, b0, k0, /*access_epoch=*/50, 0, CacheBoundaryKind::kChunk, nullptr, nullptr);
    EXPECT_FALSE(index.PeekParentEpoch(index.MakeParentEvictionCursor(pool)).has_value());

    // Relocate watched slot 0 to slot 2 inside the SAME parent 1 -> must resume parent 1 without dangling observer.
    CacheBlockRef b2 = pool.AcquireBlock(kGroupId);
    ASSERT_EQ(b2->Location(), (CacheBlockLocation{1, 2}));
    index.Relocate(pool, {1, 0}, b2);
    b0.reset();  // Releases old slot 0 without touching parent 1's resumed state.
    // Still pinned by b2, so scan suspends parent 1 on watched_slot == 2.
    EXPECT_TRUE(collect_parents().empty());
    EXPECT_FALSE(index.PeekParentEpoch(index.MakeParentEvictionCursor(pool)).has_value());

    // Drop b2 -> CacheBlockUniqueObserver restores parent 1 at updated epoch 50.
    b2.reset();
    EXPECT_EQ(collect_parents(), (std::vector<std::pair<std::uint64_t, std::int32_t>>{{50, 1}}));

    // 2) Add an unpublished private block into parent 1 -> scan suspends parent 1 waiting for release/register.
    CacheBlockRef priv = pool.AcquireBlock(kGroupId);
    ASSERT_EQ(priv->Location().lcm_block_id, 1);
    EXPECT_TRUE(collect_parents().empty());
    EXPECT_FALSE(index.PeekParentEpoch(index.MakeParentEvictionCursor(pool)).has_value());

    // Publishing `priv` as a fresh entry at epoch 60 completes parent 1 -> resumes parent 1!
    const CacheKey k2{.group_id = kGroupId, .content_hash = ContentHash{"k2"}};
    index.Register(pool, priv, k2, /*access_epoch=*/60, 2, CacheBoundaryKind::kChunk, nullptr, nullptr);
    priv.reset();
    EXPECT_EQ(collect_parents(), (std::vector<std::pair<std::uint64_t, std::int32_t>>{{60, 1}}));

    // 3) Evict one cached entry so parent 1 has 2 free slots, acquire two unpublished private
    //    blocks, suspend parent 1, and verify only releasing the last private block resumes it.
    ASSERT_TRUE(index.Evict(pool, {1, 1}).has_value());
    CacheBlockRef priv2 = pool.AcquireBlock(kGroupId);
    CacheBlockRef priv3 = pool.AcquireBlock(kGroupId);
    ASSERT_EQ(priv2->Location().lcm_block_id, 1);
    ASSERT_EQ(priv3->Location().lcm_block_id, 1);
    EXPECT_TRUE(collect_parents().empty());
    EXPECT_FALSE(index.PeekParentEpoch(index.MakeParentEvictionCursor(pool)).has_value());
    priv2.reset();  // One private occupant still remains -> stays suspended without spurious wake.
    EXPECT_FALSE(index.PeekParentEpoch(index.MakeParentEvictionCursor(pool)).has_value());
    priv3.reset();  // Last private occupant leaves (remaining_occupied == parent.count) -> resumes!
    EXPECT_EQ(collect_parents(), (std::vector<std::pair<std::uint64_t, std::int32_t>>{{60, 1}}));

    // 4) Suspend parent 1 on a pin, then Invalidate() the tier -> must leave parent_order empty with no dangling refs.
    CacheBlockRef pin = index.Find(pool, k2);
    ASSERT_TRUE(pin);
    EXPECT_TRUE(collect_parents().empty());
    index.Invalidate(pool);
    EXPECT_FALSE(index.PeekParentEpoch(index.MakeParentEvictionCursor(pool)).has_value());
    pin.reset();
    EXPECT_EQ(pool.NumEmptyLcmBlocks(), 3);
}

TEST(PrefixCacheIndexParentEntriesTest, PackedParentInvalidatingWatchedSlotResumesAndClearsObserver) {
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

    // Case 1: Parent 1 holds 3 cached slots with watched slot 0 pinned at the
    // newest epoch. Invalidating an unwatched sibling must keep parent 1
    // suspended; invalidating watched slot 0 while a sibling remains must hit
    // resumeWatchedSlotOnUncount, rescan the epoch, and detach pin_observer.
    CacheBlockRef b0 = pool.AcquireBlock(kGroupId);
    CacheBlockRef b1 = pool.AcquireBlock(kGroupId);
    CacheBlockRef b2 = pool.AcquireBlock(kGroupId);
    ASSERT_EQ(b0->Location(), (CacheBlockLocation{1, 0}));
    ASSERT_EQ(b1->Location(), (CacheBlockLocation{1, 1}));
    ASSERT_EQ(b2->Location(), (CacheBlockLocation{1, 2}));
    const CacheKey k0{.group_id = kGroupId, .content_hash = ContentHash{"watched-k0"}};
    const CacheKey k1{.group_id = kGroupId, .content_hash = ContentHash{"sibling-k1"}};
    const CacheKey k2{.group_id = kGroupId, .content_hash = ContentHash{"sibling-k2"}};
    index.Register(pool, b0, k0, /*access_epoch=*/30, 0, CacheBoundaryKind::kChunk, nullptr, nullptr);
    index.Register(pool, b1, k1, /*access_epoch=*/20, 1, CacheBoundaryKind::kChunk, nullptr, nullptr);
    index.Register(pool, b2, k2, /*access_epoch=*/10, 2, CacheBoundaryKind::kChunk, nullptr, nullptr);
    b1.reset();
    b2.reset();

    // Suspend parent 1 on watched slot 0.
    EXPECT_TRUE(collect_parents().empty());
    EXPECT_FALSE(index.PeekParentEpoch(index.MakeParentEvictionCursor(pool)).has_value());

    // Invalidating unwatched slot 1 must not resume parent 1.
    ASSERT_TRUE(index.Invalidate(pool, k1));
    EXPECT_FALSE(index.PeekParentEpoch(index.MakeParentEvictionCursor(pool)).has_value());

    // Invalidating watched slot 0 while k2 remains resumes parent 1 at k2's epoch (10).
    ASSERT_TRUE(index.Invalidate(pool, k0));
    EXPECT_EQ(index.PeekParentEpoch(index.MakeParentEvictionCursor(pool)), std::optional<std::uint64_t>{10});

    // b0 is still held as an unpublished private occupant, so scanning suspends
    // parent 1 for unpublished occupants (watched_slot == -1). Releasing b0 then
    // wakes parent 1 via ParentReleaseHook without firing a stale pin_observer.
    EXPECT_TRUE(collect_parents().empty());
    EXPECT_FALSE(index.PeekParentEpoch(index.MakeParentEvictionCursor(pool)).has_value());
    b0.reset();
    EXPECT_EQ(collect_parents(), (std::vector<std::pair<std::uint64_t, std::int32_t>>{{10, 1}}));

    ASSERT_TRUE(index.Evict(pool, {1, 2}).has_value());
    ASSERT_EQ(pool.NumEmptyLcmBlocks(), 2);

    // Case 2: Dropping the invalidated watched ref immediately (with no
    // intermediate scan) must not trigger a stale pin_observer callback.
    CacheBlockRef c0 = pool.AcquireBlock(kGroupId);
    CacheBlockRef c1 = pool.AcquireBlock(kGroupId);
    const std::int32_t parent_id = c0->Location().lcm_block_id;
    ASSERT_EQ(c1->Location().lcm_block_id, parent_id);
    const CacheKey m0{.group_id = kGroupId, .content_hash = ContentHash{"watched-m0"}};
    const CacheKey m1{.group_id = kGroupId, .content_hash = ContentHash{"sibling-m1"}};
    index.Register(pool, c0, m0, /*access_epoch=*/40, 0, CacheBoundaryKind::kChunk, nullptr, nullptr);
    index.Register(pool, c1, m1, /*access_epoch=*/15, 1, CacheBoundaryKind::kChunk, nullptr, nullptr);
    c1.reset();

    EXPECT_TRUE(collect_parents().empty());
    EXPECT_FALSE(index.PeekParentEpoch(index.MakeParentEvictionCursor(pool)).has_value());

    ASSERT_TRUE(index.Invalidate(pool, m0));
    EXPECT_EQ(index.PeekParentEpoch(index.MakeParentEvictionCursor(pool)), std::optional<std::uint64_t>{15});
    c0.reset();
    EXPECT_EQ(collect_parents(), (std::vector<std::pair<std::uint64_t, std::int32_t>>{{15, parent_id}}));
}

TEST(PrefixCacheIndexParentEntriesTest, PackedIndexDestructionWithSuspendedPinnedParentIsClean) {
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
        EXPECT_FALSE(index.NextParentEpoch(pool, cursor, 100, candidates, slices, pins).has_value());
        EXPECT_EQ(pins.size(), 1u);
    }
    // Destroying outliving_pin after index death must not touch freed observer or pool hook.
    outliving_pin.reset();
    EXPECT_EQ(pool.NumEmptyLcmBlocks(), 2);
}

TEST(PrefixCacheIndexTest, DestructionWithOutlivingRefsUnbindsPinnedCountersCleanly) {
    BlockPool device(2, {1});
    BlockPool host(2, {1});
    BoundaryTree tree(BoundaryTree::Config{.prefix_granularity = 8,
                                           .closed_blocks_per_page = 1,
                                           .num_state_groups = 0,
                                           .has_prefix_closed_groups = true,
                                           .has_host_tier = true,
                                           .has_disk_tier = false,
                                           .queue_dead_candidates = true},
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
        ASSERT_EQ(index.NumPinnedEntries(device), 1);
        ASSERT_EQ(index.NumPinnedEntries(host), 1);
        const auto* node = tree.Find(key.content_hash);
        ASSERT_NE(node, nullptr);
        EXPECT_EQ(node->PinnedHostEntries(), 1);
    }
    EXPECT_EQ(tree.Find(key.content_hash), nullptr);
    outliving_host.reset();
    outliving_device.reset();
    EXPECT_EQ(host.NumEmptyLcmBlocks(), 2);
    EXPECT_EQ(device.NumEmptyLcmBlocks(), 2);
}

TEST(PrefixCacheIndexTest, TracksHostAndDiskPinnedEntriesAcrossPeerPinRelease) {
    BlockPool device(2, {1});
    BlockPool host(2, {1});
    BlockPool disk(2, {1});
    BoundaryTree tree(BoundaryTree::Config{.prefix_granularity = 8,
                                           .closed_blocks_per_page = 1,
                                           .num_state_groups = 0,
                                           .has_prefix_closed_groups = true,
                                           .has_host_tier = true,
                                           .has_disk_tier = true,
                                           .queue_dead_candidates = true},
                      /*checkpoints=*/nullptr);
    PrefixCacheIndex index(0);
    index.TrackBoundaries(tree, device, &host, &disk, /*state=*/false, /*closed=*/true);
    const CacheKey key{.group_id = 0, .content_hash = ContentHash{"peer-page"}, .page_offset = 0};

    for (BlockPool* pool : {&host, &disk}) {
        {
            CacheBlockRef blk = pool->AcquireBlock(0);
            index.Register(*pool, blk, key, /*access_epoch=*/1, /*logical_block_index=*/0, CacheBoundaryKind::kChunk,
                           /*newly_cached=*/nullptr, /*session=*/nullptr);
            EXPECT_EQ(index.NumPinnedEntries(*pool), 1);
        }
        EXPECT_EQ(index.NumPinnedEntries(*pool), 0);

        std::vector<CacheBlockRef> peer_pins{index.Find(*pool, key)};
        ASSERT_TRUE(peer_pins[0]);
        const auto* node = tree.Find(key.content_hash);
        ASSERT_NE(node, nullptr);
        EXPECT_EQ(index.NumPinnedEntries(*pool), 1);
        EXPECT_EQ(node->PinnedHostEntries(), pool == &host ? 1 : 0);

        PeerPinRelease ticket(peer_pins);
        std::thread peer([&] { EXPECT_TRUE(ticket.Release()); });
        peer.join();
        // Still tracked as pinned until Close() drains kPending on scheduler thread.
        EXPECT_EQ(index.NumPinnedEntries(*pool), 1);
        EXPECT_EQ(node->PinnedHostEntries(), pool == &host ? 1 : 0);

        ticket.Close();
        EXPECT_EQ(index.NumPinnedEntries(*pool), 0);
        EXPECT_EQ(node->PinnedHostEntries(), 0);

        // Evict while kPending is armed must unbind cleanly without underflow on Close().
        peer_pins[0] = index.Find(*pool, key);
        const CacheBlockLocation loc = peer_pins[0]->Location();
        EXPECT_EQ(index.NumPinnedEntries(*pool), 1);
        PeerPinRelease ticket2(peer_pins);
        std::thread peer2([&] { EXPECT_TRUE(ticket2.Release()); });
        peer2.join();
        EXPECT_TRUE(index.Evict(*pool, loc).has_value());
        EXPECT_EQ(index.NumPinnedEntries(*pool), 0);
        ticket2.Close();
        EXPECT_EQ(index.NumPinnedEntries(*pool), 0);
    }
}

}  // namespace tokenspeed::test
