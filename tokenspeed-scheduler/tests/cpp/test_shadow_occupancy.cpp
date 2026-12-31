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
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <list>
#include <memory>
#include <memory_resource>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "scheduler_test.h"
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

#include "cache/cache_group.h"
#include "cache/coordinator/admission_candidates.h"
#include "cache/coordinator/admission_planner.h"
#include "cache/coordinator/device_eviction_planner.h"
#include "cache/coordinator/cache_coordinator.h"
#include "cache/coordinator/eviction_candidates.h"
#include "cache/coordinator/eviction_plan.h"
#include "cache/coordinator/parent_occupancy.h"
#include "cache/coordinator/shadow_occupancy.h"
#include "cache/core/active_parents.h"
#include "cache/core/block_placement_demand.h"
#include "cache/core/cache_types.h"
#include "cache/core/fixed_slot_resource.h"
#include "cache/prefix/checkpoint_tree.h"
#include "cache/prefix/prefix_hasher.h"
#include "cache_test_access.h"

namespace tokenspeed::test {
namespace {

std::vector<std::string> ContentHashesFor(const std::vector<std::vector<std::int32_t>>& pages) {
    std::vector<std::span<const std::int32_t>> spans;
    spans.reserve(pages.size());
    for (const auto& page : pages) {
        spans.emplace_back(page.data(), page.size());
    }
    return ComputePrefixHashes(spans, "");
}

TEST_CASE("ParentOccupancy.SparseParentsKeepZeroAndRestoredCountsAcrossGrowthAndUnwind") {
    // Every round's arena starts on the same buffer.
    std::vector<std::byte> buffer(64 * 1024);
    for (const std::int32_t stride : {4096, 104729}) {
        for (int round = 0; round < 3; ++round) {
            std::pmr::monotonic_buffer_resource arena{buffer.data(), buffer.size()};
            ParentOccupancy counts{&arena};
            CHECK(counts.Find(1) == nullptr);
            for (int i = 1; i <= 16384; ++i) {
                const auto parent = static_cast<std::int32_t>(static_cast<std::int64_t>(i) * stride);
                counts.GetOrInsert(parent, i % 4 + 1) -= 1;
                CHECK(counts.GetOrInsert(parent, 99) == i % 4);
            }
            CHECK(counts.size() == 16384u);
            for (int i = 16384; i > 0; --i) {
                const auto parent = static_cast<std::int32_t>(static_cast<std::int64_t>(i) * stride);
                auto* occupied = counts.Find(parent);
                REQUIRE(occupied != nullptr);
                CHECK(*occupied == i % 4);
                ++*occupied;
                CHECK(counts.GetOrInsert(parent, 99) == i % 4 + 1);
            }
            CHECK(counts.Find(1) == nullptr);
        }
    }
}

TEST_CASE("CacheEvictionCandidates.PrescanReplaysPolicyOrderAcrossPinnedEpochsAndSnapshotLimit") {
    for (const std::size_t threshold : {16u, 9000u, 12000u}) {
        BlockPool pool(10032, {1, 1});
        std::vector<CacheGroup> groups;
        std::vector<CacheBlockRef> pinned;
        for (std::uint32_t group = 0; group < 2; ++group) {
            const CacheGroupSpec spec{.cache_blocks_per_lcm_block = 1, .block_granularity = 4};
            groups.emplace_back(spec, std::make_unique<GroupAllocator>(1, group, 1, 0), MakePrefixMatcher(spec));
            for (int i = 0; i < (group == 0 ? 10000 : 32); ++i) {
                auto block = pool.AcquireBlock(group);
                const CacheKey key{.group_id = group, .content_hash = ContentHash{std::to_string(i)}};
                groups.back().Index().Register(pool, block, key, static_cast<std::uint64_t>(i / 16) + 1, i,
                                               CacheBoundaryKind::kChunk, nullptr, nullptr);
                if (i >= 16 && i < 32) pinned.push_back(block);
            }
        }
        CacheEvictionCandidates replay{groups, pool, CheckpointAging{}};
        std::size_t seen = 0;
        const bool fits = replay.PreScanUntil([&](std::uint32_t, auto entries) {
            seen += entries.size();
            return seen >= threshold;
        });
        CHECK(fits == (threshold <= 10000));
        CacheEvictionCandidates direct{groups, pool, CheckpointAging{}};
        using Key = std::tuple<std::uint32_t, std::int32_t, std::int32_t, std::uint64_t, std::int64_t>;
        const auto drain = [](CacheEvictionCandidates& candidates) {
            const CacheEvictionCandidates::LocationSet no_exclusions{std::pmr::get_default_resource()};
            std::vector<Key> result;
            while (const auto candidate =
                       candidates.Next({}, no_exclusions, no_exclusions, [](CacheBlockLocation) { return false; })) {
                result.emplace_back(candidate->group_id, candidate->location.lcm_block_id,
                                    candidate->location.slot_index, candidate->rank_epoch, candidate->position_rank);
            }
            return result;
        };
        CHECK(direct.GroupScans() == 0u);
        {
            INFO("pre-scan snapshots do not start candidate selection");
            CHECK(replay.GroupScans() == 0u);
        }
        const auto expected = drain(direct);
        CHECK(expected.size() == 10000u);
        CHECK(direct.GroupScans() == 2u);
        CHECK(drain(replay) == expected);
        CHECK(replay.GroupScans() == 2u);
        CHECK(pool.NumEmptyLcmBlocks() == 0);
    }
}

TEST_CASE("CacheEvictionCandidates.RequestReleasesMergeWithCacheCandidatesWithoutDuplicates") {
    BlockPool pool{5, {1}};
    const CacheGroupSpec spec{.cache_blocks_per_lcm_block = 1, .block_granularity = 4};
    std::vector<CacheGroup> groups;
    groups.emplace_back(spec, std::make_unique<GroupAllocator>(1, 0, 1, 0), MakePrefixMatcher(spec));
    std::vector<CacheBlockLocation> locations;
    for (int i = 1; i <= 4; ++i) {
        auto block = pool.AcquireBlock(0);
        locations.push_back(block->Location());
        groups[0].Index().Register(pool, block, CacheKey{.group_id = 0, .content_hash = ContentHash{std::to_string(i)}},
                                   i * 10, i, CacheBoundaryKind::kChunk, nullptr, nullptr);
    }
    const auto uncached = pool.AcquireBlock(0);
    REQUIRE(uncached);
    std::vector<CacheEvictionCandidates::Candidate> request_candidates{
        CacheEvictionCandidates::MakeCandidate(groups[0], uncached->Location(), std::nullopt),
        CacheEvictionCandidates::MakeCandidate(groups[0], locations[1],
                                               groups[0].Index().MetadataFor(pool, locations[1]))};
    CacheEvictionCandidates::Sort(request_candidates);
    CacheEvictionCandidates::LocationSet protected_locations{std::pmr::get_default_resource()};
    protected_locations.insert(locations[2]);
    CacheEvictionCandidates::LocationSet request_reclaim_locations{std::pmr::get_default_resource()};
    request_reclaim_locations.insert(locations[1]);

    CacheEvictionCandidates candidates{groups, pool, CheckpointAging{}};
    const CacheEvictionCandidates::LocationSet no_exclusions{std::pmr::get_default_resource()};
    const auto first = candidates.Next(request_candidates, protected_locations, request_reclaim_locations,
                                       [](CacheBlockLocation) { return false; });
    REQUIRE(first);
    CHECK(first->location == uncached->Location());
    {
        INFO("a request-only release precedes every cached epoch");
        CHECK(candidates.ScannedCandidates() == 0u);
    }
    CHECK(candidates.GroupScans() == 0u);
    std::vector<CacheBlockLocation> selected;
    while (const auto candidate = candidates.Next(request_candidates, protected_locations, request_reclaim_locations,
                                                  [](CacheBlockLocation) { return false; })) {
        selected.push_back(candidate->location);
    }
    CHECK(selected == (std::vector<CacheBlockLocation>{locations[0], locations[1], locations[3]}));
    CHECK(candidates.GroupScans() == 1u);
    CHECK(pool.NumOccupiedSlots() == 5);
}

TEST_CASE("CacheEvictionCandidates.ReplayedEpochsUseTheFiltersPassedToSelection") {
    BlockPool pool{3, {1}};
    const CacheGroupSpec spec{.cache_blocks_per_lcm_block = 1, .block_granularity = 4};
    std::vector<CacheGroup> groups;
    groups.emplace_back(spec, std::make_unique<GroupAllocator>(1, 0, 1, 0), MakePrefixMatcher(spec));
    std::vector<CacheBlockLocation> locations;
    for (int i = 1; i <= 3; ++i) {
        auto block = pool.AcquireBlock(0);
        locations.push_back(block->Location());
        groups[0].Index().Register(pool, block, CacheKey{.group_id = 0, .content_hash = ContentHash{std::to_string(i)}},
                                   i, i, CacheBoundaryKind::kChunk, nullptr, nullptr);
    }
    CacheEvictionCandidates candidates{groups, pool, CheckpointAging{}};
    const CacheEvictionCandidates::LocationSet no_exclusions{std::pmr::get_default_resource()};
    CHECK_FALSE(candidates.PreScanUntil([](std::uint32_t, auto) { return false; }));
    {
        CacheEvictionCandidates::LocationSet protected_locations{std::pmr::get_default_resource()};
        protected_locations.insert(locations[0]);
        const auto candidate =
            candidates.Next({}, protected_locations, no_exclusions, [](CacheBlockLocation) { return false; });
        REQUIRE(candidate);
        CHECK(candidate->location == locations[1]);
    }
    CacheEvictionCandidates::LocationSet protected_locations{std::pmr::get_default_resource()};
    protected_locations.insert(locations[2]);
    CHECK_FALSE(candidates.Next({}, protected_locations, no_exclusions, [](CacheBlockLocation) { return false; }));
    CHECK(pool.NumOccupiedSlots() == 3);
}

TEST_CASE("CacheEvictionCandidates.CheckpointRankingFollowsSelectedStateBlocksIncludingPartialRestores") {
    for (const std::uint32_t state_groups : {1u, 2u}) {
        BlockPool pool{static_cast<std::int32_t>(2 * state_groups + 1), std::vector<std::int32_t>(state_groups + 1, 1)};
        const CacheGroupSpec state{
            .attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0};
        const CacheGroupSpec history{.cache_blocks_per_lcm_block = 1, .block_granularity = 4};
        std::vector<CacheGroup> groups;
        for (std::uint32_t group = 0; group < state_groups; ++group)
            groups.emplace_back(state, std::make_unique<GroupAllocator>(1, group, 1, 0), MakePrefixMatcher(state));
        groups.emplace_back(history, std::make_unique<GroupAllocator>(1, state_groups, 1, 0),
                            MakePrefixMatcher(history));
        const std::vector<std::int32_t> tokens{1, 2, 3, 4, 5, 6, 7, 8};
        const std::vector<std::string> hashes = ContentHashesFor({{1, 2, 3, 4}, {5, 6, 7, 8}});
        CheckpointTree tree{4, /*leaf_distance=*/0};
        std::vector<CacheBlockLocation> parents;
        std::vector<CacheBlockLocation> children;
        for (std::size_t i = 0; i < hashes.size(); ++i) {
            REQUIRE(tree.Observe(std::span(tokens).first((i + 1) * 4), std::span(hashes).first(i + 1), std::nullopt,
                                 i + 1));
            tree.Update(ContentHash{hashes[i]}, CheckpointTree::Residency{.complete = {true, false}, .held = true});
            for (std::uint32_t group = 0; group < state_groups; ++group) {
                auto block = pool.AcquireBlock(group);
                (i == 0 ? parents : children).push_back(block->Location());
                groups[group].Index().Register(pool, block,
                                               CacheKey{.group_id = group, .content_hash = ContentHash{hashes[i]}},
                                               30 + i * 10 + group, i, CacheBoundaryKind::kEndpoint, nullptr, nullptr);
            }
        }
        CacheBlockLocation history_location;
        {
            auto block = pool.AcquireBlock(state_groups);
            history_location = block->Location();
            groups[state_groups].Index().Register(
                pool, block, CacheKey{.group_id = state_groups, .content_hash = ContentHash{"history"}}, 20, 0,
                CacheBoundaryKind::kChunk, nullptr, nullptr);
        }
        REQUIRE(tree.AgedDistance(ContentHash{hashes[0]}, CacheTier::kDevice) == 1);
        const CheckpointAging aging{.tree = &tree, .tier = CacheTier::kDevice, .cutoff_epoch = 10};
        CacheEvictionCandidates::LocationSet protected_locations{std::pmr::get_default_resource()};
        for (const auto location : children) protected_locations.insert(location);
        const CacheEvictionCandidates::LocationSet no_exclusions{std::pmr::get_default_resource()};
        for (std::uint32_t removed = 0; removed <= state_groups; ++removed) {
            for (const bool restore_first : {false, true}) {
                CacheEvictionPlan plan{pool, groups};
                CacheEvictionCandidates candidates{groups, pool, aging};
                CacheEvictionCandidates::LocationSet selected{std::pmr::get_default_resource()};
                for (std::uint32_t group = 0; group < removed; ++group) {
                    plan.Remove(group, children[group]);
                    selected.insert(children[group]);
                }
                if (restore_first && removed > 0) {
                    plan.Restore(0, children[0]);
                    selected.Erase(children[0]);
                }
                const auto is_selected = [&](CacheBlockLocation location) { return selected.contains(location); };
                std::vector<CacheBlockLocation> order;
                while (const auto candidate = candidates.Next({}, protected_locations, no_exclusions, is_selected))
                    order.push_back(candidate->location);
                // Any missing State group makes the child incomplete, so its
                // parent returns to its own epoch, after the history at 20.
                std::vector<CacheBlockLocation> expected = parents;
                if (selected.empty())
                    expected.push_back(history_location);
                else
                    expected.insert(expected.begin(), history_location);
                CHECK(order == expected);
            }
        }
        CHECK(pool.NumOccupiedSlots() == 2 * state_groups + 1);
    }
}

// Whatever physical pages an epoch's entries sit on, they leave in the policy
// order: equal-age prefix pages from the suffix, unproven chunk boundaries
// before established ones, then by group and physical location.
TEST_CASE("CacheEvictionCandidates.EpochsLeaveInPolicyOrderOnAnyPhysicalLayout") {
    constexpr int kShuffledPages = 1100;
    constexpr int kAscendingPages = 600;
    BlockPool pool(kShuffledPages + kAscendingPages, {1, 1});
    std::vector<CacheGroup> groups;
    const CacheGroupSpec full{.cache_blocks_per_lcm_block = 1, .block_granularity = 4};
    const CacheGroupSpec window{.attn_kind = AttnKind::kSlidingWindow,
                                .sliding_window = 8,
                                .cache_blocks_per_lcm_block = 1,
                                .block_granularity = 4};
    groups.emplace_back(full, std::make_unique<GroupAllocator>(1, 0, 1, 0), MakePrefixMatcher(full));
    groups.emplace_back(window, std::make_unique<GroupAllocator>(1, 1, 1, 0), MakePrefixMatcher(window));
    {
        // The ascending parents are handed out first, then these in a random order.
        auto blocks = pool.AcquireBlocks(0, kShuffledPages);
        std::mt19937 random(8731);
        std::shuffle(blocks.begin(), blocks.end(), random);
        for (CacheBlockRef& block : blocks) block.reset();
    }

    struct Entry {
        std::uint32_t group;
        std::int32_t parent;
        std::int32_t position;
        CacheBoundaryKind kind;
    };
    std::vector<std::vector<Entry>> epochs;
    int next_key = 0;
    const auto add = [&](std::uint32_t group, std::int32_t position, CacheBoundaryKind kind) {
        CacheBlockRef block = pool.AcquireBlock(group);
        groups[group].Index().Register(
            pool, block, CacheKey{.group_id = group, .content_hash = ContentHash{std::to_string(next_key++)}},
            epochs.size(), position, kind, nullptr, nullptr);
        epochs.back().push_back(Entry{group, block->Location().lcm_block_id, position, kind});
    };
    const auto start_epoch = [&] { epochs.emplace_back(); };
    // Ascending pages, the prefix written forward and then backward.
    start_epoch();
    for (int i = 0; i < 300; ++i) add(0, i, CacheBoundaryKind::kChunk);
    start_epoch();
    for (int i = 299; i >= 0; --i) add(0, i, CacheBoundaryKind::kChunk);
    // Shuffled pages: one prefix, two prefixes sharing positions, a short one.
    start_epoch();
    for (int i = 0; i < 300; ++i) add(0, i, CacheBoundaryKind::kChunk);
    start_epoch();
    for (int i = 0; i < 300; ++i) add(0, i % 150, CacheBoundaryKind::kChunk);
    start_epoch();
    for (int i = 0; i < 20; ++i) add(0, i, CacheBoundaryKind::kChunk);
    // Both groups in one epoch, the window group with both boundary tiers.
    start_epoch();
    for (int i = 0; i < 300; ++i) {
        add(1, i, i % 2 == 0 ? CacheBoundaryKind::kChunk : CacheBoundaryKind::kEndpoint);
        if (i < 100) add(0, i, CacheBoundaryKind::kChunk);
    }

    std::vector<std::int32_t> expected;
    for (std::vector<Entry>& epoch : epochs) {
        // Probationary window chunks by position, established window
        // boundaries by page, then full-history pages from the suffix.
        const auto rank = [](const Entry& entry) {
            if (entry.group == 0) return std::tuple{2, -entry.position};
            return entry.kind == CacheBoundaryKind::kChunk ? std::tuple{0, entry.position} : std::tuple{1, 0};
        };
        std::ranges::sort(epoch, [&](const Entry& lhs, const Entry& rhs) {
            return std::tuple{rank(lhs), lhs.parent} < std::tuple{rank(rhs), rhs.parent};
        });
        for (const Entry& entry : epoch) expected.push_back(entry.parent);
    }
    CHECK(expected.size() == static_cast<std::size_t>(kShuffledPages + kAscendingPages - 80));

    // Read from the index directly, and replayed from a pre-scan's snapshots.
    for (const bool prescan : {false, true}) {
        CacheEvictionCandidates candidates{groups, pool, CheckpointAging{}};
        const CacheEvictionCandidates::LocationSet no_exclusions{std::pmr::get_default_resource()};
        if (prescan) {
            CHECK_FALSE(candidates.PreScanUntil([](std::uint32_t, auto) { return false; }));
        }
        std::vector<std::int32_t> order;
        while (const auto candidate =
                   candidates.Next({}, no_exclusions, no_exclusions, [](CacheBlockLocation) { return false; })) {
            order.push_back(candidate->location.lcm_block_id);
        }
        CHECK(order == expected);
    }
}

// Sort reaches the evictionKey order from any input: an epoch already in that
// order or reversed, one in page order with scattered ranks, and inputs one
// loaded epoch never forms (mixed epochs, groups, aged ranks, repeated pages).
TEST_CASE("CacheEvictionCandidates.SortReachesTheKeyOrderFromAnyInput") {
    using Candidate = CacheEvictionCandidates::Candidate;
    using Tier = CacheEvictionCandidates::BoundaryTier;
    std::mt19937 random(97);
    const auto epoch = [](std::size_t size, auto&& tier_and_rank) {
        std::vector<Candidate> candidates;
        for (std::size_t i = 0; i < size; ++i) {
            const auto [tier, rank] = tier_and_rank(i);
            candidates.push_back(Candidate{.last_access_epoch = 9,
                                           .position_rank = rank,
                                           .location = {.lcm_block_id = static_cast<std::int32_t>(i / 2 + 1),
                                                        .slot_index = static_cast<std::int32_t>(i % 2)},
                                           .group_id = 1,
                                           .boundary_tier = tier,
                                           .rank_epoch = 9});
        }
        return candidates;
    };
    std::vector<std::vector<Candidate>> inputs;
    for (const std::size_t size : {std::size_t{2}, std::size_t{40}, std::size_t{300}, std::size_t{5000}}) {
        const auto n = static_cast<std::int64_t>(size);
        std::vector<std::int64_t> shuffled(size);
        std::iota(shuffled.begin(), shuffled.end(), 0);
        std::shuffle(shuffled.begin(), shuffled.end(), random);
        std::uniform_int_distribution<std::int32_t> any_rank(-std::numeric_limits<std::int32_t>::max(),
                                                             std::numeric_limits<std::int32_t>::max());
        std::uniform_int_distribution<int> any_tier(0, 3);
        std::vector<std::pair<Tier, std::int64_t>> wide(size);
        for (auto& [tier, rank] : wide) {
            tier = static_cast<Tier>(any_tier(random));
            rank = any_rank(random);
        }
        const auto closed = [](std::int64_t rank) { return std::pair{Tier::kClosedPrefix, rank}; };
        inputs.push_back(epoch(size, [&](std::size_t i) { return closed(static_cast<std::int64_t>(i) - n); }));
        inputs.push_back(epoch(size, [&](std::size_t i) { return closed(-static_cast<std::int64_t>(i)); }));
        inputs.push_back(epoch(size, [&](std::size_t i) { return closed(-shuffled[i]); }));
        inputs.push_back(epoch(size, [&](std::size_t i) { return closed(-(shuffled[i] % 7)); }));
        inputs.push_back(epoch(size, [&](std::size_t i) { return wide[i]; }));
        inputs.push_back(epoch(size, [&](std::size_t i) {
            return std::pair{shuffled[i] % 3 == 0 ? Tier::kEstablished : Tier::kProbationary, shuffled[i] % 50};
        }));
        // Not one loaded epoch: each breaks a different shared field or the page order.
        const std::vector<Candidate> base = inputs.back();
        inputs.push_back(base);
        inputs.back()[size / 2].last_access_epoch = inputs.back()[size / 2].rank_epoch = 8;
        inputs.push_back(base);
        inputs.back().back().group_id = 0;
        inputs.push_back(base);
        inputs.back().front().aged_distance = 2;
        inputs.back().front().rank_epoch = 10;
        inputs.push_back(base);
        inputs.back().back().position_rank = std::int64_t{1} << 40;
        inputs.push_back(base);
        inputs.back().insert(inputs.back().end(), base.begin(), base.begin() + static_cast<std::ptrdiff_t>(size / 2));
    }

    const auto same = [](const Candidate& lhs, const Candidate& rhs) {
        const auto fields = [](const Candidate& c) {
            return std::tuple{c.last_access_epoch,   c.position_rank, c.location.lcm_block_id,
                              c.location.slot_index, c.group_id,      c.boundary_tier,
                              c.rank_epoch,          c.aged_distance};
        };
        return fields(lhs) == fields(rhs);
    };
    std::vector<Candidate> scratch(3, Candidate{.last_access_epoch = 1, .group_id = 7});
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        const std::vector<Candidate>& input = inputs[i];
        INFO("input " << i << ", size " << input.size());
        std::vector<Candidate> expected = input;
        std::stable_sort(expected.begin(), expected.end(), CacheEvictionCandidates::Before);
        std::vector<Candidate> sorted = input;
        CacheEvictionCandidates::Sort(sorted);
        CHECK(std::ranges::equal(sorted, expected, same));
        sorted = input;
        CacheEvictionCandidates::Sort(sorted, scratch);
        CHECK(std::ranges::equal(sorted, expected, same));
        sorted = input;
        CacheEvictionCandidates::Sort(std::span<Candidate>{sorted}, scratch);
        CHECK(std::ranges::equal(sorted, expected, same));
    }
}

// Forwards to the new/delete resource and records what was asked of it.
class RecordingResource final : public std::pmr::memory_resource {
public:
    std::vector<SlotShape> allocations;
    std::size_t live{0};

private:
    void* do_allocate(std::size_t bytes, std::size_t alignment) override {
        void* memory = std::pmr::new_delete_resource()->allocate(bytes, alignment);
        allocations.push_back(SlotShape{bytes, alignment});
        ++live;
        return memory;
    }
    void do_deallocate(void* pointer, std::size_t bytes, std::size_t alignment) noexcept override {
        std::pmr::new_delete_resource()->deallocate(pointer, bytes, alignment);
        --live;
    }
    bool do_is_equal(const std::pmr::memory_resource& other) const noexcept override { return this == &other; }
};

// The shape a real list asks for when it adds an element.
template <typename T>
SlotShape AllocatedListNode() {
    RecordingResource recorder;
    std::pmr::list<T> values{&recorder};
    values.emplace_back();
    return recorder.allocations.back();
}

TEST_CASE("SlotShape.ListNodeOfIsTheShapeAListAllocatesPerElement") {
    struct Odd {
        char bytes[3];
    };
    struct alignas(64) Wide {
        char bytes[100];
    };
    struct alignas(256) Aligned {
        int value;
    };
    CHECK(SlotShape::ListNodeOf<char>() == AllocatedListNode<char>());
    CHECK(SlotShape::ListNodeOf<Odd>() == AllocatedListNode<Odd>());
    CHECK(SlotShape::ListNodeOf<std::int64_t>() == AllocatedListNode<std::int64_t>());
    CHECK(SlotShape::ListNodeOf<std::string>() == AllocatedListNode<std::string>());
    CHECK(SlotShape::ListNodeOf<Wide>() == AllocatedListNode<Wide>());
    CHECK(SlotShape::ListNodeOf<Aligned>() == AllocatedListNode<Aligned>());
}

// The owner names the pooled shape, so a request of another shape made
// first, here a vector's buffer, neither takes a slot nor keeps the nodes
// from being pooled: four nodes take one chunk of four slots.
TEST_CASE("FixedSlotResource.PoolsTheShapeItWasGivenWhateverIsAskedFirst") {
    RecordingResource upstream;
    const SlotShape node = SlotShape::ListNodeOf<std::int64_t>();
    const SlotShape buffer{5 * sizeof(std::int64_t), alignof(std::int64_t)};
    REQUIRE(buffer != node);
    const SlotShape chunk{4 * node.bytes, node.alignment};
    {
        FixedSlotResource storage{node, 4, &upstream};
        {
            std::pmr::vector<std::int64_t> values{&storage};
            values.reserve(5);
            std::pmr::list<std::int64_t> nodes{&storage};
            for (std::int64_t i = 0; i < 4; ++i) nodes.push_back(i);
            CHECK(upstream.allocations == (std::vector<SlotShape>{buffer, chunk}));
            nodes.push_back(4);
            {
                INFO("a fifth node takes a second chunk");
                CHECK(upstream.allocations == (std::vector<SlotShape>{buffer, chunk, chunk}));
            }
            std::int64_t expected = 0;
            for (const std::int64_t value : nodes) CHECK(value == expected++);
        }
        {
            INFO("the chunks stay until the resource goes");
            CHECK(upstream.live == 2u);
        }
    }
    CHECK(upstream.live == 0u);
}

TEST_CASE("FixedSlotResource.AlignedNodesKeepTheirAddressAcrossGrowthAndReuse") {
    struct alignas(256) Value {
        int value;
    };
    FixedSlotResource storage{SlotShape::ListNodeOf<Value>(), 16, std::pmr::new_delete_resource()};
    std::pmr::list<Value> values{&storage};
    values.push_back(Value{73});
    const auto* anchor = &values.front();
    for (int round = 0; round < 4; ++round) {
        for (int i = 0; i < 4096; ++i) values.push_back(Value{i});
        CHECK(&values.front() == anchor);
        CHECK(anchor->value == 73);
        auto it = std::next(values.begin());
        for (int i = 0; i < 4096; ++i, ++it) {
            CHECK(it->value == i);
            CHECK(reinterpret_cast<std::uintptr_t>(&*it) % alignof(Value) == 0);
        }
        values.erase(std::next(values.begin()), values.end());
    }
}

TEST_CASE("FixedSlotResource.RequestsOfAnotherShapeUseTheUpstreamResource") {
    FixedSlotResource storage{SlotShape::ListNodeOf<std::int64_t>(), 4, std::pmr::new_delete_resource()};
    // The slots take the list's nodes; the vector's growing buffers never
    // match them.
    std::pmr::list<std::int64_t> nodes{&storage};
    std::pmr::vector<std::int64_t> values{&storage};
    for (std::int64_t i = 0; i < 64; ++i) {
        nodes.push_back(i);
        values.push_back(-i);
    }
    std::int64_t expected = 0;
    for (const std::int64_t node : nodes) CHECK(node == expected++);
    for (std::int64_t i = 0; i < 64; ++i) CHECK(values[static_cast<std::size_t>(i)] == -i);
    // Another shape never took a slot: a freed node's slot is the next one
    // handed out, across a vector reallocation.
    const std::int64_t* freed = &nodes.back();
    nodes.pop_back();
    REQUIRE(values.size() == values.capacity());
    values.push_back(64);
    nodes.push_back(99);
    CHECK(&nodes.back() == freed);
    CHECK(nodes.back() == 99);
    CHECK(values.back() == 64);
}

// A free slot is poisoned until it is handed out again, so AddressSanitizer
// reports a read through a stale pointer to a pooled node.
TEST_CASE("FixedSlotResource.FreeSlotsArePoisonedUntilHandedOut") {
#if !defined(TOKENSPEED_SCHEDULER_ADDRESS_SANITIZER)
    SKIP("needs AddressSanitizer");
#else
    FixedSlotResource storage{SlotShape::ListNodeOf<std::int64_t>(), 4, std::pmr::new_delete_resource()};
    std::pmr::list<std::int64_t> nodes{&storage};
    nodes.push_back(1);
    nodes.push_back(2);
    const std::int64_t* kept = &nodes.front();
    const std::int64_t* freed = &nodes.back();
    nodes.pop_back();
    CHECK(__asan_address_is_poisoned(freed));
    CHECK_FALSE(__asan_address_is_poisoned(kept));
    nodes.push_back(3);
    {
        INFO("the freed slot is the next one handed out");
        REQUIRE(&nodes.back() == freed);
    }
    CHECK_FALSE(__asan_address_is_poisoned(freed));
    CHECK(nodes.back() == 3);
    // A slot of the chunk not handed out before is unpoisoned when it is.
    nodes.push_back(4);
    const std::int64_t* fresh = &nodes.back();
    CHECK_FALSE(__asan_address_is_poisoned(fresh));
    nodes.clear();
    CHECK(__asan_address_is_poisoned(kept));
    CHECK(__asan_address_is_poisoned(fresh));
#endif
}

TEST_CASE("AdmissionCandidateConstraints.ReturnedReclaimsRespectClaimsWithoutChangingTables") {
    BlockPool pool{8, {1}};
    const std::vector specs{CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                                           .sliding_window = 4,
                                           .cache_blocks_per_lcm_block = 1,
                                           .block_granularity = 4}};
    auto coordinator =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    std::vector<BlockTable> tables(1);
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/20));
    const PrefixProbe prefix = coordinator.Prober().ProbePrefix({});
    const std::vector<GroupDemand> demands{{.table = &tables[0], .extent = DenseGrowth{0}}};
    std::pmr::monotonic_buffer_resource resource;
    const auto all =
        BuildAdmissionCandidateConstraints(coordinator.Store(), demands, 20, prefix, {}, &resource, nullptr);
    REQUIRE(all.request_reclaim_candidates.size() == 4u);
    const CacheBlockLocation first = tables[0].Blocks()[0]->Location();
    const std::vector<std::pair<std::uint32_t, CacheBlockLocation>> claimed{{0, first}};
    const auto protected_first =
        BuildAdmissionCandidateConstraints(coordinator.Store(), demands, 20, prefix, claimed, &resource, nullptr);
    CHECK(protected_first.protected_locations.contains(first));
    CHECK_FALSE(protected_first.request_reclaim_locations.contains(first));
    CHECK(protected_first.request_reclaim_candidates.size() == 3u);
    CHECK(all.request_reclaim_locations.contains(first));
    CHECK(all.request_reclaim_candidates.size() == 4u);
    CHECK(tables[0].NumBlocks() == 5);
    CHECK(pool.NumOccupiedSlots() == 5);
    coordinator.Free(tables);
}

TEST_CASE("AdmissionPlanner.RepeatedPlansReturnIndependentDecisionsWithoutChangingThePool") {
    BlockPool pool{2, {1}};
    const std::vector specs{CacheGroupSpec{.cache_blocks_per_lcm_block = 1, .block_granularity = 4}};
    auto coordinator =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    std::vector<BlockTable> cached(1);
    REQUIRE(AdmitForTest(coordinator, cached, /*num_tokens=*/8));
    const auto hashes = ContentHashesFor({{1, 2, 3, 4}, {5, 6, 7, 8}});
    CacheFullBlocksForTest(coordinator, cached, hashes);
    coordinator.Free(cached);
    REQUIRE(pool.NumEmptyLcmBlocks() == 0);
    std::vector<BlockTable> request(1);
    const PrefixProbe prefix = coordinator.Prober().ProbePrefix({});
    const std::vector<GroupDemand> demands{{.table = &request[0], .extent = DenseGrowth{4}}};
    const AdmissionPlanner planner{coordinator.Store(), demands, std::nullopt, std::nullopt, prefix, {}, {}, nullptr};
    const DeviceEvictionPlanner evictions{coordinator.Store(), coordinator.Evictor().GdsRanker(), CheckpointAging{},
                                          /*evicts_segments=*/false};
    std::pmr::monotonic_buffer_resource first_resource;
    std::pmr::monotonic_buffer_resource second_resource;
    auto first = planner.Plan(evictions, &first_resource).decisions;
    // Both cached blocks belong to this probe. The same eviction planner
    // must protect them here and release that constraint on the next call.
    const PrefixProbe hits = coordinator.Prober().ProbePrefix(hashes);
    REQUIRE(hits.device.num_common_tokens == 8);
    const AdmissionPlanner matched{coordinator.Store(), demands, std::nullopt, std::nullopt, hits, {}, {}, nullptr};
    std::pmr::monotonic_buffer_resource matched_resource;
    CHECK_FALSE(matched.Plan(evictions, &matched_resource).decisions);
    auto second = planner.Plan(evictions, &second_resource).decisions;
    REQUIRE(first);
    REQUIRE(second);
    REQUIRE(first->eviction.victims.size() == 1u);
    REQUIRE(second->eviction.victims.size() == 1u);
    REQUIRE(first->eviction.victims[0].members.size() == 1u);
    REQUIRE(second->eviction.victims[0].members.size() == 1u);
    CHECK(first->eviction.victims[0].members[0].location == second->eviction.victims[0].members[0].location);
    first->eviction.victims.clear();
    CHECK(second->eviction.victims[0].members.size() == 1u);
    CHECK(request[0].NumBlocks() == 0);
    CHECK(pool.NumOccupiedSlots() == 2);
}

TEST_CASE("ShadowOccupancy.MixedPlacementDemandPreservesAllThreeConstraints") {
    const CacheGroupSpec spec{.cache_blocks_per_lcm_block = 4, .block_granularity = 4};
    std::vector<CacheGroup> groups;
    groups.emplace_back(spec, std::make_unique<GroupAllocator>(4, 0, 2, 0), MakePrefixMatcher(spec));
    BlockPool pool{2, {4}};
    pool.RegisterGroup(0, 4, 2);
    const auto held = pool.AcquireBlocksInBuckets(0, std::array<std::int32_t, 2>{0, 1});
    REQUIRE(held.size() == 2u);
    ShadowOccupancy shadow{pool, groups};

    // One hole in each bucket and one empty parent: six free slots in total.
    std::vector<BlockPlacementDemand> block_demands{
        {.blocks_by_bucket = {1, 1}, .any_bucket_blocks = 2, .same_bucket_pairs = 1}};
    CHECK(shadow.Fits(block_demands));
    ++block_demands[0].any_bucket_blocks;
    CHECK_FALSE(shadow.Fits(block_demands));

    // Six blocks still fail when a fixed bucket needs four of its three slots.
    block_demands[0] = {{4, 0}, 0, 1};
    CHECK_FALSE(shadow.Fits(block_demands));

    // All six slots can hold individual blocks, but three pairs need an extra
    // parent because each bucket has only three slots.
    block_demands[0] = {{0, 0}, 6, 0};
    CHECK(shadow.Fits(block_demands));
    block_demands[0] = {{0, 0}, 0, 3};
    CHECK_FALSE(shadow.Fits(block_demands));
    CHECK(pool.NumOccupiedSlots() == 2);
    CHECK(pool.NumEmptyLcmBlocks() == 1);
}

TEST_CASE("ShadowOccupancy.ConcurrentPlansHaveIndependentCapacity") {
    const CacheGroupSpec history{.cache_blocks_per_lcm_block = 2, .block_granularity = 4};
    std::vector<CacheGroup> groups;
    groups.emplace_back(history, std::make_unique<GroupAllocator>(2, 0, 1, 0), MakePrefixMatcher(history));
    BlockPool pool{2, {2}};
    pool.RegisterGroup(0, 2, 1);
    const auto held = pool.AcquireBlocks(0, 4);
    const std::vector<BlockPlacementDemand> block_demands{{.blocks_by_bucket = {2}}};
    for (int round = 0; round < 4; ++round) {
        ShadowOccupancy first{pool, groups};
        ShadowOccupancy second{pool, groups};
        ShadowOccupancy third{pool, groups};
        CHECK_FALSE(first.Fits(block_demands));
        CHECK_FALSE(second.Fits(block_demands));
        CHECK_FALSE(third.Fits(block_demands));
        first.Remove(0, held[0]->Location());
        first.Remove(0, held[1]->Location());
        CHECK(first.Fits(block_demands));
        CHECK_FALSE(second.Fits(block_demands));
        second.Remove(0, held[2]->Location());
        CHECK_FALSE(second.Fits(block_demands));
        second.Remove(0, held[3]->Location());
        CHECK(second.Fits(block_demands));
        first.Restore(0, held[0]->Location());
        CHECK_FALSE(first.Fits(block_demands));
        CHECK(second.Fits(block_demands));
        CHECK_FALSE(third.Fits(block_demands));
        CHECK(pool.NumOccupiedSlots() == 4);
    }
}

// Shadows built side by side keep separate counts while each outgrows the
// storage it starts in, their growth interleaved.
TEST_CASE("ShadowOccupancy.ConcurrentPlansKeepSeparateCountsWhileTheyGrow") {
    constexpr std::int32_t kParents = 4096;
    const CacheGroupSpec history{.cache_blocks_per_lcm_block = 1, .block_granularity = 4};
    std::vector<CacheGroup> groups;
    groups.emplace_back(history, std::make_unique<GroupAllocator>(1, 0, 1, 0), MakePrefixMatcher(history));
    BlockPool pool{kParents, {1}};
    pool.RegisterGroup(0, 1, 1);
    const auto held = pool.AcquireBlocks(0, kParents);
    REQUIRE(held.size() == static_cast<std::size_t>(kParents));
    ShadowOccupancy even{pool, groups};
    ShadowOccupancy odd{pool, groups};
    for (std::int32_t i = 0; i < kParents; i += 2) {
        even.Remove(0, held[i]->Location());
        odd.Remove(0, held[i + 1]->Location());
    }
    CHECK(even.TouchedParents() == static_cast<std::size_t>(kParents / 2));
    CHECK(odd.TouchedParents() == static_cast<std::size_t>(kParents / 2));
    const std::vector<BlockPlacementDemand> half{{.blocks_by_bucket = {kParents / 2}}};
    const std::vector<BlockPlacementDemand> more{{.blocks_by_bucket = {kParents / 2 + 1}}};
    for (const ShadowOccupancy* shadow : {&even, &odd}) {
        CHECK(shadow->Fits(half));
        CHECK_FALSE(shadow->Fits(more));
    }
    for (std::int32_t i = 0; i < kParents; i += 4) {
        even.Restore(0, held[i]->Location());
    }
    CHECK_FALSE(even.Fits(half));
    CHECK(even.Fits(std::vector<BlockPlacementDemand>{{.blocks_by_bucket = {kParents / 4}}}));
    CHECK(odd.Fits(half));
    CHECK_FALSE(odd.Fits(more));
    CHECK(pool.NumOccupiedSlots() == kParents);
}

// Two groups on one pool, some parents part full and some empty: a 4-slot
// group in two buckets and a 2-slot group.
struct MixedPackingPool {
    MixedPackingPool() : pool{12, {4, 2}} {
        const CacheGroupSpec sharded{.cache_blocks_per_lcm_block = 4, .block_granularity = 4};
        const CacheGroupSpec single{.cache_blocks_per_lcm_block = 2, .block_granularity = 4};
        groups.emplace_back(sharded, std::make_unique<GroupAllocator>(4, 0, 2, 0), MakePrefixMatcher(sharded));
        groups.emplace_back(single, std::make_unique<GroupAllocator>(2, 1, 1, 0), MakePrefixMatcher(single));
        pool.RegisterGroup(0, 4, 2);
        pool.RegisterGroup(1, 2, 1);
        const std::vector<std::int32_t> buckets{0, 0, 0, 1, 1, 0, 1, 0, 0};
        for (CacheBlockRef& block : pool.AcquireBlocksInBuckets(0, buckets)) held.emplace_back(0, std::move(block));
        for (CacheBlockRef& block : pool.AcquireBlocks(1, 5)) held.emplace_back(1, std::move(block));
    }

    BlockPool pool;
    std::vector<CacheGroup> groups;
    std::vector<std::pair<std::uint32_t, CacheBlockRef>> held;
};

// MixedDemands' entries whose fit is known without the formula.
constexpr std::size_t kMoreThanThePool = 4;
constexpr std::size_t kFitsAsThePoolIs = 5;

std::vector<std::vector<BlockPlacementDemand>> MixedDemands() {
    return {
        {{{3, 1}, 14, 0}, {{1}, 6, 0}},  // fixed buckets and any-bucket blocks
        {{{0, 0}, 20, 0}, {{0}, 9, 0}},  // any-bucket blocks only
        {{{6, 2}, 9, 3}, {{0}, 0, 2}},   // pairs
        {{{6, 6}, 4, 1}, {{3}, 5, 1}},   // all three
        {{{0, 0}, 60, 0}, {{0}, 0, 0}},  // more than the whole pool
        {{{1, 0}, 0, 0}, {{0}, 0, 0}},   // fits as the pool is
    };
}

// A Remove lowers the shortfall by at most one parent and a Restore never
// lowers it.
TEST_CASE("ShadowOccupancy.ARemoveClosesAtMostOneParentOfTheShortfall") {
    MixedPackingPool setup;
    std::size_t removes_closing_one_parent = 0;
    const std::vector<std::vector<BlockPlacementDemand>> demands = MixedDemands();
    for (std::size_t d = 0; d < demands.size(); ++d) {
        const std::vector<BlockPlacementDemand>& block_demands = demands[d];
        for (std::uint32_t seed = 0; seed < 4; ++seed) {
            INFO("demand " << d << ", seed " << seed);
            std::vector<std::size_t> order(setup.held.size());
            std::iota(order.begin(), order.end(), 0);
            std::mt19937 random(seed);
            std::ranges::shuffle(order, random);
            ShadowOccupancy shadow{setup.pool, setup.groups};
            const std::int64_t initial = shadow.ParentShortfall(block_demands);
            if (d == kFitsAsThePoolIs) {
                // An empty parent takes the one bucket-0 block.
                CHECK(initial == 0);
            }
            std::int64_t shortfall = initial;
            for (const std::size_t i : order) {
                shadow.Remove(setup.held[i].first, setup.held[i].second->Location());
                const std::int64_t next = shadow.ParentShortfall(block_demands);
                REQUIRE(next >= std::max<std::int64_t>(shortfall - 1, 0));
                removes_closing_one_parent += next == shortfall - 1 ? 1 : 0;
                shortfall = next;
            }
            if (d == kMoreThanThePool) {
                // 60 blocks of a 4-slot group need 15 parents; the pool has 12.
                CHECK(shortfall == 3);
            }
            std::ranges::shuffle(order, random);
            for (const std::size_t i : order) {
                shadow.Restore(setup.held[i].first, setup.held[i].second->Location());
                const std::int64_t next = shadow.ParentShortfall(block_demands);
                REQUIRE(next >= shortfall);
                shortfall = next;
            }
            // Every block is back: the pool's own shortfall again.
            CHECK(shortfall == initial);
        }
    }
    CHECK(removes_closing_one_parent > 0u);
    CHECK(setup.pool.NumOccupiedSlots() == 14);
}

// Selection stops after the first selection the demand fits after -- one
// that removes no block, one or several -- and fails once they run out.
TEST_CASE("CacheEvictionPlan.SelectionStopsAtTheFirstSelectionAfterWhichTheDemandFits") {
    MixedPackingPool setup;
    const std::vector<std::vector<std::size_t>> scripts{
        {1, 1, 0, 1, 1, 1, 2, 1, 1, 1, 1, 0, 1, 1, 1},
        {1, 0, 3, 1, 2, 0, 1, 4, 1, 1},
    };
    std::set<std::optional<std::size_t>> stops;
    for (int permutation = 0; permutation < 4; ++permutation) {
        // Fixed removal orders: as held, reversed, rotated and interleaved.
        std::vector<std::size_t> order(setup.held.size());
        std::iota(order.begin(), order.end(), 0);
        if (permutation == 1) std::ranges::reverse(order);
        if (permutation == 2) std::ranges::rotate(order, order.begin() + static_cast<std::ptrdiff_t>(order.size() / 2));
        if (permutation == 3) std::ranges::stable_partition(order, [](std::size_t i) { return i % 2 == 0; });
        for (const std::vector<std::size_t>& removed_per_selection : scripts) {
            for (const std::vector<BlockPlacementDemand>& block_demands : MixedDemands()) {
                INFO(permutation);
                // Reference: ask the fit after every selection.
                ShadowOccupancy reference{setup.pool, setup.groups};
                std::optional<std::size_t> fits_after;
                std::size_t next_block = 0;
                for (std::size_t selection = 0;; ++selection) {
                    if (reference.Fits(block_demands)) {
                        fits_after = selection;
                        break;
                    }
                    if (selection == removed_per_selection.size()) break;
                    for (std::size_t k = 0; k < removed_per_selection[selection]; ++k, ++next_block) {
                        const auto& [group_id, block] = setup.held[order[next_block]];
                        reference.Remove(group_id, block->Location());
                    }
                }
                stops.insert(fits_after);
                CacheEvictionPlan plan{setup.pool, setup.groups};
                std::size_t selections = 0;
                next_block = 0;
                const bool fits = plan.SelectUntilFits(block_demands, [&] {
                    if (selections == removed_per_selection.size()) return false;
                    for (std::size_t k = 0; k < removed_per_selection[selections]; ++k, ++next_block) {
                        const auto& [group_id, block] = setup.held[order[next_block]];
                        plan.Remove(group_id, block->Location());
                    }
                    ++selections;
                    return true;
                });
                CHECK(fits == fits_after.has_value());
                CHECK(selections == fits_after.value_or(removed_per_selection.size()));
                CHECK(plan.Fits(block_demands) == fits);
            }
        }
    }
    {
        INFO("the demands stop at many different selections");
        CHECK(stops.size() > 4u);
    }
}

TEST_CASE("ShadowOccupancy.OnlyRetainedTailsFundNewBlocksAndRestoringVictimsUndoesTheCredit") {
    const CacheGroupSpec history{.cache_blocks_per_lcm_block = 1, .block_granularity = 4};
    std::vector<CacheGroup> groups;
    groups.emplace_back(history, std::make_unique<GroupAllocator>(1, 0, 1, 0), MakePrefixMatcher(history));
    BlockPool host{2, {4}, HostTailConfig{.group = 0, .parts = 2, .tail_slots_per_parent = 6}};
    const auto blocks = host.AcquireBlocks(0, 3);
    REQUIRE(blocks.size() == 3);
    std::vector<std::int32_t> ids;
    for (const auto& block : blocks) ids.push_back(host.ResolveCacheBlockId(0, block->Location()));
    const auto& tails = host.HostTails();
    tails->Report(tails->BeginWrite(ids), {0, 0, 1, 0, 0, 1});
    tails->Commit(ids);
    const std::vector<BlockPlacementDemand> demand{{.blocks_by_bucket = {3}}};
    CacheEvictionPlan plan{host, groups};
    CHECK_FALSE(plan.Fits(demand));
    std::size_t next = 0;
    const bool fits = plan.SelectUntilFits(demand, [&] {
        if (next == blocks.size()) return false;
        plan.Remove(0, blocks[next++]->Location());
        return true;
    });
    REQUIRE(fits);
    CHECK(next == 3);
    plan.Restore(0, blocks[0]->Location());
    CHECK(plan.Fits(demand));
    plan.Restore(0, blocks[1]->Location());
    CHECK_FALSE(plan.Fits(demand));
    CHECK(tails->Occupied() == 2);
}

TEST_CASE("ShadowOccupancy.HostPlacementAndTrialAgreeAcrossSpillReuseAndRollback") {
    const CacheGroupSpec spec{.cache_blocks_per_lcm_block = 1, .block_granularity = 4};
    std::vector<CacheGroup> groups;
    for (std::uint32_t group = 0; group < 2; ++group)
        groups.emplace_back(spec, std::make_unique<GroupAllocator>(1, group, 1, 0), MakePrefixMatcher(spec));
    BlockPool pool{4, {3, 1}, HostTailConfig{.group = 0, .parts = 2, .tail_slots_per_parent = 4}};
    auto kv = pool.AcquireBlocks(0, 3);
    REQUIRE(kv.size() == 3u);
    auto other = pool.AcquireBlock(1);
    REQUIRE(other);
    std::vector<std::int32_t> ids;
    for (const auto& ref : kv) ids.push_back(pool.ResolveCacheBlockId(0, ref->Location()));
    const auto& tails = pool.HostTails();
    tails->Report(tails->BeginWrite(ids), {1, 1, 1, 1, 1, 0});
    tails->Commit(ids);
    REQUIRE(pool.NumOccupiedBlocks() == 4);
    REQUIRE(pool.NumOccupiedSlots() == 9);

    // The last KV owns the only spill in the second overflow parent.
    const std::vector<BlockPlacementDemand> demand{{.blocks_by_bucket = {1}}, {.blocks_by_bucket = {0}}};
    const auto victim = kv.back()->Location();
    ShadowOccupancy shadow{pool, groups};
    CHECK_FALSE(shadow.Fits(demand));
    shadow.Remove(0, victim);
    CHECK(shadow.Fits(demand));
    shadow.Restore(0, victim);
    CHECK_FALSE(shadow.Fits(demand));
    const std::array<std::int32_t, 1> bucket{0};
    CHECK(pool.AcquireBlocksInBuckets(0, bucket).empty());
    shadow.Remove(0, victim);
    REQUIRE(shadow.Fits(demand));
    kv.pop_back();
    CHECK(pool.NumAvailableSlots(0) == 1);
    auto next = pool.AcquireBlocksInBuckets(0, bucket);
    REQUIRE(next.size() == 1u);
    CHECK(pool.NumEmptyLcmBlocks() == 0);
    CHECK(pool.NumOccupiedBlocks() == 4);
    CHECK(tails->Occupied() == 6u);
}

TEST_CASE("ShadowOccupancy.RemovingOneKvCanReleaseSeveralParentsAndUndoAllOfThem") {
    const CacheGroupSpec history{.cache_blocks_per_lcm_block = 1, .block_granularity = 4};
    std::vector<CacheGroup> groups;
    groups.emplace_back(history, std::make_unique<GroupAllocator>(1, 0, 1, 0), MakePrefixMatcher(history));
    BlockPool host{60, {1}, HostTailConfig{.group = 0, .parts = 2, .tail_slots_per_parent = 1}};
    auto live = host.AcquireBlocks(0, 20);
    REQUIRE(live.size() == 20);
    std::vector<std::int32_t> ids;
    for (const auto& ref : live) ids.push_back(host.ResolveCacheBlockId(0, ref->Location()));
    const auto& tails = host.HostTails();
    tails->Report(tails->BeginWrite(ids), std::vector<std::uint8_t>(40, 1));
    tails->Commit(ids);
    std::vector<BlockPlacementDemand> demand{{.blocks_by_bucket = {1}}};
    ShadowOccupancy shadow{host, groups};
    CHECK(shadow.ParentShortfall(demand) == 3);
    CHECK(shadow.RemovalShortfall(demand) == 1);
    shadow.Remove(0, live.front()->Location());
    CHECK(shadow.Fits(demand));

    CacheEvictionPlan plan{host, groups};
    std::size_t next = 0;
    const bool fits = plan.SelectUntilFits(demand, [&] {
        if (next == live.size()) return false;
        plan.Remove(0, live[next++]->Location());
        return true;
    });
    REQUIRE(fits);
    CHECK(next == 1);
    for (std::size_t i = next; i < live.size(); ++i) plan.Remove(0, live[i]->Location());
    demand[0].blocks_by_bucket[0] = 20;
    CHECK(plan.Fits(demand));
    for (const auto& ref : live) {
        plan.Restore(0, ref->Location());
        CHECK_FALSE(plan.Fits(demand));
        --demand[0].blocks_by_bucket[0];
        CHECK(plan.Fits(demand));
    }
    CHECK(host.NumEmptyLcmBlocks() == 0);
    CHECK(tails->Occupied() == 40);
}

TEST_CASE("ShadowOccupancy.AReleasedHostParentCannotAlsoLeaveHistorySlotsBehind") {
    const CacheGroupSpec history{.cache_blocks_per_lcm_block = 6, .block_granularity = 4};
    const CacheGroupSpec state{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0};
    std::vector<CacheGroup> groups;
    groups.emplace_back(history, std::make_unique<GroupAllocator>(6, 0, 1, 0), MakePrefixMatcher(history));
    groups.emplace_back(state, std::make_unique<GroupAllocator>(1, 1, 1, 0), MakePrefixMatcher(state));
    BlockPool host{1, {8, 1}};
    host.RegisterGroup(0, 8, 1);
    host.RegisterGroup(1, 1, 1);
    const CacheBlockRef held = host.AcquireBlock(0);
    REQUIRE(held);
    ShadowOccupancy shadow{host, groups};
    shadow.Remove(0, held->Location());

    const std::vector<BlockPlacementDemand> mixed{{.blocks_by_bucket = {2}}, {.blocks_by_bucket = {1}}};
    const std::vector<BlockPlacementDemand> history_only{{.blocks_by_bucket = {8}}, {.blocks_by_bucket = {0}}};
    const std::vector<BlockPlacementDemand> state_only{{.blocks_by_bucket = {0}}, {.blocks_by_bucket = {1}}};
    CHECK_FALSE(shadow.Fits(mixed));
    CHECK(shadow.Fits(history_only));
    CHECK(shadow.Fits(state_only));
    CHECK(host.NumEmptyLcmBlocks() == 0);  // The plan has not mutated storage.
}

TEST_CASE("HostPacking.ABlockIdUsesTheOwningPoolsPacking") {
    GroupAllocator allocator{4, 0, 2, 0};
    BlockPool device{2, {4}};
    BlockPool host{2, {6}};
    device.RegisterGroup(0, 4, 2);
    host.RegisterGroup(0, 6, 2);
    const std::vector<std::int32_t> buckets{0, 1, 0, 1, 0, 1, 0, 1};
    const auto device_blocks = device.AcquireBlocksInBuckets(0, std::span{buckets}.first(6));
    const auto host_blocks = host.AcquireBlocksInBuckets(0, buckets);
    REQUIRE(device_blocks.size() == 6);
    REQUIRE(host_blocks.size() == 8);
    CHECK(allocator.ResolveCacheBlockId(*device_blocks.back()) == 6);
    CHECK(allocator.ResolveCacheBlockId(*host_blocks.back()) == 8);
    CHECK(host_blocks.back()->Location().lcm_block_id == 2);
    CHECK(host_blocks.back()->Location().slot_index == 1);
    CHECK((allocator.ResolveCacheBlockId(*host_blocks.back()) - 1) % 2 == 1);

    // Both pools use parent 2, but their first child IDs differ. Holes and
    // a return to the Device pool must preserve every logical table slot.
    BlockTable table = BlockTable::FromBlocks(
        /*group_id=*/0, {device_blocks[4], device_blocks[5], {}, host_blocks[6], host_blocks[7], device_blocks[5]}, 0);
    CHECK(allocator.BlockTablePageIds(table) == (std::vector<std::int32_t>{5, 6, 0, 7, 8, 6}));
    allocator.ReclaimExpired(device, table, 2);
    CHECK(allocator.BlockTablePageIds(table) == (std::vector<std::int32_t>{0, 0, 0, 7, 8, 6}));
}

TEST_CASE("BlockTableAccounting.ReleasedPrefixesAndSharedParentsCountOnce") {
    BlockPool device{4, {4}};
    const std::vector specs{CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                                           .sliding_window = 4,
                                           .cache_blocks_per_lcm_block = 4,
                                           .block_granularity = 4}};
    auto coordinator =
        MakeCoordinator(specs, 4, device, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    const auto blocks = device.AcquireBlocks(0, 8);
    REQUIRE(blocks.size() == 8u);
    std::vector<BlockTable> first{BlockTable::FromBlocks(/*group_id=*/0, {blocks.begin(), blocks.begin() + 7}, 0)};
    std::vector<BlockTable> second{
        BlockTable::FromBlocks(/*group_id=*/0, {blocks[0], {}, {}, {}, {}, {}, {}, blocks[7]}, 0)};
    const std::vector<std::span<const BlockTable>> requests{first, second};
    coordinator.Allocator(0).ReclaimExpired(device, first[0], 6);
    CHECK(coordinator.CountActiveLcmBlocks(requests) == 2);
    coordinator.Allocator(0).ReclaimExpired(device, second[0], 7);
    CHECK(coordinator.CountActiveLcmBlocks(requests) == 1);
    coordinator.Allocator(0).ReclaimExpired(device, first[0], 7);
    CHECK(coordinator.CountActiveLcmBlocks(requests) == 1);
    coordinator.Allocator(0).ReclaimExpired(device, second[0], 8);
    CHECK(coordinator.CountActiveLcmBlocks(requests) == 0);
    {
        INFO("the retained copies still occupy the pool");
        CHECK(device.NumEmptyLcmBlocks() == 2);
    }
}

// CacheCoordinator::NumActiveLcmBlocks() (the ActiveParents O(1) gauge) must
// always agree with CacheCoordinator::CountActiveLcmBlocks() (the reference
// walk) over every request table set still live through the coordinator.
// Each test below checks both against a hand-derived expectation.

TEST_CASE("BlockTableAccounting.AdmissionCountsDistinctParentsAndFreeDropsThem") {
    BlockPool pool(8, {1});
    const std::vector specs{CacheGroupSpec{.cache_blocks_per_lcm_block = 1, .block_granularity = 4}};
    auto coordinator =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    std::vector<BlockTable> tables(1);
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/12));  // 3 blocks, 3 distinct parents
    const std::vector<std::span<const BlockTable>> live{tables};
    CHECK(coordinator.NumActiveLcmBlocks() == 3);
    CHECK(coordinator.CountActiveLcmBlocks(live) == 3);

    coordinator.Free(tables);
    CHECK(coordinator.NumActiveLcmBlocks() == 0);
    CHECK(coordinator.CountActiveLcmBlocks(live) == 0);
}

TEST_CASE("BlockTableAccounting.SharedPrefixParentsCountOnceAcrossRequests") {
    BlockPool pool(8, {1});
    const std::vector specs{CacheGroupSpec{.cache_blocks_per_lcm_block = 1, .block_granularity = 4}};
    auto coordinator =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    const std::vector<std::string> ch = ContentHashesFor({{0, 0, 0, 0}, {1, 1, 1, 1}});

    std::vector<BlockTable> a(1);
    REQUIRE(AdmitForTest(coordinator, a, /*num_tokens=*/8));  // 2 fresh blocks
    CacheFullBlocksForTest(coordinator, a, ch);
    CHECK(coordinator.NumActiveLcmBlocks() == 2);

    PrefixProbe prefix = coordinator.Prober().ProbePrefix(ch);
    REQUIRE(prefix.device.num_common_tokens == 8);
    std::vector<BlockTable> b(1);
    const bool admitted = AdmitForTest(coordinator, b, std::move(prefix), GroupDemand{}).has_value();
    REQUIRE(admitted);  // prefix hit, no new blocks
    REQUIRE(b[0].NumBlocks() == 2);

    // a and b share the same two cache blocks (hence the same two parents):
    // the gauge and the reference walk over both live tables must still
    // read 2, not 4.
    const std::vector<std::span<const BlockTable>> live_both{a, b};
    CHECK(coordinator.NumActiveLcmBlocks() == 2);
    CHECK(coordinator.CountActiveLcmBlocks(live_both) == 2);

    coordinator.Free(a);
    const std::vector<std::span<const BlockTable>> live_b{b};
    {
        INFO("b still owns the shared parents");
        CHECK(coordinator.NumActiveLcmBlocks() == 2);
    }
    CHECK(coordinator.CountActiveLcmBlocks(live_b) == 2);

    coordinator.Free(b);
    CHECK(coordinator.NumActiveLcmBlocks() == 0);
}

TEST_CASE("BlockTableAccounting.PackedParentSharedByTwoRequestsCountsOnce") {
    // One LCM parent packs 2 cache blocks; two different requests each take
    // one, filling the parent between them.
    BlockPool pool(1, {2});
    const std::vector specs{CacheGroupSpec{.cache_blocks_per_lcm_block = 2, .block_granularity = 4}};
    auto coordinator =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    std::vector<BlockTable> a(1);
    REQUIRE(AdmitForTest(coordinator, a, /*num_tokens=*/4));  // 1 block
    CHECK(coordinator.NumActiveLcmBlocks() == 1);

    std::vector<BlockTable> b(1);
    REQUIRE(AdmitForTest(coordinator, b, /*num_tokens=*/4));  // the parent's other slot
    {
        INFO("the one parent is shared by a and b");
        CHECK(coordinator.NumActiveLcmBlocks() == 1);
    }
    const std::vector<std::span<const BlockTable>> live{a, b};
    CHECK(coordinator.CountActiveLcmBlocks(live) == 1);

    coordinator.Free(a);
    {
        INFO("b still occupies the parent");
        CHECK(coordinator.NumActiveLcmBlocks() == 1);
    }

    coordinator.Free(b);
    CHECK(coordinator.NumActiveLcmBlocks() == 0);
}

TEST_CASE("BlockTableAccounting.CoordinatorReclaimExpiredDropsSlidOutParents") {
    BlockPool pool(8, {1});
    const std::vector specs{CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                                           .sliding_window = 4,
                                           .cache_blocks_per_lcm_block = 1,
                                           .block_granularity = 4}};
    auto coordinator =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    std::vector<BlockTable> tables(1);
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/20));  // 5 blocks
    const std::vector<std::span<const BlockTable>> live{tables};
    CHECK(coordinator.NumActiveLcmBlocks() == 5);
    CHECK(coordinator.CountActiveLcmBlocks(live) == 5);

    // skipped = num_computed_tokens - sliding_window + 1 = 20 - 4 + 1 = 17;
    // 17 / block_granularity(4) = 4 pages expire, leaving 1 live block.
    coordinator.ReclaimExpired(tables, /*num_computed_tokens=*/20);
    CHECK(coordinator.NumActiveLcmBlocks() == 1);
    CHECK(coordinator.CountActiveLcmBlocks(live) == 1);

    coordinator.Free(tables);
    CHECK(coordinator.NumActiveLcmBlocks() == 0);
}

TEST_CASE("BlockTableAccounting.CopyMoveAndScopeExitTrackActiveParents") {
    // The pool must outlive every table built against it.
    BlockPool pool(8, {1});
    const std::vector specs{CacheGroupSpec{.cache_blocks_per_lcm_block = 1, .block_granularity = 4}};
    auto coordinator =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    std::vector<BlockTable> tables(1);
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/8));  // 2 blocks
    CHECK(coordinator.NumActiveLcmBlocks() == 2);

    {
        std::vector<BlockTable> copy = tables;  // NOLINT(performance-unnecessary-copy-initialization)
        {
            INFO("a copy shares its source's parents, counted once");
            CHECK(coordinator.NumActiveLcmBlocks() == 2);
        }
    }
    {
        INFO("dropping the copy leaves the original counted");
        CHECK(coordinator.NumActiveLcmBlocks() == 2);
    }

    std::vector<BlockTable> moved = std::move(tables);
    {
        INFO("a move transfers the count, it does not change it");
        CHECK(coordinator.NumActiveLcmBlocks() == 2);
    }

    {
        std::vector<BlockTable> scoped = std::move(moved);
        CHECK(coordinator.NumActiveLcmBlocks() == 2);
    }
    {
        INFO("a filled table going out of scope without Free still decrements the gauge");
        CHECK(coordinator.NumActiveLcmBlocks() == 0);
    }
}

TEST_CASE("BlockTableAccounting.FromBlocksTableCountsNowhere") {
    BlockPool pool(8, {1});
    const std::vector specs{CacheGroupSpec{.cache_blocks_per_lcm_block = 1, .block_granularity = 4}};
    auto coordinator =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    const auto blocks = pool.AcquireBlocks(0, 2);
    REQUIRE(blocks.size() == 2u);
    CHECK(coordinator.NumActiveLcmBlocks() == 0);
    {
        BlockTable table = BlockTable::FromBlocks(/*group_id=*/0, blocks, 0);
        {
            INFO("a table built outside the allocator counts nowhere");
            CHECK(coordinator.NumActiveLcmBlocks() == 0);
        }
    }
    CHECK(coordinator.NumActiveLcmBlocks() == 0);
}

TEST_CASE("BlockTableAccounting.ATableIsBoundBeforeItHoldsABlock") {
    BlockPool pool(8, {1});
    ActiveParents parents{pool};
    const auto blocks = pool.AcquireBlocks(/*group_id=*/0, /*num=*/2);
    REQUIRE(blocks.size() == 2u);
    BlockTable table = BlockTable::FromBlocks(/*group_id=*/0, blocks, 0);
    CHECK_THROWS_AS(table.CountActiveParentsIn(&parents), std::runtime_error);
    {
        INFO("a rejected binding counts nothing");
        CHECK(parents.Count() == 0);
    }
}

TEST_CASE("BlockTableAccountingDeathTest.AParentRefRejectsABlockOfAnotherPool") {
    BlockPool pool(8, {1});
    BlockPool other_pool(8, {1});
    ActiveParents parents{pool};
    const CacheBlockRef block = other_pool.AcquireBlock(/*group_id=*/0);
    REQUIRE(block);
    scheduler_test::CheckDeath(
        [&] {
            // The default logger writes to stdout; the death test reads stderr.
            spdlog::set_default_logger(spdlog::stderr_color_mt("fatal-check-test"));
            [[maybe_unused]] const ParentRef ref(&parents, block);
        },
        "a bound table holds a block of another pool");
}

TEST_CASE("BlockTableAccounting.PublicationDedupeReplacesLosingTableBlockInPlace") {
    // A and B are each admitted with their own fresh blocks for the same two
    // pages (AdmitForTest's num_tokens overload probes an empty hash list, so
    // neither gets a prefix hit). A publishes first and becomes canonical;
    // when B publishes the same hashes, PrefixCacheIndex::Register replaces
    // B's blocks with A's canonical ones in place
    // (BlockTable::PublishWindow / RegisterFullBlocks), and BlockTable::refresh
    // re-derives B's slots' page ids and ParentRefs from the swapped blocks.
    BlockPool pool(8, {1});
    const std::vector specs{CacheGroupSpec{.cache_blocks_per_lcm_block = 1, .block_granularity = 4}};
    auto coordinator =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    const std::vector<std::string> ch = ContentHashesFor({{0, 0, 0, 0}, {1, 1, 1, 1}});

    std::vector<BlockTable> a(1);
    REQUIRE(AdmitForTest(coordinator, a, /*num_tokens=*/8));  // 2 fresh blocks
    std::vector<BlockTable> b(1);
    REQUIRE(AdmitForTest(coordinator, b, /*num_tokens=*/8));  // 2 more fresh blocks, distinct from a's

    const std::vector<std::span<const BlockTable>> live{a, b};
    {
        INFO("a and b each hold 2 distinct fresh parents");
        CHECK(coordinator.NumActiveLcmBlocks() == 4);
    }
    CHECK(coordinator.CountActiveLcmBlocks(live) == 4);
    const std::vector<std::int32_t> a_ids = coordinator.Allocator(0).BlockTablePageIds(a[0]);
    const std::vector<std::int32_t> b_ids_before = coordinator.Allocator(0).BlockTablePageIds(b[0]);
    {
        INFO("a and b start on different physical blocks");
        CHECK(a_ids != b_ids_before);
    }
    const std::int32_t empty_before = pool.NumEmptyLcmBlocks();

    CacheFullBlocksForTest(coordinator, a, ch);  // a's blocks become the canonical entries
    CacheFullBlocksForTest(coordinator, b, ch);  // b dedupes against a's canonical blocks

    const std::vector<std::int32_t> b_ids_after = coordinator.Allocator(0).BlockTablePageIds(b[0]);
    {
        INFO("the dedupe must have swapped b's slots onto a's blocks");
        REQUIRE(b_ids_after == a_ids);
    }

    {
        INFO("b's slots now share a's 2 parents instead of owning 2 more");
        CHECK(coordinator.NumActiveLcmBlocks() == 2);
    }
    CHECK(coordinator.CountActiveLcmBlocks(live) == 2);
    {
        INFO("b's replaced fresh blocks returned to the pool");
        CHECK(pool.NumEmptyLcmBlocks() == empty_before + 2);
    }

    coordinator.Free(a);
    {
        INFO("b still holds the shared canonical parents");
        CHECK(coordinator.NumActiveLcmBlocks() == 2);
    }
    coordinator.Free(b);
    CHECK(coordinator.NumActiveLcmBlocks() == 0);
}

// Restore only binds the rebuilt tables to active_parents_ at the top of
// CacheCoordinator::Restore (the CountActiveParentsIn loop over `demands`).
// NumActiveLcmBlocks() is the O(1) gauge that loop feeds; CountActiveLcmBlocks
// walks the live tables directly and does not depend on that binding. If the
// binding loop were ever dropped, the gauge would read 0 after a restore
// while the reference walk still read the real block count.
TEST_CASE("BlockTableAccounting.RestoreRebindsTheRebuiltTablesToTheActiveParentsGauge") {
    BlockPool pool(8, {1});
    BlockPool host_pool(8, {1});
    BlockPool snapshot_pool(8, {1});
    const std::vector specs{CacheGroupSpec{.cache_blocks_per_lcm_block = 1, .block_granularity = 4}};
    auto coordinator =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, &snapshot_pool,
                        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    std::vector<BlockTable> tables(1);
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/12));  // 3 blocks, 3 distinct parents
    CHECK(coordinator.NumActiveLcmBlocks() == 3);

    auto image = coordinator.TakeImage(tables, /*num_tokens=*/12, std::vector<std::vector<ImageSlot>>(1));
    REQUIRE(image);
    image->store_pairs.clear();
    coordinator.Free(tables);
    {
        INFO("the retracted request's parents are released");
        CHECK(coordinator.NumActiveLcmBlocks() == 0);
    }

    std::vector<BlockTable> restored(1);
    std::vector<GroupDemand> demands{{.table = &restored[0], .extent = DenseGrowth{0}, .reserve_tokens = 0}};
    const AdmissionOutcome restore = coordinator.Restore(image->image, demands, /*copy_in_point=*/std::nullopt,
                                                         CacheCoordinatorTestAccess::NextAccessEpoch(coordinator));
    REQUIRE(std::holds_alternative<AdmissionResult>(restore));
    REQUIRE(restored[0].NumBlocks() == 3);

    const std::vector<std::span<const BlockTable>> live{restored};
    {
        INFO("the restored table really holds 3 distinct parents");
        CHECK(coordinator.CountActiveLcmBlocks(live) == 3);
    }
    {
        INFO(
            "Restore must rebind the rebuilt table's slots to active_parents_, "
            "the same way Admit does, or the gauge drifts from the reference walk");
        CHECK(coordinator.NumActiveLcmBlocks() == 3);
    }

    coordinator.Free(restored);
    CHECK(coordinator.NumActiveLcmBlocks() == 0);
}

TEST_CASE("HostPacking.SnapshotAdmissionCountsTheSnapshotPoolsChildren") {
    for (const std::int32_t host_packing : {2, 6}) {
        BlockPool device{2, {4}};
        BlockPool snapshots{1, {host_packing}};
        const std::vector specs{CacheGroupSpec{.cache_blocks_per_lcm_block = 4, .block_granularity = 2}};
        auto coordinator = MakeCoordinator(specs, /*prefix_granularity=*/2, device, /*enable_l3_storage=*/false,
                                           /*host_pool=*/nullptr, /*disk_pool=*/nullptr, &snapshots,
                                           /*stream_device_cache_to_host=*/false,
                                           /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
        const std::int32_t blocks = host_packing == 2 ? 3 : 5;
        const std::int32_t tokens = blocks * 2;
        std::vector<BlockTable> tables{BlockTable::FromBlocks(/*group_id=*/0, device.AcquireBlocks(0, blocks), 0)};
        const std::vector<std::vector<ImageSlot>> host_slots(1);
        const bool fits = blocks <= host_packing;
        CHECK(coordinator.SnapshotPoolHolds(tables, tokens, host_slots) == fits);
        CHECK(snapshots.NumEmptyLcmBlocks() == 1);
        auto image = coordinator.TakeImage(tables, tokens, host_slots);
        REQUIRE(image.has_value() == fits);
        if (fits) {
            CHECK(std::ssize(image->store_pairs) == blocks);
            CHECK(snapshots.NumOccupiedSlots() == blocks);
        } else {
            CHECK(snapshots.NumEmptyLcmBlocks() == 1);
            CHECK(snapshots.NumOccupiedSlots() == 0);
        }
    }
}

}  // namespace
}  // namespace tokenspeed::test
