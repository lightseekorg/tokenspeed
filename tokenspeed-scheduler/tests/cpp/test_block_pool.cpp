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

#include <algorithm>
#include <array>
#include <deque>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <random>
#include <stdexcept>
#include <tuple>
#include <vector>

#include <spdlog/sinks/stdout_color_sinks.h>

#include "cache/core/block_placement_demand.h"
#include "cache/core/block_pool.h"

namespace tokenspeed::test {
namespace {

template <class T>
concept HasCacheIndex = requires(T& value) { value.ContainsCachedBlock("key"); };

static_assert(!HasCacheIndex<BlockPool>);

// Reference implementations of what the pool's occupancy index answers in
// constant time, written the way the pool used to: by walking every LCM block.
// The pool must agree with them after any sequence of acquires and releases.
std::int32_t FreeSlotsInGroupByScan(const BlockPool& pool, std::uint32_t group_id, std::int32_t packing) {
    std::int32_t free_slots = 0;
    for (std::int32_t parent_id = 1; parent_id <= pool.NumLcmBlocks(); ++parent_id) {
        if (pool.BoundGroup(parent_id) == group_id) {
            free_slots += packing - pool.OccupiedCount(parent_id);
        }
    }
    return free_slots;
}

std::int32_t OccupiedSlotsByScan(const BlockPool& pool) {
    std::int32_t occupied = 0;
    for (std::int32_t parent_id = 1; parent_id <= pool.NumLcmBlocks(); ++parent_id) {
        occupied += pool.OccupiedCount(parent_id);
    }
    return occupied;
}

std::int32_t MinimumParentOccupancyByScan(const BlockPool& pool, std::uint32_t group_id, std::int32_t packing) {
    std::int32_t minimum = packing;
    for (std::int32_t parent_id = 1; parent_id <= pool.NumLcmBlocks(); ++parent_id) {
        if (pool.BoundGroup(parent_id) == group_id) {
            minimum = std::min(minimum, pool.OccupiedCount(parent_id));
        }
    }
    return minimum;
}

// The placement order the removed full-pool scan produced: parents already
// bound to the group, densest first with the lowest id breaking a tie, each
// contributing its free slots in ascending slot order.
std::vector<CacheBlockLocation> PlanInBoundParentsByScan(const BlockPool& pool, std::uint32_t group_id,
                                                         std::int32_t packing, std::size_t count) {
    std::vector<std::int32_t> parent_ids;
    for (std::int32_t parent_id = 1; parent_id <= pool.NumLcmBlocks(); ++parent_id) {
        if (pool.BoundGroup(parent_id) == group_id && pool.OccupiedCount(parent_id) < packing) {
            parent_ids.push_back(parent_id);
        }
    }
    std::ranges::sort(parent_ids, [&pool](std::int32_t lhs, std::int32_t rhs) {
        const std::int32_t lhs_occupied = pool.OccupiedCount(lhs);
        const std::int32_t rhs_occupied = pool.OccupiedCount(rhs);
        return lhs_occupied != rhs_occupied ? lhs_occupied > rhs_occupied : lhs < rhs;
    });

    std::vector<CacheBlockLocation> locations;
    for (std::int32_t parent_id : parent_ids) {
        for (std::int32_t slot = 0; slot < packing && locations.size() < count; ++slot) {
            const CacheBlockLocation location{.lcm_block_id = parent_id, .slot_index = slot};
            if (!pool.IsOccupied(location)) {
                locations.push_back(location);
            }
        }
        if (locations.size() == count) {
            break;
        }
    }
    return locations;
}

std::vector<CacheBlockLocation> LocationsOf(const std::vector<CacheBlockRef>& blocks) {
    std::vector<CacheBlockLocation> locations;
    locations.reserve(blocks.size());
    for (const CacheBlockRef& block : blocks) {
        locations.push_back(block->Location());
    }
    return locations;
}

TEST_CASE("BlockPoolTest.ConstructsExactlyRequestedLcmBlocks") {
    BlockPool pool(8, {4});
    CHECK(pool.NumLcmBlocks() == 8);
    CHECK(pool.NumEmptyLcmBlocks() == 8);
    CHECK(pool.NumFreeSlots(/*group_id=*/0) == 0);
}

TEST_CASE("BlockPoolTest.GroupWithoutPlacementReportsFatalInvariant") {
    scheduler_test::CheckDeath(
        [&] {
            spdlog::set_default_logger(spdlog::stderr_color_mt("fatal-check-test"));
            BlockPool pool(1, {1});
            (void)pool.AcquireBlock(/*group_id=*/1);
        },
        "group id has no placement in this pool");
}

TEST_CASE("BlockPoolTest.MaintainsFreeSlotsAcrossOccupancyTransitions") {
    BlockPool pool(2, {3});

    CacheBlockRef first = pool.AcquireBlock(/*group_id=*/0);
    REQUIRE(first);
    CHECK(pool.NumEmptyLcmBlocks() == 1);
    CHECK(pool.NumFreeSlots(/*group_id=*/0) == 2);

    CacheBlockRef second = pool.AcquireBlock(/*group_id=*/0);
    REQUIRE(second);
    CHECK(pool.NumEmptyLcmBlocks() == 1);
    CHECK(pool.NumFreeSlots(/*group_id=*/0) == 1);

    first.reset();
    CHECK(pool.NumEmptyLcmBlocks() == 1);
    CHECK(pool.NumFreeSlots(/*group_id=*/0) == 2);

    second.reset();
    CHECK(pool.NumEmptyLcmBlocks() == 2);
    CHECK(pool.NumFreeSlots(/*group_id=*/0) == 0);
}

TEST_CASE("BlockPoolTest.DestroyWithLiveReferenceReportsFatalInvariant") {
    scheduler_test::CheckDeath(
        [&] {
            spdlog::set_default_logger(spdlog::stderr_color_mt("fatal-check-test"));
            auto pool = std::make_unique<BlockPool>(1, std::vector<std::int32_t>{1});
            CacheBlockRef ref = pool->AcquireBlock(/*group_id=*/0);
            pool.reset();
        },
        "BlockPool destroyed with live block references");
}

TEST_CASE("BlockPoolTest.ReleaseCountsFollowLastOwnersAndParentRebinding") {
    BlockPool pool(1, {2, 1});
    auto first = pool.AcquireBlock(0);
    auto second = pool.AcquireBlock(0);
    auto pinned = first;
    first.reset();
    CHECK(pool.Released(0).child_slots == 0u);
    second.reset();
    CHECK(pool.Released(0).child_slots == 1u);
    CHECK(pool.Released(0).parents == 0u);
    pinned.reset();
    CHECK(pool.Released(0).child_slots == 2u);
    CHECK(pool.Released(0).parents == 1u);
    auto rebound = pool.AcquireBlock(1);
    REQUIRE(rebound);
    CHECK(pool.Released(1).child_slots == 0u);
    rebound.reset();
    CHECK(pool.Released(1).child_slots == 1u);
    CHECK(pool.Released(1).parents == 1u);
    CHECK(pool.Released(0).parents == 1u);
}

TEST_CASE("BlockPoolTest.KOneBatchAcquireIsAllOrNothing") {
    BlockPool pool(3, {1});
    auto blocks = pool.AcquireBlocks(/*group_id=*/0, /*num=*/4);
    CHECK(blocks.empty());
    CHECK(pool.NumOccupiedSlots() == 0);

    blocks = pool.AcquireBlocks(/*group_id=*/0, /*num=*/3);
    CHECK(blocks.size() == 3u);
    CHECK(pool.NumEmptyLcmBlocks() == 0);
}

TEST_CASE("BlockPoolLcmPlacementTest.EmptyParentBindsToGroupOnFirstChild") {
    BlockPool pool(3, {2});
    CacheBlockRef first = pool.AcquireBlock(/*group_id=*/0);

    REQUIRE(first);
    CHECK(first->Location() == (CacheBlockLocation{.lcm_block_id = 1, .slot_index = 0}));
    CHECK(pool.BoundGroup(1) == std::optional<std::uint32_t>{0});
    CHECK(pool.OccupiedCount(1) == 1);
}

TEST_CASE("BlockPoolLcmPlacementTest.RejectsInvalidPackingAtConstruction") {
    CHECK_THROWS_AS((void)BlockPool(1, {0}), std::runtime_error);
    CHECK_THROWS_AS((void)BlockPool(2, {std::numeric_limits<std::int32_t>::max()}), std::runtime_error);
}

TEST_CASE("BlockPoolLcmPlacementTest.NormalCapacityShortfallDoesNotMutatePartialParent") {
    BlockPool pool(1, {2});
    CacheBlockRef existing = pool.AcquireBlock(/*group_id=*/0);
    REQUIRE(existing);
    const CacheBlockLocation location = existing->Location();

    std::vector<CacheBlockRef> blocks = pool.AcquireBlocks(/*group_id=*/0, /*num=*/2);

    CHECK(blocks.empty());
    CHECK(pool.BoundGroup(1) == std::optional<std::uint32_t>{0});
    CHECK(pool.OccupiedCount(1) == 1);
    CHECK(pool.IsOccupied(location));
}

TEST_CASE("BlockPoolLcmPlacementTest.ParentRebindsOnlyAfterLastChildReleases") {
    BlockPool pool(1, {2, 8});
    CacheBlockRef child = pool.AcquireBlock(/*group_id=*/0);

    CHECK_FALSE(pool.AcquireBlock(/*group_id=*/1));
    child.reset();
    CHECK(pool.BoundGroup(1) == std::nullopt);

    CacheBlockRef rebound = pool.AcquireBlock(/*group_id=*/1);
    REQUIRE(rebound);
    CHECK(rebound->Location().slot_index == 0);
    CHECK(pool.BoundGroup(1) == std::optional<std::uint32_t>{1});
}

TEST_CASE("BlockPoolLcmPlacementTest.ReleasedParentsRestoreBatchCapacity") {
    BlockPool pool(2, {1, 1});
    std::vector<CacheBlockRef> blocks = pool.AcquireBlocks(/*group_id=*/0, /*num=*/2);
    REQUIRE(blocks.size() == 2u);
    blocks[0].reset();
    blocks[1].reset();

    std::vector<CacheBlockRef> reused = pool.AcquireBlocks(/*group_id=*/1, /*num=*/2);

    CHECK(reused.size() == 2u);
    CHECK(pool.NumEmptyLcmBlocks() == 0);
}

TEST_CASE("BlockPoolLcmPlacementTest.ReleasedParentsAreReusedInReleaseOrder") {
    BlockPool pool(4, {1, 1});
    std::vector<CacheBlockRef> blocks = pool.AcquireBlocks(/*group_id=*/0, /*num=*/4);
    REQUIRE(blocks.size() == 4u);
    const CacheBlockLocation first_released = blocks[0]->Location();
    const CacheBlockLocation second_released = blocks[2]->Location();
    blocks[0].reset();
    blocks[2].reset();

    CacheBlockRef first_reused = pool.AcquireBlock(/*group_id=*/1);
    CacheBlockRef second_reused = pool.AcquireBlock(/*group_id=*/1);

    REQUIRE(first_reused);
    REQUIRE(second_reused);
    CHECK(first_reused->Location() == first_released);
    CHECK(second_reused->Location() == second_released);
    CHECK(pool.NumEmptyLcmBlocks() == 0);
}

TEST_CASE("BlockPoolLcmPlacementTest.IndependentChildrenShareOneParent") {
    BlockPool pool(1, {2});
    CacheBlockRef first = pool.AcquireBlock(/*group_id=*/0);
    CacheBlockRef second = pool.AcquireBlock(/*group_id=*/0);

    REQUIRE(first);
    REQUIRE(second);
    CHECK(first->Location().lcm_block_id == second->Location().lcm_block_id);
    CHECK(first->Location().slot_index != second->Location().slot_index);
    CHECK(pool.OccupiedCount(1) == 2);
}

TEST_CASE("BlockPoolLcmPlacementTest.ReleasingOneChildKeepsSiblingAndReusesOnlyItsSlot") {
    BlockPool pool(1, {2});
    CacheBlockRef first = pool.AcquireBlock(/*group_id=*/0);
    CacheBlockRef sibling = pool.AcquireBlock(/*group_id=*/0);
    const CacheBlockLocation released = first->Location();
    const CacheBlockLocation retained = sibling->Location();

    first.reset();
    CHECK_FALSE(pool.IsOccupied(released));
    CHECK(pool.IsOccupied(retained));

    CacheBlockRef replacement = pool.AcquireBlock(/*group_id=*/0);
    REQUIRE(replacement);
    CHECK(replacement->Location() == released);
    CHECK(pool.IsOccupied(retained));
}

TEST_CASE("BlockPoolLcmPlacementTest.FillsMostOccupiedPartialParentBeforeFreeParent") {
    BlockPool pool(3, {3});
    auto first_parent = pool.AcquireBlocks(/*group_id=*/0, /*num=*/3);
    REQUIRE(first_parent.size() == 3u);
    CacheBlockRef second_parent = pool.AcquireBlock(/*group_id=*/0);
    REQUIRE(second_parent);
    first_parent.back().reset();

    CacheBlockRef fills_more_occupied_parent = pool.AcquireBlock(/*group_id=*/0);
    REQUIRE(fills_more_occupied_parent);
    CHECK(fills_more_occupied_parent->Location().lcm_block_id == first_parent.front()->Location().lcm_block_id);

    CacheBlockRef fills_second_parent = pool.AcquireBlock(/*group_id=*/0);
    REQUIRE(fills_second_parent);
    CacheBlockRef fills_second_parent_again = pool.AcquireBlock(/*group_id=*/0);
    REQUIRE(fills_second_parent_again);
    CacheBlockRef uses_free_parent = pool.AcquireBlock(/*group_id=*/0);
    REQUIRE(uses_free_parent);
    CHECK(uses_free_parent->Location().lcm_block_id == 3);
}

TEST_CASE("BlockPoolLcmPlacementTest.LastReleaseImmediatelyClearsParentBinding") {
    BlockPool pool(1, {8});
    CacheBlockRef child = pool.AcquireBlock(/*group_id=*/0);
    child.reset();

    CHECK(pool.BoundGroup(1) == std::nullopt);
    CHECK(pool.NumEmptyLcmBlocks() == 1);
}

TEST_CASE("BlockPoolLcmPlacementTest.WideParentTracksSlotsAcrossWordBoundaries") {
    constexpr std::int32_t kPacking = 130;
    BlockPool pool(2, {kPacking});
    std::vector<CacheBlockRef> blocks = pool.AcquireBlocks(/*group_id=*/0, /*num=*/kPacking);
    REQUIRE(blocks.size() == static_cast<std::size_t>(kPacking));
    for (std::int32_t slot = 0; slot < kPacking; ++slot) {
        REQUIRE(blocks[static_cast<std::size_t>(slot)]->Location() ==
                (CacheBlockLocation{.lcm_block_id = 1, .slot_index = slot}));
    }
    CHECK_FALSE(pool.IsOccupied(CacheBlockLocation{.lcm_block_id = 1, .slot_index = kPacking}));

    const std::vector<std::int32_t> released{129, 64, 0, 127, 63, 128};
    for (const std::int32_t slot : released) {
        blocks[static_cast<std::size_t>(slot)].reset();
    }
    std::vector<CacheBlockLocation> expected;
    for (std::int32_t slot = 0; slot < kPacking; ++slot) {
        const bool occupied = std::ranges::find(released, slot) == released.end();
        {
            INFO(slot);
            CHECK(pool.IsOccupied(CacheBlockLocation{.lcm_block_id = 1, .slot_index = slot}) == occupied);
        }
        if (occupied) {
            expected.push_back(CacheBlockLocation{.lcm_block_id = 1, .slot_index = slot});
        }
    }
    CHECK(pool.OccupiedLocations(1) == expected);
    CHECK(pool.OccupiedCount(1) == kPacking - 6);

    // The lowest free slot first, found across word boundaries.
    std::vector<CacheBlockRef> refilled = pool.AcquireBlocks(/*group_id=*/0, /*num=*/4);
    CHECK(LocationsOf(refilled) == (std::vector<CacheBlockLocation>{{1, 0}, {1, 63}, {1, 64}, {1, 127}}));
    CacheBlockRef placed =
        pool.AcquireBlockAt(/*group_id=*/0, CacheBlockLocation{.lcm_block_id = 1, .slot_index = 129});
    CHECK(pool.IsOccupied(CacheBlockLocation{.lcm_block_id = 1, .slot_index = 129}));
    CHECK_FALSE(pool.IsOccupied(CacheBlockLocation{.lcm_block_id = 1, .slot_index = 128}));
    CHECK(pool.NumFreeSlots(/*group_id=*/0) == 1);
}

TEST_CASE("BlockPoolLcmPlacementTest.ParentRebindsBetweenInlineAndWideOccupancy") {
    // Group 0 fits its occupancy inline, group 1 exactly fills the inline
    // word, group 2 needs wide words.
    BlockPool pool(1, {3, 64, 100});
    const auto occupied_slots = [&pool](std::int32_t packing) {
        std::vector<std::int32_t> slots;
        for (std::int32_t slot = 0; slot < 2 * packing; ++slot) {
            if (pool.IsOccupied(CacheBlockLocation{.lcm_block_id = 1, .slot_index = slot})) {
                slots.push_back(slot);
            }
        }
        return slots;
    };

    std::vector<CacheBlockRef> wide = pool.AcquireBlocks(/*group_id=*/2, /*num=*/100);
    REQUIRE(wide.size() == 100u);
    wide.clear();
    CHECK(pool.BoundGroup(1) == std::nullopt);

    // No slot of the wide binding survives into the next one.
    std::vector<CacheBlockRef> narrow = pool.AcquireBlocks(/*group_id=*/0, /*num=*/2);
    CHECK(occupied_slots(3) == (std::vector<std::int32_t>{0, 1}));
    narrow.clear();

    std::vector<CacheBlockRef> full_word = pool.AcquireBlocks(/*group_id=*/1, /*num=*/64);
    REQUIRE(full_word.size() == 64u);
    CHECK(pool.OccupiedLocations(1).size() == 64u);
    CHECK_FALSE(pool.AcquireBlock(/*group_id=*/1));
    full_word.clear();

    // The wide words were cleared slot by slot; rebinding sees none occupied.
    CacheBlockRef rebound = pool.AcquireBlock(/*group_id=*/2);
    REQUIRE(rebound);
    CacheBlockRef far = pool.AcquireBlockAt(/*group_id=*/2, CacheBlockLocation{.lcm_block_id = 1, .slot_index = 99});
    CHECK(occupied_slots(100) == (std::vector<std::int32_t>{0, 99}));
    CHECK(pool.NumFreeSlots(/*group_id=*/2) == 98);
}

TEST_CASE("BlockPoolTest.AcquireUpToBlocksReturnsAvailableCompatiblePlacements") {
    BlockPool pool(2, {2});
    std::vector<CacheBlockRef> first = pool.AcquireBlocks(/*group_id=*/0, /*num=*/3);
    REQUIRE(first.size() == 3u);

    std::vector<CacheBlockRef> partial = pool.AcquireUpToBlocks(/*group_id=*/0, /*max_num=*/3);

    REQUIRE(partial.size() == 1u);
    CHECK(pool.NumOccupiedSlots() == 4);
}

TEST_CASE("BlockPoolTest.AcquireUpToBlocksWithPackingOneReturnsPartialCapacity") {
    BlockPool pool(2, {1, 1});
    CacheBlockRef occupied = pool.AcquireBlock(/*group_id=*/0);
    REQUIRE(occupied);

    std::vector<CacheBlockRef> partial = pool.AcquireUpToBlocks(/*group_id=*/1, /*max_num=*/2);

    REQUIRE(partial.size() == 1u);
    CHECK(pool.BoundGroup(partial.front()->Location().lcm_block_id) == 1u);
    CHECK(pool.NumOccupiedSlots() == 2);
}

TEST_CASE("BlockPoolTest.ExactAcquireBlocksRemainsAllOrNothing") {
    BlockPool pool(2, {2});
    std::vector<CacheBlockRef> first = pool.AcquireBlocks(/*group_id=*/0, /*num=*/3);
    REQUIRE(first.size() == 3u);

    CHECK(pool.AcquireBlocks(/*group_id=*/0, /*num=*/2).empty());
    CHECK(pool.NumOccupiedSlots() == 3);
}

// A deliberately exhaustive oracle: rank every compatible free slot from
// scratch. It shares neither the availability indices nor the capacity
// counters of BlockPool, and tracks physical lifetime via reference counts.
class PlacementOracle {
public:
    explicit PlacementOracle(std::int32_t parents) : parents_(static_cast<std::size_t>(parents)) {
        for (std::int32_t id = 1; id <= parents; ++id) {
            empty_.push_back(id);
        }
    }

    std::vector<CacheBlockLocation> Acquire(std::uint32_t group, std::int32_t packing, std::int32_t count,
                                            std::vector<std::int32_t> loads, bool partial) {
        auto planned = parents_;
        auto empty = empty_;
        std::vector<CacheBlockLocation> result;
        for (std::int32_t i = 0; i < count; ++i) {
            using Priority = std::tuple<std::int32_t, std::int32_t, std::int32_t, std::int32_t, std::int32_t>;
            std::optional<Priority> best;
            CacheBlockLocation chosen;
            for (std::size_t p = 0; p < planned.size(); ++p) {
                const Parent& parent = planned[p];
                if (parent.group != group) {
                    continue;
                }
                const auto occupied =
                    static_cast<std::int32_t>(std::ranges::count_if(parent.refs, [](int refs) { return refs > 0; }));
                for (std::int32_t slot = 0; slot < packing; ++slot) {
                    if (parent.refs[static_cast<std::size_t>(slot)] > 0) {
                        continue;
                    }
                    const auto bucket = loads.empty() ? 0 : slot % static_cast<std::int32_t>(loads.size());
                    const auto id = static_cast<std::int32_t>(p + 1);
                    const Priority priority{loads.empty() ? 0 : loads[static_cast<std::size_t>(bucket)], bucket,
                                            -occupied, id, slot};
                    if (!best || priority < *best) {
                        best = priority;
                        chosen = CacheBlockLocation{id, slot};
                    }
                }
            }
            if (!best) {
                if (empty.empty()) {
                    if (!partial) {
                        return {};
                    }
                    break;
                }
                const auto slot =
                    loads.empty() ? 0 : static_cast<std::int32_t>(std::ranges::min_element(loads) - loads.begin());
                chosen = CacheBlockLocation{empty.front(), slot};
                empty.pop_front();
                Parent& parent = planned[static_cast<std::size_t>(chosen.lcm_block_id - 1)];
                parent.group = group;
                parent.refs.assign(static_cast<std::size_t>(packing), 0);
            }
            planned[static_cast<std::size_t>(chosen.lcm_block_id - 1)]
                .refs[static_cast<std::size_t>(chosen.slot_index)] = 1;
            if (!loads.empty()) {
                ++loads[static_cast<std::size_t>(chosen.slot_index) % loads.size()];
            }
            result.push_back(chosen);
        }
        parents_ = std::move(planned);
        empty_ = std::move(empty);
        return result;
    }

    void Retain(CacheBlockLocation location) {
        ++parents_[static_cast<std::size_t>(location.lcm_block_id - 1)]
              .refs[static_cast<std::size_t>(location.slot_index)];
    }

    void Release(CacheBlockLocation location) {
        Parent& parent = parents_[static_cast<std::size_t>(location.lcm_block_id - 1)];
        --parent.refs[static_cast<std::size_t>(location.slot_index)];
        if (std::ranges::all_of(parent.refs, [](int refs) { return refs == 0; })) {
            parent.group.reset();
            parent.refs.clear();
            empty_.push_back(location.lcm_block_id);
        }
    }

    void Check(const BlockPool& pool) const {
        CHECK(pool.NumEmptyLcmBlocks() == static_cast<std::int32_t>(empty_.size()));
        for (std::size_t p = 0; p < parents_.size(); ++p) {
            const Parent& parent = parents_[p];
            const auto id = static_cast<std::int32_t>(p + 1);
            CHECK(pool.BoundGroup(id) == parent.group);
            CHECK(pool.OccupiedCount(id) == (std::ranges::count_if(parent.refs, [](int refs) { return refs > 0; })));
            for (std::size_t slot = 0; slot < parent.refs.size(); ++slot) {
                CHECK(pool.IsOccupied(CacheBlockLocation{id, static_cast<std::int32_t>(slot)}) ==
                      (parent.refs[slot] > 0));
            }
        }
    }

private:
    struct Parent {
        std::optional<std::uint32_t> group;
        std::vector<int> refs;
    };
    std::vector<Parent> parents_;
    std::deque<std::int32_t> empty_;
};

// Random acquires (ordinary, balanced and partial), shared references and
// releases against the oracle, dropping every reference each clear_every
// steps (never when 0); returns how often a parent bound to a group wider
// than 64 slots was rebound to another group.
int ExpectPlacementMatchesOracle(std::uint32_t seed, std::int32_t parents, const std::vector<std::int32_t>& packing,
                                 const std::vector<std::int32_t>& shards, std::int32_t max_count, int clear_every,
                                 int steps) {
    std::mt19937 random(seed);
    BlockPool pool(parents, packing);
    PlacementOracle oracle(parents);
    std::vector<CacheBlockRef> held;
    for (std::uint32_t group = 0; group < packing.size(); ++group) {
        pool.RegisterGroup(group, packing[group], shards[group]);
    }
    std::vector<std::optional<std::uint32_t>> bound(static_cast<std::size_t>(parents));
    int wide_rebinds = 0;
    for (int step = 0; step < steps; ++step) {
        INFO(step);
        const auto operation = random() % 10;
        if (operation < 5 || held.empty()) {
            const auto group = random() % packing.size();
            const auto count = static_cast<std::int32_t>(1 + random() % max_count);
            const bool partial = random() % 4 == 0;
            std::vector<std::int32_t> loads;
            if (!partial && shards[group] > 1 && random() % 4 != 0) {
                loads.resize(static_cast<std::size_t>(shards[group]));
                for (auto& load : loads) {
                    load = static_cast<std::int32_t>(random() % 31);
                }
            }
            const auto saved_loads = loads;
            const auto expected = oracle.Acquire(group, packing[group], count, loads, partial);
            auto actual = partial ? pool.AcquireUpToBlocks(group, count) : pool.AcquireBlocks(group, count, loads);
            CHECK(actual.size() == expected.size());
            if (actual.size() != expected.size()) {
                return wide_rebinds;
            }
            CHECK(loads == saved_loads);
            for (std::size_t i = 0; i < actual.size(); ++i) {
                CHECK(actual[i]->Location() == expected[i]);
                held.push_back(std::move(actual[i]));
            }
        } else if (operation == 9) {
            const auto index = random() % held.size();
            oracle.Retain(held[index]->Location());
            CacheBlockRef copy = held[index];
            held.push_back(std::move(copy));
        } else {
            const auto index = random() % held.size();
            oracle.Release(held[index]->Location());
            held[index].reset();
            held[index] = std::move(held.back());
            held.pop_back();
        }
        if (clear_every > 0 && step % clear_every == clear_every - 1) {
            while (!held.empty()) {
                oracle.Release(held.back()->Location());
                held.pop_back();
            }
        }
        oracle.Check(pool);
        for (std::int32_t id = 1; id <= parents; ++id) {
            std::optional<std::uint32_t>& last = bound[static_cast<std::size_t>(id - 1)];
            const std::optional<std::uint32_t> now = pool.BoundGroup(id);
            if (now && last && *now != *last && packing[*last] > 64) {
                ++wide_rebinds;
            }
            if (now) {
                last = now;
            }
        }
    }
    while (!held.empty()) {
        oracle.Release(held.back()->Location());
        held.pop_back();
    }
    oracle.Check(pool);
    CHECK(pool.NumEmptyLcmBlocks() == pool.NumLcmBlocks());
    return wide_rebinds;
}

TEST_CASE("BlockPoolBucketTest.InterleavedLifetimesMatchExhaustivePlacementOracle") {
    for (std::uint32_t seed : {0u, 17u, 2026u}) {
        INFO(seed);
        (void)ExpectPlacementMatchesOracle(seed, /*parents=*/24, /*packing=*/{8, 16, 1}, /*shards=*/{2, 8, 1},
                                           /*max_count=*/20, /*clear_every=*/0, /*steps=*/1200);
    }
}

// Parents up to 64 slots keep their occupancy inline, wider ones in words of
// their own; parents move between both kinds as groups rebind them.
TEST_CASE("BlockPoolBucketTest.WideAndInlineOccupancyMatchExhaustivePlacementOracle") {
    for (std::uint32_t seed : {0u, 17u, 2026u}) {
        INFO(seed);
        const int wide_rebinds =
            ExpectPlacementMatchesOracle(seed, /*parents=*/6, /*packing=*/{130, 64, 65, 1}, /*shards=*/{2, 4, 5, 1},
                                         /*max_count=*/90, /*clear_every=*/40, /*steps=*/1500);
        {
            INFO("the workload must rebind wide parents to other groups");
            CHECK(wide_rebinds > 0);
        }
    }
}

TEST_CASE("BlockPoolOccupancyIndexTest.PlacementFillsTheDensestParentThenTheLowestId") {
    constexpr std::int32_t kPacking = 4;
    BlockPool pool(3, {kPacking});
    std::vector<CacheBlockRef> blocks = pool.AcquireBlocks(/*group_id=*/0, /*num=*/3 * kPacking);
    REQUIRE(blocks.size() == 12u);

    // Parent 1 keeps one hole, parent 3 keeps two, parent 2 stays full.
    blocks[3].reset();
    blocks[10].reset();
    blocks[11].reset();

    std::vector<CacheBlockRef> refilled = pool.AcquireBlocks(/*group_id=*/0, /*num=*/3);
    REQUIRE(refilled.size() == 3u);
    CHECK(LocationsOf(refilled) == (std::vector<CacheBlockLocation>{{.lcm_block_id = 1, .slot_index = 3},
                                                                    {.lcm_block_id = 3, .slot_index = 2},
                                                                    {.lcm_block_id = 3, .slot_index = 3}}));
}

TEST_CASE("BlockPoolOccupancyIndexTest.AgreesWithAFullScanUnderRandomChurn") {
    constexpr std::int32_t kPoolSize = 40;
    constexpr std::array<std::int32_t, 3> kPackings{1, 3, 4};
    BlockPool pool(kPoolSize, {1, 3, 4});
    std::vector<CacheBlockRef> held;
    std::mt19937 rng(20260912);

    for (int step = 0; step < 4000; ++step) {
        const std::uint32_t group_id = std::uniform_int_distribution<std::uint32_t>(0, 2)(rng);
        const std::int32_t packing = kPackings[group_id];
        if (held.empty() || std::uniform_int_distribution<int>(0, 2)(rng) != 0) {
            const std::int32_t demand = std::uniform_int_distribution<std::int32_t>(1, 6)(rng);
            // The plan must match the order the removed scan produced, for the
            // part that lands in parents this group already owns.
            const std::int32_t bound_free = pool.NumFreeSlots(group_id);
            const std::size_t in_bound_parents =
                std::min(static_cast<std::size_t>(demand), static_cast<std::size_t>(bound_free));
            const std::vector<CacheBlockLocation> expected =
                PlanInBoundParentsByScan(pool, group_id, packing, in_bound_parents);

            std::vector<CacheBlockRef> acquired = pool.AcquireUpToBlocks(group_id, demand);
            std::vector<CacheBlockLocation> actual = LocationsOf(acquired);
            actual.resize(std::min(actual.size(), in_bound_parents));
            {
                INFO("step " << step);
                CHECK(actual == expected);
            }
            for (CacheBlockRef& block : acquired) {
                held.push_back(std::move(block));
            }
        } else {
            const std::size_t victim = std::uniform_int_distribution<std::size_t>(0, held.size() - 1)(rng);
            std::swap(held[victim], held.back());
            held.pop_back();
        }

        {
            INFO("step " << step);
            REQUIRE(pool.NumOccupiedSlots() == OccupiedSlotsByScan(pool));
        }
        for (std::uint32_t id = 0; id < kPackings.size(); ++id) {
            {
                INFO("step " << step << " group " << id);
                REQUIRE(pool.NumFreeSlots(id) == FreeSlotsInGroupByScan(pool, id, kPackings[id]));
            }
            {
                INFO("step " << step << " group " << id);
                REQUIRE(pool.MinimumParentOccupancy(id) == MinimumParentOccupancyByScan(pool, id, kPackings[id]));
            }
        }
    }
    held.clear();
    CHECK(pool.NumOccupiedSlots() == 0);
    CHECK(pool.NumEmptyLcmBlocks() == kPoolSize);
    for (std::uint32_t id = 0; id < kPackings.size(); ++id) {
        CHECK(pool.NumFreeSlots(id) == 0);
        CHECK(pool.MinimumParentOccupancy(id) == kPackings[id]);
    }
}

TEST_CASE("BlockPoolOccupancyIndexTest.MinimumOccupancyIncludesParentsWithHolesInOnlyOneBucket") {
    BlockPool pool(3, {4});
    pool.RegisterGroup(0, 4, 2);
    auto blocks = pool.AcquireBlocksInBuckets(0, std::array<std::int32_t, 6>{0, 0, 1, 1, 0, 0});
    REQUIRE(blocks.size() == 6u);
    CHECK(pool.MinimumParentOccupancy(0) == 2);
    blocks[0].reset();
    CHECK(pool.MinimumParentOccupancy(0) == 2);
    blocks[4].reset();
    CHECK(pool.MinimumParentOccupancy(0) == 1);
    blocks[5].reset();
    CHECK(pool.MinimumParentOccupancy(0) == 3);
    blocks.clear();
    CHECK(pool.MinimumParentOccupancy(0) == 4);
}

TEST_CASE("BlockPoolOccupancyIndexTest.FreeSlotsAreScopedToTheOwningGroup") {
    BlockPool pool(4, {1, 4, 2});
    std::vector<CacheBlockRef> first = pool.AcquireBlocks(/*group_id=*/1, /*num=*/5);
    REQUIRE(first.size() == 5u);
    CacheBlockRef second = pool.AcquireBlock(/*group_id=*/2);
    REQUIRE(second);

    // Group 1 owns two parents holding five of eight slots; group 2 owns one
    // parent holding one of two. The remaining empty parent belongs to neither.
    CHECK(pool.NumFreeSlots(1) == 3);
    CHECK(pool.NumFreeSlots(2) == 1);
    CHECK(pool.NumFreeSlots(0) == 0);
    CHECK(pool.NumEmptyLcmBlocks() == 1);

    first.clear();
    second.reset();
}

// ---------------------------------------------------------------------------
// Bucket-constrained acquisition: a retraction snapshot and its restore keep
// every block in the bucket (slot % shard_count) of the block it images.
// ---------------------------------------------------------------------------

TEST_CASE("BlockPlacementDemandTest.TotalBlocksIncludesBothBlocksOfEachPair") {
    BlockPlacementDemand block_demand{.blocks_by_bucket = {2, 3}, .any_bucket_blocks = 4, .same_bucket_pairs = 2};
    CHECK(block_demand.TotalBlocks() == 13);

    block_demand.same_bucket_pairs = std::numeric_limits<std::int32_t>::max();
    CHECK(block_demand.TotalBlocks() == 9 + 2 * std::int64_t{std::numeric_limits<std::int32_t>::max()});
}

TEST_CASE("BlockPoolBucketAcquireTest.ParentsNeededSharesOpenedParentsAcrossBuckets") {
    // packing 4, two buckets: an opened parent gives each bucket two slots.
    const std::array<std::int64_t, 2> no_holes{0, 0};
    {
        INFO("both buckets are served by the same two parents");
        CHECK(ParentsNeededForBuckets(std::array<std::int64_t, 2>{3, 3}, no_holes, /*any_bucket_blocks=*/0,
                                      /*packing=*/4) == 2);
    }
    {
        INFO("one bucket alone forces ceil(5 / 2) parents");
        CHECK(ParentsNeededForBuckets(std::array<std::int64_t, 2>{5, 0}, no_holes, 0, 4) == 3);
    }
    {
        INFO("a hole in one bucket does not serve the other");
        CHECK(ParentsNeededForBuckets(std::array<std::int64_t, 2>{1, 1}, std::array<std::int64_t, 2>{0, 1}, 0, 4) == 1);
    }
    CHECK(ParentsNeededForBuckets(std::array<std::int64_t, 2>{1, 1}, std::array<std::int64_t, 2>{1, 1}, 0, 4) == 0);
    // Dense blocks take the holes the bucket demands leave: four slots per
    // parent minus the two bucket blocks leaves two, so three dense blocks
    // need a second parent.
    CHECK(ParentsNeededForBuckets(std::array<std::int64_t, 2>{1, 1}, no_holes, /*any_bucket_blocks=*/2, 4) == 1);
    CHECK(ParentsNeededForBuckets(std::array<std::int64_t, 2>{1, 1}, no_holes, /*any_bucket_blocks=*/3, 4) == 2);
    // One bucket is ordinary placement: holes plus parents times packing.
    CHECK(ParentsNeededForBuckets(std::array<std::int64_t, 1>{0}, std::array<std::int64_t, 1>{1}, 5, 2) == 2);
    // One slot per parent: every block the holes miss opens a parent.
    CHECK(ParentsNeededForBuckets(std::array<std::int64_t, 1>{5}, std::array<std::int64_t, 1>{2}, 0, 1) == 3);
    CHECK(ParentsNeededForBuckets(std::array<std::int64_t, 1>{5}, std::array<std::int64_t, 1>{2}, 4, 1) == 7);
    CHECK(ParentsNeededForBuckets(std::array<std::int64_t, 1>{1}, std::array<std::int64_t, 1>{3}, 2, 1) == 0);
    // One slot per bucket (packing 2, two buckets): the shortest bucket opens
    // a parent per block, while the total still counts two slots a parent.
    CHECK(ParentsNeededForBuckets(std::array<std::int64_t, 2>{3, 1}, std::array<std::int64_t, 2>{0, 1}, 0, 2) == 3);
    CHECK(ParentsNeededForBuckets(std::array<std::int64_t, 2>{1, 1}, std::array<std::int64_t, 2>{0, 1}, 5, 2) == 3);
}

// A pair of blocks that must share a bucket, either bucket: each pair takes
// the bucket with the most holes its demand leaves, and that choice needs no
// more parents than any other.
TEST_CASE("BlockPoolBucketAcquireTest.APairTakesTheBucketWithTheMostHolesLeft") {
    using Buckets = std::vector<std::int32_t>;
    {
        INFO("bucket 0 has more holes but fewer left after its demand");
        CHECK(AssignPairBuckets(BlockPlacementDemand{.blocks_by_bucket = {2, 0}, .same_bucket_pairs = 1},
                                std::array<std::int64_t, 2>{3, 2}) == Buckets{1});
    }
    {
        INFO("the lower bucket on a tie, then the one the first pair left emptier");
        CHECK(AssignPairBuckets(BlockPlacementDemand{.blocks_by_bucket = {0, 0}, .same_bucket_pairs = 2},
                                std::array<std::int64_t, 2>{2, 2}) == (Buckets{0, 1}));
    }
    CHECK(AssignPairBuckets(BlockPlacementDemand{.blocks_by_bucket = {0, 0}, .same_bucket_pairs = 2},
                            std::array<std::int64_t, 2>{5, 0}) == (Buckets{0, 0}));
    {
        INFO("one bucket takes every pair");
        CHECK(AssignPairBuckets(BlockPlacementDemand{.blocks_by_bucket = {3}, .same_bucket_pairs = 2},
                                std::array<std::int64_t, 1>{0}) == (Buckets{0, 0}));
    }

    // packing 4, two buckets. The pair fits bucket 1's two holes; bucket 0
    // would open a parent for it.
    std::array<std::int64_t, 2> scratch{};
    CHECK(ParentsNeededForBucketsAndPairs(
              BlockPlacementDemand{.blocks_by_bucket = {2, 0}, .any_bucket_blocks = 0, .same_bucket_pairs = 1},
              std::array<std::int64_t, 2>{3, 2}, /*packing=*/4, scratch) == 0);
    CHECK(ParentsNeededForBuckets(std::array<std::int64_t, 2>{4, 0}, std::array<std::int64_t, 2>{3, 2}, 0, 4) == 1);
    // A pair needs two slots of one bucket: with one slot per bucket in a
    // parent (packing 2), two parents.
    CHECK(ParentsNeededForBucketsAndPairs(
              BlockPlacementDemand{.blocks_by_bucket = {0, 0}, .any_bucket_blocks = 0, .same_bucket_pairs = 1},
              std::array<std::int64_t, 2>{0, 0}, /*packing=*/2, scratch) == 2);
    // Dense blocks take the holes the pairs leave.
    CHECK(ParentsNeededForBucketsAndPairs(
              BlockPlacementDemand{.blocks_by_bucket = {0, 0}, .any_bucket_blocks = 2, .same_bucket_pairs = 1},
              std::array<std::int64_t, 2>{0, 0}, /*packing=*/4, scratch) == 1);
    CHECK(ParentsNeededForBucketsAndPairs(
              BlockPlacementDemand{.blocks_by_bucket = {0, 0}, .any_bucket_blocks = 3, .same_bucket_pairs = 1},
              std::array<std::int64_t, 2>{0, 0}, /*packing=*/4, scratch) == 2);
}

TEST_CASE("BlockPoolBucketAcquireTest.PlacementIsDeterministicAndOpensOneParentForBothBuckets") {
    BlockPool pool(2, {4});
    pool.RegisterGroup(/*group_id=*/0, /*packing=*/4, /*shard_count=*/2);

    // Bucket 1 has no hole: the FIFO's first parent opens at slot 1. Its slot
    // 3 serves the second bucket-1 block and slot 0 the bucket-0 block.
    const std::array<std::int32_t, 3> buckets{1, 1, 0};
    std::vector<CacheBlockRef> blocks = pool.AcquireBlocksInBuckets(0, buckets);
    REQUIRE(blocks.size() == 3u);
    CHECK(LocationsOf(blocks) == (std::vector<CacheBlockLocation>{{1, 1}, {1, 3}, {1, 0}}));
    CHECK(pool.NumEmptyLcmBlocks() == 1);
    {
        INFO("slot 2 is the one hole left, in bucket 0");
        CHECK(pool.FreeSlotsByBucket(0)[0] == 1);
    }
    CHECK(pool.FreeSlotsByBucket(0)[1] == 0);

    // The hole is used before a second parent opens; bucket 1 then opens the
    // next FIFO parent at its own slot.
    const std::array<std::int32_t, 2> more{0, 1};
    std::vector<CacheBlockRef> second = pool.AcquireBlocksInBuckets(0, more);
    REQUIRE(second.size() == 2u);
    CHECK(LocationsOf(second) == (std::vector<CacheBlockLocation>{{1, 2}, {2, 1}}));
    CHECK(pool.NumEmptyLcmBlocks() == 0);
}

TEST_CASE("BlockPoolBucketAcquireTest.FailedAcquisitionLeavesIndicesUntouched") {
    BlockPool pool(2, {4});
    pool.RegisterGroup(/*group_id=*/0, /*packing=*/4, /*shard_count=*/2);
    CacheBlockRef seed = pool.AcquireBlock(0);  // opens parent 1 at slot 0
    REQUIRE(seed);
    REQUIRE(pool.FreeSlotsByBucket(0)[0] == 1);
    REQUIRE(pool.FreeSlotsByBucket(0)[1] == 2);

    // Bucket 0 needs four with one hole and two slots per opened parent:
    // two parents, but only one is empty.
    const std::array<std::int32_t, 4> too_many{0, 0, 0, 0};
    CHECK(pool.AcquireBlocksInBuckets(0, too_many).empty());
    CHECK(pool.NumEmptyLcmBlocks() == 1);
    CHECK(pool.NumOccupiedSlots() == 1);
    CHECK(pool.FreeSlotsByBucket(0)[0] == 1);
    CHECK(pool.FreeSlotsByBucket(0)[1] == 2);

    // The same pool still serves a demand that fits, in the untouched order:
    // bucket 1's two holes in parent 1 first, then parent 2 at slot 1.
    const std::array<std::int32_t, 3> fits{1, 1, 1};
    std::vector<CacheBlockRef> blocks = pool.AcquireBlocksInBuckets(0, fits);
    REQUIRE(blocks.size() == 3u);
    CHECK(LocationsOf(blocks) == (std::vector<CacheBlockLocation>{{1, 1}, {1, 3}, {2, 1}}));
}

TEST_CASE("BlockPoolBucketAcquireTest.ReleaseRestoresPerBucketHolesAndUnbindsWholeParents") {
    BlockPool pool(1, {4});
    pool.RegisterGroup(/*group_id=*/0, /*packing=*/4, /*shard_count=*/2);
    const std::array<std::int32_t, 4> all{0, 1, 0, 1};
    std::vector<CacheBlockRef> blocks = pool.AcquireBlocksInBuckets(0, all);
    REQUIRE(blocks.size() == 4u);
    CHECK(pool.FreeSlotsByBucket(0)[0] == 0);
    CHECK(pool.FreeSlotsByBucket(0)[1] == 0);

    blocks[1].reset();  // slot 1, bucket 1
    CHECK(pool.FreeSlotsByBucket(0)[0] == 0);
    CHECK(pool.FreeSlotsByBucket(0)[1] == 1);
    {
        INFO("the group total is the sum over buckets");
        CHECK(pool.NumFreeSlots(0) == 1);
    }

    blocks.clear();  // the parent unbinds: its slots belong to the FIFO, not the group
    CHECK(pool.FreeSlotsByBucket(0)[0] == 0);
    CHECK(pool.FreeSlotsByBucket(0)[1] == 0);
    CHECK(pool.NumEmptyLcmBlocks() == 1);
}

TEST_CASE("BlockPoolBucketAcquireTest.OneBucketIsOrdinaryPlacement") {
    BlockPool pool(2, {2});
    CacheBlockRef seed = pool.AcquireBlock(0);  // parent 1, slot 0; slot 1 is a hole
    REQUIRE(seed);
    const std::array<std::int32_t, 2> zeros{0, 0};
    std::vector<CacheBlockRef> blocks = pool.AcquireBlocksInBuckets(0, zeros);
    REQUIRE(blocks.size() == 2u);
    {
        INFO("the hole in the bound parent first, then the next FIFO parent");
        CHECK(LocationsOf(blocks) == (std::vector<CacheBlockLocation>{{1, 1}, {2, 0}}));
    }
}

TEST_CASE("BlockPoolParentReleaseHookTest.NotifiesNonEmptyParentReleasesAndUnbindsOnDestruction") {
    using ReleaseEvent = std::pair<std::int32_t, std::int32_t>;
    std::vector<ReleaseEvent> notified;
    const auto on_release = [](void* context, std::int32_t parent_id, std::int32_t remaining_occupied) noexcept {
        static_cast<std::vector<ReleaseEvent>*>(context)->emplace_back(parent_id, remaining_occupied);
    };

    // Hook destroyed before pool: RAII Reset disconnects cleanly.
    {
        BlockPool pool(2, {4, 2});
        {
            BlockPool::ParentReleaseHook hook;
            hook.Bind(pool, /*group_id=*/0, on_release, &notified);

            std::vector<CacheBlockRef> g0 = pool.AcquireBlocks(/*group_id=*/0, 3);
            std::vector<CacheBlockRef> g1 = pool.AcquireBlocks(/*group_id=*/1, 2);
            REQUIRE(g0.size() == 3u);
            REQUIRE(g1.size() == 2u);
            const std::int32_t parent_id = g0[0]->Location().lcm_block_id;

            // Group 1 has no hook bound; releasing its child notifies nothing.
            g1[0].reset();
            CHECK(notified.empty());

            // Group 0 parent still has occupants after releasing 2 of 3 children.
            g0[0].reset();
            g0[1].reset();
            CHECK(notified == (std::vector<ReleaseEvent>{{parent_id, 2}, {parent_id, 1}}));

            // Releasing the last occupant empties the parent -> no notification.
            g0[2].reset();
            CHECK(notified == (std::vector<ReleaseEvent>{{parent_id, 2}, {parent_id, 1}}));
            g1[1].reset();
        }
        // After hook destruction, further releases must not invoke the callback.
        notified.clear();
        std::vector<CacheBlockRef> after = pool.AcquireBlocks(/*group_id=*/0, 2);
        after[0].reset();
        after[1].reset();
        CHECK(notified.empty());
    }

    // Pool destroyed before hook: ~BlockPool() unbinds the hook so ~ParentReleaseHook() is a safe no-op.
    {
        BlockPool::ParentReleaseHook outliving_hook;
        {
            BlockPool pool(1, {2});
            outliving_hook.Bind(pool, /*group_id=*/0, on_release, &notified);
        }
    }
}

}  // namespace
}  // namespace tokenspeed::test
