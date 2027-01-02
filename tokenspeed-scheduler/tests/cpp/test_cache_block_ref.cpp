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

#include <array>
#include "scheduler_test.h"

#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "cache/core/block_pool.h"
#include "cache/core/cache_block_ref.h"

namespace tokenspeed::test {
namespace {

template <class T>
concept HasGet = requires(const T& value) { value.get(); };

static_assert(!HasGet<CacheBlockRef>);
static_assert(sizeof(CacheBlockRef) == sizeof(void*));
static_assert(!std::is_constructible_v<CacheBlockRef, internal_cache_block_ref::CacheBlockControl&>);
static_assert(!std::is_copy_constructible_v<internal_cache_block_ref::CacheBlockControl>);
static_assert(!std::is_move_constructible_v<internal_cache_block_ref::CacheBlockControl>);
static_assert(std::is_copy_constructible_v<CacheBlockRef>);
static_assert(std::is_copy_assignable_v<CacheBlockRef>);
static_assert(std::is_nothrow_move_constructible_v<CacheBlockRef>);
static_assert(std::is_same_v<decltype(std::declval<const CacheBlockRef&>().operator->()), const CacheBlock*>);

TEST_CASE("CacheBlockRefTest.AcquireReturnsUniqueOwningHandle") {
    BlockPool pool(/*num_lcm_blocks=*/4, {1});
    const std::int32_t free_before = pool.NumEmptyLcmBlocks();

    CacheBlockRef ref = pool.AcquireBlock(/*group_id=*/0);

    REQUIRE(ref);
    CHECK(ref);
    CHECK(ref.use_count() == 1);
    CHECK(ref.unique());
    CHECK(pool.NumEmptyLcmBlocks() == free_before - 1);
}

TEST_CASE("CacheBlockRefTest.CopySharesControlAndLastOwnerReturnsBlock") {
    BlockPool pool(4, {1});
    const std::int32_t free_before = pool.NumEmptyLcmBlocks();
    CacheBlockRef first = pool.AcquireBlock(/*group_id=*/0);
    const std::int32_t block_id = first->Location().lcm_block_id;

    {
        CacheBlockRef second = first;
        CHECK(second == first);
        CHECK(second->Location().lcm_block_id == block_id);
        CHECK(first.use_count() == 2);
        CHECK(second.use_count() == 2);
        CHECK_FALSE(first.unique());

        first.reset();
        CHECK_FALSE(first);
        CHECK(second.use_count() == 1);
        CHECK(pool.NumEmptyLcmBlocks() == free_before - 1);
    }

    CHECK(pool.NumEmptyLcmBlocks() == free_before);
}

TEST_CASE("CacheBlockRefTest.LastOwnerRetiresHostReservationEvenWithOutstandingWriteTicket") {
    BlockPool pool(2, {2}, HostTailConfig{.group = 0, .parts = 2, .tail_slots_per_parent = 2});
    const auto& tails = pool.HostTails();
    CHECK(pool.AcquireBlocks(0, 2).empty());
    CHECK(pool.AcquireBlocksInBuckets(0, std::array{0, 0}).empty());
    CHECK(pool.NumEmptyLcmBlocks() == 2);

    CacheBlockRef first = pool.AcquireBlock(0);
    const auto block = pool.ResolveCacheBlockId(0, first->Location());
    const auto stale = tails->BeginWrite({block});
    CacheBlockRef pin = first;
    first.reset();
    CHECK_FALSE(pool.AcquireBlock(0));
    pin.reset();
    CHECK(tails->Occupied() == 0);

    // Returning the last owner releases its spill parent first. Rotate the FIFO to reuse the same KV ID.
    pool.AcquireBlock(0).reset();
    CacheBlockRef replacement = pool.AcquireBlock(0);
    REQUIRE(pool.ResolveCacheBlockId(0, replacement->Location()) == block);
    const auto current = tails->BeginWrite({block});
    CHECK_THROWS_AS(tails->Report(stale, {1, 1}), std::logic_error);
    tails->Report(current, {1, 0});
    tails->Commit({block});
    CHECK(tails->Occupied() == 1);
    replacement.reset();
    CHECK(tails->Occupied() == 0);
}

TEST_CASE("CacheBlockRefTest.HostSpillsShareWholeParentsWithOtherGroups") {
    BlockPool pool(4, {3, 1}, HostTailConfig{.group = 0, .parts = 2, .tail_slots_per_parent = 4});
    const auto& tails = pool.HostTails();
    auto kv = pool.AcquireBlocksInBuckets(0, std::array{0, 0, 0});
    REQUIRE(kv.size() == 3);
    CHECK(pool.NumEmptyLcmBlocks() == 1);
    auto state = pool.AcquireBlock(1);
    CHECK(state);
    CHECK_FALSE(pool.AcquireBlock(0));
    std::vector<std::int32_t> ids;
    for (const auto& block : kv) ids.push_back(pool.ResolveCacheBlockId(0, block->Location()));
    auto write = tails->BeginWrite(ids);
    tails->Report(write, {0, 0, 0, 0, 1, 0});
    CHECK_FALSE(pool.AcquireBlock(1));
    tails->Commit(ids);
    CHECK(pool.NumEmptyLcmBlocks() == 1);
    CHECK(tails->Occupied() == 1);
    CHECK(tails->ReadIds(ids) == (std::vector<std::int32_t>{-1, -1, -1, -1, write.ids[4], -1}));
    auto second_state = pool.AcquireBlock(1);
    REQUIRE(second_state);
    auto held = kv.back();
    kv.pop_back();
    CHECK_FALSE(pool.AcquireBlock(1));
    held.reset();
    CHECK(pool.NumEmptyLcmBlocks() == 1);
    CHECK(tails->Occupied() == 0);
    auto third_state = pool.AcquireBlock(1);
    CHECK(third_state);
    CHECK_FALSE(pool.AcquireBlock(0));
}

TEST_CASE("CacheBlockRefTest.JointAllocationRejectsOverflowBeforeTouchingTheFifo") {
    BlockPool pool(4, {3}, HostTailConfig{.group = 0, .parts = 2, .tail_slots_per_parent = 2});
    CHECK(pool.NumAvailableSlots(0) == 3);
    CHECK(pool.AcquireBlocksInBuckets(0, std::array{0, 0, 0, 0}).empty());
    CHECK(pool.AcquireBlocks(0, 4).empty());
    CHECK(pool.NumEmptyLcmBlocks() == 4);
    auto kv = pool.AcquireUpToBlocks(0, 100);
    REQUIRE(kv.size() == 3);
    CHECK(kv.front()->Location().lcm_block_id == 1);
    CHECK(pool.HostTails()->Occupied() == 6);
    kv.clear();
    CHECK(pool.NumEmptyLcmBlocks() == 4);
    CHECK(pool.NumOccupiedSlots() == 0);
}

TEST_CASE("CacheBlockRefTest.PlacementAtAHoleReservesTailsBeforeHandingOutTheBlock") {
    BlockPool pool(2, {3}, HostTailConfig{.group = 0, .parts = 2, .tail_slots_per_parent = 2});
    const auto& tails = pool.HostTails();
    const auto first = pool.AcquireBlock(0);
    REQUIRE(first);
    const CacheBlockLocation hole{first->Location().lcm_block_id, 2};
    CHECK_FALSE(pool.AcquireBlockAt(0, hole));
    CHECK_FALSE(pool.IsOccupied(hole));

    const auto id = pool.ResolveCacheBlockId(0, first->Location());
    tails->Report(tails->BeginWrite({id}), {0, 0});
    tails->Commit({id});
    auto placed = pool.AcquireBlockAt(0, hole);
    REQUIRE(placed);
    CHECK(placed->Location() == hole);
    const auto placed_id = pool.ResolveCacheBlockId(0, hole);
    const auto write = tails->BeginWrite({placed_id});
    tails->Report(write, {1, 0});
    tails->Commit({placed_id});
    CHECK(tails->ReadIds({placed_id}) == (std::vector<std::int32_t>{write.ids[0], -1}));
    placed.reset();
    CHECK(pool.NumEmptyLcmBlocks() == 1);
}

TEST_CASE("CacheBlockRefTest.SpillIdsMustFitInt32") {
    const HostTailConfig config{.group = 0, .parts = 1, .tail_slots_per_parent = 1 << 30};
    CHECK_THROWS_AS(BlockPool(2, {1}, config), std::invalid_argument);
}

TEST_CASE("CacheBlockRefTest.CopyAssignmentReleasesPreviousBlock") {
    BlockPool pool(4, {1});
    const std::int32_t free_before = pool.NumEmptyLcmBlocks();
    CacheBlockRef first = pool.AcquireBlock(/*group_id=*/0);
    CacheBlockRef second = pool.AcquireBlock(/*group_id=*/0);
    const std::int32_t first_id = first->Location().lcm_block_id;

    second = first;

    CHECK(second == first);
    CHECK(second->Location().lcm_block_id == first_id);
    CHECK(first.use_count() == 2);
    CHECK(pool.NumEmptyLcmBlocks() == free_before - 1);
}

TEST_CASE("CacheBlockRefTest.MoveTransfersWithoutChangingCount") {
    BlockPool pool(4, {1});
    CacheBlockRef source = pool.AcquireBlock(/*group_id=*/0);
    const std::int32_t block_id = source->Location().lcm_block_id;

    CacheBlockRef target = std::move(source);

    // NOLINTNEXTLINE(bugprone-use-after-move): checks the moved-from state
    CHECK_FALSE(source);
    CHECK(target->Location().lcm_block_id == block_id);
    CHECK(target.use_count() == 1);
}

TEST_CASE("CacheBlockRefTest.MoveAssignmentReleasesPreviousBlock") {
    BlockPool pool(4, {1});
    const std::int32_t free_before = pool.NumEmptyLcmBlocks();
    CacheBlockRef holder = pool.AcquireBlock(/*group_id=*/0);
    CacheBlockRef incoming = pool.AcquireBlock(/*group_id=*/0);
    const std::int32_t incoming_id = incoming->Location().lcm_block_id;

    holder = std::move(incoming);

    CHECK(holder->Location().lcm_block_id == incoming_id);
    // NOLINTNEXTLINE(bugprone-use-after-move): checks the moved-from state
    CHECK_FALSE(incoming);
    CHECK(holder.use_count() == 1);
    CHECK(pool.NumEmptyLcmBlocks() == free_before - 1);
}

TEST_CASE("CacheBlockRefTest.EmptyRefHasSharedPtrNullSemantics") {
    BlockPool pool(4, {1});
    const std::int32_t free_before = pool.NumEmptyLcmBlocks();

    CacheBlockRef first;
    CacheBlockRef second = first;

    CHECK_FALSE(first);
    CHECK_FALSE(second);
    CHECK(first.use_count() == 0);
    CHECK_FALSE(first.unique());
    first.reset();
    second.reset();
    CHECK(pool.NumEmptyLcmBlocks() == free_before);
}

TEST_CASE("CacheBlockRefTest.SwapExchangesOwnershipWithoutChangingCounts") {
    BlockPool pool(4, {1});
    CacheBlockRef first = pool.AcquireBlock(/*group_id=*/0);
    CacheBlockRef second = pool.AcquireBlock(/*group_id=*/0);
    const std::int32_t first_id = first->Location().lcm_block_id;
    const std::int32_t second_id = second->Location().lcm_block_id;

    swap(first, second);

    CHECK(first->Location().lcm_block_id == second_id);
    CHECK(second->Location().lcm_block_id == first_id);
    CHECK(first.use_count() == 1);
    CHECK(second.use_count() == 1);
}

TEST_CASE("CacheBlockRefTest.SelfAssignmentKeepsOwnership") {
    BlockPool pool(4, {1});
    CacheBlockRef ref = pool.AcquireBlock(/*group_id=*/0);
    const std::int32_t block_id = ref->Location().lcm_block_id;

    // Self-assignment is the point of this test.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpragmas"
#pragma GCC diagnostic ignored "-Wunknown-warning-option"
#pragma GCC diagnostic ignored "-Wself-assign-overloaded"
#pragma GCC diagnostic ignored "-Wself-move"
    ref = ref;
    ref = std::move(ref);
#pragma GCC diagnostic pop

    CHECK(ref->Location().lcm_block_id == block_id);
    CHECK(ref.use_count() == 1);
}

TEST_CASE("CacheBlockRefTest.VectorCopiesKeepBlockPinnedUntilLastCopyDies") {
    BlockPool pool(4, {1});
    const std::int32_t free_before = pool.NumEmptyLcmBlocks();
    CacheBlockRef original = pool.AcquireBlock(/*group_id=*/0);
    std::vector<CacheBlockRef> refs(8, original);
    CHECK(original.use_count() == 9);

    original.reset();
    CHECK(refs.front().use_count() == 8);
    CHECK(pool.NumEmptyLcmBlocks() == free_before - 1);

    refs.clear();
    CHECK(pool.NumEmptyLcmBlocks() == free_before);
}

TEST_CASE("CacheBlockRefTest.LastOwnerDestroysDynamicBlockAndReleasesExactSlot") {
    BlockPool pool(1, {2});
    CacheBlockRef first = pool.AcquireBlock(/*group_id=*/0);
    CacheBlockRef last = first;
    const CacheBlockLocation location = first->Location();

    first.reset();
    CHECK(pool.IsOccupied(location));
    last.reset();
    CHECK_FALSE(pool.IsOccupied(location));
    CHECK(pool.BoundGroup(location.lcm_block_id) == std::nullopt);
}

TEST_CASE("CacheBlockRefTest.UniqueObserverFiresOnceAfterAllOtherOwnersRelease") {
    BlockPool pool(1, {1});
    CacheBlockRef owner = pool.AcquireBlock(0);
    CacheBlockRef second = owner;
    CacheBlockRef third = owner;
    CacheBlockUniqueObserver observer;
    int notifications = 0;
    observer.Observe(owner, [](void* context) noexcept { ++*static_cast<int*>(context); }, &notifications);
    second.reset();
    CHECK(notifications == 0);
    third.reset();
    CHECK(owner.unique());
    CHECK(notifications == 1);
    second = owner;
    second.reset();
    CHECK(notifications == 1);
}

TEST_CASE("CacheBlockRefTest.SerializedHandoffReleasesThePinBeforeNotifyingTheOwner") {
    BlockPool pool(1, {1});
    auto owner = pool.AcquireBlock(0);
    struct Counts {
        std::int32_t pinned{0};
        std::int32_t at_notification{-1};
    } counts;
    CacheBlockPinnedCounterBinding binding;
    binding.Bind(owner, &counts.pinned, nullptr);
    auto pin = owner;
    REQUIRE(counts.pinned == 1);

    CacheBlockUniqueObserver observer;
    observer.Observe(
        owner,
        [](void* data) noexcept {
            auto& state = *static_cast<Counts*>(data);
            state.at_notification = state.pinned;
        },
        &counts);
    // The owner stays idle until the worker has dropped its copy.
    std::thread worker([pin = std::move(pin)]() mutable { pin.reset(); });
    worker.join();
    CHECK(owner.unique());
    CHECK(counts.at_notification == 0);
}

TEST_CASE("CacheBlockRefTest.UniqueObserverCanCancelAnotherPendingObserverAndDestroyBlock") {
    BlockPool pool(1, {1});
    CacheBlockRef owner = pool.AcquireBlock(0);
    CacheBlockRef second = owner;
    CacheBlockUniqueObserver cancelled;
    CacheBlockUniqueObserver active;
    int cancelled_notifications = 0;
    cancelled.Observe(owner, [](void* context) noexcept { ++*static_cast<int*>(context); }, &cancelled_notifications);
    struct Context {
        CacheBlockRef& owner;
        CacheBlockUniqueObserver& cancelled;
        int notifications{0};
    } context{owner, cancelled};
    active.Observe(
        owner,
        [](void* data) noexcept {
            auto& context = *static_cast<Context*>(data);
            context.cancelled.Reset();
            context.owner.reset();
            ++context.notifications;
        },
        &context);

    second.reset();

    CHECK(context.notifications == 1);
    CHECK(cancelled_notifications == 0);
    CHECK(pool.NumEmptyLcmBlocks() == 1);
}

TEST_CASE("CacheBlockRefTest.UniqueObserverCanBeCancelledOrRebound") {
    BlockPool pool(2, {1});
    CacheBlockRef first = pool.AcquireBlock(0);
    CacheBlockRef second = pool.AcquireBlock(0);
    CacheBlockRef first_pin = first;
    CacheBlockRef second_pin = second;
    CacheBlockUniqueObserver observer;
    int notifications = 0;
    const auto notify = [](void* context) noexcept { ++*static_cast<int*>(context); };
    observer.Observe(first, notify, &notifications);
    observer.Observe(second, notify, &notifications);
    first_pin.reset();
    CHECK(notifications == 0);
    observer.Reset();
    second_pin.reset();
    CHECK(notifications == 0);
    observer.Observe(first, notify, &notifications);
    CHECK(notifications == 1);
}

TEST_CASE("CacheBlockRefTest.ObserverCanReleaseAndImmediatelyReuseItsControlStorage") {
    BlockPool pool(1, {1});
    CacheBlockRef owner = pool.AcquireBlock(0);
    const auto location = owner->Location();
    CacheBlockRef second = owner;
    CacheBlockUniqueObserver observer;
    struct Context {
        BlockPool& pool;
        CacheBlockRef& owner;
        int notifications{0};
    } context{pool, owner};
    observer.Observe(
        owner,
        [](void* data) noexcept {
            auto& context = *static_cast<Context*>(data);
            context.owner.reset();
            context.owner = context.pool.AcquireBlock(0);
            ++context.notifications;
        },
        &context);
    second.reset();
    REQUIRE(owner);
    CHECK(owner->Location() == location);
    CHECK(owner.unique());
    CHECK(context.notifications == 1);
    second = owner;
    second.reset();
    CHECK(context.notifications == 1);
    owner.reset();
    CHECK(pool.NumEmptyLcmBlocks() == 1);
}

TEST_CASE("CacheBlockRefTest.LiveControlsStayStableWhileOtherControlsGrowAndRecycle") {
    BlockPool pool(2000, {2});
    auto anchor = pool.AcquireBlock(0);
    const CacheBlock* address = &*anchor;
    const auto location = anchor->Location();
    for (int repeat = 0; repeat < 3; ++repeat) {
        std::vector<CacheBlockRef> blocks;
        for (int i = 0; i < 3999; ++i) blocks.push_back(pool.AcquireBlock(0));
        CHECK(pool.NumEmptyLcmBlocks() == 0);
        CHECK(&*anchor == address);
        CHECK(anchor->Location() == location);
        CHECK(anchor.unique());
        blocks.clear();
        CHECK(pool.NumEmptyLcmBlocks() == 1999);
    }
    anchor.reset();
    CHECK(pool.NumEmptyLcmBlocks() == 2000);
}

TEST_CASE("CacheBlockRefTest.PinnedCounterBindingTracksAllCountersAcrossTransitions") {
    BlockPool pool(2, {1});
    std::int32_t primary = 0;
    std::int32_t secondary = 0;
    std::int32_t parent = 0;

    CacheBlockRef external;
    {
        CacheBlockRef owner = pool.AcquireBlock(0);
        CacheBlockPinnedCounterBinding binding;
        binding.Bind(owner, &primary, &secondary, &parent);
        CHECK(primary == 0);
        CHECK(secondary == 0);
        CHECK(parent == 0);
        CHECK(owner.unique());

        {
            CacheBlockRef pin1 = owner;
            CHECK(primary == 1);
            CHECK(secondary == 1);
            CHECK(parent == 1);
            CHECK_FALSE(owner.unique());

            CacheBlockRef pin2 = pin1;
            CHECK(primary == 1);
            CHECK(secondary == 1);
            CHECK(parent == 1);

            pin1.reset();
            CHECK(primary == 1);
            CHECK(secondary == 1);
            CHECK(parent == 1);
        }
        CHECK(primary == 0);
        CHECK(secondary == 0);
        CHECK(parent == 0);
        CHECK(owner.unique());

        // Binding an already-shared block immediately counts it; leaving scope
        // unbinds before the external reference dies.
        external = owner;
        CHECK(primary == 1);
        CHECK(secondary == 1);
        CHECK(parent == 1);
    }
    CHECK(primary == 0);
    CHECK(secondary == 0);
    CHECK(parent == 0);
    external.reset();
    CHECK(primary == 0);
    CHECK(secondary == 0);
    CHECK(parent == 0);
    CHECK(pool.NumEmptyLcmBlocks() == 2);
}

TEST_CASE("CacheBlockRefTest.PinnedCounterBindingCompactLayoutAndRebind") {
    static_assert(sizeof(internal_cache_block_ref::CacheBlockControl) <= 64);
    static_assert(sizeof(CacheBlockPinnedCounterBinding) == sizeof(void*));
    BlockPool pool(2, {1});
    std::int32_t c1 = 0;
    std::int32_t c2 = 0;
    CacheBlockRef first = pool.AcquireBlock(0);
    CacheBlockRef second = pool.AcquireBlock(0);
    CacheBlockPinnedCounterBinding binding;
    binding.Bind(first, &c1, &c2);
    CHECK(first.HasPinnedCounterBinding());
    CHECK_FALSE(second.HasPinnedCounterBinding());
    {
        // NOLINTNEXTLINE(performance-unnecessary-copy-initialization): holds a scoped pin reference
        CacheBlockRef first_pin = first;
        CHECK(c1 == 1);
        CHECK(c2 == 1);
        // Rebinding to another block unbinds the previous block cleanly.
        binding.Bind(second, &c1, &c2);
        CHECK_FALSE(first.HasPinnedCounterBinding());
        CHECK(second.HasPinnedCounterBinding());
        CHECK(c1 == 0);
        CHECK(c2 == 0);
        // NOLINTNEXTLINE(performance-unnecessary-copy-initialization): holds a scoped pin reference
        CacheBlockRef second_pin = second;
        CHECK(c1 == 1);
        CHECK(c2 == 1);
    }
    CHECK(c1 == 0);
    CHECK(c2 == 0);
    binding.Reset();
    CHECK_FALSE(second.HasPinnedCounterBinding());
    first.reset();
    second.reset();
    CHECK(pool.NumEmptyLcmBlocks() == 2);
}

}  // namespace
}  // namespace tokenspeed::test
