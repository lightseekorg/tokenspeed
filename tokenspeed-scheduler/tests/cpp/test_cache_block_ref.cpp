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
#include <gtest/gtest.h>

#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "cache/core/block_pool.h"
#include "cache/core/cache_block_ref.h"
#include "cache/tier/peer_exports.h"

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

TEST(CacheBlockRefTest, PeerUnpinDropsStrongReferenceBeforeOwnerCallbacks) {
    BlockPool pool(4, {1});
    const auto initial = pool.NumEmptyLcmBlocks();
    auto owner = pool.AcquireBlock(0);
    std::vector<CacheBlockRef> held{owner};
    PeerPinRelease ticket(held);
    int callbacks = 0;
    CacheBlockUniqueObserver observer;
    observer.Observe(owner, [](void* count) noexcept { ++*static_cast<int*>(count); }, &callbacks);
    std::thread peer([&] {
        EXPECT_TRUE(ticket.Release());
        EXPECT_TRUE(ticket.Release());
    });
    peer.join();
    EXPECT_EQ(owner.use_count(), 1);
    EXPECT_EQ(callbacks, 0);
    ticket.Close();
    EXPECT_EQ(callbacks, 1);
    EXPECT_EQ(owner.use_count(), 1);
    owner.reset();
    EXPECT_EQ(pool.NumEmptyLcmBlocks(), initial);
}

TEST(CacheBlockRefTest, TwoRemoteUnpinsKeepControlUntilOwnerRetiresIt) {
    BlockPool pool(4, {1});
    const auto initial = pool.NumEmptyLcmBlocks();
    auto owner = pool.AcquireBlock(0);
    std::vector<CacheBlockRef> left{owner};
    std::vector<CacheBlockRef> right{std::move(owner)};
    PeerPinRelease a(left), b(right);
    std::thread first([&] { EXPECT_TRUE(a.Release()); });
    std::thread second([&] { EXPECT_TRUE(b.Release()); });
    first.join();
    second.join();
    EXPECT_EQ(pool.NumEmptyLcmBlocks(), initial - 1);
    b.Close();
    a.Close();
    EXPECT_EQ(pool.NumEmptyLcmBlocks(), initial);
}

TEST(CacheBlockRefTest, ClosingUnreleasedTicketRevokesItsSpan) {
    BlockPool pool(4, {1});
    auto owner = pool.AcquireBlock(0);
    std::vector<CacheBlockRef> held{owner};
    PeerPinRelease ticket(held);
    ticket.Close();
    held.clear();
    EXPECT_FALSE(ticket.Release());
    EXPECT_TRUE(owner.unique());
}

TEST(CacheBlockRefTest, AcquireReturnsUniqueOwningHandle) {
    BlockPool pool(/*num_lcm_blocks=*/4, {1});
    const std::int32_t free_before = pool.NumEmptyLcmBlocks();

    CacheBlockRef ref = pool.AcquireBlock(/*group_id=*/0);

    ASSERT_TRUE(ref);
    EXPECT_TRUE(ref);
    EXPECT_EQ(ref.use_count(), 1);
    EXPECT_TRUE(ref.unique());
    EXPECT_EQ(pool.NumEmptyLcmBlocks(), free_before - 1);
}

TEST(CacheBlockRefTest, CopySharesControlAndLastOwnerReturnsBlock) {
    BlockPool pool(4, {1});
    const std::int32_t free_before = pool.NumEmptyLcmBlocks();
    CacheBlockRef first = pool.AcquireBlock(/*group_id=*/0);
    const std::int32_t block_id = first->Location().lcm_block_id;

    {
        CacheBlockRef second = first;
        EXPECT_EQ(second, first);
        EXPECT_EQ(second->Location().lcm_block_id, block_id);
        EXPECT_EQ(first.use_count(), 2);
        EXPECT_EQ(second.use_count(), 2);
        EXPECT_FALSE(first.unique());

        first.reset();
        EXPECT_FALSE(first);
        EXPECT_EQ(second.use_count(), 1);
        EXPECT_EQ(pool.NumEmptyLcmBlocks(), free_before - 1);
    }

    EXPECT_EQ(pool.NumEmptyLcmBlocks(), free_before);
}

TEST(CacheBlockRefTest, LastOwnerRetiresHostReservationEvenWithOutstandingWriteTicket) {
    BlockPool pool(2, {2}, HostTailConfig{.group = 0, .parts = 2, .tail_slots_per_parent = 2});
    const auto& tails = pool.HostTails();
    EXPECT_TRUE(pool.AcquireBlocks(0, 2).empty());
    EXPECT_TRUE(pool.AcquireBlocksInBuckets(0, std::array{0, 0}).empty());
    EXPECT_EQ(pool.NumEmptyLcmBlocks(), 2);

    CacheBlockRef first = pool.AcquireBlock(0);
    const auto block = pool.ResolveCacheBlockId(0, first->Location());
    const auto stale = tails->BeginWrite({block});
    CacheBlockRef pin = first;
    first.reset();
    EXPECT_FALSE(pool.AcquireBlock(0));
    pin.reset();
    EXPECT_EQ(tails->Occupied(), 0);

    // Returning the last owner releases its spill parent first. Rotate the FIFO to reuse the same KV ID.
    pool.AcquireBlock(0).reset();
    CacheBlockRef replacement = pool.AcquireBlock(0);
    ASSERT_EQ(pool.ResolveCacheBlockId(0, replacement->Location()), block);
    const auto current = tails->BeginWrite({block});
    EXPECT_THROW(tails->Report(stale, {1, 1}), std::logic_error);
    tails->Report(current, {1, 0});
    tails->Commit({block});
    EXPECT_EQ(tails->Occupied(), 1);
    replacement.reset();
    EXPECT_EQ(tails->Occupied(), 0);
}

TEST(CacheBlockRefTest, HostSpillsShareWholeParentsWithOtherGroups) {
    BlockPool pool(4, {3, 1}, HostTailConfig{.group = 0, .parts = 2, .tail_slots_per_parent = 4});
    const auto& tails = pool.HostTails();
    auto kv = pool.AcquireBlocksInBuckets(0, std::array{0, 0, 0});
    ASSERT_EQ(kv.size(), 3);
    EXPECT_EQ(pool.NumEmptyLcmBlocks(), 1);
    auto state = pool.AcquireBlock(1);
    EXPECT_TRUE(state);
    EXPECT_FALSE(pool.AcquireBlock(0));
    std::vector<std::int32_t> ids;
    for (const auto& block : kv) ids.push_back(pool.ResolveCacheBlockId(0, block->Location()));
    auto write = tails->BeginWrite(ids);
    tails->Report(write, {0, 0, 0, 0, 1, 0});
    EXPECT_FALSE(pool.AcquireBlock(1));
    tails->Commit(ids);
    EXPECT_EQ(pool.NumEmptyLcmBlocks(), 1);
    EXPECT_EQ(tails->Occupied(), 1);
    EXPECT_EQ(tails->ReadIds(ids), (std::vector<std::int32_t>{-1, -1, -1, -1, write.ids[4], -1}));
    auto second_state = pool.AcquireBlock(1);
    ASSERT_TRUE(second_state);
    auto held = kv.back();
    kv.pop_back();
    EXPECT_FALSE(pool.AcquireBlock(1));
    held.reset();
    EXPECT_EQ(pool.NumEmptyLcmBlocks(), 1);
    EXPECT_EQ(tails->Occupied(), 0);
    auto third_state = pool.AcquireBlock(1);
    EXPECT_TRUE(third_state);
    EXPECT_FALSE(pool.AcquireBlock(0));
}

TEST(CacheBlockRefTest, JointAllocationRejectsOverflowBeforeTouchingTheFifo) {
    BlockPool pool(4, {3}, HostTailConfig{.group = 0, .parts = 2, .tail_slots_per_parent = 2});
    EXPECT_EQ(pool.NumAvailableSlots(0), 3);
    EXPECT_TRUE(pool.AcquireBlocksInBuckets(0, std::array{0, 0, 0, 0}).empty());
    EXPECT_TRUE(pool.AcquireBlocks(0, 4).empty());
    EXPECT_EQ(pool.NumEmptyLcmBlocks(), 4);
    auto kv = pool.AcquireUpToBlocks(0, 100);
    ASSERT_EQ(kv.size(), 3);
    EXPECT_EQ(kv.front()->Location().lcm_block_id, 1);
    EXPECT_EQ(pool.HostTails()->Occupied(), 6);
    kv.clear();
    EXPECT_EQ(pool.NumEmptyLcmBlocks(), 4);
    EXPECT_EQ(pool.NumOccupiedSlots(), 0);
}

TEST(CacheBlockRefTest, PlacementAtAHoleReservesTailsBeforeHandingOutTheBlock) {
    BlockPool pool(2, {3}, HostTailConfig{.group = 0, .parts = 2, .tail_slots_per_parent = 2});
    const auto& tails = pool.HostTails();
    const auto first = pool.AcquireBlock(0);
    ASSERT_TRUE(first);
    const CacheBlockLocation hole{first->Location().lcm_block_id, 2};
    EXPECT_FALSE(pool.AcquireBlockAt(0, hole));
    EXPECT_FALSE(pool.IsOccupied(hole));

    const auto id = pool.ResolveCacheBlockId(0, first->Location());
    tails->Report(tails->BeginWrite({id}), {0, 0});
    tails->Commit({id});
    auto placed = pool.AcquireBlockAt(0, hole);
    ASSERT_TRUE(placed);
    EXPECT_EQ(placed->Location(), hole);
    const auto placed_id = pool.ResolveCacheBlockId(0, hole);
    const auto write = tails->BeginWrite({placed_id});
    tails->Report(write, {1, 0});
    tails->Commit({placed_id});
    EXPECT_EQ(tails->ReadIds({placed_id}), (std::vector<std::int32_t>{write.ids[0], -1}));
    placed.reset();
    EXPECT_EQ(pool.NumEmptyLcmBlocks(), 1);
}

TEST(CacheBlockRefTest, SpillIdsMustFitInt32) {
    const HostTailConfig config{.group = 0, .parts = 1, .tail_slots_per_parent = 1 << 30};
    EXPECT_THROW(BlockPool(2, {1}, config), std::invalid_argument);
}

TEST(CacheBlockRefTest, CopyAssignmentReleasesPreviousBlock) {
    BlockPool pool(4, {1});
    const std::int32_t free_before = pool.NumEmptyLcmBlocks();
    CacheBlockRef first = pool.AcquireBlock(/*group_id=*/0);
    CacheBlockRef second = pool.AcquireBlock(/*group_id=*/0);
    const std::int32_t first_id = first->Location().lcm_block_id;

    second = first;

    EXPECT_EQ(second, first);
    EXPECT_EQ(second->Location().lcm_block_id, first_id);
    EXPECT_EQ(first.use_count(), 2);
    EXPECT_EQ(pool.NumEmptyLcmBlocks(), free_before - 1);
}

TEST(CacheBlockRefTest, MoveTransfersWithoutChangingCount) {
    BlockPool pool(4, {1});
    CacheBlockRef source = pool.AcquireBlock(/*group_id=*/0);
    const std::int32_t block_id = source->Location().lcm_block_id;

    CacheBlockRef target = std::move(source);

    // NOLINTNEXTLINE(bugprone-use-after-move): checks the moved-from state
    EXPECT_FALSE(source);
    EXPECT_EQ(target->Location().lcm_block_id, block_id);
    EXPECT_EQ(target.use_count(), 1);
}

TEST(CacheBlockRefTest, MoveAssignmentReleasesPreviousBlock) {
    BlockPool pool(4, {1});
    const std::int32_t free_before = pool.NumEmptyLcmBlocks();
    CacheBlockRef holder = pool.AcquireBlock(/*group_id=*/0);
    CacheBlockRef incoming = pool.AcquireBlock(/*group_id=*/0);
    const std::int32_t incoming_id = incoming->Location().lcm_block_id;

    holder = std::move(incoming);

    EXPECT_EQ(holder->Location().lcm_block_id, incoming_id);
    // NOLINTNEXTLINE(bugprone-use-after-move): checks the moved-from state
    EXPECT_FALSE(incoming);
    EXPECT_EQ(holder.use_count(), 1);
    EXPECT_EQ(pool.NumEmptyLcmBlocks(), free_before - 1);
}

TEST(CacheBlockRefTest, EmptyRefHasSharedPtrNullSemantics) {
    BlockPool pool(4, {1});
    const std::int32_t free_before = pool.NumEmptyLcmBlocks();

    CacheBlockRef first;
    CacheBlockRef second = first;

    EXPECT_FALSE(first);
    EXPECT_FALSE(second);
    EXPECT_EQ(first.use_count(), 0);
    EXPECT_FALSE(first.unique());
    first.reset();
    second.reset();
    EXPECT_EQ(pool.NumEmptyLcmBlocks(), free_before);
}

TEST(CacheBlockRefTest, SwapExchangesOwnershipWithoutChangingCounts) {
    BlockPool pool(4, {1});
    CacheBlockRef first = pool.AcquireBlock(/*group_id=*/0);
    CacheBlockRef second = pool.AcquireBlock(/*group_id=*/0);
    const std::int32_t first_id = first->Location().lcm_block_id;
    const std::int32_t second_id = second->Location().lcm_block_id;

    swap(first, second);

    EXPECT_EQ(first->Location().lcm_block_id, second_id);
    EXPECT_EQ(second->Location().lcm_block_id, first_id);
    EXPECT_EQ(first.use_count(), 1);
    EXPECT_EQ(second.use_count(), 1);
}

TEST(CacheBlockRefTest, SelfAssignmentKeepsOwnership) {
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

    EXPECT_EQ(ref->Location().lcm_block_id, block_id);
    EXPECT_EQ(ref.use_count(), 1);
}

TEST(CacheBlockRefTest, VectorCopiesKeepBlockPinnedUntilLastCopyDies) {
    BlockPool pool(4, {1});
    const std::int32_t free_before = pool.NumEmptyLcmBlocks();
    CacheBlockRef original = pool.AcquireBlock(/*group_id=*/0);
    std::vector<CacheBlockRef> refs(8, original);
    EXPECT_EQ(original.use_count(), 9);

    original.reset();
    EXPECT_EQ(refs.front().use_count(), 8);
    EXPECT_EQ(pool.NumEmptyLcmBlocks(), free_before - 1);

    refs.clear();
    EXPECT_EQ(pool.NumEmptyLcmBlocks(), free_before);
}

TEST(CacheBlockRefTest, LastOwnerDestroysDynamicBlockAndReleasesExactSlot) {
    BlockPool pool(1, {2});
    CacheBlockRef first = pool.AcquireBlock(/*group_id=*/0);
    CacheBlockRef last = first;
    const CacheBlockLocation location = first->Location();

    first.reset();
    EXPECT_TRUE(pool.IsOccupied(location));
    last.reset();
    EXPECT_FALSE(pool.IsOccupied(location));
    EXPECT_EQ(pool.BoundGroup(location.lcm_block_id), std::nullopt);
}

TEST(CacheBlockRefTest, UniqueObserverFiresOnceAfterAllOtherOwnersRelease) {
    BlockPool pool(1, {1});
    CacheBlockRef owner = pool.AcquireBlock(0);
    CacheBlockRef second = owner;
    CacheBlockRef third = owner;
    CacheBlockUniqueObserver observer;
    int notifications = 0;
    observer.Observe(owner, [](void* context) noexcept { ++*static_cast<int*>(context); }, &notifications);
    second.reset();
    EXPECT_EQ(notifications, 0);
    third.reset();
    EXPECT_TRUE(owner.unique());
    EXPECT_EQ(notifications, 1);
    second = owner;
    second.reset();
    EXPECT_EQ(notifications, 1);
}

TEST(CacheBlockRefTest, UniqueObserverCanCancelAnotherPendingObserverAndDestroyBlock) {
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

    EXPECT_EQ(context.notifications, 1);
    EXPECT_EQ(cancelled_notifications, 0);
    EXPECT_EQ(pool.NumEmptyLcmBlocks(), 1);
}

TEST(CacheBlockRefTest, UniqueObserverCanBeCancelledOrRebound) {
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
    EXPECT_EQ(notifications, 0);
    observer.Reset();
    second_pin.reset();
    EXPECT_EQ(notifications, 0);
    observer.Observe(first, notify, &notifications);
    EXPECT_EQ(notifications, 1);
}

TEST(CacheBlockRefTest, ObserverCanReleaseAndImmediatelyReuseItsControlStorage) {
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
    ASSERT_TRUE(owner);
    EXPECT_EQ(owner->Location(), location);
    EXPECT_TRUE(owner.unique());
    EXPECT_EQ(context.notifications, 1);
    second = owner;
    second.reset();
    EXPECT_EQ(context.notifications, 1);
    owner.reset();
    EXPECT_EQ(pool.NumEmptyLcmBlocks(), 1);
}

TEST(CacheBlockRefTest, LiveControlsStayStableWhileOtherControlsGrowAndRecycle) {
    BlockPool pool(2000, {2});
    auto anchor = pool.AcquireBlock(0);
    const CacheBlock* address = &*anchor;
    const auto location = anchor->Location();
    for (int repeat = 0; repeat < 3; ++repeat) {
        std::vector<CacheBlockRef> blocks;
        for (int i = 0; i < 3999; ++i) blocks.push_back(pool.AcquireBlock(0));
        EXPECT_EQ(pool.NumEmptyLcmBlocks(), 0);
        EXPECT_EQ(&*anchor, address);
        EXPECT_EQ(anchor->Location(), location);
        EXPECT_TRUE(anchor.unique());
        blocks.clear();
        EXPECT_EQ(pool.NumEmptyLcmBlocks(), 1999);
    }
    anchor.reset();
    EXPECT_EQ(pool.NumEmptyLcmBlocks(), 2000);
}

TEST(CacheBlockRefTest, PinnedCounterBindingTracksPrimaryAndSecondaryAcrossTransitions) {
    BlockPool pool(2, {1});
    std::int32_t primary = 0;
    std::int32_t secondary = 0;

    CacheBlockRef external;
    {
        CacheBlockRef owner = pool.AcquireBlock(0);
        CacheBlockPinnedCounterBinding binding;
        binding.Bind(owner, &primary, &secondary);
        EXPECT_EQ(primary, 0);
        EXPECT_EQ(secondary, 0);
        EXPECT_FALSE(owner.IsSharedOrPending());

        {
            CacheBlockRef pin1 = owner;
            EXPECT_EQ(primary, 1);
            EXPECT_EQ(secondary, 1);
            EXPECT_TRUE(owner.IsSharedOrPending());

            CacheBlockRef pin2 = pin1;
            EXPECT_EQ(primary, 1);
            EXPECT_EQ(secondary, 1);

            pin1.reset();
            EXPECT_EQ(primary, 1);
            EXPECT_EQ(secondary, 1);
        }
        EXPECT_EQ(primary, 0);
        EXPECT_EQ(secondary, 0);
        EXPECT_FALSE(owner.IsSharedOrPending());

        // Binding an already-shared block immediately counts it; leaving scope
        // unbinds before the external reference dies.
        external = owner;
        EXPECT_EQ(primary, 1);
        EXPECT_EQ(secondary, 1);
    }
    EXPECT_EQ(primary, 0);
    EXPECT_EQ(secondary, 0);
    external.reset();
    EXPECT_EQ(primary, 0);
    EXPECT_EQ(secondary, 0);
    EXPECT_EQ(pool.NumEmptyLcmBlocks(), 2);
}

TEST(CacheBlockRefTest, PinnedCounterBindingStaysConsistentAcrossPeerReleaseAndClose) {
    BlockPool pool(2, {1});
    std::int32_t primary = 0;
    std::int32_t secondary = 0;
    CacheBlockRef owner = pool.AcquireBlock(0);
    std::vector<CacheBlockRef> held{owner};
    CacheBlockPinnedCounterBinding binding;
    binding.Bind(owner, &primary, &secondary);
    EXPECT_EQ(primary, 1);
    EXPECT_EQ(secondary, 1);

    PeerPinRelease ticket(held);
    std::thread peer([&] { EXPECT_TRUE(ticket.Release()); });
    peer.join();
    EXPECT_EQ(owner.use_count(), 1u);
    EXPECT_TRUE(owner.IsSharedOrPending());
    EXPECT_EQ(primary, 1);
    EXPECT_EQ(secondary, 1);

    // Retaining while kPending is set must not double-count.
    {
        // NOLINTNEXTLINE(performance-unnecessary-copy-initialization): holds a scoped pin reference
        CacheBlockRef local = owner;
        EXPECT_EQ(primary, 1);
        EXPECT_EQ(secondary, 1);
        ticket.Close();
        EXPECT_EQ(primary, 1);
        EXPECT_EQ(secondary, 1);
    }
    EXPECT_EQ(primary, 0);
    EXPECT_EQ(secondary, 0);
    EXPECT_FALSE(owner.IsSharedOrPending());
    binding.Reset();
    owner.reset();
    EXPECT_EQ(pool.NumEmptyLcmBlocks(), 2);
}

TEST(CacheBlockRefTest, PinnedCounterBindingUnbindsCleanlyBeforeDeferredPeerClose) {
    BlockPool pool(2, {1});
    std::int32_t primary = 0;
    std::int32_t secondary = 0;
    CacheBlockRef owner = pool.AcquireBlock(0);
    std::vector<CacheBlockRef> held{owner};
    CacheBlockPinnedCounterBinding binding;
    binding.Bind(owner, &primary, &secondary);
    ASSERT_EQ(primary, 1);

    PeerPinRelease ticket(held);
    std::thread peer([&] { EXPECT_TRUE(ticket.Release()); });
    peer.join();
    EXPECT_TRUE(owner.IsSharedOrPending());

    // Simulate eviction while kPending is still armed: unbind and drop owner
    // before Close() runs on the scheduler thread.
    binding.Reset();
    EXPECT_EQ(primary, 0);
    EXPECT_EQ(secondary, 0);
    owner.reset();
    EXPECT_EQ(pool.NumEmptyLcmBlocks(), 1);

    ticket.Close();
    EXPECT_EQ(primary, 0);
    EXPECT_EQ(secondary, 0);
    EXPECT_EQ(pool.NumEmptyLcmBlocks(), 2);
}

TEST(CacheBlockRefTest, PinnedCounterBindingHandlesConcurrentRetainAndReleaseWithPeerUnpin) {
    BlockPool pool(2, {1});
    std::int32_t primary = 0;
    std::int32_t secondary = 0;
    for (int iter = 0; iter < 200; ++iter) {
        CacheBlockRef owner = pool.AcquireBlock(0);
        std::vector<CacheBlockRef> held{owner};
        CacheBlockPinnedCounterBinding binding;
        binding.Bind(owner, &primary, &secondary);
        ASSERT_EQ(primary, 1);
        ASSERT_EQ(secondary, 1);

        PeerPinRelease ticket(held);
        std::thread peer([&] { EXPECT_TRUE(ticket.Release()); });
        {
            // NOLINTNEXTLINE(performance-unnecessary-copy-initialization): holds a scoped pin reference
            CacheBlockRef local = owner;
            EXPECT_EQ(primary, 1);
            EXPECT_EQ(secondary, 1);
        }
        peer.join();
        ticket.Close();
        EXPECT_EQ(primary, 0);
        EXPECT_EQ(secondary, 0);
        binding.Reset();
        owner.reset();
    }
    EXPECT_EQ(pool.NumEmptyLcmBlocks(), 2);
}

TEST(CacheBlockRefTest, PinnedCounterBindingCompactLayoutAndRebind) {
    static_assert(sizeof(internal_cache_block_ref::CacheBlockControl) <= 64);
    static_assert(sizeof(CacheBlockPinnedCounterBinding) == sizeof(void*));
    BlockPool pool(2, {1});
    std::int32_t c1 = 0;
    std::int32_t c2 = 0;
    CacheBlockRef first = pool.AcquireBlock(0);
    CacheBlockRef second = pool.AcquireBlock(0);
    CacheBlockPinnedCounterBinding binding;
    binding.Bind(first, &c1, &c2);
    EXPECT_TRUE(first.HasPinnedCounterBinding());
    EXPECT_FALSE(second.HasPinnedCounterBinding());
    {
        // NOLINTNEXTLINE(performance-unnecessary-copy-initialization): holds a scoped pin reference
        CacheBlockRef first_pin = first;
        EXPECT_EQ(c1, 1);
        EXPECT_EQ(c2, 1);
        // Rebinding to another block unbinds the previous block cleanly.
        binding.Bind(second, &c1, &c2);
        EXPECT_FALSE(first.HasPinnedCounterBinding());
        EXPECT_TRUE(second.HasPinnedCounterBinding());
        EXPECT_EQ(c1, 0);
        EXPECT_EQ(c2, 0);
        // NOLINTNEXTLINE(performance-unnecessary-copy-initialization): holds a scoped pin reference
        CacheBlockRef second_pin = second;
        EXPECT_EQ(c1, 1);
        EXPECT_EQ(c2, 1);
    }
    EXPECT_EQ(c1, 0);
    EXPECT_EQ(c2, 0);
    binding.Reset();
    EXPECT_FALSE(second.HasPinnedCounterBinding());
    first.reset();
    second.reset();
    EXPECT_EQ(pool.NumEmptyLcmBlocks(), 2);
}

}  // namespace
}  // namespace tokenspeed::test
