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

#include <string>
#include <random>
#include <cstdint>
#include <array>
#include <utility>

#include "resource/allocator/req_pool_allocator.h"
#include "cache_event_test_sink.h"

namespace tokenspeed::test {

// Track logical admissions independently of handle and physical slot reuse.
// A move onto a live handle retires its old owner without assigning the
// source again. Dropping an unbound reservation advances only its generation.
TEST_CASE("ReqPoolAllocatorTest.SlotReuseMatchesModel") {
    constexpr unsigned seed = 0x5107;
    std::mt19937 rng(seed);
    constexpr int capacity = 4;
    RecordingCacheEventSink sink;
    ReqPoolAllocator pool(capacity);
    pool.SetEventSink(&sink);
    std::array<ReqPoolIndex, capacity> handles;
    struct Slot {
        std::uint64_t generation = 0;
        std::uint64_t owner = 0;
        bool live = false;
    };
    std::array<Slot, capacity + 1> slots{};
    std::array<int, capacity> held{};
    int free = capacity;
    for (int step = 1; step <= 256; ++step) {
        const auto dst = rng() % capacity;
        const auto src = rng() % capacity;
        const auto before = sink.slots.size();
        CAPTURE(seed, step, src, dst);
        if (held[dst] == 0) {
            auto handle = pool.Allocate();
            const auto row = handle.slot_;
            REQUIRE(row >= 1);
            REQUIRE(row <= capacity);
            auto& slot = slots[row];
            REQUIRE_FALSE(slot.live);
            ++slot.generation;
            REQUIRE(handle.generation() == slot.generation);
            REQUIRE(handle.previous_admission_id() == slot.owner);
            if (step % 5 == 0) {
                handle = ReqPoolIndex{};
                REQUIRE(sink.slots.size() == before);
                REQUIRE(pool.AvailableSlots() == free);
                continue;
            }
            handle.BindOwner("reused", step);
            slot.owner = step;
            slot.live = true;
            held[dst] = row;
            handles[dst] = std::move(handle);
            --free;
            REQUIRE(sink.slots.size() == before + 1);
            REQUIRE(sink.slots.back().assigned);
            REQUIRE(sink.slots.back().slot == row);
            REQUIRE(sink.slots.back().generation == slot.generation);
            REQUIRE(sink.slots.back().admission_id == slot.owner);
        } else {
            const auto row = held[dst];
            auto& retired = slots[row];
            if (src != dst && held[src] != 0) {
                handles[dst] = std::move(handles[src]);
                held[dst] = std::exchange(held[src], 0);
            } else {
                handles[dst] = ReqPoolIndex{};
                held[dst] = 0;
            }
            retired.live = false;
            ++free;
            REQUIRE(sink.slots.size() == before + 1);
            REQUIRE_FALSE(sink.slots.back().assigned);
            REQUIRE(sink.slots.back().slot == row);
            REQUIRE(sink.slots.back().generation == retired.generation);
            REQUIRE(sink.slots.back().admission_id == retired.owner);
        }
        REQUIRE(pool.AvailableSlots() == free);
        for (int i = 0; i < capacity; ++i) {
            REQUIRE(handles[i].valid() == (held[i] != 0));
            if (held[i] != 0) REQUIRE(handles[i].slot_ == held[i]);
        }
    }
}

TEST_CASE("ReqPoolAllocatorTest.RAIIReleasesSlotOnDestruction") {
    ReqPoolAllocator allocator(1);
    {
        auto index = allocator.Allocate();
        CHECK(index.valid());
        CHECK(allocator.AvailableSlots() == 0);
    }
    CHECK(allocator.AvailableSlots() == 1);
}

TEST_CASE("ReqPoolAllocatorTest.MoveAssignmentReleasesPreviouslyOwnedSlot") {
    ReqPoolAllocator allocator(2);
    {
        auto dst = allocator.Allocate();
        auto src = allocator.Allocate();
        REQUIRE(allocator.AvailableSlots() == 0);

        dst = std::move(src);

        CHECK(dst.valid());
        // NOLINTNEXTLINE(bugprone-use-after-move): checks the moved-from state
        CHECK(src.slot_ == -1);
        CHECK(allocator.AvailableSlots() == 1);
    }
    CHECK(allocator.AvailableSlots() == 2);
}

TEST_CASE("ReqPoolAllocatorTest.OwnershipMovesWithoutASecondAssignmentAndReleasesExactlyOnce") {
    RecordingCacheEventSink sink;
    ReqPoolAllocator allocator(1);
    allocator.SetEventSink(&sink);
    {
        auto original = allocator.Allocate();
        original.BindOwner("same-rid", 11);
        const auto generation = original.generation();
        auto moved = std::move(original);
        // NOLINTNEXTLINE(clang-analyzer-cplusplus.Move,bugprone-use-after-move)
        CHECK_FALSE(original.valid());
        CHECK(moved.generation() == generation);
        CHECK(sink.slots.size() == 1u);
        CHECK_THROWS_AS(moved.BindOwner("other", 12), std::logic_error);
    }
    REQUIRE(sink.slots.size() == 2u);
    CHECK(sink.slots[0].assigned);
    CHECK_FALSE(sink.slots[1].assigned);
    CHECK(sink.slots[1].generation == 1u);
    CHECK(sink.slots[1].admission_id == 11u);
    auto reused = allocator.Allocate();
    reused.BindOwner("same-rid", 22);
    REQUIRE(sink.slots.size() == 3u);
    CHECK(sink.slots[2].slot == sink.slots[0].slot);
    CHECK(sink.slots[2].generation == 2u);
    CHECK(sink.slots[2].previous_admission_id == 11u);
    CHECK(sink.slots[2].admission_id == 22u);
}

TEST_CASE("ReqPoolAllocatorTest.MoveAssignmentReleasesTheDestinationOwnerBeforeTakingTheSource") {
    RecordingCacheEventSink sink;
    ReqPoolAllocator allocator(2);
    allocator.SetEventSink(&sink);
    {
        auto first = allocator.Allocate();
        first.BindOwner("a", 11);
        auto second = allocator.Allocate();
        second.BindOwner("b", 22);
        const auto second_slot = second.slot_;
        first = std::move(second);
        REQUIRE(sink.slots.size() == 3u);
        CHECK_FALSE(sink.slots.back().assigned);
        CHECK(sink.slots.back().admission_id == 11u);
        CHECK(first.slot_ == second_slot);
    }
    REQUIRE(sink.slots.size() == 4u);
    CHECK_FALSE(sink.slots.back().assigned);
    CHECK(sink.slots.back().admission_id == 22u);
    CHECK(allocator.AvailableSlots() == 2);
}

TEST_CASE("ReqPoolAllocatorTest.ObservedOwnershipRequiresAnIdentityAndCannotBeEnabledAfterReuse") {
    RecordingCacheEventSink sink;
    ReqPoolAllocator allocator(1);
    allocator.SetEventSink(&sink);
    {
        auto slot = allocator.Allocate();
        CHECK_THROWS_AS(slot.BindOwner("a", 0), std::invalid_argument);
        CHECK(sink.slots.empty());
        slot.BindOwner("a", 1);
    }
    CHECK_THROWS_AS(allocator.SetEventSink(nullptr), std::logic_error);
}

TEST_CASE("ReqPoolAllocatorTest.ObservationOwnsTheRequestIdUntilTheLastHandleMoveReleasesIt") {
    RecordingCacheEventSink sink;
    ReqPoolAllocator allocator(1);
    allocator.SetEventSink(&sink);
    const std::string expected_id(256, 'a');
    {
        auto slot = allocator.Allocate();
        {
            std::string submitted_id = expected_id;
            slot.BindOwner(submitted_id, 11);
            submitted_id.assign(256, 'b');
        }
        auto moved = std::move(slot);
        slot = std::move(moved);
        CHECK(slot.generation() == 1u);
        CHECK(slot.previous_admission_id() == 0u);
        REQUIRE(sink.slots.size() == 1u);
        CHECK(sink.slots.front().request_id == expected_id);
    }
    REQUIRE(sink.slots.size() == 2u);
    CHECK_FALSE(sink.slots.back().assigned);
    CHECK(sink.slots.back().request_id == expected_id);
    CHECK(sink.slots.back().admission_id == 11u);

    // An allocation that never binds must not release the previous owner
    // again, even though this physical slot keeps its generation history.
    {
        auto unbound = allocator.Allocate();
        CHECK(unbound.generation() == 2u);
        CHECK(unbound.previous_admission_id() == 11u);
    }
    CHECK(sink.slots.size() == 2u);
    {
        auto successor = allocator.Allocate();
        successor.BindOwner("next", 22);
        CHECK(successor.generation() == 3u);
        CHECK(successor.previous_admission_id() == 11u);
    }
    REQUIRE(sink.slots.size() == 4u);
    CHECK(sink.slots.back().request_id == "next");
    CHECK(sink.slots.back().generation == 3u);
    CHECK(sink.slots.back().previous_admission_id == 11u);
}

TEST_CASE("ReqPoolAllocatorTest.MovingBetweenAllocatorsPreservesEachOwnersObservation") {
    RecordingCacheEventSink first_sink;
    RecordingCacheEventSink second_sink;
    ReqPoolAllocator first_allocator(1);
    ReqPoolAllocator second_allocator(1);
    first_allocator.SetEventSink(&first_sink);
    second_allocator.SetEventSink(&second_sink);
    {
        auto first = first_allocator.Allocate();
        first.BindOwner("first", 11);
        auto second = second_allocator.Allocate();
        second.BindOwner("second", 22);
        first = std::move(second);
        CHECK(first_allocator.AvailableSlots() == 1);
        CHECK(second_allocator.AvailableSlots() == 0);
        REQUIRE(first_sink.slots.size() == 2u);
        CHECK_FALSE(first_sink.slots.back().assigned);
        CHECK(first_sink.slots.back().request_id == "first");
        CHECK(second_sink.slots.size() == 1u);
    }
    REQUIRE(second_sink.slots.size() == 2u);
    CHECK_FALSE(second_sink.slots.back().assigned);
    CHECK(second_sink.slots.back().request_id == "second");
    CHECK(second_sink.slots.back().admission_id == 22u);
    CHECK(second_allocator.AvailableSlots() == 1);
}

TEST_CASE("ReqPoolAllocatorTest.UnobservedOwnershipStillKeepsGenerationAndBindingSemantics") {
    ReqPoolAllocator allocator(1);
    {
        auto slot = allocator.Allocate();
        slot.BindOwner("first", 11);
        auto moved = std::move(slot);
        CHECK(moved.generation() == 1u);
        CHECK_THROWS_AS(moved.BindOwner("second", 22), std::logic_error);
        // NOLINTNEXTLINE(clang-analyzer-cplusplus.Move,bugprone-use-after-move)
        CHECK_FALSE(slot.valid());
        CHECK(slot.generation() == 0u);
    }
    auto reused = allocator.Allocate();
    CHECK(reused.generation() == 2u);
    CHECK(reused.previous_admission_id() == 11u);
    reused.BindOwner("second", 22);
}

}  // namespace tokenspeed::test
