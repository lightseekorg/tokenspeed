// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/loader/buffer_allocator.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <initializer_list>
#include <random>
#include <vector>

#include "base/test_macros.h"

namespace futuretensor::test {

CATCH_TEST_CASE("BufferAllocatorTest.RoundsUpAndGivesEmptyRequestsOneUnit") {
  BufferAllocator allocator{64, 16};
  CATCH_CHECK(allocator.Allocate(0) == 0u);
  CATCH_CHECK(allocator.Allocate(17) == 16u);
  CATCH_CHECK(allocator.FreeBytes() == 16u);
  CATCH_CHECK(allocator.Allocate(17) == std::nullopt);
  CATCH_CHECK(allocator.Allocate(16) == 48u);
  CATCH_CHECK(allocator.FreeBytes() == 0u);
}

CATCH_TEST_CASE("BufferAllocatorTest.PicksTheLowestSufficientRange") {
  BufferAllocator allocator{160, 16};
  const auto first = allocator.Allocate(48);
  const auto second = allocator.Allocate(16);
  const auto third = allocator.Allocate(32);
  const auto fourth = allocator.Allocate(16);
  CATCH_REQUIRE((first && second && third && fourth));
  CATCH_CHECK(allocator.Release(*first).ok());
  CATCH_CHECK(allocator.Release(*third).ok());
  CATCH_CHECK(allocator.Allocate(32) == 0u);
  CATCH_CHECK(allocator.Allocate(32) == 64u);
  CATCH_CHECK(allocator.Allocate(48) == 112u);
}

CATCH_TEST_CASE("BufferAllocatorTest.CoalescesWithBothNeighbours") {
  BufferAllocator allocator{96, 16};
  const auto first = allocator.Allocate(32);
  const auto second = allocator.Allocate(32);
  const auto third = allocator.Allocate(32);
  CATCH_REQUIRE((first && second && third));
  CATCH_CHECK(allocator.Release(*first).ok());
  CATCH_CHECK(allocator.Release(*third).ok());
  CATCH_CHECK(allocator.Allocate(64) == std::nullopt);
  CATCH_CHECK(allocator.Release(*second).ok());
  CATCH_CHECK(allocator.Allocate(96) == 0u);
}

CATCH_TEST_CASE("BufferAllocatorTest.RejectsUnknownAndRepeatedReleases") {
  BufferAllocator allocator{64, 16};
  const auto offset = allocator.Allocate(16);
  CATCH_REQUIRE(offset);
  CATCH_CHECK(allocator.Release(32).code() == StatusCode::kInternal);
  CATCH_CHECK(allocator.Release(*offset).ok());
  CATCH_CHECK(allocator.Release(*offset).code() == StatusCode::kInternal);
}

CATCH_TEST_CASE("BufferAllocatorTest.MatchesFreeSpaceThroughFragmentationAndReuse") {
  constexpr std::size_t kAlignment = 16;
  std::array<bool, 16> used{};
  BufferAllocator allocator{used.size() * kAlignment, kAlignment};
  struct Allocation {
    std::size_t first;
    std::size_t units;
  };
  std::vector<Allocation> live;
  // Allocate more often than we release to keep this reproducible trace under memory pressure.
  std::minstd_rand rng;
  for (int step = 0; step < 256; ++step) {
    CATCH_CAPTURE(step, used);
    if (!live.empty() && rng() % 3 == 0) {
      const auto index = rng() % live.size();
      const auto [first, units] = live[index];
      CATCH_REQUIRE(allocator.Release(first * kAlignment).ok());
      std::fill_n(used.begin() + first, units, false);
      live[index] = live.back();
      live.pop_back();
    } else {
      const std::size_t bytes = rng() % (5 * kAlignment);
      const std::size_t units = bytes == 0 ? 1 : 1 + (bytes - 1) / kAlignment;
      const bool fits = !std::ranges::search_n(used, units, false).empty();
      const auto offset = allocator.Allocate(bytes);
      CATCH_CAPTURE(bytes, offset);
      CATCH_REQUIRE(offset.has_value() == fits);
      if (offset) {
        CATCH_REQUIRE(*offset % kAlignment == 0);
        const auto first = *offset / kAlignment;
        CATCH_REQUIRE(first <= used.size() - units);
        for (std::size_t i = first; i < first + units; ++i) {
          CATCH_REQUIRE_FALSE(used[i]);
          used[i] = true;
        }
        live.push_back({first, units});
      }
    }
    const auto free_units = static_cast<std::size_t>(std::ranges::count(used, false));
    CATCH_REQUIRE(allocator.FreeBytes() == free_units * kAlignment);
  }
}

CATCH_TEST_CASE("DeviceBufferAllocatorTest.OnlyTensorsPastTheWrapMayUseTheEscapeRegion") {
  DeviceBufferAllocator allocator{96, 32, 16};
  CATCH_REQUIRE(allocator.Allocate(32, 0) == 0u);
  CATCH_REQUIRE(allocator.Allocate(32, 0) == 32u);
  CATCH_CHECK_FALSE(allocator.Allocate(16, 0));
  CATCH_REQUIRE(allocator.Allocate(32, 1) == 64u);
  CATCH_CHECK_FALSE(allocator.Allocate(16, 1));

  CATCH_REQUIRE(allocator.Release(32).ok());
  CATCH_CHECK(allocator.Allocate(32, 1) == 32u);
  CATCH_REQUIRE(allocator.Release(64).ok());
  CATCH_CHECK_FALSE(allocator.Allocate(16, 0));
  CATCH_CHECK(allocator.Allocate(32, 1) == 64u);
}

CATCH_TEST_CASE("DeviceBufferAllocatorTest.FreeSpaceCannotSpanTheEscapeBoundary") {
  constexpr std::size_t kUnit = 16;
  std::array<std::size_t, 4> order{0, 1, 2, 3};
  do {
    CATCH_CAPTURE(order);
    DeviceBufferAllocator allocator{4 * kUnit, 2 * kUnit, kUnit};
    for (std::size_t i = 0; i < order.size(); ++i) {
      CATCH_REQUIRE(allocator.Allocate(kUnit, i < 2 ? 0 : 1) == i * kUnit);
    }
    std::array<bool, 4> free{};
    for (const auto slot : order) {
      CATCH_CAPTURE(slot);
      CATCH_REQUIRE(allocator.Release(slot * kUnit).ok());
      free[slot] = true;
      const bool common = free[0] && free[1];
      for (const int phase : {0, 1}) {
        const bool escape = phase == 1 && free[2] && free[3];
        const auto offset = allocator.Allocate(2 * kUnit, phase);
        CATCH_REQUIRE(offset.has_value() == (common || escape));
        if (offset) {
          CATCH_CHECK(*offset == (escape ? 2 * kUnit : 0));
          CATCH_REQUIRE(allocator.Release(*offset).ok());
        }
      }
    }
  } while (std::ranges::next_permutation(order).found);
}

}  // namespace futuretensor::test
