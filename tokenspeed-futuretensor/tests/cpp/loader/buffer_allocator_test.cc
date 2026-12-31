// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/loader/buffer_allocator.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <optional>
#include <random>
#include <vector>

#include "base/test_macros.h"

namespace futuretensor::test {

namespace {

// FUTURETENSOR_TEST_SEED replays one random trace. FUTURETENSOR_TEST_ITERATIONS sets how many seeds run.
std::uint32_t FromEnvironment(const char* name, std::uint32_t fallback) {
  const char* value = std::getenv(name);
  return value == nullptr ? fallback : static_cast<std::uint32_t>(std::strtoul(value, nullptr, 10));
}

// One flag per alignment unit, set while the unit is allocated.
using UsedUnits = std::vector<bool>;

// A first-fit scan must pick the lowest run of free units in [begin, end) that is long enough.
std::optional<std::size_t> LowestFreeRun(const UsedUnits& used, std::size_t begin, std::size_t end, std::size_t units) {
  const auto last = used.begin() + static_cast<std::ptrdiff_t>(end);
  const auto run = std::search_n(used.begin() + static_cast<std::ptrdiff_t>(begin), last, units, false);
  return run == last ? std::nullopt : std::optional{static_cast<std::size_t>(run - used.begin())};
}

struct UnitRange {
  std::size_t first_unit;
  std::size_t units;
};

}  // namespace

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

CATCH_TEST_CASE("BufferAllocatorTest.MatchesABitmapModelThatPicksTheLowestSufficientRun") {
  const std::uint32_t first_seed = FromEnvironment("FUTURETENSOR_TEST_SEED", 1);
  const std::uint32_t iterations = FromEnvironment("FUTURETENSOR_TEST_ITERATIONS", 24);
  for (std::uint32_t seed = first_seed; seed != first_seed + iterations; ++seed) {
    std::minstd_rand rng{seed};
    const std::size_t alignment = std::size_t{1} << (rng() % 13);
    const std::size_t capacity_units = 1 + rng() % 40;
    const std::size_t largest_units = 1 + rng() % 8;
    // Seeds differ in how full the buffer runs.
    const std::size_t release_one_in = 2 + rng() % 3;
    BufferAllocator allocator{capacity_units * alignment, alignment};
    UsedUnits used(capacity_units);
    std::vector<UnitRange> live;
    for (int step = 0; step < 384; ++step) {
      CATCH_CAPTURE(seed, step, alignment, capacity_units);
      if (!live.empty() && rng() % release_one_in == 0) {
        const std::size_t index = rng() % live.size();
        const auto [first_unit, units] = live[index];
        CATCH_REQUIRE(allocator.Release(first_unit * alignment).ok());
        std::fill_n(used.begin() + static_cast<std::ptrdiff_t>(first_unit), units, false);
        live[index] = live.back();
        live.pop_back();
      } else {
        const std::size_t bytes = rng() % (largest_units * alignment + 1);
        const std::size_t units = bytes == 0 ? 1 : 1 + (bytes - 1) / alignment;
        const std::optional<std::size_t> first_unit = LowestFreeRun(used, 0, capacity_units, units);
        const std::optional<std::size_t> offset = allocator.Allocate(bytes);
        CATCH_CAPTURE(bytes, offset.value_or(SIZE_MAX), first_unit.value_or(SIZE_MAX));
        CATCH_REQUIRE(offset.has_value() == first_unit.has_value());
        if (offset) {
          CATCH_REQUIRE(*offset == *first_unit * alignment);
          std::fill_n(used.begin() + static_cast<std::ptrdiff_t>(*first_unit), units, true);
          live.push_back({*first_unit, units});
        }
      }
      // Only the first unit of a live allocation names it.
      const std::size_t probed_unit = rng() % capacity_units;
      if (!std::ranges::contains(live, probed_unit, &UnitRange::first_unit)) {
        CATCH_REQUIRE(allocator.Release(probed_unit * alignment).code() == StatusCode::kInternal);
      }
      const auto free_units = static_cast<std::size_t>(std::count(used.begin(), used.end(), false));
      CATCH_REQUIRE(allocator.FreeBytes() == free_units * alignment);
    }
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

CATCH_TEST_CASE("DeviceBufferAllocatorTest.MatchesATwoRegionBitmapModel") {
  const std::uint32_t first_seed = FromEnvironment("FUTURETENSOR_TEST_SEED", 1);
  const std::uint32_t iterations = FromEnvironment("FUTURETENSOR_TEST_ITERATIONS", 24);
  for (std::uint32_t seed = first_seed; seed != first_seed + iterations; ++seed) {
    std::minstd_rand rng{seed};
    const std::size_t alignment = std::size_t{1} << (rng() % 13);
    const std::size_t escape_begin_unit = 1 + rng() % 24;
    const std::size_t capacity_units = escape_begin_unit + 1 + rng() % 12;
    const std::size_t largest_units = 1 + rng() % 6;
    const std::size_t release_one_in = 2 + rng() % 3;
    DeviceBufferAllocator allocator{capacity_units * alignment, (capacity_units - escape_begin_unit) * alignment,
                                    alignment};
    UsedUnits used(capacity_units);
    std::vector<UnitRange> live;
    for (int step = 0; step < 384; ++step) {
      CATCH_CAPTURE(seed, step, alignment, escape_begin_unit, capacity_units);
      if (!live.empty() && rng() % release_one_in == 0) {
        const std::size_t index = rng() % live.size();
        const auto [first_unit, units] = live[index];
        CATCH_REQUIRE(allocator.Release(first_unit * alignment).ok());
        std::fill_n(used.begin() + static_cast<std::ptrdiff_t>(first_unit), units, false);
        live[index] = live.back();
        live.pop_back();
        continue;
      }
      const int ring_phase = static_cast<int>(rng() % 2);
      const std::size_t bytes = rng() % (largest_units * alignment + 1);
      const std::size_t units = bytes == 0 ? 1 : 1 + (bytes - 1) / alignment;
      // Phase 1 tries the escape region first. No run spans the boundary between the regions.
      std::optional<std::size_t> first_unit =
          ring_phase == 1 ? LowestFreeRun(used, escape_begin_unit, capacity_units, units) : std::nullopt;
      if (!first_unit) {
        first_unit = LowestFreeRun(used, 0, escape_begin_unit, units);
      }
      const std::optional<std::size_t> offset = allocator.Allocate(bytes, ring_phase);
      CATCH_CAPTURE(ring_phase, bytes, offset.value_or(SIZE_MAX), first_unit.value_or(SIZE_MAX));
      CATCH_REQUIRE(offset.has_value() == first_unit.has_value());
      if (offset) {
        CATCH_REQUIRE(*offset == *first_unit * alignment);
        if (ring_phase == 0) {
          CATCH_REQUIRE(*offset + units * alignment <= escape_begin_unit * alignment);
        }
        std::fill_n(used.begin() + static_cast<std::ptrdiff_t>(*first_unit), units, true);
        live.push_back({*first_unit, units});
      }
    }
  }
}

}  // namespace futuretensor::test
