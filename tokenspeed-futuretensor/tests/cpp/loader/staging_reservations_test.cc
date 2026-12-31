// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/loader/staging_reservations.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iterator>
#include <optional>
#include <random>
#include <vector>

#include "base/test_macros.h"
#include "futuretensor/base/alignment.h"

namespace futuretensor::test {

namespace {

// FUTURETENSOR_TEST_SEED replays one random trace. FUTURETENSOR_TEST_ITERATIONS sets how many seeds run.
std::uint32_t FromEnvironment(const char* name, std::uint32_t fallback) {
  const char* value = std::getenv(name);
  return value == nullptr ? fallback : static_cast<std::uint32_t>(std::strtoul(value, nullptr, 10));
}

}  // namespace

CATCH_TEST_CASE("StagingReservationsTest.TracksBothBudgetsAcrossReleaseOrders") {
  const std::size_t page = PageSize();
  const std::size_t capacity = 2 * page;
  std::array order{0, 1, 2};
  do {
    const auto [empty, staged, mapped] = order;
    CATCH_CAPTURE(empty, staged, mapped);
    StagingReservations reservations{capacity};
    // An empty tensor needs an offset but contributes no bytes to the pinned range.
    const auto empty_offset = reservations.Reserve(0, false);
    CATCH_REQUIRE(empty_offset);
    CATCH_CHECK(reservations.FreeBytes() == page);
    CATCH_CHECK(reservations.StagingEnd() == 0);
    const auto staged_offset = reservations.Reserve(page, false);
    const auto mapped_offset = reservations.Reserve(capacity, true);
    CATCH_REQUIRE(staged_offset);
    CATCH_REQUIRE(mapped_offset);
    CATCH_REQUIRE(*empty_offset != *staged_offset);
    CATCH_REQUIRE_FALSE(reservations.Reserve(page, false));
    CATCH_REQUIRE_FALSE(reservations.Reserve(page, true));
    CATCH_CHECK(reservations.FreeBytes() == 0);
    CATCH_CHECK(reservations.ReservedBytes() == page);

    for (int step = 0; step < std::ssize(order); ++step) {
      CATCH_CAPTURE(step);
      if (step == empty) {
        reservations.Release(*empty_offset, 0, false);
      } else if (step == staged) {
        reservations.Release(*staged_offset, page, false);
      } else {
        reservations.Release(*mapped_offset, capacity, true);
      }
      const std::size_t free_pages = (step >= empty) + (step >= staged);
      CATCH_CHECK(reservations.FreeBytes() == (step < mapped ? 0 : free_pages * page));
      CATCH_CHECK(reservations.ReservedBytes() == (step < staged ? page : 0));
      CATCH_CHECK(reservations.StagingEnd() == *staged_offset + page);
      if (free_pages == 1) {
        const auto reused = reservations.Reserve(page, false);
        CATCH_REQUIRE(reused == (step >= empty ? empty_offset : staged_offset));
        CATCH_CHECK(reservations.StagingEnd() == capacity);
        reservations.Release(*reused, page, false);
      }
    }
  } while (std::ranges::next_permutation(order).found);
}

CATCH_TEST_CASE("StagingReservationsTest.StagingEndStaysAtItsHighWaterMarkThroughPartialRelease") {
  const std::size_t page = PageSize();
  StagingReservations reservations{4 * page};
  const auto low = reservations.Reserve(page, false);
  const auto middle = reservations.Reserve(page, false);
  const auto high = reservations.Reserve(2 * page, false);
  CATCH_REQUIRE((low == 0u && middle == page && high == 2 * page));
  CATCH_CHECK(reservations.ReservedBytes() == 4 * page);
  CATCH_CHECK(reservations.StagingEnd() == 4 * page);

  // Mapped copies have their own budget and never count as pinned staging bytes.
  const auto mapped = reservations.Reserve(3 * page, true);
  CATCH_REQUIRE(mapped == 0u);
  CATCH_CHECK(reservations.ReservedBytes() == 4 * page);
  CATCH_CHECK(reservations.FreeBytes() == 0);

  reservations.Release(*high, 2 * page, false);
  CATCH_CHECK(reservations.ReservedBytes() == 2 * page);
  CATCH_CHECK(reservations.StagingEnd() == 4 * page);
  CATCH_CHECK(reservations.FreeBytes() == page);
  reservations.Release(*low, page, false);
  CATCH_CHECK(reservations.ReservedBytes() == page);
  // The freed page below the mark is reused without moving the mark.
  const auto reused = reservations.Reserve(page, false);
  CATCH_CHECK(reused == low);
  CATCH_CHECK(reservations.ReservedBytes() == 2 * page);
  CATCH_CHECK(reservations.StagingEnd() == 4 * page);

  reservations.Release(*mapped, 3 * page, true);
  CATCH_CHECK(reservations.ReservedBytes() == 2 * page);
  CATCH_CHECK(reservations.FreeBytes() == 2 * page);
  reservations.Release(*low, page, false);
  reservations.Release(*middle, page, false);
  CATCH_CHECK(reservations.ReservedBytes() == 0);
  CATCH_CHECK(reservations.StagingEnd() == 4 * page);
  CATCH_CHECK(reservations.FreeBytes() == 4 * page);
}

CATCH_TEST_CASE("StagingReservationsTest.ReservedBytesSumLiveStagedSizesAndStagingEndOnlyGrows") {
  const std::size_t page = PageSize();
  struct Reservation {
    std::size_t offset;
    std::size_t padded_size;
    bool from_mapping;
  };
  const std::uint32_t first_seed = FromEnvironment("FUTURETENSOR_TEST_SEED", 1);
  const std::uint32_t iterations = FromEnvironment("FUTURETENSOR_TEST_ITERATIONS", 24);
  for (std::uint32_t seed = first_seed; seed != first_seed + iterations; ++seed) {
    std::minstd_rand rng{seed};
    const std::size_t capacity_pages = 2 + rng() % 15;
    StagingReservations reservations{capacity_pages * page};
    // One flag per page of each budget, indexed by from_mapping.
    std::array<std::vector<bool>, 2> used{std::vector<bool>(capacity_pages), std::vector<bool>(capacity_pages)};
    std::vector<Reservation> live;
    std::size_t staging_end = 0;
    for (int step = 0; step < 384; ++step) {
      CATCH_CAPTURE(seed, step, capacity_pages);
      if (!live.empty() && rng() % 3 == 0) {
        const std::size_t index = rng() % live.size();
        const Reservation released = live[index];
        reservations.Release(released.offset, released.padded_size, released.from_mapping);
        std::fill_n(used[released.from_mapping].begin() + static_cast<std::ptrdiff_t>(released.offset / page),
                    std::max(released.padded_size / page, std::size_t{1}), false);
        live[index] = live.back();
        live.pop_back();
      } else {
        const bool from_mapping = rng() % 2 == 0;
        const std::size_t padded_size = (rng() % 5) * page;
        // An empty tensor still takes one page of its budget.
        const std::size_t pages = std::max(padded_size / page, std::size_t{1});
        std::vector<bool>& budget = used[from_mapping];
        const auto run = std::search_n(budget.begin(), budget.end(), pages, false);
        const std::optional<std::size_t> offset = reservations.Reserve(padded_size, from_mapping);
        CATCH_CAPTURE(from_mapping, padded_size, offset.value_or(SIZE_MAX));
        CATCH_REQUIRE(offset.has_value() == (run != budget.end()));
        if (offset) {
          CATCH_REQUIRE(*offset == static_cast<std::size_t>(run - budget.begin()) * page);
          std::fill_n(run, pages, true);
          live.push_back({*offset, padded_size, from_mapping});
          if (!from_mapping && padded_size != 0) {
            staging_end = std::max(staging_end, *offset + padded_size);
          }
        }
      }
      std::size_t staged_bytes = 0;
      for (const Reservation& reservation : live) {
        staged_bytes += reservation.from_mapping ? 0 : reservation.padded_size;
      }
      CATCH_REQUIRE(reservations.ReservedBytes() == staged_bytes);
      CATCH_REQUIRE(reservations.StagingEnd() == staging_end);
      const auto free_pages = std::min(std::count(used[0].begin(), used[0].end(), false),
                                       std::count(used[1].begin(), used[1].end(), false));
      CATCH_REQUIRE(reservations.FreeBytes() == static_cast<std::size_t>(free_pages) * page);
    }
  }
}

}  // namespace futuretensor::test
