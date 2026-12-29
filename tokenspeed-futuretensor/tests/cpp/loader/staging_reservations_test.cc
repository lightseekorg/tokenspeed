// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/loader/staging_reservations.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <iterator>

#include "base/test_macros.h"
#include "futuretensor/base/alignment.h"

namespace futuretensor::test {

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

}  // namespace futuretensor::test
