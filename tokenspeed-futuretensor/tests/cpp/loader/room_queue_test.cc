// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/loader/room_queue.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <initializer_list>
#include <span>
#include <vector>

#include "base/test_macros.h"
#include "futuretensor/base/status.h"

namespace futuretensor::test {

CATCH_TEST_CASE("RoomQueueTest.SmallerRequestsPassWithoutReorderingThoseStillWaiting") {
  std::array sizes{16U, 16U, 32U, 32U, 32U};
  do {
    CATCH_CAPTURE(sizes);
    RoomQueue<std::size_t> queue;
    std::array<std::size_t, 5> expected{0, 1, 2, 3, 4};
    for (const auto id : expected) {
      queue.Push(sizes[id], id);
    }
    std::ranges::stable_sort(expected, {}, [&](std::size_t id) { return sizes[id]; });
    std::vector<std::size_t> admitted;
    for (const auto limit : {2U, 3U, 5U}) {
      CATCH_CAPTURE(limit);
      const auto fits = [&](std::size_t id) { return admitted.size() < limit && (limit > 2 || sizes[id] == 16); };
      CATCH_REQUIRE(queue.AdmitAvailable(fits, [&](std::size_t id) { admitted.push_back(id); }).ok());
      CATCH_CHECK(std::ranges::equal(admitted, std::span{expected}.first(limit)));
    }
  } while (std::ranges::next_permutation(sizes).found);
}

CATCH_TEST_CASE("RoomQueueTest.AllocationFailureStopsThePass") {
  RoomQueue<int> queue;
  queue.Push(32, 0);
  queue.Push(16, 1);
  const Status failure = Internal("duplicate entry");
  const Status status = queue.AdmitAvailable(
      [&](int item) -> Result<bool> {
        if (item == 0) {
          return failure;
        }
        return true;
      },
      [](int) { CATCH_FAIL("admitted a request after allocation failed"); });
  CATCH_CHECK(status == failure);
}

}  // namespace futuretensor::test
