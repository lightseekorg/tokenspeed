// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/loader/staging_copy.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "base/test_macros.h"
#include "futuretensor/base/status.h"
#include "futuretensor/loader/mapping_registration.h"

namespace futuretensor::test {

CATCH_TEST_CASE("MappingRegistrationTest.ClearsFailedProbesBeforeRetryOrFallback") {
  static thread_local int cleared = 0;
  cleared = 0;
  char page = 0;
  cuda::Api api;
  api.get_last_error = [] { return ++cleared; };
  api.host_register = [](void*, std::size_t size, unsigned flags) {
    CATCH_CHECK(size == PageSize());
    CATCH_CHECK(flags == (cleared == 0 ? cuda::kHostRegisterDefault : cuda::kHostRegisterReadOnly));
    return cleared == 0 ? 1 : cuda::kSuccess;
  };
  api.host_unregister = [](void* data) {
    ++*static_cast<char*>(data);
    return cuda::kSuccess;
  };
  const auto flags = ProbeMappingRegistration(api, &page);
  CATCH_REQUIRE(flags.ok());
  CATCH_CHECK(*flags == cuda::kHostRegisterReadOnly);
  CATCH_CHECK(page == 1);

  cleared = 0;
  api.host_register = [](void*, std::size_t, unsigned) { return 1; };
  const auto fallback = ProbeMappingRegistration(api, &page);
  CATCH_REQUIRE(fallback.ok());
  CATCH_CHECK_FALSE(fallback->has_value());
  CATCH_CHECK(cleared == 2);
  CATCH_CHECK(page == 1);
}

CATCH_TEST_CASE("StagingCopyTest.SlicesStayWithinOneRegistration") {
  constexpr std::size_t kMiB = 1U << 20U;
  constexpr std::size_t kSegment = HostStagingBuffer::kRegistrationSegmentSize;
  CATCH_CHECK(CopySliceSize(kSegment - 7, 10, false) == 7);
  CATCH_CHECK(CopySliceSize(kSegment, 3, false) == 3);
  CATCH_CHECK(CopySliceSize(0, kSegment, false) == 16 * kMiB);
  CATCH_CHECK(CopySliceSize(1, kSegment, true) == kSegment - 1);
  CATCH_CHECK(CopySliceSize(0, 0, false) == 0);
}

CATCH_TEST_CASE("MappingPinsTest.ReusedSegmentStaysPinnedUntilItsLastCopyCompletes") {
  char data[12]{};
  MappingPins pins{10};
  pins.Add(data, 4, 1);
  pins.Add(data + 4, 2, 2);
  std::vector<char*> released;
  const auto unpin = [&](char* segment) {
    released.push_back(segment);
    return OkStatus();
  };
  CATCH_REQUIRE(pins.MakeRoom(4, 2, unpin).ok());
  CATCH_CHECK(released.empty());
  pins.Add(data + 6, 4, 3);
  CATCH_REQUIRE(pins.Reuse(data, 4));
  CATCH_REQUIRE(pins.MakeRoom(4, 3, unpin).ok());
  CATCH_CHECK(released == std::vector<char*>{data + 4, data + 6});
  CATCH_CHECK(pins.Remaining() == std::vector<char*>{data});
}

CATCH_TEST_CASE("MappingPinsTest.RepinsEvictedSegmentsInLastUseOrder") {
  std::array<std::size_t, 3> order{0, 1, 2};
  do {
    CATCH_CAPTURE(order);
    char data[4]{};
    MappingPins pins{order.size()};
    for (std::size_t i = 0; i < order.size(); ++i) {
      pins.Add(data + i, 1, i + 1);
    }
    // Copies 4 and 5 keep two of the three segments busy when copy 3 completes.
    CATCH_REQUIRE(pins.Reuse(data + order[1], 4));
    CATCH_REQUIRE(pins.Reuse(data + order[2], 5));
    std::int64_t completed = 3;
    std::int64_t submitted = 5;
    char* next = data + 3;
    for (const auto index : order) {
      CATCH_CAPTURE(completed);
      ++submitted;
      CATCH_REQUIRE_FALSE(pins.Reuse(next, submitted));
      std::vector<char*> released;
      const auto unpin = [&](char* segment) {
        released.push_back(segment);
        return OkStatus();
      };
      CATCH_REQUIRE(pins.MakeRoom(1, completed, unpin).ok());
      CATCH_REQUIRE(released == std::vector<char*>{data + index});
      pins.Add(next, 1, submitted);
      next = released.front();
      ++completed;
    }
  } while (std::ranges::next_permutation(order).found);
}

CATCH_TEST_CASE("MappingPinsTest.UnpinsAllIdleSegmentsAndReportsTheFirstFailure") {
  char data[12]{};
  MappingPins pins{12};
  pins.Add(data, 4, 1);
  pins.Add(data + 4, 4, 2);
  pins.Add(data + 8, 4, 3);
  const Status first = Internal("first unpin failed");
  std::vector<char*> attempted;
  const Status status = pins.MakeRoom(4, 2, [&](char* segment) {
    attempted.push_back(segment);
    return segment == data ? first : Internal("later unpin failed");
  });
  CATCH_CHECK(status == first);
  CATCH_CHECK(attempted == std::vector<char*>{data, data + 4});
  CATCH_CHECK(pins.Remaining() == std::vector<char*>{data + 8});
}

}  // namespace futuretensor::test
