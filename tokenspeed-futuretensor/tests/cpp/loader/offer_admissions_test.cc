// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/loader/offer_admissions.h"

#include <array>
#include <cstddef>
#include <utility>

#include "base/test_macros.h"
#include "futuretensor/base/status.h"
#include "futuretensor/fiber/abort_source.h"
#include "futuretensor/loader/device_tensors.h"

namespace futuretensor::test {

CATCH_TEST_CASE("OfferAdmissionsTest.BothPhasesAllocateBeforeEitherTransferResumes") {
  AbortSource abort;
  OfferAdmissions offers{abort};
  auto first = offers.Wait(32, 0, 0, 1);
  auto second = offers.Wait(16, 1, 1, 2);
  const Status status = offers.AdmitAvailable([&](std::size_t, int, int) {
    CATCH_CHECK_FALSE(first.Available());
    CATCH_CHECK_FALSE(second.Available());
    return true;
  });
  CATCH_REQUIRE(status.ok());
  CATCH_REQUIRE(first.Available());
  CATCH_REQUIRE(second.Available());
  CATCH_CHECK(std::move(first).Get().ok());
  CATCH_CHECK(std::move(second).Get().ok());
}

CATCH_TEST_CASE("OfferAdmissionsTest.ABlockedOfferDoesNotDelayTheOtherPhase") {
  AbortSource abort;
  OfferAdmissions offers{abort};
  // Each phase has one 32-byte slot. The shared 16 bytes cannot fit either offer.
  DeviceTensors tensors{80, 32, 16, [&](std::size_t) {
                          const Status admitted = offers.AdmitAvailable([&](std::size_t index, int phase, int origin) {
                            return tensors.TryAllocate(index, 32, phase, origin);
                          });
                          CATCH_CHECK(admitted.ok());
                        }};
  const auto allocate = [&](std::size_t index, int phase, int origin) {
    auto result = tensors.TryAllocate(index, 32, phase, origin);
    CATCH_REQUIRE(result.ok());
    return *result;
  };
  CATCH_REQUIRE(allocate(0, 0, 0));
  CATCH_REQUIRE(allocate(1, 1, 4));
  CATCH_REQUIRE_FALSE(allocate(2, 0, 0));
  auto blocked = offers.Wait(32, 2, 0, 0);
  CATCH_REQUIRE_FALSE(allocate(3, 1, 4));
  auto wrapped = offers.Wait(32, 3, 1, 4);

  const auto [first, count] =
      GENERATE(std::pair{0U, 0U}, std::pair{0U, 1U}, std::pair{1U, 1U}, std::pair{0U, 2U}, std::pair{1U, 2U});
  CATCH_CAPTURE(first, count);
  std::array waiters{std::move(blocked), std::move(wrapped)};
  std::array<bool, 2> released{};
  for (unsigned step = 0; step < count; ++step) {
    const auto phase = (first + step) % 2;
    CATCH_REQUIRE(tensors.ReleaseByUser(phase).ok());
    CATCH_CHECK_FALSE(waiters[phase].Available());
    CATCH_REQUIRE(tensors.FinishForwarding(phase).ok());
    released[phase] = true;
    for (std::size_t i = 0; i < waiters.size(); ++i) {
      CATCH_CHECK(waiters[i].Available() == released[i]);
      const auto* tensor = tensors.Find(2 + i);
      CATCH_REQUIRE((tensor != nullptr) == released[i]);
      if (tensor) {
        CATCH_CHECK(tensor->ring_phase == static_cast<int>(i));
        CATCH_CHECK(tensor->origin_rank == (i == 0 ? 0 : 4));
      }
    }
  }

  const Status failure = Unavailable("peer disconnected");
  abort.Request(failure);
  for (std::size_t i = 0; i < waiters.size(); ++i) {
    CATCH_REQUIRE(waiters[i].Available());
    CATCH_CHECK(std::move(waiters[i]).Get() == (released[i] ? OkStatus() : failure));
    CATCH_CHECK((tensors.Find(2 + i) != nullptr) == released[i]);
  }
}

}  // namespace futuretensor::test
