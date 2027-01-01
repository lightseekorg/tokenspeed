// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/loader/transfer_ring.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <ranges>
#include <utility>
#include <vector>

#include "base/test_macros.h"
#include "futuretensor/base/status.h"
#include "futuretensor/fiber/abort_source.h"
#include "futuretensor/fiber/future.h"
#include "futuretensor/loader/device_tensors.h"
#include "futuretensor/loader/offer_admissions.h"

namespace futuretensor::test {

CATCH_TEST_CASE("TransferRingTest.VisitsOnlyTargetsAndStopsBeforeReturningToTheReader") {
  constexpr std::array ranks{0, 1, 3, 4, 7};
  for (unsigned mask = 1; mask < (1U << ranks.size()); ++mask) {
    std::vector<int> targets;
    for (std::size_t i = 0; i < ranks.size(); ++i) {
      if (mask & (1U << i)) {
        targets.push_back(ranks[i]);
      }
    }
    for (const int origin : targets) {
      CATCH_CAPTURE(targets, origin);
      auto expected = targets;
      std::ranges::rotate(expected, std::ranges::find(expected, origin));
      TransferHop current{.rank = origin, .ring_phase = 0};
      for (const int rank : expected | std::views::drop(1)) {
        const auto next = NextTransferHop(0, targets, origin, current);
        CATCH_REQUIRE((next.ok() && next->has_value()));
        current = **next;
        CATCH_REQUIRE(current.rank == rank);
        CATCH_REQUIRE(current.ring_phase == (rank < origin ? 1 : 0));
      }
      const auto last = NextTransferHop(0, targets, origin, current);
      CATCH_REQUIRE(last.ok());
      CATCH_CHECK_FALSE(last->has_value());
    }
  }
}

CATCH_TEST_CASE("TransferRingTest.RejectsANonTargetOrASecondWrap") {
  const std::array targets{1, 4, 7};
  CATCH_CHECK(NextTransferHop(0, targets, 4, {.rank = 2, .ring_phase = 0}).status().code() == StatusCode::kInternal);
  CATCH_CHECK(NextTransferHop(0, targets, 4, {.rank = 7, .ring_phase = 1}).status().code() == StatusCode::kInternal);
}

CATCH_TEST_CASE("TransferRingTest.WrappedTransfersDrainAFullRingAsUsersReleaseTheirTensors") {
  constexpr std::array targets{0, 1, 2};
  // Two 32-byte tensors fill both slots, leaving only one alignment unit.
  struct Rank {
    AbortSource abort;
    OfferAdmissions offers{abort};
    std::array<int, 3> reclaimed{};
    DeviceTensors tensors{80, 32, 16, [this](std::size_t entry) {
                            ++reclaimed.at(entry);
                            const auto admitted =
                                offers.AdmitAvailable([this](std::size_t index, int phase, int origin) {
                                  return tensors.TryAllocate(index, 32, phase, origin);
                                });
                            CATCH_CHECK(admitted.ok());
                          }};
  };
  std::array<Rank, 3> ranks;
  for (const int origin : targets) {
    auto allocated = ranks.at(origin).tensors.TryAllocate(origin, 32, 0, origin);
    CATCH_REQUIRE(allocated.ok());
    CATCH_REQUIRE(*allocated);
  }
  const auto forward = [&](std::size_t entry) -> Future<> {
    int from = static_cast<int>(entry);
    for (std::size_t visited = 0; visited < ranks.size(); ++visited) {
      auto& sender = ranks.at(from).tensors;
      const auto& tensor = sender.At(entry);
      const auto next = co_await NextTransferHop(entry, targets, tensor.origin_rank, {from, tensor.ring_phase});
      if (!next) {
        co_return sender.FinishForwarding(entry);
      }
      auto& peer = ranks.at(next->rank);
      if (!co_await peer.tensors.TryAllocate(entry, 32, next->ring_phase, tensor.origin_rank)) {
        co_await peer.offers.Wait(32, entry, next->ring_phase, tensor.origin_rank);
      }
      co_await sender.FinishForwarding(entry);
      from = next->rank;
    }
    co_return Internal("Transfer revisited a rank");
  };

  auto first = forward(0);
  auto second = forward(1);
  auto wrapped = forward(2);
  CATCH_REQUIRE(wrapped.Available());
  CATCH_REQUIRE(std::move(wrapped).Get().ok());
  CATCH_REQUIRE(ranks[1].tensors.ReleaseByUser(1).ok());
  CATCH_CHECK_FALSE(first.Available());
  CATCH_CHECK_FALSE(second.Available());

  // Admitting 1 at rank 2 wakes 0 at rank 1 inline. Both now wait for a different user hold.
  CATCH_REQUIRE(ranks[2].tensors.ReleaseByUser(2).ok());
  CATCH_REQUIRE(ranks[1].tensors.Find(0) != nullptr);
  CATCH_REQUIRE(ranks[2].tensors.Find(1) != nullptr);
  CATCH_CHECK_FALSE(second.Available());
  CATCH_CHECK_FALSE(first.Available());
  CATCH_REQUIRE(ranks[0].tensors.ReleaseByUser(2).ok());
  CATCH_REQUIRE(second.Available());
  CATCH_REQUIRE(std::move(second).Get().ok());
  CATCH_CHECK_FALSE(first.Available());
  CATCH_REQUIRE(ranks[2].tensors.ReleaseByUser(1).ok());
  CATCH_REQUIRE(first.Available());
  CATCH_REQUIRE(std::move(first).Get().ok());
  CATCH_REQUIRE(ranks[0].tensors.ReleaseByUser(0).ok());
  for (Rank& rank : ranks) {
    CATCH_REQUIRE(rank.tensors.CloseUser().ok());
    CATCH_CHECK(rank.tensors.Empty());
    CATCH_CHECK(rank.reclaimed == std::array{1, 1, 1});
  }
}

}  // namespace futuretensor::test
