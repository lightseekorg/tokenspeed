// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/loader/device_tensors.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <iterator>
#include <memory>
#include <optional>
#include <random>
#include <vector>

#include "base/test_macros.h"
#include "futuretensor/loader/transfer_ring.h"

namespace futuretensor::test {

namespace {

bool Allocate(DeviceTensors& tensors, std::size_t index) {
  auto allocated = tensors.TryAllocate(index, 32, 0, 0);
  CATCH_REQUIRE(allocated.ok());
  return *allocated;
}

}  // namespace

CATCH_TEST_CASE("DeviceTensorsTest.ReclaimsEachTensorAtTheEndOfItsLifetime") {
  std::array order{0, 1, 2, 3, 4};
  do {
    const auto [release0, release1, forward0, forward1, close] = order;
    CATCH_CAPTURE(release0, release1, forward0, forward1, close);
    // Close ends both user holds. Each tensor must also finish forwarding.
    const std::array reclaim_at{std::max(std::min(release0, close), forward0),
                                std::max(std::min(release1, close), forward1)};
    std::array<int, 2> reclaimed{};
    DeviceTensors tensors{96, 32, 16, [&](std::size_t index) { ++reclaimed.at(index); }};
    CATCH_REQUIRE(Allocate(tensors, 0));
    CATCH_REQUIRE(Allocate(tensors, 1));

    for (int step = 0; step < std::ssize(order); ++step) {
      CATCH_CAPTURE(step);
      if (step == close) {
        CATCH_REQUIRE(tensors.CloseUser().ok());
      } else if (step == release0 || step == release1) {
        CATCH_REQUIRE(tensors.ReleaseByUser(step == release0 ? 0 : 1).ok());
      } else {
        CATCH_REQUIRE(tensors.FinishForwarding(step == forward0 ? 0 : 1).ok());
      }
      for (std::size_t i = 0; i < reclaim_at.size(); ++i) {
        CATCH_CAPTURE(i);
        const bool live = step < reclaim_at[i];
        CATCH_REQUIRE((tensors.Find(i) != nullptr) == live);
        CATCH_REQUIRE(reclaimed[i] == (live ? 0 : 1));
      }
    }
  } while (std::ranges::next_permutation(order).found);
}

CATCH_TEST_CASE("DeviceTensorsTest.ReclaimsOnlyAfterBothUserAndForwarderAreDone") {
  std::vector<std::size_t> reclaimed;
  DeviceTensors tensors{96, 32, 16, [&](std::size_t index) { reclaimed.push_back(index); }};
  CATCH_REQUIRE(Allocate(tensors, 0));
  CATCH_REQUIRE(Allocate(tensors, 1));
  CATCH_REQUIRE(tensors.ReleaseByUser(0).ok());
  CATCH_REQUIRE(tensors.FinishForwarding(1).ok());
  CATCH_CHECK(reclaimed.empty());
  CATCH_CHECK_FALSE(Allocate(tensors, 2));
  CATCH_CHECK_FALSE(tensors.TryAllocate(0, 32, 0, 0).ok());

  CATCH_REQUIRE(tensors.FinishForwarding(0).ok());
  CATCH_CHECK(tensors.Find(0) == nullptr);
  CATCH_CHECK(tensors.Find(1) != nullptr);
  CATCH_REQUIRE(tensors.ReleaseByUser(1).ok());
  CATCH_CHECK(tensors.Empty());
  CATCH_CHECK(reclaimed == std::vector<std::size_t>{0, 1});
}

CATCH_TEST_CASE("DeviceTensorsTest.CloseAllowsImmediateReuseWhileForwardingContinues") {
  std::vector<std::size_t> reclaimed;
  DeviceTensors tensors{96, 32, 16, [&](std::size_t index) {
                          reclaimed.push_back(index);
                          if (index == 0) {
                            CATCH_CHECK(tensors.Find(0) == nullptr);
                            CATCH_REQUIRE(Allocate(tensors, 2));
                          }
                        }};
  CATCH_REQUIRE(Allocate(tensors, 0));
  CATCH_REQUIRE(Allocate(tensors, 1));
  CATCH_REQUIRE(tensors.FinishForwarding(0).ok());
  CATCH_REQUIRE(tensors.CloseUser().ok());
  CATCH_REQUIRE(tensors.ReleaseByUser(0).ok());
  CATCH_CHECK(reclaimed == std::vector<std::size_t>{0});

  CATCH_REQUIRE(tensors.FinishForwarding(1).ok());
  CATCH_REQUIRE(tensors.FinishForwarding(2).ok());
  CATCH_CHECK(tensors.Empty());
  CATCH_CHECK(reclaimed == std::vector<std::size_t>{0, 1, 2});
}

CATCH_TEST_CASE("DeviceTensorsTest.TheSmallestBufferDrainsEveryRing") {
  constexpr int kRanks = 4;
  constexpr std::size_t kLargest = 64;
  struct Arrival {
    std::size_t entry_index;
    TransferHop hop;
    int origin_rank;
  };
  for (unsigned seed = 1; seed <= 200; ++seed) {
    CATCH_CAPTURE(seed);
    std::minstd_rand rng{seed};
    std::vector<std::size_t> sizes;
    std::vector<std::vector<int>> targets;
    std::vector<Arrival> waiting;
    std::size_t expected = 0;
    for (std::size_t i = 0; i < 48; ++i) {
      sizes.push_back(rng() % 2 == 0 ? kLargest : 1 + rng() % kLargest);
      std::vector<int>& ranks = targets.emplace_back();
      for (int rank = 0; rank < kRanks; ++rank) {
        if (rng() % 4 != 0) {
          ranks.push_back(rank);
        }
      }
      if (!ranks.empty()) {
        const int reader = ranks[rng() % ranks.size()];
        waiting.push_back(Arrival{i, TransferHop{.rank = reader, .ring_phase = 0}, reader});
        expected += ranks.size();
      }
    }
    std::vector<std::unique_ptr<DeviceTensors>> buffers;
    std::size_t reclaimed = 0;
    for (int rank = 0; rank < kRanks; ++rank) {
      buffers.push_back(
          std::make_unique<DeviceTensors>(2 * kLargest, kLargest, 16, [&reclaimed](std::size_t) { ++reclaimed; }));
    }
    const auto allocate = [&](const Arrival& arrival) {
      auto allocated = buffers[static_cast<std::size_t>(arrival.hop.rank)]->TryAllocate(
          arrival.entry_index, sizes[arrival.entry_index], arrival.hop.ring_phase, arrival.origin_rank);
      CATCH_REQUIRE(allocated.ok());
      return *allocated;
    };
    std::vector<Arrival> held;
    while (!waiting.empty() || !held.empty()) {
      std::ranges::shuffle(waiting, rng);
      std::ranges::shuffle(held, rng);
      const auto read = std::ranges::find_if(waiting, allocate);
      const bool admitted = read != waiting.end();
      if (admitted) {
        held.push_back(*read);
        waiting.erase(read);
      }
      // Reserve space at the next rank before releasing the sender's buffer.
      std::optional<TransferHop> next;
      const auto leaving = std::ranges::find_if(held, [&](const Arrival& from) {
        const auto hop = NextTransferHop(from.entry_index, targets[from.entry_index], from.origin_rank, from.hop);
        CATCH_REQUIRE(hop.ok());
        next = *hop;
        return !next || allocate(Arrival{from.entry_index, *next, from.origin_rank});
      });
      CATCH_REQUIRE((admitted || leaving != held.end()));
      if (leaving != held.end()) {
        const Arrival from = *leaving;
        held.erase(leaving);
        if (next) {
          held.push_back(Arrival{from.entry_index, *next, from.origin_rank});
        }
        DeviceTensors& buffer = *buffers[static_cast<std::size_t>(from.hop.rank)];
        CATCH_REQUIRE(buffer.ReleaseByUser(from.entry_index).ok());
        CATCH_REQUIRE(buffer.FinishForwarding(from.entry_index).ok());
      }
    }
    CATCH_CHECK(reclaimed == expected);
  }
}

}  // namespace futuretensor::test
