// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/loader/load_outcome.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <iterator>
#include <latch>
#include <string>
#include <thread>
#include <utility>

#include "base/test_macros.h"
#include "futuretensor/base/status.h"

namespace futuretensor::test {

CATCH_TEST_CASE("LoadOutcomeTest.MatchesFailureAndCommitOrder") {
  const auto [rank, peer] = GENERATE(std::pair{kRootRank, 1}, std::pair{1, kRootRank}, std::pair{1, 2});
  const Status local_error = Internal("cleanup failed");
  const Status peer_error = Unavailable("peer disconnected");

  std::array order{0, 1, 2, 3};
  do {
    const auto [vote, commit, local_failure, disconnect] = order;
    if (commit < vote) {
      continue;
    }
    CATCH_CAPTURE(rank, peer, vote, commit, local_failure, disconnect);

    LoadOutcome outcome{rank};
    Status first_error;
    bool committed = false;
    const bool voted = vote < local_failure && vote < disconnect;
    for (int step = 0; step < std::ssize(order); ++step) {
      CATCH_CAPTURE(step);
      if (step == vote) {
        CATCH_REQUIRE(outcome.Vote() == first_error);
      } else if (step == commit) {
        // A failed vote sends no drain report. A disconnected root cannot deliver a reply.
        if (!voted || (peer == kRootRank && disconnect < commit)) {
          break;
        }
        committed = rank != kRootRank || first_error.ok();
        CATCH_REQUIRE(outcome.Commit() == committed);
      } else if (step == local_failure) {
        outcome.Fail(local_error);
        if (first_error.ok()) {
          first_error = local_error;
        }
      } else {
        const bool heed_peer = !committed && (!voted || rank == kRootRank || peer == kRootRank);
        CATCH_REQUIRE(outcome.PeerFailed(peer, peer_error) == heed_peer);
        if (heed_peer && first_error.ok()) {
          first_error = peer_error;
        }
      }

      CATCH_REQUIRE(outcome.Committed() == committed);
      CATCH_REQUIRE(outcome.PipelineFailed() == !first_error.ok());
      CATCH_REQUIRE(outcome.ShouldAbort() == (!committed && !first_error.ok()));
      if (committed && !first_error.ok()) {
        CATCH_REQUIRE(outcome.CheckError() ==
                      Internal("Load committed, but this rank reported an error: cleanup failed"));
      } else {
        CATCH_REQUIRE(outcome.CheckError() == first_error);
      }
    }
  } while (std::ranges::next_permutation(order).found);
}

CATCH_TEST_CASE("LoadOutcomeTest.AfterVotingANonRootRankOnlyHeedsTheRoot") {
  LoadOutcome rank{1};
  CATCH_REQUIRE(rank.Vote().ok());
  CATCH_CHECK_FALSE(rank.PeerFailed(2, Unavailable("peer disconnected")));
  CATCH_CHECK(rank.CheckError().ok());
  CATCH_REQUIRE(rank.PeerFailed(kRootRank, Unavailable("root disconnected")));
  CATCH_CHECK(rank.ShouldAbort());
}

CATCH_TEST_CASE("LoadOutcomeTest.ConcurrentFailuresAndRootCommitPublishOneStableOutcome") {
  LoadOutcome root{kRootRank};
  CATCH_REQUIRE(root.Vote().ok());
  const std::array failures{Unavailable("storage drain failed"), Internal("transfer failed"),
                            Status{StatusCode::kCancelled, "Load was interrupted"}};
  std::array<Status, failures.size()> observed;
  std::latch start{std::ssize(failures) + 1};
  std::array<std::jthread, failures.size()> publishers;
  for (std::size_t i = 0; i < failures.size(); ++i) {
    publishers[i] = std::jthread([&, i] {
      start.arrive_and_wait();
      root.Fail(failures[i]);
      observed[i] = root.CheckError();
    });
  }
  start.arrive_and_wait();
  const bool committed = root.Commit();
  for (auto& thread : publishers) {
    thread.join();
  }

  CATCH_CHECK(root.PipelineFailed());
  CATCH_CHECK(root.Committed() == committed);
  CATCH_CHECK(root.ShouldAbort() == !committed);
  const Status result = root.CheckError();
  for (const Status& error : observed) {
    CATCH_CHECK(error == result);
  }
  const auto first = std::ranges::find(failures, result.code(), &Status::code);
  CATCH_REQUIRE(first != failures.end());
  const std::string prefix = committed ? "Load committed, but this rank reported an error: " : "";
  CATCH_CHECK(result.message() == prefix + std::string(first->message()));
}

}  // namespace futuretensor::test
