// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/loader/load_outcome.h"

#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <iterator>
#include <latch>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

#include "base/test_macros.h"
#include "futuretensor/base/status.h"

namespace futuretensor::test {

namespace {

enum class Phase { kOpen, kCommitted, kFailed };

struct CommitRow {
  Phase next;
  bool committed_now;
};

// Commit() by the phase before the call. A non-root rank takes the root's reply even after failing locally.
// The root never commits after failing, and reports a commit only once.
constexpr std::array<CommitRow, 3> kNonRootCommit{{
    {Phase::kCommitted, true},  // kOpen
    {Phase::kCommitted, true},  // kCommitted
    {Phase::kCommitted, true},  // kFailed
}};
constexpr std::array<CommitRow, 3> kRootCommit{{
    {Phase::kCommitted, true},   // kOpen
    {Phase::kCommitted, false},  // kCommitted
    {Phase::kFailed, false},     // kFailed
}};
// A failure, by the phase before it. It cannot undo a commit.
constexpr std::array<Phase, 3> kPhaseAfterFailure{Phase::kFailed, Phase::kCommitted, Phase::kFailed};

struct OutcomeModel {
  bool is_root;
  bool voted{false};
  Phase phase{Phase::kOpen};
  Status first_error{};

  void Fail(const Status& failure) {
    if (first_error.ok()) {
      first_error = failure;
    }
    phase = kPhaseAfterFailure[static_cast<std::size_t>(phase)];
  }

  bool PeerFailed(bool peer_is_root, const Status& failure) {
    const bool heeded = phase != Phase::kCommitted && (!voted || is_root || peer_is_root);
    if (heeded) {
      Fail(failure);
    }
    return heeded;
  }

  Status Vote() {
    voted = voted || first_error.ok();
    return first_error;
  }

  bool Commit() {
    const CommitRow row = (is_root ? kRootCommit : kNonRootCommit)[static_cast<std::size_t>(phase)];
    phase = row.next;
    return row.committed_now;
  }

  Status CheckError() const {
    if (first_error.ok() || phase != Phase::kCommitted) {
      return first_error;
    }
    return Status{first_error.code(),
                  fmt::format("Load committed, but this rank reported an error: {}", first_error.message())};
  }
};

}  // namespace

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

CATCH_TEST_CASE("LoadOutcomeTest.EveryCallSequenceMatchesTheTransitionTable") {
  // F: local failure, V: vote, C: commit, R: the root failed, P: another non-root rank failed.
  const bool is_root = GENERATE(true, false);
  const std::string_view calls = is_root ? "FVCP" : "FVCRP";
  const int rank = is_root ? kRootRank : 1;
  // Each sequence of up to six calls is the start of one of these, and every call is checked.
  constexpr std::size_t kLength = 6;
  std::size_t sequence_count = 1;
  for (std::size_t i = 0; i < kLength; ++i) {
    sequence_count *= calls.size();
  }
  for (std::size_t code = 0; code < sequence_count; ++code) {
    std::string sequence;
    for (std::size_t digits = code; sequence.size() < kLength; digits /= calls.size()) {
      sequence.push_back(calls[digits % calls.size()]);
    }
    LoadOutcome outcome{rank};
    OutcomeModel model{.is_root = is_root};
    bool voted = false;
    bool failed_before_commit = false;
    for (std::size_t step = 0; step < kLength; ++step) {
      CATCH_CAPTURE(rank, sequence, step);
      switch (sequence[step]) {
        case 'F': {
          const Status failure = Internal("cleanup failed at step={}", step);
          outcome.Fail(failure);
          model.Fail(failure);
          break;
        }
        case 'V': {
          const Status vote = outcome.Vote();
          CATCH_REQUIRE(vote == model.Vote());
          voted = voted || vote.ok();
          break;
        }
        case 'C':
          CATCH_REQUIRE(outcome.Commit() == model.Commit());
          break;
        case 'R': {
          const Status failure = Unavailable("root disconnected at step={}", step);
          CATCH_REQUIRE(outcome.PeerFailed(kRootRank, failure) == model.PeerFailed(true, failure));
          break;
        }
        default: {
          const Status failure = Unavailable("peer disconnected at step={}", step);
          const bool heeded = outcome.PeerFailed(2, failure);
          CATCH_REQUIRE(heeded == model.PeerFailed(false, failure));
          // Stated apart from the table: a non-root rank that voted heeds only the root.
          if (voted && !is_root) {
            CATCH_REQUIRE_FALSE(heeded);
          }
          break;
        }
      }
      CATCH_REQUIRE(outcome.Committed() == (model.phase == Phase::kCommitted));
      CATCH_REQUIRE(outcome.ShouldAbort() == (model.phase == Phase::kFailed));
      CATCH_REQUIRE(outcome.PipelineFailed() == !model.first_error.ok());
      CATCH_REQUIRE(outcome.CheckError() == model.CheckError());
      // Stated apart from the table: a failure the root saw before committing rules the commit out for good.
      failed_before_commit = failed_before_commit || (outcome.PipelineFailed() && !outcome.Committed());
      if (is_root && failed_before_commit) {
        CATCH_REQUIRE_FALSE(outcome.Committed());
      }
    }
  }
}

}  // namespace futuretensor::test
