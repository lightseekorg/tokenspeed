// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/loader/put_sequences.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>

#include "base/test_macros.h"
#include "futuretensor/base/status.h"

namespace futuretensor::test {

CATCH_TEST_CASE("PutSequencesTest.NumbersEachPeerAndDirectionIndependently") {
  enum class Action { kPut, kReply };
  using enum Action;
  std::array<std::pair<int, Action>, 8> events{{
      {1, kPut},
      {1, kPut},
      {1, kPut},
      {1, kReply},
      {1, kReply},
      {2, kPut},
      {2, kPut},
      {2, kReply},
  }};
  do {
    CATCH_CAPTURE(events);
    PutSequences sequences{3};
    for (std::size_t step = 0; step < events.size(); ++step) {
      const auto [peer, action] = events[step];
      const auto sequence = std::ranges::count(std::span{events}.first(step), events[step]);
      CATCH_CAPTURE(step, peer, action, sequence);
      if (action == kPut) {
        CATCH_REQUIRE(sequences.NextPut(peer) == sequence);
      } else {
        const auto entry = static_cast<std::int64_t>(step);
        CATCH_REQUIRE(sequences.CheckReply(peer, entry, {.entry_index = entry, .put_sequence = sequence}).ok());
      }
    }
  } while (std::ranges::next_permutation(events).found);
}

CATCH_TEST_CASE("PutSequencesTest.RejectsTheWrongTensorOrAnOutOfOrderReply") {
  PutSequences sequences{2};
  CATCH_SECTION("wrong tensor") {
    CATCH_CHECK(sequences.CheckReply(1, 7, {.entry_index = 8, .put_sequence = 0}).code() == StatusCode::kInternal);
  }
  CATCH_SECTION("out of order") {
    CATCH_CHECK(sequences.CheckReply(1, 7, {.entry_index = 7, .put_sequence = 1}).code() == StatusCode::kInternal);
  }
  CATCH_SECTION("repeated or skipped sequence after a valid prefix") {
    const int sequence = GENERATE(1, 3);
    CATCH_REQUIRE(sequences.CheckReply(1, 7, {.entry_index = 7, .put_sequence = 0}).ok());
    CATCH_REQUIRE(sequences.CheckReply(1, 3, {.entry_index = 3, .put_sequence = 1}).ok());
    CATCH_CHECK(sequences.CheckReply(1, 9, {.entry_index = 9, .put_sequence = sequence}).code() ==
                StatusCode::kInternal);
  }
}

}  // namespace futuretensor::test
