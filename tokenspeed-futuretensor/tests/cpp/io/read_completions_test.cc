// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/io/read_completions.h"

#include <atomic>
#include <cstddef>
#include <set>
#include <utility>
#include <vector>

#include "base/test_macros.h"

namespace futuretensor::test {

CATCH_TEST_CASE("ReadCompletionsTest.KeepsACountedReadUntilItsFutureIsReady") {
  struct Read {
    bool ready;
  };
  std::atomic<std::size_t> finished{2};
  std::vector<Read> reads{{false}, {true}};
  std::vector<int> reported;
  const auto poll = [&](int slot, Read& read) {
    if (!read.ready) {
      return false;
    }
    read.ready = false;
    reported.push_back(slot);
    return true;
  };

  CATCH_REQUIRE(PollReadCompletions(finished, reads, poll));
  CATCH_CHECK(finished.load() == 1);
  CATCH_CHECK_FALSE(PollReadCompletions(finished, reads, poll));

  // The first worker already counted its read. Making its future ready adds no new notification.
  reads[0].ready = true;
  CATCH_REQUIRE(PollReadCompletions(finished, reads, poll));
  CATCH_CHECK(reported == std::vector<int>{1, 0});
  CATCH_CHECK(finished.load() == 0);
}

CATCH_TEST_CASE("ReadCompletionsTest.KeepsTheNotificationForAReusedSlot") {
  const bool ready_together = GENERATE(false, true);
  CATCH_CAPTURE(ready_together);
  // Read 3 has already notified the poller. Its future may become ready alongside the replacement read 2.
  std::atomic<std::size_t> finished{2};
  std::vector<int> reads{1, 0};
  std::set<int> reported;
  const auto poll = [&](int, int& request) {
    if (request == 0) {
      return false;
    }
    const int id = std::exchange(request, 0);
    CATCH_REQUIRE(reported.insert(id).second);
    if (id == 1) {
      request = 2;
      finished.fetch_add(1, std::memory_order_release);
    }
    return true;
  };
  const auto check = [&](const std::set<int>& expected) {
    const bool progress = reported.size() < expected.size();
    CATCH_REQUIRE(PollReadCompletions(finished, reads, poll) == progress);
    CATCH_CHECK(reported == expected);
    CATCH_CHECK(finished.load() == 3 - expected.size());
  };

  check({1});
  if (!ready_together) {
    check({1, 2});
    check({1, 2});
  }
  reads[1] = 3;
  check({1, 2, 3});
  check({1, 2, 3});
}

}  // namespace futuretensor::test
