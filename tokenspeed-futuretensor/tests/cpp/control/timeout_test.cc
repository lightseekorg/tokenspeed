// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/control/timeout.h"

#include <absl/time/time.h>

#include <utility>

#include "base/test_macros.h"
#include "fiber/fiber_test_helpers.h"
#include "futuretensor/base/monotonic_clock.h"
#include "futuretensor/base/status.h"
#include "futuretensor/fiber/condition.h"
#include "futuretensor/fiber/future.h"
#include "futuretensor/fiber/reactor.h"
#include "support/fake_clock.h"

namespace futuretensor::test {

CATCH_TEST_CASE("TimerTest.WithTimeoutFailsALateOperationAndLetsItsOwnerEndIt") {
  Reactor reactor;
  SocketPair pair;
  FakeClock clock;
  Future<> late = WithTimeout(MonotonicNow() + absl::Hours(1), pair.left.Readable(), [&] {
    Status timeout = Unavailable("too late");
    pair.left.Abort(timeout);
    return timeout;
  });
  CATCH_REQUIRE(reactor.Run(reactor.Yield()).ok());
  CATCH_CHECK_FALSE(late.Available());
  clock.Advance(absl::Hours(1));
  CATCH_REQUIRE(reactor.Run(reactor.Yield()).ok());
  CATCH_REQUIRE(late.Available());
  CATCH_CHECK(std::move(late).Get().message() == "too late");
  CATCH_CHECK(reactor.Run(pair.left.Readable()).message() == "too late");

  const Status in_time = reactor.Run(
      WithTimeout(MonotonicNow() + absl::Seconds(30), reactor.Yield(), [] { return Unavailable("too late"); }));
  CATCH_CHECK(in_time.ok());
}

CATCH_TEST_CASE("TimerTest.OnlyTheFirstOutcomeOfAnAdmissionWaitTakesEffect") {
  Reactor reactor;
  Condition admitted;
  const Status timeout = Unavailable("admission timed out");
  int expirations = 0;
  auto result = WithTimeout(absl::ZeroDuration(), admitted.Wait(), [&] {
    ++expirations;
    return timeout;
  });

  Status expected;
  CATCH_SECTION("admitted before the timer runs") { admitted.Broadcast(); }
  CATCH_SECTION("cancelled before the timer runs") {
    expected = Status{StatusCode::kCancelled, "closing"};
    admitted.Abort(expected);
  }
  CATCH_SECTION("the owner ends the wait after timeout") {
    expected = timeout;
    CATCH_REQUIRE(reactor.Run(reactor.Yield()).ok());
    CATCH_REQUIRE(result.Available());
    admitted.Broadcast();
  }

  CATCH_REQUIRE(reactor.Run(reactor.Yield()).ok());
  CATCH_CHECK(expirations == (expected == timeout ? 1 : 0));
  CATCH_REQUIRE(result.Available());
  CATCH_CHECK(std::move(result).Get() == expected);
}

}  // namespace futuretensor::test
