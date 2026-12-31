// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/fiber/reactor.h"

#include <absl/time/time.h>
#include <sys/eventfd.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <thread>
#include <utility>
#include <vector>

#include "base/test_macros.h"
#include "fiber/fiber_test_helpers.h"
#include "futuretensor/base/monotonic_clock.h"
#include "futuretensor/base/status.h"
#include "futuretensor/fiber/abort_source.h"
#include "futuretensor/fiber/condition.h"
#include "futuretensor/fiber/future.h"
#include "futuretensor/fiber/join.h"
#include "futuretensor/fiber/pollable_fd.h"
#include "support/fake_clock.h"
#include "support/test_random.h"

namespace futuretensor::test {

CATCH_TEST_CASE("ReactorTest.RunsTheMainFiberToItsEnd") {
  Reactor reactor;
  int passes = 0;
  Promise<> promise;
  const Reactor::Registration poller = reactor.RegisterPoller([&] {
    if (++passes == 3) {
      promise.SetValue();
    }
    return true;
  });
  CATCH_CHECK(reactor.Run(promise.GetFuture()).ok());
  CATCH_CHECK(passes == 3);
  CATCH_CHECK(reactor.Run(Unavailable("device lost")).message() == "device lost");
}

CATCH_TEST_CASE("ReactorTest.ARemovedPollerNoLongerRuns") {
  Reactor reactor;
  int calls = 0;
  {
    const Reactor::Registration removed = reactor.RegisterPoller([&] {
      ++calls;
      return false;
    });
  }
  CATCH_CHECK(reactor.Run(reactor.Yield()).ok());
  CATCH_CHECK(calls == 0);
}

CATCH_TEST_CASE("ReactorTest.RoundsUpAndBoundsTheDescriptorWait") {
  CATCH_CHECK(ReactorTimeoutMilliseconds(absl::Milliseconds(-1)) == 0);
  CATCH_CHECK(ReactorTimeoutMilliseconds(absl::Microseconds(1500)) == 2);
  CATCH_CHECK(ReactorTimeoutMilliseconds(absl::Minutes(2)) == 60'000);
}

CATCH_TEST_CASE("ReactorTest.SleepsWhileOnlyDescriptorsAndTimersCanWakeIt") {
  Reactor reactor;
  const int wake_fd = ::eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  PollableFd wake{UniqueFd{wake_fd}, "eventfd"};
  std::jthread waker{[wake_fd] {
    absl::SleepFor(absl::Milliseconds(100));
    CATCH_CHECK(::eventfd_write(wake_fd, 1) == 0);
  }};
  bool timer_fired = false;
  // Every pass reads the clock while a timer is armed, so the reads bound the passes. This timer never fires.
  Timer armed;
  armed.Arm(MonotonicNow() + absl::Hours(1), [] {});
  FakeClock clock;
  AbortSource abort;
  CATCH_CHECK(
      reactor.Run(RunFibers(abort, wake.Readable(), After(Sleep(absl::Milliseconds(20)), [&] { timer_fired = true; })))
          .ok());
  CATCH_CHECK(timer_fired);
  // A reactor that kept passing instead of sleeping would read the clock far more often than this.
  CATCH_CHECK(clock.MonotonicReads() < 100);
}

// Without descriptors the reactor sleeps on the real clock instead of in epoll_wait.
CATCH_TEST_CASE("TimerTest.WakesAReactorWithoutDescriptorsOnTheRealClock") {
  Reactor reactor;
  const absl::Duration start = MonotonicNow();
  CATCH_CHECK(reactor.Run(Sleep(absl::Milliseconds(1))).ok());
  CATCH_CHECK(MonotonicNow() - start >= absl::Milliseconds(1));
}

CATCH_TEST_CASE("TimerTest.FiresInDeadlineOrderOnceTheClockReachesEachDeadline") {
  Reactor reactor;
  FakeClock clock;
  TestRandom random;
  std::array<int, 5> hours{1, 2, 3, 4, 5};
  random.Shuffle(hours);
  CATCH_CAPTURE(hours);
  const absl::Duration start = MonotonicNow();
  std::vector<int> fired;
  std::array<Timer, 5> timers;
  for (std::size_t i = 0; i < timers.size(); ++i) {
    timers[i].Arm(start + absl::Hours(hours[i]), [&fired, hour = hours[i]] { fired.push_back(hour); });
  }
  std::vector<int> expected;
  CATCH_REQUIRE(reactor.Run(reactor.Yield()).ok());
  CATCH_CHECK(fired == expected);

  // Two deadlines pass at once.
  clock.Advance(absl::Hours(2));
  expected = {1, 2};
  CATCH_REQUIRE(reactor.Run(reactor.Yield()).ok());
  CATCH_CHECK(fired == expected);

  // The next deadline is still half an hour away.
  clock.Advance(absl::Minutes(30));
  CATCH_REQUIRE(reactor.Run(reactor.Yield()).ok());
  CATCH_CHECK(fired == expected);

  clock.Advance(absl::Hours(3));
  expected = {1, 2, 3, 4, 5};
  CATCH_REQUIRE(reactor.Run(reactor.Yield()).ok());
  CATCH_CHECK(fired == expected);
}

// The expected values pin the sequence, so a printed seed replays the same choices with any standard library.
CATCH_TEST_CASE("TestRandomTest.TheSeedAloneDecidesEveryChoice") {
  TestRandom random{42};
  std::array<int, 8> order{0, 1, 2, 3, 4, 5, 6, 7};
  random.Shuffle(order);
  const std::array<int, 8> shuffled{3, 1, 6, 2, 4, 0, 7, 5};
  CATCH_CHECK(order == shuffled);
  CATCH_CHECK(random.Below(1000) == 908);
  CATCH_CHECK(random.Pick(order) == 0);
}

CATCH_TEST_CASE("TimerTest.OnlyTheCurrentDeadlineCanFireBeforeDestruction") {
  Reactor reactor;
  enum Action { kRearm, kCancel, kDispatch };
  std::array order{kRearm, kCancel, kDispatch};
  do {
    CATCH_CAPTURE(order);
    std::vector<int> fired;
    std::vector<int> expected;
    {
      Timer timer;
      int pending = 1;
      timer.Arm(absl::ZeroDuration(), [&] { fired.push_back(1); });
      for (const auto action : order) {
        CATCH_CAPTURE(action);
        if (action == kRearm) {
          timer.Arm(absl::ZeroDuration(), [&] { fired.push_back(2); });
          pending = 2;
        } else if (action == kCancel) {
          timer.Cancel();
          pending = 0;
        } else {
          if (pending != 0) {
            expected.push_back(std::exchange(pending, 0));
          }
          CATCH_REQUIRE(reactor.Run(reactor.Yield()).ok());
        }
        CATCH_CHECK(fired == expected);
      }
    }
    CATCH_REQUIRE(reactor.Run(reactor.Yield()).ok());
    CATCH_CHECK(fired == expected);
  } while (std::ranges::next_permutation(order).found);
}

CATCH_TEST_CASE("TimerTest.InlineAbortCancelsAnotherDueTimerBeforeTheGroupFinishes") {
  Reactor reactor;
  AbortSource abort;
  Condition reply{&abort};
  Promise<> transfer;
  const Status failure = Unavailable("peer disconnected");
  Timer disconnect;
  disconnect.Arm(absl::ZeroDuration(), [&] { transfer.SetError(failure); });
  bool timed_out = false;
  const auto receive = [&]() -> Future<> {
    Timer deadline;
    deadline.Arm(MonotonicNow(), [&] {
      timed_out = true;
      reply.Abort(Unavailable("reply timed out"));
    });
    const Status cancelled = co_await reply.Wait().AsStatus();
    CATCH_CHECK(cancelled == failure);
    deadline.Cancel();
    co_await reactor.Yield();
    co_return Internal("cleanup failed");
  };
  auto joined = RunFibers(abort, transfer.GetFuture(), receive());

  // Both timers are due on the first pass. Only the cleanup should run on the next one.
  CATCH_REQUIRE(reactor.Run(reactor.Yield()).ok());
  CATCH_CHECK(abort.Reason() == failure);
  CATCH_CHECK_FALSE(joined.Available());
  CATCH_REQUIRE(reactor.Run(reactor.Yield()).ok());
  CATCH_REQUIRE(joined.Available());
  CATCH_CHECK_FALSE(timed_out);
  CATCH_CHECK(std::move(joined).Get() == failure);
}

}  // namespace futuretensor::test
