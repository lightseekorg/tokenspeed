// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/fiber/future.h"

#include <algorithm>
#include <array>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "base/test_macros.h"
#include "futuretensor/base/status.h"
#include "futuretensor/fiber/abort_source.h"
#include "futuretensor/fiber/channel.h"
#include "futuretensor/fiber/condition.h"
#include "futuretensor/fiber/join.h"
#include "futuretensor/fiber/reactor.h"
#include "futuretensor/fiber/receiver.h"
#include "futuretensor/fiber/waiters.h"

namespace futuretensor::test {

namespace {

class Tracked {
 public:
  explicit Tracked(int& alive_count) : alive_count_{&alive_count} { ++*alive_count_; }
  Tracked(const Tracked&) = delete;
  Tracked& operator=(const Tracked&) = delete;
  ~Tracked() { --*alive_count_; }

 private:
  int* alive_count_;
};

Future<int> AddOne(Future<int> input) { co_return co_await std::move(input) + 1; }

Future<std::unique_ptr<int>> Box(Future<int> input) { co_return std::make_unique<int>(co_await std::move(input)); }

Future<> Hold(Future<> input, int* alive_count, bool* went_on) {
  const Tracked local{*alive_count};
  co_await std::move(input);
  *went_on = true;
  co_return OkStatus();
}

}  // namespace

CATCH_TEST_CASE("FutureTest.ContinuationWaitsForThePromise") {
  Promise<int> promise;
  std::vector<std::string> log;
  Future<> done = promise.GetFuture()
                      .ThenWrapped([&](StatusOr<int>&& value) {
                        log.push_back("got " + std::to_string(*value));
                        return std::to_string(*value);
                      })
                      .ThenWrapped([&](StatusOr<std::string>&& text) { log.push_back("then " + *text); });
  CATCH_CHECK_FALSE(done.Available());
  CATCH_CHECK(log.empty());
  promise.SetValue(7);
  CATCH_CHECK(log == (std::vector<std::string>{"got 7", "then 7"}));
  CATCH_CHECK(std::move(done).Get().ok());
}

CATCH_TEST_CASE("FutureTest.AnAbandonedPromiseCancelsItsFuture") {
  Status seen;
  {
    Promise<> promise;
    promise.GetFuture().ThenWrapped([&](Status&& ended) { seen = std::move(ended); }).Ignore();
  }
  CATCH_CHECK(seen.code() == StatusCode::kCancelled);
}

CATCH_TEST_CASE("CoroutineTest.RunsToItsFirstWaitAndResumesWithTheValue") {
  CATCH_CHECK(*AddOne(41).Get() == 42);

  Promise<int> promise;
  Future<int> sum = AddOne(AddOne(promise.GetFuture()));
  CATCH_CHECK_FALSE(sum.Available());
  promise.SetValue(40);
  CATCH_REQUIRE(sum.Available());
  CATCH_CHECK(*std::move(sum).Get() == 42);

  Promise<int> boxed;
  Future<std::unique_ptr<int>> box = Box(boxed.GetFuture());
  boxed.SetValue(7);
  CATCH_CHECK(**std::move(box).Get() == 7);
}

CATCH_TEST_CASE("CoroutineTest.AFailedAwaitEndsTheCoroutineAndDestroysItsLocals") {
  int alive_count = 0;
  bool went_on = false;
  CATCH_CHECK(Hold(Unavailable("gone"), &alive_count, &went_on).Get().message() == "gone");
  CATCH_CHECK(alive_count == 0);
  Promise<> promise;
  Future<> held = Hold(promise.GetFuture(), &alive_count, &went_on);
  CATCH_CHECK(alive_count == 1);
  promise.SetError(Internal("lost"));
  CATCH_CHECK(alive_count == 0);
  CATCH_CHECK(std::move(held).Get().message() == "lost");
  CATCH_CHECK(AddOne(AddOne(Future<int>{Unavailable("deep")})).Get().status().message() == "deep");
  CATCH_CHECK_FALSE(went_on);
}

CATCH_TEST_CASE("CoroutineTest.AnAbortKeepsItsReasonWhenTheFirstWaiterReplacesTheOwner") {
  const Status failure = Unavailable("peer disconnected");
  const auto check = [&](auto& owner, auto wait, auto replace) {
    int resumed = 0;
    const auto resume = [&](Status&& ended) {
      CATCH_CHECK(ended == failure);
      if (++resumed == 1) {
        replace();
      }
    };
    wait(0).ThenWrapped(resume).Ignore();
    wait(1).ThenWrapped(resume).Ignore();
    owner->Abort(failure);
    CATCH_CHECK(resumed == 2);
  };

  std::optional<Condition> condition{std::in_place};
  check(condition, [&](int) { return condition->Wait(); }, [&] { condition.emplace(); });
  AbortSource abort;
  std::optional<Waiters<int>> keyed{std::in_place, abort};
  check(keyed, [&](int key) { return keyed->Wait(key); }, [&] { keyed.emplace(abort); });
}

CATCH_TEST_CASE("CoroutineTest.AnAbortEndsWhatItsFibersWaitFor") {
  Reactor reactor;
  AbortSource abort;
  Condition changed{&abort};
  Channel<int> channel;
  Receiver<int> values{channel, abort};
  int alive_count = 0;
  const auto wait_for_change = [&]() -> Future<> {
    const Tracked local{alive_count};
    for (;;) {
      co_await changed.Wait();
    }
  };
  const auto wait_for_value = [&]() -> Future<> {
    const Tracked local{alive_count};
    for (;;) {
      co_await values.Pop();
    }
  };
  const auto stop = [&]() -> Future<> {
    co_await Reactor::Local().Yield();
    CATCH_CHECK(alive_count == 2);
    co_return Unavailable("device lost");
  };
  const Status ended = reactor.Run(RunFibers(abort, wait_for_change(), wait_for_value(), stop()));
  CATCH_CHECK(ended.message() == "device lost");
  CATCH_CHECK(alive_count == 0);
}

CATCH_TEST_CASE("FiberGroupTest.JoinWaitsForCleanupAndPreservesTheTriggeringFailure") {
  AbortSource abort;
  Condition connected{&abort};
  Promise<> transfer;
  Promise<> cleanup;
  const Status failure = Unavailable("peer disconnected");
  const auto close = [&]() -> Future<> {
    const Status ended = co_await connected.Wait().AsStatus();
    CATCH_CHECK(ended == failure);
    co_return co_await cleanup.GetFuture().AsStatus();
  };
  auto joined = RunFibers(abort, transfer.GetFuture(), close());
  transfer.SetError(failure);
  CATCH_REQUIRE(abort.Reason() == failure);
  CATCH_REQUIRE_FALSE(joined.Available());

  cleanup.SetError(Internal("close failed"));
  CATCH_REQUIRE(joined.Available());
  CATCH_CHECK(std::move(joined).Get() == failure);
  CATCH_CHECK(abort.Reason() == failure);
}

CATCH_TEST_CASE("AbortSourceTest.NotifiesLiveAndLateSubscribersOnceWithTheFirstFailure") {
  const Status failure = Unavailable("peer disconnected");
  std::array order{0, 1, 2};
  do {
    const auto [unsubscribe, subscribe, request] = order;
    CATCH_CAPTURE(unsubscribe, subscribe, request);
    AbortSource abort;
    int original_calls = 0;
    int new_calls = 0;
    const auto watch = [&](int& calls) {
      return abort.Subscribe([&](const Status& reason) {
        ++calls;
        CATCH_CHECK(reason == failure);
      });
    };
    auto original = watch(original_calls);
    AbortSource::Subscription added;
    for (int step = 0; step < std::ssize(order); ++step) {
      CATCH_CAPTURE(step);
      if (step == unsubscribe) {
        original.reset();
      } else if (step == subscribe) {
        added = watch(new_calls);
      } else {
        abort.Request(failure);
        abort.Request(Internal("cleanup failed"));
      }
      CATCH_CHECK(abort.Requested() == (step >= request));
      CATCH_CHECK(original_calls == (step >= request && request < unsubscribe ? 1 : 0));
      CATCH_CHECK(new_calls == (step >= std::max(request, subscribe) ? 1 : 0));
    }
    CATCH_CHECK(abort.Reason() == failure);
  } while (std::ranges::next_permutation(order).found);
}

CATCH_TEST_CASE("AbortSourceTest.ACallbackCanUnsubscribeItsPeerAndStartANewWait") {
  AbortSource abort;
  const Status failure = Unavailable("peer disconnected");
  int resumed = 0;
  std::vector<AbortSource::Subscription> subscriptions;
  const auto on_abort = [&](const Status& reason) {
    ++resumed;
    subscriptions.clear();
    abort.Request(Internal("cleanup failed"));
    CATCH_CHECK(reason == failure);
    Condition late{&abort};
    auto wait = late.Wait();
    CATCH_REQUIRE(wait.Available());
    CATCH_CHECK(std::move(wait).Get() == failure);
  };
  subscriptions.push_back(abort.Subscribe(on_abort));
  subscriptions.push_back(abort.Subscribe(on_abort));
  abort.Request(failure);
  CATCH_CHECK(resumed == 1);
}

CATCH_TEST_CASE("CoroutineTest.ALongLoopNeedsNoStackAndLeaksNothing") {
  Reactor reactor;
  int steps = 0;
  const auto waiting = [&]() -> Future<> {
    while (steps < 1000000) {
      ++steps;
      co_await Reactor::Local().Yield();
    }
    co_return OkStatus();
  };
  CATCH_CHECK(reactor.Run(waiting()).ok());
  CATCH_CHECK(steps == 1000000);

  const auto ready = [&]() -> Future<int> {
    int sum = 0;
    for (int i = 0; i < 1000000; ++i) {
      sum += co_await Future<int>{1};
      co_await Future<>{OkStatus()};
    }
    co_return sum;
  };
  CATCH_CHECK(*ready().Get() == 1000000);
}

CATCH_TEST_CASE("CoroutineTest.ACoroutineIsGoneBeforeWhatFollowsItsFutureRuns") {
  int alive_count = 0;
  bool went_on = false;
  Promise<> promise;
  int alive_after = -1;
  Future<> next =
      Hold(promise.GetFuture(), &alive_count, &went_on).ThenWrapped([&](Status&&) { alive_after = alive_count; });
  promise.SetValue();
  CATCH_CHECK(went_on);
  CATCH_CHECK(alive_after == 0);
  CATCH_CHECK(std::move(next).Get().ok());
}

}  // namespace futuretensor::test
