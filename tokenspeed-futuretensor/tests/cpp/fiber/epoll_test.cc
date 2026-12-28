// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/fiber/epoll.h"

#include <sys/eventfd.h>

#include <memory>
#include <utility>

#include "base/test_macros.h"
#include "fiber/fiber_test_helpers.h"

namespace futuretensor::test {

CATCH_TEST_CASE("EpollTest.AFailedRegistrationCountsAsProgress") {
  auto created = Epoll::Create();
  CATCH_REQUIRE(created.ok());
  Epoll& epoll = **created;
  auto watch = std::make_unique<Epoll::Watch>();
  Future<> reading = watch->readable_waiter.emplace().GetFuture().ThenWrapped([&](Status&& error) {
    epoll.Remove(*watch);
    watch.reset();
    return std::move(error);
  });
  Future<> writing = watch->writable_waiter.emplace().GetFuture();
  epoll.MarkChanged(*watch);

  CATCH_CHECK(epoll.Wait(0));
  CATCH_REQUIRE_FALSE(watch);
  CATCH_REQUIRE(reading.Available());
  CATCH_REQUIRE(writing.Available());
  const Status failure = std::move(reading).Get();
  CATCH_CHECK(failure.code() == StatusCode::kUnavailable);
  CATCH_CHECK(std::move(writing).Get() == failure);
}

CATCH_TEST_CASE("EpollTest.RemovingAWatchOnReadSkipsTheWriteInTheSameEvent") {
  auto created = Epoll::Create();
  CATCH_REQUIRE(created.ok());
  Epoll& epoll = **created;
  // A counter of one makes both directions ready before the wait.
  const UniqueFd descriptor{::eventfd(1, EFD_NONBLOCK | EFD_CLOEXEC)};
  CATCH_REQUIRE(descriptor);
  Epoll::Watch watch{.descriptor = descriptor.Get()};
  Future<> removed = After(watch.readable_waiter.emplace().GetFuture(), [&] { epoll.Remove(watch); });
  Future<> writable = watch.writable_waiter.emplace().GetFuture();
  epoll.MarkChanged(watch);

  CATCH_REQUIRE(epoll.Wait(0));
  CATCH_REQUIRE(removed.Available());
  CATCH_CHECK(std::move(removed).Get().ok());
  CATCH_CHECK_FALSE(writable.Available());
}

CATCH_TEST_CASE("EpollTest.RemovingAnotherReadyWatchSkipsItsQueuedEvent") {
  auto created = Epoll::Create();
  CATCH_REQUIRE(created.ok());
  Epoll& epoll = **created;
  const UniqueFd left_fd{::eventfd(1, EFD_NONBLOCK | EFD_CLOEXEC)};
  const UniqueFd right_fd{::eventfd(1, EFD_NONBLOCK | EFD_CLOEXEC)};
  CATCH_REQUIRE(left_fd);
  CATCH_REQUIRE(right_fd);
  Epoll::Watch left{.descriptor = left_fd.Get()};
  Epoll::Watch right{.descriptor = right_fd.Get()};
  Future<> left_read = After(left.readable_waiter.emplace().GetFuture(), [&] { epoll.Remove(right); });
  Future<> right_read = After(right.readable_waiter.emplace().GetFuture(), [&] { epoll.Remove(left); });
  epoll.MarkChanged(left);
  epoll.MarkChanged(right);

  CATCH_REQUIRE(epoll.Wait(0));
  CATCH_REQUIRE(left_read.Available() != right_read.Available());
  CATCH_CHECK(std::move(left_read.Available() ? left_read : right_read).Get().ok());
  CATCH_CHECK_FALSE(epoll.Wait(0));
}

}  // namespace futuretensor::test
