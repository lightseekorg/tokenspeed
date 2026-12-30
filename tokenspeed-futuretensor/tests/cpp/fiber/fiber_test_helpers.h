// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <absl/time/time.h>
#include <sys/socket.h>

#include <array>
#include <functional>
#include <memory>
#include <utility>

#include "base/test_macros.h"
#include "futuretensor/base/monotonic_clock.h"
#include "futuretensor/base/status.h"
#include "futuretensor/fiber/future.h"
#include "futuretensor/fiber/pollable_fd.h"
#include "futuretensor/fiber/reactor.h"
#include "futuretensor/io/io_types.h"

namespace futuretensor::test {

struct SocketPair {
  SocketPair() {
    std::array<int, 2> descriptors{};
    CATCH_CHECK(::socketpair(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0, descriptors.data()) == 0);
    left = PollableFd{UniqueFd{descriptors[0]}, "left"};
    right = PollableFd{UniqueFd{descriptors[1]}, "right"};
  }

  PollableFd left;
  PollableFd right;
};

inline Future<> Sleep(absl::Duration duration) {
  const auto timer = std::make_shared<Timer>();
  Promise<> promise;
  Future<> woken = promise.GetFuture();
  timer->Arm(MonotonicNow() + duration, [timer, promise = std::move(promise)]() mutable { promise.SetValue(); });
  return woken;
}

inline Future<> After(Future<> wait, std::function<void()> action) {
  co_await std::move(wait);
  action();
  co_return OkStatus();
}

inline Future<> FailAfter(Future<> wait, Status failure) {
  co_await std::move(wait);
  co_return failure;
}

}  // namespace futuretensor::test
