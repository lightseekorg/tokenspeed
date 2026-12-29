// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <optional>
#include <utility>

#include "futuretensor/base/assert.h"
#include "futuretensor/base/status.h"
#include "futuretensor/fiber/abort_source.h"
#include "futuretensor/fiber/channel.h"
#include "futuretensor/fiber/future.h"
#include "futuretensor/fiber/reactor.h"

namespace futuretensor {

// The reactor polls the channel only while a fiber waits.
template <typename T>
class Receiver {
 public:
  Receiver(Channel<T>& channel, AbortSource& abort)
      : channel_{channel},
        poller_registration_{Reactor::Local().RegisterPoller([this] { return Poll(); })},
        abort_subscription_{abort.Subscribe([this](const Status& reason) { Abort(reason); })} {}
  Receiver(const Receiver&) = delete;
  Receiver& operator=(const Receiver&) = delete;

  Future<T> Pop() {
    if (!failure_.ok()) {
      return failure_;
    }
    Assert(!waiter_.has_value(), "Another fiber is already waiting on this receiver");
    if (std::optional<T> value = channel_.TryPop()) {
      return std::move(*value);
    }
    return waiter_.emplace().GetFuture();
  }

  std::optional<T> TryPop() { return channel_.TryPop(); }

  void Abort(Status reason) {
    failure_ = std::move(reason);
    if (waiter_) {
      Promise<T> waiter = std::move(*waiter_);
      waiter_.reset();
      waiter.SetError(failure_);
    }
  }

 private:
  bool Poll() {
    if (!waiter_) {
      return false;
    }
    std::optional<T> value = channel_.TryPop();
    if (!value) {
      return false;
    }
    // The continuation may pop again.
    Promise<T> waiter = std::move(*waiter_);
    waiter_.reset();
    waiter.SetValue(std::move(*value));
    return true;
  }

  Channel<T>& channel_;
  std::optional<Promise<T>> waiter_;
  Status failure_;
  Reactor::Registration poller_registration_;
  AbortSource::Subscription abort_subscription_;
};

}  // namespace futuretensor
