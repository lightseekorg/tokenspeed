// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <utility>
#include <vector>

#include "futuretensor/base/status.h"
#include "futuretensor/fiber/abort_source.h"
#include "futuretensor/fiber/future.h"

namespace futuretensor {

// A waiter must test its condition again when it resumes.
class Condition {
 public:
  explicit Condition(AbortSource* abort = nullptr) : abort_subscription_{AbortOnRequest(abort, this)} {}
  Condition(const Condition&) = delete;
  Condition& operator=(const Condition&) = delete;

  Future<> Wait() {
    if (!failure_.ok()) {
      return failure_;
    }
    return waiters_.emplace_back().GetFuture();
  }

  void Broadcast() {
    // A resumed fiber may wait again.
    std::vector<Promise<>> resumed = std::exchange(waiters_, {});
    for (Promise<>& waiter : resumed) {
      waiter.SetValue();
    }
  }

  void Abort(Status reason) {
    // The first continuation may destroy this object. Keep the reason local for the others.
    failure_ = reason;
    std::vector<Promise<>> failed = std::exchange(waiters_, {});
    for (Promise<>& waiter : failed) {
      waiter.SetError(reason);
    }
  }

 private:
  std::vector<Promise<>> waiters_;
  Status failure_;
  AbortSource::Subscription abort_subscription_;
};

}  // namespace futuretensor
