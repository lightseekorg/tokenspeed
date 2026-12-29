// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <utility>

#include "futuretensor/base/status.h"
#include "futuretensor/fiber/abort_source.h"
#include "futuretensor/fiber/condition.h"
#include "futuretensor/fiber/future.h"

namespace futuretensor {

// The first failure aborts the group. Join() waits for all fibers and returns that failure.
class FiberGroup {
 public:
  explicit FiberGroup(AbortSource& abort) : abort_{abort} {}
  FiberGroup(const FiberGroup&) = delete;
  FiberGroup& operator=(const FiberGroup&) = delete;

  // The group must outlive `fiber`.
  void Add(Future<> fiber) {
    ++running_fibers_;
    Watch(std::move(fiber)).Ignore();
  }

  Future<> Join() {
    while (running_fibers_ != 0) {
      co_await idle_.Wait();
    }
    co_return first_failure_;
  }

 private:
  Future<> Watch(Future<> fiber) {
    Status ended = co_await std::move(fiber).AsStatus();
    if (!ended.ok()) {
      if (first_failure_.ok()) {
        first_failure_ = ended;
      }
      abort_.Request(std::move(ended));
    }
    if (--running_fibers_ == 0) {
      // A joining fiber may destroy the group.
      idle_.Broadcast();
    }
    co_return OkStatus();
  }

  AbortSource& abort_;
  std::size_t running_fibers_{0};
  Status first_failure_;
  Condition idle_;
};

}  // namespace futuretensor
