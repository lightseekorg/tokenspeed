// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <unordered_map>
#include <utility>

#include "futuretensor/base/assert.h"
#include "futuretensor/base/status.h"
#include "futuretensor/fiber/abort_source.h"
#include "futuretensor/fiber/future.h"

namespace futuretensor {

// At most one pending waiter per key on this thread.
template <typename Key, typename T = void>
class Waiters {
 public:
  explicit Waiters(AbortSource& abort)
      : abort_subscription_{abort.Subscribe([this](const Status& reason) { Abort(reason); })} {}
  Waiters(const Waiters&) = delete;
  Waiters& operator=(const Waiters&) = delete;

  Future<T> Wait(const Key& key) {
    if (!failure_.ok()) {
      return failure_;
    }
    const auto [waiter, added] = waiters_.try_emplace(key);
    Assert(added, "Duplicate waiter for this key");
    return waiter->second.GetFuture();
  }

  void Forget(const Key& key) { waiters_.erase(key); }

  template <typename... Value>
  bool Resolve(const Key& key, Value&&... value) {
    auto waiter = waiters_.extract(key);
    if (waiter.empty()) {
      return false;
    }
    waiter.mapped().SetValue(std::forward<Value>(value)...);
    return true;
  }

  void Abort(Status reason) {
    // The first continuation may destroy this object. Keep the reason local for the others.
    failure_ = reason;
    std::unordered_map<Key, Promise<T>> failed = std::exchange(waiters_, {});
    for (auto& [key, waiter] : failed) {
      waiter.SetError(reason);
    }
  }

 private:
  std::unordered_map<Key, Promise<T>> waiters_;
  Status failure_;
  AbortSource::Subscription abort_subscription_;
};

}  // namespace futuretensor
