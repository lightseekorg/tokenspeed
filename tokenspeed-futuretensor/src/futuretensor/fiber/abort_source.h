// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <utility>

#include "futuretensor/base/status.h"

namespace futuretensor {

// An abort fails current and future waits with the first reason.
class AbortSource {
 public:
  using Callback = std::move_only_function<void(const Status&)>;

  struct Unsubscribe {
    void operator()(AbortSource* source) const { source->callbacks_.erase(id); }
    std::uint64_t id{0};
  };
  using Subscription = std::unique_ptr<AbortSource, Unsubscribe>;

  AbortSource() = default;
  AbortSource(const AbortSource&) = delete;
  AbortSource& operator=(const AbortSource&) = delete;

  bool Requested() const { return !reason_.ok(); }
  const Status& Reason() const { return reason_; }

  void Request(Status reason) {
    if (Requested()) {
      return;
    }
    reason_ = std::move(reason);
    // A callback may unsubscribe others.
    while (!callbacks_.empty()) {
      Callback callback = std::move(callbacks_.extract(callbacks_.begin()).mapped());
      callback(reason_);
    }
  }

  // The source must outlive the subscription. Subscribing after abort invokes the callback immediately.
  [[nodiscard]] Subscription Subscribe(Callback callback) {
    if (Requested()) {
      callback(reason_);
      return {};
    }
    const std::uint64_t id = next_id_++;
    callbacks_.emplace(id, std::move(callback));
    return Subscription{this, Unsubscribe{id}};
  }

 private:
  Status reason_;
  std::map<std::uint64_t, Callback> callbacks_;
  std::uint64_t next_id_{0};
};

template <typename Target>
[[nodiscard]] AbortSource::Subscription AbortOnRequest(AbortSource* abort, Target* target) {
  return abort != nullptr ? abort->Subscribe([target](const Status& reason) { target->Abort(reason); })
                          : AbortSource::Subscription{};
}

}  // namespace futuretensor
