// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <absl/time/clock.h>
#include <absl/time/time.h>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

#include "futuretensor/base/assert.h"
#include "futuretensor/base/monotonic_clock.h"
#include "futuretensor/base/status.h"
#include "futuretensor/fiber/future.h"

namespace futuretensor {

class Epoll;
class Timer;

// Round up to avoid waking early. Recheck distant deadlines once a minute to keep the timeout in int range.
inline int ReactorTimeoutMilliseconds(absl::Duration remaining) {
  const absl::Duration rounded = absl::Ceil(remaining, absl::Milliseconds(1));
  return static_cast<int>(std::clamp<std::int64_t>(absl::ToInt64Milliseconds(rounded), 0, 60'000));
}

// One reactor per thread. Registered pollers prevent blocking on descriptors or timers.
class Reactor {
 public:
  using Poller = std::move_only_function<bool()>;

  struct Unregister {
    void operator()(bool* alive) const { *alive = false; }
  };
  using Registration = std::unique_ptr<bool, Unregister>;

  Reactor();
  Reactor(const Reactor&) = delete;
  Reactor& operator=(const Reactor&) = delete;
  ~Reactor();

  static Reactor& Local() {
    Assert(local_ != nullptr, "No reactor in this thread");
    return *local_;
  }

  // Pollers run in registration order. Registrations must end before the reactor is destroyed.
  [[nodiscard]] Registration RegisterPoller(Poller poller) {
    PollerEntry& entry = pollers_.emplace_back(std::move(poller));
    return Registration{&entry.alive};
  }

  Future<> Yield() { return yields_.emplace_back().GetFuture(); }

  Result<Epoll*> EnsureEpoll();

  Status Run(Future<> main) {
    std::optional<Status> ended;
    std::move(main).ThenWrapped([&ended](Status&& status) { ended = std::move(status); }).Ignore();
    while (!ended.has_value()) {
      const bool made_progress = RunPass();
      if (!ended.has_value()) {
        RestAfterPass(made_progress);
      }
    }
    return *ended;
  }

 private:
  friend class Timer;

  struct PollerEntry {
    explicit PollerEntry(Poller function) : poller{std::move(function)} {}
    Poller poller;
    bool alive{true};
  };

  struct TimerEntry {
    std::move_only_function<void()> on_expire;
    Timer* timer;
  };
  using Timers = std::multimap<absl::Duration, TimerEntry>;

  bool RunPass() {
    bool made_progress = false;
    if (!yields_.empty()) {
      std::vector<Promise<>> resumed = std::exchange(yields_, {});
      for (Promise<>& promise : resumed) {
        promise.SetValue();
      }
      made_progress = true;
    }
    if (!timers_.empty()) {
      made_progress = ExpireTimers() || made_progress;
    }
    // A poller may register or remove pollers, itself included.
    for (auto entry = pollers_.begin(); entry != pollers_.end();) {
      if (!entry->alive) {
        entry = pollers_.erase(entry);
        continue;
      }
      made_progress = entry->poller() || made_progress;
      ++entry;
    }
    return made_progress;
  }

  inline bool ExpireTimers();

  void RestAfterPass(bool made_progress) {
    const bool idle = !made_progress;
    const bool pollers_must_be_asked_again = !pollers_.empty();
    if (idle && !pollers_must_be_asked_again) {
      SleepUntilDescriptorOrTimer();
      return;
    }
    const bool descriptor_resumed_a_fiber = epoll_ != nullptr && WaitForDescriptors(kDoNotBlock);
    if (idle && !descriptor_resumed_a_fiber) {
      std::this_thread::yield();
    }
  }

  void SleepUntilDescriptorOrTimer() {
    if (epoll_ != nullptr) {
      WaitForDescriptors(MillisecondsUntilNextTimer());
    } else if (!timers_.empty()) {
      absl::SleepFor(timers_.begin()->first - MonotonicNow());
    } else {
      std::this_thread::yield();
    }
  }

  int MillisecondsUntilNextTimer() const {
    if (timers_.empty()) {
      return -1;
    }
    return ReactorTimeoutMilliseconds(timers_.begin()->first - MonotonicNow());
  }

  static constexpr int kDoNotBlock = 0;
  bool WaitForDescriptors(int timeout_ms);

  static inline thread_local Reactor* local_{nullptr};

  std::list<PollerEntry> pollers_;
  std::vector<Promise<>> yields_;
  Timers timers_;
  std::unique_ptr<Epoll> epoll_;
};

class Timer {
 public:
  Timer() = default;
  Timer(const Timer&) = delete;
  Timer& operator=(Timer const&) = delete;
  ~Timer() { Cancel(); }

  // Replaces the current monotonic deadline. The callback may rearm or destroy the timer.
  void Arm(absl::Duration when, std::move_only_function<void()> on_expire) {
    Cancel();
    reactor_ = &Reactor::Local();
    position_ = reactor_->timers_.emplace(when, Reactor::TimerEntry{std::move(on_expire), this});
  }

  void Cancel() {
    if (reactor_ != nullptr) {
      // Destroying the callback may reenter Cancel().
      auto entry = std::exchange(reactor_, nullptr)->timers_.extract(position_);
    }
  }

 private:
  friend class Reactor;

  Reactor* reactor_{nullptr};
  Reactor::Timers::iterator position_;
};

inline bool Reactor::ExpireTimers() {
  // Keep a fixed cutoff for timers armed by callbacks.
  const absl::Duration now = MonotonicNow();
  bool expired = false;
  while (!timers_.empty() && timers_.begin()->first <= now) {
    auto entry = timers_.extract(timers_.begin());
    entry.mapped().timer->reactor_ = nullptr;
    entry.mapped().on_expire();
    expired = true;
  }
  return expired;
}

}  // namespace futuretensor
