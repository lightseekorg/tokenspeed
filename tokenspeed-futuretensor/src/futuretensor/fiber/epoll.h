// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <sys/epoll.h>

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "futuretensor/base/status.h"
#include "futuretensor/fiber/future.h"
#include "futuretensor/io/io_types.h"

namespace futuretensor {

// Batch changes until epoll_wait to avoid epoll_ctl when a fiber immediately waits again.
// Remove idle watches to prevent repeated wakeups on hang-up.
class Epoll {
 public:
  struct Watch {
    int descriptor{-1};
    std::optional<Promise<>> readable_waiter{};
    std::optional<Promise<>> writable_waiter{};
    std::uint32_t applied_events{0};
    bool changed{false};
  };

  static Result<std::unique_ptr<Epoll>> Create();

  void MarkChanged(Watch& watch);
  void Remove(Watch& watch);

  bool Wait(int timeout_ms);

  // Take both waiters before resuming either. The first continuation may destroy the watch.
  static bool FailWaiters(Watch& watch, Status reason);

 private:
  explicit Epoll(UniqueFd epoll_fd) : epoll_fd_{std::move(epoll_fd)} {}

  bool ApplyChanges();
  bool DispatchReadyEvents(int count);
  bool Resume(std::optional<Promise<>>& waiter, Watch& watch);

  UniqueFd epoll_fd_;
  std::vector<Watch*> changed_watches_;
  // Bound the work per reactor pass. Remaining ready descriptors can wake the next pass.
  std::array<epoll_event, 64> events_{};
  int ready_event_count_{0};
};

}  // namespace futuretensor
