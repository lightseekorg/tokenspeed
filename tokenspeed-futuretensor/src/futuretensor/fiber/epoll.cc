// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/fiber/epoll.h"

#include <fmt/format.h>

#include <algorithm>
#include <cerrno>
#include <memory>
#include <utility>

#include "futuretensor/base/assert.h"

namespace futuretensor {

namespace {

std::uint32_t WantedEvents(const Epoll::Watch& watch) {
  return (watch.readable_waiter ? EPOLLIN : 0U) | (watch.writable_waiter ? EPOLLOUT : 0U);
}

}  // namespace

Result<std::unique_ptr<Epoll>> Epoll::Create() {
  UniqueFd epoll_fd{::epoll_create1(EPOLL_CLOEXEC)};
  if (!epoll_fd) {
    return ErrnoStatus("Fail to call epoll_create1", errno);
  }
  return std::unique_ptr<Epoll>{new Epoll{std::move(epoll_fd)}};
}

void Epoll::MarkChanged(Watch& watch) {
  if (!watch.changed) {
    watch.changed = true;
    changed_watches_.push_back(&watch);
  }
}

void Epoll::Remove(Watch& watch) {
  if (watch.changed) {
    std::ranges::replace(changed_watches_, &watch, static_cast<Watch*>(nullptr));
    watch.changed = false;
  }
  for (int i = 0; i < ready_event_count_; ++i) {
    epoll_event& event = events_[static_cast<std::size_t>(i)];
    if (event.data.ptr == &watch) {
      event.data.ptr = nullptr;
    }
  }
  if (watch.applied_events != 0) {
    // A duplicate descriptor can keep the watch alive after close.
    epoll_event unused{};
    static_cast<void>(::epoll_ctl(epoll_fd_.Get(), EPOLL_CTL_DEL, watch.descriptor, &unused));
    watch.applied_events = 0;
  }
}

bool Epoll::FailWaiters(Watch& watch, Status reason) {
  std::array<std::optional<Promise<>>, 2> waiters{std::exchange(watch.readable_waiter, std::nullopt),
                                                  std::exchange(watch.writable_waiter, std::nullopt)};
  for (std::optional<Promise<>>& waiter : waiters) {
    if (waiter) {
      waiter->SetError(reason);
    }
  }
  return waiters[0].has_value() || waiters[1].has_value();
}

bool Epoll::ApplyChanges() {
  bool resumed = false;
  // Resumed fibers can append watches and invalidate iterators.
  for (std::size_t i = 0; i < changed_watches_.size(); ++i) {
    Watch* const watch = changed_watches_[i];
    if (watch == nullptr) {
      continue;
    }
    watch->changed = false;
    const std::uint32_t wanted_events = WantedEvents(*watch);
    if (wanted_events == watch->applied_events) {
      continue;
    }
    epoll_event event{};
    event.events = wanted_events;
    event.data.ptr = watch;
    const int operation = watch->applied_events == 0 ? EPOLL_CTL_ADD
                          : wanted_events == 0       ? EPOLL_CTL_DEL
                                                     : EPOLL_CTL_MOD;
    if (::epoll_ctl(epoll_fd_.Get(), operation, watch->descriptor, &event) == 0) {
      watch->applied_events = wanted_events;
      continue;
    }
    const int error = errno;
    resumed |=
        FailWaiters(*watch, ErrnoStatus(fmt::format("Fail to call epoll_ctl on fd={}", watch->descriptor), error));
  }
  changed_watches_.clear();
  return resumed;
}

bool Epoll::Resume(std::optional<Promise<>>& waiter, Watch& watch) {
  if (!waiter) {
    return false;
  }
  // Clear the waiter before resuming so the continuation can wait again.
  Promise<> promise = std::move(*waiter);
  waiter.reset();
  MarkChanged(watch);
  promise.SetValue();
  return true;
}

bool Epoll::Wait(int timeout_ms) {
  const bool resumed = ApplyChanges();
  if (resumed) {
    timeout_ms = 0;
  }
  const int count = ::epoll_wait(epoll_fd_.Get(), events_.data(), static_cast<int>(events_.size()), timeout_ms);
  if (count < 0) {
    const int error = errno;
    if (error != EINTR) [[unlikely]] {
      Fatal("Fail to call epoll_wait", error);
    }
    return resumed;
  }
  return DispatchReadyEvents(count) || resumed;
}

bool Epoll::DispatchReadyEvents(int count) {
  bool resumed = false;
  ready_event_count_ = count;
  for (int i = 0; i < ready_event_count_; ++i) {
    const epoll_event& event = events_[static_cast<std::size_t>(i)];
    // Reload the pointer for each direction. The first continuation may remove the watch.
    if (auto* watch = static_cast<Watch*>(event.data.ptr);
        watch != nullptr && (event.events & (EPOLLIN | EPOLLERR | EPOLLHUP)) != 0) {
      resumed = Resume(watch->readable_waiter, *watch) || resumed;
    }
    if (auto* watch = static_cast<Watch*>(event.data.ptr);
        watch != nullptr && (event.events & (EPOLLOUT | EPOLLERR | EPOLLHUP)) != 0) {
      resumed = Resume(watch->writable_waiter, *watch) || resumed;
    }
  }
  ready_event_count_ = 0;
  return resumed;
}

}  // namespace futuretensor
