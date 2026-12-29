// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/fiber/reactor.h"

#include "futuretensor/base/assert.h"
#include "futuretensor/fiber/epoll.h"

namespace futuretensor {

Reactor::Reactor() {
  Assert(local_ == nullptr, "This thread already has a reactor");
  local_ = this;
}

Reactor::~Reactor() {
  // Armed timers may outlive the reactor.
  for (auto& [when, entry] : timers_) {
    entry.timer->reactor_ = nullptr;
  }
  local_ = nullptr;
}

Result<Epoll*> Reactor::EnsureEpoll() {
  if (epoll_ == nullptr) {
    epoll_ = co_await Epoll::Create();
  }
  co_return epoll_.get();
}

bool Reactor::WaitForDescriptors(int timeout_ms) { return epoll_->Wait(timeout_ms); }

}  // namespace futuretensor
