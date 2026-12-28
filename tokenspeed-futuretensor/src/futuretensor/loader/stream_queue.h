// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "futuretensor/base/status.h"
#include "futuretensor/fiber/abort_source.h"
#include "futuretensor/fiber/condition.h"
#include "futuretensor/fiber/future.h"
#include "futuretensor/fiber/reactor.h"
#include "futuretensor/gpu/cuda.h"

namespace futuretensor {

// Poll only the oldest event because stream operations complete in order.
class StreamQueue {
 public:
  static Result<std::unique_ptr<StreamQueue>> Create(std::size_t depth, AbortSource& abort) {
    std::unique_ptr<StreamQueue> queue{new StreamQueue{depth, abort}};
    queue->stream_ = co_await cuda::Stream::Create();
    for (Slot& slot : queue->slots_) {
      slot.completion = co_await cuda::Event::Create();
    }
    co_return queue;
  }
  StreamQueue(const StreamQueue&) = delete;
  StreamQueue& operator=(const StreamQueue&) = delete;

  cuda::StreamHandle Stream() const { return stream_.Handle(); }
  bool Empty() const { return submitted_count_ == completed_count_; }
  std::int64_t SubmittedCount() const { return submitted_count_; }
  std::int64_t CompletedCount() const { return completed_count_; }

  Future<> WaitForRoom() {
    while (close_reason_.ok() && std::cmp_equal(submitted_count_ - completed_count_, slots_.size())) {
      co_await room_.Wait();
    }
    co_return close_reason_;
  }

  Future<> WaitUntilIdle() {
    while (close_reason_.ok() && !Empty()) {
      co_await idle_.Wait();
    }
    co_return close_reason_;
  }

  // Call after enqueueing work in a slot obtained through WaitForRoom().
  Future<> Mark() {
    if (!close_reason_.ok()) {
      return close_reason_;
    }
    Slot& slot = slots_[static_cast<std::size_t>(submitted_count_) % slots_.size()];
    if (Result<> recorded = slot.completion.Record(stream_.Handle()); !recorded.ok()) {
      return recorded.status();
    }
    ++submitted_count_;
    return slot.promise.emplace().GetFuture();
  }

  // Drain waits for the device. Outstanding futures are abandoned when the queue is destroyed.
  Result<> Drain() {
    for (std::int64_t operation = completed_count_; operation < submitted_count_; ++operation) {
      Slot& slot = slots_[static_cast<std::size_t>(operation) % slots_.size()];
      if (Result<> finished = slot.completion.Synchronize(); !finished.ok()) {
        return finished;
      }
    }
    return OkStatus();
  }

 private:
  struct Slot {
    cuda::Event completion{};
    std::optional<Promise<>> promise{};
  };

  StreamQueue(std::size_t depth, AbortSource& abort)
      : slots_(depth),
        poller_registration_{Reactor::Local().RegisterPoller([this] { return Poll(); })},
        abort_subscription_{abort.Subscribe([this](const Status& reason) { Close(reason); })} {}

  bool Poll() {
    if (!close_reason_.ok()) {
      return false;
    }
    bool made_progress = false;
    while (!Empty()) {
      Slot& oldest = slots_[static_cast<std::size_t>(completed_count_) % slots_.size()];
      Result<bool> complete = oldest.completion.IsComplete();
      if (!complete.ok()) {
        Fail(complete.status());
        break;
      }
      if (!*complete) {
        break;
      }
      // A continuation can reuse this slot immediately. Complete its promise before waking other waiters.
      Promise<> promise = std::move(*oldest.promise);
      oldest.promise.reset();
      ++completed_count_;
      promise.SetValue();
      room_.Broadcast();
      made_progress = true;
    }
    if (made_progress && Empty()) {
      idle_.Broadcast();
    }
    return made_progress;
  }

  void Close(const Status& reason) {
    if (!close_reason_.ok()) {
      return;
    }
    close_reason_ = reason;
    room_.Abort(reason);
    idle_.Abort(reason);
  }

  // Fail pending operations immediately. Drain still has to wait for the device.
  void Fail(const Status& failure) {
    Close(failure);
    for (Slot& slot : slots_) {
      if (slot.promise) {
        Promise<> promise = std::move(*slot.promise);
        slot.promise.reset();
        promise.SetError(failure);
      }
    }
  }

  cuda::Stream stream_;
  std::vector<Slot> slots_;
  std::int64_t submitted_count_{0};
  std::int64_t completed_count_{0};
  Condition room_;
  Condition idle_;
  Status close_reason_;
  Reactor::Registration poller_registration_;
  AbortSource::Subscription abort_subscription_;
};

}  // namespace futuretensor
