// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <optional>
#include <utility>

#include "futuretensor/base/status.h"

namespace futuretensor::uring {

// A single entry can be waiting in the ring while accepted reads still write to staging.
class Submissions {
 public:
  bool Pending() const { return pending_slot_.has_value(); }
  const Status& Failure() const { return failure_; }
  void Queue(int slot_id) { pending_slot_ = slot_id; }
  void DiscardPending() { pending_slot_.reset(); }

  // On false, retry only the syscall. The entry is already queued.
  bool RecordSubmit(int submitted, auto on_failure) {
    if (submitted == -EAGAIN || submitted == -EINTR) {
      return false;
    }
    const int slot_id = *std::exchange(pending_slot_, std::nullopt);
    // Whatever the kernel took must be drained, even if the count was unexpected.
    in_kernel_ += static_cast<std::size_t>(std::max(submitted, 0));
    if (submitted != 1) {
      // A refused entry stays in the ring. Never submit another read alongside it.
      failure_ = submitted < 0 ? ErrnoStatus("Fail to submit to io_uring", -submitted)
                               : Unavailable("Unexpected io_uring submission count={}, expected=1", submitted);
      on_failure(slot_id, failure_);
    }
    return true;
  }

  bool InFlight() const { return in_kernel_ != 0; }
  void Reap(unsigned count) { in_kernel_ -= count; }

 private:
  std::size_t in_kernel_{0};
  Status failure_;
  std::optional<int> pending_slot_;
};

}  // namespace futuretensor::uring
