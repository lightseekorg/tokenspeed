// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "futuretensor/base/status.h"
#include "futuretensor/fiber/abort_source.h"
#include "futuretensor/fiber/future.h"
#include "futuretensor/fiber/waiters.h"
#include "futuretensor/loader/room_queue.h"

namespace futuretensor {

class OfferAdmissions {
 public:
  explicit OfferAdmissions(AbortSource& abort) : waiters_{abort} {}

  Future<> Wait(std::size_t size, std::size_t entry_index, int ring_phase, int origin_rank) {
    // Duplicate offers for one entry must have distinct waiters.
    const std::int64_t id = next_id_++;
    queues_[static_cast<std::size_t>(ring_phase)].Push(size, Offer{id, entry_index, ring_phase, origin_rank});
    return waiters_.Wait(id);
  }

  template <typename TryAllocate>
  Status AdmitAvailable(TryAllocate try_allocate) {
    std::vector<std::int64_t> admitted;
    for (auto& queue : queues_) {
      Status status = queue.AdmitAvailable(
          [&](const Offer& offer) { return try_allocate(offer.entry_index, offer.ring_phase, offer.origin_rank); },
          [&](const Offer& offer) { admitted.push_back(offer.id); });
      if (!status.ok()) {
        return status;
      }
    }
    // Finish both queues before Resolve can reenter admission inline.
    for (const std::int64_t id : admitted) {
      waiters_.Resolve(id);
    }
    return OkStatus();
  }

 private:
  struct Offer {
    std::int64_t id;
    std::size_t entry_index;
    int ring_phase;
    int origin_rank;
  };

  std::array<RoomQueue<Offer>, 2> queues_;
  Waiters<std::int64_t> waiters_;
  std::int64_t next_id_{0};
};

}  // namespace futuretensor
