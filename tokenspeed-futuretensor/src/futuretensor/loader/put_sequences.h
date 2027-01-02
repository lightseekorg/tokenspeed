// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "futuretensor/base/status.h"
#include "futuretensor/control/control_protocol.h"

namespace futuretensor {

class PutSequences {
 public:
  explicit PutSequences(std::size_t world_size) : next_put_(world_size), next_wait_(world_size) {}

  std::int64_t NextPut(int peer_rank) { return next_put_[static_cast<std::size_t>(peer_rank)]++; }

  // ncclWaitSignal counts signals per peer. Waits must follow that peer's put order.
  Status CheckReply(int sender_rank, std::int64_t expected_entry, const PutRequest::Reply& put) {
    const std::int64_t expected_sequence = next_wait_[static_cast<std::size_t>(sender_rank)]++;
    if (put.entry_index != expected_entry || put.put_sequence != expected_sequence) {
      return Internal(
          "Out-of-order put reply from rank={}: entry_index={} put_sequence={}, expected "
          "entry_index={} put_sequence={}",
          sender_rank, put.entry_index, put.put_sequence, expected_entry, expected_sequence);
    }
    return OkStatus();
  }

 private:
  std::vector<std::int64_t> next_put_;
  std::vector<std::int64_t> next_wait_;
};

}  // namespace futuretensor
