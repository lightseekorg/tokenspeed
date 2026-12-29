// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "futuretensor/loader/load_stats.h"

namespace futuretensor {

// Every submission occupies a slot until completion. Only successful reads contribute bytes and latency.
class ReadSlotStats {
 public:
  ReadSlotStats(LoadStats& stats, std::size_t depth) : stats_{stats}, submitted_ns_(depth) {}

  void Submit(std::size_t slot, std::int64_t now_ns) {
    submitted_ns_[slot] = now_ns;
    stats_.io_slots.Add(1, now_ns);
  }

  void Finish(std::size_t slot, bool succeeded, std::size_t readable_size, std::int64_t now_ns) {
    stats_.io_slots.Add(-1, now_ns);
    if (succeeded) {
      stats_.read_chunk.Record(now_ns - submitted_ns_[slot]);
      stats_.read_bytes << static_cast<std::int64_t>(readable_size);
    }
  }

 private:
  LoadStats& stats_;
  std::vector<std::int64_t> submitted_ns_;
};

}  // namespace futuretensor
