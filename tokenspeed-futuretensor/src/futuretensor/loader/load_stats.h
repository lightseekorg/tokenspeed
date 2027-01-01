// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <babylon/concurrent/counter.h>

#include <cstdint>

#include "futuretensor/base/stats.h"
#include "futuretensor/control/tcp_transport_stats.h"

namespace futuretensor {

// Read counters after joining workers. Separate writer groups by cache line.
struct LoadStats {
  // The transfer thread writes register_window_ns. The caller owns the remaining lifecycle timings.
  std::int64_t created_ns{0};
  std::int64_t open_files_ns{0};
  std::int64_t allocate_staging_ns{0};
  std::int64_t allocate_device_ns{0};
  std::int64_t open_ns{0};
  std::int64_t register_window_ns{0};
  std::int64_t join_ns{0};
  std::int64_t destroy_buffers_ns{0};
  std::int64_t close_ns{0};
  std::int64_t lifetime_ns{0};
  DurationStat consumer_hold;
  DurationStat next_wait;

  alignas(64) DurationStat claim;
  DurationStat read_chunk;
  babylon::ConcurrentAdder read_bytes;
  babylon::ConcurrentAdder read_retries;
  OccupancyStat io_slots{0};
  // Weight byte counts in KiB to limit overflow when accumulating over time.
  OccupancyStat staging_bytes{10};

  // Device manager durations include queueing time.
  alignas(64) DurationStat copy;
  babylon::ConcurrentAdder copied_bytes;
  DurationStat put;
  babylon::ConcurrentAdder put_bytes;
  DurationStat wait;
  babylon::ConcurrentAdder received_bytes;
  OccupancyStat device_bytes{10};
  babylon::ConcurrentSummer delivered;
  DurationStat offer_wait;
  DurationStat transfer_hop;
  DurationStat put_request;
  OccupancyStat waiting_offers{0};
  babylon::ConcurrentAdder offers_received;
  babylon::ConcurrentAdder forwarded_tensors;
  babylon::ConcurrentAdder forwarded_bytes;

  alignas(64) TcpTransportStats control;
  DurationStat drain;

  LoadSummary Summary() const;
};

}  // namespace futuretensor
