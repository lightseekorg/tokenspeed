// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <absl/time/time.h>
#include <time.h>

#include <cstdint>

namespace futuretensor {

// Elapsed times must survive wall-clock adjustments.
inline std::int64_t MonotonicNanoseconds() {
  timespec now;
  ::clock_gettime(CLOCK_MONOTONIC, &now);
  return std::int64_t{now.tv_sec} * 1'000'000'000 + now.tv_nsec;
}

inline absl::Duration MonotonicNow() { return absl::Nanoseconds(MonotonicNanoseconds()); }

}  // namespace futuretensor
