// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <babylon/concurrent/counter.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace futuretensor {

using LoadSummary = std::vector<std::pair<std::string, std::int64_t>>;

class DurationStat {
 public:
  void Record(std::int64_t duration_ns) noexcept {
    totals_ << duration_ns;
    longest_ << duration_ns;
  }

  void AppendTo(LoadSummary& summary, std::string_view name) const;

 private:
  babylon::ConcurrentSummer totals_;
  babylon::ConcurrentMaxer longest_;
};

// One writer per resource. Weight usage by time between the first and last change.
class OccupancyStat {
 public:
  // Scale before multiplying by elapsed microseconds to avoid overflow.
  explicit OccupancyStat(int scale_shift) : scale_shift_{scale_shift} {}

  void Add(std::int64_t delta, std::int64_t now_ns) noexcept {
    if (last_change_ns_ == 0) {
      last_change_ns_ = now_ns;
    }
    // Whole microseconds only; the remainder stays for the next change.
    const std::int64_t elapsed_us = (now_ns - last_change_ns_) / 1000;
    if (elapsed_us > 0) {
      weighted_ << babylon::ConcurrentSummer::Summary{(in_use_ >> scale_shift_) * elapsed_us,
                                                      static_cast<std::size_t>(elapsed_us)};
      last_change_ns_ += elapsed_us * 1000;
    }
    in_use_ += delta;
    peak_ << in_use_;
  }

  std::int64_t InUse() const noexcept { return in_use_; }

  void AppendTo(LoadSummary& summary, std::string_view name) const;

 private:
  const int scale_shift_;
  std::int64_t in_use_{0};
  std::int64_t last_change_ns_{0};
  babylon::ConcurrentSummer weighted_;
  babylon::ConcurrentMaxer peak_;
};

}  // namespace futuretensor
