// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/base/stats.h"

#include <fmt/format.h>

namespace futuretensor {

namespace {

void Append(LoadSummary& summary, std::string_view name, std::string_view suffix, std::int64_t value) {
  summary.emplace_back(fmt::format("{}{}", name, suffix), value);
}

}  // namespace

void DurationStat::AppendTo(LoadSummary& summary, std::string_view name) const {
  const babylon::ConcurrentSummer::Summary totals = totals_.value();
  Append(summary, name, "_count", static_cast<std::int64_t>(totals.num));
  Append(summary, name, "_total_ns", totals.sum);
  Append(summary, name, "_max_ns", longest_.value());
}

void OccupancyStat::AppendTo(LoadSummary& summary, std::string_view name) const {
  const babylon::ConcurrentSummer::Summary weighted = weighted_.value();
  Append(summary, name, "_peak", peak_.value());
  Append(summary, name, "_mean",
         weighted.num == 0
             ? 0
             : static_cast<std::int64_t>(static_cast<double>(weighted.sum) / static_cast<double>(weighted.num) *
                                         static_cast<double>(std::int64_t{1} << scale_shift_)));
}

}  // namespace futuretensor
