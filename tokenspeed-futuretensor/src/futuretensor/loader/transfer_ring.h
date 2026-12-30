// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cstddef>
#include <optional>
#include <span>

#include "futuretensor/base/status.h"

namespace futuretensor {

struct TransferHop {
  int rank;
  int ring_phase;
};

// Visit each sorted target once, starting at the reader. Wrapping to the lowest target starts phase 1.
inline StatusOr<std::optional<TransferHop>> NextTransferHop(std::size_t entry_index, std::span<const int> targets,
                                                            int origin_rank, TransferHop current) {
  const auto position = std::ranges::find(targets, current.rank);
  if (position == targets.end()) {
    return Internal("entry_index={} is not targeted at rank={}", entry_index, current.rank);
  }
  const int next_rank = targets[static_cast<std::size_t>(position - targets.begin() + 1) % targets.size()];
  if (next_rank == origin_rank) {
    return std::nullopt;
  }
  const int ring_phase = current.ring_phase + (current.rank > next_rank ? 1 : 0);
  if (ring_phase > 1) {
    return Internal("entry_index={} crossed the rank ring twice", entry_index);
  }
  return TransferHop{.rank = next_rank, .ring_phase = ring_phase};
}

}  // namespace futuretensor
