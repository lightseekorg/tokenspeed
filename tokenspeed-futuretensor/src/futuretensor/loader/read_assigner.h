// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <vector>

#include "futuretensor/base/status.h"
#include "futuretensor/loader/load_entry.h"

namespace futuretensor {

// Assign each selected entry to one target, balancing bytes across ranks. Ranks steal only after exhausting
// their share. A shared queue would favor early claimants because claims reflect free staging, not read speed.
class ReadAssigner {
 public:
  ReadAssigner(const std::vector<LoadEntry>& entries, std::size_t world_size);
  ReadAssigner(std::vector<LoadEntry>&&, std::size_t) = delete;
  ReadAssigner(const ReadAssigner& source) = delete;
  ReadAssigner& operator=(const ReadAssigner& source) = delete;

  // Grant the first tensor even with a full staging buffer to ensure progress.
  StatusOr<std::vector<std::int64_t>> ClaimBatch(int rank, std::int64_t free_staging_bytes,
                                                 std::size_t staging_buffer_size);

 private:
  // Leave work for other ranks to steal. The floor avoids tiny batches as the backlog shrinks.
  static constexpr std::size_t kClaimLimitDivisor = 8;
  static constexpr std::size_t kMinClaimLimitBytes = std::size_t{128} << 20U;

  // Global order index -> entry index, for entries nobody has claimed.
  using UnclaimedTasks = std::map<std::size_t, std::size_t>;

  struct RankTasks {
    std::vector<std::size_t> preassigned_entry_indices;
    std::size_t remaining_preassigned_bytes{0};
    std::size_t next_preassigned_index{0};
    std::size_t next_steal_index{0};
  };

  UnclaimedTasks::iterator NextTask(RankTasks& claimant, int rank);

  const std::vector<LoadEntry>& entries_;
  UnclaimedTasks unclaimed_by_order_;
  std::vector<UnclaimedTasks::iterator> task_by_entry_index_;
  std::vector<RankTasks> rank_tasks_;
  std::vector<int> preassigned_ranks_;
};

}  // namespace futuretensor
