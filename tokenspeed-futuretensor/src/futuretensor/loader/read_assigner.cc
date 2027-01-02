// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/loader/read_assigner.h"

#include <algorithm>
#include <utility>
#include <vector>

#include "futuretensor/loader/read_order.h"

namespace futuretensor {

ReadAssigner::ReadAssigner(const std::vector<LoadEntry>& entries, std::size_t world_size)
    : entries_{entries}, task_by_entry_index_(entries.size(), unclaimed_by_order_.end()), rank_tasks_(world_size) {
  const ReadOrder order{entries};
  std::vector<std::size_t> entry_order = order.BySize();
  preassigned_ranks_ = order.Preassign(entry_order, world_size);
  for (const std::size_t entry_index : entry_order) {
    RankTasks& preassigned = rank_tasks_[static_cast<std::size_t>(preassigned_ranks_[entry_index])];
    preassigned.preassigned_entry_indices.push_back(entry_index);
    preassigned.remaining_preassigned_bytes += entries_[entry_index].size;
  }
  for (RankTasks& tasks : rank_tasks_) {
    order.InterleaveFiles(tasks.preassigned_entry_indices);
  }
  order.InterleaveFiles(entry_order);
  std::size_t order_position = 0;
  for (const std::size_t entry_index : entry_order) {
    task_by_entry_index_[entry_index] =
        unclaimed_by_order_.emplace_hint(unclaimed_by_order_.end(), order_position++, entry_index);
  }
}

StatusOr<std::vector<std::int64_t>> ReadAssigner::ClaimBatch(int rank, std::int64_t free_staging_bytes,
                                                             std::size_t staging_buffer_size) {
  if (rank < 0 || std::cmp_greater_equal(rank, rank_tasks_.size()) || free_staging_bytes < 0 ||
      std::cmp_greater(free_staging_bytes, staging_buffer_size)) {
    return Internal("Invalid claim from rank={}, free_staging_bytes={}", rank, free_staging_bytes);
  }
  std::vector<std::int64_t> entry_indices;
  RankTasks& claimant = rank_tasks_[static_cast<std::size_t>(rank)];
  const std::size_t claim_limit_bytes =
      std::max(claimant.remaining_preassigned_bytes / kClaimLimitDivisor, kMinClaimLimitBytes);
  std::size_t remaining_staging_bytes = std::min(static_cast<std::size_t>(free_staging_bytes), claim_limit_bytes);
  for (;;) {
    const auto task = NextTask(claimant, rank);
    if (task == unclaimed_by_order_.end()) {
      break;
    }
    const std::size_t entry_index = task->second;
    const std::size_t staging_bytes = entries_[entry_index].StagingSize();
    if (!entry_indices.empty() && staging_bytes > remaining_staging_bytes) {
      break;
    }
    entry_indices.push_back(static_cast<std::int64_t>(entry_index));
    RankTasks& preassigned = rank_tasks_[static_cast<std::size_t>(preassigned_ranks_[entry_index])];
    preassigned.remaining_preassigned_bytes -= entries_[entry_index].size;
    task_by_entry_index_[entry_index] = unclaimed_by_order_.end();
    unclaimed_by_order_.erase(task);
    if (staging_bytes >= remaining_staging_bytes) {
      break;
    }
    remaining_staging_bytes -= staging_bytes;
  }
  return entry_indices;
}

ReadAssigner::UnclaimedTasks::iterator ReadAssigner::NextTask(RankTasks& claimant, int rank) {
  while (claimant.next_preassigned_index < claimant.preassigned_entry_indices.size()) {
    const std::size_t entry_index = claimant.preassigned_entry_indices[claimant.next_preassigned_index];
    const auto task = task_by_entry_index_[entry_index];
    if (task != unclaimed_by_order_.end()) {
      return task;
    }
    ++claimant.next_preassigned_index;
  }
  // Another rank can claim the remembered candidate between batches, invalidating its iterator.
  auto task = unclaimed_by_order_.lower_bound(claimant.next_steal_index);
  for (; task != unclaimed_by_order_.end(); ++task) {
    claimant.next_steal_index = task->first;
    if (entries_[task->second].IsTargetedAt(rank)) {
      return task;
    }
  }
  return task;
}

}  // namespace futuretensor
