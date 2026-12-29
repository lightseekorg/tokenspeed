// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/loader/read_order.h"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <deque>
#include <iterator>
#include <map>
#include <queue>
#include <ranges>
#include <utility>
#include <vector>

namespace futuretensor {

std::vector<std::size_t> ReadOrder::BySize() const {
  std::vector<std::size_t> entry_order;
  std::ranges::copy_if(std::views::iota(std::size_t{0}, entries_.size()), std::back_inserter(entry_order),
                       [this](std::size_t index) { return !entries_[index].target_ranks.empty(); });
  std::ranges::stable_sort(entry_order, std::ranges::greater{},
                           [this](std::size_t entry_index) { return entries_[entry_index].size; });
  return entry_order;
}

std::vector<int> ReadOrder::Preassign(std::span<const std::size_t> size_order, std::size_t world_size) const {
  std::vector<int> ranks = BalanceBytes(size_order, world_size);
  RedistributeByFile(ranks);
  return ranks;
}

std::vector<int> ReadOrder::BalanceBytes(std::span<const std::size_t> size_order, std::size_t world_size) const {
  struct Assignment {
    std::vector<int> preassigned_ranks{};
    std::size_t maximum_rank_bytes{0};
  };
  const auto assign = [this, world_size](std::span<const std::size_t> entry_order) {
    Assignment assignment{.preassigned_ranks = std::vector<int>(entries_.size(), -1)};
    std::vector<std::size_t> assigned_bytes_by_rank(world_size, 0);
    for (const std::size_t entry_index : entry_order) {
      const int preassigned_rank = *std::ranges::min_element(
          entries_[entry_index].target_ranks, std::ranges::less{},
          [&assigned_bytes_by_rank](int rank) { return assigned_bytes_by_rank[static_cast<std::size_t>(rank)]; });
      std::size_t& rank_bytes = assigned_bytes_by_rank[static_cast<std::size_t>(preassigned_rank)];
      rank_bytes += entries_[entry_index].size;
      assignment.preassigned_ranks[entry_index] = preassigned_rank;
      assignment.maximum_rank_bytes = std::max(assignment.maximum_rank_bytes, rank_bytes);
    }
    return assignment;
  };

  Assignment by_size = assign(size_order);
  std::vector<std::size_t> target_count_order{size_order.begin(), size_order.end()};
  std::ranges::stable_sort(target_count_order, std::ranges::less{},
                           [this](std::size_t entry_index) { return entries_[entry_index].target_ranks.size(); });
  Assignment by_target_count = assign(target_count_order);
  const bool prefer_target_count = by_target_count.maximum_rank_bytes < by_size.maximum_rank_bytes;
  return std::move((prefer_target_count ? by_target_count : by_size).preassigned_ranks);
}

void ReadOrder::RedistributeByFile(std::vector<int>& preassigned_ranks) const {
  using SizeAndTargets = std::pair<std::size_t, std::vector<int>>;
  std::map<SizeAndTargets, std::vector<std::size_t>> interchangeable_entries;
  for (std::size_t entry_index = 0; entry_index < entries_.size(); ++entry_index) {
    const LoadEntry& entry = entries_[entry_index];
    if (entry.target_ranks.size() > 1) {
      interchangeable_entries[{entry.size, entry.target_ranks}].push_back(entry_index);
    }
  }
  struct RankQuota {
    int rank{0};
    std::size_t remaining_entries{0};
  };
  for (const auto& [size_and_targets, entry_indices] : interchangeable_entries) {
    if (entry_indices.size() == 1) {
      continue;
    }
    std::map<std::size_t, std::vector<std::size_t>> entry_indices_by_file;
    std::map<int, std::size_t> entry_count_by_rank;
    for (const std::size_t entry_index : entry_indices) {
      entry_indices_by_file[entries_[entry_index].file_index].push_back(entry_index);
      ++entry_count_by_rank[preassigned_ranks[entry_index]];
    }
    std::vector<std::vector<std::size_t>> files_most_entries_first;
    files_most_entries_first.reserve(entry_indices_by_file.size());
    std::ranges::move(entry_indices_by_file | std::views::values, std::back_inserter(files_most_entries_first));
    std::ranges::stable_sort(files_most_entries_first, std::ranges::greater{}, &std::vector<std::size_t>::size);
    std::deque<RankQuota> rotation;
    for (const auto& [rank, entry_count] : entry_count_by_rank) {
      rotation.push_back(RankQuota{rank, entry_count});
    }
    std::ranges::stable_sort(rotation, std::ranges::greater{}, &RankQuota::remaining_entries);
    for (const std::size_t entry_index : files_most_entries_first | std::views::join) {
      RankQuota quota = rotation.front();
      rotation.pop_front();
      preassigned_ranks[entry_index] = quota.rank;
      if (--quota.remaining_entries != 0) {
        rotation.push_back(quota);
      }
    }
  }
}

void ReadOrder::InterleaveFiles(std::vector<std::size_t>& entry_indices) const {
  struct FileProgress {
    std::size_t file_index{0};
    std::span<const std::size_t> order{};
    std::size_t next{0};
  };
  // Cross-multiply (i + 0.5) / n. Products fit in int64_t for fewer than 2^32 entries across both files.
  const auto comes_later = [](const FileProgress& left, const FileProgress& right) {
    if (left.file_index == right.file_index) {
      return left.next > right.next;
    }
    const std::int64_t left_position = (2 * static_cast<std::int64_t>(left.next) + 1) * std::ssize(right.order);
    const std::int64_t right_position = (2 * static_cast<std::int64_t>(right.next) + 1) * std::ssize(left.order);
    return left_position != right_position ? left_position > right_position : left.file_index > right.file_index;
  };
  const auto power_of_two_size_bucket = [this](std::size_t entry_index) {
    return std::bit_width(entries_[entry_index].size);
  };

  auto first = entry_indices.begin();
  const auto last = entry_indices.end();
  while (first != last) {
    const auto bucket_end = std::ranges::find_if_not(first + 1, last, [&](std::size_t entry_index) {
      return power_of_two_size_bucket(entry_index) == power_of_two_size_bucket(*first);
    });
    std::map<std::size_t, std::vector<std::size_t>> entry_indices_by_file;
    for (auto task = first; task != bucket_end; ++task) {
      entry_indices_by_file[entries_[*task].file_index].push_back(*task);
    }
    if (entry_indices_by_file.size() > 1) {
      std::priority_queue<FileProgress, std::vector<FileProgress>, decltype(comes_later)> queue{comes_later};
      for (const auto& [file_index, file_entry_indices] : entry_indices_by_file) {
        queue.push(FileProgress{file_index, file_entry_indices});
      }
      while (!queue.empty()) {
        FileProgress cursor = queue.top();
        queue.pop();
        *first++ = cursor.order[cursor.next++];
        if (cursor.next < cursor.order.size()) {
          queue.push(cursor);
        }
      }
    }
    first = bucket_end;
  }
}

}  // namespace futuretensor
