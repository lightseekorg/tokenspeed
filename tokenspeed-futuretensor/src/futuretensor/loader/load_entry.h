// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cstddef>
#include <span>
#include <vector>

#include "futuretensor/base/alignment.h"

namespace futuretensor {

// One read unit can span adjacent tensors or part of a single tensor.
struct LoadEntry {
  std::size_t file_index{0};
  std::size_t file_offset{0};
  std::size_t size{0};
  // Sorted and unique. Empty when no rank selected the entry.
  std::vector<int> target_ranks{};

  std::size_t TargetedSize() const { return target_ranks.empty() ? 0 : size; }

  std::size_t PaddedReadSize() const { return size != 0 ? RoundUp(file_offset % PageSize() + size, PageSize()) : 0; }

  std::size_t StagingSize() const { return std::max(PageSize(), PaddedReadSize()); }

  bool IsTargetedAt(int rank) const { return std::ranges::binary_search(target_ranks, rank); }
};

// Every rank sees the same targets. An entry with one target is always read locally.
inline bool NeedsTransfers(std::span<const LoadEntry> entries) {
  return std::ranges::any_of(entries, [](const LoadEntry& entry) { return entry.target_ranks.size() > 1; });
}

inline std::size_t CountTargetedEntries(std::span<const LoadEntry> entries, int rank) {
  return static_cast<std::size_t>(
      std::ranges::count_if(entries, [rank](const LoadEntry& entry) { return entry.IsTargetedAt(rank); }));
}

}  // namespace futuretensor
