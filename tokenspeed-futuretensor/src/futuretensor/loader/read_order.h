// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "futuretensor/loader/load_entry.h"

namespace futuretensor {

class ReadOrder {
 public:
  explicit ReadOrder(std::span<const LoadEntry> entries) : entries_{entries} {}

  std::vector<std::size_t> BySize() const;
  // One rank per entry, or -1 for an unselected entry.
  std::vector<int> Preassign(std::span<const std::size_t> size_order, std::size_t world_size) const;
  // Interleave files within each size bucket to spread concurrent reads without mixing small and large requests.
  void InterleaveFiles(std::vector<std::size_t>& entry_indices) const;

 private:
  std::vector<int> BalanceBytes(std::span<const std::size_t> size_order, std::size_t world_size) const;
  void RedistributeByFile(std::vector<int>& preassigned_ranks) const;

  std::span<const LoadEntry> entries_;
};

}  // namespace futuretensor
