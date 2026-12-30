// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "futuretensor/loader/load_entry.h"
#include "futuretensor/loader/tensor_index.h"

namespace futuretensor {

struct LoadPlan {
  std::vector<LoadEntry> entries{};
  // Entry `i` is the parts [first_parts[i], first_parts[i + 1]) of the index.
  std::vector<std::size_t> first_parts{0};

  // Nonempty entries selected by at least one rank, in plan order.
  std::vector<std::size_t> TargetedSizes() const {
    std::vector<std::size_t> sizes;
    for (const LoadEntry& entry : entries) {
      if (!entry.target_ranks.empty() && entry.size != 0) {
        sizes.push_back(entry.size);
      }
    }
    return sizes;
  }

  // From the start of the first page to the entry's end, with a minimum of one page.
  std::size_t LargestSpan(std::size_t page_size) const;
  std::size_t LargestTargetedSize() const;
  std::size_t StagingBytesUpTo(std::size_t limit) const;
};

LoadPlan MakeLoadPlan(const TensorIndex& index, std::span<const std::uint8_t> selections, int world_size);

// Coalesced tensors must share targets and start at aligned offsets relative to their entry.
LoadPlan CoalesceEntries(const TensorIndex& index, const LoadPlan& plan, std::size_t max_entry_size);

struct PartView {
  std::size_t begin{0};
  std::size_t end{0};
  std::size_t first_row{0};
  std::size_t row_count{0};
};

PartView ViewOfPart(const TensorIndex& index, const LoadEntry& entry, std::size_t part_index);

}  // namespace futuretensor
