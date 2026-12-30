// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/loader/load_plan.h"

#include <algorithm>
#include <array>
#include <numeric>

#include "futuretensor/base/alignment.h"
#include "futuretensor/base/assert.h"

namespace futuretensor {

namespace {

bool CanAppendEntry(const LoadEntry& last, const LoadEntry& entry, DataType data_type, std::size_t max_entry_size) {
  return entry.target_ranks == last.target_ranks && entry.file_index == last.file_index &&
         entry.file_offset == last.file_offset + last.size && last.size + entry.size <= max_entry_size &&
         last.size % ItemSize(data_type) == 0;
}

}  // namespace

std::size_t LoadPlan::LargestSpan(std::size_t page_size) const {
  return std::accumulate(
      entries.begin(), entries.end(), page_size, [page_size](std::size_t largest, const LoadEntry& entry) {
        return entry.TargetedSize() == 0 ? largest : std::max(largest, entry.file_offset % page_size + entry.size);
      });
}

std::size_t LoadPlan::LargestTargetedSize() const {
  return std::accumulate(
      entries.begin(), entries.end(), std::size_t{0},
      [](std::size_t largest, const LoadEntry& entry) { return std::max(largest, entry.TargetedSize()); });
}

std::size_t LoadPlan::StagingBytesUpTo(std::size_t limit) const {
  std::size_t bytes = 0;
  for (const LoadEntry& entry : entries) {
    if (entry.target_ranks.empty()) {
      continue;
    }
    const std::size_t size = entry.StagingSize();
    if (size >= limit - bytes) {
      return limit;
    }
    bytes += size;
  }
  // The staging allocator needs one page even for an empty selection.
  return std::max(bytes, PageSize());
}

LoadPlan MakeLoadPlan(const TensorIndex& index, std::span<const std::uint8_t> selections, int world_size) {
  const std::size_t part_count = index.parts.size();
  Assert(world_size > 0 && selections.size() == static_cast<std::size_t>(world_size) * part_count,
         "Expected one selection byte per rank and part");
  LoadPlan plan;
  plan.entries.reserve(part_count);
  plan.first_parts.reserve(part_count + 1);
  // Scan contiguous rank selections in blocks to keep the target counts in a 16 KiB working set.
  constexpr std::size_t kBlockParts = 4096;
  std::array<int, kBlockParts> target_counts{};
  for (std::size_t begin = 0; begin < part_count; begin += kBlockParts) {
    const std::size_t end = std::min(begin + kBlockParts, part_count);
    std::fill_n(target_counts.begin(), end - begin, 0);
    for (int rank = 0; rank < world_size; ++rank) {
      const std::uint8_t* selected = selections.data() + static_cast<std::size_t>(rank) * part_count;
      for (std::size_t part_index = begin; part_index < end; ++part_index) {
        target_counts[part_index - begin] += selected[part_index] != 0 ? 1 : 0;
      }
    }
    for (std::size_t part_index = begin; part_index < end; ++part_index) {
      const TensorPart& part = index.parts[part_index];
      plan.entries.push_back(LoadEntry{.file_index = index.tensors[part.tensor_index].file_index,
                                       .file_offset = part.file_offset,
                                       .size = part.size});
      plan.entries.back().target_ranks.reserve(static_cast<std::size_t>(target_counts[part_index - begin]));
      plan.first_parts.push_back(part_index + 1);
    }
    for (int rank = 0; rank < world_size; ++rank) {
      const std::uint8_t* selected = selections.data() + static_cast<std::size_t>(rank) * part_count;
      for (std::size_t part_index = begin; part_index < end; ++part_index) {
        if (selected[part_index] != 0) {
          plan.entries[part_index].target_ranks.push_back(rank);
        }
      }
    }
  }
  return plan;
}

LoadPlan CoalesceEntries(const TensorIndex& index, const LoadPlan& plan, std::size_t max_entry_size) {
  Assert(plan.entries.size() == index.parts.size(), "Plan is already coalesced");
  LoadPlan coalesced;
  bool last_is_open = false;
  for (std::size_t part_index = 0; part_index < index.parts.size(); ++part_index) {
    const LoadEntry& entry = plan.entries[part_index];
    const IndexedTensor& tensor = index.tensors[index.parts[part_index].tensor_index];
    const bool can_coalesce = !entry.target_ranks.empty() && !tensor.taken_rows;
    if (can_coalesce && last_is_open &&
        CanAppendEntry(coalesced.entries.back(), entry, tensor.data_type, max_entry_size)) {
      coalesced.entries.back().size += entry.size;
      coalesced.first_parts.back() = part_index + 1;
      continue;
    }
    coalesced.entries.push_back(entry);
    coalesced.first_parts.push_back(part_index + 1);
    last_is_open = can_coalesce;
  }
  return coalesced;
}

PartView ViewOfPart(const TensorIndex& index, const LoadEntry& entry, std::size_t part_index) {
  const TensorPart& part = index.parts[part_index];
  const IndexedTensor& tensor = index.tensors[part.tensor_index];
  const std::size_t begin = part.file_offset - entry.file_offset;
  if (!tensor.taken_rows) {
    return PartView{.begin = begin, .end = begin + part.size};
  }
  const auto [first, last] = TakenRows(tensor, part);
  const std::size_t row_size = part.size / part.row_count;
  return PartView{.begin = begin + (first - part.first_row) * row_size,
                  .end = begin + (last - part.first_row) * row_size,
                  .first_row = first,
                  .row_count = last - first};
}

}  // namespace futuretensor
