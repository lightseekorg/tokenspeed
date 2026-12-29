// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/loader/buffer_allocator.h"

#include <algorithm>
#include <bit>

#include "futuretensor/base/alignment.h"
#include "futuretensor/base/assert.h"

namespace futuretensor {

BufferAllocator::BufferAllocator(std::size_t capacity, std::size_t alignment)
    : alignment_{alignment}, free_bytes_{capacity}, gaps_{Gap{.begin = 0, .end = capacity}} {
  Assert(std::has_single_bit(alignment) && capacity != 0 && capacity % alignment == 0,
         "Buffer capacity is not a positive multiple of a power-of-two alignment");
}

std::optional<std::size_t> BufferAllocator::Allocate(std::size_t size) {
  size = RoundUp(std::max<std::size_t>(size, 1), alignment_);
  if (size > free_bytes_) {
    return std::nullopt;
  }
  const auto gap = std::ranges::find_if(gaps_, [size](const Gap& g) { return g.end - g.begin >= size; });
  if (gap == gaps_.end()) {
    return std::nullopt;
  }
  const std::size_t offset = gap->begin;
  gap->begin += size;
  if (gap->begin == gap->end) {
    gaps_.erase(gap);
  }
  free_bytes_ -= size;
  allocated_size_by_offset_.emplace(offset, size);
  return offset;
}

Status BufferAllocator::Release(std::size_t offset) {
  const auto allocation = allocated_size_by_offset_.find(offset);
  if (allocation == allocated_size_by_offset_.end()) {
    return Internal("Invalid offset={} for release, allocation not found", offset);
  }
  const std::size_t end = offset + allocation->second;
  free_bytes_ += allocation->second;
  allocated_size_by_offset_.erase(allocation);

  const auto after = std::ranges::upper_bound(gaps_, offset, {}, &Gap::begin);
  const bool joins_after = after != gaps_.end() && after->begin == end;
  const bool joins_before = after != gaps_.begin() && (after - 1)->end == offset;
  if (joins_before && joins_after) {
    (after - 1)->end = after->end;
    gaps_.erase(after);
  } else if (joins_before) {
    (after - 1)->end = end;
  } else if (joins_after) {
    after->begin = offset;
  } else {
    gaps_.insert(after, Gap{.begin = offset, .end = end});
  }
  return OkStatus();
}

DeviceBufferAllocator::DeviceBufferAllocator(std::size_t capacity, std::size_t escape_size, std::size_t alignment)
    // NOLINTNEXTLINE(whitespace/indent_namespace)
    : escape_begin_{capacity - escape_size}, common_{escape_begin_, alignment}, escape_{escape_size, alignment} {}

std::optional<std::size_t> DeviceBufferAllocator::Allocate(std::size_t size, int ring_phase) {
  if (ring_phase == 1) {
    if (const auto offset = escape_.Allocate(size)) {
      return escape_begin_ + *offset;
    }
  }
  return common_.Allocate(size);
}

Status DeviceBufferAllocator::Release(std::size_t offset) {
  return offset < escape_begin_ ? common_.Release(offset) : escape_.Release(offset - escape_begin_);
}

}  // namespace futuretensor
