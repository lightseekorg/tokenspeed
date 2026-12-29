// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cstddef>
#include <optional>

#include "futuretensor/base/alignment.h"
#include "futuretensor/base/assert.h"
#include "futuretensor/base/status.h"
#include "futuretensor/loader/buffer_allocator.h"

namespace futuretensor {

// A separate budget bounds mapped copies in flight without extending the pinned staging range.
class StagingReservations {
 public:
  explicit StagingReservations(std::size_t capacity) : staging_{capacity, PageSize()}, mapped_{capacity, PageSize()} {}

  std::optional<std::size_t> Reserve(std::size_t padded_size, bool from_mapping) {
    const auto offset = (from_mapping ? mapped_ : staging_).Allocate(padded_size);
    if (offset && !from_mapping && padded_size != 0) {
      reserved_bytes_ += padded_size;
      staging_end_ = std::max(staging_end_, *offset + padded_size);
    }
    return offset;
  }

  void Release(std::size_t offset, std::size_t padded_size, bool from_mapping) {
    const Status released = (from_mapping ? mapped_ : staging_).Release(offset);
    Assert(released.ok(), "Release of an unallocated staging range");
    if (!from_mapping) {
      reserved_bytes_ -= padded_size;
    }
  }

  std::size_t FreeBytes() const { return std::min(staging_.FreeBytes(), mapped_.FreeBytes()); }
  std::size_t ReservedBytes() const { return reserved_bytes_; }
  std::size_t StagingEnd() const { return staging_end_; }

 private:
  BufferAllocator staging_;
  BufferAllocator mapped_;
  std::size_t reserved_bytes_{0};
  std::size_t staging_end_{0};
};

}  // namespace futuretensor
