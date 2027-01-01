// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <absl/container/flat_hash_map.h>

#include <cstddef>
#include <optional>
#include <vector>

#include "futuretensor/base/status.h"

namespace futuretensor {

// A linear first-fit scan keeps allocations near the start to limit how much memory the host pins.
class BufferAllocator {
 public:
  BufferAllocator(std::size_t capacity, std::size_t alignment);

  // Even an empty tensor needs a distinct aligned offset.
  std::optional<std::size_t> Allocate(std::size_t size);
  Status Release(std::size_t offset);

  std::size_t FreeBytes() const { return free_bytes_; }

 private:
  struct Gap {
    std::size_t begin;
    std::size_t end;
  };

  std::size_t alignment_;
  std::size_t free_bytes_;
  // In address order. A used range separates every two gaps.
  std::vector<Gap> gaps_;
  absl::flat_hash_map<std::size_t, std::size_t> allocated_size_by_offset_;
};

// Both regions must fit the largest tensor. Reserving the escape region for phase 1 breaks circular waits.
// After wrapping, tensors move only to higher ranks until they drain, so phase 0 can always make progress.
class DeviceBufferAllocator {
 public:
  DeviceBufferAllocator(std::size_t capacity, std::size_t escape_size, std::size_t alignment);

  // Offsets are relative to the whole device buffer.
  std::optional<std::size_t> Allocate(std::size_t size, int ring_phase);
  Status Release(std::size_t offset);

 private:
  const std::size_t escape_begin_;
  BufferAllocator common_;
  BufferAllocator escape_;
};

}  // namespace futuretensor
