// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <functional>
#include <map>

#include "futuretensor/base/assert.h"
#include "futuretensor/base/status.h"
#include "futuretensor/loader/buffer_allocator.h"

namespace futuretensor {

// An entry holds its device memory until both the user and the forward transfer are done with it.
class DeviceTensors {
 public:
  struct Tensor {
    std::size_t device_offset;
    int ring_phase;
    int origin_rank;
    bool user_released{false};
    bool forwarded{false};
  };

  // The callback can reuse the freed offset. Removing other entries during CloseUser invalidates its walk.
  using OnReclaim = std::move_only_function<void(std::size_t entry_index)>;
  DeviceTensors(std::size_t capacity, std::size_t escape_size, std::size_t alignment, OnReclaim on_reclaim);

  // False means the caller can retry when there is room. A duplicate arrival is an error.
  Result<bool> TryAllocate(std::size_t entry_index, std::size_t size, int ring_phase, int origin_rank);
  const Tensor* Find(std::size_t entry_index) const;
  const Tensor& At(std::size_t entry_index) const {
    const auto entry = tensors_.find(entry_index);
    Assert(entry != tensors_.end(), "Lookup of unknown device tensor");
    return entry->second;
  }
  bool Empty() const { return tensors_.empty(); }

  Status ReleaseByUser(std::size_t entry_index);
  // Also called at the last rank, where there is nothing to forward.
  Status FinishForwarding(std::size_t entry_index);
  // Releases the user's hold on current and future tensors.
  Status CloseUser();

 private:
  using Entries = std::map<std::size_t, Tensor>;
  Status ReclaimIfUnused(Entries::iterator entry);

  DeviceBufferAllocator allocator_;
  Entries tensors_;
  OnReclaim on_reclaim_;
  bool user_closed_{false};
};

}  // namespace futuretensor
