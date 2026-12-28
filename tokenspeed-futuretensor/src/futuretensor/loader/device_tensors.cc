// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/loader/device_tensors.h"

#include <utility>

#include "futuretensor/base/assert.h"

namespace futuretensor {

DeviceTensors::DeviceTensors(std::size_t capacity, std::size_t escape_size, std::size_t alignment, OnReclaim on_reclaim)
    : allocator_(capacity, escape_size, alignment), on_reclaim_(std::move(on_reclaim)) {}

Result<bool> DeviceTensors::TryAllocate(std::size_t entry_index, std::size_t size, int ring_phase, int origin_rank) {
  if (tensors_.contains(entry_index)) {
    return Internal("Duplicate arrival of entry_index={}", entry_index);
  }
  const auto offset = allocator_.Allocate(size, ring_phase);
  if (!offset) {
    return false;
  }
  tensors_.emplace(entry_index, Tensor{.device_offset = *offset, .ring_phase = ring_phase, .origin_rank = origin_rank});
  return true;
}

const DeviceTensors::Tensor* DeviceTensors::Find(std::size_t entry_index) const {
  const auto entry = tensors_.find(entry_index);
  return entry == tensors_.end() ? nullptr : &entry->second;
}

Status DeviceTensors::ReleaseByUser(std::size_t entry_index) {
  // Close may have already reclaimed the entry.
  if (user_closed_) {
    return OkStatus();
  }
  const auto entry = tensors_.find(entry_index);
  Assert(entry != tensors_.end(), "Release of unknown device tensor");
  entry->second.user_released = true;
  return ReclaimIfUnused(entry);
}

Status DeviceTensors::FinishForwarding(std::size_t entry_index) {
  const auto entry = tensors_.find(entry_index);
  Assert(entry != tensors_.end(), "Forward completion of unknown device tensor");
  entry->second.forwarded = true;
  return ReclaimIfUnused(entry);
}

Status DeviceTensors::CloseUser() {
  user_closed_ = true;
  for (auto entry = tensors_.begin(); entry != tensors_.end();) {
    // Reclaiming erases the entry and may admit more tensors.
    if (Status status = ReclaimIfUnused(entry++); !status.ok()) {
      return status;
    }
  }
  return OkStatus();
}

Status DeviceTensors::ReclaimIfUnused(Entries::iterator entry) {
  const Tensor& tensor = entry->second;
  if (!tensor.forwarded || (!user_closed_ && !tensor.user_released)) {
    return OkStatus();
  }
  if (Status released = allocator_.Release(tensor.device_offset); !released.ok()) {
    return released;
  }
  const std::size_t entry_index = entry->first;
  tensors_.erase(entry);
  on_reclaim_(entry_index);
  return OkStatus();
}

}  // namespace futuretensor
