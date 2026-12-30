// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <utility>
#include <vector>

#include "futuretensor/base/status.h"

namespace futuretensor {

class HostStagingBuffer {
 public:
  // Pin at most 64 MiB per registration so copies can start before the entire buffer is pinned.
  static constexpr std::size_t kRegistrationSegmentSize = std::size_t{64} << 20U;

  static Result<HostStagingBuffer> Allocate(std::size_t size);

  HostStagingBuffer() = default;
  HostStagingBuffer(HostStagingBuffer&& other) noexcept
      : data_{std::exchange(other.data_, nullptr)},
        size_{std::exchange(other.size_, 0)},
        registered_bytes_{std::exchange(other.registered_bytes_, 0)} {}
  HostStagingBuffer& operator=(HostStagingBuffer&& other) noexcept;
  HostStagingBuffer(const HostStagingBuffer&) = delete;
  HostStagingBuffer& operator=(const HostStagingBuffer&) = delete;
  ~HostStagingBuffer();

  explicit operator bool() const { return data_ != nullptr; }
  char* Data() const { return static_cast<char*>(data_); }
  std::size_t RegisteredBytes() const { return registered_bytes_; }

  Result<> RegisterNextSegment();
  // A CUDA failure leaves the remaining segments registered and the memory allocated.
  Result<> Release();

  // Keep the allocation alive if the kernel or device may still use it.
  void Abandon() {
    data_ = nullptr;
    size_ = 0;
    registered_bytes_ = 0;
  }

  // The next JoinBackgroundReleases() reports any failure.
  static void ReleaseInBackground(HostStagingBuffer buffer, int device);

  static Result<> JoinBackgroundReleases();

 private:
  void* data_{nullptr};
  std::size_t size_{0};
  std::size_t registered_bytes_{0};
};

// The mappings must stay until JoinBackgroundReleases().
void UnpinMappingsInBackground(std::vector<char*> segments, int device);

}  // namespace futuretensor
