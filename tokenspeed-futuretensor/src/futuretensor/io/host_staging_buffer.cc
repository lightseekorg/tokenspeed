// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/io/host_staging_buffer.h"

#include <fmt/format.h>

#include <algorithm>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#include "futuretensor/base/alignment.h"
#include "futuretensor/gpu/cuda.h"

namespace futuretensor {

namespace {

class BackgroundReleases {
 public:
  ~BackgroundReleases() { Join().IgnoreError(); }

  void ReleaseBuffer(HostStagingBuffer&& buffer, int device) {
    // Waiting bounds the memory held by back-to-back closes. Leave any failure for Join().
    JoinThreads();
    std::lock_guard lock{mutex_};
    threads_.emplace_back([this, buffer = std::move(buffer), device]() mutable {
      Status released = cuda::Check(cuda::GetApi().set_device(device), "cudaSetDevice");
      if (released.ok()) {
        released = buffer.Release();
      }
      Record(std::move(released));
    });
  }

  void UnpinMappings(std::vector<char*>&& segments, int device) {
    std::lock_guard lock{mutex_};
    threads_.emplace_back([this, segments = std::move(segments), device] {
      Record(cuda::Check(cuda::GetApi().set_device(device), "cudaSetDevice"));
      for (char* segment : segments) {
        Record(cuda::Check(cuda::GetApi().host_unregister(segment), "cudaHostUnregister"));
      }
    });
  }

  Status Join() {
    JoinThreads();
    std::lock_guard lock{mutex_};
    return std::exchange(first_failure_, OkStatus());
  }

 private:
  void JoinThreads() {
    std::vector<std::jthread> joining;
    {
      std::lock_guard lock{mutex_};
      joining.swap(threads_);
    }
    // Workers need the mutex to record their failures.
    for (std::jthread& thread : joining) {
      thread.join();
    }
  }

  void Record(Status released) {
    std::lock_guard lock{mutex_};
    first_failure_.Update(std::move(released));
  }

  std::mutex mutex_;
  std::vector<std::jthread> threads_;
  Status first_failure_;
};

BackgroundReleases& GetBackgroundReleases() {
  static BackgroundReleases releases;
  return releases;
}

}  // namespace

Result<HostStagingBuffer> HostStagingBuffer::Allocate(std::size_t size) {
  HostStagingBuffer buffer;
  if (const int error = ::posix_memalign(&buffer.data_, PageSize(), size); error != 0) {
    buffer.data_ = nullptr;
    return ErrnoStatus(fmt::format("Fail to allocate {} bytes of staging memory", size), error);
  }
  buffer.size_ = size;
  return buffer;
}

HostStagingBuffer& HostStagingBuffer::operator=(HostStagingBuffer&& other) noexcept {
  if (this != &other) {
    HostStagingBuffer released{std::move(*this)};
    data_ = std::exchange(other.data_, nullptr);
    size_ = std::exchange(other.size_, 0);
    registered_bytes_ = std::exchange(other.registered_bytes_, 0);
  }
  return *this;
}

HostStagingBuffer::~HostStagingBuffer() {
  if (data_ != nullptr && !Release().ok()) {
    // Freeing still-pinned memory is unsafe.
    data_ = nullptr;
  }
}

Result<> HostStagingBuffer::RegisterNextSegment() {
  const std::size_t segment_size = std::min(kRegistrationSegmentSize, size_ - registered_bytes_);
  Status pinned =
      cuda::Check(cuda::GetApi().host_register(Data() + registered_bytes_, segment_size, 0), "cudaHostRegister");
  if (pinned.ok()) {
    registered_bytes_ += segment_size;
  }
  return pinned;
}

Result<> HostStagingBuffer::Release() {
  while (registered_bytes_ != 0) {
    const std::size_t offset = RoundDown(registered_bytes_ - 1, kRegistrationSegmentSize);
    co_await cuda::Check(cuda::GetApi().host_unregister(Data() + offset), "cudaHostUnregister");
    registered_bytes_ = offset;
  }
  std::free(data_);
  data_ = nullptr;
  size_ = 0;
  co_return OkStatus();
}

void HostStagingBuffer::ReleaseInBackground(HostStagingBuffer buffer, int device) {
  GetBackgroundReleases().ReleaseBuffer(std::move(buffer), device);
}

Result<> HostStagingBuffer::JoinBackgroundReleases() { return GetBackgroundReleases().Join(); }

void UnpinMappingsInBackground(std::vector<char*> segments, int device) {
  if (segments.empty()) {
    return;
  }
  GetBackgroundReleases().UnpinMappings(std::move(segments), device);
}

}  // namespace futuretensor
