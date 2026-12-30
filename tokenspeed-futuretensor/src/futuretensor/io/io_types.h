// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <sys/mman.h>
#include <unistd.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>

namespace futuretensor {

// Depth bounds both the ring size and the mmap worker count.
inline constexpr std::size_t kMaxIoDepth = 1024;
// A 1 GiB read fits in the signed 32-bit io_uring completion result.
inline constexpr std::size_t kMaxChunkSize = std::size_t{1} << 30U;

enum class Backend : std::uint8_t {
  kUring = 1,
  kMmap = 2,
  kMooncake = 3,
};

struct ReadRequest {
  std::size_t aligned_size{0};
  std::size_t readable_size{0};
  std::size_t file_index{0};
  std::size_t file_offset{0};
  std::size_t staging_offset{0};
  std::size_t bytes_completed{0};
};

class UniqueFd {
 public:
  UniqueFd() = default;
  explicit UniqueFd(int fd) : fd_{fd} {}
  UniqueFd(UniqueFd&& other) noexcept : fd_{std::exchange(other.fd_, -1)} {}
  UniqueFd& operator=(UniqueFd&& other) noexcept {
    if (this != &other) {
      Reset();
      fd_ = std::exchange(other.fd_, -1);
    }
    return *this;
  }
  UniqueFd(const UniqueFd&) = delete;
  UniqueFd& operator=(const UniqueFd&) = delete;
  ~UniqueFd() { Reset(); }

  int Get() const { return fd_; }
  explicit operator bool() const { return fd_ >= 0; }

  void Reset() {
    if (fd_ >= 0) {
      ::close(fd_);
      fd_ = -1;
    }
  }

 private:
  int fd_{-1};
};

class UniqueMapping {
 public:
  UniqueMapping() = default;
  UniqueMapping(void* data, std::size_t size) : data_{static_cast<char*>(data)}, size_{size} {}
  UniqueMapping(UniqueMapping&& other) noexcept
      : data_{std::exchange(other.data_, nullptr)}, size_{std::exchange(other.size_, 0)} {}
  UniqueMapping& operator=(UniqueMapping&& other) noexcept {
    if (this != &other) {
      Reset();
      data_ = std::exchange(other.data_, nullptr);
      size_ = std::exchange(other.size_, 0);
    }
    return *this;
  }
  UniqueMapping(const UniqueMapping&) = delete;
  UniqueMapping& operator=(const UniqueMapping&) = delete;
  ~UniqueMapping() { Reset(); }

  char* Data() const { return data_; }
  explicit operator bool() const { return data_ != nullptr; }

  // Give up ownership without unmapping the region.
  void Release() {
    data_ = nullptr;
    size_ = 0;
  }

  void Reset() {
    if (data_ != nullptr) {
      ::munmap(std::exchange(data_, nullptr), std::exchange(size_, 0));
    }
  }

 private:
  char* data_{nullptr};
  std::size_t size_{0};
};

struct SourceFile {
  std::string filename{};
  UniqueFd fd{};
  std::size_t size{0};
};

}  // namespace futuretensor
