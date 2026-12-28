// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/io/page_cache.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/sysmacros.h>
#include <sys/vfs.h>
#include <unistd.h>

#include <algorithm>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "futuretensor/io/io_types.h"
#include "futuretensor/io/memory_filesystem.h"

namespace futuretensor {

namespace {

// Syscall 451 is cachestat on Linux 6.5 and later. Older kernels can reject the query.
std::optional<uint64_t> CachedPages(int fd, uint64_t offset, uint64_t length) {
  struct {
    uint64_t offset, length;
  } range{offset, length};
  struct {
    uint64_t cached, dirty, writeback, evicted, recently_evicted;
  } pages{};
  if (::syscall(451, fd, &range, &pages, 0) != 0) {
    return std::nullopt;
  }
  return pages.cached;
}

}  // namespace

bool IsFileInMemory(const std::string& filename) {
  struct statfs filesystem {};
  return ::statfs(filename.c_str(), &filesystem) == 0 && IsMemoryFilesystem(filesystem);
}

std::tuple<uint64_t, uint64_t, bool> PageCacheBytes(const std::vector<std::string>& filenames) {
  // Split the sampling budget across files, with at least one window per file.
  // 512 windows of 256 pages cover 512 MiB at 4 KiB per page.
  constexpr uint64_t kWindows = 512;
  uint64_t cached = 0;
  uint64_t total = 0;
  bool block_device = true;
  for (const std::string& filename : filenames) {
    const UniqueFd fd{::open(filename.c_str(), O_RDONLY | O_CLOEXEC)};
    if (!fd) {
      return {0, 0, false};
    }
    struct stat info {};
    if (::fstat(fd.Get(), &info) != 0 || !S_ISREG(info.st_mode)) {
      return {0, 0, false};
    }
    const auto size = static_cast<uint64_t>(info.st_size);
    const auto windows = std::max<uint64_t>(kWindows / filenames.size(), 1);
    const auto bytes = EstimateCachedBytes(
        size, windows, [&](uint64_t offset, uint64_t length) { return CachedPages(fd.Get(), offset, length); });
    if (bytes < 0) {
      return {0, 0, false};
    }
    cached += static_cast<uint64_t>(bytes);
    total += size;
    // Lustre can report a device number with no corresponding block device.
    const std::string device =
        "/sys/dev/block/" + std::to_string(major(info.st_dev)) + ":" + std::to_string(minor(info.st_dev));
    block_device = block_device && ::access(device.c_str(), F_OK) == 0;
  }
  return {cached, total, block_device};
}

}  // namespace futuretensor
