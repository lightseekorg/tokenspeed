// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <tuple>
#include <vector>

namespace futuretensor {

bool IsFileInMemory(const std::string& filename);

// Returns cached bytes, total bytes and whether all files use block devices. Failure yields {0, 0, false}.
std::tuple<uint64_t, uint64_t, bool> PageCacheBytes(const std::vector<std::string>& filenames);

// Sample the center of each equal partition to bound per-page work on large files. Return -1 on failure.
template <typename CountPages>
int64_t EstimateCachedBytes(uint64_t size, uint64_t windows, CountPages count_pages) {
  // For large files a 256-page window samples 1 MiB at 4 KiB per page.
  constexpr uint64_t kWindowPages = 256;
  const auto page = static_cast<uint64_t>(::sysconf(_SC_PAGESIZE));
  const uint64_t file_pages = (size + page - 1) / page;
  if (file_pages == 0) {
    return 0;
  }
  uint64_t window_pages = kWindowPages;
  if (file_pages <= windows * kWindowPages) {
    windows = 1;
    window_pages = file_pages;
  }
  const uint64_t part_pages = file_pages / windows;
  uint64_t cached_pages = 0;
  for (uint64_t window = 0; window < windows; ++window) {
    const uint64_t offset = (part_pages * window + (part_pages - window_pages) / 2) * page;
    const auto cached = count_pages(offset, window_pages * page);
    if (!cached) {
      return -1;
    }
    cached_pages += std::min(*cached, window_pages);
  }
  return static_cast<int64_t>(static_cast<double>(cached_pages) / static_cast<double>(windows * window_pages) *
                              static_cast<double>(size));
}

}  // namespace futuretensor
