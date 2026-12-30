// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <ranges>
#include <vector>

#include "futuretensor/base/status.h"
#include "futuretensor/io/host_staging_buffer.h"

namespace futuretensor {

// Keep each copy within one registration. Larger mapped copies overlap pinning the next segment.
inline std::size_t CopySliceSize(std::size_t source_offset, std::size_t remaining, bool from_mapping) {
  constexpr std::size_t kSegmentSize = HostStagingBuffer::kRegistrationSegmentSize;
  // Quarter-segment slices bound the staged bytes in flight at a fixed queue depth.
  constexpr std::size_t kStagedSliceSize = std::size_t{16} << 20U;
  return std::min(
      {from_mapping ? kSegmentSize : kStagedSliceSize, remaining, kSegmentSize - source_offset % kSegmentSize});
}

// Keep each segment pinned through the last stream operation that reads it.
class MappingPins {
 public:
  explicit MappingPins(std::size_t limit) : limit_{limit} {}

  bool Reuse(char* data, std::int64_t copy) {
    const auto newest_first = segments_ | std::views::reverse;
    const auto segment = std::ranges::find(newest_first, data, &Segment::data);
    if (segment == newest_first.end()) {
      return false;
    }
    segment->last_copy = copy;
    return true;
  }

  // The pin limit must cover all in-flight copies plus the next one.
  template <typename Unpin>
  Status MakeRoom(std::size_t size, std::int64_t completed, Unpin unpin) {
    if (bytes_ + size <= limit_) {
      return OkStatus();
    }
    Status status;
    std::erase_if(segments_, [&](const Segment& segment) {
      if (segment.last_copy > completed) {
        return false;
      }
      status.Update(unpin(segment.data));
      bytes_ -= segment.size;
      return true;
    });
    return status;
  }

  void Add(char* data, std::size_t size, std::int64_t copy) {
    segments_.push_back(Segment{data, size, copy});
    bytes_ += size;
  }

  std::vector<char*> Remaining() const {
    std::vector<char*> addresses;
    addresses.reserve(segments_.size());
    std::ranges::transform(segments_, std::back_inserter(addresses), &Segment::data);
    return addresses;
  }

 private:
  struct Segment {
    char* data;
    std::size_t size;
    std::int64_t last_copy;
  };

  const std::size_t limit_;
  std::size_t bytes_{0};
  std::vector<Segment> segments_;
};

}  // namespace futuretensor
