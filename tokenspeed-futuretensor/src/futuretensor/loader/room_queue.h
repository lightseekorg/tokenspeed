// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cstddef>
#include <deque>
#include <iterator>
#include <limits>
#include <ranges>
#include <set>
#include <utility>
#include <vector>

#include "futuretensor/base/status.h"

namespace futuretensor {

// Smaller requests can pass a blocked request.
template <typename T>
class RoomQueue {
 public:
  void Push(std::size_t size, T item) {
    entries_.push_back(Entry{size, std::move(item)});
    sizes_.insert(size);
  }

  // No memory is freed during a pass, so a refusal rules out requests of the same size or larger.
  template <typename TryAllocate, typename OnAdmit>
  Status AdmitAvailable(TryAllocate try_allocate, OnAdmit on_admit) {
    std::size_t smallest_refused = std::numeric_limits<std::size_t>::max();
    std::vector<Entry> refused;
    Status status = OkStatus();
    while (!sizes_.empty() && *sizes_.begin() < smallest_refused) {
      Entry& entry = entries_.front();
      if (entry.size < smallest_refused) {
        Result<bool> allocated = try_allocate(entry.item);
        if (!allocated.ok()) {
          status = allocated.status();
          break;
        }
        if (*allocated) {
          sizes_.erase(sizes_.find(entry.size));
          on_admit(entry.item);
          entries_.pop_front();
          continue;
        }
        smallest_refused = entry.size;
      }
      refused.push_back(std::move(entry));
      entries_.pop_front();
    }
    // Keep refused requests ahead of unvisited ones.
    std::ranges::move(refused | std::views::reverse, std::front_inserter(entries_));
    return status;
  }

 private:
  struct Entry {
    std::size_t size;
    T item;
  };

  std::deque<Entry> entries_;
  std::multiset<std::size_t> sizes_;
};

}  // namespace futuretensor
