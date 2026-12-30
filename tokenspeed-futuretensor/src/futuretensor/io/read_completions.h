// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <atomic>
#include <cstddef>
#include <vector>

namespace futuretensor {

// A zero count skips the scan. Workers notify before their futures are ready, so subtract only reported
// completions. Clear each slot before its callback can reuse it.
template <typename Read, typename Poll>
inline bool PollReadCompletions(std::atomic<std::size_t>& finished, std::vector<Read>& reads, Poll poll) {
  if (finished.load(std::memory_order_acquire) == 0) {
    return false;
  }
  std::size_t completed = 0;
  for (std::size_t slot = 0; slot < reads.size(); ++slot) {
    if (poll(static_cast<int>(slot), reads[slot])) {
      ++completed;
    }
  }
  finished.fetch_sub(completed, std::memory_order_release);
  return completed != 0;
}

}  // namespace futuretensor
