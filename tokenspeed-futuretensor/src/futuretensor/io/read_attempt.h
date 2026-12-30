// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <sys/types.h>

#include <algorithm>
#include <cerrno>
#include <cstddef>

#include "futuretensor/base/alignment.h"
#include "futuretensor/io/io_types.h"

namespace futuretensor {

inline std::size_t FirstUnreadPageOffset(const ReadRequest& request) {
  return RoundDown(request.bytes_completed, PageSize());
}

enum class ReadAttempt { kComplete, kRetry, kNoProgress, kError };

// Retries reread the last partial page. Counting its prefix twice would mask a stalled read at EOF.
inline ReadAttempt FinishReadAttempt(ReadRequest& request, ssize_t bytes_or_negative_errno) {
  if (bytes_or_negative_errno < 0) {
    const int error = static_cast<int>(-bytes_or_negative_errno);
    return error == EAGAIN || error == EINTR ? ReadAttempt::kRetry : ReadAttempt::kError;
  }
  const std::size_t covered = FirstUnreadPageOffset(request) + static_cast<std::size_t>(bytes_or_negative_errno);
  const std::size_t completed_before = request.bytes_completed;
  request.bytes_completed = std::min(request.readable_size, std::max(completed_before, covered));
  if (request.bytes_completed >= request.readable_size) {
    return ReadAttempt::kComplete;
  }
  return request.bytes_completed == completed_before ? ReadAttempt::kNoProgress : ReadAttempt::kRetry;
}

}  // namespace futuretensor
