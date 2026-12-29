// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <unistd.h>

#include <cstddef>

namespace futuretensor {

inline std::size_t PageSize() {
  static const std::size_t kPageSize = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
  return kPageSize;
}

constexpr std::size_t DivideRoundingUp(std::size_t value, std::size_t divisor) {
  return value / divisor + (value % divisor != 0 ? 1 : 0);
}

constexpr std::size_t RoundDown(std::size_t value, std::size_t multiple) { return value / multiple * multiple; }

constexpr std::size_t RoundUp(std::size_t value, std::size_t multiple) {
  return DivideRoundingUp(value, multiple) * multiple;
}

}  // namespace futuretensor
