// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <source_location>

namespace futuretensor {

namespace detail {

[[noreturn, gnu::cold]] void LogFatal(const char* prefix, const char* message, int error,
                                      std::source_location location) noexcept;

}  // namespace detail

[[noreturn, gnu::cold]] inline void Fatal(const char* message, int error = 0,
                                          std::source_location location = std::source_location::current()) noexcept {
  detail::LogFatal("", message, error, location);
}

// Use Status for errors caused by callers, files, system calls or peers.
inline void Assert(bool condition, const char* message,
                   std::source_location location = std::source_location::current()) {
  if (!condition) [[unlikely]] {
    detail::LogFatal("Check failed: ", message, 0, location);
  }
}

}  // namespace futuretensor
