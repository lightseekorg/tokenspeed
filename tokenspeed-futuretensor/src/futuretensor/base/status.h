// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <absl/status/status.h>
#include <absl/status/statusor.h>
#include <fmt/base.h>
#include <fmt/format.h>

#include <string_view>
#include <system_error>
#include <utility>

namespace futuretensor {

using absl::OkStatus;
using absl::Status;
using absl::StatusCode;
using absl::StatusOr;

template <typename... Args>
Status InvalidArgument(fmt::format_string<Args...> format, Args&&... args) {
  return Status{StatusCode::kInvalidArgument, fmt::format(format, std::forward<Args>(args)...)};
}

template <typename... Args>
Status FailedPrecondition(fmt::format_string<Args...> format, Args&&... args) {
  return Status{StatusCode::kFailedPrecondition, fmt::format(format, std::forward<Args>(args)...)};
}

template <typename... Args>
Status Unavailable(fmt::format_string<Args...> format, Args&&... args) {
  return Status{StatusCode::kUnavailable, fmt::format(format, std::forward<Args>(args)...)};
}

template <typename... Args>
Status Internal(fmt::format_string<Args...> format, Args&&... args) {
  return Status{StatusCode::kInternal, fmt::format(format, std::forward<Args>(args)...)};
}

// A syscall failure must not become a Python argument error.
inline Status ErrnoStatus(std::string_view context, int errno_value) {
  return Unavailable("{}: {}", context, std::generic_category().message(errno_value));
}

namespace detail {

template <typename T>
struct OutcomeOf {
  using type = StatusOr<T>;
};
template <>
struct OutcomeOf<void> {
  using type = Status;
};
template <typename T>
using Outcome = typename OutcomeOf<T>::type;

inline const Status& StatusOf(const Status& status) { return status; }
template <typename T>
const Status& StatusOf(const StatusOr<T>& result) {
  return result.status();
}

inline Status TakeStatus(Status status) { return status; }

template <typename T>
Status TakeStatus(StatusOr<T> result) {
  return std::move(result).status();
}

}  // namespace detail

}  // namespace futuretensor

// Last: result.h uses the definitions above.
#include "futuretensor/base/result.h"  // IWYU pragma: export
