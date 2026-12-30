// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/base/assert.h"

#include <fmt/base.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <source_location>

namespace futuretensor::detail {

void LogFatal(const char* prefix, const char* message, int error, std::source_location location) noexcept {
  timeval now{};
  ::gettimeofday(&now, nullptr);
  tm local{};
  ::localtime_r(&now.tv_sec, &local);
  const char* file = location.file_name();
  const char* slash = std::strrchr(file, '/');
  fmt::println(stderr, "F{:02}{:02} {:02}:{:02}:{:02}.{:06} {} {}:{}] [FutureTensor] {}{}{}{}", local.tm_mon + 1,
               local.tm_mday, local.tm_hour, local.tm_min, local.tm_sec, now.tv_usec, ::syscall(SYS_gettid),
               slash ? slash + 1 : file, location.line(), prefix, message, error ? ": " : "",
               error ? std::strerror(error) : "");
  std::fflush(stderr);
  std::abort();
}

}  // namespace futuretensor::detail
