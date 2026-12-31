// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <absl/time/time.h>
#include <time.h>

#include <cstdint>

#include "base/test_macros.h"

namespace futuretensor::test::fake_clock_internal {

// Thread-local so the clock of a test does not move under the threads it starts.
inline constinit thread_local std::int64_t offset_ns = 0;
inline constinit thread_local std::int64_t monotonic_reads = 0;

}  // namespace futuretensor::test::fake_clock_internal

// A target that includes this header must link with LINKER:--wrap=clock_gettime, which sends every
// clock_gettime call of the executable and its static libraries here.
extern "C" {

int __real_clock_gettime(clockid_t clock, timespec* now);

// Only the linker refers to this definition, so `used` keeps it in the object file.
[[gnu::used]] inline int __wrap_clock_gettime(clockid_t clock, timespec* now) {
  namespace internal = futuretensor::test::fake_clock_internal;
  const int result = __real_clock_gettime(clock, now);
  if (result == 0 && clock == CLOCK_MONOTONIC) {
    ++internal::monotonic_reads;
    if (internal::offset_ns != 0) {
      *now = absl::ToTimespec(absl::DurationFromTimespec(*now) + absl::Nanoseconds(internal::offset_ns));
    }
  }
  return result;
}

}  // extern "C"

namespace futuretensor::test {

// Moves the monotonic clock of this thread forward on request. The real clock keeps running underneath,
// so a reactor that sleeps until a deadline still wakes. Use deadlines far beyond the run time of a test
// and Advance() to them to make the outcome independent of real time.
//
// Destruction moves the clock back to where it would be without this object, so destroy the timers armed
// under it first.
class FakeClock {
 public:
  FakeClock() = default;
  FakeClock(const FakeClock&) = delete;
  FakeClock& operator=(const FakeClock&) = delete;
  ~FakeClock() { fake_clock_internal::offset_ns = saved_offset_ns_; }

  void Advance(absl::Duration duration) {
    CATCH_REQUIRE(duration >= absl::ZeroDuration());
    fake_clock_internal::offset_ns += absl::ToInt64Nanoseconds(duration);
  }

  // How many times this thread has read the monotonic clock since construction.
  std::int64_t MonotonicReads() const { return fake_clock_internal::monotonic_reads - saved_monotonic_reads_; }

 private:
  const std::int64_t saved_offset_ns_{fake_clock_internal::offset_ns};
  const std::int64_t saved_monotonic_reads_{fake_clock_internal::monotonic_reads};
};

}  // namespace futuretensor::test
