// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <fmt/format.h>

#include <charconv>
#include <concepts>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <ranges>
#include <string_view>
#include <system_error>

#include "base/test_macros.h"

namespace futuretensor::test {

// Random choices that depend only on the seed. std::shuffle and the standard distributions may produce a
// different sequence in each standard library, so a failure found with one could not be replayed with another.
class TestRandom {
 public:
  // Draws a new seed unless FUTURETENSOR_TEST_SEED gives one. Set it to a printed seed to replay that run.
  TestRandom() : TestRandom{SeedFromEnvironment()} {}
  explicit TestRandom(std::uint64_t seed) : state_{seed} {
    fmt::print(stderr, "TestRandom seed={}, replay with FUTURETENSOR_TEST_SEED={}\n", seed, seed);
  }

  // SplitMix64.
  std::uint64_t Next() {
    state_ += 0x9E3779B97F4A7C15U;
    std::uint64_t mixed = state_;
    mixed = (mixed ^ (mixed >> 30U)) * 0xBF58476D1CE4E5B9U;
    mixed = (mixed ^ (mixed >> 27U)) * 0x94D049BB133111EBU;
    return mixed ^ (mixed >> 31U);
  }

  // Uniform in [0, bound).
  std::uint64_t Below(std::uint64_t bound) {
    CATCH_REQUIRE(bound != 0);
    // Reject the first 2^64 % bound values, which would make the low remainders more likely.
    const std::uint64_t rejected = (std::uint64_t{0} - bound) % bound;
    for (;;) {
      const std::uint64_t value = Next();
      if (value >= rejected) {
        return value % bound;
      }
    }
  }

  template <std::ranges::random_access_range Range>
  std::ranges::range_reference_t<Range> Pick(Range&& range) {
    return At(range, Below(Size(range)));
  }

  template <std::ranges::random_access_range Range>
  void Shuffle(Range&& range) {
    for (std::uint64_t remaining = Size(range); remaining > 1; --remaining) {
      std::ranges::swap(At(range, remaining - 1), At(range, Below(remaining)));
    }
  }

 private:
  static std::uint64_t SeedFromEnvironment() {
    const char* const value = std::getenv("FUTURETENSOR_TEST_SEED");
    if (value == nullptr) {
      std::random_device device;
      return device();
    }
    const std::string_view text{value};
    const char* const text_end = text.data() + text.size();
    std::uint64_t seed = 0;
    const std::from_chars_result parsed = std::from_chars(text.data(), text_end, seed);
    if (parsed.ec != std::errc() || parsed.ptr != text_end) {
      CATCH_FAIL("Invalid FUTURETENSOR_TEST_SEED='" << text << "', must be an unsigned integer");
    }
    return seed;
  }

  template <typename Range>
  static std::uint64_t Size(const Range& range) {
    return static_cast<std::uint64_t>(std::ranges::size(range));
  }

  template <typename Range>
  static std::ranges::range_reference_t<Range> At(Range& range, std::uint64_t index) {
    return std::ranges::begin(range)[static_cast<std::ranges::range_difference_t<Range>>(index)];
  }

  std::uint64_t state_;
};

}  // namespace futuretensor::test
