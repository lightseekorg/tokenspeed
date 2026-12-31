// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <utility>
#include <vector>

#include "base/test_macros.h"

namespace futuretensor::test {

// The same seed gives the same walk on every standard library: no distribution class is used.
class ModelRandom {
 public:
  explicit ModelRandom(std::uint64_t seed) : engine_{Mix(seed)} {}

  // Uniform enough for a test walk, in [0, bound).
  std::size_t Below(std::size_t bound) { return static_cast<std::size_t>(engine_()) % bound; }

  bool Chance(std::size_t numerator, std::size_t denominator) { return Below(denominator) < numerator; }

  template <typename T>
  const T& Pick(const std::vector<T>& values) {
    return values[Below(values.size())];
  }

  template <typename T>
  void Shuffle(std::vector<T>& values) {
    for (std::size_t i = values.size(); i > 1; --i) {
      std::swap(values[i - 1], values[Below(i)]);
    }
  }

 private:
  // Neighboring seeds would otherwise start with neighboring engine states.
  static std::uint32_t Mix(std::uint64_t seed) {
    return static_cast<std::uint32_t>(((seed + 1) * 0x9E3779B97F4A7C15ULL) >> 32U);
  }

  std::minstd_rand engine_;
};

// A decimal override from the environment, or `fallback` when the variable is unset.
inline std::uint64_t ModelTestSetting(const char* name, std::uint64_t fallback) {
  const char* text = std::getenv(name);  // NOLINT(concurrency-mt-unsafe)
  if (text == nullptr) {
    return fallback;
  }
  char* end = nullptr;
  const std::uint64_t value = std::strtoull(text, &end, 10);
  CATCH_INFO("Invalid " << name << "='" << text << "', must be a decimal number");
  CATCH_REQUIRE((end != text && *end == '\0'));
  return value;
}

// FUTURETENSOR_MODEL_TEST_SEED picks the first seed and FUTURETENSOR_MODEL_TEST_ITERATIONS how many follow it.
inline std::vector<std::uint64_t> ModelTestSeeds(std::uint64_t default_count) {
  const std::uint64_t first = ModelTestSetting("FUTURETENSOR_MODEL_TEST_SEED", 1);
  const std::uint64_t count = ModelTestSetting("FUTURETENSOR_MODEL_TEST_ITERATIONS", default_count);
  std::vector<std::uint64_t> seeds;
  for (std::uint64_t i = 0; i < count; ++i) {
    seeds.push_back(first + i);
  }
  return seeds;
}

}  // namespace futuretensor::test
