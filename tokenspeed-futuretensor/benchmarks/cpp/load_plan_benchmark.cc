// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include <benchmark/benchmark.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "futuretensor/base/alignment.h"
#include "futuretensor/loader/data_type.h"
#include "futuretensor/loader/load_plan.h"
#include "futuretensor/loader/tensor_index.h"
#include "loader/load_plan_test_helpers.h"

namespace futuretensor {
namespace {

// Two full 4096-part selection blocks, with both page-aligned and unaligned offsets.
constexpr std::size_t kTensors = 8192;

void BM_ReadWarmIndex(benchmark::State& state) {
  test::Files files;
  std::vector<std::pair<std::string, std::size_t>> tensors;
  for (std::size_t i = 0; i < kTensors; ++i) {
    tensors.emplace_back("weight." + std::to_string(i), 256);
  }
  const auto path = files.Write("weights.safetensors", test::ByteTensors(tensors), kTensors * 256);
  for (auto _ : state) {
    auto index = test::Read({path});
    if (!index.ok() || index->tensors.size() != kTensors) {
      state.SkipWithError("Fail to index the generated tensors");
      break;
    }
    benchmark::DoNotOptimize(*index);
  }
}
BENCHMARK(BM_ReadWarmIndex)->UseRealTime();

struct Workload {
  TensorIndex index;
  std::vector<std::uint8_t> matching;

  explicit Workload(std::int64_t percent, int ranks = 1) : matching(kTensors * ranks) {
    index.tensors.resize(kTensors);
    std::size_t offset = 0;
    for (std::size_t i = 0; i < kTensors; ++i) {
      index.tensors[i].data_type = DataType::kU8;
      const std::size_t size = 256 << (i % 8);
      index.parts.push_back({.tensor_index = i, .file_offset = offset, .size = size});
      offset += size;
    }
    std::mt19937 random;
    std::ranges::generate(matching, [&] { return random() % 100 < static_cast<unsigned>(percent); });
  }
};

void BM_SelectParts(benchmark::State& state) {
  const Workload data(state.range(0));
  for (auto _ : state) {
    benchmark::DoNotOptimize(SelectParts(data.index, data.matching));
  }
}
BENCHMARK(BM_SelectParts)->Arg(5)->Arg(100);

void BM_SelectedSize(benchmark::State& state) {
  const Workload data(state.range(0));
  for (auto _ : state) {
    benchmark::DoNotOptimize(SelectedSize(data.index, data.matching));
  }
}
BENCHMARK(BM_SelectedSize)->Arg(5)->Arg(100);

void BM_MakeLoadPlan(benchmark::State& state) {
  constexpr int kRanks = 8;
  const Workload data(50, kRanks);
  for (auto _ : state) {
    benchmark::DoNotOptimize(MakeLoadPlan(data.index, data.matching, kRanks));
  }
}
BENCHMARK(BM_MakeLoadPlan);

void BM_CoalesceEntries(benchmark::State& state) {
  const Workload data(100);
  const auto plan = MakeLoadPlan(data.index, data.matching, 1);
  for (auto _ : state) {
    benchmark::DoNotOptimize(CoalesceEntries(data.index, plan, 1 << 20));
  }
}
BENCHMARK(BM_CoalesceEntries);

void BM_TargetedSizes(benchmark::State& state) {
  const Workload data(state.range(0));
  const auto plan = MakeLoadPlan(data.index, data.matching, 1);
  for (auto _ : state) {
    benchmark::DoNotOptimize(plan.TargetedSizes());
  }
}
BENCHMARK(BM_TargetedSizes)->Arg(5)->Arg(50)->Arg(100);

void BM_LargestSpan(benchmark::State& state) {
  const Workload data(state.range(0));
  const auto plan = MakeLoadPlan(data.index, data.matching, 1);
  const auto page = PageSize();
  for (auto _ : state) {
    benchmark::DoNotOptimize(plan.LargestSpan(page));
  }
}
BENCHMARK(BM_LargestSpan)->Arg(5)->Arg(100);

void BM_LargestTargetedSize(benchmark::State& state) {
  const Workload data(state.range(0));
  const auto plan = MakeLoadPlan(data.index, data.matching, 1);
  for (auto _ : state) {
    benchmark::DoNotOptimize(plan.LargestTargetedSize());
  }
}
BENCHMARK(BM_LargestTargetedSize)->Arg(5)->Arg(50)->Arg(100);

}  // namespace
}  // namespace futuretensor
