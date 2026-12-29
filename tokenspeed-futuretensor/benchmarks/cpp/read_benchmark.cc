// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include <benchmark/benchmark.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <numeric>
#include <vector>

#include "futuretensor/base/alignment.h"
#include "futuretensor/base/status.h"
#include "futuretensor/io/io_types.h"
#include "futuretensor/loader/load_entry.h"
#include "futuretensor/loader/read_assigner.h"
#include "futuretensor/loader/read_scheduler.h"
#include "futuretensor/loader/staging_copy.h"

namespace futuretensor {
namespace {

constexpr std::size_t kMiB = 1U << 20;
constexpr std::size_t kStagingBytes = 128 * kMiB;

void BM_ReadAssigner(benchmark::State& state) {
  constexpr int kRanks = 4;
  std::vector<LoadEntry> entries;
  for (std::size_t file = 0; file < 8; ++file) {
    std::size_t offset = 8192;
    for (int i = 0; i < 128; ++i) {
      const std::size_t size = kMiB << (i % 5);
      entries.push_back({.file_index = file,
                         .file_offset = offset,
                         .size = size,
                         .target_ranks = i % 3 == 0 ? std::vector<int>{0, 1, 2, 3} : std::vector<int>{i % kRanks}});
      offset += size;
    }
  }

  for (auto _ : state) {
    ReadAssigner assigner{entries, kRanks};
    std::size_t claimed = 0;
    for (;;) {
      const std::size_t before = claimed;
      for (int rank = 0; rank < kRanks; ++rank) {
        auto batch = assigner.ClaimBatch(rank, kStagingBytes, kStagingBytes);
        if (!batch.ok()) {
          state.SkipWithError(batch.status().ToString().c_str());
          return;
        }
        benchmark::DoNotOptimize(*batch);
        claimed += batch->size();
      }
      if (claimed == before || claimed > entries.size()) {
        break;
      }
    }
    if (claimed != entries.size()) {
      state.SkipWithError("Unexpected number of claimed entries");
      return;
    }
  }
  state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(entries.size()));
}
BENCHMARK(BM_ReadAssigner);

void BM_ReadScheduler(benchmark::State& state) {
  constexpr std::size_t kChunkBytes = 2 * kMiB;
  constexpr std::size_t kSlots = 32;
  std::vector<SourceFile> files(1);
  files[0].size = 8192;
  std::vector<LoadEntry> entries;
  std::size_t chunks = 0;
  for (std::size_t i = 0; i < 512; ++i) {
    const std::size_t size = kMiB << (i % 5);
    entries.push_back({.file_offset = files[0].size, .size = size, .target_ranks = {0}});
    files[0].size += size;
    chunks += DivideRoundingUp(entries.back().PaddedReadSize(), kChunkBytes);
  }
  std::vector<std::int64_t> claims(entries.size());
  std::iota(claims.begin(), claims.end(), 0);

  for (auto _ : state) {
    ReadScheduler scheduler{entries, files, kStagingBytes, kChunkBytes, kSlots};
    if (const auto status = scheduler.AddClaims(claims); !status.ok()) {
      state.SkipWithError(status.ToString().c_str());
      return;
    }
    std::deque<int> pending;
    std::size_t completed = 0;
    for (std::size_t chunk = 0; chunk < chunks; ++chunk) {
      while (pending.size() < kSlots) {
        auto step = scheduler.Next(false);
        if (!step.read) {
          break;
        }
        benchmark::DoNotOptimize(step.read->request);
        pending.push_back(step.read->slot_id);
      }
      if (pending.empty()) {
        state.SkipWithError("No outstanding read before all chunks completed");
        return;
      }
      if (const auto task = scheduler.FinishRead(pending.front(), true)) {
        scheduler.Release(task->entry_index);
        ++completed;
      }
      pending.pop_front();
    }
    if (completed != entries.size() || !pending.empty() || scheduler.HoldsTensors()) {
      state.SkipWithError("Read scheduler did not drain all entries");
      return;
    }
  }
  state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(entries.size()));
}
BENCHMARK(BM_ReadScheduler);

void BM_MappingPinLookup(benchmark::State& state) {
  // The minimum pin window holds two in-flight copies and the next segment.
  constexpr std::size_t kPinned = 3;
  std::array<char, kPinned + 1> segments{};
  MappingPins pins{kPinned};
  std::int64_t copy = 0;
  for (std::size_t i = 0; i < kPinned; ++i) {
    pins.Add(&segments[i], 1, ++copy);
  }

  const bool hit = state.range(0) != 0;
  char* segment = &segments[hit ? kPinned - 1 : kPinned];
  for (auto _ : state) {
    benchmark::DoNotOptimize(segment);
    if (pins.Reuse(segment, ++copy) != hit) {
      state.SkipWithError("Unexpected mapping pin lookup result");
      return;
    }
  }
}
BENCHMARK(BM_MappingPinLookup)->ArgName("hit")->Arg(0)->Arg(1);

// Track segment identities only. Four copies stay in flight as an eight-segment pin window fills.
void BM_MappingPins(benchmark::State& state) {
  std::array<char, 64> segments{};
  for (auto _ : state) {
    MappingPins pins{8};
    std::int64_t copy = 0;
    std::size_t unpinned = 0;
    for (char& segment : segments) {
      auto status = pins.MakeRoom(1, copy - 4, [&](char*) {
        ++unpinned;
        return OkStatus();
      });
      if (!status.ok()) {
        state.SkipWithError(status.ToString().c_str());
        return;
      }
      pins.Add(&segment, 1, copy);
      ++copy;
    }
    auto remaining = pins.Remaining();
    benchmark::DoNotOptimize(remaining);
    if (unpinned + remaining.size() != segments.size() || unpinned == 0) {
      state.SkipWithError("Unexpected pin count after eviction");
      return;
    }
  }
}
BENCHMARK(BM_MappingPins);

}  // namespace
}  // namespace futuretensor
