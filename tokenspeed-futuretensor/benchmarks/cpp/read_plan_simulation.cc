// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

// Simulates one load and prints JSON metrics for comparing revisions.
//
// futuretensor_read_plan_simulation WORLD_SIZE STAGING_BYTES DEVICE_BYTES CHUNK_BYTES IO_DEPTH MAX_ENTRY_BYTES < input
//
// Input lines follow file order and contain `file_index size targets` with comma-separated target ranks.
// The loader plans and schedules reads and allocates buffers. The virtual clock models storage, copies and
// consumption at fixed rates and omits inter-rank transfers, so timings cannot predict actual load times.

#include <fmt/format.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <functional>
#include <iostream>
#include <iterator>
#include <memory>
#include <queue>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "futuretensor/base/alignment.h"
#include "futuretensor/base/assert.h"
#include "futuretensor/io/io_types.h"
#include "futuretensor/loader/device_tensors.h"
#include "futuretensor/loader/load_plan.h"
#include "futuretensor/loader/read_assigner.h"
#include "futuretensor/loader/read_scheduler.h"
#include "futuretensor/loader/room_queue.h"
#include "futuretensor/loader/tensor_index.h"

namespace futuretensor {
namespace {

constexpr std::size_t kTensorAlignment = 16;
// Per-rank rates in bytes/ns and latencies in ns. Copies and consumption keep up with the measured NVMe rate.
constexpr double kStorageRate = 48;
constexpr double kCopyRate = 110;
constexpr double kConsumerRate = 60;
constexpr double kReadLatency = 200'000;
constexpr double kCopyLatency = 5'000;
constexpr double kConsumerLatency = 100'000;

struct Tensors {
  TensorIndex index;
  LoadPlan plan;
  std::vector<SourceFile> files;
};

Tensors ReadTensors(std::istream& input) {
  constexpr std::size_t kHeaderBytes = 4096 + 8;
  Tensors tensors;
  std::string line;
  while (std::getline(input, line)) {
    std::istringstream fields{line};
    LoadEntry entry;
    fields >> entry.file_index >> entry.size;
    for (std::string rank; std::getline(fields >> std::ws, rank, ',');) {
      entry.target_ranks.push_back(std::stoi(rank));
    }
    if (entry.file_index >= tensors.files.size()) {
      tensors.files.resize(entry.file_index + 1);
    }
    std::size_t& file_size = tensors.files[entry.file_index].size;
    file_size = std::max(file_size, kHeaderBytes);
    entry.file_offset = file_size;
    file_size += entry.size;
    tensors.index.parts.push_back(
        {.tensor_index = tensors.index.tensors.size(), .file_offset = entry.file_offset, .size = entry.size});
    tensors.index.tensors.push_back({.data_type = DataType::kU8, .file_index = entry.file_index});
    tensors.plan.entries.push_back(std::move(entry));
    tensors.plan.first_parts.push_back(tensors.plan.entries.size());
  }
  return tensors;
}

struct Rank {
  std::unique_ptr<ReadScheduler> scheduler;
  std::unique_ptr<DeviceTensors> device;
  RoomQueue<std::size_t> waiting_copies;
  double storage_free{0};
  double copy_free{0};
  double consumer_free{0};
  std::size_t bytes_read{0};
};

enum class Stage { kRead, kCopy, kConsumer };

struct Event {
  double time;
  std::size_t sequence;
  int rank;
  Stage stage;
  std::size_t index;  // A slot for reads, otherwise an entry.

  bool operator>(const Event& other) const { return std::tie(time, sequence) > std::tie(other.time, other.sequence); }
};

class Simulation {
 public:
  Simulation(const std::vector<LoadEntry>& entries, const std::vector<SourceFile>& files, int world_size,
             std::size_t staging_bytes, std::size_t device_bytes, std::size_t chunk_bytes, std::size_t io_depth)
      : entries_{entries},
        staging_bytes_{staging_bytes},
        assigner_{entries, static_cast<std::size_t>(world_size)},
        ranks_(static_cast<std::size_t>(world_size)) {
    std::size_t largest = kTensorAlignment;
    for (const LoadEntry& entry : entries) {
      largest = std::max(largest, RoundUp(entry.TargetedSize(), kTensorAlignment));
    }
    for (Rank& rank : ranks_) {
      rank.scheduler = std::make_unique<ReadScheduler>(entries, files, staging_bytes, chunk_bytes, io_depth);
      rank.device = std::make_unique<DeviceTensors>(device_bytes, largest, kTensorAlignment, [](std::size_t) {});
    }
  }

  void Run() {
    for (std::size_t rank = 0; rank < ranks_.size(); ++rank) {
      Advance(static_cast<int>(rank), 0);
    }
    while (!events_.empty()) {
      const Event event = events_.top();
      events_.pop();
      Rank& rank = ranks_[static_cast<std::size_t>(event.rank)];
      switch (event.stage) {
        case Stage::kRead:
          FinishRead(rank, event);
          break;
        case Stage::kCopy:
          rank.scheduler->Release(event.index);
          Check(rank.device->FinishForwarding(event.index));
          rank.consumer_free = std::max(event.time, rank.consumer_free) + kConsumerLatency +
                               static_cast<double>(entries_[event.index].size) / kConsumerRate;
          events_.push(Event{rank.consumer_free, sequence_++, event.rank, Stage::kConsumer, event.index});
          break;
        case Stage::kConsumer:
          Check(rank.device->ReleaseByUser(event.index));
          Check(rank.waiting_copies.AdmitAvailable(
              [&](std::size_t entry_index) { return AllocateDevice(rank, entry_index); },
              [&](std::size_t entry_index) { Copy(rank, event.rank, entry_index, event.time); }));
          break;
      }
      Advance(event.rank, event.time);
    }
    for (const Rank& rank : ranks_) {
      Assert(rank.scheduler->AllSubmitted() && !rank.scheduler->HoldsTensors() && rank.device->Empty(),
             "The load did not drain");
    }
  }

  void Print() const {
    double seconds = 0;
    std::size_t largest_read = 0;
    std::size_t total_read = 0;
    std::size_t staging_used = 0;
    for (const Rank& rank : ranks_) {
      seconds = std::max(seconds, rank.consumer_free / 1e9);
      largest_read = std::max(largest_read, rank.bytes_read);
      total_read += rank.bytes_read;
      staging_used = std::max(staging_used, rank.scheduler->StagingEnd());
    }
    const double mean_read = static_cast<double>(total_read) / static_cast<double>(ranks_.size());
    fmt::print(R"({{"seconds": {:.6f}, "staging_used": {}, "imbalance": {:.4f}}})", seconds, staging_used,
               static_cast<double>(largest_read) / mean_read);
  }

 private:
  void FinishRead(Rank& rank, const Event& event) {
    if (const auto staged = rank.scheduler->FinishRead(static_cast<int>(event.index), true)) {
      Staged(rank, event.rank, staged->entry_index, event.time);
    }
  }

  static void Check(const Status& status) { Assert(status.ok(), "The simulated load failed"); }

  Result<bool> AllocateDevice(Rank& rank, std::size_t entry_index) {
    return rank.device->TryAllocate(entry_index, entries_[entry_index].size, 0, 0);
  }

  void Staged(Rank& rank, int rank_id, std::size_t entry_index, double now) {
    Result<bool> allocated = AllocateDevice(rank, entry_index);
    Check(allocated.status());
    if (*allocated) {
      Copy(rank, rank_id, entry_index, now);
    } else {
      rank.waiting_copies.Push(entries_[entry_index].size, entry_index);
    }
  }

  void Copy(Rank& rank, int rank_id, std::size_t entry_index, double now) {
    rank.copy_free =
        std::max(now, rank.copy_free) + kCopyLatency + static_cast<double>(entries_[entry_index].size) / kCopyRate;
    events_.push(Event{rank.copy_free, sequence_++, rank_id, Stage::kCopy, entry_index});
  }

  void Advance(int rank_id, double now) {
    Rank& rank = ranks_[static_cast<std::size_t>(rank_id)];
    for (;;) {
      while (!rank.scheduler->HasUnreservedClaim() && !rank.scheduler->ClaimsExhausted()) {
        auto batch = assigner_.ClaimBatch(rank_id, static_cast<std::int64_t>(rank.scheduler->FreeStagingBytes()),
                                          staging_bytes_);
        Assert(batch.ok(), "ClaimBatch failed");
        Assert(rank.scheduler->AddClaims(*std::move(batch)).ok(), "AddClaims failed");
      }
      ReadScheduler::Step step = rank.scheduler->Next(false);
      for (const StagingCopyTask& ready : step.ready) {
        Staged(rank, rank_id, ready.entry_index, now);
      }
      if (step.read) {
        Submit(rank, rank_id, *step.read, now);
      } else if (!step.reserved) {
        return;
      }
    }
  }

  void Submit(Rank& rank, int rank_id, const ReadScheduler::ChunkRead& read, double now) {
    const auto size = static_cast<double>(read.request.readable_size);
    rank.bytes_read += read.request.readable_size;
    rank.storage_free = std::max(now, rank.storage_free) + size / kStorageRate;
    events_.push(Event{rank.storage_free + kReadLatency, sequence_++, rank_id, Stage::kRead,
                       static_cast<std::size_t>(read.slot_id)});
  }

  const std::vector<LoadEntry>& entries_;
  const std::size_t staging_bytes_;
  ReadAssigner assigner_;
  std::vector<Rank> ranks_;
  std::priority_queue<Event, std::vector<Event>, std::greater<>> events_;
  std::size_t sequence_{0};
};

}  // namespace
}  // namespace futuretensor

int main(int argc, char** argv) {
  futuretensor::Assert(argc == 7,
                       "Expected WORLD_SIZE STAGING_BYTES DEVICE_BYTES CHUNK_BYTES IO_DEPTH MAX_ENTRY_BYTES");
  std::ios::sync_with_stdio(false);
  const std::vector<std::string> arguments{argv + 1, argv + argc};
  std::vector<std::size_t> sizes;
  std::ranges::transform(arguments, std::back_inserter(sizes),
                         [](const std::string& text) { return std::stoull(text); });
  const futuretensor::Tensors tensors = futuretensor::ReadTensors(std::cin);
  const futuretensor::LoadPlan plan = futuretensor::CoalesceEntries(tensors.index, tensors.plan, sizes[5]);
  futuretensor::Simulation simulation{plan.entries, tensors.files, static_cast<int>(sizes[0]), sizes[1], sizes[2],
                                      sizes[3],     sizes[4]};
  simulation.Run();
  simulation.Print();
}
