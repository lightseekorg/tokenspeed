// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <absl/synchronization/notification.h>

#include <atomic>
#include <cstddef>
#include <mutex>
#include <utility>
#include <vector>

#include "futuretensor/gpu/cuda.h"
#include "futuretensor/gpu/nccl.h"

namespace futuretensor::test {

// One instance per test, outliving all loader workers.
struct FakeGpu {
  explicit FakeGpu(int world_size = 1);
  ~FakeGpu();

  bool fail_alloc{false};
  std::atomic<bool> fail_free{false};
  std::atomic<int> query_result{cuda::kSuccess};
  absl::Notification queried;
  std::atomic_flag query_started{};
  std::atomic<int> event_synchronizations{0};
  std::atomic<int> stream_synchronizations{0};
  std::atomic<int> frees{0};

  struct Rank {
    int id;
    char* buffer{nullptr};
    std::size_t size{0};
    std::vector<int> signals;
  };
  std::mutex mutex;
  std::vector<Rank> ranks;
  int registrations{0};
  int deregistrations{0};
  bool fail_deregister{false};
  bool fail_second_put{false};
  bool fail_shmem_acquire{false};
  int shmem_acquires{0};
  int shmem_releases{0};
  int shmem_poisoned{0};
  std::size_t shmem_buffer_size{0};
  absl::Notification registered;
  absl::Notification forwarding;
  absl::Notification resume;
  std::vector<std::pair<int, int>> puts;
  std::vector<std::pair<int, int>> waits;
  nccl::Communicator Communicator(int rank) { return &ranks.at(rank); }
  void Abort(int rank);
  void Resume();
};

}  // namespace futuretensor::test
