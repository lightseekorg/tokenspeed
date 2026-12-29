// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <sys/types.h>

// babylon's future still uses std::aligned_storage, deprecated in C++23.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#include <babylon/executor.h>
#include <babylon/future.h>
#pragma GCC diagnostic pop

#include <atomic>
#include <cstddef>
#include <deque>
#include <vector>

#include "futuretensor/base/status.h"
#include "futuretensor/io/uring_ring.h"
#include "futuretensor/io/uring_submission.h"

namespace futuretensor {

struct IoContext;

// Register files to avoid per-read descriptor lookups. Registering staging costs more than CUDA pinning.
class UringBackend {
 public:
  explicit UringBackend(IoContext& context);
  ~UringBackend();

  Result<> OpenFiles();
  void CloseFiles();
  void Start();
  void Stop();
  void ReadChunk(int slot_id);
  bool Poll();
  Result<> AbandonReads();

 private:
  void StartAttempt(int slot_id);
  void StartTailAttempt(int slot_id);
  bool CompleteTailAttempts();
  void SubmitAttempt(int slot_id);
  // False leaves the entry pending for Poll() to retry.
  bool SubmitRingEntry();
  bool ReapAttempts();
  void CompleteAttempt(int slot_id, ssize_t bytes_or_negative_errno);
  void EndRead(int slot_id, Status status);

  IoContext& context_;
  uring::Ring ring_;
  uring::Submissions submissions_;
  std::vector<bool> read_open_;
  std::deque<int> to_resubmit_;
  babylon::ThreadPoolExecutor tail_reader_;
  std::vector<babylon::Future<ssize_t>> tail_attempts_;
  std::atomic<std::size_t> finished_tail_attempts_{0};
};

}  // namespace futuretensor
