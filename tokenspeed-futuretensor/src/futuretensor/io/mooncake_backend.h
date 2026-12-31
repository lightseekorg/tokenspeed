// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#include <babylon/executor.h>
#include <babylon/future.h>
#pragma GCC diagnostic pop

#include <array>
#include <functional>
#include <span>
#include <vector>

#include "futuretensor/base/status.h"
#include "futuretensor/io/io_types.h"

namespace futuretensor {

struct IoContext;

// An empty batch drains the Store registration before staging can be released.
using MooncakeReader = std::function<Status(char*, std::span<const ReadRequest>)>;

class MooncakeBackend {
 public:
  explicit MooncakeBackend(IoContext& context) : context_{context} {}

  Result<> OpenFiles();
  void CloseFiles();
  void Start();
  void Stop();
  void ReadChunk(int slot_id) { pending_.push_back(slot_id); }
  bool Poll();
  Result<> AbandonReads();

 private:
  struct Batch {
    babylon::Future<Status> read;
    std::vector<int> slots;
    std::vector<ReadRequest> requests;
  };

  IoContext& context_;
  std::vector<int> pending_;
  // A second batch overlaps Store round trips without multiplying the staging budget.
  std::array<Batch, 2> batches_;
  babylon::ThreadPoolExecutor workers_;
  bool failed_{false};
};

}  // namespace futuretensor
