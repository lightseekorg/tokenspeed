// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

// babylon's future still uses std::aligned_storage, deprecated in C++23.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#include <babylon/executor.h>
#include <babylon/future.h>
#pragma GCC diagnostic pop

#include <atomic>
#include <cstddef>
#include <vector>

#include "futuretensor/base/status.h"
#include "futuretensor/io/io_types.h"

namespace futuretensor {

struct IoContext;

class MmapBackend {
 public:
  explicit MmapBackend(IoContext& context);
  ~MmapBackend();

  Result<> OpenFiles();
  void CloseFiles();
  void AbandonMappings();
  std::vector<const char*> InMemoryMappings() const;
  void Start();
  void Stop();
  void ReadChunk(int slot_id);
  bool Poll();
  Result<> AbandonReads();

 private:
  IoContext& context_;
  std::vector<UniqueMapping> mappings_;
  babylon::ThreadPoolExecutor workers_;
  std::vector<babylon::Future<void>> reads_;
  std::atomic<std::size_t> finished_reads_{0};
};

}  // namespace futuretensor
