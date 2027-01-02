// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>

#include "futuretensor/base/status.h"
#include "futuretensor/gpu/cuda.h"

namespace futuretensor::aclshmem {

// The Python bootstrap owns both symmetric allocations for the lifetime of the process.
struct Window {
  void* buffer{nullptr};
  std::int32_t* signals{nullptr};
};

// One transfer load at a time owns the process-wide signal counts. None of these calls is collective.
Result<> Acquire(Window window, int rank, int world_size);
void Release(bool failed);

Status PutSignal(void* source, std::size_t bytes, int peer, std::size_t offset, cuda::StreamHandle stream);
Status WaitSignal(int peer, cuda::StreamHandle stream);

}  // namespace futuretensor::aclshmem
