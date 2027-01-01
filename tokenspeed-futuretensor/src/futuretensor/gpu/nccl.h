// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <source_location>

#include "futuretensor/base/status.h"
#include "futuretensor/gpu/cuda.h"

namespace futuretensor::nccl {

using Communicator = void*;
using Window = void*;
using Error = int;

// These values mirror the collective library ABI.
inline constexpr Error kSuccess = 0;
inline constexpr int kInt8 = 0;
inline constexpr int kWindowCollSymmetric = 0x01;

struct WaitSignalDescriptor {
  int operation_count;
  int peer;
  int signal_index;
  int context;
};

struct Api {
  const char* (*get_error_string)(Error error) = nullptr;

  // Null on NCCL older than 2.29.
  Error (*mem_alloc)(void** pointer, std::size_t size) = nullptr;
  Error (*mem_free)(void* pointer) = nullptr;
  Error (*window_register)(Communicator communicator, void* pointer, std::size_t size, Window* window,
                           int flags) = nullptr;
  Error (*window_deregister)(Communicator communicator, Window window) = nullptr;
  Error (*put_signal)(const void* source, std::size_t count, int datatype, int peer, Window window, std::size_t offset,
                      int signal_index, int context, unsigned flags, Communicator communicator,
                      cuda::StreamHandle stream) = nullptr;
  Error (*signal)(int peer, int signal_index, int context, unsigned flags, Communicator communicator,
                  cuda::StreamHandle stream) = nullptr;
  Error (*wait_signal)(int descriptor_count, WaitSignalDescriptor* descriptors, Communicator communicator,
                       cuda::StreamHandle stream) = nullptr;

  // Whether aborting the communicator revokes remote writes already issued through a registered window.
  // NCCL and RCCL do; ACLSHMEM has no communicator abort, so peers may still write into the window.
  bool abort_revokes_inflight_puts{true};
  // Invalidates process-lifetime host RMA state after a failed or aborted load; null when there is no such state.
  void (*poison_host_rma)() = nullptr;
  // Acquires the process-lifetime host RMA state for one transfer load and releases it on close. The ACLSHMEM
  // adapter allows only one active multi-rank NPU load with transfers per process; null when no such state exists.
  Error (*acquire_host_rma_state)() = nullptr;
  void (*release_host_rma_state)() = nullptr;

  bool HasHostRma() const {
    return mem_alloc != nullptr && mem_free != nullptr && window_register != nullptr && window_deregister != nullptr &&
           put_signal != nullptr && signal != nullptr && wait_signal != nullptr;
  }
};

Result<> Init();
const Api& GetApi();
Result<> Check(Error error, const char* call, std::source_location location = std::source_location::current());

// Empty tensors still consume a signal to keep peer wait counts aligned.
Error PutSignal(const void* source, std::size_t size, int peer, Window window, std::size_t offset,
                Communicator communicator, cuda::StreamHandle stream);
Error Signal(int peer, Communicator communicator, cuda::StreamHandle stream);
Error WaitSignal(int peer, Communicator communicator, cuda::StreamHandle stream);

}  // namespace futuretensor::nccl
