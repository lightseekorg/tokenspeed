// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include <cstdint>
#include <utility>

#include "futuretensor/base/monotonic_clock.h"
#include "futuretensor/gpu/cuda.h"
#include "futuretensor/gpu/nccl.h"
#include "futuretensor/loader/loader.h"

namespace futuretensor {

Result<> Loader::InitDeviceBuffer() {
  if (needs_transfers_ && nccl::GetApi().acquire_host_rma_state != nullptr) {
    co_await nccl::Check(nccl::GetApi().acquire_host_rma_state(), "acquireHostRmaState");
    host_rma_load_acquired_ = true;
  }
  if (config_.adopted_window) {
    const TransferWindow& adopted = *config_.adopted_window;
    if (adopted.communicator != config_.communicator || adopted.size != config_.device_buffer_size) {
      co_return InvalidArgument(
          "Invalid adopted transfer window, communicator mismatch or size={} differs from "
          "device_buffer_size={}",
          adopted.size, config_.device_buffer_size);
    }
    device_buffer_ = adopted.buffer;
    transfer_window_ = adopted.window;
    device_buffer_from_nccl_ = true;
    co_return OkStatus();
  }
  // A window can only be registered over memory the collective backend allocated. All ranks compute
  // needs_transfers_ from the same target lists, so they make this symmetric allocation together or not at all.
  if (needs_transfers_) {
    device_buffer_from_nccl_ = true;
    co_await nccl::Check(nccl::GetApi().mem_alloc(&device_buffer_, config_.device_buffer_size), "ncclMemAlloc");
    // Allocate before rank agreement so setup failures cannot strand peers in registration.
    window_setup_stream_ = co_await cuda::Stream::Create();
    window_setup_done_ = co_await cuda::Event::Create();
  } else {
    co_await cuda::Check(cuda::GetApi().mem_alloc(&device_buffer_, config_.device_buffer_size), "cudaMalloc");
  }
  co_return OkStatus();
}

Result<> Loader::RegisterTransferWindow() {
  if (transfer_window_ != nullptr) {
    // Adopted windows have already completed the first RMA operation.
    co_return OkStatus();
  }
  const std::int64_t registering = MonotonicNanoseconds();
  // ncclPutSignal requires a symmetric source window with the same size on each rank.
  co_await nccl::Check(nccl::GetApi().window_register(config_.communicator, device_buffer_, config_.device_buffer_size,
                                                      &transfer_window_, nccl::kWindowCollSymmetric),
                       "ncclCommWindowRegister");
  // NCCL can report success with a null window on a communicator that does not support RMA.
  if (transfer_window_ == nullptr) {
    co_return Unavailable(
        "ncclCommWindowRegister returned a null window, communicator does not support symmetric windows or host "
        "RMA");
  }
  // NCCL 2.29 registers signal state collectively on first use. Every rank signals itself to preserve peer counts.
  const cuda::Stream setup_stream = std::move(window_setup_stream_);
  cuda::Event setup_done = std::move(window_setup_done_);
  co_await nccl::Check(nccl::Signal(config_.rank, config_.communicator, setup_stream.Handle()), "ncclSignal");
  co_await nccl::Check(nccl::WaitSignal(config_.rank, config_.communicator, setup_stream.Handle()), "ncclWaitSignal");
  co_await setup_done.Record(setup_stream.Handle());
  co_await setup_done.Synchronize();
  stats_.register_window_ns = MonotonicNanoseconds() - registering;
  co_return OkStatus();
}

Result<> Loader::DestroyDeviceBuffer() {
  if (device_buffer_ == nullptr) {
    co_return OkStatus();
  }
  if (device_buffer_from_nccl_ && outcome_.PipelineFailed() && config_.world_size > 1 &&
      !nccl::GetApi().abort_revokes_inflight_puts) {
    // ACLSHMEM has no abort that revokes in-flight remote puts; another rank may still write into a symmetric
    // buffer. Keep it alive for the process lifetime rather than freeing memory a peer can still touch. A local
    // device allocation is never a transfer target, so it is freed below.
    co_return OkStatus();
  }
  if (transfer_window_ != nullptr) {
    // A failed abort can leave peers writing to this allocation. Keep it alive.
    if (outcome_.PipelineFailed()) {
      co_return OkStatus();
    }
    // An open cancelled before transfers gives an adopted window back, so no rank deregisters it alone.
    if (config_.keep_window || (config_.adopted_window && !transfers_started_)) {
      kept_window_ = TransferWindow{.buffer = device_buffer_,
                                    .size = config_.device_buffer_size,
                                    .window = transfer_window_,
                                    .communicator = config_.communicator};
      transfer_window_ = nullptr;
      device_buffer_ = nullptr;
      co_return OkStatus();
    }
    co_await nccl::Check(nccl::GetApi().window_deregister(config_.communicator, transfer_window_),
                         "ncclCommWindowDeregister");
    transfer_window_ = nullptr;
  }
  if (device_buffer_from_nccl_) {
    co_await nccl::Check(nccl::GetApi().mem_free(device_buffer_), "ncclMemFree");
  } else {
    co_await cuda::Check(cuda::GetApi().mem_free(device_buffer_), "cudaFree");
  }
  device_buffer_ = nullptr;
  co_return OkStatus();
}

Result<> ReleaseTransferWindow(TransferWindow& window) {
  if (window.window != nullptr) {
    co_await nccl::Check(nccl::GetApi().window_deregister(window.communicator, window.window),
                         "ncclCommWindowDeregister");
    window.window = nullptr;
  }
  if (window.buffer != nullptr) {
    co_await nccl::Check(nccl::GetApi().mem_free(window.buffer), "ncclMemFree");
    window.buffer = nullptr;
  }
  co_return OkStatus();
}

}  // namespace futuretensor
