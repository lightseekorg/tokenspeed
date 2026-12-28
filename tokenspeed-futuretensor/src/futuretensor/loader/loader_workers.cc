// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include <thread>
#include <utility>

#include "futuretensor/fiber/abort_source.h"
#include "futuretensor/fiber/reactor.h"
#include "futuretensor/gpu/cuda.h"
#include "futuretensor/loader/loader.h"

namespace futuretensor {

void Loader::StartHostWorkers() {
  io_backend_->Start();
  storage_io_thread_ = StartWorker(&Loader::RunStorageIo, false);
  device_manager_thread_ = StartWorker(&Loader::RunDeviceManager, false);
  coordinator_thread_ = StartWorker(&Loader::RunCoordinator, false);
}

void Loader::StartCudaWorkers() {
  staging_copy_thread_ = StartWorker(&Loader::RunStagingCopy, true);
  if (needs_transfers_) {
    transfer_thread_ = StartWorker(&Loader::RunTransfer, true);
  } else {
    window_registration_ended_.Notify();
  }
}

void Loader::JoinWorkers() {
  if (coordinator_thread_.joinable()) {
    coordinator_thread_.join();
  }
  worker_stop_requested_ = true;
  for (std::jthread* thread :
       {&storage_io_thread_, &device_manager_thread_, &staging_copy_thread_, &transfer_thread_}) {
    if (thread->joinable()) {
      thread->join();
    }
  }
  if (io_backend_) {
    io_backend_->Stop();
  }
}

std::jthread Loader::StartWorker(WorkerBody body, bool uses_cuda) {
  return std::jthread([this, body, uses_cuda] {
    Status ended = RunWorker(body, uses_cuda);
    if (!ended.ok() && ended.code() != StatusCode::kCancelled) {
      Fail(std::move(ended));
    }
    if (body == &Loader::RunCoordinator) {
      coordinator_ended_.Notify();
    }
  });
}

Result<> Loader::RunWorker(WorkerBody body, bool uses_cuda) {
  if (uses_cuda) {
    co_await cuda::Check(cuda::GetApi().set_device(config_.device), "cudaSetDevice");
  }
  co_return (this->*body)();
}

Reactor::Registration Loader::AbortWithPipeline(AbortSource& abort) {
  return Reactor::Local().RegisterPoller([this, &abort] {
    // After commit the root must finish sending replies even on local failure.
    if ((worker_stop_requested_ || outcome_.ShouldAbort()) && !abort.Requested()) {
      abort.Request(Status{StatusCode::kCancelled, "Pipeline is stopping"});
    }
    return false;
  });
}

}  // namespace futuretensor
