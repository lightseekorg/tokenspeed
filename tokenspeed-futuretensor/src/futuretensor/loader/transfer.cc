// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include <memory>
#include <utility>
#include <vector>

#include "futuretensor/fiber/abort_source.h"
#include "futuretensor/fiber/join.h"
#include "futuretensor/fiber/reactor.h"
#include "futuretensor/fiber/receiver.h"
#include "futuretensor/gpu/nccl.h"
#include "futuretensor/loader/loader.h"
#include "futuretensor/loader/stream_queue.h"

namespace futuretensor {

namespace {

struct TransferStream {
  TransferStream(Channel<TransferTask>& tasks, AbortSource& abort) : submissions{tasks, abort} {}

  Receiver<TransferTask> submissions;
  std::unique_ptr<StreamQueue> queue{};
};

}  // namespace

// NCCL calls can block inside the runtime, so transfers have a dedicated worker.
Status Loader::RunTransfer() {
  const std::vector<LoadEntry>& entries = config_.entries;
  const nccl::Communicator communicator = config_.communicator;

  Reactor reactor;
  AbortSource abort;
  const Reactor::Registration stop_poller_registration = AbortWithPipeline(abort);
  TransferStream puts{put_submissions_, abort};
  TransferStream waits{wait_submissions_, abort};
  const auto open_streams = [&]() -> Result<> {
    puts.queue = co_await StreamQueue::Create(kTransferDepth, abort);
    waits.queue = co_await StreamQueue::Create(kTransferDepth, abort);
    co_return OkStatus();
  };

  const auto issue = [&, this](StreamQueue& queue, const TransferTask& task) -> Status {
    // An abort cannot interrupt a call already inside NCCL.
    if (outcome_.PipelineFailed()) {
      return Status{StatusCode::kCancelled, "Pipeline has failed"};
    }
    char* tensor_address = DeviceBuffer() + task.device_offset;
    const std::size_t size = entries[task.entry_index].size;
    if (shmem_acquired_) {
      return task.is_put
                 ? aclshmem::PutSignal(tensor_address, size, task.peer_rank, task.destination_offset, queue.Stream())
                 : aclshmem::WaitSignal(task.peer_rank, queue.Stream());
    }
    return task.is_put ? nccl::Check(nccl::PutSignal(tensor_address, size, task.peer_rank, transfer_window_,
                                                     task.destination_offset, communicator, queue.Stream()),
                                     "ncclPutSignal")
                       : nccl::Check(nccl::WaitSignal(task.peer_rank, communicator, queue.Stream()), "ncclWaitSignal");
  };
  const auto complete = [this](Future<> transferred, TransferTask task) -> Future<> {
    co_await std::move(transferred);
    transfer_completions_.Push(task);
    co_return OkStatus();
  };
  const auto serve = [&](TransferStream& stream) -> Future<> {
    StreamQueue& queue = *stream.queue;
    for (;;) {
      co_await queue.WaitForRoom();
      const TransferTask task = co_await stream.submissions.Pop();
      co_await issue(queue, task);
      Detach(abort, complete(queue.Mark(), task));
    }
  };

  // A pipeline failure can precede StartTransfers. Only a cancelled open can skip the collective.
  const auto register_window = [&, this]() -> Future<> {
    while (!transfers_started_ && !worker_stop_requested_) {
      co_await reactor.Yield();
    }
    // StartTransfers may have raced the first check before CancelOpen requested the stop.
    if (!transfers_started_) {
      window_registration_ended_.Notify();
      co_return Status{StatusCode::kCancelled, "Open is cancelled"};
    }
    Status registered = RegisterTransferWindow();
    window_registration_ended_.Notify();
    co_return registered;
  };
  if (Status registered = reactor.Run(register_window()); !registered.ok()) {
    return registered;
  }
  if (Status opened = open_streams(); !opened.ok()) {
    return opened;
  }
  // Draining outstanding operations could block forever after a peer exits.
  return reactor.Run(RunFibers(abort, serve(puts), serve(waits)));
}

}  // namespace futuretensor
