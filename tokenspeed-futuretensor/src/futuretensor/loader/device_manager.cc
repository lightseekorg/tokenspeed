// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include <cstdint>
#include <utility>
#include <vector>

#include "futuretensor/base/assert.h"
#include "futuretensor/base/monotonic_clock.h"
#include "futuretensor/control/control_port.h"
#include "futuretensor/control/control_routing.h"
#include "futuretensor/fiber/abort_source.h"
#include "futuretensor/fiber/condition.h"
#include "futuretensor/fiber/join.h"
#include "futuretensor/fiber/receiver.h"
#include "futuretensor/fiber/waiters.h"
#include "futuretensor/loader/device_tensors.h"
#include "futuretensor/loader/load_entry.h"
#include "futuretensor/loader/loader.h"
#include "futuretensor/loader/offer_admissions.h"
#include "futuretensor/loader/put_sequences.h"
#include "futuretensor/loader/room_queue.h"
#include "futuretensor/loader/transfer_ring.h"

namespace futuretensor {

class Loader::DeviceManager {
 public:
  DeviceManager(Loader& loader, std::size_t expected_tensor_count)
      : loader_{loader}, expected_tensor_count_{expected_tensor_count} {
    control_port_.Handle<TransferOffer>(
        [this](int caller_rank, TransferOffer offer) { return Receive(caller_rank, offer); });
    control_port_.Handle<PutRequest>([this](int caller_rank, PutRequest request) { return Put(caller_rank, request); });
  }

  Future<> Run() {
    return RunFibers(abort_, ServeCopyCompletions(), ServeTransferCompletions(), ServeClose(), ServeUserReleases(),
                     control_port_.Serve(control_frames_), ServeReadCompletions(), ServeWaitingOffers(),
                     ServeWaitingCopies());
  }

 private:
  Future<> ServeCopyCompletions() {
    for (;;) {
      const StagingCopyTask copied = co_await copy_completions_.Pop();
      stats_.copy.Record(MonotonicNanoseconds() - copied.submitted_ns);
      stats_.copied_bytes << static_cast<std::int64_t>(entries_[copied.entry_index].size);
      co_await DeliverAndForward(copied.entry_index);
    }
  }

  Future<> ServeTransferCompletions() {
    for (;;) {
      const TransferTask completed = co_await transfer_completions_.Pop();
      (completed.is_put ? stats_.put : stats_.wait).Record(MonotonicNanoseconds() - completed.submitted_ns);
      (completed.is_put ? stats_.put_bytes : stats_.received_bytes)
          << static_cast<std::int64_t>(entries_[completed.entry_index].size);
      // Resolve resumes the transfer inline.
      const bool awaited = operation_waiters_.Resolve(completed.operation_id);
      Assert(awaited, "Completion of unknown transfer");
      if (completed.is_put) {
        co_await device_tensors_.FinishForwarding(completed.entry_index);
      }
    }
  }

  Future<> ServeClose() {
    co_await close_requests_.Pop();
    co_return device_tensors_.CloseUser();
  }

  Future<> ServeUserReleases() {
    for (;;) {
      const std::size_t entry_index = co_await user_releases_.Pop();
      co_await device_tensors_.ReleaseByUser(entry_index);
    }
  }

  Future<> ServeReadCompletions() {
    for (;;) {
      const StagingCopyTask copy_task = co_await read_completions_.Pop();
      if (co_await TryAllocate(copy_task.entry_index, 0, rank_)) {
        SubmitCopy(copy_task);
      } else {
        waiting_copies_.Push(entries_[copy_task.entry_index].size, copy_task);
      }
    }
  }

  // One fiber handles the queue to avoid waking every waiter on release.
  Future<> ServeWaitingCopies() {
    for (;;) {
      co_await local_room_.Wait();
      co_await waiting_copies_.AdmitAvailable(
          [this](const StagingCopyTask& task) { return TryAllocate(task.entry_index, 0, rank_); },
          [this](const StagingCopyTask& task) { SubmitCopy(task); });
    }
  }

  Future<> ServeWaitingOffers() {
    for (;;) {
      co_await peer_room_.Wait();
      co_await offer_admissions_.AdmitAvailable([this](std::size_t entry_index, int ring_phase, int origin_rank) {
        return TryAllocate(entry_index, ring_phase, origin_rank);
      });
    }
  }

  Future<> Receive(int sender_rank, TransferOffer offer) {
    const std::int64_t started_ns = MonotonicNanoseconds();
    stats_.offers_received << 1;
    const auto entry_index = static_cast<std::size_t>(offer.entry_index);
    const int ring_phase = static_cast<int>(offer.ring_phase);
    const int origin_rank = static_cast<int>(offer.origin_rank);
    if (!co_await TryAllocate(entry_index, ring_phase, origin_rank)) {
      const std::int64_t waiting_ns = MonotonicNanoseconds();
      stats_.waiting_offers.Add(1, waiting_ns);
      co_await offer_admissions_.Wait(entries_[entry_index].size, entry_index, ring_phase, origin_rank);
      stats_.waiting_offers.Add(-1, MonotonicNanoseconds());
      stats_.offer_wait.Record(MonotonicNanoseconds() - waiting_ns);
    }
    const std::int64_t request_ns = MonotonicNanoseconds();
    const PutRequest::Reply put = co_await RequestPutIntoAllocation(sender_rank, entry_index);
    stats_.put_request.Record(MonotonicNanoseconds() - request_ns);
    co_await put_sequences_.CheckReply(sender_rank, offer.entry_index, put);
    co_await AwaitPutSignal(sender_rank, entry_index);
    co_await DeliverAndForward(entry_index);
    stats_.transfer_hop.Record(MonotonicNanoseconds() - started_ns);
    co_return OkStatus();
  }

  Future<PutRequest::Reply> RequestPutIntoAllocation(int sender_rank, std::size_t entry_index) {
    const auto destination_offset = static_cast<std::int64_t>(device_tensors_.At(entry_index).device_offset);
    return control_port_.Call(sender_rank, PutRequest{.entry_index = static_cast<std::int64_t>(entry_index),
                                                      .destination_offset = destination_offset});
  }

  Future<> AwaitPutSignal(int sender_rank, std::size_t entry_index) {
    return SubmitTransfer(loader_.wait_submissions_, TransferTask{.entry_index = entry_index,
                                                                  .peer_rank = sender_rank,
                                                                  .is_put = false,
                                                                  .operation_id = next_operation_id_++});
  }

  Future<PutRequest::Reply> Put(int caller_rank, PutRequest request) {
    const std::int64_t put_sequence = put_sequences_.NextPut(caller_rank);
    co_await SubmitTransfer(loader_.put_submissions_,
                            TransferTask{.entry_index = static_cast<std::size_t>(request.entry_index),
                                         .peer_rank = caller_rank,
                                         .is_put = true,
                                         .operation_id = next_operation_id_++,
                                         .destination_offset = static_cast<std::size_t>(request.destination_offset)});
    // Reply only after the put's CUDA event. An early peer wait can block a later put and deadlock the ring.
    co_return PutRequest::Reply{.entry_index = request.entry_index, .put_sequence = put_sequence};
  }

  Future<> SubmitTransfer(Channel<TransferTask>& submissions, TransferTask task) {
    const auto* tensor = device_tensors_.Find(task.entry_index);
    if (tensor == nullptr) {
      return Internal("Fail to find entry_index={} on this device, requested by rank={}", task.entry_index,
                      task.peer_rank);
    }
    task.device_offset = tensor->device_offset;
    task.submitted_ns = MonotonicNanoseconds();
    submissions.Push(task);
    return operation_waiters_.Wait(task.operation_id);
  }

  Result<bool> TryAllocate(std::size_t entry_index, int ring_phase, int origin_rank) {
    const std::size_t size = entries_[entry_index].size;
    Result<bool> allocated = device_tensors_.TryAllocate(entry_index, size, ring_phase, origin_rank);
    if (allocated.ok() && *allocated) {
      stats_.device_bytes.Add(static_cast<std::int64_t>(size), MonotonicNanoseconds());
    }
    return allocated;
  }

  void OnReclaimed(std::size_t entry_index) {
    stats_.device_bytes.Add(-static_cast<std::int64_t>(entries_[entry_index].size), MonotonicNanoseconds());
    // Serve peers first to prevent local reads from starving upstream ranks holding device memory.
    peer_room_.Broadcast();
    local_room_.Broadcast();
    if (delivered_tensor_count_ == expected_tensor_count_ && device_tensors_.Empty()) {
      loader_.device_tensors_drained_.Push({});
      abort_.Request(Status{StatusCode::kCancelled, "Device buffer has drained"});
    }
  }

  Status DeliverAndForward(std::size_t entry_index) {
    const auto& tensor = device_tensors_.At(entry_index);
    ++delivered_tensor_count_;
    if (!loader_.user_close_requested_) {
      stats_.delivered << static_cast<std::int64_t>(entries_[entry_index].size);
      loader_.ready_entries_.Push(ReadyEntry{.entry_index = entry_index,
                                             .data = loader_.DeviceBuffer() + tensor.device_offset,
                                             .size = entries_[entry_index].size});
    }
    const auto next = NextTransferHop(entry_index, entries_[entry_index].target_ranks, tensor.origin_rank,
                                      {.rank = rank_, .ring_phase = tensor.ring_phase});
    if (!next.ok()) {
      return next.status();
    }
    if (!next->has_value()) {
      return device_tensors_.FinishForwarding(entry_index);
    }
    const TransferHop& hop = **next;
    stats_.forwarded_tensors << 1;
    stats_.forwarded_bytes << static_cast<std::int64_t>(entries_[entry_index].size);
    return control_port_.Notify(hop.rank, TransferOffer{.entry_index = static_cast<std::int64_t>(entry_index),
                                                        .origin_rank = tensor.origin_rank,
                                                        .ring_phase = hop.ring_phase});
  }

  void SubmitCopy(StagingCopyTask copy_task) {
    copy_task.device_offset = device_tensors_.At(copy_task.entry_index).device_offset;
    copy_task.submitted_ns = MonotonicNanoseconds();
    loader_.copy_submissions_.Push(copy_task);
  }

  Loader& loader_;
  const std::vector<LoadEntry>& entries_{loader_.config_.entries};
  const int rank_{loader_.config_.rank};
  LoadStats& stats_{loader_.stats_};
  const std::size_t expected_tensor_count_;

  AbortSource abort_;
  const Reactor::Registration stop_poller_registration_{loader_.AbortWithPipeline(abort_)};
  // Poll completions first to free device memory before handling new requests.
  Receiver<StagingCopyTask> copy_completions_{loader_.copy_completions_, abort_};
  Receiver<TransferTask> transfer_completions_{loader_.transfer_completions_, abort_};
  Receiver<std::monostate> close_requests_{loader_.user_close_requests_, abort_};
  Receiver<std::size_t> user_releases_{loader_.user_releases_, abort_};
  Receiver<ControlFrame> control_frames_{loader_.coordinator_to_device_manager_control_, abort_};
  ControlPort control_port_{rank_, kDeviceManagerPort,
                            [this](ControlFrame frame) {
                              loader_.device_manager_to_coordinator_control_.Push(std::move(frame));
                              return OkStatus();
                            },
                            abort_};
  Receiver<StagingCopyTask> read_completions_{loader_.read_completions_, abort_};
  Condition peer_room_{&abort_};
  Condition local_room_{&abort_};

  DeviceTensors device_tensors_{loader_.config_.device_buffer_size, loader_.config_.aligned_maximum_tensor_size,
                                kTensorAlignment, [this](std::size_t entry_index) { OnReclaimed(entry_index); }};
  RoomQueue<StagingCopyTask> waiting_copies_;
  OfferAdmissions offer_admissions_{abort_};
  PutSequences put_sequences_{static_cast<std::size_t>(loader_.config_.world_size)};
  Waiters<std::int64_t> operation_waiters_{abort_};
  std::int64_t next_operation_id_{0};
  std::size_t delivered_tensor_count_{0};
};

Status Loader::RunDeviceManager() {
  const std::size_t expected_tensor_count = CountTargetedEntries(config_.entries, config_.rank);
  if (expected_tensor_count == 0) {
    device_tensors_drained_.Push({});
    return OkStatus();
  }
  Reactor reactor;
  DeviceManager manager{*this, expected_tensor_count};
  return reactor.Run(manager.Run());
}

}  // namespace futuretensor
