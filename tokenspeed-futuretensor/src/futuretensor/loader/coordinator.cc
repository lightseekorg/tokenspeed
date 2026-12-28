// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <deque>
#include <memory>
#include <optional>
#include <utility>

#include "futuretensor/base/monotonic_clock.h"
#include "futuretensor/control/control_port.h"
#include "futuretensor/control/control_routing.h"
#include "futuretensor/control/tcp_transport.h"
#include "futuretensor/fiber/abort_source.h"
#include "futuretensor/fiber/condition.h"
#include "futuretensor/fiber/future.h"
#include "futuretensor/fiber/join.h"
#include "futuretensor/fiber/receiver.h"
#include "futuretensor/loader/loader.h"
#include "futuretensor/loader/read_assigner.h"

namespace futuretensor {

class Loader::Coordinator {
 public:
  explicit Coordinator(Loader& loader) : loader_{loader} {
    if (rank_ == kRootRank) {
      TakeRootRoles();
    }
  }

  Future<> Run() {
    const bool has_peers = loader_.config_.world_size > 1;
    Future<> transport_ended = has_peers ? RunTransport() : Future<>{OkStatus()};
    Status ended = co_await RunFibers(abort_, DeliverFramesForThisRank(), RouteFramesOf(device_manager_frames_),
                                      RouteFramesOf(storage_io_frames_), ReportDrainedAndAwaitEveryRank())
                       .AsStatus();
    if (!every_rank_finished_ && !ended.ok() && ended.code() != StatusCode::kCancelled) {
      loader_.Fail(std::move(ended));
    }
    if (has_peers) {
      transport_.Submit(
          ControlFrame{.kind = loader_.outcome_.PipelineFailed() ? ControlKind::kFailed : ControlKind::kShutdown,
                       .source_rank = rank_});
    }
    loader_.loading_finished_ = true;
    co_await std::move(transport_ended);
    co_return OkStatus();
  }

 private:
  Future<> RunTransport() {
    const StatusOr<std::monostate> started = co_await transport_starts_.Pop().AsStatusOr();
    if (!started.ok()) {
      co_return OkStatus();
    }
    const ControlTransportStart& start = *loader_.control_transport_start_;
    const TcpTransport::Events events{
        .on_peer_failure =
            [this](int peer, Status failure) {
              if (!loader_.outcome_.PeerFailed(peer, std::move(failure))) {
                return false;
              }
              AbortCommunicator();
              return true;
            },
        .on_commit = [this] { loader_.outcome_.Commit(); },
        .on_failed = [this] { AbortCommunicator(); },
        .on_frame = [this](ControlFrame frame) { QueueForThisRank(std::move(frame)); },
    };
    const Status ended =
        co_await transport_.Run(start.listener_fd, start.session_token, start.endpoints, events, kRootRank).AsStatus();
    if (!ended.ok()) {
      loader_.Fail(Unavailable("Fail to run TCP control transport: {}", ended.message()));
      AbortCommunicator();
    }
    co_return OkStatus();
  }

  // Abort at most once. Joining the transfer thread first can hang inside NCCL.
  void AbortCommunicator() {
    if (std::exchange(communicator_abort_attempted_, true)) {
      return;
    }
    loader_.window_registration_ended_.WaitForNotification();
    if (Status aborted = loader_.control_transport_start_->abort_communicator(); aborted.ok()) {
      loader_.communicator_aborted_ = true;
    } else {
      loader_.Fail(std::move(aborted));
    }
  }

  Future<> RouteFramesOf(Receiver<ControlFrame>& local_thread_frames) {
    for (;;) {
      Route(co_await local_thread_frames.Pop());
    }
  }

  void Route(ControlFrame frame) {
    const int destination_rank = static_cast<int>(frame.destination_rank);
    if (destination_rank == rank_) {
      QueueForThisRank(std::move(frame));
    } else {
      transport_.Submit(std::move(frame));
    }
  }

  void QueueForThisRank(ControlFrame frame) {
    frames_for_this_rank_.push_back(std::move(frame));
    frame_for_this_rank_queued_.Broadcast();
  }

  Future<> DeliverFramesForThisRank() {
    for (;;) {
      while (frames_for_this_rank_.empty()) {
        co_await frame_for_this_rank_queued_.Wait();
      }
      if (abort_.Requested()) {
        co_return abort_.Reason();
      }
      ControlFrame frame = std::move(frames_for_this_rank_.front());
      frames_for_this_rank_.pop_front();
      co_await DeliverToPort(std::move(frame));
    }
  }

  Status DeliverToPort(ControlFrame frame) {
    switch (RecipientPort(frame)) {
      case kCoordinatorPort:
        return control_port_.Deliver(std::move(frame));
      case kDeviceManagerPort:
        loader_.coordinator_to_device_manager_control_.Push(std::move(frame));
        return OkStatus();
      case kStorageIoPort:
        loader_.coordinator_to_storage_io_control_.Push(std::move(frame));
        return OkStatus();
      default:
        return Internal("No port for control frame kind={} from rank={}", std::to_underlying(frame.kind),
                        frame.source_rank);
    }
  }

  void TakeRootRoles() {
    root_read_assigner_ =
        std::make_unique<ReadAssigner>(loader_.config_.entries, static_cast<std::size_t>(loader_.config_.world_size));
    control_port_.Handle<ClaimRequest>(
        [this](int caller_rank, ClaimRequest request) { return AnswerClaim(caller_rank, request); });
    control_port_.Handle<RankDrained>([this](int, RankDrained) { return ReplyOnceEveryRankDrained(); });
  }

  Future<ClaimRequest::Reply> AnswerClaim(int caller_rank, ClaimRequest request) {
    return root_read_assigner_->ClaimBatch(caller_rank, request.free_staging_bytes,
                                           loader_.config_.staging_buffer_size);
  }

  // The reply signals commit. A failed root leaves callers waiting for abort.
  Future<RankDrained::Reply> ReplyOnceEveryRankDrained() {
    if (++root_drained_rank_count_ == loader_.config_.world_size && loader_.outcome_.Commit()) {
      root_every_rank_drained_.Broadcast();
    }
    while (!loader_.outcome_.Committed()) {
      co_await root_every_rank_drained_.Wait();
    }
    co_return RankDrained::Reply{};
  }

  Future<> ReportDrainedAndAwaitEveryRank() {
    co_await storage_io_drained_.Pop();
    co_await device_tensors_drained_.Pop();
    // Flush device manager frames before the drain report can trigger a global commit.
    while (std::optional<ControlFrame> frame = device_manager_frames_.TryPop()) {
      Route(std::move(*frame));
    }
    co_await loader_.outcome_.Vote();
    const std::int64_t drained_ns = MonotonicNanoseconds();
    co_await control_port_.Call(kRootRank, RankDrained{});
    loader_.stats_.drain.Record(MonotonicNanoseconds() - drained_ns);
    every_rank_finished_ = true;
    abort_.Request(Status{StatusCode::kCancelled, "Every rank has finished"});
    co_return OkStatus();
  }

  Loader& loader_;
  const int rank_{loader_.config_.rank};

  AbortSource abort_;
  const Reactor::Registration stop_poller_registration_{loader_.AbortWithPipeline(abort_)};
  Receiver<ControlFrame> device_manager_frames_{loader_.device_manager_to_coordinator_control_, abort_};
  Receiver<ControlFrame> storage_io_frames_{loader_.storage_io_to_coordinator_control_, abort_};
  std::deque<ControlFrame> frames_for_this_rank_;
  Condition frame_for_this_rank_queued_{&abort_};
  ControlPort control_port_{rank_, kCoordinatorPort,
                            [this](ControlFrame frame) {
                              Route(std::move(frame));
                              return OkStatus();
                            },
                            abort_};
  std::unique_ptr<ReadAssigner> root_read_assigner_;
  int root_drained_rank_count_{0};
  Condition root_every_rank_drained_{&abort_};
  Receiver<std::monostate> storage_io_drained_{loader_.storage_io_drained_, abort_};
  Receiver<std::monostate> device_tensors_drained_{loader_.device_tensors_drained_, abort_};
  bool every_rank_finished_{false};

  // Only a cancelled open ends the wait for transport startup.
  AbortSource open_cancelled_;
  const Reactor::Registration open_cancelled_poller_registration_{Reactor::Local().RegisterPoller([this] {
    if (loader_.worker_stop_requested_ && !open_cancelled_.Requested()) {
      open_cancelled_.Request(Status{StatusCode::kCancelled, "Open is cancelled"});
    }
    return false;
  })};
  Receiver<std::monostate> transport_starts_{loader_.control_transport_starts_, open_cancelled_};
  // Claim batches are the only frame tails. Each claimed tensor costs at least one staging page.
  TcpTransport transport_{rank_,
                          std::min(loader_.config_.entries.size(), loader_.config_.staging_buffer_size / PageSize()),
                          loader_.stats_.control};
  bool communicator_abort_attempted_{false};
};

Status Loader::RunCoordinator() {
  Reactor reactor;
  Coordinator coordinator{*this};
  return reactor.Run(coordinator.Run());
}

}  // namespace futuretensor
