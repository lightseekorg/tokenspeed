// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include <functional>
#include <optional>
#include <utility>
#include <vector>

#include "futuretensor/base/monotonic_clock.h"
#include "futuretensor/control/control_port.h"
#include "futuretensor/control/control_routing.h"
#include "futuretensor/fiber/abort_source.h"
#include "futuretensor/fiber/condition.h"
#include "futuretensor/fiber/join.h"
#include "futuretensor/fiber/receiver.h"
#include "futuretensor/loader/loader.h"
#include "futuretensor/loader/read_scheduler.h"
#include "futuretensor/loader/read_slot_stats.h"

namespace futuretensor {

Status Loader::RunStorageIo() {
  IoContext& context = io_context_;

  Reactor reactor;
  AbortSource abort;
  const Reactor::Registration stop_poller_registration = AbortWithPipeline(abort);

  ReadScheduler scheduler{config_.entries, context.files, config_.staging_buffer_size, config_.chunk_size,
                          context.read_requests.size()};
  Condition scheduler_changed{&abort};
  std::size_t pinned_staging_limit = 0;
  ReadSlotStats slots{stats_, context.read_requests.size()};

  Receiver<ControlFrame> control_frames{coordinator_to_storage_io_control_, abort};
  ControlPort control_port{config_.rank, kStorageIoPort,
                           [this](ControlFrame frame) {
                             storage_io_to_coordinator_control_.Push(std::move(frame));
                             return OkStatus();
                           },
                           abort};
  Receiver<std::size_t> releases{staging_releases_, abort};

  const auto record_staging_bytes = [&] {
    const std::int64_t change = static_cast<std::int64_t>(scheduler.ReservedBytes()) - stats_.staging_bytes.InUse();
    if (change != 0) {
      stats_.staging_bytes.Add(change, MonotonicNanoseconds());
    }
  };

  // May run inside ReadChunk(), and may resume the reading fiber.
  const auto on_read_ended = [&](int slot_id, Status ended) {
    const auto slot = static_cast<std::size_t>(slot_id);
    slots.Finish(slot, ended.ok(), context.read_requests[slot].readable_size, MonotonicNanoseconds());
    if (const std::optional<StagingCopyTask> staged = scheduler.FinishRead(slot_id, ended.ok())) {
      read_completions_.Push(*staged);
    }
    if (!ended.ok() && ended.code() != StatusCode::kCancelled) {
      abort.Request(std::move(ended));
    }
    scheduler_changed.Broadcast();
  };

  const auto claim_batches = [&]() -> Future<> {
    while (!scheduler.ClaimsExhausted()) {
      const std::int64_t claimed = MonotonicNanoseconds();
      std::vector<std::int64_t> batch =
          co_await control_port.Call(kRootRank, ClaimRequest{static_cast<std::int64_t>(scheduler.FreeStagingBytes())});
      stats_.claim.Record(MonotonicNanoseconds() - claimed);
      co_await scheduler.AddClaims(std::move(batch));
      scheduler_changed.Broadcast();
      while (scheduler.HasUnreservedClaim()) {
        co_await scheduler_changed.Wait();
      }
    }
    co_return OkStatus();
  };

  const auto read_claims = [&]() -> Future<> {
    for (;;) {
      if (abort.Requested()) {
        co_return abort.Reason();
      }
      const ReadScheduler::Step step = scheduler.Next(!file_mappings_.empty() && !mapping_pin_failed_);
      if (step.reserved) {
        record_staging_bytes();
        if (scheduler.StagingEnd() > pinned_staging_limit) {
          pinned_staging_limit = scheduler.StagingEnd();
          registration_requests_.Push(pinned_staging_limit);
        }
        for (const StagingCopyTask& ready : step.ready) {
          read_completions_.Push(ready);
        }
        scheduler_changed.Broadcast();
      }
      if (step.read) {
        const auto slot = static_cast<std::size_t>(step.read->slot_id);
        context.read_requests[slot] = step.read->request;
        slots.Submit(slot, MonotonicNanoseconds());
        io_backend_->ReadChunk(step.read->slot_id);
        // Poll completions between potentially blocking submissions.
        co_await reactor.Yield();
      } else if (!step.reserved) {
        if (scheduler.AllSubmitted()) {
          co_return OkStatus();
        }
        co_await scheduler_changed.Wait();
      }
      // Recheck after a reservation. Broadcast may already have resumed a fiber that freed space.
    }
  };

  const auto serve_releases = [&]() -> Future<> {
    while (!scheduler.ClaimsExhausted() || scheduler.HoldsTensors()) {
      if (!scheduler.HoldsTensors()) {
        co_await scheduler_changed.Wait();
        continue;
      }
      scheduler.Release(co_await releases.Pop());
      record_staging_bytes();
      scheduler_changed.Broadcast();
    }
    co_return OkStatus();
  };

  io_backend_->Attach(std::cref(on_read_ended));
  Detach(abort, control_port.Serve(control_frames));
  const Status ended = reactor.Run(RunFibers(abort, claim_batches(), read_claims(), serve_releases()));
  if (ended.ok()) {
    storage_io_drained_.Push({});
  }
  abort.Request(Status{StatusCode::kCancelled, "Storage IO has ended"});
  // Drain accepted reads before releasing staging. Cancellation callbacks still need the scheduler.
  const Status aborted = io_backend_->Abort();
  reads_drained_ = aborted.ok();
  return !aborted.ok() && (ended.ok() || ended.code() == StatusCode::kCancelled) ? aborted : ended;
}

}  // namespace futuretensor
