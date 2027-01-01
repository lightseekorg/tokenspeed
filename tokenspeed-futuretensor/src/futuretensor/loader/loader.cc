// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/loader/loader.h"

#include <fmt/format.h>

#include <algorithm>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "futuretensor/base/monotonic_clock.h"
#include "futuretensor/fiber/future.h"
#include "futuretensor/gpu/cuda.h"
#include "futuretensor/loader/device_affinity.h"
#include "futuretensor/loader/load_entry.h"
#include "futuretensor/loader/mapping_registration.h"

namespace futuretensor {

Result<std::unique_ptr<Loader>> Loader::Create(LoaderConfig config) {
  std::unique_ptr<Loader> loader{new Loader{std::move(config)}};
  if (Status opened = loader->Open(); !opened.ok()) {
    loader->worker_stop_requested_ = true;
    return opened;
  }
  return loader;
}

Result<> Loader::Open() {
  stats_.created_ns = MonotonicNanoseconds();
  co_await cuda::Init();
  if (config_.world_size > 1 && (config_.communicator == nullptr || !nccl::Init().ok())) {
    co_return InvalidArgument("Distributed loading requires NCCL or RCCL and a valid communicator");
  }
  if (config_.world_size > 1 && !nccl::GetApi().HasHostRma()) {
    co_return Unavailable("Distributed loading requires NCCL or RCCL 2.29 or newer (host RMA API)");
  }
  io_context_.read_requests.resize(config_.io_depth);
  std::ranges::transform(config_.filenames, std::back_inserter(io_context_.files),
                         [](const std::string& name) { return SourceFile{.filename = name}; });
  io_context_.mooncake_reader = std::move(config_.mooncake_reader);
  io_backend_ = MakeIoBackend(config_.backend, io_context_);
  const std::int64_t files_opening = MonotonicNanoseconds();
  co_await OpenFiles();
  const std::int64_t staging_allocating = MonotonicNanoseconds();
  stats_.open_files_ns = staging_allocating - files_opening;
  io_context_.staging_buffer = co_await HostStagingBuffer::Allocate(config_.staging_buffer_size);
  stats_.allocate_staging_ns = MonotonicNanoseconds() - staging_allocating;
  co_await UseFileMappings();
  const ScopedDeviceAffinity near_device{config_.device};
  // Overlap reads into staging with device allocation.
  StartHostWorkers();
  const std::int64_t device_allocating = MonotonicNanoseconds();
  co_await InitDeviceBuffer();
  StartCudaWorkers();
  const std::int64_t opened = MonotonicNanoseconds();
  stats_.allocate_device_ns = opened - device_allocating;
  stats_.open_ns = opened - stats_.created_ns;
  co_return OkStatus();
}

Loader::~Loader() { static_cast<void>(Close()); }

Result<> Loader::OpenFiles() {
  co_await io_backend_->OpenFiles();
  const auto invalid = std::ranges::find_if(config_.entries, [this](const LoadEntry& entry) {
    const std::size_t file_size = io_context_.files[entry.file_index].size;
    return entry.file_offset > file_size || entry.size > file_size - entry.file_offset;
  });
  if (invalid != config_.entries.end()) {
    const SourceFile& file = io_context_.files[invalid->file_index];
    co_return Unavailable("Tensor at offset={} with size={} extends beyond the end of '{}', file_size={}",
                          invalid->file_offset, invalid->size, file.filename, file.size);
  }
  co_return OkStatus();
}

// Direct copies from RAM-backed files avoid staging. On multiple ranks, registration can dominate instead.
Result<> Loader::UseFileMappings() {
  if (config_.world_size > 1) {
    co_return OkStatus();
  }
  std::vector<const char*> mappings = io_backend_->InMemoryMappings();
  const auto mapping = std::ranges::find_if(mappings, [](const char* data) { return data != nullptr; });
  if (mapping == mappings.end()) {
    co_return OkStatus();
  }
  const auto flags = co_await ProbeMappingRegistration(cuda::GetApi(), *mapping);
  if (flags) {
    file_mappings_ = std::move(mappings);
    mapping_register_flags_ = *flags;
    // Leave room for all in-flight copies and the next one.
    mapping_pin_limit_ =
        std::max(config_.staging_buffer_size, (kCopyDepth + 1) * HostStagingBuffer::kRegistrationSegmentSize);
  }
  co_return OkStatus();
}

// Failed releases retain ownership for a later Close retry.
Result<> Loader::DestroyBuffers() {
  if (!reads_drained_ || !staging_drained_) {
    // Closing the ring need not finish accepted reads. Keep staging alive if either side may still use it.
    io_context_.staging_buffer.Abandon();
  }
  if (!staging_drained_) {
    // Even stream synchronization failed. Keep the device buffer and all possible copy sources alive.
    if (!file_mappings_.empty()) {
      io_backend_->AbandonMappings();
    }
    co_return OkStatus();
  }
  // Concurrent staging unpins slow down ncclMemFree.
  co_await DestroyDeviceBuffer();
  if (io_context_.staging_buffer) {
    if (outcome_.PipelineFailed()) {
      // Release synchronously to surface CUDA errors to the caller.
      co_await io_context_.staging_buffer.Release();
    } else {
      HostStagingBuffer::ReleaseInBackground(std::move(io_context_.staging_buffer), config_.device);
    }
  }
  UnpinMappingsInBackground(std::move(pinned_mapping_segments_), config_.device);
  co_return OkStatus();
}

Result<> Loader::CancelOpen() {
  worker_stop_requested_ = true;
  return Close();
}

std::optional<ReadyEntry> Loader::TryNextReady() {
  if (outcome_.PipelineFailed() || user_close_requested_) {
    return std::nullopt;
  }
  auto entry = ready_entries_.TryPop();
  if (entry) {
    CountTakenEntry();
  }
  return entry;
}

Result<std::optional<ReadyEntry>> Loader::Next() {
  std::int64_t now_ns = 0;
  if (next_called_ns_ == 0) {
    now_ns = next_called_ns_ = MonotonicNanoseconds();
    if (next_returned_ns_ != 0) {
      stats_.consumer_hold.Record(now_ns - next_returned_ns_);
    }
  }
  absl::Duration waiting_since;
  for (std::uint32_t empty_polls = 1;; ++empty_polls) {
    if (outcome_.PipelineFailed()) {
      return outcome_.CheckError();
    }
    if (std::optional<ReadyEntry> entry = ready_entries_.TryPop()) {
      CountTakenEntry();
      if (empty_polls > 1 || now_ns == 0) {
        now_ns = MonotonicNanoseconds();
      }
      stats_.next_wait.Record(now_ns - next_called_ns_);
      next_returned_ns_ = now_ns;
      next_called_ns_ = 0;
      return entry;
    }
    if (loading_finished_ || user_close_requested_) {
      return Status{StatusCode::kOutOfRange, "No more tensors"};
    }
    if (empty_polls % kNextPollsPerClockRead == 0) {
      const absl::Duration now = MonotonicNow();
      if (empty_polls == kNextPollsPerClockRead) {
        waiting_since = now;
      } else if (now - waiting_since >= kNextPatience) {
        return std::nullopt;
      }
    }
    std::this_thread::yield();
  }
}

void Loader::Interrupt() {
  if (config_.world_size > 1) {
    Fail(Status{StatusCode::kCancelled, "Load was interrupted"});
  }
}

void Loader::Release(std::size_t entry_index) { user_releases_.Push(entry_index); }

Result<> Loader::StartControlTransport(int listener_fd, std::int64_t session_token, std::vector<TcpEndpoint> endpoints,
                                       std::function<Status()> abort_communicator) {
  if (std::cmp_not_equal(endpoints.size(), config_.world_size)) {
    return InvalidArgument("Invalid endpoint_count={}, expected world_size={}", endpoints.size(), config_.world_size);
  }
  if (config_.world_size == 1 || control_transport_start_) {
    return FailedPrecondition("Control transport requires multiple ranks and can start only once");
  }
  control_transport_start_.emplace(listener_fd, session_token, std::move(endpoints), std::move(abort_communicator));
  control_transport_starts_.Push({});
  return OkStatus();
}

bool Loader::AwaitEveryRank() {
  return config_.world_size == 1 || coordinator_ended_.WaitForNotificationWithTimeout(kNextPatience);
}

void Loader::ReleaseHostRmaState() {
  if (!host_rma_load_acquired_) {
    return;
  }
  host_rma_load_acquired_ = false;
  if (nccl::GetApi().release_host_rma_state != nullptr) {
    nccl::GetApi().release_host_rma_state();
  }
}

Result<> Loader::Close() {
  RequestClose();
  if (!closed_) {
    // Only a single rank can stop early without depriving peers of their tensors.
    if (config_.world_size == 1 &&
        taken_tensor_count_.load(std::memory_order_relaxed) != CountTargetedEntries(config_.entries, 0)) {
      worker_stop_requested_ = true;
    }
    const std::int64_t closing = MonotonicNanoseconds();
    JoinWorkers();
    const std::int64_t joined = MonotonicNanoseconds();
    stats_.join_ns = joined - closing;
    // A successful abort removes the NCCL registration. ACLSHMEM has no communicator abort, so peers may
    // still write into the window and the buffer must stay alive.
    if (communicator_aborted_ && nccl::GetApi().abort_revokes_inflight_puts) {
      transfer_window_ = nullptr;
    }
    if (outcome_.PipelineFailed() && config_.world_size > 1 && nccl::GetApi().poison_host_rma != nullptr) {
      nccl::GetApi().poison_host_rma();
    }
    const Status released_buffers = DestroyBuffers();
    ReleaseHostRmaState();
    if (!released_buffers.ok()) {
      // Report cleanup failures even during cancellation.
      const Status failure = outcome_.CheckError();
      if (failure.ok() || failure.code() == StatusCode::kCancelled) {
        co_return released_buffers;
      }
      co_return Status{failure.code(),
                       fmt::format("{} (Fail to release buffers: {})", failure.message(), released_buffers.message())};
    }
    stats_.destroy_buffers_ns = MonotonicNanoseconds() - joined;
    if (io_backend_) {
      io_backend_->CloseFiles();
    }
    closed_ = true;
    const std::int64_t closed = MonotonicNanoseconds();
    stats_.close_ns = closed - closing;
    stats_.lifetime_ns = closed - stats_.created_ns;
  }
  co_return outcome_.CheckError();
}

Result<> ReleaseProcessResources() {
  // Join unpinning workers before unmapping their files.
  Status released = HostStagingBuffer::JoinBackgroundReleases();
  UnmapDeferredMappings();
  return released;
}

}  // namespace futuretensor
