// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <absl/synchronization/notification.h>
#include <absl/time/time.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

#include "futuretensor/base/stats.h"
#include "futuretensor/base/status.h"
#include "futuretensor/control/control_protocol.h"
#include "futuretensor/control/tcp_socket.h"
#include "futuretensor/fiber/abort_source.h"
#include "futuretensor/fiber/channel.h"
#include "futuretensor/fiber/reactor.h"
#include "futuretensor/gpu/cuda.h"
#include "futuretensor/gpu/nccl.h"
#include "futuretensor/io/io_backend.h"
#include "futuretensor/io/io_types.h"
#include "futuretensor/io/mooncake_backend.h"
#include "futuretensor/loader/load_entry.h"
#include "futuretensor/loader/load_outcome.h"
#include "futuretensor/loader/load_stats.h"
#include "futuretensor/loader/staging_copy_task.h"

namespace futuretensor {

// Align device offsets for every supported tensor element type.
inline constexpr std::size_t kTensorAlignment = 16;

// A registered NCCL buffer reusable on the same communicator.
struct TransferWindow {
  void* buffer{nullptr};
  std::size_t size{0};
  nccl::Window window{nullptr};
  nccl::Communicator communicator{nullptr};
};

// All ranks must release their windows at the same point.
Result<> ReleaseTransferWindow(TransferWindow& window);

struct LoaderConfig {
  std::vector<std::string> filenames{};
  int device{0};
  int rank{0};
  int world_size{1};
  // Borrowed until Close(). Null for a single rank.
  nccl::Communicator communicator{nullptr};
  std::size_t staging_buffer_size{0};
  std::size_t device_buffer_size{0};
  std::size_t aligned_maximum_tensor_size{0};
  std::size_t chunk_size{0};
  std::size_t io_depth{0};
  Backend backend{Backend::kUring};
  std::vector<LoadEntry> entries{};
  // Every rank must adopt a window of device_buffer_size or all must start fresh.
  std::optional<TransferWindow> adopted_window{};
  bool keep_window{false};
  MooncakeReader mooncake_reader{};
};

struct ReadyEntry {
  std::size_t entry_index{0};
  void* data{nullptr};
  std::size_t size{0};
};

struct TransferTask {
  std::size_t entry_index{0};
  std::size_t device_offset{0};
  int peer_rank{0};
  bool is_put{false};
  std::int64_t operation_id{0};
  // Offset in the peer's window for a put.
  std::size_t destination_offset{0};
  std::int64_t submitted_ns{0};
};

// Workers communicate through single-producer, single-consumer channels. The first failure wins.
class Loader {
 public:
  static Result<std::unique_ptr<Loader>> Create(LoaderConfig config);
  Loader(const Loader&) = delete;
  Loader& operator=(const Loader&) = delete;
  ~Loader();

  // Call on every rank after all opens succeed. This hands the communicator to the transfer worker.
  void StartTransfers() { transfers_started_ = true; }
  Result<> CancelOpen();

  // An empty result lets the caller check signals after kNextPatience. kOutOfRange ends iteration.
  Result<std::optional<ReadyEntry>> Next();
  std::optional<ReadyEntry> TryNextReady();
  // Interrupt cancels a distributed load so peers can exit without draining. Close stops a single rank.
  void Interrupt();
  void Release(std::size_t entry_index);
  void RequestClose() {
    if (!user_close_requested_.exchange(true)) {
      user_close_requests_.Push({});
    }
  }
  // Idempotent. Distributed loads wait for all ranks to finish.
  Result<> Close();
  // Waits up to kNextPatience for every rank's load to end.
  bool AwaitEveryRank();

  // Keep listener_fd open until Close() returns. The coordinator may call abort_communicator once on failure.
  Result<> StartControlTransport(int listener_fd, std::int64_t session_token, std::vector<TcpEndpoint> endpoints,
                                 std::function<Status()> abort_communicator);

  std::optional<TransferWindow> TakeKeptWindow() { return std::exchange(kept_window_, std::nullopt); }

  void Fail(Status failure) { outcome_.Fail(std::move(failure)); }

  LoadSummary Summary() const { return stats_.Summary(); }
  int Device() const { return config_.device; }

 private:
  // Two slots per stream let the worker queue the next operation while one is in flight.
  static constexpr std::size_t kCopyDepth = 2;
  static constexpr std::int64_t kTransferDepth = 2;
  // Return periodically for Python signal checks. Sample the clock sparsely to keep short waits cheap.
  static constexpr absl::Duration kNextPatience = absl::Milliseconds(100);
  static constexpr std::uint32_t kNextPollsPerClockRead = 256;

  using WorkerBody = Status (Loader::*)();

  explicit Loader(LoaderConfig config) : config_{std::move(config)} {}

  char* DeviceBuffer() const { return static_cast<char*>(device_buffer_); }

  void CountTakenEntry() {
    taken_tensor_count_.store(taken_tensor_count_.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
  }

  Result<> Open();
  Result<> OpenFiles();
  Result<> UseFileMappings();
  Result<> InitDeviceBuffer();
  Result<> DestroyBuffers();
  Result<> DestroyDeviceBuffer();
  void ReleaseHostRmaState();
  void StartHostWorkers();
  void StartCudaWorkers();
  void JoinWorkers();
  std::jthread StartWorker(WorkerBody body, bool uses_cuda);
  Result<> RunWorker(WorkerBody body, bool uses_cuda);
  Reactor::Registration AbortWithPipeline(AbortSource& abort);

  Status RunCoordinator();
  class Coordinator;
  Status RunStorageIo();
  Status RunDeviceManager();
  class DeviceManager;
  Status RunStagingCopy();
  Status RunTransfer();
  Result<> RegisterTransferWindow();

  LoaderConfig config_;
  // All ranks agree on targets. A sole target always reads its own data.
  const bool needs_transfers_{
      config_.world_size > 1 &&
      std::ranges::any_of(config_.entries, [](const LoadEntry& entry) { return entry.target_ranks.size() > 1; })};
  LoadStats stats_;
  IoContext io_context_{.read_retries = stats_.read_retries};
  std::unique_ptr<IoBackend> io_backend_;
  // Indexed by file, with null for empty files. Empty when all copies use staging.
  std::vector<const char*> file_mappings_;
  unsigned mapping_register_flags_{0};
  std::vector<char*> pinned_mapping_segments_;
  std::size_t mapping_pin_limit_{0};

  nccl::Window transfer_window_{nullptr};
  cuda::Stream window_setup_stream_;
  cuda::Event window_setup_done_;
  void* device_buffer_{nullptr};
  bool device_buffer_from_nccl_{false};
  bool host_rma_load_acquired_{false};
  std::optional<TransferWindow> kept_window_;
  bool reads_drained_{true};
  bool staging_drained_{true};
  bool closed_{false};

  std::atomic<bool> user_close_requested_{false};
  LoadOutcome outcome_{config_.rank};
  std::atomic<bool> transfers_started_{false};
  std::atomic<bool> loading_finished_{false};
  std::atomic<bool> worker_stop_requested_{false};
  // Pinning failure sends subsequent reads through staging.
  std::atomic<bool> mapping_pin_failed_{false};
  std::atomic<std::size_t> taken_tensor_count_{0};
  // Account for a single wait across repeated Next() timeouts.
  std::int64_t next_called_ns_{0};
  std::int64_t next_returned_ns_{0};

  struct ControlTransportStart {
    int listener_fd;
    std::int64_t session_token;
    std::vector<TcpEndpoint> endpoints;
    std::function<Status()> abort_communicator;
  };
  // Publish before signaling control_transport_starts_.
  std::optional<ControlTransportStart> control_transport_start_;
  Channel<std::monostate> control_transport_starts_;
  // Read only after joining the coordinator.
  bool communicator_aborted_{false};
  absl::Notification coordinator_ended_;
  // Abort must wait until this rank leaves registration or a cancelled open rules it out.
  absl::Notification window_registration_ended_;
  Channel<ControlFrame> device_manager_to_coordinator_control_;
  Channel<ControlFrame> coordinator_to_device_manager_control_;
  Channel<ControlFrame> storage_io_to_coordinator_control_;
  Channel<ControlFrame> coordinator_to_storage_io_control_;
  Channel<std::size_t> registration_requests_;
  Channel<std::size_t> staging_releases_;
  Channel<std::size_t> user_releases_;
  Channel<std::monostate> user_close_requests_;
  Channel<std::monostate> storage_io_drained_;
  Channel<std::monostate> device_tensors_drained_;
  Channel<StagingCopyTask> read_completions_;
  Channel<StagingCopyTask> copy_submissions_;
  Channel<StagingCopyTask> copy_completions_;
  Channel<TransferTask> put_submissions_;
  Channel<TransferTask> wait_submissions_;
  Channel<TransferTask> transfer_completions_;
  Channel<ReadyEntry> ready_entries_;

  // Declare threads last so they join before shared state is destroyed.
  std::jthread coordinator_thread_;
  std::jthread storage_io_thread_;
  std::jthread device_manager_thread_;
  std::jthread staging_copy_thread_;
  std::jthread transfer_thread_;
};

Result<> ReleaseProcessResources();

}  // namespace futuretensor
