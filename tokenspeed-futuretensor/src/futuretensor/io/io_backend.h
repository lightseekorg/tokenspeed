// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <babylon/concurrent/counter.h>

#include <concepts>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "futuretensor/base/status.h"
#include "futuretensor/fiber/reactor.h"
#include "futuretensor/io/host_staging_buffer.h"
#include "futuretensor/io/io_types.h"
#include "futuretensor/io/mmap_backend.h"
#include "futuretensor/io/mooncake_backend.h"
#include "futuretensor/io/uring_backend.h"

namespace futuretensor {

// Success means all readable bytes are staged. The callback can immediately reuse the slot.
using ReadEndedCallback = std::move_only_function<void(int slot_id, Status ended)>;

// Only the IO thread recycles slots. Staging must outlive all reads and copies.
struct IoContext {
  std::vector<SourceFile> files{};
  std::vector<ReadRequest> read_requests{};
  HostStagingBuffer staging_buffer{};
  ReadEndedCallback on_read_ended{};
  babylon::ConcurrentAdder& read_retries;
  MooncakeReader mooncake_reader{};
};

Result<> OpenFilesWithFlags(IoContext& context, int flags);

template <typename T>
concept IoBackendLike = std::constructible_from<T, IoContext&> && requires(T backend, int slot_id) {
  // CloseFiles() handles partial opens.
  { backend.OpenFiles() } -> std::same_as<Result<>>;
  { backend.CloseFiles() } -> std::same_as<void>;
  { backend.Start() } -> std::same_as<void>;
  { backend.Stop() } -> std::same_as<void>;
  // ReadChunk() may complete inline.
  { backend.ReadChunk(slot_id) } -> std::same_as<void>;
  // Never blocks.
  { backend.Poll() } -> std::same_as<bool>;
  { backend.AbandonReads() } -> std::same_as<Result<>>;
};
static_assert(IoBackendLike<UringBackend> && IoBackendLike<MmapBackend>);

// The IO thread calls Attach(), ReadChunk() and Abort(). The loader makes other calls while that thread
// is stopped. Direct callbacks avoid allocating a future per chunk.
class IoBackend {
 public:
  template <IoBackendLike T>
  IoBackend(std::in_place_type_t<T> type, IoContext& context) : context_{context}, backend_{type, context} {}
  IoBackend(const IoBackend&) = delete;
  IoBackend& operator=(const IoBackend&) = delete;

  Result<> OpenFiles() {
    return std::visit([](auto& backend) { return backend.OpenFiles(); }, backend_);
  }
  void CloseFiles() {
    std::visit([](auto& backend) { backend.CloseFiles(); }, backend_);
  }
  // One pointer per file, null for empty files. Returns an empty vector unless all files map from tmpfs or ramfs.
  std::vector<const char*> InMemoryMappings() const {
    const MmapBackend* mmap_backend = std::get_if<MmapBackend>(&backend_);
    return mmap_backend != nullptr ? mmap_backend->InMemoryMappings() : std::vector<const char*>{};
  }
  // Keep mappings alive past CloseFiles() when the device may still be reading from them.
  void AbandonMappings() {
    if (MmapBackend* mmap_backend = std::get_if<MmapBackend>(&backend_)) {
      mmap_backend->AbandonMappings();
    }
  }
  void Start() {
    std::visit([](auto& backend) { backend.Start(); }, backend_);
  }
  void Stop() {
    std::visit([](auto& backend) { backend.Stop(); }, backend_);
  }

  void Attach(ReadEndedCallback on_read_ended) {
    context_.on_read_ended = std::move(on_read_ended);
    poller_registration_ = Reactor::Local().RegisterPoller(
        [this] { return std::visit([](auto& backend) { return backend.Poll(); }, backend_); });
  }

  void ReadChunk(int slot_id) {
    std::visit([slot_id](auto& backend) { backend.ReadChunk(slot_id); }, backend_);
  }

  // Drain accepted reads and cancel outstanding slots while the reactor and callback are alive.
  // If draining fails, the kernel may still write to staging.
  Result<> Abort() {
    poller_registration_ = {};
    Status abandoned = std::visit([](auto& backend) { return backend.AbandonReads(); }, backend_);
    context_.on_read_ended = nullptr;
    return abandoned;
  }

 private:
  IoContext& context_;
  std::variant<UringBackend, MmapBackend, MooncakeBackend> backend_;
  Reactor::Registration poller_registration_;
};

std::unique_ptr<IoBackend> MakeIoBackend(Backend backend, IoContext& context);

std::string UringUnavailableReason();

void UnmapDeferredMappings();

}  // namespace futuretensor
