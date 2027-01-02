// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/gpu/aclshmem.h"

#include <atomic>
#include <limits>
#include <vector>

#include "futuretensor/gpu/dynamic_library.h"

namespace futuretensor::aclshmem {
namespace {

constexpr int kSignalSet = 0;
constexpr int kCompareGreaterEqual = 3;

struct Api {
  int (*my_pe)() = nullptr;
  int (*n_pes)() = nullptr;
  void (*put)(void*, void*, std::size_t, int, cuda::StreamHandle) = nullptr;
  void (*signal)(std::int32_t*, std::int32_t, int, int, cuda::StreamHandle) = nullptr;
  void (*wait)(std::int32_t*, int, std::int32_t, cuda::StreamHandle) = nullptr;
};

Result<Api> Bind() {
  const auto library = dl::DynamicLibrary::FindLoaded("shmem");
  if (!library) {
    co_return Unavailable("ACLSHMEM (libshmem) is not loaded");
  }
  Api api;
  co_await library.Bind(api.my_pe, "aclshmem_my_pe");
  co_await library.Bind(api.n_pes, "aclshmem_n_pes");
  co_await library.Bind(api.put, "aclshmemx_putmem_on_stream");
  co_await library.Bind(api.signal, "aclshmemx_signal_op_on_stream");
  co_await library.Bind(api.wait, "aclshmemx_signal_wait_until_on_stream");
  co_return api;
}

// The device words and their host counts survive successful loads together. Only the transfer worker
// of the active load updates the counts. A failed load can leave a remote write in flight indefinitely.
struct State {
  Api api;
  Window window;
  int rank;
  std::vector<std::int32_t> sent;
  std::vector<std::int32_t> waited;
};

State state;
enum class Phase { kAvailable, kActive, kPoisoned };
std::atomic<Phase> phase{Phase::kAvailable};

Status CheckPeer(int peer) {
  if (peer < 0 || static_cast<std::size_t>(peer) >= state.sent.size()) {
    return InvalidArgument("Invalid ACLSHMEM peer={}", peer);
  }
  return OkStatus();
}

}  // namespace

Result<> Acquire(Window window, int rank, int world_size) {
  if (window.buffer == nullptr || window.signals == nullptr) {
    co_return InvalidArgument("Missing ACLSHMEM symmetric buffer or signal words");
  }
  static const StatusOr<Api> api{Bind()};
  if (!api.ok()) {
    co_return api.status();
  }
  if (rank < 0 || rank >= world_size || api->my_pe() != rank || api->n_pes() != world_size) {
    co_return InvalidArgument("ACLSHMEM PE does not match rank={} of {}", rank, world_size);
  }
  Phase expected = Phase::kAvailable;
  if (!phase.compare_exchange_strong(expected, Phase::kActive)) {
    if (expected == Phase::kPoisoned) {
      co_return FailedPrecondition("ACLSHMEM is unusable after an earlier failed or aborted load");
    }
    co_return FailedPrecondition("Another multi-rank NPU load with transfers is already active");
  }
  if (state.sent.empty()) {
    state.api = *api;
    state.rank = rank;
    state.window = window;
    state.sent.resize(world_size);
    state.waited.resize(world_size);
  }
  co_return OkStatus();
}

void Release(bool failed) { phase.store(failed ? Phase::kPoisoned : Phase::kAvailable); }

Status PutSignal(void* source, std::size_t bytes, int peer, std::size_t offset, cuda::StreamHandle stream) {
  if (Status status = CheckPeer(peer); !status.ok()) {
    return status;
  }
  auto& sent = state.sent[peer];
  if (sent == std::numeric_limits<std::int32_t>::max()) {
    return Unavailable("ACLSHMEM signal count exhausted for peer={}", peer);
  }
  if (bytes != 0) {
    state.api.put(static_cast<char*>(state.window.buffer) + offset, source, bytes, peer, stream);
  }
  // The signal follows the data on the same stream. Even empty entries consume a signal.
  state.api.signal(state.window.signals + state.rank, ++sent, kSignalSet, peer, stream);
  return OkStatus();
}

Status WaitSignal(int peer, cuda::StreamHandle stream) {
  if (Status status = CheckPeer(peer); !status.ok()) {
    return status;
  }
  auto& waited = state.waited[peer];
  if (waited == std::numeric_limits<std::int32_t>::max()) {
    return Unavailable("ACLSHMEM signal count exhausted for peer={}", peer);
  }
  state.api.wait(state.window.signals + peer, kCompareGreaterEqual, ++waited, stream);
  return OkStatus();
}

}  // namespace futuretensor::aclshmem
