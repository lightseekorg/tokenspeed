// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/gpu/nccl.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "futuretensor/base/assert.h"
#include "futuretensor/gpu/dynamic_library.h"

namespace futuretensor::nccl {

namespace {

Result<Api> BindNccl(const dl::DynamicLibrary& library) {
  Api api;
  library.BindOptionalPreferGlobal(api.mem_alloc, "ncclMemAlloc");
  library.BindOptionalPreferGlobal(api.mem_free, "ncclMemFree");
  library.BindOptionalPreferGlobal(api.window_register, "ncclCommWindowRegister");
  library.BindOptionalPreferGlobal(api.window_deregister, "ncclCommWindowDeregister");
  library.BindOptionalPreferGlobal(api.put_signal, "ncclPutSignal");
  library.BindOptionalPreferGlobal(api.signal, "ncclSignal");
  library.BindOptionalPreferGlobal(api.wait_signal, "ncclWaitSignal");
  library.BindOptionalPreferGlobal(api.get_error_string, "ncclGetErrorString");
  if (api.get_error_string == nullptr) {
    return dl::DynamicLibrary::MissingSymbol("ncclGetErrorString");
  }
  return api;
}

// The ACLSHMEM ABI this adapter uses. Its stream entry points return void and diagnostics do not come back
// through return codes, so the adapter below reports only the errors it detects itself, through the codes of
// this file.
inline constexpr Error kAllocationFailed = 1;
inline constexpr Error kInvalidPeer = 2;
inline constexpr Error kInvalidArgument = 3;
inline constexpr Error kPoisoned = 4;
inline constexpr Error kLoadAlreadyActive = 5;

// ACLSHMEM_SIGNAL_SET: the signal word carries a count, so the sender sets it rather than adding to it.
inline constexpr int kSignalSet = 0;
// ACLSHMEM_CMP_GE: a waiter compares against a monotonic count, so a later signal still satisfies it.
inline constexpr int kCompareGreaterEqual = 3;

struct Shmem {
  void* (*malloc)(std::size_t size) = nullptr;
  void* (*calloc)(std::size_t count, std::size_t size) = nullptr;
  void (*free)(void* pointer) = nullptr;
  int (*my_pe)() = nullptr;
  int (*n_pes)() = nullptr;
  // aclrtStream is an opaque pointer, as cuda::StreamHandle is.
  void (*putmem_on_stream)(void* destination, void* source, std::size_t bytes, std::int32_t peer,
                           cuda::StreamHandle stream) = nullptr;
  void (*signal_op_on_stream)(std::int32_t* signal, std::int32_t value, int operation, std::int32_t peer,
                              cuda::StreamHandle stream) = nullptr;
  void (*signal_wait_until_on_stream)(std::int32_t* signal, int comparison, std::int32_t value,
                                      cuda::StreamHandle stream) = nullptr;
};

// nccl::Api holds plain function pointers with no context of their own, so the adapters below reach the bound
// entry points through this one table. Bind() fills it before any caller can hold the table.
Shmem shmem;

// ACLSHMEM has no window object and no signal state of its own, so the adapter keeps the protocol's state.
// One word per sender rank: a sender writes the receiver's word at its own index with how many signals it has
// sent to that receiver, and the receiver waits on the word of the sender it expects. Counting instead of
// consuming a flag keeps a signal that arrives before its wait, which matches the loader's single put stream
// order and per-peer wait order. The words live in the symmetric heap, so every rank allocates them before
// its first device buffer and at the same point in its own run.
struct HostRma {
  std::int32_t* words = nullptr;
  int my_pe = -1;
  int peer_count = 0;
  Error init_error = kSuccess;
  std::vector<std::int32_t> sent;    // Signals sent to each peer.
  std::vector<std::int32_t> waited;  // Signals consumed from each peer.
};

// Set after a failed or aborted load: remote signal words and in-flight puts remain owned by peers, so a later
// open must not reuse the counters or words. The transfer load guard below allows one active transfer load per
// process; the flag is atomic so a closing loader can poison the state while another loader checks it.
std::atomic<bool> host_rma_poisoned{false};
// One multi-rank NPU load with transfers at a time: the signal words and sent/waited counters are process-wide.
std::atomic<bool> host_rma_load_active{false};

HostRma& GetHostRma() {
  static HostRma state = [] {
    HostRma created;
    created.peer_count = shmem.n_pes();
    created.my_pe = shmem.my_pe();
    if (created.peer_count <= 0 || created.my_pe < 0 || created.my_pe >= created.peer_count) {
      created.init_error = kInvalidPeer;
      return created;
    }
    const auto word_count = static_cast<std::size_t>(created.peer_count);
    created.words = static_cast<std::int32_t*>(shmem.calloc(word_count, sizeof(std::int32_t)));
    if (created.words == nullptr) {
      created.init_error = kAllocationFailed;
      return created;
    }
    created.sent.assign(word_count, 0);
    created.waited.assign(word_count, 0);
    return created;
  }();
  return state;
}

Error HostRmaStateError() {
  if (host_rma_poisoned.load(std::memory_order_acquire)) {
    return kPoisoned;
  }
  const Error error = GetHostRma().init_error;
  return error != kSuccess ? error : kSuccess;
}

void HostRmaPoison() { host_rma_poisoned.store(true, std::memory_order_release); }

Error HostRmaAcquireLoad() {
  if (host_rma_load_active.load(std::memory_order_acquire)) {
    return kLoadAlreadyActive;
  }
  if (const Error error = HostRmaStateError(); error != kSuccess) {
    return error;
  }
  bool expected = false;
  if (!host_rma_load_active.compare_exchange_strong(expected, true, std::memory_order_acq_rel,
                                                    std::memory_order_acquire)) {
    return kLoadAlreadyActive;
  }
  return kSuccess;
}

void HostRmaReleaseLoad() { host_rma_load_active.store(false, std::memory_order_release); }

Error RaiseSignal(HostRma& state, int peer, cuda::StreamHandle stream) {
  std::int32_t& sent = state.sent[static_cast<std::size_t>(peer)];
  ++sent;
  shmem.signal_op_on_stream(state.words + state.my_pe, sent, kSignalSet, peer, stream);
  return kSuccess;
}

// The communicator stays unused: ACLSHMEM addresses peers by PE, which is the rank of the loader's world.
Error HostRmaSignal(int peer, int /*signal_index*/, int /*context*/, unsigned /*flags*/, Communicator /*communicator*/,
                    cuda::StreamHandle stream) {
  if (const Error error = HostRmaStateError(); error != kSuccess) {
    return error;
  }
  HostRma& state = GetHostRma();
  if (peer < 0 || peer >= state.peer_count) {
    return kInvalidPeer;
  }
  return RaiseSignal(state, peer, stream);
}

Error HostRmaMemAlloc(void** pointer, std::size_t size) {
  if (pointer == nullptr) {
    return kInvalidArgument;
  }
  // Allocate the signal words before the first device buffer. The symmetric heap only grows, and a later
  // allocation would permanently split the heap around the larger device buffer.
  if (const Error error = HostRmaStateError(); error != kSuccess) {
    return error;
  }
  void* allocated = shmem.malloc(size);
  if (allocated == nullptr) {
    return kAllocationFailed;
  }
  *pointer = allocated;
  return kSuccess;
}

Error HostRmaMemFree(void* pointer) {
  if (host_rma_poisoned.load(std::memory_order_acquire)) {
    return kPoisoned;
  }
  shmem.free(pointer);
  return kSuccess;
}

// An ACLSHMEM allocation is already symmetric and remotely addressable, so the window is the allocation
// itself and registration is local. The signal words were allocated before the device buffer, and the
// adapter calls no collective here: the caller runs the rank agreement its own protocol needs.
Error HostRmaWindowRegister(Communicator /*communicator*/, void* pointer, std::size_t /*size*/, Window* window,
                            int /*flags*/) {
  if (pointer == nullptr || window == nullptr) {
    return kInvalidArgument;
  }
  if (const Error error = HostRmaStateError(); error != kSuccess) {
    return error;
  }
  *window = pointer;
  return kSuccess;
}

Error HostRmaWindowDeregister(Communicator /*communicator*/, Window /*window*/) { return kSuccess; }

// The caller puts bytes (kInt8), so count is the byte count ACLSHMEM takes.
Error HostRmaPutSignal(const void* source, std::size_t count, int /*datatype*/, int peer, Window window,
                       std::size_t offset, int signal_index, int context, unsigned flags, Communicator communicator,
                       cuda::StreamHandle stream) {
  if (count == 0) {
    return HostRmaSignal(peer, signal_index, context, flags, communicator, stream);
  }
  if (const Error error = HostRmaStateError(); error != kSuccess) {
    return error;
  }
  HostRma& state = GetHostRma();
  if (source == nullptr || window == nullptr) {
    return kInvalidArgument;
  }
  if (peer < 0 || peer >= state.peer_count) {
    return kInvalidPeer;
  }
  // ACLSHMEM takes a mutable source pointer; the put only reads it.
  shmem.putmem_on_stream(static_cast<char*>(window) + offset, const_cast<void*>(source), count, peer, stream);
  // Same stream as the put, so the signal lands after the data it covers.
  return RaiseSignal(state, peer, stream);
}

// One descriptor waits for one signal of its peer, as the loader's wrappers submit them.
Error HostRmaWaitSignal(int descriptor_count, WaitSignalDescriptor* descriptors, Communicator /*communicator*/,
                        cuda::StreamHandle stream) {
  if (descriptor_count > 0 && descriptors == nullptr) {
    return kInvalidArgument;
  }
  if (const Error error = HostRmaStateError(); error != kSuccess) {
    return error;
  }
  HostRma& state = GetHostRma();
  for (int index = 0; index < descriptor_count; ++index) {
    const int peer = descriptors[index].peer;
    if (peer < 0 || peer >= state.peer_count) {
      return kInvalidPeer;
    }
    std::int32_t& waited = state.waited[static_cast<std::size_t>(peer)];
    ++waited;
    shmem.signal_wait_until_on_stream(state.words + peer, kCompareGreaterEqual, waited, stream);
  }
  return kSuccess;
}

const char* HostRmaGetErrorString(Error error) {
  switch (error) {
    case kAllocationFailed:
      return "Fail to allocate ACLSHMEM symmetric memory";
    case kInvalidPeer:
      return "Invalid peer, must be a PE of the ACLSHMEM job";
    case kInvalidArgument:
      return "Invalid null pointer for ACLSHMEM host RMA";
    case kPoisoned:
      return "ACLSHMEM host RMA state is unusable after an earlier failed or aborted load";
    case kLoadAlreadyActive:
      return "Another multi-rank FutureTensor NPU load with transfers is already active in this process";
    default:
      return "ACLSHMEM host RMA error";
  }
}

Result<Api> BindAclshmem(const dl::DynamicLibrary& library) {
  co_await library.Bind(shmem.malloc, "aclshmem_malloc");
  co_await library.Bind(shmem.calloc, "aclshmem_calloc");
  co_await library.Bind(shmem.free, "aclshmem_free");
  co_await library.Bind(shmem.my_pe, "aclshmem_my_pe");
  co_await library.Bind(shmem.n_pes, "aclshmem_n_pes");
  co_await library.Bind(shmem.putmem_on_stream, "aclshmemx_putmem_on_stream");
  co_await library.Bind(shmem.signal_op_on_stream, "aclshmemx_signal_op_on_stream");
  co_await library.Bind(shmem.signal_wait_until_on_stream, "aclshmemx_signal_wait_until_on_stream");
  co_return Api{
      .get_error_string = HostRmaGetErrorString,
      .mem_alloc = HostRmaMemAlloc,
      .mem_free = HostRmaMemFree,
      .window_register = HostRmaWindowRegister,
      .window_deregister = HostRmaWindowDeregister,
      .put_signal = HostRmaPutSignal,
      .signal = HostRmaSignal,
      .wait_signal = HostRmaWaitSignal,
      .abort_revokes_inflight_puts = false,
      .poison_host_rma = HostRmaPoison,
      .acquire_host_rma_state = HostRmaAcquireLoad,
      .release_host_rma_state = HostRmaReleaseLoad,
  };
}

Result<Api> Bind() {
  dl::DynamicLibrary library = dl::DynamicLibrary::FindLoaded("nccl");
  if (!library) {
    library = dl::DynamicLibrary::FindLoaded("rccl");
  }
  if (library) {
    return BindNccl(library);
  }
  // Ascend has no NCCL ABI. ACLSHMEM carries the same put and signal protocol over its symmetric heap.
  library = dl::DynamicLibrary::FindLoaded("shmem");
  if (!library) {
    return Unavailable("NCCL, RCCL or ACLSHMEM (libshmem) is not loaded");
  }
  return BindAclshmem(library);
}

const StatusOr<Api>& GetBinding() {
  static const StatusOr<Api> binding{Bind()};
  return binding;
}

}  // namespace

Result<> Init() { return GetBinding().status(); }

const Api& GetApi() {
  const StatusOr<Api>& binding = GetBinding();
  Assert(binding.ok(), "NCCL, RCCL or ACLSHMEM is not bound");
  return *binding;
}

Result<> Check(Error error, const char* call, std::source_location location) {
  if (error == kSuccess) [[likely]] {
    return OkStatus();
  }
  return Unavailable("Fail to call {} at {}:{}: {} (error={})", call, location.file_name(), location.line(),
                     GetApi().get_error_string(error), error);
}

Error Signal(int peer, Communicator communicator, cuda::StreamHandle stream) {
  return GetApi().signal(peer, 0, 0, 0, communicator, stream);
}

Error PutSignal(const void* source, std::size_t size, int peer, Window window, std::size_t offset,
                Communicator communicator, cuda::StreamHandle stream) {
  if (size == 0) {
    return Signal(peer, communicator, stream);
  }
  return GetApi().put_signal(source, size, kInt8, peer, window, offset, 0, 0, 0, communicator, stream);
}

Error WaitSignal(int peer, Communicator communicator, cuda::StreamHandle stream) {
  WaitSignalDescriptor descriptor{.operation_count = 1, .peer = peer, .signal_index = 0, .context = 0};
  return GetApi().wait_signal(1, &descriptor, communicator, stream);
}

}  // namespace futuretensor::nccl
