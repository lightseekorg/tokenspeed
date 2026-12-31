// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "loader/fake_gpu.h"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <source_location>
#include <utility>

#include "futuretensor/base/assert.h"
#include "futuretensor/base/status.h"
#include "futuretensor/gpu/cuda.h"
#include "futuretensor/gpu/nccl.h"

namespace futuretensor {
namespace {

test::FakeGpu* gpu = nullptr;

int Allocate(void** pointer, std::size_t size) {
  *pointer = gpu->fail_alloc ? nullptr : std::malloc(size);
  return *pointer == nullptr ? 1 : 0;
}

int Free(void* pointer) {
  if (gpu->query_result == cuda::kErrorNotReady && gpu->event_synchronizations == 0) {
    return 1;
  }
  std::lock_guard lock{gpu->mutex};
  if (std::ranges::contains(gpu->ranks, static_cast<char*>(pointer), &test::FakeGpu::Rank::buffer) ||
      gpu->fail_free.exchange(false)) {
    return 1;
  }
  std::free(pointer);
  ++gpu->frees;
  return 0;
}

}  // namespace

test::FakeGpu::FakeGpu(int world_size) : ranks(world_size) {
  for (int i = 0; i < world_size; ++i) {
    ranks[i].id = i;
    ranks[i].signals.resize(world_size);
  }
  Assert(gpu == nullptr, "Another fake GPU is active");
  gpu = this;
}

test::FakeGpu::~FakeGpu() { gpu = nullptr; }

void test::FakeGpu::Abort(int rank) {
  Resume();
  std::lock_guard lock{mutex};
  ranks.at(rank).buffer = nullptr;
}

void test::FakeGpu::Resume() {
  std::lock_guard lock{mutex};
  if (!resume.HasBeenNotified()) {
    resume.Notify();
  }
}

namespace cuda {

Result<> Init() { return OkStatus(); }

bool IsNpu() { return false; }

const Api& GetApi() {
  static const Api api{
      .mem_alloc = Allocate,
      .mem_free = Free,
      .set_device = [](int) { return kSuccess; },
      .device_get_pci_bus_id = [](char*, int, int) { return 1; },
      .stream_synchronize =
          [](StreamHandle) {
            ++gpu->stream_synchronizations;
            return kSuccess;
          },
      .memcpy_async =
          [](void* destination, const void* source, std::size_t bytes, int, StreamHandle) {
            std::memcpy(destination, source, bytes);
            return kSuccess;
          },
      .host_register = [](void*, std::size_t, unsigned) { return kSuccess; },
      .host_unregister = [](void*) { return kSuccess; },
  };
  return api;
}

Result<> Check(Error error, const char* call, std::source_location) {
  return error == kSuccess ? OkStatus() : Unavailable("Fail to call {} (error={})", call, error);
}

Result<Stream> Stream::Create() { return Stream{}; }
void Stream::Destroy::operator()(StreamHandle) const {}

Result<Event> Event::Create(unsigned) { return Event{}; }
void Event::Destroy::operator()(EventHandle) const {}
Result<> Event::Record(StreamHandle) { return OkStatus(); }

Result<bool> Event::IsComplete() const {
  if (!gpu->query_started.test_and_set()) {
    gpu->queried.Notify();
  }
  const Error result = gpu->query_result.load();
  if (result == kErrorNotReady) {
    co_return false;
  }
  co_await Check(result, "cudaEventQuery");
  co_return true;
}

Result<> Event::Synchronize() {
  ++gpu->event_synchronizations;
  return OkStatus();
}

}  // namespace cuda

namespace nccl {

Result<> Init() { return OkStatus(); }

const Api& GetApi() {
  static const Api api{
      .mem_alloc = Allocate,
      .mem_free = Free,
      .window_register =
          [](Communicator comm, void* pointer, std::size_t size, Window* window, int) {
            std::lock_guard lock{gpu->mutex};
            auto& rank = *static_cast<test::FakeGpu::Rank*>(comm);
            if (rank.buffer != nullptr) {
              return 1;
            }
            rank.size = size;
            rank.buffer = static_cast<char*>(pointer);
            *window = comm;
            if (std::cmp_equal(++gpu->registrations, gpu->ranks.size())) {
              gpu->registered.Notify();
            }
            return kSuccess;
          },
      .window_deregister =
          [](Communicator comm, Window window) {
            std::lock_guard lock{gpu->mutex};
            ++gpu->deregistrations;
            auto& rank = *static_cast<test::FakeGpu::Rank*>(comm);
            if (window != comm || rank.buffer == nullptr || std::exchange(gpu->fail_deregister, false)) {
              return 1;
            }
            rank.buffer = nullptr;
            return kSuccess;
          },
      .put_signal =
          [](const void* source, std::size_t size, int, int peer, Window window, std::size_t offset, int, int, unsigned,
             Communicator comm, cuda::StreamHandle) {
            std::unique_lock lock{gpu->mutex};
            auto& sender = *static_cast<test::FakeGpu::Rank*>(comm);
            auto& destination = gpu->ranks.at(peer);
            if (window != comm || sender.buffer == nullptr || destination.buffer == nullptr ||
                offset > destination.size || size > destination.size - offset) {
              return 1;
            }
            gpu->puts.emplace_back(sender.id, peer);
            if (gpu->fail_second_put && gpu->puts.size() == 2) {
              lock.unlock();
              gpu->forwarding.Notify();
              gpu->resume.WaitForNotification();
              return 1;
            }
            std::memcpy(destination.buffer + offset, source, size);
            ++destination.signals.at(sender.id);
            return kSuccess;
          },
      .signal =
          [](int peer, int, int, unsigned, Communicator comm, cuda::StreamHandle) {
            std::lock_guard lock{gpu->mutex};
            ++gpu->ranks.at(peer).signals.at(static_cast<test::FakeGpu::Rank*>(comm)->id);
            return kSuccess;
          },
      .wait_signal =
          [](int, WaitSignalDescriptor* descriptor, Communicator comm, cuda::StreamHandle) {
            std::lock_guard lock{gpu->mutex};
            auto& receiver = *static_cast<test::FakeGpu::Rank*>(comm);
            int& pending = receiver.signals.at(descriptor->peer);
            if (pending == 0) {
              return 1;
            }
            --pending;
            if (receiver.id != descriptor->peer) {
              gpu->waits.emplace_back(descriptor->peer, receiver.id);
            }
            return kSuccess;
          },
  };
  return api;
}

Result<> Check(Error error, const char* call, std::source_location location) {
  return cuda::Check(error, call, location);
}

Error Signal(int peer, Communicator communicator, cuda::StreamHandle stream) {
  return GetApi().signal(peer, 0, 0, 0, communicator, stream);
}

Error PutSignal(const void* source, std::size_t size, int peer, Window window, std::size_t offset,
                Communicator communicator, cuda::StreamHandle stream) {
  return size == 0 ? Signal(peer, communicator, stream)
                   : GetApi().put_signal(source, size, kInt8, peer, window, offset, 0, 0, 0, communicator, stream);
}

Error WaitSignal(int peer, Communicator communicator, cuda::StreamHandle stream) {
  WaitSignalDescriptor descriptor{.operation_count = 1, .peer = peer, .signal_index = 0, .context = 0};
  return GetApi().wait_signal(1, &descriptor, communicator, stream);
}

}  // namespace nccl
}  // namespace futuretensor
