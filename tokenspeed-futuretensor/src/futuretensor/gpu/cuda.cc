// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/gpu/cuda.h"

#include <mutex>
#include <optional>
#include <string>
#include <utility>

#include "futuretensor/base/assert.h"
#include "futuretensor/gpu/ascend.h"
#include "futuretensor/gpu/dynamic_library.h"

namespace futuretensor::cuda {

namespace {

struct Binding {
  Runtime runtime;
  Api api;
};

// Background release threads use the same runtime as the loader. Publish it only after a successful bind.
std::optional<Binding> binding;

Result<> BindSymbol(const dl::DynamicLibrary& library, auto*& function, const char* prefix, const char* suffix) {
  const std::string name = std::string(prefix) + suffix;
  co_await library.Bind(function, name.c_str());
  co_return OkStatus();
}

Result<> BindSymbols(const dl::DynamicLibrary& library, const char* prefix, Api& api) {
  co_await BindSymbol(library, api.mem_alloc, prefix, "Malloc");
  co_await BindSymbol(library, api.mem_free, prefix, "Free");
  co_await BindSymbol(library, api.set_device, prefix, "SetDevice");
  co_await BindSymbol(library, api.device_get_pci_bus_id, prefix, "DeviceGetPCIBusId");
  co_await BindSymbol(library, api.stream_create, prefix, "StreamCreateWithFlags");
  co_await BindSymbol(library, api.stream_destroy, prefix, "StreamDestroy");
  co_await BindSymbol(library, api.stream_synchronize, prefix, "StreamSynchronize");
  co_await BindSymbol(library, api.memcpy_async, prefix, "MemcpyAsync");
  co_await BindSymbol(library, api.event_create, prefix, "EventCreateWithFlags");
  co_await BindSymbol(library, api.event_record, prefix, "EventRecord");
  co_await BindSymbol(library, api.event_destroy, prefix, "EventDestroy");
  co_await BindSymbol(library, api.event_query, prefix, "EventQuery");
  co_await BindSymbol(library, api.event_synchronize, prefix, "EventSynchronize");
  co_await BindSymbol(library, api.host_register, prefix, "HostRegister");
  co_await BindSymbol(library, api.host_unregister, prefix, "HostUnregister");
  co_await BindSymbol(library, api.get_last_error, prefix, "GetLastError");
  co_await BindSymbol(library, api.get_error_string, prefix, "GetErrorString");
  co_return OkStatus();
}

Result<Api> Bind(Runtime runtime) {
  if (runtime == Runtime::kAscend) {
    const auto library = dl::DynamicLibrary::FindLoaded("ascendcl");
    if (!library) {
      co_return Unavailable("AscendCL runtime is not loaded");
    }
    co_return ascend::Bind(library);
  }
  const bool hip = runtime == Runtime::kHip;
  const auto library = dl::DynamicLibrary::FindLoaded(hip ? "amdhip64" : "cudart");
  if (!library) {
    co_return Unavailable("{} runtime is not loaded", hip ? "HIP" : "CUDA");
  }
  Api api;
  co_await BindSymbols(library, hip ? "hip" : "cuda", api);
  co_return api;
}

}  // namespace

Result<> Init(Runtime runtime) {
  static std::mutex mutex;
  const std::lock_guard lock{mutex};
  if (!binding) {
    Api api = co_await Bind(runtime);
    binding.emplace(runtime, std::move(api));
  }
  if (binding->runtime != runtime) {
    co_return FailedPrecondition("A different device runtime is already bound in this process");
  }
  co_return OkStatus();
}

const Api& GetApi() {
  Assert(binding.has_value(), "GPU runtime is not bound");
  return binding->api;
}

bool IsHip() { return binding->runtime == Runtime::kHip; }

bool IsNpu() { return binding->runtime == Runtime::kAscend; }

Result<> Check(Error error, const char* call, std::source_location location) {
  if (error == kSuccess) [[likely]] {
    return OkStatus();
  }
  return Unavailable("Fail to call {} at {}:{}: {} (error={})", call, location.file_name(), location.line(),
                     GetApi().get_error_string(error), error);
}

Result<Stream> Stream::Create() {
  StreamHandle handle = nullptr;
  co_await Check(GetApi().stream_create(&handle, kStreamNonBlocking), "cudaStreamCreateWithFlags");
  Stream stream;
  stream.handle_.reset(handle);
  co_return stream;
}

void Stream::Destroy::operator()(StreamHandle stream) const { GetApi().stream_destroy(stream); }

Result<Event> Event::Create(unsigned flags) {
  EventHandle handle = nullptr;
  co_await Check(GetApi().event_create(&handle, flags), "cudaEventCreateWithFlags");
  Event event;
  event.handle_.reset(handle);
  co_return event;
}

void Event::Destroy::operator()(EventHandle event) const { GetApi().event_destroy(event); }

Result<> Event::Record(StreamHandle stream) {
  return Check(GetApi().event_record(handle_.get(), stream), "cudaEventRecord");
}

Result<bool> Event::IsComplete() const {
  const Error error = GetApi().event_query(handle_.get());
  if (error == kErrorNotReady) {
    return false;
  }
  if (Result<> queried = Check(error, "cudaEventQuery"); !queried.ok()) {
    return queried.status();
  }
  return true;
}

Result<> Event::Synchronize() { return Check(GetApi().event_synchronize(handle_.get()), "cudaEventSynchronize"); }

}  // namespace futuretensor::cuda
