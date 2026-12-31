// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/gpu/cuda.h"

#include <string>
#include <tuple>
#include <utility>

#include "futuretensor/base/assert.h"
#include "futuretensor/gpu/ascend.h"
#include "futuretensor/gpu/dynamic_library.h"

namespace futuretensor::cuda {

namespace {

struct Binding {
  StatusOr<Api> api;
  bool hip{false};
  bool npu{false};
};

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

Result<Binding> Bind() {
  for (const auto& [stem, prefix, hip] : {std::tuple{"cudart", "cuda", false}, std::tuple{"amdhip64", "hip", true}}) {
    const dl::DynamicLibrary library = dl::DynamicLibrary::FindLoaded(stem);
    if (!library) {
      continue;
    }
    Api api;
    co_await BindSymbols(library, prefix, api);
    co_return Binding{.api = std::move(api), .hip = hip};
  }
  // An NPU runs the same loader through wrappers around AscendCL, which names its calls differently.
  if (const dl::DynamicLibrary library = dl::DynamicLibrary::FindLoaded("ascendcl")) {
    Api api = co_await ascend::Bind(library);
    co_return Binding{.api = std::move(api), .npu = true};
  }
  co_return Unavailable("CUDA, HIP or AscendCL runtime is not loaded");
}

const Binding& GetBinding() {
  static const Binding binding = []() -> Binding {
    Result<Binding> bound = Bind();
    if (!bound.ok()) {
      return Binding{.api = bound.status()};
    }
    return std::move(*bound);
  }();
  return binding;
}

}  // namespace

Result<> Init() { return GetBinding().api.status(); }

const Api& GetApi() {
  const Binding& binding = GetBinding();
  Assert(binding.api.ok(), "GPU runtime is not bound");
  return *binding.api;
}

bool IsHip() {
  const Binding& binding = GetBinding();
  Assert(binding.api.ok(), "GPU runtime is not bound");
  return binding.hip;
}

bool IsNpu() {
  const Binding& binding = GetBinding();
  Assert(binding.api.ok(), "GPU runtime is not bound");
  return binding.npu;
}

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
