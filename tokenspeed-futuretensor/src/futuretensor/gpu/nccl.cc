// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/gpu/nccl.h"

#include "futuretensor/base/assert.h"
#include "futuretensor/gpu/dynamic_library.h"

namespace futuretensor::nccl {

namespace {

Result<Api> Bind() {
  // NCCL and RCCL share an ABI and symbol names. The device runtime determines which owns the communicator.
  const bool hip = cuda::IsHip();
  const auto library = dl::DynamicLibrary::FindLoaded(hip ? "rccl" : "nccl");
  if (!library) {
    return Unavailable("{} is not loaded", hip ? "RCCL" : "NCCL");
  }
  const bool prefer_global = !dl::DynamicLibrary::FindLoaded(hip ? "nccl" : "rccl");
  Api api;
  library.BindOptional(api.mem_alloc, "ncclMemAlloc", prefer_global);
  library.BindOptional(api.mem_free, "ncclMemFree", prefer_global);
  library.BindOptional(api.window_register, "ncclCommWindowRegister", prefer_global);
  library.BindOptional(api.window_deregister, "ncclCommWindowDeregister", prefer_global);
  library.BindOptional(api.put_signal, "ncclPutSignal", prefer_global);
  library.BindOptional(api.signal, "ncclSignal", prefer_global);
  library.BindOptional(api.wait_signal, "ncclWaitSignal", prefer_global);
  library.BindOptional(api.get_error_string, "ncclGetErrorString", prefer_global);
  if (api.get_error_string == nullptr) {
    return dl::DynamicLibrary::MissingSymbol("ncclGetErrorString");
  }
  return api;
}

const StatusOr<Api>& GetBinding() {
  static const StatusOr<Api> binding{Bind()};
  return binding;
}

}  // namespace

Result<> Init() { return GetBinding().status(); }

const Api& GetApi() {
  const StatusOr<Api>& binding = GetBinding();
  Assert(binding.ok(), "NCCL or RCCL is not bound");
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
