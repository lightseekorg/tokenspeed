// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/gpu/nccl.h"

#include "futuretensor/base/assert.h"
#include "futuretensor/gpu/dynamic_library.h"

namespace futuretensor::nccl {

namespace {

Result<Api> Bind() {
  dl::DynamicLibrary library = dl::DynamicLibrary::FindLoaded("nccl");
  if (!library) {
    library = dl::DynamicLibrary::FindLoaded("rccl");
  }
  if (!library) {
    return Unavailable("NCCL or RCCL is not loaded");
  }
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
