// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/gpu/ascend.h"

#include <cstddef>
#include <cstdint>

#include "futuretensor/base/status.h"
#include "futuretensor/gpu/cuda.h"
#include "futuretensor/gpu/dynamic_library.h"

namespace futuretensor::ascend {

namespace {

// The ACL ABI this adapter uses. aclError is int and ACL_SUCCESS is 0; aclrtStream and aclrtEvent are opaque
// pointers, as the CUDA and HIP handles are.
using Error = int;
using StreamHandle = void*;
using EventHandle = void*;

inline constexpr Error kSuccess = 0;

// ACL_ERROR_FEATURE_UNSUPPORTED. The adapter returns it for a CUDA call ACL has no counterpart for, so the
// caller sees a failure from the call rather than a wrong answer.
inline constexpr Error kFeatureUnsupported = 200006;

// aclrtMemMallocPolicy. Device buffers are large and long lived, so huge pages first.
inline constexpr int kMemMallocHugeFirst = 0;

// aclrtMemcpyKind.
inline constexpr int kMemcpyHostToHost = 0;
inline constexpr int kMemcpyHostToDevice = 1;
inline constexpr int kMemcpyDeviceToHost = 2;
inline constexpr int kMemcpyDeviceToDevice = 3;
inline constexpr int kMemcpyDefault = 4;

// cudaMemcpyKind. cuda.h names the kind the loader copies with; these are the other fixed directions.
inline constexpr int kCudaMemcpyHostToHost = 0;
inline constexpr int kCudaMemcpyDeviceToHost = 2;
inline constexpr int kCudaMemcpyDeviceToDevice = 3;

// aclrtEventRecordedStatus.
inline constexpr int kEventRecordedNotReady = 0;
inline constexpr int kEventRecordedComplete = 1;

// aclrtHostRegisterV2 flags; the runtime requires the mapped bit to map host memory for device copies.
inline constexpr std::uint32_t kHostRegisterMapped = 0x02;
inline constexpr std::uint32_t kHostRegisterReadOnly = 0x08;

struct Runtime {
  Error (*malloc)(void** device_pointer, std::size_t size, int policy) = nullptr;
  Error (*free)(void* device_pointer) = nullptr;
  Error (*set_device)(std::int32_t device) = nullptr;
  Error (*create_stream)(StreamHandle* stream) = nullptr;
  Error (*destroy_stream)(StreamHandle stream) = nullptr;
  Error (*synchronize_stream)(StreamHandle stream) = nullptr;
  Error (*memcpy_async)(void* destination, std::size_t destination_capacity, const void* source, std::size_t count,
                        int kind, StreamHandle stream) = nullptr;
  Error (*create_event)(EventHandle* event) = nullptr;
  Error (*record_event)(EventHandle event, StreamHandle stream) = nullptr;
  Error (*destroy_event)(EventHandle event) = nullptr;
  // aclrtEventRecordedStatus is a plain C enum, so the status is an int in the ABI.
  Error (*query_event_status)(EventHandle event, int* recorded_status) = nullptr;
  Error (*synchronize_event)(EventHandle event) = nullptr;
  Error (*host_register_v2)(void* pointer, std::uint64_t size, std::uint32_t flag) = nullptr;
  Error (*host_unregister)(void* pointer) = nullptr;
  const char* (*get_recent_error_message)() = nullptr;
};

// cuda::Api holds plain function pointers with no context of their own, so the wrappers below reach the bound
// entry points through this one table. Bind() fills it while cuda.cc initializes its function-local static
// binding, which happens before any caller can hold the table and run a wrapper.
Runtime acl;

cuda::Error MemAlloc(void** device_pointer, std::size_t size) {
  return acl.malloc(device_pointer, size, kMemMallocHugeFirst);
}

cuda::Error MemFree(void* device_pointer) { return acl.free(device_pointer); }

cuda::Error SetDevice(int device) { return acl.set_device(device); }

// ACL exposes no PCI bus id, so the caller falls back to leaving thread affinity alone.
cuda::Error DeviceGetPciBusId(char* /*pci_bus_id*/, int /*length*/, int /*device*/) { return kFeatureUnsupported; }

// An ACL stream never serializes against a default stream, which is what the CUDA nonblocking flag asks for.
cuda::Error StreamCreate(cuda::StreamHandle* stream, unsigned /*flags*/) { return acl.create_stream(stream); }

cuda::Error StreamDestroy(cuda::StreamHandle stream) { return acl.destroy_stream(stream); }

cuda::Error StreamSynchronize(cuda::StreamHandle stream) { return acl.synchronize_stream(stream); }

// ACL also takes the destination capacity, and the caller writes exactly the bytes it asked to copy.
cuda::Error MemcpyAsync(void* destination, const void* source, std::size_t count, int kind, cuda::StreamHandle stream) {
  return acl.memcpy_async(destination, count, source, count, MemcpyKind(kind), stream);
}

// aclrtCreateEvent takes no flags, and the loader passes the CUDA ones only to disable timing.
cuda::Error EventCreate(cuda::EventHandle* event, unsigned /*flags*/) { return acl.create_event(event); }

cuda::Error EventRecord(cuda::EventHandle event, cuda::StreamHandle stream) { return acl.record_event(event, stream); }

cuda::Error EventDestroy(cuda::EventHandle event) { return acl.destroy_event(event); }

// ACL reports the recorded status through an output argument and keeps the return code for the query itself.
cuda::Error EventQuery(cuda::EventHandle event) {
  int recorded_status = kEventRecordedNotReady;
  if (const Error queried = acl.query_event_status(event, &recorded_status); queried != kSuccess) {
    return queried;
  }
  return EventQueryError(recorded_status);
}

cuda::Error EventSynchronize(cuda::EventHandle event) { return acl.synchronize_event(event); }

cuda::Error HostRegister(void* pointer, std::size_t size, unsigned flags) {
  return acl.host_register_v2(pointer, size, HostRegisterFlag(flags));
}

cuda::Error HostUnregister(void* pointer) { return acl.host_unregister(pointer); }

// ACL returns every failure from the call that caused it and leaves no sticky error for a later call to pick
// up, so there is nothing for a caller that clears one to do.
cuda::Error GetLastError() { return cuda::kSuccess; }

// ACL keeps the message of the most recent failure on the calling thread instead of a string per error code.
const char* GetErrorString(cuda::Error /*error*/) {
  const char* message = acl.get_recent_error_message();
  return message != nullptr ? message : "AscendCL reported no message";
}

Result<Runtime> BindRuntime(const dl::DynamicLibrary& library) {
  Runtime runtime;
  co_await library.Bind(runtime.malloc, "aclrtMalloc");
  co_await library.Bind(runtime.free, "aclrtFree");
  co_await library.Bind(runtime.set_device, "aclrtSetDevice");
  co_await library.Bind(runtime.create_stream, "aclrtCreateStream");
  co_await library.Bind(runtime.destroy_stream, "aclrtDestroyStream");
  co_await library.Bind(runtime.synchronize_stream, "aclrtSynchronizeStream");
  co_await library.Bind(runtime.memcpy_async, "aclrtMemcpyAsync");
  co_await library.Bind(runtime.create_event, "aclrtCreateEvent");
  co_await library.Bind(runtime.record_event, "aclrtRecordEvent");
  co_await library.Bind(runtime.destroy_event, "aclrtDestroyEvent");
  co_await library.Bind(runtime.query_event_status, "aclrtQueryEventStatus");
  co_await library.Bind(runtime.synchronize_event, "aclrtSynchronizeEvent");
  co_await library.Bind(runtime.host_register_v2, "aclrtHostRegisterV2");
  co_await library.Bind(runtime.host_unregister, "aclrtHostUnregister");
  co_await library.Bind(runtime.get_recent_error_message, "aclGetRecentErrMsg");
  co_return runtime;
}

}  // namespace

int MemcpyKind(int cuda_memcpy_kind) {
  switch (cuda_memcpy_kind) {
    case kCudaMemcpyHostToHost:
      return kMemcpyHostToHost;
    case cuda::kMemcpyHostToDevice:
      return kMemcpyHostToDevice;
    case kCudaMemcpyDeviceToHost:
      return kMemcpyDeviceToHost;
    case kCudaMemcpyDeviceToDevice:
      return kMemcpyDeviceToDevice;
    default:
      return kMemcpyDefault;
  }
}

unsigned HostRegisterFlag(unsigned cuda_host_register_flags) {
  return kHostRegisterMapped |
         ((cuda_host_register_flags & cuda::kHostRegisterReadOnly) != 0 ? kHostRegisterReadOnly : 0);
}

cuda::Error EventQueryError(int recorded_status) {
  return recorded_status == kEventRecordedComplete ? cuda::kSuccess : cuda::kErrorNotReady;
}

Result<cuda::Api> Bind(const dl::DynamicLibrary& library) {
  acl = co_await BindRuntime(library);
  co_return cuda::Api{
      .mem_alloc = MemAlloc,
      .mem_free = MemFree,
      .set_device = SetDevice,
      .device_get_pci_bus_id = DeviceGetPciBusId,
      .stream_create = StreamCreate,
      .stream_destroy = StreamDestroy,
      .stream_synchronize = StreamSynchronize,
      .memcpy_async = MemcpyAsync,
      .event_create = EventCreate,
      .event_record = EventRecord,
      .event_destroy = EventDestroy,
      .event_query = EventQuery,
      .event_synchronize = EventSynchronize,
      .host_register = HostRegister,
      .host_unregister = HostUnregister,
      .get_last_error = GetLastError,
      .get_error_string = GetErrorString,
  };
}

}  // namespace futuretensor::ascend
