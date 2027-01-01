// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <memory>
#include <source_location>

#include "futuretensor/base/status.h"

namespace futuretensor::cuda {

using StreamHandle = void*;
using EventHandle = void*;
using Error = int;

// These ABI values must match the runtime loaded without vendor headers.
inline constexpr Error kSuccess = 0;
inline constexpr Error kErrorNotReady = 600;

inline constexpr int kMemcpyHostToDevice = 1;

inline constexpr unsigned kHostRegisterDefault = 0x00;
inline constexpr unsigned kHostRegisterReadOnly = 0x08;

inline constexpr unsigned kStreamNonBlocking = 0x01;
inline constexpr unsigned kEventDisableTiming = 0x02;

struct Api {
  Error (*mem_alloc)(void** device_pointer, std::size_t size) = nullptr;
  Error (*mem_free)(void* device_pointer) = nullptr;
  Error (*set_device)(int device) = nullptr;
  Error (*device_get_pci_bus_id)(char* pci_bus_id, int length, int device) = nullptr;
  Error (*stream_create)(StreamHandle* stream, unsigned flags) = nullptr;
  Error (*stream_destroy)(StreamHandle stream) = nullptr;
  Error (*stream_synchronize)(StreamHandle stream) = nullptr;
  Error (*memcpy_async)(void* destination, const void* source, std::size_t count, int kind,
                        StreamHandle stream) = nullptr;
  Error (*event_create)(EventHandle* event, unsigned flags) = nullptr;
  Error (*event_record)(EventHandle event, StreamHandle stream) = nullptr;
  Error (*event_destroy)(EventHandle event) = nullptr;
  Error (*event_query)(EventHandle event) = nullptr;
  Error (*event_synchronize)(EventHandle event) = nullptr;
  Error (*host_register)(void* pointer, std::size_t size, unsigned flags) = nullptr;
  Error (*host_unregister)(void* pointer) = nullptr;
  Error (*get_last_error)() = nullptr;
  const char* (*get_error_string)(Error error) = nullptr;
};

enum class Runtime { kCuda, kHip, kAscend };

Result<> Init(Runtime runtime);

const Api& GetApi();

bool IsHip();

// True when the bound runtime is AscendCL, which serves an NPU through the same table; IsHip() is false then.
bool IsNpu();

Result<> Check(Error error, const char* call, std::source_location location = std::source_location::current());

class Stream {
 public:
  static Result<Stream> Create();

  StreamHandle Handle() const { return handle_.get(); }

 private:
  struct Destroy {
    void operator()(StreamHandle stream) const;
  };
  std::unique_ptr<void, Destroy> handle_;
};

// Reuse the buffer only after the event completes.
class Event {
 public:
  static Result<Event> Create(unsigned flags = kEventDisableTiming);

  Result<> Record(StreamHandle stream);
  Result<bool> IsComplete() const;
  Result<> Synchronize();

 private:
  struct Destroy {
    void operator()(EventHandle event) const;
  };
  std::unique_ptr<void, Destroy> handle_;
};

}  // namespace futuretensor::cuda
