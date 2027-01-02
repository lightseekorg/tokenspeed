// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>

// The part of the unversioned DLPack ABI (v0.x) needed to export a one-dimensional buffer.

namespace futuretensor::dlpack {

enum DeviceType : std::int32_t {
  kCuda = 2,
  kRocm = 10,
  // kDLExtDev. PyTorch imports it as its privateuse1 device, which torch_npu registers for Ascend NPUs.
  kExtDev = 12,
};

struct Device {
  DeviceType device_type;
  std::int32_t device_id;
};

struct DataType {
  std::uint8_t code;
  std::uint8_t bits;
  std::uint16_t lanes;
};

inline constexpr std::uint8_t kInt = 0;

struct Tensor {
  void* data;
  Device device;
  std::int32_t ndim;
  DataType dtype;
  std::int64_t* shape;
  std::int64_t* strides;
  std::uint64_t byte_offset;
};

struct ManagedTensor {
  Tensor dl_tensor;
  void* manager_ctx;
  void (*deleter)(ManagedTensor* self);
};

}  // namespace futuretensor::dlpack
