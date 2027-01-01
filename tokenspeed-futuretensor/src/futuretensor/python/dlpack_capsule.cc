// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include <cstddef>
#include <cstdint>
#include <memory>

#include "futuretensor/gpu/cuda.h"
#include "futuretensor/python/bindings.h"
#include "futuretensor/python/dlpack.h"

namespace nb = nanobind;

namespace futuretensor {

namespace {

struct ExportedTensor {
  dlpack::ManagedTensor managed{};
  std::int64_t shape{0};
};

void DeleteExportedTensor(dlpack::ManagedTensor* self) { delete static_cast<ExportedTensor*>(self->manager_ctx); }

// The device type tells the consumer which of its backends owns the buffer.
dlpack::DeviceType ExportedDeviceType() {
  // DLPack has no Ascend device type. torch_npu serves the NPU as PyTorch's privateuse1 device, which
  // PyTorch exchanges as the extension device, so a CUDA capsule would be imported as a CUDA tensor.
  if (cuda::IsNpu()) {
    return dlpack::kExtDev;
  }
  return cuda::IsHip() ? dlpack::kRocm : dlpack::kCuda;
}

// A consumer renames the capsule. An abandoned batch may still own unconsumed descriptors.
void DeleteUnconsumedTensor(PyObject* capsule) {
  if (PyCapsule_IsValid(capsule, "dltensor")) {
    DeleteExportedTensor(static_cast<dlpack::ManagedTensor*>(PyCapsule_GetPointer(capsule, "dltensor")));
  }
}

}  // namespace

nb::object MakeDlpackCapsule(void* data, std::size_t size, int device) {
  auto exported = std::make_unique<ExportedTensor>();
  exported->shape = static_cast<std::int64_t>(size);
  exported->managed = dlpack::ManagedTensor{
      .dl_tensor =
          dlpack::Tensor{
              .data = data,
              .device = dlpack::Device{ExportedDeviceType(), device},
              .ndim = 1,
              .dtype = dlpack::DataType{.code = dlpack::kInt, .bits = 8, .lanes = 1},
              .shape = &exported->shape,
              .strides = nullptr,
              .byte_offset = 0,
          },
      .manager_ctx = exported.get(),
      .deleter = DeleteExportedTensor,
  };
  PyObject* capsule = PyCapsule_New(&exported->managed, "dltensor", DeleteUnconsumedTensor);
  if (capsule == nullptr) {
    throw nb::python_error();
  }
  static_cast<void>(exported.release());
  return nb::steal(capsule);
}

}  // namespace futuretensor
