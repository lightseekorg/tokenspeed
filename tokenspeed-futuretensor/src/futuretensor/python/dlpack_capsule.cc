// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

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

}  // namespace

// The loader owns the buffer. Only a DLPack consumer frees the descriptor.
nb::object MakeDlpackCapsule(void* data, std::size_t size, int device) {
  auto exported = std::make_unique<ExportedTensor>();
  exported->shape = static_cast<std::int64_t>(size);
  exported->managed = dlpack::ManagedTensor{
      .dl_tensor =
          dlpack::Tensor{
              .data = data,
              .device = dlpack::Device{cuda::IsHip() ? dlpack::kRocm : dlpack::kCuda, device},
              .ndim = 1,
              .dtype = dlpack::DataType{.code = dlpack::kInt, .bits = 8, .lanes = 1},
              .shape = &exported->shape,
              .strides = nullptr,
              .byte_offset = 0,
          },
      .manager_ctx = exported.get(),
      .deleter = DeleteExportedTensor,
  };
  PyObject* capsule = PyCapsule_New(&exported->managed, "dltensor", nullptr);
  if (capsule == nullptr) {
    throw nb::python_error();
  }
  static_cast<void>(exported.release());
  return nb::steal(capsule);
}

}  // namespace futuretensor
