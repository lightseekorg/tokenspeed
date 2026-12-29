// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <Python.h>
#include <nanobind/nanobind.h>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include "futuretensor/base/status.h"
#include "futuretensor/loader/load_plan.h"
#include "futuretensor/loader/tensor_index.h"

namespace futuretensor {

// Unwinding through the exception-free core would skip destructors.
template <typename Call>
auto Core(Call&& call) noexcept {
  return std::forward<Call>(call)();
}

[[noreturn]] inline void Raise(const Status& failure) {
  std::string message{failure.message()};
  if (failure.code() == StatusCode::kInvalidArgument) {
    throw std::invalid_argument(std::move(message));
  }
  if (failure.code() == StatusCode::kNotFound) {
    PyErr_SetString(PyExc_FileNotFoundError, message.c_str());
    throw nanobind::python_error();
  }
  throw std::runtime_error(std::move(message));
}

template <typename T>
T Unwrap(Result<T> result) {
  if (!result.ok()) [[unlikely]] {
    Raise(result.status());
  }
  if constexpr (!std::is_void_v<T>) {
    return *std::move(result);
  }
}

struct IndexedLoadPlan {
  const TensorIndex* index{nullptr};
  LoadPlan plan{};
};

nanobind::object MakeDlpackCapsule(void* data, std::size_t size, int device);
void RegisterIndexedLoadPlan(nanobind::module_& module);
nanobind::list PartsOfEntry(const IndexedLoadPlan& plan, std::size_t entry_index);

}  // namespace futuretensor
