// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <string_view>

#include "futuretensor/base/status.h"

namespace futuretensor::dl {

// Bind the runtime instance that owns the caller's device context and communicator.
class DynamicLibrary {
 public:
  DynamicLibrary() = default;

  static DynamicLibrary FindLoaded(std::string_view stem);

  explicit operator bool() const { return handle_ != nullptr; }

  template <typename Function>
  Result<> Bind(Function*& function, const char* name) const {
    function = reinterpret_cast<Function*>(FindSymbol(name));
    return function != nullptr ? OkStatus() : MissingSymbol(name);
  }

  // A global interposer may own the communicator supplied by PyTorch.
  template <typename Function>
  void BindOptional(Function*& function, const char* name, bool prefer_global) const {
    void* global = prefer_global ? FindGlobalSymbol(name) : nullptr;
    function = reinterpret_cast<Function*>(global != nullptr ? global : FindSymbol(name));
  }

  static Status MissingSymbol(const char* name);

 private:
  explicit DynamicLibrary(void* handle) : handle_{handle} {}

  void* FindSymbol(const char* name) const;
  static void* FindGlobalSymbol(const char* name);

  void* handle_{nullptr};
};

}  // namespace futuretensor::dl
