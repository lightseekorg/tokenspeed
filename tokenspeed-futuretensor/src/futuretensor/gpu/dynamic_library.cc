// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/gpu/dynamic_library.h"

#include <dlfcn.h>

#include <fstream>
#include <string>

namespace futuretensor::dl {

namespace {

std::string MappingPath(std::string_view record) {
  const std::size_t slash = record.find('/');
  return slash == std::string_view::npos ? std::string{} : std::string{record.substr(slash)};
}

}  // namespace

DynamicLibrary DynamicLibrary::FindLoaded(std::string_view stem) {
  const std::string wanted = "lib" + std::string(stem) + ".so";
  std::ifstream map_entries{"/proc/self/maps"};
  for (std::string record; std::getline(map_entries, record);) {
    const std::string candidate = MappingPath(record);
    if (!candidate.contains(wanted)) {
      continue;
    }
    if (void* library = ::dlopen(candidate.c_str(), RTLD_NOLOAD | RTLD_NOW | RTLD_LOCAL)) {
      return DynamicLibrary{library};
    }
  }
  return DynamicLibrary{};
}

void* DynamicLibrary::FindSymbol(const char* name) const {
  return handle_ != nullptr ? ::dlsym(handle_, name) : nullptr;
}

Status DynamicLibrary::MissingSymbol(const char* name) { return Unavailable("Fail to find symbol={}", name); }

void* DynamicLibrary::FindGlobalSymbol(const char* name) { return ::dlsym(RTLD_DEFAULT, name); }

}  // namespace futuretensor::dl
