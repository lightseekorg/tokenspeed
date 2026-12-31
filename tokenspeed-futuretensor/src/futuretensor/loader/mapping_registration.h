// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <initializer_list>
#include <optional>

#include "futuretensor/base/alignment.h"
#include "futuretensor/base/status.h"
#include "futuretensor/gpu/cuda.h"

namespace futuretensor {

// Some devices require the read-only flag for file mappings. Others reject it.
inline StatusOr<std::optional<unsigned>> ProbeMappingRegistration(const cuda::Api& api, const char* mapping) {
  // A runtime without host registration cannot pin file mappings, so every tensor is copied through staging.
  if (api.host_register == nullptr || api.host_unregister == nullptr) {
    return std::nullopt;
  }
  char* page = const_cast<char*>(mapping);
  for (const unsigned flags : {cuda::kHostRegisterDefault, cuda::kHostRegisterReadOnly}) {
    if (api.host_register(page, PageSize(), flags) == cuda::kSuccess) {
      if (auto unpinned = cuda::Check(api.host_unregister(page), "cudaHostUnregister"); !unpinned.ok()) {
        return unpinned.status();
      }
      return std::optional{flags};
    }
    // Do not leave a failed probe as the caller's next runtime error.
    api.get_last_error();
  }
  return std::nullopt;
}

}  // namespace futuretensor
