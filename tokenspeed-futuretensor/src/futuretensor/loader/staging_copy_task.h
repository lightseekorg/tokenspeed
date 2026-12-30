// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>

namespace futuretensor {

struct StagingCopyTask {
  std::size_t entry_index{0};
  // Offset of the first tensor byte after page padding.
  std::size_t tensor_staging_offset{0};
  std::size_t device_offset{0};
  std::int64_t submitted_ns{0};
  bool from_mapping{false};
};

}  // namespace futuretensor
