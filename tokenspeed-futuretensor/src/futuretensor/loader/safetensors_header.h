// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "futuretensor/base/status.h"
#include "futuretensor/loader/data_type.h"

namespace futuretensor {

// The limit of the safetensors library.
inline constexpr std::size_t kMaxHeaderSize = 100'000'000;

struct HeaderTensor {
  std::string name{};
  DataType data_type{};
  // Shape in elements after packing F4 pairs into bytes.
  std::vector<std::size_t> shape{};
  std::size_t file_offset{0};
  std::size_t size{0};
};

struct SafetensorsHeader {
  std::vector<HeaderTensor> tensors{};
  // Defaults to pt when the metadata omits the format.
  std::string format{"pt"};
};

Result<SafetensorsHeader> ReadSafetensorsHeader(const std::string& path, DataTypeSet supported);

}  // namespace futuretensor
