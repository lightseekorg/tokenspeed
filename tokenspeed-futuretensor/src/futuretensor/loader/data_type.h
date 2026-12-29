// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <bitset>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>

#include "futuretensor/base/status.h"

namespace futuretensor {

enum class DataType : std::uint8_t {
  kF64,
  kF32,
  kF16,
  kBF16,
  kI64,
  kI32,
  kI16,
  kI8,
  kU64,
  kU32,
  kU16,
  kU8,
  kBool,
  kC64,
  kF8E4M3,
  kF8E4M3Fnuz,
  kF8E5M2,
  kF8E5M2Fnuz,
  kF8E8M0,
  // Two F4 values per byte.
  kF4,
};
inline constexpr std::size_t kDataTypeCount = static_cast<std::size_t>(DataType::kF4) + 1;
using DataTypeSet = std::bitset<kDataTypeCount>;

std::string_view DataTypeName(DataType data_type);
std::optional<DataType> DataTypeOfName(std::string_view name);
Result<DataTypeSet> SupportedDataTypes(std::span<const std::string> names);
std::size_t ItemSize(DataType data_type);

}  // namespace futuretensor
