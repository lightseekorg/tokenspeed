// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/loader/data_type.h"

#include <algorithm>
#include <array>
#include <string>
#include <utility>

namespace futuretensor {

namespace {

struct DataTypeTraits {
  std::string_view name;
  std::size_t item_size;
};

constexpr std::array<DataTypeTraits, kDataTypeCount> kDataTypes{{
    {"F64", 8},     {"F32", 4},         {"F16", 2},     {"BF16", 2},        {"I64", 8},     {"I32", 4},  {"I16", 2},
    {"I8", 1},      {"U64", 8},         {"U32", 4},     {"U16", 2},         {"U8", 1},      {"BOOL", 1}, {"C64", 8},
    {"F8_E4M3", 1}, {"F8_E4M3FNUZ", 1}, {"F8_E5M2", 1}, {"F8_E5M2FNUZ", 1}, {"F8_E8M0", 1}, {"F4", 1},
}};

}  // namespace

std::string_view DataTypeName(DataType data_type) { return kDataTypes[std::to_underlying(data_type)].name; }

std::optional<DataType> DataTypeOfName(std::string_view name) {
  const auto type = std::ranges::find(kDataTypes, name, &DataTypeTraits::name);
  if (type == kDataTypes.end()) {
    return std::nullopt;
  }
  return static_cast<DataType>(type - kDataTypes.begin());
}

Result<DataTypeSet> SupportedDataTypes(std::span<const std::string> names) {
  DataTypeSet supported;
  for (const std::string& name : names) {
    const std::optional<DataType> data_type = DataTypeOfName(name);
    if (!data_type) {
      return InvalidArgument("Unknown dtype='{}'", name);
    }
    supported.set(std::to_underlying(*data_type));
  }
  return supported;
}

std::size_t ItemSize(DataType data_type) { return kDataTypes[std::to_underlying(data_type)].item_size; }

}  // namespace futuretensor
