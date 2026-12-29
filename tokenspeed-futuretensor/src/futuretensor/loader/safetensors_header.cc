// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/loader/safetensors_header.h"

#include <fcntl.h>
#include <simdjson.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "futuretensor/io/io_types.h"

namespace futuretensor {

namespace {

namespace dom = simdjson::dom;

std::string Text(simdjson::simdjson_result<dom::element> value) {
  dom::element element;
  return value.get(element) == simdjson::SUCCESS ? simdjson::to_string(element) : "null";
}

// JSON counts must be integers. Reject floating-point forms like 8.0.
std::optional<std::size_t> Count(dom::element value) {
  std::int64_t count = 0;
  if (value.get(count) != simdjson::SUCCESS || count < 0) {
    return std::nullopt;
  }
  return static_cast<std::size_t>(count);
}

std::optional<std::vector<std::size_t>> Shape(simdjson::simdjson_result<dom::element> value) {
  dom::array extents;
  if (value.get(extents) != simdjson::SUCCESS) {
    return std::nullopt;
  }
  std::vector<std::size_t> shape;
  for (const dom::element extent : extents) {
    const std::optional<std::size_t> count = Count(extent);
    if (!count) {
      return std::nullopt;
    }
    shape.push_back(*count);
  }
  return shape;
}

std::optional<std::size_t> ByteCount(const std::vector<std::size_t>& shape, std::size_t item_size) {
  std::size_t bytes = item_size;
  if (std::ranges::contains(shape, std::size_t{0})) {
    return 0;
  }
  for (const std::size_t extent : shape) {
    if (__builtin_mul_overflow(bytes, extent, &bytes)) {
      return std::nullopt;
    }
  }
  return bytes;
}

template <typename... Args>
Status InvalidFile(const std::string& path, fmt::format_string<Args...> reason, Args&&... args) {
  return InvalidArgument("Invalid safetensors file='{}': {}", path, fmt::format(reason, std::forward<Args>(args)...));
}

StatusOr<HeaderTensor> ReadTensor(const std::string& path, std::string_view name, dom::element entry,
                                  std::size_t data_begin, std::size_t file_size, DataTypeSet supported) {
  const auto field = [entry](std::string_view key) { return entry.at_key(key); };

  dom::array offsets;
  std::optional<std::size_t> begin;
  std::optional<std::size_t> end;
  if (field("data_offsets").get(offsets) == simdjson::SUCCESS && offsets.size() == 2) {
    begin = Count(offsets.at(0).value_unsafe());
    end = Count(offsets.at(1).value_unsafe());
  }
  if (!begin || !end || *begin > *end) {
    return InvalidFile(path, "invalid data_offsets={} of tensor='{}'", Text(field("data_offsets")), name);
  }
  const std::size_t size = *end - *begin;
  // Both are below 2^63, so the sum does not overflow.
  if (data_begin + *end > file_size) {
    return InvalidFile(path, "file_size={} is smaller than the payload end={} of tensor='{}'", file_size,
                       data_begin + *end, name);
  }

  std::string_view data_type_name;
  std::optional<DataType> data_type;
  if (field("dtype").get(data_type_name) == simdjson::SUCCESS) {
    data_type = DataTypeOfName(data_type_name);
  }
  if (!data_type || !supported.test(std::to_underlying(*data_type))) {
    return InvalidFile(path, "unsupported dtype='{}' of tensor='{}'",
                       data_type_name.empty() ? Text(field("dtype")) : std::string{data_type_name}, name);
  }

  std::optional<std::vector<std::size_t>> shape = Shape(field("shape"));
  if (*data_type == DataType::kF4 && shape) {
    // The header counts F4 values. Each byte holds two.
    if (shape->empty() || shape->back() % 2 != 0) {
      return InvalidFile(path, "last dimension of shape={} of F4 tensor='{}' must be even", Text(field("shape")), name);
    }
    shape->back() /= 2;
  }
  if (!shape || ByteCount(*shape, ItemSize(*data_type)) != size) {
    return InvalidFile(path, "shape={} of {} tensor='{}' does not match its {} bytes of data", Text(field("shape")),
                       DataTypeName(*data_type), name, size);
  }
  return HeaderTensor{.name = std::string{name},
                      .data_type = *data_type,
                      .shape = *std::move(shape),
                      .file_offset = data_begin + *begin,
                      .size = size};
}

Result<SafetensorsHeader> ParseSafetensorsHeader(const std::string& path, const simdjson::padded_string& text,
                                                 std::size_t data_begin, std::size_t file_size, DataTypeSet supported) {
  dom::parser parser;
  dom::element document;
  if (const simdjson::error_code error = parser.parse(text).get(document); error != simdjson::SUCCESS) {
    return InvalidFile(path, "header is not valid JSON: {}", simdjson::error_message(error));
  }
  dom::object entries;
  if (document.get(entries) != simdjson::SUCCESS) {
    return InvalidFile(path, "header is not a JSON object");
  }

  SafetensorsHeader header;
  header.tensors.reserve(entries.size());
  for (const dom::key_value_pair entry : entries) {
    if (entry.key != "__metadata__") {
      StatusOr<HeaderTensor> tensor = ReadTensor(path, entry.key, entry.value, data_begin, file_size, supported);
      if (!tensor.ok()) {
        return tensor.status();
      }
      header.tensors.push_back(*std::move(tensor));
      continue;
    }
    if (entry.value.is_null()) {
      continue;
    }
    dom::object file_metadata;
    if (entry.value.get(file_metadata) != simdjson::SUCCESS) {
      return InvalidFile(path, "__metadata__ is not a JSON object");
    }
    dom::element format;
    if (file_metadata.at_key("format").get(format) == simdjson::SUCCESS) {
      std::string_view name;
      header.format = format.get(name) == simdjson::SUCCESS ? std::string{name} : simdjson::to_string(format);
    }
  }
  return header;
}

bool ReadAt(int fd, char* data, std::size_t size, std::size_t offset) {
  while (size != 0) {
    const ssize_t count = ::pread(fd, data, size, static_cast<off_t>(offset));
    if (count < 0 && errno == EINTR) {
      continue;
    }
    if (count <= 0) {
      return false;
    }
    data += count;
    size -= static_cast<std::size_t>(count);
    offset += static_cast<std::size_t>(count);
  }
  return true;
}

}  // namespace

Result<SafetensorsHeader> ReadSafetensorsHeader(const std::string& path, DataTypeSet supported) {
  const UniqueFd file{::open(path.c_str(), O_RDONLY | O_CLOEXEC)};
  struct stat info {};
  if (!file || ::fstat(file.Get(), &info) != 0) {
    return Status{errno == ENOENT ? StatusCode::kNotFound : StatusCode::kUnavailable,
                  fmt::format("Fail to open '{}': {}", path, std::generic_category().message(errno))};
  }
  const auto file_size = static_cast<std::size_t>(info.st_size);

  std::array<char, 8> length_field{};
  if (file_size < length_field.size()) {
    return InvalidFile(path, "file_size={} does not cover the 8-byte metadata size prefix", file_size);
  }
  if (!ReadAt(file.Get(), length_field.data(), length_field.size(), 0)) {
    return Unavailable("Fail to read header length from '{}'", path);
  }
  std::uint64_t header_size = 0;
  for (std::size_t byte = length_field.size(); byte-- > 0;) {
    header_size = header_size << 8U | static_cast<std::uint8_t>(length_field[byte]);
  }
  if (header_size > kMaxHeaderSize) {
    return InvalidFile(path, "header_size={} exceeds max={}", header_size, kMaxHeaderSize);
  }
  const std::size_t data_begin = length_field.size() + header_size;
  if (data_begin > file_size) {
    return InvalidFile(path, "file_size={} is smaller than header_end={}", file_size, data_begin);
  }
  simdjson::padded_string text{header_size};
  if (!ReadAt(file.Get(), text.data(), header_size, length_field.size())) {
    return Unavailable("Fail to read header from '{}'", path);
  }
  return ParseSafetensorsHeader(path, text, data_begin, file_size, supported);
}

}  // namespace futuretensor
