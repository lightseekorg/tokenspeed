// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/loader/tensor_index.h"

#include <absl/container/flat_hash_map.h>
#include <fmt/ranges.h>

#include <algorithm>
#include <atomic>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "futuretensor/base/assert.h"
#include "futuretensor/loader/safetensors_header.h"

namespace futuretensor {

namespace {

// Keep the SplitMix64 multipliers and shifts together for the same mixing on every rank.
std::uint64_t Mix(std::uint64_t value) {
  value = (value ^ (value >> 30U)) * 0xbf58476d1ce4e5b9;
  value = (value ^ (value >> 27U)) * 0x94d049bb133111eb;
  return value ^ (value >> 31U);
}

Result<std::vector<SafetensorsHeader>> ReadHeaders(const std::vector<std::string>& paths, DataTypeSet supported) {
  std::vector<StatusOr<SafetensorsHeader>> read(paths.size(), Internal("Not read"));
  {
    std::atomic<std::size_t> next_file{0};
    std::vector<std::jthread> readers;
    // Bound the number of threads and open files when reading many shards.
    for (std::size_t reader = 0; reader < std::min<std::size_t>(16, paths.size()); ++reader) {
      readers.emplace_back([&] {
        for (std::size_t file = next_file++; file < paths.size(); file = next_file++) {
          read[file] = ReadSafetensorsHeader(paths[file], supported);
        }
      });
    }
  }
  std::vector<SafetensorsHeader> headers;
  headers.reserve(paths.size());
  for (StatusOr<SafetensorsHeader>& header : read) {
    if (!header.ok()) {
      return header.status();
    }
    headers.push_back(*std::move(header));
  }
  return headers;
}

Status PrepareIndex(TensorIndex& index, std::span<SafetensorsHeader> headers) {
  const std::size_t tensor_count = std::ranges::fold_left(
      headers, std::size_t{0},
      [](std::size_t count, const SafetensorsHeader& header) { return count + header.tensors.size(); });
  // Drop name views before moving names out of the headers.
  absl::flat_hash_map<std::string_view, std::size_t> file_by_name;
  file_by_name.reserve(tensor_count);
  for (std::size_t file_index = 0; file_index < headers.size(); ++file_index) {
    SafetensorsHeader& header = headers[file_index];
    const std::string& path = index.paths[file_index];
    if (header.format != "pt") {
      return InvalidArgument("Unsupported format='{}' in '{}', only pt is supported", header.format, path);
    }
    std::ranges::stable_sort(header.tensors, {}, [](const HeaderTensor& tensor) {
      return std::pair{tensor.file_offset, tensor.file_offset + tensor.size};
    });
    const auto gap =
        std::ranges::adjacent_find(header.tensors, [](const HeaderTensor& left, const HeaderTensor& right) {
          return left.file_offset + left.size != right.file_offset;
        });
    if (gap != header.tensors.end()) {
      return InvalidArgument("data_offsets of tensors in '{}' are not contiguous", path);
    }
    for (const HeaderTensor& tensor : header.tensors) {
      const auto [found, is_new] = file_by_name.try_emplace(tensor.name, file_index);
      if (!is_new) {
        return InvalidArgument("Duplicate tensor='{}' in '{}' and '{}'", tensor.name, index.paths[found->second], path);
      }
    }
    index.fingerprint.Add(header.tensors.size());
  }

  index.tensors.reserve(tensor_count);
  index.parts.reserve(tensor_count);
  return OkStatus();
}

Status AppendRowParts(TensorIndex& index, const HeaderTensor& tensor, const RowRange& rows,
                      std::size_t row_range_part_size) {
  if (tensor.shape.empty() || rows.begin < 0 || rows.begin > rows.end ||
      static_cast<std::size_t>(rows.end) > tensor.shape[0]) {
    return InvalidArgument("Invalid row range=({}, {}) for tensor='{}' with shape=[{}]", rows.begin, rows.end,
                           tensor.name, fmt::join(tensor.shape, ", "));
  }
  const std::size_t tensor_index = index.tensors.size();
  const std::size_t row_count = tensor.shape[0];
  const std::size_t row_size = tensor.size / std::max<std::size_t>(row_count, 1);
  const std::size_t rows_per_part = std::max<std::size_t>(row_range_part_size / std::max<std::size_t>(row_size, 1), 1);
  for (std::size_t first_row = 0; first_row < row_count; first_row += rows_per_part) {
    const std::size_t part_rows = std::min(rows_per_part, row_count - first_row);
    index.parts.push_back(TensorPart{.tensor_index = tensor_index,
                                     .file_offset = tensor.file_offset + first_row * row_size,
                                     .size = part_rows * row_size,
                                     .first_row = first_row,
                                     .row_count = part_rows});
  }
  return OkStatus();
}

}  // namespace

void Fingerprint::Add(std::uint64_t value) {
  words_[0] = Mix(words_[0] ^ value);
  // The golden-ratio increment moves the second accumulator off zero even for a zero input.
  words_[1] = Mix(words_[1] + value) + 0x9e3779b97f4a7c15;
}

void Fingerprint::Add(std::string_view text) {
  Add(text.size());
  for (std::size_t begin = 0; begin < text.size(); begin += 8) {
    std::uint64_t word = 0;
    for (const char byte : text.substr(begin, 8)) {
      word = word << 8U | static_cast<std::uint8_t>(byte);
    }
    Add(word);
  }
}

Result<TensorIndex> ReadTensorIndex(std::vector<std::string> paths, std::span<const RowRange> row_ranges,
                                    std::size_t row_range_part_size, DataTypeSet supported) {
  std::vector<SafetensorsHeader> headers = co_await ReadHeaders(paths, supported);

  std::unordered_map<std::string_view, const RowRange*> rows_by_name;
  for (const RowRange& rows : row_ranges) {
    rows_by_name[rows.name] = &rows;
  }
  TensorIndex index{.paths = std::move(paths)};
  index.fingerprint.Add(row_range_part_size);
  co_await PrepareIndex(index, headers);

  for (std::size_t file_index = 0; file_index < headers.size(); ++file_index) {
    for (HeaderTensor& tensor : headers[file_index].tensors) {
      index.fingerprint.Add(tensor.name);
      index.fingerprint.Add(std::to_underlying(tensor.data_type));
      index.fingerprint.Add(tensor.shape.size());
      for (const std::size_t extent : tensor.shape) {
        index.fingerprint.Add(extent);
      }
      index.fingerprint.Add(tensor.file_offset);
      index.fingerprint.Add(tensor.size);
      const auto rows = rows_by_name.empty() ? rows_by_name.end() : rows_by_name.find(tensor.name);
      index.fingerprint.Add(rows != rows_by_name.end());

      if (rows == rows_by_name.end()) {
        const std::size_t tensor_index = index.tensors.size();
        index.parts.push_back(
            TensorPart{.tensor_index = tensor_index, .file_offset = tensor.file_offset, .size = tensor.size});
      } else {
        co_await AppendRowParts(index, tensor, *rows->second, row_range_part_size);
      }
      index.tensors.push_back(IndexedTensor{.name = std::move(tensor.name),
                                            .data_type = tensor.data_type,
                                            .shape = std::move(tensor.shape),
                                            .file_index = file_index});
      if (rows != rows_by_name.end()) {
        index.tensors.back().taken_rows = {static_cast<std::size_t>(rows->second->begin),
                                           static_cast<std::size_t>(rows->second->end)};
        rows_by_name.erase(rows);
      }
    }
  }
  if (!rows_by_name.empty()) {
    const std::string_view missing =
        std::ranges::min_element(rows_by_name, {}, [](const auto& rows) { return rows.first; })->first;
    co_return InvalidArgument("Unknown tensor='{}' in row_ranges", missing);
  }
  co_return index;
}

std::pair<std::size_t, std::size_t> TakenRows(const IndexedTensor& tensor, const TensorPart& part) {
  Assert(tensor.taken_rows.has_value(), "Tensor is not loaded by rows");
  return {std::max(tensor.taken_rows->first, part.first_row),
          std::min(tensor.taken_rows->second, part.first_row + part.row_count)};
}

std::vector<std::uint8_t> SelectParts(const TensorIndex& index, std::span<const std::uint8_t> matching) {
  Assert(matching.empty() || matching.size() == index.tensors.size(), "Expected one filter byte per tensor");
  std::vector<std::uint8_t> selection(index.parts.size());
  std::ranges::transform(index.parts, selection.begin(), [&](const TensorPart& part) {
    const IndexedTensor& tensor = index.tensors[part.tensor_index];
    if (tensor.taken_rows) {
      const auto [first, last] = TakenRows(tensor, part);
      return first < last;
    }
    return matching.empty() || matching[part.tensor_index] != 0;
  });
  return selection;
}

std::size_t SelectedSize(const TensorIndex& index, std::span<const std::uint8_t> selection) {
  Assert(selection.size() == index.parts.size(), "Expected one selection byte per part");
  std::size_t size = 0;
  for (std::size_t part_index = 0; part_index < index.parts.size(); ++part_index) {
    if (selection[part_index] == 0) {
      continue;
    }
    const TensorPart& part = index.parts[part_index];
    const IndexedTensor& tensor = index.tensors[part.tensor_index];
    if (!tensor.taken_rows) {
      size += part.size;
      continue;
    }
    const auto [first, last] = TakenRows(tensor, part);
    if (first < last) {
      size += (last - first) * (part.size / part.row_count);
    }
  }
  return size;
}

}  // namespace futuretensor
