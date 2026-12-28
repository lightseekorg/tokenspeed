// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "futuretensor/base/status.h"
#include "futuretensor/loader/data_type.h"

namespace futuretensor {

class Fingerprint {
 public:
  void Add(std::uint64_t value);
  void Add(std::string_view text);

  const std::array<std::uint64_t, 2>& Words() const { return words_; }
  friend bool operator==(const Fingerprint&, const Fingerprint&) = default;

 private:
  // Seed the two fingerprint accumulators with distinct, fixed digits of pi on every rank.
  std::array<std::uint64_t, 2> words_{0x243f6a8885a308d3, 0x13198a2e03707344};
};

struct RowRange {
  std::string name{};
  std::int64_t begin{0};
  std::int64_t end{0};
};

struct IndexedTensor {
  std::string name{};
  DataType data_type{};
  std::vector<std::size_t> shape{};
  std::size_t file_index{0};
  std::optional<std::pair<std::size_t, std::size_t>> taken_rows{};
};

struct TensorPart {
  std::size_t tensor_index{0};
  std::size_t file_offset{0};
  std::size_t size{0};
  std::size_t first_row{0};
  std::size_t row_count{0};
};

// The fingerprint excludes rank-local row selections. All ranks must agree on partition boundaries.
struct TensorIndex {
  std::vector<std::string> paths{};
  std::vector<IndexedTensor> tensors{};
  std::vector<TensorPart> parts{};
  Fingerprint fingerprint{};
};

// Keep rows whole even when a single row exceeds row_range_part_size.
Result<TensorIndex> ReadTensorIndex(std::vector<std::string> paths, std::span<const RowRange> row_ranges,
                                    std::size_t row_range_part_size, DataTypeSet supported);

std::pair<std::size_t, std::size_t> TakenRows(const IndexedTensor& tensor, const TensorPart& part);

// Empty matching selects all whole tensors. Row ranges override the filter. Return one byte per part.
std::vector<std::uint8_t> SelectParts(const TensorIndex& index, std::span<const std::uint8_t> matching);

// Bytes this rank takes, excluding any extra rows read with the selected parts.
std::size_t SelectedSize(const TensorIndex& index, std::span<const std::uint8_t> selection);

}  // namespace futuretensor
