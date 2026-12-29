// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <fmt/format.h>
#include <unistd.h>

#include <algorithm>
#include <cstddef>
#include <filesystem>  // NOLINT(build/c++17)
#include <fstream>
#include <ios>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "futuretensor/base/status.h"
#include "futuretensor/loader/data_type.h"
#include "futuretensor/loader/load_entry.h"
#include "futuretensor/loader/load_plan.h"
#include "futuretensor/loader/tensor_index.h"

namespace futuretensor::test {

inline const DataTypeSet kEveryType = DataTypeSet{}.set();

class Files {
 public:
  Files() : directory_{std::filesystem::temp_directory_path() / fmt::format("load_plan_test.{}", ::getpid())} {
    std::filesystem::create_directory(directory_);
  }
  ~Files() { std::filesystem::remove_all(directory_); }

  std::string WriteBytes(const std::string& name, const std::string& content, std::size_t hole = 0) {
    const std::filesystem::path path = directory_ / name;
    std::ofstream{path, std::ios::binary | std::ios::trunc}.write(content.data(),
                                                                  static_cast<std::streamsize>(content.size()));
    std::filesystem::resize_file(path, content.size() + hole);
    return path.string();
  }

  std::string Write(const std::string& name, std::string header, std::size_t payload_size,
                    std::size_t header_size = 0) {
    header.resize(std::max(header.size(), header_size), ' ');
    std::string length(8, '\0');
    for (std::size_t byte = 0; byte < 8; ++byte) {
      length[byte] = static_cast<char>(header.size() >> (8 * byte));
    }
    return WriteBytes(name, length + header, payload_size);
  }

 private:
  std::filesystem::path directory_;
};

inline std::string Entry(const std::string& name, const std::string& data_type, const std::string& shape,
                         const std::string& data_offsets) {
  return fmt::format(R"("{}": {{"dtype": "{}", "shape": {}, "data_offsets": {}}})", name, data_type, shape,
                     data_offsets);
}

inline std::string ByteTensors(const std::vector<std::pair<std::string, std::size_t>>& sizes) {
  std::string entries;
  std::size_t end = 0;
  for (const auto& [name, size] : sizes) {
    entries += fmt::format("{}{}", entries.empty() ? "" : ", ",
                           Entry(name, "U8", fmt::format("[{}]", size), fmt::format("[{}, {}]", end, end + size)));
    end += size;
  }
  return "{" + entries + "}";
}

inline std::vector<std::tuple<std::size_t, std::size_t, std::size_t>> Ranges(const LoadPlan& plan) {
  std::vector<std::tuple<std::size_t, std::size_t, std::size_t>> ranges;
  for (const LoadEntry& entry : plan.entries) {
    ranges.emplace_back(entry.file_index, entry.file_offset, entry.size);
  }
  return ranges;
}

inline StatusOr<TensorIndex> Read(std::vector<std::string> paths, std::vector<RowRange> row_ranges = {},
                                  std::size_t row_range_part_size = 64) {
  return ReadTensorIndex(std::move(paths), row_ranges, row_range_part_size, kEveryType);
}

}  // namespace futuretensor::test
