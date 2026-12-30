// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/loader/tensor_index.h"

#include <algorithm>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

#include "base/test_macros.h"
#include "loader/load_plan_test_helpers.h"

namespace futuretensor::test {

namespace {

std::vector<std::string> Names(const TensorIndex& index) {
  std::vector<std::string> names;
  std::ranges::transform(index.tensors, std::back_inserter(names), &IndexedTensor::name);
  return names;
}

}  // namespace

CATCH_TEST_CASE("TensorIndexTest.TensorsAreInFileOrderThenOffsetOrder") {
  Files files;
  const std::string second =
      files.Write("b.safetensors",
                  "{" + Entry("late", "U8", "[4]", "[8, 12]") + ", " + Entry("none", "F32", "[0, 7]", "[8, 8]") + ", " +
                      Entry("early", "I32", "[2]", "[0, 8]") + "}",
                  12, 248);
  const std::string empty = files.Write("empty.safetensors", "{}", 24, 120);
  const std::string first = files.Write("a.safetensors", ByteTensors({{"x", 24}}), 24, 248);
  StatusOr<TensorIndex> index = Read({first, second, empty});
  CATCH_INFO(index.status().message());
  CATCH_REQUIRE(index.ok());
  CATCH_CHECK(Names(*index) == (std::vector<std::string>{"x", "early", "none", "late"}));
  const LoadPlan plan = MakeLoadPlan(*index, SelectParts(*index, {}), 1);
  CATCH_CHECK(Ranges(plan) == (std::vector<std::tuple<std::size_t, std::size_t, std::size_t>>{
                                  {0, 256, 24}, {1, 256, 8}, {1, 264, 0}, {1, 264, 4}}));
  CATCH_CHECK(plan.first_parts == (std::vector<std::size_t>{0, 1, 2, 3, 4}));
}

CATCH_TEST_CASE("TensorIndexTest.FilesThatDoNotGoTogetherAreRejected") {
  Files files;
  const auto message = [](std::vector<std::string> paths) {
    const StatusOr<TensorIndex> index = Read(std::move(paths));
    CATCH_CHECK(index.status().code() == StatusCode::kInvalidArgument);
    return std::string{index.status().message()};
  };
  const std::string flax = files.Write("flax.safetensors", R"({"__metadata__": {"format": "flax"}})", 0);
  CATCH_CHECK(message({flax}) == fmt::format("Unsupported format='flax' in '{}', only pt is supported", flax));

  const std::string gap = files.Write(
      "gap.safetensors", "{" + Entry("a", "U8", "[4]", "[0, 4]") + ", " + Entry("b", "U8", "[4]", "[6, 10]") + "}", 10);
  CATCH_CHECK(message({gap}) == fmt::format("data_offsets of tensors in '{}' are not contiguous", gap));

  const std::string first = files.Write("a.safetensors", ByteTensors({{"weight", 4}}), 4);
  const std::string second = files.Write("b.safetensors", ByteTensors({{"weight", 4}}), 4);
  CATCH_CHECK(message({first, second}) == fmt::format("Duplicate tensor='weight' in '{}' and '{}'", first, second));
  const std::string twice = files.Write(
      "twice.safetensors", "{" + Entry("w", "U8", "[4]", "[0, 4]") + ", " + Entry("w", "U8", "[4]", "[4, 8]") + "}", 8);
  CATCH_CHECK(message({twice}) == fmt::format("Duplicate tensor='w' in '{}' and '{}'", twice, twice));

  const std::string missing = (std::filesystem::path{first}.parent_path() / "missing.safetensors").string();
  const StatusOr<TensorIndex> index = Read({first, missing});
  CATCH_CHECK(index.status().code() == StatusCode::kNotFound);
  CATCH_CHECK(index.status().message() == fmt::format("Fail to open '{}': No such file or directory", missing));
}

CATCH_TEST_CASE("TensorIndexTest.TableIsCutIntoTheSamePartsWhateverRowsAreTaken") {
  Files files;
  const std::string path = files.Write(
      "table.safetensors",
      "{" + Entry("table", "I16", "[9, 12]", "[0, 216]") + ", " + Entry("bias", "U8", "[8]", "[216, 224]") + "}", 224,
      248);
  const std::vector<std::tuple<std::size_t, std::size_t, std::size_t>> parts{{0, 256, 48}, {0, 304, 48}, {0, 352, 48},
                                                                             {0, 400, 48}, {0, 448, 24}, {0, 472, 8}};
  const std::vector<std::tuple<std::int64_t, std::int64_t, std::vector<std::uint8_t>>> taken{
      {0, 9, {1, 1, 1, 1, 1, 0}}, {2, 4, {0, 1, 0, 0, 0, 0}}, {3, 5, {0, 1, 1, 0, 0, 0}}, {7, 7, {0, 0, 0, 0, 0, 0}}};
  const StatusOr<TensorIndex> whole = Read({path});
  CATCH_REQUIRE(whole.ok());
  for (const auto& [begin, end, selection] : taken) {
    const StatusOr<TensorIndex> index = Read({path}, {{"table", begin, end}});
    CATCH_INFO(index.status().message());
    CATCH_REQUIRE(index.ok());
    const std::vector<std::uint8_t> nothing(index->tensors.size(), 0);
    CATCH_CHECK(SelectParts(*index, nothing) == selection);
    CATCH_CHECK(SelectedSize(*index, selection) == static_cast<std::size_t>(end - begin) * 12 * sizeof(std::int16_t));
    CATCH_CHECK(Ranges(MakeLoadPlan(*index, SelectParts(*index, {}), 1)) == parts);
    CATCH_CHECK(index->fingerprint == Read({path}, {{"table", 0, 9}})->fingerprint);
    CATCH_CHECK(index->fingerprint != whole->fingerprint);
    CATCH_CHECK(index->fingerprint != Read({path}, {{"table", begin, end}}, 128)->fingerprint);
  }
  const StatusOr<TensorIndex> index = Read({path}, {{"table", 3, 5}});
  CATCH_CHECK(TakenRows(index->tensors[0], index->parts[1]) == (std::pair<std::size_t, std::size_t>{3, 4}));
  CATCH_CHECK(TakenRows(index->tensors[0], index->parts[2]) == (std::pair<std::size_t, std::size_t>{4, 5}));

  for (const auto& [begin, end] : std::vector<std::pair<std::int64_t, std::int64_t>>{{-1, 3}, {5, 4}, {0, 10}}) {
    CATCH_CHECK(Read({path}, {{"table", begin, end}}).status().message() ==
                fmt::format("Invalid row range=({}, {}) for tensor='table' with shape=[9, 12]", begin, end));
  }
  CATCH_CHECK(Read({path}, {{"missing", 0, 1}, {"absent", 0, 1}}).status().message() ==
              "Unknown tensor='absent' in row_ranges");
}

CATCH_TEST_CASE("TensorIndexTest.FingerprintTellsFilesApartAndRowRangesByName") {
  Files files;
  const std::string path = files.Write("a.safetensors", ByteTensors({{"a", 8}, {"x", 8}, {"b", 8}}), 24, 248);
  const Fingerprint fingerprint = Read({path})->fingerprint;
  CATCH_CHECK(Read({path})->fingerprint == fingerprint);
  CATCH_CHECK(Read({path}, {{"x", 0, 8}})->fingerprint != fingerprint);
  for (const std::string& other :
       {ByteTensors({{"a", 8}, {"x", 8}, {"c", 8}}), ByteTensors({{"a", 8}, {"x", 4}, {"b", 12}}),
        "{" + Entry("a", "U8", "[8]", "[0, 8]") + ", " + Entry("x", "I8", "[8]", "[8, 16]") + ", " +
            Entry("b", "U8", "[8]", "[16, 24]") + "}",
        "{" + Entry("a", "U8", "[8]", "[0, 8]") + ", " + Entry("x", "U8", "[2, 4]", "[8, 16]") + ", " +
            Entry("b", "U8", "[8]", "[16, 24]") + "}"}) {
    CATCH_INFO(other);
    CATCH_CHECK(Read({files.Write("other.safetensors", other, 24, 248)})->fingerprint != fingerprint);
  }
  const std::string head = files.Write("head.safetensors", ByteTensors({{"a", 8}}), 8, 248);
  const std::string tail = files.Write("tail.safetensors", ByteTensors({{"x", 8}, {"b", 8}}), 16, 248);
  const std::string long_head = files.Write("long_head.safetensors", ByteTensors({{"a", 8}, {"x", 8}}), 16, 248);
  const std::string short_tail = files.Write("short_tail.safetensors", ByteTensors({{"b", 8}}), 8, 248);
  CATCH_CHECK(Read({head, tail})->fingerprint != Read({long_head, short_tail})->fingerprint);
}

}  // namespace futuretensor::test
