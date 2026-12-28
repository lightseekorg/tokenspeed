// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/loader/safetensors_header.h"

#include <string>
#include <vector>

#include "base/test_macros.h"
#include "loader/load_plan_test_helpers.h"

namespace futuretensor::test {

CATCH_TEST_CASE("SafetensorsHeaderTest.FileThatItsHeaderDoesNotDescribeIsRejectedWithItsPath") {
  Files files;
  const std::string last = ", " + Entry("last", "I16", "[2, 2]", "[8, 16]") + "}";
  struct Rejected {
    std::string what;
    std::string header;
    std::size_t payload_size;
    std::string reason;
  };
  const std::vector<Rejected> rejected{
      {"payload cut short", "{" + Entry("only", "U8", "[9]", "[0, 9]") + "}", 8, "payload end"},
      {"offsets reversed", "{" + Entry("only", "U8", "[1]", "[5, 4]") + "}", 0, "invalid data_offsets=[5,4]"},
      {"negative offset", "{" + Entry("early", "U8", "[8]", "[-8, 0]") + last, 16, "invalid data_offsets"},
      {"fractional offset", "{" + Entry("real", "U8", "[8]", "[0, 8.0]") + last, 16, "invalid data_offsets"},
      {"one offset", "{" + Entry("half", "U8", "[8]", "[0]") + last, 16, "invalid data_offsets"},
      {"no offsets", R"({"bare": {"dtype": "U8", "shape": [8]})" + last, 16, "invalid data_offsets=null"},
      {"entry is not an object", R"({"flat": 8)" + last, 16, "invalid data_offsets=null"},
      {"unknown dtype", "{" + Entry("odd", "I128", "[8]", "[0, 8]") + last, 16,
       "unsupported dtype='I128' of tensor='odd'"},
      {"bytes do not fill the shape", "{" + Entry("wide", "F64", "[2]", "[0, 8]") + last, 16, "does not match"},
      {"shape is not a list", "{" + Entry("flat", "U8", "8", "[0, 8]") + last, 16, "does not match"},
      {"negative extent", "{" + Entry("inside out", "U8", "[-2, -4]", "[0, 8]") + last, 16, "does not match"},
      {"element count overflows", "{" + Entry("vast", "U8", "[4294967296, 4294967296, 4294967296]", "[0, 8]") + last,
       16, "does not match"},
      {"odd count of four-bit values", "{" + Entry("nibbles", "F4", "[3, 5]", "[0, 8]") + last, 16, "last dimension"},
      {"header is a list", R"(["last"])", 0, "header is not a JSON object"},
      {"metadata is a string", R"({"__metadata__": "format=pt"})", 0, "__metadata__ is not a JSON object"},
      {"header is cut short", R"({"a": )", 0, "header is not valid JSON"},
      {"text after the header", "{} {}", 0, "header is not valid JSON"},
  };
  const auto expect_rejected = [](const std::string& what, const std::string& path, const std::string& reason) {
    const StatusOr<SafetensorsHeader> header = ReadSafetensorsHeader(path, kEveryType);
    CATCH_INFO(what);
    CATCH_CHECK_FALSE(header.ok());
    if (header.ok()) {
      return;
    }
    CATCH_INFO(header.status().message());
    CATCH_CHECK(header.status().code() == StatusCode::kInvalidArgument);
    CATCH_CHECK(header.status().message().starts_with(fmt::format("Invalid safetensors file='{}': ", path)));
    CATCH_CHECK(header.status().message().find(reason) != std::string_view::npos);
  };
  for (const Rejected& file : rejected) {
    expect_rejected(file.what, files.Write("broken.safetensors", file.header, file.payload_size), file.reason);
  }
  expect_rejected("shorter than the length field", files.WriteBytes("short.safetensors", std::string(7, '\0')),
                  "8-byte metadata size prefix");
  expect_rejected("shorter than its header",
                  files.WriteBytes("short.safetensors", std::string{"\x28\0\0\0\0\0\0\0{\"a\":", 13}),
                  "smaller than header_end=48");
  expect_rejected("header beyond the limit of safetensors",
                  files.WriteBytes("vast.safetensors", std::string{"\x01\xe1\xf5\x05\0\0\0\0", 8}, 100'000'001),
                  "header_size=100000001 exceeds max=100000000");

  const DataTypeSet without_bfloat16 = DataTypeSet{kEveryType}.reset(std::to_underlying(DataType::kBF16));
  const std::string path = files.Write("half.safetensors", "{" + Entry("half", "BF16", "[4]", "[0, 8]") + "}", 8);
  CATCH_CHECK(ReadSafetensorsHeader(path, kEveryType).ok());
  CATCH_CHECK(ReadSafetensorsHeader(path, without_bfloat16).status().message().find("unsupported dtype='BF16'") !=
              std::string_view::npos);
}

CATCH_TEST_CASE("SafetensorsHeaderTest.TensorsAreReadWithTheShapeOfTheirElements") {
  Files files;
  const std::string path = files.Write(
      "exact.safetensors",
      "{" + Entry("first", "I8", "[3]", "[0, 3]") + ", " + Entry("nibbles", "F4", "[2, 6]", "[3, 9]") + ", " +
          Entry(R"(sc\u0061lar)", "F16", "[]", "[9, 11]") + R"(, "__metadata__": {"format": "pt", "note": "kept"}})",
      11, 504);
  StatusOr<SafetensorsHeader> header = ReadSafetensorsHeader(path, kEveryType);
  CATCH_INFO(header.status().message());
  CATCH_REQUIRE(header.ok());
  CATCH_CHECK(header->format == "pt");
  CATCH_REQUIRE(header->tensors.size() == 3U);
  CATCH_CHECK(header->tensors[0].name == "first");
  CATCH_CHECK(header->tensors[0].data_type == DataType::kI8);
  CATCH_CHECK(header->tensors[0].file_offset == 512U);
  CATCH_CHECK(header->tensors[1].shape == (std::vector<std::size_t>{2, 3}));
  CATCH_CHECK(header->tensors[1].size == 6U);
  CATCH_CHECK(header->tensors[2].name == "scalar");
  CATCH_CHECK(header->tensors[2].shape.empty());
}

}  // namespace futuretensor::test
