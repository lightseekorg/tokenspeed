// Copyright (c) 2026 LightSeek Foundation
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "death_test.h"
#include "scheduler_test.h"
#include <spdlog/sinks/stdout_sinks.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

#include "utils.h"

namespace tokenspeed::test {
namespace {

// The checks fail out of line; a failure must still name the caller's
// location, not the helper's.

TEST_CASE("ChecksTest.AFailedAssertThrowsWithTheCallersLocation") {
    const auto line = __LINE__ + 2;
    try {
        _assert(false, "the table is too short");
        FAIL("a failed check throws");
    } catch (const std::runtime_error& error) {
        const std::string what = error.what();
        const std::string prefix =
            std::string("the table is too short at ") + __FILE__ + ":" + std::to_string(line) + " in ";
        INFO(what);
        CHECK(what == prefix + SourceLocation::current().function_name());
    }
}

void TriggerFatalCheck() {
    // The default logger writes to stdout. The death test reads stderr.
    spdlog::set_default_logger(spdlog::stderr_logger_mt("fatal-check-test"));
    FatalCheck(false, "the pool is corrupt");
}

TEST_CASE("ChecksDeathTest.AFailedFatalCheckAbortsWithTheCallersLocation") {
    scheduler_test::CheckDeath(
        TriggerFatalCheck,
        "Fatal check failed: the pool is corrupt at .*test_utils\\.cpp:[0-9]+ in .*TriggerFatalCheck");
}

TEST_CASE("CeilDivTest.StaysExactUpToInt32Max") {
    constexpr std::int32_t kInt32Max = std::numeric_limits<std::int32_t>::max();
    CHECK(CeilDiv(0, 64) == 0);
    CHECK(CeilDiv(1, 64) == 1);
    CHECK(CeilDiv(64, 64) == 1);
    CHECK(CeilDiv(65, 64) == 2);
    CHECK(CeilDiv(kInt32Max, 1024) == 2097152);
    CHECK(CeilDiv(kInt32Max - 1022, 1024) == 2097152);
    CHECK(CeilDiv(kInt32Max - 1023, 1024) == 2097151);
    CHECK(CeilDiv(kInt32Max, kInt32Max) == 1);
    CHECK(CeilDiv(kInt32Max, 1) == kInt32Max);
}

TEST_CASE("CeilDivTest.StaysExactUpToInt64MaxAndSizeMax") {
    constexpr std::int64_t kInt64Max = std::numeric_limits<std::int64_t>::max();
    CHECK(CeilDiv(std::int64_t{0}, std::int64_t{64}) == 0);
    CHECK(CeilDiv(std::int64_t{1}, std::int64_t{64}) == 1);
    CHECK(CeilDiv(std::int64_t{64}, std::int64_t{64}) == 1);
    CHECK(CeilDiv(std::int64_t{65}, std::int64_t{64}) == 2);
    CHECK(CeilDiv(kInt64Max, kInt64Max) == 1);
    CHECK(CeilDiv(kInt64Max, std::int64_t{1}) == kInt64Max);
    CHECK(CeilDiv(kInt64Max, std::int64_t{2}) == (kInt64Max / 2) + 1);

    constexpr std::size_t kSizeMax = std::numeric_limits<std::size_t>::max();
    CHECK(CeilDiv(std::size_t{0}, std::size_t{16}) == std::size_t{0});
    CHECK(CeilDiv(std::size_t{1}, std::size_t{16}) == std::size_t{1});
    CHECK(CeilDiv(std::size_t{16}, std::size_t{16}) == std::size_t{1});
    CHECK(CeilDiv(std::size_t{17}, std::size_t{16}) == std::size_t{2});
    CHECK(CeilDiv(kSizeMax, kSizeMax) == std::size_t{1});
    CHECK(CeilDiv(kSizeMax, std::size_t{1}) == kSizeMax);
    CHECK(CeilDiv(kSizeMax, std::size_t{16}) == (kSizeMax / 16) + 1);
}

TEST_CASE("CheckedInt32Test.NarrowsInRangeAndThrowsPastIt") {
    CHECK(CheckedInt32(std::int64_t{std::numeric_limits<std::int32_t>::max()}) ==
          std::numeric_limits<std::int32_t>::max());
    CHECK(CheckedInt32(std::int64_t{std::numeric_limits<std::int32_t>::min()}) ==
          std::numeric_limits<std::int32_t>::min());
    CHECK_THROWS_AS((void)CheckedInt32(std::int64_t{1} << 31), std::runtime_error);
    CHECK_THROWS_AS((void)CheckedInt32(-(std::int64_t{1} << 31) - 1), std::runtime_error);
}

}  // namespace
}  // namespace tokenspeed::test
