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

#include <gtest/gtest.h>
#include <spdlog/sinks/stdout_sinks.h>

#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "core/token_container.h"
#include "fsm/states.h"
#include "scheduler/scheduler.h"
#include "utils.h"

namespace tokenspeed::test {
namespace {

// The checks fail out of line; a failure must still name the caller's
// location, not the helper's.

TEST(ChecksTest, AFailedAssertThrowsWithTheCallersLocation) {
    const auto line = __LINE__ + 2;
    try {
        _assert(false, "the table is too short");
        FAIL() << "a failed check throws";
    } catch (const std::runtime_error& error) {
        const std::string what = error.what();
        const std::string prefix =
            std::string("the table is too short at ") + __FILE__ + ":" + std::to_string(line) + " in ";
        EXPECT_EQ(what.rfind(prefix, 0), 0U) << what;
        EXPECT_NE(what.find("TestBody"), std::string::npos) << what;
    }
}

TEST(ChecksDeathTest, AFailedFatalCheckAbortsWithTheCallersLocation) {
    EXPECT_DEATH(
        {
            // The default logger writes to stdout; the death test reads stderr.
            spdlog::set_default_logger(spdlog::stderr_logger_mt("fatal-check-test"));
            FatalCheck(false, "the pool is corrupt");
        },
        "Fatal check failed: the pool is corrupt at .*test_utils\\.cpp:[0-9]+ in .*TestBody");
}

TEST(CeilDivTest, StaysExactUpToInt32Max) {
    constexpr std::int32_t kInt32Max = std::numeric_limits<std::int32_t>::max();
    EXPECT_EQ(CeilDiv(0, 64), 0);
    EXPECT_EQ(CeilDiv(1, 64), 1);
    EXPECT_EQ(CeilDiv(64, 64), 1);
    EXPECT_EQ(CeilDiv(65, 64), 2);
    EXPECT_EQ(CeilDiv(kInt32Max, 1024), 2097152);
    EXPECT_EQ(CeilDiv(kInt32Max - 1022, 1024), 2097152);
    EXPECT_EQ(CeilDiv(kInt32Max - 1023, 1024), 2097151);
    EXPECT_EQ(CeilDiv(kInt32Max, kInt32Max), 1);
    EXPECT_EQ(CeilDiv(kInt32Max, 1), kInt32Max);
}

TEST(CheckedInt32Test, NarrowsInRangeAndThrowsPastIt) {
    EXPECT_EQ(CheckedInt32(std::int64_t{std::numeric_limits<std::int32_t>::max()}),
              std::numeric_limits<std::int32_t>::max());
    EXPECT_EQ(CheckedInt32(std::int64_t{std::numeric_limits<std::int32_t>::min()}),
              std::numeric_limits<std::int32_t>::min());
    EXPECT_THROW((void)CheckedInt32(std::int64_t{1} << 31), std::runtime_error);
    EXPECT_THROW((void)CheckedInt32(-(std::int64_t{1} << 31) - 1), std::runtime_error);
}

TEST(UtilsConceptTest, IsAlternativeOfMatchesExactVariantAlternativesOnly) {
    using V = std::variant<int, double>;
    static_assert(IsAlternativeOf<int, V>);
    static_assert(IsAlternativeOf<double, V>);
    static_assert(!IsAlternativeOf<float, V>);
    static_assert(!IsAlternativeOf<std::string, V>);
    static_assert(!IsAlternativeOf<int, int>);

    fsm::State state = fsm::ToState(fsm::Finished{});
    EXPECT_TRUE(std::holds_alternative<fsm::Finished>(state));
}

TEST(TokenContainerTest, RvalueConstructionMovesBufferAndSpanExtendAppends) {
    std::vector<std::int32_t> prompt{10, 20, 30, 40};
    const std::int32_t* original_data = prompt.data();
    TokenContainer container(std::move(prompt));
    EXPECT_EQ(container.PrefillSize(), 4);
    EXPECT_EQ(container.Size(), 4);
    EXPECT_EQ(container.TokenSlice({.begin = 0, .size = 4}).data(), original_data);

    const std::array<std::int32_t, 2> appended{50, 60};
    container.Extend(appended);
    EXPECT_EQ(container.Size(), 6);
    EXPECT_EQ(container.PrefillSize(), 4);
    EXPECT_EQ(container.LastToken(), 60);
}

TEST(SubmitRequestsTest, RvalueBatchMovesPromptAndLeavesCallerIntactOnRejection) {
    SchedulerConfig config{};
    config.prefix_granularity = 4;
    config.device_allocator.total_pages = 32;
    config.host_allocator.total_pages = 1;
    config.snapshot_allocator.total_pages = 1;
    config.max_retracted_requests = 0;
    config.max_scheduled_tokens = 64;
    config.max_batch_size = 4;
    config.max_resident_requests = 4;
    config.decode_input_tokens = 1;
    config.disable_l2_cache = true;
    config.role = Role::kFused;
    config.cache_groups.push_back(CacheGroupConfig{
        .group_id = "full",
        .block_granularity = 4,
        .total_pages = 32,
        .attn_kind = AttnKind::kFull,
    });
    Scheduler scheduler(config);

    // Rejected batch: duplicate id in second spec must leave the first spec unmoved.
    std::vector<RequestSpec> bad_batch;
    bad_batch.push_back(RequestSpec{.request_id = "dup", .tokens = {1, 2, 3, 4}, .max_new_tokens = 2});
    bad_batch.push_back(RequestSpec{.request_id = "dup", .tokens = {5, 6, 7, 8}, .max_new_tokens = 2});
    EXPECT_THROW(scheduler.SubmitRequests(std::move(bad_batch)), std::invalid_argument);
    EXPECT_EQ(scheduler.WaitingSize(), 0u);
    EXPECT_EQ(bad_batch[0].tokens, (std::vector<std::int32_t>{1, 2, 3, 4}));  // NOLINT(bugprone-use-after-move)

    // Valid rvalue batch submits cleanly.
    std::vector<RequestSpec> good_batch;
    good_batch.push_back(RequestSpec{.request_id = "req-1", .tokens = {1, 2, 3, 4, 5}, .max_new_tokens = 2});
    scheduler.SubmitRequests(std::move(good_batch));
    EXPECT_EQ(scheduler.WaitingSize(), 1u);
    EXPECT_EQ(scheduler.RequestTokenSize("req-1"), 5);
}

}  // namespace
}  // namespace tokenspeed::test
