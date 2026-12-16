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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/live_registry.h"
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

TEST(CeilDivTest, StaysExactUpToInt64MaxAndSizeMax) {
    constexpr std::int64_t kInt64Max = std::numeric_limits<std::int64_t>::max();
    EXPECT_EQ(CeilDiv(std::int64_t{0}, std::int64_t{64}), 0);
    EXPECT_EQ(CeilDiv(std::int64_t{1}, std::int64_t{64}), 1);
    EXPECT_EQ(CeilDiv(std::int64_t{64}, std::int64_t{64}), 1);
    EXPECT_EQ(CeilDiv(std::int64_t{65}, std::int64_t{64}), 2);
    EXPECT_EQ(CeilDiv(kInt64Max, kInt64Max), 1);
    EXPECT_EQ(CeilDiv(kInt64Max, std::int64_t{1}), kInt64Max);
    EXPECT_EQ(CeilDiv(kInt64Max, std::int64_t{2}), (kInt64Max / 2) + 1);

    constexpr std::size_t kSizeMax = std::numeric_limits<std::size_t>::max();
    EXPECT_EQ(CeilDiv(std::size_t{0}, std::size_t{16}), std::size_t{0});
    EXPECT_EQ(CeilDiv(std::size_t{1}, std::size_t{16}), std::size_t{1});
    EXPECT_EQ(CeilDiv(std::size_t{16}, std::size_t{16}), std::size_t{1});
    EXPECT_EQ(CeilDiv(std::size_t{17}, std::size_t{16}), std::size_t{2});
    EXPECT_EQ(CeilDiv(kSizeMax, kSizeMax), std::size_t{1});
    EXPECT_EQ(CeilDiv(kSizeMax, std::size_t{1}), kSizeMax);
    EXPECT_EQ(CeilDiv(kSizeMax, std::size_t{16}), (kSizeMax / 16) + 1);
}

TEST(CheckedInt32Test, NarrowsInRangeAndThrowsPastIt) {
    EXPECT_EQ(CheckedInt32(std::int64_t{std::numeric_limits<std::int32_t>::max()}),
              std::numeric_limits<std::int32_t>::max());
    EXPECT_EQ(CheckedInt32(std::int64_t{std::numeric_limits<std::int32_t>::min()}),
              std::numeric_limits<std::int32_t>::min());
    EXPECT_THROW((void)CheckedInt32(std::int64_t{1} << 31), std::runtime_error);
    EXPECT_THROW((void)CheckedInt32(-(std::int64_t{1} << 31) - 1), std::runtime_error);
}

TEST(LiveRegistryTest, RegistersMovesDetachesAndSnapshotsInConstantTime) {
    int a = 1;
    int b = 2;
    int c = 3;
    LiveRegistry<int> registry;
    EXPECT_TRUE(registry.Empty());
    EXPECT_EQ(registry.Size(), 0u);
    EXPECT_THROW((void)registry.Register(nullptr), std::runtime_error);

    LiveHandle ha = registry.Register(&a);
    LiveHandle hb = registry.Register(&b);
    LiveHandle hc = registry.Register(&c);
    EXPECT_TRUE(ha);
    EXPECT_TRUE(hb);
    EXPECT_TRUE(hc);
    EXPECT_EQ(registry.Size(), 3u);

    // Detaching a middle entry swaps the last entry (`c`) into its slot and
    // updates `hc` so subsequent resets and moves remain valid.
    hb.reset();
    EXPECT_FALSE(hb);
    EXPECT_EQ(registry.Size(), 2u);
    auto snap = registry.Snapshot();
    ASSERT_EQ(snap.size(), 2u);
    EXPECT_NE(std::ranges::find(snap, &a), snap.end());
    EXPECT_NE(std::ranges::find(snap, &c), snap.end());

    // Move construction rebinds the owner pointer in the registry.
    LiveHandle ha_moved{std::move(ha)};
    // NOLINTNEXTLINE(bugprone-use-after-move): checks the moved-from state
    EXPECT_FALSE(ha);
    EXPECT_TRUE(ha_moved);
    EXPECT_EQ(registry.Size(), 2u);

    // Same-registry move assignment where `ha_moved` sits at slot 0 and `hc`
    // sits at the last slot: detaching `ha_moved` swaps `hc` into slot 0
    // before `ha_moved` adopts `hc`'s updated slot.
    ha_moved = std::move(hc);
    // NOLINTNEXTLINE(bugprone-use-after-move): checks the moved-from state
    EXPECT_FALSE(hc);
    EXPECT_TRUE(ha_moved);
    EXPECT_EQ(registry.Size(), 1u);
    EXPECT_EQ(registry.Snapshot(), (std::vector<int*>{&c}));

    // Self-move leaves registration intact.
    LiveHandle& self_ref = ha_moved;
    ha_moved = std::move(self_ref);
    EXPECT_TRUE(ha_moved);
    EXPECT_EQ(registry.Size(), 1u);

    // Reverse same-registry move assignment (last slot overwritten by slot 0).
    LiveHandle hb2 = registry.Register(&b);
    ASSERT_EQ(registry.Size(), 2u);
    hb2 = std::move(ha_moved);
    // NOLINTNEXTLINE(bugprone-use-after-move): checks the moved-from state
    EXPECT_FALSE(ha_moved);
    EXPECT_TRUE(hb2);
    EXPECT_EQ(registry.Size(), 1u);
    EXPECT_EQ(registry.Snapshot(), (std::vector<int*>{&c}));

    hb2.reset();
    EXPECT_TRUE(registry.Empty());

    // Pre-reserved noexcept registration succeeds without growing capacity.
    registry.Reserve(2);
    const std::size_t reserved_capacity = registry.Capacity();
    ASSERT_GE(reserved_capacity, 2u);
    LiveHandle ra = registry.RegisterReservedNoExcept(&a);
    LiveHandle rb = registry.RegisterReservedNoExcept(&b);
    EXPECT_EQ(registry.Size(), 2u);
    EXPECT_EQ(registry.Capacity(), reserved_capacity);
    ra.reset();
    rb.reset();
    EXPECT_TRUE(registry.Empty());
}

TEST(LiveRegistryDeathTest, DestroyingRegistryWithActiveHandleAborts) {
    EXPECT_DEATH(
        {
            spdlog::set_default_logger(spdlog::stderr_logger_mt("live-registry-death-test"));
            int value = 0;
            LiveHandle leaked;
            {
                LiveRegistry<int> registry;
                leaked = registry.Register(&value);
            }
        },
        "Fatal check failed: LiveRegistry destroyed while handles are still active");
}

TEST(LiveCounterTest, TracksAcquireMoveResetAndDestruction) {
    LiveCounter counter;
    EXPECT_TRUE(counter.Empty());
    EXPECT_EQ(counter.Size(), 0u);

    LiveCountGuard g1 = counter.Acquire();
    LiveCountGuard g2 = counter.Acquire();
    EXPECT_TRUE(g1);
    EXPECT_TRUE(g2);
    EXPECT_EQ(counter.Size(), 2u);

    LiveCountGuard g1_moved{std::move(g1)};
    // NOLINTNEXTLINE(bugprone-use-after-move): checks the moved-from state
    EXPECT_FALSE(g1);
    EXPECT_TRUE(g1_moved);
    EXPECT_EQ(counter.Size(), 2u);

    // Move assignment drops the overwritten guard before adopting the source.
    g1_moved = std::move(g2);
    // NOLINTNEXTLINE(bugprone-use-after-move): checks the moved-from state
    EXPECT_FALSE(g2);
    EXPECT_TRUE(g1_moved);
    EXPECT_EQ(counter.Size(), 1u);

    // Self-move keeps the guard intact.
    LiveCountGuard& self_ref = g1_moved;
    g1_moved = std::move(self_ref);
    EXPECT_TRUE(g1_moved);
    EXPECT_EQ(counter.Size(), 1u);

    g1_moved.reset();
    EXPECT_FALSE(g1_moved);
    EXPECT_TRUE(counter.Empty());
}

TEST(LiveCounterDeathTest, DestroyingCounterWithActiveGuardAborts) {
    EXPECT_DEATH(
        {
            spdlog::set_default_logger(spdlog::stderr_logger_mt("live-counter-death-test"));
            LiveCountGuard leaked;
            {
                LiveCounter counter;
                leaked = counter.Acquire();
            }
        },
        "Fatal check failed: LiveCounter destroyed while guards are still active");
}

}  // namespace
}  // namespace tokenspeed::test
