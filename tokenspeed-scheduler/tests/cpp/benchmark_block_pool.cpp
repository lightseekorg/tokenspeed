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

// Timing of BlockPool balanced allocation and release. Not a test: it prints
// JSON and asserts only that the workload it timed was the intended one.

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string_view>
#include <system_error>
#include <vector>

#include "cache/allocator/group_allocator.h"
#include "cache/core/acquire_plan.h"
#include "cache/core/block_pool.h"
#include "cache/core/block_table.h"

namespace tokenspeed {
namespace {

constexpr std::int32_t kPacking = 16;
constexpr std::int32_t kBuckets = 4;
constexpr int kRequests = 16;
constexpr int kRounds = 64;
constexpr int kDefaultSamples = 7;

void Require(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "block_pool benchmark: " << message << std::endl;
        std::exit(EXIT_FAILURE);
    }
}

std::int32_t ParseNonnegative(std::string_view value) {
    std::int32_t result = 0;
    const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), result);
    Require(error == std::errc{} && end == value.data() + value.size() && result >= 0,
            "expected a non-negative integer");
    return result;
}

}  // namespace

namespace benchmark {

[[gnu::noinline]] void RunBlockPoolAcquireStep(GroupAllocator& allocator, BlockPool& pool,
                                               std::array<BlockTable, kRequests>& tables) {
    for (int round = 0; round < kRounds; ++round) {
        for (auto& table : tables) {
            Require(allocator.Acquire(pool, table, AcquirePlan{.num_blocks = 1},
                                      /*first_placed_slot=*/table.NumBlocks(), /*placed=*/{}),
                    "benchmark workload exceeds configured capacity");
        }
    }
}

[[gnu::noinline]] void RunBlockPoolReleaseStep(GroupAllocator& allocator, std::array<BlockTable, kRequests>& tables) {
    for (auto& table : tables) {
        allocator.Free(table);
    }
}

}  // namespace benchmark

namespace {

// Reproduce with the same optimized build and an otherwise idle CPU:
//   cmake -S tokenspeed-scheduler -B /tmp/tokenspeed-scheduler-bench
//     -DCMAKE_BUILD_TYPE=Release -DTOKENSPEED_SCHEDULER_BUILD_TESTS=ON
//     -DTOKENSPEED_SCHEDULER_BUILD_PYTHON=OFF
//   cmake --build /tmp/tokenspeed-scheduler-bench
//     --target tokenspeed_scheduler_block_pool_benchmark -j4
//   /tmp/tokenspeed-scheduler-bench/tokenspeed_scheduler_block_pool_benchmark
// Pass PARENTS FRAGMENTED_PARENTS SAMPLES to run a single configuration.
// One warmup and `samples` timed iterations per case; each sample grows 16
// requests by one block for 64 rounds, then frees all requests. The fragmented
// case starts with one hole per seeded parent. Setup, seeding, assertions and
// final seed cleanup are outside the timed regions.
void RunCase(std::int32_t parents, std::int32_t fragmented, int samples) {
    using Clock = std::chrono::steady_clock;
    constexpr int operations = kRequests * kRounds;
    Require(parents > 0 && fragmented >= 0 && fragmented <= parents && samples > 0, "invalid workload sizes");
    Require(parents <= std::numeric_limits<std::int32_t>::max() / kPacking, "parents * packing must fit int32");
    const std::int64_t free_slots = std::int64_t{parents - fragmented} * kPacking + std::int64_t{fragmented};
    Require(free_slots >= operations, "workload does not fit configured parents");
    std::vector<std::int64_t> acquire_ns(static_cast<std::size_t>(samples), 0);
    std::vector<std::int64_t> release_ns(static_cast<std::size_t>(samples), 0);
    for (int sample = -1; sample < samples; ++sample) {
        BlockPool pool(parents, {kPacking});
        pool.RegisterGroup(0, kPacking, kBuckets);
        GroupAllocator allocator(kPacking, 0, kBuckets, 0);
        auto seeds = pool.AcquireBlocks(0, fragmented * kPacking, std::vector<std::int32_t>(kBuckets, 0));
        Require(seeds.size() == static_cast<std::size_t>(fragmented) * static_cast<std::size_t>(kPacking),
                "seeding failed");
        for (auto& seed : seeds) {
            const auto location = seed->Location();
            if (location.slot_index == (location.lcm_block_id - 1) % kPacking) {
                seed.reset();
            }
        }
        std::array<BlockTable, kRequests> tables;
        const auto start = Clock::now();
        benchmark::RunBlockPoolAcquireStep(allocator, pool, tables);
        const auto acquired = Clock::now();
        for (const auto& table : tables) {
            Require(table.NumBlocks() == kRounds, "request table did not grow by one block per round");
        }
        const auto release_start = Clock::now();
        benchmark::RunBlockPoolReleaseStep(allocator, tables);
        const auto released = Clock::now();
        Require(pool.NumOccupiedSlots() == fragmented * (kPacking - 1), "seed holes were not preserved");
        seeds.clear();
        Require(pool.NumEmptyLcmBlocks() == parents, "parents were not all released");
        Require(pool.NumOccupiedSlots() == 0, "slots were not all released");
        if (sample >= 0) {
            acquire_ns[static_cast<std::size_t>(sample)] =
                std::chrono::duration_cast<std::chrono::nanoseconds>(acquired - start).count();
            release_ns[static_cast<std::size_t>(sample)] =
                std::chrono::duration_cast<std::chrono::nanoseconds>(released - release_start).count();
        }
    }
    const auto report = [&](const char* operation, const std::vector<std::int64_t>& timings) {
        auto ordered = timings;
        std::ranges::sort(ordered);
        const std::size_t n = ordered.size();
        const double median = (static_cast<double>(ordered[(n - 1) / 2]) + static_cast<double>(ordered[n / 2])) / 2.0;
        std::cout << "{\"benchmark\":\"block_pool\",\"operation\":\"" << operation << "\",\"parents\":" << parents
                  << ",\"packing\":" << kPacking << ",\"buckets\":" << kBuckets
                  << ",\"fragmented_parents\":" << fragmented << ",\"requests\":" << kRequests
                  << ",\"rounds\":" << kRounds << ",\"warmups\":1,\"samples\":" << samples
                  << ",\"blocks_per_sample\":" << operations << ",\"median_ns_per_block\":" << median / operations
                  << ",\"batch_ns\":[";
        for (int i = 0; i < samples; ++i) {
            std::cout << (i ? "," : "") << timings[static_cast<std::size_t>(i)];
        }
        std::cout << "]}" << std::endl;
    };
    report("acquire", acquire_ns);
    report("release", release_ns);
}

void AllocateAndRelease() {
    for (std::int32_t parents : {256, 4096}) {
        for (std::int32_t fragmented : {0, parents * 3 / 4}) {
            RunCase(parents, fragmented, kDefaultSamples);
        }
    }
}

}  // namespace
}  // namespace tokenspeed

int main(int argc, char** argv) {
    if (argc == 1) {
        tokenspeed::AllocateAndRelease();
        return 0;
    }
    if (argc != 4) {
        std::cerr << "usage: block_pool_benchmark [PARENTS FRAGMENTED_PARENTS SAMPLES]\n";
        return 2;
    }
    tokenspeed::RunCase(tokenspeed::ParseNonnegative(argv[1]), tokenspeed::ParseNonnegative(argv[2]),
                        tokenspeed::ParseNonnegative(argv[3]));
    return 0;
}
