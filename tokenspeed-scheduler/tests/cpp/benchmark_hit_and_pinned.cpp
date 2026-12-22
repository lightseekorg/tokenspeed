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

#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string_view>
#include <vector>

#include "benchmark_report.h"
#include "hit_and_pinned_benchmark.h"

namespace tokenspeed::benchmark {
namespace {

HitAndPinnedMode ParseMode(std::string_view mode) {
    if (mode == "hit_reacquire") return HitAndPinnedMode::kHitReacquire;
    if (mode == "all_pinned_reject") return HitAndPinnedMode::kAllPinnedReject;
    if (mode == "all_pinned_reject_write_through") return HitAndPinnedMode::kAllPinnedRejectWriteThrough;
    Require(false, "mode must be hit_reacquire, all_pinned_reject, or all_pinned_reject_write_through");
    return HitAndPinnedMode::kHitReacquire;
}

void Run(const HitAndPinnedConfig& config, int ops_per_sample, int warmups, int repeats, std::string_view mode_name) {
    Require(ops_per_sample > 0, "ops_per_sample must be positive");
    Require(repeats > 0, "repeats must be positive");
    std::cerr << "Filling " << config.TotalPages() << " Device+Host pages (" << config.branches << " x "
              << config.pages_per_branch << ", mode=" << mode_name << ")...\n";
    const auto fill_start = std::chrono::steady_clock::now();
    HitAndPinnedWorkload workload(config);
    const double fill_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - fill_start).count();
    std::cerr << "Filled in " << fill_seconds << " s; measuring " << repeats << " samples (" << ops_per_sample
              << " ops/sample).\n";
    for (int i = 0; i < warmups; ++i) {
        (void)workload.RunSample(ops_per_sample);
    }
    std::vector<HitAndPinnedSample> samples;
    samples.reserve(static_cast<std::size_t>(repeats));
    for (int i = 0; i < repeats; ++i) {
        samples.push_back(workload.RunSample(ops_per_sample));
    }
    std::cout << std::setprecision(9) << "{\"benchmark\":\"" << mode_name << "\",\"branches\":" << config.branches
              << ",\"pages_per_branch\":" << config.pages_per_branch << ",\"query_pages\":" << config.query_pages
              << ",\"total_pages\":" << config.TotalPages() << ",\"ops_per_sample\":" << ops_per_sample
              << ",\"warmups\":" << warmups << ",\"repeats\":" << repeats
              << ",\"cached_device_pages\":" << samples.back().cached_device_pages
              << ",\"pinned_device_pages\":" << samples.back().pinned_device_pages
              << ",\"potentially_evictable_device_pages\":" << samples.back().potentially_evictable_device_pages
              << ",\"cached_host_pages\":" << samples.back().cached_host_pages
              << ",\"checksum\":" << samples.back().checksum << ",\"fill_seconds\":" << fill_seconds;
    PrintTiming("step", samples, &HitAndPinnedSample::step);
    std::cout << "}\n" << std::flush;
}

}  // namespace
}  // namespace tokenspeed::benchmark

int main(int argc, char** argv) {
    try {
        namespace bench = tokenspeed::benchmark;
        bench::Require(argc == 8,
                       "usage: benchmark BRANCHES PAGES_PER_BRANCH QUERY_PAGES OPS_PER_SAMPLE WARMUPS REPEATS "
                       "hit_reacquire|all_pinned_reject|all_pinned_reject_write_through");
        const std::string_view mode = argv[7];
        bench::Run(bench::HitAndPinnedConfig{.branches = bench::ParseNonnegative(argv[1]),
                                             .pages_per_branch = bench::ParseNonnegative(argv[2]),
                                             .query_pages = bench::ParseNonnegative(argv[3]),
                                             .mode = bench::ParseMode(mode)},
                   bench::ParseNonnegative(argv[4]), bench::ParseNonnegative(argv[5]), bench::ParseNonnegative(argv[6]),
                   mode);
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "hit_and_pinned benchmark: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
