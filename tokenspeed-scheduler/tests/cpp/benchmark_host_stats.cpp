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
#include "host_stats_benchmark.h"

namespace tokenspeed::benchmark {
namespace {

void Run(const HostStatsConfig& config, int ops_per_sample, int warmups, int repeats, std::string_view mode) {
    Require(ops_per_sample > 0, "ops_per_sample must be positive");
    Require(repeats > 0, "repeats must be positive");
    Require(mode == "query" || mode == "mutations", "mode must be query or mutations");
    std::cerr << "Filling " << config.TotalEntries() << " Host entries across " << config.num_groups << " groups ("
              << config.pinned_entries << " pinned)...\n";
    const auto fill_start = std::chrono::steady_clock::now();
    HostStatsWorkload workload(config);
    const double fill_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - fill_start).count();
    std::cerr << "Filled in " << fill_seconds << " s; measuring " << repeats << " " << mode << " samples ("
              << ops_per_sample << " ops/sample).\n";
    if (mode == "query") {
        for (int i = 0; i < warmups; ++i) {
            (void)workload.RunQuerySample(ops_per_sample);
        }
        std::vector<HostStatsQuerySample> samples;
        samples.reserve(static_cast<std::size_t>(repeats));
        for (int i = 0; i < repeats; ++i) {
            samples.push_back(workload.RunQuerySample(ops_per_sample));
        }
        std::cout << std::setprecision(9)
                  << "{\"benchmark\":\"host_stats_query\",\"entries_per_group\":" << config.entries_per_group
                  << ",\"num_groups\":" << config.num_groups << ",\"total_entries\":" << config.TotalEntries()
                  << ",\"pinned_entries\":" << config.pinned_entries << ",\"ops_per_sample\":" << ops_per_sample
                  << ",\"warmups\":" << warmups << ",\"repeats\":" << repeats
                  << ",\"host_total_blocks\":" << samples.back().host_total_blocks
                  << ",\"host_free_blocks\":" << samples.back().host_free_blocks
                  << ",\"host_cached_entries\":" << samples.back().host_cached_entries
                  << ",\"host_pinned_entries\":" << samples.back().host_pinned_entries
                  << ",\"checksum\":" << samples.back().checksum << ",\"fill_seconds\":" << fill_seconds;
        PrintTiming("query", samples, &HostStatsQuerySample::query);
        std::cout << "}\n" << std::flush;
        return;
    }

    for (int i = 0; i < warmups; ++i) {
        (void)workload.RunMutationSample(ops_per_sample);
    }
    std::vector<HostStatsMutationSample> samples;
    samples.reserve(static_cast<std::size_t>(repeats));
    for (int i = 0; i < repeats; ++i) {
        samples.push_back(workload.RunMutationSample(ops_per_sample));
    }
    std::cout << std::setprecision(9)
              << "{\"benchmark\":\"host_stats_mutations\",\"entries_per_group\":" << config.entries_per_group
              << ",\"num_groups\":" << config.num_groups << ",\"total_entries\":" << config.TotalEntries()
              << ",\"pinned_entries\":" << config.pinned_entries << ",\"ops_per_sample\":" << ops_per_sample
              << ",\"warmups\":" << warmups << ",\"repeats\":" << repeats
              << ",\"host_cached_entries\":" << samples.back().host_cached_entries
              << ",\"host_pinned_entries\":" << samples.back().host_pinned_entries
              << ",\"checksum\":" << samples.back().checksum << ",\"fill_seconds\":" << fill_seconds;
    PrintTiming("mutate", samples, &HostStatsMutationSample::mutate);
    std::cout << "}\n" << std::flush;
}

}  // namespace
}  // namespace tokenspeed::benchmark

int main(int argc, char** argv) {
    try {
        namespace bench = tokenspeed::benchmark;
        bench::Require(argc == 8,
                       "usage: benchmark ENTRIES_PER_GROUP NUM_GROUPS PINNED_ENTRIES OPS_PER_SAMPLE WARMUPS REPEATS "
                       "query|mutations");
        bench::Run(bench::HostStatsConfig{.entries_per_group = bench::ParseNonnegative(argv[1]),
                                          .num_groups = bench::ParseNonnegative(argv[2]),
                                          .pinned_entries = bench::ParseNonnegative(argv[3])},
                   bench::ParseNonnegative(argv[4]), bench::ParseNonnegative(argv[5]), bench::ParseNonnegative(argv[6]),
                   argv[7]);
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "host_stats benchmark: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
