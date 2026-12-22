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
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "benchmark_report.h"
#include "waiting_queue_benchmark.h"

namespace tokenspeed::benchmark {
namespace {

void Run(const WaitingQueueConfig& config, int warmups, int repeats, std::string_view mode_name) {
    Require(repeats > 0, "repeats must be positive");
    Require(warmups <= std::numeric_limits<int>::max() - repeats, "warmups + repeats must fit int");
    std::cerr << "Preparing " << config.active_requests << " active decodes + " << config.waiting_requests
              << " waiting prompts (" << mode_name << ")...\n";
    const auto fill_start = std::chrono::steady_clock::now();
    WaitingQueueWorkload workload(config);
    const double fill_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - fill_start).count();
    std::cerr << "Ready in " << fill_seconds << " s; measuring " << repeats << " decode rounds.\n";
    const auto run_round = [&] {
        switch (config.mode) {
            case WaitingQueueMode::kKvOneFreePage:
                return workload.RunKvOneFreePageRound();
            case WaitingQueueMode::kShortPrefillKvFull:
                return workload.RunShortPrefillKvFullRound();
            case WaitingQueueMode::kFullSlots:
            case WaitingQueueMode::kKvFull:
                return workload.RunRound();
        }
        throw std::invalid_argument("unhandled WaitingQueueMode");
    };
    for (int i = 0; i < warmups; ++i) {
        (void)run_round();
    }
    std::vector<WaitingQueueSample> samples;
    samples.reserve(static_cast<std::size_t>(repeats));
    for (int i = 0; i < repeats; ++i) {
        samples.push_back(run_round());
    }
    std::cout << std::setprecision(9) << "{\"benchmark\":\"waiting_queue\",\"mode\":\"" << mode_name
              << "\",\"active_requests\":" << config.active_requests
              << ",\"waiting_requests\":" << config.waiting_requests << ",\"context_tokens\":" << config.context_tokens
              << ",\"decode_tokens\":" << config.decode_tokens << ",\"warmups\":" << warmups
              << ",\"repeats\":" << repeats << ",\"waiting_after\":" << workload.WaitingSize()
              << ",\"fill_seconds\":" << fill_seconds;
    PrintTiming("plan", samples, &WaitingQueueSample::plan);
    PrintTiming("advance", samples, &WaitingQueueSample::advance);
    std::cout << "}\n" << std::flush;
}

}  // namespace
}  // namespace tokenspeed::benchmark

int main(int argc, char** argv) {
    try {
        namespace bench = tokenspeed::benchmark;
        bench::Require(argc == 8,
                       "usage: benchmark ACTIVE_REQUESTS WAITING_REQUESTS CONTEXT_TOKENS DECODE_TOKENS WARMUPS ROUNDS "
                       "full_slots|kv_full|kv_one_free_page|short_prefill_kv_full");
        const int warmups = bench::ParseNonnegative(argv[5]);
        const int repeats = bench::ParseNonnegative(argv[6]);
        bench::Require(repeats > 0, "rounds must be positive");
        bench::Require(warmups <= std::numeric_limits<int>::max() - repeats, "warmups + rounds must fit int");
        const std::string_view mode_name = argv[7];
        bench::Require(mode_name == "full_slots" || mode_name == "kv_full" || mode_name == "kv_one_free_page" ||
                           mode_name == "short_prefill_kv_full",
                       "mode must be full_slots, kv_full, kv_one_free_page, or short_prefill_kv_full");
        const auto mode = mode_name == "full_slots"         ? bench::WaitingQueueMode::kFullSlots
                          : mode_name == "kv_full"          ? bench::WaitingQueueMode::kKvFull
                          : mode_name == "kv_one_free_page" ? bench::WaitingQueueMode::kKvOneFreePage
                                                            : bench::WaitingQueueMode::kShortPrefillKvFull;
        bench::Run(bench::WaitingQueueConfig{.active_requests = bench::ParseNonnegative(argv[1]),
                                             .waiting_requests = bench::ParseNonnegative(argv[2]),
                                             .context_tokens = bench::ParseNonnegative(argv[3]),
                                             .decode_tokens = bench::ParseNonnegative(argv[4]),
                                             .num_rounds = warmups + repeats,
                                             .mode = mode},
                   warmups, repeats, mode_name);
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "waiting_queue benchmark: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
