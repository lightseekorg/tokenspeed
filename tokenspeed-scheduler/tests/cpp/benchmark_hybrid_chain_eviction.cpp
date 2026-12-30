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

// Measures Device L1 eviction on a deep cached prefix chain under write-back.
// Keeps the evicted suffix size fixed across short and long chains so any
// O(evicted_pages * chain_depth) ancestor walk shows up immediately.

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <variant>
#include <vector>

#include "cache/coordinator/cache_coordinator.h"
#include "cache/coordinator/gds_rank_worker.h"
#include "cache/prefix/prefix_hasher.h"
#include "cache_test_access.h"

namespace tokenspeed {
namespace {

constexpr std::int32_t kPrefixGranularity = 64;

enum class ChainEvictionMode {
    kHybridLru,
    kHybridGds,
    kFullLru,
};

void Require(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "hybrid_chain_eviction benchmark: " << message << '\n';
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

ChainEvictionMode ParseMode(std::string_view mode) {
    if (mode == "hybrid_lru") return ChainEvictionMode::kHybridLru;
    if (mode == "hybrid_gds") return ChainEvictionMode::kHybridGds;
    if (mode == "full_lru") return ChainEvictionMode::kFullLru;
    Require(false, "mode must be hybrid_lru, hybrid_gds, or full_lru");
    return ChainEvictionMode::kHybridLru;
}

std::int64_t ThreadCpuNs() {
    timespec now{};
    Require(clock_gettime(CLOCK_THREAD_CPUTIME_ID, &now) == 0, "thread CPU clock unavailable");
    return static_cast<std::int64_t>(now.tv_sec) * 1000000000 + now.tv_nsec;
}

}  // namespace

namespace benchmark {

[[gnu::noinline]] std::uint64_t RunHybridChainEvictionStep(CacheCoordinator& coordinator, std::int32_t evict_pages,
                                                           bool has_state) {
    std::vector<BlockTable> tables(static_cast<std::size_t>(coordinator.NumGroups()));
    std::vector<GroupDemand> demands;
    demands.reserve(tables.size());
    demands.push_back(GroupDemand{
        .table = &tables[0],
        .extent = DenseGrowth{evict_pages * kPrefixGranularity},
        .reserve_tokens = 0,
    });
    if (has_state) {
        demands.push_back(GroupDemand{
            .table = &tables[1],
            .extent = StateStep{StateStep::Kind::kRotate},
            .reserve_tokens = 0,
        });
    }
    const std::uint64_t evicted_before = coordinator.DeviceEvictions().admission.blocks;
    const AdmissionOutcome outcome =
        coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, RequestProgress{}, {}, std::nullopt,
                          std::nullopt, /*session_id=*/{}, /*cache_group_id=*/{});
    Require(std::holds_alternative<AdmissionResult>(outcome), "eviction admission must fit");
    const std::uint64_t evicted = coordinator.DeviceEvictions().admission.blocks - evicted_before;
    const std::uint64_t expected_evicted = static_cast<std::uint64_t>(evict_pages) + (has_state ? 1U : 0U);
    Require(evicted == expected_evicted, "admission must evict exactly the trailing segment");
    coordinator.Free(tables);
    return evicted;
}

}  // namespace benchmark

namespace {

void Run(ChainEvictionMode mode, std::string_view mode_name, std::int32_t chain_pages, std::int32_t evict_pages,
         std::int32_t warmups, std::int32_t repeats) {
    Require(chain_pages >= 2, "chain_pages must be at least 2");
    Require(evict_pages >= 1 && evict_pages < chain_pages, "evict_pages must lie in [1, chain_pages - 1]");
    Require(warmups >= 0 && repeats >= 1, "warmups must be non-negative and repeats positive");
    Require(std::int64_t{chain_pages} * kPrefixGranularity <= std::numeric_limits<std::int32_t>::max(),
            "chain tokens must fit int32");

    const bool has_state = mode != ChainEvictionMode::kFullLru;
    const std::int32_t prefix_pages = chain_pages - evict_pages;
    const std::int32_t chain_tokens = chain_pages * kPrefixGranularity;
    const std::int32_t prefix_tokens = prefix_pages * kPrefixGranularity;

    std::vector<CacheGroupSpec> specs;
    specs.push_back(CacheGroupSpec{
        .attn_kind = AttnKind::kFull,
        .cache_blocks_per_lcm_block = 1,
        .block_granularity = kPrefixGranularity,
    });
    if (has_state) {
        specs.push_back(CacheGroupSpec{
            .attn_kind = AttnKind::kState,
            .cache_blocks_per_lcm_block = 1,
            .block_granularity = 0,
        });
    }
    const std::vector<std::int32_t> packing(specs.size(), 1);
    const std::int32_t device_parents = chain_pages + (has_state ? 2 : 0);
    const std::int32_t host_parents = device_parents + 64;

    BlockPool device{device_parents, packing};
    BlockPool host{host_parents, packing};
    auto coordinator = MakeCoordinator(specs, kPrefixGranularity, device, /*enable_l3_storage=*/false, &host,
                                       /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                       /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true,
                                       /*checkpoint_retention_requests=*/0);
    if (mode == ChainEvictionMode::kHybridGds) {
        coordinator.ConfigureEviction(PrefixCacheEvictionConfig::Gds(PrefillCost{0.25, 0.0}));
    }

    std::vector<std::int32_t> tokens(static_cast<std::size_t>(chain_tokens));
    std::iota(tokens.begin(), tokens.end(), 1);
    std::vector<std::string> hashes;
    hashes.reserve(static_cast<std::size_t>(chain_pages));
    ContentHash prior;
    for (std::int32_t p = 0; p < chain_pages; ++p) {
        const auto offset = static_cast<std::size_t>(p) * static_cast<std::size_t>(kPrefixGranularity);
        prior = HashPrefixPage(std::span{tokens}.subspan(offset, kPrefixGranularity), prior);
        hashes.push_back(prior.ToString());
    }

    // Populate the prefix [0, prefix_pages) and the trailing segment [prefix_pages, chain_pages)
    // at an older epoch, then touch the prefix so LRU always selects the trailing segment first.
    const std::uint64_t older_epoch = CacheCoordinatorTestAccess::NextAccessEpoch(coordinator);
    {
        std::vector<BlockTable> prefix_tables(specs.size());
        std::vector<GroupDemand> demands;
        demands.reserve(specs.size());
        demands.push_back(GroupDemand{.table = &prefix_tables[0], .extent = DenseGrowth{prefix_tokens}});
        if (has_state) {
            demands.push_back(GroupDemand{.table = &prefix_tables[1], .extent = StateStep{StateStep::Kind::kRotate}});
        }
        const AdmissionOutcome admit = coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands,
                                                         RequestProgress{}, {}, std::nullopt, std::nullopt, {}, {});
        Require(std::holds_alternative<AdmissionResult>(admit), "initial prefix admission must fit");
        coordinator.CacheCompletedBlocks(
            prefix_tables,
            RequestProgress{
                .completed_pages =
                    CompletedPages{
                        .tokens = std::span{tokens}.first(static_cast<std::size_t>(prefix_tokens)),
                        .prefix_hashes = std::span{hashes}.first(static_cast<std::size_t>(prefix_pages)),
                        .first_new_prefix_page = 0,
                        .publish_state = has_state,
                        .boundary_kind = CacheBoundaryKind::kEndpoint,
                    },
                .num_computed_tokens = prefix_tokens,
            },
            older_epoch);
        coordinator.Free(prefix_tables);
    }

    const auto restore_suffix = [&] {
        (void)coordinator.TakeEvictedSegments();
        coordinator.CollectDeadEntries();
        std::vector<BlockTable> suffix_tables(specs.size());
        std::vector<GroupDemand> demands;
        demands.reserve(specs.size());
        demands.push_back(GroupDemand{
            .table = &suffix_tables[0],
            .extent = SparseSuffix{.extent_tokens = chain_tokens, .first_block = prefix_pages},
        });
        if (has_state) {
            demands.push_back(GroupDemand{.table = &suffix_tables[1], .extent = StateStep{StateStep::Kind::kRotate}});
        }
        const AdmissionOutcome admit = coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands,
                                                         RequestProgress{}, {}, std::nullopt, std::nullopt, {}, {});
        Require(std::holds_alternative<AdmissionResult>(admit), "suffix restore admission must fit without eviction");
        coordinator.CacheCompletedBlocks(suffix_tables,
                                         RequestProgress{
                                             .completed_pages =
                                                 CompletedPages{
                                                     .tokens = std::span{tokens},
                                                     .prefix_hashes = std::span{hashes},
                                                     .first_new_prefix_page = prefix_pages,
                                                     .publish_state = has_state,
                                                     .boundary_kind = CacheBoundaryKind::kEndpoint,
                                                 },
                                             .num_computed_tokens = chain_tokens,
                                         },
                                         older_epoch);
        coordinator.Free(suffix_tables);
        if (auto* ranker = coordinator.Evictor().GdsRanker()) {
            (void)ranker->SyncAndSnapshot();
        }
        Require(device.NumEmptyLcmBlocks() == 0, "restored Device pool must stay full");
    };

    restore_suffix();

    // Touch [0, prefix_pages) once at a newer access epoch so the prefix stays hotter than the
    // trailing segment across every sample without needing per-sample prefix touches.
    {
        std::vector<BlockTable> hit_tables(specs.size());
        std::vector<GroupDemand> demands;
        demands.reserve(specs.size());
        demands.push_back(GroupDemand{.table = &hit_tables[0], .extent = DenseGrowth{0}});
        if (has_state) {
            demands.push_back(GroupDemand{.table = &hit_tables[1], .extent = StateStep{StateStep::Kind::kKeep}});
        }
        auto probe = coordinator.Prober().ProbePrefix(std::span{hashes}.first(static_cast<std::size_t>(prefix_pages)));
        const AdmissionOutcome hit_outcome =
            coordinator.Admit(std::move(probe), demands, RequestProgress{}, {}, std::nullopt, std::nullopt, {}, {});
        const auto* hit = std::get_if<AdmissionResult>(&hit_outcome);
        Require(hit != nullptr && hit->device_prefix_tokens == prefix_tokens,
                "prefix touch must hit every leading page");
        coordinator.Free(hit_tables);
    }
    if (auto* ranker = coordinator.Evictor().GdsRanker()) {
        (void)ranker->SyncAndSnapshot();
    }

    for (std::int32_t i = 0; i < warmups; ++i) {
        (void)benchmark::RunHybridChainEvictionStep(coordinator, evict_pages, has_state);
        restore_suffix();
    }

    std::vector<double> wall_us;
    std::vector<double> cpu_us;
    wall_us.reserve(static_cast<std::size_t>(repeats));
    cpu_us.reserve(static_cast<std::size_t>(repeats));
    std::uint64_t checksum = 0;
    for (std::int32_t i = 0; i < repeats; ++i) {
        const auto wall_start = std::chrono::steady_clock::now();
        const auto cpu_start = ThreadCpuNs();
        checksum += benchmark::RunHybridChainEvictionStep(coordinator, evict_pages, has_state);
        const auto cpu_end = ThreadCpuNs();
        const auto wall_end = std::chrono::steady_clock::now();
        wall_us.push_back(std::chrono::duration<double, std::micro>(wall_end - wall_start).count());
        cpu_us.push_back(static_cast<double>(cpu_end - cpu_start) / 1000.0);
        restore_suffix();
    }
    (void)coordinator.TakeEvictedSegments();

    std::ranges::sort(wall_us);
    std::ranges::sort(cpu_us);
    const auto quantile = [](const std::vector<double>& values, std::size_t percent) {
        return values[(values.size() - 1) * percent / 100];
    };
    std::cout << std::setprecision(6) << "{\"benchmark\":\"hybrid_chain_eviction\",\"mode\":\"" << mode_name
              << "\",\"chain_pages\":" << chain_pages << ",\"chain_tokens\":" << chain_tokens
              << ",\"evict_pages\":" << evict_pages << ",\"warmups\":" << warmups << ",\"repeats\":" << repeats
              << ",\"wall_p50_us\":" << quantile(wall_us, 50) << ",\"wall_p95_us\":" << quantile(wall_us, 95)
              << ",\"cpu_p50_us\":" << quantile(cpu_us, 50) << ",\"cpu_p95_us\":" << quantile(cpu_us, 95)
              << ",\"checksum\":" << checksum << "}\n"
              << std::flush;
}

}  // namespace
}  // namespace tokenspeed

int main(int argc, char** argv) {
    if (argc != 6) {
        std::cerr << "usage: hybrid_chain_eviction_benchmark hybrid_lru|hybrid_gds|full_lru "
                     "CHAIN_PAGES EVICT_PAGES WARMUPS REPEATS\n";
        return 2;
    }
    const std::string_view mode_name = argv[1];
    tokenspeed::Run(tokenspeed::ParseMode(mode_name), mode_name, tokenspeed::ParseNonnegative(argv[2]),
                    tokenspeed::ParseNonnegative(argv[3]), tokenspeed::ParseNonnegative(argv[4]),
                    tokenspeed::ParseNonnegative(argv[5]));
    return 0;
}
