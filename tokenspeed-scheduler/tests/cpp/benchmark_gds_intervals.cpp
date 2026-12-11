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

#include <algorithm>
#include <array>
#include <chrono>
#include <ctime>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include "cache/coordinator/gds_tiered.h"
#include "cache/coordinator/tier_eviction_planner.h"
#include "cache/coordinator/gds_profile.h"
#include "cache/prefix/prefix_hasher.h"
#include "cache_test_access.h"

using namespace tokenspeed;
namespace {
std::int64_t CpuNs() {
    timespec now{};
    FatalCheck(clock_gettime(CLOCK_THREAD_CPUTIME_ID, &now) == 0, "thread CPU clock is available");
    return static_cast<std::int64_t>(now.tv_sec) * 1000000000 + now.tv_nsec;
}
class Profile final : public GdsProfileSink {
public:
    void Publish(const GdsProfileReport& report) override {
        for (const auto& stage : report.stages)
            if (stage.calls)
                std::cerr << GdsProfileStageName(stage.stage) << ',' << stage.tier << ',' << stage.calls << ','
                          << stage.cpu_ns / 1e6 << ',' << stage.self_cpu_ns / 1e6 << '\n';
    }
};
}  // namespace
int main(int argc, char** argv) {
    if (argc != 5) {
        std::cerr
            << "usage: gds_intervals points pages_per_checkpoint cut_pages[,cut_pages...] write_back|write_through\n";
        return 2;
    }
    const int points = std::stoi(argv[1]), pages = std::stoi(argv[2]);
    std::vector<int> cuts;
    std::stringstream requested{argv[3]};
    std::string value;
    while (std::getline(requested, value, ',')) cuts.push_back(std::stoi(value));
    const std::string policy = argv[4];
    if (points <= 0 || points > 4096 || points % 8 || pages <= 0 || pages > 256 || cuts.empty() ||
        std::ranges::any_of(cuts, [](int cut) { return cut <= 0; }) ||
        (policy != "write_back" && policy != "write_through"))
        return 2;
    constexpr int granularity = 4;
    const std::vector<int> packing{1, 1, 32, 32, 1, 1, 1, 1, 9, 144, 1152, 1152};
    std::vector<CacheGroupSpec> specs;
    for (std::size_t g = 0; g < packing.size(); ++g) {
        const auto kind = g == 0 || g == 2 ? AttnKind::kFull : g == 3 ? AttnKind::kSlidingWindow : AttnKind::kState;
        specs.push_back({.attn_kind = kind,
                         .sliding_window = kind == AttnKind::kSlidingWindow ? 32 : 0,
                         .cache_blocks_per_lcm_block = packing[g],
                         .block_granularity = kind == AttnKind::kState ? 0 : granularity});
    }
    const int parents = points * (2 * pages + 12) + 64;
    BlockPool device{parents, packing}, host{parents, packing};
    auto cache =
        MakeCoordinator(specs, granularity, device, false, &host, nullptr, nullptr, false, policy == "write_back", 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({0.25, 0}));
    std::vector<std::vector<std::string>> histories(8);
    for (int branch = 0; branch < 8; ++branch) {
        std::vector<int> tokens(static_cast<std::size_t>(points / 8) * pages * granularity);
        std::iota(tokens.begin(), tokens.end(), 1);
        tokens.front() = branch + 1;
        ContentHash prior;
        for (std::size_t page = 0; page < tokens.size() / granularity; ++page) {
            prior = HashPrefixPage(std::span{tokens}.subspan(page * granularity, granularity), prior);
            histories[branch].push_back(prior.ToString());
        }
        for (int p = 1; p <= points / 8; ++p) {
            const int end = p * pages * granularity;
            std::vector<BlockTable> tables(specs.size());
            auto admission = AdmitForTest(cache, tables, end);
            FatalCheck(admission.has_value(), "publication fits");
            cache.CacheCompletedBlocks(
                tables,
                RequestProgress{
                    .completed_pages = CompletedPages{.tokens = std::span{tokens}.first(end),
                                                      .prefix_hashes = std::span{histories[branch]}.first(p * pages),
                                                      .publish_state = true,
                                                      .boundary_kind = CacheBoundaryKind::kEndpoint},
                    .num_computed_tokens = end},
                admission->access_epoch);
            cache.Free(tables);
            for (std::uint32_t g = 0; g < specs.size(); ++g) {
                std::vector<CacheKey> keys;
                if (cache.Store().GroupIsState(g))
                    keys.push_back({.group_id = g, .content_hash = ContentHash{histories[branch][p * pages - 1]}});
                else if (p <= points / 16)
                    keys = cache.Store().KeysForGroup(std::span{histories[branch]}.subspan((p - 1) * pages, pages), g);
                for (const auto& key : keys) {
                    if (!cache.GroupPrefixIndex(g).Contains(device, key)) continue;
                    auto block = host.AcquireBlock(g);
                    cache.Host().CacheHostBlock(block, key, std::nullopt);
                    if (g == 1) {
                        const auto location = cache.Store().LocationOf(device, g, key);
                        FatalCheck(location.has_value(), "mixed State has a Device source");
                        FatalCheck(CacheCoordinatorTestAccess::EvictAloneInto(
                                       cache, g, *location, &CacheEvictor::DeviceEvictionStats::admission, nullptr),
                                   "mixed State source is unpinned");
                    }
                }
            }
        }
    }
    std::vector<CacheBlockRef> device_pins, host_pins;
    while (device.NumEmptyLcmBlocks()) device_pins.push_back(device.AcquireBlock(0));
    while (host.NumEmptyLcmBlocks()) host_pins.push_back(host.AcquireBlock(0));
    // An unregistered real entry forces the general ownership path.
    device_pins.pop_back();
    auto orphan = device.AcquireBlock(0);
    const std::array<int, 4> orphan_tokens{-1, 2, 3, 4};
    cache.GroupPrefixIndex(0).Register(
        device, orphan, {.group_id = 0, .content_hash = HashPrefixPage(orphan_tokens, {})},
        CacheCoordinatorTestAccess::NextAccessEpoch(cache), 0, CacheBoundaryKind::kChunk, nullptr, {});
    auto& store = cache.Store();
    std::cout << "points,groups,leaves,cut,policy,cpu_p50_ms,cpu_max_ms,selected\n";
    for (const auto cut : cuts) {
        std::vector<double> times;
        std::size_t selected = 0;
        const auto plan = [&] {
            std::pmr::monotonic_buffer_resource arena;
            AdmissionCandidateConstraints constraints{&arena};
            auto demands = EmptyBlockDemands(store);
            demands[0].any_bucket_blocks = cut;
            auto result = PlanTieredDeviceEviction(store, constraints, demands, &arena);
            FatalCheck(result.has_value(), "pressure plan fits");
            selected = 0;
            for (const auto& victim : result->victims) selected += victim.members.size();
        };
        for (int repeat = 0; repeat < 9; ++repeat) {
            const auto before = CpuNs();
            plan();
            if (repeat >= 2) times.push_back((CpuNs() - before) / 1e6);
        }
        std::ranges::sort(times);
        const auto stats = store.RecoveryDependencies().GetStats();
        std::cout << points << ',' << specs.size() << ',' << stats.leaves << ',' << cut << ',' << policy << ','
                  << times[times.size() / 2] << ',' << times.back() << ',' << selected << '\n';
        std::cerr << "cut," << cut << '\n';
        Profile profile;
        auto* previous = SetGdsProfileSinkForThread(&profile);
        plan();
        SetGdsProfileSinkForThread(previous);
    }
}
