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
#include <cstdint>
#include <cstring>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

#include "cache/coordinator/admission_planner.h"
#include "cache/coordinator/gds_tiered.h"
#include "cache/prefix/prefix_hasher.h"
#include "cache_test_access.h"

using namespace tokenspeed;

namespace {
std::uint64_t DoubleBits(double value) {
    std::uint64_t bits = 0;
    static_assert(sizeof(bits) == sizeof(value));
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

std::int64_t ThreadCpuTimeNs() {
    timespec time{};
    FatalCheck(clock_gettime(CLOCK_THREAD_CPUTIME_ID, &time) == 0, "benchmark thread CPU clock is available");
    return static_cast<std::int64_t>(time.tv_sec) * 1000000000 + time.tv_nsec;
}

std::uint64_t PlanSignature(const CacheStore& store, const PlannedEviction& eviction) {
    std::vector<std::string> entries;
    const auto key_text = [](const CacheKey& key) {
        return std::to_string(key.group_id) + ":" + key.content_hash.ToString() + ":" + std::to_string(key.page_offset);
    };
    for (const auto& set : eviction.victims)
        for (const auto& member : set.members) {
            const auto key = store.Groups()[member.group_id].Index().KeyOf(store.DevicePool(), member.location);
            entries.push_back("D:" + (key ? key_text(*key)
                                          : std::to_string(member.group_id) + ":" +
                                                std::to_string(member.location.lcm_block_id) + ":" +
                                                std::to_string(member.location.slot_index)));
        }
    if (eviction.gds && eviction.gds->tiered) {
        const auto& plan = *eviction.gds->tiered;
        for (const auto& member : plan.host_removals) {
            FatalCheck(member.key.has_value(), "benchmark Host victims are indexed");
            entries.push_back("H:" + key_text(*member.key));
        }
        for (const auto& key : plan.host_copies) entries.push_back("C:" + key_text(key));
        for (const auto& hash : plan.losses) entries.push_back("L:" + hash.ToString());
        for (const auto& hash : plan.fresh_rejections) entries.push_back("R:" + hash.ToString());
        entries.push_back("WD:" + std::to_string(DoubleBits(plan.stats.watermark)));
        entries.push_back("WH:" + std::to_string(DoubleBits(plan.stats.host_watermark)));
    }
    std::ranges::sort(entries);
    std::uint64_t signature = 14695981039346656037ULL;
    for (const auto& entry : entries) {
        for (const unsigned char byte : entry) signature = (signature ^ byte) * 1099511628211ULL;
        signature = (signature ^ '\n') * 1099511628211ULL;
    }
    return signature;
}
}  // namespace

// Compare read-only admission plans on an unchanged populated checkpoint chain.
// "blocked" has no reclaimable Host capacity; it measures migration/loss trials,
// not a populated large Host cache or a complete scheduler round. Mirrored
// and partial publish Host copies of all or half the checkpoint chain.
int main(int argc, char** argv) {
    if (argc != 9) {
        std::cerr << "usage: hybrid_policy_benchmark lru|gds none|blocked|free|mirrored|partial|mixed|mixed_blocked "
                     "points iterations "
                     "kv_blocks checkpoint_pages branches warmups\n";
        return 2;
    }
    const std::string policy = argv[1], host_mode = argv[2];
    const int points = std::stoi(argv[3]), iterations = std::stoi(argv[4]), kv_blocks = std::stoi(argv[5]),
              checkpoint_pages = std::stoi(argv[6]), branches = std::stoi(argv[7]), warmups = std::stoi(argv[8]);
    if ((policy != "lru" && policy != "gds") ||
        (host_mode != "none" && host_mode != "blocked" && host_mode != "free" && host_mode != "mirrored" &&
         host_mode != "partial" && host_mode != "mixed" && host_mode != "mixed_blocked") ||
        points < 2 || points > 100000 || iterations <= 0 || iterations > 100000 || kv_blocks < 1 ||
        kv_blocks > 100000 || checkpoint_pages < 1 || checkpoint_pages > 100000 || branches < 1 || branches > points ||
        points % branches != 0 || warmups < 0 || warmups > 100000)
        return 2;
    const bool write_back = host_mode != "none";
    constexpr std::int32_t page = 4;
    const bool mixed = host_mode == "mixed" || host_mode == "mixed_blocked";
    const int branch_points = points / branches;
    const int host_points = host_mode == "mirrored" || mixed ? points : host_mode == "partial" ? points / 2 : 0;
    const auto history_pages = static_cast<std::int64_t>(points) * checkpoint_pages;
    const auto device_parents = static_cast<std::int64_t>(points) * (2LL * checkpoint_pages + 2) + 32;
    const auto host_parents =
        static_cast<std::int64_t>(host_points) * (static_cast<std::int64_t>(checkpoint_pages) + 1) + 16;
    const auto branch_pages = history_pages / branches;
    if (branch_pages > std::numeric_limits<std::int32_t>::max() / page ||
        device_parents > std::numeric_limits<std::int32_t>::max() ||
        host_parents > std::numeric_limits<std::int32_t>::max())
        return 2;
    BlockPool device{static_cast<std::int32_t>(device_parents), {1, 1}},
        host{static_cast<std::int32_t>(host_parents), {1, 1}};
    const std::array specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = page},
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0}};
    auto cache = MakeCoordinator(specs, page, device, false, write_back ? &host : nullptr, nullptr, nullptr, false,
                                 write_back, 0);
    if (policy == "gds") cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({0.25, 0}));
    const auto& store = CacheCoordinatorTestAccess::Store(cache);
    std::vector<std::vector<std::string>> histories(static_cast<std::size_t>(branches));
    for (int branch = 0; branch < branches; ++branch) {
        std::vector<std::int32_t> tokens(static_cast<std::size_t>(branch_pages) * page);
        std::iota(tokens.begin(), tokens.end(), 1);
        tokens.front() = branch + 1;
        auto& hashes = histories[branch];
        ContentHash prior;
        for (std::int64_t i = 0; i < branch_pages; ++i) {
            prior = HashPrefixPage(std::span{tokens}.subspan(static_cast<std::size_t>(i) * page, page), prior);
            hashes.push_back(prior.ToString());
        }
        const int backed_points = host_mode == "mirrored"           ? branch_points
                                  : host_mode == "partial" || mixed ? branch_points / 2
                                                                    : 0;
        for (int i = 1; i <= branch_points; ++i) {
            const auto pages = static_cast<std::int32_t>(static_cast<std::int64_t>(i) * checkpoint_pages);
            const auto end = pages * page;
            std::vector<BlockTable> tables(2);
            auto admission = AdmitForTest(cache, tables, end);
            FatalCheck(admission.has_value(), "benchmark publication fits");
            cache.CacheCompletedBlocks(
                tables,
                RequestProgress{
                    .completed_pages = CompletedPages{.tokens = std::span{tokens}.first(static_cast<std::size_t>(end)),
                                                      .prefix_hashes = std::span{hashes}.first(pages),
                                                      .publish_state = true,
                                                      .boundary_kind = CacheBoundaryKind::kEndpoint},
                    .num_computed_tokens = end},
                admission->access_epoch);
            cache.Free(tables);
            // Back up each new suffix before later checkpoints watch it.
            // Final residency is unchanged; setup avoids repeated full walks.
            if (i <= backed_points)
                for (auto page_index = pages - checkpoint_pages; page_index < pages; ++page_index) {
                    auto block = host.AcquireBlock(0);
                    cache.Host().CacheHostBlock(block, {.group_id = 0, .content_hash = ContentHash{hashes[page_index]}},
                                                std::nullopt);
                }
        }
        const int backed_states = mixed ? branch_points : backed_points;
        for (int i = 1; i <= backed_states; ++i) {
            auto block = host.AcquireBlock(1);
            cache.Host().CacheHostBlock(
                block,
                {.group_id = 1,
                 .content_hash = ContentHash{hashes[static_cast<std::size_t>(i) * checkpoint_pages - 1]}},
                std::nullopt);
        }
    }
    if (mixed) {
        for (const auto& hashes : histories)
            for (int i = 1; i <= branch_points; ++i) {
                const CacheKey state{
                    .group_id = 1,
                    .content_hash = ContentHash{hashes[static_cast<std::size_t>(i) * checkpoint_pages - 1]}};
                const auto location = store.LocationOf(device, 1, state);
                FatalCheck(location.has_value(), "a mirrored State starts on Device");
                FatalCheck(CacheCoordinatorTestAccess::EvictAloneInto(
                               cache, 1, *location, &CacheEvictor::DeviceEvictionStats::admission, nullptr),
                           "a mirrored State can leave Device");
            }
        if (policy == "gds") {
            const auto stats = store.RecoveryDependencies().GetStats();
            FatalCheck(stats.device_ready == 0 && stats.ready == static_cast<std::size_t>(points),
                       "mixed points recover through Host State and Device KV");
        }
    }
    std::vector<CacheBlockRef> device_pins, host_pins;
    while (device.NumEmptyLcmBlocks()) device_pins.push_back(device.AcquireBlock(0));
    if (host_mode == "blocked" || host_mode == "mixed_blocked")
        while (host.NumEmptyLcmBlocks()) host_pins.push_back(host.AcquireBlock(0));
    std::array<BlockTable, 2> tables;
    const std::array<GroupDemand, 2> demand{
        GroupDemand{.table = &tables[0], .extent = DenseGrowth{page * kv_blocks}},
        GroupDemand{.table = &tables[1], .extent = StateStep{StateStep::Kind::kRotate}}};
    std::vector<double> timings;
    std::vector<double> cpu_timings;
    std::uint64_t victims = 0;
    for (int repeat = 0; repeat < iterations + warmups; ++repeat) {
        const auto cpu_begin = ThreadCpuTimeNs();
        const auto begin = std::chrono::steady_clock::now();
        {
            auto plan = planAdmission(store, CheckpointAging{}, cache.Prober().ProbePrefix({}), demand, std::nullopt,
                                      std::nullopt, {}, {}, write_back);
            FatalCheck(plan.has_value(), "benchmark pressure plan fits");
            for (const auto& set : plan->eviction.victims) victims += set.members.size();
        }
        const auto end = std::chrono::steady_clock::now();
        const auto cpu_end = ThreadCpuTimeNs();
        if (repeat >= warmups) {
            timings.push_back(std::chrono::duration<double, std::micro>(end - begin).count());
            cpu_timings.push_back(static_cast<double>(cpu_end - cpu_begin) / 1000);
        }
    }
    std::cerr << std::setprecision(12);
    for (std::size_t i = 0; i < timings.size(); ++i)
        std::cerr << "sample_us," << i << ',' << timings[i] << ',' << cpu_timings[i] << '\n';
    std::ranges::sort(timings);
    std::ranges::sort(cpu_timings);
    auto verification = planAdmission(store, CheckpointAging{}, cache.Prober().ProbePrefix({}), demand, std::nullopt,
                                      std::nullopt, {}, {}, write_back);
    FatalCheck(verification.has_value(), "benchmark verification plan fits");
    const auto signature = PlanSignature(store, verification->eviction);
    const auto stats = store.RecoveryDependencies().GetStats();
    const auto quantile = [&](std::size_t percent) { return timings[(timings.size() - 1) * percent / 100]; };
    std::cout
        << "policy,host,points,iterations,kv_blocks,checkpoint_pages,branches,warmups,p50_us,p95_us,p99_us,max_us,cpu_"
           "p50_us,cpu_"
           "p95_us,dependency_ranges,"
           "dependency_leaves,initial_ready,initial_device_ready,victim_checksum,plan_signature\n"
        << policy << ',' << host_mode << ',' << points << ',' << iterations << ',' << kv_blocks << ','
        << checkpoint_pages << ',' << branches << ',' << warmups << ',' << quantile(50) << ',' << quantile(95) << ','
        << quantile(99) << ',' << timings.back() << ',' << cpu_timings[(cpu_timings.size() - 1) * 50 / 100] << ','
        << cpu_timings[(cpu_timings.size() - 1) * 95 / 100] << ',' << stats.ranges << ',' << stats.leaves << ','
        << stats.ready << ',' << stats.device_ready << ',' << victims << ',' << signature << '\n';
}
