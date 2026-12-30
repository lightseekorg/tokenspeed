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

// Measures Host L2 write-back segment planning (`HostCache::AcquireHostSegments`)
// on a full Hybrid (Full KV + multi-State) Host pool under LRU. Keeps the number
// of evicted segments per step fixed while scaling the number of resident Host
// sessions so any O(N_Host_State) full-pool scan shows up immediately.

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "cache/coordinator/cache_coordinator.h"
#include "cache/prefix/prefix_hasher.h"
#include "cache_test_access.h"

namespace tokenspeed {
namespace {

constexpr std::int32_t kPrefixGranularity = 64;
constexpr std::int32_t kNumStateGroups = 3;
constexpr std::int32_t kNumGroups = 1 + kNumStateGroups;
constexpr std::int32_t kTailTokens = 32;

enum class HostSegmentMode : std::uint8_t {
    kLru,
    kLruTailFirst,
    kLruDemoted,
    kLruDiskClean,
    kLruTailFirstAged,
    kLruDiskCleanAged,
};

void Require(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "hybrid_host_segments benchmark: " << message << '\n';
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

HostSegmentMode ParseMode(std::string_view mode) {
    if (mode == "lru") return HostSegmentMode::kLru;
    if (mode == "lru_tail_first") return HostSegmentMode::kLruTailFirst;
    if (mode == "lru_demoted") return HostSegmentMode::kLruDemoted;
    if (mode == "lru_disk_clean") return HostSegmentMode::kLruDiskClean;
    if (mode == "lru_tail_first_aged") return HostSegmentMode::kLruTailFirstAged;
    if (mode == "lru_disk_clean_aged") return HostSegmentMode::kLruDiskCleanAged;
    Require(false,
            "mode must be lru, lru_tail_first, lru_demoted, lru_disk_clean, lru_tail_first_aged, or "
            "lru_disk_clean_aged");
    return HostSegmentMode::kLru;
}

std::int64_t ThreadCpuNs() {
    timespec now{};
    Require(clock_gettime(CLOCK_THREAD_CPUTIME_ID, &now) == 0, "thread CPU clock unavailable");
    return static_cast<std::int64_t>(now.tv_sec) * 1000000000 + now.tv_nsec;
}

struct SessionKeys {
    std::vector<CacheKey> kv_keys;
    std::vector<CacheKey> state_keys;
};

}  // namespace

namespace benchmark {

[[gnu::noinline]] std::uint64_t RunHybridHostSegmentsStep(CacheCoordinator& coordinator,
                                                          std::span<const std::uint32_t> group_ids,
                                                          std::span<const std::int32_t> buckets,
                                                          std::span<const HostCache::HostSegmentRows> segments,
                                                          HostCache::HostAllocationBatch& batch_out) {
    batch_out = coordinator.Host().AcquireHostSegments(group_ids, buckets, segments);
    Require(batch_out.stats.allocated == group_ids.size(),
            "host segment placement must allocate every requested block");
    std::uint64_t checksum = batch_out.stats.allocated;
    for (const CacheBlockRef& block : batch_out.blocks) {
        const CacheBlockLocation loc = block->Location();
        checksum += static_cast<std::uint64_t>(loc.lcm_block_id) * 31U + static_cast<std::uint64_t>(loc.slot_index + 1);
    }
    return checksum;
}

}  // namespace benchmark

namespace {

void Run(HostSegmentMode mode, std::string_view mode_name, std::int32_t num_sessions, std::int32_t blocks_per_session,
         std::int32_t segments_per_step, std::int32_t warmups, std::int32_t repeats) {
    const bool aged_mode = mode == HostSegmentMode::kLruTailFirstAged || mode == HostSegmentMode::kLruDiskCleanAged;
    const bool tail_first_mode = mode == HostSegmentMode::kLruTailFirst || mode == HostSegmentMode::kLruTailFirstAged;
    const bool use_disk = mode == HostSegmentMode::kLruDiskClean || mode == HostSegmentMode::kLruDiskCleanAged;
    const std::int32_t turns_per_session = aged_mode ? blocks_per_session : 1;

    Require(num_sessions >= 4, "num_sessions must be at least 4");
    Require(blocks_per_session >= (aged_mode ? 4 : 2), aged_mode ? "blocks_per_session must be at least 4 in aged modes"
                                                                 : "blocks_per_session must be at least 2");
    Require(blocks_per_session <= std::numeric_limits<std::int32_t>::max() / kPrefixGranularity,
            "blocks_per_session * kPrefixGranularity exceeds int32");
    const std::int32_t priority_victims = num_sessions / 4 + (num_sessions % 4 != 0 ? 1 : 0);
    const std::int32_t priority_start = num_sessions - priority_victims;
    Require(segments_per_step >= 1 && segments_per_step < num_sessions,
            "segments_per_step must lie in [1, num_sessions - 1]");
    Require(!aged_mode || segments_per_step <= priority_victims,
            "segments_per_step must not exceed single-turn priority victims in aged modes");
    Require(!aged_mode || std::int64_t{num_sessions} * 8 <= kMaxCheckpointRetentionRequests,
            "num_sessions exceeds kMaxCheckpointRetentionRequests in aged modes");
    Require(warmups >= 0 && repeats >= 1, "warmups must be non-negative and repeats positive");

    const std::int32_t full_packing = blocks_per_session;
    const std::int32_t parents_per_session = 1 + turns_per_session * kNumStateGroups;
    const std::int64_t host_parents_64 = static_cast<std::int64_t>(num_sessions) * parents_per_session;
    Require(host_parents_64 <= std::numeric_limits<std::int32_t>::max(), "host parents exceed int32");
    const auto host_parents = static_cast<std::int32_t>(host_parents_64);
    const std::int32_t device_parents = std::max<std::int32_t>(16, parents_per_session * 4);

    const std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kFull,
         .cache_blocks_per_lcm_block = full_packing,
         .block_granularity = kPrefixGranularity},
        {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
        {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
        {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    const std::vector<std::int32_t> packing{full_packing, 1, 1, 1};

    BlockPool device{device_parents, packing};
    BlockPool host{host_parents, packing};
    std::optional<BlockPool> disk;
    if (use_disk) {
        disk.emplace(host_parents, packing);
    }
    const std::int64_t retention_requests =
        aged_mode ? std::max<std::int64_t>(4096, std::int64_t{num_sessions} * 8) : 0;
    auto coordinator =
        MakeCoordinator(specs, kPrefixGranularity, device, /*enable_l3_storage=*/false, &host,
                        use_disk ? &*disk : nullptr, /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true, retention_requests);
    if (tail_first_mode) {
        auto cfg = PrefixCacheEvictionConfig::Lru();
        cfg.evict_host_tail_checkpoints_first = true;
        coordinator.ConfigureEviction(std::move(cfg));
    } else if (mode == HostSegmentMode::kLruDemoted) {
        coordinator.SetCheckpointDemotion(true);
    }

    std::int64_t next_session_id = 1;
    std::vector<std::int32_t> token_buf(static_cast<std::size_t>(blocks_per_session) * kPrefixGranularity);

    // Publishes one fresh session on Device (1 turn in steady modes, or
    // `turns_per_session` turns in aged modes so earlier aligned turns become
    // aged Host checkpoints), copies every block onto Host (using pre-allocated
    // Host blocks when provided), optionally mirrors onto Disk or demotes its
    // State checkpoints, then evicts from Device.
    const auto install_session = [&](bool as_tail, bool multi_turn, bool mirror_disk, bool demote_state,
                                     std::span<CacheBlockRef> preallocated_kv,
                                     std::span<CacheBlockRef> preallocated_state) {
        const std::int64_t sid = next_session_id++;
        const std::int32_t full_pages = as_tail ? blocks_per_session - 1 : blocks_per_session;
        const std::int32_t total_tokens = full_pages * kPrefixGranularity + (as_tail ? kTailTokens : 0);
        for (std::int32_t t = 0; t < total_tokens; ++t) {
            token_buf[static_cast<std::size_t>(t)] = static_cast<std::int32_t>((sid * 1009 + t) & 0x7fffffff);
        }
        std::vector<std::string> hashes;
        hashes.reserve(static_cast<std::size_t>(full_pages));
        ContentHash prior;
        for (std::int32_t p = 0; p < full_pages; ++p) {
            const auto off = static_cast<std::size_t>(p) * static_cast<std::size_t>(kPrefixGranularity);
            prior = HashPrefixPage(std::span{token_buf}.subspan(off, kPrefixGranularity), prior);
            hashes.push_back(prior.ToString());
        }
        std::optional<TailPublication> tail;
        if (as_tail) {
            const auto off = static_cast<std::size_t>(full_pages) * static_cast<std::size_t>(kPrefixGranularity);
            tail = TailPublication{
                .tail_tokens = kTailTokens,
                .hash = HashPrefixPage(std::span{token_buf}.subspan(off, kTailTokens), prior),
            };
        }

        const auto publish_turn = [&](std::int32_t turn_full_pages, const std::optional<TailPublication>& turn_tail) {
            const std::int32_t turn_tokens =
                turn_full_pages * kPrefixGranularity + (turn_tail ? turn_tail->tail_tokens : 0);
            std::vector<BlockTable> tables(kNumGroups);
            std::vector<GroupDemand> demands;
            demands.reserve(kNumGroups);
            auto probe =
                coordinator.Prober().ProbePrefix(std::span{hashes}.first(static_cast<std::size_t>(turn_full_pages)));
            const std::int32_t matched_pages = probe.device.full_page_tokens / kPrefixGranularity;
            demands.push_back(GroupDemand{.table = &tables[0], .extent = DenseGrowth{turn_tokens}});
            for (std::int32_t g = 1; g < kNumGroups; ++g) {
                demands.push_back(GroupDemand{.table = &tables[static_cast<std::size_t>(g)],
                                              .extent = StateStep{StateStep::Kind::kRotate}});
            }
            const AdmissionOutcome outcome =
                coordinator.Admit(std::move(probe), demands, RequestProgress{}, {}, std::nullopt, std::nullopt, {}, {});
            const auto* admit = std::get_if<AdmissionResult>(&outcome);
            Require(admit != nullptr, "setup Device admission must fit");
            const std::uint64_t epoch = admit->access_epoch;
            coordinator.CacheCompletedBlocks(
                tables,
                RequestProgress{
                    .completed_pages =
                        CompletedPages{
                            .tokens = std::span{token_buf}.first(static_cast<std::size_t>(turn_tokens)),
                            .prefix_hashes = std::span{hashes}.first(static_cast<std::size_t>(turn_full_pages)),
                            .first_new_prefix_page = matched_pages,
                            .tail = turn_tail,
                            .publish_state = true,
                            .boundary_kind = CacheBoundaryKind::kEndpoint,
                        },
                    .num_computed_tokens = turn_tokens,
                },
                epoch);
            coordinator.Free(tables);
        };

        SessionKeys keys;
        keys.kv_keys.reserve(static_cast<std::size_t>(blocks_per_session));
        for (const std::string& h : hashes) {
            keys.kv_keys.push_back(CacheKey{.group_id = 0, .content_hash = ContentHash{h}, .page_offset = 0});
        }
        if (tail) {
            keys.kv_keys.push_back(CacheKey{.group_id = 0, .content_hash = tail->hash, .page_offset = 0});
        }

        if (multi_turn) {
            keys.state_keys.reserve(static_cast<std::size_t>(turns_per_session) * kNumStateGroups);
            for (std::int32_t turn = 1; turn <= turns_per_session; ++turn) {
                publish_turn(turn, std::nullopt);
                const ContentHash ckpt_hash{hashes[static_cast<std::size_t>(turn - 1)]};
                for (std::uint32_t g = 1; g < static_cast<std::uint32_t>(kNumGroups); ++g) {
                    keys.state_keys.push_back(CacheKey{.group_id = g, .content_hash = ckpt_hash, .page_offset = 0});
                }
            }
        } else {
            publish_turn(full_pages, tail);
            const ContentHash ckpt_hash = tail ? tail->hash : ContentHash{hashes.back()};
            keys.state_keys.reserve(kNumStateGroups);
            for (std::uint32_t g = 1; g < static_cast<std::uint32_t>(kNumGroups); ++g) {
                keys.state_keys.push_back(CacheKey{.group_id = g, .content_hash = ckpt_hash, .page_offset = 0});
            }
        }

        const auto copy_to_host_and_disk = [&](const CacheKey& key, CacheBlockRef* provided_host_block) {
            const auto dev_loc = CacheCoordinatorTestAccess::DeviceLocationOf(coordinator, key.group_id, key);
            Require(dev_loc.has_value(), "published Device block must exist");
            const auto meta = coordinator.GroupPrefixIndex(key.group_id).MetadataFor(device, *dev_loc);
            Require(meta.has_value(), "published Device block must carry metadata");
            CacheBlockRef hblock =
                provided_host_block != nullptr ? std::move(*provided_host_block) : host.AcquireBlock(key.group_id);
            Require(static_cast<bool>(hblock), "Host block acquisition must succeed");
            coordinator.Host().CacheHostBlock(hblock, key, meta);
            if (mirror_disk) {
                CacheBlockRef dblock = disk->AcquireBlock(key.group_id);
                Require(static_cast<bool>(dblock), "Disk block acquisition must succeed");
                coordinator.Disk().CacheDiskBlock(dblock, key, *meta);
            }
        };

        for (std::size_t i = 0; i < keys.kv_keys.size(); ++i) {
            copy_to_host_and_disk(keys.kv_keys[i], preallocated_kv.empty() ? nullptr : &preallocated_kv[i]);
        }
        for (std::size_t i = 0; i < keys.state_keys.size(); ++i) {
            copy_to_host_and_disk(keys.state_keys[i], preallocated_state.empty() ? nullptr : &preallocated_state[i]);
        }

        for (const CacheKey& key : keys.kv_keys) {
            if (const auto loc = CacheCoordinatorTestAccess::DeviceLocationOf(coordinator, key.group_id, key)) {
                (void)CacheCoordinatorTestAccess::EvictCachedBlock(coordinator, key.group_id, *loc);
            }
        }
        for (const CacheKey& key : keys.state_keys) {
            if (const auto loc = CacheCoordinatorTestAccess::DeviceLocationOf(coordinator, key.group_id, key)) {
                (void)CacheCoordinatorTestAccess::EvictCachedBlock(coordinator, key.group_id, *loc);
            }
        }
        (void)coordinator.TakeEvictedSegments();

        if (demote_state) {
            const std::int32_t demoted = coordinator.DemoteEntries(keys.state_keys);
            Require(demoted == kNumStateGroups, "every Host State entry of demoted session must demote");
        }
    };

    // Populate the full Host L2 pool.
    std::vector<CacheBlockRef> spare_host_blocks;
    for (std::int32_t s = 0; s < num_sessions; ++s) {
        bool as_tail = (s % 2 == 1);
        bool multi_turn = false;
        bool mirror_disk = false;
        bool demote_state = false;
        if (tail_first_mode) {
            // Put aligned sessions (multi-turn aged in aged mode) at older epochs
            // and 1-turn tail sessions at newer epochs so tail-first lookup must
            // jump past all aged aligned checkpoints.
            as_tail = (s >= priority_start);
            multi_turn = aged_mode && !as_tail;
        } else if (mode == HostSegmentMode::kLruDemoted) {
            // Put demoted checkpoints at the newest end to stress demoted lookup.
            demote_state = (s >= priority_start);
        } else if (use_disk) {
            // Mirror the newest quarter (1-turn aligned sessions) on Disk so
            // clean lookup must jump past all older (and multi-turn aged, in
            // aged mode) dirty sessions.
            as_tail = false;
            mirror_disk = (s >= priority_start);
            multi_turn = aged_mode && !mirror_disk;
        }
        install_session(as_tail, multi_turn, mirror_disk, demote_state, {}, {});
    }
    if (aged_mode && host.NumEmptyLcmBlocks() > 0) {
        // Fill the State parents left unused by 1-turn tail sessions so the
        // Host pool starts completely full.
        spare_host_blocks = host.AcquireBlocks(1, host.NumEmptyLcmBlocks());
    }
    Require(host.NumEmptyLcmBlocks() == 0, "Host pool must be completely full before benchmarking");
    Require(host.NumFreeSlots(0) == 0, "Host KV group must have zero free slots before benchmarking");
    std::int64_t initial_host_state_entries = 0;
    for (std::uint32_t g = 1; g < static_cast<std::uint32_t>(kNumGroups); ++g) {
        initial_host_state_entries += coordinator.GroupPrefixIndex(g).NumEntries(host);
    }

    // Build the fixed per-step segment request: `segments_per_step` segments,
    // each requesting `blocks_per_session` Full KV blocks and `kNumStateGroups` State blocks.
    const std::size_t rows_per_segment =
        static_cast<std::size_t>(blocks_per_session) + static_cast<std::size_t>(kNumStateGroups);
    std::vector<std::uint32_t> group_ids;
    group_ids.reserve(rows_per_segment * static_cast<std::size_t>(segments_per_step));
    std::vector<HostCache::HostSegmentRows> segments;
    segments.reserve(static_cast<std::size_t>(segments_per_step));
    for (std::int32_t seg = 0; seg < segments_per_step; ++seg) {
        const std::size_t first = group_ids.size();
        for (std::int32_t k = 0; k < blocks_per_session; ++k) {
            group_ids.push_back(0);
        }
        for (std::uint32_t g = 1; g < static_cast<std::uint32_t>(kNumGroups); ++g) {
            group_ids.push_back(g);
        }
        segments.push_back(HostCache::HostSegmentRows{.first_row = first, .past_end_row = group_ids.size()});
    }
    const std::vector<std::int32_t> buckets(group_ids.size(), 0);

    const auto refill_from_batch = [&](HostCache::HostAllocationBatch& batch, std::int32_t step_index) {
        // Re-clean Disk once up front if it lacks room for the whole batch so
        // invalidation never dirties sessions already refilled in this batch.
        const std::int64_t batch_disk_parents = std::int64_t{segments_per_step} * (1 + kNumStateGroups);
        if (use_disk && disk->NumEmptyLcmBlocks() < batch_disk_parents) {
            coordinator.Evictor().InvalidateDiskEntries();
        }
        const bool mirror_disk = use_disk && disk->NumEmptyLcmBlocks() >= batch_disk_parents;
        for (std::int32_t seg = 0; seg < segments_per_step; ++seg) {
            const std::size_t base = static_cast<std::size_t>(seg) * rows_per_segment;
            auto kv_span = std::span{batch.blocks}.subspan(base, static_cast<std::size_t>(blocks_per_session));
            auto state_span =
                std::span{batch.blocks}.subspan(base + static_cast<std::size_t>(blocks_per_session), kNumStateGroups);
            const bool as_tail = tail_first_mode ? true : (use_disk ? false : ((step_index + seg) % 2 == 1));
            const bool demote_state = mode == HostSegmentMode::kLruDemoted;
            install_session(as_tail, /*multi_turn=*/false, mirror_disk, demote_state, kv_span, state_span);
        }
        batch.blocks.clear();
        Require(host.NumEmptyLcmBlocks() == 0, "Host pool must stay full across samples");
    };

    HostCache::HostAllocationBatch batch;
    for (std::int32_t i = 0; i < warmups; ++i) {
        (void)benchmark::RunHybridHostSegmentsStep(coordinator, group_ids, buckets, segments, batch);
        refill_from_batch(batch, i);
    }

    std::vector<double> wall_us;
    std::vector<double> cpu_us;
    wall_us.reserve(static_cast<std::size_t>(repeats));
    cpu_us.reserve(static_cast<std::size_t>(repeats));
    std::uint64_t checksum = 0;
    for (std::int32_t i = 0; i < repeats; ++i) {
        const auto wall_start = std::chrono::steady_clock::now();
        const auto cpu_start = ThreadCpuNs();
        checksum += benchmark::RunHybridHostSegmentsStep(coordinator, group_ids, buckets, segments, batch);
        const auto cpu_end = ThreadCpuNs();
        const auto wall_end = std::chrono::steady_clock::now();
        wall_us.push_back(std::chrono::duration<double, std::micro>(wall_end - wall_start).count());
        cpu_us.push_back(static_cast<double>(cpu_end - cpu_start) / 1000.0);
        refill_from_batch(batch, warmups + i);
    }

    std::ranges::sort(wall_us);
    std::ranges::sort(cpu_us);
    const auto quantile = [](const std::vector<double>& values, std::size_t percent) {
        return values[(values.size() - 1) * percent / 100];
    };
    std::cout << std::setprecision(6) << "{\"benchmark\":\"hybrid_host_segments\",\"mode\":\"" << mode_name
              << "\",\"num_sessions\":" << num_sessions << ",\"host_parents\":" << host_parents
              << ",\"host_state_entries\":" << initial_host_state_entries
              << ",\"blocks_per_session\":" << blocks_per_session << ",\"segments_per_step\":" << segments_per_step
              << ",\"warmups\":" << warmups << ",\"repeats\":" << repeats
              << ",\"wall_p50_us\":" << quantile(wall_us, 50) << ",\"wall_p95_us\":" << quantile(wall_us, 95)
              << ",\"cpu_p50_us\":" << quantile(cpu_us, 50) << ",\"cpu_p95_us\":" << quantile(cpu_us, 95)
              << ",\"checksum\":" << checksum << "}\n"
              << std::flush;
}

}  // namespace
}  // namespace tokenspeed

int main(int argc, char** argv) {
    if (argc != 7) {
        std::cerr << "usage: hybrid_host_segments_benchmark "
                     "lru|lru_tail_first|lru_demoted|lru_disk_clean|lru_tail_first_aged|lru_disk_clean_aged "
                     "NUM_SESSIONS BLOCKS_PER_SESSION SEGMENTS_PER_STEP WARMUPS REPEATS\n";
        return 2;
    }
    const std::string_view mode_name = argv[1];
    tokenspeed::Run(tokenspeed::ParseMode(mode_name), mode_name, tokenspeed::ParseNonnegative(argv[2]),
                    tokenspeed::ParseNonnegative(argv[3]), tokenspeed::ParseNonnegative(argv[4]),
                    tokenspeed::ParseNonnegative(argv[5]), tokenspeed::ParseNonnegative(argv[6]));
    return 0;
}
