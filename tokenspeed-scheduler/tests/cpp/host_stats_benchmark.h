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

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "full_cache_benchmark.h"

namespace tokenspeed::benchmark {

struct HostStatsConfig {
    std::int32_t entries_per_group;
    std::int32_t num_groups;
    std::int32_t pinned_entries;

    // Extra usable Host blocks beyond the populated entries so mutation samples
    // can acquire fresh blocks for Register and Relocate without evicting.
    static constexpr std::int32_t kMutationHeadroom = 8;
    static constexpr std::int32_t kPageSize = 16;

    std::int64_t TotalEntries() const { return std::int64_t{entries_per_group} * num_groups; }

    void Validate() const {
        Require(entries_per_group > 0 && num_groups > 0, "entries_per_group and num_groups must be positive");
        Require(pinned_entries >= 0, "pinned_entries must be nonnegative");
        const std::int64_t total = TotalEntries();
        Require(total + kMutationHeadroom + 1 <= std::numeric_limits<std::int32_t>::max(),
                "Host pool capacity must fit int32");
        Require(pinned_entries <= total, "pinned_entries must not exceed total Host entries");
    }
};

inline SchedulerConfig MakeHostStatsSchedulerConfig(const HostStatsConfig& workload) {
    workload.Validate();
    const std::int64_t host_usable = workload.TotalEntries() + HostStatsConfig::kMutationHeadroom;
    const std::int32_t host_total_pages = static_cast<std::int32_t>(host_usable + 1);
    SchedulerConfig config{};
    config.prefix_granularity = HostStatsConfig::kPageSize;
    config.device_allocator.total_pages = 32;
    config.host_allocator.total_pages = host_total_pages;
    config.snapshot_allocator.total_pages = 1;
    config.max_retracted_requests = 0;
    config.max_scheduled_tokens = HostStatsConfig::kPageSize * 4;
    config.max_batch_size = 4;
    config.max_resident_requests = config.max_batch_size;
    config.decode_input_tokens = 1;
    config.overlap_schedule_depth = 0;
    config.disable_l2_cache = false;
    config.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
    // No Host store hold: every pinned store goes out in the plan that
    // started it.
    config.host_store_hold_max_plans = 0;
    config.host_store_hold_max_blocks = 0;
    config.enable_l3_storage = false;
    config.enable_kv_cache_events = false;
    config.enable_short_prefill_first = false;
    config.role = Role::kFused;
    config.disable_prefix_cache = false;
    config.prefix_replay_tokens = 1;
    config.checkpoint_retention_requests = 0;
    config.host_group_packing.assign(static_cast<std::size_t>(workload.num_groups), 1);
    config.cache_groups.reserve(static_cast<std::size_t>(workload.num_groups));
    for (std::int32_t g = 0; g < workload.num_groups; ++g) {
        config.cache_groups.push_back(CacheGroupConfig{
            .group_id = "host_group_" + std::to_string(g),
            .block_granularity = HostStatsConfig::kPageSize,
            .total_pages = config.device_allocator.total_pages,
            .attn_kind = AttnKind::kFull,
        });
    }
    return config;
}

inline ContentHash MakeHostStatsDigest(std::uint64_t salt, std::uint64_t index) {
    auto mix = [](std::uint64_t x) {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    };
    ContentHash::Digest digest{};
    const std::array<std::uint64_t, 4> words{
        mix(salt ^ (index * 0x9e3779b97f4a7c15ULL)),
        mix((salt << 1) ^ (index + 1ULL)),
        mix((salt << 2) ^ (index + 2ULL)),
        mix((salt << 3) ^ (index + 3ULL)),
    };
    for (std::size_t w = 0; w < words.size(); ++w) {
        for (std::size_t b = 0; b < 8; ++b) {
            digest[w * 8 + b] = static_cast<std::uint8_t>((words[w] >> (b * 8)) & 0xffU);
        }
    }
    return ContentHash{digest};
}

struct HostStatsQuerySample {
    Duration query;
    std::int32_t host_total_blocks{0};
    std::int32_t host_free_blocks{0};
    std::int32_t host_cached_entries{0};
    std::int32_t host_pinned_entries{0};
    std::uint64_t checksum{0};
};

struct HostStatsMutationSample {
    Duration mutate;
    std::int32_t host_cached_entries{0};
    std::int32_t host_pinned_entries{0};
    std::uint64_t checksum{0};
};

// Populates a real Scheduler's Host L2 pool across `num_groups` groups outside
// the measured region, holding `pinned_entries` references distributed across
// groups. Query samples measure the exact Host summary getters that the Rust
// event loop calls; mutation samples measure pin/unpin, register, relocate,
// and eviction on group 0 to guard against shifting query work onto writes.
class HostStatsWorkload {
public:
    explicit HostStatsWorkload(HostStatsConfig config)
        : config_(config),
          scheduler_(MakeHostStatsSchedulerConfig(config)),
          pinned_refs_{},
          probe_key_{},
          expected_total_blocks_(static_cast<std::int32_t>(config.TotalEntries() + HostStatsConfig::kMutationHeadroom)),
          expected_free_blocks_(HostStatsConfig::kMutationHeadroom),
          expected_cached_entries_(static_cast<std::int32_t>(config.TotalEntries())),
          next_mutation_id_(1),
          checksum_(0) {
        CacheCoordinator& coordinator = SchedulerTestAccess::Coordinator(scheduler_);
        CacheStore& store = CacheCoordinatorTestAccess::Store(coordinator);
        BlockPool* host_pool = store.HostPool();
        Require(host_pool != nullptr, "Host stats benchmark requires an enabled Host pool");

        pinned_refs_.reserve(static_cast<std::size_t>(config_.pinned_entries));
        // Distribute extra pins to higher-indexed groups so group 0 stays at
        // base_pins_per_group (< entries_per_group whenever pinned_entries <
        // TotalEntries()), keeping its tail entry unpinned for 1 -> 2 -> 1
        // pin/unpin mutation cycles.
        const std::int32_t base_pins_per_group = config_.pinned_entries / config_.num_groups;
        const std::int32_t extra_pin_groups = config_.pinned_entries % config_.num_groups;
        for (std::int32_t g = 0; g < config_.num_groups; ++g) {
            const std::int32_t group_pins = base_pins_per_group + (g >= config_.num_groups - extra_pin_groups ? 1 : 0);
            for (std::int32_t i = 0; i < config_.entries_per_group; ++i) {
                const CacheKey key{
                    .group_id = static_cast<std::uint32_t>(g),
                    .content_hash =
                        MakeHostStatsDigest(static_cast<std::uint64_t>(g) + 1ULL, static_cast<std::uint64_t>(i)),
                };
                CacheBlockRef block = host_pool->AcquireBlock(static_cast<std::uint32_t>(g));
                coordinator.Host().CacheHostBlock(block, key, std::nullopt);
                if (i < group_pins) {
                    pinned_refs_.push_back(std::move(block));
                }
                if (g == 0 && i == config_.entries_per_group - 1) {
                    probe_key_ = key;
                }
            }
        }
        Require(static_cast<std::int32_t>(pinned_refs_.size()) == config_.pinned_entries,
                "setup must retain the requested pinned Host entries");
        if (config_.pinned_entries < config_.TotalEntries()) {
            Require(base_pins_per_group < config_.entries_per_group,
                    "group 0 must retain an unpinned probe entry when not all entries are pinned");
        }
        Require(scheduler_.HostPoolTotalBlocks() == expected_total_blocks_, "unexpected initial Host total blocks");
        Require(scheduler_.HostPoolFreeBlocks() == expected_free_blocks_, "unexpected initial Host free blocks");
        Require(scheduler_.HostPoolCachedBlocks() == expected_cached_entries_,
                "unexpected initial Host cached entries");
        Require(scheduler_.HostPoolPinnedBlocks() == config_.pinned_entries, "unexpected initial Host pinned entries");
    }

    // Marked noinline so Callgrind collects all four Host summary getters
    // (including inline HostPoolTotalBlocks and HostPoolFreeBlocks) as one
    // bounded query step, while inclusive checks still verify HostCache calls.
    [[gnu::noinline]] std::uint64_t RunQueryStep(std::int32_t& last_total, std::int32_t& last_free,
                                                 std::int32_t& last_cached, std::int32_t& last_pinned) const {
        const std::int32_t total = scheduler_.HostPoolTotalBlocks();
        const std::int32_t free_blocks = scheduler_.HostPoolFreeBlocks();
        const std::int32_t cached = scheduler_.HostPoolCachedBlocks();
        const std::int32_t pinned = scheduler_.HostPoolPinnedBlocks();
        last_total = total;
        last_free = free_blocks;
        last_cached = cached;
        last_pinned = pinned;
        return static_cast<std::uint64_t>(total) + static_cast<std::uint64_t>(free_blocks) +
               static_cast<std::uint64_t>(cached) + static_cast<std::uint64_t>(pinned);
    }

    HostStatsQuerySample RunQuerySample(std::int32_t queries_per_sample) {
        Require(queries_per_sample > 0, "queries_per_sample must be positive");
        std::int32_t last_total = 0;
        std::int32_t last_free = 0;
        std::int32_t last_cached = 0;
        std::int32_t last_pinned = 0;
        std::uint64_t sample_checksum = 0;
        const Duration query = Measure([&] {
            for (std::int32_t q = 0; q < queries_per_sample; ++q) {
                sample_checksum += RunQueryStep(last_total, last_free, last_cached, last_pinned);
            }
        });
        Require(last_total == expected_total_blocks_, "unexpected Host total blocks");
        Require(last_free == expected_free_blocks_, "unexpected Host free blocks");
        Require(last_cached == expected_cached_entries_, "unexpected Host cached entries");
        Require(last_pinned == config_.pinned_entries, "unexpected Host pinned entries");
        checksum_ += sample_checksum;
        return HostStatsQuerySample{
            .query = query,
            .host_total_blocks = last_total,
            .host_free_blocks = last_free,
            .host_cached_entries = last_cached,
            .host_pinned_entries = last_pinned,
            .checksum = checksum_,
        };
    }

    // Marked noinline so Callgrind can collect all write-side Host operations
    // (including header-defined PrefixCacheIndex::Find and Relocate) as one
    // bounded step.
    [[gnu::noinline]] std::uint64_t RunMutationStep(std::uint64_t mutation_id) {
        CacheCoordinator& coordinator = SchedulerTestAccess::Coordinator(scheduler_);
        CacheStore& store = CacheCoordinatorTestAccess::Store(coordinator);
        BlockPool& host_pool = *store.HostPool();
        PrefixCacheIndex& group0_index = store.Groups()[0].Index();
        std::uint64_t step_checksum = 0;

        // 1. Pin and unpin an existing indexed Host entry (1 -> 2 -> 1).
        {
            CacheBlockRef held = group0_index.Find(host_pool, probe_key_);
            Require(static_cast<bool>(held), "probe Host entry must stay indexed");
            step_checksum += static_cast<std::uint64_t>(held->Location().lcm_block_id);
        }

        // 2. Register a fresh Host block, relocate it while pinned, unpin, and evict.
        constexpr std::uint64_t kTransientSalt = 0x5452414e5349454eULL;
        const CacheKey transient_key{
            .group_id = 0,
            .content_hash = MakeHostStatsDigest(kTransientSalt, mutation_id),
        };
        CacheBlockRef fresh = host_pool.AcquireBlock(0);
        coordinator.Host().CacheHostBlock(fresh, transient_key, std::nullopt);
        const CacheBlockLocation from = fresh->Location();
        CacheBlockRef dest = host_pool.AcquireBlock(0);
        group0_index.Relocate(host_pool, from, dest);
        step_checksum += static_cast<std::uint64_t>(dest->Location().lcm_block_id);
        fresh.reset();
        dest.reset();

        Require(CacheCoordinatorTestAccess::EvictHostCachedBlock(coordinator, transient_key),
                "transient Host block must be evictable once unpinned");
        return step_checksum;
    }

    HostStatsMutationSample RunMutationSample(std::int32_t ops_per_sample) {
        Require(ops_per_sample > 0, "ops_per_sample must be positive");
        std::uint64_t sample_checksum = 0;
        const Duration mutate = Measure([&] {
            for (std::int32_t op = 0; op < ops_per_sample; ++op) {
                sample_checksum += RunMutationStep(next_mutation_id_++);
            }
        });
        const std::int32_t cached = scheduler_.HostPoolCachedBlocks();
        const std::int32_t pinned = scheduler_.HostPoolPinnedBlocks();
        Require(cached == expected_cached_entries_, "mutation sample leaked or lost Host cached entries");
        Require(pinned == config_.pinned_entries, "mutation sample drifted Host pinned entries");
        Require(scheduler_.HostPoolFreeBlocks() == expected_free_blocks_, "mutation sample leaked Host free blocks");
        checksum_ += sample_checksum;
        return HostStatsMutationSample{
            .mutate = mutate,
            .host_cached_entries = cached,
            .host_pinned_entries = pinned,
            .checksum = checksum_,
        };
    }

    const HostStatsConfig& Config() const { return config_; }
    std::int32_t ExpectedTotalBlocks() const { return expected_total_blocks_; }
    std::int32_t ExpectedFreeBlocks() const { return expected_free_blocks_; }
    std::int32_t ExpectedCachedEntries() const { return expected_cached_entries_; }

private:
    HostStatsConfig config_;
    Scheduler scheduler_;
    std::vector<CacheBlockRef> pinned_refs_;
    CacheKey probe_key_;
    std::int32_t expected_total_blocks_;
    std::int32_t expected_free_blocks_;
    std::int32_t expected_cached_entries_;
    std::uint64_t next_mutation_id_;
    std::uint64_t checksum_;
};

}  // namespace tokenspeed::benchmark
