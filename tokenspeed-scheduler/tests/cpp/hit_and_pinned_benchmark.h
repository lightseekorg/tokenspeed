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

#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "full_cache_benchmark.h"

namespace tokenspeed::benchmark {

enum class HitAndPinnedMode {
    // 100% Device prefix hits mirrored on a local Host L2 under write-back,
    // measuring hit reacquisition and paired Host recency refresh with zero
    // evictions.
    kHitReacquire,
    // Full write-back Device pool with 100% of cached entries pinned by active
    // requests. With one prefix-closed write-back group, Device segment ranking
    // uses the pinned-entry bound, so rejected admissions short-circuit via
    // NumEntries - NumPinnedEntries == 0 in CouldFitAfterEviction without
    // walking ranked segments or touching available_order.
    kAllPinnedReject,
    // Full write-through Device pool with 100% of cached entries pinned by
    // active requests. The first rejected admission lazily
    // suspends every pinned entry out of available_order, and steady-state
    // rejections stay O(groups) via PotentiallyEvictableEntries() == 0 without
    // rescanning pinned entries.
    kAllPinnedRejectWriteThrough,
};

inline bool IsAllPinnedMode(HitAndPinnedMode mode) {
    switch (mode) {
        case HitAndPinnedMode::kHitReacquire:
            return false;
        case HitAndPinnedMode::kAllPinnedReject:
        case HitAndPinnedMode::kAllPinnedRejectWriteThrough:
            return true;
    }
    Require(false, "unsupported HitAndPinnedMode");
    return false;
}

struct HitAndPinnedConfig {
    std::int32_t branches;
    std::int32_t pages_per_branch;
    std::int32_t query_pages;
    HitAndPinnedMode mode;

    static constexpr std::int32_t kPageSize = 16;

    std::int64_t TotalPages() const { return std::int64_t{branches} * pages_per_branch; }

    void Validate() const {
        Require(branches > 0 && pages_per_branch > 0 && query_pages > 0,
                "branches, pages_per_branch, and query_pages must be positive");
        const std::int64_t total_pages = TotalPages();
        if (mode == HitAndPinnedMode::kHitReacquire) {
            Require(query_pages <= pages_per_branch, "query_pages must not exceed pages_per_branch for hit_reacquire");
        } else {
            Require(query_pages <= total_pages, "query_pages must not exceed total_pages for all-pinned modes");
        }
        Require(total_pages + 1 <= std::numeric_limits<std::int32_t>::max(), "pool pages must fit int32");
        Require(std::int64_t{pages_per_branch} * kPageSize <= std::numeric_limits<std::int32_t>::max(),
                "branch token count must fit int32");
        Require(std::int64_t{query_pages} * kPageSize <= std::numeric_limits<std::int32_t>::max(),
                "query token count must fit int32");
    }
};

inline SchedulerConfig MakeHitAndPinnedSchedulerConfig(const HitAndPinnedConfig& workload) {
    workload.Validate();
    const std::int32_t total_pages = static_cast<std::int32_t>(workload.TotalPages() + 1);
    const std::int32_t branch_tokens = workload.pages_per_branch * HitAndPinnedConfig::kPageSize;
    SchedulerConfig config{};
    config.prefix_granularity = HitAndPinnedConfig::kPageSize;
    config.device_allocator.total_pages = total_pages;
    config.host_allocator.total_pages = total_pages;
    config.snapshot_allocator.total_pages = 1;
    config.max_retracted_requests = 0;
    config.max_scheduled_tokens = branch_tokens;
    config.max_batch_size = 4;
    config.max_resident_requests = config.max_batch_size;
    config.decode_input_tokens = 1;
    config.overlap_schedule_depth = 0;
    config.disable_l2_cache = false;
    if (workload.mode == HitAndPinnedMode::kAllPinnedRejectWriteThrough) {
        config.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        config.host_store_hold_max_plans = 0;
        config.host_store_hold_max_blocks = 0;
    } else {
        config.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteBack;
    }
    config.enable_l3_storage = false;
    config.enable_kv_cache_events = false;
    config.enable_short_prefill_first = false;
    config.role = Role::kFused;
    config.disable_prefix_cache = false;
    config.prefix_replay_tokens = 1;
    config.checkpoint_retention_requests = 0;
    config.host_group_packing = {1};
    config.cache_groups.push_back(CacheGroupConfig{
        .group_id = "full_attention",
        .block_granularity = HitAndPinnedConfig::kPageSize,
        .total_pages = total_pages,
        .attn_kind = AttnKind::kFull,
    });
    return config;
}

struct HitAndPinnedSample {
    Duration step;
    std::int64_t cached_device_pages{0};
    std::int64_t pinned_device_pages{0};
    std::int64_t potentially_evictable_device_pages{0};
    std::int64_t cached_host_pages{0};
    std::uint64_t checksum{0};
};

// Populates a fused Scheduler with `branches` disjoint prefix chains of
// `pages_per_branch` pages, mirrored on Device and local Host L2.
// - kHitReacquire uses write-back and frees setup handles so all entries sit
//   cached and unpinned, then measures 100% prefix-hit reacquisition (Device
//   touch + paired Host refresh) with zero evictions.
// - kAllPinnedReject uses write-back and keeps every setup handle alive so 100%
//   of Device capacity is pinned. Steady-state rejections guard the pinned-entry bound
//   and protect against walking ranked segments.
// - kAllPinnedRejectWriteThrough uses write-through and keeps
//   every setup handle alive; sample 1 lazily suspends pinned entries out of
//   available_order, and steady-state rejections guard against rescanning them.
class HitAndPinnedWorkload {
public:
    explicit HitAndPinnedWorkload(HitAndPinnedConfig config)
        : config_(config),
          scheduler_(MakeHitAndPinnedSchedulerConfig(config)),
          branch_hashes_{},
          miss_hashes_{},
          pinned_tables_{},
          next_branch_(0),
          checksum_(0),
          uses_pinned_entry_bound_(false) {
        CacheCoordinator& coordinator = SchedulerTestAccess::Coordinator(scheduler_);
        CacheStore& store = CacheCoordinatorTestAccess::Store(coordinator);
        const BlockPool& device_pool = store.DevicePool();
        BlockPool* host_pool = store.HostPool();
        Require(host_pool != nullptr, "hit_and_pinned benchmark requires an enabled Host pool");

        const bool keep_pinned = IsAllPinnedMode(config_.mode);
        const std::int32_t branch_tokens = config_.pages_per_branch * HitAndPinnedConfig::kPageSize;
        branch_hashes_.reserve(static_cast<std::size_t>(config_.branches));
        if (keep_pinned) {
            pinned_tables_.reserve(static_cast<std::size_t>(config_.branches));
        }

        for (std::int32_t b = 0; b < config_.branches; ++b) {
            std::vector<std::string> hashes = MakePromptHashes(b + 1, config_.pages_per_branch);
            std::vector<BlockTable> tables(1);
            const std::vector<GroupDemand> demands{
                GroupDemand{.table = &tables[0], .extent = DenseGrowth{branch_tokens}, .reserve_tokens = 0},
            };
            const AdmissionOutcome outcome = coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands,
                                                               RequestProgress{}, {}, std::nullopt, std::nullopt,
                                                               /*session_id=*/{}, /*cache_group_id=*/{});
            const auto* result = std::get_if<AdmissionResult>(&outcome);
            Require(result != nullptr, "setup branch admission must fit without eviction");
            CacheCompletedBlocksForTest(coordinator, tables, hashes, result->access_epoch,
                                        /*first_new_prefix_page=*/0, branch_tokens, CacheBoundaryKind::kEndpoint,
                                        /*stream_completed_to_host=*/false, /*publish_state=*/false);
            // Mirror every published Device page on Host L2 so paired-Host
            // tracking and refresh paths are populated consistently.
            for (std::int32_t p = 0; p < config_.pages_per_branch; ++p) {
                CacheBlockRef host_block = host_pool->AcquireBlock(0);
                Require(static_cast<bool>(host_block), "setup Host mirror block must allocate");
                coordinator.Host().CacheHostBlock(
                    host_block,
                    CacheKey{.group_id = 0, .content_hash = ContentHash{hashes[static_cast<std::size_t>(p)]}},
                    std::nullopt);
            }
            if (keep_pinned) {
                pinned_tables_.push_back(std::move(tables));
            }
            branch_hashes_.push_back(std::move(hashes));
        }

        const auto& index = coordinator.GroupPrefixIndex(0);
        Require(index.NumEntries(device_pool) == config_.TotalPages(), "all setup pages must be cached on Device");
        Require(index.NumEntries(*host_pool) == config_.TotalPages(), "all setup pages must be cached on Host");
        uses_pinned_entry_bound_ = store.UsesDevicePinnedEntryBound();
        switch (config_.mode) {
            case HitAndPinnedMode::kHitReacquire:
                Require(index.NumPinnedEntries(device_pool) == 0,
                        "hit_reacquire setup must leave Device entries unpinned");
                break;
            case HitAndPinnedMode::kAllPinnedReject:
                Require(uses_pinned_entry_bound_, "all_pinned_reject requires the pinned-entry bound");
                Require(index.NumPinnedEntries(device_pool) == config_.TotalPages(),
                        "all_pinned_reject setup must pin every Device entry");
                Require(device_pool.NumEmptyLcmBlocks() == 0, "all_pinned_reject setup must fill Device capacity");
                miss_hashes_ = MakePromptHashes(config_.branches + 1, config_.query_pages);
                break;
            case HitAndPinnedMode::kAllPinnedRejectWriteThrough:
                Require(!uses_pinned_entry_bound_, "all_pinned_reject_write_through excludes the pinned-entry bound");
                Require(index.NumPinnedEntries(device_pool) == config_.TotalPages(),
                        "all_pinned_reject_write_through setup must pin every Device entry");
                Require(device_pool.NumEmptyLcmBlocks() == 0,
                        "all_pinned_reject_write_through setup must fill Device capacity");
                Require(
                    static_cast<std::int64_t>(index.PotentiallyEvictableEntries(device_pool)) == config_.TotalPages(),
                    "all_pinned_reject_write_through setup must start with every Device entry in available_order");
                miss_hashes_ = MakePromptHashes(config_.branches + 1, config_.query_pages);
                break;
        }
    }

    // Marked noinline so Callgrind collects probe + admit + release as one
    // bounded step while inclusive checks verify CacheCoordinator::Admit.
    [[gnu::noinline]] std::uint64_t RunHitReacquireStep(std::size_t branch_index) {
        CacheCoordinator& coordinator = SchedulerTestAccess::Coordinator(scheduler_);
        const auto query = std::span<const std::string>{branch_hashes_[branch_index]}.first(
            static_cast<std::size_t>(config_.query_pages));
        const std::int32_t query_tokens = config_.query_pages * HitAndPinnedConfig::kPageSize;
        std::vector<BlockTable> tables(1);
        const std::vector<GroupDemand> demands{
            GroupDemand{.table = &tables[0], .extent = DenseGrowth{0}, .reserve_tokens = 0},
        };
        const auto evictions_before = coordinator.DeviceEvictions().admission.blocks;
        auto probe = coordinator.Prober().ProbePrefix(query);
        const AdmissionOutcome outcome = coordinator.Admit(std::move(probe), demands, RequestProgress{}, {},
                                                           std::nullopt, std::nullopt, /*session_id=*/{},
                                                           /*cache_group_id=*/{});
        const auto* result = std::get_if<AdmissionResult>(&outcome);
        Require(result != nullptr, "hit_reacquire admission must succeed without eviction");
        Require(result->device_prefix_tokens == query_tokens, "hit_reacquire must hit every queried page on Device");
        Require(coordinator.DeviceEvictions().admission.blocks == evictions_before,
                "hit_reacquire must not evict cached pages");
        const std::uint64_t step_sum = static_cast<std::uint64_t>(result->device_prefix_tokens) + result->access_epoch;
        coordinator.Free(tables);
        return step_sum;
    }

    // Marked noinline so Callgrind collects the write-back rejected admission
    // as one bounded step while inclusive checks verify CacheCoordinator::Admit.
    [[gnu::noinline]] std::uint64_t RunAllPinnedRejectStep() {
        return RunAllPinnedRejectImpl("all_pinned_reject admission must fail when every Device page is pinned",
                                      "all_pinned_reject must not allocate blocks on rejection",
                                      "all_pinned_reject must not evict pinned pages");
    }

    // Separate noinline entry point for write-through all-pinned rejection so
    // the perf guard can bootstrap write-through cases independently when a
    // base binary only implements write-back all_pinned_reject.
    [[gnu::noinline]] std::uint64_t RunAllPinnedWriteThroughRejectStep() {
        return RunAllPinnedRejectImpl(
            "all_pinned_reject_write_through admission must fail when every Device page is pinned",
            "all_pinned_reject_write_through must not allocate blocks on rejection",
            "all_pinned_reject_write_through must not evict pinned pages");
    }

    HitAndPinnedSample RunSample(std::int32_t ops_per_sample) {
        Require(ops_per_sample > 0, "ops_per_sample must be positive");
        std::uint64_t sample_checksum = 0;
        const Duration step = Measure([&] {
            switch (config_.mode) {
                case HitAndPinnedMode::kHitReacquire:
                    for (std::int32_t op = 0; op < ops_per_sample; ++op) {
                        const std::size_t branch = next_branch_ % branch_hashes_.size();
                        ++next_branch_;
                        sample_checksum += RunHitReacquireStep(branch);
                    }
                    break;
                case HitAndPinnedMode::kAllPinnedReject:
                    for (std::int32_t op = 0; op < ops_per_sample; ++op) {
                        sample_checksum += RunAllPinnedRejectStep();
                    }
                    break;
                case HitAndPinnedMode::kAllPinnedRejectWriteThrough:
                    for (std::int32_t op = 0; op < ops_per_sample; ++op) {
                        sample_checksum += RunAllPinnedWriteThroughRejectStep();
                    }
                    break;
            }
        });
        CacheCoordinator& coordinator = SchedulerTestAccess::Coordinator(scheduler_);
        CacheStore& store = CacheCoordinatorTestAccess::Store(coordinator);
        const auto& index = coordinator.GroupPrefixIndex(0);
        const std::int64_t cached_device = index.NumEntries(store.DevicePool());
        const std::int64_t pinned_device = index.NumPinnedEntries(store.DevicePool());
        const std::int64_t potentially_evictable_device =
            static_cast<std::int64_t>(index.PotentiallyEvictableEntries(store.DevicePool()));
        const std::int64_t cached_host = index.NumEntries(*store.HostPool());
        Require(cached_device == config_.TotalPages(), "Device cached page count drifted");
        Require(cached_host == config_.TotalPages(), "Host cached page count drifted");
        if (config_.mode == HitAndPinnedMode::kHitReacquire) {
            Require(pinned_device == 0, "hit_reacquire leaked Device pins");
        } else {
            Require(pinned_device == config_.TotalPages(), "all_pinned_reject lost Device pins");
            if (config_.mode == HitAndPinnedMode::kAllPinnedRejectWriteThrough) {
                Require(potentially_evictable_device == 0,
                        "all_pinned_reject_write_through must suspend every pinned Device entry");
            }
        }
        checksum_ += sample_checksum;
        return HitAndPinnedSample{
            .step = step,
            .cached_device_pages = cached_device,
            .pinned_device_pages = pinned_device,
            .potentially_evictable_device_pages = potentially_evictable_device,
            .cached_host_pages = cached_host,
            .checksum = checksum_,
        };
    }

    const HitAndPinnedConfig& Config() const { return config_; }
    bool UsesPinnedEntryBound() const { return uses_pinned_entry_bound_; }
    std::int64_t PotentiallyEvictableDevicePages() {
        CacheCoordinator& coordinator = SchedulerTestAccess::Coordinator(scheduler_);
        const CacheStore& store = CacheCoordinatorTestAccess::Store(coordinator);
        return static_cast<std::int64_t>(
            coordinator.GroupPrefixIndex(0).PotentiallyEvictableEntries(store.DevicePool()));
    }

private:
    // always_inline + distinct per-mode assertion messages keep the two
    // noinline toggle wrappers from being ICF-folded (GCC -fipa-icf or linker
    // ICF) onto one code address, which would disarm Callgrind --toggle-collect
    // for one of the modes.
    [[gnu::always_inline]] inline std::uint64_t RunAllPinnedRejectImpl(const char* admit_fail_msg,
                                                                       const char* no_alloc_msg,
                                                                       const char* no_evict_msg) {
        CacheCoordinator& coordinator = SchedulerTestAccess::Coordinator(scheduler_);
        const std::int32_t query_tokens = config_.query_pages * HitAndPinnedConfig::kPageSize;
        std::vector<BlockTable> tables(1);
        const std::vector<GroupDemand> demands{
            GroupDemand{.table = &tables[0], .extent = DenseGrowth{query_tokens}, .reserve_tokens = 0},
        };
        const auto evictions_before = coordinator.DeviceEvictions().admission.blocks;
        auto probe = coordinator.Prober().ProbePrefix(miss_hashes_);
        const AdmissionOutcome result = coordinator.Admit(std::move(probe), demands, RequestProgress{}, {},
                                                          std::nullopt, std::nullopt, /*session_id=*/{},
                                                          /*cache_group_id=*/{});
        Require(std::holds_alternative<AdmissionShortfall>(result), admit_fail_msg);
        Require(tables[0].NumBlocks() == 0, no_alloc_msg);
        Require(coordinator.DeviceEvictions().admission.blocks == evictions_before, no_evict_msg);
        return 1U;
    }

    static std::vector<std::string> MakePromptHashes(std::int32_t prompt_id, std::int32_t num_pages) {
        const std::int32_t tokens = num_pages * HitAndPinnedConfig::kPageSize;
        std::vector<std::int32_t> ids(static_cast<std::size_t>(tokens));
        std::iota(ids.begin(), ids.end(), 1);
        ids.front() = -prompt_id;
        const TokenContainer container(ids);
        return ComputePrefixHashes(container.FullPrefixPages(HitAndPinnedConfig::kPageSize, false), "");
    }

    HitAndPinnedConfig config_;
    Scheduler scheduler_;
    std::vector<std::vector<std::string>> branch_hashes_;
    std::vector<std::string> miss_hashes_;
    std::vector<std::vector<BlockTable>> pinned_tables_;
    std::size_t next_branch_;
    std::uint64_t checksum_;
    bool uses_pinned_entry_bound_;
};

}  // namespace tokenspeed::benchmark
