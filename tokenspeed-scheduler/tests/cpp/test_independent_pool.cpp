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

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "cache/coordinator/cache_coordinator.h"
#include "cache/coordinator/clean_host_copies.h"
#include "cache/coordinator/host_compactor.h"
#include "cache/core/block_pool.h"
#include "cache/core/block_table.h"
#include "cache/tier/disk_manager.h"
#include "cache/tier/transfer_manager.h"
#include "cache_test_access.h"
#include "integration_test_helper.h"
#include "scheduler/capacity_model.h"
#include "scheduler/operations/admission.h"
#include "scheduler_invariants_oracle.h"

namespace tokenspeed::test {
namespace {

constexpr std::uint32_t kHostGroup = 0;
constexpr std::uint32_t kStateGroup = 1;
constexpr std::uint32_t kDeviceFullGroup = 2;

CacheGroupSpec HostFullSpec(std::int32_t grain) {
    return CacheGroupSpec{.attn_kind = AttnKind::kFull,
                          .cache_blocks_per_lcm_block = 1,
                          .block_granularity = grain,
                          .primary_tier = CacheTier::kHost};
}

CacheGroupSpec DeviceFullSpec(std::int32_t grain, std::int32_t packing = 1) {
    return CacheGroupSpec{
        .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = packing, .block_granularity = grain};
}

CacheGroupSpec StateSpec() {
    return CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0};
}

CacheGroupConfig HostGroupCfg(std::string id, std::int32_t grain, std::int32_t total_pages) {
    return CacheGroupConfig{.group_id = std::move(id),
                            .block_granularity = grain,
                            .total_pages = total_pages,
                            .attn_kind = AttnKind::kFull,
                            .transfer_policy = CacheTransferPolicy::FullSuffix,
                            .primary_tier = CacheTier::kHost};
}

CacheGroupConfig DeviceFullGroupCfg(std::string id, std::int32_t grain, std::int32_t total_pages,
                                    std::int32_t packing = 1) {
    return CacheGroupConfig{.group_id = std::move(id),
                            .block_granularity = grain,
                            .total_pages = total_pages,
                            .cache_blocks_per_lcm_block = packing,
                            .attn_kind = AttnKind::kFull,
                            .transfer_policy = CacheTransferPolicy::FullSuffix,
                            .primary_tier = CacheTier::kDevice};
}

CacheGroupConfig StateGroupCfg(std::string id, std::int32_t total_pages, std::int32_t ckpt_grain = 1) {
    return CacheGroupConfig{.group_id = std::move(id),
                            .block_granularity = 0,
                            .total_pages = total_pages,
                            .cache_blocks_per_lcm_block = 1,
                            .attn_kind = AttnKind::kState,
                            .transfer_policy = CacheTransferPolicy::LatestSnapshot,
                            .checkpoint_granularity = ckpt_grain,
                            .primary_tier = CacheTier::kDevice};
}

CacheKey KeyOf(std::uint32_t group_id, std::string_view hash) {
    return CacheKey{.group_id = group_id, .content_hash = ContentHash{hash}, .page_offset = 0};
}

CacheCoordinator MakeTestCoordinator(std::span<const CacheGroupSpec> specs, std::int32_t prefix_granularity,
                                     BlockPool& device_pool, BlockPool* host_pool, bool write_back = false,
                                     bool host_l2 = false, BlockPool* snapshot_pool = nullptr,
                                     BlockPool* disk_pool = nullptr, bool stream_to_host = false) {
    return MakeCoordinator(specs, prefix_granularity, device_pool, /*enable_l3_storage=*/false, host_pool, disk_pool,
                           snapshot_pool, stream_to_host, write_back, /*checkpoint_retention_requests=*/0,
                           /*checkpoint_retention_leaf_distance=*/0, /*use_pinned_entry_bound=*/true, host_l2);
}

void PublishPrompt(CacheCoordinator& coordinator, const std::vector<std::string>& hashes, std::int32_t num_tokens,
                   std::uint64_t epoch, bool publish_state) {
    std::vector<BlockTable> tables(static_cast<std::size_t>(coordinator.NumGroups()));
    auto admitted = AdmitForTest(coordinator, tables, coordinator.Prober().ProbePrefix(hashes),
                                 GroupDemand{.extent = DenseGrowth{.num_tokens = num_tokens}}, RequestProgress{},
                                 StateStep{.kind = StateStep::Kind::kRotate}, {}, std::nullopt);
    ASSERT_TRUE(admitted.has_value());
    CacheCompletedBlocksForTest(coordinator, tables, hashes, epoch, /*first_new_prefix_page=*/0, num_tokens,
                                CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false, publish_state);
}

void StoreHostL2(CacheCoordinator& coordinator, BlockPool& host_pool, std::uint32_t group_id, std::string_view hash,
                 std::uint64_t epoch, bool allow_reserved = false) {
    CacheBlockRef block = host_pool.AcquireBlock(group_id, allow_reserved);
    ASSERT_TRUE(block);
    PrefixCacheIndex::CachedBlockMetadata meta;
    meta.eviction.last_access_epoch = epoch;
    meta.eviction.boundary_kind = CacheBoundaryKind::kEndpoint;
    coordinator.Host().CacheHostBlock(block, KeyOf(group_id, hash), meta);
}

void EvictDeviceKey(CacheCoordinator& coordinator, std::uint32_t group_id, std::string_view hash) {
    const auto loc = CacheCoordinatorTestAccess::DeviceLocationOf(coordinator, group_id, KeyOf(group_id, hash));
    ASSERT_TRUE(loc.has_value());
    ASSERT_TRUE(CacheCoordinatorTestAccess::EvictCachedBlock(coordinator, group_id, *loc));
}

void AcquireHostSegmentCount(CacheCoordinator& coordinator, std::uint32_t group_id, std::size_t count) {
    std::vector<std::uint32_t> groups(count, group_id);
    std::vector<std::int32_t> buckets(count, 0);
    std::vector<HostCache::HostSegmentRows> segments;
    segments.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        segments.push_back(HostCache::HostSegmentRows{i, i + 1});
    }
    auto batch = coordinator.Host().AcquireHostSegments(groups, buckets, segments);
    EXPECT_EQ(batch.stats.allocated, count);
}

DiskConfig MakeTestDiskConfig(std::int32_t max_host_blocks, std::int32_t max_ops = 2, std::int32_t max_per_op = 8,
                              std::int32_t max_write = 8, std::int32_t clean_reserve = 0) {
    return DiskConfig{.max_operations = max_ops,
                      .max_blocks_per_operation = max_per_op,
                      .max_host_blocks = max_host_blocks,
                      .max_write_host_blocks = max_write,
                      .max_queued_cleanings = 8,
                      .min_prefetch_tokens = 1,
                      .wait_timeout_us = 1000,
                      .ready_timeout_us = 1000,
                      .clean_reserve_host_blocks = clean_reserve};
}

RequestSpec Req(std::string id, std::vector<std::int32_t> tokens, std::int32_t max_new = 0) {
    return RequestSpec{.request_id = std::move(id), .tokens = std::move(tokens), .max_new_tokens = max_new};
}

SchedulerConfig UnifiedHostConfig(std::int32_t usable_host_parents, std::int32_t host_packing = 4,
                                  bool disable_l2_cache = true, std::int32_t retraction_reserve = 0,
                                  Role role = Role::kFused) {
    SchedulerConfig config;
    config.role = role;
    config.prefix_granularity = 2;
    config.max_scheduled_tokens = 32;
    config.max_batch_size = 8;
    config.max_resident_requests = 8;
    config.device_allocator.total_pages = 33;
    config.host_allocator.total_pages = usable_host_parents + 1;
    config.disable_l2_cache = disable_l2_cache;
    if (!disable_l2_cache) {
        config.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteBack;
    }
    config.retraction_parent_reserve = retraction_reserve;
    config.snapshot_allocator.total_pages = 1;
    config.cache_groups = {
        HostGroupCfg("full_attention", 2, usable_host_parents * host_packing + 1),
        StateGroupCfg("linear_attention", 33),
        DeviceFullGroupCfg("dsa_index_k", 2, 129, /*packing=*/4),
    };
    config.host_group_packing = {host_packing, 1, 4};
    return config;
}

SchedulerConfig HostPrimaryTwoGroupConfig(Role role, std::int32_t host_pages, std::int32_t gpu_pages,
                                          std::int32_t granularity = 2, bool disable_prefix_cache = true) {
    SchedulerConfig config;
    config.role = role;
    config.prefix_granularity = granularity;
    config.max_scheduled_tokens = 32;
    config.max_batch_size = 4;
    config.max_resident_requests = 4;
    if (role == Role::kD) {
        config.max_remote_admissions_per_round = 4;
    }
    config.device_allocator.total_pages = gpu_pages + 1;
    config.host_allocator.total_pages = host_pages + 1;
    config.disable_l2_cache = true;
    config.disable_prefix_cache = disable_prefix_cache;
    config.cache_groups = {
        HostGroupCfg("full_attention", granularity, host_pages + 1),
        DeviceFullGroupCfg("gpu_kv", granularity, gpu_pages + 1, /*packing=*/1),
    };
    config.host_group_packing = {1, 1};
    SetTestSnapshotPool(config);
    return config;
}

SchedulerConfig ProactiveAsyncRetractConfig(std::int32_t usable_device_parents, std::int32_t headroom_parents,
                                            bool enable_l2 = false, std::int32_t overlap_depth = 0) {
    SchedulerConfig cfg = UnifiedHostConfig(/*usable_host_parents=*/16, /*host_packing=*/8,
                                            /*disable_l2_cache=*/!enable_l2, /*retraction_reserve=*/2);
    cfg.device_allocator.total_pages = usable_device_parents + 1;
    cfg.cache_groups[kStateGroup].total_pages = usable_device_parents + 1;
    cfg.cache_groups[kDeviceFullGroup].total_pages = usable_device_parents * 4 + 1;
    cfg.max_retracted_requests = 4;
    cfg.async_retract_device_headroom_parents = headroom_parents;
    cfg.overlap_schedule_depth = overlap_depth;
    cfg.max_scheduled_tokens = 256;
    cfg.max_batch_size = 4;
    cfg.max_resident_requests = 4;
    return cfg;
}

const WriteBackBatch* FindWriteBackInPlan(const ExecutionPlan& plan) {
    for (const auto& op : plan.Operations()) {
        if (const auto* cache_op = std::get_if<CacheOperation>(&op)) {
            if (const auto* wb = std::get_if<WriteBackBatch>(cache_op)) {
                return wb;
            }
        }
    }
    return nullptr;
}

Scheduler::PlanOptions DefaultPlanOptions() {
    return Scheduler::PlanOptions{.allow_prefill = true, .apply_prefill_watermark = false};
}

Scheduler::PlanOptions DecodePlanOptions() {
    return Scheduler::PlanOptions{.allow_prefill = false, .apply_prefill_watermark = false};
}

void CompleteBatchForTest(Scheduler& scheduler, const ExecutionPlan& plan,
                          const std::vector<std::string>& finish_ids = {}, std::int32_t token = 99) {
    const ForwardBatch* batch = FindForwardBatch(plan);
    if (batch == nullptr || batch->request_ids.empty()) {
        return;
    }
    ExecutionEvent ev;
    for (const std::string& rid : batch->request_ids) {
        ev.With(forward::ExtendResult{.request_id = rid, .tokens = {token}});
        if (std::ranges::find(finish_ids, rid) != finish_ids.end()) {
            ev.With(forward::Finish{.request_id = rid});
        }
    }
    scheduler.Advance(ev);
}

void AckWriteBacksInPlan(Scheduler& scheduler, const ExecutionPlan& plan) {
    const WriteBackBatch* wb = FindWriteBackInPlan(plan);
    if (wb == nullptr || wb->op_ids.empty()) {
        return;
    }
    ExecutionEvent ev;
    for (const std::uint32_t op_id : wb->op_ids) {
        ev.With(cache::WriteBackDone{.op_id = op_id});
    }
    scheduler.Advance(ev);
}

void AckSnapshots(Scheduler& scheduler, std::span<const std::uint32_t> op_ids) {
    if (op_ids.empty()) return;
    ExecutionEvent ev;
    for (const std::uint32_t id : op_ids) {
        ev.With(cache::SnapshotDone{.op_id = id});
    }
    scheduler.Advance(ev);
}

void AckRestores(Scheduler& scheduler, std::span<const std::uint32_t> op_ids) {
    if (op_ids.empty()) return;
    ExecutionEvent ev;
    for (const std::uint32_t id : op_ids) {
        ev.With(cache::RestoreDone{.op_id = id});
    }
    scheduler.Advance(ev);
}

void StepSingleExtend(Scheduler& scheduler, Scheduler::PlanOptions opts, const std::string& rid,
                      std::vector<std::int32_t> tokens) {
    const auto plan = scheduler.NextExecutionPlan(opts);
    ASSERT_NE(FindForwardBatch(plan), nullptr);
    scheduler.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = rid, .tokens = std::move(tokens)}));
}

ExecutionPlan StepExpectSnapshot(Scheduler& scheduler, Scheduler::PlanOptions opts, const std::string& expected_rid,
                                 bool ack_now = true, std::vector<std::uint32_t>* pending_stores = nullptr) {
    auto plan = scheduler.NextExecutionPlan(opts);
    const auto* store = FindSnapshotStore(plan);
    EXPECT_NE(store, nullptr);
    if (store != nullptr) {
        EXPECT_EQ(store->request_ids, std::vector<std::string>{expected_rid});
        if (ack_now) {
            AckSnapshots(scheduler, store->op_ids);
        }
        if (pending_stores != nullptr) {
            pending_stores->insert(pending_stores->end(), store->op_ids.begin(), store->op_ids.end());
        }
    }
    return plan;
}

ExecutionPlan StepExpectRestore(Scheduler& scheduler, Scheduler::PlanOptions opts, const std::string& expected_rid) {
    auto plan = scheduler.NextExecutionPlan(opts);
    const auto* restore = FindRestore(plan);
    EXPECT_NE(restore, nullptr);
    if (restore != nullptr) {
        EXPECT_EQ(restore->request_ids, std::vector<std::string>{expected_rid});
        AckRestores(scheduler, restore->op_ids);
    }
    return plan;
}

void ExpectClearCacheClean(Scheduler& scheduler, std::int32_t expected_full_attn_avail = -1) {
    EXPECT_TRUE(scheduler.ClearCache());
    EXPECT_TRUE(ClearedCacheViolations(scheduler).empty());
    if (expected_full_attn_avail >= 0) {
        EXPECT_EQ(scheduler.CacheGroupAvailablePages("full_attention"), expected_full_attn_avail);
    }
}

ExecutionPlan RunStep(Scheduler& scheduler, Scheduler::PlanOptions opts,
                      const std::vector<std::string>& finish_ids = {}, std::int32_t token = 99) {
    ExecutionPlan plan = scheduler.NextExecutionPlan(opts);
    AckWriteBacksInPlan(scheduler, plan);
    CompleteBatchForTest(scheduler, plan, finish_ids, token);
    return plan;
}

std::vector<BlockPlacementDemand> MakeDemands(std::initializer_list<std::int64_t> counts) {
    std::vector<BlockPlacementDemand> demands;
    demands.reserve(counts.size());
    for (const std::int64_t count : counts) {
        demands.push_back(BlockPlacementDemand{.blocks_by_bucket = {0}, .any_bucket_blocks = count});
    }
    return demands;
}

HostCompactor::Target MakeCompactTarget(std::int32_t slot, std::vector<BlockTable>& tables,
                                        std::vector<std::vector<CacheBlockRef>>& copy_ins) {
    return HostCompactor::Target{.request_pool_index = slot, .tables = tables, .copy_in_blocks = copy_ins};
}

struct FusedHostConfigOptions {
    std::int32_t prefix_granularity{4};
    std::int32_t max_scheduled_tokens{64};
    std::int32_t max_batch_size{4};
    std::int32_t device_total_pages{9};
    std::int32_t host_total_pages{9};
    std::int32_t max_retracted_requests{2};
    std::int32_t retraction_parent_reserve{0};
    bool disable_prefix_cache{true};
    std::optional<std::int32_t> host_affinity_threshold_pages{1};
    std::int32_t force_retraction_interval{0};
    std::vector<CacheGroupConfig> cache_groups;
    std::vector<std::int32_t> host_group_packing;
};

SchedulerConfig MakeFusedHostConfig(FusedHostConfigOptions opts) {
    SchedulerConfig cfg;
    cfg.role = Role::kFused;
    cfg.prefix_granularity = opts.prefix_granularity;
    cfg.max_scheduled_tokens = opts.max_scheduled_tokens;
    cfg.max_batch_size = opts.max_batch_size;
    cfg.max_resident_requests = opts.max_batch_size;
    cfg.device_allocator.total_pages = opts.device_total_pages;
    cfg.host_allocator.total_pages = opts.host_total_pages;
    cfg.snapshot_allocator.total_pages = 1;
    cfg.max_retracted_requests = opts.max_retracted_requests;
    cfg.retraction_parent_reserve = opts.retraction_parent_reserve;
    cfg.disable_l2_cache = true;
    cfg.disable_prefix_cache = opts.disable_prefix_cache;
    if (opts.host_affinity_threshold_pages.has_value()) {
        cfg.host_affinity_threshold_pages = *opts.host_affinity_threshold_pages;
    }
    if (opts.force_retraction_interval != 0) {
        cfg.debug_force_retraction_interval = opts.force_retraction_interval;
        cfg.debug_force_retraction_max_per_request = 1;
    }
    cfg.cache_groups = std::move(opts.cache_groups);
    cfg.host_group_packing = std::move(opts.host_group_packing);
    return cfg;
}

TEST(UnifiedHostPoolTest, HostPrimaryDoesNotConsumeDeviceLcmCapacity) {
    const auto config = UnifiedHostConfig(/*usable_host_parents=*/16, /*host_packing=*/8);
    const CapacityModel capacity{config};
    std::vector<std::int64_t> demand(config.cache_groups.size(), 0);
    demand[kHostGroup] = 64;
    EXPECT_EQ(capacity.LcmBlocksNeededFor(demand), 0);
    demand[kDeviceFullGroup] = 8;
    EXPECT_EQ(capacity.LcmBlocksNeededFor(demand), 2);

    Scheduler scheduler{config};
    EXPECT_EQ(scheduler.TotalLcmBlocks(), 32);
    EXPECT_EQ(scheduler.EmptyLcmBlocks(), 32);
    EXPECT_EQ(scheduler.HostPoolTotalBlocks(), 16);
    EXPECT_EQ(scheduler.HostPoolFreeBlocks(), 16);
    EXPECT_EQ(scheduler.CacheGroupAvailablePages("full_attention"), 16 * 8);
    EXPECT_EQ(scheduler.CacheGroupAvailablePages("dsa_index_k"), 128);
    EXPECT_TRUE(SchedulerInvariantViolations(scheduler).empty());

    // Unified HostPool also allows Host L2 cache coexistence alongside Host-primary groups.
    Scheduler l2_scheduler{UnifiedHostConfig(/*usable_host_parents=*/16, /*host_packing=*/4,
                                             /*disable_l2_cache=*/false)};
    EXPECT_EQ(l2_scheduler.HostPoolTotalBlocks(), 16);
    EXPECT_EQ(l2_scheduler.CacheGroupAvailablePages("full_attention"), 64);
    EXPECT_TRUE(SchedulerInvariantViolations(l2_scheduler).empty());
}

TEST(UnifiedHostPoolTest, RetractionParentReserveLimitsNormalAllocation) {
    BlockPool pool{/*num_lcm_blocks=*/6, /*slots_per_group=*/{4}};
    pool.SetRetractionParentReserve(2);
    EXPECT_EQ(pool.RetractionParentReserve(), 2);
    EXPECT_EQ(pool.NumEmptyLcmBlocks(), 6);
    EXPECT_EQ(pool.NumEffectiveEmptyLcmBlocks(), 4);
    EXPECT_EQ(pool.NumAvailableSlots(0, /*allow_reserved_parents=*/false), 16);
    EXPECT_EQ(pool.NumAvailableSlots(0, /*allow_reserved_parents=*/true), 24);

    auto normal = pool.AcquireBlocks(0, 16, {}, /*allow_reserved_parents=*/false);
    EXPECT_EQ(normal.size(), 16u);
    EXPECT_EQ(pool.NumEmptyLcmBlocks(), 2);
    EXPECT_EQ(pool.NumEffectiveEmptyLcmBlocks(), 0);
    EXPECT_TRUE(pool.AcquireBlocks(0, 1, {}, /*allow_reserved_parents=*/false).empty());

    auto retract = pool.AcquireBlocks(0, 8, {}, /*allow_reserved_parents=*/true);
    EXPECT_EQ(retract.size(), 8u);
    EXPECT_EQ(pool.NumEmptyLcmBlocks(), 0);
}

TEST(UnifiedHostPoolTest, RequestAffinityKeepsLongRequestsOnDedicatedParents) {
    BlockPool pool{/*num_lcm_blocks=*/16, /*slots_per_group=*/{16}};
    const BlockPool::AffinityPlacement dedicated{.spare_empty_parents = 4, .open_dedicated = true};
    auto blocks_a = pool.AcquireBlocksWithAffinity(0, 4, {}, dedicated);
    auto blocks_b = pool.AcquireBlocksWithAffinity(0, 4, {}, dedicated);
    ASSERT_EQ(blocks_a.size(), 4u);
    ASSERT_EQ(blocks_b.size(), 4u);
    const std::int32_t parent_a = blocks_a[0]->Location().lcm_block_id;
    const std::int32_t parent_b = blocks_b[0]->Location().lcm_block_id;
    EXPECT_NE(parent_a, parent_b);
    for (const auto& b : blocks_a) EXPECT_EQ(b->Location().lcm_block_id, parent_a);
    for (const auto& b : blocks_b) EXPECT_EQ(b->Location().lcm_block_id, parent_b);
    blocks_a.clear();
    EXPECT_EQ(pool.NumEmptyLcmBlocks(), 15);
}

TEST(UnifiedHostPoolTest, RejectsInvalidHostPrimaryAndReserveConfigs) {
    const auto expect_invalid_msg = [](const SchedulerConfig& cfg, std::string_view substr) {
        try {
            cfg.Validate();
            FAIL() << "Expected Validate() to reject config with: " << substr;
        } catch (const std::invalid_argument& ex) {
            EXPECT_NE(std::string{ex.what()}.find(substr), std::string::npos) << ex.what();
        }
    };

    auto missing_host = UnifiedHostConfig(/*usable_host_parents=*/4);
    missing_host.host_allocator.total_pages = 1;
    missing_host.host_group_packing.clear();
    EXPECT_THROW((void)Scheduler{missing_host}, std::invalid_argument);

    auto bad_reserve = UnifiedHostConfig(/*usable_host_parents=*/4, /*host_packing=*/4,
                                         /*disable_l2_cache=*/true, /*retraction_reserve=*/4);
    EXPECT_THROW((void)Scheduler{bad_reserve}, std::invalid_argument);

    // Async proactive retraction headroom and affinity threshold bounds.
    EXPECT_THROW((void)Scheduler{ProactiveAsyncRetractConfig(8, -1)}, std::invalid_argument);
    auto no_snap = UnifiedHostConfig(8);
    no_snap.async_retract_device_headroom_parents = 1;
    EXPECT_THROW((void)Scheduler{no_snap}, std::invalid_argument);
    EXPECT_THROW((void)Scheduler{ProactiveAsyncRetractConfig(8, 8)}, std::invalid_argument);
    auto bad_affinity = UnifiedHostConfig(8);
    bad_affinity.host_affinity_threshold_pages = 0;
    EXPECT_THROW((void)Scheduler{bad_affinity}, std::invalid_argument);

    // L3 storage, Disk cache, and Shared L2 are unsupported with primary_tier=Host.
    SchedulerConfig l3_cfg = UnifiedHostConfig(8, 4, /*disable_l2_cache=*/false);
    l3_cfg.enable_l3_storage = true;
    l3_cfg.storage_config = StorageConfig{.max_operations = 2,
                                          .max_keys_per_operation = 8,
                                          .max_host_blocks = 8,
                                          .metadata_entries = 64,
                                          .max_prefetch_tokens = 256,
                                          .min_prefetch_tokens = 64,
                                          .wait_timeout_us = 1000,
                                          .ready_timeout_us = 1000,
                                          .pressure_high = StoragePressure{10, 1024, 1000},
                                          .pressure_low = StoragePressure{2, 256, 200}};
    expect_invalid_msg(l3_cfg, "primary_tier=Host is not supported with L3 storage");

    SchedulerConfig l3_only_cfg = UnifiedHostConfig(8, 4, /*disable_l2_cache=*/false);
    l3_only_cfg.storage_config = StorageConfig{};
    EXPECT_THROW(l3_only_cfg.Validate(), std::invalid_argument);

    SchedulerConfig disk_cfg = UnifiedHostConfig(8, 4, /*disable_l2_cache=*/false);
    disk_cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteBack;
    disk_cfg.disk_allocator.total_pages = 17;
    disk_cfg.disk_config = MakeTestDiskConfig(/*max_host_blocks=*/8, /*max_ops=*/4);
    expect_invalid_msg(disk_cfg, "primary_tier=Host is not supported with disk cache");

    SchedulerConfig shared_l2_cfg = UnifiedHostConfig(8, 4, /*disable_l2_cache=*/false, 0);
    shared_l2_cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
    shared_l2_cfg.host_store_hold_max_plans = 0;
    shared_l2_cfg.host_store_hold_max_blocks = 0;
    shared_l2_cfg.shared_l2_config = SharedL2Config{.max_writes_in_flight = 2, .max_keys_per_write = 8};
    EXPECT_THROW(shared_l2_cfg.Validate(), std::invalid_argument);
    EXPECT_THROW((void)Scheduler{shared_l2_cfg}, std::invalid_argument);

    SchedulerConfig unified_gds;
    unified_gds.role = Role::kFused;
    unified_gds.prefix_granularity = 2;
    unified_gds.max_scheduled_tokens = 32;
    unified_gds.max_batch_size = 4;
    unified_gds.max_resident_requests = 4;
    unified_gds.device_allocator.total_pages = 9;
    unified_gds.host_allocator.total_pages = 9;
    unified_gds.snapshot_allocator.total_pages = 1;
    unified_gds.max_retracted_requests = 2;
    unified_gds.disable_l2_cache = false;
    unified_gds.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteBack;
    unified_gds.cache_groups = {DeviceFullGroupCfg("full_attention", 2, 9), StateGroupCfg("linear_attention", 9)};
    unified_gds.host_group_packing = {1, 1};
    unified_gds.prefix_cache_evict_policy = "gds";
    unified_gds.prefix_cache_gds_prefill_cost = std::array<double, 2>{1.0, 1.0};
    ASSERT_TRUE(unified_gds.UsesUnifiedHostSnapshotPool());
    expect_invalid_msg(unified_gds, "unified Host snapshot pool is not supported with GDS eviction");

    SchedulerConfig unified_tail_first = unified_gds;
    unified_tail_first.prefix_cache_evict_policy = "lru";
    unified_tail_first.prefix_cache_gds_prefill_cost.reset();
    unified_tail_first.evict_host_tail_checkpoints_first = true;
    expect_invalid_msg(unified_tail_first,
                       "unified Host snapshot pool is not supported with --kvstore-evict-tail-checkpoints-first");
}

TEST(UnifiedHostPoolTest, HybridHostPrimaryDuplicateAndPublishabilityAccounting) {
    constexpr std::int32_t kP = 2;
    const std::vector<CacheGroupSpec> specs{HostFullSpec(kP), StateSpec(), DeviceFullSpec(kP, 2)};
    BlockPool device_pool{16, {1, 1, 2}};
    BlockPool host_pool{6, {2, 1, 2}};
    CacheCoordinator coordinator = MakeTestCoordinator(specs, kP, device_pool, &host_pool, /*write_back=*/true,
                                                       /*host_l2=*/true);
    const CacheStore& store = CacheCoordinatorTestAccess::Store(coordinator);

    // Prefix B (older): populate Host L2 and evict from Device -> Host-only.
    const std::uint64_t epoch_b = CacheCoordinatorTestAccess::NextAccessEpoch(coordinator);
    PublishPrompt(coordinator, {"b0", "b1"}, 4, epoch_b, /*publish_state=*/true);
    StoreHostL2(coordinator, host_pool, kStateGroup, "b1", epoch_b);
    StoreHostL2(coordinator, host_pool, kDeviceFullGroup, "b0", epoch_b);
    StoreHostL2(coordinator, host_pool, kDeviceFullGroup, "b1", epoch_b);
    EvictDeviceKey(coordinator, kStateGroup, "b1");
    EvictDeviceKey(coordinator, kDeviceFullGroup, "b1");
    EvictDeviceKey(coordinator, kDeviceFullGroup, "b0");

    // Prefix A (newer): stays on Device AND has Host L2 copies.
    const std::uint64_t epoch_a = CacheCoordinatorTestAccess::NextAccessEpoch(coordinator);
    PublishPrompt(coordinator, {"a0", "a1"}, 4, epoch_a, /*publish_state=*/true);
    StoreHostL2(coordinator, host_pool, kStateGroup, "a1", epoch_a);
    StoreHostL2(coordinator, host_pool, kDeviceFullGroup, "a0", epoch_a);
    StoreHostL2(coordinator, host_pool, kDeviceFullGroup, "a1", epoch_a);
    ASSERT_EQ(host_pool.NumEmptyLcmBlocks(), 0);

    const BoundaryTree::Node* node_a0 = store.Boundaries().Find(ContentHash{"a0"});
    const BoundaryTree::Node* node_a1 = store.Boundaries().Find(ContentHash{"a1"});
    ASSERT_NE(node_a0, nullptr);
    ASSERT_NE(node_a1, nullptr);

    // 1. BoundaryTree & Device residency accounting skip Host-primary full_attention.
    EXPECT_TRUE(store.Boundaries().DeviceKvPageExtendsPrefix(*node_a0));
    EXPECT_TRUE(store.Boundaries().DeviceKvPageExtendsPrefix(*node_a1));
    EXPECT_TRUE(store.Boundaries().HasHostKvDuplicateCandidate());

    std::vector<std::uint32_t> dup_groups;
    VisitHostKvDuplicateCandidates(store, [&](const HostKvDuplicateCandidate& candidate) {
        dup_groups.push_back(candidate.group_id);
        return true;
    });
    EXPECT_EQ(dup_groups, (std::vector<std::uint32_t>{kDeviceFullGroup, kDeviceFullGroup}));
    EXPECT_EQ(store.DeviceBoundaryResidency(KeyOf(0, "a0"), 0), CacheStore::BoundaryResidency::kPartial);
    EXPECT_FALSE(store.DeviceBoundaryComplete(*node_a0));
    EXPECT_EQ(store.DeviceBoundaryResidency(KeyOf(0, "a1"), 0), CacheStore::BoundaryResidency::kComplete);
    EXPECT_TRUE(store.DeviceBoundaryComplete(*node_a1));

    // 2. BoundaryEventStatusFor: Device-primary on Device + Host-primary on Host.
    const auto status_a1_both = coordinator.BoundaryEventStatusFor(KeyOf(0, "a1"), 0);
    EXPECT_TRUE(status_a1_both.device_publishable);
    EXPECT_TRUE(status_a1_both.host_publishable);
    const auto status_b1_host_only = coordinator.BoundaryEventStatusFor(KeyOf(0, "b1"), 0);
    EXPECT_FALSE(status_b1_host_only.device_publishable);
    EXPECT_TRUE(status_b1_host_only.host_publishable);

    // 3. AcquireHostSegments reclaims A's duplicate Host State + duplicate KV, sparing A's Host-primary & B.
    AcquireHostSegmentCount(coordinator, kStateGroup, 2);
    EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(KeyOf(kStateGroup, "a1")));
    EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(KeyOf(kDeviceFullGroup, "a0")));
    EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(KeyOf(kDeviceFullGroup, "a1")));
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(KeyOf(kHostGroup, "a0")));
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(KeyOf(kHostGroup, "a1")));
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(KeyOf(kStateGroup, "b1")));
    EXPECT_EQ(coordinator.Evictor().HostEvictions().duplicate.blocks, 1);
    EXPECT_EQ(coordinator.Evictor().HostEvictions().duplicate_kv.blocks, 2);
    EXPECT_EQ(coordinator.Evictor().HostEvictions().lru.blocks, 0);

    const auto status_a1_dev_only = coordinator.BoundaryEventStatusFor(KeyOf(0, "a1"), 0);
    EXPECT_TRUE(status_a1_dev_only.device_publishable);
    EXPECT_FALSE(status_a1_dev_only.host_publishable);

    // 4. Re-add safety guard: A's full_attention stays kHostOnly (not kCoveredByDevice) so older B goes via LRU.
    StoreHostL2(coordinator, host_pool, kStateGroup, "a1", epoch_a);
    ASSERT_EQ(host_pool.NumEmptyLcmBlocks(), 1);
    AcquireHostSegmentCount(coordinator, kStateGroup, 5);
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(KeyOf(kHostGroup, "a0")));
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(KeyOf(kHostGroup, "a1")));
    EXPECT_EQ(coordinator.Evictor().HostEvictions().duplicate.blocks, 2);
    EXPECT_GT(coordinator.Evictor().HostEvictions().lru.blocks, 0);

    // 5. Evicting Host-primary full_attention flips device_publishable to false.
    StoreHostL2(coordinator, host_pool, kDeviceFullGroup, "a1", epoch_a);
    EXPECT_TRUE(coordinator.BoundaryEventStatusFor(KeyOf(0, "a1"), 0).device_publishable);
    EXPECT_TRUE(CacheCoordinatorTestAccess::EvictHostCachedBlock(coordinator, KeyOf(kHostGroup, "a1")));
    const auto status_missing = coordinator.BoundaryEventStatusFor(KeyOf(0, "a1"), 0);
    EXPECT_FALSE(status_missing.device_publishable);
    EXPECT_FALSE(status_missing.host_publishable);
    EXPECT_TRUE(CacheCoordinatorTestAccess::BoundaryTreeMismatches(coordinator).empty());
}

TEST(UnifiedHostPoolTest, HybridKvOnlyHostPrimaryNotEvictedAsCoveredByDevice) {
    constexpr std::int32_t kP = 2;
    const std::vector<CacheGroupSpec> specs{HostFullSpec(kP), DeviceFullSpec(kP, 2)};
    BlockPool device_pool{8, {1, 2}};
    BlockPool host_pool{3, {2, 2}};
    CacheCoordinator coordinator = MakeTestCoordinator(specs, kP, device_pool, &host_pool, /*write_back=*/true,
                                                       /*host_l2=*/true);
    const CacheStore& store = CacheCoordinatorTestAccess::Store(coordinator);

    const std::uint64_t epoch_b = CacheCoordinatorTestAccess::NextAccessEpoch(coordinator);
    PublishPrompt(coordinator, {"b0", "b1"}, 4, epoch_b, /*publish_state=*/false);
    for (const std::string_view h : {"b0", "b1"}) {
        StoreHostL2(coordinator, host_pool, 1, h, epoch_b);
        EvictDeviceKey(coordinator, 1, h);
    }

    const std::uint64_t epoch_a = CacheCoordinatorTestAccess::NextAccessEpoch(coordinator);
    PublishPrompt(coordinator, {"a0", "a1"}, 4, epoch_a, /*publish_state=*/false);
    ASSERT_EQ(host_pool.NumEmptyLcmBlocks(), 0);

    const BoundaryTree::Node* node_a1 = store.Boundaries().Find(ContentHash{"a1"});
    ASSERT_NE(node_a1, nullptr);
    EXPECT_EQ(store.DeviceBoundaryResidency(KeyOf(0, "a1"), 0), CacheStore::BoundaryResidency::kComplete);
    EXPECT_TRUE(store.DeviceBoundaryComplete(*node_a1));

    AcquireHostSegmentCount(coordinator, 0, 1);
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(KeyOf(0, "a0")));
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(KeyOf(0, "a1")));
    EXPECT_EQ(coordinator.Evictor().HostEvictions().duplicate.blocks, 0);
    EXPECT_GT(coordinator.Evictor().HostEvictions().lru.blocks, 0);
    EXPECT_TRUE(CacheCoordinatorTestAccess::BoundaryTreeMismatches(coordinator).empty());
}

TEST(UnifiedHostPoolTest, PureHostPrimaryClosedTopologyAccounting) {
    constexpr std::int32_t kP = 2;

    // Subcase 1: Only Host-primary full_attention (no Device groups at all).
    {
        const std::vector<CacheGroupSpec> specs{HostFullSpec(kP)};
        BlockPool device_pool{4, {1}};
        BlockPool host_pool{2, {2}};
        CacheCoordinator coordinator = MakeTestCoordinator(specs, kP, device_pool, &host_pool);
        const CacheStore& store = CacheCoordinatorTestAccess::Store(coordinator);

        PublishPrompt(coordinator, {"p0", "p1"}, 4, CacheCoordinatorTestAccess::NextAccessEpoch(coordinator), false);
        PublishPrompt(coordinator, {"q0", "q1"}, 4, CacheCoordinatorTestAccess::NextAccessEpoch(coordinator), false);
        ASSERT_EQ(host_pool.NumEmptyLcmBlocks(), 0);

        for (const std::string_view hash : {"p0", "p1", "q0", "q1"}) {
            const BoundaryTree::Node* node = store.Boundaries().Find(ContentHash{hash});
            ASSERT_NE(node, nullptr);
            EXPECT_FALSE(store.Boundaries().DeviceKvPageExtendsPrefix(*node));
            EXPECT_EQ(store.DeviceBoundaryResidency(KeyOf(0, hash), 0), CacheStore::BoundaryResidency::kNone);
            EXPECT_FALSE(store.DeviceBoundaryComplete(*node));
            const auto status = coordinator.BoundaryEventStatusFor(KeyOf(0, hash), 0);
            EXPECT_FALSE(status.device_publishable);
            EXPECT_TRUE(status.host_publishable);
        }
        EXPECT_FALSE(store.Boundaries().HasHostKvDuplicateCandidate());

        AcquireHostSegmentCount(coordinator, 0, 1);
        EXPECT_EQ(coordinator.Evictor().HostEvictions().duplicate.blocks, 0);
        EXPECT_GT(coordinator.Evictor().HostEvictions().lru.blocks, 0);
        EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(KeyOf(0, "q0")));
        EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(KeyOf(0, "q1")));
        EXPECT_TRUE(CacheCoordinatorTestAccess::BoundaryTreeMismatches(coordinator).empty());
    }

    // Subcase 2: Host-primary full_attention + Device State (all closed groups kHost).
    {
        const std::vector<CacheGroupSpec> specs{HostFullSpec(kP), StateSpec()};
        BlockPool device_pool{8, {1, 1}};
        BlockPool host_pool{4, {2, 1}};
        CacheCoordinator coordinator = MakeTestCoordinator(specs, kP, device_pool, &host_pool, /*write_back=*/true,
                                                           /*host_l2=*/true);
        const CacheStore& store = CacheCoordinatorTestAccess::Store(coordinator);

        const std::uint64_t epoch_b = CacheCoordinatorTestAccess::NextAccessEpoch(coordinator);
        PublishPrompt(coordinator, {"b0", "b1"}, 4, epoch_b, /*publish_state=*/true);
        StoreHostL2(coordinator, host_pool, 1, "b1", epoch_b);
        EvictDeviceKey(coordinator, 1, "b1");

        const std::uint64_t epoch_a = CacheCoordinatorTestAccess::NextAccessEpoch(coordinator);
        PublishPrompt(coordinator, {"a0", "a1"}, 4, epoch_a, /*publish_state=*/true);
        StoreHostL2(coordinator, host_pool, 1, "a1", epoch_a);
        ASSERT_EQ(host_pool.NumEmptyLcmBlocks(), 0);

        const BoundaryTree::Node* node_a0 = store.Boundaries().Find(ContentHash{"a0"});
        const BoundaryTree::Node* node_a1 = store.Boundaries().Find(ContentHash{"a1"});
        ASSERT_NE(node_a0, nullptr);
        ASSERT_NE(node_a1, nullptr);
        EXPECT_FALSE(store.Boundaries().DeviceKvPageExtendsPrefix(*node_a0));
        EXPECT_FALSE(store.Boundaries().DeviceKvPageExtendsPrefix(*node_a1));
        EXPECT_FALSE(store.Boundaries().HasHostKvDuplicateCandidate());
        EXPECT_EQ(store.DeviceBoundaryResidency(KeyOf(0, "a0"), 0), CacheStore::BoundaryResidency::kNone);
        EXPECT_EQ(store.DeviceBoundaryResidency(KeyOf(0, "a1"), 0), CacheStore::BoundaryResidency::kComplete);

        for (const std::string_view hash : {"a0", "a1"}) {
            const auto status = coordinator.BoundaryEventStatusFor(KeyOf(0, hash), 0);
            EXPECT_FALSE(status.device_publishable);
            EXPECT_TRUE(status.host_publishable);
        }

        AcquireHostSegmentCount(coordinator, 1, 3);
        EXPECT_EQ(coordinator.Evictor().HostEvictions().duplicate.blocks, 1);
        EXPECT_GT(coordinator.Evictor().HostEvictions().lru.blocks, 0);
        EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(KeyOf(0, "a0")));
        EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(KeyOf(0, "a1")));

        EXPECT_FALSE(store.Boundaries().HasDeadOrGapNodes());
        EXPECT_TRUE(CacheCoordinatorTestAccess::EvictHostCachedBlock(coordinator, KeyOf(0, "a0")));
        EXPECT_TRUE(store.Boundaries().HasDeadOrGapNodes());
        EXPECT_TRUE(CacheCoordinatorTestAccess::BoundaryTreeMismatches(coordinator).empty());
    }
}

TEST(UnifiedHostPoolTest, SharedTiersTrackPinnedEntriesAndHostBoundaryPins) {
    BlockPool device(2, {1});
    BlockPool host(2, {1});
    BlockPool disk(2, {1});
    BoundaryTree tree{BoundaryTree::Config{.prefix_granularity = 8,
                                           .closed_blocks_per_page = 1,
                                           .num_state_groups = 0,
                                           .has_prefix_closed_groups = true,
                                           .has_host_tier = true,
                                           .has_disk_tier = true,
                                           .queue_dead_candidates = true},
                      nullptr};
    PrefixCacheIndex index(0);
    index.TrackBoundaries(tree, device, &host, &disk, /*state=*/false, /*closed=*/true);
    const CacheKey key = KeyOf(0, "shared");
    for (BlockPool* pool : {&device, &host, &disk}) {
        CacheBlockRef block = pool->AcquireBlock(0);
        ASSERT_TRUE(block);
        index.Register(*pool, block, key, 1, 0, CacheBoundaryKind::kChunk, nullptr, nullptr);
        const auto* node = tree.Find(key.content_hash);
        ASSERT_NE(node, nullptr);
        EXPECT_EQ(index.NumPinnedEntries(*pool), 1);
        EXPECT_EQ(node->PinnedHostEntries(), pool == &host ? 1 : 0);

        CacheBlockRef hit = index.Find(*pool, key);
        ASSERT_TRUE(hit);
        block.reset();
        EXPECT_EQ(index.NumPinnedEntries(*pool), 1);
        EXPECT_EQ(node->PinnedHostEntries(), pool == &host ? 1 : 0);
        hit.reset();
        EXPECT_EQ(index.NumPinnedEntries(*pool), 0);
        EXPECT_EQ(node->PinnedHostEntries(), 0);

        // Invalidating while pinned drops the pinned entry count immediately
        // and prunes the now-empty boundary node.
        CacheBlockRef held = index.Find(*pool, key);
        ASSERT_TRUE(held);
        EXPECT_EQ(index.NumPinnedEntries(*pool), 1);
        EXPECT_TRUE(index.Invalidate(*pool, key));
        EXPECT_EQ(index.NumPinnedEntries(*pool), 0);
        EXPECT_EQ(tree.Find(key.content_hash), nullptr);
        held.reset();
        EXPECT_EQ(index.NumPinnedEntries(*pool), 0);
    }
}

TEST(UnifiedHostPoolTest, ProactiveAsyncRetractionPinsSourcesAndSlotUntilAck) {
    for (const bool enable_l2 : {false, true}) {
        SCOPED_TRACE(enable_l2 ? "with_l2" : "without_l2");
        Scheduler scheduler{
            ProactiveAsyncRetractConfig(/*usable_device_parents=*/8, /*headroom_parents=*/2, enable_l2)};

        scheduler.SubmitRequests({Req("r1", {1, 2, 3, 4, 5, 6})});
        EXPECT_EQ(FindSnapshotStore(RunStep(scheduler, DefaultPlanOptions(), {}, 101)), nullptr);
        EXPECT_EQ(FindSnapshotStore(RunStep(scheduler, DefaultPlanOptions(), {}, 102)), nullptr);

        // Admit r2 (4 Device parents) -> reclaimable drops to <= headroom(2).
        scheduler.SubmitRequests({Req("r2", MakeTokens(22, 201))});
        (void)RunStep(scheduler, DefaultPlanOptions(), {}, 299);
        ASSERT_LE(SchedulerTestAccess::Coordinator(scheduler).NumAvailableLcmBlocks(), 2);
        ASSERT_EQ(scheduler.AllocatedRequestSlots(), 2);

        // Proactive async retraction fires while peer r1 decodes uninterrupted.
        ExecutionPlan p4 = scheduler.NextExecutionPlan(DefaultPlanOptions());
        EXPECT_TRUE(p4.aborts.empty());
        const SnapshotStoreBatch* snap = FindSnapshotStore(p4);
        ASSERT_NE(snap, nullptr);
        EXPECT_EQ(snap->request_ids, (std::vector<std::string>{"r2"}));
        EXPECT_EQ(snap->source_pinned, (std::vector<bool>{true}));
        const WriteBackBatch* wb = FindWriteBackInPlan(p4);
        if (enable_l2) {
            ASSERT_NE(wb, nullptr);
            EXPECT_EQ(wb->source_pinned, (std::vector<bool>{true}));
        } else {
            EXPECT_EQ(wb, nullptr);
        }
        ASSERT_NE(FindForwardBatch(p4), nullptr);
        EXPECT_EQ(FindForwardBatch(p4)->request_ids, (std::vector<std::string>{"r1"}));
        EXPECT_TRUE(SchedulerTestAccess::TierTransfers(scheduler).HasPinnedStoresInFlight());
        EXPECT_EQ(scheduler.AllocatedRequestSlots(), 2);
        EXPECT_LE(SchedulerTestAccess::Coordinator(scheduler).NumAvailableLcmBlocks(), 2);

        // Next round before ACK must not re-trigger retraction.
        CompleteBatchForTest(scheduler, p4, {}, 103);
        ExecutionPlan p5 = scheduler.NextExecutionPlan(DefaultPlanOptions());
        EXPECT_EQ(FindSnapshotStore(p5), nullptr);
        EXPECT_EQ(scheduler.AllocatedRequestSlots(), 2);
        AckWriteBacksInPlan(scheduler, p5);

        // ACKing store(s) releases Device blocks and request slot; hysteresis holds r2 while r1 runs.
        AckSnapshots(scheduler, snap->op_ids);
        if (wb != nullptr) AckWriteBacksInPlan(scheduler, p4);
        EXPECT_FALSE(SchedulerTestAccess::TierTransfers(scheduler).HasPinnedStoresInFlight());
        EXPECT_EQ(scheduler.AllocatedRequestSlots(), 1);
        EXPECT_GT(SchedulerTestAccess::Coordinator(scheduler).NumAvailableLcmBlocks(), 2);

        CompleteBatchForTest(scheduler, p5, {}, 104);
        ExecutionPlan p6 = scheduler.NextExecutionPlan(DefaultPlanOptions());
        EXPECT_EQ(FindRestore(p6), nullptr);
        AckWriteBacksInPlan(scheduler, p6);
        CompleteBatchForTest(scheduler, p6, {"r1"}, 105);

        AckWriteBacksInPlan(scheduler, StepExpectRestore(scheduler, DefaultPlanOptions(), "r2"));
        (void)RunStep(scheduler, DefaultPlanOptions(), {"r2"}, 210);
        AckWriteBacksInPlan(scheduler, scheduler.NextExecutionPlan(DefaultPlanOptions()));
        ExpectClearCacheClean(scheduler);
        EXPECT_EQ(scheduler.FreeRequestSlots(), scheduler.TotalRequestSlots());
    }
}

TEST(UnifiedHostPoolTest, ProactiveAsyncRetractionOverlapOneQuiescesVictimWithoutStallingPeers) {
    Scheduler scheduler{ProactiveAsyncRetractConfig(8, 2, /*enable_l2=*/false, /*overlap_depth=*/1)};
    scheduler.SubmitRequests({Req("r1", {1, 2, 3, 4, 5, 6})});
    (void)RunStep(scheduler, DefaultPlanOptions(), {}, 11);
    (void)RunStep(scheduler, DefaultPlanOptions(), {}, 12);

    scheduler.SubmitRequests({Req("r2", MakeTokens(22, 51))});
    ExecutionPlan p3 = scheduler.NextExecutionPlan(DefaultPlanOptions());
    ASSERT_EQ(SchedulerTestAccess::ResultsInFlight(scheduler, "r2"), 1);

    // Round A arms r2 while r1 decodes; landing p3 quiesces r2; Round B retracts r2 pinned.
    ExecutionPlan p_arm = scheduler.NextExecutionPlan(DefaultPlanOptions());
    EXPECT_EQ(FindSnapshotStore(p_arm), nullptr);
    ASSERT_NE(FindForwardBatch(p_arm), nullptr);
    EXPECT_EQ(FindForwardBatch(p_arm)->request_ids, (std::vector<std::string>{"r1"}));

    CompleteBatchForTest(scheduler, p3, {}, 99);
    ExecutionPlan p_retract = scheduler.NextExecutionPlan(DefaultPlanOptions());
    const SnapshotStoreBatch* snap = FindSnapshotStore(p_retract);
    ASSERT_NE(snap, nullptr);
    EXPECT_EQ(snap->request_ids, (std::vector<std::string>{"r2"}));
    EXPECT_EQ(snap->source_pinned, (std::vector<bool>{true}));
    ASSERT_NE(FindForwardBatch(p_retract), nullptr);
    EXPECT_EQ(FindForwardBatch(p_retract)->request_ids, (std::vector<std::string>{"r1"}));

    AckSnapshots(scheduler, snap->op_ids);
    CompleteBatchForTest(scheduler, p_arm, {}, 13);
    CompleteBatchForTest(scheduler, p_retract, {"r1"}, 14);
    EXPECT_EQ(scheduler.ActiveLcmBlocks(), 0);
    EXPECT_TRUE(SchedulerInvariantViolations(scheduler).empty());
}

TEST(UnifiedHostPoolTest, ProactiveAsyncRetractFailureDoesNotEvictHostPrefixOrCompact) {
    SchedulerConfig cfg = ProactiveAsyncRetractConfig(/*usable_device_parents=*/12, /*headroom_parents=*/7,
                                                      /*enable_l2=*/false, /*overlap_depth=*/0);
    cfg.host_allocator.total_pages = 6;
    cfg.retraction_parent_reserve = 0;
    cfg.host_group_packing = {4, 1, 4};
    cfg.cache_groups[kHostGroup].total_pages = 5 * 4 + 1;
    cfg.disable_prefix_cache = false;
    cfg.host_affinity_threshold_pages = 100;
    Scheduler scheduler{cfg};

    const std::vector<std::int32_t> cold1 = MakeAlignedTokens(4, 2, 1000);
    for (const auto& [rid, toks] : std::array<std::pair<const char*, std::vector<std::int32_t>>, 2>{
             {{"cold1", cold1}, {"cold2", MakeAlignedTokens(4, 2, 2000)}}}) {
        scheduler.SubmitRequests({Req(rid, toks, 1)});
        (void)RunStep(scheduler, DefaultPlanOptions(), {rid}, 10);
    }
    scheduler.SubmitRequests({Req("r1", MakeAlignedTokens(2, 2, 3000))});
    (void)RunStep(scheduler, DefaultPlanOptions(), {}, 11);
    (void)RunStep(scheduler, DefaultPlanOptions(), {}, 12);
    scheduler.SubmitRequests({Req("r2", MakeAlignedTokens(6, 2, 4000))});
    (void)RunStep(scheduler, DefaultPlanOptions(), {}, 13);
    ASSERT_EQ(scheduler.HostPoolFreeBlocks(), 0);
    ASSERT_LE(SchedulerTestAccess::Coordinator(scheduler).NumAvailableLcmBlocks(), 7);

    const auto& coord = SchedulerTestAccess::Coordinator(scheduler);
    const std::size_t entries_before = coord.GroupPrefixIndex(kHostGroup).NumEntries(*coord.Store().HostPool());
    ASSERT_GE(entries_before, 8u);

    // Failed proactive probe must leave Host prefix intact with zero copies or evictions.
    ExecutionPlan p4 = scheduler.NextExecutionPlan(DefaultPlanOptions());
    EXPECT_EQ(FindSnapshotStore(p4), nullptr);
    EXPECT_TRUE(p4.aborts.empty());
    EXPECT_TRUE(p4.pages_to_copy.at("full_attention").empty());
    EXPECT_TRUE(p4.host_compacted_request_slots.empty());
    EXPECT_EQ(scheduler.GetHostCacheStats().host_evictions.lru.blocks, 0u);
    EXPECT_GE(coord.GroupPrefixIndex(kHostGroup).NumEntries(*coord.Store().HostPool()), entries_before);
    CompleteBatchForTest(scheduler, p4, {"r1", "r2"}, 14);
    (void)scheduler.NextExecutionPlan(DefaultPlanOptions());

    const std::uint64_t hits_before = scheduler.GetHostCacheStats().prefix_hits.device_hit_tokens;
    std::vector<std::int32_t> replay = cold1;
    replay.push_back(9999);
    scheduler.SubmitRequests({Req("replay_cold1", std::move(replay), 1)});
    (void)RunStep(scheduler, DefaultPlanOptions(), {"replay_cold1"}, 15);
    EXPECT_GE(scheduler.GetHostCacheStats().prefix_hits.device_hit_tokens - hits_before, 8u);
    EXPECT_TRUE(SchedulerInvariantViolations(scheduler).empty());
}

TEST(UnifiedHostPoolTest, EmergencyFallbackStillUsesStreamOrderedSnapshot) {
    SchedulerConfig cfg = ProactiveAsyncRetractConfig(18, 1, /*enable_l2=*/false, /*overlap_depth=*/0);
    cfg.cache_groups[kDeviceFullGroup].total_pages = 19;
    cfg.cache_groups[kDeviceFullGroup].cache_blocks_per_lcm_block = 1;
    cfg.host_group_packing[kDeviceFullGroup] = 1;
    cfg.disable_prefix_cache = true;
    Scheduler scheduler{cfg};

    scheduler.SubmitRequests({Req("r1", {1, 2, 3, 4, 5}), Req("r2", {21, 22, 23, 24, 25}),
                              Req("r3", {41, 42, 43, 44, 45}), Req("r4", {61, 62, 63, 64, 65})});
    (void)RunStep(scheduler, DefaultPlanOptions(), {}, 30);
    EXPECT_EQ(FindSnapshotStore(RunStep(scheduler, DefaultPlanOptions(), {}, 31)), nullptr);
    ASSERT_EQ(SchedulerTestAccess::Coordinator(scheduler).NumAvailableLcmBlocks(), 2);

    ExecutionPlan p3 = scheduler.NextExecutionPlan(DefaultPlanOptions());
    const SnapshotStoreBatch* snap = FindSnapshotStore(p3);
    ASSERT_NE(snap, nullptr);
    EXPECT_EQ(snap->source_pinned, (std::vector<bool>{false}));
    EXPECT_FALSE(SchedulerTestAccess::TierTransfers(scheduler).HasPinnedStoresInFlight());
    ASSERT_NE(FindForwardBatch(p3), nullptr);
    EXPECT_EQ(FindForwardBatch(p3)->request_ids.size(), 3u);
    EXPECT_TRUE(SchedulerInvariantViolations(scheduler).empty());
}

TEST(UnifiedHostPoolTest, ConfigurableTwoTierHostAffinityThreshold) {
    const auto run_eight = [](std::optional<std::int32_t> threshold) {
        SchedulerConfig cfg = UnifiedHostConfig(/*usable_host_parents=*/32, /*host_packing=*/64, true);
        cfg.device_allocator.total_pages = 65;
        cfg.cache_groups[kStateGroup].total_pages = 65;
        cfg.cache_groups[kDeviceFullGroup].total_pages = 64 * 4 + 1;
        cfg.max_batch_size = cfg.max_resident_requests = 16;
        cfg.max_scheduled_tokens = 1024;
        cfg.disable_prefix_cache = true;
        if (threshold) {
            cfg.host_affinity_threshold_pages = *threshold;
        } else {
            EXPECT_EQ(cfg.host_affinity_threshold_pages, 32);
        }
        Scheduler scheduler{cfg};
        std::vector<RequestSpec> specs;
        for (int i = 0; i < 8; ++i) specs.push_back(Req("r" + std::to_string(i), MakeTokens(23, (i + 1) * 1000), 2));
        scheduler.SubmitRequests(specs);
        ExecutionPlan plan = scheduler.NextExecutionPlan(DefaultPlanOptions());
        const std::int32_t active_before = scheduler.HostPoolActiveBlocks();
        if (threshold) {
            std::vector<std::string> fin;
            for (int i = 1; i < 8; ++i) fin.push_back("r" + std::to_string(i));
            CompleteBatchForTest(scheduler, plan, fin, 7);
            EXPECT_EQ(scheduler.HostPoolActiveBlocks(), 1);
        }
        EXPECT_TRUE(SchedulerInvariantViolations(scheduler).empty());
        return active_before;
    };
    EXPECT_LE(run_eight(std::nullopt), 2);
    EXPECT_EQ(run_eight(8), 8);
}

TEST(UnifiedHostPoolTest, PrefillWatermarkCountsRetainedHostPagesOfRetractedRequest) {
    SchedulerConfig config = HostPrimaryTwoGroupConfig(Role::kFused, /*host_pages=*/10, /*gpu_pages=*/32);
    config.debug_force_retraction_interval = 3;
    config.debug_force_retraction_max_per_request = 1;
    Scheduler scheduler{config};

    scheduler.SubmitRequests({
        Req("r1", MakeAlignedTokens(3, 2, 1)),
        Req("r2", MakeAlignedTokens(5, 2, 101)),
    });
    const auto p1 = scheduler.NextExecutionPlan(DefaultPlanOptions());
    ASSERT_NE(FindForwardBatch(p1), nullptr);
    ASSERT_EQ(FindForwardBatch(p1)->request_ids.size(), 2u);
    CompleteBatchForTest(scheduler, p1, {}, 300);

    const auto p2 = scheduler.NextExecutionPlan(DecodePlanOptions());
    ASSERT_NE(FindForwardBatch(p2), nullptr);
    CompleteBatchForTest(scheduler, p2, {}, 301);

    const auto p3 = StepExpectSnapshot(scheduler, DecodePlanOptions(), "r1");
    CompleteBatchForTest(scheduler, p3, {}, 302);

    EXPECT_EQ(scheduler.HostPoolActiveBlocks(), 10);
    scheduler.SubmitRequests({Req("wait", {501, 502})});
    EXPECT_FALSE(scheduler.ProbePrefillGate().wants_prefill);
    EXPECT_TRUE(SchedulerInvariantViolations(scheduler).empty());
}

TEST(UnifiedHostPoolTest, HostShortfallAbortsRetractedInPlaceRequestBeforeLiveDecode) {
    SchedulerConfig config = HostPrimaryTwoGroupConfig(Role::kFused, /*host_pages=*/12, /*gpu_pages=*/32);
    config.debug_force_retraction_interval = 3;
    config.debug_force_retraction_max_per_request = 1;
    Scheduler scheduler{config};

    scheduler.SubmitRequests({
        Req("r1", MakeAlignedTokens(2, 2, 1)),
        Req("r2", MakeAlignedTokens(3, 2, 101)),
        Req("r3", MakeAlignedTokens(4, 2, 201)),
    });
    const auto p1 = scheduler.NextExecutionPlan(DefaultPlanOptions());
    ASSERT_NE(FindForwardBatch(p1), nullptr);
    ASSERT_EQ(FindForwardBatch(p1)->request_ids.size(), 3u);
    CompleteBatchForTest(scheduler, p1, {}, 300);
    EXPECT_EQ(scheduler.CacheGroupAvailablePages("full_attention"), 0);

    const auto p2 = scheduler.NextExecutionPlan(DecodePlanOptions());
    ASSERT_NE(FindForwardBatch(p2), nullptr);
    CompleteBatchForTest(scheduler, p2, {}, 310);

    const auto p3 = StepExpectSnapshot(scheduler, DecodePlanOptions(), "r1");
    ASSERT_TRUE(p3.aborts.empty());
    ASSERT_NE(FindForwardBatch(p3), nullptr);
    EXPECT_EQ(FindForwardBatch(p3)->request_ids, (std::vector<std::string>{"r2", "r3"}));
    CompleteBatchForTest(scheduler, p3, {}, 320);

    // Plan 4: Host shortfall must abort retracted r1 before live decodes r2/r3.
    const auto p4 = scheduler.NextExecutionPlan(DecodePlanOptions());
    ASSERT_EQ(p4.aborts.size(), 1u);
    EXPECT_EQ(p4.aborts.front().request_id, "r1");
    EXPECT_EQ(p4.aborts.front().reason, AbortReason::kImageDoesNotFit);
    ASSERT_NE(FindForwardBatch(p4), nullptr);
    EXPECT_EQ(FindForwardBatch(p4)->request_ids, std::vector<std::string>{"r2"});
    CompleteBatchForTest(scheduler, p4, {}, 330);

    const auto p5 = scheduler.NextExecutionPlan(DecodePlanOptions());
    EXPECT_TRUE(p5.aborts.empty());
    ASSERT_NE(FindForwardBatch(p5), nullptr);
    EXPECT_EQ(FindForwardBatch(p5)->request_ids, (std::vector<std::string>{"r2", "r3"}));
    CompleteBatchForTest(scheduler, p5, {"r2", "r3"}, 340);

    (void)scheduler.NextExecutionPlan(DecodePlanOptions());
    ExpectClearCacheClean(scheduler, 12);
}

class UnifiedHostW8Test : public SchedulerTestSuite {
protected:
    static SchedulerConfig W8Config(Role role, std::int32_t host_pages, std::int32_t gpu_pages) {
        SchedulerConfig config = HostPrimaryTwoGroupConfig(role, host_pages, gpu_pages, /*granularity=*/128);
        config.decode_input_tokens = 8;
        config.max_scheduled_tokens = 2048;
        config.max_batch_size = 8;
        config.max_resident_requests = 8;
        if (role == Role::kD) config.max_remote_admissions_per_round = 8;
        SetTestSnapshotPool(config);
        return config;
    }

    void StartDecode(const std::vector<std::int32_t>& prompt_lengths) {
        std::vector<std::string> ids;
        for (const auto length : prompt_lengths) {
            const auto& id = ids.emplace_back("r" + std::to_string(ids.size()));
            Submit(Req(id, std::vector<std::int32_t>(static_cast<std::size_t>(length), 42)));
            if (Config().role == Role::kD) {
                scheduler_->Advance(ExecutionEvent{}.With(pd::BootstrappedEvent{id}));
            }
        }
        const auto prefill = PlanOnce();
        const auto* prompts = Config().role == Role::kD ? FindRemoteAdmission(prefill) : FindForwardBatch(prefill);
        ASSERT_NE(prompts, nullptr);
        ASSERT_EQ(prompts->request_ids, ids);
        for (const auto& id : ids) {
            if (Config().role == Role::kD) {
                scheduler_->Advance(ExecutionEvent{}.With(pd::RemotePrefillDoneEvent{id, 300}));
            } else {
                SendForwardDone(id, {300});
            }
        }
        const auto decode = PlanOnce();
        ASSERT_NE(FindForwardBatch(decode), nullptr);
        ASSERT_EQ(FindForwardBatch(decode)->request_ids, ids);
        for (const auto& id : ids) SendForwardDone(id, {301});
    }
};

class UnifiedHostIdleRestoreTest : public UnifiedHostW8Test, public ::testing::WithParamInterface<Role> {
    SchedulerConfig MakeConfig() override {
        auto config = W8Config(GetParam(), /*host_pages=*/6, /*gpu_pages=*/32);
        config.debug_force_retraction_interval = 1;
        config.debug_force_retraction_max_per_request = 1;
        return config;
    }
};

TEST_P(UnifiedHostIdleRestoreTest, RestoresFeasibleImageBeyondNormalScanBeforeAborting) {
    ASSERT_NO_FATAL_FAILURE(StartDecode({120, 119, 118, 117, 110}));
    for (int i = 0; i < 5; ++i) {
        const auto plan = PlanOnce();
        ASSERT_TRUE(plan.aborts.empty());
        ASSERT_EQ(FindRestore(plan), nullptr);
        ASSERT_NE(FindSnapshotStore(plan), nullptr);
        AckImageStores(plan);
        if (const auto* batch = FindForwardBatch(plan)) {
            for (const auto& id : batch->request_ids) SendForwardDone(id, {302 + i});
        }
    }
    ASSERT_EQ(scheduler_->RetractedSize(), 5u);
    ASSERT_EQ(scheduler_->CacheGroupAvailablePages("full_attention"), 1);
    const auto plan = PlanOnce();
    EXPECT_TRUE(plan.aborts.empty());
    ASSERT_NE(FindRestore(plan), nullptr);
    EXPECT_EQ(FindRestore(plan)->request_ids, std::vector<std::string>{"r4"});
    AckRestores(plan);
    const auto resumed = PlanOnce();
    ASSERT_NE(FindForwardBatch(resumed), nullptr);
    EXPECT_EQ(FindForwardBatch(resumed)->request_ids, std::vector<std::string>{"r4"});
    EXPECT_TRUE(resumed.aborts.empty());
    EXPECT_EQ(scheduler_->RetractedSize(), 4u);

    SendForwardDone("r4", {308});
    SendFinish("r4");
    const auto next = PlanOnce();
    EXPECT_TRUE(next.aborts.empty());
    ASSERT_NE(FindRestore(next), nullptr);
    EXPECT_EQ(FindRestore(next)->request_ids, std::vector<std::string>{"r0"});
    AckRestores(next);
    EXPECT_EQ(scheduler_->RetractedSize(), 3u);
    EXPECT_TRUE(SchedulerInvariantViolations(*scheduler_).empty());
}

INSTANTIATE_TEST_SUITE_P(Roles, UnifiedHostIdleRestoreTest, ::testing::Values(Role::kD, Role::kFused));

class UnifiedHostStoreAckTest : public UnifiedHostW8Test, public ::testing::WithParamInterface<bool> {
    SchedulerConfig MakeConfig() override {
        auto config = W8Config(Role::kD, /*host_pages=*/7, /*gpu_pages=*/6);
        config.overlap_schedule_depth = 1;
        return config;
    }
};

TEST_P(UnifiedHostStoreAckTest, NewPromptWaitsForHostCapacityOnEitherSideOfStoreAck) {
    ASSERT_NO_FATAL_FAILURE(StartDecode({376, 376}));
    const auto pressure = PlanOnce();
    ASSERT_TRUE(pressure.aborts.empty());
    ASSERT_NE(FindSnapshotStore(pressure), nullptr);
    ASSERT_EQ(FindSnapshotStore(pressure)->request_ids, std::vector<std::string>{"r0"});
    ASSERT_NE(FindForwardBatch(pressure), nullptr);
    ASSERT_EQ(FindForwardBatch(pressure)->request_ids, std::vector<std::string>{"r1"});
    const bool store_landed = GetParam();
    if (store_landed) AckImageStores(pressure);

    Submit(Req("new", std::vector<std::int32_t>(160, 99)));
    scheduler_->Advance(ExecutionEvent{}.With(pd::BootstrappedEvent{"new"}));
    const auto next = PlanOnce();
    EXPECT_TRUE(next.aborts.empty());
    EXPECT_FALSE(next.remote_prefill.has_value());
    ASSERT_NE(FindForwardBatch(next), nullptr);
    EXPECT_EQ(FindForwardBatch(next)->request_ids, std::vector<std::string>{"r1"});
    if (!store_landed) AckImageStores(pressure);

    SendForwardDone("r1", {302});
    SendForwardDone("r1", {303});
    SendFinish("r1");
    const auto restore = PlanOnce();
    ASSERT_TRUE(restore.aborts.empty());
    ASSERT_NE(FindRestore(restore), nullptr);
    EXPECT_EQ(FindRestore(restore)->request_ids, std::vector<std::string>{"r0"});
    AckRestores(restore);
    EXPECT_TRUE(SchedulerInvariantViolations(*scheduler_).empty());
}

INSTANTIATE_TEST_SUITE_P(AckTiming, UnifiedHostStoreAckTest, ::testing::Bool());

class UnifiedHostReadmissionShortfallTest : public ::testing::TestWithParam<Role> {};

TEST_P(UnifiedHostReadmissionShortfallTest, AbortsNewestHolderAndRestoresOldestWithoutDeadlock) {
    const Role role = GetParam();
    SchedulerConfig config = HostPrimaryTwoGroupConfig(role, /*host_pages=*/6, /*gpu_pages=*/32);
    config.debug_force_retraction_interval = 1;
    config.debug_force_retraction_max_per_request = 1;
    Scheduler scheduler{config};

    scheduler.SubmitRequests({Req("r1", {1, 2, 3, 4}), Req("r2", {101, 102, 103, 104})});
    if (role == Role::kD) {
        scheduler.Advance(ExecutionEvent{}.With(pd::BootstrappedEvent{"r1"}).With(pd::BootstrappedEvent{"r2"}));
        ASSERT_TRUE(scheduler.NextExecutionPlan(DefaultPlanOptions()).remote_prefill.has_value());
        scheduler.Advance(
            ExecutionEvent{}.With(pd::RemotePrefillDoneEvent{"r1", 300}).With(pd::RemotePrefillDoneEvent{"r2", 301}));
    } else {
        const auto plan = scheduler.NextExecutionPlan(DefaultPlanOptions());
        ASSERT_NE(FindForwardBatch(plan), nullptr);
        CompleteBatchForTest(scheduler, plan, {}, 300);
    }
    ASSERT_EQ(scheduler.CacheGroupAvailablePages("full_attention"), 0);

    const auto p_dec = scheduler.NextExecutionPlan(DecodePlanOptions());
    ASSERT_NE(FindForwardBatch(p_dec), nullptr);
    CompleteBatchForTest(scheduler, p_dec, {}, 310);

    CompleteBatchForTest(scheduler, StepExpectSnapshot(scheduler, DecodePlanOptions(), "r1"), {}, 320);
    (void)StepExpectSnapshot(scheduler, DecodePlanOptions(), "r2");
    ASSERT_EQ(scheduler.ActiveLcmBlocks(), 0);
    ASSERT_EQ(scheduler.CacheGroupAvailablePages("full_attention"), 0);

    const auto p_rec = StepExpectRestore(scheduler, DecodePlanOptions(), "r1");
    ASSERT_EQ(p_rec.aborts.size(), 1u);
    EXPECT_EQ(p_rec.aborts.front().request_id, "r2");
    EXPECT_EQ(p_rec.aborts.front().reason, AbortReason::kImageDoesNotFit);

    const auto p_res = scheduler.NextExecutionPlan(DecodePlanOptions());
    ASSERT_NE(FindForwardBatch(p_res), nullptr);
    EXPECT_EQ(FindForwardBatch(p_res)->request_ids, std::vector<std::string>{"r1"});
    CompleteBatchForTest(scheduler, p_res, {"r1"}, 330);

    (void)scheduler.NextExecutionPlan(DecodePlanOptions());
    ExpectClearCacheClean(scheduler, 6);
}

INSTANTIATE_TEST_SUITE_P(Roles, UnifiedHostReadmissionShortfallTest, ::testing::Values(Role::kD, Role::kFused));

TEST(UnifiedHostPoolTest, ReadmissionHostShortfallAbortsMidPrefillBeforeNewerStreamingDecode) {
    SchedulerConfig config = HostPrimaryTwoGroupConfig(Role::kFused, /*host_pages=*/6, /*gpu_pages=*/4);
    config.max_scheduled_tokens = 3;
    config.debug_force_retraction_interval = 1;
    config.debug_force_retraction_max_per_request = 1;
    config.snapshot_allocator.total_pages = 16;
    Scheduler scheduler{config};

    scheduler.SubmitRequests({Req("d1", {1, 2})});
    StepSingleExtend(scheduler, DefaultPlanOptions(), "d1", {10});

    scheduler.SubmitRequests({Req("p1", {21, 22, 23, 24, 25})});
    StepSingleExtend(scheduler, DefaultPlanOptions(), "p1", {});

    std::vector<std::uint32_t> p1_store_ops;
    scheduler.SubmitRequests({Req("d2", {51, 52})});
    const auto p3 = StepExpectSnapshot(scheduler, DefaultPlanOptions(), "p1", /*ack_now=*/false, &p1_store_ops);
    ASSERT_TRUE(p3.aborts.empty());
    scheduler.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "d1", .tokens = {11}}));

    (void)StepExpectSnapshot(scheduler, DefaultPlanOptions(), "d1", /*ack_now=*/true);
    AckSnapshots(scheduler, p1_store_ops);
    scheduler.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "d2", .tokens = {20}}));

    const auto p5 = scheduler.NextExecutionPlan(DecodePlanOptions());
    EXPECT_EQ(FindRestore(p5), nullptr);
    scheduler.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "d2", .tokens = {21}}));

    (void)StepExpectSnapshot(scheduler, DecodePlanOptions(), "d2");

    // Plan 7: recovery must abort mid-prefill p1 before streaming decodes d2/d1, and restore d1.
    const auto p7 = StepExpectRestore(scheduler, DecodePlanOptions(), "d1");
    ASSERT_EQ(p7.aborts.size(), 1u);
    EXPECT_EQ(p7.aborts.front().request_id, "p1");
    EXPECT_EQ(p7.aborts.front().reason, AbortReason::kImageDoesNotFit);

    const auto p8 = StepExpectRestore(scheduler, DecodePlanOptions(), "d2");
    EXPECT_TRUE(p8.aborts.empty());
    CompleteBatchForTest(scheduler, p8, {"d1"}, 12);

    const auto p9 = scheduler.NextExecutionPlan(DecodePlanOptions());
    EXPECT_TRUE(p9.aborts.empty());
    ASSERT_NE(FindForwardBatch(p9), nullptr);
    EXPECT_EQ(FindForwardBatch(p9)->request_ids, std::vector<std::string>{"d2"});
    CompleteBatchForTest(scheduler, p9, {"d2"}, 23);

    (void)scheduler.NextExecutionPlan(DecodePlanOptions());
    ExpectClearCacheClean(scheduler);
}

TEST(UnifiedHostPoolTest, RetractedHostShortfallPrefersVictimThatReleasesHostPages) {
    SchedulerConfig config =
        HostPrimaryTwoGroupConfig(Role::kFused, /*host_pages=*/6, /*gpu_pages=*/32, /*granularity=*/2,
                                  /*disable_prefix_cache=*/false);
    config.debug_force_retraction_interval = 3;
    config.debug_force_retraction_max_per_request = 1;
    config.snapshot_allocator.total_pages = 16;
    Scheduler scheduler{config};

    std::vector<std::uint32_t> pending_stores;
    const auto run_and_retract = [&](const std::string& rid, std::vector<std::int32_t> prompt, std::int32_t tok_base) {
        scheduler.SubmitRequests({Req(rid, std::move(prompt))});
        StepSingleExtend(scheduler, DefaultPlanOptions(), rid, {tok_base});
        StepSingleExtend(scheduler, DecodePlanOptions(), rid, {tok_base + 1});
        (void)StepExpectSnapshot(scheduler, DecodePlanOptions(), rid, /*ack_now=*/false, &pending_stores);
    };
    run_and_retract("r_private", {1, 2, 3}, 200);
    run_and_retract("r_shared", {101, 102, 103}, 300);

    (void)scheduler.NextExecutionPlan(DecodePlanOptions());
    scheduler.SubmitRequests({Req("r_active", {101, 102, 103, 300, 105, 106})});
    StepSingleExtend(scheduler, DefaultPlanOptions(), "r_active", {400});
    StepSingleExtend(scheduler, DecodePlanOptions(), "r_active", {401});
    AckSnapshots(scheduler, pending_stores);
    ASSERT_EQ(scheduler.CacheGroupAvailablePages("full_attention"), 0);

    // Newer Retracted r_shared shares all its Host pages with r_active -> abort r_private.
    scheduler.Advance(ExecutionEvent{}.With(
        forward::UpdateReserveNumTokens{.request_id = "r_active", .reserve_num_tokens_in_next_schedule_event = 4}));
    const auto p_ab = scheduler.NextExecutionPlan(DecodePlanOptions());
    ASSERT_EQ(p_ab.aborts.size(), 1u);
    EXPECT_EQ(p_ab.aborts.front().request_id, "r_private");
    EXPECT_EQ(p_ab.aborts.front().reason, AbortReason::kImageDoesNotFit);
    EXPECT_EQ(scheduler.RetractedSize(), 1u);
    CompleteBatchForTest(scheduler, p_ab, {"r_active"}, 402);

    ASSERT_TRUE(StepExpectRestore(scheduler, DecodePlanOptions(), "r_shared").aborts.empty());
    const auto p_res = scheduler.NextExecutionPlan(DecodePlanOptions());
    ASSERT_NE(FindForwardBatch(p_res), nullptr);
    EXPECT_EQ(FindForwardBatch(p_res)->request_ids, std::vector<std::string>{"r_shared"});
    CompleteBatchForTest(scheduler, p_res, {"r_shared"}, 302);

    (void)scheduler.NextExecutionPlan(DecodePlanOptions());
    ExpectClearCacheClean(scheduler, 6);
}

TEST(UnifiedHostPoolTest, RetractedHostShortfallBreaksMutualSharingTieWithoutDeadlock) {
    SchedulerConfig config =
        HostPrimaryTwoGroupConfig(Role::kFused, /*host_pages=*/5, /*gpu_pages=*/32, /*granularity=*/2,
                                  /*disable_prefix_cache=*/false);
    config.debug_force_retraction_interval = 3;
    config.debug_force_retraction_max_per_request = 1;
    config.snapshot_allocator.total_pages = 16;
    Scheduler scheduler{config};

    std::vector<std::uint32_t> pending_stores;
    for (const std::string& rid : {std::string{"r1"}, std::string{"r2"}}) {
        scheduler.SubmitRequests({Req(rid, {1, 2, 3})});
        StepSingleExtend(scheduler, DefaultPlanOptions(), rid, {200});
        StepSingleExtend(scheduler, DecodePlanOptions(), rid, {201});
        scheduler.Advance(ExecutionEvent{}.With(
            forward::UpdateReserveNumTokens{.request_id = rid, .reserve_num_tokens_in_next_schedule_event = 8}));
        (void)StepExpectSnapshot(scheduler, DecodePlanOptions(), rid, /*ack_now=*/false, &pending_stores);
    }
    AckSnapshots(scheduler, pending_stores);

    const auto plan = scheduler.NextExecutionPlan(DecodePlanOptions());
    ASSERT_EQ(plan.aborts.size(), 2u);
    EXPECT_EQ(plan.aborts[0].request_id, "r2");
    EXPECT_EQ(plan.aborts[0].reason, AbortReason::kImageDoesNotFit);
    EXPECT_EQ(plan.aborts[1].request_id, "r1");
    EXPECT_EQ(plan.aborts[1].reason, AbortReason::kImageDoesNotFit);
    EXPECT_EQ(scheduler.RetractedSize(), 0u);
    ExpectClearCacheClean(scheduler, 5);
}

TEST(UnifiedHostPoolTest, MixedModeDecodeProgressesWhenNewPromptsSealedByRetractedRequest) {
    SchedulerConfig config;
    config.role = Role::kFused;
    config.enable_mixed_prefill_decode = true;
    config.state_checkpoint_in_forward = true;
    config.prefix_granularity = 4;
    config.max_scheduled_tokens = 8;
    config.decode_input_tokens = 2;
    config.max_batch_size = 4;
    config.max_resident_requests = 4;
    config.device_allocator.total_pages = 33;
    config.host_allocator.total_pages = 6;
    config.disable_l2_cache = true;
    config.disable_prefix_cache = false;
    config.debug_force_retraction_interval = 3;
    config.debug_force_retraction_max_per_request = 1;
    config.cache_groups = {
        HostGroupCfg("full_attention", 4, 6),
        StateGroupCfg("linear_attention_0", 33, /*ckpt_grain=*/8),
        DeviceFullGroupCfg("gpu_kv", 4, 129, /*packing=*/4),
    };
    config.host_group_packing = {1, 1, 4};
    SetTestSnapshotPool(config);
    config.snapshot_allocator.total_pages = 16;
    Scheduler scheduler{config};
    const auto mixed = DefaultPlanOptions();

    std::vector<std::uint32_t> pending_stores;
    scheduler.SubmitRequests({Req("r1", {1, 2, 3, 4, 5})});
    StepSingleExtend(scheduler, mixed, "r1", {200});
    StepSingleExtend(scheduler, mixed, "r1", {201});
    (void)StepExpectSnapshot(scheduler, mixed, "r1", /*ack_now=*/false, &pending_stores);

    scheduler.SubmitRequests({Req("r2", {11, 12, 13, 14, 15})});
    StepSingleExtend(scheduler, mixed, "r2", {300});
    AckSnapshots(scheduler, pending_stores);
    ASSERT_EQ(scheduler.CacheGroupAvailablePages("full_attention"), 0);
    scheduler.SubmitRequests({Req("r_wait", {21, 22, 23, 24, 25})});

    // Mixed mode must NOT reserve MinPrefillChunkTokens for sealed r_wait: r2 decodes immediately.
    const auto p_dec = scheduler.NextExecutionPlan(mixed);
    ASSERT_NE(FindForwardBatch(p_dec), nullptr);
    EXPECT_EQ(FindForwardBatch(p_dec)->request_ids, std::vector<std::string>{"r2"});
    CompleteBatchForTest(scheduler, p_dec, {"r2"}, 301);

    (void)StepExpectRestore(scheduler, mixed, "r1");
    bool r1_finished = false;
    bool r_wait_finished = false;
    for (int step = 0; step < 8 && !(r1_finished && r_wait_finished); ++step) {
        const auto plan = scheduler.NextExecutionPlan(mixed);
        const auto* batch = FindForwardBatch(plan);
        ASSERT_NE(batch, nullptr);
        ExecutionEvent ev;
        for (const std::string& rid : batch->request_ids) {
            if (rid == "r1") {
                ev.With(forward::ExtendResult{.request_id = "r1", .tokens = {202}})
                    .With(forward::Finish{.request_id = "r1"});
                r1_finished = true;
            } else if (rid == "r_wait") {
                ev.With(forward::ExtendResult{.request_id = "r_wait", .tokens = {400}})
                    .With(forward::Finish{.request_id = "r_wait"});
                r_wait_finished = true;
            }
        }
        scheduler.Advance(std::move(ev));
    }
    EXPECT_TRUE(r1_finished);
    EXPECT_TRUE(r_wait_finished);
    (void)scheduler.NextExecutionPlan(mixed);
    ExpectClearCacheClean(scheduler, 5);
}

// Unified Host pool lifecycle and edge-case regression tests.

TEST(UnifiedHostPoolTest, DeviceOomWithColdHostPrefixCacheReportsDeviceOnlyShortfallAndRetracts) {
    // Part 1: Direct CacheCoordinator::Admit shortfall check.
    {
        constexpr std::int32_t kP = 2;
        const std::vector<CacheGroupSpec> specs{HostFullSpec(kP), StateSpec()};
        BlockPool device_pool{2, {1, 1}};
        BlockPool host_pool{4, {2, 1}};
        host_pool.SetRetractionParentReserve(1);
        CacheCoordinator coordinator = MakeTestCoordinator(specs, kP, device_pool, &host_pool, false, false,
                                                           /*snapshot_pool=*/&host_pool);

        for (int i = 0; i < 3; ++i) {
            PublishPrompt(coordinator, {"c" + std::to_string(i) + "_0", "c" + std::to_string(i) + "_1"}, 4,
                          CacheCoordinatorTestAccess::NextAccessEpoch(coordinator), /*publish_state=*/true);
        }
        ASSERT_EQ(host_pool.NumEffectiveEmptyLcmBlocks(), 0);
        ASSERT_EQ(host_pool.NumEmptyLcmBlocks(), 1);

        std::vector<BlockTable> pin1(specs.size()), pin2(specs.size()), blocked(specs.size());
        ASSERT_TRUE(AdmitForTest(coordinator, pin1, /*num_tokens=*/2).has_value());
        ASSERT_TRUE(AdmitForTest(coordinator, pin2, /*num_tokens=*/2).has_value());
        ASSERT_EQ(device_pool.NumEmptyLcmBlocks(), 0);
        ASSERT_EQ(host_pool.NumEffectiveEmptyLcmBlocks(), 0);

        const AdmissionOutcome blocked_outcome = AdmitOutcomeForTest(coordinator, blocked, /*num_tokens=*/4);
        const auto* shortfall = std::get_if<AdmissionShortfall>(&blocked_outcome);
        ASSERT_NE(shortfall, nullptr);
        EXPECT_TRUE(shortfall->device);
        EXPECT_FALSE(shortfall->host);
        EXPECT_FALSE(shortfall->HostOnly());
    }

    // Part 2: End-to-end Scheduler: pure Device OOM under steady-state cold Host prefix cache retracts.
    SchedulerConfig cfg;
    cfg.role = Role::kFused;
    cfg.prefix_granularity = 2;
    cfg.max_scheduled_tokens = 32;
    cfg.max_batch_size = 4;
    cfg.max_resident_requests = 4;
    cfg.device_allocator.total_pages = 5;
    cfg.host_allocator.total_pages = 7;
    cfg.retraction_parent_reserve = 1;
    cfg.snapshot_allocator.total_pages = 1;
    cfg.max_retracted_requests = 4;
    cfg.disable_l2_cache = true;
    cfg.disable_prefix_cache = false;
    cfg.cache_groups = {
        HostGroupCfg("full_attention", 2, 25),
        DeviceFullGroupCfg("dsa_index_k", 2, 17, /*packing=*/4),
    };
    cfg.host_group_packing = {4, 8};
    Scheduler scheduler{cfg};

    for (int i = 0; i < 3; ++i) {
        const std::string rid = "cold-" + std::to_string(i);
        scheduler.SubmitRequests({Req(rid, MakeAlignedTokens(7, 2, (i + 1) * 1000), 1)});
        ExecutionPlan p = scheduler.NextExecutionPlan(DefaultPlanOptions());
        ASSERT_NE(FindForwardBatch(p), nullptr);
        CompleteBatchForTest(scheduler, p, {rid}, 10 + i);
    }
    ASSERT_EQ(scheduler.HostPoolFreeBlocks(), 1);
    ASSERT_EQ(scheduler.HostPoolEffectiveFreeBlocks(), 0);

    scheduler.SubmitRequests({Req("d1", MakeAlignedTokens(6, 2, 50000)), Req("d2", MakeAlignedTokens(5, 2, 60000))});
    ExecutionPlan p1 = scheduler.NextExecutionPlan(DefaultPlanOptions());
    ASSERT_NE(FindForwardBatch(p1), nullptr);
    ASSERT_EQ(FindForwardBatch(p1)->request_ids.size(), 2u);
    CompleteBatchForTest(scheduler, p1, {}, 200);
    ASSERT_EQ(scheduler.EmptyLcmBlocks(), 0);
    ASSERT_EQ(scheduler.HostPoolEffectiveFreeBlocks(), 0);

    bool saw_snapshot = false;
    for (int step = 0; step < 16 && !saw_snapshot; ++step) {
        ExecutionPlan p = scheduler.NextExecutionPlan(DefaultPlanOptions());
        EXPECT_TRUE(p.aborts.empty());
        if (const SnapshotStoreBatch* snap = FindSnapshotStore(p)) {
            saw_snapshot = true;
            AckSnapshots(scheduler, snap->op_ids);
            break;
        }
        if (FindForwardBatch(p) != nullptr) CompleteBatchForTest(scheduler, p, {}, 210 + step);
    }
    EXPECT_TRUE(saw_snapshot);
    EXPECT_TRUE(SchedulerInvariantViolations(scheduler).empty());
}

class UnifiedHostAtomicRetractionTest : public ::testing::TestWithParam<bool> {};

TEST_P(UnifiedHostAtomicRetractionTest, AtomicJointAcquisitionTwoParentScenario) {
    const bool write_back = GetParam();
    const std::vector<CacheGroupSpec> specs{DeviceFullSpec(8, 4), DeviceFullSpec(2, 4)};
    BlockPool device_pool{16, {4, 4}};
    BlockPool host_pool{2, {4, 4}};
    CacheCoordinator coordinator = MakeTestCoordinator(specs, 8, device_pool, &host_pool, write_back, /*host_l2=*/true,
                                                       /*snapshot_pool=*/&host_pool, /*disk_pool=*/nullptr,
                                                       /*stream_to_host=*/!write_back);
    ASSERT_TRUE(coordinator.UsesUnifiedHostSnapshotPool());
    TierTransferManager transfers{coordinator};

    // Parent 1 bound to g0: 1 pinned + 3 cached @ epoch 10; Parent 2 bound to g1: 4 cached @ epoch 1.
    CacheBlockRef pinned_g0 = host_pool.AcquireBlock(0);
    ASSERT_TRUE(pinned_g0);
    const std::int32_t parent1 = pinned_g0->Location().lcm_block_id;
    for (int i = 0; i < 3; ++i) {
        CacheBlockRef b = host_pool.AcquireBlock(0);
        ASSERT_TRUE(b);
        ASSERT_EQ(b->Location().lcm_block_id, parent1);
        PrefixCacheIndex::CachedBlockMetadata meta;
        meta.eviction.last_access_epoch = 10;
        meta.eviction.boundary_kind = CacheBoundaryKind::kEndpoint;
        coordinator.Host().CacheHostBlock(b, KeyOf(0, "p1_g0_" + std::to_string(i)), meta);
    }
    std::int32_t parent2 = 0;
    for (int i = 0; i < 4; ++i) {
        CacheBlockRef b = host_pool.AcquireBlock(1);
        ASSERT_TRUE(b);
        if (i == 0) {
            parent2 = b->Location().lcm_block_id;
            ASSERT_NE(parent2, parent1);
        } else {
            ASSERT_EQ(b->Location().lcm_block_id, parent2);
        }
        PrefixCacheIndex::CachedBlockMetadata meta;
        meta.eviction.last_access_epoch = 1;
        meta.eviction.boundary_kind = CacheBoundaryKind::kEndpoint;
        coordinator.Host().CacheHostBlock(b, KeyOf(1, "p2_g1_" + std::to_string(i)), meta);
    }
    ASSERT_EQ(host_pool.NumEmptyLcmBlocks(), 0);

    std::vector<BlockTable> victim_tables(specs.size());
    ASSERT_TRUE(AdmitForTest(coordinator, victim_tables, /*num_tokens=*/8).has_value());
    ASSERT_EQ(victim_tables[0].NumBlocks(), 1);
    ASSERT_EQ(victim_tables[1].NumBlocks(), 4);

    std::vector<std::vector<ImageSlot>> published(specs.size());
    published[0].push_back(ImageSlot{.slot_index = 0, .block = victim_tables[0].Blocks()[0], .key = KeyOf(0, "v_b0")});

    const auto split = transfers.SplitRetractionImage(victim_tables, /*num_tokens=*/8, published);
    ASSERT_FALSE(split.shortfall.has_value());
    EXPECT_EQ(split.num_host_boundaries, 1u);

    SnapshotSlotAllocator blob_alloc{2};
    auto blob_slot = std::make_shared<SnapshotSlotIndex>(blob_alloc.Allocate());
    const auto stores = transfers.StartRetractionStores("victim", 0, blob_slot, victim_tables, 8, split);
    ASSERT_TRUE(stores.has_value());
    EXPECT_EQ(transfers.WriteBackStatsFor(HostStoreCause::kRetraction).image_refused, 0u);
    ASSERT_TRUE(stores->host_store.has_value());
    EXPECT_EQ(stores->host_store->transfers.size(), 1u);
    EXPECT_EQ(stores->host_store->transfers[0].group_id, 0u);
    EXPECT_EQ(stores->snapshot_store.transfers.size(), 4u);
    for (const CacheTransfer& tr : stores->snapshot_store.transfers) EXPECT_EQ(tr.group_id, 1u);

    transfers.CompleteWriteBack(stores->host_store->op_id);
    transfers.CompleteSnapshotStore(stores->snapshot_store.op_id);
}

INSTANTIATE_TEST_SUITE_P(WritePolicies, UnifiedHostAtomicRetractionTest, ::testing::Bool());

TEST(UnifiedHostPoolTest, PendingHostCopiesComposesChainsAndPrunesReleasedDestinations) {
    BlockPool host_pool{4, {4}};
    const std::vector<std::string> group_ids{"full_attention"};
    std::vector<CacheBlockRef> b = host_pool.AcquireBlocks(0, 6);
    ASSERT_EQ(b.size(), 6u);
    std::array<std::int32_t, 6> p{};
    for (std::size_t i = 0; i < 6; ++i) p[i] = host_pool.ResolveCacheBlockId(0, b[i]->Location());

    PendingHostCopies pending{1};
    // Chain: p0 -> p1, then p1 -> p2 composes onto p0 -> p2; releasing intermediate p1 marks it dead.
    const std::uint64_t g1 = b[1]->Generation();
    EXPECT_TRUE(pending.RecordCopy(0, p[0], p[1], b[0]->Generation(), b[1]));
    EXPECT_TRUE(pending.AnyLiveCopies());
    EXPECT_TRUE(pending.IsFilledByPlan(0, *b[1]));
    b[1].reset();
    EXPECT_FALSE(pending.AnyLiveCopies());
    EXPECT_TRUE(pending.RecordCopy(0, p[1], p[2], g1, b[2]));
    EXPECT_TRUE(pending.IsLiveDestination(0, *b[2]));

    // Round-trip cancellation: p3 -> p4 then p4 -> p3 emits 0 copies.
    const std::uint64_t g4 = b[4]->Generation();
    EXPECT_TRUE(pending.RecordCopy(0, p[3], p[4], b[3]->Generation(), b[4]));
    b[4].reset();
    EXPECT_FALSE(pending.RecordCopy(0, p[4], p[3], g4, b[3]));

    // Immediate slot reuse after release has zero ABA conflict with an earlier copy destination.
    const CacheBlockLocation p2_loc = b[2]->Location();
    const std::int32_t p2_id = p[2];
    b[2].reset();
    EXPECT_FALSE(pending.AnyLiveCopies());
    CacheBlockRef reused = host_pool.AcquireBlockAt(0, p2_loc);
    ASSERT_TRUE(reused);
    pending.RecordZero(0, p2_id, reused);
    EXPECT_TRUE(pending.IsLiveZero(0, *reused));

    // Copying from a block freshly zeroed in this plan emits a zero instead of copying uninitialized bytes.
    EXPECT_FALSE(pending.RecordCopy(0, p2_id, p[5], reused->Generation(), b[5]));
    EXPECT_TRUE(pending.IsLiveZero(0, *b[5]));

    ExecutionPlan plan;
    EXPECT_FALSE(pending.Flush(plan, group_ids));
    EXPECT_TRUE(plan.pages_to_copy["full_attention"].empty());
    EXPECT_EQ(plan.pages_to_zero["full_attention"], (std::vector<std::int32_t>{p2_id, p[5]}));
}

TEST(UnifiedHostPoolTest, OnImageDoesNotFitPrunesFreedHostPagesToCopyOnly) {
    SchedulerConfig cfg = UnifiedHostConfig(8, 4, /*disable_l2_cache=*/true, /*retraction_reserve=*/0);
    cfg.max_retracted_requests = 0;
    cfg.disable_prefix_cache = false;
    Scheduler scheduler{cfg};

    scheduler.SubmitRequests({Req("r_peer", {1, 2}, 1)});
    (void)RunStep(scheduler, DefaultPlanOptions(), {"r_peer"}, 90);

    scheduler.SubmitRequests({Req("r_victim", {1, 2, 3}, 4)});
    (void)RunStep(scheduler, DefaultPlanOptions(), {}, 91);

    const auto& tables = SchedulerTestAccess::RequestBlockTables(scheduler, "r_victim");
    const CacheBlockRef shared_blk = tables[kHostGroup].Blocks()[0];
    CacheBlockRef private_blk = tables[kHostGroup].Blocks()[1];
    ASSERT_TRUE(shared_blk && private_blk);
    const BlockPool& host_pool = *SchedulerTestAccess::Coordinator(scheduler).Store().HostPool();
    const std::int32_t shared_page = host_pool.ResolveCacheBlockId(kHostGroup, shared_blk->Location());
    const std::int32_t private_page = host_pool.ResolveCacheBlockId(kHostGroup, private_blk->Location());

    ExecutionPlan synthetic_plan;
    PendingHostCopies host_copies{cfg.cache_groups.size()};
    EXPECT_TRUE(host_copies.RecordCopy(kHostGroup, 99, shared_page, 0, shared_blk));
    host_copies.RecordZero(kHostGroup, private_page, private_blk);
    // Drop local copy of private_blk so only r_victim owns it; AbortEvent frees it automatically.
    private_blk.reset();

    ASSERT_TRUE(SchedulerTestAccess::RetractVictim(scheduler, "r_victim", synthetic_plan, host_copies).has_value());
    const std::array<std::string, 3> group_ids{"full_attention", "linear_attention", "dsa_index_k"};
    EXPECT_TRUE(host_copies.Flush(synthetic_plan, group_ids));
    ASSERT_EQ(synthetic_plan.aborts.size(), 1u);
    EXPECT_EQ(synthetic_plan.aborts[0].request_id, "r_victim");
    EXPECT_EQ(synthetic_plan.pages_to_copy.at("full_attention"),
              (std::vector<std::pair<std::int32_t, std::int32_t>>{{99, shared_page}}));
    EXPECT_TRUE(synthetic_plan.pages_to_zero["full_attention"].empty());
    EXPECT_TRUE(SchedulerInvariantViolations(scheduler).empty());
}

class FusedUnifiedHostSnapshotTest : public ::testing::TestWithParam<SchedulerConfig::HostWritePolicy> {};

TEST_P(FusedUnifiedHostSnapshotTest, RegularFusedUsesUnifiedHostSnapshotPoolEndToEnd) {
    const auto policy = GetParam();
    SchedulerConfig cfg;
    cfg.role = Role::kFused;
    cfg.prefix_granularity = 2;
    cfg.max_scheduled_tokens = 32;
    cfg.max_batch_size = 4;
    cfg.max_resident_requests = 4;
    cfg.device_allocator.total_pages = 9;
    cfg.host_allocator.total_pages = 9;
    cfg.snapshot_allocator.total_pages = 1;
    cfg.max_retracted_requests = 4;
    cfg.retraction_parent_reserve = 2;
    cfg.host_write_policy = policy;
    if (policy == SchedulerConfig::HostWritePolicy::kWriteThrough) {
        cfg.host_store_hold_max_plans = 0;
        cfg.host_store_hold_max_blocks = 0;
    }
    cfg.debug_force_retraction_interval = 2;
    cfg.debug_force_retraction_max_per_request = 1;
    cfg.cache_groups = {DeviceFullGroupCfg("full_attention", 2, 9)};
    cfg.host_group_packing = {1};

    EXPECT_FALSE(cfg.HasHostPrimaryGroups());
    EXPECT_TRUE(cfg.HasHostCache());
    EXPECT_TRUE(cfg.UsesUnifiedHostSnapshotPool());
    EXPECT_TRUE(cfg.HasRetractionSnapshots());
    EXPECT_NO_THROW(cfg.Validate());

    SchedulerConfig separate_cfg = cfg;
    separate_cfg.snapshot_allocator.total_pages = 5;
    EXPECT_FALSE(separate_cfg.UsesUnifiedHostSnapshotPool());
    EXPECT_TRUE(separate_cfg.HasSnapshotPool());
    EXPECT_NO_THROW(separate_cfg.Validate());

    SchedulerConfig shared_l2_cfg = cfg;
    shared_l2_cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
    shared_l2_cfg.host_store_hold_max_plans = 0;
    shared_l2_cfg.host_store_hold_max_blocks = 0;
    shared_l2_cfg.shared_l2_config = SharedL2Config{.max_writes_in_flight = 2, .max_keys_per_write = 8};
    EXPECT_FALSE(shared_l2_cfg.UsesUnifiedHostSnapshotPool());
    EXPECT_THROW(shared_l2_cfg.Validate(), std::invalid_argument);

    Scheduler scheduler{cfg};
    EXPECT_TRUE(SchedulerTestAccess::Coordinator(scheduler).UsesUnifiedHostSnapshotPool());
    EXPECT_EQ(scheduler.HostPoolFreeBlocks(), 8);
    EXPECT_EQ(scheduler.HostPoolEffectiveFreeBlocks(), 6);

    scheduler.SubmitRequests({Req("r1", {1, 2, 3, 4, 5}, 6)});
    bool saw_snapshot = false;
    bool saw_restore = false;
    int resumed_steps = 0;
    for (int step = 0; step < 20; ++step) {
        ExecutionPlan p = scheduler.NextExecutionPlan(DefaultPlanOptions());
        EXPECT_TRUE(p.aborts.empty());
        AckWriteBacksInPlan(scheduler, p);
        if (const auto* sn = FindSnapshotStore(p)) {
            saw_snapshot = true;
            EXPECT_LT(scheduler.HostPoolFreeBlocks(), 8);
            AckSnapshots(scheduler, sn->op_ids);
        }
        if (const auto* rs = FindRestore(p)) {
            saw_restore = true;
            AckRestores(scheduler, rs->op_ids);
        }
        if (FindForwardBatch(p) != nullptr && !FindForwardBatch(p)->request_ids.empty()) {
            if (saw_restore) ++resumed_steps;
            const std::vector<std::string> fin =
                resumed_steps >= 2 ? std::vector<std::string>{"r1"} : std::vector<std::string>{};
            CompleteBatchForTest(scheduler, p, fin, 50 + step);
            if (!fin.empty()) break;
        }
    }
    EXPECT_TRUE(saw_snapshot);
    EXPECT_TRUE(saw_restore);
    for (int i = 0; i < 4; ++i) AckWriteBacksInPlan(scheduler, scheduler.NextExecutionPlan(DefaultPlanOptions()));
    EXPECT_TRUE(scheduler.ClearCache());
    EXPECT_EQ(scheduler.HostPoolFreeBlocks(), 8);
    EXPECT_EQ(scheduler.EmptyLcmBlocks(), 8);
    EXPECT_TRUE(SchedulerInvariantViolations(scheduler).empty());
}

INSTANTIATE_TEST_SUITE_P(WritePolicies, FusedUnifiedHostSnapshotTest,
                         ::testing::Values(SchedulerConfig::HostWritePolicy::kWriteBack,
                                           SchedulerConfig::HostWritePolicy::kWriteThrough));

TEST(UnifiedHostPoolTest, HostOnlyShortfallLoopsMultiParentHostCompact) {
    Scheduler scheduler{MakeFusedHostConfig({
        .prefix_granularity = 64,
        .max_scheduled_tokens = 1024,
        .max_batch_size = 8,
        .device_total_pages = 33,
        .host_total_pages = 9,
        .max_retracted_requests = 4,
        .cache_groups = {HostGroupCfg("host_a", 64, 33), HostGroupCfg("host_b", 16, 33),
                         StateGroupCfg("linear_attention", 33)},
        .host_group_packing = {4, 4, 1},
    })};

    scheduler.SubmitRequests({Req("s0", {10001}), Req("s1", {20001}), Req("s2", {30001}), Req("s3", {40001})});
    for (const auto& opts : {DefaultPlanOptions(), DecodePlanOptions()}) {
        ExecutionPlan p = scheduler.NextExecutionPlan(opts);
        ASSERT_NE(FindForwardBatch(p), nullptr);
        ASSERT_EQ(FindForwardBatch(p)->request_ids.size(), 4u);
        CompleteBatchForTest(scheduler, p, {}, 10);
    }
    ASSERT_EQ(scheduler.HostPoolFreeBlocks(), 0);
    ASSERT_EQ(scheduler.HostPoolActiveBlocks(), 8);

    ExecutionEvent reserve_ev;
    reserve_ev.With(
        forward::UpdateReserveNumTokens{.request_id = "s0", .reserve_num_tokens_in_next_schedule_event = 272});
    for (int i = 1; i < 4; ++i) {
        reserve_ev.With(forward::UpdateReserveNumTokens{.request_id = "s" + std::to_string(i),
                                                        .reserve_num_tokens_in_next_schedule_event = 208});
    }
    scheduler.Advance(std::move(reserve_ev));

    ExecutionPlan plan = scheduler.NextExecutionPlan(DecodePlanOptions());
    EXPECT_TRUE(plan.aborts.empty());
    EXPECT_GE(plan.pages_to_copy.at("host_a").size() + plan.pages_to_copy.at("host_b").size(), 2u);
    const ForwardBatch* fb = FindForwardBatch(plan);
    ASSERT_NE(fb, nullptr);
    EXPECT_NE(std::ranges::find(fb->request_ids, "s0"), fb->request_ids.end());
    EXPECT_TRUE(SchedulerInvariantViolations(scheduler).empty());
}

TEST(UnifiedHostPoolTest, RetractionParentReserveAccountedInHostCapacityAndDiskCleanReserve) {
    // 1. SchedulerConfig::HostBlockCapacity subtracts retraction_parent_reserve (clamped >= 0).
    SchedulerConfig cfg = UnifiedHostConfig(10, 4, /*disable_l2_cache=*/false, /*retraction_reserve=*/3);
    EXPECT_EQ(cfg.HostBlockCapacity(), (10 - 3) * 4);
    cfg.retraction_parent_reserve = 20;
    EXPECT_EQ(cfg.HostBlockCapacity(), 0);

    cfg.cache_groups[kHostGroup].primary_tier = CacheTier::kDevice;
    cfg.cache_groups[kHostGroup].cache_blocks_per_lcm_block = 4;
    cfg.device_allocator.total_pages = 11;
    cfg.cache_groups[kHostGroup].total_pages = 41;
    cfg.cache_groups[kStateGroup].total_pages = 11;
    cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteBack;
    cfg.retraction_parent_reserve = 3;
    cfg.disk_allocator.total_pages = 17;
    cfg.disk_config = MakeTestDiskConfig(/*max_host_blocks=*/32);
    EXPECT_THROW(cfg.Validate(), std::invalid_argument);
    cfg.disk_config->max_host_blocks = 28;
    EXPECT_NO_THROW(cfg.Validate());

    // 2. HostCache::CleanReserveStatus and DiskTransferManager::StartCleaning use effective empty parents.
    const std::vector<CacheGroupSpec> specs{DeviceFullSpec(2)};
    BlockPool device_pool{8, {1}}, host_pool{6, {1}}, disk_pool{8, {1}};
    host_pool.SetRetractionParentReserve(3);
    CacheCoordinator coordinator = MakeTestCoordinator(specs, 2, device_pool, &host_pool, /*write_back=*/true,
                                                       /*host_l2=*/true, /*snapshot_pool=*/&host_pool, &disk_pool);
    EXPECT_TRUE(coordinator.Host().CleanReserveStatus(3).meets_target);
    EXPECT_FALSE(coordinator.Host().CleanReserveStatus(4).meets_target);

    {
        PublishPrompt(coordinator, {"d0"}, 2, CacheCoordinatorTestAccess::NextAccessEpoch(coordinator), false);
        CacheBlockRef dirty = coordinator.Host().AcquireHostBlock(0, 0);
        ASSERT_TRUE(dirty);
        coordinator.Host().CacheHostBlock(dirty, KeyOf(0, "d0"), std::nullopt);
        ASSERT_TRUE(coordinator.ClearDeviceCache());
    }
    ASSERT_EQ(host_pool.NumEmptyLcmBlocks(), 5);
    ASSERT_EQ(host_pool.NumEffectiveEmptyLcmBlocks(), 2);

    DiskTransferManager disk_mgr{coordinator, MakeTestDiskConfig(3, 2, 4, 3, /*clean_reserve=*/3)};
    disk_mgr.StartCleaning();
    const auto cmds = disk_mgr.TakeCommands();
    EXPECT_EQ(cmds.size(), 1u);
    if (!cmds.empty()) disk_mgr.Complete(cache::DiskDone{.op_id = cmds[0].op_id, .success = true});
}

TEST(UnifiedHostPoolTest, HasDeviceReclaimableParentsAboveMatchesExactCount) {
    const std::vector<CacheGroupSpec> specs{DeviceFullSpec(2, 2)};
    BlockPool device_pool{8, {2}};
    CacheCoordinator coordinator = MakeTestCoordinator(specs, 2, device_pool, nullptr);

    for (int i = 0; i < 2; ++i) {
        PublishPrompt(coordinator, {"h" + std::to_string(i) + "_0", "h" + std::to_string(i) + "_1"}, 4,
                      CacheCoordinatorTestAccess::NextAccessEpoch(coordinator), false);
    }
    std::vector<BlockTable> pinned(1);
    ASSERT_TRUE(AdmitForTest(coordinator, pinned, /*num_tokens=*/8).has_value());

    const std::int32_t exact = coordinator.NumAvailableLcmBlocks();
    EXPECT_EQ(exact, 6);
    for (std::int64_t t = -1; t <= 10; ++t) {
        EXPECT_EQ(coordinator.HasDeviceReclaimableParentsAbove(t), exact > t) << "mismatch at threshold=" << t;
    }

    // Narrow near-OOM band with external pin recheck: 61 active, 2 empty, 1 evictable at highest parent ID.
    constexpr std::int32_t kTotal = 64;
    const std::vector<CacheGroupSpec> narrow_specs{DeviceFullSpec(2, 1)};
    BlockPool narrow_pool{kTotal, {1}};
    CacheCoordinator narrow = MakeTestCoordinator(narrow_specs, 2, narrow_pool, nullptr);
    std::vector<BlockTable> active_tables(1);
    ASSERT_TRUE(AdmitForTest(narrow, active_tables, /*num_tokens=*/(kTotal - 3) * 2).has_value());
    auto empty_holders = narrow_pool.AcquireBlocks(0, 2);
    PublishPrompt(narrow, {"highest_evictable"}, 2, CacheCoordinatorTestAccess::NextAccessEpoch(narrow), false);
    empty_holders.clear();
    EXPECT_TRUE(narrow.HasDeviceReclaimableParentsAbove(2));
    EXPECT_FALSE(narrow.HasDeviceReclaimableParentsAbove(3));

    CacheBlockRef external_pin = narrow.AcquireDeviceCachedBlock(KeyOf(0, "highest_evictable"));
    ASSERT_TRUE(external_pin);
    EXPECT_FALSE(narrow.HasDeviceReclaimableParentsAbove(2));
    external_pin.reset();
    EXPECT_TRUE(narrow.HasDeviceReclaimableParentsAbove(2));
    narrow.Free(active_tables);
}

TEST(UnifiedHostPoolTest, RestoreHysteresisGateIncludesReservePrefillDemands) {
    SchedulerConfig cfg = UnifiedHostConfig(16, 4, /*disable_l2_cache=*/true, /*retraction_reserve=*/2);
    cfg.device_allocator.total_pages = 8;
    cfg.cache_groups[kStateGroup].total_pages = 8;
    cfg.cache_groups[kDeviceFullGroup].total_pages = 15;
    cfg.cache_groups[kDeviceFullGroup].cache_blocks_per_lcm_block = 2;
    cfg.host_group_packing = {4, 1, 2};
    cfg.max_retracted_requests = 4;
    cfg.async_retract_device_headroom_parents = 2;
    cfg.disable_prefix_cache = true;
    cfg.debug_force_retraction_interval = 3;
    cfg.debug_force_retraction_max_per_request = 1;
    Scheduler sched2{cfg};

    sched2.SubmitRequests({Req("r_ret", {1, 2, 3}), Req("r_hold", {101}, 3)});
    for (int round = 0; round < 2; ++round) {
        ExecutionPlan p = sched2.NextExecutionPlan(DefaultPlanOptions());
        if (round == 1) {
            ASSERT_EQ(FindSnapshotStore(p), nullptr);
        }
        ASSERT_NE(FindForwardBatch(p), nullptr);
        ASSERT_EQ(FindForwardBatch(p)->request_ids.size(), 2u);
        CompleteBatchForTest(sched2, p, {}, 10 + round);
    }

    CompleteBatchForTest(sched2, StepExpectSnapshot(sched2, DefaultPlanOptions(), "r_ret"), {}, 12);
    ASSERT_EQ(SchedulerTestAccess::Coordinator(sched2).NumAvailableLcmBlocks(), 5);

    ExecutionPlan p4 = sched2.NextExecutionPlan(DefaultPlanOptions());
    EXPECT_EQ(FindRestore(p4), nullptr);
    ASSERT_NE(FindForwardBatch(p4), nullptr);
    CompleteBatchForTest(sched2, p4, {"r_hold"}, 13);

    ExecutionPlan p5 = sched2.NextExecutionPlan(DefaultPlanOptions());
    ASSERT_NE(FindRestore(p5), nullptr);
    EXPECT_EQ(FindRestore(p5)->request_ids, (std::vector<std::string>{"r_ret"}));
    EXPECT_TRUE(SchedulerInvariantViolations(sched2).empty());
}

TEST(UnifiedHostPoolTest, AffinityLiveTableLookbackPreventsStaleOrShortHijack) {
    const std::vector<CacheGroupSpec> specs{HostFullSpec(2)};
    BlockPool device_pool{4, {1}}, host_pool{4, {4}};
    CacheCoordinator coordinator = MakeTestCoordinator(specs, 2, device_pool, &host_pool, false, false, &host_pool);
    coordinator.SetHostAffinityThresholdPages(2);

    // Long request opens dedicated parent P; fill the other empty parents briefly so
    // releasing P puts P at the FIFO front and req_b reuses P, proving ABA-safe isolation.
    std::vector<BlockTable> req_a(1), req_b(1);
    ASSERT_TRUE(AdmitForTest(coordinator, req_a, /*num_tokens=*/4).has_value());
    const std::int32_t parent_p = req_a[0].Blocks()[0]->Location().lcm_block_id;
    std::vector<CacheBlockRef> fill_other_parents =
        host_pool.AcquireBlocksWithAffinity(0, 12, {}, {.spare_empty_parents = 3, .open_dedicated = false});
    ASSERT_EQ(host_pool.NumEmptyLcmBlocks(), 0);
    coordinator.Free(req_a);
    ASSERT_EQ(host_pool.NumEmptyLcmBlocks(), 1);

    ASSERT_TRUE(AdmitForTest(coordinator, req_b, /*num_tokens=*/4).has_value());
    const std::int32_t parent_b = req_b[0].Blocks()[0]->Location().lcm_block_id;
    EXPECT_EQ(parent_p, parent_b);
    fill_other_parents.clear();
    ASSERT_TRUE(AdmitForTest(coordinator, req_a, /*num_tokens=*/4).has_value());
    EXPECT_NE(req_a[0].Blocks()[0]->Location().lcm_block_id, parent_b);

    // Short request (below threshold) must never hijack a dedicated parent while a shared parent fits.
    std::vector<BlockTable> short_req(1);
    ASSERT_TRUE(AdmitForTest(coordinator, short_req, /*num_tokens=*/2).has_value());
    const std::int32_t short_parent = short_req[0].Blocks()[0]->Location().lcm_block_id;
    EXPECT_NE(short_parent, parent_b);
    EXPECT_NE(short_parent, req_a[0].Blocks()[0]->Location().lcm_block_id);
    coordinator.Free(short_req);
    coordinator.Free(req_a);
    coordinator.Free(req_b);
}

TEST(UnifiedHostPoolTest, AffinityAcquireDelegatesSafelyWhenHostTailsConfigured) {
    BlockPool pool{3, {2}, HostTailConfig{.group = 0, .parts = 1, .tail_slots_per_parent = 2}};
    const BlockPool::AffinityPlacement shared{.spare_empty_parents = 0, .open_dedicated = true};
    auto b1 = pool.AcquireBlocksWithAffinity(0, 1, {}, shared);
    auto b2 = pool.AcquireBlocksWithAffinity(0, 1, {}, shared);
    ASSERT_EQ(b1.size(), 1u);
    ASSERT_EQ(b2.size(), 1u);
    EXPECT_EQ(pool.NumEmptyLcmBlocks(), 1);
    EXPECT_TRUE(pool.AcquireBlocksWithAffinity(0, 1, {}, shared).empty());
}

TEST(UnifiedHostPoolTest, RestoreUsesAffinityForGraduatedHostPrimaryGroup) {
    const std::vector<CacheGroupSpec> specs{HostFullSpec(2), StateSpec()};
    BlockPool device_pool{8, {1, 1}}, host_pool{8, {4, 1}};
    CacheCoordinator coordinator = MakeTestCoordinator(specs, 2, device_pool, &host_pool, false, false, &host_pool);
    coordinator.SetHostAffinityThresholdPages(2);

    std::vector<BlockTable> tables(specs.size());
    ASSERT_TRUE(AdmitForTest(coordinator, tables, /*num_tokens=*/4).has_value());
    auto taken = coordinator.TakeImage(tables, /*num_tokens=*/4, std::vector<std::vector<ImageSlot>>(specs.size()));
    ASSERT_TRUE(taken.has_value());
    coordinator.Free(tables);

    std::vector<BlockTable> restored(specs.size());
    std::vector<GroupDemand> restore_demands{
        GroupDemand{.table = &restored[0], .extent = DenseGrowth{.num_tokens = 0}, .reserve_tokens = 2},
        GroupDemand{.table = &restored[1], .extent = StateStep{.kind = StateStep::Kind::kKeep}},
    };
    const std::int32_t retained_parent = taken->image.tables[0].slots[0].block->Location().lcm_block_id;
    ASSERT_TRUE(std::holds_alternative<AdmissionResult>(coordinator.Restore(
        taken->image, restore_demands, std::nullopt, CacheCoordinatorTestAccess::NextAccessEpoch(coordinator))));
    EXPECT_EQ(restored[0].Blocks().back()->Location().lcm_block_id, retained_parent);
    EXPECT_EQ(host_pool.OccupiedCount(retained_parent), 3);
    EXPECT_EQ(host_pool.NumEmptyLcmBlocks(), 6);
    coordinator.Free(restored);
}

TEST(UnifiedHostPoolTest, HostCompactSameRoundDeduplicationAndImmediateReusePrunesStaleHostCopy) {
    const std::vector<CacheGroupSpec> specs{HostFullSpec(4), StateSpec()};
    const std::vector<std::string> group_names{"host_full", "state"};
    BlockPool device_pool{8, {1, 1}}, host_pool{2, {2, 1}};
    CacheCoordinator coordinator = MakeTestCoordinator(specs, 4, device_pool, &host_pool, false, false, &host_pool);

    std::vector<BlockTable> table_a(specs.size()), table_b(specs.size());
    std::vector<std::vector<CacheBlockRef>> copy_in_b(specs.size());
    ASSERT_TRUE(AdmitForTest(coordinator, table_a, /*num_tokens=*/4).has_value());
    CacheBlockRef filler = host_pool.AcquireBlock(0);
    ASSERT_TRUE(filler);
    const auto b_first = AdmitForTest(coordinator, table_b, /*num_tokens=*/4);
    ASSERT_TRUE(b_first.has_value());
    ASSERT_EQ(table_b[0].Blocks()[0]->Location().lcm_block_id, 2);

    const std::vector<std::string> h_shared{"h_shared"};
    CacheCompletedBlocksForTest(coordinator, table_a, h_shared, b_first->access_epoch, 0, 4, CacheBoundaryKind::kChunk,
                                false, false);
    filler.reset();

    PendingHostCopies host_copies{specs.size()};
    std::vector<HostCompactor::Target> targets{MakeCompactTarget(1, table_b, copy_in_b)};
    const auto compacted = HostCompactor{coordinator}.CompactParents(targets, /*parents_needed=*/1);
    ASSERT_EQ(compacted.parents_freed, 1);
    ASSERT_EQ(compacted.copies[0].size(), 1u);
    const HostBlockCopy& moved = compacted.copies[0][0];
    const CacheBlockRef& dst_ref = table_b[0].Blocks()[static_cast<std::size_t>(moved.table_slot)];
    const std::int32_t p_dst = moved.destination_page;
    const CacheBlockLocation dst_loc = dst_ref->Location();
    const std::uint64_t compacted_gen = dst_ref->Generation();
    ASSERT_TRUE(host_copies.RecordCopy(0, moved.source_page, moved.destination_page, moved.source_generation, dst_ref));

    // Same-round publish deduplicates P_dst (release observer marks copy dead); Phase B acquires
    // table_b's next block before publication, then a same-round admission immediately reuses dst_loc
    // at a newer generation before Flush().
    RequestProgress pub_progress{
        .completed_pages =
            CompletedPages{
                .prefix_hashes = h_shared, .first_new_prefix_page = 0, .boundary_kind = CacheBoundaryKind::kChunk},
        .num_computed_tokens = 4,
    };
    std::vector<GroupDemand> step2_demands{
        GroupDemand{
            .table = &table_b[0], .extent = DenseGrowth{.num_tokens = 2}, .reserve_tokens = 2, .landed_tokens = 8},
        GroupDemand{.table = &table_b[1], .extent = StateStep{.kind = StateStep::Kind::kKeep}},
    };
    AdmissionOutcome step2_out = coordinator.Admit(coordinator.Prober().ProbePrefix({}), step2_demands, pub_progress,
                                                   {}, CopyInPoint{.tokens = 6}, b_first->access_epoch, {}, {});
    auto* step2 = std::get_if<AdmissionResult>(&step2_out);
    ASSERT_NE(step2, nullptr);
    EXPECT_FALSE(host_pool.IsOccupied(dst_loc));
    EXPECT_FALSE(host_copies.AnyLiveCopies());

    std::vector<BlockTable> table_c(specs.size());
    std::vector<GroupDemand> step3_demands{
        GroupDemand{
            .table = &table_c[0], .extent = DenseGrowth{.num_tokens = 4}, .reserve_tokens = 0, .landed_tokens = 4},
        GroupDemand{.table = &table_c[1], .extent = StateStep{.kind = StateStep::Kind::kRotate}},
    };
    const AdmissionOutcome step3_out = coordinator.Admit(coordinator.Prober().ProbePrefix({}), step3_demands,
                                                         RequestProgress{}, {}, std::nullopt, std::nullopt, {}, {});
    const auto* step3 = std::get_if<AdmissionResult>(&step3_out);
    ASSERT_NE(step3, nullptr);
    EXPECT_TRUE(host_pool.IsOccupied(dst_loc));
    EXPECT_EQ(table_c[0].Blocks()[0]->Location(), dst_loc);
    EXPECT_GT(table_c[0].Blocks()[0]->Generation(), compacted_gen);

    ExecutionPlan plan;
    RecordAdmittedPages(plan, host_copies, group_names, coordinator.Store(), step2_demands, *step2);
    RecordAdmittedPages(plan, host_copies, group_names, coordinator.Store(), step3_demands, *step3);
    EXPECT_FALSE(host_copies.AnyLiveCopies());
    // Release the unused copy-in block so one Host slot is free for the follow-up copy.
    step2->copy_in_blocks.clear();
    // Follow-up copy reading the newly reused block must NOT compose through the dead earlier copy.
    CacheBlockRef fresh = host_pool.AcquireBlock(0);
    ASSERT_TRUE(fresh);
    const std::int32_t fresh_page = host_pool.ResolveCacheBlockId(0, fresh->Location());
    EXPECT_TRUE(host_copies.RecordCopy(0, p_dst, fresh_page, table_c[0].Blocks()[0]->Generation(), fresh));
    EXPECT_TRUE(host_copies.Flush(plan, group_names));
    EXPECT_EQ(plan.pages_to_copy["host_full"],
              (std::vector<std::pair<std::int32_t, std::int32_t>>{{p_dst, fresh_page}}));
    coordinator.Free(table_a);
    coordinator.Free(table_b);
    coordinator.Free(table_c);
}

TEST(UnifiedHostPoolTest, RestoreCompactsSparseHostParentsAndPreservesDedicatedPreferredParent) {
    // Part A: End-to-end Scheduler::scheduleRestore triggers HostCompact on sparse host_b parents.
    {
        Scheduler s3{MakeFusedHostConfig({
            .prefix_granularity = 8,
            .device_total_pages = 8,
            .host_total_pages = 8,
            .force_retraction_interval = 4,
            .cache_groups = {HostGroupCfg("host_a", 4, 15), HostGroupCfg("host_b", 8, 29), StateGroupCfg("state", 8)},
            .host_group_packing = {2, 4, 1},
        })};

        s3.SubmitRequests({Req("r_ret", MakeTokens(7, 10))});
        (void)RunStep(s3, DefaultPlanOptions(), {}, 1);
        s3.SubmitRequests({Req("r_s1", MakeTokens(5, 200)), Req("r_s2", MakeTokens(5, 400))});
        (void)RunStep(s3, DefaultPlanOptions(), {}, 2);
        (void)RunStep(s3, DefaultPlanOptions(), {}, 3);
        CompleteBatchForTest(s3, StepExpectSnapshot(s3, DefaultPlanOptions(), "r_ret"), {}, 4);
        ASSERT_EQ(s3.HostPoolFreeBlocks(), 0);

        ExecutionPlan p5 = s3.NextExecutionPlan(DefaultPlanOptions());
        EXPECT_FALSE(p5.pages_to_copy["host_b"].empty());
        const auto* rest = FindRestore(p5);
        EXPECT_TRUE(rest != nullptr && !rest->op_ids.empty());
        EXPECT_TRUE(SchedulerInvariantViolations(s3).empty());
    }

    // Part B: HostCompactor preserves dedicated parent affinity after vacating SWA blocks into parent 1.
    {
        const std::vector<CacheGroupSpec> swa_specs{
            CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                           .sliding_window = 6,
                           .cache_blocks_per_lcm_block = 1,
                           .block_granularity = 2,
                           .primary_tier = CacheTier::kHost},
        };
        BlockPool device_pool{4, {1}}, host_pool{4, {4}};
        CacheCoordinator coordinator =
            MakeTestCoordinator(swa_specs, 2, device_pool, &host_pool, false, false, &host_pool);
        coordinator.SetHostAffinityThresholdPages(1);

        std::vector<BlockTable> t(1);
        std::vector<std::vector<CacheBlockRef>> ci(1);
        ASSERT_TRUE(AdmitForTest(coordinator, t, /*num_tokens=*/10).has_value());
        coordinator.ReclaimExpired(t, /*num_computed_tokens=*/10);
        ASSERT_EQ(host_pool.OccupiedCount(1), 2);
        ASSERT_EQ(host_pool.OccupiedCount(2), 1);

        std::vector<HostCompactor::Target> targets{MakeCompactTarget(1, t, ci)};
        const auto res = HostCompactor{coordinator}.CompactParents(targets, /*parents_needed=*/1);
        ASSERT_EQ(res.parents_freed, 1);
        EXPECT_FALSE(host_pool.BoundGroup(2).has_value());
        // Next block allocated for t stays on retained dedicated parent 1.
        ASSERT_TRUE(AdmitForTest(coordinator, t, /*num_tokens=*/2).has_value());
        EXPECT_EQ(t[0].Blocks().back()->Location().lcm_block_id, 1);
        coordinator.Free(t);
    }
}

TEST(UnifiedHostPoolTest, BoundaryTreeDeadBranchCascadeCleanupOnHostPrimaryEvictionWithoutWriteBack) {
    const std::vector<CacheGroupSpec> specs{
        HostFullSpec(2),
        CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                       .sliding_window = 6,
                       .cache_blocks_per_lcm_block = 1,
                       .block_granularity = 2,
                       .primary_tier = CacheTier::kDevice},
    };
    BlockPool device_pool{8, {1, 1}}, host_pool{4, {2, 1}};
    CacheCoordinator coordinator = MakeTestCoordinator(specs, 2, device_pool, &host_pool, false, false, &host_pool);

    std::vector<BlockTable> tables(specs.size());
    const auto a1 = AdmitForTest(coordinator, tables, /*num_tokens=*/2);
    ASSERT_TRUE(a1.has_value());
    CacheBlockRef spacer = host_pool.AcquireBlock(0);
    ASSERT_TRUE(spacer);
    const std::vector<std::string> p0_hashes{"p0"};
    const std::vector<std::string> p012_hashes{"p0", "p1", "p2"};
    RequestProgress p0_prog{
        .completed_pages =
            CompletedPages{
                .prefix_hashes = p0_hashes, .first_new_prefix_page = 0, .boundary_kind = CacheBoundaryKind::kChunk},
        .num_computed_tokens = 2,
    };
    std::vector<GroupDemand> grow_demands{
        GroupDemand{.table = &tables[0], .extent = DenseGrowth{.num_tokens = 4}},
        GroupDemand{.table = &tables[1], .extent = DenseGrowth{.num_tokens = 4}},
    };
    ASSERT_TRUE(std::holds_alternative<AdmissionResult>(coordinator.Admit(
        coordinator.Prober().ProbePrefix({}), grow_demands, p0_prog, {}, std::nullopt, a1->access_epoch, {}, {})));
    CacheCompletedBlocksForTest(coordinator, tables, p012_hashes, a1->access_epoch, 1, 6, CacheBoundaryKind::kEndpoint,
                                false, false);
    const CacheBlockLocation p0_loc = tables[0].Blocks()[0]->Location();
    ASSERT_EQ(p0_loc.lcm_block_id, 1);
    ASSERT_EQ(tables[0].Blocks()[1]->Location().lcm_block_id, 2);
    ASSERT_EQ(tables[0].Blocks()[2]->Location().lcm_block_id, 2);
    coordinator.Free(tables);
    spacer.reset();

    ASSERT_EQ(coordinator.Store().Boundaries().Size(), 3u);
    ASSERT_EQ(host_pool.OccupiedCount(1), 1);
    ASSERT_EQ(host_pool.OccupiedCount(2), 2);
    ASSERT_EQ(device_pool.NumOccupiedBlocks(), 3);

    ASSERT_TRUE(coordinator.Evictor().EvictHostCachedBlock(0, p0_loc, &CacheEvictor::HostEvictionStats::lru));
    EXPECT_FALSE(host_pool.BoundGroup(1).has_value());
    coordinator.CollectDeadEntries();

    EXPECT_EQ(coordinator.Store().Boundaries().Size(), 0u);
    EXPECT_FALSE(coordinator.Store().Boundaries().HasDeadOrGapNodes());
    EXPECT_EQ(host_pool.NumOccupiedBlocks(), 0);
    EXPECT_EQ(host_pool.NumEmptyLcmBlocks(), 4);
    EXPECT_EQ(device_pool.NumOccupiedBlocks(), 0);
    EXPECT_EQ(coordinator.Evictor().HostEvictions().dead_entry.blocks, 2u);
    EXPECT_GE(coordinator.DeviceEvictions().dead_entry_collection.blocks, 2u);
}

TEST(UnifiedHostPoolTest, ForcedRetractionExcludesArmedVictimFromHostCompact) {
    Scheduler scheduler{MakeFusedHostConfig({
        .device_total_pages = 5,
        .host_total_pages = 5,
        .force_retraction_interval = 3,
        .cache_groups = {HostGroupCfg("host_full", 4, 17), StateGroupCfg("state", 5)},
        .host_group_packing = {4, 1},
    })};

    scheduler.SubmitRequests(
        {Req("r_armed", {10}, 10), Req("r_p1", {20}, 10), Req("r_p2", {30}, 10), Req("r_p3", {40}, 10)});
    ExecutionPlan p1 = scheduler.NextExecutionPlan(DefaultPlanOptions());
    const ForwardBatch* fb = FindForwardBatch(p1);
    ASSERT_NE(fb, nullptr);
    ASSERT_EQ(fb->request_ids.size(), 4u);
    const std::int32_t armed_slot = fb->request_pool_indices[0];
    CompleteBatchForTest(scheduler, p1, {}, 1);
    CompleteBatchForTest(scheduler, scheduler.NextExecutionPlan(DefaultPlanOptions()), {}, 2);
    ASSERT_EQ(scheduler.HostPoolFreeBlocks(), 0);

    ExecutionPlan p3 = scheduler.NextExecutionPlan(DefaultPlanOptions());
    EXPECT_EQ(scheduler.RetractedSize(), 1u);
    EXPECT_FALSE(p3.pages_to_copy["host_full"].empty());
    EXPECT_EQ(std::ranges::find(p3.host_compacted_request_slots, armed_slot), p3.host_compacted_request_slots.end());
    EXPECT_TRUE(SchedulerInvariantViolations(scheduler).empty());
}

TEST(UnifiedHostPoolTest, ShadowOccupancyAndAcquireHostBlocksRespectReserveDeficit) {
    const std::vector<CacheGroupSpec> specs{DeviceFullSpec(2), StateSpec()};
    BlockPool device_pool{8, {1, 1}}, host_pool{3, {1, 1}};
    host_pool.SetRetractionParentReserve(1);
    CacheCoordinator coordinator = MakeTestCoordinator(specs, 2, device_pool, &host_pool, /*write_back=*/false,
                                                       /*host_l2=*/true, /*snapshot_pool=*/&host_pool, nullptr,
                                                       /*stream_to_host=*/true);

    CacheBlockRef retract_pin = host_pool.AcquireBlock(1, /*allow_reserved_parents=*/true);
    ASSERT_TRUE(retract_pin);
    for (int i = 0; i < 2; ++i) {
        StoreHostL2(coordinator, host_pool, 0, "k" + std::to_string(i), static_cast<std::uint64_t>(i) + 1,
                    /*allow_reserved=*/true);
    }
    ASSERT_EQ(host_pool.NumEmptyLcmBlocks(), 0);
    ASSERT_EQ(host_pool.NumEffectiveEmptyLcmBlocks(), 0);

    const std::array<std::uint32_t, 1> groups{1};
    const std::array<std::int32_t, 1> buckets{0};
    auto batch = coordinator.Host().AcquireHostBlocks(groups, buckets);
    EXPECT_EQ(batch.stats.allocated, 1u);
    ASSERT_EQ(batch.blocks.size(), 1u);
    EXPECT_TRUE(static_cast<bool>(batch.blocks[0]));
    EXPECT_EQ(host_pool.NumEmptyLcmBlocks(), 1);
    EXPECT_EQ(host_pool.NumEffectiveEmptyLcmBlocks(), 0);

    auto batch2 = coordinator.Host().AcquireHostBlocks(groups, buckets);
    EXPECT_EQ(batch2.stats.allocated, 0u);
    EXPECT_EQ(host_pool.NumEmptyLcmBlocks(), 1);
}

TEST(UnifiedHostPoolTest, HostCompactBailsOutWithoutMutationWhenPackedParentsAreFull) {
    CacheGroupSpec host_spec = HostFullSpec(2);
    host_spec.cache_blocks_per_lcm_block = 4;
    host_spec.shard_count = 2;
    const std::vector<CacheGroupSpec> specs{host_spec};

    // Part 1: Every packed Host parent is completely full -> 0 copies, no mutations.
    {
        constexpr std::int32_t kNumParents = 8;
        BlockPool device_pool{4, {4}}, host_pool{kNumParents, {4}};
        CacheCoordinator coordinator = MakeTestCoordinator(specs, 2, device_pool, &host_pool);
        std::vector<std::vector<BlockTable>> tables(kNumParents);
        std::vector<std::vector<std::vector<CacheBlockRef>>> copy_ins(kNumParents);
        std::vector<std::vector<std::int32_t>> expected_pages;
        std::vector<HostCompactor::Target> targets;
        for (std::int32_t i = 0; i < kNumParents; ++i) {
            auto idx = static_cast<std::size_t>(i);
            tables[idx].resize(1);
            copy_ins[idx].resize(1);
            ASSERT_TRUE(AdmitForTest(coordinator, tables[idx], /*num_tokens=*/8).has_value());
            expected_pages.push_back(coordinator.Allocator(0).BlockTablePageIds(tables[idx][0]));
            targets.push_back(MakeCompactTarget(i + 1, tables[idx], copy_ins[idx]));
        }
        const auto compacted = HostCompactor{coordinator}.CompactParents(targets, /*parents_needed=*/4);
        EXPECT_EQ(compacted.parents_freed, 0);
        EXPECT_TRUE(compacted.copies[0].empty());
        for (std::int32_t i = 0; i < kNumParents; ++i) {
            auto idx = static_cast<std::size_t>(i);
            EXPECT_EQ(coordinator.Allocator(0).BlockTablePageIds(tables[idx][0]), expected_pages[idx]);
            coordinator.Free(tables[idx]);
        }
    }

    // Part 2: Holes only in bucket 0 while candidate needs bucket 1 -> skipped cleanly.
    {
        BlockPool device_pool{4, {4}}, host_pool{2, {4}};
        CacheCoordinator coordinator = MakeTestCoordinator(specs, 2, device_pool, &host_pool);
        auto p1_hold = host_pool.AcquireBlocksInBuckets(0, std::array<std::int32_t, 4>{0, 1, 0, 1});
        p1_hold[0].reset();
        std::vector<BlockTable> victim(1);
        std::vector<std::vector<CacheBlockRef>> ci(1);
        CacheBlockRef filler = host_pool.AcquireBlockAt(0, CacheBlockLocation{.lcm_block_id = 1, .slot_index = 0});
        ASSERT_TRUE(AdmitForTest(coordinator, victim, /*num_tokens=*/4).has_value());
        filler.reset();
        const auto pages_before = coordinator.Allocator(0).BlockTablePageIds(victim[0]);
        std::vector<HostCompactor::Target> targets{MakeCompactTarget(1, victim, ci)};
        const auto compacted = HostCompactor{coordinator}.CompactParents(targets, /*parents_needed=*/1);
        EXPECT_EQ(compacted.parents_freed, 0);
        EXPECT_TRUE(compacted.copies[0].empty());
        EXPECT_EQ(coordinator.Allocator(0).BlockTablePageIds(victim[0]), pages_before);
        coordinator.Free(victim);
    }
}

TEST(UnifiedHostPoolTest, HostAffinityEstimateDoesNotDoubleCountPairedCopyInTargets) {
    // Part 1: Current group i sees spare_empty_parents == 1 and opens dedicated parent 2.
    {
        const std::vector<CacheGroupSpec> specs{HostFullSpec(4), StateSpec()};
        BlockPool device_pool{4, {1, 1}}, host_pool{2, {4, 1}};
        CacheCoordinator coordinator = MakeTestCoordinator(specs, 8, device_pool, &host_pool);
        coordinator.SetHostAffinityThresholdPages(2);

        std::vector<BlockTable> tables(specs.size());
        std::vector<GroupDemand> demands{
            GroupDemand{.table = &tables[0], .extent = DenseGrowth{.num_tokens = 12}},
            GroupDemand{.table = &tables[1], .extent = StateStep{.kind = StateStep::Kind::kRotate}},
        };
        ASSERT_TRUE(std::holds_alternative<AdmissionResult>(
            coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, RequestProgress{}, {},
                              CopyInPoint{.tokens = 12}, std::nullopt, {}, {})));
        EXPECT_EQ(tables[0].Blocks()[0]->Location().lcm_block_id, 2);
        EXPECT_EQ(tables[0].Blocks()[1]->Location().lcm_block_id, 2);
        EXPECT_EQ(tables[0].Blocks()[2]->Location().lcm_block_id, 1);
        coordinator.Free(tables);
    }

    // Part 2: Later group j > i leaves spare_empty_parents == 1 so group 0 opens dedicated parent 3.
    {
        const std::vector<CacheGroupSpec> specs{HostFullSpec(4), HostFullSpec(4), StateSpec()};
        BlockPool device_pool{4, {1, 1, 1}}, host_pool{3, {6, 6, 1}};
        CacheCoordinator coordinator = MakeTestCoordinator(specs, 8, device_pool, &host_pool);
        coordinator.SetHostAffinityThresholdPages(2);
        auto g0_fill = host_pool.AcquireBlocks(0, 2);
        auto g1_fill = host_pool.AcquireBlocks(1, 2);

        std::vector<BlockTable> tables(specs.size());
        std::vector<GroupDemand> demands{
            GroupDemand{.table = &tables[0], .extent = DenseGrowth{.num_tokens = 12}},
            GroupDemand{.table = &tables[1], .extent = DenseGrowth{.num_tokens = 12}},
            GroupDemand{.table = &tables[2], .extent = StateStep{.kind = StateStep::Kind::kRotate}},
        };
        ASSERT_TRUE(std::holds_alternative<AdmissionResult>(
            coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, RequestProgress{}, {},
                              CopyInPoint{.tokens = 12}, std::nullopt, {}, {})));
        EXPECT_EQ(tables[0].Blocks()[0]->Location().lcm_block_id, 3);
        EXPECT_EQ(tables[0].Blocks()[1]->Location().lcm_block_id, 3);
        coordinator.Free(tables);
    }
}

TEST(UnifiedHostPoolTest, NewPromptOnHostShortfallDoesNotAbortSecondLandedRetractedRequest) {
    Scheduler scheduler{MakeFusedHostConfig({
        .device_total_pages = 5,
        .host_total_pages = 6,  // 5 Host parents (packing=1): A uses 2, B uses 2, 1 free
        .max_retracted_requests = 4,
        .host_affinity_threshold_pages = std::nullopt,
        .force_retraction_interval = 1,
        .cache_groups = {HostGroupCfg("host_full", 4, 6), StateGroupCfg("state", 5)},
        .host_group_packing = {1, 1},
    })};

    // Submit A and B (each 2 tokens, max_new=5 -> 2 Host pages each, leaving 1 free).
    scheduler.SubmitRequests({Req("req_a", {1, 2}, 5), Req("req_b", {101, 102}, 5)});
    ExecutionPlan p1 = scheduler.NextExecutionPlan(DefaultPlanOptions());
    ASSERT_NE(FindForwardBatch(p1), nullptr);
    ASSERT_EQ(FindForwardBatch(p1)->request_ids.size(), 2u);
    CompleteBatchForTest(scheduler, p1, {}, 10);
    EXPECT_TRUE(SchedulerInvariantViolations(scheduler).empty());

    // Round 2: first decode step moves both requests from PrefillDone to Decoding.
    ExecutionPlan p2 = scheduler.NextExecutionPlan(DecodePlanOptions());
    ASSERT_NE(FindForwardBatch(p2), nullptr);
    ASSERT_EQ(FindForwardBatch(p2)->request_ids.size(), 2u);
    CompleteBatchForTest(scheduler, p2, {}, 11);
    EXPECT_TRUE(SchedulerInvariantViolations(scheduler).empty());

    // Round 3: force-retract first victim (do not ACK snapshot yet) while the other decodes.
    ExecutionPlan p3 = scheduler.NextExecutionPlan(DecodePlanOptions());
    const SnapshotStoreBatch* snap_1 = FindSnapshotStore(p3);
    ASSERT_NE(snap_1, nullptr);
    ASSERT_EQ(snap_1->op_ids.size(), 1u);
    const std::string first_retracted = snap_1->request_ids[0];
    const std::uint32_t snap_1_id = snap_1->op_ids[0];
    CompleteBatchForTest(scheduler, p3, {}, 12);
    EXPECT_TRUE(SchedulerInvariantViolations(scheduler).empty());

    // Round 4: first snapshot is still in flight, so the second resident is force-retracted.
    ExecutionPlan p4_snap = scheduler.NextExecutionPlan(DecodePlanOptions());
    const SnapshotStoreBatch* snap_2 = FindSnapshotStore(p4_snap);
    ASSERT_NE(snap_2, nullptr);
    ASSERT_EQ(snap_2->op_ids.size(), 1u);
    const std::string second_retracted = snap_2->request_ids[0];
    ASSERT_NE(second_retracted, first_retracted);
    const std::uint32_t snap_2_id = snap_2->op_ids[0];
    EXPECT_TRUE(SchedulerInvariantViolations(scheduler).empty());

    // Land BOTH retraction snapshots: both retracted requests retain their Host
    // pages in place, leaving fewer free Host pages than newcomer req_c needs.
    scheduler.Advance(
        ExecutionEvent{}.With(cache::SnapshotDone{.op_id = snap_1_id}).With(cache::SnapshotDone{.op_id = snap_2_id}));
    ASSERT_EQ(scheduler.RetractedSize(), 2u);
    const std::int32_t free_host = scheduler.HostPoolFreeBlocks();
    ASSERT_GE(free_host, 0);

    // Submit newcomer req_c needing (free_host + 2) Host pages (hits Host shortfall!).
    // Round 5 restores one retracted request (returning new_prompts_sealed=false)
    // while the other remains landed Retracted. req_c's Host shortfall MUST NOT
    // abort the second landed Retracted request.
    scheduler.SubmitRequests({Req("req_c", MakeTokens(free_host * 4 + 7, 201), 2)});
    ExecutionPlan p5_rest = scheduler.NextExecutionPlan(DefaultPlanOptions());
    EXPECT_TRUE(p5_rest.aborts.empty());
    const SnapshotRestoreBatch* rest_1 = FindRestore(p5_rest);
    ASSERT_NE(rest_1, nullptr);
    ASSERT_EQ(rest_1->op_ids.size(), 1u);
    const std::string restored_first = rest_1->request_ids[0];
    ASSERT_TRUE(restored_first == first_retracted || restored_first == second_retracted);
    const std::string remaining_retracted = (restored_first == first_retracted) ? second_retracted : first_retracted;
    EXPECT_EQ(scheduler.RetractedSize(), 2u);  // 1 Restoring + 1 landed Retracted
    EXPECT_TRUE(SchedulerInvariantViolations(scheduler).empty());

    // Land the first restore, finish it, and verify the second retracted request
    // restores and both it and req_c complete cleanly with zero aborts.
    scheduler.Advance(ExecutionEvent{}.With(cache::RestoreDone{.op_id = rest_1->op_ids[0]}));
    EXPECT_EQ(scheduler.RetractedSize(), 1u);
    EXPECT_TRUE(SchedulerInvariantViolations(scheduler).empty());

    bool saw_second_restore = false;
    bool saw_first_finish = false;
    bool saw_second_finish = false;
    bool saw_c_finish = false;
    for (int step = 0; step < 16 && !(saw_first_finish && saw_second_finish && saw_c_finish); ++step) {
        ExecutionPlan p = scheduler.NextExecutionPlan(DefaultPlanOptions());
        EXPECT_TRUE(p.aborts.empty());
        EXPECT_TRUE(SchedulerInvariantViolations(scheduler).empty());
        if (const SnapshotRestoreBatch* rs = FindRestore(p)) {
            ASSERT_EQ(rs->op_ids.size(), 1u);
            EXPECT_EQ(rs->request_ids[0], remaining_retracted);
            saw_second_restore = true;
            scheduler.Advance(ExecutionEvent{}.With(cache::RestoreDone{.op_id = rs->op_ids[0]}));
            EXPECT_TRUE(SchedulerInvariantViolations(scheduler).empty());
        }
        if (const ForwardBatch* fb = FindForwardBatch(p)) {
            std::vector<std::string> finishes;
            finishes.reserve(fb->request_ids.size());
            for (const std::string& rid : fb->request_ids) {
                finishes.push_back(rid);
                if (rid == restored_first) saw_first_finish = true;
                if (rid == remaining_retracted) saw_second_finish = true;
                if (rid == "req_c") saw_c_finish = true;
            }
            CompleteBatchForTest(scheduler, p, finishes, 20 + step);
        }
        EXPECT_TRUE(SchedulerInvariantViolations(scheduler).empty());
    }
    EXPECT_TRUE(saw_second_restore);
    EXPECT_TRUE(saw_first_finish);
    EXPECT_TRUE(saw_second_finish);
    EXPECT_TRUE(saw_c_finish);
    EXPECT_TRUE(scheduler.ClearCache());
    EXPECT_TRUE(ClearedCacheViolations(scheduler).empty());
}

TEST(UnifiedHostPoolTest, SeededMultiStepWorkloadPreservesSchedulerInvariantsOracle) {
    for (const auto policy :
         {SchedulerConfig::HostWritePolicy::kWriteBack, SchedulerConfig::HostWritePolicy::kWriteThrough}) {
        SchedulerConfig cfg;
        cfg.role = Role::kFused;
        cfg.prefix_granularity = 4;
        cfg.max_scheduled_tokens = 64;
        cfg.max_batch_size = 4;
        cfg.max_resident_requests = 4;
        cfg.enable_mixed_prefill_decode = true;
        cfg.device_allocator.total_pages = 9;
        cfg.host_allocator.total_pages = 17;
        cfg.snapshot_allocator.total_pages = 1;
        cfg.max_retracted_requests = 4;
        cfg.retraction_parent_reserve = 2;
        cfg.async_retract_device_headroom_parents = 4;
        cfg.host_affinity_threshold_pages = 2;
        cfg.disable_l2_cache = false;
        cfg.disable_prefix_cache = false;
        cfg.host_write_policy = policy;
        if (policy == SchedulerConfig::HostWritePolicy::kWriteThrough) {
            cfg.host_store_hold_max_plans = 0;
            cfg.host_store_hold_max_blocks = 0;
        }
        cfg.cache_groups = {
            HostGroupCfg("dsa_host", 4, 65),
            DeviceFullGroupCfg("mla_device", 4, 17, /*packing=*/2),
            StateGroupCfg("kda_state", 9),
        };
        cfg.host_group_packing = {4, 2, 1};
        Scheduler scheduler{cfg};

        std::mt19937 rng{policy == SchedulerConfig::HostWritePolicy::kWriteBack ? 20261226u : 20261227u};
        const std::array<std::vector<std::int32_t>, 4> shared_prefixes{{
            {10, 11, 12, 13, 14, 15, 16, 17},
            {20, 21, 22, 23, 24, 25, 26, 27},
            {30, 31, 32, 33, 34, 35, 36, 37},
            {40, 41, 42, 43, 44, 45, 46, 47},
        }};

        const auto find_load_back = [](const ExecutionPlan& p) -> const LoadBackBatch* {
            for (const auto& op : p.Operations()) {
                if (const auto* cache_op = std::get_if<CacheOperation>(&op)) {
                    if (const auto* lb = std::get_if<LoadBackBatch>(cache_op)) {
                        return lb;
                    }
                }
            }
            return nullptr;
        };

        std::vector<std::uint32_t> pending_wb;
        std::vector<std::uint32_t> pending_lb;
        std::vector<std::uint32_t> pending_snap;
        std::vector<std::uint32_t> pending_restore;
        std::vector<std::uint32_t> pending_fences;
        std::map<std::string, int> remaining_steps;
        int next_req_id = 0;
        int next_tok = 1000;

        int saw_snapshot = 0;
        int saw_pinned_snapshot = 0;
        int saw_restore = 0;
        int saw_write_back = 0;

        const auto assert_oracle = [&](int step, const char* phase) {
            const auto violations = SchedulerInvariantViolations(scheduler);
            ASSERT_TRUE(violations.empty()) << "step=" << step << " phase=" << phase << " first=" << violations.front();
        };
        const auto ack_pending = [&](bool drain_all, int step, const char* phase) {
            ExecutionEvent ack;
            bool any_ack = false;
            auto drain = [&](std::vector<std::uint32_t>& ids, auto make_event) {
                std::size_t keep = 0;
                for (std::uint32_t id : ids) {
                    if (drain_all || rng() % 3 != 0) {
                        ack.With(make_event(id));
                        any_ack = true;
                    } else {
                        ids[keep++] = id;
                    }
                }
                ids.resize(keep);
            };
            drain(pending_wb, [](std::uint32_t id) { return cache::WriteBackDone{.op_id = id}; });
            drain(pending_lb, [](std::uint32_t id) { return cache::LoadBackDone{.op_id = id}; });
            drain(pending_snap, [](std::uint32_t id) { return cache::SnapshotDone{.op_id = id}; });
            drain(pending_restore, [](std::uint32_t id) { return cache::RestoreDone{.op_id = id}; });
            drain(pending_fences, [](std::uint32_t id) { return cache::StateCommitDone{.op_id = id}; });
            if (any_ack) {
                scheduler.Advance(std::move(ack));
                assert_oracle(step, phase);
            }
        };
        const auto collect_plan_ops = [&](const ExecutionPlan& p, bool count_stats) {
            if (const WriteBackBatch* wb = FindWriteBackInPlan(p)) {
                if (count_stats) saw_write_back += static_cast<int>(wb->op_ids.size());
                pending_wb.insert(pending_wb.end(), wb->op_ids.begin(), wb->op_ids.end());
            }
            if (const LoadBackBatch* lb = find_load_back(p)) {
                pending_lb.insert(pending_lb.end(), lb->op_ids.begin(), lb->op_ids.end());
            }
            if (const SnapshotStoreBatch* sn = FindSnapshotStore(p)) {
                for (std::size_t i = 0; i < sn->op_ids.size(); ++i) {
                    if (count_stats) {
                        ++saw_snapshot;
                        if (sn->source_pinned[i]) ++saw_pinned_snapshot;
                    }
                    pending_snap.push_back(sn->op_ids[i]);
                }
            }
            if (const SnapshotRestoreBatch* rs = FindRestore(p)) {
                if (count_stats) saw_restore += static_cast<int>(rs->op_ids.size());
                pending_restore.insert(pending_restore.end(), rs->op_ids.begin(), rs->op_ids.end());
            }
            if (p.state_commit_fence.has_value()) {
                pending_fences.push_back(*p.state_commit_fence);
            }
        };

        for (int step = 0; step < 120; ++step) {
            // Submit new requests during the first 80 steps.
            if (step < 80 && remaining_steps.size() < 6 && (step < 4 || rng() % 2 == 0)) {
                const std::string rid = "r" + std::to_string(next_req_id++);
                std::vector<std::int32_t> tokens;
                const bool use_shared = (rng() % 3 != 0);
                const std::size_t suffix_len = 8 + (rng() % 13);
                tokens.reserve((use_shared ? 8u : 0u) + suffix_len);
                if (use_shared) {
                    const auto& pfx = shared_prefixes[rng() % shared_prefixes.size()];
                    tokens.insert(tokens.end(), pfx.begin(), pfx.end());
                }
                for (std::size_t k = 0; k < suffix_len; ++k) tokens.push_back(next_tok++);
                remaining_steps[rid] = 4 + static_cast<int>(rng() % 6);
                // Keep max_new_tokens unset (finished by forward::Finish) so
                // admission reserve does not cover the entire generation and
                // proactive async retraction can select live residents.
                scheduler.SubmitRequests({Req(rid, std::move(tokens))});
                assert_oracle(step, "submit");
            }

            ack_pending(/*drain_all=*/step >= 80, step, "ack");

            ExecutionPlan plan = scheduler.NextExecutionPlan(DefaultPlanOptions());
            assert_oracle(step, "plan");
            for (const auto& abort : plan.aborts) remaining_steps.erase(abort.request_id);
            collect_plan_ops(plan, /*count_stats=*/true);

            if (const ForwardBatch* fb = FindForwardBatch(plan)) {
                ExecutionEvent fwd;
                for (std::size_t idx = 0; idx < fb->request_ids.size(); ++idx) {
                    const std::string& rid = fb->request_ids[idx];
                    const bool is_extend = idx < fb->extend_prefix_lens.size();
                    const bool intermediate =
                        is_extend && fb->input_lengths[idx] + fb->extend_prefix_lens[idx] < fb->prefill_lengths[idx];
                    if (intermediate) {
                        fwd.With(forward::ExtendResult{.request_id = rid, .tokens = {}});
                    } else {
                        fwd.With(forward::ExtendResult{.request_id = rid, .tokens = {next_tok++}});
                        auto it = remaining_steps.find(rid);
                        if (it != remaining_steps.end() && --it->second <= 0) {
                            fwd.With(forward::Finish{.request_id = rid});
                            remaining_steps.erase(it);
                        }
                    }
                }
                scheduler.Advance(std::move(fwd));
                assert_oracle(step, "forward");
            }

            // Occasionally issue a client abort on a still-live request.
            if (step < 80 && !remaining_steps.empty() && rng() % 11 == 0) {
                const std::string abort_rid = remaining_steps.begin()->first;
                scheduler.Advance(ExecutionEvent{}.With(forward::Abort{.request_id = abort_rid}));
                remaining_steps.erase(abort_rid);
                assert_oracle(step, "client_abort");
            }

            if (step >= 80 && remaining_steps.empty() && pending_wb.empty() && pending_lb.empty() &&
                pending_snap.empty() && pending_restore.empty() && pending_fences.empty() &&
                scheduler.RetractedSize() == 0 && scheduler.WaitingSize() == 0) {
                break;
            }
        }

        // Drain any remaining pending cache ops and verify clean clear.
        for (int drain = 0; drain < 32; ++drain) {
            ack_pending(/*drain_all=*/true, 1000 + drain, "drain_ack");
            if (!remaining_steps.empty()) {
                ExecutionEvent abort_all;
                for (const auto& [rid, _] : remaining_steps) {
                    abort_all.With(forward::Abort{.request_id = rid});
                }
                remaining_steps.clear();
                scheduler.Advance(std::move(abort_all));
                assert_oracle(1000 + drain, "drain_abort");
            }
            ExecutionPlan p = scheduler.NextExecutionPlan(DefaultPlanOptions());
            assert_oracle(1000 + drain, "drain_plan");
            collect_plan_ops(p, /*count_stats=*/false);
            if (const ForwardBatch* fb = FindForwardBatch(p)) {
                CompleteBatchForTest(scheduler, p, fb->request_ids, 2000 + drain);
                assert_oracle(1000 + drain, "drain_fwd");
            }
            if (pending_wb.empty() && pending_lb.empty() && pending_snap.empty() && pending_restore.empty() &&
                pending_fences.empty() && scheduler.RetractedSize() == 0 && scheduler.WaitingSize() == 0 &&
                scheduler.ActiveLcmBlocks() == 0 && scheduler.HostPoolActiveBlocks() == 0) {
                break;
            }
        }

        EXPECT_GT(saw_write_back, 0);
        EXPECT_GT(saw_snapshot, 0);
        EXPECT_GT(saw_pinned_snapshot, 0);
        EXPECT_GT(saw_restore, 0);
        EXPECT_TRUE(scheduler.ClearCache());
        EXPECT_TRUE(ClearedCacheViolations(scheduler).empty());
    }
}

TEST(UnifiedHostPoolTest, RejectsShardedHostPrimaryGroupConfig) {
    CacheGroupConfig sharded_host = HostGroupCfg("full_attention", /*grain=*/4, /*total_pages=*/9);
    sharded_host.cache_blocks_per_lcm_block = 2;
    sharded_host.shard_count = 2;

    try {
        sharded_host.ValidateCapacityInputs();
        FAIL() << "Expected ValidateCapacityInputs() to reject sharded Host-primary group";
    } catch (const std::invalid_argument& ex) {
        EXPECT_NE(std::string{ex.what()}.find("primary_tier=Host requires shard_count == 1"), std::string::npos)
            << ex.what();
    }
    EXPECT_THROW(sharded_host.Validate(), std::invalid_argument);

    SchedulerConfig cfg = UnifiedHostConfig(/*usable_host_parents=*/4, /*host_packing=*/2);
    cfg.cache_groups[0].cache_blocks_per_lcm_block = 2;
    cfg.cache_groups[0].shard_count = 2;
    EXPECT_THROW(cfg.Validate(), std::invalid_argument);
    EXPECT_THROW((void)Scheduler{cfg}, std::invalid_argument);
}

TEST(UnifiedHostPoolTest, ClearL1CacheClearsAllHostPrimaryEntriesWhenL2Disabled) {
    SchedulerConfig cfg;
    cfg.role = Role::kFused;
    cfg.prefix_granularity = 4;
    cfg.max_scheduled_tokens = 32;
    cfg.max_batch_size = 4;
    cfg.max_resident_requests = 4;
    cfg.device_allocator.total_pages = 5;
    cfg.host_allocator.total_pages = 9;
    cfg.snapshot_allocator.total_pages = 1;
    cfg.disable_l2_cache = true;
    cfg.disable_prefix_cache = false;
    cfg.cache_groups = {HostGroupCfg("full_attention", /*grain=*/4, /*total_pages=*/17)};
    cfg.host_group_packing = {2};
    Scheduler scheduler{cfg};

    const std::vector<std::int32_t> prompt{1, 2, 3, 4, 5, 6, 7, 8};
    scheduler.SubmitRequests({Req("req1", prompt, /*max_new=*/2)});

    // Prefill req1 and advance one token so its prompt pages are published and
    // remain pinned while req1 is still decoding.
    const ExecutionPlan prefill1 = scheduler.NextExecutionPlan(DefaultPlanOptions());
    const ForwardBatch* fb1 = FindForwardBatch(prefill1);
    ASSERT_NE(fb1, nullptr);
    ASSERT_EQ(fb1->extend_prefix_lens.size(), 1u);
    EXPECT_EQ(fb1->extend_prefix_lens[0], 0);
    CompleteBatchForTest(scheduler, prefill1, /*finish_ids=*/{}, /*token=*/42);

    const ExecutionPlan decode1 = scheduler.NextExecutionPlan(DefaultPlanOptions());
    ASSERT_NE(FindForwardBatch(decode1), nullptr);
    EXPECT_LT(scheduler.HostPoolFreeBlocks(), scheduler.HostPoolTotalBlocks());
    // Active request pins its published Host-primary blocks, so L1 clear must refuse.
    EXPECT_FALSE(scheduler.CanClearL1Cache());
    EXPECT_FALSE(scheduler.ClearL1Cache());

    // Finish req1 and release its active table references.
    CompleteBatchForTest(scheduler, decode1, /*finish_ids=*/{"req1"}, /*token=*/43);
    (void)scheduler.NextExecutionPlan(DefaultPlanOptions());
    EXPECT_EQ(scheduler.HostPoolActiveBlocks(), 0);
    EXPECT_LT(scheduler.HostPoolFreeBlocks(), scheduler.HostPoolTotalBlocks());

    // KV-only sleep with L2 disabled discards unified Host pages, so L1 clear
    // must flush Host-primary entries too.
    EXPECT_TRUE(scheduler.CanClearL1Cache());
    EXPECT_TRUE(scheduler.ClearL1Cache());
    EXPECT_EQ(scheduler.HostPoolFreeBlocks(), scheduler.HostPoolTotalBlocks());
    EXPECT_TRUE(ClearedCacheViolations(scheduler).empty());
    EXPECT_TRUE(SchedulerInvariantViolations(scheduler).empty());

    // After resume, repeating the exact same prompt must miss completely.
    scheduler.SubmitRequests({Req("req2", prompt, /*max_new=*/1)});
    const ExecutionPlan prefill2 = scheduler.NextExecutionPlan(DefaultPlanOptions());
    const ForwardBatch* fb2 = FindForwardBatch(prefill2);
    ASSERT_NE(fb2, nullptr);
    ASSERT_EQ(fb2->extend_prefix_lens.size(), 1u);
    EXPECT_EQ(fb2->extend_prefix_lens[0], 0);
    EXPECT_EQ(fb2->input_lengths[0], static_cast<std::int32_t>(prompt.size()));
    CompleteBatchForTest(scheduler, prefill2, /*finish_ids=*/{"req2"}, /*token=*/44);
    (void)scheduler.NextExecutionPlan(DefaultPlanOptions());
    EXPECT_TRUE(SchedulerInvariantViolations(scheduler).empty());
}

TEST(UnifiedHostPoolTest, ClearL1CacheClearsHybridDeviceAndHostPrimaryEntriesWhenL2Disabled) {
    SchedulerConfig cfg = UnifiedHostConfig(/*usable_host_parents=*/8, /*host_packing=*/4, /*disable_l2_cache=*/true);
    cfg.disable_prefix_cache = false;
    Scheduler scheduler{cfg};

    const std::vector<std::int32_t> prompt{10, 11, 12, 13, 14, 15, 16, 17};
    scheduler.SubmitRequests({Req("req1", prompt, /*max_new=*/2)});

    const ExecutionPlan prefill1 = scheduler.NextExecutionPlan(DefaultPlanOptions());
    const ForwardBatch* fb1 = FindForwardBatch(prefill1);
    ASSERT_NE(fb1, nullptr);
    EXPECT_EQ(fb1->extend_prefix_lens[0], 0);
    CompleteBatchForTest(scheduler, prefill1, /*finish_ids=*/{}, /*token=*/51);

    const ExecutionPlan decode1 = scheduler.NextExecutionPlan(DefaultPlanOptions());
    ASSERT_NE(FindForwardBatch(decode1), nullptr);
    EXPECT_FALSE(scheduler.CanClearL1Cache());
    EXPECT_FALSE(scheduler.ClearL1Cache());

    CompleteBatchForTest(scheduler, decode1, /*finish_ids=*/{"req1"}, /*token=*/52);
    (void)scheduler.NextExecutionPlan(DefaultPlanOptions());
    EXPECT_LT(scheduler.EmptyLcmBlocks(), scheduler.TotalLcmBlocks());
    EXPECT_LT(scheduler.HostPoolFreeBlocks(), scheduler.HostPoolTotalBlocks());

    EXPECT_TRUE(scheduler.CanClearL1Cache());
    EXPECT_TRUE(scheduler.ClearL1Cache());
    EXPECT_EQ(scheduler.EmptyLcmBlocks(), scheduler.TotalLcmBlocks());
    EXPECT_EQ(scheduler.HostPoolFreeBlocks(), scheduler.HostPoolTotalBlocks());
    EXPECT_TRUE(ClearedCacheViolations(scheduler).empty());
    EXPECT_TRUE(SchedulerInvariantViolations(scheduler).empty());

    // Repeating the prompt after sleep/resume must miss on both Device and Host-primary groups.
    scheduler.SubmitRequests({Req("req2", prompt, /*max_new=*/1)});
    const ExecutionPlan prefill2 = scheduler.NextExecutionPlan(DefaultPlanOptions());
    const ForwardBatch* fb2 = FindForwardBatch(prefill2);
    ASSERT_NE(fb2, nullptr);
    ASSERT_EQ(fb2->extend_prefix_lens.size(), 1u);
    EXPECT_EQ(fb2->extend_prefix_lens[0], 0);
    EXPECT_EQ(fb2->input_lengths[0], static_cast<std::int32_t>(prompt.size()));
    CompleteBatchForTest(scheduler, prefill2, /*finish_ids=*/{"req2"}, /*token=*/53);
    (void)scheduler.NextExecutionPlan(DefaultPlanOptions());
    EXPECT_TRUE(SchedulerInvariantViolations(scheduler).empty());
}

TEST(UnifiedHostPoolTest, ClearL1CachePreservesHostPrimaryAndHostL2WhenL2Enabled) {
    SchedulerConfig cfg = UnifiedHostConfig(/*usable_host_parents=*/8, /*host_packing=*/4, /*disable_l2_cache=*/false);
    cfg.disable_prefix_cache = false;
    cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
    cfg.host_store_hold_max_plans = 0;
    cfg.host_store_hold_max_blocks = 0;
    Scheduler scheduler{cfg};

    const std::vector<std::int32_t> prompt{20, 21, 22, 23, 24, 25, 26, 27};
    scheduler.SubmitRequests({Req("req1", prompt, /*max_new=*/1)});

    const ExecutionPlan prefill1 = scheduler.NextExecutionPlan(DefaultPlanOptions());
    const ForwardBatch* fb1 = FindForwardBatch(prefill1);
    ASSERT_NE(fb1, nullptr);
    EXPECT_EQ(fb1->extend_prefix_lens[0], 0);
    CompleteBatchForTest(scheduler, prefill1, /*finish_ids=*/{"req1"}, /*token=*/61);

    // Publish and drain write-through Host L2 stores.
    for (int step = 0; step < 4; ++step) {
        const ExecutionPlan p = scheduler.NextExecutionPlan(DefaultPlanOptions());
        AckWriteBacksInPlan(scheduler, p);
    }
    const CacheCoordinator& coord = SchedulerTestAccess::Coordinator(scheduler);
    const BlockPool* host_pool = coord.Store().HostPool();
    ASSERT_NE(host_pool, nullptr);
    EXPECT_GT(coord.GroupPrefixIndex(kHostGroup).NumEntries(*host_pool), 0);
    EXPECT_GT(coord.GroupPrefixIndex(kStateGroup).NumEntries(*host_pool), 0);
    EXPECT_GT(coord.GroupPrefixIndex(kDeviceFullGroup).NumEntries(*host_pool), 0);
    EXPECT_LT(scheduler.EmptyLcmBlocks(), scheduler.TotalLcmBlocks());

    // With Host L2 enabled, unified Host pages survive L1 sleep: ClearL1Cache
    // clears Device entries while preserving Host-primary and Host L2 entries.
    EXPECT_TRUE(scheduler.CanClearL1Cache());
    EXPECT_TRUE(scheduler.ClearL1Cache());
    EXPECT_EQ(scheduler.EmptyLcmBlocks(), scheduler.TotalLcmBlocks());
    EXPECT_GT(coord.GroupPrefixIndex(kHostGroup).NumEntries(*host_pool), 0);
    EXPECT_GT(coord.GroupPrefixIndex(kStateGroup).NumEntries(*host_pool), 0);
    EXPECT_GT(coord.GroupPrefixIndex(kDeviceFullGroup).NumEntries(*host_pool), 0);
    EXPECT_TRUE(SchedulerInvariantViolations(scheduler).empty());

    // Submitting an extension of the prompt hits the preserved Host-primary +
    // Host L2 prefix (including the State checkpoint at token 8).
    const std::vector<std::int32_t> extended_prompt{20, 21, 22, 23, 24, 25, 26, 27, 28, 29};
    scheduler.SubmitRequests({Req("req2", extended_prompt, /*max_new=*/1)});
    bool saw_extend = false;
    bool finished_req2 = false;
    std::int32_t hit_prefix_len = 0;
    const auto ack_cache_ops = [&](const ExecutionPlan& p) {
        AckWriteBacksInPlan(scheduler, p);
        ExecutionEvent ack;
        bool any_ack = false;
        for (const auto& op : p.Operations()) {
            if (const auto* cache_op = std::get_if<CacheOperation>(&op)) {
                if (const auto* lb = std::get_if<LoadBackBatch>(cache_op)) {
                    for (const std::uint32_t id : lb->op_ids) {
                        ack.With(cache::LoadBackDone{.op_id = id});
                        any_ack = true;
                    }
                }
            }
        }
        if (p.state_commit_fence.has_value()) {
            ack.With(cache::StateCommitDone{.op_id = *p.state_commit_fence});
            any_ack = true;
        }
        if (any_ack) {
            scheduler.Advance(std::move(ack));
        }
    };
    for (int step = 0; step < 8 && !finished_req2; ++step) {
        const ExecutionPlan p = scheduler.NextExecutionPlan(DefaultPlanOptions());
        ack_cache_ops(p);
        if (const ForwardBatch* fb2 = FindForwardBatch(p)) {
            if (!saw_extend) {
                saw_extend = true;
                ASSERT_EQ(fb2->extend_prefix_lens.size(), 1u);
                hit_prefix_len = fb2->extend_prefix_lens[0];
            }
            const bool intermediate = !fb2->extend_prefix_lens.empty() &&
                                      fb2->input_lengths[0] + fb2->extend_prefix_lens[0] < fb2->prefill_lengths[0];
            if (intermediate) {
                scheduler.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "req2", .tokens = {}}));
            } else {
                CompleteBatchForTest(scheduler, p, /*finish_ids=*/{"req2"}, /*token=*/62);
                finished_req2 = true;
            }
        }
    }
    EXPECT_TRUE(saw_extend);
    EXPECT_TRUE(finished_req2);
    EXPECT_EQ(hit_prefix_len, static_cast<std::int32_t>(prompt.size()));

    for (int step = 0; step < 4; ++step) {
        const ExecutionPlan p = scheduler.NextExecutionPlan(DefaultPlanOptions());
        ack_cache_ops(p);
    }
    EXPECT_TRUE(scheduler.ClearCache());
    EXPECT_TRUE(ClearedCacheViolations(scheduler).empty());
}

TEST(UnifiedHostPoolTest, RejectsHostPrimaryGroupWithUndersizedTotalPages) {
    SchedulerConfig cfg;
    cfg.role = Role::kFused;
    cfg.prefix_granularity = 4;
    cfg.max_scheduled_tokens = 32;
    cfg.max_batch_size = 2;
    cfg.max_resident_requests = 2;
    cfg.device_allocator.total_pages = 5;
    cfg.host_allocator.total_pages = 5;  // null + 4 usable Host parents
    cfg.snapshot_allocator.total_pages = 1;
    cfg.disable_l2_cache = true;
    cfg.disable_prefix_cache = false;
    cfg.cache_groups = {HostGroupCfg("full_host", 4, /*total_pages=*/3)};
    cfg.host_group_packing = {1};
    try {
        (void)Scheduler{cfg};
        FAIL() << "expected undersized primary_tier=Host total_pages to throw";
    } catch (const std::invalid_argument& e) {
        EXPECT_NE(std::string{e.what()}.find("total_pages must cover"), std::string::npos);
    }

    cfg.cache_groups[0].total_pages = 5;
    EXPECT_NO_THROW((void)Scheduler{cfg});
}

TEST(UnifiedHostPoolTest, ProactiveEvictionWatermarkReclaimsAllHostPrimaryPool) {
    for (const std::int32_t reserve : {0, 2}) {
        SchedulerConfig cfg;
        cfg.role = Role::kFused;
        cfg.prefix_granularity = 4;
        cfg.max_scheduled_tokens = 64;
        cfg.max_batch_size = 4;
        cfg.max_resident_requests = 4;
        cfg.device_allocator.total_pages = 5;
        cfg.host_allocator.total_pages = 11;  // 10 usable Host parents
        cfg.snapshot_allocator.total_pages = 1;
        cfg.retraction_parent_reserve = reserve;
        cfg.disable_l2_cache = true;
        cfg.disable_prefix_cache = false;
        cfg.kv_cache_proactive_eviction_watermark = 0.8;
        cfg.kv_cache_proactive_eviction_fraction = 1.0;
        cfg.cache_groups = {HostGroupCfg("full_host", 4, /*total_pages=*/11)};
        cfg.host_group_packing = {1};
        Scheduler scheduler{cfg};

        const std::int32_t nonreserved = 10 - reserve;
        const std::int32_t half_blocks = nonreserved / 2;
        for (int idx = 0; idx < 2; ++idx) {
            std::vector<std::int32_t> prompt;
            prompt.reserve(static_cast<std::size_t>(half_blocks) * 4u);
            for (std::int32_t i = 0; i < half_blocks * 4; ++i) {
                prompt.push_back(100 + reserve * 100 + idx * 50 + i);
            }
            const std::string req_id = idx == 0 ? "fill_a" : "fill_b";
            scheduler.SubmitRequests({Req(req_id, prompt, /*max_new=*/1)});
            const ExecutionPlan prefill = scheduler.NextExecutionPlan(DefaultPlanOptions());
            ASSERT_NE(FindForwardBatch(prefill), nullptr);
            CompleteBatchForTest(scheduler, prefill, /*finish_ids=*/{req_id}, /*token=*/7 + idx);
        }

        // First post-finish plan publishes and runs proactive maintenance on the Host pool.
        (void)scheduler.NextExecutionPlan(DefaultPlanOptions());
        const CacheCoordinator& coord = SchedulerTestAccess::Coordinator(scheduler);
        const BlockPool* host_pool = coord.Store().HostPool();
        ASSERT_NE(host_pool, nullptr);
        const std::int32_t expected_free_nonreserved =
            static_cast<std::int32_t>(std::ceil(static_cast<double>(nonreserved) * 0.2));
        EXPECT_GE(host_pool->NumEffectiveEmptyLcmBlocks(), expected_free_nonreserved);
        EXPECT_LE(coord.GroupPrefixIndex(0).NumEntries(*host_pool), nonreserved - expected_free_nonreserved);
        EXPECT_TRUE(SchedulerInvariantViolations(scheduler).empty());
    }
}

TEST(UnifiedHostPoolTest, HostPoolAvailableBlocksHandlesHuffmanSpillParents) {
    SchedulerConfig cfg;
    cfg.role = Role::kFused;
    cfg.prefix_granularity = 4;
    cfg.max_scheduled_tokens = 32;
    cfg.max_batch_size = 4;
    cfg.max_resident_requests = 4;
    cfg.device_allocator.total_pages = 6;  // 5 usable Device parents (capacity 12 tokens)
    cfg.host_allocator.total_pages = 7;    // 6 usable Host parents
    cfg.snapshot_allocator.total_pages = 1;
    cfg.disable_l2_cache = false;
    cfg.disable_prefix_cache = false;
    cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteBack;
    cfg.cache_groups = {DeviceFullGroupCfg("full", 4, /*total_pages=*/6)};
    cfg.host_group_packing = {2};
    cfg.host_tails = HostTailConfig{.group = 0, .parts = 2, .tail_slots_per_parent = 4};
    Scheduler scheduler{cfg};
    const auto tails = scheduler.HostTails();
    ASSERT_NE(tails, nullptr);
    EXPECT_EQ(scheduler.HostPoolAvailableBlocks(), 6);

    const std::vector<std::int32_t> prompt_a{10, 11, 12, 13, 14, 15, 16, 17};
    scheduler.SubmitRequests({Req("req_a", prompt_a, /*max_new=*/1)});
    const ExecutionPlan p1 = scheduler.NextExecutionPlan(DefaultPlanOptions());
    ASSERT_NE(FindForwardBatch(p1), nullptr);
    CompleteBatchForTest(scheduler, p1, /*finish_ids=*/{"req_a"}, /*token=*/99);

    // Admit req_b (3 pages incl. decode reserve) + req_d (2 pages) = 5 Device pages
    // to evict both of req_a's Device pages into Host in one round.
    scheduler.SubmitRequests({
        Req("req_b", {20, 21, 22, 23, 24, 25, 26, 27}, /*max_new=*/1),
        Req("req_d", {40, 41, 42, 43}, /*max_new=*/1),
    });
    const ExecutionPlan p2 = scheduler.NextExecutionPlan(DefaultPlanOptions());
    ASSERT_NE(FindForwardBatch(p2), nullptr);
    std::vector<std::uint32_t> wb_ops;
    std::vector<std::int32_t> host_blocks;
    for (const auto& op : p2.Operations()) {
        const auto* cache_op = std::get_if<CacheOperation>(&op);
        if (!cache_op) continue;
        const auto* wb = std::get_if<WriteBackBatch>(cache_op);
        if (!wb) continue;
        for (std::size_t i = 0; i < wb->op_ids.size(); ++i) {
            wb_ops.push_back(wb->op_ids[i]);
            for (const std::int32_t dst : wb->dst_pages[i]) host_blocks.push_back(dst);
        }
    }
    ASSERT_FALSE(wb_ops.empty());
    ASSERT_EQ(host_blocks.size(), 2u);

    // 1 primary parent + 1 spill parent are occupied by the in-flight write-back.
    EXPECT_EQ(scheduler.HostPoolFreeBlocks(), 4);
    EXPECT_EQ(scheduler.HostPoolAvailableBlocks(), 4);

    // Report spills on both blocks and commit via WriteBackDone: both parents become evictable.
    const auto write = tails->BeginWrite(host_blocks);
    tails->Report(write, std::vector<std::uint8_t>(write.ids.size(), 1));
    ExecutionEvent wb_ack;
    for (const std::uint32_t op_id : wb_ops) wb_ack.With(cache::WriteBackDone{.op_id = op_id});
    scheduler.Advance(std::move(wb_ack));
    CompleteBatchForTest(scheduler, p2, /*finish_ids=*/{"req_b", "req_d"}, /*token=*/98);
    // Drain finish reclamation so req_b/d publish to Device and release their slots.
    (void)scheduler.NextExecutionPlan(DefaultPlanOptions());
    EXPECT_EQ(scheduler.HostPoolCachedBlocks(), 2);
    EXPECT_EQ(scheduler.HostPoolFreeBlocks(), 4);
    EXPECT_EQ(scheduler.HostPoolAvailableBlocks(), 6);

    // Clear Device so a follow-up request issues a Host LoadBack pinning one owner block,
    // which must make both its primary parent and the shared spill parent unavailable.
    ASSERT_TRUE(scheduler.ClearL1Cache());
    EXPECT_EQ(scheduler.EmptyLcmBlocks(), 5);
    EXPECT_EQ(scheduler.HostPoolCachedBlocks(), 2);
    scheduler.SubmitRequests({Req("req_hit", {10, 11, 12, 13, 88, 89}, /*max_new=*/1)});
    std::vector<std::uint32_t> lb_ops;
    const ExecutionPlan hit_plan = scheduler.NextExecutionPlan(DefaultPlanOptions());
    for (const auto& op : hit_plan.Operations()) {
        const auto* cache_op = std::get_if<CacheOperation>(&op);
        if (!cache_op) continue;
        const auto* lb = std::get_if<LoadBackBatch>(cache_op);
        if (!lb) continue;
        for (const std::uint32_t op_id : lb->op_ids) lb_ops.push_back(op_id);
    }
    ASSERT_FALSE(lb_ops.empty());
    EXPECT_EQ(scheduler.HostPoolFreeBlocks(), 4);
    EXPECT_EQ(scheduler.HostPoolAvailableBlocks(), 4);

    ExecutionEvent lb_ack;
    for (const std::uint32_t op_id : lb_ops) lb_ack.With(cache::LoadBackDone{.op_id = op_id});
    scheduler.Advance(std::move(lb_ack));
    EXPECT_EQ(scheduler.HostPoolAvailableBlocks(), 6);
    CompleteBatchForTest(scheduler, hit_plan, /*finish_ids=*/{"req_hit"}, /*token=*/77);
    (void)scheduler.NextExecutionPlan(DefaultPlanOptions());
    EXPECT_TRUE(scheduler.ClearCache());
    EXPECT_TRUE(ClearedCacheViolations(scheduler).empty());
}

TEST(UnifiedHostPoolTest, DepletedReservePackedHostEvictionAvoidsEmptyingBoundParent) {
    constexpr std::int32_t kP = 2;
    const std::vector<CacheGroupSpec> specs{HostFullSpec(kP), StateSpec()};
    BlockPool device_pool{4, {1, 1}};
    BlockPool host_pool{2, {2, 1}};
    host_pool.SetRetractionParentReserve(1);
    CacheCoordinator coordinator = MakeTestCoordinator(specs, kP, device_pool, &host_pool, /*write_back=*/false,
                                                       /*host_l2=*/false, /*snapshot_pool=*/&host_pool);

    const auto register_host = [&](std::string_view hash, std::uint64_t epoch) {
        CacheBlockRef block = host_pool.AcquireBlock(kHostGroup, /*allow_reserved_parents=*/true);
        ASSERT_TRUE(block);
        coordinator.GroupPrefixIndex(kHostGroup)
            .Register(host_pool, block, KeyOf(kHostGroup, hash), epoch, /*logical_block_index=*/0,
                      CacheBoundaryKind::kEndpoint, /*newly_cached=*/nullptr, /*session=*/nullptr);
    };

    // Parent A (lcm 1, packing=2): 2 evictable older blocks (a0, a1).
    // Parent B (lcm 2, packing=2): 1 evictable newer block (b0) + 1 pinned block.
    // With raw_empty == 0 < reserve == 1, emptying Parent A destroys its holes
    // while the reserve absorbs the freed empty parent; keeping A bound lets
    // 1 hole on A + 1 hole on B satisfy the 2-block demand.
    register_host("a0", /*epoch=*/1);
    register_host("a1", /*epoch=*/2);
    register_host("b0", /*epoch=*/3);
    CacheBlockRef pinned_b1 = host_pool.AcquireBlock(kHostGroup, /*allow_reserved_parents=*/true);
    ASSERT_TRUE(pinned_b1);
    ASSERT_EQ(host_pool.NumEmptyLcmBlocks(), 0);
    ASSERT_EQ(host_pool.NumEffectiveEmptyLcmBlocks(), 0);

    std::vector<BlockTable> tables(specs.size());
    const AdmissionOutcome outcome = AdmitOutcomeForTest(coordinator, tables, /*num_tokens=*/4);
    ASSERT_TRUE(std::holds_alternative<AdmissionResult>(outcome));
    EXPECT_EQ(tables[kHostGroup].NumBlocks(), 2);
    EXPECT_EQ(host_pool.NumEmptyLcmBlocks(), 0);
    EXPECT_FALSE(coordinator.GroupPrefixIndex(kHostGroup).Contains(host_pool, KeyOf(kHostGroup, "a0")));
    EXPECT_TRUE(coordinator.GroupPrefixIndex(kHostGroup).Contains(host_pool, KeyOf(kHostGroup, "a1")));
    EXPECT_FALSE(coordinator.GroupPrefixIndex(kHostGroup).Contains(host_pool, KeyOf(kHostGroup, "b0")));
    coordinator.Free(tables);
}

TEST(UnifiedHostPoolTest, DepletedReserveDeviceOomStillReportsDeviceOnlyShortfall) {
    constexpr std::int32_t kP = 2;
    const std::vector<CacheGroupSpec> specs{HostFullSpec(kP), StateSpec()};
    BlockPool device_pool{2, {1, 1}};
    BlockPool host_pool{2, {2, 1}};
    host_pool.SetRetractionParentReserve(1);
    CacheCoordinator coordinator = MakeTestCoordinator(specs, kP, device_pool, &host_pool, /*write_back=*/false,
                                                       /*host_l2=*/false, /*snapshot_pool=*/&host_pool);

    const auto register_host = [&](std::string_view hash, std::uint64_t epoch) {
        CacheBlockRef block = host_pool.AcquireBlock(kHostGroup, /*allow_reserved_parents=*/true);
        ASSERT_TRUE(block);
        coordinator.GroupPrefixIndex(kHostGroup)
            .Register(host_pool, block, KeyOf(kHostGroup, hash), epoch, /*logical_block_index=*/0,
                      CacheBoundaryKind::kEndpoint, /*newly_cached=*/nullptr, /*session=*/nullptr);
    };

    register_host("a0", /*epoch=*/1);
    register_host("a1", /*epoch=*/2);
    register_host("b0", /*epoch=*/3);
    CacheBlockRef pinned_b1 = host_pool.AcquireBlock(kHostGroup, /*allow_reserved_parents=*/true);
    ASSERT_TRUE(pinned_b1);
    ASSERT_EQ(host_pool.NumEmptyLcmBlocks(), 0);
    ASSERT_EQ(host_pool.NumEffectiveEmptyLcmBlocks(), 0);

    // Exhaust the Device pool so admission fails on Device while Host can still
    // fit 2 slots by keeping Parent A bound under the depleted reserve.
    std::vector<CacheBlockRef> device_pins = device_pool.AcquireBlocks(kStateGroup, 2);
    ASSERT_EQ(device_pins.size(), 2u);
    ASSERT_EQ(device_pool.NumEmptyLcmBlocks(), 0);

    std::vector<BlockTable> blocked(specs.size());
    const AdmissionOutcome outcome = AdmitOutcomeForTest(coordinator, blocked, /*num_tokens=*/4);
    const auto* shortfall = std::get_if<AdmissionShortfall>(&outcome);
    ASSERT_NE(shortfall, nullptr);
    EXPECT_TRUE(shortfall->device);
    EXPECT_FALSE(shortfall->host);
    EXPECT_FALSE(shortfall->HostOnly());
    // Read-only Host shortfall probe must leave Host cache untouched.
    EXPECT_TRUE(coordinator.GroupPrefixIndex(kHostGroup).Contains(host_pool, KeyOf(kHostGroup, "a0")));
    EXPECT_TRUE(coordinator.GroupPrefixIndex(kHostGroup).Contains(host_pool, KeyOf(kHostGroup, "a1")));
    EXPECT_TRUE(coordinator.GroupPrefixIndex(kHostGroup).Contains(host_pool, KeyOf(kHostGroup, "b0")));
}

TEST(UnifiedHostPoolTest, AdmissionOutcomeReportsDeviceHostMixedAndZeroShortfalls) {
    SchedulerConfig config = UnifiedHostConfig(/*usable_host_parents=*/10, /*host_packing=*/1,
                                               /*disable_l2_cache=*/true);
    config.max_batch_size = 1;
    config.max_resident_requests = 1;
    Scheduler scheduler{config};
    CacheCoordinator& coordinator = SchedulerTestAccess::Coordinator(scheduler);
    BlockPool& device_pool = SchedulerTestAccess::Pool(scheduler);
    BlockPool& host_pool = *CacheCoordinatorTestAccess::Store(coordinator).HostPool();

    const auto make_demands = [&](std::vector<BlockTable>& tables, std::int32_t tokens, StateStep::Kind state_kind) {
        std::vector<GroupDemand> demands;
        demands.reserve(tables.size());
        for (std::size_t i = 0; i < tables.size(); ++i) {
            if (coordinator.GroupIsState(i)) {
                demands.push_back(GroupDemand{.table = &tables[i], .extent = StateStep{state_kind}});
            } else {
                demands.push_back(GroupDemand{.table = &tables[i], .extent = DenseGrowth{tokens}});
            }
        }
        return demands;
    };

    // 1) Device-only shortfall: Device parents exhausted, Host pool free.
    {
        std::vector<CacheBlockRef> device_pins = device_pool.AcquireBlocks(
            kDeviceFullGroup, device_pool.NumEmptyLcmBlocks() * device_pool.Packing(kDeviceFullGroup));
        ASSERT_EQ(device_pool.NumEmptyLcmBlocks(), 0);
        ASSERT_EQ(host_pool.NumEmptyLcmBlocks(), 10);

        std::vector<BlockTable> tables(static_cast<std::size_t>(coordinator.NumGroups()));
        const auto demands = make_demands(tables, /*tokens=*/4, StateStep::Kind::kRotate);
        const AdmissionOutcome outcome = coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands,
                                                           RequestProgress{}, {}, std::nullopt, std::nullopt, {}, {});
        const auto* shortfall = std::get_if<AdmissionShortfall>(&outcome);
        ASSERT_NE(shortfall, nullptr);
        EXPECT_TRUE(shortfall->device);
        EXPECT_FALSE(shortfall->host);
        EXPECT_FALSE(shortfall->HostOnly());
    }

    // 2) Host-only shortfall: Host pool exhausted, Device parents free.
    {
        std::vector<CacheBlockRef> host_pins = host_pool.AcquireBlocks(kHostGroup, 10);
        ASSERT_EQ(host_pool.NumEmptyLcmBlocks(), 0);
        ASSERT_GT(device_pool.NumEmptyLcmBlocks(), 0);

        std::vector<BlockTable> tables(static_cast<std::size_t>(coordinator.NumGroups()));
        const auto demands = make_demands(tables, /*tokens=*/4, StateStep::Kind::kRotate);
        const AdmissionOutcome outcome = coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands,
                                                           RequestProgress{}, {}, std::nullopt, std::nullopt, {}, {});
        const auto* shortfall = std::get_if<AdmissionShortfall>(&outcome);
        ASSERT_NE(shortfall, nullptr);
        EXPECT_FALSE(shortfall->device);
        EXPECT_TRUE(shortfall->host);
        EXPECT_TRUE(shortfall->HostOnly());
    }

    // 3) Mixed shortfall: both Device parents and Host pool exhausted.
    {
        std::vector<CacheBlockRef> device_pins = device_pool.AcquireBlocks(
            kDeviceFullGroup, device_pool.NumEmptyLcmBlocks() * device_pool.Packing(kDeviceFullGroup));
        std::vector<CacheBlockRef> host_pins = host_pool.AcquireBlocks(kHostGroup, 10);
        ASSERT_EQ(device_pool.NumEmptyLcmBlocks(), 0);
        ASSERT_EQ(host_pool.NumEmptyLcmBlocks(), 0);

        std::vector<BlockTable> tables(static_cast<std::size_t>(coordinator.NumGroups()));
        const auto demands = make_demands(tables, /*tokens=*/4, StateStep::Kind::kRotate);
        const AdmissionOutcome outcome = coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands,
                                                           RequestProgress{}, {}, std::nullopt, std::nullopt, {}, {});
        const auto* shortfall = std::get_if<AdmissionShortfall>(&outcome);
        ASSERT_NE(shortfall, nullptr);
        EXPECT_TRUE(shortfall->device);
        EXPECT_TRUE(shortfall->host);
        EXPECT_FALSE(shortfall->HostOnly());
    }

    // 4) After a failed growth reports a Device shortfall, a subsequent zero-growth
    // publication still succeeds and registers the Host-primary page.
    {
        std::vector<BlockTable> tables(static_cast<std::size_t>(coordinator.NumGroups()));
        const auto initial_demands = make_demands(tables, /*tokens=*/4, StateStep::Kind::kRotate);
        const AdmissionOutcome first = coordinator.Admit(coordinator.Prober().ProbePrefix({}), initial_demands,
                                                         RequestProgress{}, {}, std::nullopt, std::nullopt, {}, {});
        const auto* admitted = std::get_if<AdmissionResult>(&first);
        ASSERT_NE(admitted, nullptr);

        std::vector<CacheBlockRef> device_pins = device_pool.AcquireBlocks(
            kDeviceFullGroup, device_pool.NumEmptyLcmBlocks() * device_pool.Packing(kDeviceFullGroup));
        const auto growth_demands = make_demands(tables, /*tokens=*/16, StateStep::Kind::kRelease);
        const AdmissionOutcome failed_growth =
            coordinator.Admit(coordinator.Prober().ProbePrefix({}), growth_demands, RequestProgress{}, {}, std::nullopt,
                              admitted->access_epoch, {}, {});
        const auto* failed_shortfall = std::get_if<AdmissionShortfall>(&failed_growth);
        ASSERT_NE(failed_shortfall, nullptr);
        EXPECT_EQ(*failed_shortfall, (AdmissionShortfall{.device = true, .host = false}));

        const std::vector<std::int32_t> tokens = MakeAlignedTokens(/*num_pages=*/2, /*granularity=*/2, /*start=*/1);
        const std::vector<std::string> hashes = scheduler.PrefixHashesForTokens(tokens);
        const auto publish_only = make_demands(tables, /*tokens=*/0, StateStep::Kind::kKeep);
        const RequestProgress publish_progress{
            .completed_pages = CompletedPages{.tokens = tokens,
                                              .prefix_hashes = hashes,
                                              .first_new_prefix_page = 0,
                                              .publish_state = false,
                                              .boundary_kind = CacheBoundaryKind::kChunk},
            .num_computed_tokens = 4,
        };
        const AdmissionOutcome published =
            coordinator.Admit(coordinator.Prober().ProbePrefix({}), publish_only, publish_progress, {}, std::nullopt,
                              admitted->access_epoch, {}, {});
        ASSERT_TRUE(std::holds_alternative<AdmissionResult>(published));
        EXPECT_TRUE(
            coordinator.GroupPrefixIndex(kHostGroup)
                .Contains(host_pool, CacheKey{.group_id = kHostGroup, .content_hash = ContentHash{hashes.front()}}));
        coordinator.Free(tables);
    }

    // 5) Non-capacity wait (resident request-pool slots full while KV capacity is ample)
    // does not trigger capacity retraction or abort.
    {
        const Scheduler::PlanOptions options{.allow_prefill = true, .apply_prefill_watermark = false};
        scheduler.SubmitRequests({
            RequestSpec{.request_id = "resident", .tokens = MakeAlignedTokens(2, 2, 100), .max_new_tokens = 4},
            RequestSpec{.request_id = "slot-wait", .tokens = MakeAlignedTokens(2, 2, 200), .max_new_tokens = 4},
        });
        const ExecutionPlan plan = scheduler.NextExecutionPlan(options);
        const ForwardBatch* batch = FindForwardBatch(plan);
        ASSERT_NE(batch, nullptr);
        EXPECT_EQ(batch->request_ids, (std::vector<std::string>{"resident"}));
        EXPECT_TRUE(plan.aborts.empty());
        EXPECT_EQ(plan.Operations().size(), 1u);
        EXPECT_EQ(scheduler.WaitingSize(), 1u);
    }
}

TEST(UnifiedHostPoolTest, NumAvailableHostLcmBlocksTracksCachedPinnedUncachedRelocatedAndReserve) {
    constexpr std::int32_t kP = 2;
    const std::vector<CacheGroupSpec> specs{HostFullSpec(kP), StateSpec()};
    BlockPool device_pool{4, {1, 1}};
    BlockPool host_pool{5, {2, 1}};
    host_pool.SetRetractionParentReserve(1);
    CacheCoordinator coordinator = MakeTestCoordinator(specs, kP, device_pool, &host_pool, /*write_back=*/false,
                                                       /*host_l2=*/false, /*snapshot_pool=*/&host_pool);
    PrefixCacheIndex& host_index = coordinator.GroupPrefixIndex(kHostGroup);

    // 1) Idle: 5 empty parents - 1 reserve = 4 available.
    EXPECT_EQ(coordinator.NumAvailableHostLcmBlocks(), 4);

    // 2) Parent 1 holds 1 cached entry (initially pinned by caller ref) + 1 uncached live block.
    CacheBlockRef p1_s0 = host_pool.AcquireBlock(kHostGroup);
    ASSERT_TRUE(p1_s0);
    ASSERT_EQ(p1_s0->Location().lcm_block_id, 1);
    host_index.Register(host_pool, p1_s0, KeyOf(kHostGroup, "p1_s0"), /*access_epoch=*/1, /*logical_block_index=*/0,
                        CacheBoundaryKind::kEndpoint, /*newly_cached=*/nullptr, /*session=*/nullptr);
    EXPECT_EQ(coordinator.NumAvailableHostLcmBlocks(), 3);  // p1_s0 still pinned

    p1_s0.reset();
    // Parent 1 is now fully evictable (1 cached unpinned == 1 occupied).
    EXPECT_EQ(coordinator.NumAvailableHostLcmBlocks(), 4);

    // Adding an uncached live block into Parent 1's free slot makes Parent 1 non-evictable.
    CacheBlockRef p1_live = host_pool.AcquireBlock(kHostGroup);
    ASSERT_TRUE(p1_live);
    ASSERT_EQ(p1_live->Location().lcm_block_id, 1);
    EXPECT_EQ(coordinator.NumAvailableHostLcmBlocks(), 3);

    // 3) Parent 2 holds 2 cached unpinned entries -> fully evictable.
    CacheBlockRef p2_s0 = host_pool.AcquireBlock(kHostGroup);
    CacheBlockRef p2_s1 = host_pool.AcquireBlock(kHostGroup);
    ASSERT_TRUE(p2_s0 && p2_s1);
    ASSERT_EQ(p2_s0->Location().lcm_block_id, 2);
    ASSERT_EQ(p2_s1->Location().lcm_block_id, 2);
    host_index.Register(host_pool, p2_s0, KeyOf(kHostGroup, "p2_s0"), /*access_epoch=*/2, /*logical_block_index=*/0,
                        CacheBoundaryKind::kEndpoint, /*newly_cached=*/nullptr, /*session=*/nullptr);
    host_index.Register(host_pool, p2_s1, KeyOf(kHostGroup, "p2_s1"), /*access_epoch=*/3, /*logical_block_index=*/0,
                        CacheBoundaryKind::kEndpoint, /*newly_cached=*/nullptr, /*session=*/nullptr);
    EXPECT_EQ(coordinator.NumAvailableHostLcmBlocks(), 2);  // Parent 1 live + Parent 2 pinned
    p2_s0.reset();
    EXPECT_EQ(coordinator.NumAvailableHostLcmBlocks(), 2);  // Parent 2 still has p2_s1 pinned
    p2_s1.reset();
    EXPECT_EQ(coordinator.NumAvailableHostLcmBlocks(), 3);  // Parent 2 now fully evictable

    // 4) Pinning one entry on Parent 2 via Find drops availability; releasing restores it.
    {
        CacheBlockRef pin = host_index.Find(host_pool, KeyOf(kHostGroup, "p2_s0"));
        ASSERT_TRUE(pin);
        EXPECT_EQ(coordinator.NumAvailableHostLcmBlocks(), 2);
    }
    EXPECT_EQ(coordinator.NumAvailableHostLcmBlocks(), 3);

    // 5) Relocate p2_s0 from Parent 2 onto a new Parent 3 (keeping p2_s1 on Parent 2):
    // while `dst` ref is alive, Parent 3 is pinned; releasing `dst` makes both Parent 2 and Parent 3 evictable.
    const CacheBlockLocation p2_s0_loc = *host_index.LocationOf(host_pool, KeyOf(kHostGroup, "p2_s0"));
    CacheBlockRef dst = host_pool.AcquireBlock(kHostGroup);
    ASSERT_TRUE(dst);
    ASSERT_EQ(dst->Location().lcm_block_id, 3);
    host_index.Relocate(host_pool, p2_s0_loc, dst);
    EXPECT_EQ(coordinator.NumAvailableHostLcmBlocks(), 2);  // Parent 3 pinned by dst
    dst.reset();
    EXPECT_EQ(coordinator.NumAvailableHostLcmBlocks(), 3);  // Parent 2 & Parent 3 both fully evictable

    // 6) Release the uncached live block on Parent 1 -> Parent 1 becomes fully evictable again.
    p1_live.reset();
    EXPECT_EQ(coordinator.NumAvailableHostLcmBlocks(), 4);

    // 7) Occupy all remaining parents with uncached State blocks so raw available == 0 (clamped at 0 with reserve=1).
    CacheBlockRef s0 = host_pool.AcquireBlock(kStateGroup, /*allow_reserved_parents=*/true);
    CacheBlockRef s1 = host_pool.AcquireBlock(kStateGroup, /*allow_reserved_parents=*/true);
    ASSERT_TRUE(s0 && s1);
    EXPECT_EQ(host_pool.NumEmptyLcmBlocks(), 0);
    EXPECT_EQ(coordinator.NumAvailableHostLcmBlocks(), 2);  // 3 evictable parents - 1 reserve

    // 8) Pin one entry on every cached parent -> 0 available (clamped after reserve).
    CacheBlockRef hold1 = host_index.Find(host_pool, KeyOf(kHostGroup, "p1_s0"));
    CacheBlockRef hold2 = host_index.Find(host_pool, KeyOf(kHostGroup, "p2_s1"));
    CacheBlockRef hold3 = host_index.Find(host_pool, KeyOf(kHostGroup, "p2_s0"));
    EXPECT_EQ(coordinator.NumAvailableHostLcmBlocks(), 0);

    // 9) Invalidate and release all live blocks -> back to idle (4).
    hold1.reset();
    hold2.reset();
    hold3.reset();
    s0.reset();
    s1.reset();
    host_index.Invalidate(host_pool);
    EXPECT_EQ(host_pool.NumEmptyLcmBlocks(), 5);
    EXPECT_EQ(coordinator.NumAvailableHostLcmBlocks(), 4);
}

TEST(UnifiedHostPoolTest, CommitAdmissionEvictsPlannedHostVictimBeforeDuplicatePublication) {
    constexpr std::int32_t kP = 2;
    const std::vector<CacheGroupSpec> specs{HostFullSpec(kP), DeviceFullSpec(kP)};
    BlockPool device_pool{8, {1, 1}};
    BlockPool host_pool{2, {1, 1}};
    CacheCoordinator coordinator = MakeTestCoordinator(specs, kP, device_pool, &host_pool, /*write_back=*/false,
                                                       /*host_l2=*/false, /*snapshot_pool=*/&host_pool);

    std::vector<BlockTable> req_a(specs.size());
    const auto a_res = AdmitForTest(coordinator, req_a, /*num_tokens=*/2);
    ASSERT_TRUE(a_res.has_value());

    // Admit req_b before req_a publishes so req_b holds an unpublished duplicate block.
    std::vector<BlockTable> req_b(specs.size());
    const auto b_res = AdmitForTest(coordinator, req_b, /*num_tokens=*/2);
    ASSERT_TRUE(b_res.has_value());
    ASSERT_EQ(host_pool.NumEmptyLcmBlocks(), 0);

    // req_a publishes "k0" and releases its tables, leaving cold "k0" as the sole evictable Host block.
    const std::vector<std::string> hashes{"k0"};
    CacheCompletedBlocksForTest(coordinator, req_a, hashes, a_res->access_epoch, /*first_new_prefix_page=*/0,
                                /*num_computed_tokens=*/2, CacheBoundaryKind::kEndpoint,
                                /*stream_completed_to_host=*/false, /*publish_state=*/false);
    coordinator.Free(req_a);
    ASSERT_TRUE(coordinator.GroupPrefixIndex(0).Contains(host_pool, KeyOf(0, "k0")));

    // req_b publishes duplicate "k0" while requesting 1 new Host-primary page, forcing cold "k0" into host_victims.
    const RequestProgress progress{
        .completed_pages = CompletedPages{.prefix_hashes = hashes,
                                          .first_new_prefix_page = 0,
                                          .publish_state = false,
                                          .boundary_kind = CacheBoundaryKind::kChunk},
        .num_computed_tokens = 2,
    };
    std::vector<GroupDemand> demands{
        GroupDemand{.table = &req_b[0], .extent = DenseGrowth{.num_tokens = 2}},
        GroupDemand{.table = &req_b[1], .extent = DenseGrowth{.num_tokens = 2}},
    };
    const AdmissionOutcome outcome = coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, progress, {},
                                                       std::nullopt, b_res->access_epoch, {}, {});
    ASSERT_TRUE(std::holds_alternative<AdmissionResult>(outcome));
    EXPECT_EQ(req_b[0].NumBlocks(), 2);
    EXPECT_EQ(req_b[1].NumBlocks(), 2);
    {
        const CacheBlockRef indexed = coordinator.GroupPrefixIndex(0).Find(host_pool, KeyOf(0, "k0"));
        ASSERT_TRUE(indexed);
        EXPECT_EQ(indexed, req_b[0].Blocks()[0]);
    }
    EXPECT_TRUE(CacheCoordinatorTestAccess::BoundaryTreeMismatches(coordinator).empty());

    coordinator.Free(req_b);
    EXPECT_TRUE(coordinator.ClearCache());
}

TEST(UnifiedHostPoolTest, CommitAdmissionAndRestoreEvictPlannedHostVictimBeforeDeviceWriteBack) {
    constexpr std::int32_t kP = 2;
    const std::vector<CacheGroupSpec> specs{HostFullSpec(kP), DeviceFullSpec(kP)};

    // Part 1: Admit with tight Device and Host pools forces both cold Device block D and its
    // cold Host L2 peer H into the plan's victims under write-back.
    {
        BlockPool device_pool{1, {1, 1}};
        BlockPool host_pool{2, {1, 1}};
        CacheCoordinator coordinator = MakeTestCoordinator(specs, kP, device_pool, &host_pool, /*write_back=*/true,
                                                           /*host_l2=*/true, /*snapshot_pool=*/&host_pool);

        const std::uint64_t epoch_pub = CacheCoordinatorTestAccess::NextAccessEpoch(coordinator) + 1;
        PublishPrompt(coordinator, {"d0"}, 2, epoch_pub, /*publish_state=*/false);
        // Make the Host L2 peer H strictly older than the Host-primary block so Host eviction picks H.
        StoreHostL2(coordinator, host_pool, /*group_id=*/1, "d0", /*epoch=*/1);
        ASSERT_EQ(device_pool.NumEmptyLcmBlocks(), 0);
        ASSERT_EQ(host_pool.NumEmptyLcmBlocks(), 0);
        ASSERT_TRUE(coordinator.Host().ContainsHostCachedBlock(KeyOf(1, "d0")));

        std::vector<BlockTable> req(specs.size());
        const AdmissionOutcome outcome = AdmitOutcomeForTest(coordinator, req, /*num_tokens=*/2);
        ASSERT_TRUE(std::holds_alternative<AdmissionResult>(outcome));
        EXPECT_EQ(req[0].NumBlocks(), 1);
        EXPECT_EQ(req[1].NumBlocks(), 1);
        EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(KeyOf(1, "d0")));

        auto segments = coordinator.TakeEvictedSegments();
        EXPECT_FALSE(segments.empty());
        for (auto& seg : segments) {
            coordinator.Host().SettleEvictedSegment(std::move(seg), /*placed_on_host=*/false);
        }
        coordinator.Free(req);
        EXPECT_TRUE(coordinator.ClearCache());
    }

    // Part 2: Restore under the same write-back contention evicts H before Device write-back can pin it.
    {
        BlockPool device_pool{1, {1, 1}};
        BlockPool host_pool{4, {1, 1}};
        CacheCoordinator coordinator = MakeTestCoordinator(specs, kP, device_pool, &host_pool, /*write_back=*/true,
                                                           /*host_l2=*/true, /*snapshot_pool=*/&host_pool);

        std::vector<BlockTable> victim(specs.size());
        const auto victim_res = AdmitForTest(coordinator, victim, /*num_tokens=*/2);
        ASSERT_TRUE(victim_res.has_value());

        const std::vector<std::vector<ImageSlot>> no_host_slots(specs.size());
        auto taken = coordinator.TakeImage(victim, /*num_tokens=*/2, no_host_slots);
        ASSERT_TRUE(taken.has_value());
        RetractionImage image = std::move(taken->image);
        // Simulate snapshot D2H completion releasing source Device block refs.
        taken.reset();
        coordinator.Free(victim);
        ASSERT_EQ(device_pool.NumEmptyLcmBlocks(), 1);
        ASSERT_EQ(host_pool.NumEmptyLcmBlocks(), 2);

        const std::uint64_t epoch_pub = CacheCoordinatorTestAccess::NextAccessEpoch(coordinator);
        PublishPrompt(coordinator, {"d0"}, 2, epoch_pub, /*publish_state=*/false);
        StoreHostL2(coordinator, host_pool, /*group_id=*/1, "d0", /*epoch=*/1);
        ASSERT_EQ(device_pool.NumEmptyLcmBlocks(), 0);
        ASSERT_EQ(host_pool.NumEmptyLcmBlocks(), 0);
        ASSERT_TRUE(coordinator.Host().ContainsHostCachedBlock(KeyOf(1, "d0")));

        std::vector<BlockTable> restored(specs.size());
        std::vector<GroupDemand> restore_demands{
            GroupDemand{.table = &restored[0], .extent = DenseGrowth{.num_tokens = 0}, .reserve_tokens = 2},
            GroupDemand{.table = &restored[1], .extent = DenseGrowth{.num_tokens = 0}, .reserve_tokens = 0},
        };
        const AdmissionOutcome outcome =
            coordinator.Restore(image, restore_demands, /*copy_in_point=*/std::nullopt, victim_res->access_epoch);
        ASSERT_TRUE(std::holds_alternative<AdmissionResult>(outcome));
        EXPECT_EQ(restored[0].NumBlocks(), 2);
        EXPECT_EQ(restored[1].NumBlocks(), 1);
        EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(KeyOf(1, "d0")));

        auto segments = coordinator.TakeEvictedSegments();
        EXPECT_FALSE(segments.empty());
        for (auto& seg : segments) {
            coordinator.Host().SettleEvictedSegment(std::move(seg), /*placed_on_host=*/false);
        }
        coordinator.Free(restored);
    }
}

TEST(UnifiedHostPoolTest, CommitAdmissionDepletedReserveDuplicatePublicationDoesNotFailAcquire) {
    constexpr std::int32_t kP = 2;
    const std::vector<CacheGroupSpec> specs{HostFullSpec(kP), DeviceFullSpec(kP)};
    BlockPool device_pool{8, {1, 1}};
    BlockPool host_pool{3, {2, 1}};
    host_pool.SetRetractionParentReserve(1);
    CacheCoordinator coordinator = MakeTestCoordinator(specs, kP, device_pool, &host_pool, /*write_back=*/false,
                                                       /*host_l2=*/false, /*snapshot_pool=*/&host_pool);

    // Parent 1 (packing=2): filled by req_x, which publishes and pins canonical "k0".
    std::vector<BlockTable> req_x(specs.size());
    const auto x_res = AdmitForTest(coordinator, req_x, /*num_tokens=*/4);
    ASSERT_TRUE(x_res.has_value());
    const std::vector<std::string> x_hashes{"k0", "k1"};
    CacheCompletedBlocksForTest(coordinator, req_x, x_hashes, x_res->access_epoch, /*first_new_prefix_page=*/0,
                                /*num_computed_tokens=*/4, CacheBoundaryKind::kEndpoint,
                                /*stream_completed_to_host=*/false, /*publish_state=*/false);

    // Parent 2 (packing=2): holds req_y's lone unpublished duplicate block + 1 free hole.
    std::vector<BlockTable> req_y(specs.size());
    const auto y_res = AdmitForTest(coordinator, req_y, /*num_tokens=*/2);
    ASSERT_TRUE(y_res.has_value());
    ASSERT_EQ(req_y[0].Blocks()[0]->Location().lcm_block_id, 2);
    ASSERT_EQ(host_pool.OccupiedCount(2), 1);

    // Deplete Parent 3 (the retraction reserve) so raw_empty == 0 < reserve == 1.
    CacheBlockRef retract_pin = host_pool.AcquireBlock(/*group_id=*/1, /*allow_reserved_parents=*/true);
    ASSERT_TRUE(retract_pin);
    ASSERT_EQ(host_pool.NumEmptyLcmBlocks(), 0);
    ASSERT_EQ(host_pool.NumEffectiveEmptyLcmBlocks(), 0);
    ASSERT_EQ(host_pool.NumFreeSlots(0), 1);

    // req_y publishes duplicate "k0" while requesting 1 new Host-primary block.
    const std::vector<std::string> y_hashes{"k0"};
    const RequestProgress progress{
        .completed_pages = CompletedPages{.prefix_hashes = y_hashes,
                                          .first_new_prefix_page = 0,
                                          .publish_state = false,
                                          .boundary_kind = CacheBoundaryKind::kChunk},
        .num_computed_tokens = 2,
    };
    std::vector<GroupDemand> demands{
        GroupDemand{.table = &req_y[0], .extent = DenseGrowth{.num_tokens = 2}},
        GroupDemand{.table = &req_y[1], .extent = DenseGrowth{.num_tokens = 2}},
    };
    const AdmissionOutcome outcome = coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, progress, {},
                                                       std::nullopt, y_res->access_epoch, {}, {});
    ASSERT_TRUE(std::holds_alternative<AdmissionResult>(outcome));
    EXPECT_EQ(req_y[0].NumBlocks(), 2);
    EXPECT_EQ(req_y[0].Blocks()[0], req_x[0].Blocks()[0]);
    EXPECT_EQ(req_y[0].Blocks()[1]->Location().lcm_block_id, 2);
    EXPECT_EQ(host_pool.NumEmptyLcmBlocks(), 0);
    EXPECT_TRUE(CacheCoordinatorTestAccess::BoundaryTreeMismatches(coordinator).empty());

    coordinator.Free(req_y);
    coordinator.Free(req_x);
    retract_pin.reset();
    EXPECT_TRUE(coordinator.ClearCache());
}

TEST(UnifiedHostPoolTest, CommitAdmissionDepletedReserveUnusedCopyInReleaseDoesNotFailAcquire) {
    constexpr std::int32_t kP = 4;
    const std::vector<CacheGroupSpec> specs{HostFullSpec(kP), DeviceFullSpec(kP)};
    BlockPool device_pool{8, {1, 1}};
    BlockPool host_pool{3, {2, 1}};
    host_pool.SetRetractionParentReserve(1);
    CacheCoordinator coordinator = MakeTestCoordinator(specs, kP, device_pool, &host_pool, /*write_back=*/false,
                                                       /*host_l2=*/false, /*snapshot_pool=*/&host_pool);

    // req_x occupies Parent 1 slot 0 and publishes partial tail "tail0" (2 tokens inside page 0).
    std::vector<BlockTable> req_x(specs.size());
    const auto x_res = AdmitForTest(coordinator, req_x, /*num_tokens=*/2);
    ASSERT_TRUE(x_res.has_value());
    const TailPublication tail{.tail_tokens = 2, .hash = ContentHash{"tail0"}};
    const RequestProgress x_prog{
        .completed_pages = CompletedPages{.first_new_prefix_page = 0,
                                          .tail = tail,
                                          .owner_tail = OwnerTail::kFinal,
                                          .publish_state = false,
                                          .boundary_kind = CacheBoundaryKind::kEndpoint},
        .num_computed_tokens = 2,
    };
    coordinator.CacheCompletedBlocks(req_x, x_prog, x_res->access_epoch);

    // req_y places its live slot 0 in Parent 1 slot 1 and its reserved copy-in block as the
    // lone occupant of Parent 2 (leaving 1 hole on Parent 2).
    std::vector<BlockTable> req_y(specs.size());
    auto y_res = AdmitForTest(coordinator, req_y, coordinator.Prober().ProbePrefix({}),
                              GroupDemand{.extent = DenseGrowth{.num_tokens = 2}}, RequestProgress{},
                              StateStep{StateStep::Kind::kRotate}, {}, CopyInPoint{.tokens = 2});
    ASSERT_TRUE(y_res.has_value());
    ASSERT_EQ(y_res->copy_in_blocks.size(), specs.size());
    ASSERT_EQ(y_res->copy_in_blocks[0].size(), 1u);
    ASSERT_EQ(req_y[0].Blocks()[0]->Location().lcm_block_id, 1);
    ASSERT_EQ(y_res->copy_in_blocks[0][0]->Location().lcm_block_id, 2);
    ASSERT_EQ(host_pool.OccupiedCount(2), 1);

    // Deplete Parent 3 (the retraction reserve) so raw_empty == 0 < reserve == 1.
    CacheBlockRef retract_pin = host_pool.AcquireBlock(/*group_id=*/1, /*allow_reserved_parents=*/true);
    ASSERT_TRUE(retract_pin);
    ASSERT_EQ(host_pool.NumEmptyLcmBlocks(), 0);
    ASSERT_EQ(host_pool.NumEffectiveEmptyLcmBlocks(), 0);
    ASSERT_EQ(host_pool.NumFreeSlots(0), 1);

    // req_y publishes the already-canonical tail "tail0" with kCopiedIn while growing by 4 tokens
    // (+1 new Host-primary block). Because req_x already published "tail0", req_y's copy-in block
    // on Parent 2 is released unused; Phase B must acquire into Parent 2 before that release.
    const RequestProgress y_prog{
        .completed_pages = CompletedPages{.first_new_prefix_page = 0,
                                          .tail = tail,
                                          .owner_tail = OwnerTail::kCopiedIn,
                                          .publish_state = false,
                                          .boundary_kind = CacheBoundaryKind::kEndpoint},
        .num_computed_tokens = 2,
    };
    std::vector<GroupDemand> demands{
        GroupDemand{.table = &req_y[0], .extent = DenseGrowth{.num_tokens = 4}},
        GroupDemand{.table = &req_y[1], .extent = DenseGrowth{.num_tokens = 4}},
    };
    const AdmissionOutcome outcome =
        coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, y_prog, y_res->copy_in_blocks, std::nullopt,
                          y_res->access_epoch, {}, {});
    const auto* admitted = std::get_if<AdmissionResult>(&outcome);
    ASSERT_NE(admitted, nullptr);
    EXPECT_EQ(req_y[0].NumBlocks(), 2);
    EXPECT_EQ(req_y[0].Blocks()[1]->Location().lcm_block_id, 2);
    EXPECT_TRUE(y_res->copy_in_blocks[0].empty());
    EXPECT_TRUE(admitted->pages_to_copy[0].empty());
    EXPECT_EQ(host_pool.NumEmptyLcmBlocks(), 0);
    EXPECT_TRUE(CacheCoordinatorTestAccess::BoundaryTreeMismatches(coordinator).empty());

    coordinator.Free(req_y);
    coordinator.Free(req_x);
    retract_pin.reset();
    EXPECT_TRUE(coordinator.ClearCache());
}

TEST(UnifiedHostPoolTest, HostWatermarkClearCacheResetsBackoffAndRestoreHostOnlyShortfallKeepsClaims) {
    constexpr std::int32_t kP = 2;
    const std::vector<CacheGroupSpec> specs{HostFullSpec(kP), DeviceFullSpec(kP)};

    // Part 1a: Under a depleted retraction reserve, reclaimHostPrimaryCapacity accounts for
    // the signed reserve deficit (raw_empty - reserve) so it does not falsely back off.
    {
        BlockPool device_pool{8, {1, 1}};
        BlockPool host_pool{4, {1, 1}};
        host_pool.SetRetractionParentReserve(2);
        CacheCoordinator coordinator = MakeTestCoordinator(specs, kP, device_pool, &host_pool, /*write_back=*/false,
                                                           /*host_l2=*/true, /*snapshot_pool=*/&host_pool);
        const std::array<std::int64_t, 2> reference{1, 1};
        coordinator.ConfigureEvictionWatermark(reference, /*watermark=*/0.5, /*fraction=*/1.0);

        std::vector<CacheBlockRef> pins;
        for (int i = 0; i < 3; ++i) {
            pins.push_back(host_pool.AcquireBlock(/*group_id=*/1, /*allow_reserved_parents=*/true));
            ASSERT_TRUE(pins.back());
        }
        StoreHostL2(coordinator, host_pool, /*group_id=*/1, "h_only", /*epoch=*/1, /*allow_reserved=*/true);
        ASSERT_EQ(host_pool.NumEmptyLcmBlocks(), 0);

        // With raw_empty == 0 < reserve == 2, evicting 1 parent cannot meet the reserve;
        // reclaimable() must decline without entering backoff.
        coordinator.ReclaimDeviceCapacity();
        EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(KeyOf(1, "h_only")));

        // Release 2 pins so raw_empty == reserve == 2; the very next call must reclaim immediately.
        pins.resize(1);
        ASSERT_EQ(host_pool.NumEmptyLcmBlocks(), 2);
        coordinator.ReclaimDeviceCapacity();
        EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(KeyOf(1, "h_only")));
        EXPECT_EQ(host_pool.NumEmptyLcmBlocks(), 3);
        EXPECT_EQ(host_pool.NumEffectiveEmptyLcmBlocks(), 1);
    }

    // Part 1b: ClearCache() resets host_shared watermark backoff so the next reclaim runs immediately.
    {
        BlockPool device_pool{8, {1, 1}};
        BlockPool host_pool{4, {2, 2}};
        CacheCoordinator coordinator = MakeTestCoordinator(specs, kP, device_pool, &host_pool, /*write_back=*/false,
                                                           /*host_l2=*/true, /*snapshot_pool=*/&host_pool);
        const std::array<std::int64_t, 2> reference{2, 2};
        coordinator.ConfigureEvictionWatermark(reference, /*watermark=*/0.5, /*fraction=*/1.0);

        // Each of the 4 Host parents holds 1 pinned + 1 cold Host L2 block of group 1:
        // reclaimable() is optimistic (4 unpinned / packing 2 == 2 parents), while FitWhole() fails
        // because every parent stays pinned, driving host_shared backoff to skip_rounds == 3.
        std::vector<CacheBlockRef> pins;
        for (std::uint64_t i = 0; i < 4; ++i) {
            pins.push_back(host_pool.AcquireBlock(/*group_id=*/1));
            ASSERT_TRUE(pins.back());
            StoreHostL2(coordinator, host_pool, /*group_id=*/1, "l2_" + std::to_string(i), i + 1);
        }
        ASSERT_EQ(host_pool.NumEmptyLcmBlocks(), 0);
        coordinator.ReclaimDeviceCapacity();  // failure 1 -> skip_rounds = 1
        coordinator.ReclaimDeviceCapacity();  // skipped -> skip_rounds = 0
        coordinator.ReclaimDeviceCapacity();  // failure 2 -> skip_rounds = 3

        pins.clear();
        ASSERT_TRUE(coordinator.ClearCache());
        ASSERT_EQ(host_pool.NumEmptyLcmBlocks(), 4);

        // Fill all 4 Host parents with cold Host-primary entries; ClearCache() must have cleared
        // host_shared backoff so a single ReclaimDeviceCapacity() reclaims down to target immediately.
        for (std::uint64_t i = 0; i < 8; ++i) {
            CacheBlockRef b = host_pool.AcquireBlock(/*group_id=*/0);
            ASSERT_TRUE(b);
            coordinator.GroupPrefixIndex(0).Register(host_pool, b, KeyOf(0, "hp_" + std::to_string(i)), i + 1,
                                                     /*logical_block_index=*/0, CacheBoundaryKind::kEndpoint,
                                                     /*newly_cached=*/nullptr, /*session=*/nullptr);
        }
        ASSERT_EQ(host_pool.NumEmptyLcmBlocks(), 0);
        coordinator.ReclaimDeviceCapacity();
        EXPECT_GE(host_pool.NumEmptyLcmBlocks(), 2);
        EXPECT_LE(coordinator.GroupPrefixIndex(0).NumEntries(host_pool), 4);
    }

    // Part 1c: Depleted reserve must not block proactive eviction when a bound
    // Host-primary parent already holds the removable slot (no new parent needed).
    {
        BlockPool device_pool{8, {1, 1}};
        BlockPool host_pool{2, {2, 1}};
        host_pool.SetRetractionParentReserve(1);
        CacheCoordinator coordinator = MakeTestCoordinator(specs, kP, device_pool, &host_pool, /*write_back=*/false,
                                                           /*host_l2=*/false, /*snapshot_pool=*/&host_pool);
        const std::array<std::int64_t, 2> reference{2, 0};
        coordinator.ConfigureEvictionWatermark(reference, /*watermark=*/0.5, /*fraction=*/1.0);

        // Fill parent 1 (group 0, packing 2) with 1 pinned + 1 cold block first,
        // then let a snapshot consume the last reserved parent (0 empty parents).
        CacheBlockRef pinned = host_pool.AcquireBlock(/*group_id=*/0);
        ASSERT_TRUE(pinned);
        {
            CacheBlockRef cold = host_pool.AcquireBlock(/*group_id=*/0);
            ASSERT_TRUE(cold);
            coordinator.GroupPrefixIndex(0).Register(host_pool, cold, KeyOf(0, "hp_cold"), /*access_epoch=*/1u,
                                                     /*logical_block_index=*/0, CacheBoundaryKind::kEndpoint,
                                                     /*newly_cached=*/nullptr, /*session=*/nullptr);
        }
        CacheBlockRef snap = host_pool.AcquireBlock(/*group_id=*/1, /*allow_reserved_parents=*/true);
        ASSERT_TRUE(snap);
        ASSERT_EQ(host_pool.NumEmptyLcmBlocks(), 0);
        ASSERT_EQ(host_pool.NumFreeSlots(0), 0);
        ASSERT_EQ(coordinator.GroupPrefixIndex(0).NumEntries(host_pool), 1);

        coordinator.ReclaimDeviceCapacity();
        EXPECT_EQ(coordinator.GroupPrefixIndex(0).NumEntries(host_pool), 0);
        EXPECT_EQ(host_pool.NumFreeSlots(0), 1);
    }

    // Part 1d: With packing == 1 under a depleted reserve, evicting any block
    // empties its parent into the reserve, so reclaimable must keep the signed
    // reserve check and reduce the goal instead of stalling in backoff.
    {
        BlockPool device_pool{8, {1, 1}};
        BlockPool host_pool{5, {1, 1}};
        host_pool.SetRetractionParentReserve(1);
        CacheCoordinator coordinator = MakeTestCoordinator(specs, kP, device_pool, &host_pool, /*write_back=*/false,
                                                           /*host_l2=*/false, /*snapshot_pool=*/&host_pool);
        const std::array<std::int64_t, 2> reference{4, 0};
        coordinator.ConfigureEvictionWatermark(reference, /*watermark=*/0.5, /*fraction=*/1.0);

        std::vector<CacheBlockRef> pins;
        for (int i = 0; i < 2; ++i) {
            pins.push_back(host_pool.AcquireBlock(/*group_id=*/0));
            ASSERT_TRUE(pins.back());
        }
        for (std::uint64_t i = 0; i < 2; ++i) {
            CacheBlockRef cold = host_pool.AcquireBlock(/*group_id=*/0);
            ASSERT_TRUE(cold);
            coordinator.GroupPrefixIndex(0).Register(host_pool, cold, KeyOf(0, "hp1d_" + std::to_string(i)), i + 1,
                                                     /*logical_block_index=*/0, CacheBoundaryKind::kEndpoint,
                                                     /*newly_cached=*/nullptr, /*session=*/nullptr);
        }
        CacheBlockRef snap = host_pool.AcquireBlock(/*group_id=*/1, /*allow_reserved_parents=*/true);
        ASSERT_TRUE(snap);
        ASSERT_EQ(host_pool.NumEmptyLcmBlocks(), 0);

        // Target is 2, but emptying both cold single-slot parents restores the
        // reserve and leaves 1 usable parent; goal must reduce to 1 and reclaim.
        coordinator.ReclaimDeviceCapacity();
        EXPECT_EQ(coordinator.GroupPrefixIndex(0).NumEntries(host_pool), 0);
        EXPECT_EQ(host_pool.NumEmptyLcmBlocks(), 2);
        EXPECT_EQ(host_pool.NumEffectiveEmptyLcmBlocks(), 1);
    }

    // Part 1e: With two all-cold packed parents under a depleted reserve of 1,
    // subtracting fully evictable parents reduces target 3 to 2 before planning,
    // reclaiming 2 slots cleanly without backoff.
    {
        BlockPool device_pool{8, {1, 1}};
        BlockPool host_pool{5, {2, 1}};
        host_pool.SetRetractionParentReserve(1);
        CacheCoordinator coordinator = MakeTestCoordinator(specs, kP, device_pool, &host_pool, /*write_back=*/false,
                                                           /*host_l2=*/false, /*snapshot_pool=*/&host_pool);
        const std::array<std::int64_t, 2> reference{8, 0};
        // Nonreserved capacity = 4 parents * 2 = 8; watermark 0.625 -> target = 3.
        coordinator.ConfigureEvictionWatermark(reference, /*watermark=*/0.625, /*fraction=*/1.0);

        // 2 parents filled with 4 pinned blocks, 2 parents filled with 4 cold blocks,
        // and 1 reserved parent held by a snapshot.
        std::vector<CacheBlockRef> pins;
        for (int i = 0; i < 4; ++i) {
            pins.push_back(host_pool.AcquireBlock(/*group_id=*/0));
            ASSERT_TRUE(pins.back());
        }
        for (std::uint64_t i = 0; i < 4; ++i) {
            CacheBlockRef cold = host_pool.AcquireBlock(/*group_id=*/0);
            ASSERT_TRUE(cold);
            coordinator.GroupPrefixIndex(0).Register(host_pool, cold, KeyOf(0, "hp1e_" + std::to_string(i)), i + 1,
                                                     /*logical_block_index=*/0, CacheBoundaryKind::kEndpoint,
                                                     /*newly_cached=*/nullptr, /*session=*/nullptr);
        }
        CacheBlockRef snap = host_pool.AcquireBlock(/*group_id=*/1, /*allow_reserved_parents=*/true);
        ASSERT_TRUE(snap);
        ASSERT_EQ(host_pool.NumEmptyLcmBlocks(), 0);
        ASSERT_EQ(host_pool.NumAvailableSlots(0), 0);

        // Target 3 cannot fit (at most 2 bound holes or 1 usable empty parent),
        // so goal reduces to 2 and reclaims cleanly without backing off.
        coordinator.ReclaimDeviceCapacity();
        EXPECT_GE(host_pool.NumAvailableSlots(0), 2);
        EXPECT_LE(coordinator.GroupPrefixIndex(0).NumEntries(host_pool), 2);
    }

    // Part 1f: One all-cold packed parent under a depleted reserve yields at most
    // (packing - 1) bound holes before emptying into the reserve, so a target of
    // 2 reduces to 1, evicts 1 entry, and accrues no backoff.
    {
        BlockPool device_pool{8, {1, 1}};
        BlockPool host_pool{3, {2, 1}};
        host_pool.SetRetractionParentReserve(1);
        CacheCoordinator coordinator = MakeTestCoordinator(specs, kP, device_pool, &host_pool, /*write_back=*/false,
                                                           /*host_l2=*/false, /*snapshot_pool=*/&host_pool);
        const std::array<std::int64_t, 2> reference{4, 0};
        coordinator.ConfigureEvictionWatermark(reference, /*watermark=*/0.5, /*fraction=*/1.0);

        std::vector<CacheBlockRef> pins;
        for (int i = 0; i < 2; ++i) {
            pins.push_back(host_pool.AcquireBlock(/*group_id=*/0));
            ASSERT_TRUE(pins.back());
        }
        for (std::uint64_t i = 0; i < 2; ++i) {
            CacheBlockRef cold = host_pool.AcquireBlock(/*group_id=*/0);
            ASSERT_TRUE(cold);
            coordinator.GroupPrefixIndex(0).Register(host_pool, cold, KeyOf(0, "hp1f_" + std::to_string(i)), i + 1,
                                                     /*logical_block_index=*/0, CacheBoundaryKind::kEndpoint,
                                                     /*newly_cached=*/nullptr, /*session=*/nullptr);
        }
        CacheBlockRef snap = host_pool.AcquireBlock(/*group_id=*/1, /*allow_reserved_parents=*/true);
        ASSERT_TRUE(snap);
        ASSERT_EQ(host_pool.NumEmptyLcmBlocks(), 0);

        coordinator.ReclaimDeviceCapacity();
        EXPECT_EQ(coordinator.GroupPrefixIndex(0).NumEntries(host_pool), 1);
        EXPECT_EQ(host_pool.NumFreeSlots(0), 1);
        EXPECT_EQ(host_pool.NumEmptyLcmBlocks(), 0);

        // Verify zero backoff accrued: releasing the snapshot lets the very next
        // call reclaim the remaining cold entry immediately to meet target == 2.
        snap = {};
        ASSERT_EQ(host_pool.NumEmptyLcmBlocks(), 1);
        coordinator.ReclaimDeviceCapacity();
        EXPECT_EQ(coordinator.GroupPrefixIndex(0).NumEntries(host_pool), 0);
        EXPECT_EQ(host_pool.NumEmptyLcmBlocks(), 2);
        EXPECT_EQ(host_pool.NumEffectiveEmptyLcmBlocks(), 1);
    }

    // Part 1g: When ordinary FitWhole empties all-cold packed parents into a
    // depleted reserve of 2, PlanHostTierEviction retries with the deferred-emptying
    // walk to reclaim one bound hole per parent (goal == 2) without backoff.
    {
        BlockPool device_pool{8, {1, 1}};
        BlockPool host_pool{4, {2, 1}};
        host_pool.SetRetractionParentReserve(2);
        CacheCoordinator coordinator = MakeTestCoordinator(specs, kP, device_pool, &host_pool, /*write_back=*/false,
                                                           /*host_l2=*/false, /*snapshot_pool=*/&host_pool);
        const std::array<std::int64_t, 2> reference{4, 0};
        coordinator.ConfigureEvictionWatermark(reference, /*watermark=*/0.5, /*fraction=*/1.0);

        for (std::uint64_t i = 0; i < 4; ++i) {
            CacheBlockRef cold = host_pool.AcquireBlock(/*group_id=*/0);
            ASSERT_TRUE(cold);
            coordinator.GroupPrefixIndex(0).Register(host_pool, cold, KeyOf(0, "hp1g_" + std::to_string(i)), i + 1,
                                                     /*logical_block_index=*/0, CacheBoundaryKind::kEndpoint,
                                                     /*newly_cached=*/nullptr, /*session=*/nullptr);
        }
        std::vector<CacheBlockRef> snaps;
        for (int i = 0; i < 2; ++i) {
            snaps.push_back(host_pool.AcquireBlock(/*group_id=*/1, /*allow_reserved_parents=*/true));
            ASSERT_TRUE(snaps.back());
        }
        ASSERT_EQ(host_pool.NumEmptyLcmBlocks(), 0);

        coordinator.ReclaimDeviceCapacity();
        EXPECT_EQ(coordinator.GroupPrefixIndex(0).NumEntries(host_pool), 2);
        EXPECT_EQ(host_pool.NumFreeSlots(0), 2);
        EXPECT_EQ(host_pool.NumEmptyLcmBlocks(), 0);
    }

    // Part 2: Restore() with a HostOnly() shortfall breaks before dropping Device claims,
    // preserving HostOnly() instead of overwriting to {device=true, host=true}.
    {
        BlockPool device_pool{1, {1, 1}};
        BlockPool host_pool{3, {1, 1}};
        CacheCoordinator coordinator = MakeTestCoordinator(specs, kP, device_pool, &host_pool, /*write_back=*/true,
                                                           /*host_l2=*/true, /*snapshot_pool=*/&host_pool);

        std::vector<BlockTable> req(specs.size());
        const auto res = AdmitForTest(coordinator, req, /*num_tokens=*/2);
        ASSERT_TRUE(res.has_value());
        const std::vector<std::string> hashes{"p0"};
        CacheCompletedBlocksForTest(coordinator, req, hashes, res->access_epoch, /*first_new_prefix_page=*/0,
                                    /*num_computed_tokens=*/2, CacheBoundaryKind::kEndpoint,
                                    /*stream_completed_to_host=*/false, /*publish_state=*/false);
        StoreHostL2(coordinator, host_pool, /*group_id=*/1, "p0", res->access_epoch);

        CacheBlockRef host_l2_pin = coordinator.GroupPrefixIndex(1).Find(host_pool, KeyOf(1, "p0"));
        ASSERT_TRUE(host_l2_pin);
        std::vector<std::vector<ImageSlot>> host_cached_slots(specs.size());
        host_cached_slots[1].push_back(ImageSlot{.slot_index = 0,
                                                 .block = std::move(host_l2_pin),
                                                 .key = KeyOf(1, "p0"),
                                                 .logical_block_index = 0,
                                                 .boundary_kind = CacheBoundaryKind::kEndpoint});
        const auto taken = coordinator.TakeImage(req, /*num_tokens=*/2, host_cached_slots);
        ASSERT_TRUE(taken.has_value());
        coordinator.Free(req);

        // Pin Device "p0" so claiming it succeeds (0 Device blocks needed) while dropping claims fails on Device.
        CacheBlockRef device_pin = coordinator.AcquireDeviceCachedBlock(KeyOf(1, "p0"));
        ASSERT_TRUE(device_pin);
        // Pin the last remaining Host parent so Host reserve demand fails.
        CacheBlockRef host_pin = host_pool.AcquireBlock(/*group_id=*/0);
        ASSERT_TRUE(host_pin);
        ASSERT_EQ(device_pool.NumEmptyLcmBlocks(), 0);
        ASSERT_EQ(host_pool.NumEmptyLcmBlocks(), 0);

        std::vector<BlockTable> restored(specs.size());
        std::vector<GroupDemand> restore_demands{
            GroupDemand{.table = &restored[0], .extent = DenseGrowth{.num_tokens = 0}, .reserve_tokens = 2},
            GroupDemand{.table = &restored[1], .extent = DenseGrowth{.num_tokens = 0}, .reserve_tokens = 0},
        };
        const AdmissionOutcome outcome =
            coordinator.Restore(taken->image, restore_demands, /*copy_in_point=*/std::nullopt, res->access_epoch);
        const auto* shortfall = std::get_if<AdmissionShortfall>(&outcome);
        ASSERT_NE(shortfall, nullptr);
        EXPECT_FALSE(shortfall->device);
        EXPECT_TRUE(shortfall->host);
        EXPECT_TRUE(shortfall->HostOnly());
    }
}

TEST(UnifiedHostPoolTest, PrefillRoleHostBlockedPromptPreservesPartialOrderAndCachedPrefixes) {
    SchedulerConfig cfg;
    cfg.role = Role::kP;
    cfg.prefix_granularity = 4;
    cfg.max_scheduled_tokens = 8;
    cfg.prefill_chunk_yield_tokens = 4;
    cfg.max_batch_size = 4;
    cfg.max_resident_requests = 4;
    cfg.device_allocator.total_pages = 33;
    cfg.host_allocator.total_pages = 7;  // 6 usable parents (24 Host slots)
    cfg.snapshot_allocator.total_pages = 1;
    cfg.disable_l2_cache = true;
    cfg.disable_prefix_cache = false;
    cfg.cache_groups = {HostGroupCfg("host_full", 1, 25)};
    cfg.host_group_packing = {4};
    Scheduler scheduler{cfg};

    const auto submit_p = [&](const std::string& id, std::vector<std::int32_t> tokens) {
        scheduler.SubmitRequests({Req(id, std::move(tokens), 1)});
        scheduler.Advance(ExecutionEvent{}.With(pd::BootstrappedEvent{id}));
    };
    const auto land_p = [&](const ExecutionPlan& plan, std::int32_t token) {
        const ForwardBatch* batch = FindForwardBatch(plan);
        if (batch == nullptr || batch->request_ids.empty()) return;
        ExecutionEvent ev;
        for (std::size_t i = 0; i < batch->request_ids.size(); ++i) {
            const bool done = i >= batch->extend_prefix_lens.size() ||
                              batch->extend_prefix_lens[i] + batch->input_lengths[i] == batch->prefill_lengths[i];
            ev.With(
                forward::ExtendResult{.request_id = batch->request_ids[i],
                                      .tokens = done ? std::vector<std::int32_t>{token} : std::vector<std::int32_t>{}});
        }
        scheduler.Advance(ev);
    };

    // Seed a 4-token cached prefix occupying Parent 1, then PD-ACK so it is wholly unpinned.
    submit_p("seed", {10, 11, 12, 13});
    ExecutionPlan p_seed = scheduler.NextExecutionPlan(DefaultPlanOptions());
    ASSERT_NE(FindForwardBatch(p_seed), nullptr);
    land_p(p_seed, 1);
    ASSERT_TRUE(scheduler.NextExecutionPlan(DefaultPlanOptions()).remote_decode.has_value());
    scheduler.Advance(ExecutionEvent{}.With(pd::SucceededEvent{"seed"}));
    ASSERT_EQ(scheduler.HostPoolFreeBlocks(), 5);

    // Pin 4 full parents with completed prefill W awaiting PD ACK, leaving Parent 1 + 1 empty parent.
    submit_p("W", MakeTokens(15, 500));
    for (int step = 0; step < 3; ++step) {
        ExecutionPlan pw = scheduler.NextExecutionPlan(DefaultPlanOptions());
        land_p(pw, 10 + step);
        if (pw.remote_decode.has_value()) break;
    }
    ASSERT_EQ(scheduler.HostPoolFreeBlocks(), 1);

    // Partial X fills the last empty parent; Y blocks on Host capacity; Z sits behind Y.
    // Prefill role must NOT compact/evict Parent 1 or admit Z after partial X.
    submit_p("X", MakeTokens(12, 100));
    submit_p("Y", {200, 201, 202, 203});
    submit_p("Z", {300});
    ExecutionPlan p_round = scheduler.NextExecutionPlan(DefaultPlanOptions());
    const ForwardBatch* fb = FindForwardBatch(p_round);
    ASSERT_NE(fb, nullptr);
    ASSERT_EQ(fb->request_ids, (std::vector<std::string>{"X"}));
    EXPECT_LT(fb->extend_prefix_lens[0] + fb->input_lengths[0], fb->prefill_lengths[0]);
    EXPECT_TRUE(p_round.pages_to_copy["host_full"].empty());
    EXPECT_TRUE(SchedulerInvariantViolations(scheduler).empty());

    land_p(p_round, 20);
    ExecutionEvent cleanup;
    for (const auto& id : {"X", "Y", "Z"}) cleanup.With(forward::Abort{id});
    cleanup.With(pd::SucceededEvent{"W"});
    scheduler.Advance(cleanup);
    (void)scheduler.NextExecutionPlan(DefaultPlanOptions());
    submit_p("hit", {10, 11, 12, 13, 14});
    ExecutionPlan p_hit = scheduler.NextExecutionPlan(DefaultPlanOptions());
    const ForwardBatch* hit_fb = FindForwardBatch(p_hit);
    ASSERT_NE(hit_fb, nullptr);
    EXPECT_EQ(hit_fb->extend_prefix_lens[0], 4);
    EXPECT_TRUE(SchedulerInvariantViolations(scheduler).empty());
}

TEST(UnifiedHostPoolTest, CompactHostParentsLeavesWhollyUnpinnedPrefixesIntactWhenNoPinnedCanConsolidate) {
    const std::vector<CacheGroupSpec> specs{HostFullSpec(2)};
    BlockPool device_pool{4, {1}};
    BlockPool host_pool{2, {2}};
    CacheCoordinator coordinator = MakeTestCoordinator(specs, 2, device_pool, &host_pool);
    PrefixCacheIndex& host_index = coordinator.GroupPrefixIndex(0);

    CacheBlockRef cached = host_pool.AcquireBlock(0);
    ASSERT_TRUE(cached);
    host_index.Register(host_pool, cached, KeyOf(0, "reusable_prefix"), /*access_epoch=*/1, /*logical_block_index=*/0,
                        CacheBoundaryKind::kEndpoint, /*newly_cached=*/nullptr, /*session=*/nullptr);
    cached.reset();

    std::vector<BlockTable> live_tables(1);
    std::vector<std::vector<CacheBlockRef>> live_copy_ins(1);
    CacheBlockRef spacer = host_pool.AcquireBlockAt(0, CacheBlockLocation{.lcm_block_id = 1, .slot_index = 1});
    ASSERT_TRUE(spacer);
    ASSERT_TRUE(AdmitForTest(coordinator, live_tables, /*num_tokens=*/4).has_value());
    spacer.reset();

    HostCompactor compactor{coordinator};
    const auto empty_res = compactor.CompactParents({}, /*parents_needed=*/1);
    EXPECT_EQ(empty_res.parents_freed, 0);
    EXPECT_TRUE(empty_res.copies[0].empty());
    EXPECT_TRUE(host_index.LocationOf(host_pool, KeyOf(0, "reusable_prefix")).has_value());

    const std::array targets{MakeCompactTarget(1, live_tables, live_copy_ins)};
    const auto no_move_res = compactor.CompactParents(targets, /*parents_needed=*/1);
    EXPECT_EQ(no_move_res.parents_freed, 0);
    EXPECT_TRUE(no_move_res.copies[0].empty());
    EXPECT_TRUE(host_index.LocationOf(host_pool, KeyOf(0, "reusable_prefix")).has_value());

    coordinator.Free(live_tables);
    host_index.Invalidate(host_pool);
}

TEST(UnifiedHostPoolTest, HostCompactCopyInReservationRebindsWithoutCopy) {
    CacheGroupSpec host_spec = HostFullSpec(/*grain=*/4);
    host_spec.cache_blocks_per_lcm_block = 4;
    host_spec.shard_count = 2;
    const std::vector<CacheGroupSpec> specs{host_spec};
    const std::vector<std::string> group_names{"host_full"};
    BlockPool device_pool{4, {4}};
    BlockPool host_pool{2, {4}};
    CacheCoordinator coordinator = MakeTestCoordinator(specs, /*prefix_granularity=*/4, device_pool, &host_pool);

    // Bind Parent 1 with an external pin on slot 3 (bucket 1) and spacer on slot 2 (bucket 0).
    std::vector<CacheBlockRef> setup = host_pool.AcquireBlocksInBuckets(0, std::array<std::int32_t, 4>{0, 1, 0, 1});
    ASSERT_EQ(setup.size(), 4u);
    setup[0].reset();
    setup[1].reset();
    CacheBlockRef spacer_b0 = std::move(setup[2]);
    CacheBlockRef external_pin_b1 = std::move(setup[3]);

    std::vector<BlockTable> tables(1);
    std::vector<GroupDemand> init_demands{
        GroupDemand{.table = &tables[0], .extent = DenseGrowth{.num_tokens = 6}, .reserve_tokens = 0},
    };
    AdmissionOutcome init_out = coordinator.Admit(coordinator.Prober().ProbePrefix({}), init_demands, RequestProgress{},
                                                  {}, CopyInPoint{.tokens = 6}, std::nullopt, {}, {});
    auto* init_res = std::get_if<AdmissionResult>(&init_out);
    ASSERT_NE(init_res, nullptr);
    const std::uint64_t init_epoch = init_res->access_epoch;
    std::vector<std::vector<CacheBlockRef>> copy_ins = std::move(init_res->copy_in_blocks);
    ASSERT_EQ(copy_ins[0].size(), 1u);
    ASSERT_EQ(tables[0].Blocks()[1]->Location(), (CacheBlockLocation{.lcm_block_id = 1, .slot_index = 0}));
    ASSERT_EQ(copy_ins[0][0]->Location(), (CacheBlockLocation{.lcm_block_id = 2, .slot_index = 0}));

    // Release spacer_b0 to expose (1, 2) [bucket 0]; Parent 2 holds only the unused copy-in reservation.
    spacer_b0.reset();
    const std::array targets{MakeCompactTarget(1, tables, copy_ins)};
    const auto compacted = HostCompactor{coordinator}.CompactParents(targets, /*parents_needed=*/1);
    EXPECT_EQ(compacted.parents_freed, 1);
    EXPECT_EQ(host_pool.NumEmptyLcmBlocks(), 1);
    EXPECT_TRUE(compacted.copies[0].empty());
    EXPECT_TRUE(compacted.compacted_request_slots.empty());
    ASSERT_TRUE(copy_ins[0][0]);
    const CacheBlockLocation moved_ci_loc = copy_ins[0][0]->Location();
    EXPECT_EQ(moved_ci_loc, (CacheBlockLocation{.lcm_block_id = 1, .slot_index = 2}));
    EXPECT_EQ(coordinator.Allocator(0).BucketOf(moved_ci_loc),
              coordinator.Allocator(0).BucketOf(tables[0].Blocks()[1]->Location()));
    const std::int32_t moved_ci_page = host_pool.ResolveCacheBlockId(0, moved_ci_loc);
    const std::uint64_t moved_ci_gen = copy_ins[0][0]->Generation();
    const std::int32_t published_tail_page = host_pool.ResolveCacheBlockId(0, tables[0].Blocks()[1]->Location());

    // Spend the moved reservation in the same plan (OwnerTail::kCopiedIn).
    ExecutionPlan plan;
    PendingHostCopies host_copies{1};
    const std::vector<std::int32_t> tokens{10, 11, 12, 13, 14, 15};
    const std::vector<std::string> hashes{"h_page0"};
    const RequestProgress progress{
        .completed_pages = CompletedPages{.tokens = tokens,
                                          .prefix_hashes = hashes,
                                          .first_new_prefix_page = 0,
                                          .tail = TailPublication{.tail_tokens = 2, .hash = ContentHash{"h_tail"}},
                                          .owner_tail = OwnerTail::kCopiedIn,
                                          .publish_state = false,
                                          .boundary_kind = CacheBoundaryKind::kEndpoint},
        .num_computed_tokens = 6,
    };
    std::vector<GroupDemand> decode_demands{
        GroupDemand{.table = &tables[0], .extent = DenseGrowth{.num_tokens = 1}, .reserve_tokens = 0},
    };
    const AdmissionOutcome decode_out = coordinator.Admit(coordinator.Prober().ProbePrefix({}), decode_demands,
                                                          progress, copy_ins, std::nullopt, init_epoch, {}, {});
    const auto* decode_res = std::get_if<AdmissionResult>(&decode_out);
    ASSERT_NE(decode_res, nullptr);
    EXPECT_TRUE(copy_ins[0].empty());
    EXPECT_EQ(tables[0].Blocks()[1]->Location(), moved_ci_loc);
    EXPECT_EQ(tables[0].Blocks()[1]->Generation(), moved_ci_gen);

    RecordAdmittedPages(plan, host_copies, group_names, coordinator.Store(), decode_demands, *decode_res);
    EXPECT_TRUE(host_copies.Flush(plan, group_names));
    EXPECT_EQ(plan.pages_to_copy["host_full"],
              (std::vector<std::pair<std::int32_t, std::int32_t>>{{published_tail_page, moved_ci_page}}));

    coordinator.Free(tables);
    external_pin_b1.reset();
    ASSERT_TRUE(coordinator.ClearCache());
}

TEST(UnifiedHostPoolTest, RestoreHostCompactRebindsCopyInReservationSpentInSamePlan) {
    Scheduler scheduler{MakeFusedHostConfig({
        .max_scheduled_tokens = 128,
        .device_total_pages = 17,
        .host_total_pages = 31,  // 30 usable Host parents
        .disable_prefix_cache = false,
        .force_retraction_interval = 3,
        .cache_groups = {HostGroupCfg("host_a", /*grain=*/2, /*total_pages=*/31),
                         HostGroupCfg("host_b", /*grain=*/4, /*total_pages=*/241), StateGroupCfg("state", 17)},
        .host_group_packing = {1, 8, 1},
    })};

    // Rounds 1-2: prefill and first decode of r_ret (29 computed tokens -> partial host_a/host_b tail).
    scheduler.SubmitRequests({Req("r_ret", MakeTokens(28, 10), /*max_new=*/0)});
    (void)RunStep(scheduler, DefaultPlanOptions(), {}, 1);
    (void)RunStep(scheduler, DefaultPlanOptions(), {}, 2);

    // Round 3: force-retract r_ret, prefill r_prefill_done (2/8 sparse host_b parent with CopyInPoint)
    // and r_s1 (4/8 denser host_b parent), exhausting all 30 Host parents.
    scheduler.SubmitRequests(
        {Req("r_prefill_done", {200, 201}, /*max_new=*/2), Req("r_s1", MakeTokens(12, 300), /*max_new=*/0)});
    const ExecutionPlan p3 = scheduler.NextExecutionPlan(DefaultPlanOptions());
    const SnapshotStoreBatch* snap = FindSnapshotStore(p3);
    ASSERT_NE(snap, nullptr);
    const ForwardBatch* fb3 = FindForwardBatch(p3);
    ASSERT_NE(fb3, nullptr);
    const std::int32_t prefill_tail_page = fb3->block_tables.at("host_b").AbsoluteRows()[0];
    CompleteBatchForTest(scheduler, p3, {}, /*token=*/3);
    AckSnapshots(scheduler, snap->op_ids);

    const BlockPool* host_pool = SchedulerTestAccess::Coordinator(scheduler).Store().HostPool();
    ASSERT_EQ(scheduler.HostPoolFreeBlocks(), 0);
    std::int32_t dense_parent_id = 0;
    std::int32_t old_ci_page = 0;
    for (std::int32_t pid = 1; pid <= host_pool->NumLcmBlocks(); ++pid) {
        if (host_pool->BoundGroup(pid) != 1u) continue;
        if (host_pool->OccupiedCount(pid) == 2) {
            for (const CacheBlockLocation loc : host_pool->OccupiedLocations(pid)) {
                const std::int32_t page = host_pool->ResolveCacheBlockId(1u, loc);
                if (page != prefill_tail_page) old_ci_page = page;
            }
        } else if (host_pool->OccupiedCount(pid) == 4) {
            dense_parent_id = pid;
        }
    }
    ASSERT_GT(dense_parent_id, 0);
    ASSERT_GT(old_ci_page, 0);

    // Round 4: restore compacts sparse parent into dense_parent_id, rebinding copy_in without copy,
    // and r_prefill_done's first decode spends the moved reservation in the same plan.
    const ExecutionPlan p4 = scheduler.NextExecutionPlan(DefaultPlanOptions());
    const SnapshotRestoreBatch* rest = FindRestore(p4);
    ASSERT_NE(rest, nullptr);
    EXPECT_EQ(rest->request_ids, (std::vector<std::string>{"r_ret"}));
    const ForwardBatch* fb4 = FindForwardBatch(p4);
    ASSERT_NE(fb4, nullptr);
    const auto pd_it = std::ranges::find(fb4->request_ids, "r_prefill_done");
    ASSERT_NE(pd_it, fb4->request_ids.end());
    const std::size_t pd_idx = static_cast<std::size_t>(pd_it - fb4->request_ids.begin());
    const auto& host_b_rows4 = fb4->block_tables.at("host_b");
    const std::int32_t decode_tail_page = host_b_rows4.AbsoluteRows()[pd_idx * host_b_rows4.Columns() + 0];
    EXPECT_NE(decode_tail_page, prefill_tail_page);
    EXPECT_NE(decode_tail_page, old_ci_page);
    const auto& pd_tables = SchedulerTestAccess::RequestBlockTables(scheduler, "r_prefill_done");
    ASSERT_FALSE(pd_tables[1].Blocks().empty());
    EXPECT_EQ(pd_tables[1].Blocks()[0]->Location().lcm_block_id, dense_parent_id);

    const auto& host_b_copies = p4.pages_to_copy.at("host_b");
    std::size_t writes_to_ci = 0;
    for (const auto& [src, dst] : host_b_copies) {
        EXPECT_EQ(std::ranges::count(host_b_copies, dst, &std::pair<std::int32_t, std::int32_t>::second), 1);
        if (dst == decode_tail_page) {
            ++writes_to_ci;
            EXPECT_EQ(src, prefill_tail_page);
        }
    }
    EXPECT_EQ(writes_to_ci, 1u);
    EXPECT_TRUE(SchedulerInvariantViolations(scheduler).empty());

    AckRestores(scheduler, rest->op_ids);
    CompleteBatchForTest(scheduler, p4, /*finish_ids=*/{"r_prefill_done", "r_s1"}, /*token=*/4);
    (void)RunStep(scheduler, DefaultPlanOptions(), {"r_ret"}, 5);
    (void)scheduler.NextExecutionPlan(DefaultPlanOptions());
    ExpectClearCacheClean(scheduler);
}

TEST(UnifiedHostPoolTest, DepletedReserveRestoreSkipsHostCompactSoDecodeProceeds) {
    const auto make_cfg = [](std::int32_t host_total_pages, std::int32_t force_interval, std::int32_t max_tokens = 64) {
        return MakeFusedHostConfig({
            .max_scheduled_tokens = max_tokens,
            .host_total_pages = host_total_pages,
            .retraction_parent_reserve = 1,
            .force_retraction_interval = force_interval,
            .cache_groups = {HostGroupCfg("host_full", /*grain=*/4, (host_total_pages - 1) * 2 + 1),
                             StateGroupCfg("state", /*total_pages=*/9)},
            .host_group_packing = {2, 1},
        });
    };

    // 1) Restore under depleted reserve (empty=0 < reserve=1) skips HostCompact on the sole
    // unsharded Host-primary group so r_q1/r_q2 proceed using the 2 preserved bound holes.
    {
        Scheduler scheduler{make_cfg(/*host_total_pages=*/6, /*force_interval=*/3)};
        scheduler.SubmitRequests(
            {Req("r_ret", MakeTokens(6, 10)), Req("r_q1", MakeTokens(10, 100)), Req("r_q2", {200, 201})});
        (void)RunStep(scheduler, DefaultPlanOptions(), {}, 1);
        (void)RunStep(scheduler, DefaultPlanOptions(), {}, 2);
        scheduler.Advance(ExecutionEvent{}.With(
            forward::UpdateReserveNumTokens{.request_id = "r_ret", .reserve_num_tokens_in_next_schedule_event = 12}));
        const ExecutionPlan p3 = scheduler.NextExecutionPlan(DefaultPlanOptions());
        const SnapshotStoreBatch* snap = FindSnapshotStore(p3);
        ASSERT_NE(snap, nullptr);
        CompleteBatchForTest(scheduler, p3, {}, 3);
        AckSnapshots(scheduler, snap->op_ids);
        ASSERT_EQ(scheduler.HostPoolFreeBlocks(), 0);

        const ExecutionPlan p4 = scheduler.NextExecutionPlan(DefaultPlanOptions());
        EXPECT_TRUE(p4.aborts.empty());
        EXPECT_EQ(FindRestore(p4), nullptr);
        EXPECT_TRUE(p4.pages_to_copy.at("host_full").empty());
        EXPECT_TRUE(p4.host_compacted_request_slots.empty());
        const ForwardBatch* fb4 = FindForwardBatch(p4);
        ASSERT_NE(fb4, nullptr);
        EXPECT_EQ(fb4->request_ids, (std::vector<std::string>{"r_q1", "r_q2"}));
        EXPECT_TRUE(SchedulerInvariantViolations(scheduler).empty());

        CompleteBatchForTest(scheduler, p4, /*finish_ids=*/{"r_q1", "r_q2"}, 4);
        (void)StepExpectRestore(scheduler, DefaultPlanOptions(), "r_ret");
        (void)RunStep(scheduler, DefaultPlanOptions(), {"r_ret"}, 5);
        (void)scheduler.NextExecutionPlan(DefaultPlanOptions());
        ExpectClearCacheClean(scheduler);
    }

    // 2) Snapshot retraction (`allow_reserved_parents = true`) MUST still compact under depleted reserve.
    {
        Scheduler scheduler{make_cfg(/*host_total_pages=*/5, /*force_interval=*/1)};
        scheduler.SubmitRequests({Req("r1", {1}), Req("r2", {101}), Req("r3", {201})});
        (void)RunStep(scheduler, DefaultPlanOptions(), {}, 1);
        (void)RunStep(scheduler, DecodePlanOptions(), {}, 2);
        const ExecutionPlan p3 = scheduler.NextExecutionPlan(DecodePlanOptions());
        const SnapshotStoreBatch* snap1 = FindSnapshotStore(p3);
        ASSERT_NE(snap1, nullptr);
        CompleteBatchForTest(scheduler, p3, {}, 3);
        ASSERT_EQ(scheduler.HostPoolFreeBlocks(), 0);

        const ExecutionPlan p4 = scheduler.NextExecutionPlan(DecodePlanOptions());
        EXPECT_TRUE(p4.aborts.empty());
        EXPECT_FALSE(p4.pages_to_copy.at("host_full").empty());
        const SnapshotStoreBatch* snap2 = FindSnapshotStore(p4);
        ASSERT_NE(snap2, nullptr);
        EXPECT_EQ(snap2->request_ids, (std::vector<std::string>{"r2"}));
        EXPECT_TRUE(SchedulerInvariantViolations(scheduler).empty());

        AckSnapshots(scheduler, snap1->op_ids);
        AckSnapshots(scheduler, snap2->op_ids);
        CompleteBatchForTest(scheduler, p4, /*finish_ids=*/{"r3"}, 4);
        scheduler.Advance(ExecutionEvent{}.With(forward::Abort{"r1"}).With(forward::Abort{"r2"}));
        (void)scheduler.NextExecutionPlan(DecodePlanOptions());
        ExpectClearCacheClean(scheduler);
    }

    // 3) Ordinary admission capacity recovery (`allow_reserved_parents = false`) also skips HostCompact.
    {
        Scheduler scheduler{make_cfg(/*host_total_pages=*/5, /*force_interval=*/5, /*max_tokens=*/4)};
        scheduler.SubmitRequests({Req("r_ret", {1, 2, 3, 4})});
        (void)RunStep(scheduler, DefaultPlanOptions(), {}, 1);
        scheduler.SubmitRequests({Req("r_q1", {101})});
        (void)RunStep(scheduler, DefaultPlanOptions(), {}, 2);
        (void)RunStep(scheduler, DecodePlanOptions(), {}, 3);
        scheduler.SubmitRequests({Req("r_p", MakeTokens(8, 200))});
        StepSingleExtend(scheduler, DefaultPlanOptions(), "r_p", {});
        const ExecutionPlan p5 = scheduler.NextExecutionPlan(DecodePlanOptions());
        const SnapshotStoreBatch* snap = FindSnapshotStore(p5);
        ASSERT_NE(snap, nullptr);
        CompleteBatchForTest(scheduler, p5, {}, 4);
        ASSERT_EQ(scheduler.HostPoolFreeBlocks(), 0);

        scheduler.Advance(ExecutionEvent{}.With(
            forward::UpdateReserveNumTokens{.request_id = "r_q1", .reserve_num_tokens_in_next_schedule_event = 12}));
        const ExecutionPlan p6 = scheduler.NextExecutionPlan(DecodePlanOptions());
        EXPECT_TRUE(p6.pages_to_copy.at("host_full").empty());
        EXPECT_TRUE(p6.host_compacted_request_slots.empty());
        ASSERT_EQ(p6.aborts.size(), 1u);
        EXPECT_EQ(p6.aborts.front().request_id, "r_ret");
        EXPECT_TRUE(SchedulerInvariantViolations(scheduler).empty());

        AckSnapshots(scheduler, snap->op_ids);
        CompleteBatchForTest(scheduler, p6, /*finish_ids=*/{"r_q1"}, 5);
        scheduler.Advance(ExecutionEvent{}.With(forward::Abort{"r_p"}));
        (void)scheduler.NextExecutionPlan(DecodePlanOptions());
        ExpectClearCacheClean(scheduler);
    }
}

TEST(UnifiedHostPoolTest, CompactHostParentsForDemandChecksReserveLostHolesCrossGroupDonationAndGoal) {
    const std::vector<CacheGroupSpec> specs{HostFullSpec(2), HostFullSpec(2), HostFullSpec(2)};
    BlockPool device_pool{8, {1, 1, 1}};
    BlockPool host_pool{5, {2, 1, 2}};
    CacheCoordinator coordinator = MakeTestCoordinator(specs, 2, device_pool, &host_pool, /*write_back=*/false,
                                                       /*host_l2=*/false, /*snapshot_pool=*/&host_pool);
    coordinator.SetHostAffinityThresholdPages(1);

    std::vector<BlockTable> t1(3), t2(3);
    std::vector<std::vector<CacheBlockRef>> ci1(3), ci2(3);
    ASSERT_TRUE(AdmitForTest(coordinator, t1, /*num_tokens=*/2).has_value());
    auto a2 = host_pool.AcquireBlocksWithAffinity(0, 1, {}, {.spare_empty_parents = 2, .open_dedicated = true});
    auto c2 = host_pool.AcquireBlocksWithAffinity(2, 1, {}, {.spare_empty_parents = 1, .open_dedicated = true});
    ASSERT_EQ(a2.size(), 1u);
    ASSERT_EQ(c2.size(), 1u);
    t2[0] = BlockTable::FromBlocks(0, std::move(a2), 0);
    t2[2] = BlockTable::FromBlocks(2, std::move(c2), 0);
    ASSERT_EQ(host_pool.NumEmptyLcmBlocks(), 0);
    host_pool.SetRetractionParentReserve(1);

    const std::array targets{MakeCompactTarget(1, t1, ci1), MakeCompactTarget(2, t2, ci2)};
    HostCompactor compactor{coordinator};

    // 1) Lost-holes check: vacating A destroys the 2 holes A needs; C alone is absorbed by reserve=1.
    const auto skipped_lost_holes = compactor.CompactForDemand(
        targets, MakeDemands({2, 1, 0}), {}, /*allow_reserved_parents=*/false, HostCompactor::Goal::kReduceShortfall);
    EXPECT_EQ(skipped_lost_holes.parents_freed, 0);
    EXPECT_EQ(host_pool.NumFreeSlots(0), 2);
    EXPECT_EQ(host_pool.NumFreeSlots(2), 2);

    // 2) Goal::kEliminateShortfall skips when A+C only reduce shortfall (2 -> 1 > 0).
    const auto skipped_partial =
        compactor.CompactForDemand(targets, MakeDemands({0, 2, 0}), {}, /*allow_reserved_parents=*/false,
                                   HostCompactor::Goal::kEliminateShortfall);
    EXPECT_EQ(skipped_partial.parents_freed, 0);
    EXPECT_EQ(host_pool.NumEmptyLcmBlocks(), 0);

    // 3) Cross-group donation: A+C free 2 parents -> 1 refills reserve, 1 satisfies B's 1-parent demand.
    const auto committed =
        compactor.CompactForDemand(targets, MakeDemands({0, 1, 0}), {}, /*allow_reserved_parents=*/false,
                                   HostCompactor::Goal::kEliminateShortfall);
    EXPECT_EQ(committed.parents_freed, 2);
    EXPECT_EQ(host_pool.NumEmptyLcmBlocks(), 2);
    EXPECT_EQ(host_pool.NumEffectiveEmptyLcmBlocks(), 1);
    EXPECT_EQ(committed.copies[0].size(), 1u);
    EXPECT_EQ(committed.copies[2].size(), 1u);

    coordinator.Free(t1);
    coordinator.Free(t2);

    // 4) Densest-parent fallback: P0 has 2 live + 2 evictable, P1 and P2 each
    // have 1 movable + 3 free. When group B needs 2 empty parents under
    // Goal::kEliminateShortfall, compaction must evict P0's 2 cached entries
    // and pack both P1 and P2 into P0 instead of moving P2 into P1's free slot.
    {
        const std::vector<CacheGroupSpec> fallback_specs{HostFullSpec(2), HostFullSpec(2)};
        BlockPool fb_dev{8, {1, 1}};
        BlockPool fb_host{3, {4, 1}};
        CacheCoordinator fb_coord = MakeTestCoordinator(fallback_specs, 2, fb_dev, &fb_host, /*write_back=*/false,
                                                        /*host_l2=*/false, /*snapshot_pool=*/&fb_host);

        auto p0_live = fb_host.AcquireBlocks(0, 2);
        auto p0_evict = fb_host.AcquireBlocks(0, 2);
        ASSERT_EQ(p0_live.size(), 2u);
        ASSERT_EQ(p0_evict.size(), 2u);
        const std::int32_t p0_id = p0_live[0]->Location().lcm_block_id;
        ASSERT_EQ(p0_evict[0]->Location().lcm_block_id, p0_id);
        ASSERT_EQ(p0_evict[1]->Location().lcm_block_id, p0_id);
        fb_coord.GroupPrefixIndex(0).Register(fb_host, p0_evict[0], KeyOf(0, "p0_evict_0"), 1, 0,
                                              CacheBoundaryKind::kChunk, nullptr, nullptr);
        fb_coord.GroupPrefixIndex(0).Register(fb_host, p0_evict[1], KeyOf(0, "p0_evict_1"), 1, 1,
                                              CacheBoundaryKind::kChunk, nullptr, nullptr);
        p0_evict.clear();

        auto p1_blk = fb_host.AcquireBlocksWithAffinity(0, 1, {}, {.spare_empty_parents = 2, .open_dedicated = true});
        auto p2_blk = fb_host.AcquireBlocksWithAffinity(0, 1, {}, {.spare_empty_parents = 1, .open_dedicated = true});
        ASSERT_EQ(p1_blk.size(), 1u);
        ASSERT_EQ(p2_blk.size(), 1u);
        ASSERT_NE(p1_blk[0]->Location().lcm_block_id, p0_id);
        ASSERT_NE(p2_blk[0]->Location().lcm_block_id, p0_id);
        ASSERT_NE(p1_blk[0]->Location().lcm_block_id, p2_blk[0]->Location().lcm_block_id);
        ASSERT_EQ(fb_host.NumEmptyLcmBlocks(), 0);

        std::vector<BlockTable> bt0(2), bt1(2), bt2(2);
        bt0[0] = BlockTable::FromBlocks(0, std::move(p0_live), 0);
        bt1[0] = BlockTable::FromBlocks(0, std::move(p1_blk), 0);
        bt2[0] = BlockTable::FromBlocks(0, std::move(p2_blk), 0);
        std::vector<std::vector<CacheBlockRef>> ci0(2), ci1(2), ci2(2);
        const std::array fb_targets{MakeCompactTarget(1, bt0, ci0), MakeCompactTarget(2, bt1, ci1),
                                    MakeCompactTarget(3, bt2, ci2)};

        const auto res = HostCompactor{fb_coord}.CompactForDemand(fb_targets, MakeDemands({0, 2}), {},
                                                                  /*allow_reserved_parents=*/false,
                                                                  HostCompactor::Goal::kEliminateShortfall);
        EXPECT_EQ(res.parents_freed, 2);
        EXPECT_EQ(res.copies[0].size(), 2u);
        EXPECT_EQ(fb_host.NumEmptyLcmBlocks(), 2);
        EXPECT_EQ(bt1[0].Blocks()[0]->Location().lcm_block_id, p0_id);
        EXPECT_EQ(bt2[0].Blocks()[0]->Location().lcm_block_id, p0_id);
        EXPECT_EQ(fb_host.OccupiedCount(p0_id), 4);
        EXPECT_FALSE(fb_coord.GroupPrefixIndex(0).Contains(fb_host, KeyOf(0, "p0_evict_0")));
        EXPECT_FALSE(fb_coord.GroupPrefixIndex(0).Contains(fb_host, KeyOf(0, "p0_evict_1")));

        fb_coord.Free(bt0);
        fb_coord.Free(bt1);
        fb_coord.Free(bt2);
        ASSERT_TRUE(fb_coord.ClearCache());
    }
}

TEST(UnifiedHostPoolTest, CompactHostParentsForDemandExcludesProtectedHostPrefixHits) {
    // Part A: Coordinator-level exclusion of both protected Host-primary and Host-L2 parents.
    {
        const std::vector<CacheGroupSpec> specs{HostFullSpec(2), HostFullSpec(2), DeviceFullSpec(2, 1)};
        BlockPool device_pool{8, {1, 1, 1}};
        BlockPool host_pool{4, {2, 1, 1}};
        CacheCoordinator coordinator = MakeTestCoordinator(specs, 2, device_pool, &host_pool, /*write_back=*/false,
                                                           /*host_l2=*/true, /*snapshot_pool=*/&host_pool);

        CacheBlockRef b_host = host_pool.AcquireBlock(1);
        const CacheBlockLocation loc_host_primary = b_host->Location();
        coordinator.GroupPrefixIndex(1).Register(host_pool, b_host, KeyOf(1, "protected_host_primary"), 1, 0,
                                                 CacheBoundaryKind::kChunk, nullptr, nullptr);
        b_host.reset();

        CacheBlockRef b_l2 = host_pool.AcquireBlock(2);
        const CacheBlockLocation loc_host_l2 = b_l2->Location();
        coordinator.GroupPrefixIndex(2).Register(host_pool, b_l2, KeyOf(2, "protected_host_l2"), 1, 0,
                                                 CacheBoundaryKind::kChunk, nullptr, nullptr);
        b_l2.reset();

        auto g0_p1 = host_pool.AcquireBlocksWithAffinity(0, 1, {}, {.spare_empty_parents = 2, .open_dedicated = true});
        auto g0_p2 = host_pool.AcquireBlocksWithAffinity(0, 1, {}, {.spare_empty_parents = 1, .open_dedicated = true});
        ASSERT_NE(g0_p1[0]->Location().lcm_block_id, g0_p2[0]->Location().lcm_block_id);

        std::vector<BlockTable> t1(3), t2(3);
        t1[0] = BlockTable::FromBlocks(0, std::move(g0_p1), 0);
        t2[0] = BlockTable::FromBlocks(0, std::move(g0_p2), 0);
        std::vector<std::vector<CacheBlockRef>> ci1(3), ci2(3);
        const std::array targets{MakeCompactTarget(1, t1, ci1), MakeCompactTarget(2, t2, ci2)};
        HostCompactor compactor{coordinator};
        const auto demand_g1 = MakeDemands({0, 1, 0});

        EXPECT_EQ(compactor
                      .CompactForDemand(targets, demand_g1, std::array{loc_host_primary},
                                        /*allow_reserved_parents=*/false, HostCompactor::Goal::kReduceShortfall)
                      .parents_freed,
                  0);
        const auto compacted =
            compactor.CompactForDemand(targets, demand_g1, std::array{loc_host_primary, loc_host_l2},
                                       /*allow_reserved_parents=*/false, HostCompactor::Goal::kReduceShortfall);
        EXPECT_EQ(compacted.parents_freed, 1);
        EXPECT_EQ(compacted.copies[0].size(), 1u);
        EXPECT_TRUE(coordinator.GroupPrefixIndex(1).Contains(host_pool, KeyOf(1, "protected_host_primary")));
        EXPECT_TRUE(coordinator.GroupPrefixIndex(2).Contains(host_pool, KeyOf(2, "protected_host_l2")));

        coordinator.Free(t1);
        coordinator.Free(t2);
        ASSERT_TRUE(coordinator.ClearCache());
    }

    // Part B: End-to-end scheduler compacts sparse parents without evicting protected prefix hits.
    {
        SchedulerConfig cfg = MakeFusedHostConfig({
            .prefix_granularity = 8,
            .max_scheduled_tokens = 8,
            .max_batch_size = 4,
            .device_total_pages = 33,
            .host_total_pages = 12,  // 11 usable: 5 cached prefix + 2 * 3 resident
            .disable_prefix_cache = false,
            .cache_groups = {HostGroupCfg("host_a", /*grain=*/4, /*total_pages=*/89),
                             HostGroupCfg("host_b", /*grain=*/8, /*total_pages=*/12),
                             StateGroupCfg("state", /*total_pages=*/33)},
            .host_group_packing = {8, 1, 1},
        });
        cfg.enable_mixed_prefill_decode = true;
        cfg.state_checkpoint_in_forward = true;
        cfg.cache_groups[2].checkpoint_granularity = 8;
        Scheduler scheduler{cfg};

        const std::vector<std::int32_t> shared_prefix = MakeTokens(32, 10);
        scheduler.SubmitRequests({Req("r_prefix", shared_prefix, /*max_new=*/1)});
        for (int chunk = 0; chunk < 3; ++chunk) StepSingleExtend(scheduler, DefaultPlanOptions(), "r_prefix", {});
        (void)RunStep(scheduler, DefaultPlanOptions(), {"r_prefix"}, 1);
        ASSERT_EQ(scheduler.HostPoolFreeBlocks(), 6);

        scheduler.SubmitRequests({Req("r_q1", MakeTokens(8, 100))});
        (void)RunStep(scheduler, DefaultPlanOptions(), {}, 2);
        scheduler.SubmitRequests({Req("r_q2", MakeTokens(8, 200))});
        (void)RunStep(scheduler, DefaultPlanOptions(), {}, 3);
        ASSERT_EQ(scheduler.HostPoolFreeBlocks(), 0);

        std::vector<std::int32_t> hit_prompt = shared_prefix;
        hit_prompt.push_back(999);
        scheduler.SubmitRequests({Req("r_hit", std::move(hit_prompt), /*max_new=*/1)});
        const ExecutionPlan p_hit = scheduler.NextExecutionPlan(DefaultPlanOptions());
        EXPECT_TRUE(p_hit.aborts.empty());
        EXPECT_EQ(p_hit.pages_to_copy.at("host_a").size(), 3u);
        EXPECT_TRUE(p_hit.pages_to_copy.at("host_b").empty());
        const ForwardBatch* fb_hit = FindForwardBatch(p_hit);
        ASSERT_NE(fb_hit, nullptr);
        EXPECT_EQ(fb_hit->request_ids, (std::vector<std::string>{"r_hit"}));
        EXPECT_EQ(fb_hit->extend_prefix_lens, (std::vector<std::int32_t>{32}));
        EXPECT_TRUE(SchedulerInvariantViolations(scheduler).empty());

        CompleteBatchForTest(scheduler, p_hit, /*finish_ids=*/{"r_hit"}, 4);
        (void)RunStep(scheduler, DefaultPlanOptions(), {"r_q1", "r_q2"}, 5);
        (void)scheduler.NextExecutionPlan(DefaultPlanOptions());
        ExpectClearCacheClean(scheduler);
    }
}

TEST(UnifiedHostPoolTest, InterleavedLongRequestsGraduateAffinityAndReclaimParents) {
    constexpr std::int32_t kNumRequests = 8;
    constexpr std::int32_t kHostPacking = 8;
    constexpr std::int32_t kUsableHostParents = 32;
    Scheduler scheduler{MakeFusedHostConfig({
        .prefix_granularity = 4,
        .max_scheduled_tokens = 1024,
        .max_batch_size = kNumRequests,
        .device_total_pages = 33,
        .host_total_pages = kUsableHostParents + 1,
        .max_retracted_requests = 0,
        .host_affinity_threshold_pages = 2,
        .cache_groups = {StateGroupCfg("kda_state", 33),
                         HostGroupCfg("dsa_host", 4, kUsableHostParents * kHostPacking + 1)},
        .host_group_packing = {1, kHostPacking},
    })};

    // Start each request below the affinity threshold (3 tokens -> 1 block < 2) so all 8 pack
    // onto 1 shared parent, then graduate mid-decode onto dedicated parents across 36 steps.
    std::vector<RequestSpec> specs;
    specs.reserve(kNumRequests);
    for (std::int32_t i = 0; i < kNumRequests; ++i) {
        specs.push_back(Req("long-" + std::to_string(i), MakeTokens(3, i * 1000 + 1), /*max_new=*/0));
    }
    scheduler.SubmitRequests(specs);
    (void)RunStep(scheduler, DefaultPlanOptions(), {}, 7);
    EXPECT_EQ(scheduler.HostPoolActiveBlocks(), 1);

    for (int step = 0; step < 36; ++step) {
        const ExecutionPlan plan = RunStep(scheduler, DefaultPlanOptions(), {}, 7);
        ASSERT_NE(FindForwardBatch(plan), nullptr);
        ASSERT_EQ(static_cast<std::int32_t>(FindForwardBatch(plan)->request_ids.size()), kNumRequests);
    }
    ASSERT_TRUE(SchedulerInvariantViolations(scheduler).empty());

    const std::int32_t active_before = scheduler.HostPoolActiveBlocks();
    const std::int32_t free_before = scheduler.HostPoolFreeBlocks();
    ASSERT_GE(active_before, kNumRequests * 2);

    std::vector<std::string> finish_others;
    for (std::int32_t i = 1; i < kNumRequests; ++i) finish_others.push_back("long-" + std::to_string(i));
    (void)RunStep(scheduler, DefaultPlanOptions(), finish_others, 7);

    const std::int32_t active_after = scheduler.HostPoolActiveBlocks();
    const double reclaimed_ratio =
        static_cast<double>(active_before - active_after) / static_cast<double>(active_before);
    EXPECT_LE(active_after, 3);
    EXPECT_GT(reclaimed_ratio, 0.80) << "active " << active_before << " -> " << active_after;
    EXPECT_GE(scheduler.HostPoolFreeBlocks() - free_before, active_before - active_after);
    EXPECT_TRUE(SchedulerInvariantViolations(scheduler).empty());

    (void)RunStep(scheduler, DefaultPlanOptions(), {"long-0"}, 7);
    EXPECT_EQ(scheduler.HostPoolActiveBlocks(), 0);
    EXPECT_EQ(scheduler.HostPoolFreeBlocks(), kUsableHostParents);
    EXPECT_TRUE(SchedulerInvariantViolations(scheduler).empty());
}

}  // namespace
}  // namespace tokenspeed::test
