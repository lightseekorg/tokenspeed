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
#include "cache/core/block_pool.h"
#include "cache/core/block_table.h"
#include "cache/tier/disk_manager.h"
#include "cache/tier/transfer_manager.h"
#include "cache_test_access.h"
#include "integration_test_helper.h"
#include "scheduler/capacity_model.h"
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

    // Unified HostPool also allows L2 cache coexistence.
    Scheduler with_l2{UnifiedHostConfig(/*usable_host_parents=*/16, /*host_packing=*/4, /*disable_l2_cache=*/false)};
    EXPECT_EQ(with_l2.HostPoolTotalBlocks(), 16);
    EXPECT_EQ(with_l2.CacheGroupAvailablePages("full_attention"), 64);
    EXPECT_TRUE(SchedulerInvariantViolations(with_l2).empty());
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

    SchedulerConfig disk_cfg = UnifiedHostConfig(8, 4, /*disable_l2_cache=*/false);
    disk_cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteBack;
    disk_cfg.disk_allocator.total_pages = 17;
    disk_cfg.disk_config = MakeTestDiskConfig(/*max_host_blocks=*/8, /*max_ops=*/4);
    expect_invalid_msg(disk_cfg, "primary_tier=Host is not supported with disk cache");

    SchedulerConfig shared_cfg = UnifiedHostConfig(8, 4, /*disable_l2_cache=*/false, 0);
    shared_cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
    shared_cfg.host_store_hold_max_plans = 0;
    shared_cfg.host_store_hold_max_blocks = 0;
    shared_cfg.shared_l2_config = SharedL2Config{.max_writes_in_flight = 2, .max_keys_per_write = 8};
    EXPECT_THROW(shared_cfg.Validate(), std::invalid_argument);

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
        EXPECT_TRUE(index.Invalidate(*pool, key));
    }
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

TEST(UnifiedHostPoolTest, HostPrimaryPartialTailCopyInUsesPagesToCopy) {
    SchedulerConfig cfg = UnifiedHostConfig(/*usable_host_parents=*/8, /*host_packing=*/4, /*disable_l2_cache=*/true);
    cfg.prefix_granularity = 4;
    cfg.cache_groups[kHostGroup].block_granularity = 4;
    cfg.cache_groups[kDeviceFullGroup].block_granularity = 4;
    cfg.disable_prefix_cache = false;
    cfg.max_retracted_requests = 2;
    cfg.debug_force_retraction_interval = 3;
    cfg.debug_force_retraction_max_per_request = 1;
    Scheduler scheduler{cfg};

    // Plan 1: prefill a 6-token prompt (1 full page + 2-token partial tail).
    scheduler.SubmitRequests({Req("r1", {1, 2, 3, 4, 5, 6}, 6)});
    ExecutionPlan p1 = scheduler.NextExecutionPlan(DefaultPlanOptions());
    ASSERT_NE(FindForwardBatch(p1), nullptr);
    CompleteBatchForTest(scheduler, p1, {}, 7);

    // Plan 2: first decode publishes the partial tail and moves r1 onto a fresh private copy via pages_to_copy.
    ExecutionPlan p2 = scheduler.NextExecutionPlan(DecodePlanOptions());
    EXPECT_EQ(scheduler.TailEntries(), 1u);
    const auto& host_copies = p2.pages_to_copy.at("full_attention");
    ASSERT_EQ(host_copies.size(), 1u);
    EXPECT_NE(host_copies[0].first, host_copies[0].second);
    const auto& host_zeroes = p2.pages_to_zero.at("full_attention");
    EXPECT_EQ(std::ranges::find(host_zeroes, host_copies[0].second), host_zeroes.end());
    CompleteBatchForTest(scheduler, p2, {}, 8);

    // Plan 3: retract and restore preserve Host-primary pages in place without errors.
    ExecutionPlan p_ret = StepExpectSnapshot(scheduler, DecodePlanOptions(), "r1");
    EXPECT_TRUE(p_ret.aborts.empty());
    ExecutionPlan p_res = StepExpectRestore(scheduler, DecodePlanOptions(), "r1");
    EXPECT_TRUE(p_res.aborts.empty());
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

TEST(UnifiedHostPoolTest, NewPromptOnHostShortfallDoesNotAbortSecondLandedRetractedRequest) {
    SchedulerConfig cfg;
    cfg.role = Role::kFused;
    cfg.prefix_granularity = 4;
    cfg.max_scheduled_tokens = 64;
    cfg.max_batch_size = 4;
    cfg.max_resident_requests = 4;
    cfg.device_allocator.total_pages = 5;
    cfg.host_allocator.total_pages = 6;  // 5 Host parents (packing=1): A uses 2, B uses 2, 1 free
    cfg.snapshot_allocator.total_pages = 1;
    cfg.max_retracted_requests = 4;
    cfg.disable_l2_cache = true;
    cfg.disable_prefix_cache = true;
    cfg.debug_force_retraction_interval = 1;
    cfg.debug_force_retraction_max_per_request = 1;
    cfg.cache_groups = {HostGroupCfg("host_full", 4, 6), StateGroupCfg("state", 5)};
    cfg.host_group_packing = {1, 1};
    Scheduler scheduler{cfg};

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
        cfg.device_allocator.total_pages = 7;
        cfg.host_allocator.total_pages = 17;
        cfg.snapshot_allocator.total_pages = 1;
        cfg.max_retracted_requests = 4;
        cfg.retraction_parent_reserve = 2;
        cfg.disable_l2_cache = false;
        cfg.disable_prefix_cache = false;
        cfg.host_write_policy = policy;
        if (policy == SchedulerConfig::HostWritePolicy::kWriteThrough) {
            cfg.host_store_hold_max_plans = 0;
            cfg.host_store_hold_max_blocks = 0;
        }
        cfg.cache_groups = {
            HostGroupCfg("dsa_host", 4, 65),
            DeviceFullGroupCfg("mla_device", 4, 13, /*packing=*/2),
            StateGroupCfg("kda_state", 7),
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
                if (count_stats) saw_snapshot += static_cast<int>(sn->op_ids.size());
                pending_snap.insert(pending_snap.end(), sn->op_ids.begin(), sn->op_ids.end());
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

    // Part 1e: When the bound-hole shortcut overestimates packed parents under a
    // depleted reserve (all cold entries sit in all-cold parents) and FitWhole
    // fails, retry the smaller target from the signed reserve check before backoff.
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

}  // namespace
}  // namespace tokenspeed::test
