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
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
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
    CacheBlockRef block = allow_reserved ? host_pool.AcquireBlock(group_id, /*allow_reserved_parents=*/true)
                                         : host_pool.AcquireBlock(group_id, /*bucket=*/0);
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
}

TEST(UnifiedHostPoolTest, UnifiedHostPoolAllowsL2CacheCoexistence) {
    Scheduler scheduler{UnifiedHostConfig(/*usable_host_parents=*/16, /*host_packing=*/4, /*disable_l2_cache=*/false)};
    EXPECT_EQ(scheduler.HostPoolTotalBlocks(), 16);
    EXPECT_EQ(scheduler.CacheGroupAvailablePages("full_attention"), 64);
    EXPECT_TRUE(SchedulerInvariantViolations(scheduler).empty());
}

TEST(UnifiedHostPoolTest, RetractionParentReserveLimitsNormalAllocation) {
    BlockPool pool{/*num_lcm_blocks=*/6, /*cache_blocks_per_lcm_block=*/{4}};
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
    BlockPool pool{/*num_lcm_blocks=*/16, /*cache_blocks_per_lcm_block=*/{16}};
    BlockPool::AffinityHint pref_a{};
    BlockPool::AffinityHint pref_b{};
    auto blocks_a = pool.AcquireBlocksWithAffinity(0, 4, {}, pref_a, /*open_dedicated=*/true,
                                                   /*allow_reserved_parents=*/false, /*spare_empty_parents=*/4);
    auto blocks_b = pool.AcquireBlocksWithAffinity(0, 4, {}, pref_b, /*open_dedicated=*/true,
                                                   /*allow_reserved_parents=*/false, /*spare_empty_parents=*/4);
    ASSERT_EQ(blocks_a.size(), 4u);
    ASSERT_EQ(blocks_b.size(), 4u);
    EXPECT_GT(pref_a.parent_id, 0);
    EXPECT_GT(pref_b.parent_id, 0);
    EXPECT_GT(pref_a.binding_generation, 0u);
    EXPECT_GT(pref_b.binding_generation, 0u);
    EXPECT_NE(pref_a.parent_id, pref_b.parent_id);
    for (const auto& b : blocks_a) EXPECT_EQ(b->Location().lcm_block_id, pref_a.parent_id);
    for (const auto& b : blocks_b) EXPECT_EQ(b->Location().lcm_block_id, pref_b.parent_id);
    blocks_a.clear();
    EXPECT_EQ(pool.NumEmptyLcmBlocks(), 15);
}

TEST(UnifiedHostPoolTest, RejectsInvalidHostPrimaryAndReserveConfigs) {
    auto missing_host = UnifiedHostConfig(/*usable_host_parents=*/4);
    missing_host.host_allocator.total_pages = 1;
    missing_host.host_group_packing.clear();
    EXPECT_THROW((void)Scheduler{missing_host}, std::invalid_argument);

    auto bad_reserve = UnifiedHostConfig(/*usable_host_parents=*/4, /*host_packing=*/4,
                                         /*disable_l2_cache=*/true, /*retraction_reserve=*/4);
    EXPECT_THROW((void)Scheduler{bad_reserve}, std::invalid_argument);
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

TEST(UnifiedHostPoolTest, PrefixCacheIndexTracksPinnedEntryCountAcrossPinLifecycle) {
    BlockPool pool(8, {1});
    PrefixCacheIndex index(kHostGroup);
    EXPECT_EQ(index.NumPinnedEntries(pool), 0);

    CacheBlockRef a = pool.AcquireBlock(kHostGroup);
    index.Register(pool, a, KeyOf(kHostGroup, "a"), 1, 0, CacheBoundaryKind::kChunk, nullptr, nullptr);
    EXPECT_EQ(index.NumPinnedEntries(pool), 1);
    CacheBlockRef a_copy = index.Find(pool, KeyOf(kHostGroup, "a"));
    ASSERT_TRUE(a_copy);
    EXPECT_EQ(index.NumPinnedEntries(pool), 1);
    a.reset();
    EXPECT_EQ(index.NumPinnedEntries(pool), 1);
    a_copy.reset();
    EXPECT_EQ(index.NumPinnedEntries(pool), 0);

    CacheBlockRef b = pool.AcquireBlock(kHostGroup);
    index.Register(pool, b, KeyOf(kHostGroup, "b"), 2, 0, CacheBoundaryKind::kChunk, nullptr, nullptr);
    EXPECT_EQ(index.NumPinnedEntries(pool), 1);
    b.reset();
    EXPECT_EQ(index.NumPinnedEntries(pool), 0);

    CacheBlockRef held = index.Find(pool, KeyOf(kHostGroup, "b"));
    ASSERT_TRUE(held);
    EXPECT_EQ(index.NumPinnedEntries(pool), 1);
    EXPECT_TRUE(index.Invalidate(pool, KeyOf(kHostGroup, "b")));
    EXPECT_EQ(index.NumPinnedEntries(pool), 0);
    held.reset();
    EXPECT_EQ(index.NumPinnedEntries(pool), 0);
    index.Invalidate(pool);
}

TEST(UnifiedHostPoolTest, RejectsInvalidAsyncRetractAndAffinityConfigs) {
    EXPECT_THROW((void)Scheduler{ProactiveAsyncRetractConfig(8, -1)}, std::invalid_argument);

    auto no_snap = UnifiedHostConfig(8);
    no_snap.async_retract_device_headroom_parents = 1;
    EXPECT_THROW((void)Scheduler{no_snap}, std::invalid_argument);

    EXPECT_THROW((void)Scheduler{ProactiveAsyncRetractConfig(8, 8)}, std::invalid_argument);

    auto bad_affinity = UnifiedHostConfig(8);
    bad_affinity.host_affinity_threshold_pages = 0;
    EXPECT_THROW((void)Scheduler{bad_affinity}, std::invalid_argument);
}

TEST(UnifiedHostPoolTest, ProactiveAsyncRetractionPinsSourcesAndSlotUntilAck) {
    for (const bool enable_l2 : {false, true}) {
        SCOPED_TRACE(enable_l2 ? "with_l2" : "without_l2");
        Scheduler scheduler{
            ProactiveAsyncRetractConfig(/*usable_device_parents=*/8, /*headroom_parents=*/2, enable_l2)};

        scheduler.SubmitRequests({Req("r1", {1, 2, 3, 4, 5, 6})});
        ExecutionPlan p1 = scheduler.NextExecutionPlan(DefaultPlanOptions());
        ASSERT_NE(FindForwardBatch(p1), nullptr);
        ASSERT_EQ(FindForwardBatch(p1)->request_ids, (std::vector<std::string>{"r1"}));
        EXPECT_EQ(FindSnapshotStore(p1), nullptr);
        AckWriteBacksInPlan(scheduler, p1);
        CompleteBatchForTest(scheduler, p1, {}, 101);
        EXPECT_TRUE(SchedulerInvariantViolations(scheduler).empty());

        ExecutionPlan p2 = scheduler.NextExecutionPlan(DefaultPlanOptions());
        EXPECT_EQ(FindSnapshotStore(p2), nullptr);
        AckWriteBacksInPlan(scheduler, p2);
        CompleteBatchForTest(scheduler, p2, {}, 102);

        // Admit r2 (4 Device parents) -> reclaimable drops to <= headroom(2).
        scheduler.SubmitRequests({Req("r2", MakeTokens(22, 201))});
        ExecutionPlan p3 = scheduler.NextExecutionPlan(DefaultPlanOptions());
        ASSERT_NE(FindForwardBatch(p3), nullptr);
        ASSERT_EQ(FindForwardBatch(p3)->request_ids, (std::vector<std::string>{"r2"}));
        AckWriteBacksInPlan(scheduler, p3);
        CompleteBatchForTest(scheduler, p3, {}, 299);
        ASSERT_LE(SchedulerTestAccess::Coordinator(scheduler).DeviceReclaimableParents(), 2);
        const std::int32_t allocated_slots_before = scheduler.AllocatedRequestSlots();
        ASSERT_EQ(allocated_slots_before, 2);

        // Next round: proactive async retraction fires while peer r1 decodes uninterrupted.
        ExecutionPlan p4 = scheduler.NextExecutionPlan(DefaultPlanOptions());
        EXPECT_TRUE(p4.aborts.empty());
        const SnapshotStoreBatch* snap = FindSnapshotStore(p4);
        ASSERT_NE(snap, nullptr);
        ASSERT_EQ(snap->op_ids.size(), 1u);
        EXPECT_EQ(snap->request_ids[0], "r2");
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
        EXPECT_EQ(scheduler.AllocatedRequestSlots(), allocated_slots_before);
        EXPECT_LE(SchedulerTestAccess::Coordinator(scheduler).DeviceReclaimableParents(), 2);
        EXPECT_TRUE(SchedulerInvariantViolations(scheduler).empty());

        // Complete r1's forward WITHOUT acking SnapshotDone: must not re-trigger retraction.
        CompleteBatchForTest(scheduler, p4, {}, 103);
        ExecutionPlan p5 = scheduler.NextExecutionPlan(DefaultPlanOptions());
        EXPECT_EQ(FindSnapshotStore(p5), nullptr);
        ASSERT_NE(FindForwardBatch(p5), nullptr);
        EXPECT_EQ(FindForwardBatch(p5)->request_ids, (std::vector<std::string>{"r1"}));
        EXPECT_EQ(scheduler.AllocatedRequestSlots(), allocated_slots_before);
        AckWriteBacksInPlan(scheduler, p5);

        // Acknowledge store(s) -> victim's Device blocks and slot release cleanly.
        AckSnapshots(scheduler, snap->op_ids);
        if (wb != nullptr) AckWriteBacksInPlan(scheduler, p4);
        EXPECT_FALSE(SchedulerTestAccess::TierTransfers(scheduler).HasPinnedStoresInFlight());
        EXPECT_EQ(scheduler.AllocatedRequestSlots(), allocated_slots_before - 1);
        EXPECT_GT(SchedulerTestAccess::Coordinator(scheduler).DeviceReclaimableParents(), 2);
        EXPECT_TRUE(SchedulerInvariantViolations(scheduler).empty());

        // Hysteresis prevents immediate restore while r1 still runs.
        CompleteBatchForTest(scheduler, p5, {}, 104);
        ExecutionPlan p6 = scheduler.NextExecutionPlan(DefaultPlanOptions());
        EXPECT_EQ(FindRestore(p6), nullptr);
        EXPECT_EQ(FindSnapshotStore(p6), nullptr);
        AckWriteBacksInPlan(scheduler, p6);

        // Finish r1 -> r2 restores cleanly and finishes with zero leaks.
        CompleteBatchForTest(scheduler, p6, {"r1"}, 105);
        ExecutionPlan p7 = StepExpectRestore(scheduler, DefaultPlanOptions(), "r2");
        AckWriteBacksInPlan(scheduler, p7);

        ExecutionPlan p8 = scheduler.NextExecutionPlan(DefaultPlanOptions());
        AckWriteBacksInPlan(scheduler, p8);
        ASSERT_NE(FindForwardBatch(p8), nullptr);
        EXPECT_EQ(FindForwardBatch(p8)->request_ids, (std::vector<std::string>{"r2"}));
        CompleteBatchForTest(scheduler, p8, {"r2"}, 210);
        AckWriteBacksInPlan(scheduler, scheduler.NextExecutionPlan(DefaultPlanOptions()));

        ExpectClearCacheClean(scheduler);
        EXPECT_EQ(scheduler.FreeRequestSlots(), scheduler.TotalRequestSlots());
        EXPECT_EQ(scheduler.EmptyLcmBlocks(), scheduler.TotalLcmBlocks());
        EXPECT_EQ(scheduler.HostPoolFreeBlocks(), scheduler.HostPoolTotalBlocks());
    }
}

TEST(UnifiedHostPoolTest, ProactiveAsyncRetractionOverlapOneQuiescesVictimWithoutStallingPeers) {
    Scheduler scheduler{ProactiveAsyncRetractConfig(8, 2, /*enable_l2=*/false, /*overlap_depth=*/1)};

    scheduler.SubmitRequests({Req("r1", {1, 2, 3, 4, 5, 6})});
    CompleteBatchForTest(scheduler, scheduler.NextExecutionPlan(DefaultPlanOptions()), {}, 11);
    CompleteBatchForTest(scheduler, scheduler.NextExecutionPlan(DefaultPlanOptions()), {}, 12);

    scheduler.SubmitRequests({Req("r2", MakeTokens(22, 51))});
    ExecutionPlan p3 = scheduler.NextExecutionPlan(DefaultPlanOptions());
    ASSERT_NE(FindForwardBatch(p3), nullptr);
    ASSERT_EQ(FindForwardBatch(p3)->request_ids, (std::vector<std::string>{"r2"}));
    ASSERT_EQ(SchedulerTestAccess::ResultsInFlight(scheduler, "r2"), 1);
    ASSERT_LE(SchedulerTestAccess::Coordinator(scheduler).DeviceReclaimableParents(), 2);

    // Round A: proactive retraction arms r2 while r1 decodes uninterrupted.
    ExecutionPlan p_arm = scheduler.NextExecutionPlan(DefaultPlanOptions());
    EXPECT_EQ(FindSnapshotStore(p_arm), nullptr);
    ASSERT_NE(FindForwardBatch(p_arm), nullptr);
    EXPECT_EQ(FindForwardBatch(p_arm)->request_ids, (std::vector<std::string>{"r1"}));

    CompleteBatchForTest(scheduler, p3, {}, 99);
    ASSERT_EQ(SchedulerTestAccess::ResultsInFlight(scheduler, "r2"), 0);
    ASSERT_EQ(SchedulerTestAccess::ResultsInFlight(scheduler, "r1"), 1);

    // Round B: armed victim r2 retracts asynchronously while r1 continues decoding.
    ExecutionPlan p_retract = scheduler.NextExecutionPlan(DefaultPlanOptions());
    const SnapshotStoreBatch* snap = FindSnapshotStore(p_retract);
    ASSERT_NE(snap, nullptr);
    EXPECT_EQ(snap->request_ids, (std::vector<std::string>{"r2"}));
    EXPECT_EQ(snap->source_pinned, (std::vector<bool>{true}));
    ASSERT_NE(FindForwardBatch(p_retract), nullptr);
    EXPECT_EQ(FindForwardBatch(p_retract)->request_ids, (std::vector<std::string>{"r1"}));
    EXPECT_TRUE(SchedulerTestAccess::TierTransfers(scheduler).HasPinnedStoresInFlight());

    AckSnapshots(scheduler, snap->op_ids);
    EXPECT_FALSE(SchedulerTestAccess::TierTransfers(scheduler).HasPinnedStoresInFlight());
    CompleteBatchForTest(scheduler, p_arm, {}, 13);
    CompleteBatchForTest(scheduler, p_retract, {"r1"}, 14);
    EXPECT_EQ(scheduler.ActiveLcmBlocks(), 0);
    EXPECT_TRUE(SchedulerInvariantViolations(scheduler).empty());
}

TEST(UnifiedHostPoolTest, EmergencyFallbackStillUsesStreamOrderedSnapshot) {
    SchedulerConfig cfg = ProactiveAsyncRetractConfig(18, 1, /*enable_l2=*/false, /*overlap_depth=*/0);
    cfg.cache_groups[kDeviceFullGroup].total_pages = 19;
    cfg.cache_groups[kDeviceFullGroup].cache_blocks_per_lcm_block = 1;
    cfg.host_group_packing[kDeviceFullGroup] = 1;
    cfg.disable_prefix_cache = true;
    Scheduler scheduler{cfg};

    scheduler.SubmitRequests({
        Req("r1", {1, 2, 3, 4, 5}),
        Req("r2", {21, 22, 23, 24, 25}),
        Req("r3", {41, 42, 43, 44, 45}),
        Req("r4", {61, 62, 63, 64, 65}),
    });
    ExecutionPlan p1 = scheduler.NextExecutionPlan(DefaultPlanOptions());
    ASSERT_NE(FindForwardBatch(p1), nullptr);
    ASSERT_EQ(FindForwardBatch(p1)->request_ids.size(), 4u);
    CompleteBatchForTest(scheduler, p1, {}, 30);
    ASSERT_EQ(SchedulerTestAccess::Coordinator(scheduler).DeviceReclaimableParents(), 2);

    ExecutionPlan p2 = scheduler.NextExecutionPlan(DefaultPlanOptions());
    EXPECT_EQ(FindSnapshotStore(p2), nullptr);
    CompleteBatchForTest(scheduler, p2, {}, 31);
    ASSERT_EQ(SchedulerTestAccess::Coordinator(scheduler).DeviceReclaimableParents(), 2);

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
    const auto make_cfg = [](std::optional<std::int32_t> threshold) {
        SchedulerConfig cfg = UnifiedHostConfig(/*usable_host_parents=*/32, /*host_packing=*/64, true);
        cfg.device_allocator.total_pages = 65;
        cfg.cache_groups[kStateGroup].total_pages = 65;
        cfg.cache_groups[kDeviceFullGroup].total_pages = 64 * 4 + 1;
        cfg.max_batch_size = 16;
        cfg.max_resident_requests = 16;
        cfg.max_scheduled_tokens = 1024;
        cfg.disable_prefix_cache = true;
        if (threshold) cfg.host_affinity_threshold_pages = *threshold;
        return cfg;
    };
    const auto submit_eight = [](Scheduler& scheduler, std::string_view prefix) {
        std::vector<RequestSpec> specs;
        for (int i = 0; i < 8; ++i) {
            specs.push_back(Req(std::string{prefix} + std::to_string(i), MakeTokens(23, (i + 1) * 1000), 2));
        }
        scheduler.SubmitRequests(specs);
        ExecutionPlan plan = scheduler.NextExecutionPlan(DefaultPlanOptions());
        EXPECT_NE(FindForwardBatch(plan), nullptr);
        if (const auto* fb = FindForwardBatch(plan)) {
            EXPECT_EQ(fb->request_ids.size(), 8u);
        }
        return plan;
    };

    // Subcase 1: default threshold = 32 -> pack into shared tier-0 parents.
    {
        SchedulerConfig cfg = make_cfg(std::nullopt);
        EXPECT_EQ(cfg.host_affinity_threshold_pages, 32);
        Scheduler scheduler{cfg};
        (void)submit_eight(scheduler, "short-");
        EXPECT_LE(scheduler.HostPoolActiveBlocks(), 2);
        EXPECT_TRUE(SchedulerInvariantViolations(scheduler).empty());
    }

    // Subcase 2: threshold = 8 -> graduate to 8 dedicated tier-1 parents.
    {
        Scheduler scheduler{make_cfg(8)};
        ExecutionPlan plan = submit_eight(scheduler, "grad-");
        EXPECT_EQ(scheduler.HostPoolActiveBlocks(), 8);
        std::vector<std::string> finish_seven;
        for (int i = 1; i < 8; ++i) finish_seven.push_back("grad-" + std::to_string(i));
        CompleteBatchForTest(scheduler, plan, finish_seven, 7);
        EXPECT_EQ(scheduler.HostPoolActiveBlocks(), 1);
        EXPECT_TRUE(SchedulerInvariantViolations(scheduler).empty());
    }
}

// ─── PR #4625 valid bugfix regression tests adapted to Unified HostPool ──────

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

// ─── Adversarial Audit P0 / P1 / P2 Regression Tests ─────────────────────────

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

        ASSERT_FALSE(AdmitForTest(coordinator, blocked, /*num_tokens=*/4).has_value());
        EXPECT_TRUE(coordinator.LastAdmissionShortfall().device);
        EXPECT_FALSE(coordinator.LastAdmissionShortfall().host);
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
    CacheBlockRef pinned_g0 = host_pool.AcquireBlock(0, /*bucket=*/0);
    ASSERT_TRUE(pinned_g0);
    const std::int32_t parent1 = pinned_g0->Location().lcm_block_id;
    for (int i = 0; i < 3; ++i) {
        CacheBlockRef b = host_pool.AcquireBlock(0, /*bucket=*/0);
        ASSERT_TRUE(b);
        ASSERT_EQ(b->Location().lcm_block_id, parent1);
        PrefixCacheIndex::CachedBlockMetadata meta;
        meta.eviction.last_access_epoch = 10;
        meta.eviction.boundary_kind = CacheBoundaryKind::kEndpoint;
        coordinator.Host().CacheHostBlock(b, KeyOf(0, "p1_g0_" + std::to_string(i)), meta);
    }
    std::int32_t parent2 = 0;
    for (int i = 0; i < 4; ++i) {
        CacheBlockRef b = host_pool.AcquireBlock(1, /*bucket=*/0);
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
    const auto stores = transfers.StartRetractionStores("victim", 0, blob_slot, victim_tables, 8, split, false);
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

TEST(UnifiedHostPoolTest, OrderHostPagesToCopyAndRecordAdmittedPagesNoClobber) {
    const auto run_seq = [](std::vector<int> mem, const std::vector<std::pair<std::int32_t, std::int32_t>>& ops) {
        for (const auto& [src, dst] : ops) mem[static_cast<std::size_t>(dst)] = mem[static_cast<std::size_t>(src)];
        return mem;
    };
    const auto run_par = [](std::vector<int> mem, const std::vector<std::pair<std::int32_t, std::int32_t>>& ops) {
        std::vector<int> next = mem;
        for (const auto& [src, dst] : ops) next[static_cast<std::size_t>(dst)] = mem[static_cast<std::size_t>(src)];
        return next;
    };

    const std::vector<CacheGroupSpec> specs{HostFullSpec(2)};
    BlockPool device_pool{4, {1}};
    BlockPool host_pool{4, {4}};
    CacheCoordinator coordinator = MakeTestCoordinator(specs, 2, device_pool, &host_pool);
    const std::vector<std::string> group_ids{"full_attention"};

    // Case 1: HostCompact (1->2), CoW (4->1), second CoW (2->3).
    {
        ExecutionPlan plan;
        plan.pages_to_zero["full_attention"];
        plan.host_pages_to_copy["full_attention"] = {{1, 2}};

        AdmissionResult cow1;
        cow1.new_page_ids.resize(1);
        cow1.pages_to_copy = {{{4, 1}}};
        RecordAdmittedPages(plan, group_ids, coordinator.Store(), cow1);

        AdmissionResult cow2;
        cow2.new_page_ids.resize(1);
        cow2.pages_to_copy = {{{2, 3}}};
        RecordAdmittedPages(plan, group_ids, coordinator.Store(), cow2);

        const auto& copies = plan.host_pages_to_copy.at("full_attention");
        ASSERT_EQ(copies.size(), 3u);
        const std::vector<int> m0{0, 100, 200, 300, 400, 500};
        const auto seq = run_seq(m0, copies);
        EXPECT_EQ(seq, run_par(m0, copies));
        EXPECT_EQ(seq[2], 100);
        EXPECT_EQ(seq[3], 100);
        EXPECT_EQ(seq[1], 400);
    }

    // Case 2: Dead Host-primary copy destination reused as new_page_ids is pruned cleanly.
    {
        ExecutionPlan plan;
        plan.pages_to_zero["full_attention"];
        plan.host_pages_to_copy["full_attention"] = {{1, 2}, {4, 1}};
        AdmissionResult reuse;
        reuse.new_page_ids = {{2}};
        reuse.pages_to_copy.resize(1);
        RecordAdmittedPages(plan, group_ids, coordinator.Store(), reuse);
        EXPECT_EQ(plan.host_pages_to_copy.at("full_attention"),
                  (std::vector<std::pair<std::int32_t, std::int32_t>>{{4, 1}}));
        EXPECT_EQ(plan.pages_to_zero.at("full_attention"), (std::vector<std::int32_t>{2}));
    }

    // Case 3: Pure 2-cycle terminates preserving all edges.
    {
        std::vector<std::pair<std::int32_t, std::int32_t>> copies{{2, 1}, {1, 2}};
        OrderHostPagesToCopy(copies);
        EXPECT_EQ(copies.size(), 2u);
    }
}

TEST(UnifiedHostPoolTest, OnImageDoesNotFitPrunesFreedHostPagesToCopyOnly) {
    SchedulerConfig cfg = UnifiedHostConfig(8, 4, /*disable_l2_cache=*/true, /*retraction_reserve=*/0);
    cfg.max_retracted_requests = 0;
    cfg.disable_prefix_cache = false;
    Scheduler scheduler{cfg};

    scheduler.SubmitRequests({Req("r_peer", {1, 2}, 1)});
    ExecutionPlan p_peer = scheduler.NextExecutionPlan(DefaultPlanOptions());
    ASSERT_NE(FindForwardBatch(p_peer), nullptr);
    CompleteBatchForTest(scheduler, p_peer, {"r_peer"}, 90);

    scheduler.SubmitRequests({Req("r_victim", {1, 2, 3}, 4)});
    ExecutionPlan p_vic = scheduler.NextExecutionPlan(DefaultPlanOptions());
    const ForwardBatch* fb = FindForwardBatch(p_vic);
    ASSERT_NE(fb, nullptr);
    const auto it = std::ranges::find(fb->request_ids, "r_victim");
    ASSERT_NE(it, fb->request_ids.end());
    const std::size_t idx = static_cast<std::size_t>(it - fb->request_ids.begin());
    const auto& rows = fb->block_tables.at("full_attention");
    const std::size_t cols = rows.Columns();
    ASSERT_GE(cols, 2u);
    const std::int32_t shared_page = rows.AbsoluteRows()[idx * cols + 0];
    const std::int32_t private_page = rows.AbsoluteRows()[idx * cols + 1];
    ASSERT_NE(shared_page, private_page);
    CompleteBatchForTest(scheduler, p_vic, {}, 91);

    ExecutionPlan synthetic_plan;
    for (const auto& g : cfg.cache_groups) {
        synthetic_plan.pages_to_zero[g.group_id];
        synthetic_plan.pages_to_copy[g.group_id];
        synthetic_plan.host_pages_to_copy[g.group_id];
    }
    synthetic_plan.host_pages_to_copy["full_attention"] = {{99, shared_page}, {98, private_page}};
    synthetic_plan.pages_to_zero["full_attention"] = {private_page};

    ASSERT_TRUE(SchedulerTestAccess::RetractVictim(scheduler, "r_victim", synthetic_plan).has_value());
    ASSERT_EQ(synthetic_plan.aborts.size(), 1u);
    EXPECT_EQ(synthetic_plan.aborts[0].request_id, "r_victim");
    EXPECT_EQ(synthetic_plan.host_pages_to_copy.at("full_attention"),
              (std::vector<std::pair<std::int32_t, std::int32_t>>{{99, shared_page}}));
    EXPECT_TRUE(synthetic_plan.pages_to_zero.at("full_attention").empty());
    EXPECT_TRUE(SchedulerInvariantViolations(scheduler).empty());
}

TEST(UnifiedHostPoolTest, RejectsHostPrimaryWithL3StorageOrDiskCache) {
    const auto expect_invalid_msg = [](const SchedulerConfig& cfg, std::string_view substr) {
        try {
            cfg.Validate();
            FAIL() << "Expected Validate() to reject config with: " << substr;
        } catch (const std::invalid_argument& ex) {
            EXPECT_NE(std::string{ex.what()}.find(substr), std::string::npos) << ex.what();
        }
    };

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
}

TEST(UnifiedHostPoolTest, RejectsHostPrimaryWithSharedL2Config) {
    SchedulerConfig cfg = UnifiedHostConfig(8, 4, /*disable_l2_cache=*/false, 0);
    cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
    cfg.host_store_hold_max_plans = 0;
    cfg.host_store_hold_max_blocks = 0;
    cfg.shared_l2_config = SharedL2Config{.max_writes_in_flight = 2, .max_keys_per_write = 8};
    EXPECT_THROW(cfg.Validate(), std::invalid_argument);
    EXPECT_THROW((void)Scheduler{cfg}, std::invalid_argument);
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
    SchedulerConfig cfg;
    cfg.role = Role::kFused;
    cfg.prefix_granularity = 64;
    cfg.max_scheduled_tokens = 1024;
    cfg.max_batch_size = 8;
    cfg.max_resident_requests = 8;
    cfg.device_allocator.total_pages = 33;
    cfg.host_allocator.total_pages = 9;
    cfg.disable_l2_cache = true;
    cfg.disable_prefix_cache = true;
    cfg.max_retracted_requests = 4;
    cfg.snapshot_allocator.total_pages = 1;
    cfg.host_affinity_threshold_pages = 1;
    cfg.cache_groups = {HostGroupCfg("host_a", 64, 33), HostGroupCfg("host_b", 16, 33),
                        StateGroupCfg("linear_attention", 33)};
    cfg.host_group_packing = {4, 4, 1};
    Scheduler scheduler{cfg};

    scheduler.SubmitRequests({Req("s0", {10001}), Req("s1", {20001}), Req("s2", {30001}), Req("s3", {40001})});
    for (const auto opts : {DefaultPlanOptions(), DecodePlanOptions()}) {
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
    EXPECT_GE(plan.host_pages_to_copy.at("host_a").size() + plan.host_pages_to_copy.at("host_b").size(), 2u);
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

    const std::int32_t exact = coordinator.DeviceReclaimableParents();
    EXPECT_EQ(exact, 6);
    for (std::int64_t t = -1; t <= 10; ++t) {
        EXPECT_EQ(coordinator.HasDeviceReclaimableParentsAbove(t), exact > t) << "mismatch at threshold=" << t;
    }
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
    ASSERT_EQ(SchedulerTestAccess::Coordinator(sched2).DeviceReclaimableParents(), 5);

    ExecutionPlan p4 = sched2.NextExecutionPlan(DefaultPlanOptions());
    EXPECT_EQ(FindRestore(p4), nullptr);
    ASSERT_NE(FindForwardBatch(p4), nullptr);
    CompleteBatchForTest(sched2, p4, {"r_hold"}, 13);

    ExecutionPlan p5 = sched2.NextExecutionPlan(DefaultPlanOptions());
    ASSERT_NE(FindRestore(p5), nullptr);
    EXPECT_EQ(FindRestore(p5)->request_ids, (std::vector<std::string>{"r_ret"}));
    EXPECT_TRUE(SchedulerInvariantViolations(sched2).empty());
}

TEST(UnifiedHostPoolTest, AffinityGenerationPreventsStaleParentHijack) {
    BlockPool pool{4, {4}};
    BlockPool::AffinityHint hint_a{};
    auto blocks_a = pool.AcquireBlocksWithAffinity(0, 2, {}, hint_a, true, false, 2);
    ASSERT_EQ(blocks_a.size(), 2u);
    const std::int32_t parent_p = hint_a.parent_id;
    const std::uint64_t gen_a = hint_a.binding_generation;
    ASSERT_GT(parent_p, 0);
    ASSERT_GT(gen_a, 0u);

    blocks_a.clear();
    ASSERT_EQ(pool.NumEmptyLcmBlocks(), 4);

    std::vector<CacheBlockRef> holders;
    BlockPool::AffinityHint hint_b{};
    for (int i = 0; i < 4; ++i) {
        BlockPool::AffinityHint h{};
        auto blk = pool.AcquireBlocksWithAffinity(0, 1, {}, h, true, false, 0);
        ASSERT_EQ(blk.size(), 1u);
        if (h.parent_id == parent_p) {
            hint_b = h;
            holders.push_back(std::move(blk[0]));
            break;
        }
    }
    ASSERT_EQ(hint_b.parent_id, parent_p);
    EXPECT_GT(hint_b.binding_generation, gen_a);
    ASSERT_EQ(pool.NumEmptyLcmBlocks(), 3);

    auto blocks_a2 = pool.AcquireBlocksWithAffinity(0, 1, {}, hint_a, true, false, 1);
    ASSERT_EQ(blocks_a2.size(), 1u);
    EXPECT_NE(blocks_a2[0]->Location().lcm_block_id, parent_p);
    EXPECT_EQ(hint_a.parent_id, blocks_a2[0]->Location().lcm_block_id);
    EXPECT_EQ(hint_a.binding_generation, pool.BindingGeneration(hint_a.parent_id));

    BlockPool::AffinityHint stale_single{.parent_id = parent_p, .binding_generation = gen_a};
    CacheBlockRef single = pool.AcquireBlockWithAffinity(0, 0, stale_single, true, false);
    ASSERT_TRUE(single);
    EXPECT_NE(single->Location().lcm_block_id, parent_p);
    EXPECT_EQ(stale_single.parent_id, single->Location().lcm_block_id);
    EXPECT_EQ(stale_single.binding_generation, pool.BindingGeneration(stale_single.parent_id));
}

TEST(UnifiedHostPoolTest, AffinityAcquireDelegatesSafelyWhenHostTailsConfigured) {
    BlockPool pool{3, {2}, HostTailConfig{.group = 0, .parts = 1, .tail_slots_per_parent = 2}};
    BlockPool::AffinityHint hint{};
    CacheBlockRef b1 = pool.AcquireBlockWithAffinity(0, 0, hint, true, false);
    ASSERT_TRUE(b1);
    auto b2 = pool.AcquireBlocksWithAffinity(0, 1, {}, hint, true, false, 0);
    ASSERT_EQ(b2.size(), 1u);
    EXPECT_EQ(pool.NumEmptyLcmBlocks(), 1);
    EXPECT_FALSE(pool.AcquireBlockWithAffinity(0, 0, hint, true, false));
    EXPECT_TRUE(pool.AcquireBlocksWithAffinity(0, 1, {}, hint, true, false, 0).empty());
}

TEST(UnifiedHostPoolTest, RestoreUsesAffinityForGraduatedHostPrimaryGroup) {
    const std::vector<CacheGroupSpec> specs{HostFullSpec(2), StateSpec()};
    BlockPool device_pool{8, {1, 1}}, host_pool{8, {4, 1}};
    host_pool.SetAffinityThresholdPages(2);
    CacheCoordinator coordinator = MakeTestCoordinator(specs, 2, device_pool, &host_pool, false, false, &host_pool);

    std::vector<BlockTable> tables(specs.size());
    ASSERT_TRUE(AdmitForTest(coordinator, tables, /*num_tokens=*/4).has_value());
    const std::vector<std::vector<ImageSlot>> empty_l2(specs.size());
    auto taken = coordinator.TakeImage(tables, /*num_tokens=*/4, empty_l2);
    ASSERT_TRUE(taken.has_value());
    coordinator.Free(tables);

    std::vector<BlockTable> restored_tables(specs.size());
    std::vector<GroupDemand> restore_demands{
        GroupDemand{.table = &restored_tables[0], .extent = DenseGrowth{.num_tokens = 0}, .reserve_tokens = 2},
        GroupDemand{.table = &restored_tables[1], .extent = StateStep{.kind = StateStep::Kind::kKeep}},
    };
    const std::int32_t retained_parent = taken->image.tables[0].slots[0].block->Location().lcm_block_id;
    ASSERT_TRUE(coordinator
                    .Restore(taken->image, restore_demands, std::nullopt,
                             CacheCoordinatorTestAccess::NextAccessEpoch(coordinator))
                    .has_value());
    EXPECT_EQ(restored_tables[0].PreferredParentId(), retained_parent);
    EXPECT_EQ(host_pool.OccupiedCount(retained_parent), 3);
    EXPECT_EQ(host_pool.NumEmptyLcmBlocks(), 6);
    EXPECT_GT(restored_tables[0].PreferredParent().binding_generation, 0u);
    EXPECT_EQ(restored_tables[0].PreferredParent().binding_generation,
              host_pool.BindingGeneration(restored_tables[0].PreferredParent().parent_id));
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

    const std::vector<std::string> h_shared_hashes{"h_shared"};
    CacheCompletedBlocksForTest(coordinator, table_a, h_shared_hashes, b_first->access_epoch, 0, 4,
                                CacheBoundaryKind::kChunk, false, false);
    filler.reset();
    ASSERT_EQ(host_pool.OccupiedCount(1), 1);
    ASSERT_EQ(host_pool.OccupiedCount(2), 1);
    ASSERT_EQ(host_pool.NumEmptyLcmBlocks(), 0);

    ExecutionPlan plan;
    std::vector<CacheCoordinator::HostCompactionTarget> targets{
        {.request_pool_index = 1, .tables = table_b, .copy_in_blocks = copy_in_b},
    };
    const auto compacted = coordinator.CompactHostParents(targets, /*parents_needed=*/1);
    ASSERT_EQ(compacted.parents_freed, 1);
    ASSERT_EQ(compacted.host_pages_to_copy[0].size(), 1u);
    const auto [p_src, p_dst] = compacted.host_pages_to_copy[0][0];
    const auto dst_loc = host_pool.ResolveCacheBlockLocation(0, p_dst);
    ASSERT_TRUE(dst_loc.has_value());
    const std::uint64_t compacted_gen = host_pool.OccupiedGeneration(*dst_loc);
    ASSERT_GT(compacted_gen, 0u);
    plan.host_pages_to_copy["host_full"].emplace_back(p_src, p_dst);
    plan.TrackHostCopyDestination("host_full", p_dst, compacted_gen);

    // Same-round publish deduplicates P_dst and immediately reuses the slot at a newer generation.
    RequestProgress pub_progress{
        .completed_pages = CompletedPages{.prefix_hashes = h_shared_hashes,
                                          .first_new_prefix_page = 0,
                                          .boundary_kind = CacheBoundaryKind::kChunk},
        .num_computed_tokens = 4,
    };
    std::vector<GroupDemand> b_step2_demands{
        GroupDemand{
            .table = &table_b[0], .extent = DenseGrowth{.num_tokens = 2}, .reserve_tokens = 2, .landed_tokens = 8},
        GroupDemand{.table = &table_b[1], .extent = StateStep{.kind = StateStep::Kind::kKeep}},
    };
    const auto step2 = coordinator.Admit(coordinator.Prober().ProbePrefix({}), b_step2_demands, pub_progress, {},
                                         CopyInPoint{.tokens = 6}, b_first->access_epoch, {}, {});
    ASSERT_TRUE(step2.has_value());
    EXPECT_TRUE(host_pool.IsOccupied(*dst_loc));
    EXPECT_GT(host_pool.OccupiedGeneration(*dst_loc), compacted_gen);
    EXPECT_TRUE(step2->new_page_ids[0].empty());
    EXPECT_TRUE(step2->pages_to_copy[0].empty());

    RecordAdmittedPages(plan, group_names, coordinator.Store(), *step2);
    EXPECT_TRUE(plan.host_pages_to_copy["host_full"].empty());
    coordinator.Free(table_a);
    coordinator.Free(table_b);
}

TEST(UnifiedHostPoolTest, RestoreCompactsSparseHostParentsAndPreservesDedicatedPreferredParent) {
    // Part A: End-to-end Scheduler::scheduleRestore triggers HostCompact on sparse host_b parents.
    {
        SchedulerConfig cfg;
        cfg.role = Role::kFused;
        cfg.prefix_granularity = 8;
        cfg.max_scheduled_tokens = 64;
        cfg.max_batch_size = 4;
        cfg.max_resident_requests = 4;
        cfg.device_allocator.total_pages = 8;
        cfg.host_allocator.total_pages = 8;
        cfg.snapshot_allocator.total_pages = 1;
        cfg.max_retracted_requests = 2;
        cfg.disable_l2_cache = true;
        cfg.disable_prefix_cache = true;
        cfg.host_affinity_threshold_pages = 1;
        cfg.debug_force_retraction_interval = 4;
        cfg.debug_force_retraction_max_per_request = 1;
        cfg.cache_groups = {HostGroupCfg("host_a", 4, 15), HostGroupCfg("host_b", 8, 29), StateGroupCfg("state", 8)};
        cfg.host_group_packing = {2, 4, 1};
        Scheduler s3{cfg};

        s3.SubmitRequests({Req("r_ret", MakeTokens(7, 10))});
        CompleteBatchForTest(s3, s3.NextExecutionPlan(DefaultPlanOptions()), {}, 1);
        ASSERT_EQ(s3.HostPoolFreeBlocks(), 5);

        s3.SubmitRequests({Req("r_s1", MakeTokens(5, 200)), Req("r_s2", MakeTokens(5, 400))});
        CompleteBatchForTest(s3, s3.NextExecutionPlan(DefaultPlanOptions()), {}, 2);
        ASSERT_EQ(s3.HostPoolFreeBlocks(), 1);

        CompleteBatchForTest(s3, s3.NextExecutionPlan(DefaultPlanOptions()), {}, 3);
        ASSERT_EQ(s3.HostPoolFreeBlocks(), 1);

        CompleteBatchForTest(s3, StepExpectSnapshot(s3, DefaultPlanOptions(), "r_ret"), {}, 4);
        ASSERT_EQ(s3.HostPoolFreeBlocks(), 0);
        ASSERT_EQ(s3.HostPoolEffectiveFreeBlocks(), 0);

        ExecutionPlan p5 = s3.NextExecutionPlan(DefaultPlanOptions());
        EXPECT_FALSE(p5.host_pages_to_copy["host_b"].empty());
        const auto* rest = FindRestore(p5);
        EXPECT_TRUE(rest != nullptr && !rest->op_ids.empty());
        EXPECT_TRUE(SchedulerInvariantViolations(s3).empty());
    }

    // Part B: CompactHostParents preserves PreferredParent when vacating into another retained dedicated parent.
    {
        const std::vector<CacheGroupSpec> swa_specs{
            CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                           .sliding_window = 6,
                           .cache_blocks_per_lcm_block = 1,
                           .block_granularity = 2,
                           .primary_tier = CacheTier::kHost},
        };
        BlockPool device_pool{4, {1}}, host_pool{4, {4}};
        host_pool.SetAffinityThresholdPages(1);
        CacheCoordinator coordinator =
            MakeTestCoordinator(swa_specs, 2, device_pool, &host_pool, false, false, &host_pool);

        std::vector<BlockTable> t(1);
        std::vector<std::vector<CacheBlockRef>> ci(1);
        ASSERT_TRUE(AdmitForTest(coordinator, t, /*num_tokens=*/10).has_value());
        ASSERT_EQ(t[0].PreferredParentId(), 2);
        coordinator.ReclaimExpired(t, /*num_computed_tokens=*/10);
        ASSERT_EQ(host_pool.OccupiedCount(1), 2);
        ASSERT_EQ(host_pool.OccupiedCount(2), 1);

        std::vector<CacheCoordinator::HostCompactionTarget> targets{
            {.request_pool_index = 1, .tables = t, .copy_in_blocks = ci},
        };
        const auto res = coordinator.CompactHostParents(targets, /*parents_needed=*/1);
        ASSERT_EQ(res.parents_freed, 1);
        EXPECT_FALSE(host_pool.BoundGroup(2).has_value());
        EXPECT_EQ(t[0].PreferredParentId(), 1);
        EXPECT_EQ(t[0].PreferredParent().binding_generation, host_pool.BindingGeneration(1));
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
    ASSERT_TRUE(coordinator
                    .Admit(coordinator.Prober().ProbePrefix({}), grow_demands, p0_prog, {}, std::nullopt,
                           a1->access_epoch, {}, {})
                    .has_value());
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
    SchedulerConfig cfg;
    cfg.role = Role::kFused;
    cfg.prefix_granularity = 4;
    cfg.max_scheduled_tokens = 64;
    cfg.max_batch_size = 4;
    cfg.max_resident_requests = 4;
    cfg.device_allocator.total_pages = 5;
    cfg.host_allocator.total_pages = 5;
    cfg.snapshot_allocator.total_pages = 1;
    cfg.max_retracted_requests = 2;
    cfg.disable_l2_cache = true;
    cfg.disable_prefix_cache = true;
    cfg.host_affinity_threshold_pages = 1;
    cfg.debug_force_retraction_interval = 3;
    cfg.debug_force_retraction_max_per_request = 1;
    cfg.cache_groups = {HostGroupCfg("host_full", 4, 17), StateGroupCfg("state", 5)};
    cfg.host_group_packing = {4, 1};
    Scheduler scheduler{cfg};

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
    EXPECT_FALSE(p3.host_pages_to_copy["host_full"].empty());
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
        StoreHostL2(coordinator, host_pool, 0, "k" + std::to_string(i), static_cast<std::uint64_t>(i + 1),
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

}  // namespace
}  // namespace tokenspeed::test
