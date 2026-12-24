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

// End-to-end scenario tests for L3 storage prefetch and clearing, prefix hits,
// prefix replay, decode caching, streaming L2 sink, Host hits, and bounded replay.

#include "cache/coordinator/gds_rank_worker.h"
#include "cache_scenarios_test_fixture.h"
#include "scheduler_invariants_oracle.h"

#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <tuple>

#include <spdlog/sinks/ostream_sink.h>
#include <spdlog/spdlog.h>

namespace tokenspeed::test {

namespace {

std::pair<bool, std::string> ClearL1CacheWithCapturedLog(Scheduler* scheduler) {
    std::ostringstream output;
    auto previous_logger = spdlog::default_logger();
    auto sink = std::make_shared<spdlog::sinks::ostream_sink_mt>(output);
    auto logger = std::make_shared<spdlog::logger>("clear-l1-cache-test", std::move(sink));
    logger->set_pattern("%v");
    logger->set_level(spdlog::level::info);
    spdlog::set_default_logger(std::move(logger));
    const bool cleared = scheduler->ClearL1Cache();
    spdlog::set_default_logger(std::move(previous_logger));
    return {cleared, output.str()};
}

}  // namespace

// The D role's admission probes Device alone: its cache arrives by the
// ordinary remote landing, so even with L3 enabled and storage allowed it
// must never start a query, a GET or a backup. Dropping the kD check in
// prepareStorage would emit a StorageQueryOperation at this plan.
class L3DecodeRoleSuite : public SchedulerTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = SchedulerTestSuite::MakeConfig();
        cfg.role = Role::kD;
        cfg.enable_l3_storage = true;
        cfg.storage_config = StorageConfig{16,
                                           32,
                                           cfg.host_allocator.total_pages - 1,
                                           64,
                                           32,
                                           2,
                                           100,
                                           100,
                                           StoragePressure{16, 1048576, 1000},
                                           StoragePressure{8, 524288, 500}};
        for (CacheGroupConfig& group : cfg.cache_groups) {
            group.transfer_policy = CacheTransferPolicy::FullSuffix;
        }
        SetTestSnapshotPool(cfg);
        return cfg;
    }

    void SendBootstrapped(const std::string& request_id) {
        ExecutionEvent event;
        event.With(pd::BootstrappedEvent{request_id});
        scheduler_->Advance(std::move(event));
    }
};

TEST_F(L3DecodeRoleSuite, TheDecodeRoleNeverPreparesStorage) {
    Submit(MakeRequestSpec("r1", /*num_pages=*/4));
    // Storage healthy and idle: a role that prepares storage would query now.
    ExecutionEvent tick;
    tick.With(cache::StorageTick{1, true, true, StoragePressure{0, 0, 0}});
    scheduler_->Advance(std::move(tick));
    SendBootstrapped("r1");
    const ExecutionPlan plan = PlanOnce();
    EXPECT_TRUE(ExtractCacheOpsOfKind<StorageOperation>(plan).empty());
    const ForwardBatch* admission = FindRemoteAdmission(plan);
    ASSERT_NE(admission, nullptr);
    EXPECT_EQ(admission->request_ids, std::vector<std::string>{"r1"});
    EXPECT_EQ(admission->extend_prefix_lens.at(0), 0) << "the whole prompt is the peer's work";
}

TEST_F(L3DecodeRoleSuite, AClosedPressureGateIsNotADecodeBypass) {
    // The gate closes at the high watermark, but a request that never
    // prepares storage is not "skipped by pressure".
    ExecutionEvent tick;
    tick.With(cache::StorageTick{1, true, true, StoragePressure{16, 0, 0}});
    scheduler_->Advance(std::move(tick));
    Submit(MakeRequestSpec("r1", /*num_pages=*/4));
    SendBootstrapped("r1");
    const ExecutionPlan plan = PlanOnce();
    EXPECT_TRUE(ExtractCacheOpsOfKind<StorageOperation>(plan).empty());
    EXPECT_TRUE(scheduler_->GetStorageStats().pressure_gate_closed);
    EXPECT_EQ(scheduler_->GetStorageStats().pressure_bypasses, 0);
}

// The L3 prefetch window (operations/storage.cpp): the lookahead opens at
// most max_prefetch_tokens past the local hit, and a gap below
// min_prefetch_tokens starts nothing. Both edges are observable in the
// emitted query's keys.
class L3PrefetchWindowSuite : public SchedulerTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = SchedulerTestSuite::MakeConfig();
        cfg.device_allocator.total_pages = 128;
        cfg.host_allocator.total_pages = 64;
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        cfg.max_scheduled_tokens = 128;
        for (CacheGroupConfig& group : cfg.cache_groups) {
            group.total_pages = cfg.device_allocator.total_pages;
        }
        cfg.enable_l3_storage = true;
        cfg.storage_config = StorageConfig{16,
                                           32,
                                           cfg.host_allocator.total_pages - 1,
                                           64,
                                           32,
                                           2,
                                           100,
                                           100,
                                           StoragePressure{16, 1048576, 1000},
                                           StoragePressure{8, 524288, 500}};
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

TEST_F(L3PrefetchWindowSuite, TheLookaheadStopsAtMaxPrefetchTokensPastTheLocalHit) {
    // "warm" leaves [1 2 3 4] in the Device cache but its last page stays the
    // replay tail while it decodes, so "long" probes a 2-token local hit.
    // The window opens at 2 + 32 = 34 tokens, so the query covers pages
    // 2..17 only: 16 keys, not the 32 an uncapped remainder would fill
    // (max_keys_per_operation).
    Submit(MakeRequestSpec("warm", /*num_pages=*/2));
    PlanOnce();
    SendForwardDone("warm", {42});

    Submit(MakeRequestSpec("long", /*num_pages=*/40));
    ExecutionEvent tick;
    tick.With(cache::StorageTick{1, false, true, StoragePressure{0, 0, 0}});
    scheduler_->Advance(std::move(tick));
    const ExecutionPlan plan = PlanOnce();
    const auto queries = ExtractCacheOpsOfKind<StorageOperation>(plan);
    ASSERT_EQ(queries.size(), 1u);
    const auto& query = std::get<StorageQueryOperation>(std::get<StorageOperation>(queries.front()));
    EXPECT_EQ(query.keys.size(), 16u);
}

TEST_F(L3PrefetchWindowSuite, AGapBelowMinPrefetchTokensStartsNoQuery) {
    // A finished "warm" leaves its whole 78-token prefix matchable; "long"
    // adds a single cacheable token past it. The gap (1) is below
    // min_prefetch_tokens (2), so "long" takes the ordinary admission with
    // its local hit and no query starts.
    Submit(MakeRequestSpec("warm", /*num_pages=*/39));
    PlanOnce();
    SendForwardDone("warm", {42});
    SendFinish("warm");
    PlanOnce();  // the finish settles; the pages stay cached

    Submit(MakeRequestSpec("long", /*num_pages=*/40));
    ExecutionEvent tick;
    tick.With(cache::StorageTick{1, true, true, StoragePressure{0, 0, 0}});
    scheduler_->Advance(std::move(tick));
    const ExecutionPlan plan = PlanOnce();
    EXPECT_TRUE(ExtractCacheOpsOfKind<StorageOperation>(plan).empty());
    const ForwardBatch* batch = FindForwardBatch(plan);
    ASSERT_NE(batch, nullptr);
    EXPECT_EQ(batch->request_ids, std::vector<std::string>{"long"});
}

// The pre-admission state that waits on an L3 operation leases it
// (StorageLease), and so does the Ready data a finished GET leaves: an abort
// ends the state and with it the lease, with no storage-specific call.
class L3LeaseLifetimeSuite : public L3PrefetchWindowSuite {
protected:
    void Tick(std::int64_t now_us, bool allow_forward) {
        ExecutionEvent tick;
        tick.With(cache::StorageTick{now_us, allow_forward, /*allow_storage=*/true, StoragePressure{0, 0, 0}});
        scheduler_->Advance(std::move(tick));
    }

    // The one storage op the plan emits.
    static StorageOperation OnlyStorageOp(const ExecutionPlan& plan) {
        const std::vector<CacheOperation> ops = ExtractCacheOpsOfKind<StorageOperation>(plan);
        EXPECT_EQ(ops.size(), 1u);
        return ops.empty() ? StorageOperation{} : std::get<StorageOperation>(ops.front());
    }

    void Retire(std::uint64_t op_id, std::size_t num_keys) {
        ExecutionEvent done;
        done.With(cache::StorageDone{op_id, std::vector<std::uint8_t>(num_keys, 1), /*retired=*/true,
                                     std::vector<std::uint8_t>(num_keys, 0)});
        scheduler_->Advance(std::move(done));
    }
};

TEST_F(L3LeaseLifetimeSuite, AnAbortWhilePrefetchingCancelsTheQuery) {
    Submit(MakeRequestSpec("r", /*num_pages=*/8));
    Tick(1, /*allow_forward=*/true);
    const auto query = std::get<StorageQueryOperation>(OnlyStorageOp(PlanOnce()));
    ASSERT_EQ(scheduler_->GetStorageStats().waiting_requests, 1u);

    SendAbortEvent("r");
    EXPECT_EQ(scheduler_->GetStorageStats().waiting_requests, 0u);
    // The runtime holds the query already: it is cancelled, and its ticket
    // stays until the runtime retires it.
    EXPECT_EQ(std::get<StorageCancelOperation>(OnlyStorageOp(PlanOnce())).op_id, query.op_id);
    EXPECT_TRUE(scheduler_->StoragePending());
    Retire(query.op_id, query.keys.size());
    EXPECT_FALSE(scheduler_->StoragePending());
}

TEST_F(L3LeaseLifetimeSuite, AnAbortReleasesTheReadyDataItHolds) {
    Submit(MakeRequestSpec("r", /*num_pages=*/8));
    Tick(1, /*allow_forward=*/true);
    const auto query = std::get<StorageQueryOperation>(OnlyStorageOp(PlanOnce()));
    Retire(query.op_id, query.keys.size());
    const auto get = std::get<StorageGetOperation>(OnlyStorageOp(PlanOnce()));
    Retire(get.op_id, get.keys.size());
    // With forwards held back, the request leaves Prefetching holding its
    // Ready data instead of being admitted on it.
    Tick(2, /*allow_forward=*/false);
    PlanOnce();
    ASSERT_EQ(scheduler_->GetStorageStats().ready_requests, 1u);
    ASSERT_EQ(scheduler_->StorageHeldBlocks(), get.keys.size());
    ASSERT_EQ(scheduler_->HostPoolPinnedBlocks(), static_cast<std::int32_t>(get.keys.size()));

    SendAbortEvent("r");
    EXPECT_EQ(scheduler_->GetStorageStats().ready_requests, 0u);
    EXPECT_EQ(scheduler_->StorageHeldBlocks(), 0u);
    EXPECT_FALSE(scheduler_->StoragePending());
    EXPECT_EQ(scheduler_->HostPoolPinnedBlocks(), 0) << "the read's Host entries stay cached, unpinned";
    EXPECT_EQ(scheduler_->HostPoolCachedBlocks(), static_cast<std::int32_t>(get.keys.size()));
}

TEST_F(L3LeaseLifetimeSuite, ClearPreparationDetachesAReadyLeaseSoHealthyStorageCanDrain) {
    Submit(MakeRequestSpec("r", /*num_pages=*/8));
    Tick(1, /*allow_forward=*/true);
    const auto query = std::get<StorageQueryOperation>(OnlyStorageOp(PlanOnce()));
    Retire(query.op_id, query.keys.size());
    const auto get = std::get<StorageGetOperation>(OnlyStorageOp(PlanOnce()));
    Retire(get.op_id, get.keys.size());
    Tick(2, /*allow_forward=*/false);
    PlanOnce();
    ASSERT_EQ(scheduler_->GetStorageStats().ready_requests, 1u);
    ASSERT_TRUE(scheduler_->StorageCurrentPending());
    ASSERT_TRUE(scheduler_->StorageProgressPending()) << "Ready can still advance through admission or expiry";
    ASSERT_TRUE(scheduler_->StorageNonStorageClearable());

    scheduler_->CancelStorageForClear();
    EXPECT_FALSE(scheduler_->StorageCurrentPending());
    EXPECT_FALSE(scheduler_->StorageProgressPending());
    EXPECT_FALSE(scheduler_->StoragePending());
    EXPECT_EQ(scheduler_->GetStorageStats().ready_requests, 0u);
    EXPECT_EQ(scheduler_->StorageHeldBlocks(), 0u);
    EXPECT_TRUE(scheduler_->CanClearCache());
}

TEST_F(L3LeaseLifetimeSuite, ClearPreparationDetachesAnAttachedQueryUntilItsRealRetirement) {
    Submit(MakeRequestSpec("r", /*num_pages=*/8));
    Tick(1, /*allow_forward=*/true);
    const auto query = std::get<StorageQueryOperation>(OnlyStorageOp(PlanOnce()));
    ASSERT_TRUE(scheduler_->StorageNonStorageClearable());
    scheduler_->CancelStorageForClear();
    EXPECT_TRUE(scheduler_->StorageCurrentPending());
    EXPECT_EQ(scheduler_->GetStorageStats().waiting_requests, 0u);
    Tick(2, /*allow_forward=*/false);
    EXPECT_EQ(std::get<StorageCancelOperation>(OnlyStorageOp(PlanOnce())).op_id, query.op_id);
    Retire(query.op_id, query.keys.size());
    EXPECT_FALSE(scheduler_->StorageCurrentPending());
    EXPECT_FALSE(scheduler_->StoragePending());
}

class L3HybridGdsClearSuite : public L3LeaseLifetimeSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = L3LeaseLifetimeSuite::MakeConfig();
        cfg.cache_groups = {
            CacheGroupConfig{.group_id = "kv",
                             .block_granularity = 2,
                             .total_pages = cfg.device_allocator.total_pages,
                             .attn_kind = AttnKind::kFull,
                             .transfer_policy = CacheTransferPolicy::FullSuffix},
            CacheGroupConfig{.group_id = "state",
                             .block_granularity = 0,
                             .total_pages = cfg.device_allocator.total_pages,
                             .attn_kind = AttnKind::kState,
                             .transfer_policy = CacheTransferPolicy::LatestSnapshot},
        };
        cfg.prefix_cache_evict_policy = "gds";
        cfg.prefix_cache_gds_prefill_cost = std::array<double, 2>{1.0, 0.0};
        SetTestSnapshotPool(cfg);
        return WithHostPackingFromDevice(cfg);
    }
};

TEST_F(L3HybridGdsClearSuite, ClearCacheRetainingStorageWithPendingPrefetchingGetUnderGdsHybrid) {
    Submit(MakeRequestSpec("r", /*num_pages=*/8));
    Tick(1, /*allow_forward=*/false);
    const auto query = std::get<StorageQueryOperation>(OnlyStorageOp(PlanOnce()));
    Retire(query.op_id, query.keys.size());
    const auto get = std::get<StorageGetOperation>(OnlyStorageOp(PlanOnce()));
    const auto& coordinator = SchedulerTestAccess::Coordinator(*scheduler_);
    ASSERT_GT(coordinator.Store().Boundaries().Size(), 0u);
    ASSERT_EQ(coordinator.Store().Checkpoints().Size(), 1u);

    ASSERT_TRUE(scheduler_->CanClearCacheRetainingStorage());
    ASSERT_TRUE(scheduler_->ClearCacheRetainingStorage());
    EXPECT_TRUE(SchedulerInvariantViolations(*scheduler_).empty());
    EXPECT_EQ(coordinator.Store().Boundaries().Size(), 0u);
    EXPECT_EQ(coordinator.Store().Checkpoints().Size(), 0u);
    {
        const auto snap = coordinator.Evictor().GdsRanker()->SyncAndSnapshot();
        ASSERT_NE(snap, nullptr);
        EXPECT_EQ(snap->total_boundary_nodes, 0u);
        EXPECT_EQ(snap->total_checkpoints, 0u);
    }

    Retire(get.op_id, get.keys.size());
    EXPECT_FALSE(scheduler_->StoragePending());
    EXPECT_TRUE(SchedulerInvariantViolations(*scheduler_).empty());
    EXPECT_TRUE(ClearedCacheViolations(*scheduler_).empty());
}

class L3BackupClearSuite : public L3LeaseLifetimeSuite {
protected:
    StoragePutOperation StartBackup() {
        auto& coordinator = SchedulerTestAccess::Coordinator(*scheduler_);
        auto& storage = SchedulerTestAccess::Storage(*scheduler_);
        // The final token is replayed, leaving one complete two-token prefix.
        const auto hashes = scheduler_->PrefixHashesForTokens({1, 2, 3});
        const auto keys = coordinator.Store().ExpandPrefixKeys(hashes);
        for (const auto& key : keys) {
            auto source = coordinator.Host().AcquireHostBlock(static_cast<std::int32_t>(key.group_id), 0);
            coordinator.Host().CacheHostBlock(source, key, std::nullopt);
        }
        storage.QueueBackups(keys);
        Tick(1, /*allow_forward=*/false);
        return std::get<StoragePutOperation>(OnlyStorageOp(PlanOnce()));
    }

    void FreezeStorage(std::int64_t now_us) {
        ExecutionEvent tick;
        tick.With(cache::StorageTick{now_us, false, false, StoragePressure{0, 0, 0}});
        scheduler_->Advance(std::move(tick));
    }
};

TEST_F(SchedulerTestSuite, OrdinaryClearPreservesUnindexedOwnersWithoutRequiringRecoveryPreflight) {
    ASSERT_FALSE(scheduler_->StoragePending());
    auto& coordinator = SchedulerTestAccess::Coordinator(*scheduler_);
    auto& device = SchedulerTestAccess::Pool(*scheduler_);
    auto private_device = device.AcquireBlock(0);
    auto private_host = coordinator.Host().AcquireHostBlock(0, 0);
    ASSERT_TRUE(private_device && private_host);
    const auto private_device_location = private_device->Location();
    const auto private_host_location = private_host->Location();
    const CacheKey key{.group_id = 0, .content_hash = ContentHash{"ordinary-clear"}};
    auto indexed_device = device.AcquireBlock(0);
    coordinator.GroupPrefixIndex(0).Register(device, indexed_device, key, 1, -1, CacheBoundaryKind::kChunk, nullptr,
                                             {});
    EXPECT_FALSE(scheduler_->CanClearCache()) << "ordinary indexed Device pins remain protected";
    EXPECT_FALSE(scheduler_->CanPrepareStorageClear());
    indexed_device.reset();
    auto indexed_host = coordinator.Host().AcquireHostBlock(0, 0);
    coordinator.Host().CacheHostBlock(indexed_host, key, std::nullopt);
    indexed_host.reset();

    EXPECT_TRUE(scheduler_->CanClearCache());
    EXPECT_TRUE(scheduler_->CanPrepareStorageClear());
    EXPECT_FALSE(scheduler_->CanClearCacheRetainingStorage());
    ASSERT_TRUE(scheduler_->ClearCache());
    EXPECT_EQ(coordinator.GroupPrefixIndex(0).NumEntries(device), 0);
    EXPECT_EQ(scheduler_->HostPoolCachedBlocks(), 0);
    EXPECT_TRUE(device.IsOccupied(private_device_location));
    EXPECT_TRUE(private_host->IsOwnedBy(*coordinator.Store().HostPool()));
    EXPECT_TRUE(coordinator.Store().HostPool()->IsOccupied(private_host_location));
}

TEST_F(L3BackupClearSuite, AHealthyPutCanDrainBesideAnUnindexedDeviceOwnerBeforeAnOrdinaryClear) {
    const auto put = StartBackup();
    auto& device = SchedulerTestAccess::Pool(*scheduler_);
    auto private_device = device.AcquireBlock(0);
    ASSERT_TRUE(private_device);
    const auto location = private_device->Location();
    const auto operations = scheduler_->GetStorageStats().operations;
    const auto held_blocks = scheduler_->StorageHeldBlocks();
    EXPECT_TRUE(scheduler_->CanPrepareStorageClear());
    EXPECT_TRUE(scheduler_->StorageNonStorageClearable());
    EXPECT_FALSE(scheduler_->CanClearCache());
    EXPECT_FALSE(scheduler_->CanClearCacheRetainingStorage());
    EXPECT_EQ(scheduler_->GetStorageStats().operations, operations);
    EXPECT_EQ(scheduler_->StorageHeldBlocks(), held_blocks);
    EXPECT_TRUE(ExtractCacheOpsOfKind<StorageOperation>(PlanOnce()).empty());

    Retire(put.op_id, put.keys.size());
    EXPECT_FALSE(scheduler_->StoragePending());
    EXPECT_TRUE(scheduler_->CanClearCache());
    ASSERT_TRUE(scheduler_->ClearCache());
    EXPECT_TRUE(device.IsOccupied(location));
    EXPECT_EQ(device.NumOccupiedSlots(), 1);
}

TEST_F(L3BackupClearSuite, UnsafeRecoveryStillRejectsAnUnindexedDeviceOwnerWithoutCancellingThePut) {
    const auto put = StartBackup();
    auto& device = SchedulerTestAccess::Pool(*scheduler_);
    auto private_device = device.AcquireBlock(0);
    ASSERT_TRUE(private_device);
    ExecutionEvent unknown;
    unknown.With(cache::StorageDone{put.op_id, std::vector<std::uint8_t>(put.keys.size(), 0), false,
                                    std::vector<std::uint8_t>(put.keys.size(), 0)});
    scheduler_->Advance(std::move(unknown));

    EXPECT_TRUE(scheduler_->CanPrepareStorageClear());
    EXPECT_FALSE(scheduler_->CanClearCacheRetainingStorage());
    EXPECT_FALSE(scheduler_->ClearCacheRetainingStorage());
    EXPECT_TRUE(ExtractCacheOpsOfKind<StorageOperation>(PlanOnce()).empty());
    EXPECT_EQ(scheduler_->StorageBlockingQuarantined(), 1u);
    EXPECT_EQ(scheduler_->StorageHeldBlocks(), put.keys.size());
    EXPECT_EQ(scheduler_->GetStorageStats().retained_operations, 0u);
    EXPECT_TRUE(private_device->IsOwnedBy(device));
}

TEST_F(L3BackupClearSuite, FreezingStorageDoesNotCancelADispatchedPut) {
    const auto put = StartBackup();
    const auto held = scheduler_->StorageHeldBlocks();
    ASSERT_GT(held, 0u);
    FreezeStorage(2);
    for (int round = 0; round < 3; ++round) {
        EXPECT_TRUE(ExtractCacheOpsOfKind<StorageOperation>(PlanOnce()).empty());
        EXPECT_EQ(scheduler_->StorageHeldBlocks(), held);
    }
    Retire(put.op_id, put.keys.size());
    EXPECT_FALSE(scheduler_->StoragePending());
    for (const auto& key : put.keys) EXPECT_TRUE(SchedulerTestAccess::Storage(*scheduler_).WasPublished(key));
}

TEST_F(L3BackupClearSuite, RejectedRecoveryWithAPrivateHostOwnerDoesNotCancelADispatchedPut) {
    const auto put = StartBackup();
    auto& coordinator = SchedulerTestAccess::Coordinator(*scheduler_);
    auto private_host = coordinator.Host().AcquireHostBlock(0, 0);
    ASSERT_TRUE(private_host);
    EXPECT_TRUE(scheduler_->CanPrepareStorageClear());
    EXPECT_FALSE(scheduler_->CanClearCacheRetainingStorage());
    EXPECT_FALSE(scheduler_->ClearCache());
    EXPECT_FALSE(scheduler_->ClearCacheRetainingStorage());
    EXPECT_TRUE(ExtractCacheOpsOfKind<StorageOperation>(PlanOnce()).empty());
    EXPECT_EQ(scheduler_->StorageHeldBlocks(), put.keys.size());
    private_host.reset();
    Retire(put.op_id, put.keys.size());
    for (const auto& key : put.keys) EXPECT_TRUE(SchedulerTestAccess::Storage(*scheduler_).WasPublished(key));
}

TEST_F(L3BackupClearSuite, RejectedClearWithAPeerExportDoesNotCancelADispatchedPut) {
    const auto put = StartBackup();
    auto& coordinator = SchedulerTestAccess::Coordinator(*scheduler_);
    const auto hashes = scheduler_->PrefixHashesForTokens({1, 2, 3});
    auto peer = coordinator.ExportPrefix(coordinator.Prober().ProbePrefix(hashes));
    ASSERT_FALSE(peer.blocks.empty());
    EXPECT_FALSE(scheduler_->StorageNonStorageClearable());
    EXPECT_FALSE(scheduler_->ClearCache());
    EXPECT_FALSE(scheduler_->ClearCacheRetainingStorage());
    EXPECT_TRUE(ExtractCacheOpsOfKind<StorageOperation>(PlanOnce()).empty());
    EXPECT_EQ(scheduler_->StorageHeldBlocks(), put.keys.size());
    peer.blocks.clear();
    Retire(put.op_id, put.keys.size());
    for (const auto& key : put.keys) EXPECT_TRUE(SchedulerTestAccess::Storage(*scheduler_).WasPublished(key));
}

class L3LoneNoProgressSuite : public L3BackupClearSuite {
protected:
    std::vector<CacheBlockRef> BlockDeviceAndSubmit() {
        // These owners are outside every request, as external cache users can
        // be. The lone prompt fits its configured limit, but no Device parent
        // can be freed by eviction or compaction.
        auto& pool = SchedulerTestAccess::Pool(*scheduler_);
        auto held = pool.AcquireBlocks(0, scheduler_->AvailableLcmBlocks());
        EXPECT_EQ(scheduler_->AvailableLcmBlocks(), 0);
        ExecutionEvent tick;
        tick.With(cache::StorageTick{2, true, false, StoragePressure{0, 0, 0}});
        scheduler_->Advance(std::move(tick));
        Submit(MakeRequestSpec("impossible", /*num_pages=*/2));
        return held;
    }

    void ExpectLoneNoProgressAbort() {
        for (std::int64_t stalled = 1; stalled < Scheduler::kNoProgressAbortPlans; ++stalled) {
            const auto plan = PlanOnce();
            ASSERT_TRUE(FindForwardBatch(plan)->request_ids.empty()) << stalled;
            ASSERT_TRUE(plan.aborts.empty()) << stalled;
        }
        const auto plan = PlanOnce();
        ASSERT_EQ(plan.aborts.size(), 1u);
        EXPECT_EQ(plan.aborts.front().request_id, "impossible");
        EXPECT_EQ(plan.aborts.front().reason, AbortReason::kNoProgress);
        EXPECT_NE(plan.aborts.front().detail.find(
                      "no progress for " + std::to_string(Scheduler::kNoProgressAbortPlans) + " consecutive plans"),
                  std::string::npos);
    }
};

TEST_F(L3LoneNoProgressSuite, RetainedUnknownIoDoesNotSuppressALoneImpossibleRequestsAbort) {
    const auto put = StartBackup();
    ExecutionEvent unknown;
    unknown.With(cache::StorageDone{put.op_id, std::vector<std::uint8_t>(put.keys.size(), 0), false,
                                    std::vector<std::uint8_t>(put.keys.size(), 0)});
    scheduler_->Advance(std::move(unknown));
    ASSERT_TRUE(scheduler_->ClearCacheRetainingStorage());
    ASSERT_TRUE(scheduler_->StoragePending());
    ASSERT_FALSE(scheduler_->StorageCurrentPending());
    ASSERT_FALSE(scheduler_->StorageProgressPending());
    const auto held = BlockDeviceAndSubmit();
    ExpectLoneNoProgressAbort();
    EXPECT_TRUE(scheduler_->StoragePending());
    EXPECT_EQ(scheduler_->GetStorageStats().retained_operations, 1u);
    EXPECT_EQ(scheduler_->StorageHeldBlocks(), put.keys.size());
    EXPECT_FALSE(scheduler_->CanClearCache()) << "physical unknown ownership still prevents a strict clear";
}

TEST_F(L3LoneNoProgressSuite, CurrentTerminalUnknownIoDoesNotSuppressALoneImpossibleRequestsAbort) {
    const auto put = StartBackup();
    ExecutionEvent unknown;
    unknown.With(cache::StorageDone{put.op_id, std::vector<std::uint8_t>(put.keys.size(), 0), false,
                                    std::vector<std::uint8_t>(put.keys.size(), 0)});
    scheduler_->Advance(std::move(unknown));
    ASSERT_TRUE(scheduler_->StorageCurrentPending());
    ASSERT_FALSE(scheduler_->StorageProgressPending());
    const auto held = BlockDeviceAndSubmit();
    ExpectLoneNoProgressAbort();
    EXPECT_EQ(scheduler_->StorageBlockingQuarantined(), 1u);
    EXPECT_EQ(scheduler_->StorageHeldBlocks(), put.keys.size());
}

TEST_F(L3LoneNoProgressSuite, AnActiveCurrentQuerySuppressesStallCountingUntilItsLeaseAndCompletionRetire) {
    auto& storage = SchedulerTestAccess::Storage(*scheduler_);
    const auto hashes = scheduler_->PrefixHashesForTokens({10, 11, 12});
    const auto keys = scheduler_->ExpandPrefixKeys(hashes);
    auto query = storage.StartQuery(keys, std::vector<std::int32_t>(keys.size(), 2));
    ASSERT_TRUE(query);
    // The real query has already left the scheduler's outbox. No synthetic
    // storage command in a later plan can reset the diagnostic on its behalf.
    ASSERT_EQ(storage.TakeCommands().size(), 1u);
    const auto held = BlockDeviceAndSubmit();
    for (std::int64_t round = 0; round < Scheduler::kNoProgressAbortPlans + 8; ++round) {
        const auto plan = PlanOnce();
        ASSERT_TRUE(plan.aborts.empty()) << round;
        ASSERT_TRUE(scheduler_->StorageProgressPending()) << round;
    }
    ExecutionEvent done;
    done.With(cache::StorageDone{query.OperationId(), std::vector<std::uint8_t>(keys.size(), 0), true,
                                 std::vector<std::uint8_t>(keys.size(), 0)});
    scheduler_->Advance(std::move(done));
    ASSERT_TRUE(scheduler_->StorageProgressPending()) << "an attached completed query still has a state owner";
    query.reset();
    ASSERT_FALSE(scheduler_->StoragePending());
    ASSERT_FALSE(scheduler_->StorageProgressPending());
    ExpectLoneNoProgressAbort();
}

// With KV events on, an L3 read registers Host entries for a prefix this
// engine never published: the boundary tree reports their Host residency,
// and the scheduler, holding no descriptor for them, publishes nothing until
// a publication here describes them.
class L3KvEventsSuite : public L3LeaseLifetimeSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = L3LeaseLifetimeSuite::MakeConfig();
        cfg.enable_kv_cache_events = true;
        return cfg;
    }
};

TEST_F(L3KvEventsSuite, AnL3ReadOfAPrefixNeverPublishedHereIsNotAnEvent) {
    Submit(MakeRequestSpec("r", /*num_pages=*/8));
    Tick(1, /*allow_forward=*/true);
    const auto query = std::get<StorageQueryOperation>(OnlyStorageOp(PlanOnce()));
    Retire(query.op_id, query.keys.size());
    const auto get = std::get<StorageGetOperation>(OnlyStorageOp(PlanOnce()));
    Retire(get.op_id, get.keys.size());
    ASSERT_GT(scheduler_->HostPoolCachedBlocks(), 0) << "the read landed Host entries";
    for (const KvCacheEvent& event : scheduler_->DrainKvEvents()) {
        const auto medium = std::visit([](const auto& e) { return e.medium; }, event);
        EXPECT_NE(medium, KvEventMedium::kHost) << "no Host event without a descriptor";
    }
    // The request aborts: its read's Host entries stay cached, still
    // undescribed, and nothing is reported.
    SendAbortEvent("r");
    PlanOnce();
    EXPECT_TRUE(scheduler_->DrainKvEvents().empty());
}

// End-to-end L3 shared-prefix publication with a sliding-window + sink group:
// WriteThrough streams page 0's sink block alongside window blocks into Host
// and queues all of them for L3 StoragePutOperation; GetSharedPrefixPublication
// stays "pending" until the sink block itself succeeds, then reports "published".
class L3SwaWithSinkPublicationSuite : public SchedulerTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = SchedulerTestSuite::MakeConfig();
        cfg.prefix_granularity = 4;
        cfg.max_scheduled_tokens = 64;
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        CacheGroupConfig full;
        full.group_id = "full";
        full.block_granularity = 4;
        full.total_pages = 32;
        full.attn_kind = AttnKind::kFull;
        full.cache_blocks_per_lcm_block = 1;

        CacheGroupConfig swa_sink;
        swa_sink.group_id = "swa_sink";
        swa_sink.block_granularity = 2;
        swa_sink.total_pages = 32;
        swa_sink.attn_kind = AttnKind::kSlidingWindow;
        swa_sink.sliding_window_tokens = 4;
        swa_sink.sink_tokens = 2;
        swa_sink.cache_blocks_per_lcm_block = 2;

        cfg.cache_groups = {full, swa_sink};
        cfg.host_allocator.total_pages = 32;
        cfg.enable_l3_storage = true;
        cfg.storage_config = StorageConfig{
            16, 32, 31, 64, 32, 4, 100, 100, StoragePressure{16, 1048576, 1000}, StoragePressure{8, 524288, 500}};
        return cfg;
    }

    static std::vector<StoragePutOperation> ExtractPuts(const ExecutionPlan& plan) {
        std::vector<StoragePutOperation> puts;
        for (const auto& op : plan.Operations()) {
            if (const auto* cache = std::get_if<CacheOperation>(&op)) {
                if (const auto* storage = std::get_if<StorageOperation>(cache)) {
                    if (const auto* put = std::get_if<StoragePutOperation>(storage)) puts.push_back(*put);
                }
            }
        }
        return puts;
    }
};

TEST_F(L3SwaWithSinkPublicationSuite, WriteThroughPublishesSinkBlockAndGatesSharedPrefixPublication) {
    // 13-token prompt = 3 complete prefix pages (12 prefix tokens + 1 replay
    // token; 6 SWA blocks: sink block 0 at page 0, middle blocks 1..3,
    // sliding-window blocks 4..5 at page 2).
    const std::vector<std::int32_t> tokens{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13};
    const std::vector<std::string> hashes = scheduler_->PrefixHashesForTokens(tokens);
    ASSERT_EQ(hashes.size(), 3u);
    const CacheKey sink_key{.group_id = 1, .content_hash = ContentHash{hashes[0]}, .page_offset = 0};

    ExecutionEvent tick;
    tick.With(cache::StorageTick{1, /*allow_forward=*/true, /*allow_storage=*/true, StoragePressure{0, 0, 0}});
    scheduler_->Advance(std::move(tick));

    // Request 1 prefills the 12-token prompt; allow_storage=true first issues
    // an L3 query (all miss), then admits, prefills, and writes through to Host.
    Submit(RequestSpec{.request_id = "r1", .tokens = tokens});
    const ExecutionPlan qplan = PlanOnce();
    const auto qops = ExtractCacheOpsOfKind<StorageOperation>(qplan);
    ASSERT_EQ(qops.size(), 1u);
    const auto& query = std::get<StorageQueryOperation>(std::get<StorageOperation>(qops.front()));
    ExecutionEvent qdone;
    qdone.With(cache::StorageDone{query.op_id, std::vector<std::uint8_t>(query.keys.size(), 0), true,
                                  std::vector<std::uint8_t>(query.keys.size(), 0)});
    scheduler_->Advance(std::move(qdone));

    const ExecutionPlan p1 = PlanOnce();
    ASSERT_NE(FindForwardBatch(p1), nullptr);
    SendForwardDone("r1", {99});
    const ExecutionPlan p2 = PlanOnce();
    AckWriteBacks(p2);

    // WriteBackDone queued every Host-published key (including SWA sink block 0)
    // as L3 backups; the next plan emits StoragePutOperation carrying sink_key.
    const ExecutionPlan put_plan = PlanOnce();
    const auto puts = ExtractPuts(put_plan);
    ASSERT_EQ(puts.size(), 1u);
    const auto& put = puts.front();
    const auto sink_it = std::ranges::find(put.keys, sink_key);
    ASSERT_NE(sink_it, put.keys.end()) << "L3 write-through backup must include the SWA sink block";
    const auto sink_idx = static_cast<std::size_t>(sink_it - put.keys.begin());

    // Fail ONLY the sink key in the first PUT: every Full block and SWA window
    // block is published, yet GetSharedPrefixPublication must stay "pending".
    std::vector<std::uint8_t> partial_ok(put.keys.size(), 1);
    partial_ok[sink_idx] = 0;
    ExecutionEvent put_partial_done;
    put_partial_done.With(
        cache::StorageDone{put.op_id, partial_ok, /*retired=*/true, std::vector<std::uint8_t>(put.keys.size(), 0)});
    scheduler_->Advance(std::move(put_partial_done));
    const auto before_sink = scheduler_->GetSharedPrefixPublication(tokens, 12);
    EXPECT_EQ(before_sink.status, "pending");
    EXPECT_EQ(before_sink.confirmed_prefix_tokens, 0);

    // Re-queue and succeed the sink key: GetSharedPrefixPublication now flips
    // to "published" with all 12 prefix tokens confirmed.
    SchedulerTestAccess::Storage(*scheduler_).QueueBackups(std::span{&sink_key, 1});
    const ExecutionPlan put_sink_plan = PlanOnce();
    const auto sink_puts = ExtractPuts(put_sink_plan);
    ASSERT_EQ(sink_puts.size(), 1u);
    ASSERT_EQ(sink_puts.front().keys, std::vector<CacheKey>{sink_key});
    ExecutionEvent put_sink_done;
    put_sink_done.With(cache::StorageDone{sink_puts.front().op_id, {1}, /*retired=*/true, {0}});
    scheduler_->Advance(std::move(put_sink_done));

    const auto after_sink = scheduler_->GetSharedPrefixPublication(tokens, 12);
    EXPECT_EQ(after_sink.status, "published");
    EXPECT_EQ(after_sink.confirmed_prefix_tokens, 12);
}

// The session a request names is registered at its first admission for as
// long as the request lives, so everything it publishes carries it: the
// prompt pages its first decode publishes and the tail its finish publishes.
class SessionCacheHintSuite : public SchedulerTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = SchedulerTestSuite::MakeConfig();
        cfg.disable_l2_cache = true;  // Device entries only
        return cfg;
    }
};

TEST_F(SessionCacheHintSuite, EveryPublicationOfARequestCarriesItsSession) {
    RequestSpec spec = MakeRequestSpec("r", /*num_pages=*/3);
    spec.session_id = "s";
    Submit(spec);
    PlanOnce();
    SendForwardDone("r", {42});
    PlanOnce();  // the first decode publishes the three prompt pages
    SendForwardDone("r", {43});
    SendFinish("r");  // the finish publishes the tail [42]
    PlanOnce();
    EXPECT_EQ(scheduler_->DemoteSession("s", /*ended=*/false), 4u);
}

// ---------------------------------------------------------------------------
// Cross-request prefix hits, end to end: admission match -> FSM claim -> input
// window starts past the hit (disable_prefix_cache=false, W=32).
// ---------------------------------------------------------------------------
class PrefixHitSuite : public SchedulerTestSuite {
protected:
    virtual std::int32_t SlidingWindowTokens() const { return 32; }
    virtual bool DisablePrefixCache() const { return false; }
    virtual std::int32_t TotalPages() const { return 64; }

    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg{};
        cfg.prefix_granularity = 2;
        cfg.device_allocator.total_pages = TotalPages();
        cfg.host_allocator.total_pages = TotalPages();
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        cfg.max_scheduled_tokens = 64;
        cfg.max_batch_size = 8;
        cfg.max_resident_requests = cfg.max_batch_size;
        cfg.enable_l3_storage = false;
        cfg.disable_l2_cache = true;
        cfg.disable_prefix_cache = DisablePrefixCache();

        cfg.cache_groups = {
            MakeGroup("full", cfg.prefix_granularity, cfg.device_allocator.total_pages, AttnKind::kFull),
            MakeGroup("swa", cfg.prefix_granularity, cfg.device_allocator.total_pages, AttnKind::kSlidingWindow,
                      SlidingWindowTokens()),
        };
        SetTestSnapshotPool(cfg);
        return cfg;
    }

    RequestSpec MakeSpecWithTokens(const std::string& id, std::vector<std::int32_t> tokens) {
        return RequestSpec{.request_id = id, .tokens = std::move(tokens)};
    }

    // Prefill -> one decode round -> finish; returns the PREFILL op's per-group
    // rows. The decode round is load-bearing: the finalize registers the page
    // hashes, and finish frees the blocks WITH hashes intact (still matchable).
    std::map<std::string, std::vector<std::int32_t>> RunLifecycle(const RequestSpec& spec) {
        Submit(spec);
        ExecutionPlan prefill = PlanOnce();
        const ForwardBatch* op = FindForwardBatch(prefill);
        EXPECT_NE(op, nullptr);
        std::map<std::string, std::vector<std::int32_t>> rows;
        if (op != nullptr) {
            for (const auto& [gid, table] : op->BlockTables()) {
                rows[gid] = table.at(0);
            }
        }
        SendForwardDone(spec.request_id, {9001});
        PlanOnce();  // PrefillDone -> Decoding: finalize registers the hashes
        SendForwardDone(spec.request_id, {9002});
        SendFinish(spec.request_id);
        PlanOnce();  // reap
        return rows;
    }

    static void ExpectRowPrefixEq(const std::vector<std::int32_t>& row,
                                  const std::vector<std::int32_t>& expected_prefix, const char* what) {
        ASSERT_GE(row.size(), expected_prefix.size()) << what;
        for (std::size_t i = 0; i < expected_prefix.size(); ++i) {
            EXPECT_EQ(row[i], expected_prefix[i]) << what << " slot " << i;
        }
    }
};

TEST_F(PrefixHitSuite, TwoRequestsSharePrefixReusePages) {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();

    const auto r1_rows = RunLifecycle(MakeRequestSpec("r1", /*num_pages=*/4));
    ASSERT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start) << "r1 must fully reclaim before r2 runs";
    ASSERT_EQ(r1_rows.at("full").size(), 5u);
    ASSERT_EQ(r1_rows.at("swa").size(), 5u);

    // r2: 12 tokens, first 8 == r1's. Hit: cap = (12-1)/2 = 5 pages; r1
    // registered 4, r2's page-4 hash chains off different tail tokens -> full
    // hits 4; swa (W=32, needed 16 > 4) keeps 4 -> fixpoint 4 blocks = 8 tokens.
    std::vector<std::int32_t> r2_tokens =
        MakeAlignedTokens(/*num_pages=*/4, PrefixGranularity());  // tokens 1..8 == r1's
    const std::vector<std::int32_t> tail = MakeTokens(/*count=*/4, /*start=*/901);
    r2_tokens.insert(r2_tokens.end(), tail.begin(), tail.end());
    Submit(MakeSpecWithTokens("r2", r2_tokens));

    ExecutionPlan plan = PlanOnce();
    const ForwardBatch* op = FindForwardBatch(plan);
    ASSERT_NE(op, nullptr);
    ASSERT_EQ(op->request_ids.size(), 1u);

    EXPECT_EQ(op->input_lengths.at(0), 4);
    EXPECT_EQ(op->extend_prefix_lens.at(0), 8);
    EXPECT_EQ(op->prefill_lengths.at(0), 12);
    EXPECT_EQ(op->input_ids, tail);
    // Complete group rows contain 4 claimed + ceil(4/2) fresh + 1
    // preallocated decode page = 7.
    EXPECT_EQ(op->BlockTables().at("full").at(0).size(), 7u);
    EXPECT_EQ(op->BlockTables().at("swa").at(0).size(), 7u);

    const std::vector<std::int32_t> full_prefix(r1_rows.at("full").begin(), r1_rows.at("full").begin() + 4);
    const std::vector<std::int32_t> swa_prefix(r1_rows.at("swa").begin(), r1_rows.at("swa").begin() + 4);
    ExpectRowPrefixEq(op->BlockTables().at("full").at(0), full_prefix, "full row");
    ExpectRowPrefixEq(op->BlockTables().at("swa").at(0), swa_prefix, "swa row");

    // Pool: 4 hit blocks/group remain active, 2 fresh blocks/group are
    // acquired, and 1 decode-reserve block/group is physically held.
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start - 14);

    // Finalize registers pages 4..5 and consumes the existing reservation.
    SendForwardDone("r2", {199});
    ExecutionPlan decode = PlanOnce();
    ASSERT_NE(FindForwardBatch(decode), nullptr);
    EXPECT_EQ(scheduler_->DecodingSize(), 1u);
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start - 14);

    SendForwardDone("r2", {200});
    SendFinish("r2");
    PlanOnce();
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start) << "pool back to baseline after r2 finishes";
}

TEST_F(PrefixHitSuite, FinishPublishesPagesFromLastForward) {
    const RequestSpec first = MakeRequestSpec("r1", /*num_pages=*/4);
    Submit(first);
    const ExecutionPlan first_plan = PlanOnce();
    ASSERT_NE(FindForwardBatch(first_plan), nullptr);

    // Finish before another scheduling round can publish the prefill pages.
    SendForwardDone("r1", {9001});
    SendFinish("r1");
    PlanOnce();

    Submit(RequestSpec{.request_id = "r2", .tokens = first.tokens});
    const ExecutionPlan second_plan = PlanOnce();
    const ForwardBatch* second = FindForwardBatch(second_plan);
    ASSERT_NE(second, nullptr);
    ASSERT_EQ(second->request_ids.size(), 1u);
    EXPECT_EQ(second->input_lengths.at(0), 2);
    EXPECT_EQ(second->extend_prefix_lens.at(0), 6);
}

TEST_F(PrefixHitSuite, ClearL1CacheRemovesAnIdlePrefix) {
    const RequestSpec first = MakeRequestSpec("r1", /*num_pages=*/4);
    RunLifecycle(first);

    const auto [cleared, log] = ClearL1CacheWithCapturedLog(scheduler_.get());
    ASSERT_TRUE(cleared);
    EXPECT_NE(log.find("flush L1 cache completed"), std::string::npos);
    // r1 published 9 computed tokens: four pages and a one-token tail in each
    // of the two groups. No Host pool holds anything.
    const CacheEvictor::DeviceEvictionStats evictions = scheduler_->GetHostCacheStats().device_evictions;
    EXPECT_EQ(evictions.flush.blocks, 10u);
    EXPECT_EQ(evictions.flush.host_resident, 0u);
    EXPECT_EQ(evictions.admission.blocks + evictions.restore.blocks + evictions.tail_cap.blocks, 0u);
    Submit(RequestSpec{.request_id = "r2", .tokens = first.tokens});
    const ExecutionPlan second_plan = PlanOnce();
    const ForwardBatch* second = FindForwardBatch(second_plan);
    ASSERT_NE(second, nullptr);
    ASSERT_EQ(second->request_ids.size(), 1u);
    EXPECT_EQ(second->input_lengths.at(0), 8);
    EXPECT_EQ(second->extend_prefix_lens.at(0), 0);
}

TEST_F(PrefixHitSuite, ClearL1CacheRejectsAnActiveRequestAndPreservesItsPrefix) {
    const RequestSpec first = MakeRequestSpec("r1", /*num_pages=*/4);
    Submit(first);
    ASSERT_NE(FindForwardBatch(PlanOnce()), nullptr);
    SendForwardDone("r1", {9001});
    ASSERT_NE(FindForwardBatch(PlanOnce()), nullptr);

    // The active request's pages are pinned, so the coordinator refuses the
    // clear and its prefix survives for the next request to match.
    const auto [cleared, log] = ClearL1CacheWithCapturedLog(scheduler_.get());
    EXPECT_FALSE(cleared);
    EXPECT_NE(log.find("cached blocks are still pinned"), std::string::npos);
    SendForwardDone("r1", {9002});
    SendFinish("r1");
    PlanOnce();

    Submit(RequestSpec{.request_id = "r2", .tokens = first.tokens});
    const ExecutionPlan second_plan = PlanOnce();
    const ForwardBatch* second = FindForwardBatch(second_plan);
    ASSERT_NE(second, nullptr);
    ASSERT_EQ(second->request_ids.size(), 1u);
    EXPECT_EQ(second->input_lengths.at(0), 2);
    EXPECT_EQ(second->extend_prefix_lens.at(0), 6);
}

// The hit is capped at (PrefillSize-1)/prefix_granularity pages so the last token is
// always recomputed to produce logits.
TEST_F(PrefixHitSuite, FullHitCapsAtLastToken) {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();

    const RequestSpec r1 = MakeRequestSpec("r1", /*num_pages=*/4);  // 8 tokens
    RunLifecycle(r1);
    ASSERT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start);

    // r2 = the same 8 tokens: cap = (8-1)/2 = 3 pages -> hit 3 = 6 tokens.
    Submit(MakeSpecWithTokens("r2", r1.tokens));
    ExecutionPlan plan = PlanOnce();
    const ForwardBatch* op = FindForwardBatch(plan);
    ASSERT_NE(op, nullptr);
    ASSERT_EQ(op->request_ids.size(), 1u);

    EXPECT_EQ(op->input_lengths.at(0), 2);
    EXPECT_EQ(op->extend_prefix_lens.at(0), 6);
    // input = tokens [6, 8) of the 1..8 sequence.
    EXPECT_EQ(op->input_ids, MakeTokens(/*count=*/2, /*start=*/7));
    // 3 claimed + 1 fresh + 1 preallocated decode page per group.
    EXPECT_EQ(op->BlockTables().at("full").at(0).size(), 5u);
    EXPECT_EQ(op->BlockTables().at("swa").at(0).size(), 5u);
    // Pool: 3 hit + 1 fresh + 1 reserved block per group.
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start - 10);

    // Reserve: 1 fresh page per group (tail full).
    SendForwardDone("r2", {199});
    ExecutionPlan decode = PlanOnce();
    ASSERT_NE(FindForwardBatch(decode), nullptr);
    EXPECT_EQ(scheduler_->DecodingSize(), 1u);
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start - 10);
    SendForwardDone("r2", {200});
    SendFinish("r2");
    PlanOnce();
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start);
}

class PrefixReplaySuite : public PrefixHitSuite {
protected:
    virtual std::int32_t PrefixReplayTokens() const { return 4; }

    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = PrefixHitSuite::MakeConfig();
        cfg.prefix_replay_tokens = PrefixReplayTokens();
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

TEST_F(PrefixReplaySuite, FullHitReplaysPrivateTailPages) {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();
    const RequestSpec first = MakeRequestSpec("r1", /*num_pages=*/4);  // 8 tokens
    const auto first_rows = RunLifecycle(first);
    ASSERT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start);

    Submit(MakeSpecWithTokens("r2", first.tokens));
    const ExecutionPlan plan = PlanOnce();
    const ForwardBatch* op = FindForwardBatch(plan);
    ASSERT_NE(op, nullptr);
    ASSERT_EQ(op->request_ids.size(), 1u);

    // Four replay tokens cap the hit at two 2-token pages. The remaining
    // prompt tail is ordinary prefill input, not a claimed shared page.
    EXPECT_EQ(op->extend_prefix_lens.at(0), 4);
    EXPECT_EQ(op->input_lengths.at(0), 4);
    EXPECT_EQ(op->input_ids, MakeTokens(/*count=*/4, /*start=*/5));
    for (const char* group_id : {"full", "swa"}) {
        const auto row = op->BlockTables().at(group_id).at(0);
        ASSERT_EQ(row.size(), 5u);  // 2 hit + 2 private replay + 1 decode reserve
        EXPECT_EQ(row[0], first_rows.at(group_id)[0]);
        EXPECT_EQ(row[1], first_rows.at(group_id)[1]);
        EXPECT_NE(row[2], first_rows.at(group_id)[2])
            << group_id << " replay page must not alias the cached shared page";
        EXPECT_GT(row[2], 0);
        EXPECT_GT(row[3], 0);
        EXPECT_GT(row[4], 0);
    }
}

TEST_F(PrefixReplaySuite, ExistingUncachedSuffixSatisfiesReplayRequirement) {
    RunLifecycle(MakeRequestSpec("r1", /*num_pages=*/4));  // tokens 1..8

    // Only four tokens match. The eight-token uncached suffix already exceeds
    // prefix_replay_tokens=4, so the ordinary partial hit stays unchanged.
    std::vector<std::int32_t> tokens = MakeTokens(/*count=*/4);
    const std::vector<std::int32_t> suffix = MakeTokens(/*count=*/8, /*start=*/801);
    tokens.insert(tokens.end(), suffix.begin(), suffix.end());
    Submit(MakeSpecWithTokens("r2", tokens));

    const ExecutionPlan plan = PlanOnce();
    const ForwardBatch* op = FindForwardBatch(plan);
    ASSERT_NE(op, nullptr);
    EXPECT_EQ(op->extend_prefix_lens.at(0), 4);
    EXPECT_EQ(op->input_lengths.at(0), 8);
    EXPECT_EQ(op->input_ids, suffix);
}

TEST_F(PrefixReplaySuite, ReplayedPagesArePublishedForTheNextRequest) {
    const RequestSpec first = MakeRequestSpec("r1", /*num_pages=*/4);
    RunLifecycle(first);

    // r2 recomputes and republishes the tail behind the capped four-token hit.
    RunLifecycle(MakeSpecWithTokens("r2", first.tokens));

    // Extending the prompt lets r3 probe beyond its own four-token replay tail.
    // It must hit all eight tokens from r2, including r2's replayed pages.
    std::vector<std::int32_t> extended = first.tokens;
    const std::vector<std::int32_t> suffix = MakeTokens(/*count=*/4, /*start=*/801);
    extended.insert(extended.end(), suffix.begin(), suffix.end());
    Submit(MakeSpecWithTokens("r3", extended));
    const ExecutionPlan plan = PlanOnce();
    const ForwardBatch* op = FindForwardBatch(plan);
    ASSERT_NE(op, nullptr);
    EXPECT_EQ(op->extend_prefix_lens.at(0), 8);
    EXPECT_EQ(op->input_lengths.at(0), 4);
    EXPECT_EQ(op->input_ids, suffix);
}

class PrefixReplayLargerThanPromptSuite : public PrefixReplaySuite {
protected:
    std::int32_t PrefixReplayTokens() const override { return 32; }
};

TEST_F(PrefixReplayLargerThanPromptSuite, FallsBackToFullPromptPrefill) {
    const RequestSpec first = MakeRequestSpec("r1", /*num_pages=*/4);
    RunLifecycle(first);

    Submit(MakeSpecWithTokens("r2", first.tokens));
    const ExecutionPlan plan = PlanOnce();
    const ForwardBatch* op = FindForwardBatch(plan);
    ASSERT_NE(op, nullptr);
    EXPECT_EQ(op->extend_prefix_lens.at(0), 0);
    EXPECT_EQ(op->input_lengths.at(0), 8);
    EXPECT_EQ(op->input_ids, first.tokens);
}

class PrefixReplayDisabledSuite : public PrefixReplaySuite {
protected:
    bool DisablePrefixCache() const override { return true; }
};

TEST_F(PrefixReplayDisabledSuite, DisabledPrefixCacheStillPrefillsTheFullPrompt) {
    const RequestSpec first = MakeRequestSpec("r1", /*num_pages=*/4);
    RunLifecycle(first);

    Submit(MakeSpecWithTokens("r2", first.tokens));
    const ExecutionPlan plan = PlanOnce();
    const ForwardBatch* op = FindForwardBatch(plan);
    ASSERT_NE(op, nullptr);
    EXPECT_EQ(op->extend_prefix_lens.at(0), 0);
    EXPECT_EQ(op->input_lengths.at(0), 8);
    EXPECT_EQ(op->input_ids, first.tokens);
}

class PrefixReplayHeterogeneousSuite : public PrefixHitSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg{};
        cfg.prefix_granularity = 8;
        cfg.device_allocator.total_pages = 128;
        cfg.host_allocator.total_pages = 0;
        cfg.max_scheduled_tokens = 64;
        cfg.max_batch_size = 8;
        cfg.max_resident_requests = cfg.max_batch_size;
        cfg.enable_l3_storage = false;
        cfg.disable_l2_cache = true;
        cfg.disable_prefix_cache = false;
        cfg.prefix_replay_tokens = 8;

        CacheGroupConfig history =
            MakeGroup("history", /*block_granularity=*/8, cfg.device_allocator.total_pages, AttnKind::kFull);
        CacheGroupConfig state =
            MakeGroup("state", /*block_granularity=*/2, cfg.device_allocator.total_pages, AttnKind::kSlidingWindow,
                      /*sliding_window_tokens=*/32);
        state.cache_blocks_per_lcm_block = 4;
        cfg.cache_groups = {history, state};
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

TEST_F(PrefixReplayHeterogeneousSuite, ReplayTailIsPrivateAcrossPackedGroups) {
    const RequestSpec first = MakeRequestSpec("r1", /*num_pages=*/4);  // 32 tokens
    const auto first_rows = RunLifecycle(first);

    Submit(MakeSpecWithTokens("r2", first.tokens));
    const ExecutionPlan plan = PlanOnce();
    const ForwardBatch* op = FindForwardBatch(plan);
    ASSERT_NE(op, nullptr);
    EXPECT_EQ(op->extend_prefix_lens.at(0), 24);
    EXPECT_EQ(op->input_lengths.at(0), 8);
    EXPECT_EQ(op->input_ids, MakeTokens(/*count=*/8, /*start=*/25));

    const auto history = op->BlockTables().at("history").at(0);
    ASSERT_EQ(history.size(), 5u);  // 3 hit + 1 replay + 1 decode reserve
    EXPECT_EQ(history[0], first_rows.at("history")[0]);
    EXPECT_EQ(history[1], first_rows.at("history")[1]);
    EXPECT_EQ(history[2], first_rows.at("history")[2]);
    EXPECT_NE(history[3], first_rows.at("history")[3]);

    const auto state = op->BlockTables().at("state").at(0);
    ASSERT_EQ(state.size(), 17u);  // 12 hit + 4 replay + 1 decode reserve
    for (std::size_t i = 0; i < 12; ++i) {
        EXPECT_EQ(state[i], first_rows.at("state")[i]);
    }
    for (std::size_t i = 12; i < 16; ++i) {
        EXPECT_NE(state[i], first_rows.at("state")[i]);
        EXPECT_GT(state[i], 0);
    }
    EXPECT_GT(state[16], 0);
}

// A request returning prompt logprobs from position `s` caps its probe at `s`
// (RequestSpec::max_cached_prefix_tokens) so positions >= s are recomputed.
TEST_F(PrefixHitSuite, MaxCachedPrefixTokensCapsTheProbe) {
    const RequestSpec first = MakeRequestSpec("r1", /*num_pages=*/6);  // 12 tokens
    const auto first_rows = RunLifecycle(first);

    // Logprobs from position 5: the probe may claim at most 5 tokens, which
    // rounds down to two 2-token pages; positions 4.. are recomputed.
    RequestSpec capped = MakeSpecWithTokens("r2", first.tokens);
    capped.max_cached_prefix_tokens = 5;
    Submit(capped);
    ExecutionPlan plan = PlanOnce();
    const ForwardBatch* op = FindForwardBatch(plan);
    ASSERT_NE(op, nullptr);
    ASSERT_EQ(op->request_ids.size(), 1u);
    EXPECT_EQ(op->extend_prefix_lens.at(0), 4);
    EXPECT_EQ(op->input_lengths.at(0), 8);
    EXPECT_EQ(op->input_ids, MakeTokens(/*count=*/8, /*start=*/5));
    const auto row = op->BlockTables().at("full").at(0);
    ASSERT_GE(row.size(), 3u);
    EXPECT_EQ(row[0], first_rows.at("full")[0]);
    EXPECT_EQ(row[1], first_rows.at("full")[1]);
    EXPECT_NE(row[2], first_rows.at("full")[2]) << "a recomputed page must not alias the cached one";
    SendForwardDone("r2", {9001});
    PlanOnce();
    SendForwardDone("r2", {9002});
    SendFinish("r2");
    PlanOnce();

    // A cap of zero means every position is recomputed: no hit at all.
    RequestSpec uncached = MakeSpecWithTokens("r3", first.tokens);
    uncached.max_cached_prefix_tokens = 0;
    Submit(uncached);
    plan = PlanOnce();
    op = FindForwardBatch(plan);
    ASSERT_NE(op, nullptr);
    EXPECT_EQ(op->extend_prefix_lens.at(0), 0);
    EXPECT_EQ(op->input_lengths.at(0), 12);
    EXPECT_EQ(op->input_ids, first.tokens);
}

TEST_F(PrefixHitSuite, MaxCachedPrefixTokensDefaultLeavesTheProbeUnbounded) {
    const RequestSpec first = MakeRequestSpec("r1", /*num_pages=*/6);  // 12 tokens
    RunLifecycle(first);

    // The default (INT32_MAX) keeps the ordinary replay-tail rule: 12 - 1
    // cacheable tokens -> 5 pages hit, one recomputed tail page.
    Submit(MakeSpecWithTokens("r2", first.tokens));
    const ExecutionPlan plan = PlanOnce();
    const ForwardBatch* op = FindForwardBatch(plan);
    ASSERT_NE(op, nullptr);
    EXPECT_EQ(op->extend_prefix_lens.at(0), 10);
    EXPECT_EQ(op->input_lengths.at(0), 2);

    RequestSpec negative = MakeSpecWithTokens("r3", first.tokens);
    negative.max_cached_prefix_tokens = -1;
    EXPECT_THROW(Submit(negative), std::invalid_argument);
}

// The probe bound across a retraction. 8-token chunks, prefix cache live, no
// host tier: a victim's own pages are gone when it readmits, and only another
// request's equal pages can answer its probe -- which is exactly what the
// bound must keep it from claiming past what it had computed.
class ProbeBoundReadmissionSuite : public SchedulerTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg{};
        cfg.prefix_granularity = 2;
        // 31 physical pages -> 30 usable. "twin" decoding over 18 tokens holds
        // 2*9 = 18 blocks and "capped"'s first 8-token chunk 2*4 = 8, leaving
        // 4: too few for the second chunk's 2*4 pages plus its decode slot.
        cfg.device_allocator.total_pages = 31;
        cfg.host_allocator.total_pages = 32;
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        cfg.max_scheduled_tokens = 8;
        cfg.max_batch_size = 8;
        cfg.max_resident_requests = cfg.max_batch_size;
        cfg.enable_l3_storage = false;
        cfg.disable_l2_cache = true;
        cfg.disable_prefix_cache = false;
        cfg.cache_groups = {
            MakeGroup("full_a", cfg.prefix_granularity, cfg.device_allocator.total_pages, AttnKind::kFull),
            MakeGroup("full_b", cfg.prefix_granularity, cfg.device_allocator.total_pages, AttnKind::kFull),
        };
        SetTestSnapshotPool(cfg);
        return cfg;
    }

    // "twin" prefills a 16-token prompt in two chunks and takes one decode
    // step, which publishes all eight prompt pages; it holds them while it
    // decodes.
    void RunTwinToDecoding() {
        const RequestSpec twin = MakeRequestSpec("twin", /*num_pages=*/8);
        prompt_ = twin.tokens;
        Submit(twin);
        ExecutionPlan chunk1 = PlanOnce();
        ASSERT_NE(FindForwardBatch(chunk1), nullptr);
        ASSERT_EQ(FindForwardBatch(chunk1)->input_lengths.at(0), 8);
        SendForwardDone("twin");
        ExecutionPlan chunk2 = PlanOnce();
        ASSERT_NE(FindForwardBatch(chunk2), nullptr);
        ASSERT_EQ(FindForwardBatch(chunk2)->extend_prefix_lens.at(0), 8);
        SendForwardDone("twin", {42});
        PlanOnce();  // first decode step: publishes the second chunk's pages
        SendForwardDone("twin", {43});
    }

    // "capped" is the same prompt returning logprobs from position 0: its
    // first admission may match nothing. Schedules its first chunk.
    void SubmitCappedFirstChunk() {
        RequestSpec capped = RequestSpec{.request_id = "capped", .tokens = prompt_};
        capped.max_cached_prefix_tokens = 0;
        Submit(capped);
        const ExecutionPlan plan = PlanOnce();
        const ForwardBatch* op = FindForwardBatch(plan);
        ASSERT_NE(op, nullptr);
        const auto row = std::ranges::find(op->request_ids, "capped");
        ASSERT_NE(row, op->request_ids.end());
        const auto i = static_cast<std::size_t>(std::distance(op->request_ids.begin(), row));
        ASSERT_EQ(op->extend_prefix_lens.at(i), 0) << "the bound of 0 must not match the twin's pages";
        ASSERT_EQ(op->input_lengths.at(i), 8);
    }

    // Drives rounds until "capped" is scheduled again and returns that row's
    // (extend_prefix_len, input_length).
    std::pair<std::int32_t, std::int32_t> ReadmitCapped() {
        for (int round = 0; round < 6; ++round) {
            const ExecutionPlan plan = PlanOnce();
            const ForwardBatch* op = FindForwardBatch(plan);
            if (op == nullptr) {
                continue;
            }
            const auto row = std::ranges::find(op->request_ids, "capped");
            if (row == op->request_ids.end()) {
                SendForwardDone("twin", {44 + round});
                continue;
            }
            const auto i = static_cast<std::size_t>(std::distance(op->request_ids.begin(), row));
            return {op->extend_prefix_lens.at(i), op->input_lengths.at(i)};
        }
        ADD_FAILURE() << "capped was never readmitted";
        return {-1, -1};
    }

    std::vector<std::int32_t> prompt_;
};

// A victim retracted mid-prefill never probes: its restore copies the chunks
// it computed back and the next chunk follows them, whatever the twin's equal
// pages would have offered.
TEST_F(ProbeBoundReadmissionSuite, APrefillVictimResumesAfterItsComputedChunksWithoutProbing) {
    RunTwinToDecoding();
    SubmitCappedFirstChunk();
    SendForwardDone("capped");  // the chunk landed: positions [0, 8) have logits

    // The second chunk does not fit. Nobody else needs pages while the twin
    // decodes inside its reserve, so nothing is retracted; once the twin
    // needs a page too, the blocked round retracts the incomplete prefill for
    // it and images its 8 computed tokens.
    ExecutionPlan retract_round;
    std::int32_t next_twin = 44;
    for (int round = 0; round < 8 && scheduler_->RetractedSize() == 0u; ++round) {
        retract_round = PlanOnce();
        for (const std::string& id : FindForwardBatch(retract_round)->request_ids) {
            ASSERT_EQ(id, "twin");
            SendForwardDone(id, {next_twin++});
        }
    }
    ASSERT_EQ(scheduler_->RetractedSize(), 1u) << "the incomplete prefill gave way";
    ASSERT_NE(FindSnapshotStore(retract_round), nullptr);
    AckImageStores(retract_round);
    SendFinish("twin");

    const ExecutionPlan readmit = PlanOnce();
    ASSERT_NE(FindRestore(readmit), nullptr);
    ASSERT_TRUE(FindForwardBatch(readmit)->request_ids.empty()) << "no prefill before the restore lands";
    AckRestores(readmit);
    const auto [prefix_len, input_len] = ReadmitCapped();
    EXPECT_EQ(prefix_len, 8) << "the next chunk starts after the computed ones";
    EXPECT_EQ(input_len, 8);
}

TEST(PrefixReplayConfigTest, RejectsNegativeReplayTokens) {
    SchedulerConfig cfg{};
    cfg.prefix_granularity = 2;
    cfg.device_allocator.total_pages = 8;
    cfg.max_scheduled_tokens = 8;
    cfg.max_batch_size = 1;
    cfg.max_resident_requests = cfg.max_batch_size;
    cfg.prefix_replay_tokens = -1;
    cfg.cache_groups = {
        MakeGroup("full", cfg.prefix_granularity, cfg.device_allocator.total_pages, AttnKind::kFull),
    };
    SetTestSnapshotPool(cfg);
    EXPECT_THROW((void)Scheduler(std::move(cfg)), std::invalid_argument);
}

class PrefixHitDisabledSuite : public PrefixHitSuite {
protected:
    bool DisablePrefixCache() const override { return true; }
};

TEST_F(PrefixHitDisabledSuite, DisablePrefixCacheSkipsMatch) {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();

    RunLifecycle(MakeRequestSpec("r1", /*num_pages=*/4));
    ASSERT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start);

    std::vector<std::int32_t> r2_tokens = MakeAlignedTokens(/*num_pages=*/4, PrefixGranularity());
    const std::vector<std::int32_t> tail = MakeTokens(/*count=*/4, /*start=*/901);
    r2_tokens.insert(r2_tokens.end(), tail.begin(), tail.end());
    Submit(MakeSpecWithTokens("r2", r2_tokens));

    ExecutionPlan plan = PlanOnce();
    const ForwardBatch* op = FindForwardBatch(plan);
    ASSERT_NE(op, nullptr);
    ASSERT_EQ(op->request_ids.size(), 1u);

    EXPECT_EQ(op->input_lengths.at(0), 12) << "no hit -> the whole prompt is the input";
    EXPECT_EQ(op->extend_prefix_lens.at(0), 0);
    EXPECT_EQ(op->input_ids, r2_tokens);
    EXPECT_EQ(op->BlockTables().at("full").at(0).size(), 7u) << "six prompt pages plus one preallocated decode page";
    EXPECT_EQ(op->BlockTables().at("swa").at(0).size(), 7u);
    // Pool: 6 live pages plus one physically reserved decode page per group.
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start - 14);

    SendForwardDone("r2", {199});
    PlanOnce();
    SendForwardDone("r2", {200});
    SendFinish("r2");
    PlanOnce();
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start);
}

TEST_F(PrefixHitSuite, PartialHit) {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();

    const auto r1_rows = RunLifecycle(MakeRequestSpec("r1", /*num_pages=*/4));  // tokens 1..8
    ASSERT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start);

    // r2: 12 tokens, only the first 4 match r1 (pages 0..1); the hash chain
    // propagates the divergence to every later page. Hit = 2 pages = 4 tokens.
    std::vector<std::int32_t> r2_tokens = MakeTokens(/*count=*/4);  // 1..4 == r1's first 4
    const std::vector<std::int32_t> tail = MakeTokens(/*count=*/8, /*start=*/801);
    r2_tokens.insert(r2_tokens.end(), tail.begin(), tail.end());
    Submit(MakeSpecWithTokens("r2", r2_tokens));

    ExecutionPlan plan = PlanOnce();
    const ForwardBatch* op = FindForwardBatch(plan);
    ASSERT_NE(op, nullptr);
    ASSERT_EQ(op->request_ids.size(), 1u);

    EXPECT_EQ(op->input_lengths.at(0), 8);
    EXPECT_EQ(op->extend_prefix_lens.at(0), 4);
    EXPECT_EQ(op->input_ids, tail);
    // 2 claimed + 4 fresh + 1 preallocated decode page per group.
    EXPECT_EQ(op->BlockTables().at("full").at(0).size(), 7u);
    EXPECT_EQ(op->BlockTables().at("swa").at(0).size(), 7u);

    const std::vector<std::int32_t> full_prefix(r1_rows.at("full").begin(), r1_rows.at("full").begin() + 2);
    const std::vector<std::int32_t> swa_prefix(r1_rows.at("swa").begin(), r1_rows.at("swa").begin() + 2);
    ExpectRowPrefixEq(op->BlockTables().at("full").at(0), full_prefix, "full row");
    ExpectRowPrefixEq(op->BlockTables().at("swa").at(0), swa_prefix, "swa row");

    // Pool: 2 hit + 4 fresh + 1 reserved block per group.
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start - 14);

    SendForwardDone("r2", {199});
    PlanOnce();
    SendForwardDone("r2", {200});
    SendFinish("r2");
    PlanOnce();
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start);
}

// Small window: the SWA group's bounded right-to-left scan stops once its
// contiguous run is satisfied, claiming r1's punched slots as null holes.
class PrefixHitSmallWindowSuite : public PrefixHitSuite {
protected:
    std::int32_t SlidingWindowTokens() const override { return 4; }
};

TEST_F(PrefixHitSmallWindowSuite, SwaGroupHitRespectsWindow) {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();

    // r1's finalize REGISTERS all 4 swa hashes BEFORE ReclaimExpired(8) punches
    // slots 0,1 -- punched blocks reach the free list with hashes, matchable.
    const auto r1_rows = RunLifecycle(MakeRequestSpec("r1", /*num_pages=*/4));
    ASSERT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start);
    ASSERT_EQ(r1_rows.at("swa").size(), 5u);

    // r2: 10 tokens, first 8 == r1's. Fixpoint (W=4, page=2, pages_needed
    // = ceil(3/2) = 2): cap = (10-1)/2 = 4, full matches 4; swa scan stops at
    // run 2 -> keep 4 with 2 holes -> common stays 4 = 8 hit tokens.
    std::vector<std::int32_t> r2_tokens = MakeAlignedTokens(/*num_pages=*/4, PrefixGranularity());  // 1..8 == r1's
    const std::vector<std::int32_t> tail = MakeTokens(/*count=*/2, /*start=*/901);
    r2_tokens.insert(r2_tokens.end(), tail.begin(), tail.end());
    Submit(MakeSpecWithTokens("r2", r2_tokens));

    ExecutionPlan plan = PlanOnce();
    const ForwardBatch* op = FindForwardBatch(plan);
    ASSERT_NE(op, nullptr);
    ASSERT_EQ(op->request_ids.size(), 1u);

    EXPECT_EQ(op->input_lengths.at(0), 2);
    EXPECT_EQ(op->extend_prefix_lens.at(0), 8);
    EXPECT_EQ(op->input_ids, tail);
    // 4 claimed slots (real or hole) + 1 fresh + 1 preallocated decode page.
    EXPECT_EQ(op->BlockTables().at("full").at(0).size(), 6u);
    EXPECT_EQ(op->BlockTables().at("swa").at(0).size(), 6u);

    const auto full_row = op->BlockTables().at("full").at(0);
    ASSERT_EQ(full_row.size(), 6u);
    const std::vector<std::int32_t> full_prefix(r1_rows.at("full").begin(), r1_rows.at("full").begin() + 4);
    ExpectRowPrefixEq(full_row, full_prefix, "full row");
    EXPECT_GT(full_row[4], 0);
    EXPECT_GT(full_row[5], 0);

    const auto swa_row = op->BlockTables().at("swa").at(0);
    ASSERT_EQ(swa_row.size(), 6u);
    EXPECT_EQ(swa_row[0], 0) << "out-of-window slot claimed as a null hole";
    EXPECT_EQ(swa_row[1], 0) << "out-of-window slot claimed as a null hole";
    EXPECT_EQ(swa_row[2], r1_rows.at("swa")[2]);
    EXPECT_EQ(swa_row[3], r1_rows.at("swa")[3]);
    EXPECT_GT(swa_row[4], 0);
    EXPECT_GT(swa_row[5], 0);
    // Window invariant (mirrors ExpectSwaWindowIntact): the last
    // pages_needed = 2 slots of the claimed prefix must be real.
    for (std::size_t i = 2; i < 4; ++i) {
        EXPECT_GT(swa_row[i], 0) << "null hole inside the last window of the claimed prefix at slot " << i;
    }

    // Pool: full claims 4 + swa claims 2 (holes claim nothing) + 1 fresh
    // page/group + one physically reserved decode page/group = 10.
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start - 10);

    SendForwardDone("r2", {199});
    PlanOnce();
    SendForwardDone("r2", {200});
    SendFinish("r2");
    PlanOnce();
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start);
}

// Near capacity, exact admission must protect prefix-hit parents while finding
// placements for the fresh suffix and decode reservation.
class PrefixHitTightPoolSuite : public PrefixHitSuite {
protected:
    // Fourteen usable parents: the startup bound admits an eight-token prompt
    // (five blocks, a tail handover and the copy-in block beside it, per
    // group).
    std::int32_t TotalPages() const override { return 15; }
};

TEST_F(PrefixHitTightPoolSuite, ProtectedHitAndFreshDemandMustFitTogether) {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();
    ASSERT_EQ(free_at_start, 14);

    // r1 leaves 4 cached, evictable parents plus 10 empty parents. The capacity
    // metric reports all 14 as available, but only the latter are unbound.
    RunLifecycle(MakeRequestSpec("r1", /*num_pages=*/2));
    ASSERT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start);

    // r3 holds 2 prefill pages plus 1 decode-reserve page per group: 14 -> 8.
    Submit(MakeRequestSpec("r3", /*num_pages=*/2, /*start=*/501));
    ExecutionPlan r3_prefill = PlanOnce();
    ASSERT_NE(FindForwardBatch(r3_prefill), nullptr);
    ASSERT_EQ(FindForwardBatch(r3_prefill)->request_ids.size(), 1u);
    ASSERT_EQ(scheduler_->AvailableLcmBlocks(), 8);

    // r3's finalize consumes its already physical decode reservation.
    SendForwardDone("r3", {599});
    PlanOnce();
    ASSERT_EQ(scheduler_->AvailableLcmBlocks(), 8);

    // r2: 8 tokens, first 4 == r1's. The 4 cached hit parents are protected.
    // Its suffix and reserve need 6 empty parents, but r3 pins 6 and leaves only
    // 4 empty, so the whole admission defers without acquiring the hits.
    std::vector<std::int32_t> r2_tokens =
        MakeAlignedTokens(/*num_pages=*/2, PrefixGranularity());  // tokens 1..4 == r1's
    const std::vector<std::int32_t> tail = MakeTokens(/*count=*/4, /*start=*/901);
    r2_tokens.insert(r2_tokens.end(), tail.begin(), tail.end());
    Submit(MakeSpecWithTokens("r2", r2_tokens));
    ExecutionPlan blocked = PlanOnce();
    const ForwardBatch* blocked_op = FindForwardBatch(blocked);
    ASSERT_NE(blocked_op, nullptr);
    ASSERT_EQ(blocked_op->request_ids.size(), 1u) << "r2 must be deferred, not admitted into a short pool";
    EXPECT_EQ(blocked_op->request_ids.at(0), "r3");
    EXPECT_EQ(scheduler_->WaitingSize(), 1u) << "deferred r2 stays intact in the waiting set";
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), 8) << "a deferred first chunk must not touch the pool";

    // Both of r3's decodes land and it finishes -> 14 available parents, 6 of
    // them r3's cached blocks. r2 protects 4 hit parents and acquires 4 fresh
    // plus 2 physically reserved parents: the 4 empty ones and 2 evicted from
    // r3, leaving 4 of r3's.
    SendForwardDone("r3", {600});
    SendForwardDone("r3", {601});
    SendFinish("r3");
    ExecutionPlan plan2 = PlanOnce();
    const ForwardBatch* op2 = FindForwardBatch(plan2);
    ASSERT_NE(op2, nullptr) << "deferred request must be schedulable after r3 releases its pages";
    ASSERT_EQ(op2->request_ids.size(), 1u);
    EXPECT_EQ(op2->request_ids.at(0), "r2");
    EXPECT_EQ(op2->input_lengths.at(0), 4) << "only the 4-token remainder is computed";
    EXPECT_EQ(op2->extend_prefix_lens.at(0), 4);
    EXPECT_EQ(scheduler_->WaitingSize(), 0u);
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), 4);

    // r2's finalize consumes the existing reservation, so capacity stays put.
    SendForwardDone("r2", {699});
    ExecutionPlan decode = PlanOnce();
    ASSERT_NE(FindForwardBatch(decode), nullptr);
    EXPECT_EQ(scheduler_->DecodingSize(), 1u);
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), 4);

    SendForwardDone("r2", {700});
    SendFinish("r2");
    PlanOnce();
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start) << "pool back to baseline after both complete";
}

// ---------------------------------------------------------------------------
// M13 decode-block caching: pages filled DURING decode register via the hash
// chain (admission: register -> slide -> acquire), so a later turn hits PAST
// the previous prompt boundary. Fill timing: a round at container Size s has
// N = s - 1 computed and registers pages up to N/prefix_granularity -- a tail page
// registers one round late, or at the finish, which publishes the frontier
// once every forward has landed.
// ---------------------------------------------------------------------------
class DecodeCachingSuite : public PrefixHitSuite {
protected:
    // Deliver one sampled token and run the next schedule round, returning the
    // per-group rows the round's op carried. Single-request rounds only.
    std::map<std::string, std::vector<std::int32_t>> AdvanceOneRound(const std::string& id, std::int32_t token) {
        SendForwardDone(id, {token});
        ExecutionPlan plan = PlanOnce();
        const ForwardBatch* op = FindForwardBatch(plan);
        EXPECT_NE(op, nullptr);
        std::map<std::string, std::vector<std::int32_t>> rows;
        if (op != nullptr) {
            for (const auto& [gid, table] : op->BlockTables()) {
                rows[gid] = table.at(0);
            }
        }
        return rows;
    }

    // Turn 1: prompt {1,2,3,4}, generated 101..106 (page=2). Finalize registers
    // prompt pages 0,1; +103 (N=6) registers page 2; +105 (N=8) registers page
    // 3 (tail one round late: 105 exists only to push N past 8). That round's
    // decode lands (106) so the finish is quiescent and publishes the tail
    // [105], which no later turn shares. Returns the +105 round's rows: 5
    // slots, the first 4 = the conversation's pages 0..3.
    std::map<std::string, std::vector<std::int32_t>> RunTurnOne() {
        Submit(MakeRequestSpec("r1", /*num_pages=*/2));
        ExecutionPlan prefill = PlanOnce();
        EXPECT_NE(FindForwardBatch(prefill), nullptr);
        AdvanceOneRound("r1", 101);
        AdvanceOneRound("r1", 102);
        AdvanceOneRound("r1", 103);
        AdvanceOneRound("r1", 104);
        auto rows = AdvanceOneRound("r1", 105);
        SendForwardDone("r1", {106});
        SendFinish("r1");
        PlanOnce();  // reap
        return rows;
    }

    // Turn-2 prompt: r1's 4 prompt tokens + first 4 generated + 2 new = 10;
    // pages 0..3 match r1's registration by content.
    std::vector<std::int32_t> MakeTurnTwoPrompt() {
        std::vector<std::int32_t> tokens =
            MakeAlignedTokens(/*num_pages=*/2, PrefixGranularity());                        // {1,2,3,4} == r1's prompt
        const std::vector<std::int32_t> response = MakeTokens(/*count=*/4, /*start=*/101);  // r1's generated 101..104
        tokens.insert(tokens.end(), response.begin(), response.end());
        const std::vector<std::int32_t> fresh = MakeTokens(/*count=*/2, /*start=*/901);
        tokens.insert(tokens.end(), fresh.begin(), fresh.end());
        return tokens;
    }

    // Turn-3 prompt: turn 2's full 13-token stream + 3 new tokens = 16.
    std::vector<std::int32_t> MakeTurnThreePrompt() {
        std::vector<std::int32_t> tokens = MakeTurnTwoPrompt();
        const std::vector<std::int32_t> r2_response = MakeTokens(/*count=*/3, /*start=*/201);
        tokens.insert(tokens.end(), r2_response.begin(), r2_response.end());
        const std::vector<std::int32_t> fresh = MakeTokens(/*count=*/3, /*start=*/951);
        tokens.insert(tokens.end(), fresh.begin(), fresh.end());
        return tokens;
    }
};

TEST_F(DecodeCachingSuite, DecodeFilledPageBecomesHittable) {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();

    const auto r1_rows = RunTurnOne();
    ASSERT_EQ(r1_rows.at("full").size(), 5u);
    ASSERT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start) << "r1 must fully reclaim before r2 runs";

    // Hit: cap = (10-1)/2 = 4 -> pages 0..3, all registered by r1 (RunTurnOne);
    // swa (W=32, needed 16 > 4) keeps 4 -> fixpoint 4 blocks = 8 hit tokens.
    Submit(MakeSpecWithTokens("r2", MakeTurnTwoPrompt()));
    ExecutionPlan plan = PlanOnce();
    const ForwardBatch* op = FindForwardBatch(plan);
    ASSERT_NE(op, nullptr);
    ASSERT_EQ(op->request_ids.size(), 1u);

    EXPECT_EQ(op->input_lengths.at(0), 2);
    EXPECT_EQ(op->extend_prefix_lens.at(0), 8);
    EXPECT_EQ(op->prefill_lengths.at(0), 10);
    EXPECT_EQ(op->input_ids, MakeTokens(/*count=*/2, /*start=*/901));
    // 4 claimed + 1 fresh + 1 preallocated decode page.
    EXPECT_EQ(op->BlockTables().at("full").at(0).size(), 6u);
    EXPECT_EQ(op->BlockTables().at("swa").at(0).size(), 6u);

    // Slots 2,3 are the pages r1's decode filled, beyond its prompt boundary.
    const std::vector<std::int32_t> full_prefix(r1_rows.at("full").begin(), r1_rows.at("full").begin() + 4);
    const std::vector<std::int32_t> swa_prefix(r1_rows.at("swa").begin(), r1_rows.at("swa").begin() + 4);
    ExpectRowPrefixEq(op->BlockTables().at("full").at(0), full_prefix, "full row");
    ExpectRowPrefixEq(op->BlockTables().at("swa").at(0), swa_prefix, "swa row");

    // Pool: claim 4/group (8) + 1 fresh/group (2) + 1 reserved/group (2).
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start - 12);

    SendForwardDone("r2", {199});
    PlanOnce();
    SendForwardDone("r2", {200});
    SendFinish("r2");
    PlanOnce();
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start) << "pool back to baseline after r2 finishes";
}

TEST_F(DecodeCachingSuite, MultiTurnConversationReusesResponsePages) {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();

    RunTurnOne();  // registers conversation pages 0..3
    ASSERT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start);

    // Turn 2: hit 4 pages, then decode 201..203: +201 finalize registers page
    // 4 = {901,902}; the finish after 203 lands publishes the frontier at N=12
    // and registers page 5 -- a page boundary, so no tail of 203 is published
    // for turn 3 to hit.
    Submit(MakeSpecWithTokens("r2", MakeTurnTwoPrompt()));
    ExecutionPlan turn2 = PlanOnce();
    const ForwardBatch* op2 = FindForwardBatch(turn2);
    ASSERT_NE(op2, nullptr);
    EXPECT_EQ(op2->extend_prefix_lens.at(0), 8) << "turn 2 hits r1's prompt + response pages";
    AdvanceOneRound("r2", 201);
    const auto r2_rows = AdvanceOneRound("r2", 202);
    ASSERT_EQ(r2_rows.at("full").size(), 6u);  // ceil(12/2)
    SendForwardDone("r2", {203});
    SendFinish("r2");
    PlanOnce();  // reap
    ASSERT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start);

    // Turn 3 hit: cap = (16-1)/2 = 7; pages 0..5 registered (0..3 by r1, 4..5
    // by r2), page 6 never full in any request -> fixpoint 6 blocks = 12 hit
    // tokens, into r2's response (page 5).
    Submit(MakeSpecWithTokens("r3", MakeTurnThreePrompt()));

    ExecutionPlan turn3 = PlanOnce();
    const ForwardBatch* op3 = FindForwardBatch(turn3);
    ASSERT_NE(op3, nullptr);
    ASSERT_EQ(op3->request_ids.size(), 1u);
    EXPECT_EQ(op3->extend_prefix_lens.at(0), 12) << "hit grows across turns: 8 -> 12 tokens";
    EXPECT_EQ(op3->input_lengths.at(0), 4);
    EXPECT_EQ(op3->prefill_lengths.at(0), 16);
    EXPECT_EQ(op3->input_ids, (std::vector<std::int32_t>{203, 951, 952, 953}));
    // 6 claimed + 2 fresh + 1 preallocated decode page.
    EXPECT_EQ(op3->BlockTables().at("full").at(0).size(), 9u);
    EXPECT_EQ(op3->BlockTables().at("swa").at(0).size(), 9u);

    // Slots 0..3 are r1's blocks (re-freed cached by r2), 4..5 r2's own pages.
    const std::vector<std::int32_t> full_prefix(r2_rows.at("full").begin(), r2_rows.at("full").begin() + 6);
    const std::vector<std::int32_t> swa_prefix(r2_rows.at("swa").begin(), r2_rows.at("swa").begin() + 6);
    ExpectRowPrefixEq(op3->BlockTables().at("full").at(0), full_prefix, "full row");
    ExpectRowPrefixEq(op3->BlockTables().at("swa").at(0), swa_prefix, "swa row");

    // Pool: 6 claimed/group (12) + 2 fresh/group (4) + 1 reserved/group (2).
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start - 18);

    SendForwardDone("r3", {299});
    PlanOnce();
    SendForwardDone("r3", {300});
    SendFinish("r3");
    PlanOnce();
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start) << "pool back to baseline after all three turns";
}

// A decode page registers before the admission slide, and a later
// ReclaimExpired punches it: the punch frees the block WITH its hash intact.
class DecodeCachingSmallWindowSuite : public DecodeCachingSuite {
protected:
    std::int32_t SlidingWindowTokens() const override { return 4; }
};

TEST_F(DecodeCachingSmallWindowSuite, SwaPunchedDecodePageStillHittable) {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();

    // RunTurnOne's fill timing, inlined because the punch round +106 must land
    // BEFORE finish. W=4 slides on top (punched pages = (N-3)/2): +102 punches
    // slot 0, +103 registers page 2, +104 punches slot 1, +105 registers page 3.
    Submit(MakeRequestSpec("r1", /*num_pages=*/2));
    ExecutionPlan r1_prefill = PlanOnce();
    ASSERT_NE(FindForwardBatch(r1_prefill), nullptr);
    AdvanceOneRound("r1", 101);
    AdvanceOneRound("r1", 102);
    AdvanceOneRound("r1", 103);
    AdvanceOneRound("r1", 104);
    const auto r1_rows = AdvanceOneRound("r1", 105);
    ASSERT_EQ(r1_rows.at("swa").size(), 5u);
    EXPECT_EQ(r1_rows.at("swa")[0], 0);
    EXPECT_EQ(r1_rows.at("swa")[1], 0);
    ASSERT_GT(r1_rows.at("swa")[2], 0) << "page 2 is registered AND still live after the +105 round";
    ASSERT_GT(r1_rows.at("swa")[3], 0);

    // +106 -> N=9 -> first kept page 3: slot 2 (REGISTERED at +103) is punched;
    // its block reaches the free list with the hash intact.
    const auto punched = AdvanceOneRound("r1", 106);
    EXPECT_EQ(punched.at("swa")[2], 0) << "the registered decode page must be punched by now";
    SendForwardDone("r1", {107});  // that round's decode lands: the finish is quiescent
    SendFinish("r1");
    PlanOnce();  // reap
    ASSERT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start);

    // r2: same 8-token prefix + 2 new. Fixpoint (W=4, needed 2): cap =
    // (10-1)/2 = 4, all four hashes cached (0,1,2 punched WITH hash); full
    // matches 4, swa bounded scan keeps 4 (2 holes) -> common 4 = 8 hit tokens.
    std::vector<std::int32_t> r2_tokens = MakeTurnTwoPrompt();
    Submit(MakeSpecWithTokens("r2", r2_tokens));
    ExecutionPlan plan = PlanOnce();
    const ForwardBatch* op = FindForwardBatch(plan);
    ASSERT_NE(op, nullptr);
    ASSERT_EQ(op->request_ids.size(), 1u);

    EXPECT_EQ(op->input_lengths.at(0), 2);
    EXPECT_EQ(op->extend_prefix_lens.at(0), 8);
    EXPECT_EQ(op->input_ids, MakeTokens(/*count=*/2, /*start=*/901));
    EXPECT_EQ(op->BlockTables().at("full").at(0).size(), 6u);
    EXPECT_EQ(op->BlockTables().at("swa").at(0).size(), 6u);

    const std::vector<std::int32_t> full_prefix(r1_rows.at("full").begin(), r1_rows.at("full").begin() + 4);
    ExpectRowPrefixEq(op->BlockTables().at("full").at(0), full_prefix, "full row");

    // Slot 2's expected id was captured at the +105 round, before the punch.
    const auto swa_row = op->BlockTables().at("swa").at(0);
    ASSERT_EQ(swa_row.size(), 6u);
    EXPECT_EQ(swa_row[0], 0) << "out-of-window slot claimed as a null hole";
    EXPECT_EQ(swa_row[1], 0) << "out-of-window slot claimed as a null hole";
    EXPECT_EQ(swa_row[2], r1_rows.at("swa")[2]) << "punched decode page claimed back by hash";
    EXPECT_EQ(swa_row[3], r1_rows.at("swa")[3]);
    EXPECT_GT(swa_row[4], 0);
    EXPECT_GT(swa_row[5], 0);

    // Pool: full claims 4 + swa claims 2 + 1 fresh/group + 1 reserved/group = 10.
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start - 10);

    SendForwardDone("r2", {199});
    PlanOnce();
    SendForwardDone("r2", {200});
    SendFinish("r2");
    PlanOnce();
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start);
}

// Registration writes hashes only -- never refcounts.
TEST_F(DecodeCachingSuite, PoolBalanceAcrossDecodeCaching) {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();

    RunTurnOne();
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start) << "turn 1: decode registration must not hold refs";

    Submit(MakeSpecWithTokens("r2", MakeTurnTwoPrompt()));
    ExecutionPlan turn2 = PlanOnce();
    ASSERT_NE(FindForwardBatch(turn2), nullptr);
    EXPECT_LT(scheduler_->AvailableLcmBlocks(), free_at_start) << "turn 2 holds claimed + fresh pages while live";
    AdvanceOneRound("r2", 201);
    AdvanceOneRound("r2", 202);
    SendForwardDone("r2", {203});
    SendFinish("r2");
    PlanOnce();  // reap
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start) << "turn 2: claimed and fresh pages all return";

    Submit(MakeSpecWithTokens("r3", MakeTurnThreePrompt()));
    ExecutionPlan turn3 = PlanOnce();
    const ForwardBatch* op3 = FindForwardBatch(turn3);
    ASSERT_NE(op3, nullptr);
    EXPECT_EQ(op3->extend_prefix_lens.at(0), 12);
    SendForwardDone("r3", {299});
    PlanOnce();
    SendForwardDone("r3", {300});
    SendFinish("r3");
    PlanOnce();
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start) << "baseline restored after the whole conversation";
}

// ---------------------------------------------------------------------------
// M15 streaming L2 sink: pages registered by a planning round batch into ONE
// D2H write-back; WriteBackDone commits the host index and unpins the source
// blocks (an ordinary store pins its Device sources until the ACK; only a
// retraction's snapshot store leaves them to the runtime's stream order).
// Byte movement itself is Phase D.
// ---------------------------------------------------------------------------
class StreamingSinkSuite : public SchedulerTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg{};
        cfg.prefix_granularity = 2;
        cfg.device_allocator.total_pages = 64;
        cfg.host_allocator.total_pages = 7;  // 6 usable + the null placeholder (page 0, device convention)
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        cfg.max_scheduled_tokens = 64;
        cfg.max_batch_size = 8;
        cfg.max_resident_requests = cfg.max_batch_size;
        cfg.enable_l3_storage = false;
        cfg.disable_l2_cache = false;
        // Pages are published, and so streamed to Host, only with prefix caching.
        cfg.disable_prefix_cache = false;

        cfg.cache_groups = {
            MakeGroup("full", cfg.prefix_granularity, cfg.device_allocator.total_pages, AttnKind::kFull),
            MakeGroup("swa", cfg.prefix_granularity, cfg.device_allocator.total_pages, AttnKind::kSlidingWindow,
                      /*sliding_window_tokens=*/4),
        };
        SetTestSnapshotPool(cfg);
        return cfg;
    }

    // Prefill -> finalize; the finalize round registers the prompt's page
    // hashes and streams every completed Full+SWA page.
    ExecutionPlan RunToFinalize(const RequestSpec& spec) {
        Submit(spec);
        PlanOnce();  // prefill
        SendForwardDone(spec.request_id, {9001});
        return PlanOnce();  // PrefillDone -> Decoding: registration + drain
    }

    ExecutionPlan FinishAndReap(const std::string& id) {
        SendForwardDone(id, {9002});
        SendFinish(id);
        return PlanOnce();  // leftover decode pages + latest snapshots, if any
    }

    static std::optional<WriteBackBatch> FindWriteBack(const ExecutionPlan& plan) {
        auto ops = ExtractCacheOpsOfKind<WriteBackBatch>(plan);
        if (ops.empty()) {
            return std::nullopt;
        }
        EXPECT_EQ(ops.size(), 1u) << "the plan must carry at most one merged write-back list";
        return std::get<WriteBackBatch>(ops.front());
    }
};

TEST_F(StreamingSinkSuite, RegisteredPagesEmitWriteBackAndIndexOnDone) {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();

    ExecutionPlan finalize = RunToFinalize(MakeRequestSpec("r1", /*num_pages=*/4));
    auto stream_wb = FindWriteBack(finalize);
    ASSERT_TRUE(stream_wb.has_value()) << "finalize must stream the 4 Full + 2 SWA completed pages";
    ASSERT_EQ(stream_wb->op_ids.size(), 1u);
    EXPECT_EQ(stream_wb->src_pages.at(0).size(), 6u);
    EXPECT_EQ(stream_wb->dst_pages.at(0).size(), 6u);
    EXPECT_EQ(stream_wb->source_pinned, std::vector<bool>{true}) << "an ordinary publication pins its sources";
    EXPECT_EQ(scheduler_->HostPoolCachedBlocks(), 0) << "nothing indexed until WriteBackDone";
    EXPECT_EQ(scheduler_->HostPoolFreeBlocks(), 0);

    ExecutionPlan finish = FinishAndReap("r1");
    EXPECT_FALSE(FindWriteBack(finish).has_value()) << "already-streamed prefill pages must not rewrite at finish";
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start - 6)
        << "the six sources stay pinned until the ACK: the finished request's other pages return, these do not";
    EXPECT_EQ(scheduler_->HostPoolCachedBlocks(), 0);

    SendWriteBackDone(stream_wb->op_ids.at(0));
    PlanOnce();
    EXPECT_EQ(scheduler_->HostPoolCachedBlocks(), 6);
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start) << "the ACK returns the pinned sources";
}

TEST_F(StreamingSinkSuite, DuplicateRegistrationsAreDroppedAtDrain) {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();

    ExecutionPlan finalize1 = RunToFinalize(MakeRequestSpec("r1", /*num_pages=*/4));
    auto stream_wb1 = FindWriteBack(finalize1);
    ASSERT_TRUE(stream_wb1.has_value());
    EXPECT_FALSE(FindWriteBack(FinishAndReap("r1")).has_value());
    SendWriteBackDone(stream_wb1->op_ids.at(0));
    PlanOnce();
    ASSERT_EQ(scheduler_->HostPoolCachedBlocks(), 6);
    ASSERT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start);

    // Identical tokens, recomputed in full: capped at 0 tokens, r2's probe
    // hits nothing, so it registers r1's keys again.
    RequestSpec r2 = MakeRequestSpec("r2", /*num_pages=*/4);
    r2.max_cached_prefix_tokens = 0;
    ExecutionPlan finalize2 = RunToFinalize(r2);
    EXPECT_FALSE(FindWriteBack(finalize2).has_value()) << "already-indexed keys must not re-emit a write-back";
    // r1's finish found the Host pool fully in flight, so its tail never
    // reached Host; r2's identical tail is the first store of that key and
    // replaces two committed, unpinned entries in the 6-page pool.
    ExecutionPlan finish2 = FinishAndReap("r2");
    auto finish_wb2 = FindWriteBack(finish2);
    ASSERT_TRUE(finish_wb2.has_value());
    EXPECT_EQ(finish_wb2->src_pages.at(0).size(), 2u) << "the tail with token 9001, in both groups";
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start - 2)
        << "duplicate candidates are unpinned at drain; only the tail's sources are pinned";
    EXPECT_EQ(scheduler_->HostPoolCachedBlocks(), 4);
    SendWriteBackDone(finish_wb2->op_ids.at(0));
    EXPECT_EQ(scheduler_->HostPoolCachedBlocks(), 6);
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start);
}

TEST_F(StreamingSinkSuite, HostPoolExhaustionSkipsSilently) {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();

    ExecutionPlan finalize1 = RunToFinalize(MakeRequestSpec("r1", /*num_pages=*/4));
    auto stream_wb1 = FindWriteBack(finalize1);
    ASSERT_TRUE(stream_wb1.has_value());
    EXPECT_FALSE(FindWriteBack(FinishAndReap("r1")).has_value());
    ASSERT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start - 6) << "r1's six sources stay pinned in flight";
    ASSERT_EQ(scheduler_->HostPoolFreeBlocks(), 0) << "r1 holds all 6 host pages in flight";

    ExecutionPlan finalize2 = RunToFinalize(MakeRequestSpec("r2", /*num_pages=*/4, /*start=*/501));
    EXPECT_FALSE(FindWriteBack(finalize2).has_value())
        << "a fully-consumed host pool drops every candidate: no op at all";
    ExecutionPlan finish2 = FinishAndReap("r2");
    EXPECT_FALSE(FindWriteBack(finish2).has_value())
        << "finish-created candidates must also skip a fully-consumed host pool";
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start - 6)
        << "dropped candidates pin nothing; only r1's in-flight sources are held";

    SendWriteBackDone(stream_wb1->op_ids.at(0));
    EXPECT_EQ(scheduler_->HostPoolCachedBlocks(), 6);
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start) << "everything balances after r1's commit";
}

TEST_F(StreamingSinkSuite, CommittedColdEntriesAreReplacedWhenHostPoolIsFull) {
    ExecutionPlan finalize1 = RunToFinalize(MakeRequestSpec("r1", /*num_pages=*/4));
    auto stream_wb1 = FindWriteBack(finalize1);
    ASSERT_TRUE(stream_wb1.has_value());
    EXPECT_FALSE(FindWriteBack(FinishAndReap("r1")).has_value());
    SendWriteBackDone(stream_wb1->op_ids.at(0));
    ASSERT_EQ(scheduler_->HostPoolCachedBlocks(), 6);
    ASSERT_EQ(scheduler_->HostPoolFreeBlocks(), 0);

    ExecutionPlan finalize2 = RunToFinalize(MakeRequestSpec("r2", /*num_pages=*/4, /*start=*/501));
    auto stream_wb2 = FindWriteBack(finalize2);
    ASSERT_TRUE(stream_wb2.has_value()) << "committed, unpinned Host entries are replaceable";
    EXPECT_EQ(stream_wb2->src_pages.at(0).size(), 6u);
    EXPECT_FALSE(FindWriteBack(FinishAndReap("r2")).has_value());
    EXPECT_EQ(scheduler_->HostPoolCachedBlocks(), 0) << "old keys are removed before replacement D2H";
    SendWriteBackDone(stream_wb2->op_ids.at(0));
    EXPECT_EQ(scheduler_->HostPoolCachedBlocks(), 6);
}

TEST_F(StreamingSinkSuite, SameRoundDuplicateKeysDedupeAtDrain) {
    // Host pool with headroom (12 usable) so duplicates are dropped by the drain's batch
    // dedupe, NOT by pool exhaustion: two IDENTICAL prompts registering in one round drain
    // 12 candidates into 6 pairs.
    config_.host_allocator.total_pages = 13;
    config_.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
    scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();

    Submit(MakeRequestSpec("r1", /*num_pages=*/4));
    Submit(MakeRequestSpec("r2", /*num_pages=*/4));
    PlanOnce();  // both prefill (batch 2 <= max_batch_size 8, 16 tokens <= budget 64)
    SendForwardDone("r1", {9001});
    SendForwardDone("r2", {9001});
    ExecutionPlan finalize = PlanOnce();  // both register the same completed pages, one merged drain
    auto stream_wb = FindWriteBack(finalize);
    ASSERT_TRUE(stream_wb.has_value());
    ASSERT_EQ(stream_wb->op_ids.size(), 1u);
    EXPECT_EQ(stream_wb->src_pages.at(0).size(), 6u) << "each Full+SWA key must be emitted at most once";
    EXPECT_EQ(scheduler_->HostPoolFreeBlocks(), 6) << "duplicates must not consume extra host pages";
    EXPECT_EQ(scheduler_->HostPoolCachedBlocks(), 0);

    // Both prompts end with the same generated tokens, so their tails share
    // one hash: r1's finish stores it, r2's finds it in flight and drops it.
    // r2 finishes while its decode is still out, so it settles only when that
    // decode lands -- after r1's store was emitted.
    SendFinish("r2");
    auto tail_wb = FindWriteBack(FinishAndReap("r1"));
    ASSERT_TRUE(tail_wb.has_value());
    EXPECT_EQ(tail_wb->src_pages.at(0).size(), 2u);
    SendForwardDone("r2", {9002});
    EXPECT_FALSE(FindWriteBack(PlanOnce()).has_value()) << "same-round duplicates must be dropped";
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start - 8)
        << "one pinned source per emitted key; the dropped duplicates pin nothing";

    SendWriteBackDone(stream_wb->op_ids.at(0));
    SendWriteBackDone(tail_wb->op_ids.at(0));
    EXPECT_EQ(scheduler_->HostPoolCachedBlocks(), 8);
    EXPECT_EQ(scheduler_->HostPoolFreeBlocks(), 4) << "the eight cached host pages remain occupied";
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start) << "the ACKs return the pinned sources";
}

TEST_F(StreamingSinkSuite, MidDrainPoolFillEmitsPartialOp) {
    // 4 usable host pages against 6 candidates: the drain emits the 4 that fit and drops the
    // rest -- a partial op IS the contract when the pool fills mid-batch.
    config_.host_allocator.total_pages = 5;
    config_.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
    scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();

    ExecutionPlan finalize = RunToFinalize(MakeRequestSpec("r1", /*num_pages=*/4));
    auto stream_wb = FindWriteBack(finalize);
    ASSERT_TRUE(stream_wb.has_value());
    EXPECT_EQ(stream_wb->src_pages.at(0).size(), 4u) << "the drain emits the 4 Full pages that fit first";
    EXPECT_EQ(scheduler_->HostPoolFreeBlocks(), 0);

    ExecutionPlan finish = FinishAndReap("r1");
    EXPECT_FALSE(FindWriteBack(finish).has_value())
        << "in-flight Full pages still occupy the host pool, so leftover SWA must skip";
    SendWriteBackDone(stream_wb->op_ids.at(0));
    EXPECT_EQ(scheduler_->HostPoolCachedBlocks(), 4);
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start) << "dropped candidates unpinned at drain";
}

TEST_F(StreamingSinkSuite, DuplicateWriteBackDoneIsIgnored) {
    ExecutionPlan finalize = RunToFinalize(MakeRequestSpec("r1", /*num_pages=*/4));
    auto stream_wb = FindWriteBack(finalize);
    ASSERT_TRUE(stream_wb.has_value());
    EXPECT_FALSE(FindWriteBack(FinishAndReap("r1")).has_value());
    const std::int32_t free_after_reap = scheduler_->AvailableLcmBlocks();

    SendWriteBackDone(stream_wb->op_ids.at(0));
    ASSERT_EQ(scheduler_->HostPoolCachedBlocks(), 6);
    const std::int32_t free_after_ack = scheduler_->AvailableLcmBlocks();
    EXPECT_EQ(free_after_ack, free_after_reap + 6) << "the ack publishes host entries and returns the six pins";

    // A replayed ack must be a no-op (the ledger already retired the op).
    SendWriteBackDone(stream_wb->op_ids.at(0));
    EXPECT_EQ(scheduler_->HostPoolCachedBlocks(), 6);
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_after_ack);
}

// ---------------------------------------------------------------------------
// M15 host-hit load-back: an admission whose device match ends inside the host
// index extends it from the host tier; the plan carries one H2D load-back and
// LoadBackDone releases the host load pins and the destination-page pins.
// ---------------------------------------------------------------------------
class HostHitSuite : public StreamingSinkSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = StreamingSinkSuite::MakeConfig();
        cfg.disable_prefix_cache = false;
        // 17 device pages -> 16 free (page 0 is null): a 5-page churn request's
        // peak (10 prefill + 2 reserve) takes 12 of them, and the startup bound
        // keeps two blocks per group, for a tail handover and the copy-in
        // blocks held beside it; two churns in a row recycle every one of r1's
        // cached pages.
        cfg.device_allocator.total_pages = 17;
        cfg.host_allocator.total_pages =
            49;  // ample (+null page 0): r1's, both churns' and a filler's entries fit un-evicted
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        for (auto& g : cfg.cache_groups) {
            g.total_pages = cfg.device_allocator.total_pages;
        }
        SetTestSnapshotPool(cfg);
        return cfg;
    }

    static std::optional<LoadBackBatch> FindLoadBack(const ExecutionPlan& plan) {
        auto ops = ExtractCacheOpsOfKind<LoadBackBatch>(plan);
        if (ops.empty()) {
            return std::nullopt;
        }
        EXPECT_EQ(ops.size(), 1u) << "the plan must carry at most one merged load-back list";
        return std::get<LoadBackBatch>(ops.front());
    }

    // Full sink lifecycle: completed Full+SWA pages stream at finalize; finish
    // emits leftover decode pages, the partial page at the computed frontier
    // (both groups) and latest snapshots.
    std::vector<WriteBackBatch> RunSinkLifecycle(const RequestSpec& spec) {
        ExecutionPlan finalize = RunToFinalize(spec);
        ExecutionPlan finish = FinishAndReap(spec.request_id);
        std::vector<WriteBackBatch> write_backs;
        if (auto wb = FindWriteBack(finalize)) {
            write_backs.push_back(*wb);
        }
        if (auto wb = FindWriteBack(finish)) {
            write_backs.push_back(*wb);
        }
        return write_backs;
    }

    // r1 (tokens 1..8, two generated) indexes 8 host entries (4 Full + 2 SWA
    // at finalize, the one-token tail in both groups at finish); two churn
    // requests then flood the free list so r1's pages survive ONLY on the
    // host tier (one churn evicts six of r1's eight; the second, finding the
    // pool full, evicts the oldest entries first: r1's last two).
    void SeedHostThenEvictDevice() {
        auto wb1 = RunSinkLifecycle(MakeRequestSpec("r1", /*num_pages=*/4));
        ASSERT_EQ(wb1.size(), 2u);
        for (const auto& wb : wb1) {
            SendWriteBackDone(wb.op_ids.at(0));
        }
        ASSERT_EQ(scheduler_->HostPoolCachedBlocks(), 8);
        // Host cache entries retain their host blocks until host eviction.
        ASSERT_EQ(scheduler_->HostPoolFreeBlocks(), 40);

        for (const auto& [id, start] : {std::pair{"churn", 501}, std::pair{"churn2", 801}}) {
            auto wb3 = RunSinkLifecycle(MakeRequestSpec(id, /*num_pages=*/5, start));
            ASSERT_EQ(wb3.size(), 2u);
            for (const auto& wb : wb3) {
                SendWriteBackDone(wb.op_ids.at(0));
            }
        }
        ASSERT_EQ(scheduler_->HostPoolCachedBlocks(), 26) << "per churn 5 Full + 2 SWA + its tail in both groups";
        ASSERT_EQ(scheduler_->AvailableLcmBlocks(), 16) << "every seeding request fully retired";
    }
};

// A tail that survives only on Host is loaded straight into the hitter's
// private pages: one unkeyed load row per tail block, no Device entry for
// them, and the hitter resumes at the token the tail ends at.
TEST_F(HostHitSuite, AHostTailLoadsIntoPrivatePagesWithoutRepublication) {
    SeedHostThenEvictDevice();
    // r1's stream was [1..8, 9001, 9002]; its finish published the tail [9001]
    // at token 9. r2 repeats the nine tokens and diverges after them.
    Submit(RequestSpec{.request_id = "r2", .tokens = {1, 2, 3, 4, 5, 6, 7, 8, 9001, 77, 78}});
    const ExecutionPlan plan = PlanOnce();
    const ForwardBatch* op = FindForwardBatch(plan);
    ASSERT_NE(op, nullptr);
    ASSERT_EQ(op->request_ids, std::vector<std::string>{"r2"});
    EXPECT_EQ(op->extend_prefix_lens.at(0), 9) << "the Host tail is the hit boundary";
    EXPECT_EQ(op->input_lengths.at(0), 2);
    auto lb = FindLoadBack(plan);
    ASSERT_TRUE(lb.has_value());
    EXPECT_EQ(lb->src_pages.at(0).size(), 7u)
        << "4 full pages and the full tail block; the SWA lookback behind token 9 is page block [6,8) and the tail";
    EXPECT_TRUE(plan.pages_to_copy.at("full").empty()) << "a Host tail is loaded, not copied";
    const auto full_row = op->BlockTables().at("full").at(0);
    EXPECT_EQ(lb->dst_pages.at(0).at(4), full_row.at(4)) << "the tail block lands in the hitter's own slot 4";
    EXPECT_EQ(scheduler_->TailEntries(), 3u) << "r1's and the churns' tails stay enumerable while Host holds them";

    SendLoadBackDone(lb->op_ids.at(0));
    SendForwardDone("r2", {9003});
    const ExecutionPlan first_decode = PlanOnce();
    // r2's own prompt end publishes its tail at 11 and copies its partial
    // pages; the loaded tail block of token 9 was never republished, so the
    // page [9001 77] r2 completed is published under r2's own chain.
    auto stream_wb = FindWriteBack(first_decode);
    ASSERT_TRUE(stream_wb.has_value());
    EXPECT_EQ(plan.pages_to_copy.at("full").size(), 0u);
    EXPECT_EQ(first_decode.pages_to_copy.at("full").size(), 1u);
    SendWriteBackDone(stream_wb->op_ids.at(0));
    SendForwardDone("r2", {9004});
    SendFinish("r2");
    AckWriteBacks(PlanOnce());
    PlanOnce();
}

TEST_F(HostHitSuite, HostHitLoadsBackAfterDeviceEviction) {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();
    ASSERT_EQ(free_at_start, 16);
    SeedHostThenEvictDevice();

    // r2 extends r1 by one page, so r1's 8-token endpoint is a matchable boundary:
    // full extension 4 blocks + SWA resume tail 2 blocks = 6 transfer pairs.
    Submit(MakeRequestSpec("r2", /*num_pages=*/5));
    ExecutionPlan plan = PlanOnce();
    auto lb = FindLoadBack(plan);
    ASSERT_TRUE(lb.has_value());
    ASSERT_EQ(lb->op_ids.size(), 1u);
    ASSERT_EQ(lb->src_pages.at(0).size(), 6u);
    ASSERT_EQ(lb->dst_pages.at(0).size(), 6u);

    const ForwardBatch* op = FindForwardBatch(plan);
    ASSERT_NE(op, nullptr);
    ASSERT_EQ(op->request_ids.size(), 1u);
    // The input window skips the 8 host-hit tokens exactly as a device hit would.
    EXPECT_EQ(op->input_lengths.at(0), 2);
    EXPECT_EQ(op->extend_prefix_lens.at(0), 8);
    EXPECT_EQ(op->prefill_lengths.at(0), 10);
    EXPECT_EQ(op->input_ids, MakeTokens(/*count=*/2, /*start=*/9));
    EXPECT_EQ(op->BlockTables().at("full").at(0).size(), 6u) << "4 extension + 2 fresh pages, all new to the table";
    EXPECT_EQ(op->BlockTables().at("swa").at(0).size(), 6u);

    // Wire pairs are group-major: full ext slots 0..3, then SWA slots 2..3.
    const auto full_row = op->BlockTables().at("full").at(0);
    const auto swa_row = op->BlockTables().at("swa").at(0);
    ASSERT_EQ(full_row.size(), 6u);
    ASSERT_EQ(swa_row.size(), 6u);
    const auto& dst = lb->dst_pages.at(0);
    EXPECT_EQ(dst.at(0), full_row.at(0));
    EXPECT_EQ(dst.at(1), full_row.at(1));
    EXPECT_EQ(dst.at(2), full_row.at(2));
    EXPECT_EQ(dst.at(3), full_row.at(3));
    EXPECT_EQ(swa_row.at(0), 0) << "swa slot 0 is the pre-window hole";
    EXPECT_EQ(swa_row.at(1), 0) << "swa slot 1 is the pre-window hole";
    EXPECT_EQ(dst.at(4), swa_row.at(2));
    EXPECT_EQ(dst.at(5), swa_row.at(3));

    // The 6 matched host entries stay load-pinned until LoadBackDone retires the op.
    EXPECT_EQ(scheduler_->HostPoolPinnedBlocks(), 6);
    SendLoadBackDone(lb->op_ids.at(0));
    EXPECT_EQ(scheduler_->HostPoolPinnedBlocks(), 0);

    // r2 holds 6 loaded blocks and 4 fresh blocks.
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start - 10);

    SendForwardDone("r2", {9001});
    ExecutionPlan finalize = PlanOnce();
    auto stream_wb = FindWriteBack(finalize);
    ASSERT_TRUE(stream_wb.has_value()) << "r2's newly completed prefill pages must stream";
    SendWriteBackDone(stream_wb->op_ids.at(0));
    SendForwardDone("r2", {9002});
    SendFinish("r2");
    AckWriteBacks(PlanOnce());
    PlanOnce();
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start) << "pool balances after the host-hit request";
}

TEST_F(HostHitSuite, EmptyHostIndexEmitsNoLoadBack) {
    Submit(MakeRequestSpec("r1", /*num_pages=*/4));
    ExecutionPlan plan = PlanOnce();
    ASSERT_NE(FindForwardBatch(plan), nullptr);
    EXPECT_FALSE(FindLoadBack(plan).has_value()) << "an empty host index must emit no load-back";
    EXPECT_EQ(scheduler_->HostPoolPinnedBlocks(), 0);
}

TEST_F(HostHitSuite, AbandonedAdmissionUnpins) {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();
    SeedHostThenEvictDevice();

    // Filler: 5 pages -> 10 prefill + 2 reserve = all but four parents while it decodes.
    Submit(MakeRequestSpec("filler", /*num_pages=*/5, /*start=*/701));
    PlanOnce();
    SendForwardDone("filler", {9001});
    ExecutionPlan filler_finalize = PlanOnce();  // finalization slides three expired SWA pages: free = 7
    auto filler_wb = FindWriteBack(filler_finalize);
    ASSERT_TRUE(filler_wb.has_value());
    ASSERT_EQ(scheduler_->AvailableLcmBlocks(), 7);

    // r2's host match takes 6 pins, but the gate needs 4 + 6 ext > 7 free: the
    // abandoning return must give the pins back.
    Submit(MakeRequestSpec("r2", /*num_pages=*/5));
    ExecutionPlan blocked = PlanOnce();
    EXPECT_FALSE(FindLoadBack(blocked).has_value());
    EXPECT_EQ(scheduler_->HostPoolPinnedBlocks(), 0) << "an abandoned admission must unpin its host match";
    EXPECT_EQ(scheduler_->WaitingSize(), 1u);
    EXPECT_EQ(scheduler_->GetHostCacheStats().prefix_hits.host_hit_tokens, 0u) << "a failed attempt counts no hit";

    // Free the filler (its write-back pins included): both decodes planned so
    // far land and it finishes -> r2 admits with the load-back.
    SendWriteBackDone(filler_wb->op_ids.at(0));
    SendForwardDone("filler", {9002});
    SendForwardDone("filler", {9003});
    SendFinish("filler");
    ExecutionPlan after_finish = PlanOnce();
    AckWriteBacks(after_finish);
    auto lb = FindLoadBack(after_finish);
    if (!lb.has_value()) {
        after_finish = PlanOnce();
        lb = FindLoadBack(after_finish);
    }
    ASSERT_TRUE(lb.has_value());
    EXPECT_EQ(lb->src_pages.at(0).size(), 6u);
    EXPECT_EQ(scheduler_->HostPoolPinnedBlocks(), 6);
    EXPECT_EQ(scheduler_->WaitingSize(), 0u);
    const PrefixHitStats admitted_hits = scheduler_->GetHostCacheStats().prefix_hits;
    EXPECT_EQ(admitted_hits.host_hit_tokens, 8u) << "r1's 8 tokens, counted once at the admission";
    EXPECT_EQ(admitted_hits.device_hit_tokens, 0u);

    SendLoadBackDone(lb->op_ids.at(0));
    EXPECT_EQ(scheduler_->HostPoolPinnedBlocks(), 0);
    SendForwardDone("r2", {9001});
    ExecutionPlan finalize = PlanOnce();
    auto stream_wb = FindWriteBack(finalize);
    ASSERT_TRUE(stream_wb.has_value()) << "r2's newly completed prefill pages must stream";
    SendWriteBackDone(stream_wb->op_ids.at(0));
    SendForwardDone("r2", {9002});
    SendFinish("r2");
    AckWriteBacks(PlanOnce());
    PlanOnce();
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start) << "pool balances after the deferred host hit";
}

// A Host win cuts the Device back to its full pages: the Device's tail gives
// way, so the Host loads more than it adds over the Device's own boundary.
TEST_F(SchedulerTestSuite, AHostWinOverADeviceTailLoadsMoreThanItGains) {
    // r0 = [1..8] leaves its four pages on Host alone.
    Submit(MakeRequestSpec("r0", /*num_pages=*/4));
    AckWriteBacks(PlanOnce());
    SendForwardDone("r0", {42});
    SendFinish("r0");
    AckWriteBacks(PlanOnce());
    ASSERT_TRUE(scheduler_->ClearL1Cache());
    // r1 = [1..5] loads pages 0 and 1 from Host and republishes them on the
    // Device; its finish publishes the tail [5] at token 5 there.
    Submit(RequestSpec{.request_id = "r1", .tokens = MakeTokens(5)});
    const ExecutionPlan r1_admitted = PlanOnce();
    for (const CacheOperation& op : ExtractCacheOpsOfKind<LoadBackBatch>(r1_admitted)) {
        SendLoadBackDone(std::get<LoadBackBatch>(op).op_ids.at(0));
    }
    SendForwardDone("r1", {43});
    SendFinish("r1");
    AckWriteBacks(PlanOnce());
    const HostCacheStats before = scheduler_->GetHostCacheStats();

    // r2 = [1..8, 77, 78]: the Device reaches 5 (pages 0 and 1, then the
    // tail), the Host 8 from the Device's four full-page tokens.
    std::vector<std::int32_t> tokens = MakeTokens(8);
    tokens.insert(tokens.end(), {77, 78});
    Submit(RequestSpec{.request_id = "r2", .tokens = tokens});
    const ExecutionPlan plan = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(plan);
    ASSERT_NE(batch, nullptr);
    ASSERT_EQ(batch->request_ids, std::vector<std::string>{"r2"});
    EXPECT_EQ(batch->extend_prefix_lens, std::vector<std::int32_t>{8});
    const HostCacheStats after = scheduler_->GetHostCacheStats();
    EXPECT_EQ(after.prefix_loads.ops - before.prefix_loads.ops, 1u);
    EXPECT_EQ(after.prefix_hits.device_hit_tokens - before.prefix_hits.device_hit_tokens, 4u)
        << "the Device's full pages";
    EXPECT_EQ(after.prefix_hits.host_hit_tokens - before.prefix_hits.host_hit_tokens, 4u)
        << "the Host loads the boundary less the Device's full pages";
    EXPECT_EQ(after.prefix_hits.host_gain_tokens - before.prefix_hits.host_gain_tokens, 3u)
        << "and adds the boundary less the Device's own boundary at 5";
    EXPECT_EQ(after.prefix_loads.ops, 2u) << "r1's load and r2's";
    EXPECT_EQ(after.prefix_loads.blocks, (std::vector<std::uint64_t>{4})) << "r1's two pages and r2's two";
}

// A Submitted request that waits for a slot counts its prompt and its hit
// once, when it is admitted.
TEST_F(SchedulerTestSuite, AFirstAdmissionWaitingForASlotCountsItsHitOnce) {
    config_.max_batch_size = 1;
    config_.max_resident_requests = config_.max_batch_size;
    scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));
    Submit(MakeRequestSpec("r0", /*num_pages=*/2));
    ASSERT_EQ(FindForwardBatch(PlanOnce())->request_ids, std::vector<std::string>{"r0"});
    SendForwardDone("r0", {42});
    Submit(MakeRequestSpec("r1", /*num_pages=*/2));
    ASSERT_EQ(FindForwardBatch(PlanOnce())->request_ids, std::vector<std::string>{"r0"});
    EXPECT_EQ(scheduler_->GetHostCacheStats().prefix_hits.prompt_tokens, 4u) << "r0 holds the one slot";

    SendForwardDone("r0", {43});
    SendFinish("r0");
    const ExecutionPlan admitted = PlanOnce();
    ASSERT_NE(FindForwardBatch(admitted), nullptr);
    ASSERT_EQ(FindForwardBatch(admitted)->request_ids, std::vector<std::string>{"r1"});
    const PrefixHitStats hits = scheduler_->GetHostCacheStats().prefix_hits;
    EXPECT_EQ(hits.device_hit_tokens, 2u) << "r0's first page; the probe stops before r1's last token";
    EXPECT_EQ(hits.prompt_tokens, 4u + 4u);
}

TEST_F(HostHitSuite, AbortDuringLoadKeepsPagesPinned) {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();
    SeedHostThenEvictDevice();

    Submit(MakeRequestSpec("r2", /*num_pages=*/5));
    ExecutionPlan plan = PlanOnce();
    auto lb = FindLoadBack(plan);
    ASSERT_TRUE(lb.has_value());
    ASSERT_EQ(lb->dst_pages.at(0).size(), 6u);
    ASSERT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start - 10);

    // Both the queued forward and H2D destinations keep their resources
    // after cancellation. Reporting the forward first releases only the
    // four fresh pages; the six load destinations still await LoadBackDone.
    SendAbort(*scheduler_, "r2");
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start - 10);
    SendForwardDone("r2");
    PlanOnce();  // reap
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start - 6)
        << "in-flight load destinations must not be reusable";
    EXPECT_EQ(scheduler_->HostPoolPinnedBlocks(), 6) << "the host sources stay pinned too";

    SendLoadBackDone(lb->op_ids.at(0));
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start) << "LoadBackDone releases the destinations";
    EXPECT_EQ(scheduler_->HostPoolPinnedBlocks(), 0);
}

// An abort-during-load leaves pages owned only by the load ledger. Capacity
// handling must wait for LoadBackDone rather than retract or abort a request
// blocked on those pages.
TEST_F(HostHitSuite, CapacityBlockWaitsForInFlightLoads) {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();
    SeedHostThenEvictDevice();

    // Same shape as AbortDuringLoadKeepsPagesPinned: 6 destinations stay ticket-held.
    Submit(MakeRequestSpec("r2", /*num_pages=*/5));
    ExecutionPlan plan = PlanOnce();
    auto lb = FindLoadBack(plan);
    ASSERT_TRUE(lb.has_value());
    SendAbort(*scheduler_, "r2");
    SendForwardDone("r2");
    PlanOnce();  // reap
    ASSERT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start - 6);

    // r3 (fresh tokens, no host hit) charges 10 prefill + 2 reserve = 12 > 10 free: deferred.
    Submit(MakeRequestSpec("r3", /*num_pages=*/5, /*start=*/901));
    ExecutionPlan blocked1 = PlanOnce();
    ASSERT_NE(FindForwardBatch(blocked1), nullptr);
    EXPECT_TRUE(FindForwardBatch(blocked1)->request_ids.empty());
    // A second blocked round is also quiet while the load ledger owns pages.
    ExecutionPlan blocked2 = PlanOnce();
    ASSERT_NE(FindForwardBatch(blocked2), nullptr);
    EXPECT_TRUE(FindForwardBatch(blocked2)->request_ids.empty());
    EXPECT_EQ(scheduler_->WaitingSize(), 1u) << "deferred r3 stays intact in the waiting set";

    // LoadBackDone frees the 6 destinations: r3's 12-block gate now clears.
    SendLoadBackDone(lb->op_ids.at(0));
    ASSERT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start);
    ExecutionPlan admitted = PlanOnce();
    const ForwardBatch* op = FindForwardBatch(admitted);
    ASSERT_NE(op, nullptr);
    ASSERT_EQ(op->request_ids.size(), 1u);
    EXPECT_EQ(op->request_ids.at(0), "r3");
    EXPECT_EQ(scheduler_->WaitingSize(), 0u);
}

// A LoadBackDone whose op_id was already retired must hit the silent-ignore arm:
// no crash, no double UnpinLoad, no double-free of the destination pages.
TEST_F(HostHitSuite, DuplicateLoadBackDoneIsIgnored) {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();
    SeedHostThenEvictDevice();

    Submit(MakeRequestSpec("r2", /*num_pages=*/5));
    ExecutionPlan plan = PlanOnce();
    auto lb = FindLoadBack(plan);
    ASSERT_TRUE(lb.has_value());
    ASSERT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start - 10);

    SendLoadBackDone(lb->op_ids.at(0));
    EXPECT_EQ(scheduler_->HostPoolPinnedBlocks(), 0);
    const std::int32_t free_after_first = scheduler_->AvailableLcmBlocks();
    EXPECT_EQ(free_after_first, free_at_start - 10) << "destinations still table-held: no free-list change";

    SendLoadBackDone(lb->op_ids.at(0));  // duplicate
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_after_first) << "a duplicate Done must not double-free";
    EXPECT_EQ(scheduler_->HostPoolPinnedBlocks(), 0);

    SendForwardDone("r2", {9001});
    ExecutionPlan finalize = PlanOnce();
    auto stream_wb = FindWriteBack(finalize);
    ASSERT_TRUE(stream_wb.has_value()) << "r2's newly completed prefill pages must stream";
    SendWriteBackDone(stream_wb->op_ids.at(0));
    SendForwardDone("r2", {9002});
    SendFinish("r2");
    AckWriteBacks(PlanOnce());
    PlanOnce();
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start) << "pool balances despite the duplicate event";
}

// ---------------------------------------------------------------------------
// M15 host hit + chunked prefill: later chunks must count the host extension as
// computed tokens, and an SWA slide that punches a still-loading destination
// page must leave it ticket-protected until LoadBackDone.
// ---------------------------------------------------------------------------
// A Host tail whose blocks a sliding group only partly needs (W=2 over
// two-token blocks needs the one block holding the row before T; a
// three-token tail spans two): the block below the window is a hole the
// request never writes, so it gets no page and the plan counts none.
class HostTailBelowWindowSuite : public SchedulerTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg{};
        cfg.prefix_granularity = 4;
        cfg.device_allocator.total_pages = 15;  // fourteen usable
        cfg.host_allocator.total_pages = 33;
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        cfg.max_scheduled_tokens = 64;
        cfg.max_batch_size = 8;
        cfg.max_resident_requests = cfg.max_batch_size;
        cfg.enable_l3_storage = false;
        cfg.disable_l2_cache = false;
        cfg.disable_prefix_cache = false;
        cfg.cache_groups = {
            MakeGroup("full", 4, cfg.device_allocator.total_pages, AttnKind::kFull),
            MakeGroup("swa", 2, cfg.device_allocator.total_pages, AttnKind::kSlidingWindow,
                      /*sliding_window_tokens=*/2),
        };
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

TEST_F(HostTailBelowWindowSuite, ATailBlockBelowTheWindowStaysAHoleAndCostsNothing) {
    // r1 = [1..7] + one decode: finish publishes page 0 and the tail at 7 --
    // the full group's block [4, 7), the sliding group's window block [6, 7)
    // -- and streams them to Host.
    Submit(RequestSpec{.request_id = "r1", .tokens = MakeTokens(7), .max_new_tokens = 2});
    AckWriteBacks(PlanOnce());
    SendForwardDone("r1", {101});
    AckWriteBacks(PlanOnce());
    SendForwardDone("r1", {102});
    SendFinish("r1");
    AckWriteBacks(PlanOnce());
    ASSERT_TRUE(scheduler_->ClearL1Cache()) << "the Host tier alone holds r1";
    ASSERT_EQ(scheduler_->TailEntries(), 1u);

    // A filler holds nine of the fourteen blocks: 3 full (seven tokens, the
    // decode slot and the two-token admission headroom) + 4 sliding, and the
    // copy-in block of its prompt end at 7 in each group.
    Submit(RequestSpec{.request_id = "filler", .tokens = MakeTokens(7, 501), .max_new_tokens = 2});
    ASSERT_NE(FindForwardBatch(PlanOnce()), nullptr);
    ASSERT_EQ(scheduler_->AvailableLcmBlocks(), 5);

    // r2 = [1..7, 77]: the Host tail at 7 is the hit. The full group loads
    // page 0 and the tail block (2) and grows by one (3); the sliding group
    // loads the window block [6, 7) (1) and grows by one (2): five blocks,
    // exactly what is free, with the tail block [4, 6) below the window left
    // a hole.
    Submit(RequestSpec{.request_id = "r2",
                       .tokens =
                           [] {
                               std::vector<std::int32_t> tokens = MakeTokens(7);
                               tokens.push_back(77);
                               return tokens;
                           }(),
                       .max_new_tokens = 1});
    const ExecutionPlan admitted = PlanOnce();
    const ForwardBatch* r2 = FindForwardBatch(admitted);
    ASSERT_NE(r2, nullptr);
    ASSERT_EQ(r2->request_ids, std::vector<std::string>{"r2"});
    EXPECT_EQ(r2->extend_prefix_lens, std::vector<std::int32_t>{7});
    const auto loads = ExtractCacheOpsOfKind<LoadBackBatch>(admitted);
    ASSERT_EQ(loads.size(), 1u);
    EXPECT_EQ(std::get<LoadBackBatch>(loads.front()).src_pages.at(0).size(), 3u)
        << "page 0 and the tail block of the full group; the window block [6, 7) of the sliding group";
    const auto swa = r2->BlockTables().at("swa").at(0);
    ASSERT_GE(swa.size(), 4u);
    EXPECT_EQ(swa.at(0), 0);
    EXPECT_EQ(swa.at(1), 0);
    EXPECT_EQ(swa.at(2), 0) << "the tail block [4, 6) lies below the window: a hole, not a fresh page";
    EXPECT_GT(swa.at(3), 0) << "the loaded window block";
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), 0);
}

class ChunkedHostHitSuite : public HostHitSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = HostHitSuite::MakeConfig();
        cfg.max_scheduled_tokens = 4;  // 4-token prefill chunks
        // 21 -> 20 free: r2's first chunk holds 10 (6 ext + 4 fresh) and its second
        // chunk charges 6 with zero slide credit (ticket-held punches don't count).
        cfg.device_allocator.total_pages = 21;
        // 36 usable: both seeding requests' pages and tails stay Host-resident
        // (32 entries) with room for r2's own streams.
        cfg.host_allocator.total_pages = 37;
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        for (auto& g : cfg.cache_groups) {
            g.total_pages = cfg.device_allocator.total_pages;
        }
        SetTestSnapshotPool(cfg);
        return cfg;
    }

    // Chunked twin of RunSinkLifecycle: ACK prefill Full+SWA streams round by round,
    // then ACK any leftover finish write-back.
    void RunChunkedSinkLifecycle(const RequestSpec& spec, std::int32_t prefill_rounds) {
        Submit(spec);
        for (std::int32_t i = 0; i < prefill_rounds; ++i) {
            ExecutionPlan plan = PlanOnce();
            ASSERT_NE(FindForwardBatch(plan), nullptr) << "chunk " << i;
            ASSERT_EQ(FindForwardBatch(plan)->request_ids.size(), 1u) << "chunk " << i << " must be admitted";
            AckWriteBacks(plan);
            if (i + 1 < prefill_rounds) {
                SendForwardDone(spec.request_id);  // an intermediate chunk lands: KV only
            }
        }
        SendForwardDone(spec.request_id, {9001});
        AckWriteBacks(PlanOnce());  // finalize: registration + drain
        AckWriteBacks(FinishAndReap(spec.request_id));
    }

    // r1 (4 pages) indexes 8 host entries over 2 chunks plus its tail in both
    // groups at finish; the churn request must pop 22 free-list entries (full
    // 10 + swa 10 + reserve 2) = the 10 fresh blocks still unused plus ALL 12
    // of r1's cached blocks, so r1 survives host-only.
    void SeedHostThenEvictDeviceChunked() {
        RunChunkedSinkLifecycle(MakeRequestSpec("r1", /*num_pages=*/4), /*prefill_rounds=*/2);
        ASSERT_EQ(scheduler_->HostPoolCachedBlocks(), 10);
        RunChunkedSinkLifecycle(MakeRequestSpec("churn", /*num_pages=*/10, /*start=*/501), /*prefill_rounds=*/5);
        ASSERT_EQ(scheduler_->HostPoolCachedBlocks(), 32);
        ASSERT_EQ(scheduler_->AvailableLcmBlocks(), 20) << "both seeding requests fully retired";
    }
};

TEST_F(ChunkedHostHitSuite, ChunkedPrefillAfterHostHit) {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();
    ASSERT_EQ(free_at_start, 20);
    SeedHostThenEvictDeviceChunked();

    // r2: 16 tokens sharing r1's first 8. Host extension = 4 blocks (full run 0..3;
    // swa tail ceil((W-1)/P)=2 at the boundary) -> real pages full 4 + swa 2 = 6.
    Submit(MakeRequestSpec("r2", /*num_pages=*/8));
    ExecutionPlan c1 = PlanOnce();
    auto lb = FindLoadBack(c1);
    ASSERT_TRUE(lb.has_value());
    ASSERT_EQ(lb->src_pages.at(0).size(), 6u);
    EXPECT_EQ(scheduler_->HostPoolPinnedBlocks(), 6);

    const ForwardBatch* op1 = FindForwardBatch(c1);
    ASSERT_NE(op1, nullptr);
    ASSERT_EQ(op1->request_ids.size(), 1u);
    // First chunk: the 8 host-hit tokens are computed; chunk covers tokens [8,12).
    EXPECT_EQ(op1->extend_prefix_lens.at(0), 8);
    EXPECT_EQ(op1->input_lengths.at(0), 4);
    EXPECT_EQ(op1->prefill_lengths.at(0), 16);
    // 6 ext + 2 fresh/group: 10 blocks held.
    ASSERT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start - 10);
    SendForwardDone("r2");

    // Chunk 2 completes prefill; its slide at num_computed=12 punches swa ext slots
    // 2,3 = LOADED destinations mid-copy. The ticket must keep them off the free list.
    ExecutionPlan c2 = PlanOnce();
    const ForwardBatch* op2 = FindForwardBatch(c2);
    ASSERT_NE(op2, nullptr);
    ASSERT_EQ(op2->request_ids.size(), 1u);
    EXPECT_EQ(op2->extend_prefix_lens.at(0), 12) << "chunk 2 must see ext(8) + chunk1(4) as computed";
    EXPECT_EQ(op2->input_lengths.at(0), 4);
    AckWriteBacks(c2);  // pages 4,5 registered this round; ack so only the ticket pins remain
    // Four input tokens plus one decode-reserve token require 3 new pages per
    // group; the 2 punched load destinations stay ticket-held.
    ASSERT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start - 16);
    EXPECT_EQ(scheduler_->HostPoolPinnedBlocks(), 6) << "the copy is still in flight";

    // LoadBackDone releases exactly the 2 punched destinations (the other 4 stay table-held).
    SendLoadBackDone(lb->op_ids.at(0));
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start - 14);
    EXPECT_EQ(scheduler_->HostPoolPinnedBlocks(), 0);

    SendForwardDone("r2", {9001});
    ExecutionPlan finalize = PlanOnce();
    ASSERT_NE(FindForwardBatch(finalize), nullptr);
    EXPECT_EQ(scheduler_->DecodingSize(), 1u);
    AckWriteBacks(finalize);
    SendForwardDone("r2", {9002});
    SendFinish("r2");
    AckWriteBacks(PlanOnce());  // any remaining decode write-back + reap
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start) << "pool balances after the chunked host hit";
}

class BoundedReplaySuite : public SchedulerTestSuite {
protected:
    static constexpr std::int32_t kReplayWindow = 16;

    virtual std::int32_t MaxScheduledTokens() const { return 64; }
    virtual std::int32_t MaxBatchSize() const { return 8; }
    virtual bool MixedPrefillDecode() const { return false; }
    virtual std::int32_t PrefixReplayTokens() const { return 0; }

    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg{};
        cfg.prefix_granularity = 8;
        cfg.device_allocator.total_pages = 256;
        cfg.host_allocator.total_pages = 256;
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        cfg.max_scheduled_tokens = MaxScheduledTokens();
        cfg.max_batch_size = MaxBatchSize();
        cfg.max_resident_requests = cfg.max_batch_size;
        cfg.enable_l3_storage = false;
        cfg.disable_l2_cache = true;
        cfg.enable_mixed_prefill_decode = MixedPrefillDecode();
        cfg.prefix_replay_tokens = PrefixReplayTokens();

        CacheGroupConfig swa =
            MakeGroup("swa", /*block_granularity=*/4, cfg.device_allocator.total_pages, AttnKind::kSlidingWindow,
                      /*sliding_window_tokens=*/kReplayWindow);
        swa.replayable = true;
        CacheGroupConfig tail =
            MakeGroup("tail", /*block_granularity=*/2, cfg.device_allocator.total_pages, AttnKind::kSlidingWindow,
                      /*sliding_window_tokens=*/2);
        tail.replayable = true;
        cfg.cache_groups = {
            MakeGroup("full", cfg.prefix_granularity, cfg.device_allocator.total_pages, AttnKind::kFull),
            swa,
            tail,
        };
        SetTestSnapshotPool(cfg);
        return cfg;
    }

    RequestSpec MakeSpecWithTokens(const std::string& id, std::vector<std::int32_t> tokens) {
        return RequestSpec{.request_id = id, .tokens = std::move(tokens)};
    }

    // Prefill (one chunk) -> one decode round -> finish; returns the prefill
    // op's per-group rows. The decode round publishes the page hashes.
    std::map<std::string, std::vector<std::int32_t>> RunLifecycle(const RequestSpec& spec) {
        Submit(spec);
        const ExecutionPlan prefill = PlanOnce();
        const ForwardBatch* op = FindForwardBatch(prefill);
        EXPECT_NE(op, nullptr);
        std::map<std::string, std::vector<std::int32_t>> rows;
        if (op != nullptr) {
            EXPECT_EQ(op->extend_replay_lens.at(0), 0) << "a cold prompt re-feeds nothing";
            for (const auto& [gid, table] : op->BlockTables()) {
                rows[gid] = table.at(0);
            }
        }
        SendForwardDone(spec.request_id, {9001});
        PlanOnce();
        SendForwardDone(spec.request_id, {9002});
        SendFinish(spec.request_id);
        PlanOnce();
        return rows;
    }

    static std::vector<std::int32_t> Slice(const std::vector<std::int32_t>& tokens, std::int32_t begin,
                                           std::int32_t end) {
        return {tokens.begin() + begin, tokens.begin() + end};
    }

    static void ExpectHolesThenPages(const std::vector<std::int32_t>& row, std::int32_t first_page,
                                     std::int32_t min_pages, const char* what) {
        ASSERT_GE(static_cast<std::int32_t>(row.size()), min_pages) << what;
        for (std::int32_t slot = 0; slot < first_page; ++slot) {
            EXPECT_EQ(row[static_cast<std::size_t>(slot)], 0) << what << " slot " << slot << " must be a hole";
        }
        for (std::int32_t slot = first_page; slot < min_pages; ++slot) {
            EXPECT_GT(row[static_cast<std::size_t>(slot)], 0) << what << " slot " << slot << " must be a page";
        }
    }
};

TEST_F(BoundedReplaySuite, FirstChunkAfterHitReplaysWindow) {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();
    const RequestSpec r1 = MakeRequestSpec("r1", /*num_pages=*/4);  // 32 tokens
    const auto r1_rows = RunLifecycle(r1);
    ASSERT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start);

    // r2 = r1's 32 tokens + 8 new: the closed group hits P=32 on its own; the
    // replayable groups claim nothing and the window [16, 32) is re-fed.
    std::vector<std::int32_t> tokens = r1.tokens;
    const std::vector<std::int32_t> tail = MakeTokens(/*count=*/8, /*start=*/901);
    tokens.insert(tokens.end(), tail.begin(), tail.end());
    Submit(MakeSpecWithTokens("r2", tokens));

    const ExecutionPlan plan = PlanOnce();
    const ForwardBatch* op = FindForwardBatch(plan);
    ASSERT_NE(op, nullptr);
    ASSERT_EQ(op->request_ids.size(), 1u);
    EXPECT_EQ(op->extend_prefix_lens.at(0), 16);
    EXPECT_EQ(op->extend_replay_lens.at(0), kReplayWindow);
    EXPECT_EQ(op->input_lengths.at(0), kReplayWindow + 8);
    EXPECT_EQ(op->prefill_lengths.at(0), 40);
    EXPECT_EQ(op->input_ids, Slice(tokens, 16, 40));

    // Closed group: r1's four pages are shared, then fresh pages follow.
    const auto full_row = op->BlockTables().at("full").at(0);
    ASSERT_GE(full_row.size(), 5u);
    for (std::size_t slot = 0; slot < 4; ++slot) {
        EXPECT_EQ(full_row[slot], r1_rows.at("full").at(slot)) << "full slot " << slot;
    }
    EXPECT_GT(full_row[4], 0);
    // Replayable groups: each materializes only its trailing retention window
    // (swa window 16 -> from token 25, page 6; tail window 2 -> from token 39,
    // page 19) through the 40 computed tokens plus the decode slot; interior
    // slots below stay null holes.
    ExpectHolesThenPages(op->BlockTables().at("swa").at(0), /*first_page=*/25 / 4, /*min_pages=*/41 / 4 + 1, "swa");
    ExpectHolesThenPages(op->BlockTables().at("tail").at(0), /*first_page=*/39 / 2, /*min_pages=*/41 / 2 + 1, "tail");

    // Progress is the chunk, not the replay: r2 decodes from position 40 and
    // frees everything on finish.
    SendForwardDone("r2", {199});
    ASSERT_NE(FindForwardBatch(PlanOnce()), nullptr);
    EXPECT_EQ(scheduler_->DecodingSize(), 1u);
    SendForwardDone("r2", {200});
    SendFinish("r2");
    PlanOnce();
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start);
}

TEST_F(BoundedReplaySuite, HitShorterThanWindowReplaysWholePrefix) {
    const RequestSpec r1 = MakeRequestSpec("r1", /*num_pages=*/1);  // 8 tokens
    RunLifecycle(r1);

    std::vector<std::int32_t> tokens = r1.tokens;
    const std::vector<std::int32_t> tail = MakeTokens(/*count=*/8, /*start=*/901);
    tokens.insert(tokens.end(), tail.begin(), tail.end());
    Submit(MakeSpecWithTokens("r2", tokens));

    const ExecutionPlan op_plan = PlanOnce();
    const ForwardBatch* op = FindForwardBatch(op_plan);
    ASSERT_NE(op, nullptr);
    // P=8 < W=16: the whole hit prefix is re-fed and the forward starts at 0.
    EXPECT_EQ(op->extend_prefix_lens.at(0), 0);
    EXPECT_EQ(op->extend_replay_lens.at(0), 8);
    EXPECT_EQ(op->input_lengths.at(0), 16);
    EXPECT_EQ(op->input_ids, tokens);
    EXPECT_GT(op->BlockTables().at("swa").at(0).at(0), 0) << "no hole: the private suffix starts at 0";
}

TEST_F(BoundedReplaySuite, NoHitNoReplay) {
    Submit(MakeSpecWithTokens("r1", MakeTokens(/*count=*/12)));
    const ExecutionPlan op_plan = PlanOnce();
    const ForwardBatch* op = FindForwardBatch(op_plan);
    ASSERT_NE(op, nullptr);
    EXPECT_EQ(op->extend_prefix_lens.at(0), 0);
    EXPECT_EQ(op->extend_replay_lens.at(0), 0);
    EXPECT_EQ(op->input_lengths.at(0), 12);
}

TEST_F(BoundedReplaySuite, FinalChunkKeepsAtLeastTheWindow) {
    // 70 tokens with a 64-token budget would leave a 6-token final chunk; the
    // first chunk is shortened so the final chunk holds exactly the window.
    const std::vector<std::int32_t> tokens = MakeTokens(/*count=*/70);
    Submit(MakeSpecWithTokens("r1", tokens));

    const ExecutionPlan chunk1_plan = PlanOnce();
    const ForwardBatch* chunk1 = FindForwardBatch(chunk1_plan);
    ASSERT_NE(chunk1, nullptr);
    EXPECT_EQ(chunk1->extend_prefix_lens.at(0), 0);
    EXPECT_EQ(chunk1->extend_replay_lens.at(0), 0);
    EXPECT_EQ(chunk1->input_lengths.at(0), 70 - kReplayWindow);

    const ExecutionPlan chunk2_plan = PlanOnce();
    const ForwardBatch* chunk2 = FindForwardBatch(chunk2_plan);
    ASSERT_NE(chunk2, nullptr);
    EXPECT_EQ(chunk2->extend_prefix_lens.at(0), 70 - kReplayWindow);
    EXPECT_EQ(chunk2->extend_replay_lens.at(0), 0);
    EXPECT_EQ(chunk2->input_lengths.at(0), kReplayWindow);
    EXPECT_EQ(chunk2->input_ids, Slice(tokens, 54, 70));

    SendForwardDone("r1", {});
    SendForwardDone("r1", {9001});
    const ExecutionPlan decode_plan = PlanOnce();
    ASSERT_NE(FindForwardBatch(decode_plan), nullptr);
    EXPECT_EQ(scheduler_->DecodingSize(), 1u) << "decode resumes at position 70";
}

TEST_F(BoundedReplaySuite, FinalChunkAlreadyAtLeastTheWindowIsUnchanged) {
    Submit(MakeSpecWithTokens("r1", MakeTokens(/*count=*/84)));
    ASSERT_NE(FindForwardBatch(PlanOnce()), nullptr);
    const ExecutionPlan chunk2_plan = PlanOnce();
    const ForwardBatch* chunk2 = FindForwardBatch(chunk2_plan);
    ASSERT_NE(chunk2, nullptr);
    EXPECT_EQ(chunk2->extend_prefix_lens.at(0), 64);
    EXPECT_EQ(chunk2->extend_replay_lens.at(0), 0);
    EXPECT_EQ(chunk2->input_lengths.at(0), 20);
}

TEST_F(BoundedReplaySuite, ReplayRowsDebitTokenBudget) {
    const RequestSpec r1 = MakeRequestSpec("r1", /*num_pages=*/4);
    RunLifecycle(r1);

    std::vector<std::int32_t> tokens = r1.tokens;
    const std::vector<std::int32_t> tail = MakeTokens(/*count=*/8, /*start=*/901);
    tokens.insert(tokens.end(), tail.begin(), tail.end());
    // r2 costs 16 replay + 8 new rows; r3's first chunk gets the remaining 40.
    Submit({MakeSpecWithTokens("r2", tokens), MakeSpecWithTokens("r3", MakeTokens(/*count=*/60, /*start=*/5001))});

    const ExecutionPlan op_plan = PlanOnce();
    const ForwardBatch* op = FindForwardBatch(op_plan);
    ASSERT_NE(op, nullptr);
    ASSERT_EQ(op->request_ids, (std::vector<std::string>{"r2", "r3"}));
    EXPECT_EQ(op->extend_replay_lens, (std::vector<std::int32_t>{kReplayWindow, 0}));
    EXPECT_EQ(op->input_lengths, (std::vector<std::int32_t>{kReplayWindow + 8, 64 - kReplayWindow - 8}));
}

// r1's 60 tokens leave r2 a budget of 4: its 10-token prompt would end in a
// 6-token chunk, shorter than the window, and no earlier cut leaves the
// window whole. r2 waits a round, and its prompt counts once, when it is
// admitted the next round.
TEST_F(BoundedReplaySuite, AFirstChunkWithNoRoomForTheFinalWindowWaitsARound) {
    Submit({MakeSpecWithTokens("r1", MakeTokens(/*count=*/60)),
            MakeSpecWithTokens("r2", MakeTokens(/*count=*/10, /*start=*/5001))});
    const ExecutionPlan first = PlanOnce();
    ASSERT_NE(FindForwardBatch(first), nullptr);
    EXPECT_EQ(FindForwardBatch(first)->request_ids, std::vector<std::string>{"r1"});
    EXPECT_EQ(scheduler_->GetHostCacheStats().prefix_hits.prompt_tokens, 60u) << "r1's alone";

    SendForwardDone("r1", {9001});
    const ExecutionPlan second = PlanOnce();
    ASSERT_NE(FindForwardBatch(second), nullptr);
    EXPECT_EQ(FindForwardBatch(second)->request_ids, std::vector<std::string>{"r2"});
    EXPECT_EQ(FindForwardBatch(second)->input_lengths, std::vector<std::int32_t>{10});
    EXPECT_EQ(scheduler_->GetHostCacheStats().prefix_hits.prompt_tokens, 60u + 10u);
}

// The DSpark cap (prefix_replay_tokens) shortens the probe first; bounded
// replay then re-feeds its window before whatever hit remains.
class BoundedReplayWithDSparkCapSuite : public BoundedReplaySuite {
protected:
    std::int32_t PrefixReplayTokens() const override { return 8; }
};

TEST_F(BoundedReplayWithDSparkCapSuite, DSparkCapComposesWithBoundedReplay) {
    const RequestSpec r1 = MakeRequestSpec("r1", /*num_pages=*/4);  // 32 tokens
    RunLifecycle(r1);

    std::vector<std::int32_t> tokens = r1.tokens;
    const std::vector<std::int32_t> tail = MakeTokens(/*count=*/4, /*start=*/901);
    tokens.insert(tokens.end(), tail.begin(), tail.end());  // 36 tokens
    Submit(MakeSpecWithTokens("r2", tokens));

    const ExecutionPlan op_plan = PlanOnce();
    const ForwardBatch* op = FindForwardBatch(op_plan);
    ASSERT_NE(op, nullptr);
    // Cap: (36 - 8) / 8 = 3 pages -> P = 24; window 16 -> s = 8.
    EXPECT_EQ(op->extend_prefix_lens.at(0), 8);
    EXPECT_EQ(op->extend_replay_lens.at(0), kReplayWindow);
    EXPECT_EQ(op->input_lengths.at(0), 36 - 8);
    EXPECT_EQ(op->input_ids, Slice(tokens, 8, 36));
}

// Mixed mode: the decode batch leaves two replay windows for a pending local
// prefill, so a hit chunk always fits in one forward.
class BoundedReplayMixedSuite : public BoundedReplaySuite {
protected:
    std::int32_t MaxScheduledTokens() const override { return 2 * kReplayWindow + 6; }
    std::int32_t MaxBatchSize() const override { return 16; }
    bool MixedPrefillDecode() const override { return true; }
};

TEST_F(BoundedReplayMixedSuite, DecodeBatchLeavesRoomForTheReplayWindow) {
    // Seed the cache with a 24-token prompt (one chunk under the 38 budget).
    const RequestSpec r1 = MakeRequestSpec("r1", /*num_pages=*/3);
    RunLifecycle(r1);

    // Eight decoding requests, each a 4-token prompt.
    std::vector<std::string> decoders;
    for (int i = 0; i < 8; ++i) {
        const std::string id = "d" + std::to_string(i);
        Submit(MakeSpecWithTokens(id, MakeTokens(/*count=*/4, /*start=*/2000 + 10 * i)));
        ASSERT_NE(FindForwardBatch(PlanOnce()), nullptr);
        SendForwardDone(id, {7000 + i});
        decoders.push_back(id);
    }
    ASSERT_NE(FindForwardBatch(PlanOnce()), nullptr);
    for (const std::string& id : decoders) {
        SendForwardDone(id, {8000});
    }
    EXPECT_EQ(scheduler_->DecodingSize(), 8u);

    // r2 hits P=24 (> W) and adds 15 new tokens: fewer than a window, so the
    // whole W + 15 = 31 rows must go in one chunk. With a 38-token budget the
    // decode batch must stop once 2W = 32 tokens remain, i.e. after 6 rows.
    std::vector<std::int32_t> tokens = r1.tokens;
    const std::vector<std::int32_t> tail = MakeTokens(/*count=*/15, /*start=*/901);
    tokens.insert(tokens.end(), tail.begin(), tail.end());
    Submit(MakeSpecWithTokens("r2", tokens));
    const ExecutionPlan op_plan = PlanOnce();
    const ForwardBatch* op = FindForwardBatch(op_plan);
    ASSERT_NE(op, nullptr);
    ASSERT_EQ(op->NumExtends(), 1);
    EXPECT_EQ(op->request_ids.at(0), "r2");
    EXPECT_EQ(op->extend_prefix_lens.at(0), 24 - kReplayWindow);
    EXPECT_EQ(op->extend_replay_lens.at(0), kReplayWindow);
    EXPECT_EQ(op->input_lengths.at(0), kReplayWindow + 15);
    EXPECT_EQ(op->request_ids.size(), 1u + 6u);
}

// PD: a replayable group travels like any sliding window -- the prefill role
// replays locally on its own hits and transfers the retained tail; the decode
// role lands that tail and never re-feeds anything.
class BoundedReplayPrefillRoleSuite : public BoundedReplaySuite {
protected:
    virtual Role RoleUnderTest() const { return Role::kP; }

    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = BoundedReplaySuite::MakeConfig();
        cfg.role = RoleUnderTest();
        for (CacheGroupConfig& group : cfg.cache_groups) {
            group.transfer_policy = CacheTransferPolicy::FullSuffix;
        }
        SetTestSnapshotPool(cfg);
        return cfg;
    }

    void SendBootstrapped(const std::string& request_id) {
        ExecutionEvent event;
        event.With(pd::BootstrappedEvent{request_id});
        scheduler_->Advance(std::move(event));
    }
};

TEST_F(BoundedReplayPrefillRoleSuite, LocalHitReplaysAndTheTailIsWhatTransfers) {
    // r1: a 32-token prompt prefilled in one chunk; its ExtendResult lands
    // the bootstrap token and the closed group's four pages are published.
    const RequestSpec r1 = MakeRequestSpec("r1", /*num_pages=*/4);
    Submit(r1);
    SendBootstrapped("r1");
    const ExecutionPlan first_plan = PlanOnce();
    const ForwardBatch* first = FindForwardBatch(first_plan);
    ASSERT_NE(first, nullptr);
    EXPECT_EQ(first->extend_replay_lens, std::vector<std::int32_t>{0});
    SendForwardDone("r1", {42});
    ASSERT_TRUE(PlanOnce().remote_decode.has_value());

    // r2 = r1's 32 tokens + 8 new: the closed group hits P=32 and the whole
    // swa retention window [16, 32) is re-fed, so the tail a decode peer lands
    // (`full_suffix`: from token 40 - 16 + 1 = 25, page 6) is materialized.
    std::vector<std::int32_t> tokens = r1.tokens;
    const std::vector<std::int32_t> tail = MakeTokens(/*count=*/8, /*start=*/901);
    tokens.insert(tokens.end(), tail.begin(), tail.end());
    Submit(MakeSpecWithTokens("r2", tokens));
    SendBootstrapped("r2");
    const ExecutionPlan plan = PlanOnce();
    const ForwardBatch* op = FindForwardBatch(plan);
    ASSERT_NE(op, nullptr);
    ASSERT_EQ(op->request_ids, std::vector<std::string>{"r2"});
    EXPECT_EQ(op->extend_prefix_lens.at(0), 16);
    EXPECT_EQ(op->extend_replay_lens.at(0), kReplayWindow);
    EXPECT_EQ(op->input_lengths.at(0), kReplayWindow + 8);
    EXPECT_EQ(op->input_ids, Slice(tokens, 16, 40));
    // The replayable groups materialize only their trailing retention windows
    // (matching the tail the decode peer lands below).
    ExpectHolesThenPages(op->BlockTables().at("swa").at(0), /*first_page=*/25 / 4, /*min_pages=*/40 / 4, "swa");
    ExpectHolesThenPages(op->BlockTables().at("tail").at(0), /*first_page=*/39 / 2, /*min_pages=*/40 / 2, "tail");
}

class BoundedReplayDecodeRoleSuite : public BoundedReplayPrefillRoleSuite {
protected:
    Role RoleUnderTest() const override { return Role::kD; }
};

TEST_F(BoundedReplayDecodeRoleSuite, RemoteAdmissionLandsTheRetainedTailAndReplaysNothing) {
    const RequestSpec spec = MakeRequestSpec("r1", /*num_pages=*/5);  // 40 tokens
    Submit(spec);
    SendBootstrapped("r1");
    const ExecutionPlan plan = PlanOnce();
    const ForwardBatch* admission = FindRemoteAdmission(plan);
    ASSERT_NE(admission, nullptr);
    EXPECT_EQ(admission->extend_prefix_lens, std::vector<std::int32_t>{0});
    EXPECT_EQ(admission->extend_replay_lens, std::vector<std::int32_t>{0});
    EXPECT_EQ(admission->input_lengths, std::vector<std::int32_t>{40});
    // The closed group lands the whole prompt; the replayable groups land
    // exactly the tail their retention keeps (swa window 16 -> from token 25,
    // page 6; tail window 2 -> from token 39, page 19), as any sliding group.
    const auto full_row = admission->BlockTables().at("full").at(0);
    ASSERT_GE(full_row.size(), 5u);
    for (std::size_t slot = 0; slot < 5; ++slot) {
        EXPECT_GT(full_row[slot], 0) << "full slot " << slot;
    }
    ExpectHolesThenPages(admission->BlockTables().at("swa").at(0), /*first_page=*/25 / 4, /*min_pages=*/40 / 4, "swa");
    ExpectHolesThenPages(admission->BlockTables().at("tail").at(0), /*first_page=*/39 / 2, /*min_pages=*/40 / 2,
                         "tail");
    EXPECT_EQ(FindForwardBatch(plan)->request_ids.size(), 0u) << "the peer prefills; nothing runs locally";
}

}  // namespace tokenspeed::test
