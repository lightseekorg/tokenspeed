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

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "scheduler/scheduler.h"
#include "scheduler/execution_plan.h"
#include "scheduler/execution_event.h"
#include "cache/tier/transfer.h"
#include "scheduler/operations/inc.h"
#include "scheduler/types.h"

#include "unit_test_helper.h"

namespace tokenspeed {

// Reaches the coordinator and the pool behind a scheduler (its friend), so a
// test can hold a cache entry's block as a store ticket or another holder
// would (pinned: neither evictable nor cleared by a compaction), or read a
// block's page id; and records an admission's pages on a plan as the plan
// build does.
struct SchedulerTestAccess {
    static void BackdateSubmission(Scheduler& scheduler, const std::string& id, std::int32_t seconds) {
        scheduler.findRequest(id)->submitted_at_ -= std::chrono::seconds(seconds);
    }
    static CacheCoordinator& Coordinator(Scheduler& scheduler) { return scheduler.coordinator_; }
    static const CacheCoordinator& Coordinator(const Scheduler& scheduler) { return scheduler.coordinator_; }
    static const TierTransferManager& TierTransfers(const Scheduler& scheduler) { return scheduler.tier_transfers_; }
    static StorageTransferManager& Storage(Scheduler& scheduler) { return *scheduler.storage_transfers_; }
    static const BlockPool& Pool(const Scheduler& scheduler) { return scheduler.block_pool_; }
    static BlockPool& Pool(Scheduler& scheduler) { return scheduler.block_pool_; }
    // A metadata-only fill still needs the same token descriptors as a real
    // publication before the coordinator notifies the event sink.
    static void RegisterKvEventPages(Scheduler& scheduler, Request& request, std::span<const std::string> hashes,
                                     std::int32_t first_page) {
        scheduler.kv_events_.RegisterPrefixPages(request, hashes, first_page, static_cast<std::int32_t>(hashes.size()));
    }
    static void RecordAdmittedPages(Scheduler& scheduler, ExecutionPlan& plan, const AdmissionResult& result) {
        PendingHostCopies host_copies{
            scheduler.coordinator_.Store().HasHostPrimaryGroups() ? scheduler.cache_group_ids_.size() : 0};
        scheduler.recordAdmittedPages(plan, host_copies, std::span<const BlockTable>{}, result);
        host_copies.Flush(plan, scheduler.cache_group_ids_);
    }
    static const std::vector<BlockTable>& RequestBlockTables(Scheduler& scheduler, const std::string& request_id) {
        return scheduler.findRequest(request_id)->BlockTablesRef();
    }
    static std::uint64_t DecodeAdmissions(const Scheduler& scheduler) { return scheduler.decode_admissions_; }
    static std::int32_t ResultsInFlight(Scheduler& scheduler, const std::string& request_id) {
        const Request* request = scheduler.findRequest(request_id);
        return request == nullptr ? 0 : request->ResultsInFlight();
    }
    // Whether the request's prompt prefix hashes have been computed.
    static bool PromptHashed(Scheduler& scheduler, const std::string& request_id) {
        return scheduler.findRequest(request_id)->prompt_prefix_hashes_.has_value();
    }
    // A capacity retraction of a quiescent resident past its victim probe
    // (Scheduler::retractVictim), aborting it as its callers do when the image
    // is refused, built into `plan`. Returns the refusal, if any.
    static std::optional<ImageShortfall> RetractVictim(Scheduler& scheduler, const std::string& request_id,
                                                       ExecutionPlan& plan, PendingHostCopies& host_copies) {
        Request* victim = scheduler.findRequest(request_id);
        Scheduler::PlanBuild build{plan, host_copies,
                                   Scheduler::PlanOptions{.allow_prefill = true, .apply_prefill_watermark = false}};
        std::vector<WriteBackOperation> write_back_operations;
        const std::optional<ImageShortfall> shortfall =
            scheduler.retractVictim(*victim, build, write_back_operations, StoreSourceGuard::kStreamOrdered);
        if (shortfall) {
            scheduler.onImageDoesNotFit(*victim, *shortfall, build);
        }
        return shortfall;
    }
    static std::optional<ImageShortfall> RetractVictim(Scheduler& scheduler, const std::string& request_id,
                                                       ExecutionPlan& plan) {
        PendingHostCopies host_copies{
            scheduler.coordinator_.Store().HasHostPrimaryGroups() ? scheduler.cache_group_ids_.size() : 0};
        const std::optional<ImageShortfall> shortfall = RetractVictim(scheduler, request_id, plan, host_copies);
        host_copies.Flush(plan, scheduler.cache_group_ids_);
        return shortfall;
    }
};

}  // namespace tokenspeed

namespace tokenspeed::test {

// Retraction capacity for a test config that does not exercise image-fit
// refusals: a snapshot pool as large as the Device pool and one blob slot per
// request slot on the retracting roles, so any resident request can be
// imaged; none on the P role, which never retracts. Suites that test a
// refusal size the pool themselves instead of calling this.
inline void SetTestSnapshotPool(SchedulerConfig& cfg) {
    if (cfg.role == Role::kP) {
        cfg.snapshot_allocator.total_pages = 1;
        cfg.max_retracted_requests = 0;
        return;
    }
    cfg.snapshot_allocator.total_pages = cfg.device_allocator.total_pages;
    cfg.max_retracted_requests = std::max(cfg.max_batch_size, 1);
}

class SchedulerTestSuite : public ::testing::Test {
protected:
    // Subclasses can override this to customize the config.
    virtual SchedulerConfig MakeConfig() {
        SchedulerConfig cfg{};
        cfg.prefix_granularity = 2;
        cfg.device_allocator.total_pages = 32;
        cfg.host_allocator.total_pages = 32;
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        cfg.max_scheduled_tokens = 64;
        cfg.max_batch_size = 8;
        cfg.max_resident_requests = cfg.max_batch_size;
        cfg.enable_l3_storage = false;
        cfg.cache_groups.push_back(CacheGroupConfig{
            .group_id = "full_attention",
            .block_granularity = cfg.prefix_granularity,
            .total_pages = cfg.device_allocator.total_pages,
            .attn_kind = AttnKind::kFull,
        });
        SetTestSnapshotPool(cfg);
        return cfg;
    }

    void SetUp() override {
        config_ = WithHostPackingFromDevice(MakeConfig());
        scheduler_ = std::make_unique<Scheduler>(config_);
    }

    const SchedulerConfig& Config() const { return config_; }
    std::int32_t PrefixGranularity() const { return config_.prefix_granularity; }
    RequestSpec MakeRequestSpec(const std::string& id, std::int32_t num_pages, std::int32_t start = 1) {
        auto tokens = MakeAlignedTokens(num_pages, PrefixGranularity(), start);
        return RequestSpec{
            .request_id = id,
            .tokens = tokens,
        };
    }

    void Submit(const RequestSpec& spec) { scheduler_->SubmitRequests({spec}); }

    void Submit(const std::vector<RequestSpec>& specs) { scheduler_->SubmitRequests(specs); }

    ExecutionPlan PlanOnce() {
        return scheduler_->NextExecutionPlan(
            Scheduler::PlanOptions{.allow_prefill = true, .apply_prefill_watermark = false});
    }

    static std::vector<CacheOperation> ExtractCacheOps(const ExecutionPlan& plan) {
        std::vector<CacheOperation> result;
        for (const auto& op : plan.Operations()) {
            if (auto* cache_op = std::get_if<CacheOperation>(&op)) {
                result.push_back(*cache_op);
            }
        }
        return result;
    }

    template <typename Kind>
    static std::vector<CacheOperation> FilterByKind(const std::vector<CacheOperation>& ops) {
        std::vector<CacheOperation> result;
        for (const auto& op : ops) {
            if (std::holds_alternative<Kind>(op)) {
                result.push_back(op);
            }
        }
        return result;
    }

    template <typename Kind>
    static std::vector<CacheOperation> ExtractCacheOpsOfKind(const ExecutionPlan& plan) {
        return FilterByKind<Kind>(ExtractCacheOps(plan));
    }

    void SendWriteBackDone(std::uint32_t op_id) {
        ExecutionEvent event;
        event.With(cache::WriteBackDone{
            .op_id = op_id,
        });
        scheduler_->Advance(std::move(event));
    }

    void AckWriteBacks(const ExecutionPlan& plan) {
        for (const CacheOperation& op : ExtractCacheOpsOfKind<WriteBackBatch>(plan)) {
            for (std::uint32_t id : std::get<WriteBackBatch>(op).op_ids) {
                SendWriteBackDone(id);
            }
        }
    }

    void SendLoadBackDone(std::uint32_t op_id) {
        ExecutionEvent event;
        event.With(cache::LoadBackDone{.op_id = op_id});
        scheduler_->Advance(std::move(event));
    }

    // Send ExtendResult to the scheduler: the forward landed. `tokens` are
    // the new tokens it produced -- empty for an intermediate prefill chunk,
    // which produces only KV.
    void SendForwardDone(const std::string& request_id, const std::vector<std::int32_t>& tokens = {}) {
        ExecutionEvent event;
        event.With(forward::ExtendResult{
            .request_id = request_id,
            .tokens = tokens,
        });
        scheduler_->Advance(std::move(event));
    }

    // Cleanup for probes that cancel work after inspecting its plan. The
    // queued forwards still land even when the request has been cancelled.
    void DrainForwardResults(const std::string& request_id) {
        while (SchedulerTestAccess::ResultsInFlight(*scheduler_, request_id) > 0) {
            SendForwardDone(request_id);
        }
    }

    // Send Finish (generation complete) to the scheduler. Finish-created
    // transfer tickets retain writeback sources after the request reaches Finished.
    void SendFinish(const std::string& request_id) {
        ExecutionEvent event;
        event.With(forward::Finish{
            .request_id = request_id,
        });
        scheduler_->Advance(std::move(event));
    }

    void SendAbortEvent(const std::string& request_id) {
        ExecutionEvent event;
        event.With(forward::Abort{.request_id = request_id});
        scheduler_->Advance(std::move(event));
    }

    // The PD transport's report that a failed or cancelled transfer stopped:
    // a request an abort or a failure parked in PdTransferring returns its
    // pages. Ignored for any other request.
    void SendTransferStopped(const std::string& request_id) {
        ExecutionEvent event;
        event.With(pd::TransferStoppedEvent{request_id});
        scheduler_->Advance(std::move(event));
    }

    void SendSnapshotDone(std::uint32_t op_id) {
        ExecutionEvent event;
        event.With(cache::SnapshotDone{.op_id = op_id});
        scheduler_->Advance(std::move(event));
    }

    void SendRestoreDone(std::uint32_t op_id) {
        ExecutionEvent event;
        event.With(cache::RestoreDone{.op_id = op_id});
        scheduler_->Advance(std::move(event));
    }

    // Acknowledges both legs of every retraction image the plan stores: the
    // L2 write-backs and the snapshot stores.
    void AckImageStores(const ExecutionPlan& plan) {
        AckWriteBacks(plan);
        for (const CacheOperation& op : ExtractCacheOpsOfKind<SnapshotStoreBatch>(plan)) {
            for (std::uint32_t id : std::get<SnapshotStoreBatch>(op).op_ids) {
                SendSnapshotDone(id);
            }
        }
    }

    void AckRestores(const ExecutionPlan& plan) {
        for (const CacheOperation& op : ExtractCacheOpsOfKind<SnapshotRestoreBatch>(plan)) {
            for (std::uint32_t id : std::get<SnapshotRestoreBatch>(op).op_ids) {
                SendRestoreDone(id);
            }
        }
    }

    SchedulerConfig config_{};
    std::unique_ptr<Scheduler> scheduler_;
};

inline const SnapshotStoreBatch* FindSnapshotStore(const ExecutionPlan& plan) {
    for (const auto& op : plan.Operations()) {
        if (const auto* cache_op = std::get_if<CacheOperation>(&op)) {
            if (const auto* store = std::get_if<SnapshotStoreBatch>(cache_op)) {
                return store;
            }
        }
    }
    return nullptr;
}

inline const SnapshotRestoreBatch* FindRestore(const ExecutionPlan& plan) {
    for (const auto& op : plan.Operations()) {
        if (const auto* cache_op = std::get_if<CacheOperation>(&op)) {
            if (const auto* restore = std::get_if<SnapshotRestoreBatch>(cache_op)) {
                return restore;
            }
        }
    }
    return nullptr;
}

// Returns the first ForwardBatch in `plan`, or nullptr if none.
inline const ForwardBatch* FindForwardBatch(const ExecutionPlan& plan) {
    for (const auto& op : plan.Operations()) {
        if (const auto* batch = std::get_if<ForwardBatch>(&op)) return batch;
    }
    return nullptr;
}

// D-side remote admissions ride the plan's own stream, beside the batch.
inline const ForwardBatch* FindRemoteAdmission(const ExecutionPlan& plan) {
    return plan.remote_prefill ? &*plan.remote_prefill : nullptr;
}

// Whether the prefills whose chunk reaches their prompt's end form a prefix of
// `batch`'s prefill rows, as the runtime's output layout requires
// (ForwardOutputLayout.from_prefill, docs/design/unified_path.md).
inline bool CompletingPrefillsFormAPrefix(const ForwardBatch& batch) {
    bool incomplete_seen = false;
    for (std::size_t i = 0; i < batch.NumExtends(); ++i) {
        const bool completes = batch.extend_prefix_lens[i] + batch.input_lengths[i] == batch.prefill_lengths[i];
        if (completes && incomplete_seen) {
            return false;
        }
        incomplete_seen = incomplete_seen || !completes;
    }
    return true;
}

// Inserts every real (>0) page id found in `rows` into `seen`, expecting each
// id to be new — i.e. not repeated within `rows` and disjoint from any id
// already in `seen` (callers can chain groups through one set to assert
// cross-group disjointness, or use a fresh set per group).
//
// Arguments:
//   rows: block-table rows to scan (one vector<int32> per request row).
//   seen: accumulator of page ids; grows with the ids found here.
//   context: label prepended to failure messages (e.g. the group id).
// Returns the number of real (>0) entries visited, so callers can check
// `seen.size()` growth against it.
inline std::size_t CollectDisjointRealPages(const std::vector<std::vector<std::int32_t>>& rows,
                                            std::set<std::int32_t>& seen, const std::string& context) {
    std::size_t real_entries = 0;
    for (const auto& row : rows) {
        for (std::int32_t id : row) {
            if (id > 0) {
                ++real_entries;
                EXPECT_TRUE(seen.insert(id).second) << context << ": page " << id << " handed out more than once";
            }
        }
    }
    return real_entries;
}

// Kimi-K3-shaped KV-cache fixture: one full-attention (history) group
// plus three linear-attention (state) groups drawing from one global pool.
// Shared by test_kv_cache_lifecycle.cpp and test_cache_scenarios.cpp.
class KimiFourGroupSuite : public SchedulerTestSuite {
protected:
    static const std::array<std::string, 4>& GroupIds() {
        static const std::array<std::string, 4> ids{"full_attention", "linear_attention_0", "linear_attention_1",
                                                    "linear_attention_2"};
        return ids;
    }

    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg{};
        cfg.prefix_granularity = 2;
        cfg.device_allocator.total_pages = 33;
        cfg.host_allocator.total_pages = 0;
        cfg.max_scheduled_tokens = 64;
        cfg.max_batch_size = 8;
        cfg.max_resident_requests = cfg.max_batch_size;
        cfg.enable_l3_storage = false;
        cfg.disable_l2_cache = true;
        cfg.disable_prefix_cache = false;

        for (std::size_t i = 0; i < GroupIds().size(); ++i) {
            CacheGroupConfig group;
            group.group_id = GroupIds()[i];
            group.attn_kind = i == 0 ? AttnKind::kFull : AttnKind::kState;
            group.block_granularity = i == 0 ? cfg.prefix_granularity : 0;
            group.total_pages = cfg.device_allocator.total_pages;
            cfg.cache_groups.push_back(std::move(group));
        }
        SetTestSnapshotPool(cfg);
        return cfg;
    }

    void AbortRequest(const std::string& id) { SendAbortEvent(id); }
};

}  // namespace tokenspeed::test
