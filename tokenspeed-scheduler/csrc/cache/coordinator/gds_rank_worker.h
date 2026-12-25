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

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

#include "cache/coordinator/eviction_policy.h"
#include "cache/coordinator/gds_rank_types.h"
#include "cache/prefix/prefix_mutation.h"

namespace tokenspeed {

struct GdsRankConfig {
    std::int32_t prefix_granularity{1};
    std::size_t num_groups{0};
    std::int32_t num_state_groups{0};
    std::vector<bool> group_is_state;
    std::vector<bool> group_is_prefix_closed;
    std::vector<bool> group_is_sliding;
    std::vector<bool> group_is_replayable;
    std::vector<std::int32_t> group_sliding_window;
    std::vector<std::int32_t> group_sink_blocks;
    std::vector<std::int32_t> group_blocks_per_boundary;
    std::vector<std::int32_t> group_block_granularity;
    std::vector<std::int64_t> device_group_weights;
    std::int64_t device_scale{1};
    std::vector<std::int64_t> host_group_weights;
    std::int64_t host_scale{1};
    std::vector<std::int32_t> host_group_packing;
    bool has_host_tier{false};
    bool has_disk_tier{false};
    bool write_back_evictions{false};
    PrefillCost prefill_cost{1.0, 0.0};
    double host_cost_divisor{1024.0};
    double disk_cost_divisor{64.0};
    std::vector<double> disk_block_costs;
};

// Background async GDS ranker owning a compact mirror of boundary/checkpoint/block state.
// Never dereferences live CacheStore/BlockPool/PrefixCacheIndex memory.
// Guarantees 100% deterministic TP8 snapshots by tagging every batch with a monotonic
// commit_epoch and serving exact target_epoch snapshots.
class GdsRankWorker final : public PrefixMutationSink {
public:
    explicit GdsRankWorker(GdsRankConfig config);
    ~GdsRankWorker();
    GdsRankWorker(const GdsRankWorker&) = delete;
    GdsRankWorker& operator=(const GdsRankWorker&) = delete;

    // Must be called on the main scheduler thread before CacheStore tears down groups/trees.
    void Shutdown() noexcept;

    void Emit(PrefixMutationEvent event) noexcept override { PushEvent(std::move(event)); }

    // Main-thread O(1) mutation ingestion without taking the queue lock. Ignored after Shutdown().
    void PushEvent(PrefixMutationEvent event) noexcept {
        if (!accepting_) return;
        pending_events_.push_back(std::move(event));
    }

    bool HasPendingEvents() const noexcept { return !pending_events_.empty(); }

    // Scheduler planning round lifecycle (deterministic TP8 1-round pipeline):
    // BeginRound() pins the target epoch to the batch already submitted at the end of the
    // previous round (so NPU forward execution overlaps background ranking).
    // EndRound(flush_on_end) submits accumulated mutations asynchronously when flush_on_end is
    // true and a structural cache mutation (or periodic refresh stride) occurred.
    void BeginRound() noexcept;
    void EndRound(bool flush_on_end) noexcept;

    // Submits pending events asynchronously and returns their assigned commit_epoch.
    std::uint64_t FlushAsync() noexcept;

    // Submits any pending events and waits until that exact epoch's snapshot is ready.
    std::shared_ptr<const GdsRankSnapshot> SyncAndSnapshot();

    // Returns the deterministic snapshot for the current context:
    // - Inside a Scheduler planning round: returns SnapshotAt(round_target_epoch_) with 0 wait
    //   whenever background ranking finished during the previous NPU forward pass.
    // - Outside a Scheduler planning round (e.g., direct CacheCoordinator unit tests):
    //   flushes pending events and returns the up-to-date snapshot.
    std::shared_ptr<const GdsRankSnapshot> CurrentSnapshot();

    // Non-blocking read of the most recently completed background snapshot.
    // Never flushes pending events and never waits for the worker thread; used for
    // telemetry/metrics export so periodic stat scrapes do not stall the event loop.
    std::shared_ptr<const GdsRankSnapshot> LatestSnapshot() const;

    // Deterministic wait for an exact epoch from the snapshot ring buffer.
    std::shared_ptr<const GdsRankSnapshot> SnapshotAt(std::uint64_t target_epoch);

    // Test-only reference oracle: synchronizes the worker to a quiescent epoch and builds a
    // full-tree snapshot directly from MirrorState to verify equivalence with the unified
    // production O(N_mem) snapshot path.
    std::shared_ptr<const GdsRankSnapshot> SnapshotFullTreeForTest();

    const GdsRankConfig& Config() const noexcept { return config_; }

private:
    struct PendingBatch {
        std::uint64_t epoch{0};
        std::vector<PrefixMutationEvent> events;
    };

    struct MirrorState;

    void workerLoop();
    void applyBatch(const PendingBatch& batch);
    std::shared_ptr<const GdsRankSnapshot> buildSnapshot(std::uint64_t epoch, bool force_full_tree = false) const;

    GdsRankConfig config_;
    bool accepting_{true};

    // Main-thread-only event staging and round state (no queue lock on Emit/PushEvent).
    std::vector<PrefixMutationEvent> pending_events_;
    std::uint64_t submitted_epoch_{0};
    std::optional<std::uint64_t> round_target_epoch_;
    std::size_t round_depth_{0};

    // Shared between main thread and worker thread.
    mutable std::mutex mutex_;
    std::condition_variable worker_cv_;
    std::condition_variable ready_cv_;
    std::deque<PendingBatch> queue_;
    bool stop_{false};
    std::uint64_t completed_epoch_{0};
    std::optional<std::uint64_t> pinned_epoch_;
    std::optional<std::uint64_t> waiting_epoch_;
    std::shared_ptr<const GdsRankSnapshot> empty_snapshot_;
    std::shared_ptr<const GdsRankSnapshot> latest_snapshot_;
    static constexpr std::size_t kRingSize = 32;
    std::deque<std::shared_ptr<const GdsRankSnapshot>> snapshot_ring_;

    std::unique_ptr<MirrorState> mirror_;
    std::thread worker_;
};

}  // namespace tokenspeed
