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
#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "cache/coordinator/cache_coordinator.h"
#include "cache/core/block_pool.h"
#include "cache/prefix/flat_pointer_index.h"
#include "cache/tier/transfer_manager.h"
#include "cache/tier/disk_manager.h"
#include "cache/tier/peer_exports.h"
#include "cache/tier/peer_host_landings.h"
#include "cache/tier/shared_l2_proxy.h"
#include "cache/tier/storage_manager.h"
#include "fsm/forward_events.h"
#include "fsm/pd_events.h"
#include "fsm/peer_events.h"
#include "resource/allocator/req_pool_allocator.h"
#include "scheduler/checkpoint_lineage.h"
#include "scheduler/cache_event_sink.h"
#include "scheduler/execution_event.h"
#include "scheduler/execution_plan.h"
#include "scheduler/kv_cache_events.h"
#include "scheduler/lone_request_recovery.h"
#include "scheduler/operations/cache.h"
#include "scheduler/prefill_policy.h"
#include "scheduler/request.h"
#include "scheduler/types.h"
#include "utils.h"

namespace tokenspeed {

class StagedCacheProgress;

// The first admission's prefix hit by tier, per admitted request.
// device_hit + host_hit is the hit: host_hit is the KV the Host loads (the
// hit less the Device's prefix -- its full pages, and its KV tail when the
// Device holds the tail), host_gain is what the Host adds over the Device-only
// hit (PrefixProbe::device_only_hit_tokens). unresumable_kv is the KV cached
// beyond the hit (the junction).
struct PrefixHitStats {
    std::uint64_t prompt_tokens{0};
    std::uint64_t device_hit_tokens{0};
    std::uint64_t peer_hit_tokens{0};
    std::uint64_t host_hit_tokens{0};
    std::uint64_t host_gain_tokens{0};
    std::uint64_t unresumable_kv_tokens{0};
};

// Host L2 counters, and the Device evictions they are read against:
// cumulative since start and never reset. Accounting only: no scheduling
// decision reads them. The runtime exports the prefix hits and L3 query
// tokens (`PrefixHitView`); the rest stay for tests and inspection.
struct HostCacheStats {
    PrefixHitStats prefix_hits;
    // Cumulative token spans of successful storage keys, counted per cache group.
    std::uint64_t storage_query_hit_tokens{0};
    TierTransferManager::WriteBackStats publication_stores;
    TierTransferManager::WriteBackStats finish_stores;
    TierTransferManager::WriteBackStats retraction_stores;
    TierTransferManager::WriteBackStats eviction_stores;
    TierTransferManager::LoadBackStats prefix_loads;
    TierTransferManager::LoadBackStats restore_loads;
    CacheEvictor::HostEvictionStats host_evictions;
    std::uint64_t store_candidates_dropped_by_flush{0};
    // What admissions and restores evicted under write-back and dropped at
    // once, no probe being able to resume from it on the Host (dead entries,
    // never written back).
    std::uint64_t dead_entries_not_written_back{0};
    // What they evicted under write-back and dropped as demoted entries
    // (SchedulerConfig::demote_superseded_state_checkpoints), never written
    // back; counted under the eviction's cause.
    std::uint64_t demoted_entries_not_written_back{0};
    CacheEvictor::DeviceEvictionStats device_evictions;
    GdsEvictionStats gds_evictions;
    // LoneRequestAdmission::Compactions and CompactionMoves: lone-request
    // compactions (docs/design/scheduler.md §1.4) and the blocks they moved,
    // copied or re-placed.
    std::uint64_t lone_compactions{0};
    std::uint64_t lone_compaction_moves{0};
    // AdmissionHistory::CheckpointResumeGaps, the gaps an admission resumed
    // a State checkpoint after, on either tier.
    std::vector<std::uint64_t> checkpoint_resume_gaps;
};

class Scheduler {
public:
    explicit Scheduler(const SchedulerConfig& config);
    Scheduler(SchedulerConfig config, std::unique_ptr<PrefillPolicy> prefill_policy);
    // Detaches the KV event sink first: members destroyed after the KV event
    // index (in-flight transfers, pending Host stores) still release holds.
    ~Scheduler();

    // The stall diagnostic (docs/design/scheduler.md §2): consecutive plans
    // built empty with nothing in flight before the first warning, which
    // repeats at every doubling of the streak (so a stall that never ends
    // still logs only a few dozen lines), and the plan at which a lone
    // request behind such a stall is aborted on the fused role (§1.4): two
    // doublings after the first warning, so the warning precedes the abort
    // in every log.
    static constexpr std::int64_t kStalledRoundsBeforeWarning{1024};
    static constexpr std::int64_t kNoProgressAbortPlans{4096};

    void SubmitRequests(const std::vector<RequestSpec>& request_specs);
    // Install before submission. The scheduler keeps the sink alive through
    // destruction of every request and in-flight slot owner.
    void SetCacheEventSink(std::shared_ptr<CacheEventSink> sink);

    // What one plan call may do, decided by the control plane's prefill-delay
    // vote (docs/design/prefill-delay.md).
    struct PlanOptions {
        // The fused role may schedule prefill work this round: resident
        // chunks and fresh prompts. False holds all of it for a later round;
        // decode work is unaffected. The P role (prompt-only) and the D role
        // (whose prompts are the peer's work) ignore it.
        bool allow_prefill;
        // Delay enabled: check the watermark before each new admission,
        // including after a resident chunk. Resident chunks ignore pressure.
        // False preserves ordinary admission when delay is disabled.
        bool apply_prefill_watermark;
        // A supplemental vote bounds the entire uncached suffix at admission.
        // Ordinary plans have no additional limit.
        std::int32_t max_early_tokens{0};
    };
    ExecutionPlan NextExecutionPlan(PlanOptions options);
    // Take the writes that can run immediately after feedback. The next
    // plan includes any early writes the runtime has not taken.
    std::vector<SharedL2WriteOperation> TakeEarlySharedL2Writes();

    // Advance L3, Disk, and Peer Host-tier prefetching without planning a
    // device forward batch or device cache operations (used while an async
    // overlap forward queue is at capacity). Shares the exact unbounded
    // L3 -> Disk -> Peer stage with NextExecutionPlan().
    ExecutionPlan PreparePrefetch();

    // What the control plane's prefill-delay vote reads from every
    // attention-DP rank before deciding a plan. Read-only.
    struct PrefillGateProbe {
        // A resident chunk regardless of pressure, or a new prompt at or
        // below the watermark. Actual admission still checks cache demands.
        bool wants_prefill;
        // Decode work this rank's round would otherwise run: a first decode
        // or a decoding request. A rank with none has nothing to protect
        // from a prefill round, so the vote does not count it as a blocker.
        bool has_decode_work;
    };
    PrefillGateProbe ProbePrefillGate() const;
    // The first vote uses the last prefix estimate. Recheck residency just
    // before using the vote, while planning still owns the scheduler lock.
    std::uint64_t SoleLocalPrefill(std::int32_t max_suffix_tokens, bool recheck) const;
    // Nonzero local lease identity only while the sole request has a usable
    // Host landing. Its expected suffix bounds who may request an early window.
    std::uint64_t SolePeerPrefill(std::int32_t max_suffix_tokens) const;

    // Above this pressure hold new prompts back when delay is enabled.
    // Resident chunks must be able to consume their own reservations.
    static constexpr float kPrefillWatermark = 0.9F;

    // Collect admission lookups before planning. This supersedes provisional
    // lookups, including those still waiting for a reply. Full Device hits
    // can proceed without a pool lookup.
    std::vector<SharedL2Lookup> StartSharedL2Lookups();
    // During a forward, estimate waiting work and protect hits. A provisional
    // reply alone cannot admit a prompt.
    std::vector<SharedL2Lookup> StartProvisionalSharedL2Lookups();
    // Answers match by request ID. Pass only current replies here. The runtime
    // must discard superseded replies and release their tickets when they arrive.
    // Mirrors the pool's answers into the proxy Host tier, each for the
    // request it names; returns the proxy blocks created, each with the pool
    // page a load-back from it reads. An answer the scheduler cannot take --
    // one whose request has no lookup that waits for it, that lies outside
    // its prompt, or that does not name, under a ticket, a bucket and a page
    // for each key of the rank's cache groups and a tail inside a page --
    // throws std::invalid_argument, and the runtime stops serving: nothing of
    // that answer is kept, and the answers after it are not applied.
    std::vector<SharedL2ProxyBlock> ApplySharedL2Answers(const std::vector<SharedL2Answer>& answers);

    void Advance(const ExecutionEvent& event);
    KvEventBatch DrainKvEventBatch();
    std::vector<KvCacheEvent> DrainKvEvents();
    // Testing/control-plane operation. A successful return means the complete
    // Device L1 prefix cache was removed; Host L2 is never touched.
    bool ClearL1Cache();
    // Same Device L1 readiness checks as ClearL1Cache, with no mutation.
    bool CanClearL1Cache() const;
    // Public flush operation. A successful return means both Device L1 and
    // Host L2 prefix indexes were removed.
    bool ClearCache();
    // Explicit cancellation of best-effort PUTs. Runtime cancellation is
    // carried by the next plan; source pins still require retired completion.
    void CancelStorageBackups();
    // After the non-storage preflight succeeds, detach request preparations
    // and backups so healthy storage work can drain without attached leases.
    void CancelStorageForClear();
    // Inspect current in-flight, pin and suspended-request checks with no
    // mutation or cancellation. Weight updates MIN-reduce preflight across
    // the replica before detaching storage or clearing any rank's cache.
    // Every flush refuses while RetractedSize() > 0: a
    // suspended request's image would otherwise resume old KV under a flushed
    // (re-weighted) engine, and its snapshot-pool leg is visible through no
    // pin.
    bool CanClearCache() const;
    // Ordinary clear may first drain actual storage references on indexed
    // Host entries. Keep main's indexed-pin checks for all other owners.
    bool CanPrepareStorageClear() const;
    // Explicit recovery. Old I/O blocks remain unavailable; new namespace
    // operations can use the remaining Host space and global I/O credits.
    bool CanClearCacheRetainingStorage() const;
    bool StorageNonStorageClearable() const;
    bool ClearCacheRetainingStorage();
    bool StorageHasRetainedOperations() const {
        return storage_transfers_ && storage_transfers_->HasRetainedOperations();
    }
    // Storage covers L3 and the Disk tier, which never run together, and
    // peer landings into Host: each writes Host blocks a clear must wait for.
    bool StoragePending() const {
        return (storage_transfers_ && storage_transfers_->HasPending()) ||
               (disk_transfers_ && disk_transfers_->HasPending()) || peerHostLandingsPending();
    }
    bool StorageCurrentPending() const {
        return (storage_transfers_ && storage_transfers_->HasCurrentPending()) ||
               (disk_transfers_ && disk_transfers_->HasCurrentPending()) || peerHostLandingsPending();
    }
    bool StorageProgressPending() const {
        return (storage_transfers_ && storage_transfers_->HasProgressPending()) ||
               (disk_transfers_ && disk_transfers_->HasProgressPending()) ||
               (peer_host_landings_ && peer_host_landings_->HasProgressPending());
    }
    std::size_t StorageBlockingQuarantined() const {
        return storage_transfers_ ? storage_transfers_->NumBlockingQuarantined() : 0;
    }
    std::size_t StorageHeldBlocks() const { return storage_transfers_ ? storage_transfers_->NumHeldBlocks() : 0; }
    std::size_t StorageQuarantined() const { return storage_transfers_ ? storage_transfers_->NumQuarantined() : 0; }
    std::size_t StorageNegativeKeys() const { return storage_transfers_ ? storage_transfers_->NumNegativeKeys() : 0; }
    StorageStats GetStorageStats() const;
    // The Disk tier's observations (docs/rfcs/0006-disk-tier.md); all zero
    // without one.
    DiskStats GetDiskStats() const;
    void DisableDisk();
    void QuarantineDiskOperation(std::uint64_t op_id);
    bool DiskHasQuarantined() const { return disk_transfers_ && disk_transfers_->HasQuarantined(); }
    bool SharedPrefixStorageEnabled() const;
    struct SharedPrefixPublication {
        std::string status;
        std::int32_t confirmed_prefix_tokens{0};
        std::uint64_t cache_epoch{0};
    };
    SharedPrefixPublication GetSharedPrefixPublication(std::span<const std::int32_t> tokens,
                                                       std::int32_t max_prefix_tokens) const;

    // Peer prefix sharing (docs/rfcs/0004-peer-prefix-sharing.md).
    //
    // A reader's lookups since the last take; mirrored ranks produce the
    // same, and the runtime sends one replica's.
    std::vector<PeerLookupRequest> TakePeerLookups() { return std::exchange(peer_lookups_, {}); }
    // A holder's answers: reads of the cache as it stands, which the runtime
    // gives between rounds (PeerExports). What a message changes reaches
    // every member as its event at the next round's head.
    PeerAnswer AnswerPeerLookup(const cache::PeerLookup& lookup, std::size_t pending_new_leases,
                                bool include_disk) const {
        if (peer_exports_ && !peer_exports_->CanAcceptLookup(lookup.lease, pending_new_leases)) {
            return PeerAnswer{.lease = lookup.lease, .kind = PeerAnswerKind::kLookup, .pages = {}};
        }
        return PeerExports::AnswerLookup(coordinator_, lookup, include_disk);
    }
    bool PeerPagesMatch(const cache::PeerLookup& lookup, std::int32_t num_tokens,
                        std::span<const PeerPage> pages) const;
    bool PeerLeaseCanPin(const PeerLeaseId& lease) const { return peer_exports_ && peer_exports_->CanPin(lease); }
    std::shared_ptr<PeerPinRelease> PeerReleaseHandle(const PeerLeaseId& id) {
        return peer_exports_ ? peer_exports_->ReleaseHandle(id) : nullptr;
    }
    bool PeerLeaseHeld(const PeerLeaseId& lease) const { return peer_exports_ && peer_exports_->Held(lease); }
    // Plans built so far: no cache entry leaves between two plans.
    std::int64_t PlanCalls() const { return plan_calls_; }
    // Pinned Host stores started but not yet carried by any plan
    // (SchedulerConfig::host_store_hold_max_plans). While true, the engine is
    // not idle: a held store names Device pages and Host blocks, and only a
    // later plan emits it, so the event loop must keep planning (a plan with
    // no forward emits every held store) and must not release memory under it.
    bool HasUnplannedWriteBacks() const { return !held_write_backs_.empty(); }
    struct PeerStats {
        std::size_t leases{0};
        std::size_t pinned_blocks{0};
        std::size_t looking_requests{0};
        std::size_t landing_requests{0};
        std::size_t frozen_targets{0};
        std::size_t frozen_blocks{0};
        std::uint64_t landed_tokens{0};
        std::uint64_t failed_landings{0};
        std::uint64_t unused_host_landings{0};
        std::uint64_t frozen_landings{0};
    };
    PeerStats GetPeerStats() const;
    bool EnableAsyncHostPeer();
    std::optional<PeerFetchOperation> ReservePeerHost(const PeerLeaseId& lease, std::int32_t num_tokens, bool& retry);
    bool ApplyPeerExport(const cache::PeerLookup& event, std::int64_t now_us);
    void ApplyPeerExport(const cache::PeerPin& event, std::int64_t now_us, const cache::PeerLookup* checkpoint);
    void ApplyPeerExport(const cache::PeerRelease& event, std::int64_t now_us);
    // v1 member tickets are independent of legacy messages and timers.
    bool PinPeerOffer(const cache::PeerLookup& checkpoint, const cache::PeerPin& pin, std::int64_t now_us);
    bool ClosePeerOffer(const PeerLeaseId& lease, std::int64_t now_us);
    void RetirePeerTarget(const PeerLeaseId& lease) {
        peer_target_holds_.erase(lease);
        peer_frozen_targets_.erase(lease);
    }
    std::vector<PeerExports::PinSample> TakePeerPinSamples() {
        return peer_exports_ ? peer_exports_->TakePinSamples() : std::vector<PeerExports::PinSample>{};
    }

    // Lifecycle counters read the current FSM state; they do not schedule work.
    std::size_t BootstrappingSize() const;
    // Requests waiting for an admission: Submitted or Prefetching once PD
    // bootstrap is done, plus the suspended ones --
    // Retracted (waiting to be restored) and Restoring (their copy back is in
    // flight) -- which hold no schedulable work until they resume.
    std::size_t WaitingSize() const;
    // Waiting prompts less their last observed cache hit, plus unscheduled local prefill tokens.
    std::int64_t PendingPrefillTokens() const;
    std::size_t DecodingSize() const;
    std::size_t PrefillSize() const;
    // Requests in the running batch: local prefill forwards, prompts whose
    // prefill is done (about to decode or to transfer, or waiting for their
    // Decode destination), and decodes. RemotePrefilling (waiting for the
    // peer's KV), waiting and retracted requests are not running.
    std::size_t RunningSize() const;
    // Physical resources include in-flight cleanup, even after its request
    // leaves the runnable FSM states. D-role decode permits include restore tickets.
    std::int32_t AllocatedRequestSlots() const { return TotalRequestSlots() - FreeRequestSlots(); }
    std::int32_t ActiveDecodeSlots() const { return decode_slots_.Size() - decode_slots_.AvailableSlots(); }
    // D-role prefill is complete but the first local decode has not acquired a permit.
    std::size_t ReadyWaitingSize() const;
    // P role, deferred decode allocation: computed prompts waiting for their
    // Decode destination (PrefillAwaitingDestination, a subset of
    // PrefillSize() and RunningSize()), and the Device parents in their block
    // tables, counted as ActiveLcmBlocks() counts them; blocks held outside the
    // tables (e.g. a pending in-forward State checkpoint) are not included.
    std::size_t AwaitingDestinationSize() const;
    std::int32_t AwaitingDestinationLcmBlocks() const;
    // Device pool parents that are empty or hold only unpinned cache entries.
    // Scans the pool and every prefix index: a leak check for tests and
    // diagnostics, not a per-step gauge.
    std::int32_t AvailableLcmBlocks() const { return coordinator_.NumAvailableLcmBlocks(); }
    std::int32_t FreeRequestSlots() const { return req_pool_allocator_.AvailableSlots(); }
    std::int32_t TotalRequestSlots() const { return req_pool_allocator_.Size(); }
    std::int32_t TotalLcmBlocks() const { return block_pool_.NumLcmBlocks(); }
    std::vector<std::int64_t> AdmissionCapacityCurve(std::int32_t token_step) const;
    // Per-step gauges, both O(1): the pool keeps its empty parents, the
    // requests' block tables count the parents they hold as they change.
    // Parents resident only as cache are
    // TotalLcmBlocks - EmptyLcmBlocks - ActiveLcmBlocks.
    std::int32_t EmptyLcmBlocks() const { return coordinator_.NumEmptyLcmBlocks(); }
    std::int32_t ActiveLcmBlocks() const;
    // Bottleneck occupancy across the shared GPU LCM pool and any L1 mapped
    // host pools, projected onto [0, TotalLcmBlocks()] for control-plane Load,
    // GetAdmission snapshots, router MinimumCacheUsage balancing, and Prometheus
    // occupancy gauges. Equal to Available/Active/EmptyLcmBlocks() without L1
    // mapped host pools.
    std::int32_t EffectiveAvailableLcmBlocks() const;
    std::int32_t EffectiveActiveLcmBlocks() const;
    std::int32_t EffectiveEmptyLcmBlocks() const;
    // RemotePrefilling only: a subset of PrefillSize(), never an extra total.
    std::size_t RemotePrefillSize() const;
    // Requests whose pages PD still pins. This resource count overlaps FSM states.
    std::size_t PdTransferSize() const;
    // P-role prompts with their final result ready, awaiting PD completion.
    // Excludes local prefill compute and aborted-transfer cleanup.
    std::size_t PrefillInflightSize() const;
    std::int32_t RequestTokenSize(const std::string& id) const;
    // Before Finish releases the request's tables, identify the in-place
    // decode State sources by cache group. Zero denotes an absent page.
    std::vector<std::int32_t> LiveDecodeStatePages(const std::string& id) const;
    // Only fused, page-less requests can finish without the normal forward/PD
    // completion fence. This is a read-only check for the head event channel.
    bool CanAbortBeforeAdmission(const std::string& id) const;
    // Maximum logical request extent that one request can reserve in an
    // otherwise reclaimable device pool. The runtime must enforce this limit
    // before submitting requests.
    std::int32_t MaxSingleRequestTokens() const { return max_single_request_tokens_; }
    // Whether a cache group defers its decode state to a request's end
    // (CacheGroupConfig::deferred_decode_state). A finish only the host saw
    // leaves that state incomplete, so the runtime ends such a request with
    // forward::Abort, which publishes nothing.
    bool DefersDecodeState() const {
        return std::ranges::any_of(config_.cache_groups,
                                   [](const CacheGroupConfig& group) { return group.deferred_decode_state; });
    }

    std::int32_t CacheGroupTotalPages(const std::string& group_id) const;
    std::int32_t CacheGroupAvailablePages(const std::string& group_id) const;

    // Test/diagnostic view of pdTransferInFlight by request id.
    bool PdTransferPinned(const std::string& request_id) const;
    std::int32_t HostPoolCachedBlocks() const { return coordinator_.Host().NumHostCachedBlocks(); }
    std::int32_t HostPoolFreeBlocks() const { return coordinator_.Host().NumFreeLcmBlocks(); }
    // Host pool parents, empty or not (0 without a Host pool).
    std::shared_ptr<HostTailPool> HostTails() const { return host_pool_.HostTails(); }
    std::int32_t HostPoolTotalBlocks() const { return host_pool_.NumLcmBlocks(); }
    std::int32_t HostPoolPinnedBlocks() const { return coordinator_.Host().NumPinnedHostCachedBlocks(); }
    HostCacheStats GetHostCacheStats() const;
    std::vector<CacheReleaseStats> GetCacheReleaseStats() const { return coordinator_.ReleaseStats(); }
    std::size_t DemoteSession(const std::string& id, bool ended) { return coordinator_.DemoteSession(id, ended); }
    std::size_t DemoteCacheGroups(const std::vector<std::string>& ids, bool ended) {
        return coordinator_.DemoteCacheGroups(ids, ended);
    }
    std::size_t DemoteSessions(const std::vector<std::string>& ids, bool ended) {
        return coordinator_.DemoteSessions(ids, ended);
    }

    // Published tail boundaries the probe can enumerate, and how many the
    // per-prior cap has dropped since start.
    std::size_t TailEntries() const { return coordinator_.NumTailEntries(); }
    std::int64_t TailCapEvictions() const { return coordinator_.TailCapEvictions(); }
    // The entries superseded checkpoint demotion demoted since start
    // (demoteSupersededCheckpoint), on either tier or on an eviction
    // write-back's way to the Host; always 0 without
    // SchedulerConfig::demote_superseded_state_checkpoints. Accounting only.
    std::uint64_t DemotedCheckpointEntries() const { return demoted_checkpoint_entries_; }
    // Empty parents of the request-private snapshot pool: every block of it
    // belongs to some retracted request's image, so a request that finished
    // or aborted while retracted must have returned its share (leak check).
    std::int32_t SnapshotPoolFreeBlocks() const { return coordinator_.NumFreeSnapshotLcmBlocks(); }
    // Requests suspended with an image: Retracted (waiting to be restored)
    // and Restoring (their copy back is in flight). A weight update must not
    // restore an image of old-weight KV under new weights, so the runtime
    // refuses to flush while this is non-zero.
    std::size_t RetractedSize() const;

    // Key geometry helpers; runtime workers receive immutable keys from
    // storage operations, never a mutable shadow of remote existence.
    std::vector<std::string> PrefixHashesForTokens(const std::vector<std::int32_t>& tokens) const;
    std::vector<CacheKey> ExpandPrefixKeys(std::span<const std::string> content_hashes) const {
        return coordinator_.Store().ExpandPrefixKeys(content_hashes);
    }

private:
    std::vector<SharedL2Lookup> collectSharedL2Lookups(bool provisional);
    friend struct SchedulerTestAccess;
    bool clearCache(bool include_host);
    bool cacheIsClearable(bool include_host) const;
    bool canPrepareStorageClear(bool allow_quarantined_disk) const;
    struct AdmissionMatch {
        PrefixProbe probe;
        std::int32_t max_cacheable_tokens{0};
        bool waits_for_eviction_store{false};
        std::string prefix_diagnostic;
        // Views of the request's immutable prompt hashes. Only an admitted
        // request copies its reused prefix into mutable execution progress.
        std::span<const std::string> candidate_prefix_hashes;
        std::span<const std::string> extension_hashes;
        std::span<const std::string> prefix_hashes;
    };

    // What the per-request admission layer reports back to the role
    // grammars. Together with the output ExecutionPlan (where
    // recordAdmittedPages records fresh pages to zero) this is ALL that layer sees of a
    // plan-building pass: batch composition lives in PlanBuild, which the
    // grammars alone hold, so nothing below them can bypass pushOperation.
    struct AdmissionFeedback {
        struct BlockedRequest {
            Request* request{nullptr};
            CacheCoordinator::AdmissionShortfall shortfall{};
        };
        // Set by the admission paths (recordAdmission, admitStep, the first
        // chunk's and a restore's) when the last admission failed for capacity (as
        // opposed to a chunk that aligned to zero tokens). The phases clear
        // it before each attempt.
        bool admission_failed{false};
        // Pool shortfall recorded for the last failed admission attempt.
        CacheCoordinator::AdmissionShortfall last_shortfall{};
        // The first candidate whose admission failed for capacity, in phase
        // order -- the request a retraction would serve. A readmission is
        // never recorded here: when it needs a victim, the two simply do not
        // fit together, and swapping them is pure thrash.
        Request* capacity_blocker{nullptr};
        CacheCoordinator::AdmissionShortfall blocker_shortfall{};
        // Every candidate whose admission failed for capacity this round, in
        // phase order (the blocker first). When the victim turns out to be
        // the blocker itself, the next of these, if any, is who its pages
        // serve first (maybeRetractForCapacity lists the rest).
        std::vector<BlockedRequest> capacity_blocked;
        // Set by a local prefill admission whose chunk the yield
        // (prefill_chunk_yield_tokens) cut shorter than the budget allowed;
        // the phases clear it before each attempt.
        bool chunk_gave_way{false};
        // Set by the restore phase when a landed image waited for capacity
        // (scheduleReadmission). Like capacity_blocked, it makes the plan
        // emit the pinned Host stores the scheduler holds (BuiltOperations).
        bool readmission_blocked{false};

        void NoteCapacityBlocked(Request* request) {
            if (capacity_blocker == nullptr) {
                capacity_blocker = request;
                blocker_shortfall = last_shortfall;
            }
            capacity_blocked.push_back(BlockedRequest{.request = request, .shortfall = last_shortfall});
        }
    };

    // What one plan-building pass emits beside the ExecutionPlan's own fields.
    struct BuiltOperations {
        std::vector<ForwardOperation> forward;
        std::vector<LoadBackOperation> load_backs;
        std::vector<SnapshotStoreOperation> snapshot_stores;
        std::vector<SnapshotRestoreOperation> snapshot_restores;
        // The request this build left blocked for capacity -- the first
        // whose admission failed for it, else the landed image the restore
        // phase tried first (rankedReadmissions) -- while no other request
        // holds pages, so no release can fund it: the one the no-progress
        // abort takes (NextExecutionPlan).
        Request* blocked_alone{nullptr};
        // Whether an admission or a restore waited for capacity in this
        // build: the plan then emits every pinned Host store the scheduler
        // holds, so the ACK that frees their pages can land
        // (NextExecutionPlan).
        bool emit_held_write_backs{false};
    };
    BuiltOperations buildForwardOperations(ExecutionPlan& plan, std::vector<Request*> candidates,
                                           std::vector<WriteBackOperation>& write_back_operations, PlanOptions options);
    // What considering a Submitted request for admission produced: the
    // first-chunk event (admitted), or no event (feedback distinguishes
    // capacity failure from waiting for a request slot).
    struct FirstChunkOutcome {
        // The D role: every State group's prompt-end checkpoint was claimed,
        // so the peer omits the state transfer (PrefillOperation::state_prefix_cached).
        bool state_prefix_cached{false};
        std::optional<fsm::SchedulePrefillFirstChunkEvent> event;
    };
    // `yield_tokens`: what a chunk that cannot finish gives up for whole
    // prompts behind it (YieldingChunkBudget). `must_complete`: admit only a
    // first chunk that completes the prompt -- a whole prompt carried in such
    // a chunk's forward; one that would not is skipped (no capacity failure),
    // and one whose in-forward checkpoint block does not fit fails for
    // capacity rather than ending at the checkpoint.
    FirstChunkOutcome schedulePrefillFirstChunk(ExecutionPlan& plan, AdmissionFeedback& feedback, Request* request,
                                                std::int32_t remaining, std::int32_t decode_input_tokens,
                                                std::int64_t kv_token_limit, std::int32_t yield_tokens,
                                                bool must_complete, std::int32_t max_early_tokens);
    std::optional<fsm::SchedulePrefillEvent> schedulePrefill(ExecutionPlan& plan, AdmissionFeedback& feedback,
                                                             Request* request, std::int32_t remaining,
                                                             std::int32_t reserve_num_tokens_in_next_schedule_event,
                                                             std::int64_t kv_token_limit, std::int32_t yield_tokens);
    std::optional<fsm::ScheduleDecodeEvent> scheduleDecode(ExecutionPlan& plan, AdmissionFeedback& feedback,
                                                           Request* request);

    LoadBackOperation startPrefixLoad(Request& request, std::vector<BlockTransfer> load_pairs);
    PrefillOperation applyEventAndBuildOperation(Request* request, fsm::SchedulePrefillFirstChunkEvent event,
                                                 std::vector<LoadBackOperation>& load_back_operations);
    PrefillOperation applyEventAndBuildOperation(Request* request, fsm::SchedulePrefillEvent event);
    DecodeOperation applyEventAndBuildOperation(Request* request, fsm::ScheduleDecodeEvent event);

    AdmissionMatch matchPrefixAtAdmission(Request* request);
    // The same probe, matching no further than max_probe_tokens.
    AdmissionMatch matchPrefixAtAdmission(Request* request, std::int32_t max_probe_tokens);
    // Records an admission's fresh pages (to zero) and copies on the plan, a
    // copy from a block an earlier copy of the plan fills reading that copy's
    // source. Asserts that each copy destination is written once and never
    // zeroed in the plan.
    void recordAdmittedPages(ExecutionPlan& plan, const AdmissionResult& result);
    // Records a coordinator admission's pages on the plan, or notes the
    // failure in `feedback`; returns the admission.
    std::optional<AdmissionResult> recordAdmission(ExecutionPlan& plan, AdmissionFeedback& feedback,
                                                   std::optional<AdmissionResult> admission);
    // Admits a scheduled request's next step against its live cache progress,
    // which the caller has advanced for the step (and commits on success).
    // The publication of a prompt end spends the copy-in
    // blocks the request holds. A retained input checkpoint is let go when
    // the step does not fit with it. An attempt the step gives up for a
    // smaller one calls this directly; the step's own admission is admitStep.
    std::optional<AdmissionResult> admitWithKvEventTracking(ExecutionPlan& plan, AdmissionFeedback& feedback,
                                                            Request& request, std::span<const GroupDemand> demands,
                                                            const RequestProgress& progress,
                                                            std::optional<CopyInPoint> copy_in_point);
    // A later chunk's or a decode's admission: admitWithKvEventTracking, then
    // a scoped retry releasing peers' optional Device input-checkpoint holds,
    // and when that fails, lone_requests_.AdmitStep.
    std::optional<AdmissionResult> admitStep(ExecutionPlan& plan, AdmissionFeedback& feedback, Request& request,
                                             StagedCacheProgress& staged, std::span<const GroupDemand> demands,
                                             const RequestProgress& progress, std::optional<CopyInPoint> copy_in_point);
    // An optional State rotation (chunk-end or fused prompt-end publication):
    // tries ordinary admission and a scoped retry over peers' optional Device
    // input-checkpoint holds before the caller degrades to in-place kRelease.
    // Never invokes lone-request block-by-block eviction or compaction.
    std::optional<AdmissionResult> admitOptionalRotation(ExecutionPlan& plan, Request& request,
                                                         std::span<const GroupDemand> demands,
                                                         const RequestProgress& progress,
                                                         std::optional<CopyInPoint> copy_in_point);
    // Rare recovery paths when a State group's optional publication or prefix
    // hit does not fit a 1x-sized pool:
    // - Lone first chunk whose prefix hit needs both slot 0 and slot 1 retries
    //   as a cold start (evicting cached checkpoints so slot 1 fits).
    struct ColdFirstChunkAdmission {
        AdmissionResult admission;
        std::int32_t tokens{0};
    };
    std::optional<ColdFirstChunkAdmission> tryAdmitLoneFirstChunkWithoutPrefixHit(
        ExecutionPlan& plan, Request& request, fsm::PrefillSource source, std::vector<BlockTable>& tables,
        std::int32_t unyielded_budget, std::int32_t decode_input_tokens, std::int64_t kv_token_limit,
        std::int32_t yield_tokens, std::int32_t headroom, std::int32_t state_checkpoint);
    // - Intermediate chunk whose junction/checkpoint rotation cannot fit
    //   degrades to in-place evolution (kRelease, kChunk), skipping State
    //   publication at that boundary.
    struct InPlacePrefillAdmission {
        AdmissionResult admission;
        bool published_materialized_checkpoint{false};
    };
    std::optional<InPlacePrefillAdmission> tryAdmitPrefillWithoutStatePublication(
        ExecutionPlan& plan, AdmissionFeedback& feedback, Request& request, std::int32_t prefill_tokens,
        std::int32_t unscheduled, std::int32_t first_pos, std::int32_t reserve_num_tokens_in_next_schedule_event,
        std::optional<CopyInPoint> copy_in_point);
    // - Fused first decode whose prompt-end rotation cannot fit degrades to
    //   in-place decode (kRelease, kChunk), skipping prompt-end publication and
    //   releasing any unused prompt-end copy-in blocks.
    bool tryAdmitFirstDecodeWithoutPromptEndPublication(ExecutionPlan& plan, AdmissionFeedback& feedback,
                                                        Request& request, std::int32_t num_computed_tokens,
                                                        std::int32_t reserve_tokens);
    // Registers the descriptors of full pages [first_page, past_end_page).
    void registerKvEventPrefixPages(Request& request, std::span<const std::string> prefix_hashes,
                                    std::int32_t first_page, std::int32_t past_end_page);
    // Registers descriptors for candidate prefix pages that are already
    // resident on Host/Disk without a local descriptor (e.g., an L3 read into
    // Host after local eviction when a partial State read prevented a Host
    // admission extension), while still skipping genuinely absent cold pages.
    void registerUndescribedLowerTierKvEventPages(Request& request, std::span<const std::string> prefix_hashes);
    // The descriptors a publication mutates: its full pages from the first it
    // registers an entry under (CacheCoordinator::FirstPublishedPage) and, at
    // a tail, the partial page under its tail hash (token_ids = the rows below
    // T, parent = the last full page).
    void registerKvEventPublication(Request& request, std::span<const std::string> prefix_hashes,
                                    const CompletedPages& completed);
    // The boundaries (in tokens) of the tails an image's published slots sit
    // at, read off their descriptors at the retraction (none with the feed
    // off): the restore republishes such a slot after a drain may have
    // dropped its descriptor.
    std::vector<std::int32_t> kvEventTailsOf(const RetractionImage& image) const;
    // The descriptors a restore's ACK mutates when it republishes the image's
    // L2 slots: the whole prefix chain and the image's tails (kvEventTailsOf).
    // A drain dropped them when the victim's pages left the Device.
    void registerKvEventRestore(Request& request, std::span<const std::string> prefix_hashes,
                                std::span<const std::int32_t> tails);
    // The descriptor of `tail` past the full pages `prefix_hashes`.
    void registerKvEventTail(Request& request, std::span<const std::string> prefix_hashes, const TailPublication& tail);
    struct KvEventBoundary {
        ContentHash content_hash;
        KvEventDescriptorRef stored;
        // Position in the prefix chain (page index). Consumers resolve a
        // Stored event's parent_block_hash on receipt, so DrainKvEvents
        // orders each batch by depth rather than by mutation order.
        std::int32_t depth{0};
        // Out on each medium (KvEventMedium order).
        std::array<bool, kNumKvEventMedia> published{};
        bool needs_reconcile{false};
        KvEventBoundary* next_free{nullptr};
    };
    struct KvEventBoundaryKey {
        const ContentHash& operator()(const KvEventBoundary* boundary) const noexcept { return boundary->content_hash; }
    };
    KvEventBoundary* acquireBoundarySlot(const ContentHash& content_hash, KvEventDescriptorRef stored,
                                         std::int32_t depth);
    void releaseBoundarySlot(KvEventBoundary* boundary);
    void markKvEventBoundaryForReconcile(KvEventBoundary* boundary);
    // Finished requests whose forwards have all landed: publish the frontier
    // (state and KV tail) and release the pages. Runs after every batch of
    // events, so a request that finished quiescent settles with its Finish
    // and one whose finish overtook an overlapped decode settles with that
    // decode's result -- paused or not, plan or no plan.
    void settleFinishedRequests();
    // Queues a pinned Host store for a later plan's emission
    // (held_write_backs_), stamping the hold's age and counting its transfers.
    void holdWriteBack(WriteBackOperation store);
    void publishCompletedPages(Request& request);
    struct SharedL2WriteSources {
        std::int32_t first_store_page{0};
        CacheCoordinator::PinnedStoreSources pinned_sources{};
    };
    SharedL2WriteSources prepareSharedL2Writes(const Request& request, const fsm::CacheProgress& progress,
                                               const RequestProgress& completed) const;
    // Queue local Host or shared L2 writes before the finished request releases its blocks.
    void startL2WritesAtFinish(CacheCoordinator::PinnedStoreSources pinned_sources);
    // (group, kernel page id) of State blocks whose deferred decode state
    // (CacheGroupConfig::deferred_decode_state) the runtime has not committed.
    using StateCommitPages = std::set<std::pair<std::uint32_t, std::int32_t>>;
    // The live block (slot 1, which a decode step writes in place) of each of
    // `request`'s deferred-decode-state groups once it has decoded: its
    // accepted decode records stay in its execution slot's workspace
    // (Request::ExecutionSlot) until the runtime folds them into that block.
    // None before its first decode, nor before its first forward since its
    // admission or restore (Request::ExecutionSlotForwarded): its slot then
    // holds no record of its own.
    StateCommitPages liveDeferredStatePages(const Request& request) const;
    // Lists each of `live_state` that `victim` still holds after its
    // retraction's publication in `plan`'s state_folds, with the victim's
    // execution slot: called before the retraction releases it. A block the
    // publication swapped for another request's equal entry is left out: that
    // entry already holds the complete state.
    void planStateFolds(const Request& victim, const StateCommitPages& live_state, ExecutionPlan& plan) const;
    // Withholds from peers each of `candidates` that a publication put into
    // the Device index as `request`'s own block, until the commit of the plan
    // being built is acknowledged. A duplicate the index kept from another
    // request holds committed state and stays readable.
    void withholdUncommittedState(const Request& request, std::int32_t state_slot, const StateCommitPages& candidates);
    // Whether `page` of `group` is a published endpoint whose deferred decode
    // state the runtime has not acknowledged committing yet.
    bool peerPagesReady(std::span<const PeerPage> pages) const;
    bool awaitsStateCommit(std::uint32_t group, std::int32_t page) const;
    // The dead checkpoints SchedulerConfig::state_checkpoint_in_forward skips
    // (outside_event_handler.cpp): the pre-tail State checkpoint that makes a
    // request's prompt end dead, from the prompt and where the request
    // resumed (zero for none); whether that checkpoint exists, so a
    // publication in place at the prompt end publishes no tail and no state
    // there; and whether a finishing request publishes its frontier like a
    // chunk end.
    std::int32_t promptEndCheckpoint(const Request& request, std::int32_t resume_tokens) const;
    bool promptEndIsCoveredByCheckpoint(const Request& request, const fsm::CacheProgress& progress) const;
    bool finishCheckpointIsDead(const Request& request, const fsm::CacheProgress& progress) const;
    // SchedulerConfig::drop_short_prompt_end_checkpoints at a finish: whether
    // the request's computed frontier is the end of a prompt too short for an
    // in-forward checkpoint, inside a page, which the finish publishes like a
    // chunk end (finishCheckpointIsDead) and which supersedes no input
    // (MarkSupersededStateInput).
    bool shortPromptEndIsDropped(const Request& request) const;
    // Whether the first decode of a request that resumed at resume_tokens
    // publishes its prompt end and keeps writing past it, and the copy-in
    // point every admission of its prompt reserves for that publication
    // (operations/forward.cpp). Both read promptEndCheckpoint, so the
    // admissions reserve copy-in blocks exactly for a prompt end the first
    // decode publishes.
    bool firstDecodePublishesPromptEnd(const Request& request, std::int32_t resume_tokens) const;
    std::optional<CopyInPoint> promptEndCopyInPoint(const Request& request, std::int32_t resume_tokens) const;
    // Superseded checkpoint demotion, at a finish that published an in-forward
    // State checkpoint C past the page boundary R it resumed from, before C
    // is recorded: when R is itself a recorded in-forward checkpoint, demotes
    // the one R's publisher resumed from -- two turns back on this
    // conversation -- with the window blocks behind it that neither R nor C
    // resumes with. R stays, so a next prompt that diverges inside the last
    // turn resumes there. A shared checkpoint stays too: one another first
    // admission resumed at, or one an access dated after R's publisher
    // acquired it. A boundary no in-forward checkpoint was recorded at (a
    // junction or prompt end alone) is never demoted, though it can need a
    // window block it shares with the demoted one. The scheduler sees no
    // conversations, so another conversation's boundary only this one
    // resumed from so far is demoted like its own.
    void demoteSupersededCheckpoint(const fsm::CacheProgress& progress);
    // Records, at a finish, the in-forward State checkpoint the request
    // published past the point it resumed from.
    void recordCheckpointPublication(const fsm::CacheProgress& progress);

    std::size_t groupIndex(const std::string& group_id) const;
    Request* findRequest(const std::string& request_id);
    // A PD transfer is out against this request's pages, so nothing here may
    // retract, finish, flush or free them. Derived from the FSM, never
    // recorded: on the D role it is the peer's prefill writing the
    // destination pages (RemotePrefilling); on the P role it is the peer's
    // decode reading them, which begins with the first scheduled chunk and
    // ends only with the PD ACK -- every page-holding state before Finishing.
    // A request that ends while pinned (an abort, a failed transfer) parks
    // in PdTransferring until the transport reports the transfer stopped. A
    // fused engine never transfers.
    bool pdTransferInFlight(const Request& request) const;
    // Ends a request on an abort or a failed transfer, through PdTransferring
    // while a transfer may still touch its pages.
    void abortRequest(Request& request);

    // A waiting prompt with a peer hint asks its holder, once; one past its
    // wait gives the holder up. With Host landings, a prompt the holder
    // answered starts its landing into Host here (startPeerHostLanding).
    void preparePeer(Request& request, bool planning_forward);
    // The answered prompt's landing into Host blocks before its admission:
    // it waits in Prefetching, or is admitted from its local hit when the
    // Host cannot take the whole answered prefix.
    bool async_host_peer_{false};
    std::optional<PeerHostLandings::Started> reservePeerHost(Request& request, const fsm::PeerHit& hit,
                                                             std::optional<TailPublication>& tail);
    void startPeerHostLanding(Request& request);
    void handleEvent(const cache::PeerTick& event);
    void handleEvent(const cache::PeerLookup& event);
    void handleEvent(const cache::PeerPin& event);
    void handleEvent(const cache::PeerRelease& event);
    void handleEvent(const cache::PeerLookupAnswered& event);
    void handleEvent(const cache::PeerFetchDone& event);
    void handleEvent(const cache::PeerTargetRetired& event);
    void handleEvent(const cache::StorageTick& event);
    void handleEvent(const cache::StorageDone& event);
    void handleEvent(const cache::DiskDone& event);
    void handleEvent(const cache::StorageDetach& event);
    void prepareStorage(Request& request);
    // The Disk tier's counterpart of prepareStorage: a waiting prompt whose
    // prefix Disk extends past its local hit reads it into Host before its
    // admission (Prefetching), and holds what it read until then.
    void prepareDisk(Request& request);
    // Transition an already-completed Disk or L3 Prefetching read into
    // Submitted + storage_hold so StorageTick cannot falsely expire it.
    bool settleCompletedPrefetch(Request& request);
    // Reconcile Disk/L3 Prefetching settlement and timeout expiry after all
    // cancellations and completions in the current Advance() batch ran.
    void reconcileStoragePrefetches();
    // Unified unbounded L3 -> Disk -> Peer prefetch preparation shared by
    // NextExecutionPlan() and PreparePrefetch().
    void preparePrefetchStage(bool planning_forward);
    // Drain Host/I/O prefetch operations into `plan`. When
    // `include_background_io` is true, also schedules L3 backups and Disk
    // cleaning (NextExecutionPlan only; never on saturated rounds).
    bool collectPrefetchOperations(ExecutionPlan& plan, bool include_background_io);
    void releaseStorage(Request& request);
    void expireStorage(Request& request);
    // Whether L3 or the Disk tier issued `lease`, whose waits the storage
    // clock times; a peer landing into Host keeps the peer clock.
    bool ownsStorageLease(const StorageLease& lease) const;
    bool peerHostLandingsPending() const { return peer_host_landings_ && peer_host_landings_->NumLandings() > 0; }
    std::int32_t cacheablePrefixTokens(const Request& request) const;
    void handleEvent(const cache::SharedL2WriteDone& event);
    void handleEvent(const cache::WriteBackDone& event);
    void handleEvent(const cache::LoadBackDone& event);
    void handleEvent(const cache::SnapshotDone& event);
    void handleEvent(const cache::RestoreDone& event);
    void handleEvent(const cache::StateCommitDone& event);
    void handleEvent(const pd::BootstrappedEvent& event);
    void handleEvent(const pd::DestinationReadyEvent& event);
    void handleEvent(const pd::FailedEvent& event);
    void handleEvent(const pd::TransferStoppedEvent& event);
    void handleEvent(const pd::SucceededEvent& event);
    void handleEvent(const pd::RemotePrefillDoneEvent& event);
    void handleEvent(const forward::ExtendResult& event);
    void handleEvent(const forward::Abort& event);
    void handleEvent(const forward::Finish& event);
    void handleEvent(const forward::UpdateReserveNumTokens& event);

    // Mutable state of one plan-building pass: the output plan, the model
    // batch under construction, the transfer peer's two streams, and the
    // composition flags the role grammars consult. buildForwardOperations
    // owns one and hands it to the role's builder. The admission layer never
    // sees this struct -- it receives build.plan and an AdmissionFeedback --
    // so batch and budget accounting stay behind pushOperation.
    struct PlanBuild {
        PlanBuild(ExecutionPlan& output_plan, PlanOptions plan_options) : plan{output_plan}, options{plan_options} {}

        ExecutionPlan& plan;
        PlanOptions options;
        std::vector<ForwardOperation> operations;
        std::vector<ForwardOperation> remote_decode;
        std::vector<ForwardOperation> remote_prefill;
        std::vector<LoadBackOperation> load_backs;
        // A retraction's tail-leg store (its L2 leg joins the write-backs) and
        // a readmission's restore: cache ops riding beside the batch.
        std::vector<SnapshotStoreOperation> snapshot_stores;
        std::vector<SnapshotRestoreOperation> snapshot_restores;
        // A round schedules each request at most once, whatever states it
        // moves through while the phases run (a prompt completed by the
        // prefill phase is PrefillDone by the time the decode phase walks
        // the same candidates -- its first decode is next round's work).
        std::unordered_set<const Request*> scheduled;
        std::int32_t token_budget{0};
        std::int32_t kv_page_budget{0};
        // Budget the decode batch must leave untouched for a pending local
        // prefill that cannot advance in smaller chunks (MinPrefillChunkTokens;
        // fused mixed mode only).
        std::int32_t pending_prefill_reserve{0};
        // The requests whose prefill chunk this round runs. Unlike
        // `scheduled`, a forced retraction victim sitting the round out is
        // not among them.
        std::unordered_set<const Request*> prefilled;
        bool pushed_prefill{false};
        bool pushed_decode{false};
        bool Full(std::int32_t max_batch_size) const {
            return token_budget <= 0 || operations.size() == static_cast<std::size_t>(max_batch_size);
        }
        bool Scheduled(const Request& request) const { return scheduled.contains(&request); }
        // No prefill made progress this round: nothing new was admitted and
        // no resident prefill advanced a chunk. Decode steps do not count --
        // they release no capacity, so a round of pure decode leaves a
        // stalled prefill exactly as stuck as an empty one.
        bool NoPrefillProgress() const { return !pushed_prefill && remote_prefill.empty(); }
    };

    // Budget/flag accounting for one operation entering the model batch.
    // Work handed to the transfer peer takes neither budget nor a batch
    // slot, so it bypasses this (but still marks the request scheduled).
    template <typename Operation>
    void pushOperation(PlanBuild& build, Request& request, Operation operation) {
        build.scheduled.insert(&request);
        // The D role budgets prompt tokens only: its prefills are the peer's
        // work (they ride plan.remote_prefill and never reach here), so its
        // decode steps run against no chunk budget.
        if constexpr (std::is_same_v<Operation, PrefillOperation>) {
            build.token_budget -= operation.input_length;
            if (config_.max_kv_page_num > 0) {
                const std::int64_t end =
                    static_cast<std::int64_t>(operation.extend_prefix_len) + operation.input_length;
                build.kv_page_budget -=
                    static_cast<std::int32_t>(CeilDiv(end, std::int64_t{config_.prefix_granularity}));
            }
            build.pushed_prefill = true;
            build.prefilled.insert(&request);
        } else if (config_.role != Role::kD) {
            build.token_budget -= operation.input_length;
        }
        if constexpr (std::is_same_v<Operation, DecodeOperation>) {
            build.pushed_decode = true;
        }
        build.operations.push_back(std::move(operation));
    }

    // A resumed chunk or a new prompt's first chunk. Waiting for storage
    // returns nullopt without reporting a capacity failure. `yield_tokens`
    // and `must_complete` as for schedulePrefillFirstChunk (the yield applies
    // to a resumed chunk too).
    std::optional<PrefillOperation> schedulePrefillCandidate(PlanBuild& build, AdmissionFeedback& feedback,
                                                             Request* request, std::int32_t token_budget,
                                                             std::int32_t decode_reserve,
                                                             std::vector<LoadBackOperation>& load_backs,
                                                             std::int32_t kv_page_budget, std::int32_t yield_tokens,
                                                             bool must_complete);

    std::optional<std::int32_t> wholePromptTokens(Request& request, Request* resident_holder, bool has_state_group);

    class PrefillContext final : public PrefillSchedulingContext {
    public:
        PrefillContext(Scheduler& scheduler, AdmissionFeedback& feedback, PlanBuild& build,
                       std::span<Request* const> candidates, bool new_prompts_sealed, std::int32_t decode_reserve);
        std::span<Request* const> Candidates() const override;
        const SchedulerConfig& Config() const override;
        PrefillBudget Budget() const override;
        bool Eligible(const Request& request) const override;
        bool PrefillAllowed(const Request& request) const override;
        std::int32_t EstimateRemaining(Request& request) override;
        std::optional<std::int32_t> WholePromptTokens(Request& request, Request* resident_holder) override;
        PrefillAdmission Admit(const PrefillAllocation& allocation) override;

    private:
        bool containsCandidate(PrefillCandidate candidate) const;

        Scheduler& scheduler_;
        AdmissionFeedback& feedback_;
        PlanBuild& build_;
        const std::span<Request* const> candidates_;
        const bool new_prompts_sealed_;
        const std::int32_t decode_reserve_;
        Request* serial_holder_{nullptr};
        std::size_t serial_holder_row_{0};
        Request* blocked_resident_{nullptr};
    };

    // The readmissions this round may restore, in rank order: among the
    // retracted requests whose image has landed, victims with generated
    // output first (they resume a generation a client is reading), then
    // oldest retraction epoch. Derived from the states themselves, so a
    // request that finishes or aborts while retracted simply stops qualifying.
    static std::vector<Request*> rankedReadmissions(std::span<Request* const> candidates);
    // Allocates fresh Device pages for the whole image plus the reserve the
    // resumed state needs, issues the restore op beside the batch and moves
    // the request to Restoring. False when it does not fit (feedback says
    // whether capacity was the reason): the readmission waits and is never
    // recorded as the capacity blocker.
    bool scheduleRestore(AdmissionFeedback& feedback, PlanBuild& build, Request* request);
    // The restore phase of the D and fused grammars: tries the ranked
    // readmissions in order, a bounded number of them, until one restores
    // (one per round). Returns whether new-prompt admission is sealed this
    // round: true once any landed image waited for Device pages, so a
    // newcomer cannot take the pages it is waiting for.
    bool scheduleReadmission(AdmissionFeedback& feedback, PlanBuild& build, std::span<Request* const> candidates);

    // The capacity-retraction entry shared by the D and fused grammars:
    // fires only when no prefill progressed and admission failed. Retracts
    // victims and RETRIES the blocked admission in the same plan build, so
    // the freed capacity reaches the request it was freed for -- never a
    // free page waiting for whoever asks first next round. The empty-round
    // retraction offers it to the round's failed decodes first.
    void maybeRetractForCapacity(AdmissionFeedback& feedback, PlanBuild& build, std::span<Request* const> candidates,
                                 std::vector<WriteBackOperation>& write_back_operations);
    // Who gives way, and whether it can be imaged. `victim` is nullptr when
    // nobody can (every resident is exempt or there is no resident); with a
    // shortfall it is the newest retractable resident, to be aborted because
    // no candidate's image fits the host budgets, and the shortfall is its.
    struct VictimChoice {
        Request* victim{nullptr};
        std::optional<ImageShortfall> shortfall;
    };
    // `ignore_exemption`: the empty-round retraction (docs/design/scheduler.md §2).
    VictimChoice chooseVictim(std::span<Request* const> candidates, bool ignore_exemption,
                              CacheCoordinator::AdmissionShortfall shortfall = {}) const;
    // The first half of a retraction: publishes the pages the victim completed
    // since its last admission (see forward.cpp). `live_state` is the
    // victim's liveDeferredStatePages, taken before the publication.
    void publishCompletedPrefix(Request& victim, const StateCommitPages& live_state);
    // Why the host budgets cannot hold the request's image right now
    // (projected, nothing mutated), unset when they can (see forward.cpp).
    std::optional<ImageShortfall> imageShortfall(const Request& request) const;
    // Images the victim and suspends it, or returns the shortfall before
    // anything is acquired or evicted for the image; past the blob-slot check
    // its completed pages stay published (see forward.cpp).
    std::optional<ImageShortfall> retractVictim(Request& victim, PlanBuild& build,
                                                std::vector<WriteBackOperation>& write_back_operations);
    // The one site of the last-resort policy: a capacity retraction whose
    // victim cannot be imaged aborts that victim instead -- its pages and
    // slot return in this very round and the blocked grant proceeds as after
    // a retraction -- and records it on the plan for the runtime to fail the
    // request toward its client. A forced victim refused after its
    // publication is aborted here too.
    void onImageDoesNotFit(Request& victim, ImageShortfall shortfall, PlanBuild& build);
    // The debug_force_retraction_interval knob: arms the oldest Decoding
    // (N > 0) or Prefilling (N < 0) request with forced budget remaining
    // every |N| plans, keeps it out of
    // the batch until it is quiescent, then retracts it. A victim whose image
    // does not fit (imageShortfall) runs on with nothing published; one
    // refused only after its publication is aborted.
    void maybeForceRetraction(PlanBuild& build, std::span<Request* const> candidates,
                              std::vector<WriteBackOperation>& write_back_operations);

    // The stall diagnostic (docs/design/scheduler.md §2), called once per
    // NextExecutionPlan. It never changes a plan.
    void trackStalledRounds(std::size_t num_live_requests, bool plan_is_empty);
    std::string l1MappedHostPoolSummary() const;

    // One plan-building grammar per engine role: the roles share the
    // scheduling mechanism (schedulePrefill / scheduleDecode / admission)
    // and the two phase helpers below, but compose genuinely different
    // batches, so each role states its own story instead of one loop full of
    // role conditionals. Every phase walks the candidates in submission
    // order (requests_ is the FIFO) -- what used to be a priority ladder is
    // now the phase sequence itself, and within a phase older requests win.
    void buildPrefillWorkerPlan(AdmissionFeedback& feedback, PlanBuild& build, std::span<Request* const> candidates);
    void buildDecodeWorkerPlan(AdmissionFeedback& feedback, PlanBuild& build, std::span<Request* const> candidates,
                               std::vector<WriteBackOperation>& write_back_operations);
    void buildFusedPlan(AdmissionFeedback& feedback, PlanBuild& build, std::span<Request* const> candidates,
                        std::vector<WriteBackOperation>& write_back_operations);
    // True when a local-prefill candidate has been held back by the
    // prefill/decode interval for prefill_decode_interval rounds: in total,
    // or since its last chunk ran under max_consecutive_prefill_rounds
    // (docs/design/scheduler.md §3.3).
    bool prefillDeferralExhausted(std::span<Request* const> candidates) const;
    // Whether an overdue prompt may suspend the interval this round:
    // always without max_consecutive_prefill_rounds; with it, only until a
    // run of back-to-back prefill rounds reaches the cap.
    bool prefillSuspensionAllowed() const;
    // Whether enough candidates are ready to decode (PrefillDone or
    // Decoding) for the interval to be owed this round: always without
    // prefill_interval_min_decoding; with it, at least that many.
    bool intervalDecodingThresholdMet(std::span<Request* const> candidates) const;
    // Below the threshold, whether the round owes a decode round anyway:
    // once the run of back-to-back prefill rounds holding a decode back has
    // reached max_consecutive_prefill_rounds.
    bool prefillRunCappedBelowThreshold() const;
    bool belowPrefillWatermark() const;
    bool prefillAllowed(const Request& request, const PlanBuild& build) const;
    void ageWaitingPrefills(const PlanBuild& build, std::span<Request* const> candidates, bool new_prompts_sealed);
    void schedulePrefillWork(AdmissionFeedback& feedback, PlanBuild& build, std::span<Request* const> candidates,
                             bool new_prompts_sealed);
    void scheduleLocalPrefillWork(AdmissionFeedback& feedback, PlanBuild& build, std::span<Request* const> candidates,
                                  bool new_prompts_sealed, std::int32_t decode_reserve);
    void scheduleDecodeBatch(AdmissionFeedback& feedback, PlanBuild& build, std::span<Request* const> candidates);

    SchedulerConfig config_;
    const CheckpointConfig checkpoints_;
    const std::shared_ptr<CheckpointProductionStats> checkpoint_stats_{std::make_shared<CheckpointProductionStats>()};
    std::unique_ptr<PrefillPolicy> prefill_policy_;
    // Declared before the allocator, tickets and requests: they release their
    // slots before the sink's last reference can be destroyed.
    std::shared_ptr<CacheEventSink> cache_event_sink_;
    bool submitted_requests_{false};
    ReqPoolAllocator req_pool_allocator_;
    DecodeSlotAllocator decode_slots_;
    // One slot per retracted request: the index of its slot-state blob in
    // the runtime's arena, released by the FSM transition that drops the image.
    SnapshotSlotAllocator snapshot_slots_;

    // Pools outlive every CacheBlockRef stored below, and the coordinator
    // every BlockTable it binds (the requests' tables, in requests_ below).
    BlockPool block_pool_;
    BlockPool host_pool_;
    BlockPool snapshot_pool_;
    BlockPool disk_pool_;
    CacheCoordinator coordinator_;
    TierTransferManager tier_transfers_;
    std::unique_ptr<StorageTransferManager> storage_transfers_;
    // The Disk tier's prefetches and cleaning writes; null without one.
    std::unique_ptr<DiskTransferManager> disk_transfers_;
    // The rank's proxy of its shared L2 pool; null without one.
    std::unique_ptr<SharedL2Proxy> shared_l2_proxy_;
    // Ordinary writes started at finish wait for the next plan's forward fence.
    std::vector<SharedL2WriteOperation> finish_shared_l2_writes_;
    // Early writes hold the finished request's own Device blocks.
    std::vector<SharedL2WriteOperation> early_shared_l2_writes_;
    // Peer prefix sharing, when configured: the holder's leases, the peer
    // clock, the reader's lease counter and what goes out to other replicas.
    std::unique_ptr<PeerExports> peer_exports_;
    std::unique_ptr<PeerExports> peer_offer_tickets_;
    std::unordered_map<std::string, PeerLeaseId> peer_target_attempts_;
    std::unordered_map<PeerLeaseId, std::vector<CacheBlockRef>, PeerLeaseIdHash> peer_target_holds_;
    std::unordered_set<PeerLeaseId, PeerLeaseIdHash> peer_frozen_targets_;
    // A reader's landings into Host, with PeerLandingTier::kHost; null
    // otherwise. The fetches started since the last plan go out with it.
    std::unique_ptr<PeerHostLandings> peer_host_landings_;
    std::vector<PeerFetchOperation> peer_host_fetches_;
    std::unordered_map<PeerLeaseId, std::weak_ptr<fsm::PeerHostGrant>, PeerLeaseIdHash> peer_host_grants_;
    std::int64_t peer_now_us_{0};
    std::uint64_t next_peer_lease_{0};
    std::vector<PeerLookupRequest> peer_lookups_;
    std::uint64_t peer_landed_tokens_{0};
    std::uint64_t peer_failed_landings_{0};
    std::uint64_t peer_unused_host_landings_{0};
    std::uint64_t peer_frozen_landings_{0};
    std::int64_t storage_now_us_{0};
    std::uint64_t storage_wait_timeouts_{0};
    std::uint64_t storage_ready_expirations_{0};
    bool storage_allowed_{false};
    std::uint64_t storage_pressure_bypasses_{0};
    bool forward_allowed_{true};
    // Pinned Host stores no plan has carried yet: finishes' stores started
    // between plans and the publications decode-only plans held back
    // (NextExecutionPlan, docs/design/scheduler.md §2). Their tickets are in
    // flight from the first, so later stores skip their keys and the gates on
    // pinned stores (maybeRetractForCapacity, lone-request compaction) see
    // them. held_since_plan_ is the plan_calls_ value when the oldest was
    // started (empty when nothing is held) and held_blocks_ their transfers.
    std::vector<WriteBackOperation> held_write_backs_;
    std::optional<std::int64_t> held_since_plan_{};
    std::size_t held_blocks_{0};
    // Decoded endpoints of deferred-decode-state groups that a retraction
    // published while peers can pin: gathered while a plan is built, then
    // held under that plan's state_commit_fence until the runtime
    // acknowledges the commit (cache::StateCommitDone). No PIN exports any of
    // them (PeerPagesMatch).
    StateCommitPages uncommitted_state_pages_;
    std::map<std::uint32_t, StateCommitPages> state_commit_fences_;
    std::uint32_t next_state_commit_fence_{0};
    std::vector<std::string> cache_group_ids_;
    std::int32_t max_single_request_tokens_{0};
    std::int32_t max_unbudgeted_request_tokens_{0};
    // Accounting only (schedulePrefillFirstChunk); no decision reads it.
    PrefixHitStats prefix_hit_stats_;

    // Stamped onto each retraction; the readmission order lives on the
    // Retracted states themselves (rankedReadmissions).
    std::int64_t next_retraction_epoch_{1};
    // The forced-retraction knob's clock and the request it has armed (empty
    // when none): kept out of every batch until it is quiescent, then
    // retracted.
    std::int64_t plan_calls_{0};
    std::string forced_victim_id_;

    // prefill_decode_interval: reset by a prefill round, counted down by a
    // decode round. Derived from the plans alone, so mirrored ranks agree.
    std::int32_t prefill_deferral_rounds_left_{0};
    // prefill_decode_min_interval: the same clock, but no overdue prompt
    // suspends it.
    std::int32_t prefill_min_rounds_left_{0};
    // max_consecutive_prefill_rounds: back-to-back prefill rounds that held
    // a decode back (saturating at the cap), and whether the current
    // interval was owed by a run that reached the cap (no overdue prompt
    // suspends it until it has been paid). Derived from the plans and the
    // candidates, identical on every rank, like the interval.
    std::int32_t consecutive_prefill_rounds_{0};
    bool prefill_interval_held_{false};

    // Consecutive stalled rounds (trackStalledRounds); 0 after any round
    // that schedules work, leaves work in flight or aborts a request (the
    // no-progress abort resets it itself, its plan judged stalled before).
    std::int64_t stalled_rounds_{0};

    // Submission order -- the FIFO every scheduling phase walks, identical
    // on every rank because the mirrored schedulers receive identical
    // batches. The unique_ptr keeps each Request's address stable across
    // vector reshuffles, so the id index below never dangles.
    std::vector<std::unique_ptr<Request>> requests_;
    // What a request no other one holds pages beside does when its admission
    // or restore fails (docs/design/scheduler.md §1.4).
    LoneRequestRecovery lone_requests_{coordinator_, tier_transfers_, requests_, config_, cache_group_ids_};
    std::unordered_map<std::string, Request*> requests_by_id_;
    // What the prefix index cannot tell us about a boundary: the token
    // descriptor the external event carries, and whether that event is
    // currently out (a BlockStored not yet followed by its BlockRemoved).
    // Residency itself is the coordinator's answer, never mirrored here.
    // Cache mutations and registrations only mark a boundary for reconcile;
    // DrainKvEvents reconciles each marked boundary against its residency on
    // the Device and on the Host, so the order of evictions and publications
    // inside one admission does not matter. After a drain, a descriptor exists
    // exactly for the boundaries with any Device cached child, including State
    // entries excluded from routing residency, or any Host entry or pending
    // Host store: their later mutations still need the descriptor.
    // Declared before `kv_event_boundaries_` so the index is destroyed before its nodes.
    std::deque<KvEventBoundary> kv_event_boundary_storage_;
    KvEventBoundary* free_kv_event_boundaries_{nullptr};
    FlatPointerIndex<KvEventBoundary*, ContentHash, KvEventBoundaryKey, std::hash<ContentHash>> kv_event_boundaries_{
        nullptr};
    // The boundaries marked for reconcile. Mutations mark them in whatever
    // order the coordinator touches pages (evictions run suffix-first), so
    // this order carries no meaning; DrainKvEvents sorts the batch.
    std::vector<KvEventBoundary*> kv_event_boundaries_to_reconcile_;
    std::vector<KvEventMutation> kv_event_mutations_;
    KvEventPrefixView kv_event_prefix_view_;
    // Tracks boundaries currently holding lower-tier (Host/Disk) residency with
    // no local KV-event descriptor (such as an L3 read into Host after local
    // eviction). Entries are added/removed by kLowerTierResidency notifications
    // and erased once a prompt registers their descriptor, so unrelated cold
    // admissions stay O(1) even while Host/Disk remain warm.
    std::unordered_set<ContentHash> kv_event_undescribed_lower_tier_;

    // SchedulerConfig::demote_superseded_state_checkpoints where it takes
    // effect (a model with State groups, outside the D role): what finishes
    // and first admissions record for demoteSupersededCheckpoint. Empty
    // otherwise.
    std::optional<CheckpointLineage> checkpoint_lineage_;
    // DemotedCheckpointEntries.
    std::uint64_t demoted_checkpoint_entries_{0};
    // Decode steps admitted through the coordinator instead of consuming
    // their reserve in place (scheduleDecode). Read by tests only.
    std::uint64_t decode_admissions_{0};
};

}  // namespace tokenspeed
