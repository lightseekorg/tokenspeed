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

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "cache/tier/peer.h"
#include "scheduler/operations/inc.h"

namespace tokenspeed {

// Why the scheduler finished a request on its own.
enum class AbortReason : std::uint8_t {
    // A capacity retraction chose it and its KV image did not fit the host
    // budgets (snapshot pool, blob slots or Host L2), so its pages were freed
    // by aborting it instead of imaging it (Scheduler::onImageDoesNotFit); or
    // the debug knob's retraction was refused after publishing its pages.
    kImageDoesNotFit = 0,
    // On the fused role, alone (or beside requests holding no pages) and
    // quiescent, it made no progress for Scheduler::kNoProgressAbortPlans
    // consecutive plans while lone-request compaction had nothing left to
    // move (a restore: while it did not fit even claiming no cached page):
    // its admission (or restore) can never be funded, so it is aborted
    // instead of waiting for good (docs/design/scheduler.md §1.4).
    kNoProgress = 1,
};

// A request the scheduler finished this round: already Finished on every
// rank (the plan is built identically), so the runtime only has to fail it
// toward the client with `detail` as the message. A later Abort/Finish for
// the id is harmless.
struct SchedulerAbort {
    std::string request_id;
    AbortReason reason{AbortReason::kImageDoesNotFit};
    std::string detail;

    bool operator==(const SchedulerAbort&) const = default;
};

// Retraction fold entry for one deferred-decode-state group; viewed by Python
// bindings as an (n, 2) int32 array [page, execution_slot].
struct StateFold {
    std::int32_t page{0};             // live block (slot 1)
    std::int32_t execution_slot{-1};  // captured before retraction releases the slot

    bool operator==(const StateFold&) const = default;
};
static_assert(std::is_standard_layout_v<StateFold> && sizeof(StateFold) == 2 * sizeof(std::int32_t),
              "StateFold is viewed as two int32 columns");

class ExecutionPlan {
public:
    template <typename OperationType>
    ExecutionPlan& With(OperationType operation) {
        operations_.emplace_back(std::move(operation));
        return *this;
    }

    const std::vector<Operation>& Operations() const { return operations_; }

    // Cache child pages newly assigned in this plan that nothing fills whole
    // (a copy destination or a remote landing's block is left out). Group
    // identity is required because one LCM parent can still contain live
    // sibling children. The runtime clears these exact byte ranges before
    // transfers/forward.
    std::map<std::string, std::vector<std::int32_t>> pages_to_zero;
    // Device -> Device whole-block copies, per cache group id, as (source,
    // destination) scheduler virtual block ids: a hitter's private copy of
    // the shared block containing its boundary, an owner's copy-in block at
    // a publication point it keeps writing past, or a block a lone request's
    // compaction moves (docs/design/scheduler.md §1.4). Fire-and-forget like
    // pages_to_zero: no op id, no ACK. The runtime enqueues them on the
    // forward thread's default stream after the execution stream's in-flight
    // forwards and BEFORE this plan's zeroing, so a source re-granted in the
    // same round is read before it is zeroed, and the execution stream waits
    // for them, so a later plan's stores read them. Destinations are never
    // listed in pages_to_zero, and each is written once. Every source is read
    // as the plan found it, so a copy from a block an earlier copy fills (a
    // lone request's moved tail block) is listed from that copy's source
    // instead. Both ends share a residue class under page-cyclic sharding, so
    // the rank that owns one end owns the other.
    std::map<std::string, std::vector<std::pair<std::int32_t, std::int32_t>>> pages_to_copy;
    // Host -> Host whole-block copies for primary_tier == kHost groups, per
    // cache group id, as (source, destination) scheduler virtual block ids
    // (CoW published partial tails and safe-point HostCompact parent
    // relocations). Executed by CPU memcpy on HostCacheStorage at the forward
    // safepoint after fencing offload copy streams and before page zeroing.
    std::map<std::string, std::vector<std::pair<std::int32_t, std::int32_t>>> host_pages_to_copy;
    // Active request_pool_index slots whose Host-primary blocks were relocated
    // by HostCompact in this plan; the runtime resets their SparseKVOffload
    // hot-cache tags (seeded[req_slot] = 0) before the next decode step.
    std::vector<std::int32_t> host_compacted_request_slots;
    // The live State blocks of this plan's retraction victims that the
    // runtime must fold, per deferred-decode-state group id
    // (CacheGroupConfig::deferred_decode_state), as StateFold rows. The
    // runtime folds each victim's execution slot into its live block on the
    // execution stream ahead of stores, copies, zeroing, fresh clears, and
    // forward (docs/design/scheduler.md#execution-slots). Listed whenever
    // retraction published the frontier (even if the image is later refused
    // and the victim aborted); blocks swapped for an equal entry are not
    // listed: that entry already holds the complete state. No op id, no ACK.
    std::map<std::string, std::vector<StateFold>> state_folds;
    // Set when this plan makes Device pages visible to peers before the runtime
    // writes them on-device: deferred-decode-state folds published by
    // retractions (CacheGroupConfig::deferred_decode_state) or lone-request
    // compaction copies (pages_to_copy). The runtime emits cache::StateCommitDone
    // behind both folds and copies on the execution stream; until then no PIN
    // exports those blocks (PinPeerOffer), because a remote read does not
    // observe device order.
    std::optional<std::uint32_t> state_commit_fence;

    // The plan separates its streams by executor, and the two remote
    // streams are the transfer peer's half of the role: work the peer runs
    // asynchronously, exactly as the model runs the ForwardBatch. Neither
    // occupies a batch slot or token budget, and the runtime submits them on
    // every round the plan carries one -- rounds with no batch included.
    //
    // remote_decode rides beside any forward work, and so does remote_prefill
    // on the D role: up to SchedulerConfig::max_remote_admissions_per_round
    // (default 1) remote admissions per round, beside the decode batch and a
    // restore (see buildDecodeWorkerPlan).
    //
    // P role: completed prefills whose final chunk's result has landed and
    // whose Decode destination is allocated (under deferred decode
    // allocation a computed prompt may wait for it); each one's decode
    // happens on the peer node, so its KV goes out. Rows are self-contained
    // (bootstrap token + drafter candidates).
    std::optional<ForwardBatch> remote_decode;
    // D role: admitted prompts whose prefill runs on the peer node; the
    // receive pulls their KV into the freshly admitted (and sanitized)
    // pages. The model sees the request only after RemotePrefillDone.
    std::optional<ForwardBatch> remote_prefill;
    // Peer reads into reserved Host blocks consume no forward slot or Device pages.
    std::vector<PeerFetchOperation> peer_fetches;
    std::vector<std::pair<std::string, std::string>> peer_local_choices;

    // Requests the scheduler aborted while building this plan (none on most
    // rounds): the last resort of a retraction whose victim could not be
    // imaged.
    std::vector<SchedulerAbort> aborts;

    void TrackHostCopyDestination(const std::string& group_id, std::int32_t dst_page, std::uint64_t generation) {
        if (generation > 0) {
            host_copy_dst_generations_[group_id][dst_page] = generation;
        }
    }

    void UntrackHostCopyDestination(const std::string& group_id, std::int32_t dst_page) {
        if (const auto it = host_copy_dst_generations_.find(group_id); it != host_copy_dst_generations_.end()) {
            it->second.erase(dst_page);
        }
    }

    std::optional<std::uint64_t> TrackedHostCopyGeneration(const std::string& group_id, std::int32_t dst_page) const {
        const auto group_it = host_copy_dst_generations_.find(group_id);
        if (group_it == host_copy_dst_generations_.end()) {
            return std::nullopt;
        }
        const auto page_it = group_it->second.find(dst_page);
        if (page_it == group_it->second.end()) {
            return std::nullopt;
        }
        return page_it->second;
    }

    bool operator==(const ExecutionPlan& other) const {
        return pages_to_zero == other.pages_to_zero && pages_to_copy == other.pages_to_copy &&
               host_pages_to_copy == other.host_pages_to_copy &&
               host_compacted_request_slots == other.host_compacted_request_slots && state_folds == other.state_folds &&
               state_commit_fence == other.state_commit_fence && remote_decode == other.remote_decode &&
               remote_prefill == other.remote_prefill && peer_fetches == other.peer_fetches &&
               peer_local_choices == other.peer_local_choices && aborts == other.aborts &&
               operations_ == other.operations_;
    }

private:
    std::vector<Operation> operations_;
    // Internal per-(group_id, dst_page) BlockPool allocation generation captured
    // when a Host copy destination is recorded in this plan; detects same-round
    // deduplication/eviction/release even if the slot is immediately reused.
    std::map<std::string, std::map<std::int32_t, std::uint64_t>> host_copy_dst_generations_;
};

}  // namespace tokenspeed
