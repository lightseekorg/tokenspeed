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
#include <deque>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <unordered_set>
#include <vector>

#include "cache/coordinator/recovery_metadata.h"
#include "cache/coordinator/warm_host_block.h"
#include "cache/core/cache_block_ref.h"
#include "cache/core/cache_types.h"
#include "cache/tier/storage.h"
#include "cache/tier/storage_lease.h"

namespace tokenspeed {

class CacheCoordinator;
struct PromptPrefix;

// Owns Host references, never request scheduling or SDK calls. All methods run
// on the scheduler thread. Runtime workers receive only immutable descriptors.
// A query or GET is started for a request and returned as its StorageLease;
// backups (PUT) belong to no request and retire on their own.
class StorageTransferManager final : public StorageLeaseIssuer {
public:
    StorageTransferManager(CacheCoordinator& coordinator, StorageConfig config);
    const StorageConfig& Config() const { return config_; }
    bool CanStart() const;
    bool HasRetainedOperations() const;
    bool HasCurrentPending() const;
    // Current work that can still advance through completion, request state
    // or deadlines. Retained and terminal-unknown tickets only hold resources.
    bool HasProgressPending() const;
    std::size_t NumRetainedOperations() const;
    std::size_t NumRetainedHostBlocks() const;
    // Called by the planning round, not by read-only stats/preflight queries.
    void UpdateRetainedCapacityWarning();
    bool RetainedCapacityExhausted() const { return retained_capacity_exhausted_; }
    std::uint64_t NumRetainedCapacityWarnings() const { return retained_capacity_warnings_; }
    // Borrowed until the next manager mutation; does not change ref counts.
    std::vector<const CacheBlockRef*> HeldBlockRefs() const;
    // Every attached request operation needs a real lease the scheduler can
    // reset normally before retaining old-namespace operations. PUT has no request lease.
    bool CanRetainForClear(std::span<const std::uint64_t> request_lease_ids) const;
    // All remaining tickets must be detached. Marks their old-namespace I/O
    // owners retained and clears metadata; new work can use remaining credits.
    void RetainForClear();
    void UpdatePressure(const StoragePressure& pressure);
    bool PressureGateClosed() const { return pressure_gate_closed_; }
    std::uint64_t NumPressureDroppedBackups() const { return pressure_dropped_backup_keys_; }
    std::uint64_t NumOverflowDroppedBackups() const { return overflow_dropped_backup_keys_; }
    std::uint64_t NumUnavailableDroppedBackups() const { return unavailable_dropped_backup_keys_; }
    std::uint64_t NumDisabledDroppedBackups() const { return disabled_dropped_backup_keys_; }
    std::uint64_t NumCleanupDroppedBackups() const { return cleanup_dropped_backup_keys_; }
    bool HasPending() const { return !operations_.empty(); }
    std::size_t NumOperations() const { return operations_.size(); }
    std::size_t NumHeldBlocks() const;
    std::size_t NumQuarantined() const;
    std::size_t NumBlockingQuarantined() const;
    std::size_t NumNegativeKeys() const { return negative_.size(); }
    std::size_t NumBackupCandidates() const { return backup_candidates_.size(); }
    bool IsNegative(const CacheKey& key) const { return negative_.contains(key); }
    // Historical replica-agreed, retired SDK PUT acknowledgements / accepted
    // GET receipts. A legacy PUT ACK can precede remote readability. These
    // hints neither pin Host memory nor guarantee remote residence.
    bool WasPublished(const CacheKey& key) const { return published_.contains(key); }
    std::size_t NumPublishedKeys() const { return published_.size(); }
    std::uint64_t PublicationEpoch() const { return publication_epoch_; }
    // Returns an empty lease when nothing was started.
    StorageLease StartQuery(std::vector<CacheKey> keys, std::vector<std::int32_t> key_tokens);
    bool Completed(std::uint64_t id) const;
    bool IsQuery(std::uint64_t id) const;
    // Return successful query hits and record their token counts. Repeated calls
    // return the same surviving hits, counting each key at most once per operation.
    std::vector<CacheKey> RecordQueryHits(std::uint64_t id);
    std::uint64_t QueryHitTokens() const { return query_hit_tokens_; }
    // Returns an empty lease when nothing was started.
    StorageLease StartRead(const PromptPrefix& prompt, std::span<const CacheKey> hits);
    void Complete(const cache::StorageDone& event);
    void QueueBackups(std::span<const CacheKey> keys);
    void StartBackups();
    void DropBackups();
    // Abandon queued and dispatched backups. Dispatched sources remain held
    // until a retired completion, and their late results cannot add receipts.
    void CancelBackups();
    void ClearMetadata();
    std::vector<StorageOperation> TakeCommands();

private:
    struct Ticket {
        StorageKind kind;
        std::vector<CacheKey> keys;
        // Query tickets: tokens each key covers, parallel to `keys`.
        std::vector<std::int32_t> key_tokens;
        std::vector<CacheBlockRef> blocks;
        // Resident Host closed-prefix dependencies pinned until completion or
        // detachment under Host SLRU; not DMA targets.
        std::vector<WarmHostBlock> warm_host;
        std::vector<std::uint8_t> success;
        ContentHash tail_prior;
        std::optional<TailPublication> tail;
        // A read under Host SLRU: the pages of the prefix it completes. They
        // link before its blocks register, so that Host evicts the deepest
        // page first.
        std::vector<std::string> prefix_hashes;
        bool detached{false};
        bool quarantined{false};
        bool retained_after_clear{false};
        RecoveryMetadata recovery_metadata;

        // Every admitted L3 operation has keys. Even an all-failed completion
        // supplies one result per key; no results means the operation is pending.
        bool Completed() const { return !success.empty(); }
    };
    std::uint64_t nextId();
    // What dropping the operation's lease does.
    void detach(std::uint64_t id) noexcept override;
    void rememberNegative(const CacheKey& key);
    void rememberPublished(const CacheKey& key);
    void clearMetadata();
    std::size_t availableHostCredits() const;
    CacheCoordinator& coordinator_;
    const StorageConfig config_;
    std::map<std::uint64_t, Ticket> operations_;
    std::deque<CacheKey> backup_candidates_;
    std::unordered_set<CacheKey, CacheKeyHash> negative_;
    std::deque<CacheKey> negative_order_;
    std::unordered_set<CacheKey, CacheKeyHash> published_;
    std::deque<CacheKey> published_order_;
    std::uint64_t publication_epoch_{1};
    std::vector<StorageOperation> commands_;
    std::uint64_t next_id_{1};
    bool pressure_gate_closed_{false};
    bool retained_capacity_exhausted_{false};
    std::uint64_t retained_capacity_warnings_{0};
    std::uint64_t pressure_dropped_backup_keys_{0};
    std::uint64_t overflow_dropped_backup_keys_{0};
    std::uint64_t unavailable_dropped_backup_keys_{0};
    std::uint64_t disabled_dropped_backup_keys_{0};
    std::uint64_t cleanup_dropped_backup_keys_{0};
    // Cumulative tokens of keys storage queries found (L3 hits).
    std::uint64_t query_hit_tokens_{0};
};
}  // namespace tokenspeed
