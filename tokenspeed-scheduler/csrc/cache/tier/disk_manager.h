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
#include <map>
#include <optional>
#include <span>
#include <vector>

#include "cache/coordinator/recovery_metadata.h"
#include "cache/core/cache_block_ref.h"
#include "cache/core/cache_types.h"
#include "cache/prefix/prefix_index.h"
#include "cache/tier/disk.h"
#include "cache/tier/storage_lease.h"

namespace tokenspeed {

class CacheCoordinator;
struct PromptPrefix;

// The Disk tier's transfers (docs/rfcs/0006-disk-tier.md): a request's
// prefetch, which reads the Disk part of its prefix into Host before its
// admission, and cleaning, which writes dirty Host entries to Disk so that a
// Host placement can drop them without loss. It owns the blocks every
// operation holds, never a request's scheduling or an I/O call: the runtime
// receives each operation's block ids and reports when every cache owner
// finished it. All methods run on the scheduler thread.
//
// A prefetch is started for a request and returned as its StorageLease: the
// request waits in Prefetching, then holds the published Host entries as its
// Ready hold until its admission acquires them. A cleaning write belongs to
// no request and retires on its own.
class DiskTransferManager final : public StorageLeaseIssuer {
public:
    DiskTransferManager(CacheCoordinator& coordinator, DiskConfig config);
    DiskTransferManager(const DiskTransferManager&) = delete;
    DiskTransferManager& operator=(const DiskTransferManager&) = delete;

    const DiskConfig& Config() const { return config_; }

    struct ReadStartResult {
        StorageLease lease;
        // True when Disk had hits (or credits were exhausted before probing)
        // and the read could not start only because operation or Host-block
        // credits were temporarily insufficient.
        bool retryable{false};
    };

    // Whether a read can start now within the operation and Host-block bounds.
    bool HasReadCredits() const;
    // Reads the keys of the prompt's prefix that only the Disk holds -- for
    // the longest boundary Disk extends the local hit to under the
    // Host-suffix rule -- into Host blocks it allocates, holding the Disk
    // sources. Distinguishes a permanent miss from transient credit exhaustion.
    ReadStartResult TryStartRead(const PromptPrefix& prompt, std::int32_t local_tokens);
    // Convenience wrapper returning only the lease.
    StorageLease StartRead(const PromptPrefix& prompt);
    // Whether the operation finished; an unknown operation counts as finished.
    bool Completed(std::uint64_t id) const;

    // Retained as a no-op: cleaning discovers dirty Host entries directly from
    // residency (including Disk removals and later reuses) under both GDS and LRU.
    void QueueCleaning(std::span<const CacheKey> keys);
    // When Host empty + cleanly evictable parent reserve drops below the
    // watermark derived from `max_write_host_blocks`, selects dirty Host
    // entries in the active policy's eviction order (GDS score or LRU recency /
    // Host segment checkpoint order), with their required dirty history, and
    // writes them within the operation and Host-block credits. At most one
    // write per plan.
    void StartCleaning();
    // Retained as a no-op: residency cleaning holds no pending notification queue.
    void DropCleaning();
    // Permanently stop Disk work and revoke indexed entries. Issued tickets
    // still own their blocks until completion.
    void Disable();
    bool Disabled() const { return disabled_; }

    // Publishes what a finished operation moved: a read's Host entries, a
    // write's Disk entries. A failed read drops only confirmed failing rows.
    void Complete(const cache::DiskDone& event);
    std::vector<DiskOperation> TakeCommands();

    bool HasPending() const { return !operations_.empty(); }
    // Pending work a waiting request can still see finish.
    bool HasProgressPending() const;
    bool HasCurrentPending() const;
    bool HasQuarantined() const { return has_quarantined_; }
    void Quarantine(std::uint64_t op_id);
    std::size_t NumOperations() const { return operations_.size(); }
    std::size_t NumHeldHostBlocks() const;
    // The Host blocks the operations hold: a write's indexed sources, a
    // read's unpublished targets. A cache clear drains them
    // (CacheCoordinator::CacheIsClearableAfterStorageDrain).
    std::vector<const CacheBlockRef*> HeldHostBlockRefs() const;
    std::vector<const CacheBlockRef*> HeldDiskBlockRefs() const;
    std::size_t NumQueuedCleanings() const { return 0; }
    std::uint64_t WrittenBlocks() const { return written_blocks_; }
    std::uint64_t ReadBlocks() const { return read_blocks_; }
    std::uint64_t FailedReads() const { return failed_reads_; }
    std::uint64_t FailedWrites() const { return failed_writes_; }
    std::uint64_t DroppedCleanings() const { return dropped_cleanings_; }
    std::uint64_t IdleScanSkips() const { return idle_scan_skips_; }

private:
    struct Ticket {
        struct Branch {
            std::size_t first_row{0};
            std::size_t past_end_row{0};
            // Prerequisites that must be indexed on Disk before publishing
            // this branch's rows: both pre-existing Disk dependencies and any
            // shared prefix rows deduplicated into an earlier branch of the
            // same ticket.
            std::vector<CacheKey> required_published_deps;
            // Device-tier prerequisites along the recovery route (prefix below
            // `split`, `device_tail`, or split Device State groups). History
            // keys must remain cleanable on Device so `split` stays valid;
            // State keys may remain cleanable on Device or be published on Disk.
            std::vector<CacheKey> required_device_deps;
            // When this branch writes rows of a published tail (or repairs
            // ancestors under a published tail), its tail hint must remain
            // live in BoundaryTree::Tails() before issue and publication.
            std::optional<ContentHash> required_tail_hash;
            // Pin handles for prerequisites (and co-parent Host siblings)
            // already on Disk when the write was planned, keeping Disk eviction
            // from reclaiming them before ACK.
            std::vector<CacheBlockRef> disk_dependencies;
        };

        DiskOpKind kind{DiskOpKind::kRead};
        std::vector<CacheKey> keys;
        std::vector<CacheBlockRef> host_blocks;
        std::vector<PrefixCacheIndex::CleaningSource> cleaning_sources;
        std::vector<CacheBlockRef> disk_blocks;
        std::vector<Branch> branches;
        // A cleaning write: each key's Host entry metadata, which its Disk
        // entry is published with.
        std::vector<PrefixCacheIndex::CachedBlockMetadata> metadata;
        // A read: the tail it brings to Host, whose hint the Host keeps.
        ContentHash tail_prior;
        std::optional<TailPublication> tail;
        bool detached{false};
        bool completed{false};
        bool quarantined{false};
        RecoveryMetadata recovery_metadata;
    };

    struct CleaningWakeState {
        std::uint64_t disk_membership{0};
        std::uint64_t qualifying_host_inserts{0};
        std::uint64_t repair_host_inserts{0};
        std::uint64_t qualifying_first_acquires{0};
        std::uint64_t qualifying_undemotions{0};
        std::size_t pending_host_keys{0};
        std::uint64_t pending_host_key_settlements{0};
    };

    std::uint64_t nextId();
    void detach(std::uint64_t id) noexcept override;
    std::size_t numOperations(DiskOpKind kind) const;
    std::size_t heldHostBlocks(DiskOpKind kind) const;
    DiskOperation command(std::uint64_t id, const Ticket& ticket) const;
    bool mayClean(const CacheKey& key) const;
    bool branchDependenciesIndexed(const Ticket::Branch& branch) const;
    bool deviceCleanable(const CacheKey& key) const;
    void filterCleaning(Ticket& ticket);
    CleaningWakeState captureCleaningWakeState() const;
    bool cleaningWakeStateChanged() const;
    void resetIdleScanBackoff() noexcept;

    CacheCoordinator& coordinator_;
    const DiskConfig config_;
    std::map<std::uint64_t, Ticket> operations_;
    std::vector<DiskOperation> commands_;
    bool disabled_{false};
    bool has_quarantined_{false};
    std::uint64_t next_id_{1};
    std::uint64_t written_blocks_{0};
    std::uint64_t read_blocks_{0};
    std::uint64_t failed_reads_{0};
    std::uint64_t failed_writes_{0};
    std::uint32_t consecutive_write_failures_{0};
    std::uint32_t write_backoff_ticks_remaining_{0};
    std::uint32_t consecutive_empty_scans_{0};
    std::uint32_t consecutive_empty_wakeups_{0};
    std::uint32_t idle_scan_backoff_ticks_{0};
    CleaningWakeState last_empty_scan_wake_{};
    // Epoch cursor for bounded multi-tick fallback repair scans: resumes
    // strictly after this epoch on the next probe until wrap-around so newer
    // repairable ancestors behind thousands of clean entries are never starved.
    std::optional<std::uint64_t> repair_scan_resume_epoch_;
    std::uint64_t idle_scan_skips_{0};
    std::uint64_t dropped_cleanings_{0};
};

}  // namespace tokenspeed
