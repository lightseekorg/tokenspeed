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

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "cache/coordinator/host_segment_rows.h"
#include "cache/coordinator/pinned_store_sources.h"
#include "cache/core/block_table.h"
#include "cache/core/cache_block_ref.h"
#include "cache/core/cache_types.h"
#include "cache/prefix/boundary_tree.h"
#include "cache/tier/transfer.h"
#include "resource/allocator/req_pool_allocator.h"

namespace tokenspeed {

class CacheCoordinator;

// Which call drained a Host L2 store (not which code queued its candidates):
// boundary publication or finish through StartPendingStores, a retraction
// image through StartRetractionStores, what an admission or a restore evicted
// under the write-back policy through StartEvictionStores. Accounting only --
// it selects the counters a store lands in, never reaches the runtime (which
// branches on StoreSourceGuard), and no scheduling decision reads it.
enum class HostStoreCause : std::uint8_t { kPublication, kFinish, kRetraction, kEviction };

// Why a retraction image cannot be held: no snapshot pool at all (the null
// page alone is configured, so nothing is ever imaged), no blob slot free, a
// pool too small for the image even with every published page on the Host,
// or a Host L2 too small to take the published pages the pool cannot.
enum class ImageShortfall : std::uint8_t { kNoPool, kBlobSlot, kSnapshotPool, kHostL2 };

// Owns the mechanics and asynchronous lifetime of transfers between Device and
// Host cache tiers. Scheduling policy and request state transitions stay in
// Scheduler.
class TierTransferManager {
    friend struct TierTransferManagerTestAccess;

public:
    explicit TierTransferManager(CacheCoordinator& coordinator);
    TierTransferManager(const TierTransferManager&) = delete;
    TierTransferManager& operator=(const TierTransferManager&) = delete;
    TierTransferManager(TierTransferManager&&) = delete;
    TierTransferManager& operator=(TierTransferManager&&) = delete;
    ~TierTransferManager();

    // Drains the coordinator's pending store candidates into one write-back
    // op. `guard` says how the Device sources are protected while the copy is
    // in flight (see StoreSourceGuard); every candidate drained by this call
    // gets the same guard. Boundary publication and finish drain with
    // kPinnedUntilAck; a retraction's stream-ordered L2 leg does not use the
    // queue -- StartRetractionStores builds it from the victim's tables.
    // `cause` (kPublication or kFinish) only picks the counters.
    std::optional<WriteBackOperation> StartPendingStores(StoreSourceGuard guard, HostStoreCause cause);
    // A completed request only needs to pin sources if a write can start now.
    bool HasSharedL2WriteCapacity(const SharedL2Config& limits) const {
        return shared_l2_writes_.size() < static_cast<std::size_t>(limits.max_writes_in_flight);
    }

    // The same drain on a rank whose Host tier is the proxy of a shared L2
    // pool: the candidates go to the pool instead. At most limits.max_writes_in_flight
    // writes are in flight, each of up to limits.max_keys_per_write blocks, and
    // only those pin their Device sources, until CompleteSharedL2Write; the other
    // candidates stay queued, holding nothing (one evicted meanwhile counts as
    // evicted_before_drain). The candidate checks are StartPendingStores': a
    // key the proxy holds was loaded from the pool and is not written back,
    // nor is one a write in flight carries. Each write names its blocks'
    // buckets and carries the State checkpoints among them
    // (CheckpointTree::CheckpointOf); the owner chooses the pool pages. Counted
    // as publication stores.
    std::vector<SharedL2WriteOperation> StartSharedL2Writes(const SharedL2Config& limits);
    // Only take queued keys whose Device blocks the finished request pinned
    // before deduplication. These writes need no further forward fence.
    std::vector<SharedL2WriteOperation> StartEarlySharedL2Writes(const SharedL2Config& limits,
                                                                 PinnedStoreSources pinned_sources);
    // The runtime committed the write: its Device sources are let go. Throws
    // std::invalid_argument for a write that is not in flight.
    void CompleteSharedL2Write(const cache::SharedL2WriteDone& event);
    // Drains the segments this plan's admissions and restores recorded under
    // the write-back policy (CacheCoordinator::TakeEvictedSegments) into one
    // stream-ordered write-back op: their Device pages may be granted away
    // in this same plan, so the runtime orders the copies ahead of the plan's
    // page reuse. Segments go newest Device access first, so the oldest are
    // the ones dropped when the Host cannot place every one
    // (AcquireHostSegments); a dropped segment publishes nothing. A member
    // the Host already holds is not copied, nor is one an unacknowledged
    // store already carries (the segment waits for that store too) or one
    // whose key another member of its segment copies. Each segment publishes
    // once every op it waits for is acknowledged, less the members that
    // became dead meanwhile; one that waits for none settles here. nullopt
    // when nothing is copied.
    std::optional<WriteBackOperation> StartEvictionStores();
    // A checkpoint demotion (CacheCoordinator::DemoteEntries) while an
    // eviction write-back still carries some of `keys` to the Host: each such
    // member's segment publishes it demoted, dated at the demoted epoch
    // instead of its Device entry's. A Host entry the Host held already, which
    // the segment holds to publish into and whose newer date its settlement
    // would keep, is demoted now, unless something else holds it too. Returns
    // the entries it demoted: the members that publish a new Host entry, and
    // the Host entries.
    std::int32_t DemoteInFlightEvictions(std::span<const CacheKey> keys);
    LoadBackOperation StartPrefixLoad(std::vector<BlockTransfer> block_transfers);

    // A retraction image and the two store ops that fill it. The L2 leg is a
    // stream-ordered write-back of the published pages not yet on Host (keys
    // already Host-cached or carried by an in-flight store that publishes them
    // at its ACK are pinned, not copied again); the tail leg is the snapshot
    // store of every other data slot plus the slot-state blob.
    // image_stores names every op the image waits for -- both legs' own ops
    // and any earlier in-flight store carrying one of its keys.
    struct RetractionStores {
        RetractionImage image;
        std::optional<WriteBackOperation> host_store;
        SnapshotStoreOperation snapshot_store;
        std::vector<StoreWait> image_stores;
    };
    // A retraction image's Host L2 leg, planned before anything is acquired
    // or evicted for it, so the victim probe and the retraction run one plan.
    struct RetractionImageSplit {
        // Per group, the published slots the Host serves already, held so the
        // plan never takes them: the key's Host entry, or the block of an
        // unacknowledged store that publishes it at its ACK
        // (InFlightWriteBack::publishes_at_ack).
        std::vector<std::vector<ImageSlot>> host_slots;
        // The stores whose blocks host_slots holds.
        std::vector<StoreWait> host_slot_stores;
        // The other published slots, the rows to place: each row's group, its
        // Device block's bucket and the slot.
        std::vector<std::uint32_t> group_ids;
        std::vector<std::int32_t> buckets;
        std::vector<ImageSlot> slots;
        // The rows by boundary, one per content hash with every group's rows
        // at it, the shallowest first.
        std::vector<HostSegmentRows> boundaries;
        // The Host takes the rows of the first num_host_boundaries
        // (HostCache::NumHostBoundariesThatFit), the snapshot pool every
        // later one.
        std::size_t num_host_boundaries{0};
        // kSnapshotPool when the pool cannot hold the image even with every
        // published slot on the Host (without a Host pool, every slot is the
        // pool's), kHostL2 when it can but not with the rows the Host does not
        // take, else unset.
        std::optional<ImageShortfall> shortfall;
    };
    // `published` names the data slots of [0, num_tokens) that are published
    // entries (CacheCoordinator::PublishedDataSlots, or PublishedDataSlotsAfter
    // for a publication still to come: the split reads keys, never the
    // BoundaryTree). Nothing is mutated or counted.
    RetractionImageSplit SplitRetractionImage(std::span<const BlockTable> tables, std::int32_t num_tokens,
                                              std::vector<std::vector<ImageSlot>> published) const;
    // Takes the image of a quiescent victim's tables ([0, num_tokens) are its
    // computed tokens) as `split` planned it -- with no shortfall and nothing
    // changed since -- and starts both store legs: the Host takes the rows of
    // the first split.num_host_boundaries boundaries, evicting the victims
    // the plan chose, and the later rows ride the snapshot pool. The image
    // therefore fits; nullopt (the pool refusing it after all) is a safety
    // net no plan reaches.
    // blob_slot is the slot-state blob's arena slot the tail leg exports into;
    // the store shares it with the Retracted state so an abort before the ACK
    // cannot hand the slot to a new victim while the export still writes it.
    std::optional<RetractionStores> StartRetractionStores(const std::string& request_id,
                                                          std::int32_t request_pool_index,
                                                          std::shared_ptr<SnapshotSlotIndex> blob_slot,
                                                          std::span<const BlockTable> tables, std::int32_t num_tokens,
                                                          RetractionImageSplit split);
    // One restore op for both legs: load_pairs are the Host L2 rows (keyed),
    // snapshot_pairs the snapshot-pool rows. Both ends of every pair, the blob
    // slot (shared) and the request-pool row the blob is imported into
    // (owned here until the ACK, then handed back by CompleteSnapshotRestore)
    // stay pinned until the ACK, so an abort while Restoring cannot re-grant a
    // page, slot or row the copy is still writing. A resumed decode's execution
    // permit is also held here, even if the request is cancelled. access_epoch is the
    // request's, which the ACK's republication dates the L2 rows with.
    SnapshotRestoreOperation StartSnapshotRestore(const std::string& request_id, ReqPoolIndex request_pool_index,
                                                  DecodeSlotIndex decode_slot,
                                                  std::shared_ptr<SnapshotSlotIndex> blob_slot,
                                                  std::vector<BlockTransfer> load_pairs,
                                                  std::vector<BlockTransfer> snapshot_pairs,
                                                  std::uint64_t access_epoch);

    // Publishes every ticket's Host entry (an eviction write-back's tickets
    // excepted: their segments publish them) and drops the op's record with
    // its pins -- every StoreWait on the op has landed -- then settles every
    // in-flight segment for which this was the last op it waited on. Returns
    // the entries as published -- the block canonical for each key after the
    // index possibly redirected the publication to an existing entry -- so a
    // retraction image pinned on a ticket's block can follow the redirect.
    std::vector<HostPublication> CompleteWriteBack(std::uint32_t op_id);
    // A prefix load landed: drops the op's pins. Its destinations were
    // published at admission (every source is a Host-warm entry).
    void CompleteLoadBack(std::uint32_t op_id);
    // A tail leg landed: drops the op's record with its pins, which lands
    // the image's StoreWait on it. An unknown or duplicate ACK is a no-op.
    void CompleteSnapshotStore(std::uint32_t op_id);
    // The request an in-flight restore belongs to (nullopt for an unknown or
    // duplicate ACK). Looked up before CompleteSnapshotRestore so the
    // scheduler can register the KV-event descriptors the republication
    // mutates and decide whether the request is still there to resume.
    std::optional<std::string> SnapshotRestoreRequest(std::uint32_t op_id) const;
    struct RestoredSlots {
        ReqPoolIndex request_pool_index;
        DecodeSlotIndex decode_slot;
    };
    // Drops the restore's pins and returns its row and any decode permit
    // (invalid for an unknown or duplicate op id): the caller
    // installs it in the resumed state, or lets it drop when the request was
    // finished or aborted while restoring. With publish, the L2-tier
    // destinations are republished into the Device prefix index first; the
    // caller passes false for a dead request (its token descriptors are gone
    // with it, and the pages return to the pool with the pins).
    RestoredSlots CompleteSnapshotRestore(std::uint32_t op_id, bool publish);

    bool HasLoadBacksInFlight() const { return !load_backs_.empty(); }
    // Device block ids still being filled by prefix loads, by cache group.
    // Derived from the owning transfers; an all-rank ACK removes their rows.
    std::vector<std::unordered_set<std::int32_t>> LoadBackDestinations() const;
    // Pinned stores hold Device capacity that returns by itself at the ACK;
    // the scheduler defers retraction while any is in flight rather than
    // sacrificing a request for capacity that is about to free.
    bool HasPinnedStoresInFlight() const;
    bool HasAnyInFlight() const {
        return !write_backs_.empty() || !load_backs_.empty() || !snapshot_stores_.empty() ||
               !snapshot_restores_.empty() || !shared_l2_writes_.empty();
    }

    // Cumulative Host L2 counters, never reset. Accounting only: no
    // scheduling decision reads them. What a drain takes lands in exactly one
    // outcome each (stored counts in blocks):
    // - StartPendingStores, per candidate: host_cached | in_flight |
    //   evicted_before_drain | no_placement | stored.
    // - StartRetractionStores, per published slot: host_cached | in_flight |
    //   snapshot_fallback | stored.
    // - StartEvictionStores, per segment member: host_cached | in_flight |
    //   no_placement (its segment was dropped) | stored.
    struct WriteBackStats {
        std::uint64_t ops{0};
        std::vector<std::uint64_t> blocks;      // stored, by cache group index
        std::uint64_t host_cached{0};           // already a Host entry
        std::uint64_t in_flight{0};             // on an unacknowledged store, or queued twice in one drain
        std::uint64_t evicted_before_drain{0};  // left the Device index before the drain
        std::uint64_t no_placement{0};          // no Host block in its group and bucket
        std::uint64_t snapshot_fallback{0};     // retraction: the slot rides the snapshot pool instead
        // Retraction: images the pool refused after their split (no plan
        // does), one each; their slots land in no outcome.
        std::uint64_t image_refused{0};
        // Eviction: of the stored blocks, those an earlier eviction had
        // written back already (the Host dropped that copy since).
        std::uint64_t recopied{0};
        // Eviction: placed members not published when their segment settled (a
        // tail whose hint the cap dropped, a boundary with no checkpoint
        // boundary at or under it any more).
        std::uint64_t cancelled{0};
    };
    // Host L2 -> Device copies: of prefix-hit loads (one op per first
    // admission the Host wins), and of restores (one op per restore that has
    // L2 rows, counting those rows only, not the snapshot pool's).
    struct LoadBackStats {
        std::uint64_t ops{0};
        std::vector<std::uint64_t> blocks;  // by cache group index
    };
    const WriteBackStats& WriteBackStatsFor(HostStoreCause cause) const {
        return write_back_stats_[static_cast<std::size_t>(cause)];
    }
    const LoadBackStats& PrefixLoadStats() const { return prefix_load_stats_; }
    const LoadBackStats& RestoreLoadStats() const { return restore_load_stats_; }

private:
    // A store ticket always pins its Host destination; the ACK publishes that
    // entry (CacheHostBlock), except on an eviction write-back, whose segments
    // publish it. Whether it also pins the Device source is the op's
    // StoreSourceGuard: kPinnedUntilAck keeps the source cached and unevictable
    // until the ACK, kStreamOrdered leaves it empty and relies on the runtime
    // ordering the copy ahead of any reuse.
    struct StoreTicket {
        CacheKey key;
        CacheBlockRef device_block_ref;
        CacheBlockRef host_block_ref;
    };

    using WriteBackPrefixWaiters = std::unordered_map<CacheKey, std::vector<std::uint32_t>, CacheKeyHash>;

    // RAII waiter registration for an open local write-through op waiting on
    // closed prefix keys carried by earlier in-flight write-backs.
    class WriteBackPrefixWaitGuard {
    public:
        WriteBackPrefixWaitGuard() noexcept = default;
        WriteBackPrefixWaitGuard(std::uint32_t op_id, WriteBackPrefixWaiters& waiters) noexcept
            : op_id_{op_id}, waiters_{&waiters} {}
        WriteBackPrefixWaitGuard(const WriteBackPrefixWaitGuard&) = delete;
        WriteBackPrefixWaitGuard& operator=(const WriteBackPrefixWaitGuard&) = delete;
        WriteBackPrefixWaitGuard(WriteBackPrefixWaitGuard&& other) noexcept
            : op_id_{other.op_id_}, waiters_{std::exchange(other.waiters_, nullptr)}, keys_{std::move(other.keys_)} {}
        WriteBackPrefixWaitGuard& operator=(WriteBackPrefixWaitGuard&& other) noexcept {
            if (this != &other) {
                reset();
                op_id_ = other.op_id_;
                waiters_ = std::exchange(other.waiters_, nullptr);
                keys_ = std::move(other.keys_);
            }
            return *this;
        }
        ~WriteBackPrefixWaitGuard() { reset(); }

        void Add(const CacheKey& key) {
            if (waiters_ == nullptr) {
                return;
            }
            if (keys_.insert(key).second) {
                (*waiters_)[key].push_back(op_id_);
            }
        }
        bool Consume(const CacheKey& key) { return keys_.erase(key) > 0; }
        bool Empty() const noexcept { return keys_.empty(); }
        void reset() noexcept {
            if (waiters_ == nullptr) {
                return;
            }
            for (const CacheKey& key : keys_) {
                if (const auto it = waiters_->find(key); it != waiters_->end()) {
                    std::erase(it->second, op_id_);
                    if (it->second.empty()) {
                        waiters_->erase(it);
                    }
                }
            }
            keys_.clear();
            waiters_ = nullptr;
        }

    private:
        std::uint32_t op_id_{0};
        WriteBackPrefixWaiters* waiters_{nullptr};
        std::unordered_set<CacheKey, CacheKeyHash> keys_;
    };

    struct InFlightWriteBack {
        StoreSourceGuard guard;
        std::vector<StoreTicket> tickets;
        // Resident closed prefix blocks pinned until this op publishes
        // (local write-through and retraction stores under Host SLRU).
        std::vector<CacheBlockRef> prefix_pins;
        // The boundaries the tickets register at (Host SLRU), held so that
        // they keep their place in the prefix tree when the Device drops the
        // sources before the ACK.
        std::vector<BoundaryTree::Hold> boundary_holds;
        // Closed prefix keys still travelling on earlier write-backs; pinned
        // into `prefix_pins` when those write-backs ACK.
        WriteBackPrefixWaitGuard prefix_waiters;
        // Whether the ACK publishes the tickets. An eviction write-back's
        // publish through the segments that wait for this op instead, which
        // may wait for later ops or be cancelled.
        bool publishes_at_ack{false};
        // Set when the runtime ACK arrives while `prefix_waiters` is still
        // non-empty; the record stays open until those prefix keys resolve so
        // publication strictly follows parent-before-child order.
        bool acked{false};
        // The op's lifetime, made with the record: every StoreWait on the op
        // lands when the ACK erases the record.
        std::shared_ptr<const StoreInFlight> in_flight{std::make_shared<StoreInFlight>()};
    };
    // An eviction write-back's segment between its drain and its last ACK:
    // every member carries the Host block it publishes, and `stores` names
    // the ops carrying its members (its own drain's, and earlier ones it
    // borrowed a member from). Defined in transfer_manager.cpp so this header
    // stays independent of CacheEvictor.
    struct InFlightSegment;

    // A tail store pins its snapshot-pool destinations and the blob slot it
    // exports into until the ACK (the image pins them too, for longer); a
    // restore pins both ends of every row, the blob slot it imports from and
    // the request-pool row it imports into.
    struct InFlightSnapshotStore {
        std::vector<CacheBlockRef> destinations;
        std::shared_ptr<SnapshotSlotIndex> blob_slot;
        // The op's lifetime, as InFlightWriteBack::in_flight.
        std::shared_ptr<const StoreInFlight> in_flight{std::make_shared<StoreInFlight>()};
    };
    struct InFlightSnapshotRestore {
        std::string request_id;
        std::vector<BlockTransfer> transfers;
        std::shared_ptr<SnapshotSlotIndex> blob_slot;
        ReqPoolIndex request_pool_index;
        DecodeSlotIndex decode_slot;
        std::uint64_t access_epoch{0};
    };
    // A pool write pins its Device sources until the runtime completes it;
    // its keys keep a later drain from writing them again meanwhile.
    struct InFlightSharedL2Write {
        std::vector<CacheKey> keys;
        std::vector<CacheBlockRef> device_block_refs;
    };
    // One batch. Each key has a Device block, group and bucket at the same index.
    struct StoreSources {
        std::vector<CacheKey> keys;
        std::vector<CacheBlockRef> device_block_refs;
        std::vector<std::uint32_t> group_ids;
        std::vector<std::int32_t> buckets;
    };
    // Skip cached, duplicate and evicted keys. For an early write, take the
    // request's pin only after the key passes the duplicate check.
    CacheBlockRef acquireStoreSource(const CacheKey& key, WriteBackStats& stats,
                                     std::unordered_set<CacheKey, CacheKeyHash>& storing_keys,
                                     PinnedStoreSources* pinned_sources) const;
    void appendStoreSource(StoreSources& batch, const CacheKey& key, CacheBlockRef source) const;
    SharedL2WriteOperation startSharedL2Write(StoreSources sources);
    std::vector<SharedL2WriteOperation> startSharedL2WriteBatches(const SharedL2Config& limits,
                                                                  PinnedStoreSources* pinned_sources);
    // Wraps by design: an id only tells in-flight ops apart, and none stays in
    // flight across 2^32 later ops. The width is the wire format's.
    std::uint32_t nextOpId() {
        if (next_op_id_ == std::numeric_limits<std::uint64_t>::max()) {
            throw std::overflow_error("cache operation generation exhausted");
        }
        return static_cast<std::uint32_t>(next_op_id_++);
    }
    LoadBackOperation startLoadBack(std::vector<BlockTransfer> block_transfers);
    std::vector<CacheTransfer> resolveTransfers(std::span<const BlockTransfer> block_transfers) const;
    // The Host block an unacknowledged store already carries for each key, with
    // a wait on that store and its publishes_at_ack (InFlightWriteBack). Built
    // once per drain from write_backs_ (rather than mirrored in a second
    // container) and looked up per block; a key a store publishing at its ACK
    // carries names that store.
    struct InFlightHostBlock {
        CacheBlockRef block;
        StoreWait store;
        bool publishes_at_ack{false};
    };
    using InFlightHostBlocks = std::unordered_map<CacheKey, InFlightHostBlock, CacheKeyHash>;
    InFlightHostBlocks inFlightHostBlocks() const;

    CacheCoordinator& coordinator_;
    // Outlives write_backs_ so every WriteBackPrefixWaitGuard unregisters safely.
    WriteBackPrefixWaiters write_back_prefix_waiters_;
    std::unordered_map<std::uint32_t, InFlightWriteBack> write_backs_;
    // In drain order. Each waits for at least one op of write_backs_: a
    // segment whose stores have all landed settles at that ACK.
    std::vector<InFlightSegment> in_flight_segments_;
    // Each transfer pins both tiers until the runtime acknowledges the copy.
    std::unordered_map<std::uint32_t, std::vector<BlockTransfer>> load_backs_;
    std::unordered_map<std::uint32_t, InFlightSnapshotStore> snapshot_stores_;
    std::unordered_map<std::uint32_t, InFlightSnapshotRestore> snapshot_restores_;
    std::unordered_map<std::uint32_t, InFlightSharedL2Write> shared_l2_writes_;
    std::uint64_t next_op_id_{0};
    // Indexed by HostStoreCause; every per-group vector is sized at construction.
    std::array<WriteBackStats, 4> write_back_stats_;
    LoadBackStats prefix_load_stats_;
    LoadBackStats restore_load_stats_;
    // Diagnostic counters for the last StartPendingStores drain under Host SLRU.
    std::size_t last_pending_store_boundary_visits_{0};
    std::size_t last_pending_store_pin_acquisitions_{0};
};

}  // namespace tokenspeed
