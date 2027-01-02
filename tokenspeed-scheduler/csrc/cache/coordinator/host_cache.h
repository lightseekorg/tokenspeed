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

// HostCache: Host L2. Its blocks are acquired here -- one per (group, bucket),
// segments that arrive whole, a retraction image's boundaries -- by plans that
// choose the Host victims before anything is evicted; Host entries are
// published, found and counted here; an eviction write-back's segments settle
// here; and the stores queued for the Host wait here until a drain takes
// them. It works on the store, evicts through the evictor and dates by the
// admission history.

#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <optional>
#include <memory>
#include <span>
#include <string>
#include <unordered_set>
#include <vector>

#include "cache/coordinator/admission_history.h"
#include "cache/coordinator/cache_evictor.h"
#include "cache/coordinator/cache_store.h"
#include "cache/coordinator/host_segment_rows.h"
#include "cache/core/cache_block_ref.h"
#include "cache/core/cache_types.h"
#include "cache/prefix/prefix_index.h"

namespace tokenspeed {

struct BlockPlacementDemand;
class ShadowOccupancy;

class HostCache {
public:
    // write_back_evictions: the Host write-back policy (CacheCoordinator).
    HostCache(CacheStore& store, CacheEvictor& evictor, AdmissionHistory& history, bool write_back_evictions)
        : store_{store}, evictor_{evictor}, history_{history}, write_back_evictions_{write_back_evictions} {}
    HostCache(const HostCache&) = delete;
    HostCache& operator=(const HostCache&) = delete;
    HostCache(HostCache&&) = delete;
    HostCache& operator=(HostCache&&) = delete;

    struct StoreCandidate {
        CacheKey key;
    };
    // Ends a segment's Host store transaction, member by member in eviction
    // order: with placed_on_host, each member reaches the Host index as its
    // Device entry was (epoch -- the newer of that and an existing Host entry's
    // -- logical block index and boundary kind), unless it is cancelled: a tail
    // whose hint the per-prior cap dropped meanwhile, or a boundary with no
    // checkpoint boundary at or under it any more on either tier. A cancelled
    // member already on the Host leaves it once nothing else holds it. Without
    // placed_on_host (no Host placement), nothing is published. Either way
    // every member's hold on its tree node ends and a node left dead is queued
    // for collection. Takes `segment` by value and clears its members before
    // returning so its Host block references and preservation holds end before
    // the call returns on every ABI (before any next segment settles). Each
    // returned publication holds its canonical Host block.
    std::vector<HostPublication> SettleEvictedSegment(CacheEvictor::EvictedSegment segment, bool placed_on_host);
    // Demotes key's Host entry, as CacheCoordinator::DemoteEntries does, while the segments of
    // an eviction write-back hold it write_back_holds times to publish into
    // it: those holds do not keep it from the demotion, any other does. False
    // when the Host does not hold key, something else holds it, or it is
    // demoted there already.
    bool DemoteHostEntryHeldByWriteBack(const CacheKey& key, std::uint32_t write_back_holds);
    struct HostAllocationStats {
        std::size_t requested{0};
        std::size_t allocated{0};
        std::size_t unallocated{0};
        // Prefix-index enumerations, including groups that can donate capacity.
        std::size_t group_scans{0};
        // Unpinned entries visited while collecting replacement candidates.
        std::size_t block_candidates{0};
        // Distinct parents whose occupancy was simulated during replacement.
        std::size_t parent_candidates{0};
    };
    struct HostAllocationBatch {
        std::vector<CacheBlockRef> blocks;
        HostAllocationStats stats;
    };
    // Queue every already-published Device cache entry under these
    // content hashes (chain hashes and tail hashes alike) for D2H Store.
    // Missing keys and an absent Host tier are silently skipped, and so are
    // demoted entries (SetCheckpointDemotion): free Host space would take
    // them back.
    void QueueCachedBlocksForStore(std::span<const std::string> content_hashes);
    // Same as QueueCachedBlocksForStore, restricted to State cache groups.
    void QueueCachedStateBlocksForStore(std::span<const std::string> content_hashes);
    // The oldest store candidates, at most max_candidates of them (all of
    // them by default); the rest stay queued for a later drain. A candidate
    // of an ended session is dropped.
    std::vector<StoreCandidate> TakePendingStores(std::size_t max_candidates = std::numeric_limits<std::size_t>::max());
    // Remove every selected candidate, even if consume skips a duplicate.
    // Drop selected keys from ended sessions without calling consume.
    // Unselected candidates keep their relative order.
    template <class Select, class Consume>
    void DrainPendingStoresIf(Select select, Consume consume) {
        std::erase_if(pending_stores_, [&](const StoreCandidate& candidate) {
            if (!select(candidate.key)) return false;
            if (!belongsToEndedSession(candidate)) {
                consume(candidate.key);
            }
            return true;
        });
    }
    bool HasPendingStores() const { return !pending_stores_.empty(); }
    // One Host block per (group, bucket), with free capacity assigned first
    // in input order. The shared eviction plan funds remaining rows globally;
    // failed rows and unnecessary tentative victims evict nothing. A State
    // checkpoint takes its unpinned State siblings at the same boundary along.
    // A shortfall leaves an empty reference, without blocking later rows.
    HostAllocationBatch AcquireHostBlocks(std::span<const std::uint32_t> group_ids,
                                          std::span<const std::int32_t> buckets);
    // A storage boundary must land whole. A failed trial evicts nothing.
    HostAllocationBatch AcquireHostLanding(std::span<const std::uint32_t> group_ids,
                                           std::span<const std::int32_t> buckets);
    // Optional publication copies may be skipped without dropping a recovery point.
    HostAllocationBatch AcquireHostCopies(std::span<const std::uint32_t> group_ids,
                                          std::span<const std::int32_t> buckets);
    // One atomic placement unit in AcquireHostUnits: rows [first_row,
    // past_end_row) placed whole or not at all. When `parent_unit` is not
    // kNoParentUnit, it names an earlier unit in the same batch that must have
    // been placed for this unit to be attempted.
    struct HostPlacementUnit {
        static constexpr std::size_t kNoParentUnit = std::numeric_limits<std::size_t>::max();
        std::size_t first_row{0};
        std::size_t past_end_row{0};
        std::size_t parent_unit{kNoParentUnit};
    };
    // Optional pin-lifecycle callbacks for AcquireHostUnits so callers holding
    // resident closed-prefix pins per unit can release pins exclusive to a
    // rejected unit/subtree immediately and let independent placements retry
    // against the newly evictable blocks.
    struct HostUnitPinHooks {
        enum class RetryPinStatus : std::uint8_t { kBlocked, kReadyNoNewPins, kReadyPinnedNew };
        static constexpr std::size_t kNoRetryPinGroup = std::numeric_limits<std::size_t>::max();

        // Called when incremental planning accepts `unit_index` in Pass 1 so
        // its dependency pins are marked permanent for the rest of the batch.
        std::function<void(std::size_t unit_index)> on_unit_accepted;
        // Called when incremental planning rejects `unit_index` (which also
        // rejects its closed descendants). When `newly_unpinned` is non-null,
        // appends every Host `(group_id, location)` whose release left it
        // unpinned. Returns true iff at least one Host block was unpinned.
        std::function<bool(std::size_t unit_index,
                           std::vector<std::pair<std::uint32_t, CacheBlockLocation>>* newly_unpinned)>
            on_unit_rejected;
        // Visits every Host block currently pinned ONLY by releasable
        // temporary dependency pins of still-undecided units in this batch
        // (i.e. releasing this batch's pin would leave the block unpinned).
        std::function<void(const std::function<void(std::uint32_t group_id, CacheBlockLocation location,
                                                    const BoundaryTree::Node* node)>&)>
            for_each_temporary_pin;
        // Visits every Host block newly pinned only for the currently attempted
        // Pass-2 retry unit (whose temporary pin would release if the retry fails).
        std::function<void(const std::function<void(std::uint32_t group_id, CacheBlockLocation location,
                                                    const BoundaryTree::Node* node)>&)>
            for_each_current_retry_pin;
        // Canonical dependency-pin group for `unit_index` on retry
        // (`kNoRetryPinGroup` when no inactive resident dependency pin is
        // needed). Two units with the same group key while the accepted plan
        // is unchanged acquire the exact same resident dependency pins.
        std::function<std::size_t(std::size_t unit_index)> retry_pin_group_key;
        // Attempts to re-acquire unpinned resident dependency pins for
        // `unit_index` on retry, refusing if any dependency is already in
        // `is_planned_victim`.
        std::function<RetryPinStatus(std::size_t unit_index,
                                     const std::function<bool(CacheBlockLocation)>& is_planned_victim)>
            acquire_retry_pins;
        // Commits (accepted=true) or releases (accepted=false) the retry pins
        // acquired for `unit_index`. When `accepted` is false and
        // `newly_unpinned` is non-null, appends every Host `(group_id, location)`
        // whose release left it unpinned.
        std::function<void(std::size_t unit_index, bool accepted,
                           std::vector<std::pair<std::uint32_t, CacheBlockLocation>>* newly_unpinned)>
            finish_retry_pins;
    };
    // Plans and allocates Host blocks for a sequence of atomic units in order
    // (used by local Host SLRU write-through across mixed chains and buckets).
    // Tries the whole batch first; on partial fit, rolls back any failed unit's
    // tentative victims, skips only units whose `parent_unit` failed, and keeps
    // placing independent units in other chains or buckets. When `pin_hooks` is
    // non-null, coordinates temporary resident-dependency pins across rejections
    // and retries.
    HostAllocationBatch AcquireHostUnits(std::span<const std::uint32_t> group_ids,
                                         std::span<const std::int32_t> buckets,
                                         std::span<const HostPlacementUnit> units, const HostUnitPinHooks* pin_hooks);
    // One segment of an AcquireHostSegments batch, or one boundary of a
    // retraction image's (NumHostBoundariesThatFit): rows [first_row,
    // past_end_row) of its group_ids and buckets.
    using HostSegmentRows = tokenspeed::HostSegmentRows;
    // Host blocks for segments that must arrive whole, each block in the
    // bucket of the Device block it mirrors. The segments cover the rows in
    // order, the one to keep first. It plans, then evicts, then allocates:
    // the rows of every segment fit jointly against the capacity the chosen
    // victims leave, a segment is placed whole or not at all -- the last ones
    // go while the rest cannot fit -- and nothing is evicted that the placed
    // segments do not need. A victim is a Host checkpoint boundary (a
    // BoundaryTree node with has_checkpoint set on the Host: some State group
    // holds a checkpoint there) with the Host pages above it that only it
    // depends on, up to one in use, and the
    // Host pages under them, or only its Host State while another checkpoint
    // on either tier still reads its history (including a Device copy at the
    // same boundary), or if a history pin blocks the segment while every
    // State group at the boundary is unpinned; a Host
    // page no Host checkpoint boundary depends on (without State groups: a
    // page no Host page continues, a Host leaf) goes with the Host pages under
    // it. The climb stops before another checkpoint on either tier. A Host
    // history candidate can still leave at its own rank under pressure;
    // removing State does not take a Device checkpoint's history with it.
    // Chosen victims never contain a member in use. A pending write-back
    // of the parent page also blocks the victim: the page would otherwise
    // arrive with nothing under it. Victims go
    // by class: dead entries (a tail no probe enumerates, or incomplete State
    // and history with no checkpoint on either tier depending on them) first;
    // then exact Device duplicates and continued nonaligned input checkpoints
    // (a shared State access epoch proves the continuation), newest Device
    // copy first; then safe closed-group KV duplicates, held Device copies
    // first and newer Device copies first within each ownership class; then
    // clean Host-only cache (with a Disk tier: the Disk holds every entry
    // the victim takes; a checkpoint whose victim would take a dirty page
    // ranks as dirty), least recently used first; then the dirty Host-only
    // cache, least recently used first. With evict_host_tail_checkpoints_first,
    // dirty Host-only tail checkpoints precede the remaining dirty entries.
    // A Host-only boundary whose checkpoints are all demoted (SetCheckpointDemotion) goes
    // after the held copies and before the unheld ones. A missing Device window
    // still protects every closed-group Host page in the required suffix.
    // Once a victim took every Host page under the page
    // above it, that page is a candidate too. The restore pass then returns,
    // newest first, each victim the placed segments can do without and whose
    // parent page stays. A dropped segment's rows hold empty references. A
    // retraction image's leg under the write-back policy plans its boundaries
    // this way first (NumHostBoundariesThatFit).
    HostAllocationBatch AcquireHostSegments(std::span<const std::uint32_t> group_ids,
                                            std::span<const std::int32_t> buckets,
                                            std::span<const HostSegmentRows> segments);
    // How many of `boundaries` -- a retraction image's rows by content hash,
    // covering the rows in order, the shallowest first -- the Host can take
    // whole from the first on, each row in its Device block's bucket. Nothing
    // is evicted or acquired; AcquireHostBoundaries carries out the same plan.
    // Uses AcquireHostBlocks' planner, accepting whole boundaries instead of
    // individual rows. The write-back policy first tries its segment plan,
    // without placing fewer boundaries than the block plan alone would.
    std::size_t NumHostBoundariesThatFit(std::span<const std::uint32_t> group_ids,
                                         std::span<const std::int32_t> buckets,
                                         std::span<const HostSegmentRows> boundaries) const;
    // Places what NumHostBoundariesThatFit counts, by the plan it makes: its
    // victims are evicted, then the rows of the boundaries it counts take
    // the room they leave, a boundary whole or not at all. The rows of the
    // later boundaries hold empty references.
    HostAllocationBatch AcquireHostBoundaries(std::span<const std::uint32_t> group_ids,
                                              std::span<const std::int32_t> buckets,
                                              std::span<const HostSegmentRows> boundaries);
    CacheBlockRef AcquireHostBlock(std::uint32_t group_id, std::int32_t bucket);
    bool ContainsHostCachedBlock(const CacheKey& key) const;
    bool IsHostCachedBlock(CacheBlockLocation location) const;
    std::int32_t NumHostCachedBlocks() const;
    std::int32_t NumPinnedHostCachedBlocks() const;
    // Publishes a Host block under key; a key that already has a Host entry
    // re-points block_ref to it. Returns false (without indexing the block)
    // when Host SLRU prefix closure refuses publishing a block whose required
    // closed prefix is absent. inherited_metadata carries the Device entry's
    // metadata an eviction write-back publishes under (the newer of its
    // epoch and an existing entry's; a demoted one lands demoted unless the
    // existing entry is newer); nullopt publishes as a fresh access with no
    // logical block index, at a chunk boundary.
    bool CacheHostBlock(CacheBlockRef& block_ref, const CacheKey& key,
                        std::optional<PrefixCacheIndex::CachedBlockMetadata> inherited_metadata,
                        CacheStore::PublishBatchContext* batch = nullptr);
    void CacheHostTail(const ContentHash& prior, const TailPublication& tail);
    // Refreshes the Host entries of `keys` as a Device hit on them does; a
    // key the Host does not hold is skipped. For the owner of a shared L2
    // pool (SharedL2Pool), whose ranks' Device hits reach it as keys.
    void TouchHostKeys(std::span<const CacheKey> keys);
    // A rank whose Host tier is a proxy of a shared L2 pool (SharedL2Proxy)
    // mirrors the pool's pinned pages as Host entries and gives each up once
    // nothing on the rank holds it.
    //
    // Evicts key's Host entry, as Host eviction does (a State checkpoint's
    // unpinned State siblings leave with it), unless something holds its
    // block: false then. A key the Host no longer holds is dropped already.
    bool TryEvictHostEntry(const CacheKey& key);
    // Queues a newly published Device entry for D2H Store (write-through).
    void QueueStore(CacheKey key) { pending_stores_.push_back(StoreCandidate{.key = std::move(key)}); }
    // Drops the queued stores no drain took (ClearDeviceCache), counting them.
    void DropPendingStores() {
        store_candidates_dropped_by_flush_ += pending_stores_.size();
        pending_stores_.clear();
    }
    // Whether there is a Host tier at all.
    bool HasPool() const { return store_.HostPool() != nullptr; }
    std::int32_t NumFreeLcmBlocks() const {
        return store_.HostPool() == nullptr ? 0 : store_.HostPool()->NumEmptyLcmBlocks();
    }
    struct CleanReserveReport {
        // True when Host empty whole parents plus cleanly evictable
        // Disk-backed whole parents already meet `target_parents`.
        bool meets_target{false};
        // True when Disk has no free capacity and every evictable Disk entry
        // already backs a counted clean-reserve Host parent.
        bool disk_saturated{false};
        // Host LCM parent IDs currently counted as whole clean reserve parents.
        std::unordered_set<std::int32_t> counted_disk_clean_parents;
    };
    CleanReserveReport CleanReserveStatus(std::int32_t target_parents) const;
    // Whether no Host entry is pinned, so ClearCache may drop them all.
    bool IsClearable() const;
    // The store candidates ClearDeviceCache dropped before any drain took
    // them (accounting only).
    std::uint64_t StoreCandidatesDroppedByFlush() const { return store_candidates_dropped_by_flush_; }

private:
    // A Host placement planned against a shadow before anything is evicted:
    // how many of the leading segments or boundaries the Host places, and
    // the entries to evict for them, in eviction order (a checkpoint's State
    // siblings after it), each with the reason it counts under.
    struct HostPlacementPlan {
        struct Victim {
            std::uint32_t group_id{0};
            CacheBlockLocation location;
            CacheEvictor::HostEvictionCounts CacheEvictor::HostEvictionStats::*reason{nullptr};
        };
        struct DiscoveredHostStatePin {
            BoundaryTree::Node* node{nullptr};
            const CacheBlockRef* block{nullptr};
        };
        std::size_t num_placed{0};
        std::vector<Victim> victims;
        // Borrowed pointers into live BoundaryTree nodes and PrefixCacheIndex
        // entries; execute this plan before any cache mutation.
        std::vector<DiscoveredHostStatePin> discovered_host_state_pins;
        std::shared_ptr<const TieredGdsPlan> tiered;
    };
    // The plan AcquireHostSegments carries out and planHostBoundaries'
    // segment step reuses.
    HostPlacementPlan planHostSegments(std::span<const std::uint32_t> group_ids, std::span<const std::int32_t> buckets,
                                       std::span<const HostSegmentRows> segments) const;
    // O(K log N) lazy Host-leaf segment planner for pure-KV Host SLRU: streams
    // leaves directly from SlruState::host_leaf_order instead of scanning every
    // Host leaf in BoundaryTree::FirstHostLeaf().
    HostPlacementPlan planPureKvSlruHostSegments(std::span<const std::uint32_t> group_ids,
                                                 std::span<const std::int32_t> buckets,
                                                 std::span<const HostSegmentRows> segments,
                                                 std::vector<BlockPlacementDemand>& block_demands,
                                                 ShadowOccupancy& shadow, std::int64_t removals_until_fit) const;
    // Carries out a plan of planHostSegments or planHostBoundaries: evicts its
    // victims, then the rows of the segments it places take the room they
    // leave. The rows of the later segments hold empty references.
    HostAllocationBatch acquireHostPlacement(const HostPlacementPlan& plan, std::span<const std::uint32_t> group_ids,
                                             std::span<const std::int32_t> buckets,
                                             std::span<const HostSegmentRows> segments);
    // Shared block planning with whole-boundary acceptance. The write-back
    // policy first tries its segment plan when place_by_segments is set.
    HostPlacementPlan planHostBoundaries(std::span<const std::uint32_t> group_ids,
                                         std::span<const std::int32_t> buckets,
                                         std::span<const HostSegmentRows> boundaries, bool place_by_segments) const;

    HostAllocationBatch acquireGdsBlocks(std::span<const std::uint32_t> group_ids,
                                         std::span<const std::int32_t> buckets, bool allow_logical_loss, bool whole);
    bool belongsToEndedSession(const StoreCandidate& candidate) const;
    void queueCachedBlocksForStore(std::span<const std::string> content_hashes, bool state_only);
    [[gnu::noinline]] void resolveSlruLogicalBlockIndex(const CacheKey& key, BoundaryTree::Node*& node,
                                                        std::int32_t& logical_block_index);

    CacheStore& store_;
    CacheEvictor& evictor_;
    AdmissionHistory& history_;
    bool write_back_evictions_{false};
    std::deque<StoreCandidate> pending_stores_;
    // Accounting only.
    std::uint64_t store_candidates_dropped_by_flush_{0};
    // Reusable scratch buffer for CleanReserveStatus's monotonic arena to avoid
    // repeated large mmap/munmap allocations on deep 64K-token chains.
    mutable std::vector<std::byte> clean_reserve_scratch_;
    // Accounting for unit tests verifying AcquireHostUnits avoids quadratic
    // planner rebuilds on repeated infeasible multi-group units and
    // planPureKvSlruHostSegments avoids O(B^2) leaf rebuilds.
    std::size_t last_unit_planner_builds_{0};
    std::size_t last_unit_planner_seeds_{0};
    std::size_t last_unit_ancestor_pin_walks_{0};
    std::size_t last_unit_victim_candidates_{0};
    std::size_t last_unit_fit_calls_{0};
    mutable std::size_t last_pure_kv_leaf_builds_{0};
    mutable std::size_t last_pure_kv_leaf_key_inspections_{0};

    friend struct CacheCoordinatorTestAccess;
};

}  // namespace tokenspeed
