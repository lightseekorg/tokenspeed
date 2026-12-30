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
#include <concepts>
#include <cstdint>
#include <iterator>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <memory_resource>
#include <optional>
#include <set>
#include <span>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

#include "cache/core/block_pool.h"
#include "cache/core/cache_block_ref.h"
#include "cache/core/cache_types.h"
#include "cache/core/fixed_slot_resource.h"
#include "cache/core/prefetch.h"
#include "cache/core/session_cache_tag.h"
#include "cache/prefix/boundary_tree.h"
#include "cache/prefix/flat_pointer_index.h"
#include "cache/prefix/prefix_mutation.h"
#include "cache/prefix/segmented_location_index.h"
#include "utils.h"

namespace tokenspeed {

// One cache group's prefix-reuse index: CacheKey -> canonical CacheBlock.
// It decides WHAT is reusable; placement and allocation stay in BlockPool and
// GroupAllocator. Indices are pool-scoped because the same group serves the
// Device and Host tiers; every referenced BlockPool must outlive this index.
class PrefixCacheIndex {
private:
    struct CacheEntry;
    struct CacheEntries;
    using CacheEntryList = std::pmr::list<CacheEntry>;
    using CacheEntryIterator = CacheEntryList::iterator;
    using ConstCacheEntryIterator = CacheEntryList::const_iterator;

    // Index key: oldest access epoch first, with location as a stable tie-break.
    // The key's location is the entry's block location: every change of
    // block_ref or last_access_epoch re-keys through reorderEntry, and
    // NextEvictionEpoch reports the key's location as the candidate's.
    struct EvictionOrder {
        std::uint64_t last_access_epoch{0};
        std::int32_t lcm_block_id{0};
        std::int32_t slot_index{0};

        auto operator<=>(const EvictionOrder&) const noexcept = default;
    };

    using EvictionOrderMap = std::map<EvictionOrder, CacheEntryIterator>;

    // All mutations maintain the insertion hint, the last insertion, including
    // erasing its node. std::map/std::set check both neighbours of the hint, so
    // appends and consecutive keys in either direction insert in amortized O(1).
    template <typename Container>
    class HintedOrderIndex {
    public:
        using iterator = typename Container::iterator;
        using const_iterator = typename Container::const_iterator;
        using node_type = typename Container::node_type;

        HintedOrderIndex() = default;
        // The hint points into this container: copying or moving would leave it dangling.
        HintedOrderIndex(const HintedOrderIndex&) = delete;
        HintedOrderIndex& operator=(const HintedOrderIndex&) = delete;
        HintedOrderIndex(HintedOrderIndex&&) = delete;
        HintedOrderIndex& operator=(HintedOrderIndex&&) = delete;

        auto begin() const { return entries_.begin(); }
        auto end() const { return entries_.end(); }
        auto begin() { return entries_.begin(); }
        auto end() { return entries_.end(); }
        auto rbegin() const { return entries_.rbegin(); }
        auto rend() const { return entries_.rend(); }
        template <typename Key>
        auto upper_bound(const Key& key) const {
            return entries_.upper_bound(key);
        }
        std::size_t size() const noexcept { return entries_.size(); }
        bool empty() const noexcept { return entries_.empty(); }

        template <typename First, typename... Rest>
            requires(!std::same_as<std::remove_cvref_t<First>, node_type>)
        iterator Insert(First&& first, Rest&&... rest) {
            const std::size_t size_before = entries_.size();
            const auto position = entries_.emplace_hint(hint_, std::forward<First>(first), std::forward<Rest>(rest)...);
            FatalCheck(entries_.size() == size_before + 1, "an ordered index entry has a unique key");
            hint_ = position;
            return position;
        }
        iterator Insert(node_type& node) noexcept {
            const auto position = entries_.insert(hint_, std::move(node));
            // A successful node insert leaves the node handle empty; check that it did.
            FatalCheck(node.empty(),  // NOLINT(bugprone-use-after-move)
                       "an extracted node restores its unique order key");
            hint_ = position;
            return position;
        }
        node_type Extract(iterator position) noexcept {
            if (hint_ == position) hint_ = successor(position);
            return entries_.extract(position);
        }
        void Erase(iterator position) noexcept {
            if (hint_ == position) hint_ = successor(position);
            entries_.erase(position);
        }

    private:
        // Re-keying to a new epoch leaves the hint on the last node, whose
        // std::next climbs the tree's whole right edge; the container reaches
        // that node in O(1) as end()'s predecessor.
        const_iterator successor(const_iterator position) const noexcept {
            return position == std::prev(entries_.end()) ? entries_.end() : std::next(position);
        }

        Container entries_;
        const_iterator hint_{entries_.end()};
    };

    using OrderIndex = HintedOrderIndex<EvictionOrderMap>;

    // Owns one ordered-index registration: its node leaves the order with it.
    // The map outlives all registrations; stable entries never move this handle.
    class OrderRegistration {
    public:
        OrderRegistration() = default;
        OrderRegistration(const OrderRegistration&) = delete;
        OrderRegistration& operator=(const OrderRegistration&) = delete;
        ~OrderRegistration() { Reset(); }

        void Insert(OrderIndex& order, EvictionOrder key, CacheEntryIterator entry) {
            FatalCheck(order_ == nullptr, "an order registration is inserted once");
            position_ = order.Insert(key, entry);
            order_ = &order;
        }
        bool Registered() const noexcept { return order_ != nullptr; }
        void Rekey(EvictionOrder key) noexcept {
            FatalCheck(Registered(), "only a registered entry can change age or location");
            auto node = order_->Extract(position_);
            node.key() = key;
            position_ = order_->Insert(node);
        }
        void Reset() noexcept {
            if (order_ == nullptr) return;
            order_->Erase(position_);
            order_ = nullptr;
        }
        // A hint for Reset or Rekey: prefetches the registered node's value.
        void Prefetch() const noexcept {
            if (order_ != nullptr) PrefetchObject(*position_);
        }

    protected:
        OrderIndex* order_{nullptr};
        EvictionOrderMap::iterator position_{};
    };

    // The available-order registration, which a pinned entry suspends: it
    // keeps the extracted node, so restoring the order never allocates during
    // a block destructor. Only this one pays for a node handle.
    class SuspendableOrderRegistration : private OrderRegistration {
    public:
        SuspendableOrderRegistration() = default;
        // A suspended node is not in the order: it leaves with the handle.
        ~SuspendableOrderRegistration() {
            if (Suspended()) order_ = nullptr;
        }

        using OrderRegistration::Insert;
        bool Suspended() const noexcept { return !suspended_.empty(); }
        void Suspend() noexcept {
            FatalCheck(Registered(), "only a registered entry can be suspended");
            if (!Suspended()) suspended_ = order_->Extract(position_);
        }
        void Resume() noexcept {
            FatalCheck(Suspended(), "only a suspended order node can be restored");
            position_ = order_->Insert(suspended_);
        }
        void Rekey(EvictionOrder key) noexcept {
            if (Suspended()) {
                suspended_.key() = key;
                return;
            }
            OrderRegistration::Rekey(key);
        }
        // A suspended node is not in the order: nothing to prefetch.
        void Prefetch() const noexcept {
            if (!Suspended()) OrderRegistration::Prefetch();
        }

    private:
        EvictionOrderMap::node_type suspended_{};
    };

    // Ordered parent key for packed tiers (packing > 1): oldest newest child
    // epoch first, with LCM parent id as a unique tie-break.
    struct ParentEvictionKey {
        std::uint64_t newest_access_epoch{0};
        std::int32_t lcm_block_id{0};

        auto operator<=>(const ParentEvictionKey&) const noexcept = default;
    };

    using ParentEvictionSet = std::set<ParentEvictionKey>;

public:
    // The part of an entry's metadata an eviction policy ranks it by. Epoch
    // traversals copy it for every entry they scan; the session owner would
    // cost each one another cache line and a reference count. A field the
    // policy starts ranking by belongs here.
    struct EvictionMetadata {
        std::uint64_t last_access_epoch{0};
        std::int32_t logical_block_index{-1};
        CacheBoundaryKind boundary_kind{CacheBoundaryKind::kChunk};
        bool was_acquired{false};
    };

    // Read-only admission snapshot from one index lookup; owns no block.
    struct CachedBlockMetadata {
        EvictionMetadata eviction;
        // The largest epoch any acquisition or publication touched the entry
        // with. eviction.last_access_epoch can move back below it (a
        // publication under an older epoch,
        // CacheCoordinator::MarkSupersededStateInput); this one never does.
        std::uint64_t max_access_epoch{0};
        SessionCacheOwner session;
        // Demote dated the entry back and no access has touched it since. A
        // session's demotion (DemoteSessions) and a superseded input date an
        // entry back too, but never set this.
        bool demoted{false};
    };

    // Non-owning traversal state, bound on first use to one index/pool. The
    // index and pool must outlive it; do not insert, erase, or re-key entries
    // in that tier until traversal is finished. Use a fresh cursor per plan.
    class EvictionCursor {
        friend class PrefixCacheIndex;
        const CacheEntries* cache_index_{nullptr};
        EvictionOrderMap::const_iterator next_{};
    };

    // Non-owning traversal over tracked packed parents (packing > 1) in oldest
    // newest_access_epoch order. Finish it before mutating the tier.
    class ParentEvictionCursor {
        friend class PrefixCacheIndex;
        const CacheEntries* cache_index_{nullptr};
        ParentEvictionSet::iterator next_{};
    };

    // Slice of one unpinned emptiable parent's entries inside a flat candidate buffer.
    struct ParentCandidateSlice {
        std::size_t first{0};
        std::size_t count{0};
    };

    // Traverses only keys present in both configured pools, in the source
    // pool's newest-first order. Like EvictionCursor, it borrows the index
    // and pools for one read-only planning pass.
    class CommonCursor {
        friend class PrefixCacheIndex;
        const CacheEntries* cache_index_{nullptr};
        EvictionOrderMap::const_reverse_iterator next_{};
    };

    // Traverses keys present on both Host and Disk in oldest-first Host
    // eviction order. Borrows the index for one read-only planning pass.
    class DiskCommonCursor {
        friend class PrefixCacheIndex;
        const CacheEntries* cache_index_{nullptr};
        EvictionOrderMap::const_iterator next_{};
    };

    struct DiskCommonEntry {
        const CacheKey* key;
        CacheBlockLocation location;
        std::uint64_t last_access_epoch;
    };

    // Lightweight 4-byte residency snapshot without metadata/session copies.
    struct ResidencySnapshot {
        bool present{false};
        bool pinned{false};
        bool has_disk_peer{false};
        bool demoted{false};
    };

    // One unpinned entry, paired with the metadata an eviction policy reads.
    struct EvictionCandidate {
        CacheBlockLocation location;
        EvictionMetadata metadata;
    };

    // The entries of one LCM parent on a tier that tracks them
    // (TrackParentEntries): how many there are, the newest
    // last_access_epoch among them, and how many carry it. A parent whose
    // every occupied child is an entry can be emptied by eviction alone, no
    // earlier in the eviction order than its newest entry.
    struct ParentEntries {
        std::int32_t count{0};
        std::int32_t count_at_newest{0};
        std::uint64_t newest_access_epoch{0};
    };

    // A read-only policy snapshot; inspecting it neither pins nor touches the
    // entry. Take a fresh snapshot after any ownership or index mutation.
    struct CachedBlockSnapshot {
        CacheBlockLocation location;
        CachedBlockMetadata metadata;
        bool pinned;
        bool has_disk_peer{false};
    };

    struct CommonEntry {
        const CacheKey* key;
        CachedBlockSnapshot source;
        CachedBlockSnapshot peer;
    };

    // The entry at one location while Evict may take it: the index is its
    // block's only owner (FindEvictable). It borrows the entry, so it is
    // neither copied nor moved, and lasts only until this tier's entries or
    // the block's owners change: read what the eviction needs, then hand it
    // to Evict. Its reads and Evict check that no entry joined, left or
    // moved (Relocate) in the tier since FindEvictable, and Evict that the
    // block is still unshared.
    // A failed read throws; a failed Evict aborts, since its caller may have
    // recorded the eviction already. An empty handle -- no entry there, a
    // pinned one, or one already evicted -- is false.
    class EvictableEntry {
    public:
        EvictableEntry(const EvictableEntry&) = delete;
        EvictableEntry& operator=(const EvictableEntry&) = delete;

        explicit operator bool() const noexcept { return cache_index_ != nullptr; }
        const CacheKey& key() const { return entry().key; }
        CachedBlockMetadata metadata() const { return metadataOf(entry()); }
        // Only a tracked pair can treat a missing common link as an absent copy.
        bool TracksCommonEntries(const BlockPool& peer_pool) const {
            checkMembership();
            return cache_index_->common_peer.pool == &peer_pool;
        }
        bool HasCommonCopy(const BlockPool& pool) const {
            return TracksCommonEntries(pool) && entry_->common_peer != nullptr;
        }
        // Acquires the paired common copy when it belongs to `pool`, or
        // returns an empty CacheBlockRef otherwise. On success, the peer stays
        // pinned (including Host boundary pin accounting) until the returned
        // reference and any copies of it are released.
        CacheBlockRef AcquireCommonCopy(const BlockPool& pool) const {
            if (!HasCommonCopy(pool)) return {};
            return entry().common_peer->block_ref;
        }
        // The boundary-tree node the entry holds (TrackBoundaries), still
        // counting the entry; null in an index never bound.
        BoundaryTree::Node* boundary_node() const {
            const CacheEntry& found = entry();
            return found.boundary ? &found.boundary.node() : nullptr;
        }

    private:
        friend class PrefixCacheIndex;
        EvictableEntry() = default;
        EvictableEntry(CacheEntries& cache_index, CacheEntryIterator entry)
            : cache_index_{&cache_index}, entry_{entry}, membership_{cache_index.membership} {}

        void checkMembership() const {
            _assert(cache_index_ != nullptr, "an empty eviction handle has no entry");
            _assert(cache_index_->membership == membership_, "an eviction handle outlived a change to its tier");
        }
        const CacheEntry& entry() const {
            checkMembership();
            return *entry_;
        }

        CacheEntries* cache_index_{nullptr};
        CacheEntryIterator entry_{};
        // The tier's CacheEntries::membership when the entry was found.
        std::uint64_t membership_{0};
    };

    explicit PrefixCacheIndex(std::uint32_t group_id) : group_id_{group_id} {}

    PrefixCacheIndex(const PrefixCacheIndex&) = delete;
    PrefixCacheIndex& operator=(const PrefixCacheIndex&) = delete;
    PrefixCacheIndex(PrefixCacheIndex&&) = default;
    PrefixCacheIndex& operator=(PrefixCacheIndex&&) = default;

    // Maintain the intersection of one source/peer pair. The secondary index
    // owns no blocks and follows source recency; ownership is read by cursors.
    void TrackCommonEntries(const BlockPool& source_pool, const BlockPool& peer_pool) {
        _assert(&source_pool != &peer_pool, "common entries need distinct pools");
        CacheEntries& source = cacheEntries(source_pool);
        CacheEntries& peer = cacheEntries(peer_pool);
        _assert(source.common_peer.entries == nullptr && peer.common_peer.entries == nullptr,
                "common pools are configured once");
        source.common_peer = {.pool = &peer_pool, .entries = &peer};
        source.common_source = true;
        peer.common_peer = {.pool = &source_pool, .entries = &source};
        for (auto it = source.entries.begin(); it != source.entries.end(); ++it) {
            linkCommonEntry(source, it);
        }
    }

    // Maintain the Host/Disk intersection in Host oldest-first eviction order,
    // plus per-parent Disk-common counts on Host.
    void TrackDiskCommonEntries(const BlockPool& host_pool, const BlockPool& disk_pool) {
        _assert(&host_pool != &disk_pool, "disk-common entries need distinct pools");
        CacheEntries& host = cacheEntries(host_pool);
        CacheEntries& disk = cacheEntries(disk_pool);
        _assert(host.disk_peer == nullptr && disk.disk_peer == nullptr, "disk-common pools are configured once");
        host.disk_peer = &disk;
        host.disk_source = true;
        disk.disk_peer = &host;
        const auto parent_slots = static_cast<std::size_t>(host_pool.NumLcmBlocks()) + 1;
        host.disk_common_by_parent.assign(parent_slots, 0);
        host.disk_common_parent_pos.assign(parent_slots, CacheEntries::kNoParentPos);
        host.disk_common_parents.clear();
        host.pinned_by_parent.assign(parent_slots, 0);
        for (auto it = host.entries.begin(); it != host.entries.end(); ++it) {
            const auto lcm_id = static_cast<std::size_t>(it->block_ref->Location().lcm_block_id);
            it->pin_binding.Bind(it->block_ref, &host.pinned_entries, it->boundary.HostPinnedCounter(),
                                 &host.pinned_by_parent[lcm_id]);
            linkDiskCommonEntry(host, it);
        }
    }

    // Every entry of these tiers holds the boundary-tree node of its hash
    // (BoundaryTree::Hold) for as long as it is indexed, so the node follows
    // the entries: present on a tier while some group indexes the hash there,
    // a checkpoint there while a State group does. `state` and `closed` give
    // this group's kind. The coordinator binds each index once, before
    // anything is registered; an index never bound holds nothing.
    void TrackBoundaries(BoundaryTree& tree, const BlockPool& device_pool, const BlockPool* host_pool,
                         const BlockPool* disk_pool, bool state, bool closed) {
        const auto bind = [&](const BlockPool& pool, CacheTier tier) {
            CacheEntries& cache_index = cacheEntries(pool);
            _assert(cache_index.boundary_tree == nullptr && cache_index.entries.empty(),
                    "an index tier binds its boundary tree once, before anything is registered");
            cache_index.boundary_tree = &tree;
            cache_index.boundary_entry_kind = BoundaryTree::EntryKind{.tier = tier, .state = state, .closed = closed};
        };
        bind(device_pool, CacheTier::kDevice);
        if (host_pool != nullptr) {
            bind(*host_pool, CacheTier::kHost);
        }
        if (disk_pool != nullptr) {
            bind(*disk_pool, CacheTier::kDisk);
        }
    }

    // Keeps ParentEntries (and for packing > 1, an ordered parent index with
    // lazy suspension of pinned and partially-unpublished parents) for every
    // LCM parent of `pool`'s tier from now on. Every hit pays to maintain
    // them, so CacheStore tracks only the tiers whose evictions read them,
    // before anything is registered there.
    void TrackParentEntries(BlockPool& pool) {
        _assert(!pool.IsL1MappedHostGroup(group_id_), "L1 mapped host groups do not track LCM parent entries");
        CacheEntries& cache_index = cacheEntries(pool);
        _assert(cache_index.parent_entries.empty() && cache_index.entries.empty(),
                "an index tier tracks its parents once, before anything is registered");
        const std::size_t parent_slots = static_cast<std::size_t>(pool.NumLcmBlocks()) + 1;
        cache_index.parent_entries.resize(parent_slots);
        if (pool.Packing(group_id_) > 1) {
            cache_index.parent_eviction_order.Enable(pool, group_id_, cache_index.parent_entries);
        }
    }

    // Stops tracking `pool`'s parents, before anything is registered there.
    void UntrackParentEntries(const BlockPool& pool) {
        CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr) {
            return;
        }
        _assert(cache_index->entries.empty(), "an index tier stops tracking its parents before anything is registered");
        cache_index->parent_eviction_order.Disable();
        // Assigning {} would keep the storage.
        std::vector<ParentEntries>{}.swap(cache_index->parent_entries);
    }

    // ParentEntries indexed by LCM block id; empty for a tier that does not
    // track them.
    std::span<const ParentEntries> EntriesByParent(const BlockPool& pool) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        return cache_index == nullptr ? std::span<const ParentEntries>{} : cache_index->parent_entries;
    }

    // Registers block_ref under key. If key already has a canonical block,
    // block_ref is replaced with a reference to that block.
    void Register(const BlockPool& pool, CacheBlockRef& block_ref, const CacheKey& key, std::uint64_t access_epoch,
                  std::int32_t logical_block_index, CacheBoundaryKind boundary_kind,
                  std::vector<std::pair<CacheKey, CacheBlockRef>>* newly_cached, SessionCacheOwner session) {
        _assert(block_ref && block_ref.IsOwnedBy(pool), "cache block must belong to the target pool");
        _assert(pool.BoundGroup(block_ref->Location().lcm_block_id) == group_id_,
                "cache block must belong to the prefix index group");
        validateKey(key);
        CacheEntries& cache_index = cacheEntries(pool);
        CacheEntryIterator existing_it = findEntry(cache_index, block_ref->Location());
        if (existing_it != cache_index.entries.end()) {
            _assert(existing_it->key == key, "one cache block location cannot change cache key");
            if (existing_it->boundary_kind < boundary_kind) {
                existing_it->boundary_kind = boundary_kind;
            }
            mergeSession(*existing_it, session);
            touchEntry(cache_index, *existing_it, access_epoch);
            return;
        }
        // One key lookup finds the canonical entry or indexes a new one,
        // created with its key; a throw on the way leaves neither.
        const auto [entry_it, inserted] = cache_index.by_key.FindOrInsert(key, [&] {
            _assert(!block_ref.HasPinnedCounterBinding(), "a cache block can belong to at most one PrefixCacheIndex");
            return cache_index.entries.emplace(cache_index.entries.end(), key);
        });
        if (!inserted) {
            if (entry_it->boundary_kind < boundary_kind) {
                entry_it->boundary_kind = boundary_kind;
            }
            mergeSession(*entry_it, session);
            touchEntry(cache_index, *entry_it, access_epoch);
            block_ref = entry_it->block_ref;
            return;
        }

        ++cache_index.membership;
        CacheEntry& entry = *entry_it;
        entry.block_ref = block_ref;
        entry.last_access_epoch = session && session->demoted ? 0 : access_epoch;
        entry.logical_block_index = logical_block_index;
        entry.boundary_kind = boundary_kind;
        entry.max_access_epoch = access_epoch;
        entry.session = std::move(session);
        cache_index.by_location.Set(entry_it->block_ref->Location(), entry_it);
        countInParent(cache_index, pool, entry_it->block_ref->Location(), entry.last_access_epoch);
        entry.available_order.Insert(cache_index.available_order, evictionOrder(entry), entry_it);
        if (cache_index.boundary_tree != nullptr) {
            // The tree keys its nodes by content hash alone.
            _assert(key.namespace_id == kDefaultCacheNamespaceId, "a tracked boundary lies in the default namespace");
            entry_it->boundary =
                cache_index.boundary_tree->HoldEntry(key.content_hash, cache_index.boundary_entry_kind);
            if (cache_index.boundary_entry_kind.tier == CacheTier::kDevice &&
                cache_index.boundary_tree->RanksDeviceSegments()) {
                entry.boundary.node().AttachDeviceMember({.block = &entry.block_ref,
                                                          .epoch = &entry.last_access_epoch,
                                                          .position_rank = -std::max(entry.logical_block_index, 0),
                                                          .group_id = key.group_id,
                                                          .page_offset = key.page_offset});
                entry.ranked_device_member = true;
            }
        }
        if (cache_index.boundary_tree && cache_index.boundary_entry_kind.state) {
            entry.checkpoints = cache_index.boundary_tree->GdsCheckpoints();
            if (entry.checkpoints && cache_index.boundary_entry_kind.tier == CacheTier::kDevice) {
                entry.use_observer.Observe(entry.block_ref, recordCheckpointRelease, &entry);
            }
        }
        linkCommonEntry(cache_index, entry_it);
        linkDiskCommonEntry(cache_index, entry_it);
        if (cache_index.boundary_tree != nullptr && cache_index.boundary_entry_kind.tier == CacheTier::kHost &&
            cache_index.boundary_entry_kind.state && key.page_offset == 0 &&
            cache_index.boundary_tree->RanksHostStateSegments()) {
            entry.boundary.node().AttachHostStateMember({.block = &entry.block_ref,
                                                         .epoch = &entry.last_access_epoch,
                                                         .demoted = &entry.demoted,
                                                         .group_id = key.group_id,
                                                         .on_disk = entry.disk_peer != nullptr});
            entry.ranked_host_state_member = true;
        }
        std::int32_t* parent_pinned_counter = nullptr;
        if (!cache_index.pinned_by_parent.empty()) {
            const auto lcm_id = static_cast<std::size_t>(entry.block_ref->Location().lcm_block_id);
            parent_pinned_counter = &cache_index.pinned_by_parent[lcm_id];
        }
        entry.pin_binding.Bind(entry.block_ref, &cache_index.pinned_entries, entry.boundary.HostPinnedCounter(),
                               parent_pinned_counter);
        if (cache_index.boundary_tree) {
            if (auto* sink = cache_index.boundary_tree->PrefixMutations()) {
                const bool is_dem = entry.demoted || (entry.session && entry.session->demoted);
                sink->Emit(PrefixMutationEvent{
                    .kind = PrefixMutationKind::kEntryRegister,
                    .tier = cache_index.boundary_entry_kind.tier,
                    .flag = is_dem,
                    .key = key,
                });
            }
        }
        if (newly_cached != nullptr) {
            newly_cached->emplace_back(key, block_ref);
        }
    }

    // Registers blocks[j] under keys[j]. blocks is the caller's own storage
    // (GroupAllocator::BlocksToPublish for a request table): a block that
    // dedupes against an existing canonical entry is replaced in place.
    // first_logical_block is the logical prefix position of blocks[0].
    void RegisterFullBlocks(const BlockPool& pool, std::span<CacheBlockRef> blocks, std::span<const CacheKey> keys,
                            std::uint64_t access_epoch, std::int32_t first_logical_block,
                            CacheBoundaryKind boundary_kind,
                            std::vector<std::pair<CacheKey, CacheBlockRef>>* newly_cached,
                            const SessionCacheOwner& session) {
        _assert(first_logical_block >= 0, "first_logical_block must be >= 0");
        _assert(blocks.size() == keys.size(), "one key per published block");
        for (std::size_t j = 0; j < keys.size(); ++j) {
            CacheBlockRef& block_ref = blocks[j];
            if (!block_ref) {
                continue;
            }
            Register(pool, block_ref, keys[j], access_epoch, first_logical_block + static_cast<std::int32_t>(j),
                     boundary_kind, newly_cached, session);
        }
    }

    bool Contains(const BlockPool& pool, const CacheKey& key) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        return cache_index != nullptr && findEntry(*cache_index, key) != cache_index->entries.end();
    }
    std::optional<CacheBlockLocation> LocationOf(const BlockPool& pool, const CacheKey& key) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr) return std::nullopt;
        const auto entry = findEntry(*cache_index, key);
        if (entry == cache_index->entries.end()) return std::nullopt;
        return entry->block_ref->Location();
    }
    const CacheBlock* PeekBlock(const BlockPool& pool, const CacheKey& key) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr) return nullptr;
        const auto entry = findEntry(*cache_index, key);
        return entry == cache_index->entries.end() ? nullptr : entry->block_ref.operator->();
    }
    bool Contains(const BlockPool& pool, CacheBlockLocation location) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        return cache_index != nullptr && findEntry(*cache_index, location) != cache_index->entries.end();
    }
    // Any-tier lookup that also checks identity, not just location.
    bool Contains(const CacheBlockRef& block_ref) const {
        if (!block_ref) {
            return false;
        }
        return std::ranges::any_of(cache_entries_by_pool_, [&](const auto& item) {
            const auto entry = item.second->by_location.Find(block_ref->Location());
            return entry != item.second->entries.end() && entry->block_ref == block_ref;
        });
    }

    struct CleaningRegistration {};
    class CleaningSource {
    public:
        CleaningSource() = default;
        CleaningSource(const CleaningSource&) = delete;
        CleaningSource& operator=(const CleaningSource&) = delete;
        CleaningSource(CleaningSource&&) noexcept = default;
        CleaningSource& operator=(CleaningSource&&) noexcept = default;
        const CacheBlockRef& Block() const { return block_; }
        explicit operator bool() const { return static_cast<bool>(block_); }

    private:
        friend class PrefixCacheIndex;
        CleaningSource(std::shared_ptr<const CleaningRegistration> registration, CacheBlockRef block)
            : registration_{std::move(registration)}, block_{std::move(block)} {}
        // One registration travels with exactly one source owner. Its count
        // distinguishes maintenance pins from newer request/peer use.
        std::shared_ptr<const CleaningRegistration> registration_;
        CacheBlockRef block_;
    };

    CleaningSource AcquireCleaningSource(const BlockPool& pool, const CacheKey& key) {
        auto* entries = findCacheEntries(pool);
        if (!entries) return {};
        auto entry = findEntry(*entries, key);
        if (entry == entries->entries.end()) return {};
        if (!entry->cleaning_registration) entry->cleaning_registration = std::make_shared<CleaningRegistration>();
        return CleaningSource{entry->cleaning_registration, entry->block_ref};
    }

    CacheBlockRef Find(const BlockPool& pool, const CacheKey& key) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr) {
            return {};
        }
        const ConstCacheEntryIterator entry_it = findEntry(*cache_index, key);
        if (entry_it == cache_index->entries.end()) {
            return {};
        }
        return entry_it->block_ref;
    }

    std::optional<CachedBlockSnapshot> Inspect(const BlockPool& pool, const CacheKey& key) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr) {
            return std::nullopt;
        }
        const ConstCacheEntryIterator entry_it = findEntry(*cache_index, key);
        if (entry_it == cache_index->entries.end()) {
            return std::nullopt;
        }
        return CachedBlockSnapshot{
            .location = entry_it->block_ref->Location(),
            .metadata = metadataOf(*entry_it),
            .pinned = !entry_it->block_ref.unique(),
            .has_disk_peer = entry_it->disk_peer != nullptr,
        };
    }

    ResidencySnapshot InspectResidency(const BlockPool& pool, const CacheKey& key) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr) {
            return {};
        }
        const ConstCacheEntryIterator entry_it = findEntry(*cache_index, key);
        if (entry_it == cache_index->entries.end()) {
            return {};
        }
        return ResidencySnapshot{
            .present = true,
            .pinned = !entry_it->block_ref.unique(),
            .has_disk_peer = entry_it->disk_peer != nullptr,
            .demoted = entry_it->demoted,
        };
    }

    // The key this tier publishes `block_ref` under, when the entry's block is
    // this very block (identity, not just location). A retraction asks this
    // of each data slot to decide which tier images it.
    std::optional<CacheKey> KeyOf(const BlockPool& pool, const CacheBlockRef& block_ref) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr || !block_ref) {
            return std::nullopt;
        }
        ConstCacheEntryIterator entry_it = findEntry(*cache_index, block_ref->Location());
        if (entry_it == cache_index->entries.end() || entry_it->block_ref != block_ref) {
            return std::nullopt;
        }
        return entry_it->key;
    }
    // The key of the entry at `location` on this tier, if one is there.
    std::optional<CacheKey> KeyOf(const BlockPool& pool, CacheBlockLocation location) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr) {
            return std::nullopt;
        }
        ConstCacheEntryIterator entry_it = findEntry(*cache_index, location);
        if (entry_it == cache_index->entries.end()) {
            return std::nullopt;
        }
        return entry_it->key;
    }

    // The boundary-tree node held by the entry at `location` on this tier, in
    // O(1) via the location index; null when absent or unbound.
    const BoundaryTree::Node* BoundaryOf(const BlockPool& pool, CacheBlockLocation location) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr) {
            return nullptr;
        }
        ConstCacheEntryIterator entry_it = findEntry(*cache_index, location);
        if (entry_it == cache_index->entries.end() || !entry_it->boundary) {
            return nullptr;
        }
        return &entry_it->boundary.node();
    }

    // Monotonic mutation counter for entries joining, leaving, or relocating on
    // `pool`'s tier.
    std::uint64_t Membership(const BlockPool& pool) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        return cache_index == nullptr ? 0 : cache_index->membership;
    }

    void SetCleaningMinTokens(const BlockPool& pool, std::int32_t min_tokens) {
        cacheEntries(pool).cleaning_min_tokens = min_tokens;
    }

    std::uint64_t QualifyingFirstAcquires(const BlockPool& pool) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        return cache_index == nullptr ? 0 : cache_index->qualifying_first_acquires;
    }

    std::uint64_t QualifyingUndemotions(const BlockPool& pool) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        return cache_index == nullptr ? 0 : cache_index->qualifying_undemotions;
    }

    std::optional<CachedBlockMetadata> MetadataFor(const BlockPool& pool, CacheBlockLocation location) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr) {
            return std::nullopt;
        }
        ConstCacheEntryIterator entry_it = findEntry(*cache_index, location);
        if (entry_it == cache_index->entries.end()) {
            return std::nullopt;
        }
        return metadataOf(*entry_it);
    }

    // Pre-binds a traversal cursor over `pool`'s available_order without
    // inspecting owners.
    EvictionCursor MakeEvictionCursor(const BlockPool& pool) const {
        EvictionCursor cursor;
        cursor.cache_index_ = findCacheEntries(pool);
        if (cursor.cache_index_ != nullptr) {
            cursor.next_ = cursor.cache_index_->available_order.begin();
        }
        return cursor;
    }

    // Reads the next epoch from a pre-bound cursor without mutating it.
    std::optional<std::uint64_t> PeekEvictionEpoch(const EvictionCursor& cursor) const {
        if (cursor.cache_index_ == nullptr || cursor.next_ == cursor.cache_index_->available_order.end()) {
            return std::nullopt;
        }
        return cursor.next_->first.last_access_epoch;
    }

    // The next potentially evictable epoch. Entries known to be pinned have
    // already left available_order and rejoin it when their last owner leaves.
    // Reading the order key does not inspect owners or advance the cursor.
    std::optional<std::uint64_t> PeekEvictionEpoch(const BlockPool& pool, EvictionCursor& cursor) const {
        if (cursor.cache_index_ == nullptr) {
            cursor.cache_index_ = findCacheEntries(pool);
            if (cursor.cache_index_ == nullptr) {
                return std::nullopt;
            }
            cursor.next_ = cursor.cache_index_->available_order.begin();
        }
        if (cursor.next_ == cursor.cache_index_->available_order.end()) {
            return std::nullopt;
        }
        return cursor.next_->first.last_access_epoch;
    }

    // Pre-binds a traversal cursor over `pool`'s tracked packed parent order
    // (packing > 1). Returns an exhausted cursor when untracked or packing == 1.
    ParentEvictionCursor MakeParentEvictionCursor(const BlockPool& pool) const {
        ParentEvictionCursor cursor;
        cursor.cache_index_ = findCacheEntries(pool);
        if (cursor.cache_index_ != nullptr && cursor.cache_index_->parent_eviction_order.Enabled()) {
            cursor.next_ = cursor.cache_index_->parent_eviction_order.Begin();
        } else {
            cursor.cache_index_ = nullptr;
        }
        return cursor;
    }

    // Lower bound on the next packed parent's newest_access_epoch without
    // reading parent slots.
    std::optional<std::uint64_t> PeekParentEpoch(const ParentEvictionCursor& cursor) const {
        if (cursor.cache_index_ == nullptr || cursor.next_ == cursor.cache_index_->parent_eviction_order.End()) {
            return std::nullopt;
        }
        return cursor.next_->newest_access_epoch;
    }

    // Appends every fully-cached, unpinned packed parent at the next epoch
    // <= max_access_epoch, skipping and lazily suspending parents that hold
    // unpublished occupants or pinned entries. Pinned locations encountered are
    // appended to `discovered_pins` so the caller can also suspend them in
    // available_order once any live EvictionCursor over `pool` is gone.
    // Returns the loaded epoch, or nullopt if exhausted or next epoch > max_access_epoch.
    std::optional<std::uint64_t> NextParentEpoch(
        const BlockPool& pool, ParentEvictionCursor& cursor, std::uint64_t max_access_epoch,
        std::vector<EvictionCandidate>& candidates_out, std::vector<ParentCandidateSlice>& slices_out,
        std::vector<std::pair<std::uint32_t, CacheBlockLocation>>& discovered_pins) const {
        const auto next_epoch = PeekParentEpoch(cursor);
        if (!next_epoch || *next_epoch > max_access_epoch) {
            return std::nullopt;
        }
        const CacheEntries& cache_index = *cursor.cache_index_;
        const ParentEvictionOrder& parent_order = cache_index.parent_eviction_order;
        const ConstCacheEntryIterator end_it = cache_index.entries.end();
        while (cursor.next_ != parent_order.End() && cursor.next_->newest_access_epoch <= max_access_epoch) {
            const std::uint64_t epoch = cursor.next_->newest_access_epoch;
            const std::size_t initial_slices = slices_out.size();
            while (cursor.next_ != parent_order.End() && cursor.next_->newest_access_epoch == epoch) {
                const auto current = cursor.next_++;
                const std::int32_t parent_id = current->lcm_block_id;
                const std::int32_t occupied = pool.OccupiedCount(parent_id);
                const ParentEntries& parent = cache_index.parent_entries[static_cast<std::size_t>(parent_id)];
                _assert(parent.count > 0 && parent.count <= occupied,
                        "a tracked parent in parent_eviction_order holds at least one entry and at most occupied");
                if (parent.count < occupied) {
                    parent_order.SuspendUnpublished(parent_id);
                    continue;
                }
                const std::size_t first = candidates_out.size();
                std::optional<std::int32_t> pinned_slot;
                const CacheBlockRef* pinned_block = nullptr;
                cache_index.by_location.ForEachParentSlice(
                    parent_id, [&](std::int32_t base_slot, const CacheEntryIterator* slice, std::int32_t count) {
                        for (std::int32_t k = 0; k < count; ++k) {
                            const ConstCacheEntryIterator entry_it = slice[k];
                            if (entry_it == end_it) {
                                continue;
                            }
                            const CacheBlockLocation loc{.lcm_block_id = parent_id, .slot_index = base_slot + k};
                            if (!entry_it->block_ref.unique()) {
                                pinned_slot = loc.slot_index;
                                pinned_block = &entry_it->block_ref;
                                return false;
                            }
                            candidates_out.push_back(EvictionCandidate{
                                .location = loc,
                                .metadata = evictionMetadataOf(*entry_it),
                            });
                        }
                        return true;
                    });
                if (pinned_block != nullptr) {
                    candidates_out.resize(first);
                    discovered_pins.emplace_back(
                        group_id_, CacheBlockLocation{.lcm_block_id = parent_id, .slot_index = *pinned_slot});
                    parent_order.SuspendPinned(parent_id, *pinned_slot, *pinned_block);
                    continue;
                }
                const std::size_t found = candidates_out.size() - first;
                _assert(found == static_cast<std::size_t>(parent.count),
                        "every occupied slot of a fully-cached parent is indexed");
                slices_out.push_back(ParentCandidateSlice{.first = first, .count = found});
            }
            if (slices_out.size() != initial_slices) {
                return epoch;
            }
        }
        return std::nullopt;
    }

    // Resume after replaying a saved prefix of complete epochs. Seek by key:
    // a pre-scan can extract pinned nodes, invalidating a saved next iterator.
    void SeekAfterEvictionEpoch(const BlockPool& pool, EvictionCursor& cursor, std::uint64_t epoch) const {
        cursor.cache_index_ = findCacheEntries(pool);
        if (cursor.cache_index_ != nullptr) {
            cursor.next_ = cursor.cache_index_->available_order.upper_bound(EvictionOrder{
                epoch, std::numeric_limits<std::int32_t>::max(), std::numeric_limits<std::int32_t>::max()});
        }
    }

    // Appends a complete unpinned epoch, skipping fully pinned epochs up to
    // max_access_epoch. False means either exhaustion or a later epoch; Peek
    // distinguishes them. A later epoch stays unread for the next call.
    bool NextEvictionEpoch(const BlockPool& pool, EvictionCursor& cursor, std::uint64_t max_access_epoch,
                           std::vector<EvictionCandidate>& out) const {
        const auto next_epoch = PeekEvictionEpoch(pool, cursor);
        if (!next_epoch || *next_epoch > max_access_epoch) {
            return false;
        }
        auto& available = cursor.cache_index_->available_order;
        while (cursor.next_ != available.end() && cursor.next_->first.last_access_epoch <= max_access_epoch) {
            const std::uint64_t epoch = cursor.next_->first.last_access_epoch;
            const std::size_t initial_size = out.size();
            while (cursor.next_ != available.end() && cursor.next_->first.last_access_epoch == epoch) {
                const auto current = cursor.next_++;
                CacheEntry& cache_entry = *current->second;
                if (cache_entry.block_ref.unique()) {
                    // The order key holds the entry's location (EvictionOrder),
                    // so the block is read only for its owner count.
                    out.push_back(EvictionCandidate{
                        .location = {.lcm_block_id = current->first.lcm_block_id,
                                     .slot_index = current->first.slot_index},
                        .metadata = evictionMetadataOf(cache_entry),
                    });
                } else {
                    // Keep the node for allocation-free restoration when the
                    // last request/transfer owner releases this block. Ordinary
                    // temporary Find() references need no index maintenance.
                    cache_entry.available_order.Suspend();
                    cache_entry.unique_observer.Observe(cache_entry.block_ref, restoreAvailable, &cache_entry);
                }
            }
            if (out.size() != initial_size) {
                return true;
            }
        }
        return false;
    }

    // Borrowed keys and snapshots neither pin blocks nor update recency.
    // Start a fresh cursor after any index or ownership change.
    std::optional<CommonEntry> NextCommonRecentEntry(const BlockPool& source_pool, CommonCursor& cursor) const {
        if (cursor.cache_index_ == nullptr) {
            cursor.cache_index_ = findCacheEntries(source_pool);
            if (cursor.cache_index_ == nullptr) {
                return std::nullopt;
            }
            cursor.next_ = cursor.cache_index_->common_order.rbegin();
        }
        if (cursor.next_ == cursor.cache_index_->common_order.rend()) {
            return std::nullopt;
        }
        const CacheEntry& source = *(cursor.next_++)->second;
        const CacheEntry& peer = *source.common_peer;
        return CommonEntry{
            .key = &source.key,
            .source = CachedBlockSnapshot{.location = source.block_ref->Location(),
                                          .metadata = metadataOf(source),
                                          .pinned = !source.block_ref.unique(),
                                          .has_disk_peer = source.disk_peer != nullptr},
            .peer = CachedBlockSnapshot{.location = peer.block_ref->Location(),
                                        .metadata = metadataOf(peer),
                                        .pinned = !peer.block_ref.unique(),
                                        .has_disk_peer = peer.disk_peer != nullptr},
        };
    }

    std::size_t NumDiskCommonEntries(const BlockPool& host_pool) const {
        const CacheEntries* cache_index = findCacheEntries(host_pool);
        return cache_index == nullptr ? 0 : cache_index->disk_common_order.size();
    }

    std::span<const std::int32_t> DiskCommonByParent(const BlockPool& host_pool) const {
        const CacheEntries* cache_index = findCacheEntries(host_pool);
        return cache_index == nullptr ? std::span<const std::int32_t>{} : cache_index->disk_common_by_parent;
    }

    // Compact list of Host LCM parent ids currently holding >= 1 Disk-backed entry.
    std::span<const std::int32_t> DiskCommonParents(const BlockPool& host_pool) const {
        const CacheEntries* cache_index = findCacheEntries(host_pool);
        return cache_index == nullptr ? std::span<const std::int32_t>{} : cache_index->disk_common_parents;
    }

    // O(1) pinned entry count within a specific Host LCM parent (tracked when TrackDiskCommonEntries is active).
    std::int32_t PinnedInParent(const BlockPool& host_pool, std::int32_t lcm_id) const {
        const CacheEntries* cache_index = findCacheEntries(host_pool);
        if (cache_index == nullptr || lcm_id < 0 ||
            static_cast<std::size_t>(lcm_id) >= cache_index->pinned_by_parent.size()) {
            return 0;
        }
        return cache_index->pinned_by_parent[static_cast<std::size_t>(lcm_id)];
    }

    std::optional<std::uint64_t> PeekDiskCommonEpoch(const BlockPool& host_pool, DiskCommonCursor& cursor) const {
        if (cursor.cache_index_ == nullptr) {
            cursor.cache_index_ = findCacheEntries(host_pool);
            if (cursor.cache_index_ == nullptr) {
                return std::nullopt;
            }
            cursor.next_ = cursor.cache_index_->disk_common_order.begin();
        }
        if (cursor.next_ == cursor.cache_index_->disk_common_order.end()) {
            return std::nullopt;
        }
        return cursor.next_->first.last_access_epoch;
    }

    // Appends every unpinned Host/Disk-common entry at the next epoch
    // <= max_access_epoch, skipping fully pinned epochs.
    bool NextDiskCommonEpoch(const BlockPool& host_pool, DiskCommonCursor& cursor, std::uint64_t max_access_epoch,
                             std::vector<DiskCommonEntry>& out) const {
        const auto next_epoch = PeekDiskCommonEpoch(host_pool, cursor);
        if (!next_epoch || *next_epoch > max_access_epoch) {
            return false;
        }
        const auto& ordered = cursor.cache_index_->disk_common_order;
        while (cursor.next_ != ordered.end() && cursor.next_->first.last_access_epoch <= max_access_epoch) {
            const std::uint64_t epoch = cursor.next_->first.last_access_epoch;
            const std::size_t initial_size = out.size();
            while (cursor.next_ != ordered.end() && cursor.next_->first.last_access_epoch == epoch) {
                const auto current = cursor.next_++;
                const CacheEntry& cache_entry = *current->second;
                if (cache_entry.block_ref.unique()) {
                    out.push_back(DiskCommonEntry{
                        .key = &cache_entry.key,
                        .location = {.lcm_block_id = current->first.lcm_block_id,
                                     .slot_index = current->first.slot_index},
                        .last_access_epoch = epoch,
                    });
                }
            }
            if (out.size() != initial_size) {
                return true;
            }
        }
        return false;
    }

    // Visits only Host entries that also exist on Disk, without metadata copies.
    template <typename Visit>
    void ForEachDiskCommonEntryWithBoundary(const BlockPool& host_pool, const Visit& visit) const {
        const CacheEntries* cache_index = findCacheEntries(host_pool);
        if (cache_index == nullptr) {
            return;
        }
        for (const auto& [order, entry_it] : cache_index->disk_common_order) {
            const CacheEntry& entry = *entry_it;
            const BoundaryTree::Node* node = entry.boundary ? &entry.boundary.node() : nullptr;
            visit(entry.key, CacheBlockLocation{.lcm_block_id = order.lcm_block_id, .slot_index = order.slot_index},
                  !entry.block_ref.unique(), node);
        }
    }

    // Visits every indexed slot of one Host LCM parent directly via the flat
    // location table, avoiding RB-tree traversal. Stops early when `visit`
    // returns false.
    template <typename Visit>
    bool ForEachParentEntryWithBoundary(const BlockPool& host_pool, std::int32_t lcm_block_id,
                                        const Visit& visit) const {
        const CacheEntries* cache_index = findCacheEntries(host_pool);
        if (cache_index == nullptr) {
            return true;
        }
        const ConstCacheEntryIterator end_it = cache_index->entries.end();
        return cache_index->by_location.ForEachParentSlice(lcm_block_id, [&](std::int32_t base_slot,
                                                                             const CacheEntryIterator* slice,
                                                                             std::int32_t count) {
            for (std::int32_t k = 0; k < count; ++k) {
                const ConstCacheEntryIterator entry_it = slice[k];
                if (entry_it == end_it) continue;
                // Two-stage prefetch: warm CacheEntry 6 slots ahead and its
                // BoundaryTree::Node 2 slots ahead to hide L3 latency.
                if (k + 6 < count && slice[k + 6] != end_it) {
                    PrefetchObject(*slice[k + 6]);
                }
                if (k + 2 < count && slice[k + 2] != end_it && slice[k + 2]->boundary) {
                    PrefetchObject(slice[k + 2]->boundary.node());
                }
                const BoundaryTree::Node* node = entry_it->boundary ? &entry_it->boundary.node() : nullptr;
                const bool pinned = (node == nullptr || node->PinnedHostEntries() > 0) && !entry_it->block_ref.unique();
                if (!visit(entry_it->key, CacheBlockLocation{.lcm_block_id = lcm_block_id, .slot_index = base_slot + k},
                           pinned, node)) {
                    return false;
                }
            }
            return true;
        });
    }

    // Lightweight traversal yielding residency flags without metadata/session copies.
    template <typename Visit>
    void ForEachEntryResidencyWithBoundary(const BlockPool& pool, const Visit& visit) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr) {
            return;
        }
        for (const CacheEntry& entry : cache_index->entries) {
            const BoundaryTree::Node* node = entry.boundary ? &entry.boundary.node() : nullptr;
            visit(entry.key, entry.block_ref->Location(),
                  ResidencySnapshot{.present = true,
                                    .pinned = !entry.block_ref.unique(),
                                    .has_disk_peer = entry.disk_peer != nullptr,
                                    .demoted = entry.demoted},
                  node);
        }
    }

    // Visit all entries without ordering or filtering ownership. Borrowed
    // keys and snapshots neither pin blocks nor touch recency. The visitor
    // must not mutate this index or block ownership during traversal.
    template <typename Visit>
    void ForEachEntry(const BlockPool& pool, const Visit& visit) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr) {
            return;
        }
        for (const CacheEntry& entry : cache_index->entries) {
            visit(entry.key, CachedBlockSnapshot{.location = entry.block_ref->Location(),
                                                 .metadata = metadataOf(entry),
                                                 .pinned = !entry.block_ref.unique(),
                                                 .has_disk_peer = entry.disk_peer != nullptr});
        }
    }

    // Same as ForEachEntry, also passing the entry's bound BoundaryTree node
    // (null if unbound) so callers can inspect tier residency without hashing.
    template <typename Visit>
    void ForEachEntryWithBoundary(const BlockPool& pool, const Visit& visit) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr) {
            return;
        }
        for (const CacheEntry& entry : cache_index->entries) {
            const BoundaryTree::Node* node = entry.boundary ? &entry.boundary.node() : nullptr;
            visit(entry.key,
                  CachedBlockSnapshot{.location = entry.block_ref->Location(),
                                      .metadata = metadataOf(entry),
                                      .pinned = !entry.block_ref.unique(),
                                      .has_disk_peer = entry.disk_peer != nullptr},
                  node);
        }
    }

    // Same as ForEachEntry, stopping as soon as `visit` returns false.
    template <typename Visit>
    bool ForEachEntryUntil(const BlockPool& pool, const Visit& visit) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr) {
            return true;
        }
        for (const CacheEntry& entry : cache_index->entries) {
            if (!visit(entry.key, CachedBlockSnapshot{.location = entry.block_ref->Location(),
                                                      .metadata = metadataOf(entry),
                                                      .pinned = !entry.block_ref.unique(),
                                                      .has_disk_peer = entry.disk_peer != nullptr})) {
                return false;
            }
        }
        return true;
    }

    // Maintenance inspection only: borrowing neither pins the block nor
    // changes ownership. The visitor must not mutate this index or its refs.
    template <typename Visit>
    void ForEachBlockRef(const BlockPool& pool, const Visit& visit) const {
        const CacheEntries* entries = findCacheEntries(pool);
        if (entries == nullptr) return;
        for (const CacheEntry& entry : entries->entries) visit(entry.block_ref);
    }

    // Forget reuse metadata, including pinned entries, without revoking their
    // external owners. A caller must first establish which live refs may remain.
    // eraseEntry also unlinks observers, peer indexes and boundary-tree holds.
    void Invalidate(const BlockPool& pool) {
        CacheEntries* entries = findCacheEntries(pool);
        if (entries == nullptr) return;
        while (!entries->entries.empty()) eraseEntry(*entries, entries->entries.begin());
    }

    std::int32_t NumEntries(const BlockPool& pool) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        return cache_index == nullptr ? 0 : static_cast<std::int32_t>(cache_index->entries.size());
    }
    // O(1) across all tiers: maintained directly on CacheBlockControl's
    // 1 <-> 2 ownership transitions.
    std::int32_t NumPinnedEntries(const BlockPool& pool) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr) {
            return 0;
        }
#ifndef NDEBUG
        _assert(cache_index->pinned_entries == countPinnedEntriesExact(*cache_index),
                "tracked pinned entry count drifted from the tier's owners");
#endif
        return cache_index->pinned_entries;
    }

    // An upper bound: traversal removes pinned entries lazily, and ownership
    // notifications restore an entry as soon as it becomes unpinned again.
    // This can overestimate eviction capacity, never underestimate it.
    std::size_t PotentiallyEvictableEntries(const BlockPool& pool) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        return cache_index == nullptr ? 0 : cache_index->available_order.size();
    }

    // Every unpinned entry of one tier, in no particular order. Callers that
    // only want the oldest few should use NextEvictionEpoch() instead; this is
    // for the ones that genuinely need the whole set. The metadata rides along
    // because recovering it afterwards would cost a lookup per entry.
    std::vector<EvictionCandidate> EvictableCandidates(const BlockPool& pool) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr) {
            return {};
        }
        std::vector<EvictionCandidate> candidates;
        candidates.reserve(cache_index->entries.size());
        for (const CacheEntry& cache_entry : cache_index->entries) {
            if (cache_entry.block_ref.unique()) {
                candidates.push_back(EvictionCandidate{
                    .location = cache_entry.block_ref->Location(),
                    .metadata = evictionMetadataOf(cache_entry),
                });
            }
        }
        return candidates;
    }

    // Adjust LRU only. Active requests and transfers keep their references;
    // shared or untagged prefixes keep their existing eviction order.
    std::size_t DemoteSession(const BlockPool& pool, const SessionCacheOwner& session) {
        return DemoteSessions(pool, {session.get()});
    }
    std::size_t DemoteSessions(const BlockPool& pool, const std::unordered_set<const SessionCacheTag*>& sessions) {
        CacheEntries* cache_index = findCacheEntries(pool);
        if (!cache_index) return 0;
        std::size_t changed = 0;
        for (auto it = cache_index->entries.begin(); it != cache_index->entries.end(); ++it) {
            if (!it->session || !sessions.contains(it->session.get()) || !it->block_ref.unique() ||
                it->last_access_epoch == 0) {
                continue;
            }
            touchEntry(*cache_index, *it, 0);
            if (cache_index->boundary_tree) {
                if (auto* sink = cache_index->boundary_tree->PrefixMutations()) {
                    sink->Emit(PrefixMutationEvent{
                        .kind = PrefixMutationKind::kEntryDemote,
                        .tier = cache_index->boundary_entry_kind.tier,
                        .flag = true,
                        .key = it->key,
                    });
                }
            }
            ++changed;
        }
        return changed;
    }

    // Dates key's entry back to `epoch`, never forward, marks it demoted
    // (CachedBlockMetadata::demoted) and forgets its acquisition
    // (CacheCoordinator::DemoteEntries); an entry a session's demotion dated
    // there already is marked too. False when the tier does not cache key, the
    // entry is demoted already or older than `epoch`, or anything holds its
    // block beyond the index and the write_back_holds references of an
    // eviction write-back that publishes into this very entry. A later hit,
    // touch or republication dates it forward again and ends the demotion.
    bool Demote(const BlockPool& pool, const CacheKey& key, std::uint64_t epoch, std::uint32_t write_back_holds) {
        CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr) {
            return false;
        }
        const CacheEntryIterator entry_it = findEntry(*cache_index, key);
        if (entry_it == cache_index->entries.end()) return false;
        const auto cleaning_holds =
            entry_it->cleaning_registration ? entry_it->cleaning_registration.use_count() - 1 : 0;
        if (entry_it->demoted || entry_it->last_access_epoch < epoch ||
            entry_it->block_ref.use_count() > std::uint64_t{1} + write_back_holds + cleaning_holds) {
            return false;
        }
        markDemoted(*cache_index, entry_it, epoch);
        return true;
    }

    // Marks key's entry demoted, as Demote does, when it carries `epoch`
    // already, whatever holds it: an eviction write-back publishes a copy a
    // demotion reached on its way (HostCache::CacheHostBlock).
    void MarkDemoted(const BlockPool& pool, const CacheKey& key, std::uint64_t epoch) {
        CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr) {
            return;
        }
        const CacheEntryIterator entry_it = findEntry(*cache_index, key);
        if (entry_it != cache_index->entries.end() && entry_it->last_access_epoch == epoch) {
            markDemoted(*cache_index, entry_it, epoch);
        }
    }

    // The key of the entry at `location` when Evict would take it: the index
    // is its block's only owner.
    std::optional<CacheKey> UnpinnedKeyAt(const BlockPool& pool, CacheBlockLocation location) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr) {
            return std::nullopt;
        }
        const ConstCacheEntryIterator entry_it = findEntry(*cache_index, location);
        if (entry_it == cache_index->entries.end() || !entry_it->block_ref.unique()) {
            return std::nullopt;
        }
        return entry_it->key;
    }

    // The entry at `location` as an epoch traversal reports it
    // (NextEvictionEpoch), when Evict would take it.
    std::optional<EvictionCandidate> UnpinnedCandidateAt(const BlockPool& pool, CacheBlockLocation location) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr) {
            return std::nullopt;
        }
        const ConstCacheEntryIterator entry_it = findEntry(*cache_index, location);
        if (entry_it == cache_index->entries.end() || !entry_it->block_ref.unique()) {
            return std::nullopt;
        }
        return EvictionCandidate{.location = location, .metadata = evictionMetadataOf(*entry_it)};
    }

    // Suspends a pinned entry from available_order (mirroring
    // NextEvictionEpoch). Call only when no EvictionCursor over `pool` is live,
    // since suspending extracts the entry's node from available_order.
    void SuspendPinnedAt(const BlockPool& pool, CacheBlockLocation location) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr) {
            return;
        }
        const CacheEntryIterator entry_it = cache_index->by_location.Find(location);
        if (entry_it == cache_index->entries.end() || entry_it->block_ref.unique()) {
            return;
        }
        if (!entry_it->available_order.Suspended()) {
            entry_it->available_order.Suspend();
            entry_it->unique_observer.Observe(entry_it->block_ref, restoreAvailable, &*entry_it);
        }
    }

    std::optional<CacheKey> Evict(const BlockPool& pool, CacheBlockLocation location) {
        EvictableEntry evictable = FindEvictable(pool, location);
        if (!evictable) {
            return std::nullopt;
        }
        return Evict(std::move(evictable));
    }

    // I/O invalidation removes discoverability immediately. Existing owners
    // retain the physical block until their operation retires.
    bool Invalidate(const BlockPool& pool, const CacheKey& key) {
        auto* entries = findCacheEntries(pool);
        if (!entries) return false;
        auto entry = findEntry(*entries, key);
        if (entry == entries->entries.end()) return false;
        eraseEntry(*entries, entry);
        return true;
    }

    // The entry at `location` when Evict may take it, located and checked
    // with one lookup; an empty handle when there is none or it is pinned.
    // A caller reads what the entry's eviction records -- key, metadata, the
    // tree node still counting it -- before the entry leaves.
    EvictableEntry FindEvictable(const BlockPool& pool, CacheBlockLocation location) {
        CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr) {
            return EvictableEntry{};
        }
        const CacheEntryIterator entry_it = findEntry(*cache_index, location);
        if (entry_it == cache_index->entries.end() || !entry_it->block_ref.unique()) {
            return EvictableEntry{};
        }
        return EvictableEntry{*cache_index, entry_it};
    }

    // Takes the entry `evictable` found out of the index and leaves the
    // handle empty. The returned key owns its bytes. A handle that no longer
    // vouches for its entry aborts instead of throwing: the caller may have
    // recorded this eviction (counters, a write-back member) already, and a
    // throw would leave that record for an entry still indexed.
    CacheKey Evict(EvictableEntry&& evictable) {
        FatalCheck(evictable.cache_index_ != nullptr, "an empty eviction handle has no entry");
        FatalCheck(evictable.cache_index_->membership == evictable.membership_,
                   "an eviction handle outlived a change to its tier");
        const CacheEntry& entry = *evictable.entry_;
        FatalCheck(entry.block_ref.unique(), "an evictable entry stays unpinned until it is evicted");
        CacheKey key = entry.key;
        eraseEntry(*evictable.cache_index_, evictable.entry_);
        evictable.cache_index_ = nullptr;
        return key;
    }

    // A hint for evicting entries of `pool`'s tier later, in three stages,
    // one victim each, issued furthest ahead first so that each stage reads
    // only lines an earlier call prefetched: for `slot`, its slot in the
    // location index; for `entry`, the entry found there; for `removal`, what
    // removing the entry found there touches beyond it -- its key's slot, its
    // block's control, its order nodes, and its boundary-tree node with that
    // node's slot. A null location skips its stage. Changes nothing. Each
    // stage finds its entry afresh and reads only that live entry and what it
    // holds, so an entry evicted in between, or never indexed, is skipped;
    // nothing is kept across calls.
    void PrefetchEvictions(const BlockPool& pool, const CacheBlockLocation* slot, const CacheBlockLocation* entry,
                           const CacheBlockLocation* removal) const noexcept {
        const CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr) return;
        if (slot != nullptr) cache_index->by_location.Prefetch(*slot);
        if (entry != nullptr) {
            const ConstCacheEntryIterator entry_it = findEntry(*cache_index, *entry);
            if (entry_it != cache_index->entries.end()) PrefetchObject(*entry_it);
        }
        if (removal == nullptr) return;
        const ConstCacheEntryIterator entry_it = findEntry(*cache_index, *removal);
        if (entry_it == cache_index->entries.end()) return;
        cache_index->by_key.Prefetch(entry_it->key);
        entry_it->block_ref.Prefetch();
        entry_it->available_order.Prefetch();
        entry_it->common_order.Prefetch();
        entry_it->disk_common_order.Prefetch();
        if (cache_index->boundary_tree != nullptr) {
            cache_index->boundary_tree->PrefetchRelease(entry_it->boundary, entry_it->key.content_hash);
        }
    }

    // Moves the entry at `from` onto `to`, a block of the same tier the caller
    // acquired for a copy of the entry's block: a lone request's compaction
    // (LoneRequestAdmission::Compact), which keeps the bucket. The
    // entry keeps its key, epochs, logical block index, boundary kind,
    // session, acquisition and demotion marks, pairing and its hold on the
    // boundary-tree node -- nothing a hash, KV event or checkpoint depends on
    // changes -- and only its block, location and place in the orders
    // follow. It is pinned while the caller's reference to `to` lives; the
    // old block is the caller's to release.
    void Relocate(const BlockPool& pool, CacheBlockLocation from, const CacheBlockRef& to) {
        _assert(to && to.IsOwnedBy(pool), "the destination block must belong to the entry's pool");
        _assert(pool.BoundGroup(to->Location().lcm_block_id) == group_id_,
                "the destination block must belong to the prefix index group");
        CacheEntries* cache_index = findCacheEntries(pool);
        _assert(cache_index != nullptr, "a moved block is indexed on its tier");
        CacheEntryIterator entry_it = findEntry(*cache_index, from);
        _assert(entry_it != cache_index->entries.end(), "a moved block is indexed at its location");
        _assert(findEntry(*cache_index, to->Location()) == cache_index->entries.end(),
                "an entry moves onto an unindexed location");
        _assert(!to.HasPinnedCounterBinding(), "a relocation destination block cannot already be indexed");
        // Counted before the move, so that a throw below cannot leave an
        // eviction handle vouching for a moved entry.
        ++cache_index->membership;
        // The pin watch, if any, follows the block (restored below).
        cache_index->by_location.Set(to->Location(), entry_it);
        if (entry_it->ranked_host_state_member) {
            entry_it->boundary.node().OnHostStateBlockWillChange(entry_it->block_ref);
        }
        entry_it->unique_observer.Reset();
        entry_it->use_observer.Reset();
        entry_it->pin_binding.Reset();
        if (cache_index->parent_eviction_order.HasSuspended()) [[unlikely]] {
            cache_index->parent_eviction_order.OnSlotRemoved(from.lcm_block_id, from.slot_index);
        }
        cache_index->by_location.Erase(from);
        if (entry_it->disk_common_order.Registered() && to->Location().lcm_block_id != from.lcm_block_id) {
            decDiskCommonParent(*cache_index, from.lcm_block_id);
            incDiskCommonParent(*cache_index, to->Location().lcm_block_id);
        }
        // Keep the old ref alive until parent counts update so Release() sees
        // the post-move count, matching eraseEntry().
        CacheBlockRef displaced = std::exchange(entry_it->block_ref, to);
        std::int32_t* parent_pinned_counter = nullptr;
        if (!cache_index->pinned_by_parent.empty()) {
            parent_pinned_counter =
                &cache_index->pinned_by_parent[static_cast<std::size_t>(to->Location().lcm_block_id)];
        }
        entry_it->pin_binding.Bind(entry_it->block_ref, &cache_index->pinned_entries,
                                   entry_it->boundary.HostPinnedCounter(), parent_pinned_counter);
        if (entry_it->checkpoints) {
            entry_it->use_observer.Observe(entry_it->block_ref, recordCheckpointRelease, &*entry_it);
        }
        reorderEntry(*entry_it);
        if (to->Location().lcm_block_id != from.lcm_block_id) {
            uncountInParent(*cache_index, from, entry_it->last_access_epoch);
            countInParent(*cache_index, pool, to->Location(), entry_it->last_access_epoch);
        }
        if (entry_it->available_order.Suspended()) {
            entry_it->unique_observer.Observe(entry_it->block_ref, restoreAvailable, &*entry_it);
        }
    }

    // True when every occupied child of the LCM parent is an unpinned entry of
    // this index, i.e. evicting the parent loses only reusable cache.
    bool ParentIsFullyEvictable(const BlockPool& pool, std::int32_t lcm_block_id,
                                std::int32_t cache_blocks_per_lcm_block) const {
        if (pool.OccupiedCount(lcm_block_id) == 0) {
            return false;
        }
        const CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr) {
            return false;
        }
        for (std::int32_t slot = 0; slot < cache_blocks_per_lcm_block; ++slot) {
            const CacheBlockLocation location{.lcm_block_id = lcm_block_id, .slot_index = slot};
            if (!pool.IsOccupied(location)) {
                continue;
            }
            ConstCacheEntryIterator entry_it = findEntry(*cache_index, location);
            if (entry_it == cache_index->entries.end() || !entry_it->block_ref.unique()) {
                return false;
            }
        }
        return true;
    }

    // Pins the probed hits: marks them acquired at access_epoch and returns
    // owning references aligned with probe.hits.
    PrefixMatch AcquireMatched(const BlockPool& pool, std::span<const CacheKey> keys, std::int32_t begin_block,
                               const GroupPrefixProbe& probe, std::uint64_t access_epoch,
                               const SessionCacheOwner& session) {
        return AcquireMatchedAndTouch(pool, keys, begin_block, probe, access_epoch, session,
                                      /*refresh_pool=*/nullptr);
    }

    // Pin the matched blocks and refresh any copies in refresh_pool without
    // pinning them. A tracked pair provides the copy directly. Other groups
    // look it up by key, as they do on publication.
    PrefixMatch AcquireMatchedAndTouch(const BlockPool& pool, std::span<const CacheKey> keys, std::int32_t begin_block,
                                       const GroupPrefixProbe& probe, std::uint64_t access_epoch,
                                       const SessionCacheOwner& session, const BlockPool* refresh_pool) {
        _assert(begin_block >= 0 && static_cast<std::size_t>(begin_block) + probe.hits.size() <= keys.size(),
                "matched block range is out of bounds");
        PrefixMatch match;
        match.blocks.resize(probe.hits.size());
        CacheEntries* cache_index = findCacheEntries(pool);
        CacheEntries* refresh = refresh_pool ? findCacheEntries(*refresh_pool) : nullptr;
        const bool paired =
            refresh && cache_index && cache_index->common_source && cache_index->common_peer.entries == refresh;
        for (std::size_t i = 0; i < probe.hits.size(); ++i) {
            if (probe.hits[i] == 0) {
                continue;
            }
            _assert(cache_index != nullptr, "cached pool disappeared between match probe and acquisition");
            CacheEntryIterator entry_it =
                findMatchedEntry(*cache_index, pool, keys[static_cast<std::size_t>(begin_block) + i], probe, i);
            _assert(entry_it != cache_index->entries.end(),
                    "cached block disappeared between match probe and acquisition");
            // The returned RAII owner pins the block. As for Find(), traversal
            // suspends its order node only if it actually reaches this entry.
            match.blocks[i] = entry_it->block_ref;
            if (!entry_it->was_acquired) {
                entry_it->was_acquired = true;
                const std::int32_t btokens = entry_it->boundary ? entry_it->boundary.node().boundary_tokens : 0;
                if (btokens <= 0 || btokens >= cache_index->cleaning_min_tokens) {
                    ++cache_index->qualifying_first_acquires;
                }
            }
            recordCheckpointUse(*entry_it, CheckpointUseEvent::Cause::kAcquire);
            mergeSession(*entry_it, session);
            touchEntry(*cache_index, *entry_it, access_epoch);
            if (paired && entry_it->common_peer) {
                CacheEntry& peer = *entry_it->common_peer;
                mergeSession(peer, session);
                touchEntry(*refresh, peer, std::max(peer.last_access_epoch, access_epoch));
            }
        }
        if (refresh && !paired) {
            TouchExisting(*refresh_pool, keys.subspan(static_cast<std::size_t>(begin_block)), match.blocks,
                          access_epoch, session);
        }
        return match;
    }

    // A committed peer export owns the exact source block when calling this.
    // Publication's TouchExisting is deliberately separate from real reuse.
    void RecordUseExisting(const BlockPool& pool, const CacheKey& key) {
        CacheEntries* entries = findCacheEntries(pool);
        if (!entries) return;
        auto entry = findEntry(*entries, key);
        if (entry != entries->entries.end()) recordCheckpointUse(*entry, CheckpointUseEvent::Cause::kPeerUse);
    }

    // Present source blocks refresh matching entries without pinning or inserting them.
    // Reuse by another or untagged owner also clears exclusivity on this tier.
    void TouchExisting(const BlockPool& pool, std::span<const CacheKey> keys, std::span<const CacheBlockRef> blocks,
                       std::uint64_t access_epoch, const SessionCacheOwner& session) {
        _assert(blocks.size() <= keys.size(), "source block span exceeds key span");
        CacheEntries* entries = findCacheEntries(pool);
        if (entries == nullptr) {
            return;
        }
        for (std::size_t i = 0; i < blocks.size(); ++i) {
            if (!blocks[i]) {
                continue;
            }
            auto entry = findEntry(*entries, keys[i]);
            if (entry != entries->entries.end()) {
                mergeSession(*entry, session);
                touchEntry(*entries, *entry, std::max(entry->last_access_epoch, access_epoch));
            }
        }
    }

    std::vector<CacheBlockLocation> MatchedLocations(const BlockPool& pool, std::span<const CacheKey> keys,
                                                     std::int32_t begin_block, const GroupPrefixProbe& probe) const {
        _assert(begin_block >= 0 && static_cast<std::size_t>(begin_block) + probe.hits.size() <= keys.size(),
                "matched block range is out of bounds");
        std::vector<CacheBlockLocation> locations;
        locations.reserve(static_cast<std::size_t>(std::ranges::count(probe.hits, std::uint8_t{1})));
        const CacheEntries* cache_index = findCacheEntries(pool);
        for (std::size_t i = 0; i < probe.hits.size(); ++i) {
            if (probe.hits[i] == 0) {
                continue;
            }
            _assert(cache_index != nullptr, "cached pool disappeared between match probes");
            const auto entry_it =
                findMatchedEntry(*cache_index, pool, keys[static_cast<std::size_t>(begin_block) + i], probe, i);
            _assert(entry_it != cache_index->entries.end(), "cached block disappeared between match probes");
            locations.push_back(entry_it->block_ref->Location());
        }
        return locations;
    }

private:
    struct CacheEntry {
        explicit CacheEntry(const CacheKey& key) : key{key} {}
        ~CacheEntry() {
            if (ranked_device_member) boundary.node().DetachDeviceMember(block_ref);
            if (ranked_host_state_member) boundary.node().DetachHostStateMember(block_ref);
        }

        // The entry's key in by_key, fixed for its lifetime.
        const CacheKey key;
        CacheBlockRef block_ref;
        // The entry's claim on the boundary-tree node of its hash, in a bound
        // index (TrackBoundaries): kept next to block_ref so parent scans hit
        // both in the same cache line.
        BoundaryTree::Hold boundary;
        std::uint64_t last_access_epoch{0};
        // Position in the request's logical prefix. Host-only entries may not
        // have a device-table position yet.
        std::int32_t logical_block_index{-1};
        CacheBoundaryKind boundary_kind{CacheBoundaryKind::kChunk};
        // Set only after a successful request admission acquires this entry.
        bool was_acquired{false};
        // See CachedBlockMetadata::demoted.
        bool demoted{false};
        // The registration borrows the block and boundary this entry already owns.
        bool ranked_device_member{false};
        bool ranked_host_state_member{false};
        // See CachedBlockMetadata::max_access_epoch.
        std::uint64_t max_access_epoch{0};
        SuspendableOrderRegistration available_order;
        OrderRegistration common_order;
        OrderRegistration disk_common_order;
        // Cancel callbacks before either registration or the block is destroyed.
        CacheBlockUniqueObserver unique_observer;
        CheckpointTree* checkpoints{nullptr};
        CacheBlockUniqueObserver use_observer;
        CacheEntry* common_peer{nullptr};
        CacheEntry* disk_peer{nullptr};
        SessionCacheOwner session;
        // Declared after `block_ref` and `boundary` so destruction unbinds
        // pinned counters before either the block or boundary node is released.
        CacheBlockPinnedCounterBinding pin_binding;
        std::shared_ptr<const CleaningRegistration> cleaning_registration;
    };

    static void mergeSession(CacheEntry& entry, const SessionCacheOwner& session) {
        if (entry.session != session) entry.session.reset();
    }

    struct EntryKey {
        const CacheKey& operator()(CacheEntryIterator entry) const noexcept { return entry->key; }
    };

    // Packed-parent eviction order (packing > 1): keeps active parents sorted
    // by newest_access_epoch, lazily suspending pinned or partially-unpublished
    // parents during traversal and restoring them via RAII callbacks.
    class ParentEvictionOrder {
    public:
        ParentEvictionOrder() = default;
        ParentEvictionOrder(const ParentEvictionOrder&) = delete;
        ParentEvictionOrder& operator=(const ParentEvictionOrder&) = delete;
        ParentEvictionOrder(ParentEvictionOrder&&) = delete;
        ParentEvictionOrder& operator=(ParentEvictionOrder&&) = delete;

        void Enable(BlockPool& pool, std::uint32_t group_id, const std::vector<ParentEntries>& parent_entries) {
            parent_entries_ = &parent_entries;
            const BlockPool::LocationParentRange parents = pool.LocationParents(group_id);
            by_parent_.emplace(/*packing=*/1, parents.count,
                               Registration{.position = order_.end(), .suspended = nullptr}, parents.first);
            release_hook_.Bind(pool, group_id, onParentSlotReleased, this);
        }

        void Disable() noexcept {
            release_hook_.Reset();
            by_parent_.reset();
            parent_entries_ = nullptr;
        }

        bool Enabled() const noexcept { return by_parent_.has_value(); }
        bool HasSuspended() const noexcept { return !suspended_.empty(); }
        ParentEvictionSet::iterator Begin() const noexcept { return order_.begin(); }
        ParentEvictionSet::iterator End() const noexcept { return order_.end(); }

        void Insert(std::int32_t parent_id, std::uint64_t epoch) {
            if (!Enabled()) {
                return;
            }
            FatalCheck(find(parent_id) == nullptr,
                       "an empty parent cannot already be indexed in parent_eviction_order");
            const auto position =
                order_.Insert(ParentEvictionKey{.newest_access_epoch = epoch, .lcm_block_id = parent_id});
            by_parent_->Set(slotOf(parent_id), Registration{.position = position, .suspended = nullptr});
        }

        void Rekey(std::int32_t parent_id, std::uint64_t new_epoch) noexcept {
            if (!Enabled()) {
                return;
            }
            Registration* reg = find(parent_id);
            FatalCheck(reg != nullptr, "a non-empty parent must be registered in parent_eviction_order");
            if (reg->suspended != nullptr) {
                reg->suspended->node.value().newest_access_epoch = new_epoch;
                return;
            }
            auto node = order_.Extract(reg->position);
            node.value().newest_access_epoch = new_epoch;
            reg->position = order_.Insert(node);
        }

        [[gnu::cold, gnu::noinline]] void Erase(std::int32_t parent_id) noexcept {
            const Registration* live = Enabled() ? find(parent_id) : nullptr;
            if (live == nullptr) {
                return;
            }
            // by_parent_ compares the stored iterator, and may free its
            // storage: drop the registration while its position is valid.
            const Registration reg = *live;
            by_parent_->Erase(slotOf(parent_id));
            if (reg.suspended != nullptr) {
                reg.suspended->pin_observer.Reset();
                suspended_.erase(reg.suspended->self);
            } else {
                order_.Erase(reg.position);
            }
        }

        void ResumeIfFullyCached(std::int32_t parent_id, const BlockPool& pool, std::int32_t cached_count) noexcept {
            if (suspended_.empty()) {
                return;
            }
            const SuspendedParent* suspended = findSuspended(parent_id);
            if (suspended != nullptr && !suspended->pinned_slot.has_value() &&
                cached_count == pool.OccupiedCount(parent_id)) {
                resume(parent_id);
            }
        }

        [[gnu::cold, gnu::noinline]] void OnSlotRemoved(std::int32_t parent_id, std::int32_t slot_index) noexcept {
            if (!Enabled()) {
                return;
            }
            const SuspendedParent* suspended = findSuspended(parent_id);
            if (suspended != nullptr && suspended->pinned_slot == slot_index) {
                resume(parent_id);
            }
        }

        // Lazy suspension during read-only eviction planning: hides parents
        // known to be blocked until their blocker leaves.
        void SuspendUnpublished(std::int32_t parent_id) const {
            suspend(parent_id, /*pinned_slot=*/std::nullopt, /*pinned_block=*/nullptr);
        }

        void SuspendPinned(std::int32_t parent_id, std::int32_t pinned_slot, const CacheBlockRef& pinned_block) const {
            suspend(parent_id, pinned_slot, &pinned_block);
        }

    private:
        struct SuspendedParent {
            const ParentEvictionOrder* owner{nullptr};
            std::int32_t lcm_block_id{0};
            std::optional<std::int32_t> pinned_slot;
            ParentEvictionSet::node_type node{};
            CacheBlockUniqueObserver pin_observer;
            std::pmr::list<SuspendedParent>::iterator self{};
        };

        // Where a non-empty parent is kept: at `position` in order_, or in
        // suspended_ with position == order_.end(). Neither means no entry.
        struct Registration {
            ParentEvictionSet::iterator position{};
            SuspendedParent* suspended{nullptr};
            bool operator==(const Registration&) const = default;
        };

        static CacheBlockLocation slotOf(std::int32_t parent_id) noexcept {
            return {.lcm_block_id = parent_id, .slot_index = 0};
        }
        Registration* find(std::int32_t parent_id) const noexcept { return by_parent_->FindLive(slotOf(parent_id)); }
        const SuspendedParent* findSuspended(std::int32_t parent_id) const noexcept {
            const Registration* reg = find(parent_id);
            return reg == nullptr ? nullptr : reg->suspended;
        }

        void suspend(std::int32_t parent_id, std::optional<std::int32_t> pinned_slot,
                     const CacheBlockRef* pinned_block) const {
            Registration* reg = find(parent_id);
            FatalCheck(reg != nullptr && reg->suspended == nullptr,
                       "only an active parent in parent_eviction_order can be suspended");
            auto it = suspended_.emplace(suspended_.end());
            SuspendedParent& suspended = *it;
            suspended.owner = this;
            suspended.lcm_block_id = parent_id;
            suspended.pinned_slot = pinned_slot;
            suspended.self = it;
            suspended.node = order_.Extract(reg->position);
            *reg = Registration{.position = order_.end(), .suspended = &suspended};
            if (pinned_block != nullptr) {
                suspended.pin_observer.Observe(*pinned_block, onPinReleased, &suspended);
            }
        }

        void resume(std::int32_t parent_id) const noexcept {
            Registration* reg = find(parent_id);
            FatalCheck(reg != nullptr && reg->suspended != nullptr, "only a suspended parent can be resumed");
            SuspendedParent* suspended = reg->suspended;
            suspended->pin_observer.Reset();
            *reg = Registration{.position = order_.Insert(suspended->node), .suspended = nullptr};
            suspended_.erase(suspended->self);
        }

        static void onPinReleased(void* context) noexcept {
            auto* suspended = static_cast<SuspendedParent*>(context);
            suspended->owner->resume(suspended->lcm_block_id);
        }

        static void onParentSlotReleased(void* context, std::int32_t parent_id,
                                         std::int32_t remaining_occupied) noexcept {
            const auto& self = *static_cast<const ParentEvictionOrder*>(context);
            if (self.suspended_.empty()) {
                return;
            }
            const SuspendedParent* suspended = self.findSuspended(parent_id);
            if (suspended != nullptr && !suspended->pinned_slot.has_value() &&
                (*self.parent_entries_)[static_cast<std::size_t>(parent_id)].count == remaining_occupied) {
                self.resume(parent_id);
            }
        }

        const std::vector<ParentEntries>* parent_entries_{nullptr};
        // Destroyed in reverse order: release_hook_ disconnects first, then
        // suspended_ unlinks pin_observers and drops extracted nodes while
        // order_ and suspended_memory_ are still alive.
        mutable FixedSlotResource suspended_memory_{SlotShape::ListNodeOf<SuspendedParent>(), 64,
                                                    std::pmr::new_delete_resource()};
        mutable HintedOrderIndex<ParentEvictionSet> order_;
        // By LCM block id; allocated in segments as parents gain their first
        // entry, so a large, mostly empty pool costs nothing up front.
        mutable std::optional<SegmentedLocationIndex<Registration>> by_parent_;
        mutable std::pmr::list<SuspendedParent> suspended_{&suspended_memory_};
        BlockPool::ParentReleaseHook release_hook_;
    };

    struct CacheEntries {
        CacheEntries(std::int32_t packing, std::int32_t parents, std::int32_t first_parent)
            : by_location{packing, parents, entries.end(), first_parent} {}
        // The entry list allocates from entry_memory, the order indices and
        // lookup tables point into the list, and cursors and common peers
        // point at this object: it never copies or moves.
        CacheEntries(const CacheEntries&) = delete;
        CacheEntries& operator=(const CacheEntries&) = delete;
        CacheEntries(CacheEntries&&) = delete;
        CacheEntries& operator=(CacheEntries&&) = delete;
        // Declared before `entries` so ~CacheEntries() unbinds every entry's
        // pinned_counter_ while `pinned_entries` and `pinned_by_parent` are still alive.
        std::int32_t pinned_entries{0};
        std::vector<std::int32_t> pinned_by_parent;
        // Owns each CacheEntry once. The maps are non-owning secondary indices
        // into stable list nodes. available_order keeps eviction candidates
        // sorted by age; common_order keeps shared keys in source age order.
        // DeviceEvictionPlanner ranks Device entries within one access epoch.
        FixedSlotResource entry_memory{SlotShape::ListNodeOf<CacheEntry>(), 256, std::pmr::new_delete_resource()};
        // Registration destructors erase their nodes, so maps outlive entries.
        OrderIndex available_order;
        OrderIndex common_order;
        OrderIndex disk_common_order;
        CacheEntryList entries{&entry_memory};
        // Both lookups answer entries.end() for an absent entry.
        FlatPointerIndex<CacheEntryIterator, CacheKey, EntryKey, CacheKeyHash> by_key{entries.end()};
        SegmentedLocationIndex<CacheEntryIterator> by_location;
        // Traversal suspends entries it finds pinned by matched acquisition,
        // Find(), or any other owner.
        // Ownership notifications restore them without changing their age.
        // Only the source keeps the order. Entries in both pools point at
        // each other while their keys coexist; erasing either unlinks them.
        // Keep the pool identity once per tier so an eviction can check
        // pairing without looking up the tier or reading the peer block.
        struct CommonPeer {
            const BlockPool* pool{nullptr};
            CacheEntries* entries{nullptr};
        };
        CommonPeer common_peer;
        bool common_source{false};
        CacheEntries* disk_peer{nullptr};
        bool disk_source{false};
        // Per-LCM-parent count and compact active list of Host entries also present on Disk (Host only).
        static constexpr std::uint32_t kNoParentPos = std::numeric_limits<std::uint32_t>::max();
        std::vector<std::int32_t> disk_common_by_parent;
        std::vector<std::int32_t> disk_common_parents;
        std::vector<std::uint32_t> disk_common_parent_pos;
        // TrackBoundaries: the tree each entry holds a node of, and what an
        // entry of this tier stands for there.
        BoundaryTree* boundary_tree{nullptr};
        BoundaryTree::EntryKind boundary_entry_kind{};
        // Counts the entries that joined, left or moved, so an EvictableEntry
        // can tell that the entry it borrows may be gone or elsewhere.
        std::uint64_t membership{0};
        // Minimum boundary tokens for a first acquisition or undemotion on this
        // tier to bump the cleaning wakeup counters below.
        std::int32_t cleaning_min_tokens{0};
        std::uint64_t qualifying_first_acquires{0};
        std::uint64_t qualifying_undemotions{0};
        // TrackParentEntries: by LCM block id; empty when not tracked.
        std::vector<ParentEntries> parent_entries;
        // Declared after `entries` and `parent_entries` so its release hook
        // and pin observers detach before either is destroyed.
        ParentEvictionOrder parent_eviction_order;
    };

    void linkCommonEntry(CacheEntries& cache_index, CacheEntryIterator entry) {
        if (cache_index.common_peer.entries == nullptr) {
            return;
        }
        CacheEntries& peer = *cache_index.common_peer.entries;
        const auto other = findEntry(peer, entry->key);
        if (other == peer.entries.end()) {
            return;
        }
        entry->common_peer = &*other;
        other->common_peer = &*entry;
        CacheEntries& source = cache_index.common_source ? cache_index : peer;
        const auto source_entry = cache_index.common_source ? entry : other;
        source_entry->common_order.Insert(source.common_order, evictionOrder(*source_entry), source_entry);
        // The source side counts the pair in the node.
        source_entry->boundary.SetPaired(true);
    }

    static void incDiskCommonParent(CacheEntries& host, std::int32_t lcm_id) {
        const auto idx = static_cast<std::size_t>(lcm_id);
        if (host.disk_common_by_parent[idx]++ == 0) {
            host.disk_common_parent_pos[idx] = static_cast<std::uint32_t>(host.disk_common_parents.size());
            host.disk_common_parents.push_back(lcm_id);
        }
    }

    static void decDiskCommonParent(CacheEntries& host, std::int32_t lcm_id) {
        const auto idx = static_cast<std::size_t>(lcm_id);
        FatalCheck(host.disk_common_by_parent[idx] > 0, "disk-common parent count underflowed");
        if (--host.disk_common_by_parent[idx] == 0) {
            const std::uint32_t pos = host.disk_common_parent_pos[idx];
            if (pos != CacheEntries::kNoParentPos) {
                const std::int32_t last_lcm = host.disk_common_parents.back();
                host.disk_common_parents[pos] = last_lcm;
                host.disk_common_parent_pos[static_cast<std::size_t>(last_lcm)] = pos;
                host.disk_common_parents.pop_back();
                host.disk_common_parent_pos[idx] = CacheEntries::kNoParentPos;
            }
        }
    }

    void linkDiskCommonEntry(CacheEntries& cache_index, CacheEntryIterator entry) {
        if (cache_index.disk_peer == nullptr) {
            return;
        }
        CacheEntries& peer = *cache_index.disk_peer;
        const auto other = findEntry(peer, entry->key);
        if (other == peer.entries.end()) {
            return;
        }
        entry->disk_peer = &*other;
        other->disk_peer = &*entry;
        CacheEntries& host = cache_index.disk_source ? cache_index : peer;
        const auto host_entry = cache_index.disk_source ? entry : other;
        host_entry->disk_common_order.Insert(host.disk_common_order, evictionOrder(*host_entry), host_entry);
        host_entry->boundary.SetDiskPaired(true);
        if (host_entry->ranked_host_state_member) {
            host_entry->boundary.node().SetHostStateMemberOnDisk(host_entry->key.group_id, true);
        }
        incDiskCommonParent(host, host_entry->block_ref->Location().lcm_block_id);
    }

    static std::int32_t countPinnedEntriesExact(const CacheEntries& cache_index) noexcept {
        return static_cast<std::int32_t>(std::ranges::count_if(
            cache_index.entries, [](const CacheEntry& entry) { return entry.block_ref.use_count() > 1; }));
    }

    static void recordCheckpointRelease(void* context) noexcept {
        auto& entry = *static_cast<CacheEntry*>(context);
        entry.checkpoints->Apply({entry.key.content_hash, CheckpointUseEvent::Cause::kLastRelease});
    }
    static void recordCheckpointUse(CacheEntry& entry, CheckpointUseEvent::Cause cause) {
        if (!entry.checkpoints) return;
        entry.checkpoints->Apply({entry.key.content_hash, cause});
        entry.use_observer.Observe(entry.block_ref, recordCheckpointRelease, &entry);
    }

    static void restoreAvailable(void* context) noexcept {
        auto& entry = *static_cast<CacheEntry*>(context);
        entry.available_order.Resume();
    }

    static CachedBlockMetadata metadataOf(const CacheEntry& cache_entry) noexcept {
        return CachedBlockMetadata{
            .eviction = evictionMetadataOf(cache_entry),
            .max_access_epoch = cache_entry.max_access_epoch,
            .session = cache_entry.session,
            .demoted = cache_entry.demoted,
        };
    }
    static EvictionMetadata evictionMetadataOf(const CacheEntry& cache_entry) noexcept {
        return EvictionMetadata{
            .last_access_epoch = cache_entry.last_access_epoch,
            .logical_block_index = cache_entry.logical_block_index,
            .boundary_kind = cache_entry.boundary_kind,
            .was_acquired = cache_entry.was_acquired,
        };
    }
    static EvictionOrder evictionOrder(const CacheEntry& cache_entry) {
        const CacheBlockLocation location = cache_entry.block_ref->Location();
        return EvictionOrder{
            .last_access_epoch = cache_entry.last_access_epoch,
            .lcm_block_id = location.lcm_block_id,
            .slot_index = location.slot_index,
        };
    }
    // The only writer of last_access_epoch: an entry's location changes only
    // in Relocate, re-keyed the same way. Suspended nodes change their key
    // in place; registered nodes use the map's hint or O(log N) insertion.
    // This preserves admission's ordered traversal and early exit. Continued requests can republish
    // under an older epoch, so moving entries to the back of an LRU list
    // would not preserve this order.
    void touchEntry(CacheEntries& cache_index, CacheEntry& entry, std::uint64_t access_epoch) {
        entry.max_access_epoch = std::max(entry.max_access_epoch, access_epoch);
        // A touch ends a demotion; markDemoted marks the entry after its own.
        bool demotion_cleared = false;
        if (entry.demoted) {
            entry.demoted = false;
            demotion_cleared = true;
            if (access_epoch != 0) {
                const std::int32_t btokens = entry.boundary ? entry.boundary.node().boundary_tokens : 0;
                if (btokens <= 0 || btokens >= cache_index.cleaning_min_tokens) {
                    ++cache_index.qualifying_undemotions;
                }
            }
            if (!(entry.session && entry.session->demoted) && cache_index.boundary_tree) {
                if (auto* sink = cache_index.boundary_tree->PrefixMutations()) {
                    sink->Emit(PrefixMutationEvent{
                        .kind = PrefixMutationKind::kEntryDemote,
                        .tier = cache_index.boundary_entry_kind.tier,
                        .flag = false,
                        .key = entry.key,
                    });
                }
            }
        }
        if (entry.session && entry.session->demoted) access_epoch = 0;
        const std::uint64_t previous_epoch = entry.last_access_epoch;
        if (previous_epoch == access_epoch) {
            if (demotion_cleared && entry.ranked_host_state_member) {
                entry.boundary.node().OnHostStateMemberChange();
            }
            return;
        }
        entry.last_access_epoch = access_epoch;
        reorderEntry(entry);
        updateParentEpoch(cache_index, entry.block_ref->Location(), previous_epoch, access_epoch);
    }
    // Re-keys the entry's order nodes to its current key: in available_order or, while pinned, in the
    // node kept aside, and in common_order when this tier keeps it.
    void reorderEntry(CacheEntry& entry) {
        const EvictionOrder key = evictionOrder(entry);
        entry.available_order.Rekey(key);
        if (entry.ranked_device_member) {
            entry.boundary.node().OnDeviceMemberChange(key.last_access_epoch, {key.lcm_block_id, key.slot_index});
        }
        if (entry.ranked_host_state_member) {
            entry.boundary.node().OnHostStateMemberChange();
        }
        if (entry.common_order.Registered()) entry.common_order.Rekey(key);
        if (entry.disk_common_order.Registered()) entry.disk_common_order.Rekey(key);
    }
    // Demote's and MarkDemoted's common step.
    void markDemoted(CacheEntries& cache_index, CacheEntryIterator entry_it, std::uint64_t epoch) {
        entry_it->was_acquired = false;
        touchEntry(cache_index, *entry_it, epoch);
        entry_it->demoted = true;
        if (entry_it->ranked_host_state_member) {
            entry_it->boundary.node().OnHostStateMemberChange();
        }
        if (cache_index.boundary_tree) {
            if (auto* sink = cache_index.boundary_tree->PrefixMutations()) {
                sink->Emit(PrefixMutationEvent{
                    .kind = PrefixMutationKind::kEntryDemote,
                    .tier = cache_index.boundary_entry_kind.tier,
                    .flag = true,
                    .key = entry_it->key,
                });
            }
        }
    }

    static void rescanParentNewest(const CacheEntries& cache_index, std::int32_t parent_id,
                                   ParentEntries& parent) noexcept {
        parent.newest_access_epoch = 0;
        parent.count_at_newest = 0;
        const ConstCacheEntryIterator end_it = cache_index.entries.end();
        cache_index.by_location.ForEachParentSlice(
            parent_id, [&](std::int32_t /*base_slot*/, const CacheEntryIterator* slice, std::int32_t count) {
                for (std::int32_t k = 0; k < count; ++k) {
                    const ConstCacheEntryIterator entry_it = slice[k];
                    if (entry_it == end_it) {
                        continue;
                    }
                    if (parent.count_at_newest == 0 || entry_it->last_access_epoch > parent.newest_access_epoch) {
                        parent.newest_access_epoch = entry_it->last_access_epoch;
                        parent.count_at_newest = 1;
                    } else if (entry_it->last_access_epoch == parent.newest_access_epoch) {
                        ++parent.count_at_newest;
                    }
                }
                return true;
            });
    }

    // An entry joined `location`'s parent at `epoch` (ParentEntries).
    static void countInParent(CacheEntries& cache_index, const BlockPool& pool, CacheBlockLocation location,
                              std::uint64_t epoch) {
        if (cache_index.parent_entries.empty()) {
            return;
        }
        const std::int32_t parent_id = location.lcm_block_id;
        ParentEntries& parent = cache_index.parent_entries[static_cast<std::size_t>(parent_id)];
        const std::int32_t prior_count = parent.count++;
        const std::uint64_t prior_newest = parent.newest_access_epoch;
        if (prior_count == 0 || epoch > parent.newest_access_epoch) {
            parent.newest_access_epoch = epoch;
            parent.count_at_newest = 1;
        } else if (epoch == parent.newest_access_epoch) {
            ++parent.count_at_newest;
        }
        if (!cache_index.parent_eviction_order.Enabled()) {
            return;
        }
        if (prior_count == 0) {
            cache_index.parent_eviction_order.Insert(parent_id, parent.newest_access_epoch);
        } else {
            if (parent.newest_access_epoch != prior_newest) {
                cache_index.parent_eviction_order.Rekey(parent_id, parent.newest_access_epoch);
            }
            if (cache_index.parent_eviction_order.HasSuspended()) [[unlikely]] {
                cache_index.parent_eviction_order.ResumeIfFullyCached(parent_id, pool, parent.count);
            }
        }
    }

    // An existing entry in `location`'s parent changed epoch from
    // `previous_epoch` to `access_epoch`; its entry already holds `access_epoch`.
    static void updateParentEpoch(CacheEntries& cache_index, CacheBlockLocation location, std::uint64_t previous_epoch,
                                  std::uint64_t access_epoch) noexcept {
        _assert(previous_epoch != access_epoch, "updateParentEpoch requires an epoch change");
        if (cache_index.parent_entries.empty()) {
            return;
        }
        const std::int32_t parent_id = location.lcm_block_id;
        ParentEntries& parent = cache_index.parent_entries[static_cast<std::size_t>(parent_id)];
        const std::uint64_t prior_newest = parent.newest_access_epoch;
        if (access_epoch > parent.newest_access_epoch) {
            parent.newest_access_epoch = access_epoch;
            parent.count_at_newest = 1;
        } else if (access_epoch == parent.newest_access_epoch) {
            ++parent.count_at_newest;
        } else if (previous_epoch == parent.newest_access_epoch && --parent.count_at_newest == 0) {
            rescanParentNewest(cache_index, parent_id, parent);
        }
        if (parent.newest_access_epoch != prior_newest) {
            cache_index.parent_eviction_order.Rekey(parent_id, parent.newest_access_epoch);
        }
    }

    [[gnu::cold, gnu::noinline]] static void rescanAndRekeyParent(CacheEntries& cache_index, std::int32_t parent_id,
                                                                  ParentEntries& parent) noexcept {
        const std::uint64_t prior_newest = parent.newest_access_epoch;
        rescanParentNewest(cache_index, parent_id, parent);
        if (parent.newest_access_epoch != prior_newest) {
            cache_index.parent_eviction_order.Rekey(parent_id, parent.newest_access_epoch);
        }
    }

    // An entry left `location`'s parent; the location index no longer shows it
    // there. When the last entry at the newest epoch leaves, the parent's
    // children are rescanned. Kept small so compilers inline the common
    // decrement-only path into eraseEntry().
    static void uncountInParent(CacheEntries& cache_index, CacheBlockLocation location, std::uint64_t epoch) noexcept {
        if (cache_index.parent_entries.empty()) {
            return;
        }
        const std::int32_t parent_id = location.lcm_block_id;
        ParentEntries& parent = cache_index.parent_entries[static_cast<std::size_t>(parent_id)];
        if (--parent.count == 0) {
            parent = ParentEntries{};
            if (cache_index.parent_eviction_order.Enabled()) {
                cache_index.parent_eviction_order.Erase(parent_id);
            }
            return;
        }
        if (epoch == parent.newest_access_epoch && --parent.count_at_newest == 0) [[unlikely]] {
            rescanAndRekeyParent(cache_index, parent_id, parent);
        }
        if (cache_index.parent_eviction_order.HasSuspended()) [[unlikely]] {
            cache_index.parent_eviction_order.OnSlotRemoved(parent_id, location.slot_index);
        }
    }

    CacheEntries& cacheEntries(const BlockPool& pool) {
        if (CacheEntries* cache_index = findCacheEntries(pool)) {
            return *cache_index;
        }
        const BlockPool::LocationParentRange parents = pool.LocationParents(group_id_);
        auto entries = std::make_unique<CacheEntries>(pool.LocationSlotCount(group_id_), parents.count, parents.first);
        return *cache_entries_by_pool_.emplace_back(&pool, std::move(entries)).second;
    }
    CacheEntries* findCacheEntries(const BlockPool& pool) {
        for (const auto& [owner, cache_index] : cache_entries_by_pool_) {
            if (owner == &pool) {
                return cache_index.get();
            }
        }
        return nullptr;
    }
    const CacheEntries* findCacheEntries(const BlockPool& pool) const {
        for (const auto& [owner, cache_index] : cache_entries_by_pool_) {
            if (owner == &pool) {
                return cache_index.get();
            }
        }
        return nullptr;
    }
    void validateKey(const CacheKey& key) const {
        _assert(key.group_id == group_id_, "cache key group does not match index");
        _assert(!key.content_hash.empty(), "cache key content hash must not be empty");
    }
    CacheEntryIterator findMatchedEntry(const CacheEntries& entries, const BlockPool& pool, const CacheKey& key,
                                        const GroupPrefixProbe& probe, std::size_t offset) const {
        validateKey(key);
        if (probe.location_pool == &pool && offset < probe.locations.size() &&
            probe.locations[offset].lcm_block_id > 0) {
            const auto entry = entries.by_location.Find(probe.locations[offset]);
            if (entry != entries.entries.end() && entry->key == key) return entry;
        }
        return entries.by_key.Find(key);
    }
    // An absent entry is entries.end().
    CacheEntryIterator findEntry(CacheEntries& cache_index, const CacheKey& key) {
        validateKey(key);
        return cache_index.by_key.Find(key);
    }
    CacheEntryIterator findEntry(CacheEntries& cache_index, CacheBlockLocation location) {
        return cache_index.by_location.Find(location);
    }
    ConstCacheEntryIterator findEntry(const CacheEntries& cache_index, const CacheKey& key) const {
        validateKey(key);
        return cache_index.by_key.Find(key);
    }
    ConstCacheEntryIterator findEntry(const CacheEntries& cache_index, CacheBlockLocation location) const {
        return cache_index.by_location.Find(location);
    }
    void eraseEntry(CacheEntries& cache_index, CacheEntryIterator entry_it) {
        if (cache_index.boundary_tree) {
            if (auto* sink = cache_index.boundary_tree->PrefixMutations()) {
                sink->Emit(PrefixMutationEvent{
                    .kind = PrefixMutationKind::kEntryErase,
                    .tier = cache_index.boundary_entry_kind.tier,
                    .key = entry_it->key,
                });
            }
        }
        if (CacheEntry* peer = entry_it->common_peer) {
            CacheEntry& source_entry = cache_index.common_source ? *entry_it : *peer;
            source_entry.common_order.Reset();
            source_entry.boundary.SetPaired(false);
            peer->common_peer = nullptr;
        }
        if (CacheEntry* peer = entry_it->disk_peer) {
            CacheEntries& host = cache_index.disk_source ? cache_index : *cache_index.disk_peer;
            CacheEntry& host_entry = cache_index.disk_source ? *entry_it : *peer;
            host_entry.disk_common_order.Reset();
            host_entry.boundary.SetDiskPaired(false);
            if (!cache_index.disk_source && host_entry.ranked_host_state_member) {
                host_entry.boundary.node().SetHostStateMemberOnDisk(host_entry.key.group_id, false);
            }
            decDiskCommonParent(host, host_entry.block_ref->Location().lcm_block_id);
            peer->disk_peer = nullptr;
            entry_it->disk_peer = nullptr;
        }
        entry_it->unique_observer.Reset();
        entry_it->pin_binding.Reset();
        FatalCheck(cache_index.by_key.ExtractObject(entry_it->key, *entry_it) == entry_it,
                   "an indexed cache entry keeps its key");
        const CacheBlockLocation location = entry_it->block_ref->Location();
        cache_index.by_location.Erase(location);
        uncountInParent(cache_index, location, entry_it->last_access_epoch);
        cache_index.entries.erase(entry_it);
        ++cache_index.membership;
    }

    std::uint32_t group_id_;
    // One per pool this index serves (the coordinator's Device and Host
    // tiers): scanning these few addresses costs less than hashing one on
    // every lookup. Each CacheEntries keeps its address: cursors and peers
    // point at it.
    std::vector<std::pair<const BlockPool*, std::unique_ptr<CacheEntries>>> cache_entries_by_pool_;
};

}  // namespace tokenspeed
