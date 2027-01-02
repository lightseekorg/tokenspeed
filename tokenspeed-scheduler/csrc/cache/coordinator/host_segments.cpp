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

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <memory_resource>
#include <numeric>
#include <optional>
#include <queue>
#include <span>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "cache/coordinator/clean_host_copies.h"
#include "cache/coordinator/eviction_candidates.h"
#include "cache/coordinator/flat_hash_map.h"
#include "cache/coordinator/host_cache.h"
#include "cache/coordinator/shadow_occupancy.h"
#include "cache/coordinator/tier_eviction_planner.h"
#include "cache/core/block_placement_demand.h"
#include "utils.h"

#include "cache/coordinator/gds_tiered.h"

namespace tokenspeed {

namespace {

bool HostCopyOlderLru(const HostCopyVictim& a, const HostCopyVictim& b) {
    return std::tuple{a.epoch, a.members.front().first, a.members.front().second.lcm_block_id,
                      a.members.front().second.slot_index} < std::tuple{b.epoch, b.members.front().first,
                                                                        b.members.front().second.lcm_block_id,
                                                                        b.members.front().second.slot_index};
}

bool HostCopyOlder(const HostCopyVictim& a, const HostCopyVictim& b) {
    return std::tuple{a.slru_tier,
                      a.epoch,
                      a.position_rank,
                      a.members.front().first,
                      a.members.front().second.lcm_block_id,
                      a.members.front().second.slot_index} < std::tuple{b.slru_tier,
                                                                        b.epoch,
                                                                        b.position_rank,
                                                                        b.members.front().first,
                                                                        b.members.front().second.lcm_block_id,
                                                                        b.members.front().second.slot_index};
}

bool HostCopyAfter(const HostCopyVictim& a, const HostCopyVictim& b) {
    return HostCopyOlder(b, a);
}

class HostKvDuplicateCursor {
public:
    explicit HostKvDuplicateCursor(const CacheStore& store) : store_{store} {
        if (!store_.Boundaries().HasHostKvDuplicateCandidate()) {
            done_ = true;
            return;
        }
        for (std::size_t i = 0; i < store_.Groups().size(); ++i) {
            if (store_.Groups()[i].Matcher().IsPrefixClosed()) {
                closed_groups_.push_back(i);
            }
            if (const std::int32_t sink_blocks = store_.Groups()[i].Allocator().KeptHeadBlocks(); sink_blocks > 0) {
                sink_span_tokens_ = std::max(sink_span_tokens_, static_cast<std::int64_t>(sink_blocks) *
                                                                    store_.Geometry()[i].BlockGranularity());
            }
            if (!store_.GroupIsReplayable(static_cast<std::int32_t>(i)) && !store_.GroupIsState(i) &&
                !store_.Groups()[i].Matcher().IsPrefixClosed()) {
                lookback_tokens_ = std::max(
                    lookback_tokens_, static_cast<std::int64_t>(store_.Groups()[i].Matcher().BoundaryLookbackBlocks()) *
                                          store_.Geometry()[i].BlockGranularity());
            }
        }
        cursors_.resize(closed_groups_.size());
        unpinned_.resize(closed_groups_.size());
        next_unpinned_.assign(closed_groups_.size(), 0);
        next_.resize(closed_groups_.size());
        startPhase(/*pinned=*/true);
    }

    std::optional<HostKvDuplicateCandidate> Next() {
        while (!done_) {
            if (batch_index_ < batch_.size()) {
                return batch_[batch_index_++];
            }
            batch_.clear();
            batch_index_ = 0;
            std::optional<std::uint64_t> epoch;
            for (const auto& entry : next_) {
                if (entry) {
                    epoch = std::max(epoch.value_or(0), entry->epoch);
                }
            }
            if (!epoch) {
                if (pinned_phase_) {
                    startPhase(/*pinned=*/false);
                    continue;
                }
                done_ = true;
                return std::nullopt;
            }
            for (std::size_t i = 0; i < closed_groups_.size(); ++i) {
                while (next_[i] && next_[i]->epoch == *epoch) {
                    const Duplicate& duplicate = *next_[i];
                    const bool boundary_key =
                        duplicate.key->namespace_id == kDefaultCacheNamespaceId && duplicate.key->page_offset >= 0 &&
                        duplicate.key->page_offset <
                            store_.BlocksPerBoundary(static_cast<std::int32_t>(closed_groups_[i]));
                    const BoundaryTree::Node* node =
                        boundary_key ? store_.Boundaries().Find(duplicate.key->content_hash) : nullptr;
                    if (node != nullptr && eligible(*node)) {
                        batch_.push_back(HostKvDuplicateCandidate{
                            .group_id = store_.Groups()[closed_groups_[i]].Id(),
                            .location = duplicate.host_location,
                            .boundary_tokens = node->boundary_tokens,
                            .device_in_use = pinned_phase_,
                        });
                    }
                    next_[i] = nextEntry(i, pinned_phase_);
                }
            }
            std::ranges::sort(batch_, [](const HostKvDuplicateCandidate& lhs, const HostKvDuplicateCandidate& rhs) {
                return std::tuple{lhs.boundary_tokens, lhs.group_id, lhs.location.lcm_block_id,
                                  lhs.location.slot_index} < std::tuple{rhs.boundary_tokens, rhs.group_id,
                                                                        rhs.location.lcm_block_id,
                                                                        rhs.location.slot_index};
            });
        }
        return std::nullopt;
    }

private:
    std::int32_t deviceWindowSplit(const BoundaryTree::Node& boundary) {
        if (const auto* found = device_window_splits_.Find(&boundary)) {
            return *found;
        }
        // Match the Host-suffix split: only a missing Device window block
        // below the full-page frontier forces closed KV onto the Host.
        // Several duplicate pages can depend on the same checkpoint window.
        std::int32_t split = boundary.boundary_tokens - boundary.tail_tokens;
        const BoundaryTree::Node* page = boundary.tail_tokens > 0 ? boundary.parent : &boundary;
        const std::int64_t first_window_token = std::max<std::int64_t>(0, boundary.boundary_tokens - lookback_tokens_);
        while (page != nullptr && page->boundary_tokens > first_window_token) {
            const std::int32_t page_start = page->boundary_tokens - store_.PrefixGranularity();
            store_.ForEachBoundaryKey(
                CacheKey{.content_hash = page->hash}, /*tail_tokens=*/0, [&](std::size_t i, const CacheKey& key) {
                    if (store_.GroupIsState(i) || store_.Groups()[i].Matcher().IsPrefixClosed()) {
                        return;
                    }
                    const std::int32_t block = page_start / store_.Geometry()[i].BlockGranularity() + key.page_offset;
                    const CacheStore::BlockRange window =
                        store_.SlidingWindowBlocks(static_cast<std::int32_t>(i), boundary.boundary_tokens);
                    if (block >= window.first && block < window.past_end &&
                        !store_.Groups()[i].Index().Contains(store_.DevicePool(), key)) {
                        split = std::min(split, page_start);
                    }
                });
            page = page->parent;
        }
        device_window_splits_.TryEmplace(&boundary, split);
        return split;
    }

    // Whether the Device holds every sink block keyed under this page. A
    // missing one lowers the Host-suffix split of every boundary above the
    // page to it, so the Host KV from there on is no duplicate.
    bool deviceHoldsSinkBlocks(const BoundaryTree::Node& page) const {
        const std::int32_t page_start = page.boundary_tokens - store_.PrefixGranularity();
        bool held = true;
        store_.ForEachBoundaryKey(
            CacheKey{.content_hash = page.hash}, /*tail_tokens=*/0, [&](std::size_t i, const CacheKey& key) {
                const std::int32_t sink_blocks = store_.Groups()[i].Allocator().KeptHeadBlocks();
                if (sink_blocks == 0) {
                    return;
                }
                const std::int32_t block = page_start / store_.Geometry()[i].BlockGranularity() + key.page_offset;
                held = held && (block >= sink_blocks || store_.Groups()[i].Index().Contains(store_.DevicePool(), key));
            });
        return held;
    }

    // Only a complete Device prefix with no store on its way to the Host at or
    // above it can replace a Host copy: every page from the root down is whole
    // on the Device, sink blocks included, and continues its parent. Candidate
    // chains share ancestors, so each answer is kept for the rest of this
    // scan, while entries, stores and links cannot change.
    bool devicePrefixBacks(const BoundaryTree::Node& node) {
        ancestors_.clear();
        const BoundaryTree::Node* ancestor = &node;
        bool backed = true;
        while (ancestor != nullptr) {
            if (const auto* known = device_prefix_backed_.Find(ancestor)) {
                backed = *known != 0;
                break;
            }
            ancestors_.push_back(ancestor);
            if (ancestor->PendingHostStores() > 0 || !store_.Boundaries().DeviceKvPageExtendsPrefix(*ancestor) ||
                (ancestor->tail_tokens == 0 &&
                 ancestor->boundary_tokens - store_.PrefixGranularity() < sink_span_tokens_ &&
                 !deviceHoldsSinkBlocks(*ancestor))) {
                backed = false;
                break;
            }
            ancestor = ancestor->parent;
        }
        for (const BoundaryTree::Node* visited : ancestors_) {
            device_prefix_backed_.TryEmplace(visited, backed ? 1 : 0);
        }
        return backed;
    }

    bool eligible(const BoundaryTree::Node& node) {
        if (!node.HasHostKvDuplicate()) {
            return false;
        }
        const auto [entry, inserted] = eligible_nodes_.TryEmplace(&node, 0);
        if (!inserted) {
            return *entry != 0;
        }
        if (!devicePrefixBacks(node)) {
            return false;
        }
        // A checkpoint can need this page only within its lookback distance.
        // Inspect that bounded subtree, including pinned and pending states,
        // rather than scanning every checkpoint in the cache for every plan.
        if (lookback_tokens_ > 0) {
            const std::int64_t past_end = node.boundary_tokens + lookback_tokens_;
            pending_.clear();
            pending_.push_back(&node);
            while (!pending_.empty()) {
                const BoundaryTree::Node& boundary = *pending_.back();
                pending_.pop_back();
                if (boundary.PendingHostStores() > 0 ||
                    ((store_.NumStateGroups() == 0 || boundary.HasCheckpoint(BoundaryTree::kDevice) ||
                      boundary.HasCheckpoint(BoundaryTree::kHost)) &&
                     deviceWindowSplit(boundary) < node.boundary_tokens)) {
                    return false;
                }
                for (const BoundaryTree::Node* child = boundary.first_child; child != nullptr;
                     child = child->next_sibling) {
                    if (child->boundary_tokens < past_end) {
                        pending_.push_back(child);
                    }
                }
            }
        }
        *entry = 1;
        return true;
    }

    // The second pass borrows the key within this plan. Keeping the two
    // complete snapshots would also keep both session owners alive.
    struct Duplicate {
        const CacheKey* key{nullptr};
        std::uint64_t epoch{0};
        CacheBlockLocation host_location;
    };

    std::optional<Duplicate> nextEntry(std::size_t i, bool pinned) {
        if (pinned) {
            while (const auto entry = store_.Groups()[closed_groups_[i]].Index().NextCommonRecentEntry(
                       store_.DevicePool(), cursors_[i])) {
                if (entry->peer.pinned) continue;
                const Duplicate copy{entry->key, entry->source.metadata.eviction.last_access_epoch,
                                     entry->peer.location};
                if (entry->source.pinned) return copy;
                unpinned_[i].push_back(copy);
            }
            return std::nullopt;
        }
        // The first pass exhausted the index before reaching this class.
        // The deferred copies remain in Device access order.
        if (next_unpinned_[i] < unpinned_[i].size()) {
            return unpinned_[i][next_unpinned_[i]++];
        }
        return std::nullopt;
    }

    void startPhase(bool pinned) {
        pinned_phase_ = pinned;
        for (std::size_t i = 0; i < closed_groups_.size(); ++i) {
            next_[i] = nextEntry(i, pinned);
        }
    }

    const CacheStore& store_;
    std::pmr::monotonic_buffer_resource scratch_;
    std::int64_t lookback_tokens_{0};
    std::int64_t sink_span_tokens_{0};
    std::vector<std::size_t> closed_groups_;
    std::vector<const BoundaryTree::Node*> ancestors_;
    std::vector<const BoundaryTree::Node*> pending_;
    FlatHashMap<const BoundaryTree::Node*, std::int32_t> device_window_splits_{&scratch_};
    FlatHashMap<const BoundaryTree::Node*, std::uint8_t> device_prefix_backed_{&scratch_};
    FlatHashMap<const BoundaryTree::Node*, std::uint8_t> eligible_nodes_{&scratch_};
    std::vector<PrefixCacheIndex::CommonCursor> cursors_;
    std::vector<std::vector<Duplicate>> unpinned_;
    std::vector<std::size_t> next_unpinned_;
    std::vector<std::optional<Duplicate>> next_;
    std::vector<HostKvDuplicateCandidate> batch_;
    std::size_t batch_index_{0};
    bool pinned_phase_{true};
    bool done_{false};
};

// Out-of-line Host SLRU closure minimization so `planHostSegments` stays small
// enough for default-LRU callers to inline `ShadowOccupancy::Remove`.
[[gnu::noinline]] std::vector<TierEvictionPlanner::VictimSet> MinimizeSegmentVictimsWithPrefixClosure(
    const CacheStore& store, const BlockPool& host_pool, ShadowOccupancy& shadow,
    std::vector<TierEvictionPlanner::VictimSet> victim_sets, std::span<const BlockPlacementDemand> block_demands,
    std::pmr::memory_resource* scratch) {
    TierEvictionPlanner::MinimizeWithPrefixClosure(store, host_pool, shadow, victim_sets, block_demands,
                                                   /*seeded_locations=*/{}, scratch);
    return victim_sets;
}

}  // namespace

void VisitHostKvDuplicateCandidates(const CacheStore& store,
                                    const std::function<bool(const HostKvDuplicateCandidate&)>& visit) {
    if (!store.Boundaries().HasHostKvDuplicateCandidate()) {
        return;
    }
    HostKvDuplicateCursor cursor{store};
    while (const auto candidate = cursor.Next()) {
        if (!visit(*candidate)) {
            return;
        }
    }
}

struct HostCopyCursor::State {
    enum class Stage : std::uint8_t { kDead, kDeviceState, kHostKvDuplicate, kDiskClean, kDone };

    struct NodeCounts {
        std::int32_t entries{0};
        std::int32_t non_closed{0};
        std::int32_t state{0};
        std::int32_t children{0};
    };

    // Allocated only when Host SLRU is active so default LRU/GDS pays zero
    // construction, hash-table, or per-victim streaming overhead.
    struct SlruState {
        explicit SlruState(std::pmr::memory_resource* scratch)
            : taken_recorded{scratch}, in_disk_clean_unlocked{scratch}, node_counts{scratch} {}

        FlatHashSet<CacheBlockLocation> taken_recorded;
        FlatHashSet<CacheBlockLocation> in_disk_clean_unlocked;
        FlatHashMap<const BoundaryTree::Node*, NodeCounts> node_counts;
        std::vector<HostCopyVictim> disk_clean_unlocked;
        std::vector<std::size_t> disk_leaf_groups;
        std::vector<PrefixCacheIndex::HostLeafCursor> disk_leaf_cursors;
        std::vector<std::optional<HostCopyVictim>> disk_leaf_heads;
    };

    State(const CacheStore& store, bool disk_clean_only, bool auto_record_taken)
        : store_{store},
          host_pool_{store.HostPool()},
          disk_pool_{store.DiskPool()},
          use_slru_{store.UsesSlru()},
          enforce_prefix_closure_{store.UsesSlru() && store.HasPrefixClosedGroups()},
          auto_record_taken_{auto_record_taken},
          stage_{disk_clean_only ? Stage::kDiskClean : Stage::kDead} {
        if (!disk_pool_ || !host_pool_) {
            stage_ = Stage::kDone;
            return;
        }
        if (use_slru_) {
            slru_ = std::make_unique<SlruState>(&scratch_);
        }
    }

    void NotifyTaken(std::uint32_t group_id, CacheBlockLocation location) {
        seen_.insert(location);
        if (enforce_prefix_closure_) {
            recordTaken(group_id, location);
        }
    }

    void EnableLivePinChecks() noexcept { live_pin_checks_ = true; }

    std::size_t ScannedDiskCleanCandidates() const noexcept { return scanned_disk_clean_candidates_; }

    std::optional<HostCopyVictim> Next() {
        // Fast path for default LRU/GDS: matches the zero-overhead buffered
        // drain across all stages including Stage::kDiskClean.
        if (!use_slru_) [[likely]] {
            while (true) {
                if (buffered_index_ < buffered_.size()) {
                    if (!live_pin_checks_) [[likely]] {
                        return std::move(buffered_[buffered_index_++]);
                    }
                    HostCopyVictim victim = std::move(buffered_[buffered_index_++]);
                    if (anyMemberPinned(victim)) {
                        for (const auto& [group_id, location] : victim.members) {
                            (void)group_id;
                            seen_.Erase(location);
                        }
                        continue;
                    }
                    return victim;
                }
                buffered_.clear();
                buffered_index_ = 0;

                switch (stage_) {
                    case Stage::kDead:
                        loadDeadStage();
                        stage_ = Stage::kDeviceState;
                        continue;
                    case Stage::kDeviceState:
                        loadDeviceStateStage();
                        stage_ = Stage::kHostKvDuplicate;
                        continue;
                    case Stage::kHostKvDuplicate: {
                        if (!kv_dup_initialized_) {
                            kv_dup_initialized_ = true;
                            if (store_.Boundaries().HasHostKvDuplicateCandidate()) {
                                kv_dup_cursor_ = std::make_unique<HostKvDuplicateCursor>(store_);
                            }
                        }
                        while (kv_dup_cursor_) {
                            const auto candidate = kv_dup_cursor_->Next();
                            if (!candidate) {
                                kv_dup_cursor_.reset();
                                break;
                            }
                            if (isLocationPinned(candidate->group_id, candidate->location)) {
                                continue;
                            }
                            if (seen_.insert(candidate->location)) {
                                return HostCopyVictim{0, {{candidate->group_id, candidate->location}}};
                            }
                        }
                        stage_ = Stage::kDiskClean;
                        continue;
                    }
                    case Stage::kDiskClean:
                        if (!loadNextDiskCleanEpochLru()) {
                            stage_ = Stage::kDone;
                            return std::nullopt;
                        }
                        continue;
                    case Stage::kDone:
                        return std::nullopt;
                }
            }
        }
        while (true) {
            if (stage_ != Stage::kDiskClean && buffered_index_ < buffered_.size()) {
                HostCopyVictim victim = std::move(buffered_[buffered_index_++]);
                if (anyMemberPinned(victim) || !isVictimShadowEvictable(victim)) {
                    for (const auto& [group_id, location] : victim.members) {
                        (void)group_id;
                        seen_.Erase(location);
                    }
                    continue;
                }
                recordVictimTaken(victim);
                return victim;
            }
            if (stage_ != Stage::kDiskClean) {
                buffered_.clear();
                buffered_index_ = 0;
            }

            switch (stage_) {
                case Stage::kDead:
                    loadDeadStage();
                    stage_ = Stage::kDeviceState;
                    continue;
                case Stage::kDeviceState:
                    loadDeviceStateStage();
                    stage_ = Stage::kHostKvDuplicate;
                    continue;
                case Stage::kHostKvDuplicate: {
                    if (!kv_dup_initialized_) {
                        kv_dup_initialized_ = true;
                        if (store_.Boundaries().HasHostKvDuplicateCandidate()) {
                            kv_dup_cursor_ = std::make_unique<HostKvDuplicateCursor>(store_);
                        }
                    }
                    while (kv_dup_cursor_) {
                        const auto candidate = kv_dup_cursor_->Next();
                        if (!candidate) {
                            kv_dup_cursor_.reset();
                            break;
                        }
                        if (isLocationPinned(candidate->group_id, candidate->location) ||
                            !isShadowEvictable(candidate->group_id, candidate->location)) {
                            continue;
                        }
                        if (seen_.insert(candidate->location)) {
                            HostCopyVictim victim{0, {{candidate->group_id, candidate->location}}};
                            recordVictimTaken(victim);
                            return victim;
                        }
                    }
                    stage_ = Stage::kDiskClean;
                    continue;
                }
                case Stage::kDiskClean: {
                    if (auto victim = nextDiskCleanVictim()) {
                        victim->is_disk_clean = true;
                        recordVictimTaken(*victim);
                        return victim;
                    }
                    stage_ = Stage::kDone;
                    return std::nullopt;
                }
                case Stage::kDone:
                    return std::nullopt;
            }
        }
    }

private:
    void loadDeadStage() {
        // O(1) skip when no node in BoundaryTree is locally dead or a gap.
        if (!store_.Boundaries().HasDeadOrGapNodes()) {
            return;
        }
        struct Boundary {
            const BoundaryTree::Node* node;
            bool gap;
        };
        std::vector<Boundary> pending;
        for (auto* root = store_.Boundaries().FirstRoot(); root != nullptr; root = root->next_sibling) {
            pending.push_back({root, false});
        }
        FlatHashSet<const BoundaryTree::Node*> dead{&scratch_};
        while (!pending.empty()) {
            const auto [node, ancestor_gap] = pending.back();
            pending.pop_back();
            const bool gap =
                ancestor_gap || (node->PendingHostStores() == 0 &&
                                 ((store_.HasPrefixClosedGroups() && !node->HasClosedEntries()) ||
                                  (node->tail_tokens > 0 && !store_.Boundaries().Tails().Contains(node->hash))));
            if (node->PendingHostStores() == 0 &&
                (gap || (store_.NumStateGroups() > 0 && !node->HasCheckpointBoundaryInSubtree()))) {
                dead.insert(node);
            }
            for (auto* child = node->first_child; child != nullptr; child = child->next_sibling) {
                pending.push_back({child, gap});
            }
        }
        if (dead.empty()) {
            return;
        }
        if (enforce_prefix_closure_) {
            loadDeadStagePrefixClosed(dead);
            return;
        }
        for (const auto& group : store_.Groups()) {
            const bool is_state = store_.GroupIsState(group.Id());
            group.Index().ForEachEntryWithBoundary(
                *host_pool_, [&](const CacheKey& key, const auto& entry, const BoundaryTree::Node* node) {
                    if (entry.pinned || seen_.contains(entry.location) || key.namespace_id != kDefaultCacheNamespaceId)
                        return;
                    const BoundaryTree::Node* resolved =
                        node != nullptr ? node : store_.Boundaries().Find(key.content_hash);
                    if (resolved == nullptr || !dead.contains(resolved)) return;
                    HostCopyVictim copy{entry.metadata.eviction.last_access_epoch, {{group.Id(), entry.location}}};
                    if (is_state) {
                        store_.ForEachBoundaryKey(key, 0, [&](std::size_t g, const CacheKey& sibling) {
                            if (g == group.Id() || !store_.GroupIsState(g)) return;
                            const auto other = store_.Groups()[g].Index().Inspect(*host_pool_, sibling);
                            if (!other || other->pinned) return;
                            copy.members.emplace_back(static_cast<std::uint32_t>(g), other->location);
                            copy.epoch = std::max(copy.epoch, other->metadata.eviction.last_access_epoch);
                        });
                    }
                    for (const auto& [g, location] : copy.members) seen_.insert(location);
                    buffered_.push_back(std::move(copy));
                });
        }
        std::ranges::sort(buffered_, use_slru_ ? HostCopyOlder : HostCopyOlderLru);
    }

    // Under Host SLRU prefix closure, dead Host nodes must leave strictly
    // bottom-up (leaves before parents, non-closed entries before closed
    // entries on each node), skipping any dead ancestor whose Host subtree
    // retains a pinned entry or pending store.
    void loadDeadStagePrefixClosed(const FlatHashSet<const BoundaryTree::Node*>& dead) {
        struct DeadNodePlan {
            std::vector<HostCopyVictim> non_closed;
            std::vector<HostCopyVictim> closed;
            std::int32_t remaining_dead_children{0};
            bool blocked{false};
            HostCopyVictim rank_key;
        };
        std::unordered_map<const BoundaryTree::Node*, DeadNodePlan> plans;
        std::vector<const BoundaryTree::Node*> postorder;
        struct Frame {
            const BoundaryTree::Node* node;
            const BoundaryTree::Node* next_child;
        };
        std::vector<Frame> stack;
        for (const auto* root = store_.Boundaries().FirstRoot(); root != nullptr; root = root->next_sibling) {
            stack.push_back(Frame{.node = root, .next_child = root->first_child});
        }
        while (!stack.empty()) {
            Frame& f = stack.back();
            if (const BoundaryTree::Node* child = f.next_child) {
                f.next_child = child->next_sibling;
                stack.push_back(Frame{.node = child, .next_child = child->first_child});
                continue;
            }
            postorder.push_back(f.node);
            stack.pop_back();
        }
        FlatHashSet<const BoundaryTree::Node*> subtree_blocked{&scratch_};
        for (const BoundaryTree::Node* node : postorder) {
            if (!node->OnHost()) {
                continue;
            }
            bool any_blocked_child = false;
            std::int32_t evictable_children = 0;
            for (const BoundaryTree::Node* child = node->first_child; child != nullptr; child = child->next_sibling) {
                if (!child->OnHost()) {
                    continue;
                }
                if (subtree_blocked.contains(child) || !plans.contains(child)) {
                    any_blocked_child = true;
                } else {
                    ++evictable_children;
                }
            }
            if (!dead.contains(node) || node->PendingHostStores() > 0 || any_blocked_child) {
                subtree_blocked.insert(node);
                continue;
            }
            DeadNodePlan plan;
            plan.remaining_dead_children = evictable_children;
            bool any_pinned = false;
            bool state_collected = false;
            store_.ForEachBoundaryKey(
                CacheKey{.content_hash = node->hash}, node->tail_tokens, [&](std::size_t g, const CacheKey& key) {
                    const auto entry = store_.Groups()[g].Index().Inspect(*host_pool_, key);
                    if (!entry) {
                        return;
                    }
                    if (entry->pinned) {
                        any_pinned = true;
                        return;
                    }
                    if (seen_.contains(entry->location)) {
                        return;
                    }
                    const bool is_closed = store_.Groups()[g].Matcher().IsPrefixClosed();
                    const bool is_state = store_.GroupIsState(g);
                    if (is_state) {
                        if (state_collected) {
                            return;
                        }
                        state_collected = true;
                        HostCopyVictim copy{.epoch = entry->metadata.eviction.last_access_epoch,
                                            .members = {{store_.Groups()[g].Id(), entry->location}},
                                            .slru_tier = entry->metadata.eviction.slru_tier};
                        store_.ForEachBoundaryKey(key, 0, [&](std::size_t sg, const CacheKey& sibling) {
                            if (sg == g || !store_.GroupIsState(sg)) {
                                return;
                            }
                            const auto other = store_.Groups()[sg].Index().Inspect(*host_pool_, sibling);
                            if (!other) {
                                return;
                            }
                            if (other->pinned) {
                                any_pinned = true;
                                return;
                            }
                            if (!seen_.contains(other->location)) {
                                copy.members.emplace_back(store_.Groups()[sg].Id(), other->location);
                                const PrefixCacheIndex::EvictionRank cur_r{copy.slru_tier, copy.epoch};
                                const PrefixCacheIndex::EvictionRank oth_r{other->metadata.eviction.slru_tier,
                                                                           other->metadata.eviction.last_access_epoch};
                                if (oth_r > cur_r) {
                                    copy.slru_tier = oth_r.slru_tier;
                                    copy.epoch = oth_r.epoch;
                                }
                            }
                        });
                        plan.non_closed.push_back(std::move(copy));
                        return;
                    }
                    const std::int32_t pos = entry->metadata.eviction.logical_block_index;
                    HostCopyVictim copy{.epoch = entry->metadata.eviction.last_access_epoch,
                                        .members = {{store_.Groups()[g].Id(), entry->location}},
                                        .slru_tier = entry->metadata.eviction.slru_tier,
                                        .position_rank = pos >= 0 ? -pos : 0};
                    if (is_closed) {
                        plan.closed.push_back(std::move(copy));
                    } else {
                        plan.non_closed.push_back(std::move(copy));
                    }
                });
            if (any_pinned || (plan.non_closed.empty() && plan.closed.empty())) {
                subtree_blocked.insert(node);
                continue;
            }
            std::ranges::sort(plan.non_closed, HostCopyOlder);
            std::ranges::sort(plan.closed, HostCopyOlder);
            plan.rank_key = !plan.non_closed.empty() ? plan.non_closed.front() : plan.closed.front();
            plans.emplace(node, std::move(plan));
        }
        auto heap_after = [&](const BoundaryTree::Node* a, const BoundaryTree::Node* b) {
            return HostCopyOlder(plans.at(b).rank_key, plans.at(a).rank_key);
        };
        std::vector<const BoundaryTree::Node*> ready_leaves;
        for (const BoundaryTree::Node* node : postorder) {
            if (const auto pit = plans.find(node); pit != plans.end() && pit->second.remaining_dead_children == 0) {
                ready_leaves.push_back(node);
                std::ranges::push_heap(ready_leaves, heap_after);
            }
        }
        while (!ready_leaves.empty()) {
            std::ranges::pop_heap(ready_leaves, heap_after);
            const BoundaryTree::Node* node = ready_leaves.back();
            ready_leaves.pop_back();
            DeadNodePlan& plan = plans.at(node);
            for (HostCopyVictim& v : plan.non_closed) {
                for (const auto& [g, loc] : v.members) {
                    (void)g;
                    seen_.insert(loc);
                }
                buffered_.push_back(std::move(v));
            }
            for (HostCopyVictim& v : plan.closed) {
                for (const auto& [g, loc] : v.members) {
                    (void)g;
                    seen_.insert(loc);
                }
                buffered_.push_back(std::move(v));
            }
            if (node->parent != nullptr) {
                if (const auto pit = plans.find(node->parent); pit != plans.end()) {
                    --pit->second.remaining_dead_children;
                    if (pit->second.remaining_dead_children == 0) {
                        ready_leaves.push_back(node->parent);
                        std::ranges::push_heap(ready_leaves, heap_after);
                    }
                }
            }
        }
    }

    void loadDeviceStateStage() {
        if (store_.NumStateGroups() == 0) {
            return;
        }
        for (const auto& group : store_.Groups()) {
            if (!store_.GroupIsState(group.Id())) continue;
            const std::int32_t dev_entries = group.Index().NumEntries(store_.DevicePool());
            const std::int32_t host_entries = group.Index().NumEntries(*host_pool_);
            if (dev_entries == 0 || host_entries == 0) continue;

            const auto try_collect = [&](const CacheKey& key, const PrefixCacheIndex::CachedBlockSnapshot& host_entry) {
                if (host_entry.pinned || seen_.contains(host_entry.location) ||
                    key.namespace_id != kDefaultCacheNamespaceId) {
                    return;
                }
                HostCopyVictim copy{host_entry.metadata.eviction.last_access_epoch,
                                    {{group.Id(), host_entry.location}}};
                bool covered = true;
                // Removing a State takes its unpinned siblings too. Every
                // sibling must be on Device before this is a duplicate loss.
                store_.ForEachBoundaryKey(key, 0, [&](std::size_t g, const CacheKey& sibling) {
                    if (!covered || g == group.Id() || !store_.GroupIsState(g)) return;
                    const auto other = store_.Groups()[g].Index().Inspect(*host_pool_, sibling);
                    if (!other || other->pinned) return;
                    if (!store_.Groups()[g].Index().Contains(store_.DevicePool(), sibling)) {
                        covered = false;
                        return;
                    }
                    copy.members.emplace_back(static_cast<std::uint32_t>(g), other->location);
                    copy.epoch = std::max(copy.epoch, other->metadata.eviction.last_access_epoch);
                });
                if (!covered || (enforce_prefix_closure_ && !isVictimShadowEvictable(copy))) return;
                for (const auto& [g, location] : copy.members) seen_.insert(location);
                buffered_.push_back(std::move(copy));
            };

            if (dev_entries < host_entries) {
                group.Index().ForEachEntryWithBoundary(
                    store_.DevicePool(), [&](const CacheKey& key, const auto&, const BoundaryTree::Node* node) {
                        if (key.namespace_id != kDefaultCacheNamespaceId || (node != nullptr && !node->OnHost())) {
                            return;
                        }
                        const auto host_entry = group.Index().Inspect(*host_pool_, key);
                        if (!host_entry) return;
                        try_collect(key, *host_entry);
                    });
            } else {
                group.Index().ForEachEntryWithBoundary(
                    *host_pool_, [&](const CacheKey& key, const auto& entry, const BoundaryTree::Node* node) {
                        if (entry.pinned || seen_.contains(entry.location) ||
                            key.namespace_id != kDefaultCacheNamespaceId || (node != nullptr && !node->OnDevice()) ||
                            !group.Index().Contains(store_.DevicePool(), key)) {
                            return;
                        }
                        try_collect(key, entry);
                    });
            }
        }
        std::ranges::sort(buffered_, use_slru_ ? HostCopyOlder : HostCopyOlderLru);
    }

    bool loadNextDiskCleanEpochLru() {
        if (!disk_clean_initialized_) {
            disk_clean_initialized_ = true;
            for (std::size_t i = 0; i < store_.Groups().size(); ++i) {
                if (store_.Groups()[i].Index().NumDiskCommonEntries(*host_pool_) > 0) {
                    disk_non_leaf_groups_.push_back(i);
                }
            }
            disk_cursors_.resize(disk_non_leaf_groups_.size());
        }
        while (buffered_.empty()) {
            std::optional<PrefixCacheIndex::EvictionRank> min_rank;
            for (std::size_t i = 0; i < disk_non_leaf_groups_.size(); ++i) {
                if (const auto r = store_.Groups()[disk_non_leaf_groups_[i]].Index().PeekDiskCommonRank(
                        *host_pool_, disk_cursors_[i])) {
                    min_rank = min_rank ? std::min(*min_rank, *r) : *r;
                }
            }
            if (!min_rank) {
                return false;
            }
            for (std::size_t i = 0; i < disk_non_leaf_groups_.size(); ++i) {
                const std::size_t g = disk_non_leaf_groups_[i];
                const auto& group = store_.Groups()[g];
                const auto r = group.Index().PeekDiskCommonRank(*host_pool_, disk_cursors_[i]);
                if (!r || *r != *min_rank) continue;
                raw_disk_entries_.clear();
                group.Index().NextDiskCommonRank(*host_pool_, disk_cursors_[i], *min_rank, raw_disk_entries_);
                scanned_disk_clean_candidates_ += raw_disk_entries_.size();
                const bool is_state = store_.GroupIsState(g);
                for (const PrefixCacheIndex::DiskCommonEntry& entry : raw_disk_entries_) {
                    if (seen_.contains(entry.location)) continue;
                    if (!is_state) {
                        seen_.insert(entry.location);
                        buffered_.push_back(HostCopyVictim{.epoch = min_rank->epoch,
                                                           .members = {{group.Id(), entry.location}},
                                                           .is_disk_clean = true});
                        continue;
                    }
                    HostCopyVictim copy{.epoch = min_rank->epoch, .members = {}, .is_disk_clean = true};
                    bool clean = true;
                    std::uint64_t max_epoch = min_rank->epoch;
                    store_.ForEachBoundaryKey(*entry.key, 0, [&](std::size_t sg, const CacheKey& sibling) {
                        if (!clean || !store_.GroupIsState(sg)) return;
                        const auto host = store_.Groups()[sg].Index().Inspect(*host_pool_, sibling);
                        if (!host || host->pinned) return;
                        if (!host->has_disk_peer) {
                            clean = false;
                            return;
                        }
                        max_epoch = std::max(max_epoch, host->metadata.eviction.last_access_epoch);
                        copy.members.emplace_back(static_cast<std::uint32_t>(sg), host->location);
                    });
                    if (!clean || max_epoch > min_rank->epoch) continue;
                    copy.epoch = max_epoch;
                    std::erase_if(copy.members, [&](const auto& member) { return seen_.contains(member.second); });
                    if (copy.members.empty()) continue;
                    for (const auto& [sg, loc] : copy.members) seen_.insert(loc);
                    buffered_.push_back(std::move(copy));
                }
            }
            if (buffered_.size() > 1) {
                std::ranges::sort(buffered_, HostCopyOlderLru);
            }
        }
        return true;
    }

    void recordVictimTaken(const HostCopyVictim& victim) {
        if (!enforce_prefix_closure_ || !auto_record_taken_) {
            return;
        }
        for (const auto& [group_id, location] : victim.members) {
            recordTaken(group_id, location);
        }
    }

    NodeCounts& slruNodeCounts(const BoundaryTree::Node* node) {
        return *slru_->node_counts
                    .TryEmplace(
                        node,
                        NodeCounts{
                            .entries = node->Entries(BoundaryTree::kHost),
                            .non_closed = node->Entries(BoundaryTree::kHost) - node->ClosedEntries(BoundaryTree::kHost),
                            .state = node->StateEntries(BoundaryTree::kHost),
                            .children = node->children_on_host,
                        })
                    .first;
    }

    bool isShadowEvictable(std::uint32_t group_id, CacheBlockLocation location) const {
        if (!enforce_prefix_closure_) {
            return true;
        }
        const BoundaryTree::Node* node = store_.Groups()[group_id].Index().BoundaryOf(*host_pool_, location);
        if (node == nullptr) {
            return true;
        }
        const NodeCounts* st = slru_->node_counts.Find(node);
        const std::int32_t rem_entries = st != nullptr ? st->entries : node->Entries(BoundaryTree::kHost);
        const std::int32_t rem_non_closed =
            st != nullptr ? st->non_closed
                          : (node->Entries(BoundaryTree::kHost) - node->ClosedEntries(BoundaryTree::kHost));
        const std::int32_t rem_state = st != nullptr ? st->state : node->StateEntries(BoundaryTree::kHost);
        const std::int32_t rem_children = st != nullptr ? st->children : node->children_on_host;
        if (store_.Groups()[group_id].Matcher().IsPrefixClosed()) {
            if (rem_children == 0 && rem_non_closed == 0) {
                return true;
            }
            return store_.WritesBackEvictions() && store_.DevicePrefixCovers(*node);
        }
        if (rem_children == 0 || node->PendingHostStores() > 0) {
            return true;
        }
        if (store_.GroupIsState(group_id)) {
            return rem_entries > rem_state;
        }
        return rem_entries > 1;
    }

    bool isVictimShadowEvictable(const HostCopyVictim& victim) const {
        if (!enforce_prefix_closure_) {
            return true;
        }
        for (const auto& [group_id, location] : victim.members) {
            if (!isShadowEvictable(group_id, location)) {
                return false;
            }
        }
        return true;
    }

    void recordTaken(std::uint32_t group_id, CacheBlockLocation location) {
        if (!slru_ || !slru_->taken_recorded.insert(location)) {
            return;
        }
        const BoundaryTree::Node* node = store_.Groups()[group_id].Index().BoundaryOf(*host_pool_, location);
        if (node == nullptr) {
            return;
        }
        NodeCounts& st = slruNodeCounts(node);
        if (st.entries > 0) {
            --st.entries;
        }
        if (!store_.Groups()[group_id].Matcher().IsPrefixClosed()) {
            if (st.non_closed > 0) {
                --st.non_closed;
            }
            if (store_.GroupIsState(group_id) && st.state > 0) {
                --st.state;
            }
            if (st.non_closed == 0 && st.children == 0 && st.entries > 0) {
                unlockDiskCleanClosedParent(node);
            }
        }
        if (st.entries == 0 && node->PendingHostStores() == 0 && node->parent != nullptr) {
            const BoundaryTree::Node* parent = node->parent;
            NodeCounts& parent_st = slruNodeCounts(parent);
            if (parent_st.children > 0) {
                --parent_st.children;
                if (parent_st.children == 0 && parent_st.entries > 0) {
                    if (parent_st.non_closed == 0) {
                        unlockDiskCleanClosedParent(parent);
                    } else {
                        unlockDiskCleanNonClosedParent(parent);
                    }
                }
            }
        }
    }

    bool isLocationPinned(std::uint32_t group_id, CacheBlockLocation location) const noexcept {
        return live_pin_checks_ && store_.Groups()[group_id].Index().IsLocationPinned(*host_pool_, location);
    }

    bool anyMemberPinned(const HostCopyVictim& victim) const noexcept {
        if (!live_pin_checks_) {
            return false;
        }
        for (const auto& [group_id, location] : victim.members) {
            if (store_.Groups()[group_id].Index().IsLocationPinned(*host_pool_, location)) {
                return true;
            }
        }
        return false;
    }

    bool anyMemberSeenOrPinned(const HostCopyVictim& victim) const noexcept {
        for (const auto& [group_id, location] : victim.members) {
            if (seen_.contains(location) || isLocationPinned(group_id, location)) {
                return true;
            }
        }
        return false;
    }

    void unlockDiskCleanClosedParent(const BoundaryTree::Node* parent) {
        store_.ForEachClosedBoundaryKey(*parent, [&](std::size_t g, const CacheKey& key) {
            const CacheGroup& group = store_.Groups()[g];
            const auto entry = group.Index().Inspect(*host_pool_, key);
            if (!entry || entry->pinned || !entry->has_disk_peer || seen_.contains(entry->location) ||
                !slru_->in_disk_clean_unlocked.insert(entry->location)) {
                return;
            }
            const std::int32_t pos = entry->metadata.eviction.logical_block_index;
            slru_->disk_clean_unlocked.push_back(HostCopyVictim{
                .epoch = entry->metadata.eviction.last_access_epoch,
                .members = {{group.Id(), entry->location}},
                .slru_tier = entry->metadata.eviction.slru_tier,
                .position_rank = pos >= 0 ? -pos : 0,
            });
            std::ranges::push_heap(slru_->disk_clean_unlocked, HostCopyAfter);
        });
    }

    void unlockDiskCleanNonClosedParent(const BoundaryTree::Node* parent) {
        HostCopyVictim state_copy{};
        bool state_clean = true;
        bool has_state = false;
        PrefixCacheIndex::EvictionRank max_state_rank{};
        store_.ForEachBoundaryKey(
            CacheKey{.content_hash = parent->hash}, parent->tail_tokens, [&](std::size_t g, const CacheKey& key) {
                const CacheGroup& group = store_.Groups()[g];
                if (group.Matcher().IsPrefixClosed()) {
                    return;
                }
                const auto entry = group.Index().Inspect(*host_pool_, key);
                if (!entry || entry->pinned || seen_.contains(entry->location) ||
                    slru_->taken_recorded.contains(entry->location)) {
                    return;
                }
                if (store_.GroupIsState(g)) {
                    if (!entry->has_disk_peer) {
                        state_clean = false;
                        return;
                    }
                    const PrefixCacheIndex::EvictionRank r{
                        .slru_tier = entry->metadata.eviction.slru_tier,
                        .epoch = entry->metadata.eviction.last_access_epoch,
                    };
                    if (!has_state || r > max_state_rank) {
                        max_state_rank = r;
                    }
                    has_state = true;
                    state_copy.members.emplace_back(group.Id(), entry->location);
                    return;
                }
                if (!entry->has_disk_peer || !slru_->in_disk_clean_unlocked.insert(entry->location)) {
                    return;
                }
                const std::int32_t pos = entry->metadata.eviction.logical_block_index;
                slru_->disk_clean_unlocked.push_back(HostCopyVictim{
                    .epoch = entry->metadata.eviction.last_access_epoch,
                    .members = {{group.Id(), entry->location}},
                    .slru_tier = entry->metadata.eviction.slru_tier,
                    .position_rank = pos >= 0 ? -pos : 0,
                });
                std::ranges::push_heap(slru_->disk_clean_unlocked, HostCopyAfter);
            });
        if (has_state && state_clean && !state_copy.members.empty()) {
            bool any_already = false;
            for (const auto& [g, loc] : state_copy.members) {
                (void)g;
                if (slru_->in_disk_clean_unlocked.contains(loc)) {
                    any_already = true;
                    break;
                }
            }
            if (!any_already) {
                for (const auto& [g, loc] : state_copy.members) {
                    (void)g;
                    slru_->in_disk_clean_unlocked.insert(loc);
                }
                state_copy.epoch = max_state_rank.epoch;
                state_copy.slru_tier = max_state_rank.slru_tier;
                slru_->disk_clean_unlocked.push_back(std::move(state_copy));
                std::ranges::push_heap(slru_->disk_clean_unlocked, HostCopyAfter);
            }
        }
    }

    bool usesDiskCleanStreamOrder(std::size_t group_index) const noexcept {
        if (!use_slru_) {
            return false;
        }
        if (store_.GroupIsState(group_index)) {
            return store_.NumStateGroups() == 1 &&
                   store_.Groups()[group_index].Index().TracksDiskCleanOrder(*host_pool_);
        }
        if (store_.Groups()[group_index].Matcher().IsPrefixClosed()) {
            return enforce_prefix_closure_ && store_.Groups()[group_index].Index().TracksHostLeaves(*host_pool_);
        }
        return store_.Groups()[group_index].Index().TracksDiskCleanOrder(*host_pool_);
    }

    void fillDiskCleanLeafHead(std::size_t li, PrefixCacheIndex::EvictionRank max_rank) {
        const std::size_t g = slru_->disk_leaf_groups[li];
        const CacheGroup& group = store_.Groups()[g];
        const bool is_state = store_.GroupIsState(g);
        while (const auto entry =
                   group.Index().NextDiskCleanHostLeaf(*host_pool_, slru_->disk_leaf_cursors[li], max_rank)) {
            ++scanned_disk_clean_candidates_;
            if (seen_.contains(entry->location) || !isShadowEvictable(group.Id(), entry->location)) {
                continue;
            }
            const std::int32_t pos_rank =
                (!is_state && entry->logical_block_index >= 0) ? -entry->logical_block_index : 0;
            slru_->disk_leaf_heads[li] = HostCopyVictim{
                .epoch = entry->last_access_epoch,
                .members = {{group.Id(), entry->location}},
                .slru_tier = entry->slru_tier,
                .position_rank = pos_rank,
            };
            return;
        }
    }

    std::optional<HostCopyVictim> nextDiskCleanVictim() {
        if (!disk_clean_initialized_) {
            disk_clean_initialized_ = true;
            for (std::size_t i = 0; i < store_.Groups().size(); ++i) {
                if (store_.Groups()[i].Index().NumDiskCommonEntries(*host_pool_) == 0) {
                    continue;
                }
                if (usesDiskCleanStreamOrder(i)) {
                    slru_->disk_leaf_groups.push_back(i);
                } else {
                    disk_non_leaf_groups_.push_back(i);
                }
            }
            disk_cursors_.resize(disk_non_leaf_groups_.size());
            slru_->disk_leaf_cursors.resize(slru_->disk_leaf_groups.size());
            slru_->disk_leaf_heads.resize(slru_->disk_leaf_groups.size());
        }
        while (true) {
            while (!slru_->disk_clean_unlocked.empty()) {
                const HostCopyVictim& front = slru_->disk_clean_unlocked.front();
                if (!anyMemberSeenOrPinned(front) && isVictimShadowEvictable(front)) {
                    break;
                }
                for (const auto& [g, loc] : front.members) {
                    (void)g;
                    slru_->in_disk_clean_unlocked.Erase(loc);
                }
                std::ranges::pop_heap(slru_->disk_clean_unlocked, HostCopyAfter);
                slru_->disk_clean_unlocked.pop_back();
            }
            for (auto& head : slru_->disk_leaf_heads) {
                if (head) {
                    const auto& [head_group, head_loc] = head->members.front();
                    if (seen_.contains(head_loc) || isLocationPinned(head_group, head_loc) ||
                        !isShadowEvictable(head_group, head_loc)) {
                        head.reset();
                    }
                }
            }
            while (buffered_index_ < buffered_.size() && (anyMemberPinned(buffered_[buffered_index_]) ||
                                                          !isVictimShadowEvictable(buffered_[buffered_index_]))) {
                for (const auto& [group_id, location] : buffered_[buffered_index_].members) {
                    (void)group_id;
                    seen_.Erase(location);
                }
                ++buffered_index_;
            }
            if (buffered_index_ >= buffered_.size()) {
                buffered_.clear();
                buffered_index_ = 0;
            }

            std::optional<PrefixCacheIndex::EvictionRank> min_rank;
            const auto consider_rank = [&](PrefixCacheIndex::EvictionRank rank) {
                if (!min_rank || rank < *min_rank) {
                    min_rank = rank;
                }
            };
            if (!slru_->disk_clean_unlocked.empty()) {
                consider_rank({.slru_tier = slru_->disk_clean_unlocked.front().slru_tier,
                               .epoch = slru_->disk_clean_unlocked.front().epoch});
            }
            if (buffered_index_ < buffered_.size()) {
                consider_rank(
                    {.slru_tier = buffered_[buffered_index_].slru_tier, .epoch = buffered_[buffered_index_].epoch});
            }
            for (std::size_t li = 0; li < slru_->disk_leaf_groups.size(); ++li) {
                if (slru_->disk_leaf_heads[li]) {
                    consider_rank({.slru_tier = slru_->disk_leaf_heads[li]->slru_tier,
                                   .epoch = slru_->disk_leaf_heads[li]->epoch});
                } else if (const auto rank =
                               store_.Groups()[slru_->disk_leaf_groups[li]].Index().PeekDiskCleanHostLeafRank(
                                   *host_pool_, slru_->disk_leaf_cursors[li])) {
                    consider_rank(*rank);
                }
            }
            if (buffered_.empty()) {
                for (std::size_t i = 0; i < disk_non_leaf_groups_.size(); ++i) {
                    const std::size_t g = disk_non_leaf_groups_[i];
                    if (const auto rank =
                            store_.Groups()[g].Index().PeekDiskCommonRank(*host_pool_, disk_cursors_[i])) {
                        consider_rank(*rank);
                    }
                }
            }
            if (!min_rank) {
                return std::nullopt;
            }

            bool advanced_empty = false;
            for (std::size_t li = 0; li < slru_->disk_leaf_groups.size(); ++li) {
                if (slru_->disk_leaf_heads[li]) {
                    continue;
                }
                const auto rank = store_.Groups()[slru_->disk_leaf_groups[li]].Index().PeekDiskCleanHostLeafRank(
                    *host_pool_, slru_->disk_leaf_cursors[li]);
                if (rank && *rank <= *min_rank) {
                    fillDiskCleanLeafHead(li, *min_rank);
                    if (!slru_->disk_leaf_heads[li]) {
                        advanced_empty = true;
                    }
                }
            }
            if (buffered_.empty() && !disk_non_leaf_groups_.empty()) {
                bool non_leaf_due = false;
                for (std::size_t i = 0; i < disk_non_leaf_groups_.size(); ++i) {
                    const auto rank = store_.Groups()[disk_non_leaf_groups_[i]].Index().PeekDiskCommonRank(
                        *host_pool_, disk_cursors_[i]);
                    if (rank && *rank <= *min_rank) {
                        non_leaf_due = true;
                        break;
                    }
                }
                if (non_leaf_due) {
                    loadDiskCleanNonLeafRank(*min_rank);
                    if (buffered_.empty()) {
                        advanced_empty = true;
                    }
                }
            }
            if (advanced_empty) {
                continue;
            }

            enum class Winner : std::uint8_t { kNone, kUnlocked, kBuffered, kLeaf } winner = Winner::kNone;
            const HostCopyVictim* best = nullptr;
            std::size_t winner_leaf_idx = 0;
            const auto consider_victim = [&](const HostCopyVictim& cand, Winner kind, std::size_t leaf_idx) {
                if (best == nullptr || HostCopyOlder(cand, *best)) {
                    best = &cand;
                    winner = kind;
                    winner_leaf_idx = leaf_idx;
                }
            };
            if (!slru_->disk_clean_unlocked.empty()) {
                consider_victim(slru_->disk_clean_unlocked.front(), Winner::kUnlocked, 0);
            }
            if (buffered_index_ < buffered_.size()) {
                consider_victim(buffered_[buffered_index_], Winner::kBuffered, 0);
            }
            for (std::size_t li = 0; li < slru_->disk_leaf_groups.size(); ++li) {
                if (slru_->disk_leaf_heads[li]) {
                    consider_victim(*slru_->disk_leaf_heads[li], Winner::kLeaf, li);
                }
            }
            if (winner == Winner::kNone) {
                continue;
            }
            if (winner == Winner::kUnlocked) {
                std::ranges::pop_heap(slru_->disk_clean_unlocked, HostCopyAfter);
                HostCopyVictim victim = std::move(slru_->disk_clean_unlocked.back());
                slru_->disk_clean_unlocked.pop_back();
                for (const auto& [g, loc] : victim.members) {
                    (void)g;
                    slru_->in_disk_clean_unlocked.Erase(loc);
                    seen_.insert(loc);
                }
                return victim;
            }
            if (winner == Winner::kBuffered) {
                return std::move(buffered_[buffered_index_++]);
            }
            HostCopyVictim victim = std::move(*slru_->disk_leaf_heads[winner_leaf_idx]);
            slru_->disk_leaf_heads[winner_leaf_idx].reset();
            seen_.insert(victim.members.front().second);
            return victim;
        }
    }

    void loadDiskCleanNonLeafRank(PrefixCacheIndex::EvictionRank target_rank) {
        for (std::size_t i = 0; i < disk_non_leaf_groups_.size(); ++i) {
            const std::size_t g = disk_non_leaf_groups_[i];
            const auto& group = store_.Groups()[g];
            const auto rank = group.Index().PeekDiskCommonRank(*host_pool_, disk_cursors_[i]);
            if (!rank || *rank != target_rank) continue;
            raw_disk_entries_.clear();
            group.Index().NextDiskCommonRank(*host_pool_, disk_cursors_[i], target_rank, raw_disk_entries_);
            scanned_disk_clean_candidates_ += raw_disk_entries_.size();
            const bool is_state = store_.GroupIsState(g);
            for (const PrefixCacheIndex::DiskCommonEntry& entry : raw_disk_entries_) {
                if (seen_.contains(entry.location)) continue;
                if (!is_state) {
                    if (enforce_prefix_closure_ && !isShadowEvictable(group.Id(), entry.location)) {
                        continue;
                    }
                    seen_.insert(entry.location);
                    const std::int32_t pos_rank =
                        (use_slru_ && entry.logical_block_index >= 0) ? -entry.logical_block_index : 0;
                    buffered_.push_back(HostCopyVictim{
                        .epoch = target_rank.epoch,
                        .members = {{group.Id(), entry.location}},
                        .slru_tier = target_rank.slru_tier,
                        .position_rank = pos_rank,
                    });
                    continue;
                }
                // Multi-State boundaries rank by max(unpinned sibling
                // EvictionRank) with members ordered by ascending group_id.
                // Defer while any sibling has a strictly higher rank;
                // visiting that sibling at max_rank emits the boundary in
                // exact order.
                HostCopyVictim copy{.epoch = target_rank.epoch, .members = {}, .slru_tier = target_rank.slru_tier};
                bool clean = true;
                PrefixCacheIndex::EvictionRank max_sibling_rank = target_rank;
                store_.ForEachBoundaryKey(*entry.key, 0, [&](std::size_t sg, const CacheKey& sibling) {
                    if (!clean || !store_.GroupIsState(sg)) return;
                    const auto host = store_.Groups()[sg].Index().Inspect(*host_pool_, sibling);
                    if (!host || host->pinned) return;
                    if (!host->has_disk_peer) {
                        clean = false;
                        return;
                    }
                    const PrefixCacheIndex::EvictionRank sibling_rank{
                        .slru_tier = host->metadata.eviction.slru_tier,
                        .epoch = host->metadata.eviction.last_access_epoch,
                    };
                    max_sibling_rank = std::max(max_sibling_rank, sibling_rank);
                    copy.members.emplace_back(static_cast<std::uint32_t>(sg), host->location);
                });
                if (!clean || max_sibling_rank > target_rank) continue;
                copy.epoch = max_sibling_rank.epoch;
                copy.slru_tier = max_sibling_rank.slru_tier;
                std::erase_if(copy.members, [&](const auto& member) { return seen_.contains(member.second); });
                if (copy.members.empty() || (enforce_prefix_closure_ && !isVictimShadowEvictable(copy))) continue;
                for (const auto& [sg, loc] : copy.members) seen_.insert(loc);
                buffered_.push_back(std::move(copy));
            }
        }
        if (buffered_.size() > 1) {
            std::ranges::sort(buffered_, HostCopyOlder);
        }
    }

    const CacheStore& store_;
    const BlockPool* host_pool_;
    const BlockPool* disk_pool_;
    bool use_slru_{false};
    bool enforce_prefix_closure_{false};
    bool auto_record_taken_{true};
    bool live_pin_checks_{false};
    Stage stage_;
    static constexpr std::size_t kInlineScratchBytes = 4 * 1024;
    alignas(std::max_align_t) std::byte scratch_buf_[kInlineScratchBytes];
    std::pmr::monotonic_buffer_resource scratch_{scratch_buf_, sizeof(scratch_buf_)};
    FlatHashSet<CacheBlockLocation> seen_{&scratch_};
    std::unique_ptr<SlruState> slru_;
    std::vector<HostCopyVictim> buffered_;
    std::size_t buffered_index_{0};
    bool kv_dup_initialized_{false};
    std::unique_ptr<HostKvDuplicateCursor> kv_dup_cursor_;
    bool disk_clean_initialized_{false};
    std::vector<std::size_t> disk_non_leaf_groups_;
    std::vector<PrefixCacheIndex::DiskCommonCursor> disk_cursors_;
    std::vector<PrefixCacheIndex::DiskCommonEntry> raw_disk_entries_;
    std::size_t scanned_disk_clean_candidates_{0};
};

HostCopyCursor::HostCopyCursor(const CacheStore& store, bool disk_clean_only, bool auto_record_taken)
    : state_{std::make_unique<State>(store, disk_clean_only, auto_record_taken)} {}
HostCopyCursor::~HostCopyCursor() = default;
HostCopyCursor::HostCopyCursor(HostCopyCursor&&) noexcept = default;
HostCopyCursor& HostCopyCursor::operator=(HostCopyCursor&&) noexcept = default;

std::optional<HostCopyVictim> HostCopyCursor::Next() {
    return state_ ? state_->Next() : std::nullopt;
}

void HostCopyCursor::NotifyTaken(std::uint32_t group_id, CacheBlockLocation location) {
    if (state_) {
        state_->NotifyTaken(group_id, location);
    }
}

void HostCopyCursor::EnableLivePinChecks() noexcept {
    if (state_) {
        state_->EnableLivePinChecks();
    }
}

std::size_t HostCopyCursor::ScannedDiskCleanCandidates() const noexcept {
    return state_ ? state_->ScannedDiskCleanCandidates() : 0;
}

std::vector<HostCopyVictim> HostCopiesBeforeDirty(const CacheStore& store) {
    if (!store.DiskPool() || !store.HostPool()) return {};
    std::vector<HostCopyVictim> result;
    HostCopyCursor cursor{store, /*disk_clean_only=*/false, /*auto_record_taken=*/true};
    while (auto copy = cursor.Next()) {
        result.push_back(std::move(*copy));
    }
    return result;
}

std::vector<HostCopyVictim> DiskCleanHostCopies(const CacheStore& store) {
    if (!store.DiskPool() || !store.HostPool()) return {};
    std::vector<HostCopyVictim> result;
    HostCopyCursor cursor{store, /*disk_clean_only=*/true, /*auto_record_taken=*/true};
    while (auto copy = cursor.Next()) {
        result.push_back(std::move(*copy));
    }
    return result;
}

HostCache::HostPlacementPlan HostCache::planHostSegments(std::span<const std::uint32_t> group_ids,
                                                         std::span<const std::int32_t> buckets,
                                                         std::span<const HostSegmentRows> segments) const {
    _assert(store_.HostPool() != nullptr, "Host placement requires a host pool");
    _assert(group_ids.size() == buckets.size(), "Host allocation needs one bucket per requested block");

    std::size_t next_row = 0;
    for (const HostSegmentRows& segment : segments) {
        _assert(segment.first_row == next_row && segment.past_end_row >= segment.first_row,
                "Host segments cover the rows in order");
        next_row = segment.past_end_row;
    }
    _assert(next_row == group_ids.size(), "Host segments cover every row");
    // The placed segments' rows by group and bucket, the demand the shadow
    // fits: every segment's to begin with.
    std::vector<BlockPlacementDemand> block_demands(store_.Groups().size());
    for (std::size_t i = 0; i < store_.Groups().size(); ++i) {
        block_demands[i].blocks_by_bucket.assign(static_cast<std::size_t>(store_.Groups()[i].Allocator().ShardCount()),
                                                 0);
    }
    for (std::size_t row = 0; row < group_ids.size(); ++row) {
        _assert(group_ids[row] < store_.Groups().size(), "Host block group id out of range");
        _assert(buckets[row] >= 0 && buckets[row] < store_.Groups()[group_ids[row]].Allocator().ShardCount(),
                "Host block bucket is outside the group's shard count");
        ++block_demands[group_ids[row]].blocks_by_bucket[static_cast<std::size_t>(buckets[row])];
    }
    if (store_.UsesGds()) {
        std::vector<std::size_t> ends;
        for (const auto& segment : segments) ends.push_back(segment.past_end_row);
        auto selected = PlanTieredHostAllocation(store_, evictor_.GdsRanker(), group_ids, buckets, ends, true, true);
        HostPlacementPlan plan;
        plan.num_placed = selected.accepted_segments;
        plan.tiered = std::move(selected.plan);
        return plan;
    }
    ShadowOccupancy shadow{*store_.HostPool(), store_.Groups()};
    // Nothing is evicted while free capacity fits every segment.
    std::int64_t removals_until_fit = shadow.RemovalShortfall(block_demands);
    if (removals_until_fit == 0) {
        return HostPlacementPlan{.num_placed = segments.size()};
    }
    if (store_.UsesSlru() && store_.NumStateGroups() == 0 && store_.HasPrefixClosedGroups() &&
        !store_.Boundaries().HasDeadOrGapNodes() && std::ranges::all_of(store_.Groups(), [](const CacheGroup& group) {
            return group.Spec().replayable || group.Matcher().IsPrefixClosed();
        })) {
        return planPureKvSlruHostSegments(group_ids, buckets, segments, block_demands, shadow, removals_until_fit);
    }
    // These snapshots and indexes live for one plan only. Allocate their
    // nodes together and release them after producing the owning result.
    static constexpr std::size_t kInlineScratchBytes = 4 * 1024;
    alignas(std::max_align_t) std::byte scratch_buf[kInlineScratchBytes];
    std::pmr::monotonic_buffer_resource scratch{scratch_buf, sizeof(scratch_buf)};
    std::size_t num_placed_segments = segments.size();

    // What one victim takes from the Host: its entries in eviction order
    // (the deepest node first, a node's checkpoints before its other
    // entries), the nodes whose Host page (their KV entries) it takes, the
    // nearest node at or above it whose Host page it leaves
    // (nearest_untaken_page: a page whose checkpoints alone it takes is that
    // page itself), the counters of its class, and whether the placed segments
    // still need it (required: false once the restore pass returns it).
    struct Victim {
        std::vector<std::pair<std::uint32_t, CacheBlockLocation>> members{};
        std::vector<const BoundaryTree::Node*> nodes_with_page_taken{};
        const BoundaryTree::Node* nearest_untaken_page{nullptr};
        CacheEvictor::HostEvictionCounts CacheEvictor::HostEvictionStats::*reason{nullptr};
        bool required{true};
    };
    std::vector<Victim> victims;
    FlatHashSet<CacheBlockLocation> taken{&scratch};
    const CheckpointAging aging = history_.CheckpointAgingFor(CacheTier::kHost);
    // Aged checkpoints a taken descendant turned back into leaves.
    std::pmr::unordered_set<const BoundaryTree::Node*> unaged{&scratch};
    const auto taken_from_host = [&](const ContentHash& hash) {
        for (std::size_t i = 0; i < store_.Groups().size(); ++i) {
            if (!store_.GroupIsState(i)) {
                continue;
            }
            const auto entry = store_.Groups()[i].Index().Inspect(
                *store_.HostPool(), CacheKey{.group_id = store_.Groups()[i].Id(), .content_hash = hash});
            if (entry && taken.contains(entry->location)) {
                return true;
            }
        }
        return false;
    };
    // Per node, how many Host checkpoint boundaries at or under it a victim
    // takes.
    std::pmr::unordered_map<const BoundaryTree::Node*, std::int32_t> taken_checkpoint_boundary_counts{&scratch};
    // The restore pass needs to know whether a parent page is still
    // selected. Taking only a node's checkpoints leaves its page in place.
    FlatHashSet<const BoundaryTree::Node*> pages_taken{&scratch};
    const auto num_remaining_host_checkpoint_boundaries = [&](const BoundaryTree::Node& node) {
        const auto it = taken_checkpoint_boundary_counts.find(&node);
        return node.checkpoint_boundaries_in_subtree[BoundaryTree::kHost] -
               (it == taken_checkpoint_boundary_counts.end() ? 0 : it->second);
    };
    // A plan changes only shadow occupancy. Reuse non-owning Host snapshots
    // while ranking and expanding its victims; the next plan reads them anew.
    struct HostEntry {
        std::uint32_t group_id{0};
        CacheBlockLocation location;
        bool in_use{false};
        std::uint64_t last_access_epoch{0};
        // A checkpoint that counts as demoted (CacheEvictor::IsDemotedEntry); read for State
        // entries only.
        bool demoted{false};
        // The Disk holds its key too: the Host copy is clean, and dropping it
        // loses nothing a prefetch cannot read back (docs/rfcs/0006-disk-tier.md).
        // Keep clean-evictability rules here in sync with `CleanReserveStatus` below.
        bool on_disk{false};
        // SLRU tier on Host (0 = Probationary, 1 = Protected).
        std::uint8_t slru_tier{0};
    };
    const BlockPool* disk_pool = store_.DiskPool();
    const bool demotes_checkpoints = evictor_.DemotesCheckpoints();
    struct HostEntries {
        explicit HostEntries(std::pmr::memory_resource* resource) : states{resource}, all{resource} {}
        std::pmr::vector<HostEntry> states;
        std::pmr::vector<HostEntry> all;
        bool states_loaded{false};
        bool all_loaded{false};
    };
    std::pmr::unordered_map<const BoundaryTree::Node*, HostEntries> host_entries{&scratch};
    const auto entries_for = [&](const BoundaryTree::Node& node) -> HostEntries& {
        return host_entries.try_emplace(&node, &scratch).first->second;
    };
    const auto states_of = [&](const BoundaryTree::Node& node) -> const std::pmr::vector<HostEntry>& {
        HostEntries& entries = entries_for(node);
        if (!entries.states_loaded) {
            const std::span<const BoundaryTree::HostStateMember> members = node.HostStateMembers();
            entries.states.reserve(members.size());
            for (const BoundaryTree::HostStateMember& member : members) {
                entries.states.push_back(HostEntry{.group_id = member.group_id,
                                                   .location = (*member.block)->Location(),
                                                   .in_use = !member.block->unique(),
                                                   .last_access_epoch = *member.epoch,
                                                   .demoted = demotes_checkpoints && *member.demoted,
                                                   .on_disk = member.on_disk,
                                                   .slru_tier = *member.slru_tier});
            }
            entries.states_loaded = true;
        }
        return entries.states;
    };
    const auto host_entries_of = [&](const BoundaryTree::Node& node) -> const std::pmr::vector<HostEntry>& {
        HostEntries& entries = entries_for(node);
        if (!entries.all_loaded) {
            const std::pmr::vector<HostEntry>& states = states_of(node);
            // The boundary counts all its indexed Host entries, including State.
            entries.all.reserve(static_cast<std::size_t>(node.Entries(BoundaryTree::kHost)));
            entries.all = states;
            store_.ForEachBoundaryKey(
                CacheKey{.content_hash = node.hash}, node.tail_tokens, [&](std::size_t i, const CacheKey& key) {
                    if (store_.GroupIsState(i)) {
                        return;
                    }
                    if (const auto entry = store_.Groups()[i].Index().Inspect(*store_.HostPool(), key)) {
                        entries.all.push_back(HostEntry{.group_id = store_.Groups()[i].Id(),
                                                        .location = entry->location,
                                                        .in_use = entry->pinned,
                                                        .last_access_epoch = entry->metadata.eviction.last_access_epoch,
                                                        .demoted = false,
                                                        .on_disk = entry->has_disk_peer,
                                                        .slru_tier = entry->metadata.eviction.slru_tier});
                    }
                });
            entries.all_loaded = true;
        }
        return entries.all;
    };
    // The Host entries of one node no victim takes yet, its checkpoints first.
    const auto untaken_entries_of = [&](const BoundaryTree::Node& node) {
        const auto& snapshot = host_entries_of(node);
        std::vector<HostEntry> entries(snapshot.begin(), snapshot.end());
        std::erase_if(entries, [&](const HostEntry& entry) { return taken.contains(entry.location); });
        return entries;
    };
    // The newest access epoch of a node's entries on one tier (of its KV
    // entries alone when kv_only), nullopt when the tier holds none.
    const auto newest_epoch = [&](const BlockPool& pool, const BoundaryTree::Node& node, bool kv_only) {
        std::optional<std::uint64_t> newest;
        if (&pool == store_.HostPool()) {
            for (const HostEntry& entry : host_entries_of(node)) {
                if (!kv_only || !store_.GroupIsState(entry.group_id)) {
                    newest = std::max(newest.value_or(0), entry.last_access_epoch);
                }
            }
            return newest;
        }
        store_.ForEachBoundaryKey(
            CacheKey{.content_hash = node.hash}, node.tail_tokens, [&](std::size_t i, const CacheKey& key) {
                if (kv_only && store_.GroupIsState(i)) {
                    return;
                }
                if (const auto entry = store_.Groups()[i].Index().Inspect(pool, key)) {
                    newest = std::max(newest.value_or(0), entry->metadata.eviction.last_access_epoch);
                }
            });
        return newest;
    };

    // Keep aligned checkpoints at their State LRU rank: a later prompt can
    // diverge before the deeper frontier even within the same request cohort.
    // A continued tail retains its existing priority so old input tails do
    // not crowd out other sessions after the request has moved on.
    const auto device_continues_checkpoint = [&](const BoundaryTree::Node& checkpoint) {
        const std::uint64_t epoch = checkpoint.LatestStateAccessEpoch();
        if (checkpoint.tail_tokens == 0 || epoch == 0) {
            return false;
        }
        const BoundaryTree::Node* root = checkpoint.parent;
        if (root == nullptr) {
            return false;
        }
        for (const BoundaryTree::Node* node : store_.Boundaries().DeviceCheckpointsAtStateEpoch(epoch)) {
            if (node->boundary_tokens <= checkpoint.boundary_tokens) {
                continue;
            }
            for (const BoundaryTree::Node* ancestor = node; ancestor != nullptr; ancestor = ancestor->parent) {
                if (ancestor == root) {
                    return true;
                }
            }
        }
        return false;
    };

    // A candidate victim's node and its rank, the smallest first: by class
    // (VictimClass: a dead entry, a duplicate or a superseded checkpoint
    // boundary, Host-only cache the Disk holds, the rest of the Host-only
    // cache), then by epoch -- a dead entry's and
    // Host-only checkpoint's newest State entry (a KV-only node's newest
    // Host entry), oldest first; a duplicate's or
    // superseded checkpoint boundary's Device copy, newest first, since the
    // Device keeps that one longest -- then the shallower boundary, keeping
    // the longer frontier as Device eviction does, then the candidate
    // node's first Host entry. An aged Host-only checkpoint ranks as
    // CheckpointAging says: the larger distance first, then the older. A
    // Host-only checkpoint boundary whose every Host checkpoint is demoted
    // (SetCheckpointDemotion) ranks in a class of its own, whatever its pages'
    // dates: the placement below takes it after the Host copies of KV a
    // request holds on the Device and before the copies of unheld Device KV.
    // Clean Host-only cache -- every Host entry its victim takes is on the
    // Disk too -- goes after every Device-covered copy and before any dirty
    // entry (docs/rfcs/0006-disk-tier.md, Invariant 3).
    enum class VictimClass : std::uint8_t { kDead, kCoveredByDevice, kDemoted, kClean, kHostTailCheckpoint, kHostOnly };
    // Nodes ranked clean whose victim turned out to take a dirty Host entry
    // (one under them, or a page above): they rank as dirty Host-only cache.
    std::pmr::unordered_set<const BoundaryTree::Node*> takes_dirty{&scratch};
    struct Candidate {
        const BoundaryTree::Node* candidate_node{nullptr};
        VictimClass victim_class{VictimClass::kDead};
        // SLRU tier on Host (0 = Probationary, 1 = Protected; always 0 under LRU).
        std::uint8_t slru_tier{0};
        // The epoch above, complemented for kCoveredByDevice so its newest
        // goes first.
        std::uint64_t epoch_sort_key{0};
        std::int32_t aged_distance{0};
        // An aged checkpoint's own State epoch, which its rank at the cutoff
        // hides; 0 otherwise.
        std::uint64_t aged_epoch{0};
        // +boundary_tokens under LRU/State; -boundary_tokens for KV-only SLRU
        // so equal-epoch 1-shot tail leaves evict before shorter roots.
        std::int32_t boundary_order{0};
        CacheBlockLocation first_entry_location;
        CacheEvictor::HostEvictionCounts CacheEvictor::HostEvictionStats::*reason{nullptr};
    };
    const auto rank_tuple = [](VictimClass victim_class, std::uint8_t slru_tier, std::uint64_t epoch_sort_key,
                               std::int32_t aged_distance, std::uint64_t aged_epoch, std::int32_t boundary_order,
                               std::int32_t lcm_block_id, std::int32_t slot_index) {
        return std::tuple{victim_class, slru_tier,      epoch_sort_key, -aged_distance,
                          aged_epoch,   boundary_order, lcm_block_id,   slot_index};
    };
    const auto candidate_rank = [&](const Candidate& c) {
        return rank_tuple(c.victim_class, c.slru_tier, c.epoch_sort_key, c.aged_distance, c.aged_epoch,
                          c.boundary_order, c.first_entry_location.lcm_block_id, c.first_entry_location.slot_index);
    };
    using RankKey = decltype(candidate_rank(std::declval<const Candidate&>()));
    const auto ranks_after = [&](const Candidate& lhs, const Candidate& rhs) {
        return candidate_rank(lhs) > candidate_rank(rhs);
    };
    std::priority_queue<Candidate, std::pmr::vector<Candidate>, decltype(ranks_after)> candidates{
        ranks_after, std::pmr::vector<Candidate>{&scratch}};
    const bool use_slru = store_.UsesSlru();
    const auto add_candidate = [&](const BoundaryTree::Node& node) -> std::optional<RankKey> {
        // A Host-only checkpoint's rank and first location come from State.
        // Read its history only when its class needs it or it becomes a victim.
        std::size_t num_checkpoint_entries = 0;
        std::size_t num_demoted_checkpoint_entries = 0;
        PrefixCacheIndex::EvictionRank state_rank{};
        bool has_state_rank = false;
        std::optional<CacheBlockLocation> first_entry_location;
        for (const HostEntry& entry : states_of(node)) {
            if (!taken.contains(entry.location)) {
                ++num_checkpoint_entries;
                num_demoted_checkpoint_entries += entry.demoted ? 1 : 0;
                const PrefixCacheIndex::EvictionRank entry_rank{
                    .slru_tier = use_slru ? entry.slru_tier : std::uint8_t{0},
                    .epoch = entry.last_access_epoch,
                };
                if (!has_state_rank || entry_rank > state_rank) {
                    state_rank = entry_rank;
                    has_state_rank = true;
                }
                if (!first_entry_location) {
                    first_entry_location = entry.location;
                }
            }
        }
        if (!first_entry_location) {
            for (const HostEntry& entry : host_entries_of(node)) {
                if (!taken.contains(entry.location)) {
                    first_entry_location = entry.location;
                    break;
                }
            }
        }
        if (!first_entry_location) {
            return std::nullopt;
        }
        Candidate candidate{
            .candidate_node = &node,
            .boundary_order = (use_slru && num_checkpoint_entries == 0) ? -node.boundary_tokens : node.boundary_tokens,
            .first_entry_location = *first_entry_location};
        // A Device checkpoint can still need this Host history, especially
        // a window absent on the Device, or other State groups split across
        // tiers. Incomplete Host State alone does not make these entries
        // dead; they keep their ordinary eviction ranking.
        const bool no_device_checkpoint = node.checkpoint_boundaries_in_subtree[BoundaryTree::kDevice] == 0;
        const bool dead = (node.tail_tokens > 0 && !store_.Boundaries().Tails().Contains(node.hash)) ||
                          (no_device_checkpoint &&
                           ((num_checkpoint_entries > 0 &&
                             num_checkpoint_entries < static_cast<std::size_t>(store_.NumStateGroups())) ||
                            (store_.NumStateGroups() > 0 && num_remaining_host_checkpoint_boundaries(node) == 0)));
        const BoundaryTree::Node* page = node.tail_tokens > 0 ? node.parent : &node;
        const std::int32_t num_deeper_device_checkpoint_boundaries =
            page == nullptr ? 0
                            : page->checkpoint_boundaries_in_subtree[BoundaryTree::kDevice] -
                                  (page->HasCheckpoint(BoundaryTree::kDevice) ? 1 : 0);
        if (dead) {
            candidate.victim_class = VictimClass::kDead;
            candidate.epoch_sort_key = *newest_epoch(*store_.HostPool(), node, /*kv_only=*/false);
            candidate.reason = &CacheEvictor::HostEvictionStats::dead_entry;
        } else if ((store_.NumStateGroups() == 0 || node.HasCheckpoint(BoundaryTree::kDevice)) &&
                   store_.DeviceBoundaryResidency(CacheKey{.content_hash = node.hash}, node.tail_tokens) ==
                       CacheStore::BoundaryResidency::kComplete) {
            candidate.victim_class = VictimClass::kCoveredByDevice;
            candidate.epoch_sort_key = ~*newest_epoch(store_.DevicePool(), node, /*kv_only=*/false);
            candidate.reason = &CacheEvictor::HostEvictionStats::duplicate;
        } else if (const std::optional<std::uint64_t> superseding_epoch =
                       num_checkpoint_entries > 0 && num_deeper_device_checkpoint_boundaries >= 1 &&
                               device_continues_checkpoint(node)
                           ? newest_epoch(store_.DevicePool(), *page, /*kv_only=*/true)
                           : std::nullopt) {
            candidate.victim_class = VictimClass::kCoveredByDevice;
            candidate.epoch_sort_key = ~*superseding_epoch;
            candidate.reason = &CacheEvictor::HostEvictionStats::superseded;
        } else {
            candidate.victim_class = VictimClass::kHostOnly;
            if (num_checkpoint_entries > 0) {
                // A longer resume touches this page's KV without using its
                // checkpoint. Rank the State by its own accesses, so that KV
                // traversal does not keep an unused checkpoint young.
                candidate.epoch_sort_key = state_rank.epoch;
                if (aging.tree != nullptr && state_rank.epoch >= aging.cutoff_epoch && !unaged.contains(&node)) {
                    candidate.aged_distance = aging.tree->AgedDistance(node.hash, CacheTier::kHost);
                    if (candidate.aged_distance != 0) {
                        candidate.epoch_sort_key = aging.cutoff_epoch;
                        candidate.aged_epoch = state_rank.epoch;
                    }
                }
                if (num_demoted_checkpoint_entries == num_checkpoint_entries) {
                    candidate.victim_class = VictimClass::kDemoted;
                }
            } else {
                candidate.epoch_sort_key = *newest_epoch(*store_.HostPool(), node, /*kv_only=*/false);
            }
            if (use_slru && candidate.victim_class == VictimClass::kHostOnly) {
                if (num_checkpoint_entries > 0) {
                    candidate.slru_tier = state_rank.slru_tier;
                } else {
                    PrefixCacheIndex::EvictionRank max_rank{};
                    bool has_rank = false;
                    for (const HostEntry& entry : host_entries_of(node)) {
                        if (!taken.contains(entry.location)) {
                            const PrefixCacheIndex::EvictionRank entry_rank{
                                .slru_tier = entry.slru_tier,
                                .epoch = entry.last_access_epoch,
                            };
                            if (!has_rank || entry_rank > max_rank) {
                                max_rank = entry_rank;
                                has_rank = true;
                            }
                        }
                    }
                    candidate.slru_tier = max_rank.slru_tier;
                    candidate.epoch_sort_key = max_rank.epoch;
                }
            }
            candidate.reason = &CacheEvictor::HostEvictionStats::lru;
            // A checkpoint is judged by its State here, as it ranks; the
            // victim it becomes is checked whole when it is taken.
            if (candidate.victim_class == VictimClass::kHostOnly && disk_pool != nullptr &&
                !takes_dirty.contains(&node) &&
                std::ranges::all_of(
                    num_checkpoint_entries > 0 ? states_of(node) : host_entries_of(node),
                    [&](const HostEntry& entry) { return taken.contains(entry.location) || entry.on_disk; })) {
                candidate.victim_class = VictimClass::kClean;
                candidate.reason = &CacheEvictor::HostEvictionStats::clean;
            } else if (store_.EvictionConfig().evict_host_tail_checkpoints_first &&
                       candidate.victim_class == VictimClass::kHostOnly && node.tail_tokens > 0 &&
                       num_checkpoint_entries > 0) {
                // An exact tail serves only continuations of its partial page.
                candidate.victim_class = VictimClass::kHostTailCheckpoint;
            }
        }
        const RankKey rank = candidate_rank(candidate);
        candidates.push(candidate);
        return rank;
    };

    const auto find_pinned_host_state = [](const BoundaryTree::Node& node) -> const CacheBlockRef* {
        if (node.PinnedHostEntries() == 0) {
            return nullptr;
        }
        for (const BoundaryTree::HostStateMember& member : node.HostStateMembers()) {
            if (!member.block->unique()) {
                return member.block;
            }
        }
        return nullptr;
    };

    // Nodes already added from initial sources (checkpointless leaves, dead
    // Host states, Device-covered/superseded checkpoints, aged checkpoints, or
    // the ordered Host State buckets), so no node enters twice.
    FlatHashSet<const BoundaryTree::Node*> queued_initial{&scratch};
    std::vector<HostPlacementPlan::DiscoveredHostStatePin> discovered_host_state_pins;

    // Seed every checkpointless Host leaf (every Host leaf without State
    // groups; only Host leaves with no Host checkpoint in their subtree when
    // State groups exist).
    for (const BoundaryTree::Node* leaf = store_.Boundaries().FirstCheckpointlessHostLeaf(); leaf != nullptr;
         leaf = leaf->next_checkpointless_host_leaf) {
        if (queued_initial.insert(leaf)) {
            add_candidate(*leaf);
        }
    }

    // Seed every kDead and kCoveredByDevice (duplicate or superseded) Host
    // State checkpoint from BoundaryTree's targeted lists so the ordered Host
    // State buckets below only need to serve kDemoted..kHostOnly lazily.
    const bool has_host_state_ranking = store_.Boundaries().RanksHostStateSegments();
    if (has_host_state_ranking) {
        for (const BoundaryTree::Node* node = store_.Boundaries().FirstDeadHostState(); node != nullptr;
             node = node->NextDeadHostState()) {
            if (((node->tail_tokens > 0 && !store_.Boundaries().Tails().Contains(node->hash)) ||
                 node->checkpoint_boundaries_in_subtree[BoundaryTree::kDevice] == 0) &&
                find_pinned_host_state(*node) == nullptr && queued_initial.insert(node)) {
                add_candidate(*node);
            }
        }
        for (const BoundaryTree::Node* node = store_.Boundaries().FirstHostDeviceCheckpoint(); node != nullptr;
             node = node->NextHostDeviceCheckpoint()) {
            if (store_.DeviceBoundaryComplete(*node) && find_pinned_host_state(*node) == nullptr &&
                queued_initial.insert(node)) {
                add_candidate(*node);
            }
        }
        for (const std::uint64_t epoch : store_.Boundaries().ActiveSupersededTailEpochs()) {
            for (const BoundaryTree::Node* tail = store_.Boundaries().FirstHostTailAtStateEpoch(epoch); tail != nullptr;
                 tail = tail->NextHostTailInEpoch()) {
                const BoundaryTree::Node* page = tail->parent;
                if (page == nullptr) {
                    continue;
                }
                const std::int32_t deeper_dev = page->checkpoint_boundaries_in_subtree[BoundaryTree::kDevice] -
                                                (page->HasCheckpoint(BoundaryTree::kDevice) ? 1 : 0);
                if (deeper_dev >= 1 && find_pinned_host_state(*tail) == nullptr && device_continues_checkpoint(*tail) &&
                    queued_initial.insert(tail)) {
                    add_candidate(*tail);
                }
            }
        }
    }

    const bool has_disk = disk_pool != nullptr;
    const bool tail_first = store_.EvictionConfig().evict_host_tail_checkpoints_first;
    const std::array<VictimClass, BoundaryTree::kNumHostStateBuckets> bucket_classes{
        demotes_checkpoints ? VictimClass::kDemoted : (has_disk ? VictimClass::kClean : VictimClass::kHostOnly),
        demotes_checkpoints ? VictimClass::kDemoted
                            : (tail_first ? VictimClass::kHostTailCheckpoint : VictimClass::kHostOnly),
        demotes_checkpoints ? VictimClass::kDemoted : VictimClass::kHostOnly,
        VictimClass::kClean,
        tail_first ? VictimClass::kHostTailCheckpoint : VictimClass::kHostOnly,
        VictimClass::kHostOnly,
    };
    std::array<BoundaryTree::HostStateOrder::const_iterator, BoundaryTree::kNumHostStateBuckets> bucket_it{};
    std::array<BoundaryTree::HostStateOrder::const_iterator, BoundaryTree::kNumHostStateBuckets> bucket_end{};
    std::array<BoundaryTree::AgedHostStateOrder::const_iterator, BoundaryTree::kNumHostStateBuckets> aged_it{};
    std::array<BoundaryTree::AgedHostStateOrder::const_iterator, BoundaryTree::kNumHostStateBuckets> aged_end{};
    if (has_host_state_ranking) {
        if (aging.tree != nullptr) {
            _assert(store_.Boundaries().TracksAgedHostState(),
                    "aged Host State orders must be active when checkpoint retention is enabled");
        }
        for (std::size_t b = 0; b < BoundaryTree::kNumHostStateBuckets; ++b) {
            const auto bucket = static_cast<BoundaryTree::HostStateBucket>(b);
            const auto& order = store_.Boundaries().RankedHostStateBucket(bucket);
            bucket_it[b] = order.begin();
            bucket_end[b] = order.end();
            if (aging.tree != nullptr) {
                const auto& aged_order = store_.Boundaries().RankedAgedHostStateBucket(bucket);
                aged_it[b] = aged_order.begin();
                aged_end[b] = aged_order.end();
            }
        }
    }
    const auto advance_bucket = [&](std::size_t b) {
        while (bucket_it[b] != bucket_end[b]) {
            BoundaryTree::Node* node = bucket_it[b]->second;
            if (queued_initial.contains(node)) {
                ++bucket_it[b];
                continue;
            }
            if (const CacheBlockRef* pin = find_pinned_host_state(*node)) {
                discovered_host_state_pins.push_back({node, pin});
                ++bucket_it[b];
                continue;
            }
            break;
        }
    };
    const auto advance_aged_bucket = [&](std::size_t b) {
        while (aged_it[b] != aged_end[b]) {
            BoundaryTree::Node* node = aged_it[b]->second;
            if (queued_initial.contains(node)) {
                ++aged_it[b];
                continue;
            }
            if (const CacheBlockRef* pin = find_pinned_host_state(*node)) {
                discovered_host_state_pins.push_back({node, pin});
                ++aged_it[b];
                continue;
            }
            break;
        }
    };
    // Ensures `candidates.top()` is globally <= every remaining unmaterialized
    // Host State candidate across both unaged and per-bucket aged orders,
    // materializing at most one entry per victim popped.
    const auto ensure_next_candidate = [&] {
        if (!has_host_state_ranking) {
            return;
        }
        while (true) {
            std::size_t best_bucket = BoundaryTree::kNumHostStateBuckets;
            bool best_is_aged = false;
            RankKey best_rank{};
            const auto consider = [&](std::size_t b, bool is_aged, const RankKey& rank) {
                if (best_bucket == BoundaryTree::kNumHostStateBuckets || rank < best_rank) {
                    best_bucket = b;
                    best_is_aged = is_aged;
                    best_rank = rank;
                }
            };
            for (std::size_t b = 0; b < BoundaryTree::kNumHostStateBuckets; ++b) {
                advance_bucket(b);
                if (bucket_it[b] != bucket_end[b]) {
                    const BoundaryTree::HostStateKey& k = bucket_it[b]->first;
                    consider(b, /*is_aged=*/false,
                             rank_tuple(bucket_classes[b], k.slru_tier, k.state_epoch, /*aged_distance=*/0,
                                        /*aged_epoch=*/0, k.boundary_tokens, k.first_lcm_block_id, k.first_slot_index));
                }
                if (aging.tree != nullptr) {
                    advance_aged_bucket(b);
                    if (aged_it[b] != aged_end[b]) {
                        const BoundaryTree::AgedHostStateKey& k = aged_it[b]->first;
                        consider(
                            b, /*is_aged=*/true,
                            rank_tuple(bucket_classes[b], k.slru_tier, aging.cutoff_epoch, -k.neg_aged_distance,
                                       k.state_epoch, k.boundary_tokens, k.first_lcm_block_id, k.first_slot_index));
                    }
                }
            }
            if (best_bucket == BoundaryTree::kNumHostStateBuckets) {
                break;
            }
            if (!candidates.empty() && !(best_rank < candidate_rank(candidates.top()))) {
                break;
            }
            const BoundaryTree::Node* node = nullptr;
            if (best_is_aged) {
                node = aged_it[best_bucket]->second;
                ++aged_it[best_bucket];
            } else {
                node = bucket_it[best_bucket]->second;
                ++bucket_it[best_bucket];
            }
            if (queued_initial.insert(node)) {
                const std::optional<RankKey> materialized = add_candidate(*node);
                _assert(!materialized || !(*materialized < best_rank),
                        "materialized Host State candidate must not rank below its bucket key");
            }
        }
    };

    // One joint fit over every segment: victims leave the shadow until
    // every row fits or no candidate is left.
    FlatHashSet<const BoundaryTree::Node*> parents_added_as_candidates{&scratch};
    // Per page above a taken victim, the first of its children the check
    // has not yet found empty of Host entries. The children before it stay
    // empty for the rest of the plan (walked_by_taken_victims and taken
    // only grow), so each check resumes there instead of walking a wide
    // fork's children again for every branch that leaves.
    FlatHashMap<const BoundaryTree::Node*, const BoundaryTree::Node*> next_child_to_check{&scratch};
    // The nodes a taken victim's walk covered: every Host page under them
    // is taken, so no later walk descends into them again (a chain taken
    // page by page would otherwise be walked once per page).
    FlatHashSet<const BoundaryTree::Node*> walked_by_taken_victims{&scratch};
    bool added_kv_duplicates = false;
    // Demoted checkpoint boundaries (VictimClass::kDemoted) wait for the Host
    // copies of KV a request holds on the Device, and the copies of unheld
    // Device KV wait for them: the first duplicate pass stops at the first
    // unheld copy, and a second one takes those once the Host-only cache is
    // next, skipping the held copies the first one took.
    bool unheld_duplicates_deferred = false;
    const auto fits_after_removals = [&] {
        if (removals_until_fit == 0) {
            removals_until_fit = shadow.RemovalShortfall(block_demands);
        }
        return removals_until_fit == 0;
    };
    const auto take_location = [&](std::uint32_t group_id, CacheBlockLocation location) {
        shadow.Remove(group_id, location);
        if (removals_until_fit > 0) {
            --removals_until_fit;
        }
    };
    while (!fits_after_removals()) {
        ensure_next_candidate();
        // Descendants taken in this plan can bring an aged checkpoint within
        // the leaf distance, where it ranks by its own use.
        while (!candidates.empty() && candidates.top().aged_distance != 0 &&
               !aging.tree->StaysAged(candidates.top().candidate_node->hash, CacheTier::kHost, taken_from_host)) {
            const BoundaryTree::Node* node = candidates.top().candidate_node;
            candidates.pop();
            unaged.insert(node);
            add_candidate(*node);
            ensure_next_candidate();
        }
        // Existing dead and Device-covered segments retain their priority.
        // Reclaim safe duplicates before the only copy of a checkpoint,
        // including when the Device KV is no longer held by a request, and
        // before a copy the Disk holds.
        const bool host_only_next = candidates.empty() || candidates.top().victim_class >= VictimClass::kClean;
        const bool demoted_next = !candidates.empty() && candidates.top().victim_class == VictimClass::kDemoted;
        if ((!added_kv_duplicates && (host_only_next || demoted_next)) ||
            (unheld_duplicates_deferred && host_only_next)) {
            bool deferred = false;
            VisitHostKvDuplicateCandidates(store_, [&](const HostKvDuplicateCandidate& duplicate) {
                if (demoted_next && !duplicate.device_in_use) {
                    deferred = true;
                    return false;
                }
                if (use_slru && store_.HasPrefixClosedGroups()) {
                    const BoundaryTree::Node* dup_node =
                        store_.Groups()[duplicate.group_id].Index().BoundaryOf(*store_.HostPool(), duplicate.location);
                    if (dup_node == nullptr ||
                        !((store_.WritesBackEvictions() && store_.DevicePrefixCovers(*dup_node)) ||
                          (dup_node->children_on_host == 0 &&
                           dup_node->Entries(BoundaryTree::kHost) == dup_node->ClosedEntries(BoundaryTree::kHost)))) {
                        return true;
                    }
                }
                if (taken.insert(duplicate.location)) {
                    take_location(duplicate.group_id, duplicate.location);
                    Victim victim;
                    victim.members.emplace_back(duplicate.group_id, duplicate.location);
                    victim.reason = &CacheEvictor::HostEvictionStats::duplicate_kv;
                    if (use_slru && store_.HasPrefixClosedGroups()) {
                        const BoundaryTree::Node* dup_node = store_.Groups()[duplicate.group_id].Index().BoundaryOf(
                            *store_.HostPool(), duplicate.location);
                        if (dup_node != nullptr && untaken_entries_of(*dup_node).empty()) {
                            walked_by_taken_victims.insert(dup_node);
                        }
                    }
                    victims.push_back(std::move(victim));
                }
                return !fits_after_removals();
            });
            added_kv_duplicates = true;
            unheld_duplicates_deferred = deferred;
            continue;
        }
        if (candidates.empty()) {
            break;
        }
        const Candidate candidate = candidates.top();
        candidates.pop();
        const BoundaryTree::Node& candidate_node = *candidate.candidate_node;
        std::vector<HostEntry> candidate_entries = untaken_entries_of(candidate_node);
        if (candidate_entries.empty()) {
            continue;  // taken with an earlier victim
        }
        Victim victim{.reason = candidate.reason};
        // The nodes the victim takes entries of, with those entries and
        // whether they include the node's Host page.
        struct TakenNode {
            const BoundaryTree::Node* node;
            std::vector<HostEntry> entries;
            bool takes_page;
        };
        std::vector<TakenNode> taken_nodes;
        std::vector<const BoundaryTree::Node*> walked;
        const auto num_candidate_checkpoint_entries = static_cast<std::size_t>(std::ranges::count_if(
            candidate_entries, [&](const HostEntry& entry) { return store_.GroupIsState(entry.group_id); }));
        const auto can_reclaim_state_only = [&](const BoundaryTree::Node& node, std::size_t num_untaken_entries,
                                                std::size_t num_untaken_state) {
            if (!(use_slru && store_.HasPrefixClosedGroups())) {
                return true;
            }
            if (num_untaken_entries > num_untaken_state) {
                return true;
            }
            if (node.Entries(BoundaryTree::kHost) > node.StateEntries(BoundaryTree::kHost)) {
                // Check whether any non-State Host entry remains untaken on `node`.
                for (const HostEntry& e : host_entries_of(node)) {
                    if (!store_.GroupIsState(e.group_id) && !taken.contains(e.location)) {
                        return true;
                    }
                }
            }
            // Stripping a State-only node would leave it off Host: allow only
            // when no untaken Host child remains beneath it.
            for (const BoundaryTree::Node* child = node.first_child; child != nullptr; child = child->next_sibling) {
                if (child->OnHost() && !walked_by_taken_victims.contains(child)) {
                    return false;
                }
            }
            return true;
        };
        if (num_candidate_checkpoint_entries > 0 &&
            can_reclaim_state_only(candidate_node, candidate_entries.size(), num_candidate_checkpoint_entries) &&
            (num_remaining_host_checkpoint_boundaries(candidate_node) >= 2 ||
             candidate_node.checkpoint_boundaries_in_subtree[BoundaryTree::kDevice] > 0)) {
            // Other checkpoints on either tier can still read this history.
            // A Device copy at this same boundary also survives removal of
            // the Host State. Reclaim only the candidate's Host State.
            const bool empties_node = use_slru && store_.HasPrefixClosedGroups() &&
                                      candidate_entries.size() == num_candidate_checkpoint_entries;
            candidate_entries.resize(num_candidate_checkpoint_entries);
            taken_nodes.push_back(TakenNode{
                .node = &candidate_node, .entries = std::move(candidate_entries), .takes_page = empties_node});
            if (empties_node) {
                walked.push_back(&candidate_node);
                victim.nearest_untaken_page = candidate_node.parent;
            } else {
                victim.nearest_untaken_page = &candidate_node;
            }
        } else {
            // The candidate node with the Host pages above it that serve no
            // other checkpoint boundary on either tier and are not in use -- none
            // without State groups, where the chain's Host pages leave leaf
            // by leaf -- and the Host pages under them. The climb keeps the
            // entries it looked up, the candidate node's first.
            const BoundaryTree::Node* top = &candidate_node;
            std::vector<std::pair<const BoundaryTree::Node*, std::vector<HostEntry>>> climbed;
            climbed.emplace_back(&candidate_node, std::move(candidate_entries));
            if (store_.NumStateGroups() > 0) {
                while (top->parent != nullptr && top->parent->OnHost() && top->parent->PendingHostStores() == 0 &&
                       num_remaining_host_checkpoint_boundaries(*top->parent) ==
                           num_remaining_host_checkpoint_boundaries(candidate_node) &&
                       top->parent->checkpoint_boundaries_in_subtree[BoundaryTree::kDevice] ==
                           candidate_node.checkpoint_boundaries_in_subtree[BoundaryTree::kDevice]) {
                    std::vector<HostEntry> entries = untaken_entries_of(*top->parent);
                    if (std::ranges::any_of(entries, &HostEntry::in_use)) {
                        break;
                    }
                    top = top->parent;
                    climbed.emplace_back(top, std::move(entries));
                }
            }
            // A page an eviction write-back is bringing here is judged when
            // it lands by the checkpoint boundaries under it: taking these
            // would leave it to arrive dead, above the victim or in it (a
            // KV page on its way under its Host checkpoints).
            if (top->parent != nullptr && top->parent->PendingHostStores() > 0) {
                continue;
            }
            victim.nearest_untaken_page = top->parent;
            // Post-order over the Host children: a node after the nodes
            // under it, which completes the climbed nodes in climb order.
            // What hangs under a page off the Host continues the Device's
            // prefix, not this one.
            struct Frame {
                const BoundaryTree::Node* node;
                const BoundaryTree::Node* next_child;
            };
            std::vector<Frame> stack{Frame{.node = top, .next_child = top->first_child}};
            std::size_t next_climbed = 0;
            while (!stack.empty()) {
                Frame& frame = stack.back();
                if (const BoundaryTree::Node* child = frame.next_child) {
                    frame.next_child = child->next_sibling;
                    if (child->OnHost() && !walked_by_taken_victims.contains(child)) {
                        stack.push_back(Frame{.node = child, .next_child = child->first_child});
                    }
                    continue;
                }
                walked.push_back(frame.node);
                if (std::vector<HostEntry> entries =
                        next_climbed < climbed.size() && climbed[next_climbed].first == frame.node
                            ? std::move(climbed[next_climbed++].second)
                            : untaken_entries_of(*frame.node);
                    !entries.empty()) {
                    const bool takes_page = std::ranges::any_of(
                        entries, [&](const HostEntry& entry) { return !store_.GroupIsState(entry.group_id); });
                    taken_nodes.push_back(
                        TakenNode{.node = frame.node, .entries = std::move(entries), .takes_page = takes_page});
                }
                stack.pop_back();
            }
            if (std::ranges::any_of(walked,
                                    [](const BoundaryTree::Node* node) { return node->PendingHostStores() > 0; })) {
                continue;
            }
        }
        // A KV load does not hold this boundary's State unless it actually
        // resumes there. If it blocks the segment, reclaim only the unused
        // checkpoint and leave every history block (and its pins) intact.
        if (std::ranges::any_of(taken_nodes, [](const TakenNode& taken_node) {
                return std::ranges::any_of(taken_node.entries, &HostEntry::in_use);
            })) {
            std::vector<HostEntry> checkpoint_entries = untaken_entries_of(candidate_node);
            const std::size_t num_all_untaken = checkpoint_entries.size();
            checkpoint_entries.resize(num_candidate_checkpoint_entries);
            if (checkpoint_entries.empty() ||
                !can_reclaim_state_only(candidate_node, num_all_untaken, num_candidate_checkpoint_entries) ||
                std::ranges::any_of(checkpoint_entries, &HostEntry::in_use)) {
                continue;
            }
            taken_nodes.clear();
            const bool empties_node =
                use_slru && store_.HasPrefixClosedGroups() && num_all_untaken == num_candidate_checkpoint_entries;
            taken_nodes.push_back(TakenNode{
                .node = &candidate_node, .entries = std::move(checkpoint_entries), .takes_page = empties_node});
            walked.clear();
            if (empties_node) {
                walked.push_back(&candidate_node);
                victim.nearest_untaken_page = candidate_node.parent;
            } else {
                victim.nearest_untaken_page = &candidate_node;
            }
        }
        if (candidate.victim_class == VictimClass::kClean &&
            !std::ranges::all_of(taken_nodes, [](const TakenNode& taken_node) {
                return std::ranges::all_of(taken_node.entries, &HostEntry::on_disk);
            })) {
            takes_dirty.insert(&candidate_node);
            add_candidate(candidate_node);
            continue;
        }
        for (const auto* node : walked) walked_by_taken_victims.insert(node);
        for (TakenNode& taken_node : taken_nodes) {
            if (use_slru && store_.HasPrefixClosedGroups() && taken_node.entries.size() > 1) {
                std::ranges::stable_partition(taken_node.entries, [&](const HostEntry& e) {
                    return !store_.Groups()[e.group_id].Matcher().IsPrefixClosed();
                });
            }
            bool takes_checkpoints = false;
            for (const HostEntry& entry : taken_node.entries) {
                take_location(entry.group_id, entry.location);
                taken.insert(entry.location);
                victim.members.emplace_back(entry.group_id, entry.location);
                takes_checkpoints = takes_checkpoints || store_.GroupIsState(entry.group_id);
            }
            if (takes_checkpoints && taken_node.node->HasCheckpoint(BoundaryTree::kHost)) {
                for (const BoundaryTree::Node* ancestor = taken_node.node; ancestor != nullptr;
                     ancestor = ancestor->parent) {
                    ++taken_checkpoint_boundary_counts[ancestor];
                }
            }
            if (taken_node.takes_page) {
                pages_taken.insert(taken_node.node);
                victim.nodes_with_page_taken.push_back(taken_node.node);
            }
        }
        // The page above is a candidate too once no Host checkpoint
        // boundary depends on it and every Host page under it is gone.
        // Device dependencies keep its ordinary ranking; history can still
        // be selected separately when State alone cannot fund placement.
        const BoundaryTree::Node* nearest_untaken_page = victim.nearest_untaken_page;
        victims.push_back(std::move(victim));
        if (nearest_untaken_page != nullptr && nearest_untaken_page->OnHost() &&
            num_remaining_host_checkpoint_boundaries(*nearest_untaken_page) == 0 &&
            !parents_added_as_candidates.contains(nearest_untaken_page)) {
            const BoundaryTree::Node*& child =
                *next_child_to_check.TryEmplace(nearest_untaken_page, nearest_untaken_page->first_child).first;
            for (; child != nullptr; child = child->next_sibling) {
                if (child->OnHost() && !walked_by_taken_victims.contains(child) &&
                    !untaken_entries_of(*child).empty()) {
                    break;
                }
            }
            if (child == nullptr) {
                parents_added_as_candidates.insert(nearest_untaken_page);
                add_candidate(*nearest_untaken_page);
            }
        }
    }

    // Whole segments go, the last first, while the rest cannot fit.
    while (!shadow.Fits(block_demands)) {
        _assert(num_placed_segments > 0, "a batch without rows always fits");
        --num_placed_segments;
        const HostSegmentRows& dropped = segments[num_placed_segments];
        for (std::size_t row = dropped.first_row; row < dropped.past_end_row; ++row) {
            --block_demands[group_ids[row]].blocks_by_bucket[static_cast<std::size_t>(buckets[row])];
        }
    }

    // Return each victim the placed segments can do without, newest first
    // and whole; one whose nearest untaken page a later victim took stays
    // gone, or the Host would keep a page without its parent.
    if (use_slru && store_.HasPrefixClosedGroups() && !victims.empty()) [[unlikely]] {
        std::vector<TierEvictionPlanner::VictimSet> victim_sets;
        victim_sets.reserve(victims.size());
        FlatHashMap<CacheBlockLocation, CacheEvictor::HostEvictionCounts CacheEvictor::HostEvictionStats::*>
            reason_by_loc{&scratch};
        for (const Victim& victim : victims) {
            TierEvictionPlanner::VictimSet set;
            set.members.reserve(victim.members.size());
            for (const auto& [group_id, location] : victim.members) {
                set.members.push_back({group_id, location});
                reason_by_loc.TryEmplace(location, victim.reason);
            }
            victim_sets.push_back(std::move(set));
        }
        victim_sets = MinimizeSegmentVictimsWithPrefixClosure(store_, *store_.HostPool(), shadow,
                                                              std::move(victim_sets), block_demands, &scratch);
        HostPlacementPlan plan{.num_placed = num_placed_segments,
                               .discovered_host_state_pins = std::move(discovered_host_state_pins)};
        for (const auto& set : victim_sets) {
            for (const auto& member : set.members) {
                const auto* r = reason_by_loc.Find(member.location);
                plan.victims.push_back(HostPlacementPlan::Victim{
                    .group_id = member.group_id,
                    .location = member.location,
                    .reason = r != nullptr ? *r : &CacheEvictor::HostEvictionStats::lru,
                });
            }
        }
        return plan;
    }
    for (std::size_t v = victims.size(); v > 0; --v) {
        Victim& victim = victims[v - 1];
        if (victim.nearest_untaken_page != nullptr && pages_taken.contains(victim.nearest_untaken_page)) {
            continue;
        }
        for (const auto& [group_id, location] : victim.members) {
            shadow.Restore(group_id, location);
        }
        if (!shadow.Fits(block_demands)) {
            for (const auto& [group_id, location] : victim.members) {
                shadow.Remove(group_id, location);
            }
            continue;
        }
        victim.required = false;
        for (const BoundaryTree::Node* node : victim.nodes_with_page_taken) {
            pages_taken.Erase(node);
        }
    }

    HostPlacementPlan plan{.num_placed = num_placed_segments,
                           .discovered_host_state_pins = std::move(discovered_host_state_pins)};
    for (const Victim& victim : victims) {
        if (!victim.required) {
            continue;
        }
        for (const auto& [group_id, location] : victim.members) {
            plan.victims.push_back(
                HostPlacementPlan::Victim{.group_id = group_id, .location = location, .reason = victim.reason});
        }
    }
    return plan;
}

HostCache::HostPlacementPlan HostCache::planPureKvSlruHostSegments(std::span<const std::uint32_t> group_ids,
                                                                   std::span<const std::int32_t> buckets,
                                                                   std::span<const HostSegmentRows> segments,
                                                                   std::vector<BlockPlacementDemand>& block_demands,
                                                                   ShadowOccupancy& shadow,
                                                                   std::int64_t removals_until_fit) const {
    const BlockPool* host_pool = store_.HostPool();
    const BlockPool* disk_pool = store_.DiskPool();
    last_pure_kv_leaf_builds_ = 0;
    last_pure_kv_leaf_key_inspections_ = 0;
    std::pmr::monotonic_buffer_resource scratch;
    std::size_t num_placed_segments = segments.size();

    struct Victim {
        std::vector<std::pair<std::uint32_t, CacheBlockLocation>> members{};
        const BoundaryTree::Node* node_with_page_taken{nullptr};
        const BoundaryTree::Node* nearest_untaken_page{nullptr};
        CacheEvictor::HostEvictionCounts CacheEvictor::HostEvictionStats::*reason{nullptr};
        bool required{true};
    };
    struct LeafVictim {
        const BoundaryTree::Node* node{nullptr};
        std::uint8_t slru_tier{0};
        std::uint64_t epoch{0};
        std::int32_t boundary_tokens{0};
        CacheBlockLocation first_location;
        std::vector<std::pair<std::uint32_t, CacheBlockLocation>> members{};
        bool all_on_disk{false};

        PrefixCacheIndex::EvictionRank Rank() const noexcept { return {.slru_tier = slru_tier, .epoch = epoch}; }
    };
    const auto leaf_older = [](const LeafVictim& lhs, const LeafVictim& rhs) {
        return std::tuple{lhs.slru_tier, lhs.epoch, -lhs.boundary_tokens, lhs.first_location.lcm_block_id,
                          lhs.first_location.slot_index} < std::tuple{rhs.slru_tier, rhs.epoch, -rhs.boundary_tokens,
                                                                      rhs.first_location.lcm_block_id,
                                                                      rhs.first_location.slot_index};
    };
    const auto leaf_after = [&](const LeafVictim& lhs, const LeafVictim& rhs) { return leaf_older(rhs, lhs); };

    std::vector<Victim> victims;
    FlatHashSet<CacheBlockLocation> taken{&scratch};
    FlatHashSet<const BoundaryTree::Node*> pages_taken{&scratch};
    FlatHashMap<const BoundaryTree::Node*, std::int32_t> remaining_host_entries{&scratch};
    FlatHashMap<const BoundaryTree::Node*, std::int32_t> remaining_host_children{&scratch};
    std::vector<const BoundaryTree::Node*> newly_exposed_parents;
    std::vector<std::pair<std::uint32_t, CacheBlockLocation>> taken_before_clean;

    const auto fits_after_removals = [&] {
        if (removals_until_fit == 0) {
            removals_until_fit = shadow.RemovalShortfall(block_demands);
        }
        return removals_until_fit == 0;
    };
    const auto take_location = [&](std::uint32_t group_id, CacheBlockLocation location) {
        shadow.Remove(group_id, location);
        if (removals_until_fit > 0) {
            --removals_until_fit;
        }
    };
    const auto record_taken_location = [&](std::uint32_t group_id, CacheBlockLocation location) {
        const BoundaryTree::Node* node = store_.Groups()[group_id].Index().BoundaryOf(*host_pool, location);
        if (node == nullptr) {
            return;
        }
        std::int32_t& rem_entries = *remaining_host_entries.TryEmplace(node, node->Entries(BoundaryTree::kHost)).first;
        if (rem_entries == 0) {
            return;
        }
        --rem_entries;
        if (rem_entries > 0 || node->PendingHostStores() > 0 || node->parent == nullptr || !node->parent->OnHost()) {
            return;
        }
        // The node leaves the Host: its parent counts that once. A parent that
        // was emptied before left its own parent's count then, so this must
        // not climb past it.
        const BoundaryTree::Node* parent = node->parent;
        std::int32_t& rem_children = *remaining_host_children.TryEmplace(parent, parent->children_on_host).first;
        if (rem_children == 0) {
            return;
        }
        --rem_children;
        if (rem_children == 0 &&
            *remaining_host_entries.TryEmplace(parent, parent->Entries(BoundaryTree::kHost)).first > 0) {
            newly_exposed_parents.push_back(parent);
        }
    };
    const auto build_leaf_victim = [&](const BoundaryTree::Node& node,
                                       bool require_all_on_disk) -> std::optional<LeafVictim> {
        if (pages_taken.contains(&node) || node.PendingHostStores() > 0 || node.PinnedHostEntries() > 0 ||
            (node.parent != nullptr && node.parent->PendingHostStores() > 0)) {
            return std::nullopt;
        }
        ++last_pure_kv_leaf_builds_;
        LeafVictim leaf{.node = &node, .boundary_tokens = node.boundary_tokens};
        bool blocked = false;
        bool all_on_disk = disk_pool != nullptr;
        store_.ForEachClosedBoundaryKey(node, [&](std::size_t g, const CacheKey& key) {
            if (blocked) {
                return;
            }
            ++last_pure_kv_leaf_key_inspections_;
            const auto entry = store_.Groups()[g].Index().Inspect(*host_pool, key);
            if (!entry || taken.contains(entry->location)) {
                return;
            }
            if (entry->pinned) {
                blocked = true;
                return;
            }
            if (!entry->has_disk_peer) {
                if (require_all_on_disk) {
                    blocked = true;
                    return;
                }
                all_on_disk = false;
            }
            const PrefixCacheIndex::EvictionRank entry_rank{
                .slru_tier = entry->metadata.eviction.slru_tier,
                .epoch = entry->metadata.eviction.last_access_epoch,
            };
            if (leaf.members.empty()) {
                leaf.first_location = entry->location;
                leaf.slru_tier = entry_rank.slru_tier;
                leaf.epoch = entry_rank.epoch;
            } else if (entry_rank > leaf.Rank()) {
                leaf.slru_tier = entry_rank.slru_tier;
                leaf.epoch = entry_rank.epoch;
            }
            leaf.members.emplace_back(store_.Groups()[g].Id(), entry->location);
        });
        if (blocked || leaf.members.empty()) {
            return std::nullopt;
        }
        leaf.all_on_disk = all_on_disk;
        return leaf;
    };

    // Cache each multi-block leaf's maximum rank and built member list (or
    // ineligibility) on its first lower-ranked visit so the remaining B-1
    // members skip in O(1) instead of rebuilding the leaf B times (O(B^2)).
    constexpr std::size_t kBlockedLeaf = std::numeric_limits<std::size_t>::max();
    struct DeferredLeafEntry {
        PrefixCacheIndex::EvictionRank max_rank{};
        std::size_t leaf_index{kBlockedLeaf};
    };
    const auto resolve_leaf = [&](const BoundaryTree::Node& node, PrefixCacheIndex::EvictionRank candidate_rank,
                                  bool require_all_on_disk,
                                  FlatHashMap<const BoundaryTree::Node*, DeferredLeafEntry>& deferred_map,
                                  std::vector<LeafVictim>& deferred_leaves) -> std::optional<LeafVictim> {
        if (DeferredLeafEntry* cached = deferred_map.Find(&node)) {
            if (cached->leaf_index == kBlockedLeaf || cached->max_rank > candidate_rank) {
                return std::nullopt;
            }
            LeafVictim ready = std::move(deferred_leaves[cached->leaf_index]);
            cached->leaf_index = kBlockedLeaf;
            return ready;
        }
        auto leaf = build_leaf_victim(node, require_all_on_disk);
        if (!leaf) {
            deferred_map.TryEmplace(&node, DeferredLeafEntry{});
            return std::nullopt;
        }
        if (leaf->Rank() > candidate_rank) {
            const PrefixCacheIndex::EvictionRank max_rank = leaf->Rank();
            const std::size_t idx = deferred_leaves.size();
            deferred_leaves.push_back(std::move(*leaf));
            deferred_map.TryEmplace(&node, DeferredLeafEntry{.max_rank = max_rank, .leaf_index = idx});
            return std::nullopt;
        }
        return leaf;
    };

    // Device-covered Host leaf queue (`kCoveredByDevice`, `duplicate`), shared
    // across Stage 1 and parents exposed in Stages 2–4 so newly exposed
    // Device-complete parents always precede Disk-clean and dirty leaves.
    struct DeviceCoveredLeaf {
        const BoundaryTree::Node* node{nullptr};
        std::uint64_t inv_device_epoch{0};
        std::int32_t boundary_tokens{0};
        CacheBlockLocation first_location;
    };
    const auto dev_after = [](const DeviceCoveredLeaf& lhs, const DeviceCoveredLeaf& rhs) {
        return std::tuple{lhs.inv_device_epoch, -lhs.boundary_tokens, lhs.first_location.lcm_block_id,
                          lhs.first_location.slot_index} > std::tuple{rhs.inv_device_epoch, -rhs.boundary_tokens,
                                                                      rhs.first_location.lcm_block_id,
                                                                      rhs.first_location.slot_index};
    };
    std::priority_queue<DeviceCoveredLeaf, std::pmr::vector<DeviceCoveredLeaf>, decltype(dev_after)> device_covered_pq{
        dev_after, std::pmr::vector<DeviceCoveredLeaf>{&scratch}};
    FlatHashSet<const BoundaryTree::Node*> seen_device_leaves{&scratch};
    const auto try_enqueue_device_covered = [&](const BoundaryTree::Node* node) -> bool {
        if (node == nullptr || !node->OnHost() || !node->OnDevice() || pages_taken.contains(node)) {
            return false;
        }
        if (store_.DeviceBoundaryResidency(CacheKey{.content_hash = node->hash}, node->tail_tokens) !=
            CacheStore::BoundaryResidency::kComplete) {
            return false;
        }
        if (!seen_device_leaves.insert(node)) {
            return true;
        }
        std::uint64_t dev_epoch = 0;
        std::optional<CacheBlockLocation> first_host_loc;
        store_.ForEachClosedBoundaryKey(*node, [&](std::size_t g, const CacheKey& key) {
            if (const auto dev = store_.Groups()[g].Index().Inspect(store_.DevicePool(), key)) {
                dev_epoch = std::max(dev_epoch, dev->metadata.eviction.last_access_epoch);
            }
            if (!first_host_loc) {
                if (const auto host = store_.Groups()[g].Index().Inspect(*host_pool, key)) {
                    if (!taken.contains(host->location)) {
                        first_host_loc = host->location;
                    }
                }
            }
        });
        if (!first_host_loc) {
            return false;
        }
        device_covered_pq.push(DeviceCoveredLeaf{
            .node = node,
            .inv_device_epoch = ~dev_epoch,
            .boundary_tokens = node->boundary_tokens,
            .first_location = *first_host_loc,
        });
        return true;
    };
    const auto route_exposed_device_covered = [&](std::vector<const BoundaryTree::Node*>& non_dev_out) {
        for (const BoundaryTree::Node* parent : newly_exposed_parents) {
            if (parent == nullptr || pages_taken.contains(parent)) {
                continue;
            }
            if (!try_enqueue_device_covered(parent)) {
                non_dev_out.push_back(parent);
            }
        }
        newly_exposed_parents.clear();
    };
    const auto drain_device_covered = [&](HostCopyCursor* clean_cursor_opt,
                                          std::vector<const BoundaryTree::Node*>& non_dev_out) {
        while (!fits_after_removals() && !device_covered_pq.empty()) {
            const DeviceCoveredLeaf item = device_covered_pq.top();
            device_covered_pq.pop();
            if (pages_taken.contains(item.node)) {
                continue;
            }
            auto leaf = build_leaf_victim(*item.node, /*require_all_on_disk=*/false);
            if (!leaf) {
                continue;
            }
            Victim victim{
                .members = std::move(leaf->members),
                .node_with_page_taken = leaf->node,
                .nearest_untaken_page = leaf->node->parent,
                .reason = &CacheEvictor::HostEvictionStats::duplicate,
            };
            pages_taken.insert(leaf->node);
            for (const auto& [g, loc] : victim.members) {
                taken.insert(loc);
                take_location(g, loc);
                if (clean_cursor_opt != nullptr) {
                    clean_cursor_opt->NotifyTaken(g, loc);
                } else if (disk_pool != nullptr) {
                    taken_before_clean.emplace_back(g, loc);
                }
                record_taken_location(g, loc);
            }
            victims.push_back(std::move(victim));
            route_exposed_device_covered(non_dev_out);
        }
    };

    // Stage 1: Host leaves complete on Device (`kCoveredByDevice`), discovered
    // from Device-Host common entries in O(#common_entries) instead of walking
    // every Host leaf in BoundaryTree::FirstHostLeaf().
    {
        std::size_t total_common = 0;
        std::size_t total_leaves = 0;
        for (const auto& group : store_.Groups()) {
            if (group.Spec().replayable) {
                continue;
            }
            total_common += group.Index().NumCommonEntries(store_.DevicePool());
            total_leaves += group.Index().NumHostLeaves(*host_pool);
        }
        if (total_common > 0) {
            if (total_leaves <= total_common) {
                for (const BoundaryTree::Node* leaf = store_.Boundaries().FirstHostLeaf(); leaf != nullptr;
                     leaf = leaf->next_host_leaf) {
                    if (leaf->OnDevice()) {
                        try_enqueue_device_covered(leaf);
                    }
                }
            } else {
                for (const auto& group : store_.Groups()) {
                    if (group.Spec().replayable) {
                        continue;
                    }
                    PrefixCacheIndex::CommonCursor cursor;
                    while (const auto entry = group.Index().NextCommonRecentEntry(store_.DevicePool(), cursor)) {
                        const BoundaryTree::Node* node = group.Index().BoundaryOf(*host_pool, entry->peer.location);
                        if (node != nullptr && node->children_on_host == 0) {
                            try_enqueue_device_covered(node);
                        }
                    }
                }
            }
        }
        std::vector<const BoundaryTree::Node*> non_dev_exposed_parents;
        drain_device_covered(/*clean_cursor_opt=*/nullptr, non_dev_exposed_parents);
        newly_exposed_parents.insert(newly_exposed_parents.end(), non_dev_exposed_parents.begin(),
                                     non_dev_exposed_parents.end());
    }

    // Stage 2: Remaining Device-backed Host KV duplicates (`duplicate_kv`).
    if (!fits_after_removals()) {
        VisitHostKvDuplicateCandidates(store_, [&](const HostKvDuplicateCandidate& duplicate) {
            if (taken.insert(duplicate.location)) {
                take_location(duplicate.group_id, duplicate.location);
                if (disk_pool != nullptr) {
                    taken_before_clean.emplace_back(duplicate.group_id, duplicate.location);
                }
                Victim victim;
                victim.members.emplace_back(duplicate.group_id, duplicate.location);
                victim.reason = &CacheEvictor::HostEvictionStats::duplicate_kv;
                victims.push_back(std::move(victim));
                record_taken_location(duplicate.group_id, duplicate.location);
            }
            return !fits_after_removals();
        });
        if (!fits_after_removals() && !newly_exposed_parents.empty()) {
            std::vector<const BoundaryTree::Node*> non_dev_exposed_parents;
            route_exposed_device_covered(non_dev_exposed_parents);
            drain_device_covered(/*clean_cursor_opt=*/nullptr, non_dev_exposed_parents);
            newly_exposed_parents.insert(newly_exposed_parents.end(), non_dev_exposed_parents.begin(),
                                         non_dev_exposed_parents.end());
        }
    }

    // Stage 3: Disk-clean Host leaves (`kClean`), streamed lazily from
    // `SlruState::disk_clean_host_leaf_order` via `HostCopyCursor`. Any parent
    // exposed here that is complete on Device is drained as `duplicate` before
    // the next Disk-clean leaf.
    if (!fits_after_removals() && disk_pool != nullptr) {
        bool any_disk_common = false;
        for (const auto& group : store_.Groups()) {
            if (group.Index().NumDiskCommonEntries(*host_pool) > 0) {
                any_disk_common = true;
                break;
            }
        }
        if (any_disk_common) {
            HostCopyCursor clean_cursor{store_, /*disk_clean_only=*/true, /*auto_record_taken=*/false};
            for (const auto& [g, loc] : taken_before_clean) {
                clean_cursor.NotifyTaken(g, loc);
            }
            FlatHashMap<const BoundaryTree::Node*, DeferredLeafEntry> deferred_clean_map{&scratch};
            std::vector<LeafVictim> deferred_clean_leaves;
            std::vector<const BoundaryTree::Node*> non_dev_exposed_parents;
            while (!fits_after_removals()) {
                if (!newly_exposed_parents.empty()) {
                    route_exposed_device_covered(non_dev_exposed_parents);
                }
                if (!device_covered_pq.empty()) {
                    drain_device_covered(&clean_cursor, non_dev_exposed_parents);
                    continue;
                }
                const auto copy = clean_cursor.Next();
                if (!copy) {
                    break;
                }
                const auto [first_group, first_loc] = copy->members.front();
                const BoundaryTree::Node* node = store_.Groups()[first_group].Index().BoundaryOf(*host_pool, first_loc);
                if (node == nullptr || pages_taken.contains(node) ||
                    node->DiskHostPairs() < node->Entries(BoundaryTree::kHost)) {
                    continue;
                }
                const PrefixCacheIndex::EvictionRank copy_rank{.slru_tier = copy->slru_tier, .epoch = copy->epoch};
                auto leaf = resolve_leaf(*node, copy_rank, /*require_all_on_disk=*/true, deferred_clean_map,
                                         deferred_clean_leaves);
                if (!leaf) {
                    continue;
                }
                Victim victim{
                    .members = std::move(leaf->members),
                    .node_with_page_taken = leaf->node,
                    .nearest_untaken_page = leaf->node->parent,
                    .reason = &CacheEvictor::HostEvictionStats::clean,
                };
                pages_taken.insert(leaf->node);
                for (const auto& [g, loc] : victim.members) {
                    taken.insert(loc);
                    take_location(g, loc);
                    clean_cursor.NotifyTaken(g, loc);
                    record_taken_location(g, loc);
                }
                victims.push_back(std::move(victim));
            }
            newly_exposed_parents.insert(newly_exposed_parents.end(), non_dev_exposed_parents.begin(),
                                         non_dev_exposed_parents.end());
        }
    }

    // Stage 4: Dirty Host-only leaves (`kHostOnly`), streamed lazily in
    // O(K log N) from `SlruState::host_leaf_order` with lazy parent exposure.
    // Exposed parents complete on Device drain first as `duplicate`, followed
    // by Disk-backed exposed parents as `clean`, before the next dirty leaf.
    if (!fits_after_removals()) {
        CacheEvictionCandidates leaf_candidates =
            CacheEvictionCandidates::ForHostLeaves(store_.Groups(), *host_pool, CheckpointAging{});
        const CacheEvictionCandidates::LocationSet empty_locations{&scratch};
        const auto is_taken = [&](CacheBlockLocation loc) { return taken.contains(loc); };
        FlatHashSet<const BoundaryTree::Node*> pushed_unlocked{&scratch};
        FlatHashMap<const BoundaryTree::Node*, DeferredLeafEntry> deferred_dirty_map{&scratch};
        std::vector<LeafVictim> deferred_dirty_leaves;
        std::vector<LeafVictim> unlocked_clean;
        std::vector<LeafVictim> unlocked;
        std::optional<LeafVictim> buffered_leaf;

        while (!fits_after_removals()) {
            if (!newly_exposed_parents.empty()) {
                for (const BoundaryTree::Node* parent : newly_exposed_parents) {
                    if (parent == nullptr || pages_taken.contains(parent) || !parent->OnHost()) {
                        continue;
                    }
                    if (try_enqueue_device_covered(parent)) {
                        continue;
                    }
                    if (!pushed_unlocked.insert(parent)) {
                        continue;
                    }
                    if (auto leaf = build_leaf_victim(*parent, /*require_all_on_disk=*/false)) {
                        if (leaf->all_on_disk) {
                            unlocked_clean.push_back(std::move(*leaf));
                            std::ranges::push_heap(unlocked_clean, leaf_after);
                        } else {
                            unlocked.push_back(std::move(*leaf));
                            std::ranges::push_heap(unlocked, leaf_after);
                        }
                    }
                }
                newly_exposed_parents.clear();
            }
            while (!device_covered_pq.empty() && pages_taken.contains(device_covered_pq.top().node)) {
                device_covered_pq.pop();
            }
            if (!device_covered_pq.empty()) {
                const DeviceCoveredLeaf item = device_covered_pq.top();
                device_covered_pq.pop();
                if (auto leaf = build_leaf_victim(*item.node, /*require_all_on_disk=*/false)) {
                    Victim victim{
                        .members = std::move(leaf->members),
                        .node_with_page_taken = leaf->node,
                        .nearest_untaken_page = leaf->node->parent,
                        .reason = &CacheEvictor::HostEvictionStats::duplicate,
                    };
                    pages_taken.insert(leaf->node);
                    for (const auto& [g, loc] : victim.members) {
                        taken.insert(loc);
                        take_location(g, loc);
                        record_taken_location(g, loc);
                    }
                    victims.push_back(std::move(victim));
                }
                continue;
            }
            while (!unlocked_clean.empty() && pages_taken.contains(unlocked_clean.front().node)) {
                std::ranges::pop_heap(unlocked_clean, leaf_after);
                unlocked_clean.pop_back();
            }
            if (!unlocked_clean.empty()) {
                std::ranges::pop_heap(unlocked_clean, leaf_after);
                LeafVictim chosen = std::move(unlocked_clean.back());
                unlocked_clean.pop_back();
                Victim victim{
                    .members = std::move(chosen.members),
                    .node_with_page_taken = chosen.node,
                    .nearest_untaken_page = chosen.node->parent,
                    .reason = &CacheEvictor::HostEvictionStats::clean,
                };
                pages_taken.insert(chosen.node);
                for (const auto& [g, loc] : victim.members) {
                    taken.insert(loc);
                    take_location(g, loc);
                    record_taken_location(g, loc);
                }
                victims.push_back(std::move(victim));
                continue;
            }
            if (buffered_leaf && pages_taken.contains(buffered_leaf->node)) {
                buffered_leaf.reset();
            }
            while (!unlocked.empty() && pages_taken.contains(unlocked.front().node)) {
                std::ranges::pop_heap(unlocked, leaf_after);
                unlocked.pop_back();
            }
            if (!buffered_leaf) {
                const PrefixCacheIndex::EvictionRank limit =
                    unlocked.empty()
                        ? PrefixCacheIndex::EvictionRank{.slru_tier = 1,
                                                         .epoch = std::numeric_limits<std::uint64_t>::max()}
                        : unlocked.front().Rank();
                while (true) {
                    const auto candidate = leaf_candidates.NextUpToRank(limit, {}, taken, empty_locations, is_taken);
                    if (!candidate) {
                        break;
                    }
                    if (taken.contains(candidate->location)) {
                        continue;
                    }
                    const BoundaryTree::Node* node =
                        store_.Groups()[candidate->group_id].Index().BoundaryOf(*host_pool, candidate->location);
                    if (node == nullptr || pages_taken.contains(node) || node->PendingHostStores() > 0 ||
                        node->PinnedHostEntries() > 0 ||
                        (node->parent != nullptr && node->parent->PendingHostStores() > 0)) {
                        continue;
                    }
                    if (node->Entries(BoundaryTree::kHost) == 1) {
                        LeafVictim leaf{
                            .node = node,
                            .slru_tier = candidate->slru_tier,
                            .epoch = candidate->last_access_epoch,
                            .boundary_tokens = node->boundary_tokens,
                            .first_location = candidate->location,
                        };
                        leaf.members.emplace_back(candidate->group_id, candidate->location);
                        buffered_leaf = std::move(leaf);
                        break;
                    }
                    auto leaf = resolve_leaf(*node, candidate->Rank(), /*require_all_on_disk=*/false,
                                             deferred_dirty_map, deferred_dirty_leaves);
                    if (!leaf) {
                        continue;
                    }
                    buffered_leaf = std::move(*leaf);
                    break;
                }
            }
            if (!buffered_leaf && unlocked.empty()) {
                break;
            }
            LeafVictim chosen;
            if (buffered_leaf && (unlocked.empty() || leaf_older(*buffered_leaf, unlocked.front()))) {
                chosen = std::move(*buffered_leaf);
                buffered_leaf.reset();
            } else {
                std::ranges::pop_heap(unlocked, leaf_after);
                chosen = std::move(unlocked.back());
                unlocked.pop_back();
            }
            Victim victim{
                .members = std::move(chosen.members),
                .node_with_page_taken = chosen.node,
                .nearest_untaken_page = chosen.node->parent,
                .reason = &CacheEvictor::HostEvictionStats::lru,
            };
            pages_taken.insert(chosen.node);
            for (const auto& [g, loc] : victim.members) {
                taken.insert(loc);
                take_location(g, loc);
                record_taken_location(g, loc);
            }
            victims.push_back(std::move(victim));
        }
    }

    // Whole segments go, the last first, while the rest cannot fit.
    while (!shadow.Fits(block_demands)) {
        _assert(num_placed_segments > 0, "a batch without rows always fits");
        --num_placed_segments;
        const HostSegmentRows& dropped = segments[num_placed_segments];
        for (std::size_t row = dropped.first_row; row < dropped.past_end_row; ++row) {
            --block_demands[group_ids[row]].blocks_by_bucket[static_cast<std::size_t>(buckets[row])];
        }
    }

    // Return each victim the placed segments can do without, enforcing strict
    // Host prefix closure across all stages (including Stage 2 KV duplicates).
    if (!victims.empty()) {
        std::vector<TierEvictionPlanner::VictimSet> victim_sets;
        victim_sets.reserve(victims.size());
        FlatHashMap<CacheBlockLocation, CacheEvictor::HostEvictionCounts CacheEvictor::HostEvictionStats::*>
            reason_by_loc{&scratch};
        for (const Victim& victim : victims) {
            TierEvictionPlanner::VictimSet set;
            set.members.reserve(victim.members.size());
            for (const auto& [group_id, location] : victim.members) {
                set.members.push_back({group_id, location});
                reason_by_loc.TryEmplace(location, victim.reason);
            }
            victim_sets.push_back(std::move(set));
        }
        victim_sets = MinimizeSegmentVictimsWithPrefixClosure(store_, *host_pool, shadow, std::move(victim_sets),
                                                              block_demands, &scratch);
        HostPlacementPlan plan{.num_placed = num_placed_segments};
        for (const auto& set : victim_sets) {
            for (const auto& member : set.members) {
                const auto* r = reason_by_loc.Find(member.location);
                plan.victims.push_back(HostPlacementPlan::Victim{
                    .group_id = member.group_id,
                    .location = member.location,
                    .reason = r != nullptr ? *r : &CacheEvictor::HostEvictionStats::lru,
                });
            }
        }
        return plan;
    }

    return HostPlacementPlan{.num_placed = num_placed_segments};
}

HostCache::CleanReserveReport HostCache::CleanReserveStatus(std::int32_t target_parents) const {
    const BlockPool* host_pool = store_.HostPool();
    if (host_pool == nullptr) return {.meets_target = true, .disk_saturated = false};
    const std::int32_t empty_parents = host_pool->NumEmptyLcmBlocks();
    if (empty_parents >= target_parents) return {.meets_target = true, .disk_saturated = false};
    const BlockPool* disk_pool = store_.DiskPool();
    if (disk_pool == nullptr) return {.meets_target = false, .disk_saturated = false};

    // Scan lowest-packing groups first (e.g., packing=1 State before packing=8/16
    // Full KV): whole single-slot State parents satisfy `meets_target` in O(target)
    // without touching tens of thousands of packed KV entries.
    std::vector<std::size_t> group_order(store_.Groups().size());
    std::iota(group_order.begin(), group_order.end(), 0);
    std::ranges::stable_sort(group_order, [&](std::size_t a, std::size_t b) {
        return host_pool->Packing(store_.Groups()[a].Id()) < host_pool->Packing(store_.Groups()[b].Id());
    });

    std::vector<std::size_t> state_groups;
    for (std::size_t g = 0; g < store_.Groups().size(); ++g) {
        if (store_.GroupIsState(g)) state_groups.push_back(g);
    }
    const bool multi_state = state_groups.size() > 1;
    const bool demotes_checkpoints = evictor_.DemotesCheckpoints();

    const auto all_host_state_clean = [&](const ContentHash& hash) {
        for (const std::size_t g : state_groups) {
            const CacheKey skey{.group_id = store_.Groups()[g].Id(), .content_hash = hash, .page_offset = 0};
            const auto host = store_.Groups()[g].Index().InspectResidency(*host_pool, skey);
            if (!host.present) continue;
            if (host.pinned || (!host.has_disk_peer && !(demotes_checkpoints && host.demoted))) {
                return false;
            }
        }
        return true;
    };

    const auto check_disk_saturation =
        [&](std::unordered_set<std::int32_t> counted_disk_clean_parents) -> CleanReserveReport {
        bool disk_has_free = disk_pool->NumEmptyLcmBlocks() > 0;
        if (!disk_has_free) {
            for (const auto& group : store_.Groups()) {
                if (disk_pool->NumFreeSlots(group.Id()) > 0) {
                    disk_has_free = true;
                    break;
                }
            }
        }
        if (disk_has_free || counted_disk_clean_parents.empty()) {
            return {.meets_target = false,
                    .disk_saturated = false,
                    .counted_disk_clean_parents = std::move(counted_disk_clean_parents)};
        }
        bool any_non_reserve_victim = false;
        bool any_unpinned_reserve_disk = false;
        std::int64_t indexed_disk_entries = 0;
        for (const auto& group : store_.Groups()) {
            const bool keep_going =
                group.Index().ForEachEntryUntil(*disk_pool, [&](const CacheKey& key, const auto& dentry) {
                    ++indexed_disk_entries;
                    if (dentry.pinned) return true;
                    const auto hentry = group.Index().Inspect(*host_pool, key);
                    if (!hentry || !counted_disk_clean_parents.contains(hentry->location.lcm_block_id)) {
                        any_non_reserve_victim = true;
                        return false;
                    }
                    any_unpinned_reserve_disk = true;
                    return true;
                });
            if (!keep_going) break;
        }
        const bool saturated = !any_non_reserve_victim && indexed_disk_entries >= disk_pool->NumOccupiedSlots() &&
                               any_unpinned_reserve_disk;
        return {.meets_target = false,
                .disk_saturated = saturated,
                .counted_disk_clean_parents = std::move(counted_disk_clean_parents)};
    };

    // Fast path for GDS: iterate ONLY compact DiskCommonParents per group with O(1)
    // PinnedInParent check — zero O(NumLcmBlocks) scans and zero arena zeroing!
    if (store_.UsesGds()) {
        std::int32_t clean_parents = 0;
        std::vector<std::int32_t> clean_parent_ids;
        for (const std::size_t gi : group_order) {
            const auto& group = store_.Groups()[gi];
            const std::span<const std::int32_t> active_parents = group.Index().DiskCommonParents(*host_pool);
            if (active_parents.empty()) continue;
            const std::span<const std::int32_t> disk_by_parent = group.Index().DiskCommonByParent(*host_pool);
            const bool is_state = store_.GroupIsState(group.Id());
            const bool check_multi_state = is_state && multi_state;
            for (const std::int32_t lcm_id : active_parents) {
                const auto idx = static_cast<std::size_t>(lcm_id);
                const std::int32_t occ = host_pool->OccupiedCount(lcm_id);
                if (occ <= 0 || disk_by_parent[idx] < occ) continue;
                if (group.Index().PinnedInParent(*host_pool, lcm_id) > 0) continue;
                if (check_multi_state) {
                    const bool all_ok = group.Index().ForEachParentEntryWithBoundary(
                        *host_pool, lcm_id,
                        [&](const CacheKey& key, CacheBlockLocation, bool pinned, const BoundaryTree::Node*) {
                            if (pinned) return false;
                            return all_host_state_clean(key.content_hash);
                        });
                    if (!all_ok) continue;
                }
                clean_parent_ids.push_back(lcm_id);
                if (empty_parents + ++clean_parents >= target_parents) {
                    return {.meets_target = true, .disk_saturated = false};
                }
            }
        }
        std::unordered_set<std::int32_t> counted;
        counted.reserve(clean_parent_ids.size());
        for (const std::int32_t lcm_id : clean_parent_ids) counted.insert(lcm_id);
        return check_disk_saturation(std::move(counted));
    }

    // Reuse the monotonic arena backing buffer across LRU CleanReserveStatus calls
    // so large BoundaryTrees avoid repeated glibc mmap/munmap page faults.
    const std::size_t reserve_nodes = std::min<std::size_t>(store_.Boundaries().Size() / 4 + 64, 4096);
    const std::size_t desired_scratch =
        static_cast<std::size_t>(host_pool->NumLcmBlocks() + 1) * 8 + reserve_nodes * 32 + 64 * 1024;
    if (clean_reserve_scratch_.size() < desired_scratch) {
        clean_reserve_scratch_.resize(desired_scratch);
    }
    std::pmr::monotonic_buffer_resource arena{clean_reserve_scratch_.data(), clean_reserve_scratch_.size()};

    const auto parent_slots = static_cast<std::size_t>(host_pool->NumLcmBlocks()) + 1;
    std::pmr::vector<std::int32_t> clean_slots(parent_slots, 0, &arena);
    std::pmr::vector<std::uint8_t> dirty_parent(parent_slots, 0, &arena);
    std::pmr::vector<std::uint8_t> parent_has_disk_entry(parent_slots, 0, &arena);
    std::int32_t clean_parents = 0;
    const auto record_clean_location = [&](CacheBlockLocation loc, bool backed_by_disk) {
        const auto idx = static_cast<std::size_t>(loc.lcm_block_id);
        if (backed_by_disk) parent_has_disk_entry[idx] = 1;
        if (++clean_slots[idx] == host_pool->OccupiedCount(loc.lcm_block_id)) {
            ++clean_parents;
            return empty_parents + clean_parents >= target_parents;
        }
        return false;
    };

    const auto all_host_state_demoted = [&](const ContentHash& hash) {
        bool any = false;
        for (const std::size_t g : state_groups) {
            const CacheKey skey{.group_id = store_.Groups()[g].Id(), .content_hash = hash, .page_offset = 0};
            const auto host = store_.Groups()[g].Index().InspectResidency(*host_pool, skey);
            if (!host.present) continue;
            any = true;
            if (host.pinned || !(demotes_checkpoints && host.demoted)) return false;
        }
        return any;
    };

    {
        // Single arena-backed flat hash map packing subtree/segment clean and
        // evictable states into 1 byte per node (eliminating 4 separate
        // std::unordered_maps and per-node heap churn). BoundaryTree::Node O(1)
        // pin and Disk-pair counts avoid per-group hash lookups on clean chains.
        constexpr std::uint8_t kSubtreeCleanKnown = 1u << 0;
        constexpr std::uint8_t kSubtreeClean = 1u << 1;
        constexpr std::uint8_t kSegmentCleanKnown = 1u << 2;
        constexpr std::uint8_t kSegmentClean = 1u << 3;
        constexpr std::uint8_t kSubtreeEvictKnown = 1u << 4;
        constexpr std::uint8_t kSubtreeEvict = 1u << 5;
        constexpr std::uint8_t kDemotedEvictKnown = 1u << 6;
        constexpr std::uint8_t kDemotedEvict = 1u << 7;

        FlatHashMap<const BoundaryTree::Node*, std::uint8_t> node_cache{&arena};
        if (reserve_nodes > 16) {
            node_cache.reserve(reserve_nodes);
        }
        std::vector<const BoundaryTree::Node*> climb_path;

        const auto set_flag = [&](const BoundaryTree::Node* node, std::uint8_t known_bit, std::uint8_t val_bit,
                                  bool value) {
            std::uint8_t& bits = node_cache[node];
            bits = static_cast<std::uint8_t>((bits & ~val_bit) | known_bit | (value ? val_bit : 0));
        };

        const auto node_covered_by_device = [&](const BoundaryTree::Node& node) {
            return node.OnDevice() && (store_.NumStateGroups() == 0 || node.HasCheckpoint(BoundaryTree::kDevice)) &&
                   store_.DeviceBoundaryComplete(node);
        };
        const auto node_self_clean = [&](const BoundaryTree::Node& node) {
            if (node.PendingHostStores() > 0 || node.PinnedHostEntries() > 0) return false;
            const std::int32_t host_entries = node.Entries(BoundaryTree::kHost);
            if (host_entries == 0 || node.DiskHostPairs() == host_entries) return true;
            const bool dead_tail = node.tail_tokens > 0 && !store_.Boundaries().Tails().Contains(node.hash);
            if (dead_tail) return true;
            const bool device_covered = node_covered_by_device(node);
            if (device_covered && node.StateEntries(BoundaryTree::kHost) == 0) return true;
            if (!device_covered && node.Entries(BoundaryTree::kHost) - node.StateEntries(BoundaryTree::kHost) >
                                       node.Entries(BoundaryTree::kDisk) - node.StateEntries(BoundaryTree::kDisk)) {
                return false;
            }
            bool clean = true;
            std::int32_t found_host = 0;
            store_.ForEachBoundaryKey(
                CacheKey{.content_hash = node.hash}, node.tail_tokens, [&](std::size_t g, const CacheKey& bkey) {
                    if (!clean || found_host == host_entries) return;
                    if (store_.GroupIsState(g) && node.StateEntries(BoundaryTree::kHost) == 0) return;
                    const auto res = store_.Groups()[g].Index().InspectResidency(*host_pool, bkey);
                    if (!res.present) return;
                    ++found_host;
                    if (res.pinned) {
                        clean = false;
                        return;
                    }
                    if (res.has_disk_peer) return;
                    if (store_.GroupIsState(g)) {
                        if (!(demotes_checkpoints && res.demoted)) clean = false;
                    } else if (!device_covered) {
                        clean = false;
                    }
                });
            return clean;
        };
        const auto subtree_clean = [&](const BoundaryTree::Node* root) -> bool {
            if (root == nullptr) return false;
            if (const auto* it = node_cache.Find(root); it != nullptr && (*it & kSubtreeCleanKnown) != 0) {
                return (*it & kSubtreeClean) != 0;
            }
            struct Frame {
                const BoundaryTree::Node* node;
                const BoundaryTree::Node* next_child;
                bool clean;
            };
            std::vector<Frame> stack;
            stack.push_back(Frame{root, root->first_child, node_self_clean(*root)});
            while (!stack.empty()) {
                Frame& top = stack.back();
                if (!top.clean) {
                    set_flag(top.node, kSubtreeCleanKnown, kSubtreeClean, false);
                    stack.pop_back();
                    if (!stack.empty()) stack.back().clean = false;
                    continue;
                }
                if (const BoundaryTree::Node* child = top.next_child) {
                    top.next_child = child->next_sibling;
                    if (!child->OnHost()) continue;
                    if (const auto* it = node_cache.Find(child); it != nullptr && (*it & kSubtreeCleanKnown) != 0) {
                        if ((*it & kSubtreeClean) == 0) top.clean = false;
                        continue;
                    }
                    stack.push_back(Frame{child, child->first_child, node_self_clean(*child)});
                    continue;
                }
                set_flag(top.node, kSubtreeCleanKnown, kSubtreeClean, true);
                stack.pop_back();
            }
            const auto* result = node_cache.Find(root);
            return result != nullptr && (*result & kSubtreeClean) != 0;
        };

        const auto subtree_unpinned_and_settled = [&](const BoundaryTree::Node* root) -> bool {
            if (root == nullptr) return false;
            if (const auto* it = node_cache.Find(root); it != nullptr && (*it & kSubtreeEvictKnown) != 0) {
                return (*it & kSubtreeEvict) != 0;
            }
            struct Frame {
                const BoundaryTree::Node* node;
                const BoundaryTree::Node* next_child;
                bool ok;
            };
            const auto node_ok = [&](const BoundaryTree::Node& n) {
                return n.PendingHostStores() == 0 && n.PinnedHostEntries() == 0;
            };
            std::vector<Frame> stack;
            stack.push_back(Frame{root, root->first_child, node_ok(*root)});
            while (!stack.empty()) {
                Frame& top = stack.back();
                if (!top.ok) {
                    set_flag(top.node, kSubtreeEvictKnown, kSubtreeEvict, false);
                    stack.pop_back();
                    if (!stack.empty()) stack.back().ok = false;
                    continue;
                }
                if (const BoundaryTree::Node* child = top.next_child) {
                    top.next_child = child->next_sibling;
                    if (!child->OnHost()) continue;
                    if (const auto* it = node_cache.Find(child); it != nullptr && (*it & kSubtreeEvictKnown) != 0) {
                        if ((*it & kSubtreeEvict) == 0) top.ok = false;
                        continue;
                    }
                    stack.push_back(Frame{child, child->first_child, node_ok(*child)});
                    continue;
                }
                set_flag(top.node, kSubtreeEvictKnown, kSubtreeEvict, true);
                stack.pop_back();
            }
            const auto* result = node_cache.Find(root);
            return result != nullptr && (*result & kSubtreeEvict) != 0;
        };

        const auto exclusive_unpinned_parent = [&](const BoundaryTree::Node* node) -> bool {
            return node->parent != nullptr && node->parent->OnHost() && node->parent->PendingHostStores() == 0 &&
                   node->parent->checkpoint_boundaries_in_subtree[BoundaryTree::kHost] ==
                       node->checkpoint_boundaries_in_subtree[BoundaryTree::kHost] &&
                   node->parent->checkpoint_boundaries_in_subtree[BoundaryTree::kDevice] ==
                       node->checkpoint_boundaries_in_subtree[BoundaryTree::kDevice] &&
                   node->parent->PinnedHostEntries() == 0;
        };

        const auto segment_clean = [&](const BoundaryTree::Node* node) -> bool {
            // Match planHostSegments' upward climb: with State groups, evicting
            // a segment also sweeps exclusive Host ancestors serving no other
            // Host or Device checkpoint. Abort immediately on the first dirty
            // exclusive ancestor and memoize linear chains on the way up.
            if (const auto* it = node_cache.Find(node); it != nullptr && (*it & kSegmentCleanKnown) != 0) {
                return (*it & kSegmentClean) != 0;
            }
            if (store_.NumStateGroups() == 0) {
                const bool ok =
                    (node->parent == nullptr || node->parent->PendingHostStores() == 0) && subtree_clean(node);
                set_flag(node, kSegmentCleanKnown, kSegmentClean, ok);
                return ok;
            }
            if (!subtree_clean(node)) {
                set_flag(node, kSegmentCleanKnown, kSegmentClean, false);
                return false;
            }
            const BoundaryTree::Node* top = node;
            climb_path.clear();
            while (exclusive_unpinned_parent(top)) {
                const BoundaryTree::Node* parent = top->parent;
                if (parent->children_on_host > 1 || climb_path.size() % 8 == 0) {
                    if (const auto* it = node_cache.Find(parent); it != nullptr && (*it & kSegmentCleanKnown) != 0) {
                        const bool ok = (*it & kSegmentClean) != 0;
                        climb_path.push_back(top);
                        for (std::size_t i = 0; i < climb_path.size(); ++i) {
                            if (i == 0 || i + 1 == climb_path.size() || (i % 8) == 0 ||
                                climb_path[i]->children_on_host > 1) {
                                set_flag(climb_path[i], kSegmentCleanKnown, kSegmentClean, ok);
                            }
                        }
                        return ok;
                    }
                }
                if (!node_self_clean(*parent)) {
                    set_flag(parent, kSubtreeCleanKnown, kSubtreeClean, false);
                    climb_path.push_back(top);
                    for (std::size_t i = 0; i < climb_path.size(); ++i) {
                        if (i == 0 || i + 1 == climb_path.size() || (i % 8) == 0 ||
                            climb_path[i]->children_on_host > 1) {
                            set_flag(climb_path[i], kSegmentCleanKnown, kSegmentClean, false);
                        }
                    }
                    return false;
                }
                if (parent->children_on_host > 1) {
                    // Temporarily mark `top` clean so subtree_clean(parent)
                    // skips the branch we already verified.
                    set_flag(top, kSubtreeCleanKnown, kSubtreeClean, true);
                    if (!subtree_clean(parent)) {
                        climb_path.push_back(top);
                        for (std::size_t i = 0; i < climb_path.size(); ++i) {
                            if (i == 0 || i + 1 == climb_path.size() || (i % 8) == 0 ||
                                climb_path[i]->children_on_host > 1) {
                                set_flag(climb_path[i], kSegmentCleanKnown, kSegmentClean, false);
                            }
                        }
                        return false;
                    }
                }
                climb_path.push_back(top);
                top = parent;
            }
            const bool ok = (top->parent == nullptr || top->parent->PendingHostStores() == 0);
            climb_path.push_back(top);
            for (std::size_t i = 0; i < climb_path.size(); ++i) {
                if (i == 0 || i + 1 == climb_path.size() || (i % 8) == 0 || climb_path[i]->children_on_host > 1) {
                    set_flag(climb_path[i], kSegmentCleanKnown, kSegmentClean, ok);
                }
            }
            return ok;
        };

        // In planHostSegments, a demoted State checkpoint ranks in
        // VictimClass::kDemoted (evicted ahead of VictimClass::kClean without
        // requiring Disk copies of its exclusive segment), provided the swept
        // segment has no pinned entries or pending Host stores.
        const auto demoted_segment_evictable = [&](const BoundaryTree::Node* node) -> bool {
            if (const auto* it = node_cache.Find(node); it != nullptr && (*it & kDemotedEvictKnown) != 0) {
                return (*it & kDemotedEvict) != 0;
            }
            if (store_.NumStateGroups() == 0) {
                const bool ok = (node->parent == nullptr || node->parent->PendingHostStores() == 0) &&
                                subtree_unpinned_and_settled(node);
                set_flag(node, kDemotedEvictKnown, kDemotedEvict, ok);
                return ok;
            }
            if (!subtree_unpinned_and_settled(node)) {
                set_flag(node, kDemotedEvictKnown, kDemotedEvict, false);
                return false;
            }
            const BoundaryTree::Node* top = node;
            climb_path.clear();
            while (exclusive_unpinned_parent(top)) {
                const BoundaryTree::Node* parent = top->parent;
                if (const auto* it = node_cache.Find(parent); it != nullptr && (*it & kDemotedEvictKnown) != 0) {
                    const bool ok = (*it & kDemotedEvict) != 0;
                    climb_path.push_back(top);
                    for (const BoundaryTree::Node* visited : climb_path) {
                        set_flag(visited, kDemotedEvictKnown, kDemotedEvict, ok);
                    }
                    return ok;
                }
                if (parent->children_on_host > 1) {
                    set_flag(top, kSubtreeEvictKnown, kSubtreeEvict, true);
                    if (!subtree_unpinned_and_settled(parent)) {
                        climb_path.push_back(top);
                        for (const BoundaryTree::Node* visited : climb_path) {
                            set_flag(visited, kDemotedEvictKnown, kDemotedEvict, false);
                        }
                        return false;
                    }
                }
                climb_path.push_back(top);
                top = parent;
            }
            const bool ok = (top->parent == nullptr || top->parent->PendingHostStores() == 0);
            set_flag(node, kDemotedEvictKnown, kDemotedEvict, ok);
            set_flag(top, kDemotedEvictKnown, kDemotedEvict, ok);
            return ok;
        };

        const bool has_state = store_.NumStateGroups() > 0;
        const std::int32_t num_parents = host_pool->NumLcmBlocks();
        for (const std::size_t gi : group_order) {
            const auto& group = store_.Groups()[gi];
            const bool is_state = store_.GroupIsState(group.Id());
            if (!is_state) {
                if (group.Index().NumDiskCommonEntries(*host_pool) == 0) continue;
                const std::span<const std::int32_t> disk_by_parent = group.Index().DiskCommonByParent(*host_pool);
                const BoundaryTree::Node* prev_clean_node = nullptr;
                for (std::int32_t lcm_id = 1; lcm_id <= num_parents; ++lcm_id) {
                    const auto idx = static_cast<std::size_t>(lcm_id);
                    const std::int32_t disk_cnt = disk_by_parent[idx];
                    if (disk_cnt == 0) continue;
                    const std::int32_t occ = host_pool->OccupiedCount(lcm_id);
                    if (occ <= 0 || disk_cnt < occ) {
                        dirty_parent[idx] = 1;
                        continue;
                    }
                    const bool all_ok = group.Index().ForEachParentEntryWithBoundary(
                        *host_pool, lcm_id,
                        [&](const CacheKey& key, CacheBlockLocation, bool pinned, const BoundaryTree::Node* node) {
                            if (pinned) return false;
                            const BoundaryTree::Node* resolved =
                                node != nullptr ? node : store_.Boundaries().Find(key.content_hash);
                            if (resolved == nullptr) return false;
                            // Consecutive slots in a packed KV parent usually
                            // belong to the same exclusive chain: if this node
                            // climbs straight through `prev_clean_node` (or
                            // vice versa), it shares the exact same clean top.
                            if (prev_clean_node != nullptr &&
                                (resolved == prev_clean_node ||
                                 (has_state &&
                                  ((resolved->parent == prev_clean_node && exclusive_unpinned_parent(resolved)) ||
                                   (prev_clean_node->parent == resolved &&
                                    exclusive_unpinned_parent(prev_clean_node)))))) {
                                prev_clean_node = resolved;
                                return true;
                            }
                            if (!segment_clean(resolved)) return false;
                            prev_clean_node = resolved;
                            return true;
                        });
                    if (!all_ok) {
                        dirty_parent[idx] = 1;
                        continue;
                    }
                    clean_slots[idx] = occ;
                    parent_has_disk_entry[idx] = 1;
                    if (empty_parents + ++clean_parents >= target_parents) {
                        return {.meets_target = true, .disk_saturated = false};
                    }
                }
            } else {
                bool met = false;
                group.Index().ForEachEntryResidencyWithBoundary(
                    *host_pool, [&](const CacheKey& key, CacheBlockLocation loc,
                                    PrefixCacheIndex::ResidencySnapshot res, const BoundaryTree::Node* node) {
                        const auto idx = static_cast<std::size_t>(loc.lcm_block_id);
                        if (met || dirty_parent[idx]) return;
                        if (res.pinned) {
                            dirty_parent[idx] = 1;
                            return;
                        }
                        const bool on_disk = res.has_disk_peer;
                        const bool demoted_state = !on_disk && demotes_checkpoints && res.demoted;
                        if (!on_disk && !demoted_state) {
                            dirty_parent[idx] = 1;
                            return;
                        }
                        const BoundaryTree::Node* resolved =
                            node != nullptr ? node : store_.Boundaries().Find(key.content_hash);
                        if (resolved == nullptr) {
                            dirty_parent[idx] = 1;
                            return;
                        }
                        const bool independent_ckpt =
                            resolved->checkpoint_boundaries_in_subtree[BoundaryTree::kHost] >= 2 ||
                            resolved->checkpoint_boundaries_in_subtree[BoundaryTree::kDevice] > 0;
                        bool clean = false;
                        if (on_disk) {
                            clean = (!multi_state || all_host_state_clean(key.content_hash)) &&
                                    (independent_ckpt || segment_clean(resolved));
                        } else {
                            clean = (!multi_state || all_host_state_demoted(key.content_hash)) &&
                                    (independent_ckpt || demoted_segment_evictable(resolved));
                        }
                        if (!clean) {
                            dirty_parent[idx] = 1;
                            return;
                        }
                        if (record_clean_location(loc, /*backed_by_disk=*/on_disk)) met = true;
                    });
                if (met) return {.meets_target = true, .disk_saturated = false};
            }
        }
    }

    std::unordered_set<std::int32_t> counted_disk_clean_parents;
    for (std::int32_t lcm_id = 1; lcm_id <= host_pool->NumLcmBlocks(); ++lcm_id) {
        const auto idx = static_cast<std::size_t>(lcm_id);
        const std::int32_t occ = host_pool->OccupiedCount(lcm_id);
        if (!dirty_parent[idx] && parent_has_disk_entry[idx] && occ > 0 && clean_slots[idx] == occ) {
            counted_disk_clean_parents.insert(lcm_id);
        }
    }
    return check_disk_saturation(std::move(counted_disk_clean_parents));
}

HostCache::HostAllocationBatch HostCache::AcquireHostSegments(std::span<const std::uint32_t> group_ids,
                                                              std::span<const std::int32_t> buckets,
                                                              std::span<const HostSegmentRows> segments) {
    return acquireHostPlacement(planHostSegments(group_ids, buckets, segments), group_ids, buckets, segments);
}

HostCache::HostAllocationBatch HostCache::acquireHostPlacement(const HostPlacementPlan& plan,
                                                               std::span<const std::uint32_t> group_ids,
                                                               std::span<const std::int32_t> buckets,
                                                               std::span<const HostSegmentRows> segments) {
    for (const auto& [node, block] : plan.discovered_host_state_pins) {
        store_.Boundaries().SuspendHostStateSegment(*node, *block);
    }
    if (plan.tiered) {
        const auto victims = TieredVictims(plan.tiered, std::pmr::get_default_resource());
        FatalCheck(evictor_
                       .EvictPlanned(victims, false,
                                     CacheEvictor::VictimReasons{
                                         .victim = &CacheEvictor::DeviceEvictionStats::admission,
                                         .stranded_suffix = &CacheEvictor::DeviceEvictionStats::stranded_suffix,
                                         .request_reclaim = &CacheEvictor::DeviceEvictionStats::request_reclaim})
                       .empty(),
                   "a joint Host plan cannot reclaim live Device owners");
    }
    // Evict, then allocate: the fit holds once the victims are gone.
    BlockPool& host = *store_.HostPool();
    constexpr std::size_t kPrefetchDistance = 8;
    for (std::size_t i = 0; i < plan.victims.size(); ++i) {
        const auto& [group_id, location, reason] = plan.victims[i];
        if (plan.victims.size() - i > 2 * kPrefetchDistance) {
            const auto& future = plan.victims[i + 2 * kPrefetchDistance];
            host.PrefetchRelease(future.location);
            store_.Groups()[future.group_id].Index().PrefetchEvictions(host, /*slot=*/&future.location,
                                                                       /*entry=*/nullptr, /*removal=*/nullptr);
        }
        if (plan.victims.size() - i > kPrefetchDistance) {
            const auto& future = plan.victims[i + kPrefetchDistance];
            store_.Groups()[future.group_id].Index().PrefetchEvictions(host, /*slot=*/nullptr,
                                                                       /*entry=*/&future.location,
                                                                       /*removal=*/nullptr);
        }
        if (plan.victims.size() - i > kPrefetchDistance / 2) {
            const auto& future = plan.victims[i + kPrefetchDistance / 2];
            store_.Groups()[future.group_id].Index().PrefetchEvictions(host, /*slot=*/nullptr, /*entry=*/nullptr,
                                                                       /*removal=*/&future.location);
        }
        // A checkpoint takes the other State groups' at its hash along.
        if (store_.Groups()[group_id].Index().Contains(host, location)) {
            FatalCheck(evictor_.EvictHostCachedBlock(group_id, location, reason),
                       "a planned Host victim became pinned");
        }
        FatalCheck(!host.IsOccupied(location), "a planned Host victim's block is still occupied");
    }
    HostAllocationBatch batch;
    batch.blocks.resize(group_ids.size());
    batch.stats.requested = group_ids.size();
    const std::size_t num_placed_rows = plan.num_placed == 0 ? 0 : segments[plan.num_placed - 1].past_end_row;
    for (std::uint32_t group_id = 0; group_id < store_.Groups().size(); ++group_id) {
        std::vector<std::size_t> rows;
        std::vector<std::int32_t> group_buckets;
        for (std::size_t row = 0; row < num_placed_rows; ++row) {
            if (group_ids[row] == group_id) {
                rows.push_back(row);
                group_buckets.push_back(buckets[row]);
            }
        }
        std::vector<CacheBlockRef> blocks = host.AcquireBlocksInBuckets(group_id, group_buckets);
        FatalCheck(blocks.size() == rows.size(), "a planned Host placement did not fit");
        for (std::size_t j = 0; j < rows.size(); ++j) {
            batch.blocks[rows[j]] = std::move(blocks[j]);
        }
    }
    batch.stats.allocated = num_placed_rows;
    batch.stats.unallocated = batch.stats.requested - num_placed_rows;
    return batch;
}

}  // namespace tokenspeed
