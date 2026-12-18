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

#include "cache/coordinator/gds_tiered.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <queue>
#include <set>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "cache/coordinator/eviction_candidates.h"
#include "cache/coordinator/eviction_plan.h"
#include "cache/coordinator/gds_capacity_units.h"
#include "cache/coordinator/gds_rank_worker.h"
#include "cache/coordinator/publication_preview.h"
#include "cache/coordinator/tier_eviction_planner.h"
#include "core/profile_span.h"

namespace tokenspeed {
namespace {

using KeySet = std::unordered_set<CacheKey, CacheKeyHash>;
using LocSet = std::unordered_set<CacheBlockLocation, CacheBlockLocationHash>;

struct RemovalRecord {
    TieredGdsPlan::Member member;
    std::int32_t depth_tokens{0};
    bool is_state{false};
};

struct CopyRecord {
    CacheKey key;
    std::int32_t depth_tokens{0};
    bool is_state{false};
};

struct RankedUnitGreater {
    bool operator()(const GdsRankedUnit& a, const GdsRankedUnit& b) const {
        const auto ka = std::tuple{a.ordinary, a.score, a.fresh, a.sequence, static_cast<int>(a.kind)};
        const auto kb = std::tuple{b.ordinary, b.score, b.fresh, b.sequence, static_cast<int>(b.kind)};
        if (ka != kb) return ka > kb;
        return ContentHashLess(b.hash, a.hash);
    }
};

// O(K) critical-path consumer of GdsRankWorker's immutable RankSnapshot.
// Performs zero full scans, zero DropIndex/Cover builds, and verifies live physical
// safety (unpinned, unprotected, live replica existence, live subtree exclusivity)
// before committing each victim.
class GdsAdmissionConsumer {
public:
    GdsAdmissionConsumer(const CacheStore& store, const AdmissionCandidateConstraints* constraints)
        : store_{store},
          constraints_{constraints},
          preview_{constraints ? constraints->publication.get() : nullptr},
          dev_plan_{store.DevicePool(), store.Groups()},
          dev_demand_{EmptyBlockDemands(store)},
          host_demand_{EmptyBlockDemands(store)},
          dev_units_{store.DevicePool(), store.Groups().size()} {
        if (store_.HostPool() != nullptr) {
            host_plan_.emplace(*store_.HostPool(), store_.Groups());
            host_units_.emplace(*store_.HostPool(), store_.Groups().size());
        }
        stats_.watermark = store_.Checkpoints().Watermark();
        stats_.host_watermark = store_.Checkpoints().HostWatermark();
        if (auto* ranker = store_.GdsRanker()) {
            snapshot_ = ranker->CurrentSnapshot();
        }
    }

    bool FitDevice(std::span<const BlockPlacementDemand> demand) {
        ProfileSpan profile_span{"GdsConsumer::FitDevice"};
        dev_demand_.assign(demand.begin(), demand.end());
        if (dev_plan_.Fits(dev_demand_)) {
            return true;
        }

        auto run_snapshot = [&]() -> bool {
            if (!snapshot_) return false;
            std::int64_t shortfall = dev_plan_.ParentShortfall(dev_demand_);
            std::size_t removals_at_check = dev_removals_.size();

            auto check_fit = [&]() -> bool {
                if (dev_removals_.size() - removals_at_check <
                    static_cast<std::size_t>(std::max<std::int64_t>(1, shortfall))) {
                    return false;
                }
                shortfall = dev_plan_.ParentShortfall(dev_demand_);
                removals_at_check = dev_removals_.size();
                return shortfall == 0;
            };

            // 1. Evict Device orphans first (free — zero checkpoints lost).
            while (dev_orphan_cursor_ < snapshot_->device_orphans.size()) {
                const ContentHash& hash = snapshot_->device_orphans[dev_orphan_cursor_++];
                if (const auto* node = store_.Boundaries().Find(hash)) {
                    if (liveAnySubtreeCkpts(*node) == 0) {
                        evictNodeOrphanBlocks(*node);
                        if (check_fit()) return true;
                    }
                }
            }
            if (dev_plan_.Fits(dev_demand_)) return true;

            // 2. Unified replica-aware Device priority queue (kHostBacked / kDiskBacked / kUnbacked)
            // merged with O(log K) promoted parent leaves.
            while (auto unit_opt = popNextDeviceUnit()) {
                GdsRankedUnit unit = std::move(*unit_opt);
                if (dropped_ckpts_.contains(unit.hash)) continue;
                const auto* node = store_.Boundaries().Find(unit.hash);
                if (!node) continue;

                // Apply PublicationPreview adjustment if an unpublished preview checkpoint
                // splits this checkpoint's exclusive prefix.
                adjustForPreview(unit, *node);

                if (unit.kind == GdsActionKind::kHostBacked || unit.kind == GdsActionKind::kDiskBacked) {
                    if (consumeBackedUnit(unit, *node)) {
                        if (check_fit()) return true;
                    }
                } else {
                    if (consumeUnbackedUnit(unit, *node)) {
                        if (check_fit()) return true;
                    }
                }
            }
            return dev_plan_.Fits(dev_demand_);
        };

        if (run_snapshot()) {
            return true;
        }

        // Deterministic cold-start / turnover sync: if the round-start snapshot exhausted before
        // fitting and there are pending mutations, sync once and consume newly ranked units.
        if (auto* ranker = store_.GdsRanker(); ranker && ranker->HasPendingEvents()) {
            snapshot_ = ranker->SyncAndSnapshot();
            dev_orphan_cursor_ = 0;
            dev_ranked_cursor_ = 0;
            host_orphan_cursor_ = 0;
            host_clean_cursor_ = 0;
            host_ranked_cursor_ = 0;
            promoted_dev_ = {};
            promoted_host_ = {};
            if (run_snapshot()) {
                return true;
            }
        }

        // Rare physical capacity fallback (e.g., held State checkpoints whose unowned KV must be
        // reclaimed, or extreme fragmentation where Host migration failed).
        if (fitDeviceCapacityFallback()) {
            return true;
        }
        return false;
    }

    bool AddHostRows(std::span<const std::uint32_t> groups, std::span<const std::int32_t> buckets, bool allow_loss) {
        if (!host_plan_) return false;

        for (std::size_t i = 0; i < groups.size(); ++i) {
            ++host_demand_[groups[i]].blocks_by_bucket[static_cast<std::size_t>(buckets[i])];
        }
        if (host_plan_->Fits(host_demand_)) {
            return true;
        }

        HostUndoMark mark = markHostState();
        if (fundHost(allow_loss, /*incoming_score=*/std::nullopt, /*incoming_fresh=*/false,
                     /*incoming_hash=*/nullptr)) {
            return true;
        }
        rollbackHostState(mark);
        for (std::size_t i = 0; i < groups.size(); ++i) {
            --host_demand_[groups[i]].blocks_by_bucket[static_cast<std::size_t>(buckets[i])];
        }
        return false;
    }

    // Host rows the caller could not place, reported in the finished plan's stats.
    void CountHostCopyRejections(std::uint64_t rejections) { stats_.host_copy_rejections = rejections; }

    std::shared_ptr<const TieredGdsPlan> Finish(bool has_host_tier) {
        ProfileSpan profile_span{"GdsConsumer::Finish"};
        auto result = std::make_shared<TieredGdsPlan>();

        // O(K log K) sort using pre-recorded depth/is_state — zero hash lookups!
        auto member_cmp = [](const RemovalRecord& a, const RemovalRecord& b) {
            return std::tuple{-a.depth_tokens, !a.is_state, a.member.group, a.member.location.lcm_block_id,
                              a.member.location.slot_index} < std::tuple{-b.depth_tokens, !b.is_state, b.member.group,
                                                                         b.member.location.lcm_block_id,
                                                                         b.member.location.slot_index};
        };
        std::sort(dev_removals_.begin(), dev_removals_.end(), member_cmp);
        result->device_removals.reserve(dev_removals_.size());
        for (const auto& rec : dev_removals_) result->device_removals.push_back(rec.member);

        if (has_host_tier) {
            std::sort(host_removals_.begin(), host_removals_.end(), member_cmp);
            result->host_removals.reserve(host_removals_.size());
            for (const auto& rec : host_removals_) result->host_removals.push_back(rec.member);

            std::sort(host_copies_.begin(), host_copies_.end(), [](const CopyRecord& a, const CopyRecord& b) {
                const auto ka = std::tuple{-a.depth_tokens, !a.is_state, a.key.group_id};
                const auto kb = std::tuple{-b.depth_tokens, !b.is_state, b.key.group_id};
                if (ka != kb) return ka < kb;
                if (a.key.content_hash != b.key.content_hash)
                    return ContentHashLess(a.key.content_hash, b.key.content_hash);
                return a.key.page_offset < b.key.page_offset;
            });
            result->host_copies.reserve(host_copies_.size());
            for (const auto& rec : host_copies_) result->host_copies.push_back(rec.key);

            result->host_kept.reserve(host_kept_set_.size());
            for (const auto& key : host_kept_set_) {
                if (!host_copy_set_.contains(key) && !host_removed_keys_.contains(key) &&
                    store_.Groups()[key.group_id].Index().Contains(*store_.HostPool(), key)) {
                    result->host_kept.push_back(key);
                }
            }
        }

        result->losses = std::move(losses_);
        result->fresh_rejections = std::move(fresh_rejections_);
        result->stats = stats_;
        result->trace = std::move(trace_);
        result->stats.committed_plans = 1;
        result->stats.planning_nanoseconds =
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started_).count();
        result->stats.device_copies_released = result->device_removals.size();
        result->stats.host_copies_reserved = result->host_copies.size();
        return result;
    }

private:
    struct HostUndoMark {
        std::size_t host_removals_size{0};
        std::size_t host_copies_size{0};
        std::size_t losses_size{0};
        std::size_t fresh_rejections_size{0};
        std::size_t host_kept_added_size{0};
        std::size_t dropped_ckpts_added_size{0};
        std::size_t dropped_lower_nodes_size{0};
        std::size_t host_orphan_cursor{0};
        std::size_t host_clean_cursor{0};
        std::size_t host_ranked_cursor{0};
        std::size_t trace_size{0};
        std::priority_queue<GdsRankedUnit, std::vector<GdsRankedUnit>, RankedUnitGreater> promoted_host;
        GdsEvictionStats stats;
    };

    HostUndoMark markHostState() const {
        return HostUndoMark{
            .host_removals_size = host_removals_.size(),
            .host_copies_size = host_copies_.size(),
            .losses_size = losses_.size(),
            .fresh_rejections_size = fresh_rejections_.size(),
            .host_kept_added_size = host_kept_log_.size(),
            .dropped_ckpts_added_size = dropped_ckpt_log_.size(),
            .dropped_lower_nodes_size = dropped_lower_node_log_.size(),
            .host_orphan_cursor = host_orphan_cursor_,
            .host_clean_cursor = host_clean_cursor_,
            .host_ranked_cursor = host_ranked_cursor_,
            .trace_size = trace_.size(),
            .promoted_host = promoted_host_,
            .stats = stats_,
        };
    }

    void rollbackHostState(const HostUndoMark& mark) {
        while (host_removals_.size() > mark.host_removals_size) {
            const auto& rec = host_removals_.back();
            host_plan_->Restore(rec.member.group, rec.member.location);
            host_removed_locs_.erase(rec.member.location);
            if (rec.member.key) host_removed_keys_.erase(*rec.member.key);
            host_removals_.pop_back();
        }
        while (host_copies_.size() > mark.host_copies_size) {
            const auto& key = host_copies_.back().key;
            host_copy_set_.erase(key);
            if (auto loc = store_.LocationOf(store_.DevicePool(), key.group_id, key)) {
                const auto bucket = store_.Groups()[key.group_id].Allocator().BucketOf(*loc);
                --host_demand_[key.group_id].blocks_by_bucket[static_cast<std::size_t>(bucket)];
            }
            host_copies_.pop_back();
        }
        while (host_kept_log_.size() > mark.host_kept_added_size) {
            host_kept_set_.erase(host_kept_log_.back());
            host_kept_log_.pop_back();
        }
        while (dropped_ckpt_log_.size() > mark.dropped_ckpts_added_size) {
            const auto& hash = dropped_ckpt_log_.back();
            dropped_ckpts_.erase(hash);
            if (const auto* node = store_.Boundaries().Find(hash)) {
                for (const auto* anc = node; anc != nullptr; anc = anc->parent) {
                    --dropped_subtree_delta_[anc];
                }
            }
            dropped_ckpt_log_.pop_back();
        }
        while (dropped_lower_node_log_.size() > mark.dropped_lower_nodes_size) {
            const auto* node = dropped_lower_node_log_.back();
            for (const auto* anc = node; anc != nullptr; anc = anc->parent) {
                --dropped_lower_subtree_delta_[anc];
            }
            dropped_lower_node_log_.pop_back();
        }
        losses_.resize(mark.losses_size);
        while (fresh_rejections_.size() > mark.fresh_rejections_size) {
            fresh_rejection_set_.erase(fresh_rejections_.back());
            fresh_rejections_.pop_back();
        }
        host_orphan_cursor_ = mark.host_orphan_cursor;
        host_clean_cursor_ = mark.host_clean_cursor;
        host_ranked_cursor_ = mark.host_ranked_cursor;
        trace_.resize(mark.trace_size);
        promoted_host_ = mark.promoted_host;
        stats_ = mark.stats;
    }

    bool isDevProtected(CacheBlockLocation loc) const noexcept {
        return constraints_ != nullptr && constraints_->protected_locations.contains(loc);
    }
    bool isHostProtected(CacheBlockLocation loc) const noexcept {
        return constraints_ != nullptr && constraints_->host_protected_locations.contains(loc);
    }
    bool isDevReclaim(CacheBlockLocation loc) const noexcept {
        return constraints_ != nullptr && constraints_->request_reclaim_locations.contains(loc);
    }

    std::int32_t liveAnySubtreeCkpts(const BoundaryTree::Node& node) const noexcept {
        const auto it = dropped_subtree_delta_.find(&node);
        const std::int32_t dropped = it == dropped_subtree_delta_.end() ? 0 : it->second;
        return std::max<std::int32_t>(0, node.AnyTierCheckpointsInSubtree() - dropped);
    }

    bool hasLiveCheckpointAt(const BoundaryTree::Node& node) const noexcept {
        if (dropped_ckpts_.contains(node.hash)) return false;
        return node.HasCheckpoint(BoundaryTree::kDevice) || node.HasCheckpoint(BoundaryTree::kHost) ||
               node.HasCheckpoint(BoundaryTree::kDisk);
    }

    bool isLiveDevNode(const BoundaryTree::Node& node) const noexcept {
        return node.IsDeviceCheckpointNode() && !dev_cleared_nodes_.contains(&node);
    }

    std::int32_t liveDevNodesInSubtree(const BoundaryTree::Node& node) const noexcept {
        const auto it = dev_cleared_subtree_delta_.find(&node);
        const std::int32_t cleared = it == dev_cleared_subtree_delta_.end() ? 0 : it->second;
        return std::max<std::int32_t>(0, node.DeviceCheckpointNodesInSubtree() - cleared);
    }

    // True iff no strict descendant of `node` still holds any live Device entry needed by any checkpoint.
    bool isDeviceLeaf(const BoundaryTree::Node& node) const noexcept {
        return (liveDevNodesInSubtree(node) - (isLiveDevNode(node) ? 1 : 0)) == 0;
    }

    // True iff walking upward from `prev_child` to `parent` stays within this checkpoint's exclusive
    // Device segment (stops at any ancestor checkpoint boundary or sibling branch still holding Device blocks).
    bool canWalkDeviceParent(const BoundaryTree::Node& parent, const BoundaryTree::Node& prev_child) const noexcept {
        if (hasLiveCheckpointAt(parent)) return false;
        const std::int32_t other_dev =
            liveDevNodesInSubtree(parent) - (isLiveDevNode(parent) ? 1 : 0) - liveDevNodesInSubtree(prev_child);
        return other_dev <= 0;
    }

    void markDevNodeCleared(const BoundaryTree::Node& node) {
        if (!node.IsDeviceCheckpointNode()) return;
        if (!dev_cleared_nodes_.insert(&node).second) return;
        for (const auto* anc = &node; anc != nullptr; anc = anc->parent) {
            ++dev_cleared_subtree_delta_[anc];
        }
    }

    std::int32_t liveLowerSubtreeCkpts(const BoundaryTree::Node& node) const noexcept {
        const auto it = dropped_lower_subtree_delta_.find(&node);
        const std::int32_t dropped = it == dropped_lower_subtree_delta_.end() ? 0 : it->second;
        return std::max<std::int32_t>(0, node.LowerTierCheckpointsInSubtree() - dropped);
    }

    void markCheckpointDevReleased(const BoundaryTree::Node& node) { dev_released_ckpts_.insert(node.hash); }

    bool hasLiveHostOrPromise(const CacheKey& key) const {
        if (store_.HostPool() == nullptr) return false;
        if (host_copy_set_.contains(key) || store_.HasReservedHostKey(key)) return true;
        if (host_removed_keys_.contains(key)) return false;
        return store_.Groups()[key.group_id].Index().Contains(*store_.HostPool(), key);
    }

    bool hasLiveDisk(const CacheKey& key) const {
        if (store_.DiskPool() == nullptr) return false;
        return store_.Groups()[key.group_id].Index().Contains(*store_.DiskPool(), key);
    }

    bool hasLiveHostOrDisk(const CacheKey& key) const { return hasLiveHostOrPromise(key) || hasLiveDisk(key); }

    bool isStateHeldOnDevice(const BoundaryTree::Node& node) const {
        if (preview_ && preview_->Holds(node.hash)) return true;
        for (std::size_t g = 0; g < store_.Groups().size(); ++g) {
            if (!store_.GroupIsState(g)) continue;
            const CacheKey key{.group_id = static_cast<std::uint32_t>(g), .content_hash = node.hash};
            const auto entry = store_.Groups()[g].Index().Inspect(store_.DevicePool(), key);
            if (entry && (entry->pinned || isDevProtected(entry->location))) return true;
        }
        return false;
    }

    bool isStateHeldOnHost(const BoundaryTree::Node& node) const {
        if (!store_.HostPool()) return false;
        if (preview_ && preview_->Holds(node.hash)) return true;
        for (std::size_t g = 0; g < store_.Groups().size(); ++g) {
            if (!store_.GroupIsState(g)) continue;
            const CacheKey key{.group_id = static_cast<std::uint32_t>(g), .content_hash = node.hash};
            if (store_.HasReservedHostKey(key) || host_copy_set_.contains(key) || host_kept_set_.contains(key)) {
                return true;
            }
            const auto entry = store_.Groups()[g].Index().Inspect(*store_.HostPool(), key);
            if (entry && (entry->pinned || isHostProtected(entry->location))) return true;
        }
        return false;
    }

    bool hasCompleteHostOrPromiseState(const BoundaryTree::Node& node) const {
        if (!store_.HostPool()) return false;
        for (std::size_t g = 0; g < store_.Groups().size(); ++g) {
            if (!store_.GroupIsState(g)) continue;
            const CacheKey key{.group_id = static_cast<std::uint32_t>(g), .content_hash = node.hash};
            if (!hasLiveHostOrPromise(key)) return false;
        }
        return true;
    }

    bool hasCompleteLowerState(const BoundaryTree::Node& node) const {
        if (!store_.HostPool() && !store_.DiskPool()) return false;
        for (std::size_t g = 0; g < store_.Groups().size(); ++g) {
            if (!store_.GroupIsState(g)) continue;
            const CacheKey key{.group_id = static_cast<std::uint32_t>(g), .content_hash = node.hash};
            if (!hasLiveHostOrDisk(key)) return false;
        }
        return true;
    }

    bool addDeviceRemoval(std::uint32_t group, CacheBlockLocation loc, const std::optional<CacheKey>& key,
                          std::int32_t depth_tokens) {
        if (!dev_removed_locs_.insert(loc).second) return false;
        dev_plan_.Remove(group, loc);
        dev_removals_.push_back(RemovalRecord{
            .member = TieredGdsPlan::Member{group, loc, key, isDevReclaim(loc)},
            .depth_tokens = depth_tokens,
            .is_state = store_.GroupIsState(group),
        });
        if (key) {
            if (const auto* node = store_.Boundaries().Find(key->content_hash)) {
                const std::int32_t removed = ++dev_removed_count_by_node_[node];
                if (removed >= node->Entries(BoundaryTree::kDevice)) {
                    markDevNodeCleared(*node);
                }
            }
        }
        return true;
    }

    bool addHostRemoval(std::uint32_t group, CacheBlockLocation loc, const CacheKey& key, std::int32_t depth_tokens) {
        if (host_kept_set_.contains(key)) return false;
        if (!host_removed_locs_.insert(loc).second) return false;
        host_removed_keys_.insert(key);
        host_plan_->Remove(group, loc);
        host_removals_.push_back(RemovalRecord{
            .member = TieredGdsPlan::Member{group, loc, key, false},
            .depth_tokens = depth_tokens,
            .is_state = store_.GroupIsState(group),
        });
        return true;
    }

    void evictNodeOrphanBlocks(const BoundaryTree::Node& node) {
        CacheKey boundary{.content_hash = node.hash};
        store_.ForEachBoundaryKey(boundary, node.tail_tokens, [&](std::size_t g, const CacheKey& key) {
            const auto entry = store_.Groups()[g].Index().Inspect(store_.DevicePool(), key);
            if (!entry || entry->pinned || isDevProtected(entry->location)) return;
            if (addDeviceRemoval(static_cast<std::uint32_t>(g), entry->location, key, node.boundary_tokens)) {
                ++stats_.orphan_blocks;
            }
        });
    }

    void evictHostNodeOrphanBlocks(const BoundaryTree::Node& node) {
        if (!store_.HostPool()) return;
        CacheKey boundary{.content_hash = node.hash};
        store_.ForEachBoundaryKey(boundary, node.tail_tokens, [&](std::size_t g, const CacheKey& key) {
            if (host_kept_set_.contains(key)) return;
            const auto entry = store_.Groups()[g].Index().Inspect(*store_.HostPool(), key);
            if (!entry || entry->pinned || isHostProtected(entry->location)) return;
            addHostRemoval(static_cast<std::uint32_t>(g), entry->location, key, node.boundary_tokens);
        });
    }

    std::optional<GdsRankedUnit> popNextDeviceUnit() {
        const bool has_snap = snapshot_ && dev_ranked_cursor_ < snapshot_->device_ranked.size();
        const bool has_prom = !promoted_dev_.empty();
        if (!has_snap && !has_prom) return std::nullopt;
        if (!has_prom) return snapshot_->device_ranked[dev_ranked_cursor_++];
        if (!has_snap) {
            auto u = promoted_dev_.top();
            promoted_dev_.pop();
            return u;
        }
        const auto& s = snapshot_->device_ranked[dev_ranked_cursor_];
        const auto& p = promoted_dev_.top();
        if (RankedUnitGreater{}(s, p)) {
            auto u = p;
            promoted_dev_.pop();
            return u;
        }
        return snapshot_->device_ranked[dev_ranked_cursor_++];
    }

    std::optional<double> peekNextOrdinaryDeviceScore() const {
        std::optional<double> best;
        if (snapshot_) {
            for (std::size_t i = dev_ranked_cursor_; i < snapshot_->device_ranked.size(); ++i) {
                const auto& u = snapshot_->device_ranked[i];
                if (!u.ordinary || dropped_ckpts_.contains(u.hash)) continue;
                if (const auto* node = store_.Boundaries().Find(u.hash); node && !isStateHeldOnDevice(*node)) {
                    best = u.score;
                    break;
                }
            }
        }
        if (!promoted_dev_.empty()) {
            const auto& p = promoted_dev_.top();
            if (p.ordinary && !dropped_ckpts_.contains(p.hash)) {
                if (!best || p.score < *best) best = p.score;
            }
        }
        return best;
    }

    void adjustForPreview(GdsRankedUnit& unit, const BoundaryTree::Node& node) const {
        if (!preview_) return;
        // If an unpublished preview point lies strictly between unit.fallback_tokens and unit.tokens
        // along this branch (detected via protected_locations stopping the KV walk), adjust fallback & size.
        std::int32_t protected_tokens = unit.fallback_tokens;
        std::int64_t live_units = 0;
        if (liveAnySubtreeCkpts(node) <= 1) {
            for (const auto* p = &node; p != nullptr && liveAnySubtreeCkpts(*p) <= 1; p = p->parent) {
                bool any_protected_kv = false;
                CacheKey boundary{.content_hash = p->hash};
                store_.ForEachBoundaryKey(boundary, p->tail_tokens, [&](std::size_t g, const CacheKey& key) {
                    if (store_.GroupIsState(g)) {
                        if (p == &node) {
                            const auto entry = store_.Groups()[g].Index().Inspect(store_.DevicePool(), key);
                            if (entry && !entry->pinned && !isDevProtected(entry->location) &&
                                !dev_removed_locs_.contains(entry->location)) {
                                live_units += dev_units_.Weight(static_cast<std::uint32_t>(g));
                            }
                        }
                        return;
                    }
                    const auto entry = store_.Groups()[g].Index().Inspect(store_.DevicePool(), key);
                    if (!entry) return;
                    if (isDevProtected(entry->location) || entry->pinned) {
                        any_protected_kv = true;
                        return;
                    }
                    if (!dev_removed_locs_.contains(entry->location)) {
                        live_units += dev_units_.Weight(static_cast<std::uint32_t>(g));
                    }
                });
                if (any_protected_kv && p != &node) {
                    protected_tokens = std::max(protected_tokens, p->boundary_tokens);
                    break;
                }
            }
        }
        if (protected_tokens > unit.fallback_tokens && live_units > 0 && unit.kind == GdsActionKind::kUnbacked) {
            unit.fallback_tokens = protected_tokens;
            unit.benefit = store_.EvictionConfig().prefill_cost->Between(protected_tokens, unit.tokens);
            unit.size_blocks = dev_units_.Blocks(live_units);
            unit.score = unit.stamp + unit.benefit / unit.size_blocks;
        }
    }

    // Releases ONLY backed Device blocks (State if all State groups are backed, plus deepest
    // contiguous exclusive KV suffix where every KV block on each page is backed), stopping as
    // soon as dev_demand_ fits to avoid unnecessary eviction of hot KV pages.
    bool consumeBackedUnit(const GdsRankedUnit& unit, const BoundaryTree::Node& node) {
        const bool allow_disk = (unit.kind == GdsActionKind::kDiskBacked);
        auto key_backed = [&](const CacheKey& key) -> bool {
            return allow_disk ? hasLiveHostOrDisk(key) : hasLiveHostOrPromise(key);
        };
        const bool state_backed = allow_disk ? hasCompleteLowerState(node) : hasCompleteHostOrPromiseState(node);
        if (!state_backed) return false;

        std::size_t removed_now = 0;
        // 1. Release backed Device State blocks first.
        bool dev_state_remains = false;
        for (std::size_t g = 0; g < store_.Groups().size(); ++g) {
            if (!store_.GroupIsState(g)) continue;
            const CacheKey key{.group_id = static_cast<std::uint32_t>(g), .content_hash = node.hash};
            const auto entry = store_.Groups()[g].Index().Inspect(store_.DevicePool(), key);
            if (!entry || dev_removed_locs_.contains(entry->location)) continue;
            if (entry->pinned || isDevProtected(entry->location)) {
                dev_state_remains = true;
                continue;
            }
            if (addDeviceRemoval(static_cast<std::uint32_t>(g), entry->location, key, node.boundary_tokens)) {
                ++removed_now;
            }
        }

        // Stop immediately if releasing the State block(s) already satisfied demand!
        if (removed_now > 0 && dev_plan_.Fits(dev_demand_)) {
            if (unit.ordinary)
                ++stats_.evicted_units;
            else
                ++stats_.demoted_units;
            return true;
        }

        // 2. If no Device State remains on this checkpoint and it has no remaining Device-bearing
        // descendant nodes, release the deepest contiguous Host/Disk-backed suffix of its
        // exclusive Device KV pages, stopping as soon as dev_demand_ fits.
        bool reached_parent_ckpt = false;
        if (!dev_state_remains && isDeviceLeaf(node)) {
            std::int64_t shortfall = dev_plan_.ParentShortfall(dev_demand_);
            std::size_t removals_at_check = dev_removals_.size();
            const BoundaryTree::Node* p = &node;
            const BoundaryTree::Node* prev = nullptr;
            bool stopped_early = false;
            for (; p != nullptr; prev = p, p = p->parent) {
                if (prev != nullptr && !canWalkDeviceParent(*p, *prev)) break;
                std::vector<std::tuple<std::uint32_t, CacheBlockLocation, CacheKey>> page_blocks;
                bool page_safe = true;
                CacheKey boundary{.content_hash = p->hash};
                store_.ForEachBoundaryKey(boundary, p->tail_tokens, [&](std::size_t g, const CacheKey& key) {
                    if (store_.GroupIsState(g) || !page_safe) return;
                    const auto entry = store_.Groups()[g].Index().Inspect(store_.DevicePool(), key);
                    if (!entry || dev_removed_locs_.contains(entry->location)) return;
                    if (entry->pinned || isDevProtected(entry->location) || !key_backed(key)) {
                        page_safe = false;
                        return;
                    }
                    page_blocks.emplace_back(static_cast<std::uint32_t>(g), entry->location, key);
                });
                if (!page_safe) {
                    stopped_early = true;
                    break;
                }
                for (const auto& [g, loc, key] : page_blocks) {
                    if (addDeviceRemoval(g, loc, key, p->boundary_tokens)) {
                        ++removed_now;
                    }
                }
                if (dev_removals_.size() - removals_at_check >=
                    static_cast<std::size_t>(std::max<std::int64_t>(1, shortfall))) {
                    shortfall = dev_plan_.ParentShortfall(dev_demand_);
                    removals_at_check = dev_removals_.size();
                    if (shortfall == 0) {
                        stopped_early = true;
                        break;
                    }
                }
            }
            // If we released all Device KV up to the parent checkpoint boundary without hitting an
            // unbacked/pinned page, this checkpoint's entire suffix is now off Device!
            if (!stopped_early) {
                reached_parent_ckpt = true;
            }
        }

        if (removed_now == 0) return false;
        if (unit.ordinary)
            ++stats_.evicted_units;
        else
            ++stats_.demoted_units;
        ObserveGdsScore(
            trace_, {unit.hash, CacheTier::kDevice,
                     unit.ordinary ? GdsScoreObservation::Cause::kEviction : GdsScoreObservation::Cause::kDemotion,
                     unit.tokens, unit.fallback_tokens, unit.stamp, unit.size_blocks, unit.score, stats_.watermark});
        // If this checkpoint is now completely backed off Device, unlock its parent's backed suffix!
        if (!dev_state_remains && reached_parent_ckpt) {
            markCheckpointDevReleased(node);
            maybePromoteParentOnDevice(unit);
        }
        return true;
    }

    // Consumes an unbacked Device checkpoint: tries minimal deepest-first WB migration to Host
    // first (when WB enabled and checkpoint is ordinary/non-demoted); falls back to logical drop
    // if Host rejects or WB off.
    bool consumeUnbackedUnit(const GdsRankedUnit& unit, const BoundaryTree::Node& node) {
        if (isStateHeldOnDevice(node)) return false;

        // Collect all live unpinned, unprotected exclusive Device blocks of this checkpoint
        // in deepest-first, State-first order.
        struct DevItem {
            std::uint32_t group;
            CacheBlockLocation loc;
            CacheKey key;
            std::int32_t depth;
            bool is_state;
            bool copyable;
            bool demoted;
            bool strict_exclusive;
        };
        std::vector<DevItem> items;
        bool any_undemoted = false;
        bool all_copyable = true;

        auto inspect_and_collect = [&](const BoundaryTree::Node& p, bool only_state) {
            CacheKey boundary{.content_hash = p.hash};
            store_.ForEachBoundaryKey(boundary, p.tail_tokens, [&](std::size_t g, const CacheKey& key) {
                const bool is_st = store_.GroupIsState(g);
                if (is_st != only_state) return;
                const auto entry = store_.Groups()[g].Index().Inspect(store_.DevicePool(), key);
                if (!entry || dev_removed_locs_.contains(entry->location)) return;
                if (entry->pinned || isDevProtected(entry->location)) return;
                const bool dem =
                    entry->metadata.demoted || (entry->metadata.session && entry->metadata.session->demoted);
                const bool sup = entry->metadata.eviction.last_access_epoch == CacheStore::kSupersededAccessEpoch;
                if (!dem) any_undemoted = true;
                if (dem || sup) all_copyable = false;
                items.push_back(DevItem{
                    .group = static_cast<std::uint32_t>(g),
                    .loc = entry->location,
                    .key = key,
                    .depth = p.boundary_tokens,
                    .is_state = is_st,
                    .copyable = !dem && !sup,
                    .demoted = dem,
                    .strict_exclusive = true,
                });
            });
        };

        // Own State blocks at `node` first.
        inspect_and_collect(node, /*only_state=*/true);

        // Exclusive Device KV pages deepest-first if `node` has no remaining Device-bearing descendants.
        // Buffer each page so a pinned/protected block on any KV group discards the entire page and stops
        // immediately (preserving the Host-suffix invariant across all KV groups on the page).
        const bool is_dev_leaf = isDeviceLeaf(node);
        bool reached_parent_ckpt = false;
        if (is_dev_leaf) {
            const BoundaryTree::Node* p = &node;
            const BoundaryTree::Node* prev = nullptr;
            bool stopped_early = false;
            for (; p != nullptr; prev = p, p = p->parent) {
                if (prev != nullptr && !canWalkDeviceParent(*p, *prev)) break;
                std::vector<DevItem> page_items;
                bool page_safe = true;
                bool page_any_undemoted = false;
                bool page_all_copyable = true;
                const bool page_strict_exclusive = liveAnySubtreeCkpts(*p) <= 1;
                CacheKey boundary{.content_hash = p->hash};
                store_.ForEachBoundaryKey(boundary, p->tail_tokens, [&](std::size_t g, const CacheKey& key) {
                    if (store_.GroupIsState(g) || !page_safe) return;
                    const auto entry = store_.Groups()[g].Index().Inspect(store_.DevicePool(), key);
                    if (!entry || dev_removed_locs_.contains(entry->location)) return;
                    if (entry->pinned || isDevProtected(entry->location)) {
                        page_safe = false;
                        return;
                    }
                    const bool dem =
                        entry->metadata.demoted || (entry->metadata.session && entry->metadata.session->demoted);
                    const bool sup = entry->metadata.eviction.last_access_epoch == CacheStore::kSupersededAccessEpoch;
                    if (!dem) page_any_undemoted = true;
                    if (dem || sup) page_all_copyable = false;
                    page_items.push_back(DevItem{
                        .group = static_cast<std::uint32_t>(g),
                        .loc = entry->location,
                        .key = key,
                        .depth = p->boundary_tokens,
                        .is_state = false,
                        .copyable = !dem && !sup,
                        .demoted = dem,
                        .strict_exclusive = page_strict_exclusive,
                    });
                });
                if (!page_safe) {
                    stopped_early = true;
                    break;
                }
                if (page_any_undemoted) any_undemoted = true;
                if (!page_all_copyable) all_copyable = false;
                items.insert(items.end(), page_items.begin(), page_items.end());
            }
            if (!stopped_early) {
                reached_parent_ckpt = true;
            }
        }

        if (items.empty()) return false;

        const bool already_backed_host = hasCompleteHostOrPromiseState(node);

        // 1. Try Write-Back Migration to Host for ONLY the minimal deepest-first suffix of `items`
        // required to satisfy dev_demand_ (preserving Host-suffix invariant without over-migrating!).
        bool migrated_to_host = false;
        bool attempted_wb_host = false;
        bool rejected_by_host = false;
        bool rejected_by_host_fresh = false;
        double rejected_incoming_host_score = 0.0;
        std::size_t wb_count = items.size();

        if (store_.WritesBackEvictions() && store_.HostPool() != nullptr && any_undemoted && all_copyable &&
            unit.ordinary) {
            // Find minimal deepest-first page/state boundary count `wb_count` needed to satisfy demand.
            // Fast path: if parent shortfall exceeds items.size(), we know all items are needed.
            std::int64_t shortfall = dev_plan_.ParentShortfall(dev_demand_);
            if (shortfall > static_cast<std::int64_t>(items.size())) {
                wb_count = items.size();
            } else {
                wb_count = 0;
                std::size_t i = 0;
                std::vector<std::pair<std::uint32_t, CacheBlockLocation>> trial_removed;
                std::size_t trial_at_check = 0;
                while (i < items.size()) {
                    const std::int32_t cur_depth = items[i].depth;
                    const bool cur_state = items[i].is_state;
                    while (i < items.size() && items[i].depth == cur_depth && items[i].is_state == cur_state) {
                        dev_plan_.Remove(items[i].group, items[i].loc);
                        trial_removed.emplace_back(items[i].group, items[i].loc);
                        ++i;
                    }
                    wb_count = i;
                    if (trial_removed.size() - trial_at_check >=
                        static_cast<std::size_t>(std::max<std::int64_t>(1, shortfall))) {
                        shortfall = dev_plan_.ParentShortfall(dev_demand_);
                        trial_at_check = trial_removed.size();
                        if (shortfall == 0) break;
                    }
                }
                for (auto it = trial_removed.rbegin(); it != trial_removed.rend(); ++it) {
                    dev_plan_.Restore(it->first, it->second);
                }
            }

            std::vector<CopyRecord> needed_copies;
            std::vector<CacheKey> needed_kept;
            std::int64_t host_copy_units = 0;
            bool migration_valid = true;

            // Ensure every State group of `node` is on Host (already or copied from Device).
            for (std::size_t g = 0; g < store_.Groups().size(); ++g) {
                if (!store_.GroupIsState(g)) continue;
                const CacheKey key{.group_id = static_cast<std::uint32_t>(g), .content_hash = node.hash};
                if (hasLiveHostOrPromise(key)) {
                    if (store_.Groups()[g].Index().Contains(*store_.HostPool(), key)) {
                        needed_kept.push_back(key);
                    }
                    continue;
                }
                const auto dev_entry = store_.Groups()[g].Index().Inspect(store_.DevicePool(), key);
                if (!dev_entry || dev_entry->metadata.demoted ||
                    (dev_entry->metadata.session && dev_entry->metadata.session->demoted) ||
                    dev_entry->metadata.eviction.last_access_epoch == CacheStore::kSupersededAccessEpoch) {
                    migration_valid = false;
                    break;
                }
                needed_copies.push_back(CopyRecord{key, node.boundary_tokens, true});
                host_copy_units += host_units_->Weight(static_cast<std::uint32_t>(g));
            }

            // Every removed KV block in items[0..wb_count) that is not yet on Host/Promise must be copied.
            if (migration_valid) {
                for (std::size_t k = 0; k < wb_count; ++k) {
                    const auto& item = items[k];
                    if (item.is_state) continue;
                    if (hasLiveHostOrPromise(item.key)) {
                        if (store_.Groups()[item.group].Index().Contains(*store_.HostPool(), item.key)) {
                            needed_kept.push_back(item.key);
                        }
                        continue;
                    }
                    needed_copies.push_back(CopyRecord{item.key, item.depth, false});
                    host_copy_units += host_units_->Weight(item.group);
                }
            }

            if (migration_valid && !needed_copies.empty()) {
                HostUndoMark mark = markHostState();
                for (const auto& k : needed_kept) {
                    if (host_kept_set_.insert(k).second) host_kept_log_.push_back(k);
                }
                for (const auto& rec : needed_copies) {
                    if (!host_copy_set_.insert(rec.key).second) continue;
                    host_copies_.push_back(rec);
                    const auto loc = store_.LocationOf(store_.DevicePool(), rec.key.group_id, rec.key);
                    if (!loc) {
                        migration_valid = false;
                        break;
                    }
                    const auto bucket = store_.Groups()[rec.key.group_id].Allocator().BucketOf(*loc);
                    ++host_demand_[rec.key.group_id].blocks_by_bucket[static_cast<std::size_t>(bucket)];
                }

                if (migration_valid) {
                    attempted_wb_host = true;
                    const double incoming_host_size = host_units_->Blocks(host_copy_units);
                    const double incoming_host_score =
                        incoming_host_size > 0.0 ? (unit.host_stamp + unit.benefit / incoming_host_size) : 0.0;
                    bool funded = host_plan_->Fits(host_demand_);
                    bool host_beat_incoming = false;
                    if (!funded) {
                        funded = fundHost(/*allow_loss=*/true, incoming_host_score, unit.fresh, &unit.hash,
                                          &host_beat_incoming);
                    }
                    if (funded) {
                        migrated_to_host = true;
                    } else {
                        rejected_by_host = host_beat_incoming;
                        rejected_by_host_fresh = host_beat_incoming && unit.fresh;
                        rejected_incoming_host_score = incoming_host_score;
                        rollbackHostState(mark);
                    }
                } else {
                    rollbackHostState(mark);
                }
            } else if (migration_valid && needed_copies.empty() && already_backed_host) {
                migrated_to_host = true;
            }
        }

        if (migrated_to_host) {
            for (std::size_t k = 0; k < wb_count; ++k) {
                addDeviceRemoval(items[k].group, items[k].loc, items[k].key, items[k].depth);
            }
            if (any_undemoted)
                ++stats_.evicted_units;
            else
                ++stats_.demoted_units;
            ObserveGdsScore(trace_, {unit.hash, CacheTier::kDevice, GdsScoreObservation::Cause::kEviction, unit.tokens,
                                     unit.fallback_tokens, unit.stamp, unit.size_blocks, unit.score, stats_.watermark});
            if (is_dev_leaf && reached_parent_ckpt && wb_count == items.size()) {
                markCheckpointDevReleased(node);
                maybePromoteParentOnDevice(unit);
            }
            return true;
        }

        // 2. Logical drop (WB disabled, demoted, or Host rejected/exhausted migration).
        // Never logically drop KV blocks shared with surviving lower-tier descendants/siblings
        // (strict_exclusive == false); only own State blocks and strictly exclusive KV pages may
        // be discarded without copying to Host.
        bool drop_any_undemoted = false;
        std::vector<DevItem> drop_items;
        drop_items.reserve(items.size());
        for (const auto& item : items) {
            if (!item.is_state && !item.strict_exclusive) continue;
            if (!item.demoted) drop_any_undemoted = true;
            drop_items.push_back(item);
        }
        if (drop_items.empty()) return false;

        // Check whether dropping `drop_items` actually breaks the checkpoint's route (any removed block
        // lacking a live Host/Disk replica breaks the route even if its State was on Host!).
        bool route_broken = !hasCompleteLowerState(node);
        for (const auto& item : drop_items) {
            addDeviceRemoval(item.group, item.loc, item.key, item.depth);
            if (!route_broken && !hasLiveHostOrDisk(item.key)) {
                route_broken = true;
            }
        }

        if (route_broken) {
            markCheckpointDropped(node);
            losses_.push_back(unit.hash);

            const bool ordinary = drop_any_undemoted && unit.ordinary;
            const auto next_ord = peekNextOrdinaryDeviceScore();
            const bool rejected =
                rejected_by_host_fresh || (unit.fresh && ordinary && next_ord.has_value() && unit.score < *next_ord);
            if (rejected) {
                if (fresh_rejection_set_.insert(unit.hash).second) {
                    fresh_rejections_.push_back(unit.hash);
                }
                ++stats_.logical_rejections;
                ++stats_.retention_rejections;
            } else {
                ++stats_.logical_evictions;
                if (ordinary) {
                    ++stats_.evicted_units;
                    if (rejected_by_host || attempted_wb_host) {
                        const double h_score = rejected_by_host ? rejected_incoming_host_score : unit.score;
                        stats_.host_watermark = std::max(stats_.host_watermark, h_score);
                    } else {
                        stats_.watermark = std::max(stats_.watermark, unit.score);
                    }
                } else {
                    ++stats_.demoted_units;
                }
            }
            if (unit.mixed_tier) ++stats_.mixed_tier_units;
            ObserveGdsScore(trace_,
                            {unit.hash, (rejected_by_host || attempted_wb_host) ? CacheTier::kHost : CacheTier::kDevice,
                             rejected   ? GdsScoreObservation::Cause::kRejection
                             : ordinary ? GdsScoreObservation::Cause::kEviction
                                        : GdsScoreObservation::Cause::kDemotion,
                             unit.tokens, unit.fallback_tokens,
                             (rejected_by_host || attempted_wb_host) ? unit.host_stamp : unit.stamp, unit.size_blocks,
                             rejected_by_host ? rejected_incoming_host_score : unit.score,
                             (rejected_by_host || attempted_wb_host) ? stats_.host_watermark : stats_.watermark});

            if (store_.HostPool() != nullptr && !isStateHeldOnHost(node)) {
                // `node` was already removed from `liveLowerSubtreeCkpts` by `markCheckpointDropped(node)`
                // (or was Device-only and never counted), so only 0 remaining lower-tier checkpoints is exclusive.
                evictCheckpointExclusiveHostBlocks(node, /*max_allowed_lower=*/0);
            }
            maybePromoteParentOnDevice(unit);
        } else {
            if (drop_any_undemoted)
                ++stats_.evicted_units;
            else
                ++stats_.demoted_units;
        }
        return true;
    }

    void markCheckpointDropped(const BoundaryTree::Node& node) {
        if (!dropped_ckpts_.insert(node.hash).second) return;
        dropped_ckpt_log_.push_back(node.hash);
        for (const auto* anc = &node; anc != nullptr; anc = anc->parent) {
            ++dropped_subtree_delta_[anc];
        }
        if (node.HasCheckpoint(BoundaryTree::kHost) || node.HasCheckpoint(BoundaryTree::kDisk)) {
            dropped_lower_node_log_.push_back(&node);
            for (const auto* anc = &node; anc != nullptr; anc = anc->parent) {
                ++dropped_lower_subtree_delta_[anc];
            }
        }
    }

    void evictCheckpointExclusiveHostBlocks(const BoundaryTree::Node& node, std::int32_t max_allowed_lower) {
        if (!store_.HostPool()) return;
        for (std::size_t g = 0; g < store_.Groups().size(); ++g) {
            if (!store_.GroupIsState(g)) continue;
            const CacheKey key{.group_id = static_cast<std::uint32_t>(g), .content_hash = node.hash};
            const auto entry = store_.Groups()[g].Index().Inspect(*store_.HostPool(), key);
            if (entry && !entry->pinned && !isHostProtected(entry->location)) {
                addHostRemoval(static_cast<std::uint32_t>(g), entry->location, key, node.boundary_tokens);
            }
        }
        if (liveLowerSubtreeCkpts(node) <= max_allowed_lower) {
            for (const auto* p = &node; p != nullptr && liveLowerSubtreeCkpts(*p) <= max_allowed_lower; p = p->parent) {
                CacheKey boundary{.content_hash = p->hash};
                store_.ForEachBoundaryKey(boundary, p->tail_tokens, [&](std::size_t g, const CacheKey& key) {
                    if (store_.GroupIsState(g)) return;
                    const auto entry = store_.Groups()[g].Index().Inspect(*store_.HostPool(), key);
                    if (entry && !entry->pinned && !isHostProtected(entry->location)) {
                        addHostRemoval(static_cast<std::uint32_t>(g), entry->location, key, p->boundary_tokens);
                    }
                });
            }
        }
    }

    // When dropping or backing-off a leaf exposes its parent checkpoint as a new Device leaf,
    // compute the parent's updated exclusive leaf score in O(segment_pages) and push to promoted_dev_.
    void maybePromoteParentOnDevice(const GdsRankedUnit& dropped_unit) {
        if (!snapshot_ || !dropped_unit.parent_hash) return;
        const ContentHash& phash = *dropped_unit.parent_hash;
        if (dropped_ckpts_.contains(phash) || dev_released_ckpts_.contains(phash)) return;
        const auto* pnode = store_.Boundaries().Find(phash);
        if (!pnode || !isDeviceLeaf(*pnode)) return;
        const auto mit = snapshot_->ckpt_meta.find(phash);
        if (mit == snapshot_->ckpt_meta.end()) return;
        const auto& meta = mit->second;

        const bool is_strict_leaf = (liveAnySubtreeCkpts(*pnode) <= 1);
        std::int64_t total_units = 0;
        std::int64_t hb_units = 0;
        bool hb_open = store_.HostPool() != nullptr && hasCompleteHostOrPromiseState(*pnode);
        const BoundaryTree::Node* prev = nullptr;
        for (const auto* p = pnode; p != nullptr; prev = p, p = p->parent) {
            if (prev != nullptr && !canWalkDeviceParent(*p, *prev)) break;
            bool page_hb = hb_open;
            std::int64_t page_units = 0;
            CacheKey boundary{.content_hash = p->hash};
            store_.ForEachBoundaryKey(boundary, p->tail_tokens, [&](std::size_t g, const CacheKey& key) {
                const bool is_st = store_.GroupIsState(g);
                if (is_st && p != pnode) return;
                const auto entry = store_.Groups()[g].Index().Inspect(store_.DevicePool(), key);
                if (!entry || entry->pinned || isDevProtected(entry->location) ||
                    dev_removed_locs_.contains(entry->location))
                    return;
                const std::int64_t w = dev_units_.Weight(static_cast<std::uint32_t>(g));
                page_units += w;
                if (!is_st && page_hb && !hasLiveHostOrPromise(key)) page_hb = false;
            });
            total_units += page_units;
            if (page_hb)
                hb_units += page_units;
            else
                hb_open = false;
        }
        if (hb_units > 0) {
            const double sz = dev_units_.Blocks(hb_units);
            const double eff = meta.benefit / store_.EvictionConfig().host_cost_divisor;
            promoted_dev_.push(GdsRankedUnit{
                .kind = GdsActionKind::kHostBacked,
                .hash = meta.hash,
                .parent_hash = meta.parent_hash,
                .ordinary = true,
                .fresh = meta.fresh,
                .device_ready = meta.device_ready,
                .mixed_tier = !meta.device_ready,
                .tokens = meta.tokens,
                .fallback_tokens = meta.fallback_tokens,
                .sequence = meta.sequence,
                .stamp = meta.stamp,
                .host_stamp = meta.host_stamp,
                .benefit = eff,
                .size_blocks = sz,
                .score = meta.stamp + eff / sz,
                .disk_read_cost = meta.disk_read_cost,
                .depth_tokens = pnode->boundary_tokens,
            });
        }
        const std::int64_t rem = total_units - hb_units;
        if ((is_strict_leaf || store_.WritesBackEvictions()) && rem > 0) {
            const double sz = dev_units_.Blocks(rem);
            promoted_dev_.push(GdsRankedUnit{
                .kind = GdsActionKind::kUnbacked,
                .hash = meta.hash,
                .parent_hash = meta.parent_hash,
                .ordinary = true,
                .fresh = meta.fresh,
                .device_ready = meta.device_ready,
                .mixed_tier = !meta.device_ready,
                .tokens = meta.tokens,
                .fallback_tokens = meta.fallback_tokens,
                .sequence = meta.sequence,
                .stamp = meta.stamp,
                .host_stamp = meta.host_stamp,
                .benefit = meta.benefit,
                .size_blocks = sz,
                .score = meta.stamp + meta.benefit / sz,
                .disk_read_cost = meta.disk_read_cost,
                .depth_tokens = pnode->boundary_tokens,
            });
        }
    }

    std::optional<GdsRankedUnit> popNextHostUnit() {
        const bool has_snap = snapshot_ && host_ranked_cursor_ < snapshot_->host_ranked.size();
        const bool has_prom = !promoted_host_.empty();
        if (!has_snap && !has_prom) return std::nullopt;
        if (!has_prom) return snapshot_->host_ranked[host_ranked_cursor_++];
        if (!has_snap) {
            auto u = promoted_host_.top();
            promoted_host_.pop();
            return u;
        }
        const auto& s = snapshot_->host_ranked[host_ranked_cursor_];
        const auto& p = promoted_host_.top();
        if (RankedUnitGreater{}(s, p)) {
            auto u = p;
            promoted_host_.pop();
            return u;
        }
        return snapshot_->host_ranked[host_ranked_cursor_++];
    }

    // Funds host_demand_ using host_unused (dead orphans, then Device duplicates) ->
    // host_clean (Disk-backed) -> host_ranked.
    // When called from WB Device migration, `incoming_score` enforces economic admission:
    // never evict a higher-score ordinary Host checkpoint to admit a cheaper incoming migration.
    bool fundHost(bool allow_loss, std::optional<double> incoming_score, bool incoming_fresh,
                  const ContentHash* incoming_hash, bool* host_beat_incoming = nullptr) {
        if (!host_plan_) return false;
        if (host_plan_->Fits(host_demand_)) return true;
        if (!snapshot_) return false;

        std::int64_t shortfall = host_plan_->ParentShortfall(host_demand_);
        std::size_t removals_at_check = host_removals_.size();
        auto check_fit = [&]() -> bool {
            if (host_removals_.size() - removals_at_check <
                static_cast<std::size_t>(std::max<std::int64_t>(1, shortfall))) {
                return false;
            }
            shortfall = host_plan_->ParentShortfall(host_demand_);
            removals_at_check = host_removals_.size();
            return shortfall == 0;
        };

        auto is_on_device_unremoved = [&](std::size_t g, const CacheKey& key) -> bool {
            const auto dev_e = store_.Groups()[g].Index().Inspect(store_.DevicePool(), key);
            return dev_e.has_value() && !dev_removed_locs_.contains(dev_e->location);
        };

        // 1. Free unused Host blocks: dead orphans first, then redundant Device-backed Host duplicates.
        while (host_orphan_cursor_ < snapshot_->host_unused.size()) {
            const auto& u = snapshot_->host_unused[host_orphan_cursor_++];
            const auto* node = store_.Boundaries().Find(u.hash);
            if (!node) continue;
            const bool is_state_entry = (u.group_id == GdsRankSnapshot::kAllGroups - 1);
            if (u.dead_orphan && liveAnySubtreeCkpts(*node) > 0) {
                // Node still has a checkpoint entry; allow only if its route is actually broken/unavailable.
                if (node->HasCheckpoint(BoundaryTree::kDevice) || node->HasCheckpoint(BoundaryTree::kHost) ||
                    node->HasCheckpoint(BoundaryTree::kDisk)) {
                    const auto mit = snapshot_->ckpt_meta.find(node->hash);
                    if (mit != snapshot_->ckpt_meta.end() && mit->second.available) continue;
                }
            }

            // For non-dead State duplicates, verify all State groups at `node` still live on Device.
            if (!u.dead_orphan && is_state_entry) {
                bool all_dev_state = true;
                for (std::size_t g = 0; g < store_.Groups().size(); ++g) {
                    if (!store_.GroupIsState(g)) continue;
                    const CacheKey sk{.group_id = static_cast<std::uint32_t>(g), .content_hash = node->hash};
                    if (!is_on_device_unremoved(g, sk)) {
                        all_dev_state = false;
                        break;
                    }
                }
                if (!all_dev_state) continue;
            }

            CacheKey boundary{.content_hash = node->hash};
            bool fitted = false;
            store_.ForEachBoundaryKey(boundary, node->tail_tokens, [&](std::size_t g, const CacheKey& key) {
                if (fitted) return;
                if (store_.GroupIsState(g) != is_state_entry) return;
                if (host_kept_set_.contains(key)) return;
                const auto entry = store_.Groups()[g].Index().Inspect(*store_.HostPool(), key);
                if (!entry || entry->pinned || isHostProtected(entry->location) ||
                    host_removed_locs_.contains(entry->location))
                    return;
                // For non-dead KV duplicates, verify the exact block still lives on Device.
                if (!u.dead_orphan && !is_state_entry && !is_on_device_unremoved(g, key)) return;
                if (addHostRemoval(static_cast<std::uint32_t>(g), entry->location, key, node->boundary_tokens)) {
                    if (check_fit()) fitted = true;
                }
            });
            if (fitted) return true;
        }
        if (host_plan_->Fits(host_demand_)) return true;

        // 2. Disk-backed clean Host blocks (evicting keeps Disk route intact!).
        if (store_.DiskPool() != nullptr) {
            while (host_clean_cursor_ < snapshot_->host_clean.size()) {
                const auto& cand = snapshot_->host_clean[host_clean_cursor_++];
                const CacheKey key{
                    .group_id = cand.group_id, .content_hash = cand.hash, .page_offset = cand.page_offset};
                if (host_kept_set_.contains(key) || !hasLiveDisk(key)) continue;
                const auto entry = store_.Groups()[cand.group_id].Index().Inspect(*store_.HostPool(), key);
                if (!entry || entry->pinned || isHostProtected(entry->location)) continue;
                if (addHostRemoval(cand.group_id, entry->location, key, cand.depth_tokens)) {
                    ++stats_.host_clean_copies_released;
                    if (check_fit()) return true;
                }
            }
            if (host_plan_->Fits(host_demand_)) return true;
        }

        if (!allow_loss) return false;

        // 3. Logical Host evictions in GDS Host score order.
        while (auto unit_opt = popNextHostUnit()) {
            const GdsRankedUnit unit = std::move(*unit_opt);
            if (dropped_ckpts_.contains(unit.hash)) continue;
            const auto* node = store_.Boundaries().Find(unit.hash);
            // A live Device or Host State pin forbids logically dropping a mixed-tier checkpoint.
            if (!node || isStateHeldOnHost(*node) || isStateHeldOnDevice(*node)) continue;

            // Economic check against incoming WB migration: do not evict a higher-value
            // ordinary Host checkpoint to preserve a cheaper incoming Device checkpoint.
            if (incoming_score.has_value() && unit.ordinary && *incoming_score < unit.score) {
                if (host_beat_incoming) *host_beat_incoming = true;
                (void)incoming_fresh;
                (void)incoming_hash;
                return false;
            }

            const std::size_t before_rem = host_removals_.size();
            const bool self_counted_in_lower =
                node->HasCheckpoint(BoundaryTree::kHost) || node->HasCheckpoint(BoundaryTree::kDisk);
            evictCheckpointExclusiveHostBlocks(*node, /*max_allowed_lower=*/self_counted_in_lower ? 1 : 0);
            if (host_removals_.size() == before_rem) continue;

            bool has_dev_state = true;
            for (std::size_t g = 0; g < store_.Groups().size(); ++g) {
                if (!store_.GroupIsState(g)) continue;
                const CacheKey key{.group_id = static_cast<std::uint32_t>(g), .content_hash = node->hash};
                if (!is_on_device_unremoved(g, key)) {
                    has_dev_state = false;
                    break;
                }
            }
            bool has_disk_state = store_.DiskPool() != nullptr;
            if (has_disk_state) {
                for (std::size_t g = 0; g < store_.Groups().size(); ++g) {
                    if (!store_.GroupIsState(g)) continue;
                    const CacheKey key{.group_id = static_cast<std::uint32_t>(g), .content_hash = node->hash};
                    if (!hasLiveDisk(key)) {
                        has_disk_state = false;
                        break;
                    }
                }
            }

            if (!has_dev_state && !has_disk_state) {
                markCheckpointDropped(*node);
                losses_.push_back(unit.hash);
                ++stats_.logical_evictions;
                if (unit.ordinary) {
                    ++stats_.evicted_units;
                    stats_.host_watermark = std::max(stats_.host_watermark, unit.score);
                } else {
                    ++stats_.demoted_units;
                }
            } else {
                if (self_counted_in_lower) {
                    dropped_lower_node_log_.push_back(node);
                    for (const auto* anc = node; anc != nullptr; anc = anc->parent) {
                        ++dropped_lower_subtree_delta_[anc];
                    }
                }
                if (unit.ordinary) {
                    ++stats_.evicted_units;
                    stats_.host_watermark = std::max(stats_.host_watermark, unit.score);
                }
            }
            if (unit.mixed_tier) ++stats_.mixed_tier_units;
            ObserveGdsScore(
                trace_, {unit.hash, CacheTier::kHost,
                         unit.ordinary ? GdsScoreObservation::Cause::kEviction : GdsScoreObservation::Cause::kDemotion,
                         unit.tokens, unit.fallback_tokens, unit.host_stamp, unit.size_blocks, unit.score,
                         stats_.host_watermark});

            maybePromoteParentOnHost(unit);

            if (check_fit()) return true;
        }
        return host_plan_->Fits(host_demand_);
    }

    void maybePromoteParentOnHost(const GdsRankedUnit& dropped_unit) {
        if (!snapshot_ || !dropped_unit.parent_hash || !store_.HostPool()) return;
        const ContentHash& phash = *dropped_unit.parent_hash;
        if (dropped_ckpts_.contains(phash)) return;
        const auto* pnode = store_.Boundaries().Find(phash);
        if (!pnode || liveLowerSubtreeCkpts(*pnode) > 1) return;
        const auto mit = snapshot_->ckpt_meta.find(phash);
        if (mit == snapshot_->ckpt_meta.end()) return;
        const auto& meta = mit->second;

        std::int64_t host_units = 0;
        for (const auto* p = pnode; p != nullptr && liveLowerSubtreeCkpts(*p) <= 1; p = p->parent) {
            CacheKey boundary{.content_hash = p->hash};
            store_.ForEachBoundaryKey(boundary, p->tail_tokens, [&](std::size_t g, const CacheKey& key) {
                if (store_.GroupIsState(g) && p != pnode) return;
                const auto entry = store_.Groups()[g].Index().Inspect(*store_.HostPool(), key);
                if (!entry || entry->pinned || isHostProtected(entry->location) ||
                    host_removed_locs_.contains(entry->location) || host_kept_set_.contains(key))
                    return;
                host_units += host_units_->Weight(static_cast<std::uint32_t>(g));
            });
        }
        if (host_units > 0) {
            const double sz = host_units_->Blocks(host_units);
            promoted_host_.push(GdsRankedUnit{
                .kind = GdsActionKind::kHostLogical,
                .hash = meta.hash,
                .parent_hash = meta.parent_hash,
                .ordinary = true,
                .fresh = meta.fresh,
                .device_ready = meta.device_ready,
                .mixed_tier = !meta.device_ready,
                .tokens = meta.tokens,
                .fallback_tokens = meta.fallback_tokens,
                .sequence = meta.sequence,
                .stamp = meta.stamp,
                .host_stamp = meta.host_stamp,
                .benefit = meta.benefit,
                .size_blocks = sz,
                .score = meta.host_stamp + meta.benefit / sz,
                .disk_read_cost = meta.disk_read_cost,
                .depth_tokens = pnode->boundary_tokens,
            });
        }
    }

    // Rare capacity fallback: lazily streams eligible Device candidates via CacheEvictionCandidates
    // (stopping the moment Fits() succeeds!), preserving held/protected invariants and accurately
    // accounting for every recovery route lost to capacity fallback.
    bool fitDeviceCapacityFallback() {
        std::pmr::monotonic_buffer_resource scratch;
        const CacheEvictionCandidates::LocationSet empty{&scratch};
        CacheEvictionCandidates candidates{store_.Groups(), store_.DevicePool(), CheckpointAging{}};
        const auto& prot = constraints_ ? constraints_->protected_locations : empty;
        const auto& reclaim = constraints_ ? constraints_->request_reclaim_locations : empty;
        const auto reclaim_cands = constraints_ ? std::span{constraints_->request_reclaim_candidates}
                                                : std::span<const CacheEvictionCandidates::Candidate>{};

        // Build a lightweight trial view ONLY on this rare fallback path to record broken routes.
        RecoveryIndex::View view{store_.RecoveryDependencies()};
        if (preview_) preview_->Apply(view);
        std::vector<RecoveryIndex::View::Change> init_changes;
        for (const auto& rec : dev_removals_) {
            if (rec.member.key) init_changes.push_back({*rec.member.key, CacheTier::kDevice, false});
        }
        for (const auto& rec : host_removals_) {
            if (rec.member.key) init_changes.push_back({*rec.member.key, CacheTier::kHost, false});
        }
        for (const auto& rec : host_copies_) {
            init_changes.push_back({rec.key, CacheTier::kHost, true});
        }
        if (!init_changes.empty()) view.Apply(init_changes);

        const auto points = store_.Checkpoints().RecoveryPoints();
        std::vector<bool> alive_before(points.size(), false);
        for (std::size_t i = 0; i < points.size(); ++i) {
            if (!dropped_ckpts_.contains(points[i].hash) && view.At(points[i].hash).Available()) {
                alive_before[i] = true;
            }
        }

        std::int64_t shortfall = dev_plan_.ParentShortfall(dev_demand_);
        std::size_t removals_at_check = dev_removals_.size();
        std::vector<RecoveryIndex::View::Change> fallback_changes;
        while (shortfall > 0) {
            auto cand = candidates.Next(reclaim_cands, prot, reclaim,
                                        [&](CacheBlockLocation loc) { return dev_removed_locs_.contains(loc); });
            if (!cand) break;
            const auto& index = store_.Groups()[cand->group_id].Index();
            const auto key = index.KeyOf(store_.DevicePool(), cand->location);
            std::int32_t depth = 0;
            if (key) {
                if (const auto* node = store_.Boundaries().Find(key->content_hash)) {
                    depth = node->boundary_tokens;
                }
            }
            if (addDeviceRemoval(cand->group_id, cand->location, key, depth)) {
                ++stats_.fallback_blocks;
                if (key) {
                    fallback_changes.push_back({*key, CacheTier::kDevice, false});
                }
                if (dev_removals_.size() - removals_at_check >= static_cast<std::size_t>(shortfall)) {
                    shortfall = dev_plan_.ParentShortfall(dev_demand_);
                    removals_at_check = dev_removals_.size();
                }
            }
        }
        if (!dev_plan_.Fits(dev_demand_)) return false;
        if (!fallback_changes.empty()) view.Apply(fallback_changes);

        for (std::size_t i = 0; i < points.size(); ++i) {
            if (!alive_before[i] || dropped_ckpts_.contains(points[i].hash)) continue;
            if (!view.At(points[i].hash).Available()) {
                if (const auto* node = store_.Boundaries().Find(points[i].hash)) {
                    markCheckpointDropped(*node);
                } else {
                    dropped_ckpts_.insert(points[i].hash);
                }
                losses_.push_back(points[i].hash);
                ++stats_.fallback_units;
                ObserveGdsScore(trace_,
                                {points[i].hash, CacheTier::kDevice, GdsScoreObservation::Cause::kCapacityFallback,
                                 points[i].tokens, 0, points[i].stamp, 0, 0, stats_.watermark});
            }
        }
        return true;
    }

    const CacheStore& store_;
    const AdmissionCandidateConstraints* const constraints_;
    const PublicationPreview* const preview_;
    const std::chrono::steady_clock::time_point started_{std::chrono::steady_clock::now()};

    std::shared_ptr<const GdsRankSnapshot> snapshot_;
    std::size_t dev_orphan_cursor_{0};
    std::size_t dev_ranked_cursor_{0};
    std::size_t host_orphan_cursor_{0};
    std::size_t host_clean_cursor_{0};
    std::size_t host_ranked_cursor_{0};
    std::priority_queue<GdsRankedUnit, std::vector<GdsRankedUnit>, RankedUnitGreater> promoted_dev_;
    std::priority_queue<GdsRankedUnit, std::vector<GdsRankedUnit>, RankedUnitGreater> promoted_host_;

    CacheEvictionPlan dev_plan_;
    std::optional<CacheEvictionPlan> host_plan_;
    std::vector<BlockPlacementDemand> dev_demand_;
    std::vector<BlockPlacementDemand> host_demand_;
    GdsCapacityUnits dev_units_;
    std::optional<GdsCapacityUnits> host_units_;

    std::vector<RemovalRecord> dev_removals_;
    LocSet dev_removed_locs_;
    std::vector<RemovalRecord> host_removals_;
    LocSet host_removed_locs_;
    KeySet host_removed_keys_;
    std::vector<CopyRecord> host_copies_;
    KeySet host_copy_set_;
    KeySet host_kept_set_;
    std::vector<CacheKey> host_kept_log_;

    std::unordered_set<ContentHash> dropped_ckpts_;
    std::vector<ContentHash> dropped_ckpt_log_;
    std::unordered_set<ContentHash> dev_released_ckpts_;
    std::unordered_map<const BoundaryTree::Node*, std::int32_t> dropped_subtree_delta_;
    std::unordered_map<const BoundaryTree::Node*, std::int32_t> dev_removed_count_by_node_;
    std::unordered_set<const BoundaryTree::Node*> dev_cleared_nodes_;
    std::unordered_map<const BoundaryTree::Node*, std::int32_t> dev_cleared_subtree_delta_;
    std::unordered_map<const BoundaryTree::Node*, std::int32_t> dropped_lower_subtree_delta_;
    std::vector<const BoundaryTree::Node*> dropped_lower_node_log_;

    std::vector<ContentHash> losses_;
    std::unordered_set<ContentHash> fresh_rejection_set_;
    std::vector<ContentHash> fresh_rejections_;
    GdsEvictionStats stats_;
    GdsTrace trace_;
};

}  // namespace

PlannedEviction TieredVictims(std::shared_ptr<const TieredGdsPlan> plan, std::pmr::memory_resource* resource) {
    PlannedEviction result;
    auto& set = result.victims.emplace_back(resource);
    set.exact_removal = true;
    for (const auto& member : plan->device_removals)
        set.members.push_back({member.group, member.location, false, member.request_reclaim});
    result.gds = std::make_unique<GdsEvictionCommit>();
    result.gds->tiered = std::move(plan);
    return result;
}

std::optional<PlannedEviction> PlanTieredDeviceEviction(const CacheStore& store,
                                                        const AdmissionCandidateConstraints& constraints,
                                                        std::span<const BlockPlacementDemand> demands,
                                                        std::pmr::memory_resource* resource) {
    ProfileSpan profile_span{"Gds::TieredPlanAttempt"};
    GdsAdmissionConsumer consumer{store, &constraints};
    if (!consumer.FitDevice(demands)) {
        return std::nullopt;
    }
    auto plan = consumer.Finish(store.HostPool() != nullptr);
    return TieredVictims(std::move(plan), resource);
}

// O(1) single-key compaction check: allows removing a Device key iff it is unpinned, unprotected,
// and either an orphan (no live checkpoint depends on it) or already backed by Host/Disk without
// breaking the Host-suffix rule.
std::optional<PlannedEviction> PlanTieredCompaction(const CacheStore& store,
                                                    const AdmissionCandidateConstraints& constraints,
                                                    const CacheKey& key, std::pmr::memory_resource* resource) {
    ProfileSpan profile_span{"Gds::TieredCompaction"};
    const auto entry = store.Groups()[key.group_id].Index().Inspect(store.DevicePool(), key);
    if (!entry || entry->pinned || constraints.protected_locations.contains(entry->location)) {
        return std::nullopt;
    }
    const auto* node = store.Boundaries().Find(key.content_hash);
    bool safe = false;
    if (node == nullptr || node->AnyTierCheckpointsInSubtree() == 0) {
        safe = true;
    } else if (store.GroupIsState(key.group_id)) {
        // State copy is safe to remove if every State group at `node` exists on Host/Promise/Disk.
        safe = (store.HostPool() != nullptr || store.DiskPool() != nullptr);
        if (safe) {
            for (std::size_t g = 0; g < store.Groups().size(); ++g) {
                if (!store.GroupIsState(g)) continue;
                const CacheKey sk{.group_id = static_cast<std::uint32_t>(g), .content_hash = key.content_hash};
                const bool on_host = store.HasReservedHostKey(sk) ||
                                     (store.HostPool() && store.Groups()[g].Index().Contains(*store.HostPool(), sk));
                const bool on_disk = store.DiskPool() && store.Groups()[g].Index().Contains(*store.DiskPool(), sk);
                if (!on_host && !on_disk) {
                    safe = false;
                    break;
                }
            }
        }
    } else {
        // KV copy is safe to remove if the exact key exists on Host/Promise/Disk AND the
        // recovery route remains intact (checked via lightweight trial view).
        const bool on_lower =
            store.HasReservedHostKey(key) ||
            (store.HostPool() && store.Groups()[key.group_id].Index().Contains(*store.HostPool(), key)) ||
            (store.DiskPool() && store.Groups()[key.group_id].Index().Contains(*store.DiskPool(), key));
        if (on_lower) {
            RecoveryIndex::View view{store.RecoveryDependencies()};
            safe = view.TryRemoveDeviceCopy(key);
        }
    }
    if (!safe) return std::nullopt;

    auto plan = std::make_shared<TieredGdsPlan>();
    plan->device_removals.push_back(TieredGdsPlan::Member{
        key.group_id, entry->location, key, constraints.request_reclaim_locations.contains(entry->location)});
    plan->stats.watermark = store.Checkpoints().Watermark();
    plan->stats.host_watermark = store.Checkpoints().HostWatermark();
    plan->stats.committed_plans = 1;
    plan->stats.device_copies_released = 1;
    return TieredVictims(std::move(plan), resource);
}

TieredHostAllocation PlanTieredHostAllocation(const CacheStore& store, std::span<const std::uint32_t> groups,
                                              std::span<const std::int32_t> buckets,
                                              std::span<const std::size_t> segment_ends, bool allow_logical_loss,
                                              bool prefix) {
    ProfileSpan profile_span{"Gds::HostPlanAttempt"};
    auto demand = EmptyBlockDemands(store);
    for (std::size_t i = 0; i < groups.size(); ++i) ++demand[groups[i]].blocks_by_bucket[buckets[i]];
    CacheEvictionPlan empty{*store.HostPool(), store.Groups()};
    if (empty.Fits(demand)) {
        auto plan = std::make_shared<TieredGdsPlan>();
        plan->stats.watermark = store.Checkpoints().Watermark();
        plan->stats.host_watermark = store.Checkpoints().HostWatermark();
        return {std::move(plan), std::vector<bool>(groups.size(), true), segment_ends.size()};
    }

    auto run_attempt = [&](bool sync_first) -> TieredHostAllocation {
        if (sync_first) {
            if (auto* ranker = store.GdsRanker()) ranker->SyncAndSnapshot();
        }
        GdsAdmissionConsumer consumer{store, nullptr};
        std::vector<bool> accepted(groups.size(), false);
        std::set<std::pair<std::uint32_t, std::int32_t>> failed_rows;
        std::size_t first = 0;
        std::size_t count = 0;
        for (auto end : segment_ends) {
            _assert(end >= first && end <= groups.size(), "Host segments cover rows in order");
            const auto row = end - first == 1 ? std::optional{std::pair{groups[first], buckets[first]}} : std::nullopt;
            const bool rejected = row && failed_rows.contains(*row);
            if (!rejected && consumer.AddHostRows(groups.subspan(first, end - first),
                                                  buckets.subspan(first, end - first), allow_logical_loss)) {
                std::fill(accepted.begin() + static_cast<std::ptrdiff_t>(first),
                          accepted.begin() + static_cast<std::ptrdiff_t>(end), true);
                ++count;
                failed_rows.clear();
            } else {
                if (prefix) break;
                if (row && !rejected) failed_rows.insert(*row);
            }
            first = end;
        }
        if (!allow_logical_loss) {
            consumer.CountHostCopyRejections(static_cast<std::uint64_t>(std::ranges::count(accepted, false)));
        }
        return {consumer.Finish(true), std::move(accepted), count};
    };

    auto result = run_attempt(false);
    // If any segment failed and pending events exist (e.g. retraction right after publishCompletedPrefix),
    // sync once and re-run the whole plan cleanly so preview and commit see the exact same snapshot.
    if (result.accepted_segments < segment_ends.size()) {
        if (auto* ranker = store.GdsRanker(); ranker && ranker->HasPendingEvents()) {
            result = run_attempt(true);
        }
    }
    return result;
}

void VisitGdsHostCleaningCandidates(const CacheStore& store, const std::function<bool(HostCleaningCandidate)>& visit) {
    ProfileSpan profile_span{"Gds::CleaningAttempt"};
    auto* ranker = store.GdsRanker();
    if (!ranker || !store.HostPool() || !store.DiskPool()) return;
    const auto snapshot = ranker->CurrentSnapshot();
    if (!snapshot) return;

    for (const auto& ranked : snapshot->cleaning_ranked) {
        if (!store.Checkpoints().Contains(ranked.hash)) continue;
        const auto* node = store.Boundaries().Find(ranked.hash);
        if (!node) continue;
        // Materialize Host & Disk route keys ONLY for the candidate being yielded.
        const auto& route = store.RecoveryDependencies().At(ranked.hash);
        if (!route.Available() || route.host_paths.empty()) continue;

        HostCleaningCandidate candidate{ranked.hash, ranked.score, ranked.sequence, {}, {}};
        // Walk from `node` up to root collecting Host keys and Disk dependencies along its prefix.
        std::vector<const BoundaryTree::Node*> chain;
        for (const auto* p = node; p != nullptr; p = p->parent) chain.push_back(p);
        for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
            const auto* p = *it;
            CacheKey boundary{.content_hash = p->hash};
            store.ForEachBoundaryKey(boundary, p->tail_tokens, [&](std::size_t g, const CacheKey& key) {
                if (store.GroupIsState(g) && p != node) return;
                if (store.Groups()[g].Index().Contains(*store.HostPool(), key)) {
                    candidate.keys.push_back(key);
                } else if (store.Groups()[g].Index().Contains(*store.DiskPool(), key)) {
                    candidate.disk_dependencies.push_back(key);
                }
            });
        }
        if (candidate.keys.empty()) continue;
        if (!visit(std::move(candidate))) break;
    }
}

}  // namespace tokenspeed
