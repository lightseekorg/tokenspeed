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
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <queue>
#include <span>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "cache/coordinator/cache_store.h"
#include "cache/coordinator/eviction_plan.h"
#include "cache/coordinator/gds_capacity_units.h"
#include "cache/coordinator/gds_rank_types.h"
#include "cache/coordinator/recovery_route.h"
#include "cache/core/block_placement_demand.h"
#include "cache/core/cache_types.h"

namespace tokenspeed {

// Event-driven O(log C_disk) lazy min-heap for full-Disk GDS eviction.
//
// Design invariants:
// 1. All-tier dependency protection:
//    - A Disk KV page is a true Disk orphan ONLY when !HasAnyCkptInSubtree()
//      (no Device, Host, OR Disk checkpoint depends on it) and it is unpinned.
//    - A kDiskUnbacked checkpoint is eligible ONLY when ChildrenWithAnyCkpt() == 0
//      (a true leaf across ALL tiers), preventing block-level eviction from breaking shared
//      Disk ancestors and cascading subtree invalidation.
// 2. Replica-aware two-stage priority:
//    - kDiskMemBacked (complete State still live on Device or Host; evicting Disk copy causes
//      zero checkpoint loss; Host-backed Disk KV is O(1) lossless via Host Dominance) is always
//      ordered strictly before kDiskUnbacked (Disk-only).
// 3. Deterministic TP8 ordering:
//    - Min-heap key: (is_unbacked, ordinary, score, sequence, ContentHashLess).
// 4. Bounded heap growth:
//    - Lazy staleness versions compact automatically whenever heap size > 2 * live_leaves.
class GdsDiskEvictionIndex {
public:
    struct VictimMember {
        std::uint32_t group_id{0};
        CacheBlockLocation location{};
    };
    using VictimAvoidPredicate = std::function<bool(std::uint32_t group_id, CacheBlockLocation location)>;

    explicit GdsDiskEvictionIndex(const CacheStore& store) : store_{store} {}

    void Clear() {
        heap_ = {};
        versions_.clear();
        next_version_ = 0;
    }

    // Called in O(log C_disk) whenever a Disk State checkpoint is published or becomes eligible.
    void ObserveDiskCheckpoint(const BoundaryTree::Node& node) {
        if (!store_.UsesGds() || store_.DiskPool() == nullptr || store_.NumStateGroups() == 0 ||
            !store_.EvictionConfig().prefill_cost) {
            return;
        }
        if (!hasCompleteDiskState(node)) {
            OnDiskStateRemoved(node.hash);
            return;
        }
        const GdsCapacityUnits disk_units{*store_.DiskPool(), store_.Groups().size()};
        if (auto entry = buildEntry(node, disk_units, /*dropped_ckpts=*/nullptr,
                                    /*dropped_children_delta=*/nullptr)) {
            pushEntry(std::move(*entry));
        } else {
            OnDiskStateRemoved(node.hash);
        }
    }

    // Called when a node loses its last Disk State entry so stale versions are purged.
    void OnDiskStateRemoved(const ContentHash& hash) {
        if (versions_.erase(hash) > 0) {
            compactHeapIfNeeded();
        }
    }

    std::size_t HeapSize() const noexcept { return heap_.size(); }
    std::size_t TrackedLeaves() const noexcept { return versions_.size(); }

    // Plans Disk victims for the longest satisfiable prefix of [first_miss, group_ids.size())
    // using O(|orphans|) true Disk orphans -> kDiskMemBacked (State + O(1) lossless KV) ->
    // kDiskUnbacked (all-tier leaf). Never commits speculative planning mutations against
    // persistent state; only lazily purges entries whose live state has become ineligible
    // (re-added automatically when BoundaryTree re-notifies).
    void PlanPrefix(const BlockPool& pool, std::span<const std::uint32_t> group_ids,
                    std::span<const std::int32_t> buckets, std::size_t first_miss,
                    const VictimAvoidPredicate& avoid_victim, std::vector<VictimMember>& out_victims,
                    std::vector<std::size_t>& accepted_rows, bool& skipped_any) {
        if (!store_.UsesGds() || store_.NumStateGroups() == 0 || !store_.EvictionConfig().prefill_cost ||
            first_miss >= group_ids.size()) {
            return;
        }
        PrefixPlanner planner{*this, pool, avoid_victim, skipped_any};
        planner.Run(group_ids, buckets, first_miss, out_victims, accepted_rows);
    }

private:
    struct Entry {
        bool is_unbacked{true};  // false = kDiskMemBacked (evicted first), true = kDiskUnbacked
        bool ordinary{true};     // false = demoted (evicted first)
        double score{0.0};
        std::uint64_t sequence{0};
        ContentHash hash{};
        std::uint64_t version{0};
    };

    struct EntryGreater {
        bool operator()(const Entry& a, const Entry& b) const noexcept {
            const auto ta = std::tuple{a.is_unbacked, a.ordinary, a.score, a.sequence};
            const auto tb = std::tuple{b.is_unbacked, b.ordinary, b.score, b.sequence};
            if (ta != tb) return ta > tb;
            return ContentHashLess(b.hash, a.hash);
        }
    };

    // Speculative per-call session for PlanPrefix().
    // Borrows popped entries from `owner_.heap_` and restores live ones on destruction so
    // failed rows, avoid_victim declines, and Minimize() never lose persistent candidates.
    class PrefixPlanner {
    public:
        PrefixPlanner(GdsDiskEvictionIndex& owner, const BlockPool& pool, const VictimAvoidPredicate& avoid_victim,
                      bool& skipped_any)
            : owner_{owner},
              pool_{pool},
              avoid_victim_{avoid_victim},
              skipped_any_{skipped_any},
              disk_units_{pool, owner.store_.Groups().size()},
              plan_{pool, owner.store_.Groups()},
              demands_(owner.store_.Groups().size()),
              orphan_cursor_{owner.store_.Boundaries().FirstDiskOrphan()} {
            for (std::size_t g = 0; g < owner_.store_.Groups().size(); ++g) {
                demands_[g].blocks_by_bucket.assign(
                    static_cast<std::size_t>(owner_.store_.Groups()[g].Allocator().ShardCount()), 0);
            }
        }

        ~PrefixPlanner() {
            for (auto& e : borrowed_) {
                const auto it = owner_.versions_.find(e.hash);
                if (it != owner_.versions_.end() && it->second == e.version) {
                    owner_.heap_.push(std::move(e));
                }
            }
            owner_.compactHeapIfNeeded();
        }

        void Run(std::span<const std::uint32_t> group_ids, std::span<const std::int32_t> buckets,
                 std::size_t first_miss, std::vector<VictimMember>& out_victims,
                 std::vector<std::size_t>& accepted_rows) {
            for (std::size_t row = first_miss; row < group_ids.size(); ++row) {
                const std::size_t saved_groups = planned_groups_.size();
                auto& bucket_blocks = demands_[group_ids[row]].blocks_by_bucket[buckets[row]];
                ++bucket_blocks;
                if (fitCurrentDemands()) {
                    accepted_rows.push_back(row);
                } else {
                    --bucket_blocks;
                    // On failure we break immediately; only `plan_` and `planned_groups_` are
                    // read afterwards (by Minimize), so restoring those suffices.
                    while (planned_groups_.size() > saved_groups) {
                        const auto& g = planned_groups_.back();
                        for (auto it = g.members.rbegin(); it != g.members.rend(); ++it) {
                            plan_.Restore(it->victim.group_id, it->victim.location);
                        }
                        planned_groups_.pop_back();
                    }
                    break;
                }
            }

            if (!accepted_rows.empty()) {
                // Minimize redundant trailing victim groups while preserving atomic kDiskUnbacked
                // segments and every restored checkpoint's recovery route (parent-child checkpoints
                // and sibling leaves sharing a forkless prefix): if a later kept group evicted
                // Disk pages on this checkpoint's boundary path, only restore it when Device/Host
                // still keeps the route recoverable under the retained Disk removals.
                std::size_t remaining_unbacked = 0;
                for (const auto& g : planned_groups_) {
                    if (!g.members.empty() && g.dropped_unbacked_node != nullptr) ++remaining_unbacked;
                }
                std::unordered_set<const BoundaryTree::Node*> kept_evicted_nodes;
                RecoveryOverlay kept_disk_overlay;
                std::uint32_t kept_overlay_gen = 1;
                auto record_kept_evictions = [&](const VictimGroup& g) {
                    if (remaining_unbacked == 0) return;
                    bool affects_other_paths = (g.dropped_unbacked_node == nullptr);
                    if (g.dropped_unbacked_node != nullptr) {
                        if (kept_evicted_nodes.insert(g.dropped_unbacked_node).second &&
                            g.dropped_unbacked_node->first_child != nullptr) {
                            affects_other_paths = true;
                        }
                    }
                    for (const auto* kv_node : g.evicted_kv_nodes) {
                        if (kept_evicted_nodes.insert(kv_node).second && kv_node->first_child != nullptr) {
                            affects_other_paths = true;
                        }
                    }
                    for (const auto& m : g.members) {
                        kept_disk_overlay.removed_disk.insert(m.key);
                    }
                    if (affects_other_paths) {
                        ++kept_overlay_gen;
                    }
                };
                for (auto it = planned_groups_.rbegin(); it != planned_groups_.rend(); ++it) {
                    if (it->members.empty()) continue;
                    if (it->dropped_unbacked_node != nullptr && remaining_unbacked > 0) --remaining_unbacked;

                    for (const auto& m : it->members) plan_.Restore(m.victim.group_id, m.victim.location);
                    bool keep_restored = plan_.Fits(demands_);
                    if (keep_restored && it->dropped_unbacked_node != nullptr &&
                        pathHitsKeptEvictedNode(it->dropped_unbacked_node, kept_evicted_nodes, kept_overlay_gen)) {
                        keep_restored = canRestoreUnderRetainedDiskRemovals(*it->dropped_unbacked_node,
                                                                            kept_disk_overlay, kept_overlay_gen);
                    }
                    if (!keep_restored) {
                        for (const auto& m : it->members) plan_.Remove(m.victim.group_id, m.victim.location);
                        record_kept_evictions(*it);
                    } else {
                        it->members.clear();
                    }
                }
                for (const auto& s : planned_groups_) {
                    for (const auto& pm : s.members) out_victims.push_back(pm.victim);
                }
            }
        }

    private:
        struct PlannedMember {
            VictimMember victim;
            CacheKey key;
        };

        struct VictimGroup {
            std::vector<PlannedMember> members;
            const BoundaryTree::Node* dropped_unbacked_node{nullptr};
            std::vector<const BoundaryTree::Node*> evicted_kv_nodes;
        };

        struct MinimizeNodeMemo {
            std::uint8_t dev_state{0};  // 0 = unknown, 1 = false, 2 = contiguous Device prefix [0, node]
            std::uint8_t mem_state{0};  // 0 = unknown, 1 = false, 2 = Dev prefix + (Host|Promise) suffix
            bool route_failed{false};   // monotonic: once full-attention prefix [0, node] fails, it never recovers
            bool hit_kept{false};       // monotonic: once ancestor path intersects kept_evicted_nodes, it stays true
            std::uint32_t pass_gen{0};  // overlay generation where full-attention prefix [0, node] passed
            std::uint32_t miss_gen{0};  // overlay generation where ancestor path missed kept_evicted_nodes
        };

        static const BoundaryTree::Node* fullPageParent(const BoundaryTree::Node* n) noexcept {
            const BoundaryTree::Node* p = n->parent;
            while (p != nullptr && p->tail_tokens != 0) p = p->parent;
            return p;
        }

        bool hasSlidingWindowGroups() {
            if (!has_sliding_window_groups_.has_value()) {
                bool any_swa = false;
                for (std::size_t g : owner_.store_.MatchOrder()) {
                    if (!owner_.store_.GroupIsState(g) && !owner_.store_.Groups()[g].Matcher().IsPrefixClosed()) {
                        any_swa = true;
                        break;
                    }
                }
                has_sliding_window_groups_ = any_swa;
            }
            return *has_sliding_window_groups_;
        }

        bool pageAllRoutingBlocksOnDevice(const BoundaryTree::Node& n) const {
            for (std::size_t g : owner_.store_.RoutingHistoryGroups()) {
                const std::int32_t per_page = owner_.store_.BlocksPerBoundary(static_cast<std::int32_t>(g));
                for (std::int32_t off = 0; off < per_page; ++off) {
                    const CacheKey key{
                        .group_id = static_cast<std::uint32_t>(g), .content_hash = n.hash, .page_offset = off};
                    if (!owner_.keyOnDevice(g, key)) return false;
                }
            }
            return true;
        }

        bool pageAllRoutingBlocksOnHost(const BoundaryTree::Node& n) const {
            for (std::size_t g : owner_.store_.RoutingHistoryGroups()) {
                const std::int32_t per_page = owner_.store_.BlocksPerBoundary(static_cast<std::int32_t>(g));
                for (std::int32_t off = 0; off < per_page; ++off) {
                    const CacheKey key{
                        .group_id = static_cast<std::uint32_t>(g), .content_hash = n.hash, .page_offset = off};
                    if (!owner_.keyOnHost(g, key)) return false;
                }
            }
            return true;
        }

        bool pageAllRoutingBlocksOnLower(const BoundaryTree::Node& n, const RecoveryOverlay& kept_disk_overlay) const {
            for (std::size_t g : owner_.store_.RoutingHistoryGroups()) {
                const std::int32_t per_page = owner_.store_.BlocksPerBoundary(static_cast<std::int32_t>(g));
                for (std::int32_t off = 0; off < per_page; ++off) {
                    const CacheKey key{
                        .group_id = static_cast<std::uint32_t>(g), .content_hash = n.hash, .page_offset = off};
                    const bool ok =
                        owner_.keyOnHost(g, key) || (!kept_disk_overlay.removed_disk.contains(key) &&
                                                     owner_.store_.Groups()[g].Index().Contains(pool_, key));
                    if (!ok) return false;
                }
            }
            return true;
        }

        bool pathHitsKeptEvictedNode(const BoundaryTree::Node* start,
                                     const std::unordered_set<const BoundaryTree::Node*>& kept_evicted_nodes,
                                     std::uint32_t gen) {
            if (kept_evicted_nodes.empty() || start == nullptr) return false;
            memo_chain_.clear();
            const BoundaryTree::Node* cur = start;
            bool hit = false;
            while (cur != nullptr) {
                if (const auto it = minimize_memo_.find(cur); it != minimize_memo_.end()) {
                    if (it->second.hit_kept) {
                        hit = true;
                        break;
                    }
                    if (it->second.miss_gen == gen) {
                        hit = false;
                        break;
                    }
                }
                memo_chain_.push_back(cur);
                if (kept_evicted_nodes.contains(cur)) {
                    hit = true;
                    break;
                }
                cur = cur->parent;
            }
            for (const BoundaryTree::Node* visited : memo_chain_) {
                auto& m = minimize_memo_[visited];
                if (hit) {
                    m.hit_kept = true;
                } else {
                    m.miss_gen = gen;
                }
            }
            return hit;
        }

        // Validates whether restoring `target` leaves it with a valid recovery route under
        // `kept_disk_overlay` in O(S + D) across sibling checks by memoizing contiguous
        // Device / Memory prefix coverage per boundary; falls back to ResolveBoundaryRecovery
        // when sliding-window or sub-page tail constraints can shift the Device split.
        bool canRestoreUnderRetainedDiskRemovals(const BoundaryTree::Node& target,
                                                 const RecoveryOverlay& kept_disk_overlay, std::uint32_t gen) {
            const std::int32_t page = owner_.store_.PrefixGranularity();
            if (hasSlidingWindowGroups() || target.tail_tokens != 0 || target.boundary_tokens <= 0 ||
                (target.boundary_tokens % page) != 0) {
                return ResolveBoundaryRecovery(owner_.store_, target, &kept_disk_overlay).Available();
            }

            for (std::size_t g : owner_.store_.MatchOrder()) {
                if (!owner_.store_.GroupIsState(g)) continue;
                const CacheKey skey{.group_id = static_cast<std::uint32_t>(g), .content_hash = target.hash};
                const bool state_ok = owner_.keyOnDevice(g, skey) || owner_.keyOnHost(g, skey) ||
                                      (!kept_disk_overlay.removed_disk.contains(skey) &&
                                       owner_.store_.Groups()[g].Index().Contains(pool_, skey));
                if (!state_ok) return false;
            }

            memo_chain_.clear();
            const BoundaryTree::Node* cur = &target;
            while (cur != nullptr) {
                if (const auto it = minimize_memo_.find(cur); it != minimize_memo_.end()) {
                    const MinimizeNodeMemo& cm = it->second;
                    if (cm.route_failed) {
                        for (const BoundaryTree::Node* desc : memo_chain_) {
                            auto& dm = minimize_memo_[desc];
                            dm.dev_state = 1;
                            dm.mem_state = 1;
                            dm.route_failed = true;
                        }
                        return false;
                    }
                    if (cm.dev_state == 2 || cm.mem_state == 2 || cm.pass_gen == gen) break;
                }
                memo_chain_.push_back(cur);
                cur = fullPageParent(cur);
            }

            for (auto it = memo_chain_.rbegin(); it != memo_chain_.rend(); ++it) {
                const BoundaryTree::Node* n = *it;
                const BoundaryTree::Node* p = fullPageParent(n);
                auto& nm = minimize_memo_[n];
                const bool struct_ok = (n->boundary_tokens == page)
                                           ? (p == nullptr)
                                           : (p != nullptr && p->boundary_tokens == n->boundary_tokens - page);
                if (!struct_ok) {
                    nm.dev_state = 1;
                    nm.mem_state = 1;
                    nm.route_failed = true;
                    for (auto rem = it + 1; rem != memo_chain_.rend(); ++rem) {
                        auto& rm = minimize_memo_[*rem];
                        rm.dev_state = 1;
                        rm.mem_state = 1;
                        rm.route_failed = true;
                    }
                    return false;
                }

                const bool parent_dev_ok = (p == nullptr) || (minimize_memo_[p].dev_state == 2);
                const bool parent_mem_ok = (p == nullptr) || (minimize_memo_[p].mem_state == 2);
                if (nm.dev_state == 0) {
                    nm.dev_state = (parent_dev_ok && pageAllRoutingBlocksOnDevice(*n)) ? 2 : 1;
                }
                if (nm.mem_state == 0) {
                    if (nm.dev_state == 2) {
                        nm.mem_state = 2;
                    } else {
                        nm.mem_state = (parent_mem_ok && pageAllRoutingBlocksOnHost(*n)) ? 2 : 1;
                    }
                }
                if (nm.mem_state == 2 || pageAllRoutingBlocksOnLower(*n, kept_disk_overlay)) {
                    nm.pass_gen = gen;
                } else {
                    nm.route_failed = true;
                    for (auto rem = it + 1; rem != memo_chain_.rend(); ++rem) {
                        auto& rm = minimize_memo_[*rem];
                        rm.dev_state = 1;
                        rm.mem_state = 1;
                        rm.route_failed = true;
                    }
                    return false;
                }
            }
            return true;
        }

        bool hasLiveAnySelf(const BoundaryTree::Node& n) const noexcept {
            return n.HasAnyCheckpoint() && !dropped_ckpts_.contains(n.hash);
        }

        auto anyShadow() const noexcept {
            return subtree_or::MakeShadowView(
                &dropped_any_children_delta_, [this](const BoundaryTree::Node& n) { return hasLiveAnySelf(n); },
                [](const BoundaryTree::Node& n) { return n.ChildrenWithAnyCkpt(); });
        }

        auto anyShadowMut() noexcept {
            return subtree_or::MakeShadowOverlay(
                dropped_any_children_delta_, [this](const BoundaryTree::Node& n) { return hasLiveAnySelf(n); },
                [](const BoundaryTree::Node& n) { return n.ChildrenWithAnyCkpt(); });
        }

        bool hasLiveAnyInSubtree(const BoundaryTree::Node& n) const noexcept {
            return subtree_or::HasInSubtree(anyShadow(), &n);
        }

        bool isAnyLeaf(const BoundaryTree::Node& n) const noexcept { return subtree_or::IsLeaf(anyShadow(), &n); }

        bool canWalkAnyParent(const BoundaryTree::Node& parent, const BoundaryTree::Node& prev_child) const noexcept {
            return subtree_or::CanWalkExclusiveParent(anyShadow(), &parent, &prev_child);
        }

        void markPlannedDrop(const BoundaryTree::Node& n) {
            const bool old_has = hasLiveAnyInSubtree(n);
            if (!dropped_ckpts_.insert(n.hash).second) return;
            auto s = anyShadowMut();
            subtree_or::PropagateFlip(s, &n, old_has);
        }

        void promoteParentLocal(const BoundaryTree::Node& leaf_node) {
            const auto rp = owner_.store_.Checkpoints().FindRecoveryPoint(leaf_node.hash);
            if (!rp || !rp->parent || dropped_ckpts_.contains(*rp->parent)) return;
            const auto* pnode = owner_.store_.Boundaries().Find(*rp->parent);
            if (!pnode || !owner_.hasCompleteDiskState(*pnode)) return;
            if (auto pe = owner_.buildEntry(*pnode, disk_units_, &dropped_ckpts_, &dropped_any_children_delta_)) {
                popped_this_call_.erase(pe->hash);
                local_promoted_.push(std::move(*pe));
            }
        }

        bool isBlocked(std::uint32_t gid, const auto& entry) {
            if (entry.pinned) return true;
            if (avoid_victim_ && avoid_victim_(gid, entry.location)) {
                skipped_any_ = true;
                return true;
            }
            return false;
        }

        bool tryAddVictimTo(VictimGroup& dst, std::uint32_t gid, CacheBlockLocation loc, const CacheKey& key) {
            if (removed_locs_.contains(loc)) return false;
            if (avoid_victim_ && avoid_victim_(gid, loc)) {
                skipped_any_ = true;
                return false;
            }
            removed_locs_.insert(loc);
            plan_.Remove(gid, loc);
            dst.members.push_back(PlannedMember{VictimMember{gid, loc}, key});
            return true;
        }

        void tryAddVictim(std::uint32_t gid, CacheBlockLocation loc, const CacheKey& key) {
            VictimGroup single;
            if (tryAddVictimTo(single, gid, loc, key)) {
                planned_groups_.push_back(std::move(single));
            }
        }

        bool collectDiskState(const BoundaryTree::Node& node, bool abort_on_blocked, std::vector<PlannedMember>& out,
                              bool& state_remains) {
            out.clear();
            for (std::size_t g = 0; g < owner_.store_.Groups().size(); ++g) {
                if (!owner_.store_.GroupIsState(g)) continue;
                const CacheKey skey{.group_id = static_cast<std::uint32_t>(g), .content_hash = node.hash};
                const auto entry = owner_.store_.Groups()[g].Index().Inspect(pool_, skey);
                if (!entry || removed_locs_.contains(entry->location)) continue;
                const auto gid = static_cast<std::uint32_t>(g);
                if (isBlocked(gid, *entry)) {
                    state_remains = true;
                    if (abort_on_blocked) return false;
                    continue;
                }
                out.push_back(PlannedMember{VictimMember{gid, entry->location}, skey});
            }
            return true;
        }

        template <typename ExtraCheck>
        bool collectDiskKvPage(const BoundaryTree::Node& p, std::vector<PlannedMember>& out, ExtraCheck&& extra_check) {
            out.clear();
            bool page_safe = true;
            CacheKey boundary{.content_hash = p.hash};
            owner_.store_.ForEachBoundaryKey(boundary, p.tail_tokens, [&](std::size_t g, const CacheKey& key) {
                if (owner_.store_.GroupIsState(g) || !page_safe) return;
                const auto entry = owner_.store_.Groups()[g].Index().Inspect(pool_, key);
                if (!entry || removed_locs_.contains(entry->location)) return;
                const auto gid = static_cast<std::uint32_t>(g);
                if (!extra_check(g, key) || isBlocked(gid, *entry)) {
                    page_safe = false;
                    return;
                }
                out.push_back(PlannedMember{VictimMember{gid, entry->location}, key});
            });
            return page_safe;
        }

        // Stage 1: O(|orphans|) true Disk orphans from BoundaryTree's intrusive orphan list.
        void consumeDiskOrphans() {
            while (orphan_cursor_ != nullptr && !plan_.Fits(demands_)) {
                const BoundaryTree::Node* node = orphan_cursor_;
                if (!hasLiveAnyInSubtree(*node)) {
                    CacheKey boundary{.content_hash = node->hash};
                    owner_.store_.ForEachBoundaryKey(
                        boundary, node->tail_tokens, [&](std::size_t g, const CacheKey& key) {
                            if (plan_.Fits(demands_)) return;
                            const auto entry = owner_.store_.Groups()[g].Index().Inspect(pool_, key);
                            if (!entry || entry->pinned || removed_locs_.contains(entry->location)) return;
                            tryAddVictim(static_cast<std::uint32_t>(g), entry->location, key);
                        });
                    if (plan_.Fits(demands_)) return;
                }
                orphan_cursor_ = node->next_disk_orphan;
            }
        }

        // Drains remaining lossless Disk KV pages of the currently active kDiskMemBacked
        // checkpoint, stopping as soon as `plan_.Fits(demands_)`.
        // Safe in O(1) when:
        // - Host/Promise holds a copy for an exclusive page, OR
        // - Exclusive to this checkpoint (`liveAnySubtree(*p) <= 1`), on Device, and the
        //   checkpoint itself is 100% Device-ready (needs no Disk blocks at all).
        void drainActiveMemBackedKv() {
            std::vector<PlannedMember> page_victims;
            while (active_kv_cursor_ != nullptr && !plan_.Fits(demands_)) {
                const BoundaryTree::Node* p = active_kv_cursor_;
                if (p != active_kv_root_ && p->HasCheckpoint(BoundaryTree::kDisk)) {
                    active_kv_cursor_ = nullptr;
                    active_kv_prev_ = nullptr;
                    break;
                }
                const bool exclusive =
                    (active_kv_prev_ == nullptr) ? isAnyLeaf(*p) : canWalkAnyParent(*p, *active_kv_prev_);
                if (!exclusive) {
                    active_kv_cursor_ = nullptr;
                    active_kv_prev_ = nullptr;
                    break;
                }
                const bool page_safe = collectDiskKvPage(*p, page_victims, [&](std::size_t g, const CacheKey& key) {
                    if (owner_.keyOnHost(g, key)) return true;
                    if (!owner_.keyOnDevice(g, key)) return false;
                    if (!active_kv_device_ready_.has_value()) {
                        active_kv_device_ready_ = ResolveBoundaryRecovery(owner_.store_, *active_kv_root_).ready;
                    }
                    return *active_kv_device_ready_;
                });
                if (!page_safe) {
                    active_kv_cursor_ = nullptr;
                    active_kv_prev_ = nullptr;
                    break;
                }
                for (const auto& pm : page_victims) {
                    tryAddVictim(pm.victim.group_id, pm.victim.location, pm.key);
                }
                active_kv_prev_ = p;
                active_kv_cursor_ = p->parent;
            }
        }

        const Entry* peekPersistent() {
            while (!owner_.heap_.empty()) {
                const Entry& top = owner_.heap_.top();
                const auto vit = owner_.versions_.find(top.hash);
                if (vit == owner_.versions_.end() || vit->second != top.version) {
                    owner_.heap_.pop();  // genuinely dead/superseded entry
                    continue;
                }
                if (popped_this_call_.contains(top.hash) || dropped_ckpts_.contains(top.hash)) {
                    borrowed_.push_back(owner_.heap_.top());
                    owner_.heap_.pop();
                    continue;
                }
                return &owner_.heap_.top();
            }
            return nullptr;
        }

        const Entry* peekLocal() {
            while (!local_promoted_.empty()) {
                const Entry& top = local_promoted_.top();
                if (popped_this_call_.contains(top.hash) || dropped_ckpts_.contains(top.hash)) {
                    local_promoted_.pop();
                    continue;
                }
                return &local_promoted_.top();
            }
            return nullptr;
        }

        std::optional<Entry> popNextCandidate() {
            const Entry* hp = peekPersistent();
            const Entry* lp = peekLocal();
            if (hp == nullptr && lp == nullptr) return std::nullopt;
            Entry chosen;
            if (lp != nullptr && (hp == nullptr || EntryGreater{}(*hp, *lp))) {
                chosen = *lp;
                local_promoted_.pop();
            } else {
                chosen = *hp;
                borrowed_.push_back(chosen);
                owner_.heap_.pop();
            }
            popped_this_call_.insert(chosen.hash);
            return chosen;
        }

        // Stage 2a: lossless offload of kDiskMemBacked (Disk State first, then Host-backed Disk KV).
        void evictMemBacked(const BoundaryTree::Node& node) {
            bool disk_state_remains = false;
            std::vector<PlannedMember> state_victims;
            collectDiskState(node, /*abort_on_blocked=*/false, state_victims, disk_state_remains);
            for (const auto& pm : state_victims) {
                tryAddVictim(pm.victim.group_id, pm.victim.location, pm.key);
            }
            if (!disk_state_remains) {
                active_kv_root_ = &node;
                active_kv_cursor_ = &node;
                active_kv_prev_ = nullptr;
                active_kv_device_ready_.reset();
                drainActiveMemBackedKv();
            }
        }

        // Stage 2b: atomic eviction of a true all-tier leaf kDiskUnbacked checkpoint
        // (Disk State + exclusive Disk KV segment in one VictimGroup so Minimize() never splits them).
        void evictUnbackedLeaf(const BoundaryTree::Node& node) {
            if (!isAnyLeaf(node)) return;
            std::vector<PlannedMember> state_victims;
            bool state_blocked = false;
            if (!collectDiskState(node, /*abort_on_blocked=*/true, state_victims, state_blocked) ||
                state_victims.empty()) {
                return;
            }

            VictimGroup atomic_leaf;
            atomic_leaf.dropped_unbacked_node = &node;
            for (const auto& pm : state_victims) {
                tryAddVictimTo(atomic_leaf, pm.victim.group_id, pm.victim.location, pm.key);
            }
            std::vector<PlannedMember> page_victims;
            const BoundaryTree::Node* prev = nullptr;
            for (const auto* p = &node; p != nullptr; prev = p, p = p->parent) {
                if (prev != nullptr && !canWalkAnyParent(*p, *prev)) break;
                if (p != &node && p->HasCheckpoint(BoundaryTree::kDisk)) break;
                if (!collectDiskKvPage(*p, page_victims, [](std::size_t, const CacheKey&) { return true; })) {
                    break;
                }
                bool added_page_kv = false;
                for (const auto& pm : page_victims) {
                    if (tryAddVictimTo(atomic_leaf, pm.victim.group_id, pm.victim.location, pm.key)) {
                        added_page_kv = true;
                    }
                }
                if (added_page_kv) {
                    atomic_leaf.evicted_kv_nodes.push_back(p);
                }
            }
            if (!atomic_leaf.members.empty()) {
                planned_groups_.push_back(std::move(atomic_leaf));
            }
            markPlannedDrop(node);
            promoteParentLocal(node);
        }

        bool fitCurrentDemands() {
            consumeDiskOrphans();
            drainActiveMemBackedKv();

            while (!plan_.Fits(demands_)) {
                auto top_opt = popNextCandidate();
                if (!top_opt) break;
                const Entry top = std::move(*top_opt);

                const auto* node = owner_.store_.Boundaries().Find(top.hash);
                if (node == nullptr || !owner_.hasCompleteDiskState(*node)) {
                    owner_.versions_.erase(top.hash);
                    continue;
                }

                // Lazy freshness check against live residency + speculative dropped deltas.
                auto live = owner_.buildEntry(*node, disk_units_, &dropped_ckpts_, &dropped_any_children_delta_);
                if (!live) {
                    // Permanently ineligible (e.g., became an interior Disk-only node):
                    // drop from versions_ so ~PrefixPlanner() does not re-push it; BoundaryTree
                    // re-notifies once descendants leave or memory residency returns.
                    owner_.versions_.erase(top.hash);
                    continue;
                }
                if (live->is_unbacked != top.is_unbacked || live->ordinary != top.ordinary ||
                    live->score > top.score + 1e-12) {
                    popped_this_call_.erase(top.hash);
                    local_promoted_.push(std::move(*live));
                    continue;
                }

                if (!live->is_unbacked) {
                    evictMemBacked(*node);
                } else {
                    evictUnbackedLeaf(*node);
                }
            }
            return plan_.Fits(demands_);
        }

        GdsDiskEvictionIndex& owner_;
        const BlockPool& pool_;
        const VictimAvoidPredicate& avoid_victim_;
        bool& skipped_any_;
        GdsCapacityUnits disk_units_;
        CacheEvictionPlan plan_;
        std::vector<BlockPlacementDemand> demands_;

        std::vector<Entry> borrowed_;
        std::vector<VictimGroup> planned_groups_;
        std::unordered_set<CacheBlockLocation, CacheBlockLocationHash> removed_locs_;
        std::unordered_set<ContentHash> dropped_ckpts_;
        std::unordered_map<const BoundaryTree::Node*, std::int32_t> dropped_any_children_delta_;
        std::unordered_set<ContentHash> popped_this_call_;
        std::priority_queue<Entry, std::vector<Entry>, EntryGreater> local_promoted_;

        const BoundaryTree::Node* orphan_cursor_{nullptr};
        const BoundaryTree::Node* active_kv_root_{nullptr};
        const BoundaryTree::Node* active_kv_cursor_{nullptr};
        const BoundaryTree::Node* active_kv_prev_{nullptr};
        std::optional<bool> active_kv_device_ready_;
        std::optional<bool> has_sliding_window_groups_;
        std::unordered_map<const BoundaryTree::Node*, MinimizeNodeMemo> minimize_memo_;
        std::vector<const BoundaryTree::Node*> memo_chain_;
    };

    bool hasCompleteDiskState(const BoundaryTree::Node& node) const {
        if (!store_.DiskPool()) return false;
        for (std::size_t g = 0; g < store_.Groups().size(); ++g) {
            if (!store_.GroupIsState(g)) continue;
            const CacheKey skey{.group_id = static_cast<std::uint32_t>(g), .content_hash = node.hash};
            if (!store_.Groups()[g].Index().Contains(*store_.DiskPool(), skey)) return false;
        }
        return true;
    }

    bool hasCompleteMemState(const BoundaryTree::Node& node) const {
        for (std::size_t g = 0; g < store_.Groups().size(); ++g) {
            if (!store_.GroupIsState(g)) continue;
            const CacheKey skey{.group_id = static_cast<std::uint32_t>(g), .content_hash = node.hash};
            const bool on_dev = store_.Groups()[g].Index().Contains(store_.DevicePool(), skey);
            const bool on_host =
                store_.HasReservedHostKey(skey) ||
                (store_.HostPool() != nullptr && store_.Groups()[g].Index().Contains(*store_.HostPool(), skey));
            if (!on_dev && !on_host) return false;
        }
        return true;
    }

    bool keyOnHost(std::size_t g, const CacheKey& key) const {
        if (store_.HasReservedHostKey(key)) return true;
        return store_.HostPool() != nullptr && store_.Groups()[g].Index().Contains(*store_.HostPool(), key);
    }

    bool keyOnDevice(std::size_t g, const CacheKey& key) const {
        return store_.Groups()[g].Index().Contains(store_.DevicePool(), key);
    }

    std::optional<Entry> buildEntry(
        const BoundaryTree::Node& node, const GdsCapacityUnits& disk_units,
        const std::unordered_set<ContentHash>* dropped_ckpts,
        const std::unordered_map<const BoundaryTree::Node*, std::int32_t>* dropped_children_delta) const {
        const BlockPool* disk_pool = store_.DiskPool();
        if (disk_pool == nullptr) return std::nullopt;
        const auto rp = store_.Checkpoints().FindRecoveryPoint(node.hash);
        if (!rp) return std::nullopt;

        const auto any_shadow = subtree_or::MakeShadowView(
            dropped_children_delta,
            [dropped_ckpts](const BoundaryTree::Node& n) {
                return n.HasAnyCheckpoint() && (dropped_ckpts == nullptr || !dropped_ckpts->contains(n.hash));
            },
            [](const BoundaryTree::Node& n) { return n.ChildrenWithAnyCkpt(); });

        const bool is_unbacked = !hasCompleteMemState(node);
        const bool is_any_leaf = subtree_or::IsLeaf(any_shadow, &node);
        if (is_unbacked && !is_any_leaf) {
            return std::nullopt;
        }

        std::int64_t total_units = 0;
        std::int32_t total_blocks = 0;
        std::int32_t demoted_blocks = 0;

        for (std::size_t g = 0; g < store_.Groups().size(); ++g) {
            if (!store_.GroupIsState(g)) continue;
            const CacheKey skey{.group_id = static_cast<std::uint32_t>(g), .content_hash = node.hash};
            const auto entry = store_.Groups()[g].Index().Inspect(*disk_pool, skey);
            if (!entry) return std::nullopt;
            total_units += disk_units.Weight(static_cast<std::uint32_t>(g));
            ++total_blocks;
            if (entry->metadata.demoted || (entry->metadata.session && entry->metadata.session->demoted)) {
                ++demoted_blocks;
            }
        }

        if (is_any_leaf) {
            const BoundaryTree::Node* prev = nullptr;
            for (const auto* p = &node; p != nullptr; prev = p, p = p->parent) {
                if (prev != nullptr && !subtree_or::CanWalkExclusiveParent(any_shadow, p, prev)) break;
                if (p != &node && p->HasCheckpoint(BoundaryTree::kDisk)) break;
                CacheKey boundary{.content_hash = p->hash};
                store_.ForEachBoundaryKey(boundary, p->tail_tokens, [&](std::size_t g, const CacheKey& key) {
                    if (store_.GroupIsState(g)) return;
                    const auto entry = store_.Groups()[g].Index().Inspect(*disk_pool, key);
                    if (!entry) return;
                    total_units += disk_units.Weight(static_cast<std::uint32_t>(g));
                    ++total_blocks;
                    if (entry->metadata.demoted || (entry->metadata.session && entry->metadata.session->demoted)) {
                        ++demoted_blocks;
                    }
                });
            }
        }
        if (total_units <= 0) return std::nullopt;

        std::int32_t parent_tokens = 0;
        if (rp->parent) {
            if (const auto prp = store_.Checkpoints().FindRecoveryPoint(*rp->parent)) {
                parent_tokens = prp->tokens;
            }
        }
        const double benefit = store_.EvictionConfig().prefill_cost->Between(static_cast<double>(parent_tokens),
                                                                             static_cast<double>(rp->tokens));
        const double size_blocks = disk_units.Blocks(total_units);
        const bool ordinary = (total_blocks == 0) || (demoted_blocks < total_blocks);
        return Entry{
            .is_unbacked = is_unbacked,
            .ordinary = ordinary,
            .score = rp->host_stamp + benefit / size_blocks,
            .sequence = rp->sequence,
            .hash = node.hash,
            .version = 0,
        };
    }

    void pushEntry(Entry entry) {
        entry.version = ++next_version_;
        versions_[entry.hash] = entry.version;
        heap_.push(std::move(entry));
        compactHeapIfNeeded();
    }

    void compactHeapIfNeeded() {
        const std::size_t live = std::max<std::size_t>(64, versions_.size());
        if (heap_.size() <= 2 * live) return;
        std::vector<Entry> kept;
        kept.reserve(versions_.size());
        while (!heap_.empty()) {
            Entry e = heap_.top();
            heap_.pop();
            const auto it = versions_.find(e.hash);
            if (it != versions_.end() && it->second == e.version) {
                kept.push_back(std::move(e));
            }
        }
        heap_ = std::priority_queue<Entry, std::vector<Entry>, EntryGreater>{EntryGreater{}, std::move(kept)};
    }

    const CacheStore& store_;
    std::priority_queue<Entry, std::vector<Entry>, EntryGreater> heap_;
    std::unordered_map<ContentHash, std::uint64_t> versions_;
    std::uint64_t next_version_{0};
};

}  // namespace tokenspeed
