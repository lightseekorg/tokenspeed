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
//    - A Disk KV page is a true Disk orphan ONLY when AnyTierCheckpointsInSubtree() == 0
//      (no Device, Host, OR Disk checkpoint depends on it) and it is unpinned.
//    - A kDiskUnbacked checkpoint is eligible ONLY when AnyTierCheckpointsInSubtree() <= 1
//      (a true leaf across ALL tiers), preventing block-level eviction from breaking shared
//      Disk ancestors and cascading subtree invalidation.
// 2. Replica-aware two-stage priority:
//    - kDiskMemBacked (complete State still live on Device or Host; evicting Disk copy causes
//      zero checkpoint loss) is always ordered strictly before kDiskUnbacked (Disk-only).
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
        if (!hasCompleteDiskState(node)) return;
        const GdsCapacityUnits disk_units{*store_.DiskPool(), store_.Groups().size()};
        if (auto entry = buildEntry(node, disk_units, /*planned_dropped=*/nullptr)) {
            pushEntry(std::move(*entry));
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
    // using O(|orphans|) true Disk orphans -> kDiskMemBacked (Host-dominance fast path + exact
    // ResolveBoundaryRecovery verification) -> kDiskUnbacked (all-tier leaf).
    // Speculative planning never mutates persistent `heap_` or `versions_`; a RAII borrow guard
    // restores all popped persistent entries on every exit path, and actual commits update
    // `heap_` / `versions_` via BoundaryTree callbacks.
    void PlanPrefix(const BlockPool& pool, std::span<const std::uint32_t> group_ids,
                    std::span<const std::int32_t> buckets, std::size_t first_miss,
                    const VictimAvoidPredicate& avoid_victim, std::vector<VictimMember>& out_victims,
                    std::vector<std::size_t>& accepted_rows, bool& skipped_any) {
        if (!store_.UsesGds() || store_.NumStateGroups() == 0 || !store_.EvictionConfig().prefill_cost) {
            return;
        }
        if (first_miss >= group_ids.size()) return;

        // RAII borrow guard: guarantees persistent `heap_` never loses valid candidates across
        // avoid_victim declines, row rollbacks, or Minimize() restorations.
        std::vector<Entry> borrowed;
        struct BorrowGuard {
            std::priority_queue<Entry, std::vector<Entry>, EntryGreater>& heap;
            const std::unordered_map<ContentHash, std::uint64_t>& versions;
            std::vector<Entry>& borrowed;
            ~BorrowGuard() {
                for (auto& e : borrowed) {
                    const auto it = versions.find(e.hash);
                    if (it != versions.end() && it->second == e.version) {
                        heap.push(std::move(e));
                    }
                }
            }
        } borrow_guard{heap_, versions_, borrowed};

        const GdsCapacityUnits disk_units{pool, store_.Groups().size()};
        CacheEvictionPlan plan{pool, store_.Groups()};
        std::vector<BlockPlacementDemand> demands(store_.Groups().size());
        for (std::size_t g = 0; g < store_.Groups().size(); ++g) {
            demands[g].blocks_by_bucket.assign(static_cast<std::size_t>(store_.Groups()[g].Allocator().ShardCount()),
                                               0);
        }

        struct VictimGroup {
            std::vector<VictimMember> members;
        };
        std::unordered_set<CacheBlockLocation, CacheBlockLocationHash> removed_locs;
        RecoveryOverlay disk_overlay;
        std::vector<CacheKey> removed_disk_log;
        std::vector<VictimGroup> planned_groups;
        std::unordered_set<ContentHash> dropped_ckpts;
        std::vector<ContentHash> dropped_ckpt_log;
        std::unordered_map<const BoundaryTree::Node*, std::int32_t> dropped_subtree_delta;
        std::unordered_set<ContentHash> popped_this_call;
        std::vector<ContentHash> popped_log;
        std::priority_queue<Entry, std::vector<Entry>, EntryGreater> local_promoted;
        std::vector<const BoundaryTree::Node*> partial_mem_backed_nodes;

        auto live_any_subtree = [&](const BoundaryTree::Node& n) -> std::int32_t {
            const auto it = dropped_subtree_delta.find(&n);
            const std::int32_t d = (it == dropped_subtree_delta.end()) ? 0 : it->second;
            return std::max<std::int32_t>(0, n.AnyTierCheckpointsInSubtree() - d);
        };

        auto mark_planned_drop = [&](const BoundaryTree::Node& n) {
            if (!dropped_ckpts.insert(n.hash).second) return;
            dropped_ckpt_log.push_back(n.hash);
            for (const auto* anc = &n; anc != nullptr; anc = anc->parent) {
                ++dropped_subtree_delta[anc];
            }
        };

        auto try_add_victim_to = [&](VictimGroup& dst, std::uint32_t gid, CacheBlockLocation loc,
                                     const CacheKey& key) -> bool {
            if (removed_locs.contains(loc)) return false;
            if (avoid_victim && avoid_victim(gid, loc)) {
                skipped_any = true;
                return false;
            }
            removed_locs.insert(loc);
            if (disk_overlay.removed_disk.insert(key).second) {
                removed_disk_log.push_back(key);
            }
            plan.Remove(gid, loc);
            dst.members.push_back(VictimMember{gid, loc});
            return true;
        };

        auto try_add_victim = [&](std::uint32_t gid, CacheBlockLocation loc, const CacheKey& key) -> bool {
            VictimGroup single;
            if (!try_add_victim_to(single, gid, loc, key)) return false;
            planned_groups.push_back(std::move(single));
            return true;
        };

        struct UndoMark {
            std::size_t groups_size{0};
            std::size_t removed_disk_size{0};
            std::size_t dropped_log_size{0};
            std::size_t popped_log_size{0};
            std::size_t partial_mem_size{0};
            std::priority_queue<Entry, std::vector<Entry>, EntryGreater> local_promoted_copy;
        };
        auto save_undo = [&]() -> UndoMark {
            return UndoMark{planned_groups.size(), removed_disk_log.size(),         dropped_ckpt_log.size(),
                            popped_log.size(),     partial_mem_backed_nodes.size(), local_promoted};
        };
        auto rollback_to = [&](const UndoMark& mark) {
            while (planned_groups.size() > mark.groups_size) {
                const auto& g = planned_groups.back();
                for (auto it = g.members.rbegin(); it != g.members.rend(); ++it) {
                    plan.Restore(it->group_id, it->location);
                    removed_locs.erase(it->location);
                }
                planned_groups.pop_back();
            }
            while (removed_disk_log.size() > mark.removed_disk_size) {
                disk_overlay.removed_disk.erase(removed_disk_log.back());
                removed_disk_log.pop_back();
            }
            while (dropped_ckpt_log.size() > mark.dropped_log_size) {
                const auto& h = dropped_ckpt_log.back();
                dropped_ckpts.erase(h);
                if (const auto* n = store_.Boundaries().Find(h)) {
                    for (const auto* anc = n; anc != nullptr; anc = anc->parent) {
                        --dropped_subtree_delta[anc];
                    }
                }
                dropped_ckpt_log.pop_back();
            }
            while (popped_log.size() > mark.popped_log_size) {
                popped_this_call.erase(popped_log.back());
                popped_log.pop_back();
            }
            partial_mem_backed_nodes.resize(mark.partial_mem_size);
            local_promoted = mark.local_promoted_copy;
        };

        auto promote_parent_local = [&](const BoundaryTree::Node& leaf_node) {
            const auto rp = store_.Checkpoints().FindRecoveryPoint(leaf_node.hash);
            if (!rp || !rp->parent) return;
            if (dropped_ckpts.contains(*rp->parent)) return;
            const auto* pnode = store_.Boundaries().Find(*rp->parent);
            if (!pnode || !hasCompleteDiskState(*pnode)) return;
            if (auto pe = buildEntry(*pnode, disk_units, &dropped_subtree_delta)) {
                popped_this_call.erase(pe->hash);
                local_promoted.push(std::move(*pe));
            }
        };

        using PlannedDiskBlock = std::pair<VictimMember, CacheKey>;

        auto is_blocked_victim = [&](std::uint32_t g, const auto& entry) -> bool {
            if (entry.pinned) return true;
            if (avoid_victim && avoid_victim(g, entry.location)) {
                skipped_any = true;
                return true;
            }
            return false;
        };

        auto collect_disk_state = [&](const BoundaryTree::Node& node, bool abort_on_blocked,
                                      std::vector<PlannedDiskBlock>& out, bool& state_remains) -> bool {
            out.clear();
            for (std::size_t g = 0; g < store_.Groups().size(); ++g) {
                if (!store_.GroupIsState(g)) continue;
                const CacheKey skey{.group_id = static_cast<std::uint32_t>(g), .content_hash = node.hash};
                const auto entry = store_.Groups()[g].Index().Inspect(pool, skey);
                if (!entry || removed_locs.contains(entry->location)) continue;
                const auto gid = static_cast<std::uint32_t>(g);
                if (is_blocked_victim(gid, *entry)) {
                    state_remains = true;
                    if (abort_on_blocked) return false;
                    continue;
                }
                out.emplace_back(VictimMember{gid, entry->location}, skey);
            }
            return true;
        };

        auto collect_disk_kv_page = [&](const BoundaryTree::Node& p, std::vector<PlannedDiskBlock>& out,
                                        auto&& extra_check) -> bool {
            out.clear();
            bool page_safe = true;
            CacheKey boundary{.content_hash = p.hash};
            store_.ForEachBoundaryKey(boundary, p.tail_tokens, [&](std::size_t g, const CacheKey& key) {
                if (store_.GroupIsState(g) || !page_safe) return;
                const auto entry = store_.Groups()[g].Index().Inspect(pool, key);
                if (!entry || removed_locs.contains(entry->location)) return;
                const auto gid = static_cast<std::uint32_t>(g);
                if (!extra_check(g, key) || is_blocked_victim(gid, *entry)) {
                    page_safe = false;
                    return;
                }
                out.emplace_back(VictimMember{gid, entry->location}, key);
            });
            return page_safe;
        };

        // Stage 1: O(|orphans|) true Disk orphans from BoundaryTree's intrusive disk-orphan list
        // (AnyTierCheckpointsInSubtree() == 0 && OnDisk()). Zero full-table scans when no orphans exist!
        bool orphans_exhausted = false;
        auto consume_disk_orphans = [&]() -> bool {
            if (orphans_exhausted) return false;
            bool removed_any = false;
            for (const BoundaryTree::Node* node = store_.Boundaries().FirstDiskOrphan(); node != nullptr;
                 node = node->next_disk_orphan) {
                if (live_any_subtree(*node) > 0) continue;
                CacheKey boundary{.content_hash = node->hash};
                store_.ForEachBoundaryKey(boundary, node->tail_tokens, [&](std::size_t g, const CacheKey& key) {
                    if (plan.Fits(demands)) return;
                    const auto entry = store_.Groups()[g].Index().Inspect(pool, key);
                    if (!entry || entry->pinned || removed_locs.contains(entry->location)) return;
                    if (try_add_victim(static_cast<std::uint32_t>(g), entry->location, key)) {
                        removed_any = true;
                    }
                });
                if (plan.Fits(demands)) return true;
            }
            orphans_exhausted = true;
            return removed_any;
        };

        // Exact subtree route verification for Disk KV pages that lack a Host copy (Device-only
        // does not dominate Disk unless [0, page] forms a valid Device prefix).
        auto page_disk_removal_preserves_routes = [&](const BoundaryTree::Node& page_node,
                                                      const std::vector<PlannedDiskBlock>& page_victims) -> bool {
            std::vector<CacheKey> inserted;
            inserted.reserve(page_victims.size());
            for (const auto& [vm, k] : page_victims) {
                (void)vm;
                if (disk_overlay.removed_disk.insert(k).second) inserted.push_back(k);
            }
            bool all_preserved = true;
            std::vector<const BoundaryTree::Node*> stack{&page_node};
            while (!stack.empty() && all_preserved) {
                const BoundaryTree::Node* cur = stack.back();
                stack.pop_back();
                if (store_.Checkpoints().Contains(cur->hash) && !dropped_ckpts.contains(cur->hash)) {
                    const auto after = ResolveBoundaryRecovery(store_, *cur, &disk_overlay);
                    if (!after.Available()) {
                        for (const auto& k : inserted) disk_overlay.removed_disk.erase(k);
                        const auto before = ResolveBoundaryRecovery(store_, *cur, &disk_overlay);
                        for (const auto& k : inserted) disk_overlay.removed_disk.insert(k);
                        if (before.Available()) {
                            all_preserved = false;
                            break;
                        }
                    }
                }
                for (const BoundaryTree::Node* ch = cur->first_child; ch != nullptr; ch = ch->next_sibling) {
                    if (live_any_subtree(*ch) > 0) stack.push_back(ch);
                }
            }
            for (const auto& k : inserted) disk_overlay.removed_disk.erase(k);
            return all_preserved;
        };

        // Helper: drain remaining lossless Disk KV pages of a kDiskMemBacked checkpoint whose Disk
        // State was already removed, stopping as soon as `plan.Fits(demands)`.
        // Tier Dominance Lemma: Host/Promise strictly dominates Disk (O(1) safe); Device-only
        // requires exact ResolveBoundaryRecovery verification; Disk-only is rejected in O(1).
        auto drain_mem_backed_kv = [&](const BoundaryTree::Node& node) -> bool {
            std::vector<PlannedDiskBlock> page_victims;
            for (const auto* p = &node; p != nullptr; p = p->parent) {
                if (p != &node && p->HasCheckpoint(BoundaryTree::kDisk)) break;
                bool needs_exact_check = false;
                const bool page_safe = collect_disk_kv_page(*p, page_victims, [&](std::size_t g, const CacheKey& key) {
                    if (keyOnHost(g, key)) return true;
                    if (!keyOnDevice(g, key)) return false;  // Disk-only: cannot drop in lossless mode.
                    needs_exact_check = true;
                    return true;
                });
                if (!page_safe) break;
                if (needs_exact_check && !page_victims.empty() &&
                    !page_disk_removal_preserves_routes(*p, page_victims)) {
                    break;
                }
                for (const auto& [vm, key] : page_victims) try_add_victim(vm.group_id, vm.location, key);
                if (plan.Fits(demands)) return true;
            }
            return plan.Fits(demands);
        };

        auto peek_persistent = [&]() -> const Entry* {
            while (!heap_.empty()) {
                const Entry& top = heap_.top();
                const auto vit = versions_.find(top.hash);
                if (vit == versions_.end() || vit->second != top.version) {
                    heap_.pop();  // genuinely dead/superseded entry
                    continue;
                }
                if (popped_this_call.contains(top.hash) || dropped_ckpts.contains(top.hash)) {
                    borrowed.push_back(heap_.top());
                    heap_.pop();
                    continue;
                }
                return &heap_.top();
            }
            return nullptr;
        };

        auto peek_local = [&]() -> const Entry* {
            while (!local_promoted.empty()) {
                const Entry& top = local_promoted.top();
                if (popped_this_call.contains(top.hash) || dropped_ckpts.contains(top.hash)) {
                    local_promoted.pop();
                    continue;
                }
                return &local_promoted.top();
            }
            return nullptr;
        };

        auto pop_next_candidate = [&]() -> std::optional<Entry> {
            const Entry* hp = peek_persistent();
            const Entry* lp = peek_local();
            if (hp == nullptr && lp == nullptr) return std::nullopt;
            Entry chosen;
            const EntryGreater greater;
            if (lp != nullptr && (hp == nullptr || greater(*hp, *lp))) {
                chosen = *lp;
                local_promoted.pop();
            } else {
                chosen = *hp;
                borrowed.push_back(chosen);
                heap_.pop();
            }
            if (popped_this_call.insert(chosen.hash).second) {
                popped_log.push_back(chosen.hash);
            }
            return chosen;
        };

        // Stage 2 helper: pop lowest-score eligible GDS Disk leaf (kDiskMemBacked strictly before
        // kDiskUnbacked) until `plan.Fits(demands)`.
        auto fit_current_demands = [&]() -> bool {
            if (plan.Fits(demands)) return true;
            if (!orphans_exhausted) {
                consume_disk_orphans();
                if (plan.Fits(demands)) return true;
            }
            for (const auto* pnode : partial_mem_backed_nodes) {
                if (drain_mem_backed_kv(*pnode)) return true;
            }

            while (!plan.Fits(demands)) {
                auto top_opt = pop_next_candidate();
                if (!top_opt) break;
                const Entry top = std::move(*top_opt);

                const auto* node = store_.Boundaries().Find(top.hash);
                if (node == nullptr || !hasCompleteDiskState(*node)) {
                    continue;
                }

                // Lazy freshness check against live residency + speculative dropped deltas.
                auto live = buildEntry(*node, disk_units, &dropped_subtree_delta);
                if (!live) {
                    continue;
                }
                if (live->is_unbacked != top.is_unbacked || live->ordinary != top.ordinary ||
                    live->score > top.score + 1e-12) {
                    popped_this_call.erase(top.hash);
                    local_promoted.push(std::move(*live));
                    continue;
                }

                if (!live->is_unbacked) {
                    // --- kDiskMemBacked: lossless offload of Disk copy (State first, then safe KV) ---
                    bool disk_state_remains = false;
                    std::vector<PlannedDiskBlock> state_victims;
                    collect_disk_state(*node, /*abort_on_blocked=*/false, state_victims, disk_state_remains);
                    for (const auto& [vm, skey] : state_victims) try_add_victim(vm.group_id, vm.location, skey);
                    if (plan.Fits(demands)) {
                        if (!disk_state_remains) {
                            partial_mem_backed_nodes.push_back(node);
                            promote_parent_local(*node);
                        }
                        return true;
                    }
                    if (!disk_state_remains) {
                        partial_mem_backed_nodes.push_back(node);
                        drain_mem_backed_kv(*node);
                        promote_parent_local(*node);
                    }
                } else {
                    // --- kDiskUnbacked: true all-tier leaf logical Disk eviction ---
                    if (live_any_subtree(*node) > 1) continue;
                    std::vector<PlannedDiskBlock> state_victims;
                    bool state_blocked = false;
                    if (!collect_disk_state(*node, /*abort_on_blocked=*/true, state_victims, state_blocked) ||
                        state_victims.empty()) {
                        continue;
                    }

                    // Evict Disk State + exclusive Disk KV segment as one atomic group so Minimize()
                    // never restores a State block while leaving its required KV page evicted.
                    VictimGroup atomic_leaf;
                    for (const auto& [vm, skey] : state_victims) {
                        try_add_victim_to(atomic_leaf, vm.group_id, vm.location, skey);
                    }
                    std::vector<PlannedDiskBlock> page_victims;
                    for (const auto* p = node; p != nullptr && live_any_subtree(*p) <= 1; p = p->parent) {
                        if (p != node && p->HasCheckpoint(BoundaryTree::kDisk)) break;
                        if (!collect_disk_kv_page(*p, page_victims,
                                                  [](std::size_t, const CacheKey&) { return true; })) {
                            break;
                        }
                        for (const auto& [vm, key] : page_victims) {
                            try_add_victim_to(atomic_leaf, vm.group_id, vm.location, key);
                        }
                    }
                    if (!atomic_leaf.members.empty()) {
                        planned_groups.push_back(std::move(atomic_leaf));
                    }
                    mark_planned_drop(*node);
                    promote_parent_local(*node);
                }
            }
            return plan.Fits(demands);
        };

        for (std::size_t row = first_miss; row < group_ids.size(); ++row) {
            const UndoMark mark = save_undo();
            auto& bucket_blocks = demands[group_ids[row]].blocks_by_bucket[buckets[row]];
            ++bucket_blocks;
            if (fit_current_demands()) {
                accepted_rows.push_back(row);
            } else {
                --bucket_blocks;
                rollback_to(mark);
                break;
            }
        }

        if (!accepted_rows.empty()) {
            // Minimize redundant trailing victim groups while preserving atomic kDiskUnbacked segments.
            planned_groups = plan.Minimize(std::move(planned_groups), demands);
            for (const auto& s : planned_groups) {
                for (const auto& vm : s.members) out_victims.push_back(vm);
            }
        }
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
        const std::unordered_map<const BoundaryTree::Node*, std::int32_t>* planned_dropped) const {
        const BlockPool* disk_pool = store_.DiskPool();
        if (disk_pool == nullptr) return std::nullopt;
        const auto rp = store_.Checkpoints().FindRecoveryPoint(node.hash);
        if (!rp) return std::nullopt;

        auto live_any = [&](const BoundaryTree::Node& n) -> std::int32_t {
            if (planned_dropped == nullptr) return n.AnyTierCheckpointsInSubtree();
            const auto it = planned_dropped->find(&n);
            const std::int32_t d = (it == planned_dropped->end()) ? 0 : it->second;
            return std::max<std::int32_t>(0, n.AnyTierCheckpointsInSubtree() - d);
        };

        const bool mem_backed = hasCompleteMemState(node);
        const bool is_unbacked = !mem_backed;
        if (is_unbacked && live_any(node) > 1) {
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

        for (const auto* p = &node; p != nullptr && live_any(*p) <= 1; p = p->parent) {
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
