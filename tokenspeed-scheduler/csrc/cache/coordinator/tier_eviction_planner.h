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

// TierEvictionPlanner: block-by-block placement on a lower tier (the Host's
// AcquireHostBlocks, the Disk's AcquireDiskBlocks). Free capacity first; then
// the tier's entries in eviction order (access epoch, an aged checkpoint at
// its retention rank, then boundary tier and position) are tried against a
// shadow of the pool until the demand fits, a State checkpoint taking its
// unpinned State siblings at the same boundary along, and Minimize restores
// every victim the demand can do without, newest first. Planning changes
// nothing; the caller evicts the victims and allocates.
// With Disk, Host placement first reclaims dead entries and usable Device
// duplicates, then safe Disk-clean copies, before ordinary dirty candidates.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <memory_resource>
#include <optional>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

#include "cache/cache_group.h"
#include "cache/coordinator/admission_history.h"
#include "cache/coordinator/cache_store.h"
#include "cache/coordinator/clean_host_copies.h"
#include "cache/coordinator/eviction_candidates.h"
#include "cache/coordinator/eviction_plan.h"
#include "cache/coordinator/flat_hash_map.h"
#include "cache/coordinator/parent_fit_eviction.h"
#include "cache/core/block_placement_demand.h"
#include "cache/core/cache_types.h"
#include "cache/prefix/boundary_tree.h"

namespace tokenspeed {

class TierEvictionPlanner {
public:
    struct Member {
        std::uint32_t group_id;
        CacheBlockLocation location;
    };
    struct VictimSet {
        std::vector<Member> members;
    };
    struct Stats {
        // Prefix-index enumerations, including groups that can donate capacity.
        std::size_t group_scans{0};
        // Unpinned entries visited while collecting replacement candidates.
        std::size_t block_candidates{0};
        // Distinct parents whose occupancy was simulated during replacement.
        std::size_t parent_candidates{0};
    };
    struct ShadowNodeCounts {
        std::int32_t entries{0};
        std::int32_t non_closed{0};
        std::int32_t state{0};
        std::int32_t children{0};
    };

    // `pool` is `tier`'s pool; `tier` selects the checkpoint retention ranks.
    TierEvictionPlanner(const CacheStore& store, const AdmissionHistory& history, const BlockPool& pool, CacheTier tier)
        : store_{store},
          groups_{store.Groups()},
          pool_{pool},
          plan_{pool, store.Groups()},
          tier_{tier},
          host_slru_{tier == CacheTier::kHost && store.UsesSlru()},
          enforce_host_prefix_closure_{host_slru_ && store.HasPrefixClosedGroups()},
          aging_{history.CheckpointAgingFor(tier)},
          candidates_{host_slru_ ? CacheEvictionCandidates::ForHostLeaves(store.Groups(), pool, aging_)
                                 : CacheEvictionCandidates{store.Groups(), pool, aging_}} {}
    virtual ~TierEvictionPlanner() = default;
    TierEvictionPlanner(const TierEvictionPlanner&) = delete;
    TierEvictionPlanner& operator=(const TierEvictionPlanner&) = delete;

    bool Fits(std::span<const BlockPlacementDemand> block_demands) const { return plan_.Fits(block_demands); }

    // Counts an entry as gone in the shadow (a victim a caller chose).
    void Seed(std::uint32_t group_id, CacheBlockLocation location) {
        takeLocation(group_id, location, /*record_undo=*/false);
        if (enforce_host_prefix_closure_) {
            seeded_locations_.emplace_back(group_id, location);
            if (copy_cursor_) {
                copy_cursor_->NotifyTaken(group_id, location);
            }
        }
    }

    using VictimSkipPredicate = std::function<bool(std::uint32_t group_id, CacheBlockLocation location)>;

    // Single-shot whole-demand placement. Uses the parent-fit fast path when no
    // prior Seed/copy victims exist on the planner; falls back to Fit() when
    // ineligible. Must not be followed by another Fit call on the same planner.
    bool FitWhole(std::span<const BlockPlacementDemand> block_demands) {
        _assert(!used_parent_fit_, "FitWhole cannot follow a parent-fit selection on the same planner");
        _assert(!rolled_back_, "FitWhole cannot follow RollbackVictimsTo on the same planner");
        if (plan_.Fits(block_demands)) {
            return true;
        }
        if (taken_.empty() && victims_.empty() && !hasNextCopy()) {
            ParentFitOutcome outcome = planParentFit(block_demands);
            if (outcome.status == ParentFitStatus::kFit) {
                used_parent_fit_ = true;
                parent_fit_group_scans_ = outcome.eviction.group_scans;
                parent_fit_block_candidates_ = outcome.eviction.block_candidates;
                victims_.reserve(outcome.eviction.entries.size());
                for (const ParentFitEviction::Entry& entry : outcome.eviction.entries) {
                    VictimSet set;
                    set.members.reserve(entry.num_members);
                    for (std::size_t i = 0; i < entry.num_members; ++i) {
                        const auto& [group_id, location] = outcome.eviction.members[entry.first_member + i];
                        takeLocation(group_id, location, /*record_undo=*/false);
                        set.members.push_back({group_id, location});
                    }
                    victims_.push_back(std::move(set));
                }
                _assert(plan_.Fits(block_demands), "parent-fit selection must satisfy the demand");
                return true;
            }
            if (outcome.status == ParentFitStatus::kImpossible) {
                return false;
            }
        }
        return Fit(block_demands);
    }

    // Takes victims until the demand fits; false when the tier cannot fund it.
    bool Fit(std::span<const BlockPlacementDemand> block_demands, const VictimSkipPredicate& skip_victim = {}) {
        _assert(!used_parent_fit_, "incremental Fit cannot follow a parent-fit FitWhole");
        _assert(!rolled_back_, "Fit cannot follow RollbackVictimsTo on the same planner");
        const CacheEvictionCandidates::LocationSet no_request_reclaims{&scratch_};
        return plan_.SelectUntilFits(block_demands, [&] {
            const auto take_copy = [&](const HostCopyVictim& copy) {
                const std::size_t undo_before = closure_undo_.size();
                VictimSet set;
                for (const auto& [group, location] : copy.members) {
                    if (taken_.contains(location)) continue;
                    takeLocation(group, location, /*record_undo=*/true);
                    if (copy_cursor_) {
                        copy_cursor_->NotifyTaken(group, location);
                    }
                    set.members.push_back({group, location});
                }
                if (set.members.empty()) return false;
                victims_.push_back(std::move(set));
                victim_meta_.push_back(VictimMeta{.closure_undo_before = undo_before, .from_copy_cursor = true});
                return true;
            };
            if (!enforce_host_prefix_closure_ && unlocked_clean_.empty()) {
                while (const auto copy = nextCopy()) {
                    if (take_copy(*copy)) {
                        return true;
                    }
                }
            } else {
                const CacheEvictionCandidates::Candidate* clean_head = peekUnlockedClean(skip_victim);
                const HostCopyVictim* copy_head = peekCopy();
                if (copy_head != nullptr && (!copy_head->is_disk_clean || clean_head == nullptr ||
                                             hostCopyBeforeCandidate(*copy_head, *clean_head, host_slru_))) {
                    const HostCopyVictim copy = std::move(*peeked_copy_);
                    peeked_copy_.reset();
                    if (take_copy(copy)) {
                        return true;
                    }
                } else if (clean_head != nullptr) {
                    const CacheEvictionCandidates::Candidate clean = popUnlockedClean();
                    const std::size_t undo_before = closure_undo_.size();
                    VictimSet set;
                    takeLocation(clean.group_id, clean.location, /*record_undo=*/true);
                    if (copy_cursor_) {
                        copy_cursor_->NotifyTaken(clean.group_id, clean.location);
                    }
                    set.members.push_back({clean.group_id, clean.location});
                    victims_.push_back(std::move(set));
                    victim_meta_.push_back(VictimMeta{.closure_undo_before = undo_before, .from_copy_cursor = false});
                    return true;
                }
            }
            while (const auto candidate = nextCandidate(no_request_reclaims, skip_victim)) {
                if (taken_.contains(candidate->location)) continue;
                if (!isShadowEvictableOnHost(candidate->group_id, candidate->location)) continue;
                if (skip_victim && skip_victim(candidate->group_id, candidate->location)) continue;
                const std::size_t undo_before = closure_undo_.size();
                VictimSet set;
                const auto take = [&](std::uint32_t group_id, CacheBlockLocation location) {
                    takeLocation(group_id, location, /*record_undo=*/true);
                    set.members.push_back({group_id, location});
                };
                // State eviction takes the other unpinned State groups at this
                // boundary. Under Host SLRU, defer the boundary until the
                // highest effective rank among its eligible siblings so a cold
                // sibling never pulls a Protected sibling ahead of purely cold
                // candidates.
                if (store_.GroupIsState(candidate->group_id)) {
                    const auto key = groups_[candidate->group_id].Index().KeyOf(pool_, candidate->location);
                    const StateEffectiveRank candidate_rank = stateCandidateRank(*candidate);
                    const std::int32_t aged_distance = activeAgedDistance(*candidate);
                    bool deferred = false;
                    std::vector<Member> siblings;
                    store_.ForEachBoundaryKey(*key, /*tail_tokens=*/0, [&](std::size_t i, const CacheKey& sibling_key) {
                        if (deferred || groups_[i].Id() == candidate->group_id || !store_.GroupIsState(i)) return;
                        const auto sibling = groups_[i].Index().Inspect(pool_, sibling_key);
                        if (!sibling || sibling->pinned || taken_.contains(sibling->location) ||
                            (skip_victim && skip_victim(groups_[i].Id(), sibling->location))) {
                            return;
                        }
                        if (host_slru_ &&
                            effectiveStateRank(sibling->metadata.eviction, aged_distance) > candidate_rank) {
                            deferred = true;
                            return;
                        }
                        siblings.push_back({groups_[i].Id(), sibling->location});
                    });
                    if (deferred) continue;
                    take(candidate->group_id, candidate->location);
                    for (const Member& sibling : siblings) {
                        take(sibling.group_id, sibling.location);
                    }
                } else {
                    take(candidate->group_id, candidate->location);
                }
                victims_.push_back(std::move(set));
                victim_meta_.push_back(VictimMeta{.closure_undo_before = undo_before, .from_copy_cursor = false});
                return true;
            }
            return false;
        });
    }

    // Restores victims appended after `victim_count` (e.g. after a failed
    // incremental Fit() before calling Minimize()). Must not be followed by Fit().
    void RollbackVictimsTo(std::size_t victim_count) {
        _assert(victim_count <= victims_.size(), "rollback target exceeds recorded victims");
        rolled_back_ = true;
        for (std::size_t i = victims_.size(); i > victim_count; --i) {
            for (const Member& m : victims_[i - 1].members) {
                plan_.Restore(m.group_id, m.location);
                taken_.Erase(m.location);
            }
        }
        victims_.resize(victim_count);
        if (victim_meta_.size() > victim_count) {
            victim_meta_.resize(victim_count);
        }
    }

    // Restores victims appended after `victim_count` while keeping shadow
    // occupancy, taken locations, prefix-closure counters, and candidate
    // cursors consistent for subsequent Fit() calls. Returns false (falling
    // back to RollbackVictimsTo) when rolled-back victims came from
    // HostCopyCursor or aged State checkpoints whose stream state cannot be
    // rewound in place.
    bool RollbackVictimsInPlace(std::size_t victim_count) {
        _assert(!used_parent_fit_, "RollbackVictimsInPlace cannot follow a parent-fit FitWhole");
        _assert(!rolled_back_, "RollbackVictimsInPlace cannot follow a terminal RollbackVictimsTo");
        _assert(victim_count <= victims_.size(), "rollback target exceeds recorded victims");
        if (victim_count == victims_.size()) {
            return true;
        }
        _assert(victim_meta_.size() == victims_.size(), "victim undo metadata must stay aligned with victims");
        for (std::size_t i = victim_count; i < victims_.size(); ++i) {
            if (victim_meta_[i].from_copy_cursor) {
                RollbackVictimsTo(victim_count);
                return false;
            }
            if (aging_.tree != nullptr) {
                for (const Member& m : victims_[i].members) {
                    if (store_.GroupIsState(m.group_id)) {
                        RollbackVictimsTo(victim_count);
                        return false;
                    }
                }
            }
        }
        std::vector<Member> rolled_back_members;
        for (std::size_t i = victims_.size(); i > victim_count; --i) {
            const auto& members = victims_[i - 1].members;
            for (auto it = members.rbegin(); it != members.rend(); ++it) {
                plan_.Restore(it->group_id, it->location);
                taken_.Erase(it->location);
                rolled_back_members.push_back(*it);
            }
        }
        const std::size_t undo_target = victim_meta_[victim_count].closure_undo_before;
        while (closure_undo_.size() > undo_target) {
            const ClosureUndo undo = closure_undo_.back();
            closure_undo_.pop_back();
            if (undo.decremented_children) {
                if (ShadowNodeCounts* parent_st = shadow_nodes_.Find(undo.parent)) {
                    ++parent_st->children;
                }
                unlocked_parents_.Erase(undo.parent);
                unlocked_nonclosed_parents_.Erase(undo.parent);
            }
            if (undo.decremented_entries) {
                if (ShadowNodeCounts* node_st = shadow_nodes_.Find(undo.node)) {
                    ++node_st->entries;
                    if (undo.decremented_non_closed) {
                        ++node_st->non_closed;
                        unlocked_parents_.Erase(undo.node);
                    }
                    if (undo.decremented_state) {
                        ++node_st->state;
                    }
                }
            }
        }
        if (!newly_exposed_parents_.empty()) {
            std::erase_if(newly_exposed_parents_, [&](const BoundaryTree::Node* parent) {
                return parent == nullptr || effectiveRemainingHostChildren(parent) > 0;
            });
        }
        victims_.resize(victim_count);
        victim_meta_.resize(victim_count);
        for (const Member& m : rolled_back_members) {
            enqueueAvailableBlock(m.group_id, m.location, /*allow_disk_clean_heap=*/true);
        }
        return true;
    }

    // Marks that one or more resident Host entries became pinned after this
    // planner started so subsequent Fit() calls skip newly pinned entries in
    // buffered/unlocked/streamed candidates without rebuilding or re-seeding.
    void NotifyPinned() noexcept {
        check_live_pins_ = true;
        if (copy_cursor_) {
            copy_cursor_->EnableLivePinChecks();
        }
    }

    // Registers a Host block whose temporary dependency pin was just released
    // so subsequent Fit() calls can select it without rebuilding the planner
    // or replaying prior victims via Seed(). Returns false when a rebuild is
    // needed to preserve exact priority (e.g., a Device duplicate on a
    // Disk-enabled pool or an aged State checkpoint).
    bool NotifyUnpinned(std::uint32_t group_id, CacheBlockLocation location) {
        _assert(!used_parent_fit_, "NotifyUnpinned cannot follow a parent-fit FitWhole");
        _assert(!rolled_back_, "NotifyUnpinned cannot follow a terminal RollbackVictimsTo");
        if (taken_.contains(location)) {
            return true;
        }
        const CacheGroup& group = groups_[group_id];
        const auto key = group.Index().KeyOf(pool_, location);
        if (!key) {
            return true;
        }
        const auto entry = group.Index().Inspect(pool_, *key);
        if (!entry || entry->pinned) {
            return true;
        }
        if (store_.GroupIsState(group_id) && (aging_.tree != nullptr || store_.DiskPool() != nullptr)) {
            return false;
        }
        if (!isShadowEvictableOnHost(group_id, location)) {
            return true;
        }
        if (store_.DiskPool() != nullptr) {
            if (group.Index().Contains(store_.DevicePool(), *key)) {
                return false;
            }
            if (entry->has_disk_peer) {
                enqueueCandidate(group, *entry, /*disk_clean_heap=*/true);
                return true;
            }
        }
        enqueueCandidate(group, *entry, /*disk_clean_heap=*/false);
        return true;
    }

    // Removes every unneeded victim from `victims` while preserving Host prefix
    // closure across all groups (never restoring a Host child—prefix-closed,
    // State, or sliding-window—whose parent or ancestor lost a closed entry or
    // left the Host, including through pre-seeded victims).
    //
    // Victims are finalized in forest-topological order (ancestors before
    // descendants) using a max-heap on original victim index so independent
    // victims still restore newest-first.
    struct MinimizePrefixClosureStats {
        std::size_t same_set_ancestor_steps{0};
        std::size_t device_cover_steps{0};
    };

    template <typename ShadowLike>
    static void MinimizeWithPrefixClosure(
        const CacheStore& store, const BlockPool& pool, ShadowLike& shadow, std::vector<VictimSet>& victims,
        std::span<const BlockPlacementDemand> block_demands,
        std::span<const std::pair<std::uint32_t, CacheBlockLocation>> seeded_locations,
        std::pmr::memory_resource* scratch, MinimizePrefixClosureStats* stats = nullptr) {
        if (victims.empty()) {
            return;
        }
        const std::vector<CacheGroup>& groups = store.Groups();
        const bool write_back = store.WritesBackEvictions();
        FlatHashMap<const BoundaryTree::Node*, bool> device_cover_memo{scratch};
        std::vector<const BoundaryTree::Node*> walk_scratch;
        const auto device_prefix_covers = [&](const BoundaryTree::Node& node) -> bool {
            if (!write_back) {
                return false;
            }
            walk_scratch.clear();
            bool covered = true;
            for (const BoundaryTree::Node* anc = &node; anc != nullptr; anc = anc->parent) {
                if (const bool* cached = device_cover_memo.Find(anc)) {
                    covered = *cached;
                    break;
                }
                if (stats != nullptr) {
                    ++stats->device_cover_steps;
                }
                const std::int32_t span = anc->tail_tokens > 0 ? anc->tail_tokens : store.PrefixGranularity();
                if (anc->boundary_tokens <= 0 || (anc->boundary_tokens > span && anc->parent == nullptr) ||
                    anc->ClosedEntries(BoundaryTree::kDevice) < store.NumClosedBoundaryKeys(anc->tail_tokens)) {
                    covered = false;
                    walk_scratch.push_back(anc);
                    break;
                }
                walk_scratch.push_back(anc);
            }
            for (const BoundaryTree::Node* visited : walk_scratch) {
                device_cover_memo.TryEmplace(visited, covered);
            }
            return covered;
        };

        FlatHashMap<const BoundaryTree::Node*, std::int32_t> seeded_counts{scratch};
        FlatHashSet<const BoundaryTree::Node*> seeded_broken_nodes{scratch};
        for (const auto& [group_id, location] : seeded_locations) {
            const BoundaryTree::Node* node = groups[group_id].Index().BoundaryOf(pool, location);
            if (node == nullptr) {
                continue;
            }
            std::int32_t& count = *seeded_counts.TryEmplace(node, 0).first;
            ++count;
            const bool dev_covered = device_prefix_covers(*node);
            if ((groups[group_id].Matcher().IsPrefixClosed() && !dev_covered) ||
                (count >= node->Entries(BoundaryTree::kHost) && node->PendingHostStores() == 0 &&
                 !(dev_covered && node->Entries(BoundaryTree::kHost) == node->ClosedEntries(BoundaryTree::kHost)))) {
                seeded_broken_nodes.insert(node);
            }
        }

        static constexpr std::size_t kNoNode = std::numeric_limits<std::size_t>::max();
        static constexpr std::size_t kSeededBrokenAnc = std::numeric_limits<std::size_t>::max() - 1;
        struct NodeState {
            const BoundaryTree::Node* node{nullptr};
            std::int32_t total_victim_entries{0};
            std::int32_t kept_entries_on_host{0};
            std::size_t pending_sets{0};
            std::size_t pending_closed_sets{0};
            std::size_t pending_nonclosed_sets{0};
            std::size_t parent_victim_node{kNoNode};
            std::size_t ref_stamp{kNoNode};
            std::size_t ref_pos{0};
            bool device_covered{false};
            bool parent_broken{false};
            bool closed_evicted{false};
            bool nonclosed_evicted{false};
            bool closed_finalized{false};
            bool finalized{false};
            bool broken{false};
            std::vector<std::size_t> child_nodes;
            std::vector<std::size_t> dependent_sets;
            std::vector<std::size_t> same_node_nonclosed_sets;
        };
        struct SetNodeRef {
            std::size_t node_idx{0};
            std::int32_t member_count{0};
            bool has_closed{false};
            bool has_nonclosed{false};
        };
        struct SetInfo {
            std::vector<SetNodeRef> node_refs;
            std::size_t pending_parent_nodes{0};
        };

        std::vector<NodeState> node_states;
        node_states.reserve(victims.size());
        FlatHashMap<const BoundaryTree::Node*, std::size_t> node_to_idx{scratch};
        std::vector<SetInfo> set_infos(victims.size());

        const auto intern_node = [&](const BoundaryTree::Node* node) -> std::size_t {
            if (const std::size_t* existing = node_to_idx.Find(node)) {
                return *existing;
            }
            const std::size_t idx = node_states.size();
            node_states.push_back(NodeState{
                .node = node,
                .device_covered = device_prefix_covers(*node),
                .closed_evicted = seeded_broken_nodes.contains(node),
            });
            node_to_idx.TryEmplace(node, idx);
            return idx;
        };

        std::size_t non_empty_sets = 0;
        for (std::size_t s = 0; s < victims.size(); ++s) {
            if (victims[s].members.empty()) {
                continue;
            }
            ++non_empty_sets;
            SetInfo& info = set_infos[s];
            for (const Member& m : victims[s].members) {
                const BoundaryTree::Node* node = groups[m.group_id].Index().BoundaryOf(pool, m.location);
                if (node == nullptr) {
                    continue;
                }
                const std::size_t u = intern_node(node);
                ++node_states[u].total_victim_entries;
                const bool is_closed = groups[m.group_id].Matcher().IsPrefixClosed();
                if (node_states[u].ref_stamp == s) {
                    SetNodeRef& existing = info.node_refs[node_states[u].ref_pos];
                    ++existing.member_count;
                    existing.has_closed = existing.has_closed || is_closed;
                    existing.has_nonclosed = existing.has_nonclosed || !is_closed;
                } else {
                    node_states[u].ref_stamp = s;
                    node_states[u].ref_pos = info.node_refs.size();
                    info.node_refs.push_back(SetNodeRef{
                        .node_idx = u, .member_count = 1, .has_closed = is_closed, .has_nonclosed = !is_closed});
                }
            }
            for (const SetNodeRef& ref : info.node_refs) {
                ++node_states[ref.node_idx].pending_sets;
                if (ref.has_closed) {
                    ++node_states[ref.node_idx].pending_closed_sets;
                }
                if (ref.has_nonclosed) {
                    ++node_states[ref.node_idx].pending_nonclosed_sets;
                }
            }
        }
        for (NodeState& st : node_states) {
            const std::int32_t* seeded = seeded_counts.Find(st.node);
            const std::int32_t seeded_count = seeded != nullptr ? *seeded : 0;
            const std::int64_t remaining = static_cast<std::int64_t>(st.node->Entries(BoundaryTree::kHost)) -
                                           seeded_count - st.total_victim_entries;
            st.kept_entries_on_host = static_cast<std::int32_t>(std::max<std::int64_t>(0, remaining));
        }

        // Link each victim node to its nearest ancestor in `node_states` or
        // `seeded_broken_nodes`, memoizing intermediate non-victim nodes so
        // gap walks stay linear across the whole call.
        FlatHashMap<const BoundaryTree::Node*, std::size_t> anc_memo{scratch};
        const auto resolve_nearest_ancestor = [&](const BoundaryTree::Node* start) -> std::size_t {
            walk_scratch.clear();
            std::size_t resolved = kNoNode;
            for (const BoundaryTree::Node* anc = start; anc != nullptr; anc = anc->parent) {
                if (const std::size_t* victim_idx = node_to_idx.Find(anc)) {
                    resolved = *victim_idx;
                    break;
                }
                if (seeded_broken_nodes.contains(anc)) {
                    resolved = kSeededBrokenAnc;
                    break;
                }
                if (const std::size_t* cached = anc_memo.Find(anc)) {
                    resolved = *cached;
                    break;
                }
                if (anc->ClosedEntries(BoundaryTree::kHost) > 0 || device_prefix_covers(*anc)) {
                    resolved = kNoNode;
                    break;
                }
                walk_scratch.push_back(anc);
            }
            for (const BoundaryTree::Node* gap : walk_scratch) {
                anc_memo.TryEmplace(gap, resolved);
            }
            return resolved;
        };

        for (std::size_t u = 0; u < node_states.size(); ++u) {
            const std::size_t anc = resolve_nearest_ancestor(node_states[u].node->parent);
            if (anc == kSeededBrokenAnc) {
                node_states[u].parent_broken = true;
            } else if (anc != kNoNode) {
                node_states[u].parent_victim_node = anc;
                node_states[anc].child_nodes.push_back(u);
            }
        }

        std::vector<std::size_t> in_set_stamp;
        std::vector<std::size_t> anc_in_set_stamp;
        std::vector<std::uint8_t> anc_in_set_val;
        std::vector<std::size_t> anc_walk_indices;
        const auto has_ancestor_in_multi_set = [&](std::size_t s, std::size_t u) -> bool {
            if (anc_in_set_stamp.empty()) {
                anc_in_set_stamp.assign(node_states.size(), kNoNode);
                anc_in_set_val.assign(node_states.size(), 0);
            }
            anc_walk_indices.clear();
            bool found = false;
            for (std::size_t cur_anc = node_states[u].parent_victim_node; cur_anc != kNoNode;
                 cur_anc = node_states[cur_anc].parent_victim_node) {
                if (stats != nullptr) {
                    ++stats->same_set_ancestor_steps;
                }
                if (in_set_stamp[cur_anc] == s) {
                    found = true;
                    break;
                }
                if (anc_in_set_stamp[cur_anc] == s) {
                    found = anc_in_set_val[cur_anc] != 0;
                    break;
                }
                anc_walk_indices.push_back(cur_anc);
            }
            for (const std::size_t visited : anc_walk_indices) {
                anc_in_set_stamp[visited] = s;
                anc_in_set_val[visited] = found ? 1 : 0;
            }
            return found;
        };

        for (std::size_t s = 0; s < victims.size(); ++s) {
            if (victims[s].members.empty()) {
                continue;
            }
            SetInfo& info = set_infos[s];
            const bool multi_node_set = info.node_refs.size() > 1;
            if (multi_node_set) {
                if (in_set_stamp.empty()) {
                    in_set_stamp.assign(node_states.size(), kNoNode);
                }
                for (const SetNodeRef& ref : info.node_refs) {
                    in_set_stamp[ref.node_idx] = s;
                }
            }
            for (const SetNodeRef& ref : info.node_refs) {
                const std::size_t u = ref.node_idx;
                // A non-closed set on `u` waits for `u`'s closed victim sets to
                // finalize when `u` is not Device-covered (under write-back, a
                // Device-covered boundary's closed eviction does not invalidate
                // its Host non-closed blocks). For multi-node segment victims,
                // skip the edge if `s` already contains an ancestor of `u`
                // (which `u`'s closed sets depend on) so dependencies stay
                // acyclic.
                if (!ref.has_closed && !node_states[u].device_covered && node_states[u].pending_closed_sets > 0) {
                    const bool has_ancestor_in_same_set = multi_node_set && has_ancestor_in_multi_set(s, u);
                    if (!has_ancestor_in_same_set) {
                        auto& same_deps = node_states[u].same_node_nonclosed_sets;
                        if (same_deps.empty() || same_deps.back() != s) {
                            same_deps.push_back(s);
                            ++info.pending_parent_nodes;
                        }
                    }
                }
                const std::size_t anc = node_states[u].parent_victim_node;
                if (anc == kNoNode) {
                    continue;
                }
                if (multi_node_set && in_set_stamp[anc] == s) {
                    continue;
                }
                auto& dep_sets = node_states[anc].dependent_sets;
                if (dep_sets.empty() || dep_sets.back() != s) {
                    dep_sets.push_back(s);
                    ++info.pending_parent_nodes;
                }
            }
        }

        const auto is_node_determined = [&](const NodeState& st, bool& out_broken) -> bool {
            if (st.parent_victim_node != kNoNode && !node_states[st.parent_victim_node].finalized) {
                return false;
            }
            if (st.parent_broken) {
                out_broken = true;
                return true;
            }
            if (st.device_covered) {
                // Under write-back with complete Device prefix coverage, only
                // stripping a node completely off Host via a non-closed victim
                // breaks children (HostPrefixAllowsEvict forbids removing the
                // last Host entry via a non-closed block while children remain
                // on Host, whereas closed eviction succeeds under Device cover).
                if (st.kept_entries_on_host > 0 || st.node->PendingHostStores() > 0 ||
                    (st.pending_nonclosed_sets == 0 && !st.nonclosed_evicted)) {
                    out_broken = false;
                    return true;
                }
                if (st.pending_sets == 0) {
                    out_broken = st.nonclosed_evicted;
                    return true;
                }
                return false;
            }
            if (st.closed_evicted) {
                out_broken = true;
                return true;
            }
            if (st.pending_closed_sets == 0 && (st.kept_entries_on_host > 0 || st.node->PendingHostStores() > 0)) {
                out_broken = false;
                return true;
            }
            if (st.pending_sets == 0) {
                out_broken = (st.kept_entries_on_host == 0 && st.node->PendingHostStores() == 0);
                return true;
            }
            return false;
        };

        std::vector<std::size_t> ready_sets;
        ready_sets.reserve(non_empty_sets);
        const auto try_finalize_closed_sets = [&](std::size_t idx, bool push_ready_sets) {
            NodeState& st = node_states[idx];
            if (st.closed_finalized) {
                return;
            }
            if (st.parent_victim_node != kNoNode && !node_states[st.parent_victim_node].finalized) {
                return;
            }
            if (st.parent_broken || st.device_covered || st.closed_evicted || st.pending_closed_sets == 0) {
                st.closed_finalized = true;
                for (const std::size_t dep_set : st.same_node_nonclosed_sets) {
                    --set_infos[dep_set].pending_parent_nodes;
                    if (set_infos[dep_set].pending_parent_nodes == 0 && push_ready_sets) {
                        ready_sets.push_back(dep_set);
                        std::ranges::push_heap(ready_sets);
                    }
                }
            }
        };
        std::vector<std::size_t> propagate_queue;
        const auto try_finalize = [&](std::size_t start_idx, bool push_ready_sets) {
            try_finalize_closed_sets(start_idx, push_ready_sets);
            bool broken = false;
            if (node_states[start_idx].finalized || !is_node_determined(node_states[start_idx], broken)) {
                return;
            }
            node_states[start_idx].finalized = true;
            node_states[start_idx].broken = broken;
            propagate_queue.clear();
            propagate_queue.push_back(start_idx);
            for (std::size_t head = 0; head < propagate_queue.size(); ++head) {
                const std::size_t p = propagate_queue[head];
                try_finalize_closed_sets(p, push_ready_sets);
                const bool p_broken = node_states[p].broken;
                for (const std::size_t child : node_states[p].child_nodes) {
                    if (p_broken) {
                        node_states[child].parent_broken = true;
                    }
                    try_finalize_closed_sets(child, push_ready_sets);
                    bool child_broken = false;
                    if (!node_states[child].finalized && is_node_determined(node_states[child], child_broken)) {
                        node_states[child].finalized = true;
                        node_states[child].broken = child_broken;
                        propagate_queue.push_back(child);
                    }
                }
                for (const std::size_t dep_set : node_states[p].dependent_sets) {
                    --set_infos[dep_set].pending_parent_nodes;
                    if (set_infos[dep_set].pending_parent_nodes == 0 && push_ready_sets) {
                        ready_sets.push_back(dep_set);
                        std::ranges::push_heap(ready_sets);
                    }
                }
            }
        };

        for (std::size_t u = 0; u < node_states.size(); ++u) {
            if (node_states[u].parent_victim_node == kNoNode) {
                try_finalize(u, /*push_ready_sets=*/false);
            }
        }
        for (std::size_t s = 0; s < victims.size(); ++s) {
            if (!victims[s].members.empty() && set_infos[s].pending_parent_nodes == 0) {
                ready_sets.push_back(s);
                std::ranges::push_heap(ready_sets);
            }
        }

        std::size_t processed_sets = 0;
        while (!ready_sets.empty()) {
            std::ranges::pop_heap(ready_sets);
            const std::size_t s = ready_sets.back();
            ready_sets.pop_back();
            ++processed_sets;

            VictimSet& set = victims[s];
            const SetInfo& info = set_infos[s];
            bool closure_blocked = false;
            for (const SetNodeRef& ref : info.node_refs) {
                const NodeState& st = node_states[ref.node_idx];
                if (st.parent_broken || (!ref.has_closed && !st.device_covered && st.closed_evicted)) {
                    closure_blocked = true;
                    break;
                }
            }
            bool restored = false;
            if (!closure_blocked) {
                for (const Member& m : set.members) {
                    shadow.Restore(m.group_id, m.location);
                }
                if (shadow.Fits(block_demands)) {
                    set.members.clear();
                    restored = true;
                } else {
                    for (const Member& m : set.members) {
                        shadow.Remove(m.group_id, m.location);
                    }
                }
            }
            for (const SetNodeRef& ref : info.node_refs) {
                NodeState& st = node_states[ref.node_idx];
                --st.pending_sets;
                if (ref.has_closed) {
                    --st.pending_closed_sets;
                    if (!restored) {
                        st.closed_evicted = true;
                    }
                }
                if (ref.has_nonclosed) {
                    --st.pending_nonclosed_sets;
                    if (!restored) {
                        st.nonclosed_evicted = true;
                    }
                }
                if (restored) {
                    st.kept_entries_on_host += ref.member_count;
                }
            }
            for (const SetNodeRef& ref : info.node_refs) {
                try_finalize(ref.node_idx, /*push_ready_sets=*/true);
            }
        }
        _assert(processed_sets == non_empty_sets, "every victim set must be visited during closure minimization");
        std::erase_if(victims, [](const VictimSet& set) { return set.members.empty(); });
    }

    void Minimize(std::span<const BlockPlacementDemand> block_demands) {
        if (!enforce_host_prefix_closure_) {
            victims_ = plan_.Minimize(std::move(victims_), block_demands);
            return;
        }
        MinimizeWithPrefixClosure(store_, pool_, plan_, victims_, block_demands, seeded_locations_, &scratch_);
    }
    const std::vector<VictimSet>& Victims() const { return victims_; }
    std::vector<VictimSet> TakeVictims() { return std::move(victims_); }
    const ShadowOccupancy& Shadow() const noexcept { return plan_.Shadow(); }
    const CacheEvictionCandidates::LocationSet& TakenLocations() const noexcept { return taken_; }
    void CopyTakenAndClosureState(CacheEvictionCandidates::LocationSet& out_taken,
                                  FlatHashMap<const BoundaryTree::Node*, ShadowNodeCounts>& out_nodes) const {
        out_taken.CopyFrom(taken_);
        out_nodes.CopyFrom(shadow_nodes_);
    }
    Stats GetStats() const {
        if (used_parent_fit_) {
            return {.group_scans = parent_fit_group_scans_,
                    .block_candidates = parent_fit_block_candidates_,
                    .parent_candidates = plan_.TouchedParents()};
        }
        return {.group_scans = candidates_.GroupScans(),
                .block_candidates = candidates_.ScannedCandidates() + unlocked_candidates_ +
                                    (copy_cursor_ ? copy_cursor_->ScannedDiskCleanCandidates() : 0),
                .parent_candidates = plan_.TouchedParents()};
    }

protected:
    // Virtual so that tests can compare the parent-fit shortcut against the
    // full candidate walk on identical tier state.
    virtual ParentFitOutcome planParentFit(std::span<const BlockPlacementDemand> block_demands) const {
        alignas(std::max_align_t) std::byte empty_buf[64];
        std::pmr::monotonic_buffer_resource empty_arena{empty_buf, sizeof(empty_buf)};
        const CacheEvictionCandidates::LocationSet empty_locations{&empty_arena};
        return PlanParentFitEviction(store_, pool_, block_demands, aging_, empty_locations,
                                     std::span<const CacheEvictionCandidates::Candidate>{}, empty_locations,
                                     /*expand_state_siblings=*/true);
    }

private:
    using StateEffectiveRank = std::tuple<std::uint8_t, std::uint64_t, std::int32_t, std::uint64_t>;

    static StateEffectiveRank stateCandidateRank(const CacheEvictionCandidates::Candidate& candidate) noexcept {
        return {candidate.slru_tier, candidate.rank_epoch, -candidate.aged_distance, candidate.last_access_epoch};
    }

    // A sibling's aged distance only affects deferral when `candidate` itself
    // ranks as aged: if `candidate` is unaged and older than the cutoff, any
    // same-tier sibling at or above the cutoff already outranks it either way.
    static std::int32_t activeAgedDistance(const CacheEvictionCandidates::Candidate& candidate) noexcept {
        return candidate.aged_distance;
    }

    StateEffectiveRank effectiveStateRank(const PrefixCacheIndex::EvictionMetadata& meta,
                                          std::int32_t aged_distance) const noexcept {
        const bool is_aged = aged_distance != 0 && meta.last_access_epoch >= aging_.cutoff_epoch;
        const std::uint64_t rank_epoch = is_aged ? aging_.cutoff_epoch : meta.last_access_epoch;
        const std::int32_t effective_distance = is_aged ? aged_distance : 0;
        return {meta.slru_tier, rank_epoch, -effective_distance, meta.last_access_epoch};
    }

    static bool candidateAfter(const CacheEvictionCandidates::Candidate& lhs,
                               const CacheEvictionCandidates::Candidate& rhs) {
        return CacheEvictionCandidates::Before(rhs, lhs);
    }

    bool isLocationPinned(std::uint32_t group_id, CacheBlockLocation location) const noexcept {
        return check_live_pins_ && groups_[group_id].Index().IsLocationPinned(pool_, location);
    }

    // Exposes a closed-group Host parent whose last Host child just left in the
    // shadow plan, routing Disk-clean entries ahead of dirty candidates.
    void unlockClosedParent(const BoundaryTree::Node* parent) {
        const bool check_disk_clean = store_.DiskPool() != nullptr;
        store_.ForEachClosedBoundaryKey(*parent, [&](std::size_t g, const CacheKey& key) {
            const CacheGroup& group = groups_[g];
            const auto entry = group.Index().Inspect(pool_, key);
            if (!entry || entry->pinned || taken_.contains(entry->location) || !in_unlocked_.insert(entry->location)) {
                return;
            }
            const PrefixCacheIndex::EvictionCandidate evict_cand{
                .location = entry->location,
                .metadata = entry->metadata.eviction,
            };
            CacheEvictionCandidates::Candidate candidate = CacheEvictionCandidates::MakeCandidate(group, evict_cand);
            if (check_disk_clean && entry->has_disk_peer) {
                unlocked_clean_.push_back(std::move(candidate));
                std::ranges::push_heap(unlocked_clean_, candidateAfter);
            } else {
                unlocked_.push_back(std::move(candidate));
                std::ranges::push_heap(unlocked_, candidateAfter);
            }
            ++unlocked_candidates_;
        });
    }

    void unlockNonClosedBoundary(const BoundaryTree::Node* node) {
        const bool check_disk_clean = store_.DiskPool() != nullptr;
        store_.ForEachBoundaryKey(CacheKey{.content_hash = node->hash}, node->tail_tokens,
                                  [&](std::size_t g, const CacheKey& key) {
                                      const CacheGroup& group = groups_[g];
                                      if (group.Matcher().IsPrefixClosed()) {
                                          return;
                                      }
                                      const auto entry = group.Index().Inspect(pool_, key);
                                      if (!entry || entry->pinned || taken_.contains(entry->location) ||
                                          !in_unlocked_.insert(entry->location)) {
                                          return;
                                      }
                                      const PrefixCacheIndex::EvictionCandidate evict_cand{
                                          .location = entry->location,
                                          .metadata = entry->metadata.eviction,
                                      };
                                      CacheEvictionCandidates::Candidate candidate =
                                          CacheEvictionCandidates::MakeCandidate(group, evict_cand);
                                      if (check_disk_clean && !store_.GroupIsState(g) && entry->has_disk_peer) {
                                          unlocked_clean_.push_back(std::move(candidate));
                                          std::ranges::push_heap(unlocked_clean_, candidateAfter);
                                      } else {
                                          unlocked_.push_back(std::move(candidate));
                                          std::ranges::push_heap(unlocked_, candidateAfter);
                                      }
                                      ++unlocked_candidates_;
                                  });
    }

    void drainNewlyExposedParents() {
        if (newly_exposed_parents_.empty()) {
            return;
        }
        for (const BoundaryTree::Node* parent : newly_exposed_parents_) {
            if (parent == nullptr) {
                continue;
            }
            if (effectiveRemainingHostChildren(parent) > 0) {
                continue;
            }
            if (effectiveRemainingNonClosedHostEntries(parent) == 0) {
                if (unlocked_parents_.insert(parent)) {
                    unlockClosedParent(parent);
                }
            } else if (unlocked_nonclosed_parents_.insert(parent)) {
                unlockNonClosedBoundary(parent);
            }
        }
        newly_exposed_parents_.clear();
    }

    ShadowNodeCounts& shadowNodeCounts(const BoundaryTree::Node* node) {
        return *shadow_nodes_
                    .TryEmplace(
                        node,
                        ShadowNodeCounts{
                            .entries = node->Entries(BoundaryTree::kHost),
                            .non_closed = node->Entries(BoundaryTree::kHost) - node->ClosedEntries(BoundaryTree::kHost),
                            .state = node->StateEntries(BoundaryTree::kHost),
                            .children = node->children_on_host,
                        })
                    .first;
    }

    std::int32_t effectiveRemainingHostEntries(const BoundaryTree::Node* node) const {
        if (node == nullptr) {
            return 0;
        }
        if (const ShadowNodeCounts* st = shadow_nodes_.Find(node)) {
            return st->entries;
        }
        return node->Entries(BoundaryTree::kHost);
    }

    std::int32_t effectiveRemainingNonClosedHostEntries(const BoundaryTree::Node* node) const {
        if (node == nullptr) {
            return 0;
        }
        if (const ShadowNodeCounts* st = shadow_nodes_.Find(node)) {
            return st->non_closed;
        }
        return node->Entries(BoundaryTree::kHost) - node->ClosedEntries(BoundaryTree::kHost);
    }

    std::int32_t effectiveRemainingStateHostEntries(const BoundaryTree::Node* node) const {
        if (node == nullptr) {
            return 0;
        }
        if (const ShadowNodeCounts* st = shadow_nodes_.Find(node)) {
            return st->state;
        }
        return node->StateEntries(BoundaryTree::kHost);
    }

    std::int32_t effectiveRemainingHostChildren(const BoundaryTree::Node* node) const {
        if (node == nullptr) {
            return 0;
        }
        if (const ShadowNodeCounts* st = shadow_nodes_.Find(node)) {
            return st->children;
        }
        return node->children_on_host;
    }

    bool isShadowEvictableOnHost(std::uint32_t group_id, CacheBlockLocation location) const {
        if (!enforce_host_prefix_closure_) {
            return true;
        }
        const BoundaryTree::Node* node = groups_[group_id].Index().BoundaryOf(pool_, location);
        if (node == nullptr) {
            return true;
        }
        if (groups_[group_id].Matcher().IsPrefixClosed()) {
            if (effectiveRemainingHostChildren(node) == 0 && effectiveRemainingNonClosedHostEntries(node) == 0) {
                return true;
            }
            return store_.WritesBackEvictions() && store_.DevicePrefixCovers(*node);
        }
        if (effectiveRemainingHostChildren(node) == 0 || node->PendingHostStores() > 0) {
            return true;
        }
        if (store_.GroupIsState(group_id)) {
            return effectiveRemainingHostEntries(node) > effectiveRemainingStateHostEntries(node);
        }
        return effectiveRemainingHostEntries(node) > 1;
    }

    void enqueueCandidate(const CacheGroup& group, const PrefixCacheIndex::CachedBlockSnapshot& entry,
                          bool disk_clean_heap) {
        if (!in_unlocked_.insert(entry.location)) {
            return;
        }
        const PrefixCacheIndex::EvictionCandidate evict_cand{
            .location = entry.location,
            .metadata = entry.metadata.eviction,
        };
        CacheEvictionCandidates::Candidate candidate = CacheEvictionCandidates::MakeCandidate(group, evict_cand);
        if (disk_clean_heap) {
            unlocked_clean_.push_back(std::move(candidate));
            std::ranges::push_heap(unlocked_clean_, candidateAfter);
        } else {
            unlocked_.push_back(std::move(candidate));
            std::ranges::push_heap(unlocked_, candidateAfter);
        }
        ++unlocked_candidates_;
    }

    void enqueueAvailableBlock(std::uint32_t group_id, CacheBlockLocation location, bool allow_disk_clean_heap) {
        if (taken_.contains(location) || !isShadowEvictableOnHost(group_id, location)) {
            return;
        }
        const CacheGroup& group = groups_[group_id];
        const auto key = group.Index().KeyOf(pool_, location);
        if (!key) {
            return;
        }
        const auto entry = group.Index().Inspect(pool_, *key);
        if (!entry || entry->pinned) {
            return;
        }
        // Never route State members into `unlocked_clean_`: partially
        // Disk-backed multi-State boundaries must return through `unlocked_`
        // so `nextCandidate` preserves sibling co-eviction and SLRU deferral.
        const bool disk_clean = allow_disk_clean_heap && store_.DiskPool() != nullptr &&
                                !store_.GroupIsState(group_id) && entry->has_disk_peer;
        enqueueCandidate(group, *entry, disk_clean);
    }

    static bool hostCopyBeforeCandidate(const HostCopyVictim& copy, const CacheEvictionCandidates::Candidate& clean,
                                        bool host_slru) noexcept {
        const std::int64_t clean_pos_rank = host_slru ? clean.position_rank : 0;
        return std::tuple{copy.slru_tier,
                          copy.epoch,
                          static_cast<std::int64_t>(copy.position_rank),
                          copy.members.front().first,
                          copy.members.front().second.lcm_block_id,
                          copy.members.front().second.slot_index} <
               std::tuple{clean.slru_tier, clean.last_access_epoch,     clean_pos_rank,
                          clean.group_id,  clean.location.lcm_block_id, clean.location.slot_index};
    }

    const CacheEvictionCandidates::Candidate* peekUnlockedClean(const VictimSkipPredicate& skip_victim) {
        drainNewlyExposedParents();
        while (!unlocked_clean_.empty()) {
            const CacheEvictionCandidates::Candidate& top = unlocked_clean_.front();
            if (taken_.contains(top.location) || isLocationPinned(top.group_id, top.location) ||
                !isShadowEvictableOnHost(top.group_id, top.location) ||
                (skip_victim && skip_victim(top.group_id, top.location))) {
                in_unlocked_.Erase(top.location);
                std::ranges::pop_heap(unlocked_clean_, candidateAfter);
                unlocked_clean_.pop_back();
                continue;
            }
            return &top;
        }
        return nullptr;
    }

    CacheEvictionCandidates::Candidate popUnlockedClean() {
        std::ranges::pop_heap(unlocked_clean_, candidateAfter);
        const CacheEvictionCandidates::Candidate chosen = unlocked_clean_.back();
        unlocked_clean_.pop_back();
        in_unlocked_.Erase(chosen.location);
        return chosen;
    }

    void takeLocation(std::uint32_t group_id, CacheBlockLocation location, bool record_undo) {
        taken_.insert(location);
        plan_.Remove(group_id, location);
        if (!enforce_host_prefix_closure_) {
            return;
        }
        const BoundaryTree::Node* node = groups_[group_id].Index().BoundaryOf(pool_, location);
        if (node == nullptr) {
            return;
        }
        ShadowNodeCounts& node_st = shadowNodeCounts(node);
        if (node_st.entries == 0) {
            return;
        }
        --node_st.entries;
        ClosureUndo undo{.node = node, .decremented_entries = true};
        if (!groups_[group_id].Matcher().IsPrefixClosed()) {
            if (node_st.non_closed > 0) {
                --node_st.non_closed;
                undo.decremented_non_closed = true;
            }
            if (store_.GroupIsState(group_id) && node_st.state > 0) {
                --node_st.state;
                undo.decremented_state = true;
            }
            if (node_st.non_closed == 0 && node_st.children == 0 && node_st.entries > 0) {
                newly_exposed_parents_.push_back(node);
            }
        }
        if (node_st.entries == 0 && node->PendingHostStores() == 0 && node->parent != nullptr &&
            node->parent->OnHost()) {
            // The node leaves the Host: its parent counts that once. A parent that
            // was emptied before left its own parent's count then, so this must
            // not climb past it.
            const BoundaryTree::Node* parent = node->parent;
            ShadowNodeCounts& parent_st = shadowNodeCounts(parent);
            if (parent_st.children > 0) {
                --parent_st.children;
                undo.parent = parent;
                undo.decremented_children = true;
                if (parent_st.children == 0 && parent_st.entries > 0) {
                    newly_exposed_parents_.push_back(parent);
                }
            }
        }
        if (record_undo) {
            closure_undo_.push_back(undo);
        }
    }

    std::optional<CacheEvictionCandidates::Candidate> nextCandidate(
        const CacheEvictionCandidates::LocationSet& no_request_reclaims, const VictimSkipPredicate& skip_victim) {
        const auto is_taken = [&](CacheBlockLocation location) { return taken_.contains(location); };
        if (!enforce_host_prefix_closure_ && unlocked_.empty() && !buffered_candidate_ && !check_live_pins_) {
            return candidates_.Next({}, taken_, no_request_reclaims, is_taken);
        }
        drainNewlyExposedParents();
        while (true) {
            if (buffered_candidate_ &&
                (taken_.contains(buffered_candidate_->location) ||
                 isLocationPinned(buffered_candidate_->group_id, buffered_candidate_->location) ||
                 !isShadowEvictableOnHost(buffered_candidate_->group_id, buffered_candidate_->location) ||
                 (skip_victim && skip_victim(buffered_candidate_->group_id, buffered_candidate_->location)))) {
                buffered_candidate_.reset();
            }
            while (!unlocked_.empty() &&
                   (taken_.contains(unlocked_.front().location) ||
                    isLocationPinned(unlocked_.front().group_id, unlocked_.front().location) ||
                    !isShadowEvictableOnHost(unlocked_.front().group_id, unlocked_.front().location) ||
                    (skip_victim && skip_victim(unlocked_.front().group_id, unlocked_.front().location)))) {
                in_unlocked_.Erase(unlocked_.front().location);
                std::ranges::pop_heap(unlocked_, candidateAfter);
                unlocked_.pop_back();
            }
            if (!buffered_candidate_) {
                const PrefixCacheIndex::EvictionRank limit =
                    unlocked_.empty()
                        ? PrefixCacheIndex::EvictionRank{.slru_tier = 1,
                                                         .epoch = std::numeric_limits<std::uint64_t>::max()}
                        : unlocked_.front().Rank();
                while (true) {
                    const auto candidate = candidates_.NextUpToRank(limit, {}, taken_, no_request_reclaims, is_taken);
                    if (!candidate) {
                        break;
                    }
                    if (taken_.contains(candidate->location) ||
                        isLocationPinned(candidate->group_id, candidate->location) ||
                        !isShadowEvictableOnHost(candidate->group_id, candidate->location)) {
                        continue;
                    }
                    if (skip_victim && skip_victim(candidate->group_id, candidate->location)) {
                        continue;
                    }
                    buffered_candidate_ = *candidate;
                    break;
                }
            }
            if (!buffered_candidate_ && unlocked_.empty()) {
                return std::nullopt;
            }
            if (buffered_candidate_ &&
                (unlocked_.empty() || CacheEvictionCandidates::Before(*buffered_candidate_, unlocked_.front()))) {
                return std::exchange(buffered_candidate_, std::nullopt);
            }
            std::ranges::pop_heap(unlocked_, candidateAfter);
            const CacheEvictionCandidates::Candidate chosen = unlocked_.back();
            unlocked_.pop_back();
            in_unlocked_.Erase(chosen.location);
            return chosen;
        }
    }

    void ensureCopyCursor() {
        if (copies_initialized_) return;
        copies_initialized_ = true;
        if (tier_ == CacheTier::kHost && store_.DiskPool() != nullptr && store_.HostPool() != nullptr) {
            copy_cursor_ = std::make_unique<HostCopyCursor>(store_, /*disk_clean_only=*/false,
                                                            /*auto_record_taken=*/false);
            if (check_live_pins_) {
                copy_cursor_->EnableLivePinChecks();
            }
            for (const auto& [group_id, location] : seeded_locations_) {
                copy_cursor_->NotifyTaken(group_id, location);
            }
        }
    }

    const HostCopyVictim* peekCopy() {
        ensureCopyCursor();
        while (true) {
            if (!peeked_copy_.has_value()) {
                if (!copy_cursor_) return nullptr;
                peeked_copy_ = copy_cursor_->Next();
                if (!peeked_copy_.has_value()) return nullptr;
            }
            bool any_untaken = false;
            bool any_pinned_or_blocked = false;
            for (const auto& [group_id, location] : peeked_copy_->members) {
                if (check_live_pins_ && isLocationPinned(group_id, location)) {
                    any_pinned_or_blocked = true;
                    break;
                }
                if (!taken_.contains(location)) {
                    if (enforce_host_prefix_closure_ && !isShadowEvictableOnHost(group_id, location)) {
                        any_pinned_or_blocked = true;
                        break;
                    }
                    any_untaken = true;
                }
            }
            if (!any_pinned_or_blocked && any_untaken) {
                return &*peeked_copy_;
            }
            peeked_copy_.reset();
        }
    }

    bool hasNextCopy() { return peekCopy() != nullptr; }

    std::optional<HostCopyVictim> nextCopy() {
        if (peekCopy() == nullptr) {
            return std::nullopt;
        }
        auto copy = std::move(peeked_copy_);
        peeked_copy_.reset();
        return copy;
    }

    const CacheStore& store_;
    const std::vector<CacheGroup>& groups_;
    const BlockPool& pool_;
    CacheEvictionPlan plan_;
    CacheTier tier_;
    bool host_slru_{false};
    bool enforce_host_prefix_closure_{false};
    CheckpointAging aging_;
    bool copies_initialized_{false};
    bool used_parent_fit_{false};
    bool rolled_back_{false};
    bool check_live_pins_{false};
    std::size_t parent_fit_group_scans_{0};
    std::size_t parent_fit_block_candidates_{0};
    std::unique_ptr<HostCopyCursor> copy_cursor_;
    std::optional<HostCopyVictim> peeked_copy_;
    CacheEvictionCandidates candidates_;
    // Holds taken_'s slots until the planner dies, first in the planner's own
    // raw buffer (left uninitialized: only the arena writes it), so a small
    // placement calls no allocator for it.
    static constexpr std::size_t kInlineScratchBytes = 4 * 1024;
    alignas(std::max_align_t) std::byte scratch_buffer_[kInlineScratchBytes];
    std::pmr::monotonic_buffer_resource scratch_{scratch_buffer_, sizeof(scratch_buffer_)};
    CacheEvictionCandidates::LocationSet taken_{&scratch_};
    CacheEvictionCandidates::LocationSet in_unlocked_{&scratch_};
    // Host SLRU prefix-closure state (empty when enforce_host_prefix_closure_ is false).
    FlatHashMap<const BoundaryTree::Node*, ShadowNodeCounts> shadow_nodes_{&scratch_};
    FlatHashSet<const BoundaryTree::Node*> unlocked_parents_{&scratch_};
    FlatHashSet<const BoundaryTree::Node*> unlocked_nonclosed_parents_{&scratch_};
    std::vector<std::pair<std::uint32_t, CacheBlockLocation>> seeded_locations_;
    std::vector<const BoundaryTree::Node*> newly_exposed_parents_;
    std::vector<CacheEvictionCandidates::Candidate> unlocked_clean_;
    std::vector<CacheEvictionCandidates::Candidate> unlocked_;
    struct ClosureUndo {
        const BoundaryTree::Node* node{nullptr};
        const BoundaryTree::Node* parent{nullptr};
        bool decremented_entries{false};
        bool decremented_non_closed{false};
        bool decremented_state{false};
        bool decremented_children{false};
    };
    struct VictimMeta {
        std::size_t closure_undo_before{0};
        bool from_copy_cursor{false};
    };

    std::size_t unlocked_candidates_{0};
    std::optional<CacheEvictionCandidates::Candidate> buffered_candidate_;
    std::vector<ClosureUndo> closure_undo_;
    std::vector<VictimMeta> victim_meta_;
    std::vector<VictimSet> victims_;
};

// Per-group placement demands over each group's buckets, all zero.
inline std::vector<BlockPlacementDemand> EmptyBlockDemands(const CacheStore& store) {
    std::vector<BlockPlacementDemand> demands(store.Groups().size());
    for (std::size_t i = 0; i < store.Groups().size(); ++i) {
        demands[i].blocks_by_bucket.resize(store.Groups()[i].Allocator().ShardCount());
    }
    return demands;
}

}  // namespace tokenspeed
