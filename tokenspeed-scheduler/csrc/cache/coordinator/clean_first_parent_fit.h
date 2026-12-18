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
#include <memory_resource>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "cache/cache_group.h"
#include "cache/coordinator/cache_store.h"
#include "cache/coordinator/eviction_candidates.h"
#include "cache/coordinator/shadow_occupancy.h"
#include "cache/core/block_placement_demand.h"
#include "cache/core/block_pool.h"
#include "utils.h"

namespace tokenspeed::detail {

inline CacheBlockLocation ParentLocationKey(std::int32_t lcm_block_id) {
    return CacheBlockLocation{.lcm_block_id = lcm_block_id, .slot_index = 0};
}

// Lazy epoch-ordered cursor over Disk-clean State checkpoints on Host L2.
// Streams from PrefixCacheIndex::disk_common_order and, when sibling expansion
// is enabled, emits a boundary only once every unpinned State sibling has a
// Disk peer and its epoch does not exceed the current target epoch.
class CleanStateCursor {
public:
    struct Victim {
        CacheEvictionCandidates::Candidate trigger;
        std::vector<std::pair<std::uint32_t, CacheBlockLocation>> members;
    };

    CleanStateCursor(const CacheStore& store, const BlockPool& pool, std::span<const std::uint32_t> state_groups,
                     const CacheEvictionCandidates::LocationSet& protected_locations, bool expand_state_siblings,
                     std::pmr::memory_resource* arena)
        : store_{store},
          groups_{store.Groups()},
          pool_{pool},
          protected_locations_{protected_locations},
          expand_state_siblings_{expand_state_siblings},
          seen_{arena},
          group_scanned_(groups_.size(), false) {
        state_groups_.reserve(state_groups.size());
        for (const std::uint32_t g : state_groups) {
            if (groups_[g].Index().NumDiskCommonEntries(pool_) > 0) {
                state_groups_.push_back(g);
            }
        }
        cursors_.resize(state_groups_.size());
    }

    std::optional<std::uint64_t> PeekEpoch(const CacheEvictionCandidates::LocationSet& selected_locations) {
        skipSelected(selected_locations);
        if (pos_ < buf_.size()) {
            return buf_[pos_].trigger.rank_epoch;
        }
        std::optional<std::uint64_t> min_epoch;
        for (std::size_t i = 0; i < state_groups_.size(); ++i) {
            const auto ep = groups_[state_groups_[i]].Index().PeekDiskCommonEpoch(pool_, cursors_[i]);
            if (ep && (!min_epoch || *ep < *min_epoch)) {
                min_epoch = ep;
            }
        }
        return min_epoch;
    }

    const Victim* FrontAt(std::uint64_t target_epoch, const CacheEvictionCandidates::LocationSet& selected_locations) {
        skipSelected(selected_locations);
        if (pos_ >= buf_.size()) {
            fillAt(target_epoch, selected_locations);
        }
        if (pos_ < buf_.size() && buf_[pos_].trigger.rank_epoch == target_epoch) {
            return &buf_[pos_];
        }
        return nullptr;
    }

    const Victim& PopFront() { return buf_[pos_++]; }

    std::size_t ScannedCandidates() const { return scanned_candidates_; }
    bool GroupScanned(std::uint32_t g) const { return group_scanned_[g]; }

private:
    void skipSelected(const CacheEvictionCandidates::LocationSet& selected_locations) {
        while (pos_ < buf_.size() && selected_locations.contains(buf_[pos_].members.front().second)) {
            ++pos_;
        }
    }

    std::optional<Victim> buildVictim(std::uint32_t g, const PrefixCacheIndex::DiskCommonEntry& entry,
                                      std::uint64_t target_epoch,
                                      const CacheEvictionCandidates::LocationSet& selected_locations) const {
        Victim victim;
        if (!expand_state_siblings_) {
            victim.members.emplace_back(g, entry.location);
            victim.trigger = CacheEvictionCandidates::MakeCandidate(
                groups_[g],
                PrefixCacheIndex::EvictionCandidate{.location = entry.location, .metadata = entry.metadata});
            return victim;
        }

        bool clean = true;
        std::uint64_t max_epoch = target_epoch;
        std::optional<PrefixCacheIndex::EvictionMetadata> first_eviction;
        store_.ForEachBoundaryKey(*entry.key, /*tail_tokens=*/0, [&](std::size_t sg, const CacheKey& sibling) {
            if (!clean || !store_.GroupIsState(sg)) {
                return;
            }
            const auto host = groups_[sg].Index().Inspect(pool_, sibling);
            if (!host || host->pinned || protected_locations_.contains(host->location)) {
                return;
            }
            if (!host->has_disk_peer) {
                clean = false;
                return;
            }
            max_epoch = std::max(max_epoch, host->metadata.eviction.last_access_epoch);
            if (!selected_locations.contains(host->location) && !seen_.contains(host->location)) {
                if (!first_eviction) {
                    first_eviction = host->metadata.eviction;
                }
                victim.members.emplace_back(groups_[sg].Id(), host->location);
            }
        });
        if (!clean || max_epoch > target_epoch || victim.members.empty()) {
            return std::nullopt;
        }
        PrefixCacheIndex::EvictionMetadata trigger_meta = *first_eviction;
        trigger_meta.last_access_epoch = max_epoch;
        victim.trigger = CacheEvictionCandidates::MakeCandidate(
            groups_[victim.members.front().first],
            PrefixCacheIndex::EvictionCandidate{.location = victim.members.front().second, .metadata = trigger_meta});
        return victim;
    }

    void fillAt(std::uint64_t target_epoch, const CacheEvictionCandidates::LocationSet& selected_locations) {
        buf_.clear();
        pos_ = 0;
        for (std::size_t i = 0; i < state_groups_.size(); ++i) {
            const std::uint32_t g = state_groups_[i];
            const auto ep = groups_[g].Index().PeekDiskCommonEpoch(pool_, cursors_[i]);
            if (!ep || *ep != target_epoch) {
                continue;
            }
            raw_entries_.clear();
            groups_[g].Index().NextDiskCommonEpoch(pool_, cursors_[i], target_epoch, raw_entries_);
            group_scanned_[g] = true;
            scanned_candidates_ += raw_entries_.size();
            for (const PrefixCacheIndex::DiskCommonEntry& entry : raw_entries_) {
                if (protected_locations_.contains(entry.location) || selected_locations.contains(entry.location) ||
                    seen_.contains(entry.location)) {
                    continue;
                }
                if (auto victim = buildVictim(g, entry, target_epoch, selected_locations)) {
                    for (const auto& [mg, mloc] : victim->members) {
                        seen_.insert(mloc);
                    }
                    buf_.push_back(std::move(*victim));
                }
            }
        }
        if (buf_.size() > 1) {
            std::ranges::sort(buf_, [](const Victim& lhs, const Victim& rhs) {
                return CacheEvictionCandidates::Before(lhs.trigger, rhs.trigger);
            });
        }
    }

    const CacheStore& store_;
    const std::vector<CacheGroup>& groups_;
    const BlockPool& pool_;
    const CacheEvictionCandidates::LocationSet& protected_locations_;
    bool expand_state_siblings_;
    std::vector<std::uint32_t> state_groups_;
    std::vector<PrefixCacheIndex::DiskCommonCursor> cursors_;
    std::vector<Victim> buf_;
    std::size_t pos_{0};
    CacheEvictionCandidates::LocationSet seen_;
    std::vector<PrefixCacheIndex::DiskCommonEntry> raw_entries_;
    std::vector<bool> group_scanned_;
    std::size_t scanned_candidates_{0};
};

// Lazy per-group epoch-ordered cursors over Disk-clean hole candidates for
// packing > 1 non-State groups. Kept alive across Phase 1 and Phase 2 so that
// if Phase 2 empties a donor parent and re-opens a hole shortfall for a packed
// group, any remaining Disk-clean holes are drained before dirty holes.
class CleanHoleCursors {
public:
    CleanHoleCursors(const std::vector<CacheGroup>& groups, const BlockPool& pool,
                     const std::vector<bool>& hole_eligible,
                     const CacheEvictionCandidates::LocationSet& protected_locations)
        : groups_{groups},
          pool_{pool},
          protected_locations_{protected_locations},
          cursors_(groups.size()),
          buf_(groups.size()),
          pos_(groups.size(), 0),
          exhausted_(groups.size(), true),
          group_scanned_(groups.size(), false) {
        for (std::uint32_t g = 0; g < groups_.size(); ++g) {
            if (hole_eligible[g] && groups_[g].Index().NumDiskCommonEntries(pool_) > 0) {
                exhausted_[g] = false;
            }
        }
    }

    bool IsExhausted(std::uint32_t g) const { return exhausted_[g]; }

    std::optional<std::uint64_t> PeekEpoch(std::uint32_t g, const CacheEvictionCandidates::LocationSet& emptied_parents,
                                           const CacheEvictionCandidates::LocationSet& selected_locations) {
        skipInvalid(g, emptied_parents, selected_locations);
        if (pos_[g] < buf_[g].size()) {
            return buf_[g][pos_[g]].rank_epoch;
        }
        if (exhausted_[g]) {
            return std::nullopt;
        }
        const auto ep = groups_[g].Index().PeekDiskCommonEpoch(pool_, cursors_[g]);
        if (!ep) {
            exhausted_[g] = true;
        }
        return ep;
    }

    const CacheEvictionCandidates::Candidate* FrontAt(std::uint32_t g, std::uint64_t target_epoch,
                                                      const CacheEvictionCandidates::LocationSet& emptied_parents,
                                                      const CacheEvictionCandidates::LocationSet& selected_locations) {
        const auto ep = PeekEpoch(g, emptied_parents, selected_locations);
        if (!ep || *ep > target_epoch) {
            return nullptr;
        }
        if (pos_[g] >= buf_[g].size()) {
            fillAt(g, target_epoch, emptied_parents, selected_locations);
        }
        if (pos_[g] < buf_[g].size() && buf_[g][pos_[g]].rank_epoch == target_epoch) {
            return &buf_[g][pos_[g]];
        }
        return nullptr;
    }

    CacheEvictionCandidates::Candidate PopFront(std::uint32_t g) { return buf_[g][pos_[g]++]; }

    // Pops the earliest remaining Disk-clean hole across all groups currently
    // marked short in `is_short`, in exact CacheEvictionCandidates::Before
    // order. Returns nullopt once every short group's Disk-clean holes are
    // exhausted.
    std::optional<CacheEvictionCandidates::Candidate> TakeEarliestForShortGroups(
        const std::vector<bool>& is_short, const CacheEvictionCandidates::LocationSet& emptied_parents,
        const CacheEvictionCandidates::LocationSet& selected_locations, std::vector<std::uint32_t>& active_groups) {
        while (true) {
            std::optional<std::uint64_t> min_epoch;
            active_groups.clear();
            for (std::uint32_t g = 0; g < groups_.size(); ++g) {
                if (!is_short[g] || exhausted_[g]) {
                    continue;
                }
                if (const std::optional<std::uint64_t> ep = PeekEpoch(g, emptied_parents, selected_locations)) {
                    active_groups.push_back(g);
                    if (!min_epoch || *ep < *min_epoch) {
                        min_epoch = ep;
                    }
                }
            }
            if (!min_epoch) {
                return std::nullopt;
            }
            const CacheEvictionCandidates::Candidate* best = nullptr;
            std::uint32_t best_group = 0;
            for (const std::uint32_t g : active_groups) {
                if (const CacheEvictionCandidates::Candidate* cand =
                        FrontAt(g, *min_epoch, emptied_parents, selected_locations);
                    cand != nullptr && (best == nullptr || CacheEvictionCandidates::Before(*cand, *best))) {
                    best = cand;
                    best_group = g;
                }
            }
            if (best != nullptr) {
                return PopFront(best_group);
            }
        }
    }

    std::size_t ScannedCandidates() const { return scanned_candidates_; }
    bool GroupScanned(std::uint32_t g) const { return group_scanned_[g]; }

private:
    void skipInvalid(std::uint32_t g, const CacheEvictionCandidates::LocationSet& emptied_parents,
                     const CacheEvictionCandidates::LocationSet& selected_locations) {
        while (pos_[g] < buf_[g].size()) {
            const CacheBlockLocation loc = buf_[g][pos_[g]].location;
            if (emptied_parents.contains(ParentLocationKey(loc.lcm_block_id)) || selected_locations.contains(loc)) {
                ++pos_[g];
            } else {
                return;
            }
        }
    }

    void fillAt(std::uint32_t g, std::uint64_t target_epoch,
                const CacheEvictionCandidates::LocationSet& emptied_parents,
                const CacheEvictionCandidates::LocationSet& selected_locations) {
        buf_[g].clear();
        pos_[g] = 0;
        raw_entries_.clear();
        groups_[g].Index().NextDiskCommonEpoch(pool_, cursors_[g], target_epoch, raw_entries_);
        group_scanned_[g] = true;
        scanned_candidates_ += raw_entries_.size();
        for (const PrefixCacheIndex::DiskCommonEntry& entry : raw_entries_) {
            if (protected_locations_.contains(entry.location) ||
                emptied_parents.contains(ParentLocationKey(entry.location.lcm_block_id)) ||
                selected_locations.contains(entry.location)) {
                continue;
            }
            buf_[g].push_back(CacheEvictionCandidates::MakeCandidate(
                groups_[g],
                PrefixCacheIndex::EvictionCandidate{.location = entry.location, .metadata = entry.metadata}));
        }
        CacheEvictionCandidates::Sort(buf_[g], sort_scratch_);
    }

    const std::vector<CacheGroup>& groups_;
    const BlockPool& pool_;
    const CacheEvictionCandidates::LocationSet& protected_locations_;
    std::vector<PrefixCacheIndex::DiskCommonCursor> cursors_;
    std::vector<std::vector<CacheEvictionCandidates::Candidate>> buf_;
    std::vector<std::size_t> pos_;
    std::vector<bool> exhausted_;
    std::vector<PrefixCacheIndex::DiskCommonEntry> raw_entries_;
    std::vector<CacheEvictionCandidates::Candidate> sort_scratch_;
    std::vector<bool> group_scanned_;
    std::size_t scanned_candidates_{0};
};

struct CleanFirstPhaseStats {
    std::size_t scanned_candidates{0};
    std::vector<bool> group_scanned;
};

struct CleanFirstPhaseContext {
    const CacheStore& store;
    const BlockPool& pool;
    std::span<const BlockPlacementDemand> block_demands;
    const CacheEvictionCandidates::LocationSet& protected_locations;
    bool expand_state_siblings;
    std::span<const std::uint32_t> state_groups;
    const std::vector<bool>& hole_eligible;
    std::pmr::memory_resource* arena;

    // Mutable state shared with the general LRU phase on fallthrough.
    ShadowOccupancy& shadow;
    CacheEvictionCandidates::EmptiableParents& parents;
    CleanHoleCursors& hole_cursors;
    CacheEvictionCandidates::LocationSet& selected_locations;
    CacheEvictionCandidates::LocationSet& emptied_parents;
    std::vector<bool>& is_short;
    std::vector<std::uint32_t>& active_hole_groups;
    bool& shared_short;
};

// Phase 1 of clean-first parent-fit eviction on Host L2 with a Disk tier.
// Merges three Disk-clean sources in exact `Before` order:
//   1. Full Disk-clean EmptiableParents;
//   2. Lazy Disk-clean State checkpoints (CleanStateCursor);
//   3. Lazy per-group Disk-clean holes for packing > 1 groups needing holes
//      (ctx.hole_cursors, owned by caller so Phase 2 can resume it).
// If clean capacity is exhausted before `block_demands` fit, transitions
// `parents` into Phase 2 (re-ranking deferred mixed parents by newest dirty
// child) and refreshes `is_short` so the caller can fall through seamlessly.
template <typename ShortOfHolesFn, typename EmitEntryFn>
inline CleanFirstPhaseStats RunCleanFirstParentFitPhase(CleanFirstPhaseContext& ctx, ShortOfHolesFn&& short_of_holes,
                                                        EmitEntryFn&& emit_entry) {
    const std::vector<CacheGroup>& groups = ctx.store.Groups();
    CleanStateCursor state_cursor{
        ctx.store, ctx.pool, ctx.state_groups, ctx.protected_locations, ctx.expand_state_siblings, ctx.arena};
    CleanHoleCursors& hole_cursors = ctx.hole_cursors;
    std::vector<std::pair<std::uint32_t, CacheBlockLocation>> state_members_scratch;

    while (ctx.shared_short) {
        std::optional<std::uint64_t> min_epoch;
        const auto consider_epoch = [&](std::optional<std::uint64_t> epoch) {
            if (epoch && (!min_epoch || *epoch < *min_epoch)) {
                min_epoch = epoch;
            }
        };

        const std::optional<std::uint64_t> parent_epoch = ctx.parents.PeekEarliestEpoch();
        consider_epoch(parent_epoch);
        const std::optional<std::uint64_t> state_epoch = state_cursor.PeekEpoch(ctx.selected_locations);
        consider_epoch(state_epoch);

        ctx.active_hole_groups.clear();
        for (std::uint32_t g = 0; g < groups.size(); ++g) {
            if (!ctx.is_short[g] || hole_cursors.IsExhausted(g)) {
                continue;
            }
            if (const std::optional<std::uint64_t> epoch =
                    hole_cursors.PeekEpoch(g, ctx.emptied_parents, ctx.selected_locations)) {
                ctx.active_hole_groups.push_back(g);
                consider_epoch(epoch);
            }
        }
        if (!min_epoch) {
            break;
        }

        enum class Winner { kNone, kParent, kState, kHole } winner = Winner::kNone;
        const CacheEvictionCandidates::Candidate* best = nullptr;
        std::span<const CacheEvictionCandidates::Candidate> best_parent_children;
        std::uint32_t best_hole_group = 0;

        if (parent_epoch && *parent_epoch == *min_epoch) {
            best_parent_children = ctx.parents.EarliestUpTo(*min_epoch);
            if (!best_parent_children.empty()) {
                winner = Winner::kParent;
                best = &best_parent_children.back();
            }
        }
        if (state_epoch && *state_epoch == *min_epoch) {
            if (const CleanStateCursor::Victim* victim = state_cursor.FrontAt(*min_epoch, ctx.selected_locations);
                victim != nullptr && (best == nullptr || CacheEvictionCandidates::Before(victim->trigger, *best))) {
                winner = Winner::kState;
                best = &victim->trigger;
            }
        }
        for (const std::uint32_t g : ctx.active_hole_groups) {
            if (const CacheEvictionCandidates::Candidate* cand =
                    hole_cursors.FrontAt(g, *min_epoch, ctx.emptied_parents, ctx.selected_locations);
                cand != nullptr && (best == nullptr || CacheEvictionCandidates::Before(*cand, *best))) {
                winner = Winner::kHole;
                best = cand;
                best_hole_group = g;
            }
        }
        if (winner == Winner::kNone) {
            continue;
        }

        switch (winner) {
            case Winner::kParent: {
                const std::int32_t parent_id = best_parent_children.back().location.lcm_block_id;
                const std::uint32_t parent_group = best_parent_children.back().group_id;
                ctx.emptied_parents.insert(ParentLocationKey(parent_id));
                for (const CacheEvictionCandidates::Candidate& child : best_parent_children) {
                    if (ctx.selected_locations.insert(child.location)) {
                        ctx.shadow.Remove(child.group_id, child.location);
                        const std::pair<std::uint32_t, CacheBlockLocation> one{child.group_id, child.location};
                        emit_entry(child, std::span{&one, 1});
                    }
                }
                ctx.parents.PopEarliest();
                if (ctx.hole_eligible[parent_group]) {
                    ctx.is_short[parent_group] = short_of_holes(parent_group);
                }
                ctx.shared_short = ctx.shadow.SharedParentShortfall(ctx.block_demands) > 0;
                break;
            }
            case Winner::kState: {
                const CleanStateCursor::Victim& victim = state_cursor.PopFront();
                state_members_scratch.clear();
                for (const auto& [mg, mloc] : victim.members) {
                    if (ctx.selected_locations.insert(mloc)) {
                        ctx.shadow.Remove(mg, mloc);
                        state_members_scratch.emplace_back(mg, mloc);
                    }
                }
                if (!state_members_scratch.empty()) {
                    emit_entry(victim.trigger, state_members_scratch);
                }
                ctx.shared_short = ctx.shadow.SharedParentShortfall(ctx.block_demands) > 0;
                break;
            }
            case Winner::kHole: {
                const CacheEvictionCandidates::Candidate trigger = hole_cursors.PopFront(best_hole_group);
                const bool inserted = ctx.selected_locations.insert(trigger.location);
                _assert(inserted, "clean hole candidate was not already selected");
                ctx.shadow.Remove(trigger.group_id, trigger.location);
                const std::pair<std::uint32_t, CacheBlockLocation> one{trigger.group_id, trigger.location};
                emit_entry(trigger, std::span{&one, 1});
                ctx.is_short[best_hole_group] = short_of_holes(best_hole_group);
                ctx.shared_short = ctx.shadow.SharedParentShortfall(ctx.block_demands) > 0;
                break;
            }
            case Winner::kNone:
                break;
        }
    }

    if (ctx.shared_short) {
        ctx.parents.EnterSecondPhase(ctx.selected_locations);
        for (std::uint32_t g = 0; g < groups.size(); ++g) {
            if (ctx.hole_eligible[g]) {
                ctx.is_short[g] = short_of_holes(g);
            }
        }
    }

    // Only report state_cursor stats here; caller aggregates hole_cursors
    // stats after Phase 2 completes since hole_cursors stays live across phases.
    CleanFirstPhaseStats stats;
    stats.scanned_candidates = state_cursor.ScannedCandidates();
    stats.group_scanned.resize(groups.size(), false);
    for (std::uint32_t g = 0; g < groups.size(); ++g) {
        stats.group_scanned[g] = state_cursor.GroupScanned(g);
    }
    return stats;
}

}  // namespace tokenspeed::detail
