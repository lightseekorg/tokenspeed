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
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory_resource>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "cache/cache_group.h"
#include "cache/coordinator/cache_store.h"
#include "cache/coordinator/clean_first_parent_fit.h"
#include "cache/coordinator/eviction_candidates.h"
#include "cache/coordinator/shadow_occupancy.h"
#include "cache/core/block_placement_demand.h"
#include "cache/core/block_pool.h"
#include "core/profile_span.h"
#include "utils.h"

namespace tokenspeed {

// Result of PlanParentFitEviction: the walk's selected victim sets through the
// demand's first fit, leaving out non-emptying entries of non-State groups that
// already have enough holes (which Minimize would always restore).
struct ParentFitEviction {
    struct Entry {
        CacheEvictionCandidates::Candidate trigger;
        std::size_t first_member{0};
        std::size_t num_members{0};
    };

    std::vector<Entry> entries;
    std::vector<std::pair<std::uint32_t, CacheBlockLocation>> members;
    std::size_t group_scans{0};
    std::size_t block_candidates{0};
};

enum class ParentFitStatus {
    // `eviction` holds the walk's victim sets through the first fit.
    kFit,
    // Parent-fit prerequisites do not hold (untracked group, no cached
    // non-State entries, or a reclaim in a cached non-State group); run the
    // full candidate walk.
    kIneligible,
    // Every relevant candidate was exhausted without fitting.
    kImpossible,
};

struct ParentFitOutcome {
    ParentFitStatus status{ParentFitStatus::kIneligible};
    ParentFitEviction eviction;
};

// Builds the walk's selection through `block_demands`'s first fit on `pool` by
// merging three sources in exact `Before` order:
//   1. EmptiableParents over shared non-State cached groups when the shared
//      pool is short (each parent empties at its newest child, avoiding
//      scanning mixed-epoch fragments);
//   2. A State-only CacheEvictionCandidates traversal (preserving checkpoint
//      aging, StaysAged, and optional Host sibling expansion) merged with
//      `request_reclaim_candidates` while the shared pool is short;
//   3. Lazy per-group hole cursors for shared non-State cached groups with
//      packing > 1 that currently have ParentsNeeded > 0 (while the shared
//      pool is short) and for L1 mapped host groups whose own shortfall is > 0,
//      paused immediately once their shortfall reaches zero and resumed
//      (for shared groups) if EmptiableParents empties a parent whose holes
//      they relied on.
// When `clean_first` is true (Host L2 with Disk tier), runs a Disk-clean phase
// first using full Disk-clean EmptiableParents plus lazy `disk_common_order`
// State and hole cursors, falling through seamlessly to the general LRU phase
// only if clean capacity cannot satisfy `block_demands`. On fallthrough,
// `CleanHoleCursors` stays alive so any reopened hole shortfall drains
// remaining Disk-clean holes before dirty ones, deferred mixed parents are
// ranked by their newest remaining dirty child, and all clean victims (from
// Phase 1, Phase 2 clean holes, and mixed-parent clean slots) stay ahead of
// dirty victims so Minimize() restores excess dirty victims first.
inline ParentFitOutcome PlanParentFitEviction(
    const CacheStore& store, const BlockPool& pool, std::span<const BlockPlacementDemand> block_demands,
    CheckpointAging aging, const CacheEvictionCandidates::LocationSet& protected_locations,
    std::span<const CacheEvictionCandidates::Candidate> request_reclaim_candidates,
    const CacheEvictionCandidates::LocationSet& request_reclaim_locations, bool expand_state_siblings,
    bool clean_first) {
    ProfileSpan profile_span{"PlanParentFitEviction"};
    const std::vector<CacheGroup>& groups = store.Groups();
    _assert(block_demands.size() == groups.size(), "parent-fit eviction needs one demand per group");
    _assert(request_reclaim_locations.size() == request_reclaim_candidates.size(),
            "every request reclaim location has its candidate");

    ShadowOccupancy shadow{pool, groups};
    ParentFitEviction result;
    if (shadow.Fits(block_demands)) {
        return {.status = ParentFitStatus::kFit, .eviction = std::move(result)};
    }

    const bool has_l1_mapped_host = pool.HasL1MappedHostGroups();
    _assert(!clean_first || (!has_l1_mapped_host && request_reclaim_candidates.empty()),
            "clean-first parent-fit eviction applies only to shared Host L2 without request reclaims");
    bool shared_short = has_l1_mapped_host ? shadow.SharedParentShortfall(block_demands) > 0 : true;
    std::vector<bool> cached_non_state(groups.size(), false);
    std::vector<std::uint32_t> state_groups;
    bool any_cached_non_state = false;
    std::size_t l1_mapped_host_short_groups = 0;
    for (std::size_t i = 0; i < groups.size(); ++i) {
        const auto g = static_cast<std::uint32_t>(i);
        if (has_l1_mapped_host && pool.IsL1MappedHostGroup(g)) {
            if (shadow.L1MappedHostGroupShortfall(g, block_demands[g]) > 0) {
                ++l1_mapped_host_short_groups;
            }
            continue;
        }
        if (!shared_short) {
            continue;
        }
        if (store.GroupIsState(i)) {
            state_groups.push_back(g);
            continue;
        }
        const PrefixCacheIndex& index = groups[i].Index();
        if (index.NumEntries(pool) == 0) {
            continue;
        }
        if (index.EntriesByParent(pool).empty()) {
            return {.status = ParentFitStatus::kIneligible};
        }
        cached_non_state[i] = true;
        any_cached_non_state = true;
    }
    if (shared_short && !any_cached_non_state) {
        return {.status = ParentFitStatus::kIneligible};
    }
    // EmptiableParents does not filter request_reclaim_locations, and restoring
    // a reclaim in a cached non-State group during Minimize would remove holes
    // from that group. L1 mapped host hole cursors also exclude
    // request_reclaim_locations, so fall back if any reclaim belongs to one.
    if (std::ranges::any_of(request_reclaim_candidates, [&](const CacheEvictionCandidates::Candidate& candidate) {
            return cached_non_state[candidate.group_id] ||
                   (has_l1_mapped_host && pool.IsL1MappedHostGroup(candidate.group_id));
        })) {
        return {.status = ParentFitStatus::kIneligible};
    }
    if (has_l1_mapped_host) {
        for (std::uint32_t g = 0; g < groups.size(); ++g) {
            if (pool.IsL1MappedHostGroup(g) && shadow.L1MappedHostGroupShortfall(g, block_demands[g]) > 0 &&
                groups[g].Index().NumEntries(pool) == 0) {
                return {.status = ParentFitStatus::kImpossible};
            }
        }
    }

    constexpr std::size_t kInlineScratchBytes = 4 * 1024;
    alignas(std::max_align_t) std::array<std::byte, kInlineScratchBytes> scratch_buffer;
    std::pmr::monotonic_buffer_resource arena{scratch_buffer.data(), scratch_buffer.size()};
    CacheEvictionCandidates::LocationSet selected_locations{&arena};
    CacheEvictionCandidates::LocationSet emptied_parents{&arena};

    const auto parent_key = [](std::int32_t lcm_block_id) {
        return CacheBlockLocation{.lcm_block_id = lcm_block_id, .slot_index = 0};
    };
    const auto is_selected = [&](CacheBlockLocation location) { return selected_locations.contains(location); };
    const auto not_selected = [](CacheBlockLocation) { return false; };

    CacheEvictionCandidates::EmptiableParents parents{groups, cached_non_state, pool, protected_locations, clean_first};
    CacheEvictionCandidates state_and_reclaim{groups, state_groups, pool,
                                              state_groups.empty() ? CheckpointAging{} : aging};
    std::optional<CacheEvictionCandidates::Candidate> next_state;

    std::vector<std::int64_t> pair_scratch;
    const auto short_of_holes = [&](std::uint32_t group_id) {
        if (has_l1_mapped_host && pool.IsL1MappedHostGroup(group_id)) {
            return shadow.L1MappedHostGroupShortfall(group_id, block_demands[group_id]) > 0;
        }
        const std::span<const std::int64_t> holes = shadow.HolesByBucket(group_id);
        pair_scratch.assign(holes.size(), 0);
        return ParentsNeededForBucketsAndPairs(block_demands[group_id], holes, pool.Packing(group_id), pair_scratch) >
               0;
    };

    // Packing == 1 shared parents never hold partial holes: every evictable
    // entry of such a group is already offered as a 1-child parent by
    // EmptiableParents. L1 mapped host groups never enter EmptiableParents;
    // each uses a lazy hole cursor whenever its own pool shortfall is positive.
    std::vector<bool> hole_eligible(groups.size(), false);
    std::vector<bool> is_short(groups.size(), false);
    std::vector<bool> hole_exhausted(groups.size(), false);
    std::vector<std::optional<CacheEvictionCandidates>> hole_cursors(groups.size());
    std::vector<std::optional<CacheEvictionCandidates::Candidate>> next_hole(groups.size());
    std::vector<PrefixCacheIndex::EvictionCursor> peek_cursors(groups.size());
    for (std::uint32_t g = 0; g < groups.size(); ++g) {
        if (has_l1_mapped_host && pool.IsL1MappedHostGroup(g)) {
            if (groups[g].Index().NumEntries(pool) > 0) {
                hole_eligible[g] = true;
                is_short[g] = short_of_holes(g);
            }
            continue;
        }
        if (shared_short && cached_non_state[g] && pool.Packing(g) > 1) {
            hole_eligible[g] = true;
            is_short[g] = short_of_holes(g);
        }
    }

    const auto peek_hole_epoch = [&](std::uint32_t g) -> std::optional<std::uint64_t> {
        if (next_hole[g]) {
            if (emptied_parents.contains(parent_key(next_hole[g]->location.lcm_block_id)) ||
                selected_locations.contains(next_hole[g]->location)) {
                next_hole[g].reset();
            } else {
                return next_hole[g]->rank_epoch;
            }
        }
        if (hole_exhausted[g]) {
            return std::nullopt;
        }
        if (hole_cursors[g]) {
            const auto epoch = hole_cursors[g]->PeekMinEpoch({});
            if (!epoch) {
                hole_exhausted[g] = true;
            }
            return epoch;
        }
        const auto epoch = groups[g].Index().PeekEvictionEpoch(pool, peek_cursors[g]);
        if (!epoch) {
            hole_exhausted[g] = true;
        }
        return epoch;
    };

    const auto fill_hole_up_to = [&](std::uint32_t g, std::uint64_t max_epoch) {
        while (!next_hole[g]) {
            if (!hole_cursors[g]) {
                const std::array<std::uint32_t, 1> one{g};
                hole_cursors[g].emplace(groups, one, pool, CheckpointAging{});
            }
            const std::optional<CacheEvictionCandidates::Candidate> candidate =
                hole_cursors[g]->NextUpTo(max_epoch, {}, protected_locations, request_reclaim_locations, not_selected);
            if (!candidate) {
                break;
            }
            if (emptied_parents.contains(parent_key(candidate->location.lcm_block_id)) ||
                selected_locations.contains(candidate->location)) {
                continue;
            }
            next_hole[g] = *candidate;
        }
    };

    const auto fill_state_up_to = [&](std::uint64_t max_epoch) {
        while (!next_state) {
            const std::optional<CacheEvictionCandidates::Candidate> candidate = state_and_reclaim.NextUpTo(
                max_epoch, request_reclaim_candidates, protected_locations, request_reclaim_locations, is_selected);
            if (!candidate) {
                break;
            }
            if (selected_locations.contains(candidate->location)) {
                continue;
            }
            next_state = *candidate;
        }
    };

    std::vector<std::uint32_t> active_hole_groups;
    active_hole_groups.reserve(groups.size());

    detail::CleanFirstPhaseStats clean_state_stats;
    std::optional<detail::CleanHoleCursors> clean_holes;
    std::vector<ParentFitEviction::Entry> clean_entries;

    if (clean_first && shared_short) {
        clean_holes.emplace(groups, pool, hole_eligible, protected_locations);
        detail::CleanFirstPhaseContext clean_ctx{.store = store,
                                                 .pool = pool,
                                                 .block_demands = block_demands,
                                                 .protected_locations = protected_locations,
                                                 .expand_state_siblings = expand_state_siblings,
                                                 .state_groups = state_groups,
                                                 .hole_eligible = hole_eligible,
                                                 .arena = &arena,
                                                 .shadow = shadow,
                                                 .parents = parents,
                                                 .hole_cursors = *clean_holes,
                                                 .selected_locations = selected_locations,
                                                 .emptied_parents = emptied_parents,
                                                 .is_short = is_short,
                                                 .active_hole_groups = active_hole_groups,
                                                 .shared_short = shared_short};
        clean_state_stats = detail::RunCleanFirstParentFitPhase(
            clean_ctx, short_of_holes,
            [&](const CacheEvictionCandidates::Candidate& trigger,
                std::span<const std::pair<std::uint32_t, CacheBlockLocation>> members) {
                const std::size_t first_member = result.members.size();
                result.members.insert(result.members.end(), members.begin(), members.end());
                clean_entries.push_back(
                    {.trigger = trigger, .first_member = first_member, .num_members = members.size()});
            });
    }

    while (shared_short || l1_mapped_host_short_groups > 0) {
        // Under clean-first, if Phase 2 emptied a donor parent and reopened a
        // hole shortfall for a packed group, drain any remaining Disk-clean
        // holes for short groups before selecting any dirty victim.
        if (clean_holes && shared_short) {
            if (const std::optional<CacheEvictionCandidates::Candidate> clean_hole =
                    clean_holes->TakeEarliestForShortGroups(is_short, emptied_parents, selected_locations,
                                                            active_hole_groups)) {
                const bool inserted = selected_locations.insert(clean_hole->location);
                _assert(inserted, "phase 2 clean hole candidate was not already selected");
                shadow.Remove(clean_hole->group_id, clean_hole->location);
                const std::size_t first_member = result.members.size();
                result.members.emplace_back(clean_hole->group_id, clean_hole->location);
                clean_entries.push_back({.trigger = *clean_hole, .first_member = first_member, .num_members = 1});
                is_short[clean_hole->group_id] = short_of_holes(clean_hole->group_id);
                shared_short = shadow.SharedParentShortfall(block_demands) > 0;
                continue;
            }
        }
        std::optional<std::uint64_t> min_epoch;
        const auto consider_epoch = [&](std::optional<std::uint64_t> epoch) {
            if (epoch && (!min_epoch || *epoch < *min_epoch)) {
                min_epoch = epoch;
            }
        };

        std::optional<std::uint64_t> parent_epoch;
        std::optional<std::uint64_t> state_epoch;
        if (shared_short) {
            parent_epoch = parents.PeekEarliestEpoch();
            consider_epoch(parent_epoch);

            if (next_state && selected_locations.contains(next_state->location)) {
                next_state.reset();
            }
            state_epoch = next_state ? std::optional<std::uint64_t>{next_state->rank_epoch}
                                     : state_and_reclaim.PeekMinEpoch(request_reclaim_candidates);
            consider_epoch(state_epoch);
        }
        bool any_shared_source = parent_epoch.has_value() || state_epoch.has_value();

        active_hole_groups.clear();
        for (std::uint32_t g = 0; g < groups.size(); ++g) {
            if (!is_short[g] || hole_exhausted[g]) {
                continue;
            }
            if (!shared_short && !pool.IsL1MappedHostGroup(g)) {
                continue;
            }
            if (const std::optional<std::uint64_t> epoch = peek_hole_epoch(g)) {
                active_hole_groups.push_back(g);
                consider_epoch(epoch);
                if (!pool.IsL1MappedHostGroup(g)) {
                    any_shared_source = true;
                }
            } else if (pool.IsL1MappedHostGroup(g)) {
                return {.status = ParentFitStatus::kImpossible};
            }
        }
        if ((shared_short && !any_shared_source) || !min_epoch) {
            return {.status = ParentFitStatus::kImpossible};
        }

        enum class Winner { kNone, kParent, kState, kHole } winner = Winner::kNone;
        const CacheEvictionCandidates::Candidate* best = nullptr;
        std::span<const CacheEvictionCandidates::Candidate> best_parent_children;
        std::uint32_t best_hole_group = 0;

        if (shared_short && parent_epoch && *parent_epoch == *min_epoch) {
            best_parent_children = parents.EarliestUpTo(*min_epoch);
            if (!best_parent_children.empty()) {
                winner = Winner::kParent;
                best = &best_parent_children.back();
            }
        }
        if (shared_short && state_epoch && *state_epoch == *min_epoch) {
            fill_state_up_to(*min_epoch);
            if (next_state && next_state->rank_epoch == *min_epoch &&
                (best == nullptr || CacheEvictionCandidates::Before(*next_state, *best))) {
                winner = Winner::kState;
                best = &*next_state;
            }
        }
        for (const std::uint32_t g : active_hole_groups) {
            const std::optional<std::uint64_t> epoch = peek_hole_epoch(g);
            if (!epoch || *epoch > *min_epoch) {
                continue;
            }
            fill_hole_up_to(g, *min_epoch);
            // On an exact tie with kParent (the parent's newest child), Before
            // is false so kParent wins and empties the parent directly.
            if (next_hole[g] && next_hole[g]->rank_epoch == *min_epoch &&
                (best == nullptr || CacheEvictionCandidates::Before(*next_hole[g], *best))) {
                winner = Winner::kHole;
                best = &*next_hole[g];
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
                emptied_parents.insert(parent_key(parent_id));
                if (next_hole[parent_group] && next_hole[parent_group]->location.lcm_block_id == parent_id) {
                    next_hole[parent_group].reset();
                }
                const std::size_t num_clean = parents.EarliestCleanPrefixSize();
                for (std::size_t ci = 0; ci < best_parent_children.size(); ++ci) {
                    const CacheEvictionCandidates::Candidate& child = best_parent_children[ci];
                    if (selected_locations.insert(child.location)) {
                        shadow.Remove(child.group_id, child.location);
                        const std::size_t first_member = result.members.size();
                        result.members.emplace_back(child.group_id, child.location);
                        auto& target_entries = (ci < num_clean) ? clean_entries : result.entries;
                        target_entries.push_back({.trigger = child, .first_member = first_member, .num_members = 1});
                    }
                }
                parents.PopEarliest();
                if (hole_eligible[parent_group]) {
                    is_short[parent_group] = short_of_holes(parent_group);
                }
                shared_short = shadow.SharedParentShortfall(block_demands) > 0;
                break;
            }
            case Winner::kState: {
                const CacheEvictionCandidates::Candidate trigger = *next_state;
                next_state.reset();
                const std::size_t first_member = result.members.size();
                const bool inserted = selected_locations.insert(trigger.location);
                _assert(inserted, "state or reclaim candidate was not already selected");
                shadow.Remove(trigger.group_id, trigger.location);
                result.members.emplace_back(trigger.group_id, trigger.location);
                if (expand_state_siblings && store.GroupIsState(trigger.group_id)) {
                    const auto key = groups[trigger.group_id].Index().KeyOf(pool, trigger.location);
                    store.ForEachBoundaryKey(*key, /*tail_tokens=*/0, [&](std::size_t i, const CacheKey& sibling_key) {
                        if (!store.GroupIsState(i)) {
                            return;
                        }
                        const auto sibling = groups[i].Index().Inspect(pool, sibling_key);
                        if (sibling && !sibling->pinned && !protected_locations.contains(sibling->location) &&
                            !request_reclaim_locations.contains(sibling->location) &&
                            selected_locations.insert(sibling->location)) {
                            shadow.Remove(groups[i].Id(), sibling->location);
                            result.members.emplace_back(groups[i].Id(), sibling->location);
                        }
                    });
                }
                result.entries.push_back({.trigger = trigger,
                                          .first_member = first_member,
                                          .num_members = result.members.size() - first_member});
                shared_short = shadow.SharedParentShortfall(block_demands) > 0;
                break;
            }
            case Winner::kHole: {
                const CacheEvictionCandidates::Candidate trigger = *next_hole[best_hole_group];
                next_hole[best_hole_group].reset();
                const bool inserted = selected_locations.insert(trigger.location);
                _assert(inserted, "hole candidate was not already selected");
                shadow.Remove(trigger.group_id, trigger.location);
                const std::size_t first_member = result.members.size();
                result.members.emplace_back(trigger.group_id, trigger.location);
                result.entries.push_back({.trigger = trigger, .first_member = first_member, .num_members = 1});
                is_short[best_hole_group] = short_of_holes(best_hole_group);
                if (has_l1_mapped_host && pool.IsL1MappedHostGroup(best_hole_group)) {
                    if (!is_short[best_hole_group]) {
                        --l1_mapped_host_short_groups;
                    }
                } else {
                    shared_short = shadow.SharedParentShortfall(block_demands) > 0;
                }
                break;
            }
            case Winner::kNone:
                break;
        }
    }
    _assert(shadow.Fits(block_demands), "parent-fit selection must satisfy the demand");

    const auto entry_before = [](const ParentFitEviction::Entry& lhs, const ParentFitEviction::Entry& rhs) {
        return CacheEvictionCandidates::Before(lhs.trigger, rhs.trigger);
    };
    std::ranges::sort(result.entries, entry_before);
    if (!clean_entries.empty()) {
        std::ranges::sort(clean_entries, entry_before);
        clean_entries.insert(clean_entries.end(), result.entries.begin(), result.entries.end());
        result.entries = std::move(clean_entries);
    }

    result.block_candidates = parents.ScannedCandidates() + state_and_reclaim.ScannedCandidates() +
                              clean_state_stats.scanned_candidates +
                              (clean_holes ? clean_holes->ScannedCandidates() : 0);
    for (std::uint32_t g = 0; g < groups.size(); ++g) {
        const bool hole_scanned = hole_cursors[g] && hole_cursors[g]->GroupScanned(g);
        const bool clean_scanned = (g < clean_state_stats.group_scanned.size() && clean_state_stats.group_scanned[g]) ||
                                   (clean_holes && clean_holes->GroupScanned(g));
        if (hole_cursors[g]) {
            result.block_candidates += hole_cursors[g]->ScannedCandidates();
        }
        if (parents.ScannedGroup(g) || state_and_reclaim.GroupScanned(g) || hole_scanned || clean_scanned) {
            ++result.group_scans;
        }
    }
    hole_cursors.clear();
    peek_cursors.clear();
    parents.SuspendDiscoveredPins();
    return {.status = ParentFitStatus::kFit, .eviction = std::move(result)};
}

}  // namespace tokenspeed
