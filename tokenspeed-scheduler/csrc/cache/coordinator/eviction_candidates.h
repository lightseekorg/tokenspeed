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
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "cache/cache_group.h"
#include "cache/coordinator/flat_hash_map.h"
#include "cache/core/block_pool.h"
#include "cache/prefix/checkpoint_tree.h"
#include "cache/prefix/prefix_index.h"

namespace tokenspeed {

// Non-owning candidate traversal. Finish it before changing the pool or indexes.
class CacheEvictionCandidates {
public:
    using LocationSet = FlatHashSet<CacheBlockLocation>;
    enum class BoundaryTier { kUncached, kProbationary, kEstablished, kClosedPrefix, kSink };

    struct Candidate {
        std::uint64_t last_access_epoch;
        std::int64_t position_rank{0};
        CacheBlockLocation location;
        std::uint32_t group_id;
        BoundaryTier boundary_tier{BoundaryTier::kUncached};
        // The epoch the candidate ranks at, and its distance when aged.
        std::uint64_t rank_epoch{0};
        std::int32_t aged_distance{0};
    };

    CacheEvictionCandidates(const std::vector<CacheGroup>& groups, const BlockPool& pool, CheckpointAging aging)
        : groups_{groups},
          pool_{pool},
          aging_{aging},
          aged_floor_{aging.tree != nullptr ? aging.tree->LeafDistance() : 0},
          next_aged_distance_{aging.tree != nullptr ? CheckpointTree::kMaxDistance : 0} {
        cursors_.reserve(groups.size());
        for (std::size_t i = 0; i < groups.size(); ++i) {
            cursors_.emplace_back(static_cast<std::uint32_t>(i));
        }
    }

    // Traversal restricted to `group_ids`. Pass an empty CheckpointAging when
    // no State group is included.
    CacheEvictionCandidates(const std::vector<CacheGroup>& groups, std::span<const std::uint32_t> group_ids,
                            const BlockPool& pool, CheckpointAging aging)
        : groups_{groups},
          pool_{pool},
          aging_{aging},
          aged_floor_{aging.tree != nullptr ? aging.tree->LeafDistance() : 0},
          next_aged_distance_{aging.tree != nullptr ? CheckpointTree::kMaxDistance : 0} {
        cursors_.reserve(group_ids.size());
        for (const std::uint32_t group_id : group_ids) {
            _assert(group_id < groups.size(), "candidate traversal group id out of range");
            cursors_.emplace_back(group_id);
        }
    }

    static Candidate MakeCandidate(const CacheGroup& group, CacheBlockLocation location,
                                   const std::optional<PrefixCacheIndex::CachedBlockMetadata>& metadata) {
        return makeCandidate(group.Id(), groupRanking(group), location, metadata ? &metadata->eviction : nullptr);
    }
    // An entry ranked as an epoch traversal of its group ranks it.
    static Candidate MakeCandidate(const CacheGroup& group, const PrefixCacheIndex::EvictionCandidate& entry) {
        return makeCandidate(group.Id(), groupRanking(group), entry.location, &entry.metadata);
    }

    // Start each group's index traversal strictly after `epoch` (in O(log N)
    // per group). Must be called on a fresh unaged traversal before Next().
    void SeekAfterEpoch(std::uint64_t epoch) {
        _assert(!next_cached_ && aging_.tree == nullptr, "SeekAfterEpoch requires a fresh unaged traversal");
        for (GroupCursor& group : cursors_) {
            _assert(!group.started && group.snapshots.empty(), "SeekAfterEpoch precedes candidate selection");
            groups_[group.group_id].Index().SeekAfterEvictionEpoch(pool_, group.index_cursor, epoch);
        }
    }

    // Merge the caller's sorted request releases with the cache traversal.
    // Filters and selected-block membership are read for this call only.
    template <typename IsSelected>
    std::optional<Candidate> Next(std::span<const Candidate> request_reclaim_candidates,
                                  const LocationSet& protected_locations, const LocationSet& request_reclaim_locations,
                                  const IsSelected& is_selected) {
        return NextUpTo(std::numeric_limits<std::uint64_t>::max(), request_reclaim_candidates, protected_locations,
                        request_reclaim_locations, is_selected);
    }

    // Next candidate whose rank_epoch does not exceed `max_rank_epoch`;
    // nullopt when every remaining source ranks strictly later, without
    // loading epochs past `max_rank_epoch`.
    template <typename IsSelected>
    std::optional<Candidate> NextUpTo(std::uint64_t max_rank_epoch,
                                      std::span<const Candidate> request_reclaim_candidates,
                                      const LocationSet& protected_locations,
                                      const LocationSet& request_reclaim_locations, const IsSelected& is_selected) {
        const Candidate* reclaim_candidate = next_request_reclaim_ < request_reclaim_candidates.size()
                                                 ? &request_reclaim_candidates[next_request_reclaim_]
                                                 : nullptr;
        const std::uint64_t cached_limit =
            reclaim_candidate ? std::min(max_rank_epoch, reclaim_candidate->rank_epoch) : max_rank_epoch;
        if (!next_cached_) {
            next_cached_ = nextCached(cached_limit, protected_locations, request_reclaim_locations, is_selected);
        }
        if (reclaim_candidate && reclaim_candidate->rank_epoch <= max_rank_epoch &&
            (!next_cached_ || Before(*reclaim_candidate, *next_cached_))) {
            ++next_request_reclaim_;
            return *reclaim_candidate;
        }
        if (next_cached_ && next_cached_->rank_epoch <= max_rank_epoch) {
            return std::exchange(next_cached_, std::nullopt);
        }
        return std::nullopt;
    }

    // Lower bound on the next candidate's rank_epoch without loading an index
    // epoch or aged-distance bucket; nullopt once every source is exhausted.
    std::optional<std::uint64_t> PeekMinEpoch(std::span<const Candidate> request_reclaim_candidates) {
        std::optional<std::uint64_t> best;
        const auto consider = [&](std::uint64_t epoch) {
            if (!best || epoch < *best) {
                best = epoch;
            }
        };
        if (next_request_reclaim_ < request_reclaim_candidates.size()) {
            consider(request_reclaim_candidates[next_request_reclaim_].rank_epoch);
        }
        if (next_cached_) {
            consider(next_cached_->rank_epoch);
            return best;
        }
        for (GroupCursor& group : cursors_) {
            if (group.next_candidate < group.candidates.size()) {
                consider(group.Current().rank_epoch);
            } else if (!group.index_exhausted) {
                const auto epoch = peekEpoch(group);
                if (!epoch) {
                    group.index_exhausted = true;
                } else {
                    consider(*epoch);
                }
            }
        }
        if (next_aged_ < aged_.size()) {
            consider(aged_[next_aged_].first.rank_epoch);
        } else if (next_aged_distance_ > aged_floor_) {
            consider(aging_.cutoff_epoch);
        }
        if (!requeued_.empty()) {
            consider(requeued_.front().rank_epoch);
        }
        return best;
    }

    // Total strict order over every Candidate field: rank_epoch, aged_distance
    // (larger first), last_access_epoch, boundary_tier, position_rank,
    // group_id, and physical location. Written directly without std::tuple so
    // compilers inline the short-circuiting rank_epoch check into sort loops.
    static bool Before(const Candidate& lhs, const Candidate& rhs) noexcept {
        if (lhs.rank_epoch != rhs.rank_epoch) {
            return lhs.rank_epoch < rhs.rank_epoch;
        }
        if (lhs.aged_distance != rhs.aged_distance) {
            return lhs.aged_distance > rhs.aged_distance;
        }
        if (lhs.last_access_epoch != rhs.last_access_epoch) {
            return lhs.last_access_epoch < rhs.last_access_epoch;
        }
        if (lhs.boundary_tier != rhs.boundary_tier) {
            return lhs.boundary_tier < rhs.boundary_tier;
        }
        if (lhs.position_rank != rhs.position_rank) {
            return lhs.position_rank < rhs.position_rank;
        }
        if (lhs.group_id != rhs.group_id) {
            return lhs.group_id < rhs.group_id;
        }
        if (lhs.location.lcm_block_id != rhs.location.lcm_block_id) {
            return lhs.location.lcm_block_id < rhs.location.lcm_block_id;
        }
        return lhs.location.slot_index < rhs.location.slot_index;
    }

    // Every Candidate field is part of Before, so candidates with equal keys
    // are identical and the sorted sequence is unique: each way below reaches
    // the same one. An epoch loaded in physical order is often already in
    // policy order, or reversed (a prefix written into ascending pages leaves
    // from the suffix).
    static void Sort(std::vector<Candidate>& candidates) {
        std::vector<Candidate> scratch;
        Sort(candidates, scratch);
    }
    static void Sort(std::vector<Candidate>& candidates, std::vector<Candidate>& scratch) {
        if (std::ranges::is_sorted(candidates, BeforeOrder{})) {
            return;
        }
        if (std::ranges::is_sorted(candidates, AfterOrder{})) {
            std::ranges::reverse(candidates);
            return;
        }
        if (!radixSortLoadedEpoch(candidates, scratch)) {
            std::ranges::sort(candidates, BeforeOrder{});
        }
    }
    static void Sort(std::span<Candidate> candidates, std::vector<Candidate>& scratch) {
        if (std::ranges::is_sorted(candidates, BeforeOrder{})) {
            return;
        }
        if (std::ranges::is_sorted(candidates, AfterOrder{})) {
            std::ranges::reverse(candidates);
            return;
        }
        if (!radixSortLoadedEpoch(candidates, scratch)) {
            std::ranges::sort(candidates, BeforeOrder{});
        }
    }

    // Control returned from a PreScanUntil callback: continue scanning the
    // current group, skip the rest of the current group once its pool's
    // shortfall is closed, or stop the entire pre-scan once every pool fits.
    enum class PreScanAction { kContinue, kNextGroup, kFit };

    // Run the feasibility walk without policy reordering. Retain a bounded
    // prefix of raw epochs for the later policy walk, which still filters,
    // ranks and sorts them normally. Snapshots own policy metadata, never
    // blocks or sessions, and die with this planner. Impossible admissions
    // cannot retain the entire cache: the cap counts vector capacity, not
    // just live entries.
    template <typename EnoughCapacity, typename GroupNeeded>
    bool PreScanUntil(EnoughCapacity&& enough_capacity, GroupNeeded&& group_needed) {
        constexpr std::size_t kMaxRetainedEntries = 8192;
        std::size_t retained_entries = 0;
        std::vector<PrefixCacheIndex::EvictionCandidate> entries;
        for (GroupCursor& group : cursors_) {
            _assert(!group.started && group.snapshots.empty(), "pre-scan precedes candidate selection");
            if (!group_needed(group.group_id)) {
                continue;
            }
            const auto& index = groups_[group.group_id].Index();
            PrefixCacheIndex::EvictionCursor cursor;
            bool retaining = true;
            while (const auto epoch = index.PeekEvictionEpoch(pool_, cursor)) {
                entries.clear();
                index.NextEvictionEpoch(pool_, cursor, *epoch, entries);
                const auto outcome =
                    enough_capacity(group.group_id, std::span<const PrefixCacheIndex::EvictionCandidate>{entries});
                PreScanAction action = PreScanAction::kContinue;
                if constexpr (std::is_same_v<std::decay_t<decltype(outcome)>, PreScanAction>) {
                    action = outcome;
                } else {
                    action = outcome ? PreScanAction::kFit : PreScanAction::kContinue;
                }
                if (retaining && !entries.empty()) {
                    if (entries.capacity() <= kMaxRetainedEntries - retained_entries) {
                        retained_entries += entries.capacity();
                        group.snapshots.push_back(EpochSnapshot{*epoch, std::move(entries)});
                    } else {
                        retaining = false;
                    }
                }
                if (action == PreScanAction::kFit) return true;
                if (action == PreScanAction::kNextGroup) break;
            }
        }
        return false;
    }

    template <typename EnoughCapacity>
    bool PreScanUntil(EnoughCapacity&& enough_capacity) {
        return PreScanUntil(std::forward<EnoughCapacity>(enough_capacity), [](std::uint32_t) { return true; });
    }

    // Stop offering further candidates from `group_id` once its pool's
    // shortfall has been satisfied.
    void DisableGroup(std::uint32_t group_id) {
        for (GroupCursor& group : cursors_) {
            if (group.group_id == group_id) {
                group.next_candidate = group.candidates.size();
                group.index_exhausted = true;
                break;
            }
        }
        if (next_cached_ && next_cached_->group_id == group_id) {
            next_cached_.reset();
        }
    }

    // Stop offering aged State checkpoints once the shared pool's shortfall
    // has been satisfied.
    void DisableAging() {
        aging_ = CheckpointAging{};
        aged_floor_ = 0;
        next_aged_distance_ = 0;
        aged_.clear();
        next_aged_ = 0;
        requeued_.clear();
        if (next_cached_ && isState(next_cached_->group_id)) {
            next_cached_.reset();
        }
    }

    std::size_t ScannedCandidates() const { return scanned_candidates_; }
    std::size_t GroupScans() const {
        return static_cast<std::size_t>(
            std::ranges::count_if(cursors_, [](const auto& group) { return group.started; }));
    }
    bool GroupScanned(std::uint32_t group_id) const {
        for (const GroupCursor& group : cursors_) {
            if (group.group_id == group_id) {
                return group.started;
            }
        }
        return false;
    }

    // The parents the traversal empties, in the order it empties them: each
    // parent of a group that tracks them (PrefixCacheIndex::ParentEntries)
    // whose occupants are all entries empties at its newest child. A parent
    // with a child the traversal never offers, in use or protected, is left
    // out. Reads directly from each group's maintained eviction/parent order
    // without scanning the pool; pinned and partially-unpublished parents are
    // lazily suspended on discovery and restored via RAII callbacks.
    // Non-owning, like the traversal.
    class EmptiableParents {
    public:
        // cached marks the groups holding tracked index entries.
        EmptiableParents(const std::vector<CacheGroup>& groups, const std::vector<bool>& cached, const BlockPool& pool,
                         const LocationSet& protected_locations)
            : groups_{groups},
              pool_{pool},
              protected_locations_{protected_locations},
              scanned_groups_(groups.size(), false) {
            _assert(cached.size() == groups.size(), "every group has a cached flag");
            group_states_.reserve(groups.size());
            for (std::size_t i = 0; i < groups.size(); ++i) {
                if (!cached[i]) {
                    continue;
                }
                const auto group_id = static_cast<std::uint32_t>(i);
                const bool is_single = pool.Packing(group_id) == 1;
                GroupState state{.group_id = group_id, .is_single = is_single};
                if (is_single) {
                    state.single_cursor = groups[i].Index().MakeEvictionCursor(pool);
                    state.exhausted = !groups[i].Index().PeekEvictionEpoch(state.single_cursor).has_value();
                } else {
                    state.parent_cursor = groups[i].Index().MakeParentEvictionCursor(pool);
                    state.exhausted = !groups[i].Index().PeekParentEpoch(state.parent_cursor).has_value();
                }
                if (!state.exhausted) {
                    group_states_.push_back(std::move(state));
                }
            }
        }

        // Lower bound on the earliest parent's newest epoch without reading
        // parent slots; nullopt once no parent remains.
        std::optional<std::uint64_t> PeekEarliestEpoch() const {
            std::optional<std::uint64_t> best;
            const auto consider = [&](std::optional<std::uint64_t> epoch) {
                if (epoch && (!best || *epoch < *best)) {
                    best = epoch;
                }
            };
            if (!read_.empty()) {
                consider(read_.front().newest_access_epoch);
            }
            for (const GroupState& group : group_states_) {
                if (group.is_single && group.next_single < group.single_candidates.size()) {
                    consider(group.single_candidates[group.next_single].rank_epoch);
                } else if (!group.exhausted) {
                    consider(peekGroupCursor(group));
                }
            }
            return best;
        }

        // The earliest parent's children in candidate order; empty once no
        // parent is left.
        std::span<const Candidate> Earliest() { return EarliestUpTo(std::numeric_limits<std::uint64_t>::max()); }

        // The earliest parent's children in candidate order when it empties no
        // later than `max_epoch`; empty when none does, leaving later parents
        // unread.
        std::span<const Candidate> EarliestUpTo(std::uint64_t max_epoch) {
            current_source_.reset();
            while (true) {
                std::optional<std::uint64_t> best_loaded_epoch;
                if (!read_.empty() && read_.front().newest_access_epoch <= max_epoch) {
                    best_loaded_epoch = read_.front().newest_access_epoch;
                }
                for (const GroupState& group : group_states_) {
                    if (group.is_single && group.next_single < group.single_candidates.size()) {
                        const std::uint64_t epoch = group.single_candidates[group.next_single].rank_epoch;
                        if (epoch <= max_epoch && (!best_loaded_epoch || epoch < *best_loaded_epoch)) {
                            best_loaded_epoch = epoch;
                        }
                    }
                }

                // Every unread group whose next epoch is <= load_limit must be
                // loaded before applying tie-breaks at that epoch.
                const std::uint64_t load_limit = best_loaded_epoch ? *best_loaded_epoch : max_epoch;
                GroupState* next_to_load = nullptr;
                std::optional<std::uint64_t> first_unread_epoch;
                std::optional<std::uint64_t> second_unread_epoch;
                for (GroupState& group : group_states_) {
                    if (group.exhausted) {
                        continue;
                    }
                    if (group.is_single && group.next_single < group.single_candidates.size()) {
                        continue;
                    }
                    const auto epoch = peekGroupCursor(group);
                    if (!epoch) {
                        group.exhausted = true;
                        continue;
                    }
                    if (*epoch > load_limit) {
                        continue;
                    }
                    if (!first_unread_epoch || *epoch < *first_unread_epoch) {
                        second_unread_epoch = first_unread_epoch;
                        first_unread_epoch = epoch;
                        next_to_load = &group;
                    } else if (!second_unread_epoch || *epoch < *second_unread_epoch) {
                        second_unread_epoch = epoch;
                    }
                }
                if (next_to_load != nullptr) {
                    const std::uint64_t step_limit =
                        second_unread_epoch ? std::min(load_limit, *second_unread_epoch) : load_limit;
                    loadGroupEpoch(*next_to_load, step_limit);
                    continue;
                }

                if (!best_loaded_epoch) {
                    return {};
                }
                const Candidate* best_child = nullptr;
                std::size_t best_source = group_states_.size();  // sentinel for read_
                if (!read_.empty() && read_.front().newest_access_epoch == *best_loaded_epoch) {
                    best_child = &children_pool_[read_.front().first + read_.front().count - 1];
                }
                for (std::size_t idx = 0; idx < group_states_.size(); ++idx) {
                    const GroupState& group = group_states_[idx];
                    if (!group.is_single || group.next_single >= group.single_candidates.size()) {
                        continue;
                    }
                    const Candidate& candidate = group.single_candidates[group.next_single];
                    if (candidate.rank_epoch == *best_loaded_epoch &&
                        (best_child == nullptr || Before(candidate, *best_child))) {
                        best_child = &candidate;
                        best_source = idx;
                    }
                }
                _assert(best_child != nullptr, "a loaded parent exists at best_loaded_epoch");
                current_source_ = best_source;
                if (best_source < group_states_.size()) {
                    const GroupState& group = group_states_[best_source];
                    return std::span<const Candidate>{&group.single_candidates[group.next_single], 1};
                }
                return std::span<const Candidate>{children_pool_.data() + read_.front().first, read_.front().count};
            }
        }

        // Takes the parent Earliest returned out of the order.
        void PopEarliest() {
            _assert(current_source_.has_value(), "Earliest read the parent it pops");
            const std::size_t source = *std::exchange(current_source_, std::nullopt);
            if (source < group_states_.size()) {
                ++group_states_[source].next_single;
            } else {
                _assert(!read_.empty(), "Earliest read the parent it pops");
                std::ranges::pop_heap(read_, ReadEmptiesLater{children_pool_});
                read_.pop_back();
            }
        }

        std::size_t ScannedCandidates() const { return scanned_candidates_; }
        bool ScannedGroup(std::size_t group_id) const { return scanned_groups_[group_id]; }

        // Suspends pinned entries discovered while scanning packed parents from
        // available_order. Must be called after any live EvictionCursor over
        // `pool_` is gone.
        void SuspendDiscoveredPins() noexcept {
            for (const auto& [group_id, location] : discovered_pins_) {
                groups_[group_id].Index().SuspendPinnedAt(pool_, location);
            }
            discovered_pins_.clear();
        }

    private:
        struct GroupState {
            std::uint32_t group_id{0};
            bool is_single{false};
            bool exhausted{false};
            PrefixCacheIndex::EvictionCursor single_cursor;
            PrefixCacheIndex::ParentEvictionCursor parent_cursor;
            std::vector<Candidate> single_candidates;
            std::size_t next_single{0};
        };

        // A packed parent read, with its sorted children in `children_pool_[first .. first + count)`.
        struct ReadParent {
            std::uint64_t newest_access_epoch{0};
            std::size_t first{0};
            std::size_t count{0};
        };

        // Min-heap comparator over read packed parents: earliest newest_access_epoch
        // first, ties broken by newest child in `Before` order.
        struct ReadEmptiesLater {
            const std::vector<Candidate>& pool;
            bool operator()(const ReadParent& lhs, const ReadParent& rhs) const {
                if (lhs.newest_access_epoch != rhs.newest_access_epoch) {
                    return lhs.newest_access_epoch > rhs.newest_access_epoch;
                }
                return Before(pool[rhs.first + rhs.count - 1], pool[lhs.first + lhs.count - 1]);
            }
        };

        std::optional<std::uint64_t> peekGroupCursor(const GroupState& group) const {
            if (group.is_single) {
                return groups_[group.group_id].Index().PeekEvictionEpoch(group.single_cursor);
            }
            return groups_[group.group_id].Index().PeekParentEpoch(group.parent_cursor);
        }

        void loadGroupEpoch(GroupState& group, std::uint64_t step_limit) {
            scanned_groups_[group.group_id] = true;
            const CacheGroup& cache_group = groups_[group.group_id];
            if (group.is_single) {
                single_scratch_.clear();
                if (!cache_group.Index().NextEvictionEpoch(pool_, group.single_cursor, step_limit, single_scratch_)) {
                    if (!cache_group.Index().PeekEvictionEpoch(group.single_cursor)) {
                        group.exhausted = true;
                    }
                    return;
                }
                group.single_candidates.clear();
                group.next_single = 0;
                group.single_candidates.reserve(single_scratch_.size());
                const GroupRanking ranking = groupRanking(cache_group);
                for (const auto& entry : single_scratch_) {
                    if (protected_locations_.contains(entry.location)) {
                        continue;
                    }
                    group.single_candidates.push_back(
                        makeCandidate(group.group_id, ranking, entry.location, &entry.metadata));
                }
                if (!group.single_candidates.empty()) {
                    scanned_candidates_ += group.single_candidates.size();
                    Sort(group.single_candidates, sort_scratch_);
                }
                return;
            }
            parent_candidates_scratch_.clear();
            parent_slices_scratch_.clear();
            const std::optional<std::uint64_t> loaded_epoch =
                cache_group.Index().NextParentEpoch(pool_, group.parent_cursor, step_limit, parent_candidates_scratch_,
                                                    parent_slices_scratch_, discovered_pins_);
            if (!loaded_epoch) {
                if (!cache_group.Index().PeekParentEpoch(group.parent_cursor)) {
                    group.exhausted = true;
                }
                return;
            }
            const GroupRanking ranking = groupRanking(cache_group);
            const bool has_protected = !protected_locations_.empty();
            children_pool_.reserve(children_pool_.size() + parent_candidates_scratch_.size());
            for (const PrefixCacheIndex::ParentCandidateSlice& slice : parent_slices_scratch_) {
                if (has_protected) {
                    bool offered = true;
                    for (std::size_t k = 0; k < slice.count; ++k) {
                        if (protected_locations_.contains(parent_candidates_scratch_[slice.first + k].location)) {
                            offered = false;
                            break;
                        }
                    }
                    if (!offered) {
                        continue;
                    }
                }
                const std::size_t first = children_pool_.size();
                for (std::size_t k = 0; k < slice.count; ++k) {
                    const auto& entry = parent_candidates_scratch_[slice.first + k];
                    children_pool_.push_back(makeCandidate(group.group_id, ranking, entry.location, &entry.metadata));
                }
                Sort(std::span<Candidate>{children_pool_.data() + first, slice.count}, sort_scratch_);
                _assert(children_pool_.back().rank_epoch == *loaded_epoch,
                        "a parent's newest child ranks at the parent's newest epoch");
                scanned_candidates_ += slice.count;
                read_.push_back(ReadParent{.newest_access_epoch = *loaded_epoch, .first = first, .count = slice.count});
                std::ranges::push_heap(read_, ReadEmptiesLater{children_pool_});
            }
        }

        const std::vector<CacheGroup>& groups_;
        const BlockPool& pool_;
        const LocationSet& protected_locations_;
        std::vector<GroupState> group_states_;
        std::vector<ReadParent> read_;
        std::vector<Candidate> children_pool_;
        std::optional<std::size_t> current_source_;
        std::vector<PrefixCacheIndex::EvictionCandidate> single_scratch_;
        std::vector<Candidate> sort_scratch_;
        std::vector<PrefixCacheIndex::EvictionCandidate> parent_candidates_scratch_;
        std::vector<PrefixCacheIndex::ParentCandidateSlice> parent_slices_scratch_;
        std::vector<bool> scanned_groups_;
        std::size_t scanned_candidates_{0};
        std::vector<std::pair<std::uint32_t, CacheBlockLocation>> discovered_pins_;
    };

private:
    // A request release can precede the cache; never inspect a newer epoch.
    template <typename IsSelected>
    std::optional<Candidate> nextCached(std::uint64_t max_rank_epoch, const LocationSet& protected_locations,
                                        const LocationSet& request_reclaim_locations, const IsSelected& is_selected) {
        while (true) {
            const Candidate* best = nullptr;
            GroupCursor* best_group = nullptr;
            enum class Source { kGroup, kAged, kRequeued } source{Source::kGroup};
            const auto consider = [&](const Candidate& candidate, Source from, GroupCursor* group) {
                if (candidate.rank_epoch <= max_rank_epoch && (best == nullptr || Before(candidate, *best))) {
                    best = &candidate;
                    source = from;
                    best_group = group;
                }
            };
            GroupCursor* next_group = nullptr;
            std::optional<std::uint64_t> next_epoch;
            for (GroupCursor& group : cursors_) {
                if (group.next_candidate < group.candidates.size()) {
                    consider(group.Current(), Source::kGroup, &group);
                } else if (!group.index_exhausted) {
                    const auto epoch = peekEpoch(group);
                    if (!epoch) {
                        group.index_exhausted = true;
                    } else if (*epoch <= max_rank_epoch && (!next_epoch || *epoch < *next_epoch)) {
                        next_epoch = epoch;
                        next_group = &group;
                    }
                }
            }
            if (next_aged_ < aged_.size()) {
                consider(aged_[next_aged_].first, Source::kAged, nullptr);
            }
            if (!requeued_.empty()) {
                consider(requeued_.front(), Source::kRequeued, nullptr);
            }
            // Read complete equal epochs before applying policy tie-breaks.
            if (next_group != nullptr && (best == nullptr || *next_epoch <= best->rank_epoch)) {
                loadEpoch(*next_group, *next_epoch, protected_locations, request_reclaim_locations);
                continue;
            }
            // Each distance's aged checkpoints are read once those of every
            // larger distance are gone.
            if (next_aged_distance_ > aged_floor_ && aging_.cutoff_epoch <= max_rank_epoch &&
                (best == nullptr || best->rank_epoch > aging_.cutoff_epoch ||
                 (best->rank_epoch == aging_.cutoff_epoch && best->aged_distance < next_aged_distance_))) {
                loadAgedDistance(protected_locations, request_reclaim_locations);
                continue;
            }
            if (best == nullptr) {
                return std::nullopt;
            }
            switch (source) {
                case Source::kGroup:
                    return best_group->candidates[best_group->next_candidate++];
                case Source::kRequeued: {
                    std::ranges::pop_heap(requeued_, AfterOrder{});
                    const Candidate candidate = requeued_.back();
                    requeued_.pop_back();
                    return candidate;
                }
                case Source::kAged: {
                    const auto [candidate, hash] = aged_[next_aged_++];
                    // Descendants the plan took can bring this within the leaf distance.
                    if (aging_.tree->StaysAged(*hash, aging_.tier, [&](const ContentHash& descendant) {
                            return checkpointRemoved(descendant, is_selected);
                        })) {
                        return candidate;
                    }
                    Candidate own_rank = candidate;
                    own_rank.rank_epoch = own_rank.last_access_epoch;
                    own_rank.aged_distance = 0;
                    requeued_.push_back(own_rank);
                    std::ranges::push_heap(requeued_, AfterOrder{});
                    continue;
                }
            }
        }
    }

    // A checkpoint becomes incomplete when any State group's entry leaves.
    // Query the selected blocks directly instead of mirroring them in a hash counter.
    template <typename IsSelected>
    bool checkpointRemoved(const ContentHash& hash, const IsSelected& is_selected) const {
        CacheKey key{.content_hash = hash};
        for (const CacheGroup& group : groups_) {
            if (group.Spec().attn_kind != AttnKind::kState) continue;
            key.group_id = group.Id();
            const auto entry = group.Index().Inspect(pool_, key);
            if (entry && is_selected(entry->location)) return true;
        }
        return false;
    }

    // Stateless comparator functors so std::ranges algorithms inline Before()
    // instead of dispatching through a function pointer.
    struct BeforeOrder {
        bool operator()(const Candidate& lhs, const Candidate& rhs) const noexcept { return Before(lhs, rhs); }
    };
    struct AfterOrder {
        bool operator()(const Candidate& lhs, const Candidate& rhs) const noexcept { return Before(rhs, lhs); }
    };

    // The Before() fields before (boundary_tier, position_rank): the
    // radix path of Sort requires every candidate to share them.
    static std::tuple<std::uint64_t, std::int32_t, std::uint64_t> rankPrefix(const Candidate& candidate) noexcept {
        return std::tuple{candidate.rank_epoch, candidate.aged_distance, candidate.last_access_epoch};
    }

    // A stable LSD radix sort by (boundary_tier, position_rank) for
    // candidates that share every Before() field before those (rankPrefix)
    // and the group, and arrive in strictly increasing location order, as an
    // epoch read from one index does: the location tie-break then holds
    // without comparing it. False, leaving the candidates untouched, otherwise.
    template <typename Container>
    static bool radixSortLoadedEpoch(Container& candidates, std::vector<Candidate>& scratch) {
        // Smaller sets sort faster by comparison than by clearing the digit counts.
        constexpr std::size_t kMinRadixSortSize = 256;
        constexpr int kDigitBits = 11;
        if (candidates.size() < kMinRadixSortSize) {
            return false;
        }
        // The tier, then the rank with its sign bit flipped: order-preserving
        // for a rank within int32, as one from a logical block index is.
        const auto rank_key = [](const Candidate& candidate) {
            return static_cast<std::uint64_t>(candidate.boundary_tier) << 32 |
                   (static_cast<std::uint32_t>(candidate.position_rank) ^ 0x80000000U);
        };
        const Candidate& first = candidates.front();
        if (!std::in_range<std::int32_t>(first.position_rank)) {
            return false;
        }
        const auto shared_prefix = rankPrefix(first);
        std::uint64_t lowest = rank_key(first);
        std::uint64_t highest = lowest;
        for (std::size_t i = 1; i < candidates.size(); ++i) {
            const Candidate& candidate = candidates[i];
            const CacheBlockLocation previous = candidates[i - 1].location;
            if (rankPrefix(candidate) != shared_prefix || candidate.group_id != first.group_id ||
                !std::in_range<std::int32_t>(candidate.position_rank) ||
                std::pair{previous.lcm_block_id, previous.slot_index} >=
                    std::pair{candidate.location.lcm_block_id, candidate.location.slot_index}) {
                return false;
            }
            lowest = std::min(lowest, rank_key(candidate));
            highest = std::max(highest, rank_key(candidate));
        }
        scratch.resize(candidates.size());
        const int width = std::bit_width(highest - lowest);
        std::array<std::size_t, (1U << kDigitBits) + 1> starts;
        if constexpr (std::is_same_v<Container, std::vector<Candidate>>) {
            for (int shift = 0; shift < width; shift += kDigitBits) {
                const std::uint64_t mask = (std::uint64_t{1} << std::min(kDigitBits, width - shift)) - 1;
                const auto digit = [&](const Candidate& candidate) {
                    return static_cast<std::size_t>((rank_key(candidate) - lowest) >> shift & mask);
                };
                std::fill_n(starts.begin(), mask + 2, 0);
                for (const Candidate& candidate : candidates) {
                    ++starts[digit(candidate) + 1];
                }
                std::partial_sum(starts.begin(), starts.begin() + static_cast<std::ptrdiff_t>(mask + 2),
                                 starts.begin());
                for (const Candidate& candidate : candidates) {
                    scratch[starts[digit(candidate)]++] = candidate;
                }
                candidates.swap(scratch);
            }
        } else {
            std::span<Candidate> src = candidates;
            std::span<Candidate> dst = scratch;
            for (int shift = 0; shift < width; shift += kDigitBits) {
                const std::uint64_t mask = (std::uint64_t{1} << std::min(kDigitBits, width - shift)) - 1;
                const auto digit = [&](const Candidate& candidate) {
                    return static_cast<std::size_t>((rank_key(candidate) - lowest) >> shift & mask);
                };
                std::fill_n(starts.begin(), mask + 2, 0);
                for (const Candidate& candidate : src) {
                    ++starts[digit(candidate) + 1];
                }
                std::partial_sum(starts.begin(), starts.begin() + static_cast<std::ptrdiff_t>(mask + 2),
                                 starts.begin());
                for (const Candidate& candidate : src) {
                    dst[starts[digit(candidate)]++] = candidate;
                }
                std::swap(src, dst);
            }
            if (src.data() != candidates.data()) {
                std::ranges::copy(src, candidates.begin());
            }
        }
        return true;
    }

    static bool excluded(CacheBlockLocation location, const LocationSet& protected_locations,
                         const LocationSet& request_reclaim_locations) {
        return protected_locations.contains(location) || request_reclaim_locations.contains(location);
    }

    // The group facts a candidate's rank depends on, read once per epoch.
    struct GroupRanking {
        // The group is prefix-closed.
        bool closed;
        // A sliding group's sink: its leading logical blocks
        // (GroupAllocator::KeptHeadBlocks), and whether it has one at all.
        std::int32_t sink_blocks;
        bool has_sink;
    };
    static GroupRanking groupRanking(const CacheGroup& group) {
        return GroupRanking{.closed = group.Matcher().IsPrefixClosed(),
                            .sink_blocks = group.Allocator().KeptHeadBlocks(),
                            .has_sink = group.Spec().sink_tokens > 0};
    }

    // `metadata` is the entry's, null when no entry is at `location`.
    static Candidate makeCandidate(std::uint32_t group_id, const GroupRanking& ranking, CacheBlockLocation location,
                                   const PrefixCacheIndex::EvictionMetadata* metadata) {
        Candidate candidate{.last_access_epoch = metadata ? metadata->last_access_epoch : 0,
                            .location = location,
                            .group_id = group_id};
        candidate.rank_epoch = candidate.last_access_epoch;
        const std::int32_t position = metadata ? metadata->logical_block_index : -1;
        const CacheBoundaryKind kind = metadata ? metadata->boundary_kind : CacheBoundaryKind::kChunk;
        const bool closed = ranking.closed;
        const bool sink = position >= 0 && position < ranking.sink_blocks;
        const bool probationary = !sink && !closed && kind == CacheBoundaryKind::kChunk &&
                                  !(metadata && metadata->was_acquired) && position >= 0;
        if (candidate.last_access_epoch != 0 || sink) {
            candidate.boundary_tier = sink ? BoundaryTier::kSink
                                      : probationary
                                          ? BoundaryTier::kProbationary
                                          : (closed ? BoundaryTier::kClosedPrefix : BoundaryTier::kEstablished);
        }
        if (probationary || (!closed && ranking.has_sink)) {
            candidate.position_rank = position;
        } else if (closed && position >= 0) {
            candidate.position_rank = -static_cast<std::int64_t>(position);
        }
        return candidate;
    }

    bool isState(std::uint32_t group_id) const { return groups_[group_id].Spec().attn_kind == AttnKind::kState; }

    // Whether an entry ranks among the aged checkpoints instead of its epoch.
    bool aged(std::uint32_t group_id, const PrefixCacheIndex::EvictionCandidate& entry) const {
        if (aging_.tree == nullptr || !isState(group_id) || entry.metadata.last_access_epoch < aging_.cutoff_epoch) {
            return false;
        }
        const std::optional<CacheKey> key = groups_[group_id].Index().KeyOf(pool_, entry.location);
        return key && aging_.tree->AgedDistance(key->content_hash, aging_.tier) != 0;
    }

    struct EpochSnapshot {
        std::uint64_t epoch;
        std::vector<PrefixCacheIndex::EvictionCandidate> entries;
    };

    struct GroupCursor {
        explicit GroupCursor(std::uint32_t id) : group_id{id} {}
        const Candidate& Current() const { return candidates[next_candidate]; }

        std::uint32_t group_id;
        bool index_exhausted{false};
        bool started{false};
        PrefixCacheIndex::EvictionCursor index_cursor;
        std::vector<Candidate> candidates;
        std::size_t next_candidate{0};
        std::vector<EpochSnapshot> snapshots;
        std::size_t next_snapshot{0};
    };

    std::optional<std::uint64_t> peekEpoch(GroupCursor& group) const {
        if (group.next_snapshot < group.snapshots.size()) return group.snapshots[group.next_snapshot].epoch;
        return groups_[group.group_id].Index().PeekEvictionEpoch(pool_, group.index_cursor);
    }

    void loadEpoch(GroupCursor& group, std::uint64_t epoch, const LocationSet& protected_locations,
                   const LocationSet& request_reclaim_locations) {
        group.started = true;
        group.candidates.clear();
        group.next_candidate = 0;
        epoch_scratch_.clear();
        const auto& index = groups_[group.group_id].Index();
        if (group.next_snapshot < group.snapshots.size()) {
            auto& snapshot = group.snapshots[group.next_snapshot++];
            _assert(snapshot.epoch == epoch, "the replay preserves complete epoch order");
            epoch_scratch_ = std::move(snapshot.entries);
            if (group.next_snapshot == group.snapshots.size()) {
                index.SeekAfterEvictionEpoch(pool_, group.index_cursor, epoch);
            }
        } else {
            index.NextEvictionEpoch(pool_, group.index_cursor, epoch, epoch_scratch_);
        }
        scanned_candidates_ += epoch_scratch_.size();
        group.candidates.reserve(epoch_scratch_.size());
        const GroupRanking ranking = groupRanking(groups_[group.group_id]);
        for (const auto& entry : epoch_scratch_) {
            if (excluded(entry.location, protected_locations, request_reclaim_locations) ||
                aged(group.group_id, entry)) {
                continue;
            }
            group.candidates.push_back(makeCandidate(group.group_id, ranking, entry.location, &entry.metadata));
        }
        Sort(group.candidates, sort_scratch_);
    }

    // The unpinned State entries of the next distance's aged checkpoints,
    // as loadEpoch skips them.
    void loadAgedDistance(const LocationSet& protected_locations, const LocationSet& request_reclaim_locations) {
        const std::int32_t distance = next_aged_distance_--;
        aged_.clear();
        next_aged_ = 0;
        aging_.tree->ForEachAged(aging_.tier, distance, [&](const ContentHash& hash) {
            for (std::uint32_t group_id = 0; group_id < groups_.size(); ++group_id) {
                if (!isState(group_id)) {
                    continue;
                }
                const auto entry = groups_[group_id].Index().Inspect(
                    pool_, CacheKey{.group_id = groups_[group_id].Id(), .content_hash = hash});
                if (!entry || entry->pinned ||
                    excluded(entry->location, protected_locations, request_reclaim_locations) ||
                    entry->metadata.eviction.last_access_epoch < aging_.cutoff_epoch) {
                    continue;
                }
                Candidate candidate = makeCandidate(group_id, groupRanking(groups_[group_id]), entry->location,
                                                    &entry->metadata.eviction);
                candidate.rank_epoch = aging_.cutoff_epoch;
                candidate.aged_distance = distance;
                aged_.emplace_back(candidate, &hash);
            }
        });
        scanned_candidates_ += aged_.size();
        std::ranges::sort(aged_,
                          [](const auto& lhs, const auto& rhs) noexcept { return Before(lhs.first, rhs.first); });
    }

    const std::vector<CacheGroup>& groups_;
    const BlockPool& pool_;
    CheckpointAging aging_;
    std::optional<Candidate> next_cached_;
    std::size_t next_request_reclaim_{0};
    std::vector<GroupCursor> cursors_;
    std::vector<PrefixCacheIndex::EvictionCandidate> epoch_scratch_;
    // The other buffer of a loaded epoch's radix sort (Sort).
    std::vector<Candidate> sort_scratch_;
    std::int32_t aged_floor_;
    // The aged candidates of the distance being read, and the next distance
    // to read (the leaf distance once every aged distance was read).
    std::vector<std::pair<Candidate, const ContentHash*>> aged_;
    std::size_t next_aged_{0};
    std::int32_t next_aged_distance_;
    // Aged candidates that became leaves within the plan, at their own epoch.
    std::vector<Candidate> requeued_;
    std::size_t scanned_candidates_{0};
};

}  // namespace tokenspeed
