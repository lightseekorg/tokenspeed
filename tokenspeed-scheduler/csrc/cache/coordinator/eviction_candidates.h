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
    enum class BoundaryTier : std::uint8_t {
        kUncached = 0,
        kProbationary = 1,
        kEstablished = 2,
        kClosedPrefix = 3,
        kSink = 4,
    };

    struct Candidate {
        std::uint64_t last_access_epoch{0};
        std::int64_t position_rank{0};
        CacheBlockLocation location;
        std::uint32_t group_id{0};
        BoundaryTier boundary_tier{BoundaryTier::kUncached};
        // The epoch the candidate ranks at, and its distance when aged.
        std::uint64_t rank_epoch{0};
        std::int32_t aged_distance{0};
        // SLRU tier on tiers with SLRU enabled: 0 = Probationary, 1 = Protected.
        std::uint8_t slru_tier{0};

        PrefixCacheIndex::EvictionRank Rank() const noexcept { return {.slru_tier = slru_tier, .epoch = rank_epoch}; }
    };

    CacheEvictionCandidates(const std::vector<CacheGroup>& groups, const BlockPool& pool, CheckpointAging aging)
        : CacheEvictionCandidates(groups, pool, aging, TraversalKind::kDefault) {}

    // Host SLRU leaf-only traversal: prefix-closed groups iterate only current
    // Host leaves (O(log N) without scanning interior ancestors), while
    // non-closed groups iterate all available entries.
    static CacheEvictionCandidates ForHostLeaves(const std::vector<CacheGroup>& groups, const BlockPool& pool,
                                                 CheckpointAging aging) {
        return CacheEvictionCandidates(groups, pool, aging, TraversalKind::kHostLeaves);
    }

    // Unaged repair-scan traversal: streams entries (including interior blocks
    // and non-closed groups) lazily in exact Before() tie order when the tier
    // maintains an SLRU tie-order index, so SeekAfterCandidate seeks in O(log N)
    // and bounded ticks visit only O(budget) entries.
    static CacheEvictionCandidates ForRepairScan(const std::vector<CacheGroup>& groups, const BlockPool& pool) {
        return CacheEvictionCandidates(groups, pool, CheckpointAging{}, TraversalKind::kRepairScan);
    }
    static CacheEvictionCandidates ForRepairScan(const std::vector<CacheGroup>& groups,
                                                 std::span<const std::uint32_t> group_ids, const BlockPool& pool) {
        return CacheEvictionCandidates(groups, group_ids, pool, CheckpointAging{}, TraversalKind::kRepairScan);
    }

    // Traversal restricted to `group_ids`. Pass an empty CheckpointAging when
    // no State group is included.
    CacheEvictionCandidates(const std::vector<CacheGroup>& groups, std::span<const std::uint32_t> group_ids,
                            const BlockPool& pool, CheckpointAging aging)
        : CacheEvictionCandidates(groups, group_ids, pool, aging, TraversalKind::kDefault) {}

    static Candidate MakeCandidate(const CacheGroup& group, CacheBlockLocation location,
                                   const std::optional<PrefixCacheIndex::CachedBlockMetadata>& metadata) {
        return makeCandidate(group.Id(), groupRanking(group), location, metadata ? &metadata->eviction : nullptr);
    }
    // An entry ranked as an epoch traversal of its group ranks it.
    static Candidate MakeCandidate(const CacheGroup& group, const PrefixCacheIndex::EvictionCandidate& entry) {
        return makeCandidate(group.Id(), groupRanking(group), entry.location, &entry.metadata);
    }

    // Start each group's index traversal strictly after `rank` (in O(log N)
    // per group). Must be called on a fresh unaged traversal before Next().
    void SeekAfterRank(PrefixCacheIndex::EvictionRank rank) {
        _assert(!next_cached_ && aging_.tree == nullptr, "SeekAfterRank requires a fresh unaged traversal");
        resume_after_.reset();
        index_order_split_.reset();
        for (std::size_t i = 0; i < cursors_.size(); ++i) {
            GroupCursor& group = cursors_[i];
            _assert(!group.started && group.snapshots.empty(), "SeekAfterRank precedes candidate selection");
            if (group.stream_mode == StreamMode::kHostLeaf) [[unlikely]] {
                groups_[group.group_id].Index().SeekAfterHostLeafEvictionRank(pool_, leaf_cursors_[i], rank);
            } else if (group.stream_mode == StreamMode::kTieOrder) [[unlikely]] {
                groups_[group.group_id].Index().SeekAfterTieOrderRank(pool_, tie_cursors_[i], rank);
            } else {
                groups_[group.group_id].Index().SeekAfterEvictionRank(pool_, group.index_cursor, rank);
            }
        }
    }

    // For a non-SLRU repair scan, returns the lowest group id switched to
    // `StreamMode::kIndexOrder` at `rank` (if any), so a resumed scan keeps
    // those groups in index order even if the tick ended on a normally sorted
    // candidate in a lower group or the oversized group shrunk below the cap.
    std::optional<std::uint32_t> IndexOrderStartGroupForRank(PrefixCacheIndex::EvictionRank rank) const noexcept {
        if (index_order_split_ && index_order_split_->first == rank) {
            return index_order_split_->second;
        }
        return std::nullopt;
    }

    // Start an unaged traversal strictly after `candidate` in `Before()` order,
    // resuming within `candidate.Rank()` so a single rank larger than a scan
    // budget is never skipped. Must be called on a fresh unaged traversal.
    void SeekAfterCandidate(const Candidate& candidate, std::optional<std::uint32_t> index_order_start_group) {
        _assert(!next_cached_ && aging_.tree == nullptr, "SeekAfterCandidate requires a fresh unaged traversal");
        _assert(candidate.aged_distance == 0 && candidate.rank_epoch == candidate.last_access_epoch,
                "SeekAfterCandidate requires an unaged candidate");
        resume_after_ = candidate;
        const PrefixCacheIndex::EvictionRank rank = candidate.Rank();
        const bool index_order_candidate = traversal_kind_ == TraversalKind::kRepairScan &&
                                           candidate.boundary_tier == BoundaryTier::kSink &&
                                           candidate.position_rank == std::numeric_limits<std::int64_t>::max();
        std::optional<std::uint32_t> effective_index_order_start =
            traversal_kind_ == TraversalKind::kRepairScan ? index_order_start_group : std::nullopt;
        if (index_order_candidate) {
            effective_index_order_start = effective_index_order_start
                                              ? std::min(*effective_index_order_start, candidate.group_id)
                                              : candidate.group_id;
        }
        if (effective_index_order_start) {
            index_order_split_ = {rank, *effective_index_order_start};
        } else {
            index_order_split_.reset();
        }
        for (std::size_t i = 0; i < cursors_.size(); ++i) {
            GroupCursor& group = cursors_[i];
            _assert(!group.started && group.snapshots.empty(), "SeekAfterCandidate precedes candidate selection");
            if (group.stream_mode == StreamMode::kTieOrder) [[unlikely]] {
                _assert(std::in_range<std::int32_t>(candidate.position_rank),
                        "indexed candidate position_rank must fit int32");
                const auto pos = static_cast<std::int32_t>(candidate.position_rank);
                const auto bt = static_cast<std::uint8_t>(candidate.boundary_tier);
                if (group.group_id < candidate.group_id) {
                    groups_[group.group_id].Index().SeekToTieOrderKey(
                        pool_, tie_cursors_[i], rank.slru_tier,
                        PrefixCacheIndex::EvictionTieKey{
                            .last_access_epoch = rank.epoch,
                            .boundary_tier = bt,
                            .position_rank = pos,
                            .lcm_block_id = std::numeric_limits<std::int32_t>::max(),
                            .slot_index = std::numeric_limits<std::int32_t>::max(),
                        },
                        /*inclusive=*/false);
                } else if (group.group_id == candidate.group_id) {
                    groups_[group.group_id].Index().SeekToTieOrderKey(
                        pool_, tie_cursors_[i], rank.slru_tier,
                        PrefixCacheIndex::EvictionTieKey{
                            .last_access_epoch = rank.epoch,
                            .boundary_tier = bt,
                            .position_rank = pos,
                            .lcm_block_id = candidate.location.lcm_block_id,
                            .slot_index = candidate.location.slot_index,
                        },
                        /*inclusive=*/false);
                } else {
                    groups_[group.group_id].Index().SeekToTieOrderKey(
                        pool_, tie_cursors_[i], rank.slru_tier,
                        PrefixCacheIndex::EvictionTieKey{
                            .last_access_epoch = rank.epoch,
                            .boundary_tier = bt,
                            .position_rank = pos,
                            .lcm_block_id = std::numeric_limits<std::int32_t>::min(),
                            .slot_index = std::numeric_limits<std::int32_t>::min(),
                        },
                        /*inclusive=*/true);
                }
            } else if (effective_index_order_start && !groups_[group.group_id].Index().SlruEnabled(pool_))
                [[unlikely]] {
                if (index_order_candidate) {
                    if (group.group_id < candidate.group_id) {
                        groups_[group.group_id].Index().SeekAfterEvictionRank(pool_, group.index_cursor, rank);
                    } else if (group.group_id == candidate.group_id) {
                        group.stream_mode = StreamMode::kIndexOrder;
                        group.index_order_rank = rank;
                        groups_[group.group_id].Index().SeekToEvictionKey(pool_, group.index_cursor, rank.epoch,
                                                                          candidate.location, /*inclusive=*/false);
                    } else {
                        group.stream_mode = StreamMode::kIndexOrder;
                        group.index_order_rank = rank;
                        groups_[group.group_id].Index().SeekToEvictionRank(pool_, group.index_cursor, rank);
                    }
                } else if (group.group_id >= *effective_index_order_start) {
                    group.stream_mode = StreamMode::kIndexOrder;
                    group.index_order_rank = rank;
                    groups_[group.group_id].Index().SeekToEvictionRank(pool_, group.index_cursor, rank);
                } else {
                    groups_[group.group_id].Index().SeekToEvictionRank(pool_, group.index_cursor, rank);
                }
            } else if (group.stream_mode == StreamMode::kHostLeaf) [[unlikely]] {
                groups_[group.group_id].Index().SeekToHostLeafEvictionRank(pool_, leaf_cursors_[i], rank);
            } else {
                groups_[group.group_id].Index().SeekToEvictionRank(pool_, group.index_cursor, rank);
            }
        }
    }

    // Merge the caller's sorted request releases with the cache traversal.
    // Filters and selected-block membership are read for this call only.
    template <typename IsSelected>
    std::optional<Candidate> Next(std::span<const Candidate> request_reclaim_candidates,
                                  const LocationSet& protected_locations, const LocationSet& request_reclaim_locations,
                                  const IsSelected& is_selected) {
        return NextUpToRank(
            PrefixCacheIndex::EvictionRank{.slru_tier = 1, .epoch = std::numeric_limits<std::uint64_t>::max()},
            request_reclaim_candidates, protected_locations, request_reclaim_locations, is_selected);
    }

    // Next candidate whose rank_epoch does not exceed `max_rank_epoch` (tier 0);
    // nullopt when every remaining source ranks strictly later, without
    // loading epochs past `max_rank_epoch`.
    template <typename IsSelected>
    std::optional<Candidate> NextUpTo(std::uint64_t max_rank_epoch,
                                      std::span<const Candidate> request_reclaim_candidates,
                                      const LocationSet& protected_locations,
                                      const LocationSet& request_reclaim_locations, const IsSelected& is_selected) {
        return NextUpToRank(PrefixCacheIndex::EvictionRank{.slru_tier = 0, .epoch = max_rank_epoch},
                            request_reclaim_candidates, protected_locations, request_reclaim_locations, is_selected);
    }

    // Next candidate whose (slru_tier, rank_epoch) does not exceed `max_rank`.
    template <typename IsSelected>
    std::optional<Candidate> NextUpToRank(PrefixCacheIndex::EvictionRank max_rank,
                                          std::span<const Candidate> request_reclaim_candidates,
                                          const LocationSet& protected_locations,
                                          const LocationSet& request_reclaim_locations, const IsSelected& is_selected) {
        const Candidate* reclaim_candidate = next_request_reclaim_ < request_reclaim_candidates.size()
                                                 ? &request_reclaim_candidates[next_request_reclaim_]
                                                 : nullptr;
        const PrefixCacheIndex::EvictionRank cached_limit =
            reclaim_candidate ? std::min(max_rank, reclaim_candidate->Rank()) : max_rank;
        if (!next_cached_) {
            next_cached_ = nextCached(cached_limit, protected_locations, request_reclaim_locations, is_selected);
        }
        if (reclaim_candidate && reclaim_candidate->Rank() <= max_rank &&
            (!next_cached_ || Before(*reclaim_candidate, *next_cached_))) {
            ++next_request_reclaim_;
            return *reclaim_candidate;
        }
        if (next_cached_ && next_cached_->Rank() <= max_rank) {
            return std::exchange(next_cached_, std::nullopt);
        }
        return std::nullopt;
    }

    // Lower bound on the next candidate's (slru_tier, rank_epoch) without
    // loading an index batch or aged-distance bucket; nullopt once exhausted.
    std::optional<PrefixCacheIndex::EvictionRank> PeekMinRank(std::span<const Candidate> request_reclaim_candidates) {
        std::optional<PrefixCacheIndex::EvictionRank> best;
        const auto consider = [&](PrefixCacheIndex::EvictionRank rank) {
            if (!best || rank < *best) {
                best = rank;
            }
        };
        if (next_request_reclaim_ < request_reclaim_candidates.size()) {
            consider(request_reclaim_candidates[next_request_reclaim_].Rank());
        }
        if (next_cached_) {
            consider(next_cached_->Rank());
            return best;
        }
        for (GroupCursor& group : cursors_) {
            if (group.next_candidate < group.candidates.size()) {
                consider(group.Current().Rank());
            } else if (!group.index_exhausted) {
                const auto rank = peekRank(group);
                if (!rank) {
                    group.index_exhausted = true;
                } else {
                    consider(*rank);
                }
            }
        }
        if (!aged_.empty()) {
            consider(aged_.front().first.Rank());
        }
        if (next_aged_distance_ > aged_floor_) {
            consider(PrefixCacheIndex::EvictionRank{.slru_tier = 0, .epoch = aging_.cutoff_epoch});
        }
        if (!requeued_.empty()) {
            consider(requeued_.front().Rank());
        }
        return best;
    }

    // Lower bound on the next candidate's rank_epoch without loading an index
    // epoch or aged-distance bucket; nullopt once every source is exhausted.
    std::optional<std::uint64_t> PeekMinEpoch(std::span<const Candidate> request_reclaim_candidates) {
        const auto rank = PeekMinRank(request_reclaim_candidates);
        return rank ? std::optional<std::uint64_t>{rank->epoch} : std::nullopt;
    }

    [[gnu::always_inline]] static bool Before(const Candidate& lhs, const Candidate& rhs) noexcept {
        if (lhs.slru_tier != rhs.slru_tier) return lhs.slru_tier < rhs.slru_tier;
        if (lhs.rank_epoch != rhs.rank_epoch) return lhs.rank_epoch < rhs.rank_epoch;
        if (lhs.aged_distance != rhs.aged_distance) return lhs.aged_distance > rhs.aged_distance;
        if (lhs.last_access_epoch != rhs.last_access_epoch) return lhs.last_access_epoch < rhs.last_access_epoch;
        if (lhs.boundary_tier != rhs.boundary_tier) return lhs.boundary_tier < rhs.boundary_tier;
        if (lhs.position_rank != rhs.position_rank) return lhs.position_rank < rhs.position_rank;
        if (lhs.group_id != rhs.group_id) return lhs.group_id < rhs.group_id;
        if (lhs.location.lcm_block_id != rhs.location.lcm_block_id) {
            return lhs.location.lcm_block_id < rhs.location.lcm_block_id;
        }
        return lhs.location.slot_index < rhs.location.slot_index;
    }

    // Every Candidate field is part of Before(), so candidates with equal
    // keys are identical and the sorted sequence is unique: each way below
    // reaches the same one. An epoch loaded in physical order is often
    // already in policy order, or reversed (a prefix written into ascending
    // pages leaves from the suffix).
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
        _assert(traversal_kind_ == TraversalKind::kDefault, "PreScanUntil requires a default traversal");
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
            while (const auto rank = index.PeekEvictionRank(pool_, cursor)) {
                entries.clear();
                index.NextEvictionRank(pool_, cursor, *rank, entries);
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
                        group.snapshots.push_back(EpochSnapshot{*rank, std::move(entries)});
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
    // out. Non-owning, like the traversal.
    class EmptiableParents {
    public:
        // cached marks the groups holding tracked index entries. One pass over
        // the pool's bound parents avoids scanning every parent once per group.
        EmptiableParents(const std::vector<CacheGroup>& groups, const std::vector<bool>& cached, const BlockPool& pool,
                         const LocationSet& protected_locations)
            : groups_{groups},
              pool_{pool},
              protected_locations_{protected_locations},
              scanned_groups_(groups.size(), false) {
            _assert(cached.size() == groups.size(), "every group has a cached flag");
            std::vector<std::span<const PrefixCacheIndex::ParentEntries>> entries_by_group(groups.size());
            bool any_cached = false;
            for (std::size_t i = 0; i < groups.size(); ++i) {
                if (!cached[i]) {
                    continue;
                }
                entries_by_group[i] = groups[i].Index().EntriesByParent(pool);
                any_cached = true;
            }
            if (any_cached) {
                const std::int32_t num_parents = pool.NumLcmBlocks();
                // A full cache makes nearly every parent emptiable. Reserving
                // the bound up front replaces a chain of ever larger copies
                // with one allocation whose untouched pages are never faulted in.
                unread_.reserve(static_cast<std::size_t>(num_parents));
                // Ids 1..NumLcmBlocks, counted so INT32_MAX ends the loop.
                for (std::int32_t i = 0; i < num_parents; ++i) {
                    const std::int32_t lcm_block_id = i + 1;
                    const std::int32_t occupied = pool.OccupiedCount(lcm_block_id);
                    if (occupied <= 0) {
                        continue;
                    }
                    const std::optional<std::uint32_t> bound_group = pool.BoundGroup(lcm_block_id);
                    _assert(bound_group.has_value(), "occupied LCM parent has a bound group");
                    const std::uint32_t group_id = *bound_group;
                    if (!cached[group_id]) {
                        continue;
                    }
                    const auto& parent_entry = entries_by_group[group_id][static_cast<std::size_t>(lcm_block_id)];
                    if (parent_entry.count == occupied) {
                        unread_.push_back(Parent{.newest_access_epoch = parent_entry.newest_access_epoch,
                                                 .lcm_block_id = lcm_block_id,
                                                 .group_id = group_id});
                    }
                }
                std::ranges::make_heap(unread_, EmptiesLater{});
            }
        }

        // Lower bound on the earliest parent's newest epoch without reading
        // parent slots; nullopt once no parent remains.
        std::optional<std::uint64_t> PeekEarliestEpoch() const {
            if (read_.empty()) {
                return unread_.empty() ? std::nullopt
                                       : std::optional<std::uint64_t>{unread_.front().newest_access_epoch};
            }
            const std::uint64_t read_epoch = read_.front().newest_access_epoch();
            return unread_.empty() ? read_epoch : std::min(read_epoch, unread_.front().newest_access_epoch);
        }

        // The earliest parent's children in candidate order; empty once no
        // parent is left.
        std::span<const Candidate> Earliest() { return EarliestUpTo(std::numeric_limits<std::uint64_t>::max()); }

        // The earliest parent's children in candidate order when it empties no
        // later than `max_epoch`; empty when none does, leaving later parents
        // unread.
        std::span<const Candidate> EarliestUpTo(std::uint64_t max_epoch) {
            // At one epoch an unread parent goes first, so that it is read.
            while (!unread_.empty() && unread_.front().newest_access_epoch <= max_epoch &&
                   (read_.empty() || unread_.front().newest_access_epoch <= read_.front().newest_access_epoch())) {
                std::ranges::pop_heap(unread_, EmptiesLater{});
                const Parent parent = unread_.back();
                unread_.pop_back();
                const CacheGroup& group = groups_[parent.group_id];
                std::vector<Candidate> children;
                bool offered = true;
                for (std::int32_t slot = 0; offered && slot < pool_.Packing(parent.group_id); ++slot) {
                    const CacheBlockLocation location{.lcm_block_id = parent.lcm_block_id, .slot_index = slot};
                    if (!pool_.IsOccupied(location)) {
                        continue;
                    }
                    const auto entry = group.Index().UnpinnedCandidateAt(pool_, location);
                    if (!entry) {
                        discovered_pins_.emplace_back(parent.group_id, location);
                        offered = false;
                    } else if (protected_locations_.contains(location)) {
                        offered = false;
                    } else {
                        children.push_back(MakeCandidate(group, *entry));
                    }
                }
                if (!offered) {
                    continue;
                }
                scanned_groups_[parent.group_id] = true;
                scanned_candidates_ += children.size();
                Sort(children);
                _assert(children.back().rank_epoch == parent.newest_access_epoch,
                        "a parent's newest child ranks at the parent's newest epoch");
                read_.push_back(ReadParent{.parent = parent, .children = children_.size()});
                children_.push_back(std::move(children));
                std::ranges::push_heap(read_, ReadEmptiesLater{children_});
            }
            // An unread parent left at or before the read top is past max_epoch, so the read top is too.
            if (read_.empty() || read_.front().newest_access_epoch() > max_epoch) {
                return {};
            }
            return children_[read_.front().children];
        }

        // Takes the parent Earliest returned out of the order.
        void PopEarliest() {
            _assert(!read_.empty(), "Earliest read the parent it pops");
            std::ranges::pop_heap(read_, ReadEmptiesLater{children_});
            read_.pop_back();
        }

        std::size_t ScannedCandidates() const { return scanned_candidates_; }
        bool ScannedGroup(std::size_t group_id) const { return scanned_groups_[group_id]; }

        // Suspends pinned entries discovered while scanning parents. Must be
        // called after any live EvictionCursor over `pool_` is gone.
        void SuspendDiscoveredPins() {
            for (const auto& [group_id, location] : discovered_pins_) {
                groups_[group_id].Index().SuspendPinnedAt(pool_, location);
            }
            discovered_pins_.clear();
        }

    private:
        // 16 bytes: the unread heap holds about every parent of a full
        // cache, so its size bounds the cost of building it.
        struct Parent {
            std::uint64_t newest_access_epoch;
            std::int32_t lcm_block_id;
            std::uint32_t group_id;
        };
        static_assert(sizeof(Parent) == 16);
        // A parent read, with its children in candidate order (children_).
        struct ReadParent {
            Parent parent;
            std::size_t children;
            std::uint64_t newest_access_epoch() const { return parent.newest_access_epoch; }
        };
        // Both heaps keep the earliest parent on top, by newest epoch; read
        // parents at one epoch go by newest child. Across the heaps an unread
        // parent goes before a read one at the same epoch, so that it is read.
        struct EmptiesLater {
            bool operator()(const Parent& lhs, const Parent& rhs) const {
                return lhs.newest_access_epoch > rhs.newest_access_epoch;
            }
        };
        struct ReadEmptiesLater {
            const std::vector<std::vector<Candidate>>& children;
            bool operator()(const ReadParent& lhs, const ReadParent& rhs) const {
                if (lhs.newest_access_epoch() != rhs.newest_access_epoch()) {
                    return lhs.newest_access_epoch() > rhs.newest_access_epoch();
                }
                return Before(children[rhs.children].back(), children[lhs.children].back());
            }
        };

        const std::vector<CacheGroup>& groups_;
        const BlockPool& pool_;
        const LocationSet& protected_locations_;
        std::vector<Parent> unread_;
        std::vector<ReadParent> read_;
        std::vector<std::vector<Candidate>> children_;
        std::vector<bool> scanned_groups_;
        std::size_t scanned_candidates_{0};
        std::vector<std::pair<std::uint32_t, CacheBlockLocation>> discovered_pins_;
    };

private:
    enum class TraversalKind : std::uint8_t { kDefault, kHostLeaves, kRepairScan };
    enum class StreamMode : std::uint8_t { kDefault, kHostLeaf, kTieOrder, kIndexOrder };

    CacheEvictionCandidates(const std::vector<CacheGroup>& groups, const BlockPool& pool, CheckpointAging aging,
                            TraversalKind kind)
        : groups_{groups},
          pool_{pool},
          aging_{aging},
          traversal_kind_{kind},
          aged_floor_{aging.tree != nullptr ? aging.tree->LeafDistance() : 0},
          next_aged_distance_{aging.tree != nullptr ? CheckpointTree::kMaxDistance : 0} {
        cursors_.reserve(groups.size());
        if (kind == TraversalKind::kHostLeaves) [[unlikely]] {
            leaf_cursors_.resize(groups.size());
            tie_cursors_.resize(groups.size());
        } else if (kind == TraversalKind::kRepairScan) [[unlikely]] {
            tie_cursors_.resize(groups.size());
        }
        for (std::size_t i = 0; i < groups.size(); ++i) {
            StreamMode mode = StreamMode::kDefault;
            if (kind == TraversalKind::kHostLeaves) [[unlikely]] {
                if (groups[i].Matcher().IsPrefixClosed() && groups[i].Index().TracksHostLeaves(pool)) {
                    mode = StreamMode::kHostLeaf;
                } else if (!groups[i].Matcher().IsPrefixClosed() && groups[i].Index().TracksTieOrder(pool)) {
                    mode = StreamMode::kTieOrder;
                }
            } else if (kind == TraversalKind::kRepairScan && groups[i].Index().TracksTieOrder(pool)) {
                mode = StreamMode::kTieOrder;
            }
            cursors_.emplace_back(static_cast<std::uint32_t>(i), mode);
        }
    }

    CacheEvictionCandidates(const std::vector<CacheGroup>& groups, std::span<const std::uint32_t> group_ids,
                            const BlockPool& pool, CheckpointAging aging, TraversalKind kind)
        : groups_{groups},
          pool_{pool},
          aging_{aging},
          traversal_kind_{kind},
          aged_floor_{aging.tree != nullptr ? aging.tree->LeafDistance() : 0},
          next_aged_distance_{aging.tree != nullptr ? CheckpointTree::kMaxDistance : 0} {
        cursors_.reserve(group_ids.size());
        if (kind == TraversalKind::kRepairScan) [[unlikely]] {
            tie_cursors_.resize(group_ids.size());
        }
        for (const std::uint32_t group_id : group_ids) {
            _assert(group_id < groups.size(), "candidate traversal group id out of range");
            const StreamMode mode =
                (kind == TraversalKind::kRepairScan && groups[group_id].Index().TracksTieOrder(pool))
                    ? StreamMode::kTieOrder
                    : StreamMode::kDefault;
            cursors_.emplace_back(group_id, mode);
        }
    }

    // A request release can precede the cache; never inspect a newer rank.
    template <typename IsSelected>
    std::optional<Candidate> nextCached(PrefixCacheIndex::EvictionRank max_rank, const LocationSet& protected_locations,
                                        const LocationSet& request_reclaim_locations, const IsSelected& is_selected) {
        while (true) {
            const Candidate* best = nullptr;
            GroupCursor* best_group = nullptr;
            enum class Source { kGroup, kAged, kRequeued } source{Source::kGroup};
            const auto consider = [&](const Candidate& candidate, Source from, GroupCursor* group) {
                if (candidate.Rank() <= max_rank && (best == nullptr || Before(candidate, *best))) {
                    best = &candidate;
                    source = from;
                    best_group = group;
                }
            };
            GroupCursor* next_group = nullptr;
            std::optional<PrefixCacheIndex::EvictionRank> next_rank;
            for (GroupCursor& group : cursors_) {
                if (group.next_candidate < group.candidates.size()) {
                    consider(group.Current(), Source::kGroup, &group);
                } else if (!group.index_exhausted) {
                    const auto rank = peekRank(group);
                    if (!rank) {
                        group.index_exhausted = true;
                    } else if (*rank <= max_rank && (!next_rank || *rank < *next_rank)) {
                        next_rank = rank;
                        next_group = &group;
                    }
                }
            }
            if (!aged_.empty()) {
                consider(aged_.front().first, Source::kAged, nullptr);
            }
            if (!requeued_.empty()) {
                consider(requeued_.front(), Source::kRequeued, nullptr);
            }
            // Read complete equal ranks before applying policy tie-breaks
            // (SLRU leaf/tie-order streams are already indexed in tie order, so
            // pull one eligible candidate lazily per group).
            if (next_group != nullptr && (best == nullptr || *next_rank <= best->Rank())) {
                if (next_group->stream_mode != StreamMode::kDefault) [[unlikely]] {
                    loadNextStreamCandidate(*next_group, *next_rank, protected_locations, request_reclaim_locations);
                } else {
                    loadRank(*next_group, *next_rank, protected_locations, request_reclaim_locations);
                }
                continue;
            }
            // Each distance's aged checkpoints are read once those of every
            // larger distance in tier 0 are gone.
            const PrefixCacheIndex::EvictionRank aged_rank{.slru_tier = 0, .epoch = aging_.cutoff_epoch};
            if (next_aged_distance_ > aged_floor_ && aged_rank <= max_rank &&
                (best == nullptr || best->Rank() > aged_rank ||
                 (best->Rank() == aged_rank && best->aged_distance < next_aged_distance_))) {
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
                    std::ranges::pop_heap(aged_, AgedAfterOrder{});
                    const auto [candidate, hash] = aged_.back();
                    aged_.pop_back();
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

    // The Candidate fields before (boundary_tier, position_rank): the
    // radix path of Sort requires every candidate to share them.
    static std::tuple<std::uint8_t, std::uint64_t, std::int32_t, std::uint64_t> rankPrefix(const Candidate& candidate) {
        return std::tuple{candidate.slru_tier, candidate.rank_epoch, -candidate.aged_distance,
                          candidate.last_access_epoch};
    }
    // Stateless functor wrappers so std::ranges::{sort,is_sorted,*_heap}
    // inline Before() instead of calling through a function pointer.
    struct BeforeOrder {
        [[gnu::always_inline]] bool operator()(const Candidate& lhs, const Candidate& rhs) const noexcept {
            return Before(lhs, rhs);
        }
    };
    struct AfterOrder {
        [[gnu::always_inline]] bool operator()(const Candidate& lhs, const Candidate& rhs) const noexcept {
            return Before(rhs, lhs);
        }
    };
    struct AgedAfterOrder {
        [[gnu::always_inline]] bool operator()(const std::pair<Candidate, const ContentHash*>& lhs,
                                               const std::pair<Candidate, const ContentHash*>& rhs) const noexcept {
            return Before(rhs.first, lhs.first);
        }
    };
    // Within one loaded (group, slru_tier, rank_epoch) batch, slru_tier,
    // rank_epoch, aged_distance (0), last_access_epoch, and group_id are
    // identical for every candidate, so comparing only the remaining tie-break
    // fields produces the exact same order as Before() with far fewer loads.
    struct LoadedRankBeforeOrder {
        [[gnu::always_inline]] bool operator()(const Candidate& lhs, const Candidate& rhs) const noexcept {
            if (lhs.boundary_tier != rhs.boundary_tier) return lhs.boundary_tier < rhs.boundary_tier;
            if (lhs.position_rank != rhs.position_rank) return lhs.position_rank < rhs.position_rank;
            if (lhs.location.lcm_block_id != rhs.location.lcm_block_id) {
                return lhs.location.lcm_block_id < rhs.location.lcm_block_id;
            }
            return lhs.location.slot_index < rhs.location.slot_index;
        }
    };
    struct LoadedRankAfterOrder {
        [[gnu::always_inline]] bool operator()(const Candidate& lhs, const Candidate& rhs) const noexcept {
            return LoadedRankBeforeOrder{}(rhs, lhs);
        }
    };
    static void sortLoadedRank(std::vector<Candidate>& candidates, std::vector<Candidate>& scratch) {
        if (std::ranges::is_sorted(candidates, LoadedRankBeforeOrder{})) {
            return;
        }
        if (std::ranges::is_sorted(candidates, LoadedRankAfterOrder{})) {
            std::ranges::reverse(candidates);
            return;
        }
        if (!radixSortLoadedEpoch(candidates, scratch)) {
            std::ranges::sort(candidates, LoadedRankBeforeOrder{});
        }
    }

    // A stable LSD radix sort by (boundary_tier, position_rank) for
    // candidates that share every evictionKey field before those (rankPrefix)
    // and the group, and arrive in strictly increasing location order, as an
    // epoch read from one index does: the location tie-break then holds
    // without comparing it. False, leaving the candidates untouched, otherwise.
    static bool radixSortLoadedEpoch(std::vector<Candidate>& candidates, std::vector<Candidate>& scratch) {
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
        std::size_t starts[(1U << kDigitBits) + 1];
        for (int shift = 0; shift < width; shift += kDigitBits) {
            const std::uint64_t mask = (std::uint64_t{1} << std::min(kDigitBits, width - shift)) - 1;
            const auto digit = [&](const Candidate& candidate) {
                return static_cast<std::size_t>((rank_key(candidate) - lowest) >> shift & mask);
            };
            std::fill_n(starts, mask + 2, 0);
            for (const Candidate& candidate : candidates) {
                ++starts[digit(candidate) + 1];
            }
            std::partial_sum(starts, starts + static_cast<std::ptrdiff_t>(mask + 2), starts);
            for (const Candidate& candidate : candidates) {
                scratch[starts[digit(candidate)]++] = candidate;
            }
            candidates.swap(scratch);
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
    [[gnu::always_inline]] static Candidate makeCandidate(std::uint32_t group_id, const GroupRanking& ranking,
                                                          CacheBlockLocation location,
                                                          const PrefixCacheIndex::EvictionMetadata* metadata) {
        Candidate candidate{.last_access_epoch = metadata ? metadata->last_access_epoch : 0,
                            .location = location,
                            .group_id = group_id,
                            .slru_tier = metadata ? metadata->slru_tier : std::uint8_t{0}};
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
        PrefixCacheIndex::EvictionRank rank;
        std::vector<PrefixCacheIndex::EvictionCandidate> entries;
    };

    struct GroupCursor {
        explicit GroupCursor(std::uint32_t id, StreamMode mode = StreamMode::kDefault)
            : group_id{id}, stream_mode{mode} {}
        const Candidate& Current() const { return candidates[next_candidate]; }

        std::uint32_t group_id;
        StreamMode stream_mode{StreamMode::kDefault};
        bool index_exhausted{false};
        bool started{false};
        std::optional<PrefixCacheIndex::EvictionRank> index_order_rank;
        PrefixCacheIndex::EvictionCursor index_cursor;
        std::vector<Candidate> candidates;
        std::size_t next_candidate{0};
        std::vector<EpochSnapshot> snapshots;
        std::size_t next_snapshot{0};
    };

    [[gnu::noinline]] std::optional<PrefixCacheIndex::EvictionRank> peekStreamRank(GroupCursor& group) const {
        const std::size_t idx = static_cast<std::size_t>(&group - cursors_.data());
        const auto& index = groups_[group.group_id].Index();
        if (group.stream_mode == StreamMode::kHostLeaf) {
            return index.PeekHostLeafEvictionRank(pool_, leaf_cursors_[idx]);
        }
        if (group.stream_mode == StreamMode::kIndexOrder) {
            return index.PeekEvictionRank(pool_, group.index_cursor);
        }
        return index.PeekTieOrderRank(pool_, tie_cursors_[idx]);
    }

    std::optional<PrefixCacheIndex::EvictionRank> peekRank(GroupCursor& group) const {
        if (group.next_snapshot < group.snapshots.size()) return group.snapshots[group.next_snapshot].rank;
        if (group.stream_mode != StreamMode::kDefault) [[unlikely]] {
            return peekStreamRank(group);
        }
        return groups_[group.group_id].Index().PeekEvictionRank(pool_, group.index_cursor);
    }

    [[gnu::noinline]] void loadNextStreamCandidate(GroupCursor& group, PrefixCacheIndex::EvictionRank rank,
                                                   const LocationSet& protected_locations,
                                                   const LocationSet& request_reclaim_locations) {
        group.started = true;
        group.candidates.clear();
        group.next_candidate = 0;
        const std::size_t idx = static_cast<std::size_t>(&group - cursors_.data());
        const auto& index = groups_[group.group_id].Index();
        const GroupRanking ranking = groupRanking(groups_[group.group_id]);
        if (group.stream_mode == StreamMode::kIndexOrder) {
            const PrefixCacheIndex::EvictionRank target_rank = group.index_order_rank.value_or(rank);
            if (rank != target_rank) {
                // The oversized epoch finished; revert to normal Before() order
                // for subsequent epochs.
                group.stream_mode = StreamMode::kDefault;
                group.index_order_rank.reset();
                loadRank(group, rank, protected_locations, request_reclaim_locations);
                return;
            }
            while (const auto entry = index.NextEvictionCandidate(pool_, group.index_cursor, target_rank)) {
                ++scanned_candidates_;
                if (excluded(entry->location, protected_locations, request_reclaim_locations) ||
                    aged(group.group_id, *entry)) {
                    continue;
                }
                // Place oversized index-order entries strictly after normal
                // sorted entries of the same epoch (`kSink`, INT64_MAX) so
                // normal groups drain completely first and oversized groups
                // merge strictly in (epoch, group_id, location) order.
                Candidate cand{
                    .last_access_epoch = entry->metadata.last_access_epoch,
                    .position_rank = std::numeric_limits<std::int64_t>::max(),
                    .location = entry->location,
                    .group_id = group.group_id,
                    .boundary_tier = BoundaryTier::kSink,
                    .rank_epoch = entry->metadata.last_access_epoch,
                    .aged_distance = 0,
                    .slru_tier = 0,
                };
                _assert(!resume_after_ || Before(*resume_after_, cand),
                        "index-order seek must advance strictly past resume candidate");
                group.candidates.push_back(std::move(cand));
                return;
            }
            group.stream_mode = StreamMode::kDefault;
            group.index_order_rank.reset();
            return;
        }
        if (group.stream_mode == StreamMode::kTieOrder) {
            while (const auto entry = index.NextTieOrderCandidate(pool_, tie_cursors_[idx], rank)) {
                ++scanned_candidates_;
                if (excluded(entry->location, protected_locations, request_reclaim_locations) ||
                    aged(group.group_id, *entry)) {
                    continue;
                }
                Candidate cand = makeCandidate(group.group_id, ranking, entry->location, &entry->metadata);
                _assert(!resume_after_ || Before(*resume_after_, cand),
                        "tie-order seek must advance strictly past resume candidate");
                group.candidates.push_back(std::move(cand));
                return;
            }
            return;
        }
        const bool filter_resume = resume_after_.has_value() && rank == resume_after_->Rank();
        while (const auto entry = index.NextHostLeafCandidate(pool_, leaf_cursors_[idx], rank)) {
            ++scanned_candidates_;
            if (excluded(entry->location, protected_locations, request_reclaim_locations)) {
                continue;
            }
            Candidate cand = makeCandidate(group.group_id, ranking, entry->location, &entry->metadata);
            if (filter_resume && !Before(*resume_after_, cand)) {
                continue;
            }
            group.candidates.push_back(std::move(cand));
            return;
        }
    }

    [[gnu::noinline]] void filterResumedCandidates(std::vector<Candidate>& candidates) const {
        std::erase_if(candidates, [&](const Candidate& cand) { return !Before(*resume_after_, cand); });
    }

    [[gnu::noinline]] void loadOversizedRepairRank(GroupCursor& group, PrefixCacheIndex::EvictionRank rank,
                                                   const LocationSet& protected_locations,
                                                   const LocationSet& request_reclaim_locations) {
        // This non-SLRU epoch exceeds the per-tick repair budget: keep
        // `available_order` (no sort) and stream any remainder lazily via
        // `StreamMode::kIndexOrder` so resumes seek in O(log N). Also switch
        // higher unstarted/empty non-SLRU groups at this epoch to `kIndexOrder`
        // so they stream lazily one entry at a time instead of eagerly loading
        // and discarding up to `kRepairIndexOrderThreshold` entries on every
        // tick or getting skipped if their epoch shrinks below the threshold.
        const PrefixCacheIndex::EvictionRank actual_rank =
            epoch_scratch_.empty() ? rank
                                   : PrefixCacheIndex::EvictionRank{
                                         .slru_tier = 0, .epoch = epoch_scratch_.front().metadata.last_access_epoch};
        group.stream_mode = StreamMode::kIndexOrder;
        group.index_order_rank = actual_rank;
        if (!index_order_split_ || index_order_split_->first != actual_rank) {
            index_order_split_ = {actual_rank, group.group_id};
        } else {
            index_order_split_->second = std::min(index_order_split_->second, group.group_id);
        }
        for (GroupCursor& other : cursors_) {
            if (other.group_id > group.group_id && !other.index_exhausted &&
                other.next_candidate == other.candidates.size() &&
                !groups_[other.group_id].Index().SlruEnabled(pool_) &&
                (other.stream_mode == StreamMode::kDefault ||
                 (other.stream_mode == StreamMode::kIndexOrder && other.index_order_rank != actual_rank))) {
                other.stream_mode = StreamMode::kIndexOrder;
                other.index_order_rank = actual_rank;
            }
        }
        for (const auto& entry : epoch_scratch_) {
            if (excluded(entry.location, protected_locations, request_reclaim_locations) ||
                aged(group.group_id, entry)) {
                continue;
            }
            group.candidates.push_back(Candidate{
                .last_access_epoch = entry.metadata.last_access_epoch,
                .position_rank = std::numeric_limits<std::int64_t>::max(),
                .location = entry.location,
                .group_id = group.group_id,
                .boundary_tier = BoundaryTier::kSink,
                .rank_epoch = entry.metadata.last_access_epoch,
                .aged_distance = 0,
                .slru_tier = 0,
            });
        }
        if (resume_after_ && rank == resume_after_->Rank()) {
            filterResumedCandidates(group.candidates);
        }
    }

    static constexpr std::size_t kRepairIndexOrderThreshold = 16384;

    void loadRank(GroupCursor& group, PrefixCacheIndex::EvictionRank rank, const LocationSet& protected_locations,
                  const LocationSet& request_reclaim_locations) {
        group.started = true;
        group.candidates.clear();
        group.next_candidate = 0;
        epoch_scratch_.clear();
        const auto& index = groups_[group.group_id].Index();
        bool oversized_index_order = false;
        if (group.next_snapshot < group.snapshots.size()) {
            auto& snapshot = group.snapshots[group.next_snapshot++];
            _assert(snapshot.rank == rank, "the replay preserves complete rank order");
            epoch_scratch_ = std::move(snapshot.entries);
            if (group.next_snapshot == group.snapshots.size()) {
                index.SeekAfterEvictionRank(pool_, group.index_cursor, rank);
            }
        } else if (traversal_kind_ == TraversalKind::kRepairScan && !index.SlruEnabled(pool_)) [[unlikely]] {
            index.NextEvictionRankCapped(pool_, group.index_cursor, rank, kRepairIndexOrderThreshold, epoch_scratch_,
                                         oversized_index_order);
        } else {
            index.NextEvictionRank(pool_, group.index_cursor, rank, epoch_scratch_);
        }
        scanned_candidates_ += epoch_scratch_.size();
        group.candidates.reserve(epoch_scratch_.size());
        if (oversized_index_order) [[unlikely]] {
            loadOversizedRepairRank(group, rank, protected_locations, request_reclaim_locations);
            return;
        }
        const GroupRanking ranking = groupRanking(groups_[group.group_id]);
        for (const auto& entry : epoch_scratch_) {
            if (excluded(entry.location, protected_locations, request_reclaim_locations) ||
                aged(group.group_id, entry)) {
                continue;
            }
            group.candidates.push_back(makeCandidate(group.group_id, ranking, entry.location, &entry.metadata));
        }
        if (resume_after_ && rank == resume_after_->Rank()) [[unlikely]] {
            filterResumedCandidates(group.candidates);
        }
        sortLoadedRank(group.candidates, sort_scratch_);
    }

    // The unpinned State entries of the next distance's aged checkpoints,
    // as loadRank skips them. Kept as a min-heap so tier-1 aged entries are
    // retained when a smaller distance's tier-0 aged entries load ahead of them.
    void loadAgedDistance(const LocationSet& protected_locations, const LocationSet& request_reclaim_locations) {
        const std::int32_t distance = next_aged_distance_--;
        const std::size_t added_before = aged_.size();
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
                std::ranges::push_heap(aged_, AgedAfterOrder{});
            }
        });
        scanned_candidates_ += aged_.size() - added_before;
    }

    const std::vector<CacheGroup>& groups_;
    const BlockPool& pool_;
    CheckpointAging aging_;
    TraversalKind traversal_kind_{TraversalKind::kDefault};
    std::optional<Candidate> resume_after_;
    std::optional<std::pair<PrefixCacheIndex::EvictionRank, std::uint32_t>> index_order_split_;
    std::optional<Candidate> next_cached_;
    std::size_t next_request_reclaim_{0};
    std::vector<GroupCursor> cursors_;
    mutable std::vector<PrefixCacheIndex::HostLeafCursor> leaf_cursors_;
    mutable std::vector<PrefixCacheIndex::TieOrderCursor> tie_cursors_;
    std::vector<PrefixCacheIndex::EvictionCandidate> epoch_scratch_;
    // The other buffer of a loaded epoch's radix sort (Sort).
    std::vector<Candidate> sort_scratch_;
    std::int32_t aged_floor_;
    // Min-heap of loaded aged candidates, and the next distance to read
    // (the leaf distance once every aged distance was read).
    std::vector<std::pair<Candidate, const ContentHash*>> aged_;
    std::int32_t next_aged_distance_;
    // Aged candidates that became leaves within the plan, at their own epoch.
    std::vector<Candidate> requeued_;
    std::size_t scanned_candidates_{0};
};

}  // namespace tokenspeed
