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
// With Disk, Host placement prioritizes Disk-clean entries before dirty
// entries using the same parent-fit + LRU order, avoiding full-pool scans.

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <memory_resource>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "cache/cache_group.h"
#include "cache/coordinator/admission_history.h"
#include "cache/coordinator/cache_store.h"
#include "cache/coordinator/clean_host_copies.h"
#include "cache/coordinator/eviction_candidates.h"
#include "cache/coordinator/eviction_plan.h"
#include "cache/coordinator/parent_fit_eviction.h"
#include "cache/core/block_placement_demand.h"
#include "cache/core/cache_types.h"

namespace tokenspeed {

// Parent-fit eviction pays an O(P) parent pass to skip mixed-epoch fragmented
// packed parents. When every cached non-State group on `pool` has packing == 1
// (or no packed non-State group holds entries; replayable groups never publish
// entries), every eviction already frees a whole parent, so incremental
// O(k log N) Fit() avoids scanning all P parents on small allocations.
inline bool HasPackedNonStateGroup(const CacheStore& store, const BlockPool& pool) {
    for (std::size_t i = 0; i < store.Groups().size(); ++i) {
        if (!store.GroupIsState(i) && !store.GroupIsReplayable(static_cast<std::int32_t>(i)) &&
            pool.Packing(static_cast<std::uint32_t>(i)) > 1 && store.Groups()[i].Index().NumEntries(pool) > 0) {
            return true;
        }
    }
    return false;
}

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

    // `pool` is `tier`'s pool; `tier` selects the checkpoint retention ranks.
    TierEvictionPlanner(const CacheStore& store, const AdmissionHistory& history, const BlockPool& pool, CacheTier tier)
        : store_{store},
          groups_{store.Groups()},
          pool_{pool},
          plan_{pool, store.Groups()},
          tier_{tier},
          aging_{history.CheckpointAgingFor(tier)} {}
    virtual ~TierEvictionPlanner() = default;
    TierEvictionPlanner(const TierEvictionPlanner&) = delete;
    TierEvictionPlanner& operator=(const TierEvictionPlanner&) = delete;

    bool Fits(std::span<const BlockPlacementDemand> block_demands) const { return plan_.Fits(block_demands); }

    // Counts an entry as gone in the shadow (a victim a caller chose).
    void Seed(std::uint32_t group_id, CacheBlockLocation location) {
        taken_.insert(location);
        plan_.Remove(group_id, location);
    }

    using VictimSkipPredicate = std::function<bool(std::uint32_t group_id, CacheBlockLocation location)>;

    enum class FitStatus { kFit, kImpossible, kBudgetExceeded };

    // Single-shot whole-demand placement. On pools with no packed non-State
    // cached group (packing == 1), delegates directly to O(k log N) Fit().
    // On large packed pools with small demands, tries incremental Fit() up to
    // a small candidate-scan budget first so unfragmented small allocations
    // finish in O(k log N), escalating to PlanParentFitEviction() (with
    // `protected_locations` excluded) once fragmentation exceeds the budget.
    // Must not be followed by another Fit call on the same planner.
    bool FitWhole(std::span<const BlockPlacementDemand> block_demands) {
        return FitWhole(block_demands, std::span<const CacheBlockLocation>{}, nullptr);
    }

    bool FitWhole(std::span<const BlockPlacementDemand> block_demands,
                  std::span<const CacheBlockLocation> protected_locations, bool* skipped_protected) {
        _assert(!used_parent_fit_, "FitWhole cannot follow a parent-fit selection on the same planner");
        if (plan_.Fits(block_demands)) {
            return true;
        }
        CacheEvictionCandidates::LocationSet protected_set{&scratch_};
        VictimSkipPredicate skip_victim;
        if (!protected_locations.empty()) {
            for (const CacheBlockLocation loc : protected_locations) {
                protected_set.insert(loc);
            }
            skip_victim = [&](std::uint32_t, CacheBlockLocation loc) {
                if (protected_set.contains(loc)) {
                    if (skipped_protected != nullptr) {
                        *skipped_protected = true;
                    }
                    return true;
                }
                return false;
            };
        }

        if (!taken_.empty() || !victims_.empty() || !HasPackedNonStateGroup(store_, pool_)) {
            return Fit(block_demands, skip_victim);
        }

        // On large packed pools, try a bounded incremental Fit() first when
        // the requested block count fits within the scan budget so small
        // unfragmented allocations (e.g. per-branch Disk cleaning) avoid the
        // O(P) parent pass.
        constexpr std::int32_t kMinParentsForBudgetedProbe = 256;
        constexpr std::size_t kMaxProbeBudget = 256;
        if (pool_.NumLcmBlocks() >= kMinParentsForBudgetedProbe) {
            const std::size_t budget =
                std::min<std::size_t>(kMaxProbeBudget, static_cast<std::size_t>(pool_.NumLcmBlocks()) / 16);
            std::size_t demand_blocks = 0;
            for (const BlockPlacementDemand& demand : block_demands) {
                for (const std::int64_t n : demand.blocks_by_bucket) {
                    if (n > 0) demand_blocks += static_cast<std::size_t>(n);
                }
                if (demand.any_bucket_blocks > 0) demand_blocks += static_cast<std::size_t>(demand.any_bucket_blocks);
                if (demand.same_bucket_pairs > 0) {
                    demand_blocks += static_cast<std::size_t>(demand.same_bucket_pairs) * 2;
                }
            }
            if (demand_blocks <= budget) {
                const FitStatus probe = FitUpToBudget(block_demands, budget, skip_victim);
                if (probe == FitStatus::kFit) {
                    return true;
                }
                if (probe == FitStatus::kImpossible) {
                    return false;
                }
                // Budget exceeded: roll back tentative victims and release all
                // live index cursors before escalating to PlanParentFitEviction.
                for (auto it = victims_.rbegin(); it != victims_.rend(); ++it) {
                    for (const Member& m : it->members) {
                        plan_.Restore(m.group_id, m.location);
                    }
                }
                taken_.clear();
                victims_.clear();
                candidates_.reset();
                copy_cursor_.reset();
                copies_initialized_ = false;
            }
        }

        ParentFitOutcome outcome = planParentFit(block_demands, protected_set);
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
                    Seed(group_id, location);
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
        return Fit(block_demands, skip_victim);
    }

    // Takes victims until the demand fits; false when the tier cannot fund it.
    bool Fit(std::span<const BlockPlacementDemand> block_demands, const VictimSkipPredicate& skip_victim = {}) {
        return FitUpToBudget(block_demands, std::numeric_limits<std::size_t>::max(), skip_victim) == FitStatus::kFit;
    }

    FitStatus FitUpToBudget(std::span<const BlockPlacementDemand> block_demands, std::size_t max_candidates,
                            const VictimSkipPredicate& skip_victim = {}) {
        _assert(!used_parent_fit_, "incremental Fit cannot follow a parent-fit FitWhole");
        const CacheEvictionCandidates::LocationSet no_request_reclaims{&scratch_};
        std::size_t scanned = 0;
        bool budget_exceeded = false;
        const bool fitted = plan_.SelectUntilFits(block_demands, [&] {
            while (const auto copy = nextCopy()) {
                if (scanned >= max_candidates) {
                    budget_exceeded = true;
                    return false;
                }
                ++scanned;
                VictimSet set;
                for (const auto& [group, location] : copy->members) {
                    if (taken_.contains(location)) continue;
                    if (skip_victim && skip_victim(group, location)) continue;
                    Seed(group, location);
                    set.members.push_back({group, location});
                }
                if (set.members.empty()) continue;
                victims_.push_back(std::move(set));
                return true;
            }
            while (const auto candidate = ensureCandidates().Next(
                       {}, taken_, no_request_reclaims,
                       [&](CacheBlockLocation location) { return taken_.contains(location); })) {
                if (scanned >= max_candidates) {
                    budget_exceeded = true;
                    return false;
                }
                ++scanned;
                if (taken_.contains(candidate->location)) continue;
                if (skip_victim && skip_victim(candidate->group_id, candidate->location)) continue;
                VictimSet set;
                const auto take = [&](std::uint32_t group_id, CacheBlockLocation location) {
                    Seed(group_id, location);
                    set.members.push_back({group_id, location});
                };
                take(candidate->group_id, candidate->location);
                // State eviction takes the other unpinned State groups at this boundary.
                if (store_.GroupIsState(candidate->group_id)) {
                    const auto key = groups_[candidate->group_id].Index().KeyOf(pool_, candidate->location);
                    store_.ForEachBoundaryKey(*key, /*tail_tokens=*/0, [&](std::size_t i, const CacheKey& sibling_key) {
                        if (!store_.GroupIsState(i)) return;
                        const auto sibling = groups_[i].Index().Inspect(pool_, sibling_key);
                        if (sibling && !sibling->pinned && !taken_.contains(sibling->location) &&
                            !(skip_victim && skip_victim(groups_[i].Id(), sibling->location))) {
                            take(groups_[i].Id(), sibling->location);
                        }
                    });
                }
                victims_.push_back(std::move(set));
                return true;
            }
            return false;
        });
        if (fitted) {
            return FitStatus::kFit;
        }
        return budget_exceeded ? FitStatus::kBudgetExceeded : FitStatus::kImpossible;
    }

    void Minimize(std::span<const BlockPlacementDemand> block_demands) {
        victims_ = plan_.Minimize(std::move(victims_), block_demands);
    }
    const std::vector<VictimSet>& Victims() const { return victims_; }
    std::vector<VictimSet> TakeVictims() { return std::move(victims_); }
    Stats GetStats() const {
        if (used_parent_fit_) {
            return {.group_scans = parent_fit_group_scans_,
                    .block_candidates = parent_fit_block_candidates_,
                    .parent_candidates = plan_.TouchedParents()};
        }
        return {.group_scans = candidates_ ? candidates_->GroupScans() : 0,
                .block_candidates = candidates_ ? candidates_->ScannedCandidates() : 0,
                .parent_candidates = plan_.TouchedParents()};
    }

protected:
    // Virtual so that tests can compare the parent-fit shortcut against the
    // full candidate walk on identical tier state.
    virtual ParentFitOutcome planParentFit(std::span<const BlockPlacementDemand> block_demands,
                                           const CacheEvictionCandidates::LocationSet& protected_locations) const {
        std::array<std::byte, 64> empty_buf;
        std::pmr::monotonic_buffer_resource empty_arena{empty_buf.data(), empty_buf.size()};
        const CacheEvictionCandidates::LocationSet empty_locations{&empty_arena};
        const bool clean_first =
            tier_ == CacheTier::kHost && store_.DiskPool() != nullptr && store_.HostPool() != nullptr;
        return PlanParentFitEviction(store_, pool_, block_demands, aging_, protected_locations,
                                     std::span<const CacheEvictionCandidates::Candidate>{}, empty_locations,
                                     /*expand_state_siblings=*/true, clean_first);
    }

private:
    CacheEvictionCandidates& ensureCandidates() {
        if (!candidates_) {
            candidates_.emplace(groups_, pool_, aging_);
        }
        return *candidates_;
    }

    void ensureCopyCursor() {
        if (copies_initialized_) return;
        copies_initialized_ = true;
        if (tier_ == CacheTier::kHost && store_.DiskPool() != nullptr && store_.HostPool() != nullptr) {
            copy_cursor_ = std::make_unique<HostCopyCursor>(store_, /*disk_clean_only=*/true);
        }
    }

    std::optional<HostCopyVictim> nextCopy() {
        ensureCopyCursor();
        if (!copy_cursor_) return std::nullopt;
        return copy_cursor_->Next();
    }

    const CacheStore& store_;
    const std::vector<CacheGroup>& groups_;
    const BlockPool& pool_;
    CacheEvictionPlan plan_;
    CacheTier tier_;
    CheckpointAging aging_;
    bool copies_initialized_{false};
    bool used_parent_fit_{false};
    std::size_t parent_fit_group_scans_{0};
    std::size_t parent_fit_block_candidates_{0};
    std::unique_ptr<HostCopyCursor> copy_cursor_;
    std::optional<CacheEvictionCandidates> candidates_;
    // Holds taken_'s slots until the planner dies, first in the planner's own
    // raw buffer (left uninitialized: only the arena writes it), so a small
    // placement calls no allocator for it.
    static constexpr std::size_t kInlineScratchBytes = 4 * 1024;
    alignas(std::max_align_t) std::array<std::byte, kInlineScratchBytes> scratch_buffer_;
    std::pmr::monotonic_buffer_resource scratch_{scratch_buffer_.data(), scratch_buffer_.size()};
    CacheEvictionCandidates::LocationSet taken_{&scratch_};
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
