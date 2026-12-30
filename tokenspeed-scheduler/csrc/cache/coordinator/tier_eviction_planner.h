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

    // `pool` is `tier`'s pool; `aging` supplies the checkpoint retention ranks.
    // `protected_locations` optionally lists locations on `pool` that must not
    // be evicted (e.g. a host-primary admission's own prefix hits).
    TierEvictionPlanner(const CacheStore& store, CheckpointAging aging, const BlockPool& pool, CacheTier tier,
                        const CacheEvictionCandidates::LocationSet* protected_locations = nullptr,
                        bool allow_reserved_parents = false)
        : store_{store},
          groups_{store.Groups()},
          pool_{pool},
          plan_{pool, store.Groups(), allow_reserved_parents},
          tier_{tier},
          aging_{aging},
          candidates_{store.Groups(), pool, aging_},
          protected_locations_{protected_locations},
          allow_reserved_parents_{allow_reserved_parents} {}
    TierEvictionPlanner(const CacheStore& store, const AdmissionHistory& history, const BlockPool& pool, CacheTier tier,
                        const CacheEvictionCandidates::LocationSet* protected_locations = nullptr,
                        bool allow_reserved_parents = false)
        : TierEvictionPlanner(store, history.CheckpointAgingFor(tier), pool, tier, protected_locations,
                              allow_reserved_parents) {}
    virtual ~TierEvictionPlanner() = default;
    TierEvictionPlanner(const TierEvictionPlanner&) = delete;
    TierEvictionPlanner& operator=(const TierEvictionPlanner&) = delete;

    bool Fits(std::span<const BlockPlacementDemand> block_demands) const { return plan_.Fits(block_demands); }
    bool ReserveDepleted() const noexcept { return plan_.ReserveDepleted(); }
    std::int32_t RemainingOccupied(std::int32_t lcm_block_id) const { return plan_.RemainingOccupied(lcm_block_id); }
    std::span<const std::int64_t> HolesByBucket(std::size_t group_index) const {
        return plan_.HolesByBucket(group_index);
    }

    // Counts an entry as gone in the shadow (a victim a caller chose).
    void Seed(std::uint32_t group_id, CacheBlockLocation location) {
        taken_.insert(location);
        plan_.Remove(group_id, location);
    }

    using VictimSkipPredicate = std::function<bool(std::uint32_t group_id, CacheBlockLocation location)>;

    // Single-shot whole-demand placement. Uses the parent-fit fast path when no
    // prior Seed/copy victims exist on the planner; falls back to Fit() when
    // ineligible. Must not be followed by another Fit call on the same planner.
    bool FitWhole(std::span<const BlockPlacementDemand> block_demands) {
        _assert(!used_parent_fit_, "FitWhole cannot follow a parent-fit selection on the same planner");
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
        }
        return Fit(block_demands);
    }

    // Takes victims until the demand fits; false when the tier cannot fund it.
    bool Fit(std::span<const BlockPlacementDemand> block_demands, const VictimSkipPredicate& skip_victim = {}) {
        _assert(!used_parent_fit_, "incremental Fit cannot follow a parent-fit FitWhole");
        const CacheEvictionCandidates::LocationSet no_request_reclaims{&scratch_};
        return plan_.SelectUntilFits(block_demands, [&] {
            while (const auto copy = nextCopy()) {
                VictimSet set;
                for (const auto& [group, location] : copy->members) {
                    if (taken_.contains(location) ||
                        (protected_locations_ != nullptr && protected_locations_->contains(location)))
                        continue;
                    Seed(group, location);
                    set.members.push_back({group, location});
                }
                if (set.members.empty()) continue;
                victims_.push_back(std::move(set));
                return true;
            }
            while (const auto candidate =
                       candidates_.Next({}, taken_, no_request_reclaims, [&](CacheBlockLocation location) {
                           return taken_.contains(location) ||
                                  (protected_locations_ != nullptr && protected_locations_->contains(location));
                       })) {
                if (taken_.contains(candidate->location) ||
                    (protected_locations_ != nullptr && protected_locations_->contains(candidate->location)))
                    continue;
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
                            !(protected_locations_ != nullptr && protected_locations_->contains(sibling->location)) &&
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
        return {.group_scans = candidates_.GroupScans(),
                .block_candidates = candidates_.ScannedCandidates(),
                .parent_candidates = plan_.TouchedParents()};
    }

protected:
    // Virtual so that tests can compare the parent-fit shortcut against the
    // full candidate walk on identical tier state.
    virtual ParentFitOutcome planParentFit(std::span<const BlockPlacementDemand> block_demands) const {
        alignas(std::max_align_t) std::byte empty_buf[64];
        std::pmr::monotonic_buffer_resource empty_arena{empty_buf, sizeof(empty_buf)};
        const CacheEvictionCandidates::LocationSet empty_locations{&empty_arena};
        const CacheEvictionCandidates::LocationSet& protected_locs =
            protected_locations_ != nullptr ? *protected_locations_ : empty_locations;
        return PlanParentFitEviction(store_, pool_, block_demands, aging_, protected_locs,
                                     std::span<const CacheEvictionCandidates::Candidate>{}, empty_locations,
                                     /*expand_state_siblings=*/true, allow_reserved_parents_);
    }

private:
    void ensureCopyCursor() {
        if (copies_initialized_) return;
        copies_initialized_ = true;
        if (tier_ == CacheTier::kHost && store_.DiskPool() != nullptr && store_.HostPool() != nullptr) {
            copy_cursor_ = std::make_unique<HostCopyCursor>(store_);
        }
    }

    bool hasNextCopy() {
        ensureCopyCursor();
        if (peeked_copy_.has_value()) return true;
        if (!copy_cursor_) return false;
        peeked_copy_ = copy_cursor_->Next();
        return peeked_copy_.has_value();
    }

    std::optional<HostCopyVictim> nextCopy() {
        ensureCopyCursor();
        if (peeked_copy_.has_value()) {
            auto copy = std::move(peeked_copy_);
            peeked_copy_.reset();
            return copy;
        }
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
    std::optional<HostCopyVictim> peeked_copy_;
    CacheEvictionCandidates candidates_;
    const CacheEvictionCandidates::LocationSet* protected_locations_{nullptr};
    bool allow_reserved_parents_{false};
    // Holds taken_'s slots until the planner dies, first in the planner's own
    // raw buffer (left uninitialized: only the arena writes it), so a small
    // placement calls no allocator for it.
    static constexpr std::size_t kInlineScratchBytes = 4 * 1024;
    alignas(std::max_align_t) std::byte scratch_buffer_[kInlineScratchBytes];
    std::pmr::monotonic_buffer_resource scratch_{scratch_buffer_, sizeof(scratch_buffer_)};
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

// Fits `host_demands` on `host_pool` into `host_planner`. When the retraction
// parent reserve is depleted (`NumEmptyLcmBlocks() < RetractionParentReserve()`),
// emptying a bound parent of a demanded packed group destroys its holes while
// the reserve absorbs the freed empty parent. If the ordinary pass fails under
// a depleted reserve, retries once while deferring the last eviction from
// parents bound to demanded packed groups so their free slots can satisfy the
// demand without opening an empty parent.
inline bool PlanHostTierEviction(const CacheStore& store, CheckpointAging host_aging, const BlockPool& host_pool,
                                 std::span<const BlockPlacementDemand> host_demands,
                                 const CacheEvictionCandidates::LocationSet* protected_locations,
                                 std::optional<TierEvictionPlanner>& host_planner) {
    host_planner.emplace(store, host_aging, host_pool, CacheTier::kHost, protected_locations);
    if (host_planner->FitWhole(host_demands)) {
        return true;
    }
    if (host_pool.RetractionParentReserve() <= 0 ||
        host_pool.NumEmptyLcmBlocks() >= host_pool.RetractionParentReserve()) {
        return false;
    }
    const auto& groups = store.Groups();
    std::vector<bool> defer_emptying(groups.size(), false);
    bool any_deferred_group = false;
    for (std::size_t i = 0; i < groups.size(); ++i) {
        const auto group_id = static_cast<std::uint32_t>(i);
        if (host_pool.Packing(group_id) > 1 && host_demands[i].TotalBlocks() > 0) {
            defer_emptying[i] = true;
            any_deferred_group = true;
        }
    }
    if (!any_deferred_group) {
        return false;
    }
    host_planner.emplace(store, host_aging, host_pool, CacheTier::kHost, protected_locations);
    const TierEvictionPlanner* planner_ptr = &*host_planner;
    return host_planner->Fit(host_demands,
                             [planner_ptr, &defer_emptying](std::uint32_t group_id, CacheBlockLocation location) {
                                 return defer_emptying[group_id] && planner_ptr->ReserveDepleted() &&
                                        planner_ptr->RemainingOccupied(location.lcm_block_id) <= 1;
                             });
}

}  // namespace tokenspeed
