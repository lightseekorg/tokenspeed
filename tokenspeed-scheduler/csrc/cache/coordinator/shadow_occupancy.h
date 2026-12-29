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
#include <span>
#include <vector>

#include "cache/cache_group.h"
#include "cache/coordinator/parent_occupancy.h"
#include "cache/core/block_placement_demand.h"
#include "cache/core/block_pool.h"
#include "cache/core/cache_block_ref.h"
#include "utils.h"

namespace tokenspeed {

// The capacity one pool would have once some of its occupants left, kept
// without touching the pool: per group the holes per bucket in bound parents,
// the empty parents, and the occupants still left in each parent an occupant
// left. A planner removes and restores tentative victims and asks whether a
// demand fits, so it can try a victim set before evicting anything. `groups`
// gives each group's cyclic owner count; the pool supplies its own packing.
class ShadowOccupancy {
public:
    ShadowOccupancy(const BlockPool& pool, std::span<const CacheGroup> groups, bool allow_reserved_parents = false)
        : pool_{pool},
          groups_{groups},
          holes_by_bucket_(groups.size()),
          raw_empty_parent_count_{pool.NumEmptyLcmBlocks()},
          reserved_parent_count_{allow_reserved_parents ? 0 : pool.RetractionParentReserve()} {
        for (std::size_t i = 0; i < groups_.size(); ++i) {
            const std::span<const std::int64_t> holes = pool_.FreeSlotsByBucket(static_cast<std::uint32_t>(i));
            holes_by_bucket_[i].assign(holes.begin(), holes.end());
            if (holes_by_bucket_[i].empty()) {
                // Never allocated: no bound parent.
                holes_by_bucket_[i].assign(static_cast<std::size_t>(groups_[i].Allocator().ShardCount()), 0);
            }
            pair_scratch_.resize(std::max(pair_scratch_.size(), holes_by_bucket_[i].size()));
        }
        if (const auto& tails = pool_.HostTails()) {
            _assert(tails->SpillGroupId() == holes_by_bucket_.size(), "spill slots follow the cache groups");
            holes_by_bucket_.push_back({pool_.NumFreeSlots(tails->SpillGroupId())});
        }
    }

    // Count an empty parent once, without also crediting its former group's holes.
    void Remove(std::uint32_t group_id, CacheBlockLocation location) {
        _assert(pool_.BoundGroup(location.lcm_block_id) == group_id, "a released location belongs to another group");
        pool_.VisitBlockSlots(group_id, location,
                              [&](std::uint32_t group, CacheBlockLocation slot) { removeSlot(group, slot); });
    }

    void Restore(std::uint32_t group_id, CacheBlockLocation location) {
        pool_.VisitBlockSlots(group_id, location,
                              [&](std::uint32_t group, CacheBlockLocation slot) { restoreSlot(group, slot); });
    }

    bool Fits(std::span<const BlockPlacementDemand> block_demands) const { return ParentShortfall(block_demands) == 0; }

    // A victim may also release a parent for each retained spill.
    std::int64_t RemovalShortfall(std::span<const BlockPlacementDemand> block_demands) const {
        const auto parents = ParentShortfall(block_demands);
        if (!pool_.HostTails()) return parents;
        const auto limit = static_cast<std::int64_t>(pool_.HostTails()->Config().parts) + 1;
        return parents / limit + (parents % limit != 0);
    }

    std::int64_t GroupParentsNeeded(std::size_t group_index, const BlockPlacementDemand& demand) const {
        if (demand.TotalBlocks() == 0) {
            return 0;
        }
        const auto& tails = pool_.HostTails();
        const auto spill_holes = tails ? holes_by_bucket_[tails->SpillGroupId()].front() : 0;
        const auto& holes = holes_by_bucket_[group_index];
        const std::span<std::int64_t> scratch = demand.same_bucket_pairs == 0
                                                    ? std::span<std::int64_t>{}
                                                    : std::span<std::int64_t>(pair_scratch_).first(holes.size());
        const auto blocks = BlocksByBucketWithPairs(demand, holes, scratch);
        if (!tails) [[likely]] {
            return ParentsNeededForBuckets(blocks, holes, demand.any_bucket_blocks,
                                           pool_.Packing(static_cast<std::uint32_t>(group_index)));
        }
        return pool_.ParentsNeeded(static_cast<std::uint32_t>(group_index), blocks, holes, demand.any_bucket_blocks,
                                   spill_holes);
    }

    // Missing empty parents: zero exactly when the demand fits. A Remove lowers
    // it by at most one. It either adds one hole, which shortens any bucket's
    // and the total shortfall by at most one block, or it empties its parent:
    // one more empty parent, and only holes leave.
    std::int64_t ParentShortfall(std::span<const BlockPlacementDemand> block_demands) const {
        const std::int64_t parents_needed = totalParentsNeeded(block_demands);
        if (reserved_parent_count_ == 0) [[likely]] {
            return std::max<std::int64_t>(parents_needed - raw_empty_parent_count_, 0);
        }
        return parentShortfallWithReserve(parents_needed);
    }

    // Minimum additional empty parents needed to bring ParentShortfall to 0,
    // including replenishing any depleted reserve when parents_needed > 0.
    std::int64_t EmptyParentsToFit(std::span<const BlockPlacementDemand> block_demands) const {
        const std::int64_t parents_needed = totalParentsNeeded(block_demands);
        if (parents_needed == 0) {
            return 0;
        }
        return std::max<std::int64_t>(0, parents_needed + reserved_parent_count_ - raw_empty_parent_count_);
    }

    void AddEmptyParents(std::int64_t count) noexcept {
        _assert(count >= 0, "empty parent delta must be non-negative");
        raw_empty_parent_count_ += count;
    }

    // Models vacating `count` bound parents of `group_id`: removes their bound
    // holes and adds `count` empty parents to the pool-wide count.
    void VacateBoundParents(std::uint32_t group_id, std::int64_t count) noexcept {
        _assert(count >= 0, "vacated parent count must be non-negative");
        auto& holes = holes_by_bucket_[group_id];
        const std::int64_t per_bucket = pool_.Packing(group_id) / static_cast<std::int64_t>(holes.size());
        for (std::int64_t& h : holes) {
            _assert(h >= count * per_bucket, "vacated parents exceed bound holes");
            h -= count * per_bucket;
        }
        raw_empty_parent_count_ += count;
    }

    // Maximum parents `group_id` can vacate (up to `max_possible`) without
    // increasing its own parent demand for `demand`.
    std::int32_t MaxDonorVacates(std::uint32_t group_id, const BlockPlacementDemand& demand,
                                 std::int32_t max_possible) const {
        if (max_possible <= 0) {
            return 0;
        }
        const auto& holes = holes_by_bucket_[group_id];
        const std::int64_t per_bucket = pool_.Packing(group_id) / static_cast<std::int64_t>(holes.size());
        std::int64_t hole_bound = max_possible;
        for (const std::int64_t h : holes) {
            hole_bound = std::min(hole_bound, h / per_bucket);
        }
        if (demand.TotalBlocks() == 0) {
            return static_cast<std::int32_t>(hole_bound);
        }
        const std::int64_t base_needed = GroupParentsNeeded(group_id, demand);
        std::vector<std::int64_t> remaining(holes.begin(), holes.end());
        const std::span<std::int64_t> scratch = demand.same_bucket_pairs == 0
                                                    ? std::span<std::int64_t>{}
                                                    : std::span<std::int64_t>(pair_scratch_).first(remaining.size());
        std::int32_t limit = 0;
        while (limit < hole_bound) {
            for (std::int64_t& h : remaining) h -= per_bucket;
            if (ParentsNeededForBucketsAndPairs(demand, remaining, pool_.Packing(group_id), scratch) > base_needed) {
                break;
            }
            ++limit;
        }
        return limit;
    }

    // Group i's holes per bucket as the tentative victims would leave them.
    std::span<const std::int64_t> HolesByBucket(std::size_t i) const { return holes_by_bucket_[i]; }

    std::size_t TouchedParents() const { return remaining_occupied_.size(); }
    bool ReserveDepleted() const noexcept { return raw_empty_parent_count_ < reserved_parent_count_; }
    std::int32_t RemainingOccupied(std::int32_t lcm_block_id) const {
        if (const auto* occupied = remaining_occupied_.Find(lcm_block_id)) {
            return *occupied;
        }
        return pool_.OccupiedCount(lcm_block_id);
    }

private:
    std::int64_t totalParentsNeeded(std::span<const BlockPlacementDemand> block_demands) const {
        _assert(block_demands.size() == groups_.size(), "a shadow fit takes one demand per group");
        std::int64_t parents_needed = 0;
        for (std::size_t i = 0; i < groups_.size(); ++i) {
            parents_needed += GroupParentsNeeded(i, block_demands[i]);
        }
        return parents_needed;
    }

    [[gnu::cold, gnu::noinline]] std::int64_t parentShortfallWithReserve(std::int64_t parents_needed) const {
        if (parents_needed == 0) {
            return 0;
        }
        const std::int64_t effective_empty = raw_empty_parent_count_ - reserved_parent_count_;
        if (parents_needed <= effective_empty) {
            return 0;
        }
        // When a prior retraction dipped below the reserve (`effective_empty < 0`),
        // opening any empty parent requires replenishing the reserve first, while
        // creating `parents_needed` holes in bound parents can drop `parents_needed`
        // to 0 without opening any empty parent. Returning
        // `parents_needed - max(effective_empty, 0)` is strictly positive whenever
        // unfit and drops by at most 1 per Remove (preserving SelectUntilFits).
        return parents_needed - std::max<std::int64_t>(effective_empty, 0);
    }

    void removeSlot(std::uint32_t group_id, CacheBlockLocation location) {
        auto& occupied = remaining_occupied_.GetOrInsertWith(
            location.lcm_block_id, [&] { return pool_.OccupiedCount(location.lcm_block_id); });
        _assert(occupied > 0, "the shadow released the same location twice");
        auto& holes = holes_by_bucket_[group_id];
        if (holes.size() == 1) [[likely]] {
            ++holes[0];
            --occupied;
            if (occupied != 0) return;
            holes[0] -= pool_.Packing(group_id);
            ++raw_empty_parent_count_;
            return;
        }
        ++holes[static_cast<std::size_t>(location.slot_index) % holes.size()];
        --occupied;
        if (occupied != 0) return;
        const auto per_bucket = pool_.Packing(group_id) / static_cast<std::int64_t>(holes.size());
        for (auto& bucket : holes) bucket -= per_bucket;
        ++raw_empty_parent_count_;
    }

    void restoreSlot(std::uint32_t group_id, CacheBlockLocation location) {
        auto* occupied = remaining_occupied_.Find(location.lcm_block_id);
        _assert(occupied != nullptr, "a restored location has no shadow occupancy");
        auto& holes = holes_by_bucket_[group_id];
        const auto slots = pool_.Packing(group_id);
        _assert(*occupied < slots, "restoring a location overflowed its parent");
        if (holes.size() == 1) [[likely]] {
            if (*occupied == 0) {
                _assert(raw_empty_parent_count_ > 0, "restoring a location underflowed the empty parents");
                --raw_empty_parent_count_;
                holes[0] += slots;
            }
            ++*occupied;
            --holes[0];
            return;
        }
        if (*occupied == 0) {
            _assert(raw_empty_parent_count_ > 0, "restoring a location underflowed the empty parents");
            --raw_empty_parent_count_;
            const auto per_bucket = slots / static_cast<std::int64_t>(holes.size());
            for (auto& bucket : holes) bucket += per_bucket;
        }
        ++*occupied;
        --holes[static_cast<std::size_t>(location.slot_index) % holes.size()];
    }

    const BlockPool& pool_;
    std::span<const CacheGroup> groups_;
    // Holds remaining_occupied_'s slots until the shadow dies, first in the
    // shadow's own raw buffer (left uninitialized: only the arena writes it),
    // so a plan touching few parents calls no allocator.
    static constexpr std::size_t kInlineScratchBytes = 4 * 1024;
    alignas(std::max_align_t) std::byte scratch_buffer_[kInlineScratchBytes];
    std::pmr::monotonic_buffer_resource scratch_{scratch_buffer_, sizeof(scratch_buffer_)};
    // Occupants left per parent a Remove touched; untouched parents keep the
    // pool's own count.
    ParentOccupancy remaining_occupied_{&scratch_};
    std::vector<std::vector<std::int64_t>> holes_by_bucket_;
    std::int64_t raw_empty_parent_count_{0};
    std::int64_t reserved_parent_count_{0};
    mutable std::vector<std::int64_t> pair_scratch_;
};

}  // namespace tokenspeed
