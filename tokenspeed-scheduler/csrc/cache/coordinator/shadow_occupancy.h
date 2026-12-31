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
    ShadowOccupancy(const BlockPool& pool, std::span<const CacheGroup> groups)
        : pool_{pool},
          groups_{groups},
          holes_by_bucket_(groups.size()),
          empty_parent_count_{pool.NumEmptyLcmBlocks()},
          has_l1_mapped_host_{pool.HasL1MappedHostGroups()} {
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

    // Missing shared LCM parents only: L1 mapped host groups live in their own
    // block pools and never compete for shared parents.
    std::int64_t SharedParentShortfall(std::span<const BlockPlacementDemand> block_demands) const {
        _assert(block_demands.size() == groups_.size(), "a shadow fit takes one demand per group");
        const auto& tails = pool_.HostTails();
        const auto spill_holes = tails ? holes_by_bucket_[tails->SpillGroupId()].front() : 0;
        std::int64_t parents_needed = 0;
        for (std::size_t i = 0; i < groups_.size(); ++i) {
            const auto group_id = static_cast<std::uint32_t>(i);
            if (has_l1_mapped_host_ && pool_.IsL1MappedHostGroup(group_id)) [[unlikely]] {
                continue;
            }
            const std::span<std::int64_t> scratch =
                block_demands[i].same_bucket_pairs == 0
                    ? std::span<std::int64_t>{}
                    : std::span<std::int64_t>(pair_scratch_).first(holes_by_bucket_[i].size());
            const auto& demand = block_demands[i];
            const auto blocks = BlocksByBucketWithPairs(demand, holes_by_bucket_[i], scratch);
            parents_needed +=
                pool_.ParentsNeeded(group_id, blocks, holes_by_bucket_[i], demand.any_bucket_blocks, spill_holes);
        }
        return std::max<std::int64_t>(parents_needed - empty_parent_count_, 0);
    }

    // Missing blocks in one L1 mapped host group's own single-bucket block pool.
    std::int64_t L1MappedHostGroupShortfall(std::uint32_t group_id, const BlockPlacementDemand& demand) const {
        _assert(group_id < groups_.size() && pool_.IsL1MappedHostGroup(group_id),
                "L1 mapped host shortfall requires an L1 mapped host group");
        _assert(holes_by_bucket_[group_id].size() == 1, "L1 mapped host group has a single bucket");
        return std::max<std::int64_t>(demand.TotalBlocks() - holes_by_bucket_[group_id].front(), 0);
    }

    // Counts missing shared parents and missing L1 mapped Host blocks.
    std::int64_t ParentShortfall(std::span<const BlockPlacementDemand> block_demands) const {
        auto shortfall = SharedParentShortfall(block_demands);
        if (!has_l1_mapped_host_) return shortfall;
        for (const auto group : pool_.L1MappedHostGroups())
            shortfall += L1MappedHostGroupShortfall(group, block_demands[group]);
        return shortfall;
    }

    // Group i's holes per bucket as the tentative victims would leave them.
    std::span<const std::int64_t> HolesByBucket(std::size_t i) const { return holes_by_bucket_[i]; }

    std::size_t TouchedParents() const { return remaining_occupied_.size(); }

    void CopyFrom(const ShadowOccupancy& other) {
        _assert(&pool_ == &other.pool_ && groups_.size() == other.groups_.size(),
                "ShadowOccupancy::CopyFrom requires matching pool and groups");
        remaining_occupied_.CopyFrom(other.remaining_occupied_);
        holes_by_bucket_ = other.holes_by_bucket_;
        empty_parent_count_ = other.empty_parent_count_;
        has_l1_mapped_host_ = other.has_l1_mapped_host_;
    }

private:
    void removeSlot(std::uint32_t group_id, CacheBlockLocation location) {
        auto& occupied =
            remaining_occupied_.GetOrInsert(location.lcm_block_id, pool_.OccupiedCount(location.lcm_block_id));
        _assert(occupied > 0, "the shadow released the same location twice");
        auto& holes = holes_by_bucket_[group_id];
        ++holes[static_cast<std::size_t>(location.slot_index) % holes.size()];
        --occupied;
        if (occupied != 0 || (has_l1_mapped_host_ && pool_.IsL1MappedHostParent(location.lcm_block_id))) return;
        const auto per_bucket = pool_.Packing(group_id) / static_cast<std::int64_t>(holes.size());
        for (auto& bucket : holes) bucket -= per_bucket;
        ++empty_parent_count_;
    }

    void restoreSlot(std::uint32_t group_id, CacheBlockLocation location) {
        auto* occupied = remaining_occupied_.Find(location.lcm_block_id);
        _assert(occupied != nullptr, "a restored location has no shadow occupancy");
        auto& holes = holes_by_bucket_[group_id];
        const auto slots = pool_.LocationSlotCount(group_id);
        _assert(*occupied < slots, "restoring a location overflowed its parent");
        if (*occupied == 0 && !(has_l1_mapped_host_ && pool_.IsL1MappedHostParent(location.lcm_block_id))) {
            _assert(empty_parent_count_ > 0, "restoring a location underflowed the empty parents");
            --empty_parent_count_;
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
    std::int64_t empty_parent_count_{0};
    bool has_l1_mapped_host_{false};
    mutable std::vector<std::int64_t> pair_scratch_;
};

}  // namespace tokenspeed
