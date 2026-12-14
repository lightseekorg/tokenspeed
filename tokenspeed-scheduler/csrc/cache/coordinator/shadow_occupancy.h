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
          empty_parent_count_{pool.NumEmptyLcmBlocks()},
          has_l1_mapped_host_{pool.HasL1MappedHostGroups()} {
        bucket_offsets_.reserve(groups_.size() + 1);
        std::size_t total_buckets = 0;
        for (std::size_t i = 0; i < groups_.size(); ++i) {
            bucket_offsets_.push_back(total_buckets);
            const std::span<const std::int64_t> holes = pool_.FreeSlotsByBucket(static_cast<std::uint32_t>(i));
            total_buckets +=
                holes.empty() ? static_cast<std::size_t>(groups_[i].Allocator().ShardCount()) : holes.size();
        }
        bucket_offsets_.push_back(total_buckets);
        holes_.reserve(total_buckets);
        for (std::size_t i = 0; i < groups_.size(); ++i) {
            const std::span<const std::int64_t> holes = pool_.FreeSlotsByBucket(static_cast<std::uint32_t>(i));
            if (holes.empty()) {
                // Never allocated: no bound parent.
                holes_.insert(holes_.end(), static_cast<std::size_t>(groups_[i].Allocator().ShardCount()), 0);
            } else {
                holes_.insert(holes_.end(), holes.begin(), holes.end());
            }
        }
    }

    // Zero-eviction fit directly against the pool's current bucket holes and
    // empty parents, without copying hole tables or constructing a shadow.
    static bool FitsPool(const BlockPool& pool, std::span<const CacheGroup> groups,
                         std::span<const BlockPlacementDemand> block_demands) {
        _assert(block_demands.size() == groups.size(), "a pool fit takes one demand per group");
        std::array<std::int64_t, 16> zero_inline{};
        std::array<std::int64_t, 16> scratch_inline{};
        std::vector<std::int64_t> zero_heap;
        std::vector<std::int64_t> scratch_heap;
        const std::int64_t empty_parents = pool.NumEmptyLcmBlocks();
        const bool has_l1_mapped_host = pool.HasL1MappedHostGroups();
        std::int64_t parents_needed = 0;
        for (std::size_t i = 0; i < groups.size(); ++i) {
            const auto group_id = static_cast<std::uint32_t>(i);
            std::span<const std::int64_t> holes = pool.FreeSlotsByBucket(group_id);
            if (has_l1_mapped_host && pool.IsL1MappedHostGroup(group_id)) [[unlikely]] {
                _assert(holes.size() == 1, "L1 mapped host group has a single bucket");
                if (block_demands[i].TotalBlocks() > holes.front()) {
                    return false;
                }
                continue;
            }
            const auto shards = static_cast<std::size_t>(groups[i].Allocator().ShardCount());
            if (holes.empty()) {
                if (shards <= zero_inline.size()) {
                    holes = std::span<const std::int64_t>(zero_inline).first(shards);
                } else {
                    zero_heap.assign(shards, 0);
                    holes = zero_heap;
                }
            }
            std::span<std::int64_t> scratch;
            if (block_demands[i].same_bucket_pairs > 0) {
                if (shards <= scratch_inline.size()) {
                    scratch = std::span<std::int64_t>(scratch_inline).first(shards);
                } else {
                    scratch_heap.resize(shards);
                    scratch = scratch_heap;
                }
            }
            parents_needed += ParentsNeededForBucketsAndPairs(block_demands[i], holes, pool.Packing(group_id), scratch);
            if (parents_needed > empty_parents) {
                return false;
            }
        }
        return true;
    }

    // Shadow holes follow the pool's own bookkeeping: a parent whose last
    // occupant leaves takes its holes with it into the empty FIFO, and every
    // bucket owned packing / shard_count of them.
    void Remove(std::uint32_t group_id, CacheBlockLocation location) {
        _assert(pool_.BoundGroup(location.lcm_block_id) == group_id, "a released location belongs to another group");
        std::int32_t& occupied =
            remaining_occupied_.GetOrInsert(location.lcm_block_id, pool_.OccupiedCount(location.lcm_block_id));
        _assert(occupied > 0, "the shadow released the same location twice");
        const GroupAllocator& allocator = groups_[group_id].Allocator();
        const std::span<std::int64_t> holes = holesSpan(group_id);
        const auto bucket = static_cast<std::size_t>(allocator.BucketOf(location));
        if (has_l1_mapped_host_ && pool_.IsL1MappedHostParent(location.lcm_block_id)) [[unlikely]] {
            --occupied;
            ++holes[bucket];
        } else if (occupied == 1) {
            const std::int64_t per_bucket = pool_.Packing(group_id) / allocator.ShardCount();
            for (std::int64_t& bucket_holes : holes) {
                bucket_holes -= per_bucket;
            }
            ++holes[bucket];
            occupied = 0;
            ++empty_parent_count_;
        } else {
            --occupied;
            ++holes[bucket];
        }
    }

    void Restore(std::uint32_t group_id, CacheBlockLocation location) {
        auto* count = remaining_occupied_.Find(location.lcm_block_id);
        _assert(count != nullptr, "a restored location has no shadow occupancy");
        std::int32_t& occupied = *count;
        const GroupAllocator& allocator = groups_[group_id].Allocator();
        const std::span<std::int64_t> holes = holesSpan(group_id);
        const auto bucket = static_cast<std::size_t>(allocator.BucketOf(location));
        if (has_l1_mapped_host_ && pool_.IsL1MappedHostParent(location.lcm_block_id)) [[unlikely]] {
            _assert(occupied < pool_.L1MappedHostBlockCount(group_id),
                    "restoring a location overflowed its L1 mapped host pool");
            ++occupied;
            --holes[bucket];
        } else {
            const std::int32_t slots = pool_.Packing(group_id);
            if (occupied == 0) {
                _assert(empty_parent_count_ > 0, "restoring a location underflowed the empty parents");
                --empty_parent_count_;
                occupied = 1;
                const std::int64_t per_bucket = slots / allocator.ShardCount();
                for (std::int64_t& bucket_holes : holes) {
                    bucket_holes += per_bucket;
                }
                --holes[bucket];
            } else {
                _assert(occupied < slots, "restoring a location overflowed its parent");
                ++occupied;
                --holes[bucket];
            }
        }
    }

    // Each group's placement demand uses its holes and a share of the
    // pool's empty parents, respecting fixed buckets and same-bucket pairs.
    bool Fits(std::span<const BlockPlacementDemand> block_demands) const { return ParentShortfall(block_demands) == 0; }

    // Missing shared LCM parents only: L1 mapped host groups live in their own
    // block pools and never compete for shared parents.
    std::int64_t SharedParentShortfall(std::span<const BlockPlacementDemand> block_demands) const {
        _assert(block_demands.size() == groups_.size(), "a shadow fit takes one demand per group");
        std::int64_t parents_needed = 0;
        for (std::size_t i = 0; i < groups_.size(); ++i) {
            const auto group_id = static_cast<std::uint32_t>(i);
            if (has_l1_mapped_host_ && pool_.IsL1MappedHostGroup(group_id)) [[unlikely]] {
                continue;
            }
            const std::span<const std::int64_t> holes = HolesByBucket(i);
            std::span<std::int64_t> scratch;
            if (block_demands[i].same_bucket_pairs > 0) {
                if (pair_scratch_.size() < holes.size()) {
                    pair_scratch_.resize(holes.size());
                }
                scratch = std::span<std::int64_t>(pair_scratch_).first(holes.size());
            }
            parents_needed +=
                ParentsNeededForBucketsAndPairs(block_demands[i], holes, pool_.Packing(group_id), scratch);
        }
        return std::max<std::int64_t>(parents_needed - empty_parent_count_, 0);
    }

    // Missing blocks in one L1 mapped host group's own single-bucket block pool.
    std::int64_t L1MappedHostGroupShortfall(std::uint32_t group_id, const BlockPlacementDemand& demand) const {
        _assert(group_id < groups_.size() && pool_.IsL1MappedHostGroup(group_id),
                "L1 mapped host shortfall requires an L1 mapped host group");
        const std::span<const std::int64_t> holes = HolesByBucket(group_id);
        _assert(holes.size() == 1, "L1 mapped host group has a single bucket");
        return std::max<std::int64_t>(demand.TotalBlocks() - holes.front(), 0);
    }

    // The missing shared parents plus the missing L1 mapped host blocks: zero
    // exactly when the demand fits. A Remove lowers it by at most one. It either adds
    // one hole, which shortens any bucket's and the total shortfall by at
    // most one block, or it empties its parent: one more empty parent, and
    // only holes leave. With pairs too, as NextPairBucket's buckets need the
    // fewest parents of any choice. So a demand short by n parents cannot fit
    // before n more Removes, and a planner need not ask again before then.
    std::int64_t ParentShortfall(std::span<const BlockPlacementDemand> block_demands) const {
        _assert(block_demands.size() == groups_.size(), "a shadow fit takes one demand per group");
        std::int64_t parents_needed = 0;
        std::int64_t l1_mapped_host_shortfall = 0;
        for (std::size_t i = 0; i < groups_.size(); ++i) {
            const auto group_id = static_cast<std::uint32_t>(i);
            if (has_l1_mapped_host_ && pool_.IsL1MappedHostGroup(group_id)) [[unlikely]] {
                l1_mapped_host_shortfall += L1MappedHostGroupShortfall(group_id, block_demands[i]);
                continue;
            }
            const std::span<const std::int64_t> holes = HolesByBucket(i);
            std::span<std::int64_t> scratch;
            if (block_demands[i].same_bucket_pairs > 0) {
                if (pair_scratch_.size() < holes.size()) {
                    pair_scratch_.resize(holes.size());
                }
                scratch = std::span<std::int64_t>(pair_scratch_).first(holes.size());
            }
            parents_needed +=
                ParentsNeededForBucketsAndPairs(block_demands[i], holes, pool_.Packing(group_id), scratch);
        }
        return std::max<std::int64_t>(parents_needed - empty_parent_count_, 0) + l1_mapped_host_shortfall;
    }

    // Group i's holes per bucket as the tentative victims would leave them.
    std::span<const std::int64_t> HolesByBucket(std::size_t i) const noexcept {
        const std::size_t begin = bucket_offsets_[i];
        return std::span<const std::int64_t>(holes_.data() + begin, bucket_offsets_[i + 1] - begin);
    }

    std::size_t TouchedParents() const noexcept { return remaining_occupied_.size(); }

private:
    std::span<std::int64_t> holesSpan(std::size_t i) noexcept {
        const std::size_t begin = bucket_offsets_[i];
        return std::span<std::int64_t>(holes_.data() + begin, bucket_offsets_[i + 1] - begin);
    }

    const BlockPool& pool_;
    std::span<const CacheGroup> groups_;
    // Holds remaining_occupied_, the flattened per-bucket hole counts, and
    // pair scratch until the shadow dies, first in the shadow's own raw buffer
    // (left uninitialized: only the arena writes it), so a plan touching few
    // parents calls no allocator.
    static constexpr std::size_t kInlineScratchBytes = 4 * 1024;
    alignas(std::max_align_t) std::array<std::byte, kInlineScratchBytes> scratch_buffer_;
    std::pmr::monotonic_buffer_resource scratch_{scratch_buffer_.data(), scratch_buffer_.size()};
    // Occupants left per parent a Remove touched; untouched parents keep the
    // pool's own count.
    ParentOccupancy remaining_occupied_{&scratch_};
    std::pmr::vector<std::size_t> bucket_offsets_{&scratch_};
    std::pmr::vector<std::int64_t> holes_{&scratch_};
    std::int64_t empty_parent_count_{0};
    bool has_l1_mapped_host_{false};
    // The demand with a fit's pairs in place, sized lazily to the widest
    // group's buckets that actually carries same-bucket pairs.
    mutable std::pmr::vector<std::int64_t> pair_scratch_{&scratch_};
};

}  // namespace tokenspeed
