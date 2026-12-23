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
#include <deque>
#include <limits>
#include <memory>
#include <memory_resource>
#include <new>
#include <optional>
#include <set>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

#include "cache/core/block_placement_demand.h"
#include "cache/core/cache_block_ref.h"
#include "cache/core/fixed_slot_resource.h"
#include "cache/core/host_tail_pool.h"
#include "cache/core/prefetch.h"
#include "utils.h"

namespace tokenspeed {

// Empty parents a group must open to place blocks_by_bucket[b] blocks in each
// bucket b plus any_bucket_blocks blocks in any bucket, given holes_by_bucket[b] free
// slots already in its bound parents. An opened parent gives every bucket
// packing / B slots at once, so the bucket demands share the opened parents
// rather than summing; the blocks without a fixed bucket take whatever holes the bucket
// demands leave. The pool's exact acquire, the coordinator's snapshot probe
// and the admission planner's shadow fit all answer with this one formula.
inline std::int64_t ParentsNeededForBuckets(std::span<const std::int64_t> blocks_by_bucket,
                                            std::span<const std::int64_t> holes_by_bucket,
                                            std::int64_t any_bucket_blocks, std::int64_t packing) {
    _assert(!blocks_by_bucket.empty() && blocks_by_bucket.size() == holes_by_bucket.size(),
            "bucket demand and holes must cover the same shard count");
    const auto buckets = static_cast<std::int64_t>(blocks_by_bucket.size());
    _assert(packing > 0 && (buckets == 1 || packing % buckets == 0) && any_bucket_blocks >= 0,
            "bucket count must divide the parent packing and dense demand must be non-negative");
    // Every eviction candidate asks again; one slot per parent or bucket, the
    // common geometry, skips the integer divisions.
    const auto parents_for = [](std::int64_t blocks, std::int64_t slots_per_parent) {
        return slots_per_parent == 1 ? blocks : CeilDiv(blocks, slots_per_parent);
    };
    const std::int64_t per_parent = buckets == 1 ? packing : packing / buckets;
    std::int64_t parents = 0;
    std::int64_t total_need = any_bucket_blocks;
    std::int64_t total_holes = 0;
    for (std::size_t b = 0; b < blocks_by_bucket.size(); ++b) {
        _assert(blocks_by_bucket[b] >= 0 && holes_by_bucket[b] >= 0, "bucket demand and holes must be non-negative");
        const std::int64_t short_by = std::max<std::int64_t>(blocks_by_bucket[b] - holes_by_bucket[b], 0);
        parents = std::max(parents, parents_for(short_by, per_parent));
        total_need += blocks_by_bucket[b];
        total_holes += holes_by_bucket[b];
    }
    const std::int64_t total_short = std::max<std::int64_t>(total_need - total_holes, 0);
    return std::max(parents, parents_for(total_short, packing));
}

// Where pairs of blocks go when a pair's two blocks must share a bucket but
// which bucket is free to choose (a tail block an admission allocates beside
// its copy-in block): one pair at a time, into the bucket with the most holes
// left over after blocks_by_bucket -- the blocks wanted per bucket so far, the pairs
// before it included -- the lowest such bucket on ties. Under
// ParentsNeededForBuckets no other choice needs fewer parents: the pairs add
// the same blocks to the total whatever buckets they take, and filling the
// least short bucket first keeps the largest bucket shortfall as small as it
// can be.
inline std::size_t NextPairBucket(std::span<const std::int64_t> blocks_by_bucket,
                                  std::span<const std::int64_t> holes_by_bucket) {
    _assert(!blocks_by_bucket.empty() && blocks_by_bucket.size() == holes_by_bucket.size(),
            "bucket demand and holes must cover the same shard count");
    std::size_t best = 0;
    for (std::size_t b = 1; b < blocks_by_bucket.size(); ++b) {
        if (holes_by_bucket[b] - blocks_by_bucket[b] > holes_by_bucket[best] - blocks_by_bucket[best]) {
            best = b;
        }
    }
    return best;
}

// The bucket each pair in block_demand takes (NextPairBucket).
inline std::vector<std::int32_t> AssignPairBuckets(const BlockPlacementDemand& block_demand,
                                                   std::span<const std::int64_t> holes_by_bucket) {
    _assert(block_demand.same_bucket_pairs >= 0, "pair demand must be non-negative");
    std::vector<std::int64_t> blocks_with_pairs = block_demand.blocks_by_bucket;
    std::vector<std::int32_t> buckets;
    buckets.reserve(static_cast<std::size_t>(block_demand.same_bucket_pairs));
    for (std::int64_t pair = 0; pair < block_demand.same_bucket_pairs; ++pair) {
        const std::size_t bucket = NextPairBucket(blocks_with_pairs, holes_by_bucket);
        blocks_with_pairs[bucket] += 2;
        buckets.push_back(static_cast<std::int32_t>(bucket));
    }
    return buckets;
}

inline std::span<const std::int64_t> BlocksByBucketWithPairs(const BlockPlacementDemand& block_demand,
                                                             std::span<const std::int64_t> holes_by_bucket,
                                                             std::span<std::int64_t> scratch) {
    if (block_demand.same_bucket_pairs == 0) return block_demand.blocks_by_bucket;
    _assert(block_demand.same_bucket_pairs > 0 && scratch.size() == block_demand.blocks_by_bucket.size(),
            "pairs need one scratch entry per bucket");
    std::ranges::copy(block_demand.blocks_by_bucket, scratch.begin());
    for (std::int64_t pair = 0; pair < block_demand.same_bucket_pairs; ++pair) {
        scratch[NextPairBucket(scratch, holes_by_bucket)] += 2;
    }
    return scratch;
}

inline std::int64_t ParentsNeededForBucketsAndPairs(const BlockPlacementDemand& block_demand,
                                                    std::span<const std::int64_t> holes_by_bucket, std::int64_t packing,
                                                    std::span<std::int64_t> scratch) {
    const auto blocks = BlocksByBucketWithPairs(block_demand, holes_by_bucket, scratch);
    return ParentsNeededForBuckets(blocks, holes_by_bucket, block_demand.any_bucket_blocks, packing);
}

// Physical LCM placement only. It deliberately has no cache key, LRU node,
// CacheBlock pointer, or ownership count.
class BlockPool {
public:
    struct ReleaseCounts {
        std::uint64_t child_slots{0};
        std::uint64_t parents{0};
    };
    ReleaseCounts Released(std::uint32_t group_id) const noexcept { return placement(group_id).released; }

    explicit BlockPool(std::int32_t num_lcm_blocks, std::vector<std::int32_t> slots_per_group,
                       std::optional<HostTailConfig> tails = std::nullopt)
        : tails_(tails ? std::make_shared<HostTailPool>(*tails, num_lcm_blocks, slots_per_group) : nullptr),
          control_memory_{tails_ ? SlotShape::Of<TailControl>() : SlotShape::Of<Control>(), 256,
                          std::pmr::new_delete_resource()},
          num_lcm_blocks_{num_lcm_blocks},
          lcm_blocks_(checkedLcmBlockCount(num_lcm_blocks)),
          group_availability_(slots_per_group.size() + (tails_ ? 1 : 0)) {
        if (tails_) slots_per_group.push_back(tails_->Config().tail_slots_per_parent);
        for (std::size_t group_id = 0; group_id < slots_per_group.size(); ++group_id) {
            const auto packing = slots_per_group[group_id];
            _assert(packing > 0, "slots_per_parent must be > 0");
            _assert(static_cast<std::int64_t>(num_lcm_blocks) * packing <= std::numeric_limits<std::int32_t>::max(),
                    "group cache page count exceeds int32 range");
            group_availability_[group_id].packing = packing;
            if (packing > kInlineOccupancySlots) {
                // Rounded up without overflowing near the int32 maximum.
                const auto words = packing / kInlineOccupancySlots + (packing % kInlineOccupancySlots != 0 ? 1 : 0);
                wide_occupancy_words_ = std::max(wide_occupancy_words_, static_cast<std::size_t>(words));
            }
        }
        if (tails_) RegisterGroup(tails_->SpillGroupId(), tails_->Config().tail_slots_per_parent, 1);
        // Ids 1..num_lcm_blocks, counted so that INT32_MAX ends the loop.
        for (std::int32_t i = 0; i < num_lcm_blocks; ++i) {
            free_parent_ids_.push_back(i + 1);
        }
    }

    // RAII hook invoked when Release() decrements a shared LCM parent's
    // occupied_count while the parent still holds at least one occupant.
    // Confined to the scheduler control thread; at most one hook per group.
    class ParentReleaseHook {
    public:
        using Callback = void (*)(void*, std::int32_t, std::int32_t) noexcept;

        ParentReleaseHook() noexcept = default;
        ParentReleaseHook(const ParentReleaseHook&) = delete;
        ParentReleaseHook& operator=(const ParentReleaseHook&) = delete;
        ~ParentReleaseHook() noexcept { Reset(); }

        void Bind(BlockPool& pool, std::uint32_t group_id, Callback callback, void* context) noexcept;
        void Reset() noexcept;

    private:
        friend class BlockPool;

        void notify(std::int32_t lcm_block_id, std::int32_t remaining_occupied) const noexcept {
            callback_(context_, lcm_block_id, remaining_occupied);
        }

        BlockPool* pool_{nullptr};
        std::uint32_t group_id_{0};
        Callback callback_{nullptr};
        void* context_{nullptr};
    };

    BlockPool(const BlockPool&) = delete;
    BlockPool& operator=(const BlockPool&) = delete;
    ~BlockPool() noexcept {
        for (GroupAvailability& group : group_availability_) {
            if (group.parent_release_hook != nullptr) {
                group.parent_release_hook->Reset();
            }
        }
        FatalCheck(NumOccupiedSlots() == 0, "BlockPool destroyed with live block references");
    }

    const std::shared_ptr<HostTailPool>& HostTails() const { return tails_; }

    struct LocationParentRange {
        std::int32_t first{1};
        std::int32_t count{0};
    };

    template <class Visit>
    void VisitBlockSlots(std::uint32_t group_id, CacheBlockLocation location, Visit visit) const {
        visit(group_id, location);
        if (!tails_ || !tails_->Owns(group_id)) return;
        tails_->VisitSpills(ResolveCacheBlockId(group_id, location),
                            [&](CacheBlockLocation spill) { visit(tails_->SpillGroupId(), spill); });
    }

    // Only the shared parents count toward GPU capacity.
    std::int32_t NumLcmBlocks() const noexcept { return num_lcm_blocks_; }
    bool IsL1MappedHostParent(std::int32_t id) const noexcept { return id > num_lcm_blocks_; }
    bool HasL1MappedHostGroups() const noexcept { return !l1_mapped_host_groups_.empty(); }
    bool IsL1MappedHostGroup(std::uint32_t group_id) const noexcept {
        return placement(group_id).l1_mapped_host != nullptr;
    }
    std::span<const std::uint32_t> L1MappedHostGroups() const noexcept { return l1_mapped_host_groups_; }
    std::int32_t L1MappedHostBlockCount(std::uint32_t group_id) const {
        const auto& group = placement(group_id);
        _assert(group.l1_mapped_host != nullptr, "group is not an L1 mapped host pool");
        return group.l1_mapped_host->usable_blocks;
    }
    std::size_t L1MappedHostGroupIndex(std::uint32_t group_id) const {
        const auto& group = placement(group_id);
        _assert(group.l1_mapped_host != nullptr, "group is not an L1 mapped host pool");
        return group.l1_mapped_host->group_index;
    }
    std::size_t L1MappedHostParentIndex(std::int32_t location_parent) const noexcept {
        FatalCheck(IsL1MappedHostParent(location_parent), "location parent is not an L1 mapped host parent");
        const auto idx = static_cast<std::size_t>(location_parent - num_lcm_blocks_ - 1);
        FatalCheck(idx < l1_mapped_host_groups_.size(), "L1 mapped host location parent id out of range");
        return idx;
    }
    std::int32_t LocationSlotCount(std::uint32_t group_id) const noexcept {
        const auto& group = placement(group_id);
        return group.l1_mapped_host ? group.l1_mapped_host->usable_blocks : group.packing;
    }
    LocationParentRange LocationParents(std::uint32_t group_id) const noexcept {
        const auto& group = placement(group_id);
        if (group.l1_mapped_host) [[unlikely]] {
            return {.first = group.l1_mapped_host->location_parent, .count = 1};
        }
        return {.first = 1, .count = num_lcm_blocks_};
    }
    std::int32_t NumAvailableSlots(std::uint32_t group_id) const {
        const std::size_t available = availableBlocks(group_id);
        _assert(available <= static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()),
                "available slot count exceeds int32 range");
        return static_cast<std::int32_t>(available);
    }
    std::int64_t ParentsNeeded(std::uint32_t group_id, std::span<const std::int64_t> blocks_by_bucket,
                               std::span<const std::int64_t> holes_by_bucket, std::int64_t any_bucket_blocks,
                               std::int64_t spill_holes) const {
        const auto parents =
            ParentsNeededForBuckets(blocks_by_bucket, holes_by_bucket, any_bucket_blocks, Packing(group_id));
        if (!tails_ || !tails_->Owns(group_id)) return parents;
        auto blocks = any_bucket_blocks;
        for (auto count : blocks_by_bucket) blocks += count;
        return parents + tails_->Config().ParentsNeeded(blocks, spill_holes);
    }

    std::int32_t NumEmptyLcmBlocks() const noexcept { return static_cast<std::int32_t>(free_parent_ids_.size()); }

    // Unoccupied child slots in parents already bound to this group.
    std::int32_t NumFreeSlots(std::uint32_t group_id) const noexcept {
        return static_cast<std::int32_t>(placement(group_id).FreeSlots());
    }
    // The same holes, per bucket (slot % shard_count). Buckets exist once
    // the group is registered; an unregistered group has none.
    std::span<const std::int64_t> FreeSlotsByBucket(std::uint32_t group_id) const noexcept {
        return placement(group_id).free_slots_by_bucket;
    }

    std::int32_t Packing(std::uint32_t group_id) const {
        const std::int32_t packing = placement(group_id).packing;
        _assert(packing > 0, "L1 mapped host groups have no LCM packing");
        return packing;
    }

    // Minimum occupied slots in a bound parent, or the packing when this
    // group has no bound parent. Full parents need not appear in the hole
    // indexes; every partial parent appears in at least one bucket's order.
    std::int32_t MinimumParentOccupancy(std::uint32_t group_id) const {
        _assert(!IsL1MappedHostGroup(group_id), "L1 mapped host groups have no shared parents");
        const GroupAvailability& group = placement(group_id);
        std::int32_t minimum = group.packing;
        for (const auto& parents : group.parents_by_bucket) {
            if (!parents.empty()) {
                minimum = std::min(minimum, -parents.rbegin()->first);
            }
        }
        return minimum;
    }

    std::int32_t ResolveCacheBlockId(std::uint32_t group_id, CacheBlockLocation location) const {
        const auto& group = placement(group_id);
        if (const auto& mapped = group.l1_mapped_host) [[unlikely]] {
            _assert(location.lcm_block_id == mapped->location_parent,
                    "L1 mapped host location belongs to another group");
            _assert(location.slot_index >= 0 && location.slot_index < mapped->usable_blocks,
                    "cache block slot is out of range");
            return location.slot_index + 1;
        }
        _assert(!IsL1MappedHostParent(location.lcm_block_id), "shared group cannot resolve L1 mapped host parent");
        _assert(location.lcm_block_id > 0 && location.lcm_block_id <= num_lcm_blocks_,
                "LCM block id is outside the owning pool");
        const std::int32_t packing = group.packing;
        _assert(location.slot_index >= 0 && location.slot_index < packing, "cache block slot is out of range");
        const std::int64_t id =
            1 + (static_cast<std::int64_t>(location.lcm_block_id) - 1) * packing + location.slot_index;
        _assert(id <= std::numeric_limits<std::int32_t>::max(), "cache block id exceeds int32 range");
        return static_cast<std::int32_t>(id);
    }

    // Fix placement geometry before this group allocates any blocks. Repeated
    // registration is allowed only with the same geometry, including after free.
    void RegisterGroup(std::uint32_t group_id, std::int32_t packing, std::int32_t shard_count) {
        _assert(!IsL1MappedHostGroup(group_id), "cannot register an L1 mapped host group as shared");
        _assert(packing > 0 && shard_count > 0 && packing % shard_count == 0,
                "shard_count must be positive and divide parent packing");
        GroupAvailability& group = placement(group_id);
        _assert(group.packing == packing, "cache group packing changed after construction");
        if (group.parents_by_bucket.empty()) {
            group.parents_by_bucket.resize(static_cast<std::size_t>(shard_count));
            group.free_slots_by_bucket.assign(static_cast<std::size_t>(shard_count), 0);
        } else {
            _assert(group.packing == packing && group.parents_by_bucket.size() == static_cast<std::size_t>(shard_count),
                    "cache group geometry changed after registration");
        }
    }

    // Use one location namespace per L1 mapped host group so existing block
    // references and prefix indexes can identify its blocks. L1 mapped host
    // blocks live outside lcm_blocks_ and never enter the shared FIFO. Slot s
    // represents physical block s + 1.
    void RegisterL1MappedHostGroup(std::uint32_t group_id, std::int32_t usable_blocks) {
        GroupAvailability& group = placement(group_id);
        _assert(usable_blocks > 0 && !group.l1_mapped_host && group.parents_by_bucket.empty() &&
                    group.free_slots_by_bucket.empty(),
                "register an L1 mapped host group once");
        _assert(l1_mapped_host_groups_.size() <
                    static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max() - num_lcm_blocks_),
                "L1 mapped host location parent id exceeds int32 range");
        auto mapped = std::make_unique<L1MappedHostSlots>();
        mapped->group_index = l1_mapped_host_groups_.size();
        mapped->location_parent = num_lcm_blocks_ + 1 + static_cast<std::int32_t>(mapped->group_index);
        mapped->usable_blocks = usable_blocks;
        // Returning a block from a reference destructor must never allocate.
        mapped->recycled.reserve(static_cast<std::size_t>(usable_blocks));
        if (usable_blocks > kInlineOccupancySlots) {
            const auto words =
                CeilDiv(static_cast<std::size_t>(usable_blocks), static_cast<std::size_t>(kInlineOccupancySlots));
            mapped->wide_occupied = std::make_unique<std::uint64_t[]>(words);
        }
        std::vector<std::int64_t> free_slots(1, usable_blocks);
        l1_mapped_host_groups_.push_back(group_id);
        group.packing = 0;
        group.free_slots_by_bucket = std::move(free_slots);
        group.l1_mapped_host = std::move(mapped);
    }

    CacheBlockRef AcquireBlock(std::uint32_t group_id) {
        if (availableBlocks(group_id) == 0) return {};
        CacheBlockRef block;
        acquireAvailableBlocks(group_id, std::span{&block, 1}, {});
        return block;
    }

    std::vector<CacheBlockRef> AcquireBlocks(std::uint32_t group_id, std::int32_t num) {
        return AcquireBlocks(group_id, num, {});
    }

    std::vector<CacheBlockRef> AcquireBlocks(std::uint32_t group_id, std::int32_t num,
                                             std::span<const std::int32_t> bucket_loads) {
        if (num <= 0) {
            return {};
        }
        if (bucket_loads.size() > 1) {
            _assert(!IsL1MappedHostGroup(group_id), "L1 mapped host blocks use a single bucket");
            _assert(placement(group_id).parents_by_bucket.size() == bucket_loads.size(),
                    "allocation loads must match the registered shard_count");
            for (std::int32_t load : bucket_loads) {
                _assert(load >= 0, "allocation bucket loads must be non-negative");
            }
        }
        if (availableBlocks(group_id) < static_cast<std::size_t>(num)) return {};
        std::vector<CacheBlockRef> blocks(static_cast<std::size_t>(num));
        acquireAvailableBlocks(group_id, blocks, bucket_loads);
        return blocks;
    }

    // Retraction and restore must preserve each block's shard (slot % shard_count)
    // in input order on every rank. Insufficient capacity leaves placement unchanged.
    std::vector<CacheBlockRef> AcquireBlocksInBuckets(std::uint32_t group_id, std::span<const std::int32_t> buckets) {
        if (buckets.empty()) {
            return {};
        }
        if (IsL1MappedHostGroup(group_id)) [[unlikely]] {
            _assert(std::ranges::all_of(buckets, [](std::int32_t bucket) { return bucket == 0; }),
                    "L1 mapped host blocks use a single bucket");
            if (buckets.size() > placement(group_id).FreeSlots()) {
                return {};
            }
            std::vector<CacheBlockRef> blocks(buckets.size());
            acquireL1MappedHostBlocks(group_id, blocks);
            return blocks;
        }
        const auto packing = placement(group_id).packing;
        GroupAvailability& group = prepareAvailability(group_id, packing);
        std::vector<std::int64_t> blocks_by_bucket(group.parents_by_bucket.size(), 0);
        for (const std::int32_t bucket : buckets) {
            _assert(bucket >= 0 && static_cast<std::size_t>(bucket) < blocks_by_bucket.size(),
                    "requested bucket is outside the registered shard count");
            ++blocks_by_bucket[static_cast<std::size_t>(bucket)];
        }
        const auto spill_holes = tails_ ? NumFreeSlots(tails_->SpillGroupId()) : 0;
        if (ParentsNeeded(group_id, blocks_by_bucket, group.free_slots_by_bucket, 0, spill_holes) > NumEmptyLcmBlocks())
            return {};
        std::vector<CacheBlockRef> blocks(buckets.size());
        acquirePlacedBlocks(group_id, blocks, [&](std::size_t i, std::int32_t pending) {
            return nextLocationInBucket(group, static_cast<std::size_t>(buckets[i]), pending);
        });
        return blocks;
    }

    // One block at a given free child slot of a parent already bound to this
    // group. The one placement that names its slot: a lone request's
    // compaction (LoneRequestAdmission::Compact) moves a block into a
    // hole of one of the request's own denser parents, where the hole-first
    // order of nextLocation (most occupied parent first, then the FIFO) could
    // pick another parent or the block's own.
    CacheBlockRef AcquireBlockAt(std::uint32_t group_id, CacheBlockLocation location) {
        _assert(!IsL1MappedHostGroup(group_id) && !IsL1MappedHostParent(location.lcm_block_id),
                "only shared LCM parents can be compacted");
        const LcmBlock& parent = lcmBlock(location.lcm_block_id);
        _assert(parent.bound_group == group_id && location.slot_index >= 0 && location.slot_index < parent.slots &&
                    !parent.SlotOccupied(static_cast<std::size_t>(location.slot_index)),
                "a placed block takes a free slot of a parent bound to its group");
        if (tails_ && tails_->Owns(group_id) && NumAvailableSlots(group_id) == 0) return {};
        CacheBlockRef block;
        acquirePlacedBlocks(group_id, std::span{&block, 1}, [location](std::size_t, std::int32_t) { return location; });
        return block;
    }

    std::vector<CacheBlockRef> AcquireUpToBlocks(std::uint32_t group_id, std::int32_t max_num) {
        if (max_num <= 0) {
            return {};
        }
        const auto take = std::min(static_cast<std::size_t>(max_num), availableBlocks(group_id));
        if (take == 0) return {};
        std::vector<CacheBlockRef> blocks(take);
        acquireAvailableBlocks(group_id, blocks, {});
        return blocks;
    }

    std::optional<std::uint32_t> BoundGroup(std::int32_t lcm_block_id) const {
        if (lcm_block_id > 0 && static_cast<std::size_t>(lcm_block_id) <= lcm_blocks_.size()) [[likely]] {
            return lcm_blocks_[static_cast<std::size_t>(lcm_block_id - 1)].bound_group;
        }
        return boundGroupCold(lcm_block_id);
    }
    std::int32_t OccupiedCount(std::int32_t lcm_block_id) const {
        if (lcm_block_id > 0 && static_cast<std::size_t>(lcm_block_id) <= lcm_blocks_.size()) [[likely]] {
            return static_cast<std::int32_t>(lcm_blocks_[static_cast<std::size_t>(lcm_block_id - 1)].occupied_count);
        }
        return occupiedCountCold(lcm_block_id);
    }
    bool IsOccupied(CacheBlockLocation location) const {
        if (location.lcm_block_id > 0 && static_cast<std::size_t>(location.lcm_block_id) <= lcm_blocks_.size())
            [[likely]] {
            const LcmBlock& lcm_block = lcm_blocks_[static_cast<std::size_t>(location.lcm_block_id - 1)];
            return location.slot_index >= 0 && location.slot_index < lcm_block.slots &&
                   lcm_block.SlotOccupied(static_cast<std::size_t>(location.slot_index));
        }
        return isOccupiedCold(location);
    }
    std::int64_t NumOccupiedSlots() const noexcept {
        std::int64_t count = 0;
        for (const LcmBlock& block : lcm_blocks_) {
            count += static_cast<std::int64_t>(block.occupied_count);
        }
        for (const std::uint32_t group_id : l1_mapped_host_groups_) {
            count += static_cast<std::int64_t>(placement(group_id).l1_mapped_host->occupied_count);
        }
        return count;
    }
    // Only primary blocks have independent references in the prefix or storage index.
    std::int64_t NumOccupiedBlocks() const {
        return NumOccupiedSlots() - (tails_ ? static_cast<std::int64_t>(tails_->Occupied()) : 0);
    }
    std::vector<CacheBlockLocation> OccupiedLocations(std::int32_t lcm_block_id) const {
        _assert(!IsL1MappedHostParent(lcm_block_id), "L1 mapped host pools do not expose shared parent occupancy");
        const LcmBlock& lcm_block = lcmBlock(lcm_block_id);
        std::vector<CacheBlockLocation> locations;
        locations.reserve(lcm_block.occupied_count);
        for (std::int32_t slot = 0; slot < lcm_block.slots; ++slot) {
            if (lcm_block.SlotOccupied(static_cast<std::size_t>(slot))) {
                locations.push_back(CacheBlockLocation{.lcm_block_id = lcm_block_id, .slot_index = slot});
            }
        }
        return locations;
    }

    // A hint for a later Release(location): prefetches its LCM parent's
    // record, found by its ID alone. Parent records live as long as the pool.
    void PrefetchRelease(CacheBlockLocation location) const noexcept {
        if (location.lcm_block_id > 0 && static_cast<std::size_t>(location.lcm_block_id) <= lcm_blocks_.size())
            [[likely]] {
            PrefetchObject(lcm_blocks_[static_cast<std::size_t>(location.lcm_block_id - 1)]);
            return;
        }
        if (location.lcm_block_id > num_lcm_blocks_) [[unlikely]] {
            prefetchL1MappedHostCold(location.lcm_block_id);
        }
    }

    void Release(CacheBlockLocation location) noexcept {
        if (location.lcm_block_id <= 0 || static_cast<std::size_t>(location.lcm_block_id) > lcm_blocks_.size())
            [[unlikely]] {
            releaseCold(location);
            return;
        }
        LcmBlock& parent = lcm_blocks_[static_cast<std::size_t>(location.lcm_block_id - 1)];
        FatalCheck(location.slot_index >= 0 && location.slot_index < parent.slots,
                   "CacheBlock location has invalid slot");
        const std::size_t slot = static_cast<std::size_t>(location.slot_index);
        FatalCheck(parent.SlotOccupied(slot) && parent.occupied_count > 0, "CacheBlock location is not occupied");
        FatalCheck(parent.bound_group.has_value(), "occupied LCM parent has no bound group");
        GroupAvailability& group = placement(*parent.bound_group);
        removeAvailability(group, parent, location.lcm_block_id);
        parent.SetSlotOccupied(slot, false);
        --parent.occupied_count;
        ++group.released.child_slots;
        const std::size_t buckets = group.parents_by_bucket.size();
        ++group.free_slots_by_bucket[slot % buckets];
        if (parent.occupied_count == 0) {
            ++group.released.parents;
            // An unbound parent's slots leave the group: they belong to the
            // pool-wide empty FIFO again.
            const auto per_bucket = static_cast<std::int64_t>(static_cast<std::size_t>(parent.slots) / buckets);
            for (std::int64_t& holes : group.free_slots_by_bucket) {
                FatalCheck(holes >= per_bucket, "group free-slot count underflow on unbind");
                holes -= per_bucket;
            }
            parent.bound_group.reset();
            parent.slots = 0;  // its occupancy bits are all clear again
            parent.first_free_slots.clear();
            FatalCheck(free_parent_ids_.size() < static_cast<std::size_t>(num_lcm_blocks_), "LCM free queue overflow");
            free_parent_ids_.push_back(location.lcm_block_id);
        } else {
            auto& first = parent.first_free_slots[slot % buckets];
            first = std::min(first, location.slot_index);
            addAvailability(group, parent, location.lcm_block_id);
            if (group.parent_release_hook != nullptr) {
                group.parent_release_hook->notify(location.lcm_block_id, parent.occupied_count);
            }
        }
    }

private:
    static constexpr std::int32_t kInlineOccupancySlots = 64;
    using ParentOrder = std::pair<std::int32_t, std::int32_t>;  // -occupancy, parent ID
    struct L1MappedHostSlots {
        std::size_t group_index{0};
        std::int32_t location_parent{0};
        std::int32_t usable_blocks{0};
        std::uint32_t occupied_count{0};
        std::uint64_t inline_occupied{0};
        std::unique_ptr<std::uint64_t[]> wide_occupied;
        std::int32_t next_fresh{0};
        std::vector<std::int32_t> recycled;

        bool SlotOccupied(std::size_t slot) const noexcept {
            const std::uint64_t word =
                usable_blocks <= kInlineOccupancySlots ? inline_occupied : wide_occupied[slot / kInlineOccupancySlots];
            return ((word >> (slot % kInlineOccupancySlots)) & 1U) != 0;
        }
        void SetSlotOccupied(std::size_t slot, bool occupied) noexcept {
            std::uint64_t& word =
                usable_blocks <= kInlineOccupancySlots ? inline_occupied : wide_occupied[slot / kInlineOccupancySlots];
            const std::uint64_t bit = std::uint64_t{1} << (slot % kInlineOccupancySlots);
            word = occupied ? (word | bit) : (word & ~bit);
        }
    };
    struct GroupAvailability {
        std::int32_t packing{0};
        ReleaseCounts released;
        // Holes in bound parents, per bucket (slot % shard_count); empty
        // parents remain pool-wide. The group total is derived from this, so
        // the two cannot disagree.
        std::vector<std::int64_t> free_slots_by_bucket;
        std::vector<std::set<ParentOrder>> parents_by_bucket;
        std::unique_ptr<L1MappedHostSlots> l1_mapped_host;
        ParentReleaseHook* parent_release_hook{nullptr};

        std::size_t FreeSlots() const noexcept {
            std::int64_t total = 0;
            for (const std::int64_t holes : free_slots_by_bucket) {
                total += holes;
            }
            return static_cast<std::size_t>(total);
        }
    };
    struct LcmBlock {
        std::optional<std::uint32_t> bound_group;
        std::uint32_t occupied_count{0};
        // The bound group's packing; 0 while the parent is empty.
        std::int32_t slots{0};
        // Bit s is set while child slot s is occupied, so an empty parent's
        // bits are all clear. Up to 64 slots they live in the parent itself:
        // the occupancy bits need no other memory. A wider parent uses
        // wide_occupancy instead, allocated at its first wide binding with a
        // word per 64 slots of the pool's widest packing and kept until the
        // pool is destroyed.
        std::uint64_t occupancy{0};
        std::unique_ptr<std::uint64_t[]> wide_occupancy;
        // Only the lowest free slot per bucket is needed, not a list of all holes.
        // The packing is the sentinel for a bucket with no free slot.
        std::vector<std::int32_t> first_free_slots;

        bool SlotOccupied(std::size_t slot) const noexcept {
            const std::uint64_t word =
                slots <= kInlineOccupancySlots ? occupancy : wide_occupancy[slot / kInlineOccupancySlots];
            return ((word >> (slot % kInlineOccupancySlots)) & 1U) != 0;
        }
        void SetSlotOccupied(std::size_t slot, bool occupied) noexcept {
            std::uint64_t& word =
                slots <= kInlineOccupancySlots ? occupancy : wide_occupancy[slot / kInlineOccupancySlots];
            const std::uint64_t bit = std::uint64_t{1} << (slot % kInlineOccupancySlots);
            word = occupied ? (word | bit) : (word & ~bit);
        }
    };

    const GroupAvailability& placement(std::uint32_t group_id) const noexcept {
        FatalCheck(group_id < group_availability_.size(), "group id has no placement in this pool");
        return group_availability_[group_id];
    }
    GroupAvailability& placement(std::uint32_t group_id) noexcept {
        FatalCheck(group_id < group_availability_.size(), "group id has no placement in this pool");
        return group_availability_[group_id];
    }

    std::size_t availableBlocks(std::uint32_t group_id) const {
        const auto& group = placement(group_id);
        if (group.l1_mapped_host) [[unlikely]]
            return group.FreeSlots();
        const auto slots = group.FreeSlots() + free_parent_ids_.size() * static_cast<std::size_t>(group.packing);
        if (!tails_ || !tails_->Owns(group_id)) return slots;
        const std::int64_t holes[] = {NumFreeSlots(group_id)};
        const auto spill_holes = NumFreeSlots(tails_->SpillGroupId());
        constexpr std::int64_t no_fixed_blocks[] = {0};
        std::int64_t low = 0;
        std::int64_t high = static_cast<std::int64_t>(slots);
        while (low < high) {
            const auto count = low + (high - low + 1) / 2;
            if (ParentsNeeded(group_id, no_fixed_blocks, holes, count, spill_holes) <= NumEmptyLcmBlocks())
                low = count;
            else
                high = count - 1;
        }
        return static_cast<std::size_t>(low);
    }

    static void removeAvailability(GroupAvailability& group, const LcmBlock& parent, std::int32_t id) {
        if (parent.occupied_count == static_cast<std::uint32_t>(parent.slots)) {
            return;
        }
        for (std::size_t bucket = 0; bucket < group.parents_by_bucket.size(); ++bucket) {
            if (parent.first_free_slots[bucket] < group.packing) {
                const auto erased =
                    group.parents_by_bucket[bucket].erase({-static_cast<std::int32_t>(parent.occupied_count), id});
                FatalCheck(erased == 1, "partial LCM parent missing from its bucket index");
            }
        }
    }

    static void addAvailability(GroupAvailability& group, const LcmBlock& parent, std::int32_t id) {
        if (parent.occupied_count == static_cast<std::uint32_t>(parent.slots)) {
            return;
        }
        for (std::size_t bucket = 0; bucket < group.parents_by_bucket.size(); ++bucket) {
            if (parent.first_free_slots[bucket] < group.packing) {
                const auto [_, inserted] =
                    group.parents_by_bucket[bucket].emplace(-static_cast<std::int32_t>(parent.occupied_count), id);
                FatalCheck(inserted, "partial LCM parent already present in its bucket index");
            }
        }
    }

    GroupAvailability& prepareAvailability(std::uint32_t group_id, std::int32_t packing) {
        _assert(placement(group_id).packing == packing, "cache group packing changed after construction");
        if (placement(group_id).parents_by_bucket.empty()) {
            RegisterGroup(group_id, packing, 1);
        }
        return placement(group_id);
    }

    // Keeps one partially modified parent out of parents_by_bucket across
    // consecutive placements in a batch, flushing via RAII on completion or
    // exception so bucket indices always remain consistent.
    class AvailabilityBatch {
    public:
        AvailabilityBatch(GroupAvailability& group, std::vector<LcmBlock>& lcm_blocks) noexcept
            : group_{group}, lcm_blocks_{lcm_blocks} {}
        AvailabilityBatch(const AvailabilityBatch&) = delete;
        AvailabilityBatch& operator=(const AvailabilityBatch&) = delete;
        ~AvailabilityBatch() noexcept { flush(); }

        std::int32_t Pending() const noexcept { return pending_parent_id_; }

        void PrepareForOccupy(std::int32_t lcm_block_id) noexcept {
            if (lcm_block_id == pending_parent_id_) {
                return;
            }
            flush();
            LcmBlock& parent = lcm_blocks_[static_cast<std::size_t>(lcm_block_id - 1)];
            if (parent.occupied_count > 0) {
                removeAvailability(group_, parent, lcm_block_id);
            }
            pending_parent_id_ = lcm_block_id;
        }

    private:
        void flush() noexcept {
            if (pending_parent_id_ != 0) {
                addAvailability(group_, lcm_blocks_[static_cast<std::size_t>(pending_parent_id_ - 1)],
                                pending_parent_id_);
                pending_parent_id_ = 0;
            }
        }

        GroupAvailability& group_;
        std::vector<LcmBlock>& lcm_blocks_;
        std::int32_t pending_parent_id_{0};
    };

    const LcmBlock* partialPending(std::int32_t pending_parent_id) const noexcept {
        if (pending_parent_id == 0) {
            return nullptr;
        }
        const LcmBlock& pending = lcmBlock(pending_parent_id);
        return pending.occupied_count < static_cast<std::uint32_t>(pending.slots) ? &pending : nullptr;
    }

    CacheBlockLocation nextLocation(const GroupAvailability& group, std::span<const std::int64_t> loads,
                                    std::int32_t pending_parent_id) const {
        // Ordinary allocation orders by parent occupancy, parent ID, then slot.
        // Balanced allocation puts request load and bucket ID before that order.
        // Holes first, so a request's blocks can land one per parent beside
        // cached pages; what that leaves a request alone is undone by its
        // compaction (LoneRequestAdmission::Compact), never here.
        using Priority = std::tuple<std::int64_t, std::size_t, std::int32_t, std::int32_t, std::int32_t>;
        std::optional<Priority> best;
        CacheBlockLocation location;
        const LcmBlock* pending = partialPending(pending_parent_id);
        const auto consider = [&](std::size_t bucket, std::int32_t occupied, std::int32_t id, std::int32_t slot) {
            const Priority priority{loads.empty() ? 0 : loads[bucket], loads.empty() ? 0 : bucket, occupied, id, slot};
            if (!best || priority < *best) {
                best = priority;
                location = CacheBlockLocation{id, slot};
            }
        };
        for (std::size_t bucket = 0; bucket < group.parents_by_bucket.size(); ++bucket) {
            if (!group.parents_by_bucket[bucket].empty()) {
                const auto [occupied, id] = *group.parents_by_bucket[bucket].begin();
                consider(bucket, occupied, id, lcmBlock(id).first_free_slots[bucket]);
            }
            if (pending != nullptr && pending->first_free_slots[bucket] < group.packing) {
                consider(bucket, -static_cast<std::int32_t>(pending->occupied_count), pending_parent_id,
                         pending->first_free_slots[bucket]);
            }
        }
        if (best) {
            return location;
        }
        // Every hole in bound parents is exhausted before opening a FIFO parent.
        FatalCheck(!free_parent_ids_.empty(), "prechecked block capacity was exhausted");
        const auto slot =
            loads.empty() ? 0 : static_cast<std::int32_t>(std::ranges::min_element(loads) - loads.begin());
        return CacheBlockLocation{free_parent_ids_.front(), slot};
    }

    // Placement confined to one bucket: the bucket's own partial-parent
    // index head, else the FIFO's next empty parent at the bucket's slot.
    CacheBlockLocation nextLocationInBucket(const GroupAvailability& group, std::size_t bucket,
                                            std::int32_t pending_parent_id) const {
        const std::set<ParentOrder>& parents = group.parents_by_bucket[bucket];
        std::optional<ParentOrder> best;
        std::int32_t slot = 0;
        if (!parents.empty()) {
            best = *parents.begin();
            slot = lcmBlock(best->second).first_free_slots[bucket];
        }
        if (const LcmBlock* pending = partialPending(pending_parent_id);
            pending != nullptr && pending->first_free_slots[bucket] < group.packing) {
            const ParentOrder candidate{-static_cast<std::int32_t>(pending->occupied_count), pending_parent_id};
            if (!best || candidate < *best) {
                best = candidate;
                slot = pending->first_free_slots[bucket];
            }
        }
        if (best) {
            return CacheBlockLocation{best->second, slot};
        }
        FatalCheck(!free_parent_ids_.empty(), "prechecked bucket capacity was exhausted");
        return CacheBlockLocation{free_parent_ids_.front(), static_cast<std::int32_t>(bucket)};
    }

    void acquireAvailableBlocks(std::uint32_t group_id, std::span<CacheBlockRef> blocks,
                                std::span<const std::int32_t> bucket_loads) {
        if (IsL1MappedHostGroup(group_id)) [[unlikely]] {
            acquireL1MappedHostBlocks(group_id, blocks);
            return;
        }
        const bool balanced = bucket_loads.size() > 1;
        GroupAvailability& group = prepareAvailability(group_id, placement(group_id).packing);
        std::vector<std::int64_t> loads;
        if (balanced) {
            loads.assign(bucket_loads.begin(), bucket_loads.end());
        }
        acquirePlacedBlocks(group_id, blocks, [&](std::size_t, std::int32_t pending) {
            const auto location = nextLocation(group, loads, pending);
            if (balanced) ++loads[static_cast<std::size_t>(location.slot_index) % loads.size()];
            return location;
        });
    }

    // Flush this group's indexes before another group can take the remaining parents.
    template <class NextLocation>
    void placeBlocks(std::uint32_t group_id, std::span<CacheBlockRef> blocks, NextLocation next_location) {
        auto& group = placement(group_id);
        AvailabilityBatch batch{group, lcm_blocks_};
        for (std::size_t i = 0; i < blocks.size(); ++i) {
            const auto location = next_location(i, batch.Pending());
            blocks[i] = createBlockRef(group_id, group.packing, location, batch);
        }
    }

    template <class NextLocation>
    void acquirePlacedBlocks(std::uint32_t group_id, std::span<CacheBlockRef> blocks, NextLocation next_location) {
        placeBlocks(group_id, blocks, next_location);
        if (tails_ && tails_->Owns(group_id)) reserveSpills(group_id, blocks);
    }

    void acquireL1MappedHostBlocks(std::uint32_t group_id, std::span<CacheBlockRef> blocks) {
        GroupAvailability& group = placement(group_id);
        L1MappedHostSlots& slots = *group.l1_mapped_host;
        for (auto& block : blocks) {
            const bool recycled = !slots.recycled.empty();
            const std::int32_t slot = recycled ? slots.recycled.back() : slots.next_fresh;
            FatalCheck(slot >= 0 && slot < slots.usable_blocks && !slots.SlotOccupied(static_cast<std::size_t>(slot)),
                       "L1 mapped host slot must be free");
            auto* control = allocateBlockControl(CacheBlockLocation{slots.location_parent, slot});
            if (recycled) {
                slots.recycled.pop_back();
            } else {
                ++slots.next_fresh;
            }
            slots.SetSlotOccupied(static_cast<std::size_t>(slot), true);
            ++slots.occupied_count;
            --group.free_slots_by_bucket.front();
            block = CacheBlockRef{*control};
        }
    }

    static std::size_t checkedLcmBlockCount(std::int32_t num_lcm_blocks) {
        _assert(num_lcm_blocks >= 0, "num_lcm_blocks must be >= 0");
        return static_cast<std::size_t>(num_lcm_blocks);
    }

    std::uint32_t l1MappedHostGroupId(std::int32_t lcm_block_id) const {
        return l1_mapped_host_groups_[L1MappedHostParentIndex(lcm_block_id)];
    }

    [[gnu::cold, gnu::noinline]] std::optional<std::uint32_t> boundGroupCold(std::int32_t lcm_block_id) const {
        if (IsL1MappedHostParent(lcm_block_id)) {
            return l1MappedHostGroupId(lcm_block_id);
        }
        return lcmBlock(lcm_block_id).bound_group;
    }

    [[gnu::cold, gnu::noinline]] std::int32_t occupiedCountCold(std::int32_t lcm_block_id) const {
        if (IsL1MappedHostParent(lcm_block_id)) {
            return static_cast<std::int32_t>(
                placement(l1MappedHostGroupId(lcm_block_id)).l1_mapped_host->occupied_count);
        }
        return static_cast<std::int32_t>(lcmBlock(lcm_block_id).occupied_count);
    }

    [[gnu::cold, gnu::noinline]] bool isOccupiedCold(CacheBlockLocation location) const {
        if (IsL1MappedHostParent(location.lcm_block_id)) {
            const L1MappedHostSlots& slots = *placement(l1MappedHostGroupId(location.lcm_block_id)).l1_mapped_host;
            return location.slot_index >= 0 && location.slot_index < slots.usable_blocks &&
                   slots.SlotOccupied(static_cast<std::size_t>(location.slot_index));
        }
        const LcmBlock& lcm_block = lcmBlock(location.lcm_block_id);
        return location.slot_index >= 0 && location.slot_index < lcm_block.slots &&
               lcm_block.SlotOccupied(static_cast<std::size_t>(location.slot_index));
    }

    [[gnu::cold, gnu::noinline]] void prefetchL1MappedHostCold(std::int32_t lcm_block_id) const noexcept {
        const auto idx = static_cast<std::size_t>(lcm_block_id - num_lcm_blocks_ - 1);
        if (idx >= l1_mapped_host_groups_.size()) {
            return;
        }
        const auto& mapped = placement(l1_mapped_host_groups_[idx]).l1_mapped_host;
        if (mapped) {
            PrefetchObject(*mapped);
        }
    }

    [[gnu::cold, gnu::noinline]] void releaseCold(CacheBlockLocation location) noexcept {
        FatalCheck(IsL1MappedHostParent(location.lcm_block_id), "CacheBlock location has invalid LCM block id");
        const std::size_t idx = L1MappedHostParentIndex(location.lcm_block_id);
        GroupAvailability& group = placement(l1_mapped_host_groups_[idx]);
        FatalCheck(group.l1_mapped_host != nullptr, "L1 mapped host group missing slot state");
        L1MappedHostSlots& slots = *group.l1_mapped_host;
        FatalCheck(location.slot_index >= 0 && location.slot_index < slots.usable_blocks,
                   "CacheBlock location has invalid slot");
        const std::size_t slot = static_cast<std::size_t>(location.slot_index);
        FatalCheck(slots.SlotOccupied(slot) && slots.occupied_count > 0, "CacheBlock location is not occupied");
        slots.SetSlotOccupied(slot, false);
        --slots.occupied_count;
        ++group.released.child_slots;
        ++group.free_slots_by_bucket.front();
        FatalCheck(slots.recycled.size() < static_cast<std::size_t>(slots.usable_blocks),
                   "L1 mapped host recycle stack overflow");
        slots.recycled.push_back(location.slot_index);
    }

    const LcmBlock& lcmBlock(std::int32_t lcm_block_id) const {
        _assert(lcm_block_id > 0 && static_cast<std::size_t>(lcm_block_id) <= lcm_blocks_.size(),
                "LCM block id out of range");
        return lcm_blocks_[static_cast<std::size_t>(lcm_block_id - 1)];
    }

    CacheBlockRef createBlockRef(std::uint32_t group_id, std::int32_t slots_per_parent, CacheBlockLocation location,
                                 AvailabilityBatch& batch) {
        if (slots_per_parent > kInlineOccupancySlots) [[unlikely]] {
            LcmBlock& parent = lcm_blocks_[static_cast<std::size_t>(location.lcm_block_id - 1)];
            if (parent.wide_occupancy == nullptr) {
                allocateWideOccupancy(parent, wide_occupancy_words_);
            }
        }
        auto* control = allocateBlockControl(location);
        // A CacheBlockRef releases its slot on destruction, so occupy it before constructing the ref.
        batch.PrepareForOccupy(location.lcm_block_id);
        occupy(group_id, slots_per_parent, location);
        return CacheBlockRef{*control};
    }

    // Out of line so the allocation stays out of the inlined acquire loops.
    [[gnu::cold, gnu::noinline]] static void allocateWideOccupancy(LcmBlock& parent, std::size_t words) {
        parent.wide_occupancy = std::make_unique<std::uint64_t[]>(words);
    }

    void occupy(std::uint32_t group_id, std::int32_t slots_per_parent, CacheBlockLocation location) noexcept {
        LcmBlock& parent = lcm_blocks_[static_cast<std::size_t>(location.lcm_block_id - 1)];
        GroupAvailability& group = placement(group_id);
        const std::size_t buckets = group.parents_by_bucket.size();
        if (parent.occupied_count == 0) {
            FatalCheck(!free_parent_ids_.empty() && free_parent_ids_.front() == location.lcm_block_id,
                       "empty LCM placement must consume the next free parent");
            FatalCheck(parent.slots == 0 && parent.occupancy == 0, "empty LCM parent must not retain child slots");
            FatalCheck(buckets > 0, "an LCM parent binds to a registered group");
            FatalCheck(slots_per_parent <= kInlineOccupancySlots || parent.wide_occupancy != nullptr,
                       "a wide LCM parent binds without its occupancy words");
            parent.slots = slots_per_parent;
            if (slots_per_parent > 1) {
                parent.first_free_slots.resize(buckets);
                for (std::size_t bucket = 0; bucket < buckets; ++bucket) {
                    parent.first_free_slots[bucket] = static_cast<std::int32_t>(bucket);
                }
            }
            free_parent_ids_.pop_front();
            parent.bound_group = group_id;
            // A newly bound parent gives every bucket its share of holes.
            const auto per_bucket = static_cast<std::int64_t>(static_cast<std::size_t>(slots_per_parent) / buckets);
            for (std::int64_t& holes : group.free_slots_by_bucket) {
                holes += per_bucket;
            }
        }
        FatalCheck(parent.bound_group == group_id && parent.slots == slots_per_parent,
                   "LCM parent binding changed while occupied");
        const std::size_t slot = static_cast<std::size_t>(location.slot_index);
        FatalCheck(slot < static_cast<std::size_t>(parent.slots), "LCM child slot is out of range");
        FatalCheck(!parent.SlotOccupied(slot), "LCM child slot already occupied");
        parent.SetSlotOccupied(slot, true);
        ++parent.occupied_count;
        std::int64_t& bucket_holes = group.free_slots_by_bucket[slot % buckets];
        FatalCheck(bucket_holes > 0, "group free-slot count underflow on occupy");
        --bucket_holes;
        if (slots_per_parent > 1) {
            auto& first = parent.first_free_slots[slot % buckets];
            if (first == location.slot_index) {
                first = slots_per_parent;
                for (std::size_t next = slot + buckets; next < static_cast<std::size_t>(parent.slots);
                     next += buckets) {
                    if (!parent.SlotOccupied(next)) {
                        first = static_cast<std::int32_t>(next);
                        break;
                    }
                }
            }
        }
    }

    using Control = internal_cache_block_ref::CacheBlockControl;
    // Keep ordinary pools' control blocks the same size.
    struct TailControl final : Control {
        using Control::Control;
        std::optional<HostTailPool::Reservation> tails;
    };

    void reserveSpills(std::uint32_t group_id, std::span<const CacheBlockRef> blocks) {
        const auto parts = tails_->Config().parts;
        const auto count = static_cast<std::int64_t>(blocks.size()) * parts;
        _assert(count <= std::numeric_limits<std::int32_t>::max(), "Host reservation exceeds slot range");
        const auto spill_group = tails_->SpillGroupId();
        auto& group = placement(spill_group);
        std::vector<CacheBlockRef> slots(static_cast<std::size_t>(count));
        placeBlocks(spill_group, slots,
                    [&](std::size_t, std::int32_t pending) { return nextLocationInBucket(group, 0, pending); });
        std::span remaining{slots};
        for (const auto& block : blocks) {
            const auto id = ResolveCacheBlockId(group_id, block->Location());
            static_cast<TailControl*>(block.control_)->tails.emplace(tails_->Reserve(id, remaining.first(parts)));
            remaining = remaining.subspan(parts);
        }
    }

    Control* allocateBlockControl(CacheBlockLocation location) {
        if (allocation_generation_ == std::numeric_limits<std::uint64_t>::max()) {
            throw std::overflow_error("cache allocation generation exhausted");
        }
        if (tails_) {
            void* storage = control_memory_.allocate(sizeof(TailControl), alignof(TailControl));
            return new (storage) TailControl(*this, location, ++allocation_generation_);
        }
        void* storage = control_memory_.allocate(sizeof(Control), alignof(Control));
        return new (storage) Control(*this, location, ++allocation_generation_);
    }

    friend class internal_cache_block_ref::CacheBlockControl;
    void destroyBlockControl(Control* control) const noexcept {
        if (tails_) {
            auto* host = static_cast<TailControl*>(control);
            host->~TailControl();
            control_memory_.deallocate(host, sizeof(TailControl), alignof(TailControl));
            return;
        }
        control->~Control();
        control_memory_.deallocate(control, sizeof(Control), alignof(Control));
    }

    // Stable slots allocated on demand, independent of physical page IDs.
    // Last-owner release recycles the control only after cancelling observers
    // and releasing its CacheBlock; no stale observer survives slot reuse.
    std::uint64_t allocation_generation_{0};
    const std::shared_ptr<HostTailPool> tails_;
    mutable FixedSlotResource control_memory_;
    const std::int32_t num_lcm_blocks_;
    std::vector<LcmBlock> lcm_blocks_;
    // Free parents are interchangeable: release appends and allocation consumes
    // the front. Bound parents have per-group, per-bucket availability indices.
    std::deque<std::int32_t> free_parent_ids_;
    // Dense group IDs and immutable packing are configured at construction.
    // Bucket geometry is fixed by registration before the first allocation.
    std::vector<GroupAvailability> group_availability_;
    // L1 mapped host group IDs in registration order; entry k owns location
    // parent num_lcm_blocks_ + 1 + k.
    std::vector<std::uint32_t> l1_mapped_host_groups_;
    // Words of a wide parent's occupancy bits; 0 when every packing fits inline.
    std::size_t wide_occupancy_words_{0};
};

inline void BlockPool::ParentReleaseHook::Bind(BlockPool& pool, std::uint32_t group_id, Callback callback,
                                               void* context) noexcept {
    Reset();
    FatalCheck(callback != nullptr, "a parent release hook requires a callback");
    GroupAvailability& group = pool.placement(group_id);
    FatalCheck(group.parent_release_hook == nullptr, "a group binds at most one parent release hook");
    pool_ = &pool;
    group_id_ = group_id;
    callback_ = callback;
    context_ = context;
    group.parent_release_hook = this;
}

inline void BlockPool::ParentReleaseHook::Reset() noexcept {
    if (pool_ == nullptr) {
        return;
    }
    GroupAvailability& group = pool_->placement(group_id_);
    FatalCheck(group.parent_release_hook == this, "parent release hook registration mismatch");
    group.parent_release_hook = nullptr;
    pool_ = nullptr;
    group_id_ = 0;
    callback_ = nullptr;
    context_ = nullptr;
}

}  // namespace tokenspeed
