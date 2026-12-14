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
        return slots_per_parent == 1 ? blocks : (blocks + slots_per_parent - 1) / slots_per_parent;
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

// ParentsNeededForBuckets once the demand's pairs join its fixed-bucket blocks
// in the buckets NextPairBucket gives them. Scratch holds one count per bucket,
// so checking each tentative eviction allocates nothing.
inline std::int64_t ParentsNeededForBucketsAndPairs(const BlockPlacementDemand& block_demand,
                                                    std::span<const std::int64_t> holes_by_bucket, std::int64_t packing,
                                                    std::span<std::int64_t> scratch) {
    if (block_demand.same_bucket_pairs == 0) {
        return ParentsNeededForBuckets(block_demand.blocks_by_bucket, holes_by_bucket, block_demand.any_bucket_blocks,
                                       packing);
    }
    _assert(block_demand.same_bucket_pairs > 0 && scratch.size() == block_demand.blocks_by_bucket.size(),
            "pairs need one scratch entry per bucket");
    std::ranges::copy(block_demand.blocks_by_bucket, scratch.begin());
    for (std::int64_t pair = 0; pair < block_demand.same_bucket_pairs; ++pair) {
        scratch[NextPairBucket(scratch, holes_by_bucket)] += 2;
    }
    return ParentsNeededForBuckets(scratch, holes_by_bucket, block_demand.any_bucket_blocks, packing);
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

    explicit BlockPool(std::int32_t num_lcm_blocks, const std::vector<std::int32_t>& slots_per_group)
        : num_lcm_blocks_{num_lcm_blocks},
          lcm_blocks_(checkedLcmBlockCount(num_lcm_blocks)),
          group_availability_(slots_per_group.size()) {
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
        // Ids 1..num_lcm_blocks, counted so that INT32_MAX ends the loop.
        for (std::int32_t i = 0; i < num_lcm_blocks; ++i) {
            free_parent_ids_.push_back(i + 1);
        }
    }

    BlockPool(const BlockPool&) = delete;
    BlockPool& operator=(const BlockPool&) = delete;
    BlockPool(BlockPool&&) = delete;
    BlockPool& operator=(BlockPool&&) = delete;
    ~BlockPool() noexcept { FatalCheck(NumOccupiedSlots() == 0, "BlockPool destroyed with live block references"); }

    struct LocationParentRange {
        std::int32_t first{1};
        std::int32_t count{0};
    };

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
        const auto& group = placement(group_id);
        const std::size_t available =
            group.l1_mapped_host ? group.FreeSlots() : availableBlocks(group_id, group.packing);
        _assert(available <= static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()),
                "available slot count exceeds int32 range");
        return static_cast<std::int32_t>(available);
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
                (static_cast<std::size_t>(usable_blocks) + kInlineOccupancySlots - 1) / kInlineOccupancySlots;
            mapped->wide_occupied = std::make_unique<std::uint64_t[]>(words);
        }
        l1_mapped_host_groups_.reserve(l1_mapped_host_groups_.size() + 1);
        group.packing = 0;
        group.free_slots_by_bucket.assign(1, usable_blocks);
        l1_mapped_host_groups_.push_back(group_id);
        group.l1_mapped_host = std::move(mapped);
    }

    CacheBlockRef AcquireBlock(std::uint32_t group_id) { return AcquireBlock(group_id, {}); }

    CacheBlockRef AcquireBlock(std::uint32_t group_id, std::span<const std::int32_t> bucket_loads) {
        if (IsL1MappedHostGroup(group_id)) [[unlikely]] {
            _assert(bucket_loads.size() <= 1, "L1 mapped host blocks use a single bucket");
            if (placement(group_id).FreeSlots() < 1) {
                return {};
            }
            return acquireL1MappedHostBlock(group_id);
        }
        const auto packing = placement(group_id).packing;
        validateBucketLoads(group_id, bucket_loads);
        if (availableBlocks(group_id, packing) < 1) {
            return {};
        }
        GroupAvailability& group = prepareAvailability(group_id, packing);
        if (bucket_loads.size() <= 1) {
            return createBlockRef(group_id, packing, nextLocation(group, {}));
        }
        return withInt64Loads(bucket_loads, [&](std::span<std::int64_t> loads) {
            return createBlockRef(group_id, packing, nextLocation(group, loads));
        });
    }

    CacheBlockRef AcquireBlockInBucket(std::uint32_t group_id, std::int32_t bucket) {
        if (IsL1MappedHostGroup(group_id)) [[unlikely]] {
            _assert(bucket == 0, "L1 mapped host blocks use a single bucket");
            if (placement(group_id).FreeSlots() < 1) {
                return {};
            }
            return acquireL1MappedHostBlock(group_id);
        }
        const auto packing = placement(group_id).packing;
        GroupAvailability& group = prepareAvailability(group_id, packing);
        _assert(bucket >= 0 && static_cast<std::size_t>(bucket) < group.parents_by_bucket.size(),
                "requested bucket is outside the registered shard count");
        const auto bucket_idx = static_cast<std::size_t>(bucket);
        if (group.free_slots_by_bucket[bucket_idx] == 0 && free_parent_ids_.empty()) {
            return {};
        }
        return createBlockRef(group_id, packing, nextLocationInBucket(group, bucket_idx));
    }

    std::vector<CacheBlockRef> AcquireBlocks(std::uint32_t group_id, std::int32_t num) {
        return AcquireBlocks(group_id, num, {});
    }

    std::vector<CacheBlockRef> AcquireBlocks(std::uint32_t group_id, std::int32_t num,
                                             std::span<const std::int32_t> bucket_loads) {
        if (num <= 0) {
            return {};
        }
        if (IsL1MappedHostGroup(group_id)) [[unlikely]] {
            _assert(bucket_loads.size() <= 1, "L1 mapped host blocks use a single bucket");
            if (placement(group_id).FreeSlots() < static_cast<std::size_t>(num)) {
                return {};
            }
            return acquireL1MappedHostBlocks(group_id, num);
        }
        const auto cache_blocks_per_lcm_block = placement(group_id).packing;
        validateBucketLoads(group_id, bucket_loads);
        if (availableBlocks(group_id, cache_blocks_per_lcm_block) < static_cast<std::size_t>(num)) {
            return {};
        }
        return acquireAvailableBlocks(group_id, cache_blocks_per_lcm_block, num, bucket_loads);
    }

    // One block per entry of `buckets`, each in the named bucket (slot %
    // shard_count), returned in the same order. Rebuilds a recorded table
    // shape (a retraction snapshot or its restore) whose blocks must keep
    // their owner under page-cyclic sharding. All or nothing: the exact
    // capacity check (ParentsNeededForBuckets) precedes every mutation, so a
    // failed call leaves the indices, occupancy and FIFO untouched. Each block
    // takes the head of its bucket's partial-parent index -- the most
    // occupied parent, lowest id, lowest free slot, as ordinary placement
    // does -- or, when that bucket has no hole, the FIFO's next empty parent
    // at the bucket's own slot; the opened parent's other slots then serve
    // the remaining buckets. Deterministic on every mirrored rank. With one
    // bucket this is ordinary placement with the shard count as a parameter.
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
            return acquireL1MappedHostBlocks(group_id, static_cast<std::int32_t>(buckets.size()));
        }
        const auto packing = placement(group_id).packing;
        GroupAvailability& group = prepareAvailability(group_id, packing);
        const std::size_t num_buckets = group.parents_by_bucket.size();
        if (buckets.size() == 1) {
            const std::int32_t bucket = buckets[0];
            _assert(bucket >= 0 && static_cast<std::size_t>(bucket) < num_buckets,
                    "requested bucket is outside the registered shard count");
            const auto bucket_idx = static_cast<std::size_t>(bucket);
            if (group.free_slots_by_bucket[bucket_idx] == 0 && free_parent_ids_.empty()) {
                return {};
            }
            std::vector<CacheBlockRef> out;
            out.reserve(1);
            out.push_back(createBlockRef(group_id, packing, nextLocationInBucket(group, bucket_idx)));
            return out;
        }
        auto check_capacity = [&](std::span<std::int64_t> blocks_by_bucket) -> bool {
            for (const std::int32_t bucket : buckets) {
                _assert(bucket >= 0 && static_cast<std::size_t>(bucket) < blocks_by_bucket.size(),
                        "requested bucket is outside the registered shard count");
                ++blocks_by_bucket[static_cast<std::size_t>(bucket)];
            }
            return ParentsNeededForBuckets(blocks_by_bucket, group.free_slots_by_bucket, /*any_bucket_blocks=*/0,
                                           packing) <= static_cast<std::int64_t>(free_parent_ids_.size());
        };
        bool fits = false;
        if (num_buckets <= kInlineBucketCount) {
            std::array<std::int64_t, kInlineBucketCount> stack_counts{};
            fits = check_capacity(std::span<std::int64_t>{stack_counts.data(), num_buckets});
        } else {
            std::vector<std::int64_t> heap_counts(num_buckets, 0);
            fits = check_capacity(heap_counts);
        }
        if (!fits) {
            return {};
        }
        std::vector<CacheBlockRef> out;
        out.reserve(buckets.size());
        AvailabilityBatch batch{group, lcm_blocks_};
        for (const std::int32_t bucket : buckets) {
            out.push_back(createBlockRef(group_id, packing,
                                         nextLocationInBucket(group, static_cast<std::size_t>(bucket), batch.Pending()),
                                         &batch));
        }
        return out;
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
        _assert(parent.slots > 0 && parent.bound_group_id == group_id && location.slot_index >= 0 &&
                    location.slot_index < parent.slots &&
                    !parent.SlotOccupied(static_cast<std::size_t>(location.slot_index)),
                "a placed block takes a free slot of a parent bound to its group");
        return createBlockRef(group_id, placement(group_id).packing, location);
    }

    std::vector<CacheBlockRef> AcquireUpToBlocks(std::uint32_t group_id, std::int32_t max_num) {
        if (max_num <= 0) {
            return {};
        }
        if (IsL1MappedHostGroup(group_id)) [[unlikely]] {
            const auto take =
                static_cast<std::int32_t>(std::min(static_cast<std::size_t>(max_num), placement(group_id).FreeSlots()));
            return take > 0 ? acquireL1MappedHostBlocks(group_id, take) : std::vector<CacheBlockRef>{};
        }
        const auto cache_blocks_per_lcm_block = placement(group_id).packing;
        const auto take = static_cast<std::int32_t>(
            std::min(static_cast<std::size_t>(max_num), availableBlocks(group_id, cache_blocks_per_lcm_block)));
        return take > 0 ? acquireAvailableBlocks(group_id, cache_blocks_per_lcm_block, take, {})
                        : std::vector<CacheBlockRef>{};
    }

    std::optional<std::uint32_t> BoundGroup(std::int32_t lcm_block_id) const {
        if (lcm_block_id > 0 && static_cast<std::size_t>(lcm_block_id) <= lcm_blocks_.size()) [[likely]] {
            const LcmBlock& parent = lcm_blocks_[static_cast<std::size_t>(lcm_block_id - 1)];
            return parent.slots > 0 ? std::optional<std::uint32_t>{parent.bound_group_id} : std::nullopt;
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
        FatalCheck(parent.slots > 0, "occupied LCM parent has no bound group");
        GroupAvailability& group = placement(parent.bound_group_id);
        const std::size_t buckets = group.parents_by_bucket.size();
        const std::size_t bucket = buckets == 1 ? 0 : slot % buckets;
        const std::uint32_t old_occupied = parent.occupied_count;
        const bool was_full = old_occupied == static_cast<std::uint32_t>(parent.slots);
        parent.SetSlotOccupied(slot, false);
        --parent.occupied_count;
        ++group.released.child_slots;
        ++group.free_slots_by_bucket[bucket];
        if (parent.occupied_count == 0) {
            if (!was_full) {
                removeAvailability(group, parent, location.lcm_block_id, old_occupied);
            }
            ++group.released.parents;
            // An unbound parent's slots leave the group: they belong to the
            // pool-wide empty FIFO again.
            const auto per_bucket =
                static_cast<std::int64_t>(buckets == 1 ? static_cast<std::size_t>(parent.slots)
                                                       : static_cast<std::size_t>(parent.slots) / buckets);
            for (std::int64_t& holes : group.free_slots_by_bucket) {
                FatalCheck(holes >= per_bucket, "group free-slot count underflow on unbind");
                holes -= per_bucket;
            }
            parent.bound_group_id = 0;
            parent.slots = 0;  // its occupancy bits are all clear again
            FatalCheck(free_parent_ids_.size() < lcm_blocks_.size(), "LCM free queue overflow");
            free_parent_ids_.push_back(location.lcm_block_id);
        } else {
            const ParentOrder new_key{-static_cast<std::int32_t>(parent.occupied_count), location.lcm_block_id};
            if (was_full) {
                parent.FirstFreeSlot(bucket, buckets) = location.slot_index;
                const auto [_, inserted] = group.parents_by_bucket[bucket].emplace(new_key);
                FatalCheck(inserted, "partial LCM parent already present in its bucket index");
            } else {
                const ParentOrder old_key{-static_cast<std::int32_t>(old_occupied), location.lcm_block_id};
                auto& first = parent.FirstFreeSlot(bucket, buckets);
                const bool bucket_was_present = first < group.packing;
                first = std::min(first, location.slot_index);
                for (std::size_t b = 0; b < buckets; ++b) {
                    if (b == bucket && !bucket_was_present) {
                        const auto [_, inserted] = group.parents_by_bucket[b].emplace(new_key);
                        FatalCheck(inserted, "partial LCM parent already present in its bucket index");
                    } else if (parent.FirstFreeSlot(b, buckets) < group.packing) {
                        rekeyInBucket(group.parents_by_bucket[b], old_key, new_key, /*hint_begin=*/false);
                    }
                }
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

        std::size_t FreeSlots() const noexcept {
            std::int64_t total = 0;
            for (const std::int64_t holes : free_slots_by_bucket) {
                total += holes;
            }
            return static_cast<std::size_t>(total);
        }
    };
    static constexpr std::size_t kInlineFirstFreeBuckets = 4;
    static constexpr std::size_t kInlineBucketCount = 16;
    struct LcmBlock {
        // Bound group id; valid iff slots > 0 (0 while empty).
        std::uint32_t bound_group_id{0};
        std::uint32_t occupied_count{0};
        // The bound group's packing; 0 while the parent is empty.
        std::int32_t slots{0};
        std::uint32_t wide_first_free_capacity{0};
        // Bit s is set while child slot s is occupied, so an empty parent's
        // bits are all clear. Up to 64 slots they live in the parent itself:
        // the occupancy bits need no other memory. A wider parent uses
        // wide_occupancy instead, allocated at its first wide binding with a
        // word per 64 slots of the pool's widest packing and kept until the
        // pool is destroyed.
        std::uint64_t occupancy{0};
        std::unique_ptr<std::uint64_t[]> wide_occupancy;
        // Only the lowest free slot per bucket is needed, not a list of all holes.
        // The packing is the sentinel for a bucket with no free slot. Up to 4
        // buckets live inline in the parent (keeping sizeof(LcmBlock) == 56);
        // wider shard counts allocate wide_first_free_slots on first bind.
        std::unique_ptr<std::int32_t[]> wide_first_free_slots;
        std::array<std::int32_t, kInlineFirstFreeBuckets> inline_first_free_slots{};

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
        std::int32_t& FirstFreeSlot(std::size_t bucket, std::size_t num_buckets) noexcept {
            return num_buckets <= kInlineFirstFreeBuckets ? inline_first_free_slots[bucket]
                                                          : wide_first_free_slots[bucket];
        }
        std::int32_t FirstFreeSlot(std::size_t bucket, std::size_t num_buckets) const noexcept {
            return num_buckets <= kInlineFirstFreeBuckets ? inline_first_free_slots[bucket]
                                                          : wide_first_free_slots[bucket];
        }
    };
    static_assert(sizeof(LcmBlock) == 56);

    void validateBucketLoads(std::uint32_t group_id, std::span<const std::int32_t> bucket_loads) const {
        if (bucket_loads.size() > 1) {
            _assert(placement(group_id).parents_by_bucket.size() == bucket_loads.size(),
                    "allocation loads must match the registered shard_count");
            for (std::int32_t load : bucket_loads) {
                _assert(load >= 0, "allocation bucket loads must be non-negative");
            }
        }
    }

    template <typename Fn>
    static auto withInt64Loads(std::span<const std::int32_t> bucket_loads,
                               Fn&& fn) -> decltype(std::forward<Fn>(fn)(std::span<std::int64_t>{})) {
        if (bucket_loads.size() <= kInlineBucketCount) {
            std::array<std::int64_t, kInlineBucketCount> stack_loads{};
            for (std::size_t i = 0; i < bucket_loads.size(); ++i) {
                stack_loads[i] = bucket_loads[i];
            }
            return std::forward<Fn>(fn)(std::span<std::int64_t>{stack_loads.data(), bucket_loads.size()});
        }
        std::vector<std::int64_t> heap_loads(bucket_loads.begin(), bucket_loads.end());
        return std::forward<Fn>(fn)(std::span<std::int64_t>{heap_loads});
    }

    static std::set<ParentOrder>::iterator findInBucket(std::set<ParentOrder>& set, ParentOrder key) noexcept {
        if (!set.empty() && *set.begin() == key) {
            return set.begin();
        }
        return set.find(key);
    }

    static void eraseFromBucket(std::set<ParentOrder>& set, ParentOrder key) noexcept {
        const auto it = findInBucket(set, key);
        FatalCheck(it != set.end(), "partial LCM parent missing from its bucket index");
        set.erase(it);
    }

    static void rekeyInBucket(std::set<ParentOrder>& set, ParentOrder old_key, ParentOrder new_key,
                              bool hint_begin) noexcept {
        const auto it = findInBucket(set, old_key);
        FatalCheck(it != set.end(), "partial LCM parent missing from its bucket index");
        auto node = set.extract(it);
        node.value() = new_key;
        if (hint_begin) {
            set.insert(set.begin(), std::move(node));
            FatalCheck(node.empty(),  // NOLINT(bugprone-use-after-move)
                       "partial LCM parent already present in its bucket index");
        } else {
            const auto result = set.insert(std::move(node));
            FatalCheck(result.inserted, "partial LCM parent already present in its bucket index");
        }
    }

    const GroupAvailability& placement(std::uint32_t group_id) const noexcept {
        FatalCheck(group_id < group_availability_.size(), "group id has no placement in this pool");
        return group_availability_[group_id];
    }
    GroupAvailability& placement(std::uint32_t group_id) noexcept {
        FatalCheck(group_id < group_availability_.size(), "group id has no placement in this pool");
        return group_availability_[group_id];
    }

    std::size_t availableBlocks(std::uint32_t group_id, std::int32_t packing) const {
        const auto& group = placement(group_id);
        _assert(!group.l1_mapped_host, "L1 mapped host groups do not share LCM blocks");
        _assert(group.packing == packing, "cache group packing changed after construction");
        return group.FreeSlots() + free_parent_ids_.size() * static_cast<std::size_t>(packing);
    }

    static void removeAvailability(GroupAvailability& group, const LcmBlock& parent, std::int32_t id,
                                   std::uint32_t occupied_count) noexcept {
        if (occupied_count == static_cast<std::uint32_t>(parent.slots)) {
            return;
        }
        const std::size_t buckets = group.parents_by_bucket.size();
        const ParentOrder key{-static_cast<std::int32_t>(occupied_count), id};
        for (std::size_t bucket = 0; bucket < buckets; ++bucket) {
            if (parent.FirstFreeSlot(bucket, buckets) < group.packing) {
                eraseFromBucket(group.parents_by_bucket[bucket], key);
            }
        }
    }
    static void removeAvailability(GroupAvailability& group, const LcmBlock& parent, std::int32_t id) noexcept {
        removeAvailability(group, parent, id, parent.occupied_count);
    }

    static void addAvailability(GroupAvailability& group, const LcmBlock& parent, std::int32_t id) noexcept {
        if (parent.occupied_count == static_cast<std::uint32_t>(parent.slots)) {
            return;
        }
        const std::size_t buckets = group.parents_by_bucket.size();
        const ParentOrder key{-static_cast<std::int32_t>(parent.occupied_count), id};
        for (std::size_t bucket = 0; bucket < buckets; ++bucket) {
            if (parent.FirstFreeSlot(bucket, buckets) < group.packing) {
                const auto [_, inserted] = group.parents_by_bucket[bucket].emplace(key);
                FatalCheck(inserted, "partial LCM parent already present in its bucket index");
            }
        }
    }

    GroupAvailability& prepareAvailability(std::uint32_t group_id, std::int32_t packing) {
        (void)availableBlocks(group_id, packing);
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
                                    std::int32_t pending_parent_id = 0) const {
        const std::size_t num_buckets = group.parents_by_bucket.size();
        if (num_buckets == 1) {
            return nextLocationInBucket(group, 0, pending_parent_id);
        }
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
        for (std::size_t bucket = 0; bucket < num_buckets; ++bucket) {
            if (!group.parents_by_bucket[bucket].empty()) {
                const auto [occupied, id] = *group.parents_by_bucket[bucket].begin();
                consider(bucket, occupied, id, lcmBlock(id).FirstFreeSlot(bucket, num_buckets));
            }
            if (pending != nullptr && pending->FirstFreeSlot(bucket, num_buckets) < group.packing) {
                consider(bucket, -static_cast<std::int32_t>(pending->occupied_count), pending_parent_id,
                         pending->FirstFreeSlot(bucket, num_buckets));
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
                                            std::int32_t pending_parent_id = 0) const {
        const std::size_t num_buckets = group.parents_by_bucket.size();
        const std::set<ParentOrder>& parents = group.parents_by_bucket[bucket];
        std::optional<ParentOrder> best;
        std::int32_t slot = 0;
        if (!parents.empty()) {
            best = *parents.begin();
            slot = lcmBlock(best->second).FirstFreeSlot(bucket, num_buckets);
        }
        if (const LcmBlock* pending = partialPending(pending_parent_id);
            pending != nullptr && pending->FirstFreeSlot(bucket, num_buckets) < group.packing) {
            const ParentOrder candidate{-static_cast<std::int32_t>(pending->occupied_count), pending_parent_id};
            if (!best || candidate < *best) {
                best = candidate;
                slot = pending->FirstFreeSlot(bucket, num_buckets);
            }
        }
        if (best) {
            return CacheBlockLocation{best->second, slot};
        }
        FatalCheck(!free_parent_ids_.empty(), "prechecked bucket capacity was exhausted");
        return CacheBlockLocation{free_parent_ids_.front(), static_cast<std::int32_t>(bucket)};
    }

    std::vector<CacheBlockRef> acquireAvailableBlocks(std::uint32_t group_id, std::int32_t packing, std::int32_t count,
                                                      std::span<const std::int32_t> bucket_loads) {
        const bool balanced = bucket_loads.size() > 1;
        GroupAvailability& group = prepareAvailability(group_id, packing);
        auto run = [&](std::span<std::int64_t> loads) {
            // Capacity-first selection can consume every compatible hole, then
            // every empty parent. The exact capacity check precedes all mutations,
            // so a second, pool-sized shadow allocator is unnecessary.
            std::vector<CacheBlockRef> out;
            out.reserve(static_cast<std::size_t>(count));
            if (count == 1) {
                out.push_back(createBlockRef(group_id, packing, nextLocation(group, loads)));
                return out;
            }
            AvailabilityBatch batch{group, lcm_blocks_};
            for (std::int32_t i = 0; i < count; ++i) {
                const CacheBlockLocation location = nextLocation(group, loads, batch.Pending());
                out.push_back(createBlockRef(group_id, packing, location, &batch));
                if (!loads.empty()) {
                    ++loads[static_cast<std::size_t>(location.slot_index) % loads.size()];
                }
            }
            return out;
        };
        if (!balanced) {
            return run({});
        }
        return withInt64Loads(bucket_loads, run);
    }

    CacheBlockRef acquireL1MappedHostBlock(std::uint32_t group_id) {
        GroupAvailability& group = placement(group_id);
        L1MappedHostSlots& slots = *group.l1_mapped_host;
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
        return CacheBlockRef{*control};
    }

    std::vector<CacheBlockRef> acquireL1MappedHostBlocks(std::uint32_t group_id, std::int32_t count) {
        std::vector<CacheBlockRef> out;
        out.reserve(static_cast<std::size_t>(count));
        for (std::int32_t i = 0; i < count; ++i) {
            out.push_back(acquireL1MappedHostBlock(group_id));
        }
        return out;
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
        const LcmBlock& parent = lcmBlock(lcm_block_id);
        return parent.slots > 0 ? std::optional<std::uint32_t>{parent.bound_group_id} : std::nullopt;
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

    internal_cache_block_ref::CacheBlockControl* allocateBlockControl(CacheBlockLocation location) {
        using Control = internal_cache_block_ref::CacheBlockControl;
        if (allocation_generation_ == std::numeric_limits<std::uint64_t>::max()) {
            throw std::overflow_error("cache allocation generation exhausted");
        }
        void* storage = control_memory_.allocate(sizeof(Control), alignof(Control));
        return new (storage) Control(*this, location, ++allocation_generation_);
    }

    CacheBlockRef createBlockRef(std::uint32_t group_id, std::int32_t slots_per_parent, CacheBlockLocation location,
                                 AvailabilityBatch* batch = nullptr) {
        if (slots_per_parent > kInlineOccupancySlots) [[unlikely]] {
            LcmBlock& parent = lcm_blocks_[static_cast<std::size_t>(location.lcm_block_id - 1)];
            if (parent.wide_occupancy == nullptr) {
                allocateWideOccupancy(parent, wide_occupancy_words_);
            }
        }
        if (slots_per_parent > 1) {
            const std::size_t buckets = placement(group_id).parents_by_bucket.size();
            if (buckets > kInlineFirstFreeBuckets) [[unlikely]] {
                LcmBlock& parent = lcm_blocks_[static_cast<std::size_t>(location.lcm_block_id - 1)];
                if (parent.wide_first_free_capacity < buckets) {
                    allocateWideFirstFreeSlots(parent, buckets);
                }
            }
        }
        auto* control = allocateBlockControl(location);
        // Allocate any wide parent storage and the control before
        // mutating the pool, then commit the location before publishing its
        // RAII owner: CacheBlock destruction releases this location and
        // therefore requires it to be occupied.
        if (batch != nullptr) {
            batch->PrepareForOccupy(location.lcm_block_id);
        }
        occupy(group_id, slots_per_parent, location, /*update_index=*/batch == nullptr);
        return CacheBlockRef{*control};
    }

    // Out of line so the allocation stays out of the inlined acquire loops.
    [[gnu::cold, gnu::noinline]] static void allocateWideOccupancy(LcmBlock& parent, std::size_t words) {
        parent.wide_occupancy = std::make_unique<std::uint64_t[]>(words);
    }

    [[gnu::cold, gnu::noinline]] static void allocateWideFirstFreeSlots(LcmBlock& parent, std::size_t buckets) {
        parent.wide_first_free_slots = std::make_unique<std::int32_t[]>(buckets);
        parent.wide_first_free_capacity = static_cast<std::uint32_t>(buckets);
    }

    void occupy(std::uint32_t group_id, std::int32_t slots_per_parent, CacheBlockLocation location,
                bool update_index) noexcept {
        LcmBlock& parent = lcm_blocks_[static_cast<std::size_t>(location.lcm_block_id - 1)];
        GroupAvailability& group = placement(group_id);
        const std::size_t buckets = group.parents_by_bucket.size();
        const std::uint32_t old_occupied = parent.occupied_count;
        const bool was_empty = old_occupied == 0;
        if (was_empty) {
            FatalCheck(!free_parent_ids_.empty() && free_parent_ids_.front() == location.lcm_block_id,
                       "empty LCM placement must consume the next free parent");
            FatalCheck(parent.slots == 0 && parent.occupancy == 0, "empty LCM parent must not retain child slots");
            FatalCheck(buckets > 0, "an LCM parent binds to a registered group");
            FatalCheck(slots_per_parent <= kInlineOccupancySlots || parent.wide_occupancy != nullptr,
                       "a wide LCM parent binds without its occupancy words");
            parent.slots = slots_per_parent;
            if (slots_per_parent > 1) {
                FatalCheck(buckets <= kInlineFirstFreeBuckets || parent.wide_first_free_capacity >= buckets,
                           "a wide-bucket LCM parent binds without its first-free slots");
                for (std::size_t b = 0; b < buckets; ++b) {
                    parent.FirstFreeSlot(b, buckets) = static_cast<std::int32_t>(b);
                }
            }
            free_parent_ids_.pop_front();
            parent.bound_group_id = group_id;
            // A newly bound parent gives every bucket its share of holes.
            const auto per_bucket =
                static_cast<std::int64_t>(buckets == 1 ? static_cast<std::size_t>(slots_per_parent)
                                                       : static_cast<std::size_t>(slots_per_parent) / buckets);
            for (std::int64_t& holes : group.free_slots_by_bucket) {
                holes += per_bucket;
            }
        }
        FatalCheck(parent.slots == slots_per_parent && parent.bound_group_id == group_id,
                   "LCM parent binding changed while occupied");
        const std::size_t slot = static_cast<std::size_t>(location.slot_index);
        const std::size_t bucket = buckets == 1 ? 0 : slot % buckets;
        FatalCheck(slot < static_cast<std::size_t>(parent.slots), "LCM child slot is out of range");
        FatalCheck(!parent.SlotOccupied(slot), "LCM child slot already occupied");
        parent.SetSlotOccupied(slot, true);
        ++parent.occupied_count;
        std::int64_t& bucket_holes = group.free_slots_by_bucket[bucket];
        FatalCheck(bucket_holes > 0, "group free-slot count underflow on occupy");
        --bucket_holes;
        bool bucket_still_has_hole = false;
        if (slots_per_parent > 1) {
            auto& first = parent.FirstFreeSlot(bucket, buckets);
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
            bucket_still_has_hole = first < slots_per_parent;
        }
        if (!update_index) {
            return;
        }
        if (was_empty) {
            addAvailability(group, parent, location.lcm_block_id);
            return;
        }
        const ParentOrder old_key{-static_cast<std::int32_t>(old_occupied), location.lcm_block_id};
        if (parent.occupied_count == static_cast<std::uint32_t>(parent.slots)) {
            // Only the bucket whose last slot was just filled still held an index entry.
            eraseFromBucket(group.parents_by_bucket[bucket], old_key);
            return;
        }
        const ParentOrder new_key{-static_cast<std::int32_t>(parent.occupied_count), location.lcm_block_id};
        for (std::size_t b = 0; b < buckets; ++b) {
            if (b == bucket && !bucket_still_has_hole) {
                eraseFromBucket(group.parents_by_bucket[b], old_key);
            } else if (parent.FirstFreeSlot(b, buckets) < slots_per_parent) {
                rekeyInBucket(group.parents_by_bucket[b], old_key, new_key, /*hint_begin=*/true);
            }
        }
    }

    friend class internal_cache_block_ref::CacheBlockControl;
    void destroyBlockControl(internal_cache_block_ref::CacheBlockControl* control) const noexcept {
        using Control = internal_cache_block_ref::CacheBlockControl;
        control->~Control();  // Releases its physical slot exactly once.
        control_memory_.deallocate(control, sizeof(Control), alignof(Control));
    }

    // Stable slots allocated on demand, independent of physical page IDs.
    // Last-owner release recycles the control only after cancelling observers
    // and releasing its CacheBlock; no stale observer survives slot reuse.
    std::uint64_t allocation_generation_{0};
    mutable FixedSlotResource control_memory_{SlotShape::Of<internal_cache_block_ref::CacheBlockControl>(), 256,
                                              std::pmr::new_delete_resource()};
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

}  // namespace tokenspeed
