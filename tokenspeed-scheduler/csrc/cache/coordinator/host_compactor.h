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

// HostCompactor: safe-point Host parent compaction for packed
// primary_tier == kHost cache groups. Relocates pinned blocks from sparse
// parents into denser parents so whole empty parents return to HostPool's free
// FIFO. Works through CacheCoordinator's Store() and Evictor() views so
// CacheCoordinator stays independent of compaction policy.

#include <cstdint>
#include <span>
#include <vector>

#include "cache/coordinator/admission_types.h"
#include "cache/coordinator/cache_coordinator.h"
#include "cache/core/block_placement_demand.h"
#include "cache/core/block_table.h"
#include "cache/core/cache_block_ref.h"
#include "cache/core/cache_types.h"

namespace tokenspeed {

class HostCompactor {
public:
    struct Target {
        std::int32_t request_pool_index{-1};
        std::span<BlockTable> tables;
        std::span<std::vector<CacheBlockRef>> copy_in_blocks;
    };

    struct Result {
        std::int32_t parents_freed{0};
        // Per cache group, Host block copies produced by compaction.
        std::vector<std::vector<HostBlockCopy>> copies;
        std::vector<std::int32_t> compacted_request_slots;
    };

    enum class Goal : std::uint8_t {
        kReduceShortfall,
        kEliminateShortfall,
    };

    explicit HostCompactor(CacheCoordinator& coordinator) : coordinator_{coordinator} {}
    HostCompactor(const HostCompactor&) = delete;
    HostCompactor& operator=(const HostCompactor&) = delete;

    // Relocates pinned blocks of packed Host-primary groups from sparse parents
    // into denser parents until `parents_needed` whole empty parents return to
    // HostPool's free FIFO (or no more disjoint vacates exist).
    Result CompactParents(std::span<const Target> quiescent_targets, std::int32_t parents_needed);

    // Plans donor parent vacates across packed Host-primary groups without
    // mutating HostPool, evaluates shortfall via ShadowOccupancy (accounting
    // for retraction_parent_reserve unless `allow_reserved_parents`, lost bound
    // holes, evictable Host entries, and `protected_locations`), and commits
    // only when the planned vacates satisfy `goal` against `host_demands`.
    Result CompactForDemand(std::span<const Target> quiescent_targets,
                            std::span<const BlockPlacementDemand> host_demands,
                            std::span<const CacheBlockLocation> protected_locations, bool allow_reserved_parents,
                            Goal goal);

    // HostPool placement demand and protected Host locations for imaging a
    // victim's Device-primary data slots covering [0, num_tokens) that are not
    // already served by `host_served_slots`.
    struct SnapshotDemand {
        std::vector<BlockPlacementDemand> demands;
        std::vector<CacheBlockLocation> protected_locations;
    };
    static SnapshotDemand ComputeSnapshotDemand(const CacheStore& store, std::span<const BlockTable> tables,
                                                std::int32_t num_tokens,
                                                std::span<const std::vector<ImageSlot>> host_served_slots);

private:
    CacheCoordinator& coordinator_;
};

}  // namespace tokenspeed
