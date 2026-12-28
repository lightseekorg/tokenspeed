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

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <memory_resource>
#include <optional>
#include <span>
#include <vector>

#include "cache/coordinator/admission_candidates.h"
#include "cache/coordinator/cache_store.h"
#include "cache/coordinator/eviction_policy.h"
#include "cache/coordinator/gds_planner.h"
#include "cache/coordinator/gds_trace.h"
#include "cache/coordinator/planned_eviction.h"

namespace tokenspeed {
class GdsRankWorker;
// The complete transaction, including Host capacity needed before Device reuse.
// All locations and keys are non-owning until CacheEvictor prepares the plan.
struct TieredGdsPlan {
    struct Member {
        std::uint32_t group{0};
        CacheBlockLocation location;
        std::optional<CacheKey> key;
        bool request_reclaim{false};
    };
    std::vector<Member> device_removals;
    std::vector<Member> host_removals;
    std::vector<CacheKey> host_copies;
    std::vector<CacheKey> host_kept;
    std::vector<ContentHash> losses;
    std::vector<ContentHash> fresh_rejections;
    GdsEvictionStats stats;
    GdsTrace trace;
};

// Commit data belongs to the whole selection, not to each physical victim.
// Only GDS plans allocate it; abandoning a plan has no cache side effects.
struct GdsEvictionCommit {
    GdsEvictionStats stats;
    GdsTrace trace;
    std::vector<ContentHash> fresh_rejections;
    std::shared_ptr<const TieredGdsPlan> tiered;
};

// Wraps GDS commit metadata inside the opaque handle carried by PlannedEviction.
EvictionCommitHandle MakeGdsEvictionCommit(GdsEvictionCommit commit);
// Returns the GDS commit metadata attached to `plan`, or nullptr if none.
const GdsEvictionCommit* GdsCommitOf(const PlannedEviction& plan) noexcept;
// Returns the tiered GDS plan attached to `plan`, or nullptr if none.
const TieredGdsPlan* TieredGdsPlanOf(const PlannedEviction& plan) noexcept;

struct TieredHostAllocation {
    std::shared_ptr<const TieredGdsPlan> plan;
    std::vector<bool> accepted;
    std::size_t accepted_segments;
};
// A read-only policy view. Copying this closure neither admits retention nor
// changes a GDS watermark; the Disk manager applies ownership and I/O limits.
struct HostCleaningCandidate {
    ContentHash hash;
    double score;
    std::uint64_t sequence;
    // Dirty Host keys already ordered by (boundary_tokens asc, is_state asc, group_id asc, page_offset asc).
    std::vector<CacheKey> keys;
    std::vector<std::int32_t> key_boundary_tokens;
    std::vector<CacheKey> disk_dependencies;
    std::vector<std::int32_t> disk_dependency_boundary_tokens;
};
// Stop at the write budget without expanding the remaining candidate paths.
void VisitGdsHostCleaningCandidates(const CacheStore& store, GdsRankWorker* ranker,
                                    const std::function<bool(HostCleaningCandidate)>& visit);

PlannedEviction TieredVictims(std::shared_ptr<const TieredGdsPlan> plan, std::pmr::memory_resource* resource);
std::optional<PlannedEviction> PlanTieredDeviceEviction(const CacheStore& store, GdsRankWorker* ranker,
                                                        const AdmissionCandidateConstraints& constraints,
                                                        std::span<const BlockPlacementDemand> demands,
                                                        std::pmr::memory_resource* resource);
// A segment ends at the given exclusive row. With prefix=false a rejected
// segment does not prevent a later one, in another bucket, from being placed.
TieredHostAllocation PlanTieredHostAllocation(const CacheStore& store, GdsRankWorker* ranker,
                                              std::span<const std::uint32_t> groups,
                                              std::span<const std::int32_t> buckets,
                                              std::span<const std::size_t> segment_ends, bool allow_logical_loss,
                                              bool prefix);
}  // namespace tokenspeed
