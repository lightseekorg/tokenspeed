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

#include "cache/coordinator/cache_coordinator.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory_resource>
#include <span>
#include <vector>

#include "cache/coordinator/device_eviction_planner.h"
#include "core/profile_span.h"
#include "utils.h"

namespace tokenspeed {

void CacheCoordinator::ConfigureEvictionWatermark(std::span<const std::int64_t> reference, double watermark,
                                                  double fraction) {
    const BlockPool& pool = store_.DevicePool();
    _assert(reference.size() == store_.Groups().size(), "one reference demand per group");
    _assert(watermark > 0 && watermark < 1, "eviction watermark must be in (0, 1)");
    _assert(fraction > 0 && fraction <= 1, "eviction fraction must be in (0, 1]");
    EvictionWatermark policy{.target = std::vector<std::int64_t>(reference.size()), .fraction = fraction};
    // Normalize the mix by its cost in shared parents. A mapped group
    // has its own pool and never competes for the shared empty parents.
    double parents = 0;
    for (const auto& group : store_.Groups()) {
        const auto id = group.Id();
        if (!pool.IsL1MappedHostGroup(id)) parents += static_cast<double>(reference[id]) / pool.Packing(id);
    }
    for (const auto& group : store_.Groups()) {
        const auto id = group.Id();
        const bool mapped = pool.IsL1MappedHostGroup(id);
        if (!mapped && parents == 0) continue;
        const double capacity = mapped ? pool.L1MappedHostBlockCount(id)
                                       : static_cast<double>(reference[id]) * pool.NumLcmBlocks() / parents;
        // Child block ids are int32. Scaling two targets below then fits in int64.
        policy.target[id] = static_cast<std::int64_t>(
            std::min<double>(std::ceil(capacity - capacity * watermark), std::numeric_limits<std::int32_t>::max()));
        if (!mapped) policy.shared_scale = std::max(policy.shared_scale, policy.target[id]);
    }
    eviction_watermark_ = std::move(policy);
}

void CacheCoordinator::ReclaimDeviceCapacity() {
    if (!eviction_watermark_) return;
    ProfileSpan profile_span{"CacheCoordinator::ReclaimDeviceCapacity"};
    // A fragmented shared pool must not stall independent mapped slots.
    // Give each pool a fresh demand, selection and retry schedule.
    if (eviction_watermark_->shared_scale > 0) reclaimPoolCapacity(/*mapped=*/false);
    if (store_.DevicePool().HasL1MappedHostGroups()) reclaimPoolCapacity(/*mapped=*/true);
}

void CacheCoordinator::reclaimPoolCapacity(bool mapped) {
    auto& policy = *eviction_watermark_;
    auto& backoff = mapped ? policy.mapped : policy.shared;
    if (backoff.skip_rounds) {
        --backoff.skip_rounds;
        return;
    }
    const BlockPool& pool = store_.DevicePool();
    const auto& groups = store_.Groups();
    std::vector<BlockPlacementDemand> demand(groups.size());
    const auto top_up = [&](std::int64_t free, std::int64_t target) {
        return free + static_cast<std::int64_t>(std::ceil(static_cast<double>(target - free) * policy.fraction));
    };
    // Maintenance has no request-owned releases. Only unpinned cache
    // entries can contribute to the optimistic capacity bound.
    std::vector<std::int64_t> unpinned(mapped ? 0 : groups.size());
    bool has_candidates = false;
    bool mapped_shortfall = false;
    for (const auto& group : groups) {
        const auto id = group.Id();
        demand[id].blocks_by_bucket.resize(group.Allocator().ShardCount());
        if (pool.IsL1MappedHostGroup(id) != mapped) continue;
        const auto& index = group.Index();
        const auto available = index.NumEntries(pool) - index.NumPinnedEntries(pool);
        if (!mapped) {
            unpinned[id] = available;
            has_candidates |= available > 0;
            continue;
        }
        const std::int64_t free = pool.NumFreeSlots(id);
        if (free >= policy.target[id]) continue;
        mapped_shortfall = true;
        if (available > 0) {
            demand[id].any_bucket_blocks = std::min(top_up(free, policy.target[id]), free + available);
            has_candidates = true;
        }
    }
    if (mapped && !mapped_shortfall) backoff.failures = 0;
    // After a failure, check whether releases restored the shared reserve
    // even when there are no eviction candidates left.
    if (!has_candidates && (mapped || backoff.failures == 0)) return;

    std::pmr::monotonic_buffer_resource members;
    DeviceEvictionSelection selection{store_, &members};
    const DeviceEvictionPlanner planner{store_, evictor_.GdsRanker(), history_.CheckpointAgingFor(CacheTier::kDevice),
                                        write_back_evictions_};
    if (!mapped) {
        // The largest group supplies the units of the common scale. Count
        // existing holes in their own buckets and share each empty parent once.
        const auto set_shared = [&](std::int64_t scale) {
            for (const auto& group : groups) {
                const auto id = group.Id();
                if (pool.IsL1MappedHostGroup(id)) continue;
                const auto blocks = policy.target[id] * scale / policy.shared_scale;
                const auto shards = group.Allocator().ShardCount();
                std::ranges::fill(demand[id].blocks_by_bucket, blocks / shards);
                demand[id].any_bucket_blocks = blocks % shards;
            }
        };
        const auto fits = [&] { return selection.eviction_plan.SharedParentShortfall(demand) == 0; };
        // These probes read counts only. Walk the eviction order just once,
        // after bounding this round's goal by the unpinned capacity.
        const auto largest_fit = [&](std::int64_t lo, std::int64_t hi, auto&& feasible) {
            while (lo + 1 < hi) {
                const auto mid = lo + (hi - lo) / 2;
                set_shared(mid);
                if (feasible()) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            return lo;
        };
        set_shared(policy.shared_scale);
        if (fits()) {
            backoff.failures = 0;
            return;
        }
        if (!has_candidates) return;
        const auto free = largest_fit(0, policy.shared_scale, fits);
        auto goal = top_up(free, policy.shared_scale);
        set_shared(goal);
        const auto reclaimable = [&] {
            return planner.CouldFitAfterEviction(demand, [&](std::size_t id) { return unpinned[id]; }, nullptr);
        };
        if (!reclaimable()) {
            goal = largest_fit(free, goal, reclaimable);
            if (goal == free) return;
            set_shared(goal);
        }
    }

    const AdmissionCandidateConstraints constraints{&selection.scratch};
    const bool fits = planner.Plan(demand, constraints, selection, nullptr);
    // Record borrowed blockers before eviction can detach their entries.
    for (const auto& pin : selection.discovered_pins) store_.Boundaries().RememberDevicePin(pin);
    if (!fits) {
        // Pins and whole-segment constraints can prevent a fit. Back off
        // repeated fruitless walks without delaying any real admission.
        backoff.failures = std::min(backoff.failures + 1, 6U);
        backoff.skip_rounds = (1U << backoff.failures) - 1;
        return;
    }
    backoff.failures = 0;
    const auto reason = &CacheEvictor::DeviceEvictionStats::watermark;
    const CacheEvictor::VictimReasons reasons{.victim = reason, .stranded_suffix = reason, .request_reclaim = reason};
    for (const auto& victim : evictor_.EvictPlanned(selection.eviction, write_back_evictions_, reasons)) {
        FatalCheck(!pool.IsOccupied(victim.location), "watermark victim changed before eviction");
    }
    evictor_.DropEmptySegments();
}

}  // namespace tokenspeed
