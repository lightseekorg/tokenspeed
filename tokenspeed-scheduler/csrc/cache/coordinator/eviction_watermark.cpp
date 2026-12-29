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
#include <optional>
#include <span>
#include <vector>

#include "cache/coordinator/device_eviction_planner.h"
#include "cache/coordinator/tier_eviction_planner.h"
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
    // Normalize the Device-primary mix by its cost in Device parents.
    // Host-primary groups live on HostPool and never compete for Device parents.
    double device_parents = 0;
    double host_parents = 0;
    const BlockPool* const host_pool = store_.HostPool();
    for (const auto& group : store_.Groups()) {
        const auto id = group.Id();
        if (store_.IsHostPrimary(id)) {
            if (host_pool != nullptr) host_parents += static_cast<double>(reference[id]) / host_pool->Packing(id);
        } else {
            device_parents += static_cast<double>(reference[id]) / pool.Packing(id);
        }
    }
    const std::int64_t nonreserved_host_parents =
        host_pool != nullptr ? std::max<std::int64_t>(0, static_cast<std::int64_t>(host_pool->NumLcmBlocks()) -
                                                             host_pool->RetractionParentReserve())
                             : 0;
    for (const auto& group : store_.Groups()) {
        const auto id = group.Id();
        if (store_.IsHostPrimary(id)) {
            if (host_pool == nullptr || host_parents == 0 || nonreserved_host_parents == 0) continue;
            const double capacity =
                static_cast<double>(reference[id]) * static_cast<double>(nonreserved_host_parents) / host_parents;
            policy.target[id] = static_cast<std::int64_t>(
                std::min<double>(std::ceil(capacity - capacity * watermark), std::numeric_limits<std::int32_t>::max()));
            policy.host_shared_scale = std::max(policy.host_shared_scale, policy.target[id]);
            continue;
        }
        if (device_parents == 0) continue;
        const double capacity = static_cast<double>(reference[id]) * pool.NumLcmBlocks() / device_parents;
        // Child block ids are int32. Scaling two targets below then fits in int64.
        policy.target[id] = static_cast<std::int64_t>(
            std::min<double>(std::ceil(capacity - capacity * watermark), std::numeric_limits<std::int32_t>::max()));
        policy.shared_scale = std::max(policy.shared_scale, policy.target[id]);
    }
    eviction_watermark_ = std::move(policy);
}

void CacheCoordinator::ReclaimDeviceCapacity() {
    if (!eviction_watermark_) return;
    ProfileSpan profile_span{"CacheCoordinator::ReclaimDeviceCapacity"};
    if (eviction_watermark_->shared_scale > 0) reclaimDevicePoolCapacity();
    if (eviction_watermark_->host_shared_scale > 0) reclaimHostPrimaryCapacity();
}

void CacheCoordinator::reclaimDevicePoolCapacity() {
    auto& policy = *eviction_watermark_;
    auto& backoff = policy.shared;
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
    std::vector<std::int64_t> unpinned(groups.size());
    bool has_candidates = false;
    for (const auto& group : groups) {
        const auto id = group.Id();
        demand[id].blocks_by_bucket.resize(group.Allocator().ShardCount());
        if (store_.IsHostPrimary(id)) continue;
        const auto& index = group.Index();
        const auto available = index.NumEntries(pool) - index.NumPinnedEntries(pool);
        unpinned[id] = available;
        has_candidates |= available > 0;
    }
    // After a failure, check whether releases restored the reserve
    // even when there are no eviction candidates left.
    if (!has_candidates && backoff.failures == 0) return;

    std::pmr::monotonic_buffer_resource members;
    DeviceEvictionSelection selection{store_, &members};
    const DeviceEvictionPlanner planner{store_, evictor_.GdsRanker(), history_.CheckpointAgingFor(CacheTier::kDevice),
                                        write_back_evictions_};
    // The largest group supplies the units of the common scale. Count
    // existing holes in their own buckets and share each empty parent once.
    const auto set_shared = [&](std::int64_t scale) {
        for (const auto& group : groups) {
            const auto id = group.Id();
            if (store_.IsHostPrimary(id)) continue;
            const auto blocks = policy.target[id] * scale / policy.shared_scale;
            const auto shards = group.Allocator().ShardCount();
            std::ranges::fill(demand[id].blocks_by_bucket, blocks / shards);
            demand[id].any_bucket_blocks = blocks % shards;
        }
    };
    const auto fits = [&] { return selection.eviction_plan.ParentShortfall(demand) == 0; };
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

    const AdmissionCandidateConstraints constraints{&selection.scratch};
    const bool planned_fits = planner.Plan(demand, constraints, selection, nullptr);
    // Record borrowed blockers before eviction can detach their entries.
    for (const auto& pin : selection.discovered_pins) store_.Boundaries().RememberDevicePin(pin);
    if (!planned_fits) {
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

void CacheCoordinator::reclaimHostPrimaryCapacity() {
    auto& policy = *eviction_watermark_;
    auto& backoff = policy.host_shared;
    if (backoff.skip_rounds) {
        --backoff.skip_rounds;
        return;
    }
    const BlockPool* const host_pool = store_.HostPool();
    if (host_pool == nullptr) return;
    const auto& groups = store_.Groups();
    std::vector<BlockPlacementDemand> demand(groups.size());
    std::vector<std::int64_t> unpinned(groups.size());
    bool has_candidates = false;
    for (const auto& group : groups) {
        const auto id = group.Id();
        demand[id].blocks_by_bucket.resize(group.Allocator().ShardCount());
        const auto& index = group.Index();
        const auto available = index.NumEntries(*host_pool) - index.NumPinnedEntries(*host_pool);
        unpinned[id] = available;
        has_candidates |= available > 0;
    }
    if (!has_candidates && backoff.failures == 0) return;

    const auto top_up = [&](std::int64_t free, std::int64_t target) {
        return free + static_cast<std::int64_t>(std::ceil(static_cast<double>(target - free) * policy.fraction));
    };
    const auto set_host_shared = [&](std::int64_t scale) {
        for (const auto& group : groups) {
            const auto id = group.Id();
            if (!store_.IsHostPrimary(id)) continue;
            const auto blocks = policy.target[id] * scale / policy.host_shared_scale;
            const auto shards = group.Allocator().ShardCount();
            std::ranges::fill(demand[id].blocks_by_bucket, blocks / shards);
            demand[id].any_bucket_blocks = blocks % shards;
        }
    };
    const ShadowOccupancy shadow{*host_pool, groups};
    const auto fits = [&] { return shadow.Fits(demand); };
    const auto largest_fit = [&](std::int64_t lo, std::int64_t hi, auto&& feasible) {
        while (lo + 1 < hi) {
            const auto mid = lo + (hi - lo) / 2;
            set_host_shared(mid);
            if (feasible()) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        return lo;
    };

    set_host_shared(policy.host_shared_scale);
    if (fits()) {
        backoff.failures = 0;
        return;
    }
    if (!has_candidates) return;

    const auto free = largest_fit(0, policy.host_shared_scale, fits);
    auto goal = top_up(free, policy.host_shared_scale);
    set_host_shared(goal);
    const std::int64_t signed_empty = static_cast<std::int64_t>(host_pool->NumEmptyLcmBlocks()) -
                                      static_cast<std::int64_t>(host_pool->RetractionParentReserve());
    const bool reserve_depleted = signed_empty < 0;
    std::vector<std::int64_t> max_bound_holes(groups.size(), 0);
    if (reserve_depleted) {
        for (std::size_t id = 0; id < groups.size(); ++id) {
            if (!store_.IsHostPrimary(id)) continue;
            const auto group_id = static_cast<std::uint32_t>(id);
            if (host_pool->Packing(group_id) <= 1) continue;
            // Every parent whose occupied slots are all unpinned entries yields
            // at most (occupied - 1) bound holes before emptying into the reserve.
            const std::int64_t fully_evictable = groups[id].Index().CountFullyEvictableParents(*host_pool);
            max_bound_holes[id] =
                static_cast<std::int64_t>(host_pool->NumFreeSlots(group_id)) + unpinned[id] - fully_evictable;
        }
    }
    const auto reclaimable_signed = [&] {
        std::int64_t parents_needed = 0;
        for (std::size_t id = 0; id < groups.size(); ++id) {
            const std::int64_t need = store_.IsHostPrimary(id) ? demand[id].TotalBlocks() : 0;
            const std::int64_t removable = unpinned[id];
            const std::int64_t excess = need - host_pool->NumFreeSlots(static_cast<std::uint32_t>(id)) - removable;
            const std::int64_t packing = host_pool->Packing(static_cast<std::uint32_t>(id));
            const std::int64_t parents_reclaimable =
                removable / host_pool->MinimumParentOccupancy(static_cast<std::uint32_t>(id));
            parents_needed +=
                excess > 0 ? CeilDiv(excess, packing) : -std::min((-excess) / packing, parents_reclaimable);
        }
        return parents_needed <= signed_empty;
    };
    const auto could_fit_in_bound_holes = [&] {
        for (std::size_t id = 0; id < groups.size(); ++id) {
            if (!store_.IsHostPrimary(id)) continue;
            const std::int64_t need = demand[id].TotalBlocks();
            if (need == 0) continue;
            if (need > max_bound_holes[id]) return false;
        }
        return true;
    };
    const auto reclaimable = [&] { return reclaimable_signed() || (reserve_depleted && could_fit_in_bound_holes()); };
    if (!reclaimable()) {
        goal = largest_fit(free, goal, reclaimable);
        if (goal == free) return;
        set_host_shared(goal);
    }

    const CheckpointAging host_aging = history_.CheckpointAgingFor(CacheTier::kHost);
    std::optional<TierEvictionPlanner> host_planner;
    bool planned_fits =
        PlanHostTierEviction(store_, host_aging, *host_pool, demand, /*protected_locations=*/nullptr, host_planner);
    if (!planned_fits && reserve_depleted && !reclaimable_signed()) {
        const auto signed_goal = largest_fit(free, goal, reclaimable_signed);
        if (signed_goal > free) {
            set_host_shared(signed_goal);
            planned_fits = PlanHostTierEviction(store_, host_aging, *host_pool, demand,
                                                /*protected_locations=*/nullptr, host_planner);
        }
    }
    if (!planned_fits) {
        backoff.failures = std::min(backoff.failures + 1, 6U);
        backoff.skip_rounds = (1U << backoff.failures) - 1;
        return;
    }
    host_planner->Minimize(demand);
    backoff.failures = 0;
    for (const auto& set : host_planner->Victims()) {
        for (const auto& member : set.members) {
            evictor_.EvictHostCachedBlock(member.group_id, member.location, &CacheEvictor::HostEvictionStats::lru);
            FatalCheck(!host_pool->IsOccupied(member.location), "host watermark victim changed before eviction");
        }
    }
}

}  // namespace tokenspeed
