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

#include "cache/coordinator/gds_planner.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>

#include "cache/coordinator/gds_tiered.h"
#include "cache/coordinator/recovery_route.h"
#include "core/profile_span.h"

namespace tokenspeed {

std::optional<PlannedEviction> PlanGdsEviction(const CacheStore& store, GdsRankWorker* ranker,
                                               const AdmissionCandidateConstraints& constraints,
                                               std::span<const BlockPlacementDemand> demands,
                                               CacheEvictionPlan& capacity, std::pmr::memory_resource* resource) {
    ProfileSpan profile_span{"Gds::PlanAttempt"};
    auto result = PlanTieredDeviceEviction(store, ranker, constraints, demands, resource);
    if (!result) return std::nullopt;
    for (const auto& set : result->victims) {
        for (const auto& member : set.members) {
            capacity.Remove(member.group_id, member.location);
        }
    }
    if (!store.HostPool()) {
        // Without a Host tier, keep the non-tiered commit representation expected by
        // CacheEvictor::EvictPlanned (and omit GdsEvictionCommit when no victims were needed).
        PlannedEviction device_only;
        if (result->gds && result->gds->tiered) {
            const auto& tiered = *result->gds->tiered;
            for (const auto& member : tiered.device_removals) {
                auto& set = device_only.victims.emplace_back(resource);
                set.exact_removal = true;
                set.members.push_back({member.group, member.location, false, member.request_reclaim});
            }
            if (!device_only.victims.empty()) {
                device_only.gds = MakeGdsEvictionCommit(GdsEvictionCommit{
                    .stats = tiered.stats,
                    .trace = tiered.trace,
                    .fresh_rejections = tiered.fresh_rejections,
                });
            }
        }
        return device_only;
    }
    return result;
}

// Single-key compaction check without a full-cache scan: allows removing a Device key iff it is unpinned,
// unprotected, and either an orphan (no live checkpoint depends on it) or already backed by Host/Disk without
// breaking the Host-suffix rule.
std::optional<PlannedEviction> PlanTieredCompaction(const CacheStore& store,
                                                    const AdmissionCandidateConstraints& constraints,
                                                    const CacheKey& key, std::pmr::memory_resource* resource) {
    ProfileSpan profile_span{"Gds::TieredCompaction"};
    const auto entry = store.Groups()[key.group_id].Index().Inspect(store.DevicePool(), key);
    if (!entry || entry->pinned || constraints.protected_locations.contains(entry->location)) {
        return std::nullopt;
    }
    const auto* node = store.Boundaries().Find(key.content_hash);
    bool safe = false;
    if (node == nullptr || !node->HasAnyCkptInSubtree()) {
        safe = true;
    } else if (store.GroupIsState(key.group_id)) {
        // State copy is safe to remove if every State group at `node` exists on Host/Promise/Disk.
        safe = (store.HostPool() != nullptr || store.DiskPool() != nullptr);
        if (safe) {
            for (std::size_t g = 0; g < store.Groups().size(); ++g) {
                if (!store.GroupIsState(g)) continue;
                const CacheKey sk{.group_id = static_cast<std::uint32_t>(g), .content_hash = key.content_hash};
                const bool on_host = store.HasReservedHostKey(sk) ||
                                     (store.HostPool() && store.Groups()[g].Index().Contains(*store.HostPool(), sk));
                const bool on_disk = store.DiskPool() && store.Groups()[g].Index().Contains(*store.DiskPool(), sk);
                if (!on_host && !on_disk) {
                    safe = false;
                    break;
                }
            }
        }
    } else {
        // KV copy is safe to remove if the exact key exists on Host/Promise/Disk AND the
        // recovery route remains intact (checked via lightweight trial view).
        const bool on_lower =
            store.HasReservedHostKey(key) ||
            (store.HostPool() && store.Groups()[key.group_id].Index().Contains(*store.HostPool(), key)) ||
            (store.DiskPool() && store.Groups()[key.group_id].Index().Contains(*store.DiskPool(), key));
        if (on_lower) {
            safe = CanRemoveDeviceCopyOnBoundaryTree(store, key);
        }
    }
    if (!safe) return std::nullopt;

    auto plan = std::make_shared<TieredGdsPlan>();
    plan->device_removals.push_back(TieredGdsPlan::Member{
        key.group_id, entry->location, key, constraints.request_reclaim_locations.contains(entry->location)});
    plan->stats.watermark = store.Checkpoints().Watermark();
    plan->stats.host_watermark = store.Checkpoints().HostWatermark();
    plan->stats.committed_plans = 1;
    plan->stats.device_copies_released = 1;
    return TieredVictims(std::move(plan), resource);
}

}  // namespace tokenspeed
