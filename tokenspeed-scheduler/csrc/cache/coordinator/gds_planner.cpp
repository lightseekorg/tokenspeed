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

#include "cache/coordinator/gds_tiered.h"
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
        // CacheEvictor::EvictPlanned (and omit the GDS commit when no victims were needed).
        PlannedEviction device_only;
        if (const TieredGdsPlan* tiered = TieredGdsPlanOf(*result)) {
            for (const auto& member : tiered->device_removals) {
                auto& set = device_only.victims.emplace_back(resource);
                set.exact_removal = true;
                set.members.push_back({member.group, member.location, false, member.request_reclaim});
            }
            if (!device_only.victims.empty()) {
                device_only.commit = MakeGdsEvictionCommit(GdsEvictionCommit{
                    .stats = tiered->stats,
                    .trace = tiered->trace,
                    .fresh_rejections = tiered->fresh_rejections,
                });
            }
        }
        return device_only;
    }
    return result;
}

}  // namespace tokenspeed
