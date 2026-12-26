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

#include "scheduler/operations/admission.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "fsm/forward_states.h"
#include "fsm/pd_events.h"
#include "utils.h"

namespace tokenspeed {

void OrderHostPagesToCopy(std::vector<std::pair<std::int32_t, std::int32_t>>& copies) {
    if (copies.size() <= 1) {
        return;
    }
    std::vector<std::pair<std::int32_t, std::int32_t>> ordered;
    ordered.reserve(copies.size());
    std::vector<std::pair<std::int32_t, std::int32_t>> pending = std::move(copies);
    std::unordered_set<std::int32_t> pending_sources;
    pending_sources.reserve(pending.size());
    while (!pending.empty()) {
        pending_sources.clear();
        for (const auto& [src, dst] : pending) {
            (void)dst;
            pending_sources.insert(src);
        }
        std::vector<std::pair<std::int32_t, std::int32_t>> next_pending;
        bool progressed = false;
        for (const auto& entry : pending) {
            if (!pending_sources.contains(entry.second)) {
                ordered.push_back(entry);
                progressed = true;
            } else {
                next_pending.push_back(entry);
            }
        }
        if (!progressed) {
            // Remaining pure cycle (e.g., p1 <-> p3): HostCacheStorage::copy_blocks
            // breaks cycles with a temporary scratch buffer.
            ordered.insert(ordered.end(), next_pending.begin(), next_pending.end());
            break;
        }
        pending = std::move(next_pending);
    }
    copies = std::move(ordered);
}

void PruneDeadHostCopies(ExecutionPlan& plan, std::span<const std::string> cache_group_ids, const CacheStore& store) {
    const BlockPool* const host_pool = store.HostPool();
    if (host_pool == nullptr || !store.HasHostPrimaryGroups()) {
        return;
    }
    for (std::size_t i = 0; i < cache_group_ids.size(); ++i) {
        if (!store.IsHostPrimary(i)) {
            continue;
        }
        const std::string& group_name = cache_group_ids[i];
        const auto group_id = static_cast<std::uint32_t>(i);
        if (const auto copies_it = plan.host_pages_to_copy.find(group_name);
            copies_it != plan.host_pages_to_copy.end() && !copies_it->second.empty()) {
            auto& copies = copies_it->second;
            const auto erased = std::erase_if(copies, [&](const std::pair<std::int32_t, std::int32_t>& entry) {
                const std::int32_t dst = entry.second;
                const auto loc = host_pool->ResolveCacheBlockLocation(group_id, dst);
                const bool dead =
                    !loc || !host_pool->IsOccupied(*loc) || host_pool->BoundGroup(loc->lcm_block_id) != group_id ||
                    (plan.TrackedHostCopyGeneration(group_name, dst).has_value() &&
                     host_pool->OccupiedGeneration(*loc) != *plan.TrackedHostCopyGeneration(group_name, dst));
                if (dead) {
                    plan.UntrackHostCopyDestination(group_name, dst);
                }
                return dead;
            });
            if (erased > 0) {
                OrderHostPagesToCopy(copies);
            }
        }
        if (const auto zeroes_it = plan.pages_to_zero.find(group_name);
            zeroes_it != plan.pages_to_zero.end() && !zeroes_it->second.empty()) {
            std::erase_if(zeroes_it->second, [&](std::int32_t page) {
                const auto loc = host_pool->ResolveCacheBlockLocation(group_id, page);
                return !loc || !host_pool->IsOccupied(*loc) || host_pool->BoundGroup(loc->lcm_block_id) != group_id;
            });
        }
    }
}

void RecordAdmittedPages(ExecutionPlan& plan, std::span<const std::string> cache_group_ids, const CacheStore& store,
                         const AdmissionResult& result) {
    _assert(
        result.new_page_ids.size() == cache_group_ids.size() && result.pages_to_copy.size() == cache_group_ids.size(),
        "admission page groups must match scheduler config");
    const BlockPool* const host_pool = store.HostPool();
    for (std::size_t i = 0; i < cache_group_ids.size(); ++i) {
        const std::string& group_name = cache_group_ids[i];
        const auto group_id = static_cast<std::uint32_t>(i);
        auto& pending = plan.pages_to_zero[group_name];
        const bool host_primary = store.IsHostPrimary(i);
        auto& copies = host_primary ? plan.host_pages_to_copy[group_name] : plan.pages_to_copy[group_name];
        // Prune any generation-tracked earlier Host copy whose destination was
        // deduplicated, evicted, or released during this admission (including
        // when commitAdmission immediately reused the physical slot for
        // copy_in_blocks or PD landed_tokens without listing it in new_page_ids
        // or pages_to_copy).
        if (host_primary && host_pool != nullptr && !copies.empty()) {
            std::erase_if(copies, [&](const std::pair<std::int32_t, std::int32_t>& entry) {
                const std::int32_t dst = entry.second;
                const auto tracked = plan.TrackedHostCopyGeneration(group_name, dst);
                if (!tracked) {
                    return false;
                }
                const auto loc = host_pool->ResolveCacheBlockLocation(group_id, dst);
                if (!loc || !host_pool->IsOccupied(*loc) || host_pool->BoundGroup(loc->lcm_block_id) != group_id ||
                    host_pool->OccupiedGeneration(*loc) != *tracked) {
                    plan.UntrackHostCopyDestination(group_name, dst);
                    return true;
                }
                return false;
            });
        }
        // The runtime copies before it zeroes: a page both copied into and
        // zeroed in one plan would lose the copy. For Host-primary groups, an
        // earlier HostCompact copy in this round may have targeted a block
        // whose owner was subsequently capacity-aborted (releasing the block
        // back to the free pool); drop that dead copy before reusing the slot.
        for (const std::int32_t page : result.new_page_ids[i]) {
            if (host_primary) {
                std::erase_if(copies, [page](const std::pair<std::int32_t, std::int32_t>& entry) {
                    return entry.second == page;
                });
                plan.UntrackHostCopyDestination(group_name, page);
            }
            _assert(std::ranges::find(copies, page, &std::pair<std::int32_t, std::int32_t>::second) == copies.end(),
                    "a copy destination is never zeroed");
        }
        pending.insert(pending.end(), result.new_page_ids[i].begin(), result.new_page_ids[i].end());
        // The runtime reads every copy's source as the plan found it, so a
        // copy from a block an earlier copy of the plan fills -- the retry's
        // private copy of a tail block its lone-request compaction just moved
        // -- reads that copy's source instead; composed back onto its own
        // source, the block holds those bytes already (the arena refuses a
        // self copy).
        for (auto [source, destination] : result.pages_to_copy[i]) {
            if (host_primary) {
                std::erase_if(copies, [destination](const std::pair<std::int32_t, std::int32_t>& entry) {
                    return entry.second == destination;
                });
                plan.UntrackHostCopyDestination(group_name, destination);
            }
            _assert(
                std::ranges::find(copies, destination, &std::pair<std::int32_t, std::int32_t>::second) == copies.end(),
                "a plan writes each copy destination once");
            _assert(std::ranges::find(pending, destination) == pending.end(), "a copy destination is never zeroed");
            if (const auto earlier = std::ranges::find(copies, source, &std::pair<std::int32_t, std::int32_t>::second);
                earlier != copies.end()) {
                source = earlier->first;
                if (source == destination) {
                    continue;
                }
            }
            copies.emplace_back(source, destination);
            if (host_primary && host_pool != nullptr) {
                if (const auto loc = host_pool->ResolveCacheBlockLocation(group_id, destination)) {
                    plan.TrackHostCopyDestination(group_name, destination, host_pool->OccupiedGeneration(*loc));
                }
            }
        }
        if (host_primary) {
            OrderHostPagesToCopy(copies);
        }
    }
}

StepCopyIns StepCopyInsOf(Request& request, const RequestProgress& progress, std::optional<CopyInPoint> copy_in_point) {
    // The publication of a prompt end the owner keeps writing past spends the
    // copy-in blocks the request holds for it; no other admission does. The
    // request holds them from the admission that reserves for the point
    // (copy_in_point) to the one that spends them, and a compaction in
    // between moves them with their slots.
    const bool copies_in = progress.completed_pages && progress.completed_pages->tail &&
                           progress.completed_pages->owner_tail == OwnerTail::kCopiedIn;
    const std::span<std::vector<CacheBlockRef>> held =
        copies_in || copy_in_point ? std::span<std::vector<CacheBlockRef>>(request.CopyInBlocksRef())
                                   : std::span<std::vector<CacheBlockRef>>{};
    return StepCopyIns{.held = held, .spent = copies_in ? held : std::span<std::vector<CacheBlockRef>>{}};
}

bool OthersHoldPages(std::span<const std::unique_ptr<Request>> requests, const Request& request) {
    return std::ranges::any_of(requests, [&request](const std::unique_ptr<Request>& other) {
        return other.get() != &request && other->HoldsPages();
    });
}

bool PdTransferInFlight(Role role, const Request& request) {
    switch (role) {
        case Role::kD:
            return request.IsAnyOf<fsm::RemotePrefilling, fsm::PdTransferring>();
        case Role::kP:
            // Every page-holding state but Finishing, PdTransferring
            // included: SucceededEvent moves a request to Finishing once the
            // peer has read its pages.
            return request.HoldsPages() && !request.Is<fsm::Finishing>();
        case Role::kFused:
            return request.Is<fsm::PdTransferring>();
    }
    return false;
}

}  // namespace tokenspeed
