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

#include <array>
#include <cstdint>
#include <deque>
#include <span>
#include <string>
#include <unordered_set>
#include <vector>

#include "cache/core/cache_types.h"
#include "cache/core/content_hash.h"
#include "cache/prefix/flat_pointer_index.h"
#include "scheduler/kv_cache_events.h"

namespace tokenspeed {

class CacheCoordinator;
class Request;

// Tracks KV-event boundary descriptors, binds the coordinator's cache mutation
// sink for its lifetime, and reconciles dirty boundaries into prefix-closed
// KvEventBatch deltas on drain.
class KvEventReconciler {
public:
    KvEventReconciler(CacheCoordinator& coordinator, std::int32_t prefix_granularity, bool enabled);
    ~KvEventReconciler();

    KvEventReconciler(const KvEventReconciler&) = delete;
    KvEventReconciler& operator=(const KvEventReconciler&) = delete;
    KvEventReconciler(KvEventReconciler&&) = delete;
    KvEventReconciler& operator=(KvEventReconciler&&) = delete;

    bool Enabled() const noexcept { return enabled_; }

    // Exclusive consumer of coordinator boundary route refreshes.
    KvEventBatch DrainBatch(bool disk_routes_enabled);
    std::vector<KvCacheEvent> DrainEvents(bool disk_routes_enabled);

    void ClearUndescribedLowerTier() noexcept { undescribed_lower_tier_.clear(); }

    void RegisterPrefixPages(Request& request, std::span<const std::string> prefix_hashes, std::int32_t first_page,
                             std::int32_t past_end_page);
    void RegisterUndescribedLowerTierPages(Request& request, std::span<const std::string> prefix_hashes);
    void RegisterPublication(Request& request, std::span<const std::string> prefix_hashes,
                             const CompletedPages& completed);
    std::vector<std::int32_t> TailsOf(const RetractionImage& image) const;
    void RegisterRestore(Request& request, std::span<const std::string> prefix_hashes,
                         std::span<const std::int32_t> tails);
    void RegisterTail(Request& request, std::span<const std::string> prefix_hashes, const TailPublication& tail);

private:
    struct Boundary {
        ContentHash content_hash{};
        KvEventDescriptorRef stored{};
        std::int32_t depth{0};
        std::array<bool, kNumKvEventMedia> published{};
        bool needs_reconcile{false};
        Boundary* next_free{nullptr};
    };

    struct BoundaryKey {
        const ContentHash& operator()(const Boundary* boundary) const noexcept { return boundary->content_hash; }
    };

    void onBoundaryMutation(const ContentHash& content_hash);
    void onLowerTierResidencyChange(const ContentHash& content_hash);
    Boundary* acquireBoundarySlot(const ContentHash& content_hash, KvEventDescriptorRef stored, std::int32_t depth);
    void releaseBoundarySlot(Boundary* boundary);
    void markForReconcile(Boundary* boundary);

    CacheCoordinator& coordinator_;
    std::int32_t prefix_granularity_{0};
    bool enabled_{false};
    // Declared before `boundaries_` so the pointer index is destroyed before its nodes.
    std::deque<Boundary> boundary_storage_;
    Boundary* free_boundaries_{nullptr};
    FlatPointerIndex<Boundary*, ContentHash, BoundaryKey, std::hash<ContentHash>> boundaries_{nullptr};
    std::vector<Boundary*> boundaries_to_reconcile_;
    std::vector<KvEventMutation> mutations_;
    KvEventPrefixView prefix_view_;
    std::unordered_set<ContentHash> undescribed_lower_tier_;
};

}  // namespace tokenspeed
