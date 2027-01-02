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
#include <optional>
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
    KvEventReconciler(CacheCoordinator& coordinator, std::int32_t prefix_granularity, bool enabled,
                      bool per_group_events);
    ~KvEventReconciler();

    KvEventReconciler(const KvEventReconciler&) = delete;
    KvEventReconciler& operator=(const KvEventReconciler&) = delete;
    KvEventReconciler(KvEventReconciler&&) = delete;
    KvEventReconciler& operator=(KvEventReconciler&&) = delete;

    bool Enabled() const noexcept { return enabled_; }
    bool PerGroupActive() const noexcept { return per_group_active_; }

    // Exclusive consumer of coordinator boundary route refreshes.
    KvEventBatch DrainBatch(bool disk_routes_enabled);

    void ClearUndescribedLowerTier() noexcept { undescribed_lower_tier_.clear(); }

    // Registers the descriptors of full pages [first_page, past_end_page).
    void RegisterPrefixPages(Request& request, std::span<const std::string> prefix_hashes, std::int32_t first_page,
                             std::int32_t past_end_page);
    // Registers descriptors for candidate prefix pages that are already
    // resident on Host/Disk without a local descriptor (e.g., an L3 read into
    // Host after local eviction when a partial State read prevented a Host
    // admission extension), while still skipping genuinely absent cold pages.
    void RegisterUndescribedLowerTierPages(Request& request, std::span<const std::string> prefix_hashes);
    // The descriptors a publication mutates: its full pages from the first it
    // registers an entry under (CacheCoordinator::FirstPublishedPage) and, at
    // a tail, the partial page under its tail hash (token_ids = the rows below
    // T, parent = the last full page).
    void RegisterPublication(Request& request, std::span<const std::string> prefix_hashes,
                             const CompletedPages& completed);
    // The boundaries (in tokens) of the tails an image's published slots sit
    // at, read off their descriptors at the retraction (none with the feed
    // off): the restore republishes such a slot after a drain may have
    // dropped its descriptor.
    std::vector<std::int32_t> TailsOf(const RetractionImage& image) const;
    // The descriptors a restore's ACK mutates when it republishes the image's
    // L2 slots: the whole prefix chain and the image's tails (TailsOf).
    // A drain dropped them when the victim's pages left the Device.
    void RegisterRestore(Request& request, std::span<const std::string> prefix_hashes,
                         std::span<const std::int32_t> tails);

private:
    struct Boundary {
        ContentHash content_hash{};
        // Parent boundary content hash (set when multi-granularity SWA ancestor
        // re-reconciliation is active and depth > 0).
        ContentHash parent_content_hash{};
        KvEventDescriptorRef stored{};
        // Position in the prefix chain (page index). Consumers resolve a
        // Stored event's parent_block_hash on receipt, so DrainBatch
        // orders each batch by depth rather than by mutation order.
        std::int32_t depth{0};
        // Out on each medium (KvEventMedium order), used on the flat path.
        std::array<bool, kNumKvEventMedia> published{};
        // Per-group published bitmask on each medium, used when `per_group_active_`.
        std::array<std::uint64_t, kNumKvEventMedia> published_groups{};
        std::size_t sink_slot{kNoSinkSlot};
        bool has_parent_content_hash{false};
        bool needs_reconcile{false};
        Boundary* next_free{nullptr};
    };

    static constexpr std::size_t kNoSinkSlot = static_cast<std::size_t>(-1);

    struct BoundaryKey {
        const ContentHash& operator()(const Boundary* boundary) const noexcept { return boundary->content_hash; }
    };

    KvEventBatch drainPerGroupBatch(bool disk_routes_enabled);
    // The descriptor of `tail` past the full pages `prefix_hashes`.
    void registerTail(Request& request, std::span<const std::string> prefix_hashes, const TailPublication& tail);
    void onBoundaryMutation(const CacheKey& key);
    void onLowerTierResidencyChange(const ContentHash& content_hash);
    void markMultiBlockSwaAncestorsForReconcile(const Boundary& mutated);
    Boundary* acquireBoundarySlot(const ContentHash& content_hash, KvEventDescriptorRef stored, std::int32_t depth,
                                  const ContentHash* parent_content_hash);
    void releaseBoundarySlot(Boundary* boundary);
    void markForReconcile(Boundary* boundary);

    CacheCoordinator& coordinator_;
    std::int32_t prefix_granularity_{0};
    bool enabled_{false};
    bool per_group_active_{false};
    // Active only when `per_group_active_` and at least one non-replayable SWA
    // group has `block_granularity < prefix_granularity`.
    std::uint64_t multi_block_swa_group_mask_{0};
    std::int64_t multi_block_swa_max_window_{0};
    std::int32_t multi_block_swa_max_sink_pages_{0};
    std::optional<bool> last_disk_routes_enabled_;
    // What the prefix index cannot tell us about a boundary: the token
    // descriptor the external event carries, and whether that event is
    // currently out (a BlockStored not yet followed by its BlockRemoved).
    // Residency itself is the coordinator's answer, never mirrored here.
    // Cache mutations and registrations only mark a boundary for reconcile;
    // DrainBatch reconciles each marked boundary against its residency on
    // the Device and on the Host, so the order of evictions and publications
    // inside one admission does not matter. After a drain, a descriptor exists
    // exactly for the boundaries with any Device cached child, including State
    // entries excluded from routing residency, or any Host entry or pending
    // Host store: their later mutations still need the descriptor.
    // Declared before `boundaries_` so the pointer index is destroyed before its nodes.
    std::deque<Boundary> boundary_storage_;
    Boundary* free_boundaries_{nullptr};
    FlatPointerIndex<Boundary*, ContentHash, BoundaryKey, std::hash<ContentHash>> boundaries_{nullptr};
    // The boundaries marked for reconcile. Mutations mark them in whatever
    // order the coordinator touches pages (evictions run suffix-first), so
    // this order carries no meaning; DrainBatch sorts the batch.
    std::vector<Boundary*> boundaries_to_reconcile_;
    // Live boundaries with `depth < multi_block_swa_max_sink_pages_`, kept in
    // sync via O(1) swap-pop for O(#roots) sink-ancestor re-reconciliation.
    std::vector<Boundary*> sink_boundaries_;
    std::vector<KvEventMutation> mutations_;
    KvEventPrefixView prefix_view_;
    std::vector<KvEventGroupMutation> group_mutations_;
    std::optional<PerGroupKvEventView> per_group_view_;
    // Tracks boundaries currently holding lower-tier (Host/Disk) residency with
    // no local KV-event descriptor (such as an L3 read into Host after local
    // eviction). Entries are added/removed by kLowerTierResidency notifications
    // and erased once a prompt registers their descriptor, so unrelated cold
    // admissions stay O(1) even while Host/Disk remain warm.
    std::unordered_set<ContentHash> undescribed_lower_tier_;
};

}  // namespace tokenspeed
