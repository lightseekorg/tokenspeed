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

#include "core/profile_span.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <memory>
#include <memory_resource>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <iterator>
#include <utility>

#include "cache/coordinator/recovery_route.h"
#include "cache/coordinator/shadow_occupancy.h"
#include "cache/coordinator/tier_eviction_planner.h"
#include "cache/prefix/prefix_matcher.h"
#include "utils.h"

namespace tokenspeed {

std::size_t CacheCoordinator::DemoteSession(const std::string& session_id, bool ended) {
    return DemoteSessions({session_id}, ended);
}

std::size_t CacheCoordinator::DemoteSessions(const std::vector<std::string>& ids, bool ended) {
    return demoteOwners(sessions_.DemoteSessions(ids, ended));
}

std::size_t CacheCoordinator::DemoteCacheGroups(const std::vector<std::string>& ids, bool ended) {
    return demoteOwners(sessions_.DemoteCacheGroups(ids, ended));
}

std::size_t CacheCoordinator::demoteOwners(const SessionRegistry::DemotedOwners& demoted) {
    if (demoted.tags.empty()) return 0;
    std::size_t changed = 0;
    for (auto& group : store_.Groups()) {
        changed += group.Index().DemoteSessions(store_.DevicePool(), demoted.tags);
        if (store_.HostPool()) changed += group.Index().DemoteSessions(*store_.HostPool(), demoted.tags);
    }
    return changed;
}

CacheCoordinator::CacheCoordinator(std::vector<CacheGroup> groups, std::int32_t prefix_granularity, BlockPool& pool,
                                   bool enable_l3_storage, BlockPool* host_pool, BlockPool* disk_pool,
                                   BlockPool* snapshot_pool, bool stream_device_cache_to_host,
                                   bool write_back_evictions, std::int64_t checkpoint_retention_requests,
                                   std::int32_t checkpoint_retention_leaf_distance, bool use_pinned_entry_bound,
                                   bool host_l2_enabled)
    : store_{std::move(groups),
             prefix_granularity,
             pool,
             host_pool,
             disk_pool,
             snapshot_pool,
             write_back_evictions,
             checkpoint_retention_leaf_distance,
             use_pinned_entry_bound,
             host_l2_enabled},
      stream_device_cache_to_host_{stream_device_cache_to_host && host_pool != nullptr && host_l2_enabled},
      write_back_evictions_{write_back_evictions},
      history_{store_.Checkpoints(), checkpoint_retention_requests},
      storage_{store_, prober_, host_, enable_l3_storage && host_pool != nullptr && host_l2_enabled} {
    _assert(!write_back_evictions_ || (host_pool != nullptr && host_l2_enabled),
            "writing evictions back needs a Host L2 pool");
    _assert(!(stream_device_cache_to_host_ && write_back_evictions_),
            "the Host tier is fed by publication or by eviction, not both");
}

CacheCoordinator::RecoveryMetadata CacheCoordinator::TrackRecoveryMetadata(const PromptPrefix& prompt,
                                                                           std::int32_t boundary_tokens) {
    if (!store_.UsesGds() || store_.NumStateGroups() == 0 || boundary_tokens == 0 ||
        prompt.tokens.size() < static_cast<std::size_t>(boundary_tokens))
        return {};
    const auto pages = static_cast<std::size_t>(boundary_tokens / store_.PrefixGranularity());
    const auto hashes = prompt.prefix_hashes.first(pages);
    const auto tokens = prompt.tokens.first(static_cast<std::size_t>(boundary_tokens));
    std::optional<TailPublication> tail;
    const auto tail_tokens = boundary_tokens % store_.PrefixGranularity();
    if (tail_tokens > 0) {
        tail = TailPublication{.tail_tokens = tail_tokens,
                               .hash = HashPrefixPage(tokens.last(static_cast<std::size_t>(tail_tokens)),
                                                      hashes.empty() ? ContentHash{} : ContentHash{hashes.back()})};
    }
    const ContentHash hash = tail ? tail->hash : ContentHash{hashes.back()};
    store_.Checkpoints().Observe(tokens, hashes, tail, /*access_epoch=*/0);
    CheckpointTree::MetadataHold hold{store_.Checkpoints(), hash};
    auto boundary = store_.Boundaries().LinkPublication(
        CompletedPages{.tokens = tokens, .prefix_hashes = hashes, .tail = tail, .publish_state = true});
    syncCheckpoint(hash);
    return RecoveryMetadata{std::move(boundary), std::move(hold)};
}

CacheCoordinator::~CacheCoordinator() {
    // Teardown order: detach the external KV sink while the scheduler is
    // tearing down, drain recorded write-back segments while the rank worker is
    // still alive, shut down and join the rank worker, then clear groups before
    // reverse member destruction.
    store_.SetMutationSink(nullptr);
    evictor_.ClearSegments();
    evictor_.Shutdown();
    store_.ClearGroups();
}

bool CacheCoordinator::GroupIsState(std::size_t i) const {
    return store_.GroupIsState(i);
}

bool CacheCoordinator::deviceCacheIsClearable() const {
    for (const CacheGroup& group : store_.Groups()) {
        if (group.Index().NumPinnedEntries(store_.DevicePool()) != 0) {
            return false;
        }
    }
    return true;
}

bool CacheCoordinator::CacheIsClearable(bool include_host) const {
    if (!deviceCacheIsClearable()) {
        return false;
    }
    if (!include_host) {
        return true;
    }
    return host_.IsClearable() && disk_.NumPinnedDiskCachedBlocks() == 0;
}

bool CacheCoordinator::CacheIsClearableAfterStorageDrain(
    std::span<const CacheBlockRef* const> storage_refs, std::span<const CacheBlockRef* const> disk_storage_refs) const {
    if (!deviceCacheIsClearable()) return false;
    const auto clearable_after_drain = [&](const BlockPool* pool, std::span<const CacheBlockRef* const> refs) {
        if (pool == nullptr) return refs.empty();
        std::unordered_map<const CacheBlock*, std::size_t> storage_counts;
        for (const CacheBlockRef* ref : refs) {
            if (ref == nullptr || !*ref || !ref->IsOwnedBy(*pool)) return false;
            ++storage_counts[ref->operator->()];
        }
        for (const auto& group : store_.Groups()) {
            bool clearable = true;
            group.Index().ForEachBlockRef(*pool, [&](const CacheBlockRef& ref) {
                const auto it = storage_counts.find(ref.operator->());
                const auto storage_count = it == storage_counts.end() ? 0 : it->second;
                if (ref.use_count() != 1 + storage_count) clearable = false;
            });
            if (!clearable) return false;
        }
        return true;
    };
    return clearable_after_drain(store_.HostPool(), storage_refs) &&
           clearable_after_drain(store_.DiskPool(), disk_storage_refs);
}

bool CacheCoordinator::CacheIsClearableRetainingStorage(std::span<const CacheBlockRef* const> storage_refs) const {
    if (evictor_.HasSegments() || !deviceCacheIsClearable() || disk_.NumPinnedDiskCachedBlocks() != 0 ||
        store_.ActiveParentGauge().AnyActive() ||
        (store_.HostActiveParentGauge() != nullptr && store_.HostActiveParentGauge()->AnyActive())) {
        return false;
    }
    std::size_t device_entries = 0;
    for (const auto& group : store_.Groups()) device_entries += group.Index().NumEntries(store_.DevicePool());
    // An active, not-yet-indexed Device block is protected too.
    if (device_entries != static_cast<std::size_t>(store_.DevicePool().NumOccupiedSlots())) return false;

    if (const BlockPool* disk_pool = store_.DiskPool()) {
        std::size_t disk_entries = 0;
        for (const auto& group : store_.Groups()) disk_entries += group.Index().NumEntries(*disk_pool);
        if (disk_entries != static_cast<std::size_t>(disk_pool->NumOccupiedSlots())) return false;
    }

    const BlockPool* pool = store_.HostPool();
    if (pool == nullptr) return storage_refs.empty();
    struct References {
        std::size_t storage{0};
        std::size_t indexed{0};
        std::uint32_t observed{0};
    };
    std::unordered_map<const CacheBlock*, References> counts;
    for (const CacheBlockRef* ref : storage_refs) {
        if (ref == nullptr || !*ref || !ref->IsOwnedBy(*pool)) return false;
        auto& count = counts[ref->operator->()];
        ++count.storage;
        count.observed = ref->use_count();
    }
    for (const auto& group : store_.Groups()) {
        group.Index().ForEachBlockRef(*pool, [&](const CacheBlockRef& ref) {
            auto& count = counts[ref.operator->()];
            ++count.indexed;
            count.observed = ref.use_count();
        });
    }
    std::unordered_set<CacheBlockLocation, CacheBlockLocationHash> locations;
    // NOLINTNEXTLINE(tokenspeed-pointer-unordered-iteration): pure boolean validation across distinct blocks
    for (const auto& [block, count] : counts) {
        if (!block->IsOwnedBy(*pool) || !pool->IsOccupied(block->Location()) || count.indexed > 1 ||
            count.observed != count.storage + count.indexed || !locations.insert(block->Location()).second) {
            return false;
        }
    }
    // This catches unindexed, non-storage Host owners as well as pins on an
    // indexed block shared by storage and an active request or tier transfer.
    return locations.size() == static_cast<std::size_t>(pool->NumOccupiedBlocks());
}

void CacheCoordinator::ClearCacheRetainingStorage() {
    FatalCheck(ClearDeviceCache(), "retaining-storage clear keeps its Device preflight valid");
    evictor_.InvalidateHostEntries();
    disk_.InvalidateAll();
    store_.Boundaries().ClearAfterCacheClear();
    boundary_routes_disk_enabled_.reset();
    store_.Checkpoints().Clear();
}

bool CacheCoordinator::ClearDeviceCache() {
    // Every plan drains what its admissions, restores and compactions recorded; a clear
    // runs between plans and drops what it evicts.
    _assert(!evictor_.HasSegments(), "a cache clear runs with no eviction left undrained");
    VictimSet cached{std::pmr::get_default_resource()};
    for (const CacheGroup& group : store_.Groups()) {
        const PrefixCacheIndex& index = group.Index();
        const std::vector<PrefixCacheIndex::EvictionCandidate> group_entries =
            index.EvictableCandidates(store_.DevicePool());
        if (static_cast<std::int32_t>(group_entries.size()) != index.NumEntries(store_.DevicePool())) {
            return false;
        }
        for (const PrefixCacheIndex::EvictionCandidate& entry : group_entries) {
            cached.members.push_back(VictimSet::Member{.group_id = group.Id(),
                                                       .location = entry.location,
                                                       .in_stranded_suffix = false,
                                                       .is_request_reclaim = false});
        }
    }

    host_.DropPendingStores();
    // The cascade of an earlier eviction may already have taken one.
    for (const CacheEvictor::UnevictedVictim& victim : evictor_.EvictPlanned(
             std::span{&cached, 1}, /*write_back=*/false,
             CacheEvictor::VictimReasons{.victim = &CacheEvictor::DeviceEvictionStats::flush,
                                         .stranded_suffix = &CacheEvictor::DeviceEvictionStats::flush,
                                         .request_reclaim = &CacheEvictor::DeviceEvictionStats::flush})) {
        FatalCheck(!store_.DevicePool().IsOccupied(victim.location), "clearable Device cache entry disappeared");
    }
    // A Device-only clear leaves Host L2 untouched: the Host pages under a
    // Device prefix it emptied are not collected for it.
    store_.Boundaries().ClearDeadCandidates();
    if (eviction_watermark_) {
        eviction_watermark_->shared = {};
    }
    return true;
}

bool CacheCoordinator::ClearCache() {
    if (store_.HostPool() == nullptr) {
        return ClearDeviceCache();
    }

    // Every entry of a lower tier, or nullopt when one is held.
    const auto clearable_entries =
        [&](const BlockPool& pool) -> std::optional<std::vector<std::pair<std::uint32_t, CacheBlockLocation>>> {
        std::vector<std::pair<std::uint32_t, CacheBlockLocation>> locations;
        for (const CacheGroup& group : store_.Groups()) {
            const PrefixCacheIndex& index = group.Index();
            const std::vector<PrefixCacheIndex::EvictionCandidate> group_entries = index.EvictableCandidates(pool);
            if (static_cast<std::int32_t>(group_entries.size()) != index.NumEntries(pool)) {
                return std::nullopt;
            }
            for (const PrefixCacheIndex::EvictionCandidate& entry : group_entries) {
                locations.emplace_back(group.Id(), entry.location);
            }
        }
        return locations;
    };
    const auto host_locations = clearable_entries(*store_.HostPool());
    if (!host_locations) {
        return false;
    }
    std::vector<std::pair<std::uint32_t, CacheBlockLocation>> disk_locations;
    if (store_.DiskPool() != nullptr) {
        auto entries = clearable_entries(*store_.DiskPool());
        if (!entries) {
            return false;
        }
        disk_locations = std::move(*entries);
    }

    // ClearDeviceCache performs its complete pin check before mutation. Since
    // Host and Disk were checked above, a false return leaves every tier
    // unchanged.
    if (!ClearDeviceCache()) {
        return false;
    }
    for (const auto& [group_id, location] : *host_locations) {
        evictor_.FlushHostEntry(group_id, location);
    }
    for (const auto& [group_id, location] : disk_locations) {
        evictor_.FlushDiskEntry(group_id, location);
    }
    // With every tier empty no node is left: no eviction store holds one, as
    // the scheduler refuses a clear while a store is in flight. What the Host
    // evictions queued for collection goes, and so do the tail hints.
    store_.Boundaries().ClearAfterCacheClear();
    boundary_routes_disk_enabled_.reset();
    store_.Checkpoints().Clear();
    return true;
}

namespace {

constexpr std::uint8_t TierBit(std::size_t tier) {
    return static_cast<std::uint8_t>(1u << tier);
}

bool CoversTier(std::uint8_t residency, std::size_t tier) {
    const auto accepted = tier == BoundaryTree::kDisk ? TierBit(tier) | TierBit(BoundaryTree::kHost) : TierBit(tier);
    return (residency & accepted) != 0;
}

constexpr std::uint8_t CoverageBits(std::uint8_t residency) {
    return static_cast<std::uint8_t>(
        (residency & TierBit(BoundaryTree::kHost)) ? (residency | TierBit(BoundaryTree::kDisk)) : residency);
}

}  // namespace

CacheCoordinator::BoundaryEventStatus CacheCoordinator::GetBoundaryEventStatus(const CacheKey& boundary,
                                                                               std::int32_t tail_tokens,
                                                                               bool disk_enabled) {
    RefreshBoundaryRoutes(disk_enabled);
    return BoundaryEventStatusFor(boundary, tail_tokens);
}

CacheCoordinator::BoundaryEventStatus CacheCoordinator::BoundaryEventStatusFor(const CacheKey& boundary,
                                                                               std::int32_t tail_tokens) const {
    const auto* node = store_.Boundaries().Find(boundary.content_hash);
    if (node == nullptr) return {};
    BoundaryEventStatus status{};
    status.retains_descriptor = node->OnDevice() || node->OnHost() || node->OnDisk();
    if (store_.RoutingHistoryGroups().empty()) return status;

    std::int64_t expected_device_closed = 0;
    std::int64_t expected_host_primary_closed = 0;
    for (const auto group : store_.RoutingHistoryGroups()) {
        const auto id = static_cast<std::int32_t>(group);
        const std::int64_t blocks =
            tail_tokens > 0 ? store_.TailBlocksFor(id, tail_tokens) : store_.BlocksPerBoundary(id);
        if (store_.IsHostPrimary(group)) {
            expected_host_primary_closed += blocks;
        } else {
            expected_device_closed += blocks;
        }
    }
    const std::int64_t expected_total_closed = expected_device_closed + expected_host_primary_closed;
    const bool ram_route = store_.DiskPool() == nullptr || node->routes.ram_route;
    // When Device holds every Device-primary closed block of this boundary,
    // every Device-primary closed block on Host is paired (ClosedPairs()), so
    // ClosedEntries(kHost) - ClosedPairs() counts only Host-primary blocks.
    const std::int64_t host_primary_closed =
        static_cast<std::int64_t>(node->ClosedEntries(BoundaryTree::kHost)) - node->ClosedPairs();
    const bool host_primary_present =
        expected_host_primary_closed == 0 || host_primary_closed == expected_host_primary_closed;
    const bool device_history = expected_device_closed > 0 &&
                                node->ClosedEntries(BoundaryTree::kDevice) == expected_device_closed &&
                                host_primary_present;
    status.device_publishable = ram_route && device_history;
    status.host_publishable =
        ram_route && store_.HostPool() && node->ClosedEntries(BoundaryTree::kHost) == expected_total_closed;
    const bool disk_history = node->routes.history_on_host_or_disk && node->ClosedEntries(BoundaryTree::kDisk) > 0;
    status.disk_publishable =
        boundary_routes_disk_enabled_.value_or(false) && node->routes.disk_route &&
        (disk_history || (!ram_route && (device_history || node->routes.history_on_host_or_disk)));
    return status;
}

bool CacheCoordinator::HasLowerTierBoundary(const ContentHash& content_hash) const {
    const auto* node = store_.Boundaries().Find(content_hash);
    return node != nullptr && (node->OnHost() || node->OnDisk());
}

std::vector<ContentHash> CacheCoordinator::RefreshBoundaryRoutes(bool disk_enabled) {
    return refreshBoundaryRoutesImpl<false>(disk_enabled, nullptr);
}

template <bool TrackStats>
std::vector<ContentHash> CacheCoordinator::refreshBoundaryRoutesImpl(bool disk_enabled,
                                                                     BoundaryRouteRefreshStats* stats) {
    const auto* disk = store_.DiskPool();
    if (!disk || store_.RoutingHistoryGroups().empty()) return {};
    const bool rebuild = boundary_routes_disk_enabled_ != disk_enabled;
    boundary_routes_disk_enabled_ = disk_enabled;
    auto& tree = store_.Boundaries();
    auto& scratch = route_refresh_scratch_;
    tree.TakeRouteChanges(scratch.changes);
    auto& changes = scratch.changes;
    std::vector<ContentHash> changed;
    if (!rebuild && changes.subtrees.empty() && changes.endpoints.empty() && changes.parents.empty()) return changed;

    struct ClearScratchOnExit {
        BoundaryRouteRefreshScratch& scratch;
        ~ClearScratchOnExit() { scratch.Clear(); }
    } clear_on_exit{scratch};

    using Node = BoundaryTree::Node;
    const auto num_groups = store_.Groups().size();
    const auto page = store_.PrefixGranularity();
    const auto* host = store_.HostPool();
    auto& blocks_per_page = scratch.blocks_per_page;
    auto& sink_limits = scratch.sink_limits;
    blocks_per_page.assign(num_groups, 0);
    sink_limits.assign(num_groups, 0);
    constexpr auto kMax = std::numeric_limits<std::int32_t>::max();
    for (const auto group : store_.MatchOrder()) {
        const auto id = static_cast<std::int32_t>(group);
        blocks_per_page[group] = store_.BlocksPerBoundary(id);
        if (!store_.GroupIsState(group)) sink_limits[group] = store_.SinkBlocksBelow(id, {kMax, kMax}).past_end;
    }

    const auto residency = [&](std::size_t group, const ContentHash& hash, std::int32_t offset) {
        const auto& index = store_.Groups()[group].Index();
        const CacheKey key{.group_id = static_cast<std::uint32_t>(group), .content_hash = hash, .page_offset = offset};
        return static_cast<std::uint8_t>(
            (index.Contains(store_.DevicePool(), key) ? TierBit(BoundaryTree::kDevice) : 0) |
            (host && index.Contains(*host, key) ? TierBit(BoundaryTree::kHost) : 0) |
            (disk_enabled && index.Contains(*disk, key) ? TierBit(BoundaryTree::kDisk) : 0));
    };
    struct HistoryRefreshOutcome {
        bool summary_changed{true};
        std::int64_t swa_dirty_until_tokens{0};
    };
    const auto refresh_history = [&](Node& node) -> HistoryRefreshOutcome {
        auto& routes = node.routes;
        const bool had_summary = !rebuild && routes.groups.size() == num_groups &&
                                 routes.boundary_tokens == node.boundary_tokens && routes.full_chain;
        const bool tail = node.tail_tokens > 0;
        const auto full_pages = node.boundary_tokens / page;
        const auto* parent = node.parent;
        routes.boundary_tokens = node.boundary_tokens;
        routes.full_chain =
            !tail &&
            (parent ? parent->routes.full_chain && parent->boundary_tokens / page == full_pages - 1 : full_pages == 1);
        routes.history_on_host_or_disk = true;
        routes.groups.resize(num_groups);
        HistoryRefreshOutcome outcome{.summary_changed = !had_summary || !routes.full_chain,
                                      .swa_dirty_until_tokens = 0};
        for (const auto group : store_.MatchOrder()) {
            if (store_.GroupIsState(group)) continue;
            auto& summary = routes.groups[group];
            const auto per_page = blocks_per_page[group];
            const auto required =
                tail ? store_.TailBlocksFor(static_cast<std::int32_t>(group), node.tail_tokens) : per_page;
            const bool prefix_closed = store_.Groups()[group].Matcher().IsPrefixClosed();
            const bool had_local = had_summary && summary.local_mask.size() == static_cast<std::size_t>(per_page);
            const auto prev_dev_prefix = summary.dev_prefix;
            const auto prev_last_missing = summary.last_missing;
            const auto prev_sink_host = summary.sink_last_missing_host;
            const auto prev_sink_disk = summary.sink_last_missing_disk;
            bool swa_local_changed = !had_local && !prefix_closed;
            summary.local_mask.resize(per_page);
            summary.dev_prefix = 0;
            summary.last_missing.fill(-1);
            summary.sink_last_missing_host = -1;
            summary.sink_last_missing_disk = -1;
            if (routes.full_chain && parent) {
                const auto& prefix = parent->routes.groups[group];
                summary.dev_prefix = prefix.dev_prefix;
                summary.last_missing = prefix.last_missing;
                summary.sink_last_missing_host = prefix.sink_last_missing_host;
                summary.sink_last_missing_disk = prefix.sink_last_missing_disk;
            }
            for (std::int32_t offset = 0; offset < per_page; ++offset) {
                const auto mask = residency(group, node.hash, offset);
                if (had_local && !prefix_closed && CoverageBits(summary.local_mask[offset]) != CoverageBits(mask)) {
                    swa_local_changed = true;
                }
                summary.local_mask[offset] = mask;
                if (prefix_closed && offset < required) {
                    routes.history_on_host_or_disk &= CoversTier(mask, BoundaryTree::kDisk);
                }
                if (!routes.full_chain) continue;
                // This block lies below boundary_tokens, with at least one token per block.
                const auto block = (full_pages - 1) * per_page + offset;
                if (summary.dev_prefix == block && CoversTier(mask, BoundaryTree::kDevice)) ++summary.dev_prefix;
                for (const auto tier : BoundaryTree::kTiers) {
                    if (!CoversTier(mask, tier)) summary.last_missing[tier] = block;
                }
                if (block < sink_limits[group]) {
                    if (!CoversTier(mask, BoundaryTree::kHost)) summary.sink_last_missing_host = block;
                    if (!CoversTier(mask, BoundaryTree::kDisk)) summary.sink_last_missing_disk = block;
                }
            }
            if (!had_local || summary.dev_prefix != prev_dev_prefix || summary.last_missing != prev_last_missing ||
                summary.sink_last_missing_host != prev_sink_host || summary.sink_last_missing_disk != prev_sink_disk) {
                outcome.summary_changed = true;
            }
            if (swa_local_changed) {
                const auto lookback = std::max<std::int64_t>(
                    0, static_cast<std::int64_t>(store_.Groups()[group].Spec().sliding_window) - 1);
                outcome.swa_dirty_until_tokens = std::max(outcome.swa_dirty_until_tokens,
                                                          static_cast<std::int64_t>(node.boundary_tokens) + lookback);
            }
        }
        return outcome;
    };
    const auto refresh_endpoint = [&](Node& node) {
        auto& routes = node.routes;
        const bool tail = node.tail_tokens > 0;
        const auto full_pages = node.boundary_tokens / page;
        const auto* parent = node.parent;
        const auto* full = tail ? parent : &node;
        const bool valid =
            node.boundary_tokens > 0 &&
            (full ? full->routes.full_chain && full->boundary_tokens / page == full_pages : full_pages == 0);
        std::array<bool, kNumCacheTiers> state_covered{true, true, true};
        for (const auto group : store_.MatchOrder()) {
            if (!store_.GroupIsState(group)) continue;
            const auto& spec = store_.Groups()[group].Spec();
            const auto mask = residency(group, node.hash, 0);
            const bool aligned = node.boundary_tokens % spec.checkpoint_granularity == 0;
            const bool in_ram = (mask & (TierBit(BoundaryTree::kDevice) | TierBit(BoundaryTree::kHost))) != 0;
            state_covered[BoundaryTree::kHost] &= aligned && in_ram;
            state_covered[BoundaryTree::kDisk] &= aligned && (in_ram || CoversTier(mask, BoundaryTree::kDisk));
        }
        const auto recoverable = [&](std::size_t lower_tier) {
            if (!valid || !state_covered[lower_tier]) return false;
            return ResolveRecoveryRanges(
                       store_, node.boundary_tokens, /*allow_host=*/true, /*include_state=*/false,
                       [&](std::size_t group, std::int32_t first, std::int32_t end, CacheTier tier) {
                           if (first >= end) return end;
                           const auto per_page = blocks_per_page[group];
                           const auto full_blocks = full_pages * per_page;
                           const auto full_end = std::min(end, full_blocks);
                           const auto medium = tier == CacheTier::kDevice ? BoundaryTree::kDevice : lower_tier;
                           if (first < full_end) {
                               const auto& summary = full->routes.groups[group];
                               if (medium == BoundaryTree::kDevice && first == 0) {
                                   const auto missing = std::min(full_end, summary.dev_prefix);
                                   if (missing < full_end) return missing;
                               } else if (medium != BoundaryTree::kDevice && full_end == full_blocks) {
                                   if (summary.last_missing[medium] >= first) return first;
                               } else if (medium != BoundaryTree::kDevice && full_end <= sink_limits[group]) {
                                   const auto missing = medium == BoundaryTree::kHost ? summary.sink_last_missing_host
                                                                                      : summary.sink_last_missing_disk;
                                   // A sink truncated by the window is followed by the adjacent
                                   // window range, which needs the same lower-tier coverage.
                                   if (missing >= first) return first;
                               } else if (summary.dev_prefix < full_end || medium != BoundaryTree::kDevice) {
                                   if (summary.last_missing[medium] >= first) {
                                       // The Device split needs the earliest gap within the SWA window.
                                       auto missing = full_end;
                                       auto page_end = full_blocks;
                                       for (auto* current = full; page_end > first; current = current->parent) {
                                           if constexpr (TrackStats) ++stats->ancestor_steps;
                                           const auto page_first = page_end - per_page;
                                           const auto& local = current->routes.groups[group].local_mask;
                                           for (auto block = std::max(first, page_first);
                                                block < std::min(full_end, page_end); ++block) {
                                               if (!CoversTier(local[block - page_first], medium)) {
                                                   missing = block;
                                                   break;
                                               }
                                           }
                                           page_end = page_first;
                                       }
                                       if (missing < full_end) return missing;
                                   }
                               }
                           }
                           for (auto block = std::max(first, full_blocks); block < end; ++block) {
                               if (!CoversTier(routes.groups[group].local_mask[block - full_blocks], medium))
                                   return block;
                           }
                           return end;
                       })
                .has_value();
        };
        routes.endpoint_ram = recoverable(BoundaryTree::kHost);
        routes.endpoint_disk = disk_enabled && (routes.endpoint_ram || recoverable(BoundaryTree::kDisk));
    };
    const auto refresh_route = [](Node& node) {
        auto& routes = node.routes;
        const bool ram = routes.endpoint_ram || routes.ram_children > 0;
        const bool disk = routes.endpoint_disk || routes.disk_children > 0;
        if (ram == routes.ram_route && disk == routes.disk_route) return false;
        if (node.parent) node.parent->routes.ChangeChildRoutes(routes.ram_route, routes.disk_route, ram, disk);
        routes.ram_route = ram;
        routes.disk_route = disk;
        return true;
    };

    auto& missing = scratch.missing;
    const auto find_changed = [&](const ContentHash& hash) {
        auto* node = tree.Find(hash);
        if (!node && missing.insert(hash).second) changed.push_back(hash);
        return node;
    };
    auto& roots = scratch.roots;
    auto& climbed = scratch.climbed;
    for (const auto& hash : changes.subtrees) {
        if (auto* node = find_changed(hash); node && !rebuild) {
            if (!climbed.insert(node).second) continue;
            bool covered = false;
            while (node->parent && node->parent->routes.groups.empty()) {
                if constexpr (TrackStats) ++stats->ancestor_steps;
                node = node->parent;
                if (!climbed.insert(node).second) {
                    covered = true;
                    break;
                }
            }
            if (!covered) roots.push_back(node);
        }
    }
    auto& endpoints = scratch.endpoints;
    for (const auto& hash : changes.endpoints) {
        if (auto* node = find_changed(hash); node && !rebuild) endpoints.push_back(node);
    }
    if (rebuild) {
        for (auto* root = tree.FirstRoot(); root; root = root->next_sibling) roots.push_back(root);
    } else {
        std::ranges::sort(roots, {}, &Node::boundary_tokens);
    }
    auto& visited_subtree = scratch.visited_subtree;
    auto& dirty_parents = scratch.dirty_parents;
    auto& stack = scratch.stack;
    for (auto* root : roots) {
        if (visited_subtree.contains(root)) continue;
        stack.push_back({root, 0, false});
        while (!stack.empty()) {
            const auto [node, dirty_local_until_tokens, leaving] = stack.back();
            stack.pop_back();
            if (leaving) {
                if (refresh_route(*node) && node == root && node->parent) dirty_parents.push_back(node->parent);
                continue;
            }
            if (!rebuild) visited_subtree.insert(node);
            if constexpr (TrackStats) ++stats->visited_nodes;
            const auto history = refresh_history(*node);
            refresh_endpoint(*node);
            changed.push_back(node->hash);
            stack.push_back({node, 0, true});
            const auto next_dirty_until = std::max(dirty_local_until_tokens, history.swa_dirty_until_tokens);
            // Every attached child boundary extends this node by at least one token,
            // so skip walking the child list when neither the inherited summary nor
            // any sliding-window lookback reaches beyond this node.
            if (rebuild || history.summary_changed ||
                next_dirty_until > static_cast<std::int64_t>(node->boundary_tokens) + 1) {
                for (auto* child = node->first_child; child; child = child->next_sibling) {
                    if constexpr (TrackStats) ++stats->examined_child_links;
                    if (rebuild || history.summary_changed ||
                        static_cast<std::int64_t>(child->boundary_tokens) < next_dirty_until) {
                        stack.push_back({child, next_dirty_until, false});
                    }
                }
            }
        }
    }
    for (auto* node : endpoints) {
        if (visited_subtree.contains(node)) continue;
        if constexpr (TrackStats) ++stats->visited_nodes;
        refresh_endpoint(*node);
        if (refresh_route(*node) && node->parent) dirty_parents.push_back(node->parent);
        changed.push_back(node->hash);
    }
    for (const auto& hash : changes.parents) {
        if (auto* node = tree.Find(hash); node && !rebuild) dirty_parents.push_back(node);
    }
    // A parent only affects its own parent when its aggregate route changes.
    while (!dirty_parents.empty()) {
        auto* node = dirty_parents.back();
        dirty_parents.pop_back();
        if constexpr (TrackStats) {
            ++stats->visited_nodes;
            ++stats->ancestor_steps;
        }
        if (!refresh_route(*node)) continue;
        changed.push_back(node->hash);
        if (node->parent) dirty_parents.push_back(node->parent);
    }
    return changed;
}

#ifdef TOKENSPEED_SCHEDULER_TESTING
template std::vector<ContentHash> CacheCoordinator::refreshBoundaryRoutesImpl<true>(bool, BoundaryRouteRefreshStats*);
#endif

bool CacheCoordinator::HoldsStateCheckpoint(const ContentHash& content_hash) const {
    // A probe takes each State group's checkpoint from whichever tier holds
    // it (PrefixProber::ProbeHostSuffix), so every State group must hold one on either.
    bool any_state_group = false;
    for (std::size_t i = 0; i < store_.Groups().size(); ++i) {
        if (!GroupIsState(i)) {
            continue;
        }
        const CacheKey key{.group_id = store_.Groups()[i].Id(), .content_hash = content_hash, .page_offset = 0};
        const PrefixCacheIndex& index = store_.Groups()[i].Index();
        if (!index.Contains(store_.DevicePool(), key) &&
            (store_.HostPool() == nullptr || !index.Contains(*store_.HostPool(), key))) {
            return false;
        }
        any_state_group = true;
    }
    return any_state_group;
}

template <CacheTier Tier>
CoordinatorMatch CacheCoordinator::acquireTierWithKeys(std::span<const std::vector<CacheKey>> group_keys,
                                                       std::int32_t floor_tokens, PrefixProbe::Tier&& probe,
                                                       std::uint64_t access_epoch) {
    CoordinatorMatch out;
    out.num_common_tokens = probe.num_common_tokens;
    out.per_group.resize(store_.Groups().size());
    bool seen_state_group = false;
    for (std::size_t i = 0; i < store_.Groups().size(); ++i) {
        if (store_.GroupIsReplayable(static_cast<std::int32_t>(i))) {
            // Never matched, so it has no keys (PrefixProber::PreparePrefixKeys) and nothing
            // to acquire: its match stays empty.
            _assert(probe.per_group[i].hits.empty() && (!probe.tail || probe.tail->group_keys[i].empty()),
                    "a replayable group holds no prefix hit");
            continue;
        }
        const BlockPool& pool = Tier == CacheTier::kDevice ? store_.PrimaryPool(i) : store_.TierPool<Tier>();
        // A State group's hits count from page 0 (PrefixProbe::Tier).
        const std::int32_t begin_block = GroupIsState(i) ? 0 : floor_tokens / store_.Geometry()[i].BlockGranularity();
        const BlockPool* refresh = (Tier == CacheTier::kDevice && !store_.IsHostPrimary(i) && store_.HasHostL2Tier())
                                       ? store_.HostPool()
                                       : nullptr;
        // A continuing decode has no prefix to acquire. A partial tail can
        // still have its own matches even when the full-page range is empty.
        if (!probe.per_group[i].hits.empty()) {
            out.per_group[i] = store_.Groups()[i].Index().AcquireMatchedAndTouch(
                pool, group_keys[i], begin_block, probe.per_group[i], access_epoch, SessionForAccess(access_epoch),
                refresh);
            if constexpr (Tier == CacheTier::kDevice) {
                if (!store_.IsHostPrimary(i)) {
                    recordDeviceHits(std::span{group_keys[i]}.subspan(begin_block), out.per_group[i].blocks);
                }
            }
        }
        if (probe.tail && !probe.tail->group_keys[i].empty()) {
            // The tail's blocks follow the full pages in the same table.
            PrefixMatch tail_match = store_.Groups()[i].Index().AcquireMatchedAndTouch(
                pool, probe.tail->group_keys[i], /*begin_block=*/0, probe.tail->per_group[i], access_epoch,
                SessionForAccess(access_epoch), refresh);
            if constexpr (Tier == CacheTier::kDevice) {
                if (!store_.IsHostPrimary(i)) {
                    recordDeviceHits(probe.tail->group_keys[i], tail_match.blocks);
                }
            }
            out.per_group[i].blocks.insert(out.per_group[i].blocks.end(),
                                           std::make_move_iterator(tail_match.blocks.begin()),
                                           std::make_move_iterator(tail_match.blocks.end()));
        }
        if (GroupIsState(i)) {
            const bool first_state_group = !seen_state_group;
            seen_state_group = true;
            for (const CacheBlockRef& block : out.per_group[i].blocks) {
                if (const std::optional<CacheKey> key = store_.Groups()[i].Index().KeyOf(pool, block)) {
                    if (BoundaryTree::Node* node = store_.Boundaries().Find(key->content_hash)) {
                        if (first_state_group) {
                            out.resumed_checkpoint_last_use = node->latest_state_access_epoch;
                        }
                        node->latest_state_access_epoch = std::max(node->latest_state_access_epoch, access_epoch);
                    }
                }
            }
        }
    }
    return out;
}

void CacheCoordinator::recordDeviceHits(std::span<const CacheKey> keys, std::span<const CacheBlockRef> blocks) {
    if (!collects_device_hits_) {
        return;
    }
    for (std::size_t j = 0; j < blocks.size(); ++j) {
        if (blocks[j]) {
            device_hits_.push_back(keys[j]);
        }
    }
}

CacheCoordinator::AcquiredPrefix CacheCoordinator::acquirePrefix(PrefixProbe&& probe, std::uint64_t access_epoch) {
    ProfileSpan profile_span{"CacheCoordinator::acquirePrefix"};
    AcquiredPrefix out;
    // The Host floor is the Device's full-page coverage: the Host's KV pages
    // start there (a Device KV tail means the Host holds none, only State
    // checkpoints at the tail).
    const std::int32_t device_full_tokens = probe.device.full_page_tokens;
    // A hit keeps its tail young under the per-prior cap.
    for (const PrefixProbe::Tier* tier : {&probe.device, &probe.host}) {
        if (tier->tail && tier->tail->tail_tokens > 0) {
            store_.Boundaries().TouchTail(tier->tail->hash);
        }
    }
    out.device = acquireTierWithKeys<CacheTier::kDevice>(*probe.group_keys, /*floor_tokens=*/0, std::move(probe.device),
                                                         access_epoch);
    // The storage tier is never acquired: an admission loads Host entries
    // only; asynchronous storage publishes Host entries before admission.
    if (store_.HostPool() != nullptr && !probe.host.per_group.empty()) {
        out.host = acquireTierWithKeys<CacheTier::kHost>(*probe.group_keys, device_full_tokens, std::move(probe.host),
                                                         access_epoch);
    }
    if (const std::uint64_t last_use = out.device.resumed_checkpoint_last_use != 0
                                           ? out.device.resumed_checkpoint_last_use
                                           : out.host.resumed_checkpoint_last_use;
        last_use != 0) {
        history_.RecordResumeGap(last_use);
    }
    if (probe.state_at_prompt_end) {
        out.state_at_prompt_end.resize(store_.Groups().size());
        for (std::size_t i = 0; i < store_.Groups().size(); ++i) {
            if (probe.state_at_prompt_end->group_keys[i].empty()) {
                continue;
            }
            PrefixMatch match =
                store_.Groups()[i].Index().AcquireMatched(store_.DevicePool(), probe.state_at_prompt_end->group_keys[i],
                                                          /*begin_block=*/0, probe.state_at_prompt_end->per_group[i],
                                                          access_epoch, SessionForAccess(access_epoch));
            if (store_.HostPool() != nullptr) {
                store_.Groups()[i].Index().TouchExisting(*store_.HostPool(), probe.state_at_prompt_end->group_keys[i],
                                                         match.blocks, access_epoch, SessionForAccess(access_epoch));
            }
            out.state_at_prompt_end[i] = std::move(match.blocks.front());
            if (BoundaryTree::Node* node = store_.Boundaries().Find(probe.state_at_prompt_end->hash)) {
                node->latest_state_access_epoch = std::max(node->latest_state_access_epoch, access_epoch);
            }
        }
    }
    return out;
}

CoordinatorMatch CacheCoordinator::PinHostPrefix(PrefixProbe&& probe) {
    _assert(host_.HasPool(), "PinHostPrefix requires a host pool");
    _assert(probe.device.num_common_tokens == 0, "a Host-only coordinator's probe hits no Device entry");
    const std::uint64_t access_epoch = history_.IssueAccessEpoch();
    AcquiredPrefix acquired = acquirePrefix(std::move(probe), access_epoch);
    history_.RecordAdmission(access_epoch);
    return std::move(acquired.host);
}

CacheCoordinator::PrefixExport CacheCoordinator::ExportPrefix(PrefixProbe&& probe) {
    PrefixExport out{.num_tokens = std::max(probe.device.num_common_tokens, probe.host.num_common_tokens)};
    if (out.num_tokens == 0) {
        return out;
    }
    // Claim every Device hit populated by the probe, including a Device-resident
    // State checkpoint or tail paired with a Host KV suffix (split_tokens == 0);
    // the Host suffix's hits follow them in the table.
    const bool device_claims = !probe.device.per_group.empty();
    AcquiredPrefix acquired = acquirePrefix(std::move(probe), history_.IssueAccessEpoch());
    const auto exported = [&](std::size_t i, std::int32_t slot, CacheTier tier, CacheBlockRef block) {
        const BlockPool* pool = tier == CacheTier::kDevice ? &store_.DevicePool() : store_.HostPool();
        FatalCheck(pool != nullptr, "an exported Host block has no Host pool");
        const std::optional<CacheKey> key = store_.Groups()[i].Index().KeyOf(*pool, block);
        FatalCheck(key.has_value(), "an exported block has no entry");
        return ExportedBlock{.key = *key, .slot = slot, .tier = tier, .block = std::move(block)};
    };
    for (std::size_t i = 0; i < store_.Groups().size(); ++i) {
        std::vector<CacheBlockRef> device_blocks;
        if (device_claims && !acquired.device.per_group.empty()) {
            device_blocks = std::move(acquired.device.per_group[i].blocks);
        }
        std::vector<CacheBlockRef> host_blocks;
        if (!acquired.host.per_group.empty()) {
            host_blocks = std::move(acquired.host.per_group[i].blocks);
        }
        if (GroupIsState(i)) {
            // One checkpoint, the Device's first.
            for (auto [blocks, tier] :
                 {std::pair{&device_blocks, CacheTier::kDevice}, std::pair{&host_blocks, CacheTier::kHost}}) {
                const auto it =
                    std::ranges::find_if(*blocks, [](const CacheBlockRef& block) { return static_cast<bool>(block); });
                if (it != blocks->end()) {
                    out.blocks.push_back(exported(i, kPeerStateSlot, tier, std::move(*it)));
                    break;
                }
            }
            continue;
        }
        const auto export_tier = [&](std::vector<CacheBlockRef>& blocks, CacheTier tier, std::int32_t first_slot) {
            for (std::size_t j = 0; j < blocks.size(); ++j) {
                if (blocks[j]) {
                    out.blocks.push_back(
                        exported(i, first_slot + static_cast<std::int32_t>(j), tier, std::move(blocks[j])));
                }
            }
        };
        export_tier(device_blocks, store_.PrimaryTier(i), 0);
        export_tier(host_blocks, CacheTier::kHost, static_cast<std::int32_t>(device_blocks.size()));
    }
    return out;
}

CacheCoordinator::PrefixExport CacheCoordinator::ExportListing(const PrefixProber::PrefixListing& listing) {
    PrefixExport out{.num_tokens = listing.num_tokens};
    if (out.num_tokens == 0) {
        return out;
    }
    const auto access_epoch = history_.IssueAccessEpoch();
    for (const PrefixProber::ListedPage& page : listing.pages) {
        const BlockPool* pool = page.tier == CacheTier::kDevice ? &store_.DevicePool()
                                : page.tier == CacheTier::kHost ? store_.HostPool()
                                                                : store_.DiskPool();
        FatalCheck(pool != nullptr, "a listed page's tier has a pool");
        PrefixCacheIndex& index = store_.Groups()[page.key.group_id].Index();
        CacheBlockRef block = index.Find(*pool, page.key);
        FatalCheck(static_cast<bool>(block), "a listed page is still indexed when it is exported");
        index.RecordUseExisting(*pool, page.key);
        index.TouchExisting(*pool, std::span{&page.key, 1}, std::span{&block, 1}, access_epoch,
                            SessionForAccess(access_epoch));
        out.blocks.push_back(
            ExportedBlock{.key = page.key, .slot = page.slot, .tier = page.tier, .block = std::move(block)});
    }
    return out;
}

// A full-pool census, and deliberately so: whether a parent is reclaimable
// depends on whether a request still owns one of its children, and a reference
// being dropped is not an event the pool or the index can observe. This is an
// observability call, not part of admission or placement; those answer their
// capacity questions from the pool's own counters.
std::int32_t CacheCoordinator::NumAvailableLcmBlocks() const {
    std::int32_t available = 0;
    // Ids 1..NumLcmBlocks, counted so that INT32_MAX ends the loop.
    for (std::int32_t i = 0; i < store_.DevicePool().NumLcmBlocks(); ++i) {
        const std::int32_t parent_id = i + 1;
        const std::optional<std::uint32_t> group_id = store_.DevicePool().BoundGroup(parent_id);
        if (!group_id || store_.Groups()[*group_id].Index().ParentIsFullyEvictable(
                             store_.DevicePool(), parent_id, store_.DevicePool().Packing(*group_id))) {
            ++available;
        }
    }
    return available;
}

bool CacheCoordinator::HasDeviceReclaimableParentsAbove(std::int64_t threshold) const {
    const BlockPool& pool = store_.DevicePool();
    std::int64_t reclaimable = pool.NumEmptyLcmBlocks();
    if (reclaimable > threshold) {
        return true;
    }
    const std::int32_t total = pool.NumLcmBlocks();
    const ActiveParents& active = store_.ActiveParentGauge();
    // Every active parent has at least one block pinned by a live table and
    // can never be empty or fully evictable.
    if (static_cast<std::int64_t>(total) - active.Count() <= threshold) {
        return false;
    }
    for (std::int32_t i = 0; i < total; ++i) {
        const std::int32_t parent_id = i + 1;
        if (active.IsActive(parent_id)) {
            continue;
        }
        const std::optional<std::uint32_t> group_id = pool.BoundGroup(parent_id);
        if (!group_id) {
            continue;  // already counted in NumEmptyLcmBlocks()
        }
        if (store_.Groups()[*group_id].Index().ParentIsFullyEvictable(pool, parent_id, pool.Packing(*group_id))) {
            if (++reclaimable > threshold) {
                return true;
            }
        }
        if (reclaimable + (total - 1 - i) <= threshold) {
            return false;
        }
    }
    return false;
}

std::int32_t CacheCoordinator::NumAvailableHostLcmBlocks() const {
    const BlockPool* pool = store_.HostPool();
    if (pool == nullptr) {
        return 0;
    }
    std::int32_t available = 0;
    for (std::int32_t i = 0; i < pool->NumLcmBlocks(); ++i) {
        const std::int32_t parent_id = i + 1;
        const std::optional<std::uint32_t> group_id = pool->BoundGroup(parent_id);
        if (!group_id ||
            store_.Groups()[*group_id].Index().ParentIsFullyEvictable(*pool, parent_id, pool->Packing(*group_id))) {
            ++available;
        }
    }
    return std::max<std::int32_t>(0, available - pool->RetractionParentReserve());
}

std::int32_t CacheCoordinator::CountActiveLcmBlocks(std::span<const std::span<const BlockTable>> request_tables) const {
    const BlockPool& pool = store_.DevicePool();
    // Parent ids are dense in [1, NumLcmBlocks], so byte flags dedupe shared
    // prefixes without hashing every block reference of every live request.
    std::vector<std::uint8_t> seen(static_cast<std::size_t>(pool.NumLcmBlocks()) + 1, 0);
    std::int32_t active = 0;
    for (std::span<const BlockTable> tables : request_tables) {
        _assert(tables.empty() || tables.size() == store_.Groups().size(), "tables/groups size mismatch");
        for (std::size_t i = 0; i < tables.size(); ++i) {
            if (store_.IsHostPrimary(i)) {
                continue;
            }
            const BlockTable& table = tables[i];
            const std::int32_t released = store_.Groups()[i].Allocator().LeadingReleasedBlocks(table);
            for (const CacheBlockRef& block_ref : table.Blocks().subspan(static_cast<std::size_t>(released))) {
                if (!block_ref) {
                    continue;
                }
                const std::int32_t parent_id = block_ref->Location().lcm_block_id;
                std::uint8_t& parent_seen = seen[static_cast<std::size_t>(parent_id)];
                if (!parent_seen) {
                    parent_seen = 1;
                    ++active;
                }
            }
        }
    }
    return active;
}

#ifndef NDEBUG
std::int32_t CacheCoordinator::CountActiveHostLcmBlocks(std::span<const std::span<const BlockTable>> request_tables,
                                                        std::span<const RetractionImage* const> images) const {
    const BlockPool* pool = store_.HostPool();
    if (pool == nullptr) {
        return 0;
    }
    std::vector<std::uint8_t> seen(static_cast<std::size_t>(pool->NumLcmBlocks()) + 1, 0);
    std::int32_t active = 0;
    const auto count = [&](const CacheBlockRef& block) {
        const std::int32_t parent_id = block->Location().lcm_block_id;
        std::uint8_t& parent_seen = seen[static_cast<std::size_t>(parent_id)];
        if (!parent_seen) {
            parent_seen = 1;
            ++active;
        }
    };
    for (std::span<const BlockTable> tables : request_tables) {
        _assert(tables.empty() || tables.size() == store_.Groups().size(), "tables/groups size mismatch");
        for (std::size_t i = 0; i < tables.size(); ++i) {
            if (!store_.IsHostPrimary(i)) {
                continue;
            }
            const BlockTable& table = tables[i];
            const std::int32_t released = store_.Groups()[i].Allocator().LeadingReleasedBlocks(table);
            for (const CacheBlockRef& block_ref : table.Blocks().subspan(static_cast<std::size_t>(released))) {
                if (block_ref) {
                    count(block_ref);
                }
            }
        }
    }
    for (const RetractionImage* image : images) {
        _assert(image->tables.size() == store_.Groups().size(), "image/groups size mismatch");
        for (std::size_t i = 0; i < image->tables.size(); ++i) {
            if (!store_.IsHostPrimary(i)) {
                continue;
            }
            for (const ImageSlot& slot : image->tables[i].slots) {
                if (slot.block) {
                    count(slot.block);
                }
            }
        }
    }
    return active;
}
#endif

std::int32_t CacheCoordinator::GroupAvailablePages(std::int32_t group_index) const {
    _assert(group_index >= 0 && static_cast<std::size_t>(group_index) < store_.Groups().size(),
            "cache group index out of range");
    const auto idx = static_cast<std::size_t>(group_index);
    return store_.PrimaryPool(idx).NumAvailableSlots(static_cast<std::uint32_t>(group_index));
}

CacheCoordinator::ReleasableCapacity CacheCoordinator::EstimateReleasableCapacity(
    std::span<const BlockTable> tables) const {
    _assert(tables.size() == store_.Groups().size(), "release estimate requires one table per cache group");

    struct ReleasedRefs {
        const CacheBlockRef* block_ref{};
        std::uint32_t count{0};
    };
    std::vector<std::unordered_map<CacheBlockLocation, ReleasedRefs, CacheBlockLocationHash>> released_by_group(
        store_.Groups().size());
    std::unordered_set<std::int32_t> referenced_device_parents;
    std::unordered_set<std::int32_t> referenced_host_parents;
    for (std::size_t group_id = 0; group_id < tables.size(); ++group_id) {
        auto& target_parents = store_.IsHostPrimary(group_id) ? referenced_host_parents : referenced_device_parents;
        for (const CacheBlockRef& block_ref : tables[group_id].Blocks()) {
            if (!block_ref) {
                continue;
            }
            const CacheBlockLocation location = block_ref->Location();
            ReleasedRefs& refs = released_by_group[group_id][location];
            refs.block_ref = &block_ref;
            ++refs.count;
            target_parents.insert(location.lcm_block_id);
        }
    }

    const auto count_reclaimable_parents = [&](const BlockPool& pool,
                                               const std::unordered_set<std::int32_t>& referenced_parents) {
        std::int32_t reclaimable = 0;
        for (std::int32_t parent_id : referenced_parents) {
            const std::optional<std::uint32_t> group_id = pool.BoundGroup(parent_id);
            _assert(group_id.has_value(), "request table references an unbound LCM block");
            const PrefixCacheIndex& index = store_.Groups()[*group_id].Index();
            bool parent_becomes_reclaimable = true;
            for (CacheBlockLocation location : pool.OccupiedLocations(parent_id)) {
                const auto released = released_by_group[*group_id].find(location);
                if (released == released_by_group[*group_id].end()) {
                    parent_becomes_reclaimable = false;
                    break;
                }
                const std::uint32_t owners = released->second.block_ref->use_count();
                _assert(owners >= released->second.count, "request-owned reference count exceeds total owners");
                const std::uint32_t retained_owners = owners - released->second.count;
                const std::uint32_t allowed_owners = index.Contains(pool, location) ? 1U : 0U;
                if (retained_owners != allowed_owners) {
                    parent_becomes_reclaimable = false;
                    break;
                }
            }
            if (parent_becomes_reclaimable) {
                ++reclaimable;
            }
        }
        return reclaimable;
    };

    ReleasableCapacity capacity;
    capacity.device_lcm_blocks = count_reclaimable_parents(store_.DevicePool(), referenced_device_parents);
    if (store_.HostPool() != nullptr && !referenced_host_parents.empty()) {
        capacity.host_lcm_blocks = count_reclaimable_parents(*store_.HostPool(), referenced_host_parents);
    }
    return capacity;
}

bool CacheCoordinator::ReleasesHostBlock(const RetractionImage& image) const {
    const BlockPool* pool = store_.HostPool();
    if (pool == nullptr) {
        return false;
    }
    _assert(image.tables.size() == store_.Groups().size(), "release estimate requires one image table per cache group");
    for (std::size_t group_id = 0; group_id < image.tables.size(); ++group_id) {
        if (!store_.IsHostPrimary(group_id)) {
            continue;
        }
        const auto& index = store_.Groups()[group_id].Index();
        const auto& slots = image.tables[group_id].slots;
        // The newest page is usually private. Only count repeated references
        // for shared blocks, where one image may own several slots.
        std::unordered_map<CacheBlockLocation, std::uint32_t, CacheBlockLocationHash> seen;
        for (auto it = slots.rbegin(); it != slots.rend(); ++it) {
            if (!it->block) {
                continue;
            }
            const auto location = it->block->Location();
            const std::uint32_t owners = it->block.use_count();
            const std::uint32_t cached = index.Contains(*pool, location) ? 1U : 0U;
            _assert(owners > cached, "retained Host block must have an image owner");
            if (owners == cached + 1) {
                return true;
            }
            if (++seen[location] == owners - cached) {
                return true;
            }
        }
    }
    return false;
}

void CacheCoordinator::CacheFullBlocks(std::span<BlockTable> tables, std::span<const std::string> content_hashes,
                                       std::uint64_t access_epoch, std::int32_t first_prefix_page,
                                       CacheBoundaryKind boundary_kind) {
    _assert(tables.size() == store_.Groups().size(), "tables/groups size mismatch");
    if (content_hashes.empty()) {
        return;  // hot decode rounds usually fill no page
    }
    for (std::size_t i = 0; i < store_.Groups().size(); ++i) {
        if (GroupIsState(i)) {
            continue;  // a state checkpoint is published by its natural point, never by slot
        }
        std::vector<CacheKey> keys = store_.KeysForGroup(content_hashes, store_.Groups()[i].Id());
        const std::int32_t blocks_per_boundary = store_.BlocksPerBoundary(static_cast<std::int32_t>(i));
        if (store_.IsHostPrimary(i)) {
            cacheFullBlocksForGroup<CacheTier::kHost>(i, tables[i], keys, first_prefix_page * blocks_per_boundary,
                                                      access_epoch, boundary_kind, /*stream_completed_to_host=*/false);
        } else {
            cacheFullBlocksForGroup<CacheTier::kDevice>(i, tables[i], keys, first_prefix_page * blocks_per_boundary,
                                                        access_epoch, boundary_kind,
                                                        /*stream_completed_to_host=*/false);
        }
    }
}

void CacheCoordinator::validateCopyInBlocks(const RequestProgress& progress,
                                            std::span<const std::vector<CacheBlockRef>> copy_in_blocks) const {
    const bool copies_in = progress.completed_pages && progress.completed_pages->tail &&
                           progress.completed_pages->owner_tail == OwnerTail::kCopiedIn;
    if (!copies_in) {
        _assert(copy_in_blocks.empty(), "only an owner copying in past its tail spends copy-in blocks");
        return;
    }
    _assert(copy_in_blocks.size() == store_.Groups().size(),
            "an owner copying in past its tail holds its copy-in blocks");
    for (std::size_t i = 0; i < store_.Groups().size(); ++i) {
        const CacheStore::BlockRange slots = store_.CopyInSlots(i, *progress.num_computed_tokens);
        _assert(copy_in_blocks[i].size() == static_cast<std::size_t>(slots.past_end - slots.first) &&
                    std::ranges::all_of(copy_in_blocks[i],
                                        [](const CacheBlockRef& block) { return static_cast<bool>(block); }),
                "the owner holds a copy-in block for every copy-in slot");
    }
}

std::optional<CacheKey> CacheCoordinator::inForwardCheckpointKey(std::size_t group_index,
                                                                 const CompletedPages& completed) const {
    if (!GroupIsState(group_index) || completed.state_checkpoint_pages <= 0 ||
        group_index >= completed.state_checkpoint_blocks.size() || !completed.state_checkpoint_blocks[group_index]) {
        return std::nullopt;
    }
    const auto page = static_cast<std::size_t>(completed.state_checkpoint_pages - 1);
    _assert(page < completed.prefix_hashes.size(), "an in-forward State checkpoint lies inside the hashed prefix");
    return CacheKey{.group_id = store_.Groups()[group_index].Id(),
                    .content_hash = ContentHash{completed.prefix_hashes[page]},
                    .page_offset = 0};
}

CacheCoordinator::PinnedStoreSources CacheCoordinator::PinCompletedBlocksForStore(std::span<const BlockTable> tables,
                                                                                  const RequestProgress& progress,
                                                                                  std::int32_t first_store_page) const {
    _assert(tables.size() == store_.Groups().size(), "tables/groups size mismatch");
    _assert(progress.completed_pages.has_value(), "completed sources require published pages");
    store_.ValidateProgress(progress);
    CompletedPages snapshot = *progress.completed_pages;
    _assert(first_store_page >= 0 && static_cast<std::size_t>(first_store_page) <= snapshot.prefix_hashes.size(),
            "first store page out of range for published prefix hashes");
    snapshot.first_new_prefix_page = std::min(snapshot.first_new_prefix_page, first_store_page);
    PinnedStoreSources sources;
    for (std::size_t i = 0; i < store_.Groups().size(); ++i) {
        if (store_.GroupIsReplayable(static_cast<std::int32_t>(i)) || store_.IsHostPrimary(i)) continue;
        const std::span<const CacheBlockRef> blocks = tables[i].Blocks();
        for (const CacheStore::PublishedRange& range : store_.CompletedBlockRanges(i, snapshot)) {
            _assert(range.first_cache_block >= 0, "published range starts at a negative block");
            const auto first = static_cast<std::size_t>(range.first_cache_block);
            for (std::size_t j = 0; j < range.keys.size(); ++j) {
                const std::size_t slot = first + j;
                if (slot < blocks.size() && blocks[slot]) {
                    sources.try_emplace(range.keys[j], blocks[slot]);
                }
            }
        }
        if (auto key = inForwardCheckpointKey(i, snapshot)) {
            sources.try_emplace(*key, snapshot.state_checkpoint_blocks[i]);
        }
    }
    return sources;
}

void CacheCoordinator::CacheCompletedBlocks(std::span<BlockTable> tables, const RequestProgress& progress,
                                            std::uint64_t access_epoch) {
    _assert(tables.size() == store_.Groups().size(), "tables/groups size mismatch");
    _assert(progress.completed_pages.has_value(), "publication requires completed pages");
    _assert(progress.completed_pages->owner_tail == OwnerTail::kFinal,
            "a publication outside an admission publishes a final frontier");
    store_.ValidateProgress(progress);
    const CompletedPages& completed = *progress.completed_pages;
    BoundaryTree::Hold publication = store_.Boundaries().LinkPublication(completed);
    for (std::size_t i = 0; i < store_.Groups().size(); ++i) {
        cacheDeviceCompletedBlocksForGroup(i, tables[i], completed, access_epoch);
    }
    // A model without a prefix-closed group may register nothing under the
    // deepest boundary linked (a chunk end of State groups alone): it leaves
    // now.
    publication.reset();
    recordCheckpoints(completed, access_epoch);
    recordPublishedTail(completed);
}

void CacheCoordinator::CacheWrittenHostBlocks(std::span<CacheBlockRef> blocks, std::span<const CacheKey> keys,
                                              std::span<const CompletedPages> checkpoints,
                                              std::span<const std::uint64_t> access_epochs) {
    _assert(blocks.size() == keys.size(), "a Host publication names a key for every block");
    _assert(checkpoints.size() == access_epochs.size(),
            "a Host publication names an access epoch for every checkpoint");
    // Held while the blocks register under the checkpoints' nodes.
    std::vector<BoundaryTree::Hold> publications;
    publications.reserve(checkpoints.size());
    for (const CompletedPages& completed : checkpoints) {
        publications.push_back(store_.Boundaries().LinkPublication(completed));
    }
    for (std::size_t i = 0; i < keys.size(); ++i) {
        host_.CacheHostBlock(blocks[i], keys[i], /*inherited_metadata=*/std::nullopt);
    }
    // A boundary nothing registered under leaves again.
    publications.clear();
    for (std::size_t i = 0; i < checkpoints.size(); ++i) {
        const CompletedPages& completed = checkpoints[i];
        recordCheckpoints(completed, access_epochs[i]);
        if (completed.tail) {
            host_.CacheHostTail(
                completed.prefix_hashes.empty() ? ContentHash{} : ContentHash{completed.prefix_hashes.back()},
                *completed.tail);
        }
    }
}

template <CacheTier Tier>
void CacheCoordinator::cacheFullBlocksForGroup(std::size_t group_index, BlockTable& table,
                                               std::span<const CacheKey> keys, std::int32_t first_cache_block,
                                               std::uint64_t access_epoch, CacheBoundaryKind boundary_kind,
                                               bool stream_completed_to_host) {
    if (store_.GroupIsReplayable(static_cast<std::int32_t>(group_index))) {
        return;  // regenerated by the model, never published
    }
    // The window re-resolves its page ids once the index replaced deduped
    // blocks in it.
    BlockTable::PublishWindow window =
        store_.Groups()[group_index].Allocator().BlocksToPublish(table, first_cache_block, keys.size());
    cacheBlocksForGroup<Tier>(group_index, window.Blocks(), keys, first_cache_block, access_epoch, boundary_kind,
                              stream_completed_to_host);
}

template <CacheTier Tier>
void CacheCoordinator::cacheBlocksForGroup(std::size_t group_index, std::span<CacheBlockRef> blocks,
                                           std::span<const CacheKey> keys, std::int32_t first_logical_block,
                                           std::uint64_t access_epoch, CacheBoundaryKind boundary_kind,
                                           bool stream_completed_to_host) {
    std::vector<std::pair<CacheKey, CacheBlockRef>> newly_cached;
    const SessionCacheOwner session = SessionForAccess(access_epoch);
    const bool automatically_streams_to_host =
        stream_device_cache_to_host_ &&
        (store_.Groups()[group_index].Spec().attn_kind == AttnKind::kSlidingWindow || stream_completed_to_host);
    // Each entry it registers holds the tree node of its hash, which a
    // publication linked before registering.
    store_.Groups()[group_index].Index().RegisterFullBlocks(
        store_.TierPool<Tier>(), blocks, keys, access_epoch, first_logical_block, boundary_kind,
        Tier == CacheTier::kDevice ? &newly_cached : nullptr, session);
    if constexpr (Tier == CacheTier::kHost) {
        return;
    }
    if (store_.HostPool() != nullptr) {
        store_.Groups()[group_index].Index().TouchExisting(*store_.HostPool(), keys, blocks, access_epoch, session);
    }
    for (auto& [key, block_ref] : newly_cached) {
        if (store_.MutationSink()) {
            store_.MutationSink()(key, CacheMutation::kStored);
        }
        if (!automatically_streams_to_host || (session && session->ended)) {
            continue;
        }
        host_.QueueStore(std::move(key));
    }
    if (GroupIsState(group_index)) {
        for (std::size_t j = 0; j < keys.size(); ++j) {
            if (blocks[j]) {
                BoundaryTree::Node* node = store_.Boundaries().Find(keys[j].content_hash);
                _assert(node != nullptr, "a published State checkpoint has a boundary");
                node->latest_state_access_epoch = std::max(node->latest_state_access_epoch, access_epoch);
            }
        }
    }
}

CacheBlockRef CacheCoordinator::AcquireDeviceCachedBlock(const CacheKey& key) const {
    if (key.group_id >= store_.Groups().size()) {
        return {};
    }
    return store_.Groups()[key.group_id].Index().Find(store_.DevicePool(), key);
}

std::optional<CacheKey> CacheCoordinator::DeviceCacheKeyOf(const CacheBlockRef& block) const {
    if (!IsDeviceBlock(block)) {
        return std::nullopt;
    }
    const std::optional<std::uint32_t> group_id = store_.DevicePool().BoundGroup(block->Location().lcm_block_id);
    if (!group_id || *group_id >= store_.Groups().size()) {
        return std::nullopt;
    }
    return store_.Groups()[*group_id].Index().KeyOf(store_.DevicePool(), block);
}

bool CacheCoordinator::IsDeviceBlock(const CacheBlockRef& block) const {
    return block && block->IsOwnedBy(store_.DevicePool());
}

void CacheCoordinator::CollectDeadEntries() {
    ProfileSpan profile_span{"CacheCoordinator::CollectDeadEntries"};
    // A node's entries, the Device's before the Host's before the Disk's.
    const auto entries_of = [&](const BoundaryTree::Node& node) {
        std::vector<CacheStore::NodeEntry> entries = store_.NodeEntries(store_.DevicePool(), node);
        for (const BlockPool* pool : std::array<const BlockPool*, 2>{store_.HostPool(), store_.DiskPool()}) {
            if (pool != nullptr) {
                std::ranges::copy(store_.NodeEntries(*pool, node), std::back_inserter(entries));
            }
        }
        return entries;
    };
    // Judged on the state at collection, not at queueing. A node no
    // prefix-closed group holds on any tier is a gap, whatever State
    // entries or children it keeps. Nothing is dead while a store is
    // bringing it to the Host: its settlement queues it again.
    const auto dead = [&](const BoundaryTree::Node& node) {
        return node.PendingHostStores() == 0 &&
               ((store_.NumStateGroups() > 0 && !node.HasCheckpointBoundaryInSubtree()) ||
                (node.tail_tokens > 0 && !store_.Boundaries().Tails().Contains(node.hash)) ||
                (store_.HasPrefixClosedGroups() &&
                 std::ranges::none_of(entries_of(node), [&](const CacheStore::NodeEntry& entry) {
                     return store_.Groups()[entry.group_id].Matcher().IsPrefixClosed();
                 })));
    };
    // The roots left with an entry in use, each once, for the next call.
    std::vector<ContentHash> waiting;
    std::unordered_set<ContentHash> waiting_roots;
    // The evictions below may queue more; they are collected in this call too.
    while (const std::optional<ContentHash> candidate = store_.Boundaries().PopDeadCandidate()) {
        const BoundaryTree::Node* top = store_.Boundaries().Find(*candidate);
        if (top == nullptr || !dead(*top)) {
            continue;
        }
        // A live request's table holds its whole prefix, so the climb stops
        // below the pages it reads. It keeps the entries of each node it
        // passes.
        std::vector<std::pair<const BoundaryTree::Node*, std::vector<CacheStore::NodeEntry>>> climbed;
        while (top->parent != nullptr && dead(*top->parent)) {
            std::vector<CacheStore::NodeEntry> parent_entries = entries_of(*top->parent);
            if (std::ranges::any_of(parent_entries, &CacheStore::NodeEntry::in_use)) {
                break;
            }
            top = top->parent;
            climbed.emplace_back(top, std::move(parent_entries));
        }
        if (waiting_roots.contains(top->hash)) {
            continue;
        }
        // Post-order over the subtree, a node after the nodes under it, so
        // each node leaves with its last entry; it completes the climbed
        // nodes in climb order.
        std::vector<CacheStore::NodeEntry> entries_to_evict;
        bool in_use = false;
        struct Frame {
            const BoundaryTree::Node* node;
            const BoundaryTree::Node* next_child;
        };
        std::vector<Frame> stack{Frame{.node = top, .next_child = top->first_child}};
        std::size_t next_climbed = 0;
        while (!stack.empty()) {
            Frame& frame = stack.back();
            if (const BoundaryTree::Node* child = frame.next_child) {
                frame.next_child = child->next_sibling;
                stack.push_back(Frame{.node = child, .next_child = child->first_child});
                continue;
            }
            const std::vector<CacheStore::NodeEntry> node_entries =
                next_climbed < climbed.size() && climbed[next_climbed].first == frame.node
                    ? std::move(climbed[next_climbed++].second)
                    : entries_of(*frame.node);
            for (const CacheStore::NodeEntry& entry : node_entries) {
                in_use = in_use || entry.in_use;
                if (!entry.in_use) {
                    entries_to_evict.push_back(entry);
                }
            }
            // A store still on its way lands here at its ACK, published when
            // its checkpoint boundary is held: the root waits for it like for a
            // pinned entry.
            in_use = in_use || frame.node->PendingHostStores() > 0;
            stack.pop_back();
        }
        // The evictions below may take the node away.
        ContentHash root = top->hash;
        for (const CacheStore::NodeEntry& entry : entries_to_evict) {
            if (entry.pool == &store_.DevicePool()) {
                FatalCheck(evictor_
                               .EvictCachedBlockAlone(entry.group_id, entry.location,
                                                      &CacheEvictor::DeviceEvictionStats::dead_entry_collection,
                                                      /*write_back_segment=*/nullptr)
                               .has_value(),
                           "a dead Device entry became pinned");
            } else if (entry.pool == store_.HostPool()) {
                // A checkpoint takes the other State groups' at its hash along.
                if (store_.Groups()[entry.group_id].Index().Contains(*store_.HostPool(), entry.location)) {
                    FatalCheck(evictor_.EvictHostCachedBlock(entry.group_id, entry.location,
                                                             &CacheEvictor::HostEvictionStats::dead_entry),
                               "a dead Host entry became pinned");
                }
            } else if (store_.Groups()[entry.group_id].Index().Contains(*store_.DiskPool(), entry.location)) {
                FatalCheck(evictor_.EvictDiskCachedBlock(entry.group_id, entry.location,
                                                         &CacheEvictor::DiskEvictionStats::dead_entry),
                           "a dead Disk entry became pinned");
            }
        }
        if (in_use) {
            waiting_roots.insert(root);
            waiting.push_back(std::move(root));
        }
    }
    for (const ContentHash& root : waiting) {
        store_.Boundaries().QueueDeadCandidate(root);
    }
}

void CacheCoordinator::MarkSupersededStateInput(const ContentHash& resumed_tail_hash, std::uint64_t access_epoch) {
    const std::optional<std::int32_t> tail_tokens = store_.Boundaries().Tails().TailTokensOf(resumed_tail_hash);
    if (!tail_tokens) {
        return;
    }
    // A later request's hit still needs them: the whole tail stays unmarked,
    // so its checkpoints and blocks keep leaving together. The newest touch
    // decides, not the eviction epoch: an older request's publication of the
    // same tail since then dated them back, but the later hit stands.
    bool touched_since = false;
    store_.ForEachBoundaryKey(
        CacheKey{.content_hash = resumed_tail_hash}, *tail_tokens, [&](std::size_t i, const CacheKey& key) {
            if (CacheBlockRef block = store_.Groups()[i].Index().Find(store_.DevicePool(), key)) {
                touched_since |=
                    store_.Groups()[i].Index().MetadataFor(store_.DevicePool(), block->Location())->max_access_epoch >
                    access_epoch;
            }
        });
    if (touched_since) {
        return;
    }
    // Registering touches an existing entry with the epoch given (and keeps
    // its position and boundary kind): the tail's blocks and checkpoints
    // leave the eviction order's newest end for its oldest.
    store_.ForEachBoundaryKey(
        CacheKey{.content_hash = resumed_tail_hash}, *tail_tokens, [&](std::size_t i, const CacheKey& key) {
            if (CacheBlockRef block = store_.Groups()[i].Index().Find(store_.DevicePool(), key)) {
                store_.Groups()[i].Index().Register(store_.DevicePool(), block, key, CacheStore::kSupersededAccessEpoch,
                                                    /*logical_block_index=*/-1, CacheBoundaryKind::kChunk,
                                                    /*newly_cached=*/nullptr, SessionForAccess(access_epoch));
            }
        });
}

static_assert(CacheStore::kDemotedAccessEpoch == 0, "a demoted entry carries an epoch no access issues");

std::vector<CacheKey> CacheCoordinator::BoundaryCheckpointKeys(std::span<const std::string> prefix_hashes,
                                                               std::span<const std::int32_t> kept_boundaries) const {
    std::vector<CacheKey> keys;
    if (prefix_hashes.empty()) {
        return keys;
    }
    // What a natural checkpoint at the boundary publishes in the groups that
    // are not prefix-closed; the KV pages below it stay the path to the
    // deeper boundaries.
    const CompletedPages boundary{
        .prefix_hashes = prefix_hashes,
        .first_new_prefix_page = static_cast<std::int32_t>(prefix_hashes.size()) - 1,
        .publish_state = true,
    };
    for (std::size_t i = 0; i < store_.Groups().size(); ++i) {
        if (store_.Groups()[i].Matcher().IsPrefixClosed()) {
            continue;
        }
        const bool sliding = store_.Groups()[i].Spec().attn_kind == AttnKind::kSlidingWindow;
        for (CacheStore::PublishedRange& range : store_.CompletedBlockRanges(i, boundary)) {
            for (std::size_t j = 0; j < range.keys.size(); ++j) {
                // A window block is keyed by its place on the chain, so a kept
                // boundary whose window covers it resumes with this very entry.
                const std::int32_t block = range.first_cache_block + static_cast<std::int32_t>(j);
                const auto behind = [&](std::int32_t kept_tokens) {
                    const CacheStore::BlockRange window =
                        store_.SlidingWindowBlocks(static_cast<std::int32_t>(i), kept_tokens);
                    return (block >= window.first && block < window.past_end) ||
                           block < store_.SinkBlocksBelow(static_cast<std::int32_t>(i), window).past_end;
                };
                if (sliding && std::ranges::any_of(kept_boundaries, behind)) {
                    continue;
                }
                keys.push_back(std::move(range.keys[j]));
            }
        }
    }
    return keys;
}

std::int32_t CacheCoordinator::DemoteEntries(std::span<const CacheKey> keys) {
    if (store_.UsesGds()) return 0;
    std::int64_t demoted = 0;
    for (const CacheKey& key : keys) {
        PrefixCacheIndex& index = store_.Groups()[key.group_id].Index();
        demoted += index.Demote(store_.DevicePool(), key, CacheStore::kDemotedAccessEpoch, /*write_back_holds=*/0);
        if (store_.HostPool() != nullptr) {
            demoted += index.Demote(*store_.HostPool(), key, CacheStore::kDemotedAccessEpoch, /*write_back_holds=*/0);
        }
    }
    return CheckedInt32(demoted);
}

std::uint64_t CacheCoordinator::LatestStateAccessEpoch(const ContentHash& hash) const {
    const BoundaryTree::Node* node = store_.Boundaries().Find(hash);
    return node == nullptr ? 0 : node->latest_state_access_epoch;
}

void CacheCoordinator::recordCheckpoints(const CompletedPages& completed, std::uint64_t access_epoch) {
    if (completed.checkpoint_lifecycle) completed.checkpoint_lifecycle->Publish();
    if (store_.NumStateGroups() == 0 || completed.tokens.empty()) {
        return;
    }
    // The in-forward checkpoint first: it lies on the path to the point's.
    if (completed.state_checkpoint_pages > 0) {
        const auto pages = static_cast<std::size_t>(completed.state_checkpoint_pages);
        if (store_.Checkpoints().Observe(
                completed.tokens.first(pages * static_cast<std::size_t>(store_.PrefixGranularity())),
                completed.prefix_hashes.first(pages), std::nullopt, access_epoch)) {
            const ContentHash hash{completed.prefix_hashes[pages - 1]};
            store_.Checkpoints().AttachProduction(hash, completed.checkpoint_lifecycle);
            syncCheckpoint(hash);
        }
    }
    if (completed.publish_state &&
        store_.Checkpoints().Observe(completed.tokens, completed.prefix_hashes, completed.tail, access_epoch)) {
        syncCheckpoint(completed.tail ? completed.tail->hash : ContentHash{completed.prefix_hashes.back()});
    }
}

void CacheCoordinator::syncCheckpoint(const ContentHash& hash) {
    if (store_.Checkpoints().Size() == 0 || !store_.Checkpoints().Contains(hash)) {
        return;
    }
    // A checkpoint nothing holds any more leaves at once.
    const BoundaryTree::Node* node = store_.Boundaries().Find(hash);
    store_.Checkpoints().Update(
        hash, node == nullptr ? CheckpointTree::Residency{} : store_.Boundaries().CheckpointResidency(*node));
}

void CacheCoordinator::recordPublishedTail(const CompletedPages& completed) {
    if (!completed.tail) {
        return;
    }
    const ContentHash prior =
        completed.prefix_hashes.empty() ? ContentHash{} : ContentHash{completed.prefix_hashes.back()};
    evictor_.RecordTail(prior, *completed.tail);
}

template <CacheTier Tier>
void CacheCoordinator::cacheCompletedBlocksForGroup(std::size_t group_index, BlockTable& table,
                                                    const CompletedPages& completed, std::uint64_t access_epoch) {
    // An owner that keeps writing past a tail registers its own tail blocks
    // but never takes another request's canonical block into its table: the
    // copy-in moves it off each block it registered, into the block reserved
    // in that block's bucket, and it keeps writing a block whose key another
    // request published first. Every other published block dedupes onto the
    // canonical one, which the table then holds.
    const CacheStore::BlockRange own_tail =
        completed.tail && completed.owner_tail == OwnerTail::kCopiedIn
            ? store_.CopyInSlots(
                  group_index, static_cast<std::int32_t>(completed.prefix_hashes.size()) * store_.PrefixGranularity() +
                                   completed.tail->tail_tokens)
            : CacheStore::BlockRange{};
    for (const CacheStore::PublishedRange& range : store_.CompletedBlockRanges(group_index, completed)) {
        const std::int32_t past_end = range.first_cache_block + static_cast<std::int32_t>(range.keys.size());
        const std::int32_t own_first = own_tail.first < own_tail.past_end
                                           ? std::clamp(own_tail.first, range.first_cache_block, past_end)
                                           : past_end;
        const std::span<const CacheKey> keys{range.keys};
        const auto shared = static_cast<std::size_t>(own_first - range.first_cache_block);
        if (shared > 0) {
            cacheFullBlocksForGroup<Tier>(group_index, table, keys.first(shared), range.first_cache_block, access_epoch,
                                          range.boundary_kind, completed.stream_completed_to_host);
        }
        if (own_first < past_end) {
            _assert(own_first == own_tail.first && past_end == own_tail.past_end,
                    "the owner's tail blocks are registered whole");
            // Registration may replace these references, never the table's.
            std::vector<CacheBlockRef> own(table.Blocks().begin() + own_first, table.Blocks().begin() + past_end);
            cacheBlocksForGroup<Tier>(group_index, own, keys.subspan(shared), own_first, access_epoch,
                                      range.boundary_kind, completed.stream_completed_to_host);
        }
    }
    // An in-forward State checkpoint sits outside the table: its block is
    // published like a natural checkpoint's slot 1, under its page's hash.
    if constexpr (Tier == CacheTier::kDevice) {
        if (auto key = inForwardCheckpointKey(group_index, completed)) {
            cacheBlocksForGroup<Tier>(group_index, completed.state_checkpoint_blocks.subspan(group_index, 1),
                                      std::span<const CacheKey>(&*key, 1), /*first_logical_block=*/1, access_epoch,
                                      CacheBoundaryKind::kEndpoint, completed.stream_completed_to_host);
        }
    }
}

void CacheCoordinator::cacheDeviceCompletedBlocksForGroup(std::size_t group_index, BlockTable& table,
                                                          const CompletedPages& completed, std::uint64_t access_epoch) {
    const auto publish_into = [&](BlockTable& target, const CompletedPages& pub) {
        if (store_.IsHostPrimary(group_index)) {
            cacheCompletedBlocksForGroup<CacheTier::kHost>(group_index, target, pub, access_epoch);
        } else {
            cacheCompletedBlocksForGroup<CacheTier::kDevice>(group_index, target, pub, access_epoch);
        }
    };
    if (completed.preserve_source_blocks) {
        // Register may replace duplicate refs. Only the publication view may
        // change: the request pins the actual PD sources until its terminal ACK.
        BlockTable publication_table = table;
        std::vector<CacheBlockRef> checkpoints(completed.state_checkpoint_blocks.begin(),
                                               completed.state_checkpoint_blocks.end());
        CompletedPages publication = completed;
        publication.state_checkpoint_blocks = checkpoints;
        publish_into(publication_table, publication);
    } else {
        publish_into(table, completed);
    }
}

std::int32_t CacheCoordinator::FirstPublishedPage(const CompletedPages& completed) const {
    const auto hashed_prefix_pages = static_cast<std::int32_t>(completed.prefix_hashes.size());
    std::int32_t first_page = completed.first_new_prefix_page;
    for (std::size_t i = 0; i < store_.Groups().size(); ++i) {
        for (const CacheStore::PublishedRange& range : store_.CompletedBlockRanges(i, completed)) {
            if (range.sink) {
                continue;  // PublishedSinkPages names these pages
            }
            // A State group's one key is the point itself: the deepest page
            // unless a tail is published. A history group's run starts at
            // slot first_cache_block.
            const std::int32_t page =
                GroupIsState(i) ? hashed_prefix_pages - (completed.tail ? 0 : 1)
                                : range.first_cache_block / store_.BlocksPerBoundary(static_cast<std::int32_t>(i));
            first_page = std::min(first_page, page);
        }
    }
    // The block an in-forward State checkpoint publishes under its page adds
    // no page: the chunk that wrote it started on a page boundary at least
    // one page below it (writesInForwardCheckpoint), so that page is never
    // below the first new one. A sliding window behind it is one of the
    // ranges read above.
    return first_page;
}

std::int32_t CacheCoordinator::PublishedSinkPages(const CompletedPages& completed) const {
    std::int32_t pages = 0;
    for (std::size_t i = 0; i < store_.Groups().size(); ++i) {
        if (store_.Groups()[i].Allocator().KeptHeadBlocks() == 0) {
            continue;
        }
        const std::int32_t blocks_per_page = store_.BlocksPerBoundary(static_cast<std::int32_t>(i));
        for (const CacheStore::PublishedRange& range : store_.CompletedBlockRanges(i, completed)) {
            if (range.sink) {
                const std::int32_t past_end = range.first_cache_block + static_cast<std::int32_t>(range.keys.size());
                pages = std::max(pages, CeilDiv(past_end, blocks_per_page));
            }
        }
    }
    return pages;
}

void CacheCoordinator::ReclaimExpired(std::span<BlockTable> tables, std::int32_t num_computed_tokens) {
    _assert(tables.size() == store_.Groups().size(), "tables/groups size mismatch");
    for (std::size_t i = 0; i < store_.Groups().size(); ++i) {
        store_.Groups()[i].Allocator().ReclaimExpired(
            store_.PrimaryPool(i), tables[i],
            groupExpiredBlockEndAt(static_cast<std::int32_t>(i), num_computed_tokens));
    }
}

std::vector<CacheBlockRef> CacheCoordinator::RetainInputCheckpoint(std::span<const std::string> prefix_hashes,
                                                                   std::int32_t boundary_tokens) const {
    _assert(boundary_tokens > 0 && boundary_tokens % store_.PrefixGranularity() == 0,
            "an input checkpoint must lie on a prefix boundary");
    const std::int32_t boundary_pages = boundary_tokens / store_.PrefixGranularity();
    _assert(boundary_pages <= static_cast<std::int32_t>(prefix_hashes.size()),
            "a retained checkpoint must have a published hash");
    std::vector<CacheBlockRef> blocks;
    const auto retain = [&](const CacheKey& key) {
        const PrefixCacheIndex& index = store_.Groups()[key.group_id].Index();
        CacheBlockRef block = index.Find(store_.DevicePool(), key);
        if (!block && store_.HostPool() != nullptr) {
            block = index.Find(*store_.HostPool(), key);
        }
        if (!block) {
            return false;
        }
        blocks.push_back(std::move(block));
        return true;
    };
    for (std::size_t i = 0; i < store_.Groups().size(); ++i) {
        if (store_.GroupIsReplayable(static_cast<std::int32_t>(i)) || store_.Groups()[i].Matcher().IsPrefixClosed()) {
            continue;
        }
        if (GroupIsState(i)) {
            if (!retain(CacheKey{
                    .group_id = store_.Groups()[i].Id(),
                    .content_hash = ContentHash{prefix_hashes[static_cast<std::size_t>(boundary_pages - 1)]}})) {
                return {};
            }
            continue;
        }
        const CacheStore::BlockRange window = store_.SlidingWindowBlocks(static_cast<std::int32_t>(i), boundary_tokens);
        const std::int32_t blocks_per_boundary = store_.BlocksPerBoundary(static_cast<std::int32_t>(i));
        for (const CacheStore::BlockRange& needed :
             {store_.SinkBlocksBelow(static_cast<std::int32_t>(i), window), window}) {
            for (std::int32_t slot = needed.first; slot < needed.past_end; ++slot) {
                if (!retain(
                        CacheKey{.group_id = store_.Groups()[i].Id(),
                                 .content_hash =
                                     ContentHash{prefix_hashes[static_cast<std::size_t>(slot / blocks_per_boundary)]},
                                 .page_offset = slot % blocks_per_boundary})) {
                    return {};
                }
            }
        }
    }
    return blocks;
}

void CacheCoordinator::RefreshRetainedCheckpoint(std::span<CacheBlockRef> blocks, std::uint64_t request_access_epoch) {
    if (blocks.empty()) {
        return;
    }
    const SessionCacheOwner session = SessionForAccess(request_access_epoch);
    const std::uint64_t access_epoch = history_.IssueAccessEpoch();
    for (CacheBlockRef& block : blocks) {
        _assert(block.IsOwnedBy(store_.DevicePool()) ||
                    (store_.HostPool() != nullptr && block.IsOwnedBy(*store_.HostPool())),
                "a retained checkpoint belongs to a cache tier");
        const BlockPool& pool = block.IsOwnedBy(store_.DevicePool()) ? store_.DevicePool() : *store_.HostPool();
        const auto group_id = pool.BoundGroup(block->Location().lcm_block_id);
        _assert(group_id.has_value(), "an occupied cache block belongs to a group");
        PrefixCacheIndex& index = store_.Groups()[*group_id].Index();
        const auto key = index.KeyOf(pool, block);
        if (!key) {
            continue;
        }
        const auto metadata = index.MetadataFor(pool, block->Location());
        _assert(metadata.has_value(), "a cached block has eviction metadata");
        index.Register(pool, block, *key, access_epoch, metadata->eviction.logical_block_index,
                       metadata->eviction.boundary_kind,
                       /*newly_cached=*/nullptr, session);
        if (GroupIsState(key->group_id)) {
            BoundaryTree::Node* node = store_.Boundaries().Find(key->content_hash);
            _assert(node != nullptr, "a cached checkpoint has a boundary-tree node");
            node->latest_state_access_epoch = std::max(node->latest_state_access_epoch, access_epoch);
        }
    }
}

void CacheCoordinator::ConsumeReservedTokens(std::span<BlockTable> tables, std::int32_t num_tokens) {
    _assert(tables.size() == store_.Groups().size(), "tables/groups size mismatch");
    for (std::size_t i = 0; i < store_.Groups().size(); ++i) {
        if (GroupIsState(i)) {
            continue;  // a decode step writes the live slot in place
        }
        store_.Groups()[i].Allocator().ConsumeReservedTokens(tables[i], num_tokens);
    }
}

void CacheCoordinator::Free(std::span<BlockTable> tables) {
    _assert(tables.size() == store_.Groups().size(), "tables/groups size mismatch");
    for (std::size_t i = 0; i < store_.Groups().size(); ++i) {
        store_.Groups()[i].Allocator().Free(tables[i]);
    }
}

namespace {

// Slots covering [0, num_tokens) of a table and the capacity left inside the
// last of them. The computed tokens always lie inside the table: the
// admission that scheduled them acquired their blocks first. A State table's
// two slots are both data.
CacheCoordinator::DataSpan dataSpan(const BlockTable& table, const GroupGeometry& geometry, std::int32_t num_tokens) {
    if (!geometry.HasTokenSpan()) {
        return CacheCoordinator::DataSpan{.num_blocks = table.NumBlocks(), .available_tokens = 0};
    }
    const std::int32_t block_granularity = geometry.BlockGranularity();
    const std::int32_t covering = CeilDiv(num_tokens, block_granularity);
    _assert(covering <= table.NumBlocks(), "snapshot token count exceeds the table's logical fill");
    // Less than one block, though the covering blocks' capacity can pass INT32_MAX.
    return CacheCoordinator::DataSpan{
        .num_blocks = covering,
        .available_tokens = static_cast<std::int32_t>(std::int64_t{covering} * block_granularity - num_tokens)};
}

}  // namespace

std::vector<std::vector<ImageSlot>> CacheCoordinator::PublishedDataSlots(std::span<const BlockTable> tables,
                                                                         std::int32_t num_tokens) const {
    _assert(tables.size() == store_.Groups().size(), "tables/groups size mismatch");
    _assert(num_tokens >= 0, "snapshot token count must be non-negative");
    std::vector<std::vector<ImageSlot>> published(store_.Groups().size());
    for (std::size_t i = 0; i < store_.Groups().size(); ++i) {
        const DataSpan span = dataSpan(tables[i], store_.Geometry()[i], num_tokens);
        const std::span<const CacheBlockRef> blocks = tables[i].Blocks();
        const BlockPool& primary_pool = store_.PrimaryPool(i);
        for (std::int32_t slot = 0; slot < span.num_blocks; ++slot) {
            const CacheBlockRef& block = blocks[static_cast<std::size_t>(slot)];
            if (std::optional<CacheKey> key = store_.Groups()[i].Index().KeyOf(primary_pool, block)) {
                const std::optional<PrefixCacheIndex::CachedBlockMetadata> metadata =
                    store_.Groups()[i].Index().MetadataFor(primary_pool, block->Location());
                _assert(metadata.has_value(), "a published slot has an index entry");
                published[i].push_back(ImageSlot{.slot_index = slot,
                                                 .block = block,
                                                 .key = std::move(*key),
                                                 .logical_block_index = metadata->eviction.logical_block_index,
                                                 .boundary_kind = metadata->eviction.boundary_kind});
            }
        }
    }
    return published;
}

std::optional<CacheCoordinator::SnapshotPoolPlan> CacheCoordinator::planSnapshotPool(
    std::span<const BlockTable> tables, std::int32_t num_tokens,
    std::span<const std::vector<ImageSlot>> host_served_slots,
    std::span<const BlockPlacementDemand> extra_host_demands) const {
    _assert(tables.size() == store_.Groups().size(), "tables/groups size mismatch");
    _assert(host_served_slots.size() == store_.Groups().size(), "host slots/groups size mismatch");
    _assert(num_tokens >= 0, "snapshot token count must be non-negative");
    if (store_.SnapshotPool() == nullptr) {
        return std::nullopt;
    }
    // Every group's bucket demand against the pool's empty parents, with no
    // acquisition: a retraction that does not fit must take nothing, since
    // releasing a partial acquisition would reorder the pool's FIFO.
    SnapshotPoolPlan plan{
        .spans = std::vector<DataSpan>(store_.Groups().size()),
        .private_slots = std::vector<std::vector<std::int32_t>>(store_.Groups().size()),
        .private_buckets = std::vector<std::vector<std::int32_t>>(store_.Groups().size()),
    };
    std::vector<BlockPlacementDemand> demands = EmptyBlockDemands(store_);
    if (!extra_host_demands.empty()) {
        _assert(extra_host_demands.size() == store_.Groups().size(), "extra host demands size mismatch");
        for (std::size_t i = 0; i < store_.Groups().size(); ++i) {
            demands[i] = extra_host_demands[i];
        }
    }
    std::int64_t parents_needed = 0;
    for (std::size_t i = 0; i < store_.Groups().size(); ++i) {
        const GroupAllocator& allocator = store_.Groups()[i].Allocator();
        plan.spans[i] = dataSpan(tables[i], store_.Geometry()[i], num_tokens);
        if (store_.IsHostPrimary(i)) {
            // Host-primary blocks already live in HostPool; retraction pins them
            // directly in the image without allocating SnapshotPool blocks.
            continue;
        }
        std::vector<std::uint8_t> served(static_cast<std::size_t>(plan.spans[i].num_blocks), 0);
        for (const ImageSlot& slot : host_served_slots[i]) {
            _assert(slot.InHostCache(), "a Host-served snapshot slot carries the key it is published under");
            _assert(slot.slot_index >= 0 && slot.slot_index < plan.spans[i].num_blocks,
                    "a Host-served snapshot slot must be a data slot");
            served[static_cast<std::size_t>(slot.slot_index)] = 1;
        }
        std::vector<std::int64_t> blocks_by_bucket(static_cast<std::size_t>(allocator.ShardCount()), 0);
        const std::span<const CacheBlockRef> blocks = tables[i].Blocks();
        for (std::int32_t slot = 0; slot < plan.spans[i].num_blocks; ++slot) {
            const CacheBlockRef& block = blocks[static_cast<std::size_t>(slot)];
            if (!block || served[static_cast<std::size_t>(slot)]) {
                continue;
            }
            const std::int32_t bucket = allocator.BucketOf(block->Location());
            plan.private_slots[i].push_back(slot);
            plan.private_buckets[i].push_back(bucket);
            ++blocks_by_bucket[static_cast<std::size_t>(bucket)];
            ++demands[i].blocks_by_bucket[static_cast<std::size_t>(bucket)];
        }
        if (!store_.UsesUnifiedHostSnapshotPool()) {
            parents_needed += ParentsNeededForBuckets(
                blocks_by_bucket, store_.SnapshotPool()->FreeSlotsByBucket(store_.Groups()[i].Id()),
                /*any_bucket_blocks=*/0, store_.SnapshotPool()->Packing(store_.Groups()[i].Id()));
        }
    }
    if (!store_.UsesUnifiedHostSnapshotPool()) {
        if (parents_needed > store_.SnapshotPool()->NumEmptyLcmBlocks()) {
            return std::nullopt;
        }
        return plan;
    }
    const BlockPool& host_pool = *store_.HostPool();
    // Unified HostPool: first check if the demand fits directly (using
    // retraction_parent_reserve if needed); otherwise evict cold unpinned
    // HostPool entries (L2 and cold Host-primary prefix blocks) while
    // protecting already-pinned host_served_slots.
    if (ShadowOccupancy{host_pool, store_.Groups(), /*allow_reserved_parents=*/true}.Fits(demands)) {
        return plan;
    }
    alignas(std::max_align_t) std::byte scratch_buf[4096];
    std::pmr::monotonic_buffer_resource scratch{scratch_buf, sizeof(scratch_buf)};
    CacheEvictionCandidates::LocationSet protected_locations{&scratch};
    for (std::size_t i = 0; i < host_served_slots.size(); ++i) {
        for (const ImageSlot& slot : host_served_slots[i]) {
            if (slot.block && slot.block.IsOwnedBy(host_pool)) {
                protected_locations.insert(slot.block->Location());
            }
        }
    }
    TierEvictionPlanner planner{store_,
                                history_,
                                host_pool,
                                CacheTier::kHost,
                                protected_locations.empty() ? nullptr : &protected_locations,
                                /*allow_reserved_parents=*/true};
    if (!planner.FitWhole(demands)) {
        return std::nullopt;
    }
    planner.Minimize(demands);
    const auto victims = planner.TakeVictims();
    std::size_t total_victims = 0;
    for (const auto& set : victims) {
        total_victims += set.members.size();
    }
    plan.host_victims.reserve(total_victims);
    for (const auto& set : victims) {
        for (const auto& member : set.members) {
            plan.host_victims.emplace_back(member.group_id, member.location);
        }
    }
    return plan;
}

bool CacheCoordinator::SnapshotPoolHolds(std::span<const BlockTable> tables, std::int32_t num_tokens,
                                         std::span<const std::vector<ImageSlot>> host_served_slots) const {
    return planSnapshotPool(tables, num_tokens, host_served_slots).has_value();
}

bool CacheCoordinator::UnifiedHostImageFits(std::span<const std::uint32_t> l2_group_ids,
                                            std::span<const std::int32_t> l2_buckets,
                                            std::span<const BlockTable> tables, std::int32_t num_tokens,
                                            std::span<const std::vector<ImageSlot>> host_served_slots) const {
    _assert(l2_group_ids.size() == l2_buckets.size(), "L2 rows/buckets size mismatch");
    std::vector<BlockPlacementDemand> extra = EmptyBlockDemands(store_);
    for (std::size_t i = 0; i < l2_group_ids.size(); ++i) {
        ++extra[l2_group_ids[i]].blocks_by_bucket[static_cast<std::size_t>(l2_buckets[i])];
    }
    return planSnapshotPool(tables, num_tokens, host_served_slots, extra).has_value();
}

CacheCoordinator::HostCompactionResult CacheCoordinator::CompactHostParents(
    std::span<const HostCompactionTarget> quiescent_targets, std::int32_t parents_needed) {
    HostCompactionResult result;
    result.host_pages_to_copy.resize(store_.Groups().size());
    if (parents_needed <= 0 || store_.HostPool() == nullptr || !store_.HasHostPrimaryGroups()) {
        return result;
    }
    BlockPool& host_pool = *store_.HostPool();
    std::unordered_set<std::int32_t> affected_request_slots;

    for (std::size_t g = 0; g < store_.Groups().size() && result.parents_freed < parents_needed; ++g) {
        if (!store_.IsHostPrimary(g)) {
            continue;
        }
        const auto group_id = static_cast<std::uint32_t>(g);
        const std::int32_t packing = host_pool.Packing(group_id);
        if (packing <= 1) {
            continue;
        }
        const GroupAllocator& allocator = store_.Groups()[g].Allocator();
        PrefixCacheIndex& index = store_.Groups()[g].Index();
        const std::int32_t shard_count = allocator.ShardCount();

        struct TableSlotRef {
            std::size_t target_idx{0};
            std::int32_t slot{0};
        };
        struct CopyInSlotRef {
            std::size_t target_idx{0};
            std::size_t copy_in_idx{0};
        };
        struct BlockOwners {
            CacheBlockRef sample_ref;
            std::vector<TableSlotRef> table_slots;
            std::vector<CopyInSlotRef> copy_in_slots;
        };
        std::unordered_map<CacheBlockLocation, BlockOwners, CacheBlockLocationHash> owners_by_loc;
        for (std::size_t t = 0; t < quiescent_targets.size(); ++t) {
            const HostCompactionTarget& target = quiescent_targets[t];
            if (g < target.tables.size()) {
                const std::span<const CacheBlockRef> blocks = target.tables[g].Blocks();
                for (std::int32_t slot = 0; slot < static_cast<std::int32_t>(blocks.size()); ++slot) {
                    const CacheBlockRef& block = blocks[static_cast<std::size_t>(slot)];
                    if (!block || !block.IsOwnedBy(host_pool)) {
                        continue;
                    }
                    auto& owners = owners_by_loc[block->Location()];
                    if (!owners.sample_ref) {
                        owners.sample_ref = block;
                    }
                    owners.table_slots.push_back(TableSlotRef{.target_idx = t, .slot = slot});
                }
            }
            if (g < target.copy_in_blocks.size()) {
                const auto& copy_ins = target.copy_in_blocks[g];
                for (std::size_t ci = 0; ci < copy_ins.size(); ++ci) {
                    const CacheBlockRef& block = copy_ins[ci];
                    if (!block || !block.IsOwnedBy(host_pool)) {
                        continue;
                    }
                    auto& owners = owners_by_loc[block->Location()];
                    if (!owners.sample_ref) {
                        owners.sample_ref = block;
                    }
                    owners.copy_in_slots.push_back(CopyInSlotRef{.target_idx = t, .copy_in_idx = ci});
                }
            }
        }

        struct ParentSummary {
            std::int32_t parent_id{0};
            std::int32_t pinned_count{0};
            bool movable{true};
            std::vector<CacheBlockLocation> movable_locations;
            std::vector<CacheBlockLocation> unpinned_locations;
            std::vector<std::vector<CacheBlockLocation>> free_by_bucket;
            std::vector<std::vector<CacheBlockLocation>> evictable_by_bucket;
        };
        std::vector<ParentSummary> parents;
        parents.reserve(static_cast<std::size_t>(host_pool.NumLcmBlocks()));
        for (std::int32_t parent_id = 1; parent_id <= host_pool.NumLcmBlocks(); ++parent_id) {
            if (host_pool.BoundGroup(parent_id) != group_id) {
                continue;
            }
            ParentSummary summary{
                .parent_id = parent_id,
                .free_by_bucket = std::vector<std::vector<CacheBlockLocation>>(static_cast<std::size_t>(shard_count)),
                .evictable_by_bucket =
                    std::vector<std::vector<CacheBlockLocation>>(static_cast<std::size_t>(shard_count)),
            };
            for (std::int32_t slot = 0; slot < packing; ++slot) {
                const CacheBlockLocation loc{.lcm_block_id = parent_id, .slot_index = slot};
                const auto bucket = static_cast<std::size_t>(slot % shard_count);
                if (!host_pool.IsOccupied(loc)) {
                    summary.free_by_bucket[bucket].push_back(loc);
                    continue;
                }
                const bool indexed = index.Contains(host_pool, loc);
                const auto it = owners_by_loc.find(loc);
                if (it == owners_by_loc.end()) {
                    bool unpinned_cached = false;
                    if (indexed) {
                        if (const auto key = index.KeyOf(host_pool, loc)) {
                            if (const auto entry = index.Inspect(host_pool, *key)) {
                                unpinned_cached = !entry->pinned;
                            }
                        }
                    }
                    if (unpinned_cached) {
                        summary.unpinned_locations.push_back(loc);
                        summary.evictable_by_bucket[bucket].push_back(loc);
                    } else {
                        // Externally pinned (non-quiescent request, Retracted image, or transfer).
                        summary.movable = false;
                        ++summary.pinned_count;
                    }
                    continue;
                }
                const std::uint32_t known_refs = static_cast<std::uint32_t>(
                    it->second.table_slots.size() + it->second.copy_in_slots.size() + (indexed ? 1u : 0u));
                const std::uint32_t live_refs = it->second.sample_ref.use_count() - 1u;
                ++summary.pinned_count;
                if (known_refs != live_refs) {
                    summary.movable = false;
                } else {
                    summary.movable_locations.push_back(loc);
                }
            }
            parents.push_back(std::move(summary));
        }

        // Fast zero-copy pass: evict any wholly unpinned parents first.
        for (ParentSummary& parent : parents) {
            if (result.parents_freed >= parents_needed) {
                break;
            }
            if (parent.pinned_count == 0 && parent.movable && !parent.unpinned_locations.empty()) {
                for (const CacheBlockLocation loc : parent.unpinned_locations) {
                    if (index.Contains(host_pool, loc)) {
                        evictor_.EvictHostCachedBlock(group_id, loc, &CacheEvictor::HostEvictionStats::lru);
                    }
                }
                parent.unpinned_locations.clear();
                for (auto& vec : parent.evictable_by_bucket) vec.clear();
                if (!host_pool.BoundGroup(parent.parent_id).has_value()) {
                    ++result.parents_freed;
                }
            }
        }
        if (result.parents_freed >= parents_needed) {
            break;
        }

        // Remove parents that were already emptied in the zero-copy pass.
        std::erase_if(parents, [&](const ParentSummary& p) { return !host_pool.BoundGroup(p.parent_id).has_value(); });
        if (parents.size() < 2) {
            continue;
        }
        // Sort densest first (immovable parents first so they are always kept).
        std::ranges::sort(parents, [](const ParentSummary& a, const ParentSummary& b) {
            if (a.movable != b.movable) return !a.movable;
            if (a.pinned_count != b.pinned_count) return a.pinned_count > b.pinned_count;
            return a.parent_id < b.parent_id;
        });

        // Track parents that received moved blocks so src_parents and dst_parents
        // remain strictly disjoint (zero copy cycles, single-pass CPU memcpy).
        std::unordered_set<std::int32_t> destination_parents;
        for (std::size_t v = parents.size(); v-- > 1 && result.parents_freed < parents_needed;) {
            ParentSummary& victim = parents[v];
            if (!victim.movable || victim.movable_locations.empty() || destination_parents.contains(victim.parent_id)) {
                continue;
            }
            struct PlannedMove {
                CacheBlockLocation src;
                CacheBlockLocation dst;
                std::size_t dst_parent_idx{0};
                bool dst_is_evictable{false};
            };
            // Snapshot per-bucket cursor counts on kept parents [0, v) for dry run.
            std::vector<std::vector<std::size_t>> free_used(
                v, std::vector<std::size_t>(static_cast<std::size_t>(shard_count), 0));
            std::vector<std::vector<std::size_t>> evict_used(
                v, std::vector<std::size_t>(static_cast<std::size_t>(shard_count), 0));
            std::vector<PlannedMove> moves;
            moves.reserve(victim.movable_locations.size());
            bool can_vacate = true;
            for (const CacheBlockLocation src : victim.movable_locations) {
                const auto bucket = static_cast<std::size_t>(src.slot_index % shard_count);
                bool placed = false;
                // Prefer free slots on densest kept parents (with pinned_count > 0 so they stay bound).
                for (std::size_t k = 0; k < v && !placed; ++k) {
                    if (parents[k].pinned_count <= 0) continue;
                    const std::size_t idx = free_used[k][bucket];
                    if (idx < parents[k].free_by_bucket[bucket].size()) {
                        moves.push_back(PlannedMove{.src = src,
                                                    .dst = parents[k].free_by_bucket[bucket][idx],
                                                    .dst_parent_idx = k,
                                                    .dst_is_evictable = false});
                        ++free_used[k][bucket];
                        placed = true;
                    }
                }
                // Fall back to evictable unpinned cache slots on densest kept parents.
                for (std::size_t k = 0; k < v && !placed; ++k) {
                    if (parents[k].pinned_count <= 0) continue;
                    const std::size_t idx = evict_used[k][bucket];
                    if (idx < parents[k].evictable_by_bucket[bucket].size()) {
                        moves.push_back(PlannedMove{.src = src,
                                                    .dst = parents[k].evictable_by_bucket[bucket][idx],
                                                    .dst_parent_idx = k,
                                                    .dst_is_evictable = true});
                        ++evict_used[k][bucket];
                        placed = true;
                    }
                }
                if (!placed) {
                    can_vacate = false;
                    break;
                }
            }
            if (!can_vacate) {
                continue;
            }
            // Commit moves: evict unpinned entries on victim parent and on chosen destinations.
            for (const CacheBlockLocation loc : victim.unpinned_locations) {
                if (index.Contains(host_pool, loc)) {
                    evictor_.EvictHostCachedBlock(group_id, loc, &CacheEvictor::HostEvictionStats::lru);
                }
            }
            for (const PlannedMove& move : moves) {
                const auto bucket = static_cast<std::size_t>(move.dst.slot_index % shard_count);
                if (move.dst_is_evictable && host_pool.IsOccupied(move.dst) && index.Contains(host_pool, move.dst)) {
                    FatalCheck(evictor_.EvictHostCachedBlock(group_id, move.dst, &CacheEvictor::HostEvictionStats::lru),
                               "HostCompact destination became pinned");
                }
                FatalCheck(!host_pool.IsOccupied(move.dst), "HostCompact destination is still occupied");
                CacheBlockRef fresh = host_pool.AcquireBlockAt(group_id, move.dst);
                const std::int32_t src_id = host_pool.ResolveCacheBlockId(group_id, move.src);
                const std::int32_t dst_id = host_pool.ResolveCacheBlockId(group_id, move.dst);
                result.host_pages_to_copy[g].emplace_back(src_id, dst_id);

                auto owners_it = owners_by_loc.find(move.src);
                FatalCheck(owners_it != owners_by_loc.end(), "HostCompact movable block missing owners");
                for (const TableSlotRef& slot_ref : owners_it->second.table_slots) {
                    const HostCompactionTarget& target = quiescent_targets[slot_ref.target_idx];
                    allocator.ReplaceBlock(target.tables[g], slot_ref.slot, fresh);
                    if (target.request_pool_index > 0) {
                        affected_request_slots.insert(target.request_pool_index);
                    }
                }
                for (const CopyInSlotRef& ci_ref : owners_it->second.copy_in_slots) {
                    const HostCompactionTarget& target = quiescent_targets[ci_ref.target_idx];
                    target.copy_in_blocks[g][ci_ref.copy_in_idx] = fresh;
                    if (target.request_pool_index > 0) {
                        affected_request_slots.insert(target.request_pool_index);
                    }
                }
                if (index.Contains(host_pool, move.src)) {
                    index.Relocate(host_pool, move.src, fresh);
                }
                // Release our local sample_ref to src so the victim parent can empty.
                owners_by_loc.erase(owners_it);

                // Update kept parent's slot availability and mark it as a destination parent.
                ParentSummary& kept = parents[move.dst_parent_idx];
                ++kept.pinned_count;
                destination_parents.insert(kept.parent_id);
                if (move.dst_is_evictable) {
                    std::erase(kept.evictable_by_bucket[bucket], move.dst);
                } else {
                    std::erase(kept.free_by_bucket[bucket], move.dst);
                }
            }
            // Update or clear any stale affinity hint pointing at the vacated parent.
            for (const HostCompactionTarget& target : quiescent_targets) {
                if (g < target.tables.size() && target.tables[g].PreferredParentId() == victim.parent_id) {
                    BlockPool::AffinityHint next_preferred{};
                    const std::span<const CacheBlockRef> blocks = target.tables[g].Blocks();
                    for (auto it = blocks.rbegin(); it != blocks.rend(); ++it) {
                        if (*it && it->IsOwnedBy(host_pool)) {
                            const std::int32_t lcm_id = (*it)->Location().lcm_block_id;
                            if (host_pool.IsDedicatedAffinity(lcm_id)) {
                                next_preferred = BlockPool::AffinityHint{
                                    .parent_id = lcm_id,
                                    .binding_generation = host_pool.BindingGeneration(lcm_id),
                                };
                                break;
                            }
                        }
                    }
                    target.tables[g].SetPreferredParent(next_preferred);
                }
            }
            FatalCheck(!host_pool.BoundGroup(victim.parent_id).has_value(),
                       "HostCompact vacated parent still has live references");
            ++result.parents_freed;
        }
    }

    result.compacted_request_slots.assign(affected_request_slots.begin(), affected_request_slots.end());
    std::ranges::sort(result.compacted_request_slots);
    return result;
}

std::vector<std::vector<ImageSlot>> CacheCoordinator::PublishedDataSlotsAfter(std::span<const BlockTable> tables,
                                                                              std::int32_t num_tokens,
                                                                              const RequestProgress& progress) const {
    std::vector<std::vector<ImageSlot>> published = PublishedDataSlots(tables, num_tokens);
    if (!progress.completed_pages) {
        return published;
    }
    const CompletedPages& completed = *progress.completed_pages;
    for (std::size_t i = 0; i < store_.Groups().size(); ++i) {
        const std::vector<CacheStore::PublishedRange> ranges = store_.CompletedBlockRanges(i, completed);
        if (ranges.empty()) {
            continue;
        }
        const DataSpan span = dataSpan(tables[i], store_.Geometry()[i], num_tokens);
        const std::span<const CacheBlockRef> blocks = tables[i].Blocks();
        std::vector<ImageSlot>& slots = published[i];
        for (const CacheStore::PublishedRange& range : ranges) {
            for (std::size_t j = 0; j < range.keys.size(); ++j) {
                const std::int32_t slot = range.first_cache_block + static_cast<std::int32_t>(j);
                const auto index = static_cast<std::size_t>(slot);
                // A slot beyond the data span, a null hole, or one already
                // published is not added: the publication would register
                // nothing new there.
                if (slot >= span.num_blocks || !blocks[index] ||
                    std::ranges::any_of(slots, [slot](const ImageSlot& s) { return s.slot_index == slot; })) {
                    continue;
                }
                // Register re-points a slot whose key the index holds already
                // to that canonical block.
                CacheBlockRef canonical = store_.Groups()[i].Index().Find(store_.PrimaryPool(i), range.keys[j]);
                slots.push_back(ImageSlot{.slot_index = slot,
                                          .block = canonical ? std::move(canonical) : CacheBlockRef{blocks[index]},
                                          .key = range.keys[j],
                                          .logical_block_index = slot,
                                          .boundary_kind = range.boundary_kind});
            }
        }
        std::ranges::sort(slots, {}, &ImageSlot::slot_index);
    }
    return published;
}

std::optional<CacheCoordinator::ImageTaken> CacheCoordinator::TakeImage(
    std::span<const BlockTable> tables, std::int32_t num_tokens,
    std::span<const std::vector<ImageSlot>> host_cached_slots) {
    for (std::size_t i = 0; i < host_cached_slots.size(); ++i) {
        for (const ImageSlot& slot : host_cached_slots[i]) {
            _assert(slot.block && store_.HostPool() != nullptr && slot.block.IsOwnedBy(*store_.HostPool()),
                    "a Host-cached snapshot slot must carry its Host L2 block");
        }
    }
    std::optional<SnapshotPoolPlan> plan = planSnapshotPool(tables, num_tokens, host_cached_slots);
    if (!plan) {
        return std::nullopt;
    }
    const bool allow_reserved_parents = store_.UsesUnifiedHostSnapshotPool();
    if (allow_reserved_parents && !plan->host_victims.empty()) {
        BlockPool& host_pool = *store_.HostPool();
        for (const auto& [group_id, location] : plan->host_victims) {
            if (store_.Groups()[group_id].Index().Contains(host_pool, location)) {
                FatalCheck(evictor_.EvictHostCachedBlock(group_id, location, &CacheEvictor::HostEvictionStats::lru),
                           "planned unified snapshot Host victim became pinned");
            }
        }
    }

    ImageTaken image;
    image.image.tables.reserve(store_.Groups().size());
    std::size_t total_retained_host_pages = 0;
    for (std::size_t i = 0; i < store_.Groups().size(); ++i) {
        if (store_.IsHostPrimary(i)) {
            total_retained_host_pages += static_cast<std::size_t>(plan->spans[i].num_blocks);
        }
    }
    image.image.retained_host_pages.reserve(total_retained_host_pages);
    for (std::size_t i = 0; i < store_.Groups().size(); ++i) {
        if (store_.IsHostPrimary(i)) {
            ImageTable shape{
                .num_blocks = plan->spans[i].num_blocks,
                .reclaimed_prefix_blocks = std::min(tables[i].ReclaimedPrefixBlocks(), plan->spans[i].num_blocks),
                .available_tokens = plan->spans[i].available_tokens,
                .slots = {},
            };
            const std::span<const CacheBlockRef> blocks = tables[i].Blocks();
            shape.slots.reserve(static_cast<std::size_t>(plan->spans[i].num_blocks));
            auto& retained = image.image.retained_host_pages;
            for (std::int32_t slot = 0; slot < plan->spans[i].num_blocks; ++slot) {
                const CacheBlockRef& block = blocks[static_cast<std::size_t>(slot)];
                if (!block) {
                    continue;
                }
                shape.slots.push_back(ImageSlot{.slot_index = slot, .block = block});
                retained.emplace_back(store_.HostActiveParentGauge(), block);
            }
            image.image.tables.push_back(std::move(shape));
            continue;
        }
        ImageTable shape{
            .num_blocks = plan->spans[i].num_blocks,
            .reclaimed_prefix_blocks = std::min(tables[i].ReclaimedPrefixBlocks(), plan->spans[i].num_blocks),
            .available_tokens = plan->spans[i].available_tokens,
            .slots = host_cached_slots[i],
        };
        std::vector<CacheBlockRef> snapshot_blocks = store_.SnapshotPool()->AcquireBlocksInBuckets(
            store_.Groups()[i].Id(), plan->private_buckets[i], allow_reserved_parents);
        FatalCheck(snapshot_blocks.size() == plan->private_buckets[i].size(),
                   "snapshot pool no longer fits a probed image");
        for (std::size_t j = 0; j < snapshot_blocks.size(); ++j) {
            const CacheBlockRef& source = tables[i].Blocks()[static_cast<std::size_t>(plan->private_slots[i][j])];
            image.store_pairs.push_back(BlockTransfer{
                .group_id = store_.Groups()[i].Id(),
                .source = source,
                .destination = snapshot_blocks[j],
            });
            shape.slots.push_back(
                ImageSlot{.slot_index = plan->private_slots[i][j], .block = std::move(snapshot_blocks[j])});
        }
        std::ranges::sort(shape.slots, {}, &ImageSlot::slot_index);
        image.image.tables.push_back(std::move(shape));
    }
    return image;
}

std::optional<CacheCoordinator::UnifiedImageTaken> CacheCoordinator::TakeUnifiedHostImage(
    std::span<const BlockTable> tables, std::int32_t num_tokens,
    std::span<const std::vector<ImageSlot>> already_host_cached_slots, std::span<const std::uint32_t> l2_group_ids,
    std::span<const std::int32_t> l2_buckets, std::span<const ImageSlot> l2_slots) {
    _assert(store_.UsesUnifiedHostSnapshotPool(), "TakeUnifiedHostImage requires unified HostPool snapshots");
    _assert(already_host_cached_slots.size() == store_.Groups().size(), "host slots/groups size mismatch");
    _assert(l2_group_ids.size() == l2_buckets.size() && l2_group_ids.size() == l2_slots.size(),
            "L2 rows/buckets/slots size mismatch");
    BlockPool& host_pool = *store_.HostPool();
    for (std::size_t i = 0; i < already_host_cached_slots.size(); ++i) {
        for (const ImageSlot& slot : already_host_cached_slots[i]) {
            _assert(slot.block && slot.block.IsOwnedBy(host_pool),
                    "a Host-cached snapshot slot must carry its Host L2 block");
        }
    }

    // Build the joint view (already Host-cached slots + planned L2 boundary
    // slots) so planSnapshotPool prices L2 + private_tail in a single pass.
    std::vector<std::vector<ImageSlot>> host_served_slots(already_host_cached_slots.begin(),
                                                          already_host_cached_slots.end());
    std::vector<BlockPlacementDemand> extra = EmptyBlockDemands(store_);
    for (std::size_t r = 0; r < l2_group_ids.size(); ++r) {
        const std::uint32_t g = l2_group_ids[r];
        _assert(g < store_.Groups().size() && !store_.IsHostPrimary(g),
                "L2 boundary row must belong to a Device-primary group");
        ++extra[g].blocks_by_bucket[static_cast<std::size_t>(l2_buckets[r])];
        host_served_slots[g].push_back(l2_slots[r]);
    }

    std::optional<SnapshotPoolPlan> plan = planSnapshotPool(tables, num_tokens, host_served_slots, extra);
    if (!plan) {
        return std::nullopt;
    }

    // Evict all planned cold HostPool victims ONCE for both L2 and private tail.
    for (const auto& [group_id, location] : plan->host_victims) {
        if (store_.Groups()[group_id].Index().Contains(host_pool, location)) {
            FatalCheck(evictor_.EvictHostCachedBlock(group_id, location, &CacheEvictor::HostEvictionStats::lru),
                       "planned unified snapshot Host victim became pinned");
        }
    }

    UnifiedImageTaken taken;
    taken.l2_blocks.resize(l2_group_ids.size());
    taken.image.image.tables.reserve(store_.Groups().size());
    std::size_t total_retained_host_pages = 0;
    for (std::size_t i = 0; i < store_.Groups().size(); ++i) {
        if (store_.IsHostPrimary(i)) {
            total_retained_host_pages += static_cast<std::size_t>(plan->spans[i].num_blocks);
        }
    }
    taken.image.image.retained_host_pages.reserve(total_retained_host_pages);

    for (std::size_t i = 0; i < store_.Groups().size(); ++i) {
        if (store_.IsHostPrimary(i)) {
            ImageTable shape{
                .num_blocks = plan->spans[i].num_blocks,
                .reclaimed_prefix_blocks = std::min(tables[i].ReclaimedPrefixBlocks(), plan->spans[i].num_blocks),
                .available_tokens = plan->spans[i].available_tokens,
                .slots = {},
            };
            const std::span<const CacheBlockRef> blocks = tables[i].Blocks();
            shape.slots.reserve(static_cast<std::size_t>(plan->spans[i].num_blocks));
            auto& retained = taken.image.image.retained_host_pages;
            for (std::int32_t slot = 0; slot < plan->spans[i].num_blocks; ++slot) {
                const CacheBlockRef& block = blocks[static_cast<std::size_t>(slot)];
                if (!block) {
                    continue;
                }
                shape.slots.push_back(ImageSlot{.slot_index = slot, .block = block});
                retained.emplace_back(store_.HostActiveParentGauge(), block);
            }
            taken.image.image.tables.push_back(std::move(shape));
            continue;
        }

        // Acquire this group's L2 rows and private tail rows together from the
        // single prepared HostPool state so L2 cannot steal a parent needed by
        // the private tail.
        std::vector<std::size_t> group_l2_rows;
        std::vector<std::int32_t> combined_buckets;
        for (std::size_t r = 0; r < l2_group_ids.size(); ++r) {
            if (l2_group_ids[r] == i) {
                group_l2_rows.push_back(r);
                combined_buckets.push_back(l2_buckets[r]);
            }
        }
        const std::size_t num_l2 = group_l2_rows.size();
        combined_buckets.insert(combined_buckets.end(), plan->private_buckets[i].begin(),
                                plan->private_buckets[i].end());

        std::vector<CacheBlockRef> acquired = host_pool.AcquireBlocksInBuckets(
            store_.Groups()[i].Id(), combined_buckets, /*allow_reserved_parents=*/true);
        FatalCheck(acquired.size() == combined_buckets.size(), "unified HostPool no longer fits a probed image");

        ImageTable shape{
            .num_blocks = plan->spans[i].num_blocks,
            .reclaimed_prefix_blocks = std::min(tables[i].ReclaimedPrefixBlocks(), plan->spans[i].num_blocks),
            .available_tokens = plan->spans[i].available_tokens,
            .slots = already_host_cached_slots[i],
        };
        shape.slots.reserve(shape.slots.size() + combined_buckets.size());
        for (std::size_t k = 0; k < num_l2; ++k) {
            const std::size_t r = group_l2_rows[k];
            taken.l2_blocks[r] = acquired[k];
            ImageSlot l2_slot = l2_slots[r];
            l2_slot.block = std::move(acquired[k]);
            shape.slots.push_back(std::move(l2_slot));
        }
        for (std::size_t j = 0; j < plan->private_buckets[i].size(); ++j) {
            const CacheBlockRef& source = tables[i].Blocks()[static_cast<std::size_t>(plan->private_slots[i][j])];
            CacheBlockRef& dst = acquired[num_l2 + j];
            taken.image.store_pairs.push_back(BlockTransfer{
                .group_id = store_.Groups()[i].Id(),
                .source = source,
                .destination = dst,
            });
            shape.slots.push_back(ImageSlot{.slot_index = plan->private_slots[i][j], .block = std::move(dst)});
        }
        std::ranges::sort(shape.slots, {}, &ImageSlot::slot_index);
        taken.image.image.tables.push_back(std::move(shape));
    }
    return taken;
}

void CacheCoordinator::CacheDeviceBlock(CacheBlockRef& block_ref, const CacheKey& key, std::int32_t logical_block_index,
                                        CacheBoundaryKind boundary_kind, std::uint64_t access_epoch) {
    _assert(static_cast<bool>(block_ref), "CacheDeviceBlock requires a destination block");
    _assert(key.group_id < store_.Groups().size(), "CacheDeviceBlock group id out of range");
    std::vector<std::pair<CacheKey, CacheBlockRef>> newly_cached;
    // The entry holds the node of its hash. The node the restored entry was
    // published under is gone when no tier held the hash meanwhile; then the
    // entry starts one without a parent, until a publication through its hash
    // gives it its boundary (and, past page 0, links it).
    store_.Groups()[key.group_id].Index().Register(store_.DevicePool(), block_ref, key, access_epoch,
                                                   logical_block_index, boundary_kind, &newly_cached,
                                                   SessionForAccess(access_epoch));
    if (GroupIsState(key.group_id)) {
        BoundaryTree::Node* node = store_.Boundaries().Find(key.content_hash);
        _assert(node != nullptr, "an indexed checkpoint has a tree node");
        node->latest_state_access_epoch = std::max(node->latest_state_access_epoch, access_epoch);
    }
    if (!store_.MutationSink()) {
        return;
    }
    for (const auto& [cached_key, cached_block] : newly_cached) {
        (void)cached_block;
        store_.MutationSink()(cached_key, CacheMutation::kStored);
    }
}

std::unique_ptr<PrefixMatcher> MakePrefixMatcher(const CacheGroupSpec& spec) {
    switch (spec.attn_kind) {
        case AttnKind::kFull:
            _assert(spec.block_granularity > 0, "group block_granularity must be > 0");
            return std::make_unique<FullAttnMatcher>();
        case AttnKind::kState:
            _assert(spec.block_granularity == 0, "a State group has no token span");
            return std::make_unique<StateMatcher>();
        case AttnKind::kSlidingWindow:
            _assert(spec.block_granularity > 0, "group block_granularity must be > 0");
            _assert(spec.sliding_window > 0, "sliding window group requires a positive window");
            return std::make_unique<SwaMatcher>(spec.block_granularity, spec.sliding_window, spec.sink_tokens);
        default:
            FatalCheck(false, "unknown AttnKind in coordinator group spec");
            return nullptr;
    }
}

CacheCoordinator MakeCoordinator(std::span<const CacheGroupSpec> specs, std::int32_t prefix_granularity,
                                 BlockPool& pool, bool enable_l3_storage, BlockPool* host_pool, BlockPool* disk_pool,
                                 BlockPool* snapshot_pool, bool stream_device_cache_to_host, bool write_back_evictions,
                                 std::int64_t checkpoint_retention_requests,
                                 std::int32_t checkpoint_retention_leaf_distance, bool use_pinned_entry_bound,
                                 bool host_l2_enabled) {
    _assert(!specs.empty(), "MakeCoordinator requires at least one spec");
    _assert(prefix_granularity > 0, "prefix_granularity must be > 0");
    _assert(specs.size() <= static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()),
            "number of cache groups exceeds int32 range");
    std::vector<CacheGroup> groups;
    groups.reserve(specs.size());
    for (std::size_t i = 0; i < specs.size(); ++i) {
        const CacheGroupSpec& spec = specs[i];
        const std::uint32_t group_id = static_cast<std::uint32_t>(i);
        _assert(spec.cache_blocks_per_lcm_block > 0, "cache_blocks_per_lcm_block must be > 0");
        if (spec.attn_kind == AttnKind::kState) {
            _assert(spec.block_granularity == 0, "a State group has no token span");
        } else {
            _assert(spec.block_granularity > 0 && prefix_granularity % spec.block_granularity == 0,
                    "group block_granularity must be a positive divisor of the prefix granularity");
        }
        std::int32_t sink_blocks = 0;
        if (spec.sink_tokens > 0) {
            _assert(spec.attn_kind == AttnKind::kSlidingWindow && !spec.replayable,
                    "only a cached sliding-window group keeps a sink");
            // A window of at least a prefix page needs every block of a tail,
            // so a tail in the sink's page holds the sink blocks as well.
            _assert(spec.sliding_window >= prefix_granularity, "a sink group's window must cover a prefix page");
            sink_blocks = spec.sink_tokens / spec.block_granularity + (spec.sink_tokens % spec.block_granularity != 0);
        }
        auto allocator =
            std::make_unique<GroupAllocator>(spec.cache_blocks_per_lcm_block, group_id, spec.shard_count, sink_blocks);
        groups.emplace_back(spec, std::move(allocator), MakePrefixMatcher(spec));
    }
    return CacheCoordinator{std::move(groups),
                            prefix_granularity,
                            pool,
                            enable_l3_storage,
                            host_pool,
                            disk_pool,
                            snapshot_pool,
                            stream_device_cache_to_host,
                            write_back_evictions,
                            checkpoint_retention_requests,
                            checkpoint_retention_leaf_distance,
                            use_pinned_entry_bound,
                            host_l2_enabled};
}

}  // namespace tokenspeed
