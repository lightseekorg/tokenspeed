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

#include <algorithm>
#include <cstdint>
#include <optional>
#include <span>
#include <unordered_set>
#include <vector>

#include "cache/coordinator/cache_store.h"

namespace tokenspeed {
struct RecoveryDependency {
    CacheKey key;
    CacheTier tier{CacheTier::kDevice};
};
struct RecoveryRoute {
    std::int32_t split_tokens;
    bool device_tail;
    bool device_only;
    std::vector<RecoveryDependency> dependencies;
};
struct RecoveryRange {
    std::size_t group;
    std::int32_t first;
    std::int32_t past_end;
    CacheTier tier;
};
struct RecoveryRanges {
    std::int32_t split_tokens;
    bool device_tail;
    bool device_only;
    std::vector<RecoveryRange> dependencies;
};

// The matcher and persistent index use the same route rules. FirstMissing
// returns past_end when the entire block interval is present. State is [0,1).
// A range summary can answer without materializing any individual keys.
template <typename FirstMissing>
std::optional<RecoveryRanges> ResolveRecoveryRanges(const CacheStore& store, std::int32_t tokens, bool allow_host,
                                                    bool include_state, const FirstMissing& first_missing) {
    const bool has_host_primary = store.HasHostPrimaryGroups();
    const auto page = store.PrefixGranularity();
    const auto tail = tokens % page;
    const auto full = tokens - tail;
    auto split = full;
    for (auto i : store.RoutingHistoryGroups()) {
        if (has_host_primary && store.IsHostPrimary(i)) continue;
        const auto grain = store.Geometry()[i].BlockGranularity();
        const auto missing = first_missing(i, 0, split / grain, CacheTier::kDevice);
        const auto at = std::int64_t{missing} * grain;
        split = static_cast<std::int32_t>(at - at % page);
    }
    for (auto i : store.MatchOrder()) {
        if (store.GroupIsState(i) || (has_host_primary && store.IsHostPrimary(i)) ||
            store.Groups()[i].Matcher().IsPrefixClosed())
            continue;
        const auto window = store.SlidingWindowBlocks(static_cast<std::int32_t>(i), tokens);
        const auto grain = store.Geometry()[i].BlockGranularity();
        for (auto range : {store.SinkBlocksBelow(static_cast<std::int32_t>(i), window), window}) {
            const auto end = std::min(range.past_end, split / grain);
            if (range.first >= end) continue;
            const auto missing = first_missing(i, range.first, end, CacheTier::kDevice);
            if (missing < end) {
                const auto at = std::int64_t{missing} * grain;
                split = static_cast<std::int32_t>(at - at % page);
            }
        }
    }
    bool device_tail = split == full;
    if (tail > 0 && device_tail) {
        for (auto i : store.MatchOrder()) {
            if (store.GroupIsState(i) || (has_host_primary && store.IsHostPrimary(i))) continue;
            const auto base = full / store.Geometry()[i].BlockGranularity();
            const auto first = base + store.FirstTailBlockNeeded(static_cast<std::int32_t>(i), tail);
            const auto end = base + store.TailBlocksFor(static_cast<std::int32_t>(i), tail);
            device_tail = device_tail && first_missing(i, first, end, CacheTier::kDevice) == end;
        }
    }
    RecoveryRanges result{split, device_tail, true, {}};
    const auto add = [&](std::size_t group, std::int32_t first, std::int32_t end, CacheTier tier) {
        if (first >= end) return true;
        if ((tier == CacheTier::kHost && !allow_host) || first_missing(group, first, end, tier) != end) return false;
        result.dependencies.push_back({group, first, end, tier});
        result.device_only = result.device_only && tier == CacheTier::kDevice;
        return true;
    };
    for (auto i : store.MatchOrder()) {
        if (store.GroupIsState(i)) {
            if (include_state &&
                !add(i, 0, 1, first_missing(i, 0, 1, CacheTier::kDevice) == 1 ? CacheTier::kDevice : CacheTier::kHost))
                return std::nullopt;
            continue;
        }
        const auto grain = store.Geometry()[i].BlockGranularity();
        const auto window = store.Groups()[i].Matcher().IsPrefixClosed()
                                ? CacheStore::BlockRange{0, tokens / grain + (tokens % grain != 0)}
                                : store.SlidingWindowBlocks(static_cast<std::int32_t>(i), tokens);
        if (has_host_primary && store.IsHostPrimary(i)) [[unlikely]] {
            // Host-primary groups live directly on HostPool; they never spill
            // from Device or require LoadBack, so do not gate on allow_host or
            // clear result.device_only.
            for (auto range : {store.SinkBlocksBelow(static_cast<std::int32_t>(i), window), window}) {
                if (range.first >= range.past_end) continue;
                if (first_missing(i, range.first, range.past_end, CacheTier::kHost) != range.past_end) {
                    return std::nullopt;
                }
                result.dependencies.push_back({i, range.first, range.past_end, CacheTier::kHost});
            }
            continue;
        }
        for (auto range : {store.SinkBlocksBelow(static_cast<std::int32_t>(i), window), window}) {
            if (!add(i, range.first, std::min(range.past_end, split / grain), CacheTier::kDevice) ||
                !add(i, std::max(range.first, split / grain), std::min(range.past_end, full / grain),
                     CacheTier::kHost) ||
                !add(i, std::max(range.first, full / grain), range.past_end,
                     device_tail ? CacheTier::kDevice : CacheTier::kHost))
                return std::nullopt;
        }
    }
    return result;
}

template <typename Contains>
std::optional<RecoveryRoute> ResolveRecoveryRoute(const CacheStore& store, std::span<const ContentHash> prefix_hashes,
                                                  const ContentHash& hash, std::int32_t tokens, bool allow_host,
                                                  bool include_state, const Contains& contains) {
    const auto full_pages = tokens / store.PrefixGranularity();
    const auto key_at = [&](std::size_t group, std::int32_t block) {
        if (store.GroupIsState(group))
            return CacheKey{.group_id = static_cast<std::uint32_t>(group), .content_hash = hash};
        const auto per_page = store.BlocksPerBoundary(static_cast<std::int32_t>(group));
        const auto page_index = block / per_page;
        return CacheKey{
            .group_id = static_cast<std::uint32_t>(group),
            .content_hash = page_index < full_pages ? prefix_hashes[static_cast<std::size_t>(page_index)] : hash,
            .page_offset = block % per_page};
    };
    const auto ranges =
        ResolveRecoveryRanges(store, tokens, allow_host, include_state,
                              [&](std::size_t group, std::int32_t first, std::int32_t end, CacheTier tier) {
                                  while (first < end && contains(key_at(group, first), tier)) ++first;
                                  return first;
                              });
    if (!ranges) return std::nullopt;
    RecoveryRoute result{ranges->split_tokens, ranges->device_tail, ranges->device_only, {}};
    for (const auto& range : ranges->dependencies)
        for (auto b = range.first; b < range.past_end; ++b)
            result.dependencies.push_back({key_at(range.group, b), range.tier});
    return result;
}

// Lightweight on-demand residency overlay used only on rare cold paths
// (PlanTieredCompaction, fitDeviceCapacityFallback, Disk-eviction Minimize
// restoration, and unit tests).
struct RecoveryOverlay {
    std::unordered_set<CacheKey, CacheKeyHash> added_dev;
    std::unordered_set<CacheKey, CacheKeyHash> removed_dev;
    std::unordered_set<CacheKey, CacheKeyHash> added_host;
    std::unordered_set<CacheKey, CacheKeyHash> removed_host;
    std::unordered_set<CacheKey, CacheKeyHash> removed_disk;
};

struct BoundaryRecoveryResult {
    bool ready{false};
    bool device_ready{false};
    bool pending{false};
    bool disk_recoverable{false};
    bool has_host_dep{false};
    double disk_read_cost{0.0};
    bool Available() const noexcept { return ready || pending || disk_recoverable; }
};

// Stateless on-demand recovery route check directly over BoundaryTree + live CacheStore indexes.
// Replaces persistent RecoveryIndex segment trees on cold paths without holding any per-block state.
inline BoundaryRecoveryResult ResolveBoundaryRecovery(const CacheStore& store, const BoundaryTree::Node& node,
                                                      const RecoveryOverlay* overlay = nullptr) {
    BoundaryRecoveryResult out;
    if (node.boundary_tokens <= 0) return out;

    const std::int32_t page = store.PrefixGranularity();
    const std::int32_t tokens = node.boundary_tokens;
    const std::int32_t tail = tokens % page;
    const std::int32_t full_pages = tokens / page;

    // Walk up BoundaryTree to assemble full-page prefix hashes in ascending order.
    std::vector<ContentHash> prefix_hashes;
    prefix_hashes.reserve(static_cast<std::size_t>(full_pages));
    const BoundaryTree::Node* cur = (tail > 0) ? node.parent : &node;
    while (cur != nullptr) {
        if (cur->tail_tokens == 0) prefix_hashes.push_back(cur->hash);
        cur = cur->parent;
    }
    if (static_cast<std::int32_t>(prefix_hashes.size()) != full_pages) return out;
    std::reverse(prefix_hashes.begin(), prefix_hashes.end());

    const auto key_at = [&](std::size_t group, std::int32_t block) {
        if (store.GroupIsState(group)) {
            return CacheKey{.group_id = static_cast<std::uint32_t>(group), .content_hash = node.hash};
        }
        const auto per_page = store.BlocksPerBoundary(static_cast<std::int32_t>(group));
        const auto page_index = block / per_page;
        return CacheKey{
            .group_id = static_cast<std::uint32_t>(group),
            .content_hash = page_index < full_pages ? prefix_hashes[static_cast<std::size_t>(page_index)] : node.hash,
            .page_offset = block % per_page};
    };

    const auto dev_has = [&](const CacheKey& key) -> bool {
        if (overlay && overlay->removed_dev.contains(key)) return false;
        if (overlay && overlay->added_dev.contains(key)) return true;
        return store.Groups()[key.group_id].Index().Contains(store.DevicePool(), key);
    };
    const auto host_has = [&](const CacheKey& key) -> bool {
        if (overlay && overlay->removed_host.contains(key)) return false;
        if (overlay && overlay->added_host.contains(key)) return true;
        return store.HostPool() != nullptr && store.Groups()[key.group_id].Index().Contains(*store.HostPool(), key);
    };
    const auto disk_has = [&](const CacheKey& key) -> bool {
        if (overlay && overlay->removed_disk.contains(key)) return false;
        return store.DiskPool() != nullptr && store.Groups()[key.group_id].Index().Contains(*store.DiskPool(), key);
    };

    auto eval = [&](bool include_promise, bool include_disk) {
        return ResolveRecoveryRanges(
            store, tokens, /*allow_host=*/store.HostPool() != nullptr || store.DiskPool() != nullptr,
            /*include_state=*/true, [&](std::size_t group, std::int32_t first, std::int32_t end, CacheTier tier) {
                while (first < end) {
                    const CacheKey key = key_at(group, first);
                    bool ok = false;
                    if (tier == CacheTier::kDevice) {
                        ok = dev_has(key);
                    } else {
                        ok = host_has(key) || (include_promise && store.HasReservedHostKey(key)) ||
                             (include_disk && disk_has(key));
                    }
                    if (!ok) break;
                    ++first;
                }
                return first;
            });
    };

    auto route = eval(/*include_promise=*/false, /*include_disk=*/false);
    out.ready = route.has_value();
    out.device_ready = route && route->device_only;
    bool used_promise = false;
    bool used_disk = false;
    if (!route) {
        route = eval(/*include_promise=*/true, /*include_disk=*/false);
        used_promise = route.has_value();
    }
    if (!route && store.DiskPool() != nullptr) {
        route = eval(/*include_promise=*/false, /*include_disk=*/true);
        used_disk = route.has_value();
    }
    if (!route && store.DiskPool() != nullptr) {
        route = eval(/*include_promise=*/true, /*include_disk=*/true);
        if (route) {
            used_promise = true;
            used_disk = true;
        }
    }
    out.pending = !out.ready && used_promise;
    if (!route) return out;

    const bool has_host_primary = store.HasHostPrimaryGroups();
    for (const auto& dep : route->dependencies) {
        if (dep.tier == CacheTier::kDevice || (has_host_primary && store.IsHostPrimary(dep.group))) continue;
        for (std::int32_t b = dep.first; b < dep.past_end; ++b) {
            const CacheKey key = key_at(dep.group, b);
            if (host_has(key) || (used_promise && store.HasReservedHostKey(key))) {
                out.has_host_dep = true;
            } else if (used_disk && disk_has(key)) {
                out.disk_recoverable = true;
                if (store.UsesGds() && dep.group < store.EvictionConfig().disk_block_costs.size()) {
                    out.disk_read_cost += store.EvictionConfig().disk_block_costs[dep.group];
                }
            }
        }
    }
    return out;
}

inline BoundaryRecoveryResult ResolveBoundaryRecovery(const CacheStore& store, const ContentHash& hash,
                                                      const RecoveryOverlay* overlay = nullptr) {
    const auto* node = store.Boundaries().Find(hash);
    if (!node) return {};
    return ResolveBoundaryRecovery(store, *node, overlay);
}

// Verifies whether removing a single Device KV copy at `key` keeps every currently
// available checkpoint in its BoundaryTree subtree available.
inline bool CanRemoveDeviceCopyOnBoundaryTree(const CacheStore& store, const CacheKey& key) {
    const auto* root = store.Boundaries().Find(key.content_hash);
    if (!root) return true;
    RecoveryOverlay overlay;
    overlay.removed_dev.insert(key);
    std::vector<const BoundaryTree::Node*> stack{root};
    while (!stack.empty()) {
        const BoundaryTree::Node* n = stack.back();
        stack.pop_back();
        if (store.Checkpoints().Contains(n->hash)) {
            const auto before = ResolveBoundaryRecovery(store, *n);
            if (before.Available()) {
                const auto after = ResolveBoundaryRecovery(store, *n, &overlay);
                if (!after.Available()) return false;
            }
        }
        for (const BoundaryTree::Node* child = n->first_child; child != nullptr; child = child->next_sibling) {
            if (child->HasCheckpointBoundaryInSubtree()) stack.push_back(child);
        }
    }
    return true;
}
}  // namespace tokenspeed
