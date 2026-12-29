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
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "cache_test_access.h"
#include "integration_test_helper.h"

namespace tokenspeed::test {
namespace detail {

inline void CheckBlockPoolInvariants(const BlockPool& pool, const char* name, std::size_t base_groups,
                                     std::vector<std::string>& violations) {
    const std::size_t num_groups =
        pool.HostTails() ? std::max(base_groups, static_cast<std::size_t>(pool.HostTails()->SpillGroupId()) + 1)
                         : base_groups;
    std::vector<std::vector<std::int64_t>> free_by_bucket(num_groups);
    std::vector<std::int32_t> min_occupancy(num_groups, 0);
    for (std::size_t g = 0; g < num_groups; ++g) {
        const auto gid = static_cast<std::uint32_t>(g);
        const auto buckets = pool.FreeSlotsByBucket(gid).size();
        free_by_bucket[g].assign(buckets, 0);
        min_occupancy[g] = pool.Packing(gid);
    }

    std::int32_t empty_parents = 0;
    const std::int32_t total_parents = pool.NumLcmBlocks();
    for (std::int32_t id = 1; id <= total_parents; ++id) {
        const std::optional<std::uint32_t> bound = pool.BoundGroup(id);
        const std::int32_t occupied = pool.OccupiedCount(id);
        if (occupied == 0) {
            if (bound.has_value()) {
                violations.push_back(std::string{name} + ": empty parent " + std::to_string(id) + " remains bound");
            }
            ++empty_parents;
            continue;
        }
        if (!bound.has_value() || *bound >= num_groups) {
            violations.push_back(std::string{name} + ": occupied parent " + std::to_string(id) + " has invalid group");
            continue;
        }
        const std::uint32_t gid = *bound;
        const std::int32_t packing = pool.Packing(gid);
        const std::size_t buckets = free_by_bucket[gid].size();
        std::int32_t bit_occupied = 0;
        for (std::int32_t slot = 0; slot < packing; ++slot) {
            if (pool.IsOccupied(CacheBlockLocation{id, slot})) {
                ++bit_occupied;
            } else if (buckets > 0) {
                ++free_by_bucket[gid][static_cast<std::size_t>(slot) % buckets];
            }
        }
        if (bit_occupied != occupied) {
            violations.push_back(std::string{name} + ": parent " + std::to_string(id) + " occupancy count drifted");
        }
        min_occupancy[gid] = std::min(min_occupancy[gid], occupied);
    }

    if (empty_parents != pool.NumEmptyLcmBlocks()) {
        violations.push_back(std::string{name} + ": empty parent count drifted");
    }
    for (std::size_t g = 0; g < num_groups; ++g) {
        const auto gid = static_cast<std::uint32_t>(g);
        if (free_by_bucket[g].empty()) {
            continue;
        }
        const std::span<const std::int64_t> actual_buckets = pool.FreeSlotsByBucket(gid);
        if (!std::ranges::equal(actual_buckets, free_by_bucket[g])) {
            violations.push_back(std::string{name} + " group " + std::to_string(g) + ": free_slots_by_bucket drifted");
        }
        std::int64_t free_sum = 0;
        for (const std::int64_t n : free_by_bucket[g]) {
            free_sum += n;
        }
        if (pool.NumFreeSlots(gid) != free_sum) {
            violations.push_back(std::string{name} + " group " + std::to_string(g) + ": NumFreeSlots drifted");
        }
        if (pool.MinimumParentOccupancy(gid) != min_occupancy[g]) {
            violations.push_back(std::string{name} + " group " + std::to_string(g) +
                                 ": MinimumParentOccupancy drifted");
        }
    }
}

inline void CheckActiveParentsInvariants(const ActiveParents& active, const BlockPool& pool, const char* name,
                                         std::vector<std::string>& violations) {
    std::int32_t expected_active = 0;
    for (std::int32_t i = 0; i < pool.NumLcmBlocks(); ++i) {
        if (active.IsActive(i + 1)) {
            ++expected_active;
        }
    }
    if (expected_active != active.Count()) {
        violations.push_back(std::string{name} + ": ActiveParents::Count drifted");
    }
}

inline void CheckCheckpointTreeDistances(const CacheCoordinator& coordinator, std::vector<std::string>& violations) {
    const CheckpointTree& checkpoints = coordinator.Checkpoints();
    const BoundaryTree& boundaries = coordinator.Store().Boundaries();
    const std::vector<CheckpointTree::RecoveryPoint> points = checkpoints.RecoveryPoints();
    if (points.empty()) {
        return;
    }

    struct Info {
        std::optional<ContentHash> parent;
        std::vector<ContentHash> children;
        CheckpointTree::Residency residency{};
        bool present{false};
        std::uint64_t epoch{0};
        std::int32_t distance{0};
        std::uint32_t branches{0};
        std::uint8_t value{0};
        bool computed{false};
    };

    std::unordered_map<ContentHash, Info> nodes;
    nodes.reserve(points.size());
    for (const auto& point : points) {
        const BoundaryTree::Node* bnode = boundaries.Find(point.hash);
        const std::optional<CheckpointTree::Checkpoint> ckpt = checkpoints.CheckpointOf(point.hash);
        if (bnode == nullptr || !ckpt.has_value()) {
            violations.push_back("checkpoint missing boundary or metadata: " + point.hash.ToString());
            continue;
        }
        const CheckpointTree::Residency residency = boundaries.CheckpointResidency(*bnode);
        const bool present = std::ranges::any_of(residency.complete, std::identity{}) || residency.pending_host_store;
        nodes.emplace(
            point.hash,
            Info{.parent = point.parent, .residency = residency, .present = present, .epoch = ckpt->access_epoch});
    }
    for (const auto& point : points) {
        if (point.parent && nodes.contains(*point.parent)) {
            nodes[*point.parent].children.push_back(point.hash);
        }
    }

    const auto anchor_epoch = [&](const ContentHash& hash) -> std::optional<std::uint64_t> {
        std::optional<ContentHash> cur = nodes.at(hash).parent;
        while (cur && nodes.contains(*cur)) {
            const Info& info = nodes.at(*cur);
            if (info.present) {
                return info.epoch;
            }
            cur = info.parent;
        }
        return std::nullopt;
    };

    std::function<std::uint8_t(const ContentHash&)> eval = [&](const ContentHash& hash) -> std::uint8_t {
        Info& info = nodes.at(hash);
        if (info.computed) {
            return info.value;
        }
        std::uint8_t smallest = 0;
        std::uint32_t branches = 0;
        for (const ContentHash& child : info.children) {
            const std::uint8_t child_val = eval(child);
            if (child_val == 0) {
                continue;
            }
            ++branches;
            if (smallest == 0 || child_val < smallest) {
                smallest = child_val;
            }
        }
        info.branches = branches;
        info.distance = smallest == 0 ? 0 : static_cast<std::int32_t>(smallest) - 1;
        if (!info.present) {
            info.value = smallest;
        } else {
            const std::optional<std::uint64_t> anchor = anchor_epoch(hash);
            const std::int32_t seen = info.distance + (!anchor || *anchor != info.epoch ? 1 : 0);
            info.value = static_cast<std::uint8_t>(std::min(CheckpointTree::kMaxDistance, seen) + 1);
        }
        info.computed = true;
        return info.value;
    };

    for (const auto& point : points) {
        if (nodes.contains(point.hash)) {
            eval(point.hash);
        }
    }

    const std::int32_t leaf_dist = checkpoints.LeafDistance();
    std::array<std::array<std::unordered_set<ContentHash>, CheckpointTree::kMaxDistance + 1>, kNumCacheTiers>
        expected_aged{};

    for (const auto& [hash, info] : nodes) {
        const std::optional<std::int32_t> actual_dist = checkpoints.Distance(hash);
        const std::optional<std::int32_t> expected_dist =
            info.present ? std::optional<std::int32_t>{info.distance} : std::nullopt;
        if (actual_dist != expected_dist) {
            violations.push_back("checkpoint distance drifted for " + hash.ToString());
        }
        const std::int32_t aged = info.branches == 1 && info.distance > leaf_dist ? info.distance : 0;
        for (const CacheTier tier : {CacheTier::kDevice, CacheTier::kHost, CacheTier::kDisk}) {
            const auto t = static_cast<std::size_t>(tier);
            const std::int32_t wanted = info.residency.complete[t] ? aged : 0;
            if (checkpoints.AgedDistance(hash, tier) != wanted) {
                violations.push_back("checkpoint aged distance drifted for " + hash.ToString() + " on tier " +
                                     std::to_string(t));
            }
            if (wanted > 0) {
                expected_aged[t][static_cast<std::size_t>(wanted)].insert(hash);
            }
        }
    }

    for (const CacheTier tier : {CacheTier::kDevice, CacheTier::kHost, CacheTier::kDisk}) {
        const auto t = static_cast<std::size_t>(tier);
        for (std::int32_t d = leaf_dist + 1; d <= CheckpointTree::kMaxDistance; ++d) {
            std::unordered_set<ContentHash> actual;
            checkpoints.ForEachAged(tier, d, [&](const ContentHash& h) { actual.insert(h); });
            if (actual != expected_aged[t][static_cast<std::size_t>(d)]) {
                violations.push_back("checkpoint aged bucket drifted on tier " + std::to_string(t) + " dist " +
                                     std::to_string(d));
            }
        }
    }
}

}  // namespace detail

inline std::vector<std::string> SchedulerInvariantViolations(const Scheduler& scheduler) {
    const CacheCoordinator& coordinator = SchedulerTestAccess::Coordinator(scheduler);
    const CacheStore& store = coordinator.Store();
    std::vector<std::string> violations = CacheCoordinatorTestAccess::BoundaryTreeMismatches(coordinator);

    const std::array<const BlockPool*, 4> all_pools{&store.DevicePool(), store.HostPool(), store.DiskPool(),
                                                    store.SnapshotPool()};
    const std::array<const char*, 4> pool_names{"Device", "Host", "Disk", "Snapshot"};
    for (std::size_t i = 0; i < all_pools.size(); ++i) {
        if (all_pools[i] != nullptr && !(i == 3 && all_pools[i] == store.HostPool())) {
            detail::CheckBlockPoolInvariants(*all_pools[i], pool_names[i], store.Groups().size(), violations);
        }
    }

    for (std::size_t tier = 0; tier < 3; ++tier) {
        if (all_pools[tier] == nullptr) {
            continue;
        }
        const BlockPool& pool = *all_pools[tier];
        std::unordered_set<CacheBlockLocation, CacheBlockLocationHash> indexed_locations;
        std::int64_t indexed = 0;
        for (std::size_t group = 0; group < store.Groups().size(); ++group) {
            const PrefixCacheIndex& index = store.Groups()[group].Index();
            std::int32_t entries = 0;
            std::int32_t pinned = 0;
            index.ForEachEntry(pool, [&](const CacheKey& key, const PrefixCacheIndex::CachedBlockSnapshot& block) {
                ++entries;
                pinned += block.pinned ? 1 : 0;
                if (!pool.IsOccupied(block.location)) {
                    violations.push_back(std::string{pool_names[tier]} + " group " + std::to_string(group) +
                                         ": indexed entry points to unoccupied slot");
                }
                if (!indexed_locations.insert(block.location).second) {
                    violations.push_back(std::string{pool_names[tier]} + " group " + std::to_string(group) +
                                         ": duplicate index entry on slot");
                }
                if (store.LocationOf(pool, group, key) != std::optional<CacheBlockLocation>{block.location}) {
                    violations.push_back(std::string{pool_names[tier]} + " group " + std::to_string(group) +
                                         ": index key/location mapping drifted");
                }
            });
            const std::string where = std::string{pool_names[tier]} + " group " + std::to_string(group);
            if (pinned != index.NumPinnedEntries(pool)) {
                violations.push_back(where + ": pinned count drifted");
            }
            if (index.PotentiallyEvictableEntries(pool) < static_cast<std::size_t>(entries - pinned)) {
                violations.push_back(where + ": evictable bound below unpinned entries");
            }
            indexed += entries;
        }
        if (indexed > pool.NumOccupiedBlocks()) {
            violations.push_back(std::string{pool_names[tier]} + ": more indexed entries than occupied blocks");
        }
    }

    detail::CheckCheckpointTreeDistances(coordinator, violations);
    detail::CheckActiveParentsInvariants(store.ActiveParentGauge(), store.DevicePool(), "Device", violations);
    if (store.HostActiveParentGauge() != nullptr && store.HostPool() != nullptr) {
        detail::CheckActiveParentsInvariants(*store.HostActiveParentGauge(), *store.HostPool(), "Host", violations);
    }

    if (scheduler.ActiveLcmBlocks() + scheduler.EmptyLcmBlocks() > scheduler.TotalLcmBlocks()) {
        violations.push_back("active and empty parents exceed the Device pool");
    }
    if (store.HasHostPrimaryGroups() &&
        scheduler.HostPoolActiveBlocks() + scheduler.HostPoolFreeBlocks() > scheduler.HostPoolTotalBlocks()) {
        violations.push_back("active and empty parents exceed the Host pool");
    }
    return violations;
}

inline std::vector<std::string> ClearedCacheViolations(const Scheduler& scheduler) {
    const CacheCoordinator& coordinator = SchedulerTestAccess::Coordinator(scheduler);
    const CacheStore& store = coordinator.Store();
    std::vector<std::string> violations;
    const std::array<const BlockPool*, 4> pools{&store.DevicePool(), store.HostPool(), store.DiskPool(),
                                                store.SnapshotPool()};
    const std::array<const char*, 4> names{"Device", "Host", "Disk", "Snapshot"};
    for (std::size_t i = 0; i < pools.size(); ++i) {
        if (pools[i] != nullptr && pools[i]->NumOccupiedSlots() != 0) {
            violations.push_back(std::string{names[i]} + " pool holds " + std::to_string(pools[i]->NumOccupiedSlots()) +
                                 " slots");
        }
    }
    if (store.Boundaries().Size() != 0) {
        violations.push_back("boundary tree keeps " + std::to_string(store.Boundaries().Size()) + " nodes");
    }
    if (coordinator.Checkpoints().Size() != 0) {
        violations.push_back("checkpoint tree keeps " + std::to_string(coordinator.Checkpoints().Size()) + " nodes");
    }
    return violations;
}

}  // namespace tokenspeed::test
