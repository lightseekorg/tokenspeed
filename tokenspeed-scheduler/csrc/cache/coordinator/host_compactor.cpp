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

#include "cache/coordinator/host_compactor.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <ranges>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "cache/coordinator/shadow_occupancy.h"
#include "cache/core/block_pool.h"
#include "utils.h"

namespace tokenspeed {
namespace {

struct CompactionTableSlotRef {
    std::size_t target_idx{0};
    std::int32_t slot{0};
};

struct CompactionCopyInSlotRef {
    std::size_t target_idx{0};
    std::size_t copy_in_idx{0};
};

struct CompactionBlockOwners {
    CacheBlockRef sample_ref;
    std::vector<CompactionTableSlotRef> table_slots;
    std::vector<CompactionCopyInSlotRef> copy_in_slots;
};

using CompactionOwnerMap = std::unordered_map<CacheBlockLocation, CompactionBlockOwners, CacheBlockLocationHash>;
using ProtectedLocationSet = std::unordered_set<CacheBlockLocation, CacheBlockLocationHash>;

struct CompactionParentSummary {
    std::int32_t parent_id{0};
    std::int32_t pinned_count{0};
    bool movable{true};
    std::vector<CacheBlockLocation> movable_locations;
    std::vector<CacheBlockLocation> unpinned_locations;
    std::vector<std::vector<CacheBlockLocation>> free_by_bucket;
    std::vector<std::vector<CacheBlockLocation>> evictable_by_bucket;
};

struct PlannedHostMove {
    CacheBlockLocation src;
    CacheBlockLocation dst;
    std::size_t dst_parent_idx{0};
    bool dst_is_evictable{false};
};

struct PlannedHostVacate {
    std::size_t victim_idx{0};
    std::vector<PlannedHostMove> moves;
};

struct GroupCompactionPlan {
    std::size_t group_index{0};
    CompactionOwnerMap owners_by_loc;
    std::vector<CompactionParentSummary> parents;
    std::vector<PlannedHostVacate> vacates;
};

CompactionOwnerMap collectQuiescentOwners(const BlockPool& host_pool,
                                          std::span<const HostCompactor::Target> quiescent_targets,
                                          std::size_t group_index) {
    CompactionOwnerMap owners_by_loc;
    const auto record_owner = [&](const CacheBlockRef& block) -> CompactionBlockOwners* {
        if (!block || !block.IsOwnedBy(host_pool)) {
            return nullptr;
        }
        auto& owners = owners_by_loc[block->Location()];
        if (!owners.sample_ref) {
            owners.sample_ref = block;
        }
        return &owners;
    };
    for (std::size_t t = 0; t < quiescent_targets.size(); ++t) {
        const HostCompactor::Target& target = quiescent_targets[t];
        if (group_index < target.tables.size()) {
            const std::span<const CacheBlockRef> blocks = target.tables[group_index].Blocks();
            const std::int32_t num_blocks = target.tables[group_index].NumBlocks();
            for (std::int32_t slot = 0; slot < num_blocks; ++slot) {
                if (auto* owners = record_owner(blocks[static_cast<std::size_t>(slot)])) {
                    owners->table_slots.push_back(CompactionTableSlotRef{.target_idx = t, .slot = slot});
                }
            }
        }
        if (group_index < target.copy_in_blocks.size()) {
            const auto& copy_ins = target.copy_in_blocks[group_index];
            for (std::size_t ci = 0; ci < copy_ins.size(); ++ci) {
                if (auto* owners = record_owner(copy_ins[ci])) {
                    owners->copy_in_slots.push_back(CompactionCopyInSlotRef{.target_idx = t, .copy_in_idx = ci});
                }
            }
        }
    }
    return owners_by_loc;
}

// Removes all evictable slots of a wholly-evictable parent from `deferred_shadow`,
// keeping one slot in the bucket with the largest slack so the parent stays
// bound with (packing - 1) usable holes when the retraction reserve is depleted.
void removeEvictableKeepOne(ShadowOccupancy& deferred_shadow, std::uint32_t group_id, std::int32_t shard_count,
                            const BlockPlacementDemand& demand, std::span<const CacheBlockLocation> unpinned) {
    if (unpinned.empty()) {
        return;
    }
    std::size_t keep_idx = 0;
    if (shard_count > 1 && unpinned.size() > 1) {
        const std::span<const std::int64_t> holes = deferred_shadow.HolesByBucket(group_id);
        std::int64_t best_slack = std::numeric_limits<std::int64_t>::min();
        for (std::size_t i = 0; i < unpinned.size(); ++i) {
            const auto b = static_cast<std::size_t>(unpinned[i].slot_index % shard_count);
            const std::int64_t slack = holes[b] - (b < demand.blocks_by_bucket.size() ? demand.blocks_by_bucket[b] : 0);
            if (slack > best_slack) {
                best_slack = slack;
                keep_idx = i;
            }
        }
    }
    for (std::size_t i = 0; i < unpinned.size(); ++i) {
        if (i != keep_idx) {
            deferred_shadow.Remove(group_id, unpinned[i]);
        }
    }
}

std::vector<CompactionParentSummary> scanGroupParents(const BlockPool& host_pool, const PrefixCacheIndex& index,
                                                      std::uint32_t group_id, std::int32_t packing,
                                                      std::int32_t shard_count, const CompactionOwnerMap& owners_by_loc,
                                                      const ProtectedLocationSet* protected_locs,
                                                      ShadowOccupancy* shadow, ShadowOccupancy* deferred_shadow,
                                                      const BlockPlacementDemand* demand) {
    std::vector<CompactionParentSummary> parents;
    parents.reserve(static_cast<std::size_t>(host_pool.NumLcmBlocks()));
    const bool keep_one_in_deferred = deferred_shadow != nullptr && demand != nullptr && demand->TotalBlocks() > 0;
    for (std::int32_t i = 0; i < host_pool.NumLcmBlocks(); ++i) {
        const std::int32_t parent_id = i + 1;
        if (host_pool.BoundGroup(parent_id) != group_id) {
            continue;
        }
        CompactionParentSummary summary{
            .parent_id = parent_id,
            .free_by_bucket = std::vector<std::vector<CacheBlockLocation>>(static_cast<std::size_t>(shard_count)),
            .evictable_by_bucket = std::vector<std::vector<CacheBlockLocation>>(static_cast<std::size_t>(shard_count)),
        };
        for (std::int32_t slot = 0; slot < packing; ++slot) {
            const CacheBlockLocation loc{.lcm_block_id = parent_id, .slot_index = slot};
            const auto bucket = static_cast<std::size_t>(slot % shard_count);
            if (!host_pool.IsOccupied(loc)) {
                summary.free_by_bucket[bucket].push_back(loc);
                continue;
            }
            const auto it = owners_by_loc.find(loc);
            if (it == owners_by_loc.end()) {
                const bool is_protected = protected_locs != nullptr && protected_locs->contains(loc);
                if (!is_protected && index.LocationIsEvictable(host_pool, loc)) {
                    summary.unpinned_locations.push_back(loc);
                    summary.evictable_by_bucket[bucket].push_back(loc);
                } else {
                    summary.movable = false;
                    ++summary.pinned_count;
                }
                continue;
            }
            const bool indexed = index.Contains(host_pool, loc);
            const std::size_t known_refs =
                it->second.table_slots.size() + it->second.copy_in_slots.size() + (indexed ? 1U : 0U);
            const std::size_t live_refs = static_cast<std::size_t>(it->second.sample_ref.use_count() - 1U);
            ++summary.pinned_count;
            if (known_refs != live_refs) {
                summary.movable = false;
            } else {
                summary.movable_locations.push_back(loc);
            }
        }
        if (shadow != nullptr) {
            for (const CacheBlockLocation loc : summary.unpinned_locations) {
                shadow->Remove(group_id, loc);
            }
        }
        if (deferred_shadow != nullptr) {
            if (summary.pinned_count == 0 && keep_one_in_deferred) {
                removeEvictableKeepOne(*deferred_shadow, group_id, shard_count, *demand, summary.unpinned_locations);
            } else {
                for (const CacheBlockLocation loc : summary.unpinned_locations) {
                    deferred_shadow->Remove(group_id, loc);
                }
            }
        }
        // Wholly unpinned parents are already counted as evictable by
        // AdmissionPlanner and planSnapshotPool; skip them so compaction only
        // succeeds by consolidating pinned blocks.
        if (summary.pinned_count == 0) {
            continue;
        }
        parents.push_back(std::move(summary));
    }
    // Sort densest first (immovable parents first so they are always kept).
    std::ranges::sort(parents, [](const CompactionParentSummary& a, const CompactionParentSummary& b) {
        if (a.movable != b.movable) return !a.movable;
        if (a.pinned_count != b.pinned_count) return a.pinned_count > b.pinned_count;
        return a.parent_id < b.parent_id;
    });
    return parents;
}

std::vector<PlannedHostVacate> planGroupVacatesPass(const std::vector<CompactionParentSummary>& parents,
                                                    std::int32_t shard_count, std::int32_t max_vacates,
                                                    bool prefer_free_globally) {
    struct DestSlot {
        CacheBlockLocation loc{};
        std::size_t parent_idx{0};
        bool is_evictable{false};
    };
    const auto num_buckets = static_cast<std::size_t>(shard_count);
    std::vector<std::vector<DestSlot>> primary_dests(num_buckets);
    std::vector<std::vector<DestSlot>> secondary_dests(num_buckets);
    std::size_t total_remaining_dests = 0;
    for (std::size_t k = 0; k + 1 < parents.size(); ++k) {
        for (std::size_t b = 0; b < num_buckets; ++b) {
            for (const CacheBlockLocation loc : parents[k].free_by_bucket[b]) {
                primary_dests[b].push_back(DestSlot{.loc = loc, .parent_idx = k, .is_evictable = false});
            }
            auto& evict_target = prefer_free_globally ? secondary_dests[b] : primary_dests[b];
            for (const CacheBlockLocation loc : parents[k].evictable_by_bucket[b]) {
                evict_target.push_back(DestSlot{.loc = loc, .parent_idx = k, .is_evictable = true});
            }
            total_remaining_dests += parents[k].free_by_bucket[b].size() + parents[k].evictable_by_bucket[b].size();
        }
    }
    if (total_remaining_dests == 0) {
        return {};
    }

    std::vector<PlannedHostVacate> vacates;
    std::vector<std::size_t> primary_head(num_buckets, 0);
    std::vector<std::size_t> secondary_head(num_buckets, 0);
    std::vector<std::size_t> victim_need(num_buckets, 0);
    std::unordered_set<std::int32_t> destination_parents;
    for (std::size_t v = parents.size() - 1;
         v >= 1 && static_cast<std::int32_t>(vacates.size()) < max_vacates && total_remaining_dests > 0; --v) {
        for (std::size_t b = 0; b < num_buckets; ++b) {
            while (primary_dests[b].size() > primary_head[b] && primary_dests[b].back().parent_idx >= v) {
                primary_dests[b].pop_back();
                --total_remaining_dests;
            }
            while (secondary_dests[b].size() > secondary_head[b] && secondary_dests[b].back().parent_idx >= v) {
                secondary_dests[b].pop_back();
                --total_remaining_dests;
            }
        }
        if (total_remaining_dests == 0) {
            break;
        }
        const CompactionParentSummary& victim = parents[v];
        if (!victim.movable || victim.movable_locations.empty() || destination_parents.contains(victim.parent_id) ||
            victim.movable_locations.size() > total_remaining_dests) {
            continue;
        }
        std::ranges::fill(victim_need, 0);
        for (const CacheBlockLocation src : victim.movable_locations) {
            ++victim_need[static_cast<std::size_t>(src.slot_index % shard_count)];
        }
        bool can_vacate = true;
        for (std::size_t b = 0; b < num_buckets; ++b) {
            const std::size_t available =
                (primary_dests[b].size() - primary_head[b]) + (secondary_dests[b].size() - secondary_head[b]);
            if (victim_need[b] > available) {
                can_vacate = false;
                break;
            }
        }
        if (!can_vacate) {
            continue;
        }
        PlannedHostVacate vacate{.victim_idx = v, .moves = {}};
        vacate.moves.reserve(victim.movable_locations.size());
        for (const CacheBlockLocation src : victim.movable_locations) {
            const auto b = static_cast<std::size_t>(src.slot_index % shard_count);
            const DestSlot& dst = primary_head[b] < primary_dests[b].size() ? primary_dests[b][primary_head[b]++]
                                                                            : secondary_dests[b][secondary_head[b]++];
            vacate.moves.push_back(PlannedHostMove{
                .src = src, .dst = dst.loc, .dst_parent_idx = dst.parent_idx, .dst_is_evictable = dst.is_evictable});
            destination_parents.insert(parents[dst.parent_idx].parent_id);
            --total_remaining_dests;
        }
        vacates.push_back(std::move(vacate));
    }
    return vacates;
}

// Plans up to `max_vacates` disjoint parent vacates for one group without
// mutating HostPool or PrefixCacheIndex.
void planGroupVacates(GroupCompactionPlan& plan, std::int32_t packing, std::int32_t shard_count,
                      std::int32_t max_vacates) {
    if (max_vacates <= 0 || packing <= 1 || plan.owners_by_loc.empty() || plan.parents.size() < 2) {
        return;
    }
    // Prefer free slots globally first to minimize prefix-cache evictions; if
    // consuming a free slot in a sparser parent disqualifies a potential donor
    // and falls short of `max_vacates`, retry packing densest parents first
    // (free then evictable within each kept parent) and keep the higher yield.
    plan.vacates = planGroupVacatesPass(plan.parents, shard_count, max_vacates, /*prefer_free_globally=*/true);
    if (static_cast<std::int32_t>(plan.vacates.size()) < max_vacates) {
        std::vector<PlannedHostVacate> dense_first =
            planGroupVacatesPass(plan.parents, shard_count, max_vacates, /*prefer_free_globally=*/false);
        if (dense_first.size() > plan.vacates.size()) {
            plan.vacates = std::move(dense_first);
        }
    }
}

std::int32_t commitGroupVacates(BlockPool& host_pool, CacheEvictor& evictor, const GroupAllocator& allocator,
                                PrefixCacheIndex& index, GroupCompactionPlan& plan,
                                std::span<const HostCompactor::Target> quiescent_targets,
                                std::vector<HostBlockCopy>& group_copies,
                                std::unordered_set<std::int32_t>& affected_request_slots) {
    const std::size_t group_index = plan.group_index;
    const auto group_id = static_cast<std::uint32_t>(group_index);
    std::int32_t parents_freed = 0;
    for (const PlannedHostVacate& vacate : plan.vacates) {
        const CompactionParentSummary& victim = plan.parents[vacate.victim_idx];
        for (const CacheBlockLocation loc : victim.unpinned_locations) {
            if (index.Contains(host_pool, loc)) {
                evictor.EvictHostCachedBlock(group_id, loc, &CacheEvictor::HostEvictionStats::lru);
            }
        }
        for (const PlannedHostMove& move : vacate.moves) {
            if (move.dst_is_evictable && host_pool.IsOccupied(move.dst) && index.Contains(host_pool, move.dst)) {
                FatalCheck(evictor.EvictHostCachedBlock(group_id, move.dst, &CacheEvictor::HostEvictionStats::lru),
                           "HostCompact destination became pinned");
            }
            FatalCheck(!host_pool.IsOccupied(move.dst), "HostCompact destination is still occupied");
            auto owners_it = plan.owners_by_loc.find(move.src);
            FatalCheck(owners_it != plan.owners_by_loc.end(), "HostCompact movable block missing owners");
            const bool indexed = index.Contains(host_pool, move.src);
            const bool copy_in_only =
                owners_it->second.table_slots.empty() && !indexed && !owners_it->second.copy_in_slots.empty();
            CacheBlockRef fresh = host_pool.AcquireBlockAt(group_id, move.dst);
            FatalCheck(static_cast<bool>(fresh), "HostCompact destination acquisition failed");
            _assert(allocator.BucketOf(fresh->Location()) == allocator.BucketOf(move.src),
                    "HostCompact must preserve block bucket");
            for (const CompactionCopyInSlotRef& ci_ref : owners_it->second.copy_in_slots) {
                const HostCompactor::Target& target = quiescent_targets[ci_ref.target_idx];
                target.copy_in_blocks[group_index][ci_ref.copy_in_idx] = fresh;
                if (!copy_in_only && target.request_pool_index > 0) {
                    affected_request_slots.insert(target.request_pool_index);
                }
            }
            if (!copy_in_only) {
                const CompactionTableSlotRef& first_owner = owners_it->second.table_slots.front();
                group_copies.push_back(HostBlockCopy{
                    .source_page = host_pool.ResolveCacheBlockId(group_id, move.src),
                    .destination_page = host_pool.ResolveCacheBlockId(group_id, move.dst),
                    .source_generation = owners_it->second.sample_ref->Generation(),
                    .table_slot = first_owner.slot,
                    .target_index = first_owner.target_idx,
                });
                for (const CompactionTableSlotRef& slot_ref : owners_it->second.table_slots) {
                    const HostCompactor::Target& target = quiescent_targets[slot_ref.target_idx];
                    allocator.SwapInBlock(target.tables[group_index], slot_ref.slot, fresh);
                    if (target.request_pool_index > 0) {
                        affected_request_slots.insert(target.request_pool_index);
                    }
                }
                if (indexed) {
                    index.Relocate(host_pool, move.src, fresh);
                }
            }
            // Drop sample_ref to src so the victim parent can empty.
            plan.owners_by_loc.erase(owners_it);
        }
        FatalCheck(!host_pool.BoundGroup(victim.parent_id).has_value(),
                   "HostCompact vacated parent still has live references");
        ++parents_freed;
    }
    return parents_freed;
}

HostCompactor::Result commitPlans(CacheStore& store, CacheEvictor& evictor,
                                  std::span<const HostCompactor::Target> quiescent_targets,
                                  std::span<GroupCompactionPlan> plans) {
    HostCompactor::Result result;
    result.copies.resize(store.Groups().size());
    BlockPool& host_pool = *store.HostPool();
    std::unordered_set<std::int32_t> affected_request_slots;
    for (GroupCompactionPlan& plan : plans) {
        if (plan.vacates.empty()) {
            continue;
        }
        const std::size_t g = plan.group_index;
        result.parents_freed +=
            commitGroupVacates(host_pool, evictor, store.Groups()[g].Allocator(), store.Groups()[g].Index(), plan,
                               quiescent_targets, result.copies[g], affected_request_slots);
    }
    result.compacted_request_slots.assign(affected_request_slots.begin(), affected_request_slots.end());
    std::ranges::sort(result.compacted_request_slots);
    return result;
}

}  // namespace

HostCompactor::Result HostCompactor::CompactParents(std::span<const Target> quiescent_targets,
                                                    std::int32_t parents_needed) {
    CacheStore& store = coordinator_.Store();
    Result empty{.copies = std::vector<std::vector<HostBlockCopy>>(store.Groups().size())};
    if (parents_needed <= 0 || quiescent_targets.empty() || store.HostPool() == nullptr ||
        !store.HasHostPrimaryGroups()) {
        return empty;
    }
    BlockPool& host_pool = *store.HostPool();
    std::vector<GroupCompactionPlan> plans;
    plans.reserve(store.Groups().size());
    std::int32_t planned_freed = 0;
    for (std::size_t g = 0; g < store.Groups().size() && planned_freed < parents_needed; ++g) {
        if (!store.IsHostPrimary(g)) {
            continue;
        }
        const auto gid = static_cast<std::uint32_t>(g);
        const std::int32_t packing = host_pool.Packing(gid);
        if (packing <= 1) {
            continue;
        }
        CompactionOwnerMap owners = collectQuiescentOwners(host_pool, quiescent_targets, g);
        if (owners.empty()) {
            continue;
        }
        const std::int32_t shard_count = store.Groups()[g].Allocator().ShardCount();
        std::vector<CompactionParentSummary> parents = scanGroupParents(
            host_pool, store.Groups()[g].Index(), gid, packing, shard_count, owners, /*protected_locs=*/nullptr,
            /*shadow=*/nullptr, /*deferred_shadow=*/nullptr, /*demand=*/nullptr);
        GroupCompactionPlan plan{
            .group_index = g,
            .owners_by_loc = std::move(owners),
            .parents = std::move(parents),
        };
        planGroupVacates(plan, packing, shard_count, parents_needed - planned_freed);
        if (!plan.vacates.empty()) {
            planned_freed += static_cast<std::int32_t>(plan.vacates.size());
            plans.push_back(std::move(plan));
        }
    }
    if (planned_freed == 0) {
        return empty;
    }
    return commitPlans(store, coordinator_.Evictor(), quiescent_targets, plans);
}

HostCompactor::Result HostCompactor::CompactForDemand(std::span<const Target> quiescent_targets,
                                                      std::span<const BlockPlacementDemand> host_demands,
                                                      std::span<const CacheBlockLocation> protected_locations,
                                                      bool allow_reserved_parents, Goal goal) {
    CacheStore& store = coordinator_.Store();
    Result empty{.copies = std::vector<std::vector<HostBlockCopy>>(store.Groups().size())};
    if (quiescent_targets.empty() || store.HostPool() == nullptr || !store.HasHostPrimaryGroups() ||
        host_demands.size() != store.Groups().size()) {
        return empty;
    }
    BlockPool& host_pool = *store.HostPool();
    ProtectedLocationSet protected_locs;
    std::unordered_set<std::int32_t> protected_parents;
    if (!protected_locations.empty()) {
        protected_locs.reserve(protected_locations.size());
        protected_parents.reserve(protected_locations.size());
        for (const CacheBlockLocation loc : protected_locations) {
            protected_locs.insert(loc);
            protected_parents.insert(loc.lcm_block_id);
        }
    }
    const auto* const protected_locs_ptr = protected_locs.empty() ? nullptr : &protected_locs;
    const auto* const protected_parents_ptr = protected_parents.empty() ? nullptr : &protected_parents;

    ShadowOccupancy shadow{host_pool, store.Groups(), allow_reserved_parents};
    std::optional<ShadowOccupancy> deferred_shadow;
    if (!allow_reserved_parents && host_pool.RetractionParentReserve() > 0 && shadow.ReserveDepleted()) {
        deferred_shadow.emplace(host_pool, store.Groups(), /*allow_reserved_parents=*/false);
    }

    const std::size_t num_groups = store.Groups().size();
    std::vector<GroupCompactionPlan> plans;
    plans.reserve(num_groups);
    for (std::size_t g = 0; g < num_groups; ++g) {
        const auto gid = static_cast<std::uint32_t>(g);
        const PrefixCacheIndex& index = store.Groups()[g].Index();
        const std::int32_t packing = host_pool.Packing(gid);
        if (!store.IsHostPrimary(g) || packing <= 1) {
            if (!store.IsHostPrimary(g) && packing > 1 && host_demands[g].TotalBlocks() > 0) {
                for (std::int32_t i = 0; i < host_pool.NumLcmBlocks(); ++i) {
                    const std::int32_t parent_id = i + 1;
                    if (host_pool.BoundGroup(parent_id) != gid) continue;
                    host_pool.ForEachOccupiedSlot(parent_id, [&](std::int32_t slot) {
                        const CacheBlockLocation loc{.lcm_block_id = parent_id, .slot_index = slot};
                        if ((protected_locs_ptr == nullptr || !protected_locs_ptr->contains(loc)) &&
                            index.LocationIsEvictable(host_pool, loc)) {
                            shadow.Remove(gid, loc);
                            if (deferred_shadow) deferred_shadow->Remove(gid, loc);
                        }
                        return true;
                    });
                }
            } else {
                const std::int32_t wholly_evictable =
                    index.CountFullyEvictableParents(host_pool, protected_parents_ptr);
                shadow.AddEmptyParents(wholly_evictable);
                if (deferred_shadow) deferred_shadow->AddEmptyParents(wholly_evictable);
            }
            continue;
        }
        const std::int32_t shard_count = store.Groups()[g].Allocator().ShardCount();
        CompactionOwnerMap owners = collectQuiescentOwners(host_pool, quiescent_targets, g);
        std::vector<CompactionParentSummary> parents =
            scanGroupParents(host_pool, index, gid, packing, shard_count, owners, protected_locs_ptr, &shadow,
                             deferred_shadow ? &*deferred_shadow : nullptr, &host_demands[g]);
        if (!owners.empty() && parents.size() >= 2) {
            plans.push_back(GroupCompactionPlan{
                .group_index = g,
                .owners_by_loc = std::move(owners),
                .parents = std::move(parents),
            });
        }
    }
    if (plans.empty()) {
        return empty;
    }

    const auto evaluate = [&]() -> std::pair<std::int64_t, std::int64_t> {
        std::int64_t shortfall = shadow.ParentShortfall(host_demands);
        std::int64_t vacates = shadow.EmptyParentsToFit(host_demands);
        if (deferred_shadow) {
            shortfall = std::min(shortfall, deferred_shadow->ParentShortfall(host_demands));
            vacates = std::min(vacates, deferred_shadow->EmptyParentsToFit(host_demands));
        }
        return {shortfall, vacates};
    };
    const auto [shortfall_before, vacates_to_zero] = evaluate();
    if (shortfall_before == 0 || vacates_to_zero == 0) {
        return empty;
    }

    const std::int32_t target_vacates = CheckedInt32(vacates_to_zero);
    std::int32_t planned_freed = 0;
    for (GroupCompactionPlan& plan : plans) {
        if (planned_freed >= target_vacates) {
            break;
        }
        const std::size_t g = plan.group_index;
        const auto gid = static_cast<std::uint32_t>(g);
        const std::int32_t donor_limit = shadow.MaxDonorVacates(gid, host_demands[g], target_vacates - planned_freed);
        if (donor_limit <= 0) {
            continue;
        }
        planGroupVacates(plan, host_pool.Packing(gid), store.Groups()[g].Allocator().ShardCount(), donor_limit);
        const auto freed_here = static_cast<std::int32_t>(plan.vacates.size());
        if (freed_here == 0) {
            continue;
        }
        shadow.VacateBoundParents(gid, freed_here);
        if (deferred_shadow) {
            deferred_shadow->VacateBoundParents(gid, freed_here);
        }
        planned_freed += freed_here;
    }
    if (planned_freed == 0) {
        return empty;
    }
    const auto [shortfall_after, _] = evaluate();
    const bool worthwhile =
        goal == Goal::kEliminateShortfall ? shortfall_after == 0 : shortfall_after < shortfall_before;
    if (!worthwhile) {
        return empty;
    }
    return commitPlans(store, coordinator_.Evictor(), quiescent_targets, plans);
}

HostCompactor::SnapshotDemand HostCompactor::ComputeSnapshotDemand(
    const CacheStore& store, std::span<const BlockTable> tables, std::int32_t num_tokens,
    std::span<const std::vector<ImageSlot>> host_served_slots) {
    _assert(tables.size() == store.Groups().size(), "tables/groups size mismatch");
    _assert(host_served_slots.size() == store.Groups().size(), "host slots/groups size mismatch");
    const BlockPool* host_pool = store.HostPool();
    _assert(host_pool != nullptr, "snapshot demand requires a Host pool");
    SnapshotDemand out;
    out.demands.resize(store.Groups().size());
    for (std::size_t i = 0; i < store.Groups().size(); ++i) {
        out.demands[i].blocks_by_bucket.assign(static_cast<std::size_t>(store.Groups()[i].Allocator().ShardCount()), 0);
    }
    for (std::size_t i = 0; i < store.Groups().size(); ++i) {
        for (const ImageSlot& slot : host_served_slots[i]) {
            if (slot.block && slot.block.IsOwnedBy(*host_pool)) {
                out.protected_locations.push_back(slot.block->Location());
            }
        }
        if (store.IsHostPrimary(i)) {
            continue;
        }
        const GroupGeometry& geometry = store.Geometry()[i];
        const std::int32_t num_blocks =
            geometry.HasTokenSpan() ? CeilDiv(num_tokens, geometry.BlockGranularity()) : tables[i].NumBlocks();
        std::vector<std::uint8_t> served(static_cast<std::size_t>(num_blocks), 0);
        for (const ImageSlot& slot : host_served_slots[i]) {
            if (slot.slot_index >= 0 && slot.slot_index < num_blocks) {
                served[static_cast<std::size_t>(slot.slot_index)] = 1;
            }
        }
        const GroupAllocator& allocator = store.Groups()[i].Allocator();
        const std::span<const CacheBlockRef> blocks = tables[i].Blocks();
        for (std::int32_t slot = 0; slot < num_blocks; ++slot) {
            const CacheBlockRef& block = blocks[static_cast<std::size_t>(slot)];
            if (!block || served[static_cast<std::size_t>(slot)]) {
                continue;
            }
            ++out.demands[i].blocks_by_bucket[static_cast<std::size_t>(allocator.BucketOf(block->Location()))];
        }
    }
    return out;
}

}  // namespace tokenspeed
