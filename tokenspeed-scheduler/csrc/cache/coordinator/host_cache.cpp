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

#include "cache/coordinator/host_cache.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <memory_resource>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "cache/coordinator/tier_eviction_planner.h"
#include "cache/core/block_placement_demand.h"
#include "utils.h"
#include "cache/coordinator/gds_tiered.h"
#include <numeric>

namespace tokenspeed {

namespace {

// Tracks a minimal antichain of failed incremental demand deltas while
// accepted demand only grows and pins never decrease. Any later demand that
// is identical to or componentwise >= a recorded failure is guaranteed
// infeasible without rebuilding the eviction planner.
class FailedDemandCache {
public:
    struct BucketCount {
        std::uint32_t group{0};
        std::int32_t bucket{0};
        std::int64_t count{0};
    };

    explicit FailedDemandCache(const CacheStore& store) : min_single_bucket_(store.Groups().size()) {
        for (std::size_t g = 0; g < store.Groups().size(); ++g) {
            min_single_bucket_[g].assign(static_cast<std::size_t>(store.Groups()[g].Allocator().ShardCount()),
                                         std::numeric_limits<std::int64_t>::max());
        }
    }

    static std::vector<BucketCount> BuildDelta(std::span<const std::uint32_t> group_ids,
                                               std::span<const std::int32_t> buckets) {
        if (group_ids.empty()) {
            return {};
        }
        std::vector<std::pair<std::uint32_t, std::int32_t>> pairs;
        pairs.reserve(group_ids.size());
        for (std::size_t i = 0; i < group_ids.size(); ++i) {
            pairs.emplace_back(group_ids[i], buckets[i]);
        }
        std::ranges::sort(pairs);
        std::vector<BucketCount> delta;
        delta.reserve(pairs.size());
        for (const auto& [g, b] : pairs) {
            if (!delta.empty() && delta.back().group == g && delta.back().bucket == b) {
                ++delta.back().count;
            } else {
                delta.push_back(BucketCount{.group = g, .bucket = b, .count = 1});
            }
        }
        return delta;
    }

    bool IsKnownInfeasible(std::span<const BucketCount> delta) const noexcept {
        for (const BucketCount& entry : delta) {
            if (entry.count >= min_single_bucket_[entry.group][static_cast<std::size_t>(entry.bucket)]) {
                return true;
            }
        }
        if (delta.size() > 1) {
            for (const auto& failed : failed_multi_) {
                if (dominates(delta, failed)) {
                    return true;
                }
            }
        }
        return false;
    }

    void RecordFailure(std::vector<BucketCount> delta) {
        if (delta.empty()) {
            return;
        }
        if (delta.size() == 1) {
            const BucketCount& only = delta.front();
            std::int64_t& limit = min_single_bucket_[only.group][static_cast<std::size_t>(only.bucket)];
            if (only.count < limit) {
                limit = only.count;
                std::erase_if(failed_multi_, [&](const std::vector<BucketCount>& existing) {
                    for (const BucketCount& entry : existing) {
                        if (entry.group == only.group && entry.bucket == only.bucket && entry.count >= limit) {
                            return true;
                        }
                    }
                    return false;
                });
            }
            return;
        }
        if (IsKnownInfeasible(delta)) {
            return;
        }
        std::erase_if(failed_multi_,
                      [&](const std::vector<BucketCount>& existing) { return dominates(existing, delta); });
        failed_multi_.push_back(std::move(delta));
    }

private:
    static bool dominates(std::span<const BucketCount> candidate, std::span<const BucketCount> failed) noexcept {
        if (candidate.size() < failed.size()) {
            return false;
        }
        std::size_t ci = 0;
        for (const BucketCount& need : failed) {
            while (ci < candidate.size() &&
                   (candidate[ci].group < need.group ||
                    (candidate[ci].group == need.group && candidate[ci].bucket < need.bucket))) {
                ++ci;
            }
            if (ci == candidate.size() || candidate[ci].group != need.group || candidate[ci].bucket != need.bucket ||
                candidate[ci].count < need.count) {
                return false;
            }
            ++ci;
        }
        return true;
    }

    std::vector<std::vector<std::int64_t>> min_single_bucket_;
    std::vector<std::vector<BucketCount>> failed_multi_;
};

}  // namespace

std::vector<HostCache::StoreCandidate> HostCache::TakePendingStores(std::size_t max_candidates) {
    const auto past_end =
        pending_stores_.begin() + static_cast<std::ptrdiff_t>(std::min(max_candidates, pending_stores_.size()));
    std::vector<StoreCandidate> pending(std::make_move_iterator(pending_stores_.begin()),
                                        std::make_move_iterator(past_end));
    pending_stores_.erase(pending_stores_.begin(), past_end);
    std::erase_if(pending, [this](const StoreCandidate& candidate) { return belongsToEndedSession(candidate); });
    return pending;
}

bool HostCache::belongsToEndedSession(const StoreCandidate& candidate) const {
    const auto& index = store_.Groups()[candidate.key.group_id].Index();
    const auto entry = index.Inspect(store_.DevicePool(), candidate.key);
    return entry && entry->metadata.session && entry->metadata.session->ended;
}

void HostCache::QueueCachedBlocksForStore(std::span<const std::string> content_hashes) {
    queueCachedBlocksForStore(content_hashes, /*state_only=*/false);
}

void HostCache::QueueCachedStateBlocksForStore(std::span<const std::string> content_hashes) {
    queueCachedBlocksForStore(content_hashes, /*state_only=*/true);
}

void HostCache::queueCachedBlocksForStore(std::span<const std::string> content_hashes, bool state_only) {
    if (store_.HostPool() == nullptr) {
        return;
    }
    for (const CacheGroup& group : store_.Groups()) {
        if (state_only && !store_.GroupIsState(group.Id())) {
            continue;
        }
        const PrefixCacheIndex& index = group.Index();
        // A tail hash holds fewer blocks than a page; Contains filters.
        for (CacheKey& key : store_.KeysForGroup(content_hashes, group.Id())) {
            if (!index.Contains(store_.DevicePool(), key)) {
                continue;
            }
            // Read only with demotion on: off, this stays one lookup.
            if (evictor_.DemotesCheckpoints() &&
                evictor_.IsDemotedEntry(index.Inspect(store_.DevicePool(), key)->metadata)) {
                continue;
            }
            pending_stores_.push_back(StoreCandidate{.key = std::move(key)});
        }
    }
}

HostCache::HostAllocationBatch HostCache::AcquireHostBlocks(std::span<const std::uint32_t> group_ids,
                                                            std::span<const std::int32_t> buckets) {
    if (store_.UsesGds()) return acquireGdsBlocks(group_ids, buckets, true, false);
    _assert(store_.HostPool() != nullptr, "AcquireHostBlocks requires a host pool");
    _assert(group_ids.size() == buckets.size(), "Host allocation needs one bucket per requested block");
    HostAllocationBatch batch;
    batch.blocks.resize(group_ids.size());
    batch.stats.requested = group_ids.size();
    _assert(group_ids.size() <= static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()),
            "Host allocation batch request exceeds int32 range");
    const auto acquire_in_bucket = [&](std::uint32_t group_id, std::int32_t bucket) {
        const std::array<std::int32_t, 1> one{bucket};
        std::vector<CacheBlockRef> refs = store_.HostPool()->AcquireBlocksInBuckets(group_id, one);
        return refs.empty() ? CacheBlockRef{} : std::move(refs.front());
    };
    std::vector<std::size_t> unresolved;
    for (std::size_t row = 0; row < group_ids.size(); ++row) {
        _assert(group_ids[row] < store_.Groups().size(), "Host block group id out of range");
        _assert(buckets[row] >= 0 && buckets[row] < store_.Groups()[group_ids[row]].Allocator().ShardCount(),
                "Host block bucket is outside the group's shard count");
        batch.blocks[row] = acquire_in_bucket(group_ids[row], buckets[row]);
        if (!batch.blocks[row]) unresolved.push_back(row);
    }
    if (!unresolved.empty()) {
        std::vector<TierEvictionPlanner::VictimSet> victims;
        std::vector<std::size_t> accepted;
        {
            std::vector<BlockPlacementDemand> block_demands = EmptyBlockDemands(store_);
            for (const std::size_t row : unresolved) {
                ++block_demands[group_ids[row]].blocks_by_bucket[buckets[row]];
            }
            TierEvictionPlanner whole_planner{store_, history_, *store_.HostPool(), CacheTier::kHost};
            if (whole_planner.FitWhole(block_demands)) {
                accepted = unresolved;
                whole_planner.Minimize(block_demands);
                victims = whole_planner.TakeVictims();
                const TierEvictionPlanner::Stats stats = whole_planner.GetStats();
                batch.stats.group_scans = stats.group_scans;
                batch.stats.block_candidates = stats.block_candidates;
                batch.stats.parent_candidates = stats.parent_candidates;
            } else {
                // Partial placement: fall back to a fresh incremental planner
                // so accepted rows and victims stay identical to row-by-row Fit.
                TierEvictionPlanner row_planner{store_, history_, *store_.HostPool(), CacheTier::kHost};
                for (BlockPlacementDemand& demand : block_demands) {
                    std::ranges::fill(demand.blocks_by_bucket, 0);
                }
                for (const std::size_t row : unresolved) {
                    auto& bucket_blocks = block_demands[group_ids[row]].blocks_by_bucket[buckets[row]];
                    ++bucket_blocks;
                    if (row_planner.Fit(block_demands))
                        accepted.push_back(row);
                    else
                        --bucket_blocks;
                }
                row_planner.Minimize(block_demands);
                victims = row_planner.TakeVictims();
                const TierEvictionPlanner::Stats stats = row_planner.GetStats();
                batch.stats.group_scans = stats.group_scans;
                batch.stats.block_candidates = stats.block_candidates;
                batch.stats.parent_candidates = stats.parent_candidates;
            }
        }
        for (const auto& set : victims) {
            for (const auto& [group_id, location] : set.members) {
                if (store_.Groups()[group_id].Index().Contains(*store_.HostPool(), location)) {
                    FatalCheck(evictor_.EvictHostCachedBlock(group_id, location, &CacheEvictor::HostEvictionStats::lru),
                               "a planned Host victim became pinned");
                }
            }
        }
        for (const std::size_t row : accepted) {
            batch.blocks[row] = acquire_in_bucket(group_ids[row], buckets[row]);
            FatalCheck(static_cast<bool>(batch.blocks[row]), "planned Host placement failed");
        }
    }
    batch.stats.allocated = static_cast<std::size_t>(
        std::ranges::count_if(batch.blocks, [](const CacheBlockRef& block) { return static_cast<bool>(block); }));
    batch.stats.unallocated = batch.stats.requested - batch.stats.allocated;
    return batch;
}

HostCache::HostAllocationBatch HostCache::AcquireHostCopies(std::span<const std::uint32_t> groups,
                                                            std::span<const std::int32_t> buckets) {
    return store_.UsesGds() ? acquireGdsBlocks(groups, buckets, false, false) : AcquireHostBlocks(groups, buckets);
}

HostCache::HostAllocationBatch HostCache::AcquireHostUnits(std::span<const std::uint32_t> group_ids,
                                                           std::span<const std::int32_t> buckets,
                                                           std::span<const HostPlacementUnit> units,
                                                           const HostUnitPinHooks* pin_hooks) {
    _assert(store_.HostPool() != nullptr, "AcquireHostUnits requires a host pool");
    _assert(group_ids.size() == buckets.size(), "Host allocation needs one bucket per requested block");
    std::size_t next_row = 0;
    for (std::size_t u = 0; u < units.size(); ++u) {
        _assert(units[u].first_row == next_row && units[u].past_end_row >= units[u].first_row,
                "Host placement units must cover rows in order");
        _assert(units[u].parent_unit == HostPlacementUnit::kNoParentUnit || units[u].parent_unit < u,
                "Host placement unit parent must precede its child");
        next_row = units[u].past_end_row;
    }
    _assert(next_row == group_ids.size(), "Host placement units must cover every row");
    HostAllocationBatch batch;
    batch.blocks.resize(group_ids.size());
    batch.stats.requested = group_ids.size();
    if (group_ids.empty()) {
        return batch;
    }
    std::vector<BlockPlacementDemand> total_demand = EmptyBlockDemands(store_);
    for (std::size_t row = 0; row < group_ids.size(); ++row) {
        _assert(group_ids[row] < store_.Groups().size(), "Host block group id out of range");
        _assert(buckets[row] >= 0 && buckets[row] < store_.Groups()[group_ids[row]].Allocator().ShardCount(),
                "Host block bucket is outside the group's shard count");
        ++total_demand[group_ids[row]].blocks_by_bucket[static_cast<std::size_t>(buckets[row])];
    }

    std::vector<TierEvictionPlanner::VictimSet> victims;
    std::vector<std::uint8_t> unit_placed(units.size(), 0);
    last_unit_planner_builds_ = 0;
    last_unit_planner_seeds_ = 0;
    last_unit_ancestor_pin_walks_ = 0;
    last_unit_victim_candidates_ = 0;
    last_unit_fit_calls_ = 0;
    {
        TierEvictionPlanner whole_planner{store_, history_, *store_.HostPool(), CacheTier::kHost};
        if (whole_planner.FitWhole(total_demand)) {
            whole_planner.Minimize(total_demand);
            victims = whole_planner.TakeVictims();
            last_unit_victim_candidates_ = whole_planner.GetStats().block_candidates;
            std::ranges::fill(unit_placed, std::uint8_t{1});
        } else {
            const BlockPool& host_pool = *store_.HostPool();
            const auto& groups = store_.Groups();
            const bool enforce_closure = store_.UsesSlru() && store_.HasPrefixClosedGroups();
            std::vector<BlockPlacementDemand> accepted_demand = EmptyBlockDemands(store_);
            FailedDemandCache failed_demands{store_};
            FailedDemandCache permanent_failed{store_};
            std::optional<ShadowOccupancy> optimistic_shadow;
            // After a Pass-1 Fit() exhausts every currently-evictable Host
            // candidate and fails, retain that reached shadow state separately
            // from the rolled-back planner and update it incrementally as
            // rejected units release pins (and expose closed ancestors once
            // all their Host children become removable). Subsequent Pass-1
            // units skip Fit() in O(1) while the reachable capacity cannot
            // cover them instead of repeatedly taking and rolling back the
            // same unrelated-bucket victims.
            struct ReachableState {
                ReachableState(const BlockPool& pool, std::span<const CacheGroup> cache_groups)
                    : shadow{pool, cache_groups}, removed{&scratch}, nodes{&scratch} {}
                std::pmr::monotonic_buffer_resource scratch;
                ShadowOccupancy shadow;
                CacheEvictionCandidates::LocationSet removed;
                FlatHashMap<const BoundaryTree::Node*, TierEvictionPlanner::ShadowNodeCounts> nodes;
            };
            std::optional<ReachableState> reachable_state;
            std::optional<TierEvictionPlanner> planner;
            bool planner_needs_rebuild = false;
            bool any_pins_released = false;

            const auto get_reachable_counts =
                [&](const BoundaryTree::Node* node) -> TierEvictionPlanner::ShadowNodeCounts& {
                return *reachable_state->nodes
                            .TryEmplace(node,
                                        TierEvictionPlanner::ShadowNodeCounts{
                                            .entries = node->Entries(BoundaryTree::kHost),
                                            .non_closed = node->Entries(BoundaryTree::kHost) -
                                                          node->ClosedEntries(BoundaryTree::kHost),
                                            .state = node->StateEntries(BoundaryTree::kHost),
                                            .children = node->children_on_host,
                                        })
                            .first;
            };
            const auto enqueue_reachable_node_entries =
                [&](const BoundaryTree::Node* target, bool closed_only,
                    std::vector<std::pair<std::uint32_t, CacheBlockLocation>>& worklist) {
                    const auto push_key = [&](std::size_t pg, const CacheKey& key) {
                        const auto entry = groups[pg].Index().Inspect(host_pool, key);
                        if (entry && !entry->pinned && !reachable_state->removed.contains(entry->location)) {
                            worklist.emplace_back(groups[pg].Id(), entry->location);
                        }
                    };
                    if (closed_only) {
                        store_.ForEachClosedBoundaryKey(*target, push_key);
                    } else {
                        store_.ForEachBoundaryKey(CacheKey{.content_hash = target->hash}, target->tail_tokens,
                                                  [&](std::size_t pg, const CacheKey& key) {
                                                      if (!groups[pg].Matcher().IsPrefixClosed()) {
                                                          push_key(pg, key);
                                                      }
                                                  });
                    }
                };

            const auto on_reachable_unpinned = [&](std::uint32_t group_id, CacheBlockLocation loc) {
                if (!reachable_state || reachable_state->removed.contains(loc)) {
                    return;
                }
                if (enforce_closure) {
                    const BoundaryTree::Node* node = groups[group_id].Index().BoundaryOf(host_pool, loc);
                    if (node != nullptr) {
                        const auto& counts = get_reachable_counts(node);
                        if (groups[group_id].Matcher().IsPrefixClosed()) {
                            if (counts.children > 0 || counts.non_closed > 0) {
                                return;
                            }
                        } else if (counts.children > 0 &&
                                   (store_.GroupIsState(group_id) ? (counts.entries <= counts.state)
                                                                  : (counts.entries <= 1))) {
                            return;
                        }
                    }
                }
                std::vector<std::pair<std::uint32_t, CacheBlockLocation>> worklist;
                worklist.emplace_back(group_id, loc);
                while (!worklist.empty()) {
                    const auto [g, cur_loc] = worklist.back();
                    worklist.pop_back();
                    if (!reachable_state->removed.insert(cur_loc)) {
                        continue;
                    }
                    reachable_state->shadow.Remove(g, cur_loc);
                    if (!enforce_closure) {
                        continue;
                    }
                    const BoundaryTree::Node* node = groups[g].Index().BoundaryOf(host_pool, cur_loc);
                    if (node == nullptr) {
                        continue;
                    }
                    auto& counts = get_reachable_counts(node);
                    if (counts.entries == 0) {
                        continue;
                    }
                    --counts.entries;
                    if (!groups[g].Matcher().IsPrefixClosed()) {
                        if (counts.non_closed > 0) {
                            --counts.non_closed;
                        }
                        if (store_.GroupIsState(g) && counts.state > 0) {
                            --counts.state;
                        }
                        if (counts.non_closed == 0 && counts.children == 0 && counts.entries > 0) {
                            enqueue_reachable_node_entries(node, /*closed_only=*/true, worklist);
                        }
                    }
                    if (counts.entries == 0 && node->PendingHostStores() == 0 && node->parent != nullptr &&
                        node->parent->OnHost()) {
                        const BoundaryTree::Node* parent = node->parent;
                        auto& parent_counts = get_reachable_counts(parent);
                        if (parent_counts.children > 0) {
                            --parent_counts.children;
                            if (parent_counts.children == 0 && parent_counts.entries > 0) {
                                enqueue_reachable_node_entries(parent, /*closed_only=*/parent_counts.non_closed == 0,
                                                               worklist);
                            }
                        }
                    }
                }
            };

            const auto remove_extra_pins_into_shadow = [&](ShadowOccupancy& shadow,
                                                           const CacheEvictionCandidates::LocationSet& already_removed,
                                                           const auto& visit_pins) {
                struct TempPinEntry {
                    std::uint32_t group_id{0};
                    CacheBlockLocation location{};
                    const BoundaryTree::Node* node{nullptr};
                };
                std::pmr::monotonic_buffer_resource pin_scratch;
                FlatHashSet<CacheBlockLocation> temp_pin_locs{&pin_scratch};
                FlatHashSet<CacheBlockLocation> extra_removed{&pin_scratch};
                std::vector<TempPinEntry> temp_pins;
                visit_pins([&](std::uint32_t group_id, CacheBlockLocation location, const BoundaryTree::Node* node) {
                    temp_pins.push_back(TempPinEntry{.group_id = group_id, .location = location, .node = node});
                    temp_pin_locs.insert(location);
                });
                for (const TempPinEntry& pin : temp_pins) {
                    if (!already_removed.contains(pin.location) && extra_removed.insert(pin.location)) {
                        shadow.Remove(pin.group_id, pin.location);
                    }
                }
                if (!enforce_closure) {
                    return;
                }
                FlatHashSet<const BoundaryTree::Node*> visited_ancestors{&pin_scratch};
                for (const TempPinEntry& pin : temp_pins) {
                    for (const BoundaryTree::Node* anc = pin.node;
                         anc != nullptr && anc->OnHost() && visited_ancestors.insert(anc); anc = anc->parent) {
                        ++last_unit_ancestor_pin_walks_;
                        store_.ForEachClosedBoundaryKey(*anc, [&](std::size_t g, const CacheKey& key) {
                            const auto entry = groups[g].Index().Inspect(host_pool, key);
                            if (!entry || already_removed.contains(entry->location)) {
                                return;
                            }
                            if ((!entry->pinned || temp_pin_locs.contains(entry->location)) &&
                                extra_removed.insert(entry->location)) {
                                shadow.Remove(groups[g].Id(), entry->location);
                            }
                        });
                    }
                }
            };

            const auto minimize_accumulated_victims = [&](std::vector<TierEvictionPlanner::VictimSet>& all_victims,
                                                          std::span<const BlockPlacementDemand> final_demand) {
                if (all_victims.empty()) {
                    return;
                }
                ShadowOccupancy shadow{host_pool, groups};
                for (const auto& set : all_victims) {
                    for (const auto& [group_id, location] : set.members) {
                        shadow.Remove(group_id, location);
                    }
                }
                _assert(shadow.Fits(final_demand), "accumulated Host victims must satisfy final accepted demand");
                if (enforce_closure) {
                    std::pmr::monotonic_buffer_resource min_scratch;
                    TierEvictionPlanner::MinimizeWithPrefixClosure(store_, host_pool, shadow, all_victims, final_demand,
                                                                   /*seeded_locations=*/{}, &min_scratch);
                    return;
                }
                for (auto it = all_victims.rbegin(); it != all_victims.rend(); ++it) {
                    if (it->members.empty()) {
                        continue;
                    }
                    for (const auto& [group_id, location] : it->members) {
                        shadow.Restore(group_id, location);
                    }
                    if (shadow.Fits(final_demand)) {
                        it->members.clear();
                        continue;
                    }
                    for (const auto& [group_id, location] : it->members) {
                        shadow.Remove(group_id, location);
                    }
                }
                std::erase_if(all_victims,
                              [](const TierEvictionPlanner::VictimSet& set) { return set.members.empty(); });
            };

            const auto flush_planner = [&](FlatHashSet<CacheBlockLocation>* victim_locs) {
                if (!planner) {
                    return;
                }
                last_unit_victim_candidates_ += planner->GetStats().block_candidates;
                planner->Minimize(accepted_demand);
                std::vector<TierEvictionPlanner::VictimSet> kept = planner->TakeVictims();
                if (victim_locs != nullptr) {
                    for (const auto& set : kept) {
                        for (const auto& member : set.members) {
                            victim_locs->insert(member.location);
                        }
                    }
                }
                victims.insert(victims.end(), std::make_move_iterator(kept.begin()),
                               std::make_move_iterator(kept.end()));
                planner.reset();
            };
            const auto notify_accepted = [&](std::size_t u) {
                if (pin_hooks != nullptr && pin_hooks->on_unit_accepted) {
                    pin_hooks->on_unit_accepted(u);
                }
            };
            std::vector<std::pair<std::uint32_t, CacheBlockLocation>> unpinned_blocks;
            const auto notify_rejected = [&](std::size_t u) {
                unpinned_blocks.clear();
                if (pin_hooks != nullptr && pin_hooks->on_unit_rejected &&
                    pin_hooks->on_unit_rejected(u, &unpinned_blocks)) {
                    any_pins_released = true;
                    failed_demands = FailedDemandCache{store_};
                    if (planner && !planner_needs_rebuild) {
                        for (const auto& [group_id, location] : unpinned_blocks) {
                            if (!planner->NotifyUnpinned(group_id, location)) {
                                planner_needs_rebuild = true;
                                break;
                            }
                        }
                    }
                    if (reachable_state) {
                        for (const auto& [group_id, location] : unpinned_blocks) {
                            on_reachable_unpinned(group_id, location);
                        }
                    }
                    return true;
                }
                return false;
            };

            for (std::size_t u = 0; u < units.size(); ++u) {
                const HostPlacementUnit& unit = units[u];
                if (unit.parent_unit != HostPlacementUnit::kNoParentUnit && !unit_placed[unit.parent_unit]) {
                    continue;
                }
                if (unit.first_row == unit.past_end_row) {
                    unit_placed[u] = 1;
                    notify_accepted(u);
                    continue;
                }
                const std::size_t unit_len = unit.past_end_row - unit.first_row;
                std::vector<FailedDemandCache::BucketCount> delta = FailedDemandCache::BuildDelta(
                    group_ids.subspan(unit.first_row, unit_len), buckets.subspan(unit.first_row, unit_len));
                if (permanent_failed.IsKnownInfeasible(delta) || failed_demands.IsKnownInfeasible(delta)) {
                    notify_rejected(u);
                    continue;
                }

                for (std::size_t row = unit.first_row; row < unit.past_end_row; ++row) {
                    ++accepted_demand[group_ids[row]].blocks_by_bucket[static_cast<std::size_t>(buckets[row])];
                }
                if (optimistic_shadow && !optimistic_shadow->Fits(accepted_demand)) {
                    for (std::size_t row = unit.first_row; row < unit.past_end_row; ++row) {
                        --accepted_demand[group_ids[row]].blocks_by_bucket[static_cast<std::size_t>(buckets[row])];
                    }
                    permanent_failed.RecordFailure(std::move(delta));
                    notify_rejected(u);
                    continue;
                }
                if (reachable_state && !reachable_state->shadow.Fits(accepted_demand)) {
                    for (std::size_t row = unit.first_row; row < unit.past_end_row; ++row) {
                        --accepted_demand[group_ids[row]].blocks_by_bucket[static_cast<std::size_t>(buckets[row])];
                    }
                    if (!notify_rejected(u)) {
                        failed_demands.RecordFailure(std::move(delta));
                    }
                    continue;
                }
                // If an earlier rolled-back planner already satisfies the new
                // demand using free space + previously committed victims, no
                // rebuild is needed.
                if (planner && planner->Fits(accepted_demand)) {
                    unit_placed[u] = 1;
                    notify_accepted(u);
                    continue;
                }
                if (!planner || planner_needs_rebuild) {
                    if (planner) {
                        for (std::size_t row = unit.first_row; row < unit.past_end_row; ++row) {
                            --accepted_demand[group_ids[row]].blocks_by_bucket[static_cast<std::size_t>(buckets[row])];
                        }
                        flush_planner(nullptr);
                        for (std::size_t row = unit.first_row; row < unit.past_end_row; ++row) {
                            ++accepted_demand[group_ids[row]].blocks_by_bucket[static_cast<std::size_t>(buckets[row])];
                        }
                    }
                    planner.emplace(store_, history_, host_pool, CacheTier::kHost);
                    ++last_unit_planner_builds_;
                    for (const auto& set : victims) {
                        for (const auto& [group_id, location] : set.members) {
                            planner->Seed(group_id, location);
                            ++last_unit_planner_seeds_;
                        }
                    }
                    planner_needs_rebuild = false;
                }
                const std::size_t victims_before = planner->Victims().size();
                ++last_unit_fit_calls_;
                if (planner->Fit(accepted_demand)) {
                    unit_placed[u] = 1;
                    notify_accepted(u);
                } else {
                    if (!optimistic_shadow && pin_hooks != nullptr && pin_hooks->for_each_temporary_pin) {
                        optimistic_shadow.emplace(host_pool, groups);
                        optimistic_shadow->CopyFrom(planner->Shadow());
                        remove_extra_pins_into_shadow(*optimistic_shadow, planner->TakenLocations(),
                                                      pin_hooks->for_each_temporary_pin);
                    }
                    reachable_state.emplace(host_pool, groups);
                    reachable_state->shadow.CopyFrom(planner->Shadow());
                    planner->CopyTakenAndClosureState(reachable_state->removed, reachable_state->nodes);
                    const bool exceeds_optimistic_bound =
                        optimistic_shadow && !optimistic_shadow->Fits(accepted_demand);
                    for (std::size_t row = unit.first_row; row < unit.past_end_row; ++row) {
                        --accepted_demand[group_ids[row]].blocks_by_bucket[static_cast<std::size_t>(buckets[row])];
                    }
                    if (!planner->RollbackVictimsInPlace(victims_before)) {
                        planner_needs_rebuild = true;
                    }
                    const bool released_pins = notify_rejected(u);
                    if (exceeds_optimistic_bound) {
                        permanent_failed.RecordFailure(std::move(delta));
                    } else if (!released_pins) {
                        failed_demands.RecordFailure(std::move(delta));
                    }
                }
            }
            flush_planner(nullptr);
            minimize_accumulated_victims(victims, accepted_demand);

            // If rejecting a unit freed Host dependency pins, earlier units
            // that failed while those pins were held may now fit. Only accepted
            // units keep permanent pins here, so one retry pass suffices.
            // Keep `reachable_state` alive across Pass 2: every Pass-1 rejected
            // pin has already been removed from it, so adjusting it temporarily
            // for each retry unit's own pins and their closed ancestors skips
            // infeasible retries in O(depth) without taking and rolling back
            // sibling victims in planner->Fit().
            if (any_pins_released && std::ranges::any_of(unit_placed, [](std::uint8_t p) { return p == 0; })) {
                std::pmr::monotonic_buffer_resource victim_scratch;
                FlatHashSet<CacheBlockLocation> committed_victim_locs{&victim_scratch};
                for (const auto& set : victims) {
                    for (const auto& member : set.members) {
                        committed_victim_locs.insert(member.location);
                    }
                }
                FailedDemandCache retry_failed{store_};
                std::unordered_map<std::size_t, FailedDemandCache> retry_failed_by_pin_group;
                std::unordered_set<std::size_t> blocked_pin_groups;
                planner_needs_rebuild = false;
                const auto is_planned_victim = [&](CacheBlockLocation loc) {
                    return committed_victim_locs.contains(loc) || (planner && planner->TakenLocations().contains(loc));
                };
                const auto restore_retry_pins_into_reachable =
                    [&](const auto& visit_pins, std::vector<std::pair<std::uint32_t, CacheBlockLocation>>& restored) {
                        restored.clear();
                        if (!reachable_state) {
                            return;
                        }
                        std::pmr::monotonic_buffer_resource pin_scratch;
                        FlatHashSet<CacheBlockLocation> restored_set{&pin_scratch};
                        FlatHashSet<const BoundaryTree::Node*> visited_ancestors{&pin_scratch};
                        std::vector<const BoundaryTree::Node*> pin_nodes;
                        visit_pins(
                            [&](std::uint32_t group_id, CacheBlockLocation location, const BoundaryTree::Node* node) {
                                if (reachable_state->removed.contains(location) && restored_set.insert(location)) {
                                    reachable_state->shadow.Restore(group_id, location);
                                    restored.emplace_back(group_id, location);
                                }
                                if (enforce_closure && node != nullptr && node->parent != nullptr) {
                                    pin_nodes.push_back(node->parent);
                                }
                            });
                        if (!enforce_closure) {
                            return;
                        }
                        for (const BoundaryTree::Node* start : pin_nodes) {
                            for (const BoundaryTree::Node* anc = start;
                                 anc != nullptr && anc->OnHost() && visited_ancestors.insert(anc); anc = anc->parent) {
                                ++last_unit_ancestor_pin_walks_;
                                bool had_closed_entry = false;
                                bool restored_any_on_anc = false;
                                store_.ForEachClosedBoundaryKey(*anc, [&](std::size_t pg, const CacheKey& key) {
                                    const auto loc = groups[pg].Index().LocationOf(host_pool, key);
                                    if (!loc) {
                                        return;
                                    }
                                    had_closed_entry = true;
                                    if (reachable_state->removed.contains(*loc) && restored_set.insert(*loc)) {
                                        reachable_state->shadow.Restore(groups[pg].Id(), *loc);
                                        restored.emplace_back(groups[pg].Id(), *loc);
                                        restored_any_on_anc = true;
                                    }
                                });
                                if (had_closed_entry && !restored_any_on_anc) {
                                    break;
                                }
                            }
                        }
                    };
                std::vector<std::pair<std::uint32_t, CacheBlockLocation>> retry_restored;

                for (std::size_t u = 0; u < units.size(); ++u) {
                    if (unit_placed[u]) {
                        continue;
                    }
                    const HostPlacementUnit& unit = units[u];
                    if (unit.parent_unit != HostPlacementUnit::kNoParentUnit && !unit_placed[unit.parent_unit]) {
                        continue;
                    }
                    if (unit.first_row == unit.past_end_row) {
                        unit_placed[u] = 1;
                        continue;
                    }
                    const std::size_t unit_len = unit.past_end_row - unit.first_row;
                    std::vector<FailedDemandCache::BucketCount> delta = FailedDemandCache::BuildDelta(
                        group_ids.subspan(unit.first_row, unit_len), buckets.subspan(unit.first_row, unit_len));
                    if (permanent_failed.IsKnownInfeasible(delta) || retry_failed.IsKnownInfeasible(delta)) {
                        continue;
                    }
                    const std::size_t pin_group = (pin_hooks != nullptr && pin_hooks->retry_pin_group_key)
                                                      ? pin_hooks->retry_pin_group_key(u)
                                                      : HostUnitPinHooks::kNoRetryPinGroup;
                    if (pin_group != HostUnitPinHooks::kNoRetryPinGroup) {
                        if (blocked_pin_groups.contains(pin_group)) {
                            continue;
                        }
                        if (const auto it = retry_failed_by_pin_group.find(pin_group);
                            it != retry_failed_by_pin_group.end() && it->second.IsKnownInfeasible(delta)) {
                            continue;
                        }
                    }
                    if (optimistic_shadow) {
                        for (std::size_t row = unit.first_row; row < unit.past_end_row; ++row) {
                            ++accepted_demand[group_ids[row]].blocks_by_bucket[static_cast<std::size_t>(buckets[row])];
                        }
                        const bool fits_bound = optimistic_shadow->Fits(accepted_demand);
                        for (std::size_t row = unit.first_row; row < unit.past_end_row; ++row) {
                            --accepted_demand[group_ids[row]].blocks_by_bucket[static_cast<std::size_t>(buckets[row])];
                        }
                        if (!fits_bound) {
                            permanent_failed.RecordFailure(std::move(delta));
                            continue;
                        }
                    }

                    HostUnitPinHooks::RetryPinStatus pin_status = HostUnitPinHooks::RetryPinStatus::kReadyNoNewPins;
                    if (pin_hooks != nullptr && pin_hooks->acquire_retry_pins) {
                        pin_status = pin_hooks->acquire_retry_pins(u, is_planned_victim);
                        if (pin_status == HostUnitPinHooks::RetryPinStatus::kBlocked) {
                            if (pin_group != HostUnitPinHooks::kNoRetryPinGroup) {
                                blocked_pin_groups.insert(pin_group);
                            }
                            continue;
                        }
                    }

                    retry_restored.clear();
                    if (reachable_state && pin_status == HostUnitPinHooks::RetryPinStatus::kReadyPinnedNew &&
                        pin_hooks != nullptr && pin_hooks->for_each_current_retry_pin) {
                        restore_retry_pins_into_reachable(pin_hooks->for_each_current_retry_pin, retry_restored);
                    }

                    for (std::size_t row = unit.first_row; row < unit.past_end_row; ++row) {
                        ++accepted_demand[group_ids[row]].blocks_by_bucket[static_cast<std::size_t>(buckets[row])];
                    }
                    if (reachable_state && !reachable_state->shadow.Fits(accepted_demand)) {
                        for (std::size_t row = unit.first_row; row < unit.past_end_row; ++row) {
                            --accepted_demand[group_ids[row]].blocks_by_bucket[static_cast<std::size_t>(buckets[row])];
                        }
                        for (const auto& [g, loc] : retry_restored) {
                            reachable_state->shadow.Remove(g, loc);
                        }
                        if (pin_hooks != nullptr && pin_hooks->finish_retry_pins) {
                            pin_hooks->finish_retry_pins(u, /*accepted=*/false, /*newly_unpinned=*/nullptr);
                        }
                        if (retry_restored.empty()) {
                            retry_failed.RecordFailure(std::move(delta));
                        } else if (pin_group != HostUnitPinHooks::kNoRetryPinGroup) {
                            auto [it, inserted] = retry_failed_by_pin_group.try_emplace(pin_group, store_);
                            (void)inserted;
                            it->second.RecordFailure(std::move(delta));
                        }
                        continue;
                    }

                    if (pin_status == HostUnitPinHooks::RetryPinStatus::kReadyPinnedNew && planner &&
                        !planner_needs_rebuild) {
                        planner->NotifyPinned();
                    }

                    if (planner && !planner_needs_rebuild && planner->Fits(accepted_demand)) {
                        unit_placed[u] = 1;
                        retry_failed_by_pin_group.clear();
                        if (reachable_state) {
                            for (const auto& [g, loc] : retry_restored) {
                                (void)g;
                                reachable_state->removed.Erase(loc);
                            }
                        }
                        if (pin_hooks != nullptr && pin_hooks->finish_retry_pins) {
                            pin_hooks->finish_retry_pins(u, /*accepted=*/true, /*newly_unpinned=*/nullptr);
                        }
                        continue;
                    }
                    if (!planner || planner_needs_rebuild) {
                        if (planner) {
                            for (std::size_t row = unit.first_row; row < unit.past_end_row; ++row) {
                                --accepted_demand[group_ids[row]]
                                      .blocks_by_bucket[static_cast<std::size_t>(buckets[row])];
                            }
                            flush_planner(&committed_victim_locs);
                            for (std::size_t row = unit.first_row; row < unit.past_end_row; ++row) {
                                ++accepted_demand[group_ids[row]]
                                      .blocks_by_bucket[static_cast<std::size_t>(buckets[row])];
                            }
                        }
                        planner.emplace(store_, history_, host_pool, CacheTier::kHost);
                        ++last_unit_planner_builds_;
                        for (const auto& set : victims) {
                            for (const auto& [group_id, location] : set.members) {
                                planner->Seed(group_id, location);
                                ++last_unit_planner_seeds_;
                            }
                        }
                        planner_needs_rebuild = false;
                    }
                    const std::size_t victims_before = planner->Victims().size();
                    ++last_unit_fit_calls_;
                    if (planner->Fit(accepted_demand)) {
                        unit_placed[u] = 1;
                        retry_failed_by_pin_group.clear();
                        if (reachable_state) {
                            for (const auto& [g, loc] : retry_restored) {
                                (void)g;
                                reachable_state->removed.Erase(loc);
                            }
                        }
                        if (pin_hooks != nullptr && pin_hooks->finish_retry_pins) {
                            pin_hooks->finish_retry_pins(u, /*accepted=*/true, /*newly_unpinned=*/nullptr);
                        }
                    } else {
                        bool infeasible_without_unit_pins =
                            (pin_status == HostUnitPinHooks::RetryPinStatus::kReadyNoNewPins);
                        if (!infeasible_without_unit_pins && pin_hooks != nullptr &&
                            pin_hooks->for_each_current_retry_pin) {
                            ShadowOccupancy trial{host_pool, groups};
                            trial.CopyFrom(planner->Shadow());
                            remove_extra_pins_into_shadow(trial, planner->TakenLocations(),
                                                          pin_hooks->for_each_current_retry_pin);
                            infeasible_without_unit_pins = !trial.Fits(accepted_demand);
                        }
                        for (std::size_t row = unit.first_row; row < unit.past_end_row; ++row) {
                            --accepted_demand[group_ids[row]].blocks_by_bucket[static_cast<std::size_t>(buckets[row])];
                        }
                        if (reachable_state) {
                            for (const auto& [g, loc] : retry_restored) {
                                reachable_state->shadow.Remove(g, loc);
                            }
                        }
                        if (!planner->RollbackVictimsInPlace(victims_before)) {
                            planner_needs_rebuild = true;
                        }
                        unpinned_blocks.clear();
                        if (pin_hooks != nullptr && pin_hooks->finish_retry_pins) {
                            pin_hooks->finish_retry_pins(u, /*accepted=*/false, &unpinned_blocks);
                        }
                        if (planner && !planner_needs_rebuild) {
                            for (const auto& [group_id, location] : unpinned_blocks) {
                                if (!planner->NotifyUnpinned(group_id, location)) {
                                    planner_needs_rebuild = true;
                                    break;
                                }
                            }
                        }
                        if (infeasible_without_unit_pins) {
                            retry_failed.RecordFailure(std::move(delta));
                        } else if (pin_group != HostUnitPinHooks::kNoRetryPinGroup) {
                            auto [it, inserted] = retry_failed_by_pin_group.try_emplace(pin_group, store_);
                            (void)inserted;
                            it->second.RecordFailure(std::move(delta));
                        }
                    }
                }
                flush_planner(&committed_victim_locs);
                minimize_accumulated_victims(victims, accepted_demand);
            }
            reachable_state.reset();
        }
    }

    BlockPool& host = *store_.HostPool();
    for (const auto& set : victims) {
        for (const auto& [group_id, location] : set.members) {
            if (store_.Groups()[group_id].Index().Contains(host, location)) {
                FatalCheck(evictor_.EvictHostCachedBlock(group_id, location, &CacheEvictor::HostEvictionStats::lru),
                           "a planned Host victim became pinned");
            }
        }
    }
    for (std::uint32_t group_id = 0; group_id < store_.Groups().size(); ++group_id) {
        std::vector<std::size_t> rows;
        std::vector<std::int32_t> group_buckets;
        for (std::size_t u = 0; u < units.size(); ++u) {
            if (!unit_placed[u]) {
                continue;
            }
            for (std::size_t row = units[u].first_row; row < units[u].past_end_row; ++row) {
                if (group_ids[row] == group_id) {
                    rows.push_back(row);
                    group_buckets.push_back(buckets[row]);
                }
            }
        }
        if (rows.empty()) {
            continue;
        }
        std::vector<CacheBlockRef> blocks = host.AcquireBlocksInBuckets(group_id, group_buckets);
        FatalCheck(blocks.size() == rows.size(), "a planned Host unit placement did not fit");
        for (std::size_t j = 0; j < rows.size(); ++j) {
            batch.blocks[rows[j]] = std::move(blocks[j]);
        }
        batch.stats.allocated += rows.size();
    }
    batch.stats.unallocated = batch.stats.requested - batch.stats.allocated;
    return batch;
}

HostCache::HostAllocationBatch HostCache::AcquireHostLanding(std::span<const std::uint32_t> groups,
                                                             std::span<const std::int32_t> buckets) {
    if (store_.UsesGds()) return acquireGdsBlocks(groups, buckets, true, true);
    _assert(groups.size() == buckets.size(), "one Host bucket per landing block");
    HostAllocationBatch batch;
    batch.blocks.resize(groups.size());
    batch.stats.requested = groups.size();
    batch.stats.unallocated = groups.size();
    std::vector<TierEvictionPlanner::VictimSet> victims;
    {
        TierEvictionPlanner planner{store_, history_, *store_.HostPool(), CacheTier::kHost};
        auto demand = EmptyBlockDemands(store_);
        for (std::size_t i = 0; i < groups.size(); ++i) ++demand[groups[i]].blocks_by_bucket[buckets[i]];
        if (!planner.FitWhole(demand)) {
            const TierEvictionPlanner::Stats stats = planner.GetStats();
            batch.stats.group_scans = stats.group_scans;
            batch.stats.block_candidates = stats.block_candidates;
            batch.stats.parent_candidates = stats.parent_candidates;
            return batch;
        }
        planner.Minimize(demand);
        victims = planner.TakeVictims();
        const TierEvictionPlanner::Stats stats = planner.GetStats();
        batch.stats.group_scans = stats.group_scans;
        batch.stats.block_candidates = stats.block_candidates;
        batch.stats.parent_candidates = stats.parent_candidates;
    }
    for (const auto& set : victims)
        for (const auto& [group, location] : set.members)
            if (store_.Groups()[group].Index().Contains(*store_.HostPool(), location))
                FatalCheck(evictor_.EvictHostCachedBlock(group, location, &CacheEvictor::HostEvictionStats::lru),
                           "a planned Host landing victim became pinned");
    for (std::size_t i = 0; i < groups.size(); ++i) {
        auto blocks = store_.HostPool()->AcquireBlocksInBuckets(groups[i], buckets.subspan(i, 1));
        FatalCheck(blocks.size() == 1, "a whole Host landing must fit its preview");
        batch.blocks[i] = std::move(blocks.front());
    }
    batch.stats.allocated = groups.size();
    batch.stats.unallocated = 0;
    return batch;
}

HostCache::HostAllocationBatch HostCache::acquireGdsBlocks(std::span<const std::uint32_t> groups,
                                                           std::span<const std::int32_t> buckets,
                                                           bool allow_logical_loss, bool whole) {
    _assert(groups.size() == buckets.size(), "one Host bucket per requested block");
    std::vector<std::size_t> ends(groups.size());
    std::iota(ends.begin(), ends.end(), 1);
    if (whole && !ends.empty()) ends = {groups.size()};
    auto selected =
        PlanTieredHostAllocation(store_, evictor_.GdsRanker(), groups, buckets, ends, allow_logical_loss, false);
    if (whole && !std::ranges::all_of(selected.accepted, [](bool accepted) { return accepted; })) {
        HostAllocationBatch rejected;
        rejected.blocks.resize(groups.size());
        rejected.stats.requested = groups.size();
        rejected.stats.unallocated = groups.size();
        return rejected;
    }
    const auto victims = TieredVictims(selected.plan, std::pmr::get_default_resource());
    FatalCheck(evictor_
                   .EvictPlanned(victims, false,
                                 CacheEvictor::VictimReasons{
                                     .victim = &CacheEvictor::DeviceEvictionStats::admission,
                                     .stranded_suffix = &CacheEvictor::DeviceEvictionStats::stranded_suffix,
                                     .request_reclaim = &CacheEvictor::DeviceEvictionStats::request_reclaim})
                   .empty(),
               "a joint Host plan cannot reclaim live Device owners");
    HostAllocationBatch batch;
    batch.blocks.resize(groups.size());
    batch.stats.requested = groups.size();
    for (std::size_t g = 0; g < store_.Groups().size(); ++g) {
        std::vector<std::size_t> rows;
        std::vector<std::int32_t> owners;
        for (std::size_t row = 0; row < groups.size(); ++row)
            if (selected.accepted[row] && groups[row] == g) {
                rows.push_back(row);
                owners.push_back(buckets[row]);
            }
        auto blocks = store_.HostPool()->AcquireBlocksInBuckets(static_cast<std::uint32_t>(g), owners);
        FatalCheck(blocks.size() == rows.size(), "joint Host placement did not fit its preview");
        for (std::size_t i = 0; i < rows.size(); ++i) batch.blocks[rows[i]] = std::move(blocks[i]);
        batch.stats.allocated += rows.size();
    }
    batch.stats.unallocated = batch.stats.requested - batch.stats.allocated;
    return batch;
}

CacheBlockRef HostCache::AcquireHostBlock(std::uint32_t group_id, std::int32_t bucket) {
    const std::array groups{group_id};
    const std::array buckets{bucket};
    HostAllocationBatch batch = AcquireHostBlocks(groups, buckets);
    return batch.blocks.empty() ? CacheBlockRef{} : std::move(batch.blocks.front());
}

HostCache::HostAllocationBatch HostCache::AcquireHostBoundaries(std::span<const std::uint32_t> group_ids,
                                                                std::span<const std::int32_t> buckets,
                                                                std::span<const HostSegmentRows> boundaries) {
    return acquireHostPlacement(planHostBoundaries(group_ids, buckets, boundaries, write_back_evictions_), group_ids,
                                buckets, boundaries);
}

std::size_t HostCache::NumHostBoundariesThatFit(std::span<const std::uint32_t> group_ids,
                                                std::span<const std::int32_t> buckets,
                                                std::span<const HostSegmentRows> boundaries) const {
    return planHostBoundaries(group_ids, buckets, boundaries, write_back_evictions_).num_placed;
}

HostCache::HostPlacementPlan HostCache::planHostBoundaries(std::span<const std::uint32_t> group_ids,
                                                           std::span<const std::int32_t> buckets,
                                                           std::span<const HostSegmentRows> boundaries,
                                                           bool place_by_segments) const {
    _assert(store_.HostPool() != nullptr, "Host placement requires a host pool");
    _assert(group_ids.size() == buckets.size(), "Host allocation needs one bucket per requested block");
    std::size_t next_row = 0;
    for (const HostSegmentRows& boundary : boundaries) {
        _assert(boundary.first_row == next_row && boundary.past_end_row >= boundary.first_row,
                "Host boundaries cover the rows in order");
        next_row = boundary.past_end_row;
    }
    _assert(next_row == group_ids.size(), "Host boundaries cover every row");
    std::vector<BlockPlacementDemand> block_demands(store_.Groups().size());
    for (std::size_t i = 0; i < store_.Groups().size(); ++i)
        block_demands[i].blocks_by_bucket.resize(store_.Groups()[i].Allocator().ShardCount());
    for (std::size_t row = 0; row < group_ids.size(); ++row) {
        _assert(group_ids[row] < store_.Groups().size(), "Host block group id out of range");
        _assert(buckets[row] >= 0 && buckets[row] < store_.Groups()[group_ids[row]].Allocator().ShardCount(),
                "Host block bucket is outside the group's shard count");
        ++block_demands[group_ids[row]].blocks_by_bucket[buckets[row]];
    }
    if (store_.UsesGds()) return planHostSegments(group_ids, buckets, boundaries);
    TierEvictionPlanner planner{store_, history_, *store_.HostPool(), CacheTier::kHost};
    HostPlacementPlan plan;
    if (planner.Fits(block_demands)) {
        plan.num_placed = boundaries.size();
        return plan;
    }
    if (place_by_segments) {
        plan = planHostSegments(group_ids, buckets, boundaries);
        if (plan.num_placed == boundaries.size()) return plan;
    }
    if (plan.num_placed == 0 && plan.victims.empty() && planner.FitWhole(block_demands)) {
        plan.num_placed = boundaries.size();
        planner.Minimize(block_demands);
        for (const auto& set : planner.Victims()) {
            for (const auto& [group_id, location] : set.members) {
                plan.victims.push_back(
                    {.group_id = group_id, .location = location, .reason = &CacheEvictor::HostEvictionStats::lru});
            }
        }
        return plan;
    }
    TierEvictionPlanner incremental_planner{store_, history_, *store_.HostPool(), CacheTier::kHost};
    for (BlockPlacementDemand& block_demand : block_demands) std::ranges::fill(block_demand.blocks_by_bucket, 0);
    const std::size_t segment_rows = plan.num_placed == 0 ? 0 : boundaries[plan.num_placed - 1].past_end_row;
    for (std::size_t row = 0; row < segment_rows; ++row) ++block_demands[group_ids[row]].blocks_by_bucket[buckets[row]];
    for (const auto& victim : plan.victims) incremental_planner.Seed(victim.group_id, victim.location);

    for (const HostSegmentRows& boundary : boundaries.subspan(plan.num_placed)) {
        for (std::size_t row = boundary.first_row; row < boundary.past_end_row; ++row)
            ++block_demands[group_ids[row]].blocks_by_bucket[buckets[row]];
        const std::size_t victims_before = incremental_planner.Victims().size();
        if (!incremental_planner.Fit(block_demands)) {
            for (std::size_t row = boundary.first_row; row < boundary.past_end_row; ++row)
                --block_demands[group_ids[row]].blocks_by_bucket[buckets[row]];
            incremental_planner.RollbackVictimsTo(victims_before);
            break;
        }
        ++plan.num_placed;
    }
    incremental_planner.Minimize(block_demands);
    for (const auto& set : incremental_planner.Victims()) {
        for (const auto& [group_id, location] : set.members) {
            plan.victims.push_back(
                {.group_id = group_id, .location = location, .reason = &CacheEvictor::HostEvictionStats::lru});
        }
    }
    return plan;
}

bool HostCache::ContainsHostCachedBlock(const CacheKey& key) const {
    if (store_.HostPool() == nullptr) {
        return false;
    }
    _assert(key.group_id < store_.Groups().size(), "host cache key group id out of range");
    return store_.Groups()[key.group_id].Index().Contains(*store_.HostPool(), key);
}

bool HostCache::IsHostCachedBlock(CacheBlockLocation location) const {
    if (store_.HostPool() == nullptr) {
        return false;
    }
    return std::ranges::any_of(
        store_.Groups(), [&](const CacheGroup& group) { return group.Index().Contains(*store_.HostPool(), location); });
}

std::int32_t HostCache::NumHostCachedBlocks() const {
    if (store_.HostPool() == nullptr) {
        return 0;
    }
    std::int32_t count = 0;
    for (const CacheGroup& group : store_.Groups()) {
        count += group.Index().NumEntries(*store_.HostPool());
    }
    return count;
}

std::int32_t HostCache::NumPinnedHostCachedBlocks() const {
    if (store_.HostPool() == nullptr) {
        return 0;
    }
    std::int32_t count = 0;
    for (const CacheGroup& group : store_.Groups()) {
        count += group.Index().NumPinnedEntries(*store_.HostPool());
    }
    return count;
}

void HostCache::resolveSlruLogicalBlockIndex(const CacheKey& key, BoundaryTree::Node*& node,
                                             std::int32_t& logical_block_index) {
    if (logical_block_index >= 0 || store_.GroupIsState(key.group_id)) {
        return;
    }
    node = store_.Boundaries().Find(key.content_hash);
    if (node != nullptr && node->boundary_tokens > 0) {
        const std::int32_t span = node->tail_tokens > 0 ? node->tail_tokens : store_.PrefixGranularity();
        const std::int32_t page_start_tokens = node->boundary_tokens - span;
        const std::int32_t block_granularity = store_.Geometry()[key.group_id].BlockGranularity();
        logical_block_index = page_start_tokens / block_granularity + key.page_offset;
    }
}

bool HostCache::CacheHostBlock(CacheBlockRef& block_ref, const CacheKey& key,
                               std::optional<PrefixCacheIndex::CachedBlockMetadata> inherited_metadata,
                               CacheStore::PublishBatchContext* batch) {
    _assert(store_.HostPool() != nullptr, "CacheHostBlock requires a host pool");
    _assert(key.group_id < store_.Groups().size(), "CacheHostBlock group id out of range");
    PrefixCacheIndex& index = store_.Groups()[key.group_id].Index();
    PrefixCacheIndex::CachedBlockMetadata metadata{
        .eviction = {.logical_block_index = -1, .boundary_kind = CacheBoundaryKind::kChunk},
    };
    if (inherited_metadata) {
        metadata = *inherited_metadata;
        // Registering touches an existing entry with the epoch given: never
        // age one a Host hit of this very build may just have touched.
        if (const std::optional<CacheBlockLocation> existing =
                store_.LocationOf(*store_.HostPool(), key.group_id, key)) {
            metadata.eviction.last_access_epoch =
                std::max(metadata.eviction.last_access_epoch,
                         index.MetadataFor(*store_.HostPool(), *existing)->eviction.last_access_epoch);
        }
    } else {
        metadata.eviction.last_access_epoch = history_.IssueAccessEpoch();
    }
    BoundaryTree::Node* node = nullptr;
    if (store_.UsesSlru()) [[unlikely]] {
        resolveSlruLogicalBlockIndex(key, node, metadata.eviction.logical_block_index);
        if (store_.HasPrefixClosedGroups() && !store_.HostPrefixAllowsPublish(key, node, batch)) {
            return false;
        }
    }
    // The entry holds the node of its hash: a store's the node its Device
    // publication linked, while either tier holds the hash; an L3 GET's, or a
    // store's whose Device entry left before the ACK, one it starts without a
    // parent, until a publication through its hash gives it its boundary (and,
    // past page 0, links it). Host SLRU evicts by those links, so there a GET
    // links its boundaries first and a store holds its own until the ACK.
    const std::uint64_t prev_membership = index.Membership(*store_.HostPool());
    index.Register(*store_.HostPool(), block_ref, key, metadata.eviction.last_access_epoch,
                   metadata.eviction.logical_block_index, metadata.eviction.boundary_kind, /*newly_cached=*/nullptr,
                   metadata.session);
    if (store_.UsesSlru() && store_.HasPrefixClosedGroups() && store_.Groups()[key.group_id].Matcher().IsPrefixClosed())
        [[unlikely]] {
        if (node == nullptr) {
            node = store_.Boundaries().Find(key.content_hash);
        }
        if (node != nullptr && node->boundary_tokens > 0) {
            const std::int32_t span = node->tail_tokens > 0 ? node->tail_tokens : store_.PrefixGranularity();
            const bool valid_root = node->parent != nullptr || node->boundary_tokens <= span;
            if (valid_root &&
                node->ClosedEntries(BoundaryTree::kHost) == store_.NumClosedBoundaryKeys(node->tail_tokens)) {
                // Only record persistent Host verification when the parent is
                // already Host-verified (or root), never for Device-only
                // coverage.
                if (node->parent == nullptr || store_.Boundaries().IsHostClosedPrefixVerified(*node->parent)) {
                    store_.Boundaries().MarkHostClosedPrefixVerified(*node);
                }
                if (batch != nullptr) {
                    batch->covered.insert(node);
                }
            }
        }
    }
#ifndef NDEBUG
    if (store_.UsesSlru() && store_.HasPrefixClosedGroups()) {
        const std::size_t saved_visits = batch != nullptr ? batch->ancestor_visits : 0;
        _assert(store_.HostPrefixAllowsPublish(key, node, batch), "Host SLRU publish violated prefix closure");
        if (batch != nullptr) {
            batch->ancestor_visits = saved_visits;
        }
    }
#endif
    // A copy a demotion reached on its way (TierTransferManager::
    // DemoteInFlightEvictions) lands demoted, unless the entry is newer.
    if (metadata.demoted) {
        index.MarkDemoted(*store_.HostPool(), key, CacheStore::kDemotedAccessEpoch);
    }
    if (store_.GroupIsState(key.group_id)) {
        if (node == nullptr) {
            node = store_.Boundaries().Find(key.content_hash);
        }
        _assert(node != nullptr, "an indexed checkpoint has a tree node");
        store_.Boundaries().RaiseLatestStateAccessEpoch(
            *node, std::max(metadata.eviction.last_access_epoch, metadata.max_access_epoch));
    }
    if (store_.DiskPool() != nullptr && !metadata.demoted && index.Membership(*store_.HostPool()) != prev_membership) {
        if (node == nullptr) {
            node = store_.Boundaries().Find(key.content_hash);
        }
        const bool on_disk = (node == nullptr || node->OnDisk()) && index.Contains(*store_.DiskPool(), key);
        if (!on_disk) {
            const bool is_primary_group =
                store_.UsesGds() || store_.NumStateGroups() == 0 || store_.GroupIsState(key.group_id);
            if (is_primary_group &&
                store_.CouldAdmitForDiskCleaning(node, metadata.eviction.logical_block_index, key.group_id)) {
                store_.NoteQualifyingHostInsert();
            }
            bool has_disk_descendant =
                node != nullptr && node->checkpoint_boundaries_in_subtree[BoundaryTree::kDisk] > 0;
            if (!has_disk_descendant && store_.NumStateGroups() == 0 && node != nullptr &&
                node->first_child != nullptr) {
                // In KV-only mode there are no State checkpoints, so check
                // boundedly whether any descendant already lives on Disk.
                constexpr std::size_t kMaxDescendantChecks = 64;
                std::size_t checked = 0;
                std::vector<const BoundaryTree::Node*> stack{node->first_child};
                while (!stack.empty()) {
                    const BoundaryTree::Node* cur = stack.back();
                    stack.pop_back();
                    if (cur->OnDisk() || ++checked >= kMaxDescendantChecks) {
                        has_disk_descendant = true;
                        break;
                    }
                    if (cur->next_sibling != nullptr) stack.push_back(cur->next_sibling);
                    if (cur->first_child != nullptr) stack.push_back(cur->first_child);
                }
            }
            if (has_disk_descendant) {
                store_.NoteRepairHostInsert();
            }
        }
    }
    return true;
}

void HostCache::TouchHostKeys(std::span<const CacheKey> keys) {
    _assert(store_.HostPool() != nullptr, "TouchHostKeys requires a host pool");
    const std::uint64_t access_epoch = history_.IssueAccessEpoch();
    for (const CacheKey& key : keys) {
        _assert(key.group_id < store_.Groups().size(), "Host touch key group id out of range");
        PrefixCacheIndex& index = store_.Groups()[key.group_id].Index();
        // TouchExisting refreshes the entries of the keys whose source block
        // is present: the entry's own block stands for it.
        const CacheBlockRef block = index.Find(*store_.HostPool(), key);
        if (!block) {
            continue;
        }
        index.TouchExisting(*store_.HostPool(), std::span{&key, 1}, std::span{&block, 1}, access_epoch,
                            /*session=*/nullptr, /*promote_slru=*/true);
        // A hit keeps its tail young under the per-prior cap.
        store_.Boundaries().TouchTail(key.content_hash);
    }
}

bool HostCache::TryEvictHostEntry(const CacheKey& key) {
    _assert(store_.HostPool() != nullptr, "TryEvictHostEntry requires a host pool");
    _assert(key.group_id < store_.Groups().size(), "Host entry key group id out of range");
    const std::optional<CacheBlockLocation> location = store_.LocationOf(*store_.HostPool(), key.group_id, key);
    return !location ||
           evictor_.EvictHostCachedBlock(key.group_id, *location, &CacheEvictor::HostEvictionStats::released);
}

void HostCache::CacheHostTail(const ContentHash& prior, const TailPublication& tail) {
    // A failed/partial GET can leave only some groups present. Record a hint
    // only when Host holds data under it; ordinary matching still validates
    // every group's exact boundary before claiming anything.
    bool on_host = false;
    store_.ForEachBoundaryKey(
        CacheKey{.content_hash = tail.hash}, tail.tail_tokens,
        [&](std::size_t, const CacheKey& key) { on_host = on_host || ContainsHostCachedBlock(key); });
    if (on_host) {
        evictor_.RecordTail(prior, tail);
    }
}

std::vector<HostPublication> HostCache::SettleEvictedSegment(CacheEvictor::EvictedSegment segment,
                                                             bool placed_on_host) {
    std::vector<HostPublication> published;
    const bool slru_prefix_order = store_.UsesSlru() && store_.HasPrefixClosedGroups();
    // Pass 1 (eviction order, child before parent): decide cancellation for
    // each member while dropping cancelled holds immediately so ancestors judge
    // live checkpoint residency accurately. Surviving members keep their
    // pending holds through Pass 2 so Host SLRU can publish parents before
    // children and closed groups before non-closed groups.
    std::vector<std::size_t> to_publish;
    if (slru_prefix_order && placed_on_host) {
        to_publish.reserve(segment.members.size());
    }
    for (std::size_t i = 0; i < segment.members.size(); ++i) {
        CacheEvictor::EvictedBlock& member = segment.members[i];
        const ContentHash& hash = member.key.content_hash;
        _assert(static_cast<bool>(member.pending), "a recorded store holds its tree node until it settles");
        BoundaryTree::Node& node = member.pending.node();
        const bool cancelled = (node.tail_tokens > 0 && !store_.Boundaries().Tails().Contains(hash)) ||
                               (store_.NumStateGroups() > 0 && !node.HasCheckpointBoundaryInSubtree());
        const bool publishes = placed_on_host && !cancelled;
        if (publishes && slru_prefix_order) {
            to_publish.push_back(i);
            continue;
        }
        if (publishes) {
            _assert(static_cast<bool>(member.host_block), "a placed segment carries a Host block for every member");
            if (CacheHostBlock(member.host_block, member.key, member.metadata)) {
                node.written_back_group_bits |= std::uint64_t{1} << member.key.group_id;
                published.push_back(HostPublication{.key = member.key, .block = std::move(member.host_block)});
            } else {
                member.host_block.reset();
            }
        } else if (placed_on_host && member.host_block &&
                   store_.Groups()[member.key.group_id].Index().Contains(*store_.HostPool(),
                                                                         member.host_block->Location())) {
            // A cancelled member the Host held already leaves it once nothing
            // else holds it; one in use waits for the collection.
            const CacheBlockLocation location = member.host_block->Location();
            member.host_block.reset();
            evictor_.EvictHostCachedBlock(member.key.group_id, location, &CacheEvictor::HostEvictionStats::dead_entry);
        } else {
            member.host_block.reset();
        }
        member.preservation_holds.reset();
        member.pending.reset();
        if (!publishes) {
            store_.Boundaries().QueueDeadCandidate(hash);
        }
    }
    if (!to_publish.empty()) {
        std::ranges::stable_sort(to_publish, [&](std::size_t a, std::size_t b) {
            const CacheEvictor::EvictedBlock& ma = segment.members[a];
            const CacheEvictor::EvictedBlock& mb = segment.members[b];
            const std::int32_t ta = ma.pending.node().boundary_tokens;
            const std::int32_t tb = mb.pending.node().boundary_tokens;
            if (ta != tb) {
                return ta < tb;
            }
            const bool closed_a = store_.Groups()[ma.key.group_id].Matcher().IsPrefixClosed();
            const bool closed_b = store_.Groups()[mb.key.group_id].Matcher().IsPrefixClosed();
            return closed_a && !closed_b;
        });
        CacheStore::PublishBatchContext batch;
        for (const std::size_t i : to_publish) {
            CacheEvictor::EvictedBlock& member = segment.members[i];
            const ContentHash hash = member.key.content_hash;
            BoundaryTree::Node& node = member.pending.node();
            _assert(static_cast<bool>(member.host_block), "a placed segment carries a Host block for every member");
            const bool ok = CacheHostBlock(member.host_block, member.key, member.metadata, &batch);
            if (ok) {
                node.written_back_group_bits |= std::uint64_t{1} << member.key.group_id;
                published.push_back(HostPublication{.key = member.key, .block = std::move(member.host_block)});
            } else {
                member.host_block.reset();
            }
            member.preservation_holds.reset();
            member.pending.reset();
            if (!ok) {
                store_.Boundaries().QueueDeadCandidate(hash);
            }
        }
    }
    // Parameter destruction timing is ABI-defined (under the Itanium ABI, the
    // caller destroys by-value parameters at the end of the full-expression),
    // so clear members explicitly to guarantee all holds drop before returning.
    segment.members.clear();
    return published;
}

bool HostCache::DemoteHostEntryHeldByWriteBack(const CacheKey& key, std::uint32_t write_back_holds) {
    return store_.HostPool() != nullptr &&
           store_.Groups()[key.group_id].Index().Demote(*store_.HostPool(), key, CacheStore::kDemotedAccessEpoch,
                                                        write_back_holds);
}

bool HostCache::IsClearable() const {
    if (store_.HostPool() == nullptr) {
        return true;
    }
    for (const CacheGroup& group : store_.Groups()) {
        if (group.Index().NumPinnedEntries(*store_.HostPool()) != 0) {
            return false;
        }
    }
    return true;
}

}  // namespace tokenspeed
