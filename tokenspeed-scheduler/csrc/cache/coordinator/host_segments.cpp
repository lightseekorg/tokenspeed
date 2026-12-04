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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory_resource>
#include <optional>
#include <queue>
#include <span>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "cache/coordinator/host_cache.h"
#include "cache/coordinator/clean_host_copies.h"
#include "cache/coordinator/shadow_occupancy.h"
#include "cache/core/block_placement_demand.h"
#include "utils.h"

#include "cache/coordinator/gds_tiered.h"

namespace tokenspeed {

void VisitHostKvDuplicateCandidates(const CacheStore& store,
                                    const std::function<bool(const HostKvDuplicateCandidate&)>& visit) {
    if (!store.Boundaries().HasHostKvDuplicateCandidate()) {
        return;
    }
    std::pmr::monotonic_buffer_resource scratch;
    std::int64_t lookback_tokens = 0;
    // The leading tokens whose pages hold some group's sink blocks.
    std::int64_t sink_span_tokens = 0;
    std::vector<std::size_t> closed_groups;
    for (std::size_t i = 0; i < store.Groups().size(); ++i) {
        if (store.Groups()[i].Matcher().IsPrefixClosed()) {
            closed_groups.push_back(i);
        }
        if (const std::int32_t sink_blocks = store.Groups()[i].Allocator().KeptHeadBlocks(); sink_blocks > 0) {
            sink_span_tokens = std::max(
                sink_span_tokens, static_cast<std::int64_t>(sink_blocks) * store.Geometry()[i].BlockGranularity());
        }
        if (!store.GroupIsReplayable(i) && !store.GroupIsState(i) && !store.Groups()[i].Matcher().IsPrefixClosed()) {
            lookback_tokens = std::max(lookback_tokens,
                                       static_cast<std::int64_t>(store.Groups()[i].Matcher().BoundaryLookbackBlocks()) *
                                           store.Geometry()[i].BlockGranularity());
        }
    }
    std::vector<const BoundaryTree::Node*> ancestors;
    std::vector<const BoundaryTree::Node*> pending;
    std::pmr::unordered_map<const BoundaryTree::Node*, std::int32_t> device_window_splits{&scratch};
    const auto device_window_split = [&](const BoundaryTree::Node& boundary) {
        const auto found = device_window_splits.find(&boundary);
        if (found != device_window_splits.end()) {
            return found->second;
        }
        // Match the Host-suffix split: only a missing Device window block
        // below the full-page frontier forces closed KV onto the Host.
        // Several duplicate pages can depend on the same checkpoint window.
        std::int32_t split = boundary.boundary_tokens - boundary.tail_tokens;
        const BoundaryTree::Node* page = boundary.tail_tokens > 0 ? boundary.parent : &boundary;
        const std::int64_t first_window_token = std::max<std::int64_t>(0, boundary.boundary_tokens - lookback_tokens);
        while (page != nullptr && page->boundary_tokens > first_window_token) {
            const std::int32_t page_start = page->boundary_tokens - store.PrefixGranularity();
            store.ForEachBoundaryKey(
                CacheKey{.content_hash = page->hash}, /*tail_tokens=*/0, [&](std::size_t i, const CacheKey& key) {
                    if (store.GroupIsState(i) || store.Groups()[i].Matcher().IsPrefixClosed()) {
                        return;
                    }
                    const std::int32_t block = page_start / store.Geometry()[i].BlockGranularity() + key.page_offset;
                    const CacheStore::BlockRange window =
                        store.SlidingWindowBlocks(static_cast<std::int32_t>(i), boundary.boundary_tokens);
                    if (block >= window.first && block < window.past_end &&
                        !store.Groups()[i].Index().Contains(store.DevicePool(), key)) {
                        split = std::min(split, page_start);
                    }
                });
            page = page->parent;
        }
        device_window_splits.emplace(&boundary, split);
        return split;
    };
    // Whether the Device holds every sink block keyed under this page. A
    // missing one lowers the Host-suffix split of every boundary above the
    // page to it, so the Host KV from there on is no duplicate.
    const auto device_holds_sink_blocks = [&](const BoundaryTree::Node& page) {
        const std::int32_t page_start = page.boundary_tokens - store.PrefixGranularity();
        bool held = true;
        store.ForEachBoundaryKey(
            CacheKey{.content_hash = page.hash}, /*tail_tokens=*/0, [&](std::size_t i, const CacheKey& key) {
                const std::int32_t sink_blocks = store.Groups()[i].Allocator().KeptHeadBlocks();
                if (sink_blocks == 0) {
                    return;
                }
                const std::int32_t block = page_start / store.Geometry()[i].BlockGranularity() + key.page_offset;
                held = held && (block >= sink_blocks || store.Groups()[i].Index().Contains(store.DevicePool(), key));
            });
        return held;
    };
    // Only a complete Device prefix with no store on its way to the Host at or
    // above it can replace a Host copy: every page from the root down is whole
    // on the Device, sink blocks included, and continues its parent. Candidate
    // chains share ancestors, so each answer is kept for the rest of this
    // scan, while entries, stores and links cannot change.
    std::pmr::unordered_map<const BoundaryTree::Node*, bool> device_prefix_backed{&scratch};
    const auto device_prefix_backs = [&](const BoundaryTree::Node& node) {
        ancestors.clear();
        const BoundaryTree::Node* ancestor = &node;
        bool backed = true;
        while (ancestor != nullptr) {
            if (const auto known = device_prefix_backed.find(ancestor); known != device_prefix_backed.end()) {
                backed = known->second;
                break;
            }
            ancestors.push_back(ancestor);
            if (ancestor->PendingHostStores() > 0 || !store.Boundaries().DeviceKvPageExtendsPrefix(*ancestor) ||
                (ancestor->tail_tokens == 0 &&
                 ancestor->boundary_tokens - store.PrefixGranularity() < sink_span_tokens &&
                 !device_holds_sink_blocks(*ancestor))) {
                backed = false;
                break;
            }
            ancestor = ancestor->parent;
        }
        for (const BoundaryTree::Node* visited : ancestors) {
            device_prefix_backed.emplace(visited, backed);
        }
        return backed;
    };
    std::pmr::unordered_map<const BoundaryTree::Node*, bool> eligible_nodes{&scratch};
    const auto eligible = [&](const BoundaryTree::Node& node) {
        if (!node.HasHostKvDuplicate()) {
            return false;
        }
        const auto [entry, inserted] = eligible_nodes.try_emplace(&node, false);
        if (!inserted) {
            return entry->second;
        }
        if (!device_prefix_backs(node)) {
            return false;
        }
        // A checkpoint can need this page only within its lookback distance.
        // Inspect that bounded subtree, including pinned and pending states,
        // rather than scanning every checkpoint in the cache for every plan.
        if (lookback_tokens > 0) {
            const std::int64_t past_end = node.boundary_tokens + lookback_tokens;
            pending.clear();
            pending.push_back(&node);
            while (!pending.empty()) {
                const BoundaryTree::Node& boundary = *pending.back();
                pending.pop_back();
                if (boundary.PendingHostStores() > 0 ||
                    ((store.NumStateGroups() == 0 || boundary.HasCheckpoint(BoundaryTree::kDevice) ||
                      boundary.HasCheckpoint(BoundaryTree::kHost)) &&
                     device_window_split(boundary) < node.boundary_tokens)) {
                    return false;
                }
                for (const BoundaryTree::Node* child = boundary.first_child; child != nullptr;
                     child = child->next_sibling) {
                    if (child->boundary_tokens < past_end) {
                        pending.push_back(child);
                    }
                }
            }
        }
        entry->second = true;
        return true;
    };
    // Held Device copies cannot be demoted. Among the rest, newer Device
    // copies are likely to stay longer and avoid another Host write-back.
    // The indexes already order Device accesses. Merge one epoch at a time
    // across closed groups, sorting only its boundary/location ties, so a
    // placement that fits early never inspects every older duplicate.
    std::vector<PrefixCacheIndex::CommonCursor> cursors(closed_groups.size());
    std::vector<std::vector<PrefixCacheIndex::CommonEntry>> unpinned(closed_groups.size());
    std::vector<std::size_t> next_unpinned(closed_groups.size(), 0);
    const auto next_entry = [&](std::size_t i, bool pinned) -> std::optional<PrefixCacheIndex::CommonEntry> {
        if (pinned) {
            while (const auto entry =
                       store.Groups()[closed_groups[i]].Index().NextCommonRecentEntry(store.DevicePool(), cursors[i])) {
                if (entry->source.pinned) {
                    return entry;
                }
                unpinned[i].push_back(*entry);
            }
            return std::nullopt;
        }
        // The first pass exhausted the index before reaching this class.
        // Its borrowed snapshots retain the same order and ownership facts.
        if (next_unpinned[i] < unpinned[i].size()) {
            return unpinned[i][next_unpinned[i]++];
        }
        return std::nullopt;
    };
    for (const bool pinned : {true, false}) {
        std::vector<std::optional<PrefixCacheIndex::CommonEntry>> next(closed_groups.size());
        for (std::size_t i = 0; i < closed_groups.size(); ++i) {
            next[i] = next_entry(i, pinned);
        }
        std::vector<HostKvDuplicateCandidate> candidates;
        while (true) {
            std::optional<std::uint64_t> epoch;
            for (const auto& entry : next) {
                if (entry) {
                    epoch = std::max(epoch.value_or(0), entry->source.metadata.eviction.last_access_epoch);
                }
            }
            if (!epoch) {
                break;
            }
            candidates.clear();
            for (std::size_t i = 0; i < closed_groups.size(); ++i) {
                while (next[i] && next[i]->source.metadata.eviction.last_access_epoch == *epoch) {
                    const PrefixCacheIndex::CommonEntry& device = *next[i];
                    const bool boundary_key =
                        device.key->namespace_id == kDefaultCacheNamespaceId && device.key->page_offset >= 0 &&
                        device.key->page_offset < store.BlocksPerBoundary(static_cast<std::int32_t>(closed_groups[i]));
                    const BoundaryTree::Node* node =
                        boundary_key ? store.Boundaries().Find(device.key->content_hash) : nullptr;
                    if (node != nullptr && !device.peer.pinned && eligible(*node)) {
                        candidates.push_back(HostKvDuplicateCandidate{
                            .group_id = store.Groups()[closed_groups[i]].Id(),
                            .location = device.peer.location,
                            .boundary_tokens = node->boundary_tokens,
                            .device_in_use = pinned,
                        });
                    }
                    next[i] = next_entry(i, pinned);
                }
            }
            std::ranges::sort(candidates, [](const HostKvDuplicateCandidate& lhs, const HostKvDuplicateCandidate& rhs) {
                return std::tuple{lhs.boundary_tokens, lhs.group_id, lhs.location.lcm_block_id,
                                  lhs.location.slot_index} < std::tuple{rhs.boundary_tokens, rhs.group_id,
                                                                        rhs.location.lcm_block_id,
                                                                        rhs.location.slot_index};
            });
            for (const HostKvDuplicateCandidate& candidate : candidates) {
                if (!visit(candidate)) {
                    return;
                }
            }
        }
    }
}

std::vector<HostCopyVictim> HostCopiesBeforeDirty(const CacheStore& store) {
    if (!store.DiskPool() || !store.HostPool()) return {};
    const auto& host = *store.HostPool();
    // Use the same three-tier gap/pending rules as dead collection. A Disk
    // ancestor keeps its Host descendants live; a missing ancestor does not.
    struct Boundary {
        const BoundaryTree::Node* node;
        bool gap;
    };
    std::vector<Boundary> pending;
    for (auto* root = store.Boundaries().FirstRoot(); root != nullptr; root = root->next_sibling)
        pending.push_back({root, false});
    std::unordered_set<const BoundaryTree::Node*> dead;
    while (!pending.empty()) {
        const auto [node, ancestor_gap] = pending.back();
        pending.pop_back();
        const bool gap =
            ancestor_gap || (node->PendingHostStores() == 0 &&
                             ((store.HasPrefixClosedGroups() && !node->HasClosedEntries()) ||
                              (node->tail_tokens > 0 && !store.Boundaries().Tails().Contains(node->hash))));
        if (node->PendingHostStores() == 0 &&
            (gap || (store.NumStateGroups() > 0 && !node->HasCheckpointBoundaryInSubtree())))
            dead.insert(node);
        for (auto* child = node->first_child; child != nullptr; child = child->next_sibling)
            pending.push_back({child, gap});
    }

    std::vector<HostCopyVictim> result;
    std::vector<HostCopyVictim> device_states;
    std::unordered_set<CacheBlockLocation, CacheBlockLocationHash> seen;
    for (const auto& group : store.Groups()) {
        group.Index().ForEachEntry(host, [&](const CacheKey& key, const auto& entry) {
            if (entry.pinned || seen.contains(entry.location) || key.namespace_id != kDefaultCacheNamespaceId) return;
            const auto* node = store.Boundaries().Find(key.content_hash);
            const bool is_dead = node != nullptr && dead.contains(node);
            if (!is_dead && (!store.GroupIsState(group.Id()) || !group.Index().Contains(store.DevicePool(), key)))
                return;
            HostCopyVictim copy{entry.metadata.eviction.last_access_epoch, {{group.Id(), entry.location}}};
            bool covered = true;
            if (store.GroupIsState(group.Id())) {
                // Removing a State takes its unpinned siblings too. Every
                // sibling must be on Device before this is a duplicate loss.
                store.ForEachBoundaryKey(key, 0, [&](std::size_t g, const CacheKey& sibling) {
                    if (g == group.Id() || !store.GroupIsState(g)) return;
                    const auto other = store.Groups()[g].Index().Inspect(host, sibling);
                    if (!other || other->pinned) return;
                    covered = covered && (is_dead || store.Groups()[g].Index().Contains(store.DevicePool(), sibling));
                    copy.members.emplace_back(static_cast<std::uint32_t>(g), other->location);
                    copy.epoch = std::max(copy.epoch, other->metadata.eviction.last_access_epoch);
                });
            }
            if (!covered) return;
            for (const auto& [g, location] : copy.members) seen.insert(location);
            (is_dead ? result : device_states).push_back(std::move(copy));
        });
    }
    const auto older = [](const HostCopyVictim& a, const HostCopyVictim& b) {
        return std::tuple{a.epoch, a.members.front().first, a.members.front().second.lcm_block_id,
                          a.members.front().second.slot_index} < std::tuple{b.epoch, b.members.front().first,
                                                                            b.members.front().second.lcm_block_id,
                                                                            b.members.front().second.slot_index};
    };
    std::ranges::sort(result, older);
    std::ranges::sort(device_states, older);
    for (auto& copy : device_states) result.push_back(std::move(copy));
    VisitHostKvDuplicateCandidates(store, [&](const HostKvDuplicateCandidate& copy) {
        if (seen.insert(copy.location).second) result.push_back({0, {{copy.group_id, copy.location}}});
        return true;
    });
    for (auto& copy : DiskCleanHostCopies(store)) {
        std::erase_if(copy.members, [&](const auto& member) { return seen.contains(member.second); });
        if (!copy.members.empty()) result.push_back(std::move(copy));
    }
    return result;
}

HostCache::HostPlacementPlan HostCache::planHostSegments(std::span<const std::uint32_t> group_ids,
                                                         std::span<const std::int32_t> buckets,
                                                         std::span<const HostSegmentRows> segments) const {
    _assert(store_.HostPool() != nullptr, "Host placement requires a host pool");
    _assert(group_ids.size() == buckets.size(), "Host allocation needs one bucket per requested block");

    std::size_t next_row = 0;
    for (const HostSegmentRows& segment : segments) {
        _assert(segment.first_row == next_row && segment.past_end_row >= segment.first_row,
                "Host segments cover the rows in order");
        next_row = segment.past_end_row;
    }
    _assert(next_row == group_ids.size(), "Host segments cover every row");
    // The placed segments' rows by group and bucket, the demand the shadow
    // fits: every segment's to begin with.
    std::vector<BlockPlacementDemand> block_demands(store_.Groups().size());
    for (std::size_t i = 0; i < store_.Groups().size(); ++i) {
        block_demands[i].blocks_by_bucket.assign(static_cast<std::size_t>(store_.Groups()[i].Allocator().ShardCount()),
                                                 0);
    }
    for (std::size_t row = 0; row < group_ids.size(); ++row) {
        _assert(group_ids[row] < store_.Groups().size(), "Host block group id out of range");
        _assert(buckets[row] >= 0 && buckets[row] < store_.Groups()[group_ids[row]].Allocator().ShardCount(),
                "Host block bucket is outside the group's shard count");
        ++block_demands[group_ids[row]].blocks_by_bucket[static_cast<std::size_t>(buckets[row])];
    }
    if (store_.UsesGds()) {
        std::vector<std::size_t> ends;
        for (const auto& segment : segments) ends.push_back(segment.past_end_row);
        auto selected = PlanTieredHostAllocation(store_, group_ids, buckets, ends, true, true);
        HostPlacementPlan plan;
        plan.num_placed = selected.accepted_segments;
        plan.tiered = std::move(selected.plan);
        return plan;
    }
    ShadowOccupancy shadow{*store_.HostPool(), store_.Groups()};
    // Nothing is evicted while free capacity fits every segment.
    if (shadow.Fits(block_demands)) {
        return HostPlacementPlan{.num_placed = segments.size()};
    }
    // These snapshots and indexes live for one plan only. Allocate their
    // nodes together and release them after producing the owning result.
    std::pmr::monotonic_buffer_resource scratch;
    std::size_t num_placed_segments = segments.size();

    // What one victim takes from the Host: its entries in eviction order
    // (the deepest node first, a node's checkpoints before its other
    // entries), the nodes whose Host page (their KV entries) it takes, the
    // nearest node at or above it whose Host page it leaves
    // (nearest_untaken_page: a page whose checkpoints alone it takes is that
    // page itself), the counters of its class, and whether the placed segments
    // still need it (required: false once the restore pass returns it).
    struct Victim {
        std::vector<std::pair<std::uint32_t, CacheBlockLocation>> members{};
        std::vector<const BoundaryTree::Node*> nodes_with_page_taken{};
        const BoundaryTree::Node* nearest_untaken_page{nullptr};
        CacheEvictor::HostEvictionCounts CacheEvictor::HostEvictionStats::*reason{nullptr};
        bool required{true};
    };
    std::vector<Victim> victims;
    std::pmr::unordered_set<CacheBlockLocation, CacheBlockLocationHash> taken{&scratch};
    const CheckpointAging aging = history_.CheckpointAgingFor(CacheTier::kHost);
    // Aged checkpoints a taken descendant turned back into leaves.
    std::pmr::unordered_set<const BoundaryTree::Node*> unaged{&scratch};
    const auto taken_from_host = [&](const ContentHash& hash) {
        for (std::size_t i = 0; i < store_.Groups().size(); ++i) {
            if (!store_.GroupIsState(i)) {
                continue;
            }
            const auto entry = store_.Groups()[i].Index().Inspect(
                *store_.HostPool(), CacheKey{.group_id = store_.Groups()[i].Id(), .content_hash = hash});
            if (entry && taken.contains(entry->location)) {
                return true;
            }
        }
        return false;
    };
    // Per node, how many Host checkpoint boundaries at or under it a victim
    // takes.
    std::pmr::unordered_map<const BoundaryTree::Node*, std::int32_t> taken_checkpoint_boundary_counts{&scratch};
    // Per node, the victim that took its Host page (its KV entries); a
    // victim that takes only a node's checkpoints leaves the page and is
    // not recorded.
    std::pmr::unordered_map<const BoundaryTree::Node*, std::size_t> victim_index_taking_page{&scratch};
    const auto num_remaining_host_checkpoint_boundaries = [&](const BoundaryTree::Node& node) {
        const auto it = taken_checkpoint_boundary_counts.find(&node);
        return node.checkpoint_boundaries_in_subtree[BoundaryTree::kHost] -
               (it == taken_checkpoint_boundary_counts.end() ? 0 : it->second);
    };
    // A plan changes only shadow occupancy. Reuse non-owning Host snapshots
    // while ranking and expanding its victims; the next plan reads them anew.
    struct HostEntry {
        std::uint32_t group_id;
        CacheBlockLocation location;
        bool in_use;
        std::uint64_t last_access_epoch;
        // A checkpoint that counts as demoted (CacheEvictor::IsDemotedEntry); read for State
        // entries only.
        bool demoted;
        // The Disk holds its key too: the Host copy is clean, and dropping it
        // loses nothing a prefetch cannot read back (docs/rfcs/0006-disk-tier.md).
        bool on_disk;
    };
    const BlockPool* disk_pool = store_.DiskPool();
    const auto on_disk = [&](std::size_t group, const CacheKey& key) {
        return disk_pool != nullptr && store_.Groups()[group].Index().Contains(*disk_pool, key);
    };
    struct HostEntries {
        explicit HostEntries(std::pmr::memory_resource* resource) : states{resource}, all{resource} {}
        std::pmr::vector<HostEntry> states;
        std::pmr::vector<HostEntry> all;
        bool all_loaded{false};
    };
    std::pmr::unordered_map<const BoundaryTree::Node*, HostEntries> host_entries{&scratch};
    const auto entries_for = [&](const BoundaryTree::Node& node) -> HostEntries& {
        return host_entries.try_emplace(&node, &scratch).first->second;
    };
    std::vector<const BoundaryTree::Node*> state_candidates;
    std::pmr::unordered_set<const BoundaryTree::Node*> listed{&scratch};
    // Read every State group before ranking a boundary: an unpinned group
    // can share its checkpoint with a pinned group. Borrow the index's key
    // and metadata together instead of copying keys and looking them up again.
    for (std::size_t i = 0; i < store_.Groups().size(); ++i) {
        if (!store_.GroupIsState(i)) {
            continue;
        }
        store_.Groups()[i].Index().ForEachEntry(
            *store_.HostPool(), [&](const CacheKey& key, const PrefixCacheIndex::CachedBlockSnapshot& entry) {
                const BoundaryTree::Node* node = store_.Boundaries().Find(key.content_hash);
                if (node == nullptr) {
                    return;
                }
                if (!entry.pinned && listed.insert(node).second) {
                    state_candidates.push_back(node);
                }
                if (key.namespace_id == kDefaultCacheNamespaceId && key.group_id == store_.Groups()[i].Id() &&
                    key.page_offset == 0) {
                    std::pmr::vector<HostEntry>& states = entries_for(*node).states;
                    if (states.empty()) {
                        states.reserve(store_.NumStateGroups());
                    }
                    states.push_back(HostEntry{.group_id = key.group_id,
                                               .location = entry.location,
                                               .in_use = entry.pinned,
                                               .last_access_epoch = entry.metadata.eviction.last_access_epoch,
                                               .demoted = evictor_.IsDemotedEntry(entry.metadata),
                                               .on_disk = on_disk(i, key)});
                }
            });
    }
    const auto host_entries_of = [&](const BoundaryTree::Node& node) -> const std::pmr::vector<HostEntry>& {
        HostEntries& entries = entries_for(node);
        if (!entries.all_loaded) {
            entries.all = entries.states;
            store_.ForEachBoundaryKey(
                CacheKey{.content_hash = node.hash}, node.tail_tokens, [&](std::size_t i, const CacheKey& key) {
                    if (store_.GroupIsState(i)) {
                        return;
                    }
                    if (const auto entry = store_.Groups()[i].Index().Inspect(*store_.HostPool(), key)) {
                        entries.all.push_back(HostEntry{.group_id = store_.Groups()[i].Id(),
                                                        .location = entry->location,
                                                        .in_use = entry->pinned,
                                                        .last_access_epoch = entry->metadata.eviction.last_access_epoch,
                                                        .demoted = false,
                                                        .on_disk = on_disk(i, key)});
                    }
                });
            entries.all_loaded = true;
        }
        return entries.all;
    };
    // The Host entries of one node no victim takes yet, its checkpoints first.
    const auto untaken_entries_of = [&](const BoundaryTree::Node& node) {
        const auto& snapshot = host_entries_of(node);
        std::vector<HostEntry> entries(snapshot.begin(), snapshot.end());
        std::erase_if(entries, [&](const HostEntry& entry) { return taken.contains(entry.location); });
        return entries;
    };
    // The newest access epoch of a node's entries on one tier (of its KV
    // entries alone when kv_only), nullopt when the tier holds none.
    const auto newest_epoch = [&](const BlockPool& pool, const BoundaryTree::Node& node, bool kv_only) {
        std::optional<std::uint64_t> newest;
        if (&pool == store_.HostPool()) {
            for (const HostEntry& entry : host_entries_of(node)) {
                if (!kv_only || !store_.GroupIsState(entry.group_id)) {
                    newest = std::max(newest.value_or(0), entry.last_access_epoch);
                }
            }
            return newest;
        }
        store_.ForEachBoundaryKey(
            CacheKey{.content_hash = node.hash}, node.tail_tokens, [&](std::size_t i, const CacheKey& key) {
                if (kv_only && store_.GroupIsState(i)) {
                    return;
                }
                if (const auto entry = store_.Groups()[i].Index().Inspect(pool, key)) {
                    newest = std::max(newest.value_or(0), entry->metadata.eviction.last_access_epoch);
                }
            });
        return newest;
    };

    // Keep aligned checkpoints at their State LRU rank: a later prompt can
    // diverge before the deeper frontier even within the same request cohort.
    // A continued tail retains its existing priority so old input tails do
    // not crowd out other sessions after the request has moved on.
    std::pmr::unordered_map<std::uint64_t, std::pmr::vector<const BoundaryTree::Node*>> device_checkpoints_by_epoch{
        &scratch};
    bool device_checkpoints_indexed = false;
    const auto device_continues_checkpoint = [&](const BoundaryTree::Node& checkpoint) {
        if (checkpoint.tail_tokens == 0 || checkpoint.latest_state_access_epoch == 0) {
            return false;
        }
        const BoundaryTree::Node* root = checkpoint.parent;
        if (root == nullptr) {
            return false;
        }
        if (!device_checkpoints_indexed) {
            // Most old tails have no Device checkpoint from the same request.
            // Index the Device State entries once, including pinned entries,
            // instead of walking all deeper token pages for every Host tail.
            std::pmr::unordered_set<const BoundaryTree::Node*> indexed{&scratch};
            for (std::size_t i = 0; i < store_.Groups().size(); ++i) {
                if (!store_.GroupIsState(i)) {
                    continue;
                }
                store_.Groups()[i].Index().ForEachEntry(
                    store_.DevicePool(), [&](const CacheKey& key, const PrefixCacheIndex::CachedBlockSnapshot&) {
                        const BoundaryTree::Node* node = store_.Boundaries().Find(key.content_hash);
                        if (node != nullptr && node->HasCheckpoint(BoundaryTree::kDevice) &&
                            indexed.insert(node).second) {
                            device_checkpoints_by_epoch[node->latest_state_access_epoch].push_back(node);
                        }
                    });
            }
            device_checkpoints_indexed = true;
        }
        const auto found = device_checkpoints_by_epoch.find(checkpoint.latest_state_access_epoch);
        if (found == device_checkpoints_by_epoch.end()) {
            return false;
        }
        for (const BoundaryTree::Node* node : found->second) {
            if (node->boundary_tokens <= checkpoint.boundary_tokens) {
                continue;
            }
            for (const BoundaryTree::Node* ancestor = node; ancestor != nullptr; ancestor = ancestor->parent) {
                if (ancestor == root) {
                    return true;
                }
            }
        }
        return false;
    };

    // A candidate victim's node and its rank, the smallest first: by class
    // (VictimClass: a dead entry, a duplicate or a superseded checkpoint
    // boundary, Host-only cache the Disk holds, the rest of the Host-only
    // cache), then by epoch -- a dead entry's and
    // Host-only checkpoint's newest State entry (a KV-only node's newest
    // Host entry), oldest first; a duplicate's or
    // superseded checkpoint boundary's Device copy, newest first, since the
    // Device keeps that one longest -- then the shallower boundary, keeping
    // the longer frontier as Device eviction does, then the candidate
    // node's first Host entry. An aged Host-only checkpoint ranks as
    // CheckpointAging says: the larger distance first, then the older. A
    // Host-only checkpoint boundary whose every Host checkpoint is demoted
    // (SetCheckpointDemotion) ranks in a class of its own, whatever its pages'
    // dates: the placement below takes it after the Host copies of KV a
    // request holds on the Device and before the copies of unheld Device KV.
    // Clean Host-only cache -- every Host entry its victim takes is on the
    // Disk too -- goes after every Device-covered copy and before any dirty
    // entry (docs/rfcs/0006-disk-tier.md, Invariant 3).
    enum class VictimClass : std::uint8_t { kDead, kCoveredByDevice, kDemoted, kClean, kHostOnly };
    // Nodes ranked clean whose victim turned out to take a dirty Host entry
    // (one under them, or a page above): they rank as dirty Host-only cache.
    std::pmr::unordered_set<const BoundaryTree::Node*> takes_dirty{&scratch};
    struct Candidate {
        const BoundaryTree::Node* candidate_node{nullptr};
        VictimClass victim_class{VictimClass::kDead};
        // The epoch above, complemented for kCoveredByDevice so its newest
        // goes first.
        std::uint64_t epoch_sort_key{0};
        std::int32_t aged_distance{0};
        // An aged checkpoint's own State epoch, which its rank at the cutoff
        // hides; 0 otherwise.
        std::uint64_t aged_epoch{0};
        std::int32_t boundary_tokens{0};
        CacheBlockLocation first_entry_location;
        CacheEvictor::HostEvictionCounts CacheEvictor::HostEvictionStats::*reason{nullptr};
    };
    const auto ranks_after = [](const Candidate& lhs, const Candidate& rhs) {
        return std::tuple{lhs.victim_class,
                          lhs.epoch_sort_key,
                          -lhs.aged_distance,
                          lhs.aged_epoch,
                          lhs.boundary_tokens,
                          lhs.first_entry_location.lcm_block_id,
                          lhs.first_entry_location.slot_index} > std::tuple{rhs.victim_class,
                                                                            rhs.epoch_sort_key,
                                                                            -rhs.aged_distance,
                                                                            rhs.aged_epoch,
                                                                            rhs.boundary_tokens,
                                                                            rhs.first_entry_location.lcm_block_id,
                                                                            rhs.first_entry_location.slot_index};
    };
    std::priority_queue<Candidate, std::pmr::vector<Candidate>, decltype(ranks_after)> candidates{
        ranks_after, std::pmr::vector<Candidate>{&scratch}};
    const auto add_candidate = [&](const BoundaryTree::Node& node) {
        // A Host-only checkpoint's rank and first location come from State.
        // Read its history only when its class needs it or it becomes a victim.
        std::size_t num_checkpoint_entries = 0;
        std::size_t num_demoted_checkpoint_entries = 0;
        std::uint64_t state_epoch = 0;
        std::optional<CacheBlockLocation> first_entry_location;
        for (const HostEntry& entry : entries_for(node).states) {
            if (!taken.contains(entry.location)) {
                ++num_checkpoint_entries;
                num_demoted_checkpoint_entries += entry.demoted ? 1 : 0;
                state_epoch = std::max(state_epoch, entry.last_access_epoch);
                if (!first_entry_location) {
                    first_entry_location = entry.location;
                }
            }
        }
        if (!first_entry_location) {
            for (const HostEntry& entry : host_entries_of(node)) {
                if (!taken.contains(entry.location)) {
                    first_entry_location = entry.location;
                    break;
                }
            }
        }
        if (!first_entry_location) {
            return;
        }
        Candidate candidate{.candidate_node = &node,
                            .boundary_tokens = node.boundary_tokens,
                            .first_entry_location = *first_entry_location};
        // A Device checkpoint can still need this Host history, especially
        // a window absent on the Device, or other State groups split across
        // tiers. Incomplete Host State alone does not make these entries
        // dead; they keep their ordinary eviction ranking.
        const bool no_device_checkpoint = node.checkpoint_boundaries_in_subtree[BoundaryTree::kDevice] == 0;
        const bool dead = (node.tail_tokens > 0 && !store_.Boundaries().Tails().Contains(node.hash)) ||
                          (no_device_checkpoint &&
                           ((num_checkpoint_entries > 0 && num_checkpoint_entries < store_.NumStateGroups()) ||
                            (store_.NumStateGroups() > 0 && num_remaining_host_checkpoint_boundaries(node) == 0)));
        const BoundaryTree::Node* page = node.tail_tokens > 0 ? node.parent : &node;
        const std::int32_t num_deeper_device_checkpoint_boundaries =
            page == nullptr ? 0
                            : page->checkpoint_boundaries_in_subtree[BoundaryTree::kDevice] -
                                  (page->HasCheckpoint(BoundaryTree::kDevice) ? 1 : 0);
        if (dead) {
            candidate.victim_class = VictimClass::kDead;
            candidate.epoch_sort_key = *newest_epoch(*store_.HostPool(), node, /*kv_only=*/false);
            candidate.reason = &CacheEvictor::HostEvictionStats::dead_entry;
        } else if ((store_.NumStateGroups() == 0 || node.HasCheckpoint(BoundaryTree::kDevice)) &&
                   store_.DeviceBoundaryResidency(CacheKey{.content_hash = node.hash}, node.tail_tokens) ==
                       CacheStore::BoundaryResidency::kComplete) {
            candidate.victim_class = VictimClass::kCoveredByDevice;
            candidate.epoch_sort_key = ~*newest_epoch(store_.DevicePool(), node, /*kv_only=*/false);
            candidate.reason = &CacheEvictor::HostEvictionStats::duplicate;
        } else if (const std::optional<std::uint64_t> superseding_epoch =
                       num_checkpoint_entries > 0 && num_deeper_device_checkpoint_boundaries >= 1 &&
                               device_continues_checkpoint(node)
                           ? newest_epoch(store_.DevicePool(), *page, /*kv_only=*/true)
                           : std::nullopt) {
            candidate.victim_class = VictimClass::kCoveredByDevice;
            candidate.epoch_sort_key = ~*superseding_epoch;
            candidate.reason = &CacheEvictor::HostEvictionStats::superseded;
        } else {
            candidate.victim_class = VictimClass::kHostOnly;
            if (num_checkpoint_entries > 0) {
                // A longer resume touches this page's KV without using its
                // checkpoint. Rank the State by its own accesses, so that KV
                // traversal does not keep an unused checkpoint young.
                candidate.epoch_sort_key = state_epoch;
                if (aging.tree != nullptr && state_epoch >= aging.cutoff_epoch && !unaged.contains(&node)) {
                    candidate.aged_distance = aging.tree->AgedDistance(node.hash, CacheTier::kHost);
                    if (candidate.aged_distance != 0) {
                        candidate.epoch_sort_key = aging.cutoff_epoch;
                        candidate.aged_epoch = state_epoch;
                    }
                }
                if (num_demoted_checkpoint_entries == num_checkpoint_entries) {
                    candidate.victim_class = VictimClass::kDemoted;
                }
            } else {
                candidate.epoch_sort_key = *newest_epoch(*store_.HostPool(), node, /*kv_only=*/false);
            }
            candidate.reason = &CacheEvictor::HostEvictionStats::lru;
            // A checkpoint is judged by its State here, as it ranks; the
            // victim it becomes is checked whole when it is taken.
            if (candidate.victim_class == VictimClass::kHostOnly && disk_pool != nullptr &&
                !takes_dirty.contains(&node) &&
                std::ranges::all_of(
                    num_checkpoint_entries > 0 ? entries_for(node).states : host_entries_of(node),
                    [&](const HostEntry& entry) { return taken.contains(entry.location) || entry.on_disk; })) {
                candidate.victim_class = VictimClass::kClean;
                candidate.reason = &CacheEvictor::HostEvictionStats::clean;
            }
        }
        candidates.push(candidate);
    };

    // The candidate nodes: every Host checkpoint boundary, found through
    // the State groups' unpinned Host entries, and every Host leaf no Host
    // checkpoint boundary depends on (every Host leaf without State
    // groups). The Host's KV entries are never scanned.
    for (const BoundaryTree::Node* node : state_candidates) {
        add_candidate(*node);
    }
    for (const BoundaryTree::Node* leaf = store_.Boundaries().FirstHostLeaf(); leaf != nullptr;
         leaf = leaf->next_host_leaf) {
        if (leaf->checkpoint_boundaries_in_subtree[BoundaryTree::kHost] == 0) {
            add_candidate(*leaf);
        }
    }

    // One joint fit over every segment: victims leave the shadow until
    // every row fits or no candidate is left.
    std::pmr::unordered_set<const BoundaryTree::Node*> parents_added_as_candidates{&scratch};
    // Per page above a taken victim, the first of its children the check
    // has not yet found empty of Host entries. The children before it stay
    // empty for the rest of the plan (walked_by_taken_victims and taken
    // only grow), so each check resumes there instead of walking a wide
    // fork's children again for every branch that leaves.
    std::pmr::unordered_map<const BoundaryTree::Node*, const BoundaryTree::Node*> next_child_to_check{&scratch};
    // The nodes a taken victim's walk covered: every Host page under them
    // is taken, so no later walk descends into them again (a chain taken
    // page by page would otherwise be walked once per page).
    std::pmr::unordered_set<const BoundaryTree::Node*> walked_by_taken_victims{&scratch};
    bool added_kv_duplicates = false;
    // Demoted checkpoint boundaries (VictimClass::kDemoted) wait for the Host
    // copies of KV a request holds on the Device, and the copies of unheld
    // Device KV wait for them: the first duplicate pass stops at the first
    // unheld copy, and a second one takes those once the Host-only cache is
    // next, skipping the held copies the first one took.
    bool unheld_duplicates_deferred = false;
    while (!shadow.Fits(block_demands)) {
        // Descendants taken in this plan can bring an aged checkpoint within
        // the leaf distance, where it ranks by its own use.
        while (!candidates.empty() && candidates.top().aged_distance != 0 &&
               !aging.tree->StaysAged(candidates.top().candidate_node->hash, CacheTier::kHost, taken_from_host)) {
            const BoundaryTree::Node* node = candidates.top().candidate_node;
            candidates.pop();
            unaged.insert(node);
            add_candidate(*node);
        }
        // Existing dead and Device-covered segments retain their priority.
        // Reclaim safe duplicates before the only copy of a checkpoint,
        // including when the Device KV is no longer held by a request, and
        // before a copy the Disk holds.
        const bool host_only_next = candidates.empty() || candidates.top().victim_class >= VictimClass::kClean;
        const bool demoted_next = !candidates.empty() && candidates.top().victim_class == VictimClass::kDemoted;
        if ((!added_kv_duplicates && (host_only_next || demoted_next)) ||
            (unheld_duplicates_deferred && host_only_next)) {
            bool deferred = false;
            VisitHostKvDuplicateCandidates(store_, [&](const HostKvDuplicateCandidate& duplicate) {
                if (demoted_next && !duplicate.device_in_use) {
                    deferred = true;
                    return false;
                }
                if (taken.insert(duplicate.location).second) {
                    shadow.Remove(duplicate.group_id, duplicate.location);
                    Victim victim;
                    victim.members.emplace_back(duplicate.group_id, duplicate.location);
                    victim.reason = &CacheEvictor::HostEvictionStats::duplicate_kv;
                    victims.push_back(std::move(victim));
                }
                return !shadow.Fits(block_demands);
            });
            added_kv_duplicates = true;
            unheld_duplicates_deferred = deferred;
            continue;
        }
        if (candidates.empty()) {
            break;
        }
        const Candidate candidate = candidates.top();
        candidates.pop();
        const BoundaryTree::Node& candidate_node = *candidate.candidate_node;
        std::vector<HostEntry> candidate_entries = untaken_entries_of(candidate_node);
        if (candidate_entries.empty()) {
            continue;  // taken with an earlier victim
        }
        Victim victim{.reason = candidate.reason};
        // The nodes the victim takes entries of, with those entries and
        // whether they include the node's Host page.
        struct TakenNode {
            const BoundaryTree::Node* node;
            std::vector<HostEntry> entries;
            bool takes_page;
        };
        std::vector<TakenNode> taken_nodes;
        std::vector<const BoundaryTree::Node*> walked;
        const auto num_candidate_checkpoint_entries = static_cast<std::size_t>(std::ranges::count_if(
            candidate_entries, [&](const HostEntry& entry) { return store_.GroupIsState(entry.group_id); }));
        if (num_candidate_checkpoint_entries > 0 &&
            (num_remaining_host_checkpoint_boundaries(candidate_node) >= 2 ||
             candidate_node.checkpoint_boundaries_in_subtree[BoundaryTree::kDevice] > 0)) {
            // Other checkpoints on either tier can still read this history.
            // A Device copy at this same boundary also survives removal of
            // the Host State. Reclaim only the candidate's Host State.
            candidate_entries.resize(num_candidate_checkpoint_entries);
            taken_nodes.push_back(
                TakenNode{.node = &candidate_node, .entries = std::move(candidate_entries), .takes_page = false});
            victim.nearest_untaken_page = &candidate_node;
        } else {
            // The candidate node with the Host pages above it that serve no
            // other checkpoint boundary on either tier and are not in use -- none
            // without State groups, where the chain's Host pages leave leaf
            // by leaf -- and the Host pages under them. The climb keeps the
            // entries it looked up, the candidate node's first.
            const BoundaryTree::Node* top = &candidate_node;
            std::vector<std::pair<const BoundaryTree::Node*, std::vector<HostEntry>>> climbed;
            climbed.emplace_back(&candidate_node, std::move(candidate_entries));
            if (store_.NumStateGroups() > 0) {
                while (top->parent != nullptr && top->parent->OnHost() && top->parent->PendingHostStores() == 0 &&
                       num_remaining_host_checkpoint_boundaries(*top->parent) ==
                           num_remaining_host_checkpoint_boundaries(candidate_node) &&
                       top->parent->checkpoint_boundaries_in_subtree[BoundaryTree::kDevice] ==
                           candidate_node.checkpoint_boundaries_in_subtree[BoundaryTree::kDevice]) {
                    std::vector<HostEntry> entries = untaken_entries_of(*top->parent);
                    if (std::ranges::any_of(entries, &HostEntry::in_use)) {
                        break;
                    }
                    top = top->parent;
                    climbed.emplace_back(top, std::move(entries));
                }
            }
            // A page an eviction write-back is bringing here is judged when
            // it lands by the checkpoint boundaries under it: taking these
            // would leave it to arrive dead, above the victim or in it (a
            // KV page on its way under its Host checkpoints).
            if (top->parent != nullptr && top->parent->PendingHostStores() > 0) {
                continue;
            }
            victim.nearest_untaken_page = top->parent;
            // Post-order over the Host children: a node after the nodes
            // under it, which completes the climbed nodes in climb order.
            // What hangs under a page off the Host continues the Device's
            // prefix, not this one.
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
                    if (child->OnHost() && !walked_by_taken_victims.contains(child)) {
                        stack.push_back(Frame{.node = child, .next_child = child->first_child});
                    }
                    continue;
                }
                walked.push_back(frame.node);
                if (std::vector<HostEntry> entries =
                        next_climbed < climbed.size() && climbed[next_climbed].first == frame.node
                            ? std::move(climbed[next_climbed++].second)
                            : untaken_entries_of(*frame.node);
                    !entries.empty()) {
                    const bool takes_page = std::ranges::any_of(
                        entries, [&](const HostEntry& entry) { return !store_.GroupIsState(entry.group_id); });
                    taken_nodes.push_back(
                        TakenNode{.node = frame.node, .entries = std::move(entries), .takes_page = takes_page});
                }
                stack.pop_back();
            }
            if (std::ranges::any_of(walked,
                                    [](const BoundaryTree::Node* node) { return node->PendingHostStores() > 0; })) {
                continue;
            }
        }
        // A KV load does not hold this boundary's State unless it actually
        // resumes there. If it blocks the segment, reclaim only the unused
        // checkpoint and leave every history block (and its pins) intact.
        if (std::ranges::any_of(taken_nodes, [](const TakenNode& taken_node) {
                return std::ranges::any_of(taken_node.entries, &HostEntry::in_use);
            })) {
            std::vector<HostEntry> checkpoint_entries = untaken_entries_of(candidate_node);
            checkpoint_entries.resize(num_candidate_checkpoint_entries);
            if (checkpoint_entries.empty() || std::ranges::any_of(checkpoint_entries, &HostEntry::in_use)) {
                continue;
            }
            taken_nodes.clear();
            taken_nodes.push_back(
                TakenNode{.node = &candidate_node, .entries = std::move(checkpoint_entries), .takes_page = false});
            walked.clear();
            victim.nearest_untaken_page = &candidate_node;
        }
        if (candidate.victim_class == VictimClass::kClean &&
            !std::ranges::all_of(taken_nodes, [](const TakenNode& taken_node) {
                return std::ranges::all_of(taken_node.entries, &HostEntry::on_disk);
            })) {
            takes_dirty.insert(&candidate_node);
            add_candidate(candidate_node);
            continue;
        }
        walked_by_taken_victims.insert(walked.begin(), walked.end());
        for (const TakenNode& taken_node : taken_nodes) {
            bool takes_checkpoints = false;
            for (const HostEntry& entry : taken_node.entries) {
                shadow.Remove(entry.group_id, entry.location);
                taken.insert(entry.location);
                victim.members.emplace_back(entry.group_id, entry.location);
                takes_checkpoints = takes_checkpoints || store_.GroupIsState(entry.group_id);
            }
            if (takes_checkpoints && taken_node.node->HasCheckpoint(BoundaryTree::kHost)) {
                for (const BoundaryTree::Node* ancestor = taken_node.node; ancestor != nullptr;
                     ancestor = ancestor->parent) {
                    ++taken_checkpoint_boundary_counts[ancestor];
                }
            }
            if (taken_node.takes_page) {
                victim_index_taking_page.emplace(taken_node.node, victims.size());
                victim.nodes_with_page_taken.push_back(taken_node.node);
            }
        }
        // The page above is a candidate too once no Host checkpoint
        // boundary depends on it and every Host page under it is gone.
        // Device dependencies keep its ordinary ranking; history can still
        // be selected separately when State alone cannot fund placement.
        const BoundaryTree::Node* nearest_untaken_page = victim.nearest_untaken_page;
        victims.push_back(std::move(victim));
        if (nearest_untaken_page != nullptr && nearest_untaken_page->OnHost() &&
            num_remaining_host_checkpoint_boundaries(*nearest_untaken_page) == 0 &&
            !parents_added_as_candidates.contains(nearest_untaken_page)) {
            const BoundaryTree::Node*& child =
                next_child_to_check.try_emplace(nearest_untaken_page, nearest_untaken_page->first_child).first->second;
            for (; child != nullptr; child = child->next_sibling) {
                if (child->OnHost() && !walked_by_taken_victims.contains(child) &&
                    !untaken_entries_of(*child).empty()) {
                    break;
                }
            }
            if (child == nullptr) {
                parents_added_as_candidates.insert(nearest_untaken_page);
                add_candidate(*nearest_untaken_page);
            }
        }
    }

    // Whole segments go, the last first, while the rest cannot fit.
    while (!shadow.Fits(block_demands)) {
        _assert(num_placed_segments > 0, "a batch without rows always fits");
        --num_placed_segments;
        const HostSegmentRows& dropped = segments[num_placed_segments];
        for (std::size_t row = dropped.first_row; row < dropped.past_end_row; ++row) {
            --block_demands[group_ids[row]].blocks_by_bucket[static_cast<std::size_t>(buckets[row])];
        }
    }

    // Return each victim the placed segments can do without, newest first
    // and whole; one whose nearest untaken page a later victim took stays
    // gone, or the Host would keep a page without its parent.
    for (std::size_t v = victims.size(); v > 0; --v) {
        Victim& victim = victims[v - 1];
        if (victim.nearest_untaken_page != nullptr && victim_index_taking_page.contains(victim.nearest_untaken_page)) {
            continue;
        }
        for (const auto& [group_id, location] : victim.members) {
            shadow.Restore(group_id, location);
        }
        if (!shadow.Fits(block_demands)) {
            for (const auto& [group_id, location] : victim.members) {
                shadow.Remove(group_id, location);
            }
            continue;
        }
        victim.required = false;
        for (const BoundaryTree::Node* node : victim.nodes_with_page_taken) {
            victim_index_taking_page.erase(node);
        }
    }

    HostPlacementPlan plan{.num_placed = num_placed_segments};
    for (const Victim& victim : victims) {
        if (!victim.required) {
            continue;
        }
        for (const auto& [group_id, location] : victim.members) {
            plan.victims.push_back(
                HostPlacementPlan::Victim{.group_id = group_id, .location = location, .reason = victim.reason});
        }
    }
    return plan;
}

HostCache::CleanReserveReport HostCache::CleanReserveStatus(std::int32_t target_parents,
                                                            const CleanableEntryFn& is_cleanable_entry) const {
    const BlockPool* host_pool = store_.HostPool();
    if (host_pool == nullptr) return {.meets_target = true, .disk_saturated = false};
    const std::int32_t empty_parents = host_pool->NumEmptyLcmBlocks();
    if (empty_parents >= target_parents) return {.meets_target = true, .disk_saturated = false};
    const BlockPool* disk_pool = store_.DiskPool();
    if (disk_pool == nullptr) return {.meets_target = false, .disk_saturated = false};

    std::vector<std::int32_t> clean_slots(static_cast<std::size_t>(host_pool->NumLcmBlocks()) + 1, 0);
    std::int32_t clean_parents = 0;
    const auto record_clean_location = [&](CacheBlockLocation loc) {
        const auto idx = static_cast<std::size_t>(loc.lcm_block_id);
        if (++clean_slots[idx] == host_pool->OccupiedCount(loc.lcm_block_id)) {
            ++clean_parents;
            return empty_parents + clean_parents >= target_parents;
        }
        return false;
    };
    // Tracks Host block locations whose reclaimability before `kHostOnly`
    // actually depends on Disk residency (VictimClass::kClean in LRU, or
    // non-Device-covered Disk entries in GDS), mapped to their group_id, and
    // locations already covered without Disk (Device-covered / dead / demoted).
    std::unordered_map<CacheBlockLocation, std::uint32_t, CacheBlockLocationHash> disk_dependent_locations;
    std::unordered_set<CacheBlockLocation, CacheBlockLocationHash> device_covered_locations;

    if (store_.UsesGds()) {
        const bool multi_state = store_.NumStateGroups() > 1;
        std::vector<std::size_t> swa_groups;
        for (const std::size_t g : store_.MatchOrder()) {
            if (!store_.GroupIsState(g) && !store_.Groups()[g].Matcher().IsPrefixClosed()) {
                swa_groups.push_back(g);
            }
        }
        // Memoize whether every RoutingHistoryGroup page from root through
        // `node` is present on Device, so a Device entry sitting past a missing
        // earlier Device page (past `split`) stays Disk-dependent.
        std::unordered_map<const BoundaryTree::Node*, bool> device_prefix_cache;
        const auto has_complete_device_prefix = [&](const BoundaryTree::Node* node) -> bool {
            if (node == nullptr) return false;
            std::vector<const BoundaryTree::Node*> chain;
            const BoundaryTree::Node* cur = node;
            bool complete = true;
            while (cur != nullptr) {
                if (const auto it = device_prefix_cache.find(cur); it != device_prefix_cache.end()) {
                    complete = it->second;
                    break;
                }
                chain.push_back(cur);
                cur = cur->parent;
            }
            for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
                const BoundaryTree::Node* n = *it;
                if (complete) {
                    for (const std::size_t rg : store_.RoutingHistoryGroups()) {
                        const std::int32_t per_page =
                            n->tail_tokens > 0 ? store_.TailBlocksFor(static_cast<std::int32_t>(rg), n->tail_tokens)
                                               : store_.BlocksPerBoundary(static_cast<std::int32_t>(rg));
                        const auto gid = store_.Groups()[rg].Id();
                        for (std::int32_t off = 0; off < per_page; ++off) {
                            if (!store_.Groups()[rg].Index().Contains(
                                    store_.DevicePool(),
                                    CacheKey{.group_id = gid, .content_hash = n->hash, .page_offset = off})) {
                                complete = false;
                                break;
                            }
                        }
                        if (!complete) break;
                    }
                }
                device_prefix_cache.emplace(n, complete);
            }
            if (!complete || swa_groups.empty()) return complete;
            // Also verify SWA sink/window blocks on Device for `node` so an SWA
            // hole on Device keeps `node` past `split`.
            const std::int32_t page = store_.PrefixGranularity();
            const std::int32_t tokens = node->boundary_tokens;
            const std::int32_t full = tokens - node->tail_tokens;
            const std::int32_t full_pages = full / page;
            std::vector<const BoundaryTree::Node*> pages;
            pages.reserve(static_cast<std::size_t>(full_pages));
            const BoundaryTree::Node* walk = node->tail_tokens > 0 ? node->parent : node;
            while (walk != nullptr) {
                pages.push_back(walk);
                walk = walk->parent;
            }
            std::ranges::reverse(pages);
            if (static_cast<std::int32_t>(pages.size()) != full_pages) return false;
            for (const std::size_t sg : swa_groups) {
                const auto sg_i = static_cast<std::int32_t>(sg);
                const auto gid = store_.Groups()[sg].Id();
                const std::int32_t per_page = store_.BlocksPerBoundary(sg_i);
                const CacheStore::BlockRange window = store_.SlidingWindowBlocks(sg_i, tokens);
                const CacheStore::BlockRange sink = store_.SinkBlocksBelow(sg_i, window);
                for (const CacheStore::BlockRange range : {sink, window}) {
                    for (std::int32_t b = range.first; b < range.past_end; ++b) {
                        const std::int32_t page_idx = b / per_page;
                        const BoundaryTree::Node* bn =
                            page_idx >= full_pages ? node : pages[static_cast<std::size_t>(page_idx)];
                        const CacheKey skey{.group_id = gid, .content_hash = bn->hash, .page_offset = b % per_page};
                        if (!store_.Groups()[sg].Index().Contains(store_.DevicePool(), skey)) {
                            return false;
                        }
                    }
                }
            }
            return true;
        };
        for (const auto& group : store_.Groups()) {
            const bool is_state = store_.GroupIsState(group.Id());
            bool met = false;
            group.Index().ForEachEntry(*host_pool, [&](const CacheKey& key, const auto& entry) {
                if (met || entry.pinned) return;
                bool covered_by_device = false;
                if (group.Index().Contains(store_.DevicePool(), key)) {
                    if (is_state) {
                        covered_by_device = true;
                    } else {
                        const BoundaryTree::Node* node = store_.Boundaries().Find(key.content_hash);
                        covered_by_device = has_complete_device_prefix(node);
                    }
                }
                if (covered_by_device) {
                    device_covered_locations.insert(entry.location);
                }
                if (!group.Index().Contains(*disk_pool, key)) return;
                if (is_state && multi_state) {
                    bool siblings_clean = true;
                    store_.ForEachBoundaryKey(key, 0, [&](std::size_t g, const CacheKey& sibling) {
                        if (!siblings_clean || g == group.Id() || !store_.GroupIsState(g)) return;
                        const auto host = store_.Groups()[g].Index().Inspect(*host_pool, sibling);
                        if (!host) return;
                        if (host->pinned || !store_.Groups()[g].Index().Contains(*disk_pool, sibling)) {
                            siblings_clean = false;
                        }
                    });
                    if (!siblings_clean) return;
                }
                if (!covered_by_device) {
                    disk_dependent_locations.emplace(entry.location, group.Id());
                }
                if (record_clean_location(entry.location)) met = true;
            });
            if (met) return {.meets_target = true, .disk_saturated = false};
        }
    } else {
        // Non-committing simulation of planHostSegments's exact victim order,
        // VisitHostKvDuplicateCandidates passes, and checkpoint-count updates
        // up through VictimClass::kClean (stopping before any dirty Host-only
        // victim). All taken pre-kHostOnly members with `entry.on_disk` count
        // toward Disk-clean whole parents, while only VictimClass::kClean
        // members are marked Disk-dependent for Disk saturation detection.
        std::pmr::monotonic_buffer_resource scratch;
        std::pmr::unordered_set<CacheBlockLocation, CacheBlockLocationHash> taken{&scratch};
        const CheckpointAging aging = history_.CheckpointAgingFor(CacheTier::kHost);
        std::pmr::unordered_set<const BoundaryTree::Node*> unaged{&scratch};
        const auto taken_from_host = [&](const ContentHash& hash) {
            for (std::size_t i = 0; i < store_.Groups().size(); ++i) {
                if (!store_.GroupIsState(i)) continue;
                const auto entry = store_.Groups()[i].Index().Inspect(
                    *host_pool, CacheKey{.group_id = store_.Groups()[i].Id(), .content_hash = hash});
                if (entry && taken.contains(entry->location)) return true;
            }
            return false;
        };
        std::pmr::unordered_map<const BoundaryTree::Node*, std::int32_t> taken_checkpoint_boundary_counts{&scratch};
        const auto num_remaining_host_checkpoint_boundaries = [&](const BoundaryTree::Node& node) {
            const auto it = taken_checkpoint_boundary_counts.find(&node);
            return node.checkpoint_boundaries_in_subtree[BoundaryTree::kHost] -
                   (it == taken_checkpoint_boundary_counts.end() ? 0 : it->second);
        };
        struct HostEntry {
            std::uint32_t group_id;
            CacheBlockLocation location;
            bool in_use;
            std::uint64_t last_access_epoch;
            bool demoted;
            bool on_disk;
        };
        const auto on_disk = [&](std::size_t group, const CacheKey& key) {
            return store_.Groups()[group].Index().Contains(*disk_pool, key);
        };
        struct HostEntries {
            explicit HostEntries(std::pmr::memory_resource* resource) : states{resource}, all{resource} {}
            std::pmr::vector<HostEntry> states;
            std::pmr::vector<HostEntry> all;
            bool all_loaded{false};
        };
        std::pmr::unordered_map<const BoundaryTree::Node*, HostEntries> host_entries{&scratch};
        const auto entries_for = [&](const BoundaryTree::Node& node) -> HostEntries& {
            return host_entries.try_emplace(&node, &scratch).first->second;
        };
        std::vector<const BoundaryTree::Node*> state_candidates;
        std::pmr::unordered_set<const BoundaryTree::Node*> listed{&scratch};
        for (std::size_t i = 0; i < store_.Groups().size(); ++i) {
            if (!store_.GroupIsState(i)) continue;
            store_.Groups()[i].Index().ForEachEntry(
                *host_pool, [&](const CacheKey& key, const PrefixCacheIndex::CachedBlockSnapshot& entry) {
                    const BoundaryTree::Node* node = store_.Boundaries().Find(key.content_hash);
                    if (node == nullptr) return;
                    if (!entry.pinned && listed.insert(node).second) {
                        state_candidates.push_back(node);
                    }
                    if (key.namespace_id == kDefaultCacheNamespaceId && key.group_id == store_.Groups()[i].Id() &&
                        key.page_offset == 0) {
                        std::pmr::vector<HostEntry>& states = entries_for(*node).states;
                        if (states.empty()) states.reserve(store_.NumStateGroups());
                        states.push_back(HostEntry{.group_id = key.group_id,
                                                   .location = entry.location,
                                                   .in_use = entry.pinned,
                                                   .last_access_epoch = entry.metadata.eviction.last_access_epoch,
                                                   .demoted = evictor_.IsDemotedEntry(entry.metadata),
                                                   .on_disk = on_disk(i, key)});
                    }
                });
        }
        const auto host_entries_of = [&](const BoundaryTree::Node& node) -> const std::pmr::vector<HostEntry>& {
            HostEntries& entries = entries_for(node);
            if (!entries.all_loaded) {
                entries.all = entries.states;
                store_.ForEachBoundaryKey(
                    CacheKey{.content_hash = node.hash}, node.tail_tokens, [&](std::size_t i, const CacheKey& key) {
                        if (store_.GroupIsState(i)) return;
                        if (const auto entry = store_.Groups()[i].Index().Inspect(*host_pool, key)) {
                            entries.all.push_back(
                                HostEntry{.group_id = store_.Groups()[i].Id(),
                                          .location = entry->location,
                                          .in_use = entry->pinned,
                                          .last_access_epoch = entry->metadata.eviction.last_access_epoch,
                                          .demoted = false,
                                          .on_disk = on_disk(i, key)});
                        }
                    });
                entries.all_loaded = true;
            }
            return entries.all;
        };
        const auto untaken_entries_of = [&](const BoundaryTree::Node& node) {
            const auto& snapshot = host_entries_of(node);
            std::vector<HostEntry> entries(snapshot.begin(), snapshot.end());
            std::erase_if(entries, [&](const HostEntry& entry) { return taken.contains(entry.location); });
            return entries;
        };
        const auto newest_epoch = [&](const BlockPool& pool, const BoundaryTree::Node& node, bool kv_only) {
            std::optional<std::uint64_t> newest;
            if (&pool == host_pool) {
                for (const HostEntry& entry : host_entries_of(node)) {
                    if (!kv_only || !store_.GroupIsState(entry.group_id)) {
                        newest = std::max(newest.value_or(0), entry.last_access_epoch);
                    }
                }
                return newest;
            }
            store_.ForEachBoundaryKey(
                CacheKey{.content_hash = node.hash}, node.tail_tokens, [&](std::size_t i, const CacheKey& key) {
                    if (kv_only && store_.GroupIsState(i)) return;
                    if (const auto entry = store_.Groups()[i].Index().Inspect(pool, key)) {
                        newest = std::max(newest.value_or(0), entry->metadata.eviction.last_access_epoch);
                    }
                });
            return newest;
        };

        std::pmr::unordered_map<std::uint64_t, std::pmr::vector<const BoundaryTree::Node*>> device_checkpoints_by_epoch{
            &scratch};
        bool device_checkpoints_indexed = false;
        const auto device_continues_checkpoint = [&](const BoundaryTree::Node& checkpoint) {
            if (checkpoint.tail_tokens == 0 || checkpoint.latest_state_access_epoch == 0) return false;
            const BoundaryTree::Node* root = checkpoint.parent;
            if (root == nullptr) return false;
            if (!device_checkpoints_indexed) {
                std::pmr::unordered_set<const BoundaryTree::Node*> indexed{&scratch};
                for (std::size_t i = 0; i < store_.Groups().size(); ++i) {
                    if (!store_.GroupIsState(i)) continue;
                    store_.Groups()[i].Index().ForEachEntry(
                        store_.DevicePool(), [&](const CacheKey& key, const PrefixCacheIndex::CachedBlockSnapshot&) {
                            const BoundaryTree::Node* node = store_.Boundaries().Find(key.content_hash);
                            if (node != nullptr && node->HasCheckpoint(BoundaryTree::kDevice) &&
                                indexed.insert(node).second) {
                                device_checkpoints_by_epoch[node->latest_state_access_epoch].push_back(node);
                            }
                        });
                }
                device_checkpoints_indexed = true;
            }
            const auto found = device_checkpoints_by_epoch.find(checkpoint.latest_state_access_epoch);
            if (found == device_checkpoints_by_epoch.end()) return false;
            for (const BoundaryTree::Node* node : found->second) {
                if (node->boundary_tokens <= checkpoint.boundary_tokens) continue;
                for (const BoundaryTree::Node* ancestor = node; ancestor != nullptr; ancestor = ancestor->parent) {
                    if (ancestor == root) return true;
                }
            }
            return false;
        };

        enum class VictimClass : std::uint8_t { kDead, kCoveredByDevice, kDemoted, kClean, kHostOnly };
        std::pmr::unordered_set<const BoundaryTree::Node*> takes_dirty{&scratch};
        struct Candidate {
            const BoundaryTree::Node* candidate_node{nullptr};
            VictimClass victim_class{VictimClass::kDead};
            std::uint64_t epoch_sort_key{0};
            std::int32_t aged_distance{0};
            std::uint64_t aged_epoch{0};
            std::int32_t boundary_tokens{0};
            CacheBlockLocation first_entry_location;
        };
        const auto ranks_after = [](const Candidate& lhs, const Candidate& rhs) {
            return std::tuple{lhs.victim_class,
                              lhs.epoch_sort_key,
                              -lhs.aged_distance,
                              lhs.aged_epoch,
                              lhs.boundary_tokens,
                              lhs.first_entry_location.lcm_block_id,
                              lhs.first_entry_location.slot_index} > std::tuple{rhs.victim_class,
                                                                                rhs.epoch_sort_key,
                                                                                -rhs.aged_distance,
                                                                                rhs.aged_epoch,
                                                                                rhs.boundary_tokens,
                                                                                rhs.first_entry_location.lcm_block_id,
                                                                                rhs.first_entry_location.slot_index};
        };
        std::priority_queue<Candidate, std::pmr::vector<Candidate>, decltype(ranks_after)> candidates{
            ranks_after, std::pmr::vector<Candidate>{&scratch}};
        const auto add_candidate = [&](const BoundaryTree::Node& node) {
            std::size_t num_checkpoint_entries = 0;
            std::size_t num_demoted_checkpoint_entries = 0;
            std::uint64_t state_epoch = 0;
            std::optional<CacheBlockLocation> first_entry_location;
            for (const HostEntry& entry : entries_for(node).states) {
                if (!taken.contains(entry.location)) {
                    ++num_checkpoint_entries;
                    num_demoted_checkpoint_entries += entry.demoted ? 1 : 0;
                    state_epoch = std::max(state_epoch, entry.last_access_epoch);
                    if (!first_entry_location) first_entry_location = entry.location;
                }
            }
            if (!first_entry_location) {
                for (const HostEntry& entry : host_entries_of(node)) {
                    if (!taken.contains(entry.location)) {
                        first_entry_location = entry.location;
                        break;
                    }
                }
            }
            if (!first_entry_location) return;
            Candidate candidate{.candidate_node = &node,
                                .boundary_tokens = node.boundary_tokens,
                                .first_entry_location = *first_entry_location};
            const bool no_device_checkpoint = node.checkpoint_boundaries_in_subtree[BoundaryTree::kDevice] == 0;
            const bool dead = (node.tail_tokens > 0 && !store_.Boundaries().Tails().Contains(node.hash)) ||
                              (no_device_checkpoint &&
                               ((num_checkpoint_entries > 0 && num_checkpoint_entries < store_.NumStateGroups()) ||
                                (store_.NumStateGroups() > 0 && num_remaining_host_checkpoint_boundaries(node) == 0)));
            const BoundaryTree::Node* page = node.tail_tokens > 0 ? node.parent : &node;
            const std::int32_t num_deeper_device_checkpoint_boundaries =
                page == nullptr ? 0
                                : page->checkpoint_boundaries_in_subtree[BoundaryTree::kDevice] -
                                      (page->HasCheckpoint(BoundaryTree::kDevice) ? 1 : 0);
            if (dead) {
                candidate.victim_class = VictimClass::kDead;
                candidate.epoch_sort_key = *newest_epoch(*host_pool, node, /*kv_only=*/false);
            } else if ((store_.NumStateGroups() == 0 || node.HasCheckpoint(BoundaryTree::kDevice)) &&
                       store_.DeviceBoundaryResidency(CacheKey{.content_hash = node.hash}, node.tail_tokens) ==
                           CacheStore::BoundaryResidency::kComplete) {
                candidate.victim_class = VictimClass::kCoveredByDevice;
                candidate.epoch_sort_key = ~*newest_epoch(store_.DevicePool(), node, /*kv_only=*/false);
            } else if (const std::optional<std::uint64_t> superseding_epoch =
                           num_checkpoint_entries > 0 && num_deeper_device_checkpoint_boundaries >= 1 &&
                                   device_continues_checkpoint(node)
                               ? newest_epoch(store_.DevicePool(), *page, /*kv_only=*/true)
                               : std::nullopt) {
                candidate.victim_class = VictimClass::kCoveredByDevice;
                candidate.epoch_sort_key = ~*superseding_epoch;
            } else {
                candidate.victim_class = VictimClass::kHostOnly;
                if (num_checkpoint_entries > 0) {
                    candidate.epoch_sort_key = state_epoch;
                    if (aging.tree != nullptr && state_epoch >= aging.cutoff_epoch && !unaged.contains(&node)) {
                        candidate.aged_distance = aging.tree->AgedDistance(node.hash, CacheTier::kHost);
                        if (candidate.aged_distance != 0) {
                            candidate.epoch_sort_key = aging.cutoff_epoch;
                            candidate.aged_epoch = state_epoch;
                        }
                    }
                    if (num_demoted_checkpoint_entries == num_checkpoint_entries) {
                        candidate.victim_class = VictimClass::kDemoted;
                    }
                } else {
                    candidate.epoch_sort_key = *newest_epoch(*host_pool, node, /*kv_only=*/false);
                }
                if (candidate.victim_class == VictimClass::kHostOnly && !takes_dirty.contains(&node) &&
                    std::ranges::all_of(
                        num_checkpoint_entries > 0 ? entries_for(node).states : host_entries_of(node),
                        [&](const HostEntry& entry) { return taken.contains(entry.location) || entry.on_disk; })) {
                    candidate.victim_class = VictimClass::kClean;
                }
            }
            candidates.push(candidate);
        };

        for (const BoundaryTree::Node* node : state_candidates) {
            add_candidate(*node);
        }
        for (const BoundaryTree::Node* leaf = store_.Boundaries().FirstHostLeaf(); leaf != nullptr;
             leaf = leaf->next_host_leaf) {
            if (leaf->checkpoint_boundaries_in_subtree[BoundaryTree::kHost] == 0) {
                add_candidate(*leaf);
            }
        }

        std::pmr::unordered_set<const BoundaryTree::Node*> parents_added_as_candidates{&scratch};
        std::pmr::unordered_map<const BoundaryTree::Node*, const BoundaryTree::Node*> next_child_to_check{&scratch};
        std::pmr::unordered_set<const BoundaryTree::Node*> walked_by_taken_victims{&scratch};
        bool added_kv_duplicates = false;
        bool unheld_duplicates_deferred = false;

        while (true) {
            while (!candidates.empty() && candidates.top().aged_distance != 0 &&
                   !aging.tree->StaysAged(candidates.top().candidate_node->hash, CacheTier::kHost, taken_from_host)) {
                const BoundaryTree::Node* node = candidates.top().candidate_node;
                candidates.pop();
                unaged.insert(node);
                add_candidate(*node);
            }
            const bool host_only_next = candidates.empty() || candidates.top().victim_class >= VictimClass::kClean;
            const bool demoted_next = !candidates.empty() && candidates.top().victim_class == VictimClass::kDemoted;
            if ((!added_kv_duplicates && (host_only_next || demoted_next)) ||
                (unheld_duplicates_deferred && host_only_next)) {
                bool deferred = false;
                bool met = false;
                VisitHostKvDuplicateCandidates(store_, [&](const HostKvDuplicateCandidate& duplicate) {
                    if (demoted_next && !duplicate.device_in_use) {
                        deferred = true;
                        return false;
                    }
                    if (taken.insert(duplicate.location).second) {
                        device_covered_locations.insert(duplicate.location);
                        const auto& group = store_.Groups()[duplicate.group_id];
                        const auto key = group.Index().KeyOf(*host_pool, duplicate.location);
                        if (key && group.Index().Contains(*disk_pool, *key) &&
                            record_clean_location(duplicate.location)) {
                            met = true;
                            return false;
                        }
                    }
                    return true;
                });
                if (met) return {.meets_target = true, .disk_saturated = false};
                added_kv_duplicates = true;
                unheld_duplicates_deferred = deferred;
                continue;
            }
            if (candidates.empty() || candidates.top().victim_class == VictimClass::kHostOnly) {
                break;
            }
            const Candidate candidate = candidates.top();
            candidates.pop();
            const BoundaryTree::Node& candidate_node = *candidate.candidate_node;
            std::vector<HostEntry> candidate_entries = untaken_entries_of(candidate_node);
            if (candidate_entries.empty()) continue;

            struct TakenNode {
                const BoundaryTree::Node* node;
                std::vector<HostEntry> entries;
            };
            std::vector<TakenNode> taken_nodes;
            std::vector<const BoundaryTree::Node*> walked;
            const BoundaryTree::Node* nearest_untaken_page = nullptr;
            const auto num_candidate_checkpoint_entries = static_cast<std::size_t>(std::ranges::count_if(
                candidate_entries, [&](const HostEntry& entry) { return store_.GroupIsState(entry.group_id); }));
            if (num_candidate_checkpoint_entries > 0 &&
                (num_remaining_host_checkpoint_boundaries(candidate_node) >= 2 ||
                 candidate_node.checkpoint_boundaries_in_subtree[BoundaryTree::kDevice] > 0)) {
                candidate_entries.resize(num_candidate_checkpoint_entries);
                taken_nodes.push_back(TakenNode{.node = &candidate_node, .entries = std::move(candidate_entries)});
                nearest_untaken_page = &candidate_node;
            } else {
                const BoundaryTree::Node* top = &candidate_node;
                std::vector<std::pair<const BoundaryTree::Node*, std::vector<HostEntry>>> climbed;
                climbed.emplace_back(&candidate_node, std::move(candidate_entries));
                if (store_.NumStateGroups() > 0) {
                    while (top->parent != nullptr && top->parent->OnHost() && top->parent->PendingHostStores() == 0 &&
                           num_remaining_host_checkpoint_boundaries(*top->parent) ==
                               num_remaining_host_checkpoint_boundaries(candidate_node) &&
                           top->parent->checkpoint_boundaries_in_subtree[BoundaryTree::kDevice] ==
                               candidate_node.checkpoint_boundaries_in_subtree[BoundaryTree::kDevice]) {
                        std::vector<HostEntry> entries = untaken_entries_of(*top->parent);
                        if (std::ranges::any_of(entries, &HostEntry::in_use)) break;
                        top = top->parent;
                        climbed.emplace_back(top, std::move(entries));
                    }
                }
                if (top->parent != nullptr && top->parent->PendingHostStores() > 0) continue;
                nearest_untaken_page = top->parent;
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
                        if (child->OnHost() && !walked_by_taken_victims.contains(child)) {
                            stack.push_back(Frame{.node = child, .next_child = child->first_child});
                        }
                        continue;
                    }
                    walked.push_back(frame.node);
                    if (std::vector<HostEntry> entries =
                            next_climbed < climbed.size() && climbed[next_climbed].first == frame.node
                                ? std::move(climbed[next_climbed++].second)
                                : untaken_entries_of(*frame.node);
                        !entries.empty()) {
                        taken_nodes.push_back(TakenNode{.node = frame.node, .entries = std::move(entries)});
                    }
                    stack.pop_back();
                }
                if (std::ranges::any_of(walked,
                                        [](const BoundaryTree::Node* node) { return node->PendingHostStores() > 0; })) {
                    continue;
                }
            }
            if (std::ranges::any_of(taken_nodes, [](const TakenNode& taken_node) {
                    return std::ranges::any_of(taken_node.entries, &HostEntry::in_use);
                })) {
                std::vector<HostEntry> checkpoint_entries = untaken_entries_of(candidate_node);
                checkpoint_entries.resize(num_candidate_checkpoint_entries);
                if (checkpoint_entries.empty() || std::ranges::any_of(checkpoint_entries, &HostEntry::in_use)) {
                    continue;
                }
                taken_nodes.clear();
                taken_nodes.push_back(TakenNode{.node = &candidate_node, .entries = std::move(checkpoint_entries)});
                walked.clear();
                nearest_untaken_page = &candidate_node;
            }
            if (candidate.victim_class == VictimClass::kClean &&
                !std::ranges::all_of(taken_nodes, [](const TakenNode& taken_node) {
                    return std::ranges::all_of(taken_node.entries, &HostEntry::on_disk);
                })) {
                takes_dirty.insert(&candidate_node);
                add_candidate(candidate_node);
                continue;
            }
            walked_by_taken_victims.insert(walked.begin(), walked.end());
            const bool disk_dependent = candidate.victim_class == VictimClass::kClean;
            for (const TakenNode& taken_node : taken_nodes) {
                bool takes_checkpoints = false;
                for (const HostEntry& entry : taken_node.entries) {
                    taken.insert(entry.location);
                    takes_checkpoints = takes_checkpoints || store_.GroupIsState(entry.group_id);
                    if (disk_dependent) {
                        disk_dependent_locations.emplace(entry.location, entry.group_id);
                    } else {
                        device_covered_locations.insert(entry.location);
                    }
                    if (entry.on_disk && record_clean_location(entry.location)) {
                        return {.meets_target = true, .disk_saturated = false};
                    }
                }
                if (takes_checkpoints && taken_node.node->HasCheckpoint(BoundaryTree::kHost)) {
                    for (const BoundaryTree::Node* ancestor = taken_node.node; ancestor != nullptr;
                         ancestor = ancestor->parent) {
                        ++taken_checkpoint_boundary_counts[ancestor];
                    }
                }
            }
            if (nearest_untaken_page != nullptr && nearest_untaken_page->OnHost() &&
                num_remaining_host_checkpoint_boundaries(*nearest_untaken_page) == 0 &&
                !parents_added_as_candidates.contains(nearest_untaken_page)) {
                const BoundaryTree::Node*& child =
                    next_child_to_check.try_emplace(nearest_untaken_page, nearest_untaken_page->first_child)
                        .first->second;
                for (; child != nullptr; child = child->next_sibling) {
                    if (child->OnHost() && !walked_by_taken_victims.contains(child) &&
                        !untaken_entries_of(*child).empty()) {
                        break;
                    }
                }
                if (child == nullptr) {
                    parents_added_as_candidates.insert(nearest_untaken_page);
                    add_candidate(*nearest_untaken_page);
                }
            }
        }
    }

    std::unordered_set<std::int32_t> counted_disk_clean_parents;
    for (const auto& [loc, _] : disk_dependent_locations) {
        const std::int32_t lcm_id = loc.lcm_block_id;
        if (clean_slots[static_cast<std::size_t>(lcm_id)] == host_pool->OccupiedCount(lcm_id)) {
            counted_disk_clean_parents.insert(lcm_id);
        }
    }

    bool disk_has_free = disk_pool->NumEmptyLcmBlocks() > 0;
    if (!disk_has_free) {
        for (const auto& group : store_.Groups()) {
            if (disk_pool->NumFreeSlots(group.Id()) > 0) {
                disk_has_free = true;
                break;
            }
        }
    }
    if (disk_has_free) {
        return {.meets_target = false,
                .disk_saturated = false,
                .counted_disk_clean_parents = std::move(counted_disk_clean_parents)};
    }
    // Disk has zero free capacity: check whether any evictable Disk entry
    // exists outside counted Disk-clean Host parents.
    bool any_disk_only_victim = false;
    bool any_device_covered_victim = false;
    bool any_uncounted_host_on_disk = false;
    bool any_unpinned_counted_disk = false;
    std::int64_t indexed_disk_entries = 0;
    for (const auto& group : store_.Groups()) {
        group.Index().ForEachEntry(*disk_pool, [&](const CacheKey& key, const auto& dentry) {
            ++indexed_disk_entries;
            const auto hentry = group.Index().Inspect(*host_pool, key);
            if (!hentry) {
                if (!dentry.pinned) any_disk_only_victim = true;
                return;
            }
            const bool backs_counted_parent = clean_slots[static_cast<std::size_t>(hentry->location.lcm_block_id)] ==
                                              host_pool->OccupiedCount(hentry->location.lcm_block_id);
            const bool backs_disk_dependent_slot =
                backs_counted_parent && disk_dependent_locations.contains(hentry->location);
            const bool backs_device_covered_slot = device_covered_locations.contains(hentry->location);
            if (!dentry.pinned && backs_disk_dependent_slot) {
                any_unpinned_counted_disk = true;
            } else if (!dentry.pinned && backs_device_covered_slot) {
                any_device_covered_victim = true;
            } else if (!dentry.pinned && !backs_counted_parent) {
                any_uncounted_host_on_disk = true;
            }
        });
    }
    if (any_disk_only_victim || any_uncounted_host_on_disk || indexed_disk_entries < disk_pool->NumOccupiedSlots()) {
        return {.meets_target = false,
                .disk_saturated = false,
                .counted_disk_clean_parents = std::move(counted_disk_clean_parents)};
    }
    if (any_device_covered_victim) {
        // Evicting a Device-covered Disk copy only makes reserve progress when
        // at least one non-Device-covered cleanable dirty Host entry exists.
        bool any_non_device_dirty = false;
        for (const auto& group : store_.Groups()) {
            group.Index().ForEachEntry(*host_pool, [&](const CacheKey& key, const auto& hentry) {
                if (any_non_device_dirty || hentry.pinned) return;
                if (device_covered_locations.contains(hentry.location)) return;
                if (group.Index().Contains(*disk_pool, key)) return;
                if (store_.PendingHostKeys().contains(key) || store_.HasReservedHostKey(key)) return;
                if (is_cleanable_entry && !is_cleanable_entry(key, hentry)) return;
                any_non_device_dirty = true;
            });
            if (any_non_device_dirty) break;
        }
        return {.meets_target = false,
                .disk_saturated = !any_non_device_dirty,
                .counted_disk_clean_parents = std::move(counted_disk_clean_parents)};
    }
    return {.meets_target = false,
            .disk_saturated = any_unpinned_counted_disk,
            .counted_disk_clean_parents = std::move(counted_disk_clean_parents)};
}

HostCache::HostAllocationBatch HostCache::AcquireHostSegments(std::span<const std::uint32_t> group_ids,
                                                              std::span<const std::int32_t> buckets,
                                                              std::span<const HostSegmentRows> segments) {
    return acquireHostPlacement(planHostSegments(group_ids, buckets, segments), group_ids, buckets, segments);
}

HostCache::HostAllocationBatch HostCache::acquireHostPlacement(const HostPlacementPlan& plan,
                                                               std::span<const std::uint32_t> group_ids,
                                                               std::span<const std::int32_t> buckets,
                                                               std::span<const HostSegmentRows> segments) {
    if (plan.tiered) {
        const auto victims = TieredVictims(plan.tiered, std::pmr::get_default_resource());
        FatalCheck(evictor_
                       .EvictPlanned(victims, false,
                                     CacheEvictor::VictimReasons{
                                         .victim = &CacheEvictor::DeviceEvictionStats::admission,
                                         .stranded_suffix = &CacheEvictor::DeviceEvictionStats::stranded_suffix,
                                         .request_reclaim = &CacheEvictor::DeviceEvictionStats::request_reclaim})
                       .empty(),
                   "a joint Host plan cannot reclaim live Device owners");
    }
    // Evict, then allocate: the fit holds once the victims are gone.
    for (const auto& [group_id, location, reason] : plan.victims) {
        // A checkpoint takes the other State groups' at its hash along.
        if (store_.Groups()[group_id].Index().Contains(*store_.HostPool(), location)) {
            FatalCheck(evictor_.EvictHostCachedBlock(group_id, location, reason),
                       "a planned Host victim became pinned");
        }
        FatalCheck(!store_.HostPool()->IsOccupied(location), "a planned Host victim's block is still occupied");
    }
    HostAllocationBatch batch;
    batch.blocks.resize(group_ids.size());
    batch.stats.requested = group_ids.size();
    const std::size_t num_placed_rows = plan.num_placed == 0 ? 0 : segments[plan.num_placed - 1].past_end_row;
    for (std::uint32_t group_id = 0; group_id < store_.Groups().size(); ++group_id) {
        std::vector<std::size_t> rows;
        std::vector<std::int32_t> group_buckets;
        for (std::size_t row = 0; row < num_placed_rows; ++row) {
            if (group_ids[row] == group_id) {
                rows.push_back(row);
                group_buckets.push_back(buckets[row]);
            }
        }
        std::vector<CacheBlockRef> blocks = store_.HostPool()->AcquireBlocksInBuckets(group_id, group_buckets);
        FatalCheck(blocks.size() == rows.size(), "a planned Host placement did not fit");
        for (std::size_t j = 0; j < rows.size(); ++j) {
            batch.blocks[rows[j]] = std::move(blocks[j]);
        }
    }
    batch.stats.allocated = num_placed_rows;
    batch.stats.unallocated = batch.stats.requested - num_placed_rows;
    return batch;
}

}  // namespace tokenspeed
