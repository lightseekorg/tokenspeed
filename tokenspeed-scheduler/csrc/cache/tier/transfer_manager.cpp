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

#include "cache/tier/transfer_manager.h"

#include <algorithm>
#include <deque>
#include <functional>
#include <iterator>
#include <memory_resource>
#include <numeric>
#include <queue>
#include <unordered_set>
#include <utility>

#include "cache/coordinator/cache_coordinator.h"
#include "cache/coordinator/flat_hash_map.h"
#include "core/profile_span.h"
#include "utils.h"

namespace tokenspeed {

struct TierTransferManager::InFlightSegment {
    CacheEvictor::EvictedSegment segment;
    std::vector<StoreWait> stores;
};

TierTransferManager::TierTransferManager(CacheCoordinator& coordinator) : coordinator_{coordinator} {
    const auto num_groups = static_cast<std::size_t>(coordinator_.NumGroups());
    for (WriteBackStats& stats : write_back_stats_) {
        stats.blocks.resize(num_groups);
    }
    prefix_load_stats_.blocks.resize(num_groups);
    restore_load_stats_.blocks.resize(num_groups);
}

TierTransferManager::~TierTransferManager() = default;

std::optional<WriteBackOperation> TierTransferManager::StartPendingStores(StoreSourceGuard guard,
                                                                          HostStoreCause cause) {
    ProfileSpan profile_span{"TierTransferManager::StartPendingStores"};
    _assert(cause == HostStoreCause::kPublication || cause == HostStoreCause::kFinish,
            "only publication and finish drain the pending-store queue");
    // Called every plan and at every finish: skip collecting the in-flight keys when nothing is queued.
    if (!coordinator_.Host().HasPendingStores()) {
        return std::nullopt;
    }
    WriteBackStats& stats = write_back_stats_[static_cast<std::size_t>(cause)];
    // Keys already travelling: every ticket of every in-flight write-back
    // whose ACK publishes it -- an eviction write-back's key may never be
    // published (its segment can be cancelled), so it is stored again.
    // Derived from write_backs_ on demand rather than mirrored in a second
    // container that would have to be kept in step with it. Candidates join
    // the same set so a key queued twice in one round is stored once.
    const bool protect_closed_prefix = coordinator_.Store().UsesSlru() && coordinator_.Store().HasPrefixClosedGroups();
    std::unordered_set<CacheKey, CacheKeyHash> storing_keys;
    for (const auto& [op_id, write_back] : write_backs_) {
        if (!write_back.publishes_at_ack) {
            continue;
        }
        for (const StoreTicket& ticket : write_back.tickets) {
            storing_keys.insert(ticket.key);
        }
    }
    std::unordered_set<CacheKey, CacheKeyHash> in_flight_keys;
    if (protect_closed_prefix && !storing_keys.empty()) {
        in_flight_keys = storing_keys;
    }
    StoreSources sources;
    for (const auto& candidate : coordinator_.Host().TakePendingStores()) {
        if (auto source = acquireStoreSource(candidate.key, stats, storing_keys, /*pinned_sources=*/nullptr)) {
            appendStoreSource(sources, candidate.key, std::move(source));
        }
    }
    if (sources.keys.empty()) {
        return std::nullopt;
    }

    // Under Host SLRU with prefix-closed groups:
    //  1. Reuse verified Host closed-prefix coverage across drains via
    //     BoundaryTree::IsHostClosedPrefixVerified, stopping every walk at the
    //     nearest verified boundary or unbacked closed ancestor while pinning
    //     only the deepest complete resident boundary.
    //  2. Apply the mandatory closed-prefix check to ALL rows (both closed and
    //     non-closed State/SWA blocks) so no Host entry is ever placed without
    //     complete closed coverage at its own boundary and every ancestor.
    //  3. Preserve publication order across independent boundaries (fitting
    //     each boundary's closed blocks together, then its queued non-closed
    //     rows with the boundary's closed unit as parent) and allocate via
    //     AcquireHostUnits so a failed boundary rolls back its tentative
    //     victims and skips its descendants and same-boundary non-closed rows
    //     while unrelated chains in other buckets continue landing.
    if (!protect_closed_prefix) {
        last_pending_store_boundary_visits_ = 0;
        last_pending_store_pin_acquisitions_ = 0;
        HostCache::HostAllocationBatch host_allocation =
            coordinator_.Host().AcquireHostCopies(sources.group_ids, sources.buckets);
        _assert(host_allocation.blocks.size() == sources.group_ids.size(), "Host allocation result must stay aligned");
        stats.no_placement += host_allocation.stats.unallocated;

        const bool pin_source = guard == StoreSourceGuard::kPinnedUntilAck;
        std::vector<CacheTransfer> transfers;
        std::vector<StoreTicket> tickets;
        transfers.reserve(host_allocation.stats.allocated);
        tickets.reserve(host_allocation.stats.allocated);
        for (std::size_t i = 0; i < sources.keys.size(); ++i) {
            CacheBlockRef& host_block_ref = host_allocation.blocks[i];
            if (!host_block_ref) {
                continue;
            }
            const GroupAllocator& manager = coordinator_.Allocator(static_cast<std::int32_t>(sources.group_ids[i]));
            _assert(manager.BucketOf(sources.device_block_refs[i]->Location()) ==
                        manager.BucketOf(host_block_ref->Location()),
                    "Host store pairs blocks of different owners");
            transfers.push_back(CacheTransfer{
                .group_id = sources.group_ids[i],
                .source_page = manager.ResolveCacheBlockId(*sources.device_block_refs[i]),
                .destination_page = manager.ResolveCacheBlockId(*host_block_ref),
                .content_hash = sources.keys[i].content_hash.ToString(),
                .page_offset = sources.keys[i].page_offset,
            });
            // A stream-ordered store resolves the source page id and lets the
            // reference go: the forward thread's stream orders the copy ahead of
            // any later reuse. A pinned store keeps it until the ACK.
            tickets.push_back(StoreTicket{
                std::move(sources.keys[i]),
                pin_source ? std::move(sources.device_block_refs[i]) : CacheBlockRef{},
                std::move(host_block_ref),
            });
            ++stats.blocks[sources.group_ids[i]];
        }
        if (transfers.empty()) {
            return std::nullopt;
        }
        const std::uint32_t op_id = nextOpId();
        const bool inserted =
            write_backs_
                .emplace(op_id,
                         InFlightWriteBack{.guard = guard, .tickets = std::move(tickets), .publishes_at_ack = true})
                .second;
        _assert(inserted, "duplicate store op id");
        ++stats.ops;
        return WriteBackOperation{
            .op_id = op_id,
            .transfers = std::move(transfers),
            .source_pinned = pin_source,
        };
    }

    constexpr std::size_t kInvalidIdx = std::numeric_limits<std::size_t>::max();
    struct VisitedLocalBoundary {
        BoundaryTree::Node* parent{nullptr};
        std::size_t first_seen{kInvalidIdx};
        bool complete_on_host{false};
        bool prefix_usable{false};
        bool has_unbacked_closed_key{false};
        bool inspected_keys{false};
        bool walked{false};
        struct ResidentPin {
            std::uint32_t group_id{0};
            CacheBlockRef block;
        };
        std::vector<CacheKey> resident_closed_keys;
        std::vector<ResidentPin> resident_pins;
        std::vector<CacheKey> in_flight_deps;
        std::vector<std::size_t> closed_rows;
        std::vector<std::size_t> nonclosed_rows;
    };

    const std::size_t num_keys = sources.keys.size();
    std::vector<bool> is_closed(num_keys, false);
    std::unordered_set<CacheKey, CacheKeyHash> batch_closed_keys;
    batch_closed_keys.reserve(num_keys);
    BoundaryTree& boundaries = coordinator_.Store().Boundaries();
    std::vector<BoundaryTree::Node*> key_nodes(num_keys, nullptr);
    std::unordered_set<const BoundaryTree::Node*> batch_closed_nodes;
    batch_closed_nodes.reserve(num_keys);
    for (std::size_t i = 0; i < num_keys; ++i) {
        key_nodes[i] = boundaries.Find(sources.keys[i].content_hash);
        if (coordinator_.GroupMatcher(static_cast<std::int32_t>(sources.group_ids[i])).IsPrefixClosed()) {
            is_closed[i] = true;
            batch_closed_keys.insert(sources.keys[i]);
            if (key_nodes[i] != nullptr) {
                batch_closed_nodes.insert(key_nodes[i]);
            }
        }
    }

    std::unordered_map<BoundaryTree::Node*, std::size_t> node_to_idx;
    node_to_idx.reserve(num_keys);
    std::vector<BoundaryTree::Node*> visited_nodes;
    std::vector<VisitedLocalBoundary> visited_entries;
    visited_nodes.reserve(num_keys);
    visited_entries.reserve(num_keys);
    std::vector<std::size_t> key_node_indices(num_keys, kInvalidIdx);
    std::size_t boundary_visits = 0;
    std::size_t pin_acquisitions = 0;

    const auto get_or_add_node = [&](BoundaryTree::Node* cur) -> std::size_t {
        const auto [it, inserted] = node_to_idx.try_emplace(cur, visited_nodes.size());
        if (inserted) {
            ++boundary_visits;
            visited_nodes.push_back(cur);
            visited_entries.push_back(VisitedLocalBoundary{.parent = cur->parent});
        }
        return it->second;
    };
    const auto inspect_node_closed_keys = [&](std::size_t idx) {
        VisitedLocalBoundary& entry = visited_entries[idx];
        if (entry.inspected_keys) {
            return;
        }
        entry.inspected_keys = true;
        BoundaryTree::Node* cur = visited_nodes[idx];
        if (boundaries.IsHostClosedPrefixVerified(*cur)) {
            entry.complete_on_host = true;
            entry.prefix_usable = true;
            return;
        }
        const bool has_any_host_closed = cur->ClosedEntries(BoundaryTree::kHost) > 0;
        if (!has_any_host_closed && in_flight_keys.empty() && !batch_closed_nodes.contains(cur)) {
            if (coordinator_.Store().NumClosedBoundaryKeys(cur->tail_tokens) > 0) {
                entry.has_unbacked_closed_key = true;
            }
            return;
        }
        coordinator_.Store().ForEachClosedBoundaryKey(*cur, [&](std::size_t, const CacheKey& dep_key) {
            if (has_any_host_closed && coordinator_.Host().ContainsHostCachedBlock(dep_key)) {
                entry.resident_closed_keys.push_back(dep_key);
            } else if (in_flight_keys.contains(dep_key)) {
                entry.in_flight_deps.push_back(dep_key);
            } else if (batch_closed_keys.contains(dep_key)) {
                // Covered by this batch (planned whole per boundary below).
            } else {
                entry.has_unbacked_closed_key = true;
            }
        });
    };

    // Walk every row's boundary chain up to verified Host coverage OR the
    // nearest unbacked closed ancestor so gapped streams cost O(1) per drain
    // instead of walking back to the original gap.
    for (std::size_t i = 0; i < num_keys; ++i) {
        if (key_nodes[i] == nullptr) {
            continue;
        }
        for (BoundaryTree::Node* cur = key_nodes[i]; cur != nullptr; cur = cur->parent) {
            const std::size_t idx = get_or_add_node(cur);
            if (cur == key_nodes[i]) {
                key_node_indices[i] = idx;
            }
            if (visited_entries[idx].walked) {
                break;
            }
            visited_entries[idx].walked = true;
            inspect_node_closed_keys(idx);
            if (visited_entries[idx].complete_on_host || visited_entries[idx].has_unbacked_closed_key) {
                break;
            }
        }
    }

    // Resolve visited nodes in strict parent-before-child order iteratively so
    // deep chains cannot overflow the call stack.
    const auto next_walk_node = [&](std::size_t idx) -> BoundaryTree::Node* { return visited_entries[idx].parent; };
    std::vector<std::uint8_t> resolved(visited_nodes.size(), 0);
    std::vector<std::size_t> resolved_order;
    resolved_order.reserve(visited_nodes.size());
    std::vector<std::size_t> walk_stack;
    for (std::size_t start_idx = 0; start_idx < visited_nodes.size(); ++start_idx) {
        if (resolved[start_idx]) {
            continue;
        }
        walk_stack.clear();
        std::size_t cur_idx = start_idx;
        while (cur_idx != kInvalidIdx && !resolved[cur_idx]) {
            walk_stack.push_back(cur_idx);
            if (visited_entries[cur_idx].complete_on_host) {
                break;
            }
            BoundaryTree::Node* next = next_walk_node(cur_idx);
            if (next == nullptr) {
                break;
            }
            const auto pit = node_to_idx.find(next);
            cur_idx = (pit != node_to_idx.end()) ? pit->second : kInvalidIdx;
        }
        for (auto it = walk_stack.rbegin(); it != walk_stack.rend(); ++it) {
            const std::size_t idx = *it;
            if (resolved[idx]) {
                continue;
            }
            resolved[idx] = 1;
            resolved_order.push_back(idx);
            BoundaryTree::Node* cur = visited_nodes[idx];
            VisitedLocalBoundary& entry = visited_entries[idx];
            if (entry.complete_on_host) {
                continue;
            }
            std::size_t parent_idx = kInvalidIdx;
            if (entry.parent != nullptr) {
                if (const auto pit = node_to_idx.find(entry.parent); pit != node_to_idx.end()) {
                    parent_idx = pit->second;
                }
            }
            const std::int32_t span = cur->tail_tokens > 0 ? cur->tail_tokens : coordinator_.PrefixGranularity();
            const bool unlinked_root =
                cur->boundary_tokens <= 0 || (cur->boundary_tokens > span && cur->parent == nullptr);
            if (entry.has_unbacked_closed_key || unlinked_root) {
                entry.prefix_usable = false;
                continue;
            }
            const bool parent_complete =
                (entry.parent == nullptr) ? (cur->boundary_tokens > 0)
                                          : (parent_idx != kInvalidIdx && visited_entries[parent_idx].complete_on_host);
            const bool self_complete =
                cur->boundary_tokens > 0 &&
                cur->ClosedEntries(BoundaryTree::kHost) == coordinator_.Store().NumClosedBoundaryKeys(cur->tail_tokens);
            if (self_complete && parent_complete) {
                entry.complete_on_host = true;
                entry.prefix_usable = true;
                boundaries.MarkHostClosedPrefixVerified(*cur);
                continue;
            }
            const bool parent_usable = (entry.parent == nullptr)
                                           ? true
                                           : (parent_idx != kInvalidIdx && visited_entries[parent_idx].prefix_usable);
            entry.prefix_usable = parent_usable;
        }
    }

    // Apply the mandatory closed-prefix check to ALL rows (closed and
    // non-closed alike): no Host entry may land without complete prefix-closed
    // coverage on its own boundary and every strict ancestor.
    std::vector<std::uint8_t> is_active_boundary(visited_nodes.size(), 0);
    std::vector<std::size_t> active_boundaries;
    for (std::size_t i = 0; i < num_keys; ++i) {
        const std::size_t node_idx = key_node_indices[i];
        if (node_idx == kInvalidIdx || !visited_entries[node_idx].prefix_usable) {
            ++stats.no_placement;
            continue;
        }
        if (!is_active_boundary[node_idx]) {
            is_active_boundary[node_idx] = 1;
            visited_entries[node_idx].first_seen = i;
            active_boundaries.push_back(node_idx);
        }
        if (is_closed[i]) {
            visited_entries[node_idx].closed_rows.push_back(i);
        } else {
            visited_entries[node_idx].nonclosed_rows.push_back(i);
        }
    }

    if (active_boundaries.empty()) {
        last_pending_store_boundary_visits_ = boundary_visits;
        last_pending_store_pin_acquisitions_ = 0;
        return std::nullopt;
    }

    // Order active boundaries in topological publication order (parents before
    // children within a chain, publication order across independent chains).
    // For each boundary, place its closed rows together first, then immediately
    // give its queued non-closed rows a chance to land before moving to the
    // next independent boundary. A chain starts under its deepest complete
    // resident boundary, at which a walk may have stopped: nothing it depends
    // on is placed above, and what earlier drains verified must not change the
    // order.
    std::vector<std::size_t> nearest_active_ancestor(visited_nodes.size(), kInvalidIdx);
    std::vector<std::uint8_t> ancestor_computed(visited_nodes.size(), 0);
    std::vector<std::vector<std::size_t>> active_children(visited_nodes.size());
    std::vector<std::size_t> in_degree(visited_nodes.size(), 0);
    for (const std::size_t b_idx : active_boundaries) {
        if (ancestor_computed[b_idx]) {
            continue;
        }
        walk_stack.clear();
        std::size_t cur_idx = b_idx;
        while (cur_idx != kInvalidIdx && !ancestor_computed[cur_idx]) {
            walk_stack.push_back(cur_idx);
            BoundaryTree::Node* parent = next_walk_node(cur_idx);
            if (parent == nullptr || visited_entries[cur_idx].complete_on_host) {
                break;
            }
            const auto pit = node_to_idx.find(parent);
            cur_idx = (pit != node_to_idx.end()) ? pit->second : kInvalidIdx;
        }
        for (auto it = walk_stack.rbegin(); it != walk_stack.rend(); ++it) {
            const std::size_t idx = *it;
            ancestor_computed[idx] = 1;
            BoundaryTree::Node* parent = next_walk_node(idx);
            if (parent == nullptr || visited_entries[idx].complete_on_host) {
                continue;
            }
            const auto pit = node_to_idx.find(parent);
            if (pit == node_to_idx.end()) {
                continue;
            }
            const std::size_t p_idx = pit->second;
            const std::size_t anc = is_active_boundary[p_idx] ? p_idx : nearest_active_ancestor[p_idx];
            nearest_active_ancestor[idx] = anc;
            if (is_active_boundary[idx] && anc != kInvalidIdx) {
                active_children[anc].push_back(idx);
                ++in_degree[idx];
            }
        }
    }

    struct ReadyItem {
        std::size_t first_seen{0};
        std::size_t index{0};
        bool operator>(const ReadyItem& other) const noexcept { return first_seen > other.first_seen; }
    };
    std::priority_queue<ReadyItem, std::vector<ReadyItem>, std::greater<>> ready;
    for (const std::size_t b_idx : active_boundaries) {
        if (in_degree[b_idx] == 0) {
            ready.push(ReadyItem{.first_seen = visited_entries[b_idx].first_seen, .index = b_idx});
        }
    }

    std::vector<std::size_t> unit_source_rows;
    std::vector<std::uint32_t> unit_groups;
    std::vector<std::int32_t> unit_buckets;
    std::vector<HostCache::HostPlacementUnit> units;
    std::vector<std::size_t> unit_node_idx;
    std::vector<std::vector<std::size_t>> unit_children;
    unit_source_rows.reserve(num_keys);
    unit_groups.reserve(num_keys);
    unit_buckets.reserve(num_keys);
    units.reserve(num_keys);
    unit_node_idx.reserve(num_keys);
    unit_children.reserve(num_keys);
    std::vector<std::size_t> closed_unit_of_node(visited_nodes.size(), HostCache::HostPlacementUnit::kNoParentUnit);

    while (!ready.empty()) {
        const ReadyItem item = ready.top();
        ready.pop();
        const std::size_t b_idx = item.index;
        const VisitedLocalBoundary& entry = visited_entries[b_idx];
        const std::size_t anc_idx = nearest_active_ancestor[b_idx];
        const std::size_t inherited_closed_unit =
            (anc_idx != kInvalidIdx) ? closed_unit_of_node[anc_idx] : HostCache::HostPlacementUnit::kNoParentUnit;
        if (!entry.closed_rows.empty()) {
            const std::size_t unit_idx = units.size();
            closed_unit_of_node[b_idx] = unit_idx;
            const std::size_t first_row = unit_source_rows.size();
            for (const std::size_t row : entry.closed_rows) {
                unit_source_rows.push_back(row);
                unit_groups.push_back(sources.group_ids[row]);
                unit_buckets.push_back(sources.buckets[row]);
            }
            units.push_back(HostCache::HostPlacementUnit{
                .first_row = first_row,
                .past_end_row = unit_source_rows.size(),
                .parent_unit = inherited_closed_unit,
            });
            unit_node_idx.push_back(b_idx);
            unit_children.emplace_back();
            if (inherited_closed_unit != HostCache::HostPlacementUnit::kNoParentUnit) {
                unit_children[inherited_closed_unit].push_back(unit_idx);
            }
        } else {
            // Carry the nearest ancestor's closed placement unit through
            // non-closed active boundaries so descendants still depend on it.
            closed_unit_of_node[b_idx] = inherited_closed_unit;
        }
        const std::size_t nonclosed_parent_unit = closed_unit_of_node[b_idx];
        for (const std::size_t row : entry.nonclosed_rows) {
            const std::size_t unit_idx = units.size();
            const std::size_t first_row = unit_source_rows.size();
            unit_source_rows.push_back(row);
            unit_groups.push_back(sources.group_ids[row]);
            unit_buckets.push_back(sources.buckets[row]);
            units.push_back(HostCache::HostPlacementUnit{
                .first_row = first_row,
                .past_end_row = unit_source_rows.size(),
                .parent_unit = nonclosed_parent_unit,
            });
            unit_node_idx.push_back(b_idx);
            unit_children.emplace_back();
            if (nonclosed_parent_unit != HostCache::HostPlacementUnit::kNoParentUnit) {
                unit_children[nonclosed_parent_unit].push_back(unit_idx);
            }
        }
        for (const std::size_t child_idx : active_children[b_idx]) {
            if (--in_degree[child_idx] == 0) {
                ready.push(ReadyItem{.first_seen = visited_entries[child_idx].first_seen, .index = child_idx});
            }
        }
    }

    // Track per-boundary dependency refcounts along the pin forest (stopping at
    // the deepest complete resident boundary, where leaf-only Host SLRU
    // eviction protects every ancestor) so rejecting a unit or subtree releases
    // pins used only by it in O(1) amortized time.
    std::vector<std::size_t> pin_parent(visited_nodes.size(), kInvalidIdx);
    for (std::size_t idx = 0; idx < visited_nodes.size(); ++idx) {
        if (visited_entries[idx].complete_on_host) {
            continue;
        }
        if (BoundaryTree::Node* next = next_walk_node(idx)) {
            if (const auto pit = node_to_idx.find(next); pit != node_to_idx.end()) {
                pin_parent[idx] = pit->second;
            }
        }
    }
    std::vector<std::size_t> active_dependents(visited_nodes.size(), 0);
    std::vector<std::uint8_t> unit_holding_pins(units.size(), 0);
    for (std::size_t u = 0; u < units.size(); ++u) {
        if (unit_node_idx[u] != kInvalidIdx) {
            ++active_dependents[unit_node_idx[u]];
            unit_holding_pins[u] = 1;
        }
    }
    for (auto it = resolved_order.rbegin(); it != resolved_order.rend(); ++it) {
        const std::size_t idx = *it;
        if (active_dependents[idx] > 0 && pin_parent[idx] != kInvalidIdx) {
            ++active_dependents[pin_parent[idx]];
        }
    }

    const auto node_has_pin_keys = [&](std::size_t idx) -> bool {
        const VisitedLocalBoundary& entry = visited_entries[idx];
        return (entry.complete_on_host &&
                coordinator_.Store().NumClosedBoundaryKeys(visited_nodes[idx]->tail_tokens) > 0) ||
               !entry.resident_closed_keys.empty();
    };
    // Nearest ancestor (including self) along `pin_parent` that owns at least
    // one resident closed key to check/pin on Pass-2 retry.
    std::vector<std::size_t> nearest_pin_node(visited_nodes.size(), kInvalidIdx);
    for (const std::size_t idx : resolved_order) {
        if (node_has_pin_keys(idx)) {
            nearest_pin_node[idx] = idx;
        } else if (pin_parent[idx] != kInvalidIdx) {
            nearest_pin_node[idx] = nearest_pin_node[pin_parent[idx]];
        }
    }

    const auto for_each_pin_key = [&](std::size_t idx, const auto& fn) {
        const VisitedLocalBoundary& entry = visited_entries[idx];
        if (entry.complete_on_host) {
            coordinator_.Store().ForEachClosedBoundaryKey(*visited_nodes[idx],
                                                          [&](std::size_t, const CacheKey& dep_key) { fn(dep_key); });
        } else {
            for (const CacheKey& dep_key : entry.resident_closed_keys) {
                fn(dep_key);
            }
        }
    };
    const auto acquire_node_pins = [&](std::size_t idx) -> bool {
        VisitedLocalBoundary& entry = visited_entries[idx];
        const std::size_t before = entry.resident_pins.size();
        for_each_pin_key(idx, [&](const CacheKey& dep_key) {
            ++pin_acquisitions;
            if (CacheBlockRef cached = coordinator_.Store().AcquireHostCachedBlock(dep_key)) {
                entry.resident_pins.push_back(VisitedLocalBoundary::ResidentPin{
                    .group_id = dep_key.group_id,
                    .block = std::move(cached),
                });
            }
        });
        return entry.resident_pins.size() > before;
    };

    // Pin resident closed dependencies for all active units before whole-batch
    // planning so FitWhole sees every active dependency protected.
    for (std::size_t idx = 0; idx < visited_nodes.size(); ++idx) {
        if (active_dependents[idx] > 0) {
            acquire_node_pins(idx);
        }
    }

    std::vector<std::uint8_t> node_pinned_by_accepted(visited_nodes.size(), 0);
    const auto mark_unit_pins_accepted = [&](std::size_t u) {
        for (std::size_t cur = unit_node_idx[u]; cur != kInvalidIdx && !node_pinned_by_accepted[cur];
             cur = pin_parent[cur]) {
            node_pinned_by_accepted[cur] = 1;
        }
    };
    std::vector<std::size_t> retry_pin_nodes;
    std::size_t retry_pin_stop = kInvalidIdx;
    std::vector<std::size_t> reject_stack;
    const BlockPool& host_pool = *coordinator_.Store().HostPool();
    HostCache::HostUnitPinHooks pin_hooks{
        .on_unit_accepted = mark_unit_pins_accepted,
        .on_unit_rejected = [&](std::size_t root_unit,
                                std::vector<std::pair<std::uint32_t, CacheBlockLocation>>* newly_unpinned) -> bool {
            bool released_any = false;
            reject_stack.clear();
            reject_stack.push_back(root_unit);
            while (!reject_stack.empty()) {
                const std::size_t u = reject_stack.back();
                reject_stack.pop_back();
                if (!unit_holding_pins[u]) {
                    continue;
                }
                unit_holding_pins[u] = 0;
                for (const std::size_t child_u : unit_children[u]) {
                    if (unit_holding_pins[child_u]) {
                        reject_stack.push_back(child_u);
                    }
                }
                std::size_t cur = unit_node_idx[u];
                while (cur != kInvalidIdx) {
                    _assert(active_dependents[cur] > 0, "dependency pin refcount underflowed");
                    if (--active_dependents[cur] > 0) {
                        break;
                    }
                    if (!visited_entries[cur].resident_pins.empty()) {
                        for (const auto& pin : visited_entries[cur].resident_pins) {
                            if (pin.block && pin.block.use_count() == 2u) {
                                released_any = true;
                                if (newly_unpinned != nullptr) {
                                    newly_unpinned->emplace_back(pin.group_id, pin.block->Location());
                                }
                            }
                        }
                        visited_entries[cur].resident_pins.clear();
                    }
                    cur = pin_parent[cur];
                }
            }
            return released_any;
        },
        .for_each_temporary_pin =
            [&](const std::function<void(std::uint32_t, CacheBlockLocation, const BoundaryTree::Node*)>& visit) {
                for (std::size_t idx = 0; idx < visited_nodes.size(); ++idx) {
                    if (active_dependents[idx] == 0 || node_pinned_by_accepted[idx]) {
                        continue;
                    }
                    for (const auto& pin : visited_entries[idx].resident_pins) {
                        // use_count() == 2 means only PrefixCacheIndex and this
                        // temporary resident_pins entry hold the block (no
                        // external owners).
                        if (pin.block && pin.block.use_count() == 2u) {
                            visit(pin.group_id, pin.block->Location(), visited_nodes[idx]);
                        }
                    }
                }
            },
        .for_each_current_retry_pin =
            [&](const std::function<void(std::uint32_t, CacheBlockLocation, const BoundaryTree::Node*)>& visit) {
                for (const std::size_t idx : retry_pin_nodes) {
                    for (const auto& pin : visited_entries[idx].resident_pins) {
                        if (pin.block && pin.block.use_count() == 2u) {
                            visit(pin.group_id, pin.block->Location(), visited_nodes[idx]);
                        }
                    }
                }
            },
        .retry_pin_group_key = [&](std::size_t u) -> std::size_t {
            const std::size_t node_idx = unit_node_idx[u];
            if (node_idx == kInvalidIdx) {
                return HostCache::HostUnitPinHooks::kNoRetryPinGroup;
            }
            const std::size_t pin_idx = nearest_pin_node[node_idx];
            if (pin_idx == kInvalidIdx || active_dependents[pin_idx] > 0) {
                return HostCache::HostUnitPinHooks::kNoRetryPinGroup;
            }
            return pin_idx;
        },
        .acquire_retry_pins = [&](std::size_t u, const std::function<bool(CacheBlockLocation)>& is_planned_victim)
            -> HostCache::HostUnitPinHooks::RetryPinStatus {
            retry_pin_nodes.clear();
            retry_pin_stop = kInvalidIdx;
            const std::size_t node_idx = unit_node_idx[u];
            if (node_idx == kInvalidIdx) {
                return HostCache::HostUnitPinHooks::RetryPinStatus::kReadyNoNewPins;
            }
            const std::size_t pin_idx = nearest_pin_node[node_idx];
            if (pin_idx == kInvalidIdx || active_dependents[pin_idx] > 0) {
                return HostCache::HostUnitPinHooks::RetryPinStatus::kReadyNoNewPins;
            }
            std::size_t cur = node_idx;
            while (cur != kInvalidIdx && active_dependents[cur] == 0) {
                retry_pin_nodes.push_back(cur);
                cur = pin_parent[cur];
            }
            retry_pin_stop = cur;
            for (const std::size_t idx : retry_pin_nodes) {
                bool blocked = false;
                for_each_pin_key(idx, [&](const CacheKey& dep_key) {
                    if (blocked) {
                        return;
                    }
                    const auto loc = coordinator_.Store().LocationOf(host_pool, dep_key.group_id, dep_key);
                    if (!loc || is_planned_victim(*loc)) {
                        blocked = true;
                    }
                });
                if (blocked) {
                    retry_pin_nodes.clear();
                    retry_pin_stop = kInvalidIdx;
                    return HostCache::HostUnitPinHooks::RetryPinStatus::kBlocked;
                }
            }
            bool pinned_any = false;
            for (const std::size_t idx : retry_pin_nodes) {
                pinned_any |= acquire_node_pins(idx);
            }
            return pinned_any ? HostCache::HostUnitPinHooks::RetryPinStatus::kReadyPinnedNew
                              : HostCache::HostUnitPinHooks::RetryPinStatus::kReadyNoNewPins;
        },
        .finish_retry_pins =
            [&](std::size_t u, bool accepted,
                std::vector<std::pair<std::uint32_t, CacheBlockLocation>>* newly_unpinned) {
                if (accepted) {
                    if (unit_node_idx[u] != kInvalidIdx) {
                        unit_holding_pins[u] = 1;
                        if (!retry_pin_nodes.empty()) {
                            for (const std::size_t idx : retry_pin_nodes) {
                                ++active_dependents[idx];
                            }
                            if (retry_pin_stop != kInvalidIdx) {
                                ++active_dependents[retry_pin_stop];
                            }
                        } else {
                            std::size_t cur = unit_node_idx[u];
                            while (cur != kInvalidIdx && active_dependents[cur] == 0) {
                                ++active_dependents[cur];
                                cur = pin_parent[cur];
                            }
                            if (cur != kInvalidIdx) {
                                ++active_dependents[cur];
                            }
                        }
                        mark_unit_pins_accepted(u);
                    }
                } else {
                    for (const std::size_t idx : retry_pin_nodes) {
                        if (newly_unpinned != nullptr) {
                            for (const auto& pin : visited_entries[idx].resident_pins) {
                                if (pin.block && pin.block.use_count() == 2u) {
                                    newly_unpinned->emplace_back(pin.group_id, pin.block->Location());
                                }
                            }
                        }
                        visited_entries[idx].resident_pins.clear();
                    }
                }
                retry_pin_nodes.clear();
                retry_pin_stop = kInvalidIdx;
            },
    };

    HostCache::HostAllocationBatch unit_alloc =
        coordinator_.Host().AcquireHostUnits(unit_groups, unit_buckets, units, &pin_hooks);
    last_pending_store_boundary_visits_ = boundary_visits;
    last_pending_store_pin_acquisitions_ = pin_acquisitions;
    _assert(unit_alloc.blocks.size() == unit_source_rows.size(), "Host unit allocation must stay aligned");
    stats.no_placement += unit_alloc.stats.unallocated;

    const bool pin_source = guard == StoreSourceGuard::kPinnedUntilAck;
    std::vector<CacheTransfer> transfers;
    std::vector<StoreTicket> tickets;
    std::vector<std::size_t> granted_node_indices;
    transfers.reserve(unit_alloc.stats.allocated);
    tickets.reserve(unit_alloc.stats.allocated);
    for (std::size_t j = 0; j < unit_source_rows.size(); ++j) {
        CacheBlockRef& host_block_ref = unit_alloc.blocks[j];
        if (!host_block_ref) {
            continue;
        }
        const std::size_t i = unit_source_rows[j];
        const std::size_t node_idx = key_node_indices[i];
        if (node_idx != kInvalidIdx) {
            granted_node_indices.push_back(node_idx);
        }
        const GroupAllocator& manager = coordinator_.Allocator(static_cast<std::int32_t>(sources.group_ids[i]));
        _assert(
            manager.BucketOf(sources.device_block_refs[i]->Location()) == manager.BucketOf(host_block_ref->Location()),
            "Host store pairs blocks of different owners");
        transfers.push_back(CacheTransfer{
            .group_id = sources.group_ids[i],
            .source_page = manager.ResolveCacheBlockId(*sources.device_block_refs[i]),
            .destination_page = manager.ResolveCacheBlockId(*host_block_ref),
            .content_hash = sources.keys[i].content_hash.ToString(),
            .page_offset = sources.keys[i].page_offset,
        });
        tickets.push_back(StoreTicket{
            std::move(sources.keys[i]),
            pin_source ? std::move(sources.device_block_refs[i]) : CacheBlockRef{},
            std::move(host_block_ref),
        });
        ++stats.blocks[sources.group_ids[i]];
    }

    if (transfers.empty()) {
        return std::nullopt;
    }
    const std::uint32_t op_id = nextOpId();
    std::vector<CacheBlockRef> prefix_pins;
    std::vector<BoundaryTree::Hold> boundary_holds;
    WriteBackPrefixWaitGuard prefix_waiters;
    if (!granted_node_indices.empty()) {
        prefix_waiters = WriteBackPrefixWaitGuard{op_id, write_back_prefix_waiters_};
        std::vector<std::uint8_t> needed_visited(visited_nodes.size(), 0);
        std::vector<std::uint8_t> held(visited_nodes.size(), 0);
        for (const std::size_t start_idx : granted_node_indices) {
            if (!held[start_idx]) {
                held[start_idx] = 1;
                boundary_holds.push_back(boundaries.HoldForStore(*visited_nodes[start_idx]));
            }
            std::size_t cur_idx = start_idx;
            while (cur_idx != kInvalidIdx && !needed_visited[cur_idx]) {
                needed_visited[cur_idx] = 1;
                VisitedLocalBoundary& entry = visited_entries[cur_idx];
                for (auto& pin : entry.resident_pins) {
                    prefix_pins.push_back(std::move(pin.block));
                }
                entry.resident_pins.clear();
                for (const CacheKey& dep_key : entry.in_flight_deps) {
                    prefix_waiters.Add(dep_key);
                }
                if (entry.complete_on_host) {
                    break;
                }
                BoundaryTree::Node* next = next_walk_node(cur_idx);
                if (next == nullptr) {
                    break;
                }
                const auto pit = node_to_idx.find(next);
                cur_idx = (pit != node_to_idx.end()) ? pit->second : kInvalidIdx;
            }
        }
    }
    const bool inserted = write_backs_
                              .emplace(op_id, InFlightWriteBack{.guard = guard,
                                                                .tickets = std::move(tickets),
                                                                .prefix_pins = std::move(prefix_pins),
                                                                .boundary_holds = std::move(boundary_holds),
                                                                .prefix_waiters = std::move(prefix_waiters),
                                                                .publishes_at_ack = true})
                              .second;
    _assert(inserted, "duplicate store op id");
    ++stats.ops;
    return WriteBackOperation{
        .op_id = op_id,
        .transfers = std::move(transfers),
        .source_pinned = pin_source,
    };
}

CacheBlockRef TierTransferManager::acquireStoreSource(const CacheKey& key, WriteBackStats& stats,
                                                      std::unordered_set<CacheKey, CacheKeyHash>& storing_keys,
                                                      PinnedStoreSources* pinned_sources) const {
    if (coordinator_.Host().ContainsHostCachedBlock(key)) {
        ++stats.host_cached;
        return {};
    }
    if (!storing_keys.insert(key).second) {
        ++stats.in_flight;
        return {};
    }
    // An early write must use the finished request's block. The Device
    // index may point to the same key in a forward that is still running.
    CacheBlockRef source =
        pinned_sources ? std::move(pinned_sources->at(key)) : coordinator_.AcquireDeviceCachedBlock(key);
    if (!source) {
        ++stats.evicted_before_drain;
    }
    return source;
}

void TierTransferManager::appendStoreSource(StoreSources& batch, const CacheKey& key, CacheBlockRef source) const {
    batch.group_ids.push_back(key.group_id);
    batch.buckets.push_back(
        coordinator_.Allocator(static_cast<std::int32_t>(key.group_id)).BucketOf(source->Location()));
    batch.keys.push_back(key);
    batch.device_block_refs.push_back(std::move(source));
}

SharedL2WriteOperation TierTransferManager::startSharedL2Write(StoreSources sources) {
    WriteBackStats& stats = write_back_stats_[static_cast<std::size_t>(HostStoreCause::kPublication)];
    SharedL2WriteOperation write{.op_id = nextOpId(), .keys = sources.keys, .buckets = std::move(sources.buckets)};
    write.device_blocks.reserve(sources.keys.size());
    const auto write_carries_checkpoint = [&write](const ContentHash& hash) {
        return std::ranges::any_of(write.checkpoints, [&](const CheckpointTree::Checkpoint& checkpoint) {
            return (checkpoint.tail ? checkpoint.tail->hash : ContentHash{checkpoint.prefix_hashes.back()}) == hash;
        });
    };
    for (std::size_t i = 0; i < sources.keys.size(); ++i) {
        const CacheKey& key = sources.keys[i];
        write.device_blocks.push_back(coordinator_.Allocator(static_cast<std::int32_t>(key.group_id))
                                          .ResolveCacheBlockId(*sources.device_block_refs[i]));
        ++stats.blocks[key.group_id];
        // A checkpoint rides with its State block, once per
        // write: the owner records it when the block is registered.
        if (!coordinator_.GroupIsState(key.group_id) || write_carries_checkpoint(key.content_hash)) {
            continue;
        }
        if (std::optional<CheckpointTree::Checkpoint> checkpoint =
                coordinator_.Checkpoints().CheckpointOf(key.content_hash)) {
            write.checkpoints.push_back(std::move(*checkpoint));
        }
    }
    shared_l2_writes_.emplace(write.op_id,
                              InFlightSharedL2Write{.keys = std::move(sources.keys),
                                                    .device_block_refs = std::move(sources.device_block_refs)});
    ++stats.ops;
    return write;
}

std::vector<SharedL2WriteOperation> TierTransferManager::StartSharedL2Writes(const SharedL2Config& limits) {
    ProfileSpan profile_span{"TierTransferManager::StartSharedL2Writes"};
    return startSharedL2WriteBatches(limits, /*pinned_sources=*/nullptr);
}

std::vector<SharedL2WriteOperation> TierTransferManager::StartEarlySharedL2Writes(const SharedL2Config& limits,
                                                                                  PinnedStoreSources pinned_sources) {
    ProfileSpan span("TierTransferManager::StartEarlySharedL2Writes");
    if (pinned_sources.empty()) return {};
    return startSharedL2WriteBatches(limits, &pinned_sources);
}

std::vector<SharedL2WriteOperation> TierTransferManager::startSharedL2WriteBatches(const SharedL2Config& limits,
                                                                                   PinnedStoreSources* pinned_sources) {
    if (!coordinator_.Host().HasPendingStores() || !HasSharedL2WriteCapacity(limits)) return {};
    const auto max_keys = static_cast<std::size_t>(limits.max_keys_per_write);

    std::unordered_set<CacheKey, CacheKeyHash> storing_keys;
    for (const auto& [op_id, write] : shared_l2_writes_) {
        storing_keys.insert(write.keys.begin(), write.keys.end());
    }
    WriteBackStats& stats = write_back_stats_[static_cast<std::size_t>(HostStoreCause::kPublication)];
    std::vector<SharedL2WriteOperation> writes;
    StoreSources batch;
    const auto append = [&](const CacheKey& key) {
        auto source = acquireStoreSource(key, stats, storing_keys, pinned_sources);
        if (!source) return;
        appendStoreSource(batch, key, std::move(source));
        if (batch.keys.size() == max_keys) {
            writes.push_back(startSharedL2Write(std::move(batch)));
            batch = {};
        }
    };
    auto& host = coordinator_.Host();
    if (pinned_sources) {
        // The finishing request's keys can be scattered throughout the queue.
        host.DrainPendingStoresIf(
            [&](const CacheKey& key) { return HasSharedL2WriteCapacity(limits) && pinned_sources->contains(key); },
            append);
    } else {
        // Ordinary writes only need the front of the queue.
        while (host.HasPendingStores() && HasSharedL2WriteCapacity(limits)) {
            for (const auto& candidate : host.TakePendingStores(max_keys - batch.keys.size())) {
                append(candidate.key);
            }
        }
    }
    if (!batch.keys.empty()) writes.push_back(startSharedL2Write(std::move(batch)));
    return writes;
}

void TierTransferManager::CompleteSharedL2Write(const cache::SharedL2WriteDone& event) {
    // The record goes with its pins: the sources are evictable again.
    if (shared_l2_writes_.erase(event.op_id) != 1) {
        throw std::invalid_argument("completion of an unknown shared L2 write");
    }
}

bool TierTransferManager::HasPinnedStoresInFlight() const {
    return !shared_l2_writes_.empty() || std::ranges::any_of(write_backs_, [](const auto& entry) {
        return entry.second.guard == StoreSourceGuard::kPinnedUntilAck;
    });
}

LoadBackOperation TierTransferManager::StartPrefixLoad(std::vector<BlockTransfer> block_transfers) {
    _assert(!block_transfers.empty(), "prefix load requires at least one block transfer");
    for (const BlockTransfer& pair : block_transfers) {
        _assert(coordinator_.Host().IsHostCachedBlock(pair.source->Location()),
                "pinned Host block lost its cache entry before load emission");
    }
    LoadBackOperation op = startLoadBack(std::move(block_transfers));
    ++prefix_load_stats_.ops;
    for (const CacheTransfer& transfer : op.transfers) {
        ++prefix_load_stats_.blocks[transfer.group_id];
    }
    return op;
}

LoadBackOperation TierTransferManager::startLoadBack(std::vector<BlockTransfer> block_transfers) {
    std::vector<CacheTransfer> transfers = resolveTransfers(block_transfers);
    const std::uint32_t op_id = nextOpId();
    const bool inserted = load_backs_.emplace(op_id, std::move(block_transfers)).second;
    _assert(inserted, "duplicate loadback op id");
    return LoadBackOperation{
        .op_id = op_id,
        .transfers = std::move(transfers),
        .telemetry = PrefixLoadTelemetry{.op_generation = (next_op_id_ - 1) >> 32},
    };
}

std::vector<HostPublication> TierTransferManager::CompleteWriteBack(std::uint32_t op_id) {
    // The runtime emits this ACK only after the asynchronous copy completes.
    // Transfer errors terminate the runtime and must never publish cache state.
    auto it = write_backs_.find(op_id);
    if (it == write_backs_.end() || it->second.acked) {
        return {};
    }
    if (const auto* host = coordinator_.Store().HostPool(); host && host->HostTails()) {
        const auto& tails = host->HostTails();
        std::vector<std::int32_t> blocks;
        for (const StoreTicket& ticket : it->second.tickets) {
            if (ticket.key.group_id == tails->Config().group)
                blocks.push_back(host->ResolveCacheBlockId(ticket.key.group_id, ticket.host_block_ref->Location()));
        }
        tails->Commit(blocks);
    }
    it->second.acked = true;
    // If an ancestor write-back has not ACKed yet, drop Device source pins
    // immediately (the DMA already completed) but defer Host publication until
    // every waited-on closed prefix key resolves, keeping `in_flight` alive so
    // retraction images do not restore before their Host L2 rows publish.
    if (it->second.publishes_at_ack && !it->second.prefix_waiters.Empty()) {
        for (StoreTicket& ticket : it->second.tickets) {
            ticket.device_block_ref.reset();
        }
        return {};
    }

    std::vector<HostPublication> published;
    std::deque<std::uint32_t> ready_ops;
    ready_ops.push_back(op_id);
    while (!ready_ops.empty()) {
        const std::uint32_t current_op = ready_ops.front();
        ready_ops.pop_front();
        auto cur_it = write_backs_.find(current_op);
        if (cur_it == write_backs_.end()) {
            continue;
        }
        // An eviction write-back's tickets publish through their segments: they
        // go with the op, and the segments hold the same Host blocks. Erasing
        // the record lands every StoreWait on the op.
        std::vector<StoreTicket> stores =
            cur_it->second.publishes_at_ack ? std::move(cur_it->second.tickets) : std::vector<StoreTicket>{};
        std::vector<CacheBlockRef> prefix_pins = std::move(cur_it->second.prefix_pins);
        // Released once the Host entries below hold their boundaries themselves.
        std::vector<BoundaryTree::Hold> boundary_holds = std::move(cur_it->second.boundary_holds);
        write_backs_.erase(cur_it);
        // Publishing the Host entry also drops the tickets' Device pins (if any)
        // when `stores` goes out of scope: the source is evictable again. When
        // the key already has a canonical Host entry (an L3 prefetch of it
        // landed first), Register re-points the ticket's reference to that entry
        // and the ticket's own block goes unindexed; the returned publication
        // names the canonical block so the images pinned on the ticket's block
        // follow.
        std::vector<HostPublication> op_published;
        op_published.reserve(stores.size());
        if (!stores.empty() && coordinator_.Store().UsesSlru() && coordinator_.Store().HasPrefixClosedGroups()) {
            const BoundaryTree& boundaries = coordinator_.Store().Boundaries();
            std::ranges::stable_sort(stores, [&](const StoreTicket& a, const StoreTicket& b) {
                const BoundaryTree::Node* na = boundaries.Find(a.key.content_hash);
                const BoundaryTree::Node* nb = boundaries.Find(b.key.content_hash);
                const std::int32_t ta = na != nullptr ? na->boundary_tokens : std::numeric_limits<std::int32_t>::max();
                const std::int32_t tb = nb != nullptr ? nb->boundary_tokens : std::numeric_limits<std::int32_t>::max();
                if (ta != tb) {
                    return ta < tb;
                }
                const bool ca = coordinator_.Store().Groups()[a.key.group_id].Matcher().IsPrefixClosed();
                const bool cb = coordinator_.Store().Groups()[b.key.group_id].Matcher().IsPrefixClosed();
                return ca && !cb;
            });
        }
        for (StoreTicket& ticket : stores) {
            if (coordinator_.Host().CacheHostBlock(ticket.host_block_ref, ticket.key,
                                                   /*inherited_metadata=*/std::nullopt)) {
                op_published.push_back(HostPublication{.key = ticket.key, .block = ticket.host_block_ref});
            }
        }
        boundary_holds.clear();
        // Under Host SLRU, advance verified Host closed-prefix coverage for
        // newly published closed boundaries whose parent is already verified so
        // later drains stop at the deepest complete resident boundary in O(1).
        if (coordinator_.Store().UsesSlru() && coordinator_.Store().HasPrefixClosedGroups()) {
            BoundaryTree& boundaries = coordinator_.Store().Boundaries();
            for (const HostPublication& pub : op_published) {
                if (!coordinator_.Store().Groups()[pub.key.group_id].Matcher().IsPrefixClosed()) {
                    continue;
                }
                BoundaryTree::Node* node = boundaries.Find(pub.key.content_hash);
                if (node == nullptr || node->boundary_tokens <= 0 || boundaries.IsHostClosedPrefixVerified(*node)) {
                    continue;
                }
                if (node->ClosedEntries(BoundaryTree::kHost) ==
                        coordinator_.Store().NumClosedBoundaryKeys(node->tail_tokens) &&
                    (node->parent == nullptr || boundaries.IsHostClosedPrefixVerified(*node->parent))) {
                    boundaries.MarkHostClosedPrefixVerified(*node);
                }
            }
        }
        // Attach pins onto any open write-backs waiting on this op's closed
        // prefix keys (and drain any already-ACKed ops whose last waiter just
        // resolved, including keys that failed to publish so no deferred op can
        // stall) before dropping this op's own prefix pins.
        if (!write_back_prefix_waiters_.empty() && coordinator_.Store().HasPrefixClosedGroups()) {
            for (const StoreTicket& ticket : stores) {
                if (!coordinator_.Store().Groups()[ticket.key.group_id].Matcher().IsPrefixClosed()) {
                    continue;
                }
                const auto waiter_it = write_back_prefix_waiters_.find(ticket.key);
                if (waiter_it == write_back_prefix_waiters_.end()) {
                    continue;
                }
                const CacheBlockRef cached = coordinator_.Store().AcquireHostCachedBlock(ticket.key);
                std::vector<std::uint32_t> waiting_ops = std::move(waiter_it->second);
                write_back_prefix_waiters_.erase(waiter_it);
                for (const std::uint32_t waiting_op_id : waiting_ops) {
                    const auto wb_it = write_backs_.find(waiting_op_id);
                    FatalCheck(wb_it != write_backs_.end(), "a write-back prefix waiter belongs to an open write-back");
                    if (wb_it->second.prefix_waiters.Consume(ticket.key)) {
                        if (cached) {
                            wb_it->second.prefix_pins.push_back(cached);
                        }
                        if (wb_it->second.acked && wb_it->second.prefix_waiters.Empty()) {
                            ready_ops.push_back(waiting_op_id);
                        }
                    }
                }
            }
        }
        prefix_pins.clear();
        published.insert(published.end(), std::make_move_iterator(op_published.begin()),
                         std::make_move_iterator(op_published.end()));
    }
    // A segment publishes at the last ACK it waits for, in drain order,
    // less the members that became dead meanwhile.
    WriteBackStats& eviction_stats = write_back_stats_[static_cast<std::size_t>(HostStoreCause::kEviction)];
    auto pending = in_flight_segments_.begin();
    for (auto segment = pending; segment != in_flight_segments_.end(); ++segment) {
        if (!std::ranges::all_of(segment->stores, &StoreWait::Landed)) {
            if (pending != segment) *pending = std::move(*segment);
            ++pending;
            continue;
        }
        const std::size_t num_members = segment->segment.members.size();
        std::vector<HostPublication> settled =
            coordinator_.Host().SettleEvictedSegment(std::move(segment->segment), /*placed_on_host=*/true);
        eviction_stats.cancelled += num_members - settled.size();
        published.insert(published.end(), std::make_move_iterator(settled.begin()),
                         std::make_move_iterator(settled.end()));
    }
    in_flight_segments_.erase(pending, in_flight_segments_.end());
    return published;
}

std::optional<WriteBackOperation> TierTransferManager::StartEvictionStores() {
    std::vector<CacheEvictor::EvictedSegment> segments = coordinator_.TakeEvictedSegments();
    if (segments.empty()) {
        return std::nullopt;
    }
    ProfileSpan profile_span{"TierTransferManager::StartEvictionStores"};
    std::pmr::monotonic_buffer_resource scratch;
    WriteBackStats& stats = write_back_stats_[static_cast<std::size_t>(HostStoreCause::kEviction)];
    // The newest Device access first, recording order among equals: the
    // placement drops whole segments from the back, the oldest first.
    std::ranges::stable_sort(segments, std::ranges::greater{}, &CacheEvictor::EvictedSegment::newest_access_epoch);
    const InFlightHostBlocks in_flight_blocks = inFlightHostBlocks();
    std::vector<std::vector<StoreWait>> stores(segments.size());
    // Per row to place, its member's index in its segment, with the group and
    // bucket of each: the Host copy lives in its Device source's bucket.
    std::vector<std::size_t> member_of_row;
    std::vector<std::uint32_t> group_ids;
    std::vector<std::int32_t> buckets;
    std::vector<HostCache::HostSegmentRows> segment_rows;
    // The row copying each key. A key recorded twice is copied once: the
    // segments recording it were merged (TakeEvictedSegments), and its later
    // members share that row's block.
    FlatHashMap<const CacheKey*, std::size_t> row_of_key{&scratch};
    for (std::size_t s = 0; s < segments.size(); ++s) {
        const std::size_t first_row = member_of_row.size();
        for (std::size_t m = 0; m < segments[s].members.size(); ++m) {
            CacheEvictor::EvictedBlock& member = segments[s].members[m];
            if (member.copy_required) continue;  // destination already reserved by the joint plan
            if (member.host_block) {
                ++stats.host_cached;  // held since the eviction
                continue;
            }
            if (const auto it = in_flight_blocks.find(member.key); it != in_flight_blocks.end()) {
                ++stats.in_flight;
                member.host_block = it->second.block;
                if (std::ranges::find(stores[s], it->second.store.op_id, &StoreWait::op_id) == stores[s].end()) {
                    stores[s].push_back(it->second.store);
                }
                continue;
            }
            if (!row_of_key.TryEmplace(&member.pending.key(), member_of_row.size()).second) {
                continue;  // a key's later member, counted with its segment below
            }
            member_of_row.push_back(m);
            group_ids.push_back(member.key.group_id);
            buckets.push_back(coordinator_.Allocator(static_cast<std::int32_t>(member.key.group_id))
                                  .BucketOf(member.device_location));
        }
        segment_rows.push_back(
            HostCache::HostSegmentRows{.first_row = first_row, .past_end_row = member_of_row.size()});
    }
    HostCache::HostAllocationBatch host_allocation;
    if (!group_ids.empty()) host_allocation = coordinator_.Host().AcquireHostSegments(group_ids, buckets, segment_rows);
    _assert(host_allocation.blocks.size() == member_of_row.size(), "Host allocation result must stay aligned");

    // A stream-ordered store: the Device sources left the index at the
    // eviction and may be granted again in this plan, so no ticket holds
    // them; the runtime orders the copy ahead of the plan's page reuse.
    std::optional<std::uint32_t> op_id;
    // The op's lifetime: segments wait on the op before its record exists,
    // so it is made here and handed to the record below.
    std::shared_ptr<const StoreInFlight> in_flight;
    std::vector<CacheTransfer> transfers;
    std::vector<StoreTicket> tickets;
    transfers.reserve(host_allocation.stats.allocated);
    tickets.reserve(host_allocation.stats.allocated);
    const auto copy = [&](CacheEvictor::EvictedBlock& member, CacheBlockRef destination) {
        const auto& allocator = coordinator_.Allocator(static_cast<std::int32_t>(member.key.group_id));
        FatalCheck(allocator.BucketOf(member.device_location) == allocator.BucketOf(destination->Location()),
                   "reserved Host destination has the source owner");
        if (!op_id) {
            op_id = nextOpId();
            in_flight = std::make_shared<StoreInFlight>();
        }
        transfers.push_back(CacheTransfer{.group_id = member.key.group_id,
                                          .source_page = coordinator_.Store().DevicePool().ResolveCacheBlockId(
                                              member.key.group_id, member.device_location),
                                          .destination_page = allocator.ResolveCacheBlockId(*destination),
                                          .content_hash = member.key.content_hash.ToString(),
                                          .page_offset = member.key.page_offset});
        tickets.push_back(StoreTicket{member.key, CacheBlockRef{}, destination});
        member.host_block = std::move(destination);
        member.copy_required = false;
        ++stats.blocks[member.key.group_id];
        if (member.written_back_before) ++stats.recopied;
    };
    for (std::size_t s = 0; s < segments.size(); ++s) {
        const HostCache::HostSegmentRows& row_range = segment_rows[s];
        // A segment is placed whole or not at all.
        if (row_range.first_row < row_range.past_end_row && !host_allocation.blocks[row_range.first_row]) {
            // Its rows and the later members that would have shared them.
            stats.no_placement += static_cast<std::uint64_t>(std::ranges::count_if(
                segments[s].members, [](const CacheEvictor::EvictedBlock& member) { return !member.host_block; }));
            coordinator_.Host().SettleEvictedSegment(std::move(segments[s]), /*placed_on_host=*/false);
            continue;
        }
        bool emitted = false;
        for (auto& member : segments[s].members) {
            if (!member.copy_required) continue;
            copy(member, std::move(member.host_block));
            emitted = true;
        }
        for (std::size_t row = row_range.first_row; row < row_range.past_end_row; ++row) {
            CacheEvictor::EvictedBlock& member = segments[s].members[member_of_row[row]];
            FatalCheck(bool(host_allocation.blocks[row]), "a Host segment is placed whole");
            copy(member, std::move(host_allocation.blocks[row]));
            emitted = true;
        }
        // A key's later members share the block its row was placed in.
        for (CacheEvictor::EvictedBlock& member : segments[s].members) {
            if (!member.host_block) {
                const std::size_t* row = row_of_key.Find(&member.pending.key());
                _assert(row != nullptr, "a repeated store key has a placement row");
                _assert(*row >= row_range.first_row && *row < row_range.past_end_row,
                        "the segments recording a key are merged into one");
                member.host_block = segments[s].members[member_of_row[*row]].host_block;
                ++stats.in_flight;  // queued twice in this drain
            }
        }
        if (emitted) {
            stores[s].push_back(StoreWait{.op_id = *op_id, .in_flight = in_flight});
        }
        if (stores[s].empty()) {
            // Every member is on the Host already: nothing to wait for.
            const std::size_t num_members = segments[s].members.size();
            stats.cancelled +=
                num_members -
                coordinator_.Host().SettleEvictedSegment(std::move(segments[s]), /*placed_on_host=*/true).size();
            continue;
        }
        in_flight_segments_.push_back(
            InFlightSegment{.segment = std::move(segments[s]), .stores = std::move(stores[s])});
    }
    if (!op_id) {
        return std::nullopt;
    }
    const bool inserted = write_backs_
                              .emplace(*op_id, InFlightWriteBack{.guard = StoreSourceGuard::kStreamOrdered,
                                                                 .tickets = std::move(tickets),
                                                                 .publishes_at_ack = false,
                                                                 .in_flight = std::move(in_flight)})
                              .second;
    _assert(inserted, "duplicate store op id");
    ++stats.ops;
    return WriteBackOperation{
        .op_id = *op_id,
        .transfers = std::move(transfers),
        .source_pinned = false,
    };
}

std::int32_t TierTransferManager::DemoteInFlightEvictions(std::span<const CacheKey> keys) {
    if (in_flight_segments_.empty() || keys.empty()) {
        return 0;
    }
    const std::unordered_set<CacheKey, CacheKeyHash> demoted_keys(keys.begin(), keys.end());
    std::int32_t demoted = 0;
    // Per key, the members holding its Host entry to publish into: the Host
    // held it when the Device entry was evicted, or an earlier store
    // published it since.
    std::unordered_map<CacheKey, std::uint32_t, CacheKeyHash> host_entry_holds;
    for (InFlightSegment& in_flight : in_flight_segments_) {
        for (CacheEvictor::EvictedBlock& member : in_flight.segment.members) {
            if (!demoted_keys.contains(member.key)) {
                continue;
            }
            const bool holds_host_entry =
                member.host_block && member.host_block == coordinator_.Store().AcquireHostCachedBlock(member.key);
            if (holds_host_entry) {
                ++host_entry_holds[member.key];
            }
            if (!member.metadata.demoted) {
                member.metadata.eviction.last_access_epoch = CacheStore::kDemotedAccessEpoch;
                member.metadata.eviction.was_acquired = false;
                member.metadata.demoted = true;
                // One publishing into a Host entry counts with that entry.
                demoted += holds_host_entry ? 0 : 1;
            }
        }
    }
    // The settlement keeps the newer of a member's date and its Host entry's,
    // so the Host entry is dated back here.
    for (const auto& [key, holds] : host_entry_holds) {
        demoted += coordinator_.Host().DemoteHostEntryHeldByWriteBack(key, holds) ? 1 : 0;
    }
    return demoted;
}

void TierTransferManager::CompleteLoadBack(std::uint32_t op_id) {
    // Both ends were pinned for the copy; the destinations were published
    // when the admission claimed the Host hit, so the ACK only lets go.
    load_backs_.erase(op_id);
}

std::vector<std::unordered_set<std::int32_t>> TierTransferManager::LoadBackDestinations() const {
    std::vector<std::unordered_set<std::int32_t>> destinations(static_cast<std::size_t>(coordinator_.NumGroups()));
    for (const auto& [op_id, transfers] : load_backs_) {
        for (const BlockTransfer& transfer : transfers) {
            const GroupAllocator& allocator = coordinator_.Allocator(static_cast<std::int32_t>(transfer.group_id));
            destinations[transfer.group_id].insert(allocator.ResolveCacheBlockId(*transfer.destination));
        }
    }
    return destinations;
}

TierTransferManager::InFlightHostBlocks TierTransferManager::inFlightHostBlocks() const {
    if (write_backs_.empty()) return {};
    InFlightHostBlocks by_key;
    std::size_t tickets = 0;
    for (const auto& [op_id, write_back] : write_backs_) tickets += write_back.tickets.size();
    by_key.reserve(tickets);
    for (const auto& [op_id, write_back] : write_backs_) {
        for (const StoreTicket& ticket : write_back.tickets) {
            // Every drain dedupes against in-flight keys (StartPendingStores
            // skips them, the others borrow their ticket's block), so a key
            // travels on at most one ticket an ACK publishes, beside those of
            // eviction write-backs (which only an eviction drain borrows).
            const InFlightHostBlock carried{.block = ticket.host_block_ref,
                                            .store = StoreWait{.op_id = op_id, .in_flight = write_back.in_flight},
                                            .publishes_at_ack = write_back.publishes_at_ack};
            if (const auto [it, inserted] = by_key.emplace(ticket.key, carried);
                !inserted && carried.publishes_at_ack) {
                it->second = carried;
            }
        }
    }
    return by_key;
}

TierTransferManager::RetractionImageSplit TierTransferManager::SplitRetractionImage(
    std::span<const BlockTable> tables, std::int32_t num_tokens, std::vector<std::vector<ImageSlot>> published) const {
    const std::int32_t num_groups = coordinator_.NumGroups();
    RetractionImageSplit split{.host_slots = std::vector<std::vector<ImageSlot>>(static_cast<std::size_t>(num_groups))};
    // A published slot rides Host L2 as its prefix entry: the existing entry
    // when the key is already Host-cached, the in-flight ticket's block when
    // an earlier store carries it (the image then waits for that store too),
    // else a Host block acquired in the Device block's bucket and copied by
    // the retraction's own write-back -- one row to place.
    if (coordinator_.Host().HasPool()) {
        const InFlightHostBlocks in_flight = inFlightHostBlocks();
        // Under Host SLRU with prefix-closed groups, new Host L2 write-backs
        // may only be planned for boundaries whose closed prefix from token 0
        // is contiguously covered by `published` (e.g. a request restored from
        // the snapshot pool has private unindexed early pages, so later
        // published pages after that gap must ride the snapshot pool instead of
        // creating an orphaned Host suffix). Compute this purely from
        // `published` without touching BoundaryTree so imageShortfall and
        // retractVictim agree.
        const bool slru_closed_prefix = coordinator_.Store().UsesSlru() && coordinator_.Store().HasPrefixClosedGroups();
        std::unordered_set<ContentHash> allowed_new_host_hashes;
        if (slru_closed_prefix) {
            const CacheStore& store = coordinator_.Store();
            const std::int32_t page_tokens = store.PrefixGranularity();
            const std::int32_t full_pages = num_tokens / page_tokens;
            const std::int32_t tail_tokens = num_tokens % page_tokens;
            std::int32_t covered_full_pages = full_pages;
            bool covered_tail = tail_tokens > 0;
            std::int32_t sample_closed_group = -1;
            for (std::int32_t g = 0; g < num_groups; ++g) {
                if (!coordinator_.GroupMatcher(g).IsPrefixClosed()) {
                    continue;
                }
                if (sample_closed_group < 0) {
                    sample_closed_group = g;
                }
                const auto& slots = published[static_cast<std::size_t>(g)];
                std::int32_t contiguous = 0;
                for (const ImageSlot& s : slots) {
                    if (s.slot_index == contiguous) {
                        ++contiguous;
                    } else if (s.slot_index > contiguous) {
                        break;
                    }
                }
                const std::int32_t bpp = store.BlocksPerBoundary(g);
                const std::int32_t group_full_pages = std::min(full_pages, contiguous / bpp);
                covered_full_pages = std::min(covered_full_pages, group_full_pages);
                if (tail_tokens > 0) {
                    const std::int32_t tail_end = full_pages * bpp + store.TailBlocksFor(g, tail_tokens);
                    covered_tail = covered_tail && group_full_pages == full_pages && contiguous >= tail_end;
                }
            }
            if (sample_closed_group >= 0) {
                const auto& sample_slots = published[static_cast<std::size_t>(sample_closed_group)];
                const std::int32_t bpp = store.BlocksPerBoundary(sample_closed_group);
                allowed_new_host_hashes.reserve(static_cast<std::size_t>(covered_full_pages) +
                                                (covered_tail ? 1u : 0u));
                for (std::int32_t p = 0; p < covered_full_pages; ++p) {
                    allowed_new_host_hashes.insert(
                        sample_slots[static_cast<std::size_t>(p) * static_cast<std::size_t>(bpp)].key.content_hash);
                }
                if (covered_tail) {
                    allowed_new_host_hashes.insert(
                        sample_slots[static_cast<std::size_t>(full_pages) * static_cast<std::size_t>(bpp)]
                            .key.content_hash);
                }
            }
        }
        // The rows to place by boundary, each content hash numbered in the
        // order the image's slots first name it, the prefix-closed groups'
        // slots first so the shallowest boundary comes first whatever order
        // the groups are declared in; within one, in that group order and slot
        // order.
        struct Row {
            std::uint32_t group_id;
            std::int32_t bucket;
            ImageSlot slot;
        };
        std::unordered_map<ContentHash, std::size_t> boundary_of_hash;
        std::vector<std::vector<Row>> rows_by_boundary;
        std::vector<std::int32_t> group_order(static_cast<std::size_t>(num_groups));
        std::iota(group_order.begin(), group_order.end(), 0);
        std::ranges::stable_partition(group_order,
                                      [&](std::int32_t g) { return coordinator_.GroupMatcher(g).IsPrefixClosed(); });
        for (const std::int32_t g : group_order) {
            const GroupAllocator& allocator = coordinator_.Allocator(g);
            for (ImageSlot& slot : published[static_cast<std::size_t>(g)]) {
                const auto [boundary, numbered] =
                    boundary_of_hash.try_emplace(slot.key.content_hash, rows_by_boundary.size());
                if (numbered) {
                    rows_by_boundary.emplace_back();
                }
                if (CacheBlockRef cached = coordinator_.Store().AcquireHostCachedBlock(slot.key)) {
                    slot.block = std::move(cached);
                    split.host_slots[static_cast<std::size_t>(g)].push_back(std::move(slot));
                    continue;
                }
                // Only a store whose ACK publishes the key: an eviction
                // write-back's segment may publish it later or never, after
                // the image has counted its L2 leg as landed.
                if (const auto it = in_flight.find(slot.key); it != in_flight.end() && it->second.publishes_at_ack) {
                    if (std::ranges::find(split.host_slot_stores, it->second.store.op_id, &StoreWait::op_id) ==
                        split.host_slot_stores.end()) {
                        split.host_slot_stores.push_back(it->second.store);
                    }
                    slot.block = it->second.block;
                    split.host_slots[static_cast<std::size_t>(g)].push_back(std::move(slot));
                    continue;
                }
                if (slru_closed_prefix && !allowed_new_host_hashes.contains(slot.key.content_hash)) {
                    continue;
                }
                const std::int32_t bucket = allocator.BucketOf(slot.block->Location());
                rows_by_boundary[boundary->second].push_back(
                    Row{.group_id = static_cast<std::uint32_t>(g), .bucket = bucket, .slot = std::move(slot)});
            }
        }
        for (std::vector<Row>& rows : rows_by_boundary) {
            if (rows.empty()) {
                continue;  // the Host serves every slot at this hash already
            }
            split.boundaries.push_back(HostCache::HostSegmentRows{.first_row = split.slots.size(),
                                                                  .past_end_row = split.slots.size() + rows.size()});
            for (Row& row : rows) {
                split.group_ids.push_back(row.group_id);
                split.buckets.push_back(row.bucket);
                split.slots.push_back(std::move(row.slot));
            }
        }
    }

    // What the Host serves with the rows of the first `num_boundaries`
    // boundaries placed, per group: the rest is the snapshot pool's.
    const auto host_served = [&](std::size_t num_boundaries) {
        std::vector<std::vector<ImageSlot>> served = split.host_slots;
        const std::size_t num_rows = num_boundaries == 0 ? 0 : split.boundaries[num_boundaries - 1].past_end_row;
        for (std::size_t row = 0; row < num_rows; ++row) {
            served[split.group_ids[row]].push_back(split.slots[row]);
        }
        return served;
    };
    if (!split.boundaries.empty()) {
        split.num_host_boundaries =
            coordinator_.Host().NumHostBoundariesThatFit(split.group_ids, split.buckets, split.boundaries);
    }
    if (!coordinator_.SnapshotPoolHolds(tables, num_tokens, host_served(split.boundaries.size()))) {
        split.shortfall = ImageShortfall::kSnapshotPool;
    } else if (!coordinator_.SnapshotPoolHolds(tables, num_tokens, host_served(split.num_host_boundaries))) {
        split.shortfall = ImageShortfall::kHostL2;
    }
    return split;
}

std::optional<TierTransferManager::RetractionStores> TierTransferManager::StartRetractionStores(
    const std::string& request_id, std::int32_t request_pool_index, std::shared_ptr<SnapshotSlotIndex> blob_slot,
    std::span<const BlockTable> tables, std::int32_t num_tokens, RetractionImageSplit split) {
    _assert(blob_slot != nullptr && blob_slot->valid(), "a retraction image needs its blob slot");
    _assert(!split.shortfall, "a retraction takes only an image its split holds");
    WriteBackStats& stats = write_back_stats_[static_cast<std::size_t>(HostStoreCause::kRetraction)];
    // The split's Host slots: Host entries, or the blocks of stores in flight.
    const bool track_slru_closed_prefix =
        coordinator_.Store().UsesSlru() && coordinator_.Store().HasPrefixClosedGroups() && !split.slots.empty();
    std::vector<CacheKey> pre_existing_closed_keys;
    for (std::size_t g = 0; g < split.host_slots.size(); ++g) {
        const bool closed_group =
            track_slru_closed_prefix && coordinator_.GroupMatcher(static_cast<std::int32_t>(g)).IsPrefixClosed();
        for (const ImageSlot& slot : split.host_slots[g]) {
            if (coordinator_.Host().ContainsHostCachedBlock(slot.key)) {
                ++stats.host_cached;
            } else {
                ++stats.in_flight;
            }
            if (closed_group) {
                pre_existing_closed_keys.push_back(slot.key);
            }
        }
    }
    std::vector<std::vector<ImageSlot>> host_slots = std::move(split.host_slots);
    std::vector<StoreWait> image_stores = std::move(split.host_slot_stores);

    // The L2 leg: the rows of the boundaries the split counted get Host
    // blocks by its plan, copied by this retraction's own write-back.
    std::vector<StoreTicket> tickets;
    std::vector<BlockTransfer> host_store_pairs;
    if (!split.slots.empty()) {
        HostCache::HostAllocationBatch host_blocks =
            coordinator_.Host().AcquireHostBoundaries(split.group_ids, split.buckets, split.boundaries);
        const std::size_t num_host_rows =
            split.num_host_boundaries == 0 ? 0 : split.boundaries[split.num_host_boundaries - 1].past_end_row;
        _assert(host_blocks.stats.allocated == num_host_rows,
                "the Host places the rows of the boundaries the split counted");
        for (std::size_t i = 0; i < split.slots.size(); ++i) {
            CacheBlockRef& host_block = host_blocks.blocks[i];
            if (!host_block) {
                ++stats.snapshot_fallback;
                continue;  // a boundary past the ones the Host holds: this slot rides the snapshot pool instead
            }
            ImageSlot& slot = split.slots[i];
            host_store_pairs.push_back(BlockTransfer{
                .group_id = split.group_ids[i],
                .source = slot.block,
                .destination = host_block,
                .key = slot.key,
            });
            // The ticket's Host pin is dropped at the ACK, which publishes the
            // entry; the image's own pin on the same block outlives it.
            tickets.push_back(StoreTicket{slot.key, CacheBlockRef{}, host_block});
            slot.block = std::move(host_block);
            host_slots[split.group_ids[i]].push_back(std::move(slot));
        }
        for (std::vector<ImageSlot>& slots : host_slots) {
            std::ranges::sort(slots, {}, &ImageSlot::slot_index);
        }
    }

    // The tail leg: every other data slot, in the snapshot pool.
    std::optional<CacheCoordinator::ImageTaken> taken = coordinator_.TakeImage(tables, num_tokens, host_slots);
    if (!taken) {
        ++stats.image_refused;
        return std::nullopt;  // the acquired Host blocks and tickets die here, unused (no plan reaches this)
    }

    RetractionStores stores{.image = std::move(taken->image)};
    if (!tickets.empty()) {
        const std::uint32_t op_id = nextOpId();
        std::vector<CacheTransfer> transfers = resolveTransfers(host_store_pairs);
        for (std::size_t i = 0; i < transfers.size(); ++i) {
            transfers[i].content_hash = host_store_pairs[i].key.content_hash.ToString();
            transfers[i].page_offset = host_store_pairs[i].key.page_offset;
            ++stats.blocks[transfers[i].group_id];
        }
        std::vector<CacheBlockRef> prefix_pins;
        std::vector<BoundaryTree::Hold> boundary_holds;
        WriteBackPrefixWaitGuard prefix_waiters;
        if (coordinator_.Store().UsesSlru() && coordinator_.Store().HasPrefixClosedGroups()) {
            BoundaryTree& boundaries = coordinator_.Store().Boundaries();
            for (const StoreTicket& ticket : tickets) {
                BoundaryTree::Node* node = boundaries.Find(ticket.key.content_hash);
                if (node == nullptr) {
                    continue;
                }
                // One hold per boundary, whose tickets are adjacent.
                if (boundary_holds.empty() || &boundary_holds.back().node() != node) {
                    boundary_holds.push_back(boundaries.HoldForStore(*node));
                }
            }
            if (!pre_existing_closed_keys.empty()) {
                prefix_waiters = WriteBackPrefixWaitGuard{op_id, write_back_prefix_waiters_};
                for (const CacheKey& key : pre_existing_closed_keys) {
                    if (CacheBlockRef cached = coordinator_.Store().AcquireHostCachedBlock(key)) {
                        prefix_pins.push_back(std::move(cached));
                    } else {
                        prefix_waiters.Add(key);
                    }
                }
            }
        }
        const auto [record, inserted] =
            write_backs_.emplace(op_id, InFlightWriteBack{.guard = StoreSourceGuard::kStreamOrdered,
                                                          .tickets = std::move(tickets),
                                                          .prefix_pins = std::move(prefix_pins),
                                                          .boundary_holds = std::move(boundary_holds),
                                                          .prefix_waiters = std::move(prefix_waiters),
                                                          .publishes_at_ack = true});
        _assert(inserted, "duplicate store op id");
        image_stores.push_back(StoreWait{.op_id = op_id, .in_flight = record->second.in_flight});
        ++stats.ops;
        stores.host_store = WriteBackOperation{
            .op_id = op_id,
            .transfers = std::move(transfers),
            .source_pinned = false,
        };
    }
    {
        const std::uint32_t op_id = nextOpId();
        std::vector<CacheBlockRef> destinations;
        destinations.reserve(taken->store_pairs.size());
        for (const BlockTransfer& pair : taken->store_pairs) {
            destinations.push_back(pair.destination);
        }
        stores.snapshot_store = SnapshotStoreOperation{
            .op_id = op_id,
            .request_id = request_id,
            .request_pool_index = request_pool_index,
            .snapshot_slot = blob_slot->slot_,
            .transfers = resolveTransfers(taken->store_pairs),
        };
        const auto [record, inserted] = snapshot_stores_.emplace(
            op_id, InFlightSnapshotStore{.destinations = std::move(destinations), .blob_slot = std::move(blob_slot)});
        _assert(inserted, "duplicate snapshot store op id");
        image_stores.push_back(StoreWait{.op_id = op_id, .in_flight = record->second.in_flight});
    }
    stores.image_stores = std::move(image_stores);
    return stores;
}

SnapshotRestoreOperation TierTransferManager::StartSnapshotRestore(
    const std::string& request_id, ReqPoolIndex request_pool_index, DecodeSlotIndex decode_slot,
    std::shared_ptr<SnapshotSlotIndex> blob_slot, std::vector<BlockTransfer> load_pairs,
    std::vector<BlockTransfer> snapshot_pairs, std::uint64_t access_epoch) {
    _assert(request_pool_index.valid(), "a restore imports the slot-state blob into a request-pool row");
    _assert(blob_slot != nullptr && blob_slot->valid(), "a restore imports from the image's blob slot");
    for (const BlockTransfer& pair : load_pairs) {
        _assert(coordinator_.Host().IsHostCachedBlock(pair.source->Location()),
                "a restore's Host L2 row must come from a published Host entry");
    }
    SnapshotRestoreOperation op{
        .op_id = nextOpId(),
        .request_id = request_id,
        .request_pool_index = request_pool_index.slot_,
        .snapshot_slot = blob_slot->slot_,
        .transfers = resolveTransfers(load_pairs),
        .source_tier = std::vector<HostTier>(load_pairs.size(), HostTier::kL2),
        .telemetry =
            RestoreTelemetry{
                .op_generation = (next_op_id_ - 1) >> 32,
                .slot_generation = request_pool_index.generation(),
                .slot_previous_admission_id = request_pool_index.previous_admission_id(),
            },
    };
    // Only the L2 rows are Host L2 traffic; the snapshot-pool rows follow.
    if (!op.transfers.empty()) {
        ++restore_load_stats_.ops;
        for (const CacheTransfer& transfer : op.transfers) {
            ++restore_load_stats_.blocks[transfer.group_id];
        }
    }
    std::vector<CacheTransfer> pool_rows = resolveTransfers(snapshot_pairs);
    op.transfers.insert(op.transfers.end(), std::make_move_iterator(pool_rows.begin()),
                        std::make_move_iterator(pool_rows.end()));
    op.source_tier.insert(op.source_tier.end(), snapshot_pairs.size(), HostTier::kSnapshotPool);
    std::vector<BlockTransfer> transfers = std::move(load_pairs);
    transfers.insert(transfers.end(), std::make_move_iterator(snapshot_pairs.begin()),
                     std::make_move_iterator(snapshot_pairs.end()));
    const bool inserted =
        snapshot_restores_
            .emplace(op.op_id, InFlightSnapshotRestore{.request_id = request_id,
                                                       .transfers = std::move(transfers),
                                                       .blob_slot = std::move(blob_slot),
                                                       .request_pool_index = std::move(request_pool_index),
                                                       .decode_slot = std::move(decode_slot),
                                                       .access_epoch = access_epoch})
            .second;
    _assert(inserted, "duplicate snapshot restore op id");
    return op;
}

void TierTransferManager::CompleteSnapshotStore(std::uint32_t op_id) {
    snapshot_stores_.erase(op_id);
}

std::optional<std::string> TierTransferManager::SnapshotRestoreRequest(std::uint32_t op_id) const {
    const auto it = snapshot_restores_.find(op_id);
    return it == snapshot_restores_.end() ? std::nullopt : std::optional<std::string>{it->second.request_id};
}

TierTransferManager::RestoredSlots TierTransferManager::CompleteSnapshotRestore(std::uint32_t op_id, bool publish) {
    auto it = snapshot_restores_.find(op_id);
    if (it == snapshot_restores_.end()) {
        return RestoredSlots{};
    }
    // The L2-tier rows are the request's own prefix pages, copied back whole:
    // publish them as they were published before the retraction.
    if (publish) {
        for (BlockTransfer& transfer : it->second.transfers) {
            if (transfer.destination && !transfer.key.content_hash.empty()) {
                coordinator_.CacheDeviceBlock(transfer.destination, transfer.key, transfer.logical_block_index,
                                              transfer.boundary_kind, it->second.access_epoch);
            }
        }
    }
    // The row the blob was imported into goes back to the request (or, for a
    // request that is gone, to the allocator); the blob slot's last owner
    // may be this ticket.
    RestoredSlots slots{.request_pool_index = std::move(it->second.request_pool_index),
                        .decode_slot = std::move(it->second.decode_slot)};
    snapshot_restores_.erase(it);
    return slots;
}

std::vector<CacheTransfer> TierTransferManager::resolveTransfers(std::span<const BlockTransfer> block_transfers) const {
    std::vector<CacheTransfer> transfers;
    transfers.reserve(block_transfers.size());
    for (const BlockTransfer& block_transfer : block_transfers) {
        _assert(block_transfer.source && block_transfer.destination,
                "cache transfer requires pinned source and destination blocks");
        const GroupAllocator& manager = coordinator_.Allocator(static_cast<std::int32_t>(block_transfer.group_id));
        // Every tier transfer pairs blocks of equal residue: under page-cyclic
        // sharding the rank that owns one end owns the other.
        _assert(manager.BucketOf(block_transfer.source->Location()) ==
                    manager.BucketOf(block_transfer.destination->Location()),
                "cache transfer pairs blocks of different owners");
        transfers.push_back(CacheTransfer{
            .group_id = block_transfer.group_id,
            .source_page = manager.ResolveCacheBlockId(*block_transfer.source),
            .destination_page = manager.ResolveCacheBlockId(*block_transfer.destination),
            .content_hash = block_transfer.key.content_hash.ToString(),
            .page_offset = block_transfer.key.page_offset,
        });
    }
    return transfers;
}

}  // namespace tokenspeed
