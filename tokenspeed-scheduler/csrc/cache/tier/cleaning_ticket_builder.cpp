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

#include "cache/tier/cleaning_ticket_builder.h"

#include <algorithm>
#include <tuple>
#include <utility>
#include <vector>

#include "cache/coordinator/cache_coordinator.h"
#include "cache/coordinator/cleaning_planner.h"
#include "utils.h"

namespace tokenspeed {

CleaningTicketBuilder::CleaningTicketBuilder(CacheCoordinator& coordinator, CleaningGates gates, std::size_t credits,
                                             const std::unordered_set<CacheKey, CacheKeyHash>& in_flight_writes,
                                             const std::unordered_set<std::int32_t>& counted_disk_clean_parents)
    : coordinator_{coordinator},
      gates_{gates},
      credits_{credits},
      in_flight_writes_{in_flight_writes},
      counted_disk_clean_parents_{counted_disk_clean_parents} {
    _assert(credits_ > 0, "CleaningTicketBuilder requires positive write credits");
    const CacheStore& store = coordinator_.Store();
    const BlockPool* host_pool = store.HostPool();
    const BlockPool* disk_pool = store.DiskPool();
    if (host_pool != nullptr && disk_pool != nullptr && !counted_disk_clean_parents_.empty()) {
        // Never evict a Disk entry backing a counted clean-reserve Host parent
        // (or any multi-State sibling whose Host sibling sits in one).
        const bool multi_state = store.NumStateGroups() > 1;
        avoid_clean_parent_ = [this, host_pool, disk_pool, multi_state](std::uint32_t gid,
                                                                        CacheBlockLocation disk_loc) {
            const CacheStore& cur_store = coordinator_.Store();
            const auto vkey = cur_store.Groups()[gid].Index().KeyOf(*disk_pool, disk_loc);
            if (!vkey) return false;
            const auto hentry = cur_store.Groups()[gid].Index().Inspect(*host_pool, *vkey);
            if (hentry && counted_disk_clean_parents_.contains(hentry->location.lcm_block_id)) {
                return true;
            }
            if (multi_state && cur_store.GroupIsState(gid)) {
                for (std::size_t sg = 0; sg < cur_store.Groups().size(); ++sg) {
                    if (sg == gid || !cur_store.GroupIsState(sg)) continue;
                    const CacheKey skey{
                        .group_id = cur_store.Groups()[sg].Id(), .content_hash = vkey->content_hash, .page_offset = 0};
                    const auto sibling = cur_store.Groups()[sg].Index().Inspect(*host_pool, skey);
                    if (sibling && counted_disk_clean_parents_.contains(sibling->location.lcm_block_id)) {
                        return true;
                    }
                }
            }
            return false;
        };
    }
}

// Incremental per-branch placement: pin only this branch's new Disk deps,
// allocate Disk blocks in prefix order so row-0 failures evict zero Disk
// entries, and trim deps after any mid-branch truncation.
CleaningTicketBuilder::PlaceOutcome CleaningTicketBuilder::tryPlaceBranch(const PlannedCleaningBranch& branch) {
    _assert(ticket_.keys.size() < credits_, "tryPlaceBranch requires remaining write credits");

    CacheStore& store = coordinator_.Store();
    const BlockPool& host_pool = *store.HostPool();

    std::vector<PlannedCleaningBranch::Row> new_rows;
    std::vector<PlannedCleaningBranch::Row> shared_deps;
    std::unordered_set<CacheKey, CacheKeyHash> local_seen;
    std::int32_t max_boundary = 0;
    bool has_state_row = false;
    bool credit_truncated = false;
    const std::size_t remaining = credits_ - ticket_.keys.size();

    for (std::size_t i = 0; i < branch.rows.size(); ++i) {
        const auto& [boundary_tokens, key] = branch.rows[i];
        if (i > 0) {
            const auto& prev = branch.rows[i - 1];
            _assert((std::tuple{prev.boundary_tokens, store.GroupIsState(prev.key.group_id), prev.key.group_id,
                                prev.key.page_offset} <=
                     std::tuple{boundary_tokens, store.GroupIsState(key.group_id), key.group_id, key.page_offset}),
                    "PlannedCleaningBranch::rows must be ordered by (boundary_tokens, is_state, group_id, "
                    "page_offset)");
        }
        if (chosen_.contains(key)) {
            shared_deps.push_back(PlannedCleaningBranch::Row{.boundary_tokens = boundary_tokens, .key = key});
            continue;
        }
        if (!IsDirtyHostKey(store, key, in_flight_writes_) || !local_seen.insert(key).second) continue;
        if (new_rows.size() >= remaining) {
            credit_truncated = true;
            break;
        }
        new_rows.push_back(PlannedCleaningBranch::Row{.boundary_tokens = boundary_tokens, .key = key});
        max_boundary = std::max(max_boundary, boundary_tokens);
        if (store.GroupIsState(key.group_id)) has_state_row = true;
    }
    if (new_rows.empty()) return PlaceOutcome::kNoNewRows;

    const bool repair_branch =
        branch.is_repair || (branch.tip_hash.has_value() && branch.tip_boundary_tokens >= max_boundary &&
                             std::ranges::any_of(branch.disk_deps, [&](const auto& dep) {
                                 return dep.key.content_hash == *branch.tip_hash;
                             }));
    const bool repair_state =
        branch.tip_has_existing_state ||
        (branch.tip_hash.has_value() && branch.tip_boundary_tokens >= max_boundary &&
         std::ranges::any_of(branch.disk_deps, [&](const auto& dep) {
             return dep.key.content_hash == *branch.tip_hash && store.GroupIsState(dep.key.group_id);
         }));
    const std::int32_t pre_dep_max_boundary = repair_branch && branch.tip_hash.has_value()
                                                  ? std::max(max_boundary, branch.tip_boundary_tokens)
                                                  : max_boundary;
    const bool pre_dep_need_state = has_state_row || repair_state;

    std::vector<PlannedCleaningBranch::Row> required_published;
    std::vector<PlannedCleaningBranch::Row> new_disk_dep_specs;
    std::vector<CacheBlockRef> new_disk_pins;
    std::unordered_set<CacheKey, CacheKeyHash> seen_pub_deps;
    for (const auto& [dep_boundary, dep_key] : shared_deps) {
        if (dep_boundary > pre_dep_max_boundary) continue;
        if (!pre_dep_need_state && store.GroupIsState(dep_key.group_id)) continue;
        if (seen_pub_deps.insert(dep_key).second) {
            required_published.push_back(PlannedCleaningBranch::Row{.boundary_tokens = dep_boundary, .key = dep_key});
        }
    }
    for (const auto& [dep_boundary, dep_key] : branch.disk_deps) {
        if (dep_boundary > pre_dep_max_boundary) continue;
        if (!pre_dep_need_state && store.GroupIsState(dep_key.group_id)) continue;
        if (!seen_pub_deps.insert(dep_key).second) continue;
        if (chosen_.contains(dep_key)) {
            required_published.push_back(PlannedCleaningBranch::Row{.boundary_tokens = dep_boundary, .key = dep_key});
            continue;
        }
        if (!pinned_disk_deps_.contains(dep_key)) {
            CacheBlockRef pin = coordinator_.Disk().AcquireDiskCachedBlock(dep_key);
            if (!pin) {
                // An earlier branch placed in this ticket evicted this prerequisite
                // from Disk; reject this branch rather than packing a broken route.
                return PlaceOutcome::kFailed;
            }
            new_disk_dep_specs.push_back(PlannedCleaningBranch::Row{.boundary_tokens = dep_boundary, .key = dep_key});
            new_disk_pins.push_back(std::move(pin));
        } else if (!coordinator_.Disk().ContainsDiskCachedBlock(dep_key)) {
            return PlaceOutcome::kFailed;
        }
        required_published.push_back(PlannedCleaningBranch::Row{.boundary_tokens = dep_boundary, .key = dep_key});
    }

    std::vector<PlannedCleaningBranch::Row> required_device;
    std::unordered_set<CacheKey, CacheKeyHash> seen_dev_deps;
    for (const auto& [dep_boundary, dep_key] : branch.device_deps) {
        if (dep_boundary > pre_dep_max_boundary) continue;
        if (!pre_dep_need_state && store.GroupIsState(dep_key.group_id)) continue;
        if (seen_dev_deps.insert(dep_key).second) {
            required_device.push_back(PlannedCleaningBranch::Row{.boundary_tokens = dep_boundary, .key = dep_key});
        }
    }

    std::vector<std::uint32_t> groups;
    std::vector<std::int32_t> buckets;
    std::vector<PrefixCacheIndex::CleaningSource> sources;
    std::vector<PrefixCacheIndex::CachedBlockMetadata> metadata;
    groups.reserve(new_rows.size());
    buckets.reserve(new_rows.size());
    sources.reserve(new_rows.size());
    metadata.reserve(new_rows.size());
    for (const auto& row : new_rows) {
        const CacheKey& key = row.key;
        auto source = store.Groups()[key.group_id].Index().AcquireCleaningSource(host_pool, key);
        FatalCheck(static_cast<bool>(source), "a dirty Host entry has a block");
        const auto group = static_cast<std::int32_t>(key.group_id);
        groups.push_back(key.group_id);
        buckets.push_back(coordinator_.Allocator(group).BucketOf(source.Block()->Location()));
        metadata.push_back(*store.Groups()[key.group_id].Index().MetadataFor(host_pool, source.Block()->Location()));
        sources.push_back(std::move(source));
    }

    DiskCache::VictimAvoidPredicate avoid_victim = avoid_clean_parent_;
    if (store.UsesSlru() && store.HostPool() != nullptr && store.DiskPool() != nullptr && !metadata.empty()) {
        PrefixCacheIndex::EvictionRank max_branch_rank{
            .slru_tier = metadata[0].eviction.slru_tier,
            .epoch = metadata[0].eviction.last_access_epoch,
        };
        for (std::size_t i = 1; i < metadata.size(); ++i) {
            const PrefixCacheIndex::EvictionRank r{
                .slru_tier = metadata[i].eviction.slru_tier,
                .epoch = metadata[i].eviction.last_access_epoch,
            };
            if (r > max_branch_rank) {
                max_branch_rank = r;
            }
        }
        const BlockPool* host_pool_ptr = store.HostPool();
        const BlockPool* disk_pool_ptr = store.DiskPool();
        const bool multi_state = store.NumStateGroups() > 1;
        avoid_victim = [this, host_pool_ptr, disk_pool_ptr, max_branch_rank, multi_state](std::uint32_t gid,
                                                                                          CacheBlockLocation disk_loc) {
            if (avoid_clean_parent_ && avoid_clean_parent_(gid, disk_loc)) {
                return true;
            }
            const CacheStore& cur_store = coordinator_.Store();
            const auto vkey = cur_store.Groups()[gid].Index().KeyOf(*disk_pool_ptr, disk_loc);
            if (!vkey) {
                return false;
            }
            // Disk evicts by plain LRU epoch while Host SLRU cleans by
            // (slru_tier, epoch): never evict a Host-resident Disk copy whose
            // Host SLRU rank is at least as urgent as this branch, or cleaning
            // can ping-pong indefinitely between Disk-LRU and Host-SLRU.
            const auto host_rank_at_most_branch = [&](std::size_t g, const CacheKey& key) -> bool {
                const auto hentry = cur_store.Groups()[g].Index().Inspect(*host_pool_ptr, key);
                if (!hentry) {
                    return false;
                }
                const PrefixCacheIndex::EvictionRank vrank{
                    .slru_tier = hentry->metadata.eviction.slru_tier,
                    .epoch = hentry->metadata.eviction.last_access_epoch,
                };
                return vrank <= max_branch_rank;
            };
            if (host_rank_at_most_branch(gid, *vkey)) {
                return true;
            }
            // EvictDiskCachedBlock co-evicts every unpinned Disk State sibling
            // of the same checkpoint: apply the same urgency decision to the
            // entire checkpoint, matching `avoid_clean_parent_`.
            if (cur_store.GroupIsState(gid) && (multi_state || cur_store.BlocksPerBoundary(gid) > 1)) {
                bool avoid_checkpoint = false;
                cur_store.ForEachBoundaryKey(*vkey, /*tail_tokens=*/0, [&](std::size_t sg, const CacheKey& skey) {
                    if (avoid_checkpoint || !cur_store.GroupIsState(sg)) {
                        return;
                    }
                    if (sg == gid && skey.page_offset == vkey->page_offset) {
                        return;
                    }
                    const auto dsib = cur_store.Groups()[sg].Index().Inspect(*disk_pool_ptr, skey);
                    if (dsib && !dsib->pinned && host_rank_at_most_branch(sg, skey)) {
                        avoid_checkpoint = true;
                    }
                });
                if (avoid_checkpoint) {
                    return true;
                }
            }
            return false;
        };
    }

    DiskCache::DiskAllocationBatch allocation =
        coordinator_.Disk().AcquireDiskBlocksPrefix(groups, buckets, avoid_victim);
    std::size_t kept = 0;
    while (kept < new_rows.size() && allocation.blocks[kept]) {
        ++kept;
    }
    if (kept == 0) {
        return allocation.declined_eviction ? PlaceOutcome::kDeclinedByReserve : PlaceOutcome::kFailed;
    }
    for (std::size_t r = kept; r < new_rows.size(); ++r) {
        skipped_keys_.insert(new_rows[r].key);
    }

    const std::size_t first_row = ticket_.keys.size();
    std::int32_t max_kept_boundary = 0;
    bool has_kept_state = false;
    bool kept_reaches_tip = false;
    for (std::size_t r = 0; r < kept; ++r) {
        const auto& [boundary_tokens, key] = new_rows[r];
        chosen_.insert(key);
        if (branch.tip_hash.has_value() && key.content_hash == *branch.tip_hash) {
            kept_reaches_tip = true;
        }
        ticket_.keys.push_back(key);
        ticket_.cleaning_sources.push_back(std::move(sources[r]));
        ticket_.disk_blocks.push_back(std::move(allocation.blocks[r]));
        ticket_.metadata.push_back(metadata[r]);
        max_kept_boundary = std::max(max_kept_boundary, boundary_tokens);
        if (store.GroupIsState(key.group_id)) has_kept_state = true;
    }
    const std::size_t past_end_row = ticket_.keys.size();

    const std::int32_t post_dep_max_boundary = repair_branch && branch.tip_hash.has_value()
                                                   ? std::max(max_kept_boundary, branch.tip_boundary_tokens)
                                                   : max_kept_boundary;
    const bool post_dep_need_state = has_kept_state || repair_state;
    CleaningTicket::Branch tb{.first_row = first_row, .past_end_row = past_end_row};
    if (branch.tip_hash.has_value() && branch.tip_tail_tokens > 0 &&
        (kept_reaches_tip || repair_branch || max_kept_boundary < gates_.min_clean_tokens ||
         gates_.require_reuse_for_cleaning)) {
        tb.required_tail_hash = *branch.tip_hash;
    }
    for (const auto& [dep_boundary, dep_key] : required_published) {
        if (dep_boundary <= post_dep_max_boundary && (post_dep_need_state || !store.GroupIsState(dep_key.group_id))) {
            tb.required_published_deps.push_back(dep_key);
        }
    }
    for (const auto& [dep_boundary, dep_key] : required_device) {
        if (dep_boundary <= post_dep_max_boundary && (post_dep_need_state || !store.GroupIsState(dep_key.group_id))) {
            tb.required_device_deps.push_back(dep_key);
        }
    }
    for (std::size_t d = 0; d < new_disk_dep_specs.size(); ++d) {
        const auto& [dep_boundary, dep_key] = new_disk_dep_specs[d];
        if (dep_boundary <= post_dep_max_boundary && (post_dep_need_state || !store.GroupIsState(dep_key.group_id))) {
            pinned_disk_deps_.insert(dep_key);
            tb.disk_dependencies.push_back(std::move(new_disk_pins[d]));
        }
    }
    ticket_.branches.push_back(std::move(tb));
    const bool partial = kept < new_rows.size() || credit_truncated || ticket_.keys.size() >= credits_;
    return partial ? PlaceOutcome::kPlacedPartial : PlaceOutcome::kPlacedFull;
}

CleaningFeedStatus CleaningTicketBuilder::FeedBranch(const PlannedCleaningBranch& branch) {
    _assert(!finished_, "CleaningTicketBuilder::FeedBranch called after Finish");
    if (ticket_.keys.size() >= credits_) {
        return {.keep_scanning = false, .placed = false};
    }
    const bool has_placed = !ticket_.keys.empty();
    switch (tryPlaceBranch(branch)) {
        case PlaceOutcome::kNoNewRows:
            return {.keep_scanning = true, .placed = false};
        case PlaceOutcome::kDeclinedByReserve:
            if (has_placed) {
                return {.keep_scanning = false, .placed = false};
            }
            ++reserve_declines_;
            return {.keep_scanning = reserve_declines_ < kMaxReserveDeclines, .placed = false};
        case PlaceOutcome::kPlacedFull:
            return {.keep_scanning = ticket_.keys.size() < credits_, .placed = true};
        case PlaceOutcome::kPlacedPartial:
            return {.keep_scanning = false, .placed = true};
        case PlaceOutcome::kFailed:
            for (const auto& row : branch.rows) {
                if (!chosen_.contains(row.key) && IsDirtyHostKey(coordinator_.Store(), row.key, in_flight_writes_)) {
                    skipped_keys_.insert(row.key);
                }
            }
            if (has_placed) {
                return {.keep_scanning = false, .placed = false};
            }
            ++failed_attempts_;
            return {.keep_scanning = failed_attempts_ < kMaxPlacementAttempts, .placed = false};
    }
    return {.keep_scanning = false, .placed = false};
}

CleaningTicketBuilder::Result CleaningTicketBuilder::Finish() {
    _assert(!finished_, "CleaningTicketBuilder::Finish called more than once");
    finished_ = true;
    for (const CacheKey& key : chosen_) {
        skipped_keys_.erase(key);
    }
    const std::uint64_t dropped = std::min(skipped_keys_.size(), credits_);
    skipped_keys_.clear();
    chosen_.clear();
    pinned_disk_deps_.clear();
    if (ticket_.keys.empty()) {
        return Result{.ticket = std::nullopt, .dropped_cleanings = dropped};
    }
    return Result{.ticket = std::move(ticket_), .dropped_cleanings = dropped};
}

}  // namespace tokenspeed
