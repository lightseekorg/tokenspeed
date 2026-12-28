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

#include "cache/coordinator/disk_cache.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <unordered_map>
#include <vector>

#include "cache/coordinator/gds_disk_eviction.h"
#include "cache/coordinator/tier_eviction_planner.h"
#include "utils.h"

namespace tokenspeed {

DiskCache::DiskCache(CacheStore& store, CacheEvictor& evictor, AdmissionHistory& history, const PrefixProber& prober)
    : store_{store}, evictor_{evictor}, history_{history}, prober_{prober} {
    if (store_.UsesGds()) {
        ConfigureEviction();
    }
}

DiskCache::~DiskCache() {
    store_.Boundaries().SetDiskGdsObserver({});
}

void DiskCache::ConfigureEviction() {
    store_.Boundaries().SetDiskGdsObserver({});
    gds_eviction_.reset();
    if (!store_.UsesGds() || store_.DiskPool() == nullptr) {
        return;
    }
    gds_eviction_ = std::make_unique<GdsDiskEvictionIndex>(store_);
    store_.Boundaries().SetDiskGdsObserver([this](const BoundaryTree::Node& node, bool state_removed) {
        if (state_removed) {
            gds_eviction_->OnDiskStateRemoved(node.hash);
        } else {
            gds_eviction_->ObserveDiskCheckpoint(node);
        }
    });
    if (store_.NumStateGroups() == 0) {
        return;
    }
    std::vector<const BoundaryTree::Node*> stack;
    for (const BoundaryTree::Node* root = store_.Boundaries().FirstRoot(); root != nullptr; root = root->next_sibling) {
        stack.push_back(root);
    }
    while (!stack.empty()) {
        const BoundaryTree::Node* node = stack.back();
        stack.pop_back();
        if (node->StateEntries(BoundaryTree::kDisk) > 0) {
            gds_eviction_->ObserveDiskCheckpoint(*node);
        }
        for (const BoundaryTree::Node* child = node->first_child; child != nullptr; child = child->next_sibling) {
            stack.push_back(child);
        }
    }
}

std::size_t DiskCache::GdsTrackedLeaves() const noexcept {
    return gds_eviction_ ? gds_eviction_->TrackedLeaves() : 0;
}

std::size_t DiskCache::GdsHeapSize() const noexcept {
    return gds_eviction_ ? gds_eviction_->HeapSize() : 0;
}

DiskCache::DiskAllocationBatch DiskCache::AcquireDiskBlocks(std::span<const std::uint32_t> group_ids,
                                                            std::span<const std::int32_t> buckets) {
    _assert(store_.DiskPool() != nullptr, "AcquireDiskBlocks requires a Disk pool");
    _assert(group_ids.size() == buckets.size(), "Disk allocation needs one bucket per requested block");
    BlockPool& pool = *store_.DiskPool();
    DiskAllocationBatch batch;
    batch.blocks.resize(group_ids.size());
    const auto acquire_in_bucket = [&](std::uint32_t group_id, std::int32_t bucket) {
        const std::array<std::int32_t, 1> one{bucket};
        std::vector<CacheBlockRef> refs = pool.AcquireBlocksInBuckets(group_id, one);
        return refs.empty() ? CacheBlockRef{} : std::move(refs.front());
    };
    std::vector<std::size_t> unresolved;
    for (std::size_t row = 0; row < group_ids.size(); ++row) {
        _assert(group_ids[row] < store_.Groups().size(), "Disk block group id out of range");
        _assert(buckets[row] >= 0 && buckets[row] < store_.Groups()[group_ids[row]].Allocator().ShardCount(),
                "Disk block bucket is outside the group's shard count");
        batch.blocks[row] = acquire_in_bucket(group_ids[row], buckets[row]);
        if (!batch.blocks[row]) unresolved.push_back(row);
    }
    if (!unresolved.empty()) {
        std::vector<TierEvictionPlanner::VictimSet> victims;
        std::vector<std::size_t> accepted;
        {
            TierEvictionPlanner planner{store_, history_, pool, CacheTier::kDisk};
            std::vector<BlockPlacementDemand> block_demands = EmptyBlockDemands(store_);
            for (const std::size_t row : unresolved) {
                auto& bucket_blocks = block_demands[group_ids[row]].blocks_by_bucket[buckets[row]];
                ++bucket_blocks;
                if (planner.Fit(block_demands)) {
                    accepted.push_back(row);
                } else {
                    --bucket_blocks;
                }
            }
            planner.Minimize(block_demands);
            victims = planner.TakeVictims();
        }
        for (const auto& set : victims) {
            for (const auto& [group_id, location] : set.members) {
                if (store_.Groups()[group_id].Index().Contains(pool, location)) {
                    FatalCheck(evictor_.EvictDiskCachedBlock(group_id, location, &CacheEvictor::DiskEvictionStats::lru),
                               "a planned Disk victim became pinned");
                }
            }
        }
        for (const std::size_t row : accepted) {
            batch.blocks[row] = acquire_in_bucket(group_ids[row], buckets[row]);
            FatalCheck(static_cast<bool>(batch.blocks[row]), "planned Disk placement failed");
        }
    }
    batch.allocated = static_cast<std::size_t>(
        std::ranges::count_if(batch.blocks, [](const CacheBlockRef& block) { return static_cast<bool>(block); }));
    return batch;
}

DiskCache::DiskAllocationBatch DiskCache::AcquireDiskBlocksPrefix(std::span<const std::uint32_t> group_ids,
                                                                  std::span<const std::int32_t> buckets,
                                                                  const VictimAvoidPredicate& avoid_victim) {
    _assert(store_.DiskPool() != nullptr, "AcquireDiskBlocksPrefix requires a Disk pool");
    _assert(group_ids.size() == buckets.size(), "Disk allocation needs one bucket per requested block");
    BlockPool& pool = *store_.DiskPool();
    DiskAllocationBatch batch;
    batch.blocks.resize(group_ids.size());
    const auto acquire_in_bucket = [&](std::uint32_t group_id, std::int32_t bucket) {
        const std::array<std::int32_t, 1> one{bucket};
        std::vector<CacheBlockRef> refs = pool.AcquireBlocksInBuckets(group_id, one);
        return refs.empty() ? CacheBlockRef{} : std::move(refs.front());
    };
    // Greedily take free capacity strictly in prefix order so no later row
    // consumes free blocks or triggers Disk evictions past an earlier miss.
    std::size_t first_miss = group_ids.size();
    for (std::size_t row = 0; row < group_ids.size(); ++row) {
        _assert(group_ids[row] < store_.Groups().size(), "Disk block group id out of range");
        _assert(buckets[row] >= 0 && buckets[row] < store_.Groups()[group_ids[row]].Allocator().ShardCount(),
                "Disk block bucket is outside the group's shard count");
        batch.blocks[row] = acquire_in_bucket(group_ids[row], buckets[row]);
        if (!batch.blocks[row]) {
            first_miss = row;
            break;
        }
    }
    if (first_miss < group_ids.size()) {
        std::vector<TierEvictionPlanner::VictimSet> victims;
        std::vector<std::size_t> accepted;
        bool skipped_any = false;
        const bool use_gds_disk =
            store_.UsesGds() && store_.NumStateGroups() > 0 && store_.EvictionConfig().prefill_cost.has_value();
        if (use_gds_disk) {
            _assert(gds_eviction_ != nullptr, "GDS Disk eviction requires an initialized Disk GDS eviction index");
            std::vector<GdsDiskEvictionIndex::VictimMember> gds_victims;
            gds_eviction_->PlanPrefix(pool, group_ids, buckets, first_miss, avoid_victim, gds_victims, accepted,
                                      skipped_any);
            if (!gds_victims.empty()) {
                TierEvictionPlanner::VictimSet set;
                set.members.reserve(gds_victims.size());
                for (const auto& vm : gds_victims) {
                    set.members.push_back({vm.group_id, vm.location});
                }
                victims.push_back(std::move(set));
            }
        }
        // Under LRU / non-State models, use block-level TierEvictionPlanner directly.
        // Under GDS, only allow a guarded leaf-only fallback when GDS stages (orphans ->
        // kDiskMemBacked -> kDiskUnbacked) produced no victims and were not declined by
        // clean-reserve avoidance (e.g., Disk 100% full of partial cleaning KV writes with no
        // complete Disk State yet), and strictly forbid evicting any shared ancestor
        // (>1 distinct checkpoint in its subtree).
        if (!use_gds_disk || (accepted.empty() && !skipped_any)) {
            TierEvictionPlanner planner{store_, history_, pool, CacheTier::kDisk};
            std::vector<BlockPlacementDemand> block_demands = EmptyBlockDemands(store_);
            std::unordered_map<const BoundaryTree::Node*, bool> multi_ckpt_memo;
            const auto has_multiple_any_ckpts = [&](const BoundaryTree::Node* start) -> bool {
                std::vector<const BoundaryTree::Node*> path;
                const BoundaryTree::Node* cur = start;
                bool result = false;
                while (cur != nullptr) {
                    if (const auto it = multi_ckpt_memo.find(cur); it != multi_ckpt_memo.end()) {
                        result = it->second;
                        break;
                    }
                    const std::int32_t ch = cur->ChildrenWithAnyCkpt();
                    if (cur->HasAnyCheckpoint()) {
                        result = (ch > 0);
                        break;
                    }
                    if (ch != 1) {
                        result = (ch >= 2);
                        break;
                    }
                    // Only blind spot of pure {0, 1} OR reachability: non-checkpoint node with
                    // one active child branch. Follow the unique active child and memoize.
                    path.push_back(cur);
                    const BoundaryTree::Node* next = nullptr;
                    for (const BoundaryTree::Node* c = cur->first_child; c != nullptr; c = c->next_sibling) {
                        if (c->HasAnyCkptInSubtree()) {
                            next = c;
                            break;
                        }
                    }
                    cur = next;
                }
                for (const BoundaryTree::Node* n : path) {
                    multi_ckpt_memo.emplace(n, result);
                }
                if (cur != nullptr) {
                    multi_ckpt_memo.emplace(cur, result);
                }
                return result;
            };
            TierEvictionPlanner::VictimSkipPredicate wrapped;
            if (avoid_victim || use_gds_disk) {
                wrapped = [&](std::uint32_t gid, CacheBlockLocation loc) {
                    if (avoid_victim && avoid_victim(gid, loc)) {
                        skipped_any = true;
                        return true;
                    }
                    if (use_gds_disk) {
                        const auto key_opt = store_.Groups()[gid].Index().KeyOf(pool, loc);
                        if (key_opt) {
                            const auto* node = store_.Boundaries().Find(key_opt->content_hash);
                            if (node != nullptr && has_multiple_any_ckpts(node)) {
                                return true;
                            }
                        }
                    }
                    return false;
                };
            }
            for (std::size_t row = first_miss; row < group_ids.size(); ++row) {
                _assert(group_ids[row] < store_.Groups().size(), "Disk block group id out of range");
                _assert(buckets[row] >= 0 && buckets[row] < store_.Groups()[group_ids[row]].Allocator().ShardCount(),
                        "Disk block bucket is outside the group's shard count");
                auto& bucket_blocks = block_demands[group_ids[row]].blocks_by_bucket[buckets[row]];
                ++bucket_blocks;
                if (planner.Fit(block_demands, wrapped)) {
                    accepted.push_back(row);
                } else {
                    --bucket_blocks;
                    break;
                }
            }
            if (!accepted.empty()) {
                planner.Minimize(block_demands);
                victims = planner.TakeVictims();
            }
        }
        if (accepted.empty() && first_miss == 0 && skipped_any) {
            batch.declined_eviction = true;
        }
        for (const auto& set : victims) {
            for (const auto& [group_id, location] : set.members) {
                if (store_.Groups()[group_id].Index().Contains(pool, location)) {
                    FatalCheck(evictor_.EvictDiskCachedBlock(group_id, location, &CacheEvictor::DiskEvictionStats::lru),
                               "a planned Disk victim became pinned");
                }
            }
        }
        for (const std::size_t row : accepted) {
            batch.blocks[row] = acquire_in_bucket(group_ids[row], buckets[row]);
            FatalCheck(static_cast<bool>(batch.blocks[row]), "planned Disk placement failed");
        }
    }
    batch.allocated = static_cast<std::size_t>(
        std::ranges::count_if(batch.blocks, [](const CacheBlockRef& block) { return static_cast<bool>(block); }));
    return batch;
}

void DiskCache::CacheDiskBlock(CacheBlockRef& block_ref, const CacheKey& key,
                               const PrefixCacheIndex::CachedBlockMetadata& metadata) {
    _assert(store_.DiskPool() != nullptr, "CacheDiskBlock requires a Disk pool");
    _assert(key.group_id < store_.Groups().size(), "CacheDiskBlock group id out of range");
    PrefixCacheIndex& index = store_.Groups()[key.group_id].Index();
    index.Register(*store_.DiskPool(), block_ref, key, metadata.eviction.last_access_epoch,
                   metadata.eviction.logical_block_index, metadata.eviction.boundary_kind, /*newly_cached=*/nullptr,
                   metadata.session);
    if (store_.GroupIsState(key.group_id)) {
        BoundaryTree::Node* node = store_.Boundaries().Find(key.content_hash);
        _assert(node != nullptr, "an indexed checkpoint has a tree node");
        node->latest_state_access_epoch =
            std::max({node->latest_state_access_epoch, metadata.eviction.last_access_epoch, metadata.max_access_epoch});
        if (store_.UsesGds()) {
            _assert(gds_eviction_ != nullptr, "GDS Disk eviction requires an initialized Disk GDS eviction index");
            gds_eviction_->ObserveDiskCheckpoint(*node);
        }
    }
}

bool DiskCache::ContainsDiskCachedBlock(const CacheKey& key) const {
    if (store_.DiskPool() == nullptr) {
        return false;
    }
    _assert(key.group_id < store_.Groups().size(), "Disk cache key group id out of range");
    return store_.Groups()[key.group_id].Index().Contains(*store_.DiskPool(), key);
}

CacheBlockRef DiskCache::AcquireDiskCachedBlock(const CacheKey& key) const {
    if (store_.DiskPool() == nullptr) {
        return {};
    }
    _assert(key.group_id < store_.Groups().size(), "Disk cache key group id out of range");
    return store_.Groups()[key.group_id].Index().Find(*store_.DiskPool(), key);
}

void DiskCache::InvalidateAll() {
    if (gds_eviction_ != nullptr) {
        gds_eviction_->Clear();
    }
    evictor_.InvalidateDiskEntries();
}

bool DiskCache::DropUnreadableEntry(const CacheKey& key) {
    if (store_.DiskPool() == nullptr) {
        return false;
    }
    const bool dropped = evictor_.InvalidateDiskEntry(key);
    if (dropped && store_.UsesGds() && store_.GroupIsState(key.group_id)) {
        _assert(gds_eviction_ != nullptr, "GDS Disk eviction requires an initialized Disk GDS eviction index");
        if (const auto rp = store_.Checkpoints().FindRecoveryPoint(key.content_hash); rp && rp->parent) {
            if (const auto* pnode = store_.Boundaries().Find(*rp->parent)) {
                gds_eviction_->ObserveDiskCheckpoint(*pnode);
            }
        }
    }
    return dropped;
}

bool DiskCache::DropUnreadableEntry(const CacheKey& key, const CacheBlockRef& source) {
    // Another read may already have invalidated this source, and cleaning
    // may have published a new copy under the same immutable content key.
    if (!source || AcquireDiskCachedBlock(key) != source) return false;
    return DropUnreadableEntry(key);
}

std::int32_t DiskCache::NumDiskCachedBlocks() const {
    if (store_.DiskPool() == nullptr) {
        return 0;
    }
    std::int32_t count = 0;
    for (const CacheGroup& group : store_.Groups()) {
        count += group.Index().NumEntries(*store_.DiskPool());
    }
    return count;
}

std::int32_t DiskCache::NumPinnedDiskCachedBlocks() const {
    if (store_.DiskPool() == nullptr) {
        return 0;
    }
    std::int32_t count = 0;
    for (const CacheGroup& group : store_.Groups()) {
        count += group.Index().NumPinnedEntries(*store_.DiskPool());
    }
    return count;
}

std::vector<CacheKey> DiskCache::PrefixHits(const PromptPrefix& prompt) const {
    std::vector<CacheKey> hits;
    if (store_.DiskPool() == nullptr || NumDiskCachedBlocks() == 0 || prompt.max_tokens <= 0) {
        return hits;
    }
    const BlockPool& pool = *store_.DiskPool();
    const PreparedPrefixKeys keys = prober_.ResolvePreparedPrefixKeys(prompt);
    const auto num_pages = static_cast<std::size_t>(prompt.max_tokens / store_.PrefixGranularity());
    for (const std::size_t i : store_.MatchOrder()) {
        const PrefixCacheIndex& index = store_.Groups()[i].Index();
        const auto end =
            std::min((*keys)[i].size(),
                     num_pages * static_cast<std::size_t>(store_.BlocksPerBoundary(static_cast<std::int32_t>(i))));
        for (std::size_t j = 0; j < end; ++j) {
            if (index.Contains(pool, (*keys)[i][j])) {
                hits.push_back((*keys)[i][j]);
            }
        }
    }
    // Tails inside any page the prompt reaches, as a probe enumerates them.
    prober_.ForEachCandidateBoundary(prompt, /*floor_tokens=*/0, prompt.max_tokens,
                                     [&](std::int32_t, std::int32_t tail_tokens, const ContentHash& hash) {
                                         if (tail_tokens == 0) {
                                             return true;
                                         }
                                         for (const std::size_t i : store_.MatchOrder()) {
                                             for (CacheKey& key : store_.TailKeysForGroup(i, hash, tail_tokens)) {
                                                 if (store_.Groups()[i].Index().Contains(pool, key)) {
                                                     hits.push_back(std::move(key));
                                                 }
                                             }
                                         }
                                         return true;
                                     });
    return hits;
}

}  // namespace tokenspeed
