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

#include "cache/coordinator/cache_evictor.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <memory_resource>
#include <numeric>
#include <optional>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "cache/coordinator/flat_hash_map.h"
#include "cache/coordinator/gds_capacity_units.h"
#include "cache/coordinator/gds_rank_worker.h"
#include "cache/coordinator/gds_tiered.h"
#include "cache/prefix/prefix_mutation.h"
#include "utils.h"

namespace tokenspeed {

namespace {

// Software prefetch for evicting a plan's victims in plan order
// (CacheEvictor::EvictPlanned). Before each victim leaves,
// Advance() issues each stage of PrefixCacheIndex::PrefetchEvictions for the
// victim that many places ahead: the location index slot, with the LCM
// parent record, 2 * kDistance ahead; the entry kDistance ahead; and what
// removing the entry touches beyond it kDistance / 2 ahead, so each stage
// finds the lines it reads already on their way. It keeps positions in the
// plan, never an entry: a victim a cascade took first is skipped by the
// index. A cascade's own victims are not prefetched.
class VictimPrefetch {
public:
    VictimPrefetch(std::span<const VictimSet> victims, const std::vector<CacheGroup>& groups, const BlockPool& pool)
        : groups_{groups},
          pool_{pool},
          slot_{victims, 2 * kDistance},
          entry_{victims, kDistance},
          removal_{victims, kDistance / 2} {}

    // Once before each victim leaves, in plan order. The stages' victims of
    // one group share one call, which finds the group's Device entries once.
    void Advance() noexcept {
        const VictimSet::Member* slot = slot_.Next();
        const VictimSet::Member* entry = entry_.Next();
        const VictimSet::Member* removal = removal_.Next();
        if (slot != nullptr) pool_.PrefetchRelease(slot->location);
        while (const VictimSet::Member* first = slot != nullptr ? slot : entry != nullptr ? entry : removal) {
            const std::uint32_t group_id = first->group_id;
            // A stage's victim when it is of this group, which then leaves the
            // stage.
            const auto take = [group_id](const VictimSet::Member*& member) -> const CacheBlockLocation* {
                if (member == nullptr || member->group_id != group_id) return nullptr;
                return &std::exchange(member, nullptr)->location;
            };
            groups_[group_id].Index().PrefetchEvictions(pool_, take(slot), take(entry), take(removal));
        }
    }

private:
    // In victims. A full-cache benchmark ran equally fast from 2 to 16: a
    // victim or two ahead already covers a memory miss.
    static constexpr std::size_t kDistance = 4;

    // A position in the victims of all sets, in plan order.
    class Cursor {
    public:
        Cursor(std::span<const VictimSet> victims, std::size_t ahead) : victims_{victims} {
            settle();
            for (std::size_t i = 0; i < ahead && set_ < victims_.size(); ++i) step();
        }
        // The victim here, then moves past it; null past the last.
        const VictimSet::Member* Next() noexcept {
            if (set_ >= victims_.size()) return nullptr;
            const VictimSet::Member* member = &victims_[set_].members[member_];
            step();
            return member;
        }

    private:
        void step() noexcept {
            ++member_;
            settle();
        }
        void settle() noexcept {
            while (set_ < victims_.size() && member_ >= victims_[set_].members.size()) {
                ++set_;
                member_ = 0;
            }
        }

        std::span<const VictimSet> victims_;
        std::size_t set_{0};
        std::size_t member_{0};
    };

    const std::vector<CacheGroup>& groups_;
    const BlockPool& pool_;
    Cursor slot_;
    Cursor entry_;
    Cursor removal_;
};

GdsEvictionStats buildGdsStats(const GdsEvictionStats& committed, const CacheStore& store,
                               const std::shared_ptr<const GdsRankSnapshot>& snap) {
    auto stats = committed;
    stats.watermark = store.Checkpoints().Watermark();
    stats.host_watermark = store.Checkpoints().HostWatermark();
    if (snap) {
        stats.ready_units = snap->ready_units;
        stats.device_ready_units = snap->device_ready_units;
        stats.pending_units = snap->pending_units;
        stats.disk_recoverable_units = snap->disk_recoverable_units;
        stats.disk_route_losses = snap->disk_route_losses;
        stats.broken_units = snap->broken_units;
        stats.dependency_points = snap->total_checkpoints;
        // After converging RecoveryIndex onto BoundaryTree, both legacy range/leaf
        // counters report the live BoundaryTree node count.
        stats.dependency_ranges = snap->total_boundary_nodes;
        stats.dependency_leaves = snap->total_boundary_nodes;
    }
    return stats;
}

}  // namespace

CacheEvictor::CacheEvictor(CacheStore& store) : store_{store} {}

CacheEvictor::~CacheEvictor() {
    Shutdown();
}

void CacheEvictor::Shutdown() noexcept {
    store_.Checkpoints().SetPrefixMutationSink(nullptr);
    if (gds_ranker_) {
        gds_ranker_->Shutdown();
        gds_ranker_.reset();
    }
}

void CacheEvictor::ConfigureEviction() {
    Shutdown();
    if (!store_.UsesGds()) return;

    const auto& groups = store_.Groups();
    const auto& geometry = store_.Geometry();
    const auto& config = store_.EvictionConfig();
    const BlockPool* host_pool = store_.HostPool();

    GdsRankConfig cfg;
    cfg.prefix_granularity = store_.PrefixGranularity();
    cfg.num_groups = groups.size();
    cfg.num_state_groups = store_.NumStateGroups();
    cfg.has_host_tier = host_pool != nullptr;
    cfg.has_disk_tier = store_.DiskPool() != nullptr;
    cfg.write_back_evictions = store_.WritesBackEvictions();
    cfg.prefill_cost = *config.prefill_cost;
    cfg.host_cost_divisor = config.host_cost_divisor;
    cfg.disk_cost_divisor = config.disk_cost_divisor;
    cfg.disk_block_costs = config.disk_block_costs;

    const GdsCapacityUnits dev_units{store_.DevicePool(), groups.size()};
    cfg.device_scale = dev_units.Scale();
    std::optional<GdsCapacityUnits> host_units;
    if (host_pool != nullptr) {
        host_units.emplace(*host_pool, groups.size());
        cfg.host_scale = host_units->Scale();
    }

    cfg.group_is_state.reserve(groups.size());
    cfg.group_is_prefix_closed.reserve(groups.size());
    cfg.group_is_sliding.reserve(groups.size());
    cfg.group_is_replayable.reserve(groups.size());
    cfg.group_sliding_window.reserve(groups.size());
    cfg.group_sink_blocks.reserve(groups.size());
    cfg.group_blocks_per_boundary.reserve(groups.size());
    cfg.group_block_granularity.reserve(groups.size());
    cfg.device_group_weights.reserve(groups.size());
    cfg.host_group_weights.reserve(groups.size());
    cfg.host_group_packing.reserve(groups.size());

    for (std::size_t g = 0; g < groups.size(); ++g) {
        const auto& spec = groups[g].Spec();
        cfg.group_is_state.push_back(spec.attn_kind == AttnKind::kState);
        cfg.group_is_prefix_closed.push_back(groups[g].Matcher().IsPrefixClosed());
        cfg.group_is_sliding.push_back(spec.attn_kind == AttnKind::kSlidingWindow);
        cfg.group_is_replayable.push_back(spec.replayable);
        cfg.group_sliding_window.push_back(spec.attn_kind == AttnKind::kSlidingWindow ? spec.sliding_window : 0);
        cfg.group_sink_blocks.push_back(
            spec.attn_kind == AttnKind::kSlidingWindow ? groups[g].Allocator().KeptHeadBlocks() : 0);
        cfg.group_blocks_per_boundary.push_back(store_.BlocksPerBoundary(static_cast<std::int32_t>(g)));
        cfg.group_block_granularity.push_back(spec.attn_kind == AttnKind::kState ? 0 : geometry[g].BlockGranularity());
        cfg.device_group_weights.push_back(dev_units.Weight(static_cast<std::uint32_t>(g)));
        if (host_pool != nullptr) {
            cfg.host_group_weights.push_back(host_units->Weight(static_cast<std::uint32_t>(g)));
            cfg.host_group_packing.push_back(host_pool->Packing(static_cast<std::uint32_t>(g)));
        }
    }

    gds_ranker_ = std::make_unique<GdsRankWorker>(std::move(cfg));
    store_.Checkpoints().SetPrefixMutationSink(gds_ranker_.get());
}

GdsRankWorker* CacheEvictor::GdsRanker() const noexcept {
    return gds_ranker_.get();
}

GdsEvictionStats CacheEvictor::GdsStats() const {
    return buildGdsStats(gds_stats_, store_, gds_ranker_ ? gds_ranker_->CurrentSnapshot() : nullptr);
}

GdsEvictionStats CacheEvictor::LatestGdsStats() const {
    return buildGdsStats(gds_stats_, store_, gds_ranker_ ? gds_ranker_->LatestSnapshot() : nullptr);
}

void CacheEvictor::PlanningRoundGuard::beginRound(GdsRankWorker* worker) noexcept {
    worker->BeginRound();
}

void CacheEvictor::PlanningRoundGuard::endRound(GdsRankWorker* worker, bool flush_on_end) noexcept {
    worker->EndRound(flush_on_end);
}

CacheEvictor::PendingHostStore::PendingHostStore(CacheEvictor& evictor, BoundaryTree::Node& node, const CacheKey& key,
                                                 bool checkpoint, bool reserved)
    : evictor_{&evictor}, reserved_{reserved} {
    const auto [key_it, inserted] = evictor.store_.pending_host_keys_.insert(key);
    if (!inserted) {
        ++evictor.pending_eviction_extra_refs_[key];
    }
    node_ = evictor.store_.Boundaries().HoldPendingStore(node, checkpoint);
    key_ = &*key_it;
    if (reserved && ++evictor.store_.reserved_host_keys_[key] == 1) {
        if (auto* sink = evictor.store_.PrefixMutations()) {
            sink->Emit(PrefixMutationEvent{.kind = PrefixMutationKind::kHostPromise, .flag = true, .key = key});
        }
    }
}

void CacheEvictor::releasePendingKey(const CacheKey& key, bool reserved) noexcept {
    if (reserved) {
        const auto it = store_.reserved_host_keys_.find(key);
        if (--it->second == 0) {
            if (auto* sink = store_.PrefixMutations()) {
                sink->Emit(PrefixMutationEvent{.kind = PrefixMutationKind::kHostPromise, .flag = false, .key = key});
            }
            store_.reserved_host_keys_.erase(it);
        }
    }
    // `key` may be the set's own element: find before erasing.
    const auto extra = pending_eviction_extra_refs_.find(key);
    if (extra == pending_eviction_extra_refs_.end()) {
        store_.pending_host_keys_.erase(store_.pending_host_keys_.find(key));
        ++store_.pending_host_key_settlements_;
    } else if (--extra->second == 0) {
        pending_eviction_extra_refs_.erase(extra);
    }
}

CacheEvictor::PendingHostStore::PendingHostStore(PendingHostStore&& other) noexcept
    : evictor_{std::exchange(other.evictor_, nullptr)},
      node_{std::move(other.node_)},
      key_{std::exchange(other.key_, nullptr)},
      reserved_{other.reserved_} {}

CacheEvictor::PendingHostStore& CacheEvictor::PendingHostStore::operator=(PendingHostStore&& other) noexcept {
    if (this != &other) {
        reset();
        evictor_ = std::exchange(other.evictor_, nullptr);
        node_ = std::move(other.node_);
        key_ = std::exchange(other.key_, nullptr);
        reserved_ = other.reserved_;
    }
    return *this;
}

void CacheEvictor::PendingHostStore::reset() noexcept {
    if (evictor_ != nullptr) {
        evictor_->releasePendingKey(*key_, reserved_);
        evictor_ = nullptr;
        key_ = nullptr;
    }
    node_.reset();
}

std::optional<CacheEvictor::EvictedEntry> CacheEvictor::EvictCachedBlockAlone(
    std::uint32_t group_id, CacheBlockLocation location, DeviceEvictionCounts DeviceEvictionStats::*reason,
    EvictedSegment* write_back_segment) {
    PrefixCacheIndex& index = store_.Groups()[group_id].Index();
    PrefixCacheIndex::EvictableEntry entry = index.FindEvictable(store_.DevicePool(), location);
    if (!entry) {
        return std::nullopt;
    }
    // The entry's own key and tree node: read them only before Evict below.
    const CacheKey& key = entry.key();
    BoundaryTree::Node* const node = entry.boundary_node();
    _assert(node != nullptr, "an indexed entry has a tree node");
    const PrefixCacheIndex::CachedBlockMetadata metadata = entry.metadata();
    const BlockPool* host_pool = store_.HostPool();
    const bool paired_host = host_pool != nullptr && entry.TracksCommonEntries(*host_pool);
    const bool host_copy_at_removal = paired_host && entry.HasCommonCopy(*host_pool);
    // The node still counts this entry among its Device entries.
    const bool device_companions_left = node->Entries(BoundaryTree::kDevice) > 1;
    // A demoted entry never rides an eviction write-back, whatever evicts it
    // -- an admission's or a restore's victim, a request's own released slot
    // or a stranded suffix: it is dropped, counted under what evicted it. A
    // demoted session's entry or a superseded input shares its epoch without
    // being demoted: the rule below takes it.
    const bool demoted = IsDemotedEntry(metadata);
    // Superseded inputs count as request reclaims even under proactive
    // eviction and are never written back. An epoch-zero tail is a candidate
    // of its own before any page above it, so it is never a stranded suffix.
    const bool superseded = !demoted && metadata.eviction.last_access_epoch == CacheStore::kSupersededAccessEpoch &&
                            (reason == &DeviceEvictionStats::admission || reason == &DeviceEvictionStats::watermark ||
                             reason == &DeviceEvictionStats::restore || reason == &DeviceEvictionStats::compaction ||
                             reason == &DeviceEvictionStats::request_reclaim);
    DeviceEvictionCounts& evicted = device_evictions_.*(superseded ? &DeviceEvictionStats::request_reclaim : reason);
    if (demoted && write_back_segment != nullptr) {
        ++demoted_entries_not_written_back_;
        // A request's own released slot the drain would have considered is
        // dropped like a dead one, and counted with them, so the drain's
        // outcomes still add up to the evictions it considered.
        if (reason == &DeviceEvictionStats::request_reclaim) {
            ++device_evictions_.request_reclaim_for_write_back;
        }
    }
    if (write_back_segment != nullptr && !demoted && !superseded) {
        if (reason == &DeviceEvictionStats::request_reclaim) {
            ++device_evictions_.request_reclaim_for_write_back;
        }
        // Judged and recorded while the entry still holds the node, so the
        // checkpoints of a checkpoint boundary are recorded and hold it on the
        // Host before the pages above it are judged: no probe could resume
        // from a tail whose hint the cap dropped, nor, with State groups, from
        // a boundary with no checkpoint boundary at or under it on either tier
        // and none on its way there.
        const bool dead =
            (node->tail_tokens > 0 && !store_.Boundaries().Tails().Contains(key.content_hash)) ||
            (store_.NumStateGroups() > 0 && !node->HasCheckpointBoundaryInSubtree() && node->PendingHostStores() == 0);
        if (dead) {
            ++dead_entries_not_written_back_;
        } else {
            write_back_segment->members.push_back(EvictedBlock{
                .key = key,
                .device_location = location,
                .metadata = metadata,
                .host_block = paired_host ? entry.AcquireCommonCopy(*host_pool) : store_.AcquireHostCachedBlock(key),
                .written_back_before = (node->written_back_group_bits >> key.group_id & 1U) != 0,
                .pending = PendingHostStore{*this, *node, key, store_.GroupIsState(group_id), false}});
            write_back_segment->newest_access_epoch =
                std::max(write_back_segment->newest_access_epoch, metadata.eviction.last_access_epoch);
        }
    }
    CacheKey removed = index.Evict(std::move(entry));
    const bool run_hook = static_cast<bool>(store_.MutationSink());
    if (run_hook) {
        store_.MutationSink()(removed, CacheMutation::kRemoved);
    }
    ++evicted.blocks;
    // A hook can change the Host index, so its result needs a fresh lookup.
    const bool count_cached_host = paired_host && !run_hook;
    if (host_pool != nullptr && (count_cached_host ? host_copy_at_removal : index.Contains(*host_pool, removed))) {
        ++evicted.host_resident;
    }
    return EvictedEntry{.key = std::move(removed), .device_companions_left = device_companions_left};
}

bool CacheEvictor::EvictCachedBlock(std::uint32_t group_id, CacheBlockLocation location,
                                    DeviceEvictionCounts DeviceEvictionStats::*reason,
                                    EvictedSegment* write_back_segment) {
    // Its own entry first: when that was the last holder of the hash's node,
    // the node leaves with its tail hint. Either cascade evicts only Device
    // entries under the hash: with none left, it would find nothing.
    const std::optional<EvictedEntry> evicted = EvictCachedBlockAlone(group_id, location, reason, write_back_segment);
    if (!evicted) {
        return false;
    }
    if (!evicted->device_companions_left) {
        return true;
    }
    const CacheKey& removed = evicted->key;
    if (const std::optional<std::int32_t> tail_tokens =
            store_.Boundaries().Tails().TailTokensOf(removed.content_hash)) {
        EvictTailEntries(removed.content_hash, *tail_tokens, reason, write_back_segment);
    } else if (store_.NumStateGroups() > 0) {
        // A state checkpoint is matched only with the KV below it and with
        // the checkpoints every other State group holds at its hash: a KV
        // block of its page gone, or one of those checkpoints, it is dead
        // weight and leaves too. A checkpoint takes no KV along: the page
        // still serves the boundaries past it.
        store_.ForEachBoundaryKey(removed, /*tail_tokens=*/0, [&](std::size_t i, const CacheKey& key) {
            if (!store_.GroupIsState(i)) {
                return;
            }
            if (const std::optional<CacheBlockLocation> location = store_.LocationOf(store_.DevicePool(), i, key)) {
                EvictCachedBlockAlone(store_.Groups()[i].Id(), *location, reason, write_back_segment);
            }
        });
    }
    return true;
}

std::vector<CacheEvictor::UnevictedVictim> CacheEvictor::EvictPlanned(std::span<const VictimSet> victims,
                                                                      bool write_back, const VictimReasons& reasons) {
    std::vector<UnevictedVictim> unevicted;
    VictimPrefetch prefetch{victims, store_.Groups(), store_.DevicePool()};
    for (const VictimSet& set : victims) {
        EvictedSegment* segment = write_back ? &evicted_segments_.emplace_back() : nullptr;
        if (segment != nullptr) segment->members.reserve(set.members.size());
        for (const auto& [group_id, location, in_stranded_suffix, is_request_reclaim] : set.members) {
            prefetch.Advance();
            DeviceEvictionCounts DeviceEvictionStats::*reason = is_request_reclaim   ? reasons.request_reclaim
                                                                : in_stranded_suffix ? reasons.stranded_suffix
                                                                                     : reasons.victim;
            const bool evicted = set.exact_removal
                                     ? EvictCachedBlockAlone(group_id, location, reason, segment).has_value()
                                     : EvictCachedBlock(group_id, location, reason, segment);
            if (!evicted) {
                unevicted.push_back(UnevictedVictim{.group_id = group_id,
                                                    .location = location,
                                                    .reason = reason,
                                                    .write_back_segment = segment,
                                                    .exact_removal = set.exact_removal});
            }
        }
    }
    return unevicted;
}

std::vector<CacheEvictor::UnevictedVictim> CacheEvictor::EvictPlanned(const PlannedEviction& plan, bool write_back,
                                                                      const VictimReasons& reasons) {
    if (!plan.gds) return EvictPlanned(plan.victims, write_back, reasons);
    const auto& commit = *plan.gds;
    if (commit.tiered) prepareTieredPlan(*commit.tiered);
    for (const auto& hash : commit.fresh_rejections) store_.Checkpoints().RejectFreshProduction(hash);
    auto unevicted = EvictPlanned(plan.victims, write_back && !commit.tiered, reasons);
    if (commit.tiered) {
        store_.Checkpoints().CommitWatermark(commit.tiered->stats.watermark);
        store_.Checkpoints().CommitHostWatermark(commit.tiered->stats.host_watermark);
        gds_stats_.Add(commit.tiered->stats);
        CommitGdsTrace(commit.tiered->trace);
    } else {
        store_.Checkpoints().CommitWatermark(commit.stats.watermark);
        gds_stats_.Add(commit.stats);
        CommitGdsTrace(commit.trace);
    }
    return unevicted;
}

void CacheEvictor::EvictTailEntries(const ContentHash& hash, std::int32_t tail_tokens,
                                    DeviceEvictionCounts DeviceEvictionStats::*reason,
                                    EvictedSegment* write_back_segment) {
    store_.ForEachBoundaryKey(CacheKey{.content_hash = hash}, tail_tokens, [&](std::size_t i, const CacheKey& key) {
        // A companion still pinned by a request table stays indexed; it
        // ages out through the ordinary eviction order.
        if (const std::optional<CacheBlockLocation> location = store_.LocationOf(store_.DevicePool(), i, key)) {
            EvictCachedBlockAlone(store_.Groups()[i].Id(), *location, reason, write_back_segment);
        }
    });
}

std::vector<CacheEvictor::EvictedSegment> CacheEvictor::TakeSegments() {
    std::deque<EvictedSegment> recorded = std::exchange(evicted_segments_, {});
    if (recorded.empty()) {
        return {};
    }
    std::pmr::monotonic_buffer_resource scratch;
    // Union-find over the recording order: merged_into[s] leads to the
    // segment s was merged with.
    std::vector<std::size_t> merged_into(recorded.size());
    std::iota(merged_into.begin(), merged_into.end(), std::size_t{0});
    const auto root_of = [&](std::size_t s) {
        while (merged_into[s] != s) {
            s = merged_into[s] = merged_into[merged_into[s]];
        }
        return s;
    };
    // The segment that carries each tree node's KV page. A deeper checkpoint
    // boundary depends on the KV above it, never on a checkpoint above it.
    FlatHashMap<const BoundaryTree::Node*, std::size_t> segment_with_kv_page{&scratch};
    // The first segment recording each key. A key evicted again after it was
    // published again is copied once, for both records, so their segments are
    // merged.
    FlatHashMap<const CacheKey*, std::size_t> segment_with_key{&scratch};
    std::vector<const BoundaryTree::Node*> segment_top_of(recorded.size(), nullptr);
    for (std::size_t s = 0; s < recorded.size(); ++s) {
        for (const EvictedBlock& member : recorded[s].members) {
            const BoundaryTree::Node* node = &member.pending.node();
            if (!store_.GroupIsState(member.key.group_id)) {
                segment_with_kv_page.TryEmplace(node, s);
            }
            // Pending records for the same key hold the same interned key.
            if (const auto [first, inserted] = segment_with_key.TryEmplace(&member.pending.key(), s); !inserted) {
                if (recorded[*first].reserved == recorded[s].reserved) merged_into[root_of(*first)] = root_of(s);
            }
            if (segment_top_of[s] == nullptr || node->boundary_tokens < segment_top_of[s]->boundary_tokens) {
                segment_top_of[s] = node;
            }
        }
    }
    // A segment depends on another whose KV page lies at or above its
    // shallowest boundary; every boundary it holds is under that one.
    for (std::size_t s = 0; s < recorded.size(); ++s) {
        for (const BoundaryTree::Node* ancestor = segment_top_of[s]; ancestor != nullptr; ancestor = ancestor->parent) {
            if (const auto* first = segment_with_kv_page.Find(ancestor)) {
                if (recorded[*first].reserved == recorded[s].reserved) merged_into[root_of(*first)] = root_of(s);
            }
        }
    }
    // Members concatenated in recording order: a segment another one hangs
    // under was recorded after it (its climb took a page the earlier segment's
    // checkpoint boundary still depended on), so deeper checkpoint boundaries
    // still come first.
    std::vector<EvictedSegment> segments;
    std::vector<std::size_t> output_index_of_root(recorded.size(), recorded.size());
    for (std::size_t s = 0; s < recorded.size(); ++s) {
        std::size_t& output_index = output_index_of_root[root_of(s)];
        if (output_index == recorded.size()) {
            output_index = segments.size();
            segments.emplace_back();
        }
        EvictedSegment& segment = segments[output_index];
        segment.reserved = recorded[s].reserved;
        segment.newest_access_epoch = std::max(segment.newest_access_epoch, recorded[s].newest_access_epoch);
        if (segment.members.empty()) {
            segment.members = std::move(recorded[s].members);
        } else {
            segment.members.insert(segment.members.end(), std::make_move_iterator(recorded[s].members.begin()),
                                   std::make_move_iterator(recorded[s].members.end()));
        }
    }
    return segments;
}

std::optional<CacheKey> CacheEvictor::evictHostEntry(std::uint32_t group_id, CacheBlockLocation location,
                                                     HostEvictionCounts HostEvictionStats::*reason) {
    if (store_.UsesSlru()) [[unlikely]] {
        if (store_.HasPrefixClosedGroups() && !store_.HostPrefixAllowsEvict(group_id, location)) {
            return std::nullopt;
        }
    }
    auto& index = store_.Groups()[group_id].Index();
    auto entry = index.FindEvictable(*store_.HostPool(), location);
    if (!entry) return std::nullopt;
    const bool paired = !store_.MutationSink() && entry.TracksCommonEntries(store_.DevicePool());
    const bool on_device = paired && entry.HasCommonCopy(store_.DevicePool());
    CacheKey removed = index.Evict(std::move(entry));
#ifndef NDEBUG
    if (store_.UsesSlru() && store_.HasPrefixClosedGroups()) {
        if (const BoundaryTree::Node* after = store_.Boundaries().Find(removed.content_hash); after != nullptr) {
            if (after->children_on_host > 0) {
                _assert(after->OnHost() || after->PendingHostStores() > 0 ||
                            (store_.WritesBackEvictions() && store_.DevicePrefixCovers(*after)),
                        "Host SLRU eviction orphaned a Host child");
            }
            if (store_.Groups()[group_id].Matcher().IsPrefixClosed() && after->OnHost() &&
                after->ClosedEntries(BoundaryTree::kHost) < store_.NumClosedBoundaryKeys(after->tail_tokens)) {
                _assert(after->Entries(BoundaryTree::kHost) == after->ClosedEntries(BoundaryTree::kHost) ||
                            (store_.WritesBackEvictions() && store_.DevicePrefixCovers(*after)),
                        "Host SLRU eviction left non-closed Host entries without complete closed coverage");
            }
        }
    }
#endif
    auto& stats = host_evictions_.*reason;
    ++stats.blocks;
    if (paired ? on_device : index.Contains(store_.DevicePool(), removed)) ++stats.device_resident;
    return removed;
}

void CacheEvictor::prepareTieredPlan(const TieredGdsPlan& plan) {
    // A ready Host dependency is held through the last required ACK. Source
    // Device addresses remain unpinned and follow the eviction stream contract.
    for (const auto& member : plan.host_removals) {
        FatalCheck(member.key && std::ranges::find(plan.host_kept, *member.key) == plan.host_kept.end(),
                   "a joint plan both keeps and removes a Host key");
        const auto entry = store_.Groups()[member.group].Index().Inspect(*store_.HostPool(), *member.key);
        FatalCheck(entry && !entry->pinned, "a Host victim changed ownership after preview");
    }
    auto holds = std::make_shared<std::vector<CacheBlockRef>>();
    for (const auto& key : plan.host_kept) {
        auto block = store_.AcquireHostCachedBlock(key);
        FatalCheck(bool(block), "a planned Host recovery dependency disappeared");
        holds->push_back(std::move(block));
    }
    for (const auto& hash : plan.fresh_rejections) store_.Checkpoints().RejectFreshProduction(hash);
    for (const auto& member : plan.host_removals) {
        FatalCheck(store_.Groups()[member.group].Index().KeyOf(*store_.HostPool(), member.location) == member.key,
                   "a planned Host location changed identity");
        FatalCheck(evictHostEntry(member.group, member.location, &HostEvictionStats::lru).has_value(),
                   "a planned Host victim became held");
    }
    if (plan.host_copies.empty()) return;
    std::vector<CacheBlockRef> destinations(plan.host_copies.size());
    for (std::size_t g = 0; g < store_.Groups().size(); ++g) {
        std::vector<std::size_t> rows;
        std::vector<std::int32_t> buckets;
        for (std::size_t i = 0; i < plan.host_copies.size(); ++i) {
            const auto& key = plan.host_copies[i];
            if (key.group_id != g) continue;
            const auto source = store_.LocationOf(store_.DevicePool(), g, key);
            FatalCheck(source.has_value(), "a required Host copy lost its Device source");
            rows.push_back(i);
            buckets.push_back(store_.Groups()[g].Allocator().BucketOf(*source));
        }
        auto blocks = store_.HostPool()->AcquireBlocksInBuckets(static_cast<std::uint32_t>(g), buckets);
        FatalCheck(blocks.size() == rows.size(), "joint Host reservation did not fit its preview");
        for (std::size_t i = 0; i < rows.size(); ++i) destinations[rows[i]] = std::move(blocks[i]);
    }
    auto& segment = evicted_segments_.emplace_back();
    segment.reserved = true;
    for (std::size_t i = 0; i < plan.host_copies.size(); ++i) {
        const auto& key = plan.host_copies[i];
        const auto source = store_.Groups()[key.group_id].Index().Inspect(store_.DevicePool(), key);
        FatalCheck(source.has_value(), "a required Host copy lost its indexed source");
        auto* node = store_.Boundaries().Find(key.content_hash);
        FatalCheck(node != nullptr, "a required copy has no publication boundary");
        segment.members.push_back(
            EvictedBlock{.key = key,
                         .device_location = source->location,
                         .metadata = source->metadata,
                         .host_block = std::move(destinations[i]),
                         .written_back_before = (node->written_back_group_bits >> key.group_id & 1U) != 0,
                         .copy_required = true,
                         .preservation_holds = holds,
                         .pending = PendingHostStore{*this, *node, key, store_.GroupIsState(key.group_id), true}});
        segment.newest_access_epoch =
            std::max(segment.newest_access_epoch, source->metadata.eviction.last_access_epoch);
    }
}

bool CacheEvictor::EvictHostCachedBlock(std::uint32_t group_id, CacheBlockLocation location,
                                        HostEvictionCounts HostEvictionStats::*reason) {
    const auto evict_entry = [&](std::uint32_t group, CacheBlockLocation entry) {
        return evictHostEntry(group, entry, reason);
    };
    const std::optional<CacheKey> removed = evict_entry(group_id, location);
    if (!removed) {
        return false;
    }
    if (store_.GroupIsState(group_id)) {
        // A checkpoint resumes only with every State group's block at its
        // hash: the others leave with it unless pinned. A Host checkpoint
        // can resume on the Device's KV of its page, so no Host KV block
        // takes a checkpoint along.
        store_.ForEachBoundaryKey(*removed, /*tail_tokens=*/0, [&](std::size_t i, const CacheKey& key) {
            if (!store_.GroupIsState(i)) {
                return;
            }
            if (const std::optional<CacheBlockLocation> sibling = store_.LocationOf(*store_.HostPool(), i, key)) {
                evict_entry(store_.Groups()[i].Id(), *sibling);
            }
        });
    }
    return true;
}

bool CacheEvictor::InvalidateDiskEntry(const CacheKey& key) {
    const auto& pool = store_.TierPool<CacheTier::kDisk>();
    if (!store_.Groups()[key.group_id].Index().Invalidate(pool, key)) return false;
    ++disk_evictions_.read_failure.blocks;
    if (store_.Groups()[key.group_id].Index().Contains(*store_.HostPool(), key))
        ++disk_evictions_.read_failure.host_resident;
    return true;
}

bool CacheEvictor::EvictDiskCachedBlock(std::uint32_t group_id, CacheBlockLocation location,
                                        DiskEvictionCounts DiskEvictionStats::*reason) {
    const BlockPool& pool = store_.TierPool<CacheTier::kDisk>();
    const auto evict_entry = [&](std::uint32_t entry_group, CacheBlockLocation entry_location) {
        std::optional<CacheKey> removed = store_.Groups()[entry_group].Index().Evict(pool, entry_location);
        if (!removed) {
            return removed;
        }
        DiskEvictionCounts& evicted = disk_evictions_.*reason;
        ++evicted.blocks;
        // Contains takes no reference, so it pins nothing on the Host tier.
        if (store_.Groups()[entry_group].Index().Contains(*store_.HostPool(), *removed)) {
            ++evicted.host_resident;
        }
        return removed;
    };
    const std::optional<CacheKey> removed = evict_entry(group_id, location);
    if (!removed) {
        return false;
    }
    if (store_.GroupIsState(group_id)) {
        // A checkpoint resumes only with every State group's block at its hash.
        store_.ForEachBoundaryKey(*removed, /*tail_tokens=*/0, [&](std::size_t i, const CacheKey& key) {
            if (!store_.GroupIsState(i)) {
                return;
            }
            if (const std::optional<CacheBlockLocation> sibling = store_.LocationOf(pool, i, key)) {
                evict_entry(store_.Groups()[i].Id(), *sibling);
            }
        });
    }
    return true;
}

void CacheEvictor::FlushDiskEntry(std::uint32_t group_id, CacheBlockLocation location) {
    _assert(store_.Groups()[group_id].Index().Evict(store_.TierPool<CacheTier::kDisk>(), location).has_value(),
            "clearable Disk cache entry disappeared");
    ++disk_evictions_.flush.blocks;
}

void CacheEvictor::FlushHostEntry(std::uint32_t group_id, CacheBlockLocation location) {
    _assert(store_.Groups()[group_id].Index().Evict(*store_.HostPool(), location).has_value(),
            "clearable Host cache entry disappeared");
    ++host_evictions_.flush.blocks;
}

void CacheEvictor::InvalidateHostEntries() {
    const BlockPool* pool = store_.HostPool();
    if (pool == nullptr) return;
    for (auto& group : store_.Groups()) {
        host_evictions_.flush.blocks += group.Index().NumEntries(*pool);
        group.Index().Invalidate(*pool);
    }
}

void CacheEvictor::InvalidateDiskEntries() {
    const BlockPool* pool = store_.DiskPool();
    if (pool == nullptr) return;
    store_.Boundaries().InvalidateDiskEntries([&] {
        for (CacheGroup& group : store_.Groups()) group.Index().Invalidate(*pool);
    });
}

void CacheEvictor::RecordTail(const ContentHash& prior, const TailPublication& tail) {
    const std::optional<TailTable::Tail> dropped = store_.Boundaries().RecordTail(prior, tail.tail_tokens, tail.hash);
    if (!dropped) {
        return;
    }
    EvictTailEntries(dropped->hash, dropped->tail_tokens, &DeviceEvictionStats::tail_cap,
                     /*write_back_segment=*/nullptr);
    if (store_.HostPool() == nullptr) {
        return;
    }
    // No probe enumerates a dropped tail, so its Host entries could never be
    // matched again either. One still in use (by a retracted request's image,
    // or as a copy's source) stays, and so does what a write-through store
    // still in flight publishes at its ACK; both age out through ordinary
    // Host eviction. An eviction write-back still in flight publishes nothing
    // of the tail: its settlement finds the hint gone and cancels it. Under
    // write-back what stays is collected as a dead entry once released.
    // Under Host SLRU prefix closure, evict non-closed Host entries on the
    // dropped tail before prefix-closed ones so HostPrefixAllowsEvict does not
    // hold back a closed tail block behind its own State/SWA companion.
    std::vector<std::pair<std::size_t, CacheKey>> closed_tail_host_keys;
    store_.ForEachBoundaryKey(
        CacheKey{.content_hash = dropped->hash}, dropped->tail_tokens, [&](std::size_t i, const CacheKey& key) {
            if (store_.UsesSlru() && store_.Groups()[i].Matcher().IsPrefixClosed()) {
                closed_tail_host_keys.emplace_back(i, key);
            } else if (const std::optional<CacheBlockLocation> location =
                           store_.LocationOf(*store_.HostPool(), i, key)) {
                EvictHostCachedBlock(store_.Groups()[i].Id(), *location, &HostEvictionStats::tail_cap);
            }
            if (store_.DiskPool() == nullptr) {
                return;
            }
            if (const std::optional<CacheBlockLocation> location = store_.LocationOf(*store_.DiskPool(), i, key)) {
                EvictDiskCachedBlock(store_.Groups()[i].Id(), *location, &DiskEvictionStats::tail_cap);
            }
        });
    for (const auto& [i, key] : closed_tail_host_keys) {
        if (const std::optional<CacheBlockLocation> location = store_.LocationOf(*store_.HostPool(), i, key)) {
            EvictHostCachedBlock(store_.Groups()[i].Id(), *location, &HostEvictionStats::tail_cap);
        }
    }
    // What stayed in use on either tier goes once released.
    store_.Boundaries().QueueDeadCandidate(dropped->hash);
}

void CacheEvictor::DropEmptySegments() {
    std::erase_if(evicted_segments_, [](const EvictedSegment& segment) { return segment.members.empty(); });
}

}  // namespace tokenspeed
