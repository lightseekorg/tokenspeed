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

#include "cache/coordinator/cleaning_planner.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory_resource>
#include <optional>
#include <queue>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "cache/coordinator/cache_store.h"
#include "cache/coordinator/eviction_candidates.h"
#include "cache/coordinator/gds_tiered.h"
#include "cache/prefix/checkpoint_tree.h"
#include "utils.h"

namespace tokenspeed {
namespace {

// Bound fallback LRU RB-tree traversal per tick while counting surviving dirty
// repair candidates separately and rotating the resume cursor across ticks so
// newer repairable ancestors behind thousands of clean entries never starve.
constexpr std::size_t kMaxRepairFallbackRawSteps = 16384;
constexpr std::size_t kMaxRepairFallbackCandidates = 512;

bool MetadataIsCleanable(const PrefixCacheIndex::CachedBlockMetadata& metadata) noexcept {
    return !metadata.demoted && !(metadata.session && metadata.session->demoted);
}

// Admission filter applied to the branch tip only so cold ancestors of
// qualifying branches stay cleanable; skipped tips are rediscovered later.
bool AdmitsEntry(const CacheStore& store, const CleaningGates& gates, const PrefixCacheIndex::CachedBlockMetadata& meta,
                 const CacheKey& key, const BoundaryTree::Node& node) {
    if (gates.min_clean_tokens == 0 && !gates.require_reuse_for_cleaning) return true;
    if (gates.min_clean_tokens > 0) {
        std::int64_t branch_tokens = node.boundary_tokens;
        if (branch_tokens <= 0 && meta.eviction.logical_block_index >= 0) {
            const std::int32_t group_granularity = store.Groups()[key.group_id].Spec().block_granularity;
            const std::int64_t span = group_granularity > 0 ? group_granularity : store.PrefixGranularity();
            branch_tokens = (static_cast<std::int64_t>(meta.eviction.logical_block_index) + 1) * span;
        }
        if (branch_tokens > 0 && branch_tokens < gates.min_clean_tokens) return false;
    }
    return !gates.require_reuse_for_cleaning || meta.eviction.was_acquired;
}

void VisitGdsCleaningBranches(const CacheStore& store, GdsRankWorker* ranker, const CleaningCandidateQuery& query,
                              CleaningBranchSink& sink) {
    _assert(query.max_blocks_hint > 0 && query.max_branches_hint > 0,
            "GDS cleaning query requires positive collection bounds");
    const BlockPool& host_pool = *store.HostPool();
    const BlockPool* disk_pool = store.DiskPool();
    const auto& in_flight_writes = sink.InFlightWrites();
    // Collect ranked GDS candidates before feeding `sink` so the planner
    // finishes before Disk evictions mutate residency, bounded by write credits
    // and the per-tick placement-failure budget.
    std::vector<PlannedCleaningBranch> branches;
    std::unordered_set<CacheKey, CacheKeyHash> planned_keys;
    VisitGdsHostCleaningCandidates(store, ranker, [&](HostCleaningCandidate candidate) {
        const auto* node = store.Boundaries().Find(candidate.hash);
        if (query.gates.min_clean_tokens > 0 || query.gates.require_reuse_for_cleaning) {
            if (node == nullptr) return true;
            const auto qualifies = [&](const CacheKey& key) {
                if (key.content_hash != candidate.hash) return false;
                const auto entry = store.Groups()[key.group_id].Index().Inspect(host_pool, key);
                return entry && AdmitsEntry(store, query.gates, entry->metadata, key, *node);
            };
            const bool host_tip = std::ranges::any_of(candidate.keys, qualifies);
            // A published Disk tip already passed admission; its tier-local
            // entry does not inherit was_acquired, so it still allows repair.
            const bool disk_tip = node->boundary_tokens >= query.gates.min_clean_tokens &&
                                  std::ranges::any_of(candidate.disk_dependencies, [&](const CacheKey& key) {
                                      return key.content_hash == candidate.hash;
                                  });
            if (!host_tip && !disk_tip) return true;
        }
        if (std::ranges::any_of(candidate.keys,
                                [&](const CacheKey& key) { return !IsHostEntryCleanable(store, key); })) {
            return true;
        }
        // A queued write is not a published prerequisite (its ACK may fail);
        // retry overlapping closures after the in-flight write settles.
        if (std::ranges::any_of(candidate.keys, [&](const CacheKey& key) { return in_flight_writes.contains(key); })) {
            return true;
        }

        // VisitGdsHostCleaningCandidates yields dirty keys sorted by
        // (boundary_tokens, is_state, group_id, page_offset) with resolved tokens.
        PlannedCleaningBranch branch{};
        if (node != nullptr) {
            branch.tip_hash = node->hash;
            branch.tip_boundary_tokens = node->boundary_tokens;
            branch.tip_tail_tokens = node->tail_tokens;
        }
        const bool have_key_toks = candidate.key_boundary_tokens.size() == candidate.keys.size();
        branch.rows.reserve(candidate.keys.size());
        branch.disk_deps.reserve(candidate.disk_dependencies.size());
        for (std::size_t i = 0; i < candidate.keys.size(); ++i) {
            const auto& key = candidate.keys[i];
            const std::int32_t boundary_tokens = [&]() -> std::int32_t {
                if (have_key_toks) return candidate.key_boundary_tokens[i];
                const auto* bn = store.Boundaries().Find(key.content_hash);
                return bn != nullptr ? bn->boundary_tokens : 0;
            }();
            if (disk_pool != nullptr && store.Groups()[key.group_id].Index().Contains(*disk_pool, key)) {
                branch.disk_deps.push_back(PlannedCleaningBranch::Row{.boundary_tokens = boundary_tokens, .key = key});
                continue;
            }
            if (!IsDirtyHostKey(store, key, in_flight_writes)) continue;
            branch.rows.push_back(PlannedCleaningBranch::Row{.boundary_tokens = boundary_tokens, .key = key});
            planned_keys.insert(key);
        }
        if (!branch.rows.empty()) {
            const bool have_dep_toks =
                candidate.disk_dependency_boundary_tokens.size() == candidate.disk_dependencies.size();
            for (std::size_t i = 0; i < candidate.disk_dependencies.size(); ++i) {
                const auto& key = candidate.disk_dependencies[i];
                const std::int32_t boundary_tokens = [&]() -> std::int32_t {
                    if (have_dep_toks) return candidate.disk_dependency_boundary_tokens[i];
                    const auto* bn = store.Boundaries().Find(key.content_hash);
                    return bn != nullptr ? bn->boundary_tokens : 0;
                }();
                branch.disk_deps.push_back(PlannedCleaningBranch::Row{.boundary_tokens = boundary_tokens, .key = key});
            }
            branches.push_back(std::move(branch));
        }
        if (planned_keys.size() >= query.max_blocks_hint && branches.size() >= query.max_branches_hint) {
            return false;
        }
        return true;
    });

    for (const auto& branch : branches) {
        if (!sink.FeedBranch(branch).keep_scanning) break;
    }
}

struct NodeGroupKey {
    const BoundaryTree::Node* node{nullptr};
    std::uint32_t group_id{0};
    std::int32_t page_offset{0};

    bool operator==(const NodeGroupKey&) const = default;
};

struct NodeGroupKeyHash {
    std::size_t operator()(const NodeGroupKey& key) const noexcept {
        std::size_t h = std::hash<const BoundaryTree::Node*>{}(key.node);
        h ^= std::hash<std::uint32_t>{}(key.group_id) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<std::int32_t>{}(key.page_offset) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }
};

// LRU write-back cleaning planner: ranks hybrid checkpoints in planHostSegments
// order (with Disk/Device repair fallback) or peels KV/SWA Host leaves before
// fallback LRU traversal, validating recovery_route.h `(split, device_tail)` in
// amortized O(1) per full-page node + O(window + sink).
class LruCleaningPlanner {
public:
    LruCleaningPlanner(const CacheStore& store, const CleaningCandidateQuery& query, const CheckpointAging& host_aging,
                       CleaningBranchSink& sink)
        : store_{store},
          host_pool_{*store.HostPool()},
          disk_pool_{store.DiskPool()},
          query_{query},
          host_aging_{host_aging},
          in_flight_writes_{sink.InFlightWrites()},
          sink_{sink},
          page_{store.PrefixGranularity()} {
        for (const std::size_t g : store_.RoutingHistoryGroups()) {
            expected_closed_blocks_ += store_.BlocksPerBoundary(static_cast<std::int32_t>(g));
        }
        std::int64_t max_sink_pages = 0;
        for (const std::size_t g : store_.MatchOrder()) {
            if (store_.GroupIsState(g) || store_.Groups()[g].Matcher().IsPrefixClosed()) continue;
            swa_groups_.push_back(g);
            const std::int32_t sink_blocks = store_.Groups()[g].Allocator().KeptHeadBlocks();
            if (sink_blocks > 0) {
                const std::int64_t per_page = store_.BlocksPerBoundary(static_cast<std::int32_t>(g));
                const std::int64_t pages = CeilDiv(static_cast<std::int64_t>(sink_blocks), per_page);
                max_sink_pages = std::max(max_sink_pages, pages);
            }
        }
        max_sink_tokens_ = max_sink_pages * static_cast<std::int64_t>(page_);
    }

    CleaningScanResult Run() {
        auto next_cursor = store_.NumStateGroups() > 0 ? runHybrid() : runKvOnly();
        return CleaningScanResult{
            .next_repair_scan_resume_cursor = std::move(next_cursor),
            .repair_fallback_entries_visited = repair_fallback_entries_visited_,
        };
    }

private:
    enum class HdStatus : std::uint8_t { kDisk, kHostDirty, kBad };
    enum class RepairTip : std::uint8_t { kNone, kHistoryOnly, kWithState };

    // Per-full-page memoized summary (O(|V|) total across one scan) matching
    // `recovery_route.h` without re-walking ancestor chains for rejected tips.
    struct PrefixSummary {
        bool valid_chain{false};
        std::int32_t device_full_split{0};
        std::int32_t max_bad_host_disk_tokens{0};
        std::int32_t max_dirty_full_tokens{0};
        const BoundaryTree::Node* sink_tip{nullptr};
    };

    struct HybridCheckpointCandidate {
        const BoundaryTree::Node* node{nullptr};
        bool include_state{true};
        std::uint8_t slru_tier{0};
        std::uint64_t rank_epoch{0};
        std::int32_t aged_distance{0};
        std::uint64_t aged_epoch{0};
        std::int32_t boundary_tokens{0};
        CacheBlockLocation first_location;
    };

    struct HybridCandidateCollection {
        std::vector<HybridCheckpointCandidate> candidates;
        bool has_repairable_state_entries{false};
    };

    struct LeafCandidate {
        bool is_dirty{false};
        std::uint8_t slru_tier{0};
        std::uint64_t epoch{0};
        // +boundary_tokens under LRU; -boundary_tokens under SLRU
        // (deepest-first on equal rank, matching `planHostSegments`).
        std::int32_t boundary_order{0};
        CacheBlockLocation first_location;
        const BoundaryTree::Node* node{nullptr};

        bool operator>(const LeafCandidate& other) const noexcept {
            return std::tuple{is_dirty,
                              slru_tier,
                              epoch,
                              boundary_order,
                              first_location.lcm_block_id,
                              first_location.slot_index} > std::tuple{other.is_dirty,
                                                                      other.slru_tier,
                                                                      other.epoch,
                                                                      other.boundary_order,
                                                                      other.first_location.lcm_block_id,
                                                                      other.first_location.slot_index};
        }
    };

    HdStatus hostOrDiskStatus(std::size_t g, const CacheKey& key, bool is_state,
                              const BoundaryTree::Node* hint_node = nullptr) const {
        const auto& index = store_.Groups()[g].Index();
        if (disk_pool_ != nullptr && (hint_node == nullptr || hint_node->OnDisk()) &&
            index.Contains(*disk_pool_, key)) {
            return HdStatus::kDisk;
        }
        if ((hint_node != nullptr && !hint_node->OnHost()) || in_flight_writes_.contains(key) ||
            store_.PendingHostKeys().contains(key) || store_.HasReservedHostKey(key)) {
            return HdStatus::kBad;
        }
        const auto host_entry = index.Inspect(host_pool_, key);
        if (!host_entry || !MetadataIsCleanable(host_entry->metadata)) {
            return HdStatus::kBad;
        }
        if (is_state && host_entry->metadata.eviction.last_access_epoch == CacheStore::kSupersededAccessEpoch) {
            return HdStatus::kBad;
        }
        return HdStatus::kHostDirty;
    }

    const PrefixSummary& prefixSummary(const BoundaryTree::Node* deepest_full) {
        if (const auto it = prefix_summaries_.find(deepest_full); it != prefix_summaries_.end()) {
            return it->second;
        }
        std::vector<const BoundaryTree::Node*> to_eval;
        const BoundaryTree::Node* cur = deepest_full;
        PrefixSummary base{.valid_chain = true,
                           .device_full_split = 0,
                           .max_bad_host_disk_tokens = 0,
                           .max_dirty_full_tokens = 0,
                           .sink_tip = nullptr};
        while (cur != nullptr) {
            if (const auto it = prefix_summaries_.find(cur); it != prefix_summaries_.end()) {
                base = it->second;
                break;
            }
            to_eval.push_back(cur);
            cur = cur->parent;
        }
        PrefixSummary running = base;
        for (auto it = to_eval.rbegin(); it != to_eval.rend(); ++it) {
            const BoundaryTree::Node* n = *it;
            const std::int32_t parent_tokens = n->parent == nullptr ? 0 : n->parent->boundary_tokens;
            const std::int32_t expected_tokens = parent_tokens + page_;
            if (!running.valid_chain || n->tail_tokens != 0 || n->boundary_tokens != expected_tokens) {
                running = PrefixSummary{.valid_chain = false};
            } else {
                bool all_dev = (running.device_full_split == parent_tokens) &&
                               n->ClosedEntries(BoundaryTree::kDevice) == expected_closed_blocks_;
                const bool all_closed_on_disk =
                    disk_pool_ != nullptr && n->ClosedEntries(BoundaryTree::kDisk) == expected_closed_blocks_;
                const bool no_closed_on_host_or_disk = expected_closed_blocks_ > 0 &&
                                                       n->ClosedEntries(BoundaryTree::kDisk) == 0 &&
                                                       n->ClosedEntries(BoundaryTree::kHost) == 0;
                bool any_bad = no_closed_on_host_or_disk;
                bool any_dirty = false;
                const bool need_hd_check = !all_closed_on_disk && !no_closed_on_host_or_disk;
                if (all_dev || need_hd_check) {
                    for (const std::size_t g : store_.RoutingHistoryGroups()) {
                        const std::int32_t per_page = store_.BlocksPerBoundary(static_cast<std::int32_t>(g));
                        const auto group_id = store_.Groups()[g].Id();
                        for (std::int32_t offset = 0; offset < per_page; ++offset) {
                            const CacheKey key{.group_id = group_id, .content_hash = n->hash, .page_offset = offset};
                            if (all_dev && !IsDeviceEntryCleanable(store_, key)) {
                                all_dev = false;
                            }
                            if (need_hd_check) {
                                const HdStatus st = hostOrDiskStatus(g, key, /*is_state=*/false, n);
                                if (st == HdStatus::kBad) {
                                    any_bad = true;
                                } else if (st == HdStatus::kHostDirty) {
                                    any_dirty = true;
                                }
                            }
                        }
                    }
                }
                if (all_dev) running.device_full_split = n->boundary_tokens;
                if (any_bad) running.max_bad_host_disk_tokens = n->boundary_tokens;
                if (any_dirty) running.max_dirty_full_tokens = n->boundary_tokens;
                if (max_sink_tokens_ > 0 && static_cast<std::int64_t>(n->boundary_tokens) <= max_sink_tokens_) {
                    running.sink_tip = n;
                }
            }
            prefix_summaries_.emplace(n, running);
        }
        return prefix_summaries_.at(deepest_full);
    }

    // Validates `(split, device_tail)` and split State prerequisites matching
    // `recovery_route.h`, materializing full chains only for valid dirty tips.
    std::optional<PlannedCleaningBranch> resolveBranch(const BoundaryTree::Node& tip, bool include_state) {
        const std::int32_t tokens = tip.boundary_tokens;
        const std::int32_t tail_tokens = tip.tail_tokens;
        if (tokens <= 0 || tail_tokens < 0 || tail_tokens >= page_ || (tokens - tail_tokens) % page_ != 0) {
            return std::nullopt;
        }
        if (tail_tokens > 0 && !store_.Boundaries().Tails().Contains(tip.hash)) {
            return std::nullopt;
        }
        const std::int32_t full = tokens - tail_tokens;
        const std::int32_t full_pages = full / page_;
        const BoundaryTree::Node* deepest_full = tail_tokens > 0 ? tip.parent : &tip;
        if (full_pages == 0) {
            if (tip.parent != nullptr) return std::nullopt;
        } else if (deepest_full == nullptr) {
            return std::nullopt;
        }

        bool has_dirty_non_full = false;
        if (include_state && tip.StateEntries(BoundaryTree::kDisk) < store_.NumStateGroups()) {
            for (const std::size_t g : store_.MatchOrder()) {
                if (!store_.GroupIsState(g)) continue;
                const CacheKey key{.group_id = store_.Groups()[g].Id(), .content_hash = tip.hash, .page_offset = 0};
                const HdStatus st = hostOrDiskStatus(g, key, /*is_state=*/true, &tip);
                if (st == HdStatus::kHostDirty) {
                    has_dirty_non_full = true;
                } else if (st == HdStatus::kBad && (!tip.OnDevice() || !IsDeviceEntryCleanable(store_, key))) {
                    return std::nullopt;
                }
            }
        }

        const PrefixSummary* full_summary = full_pages > 0 ? &prefixSummary(deepest_full) : nullptr;
        if (full_summary != nullptr && (!full_summary->valid_chain || deepest_full->boundary_tokens != full)) {
            return std::nullopt;
        }

        // Collect bounded SWA full-page nodes (window + sink) without walking
        // the full prefix chain.
        struct SwaGroupRanges {
            std::size_t group{0};
            std::int32_t grain{0};
            std::int32_t per_page{0};
            CacheStore::BlockRange sink;
            CacheStore::BlockRange window;
        };
        std::vector<SwaGroupRanges> swa_ranges;
        std::int32_t min_win_page = full_pages;
        std::int32_t max_sink_page_end = 0;
        if (!swa_groups_.empty()) {
            swa_ranges.reserve(swa_groups_.size());
            for (const std::size_t g : swa_groups_) {
                const auto group_i = static_cast<std::int32_t>(g);
                const std::int32_t grain = store_.Geometry()[g].BlockGranularity();
                const std::int32_t per_page = store_.BlocksPerBoundary(group_i);
                const CacheStore::BlockRange window = store_.SlidingWindowBlocks(group_i, tokens);
                const CacheStore::BlockRange sink = store_.SinkBlocksBelow(group_i, window);
                swa_ranges.push_back(
                    SwaGroupRanges{.group = g, .grain = grain, .per_page = per_page, .sink = sink, .window = window});
                if (full_pages > 0) {
                    if (window.first < window.past_end) {
                        const std::int32_t win_full_end = std::min(window.past_end, full / grain);
                        if (window.first < win_full_end) {
                            min_win_page = std::min(min_win_page, window.first / per_page);
                        }
                    }
                    if (sink.first < sink.past_end) {
                        const std::int32_t sink_full_end = std::min(sink.past_end, full / grain);
                        if (sink.first < sink_full_end) {
                            max_sink_page_end = std::max(max_sink_page_end, CeilDiv(sink_full_end, per_page));
                        }
                    }
                }
            }
        }

        std::vector<const BoundaryTree::Node*> win_nodes;
        if (min_win_page < full_pages) {
            const auto count = static_cast<std::size_t>(full_pages - min_win_page);
            win_nodes.resize(count);
            const BoundaryTree::Node* cur = deepest_full;
            for (std::size_t i = count; i > 0; --i) {
                win_nodes[i - 1] = cur;
                cur = cur->parent;
            }
        }
        std::vector<const BoundaryTree::Node*> sink_nodes;
        if (max_sink_page_end > 0 && full_summary != nullptr && full_summary->sink_tip != nullptr) {
            const BoundaryTree::Node* cur = full_summary->sink_tip;
            const auto tip_pages = static_cast<std::size_t>(cur->boundary_tokens / page_);
            sink_nodes.resize(tip_pages);
            for (std::size_t i = tip_pages; i > 0; --i) {
                sink_nodes[i - 1] = cur;
                cur = cur->parent;
            }
        }
        const auto swa_node_at = [&](std::int32_t page_index) -> const BoundaryTree::Node* {
            if (page_index >= full_pages) return &tip;
            if (page_index >= min_win_page) {
                return win_nodes[static_cast<std::size_t>(page_index - min_win_page)];
            }
            return sink_nodes[static_cast<std::size_t>(page_index)];
        };

        // Compute the exact `(split, device_tail)` Device prefix frontier
        // matching `recovery_route.h`.
        std::int32_t split = full_summary != nullptr ? full_summary->device_full_split : 0;
        for (const auto& sr : swa_ranges) {
            const auto group_id = store_.Groups()[sr.group].Id();
            for (const CacheStore::BlockRange range : {sr.sink, sr.window}) {
                const std::int32_t end = std::min(range.past_end, split / sr.grain);
                for (std::int32_t b = range.first; b < end; ++b) {
                    const BoundaryTree::Node* bn = swa_node_at(b / sr.per_page);
                    const CacheKey key{.group_id = group_id, .content_hash = bn->hash, .page_offset = b % sr.per_page};
                    if (!IsDeviceEntryCleanable(store_, key)) {
                        const auto at = static_cast<std::int64_t>(b) * sr.grain;
                        split = CheckedInt32(at - at % page_);
                        break;
                    }
                }
            }
        }

        bool device_tail = (split == full);
        if (tail_tokens > 0 && device_tail) {
            for (const std::size_t g : store_.MatchOrder()) {
                if (store_.GroupIsState(g)) continue;
                const auto group_i = static_cast<std::int32_t>(g);
                const auto group_id = store_.Groups()[g].Id();
                const std::int32_t first = store_.FirstTailBlockNeeded(group_i, tail_tokens);
                const std::int32_t end = store_.TailBlocksFor(group_i, tail_tokens);
                for (std::int32_t offset = first; offset < end; ++offset) {
                    const CacheKey key{.group_id = group_id, .content_hash = tip.hash, .page_offset = offset};
                    if (!IsDeviceEntryCleanable(store_, key)) {
                        device_tail = false;
                        break;
                    }
                }
                if (!device_tail) break;
            }
        }

        if (full_summary != nullptr && full_summary->max_bad_host_disk_tokens > split) {
            return std::nullopt;
        }

        for (const auto& sr : swa_ranges) {
            const auto group_id = store_.Groups()[sr.group].Id();
            const std::int32_t split_blocks = split / sr.grain;
            const std::int32_t full_blocks = full / sr.grain;
            const std::int32_t first_tail_needed =
                tail_tokens > 0 ? store_.FirstTailBlockNeeded(static_cast<std::int32_t>(sr.group), tail_tokens) : 0;
            for (const CacheStore::BlockRange range : {sr.sink, sr.window}) {
                for (std::int32_t b = range.first; b < range.past_end; ++b) {
                    const BoundaryTree::Node* bn = swa_node_at(b / sr.per_page);
                    const CacheKey key{.group_id = group_id, .content_hash = bn->hash, .page_offset = b % sr.per_page};
                    const bool is_tail_sink = b >= full_blocks && (b - full_blocks) < first_tail_needed;
                    // `recovery_route.h` requires tail sink blocks on Device when `device_tail` is true.
                    if (device_tail && is_tail_sink && !IsDeviceEntryCleanable(store_, key)) {
                        return std::nullopt;
                    }
                    const HdStatus st = hostOrDiskStatus(sr.group, key, /*is_state=*/false);
                    if (st == HdStatus::kHostDirty) {
                        has_dirty_non_full = true;
                    } else if (st == HdStatus::kBad) {
                        const bool allow_dev = (b < split_blocks) || (b >= full_blocks && device_tail);
                        if (!allow_dev || !IsDeviceEntryCleanable(store_, key)) {
                            return std::nullopt;
                        }
                    }
                }
            }
        }
        if (tail_tokens > 0) {
            for (const std::size_t g : store_.RoutingHistoryGroups()) {
                const auto group_id = store_.Groups()[g].Id();
                const std::int32_t end = store_.TailBlocksFor(static_cast<std::int32_t>(g), tail_tokens);
                for (std::int32_t offset = 0; offset < end; ++offset) {
                    const CacheKey key{.group_id = group_id, .content_hash = tip.hash, .page_offset = offset};
                    const HdStatus st = hostOrDiskStatus(g, key, /*is_state=*/false);
                    if (st == HdStatus::kHostDirty) {
                        has_dirty_non_full = true;
                    } else if (st == HdStatus::kBad && (!device_tail || !IsDeviceEntryCleanable(store_, key))) {
                        return std::nullopt;
                    }
                }
            }
        }

        if (!has_dirty_non_full && (full_summary == nullptr || full_summary->max_dirty_full_tokens == 0)) {
            return std::nullopt;
        }

        // Derive prerequisite tiers from the resolved route so Disk copies
        // redundant with the Device prefix stay Device deps instead of over-pinning Disk.
        PlannedCleaningBranch branch{
            .tip_hash = tip.hash, .tip_boundary_tokens = tip.boundary_tokens, .tip_tail_tokens = tip.tail_tokens};
        const auto emit_key = [&](const BoundaryTree::Node& bn, std::size_t g, const CacheKey& key, bool is_state,
                                  bool supplied_by_device) -> bool {
            const HdStatus st = hostOrDiskStatus(g, key, is_state);
            const bool is_tip_key = (&bn == &tip);
            if (st == HdStatus::kDisk) {
                // Keep the tip's existing Disk entries in `disk_deps` even when also
                // on Device so repair placement cannot evict the tip being repaired.
                if (!is_tip_key && supplied_by_device && IsDeviceEntryCleanable(store_, key)) {
                    branch.device_deps.push_back(
                        PlannedCleaningBranch::Row{.boundary_tokens = bn.boundary_tokens, .key = key});
                } else {
                    branch.disk_deps.push_back(
                        PlannedCleaningBranch::Row{.boundary_tokens = bn.boundary_tokens, .key = key});
                }
            } else if (st == HdStatus::kHostDirty) {
                branch.rows.push_back(PlannedCleaningBranch::Row{.boundary_tokens = bn.boundary_tokens, .key = key});
            } else if (IsDeviceEntryCleanable(store_, key)) {
                branch.device_deps.push_back(
                    PlannedCleaningBranch::Row{.boundary_tokens = bn.boundary_tokens, .key = key});
            } else {
                // An earlier placement in this tick evicted a Disk-only entry
                // cached in `prefix_summaries_`; reject this stale branch.
                return false;
            }
            return true;
        };

        bool any_dirty_state = false;
        bool any_existing_state = false;
        if (include_state) {
            for (const std::size_t g : store_.MatchOrder()) {
                if (!store_.GroupIsState(g)) continue;
                const CacheKey key{.group_id = store_.Groups()[g].Id(), .content_hash = tip.hash, .page_offset = 0};
                const HdStatus st = hostOrDiskStatus(g, key, /*is_state=*/true);
                if (st == HdStatus::kHostDirty) {
                    any_dirty_state = true;
                } else {
                    any_existing_state = true;
                }
                // State groups resolve independently on Device vs Disk in recovery_route.h.
                if (!emit_key(tip, g, key, /*is_state=*/true, /*supplied_by_device=*/true)) return std::nullopt;
            }
        }
        if (full_pages > 0 && !store_.RoutingHistoryGroups().empty()) {
            for (const BoundaryTree::Node* bn = deepest_full; bn != nullptr; bn = bn->parent) {
                const bool on_device_prefix = bn->boundary_tokens <= split;
                for (const std::size_t g : store_.RoutingHistoryGroups()) {
                    const std::int32_t per_page = store_.BlocksPerBoundary(static_cast<std::int32_t>(g));
                    const auto group_id = store_.Groups()[g].Id();
                    for (std::int32_t offset = 0; offset < per_page; ++offset) {
                        const CacheKey key{.group_id = group_id, .content_hash = bn->hash, .page_offset = offset};
                        if (!emit_key(*bn, g, key, /*is_state=*/false, on_device_prefix)) return std::nullopt;
                    }
                }
            }
        }
        if (tail_tokens > 0) {
            for (const std::size_t g : store_.RoutingHistoryGroups()) {
                const auto group_id = store_.Groups()[g].Id();
                const std::int32_t end = store_.TailBlocksFor(static_cast<std::int32_t>(g), tail_tokens);
                for (std::int32_t offset = 0; offset < end; ++offset) {
                    const CacheKey key{.group_id = group_id, .content_hash = tip.hash, .page_offset = offset};
                    if (!emit_key(tip, g, key, /*is_state=*/false, device_tail)) return std::nullopt;
                }
            }
        }
        for (const auto& sr : swa_ranges) {
            const auto group_id = store_.Groups()[sr.group].Id();
            const std::int32_t split_blocks = split / sr.grain;
            const std::int32_t full_blocks = full / sr.grain;
            for (const CacheStore::BlockRange range : {sr.sink, sr.window}) {
                for (std::int32_t b = range.first; b < range.past_end; ++b) {
                    const BoundaryTree::Node* bn = swa_node_at(b / sr.per_page);
                    const CacheKey key{.group_id = group_id, .content_hash = bn->hash, .page_offset = b % sr.per_page};
                    const bool on_device_route = (b < split_blocks) || (b >= full_blocks && device_tail);
                    if (!emit_key(*bn, sr.group, key, /*is_state=*/false, on_device_route)) return std::nullopt;
                }
            }
        }

        if (branch.rows.empty()) return std::nullopt;
        const auto has_tip_key = [&](const std::vector<PlannedCleaningBranch::Row>& rows) {
            return std::ranges::any_of(rows, [&](const auto& row) { return row.key.content_hash == tip.hash; });
        };
        const bool any_dirty_on_tip = has_tip_key(branch.rows);
        branch.tip_has_existing_state = include_state && !any_dirty_state && any_existing_state;
        branch.is_repair = branch.tip_has_existing_state || has_tip_key(branch.disk_deps) ||
                           (!any_dirty_on_tip && has_tip_key(branch.device_deps));
        std::ranges::sort(branch.rows, [&](const auto& a, const auto& b) {
            return std::tuple{a.boundary_tokens, store_.GroupIsState(a.key.group_id), a.key.group_id,
                              a.key.page_offset} < std::tuple{b.boundary_tokens, store_.GroupIsState(b.key.group_id),
                                                              b.key.group_id, b.key.page_offset};
        });
        return branch;
    }

    // Returns whether `n` qualifies as a repair tip, and whether Disk/Device
    // State entries should be included in `disk_deps` so placement pins them.
    RepairTip qualifyRepairTip(const BoundaryTree::Node& n) const {
        if (disk_pool_ == nullptr || n.boundary_tokens <= 0 || n.boundary_tokens < query_.gates.min_clean_tokens) {
            return RepairTip::kNone;
        }
        if (n.tail_tokens > 0 && !store_.Boundaries().Tails().Contains(n.hash)) {
            return RepairTip::kNone;
        }
        if (store_.NumStateGroups() > 0) {
            if (n.StateEntries(BoundaryTree::kDisk) == store_.NumStateGroups()) {
                return RepairTip::kWithState;
            }
            if (n.StateEntries(BoundaryTree::kDisk) == 0 && n.StateEntries(BoundaryTree::kDevice) == 0) {
                return RepairTip::kNone;
            }
            const bool disk_checkpoint = n.StateEntries(BoundaryTree::kDisk) > 0;
            for (std::size_t sg = 0; sg < store_.Groups().size(); ++sg) {
                if (!store_.GroupIsState(sg)) continue;
                const CacheKey skey{.group_id = store_.Groups()[sg].Id(), .content_hash = n.hash, .page_offset = 0};
                if (store_.Groups()[sg].Index().Contains(*disk_pool_, skey)) continue;
                const auto dev_entry = store_.Groups()[sg].Index().Inspect(store_.DevicePool(), skey);
                if (!dev_entry || !MetadataIsCleanable(dev_entry->metadata) ||
                    dev_entry->metadata.eviction.last_access_epoch == CacheStore::kSupersededAccessEpoch) {
                    return RepairTip::kNone;
                }
                if (!disk_checkpoint && !AdmitsEntry(store_, query_.gates, dev_entry->metadata, skey, n)) {
                    return RepairTip::kNone;
                }
            }
            return RepairTip::kWithState;
        }
        if (!n.OnDisk()) return RepairTip::kNone;
        bool all_on_disk = true;
        store_.ForEachBoundaryKey(CacheKey{.content_hash = n.hash}, n.tail_tokens,
                                  [&](std::size_t g, const CacheKey& key) {
                                      if (!all_on_disk) return;
                                      if (!store_.Groups()[g].Index().Contains(*disk_pool_, key)) {
                                          all_on_disk = false;
                                      }
                                  });
        return all_on_disk ? RepairTip::kHistoryOnly : RepairTip::kNone;
    }

    // Memoizes empty subtrees and prunes exhausted repair subtrees so shared
    // prefixes avoid quadratic BFS across ancestors.
    bool subtreeHasRepairTip(const BoundaryTree::Node* start) {
        if (start == nullptr || exhausted_repair_subtrees_.contains(start)) return false;
        if (store_.NumStateGroups() > 0) {
            return start->checkpoint_boundaries_in_subtree[BoundaryTree::kDisk] > 0 ||
                   start->checkpoint_boundaries_in_subtree[BoundaryTree::kDevice] > 0;
        }
        if (const auto it = has_disk_tip_cache_.find(start); it != has_disk_tip_cache_.end()) {
            return it->second;
        }
        struct Frame {
            const BoundaryTree::Node* node{nullptr};
            const BoundaryTree::Node* next_child{nullptr};
            bool has_tip{false};
        };
        std::vector<Frame> stack;
        stack.push_back(Frame{start, start->first_child, qualifyRepairTip(*start) != RepairTip::kNone});
        while (!stack.empty()) {
            Frame& top = stack.back();
            if (const BoundaryTree::Node* child = top.next_child) {
                top.next_child = child->next_sibling;
                if (const auto it = has_disk_tip_cache_.find(child); it != has_disk_tip_cache_.end()) {
                    top.has_tip = top.has_tip || it->second;
                    continue;
                }
                stack.push_back(Frame{child, child->first_child, qualifyRepairTip(*child) != RepairTip::kNone});
                continue;
            }
            const bool found = top.has_tip;
            has_disk_tip_cache_.emplace(top.node, found);
            stack.pop_back();
            if (!stack.empty()) stack.back().has_tip = stack.back().has_tip || found;
        }
        return has_disk_tip_cache_.at(start);
    }

    // Shallowest-first search over qualifying Disk/Device tips in `start`'s
    // subtree until one resolves and needs `required_key`.
    std::optional<PlannedCleaningBranch> findResolvableRepairBranch(const BoundaryTree::Node* start,
                                                                    const CacheKey& required_key) {
        if (start == nullptr || !subtreeHasRepairTip(start)) return std::nullopt;
        const auto req_group = static_cast<std::int32_t>(required_key.group_id);
        const bool req_is_swa = !store_.GroupIsState(required_key.group_id) &&
                                !store_.Groups()[required_key.group_id].Matcher().IsPrefixClosed();
        std::int32_t req_block_index = 0;
        bool req_is_sink = false;
        if (req_is_swa) {
            const std::int32_t per_page = store_.BlocksPerBoundary(req_group);
            const std::int32_t full_pages_before =
                (start->boundary_tokens - start->tail_tokens) / page_ - (start->tail_tokens > 0 ? 0 : 1);
            req_block_index = CheckedInt32(static_cast<std::int64_t>(std::max(0, full_pages_before)) * per_page +
                                           required_key.page_offset);
            req_is_sink = req_block_index < store_.Groups()[required_key.group_id].Allocator().KeptHeadBlocks();
        }

        struct QueueItem {
            std::int32_t boundary_tokens{0};
            std::uint64_t seq{0};
            const BoundaryTree::Node* node{nullptr};

            bool operator>(const QueueItem& other) const noexcept {
                return std::pair{boundary_tokens, seq} > std::pair{other.boundary_tokens, other.seq};
            }
        };
        std::priority_queue<QueueItem, std::vector<QueueItem>, std::greater<>> pq;
        std::vector<const BoundaryTree::Node*> visited_in_search;
        bool any_pruned_or_skipped = false;
        std::uint64_t next_seq = 0;
        pq.push(QueueItem{start->boundary_tokens, next_seq++, start});
        while (!pq.empty()) {
            const BoundaryTree::Node* n = pq.top().node;
            pq.pop();
            if (req_is_swa && !req_is_sink && n != start) {
                const CacheStore::BlockRange win = store_.SlidingWindowBlocks(req_group, n->boundary_tokens);
                // Deeper descendants have an even higher window start and cannot reference `required_key`.
                if (win.first > req_block_index) {
                    any_pruned_or_skipped = true;
                    continue;
                }
            }
            visited_in_search.push_back(n);
            if (!visited_tips_.contains(n) && !failed_repair_tips_.contains(n)) {
                const RepairTip tip_kind = qualifyRepairTip(*n);
                if (tip_kind == RepairTip::kNone) {
                    failed_repair_tips_.insert(n);
                } else {
                    auto branch = resolveBranch(*n, tip_kind == RepairTip::kWithState);
                    if (!branch) {
                        failed_repair_tips_.insert(n);
                    } else if (std::ranges::any_of(branch->rows,
                                                   [&](const auto& row) { return row.key == required_key; })) {
                        visited_tips_.insert(n);
                        return branch;
                    } else {
                        any_pruned_or_skipped = true;
                    }
                }
            }
            for (const BoundaryTree::Node* child = n->first_child; child != nullptr; child = child->next_sibling) {
                if (subtreeHasRepairTip(child)) {
                    pq.push(QueueItem{child->boundary_tokens, next_seq++, child});
                }
            }
        }
        if (!any_pruned_or_skipped) {
            exhausted_repair_subtrees_.insert(visited_in_search.begin(), visited_in_search.end());
        }
        return std::nullopt;
    }

    NodeGroupKey makeDedupKey(const BoundaryTree::Node* node, const CacheKey& key) const {
        const bool prefix_closed = store_.Groups()[key.group_id].Matcher().IsPrefixClosed();
        return NodeGroupKey{
            .node = node,
            .group_id = prefix_closed ? std::numeric_limits<std::uint32_t>::max() : key.group_id,
            .page_offset = prefix_closed ? 0 : key.page_offset,
        };
    }

    bool nodeIsHostTip(const BoundaryTree::Node& node) const {
        if (query_.gates.min_clean_tokens == 0 && !query_.gates.require_reuse_for_cleaning) return true;
        if (node.boundary_tokens < query_.gates.min_clean_tokens) return false;
        if (!query_.gates.require_reuse_for_cleaning) return true;
        bool any_dirty_on_node = false;
        bool all_dirty_reused = true;
        store_.ForEachBoundaryKey(
            CacheKey{.content_hash = node.hash}, node.tail_tokens, [&](std::size_t g, const CacheKey& bkey) {
                if (!all_dirty_reused) return;
                const auto entry = store_.Groups()[g].Index().Inspect(host_pool_, bkey);
                if (!entry) return;
                if (disk_pool_ != nullptr && store_.Groups()[g].Index().Contains(*disk_pool_, bkey)) {
                    return;
                }
                any_dirty_on_node = true;
                if (!AdmitsEntry(store_, query_.gates, entry->metadata, bkey, node)) all_dirty_reused = false;
            });
        return any_dirty_on_node && all_dirty_reused;
    }

    // Ranks hybrid Host checkpoints in `planHostSegments` order so cleaning
    // prepares the same dirty checkpoints that Host segment write-back will
    // evict first (including SLRU tier ahead of epoch).
    HybridCandidateCollection collectHybridCandidates() const {
        const bool use_slru = store_.UsesSlru();
        HybridCandidateCollection result;
        std::unordered_set<const BoundaryTree::Node*> seen_ckpt_nodes;
        for (std::size_t g = 0; g < store_.Groups().size(); ++g) {
            if (!store_.GroupIsState(g)) continue;
            if ((disk_pool_ != nullptr && store_.Groups()[g].Index().NumEntries(*disk_pool_) > 0) ||
                store_.Groups()[g].Index().NumEntries(store_.DevicePool()) > 0) {
                result.has_repairable_state_entries = true;
            }
            store_.Groups()[g].Index().ForEachEntryWithBoundary(
                host_pool_, [&](const CacheKey& key, const PrefixCacheIndex::CachedBlockSnapshot& entry,
                                const BoundaryTree::Node* bound_node) {
                    if (entry.pinned) return;
                    const BoundaryTree::Node* node =
                        bound_node != nullptr ? bound_node : store_.Boundaries().Find(key.content_hash);
                    if (node == nullptr) return;
                    if (query_.gates.min_clean_tokens > 0 && node->boundary_tokens > 0 &&
                        node->boundary_tokens < query_.gates.min_clean_tokens) {
                        return;
                    }
                    if (query_.gates.require_reuse_for_cleaning && !entry.metadata.eviction.was_acquired &&
                        !node->OnDisk()) {
                        return;
                    }
                    if (!seen_ckpt_nodes.insert(node).second) return;
                    if (node->tail_tokens > 0 && !store_.Boundaries().Tails().Contains(node->hash)) return;

                    PrefixCacheIndex::EvictionRank state_rank{};
                    bool has_state_rank = false;
                    std::optional<CacheBlockLocation> first_loc;
                    bool any_dirty = false;
                    bool any_uncleanable = false;
                    bool all_dirty_admitted = true;
                    bool any_state_on_disk = false;
                    std::int32_t present_on_any_tier = 0;
                    std::int32_t present_on_disk_or_device = 0;
                    const bool node_on_disk = node->OnDisk();
                    const bool node_on_device = node->OnDevice();
                    for (std::size_t sg = 0; sg < store_.Groups().size(); ++sg) {
                        if (!store_.GroupIsState(sg)) continue;
                        const CacheKey skey{
                            .group_id = store_.Groups()[sg].Id(), .content_hash = node->hash, .page_offset = 0};
                        const auto sentry = store_.Groups()[sg].Index().Inspect(host_pool_, skey);
                        const bool on_disk = node_on_disk && disk_pool_ != nullptr &&
                                             store_.Groups()[sg].Index().Contains(*disk_pool_, skey);
                        const bool on_device = node_on_device && IsDeviceEntryCleanable(store_, skey);
                        if (on_disk) any_state_on_disk = true;
                        if (on_disk || on_device) ++present_on_disk_or_device;
                        if (sentry || on_disk || on_device) ++present_on_any_tier;
                        if (!sentry) continue;
                        if (!sentry->pinned) {
                            const PrefixCacheIndex::EvictionRank entry_rank{
                                .slru_tier = use_slru ? sentry->metadata.eviction.slru_tier : std::uint8_t{0},
                                .epoch = sentry->metadata.eviction.last_access_epoch,
                            };
                            if (!has_state_rank || entry_rank > state_rank) {
                                state_rank = entry_rank;
                                has_state_rank = true;
                            }
                            if (!first_loc) {
                                first_loc = sentry->location;
                            }
                        }
                        if (on_disk) continue;
                        any_dirty = true;
                        if (sentry->pinned || in_flight_writes_.contains(skey) ||
                            store_.PendingHostKeys().contains(skey) || store_.HasReservedHostKey(skey) ||
                            !MetadataIsCleanable(sentry->metadata) ||
                            sentry->metadata.eviction.last_access_epoch == CacheStore::kSupersededAccessEpoch) {
                            any_uncleanable = true;
                        } else if (!AdmitsEntry(store_, query_.gates, sentry->metadata, skey, *node)) {
                            all_dirty_admitted = false;
                        }
                    }
                    if (!first_loc) return;
                    bool include_state = false;
                    if (any_dirty) {
                        if (any_uncleanable || !all_dirty_admitted) return;
                        // Every State group must be covered on Host, Disk, or Device (`recovery_route.h`).
                        if (present_on_any_tier < store_.NumStateGroups()) return;
                        include_state = true;
                    } else if (node->StateEntries(BoundaryTree::kDisk) == store_.NumStateGroups() &&
                               node->boundary_tokens >= query_.gates.min_clean_tokens) {
                        // State is already clean on Disk; keep it in `disk_deps` while repairing ancestors.
                        include_state = true;
                    } else if (any_state_on_disk && present_on_disk_or_device == store_.NumStateGroups() &&
                               node->boundary_tokens >= query_.gates.min_clean_tokens) {
                        include_state = true;
                    } else {
                        return;
                    }

                    std::uint64_t rank_epoch = state_rank.epoch;
                    std::int32_t aged_distance = 0;
                    std::uint64_t aged_epoch = 0;
                    if (host_aging_.tree != nullptr && state_rank.epoch >= host_aging_.cutoff_epoch) {
                        aged_distance = host_aging_.tree->AgedDistance(node->hash, CacheTier::kHost);
                        if (aged_distance != 0) {
                            rank_epoch = host_aging_.cutoff_epoch;
                            aged_epoch = state_rank.epoch;
                        }
                    }
                    result.candidates.push_back(HybridCheckpointCandidate{
                        .node = node,
                        .include_state = include_state,
                        .slru_tier = state_rank.slru_tier,
                        .rank_epoch = rank_epoch,
                        .aged_distance = aged_distance,
                        .aged_epoch = aged_epoch,
                        .boundary_tokens = node->boundary_tokens,
                        .first_location = *first_loc,
                    });
                });
        }
        std::ranges::sort(result.candidates, [](const auto& a, const auto& b) {
            return std::tuple{a.slru_tier,
                              a.rank_epoch,
                              -a.aged_distance,
                              a.aged_epoch,
                              a.boundary_tokens,
                              a.first_location.lcm_block_id,
                              a.first_location.slot_index} < std::tuple{b.slru_tier,
                                                                        b.rank_epoch,
                                                                        -b.aged_distance,
                                                                        b.aged_epoch,
                                                                        b.boundary_tokens,
                                                                        b.first_location.lcm_block_id,
                                                                        b.first_location.slot_index};
        });
        return result;
    }

    static void seekRepairCandidates(CacheEvictionCandidates& candidates,
                                     const std::optional<RepairScanResumeCursor>& resume_cursor) {
        if (!resume_cursor) {
            return;
        }
        if (resume_cursor->within_rank_after) {
            const RepairScanResumeCursor::CandidateTieBreaker& tie = *resume_cursor->within_rank_after;
            candidates.SeekAfterCandidate(
                CacheEvictionCandidates::Candidate{
                    .last_access_epoch = resume_cursor->rank.epoch,
                    .position_rank = tie.position_rank,
                    .location = tie.location,
                    .group_id = tie.group_id,
                    .boundary_tier = static_cast<CacheEvictionCandidates::BoundaryTier>(tie.boundary_tier),
                    .rank_epoch = resume_cursor->rank.epoch,
                    .aged_distance = 0,
                    .slru_tier = resume_cursor->rank.slru_tier,
                },
                tie.index_order_start_group);
        } else {
            candidates.SeekAfterRank(resume_cursor->rank);
        }
    }

    static std::optional<RepairScanResumeCursor> computeNextResumeCursor(
        bool hit_scan_budget, bool exact_tie_seek,
        const std::optional<PrefixCacheIndex::EvictionRank>& last_completed_rank,
        const std::optional<PrefixCacheIndex::EvictionRank>& last_seen_rank,
        const std::optional<CacheEvictionCandidates::Candidate>& last_candidate,
        std::optional<std::uint32_t> index_order_start_group) {
        if (!hit_scan_budget) {
            return std::nullopt;
        }
        if (!exact_tie_seek) {
            // Tiers without a tie-order index (LRU/GDS):
            // 1. When an earlier rank finished in this tick, resume cleanly
            //    after it without mid-rank filtering.
            if (last_completed_rank) {
                return RepairScanResumeCursor{.rank = *last_completed_rank};
            }
            // 2. Epoch 0 holds only demoted/superseded entries that are
            //    ineligible for cleaning; skip an oversized epoch-0 bucket in
            //    one tick instead of reloading and re-filtering it across
            //    backoff cycles.
            if (last_seen_rank && last_seen_rank->epoch == CacheStore::kDemotedAccessEpoch) {
                return RepairScanResumeCursor{.rank = *last_seen_rank};
            }
            // 3. Otherwise a single nonzero epoch exhausted the budget and may
            //    still contain repairable entries; fall through to resume
            //    strictly after `last_candidate` within that epoch.
        }
        if (last_candidate) {
            return RepairScanResumeCursor{
                .rank = last_candidate->Rank(),
                .within_rank_after =
                    RepairScanResumeCursor::CandidateTieBreaker{
                        .boundary_tier = static_cast<std::uint8_t>(last_candidate->boundary_tier),
                        .position_rank = last_candidate->position_rank,
                        .group_id = last_candidate->group_id,
                        .location = last_candidate->location,
                        .index_order_start_group = index_order_start_group,
                    },
            };
        }
        if (last_completed_rank) {
            return RepairScanResumeCursor{.rank = *last_completed_rank};
        }
        return std::nullopt;
    }

    std::optional<RepairScanResumeCursor> runHybrid() {
        std::optional<RepairScanResumeCursor> next_resume_cursor = query_.repair_scan_resume_cursor;
        const HybridCandidateCollection collected = collectHybridCandidates();

        bool keep_scanning = true;
        bool placed = false;
        for (const auto& cand : collected.candidates) {
            if (!keep_scanning) break;
            if (!visited_tips_.insert(cand.node).second) continue;
            auto branch = resolveBranch(*cand.node, cand.include_state);
            if (!branch) continue;
            const CleaningFeedStatus status = sink_.FeedBranch(*branch);
            placed |= status.placed;
            keep_scanning = status.keep_scanning;
        }
        // Skip the fallback full-Host LRU/SLRU scan once a primary write op is
        // placed for this tick; the next tick revisits remaining work immediately.
        if (placed || !keep_scanning || !collected.has_repairable_state_entries) {
            return next_resume_cursor;
        }

        // Repair dirty Host history needed by Disk-only or split Disk/Device
        // checkpoints whose State already left Host.
        std::vector<std::uint32_t> history_groups;
        history_groups.reserve(store_.Groups().size());
        for (const auto& group : store_.Groups()) {
            if (!store_.GroupIsState(group.Id())) {
                history_groups.push_back(group.Id());
            }
        }
        std::pmr::monotonic_buffer_resource scratch;
        const CacheEvictionCandidates::LocationSet empty_locations{&scratch};
        CacheEvictionCandidates candidates =
            CacheEvictionCandidates::ForRepairScan(store_.Groups(), history_groups, host_pool_);
        seekRepairCandidates(candidates, next_resume_cursor);
        std::unordered_set<NodeGroupKey, NodeGroupKeyHash> checked_history;
        std::size_t raw_steps = 0;
        std::size_t repair_candidates = 0;
        std::optional<PrefixCacheIndex::EvictionRank> last_seen_rank;
        std::optional<PrefixCacheIndex::EvictionRank> last_completed_rank;
        std::optional<CacheEvictionCandidates::Candidate> last_candidate;
        bool hit_scan_budget = false;
        while (keep_scanning) {
            if (raw_steps >= kMaxRepairFallbackRawSteps || repair_candidates >= kMaxRepairFallbackCandidates) {
                hit_scan_budget = true;
                break;
            }
            const auto candidate =
                candidates.Next({}, empty_locations, empty_locations, [](CacheBlockLocation) { return false; });
            if (!candidate) break;
            ++raw_steps;
            const PrefixCacheIndex::EvictionRank cand_rank{
                .slru_tier = candidate->slru_tier,
                .epoch = candidate->last_access_epoch,
            };
            if (last_seen_rank && cand_rank != *last_seen_rank) {
                last_completed_rank = last_seen_rank;
            }
            last_seen_rank = cand_rank;
            last_candidate = *candidate;
            const auto& index = store_.Groups()[candidate->group_id].Index();
            const BoundaryTree::Node* node = index.BoundaryOf(host_pool_, candidate->location);
            if (node == nullptr || !subtreeHasRepairTip(node)) continue;
            const auto key = index.KeyOf(host_pool_, candidate->location);
            if (!key || sink_.IsChosen(*key) || in_flight_writes_.contains(*key)) continue;
            if (node->OnDisk() && disk_pool_ != nullptr && index.Contains(*disk_pool_, *key)) continue;
            if (!IsHostEntryCleanable(store_, *key)) continue;
            if (!checked_history.insert(makeDedupKey(node, *key)).second) continue;
            ++repair_candidates;
            while (keep_scanning) {
                auto branch = findResolvableRepairBranch(node, *key);
                if (!branch) break;
                const CleaningFeedStatus status = sink_.FeedBranch(*branch);
                placed |= status.placed;
                keep_scanning = status.keep_scanning;
                if (placed) break;
            }
        }
        repair_fallback_entries_visited_ = candidates.ScannedCandidates();
        if (!placed) {
            // Resume strictly after the last consumed candidate when SLRU's
            // tie-order index can seek directly past tie-breakers in O(log N),
            // or after the last completed (or seen) rank on LRU tiers.
            next_resume_cursor = computeNextResumeCursor(
                hit_scan_budget, store_.UsesSlru(), last_completed_rank, last_seen_rank, last_candidate,
                last_candidate ? candidates.IndexOrderStartGroupForRank(last_candidate->Rank()) : std::nullopt);
        }
        return next_resume_cursor;
    }

    std::optional<RepairScanResumeCursor> runKvOnly() {
        const bool use_slru = store_.UsesSlru();
        std::optional<RepairScanResumeCursor> next_resume_cursor = query_.repair_scan_resume_cursor;
        std::unordered_set<NodeGroupKey, NodeGroupKeyHash> checked_nodes;
        std::priority_queue<LeafCandidate, std::vector<LeafCandidate>, std::greater<>> leaf_pq;
        std::unordered_set<const BoundaryTree::Node*> queued_leaves;
        std::unordered_set<const BoundaryTree::Node*> peeled_leaves;

        const auto try_push_leaf = [&](const BoundaryTree::Node* node) {
            if (node == nullptr || !node->OnHost() || !queued_leaves.insert(node).second) return;
            bool any_entry = false;
            bool any_pinned = false;
            bool any_dirty = false;
            PrefixCacheIndex::EvictionRank max_rank{};
            std::optional<CacheBlockLocation> first_loc;
            store_.ForEachBoundaryKey(
                CacheKey{.content_hash = node->hash}, node->tail_tokens, [&](std::size_t g, const CacheKey& bkey) {
                    const auto entry = store_.Groups()[g].Index().Inspect(host_pool_, bkey);
                    if (!entry) return;
                    const PrefixCacheIndex::EvictionRank entry_rank{
                        .slru_tier = use_slru ? entry->metadata.eviction.slru_tier : std::uint8_t{0},
                        .epoch = entry->metadata.eviction.last_access_epoch,
                    };
                    if (!any_entry || entry_rank > max_rank) {
                        max_rank = entry_rank;
                    }
                    any_entry = true;
                    if (entry->pinned) any_pinned = true;
                    if (!first_loc) {
                        first_loc = entry->location;
                    }
                    if (disk_pool_ == nullptr || !store_.Groups()[g].Index().Contains(*disk_pool_, bkey)) {
                        any_dirty = true;
                    }
                });
            if (!any_entry || any_pinned || !first_loc) return;
            leaf_pq.push(LeafCandidate{
                .is_dirty = any_dirty,
                .slru_tier = max_rank.slru_tier,
                .epoch = max_rank.epoch,
                .boundary_order = use_slru ? -node->boundary_tokens : node->boundary_tokens,
                .first_location = *first_loc,
                .node = node,
            });
        };

        // Phase 1: peel clean Host leaves in `planHostSegments` victim order so
        // KV-only cleaning prepares the next actual Host victim first.
        for (const BoundaryTree::Node* leaf = store_.Boundaries().FirstHostLeaf(); leaf != nullptr;
             leaf = leaf->next_host_leaf) {
            try_push_leaf(leaf);
        }
        bool keep_scanning = true;
        bool placed = false;
        while (keep_scanning && !leaf_pq.empty()) {
            const LeafCandidate item = leaf_pq.top();
            leaf_pq.pop();
            const BoundaryTree::Node* node = item.node;
            if (!item.is_dirty) {
                peeled_leaves.insert(node);
                if (const BoundaryTree::Node* parent = node->parent; parent != nullptr && parent->OnHost()) {
                    bool all_children_peeled = true;
                    for (const BoundaryTree::Node* c = parent->first_child; c != nullptr; c = c->next_sibling) {
                        if (c->OnHost() && !peeled_leaves.contains(c)) {
                            all_children_peeled = false;
                            break;
                        }
                    }
                    if (all_children_peeled) {
                        try_push_leaf(parent);
                    }
                }
                continue;
            }
            bool handled_as_host_tip = false;
            if (nodeIsHostTip(*node)) {
                if (visited_tips_.insert(node).second) {
                    auto branch = resolveBranch(*node, /*include_state=*/false);
                    if (branch) {
                        handled_as_host_tip = true;
                        const CleaningFeedStatus status = sink_.FeedBranch(*branch);
                        placed |= status.placed;
                        keep_scanning = status.keep_scanning;
                    }
                } else {
                    handled_as_host_tip = true;
                }
            }
            if (!handled_as_host_tip && keep_scanning) {
                store_.ForEachBoundaryKey(CacheKey{.content_hash = node->hash}, node->tail_tokens,
                                          [&](std::size_t, const CacheKey& bkey) {
                                              if (!keep_scanning || sink_.IsChosen(bkey) ||
                                                  !IsDirtyHostKey(store_, bkey, in_flight_writes_)) {
                                                  return;
                                              }
                                              if (!checked_nodes.insert(makeDedupKey(node, bkey)).second) return;
                                              while (keep_scanning) {
                                                  auto branch = findResolvableRepairBranch(node, bkey);
                                                  if (!branch) break;
                                                  const CleaningFeedStatus status = sink_.FeedBranch(*branch);
                                                  placed |= status.placed;
                                                  keep_scanning = status.keep_scanning;
                                                  if (placed) break;
                                              }
                                          });
            }
        }

        if (placed || !keep_scanning) {
            return next_resume_cursor;
        }

        // Phase 2: fallback LRU/SLRU scan for dirty unpinned entries unreachable
        // from Phase 1 (e.g., interior pages under pinned leaves or SWA repairs).
        std::pmr::monotonic_buffer_resource scratch;
        const CacheEvictionCandidates::LocationSet empty_locations{&scratch};
        CacheEvictionCandidates candidates = CacheEvictionCandidates::ForRepairScan(store_.Groups(), host_pool_);
        seekRepairCandidates(candidates, next_resume_cursor);
        std::size_t raw_steps = 0;
        std::size_t repair_candidates = 0;
        std::optional<PrefixCacheIndex::EvictionRank> last_seen_rank;
        std::optional<PrefixCacheIndex::EvictionRank> last_completed_rank;
        std::optional<CacheEvictionCandidates::Candidate> last_candidate;
        bool hit_scan_budget = false;
        while (keep_scanning) {
            if (raw_steps >= kMaxRepairFallbackRawSteps || repair_candidates >= kMaxRepairFallbackCandidates) {
                hit_scan_budget = true;
                break;
            }
            const auto candidate =
                candidates.Next({}, empty_locations, empty_locations, [](CacheBlockLocation) { return false; });
            if (!candidate) break;
            ++raw_steps;
            const PrefixCacheIndex::EvictionRank cand_rank{
                .slru_tier = candidate->slru_tier,
                .epoch = candidate->last_access_epoch,
            };
            if (last_seen_rank && cand_rank != *last_seen_rank) {
                last_completed_rank = last_seen_rank;
            }
            last_seen_rank = cand_rank;
            last_candidate = *candidate;
            const auto& index = store_.Groups()[candidate->group_id].Index();
            const BoundaryTree::Node* node = index.BoundaryOf(host_pool_, candidate->location);
            const auto key = index.KeyOf(host_pool_, candidate->location);
            if (!key || sink_.IsChosen(*key) || in_flight_writes_.contains(*key)) continue;
            if (node == nullptr) {
                node = store_.Boundaries().Find(key->content_hash);
                if (node == nullptr) continue;
            }
            if (node->OnDisk() && disk_pool_ != nullptr && index.Contains(*disk_pool_, *key)) continue;
            if (!IsHostEntryCleanable(store_, *key)) continue;
            if (!checked_nodes.insert(makeDedupKey(node, *key)).second) continue;

            bool handled_as_host_tip = false;
            if (nodeIsHostTip(*node)) {
                ++repair_candidates;
                if (visited_tips_.insert(node).second) {
                    auto branch = resolveBranch(*node, /*include_state=*/false);
                    if (branch) {
                        handled_as_host_tip = true;
                        const CleaningFeedStatus status = sink_.FeedBranch(*branch);
                        placed |= status.placed;
                        keep_scanning = status.keep_scanning;
                    }
                } else {
                    handled_as_host_tip = true;
                }
            }
            if (!handled_as_host_tip && keep_scanning && subtreeHasRepairTip(node)) {
                ++repair_candidates;
                while (keep_scanning) {
                    auto branch = findResolvableRepairBranch(node, *key);
                    if (!branch) break;
                    const CleaningFeedStatus status = sink_.FeedBranch(*branch);
                    placed |= status.placed;
                    keep_scanning = status.keep_scanning;
                    if (placed) break;
                }
            }
        }
        repair_fallback_entries_visited_ = candidates.ScannedCandidates();
        if (!placed) {
            next_resume_cursor = computeNextResumeCursor(
                hit_scan_budget, store_.UsesSlru(), last_completed_rank, last_seen_rank, last_candidate,
                last_candidate ? candidates.IndexOrderStartGroupForRank(last_candidate->Rank()) : std::nullopt);
        }
        return next_resume_cursor;
    }

    const CacheStore& store_;
    const BlockPool& host_pool_;
    const BlockPool* disk_pool_{nullptr};
    const CleaningCandidateQuery& query_;
    const CheckpointAging& host_aging_;
    const std::unordered_set<CacheKey, CacheKeyHash>& in_flight_writes_;
    CleaningBranchSink& sink_;
    std::int32_t page_{0};
    std::int32_t expected_closed_blocks_{0};
    std::vector<std::size_t> swa_groups_;
    std::int64_t max_sink_tokens_{0};
    std::size_t repair_fallback_entries_visited_{0};
    std::unordered_map<const BoundaryTree::Node*, PrefixSummary> prefix_summaries_;
    std::unordered_map<const BoundaryTree::Node*, bool> has_disk_tip_cache_;
    std::unordered_set<const BoundaryTree::Node*> exhausted_repair_subtrees_;
    std::unordered_set<const BoundaryTree::Node*> visited_tips_;
    std::unordered_set<const BoundaryTree::Node*> failed_repair_tips_;
};

}  // namespace

bool IsHostEntryCleanable(const CacheStore& store, const CacheKey& key) {
    _assert(store.HostPool() != nullptr, "host cleanable check requires a Host pool");
    _assert(key.group_id < store.Groups().size(), "host cleanable key group id out of range");
    const auto entry = store.Groups()[key.group_id].Index().Inspect(*store.HostPool(), key);
    return entry && MetadataIsCleanable(entry->metadata);
}

bool IsDeviceEntryCleanable(const CacheStore& store, const CacheKey& key) {
    _assert(key.group_id < store.Groups().size(), "device cleanable key group id out of range");
    const auto entry = store.Groups()[key.group_id].Index().Inspect(store.DevicePool(), key);
    if (!entry || !MetadataIsCleanable(entry->metadata)) return false;
    return !store.GroupIsState(key.group_id) ||
           entry->metadata.eviction.last_access_epoch != CacheStore::kSupersededAccessEpoch;
}

bool IsDirtyHostKey(const CacheStore& store, const CacheKey& key,
                    const std::unordered_set<CacheKey, CacheKeyHash>& in_flight_writes) {
    if (store.HostPool() == nullptr || in_flight_writes.contains(key)) return false;
    _assert(key.group_id < store.Groups().size(), "dirty host key group id out of range");
    const auto& index = store.Groups()[key.group_id].Index();
    if (store.DiskPool() != nullptr && index.Contains(*store.DiskPool(), key)) return false;
    const auto entry = index.Inspect(*store.HostPool(), key);
    return entry && MetadataIsCleanable(entry->metadata);
}

CleaningScanResult VisitHostCleaningBranches(const CacheStore& store, GdsRankWorker* gds_ranker,
                                             const CleaningCandidateQuery& query, const CheckpointAging& host_aging,
                                             CleaningBranchSink& sink) {
    _assert(store.HostPool() != nullptr, "Host cleaning requires a Host pool");
    if (store.UsesGds()) {
        VisitGdsCleaningBranches(store, gds_ranker, query, sink);
        return CleaningScanResult{.next_repair_scan_resume_cursor = query.repair_scan_resume_cursor};
    }
    LruCleaningPlanner planner{store, query, host_aging, sink};
    return planner.Run();
}

}  // namespace tokenspeed
