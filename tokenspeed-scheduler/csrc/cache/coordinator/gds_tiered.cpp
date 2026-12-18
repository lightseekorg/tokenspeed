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

#include "cache/coordinator/gds_tiered.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <queue>
#include <set>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "cache/coordinator/clean_host_copies.h"
#include "cache/coordinator/eviction_candidates.h"
#include "cache/coordinator/eviction_plan.h"
#include "cache/coordinator/gds_capacity_units.h"
#include "cache/coordinator/gds_rank_worker.h"
#include "cache/coordinator/publication_preview.h"
#include "cache/coordinator/recovery_route.h"
#include "cache/coordinator/tier_eviction_planner.h"
#include "core/profile_span.h"
#include <spdlog/spdlog.h>

namespace tokenspeed {
namespace {

using KeySet = std::unordered_set<CacheKey, CacheKeyHash>;
using LocSet = std::unordered_set<CacheBlockLocation, CacheBlockLocationHash>;

struct RemovalRecord {
    TieredGdsPlan::Member member;
    std::int32_t depth_tokens{0};
    bool is_state{false};
};

struct CopyRecord {
    CacheKey key;
    std::int32_t depth_tokens{0};
    bool is_state{false};
};

struct RankedUnitGreater {
    bool operator()(const GdsRankedUnit& a, const GdsRankedUnit& b) const {
        const auto ka = std::tuple{a.ordinary, a.score, a.fresh, a.sequence, static_cast<int>(a.kind)};
        const auto kb = std::tuple{b.ordinary, b.score, b.fresh, b.sequence, static_cast<int>(b.kind)};
        if (ka != kb) return ka > kb;
        return ContentHashLess(b.hash, a.hash);
    }
};

struct HostBackedUnitGreater {
    bool operator()(const GdsRankedUnit& a, const GdsRankedUnit& b) const {
        const auto ka = std::tuple{a.ordinary, a.is_host_leaf, a.score, a.fresh, a.sequence};
        const auto kb = std::tuple{b.ordinary, b.is_host_leaf, b.score, b.fresh, b.sequence};
        if (ka != kb) return ka > kb;
        return ContentHashLess(b.hash, a.hash);
    }
};

// O(K) critical-path consumer of GdsRankWorker's immutable RankSnapshot.
// Performs zero full scans, zero DropIndex/Cover builds, and verifies live physical
// safety (unpinned, unprotected, live replica existence, live subtree exclusivity)
// before committing each victim.
class GdsAdmissionConsumer {
public:
    GdsAdmissionConsumer(const CacheStore& store, const AdmissionCandidateConstraints* constraints)
        : store_{store},
          constraints_{constraints},
          preview_{constraints ? constraints->publication.get() : nullptr},
          dev_plan_{store.DevicePool(), store.Groups()},
          dev_demand_{EmptyBlockDemands(store)},
          host_demand_{EmptyBlockDemands(store)},
          dev_units_{store.DevicePool(), store.Groups().size()} {
        if (store_.HostPool() != nullptr) {
            host_plan_.emplace(*store_.HostPool(), store_.Groups());
            host_units_.emplace(*store_.HostPool(), store_.Groups().size());
        }
        stats_.watermark = store_.Checkpoints().Watermark();
        stats_.host_watermark = store_.Checkpoints().HostWatermark();
        if (auto* ranker = store_.GdsRanker()) {
            const auto t0 = std::chrono::steady_clock::now();
            snapshot_ = ranker->CurrentSnapshot();
            snap_ns_ +=
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
        }
    }

    bool FitDevice(std::span<const BlockPlacementDemand> demand) {
        ProfileSpan profile_span{"GdsConsumer::FitDevice"};
        dev_demand_.assign(demand.begin(), demand.end());
        if (dev_plan_.Fits(dev_demand_)) {
            return true;
        }

        auto run_snapshot = [&]() -> bool {
            if (!snapshot_) return false;
            std::int64_t shortfall = dev_plan_.ParentShortfall(dev_demand_);
            std::size_t removals_at_check = dev_removals_.size();

            auto check_fit = [&]() -> bool {
                if (dev_removals_.size() - removals_at_check <
                    static_cast<std::size_t>(std::max<std::int64_t>(1, shortfall))) {
                    return false;
                }
                shortfall = dev_plan_.ParentShortfall(dev_demand_);
                removals_at_check = dev_removals_.size();
                return shortfall == 0;
            };

            // 1. Evict Device orphans first (free — zero checkpoints lost).
            while (dev_orphan_cursor_ < snapshot_->device_orphans.size()) {
                const ContentHash& hash = snapshot_->device_orphans[dev_orphan_cursor_++];
                if (const auto* node = store_.Boundaries().Find(hash)) {
                    if (liveAnySubtreeCkpts(*node) == 0) {
                        evictNodeOrphanBlocks(*node);
                        if (check_fit()) return true;
                    }
                }
            }
            if (dev_plan_.Fits(dev_demand_)) return true;

            // 2. Unified replica-aware Device priority queue (kHostBacked / kDiskBacked / kUnbacked)
            // merged with O(log K) promoted parent leaves.
            while (auto unit_opt = popNextDeviceUnit()) {
                GdsRankedUnit unit = std::move(*unit_opt);
                if (dropped_ckpts_.contains(unit.hash)) continue;
                const auto* node = store_.Boundaries().Find(unit.hash);
                if (!node) continue;

                // Apply PublicationPreview adjustment if an unpublished preview checkpoint
                // splits this checkpoint's exclusive prefix.
                adjustForPreview(unit, *node);

                if (unit.kind == GdsActionKind::kHostBacked || unit.kind == GdsActionKind::kDiskBacked) {
                    if (consumeBackedUnit(unit, *node)) {
                        if (check_fit()) return true;
                    }
                } else {
                    if (consumeUnbackedUnit(unit, *node)) {
                        if (check_fit()) return true;
                    }
                }
            }
            return dev_plan_.Fits(dev_demand_);
        };

        if (run_snapshot()) {
            return true;
        }

        // Deterministic cold-start / turnover sync: if the round-start snapshot exhausted before
        // fitting and there are pending mutations, sync once and consume newly ranked units.
        if (auto* ranker = store_.GdsRanker(); ranker && ranker->HasPendingEvents()) {
            const auto t0 = std::chrono::steady_clock::now();
            snapshot_ = ranker->SyncAndSnapshot();
            sync_ns_ +=
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
            ++sync_retries_;
            dev_orphan_cursor_ = 0;
            dev_ranked_cursor_ = 0;
            host_orphan_cursor_ = 0;
            host_backed_cursor_ = 0;
            clean_victim_cursor_ = 0;
            staged_clean_window_.clear();
            staged_clean_cursor_ = 0;
            active_host_backed_.reset();
            host_ranked_cursor_ = 0;
            promoted_dev_ = {};
            promoted_host_backed_ = {};
            promoted_host_ = {};
            if (run_snapshot()) {
                return true;
            }
        }

        // Rare physical capacity fallback (e.g., held State checkpoints whose unowned KV must be
        // reclaimed, or extreme fragmentation where Host migration failed).
        if (fitDeviceCapacityFallback()) {
            return true;
        }
        return false;
    }

    bool AddHostRows(std::span<const std::uint32_t> groups, std::span<const std::int32_t> buckets, bool allow_loss) {
        if (!host_plan_) return false;

        for (std::size_t i = 0; i < groups.size(); ++i) {
            ++host_demand_[groups[i]].blocks_by_bucket[static_cast<std::size_t>(buckets[i])];
        }
        if (host_plan_->Fits(host_demand_)) {
            return true;
        }

        HostUndoMark mark = markHostState();
        if (fundHost(allow_loss, /*incoming_score=*/std::nullopt, /*incoming_fresh=*/false,
                     /*incoming_hash=*/nullptr)) {
            return true;
        }
        rollbackHostState(mark);
        for (std::size_t i = 0; i < groups.size(); ++i) {
            --host_demand_[groups[i]].blocks_by_bucket[static_cast<std::size_t>(buckets[i])];
        }
        return false;
    }

    // Host rows the caller could not place, reported in the finished plan's stats.
    void CountHostCopyRejections(std::uint64_t rejections) { stats_.host_copy_rejections = rejections; }

    std::shared_ptr<const TieredGdsPlan> Finish(bool has_host_tier) {
        ProfileSpan profile_span{"GdsConsumer::Finish"};
        auto result = std::make_shared<TieredGdsPlan>();

        // O(K log K) sort using pre-recorded depth/is_state — zero hash lookups!
        auto member_cmp = [](const RemovalRecord& a, const RemovalRecord& b) {
            return std::tuple{-a.depth_tokens, !a.is_state, a.member.group, a.member.location.lcm_block_id,
                              a.member.location.slot_index} < std::tuple{-b.depth_tokens, !b.is_state, b.member.group,
                                                                         b.member.location.lcm_block_id,
                                                                         b.member.location.slot_index};
        };
        std::sort(dev_removals_.begin(), dev_removals_.end(), member_cmp);
        result->device_removals.reserve(dev_removals_.size());
        for (auto& rec : dev_removals_) result->device_removals.push_back(std::move(rec.member));

        if (has_host_tier) {
            minimizeLosslessHostRemovals();
            std::sort(host_removals_.begin(), host_removals_.end(), member_cmp);
            result->host_removals.reserve(host_removals_.size());
            for (auto& rec : host_removals_) result->host_removals.push_back(std::move(rec.member));

            std::sort(host_copies_.begin(), host_copies_.end(), [](const CopyRecord& a, const CopyRecord& b) {
                const auto ka = std::tuple{-a.depth_tokens, !a.is_state, a.key.group_id};
                const auto kb = std::tuple{-b.depth_tokens, !b.is_state, b.key.group_id};
                if (ka != kb) return ka < kb;
                if (a.key.content_hash != b.key.content_hash)
                    return ContentHashLess(a.key.content_hash, b.key.content_hash);
                return a.key.page_offset < b.key.page_offset;
            });
            result->host_copies.reserve(host_copies_.size());
            for (auto& rec : host_copies_) result->host_copies.push_back(std::move(rec.key));

            result->host_kept.reserve(host_kept_log_.size());
            for (const auto& key : host_kept_log_) {
                if (!host_copy_set_.contains(key) && !host_removed_keys_.contains(key) &&
                    store_.Groups()[key.group_id].Index().Contains(*store_.HostPool(), key)) {
                    result->host_kept.push_back(key);
                }
            }
        }

        result->losses = std::move(losses_);
        result->fresh_rejections = std::move(fresh_rejections_);
        result->stats = stats_;
        result->trace = std::move(trace_);
        result->stats.committed_plans = 1;
        const auto finished_at = std::chrono::steady_clock::now();
        result->stats.planning_nanoseconds =
            std::chrono::duration_cast<std::chrono::nanoseconds>(finished_at - started_).count();
        result->stats.device_copies_released = result->device_removals.size();
        result->stats.host_copies_reserved = result->host_copies.size();
        const double total_ms = static_cast<double>(result->stats.planning_nanoseconds) / 1e6;
        if (total_ms >= 15.0) {
            static std::atomic<std::int64_t> last_log_sec{0};
            const auto now_sec =
                std::chrono::duration_cast<std::chrono::seconds>(finished_at.time_since_epoch()).count();
            std::int64_t prev = last_log_sec.load(std::memory_order_relaxed);
            if (now_sec - prev >= 10 && last_log_sec.compare_exchange_strong(prev, now_sec)) {
                spdlog::debug(
                    "[GDS slow plan] total={:.2f}ms snap={:.2f}ms sync={:.2f}ms (retries={}) host_fund={:.2f}ms "
                    "dev_rem={} host_rem={} host_cp={} host_clean={} dev_ranked={} host_backed={} host_ranked={}",
                    total_ms, static_cast<double>(snap_ns_) / 1e6, static_cast<double>(sync_ns_) / 1e6, sync_retries_,
                    static_cast<double>(host_fund_ns_) / 1e6, result->device_removals.size(),
                    result->host_removals.size(), result->host_copies.size(), result->stats.host_clean_copies_released,
                    snapshot_ ? snapshot_->device_ranked.size() : 0,
                    snapshot_ ? snapshot_->host_backed_ranked.size() : 0,
                    snapshot_ ? snapshot_->host_ranked.size() : 0);
            }
        }
        return result;
    }

private:
    struct LosslessHostSet {
        std::size_t first{0};
        std::size_t count{0};
        bool is_clean_copy{false};
        // Non-zero when this set belongs to a contiguous leaf-to-root kHostDiskBacked KV suffix:
        // minimizeLosslessHostRemovals() walks shallowest-to-deepest and stops restoring deeper
        // pages of the same chain once a shallower page must remain removed (prevents prefix holes).
        std::uint32_t chain_id{0};
    };

    enum class PlanCkptState : std::uint8_t {
        kLive = 0,
        kHostCleared = 1,   // Host copy released losslessly (route survives on Disk/Device)
        kLowerCleared = 2,  // Host evicted while Device State still survives
        kDropped = 3,       // Logically dropped across all tiers
    };

    struct SubtreeCkptDelta {
        std::int32_t any{0};
        std::int32_t lower{0};
        std::int32_t host{0};
    };

    struct CkptStateUndoEntry {
        const BoundaryTree::Node* node{nullptr};
        PlanCkptState prev{PlanCkptState::kLive};
    };

    // Tracks an in-progress kHostDiskBacked unit whose State or deepest clean KV pages already
    // satisfied an earlier segment demand so subsequent segments resume its remaining clean pages
    // before popping a new unit or spilling into logical Host eviction (A02).
    struct ActiveHostBackedUnit {
        GdsRankedUnit unit;
        const BoundaryTree::Node* leaf_node{nullptr};
        const BoundaryTree::Node* next_kv_node{nullptr};
        const BoundaryTree::Node* prev_kv_node{nullptr};
        bool leaf{false};
        std::uint32_t chain_id{0};
    };

    void minimizeLosslessHostRemovals() {
        if (!host_plan_ || lossless_host_sets_.empty() || host_removals_.empty()) return;
        std::vector<std::uint8_t> cancelled(host_removals_.size(), 0);
        std::unordered_set<std::uint32_t> blocked_chains;
        bool any_cancelled = false;
        for (auto it = lossless_host_sets_.rbegin(); it != lossless_host_sets_.rend(); ++it) {
            if (it->count == 0 || it->first + it->count > host_removals_.size()) continue;
            if (it->chain_id != 0 && blocked_chains.contains(it->chain_id)) continue;
            for (std::size_t i = 0; i < it->count; ++i) {
                const auto& rec = host_removals_[it->first + i];
                host_plan_->Restore(rec.member.group, rec.member.location);
            }
            if (host_plan_->Fits(host_demand_)) {
                any_cancelled = true;
                for (std::size_t i = 0; i < it->count; ++i) {
                    const auto& rec = host_removals_[it->first + i];
                    cancelled[it->first + i] = 1;
                    host_removed_locs_.erase(rec.member.location);
                    if (rec.member.key) host_removed_keys_.erase(*rec.member.key);
                }
                if (it->is_clean_copy && stats_.host_clean_copies_released >= it->count) {
                    stats_.host_clean_copies_released -= it->count;
                }
            } else {
                for (std::size_t i = 0; i < it->count; ++i) {
                    const auto& rec = host_removals_[it->first + i];
                    host_plan_->Remove(rec.member.group, rec.member.location);
                }
                if (it->chain_id != 0) {
                    blocked_chains.insert(it->chain_id);
                }
            }
        }
        if (any_cancelled) {
            std::size_t write = 0;
            for (std::size_t i = 0; i < host_removals_.size(); ++i) {
                if (!cancelled[i]) {
                    if (write != i) host_removals_[write] = std::move(host_removals_[i]);
                    ++write;
                }
            }
            host_removals_.resize(write);
        }
        lossless_host_sets_.clear();
    }

    struct CleanCandidate {
        std::int32_t depth{0};
        ContentHash hash{};
        std::vector<std::tuple<std::uint32_t, CacheBlockLocation, CacheKey, std::int32_t>> members;
    };

    struct HostUndoMark {
        std::size_t host_removals_size{0};
        std::size_t lossless_host_sets_size{0};
        std::size_t host_copies_size{0};
        std::size_t losses_size{0};
        std::size_t fresh_rejections_size{0};
        std::size_t host_kept_added_size{0};
        std::size_t ckpt_state_log_size{0};
        std::size_t host_orphan_cursor{0};
        std::size_t host_backed_cursor{0};
        std::size_t clean_victim_cursor{0};
        std::vector<CleanCandidate> staged_clean_window;
        std::size_t staged_clean_cursor{0};
        std::size_t host_ranked_cursor{0};
        std::size_t trace_size{0};
        std::uint32_t next_clean_chain_id{1};
        std::optional<ActiveHostBackedUnit> active_host_backed;
        std::priority_queue<GdsRankedUnit, std::vector<GdsRankedUnit>, HostBackedUnitGreater> promoted_host_backed;
        std::priority_queue<GdsRankedUnit, std::vector<GdsRankedUnit>, RankedUnitGreater> promoted_host;
        GdsEvictionStats stats;
    };

    HostUndoMark markHostState() const {
        return HostUndoMark{
            .host_removals_size = host_removals_.size(),
            .lossless_host_sets_size = lossless_host_sets_.size(),
            .host_copies_size = host_copies_.size(),
            .losses_size = losses_.size(),
            .fresh_rejections_size = fresh_rejections_.size(),
            .host_kept_added_size = host_kept_log_.size(),
            .ckpt_state_log_size = ckpt_state_undo_log_.size(),
            .host_orphan_cursor = host_orphan_cursor_,
            .host_backed_cursor = host_backed_cursor_,
            .clean_victim_cursor = clean_victim_cursor_,
            .staged_clean_window = staged_clean_window_,
            .staged_clean_cursor = staged_clean_cursor_,
            .host_ranked_cursor = host_ranked_cursor_,
            .trace_size = trace_.size(),
            .next_clean_chain_id = next_clean_chain_id_,
            .active_host_backed = active_host_backed_,
            .promoted_host_backed = promoted_host_backed_,
            .promoted_host = promoted_host_,
            .stats = stats_,
        };
    }

    void rollbackHostState(const HostUndoMark& mark) {
        while (host_removals_.size() > mark.host_removals_size) {
            const auto& rec = host_removals_.back();
            host_plan_->Restore(rec.member.group, rec.member.location);
            host_removed_locs_.erase(rec.member.location);
            if (rec.member.key) host_removed_keys_.erase(*rec.member.key);
            host_removals_.pop_back();
        }
        lossless_host_sets_.resize(mark.lossless_host_sets_size);
        while (host_copies_.size() > mark.host_copies_size) {
            const auto& key = host_copies_.back().key;
            host_copy_set_.erase(key);
            if (auto loc = store_.LocationOf(store_.DevicePool(), key.group_id, key)) {
                const auto bucket = store_.Groups()[key.group_id].Allocator().BucketOf(*loc);
                --host_demand_[key.group_id].blocks_by_bucket[static_cast<std::size_t>(bucket)];
            }
            host_copies_.pop_back();
        }
        while (host_kept_log_.size() > mark.host_kept_added_size) {
            host_kept_set_.erase(host_kept_log_.back());
            host_kept_log_.pop_back();
        }
        while (ckpt_state_undo_log_.size() > mark.ckpt_state_log_size) {
            const CkptStateUndoEntry entry = ckpt_state_undo_log_.back();
            ckpt_state_undo_log_.pop_back();
            const PlanCkptState cur = ckptState(*entry.node);
            if (cur == PlanCkptState::kDropped && entry.prev != PlanCkptState::kDropped) {
                dropped_ckpts_.erase(entry.node->hash);
            }
            if (entry.prev == PlanCkptState::kLive) {
                ckpt_plan_state_.erase(entry.node);
            } else {
                ckpt_plan_state_[entry.node] = entry.prev;
            }
            const SubtreeCkptDelta prev_c = ckptContrib(*entry.node, entry.prev);
            const SubtreeCkptDelta cur_c = ckptContrib(*entry.node, cur);
            const SubtreeCkptDelta restore_d{prev_c.any - cur_c.any, prev_c.lower - cur_c.lower,
                                             prev_c.host - cur_c.host};
            if (restore_d.any != 0 || restore_d.lower != 0 || restore_d.host != 0) {
                for (const auto* anc = entry.node; anc != nullptr; anc = anc->parent) {
                    auto& d = ckpt_subtree_delta_[anc];
                    d.any -= restore_d.any;
                    d.lower -= restore_d.lower;
                    d.host -= restore_d.host;
                }
            }
        }
        losses_.resize(mark.losses_size);
        while (fresh_rejections_.size() > mark.fresh_rejections_size) {
            fresh_rejection_set_.erase(fresh_rejections_.back());
            fresh_rejections_.pop_back();
        }
        host_orphan_cursor_ = mark.host_orphan_cursor;
        host_backed_cursor_ = mark.host_backed_cursor;
        clean_victim_cursor_ = mark.clean_victim_cursor;
        staged_clean_window_ = mark.staged_clean_window;
        staged_clean_cursor_ = mark.staged_clean_cursor;
        host_ranked_cursor_ = mark.host_ranked_cursor;
        trace_.resize(mark.trace_size);
        next_clean_chain_id_ = mark.next_clean_chain_id;
        active_host_backed_ = mark.active_host_backed;
        promoted_host_backed_ = mark.promoted_host_backed;
        promoted_host_ = mark.promoted_host;
        stats_ = mark.stats;
    }

    bool isDevProtected(CacheBlockLocation loc) const noexcept {
        return constraints_ != nullptr && constraints_->protected_locations.contains(loc);
    }
    bool isHostProtected(CacheBlockLocation loc) const noexcept {
        return constraints_ != nullptr && constraints_->host_protected_locations.contains(loc);
    }
    bool isDevReclaim(CacheBlockLocation loc) const noexcept {
        return constraints_ != nullptr && constraints_->request_reclaim_locations.contains(loc);
    }

    PlanCkptState ckptState(const BoundaryTree::Node& node) const noexcept {
        const auto it = ckpt_plan_state_.find(&node);
        return it == ckpt_plan_state_.end() ? PlanCkptState::kLive : it->second;
    }

    SubtreeCkptDelta ckptContrib(const BoundaryTree::Node& node, PlanCkptState st) const noexcept {
        const std::int32_t has_host = node.HasCheckpoint(BoundaryTree::kHost) ? 1 : 0;
        const std::int32_t has_lower = (has_host || node.HasCheckpoint(BoundaryTree::kDisk)) ? 1 : 0;
        const std::int32_t has_any = (has_lower || node.HasCheckpoint(BoundaryTree::kDevice)) ? 1 : 0;
        switch (st) {
            case PlanCkptState::kLive:
                return {has_any, has_lower, has_host};
            case PlanCkptState::kHostCleared:
                return {has_any, has_lower, 0};
            case PlanCkptState::kLowerCleared:
                return {has_any, 0, 0};
            case PlanCkptState::kDropped:
                return {0, 0, 0};
        }
        return {0, 0, 0};
    }

    // Single monotonic state-transition driver for all checkpoint subtree counters (any/lower/host).
    // Guarantees every Host clear / Device drop updates all three dimensions consistently with O(depth)
    // propagation and a single rollback log entry.
    void transitionCkpt(const BoundaryTree::Node& node, PlanCkptState target) {
        const PlanCkptState cur = ckptState(node);
        if (static_cast<std::uint8_t>(target) <= static_cast<std::uint8_t>(cur)) return;
        ckpt_state_undo_log_.push_back(CkptStateUndoEntry{&node, cur});
        ckpt_plan_state_[&node] = target;
        if (target == PlanCkptState::kDropped) {
            dropped_ckpts_.insert(node.hash);
        }
        const SubtreeCkptDelta before = ckptContrib(node, cur);
        const SubtreeCkptDelta after = ckptContrib(node, target);
        const SubtreeCkptDelta removed{before.any - after.any, before.lower - after.lower, before.host - after.host};
        if (removed.any != 0 || removed.lower != 0 || removed.host != 0) {
            for (const auto* anc = &node; anc != nullptr; anc = anc->parent) {
                auto& d = ckpt_subtree_delta_[anc];
                d.any += removed.any;
                d.lower += removed.lower;
                d.host += removed.host;
            }
        }
    }

    std::int32_t liveAnySubtreeCkpts(const BoundaryTree::Node& node) const noexcept {
        const auto it = ckpt_subtree_delta_.find(&node);
        const std::int32_t dropped = it == ckpt_subtree_delta_.end() ? 0 : it->second.any;
        return std::max<std::int32_t>(0, node.AnyTierCheckpointsInSubtree() - dropped);
    }

    bool hasLiveCheckpointAt(const BoundaryTree::Node& node) const noexcept {
        if (ckptState(node) == PlanCkptState::kDropped) return false;
        return node.HasCheckpoint(BoundaryTree::kDevice) || node.HasCheckpoint(BoundaryTree::kHost) ||
               node.HasCheckpoint(BoundaryTree::kDisk);
    }

    bool isLiveDevNode(const BoundaryTree::Node& node) const noexcept {
        return node.IsDeviceCheckpointNode() && !dev_cleared_nodes_.contains(&node);
    }

    std::int32_t liveDevNodesInSubtree(const BoundaryTree::Node& node) const noexcept {
        const auto it = dev_cleared_subtree_delta_.find(&node);
        const std::int32_t cleared = it == dev_cleared_subtree_delta_.end() ? 0 : it->second;
        return std::max<std::int32_t>(0, node.DeviceCheckpointNodesInSubtree() - cleared);
    }

    // True iff no strict descendant of `node` still holds any live Device entry needed by any checkpoint.
    bool isDeviceLeaf(const BoundaryTree::Node& node) const noexcept {
        return (liveDevNodesInSubtree(node) - (isLiveDevNode(node) ? 1 : 0)) == 0;
    }

    // True iff walking upward from `prev_child` to `parent` stays within this checkpoint's exclusive
    // Device segment (stops at any ancestor checkpoint boundary or sibling branch still holding Device blocks).
    bool canWalkDeviceParent(const BoundaryTree::Node& parent, const BoundaryTree::Node& prev_child) const noexcept {
        if (hasLiveCheckpointAt(parent)) return false;
        const std::int32_t other_dev =
            liveDevNodesInSubtree(parent) - (isLiveDevNode(parent) ? 1 : 0) - liveDevNodesInSubtree(prev_child);
        return other_dev <= 0;
    }

    void markDevNodeCleared(const BoundaryTree::Node& node) {
        if (!node.IsDeviceCheckpointNode()) return;
        if (!dev_cleared_nodes_.insert(&node).second) return;
        for (const auto* anc = &node; anc != nullptr; anc = anc->parent) {
            ++dev_cleared_subtree_delta_[anc];
        }
    }

    // Propagates a bottom-up chain of newly cleared Device boundary nodes to all ancestors
    // in ONE O(depth) walk instead of O(cleared_pages * depth).
    void flushClearedDevChain(const std::vector<const BoundaryTree::Node*>& cleared_bottom_up) {
        if (cleared_bottom_up.empty()) return;
        if (dev_cleared_subtree_delta_.empty()) {
            dev_cleared_subtree_delta_.reserve(4096);
        }
        std::int32_t acc = 0;
        const BoundaryTree::Node* cur = cleared_bottom_up.front();
        std::size_t idx = 0;
        while (cur != nullptr && idx < cleared_bottom_up.size()) {
            if (cur == cleared_bottom_up[idx]) {
                ++acc;
                ++idx;
            }
            dev_cleared_subtree_delta_[cur] += acc;
            cur = cur->parent;
        }
        for (; cur != nullptr; cur = cur->parent) {
            dev_cleared_subtree_delta_[cur] += acc;
        }
        // Defensive fallback for any cleared node not lying on the first bottom-up chain.
        for (; idx < cleared_bottom_up.size(); ++idx) {
            for (const auto* anc = cleared_bottom_up[idx]; anc != nullptr; anc = anc->parent) {
                ++dev_cleared_subtree_delta_[anc];
            }
        }
    }

    std::int32_t liveLowerSubtreeCkpts(const BoundaryTree::Node& node) const noexcept {
        const auto it = ckpt_subtree_delta_.find(&node);
        const std::int32_t dropped = it == ckpt_subtree_delta_.end() ? 0 : it->second.lower;
        return std::max<std::int32_t>(0, node.LowerTierCheckpointsInSubtree() - dropped);
    }

    std::int32_t liveHostSubtreeCkpts(const BoundaryTree::Node& node) const noexcept {
        const auto it = ckpt_subtree_delta_.find(&node);
        const std::int32_t cleared = it == ckpt_subtree_delta_.end() ? 0 : it->second.host;
        return std::max<std::int32_t>(0, node.checkpoint_boundaries_in_subtree[BoundaryTree::kHost] - cleared);
    }

    bool isHostCleared(const BoundaryTree::Node& node) const noexcept {
        return static_cast<std::uint8_t>(ckptState(node)) >= static_cast<std::uint8_t>(PlanCkptState::kHostCleared);
    }

    bool hasLiveHostCheckpointAt(const BoundaryTree::Node& node) const noexcept {
        if (isHostCleared(node)) return false;
        return node.HasCheckpoint(BoundaryTree::kHost);
    }

    bool isHostLeaf(const BoundaryTree::Node& node) const noexcept {
        return (liveHostSubtreeCkpts(node) - (hasLiveHostCheckpointAt(node) ? 1 : 0)) == 0;
    }

    bool canWalkHostParent(const BoundaryTree::Node& parent, const BoundaryTree::Node& prev_child) const noexcept {
        if (hasLiveHostCheckpointAt(parent)) return false;
        const std::int32_t other_host =
            liveHostSubtreeCkpts(parent) - (hasLiveHostCheckpointAt(parent) ? 1 : 0) - liveHostSubtreeCkpts(prev_child);
        return other_host <= 0;
    }

    void markCheckpointHostCleared(const BoundaryTree::Node& node) {
        transitionCkpt(node, PlanCkptState::kHostCleared);
    }

    void markCheckpointLowerCleared(const BoundaryTree::Node& node) {
        transitionCkpt(node, PlanCkptState::kLowerCleared);
    }

    void markCheckpointDropped(const BoundaryTree::Node& node) { transitionCkpt(node, PlanCkptState::kDropped); }

    void markCheckpointDevReleased(const BoundaryTree::Node& node) { dev_released_ckpts_.insert(node.hash); }

    bool hasLiveHostOrPromise(const CacheKey& key) const {
        if (store_.HostPool() == nullptr) return false;
        if (host_copy_set_.contains(key) || store_.HasReservedHostKey(key)) return true;
        if (host_removed_keys_.contains(key)) return false;
        return store_.Groups()[key.group_id].Index().Contains(*store_.HostPool(), key);
    }

    bool hasLiveDisk(const CacheKey& key) const {
        if (store_.DiskPool() == nullptr) return false;
        return store_.Groups()[key.group_id].Index().Contains(*store_.DiskPool(), key);
    }

    bool hasLiveHostOrDisk(const CacheKey& key) const { return hasLiveHostOrPromise(key) || hasLiveDisk(key); }

    bool isStateHeldOnDevice(const BoundaryTree::Node& node) const {
        if (preview_ && preview_->Holds(node.hash)) return true;
        for (std::size_t g = 0; g < store_.Groups().size(); ++g) {
            if (!store_.GroupIsState(g)) continue;
            const CacheKey key{.group_id = static_cast<std::uint32_t>(g), .content_hash = node.hash};
            const auto entry = store_.Groups()[g].Index().Inspect(store_.DevicePool(), key);
            if (entry && (entry->pinned || isDevProtected(entry->location))) return true;
        }
        return false;
    }

    bool isStateHeldOnHost(const BoundaryTree::Node& node) const {
        if (!store_.HostPool()) return false;
        if (preview_ && preview_->Holds(node.hash)) return true;
        for (std::size_t g = 0; g < store_.Groups().size(); ++g) {
            if (!store_.GroupIsState(g)) continue;
            const CacheKey key{.group_id = static_cast<std::uint32_t>(g), .content_hash = node.hash};
            if (store_.HasReservedHostKey(key) || host_copy_set_.contains(key) || host_kept_set_.contains(key)) {
                return true;
            }
            const auto entry = store_.Groups()[g].Index().Inspect(*store_.HostPool(), key);
            if (entry && (entry->pinned || isHostProtected(entry->location))) return true;
        }
        return false;
    }

    bool hasCompleteHostOrPromiseState(const BoundaryTree::Node& node) const {
        if (!store_.HostPool()) return false;
        for (std::size_t g = 0; g < store_.Groups().size(); ++g) {
            if (!store_.GroupIsState(g)) continue;
            const CacheKey key{.group_id = static_cast<std::uint32_t>(g), .content_hash = node.hash};
            if (!hasLiveHostOrPromise(key)) return false;
        }
        return true;
    }

    bool hasCompleteDiskState(const BoundaryTree::Node& node) const {
        if (!store_.DiskPool()) return false;
        for (std::size_t g = 0; g < store_.Groups().size(); ++g) {
            if (!store_.GroupIsState(g)) continue;
            const CacheKey key{.group_id = static_cast<std::uint32_t>(g), .content_hash = node.hash};
            if (!hasLiveDisk(key)) return false;
        }
        return true;
    }

    bool hasCompleteLowerState(const BoundaryTree::Node& node) const {
        if (!store_.HostPool() && !store_.DiskPool()) return false;
        for (std::size_t g = 0; g < store_.Groups().size(); ++g) {
            if (!store_.GroupIsState(g)) continue;
            const CacheKey key{.group_id = static_cast<std::uint32_t>(g), .content_hash = node.hash};
            if (!hasLiveHostOrDisk(key)) return false;
        }
        return true;
    }

    bool addDeviceRemoval(std::uint32_t group, CacheBlockLocation loc, std::optional<CacheKey> key,
                          std::int32_t depth_tokens, const BoundaryTree::Node* known_node = nullptr,
                          std::vector<const BoundaryTree::Node*>* deferred_cleared = nullptr) {
        if (dev_removals_.empty()) {
            dev_removed_locs_.reserve(4096);
            dev_removals_.reserve(4096);
            dev_removed_count_by_node_.reserve(1024);
        }
        if (!dev_removed_locs_.insert(loc).second) return false;
        dev_plan_.Remove(group, loc);
        const BoundaryTree::Node* node = known_node;
        if (!node && key) {
            node = store_.Boundaries().Find(key->content_hash);
        }
        dev_removals_.push_back(RemovalRecord{
            .member = TieredGdsPlan::Member{group, loc, std::move(key), isDevReclaim(loc)},
            .depth_tokens = depth_tokens,
            .is_state = store_.GroupIsState(group),
        });
        if (node) {
            const std::int32_t removed = ++dev_removed_count_by_node_[node];
            if (removed >= node->Entries(BoundaryTree::kDevice)) {
                if (deferred_cleared != nullptr) {
                    if (node->IsDeviceCheckpointNode() && dev_cleared_nodes_.insert(node).second) {
                        deferred_cleared->push_back(node);
                    }
                } else {
                    markDevNodeCleared(*node);
                }
            }
        }
        return true;
    }

    bool addHostRemoval(std::uint32_t group, CacheBlockLocation loc, const CacheKey& key, std::int32_t depth_tokens) {
        if (host_kept_set_.contains(key)) return false;
        if (host_removals_.empty()) {
            host_removed_locs_.reserve(512);
            host_removed_keys_.reserve(512);
            host_removals_.reserve(512);
        }
        if (!host_removed_locs_.insert(loc).second) return false;
        host_removed_keys_.insert(key);
        host_plan_->Remove(group, loc);
        host_removals_.push_back(RemovalRecord{
            .member = TieredGdsPlan::Member{group, loc, key, false},
            .depth_tokens = depth_tokens,
            .is_state = store_.GroupIsState(group),
        });
        return true;
    }

    struct CollectedBlock {
        std::uint32_t group{0};
        CacheBlockLocation loc{};
        CacheKey key{};
    };

    template <typename Heap, typename Greater>
    static std::optional<GdsRankedUnit> popMergedUnit(const std::vector<GdsRankedUnit>* ranked, std::size_t& cursor,
                                                      Heap& promoted, Greater greater) {
        const bool has_snap = ranked != nullptr && cursor < ranked->size();
        const bool has_prom = !promoted.empty();
        if (!has_snap && !has_prom) return std::nullopt;
        if (!has_prom) return (*ranked)[cursor++];
        if (!has_snap) {
            auto u = promoted.top();
            promoted.pop();
            return u;
        }
        const auto& s = (*ranked)[cursor];
        const auto& p = promoted.top();
        if (greater(s, p)) {
            auto u = p;
            promoted.pop();
            return u;
        }
        return (*ranked)[cursor++];
    }

    static GdsRankedUnit makePromotedUnit(const GdsRankSnapshot::CkptMeta& meta, GdsActionKind kind, double benefit,
                                          double size_blocks, double score, std::int32_t depth_tokens) {
        return GdsRankedUnit{
            .kind = kind,
            .hash = meta.hash,
            .parent_hash = meta.parent_hash,
            .ordinary = true,
            .fresh = meta.fresh,
            .device_ready = meta.device_ready,
            .mixed_tier = !meta.device_ready,
            .tokens = meta.tokens,
            .fallback_tokens = meta.fallback_tokens,
            .sequence = meta.sequence,
            .stamp = meta.stamp,
            .host_stamp = meta.host_stamp,
            .benefit = benefit,
            .size_blocks = size_blocks,
            .score = score,
            .depth_tokens = depth_tokens,
        };
    }

    // Visits live, not-yet-removed blocks on `p` in `pool` (State-only, KV-only, or both).
    // Returns false and stops early as soon as `on_entry` returns false.
    template <typename Fn>
    bool visitBoundaryBlocks(const BoundaryTree::Node& p, const BlockPool& pool, const LocSet& removed_locs,
                             bool only_state, bool include_state, Fn&& on_entry) const {
        bool ok = true;
        CacheKey boundary{.content_hash = p.hash};
        store_.ForEachBoundaryKey(boundary, p.tail_tokens, [&](std::size_t g, const CacheKey& key) {
            if (!ok) return;
            const bool is_st = store_.GroupIsState(g);
            if (only_state ? !is_st : (!include_state && is_st)) return;
            const auto entry = store_.Groups()[g].Index().Inspect(pool, key);
            if (!entry || removed_locs.contains(entry->location)) return;
            if (!on_entry(static_cast<std::uint32_t>(g), key, *entry, is_st)) ok = false;
        });
        return ok;
    }

    bool hasCompleteDeviceState(const BoundaryTree::Node& node) const {
        for (std::size_t g = 0; g < store_.Groups().size(); ++g) {
            if (!store_.GroupIsState(g)) continue;
            const CacheKey key{.group_id = static_cast<std::uint32_t>(g), .content_hash = node.hash};
            const auto e = store_.Groups()[g].Index().Inspect(store_.DevicePool(), key);
            if (!e || dev_removed_locs_.contains(e->location)) return false;
        }
        return true;
    }

    bool collectHostStateBlocks(const BoundaryTree::Node& node, bool require_disk, bool abort_on_blocked,
                                bool& state_remains, std::vector<CollectedBlock>* out,
                                std::int64_t* out_units = nullptr) const {
        if (!store_.HostPool()) return true;
        for (std::size_t g = 0; g < store_.Groups().size(); ++g) {
            if (!store_.GroupIsState(g)) continue;
            const CacheKey key{.group_id = static_cast<std::uint32_t>(g), .content_hash = node.hash};
            const auto entry = store_.Groups()[g].Index().Inspect(*store_.HostPool(), key);
            if (!entry || host_removed_locs_.contains(entry->location)) continue;
            if (entry->pinned || isHostProtected(entry->location) || host_kept_set_.contains(key) ||
                (require_disk && !hasLiveDisk(key))) {
                state_remains = true;
                if (abort_on_blocked) return false;
                continue;
            }
            if (out) out->push_back(CollectedBlock{static_cast<std::uint32_t>(g), entry->location, key});
            if (out_units) *out_units += host_units_->Weight(static_cast<std::uint32_t>(g));
        }
        return true;
    }

    bool collectHostCleanKvPage(const BoundaryTree::Node& p, std::vector<CollectedBlock>* out,
                                std::int64_t* out_units = nullptr) const {
        if (out) out->clear();
        if (p.PendingHostStores() > 0) {
            bool has_unbacked_promise = false;
            CacheKey boundary{.content_hash = p.hash};
            store_.ForEachBoundaryKey(boundary, p.tail_tokens, [&](std::size_t g, const CacheKey& key) {
                if (has_unbacked_promise || store_.GroupIsState(g)) return;
                if (store_.HasReservedHostKey(key) && !hasLiveDisk(key)) has_unbacked_promise = true;
            });
            if (has_unbacked_promise) return false;
        }
        return visitBoundaryBlocks(p, *store_.HostPool(), host_removed_locs_, /*only_state=*/false,
                                   /*include_state=*/false,
                                   [&](std::uint32_t g, const CacheKey& key, const auto& entry, bool) {
                                       if (entry.pinned || isHostProtected(entry.location) ||
                                           host_kept_set_.contains(key) || !hasLiveDisk(key)) {
                                           return false;
                                       }
                                       if (out) out->push_back(CollectedBlock{g, entry.location, key});
                                       if (out_units) *out_units += host_units_->Weight(g);
                                       return true;
                                   });
    }

    void evictNodeOrphanBlocks(const BoundaryTree::Node& node) {
        visitBoundaryBlocks(node, store_.DevicePool(), dev_removed_locs_, /*only_state=*/false, /*include_state=*/true,
                            [&](std::uint32_t g, const CacheKey& key, const auto& entry, bool) {
                                if (!entry.pinned && !isDevProtected(entry.location) &&
                                    addDeviceRemoval(g, entry.location, key, node.boundary_tokens, &node)) {
                                    ++stats_.orphan_blocks;
                                }
                                return true;
                            });
    }

    void evictHostNodeOrphanBlocks(const BoundaryTree::Node& node) {
        if (!store_.HostPool()) return;
        visitBoundaryBlocks(
            node, *store_.HostPool(), host_removed_locs_, /*only_state=*/false, /*include_state=*/true,
            [&](std::uint32_t g, const CacheKey& key, const auto& entry, bool) {
                if (!host_kept_set_.contains(key) && !entry.pinned && !isHostProtected(entry.location)) {
                    addHostRemoval(g, entry.location, key, node.boundary_tokens);
                }
                return true;
            });
    }

    std::optional<GdsRankedUnit> popNextDeviceUnit() {
        return popMergedUnit(snapshot_ ? &snapshot_->device_ranked : nullptr, dev_ranked_cursor_, promoted_dev_,
                             RankedUnitGreater{});
    }

    std::optional<double> peekNextOrdinaryDeviceScore() const {
        std::optional<double> best;
        if (snapshot_) {
            for (std::size_t i = dev_ranked_cursor_; i < snapshot_->device_ranked.size(); ++i) {
                const auto& u = snapshot_->device_ranked[i];
                if (!u.ordinary || dropped_ckpts_.contains(u.hash)) continue;
                if (const auto* node = store_.Boundaries().Find(u.hash); node && !isStateHeldOnDevice(*node)) {
                    best = u.score;
                    break;
                }
            }
        }
        if (!promoted_dev_.empty()) {
            const auto& p = promoted_dev_.top();
            if (p.ordinary && !dropped_ckpts_.contains(p.hash)) {
                if (!best || p.score < *best) best = p.score;
            }
        }
        return best;
    }

    void adjustForPreview(GdsRankedUnit& unit, const BoundaryTree::Node& node) const {
        if (!preview_ || unit.kind != GdsActionKind::kUnbacked) return;
        // If an unpublished preview point lies strictly between unit.fallback_tokens and unit.tokens
        // along this branch (detected via protected_locations stopping the KV walk), adjust fallback & size.
        std::int32_t protected_tokens = unit.fallback_tokens;
        std::int64_t live_units = 0;
        if (liveAnySubtreeCkpts(node) <= 1) {
            for (const auto* p = &node; p != nullptr && liveAnySubtreeCkpts(*p) <= 1; p = p->parent) {
                if (p->Entries(BoundaryTree::kDevice) == 0) continue;
                bool any_protected_kv = false;
                visitBoundaryBlocks(*p, store_.DevicePool(), dev_removed_locs_, /*only_state=*/false,
                                    /*include_state=*/(p == &node),
                                    [&](std::uint32_t g, const CacheKey&, const auto& entry, bool is_st) {
                                        if (entry.pinned || isDevProtected(entry.location)) {
                                            if (!is_st) any_protected_kv = true;
                                            return true;
                                        }
                                        live_units += dev_units_.Weight(g);
                                        return true;
                                    });
                if (any_protected_kv && p != &node) {
                    protected_tokens = std::max(protected_tokens, p->boundary_tokens);
                    break;
                }
            }
        }
        if (protected_tokens > unit.fallback_tokens && live_units > 0 && unit.kind == GdsActionKind::kUnbacked) {
            unit.fallback_tokens = protected_tokens;
            unit.benefit = store_.EvictionConfig().prefill_cost->Between(protected_tokens, unit.tokens);
            unit.size_blocks = dev_units_.Blocks(live_units);
            unit.score = unit.stamp + unit.benefit / unit.size_blocks;
        }
    }

    // Releases ONLY backed Device blocks (State if all State groups are backed, plus deepest
    // contiguous exclusive KV suffix where every KV block on each page is backed), stopping as
    // soon as dev_demand_ fits to avoid unnecessary eviction of hot KV pages.
    bool consumeBackedUnit(const GdsRankedUnit& unit, const BoundaryTree::Node& node) {
        const bool allow_disk = (unit.kind == GdsActionKind::kDiskBacked);
        auto key_backed = [&](const CacheKey& key) -> bool {
            return allow_disk ? hasLiveHostOrDisk(key) : hasLiveHostOrPromise(key);
        };
        const bool state_backed = allow_disk ? hasCompleteLowerState(node) : hasCompleteHostOrPromiseState(node);
        if (!state_backed) return false;

        std::size_t removed_now = 0;
        std::vector<const BoundaryTree::Node*> deferred_cleared;
        // 1. Release backed Device State blocks first.
        bool dev_state_remains = false;
        visitBoundaryBlocks(
            node, store_.DevicePool(), dev_removed_locs_, /*only_state=*/true, /*include_state=*/true,
            [&](std::uint32_t g, const CacheKey& key, const auto& entry, bool) {
                if (entry.pinned || isDevProtected(entry.location)) {
                    dev_state_remains = true;
                } else if (addDeviceRemoval(g, entry.location, key, node.boundary_tokens, &node, &deferred_cleared)) {
                    ++removed_now;
                }
                return true;
            });

        // Stop immediately if releasing the State block(s) already satisfied demand!
        if (removed_now > 0 && dev_plan_.Fits(dev_demand_)) {
            flushClearedDevChain(deferred_cleared);
            if (unit.ordinary)
                ++stats_.evicted_units;
            else
                ++stats_.demoted_units;
            return true;
        }

        // 2. If no Device State remains on this checkpoint and it has no remaining Device-bearing
        // descendant nodes, release the deepest contiguous Host/Disk-backed suffix of its
        // exclusive Device KV pages, stopping as soon as dev_demand_ fits.
        bool reached_parent_ckpt = false;
        if (!dev_state_remains && isDeviceLeaf(node)) {
            std::int64_t shortfall = dev_plan_.ParentShortfall(dev_demand_);
            std::size_t removals_at_check = dev_removals_.size();
            const BoundaryTree::Node* p = &node;
            const BoundaryTree::Node* prev = nullptr;
            bool stopped_early = false;
            std::vector<CollectedBlock> page_blocks;
            for (; p != nullptr; prev = p, p = p->parent) {
                if (prev != nullptr && !canWalkDeviceParent(*p, *prev)) break;
                if (p->Entries(BoundaryTree::kDevice) == 0) continue;
                page_blocks.clear();
                const bool page_safe = visitBoundaryBlocks(
                    *p, store_.DevicePool(), dev_removed_locs_, /*only_state=*/false, /*include_state=*/false,
                    [&](std::uint32_t g, const CacheKey& key, const auto& entry, bool) {
                        if (entry.pinned || isDevProtected(entry.location) || !key_backed(key)) return false;
                        page_blocks.push_back(CollectedBlock{g, entry.location, key});
                        return true;
                    });
                if (!page_safe) {
                    stopped_early = true;
                    break;
                }
                for (auto& blk : page_blocks) {
                    if (addDeviceRemoval(blk.group, blk.loc, std::move(blk.key), p->boundary_tokens, p,
                                         &deferred_cleared)) {
                        ++removed_now;
                    }
                }
                if (dev_removals_.size() - removals_at_check >=
                    static_cast<std::size_t>(std::max<std::int64_t>(1, shortfall))) {
                    shortfall = dev_plan_.ParentShortfall(dev_demand_);
                    removals_at_check = dev_removals_.size();
                    if (shortfall == 0) {
                        stopped_early = true;
                        break;
                    }
                }
            }
            // If we released all Device KV up to the parent checkpoint boundary without hitting an
            // unbacked/pinned page, this checkpoint's entire suffix is now off Device!
            if (!stopped_early) {
                reached_parent_ckpt = true;
            }
        }

        flushClearedDevChain(deferred_cleared);
        if (removed_now == 0) return false;
        if (unit.ordinary)
            ++stats_.evicted_units;
        else
            ++stats_.demoted_units;
        ObserveGdsScore(
            trace_, {unit.hash, CacheTier::kDevice,
                     unit.ordinary ? GdsScoreObservation::Cause::kEviction : GdsScoreObservation::Cause::kDemotion,
                     unit.tokens, unit.fallback_tokens, unit.stamp, unit.size_blocks, unit.score, stats_.watermark});
        // If this checkpoint is now completely backed off Device, unlock its parent's backed suffix!
        if (!dev_state_remains && reached_parent_ckpt) {
            markCheckpointDevReleased(node);
            maybePromoteParentOnDevice(unit);
        }
        return true;
    }

    // Consumes an unbacked Device checkpoint: tries minimal deepest-first WB migration to Host
    // first (when WB enabled and checkpoint is ordinary/non-demoted); falls back to logical drop
    // if Host rejects or WB off.
    bool consumeUnbackedUnit(const GdsRankedUnit& unit, const BoundaryTree::Node& node) {
        if (isStateHeldOnDevice(node)) return false;

        // Collect all live unpinned, unprotected exclusive Device blocks of this checkpoint
        // in deepest-first, State-first order.
        struct DevItem {
            std::uint32_t group;
            CacheBlockLocation loc;
            CacheKey key;
            const BoundaryTree::Node* bnode;
            std::int32_t depth;
            bool is_state;
            bool copyable;
            bool demoted;
            bool strict_exclusive;
        };
        std::vector<DevItem> items;
        bool any_undemoted = false;
        bool all_copyable = true;

        std::vector<DevItem> page_items;
        auto collect_dev_page = [&](const BoundaryTree::Node& p, bool only_state, bool strict_exclusive,
                                    bool abort_on_blocked) -> bool {
            page_items.clear();
            bool page_any_undemoted = false;
            bool page_all_copyable = true;
            const bool page_safe = visitBoundaryBlocks(
                p, store_.DevicePool(), dev_removed_locs_, only_state, /*include_state=*/only_state,
                [&](std::uint32_t g, const CacheKey& key, const auto& entry, bool is_st) {
                    if (entry.pinned || isDevProtected(entry.location)) return !abort_on_blocked;
                    const bool dem =
                        entry.metadata.demoted || (entry.metadata.session && entry.metadata.session->demoted);
                    const bool sup = entry.metadata.eviction.last_access_epoch == CacheStore::kSupersededAccessEpoch;
                    if (!dem) page_any_undemoted = true;
                    if (dem || sup) page_all_copyable = false;
                    page_items.push_back(DevItem{
                        .group = g,
                        .loc = entry.location,
                        .key = key,
                        .bnode = &p,
                        .depth = p.boundary_tokens,
                        .is_state = is_st,
                        .copyable = !dem && !sup,
                        .demoted = dem,
                        .strict_exclusive = strict_exclusive,
                    });
                    return true;
                });
            if (!page_safe) return false;
            if (page_any_undemoted) any_undemoted = true;
            if (!page_all_copyable) all_copyable = false;
            items.insert(items.end(), std::make_move_iterator(page_items.begin()),
                         std::make_move_iterator(page_items.end()));
            return true;
        };

        // Own State blocks at `node` first.
        collect_dev_page(node, /*only_state=*/true, /*strict_exclusive=*/true, /*abort_on_blocked=*/false);

        // Exclusive Device KV pages deepest-first if `node` has no remaining Device-bearing descendants.
        // Buffer each page so a pinned/protected block on any KV group discards the entire page and stops
        // immediately (preserving the Host-suffix invariant across all KV groups on the page).
        const bool is_dev_leaf = isDeviceLeaf(node);
        bool reached_parent_ckpt = false;
        if (is_dev_leaf) {
            const BoundaryTree::Node* prev = nullptr;
            bool stopped_early = false;
            for (const BoundaryTree::Node* p = &node; p != nullptr; prev = p, p = p->parent) {
                if (prev != nullptr && !canWalkDeviceParent(*p, *prev)) break;
                if (p->Entries(BoundaryTree::kDevice) == 0) continue;
                if (!collect_dev_page(*p, /*only_state=*/false, /*strict_exclusive=*/liveAnySubtreeCkpts(*p) <= 1,
                                      /*abort_on_blocked=*/true)) {
                    stopped_early = true;
                    break;
                }
            }
            if (!stopped_early) reached_parent_ckpt = true;
        }

        if (items.empty()) return false;

        const bool already_backed_lower = hasCompleteLowerState(node);

        // 1. Try Write-Back Migration to Host for ONLY the minimal deepest-first suffix of `items`
        // required to satisfy dev_demand_ (preserving Host-suffix invariant without over-migrating!).
        bool migrated_to_host = false;
        bool attempted_wb_host = false;
        bool rejected_by_host = false;
        bool rejected_by_host_fresh = false;
        double rejected_incoming_host_score = 0.0;
        std::size_t wb_count = items.size();

        if (store_.WritesBackEvictions() && store_.HostPool() != nullptr && any_undemoted && all_copyable &&
            unit.ordinary) {
            // Find minimal deepest-first page/state boundary count `wb_count` needed to satisfy demand.
            // Fast path: if parent shortfall exceeds items.size(), we know all items are needed.
            std::int64_t shortfall = dev_plan_.ParentShortfall(dev_demand_);
            if (shortfall > static_cast<std::int64_t>(items.size())) {
                wb_count = items.size();
            } else {
                wb_count = 0;
                std::size_t i = 0;
                std::vector<std::pair<std::uint32_t, CacheBlockLocation>> trial_removed;
                std::size_t trial_at_check = 0;
                while (i < items.size()) {
                    const std::int32_t cur_depth = items[i].depth;
                    const bool cur_state = items[i].is_state;
                    while (i < items.size() && items[i].depth == cur_depth && items[i].is_state == cur_state) {
                        dev_plan_.Remove(items[i].group, items[i].loc);
                        trial_removed.emplace_back(items[i].group, items[i].loc);
                        ++i;
                    }
                    wb_count = i;
                    if (trial_removed.size() - trial_at_check >=
                        static_cast<std::size_t>(std::max<std::int64_t>(1, shortfall))) {
                        shortfall = dev_plan_.ParentShortfall(dev_demand_);
                        trial_at_check = trial_removed.size();
                        if (shortfall == 0) break;
                    }
                }
                for (auto it = trial_removed.rbegin(); it != trial_removed.rend(); ++it) {
                    dev_plan_.Restore(it->first, it->second);
                }
            }

            struct NeededCopy {
                CopyRecord rec;
                CacheBlockLocation dev_loc;
            };
            std::vector<NeededCopy> needed_copies;
            std::vector<CacheKey> needed_kept;
            std::int64_t host_copy_units = 0;
            bool migration_valid = true;

            // Ensure every State group of `node` is preserved on a lower tier (Host, Promise, Disk,
            // or copied from Device). A State group already published on Disk does NOT need a Device copy!
            for (std::size_t g = 0; g < store_.Groups().size(); ++g) {
                if (!store_.GroupIsState(g)) continue;
                const CacheKey key{.group_id = static_cast<std::uint32_t>(g), .content_hash = node.hash};
                if (host_copy_set_.contains(key) || store_.HasReservedHostKey(key)) {
                    continue;
                }
                if (!host_removed_keys_.contains(key) && store_.Groups()[g].Index().Contains(*store_.HostPool(), key)) {
                    needed_kept.push_back(key);
                    continue;
                }
                if (hasLiveDisk(key)) {
                    continue;
                }
                const auto dev_entry = store_.Groups()[g].Index().Inspect(store_.DevicePool(), key);
                if (!dev_entry || dev_entry->metadata.demoted ||
                    (dev_entry->metadata.session && dev_entry->metadata.session->demoted) ||
                    dev_entry->metadata.eviction.last_access_epoch == CacheStore::kSupersededAccessEpoch) {
                    migration_valid = false;
                    break;
                }
                needed_copies.push_back(NeededCopy{CopyRecord{key, node.boundary_tokens, true}, dev_entry->location});
                host_copy_units += host_units_->Weight(static_cast<std::uint32_t>(g));
            }

            // Every removed KV block in items[0..wb_count) that is not yet on Host/Promise/Disk must be copied.
            if (migration_valid) {
                needed_copies.reserve(needed_copies.size() + wb_count);
                for (std::size_t k = 0; k < wb_count; ++k) {
                    const auto& item = items[k];
                    if (item.is_state) continue;
                    if (host_copy_set_.contains(item.key) || store_.HasReservedHostKey(item.key)) {
                        continue;
                    }
                    if (!host_removed_keys_.contains(item.key) &&
                        store_.Groups()[item.group].Index().Contains(*store_.HostPool(), item.key)) {
                        needed_kept.push_back(item.key);
                        continue;
                    }
                    if (hasLiveDisk(item.key)) {
                        continue;
                    }
                    needed_copies.push_back(NeededCopy{CopyRecord{item.key, item.depth, false}, item.loc});
                    host_copy_units += host_units_->Weight(item.group);
                }
            }

            if (migration_valid && !needed_copies.empty()) {
                HostUndoMark mark = markHostState();
                for (auto& k : needed_kept) {
                    if (host_kept_set_.insert(k).second) host_kept_log_.push_back(std::move(k));
                }
                for (auto& nc : needed_copies) {
                    if (!host_copy_set_.insert(nc.rec.key).second) continue;
                    const auto bucket = store_.Groups()[nc.rec.key.group_id].Allocator().BucketOf(nc.dev_loc);
                    ++host_demand_[nc.rec.key.group_id].blocks_by_bucket[static_cast<std::size_t>(bucket)];
                    host_copies_.push_back(std::move(nc.rec));
                }

                if (migration_valid) {
                    attempted_wb_host = true;
                    const double incoming_host_size = host_units_->Blocks(host_copy_units);
                    const double incoming_host_score =
                        incoming_host_size > 0.0 ? (unit.host_stamp + unit.benefit / incoming_host_size) : 0.0;
                    bool funded = host_plan_->Fits(host_demand_);
                    bool host_beat_incoming = false;
                    if (!funded) {
                        funded = fundHost(/*allow_loss=*/true, incoming_host_score, unit.fresh, &unit.hash,
                                          &host_beat_incoming);
                    }
                    if (funded) {
                        migrated_to_host = true;
                    } else {
                        rejected_by_host = host_beat_incoming;
                        rejected_by_host_fresh = host_beat_incoming && unit.fresh;
                        rejected_incoming_host_score = incoming_host_score;
                        rollbackHostState(mark);
                    }
                } else {
                    rollbackHostState(mark);
                }
            } else if (migration_valid && needed_copies.empty() && already_backed_lower) {
                migrated_to_host = true;
            }
        }

        if (migrated_to_host) {
            std::vector<const BoundaryTree::Node*> deferred_cleared;
            for (std::size_t k = 0; k < wb_count; ++k) {
                addDeviceRemoval(items[k].group, items[k].loc, std::move(items[k].key), items[k].depth, items[k].bnode,
                                 &deferred_cleared);
            }
            flushClearedDevChain(deferred_cleared);
            if (any_undemoted)
                ++stats_.evicted_units;
            else
                ++stats_.demoted_units;
            ObserveGdsScore(trace_, {unit.hash, CacheTier::kDevice, GdsScoreObservation::Cause::kEviction, unit.tokens,
                                     unit.fallback_tokens, unit.stamp, unit.size_blocks, unit.score, stats_.watermark});
            if (is_dev_leaf && reached_parent_ckpt && wb_count == items.size()) {
                markCheckpointDevReleased(node);
                maybePromoteParentOnDevice(unit);
            }
            return true;
        }

        // 2. Logical drop (WB disabled, demoted, or Host rejected/exhausted migration).
        // Never logically drop KV blocks shared with surviving lower-tier descendants/siblings
        // (strict_exclusive == false); only own State blocks and strictly exclusive KV pages may
        // be discarded without copying to Host.
        bool drop_any_undemoted = false;
        std::vector<DevItem> drop_items;
        drop_items.reserve(items.size());
        for (auto& item : items) {
            if (!item.is_state && !item.strict_exclusive) continue;
            if (!item.demoted) drop_any_undemoted = true;
            drop_items.push_back(std::move(item));
        }
        if (drop_items.empty()) return false;

        // Check whether dropping `drop_items` actually breaks the checkpoint's route (any removed block
        // lacking a live Host/Disk replica breaks the route even if its State was on Host!).
        bool route_broken = !hasCompleteLowerState(node);
        std::vector<const BoundaryTree::Node*> deferred_cleared;
        for (auto& item : drop_items) {
            if (!route_broken && !hasLiveHostOrDisk(item.key)) {
                route_broken = true;
            }
            addDeviceRemoval(item.group, item.loc, std::move(item.key), item.depth, item.bnode, &deferred_cleared);
        }
        flushClearedDevChain(deferred_cleared);

        if (route_broken) {
            markCheckpointDropped(node);
            losses_.push_back(unit.hash);

            const bool ordinary = drop_any_undemoted && unit.ordinary;
            const auto next_ord = peekNextOrdinaryDeviceScore();
            const bool rejected =
                rejected_by_host_fresh || (unit.fresh && ordinary && next_ord.has_value() && unit.score < *next_ord);
            if (rejected) {
                if (fresh_rejection_set_.insert(unit.hash).second) {
                    fresh_rejections_.push_back(unit.hash);
                }
                ++stats_.logical_rejections;
                ++stats_.retention_rejections;
            } else {
                ++stats_.logical_evictions;
                if (ordinary) {
                    ++stats_.evicted_units;
                    if (rejected_by_host || attempted_wb_host) {
                        const double h_score = rejected_by_host ? rejected_incoming_host_score : unit.score;
                        stats_.host_watermark = std::max(stats_.host_watermark, h_score);
                    } else {
                        stats_.watermark = std::max(stats_.watermark, unit.score);
                    }
                } else {
                    ++stats_.demoted_units;
                }
            }
            if (unit.mixed_tier) ++stats_.mixed_tier_units;
            ObserveGdsScore(trace_,
                            {unit.hash, (rejected_by_host || attempted_wb_host) ? CacheTier::kHost : CacheTier::kDevice,
                             rejected   ? GdsScoreObservation::Cause::kRejection
                             : ordinary ? GdsScoreObservation::Cause::kEviction
                                        : GdsScoreObservation::Cause::kDemotion,
                             unit.tokens, unit.fallback_tokens,
                             (rejected_by_host || attempted_wb_host) ? unit.host_stamp : unit.stamp, unit.size_blocks,
                             rejected_by_host ? rejected_incoming_host_score : unit.score,
                             (rejected_by_host || attempted_wb_host) ? stats_.host_watermark : stats_.watermark});

            if (store_.HostPool() != nullptr && !isStateHeldOnHost(node)) {
                // `node` was already removed from `liveLowerSubtreeCkpts` by `markCheckpointDropped(node)`
                // (or was Device-only and never counted), so only 0 remaining lower-tier checkpoints is exclusive.
                evictCheckpointExclusiveHostBlocks(node, /*max_allowed_lower=*/0);
            }
            maybePromoteParentOnDevice(unit);
        } else {
            if (drop_any_undemoted)
                ++stats_.evicted_units;
            else
                ++stats_.demoted_units;
        }
        return true;
    }

    void evictCheckpointExclusiveHostBlocks(const BoundaryTree::Node& node, std::int32_t max_allowed_lower) {
        if (!store_.HostPool()) return;
        std::vector<CollectedBlock> state_blocks;
        bool ignored_remains = false;
        collectHostStateBlocks(node, /*require_disk=*/false, /*abort_on_blocked=*/false, ignored_remains,
                               &state_blocks);
        for (const auto& blk : state_blocks) addHostRemoval(blk.group, blk.loc, blk.key, node.boundary_tokens);
        if (liveLowerSubtreeCkpts(node) <= max_allowed_lower) {
            for (const auto* p = &node; p != nullptr && liveLowerSubtreeCkpts(*p) <= max_allowed_lower; p = p->parent) {
                if (p->Entries(BoundaryTree::kHost) == 0) continue;
                visitBoundaryBlocks(*p, *store_.HostPool(), host_removed_locs_, /*only_state=*/false,
                                    /*include_state=*/false,
                                    [&](std::uint32_t g, const CacheKey& key, const auto& entry, bool) {
                                        if (!entry.pinned && !isHostProtected(entry.location)) {
                                            addHostRemoval(g, entry.location, key, p->boundary_tokens);
                                        }
                                        return true;
                                    });
            }
        }
    }

    // When dropping or backing-off a leaf exposes its parent checkpoint as a new Device leaf,
    // compute the parent's updated exclusive leaf score in O(segment_pages) and push to promoted_dev_.
    void maybePromoteParentOnDevice(const GdsRankedUnit& dropped_unit) {
        if (!snapshot_ || !dropped_unit.parent_hash) return;
        const ContentHash& phash = *dropped_unit.parent_hash;
        if (dropped_ckpts_.contains(phash) || dev_released_ckpts_.contains(phash)) return;
        const auto* pnode = store_.Boundaries().Find(phash);
        if (!pnode || !isDeviceLeaf(*pnode)) return;
        const auto mit = snapshot_->ckpt_meta.find(phash);
        if (mit == snapshot_->ckpt_meta.end()) return;
        const auto& meta = mit->second;

        const bool is_strict_leaf = (liveAnySubtreeCkpts(*pnode) <= 1);
        std::int64_t total_units = 0;
        std::int64_t hb_units = 0;
        bool hb_open = store_.HostPool() != nullptr && hasCompleteHostOrPromiseState(*pnode);
        const BoundaryTree::Node* prev = nullptr;
        for (const auto* p = pnode; p != nullptr; prev = p, p = p->parent) {
            if (prev != nullptr && !canWalkDeviceParent(*p, *prev)) break;
            if (p->Entries(BoundaryTree::kDevice) == 0) continue;
            bool page_hb = hb_open;
            std::int64_t page_units = 0;
            visitBoundaryBlocks(*p, store_.DevicePool(), dev_removed_locs_, /*only_state=*/false,
                                /*include_state=*/(p == pnode),
                                [&](std::uint32_t g, const CacheKey& key, const auto& entry, bool is_st) {
                                    if (entry.pinned || isDevProtected(entry.location)) return true;
                                    page_units += dev_units_.Weight(g);
                                    if (!is_st && page_hb && !hasLiveHostOrPromise(key)) page_hb = false;
                                    return true;
                                });
            total_units += page_units;
            if (page_hb)
                hb_units += page_units;
            else
                hb_open = false;
        }
        if (hb_units > 0) {
            const double sz = dev_units_.Blocks(hb_units);
            const double eff = meta.benefit / store_.EvictionConfig().host_cost_divisor;
            promoted_dev_.push(makePromotedUnit(meta, GdsActionKind::kHostBacked, eff, sz, meta.stamp + eff / sz,
                                                pnode->boundary_tokens));
        }
        const std::int64_t rem = total_units - hb_units;
        if ((is_strict_leaf || store_.WritesBackEvictions()) && rem > 0) {
            const double sz = dev_units_.Blocks(rem);
            promoted_dev_.push(makePromotedUnit(meta, GdsActionKind::kUnbacked, meta.benefit, sz,
                                                meta.stamp + meta.benefit / sz, pnode->boundary_tokens));
        }
    }

    const HostCopyVictim* nextDiskCleanVictim() {
        if (clean_victim_cursor_ < clean_victims_.size()) {
            return &clean_victims_[clean_victim_cursor_++];
        }
        if (clean_cursor_exhausted_) return nullptr;
        if (!host_disk_clean_cursor_) {
            host_disk_clean_cursor_ = std::make_unique<HostCopyCursor>(store_, /*disk_clean_only=*/true);
        }
        auto next = host_disk_clean_cursor_->Next();
        if (!next) {
            clean_cursor_exhausted_ = true;
            return nullptr;
        }
        clean_victims_.push_back(std::move(*next));
        return &clean_victims_[clean_victim_cursor_++];
    }

    std::optional<GdsRankedUnit> popNextHostBackedUnit() {
        return popMergedUnit(snapshot_ ? &snapshot_->host_backed_ranked : nullptr, host_backed_cursor_,
                             promoted_host_backed_, HostBackedUnitGreater{});
    }

    void maybePromoteParentOnHostBacked(const GdsRankedUnit& cleared_unit) {
        if (!snapshot_ || !cleared_unit.parent_hash || !store_.HostPool() || !store_.DiskPool()) return;
        const ContentHash& phash = *cleared_unit.parent_hash;
        if (dropped_ckpts_.contains(phash)) return;
        const auto* pnode = store_.Boundaries().Find(phash);
        if (!pnode || isHostCleared(*pnode) || !isHostLeaf(*pnode)) return;
        const auto mit = snapshot_->ckpt_meta.find(phash);
        if (mit == snapshot_->ckpt_meta.end()) return;
        const auto& meta = mit->second;

        std::int64_t hdb_units = 0;
        if (hasCompleteDiskState(*pnode)) {
            bool ignored_remains = false;
            collectHostStateBlocks(*pnode, /*require_disk=*/false, /*abort_on_blocked=*/false, ignored_remains,
                                   /*out=*/nullptr, &hdb_units);
            const BoundaryTree::Node* prev = nullptr;
            for (const auto* p = pnode; p != nullptr; prev = p, p = p->parent) {
                if (prev != nullptr && !canWalkHostParent(*p, *prev)) break;
                if (p->Entries(BoundaryTree::kHost) == 0) continue;
                std::int64_t page_units = 0;
                if (!collectHostCleanKvPage(*p, /*out=*/nullptr, &page_units)) break;
                hdb_units += page_units;
            }
        }

        if (hdb_units > 0) {
            const double sz = host_units_->Blocks(hdb_units);
            promoted_host_backed_.push(makePromotedUnit(meta, GdsActionKind::kHostDiskBacked, meta.benefit, sz,
                                                        meta.host_stamp + meta.benefit / sz, pnode->boundary_tokens));
        }
    }

    std::optional<GdsRankedUnit> popNextHostUnit() {
        return popMergedUnit(snapshot_ ? &snapshot_->host_ranked : nullptr, host_ranked_cursor_, promoted_host_,
                             RankedUnitGreater{});
    }

    // Funds host_demand_ using host_unused (dead orphans, then Device duplicates) ->
    // host_clean (Disk-backed) -> host_ranked.
    // When called from WB Device migration, `incoming_score` enforces economic admission:
    // never evict a higher-score ordinary Host checkpoint to admit a cheaper incoming migration.
    bool fundHost(bool allow_loss, std::optional<double> incoming_score, bool incoming_fresh,
                  const ContentHash* incoming_hash, bool* host_beat_incoming = nullptr) {
        if (!host_plan_) return false;
        if (host_plan_->Fits(host_demand_)) return true;
        if (!snapshot_) return false;
        const auto fund_t0 = std::chrono::steady_clock::now();
        struct FundTimer {
            std::chrono::steady_clock::time_point t0;
            std::uint64_t& acc;
            ~FundTimer() {
                acc += static_cast<std::uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0)
                        .count());
            }
        } fund_timer{fund_t0, host_fund_ns_};

        std::int64_t shortfall = host_plan_->ParentShortfall(host_demand_);
        std::size_t removals_at_check = host_removals_.size();
        auto check_fit = [&]() -> bool {
            if (host_removals_.size() - removals_at_check <
                static_cast<std::size_t>(std::max<std::int64_t>(1, shortfall))) {
                return false;
            }
            shortfall = host_plan_->ParentShortfall(host_demand_);
            removals_at_check = host_removals_.size();
            return shortfall == 0;
        };

        auto is_on_device_unremoved = [&](std::size_t g, const CacheKey& key) -> bool {
            const auto dev_e = store_.Groups()[g].Index().Inspect(store_.DevicePool(), key);
            return dev_e.has_value() && !dev_removed_locs_.contains(dev_e->location);
        };

        // 1. Free unused Host blocks: dead orphans first, then redundant Device-backed Host duplicates.
        while (host_orphan_cursor_ < snapshot_->host_unused.size()) {
            const auto& u = snapshot_->host_unused[host_orphan_cursor_++];
            const auto* node = store_.Boundaries().Find(u.hash);
            if (!node || node->Entries(BoundaryTree::kHost) == 0) continue;
            const bool is_state_entry = (u.group_id == GdsRankSnapshot::kAllGroups - 1);
            if (u.dead_orphan) {
                const std::int32_t live_ckpts = liveAnySubtreeCkpts(*node);
                if (live_ckpts > 0) {
                    // Never evict an interior KV page whose subtree now holds a live checkpoint
                    // (e.g. published after the snapshot was built). Only allow reclaiming a
                    // broken leaf checkpoint itself when snapshot meta confirms !available.
                    const bool self_only = (live_ckpts == 1) && (node->HasCheckpoint(BoundaryTree::kDevice) ||
                                                                 node->HasCheckpoint(BoundaryTree::kHost) ||
                                                                 node->HasCheckpoint(BoundaryTree::kDisk));
                    if (!self_only) continue;
                    const auto mit = snapshot_->ckpt_meta.find(node->hash);
                    if (mit == snapshot_->ckpt_meta.end() || mit->second.available) continue;
                }
            } else if (node->Entries(BoundaryTree::kDevice) == 0 || dev_cleared_nodes_.contains(node)) {
                // Redundant Device duplicate is already off Device; skip without hashing all groups.
                continue;
            }

            // For non-dead State duplicates, verify all State groups at `node` still live on Device.
            if (!u.dead_orphan && is_state_entry && !hasCompleteDeviceState(*node)) continue;

            CacheKey boundary{.content_hash = node->hash};
            bool fitted = false;
            const std::size_t before_state = host_removals_.size();
            store_.ForEachBoundaryKey(boundary, node->tail_tokens, [&](std::size_t g, const CacheKey& key) {
                if (fitted) return;
                if (store_.GroupIsState(g) != is_state_entry) return;
                if (host_kept_set_.contains(key)) return;
                const auto entry = store_.Groups()[g].Index().Inspect(*store_.HostPool(), key);
                if (!entry || entry->pinned || isHostProtected(entry->location) ||
                    host_removed_locs_.contains(entry->location))
                    return;
                // For non-dead KV duplicates, verify the exact block still lives on Device.
                if (!u.dead_orphan && !is_state_entry && !is_on_device_unremoved(g, key)) return;
                const std::size_t pos = host_removals_.size();
                if (addHostRemoval(static_cast<std::uint32_t>(g), entry->location, key, node->boundary_tokens)) {
                    if (!is_state_entry) {
                        lossless_host_sets_.push_back(LosslessHostSet{pos, 1, /*is_clean_copy=*/false});
                    }
                    if (check_fit()) fitted = true;
                }
            });
            if (is_state_entry && host_removals_.size() > before_state) {
                lossless_host_sets_.push_back(
                    LosslessHostSet{before_state, host_removals_.size() - before_state, /*is_clean_copy=*/false});
            }
            if (fitted) return true;
        }
        if (host_plan_->Fits(host_demand_)) return true;

        // 2a. Deepest-first lossless Disk-backed Host offloading (kHostDiskBacked): superseded
        // interior checkpoints (is_host_leaf == false) first, then active frontier leaves by GDS score.
        // Supports resumable page-by-page draining across multi-segment Host allocations (A02) and
        // tags each suffix chain so minimizeLosslessHostRemovals() never punches shallow holes (P2-2).
        if (store_.DiskPool() != nullptr) {
            auto drain_active_host_backed = [&]() -> bool {
                if (!active_host_backed_.has_value()) return false;
                auto active = *active_host_backed_;
                const BoundaryTree::Node* leaf_node = active.leaf_node;
                if (!leaf_node || dropped_ckpts_.contains(active.unit.hash)) {
                    active_host_backed_.reset();
                    return false;
                }
                const BoundaryTree::Node* p = active.next_kv_node;
                const BoundaryTree::Node* prev = active.prev_kv_node;
                bool stopped_early = false;
                std::vector<CollectedBlock> page_blocks;
                for (; p != nullptr; prev = p, p = p->parent) {
                    if (prev != nullptr && !canWalkHostParent(*p, *prev)) break;
                    if (p->Entries(BoundaryTree::kHost) == 0) continue;
                    if (!collectHostCleanKvPage(*p, &page_blocks)) {
                        stopped_early = true;
                        break;
                    }
                    if (!page_blocks.empty()) {
                        const std::size_t first_idx = host_removals_.size();
                        for (const auto& blk : page_blocks) {
                            if (addHostRemoval(blk.group, blk.loc, blk.key, p->boundary_tokens)) {
                                ++stats_.host_clean_copies_released;
                            }
                        }
                        const std::size_t added = host_removals_.size() - first_idx;
                        if (added > 0) {
                            lossless_host_sets_.push_back(
                                LosslessHostSet{first_idx, added, /*is_clean_copy=*/true, active.chain_id});
                            if (check_fit()) {
                                active_host_backed_->next_kv_node = p->parent;
                                active_host_backed_->prev_kv_node = p;
                                return true;
                            }
                        }
                    }
                }
                const GdsRankedUnit done_unit = active.unit;
                active_host_backed_.reset();
                if (!stopped_early) {
                    if (leaf_node->HasCheckpoint(BoundaryTree::kHost)) markCheckpointHostCleared(*leaf_node);
                    maybePromoteParentOnHostBacked(done_unit);
                }
                return false;
            };

            if (drain_active_host_backed()) return true;

            while (auto unit_opt = popNextHostBackedUnit()) {
                const GdsRankedUnit unit = std::move(*unit_opt);
                if (dropped_ckpts_.contains(unit.hash)) continue;
                const auto* node = store_.Boundaries().Find(unit.hash);
                if (!node || isHostCleared(*node)) continue;

                const bool has_host_state = node->HasCheckpoint(BoundaryTree::kHost);
                const bool leaf = isHostLeaf(*node);
                if (!has_host_state && !leaf) continue;

                bool host_state_remains = node->PendingCheckpointStores() > 0;
                if (has_host_state) {
                    if (hasCompleteDiskState(*node)) {
                        std::vector<CollectedBlock> state_batch;
                        const bool all_state_removable = collectHostStateBlocks(
                            *node, /*require_disk=*/true, /*abort_on_blocked=*/true, host_state_remains, &state_batch);
                        if (all_state_removable && !state_batch.empty()) {
                            const std::size_t first_idx = host_removals_.size();
                            for (const auto& blk : state_batch) {
                                if (addHostRemoval(blk.group, blk.loc, blk.key, node->boundary_tokens)) {
                                    ++stats_.host_clean_copies_released;
                                }
                            }
                            const std::size_t added = host_removals_.size() - first_idx;
                            if (added > 0) {
                                lossless_host_sets_.push_back(
                                    LosslessHostSet{first_idx, added, /*is_clean_copy=*/true, /*chain_id=*/0});
                                if (check_fit()) {
                                    if (!host_state_remains && leaf) {
                                        active_host_backed_ = ActiveHostBackedUnit{
                                            .unit = unit,
                                            .leaf_node = node,
                                            .next_kv_node = node,
                                            .prev_kv_node = nullptr,
                                            .leaf = true,
                                            .chain_id = ++next_clean_chain_id_,
                                        };
                                    } else if (!host_state_remains && !leaf) {
                                        markCheckpointHostCleared(*node);
                                    }
                                    return true;
                                }
                            }
                        }
                    } else {
                        visitBoundaryBlocks(*node, *store_.HostPool(), host_removed_locs_, /*only_state=*/true,
                                            /*include_state=*/true,
                                            [&](std::uint32_t, const CacheKey&, const auto&, bool) {
                                                host_state_remains = true;
                                                return false;
                                            });
                    }
                }

                if (!host_state_remains && leaf) {
                    active_host_backed_ = ActiveHostBackedUnit{
                        .unit = unit,
                        .leaf_node = node,
                        .next_kv_node = node,
                        .prev_kv_node = nullptr,
                        .leaf = true,
                        .chain_id = ++next_clean_chain_id_,
                    };
                    if (drain_active_host_backed()) return true;
                } else if (!host_state_remains && !leaf) {
                    if (node->HasCheckpoint(BoundaryTree::kHost)) markCheckpointHostCleared(*node);
                }
            }
            if (host_plan_->Fits(host_demand_)) return true;

            // Stage 3: Unified lossless shared/partial-clean Host fallback (runs for BOTH
            // allow_loss == false AND allow_loss == true before any logical eviction — A03).
            // Pulls bounded windows from HostCopyCursor and orders each window deepest-first so
            // shared deeper clean pages are released before Page 0; preserves unconsumed window
            // entries across multi-segment Host allocations.
            constexpr std::size_t kCleanWindowSize = 256;
            while (true) {
                if (staged_clean_cursor_ >= staged_clean_window_.size()) {
                    staged_clean_window_.clear();
                    staged_clean_cursor_ = 0;
                    while (staged_clean_window_.size() < kCleanWindowSize) {
                        const HostCopyVictim* copy = nextDiskCleanVictim();
                        if (!copy) break;
                        if (copy->members.empty()) continue;
                        bool valid = true;
                        CleanCandidate cand;
                        cand.members.reserve(copy->members.size());
                        for (const auto& [g, loc] : copy->members) {
                            if (host_removed_locs_.contains(loc) || isHostProtected(loc)) {
                                valid = false;
                                break;
                            }
                            const auto key_opt = store_.Groups()[g].Index().KeyOf(*store_.HostPool(), loc);
                            if (!key_opt || host_kept_set_.contains(*key_opt) || !hasLiveDisk(*key_opt)) {
                                valid = false;
                                break;
                            }
                            const auto* bnode = store_.Boundaries().Find(key_opt->content_hash);
                            const std::int32_t depth = bnode ? bnode->boundary_tokens : 0;
                            if (depth > cand.depth) {
                                cand.depth = depth;
                                cand.hash = key_opt->content_hash;
                            }
                            cand.members.emplace_back(g, loc, *key_opt, depth);
                        }
                        if (valid && !cand.members.empty()) {
                            staged_clean_window_.push_back(std::move(cand));
                        }
                    }
                    if (staged_clean_window_.empty()) break;
                    std::stable_sort(staged_clean_window_.begin(), staged_clean_window_.end(),
                                     [](const CleanCandidate& a, const CleanCandidate& b) {
                                         if (a.depth != b.depth) return a.depth > b.depth;
                                         return ContentHashLess(a.hash, b.hash);
                                     });
                }
                while (staged_clean_cursor_ < staged_clean_window_.size()) {
                    const auto& cand = staged_clean_window_[staged_clean_cursor_++];
                    bool still_valid = true;
                    for (const auto& [g, loc, key, depth] : cand.members) {
                        (void)g;
                        (void)depth;
                        if (host_removed_locs_.contains(loc) || isHostProtected(loc) || host_kept_set_.contains(key) ||
                            !hasLiveDisk(key)) {
                            still_valid = false;
                            break;
                        }
                    }
                    if (!still_valid) continue;
                    const std::size_t first_idx = host_removals_.size();
                    for (const auto& [g, loc, key, depth] : cand.members) {
                        if (addHostRemoval(g, loc, key, depth)) {
                            ++stats_.host_clean_copies_released;
                        }
                    }
                    const std::size_t added = host_removals_.size() - first_idx;
                    if (added > 0) {
                        lossless_host_sets_.push_back(
                            LosslessHostSet{first_idx, added, /*is_clean_copy=*/true, /*chain_id=*/0});
                        if (check_fit()) return true;
                    }
                }
            }
            if (host_plan_->Fits(host_demand_)) return true;
        }

        if (!allow_loss) return false;

        // 4. Logical Host evictions (kHostUnbacked) in GDS Host score order.
        while (auto unit_opt = popNextHostUnit()) {
            const GdsRankedUnit unit = std::move(*unit_opt);
            if (dropped_ckpts_.contains(unit.hash)) continue;
            const auto* node = store_.Boundaries().Find(unit.hash);
            // A live Device or Host State pin forbids logically dropping a mixed-tier checkpoint.
            if (!node || isStateHeldOnHost(*node) || isStateHeldOnDevice(*node)) continue;

            // Economic check against incoming WB migration: do not evict a higher-value
            // ordinary Host checkpoint to preserve a cheaper incoming Device checkpoint.
            if (incoming_score.has_value() && unit.ordinary && *incoming_score < unit.score) {
                if (host_beat_incoming) *host_beat_incoming = true;
                (void)incoming_fresh;
                (void)incoming_hash;
                return false;
            }

            const std::size_t before_rem = host_removals_.size();
            const bool self_counted_in_lower =
                node->HasCheckpoint(BoundaryTree::kHost) || node->HasCheckpoint(BoundaryTree::kDisk);
            evictCheckpointExclusiveHostBlocks(*node, /*max_allowed_lower=*/self_counted_in_lower ? 1 : 0);
            if (host_removals_.size() == before_rem) continue;

            const bool has_dev_state = hasCompleteDeviceState(*node);
            const bool has_disk_state = hasCompleteDiskState(*node);

            if (!has_dev_state && !has_disk_state) {
                markCheckpointDropped(*node);
                losses_.push_back(unit.hash);
                ++stats_.logical_evictions;
                if (unit.ordinary) {
                    ++stats_.evicted_units;
                    stats_.host_watermark = std::max(stats_.host_watermark, unit.score);
                } else {
                    ++stats_.demoted_units;
                }
            } else {
                markCheckpointLowerCleared(*node);
                if (unit.ordinary) {
                    ++stats_.evicted_units;
                    stats_.host_watermark = std::max(stats_.host_watermark, unit.score);
                }
            }
            if (unit.mixed_tier) ++stats_.mixed_tier_units;
            ObserveGdsScore(
                trace_, {unit.hash, CacheTier::kHost,
                         unit.ordinary ? GdsScoreObservation::Cause::kEviction : GdsScoreObservation::Cause::kDemotion,
                         unit.tokens, unit.fallback_tokens, unit.host_stamp, unit.size_blocks, unit.score,
                         stats_.host_watermark});

            maybePromoteParentOnHost(unit, /*was_dropped=*/!has_dev_state && !has_disk_state);

            if (check_fit()) return true;
        }
        return host_plan_->Fits(host_demand_);
    }

    void maybePromoteParentOnHost(const GdsRankedUnit& dropped_unit, bool was_dropped) {
        if (!was_dropped || !snapshot_ || !dropped_unit.parent_hash || !store_.HostPool()) return;
        const ContentHash& phash = *dropped_unit.parent_hash;
        if (dropped_ckpts_.contains(phash)) return;
        const auto* pnode = store_.Boundaries().Find(phash);
        if (!pnode || isHostCleared(*pnode) || liveLowerSubtreeCkpts(*pnode) > 1) return;
        const auto mit = snapshot_->ckpt_meta.find(phash);
        if (mit == snapshot_->ckpt_meta.end()) return;
        const auto& meta = mit->second;

        std::int64_t hub_units = 0;
        bool ignored_remains = false;
        collectHostStateBlocks(*pnode, /*require_disk=*/false, /*abort_on_blocked=*/false, ignored_remains,
                               /*out=*/nullptr, &hub_units);

        for (const auto* p = pnode; p != nullptr; p = p->parent) {
            if (p != pnode && hasLiveHostCheckpointAt(*p)) break;
            if (liveLowerSubtreeCkpts(*p) > 1) break;
            if (p->Entries(BoundaryTree::kHost) == 0) continue;
            visitBoundaryBlocks(
                *p, *store_.HostPool(), host_removed_locs_, /*only_state=*/false,
                /*include_state=*/false, [&](std::uint32_t g, const CacheKey& key, const auto& entry, bool) {
                    if (!entry.pinned && !isHostProtected(entry.location) && !host_kept_set_.contains(key)) {
                        hub_units += host_units_->Weight(g);
                    }
                    return true;
                });
        }

        if (hub_units > 0) {
            const double sz = host_units_->Blocks(hub_units);
            promoted_host_.push(makePromotedUnit(meta, GdsActionKind::kHostLogical, meta.benefit, sz,
                                                 meta.host_stamp + meta.benefit / sz, pnode->boundary_tokens));
        }
    }

    // Rare capacity fallback: lazily streams eligible Device candidates via CacheEvictionCandidates
    // (stopping the moment Fits() succeeds!), preserving held/protected invariants and accurately
    // accounting for every recovery route lost to capacity fallback without scanning unaffected
    // Host/Disk checkpoints.
    bool fitDeviceCapacityFallback() {
        std::pmr::monotonic_buffer_resource scratch;
        const CacheEvictionCandidates::LocationSet empty{&scratch};
        CacheEvictionCandidates candidates{store_.Groups(), store_.DevicePool(), CheckpointAging{}};
        const auto& prot = constraints_ ? constraints_->protected_locations : empty;
        const auto& reclaim = constraints_ ? constraints_->request_reclaim_locations : empty;
        const auto reclaim_cands = constraints_ ? std::span{constraints_->request_reclaim_candidates}
                                                : std::span<const CacheEvictionCandidates::Candidate>{};

        const std::size_t pre_fallback_removals = dev_removals_.size();
        std::unordered_set<const BoundaryTree::Node*> fallback_nodes;
        std::vector<const BoundaryTree::Node*> deferred_cleared;

        std::int64_t shortfall = dev_plan_.ParentShortfall(dev_demand_);
        std::size_t removals_at_check = dev_removals_.size();
        while (shortfall > 0) {
            auto cand = candidates.Next(reclaim_cands, prot, reclaim,
                                        [&](CacheBlockLocation loc) { return dev_removed_locs_.contains(loc); });
            if (!cand) break;
            const auto& index = store_.Groups()[cand->group_id].Index();
            auto key = index.KeyOf(store_.DevicePool(), cand->location);
            const BoundaryTree::Node* node = nullptr;
            std::int32_t depth = 0;
            if (key) {
                node = store_.Boundaries().Find(key->content_hash);
                if (node) depth = node->boundary_tokens;
            }
            if (addDeviceRemoval(cand->group_id, cand->location, std::move(key), depth, node, &deferred_cleared)) {
                ++stats_.fallback_blocks;
                if (node && node->AnyTierCheckpointsInSubtree() > 0) {
                    fallback_nodes.insert(node);
                }
                if (dev_removals_.size() - removals_at_check >= static_cast<std::size_t>(shortfall)) {
                    shortfall = dev_plan_.ParentShortfall(dev_demand_);
                    removals_at_check = dev_removals_.size();
                }
            }
        }
        flushClearedDevChain(deferred_cleared);
        if (!dev_plan_.Fits(dev_demand_)) return false;
        if (fallback_nodes.empty()) return true;

        // Collect ONLY checkpoints in the subtrees of fallback-touched boundary nodes (typically 0-10
        // instead of scanning all O(C) Disk/Host checkpoints!). Skip nodes already covered by an
        // ancestor in `fallback_nodes`.
        std::vector<const BoundaryTree::Node*> roots;
        roots.reserve(fallback_nodes.size());
        for (const BoundaryTree::Node* n : fallback_nodes) {
            bool covered = false;
            for (const BoundaryTree::Node* p = n->parent; p != nullptr; p = p->parent) {
                if (fallback_nodes.contains(p)) {
                    covered = true;
                    break;
                }
            }
            if (!covered) roots.push_back(n);
        }

        std::vector<const BoundaryTree::Node*> affected_ckpts;
        std::vector<const BoundaryTree::Node*> dfs_stack(roots.begin(), roots.end());
        while (!dfs_stack.empty()) {
            const BoundaryTree::Node* cur = dfs_stack.back();
            dfs_stack.pop_back();
            if (cur->AnyTierCheckpointsInSubtree() <= 0) continue;
            if (!dropped_ckpts_.contains(cur->hash) && store_.Checkpoints().Contains(cur->hash)) {
                affected_ckpts.push_back(cur);
            }
            for (const BoundaryTree::Node* ch = cur->first_child; ch != nullptr; ch = ch->next_sibling) {
                if (ch->AnyTierCheckpointsInSubtree() > 0) dfs_stack.push_back(ch);
            }
        }
        if (affected_ckpts.empty()) return true;

        // Build after-fallback overlay first; only evaluate before-fallback overlay for checkpoints
        // that are actually unavailable after fallback (0 extra checks when all stay backed!).
        RecoveryOverlay overlay_after;
        if (preview_) {
            for (const auto& key : preview_->ProducedDeviceKeys()) overlay_after.added_dev.insert(key);
        }
        for (const auto& rec : dev_removals_) {
            if (rec.member.key) overlay_after.removed_dev.insert(*rec.member.key);
        }
        for (const auto& rec : host_removals_) {
            if (rec.member.key) overlay_after.removed_host.insert(*rec.member.key);
        }
        for (const auto& rec : host_copies_) {
            overlay_after.added_host.insert(rec.key);
        }

        std::vector<const BoundaryTree::Node*> newly_unavail;
        for (const BoundaryTree::Node* ckpt_node : affected_ckpts) {
            if (!ResolveBoundaryRecovery(store_, ckpt_node->hash, &overlay_after).Available()) {
                newly_unavail.push_back(ckpt_node);
            }
        }
        if (newly_unavail.empty()) return true;

        RecoveryOverlay overlay_before;
        overlay_before.added_dev = std::move(overlay_after.added_dev);
        overlay_before.removed_host = std::move(overlay_after.removed_host);
        overlay_before.added_host = std::move(overlay_after.added_host);
        for (std::size_t i = 0; i < pre_fallback_removals; ++i) {
            if (dev_removals_[i].member.key) overlay_before.removed_dev.insert(*dev_removals_[i].member.key);
        }

        struct BrokenEntry {
            const BoundaryTree::Node* node;
            std::uint64_t sequence{0};
            std::int32_t tokens{0};
            double stamp{0.0};
        };
        std::vector<BrokenEntry> broken;
        broken.reserve(newly_unavail.size());
        for (const BoundaryTree::Node* ckpt_node : newly_unavail) {
            if (dropped_ckpts_.contains(ckpt_node->hash)) continue;
            if (!ResolveBoundaryRecovery(store_, ckpt_node->hash, &overlay_before).Available()) continue;
            BrokenEntry be{.node = ckpt_node, .tokens = ckpt_node->boundary_tokens};
            if (const auto pt = store_.Checkpoints().FindRecoveryPoint(ckpt_node->hash)) {
                be.sequence = pt->sequence;
                be.tokens = pt->tokens;
                be.stamp = pt->stamp;
            }
            broken.push_back(be);
        }
        std::sort(broken.begin(), broken.end(), [](const BrokenEntry& a, const BrokenEntry& b) {
            if (a.sequence != b.sequence) return a.sequence < b.sequence;
            return ContentHashLess(a.node->hash, b.node->hash);
        });
        for (const auto& be : broken) {
            markCheckpointDropped(*be.node);
            losses_.push_back(be.node->hash);
            ++stats_.fallback_units;
            ObserveGdsScore(trace_, {be.node->hash, CacheTier::kDevice, GdsScoreObservation::Cause::kCapacityFallback,
                                     be.tokens, 0, be.stamp, 0, 0, stats_.watermark});
        }
        return true;
    }

    const CacheStore& store_;
    const AdmissionCandidateConstraints* const constraints_;
    const PublicationPreview* const preview_;
    const std::chrono::steady_clock::time_point started_{std::chrono::steady_clock::now()};
    std::uint64_t snap_ns_{0};
    std::uint64_t sync_ns_{0};
    std::uint64_t host_fund_ns_{0};
    std::uint32_t sync_retries_{0};

    std::shared_ptr<const GdsRankSnapshot> snapshot_;
    std::size_t dev_orphan_cursor_{0};
    std::size_t dev_ranked_cursor_{0};
    std::size_t host_orphan_cursor_{0};
    std::size_t host_backed_cursor_{0};
    std::size_t clean_victim_cursor_{0};
    std::vector<CleanCandidate> staged_clean_window_;
    std::size_t staged_clean_cursor_{0};
    std::size_t host_ranked_cursor_{0};
    std::unique_ptr<HostCopyCursor> host_disk_clean_cursor_;
    bool clean_cursor_exhausted_{false};
    std::vector<HostCopyVictim> clean_victims_;
    std::vector<LosslessHostSet> lossless_host_sets_;
    std::uint32_t next_clean_chain_id_{1};
    std::optional<ActiveHostBackedUnit> active_host_backed_;
    std::priority_queue<GdsRankedUnit, std::vector<GdsRankedUnit>, RankedUnitGreater> promoted_dev_;
    std::priority_queue<GdsRankedUnit, std::vector<GdsRankedUnit>, HostBackedUnitGreater> promoted_host_backed_;
    std::priority_queue<GdsRankedUnit, std::vector<GdsRankedUnit>, RankedUnitGreater> promoted_host_;

    CacheEvictionPlan dev_plan_;
    std::optional<CacheEvictionPlan> host_plan_;
    std::vector<BlockPlacementDemand> dev_demand_;
    std::vector<BlockPlacementDemand> host_demand_;
    GdsCapacityUnits dev_units_;
    std::optional<GdsCapacityUnits> host_units_;

    std::vector<RemovalRecord> dev_removals_;
    LocSet dev_removed_locs_;
    std::vector<RemovalRecord> host_removals_;
    LocSet host_removed_locs_;
    KeySet host_removed_keys_;
    std::vector<CopyRecord> host_copies_;
    KeySet host_copy_set_;
    KeySet host_kept_set_;
    std::vector<CacheKey> host_kept_log_;

    std::unordered_set<ContentHash> dropped_ckpts_;
    std::unordered_set<ContentHash> dev_released_ckpts_;
    std::unordered_map<const BoundaryTree::Node*, PlanCkptState> ckpt_plan_state_;
    std::unordered_map<const BoundaryTree::Node*, SubtreeCkptDelta> ckpt_subtree_delta_;
    std::vector<CkptStateUndoEntry> ckpt_state_undo_log_;
    std::unordered_map<const BoundaryTree::Node*, std::int32_t> dev_removed_count_by_node_;
    std::unordered_set<const BoundaryTree::Node*> dev_cleared_nodes_;
    std::unordered_map<const BoundaryTree::Node*, std::int32_t> dev_cleared_subtree_delta_;

    std::vector<ContentHash> losses_;
    std::unordered_set<ContentHash> fresh_rejection_set_;
    std::vector<ContentHash> fresh_rejections_;
    GdsEvictionStats stats_;
    GdsTrace trace_;
};

}  // namespace

PlannedEviction TieredVictims(std::shared_ptr<const TieredGdsPlan> plan, std::pmr::memory_resource* resource) {
    PlannedEviction result;
    auto& set = result.victims.emplace_back(resource);
    set.exact_removal = true;
    for (const auto& member : plan->device_removals)
        set.members.push_back({member.group, member.location, false, member.request_reclaim});
    result.gds = std::make_unique<GdsEvictionCommit>();
    result.gds->tiered = std::move(plan);
    return result;
}

std::optional<PlannedEviction> PlanTieredDeviceEviction(const CacheStore& store,
                                                        const AdmissionCandidateConstraints& constraints,
                                                        std::span<const BlockPlacementDemand> demands,
                                                        std::pmr::memory_resource* resource) {
    ProfileSpan profile_span{"Gds::TieredPlanAttempt"};
    GdsAdmissionConsumer consumer{store, &constraints};
    if (!consumer.FitDevice(demands)) {
        return std::nullopt;
    }
    auto plan = consumer.Finish(store.HostPool() != nullptr);
    return TieredVictims(std::move(plan), resource);
}

// O(1) single-key compaction check: allows removing a Device key iff it is unpinned, unprotected,
// and either an orphan (no live checkpoint depends on it) or already backed by Host/Disk without
// breaking the Host-suffix rule.
std::optional<PlannedEviction> PlanTieredCompaction(const CacheStore& store,
                                                    const AdmissionCandidateConstraints& constraints,
                                                    const CacheKey& key, std::pmr::memory_resource* resource) {
    ProfileSpan profile_span{"Gds::TieredCompaction"};
    const auto entry = store.Groups()[key.group_id].Index().Inspect(store.DevicePool(), key);
    if (!entry || entry->pinned || constraints.protected_locations.contains(entry->location)) {
        return std::nullopt;
    }
    const auto* node = store.Boundaries().Find(key.content_hash);
    bool safe = false;
    if (node == nullptr || node->AnyTierCheckpointsInSubtree() == 0) {
        safe = true;
    } else if (store.GroupIsState(key.group_id)) {
        // State copy is safe to remove if every State group at `node` exists on Host/Promise/Disk.
        safe = (store.HostPool() != nullptr || store.DiskPool() != nullptr);
        if (safe) {
            for (std::size_t g = 0; g < store.Groups().size(); ++g) {
                if (!store.GroupIsState(g)) continue;
                const CacheKey sk{.group_id = static_cast<std::uint32_t>(g), .content_hash = key.content_hash};
                const bool on_host = store.HasReservedHostKey(sk) ||
                                     (store.HostPool() && store.Groups()[g].Index().Contains(*store.HostPool(), sk));
                const bool on_disk = store.DiskPool() && store.Groups()[g].Index().Contains(*store.DiskPool(), sk);
                if (!on_host && !on_disk) {
                    safe = false;
                    break;
                }
            }
        }
    } else {
        // KV copy is safe to remove if the exact key exists on Host/Promise/Disk AND the
        // recovery route remains intact (checked via lightweight trial view).
        const bool on_lower =
            store.HasReservedHostKey(key) ||
            (store.HostPool() && store.Groups()[key.group_id].Index().Contains(*store.HostPool(), key)) ||
            (store.DiskPool() && store.Groups()[key.group_id].Index().Contains(*store.DiskPool(), key));
        if (on_lower) {
            safe = CanRemoveDeviceCopyOnBoundaryTree(store, key);
        }
    }
    if (!safe) return std::nullopt;

    auto plan = std::make_shared<TieredGdsPlan>();
    plan->device_removals.push_back(TieredGdsPlan::Member{
        key.group_id, entry->location, key, constraints.request_reclaim_locations.contains(entry->location)});
    plan->stats.watermark = store.Checkpoints().Watermark();
    plan->stats.host_watermark = store.Checkpoints().HostWatermark();
    plan->stats.committed_plans = 1;
    plan->stats.device_copies_released = 1;
    return TieredVictims(std::move(plan), resource);
}

TieredHostAllocation PlanTieredHostAllocation(const CacheStore& store, std::span<const std::uint32_t> groups,
                                              std::span<const std::int32_t> buckets,
                                              std::span<const std::size_t> segment_ends, bool allow_logical_loss,
                                              bool prefix) {
    ProfileSpan profile_span{"Gds::HostPlanAttempt"};
    auto demand = EmptyBlockDemands(store);
    for (std::size_t i = 0; i < groups.size(); ++i) ++demand[groups[i]].blocks_by_bucket[buckets[i]];
    CacheEvictionPlan empty{*store.HostPool(), store.Groups()};
    if (empty.Fits(demand)) {
        auto plan = std::make_shared<TieredGdsPlan>();
        plan->stats.watermark = store.Checkpoints().Watermark();
        plan->stats.host_watermark = store.Checkpoints().HostWatermark();
        return {std::move(plan), std::vector<bool>(groups.size(), true), segment_ends.size()};
    }

    auto run_attempt = [&](bool sync_first) -> TieredHostAllocation {
        if (sync_first) {
            if (auto* ranker = store.GdsRanker()) ranker->SyncAndSnapshot();
        }
        GdsAdmissionConsumer consumer{store, nullptr};
        std::vector<bool> accepted(groups.size(), false);
        std::set<std::pair<std::uint32_t, std::int32_t>> failed_rows;
        std::size_t first = 0, count = 0;
        for (auto end : segment_ends) {
            _assert(end >= first && end <= groups.size(), "Host segments cover rows in order");
            const auto row = end - first == 1 ? std::optional{std::pair{groups[first], buckets[first]}} : std::nullopt;
            const bool rejected = row && failed_rows.contains(*row);
            if (!rejected && consumer.AddHostRows(groups.subspan(first, end - first),
                                                  buckets.subspan(first, end - first), allow_logical_loss)) {
                std::fill(accepted.begin() + static_cast<std::ptrdiff_t>(first),
                          accepted.begin() + static_cast<std::ptrdiff_t>(end), true);
                ++count;
                failed_rows.clear();
            } else {
                if (prefix) break;
                if (row && !rejected) failed_rows.insert(*row);
            }
            first = end;
        }
        if (!allow_logical_loss) {
            consumer.CountHostCopyRejections(static_cast<std::uint64_t>(std::ranges::count(accepted, false)));
        }
        return {consumer.Finish(true), std::move(accepted), count};
    };

    auto result = run_attempt(false);
    // If any segment failed and pending events exist (e.g. retraction right after publishCompletedPrefix),
    // sync once and re-run the whole plan cleanly so preview and commit see the exact same snapshot.
    if (result.accepted_segments < segment_ends.size()) {
        if (auto* ranker = store.GdsRanker(); ranker && ranker->HasPendingEvents()) {
            result = run_attempt(true);
        }
    }
    return result;
}

void VisitGdsHostCleaningCandidates(const CacheStore& store, const std::function<bool(HostCleaningCandidate)>& visit) {
    ProfileSpan profile_span{"Gds::CleaningAttempt"};
    auto* ranker = store.GdsRanker();
    if (!ranker || !store.HostPool() || !store.DiskPool()) return;
    const auto snapshot = ranker->CurrentSnapshot();
    if (!snapshot) return;

    for (const auto& ranked : snapshot->cleaning_ranked) {
        if (!store.Checkpoints().Contains(ranked.hash)) continue;
        const auto* node = store.Boundaries().Find(ranked.hash);
        if (!node) continue;
        // Verify live route availability and Host dependency directly on BoundaryTree.
        const auto route = ResolveBoundaryRecovery(store, *node);
        if (!route.Available() || !route.has_host_dep) continue;

        HostCleaningCandidate candidate{ranked.hash, ranked.score, ranked.sequence, {}, {}, {}, {}};
        // Walk from root down to `node` (strictly ascending boundary_tokens), emitting non-State
        // groups before State groups so `candidate.keys` is already sorted by
        // (boundary_tokens asc, is_state asc, group_id asc, page_offset asc) with zero re-sorting.
        std::vector<const BoundaryTree::Node*> chain;
        for (const auto* p = node; p != nullptr; p = p->parent) chain.push_back(p);
        for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
            const auto* p = *it;
            const std::int32_t btok = p->boundary_tokens;
            const bool page_all_host_clean = (p->Entries(BoundaryTree::kHost) == p->DiskHostPairs());
            CacheKey boundary{.content_hash = p->hash};
            // Fast path: if every Host entry on `p` already has a Disk copy, skip dirty emission
            // and only record Disk dependencies when needed.
            if (page_all_host_clean) {
                if (p->OnDisk()) {
                    store.ForEachBoundaryKey(boundary, p->tail_tokens, [&](std::size_t g, const CacheKey& key) {
                        if (store.GroupIsState(g) && p != node) return;
                        if (store.Groups()[g].Index().Contains(*store.DiskPool(), key)) {
                            candidate.disk_dependencies.push_back(key);
                            candidate.disk_dependency_boundary_tokens.push_back(btok);
                        }
                    });
                }
                continue;
            }
            // Emit non-State dirty Host keys first, then State dirty Host keys (only at `node`),
            // preserving exact (boundary_tokens, is_state, group_id, page_offset) order.
            std::vector<CacheKey> state_dirty;
            store.ForEachBoundaryKey(boundary, p->tail_tokens, [&](std::size_t g, const CacheKey& key) {
                const bool is_state = store.GroupIsState(g);
                if (is_state && p != node) return;
                if (store.Groups()[g].Index().Contains(*store.DiskPool(), key)) {
                    candidate.disk_dependencies.push_back(key);
                    candidate.disk_dependency_boundary_tokens.push_back(btok);
                } else if (store.Groups()[g].Index().Contains(*store.HostPool(), key)) {
                    if (is_state) {
                        state_dirty.push_back(key);
                    } else {
                        candidate.keys.push_back(key);
                        candidate.key_boundary_tokens.push_back(btok);
                    }
                }
            });
            for (const auto& skey : state_dirty) {
                candidate.keys.push_back(skey);
                candidate.key_boundary_tokens.push_back(btok);
            }
        }
        if (candidate.keys.empty()) continue;
        if (!visit(std::move(candidate))) break;
    }
}

}  // namespace tokenspeed
