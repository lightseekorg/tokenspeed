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

#include "cache/tier/disk_manager.h"

#include <algorithm>
#include <array>
#include <limits>
#include <memory_resource>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include <spdlog/spdlog.h>

#include "cache/coordinator/eviction_candidates.h"
#include "cache/coordinator/gds_tiered.h"
#include "utils.h"

namespace tokenspeed {
namespace {

constexpr std::size_t kMaxPlacementAttempts = 4;
constexpr std::size_t kMaxReserveDeclines = 32;
// Bound fallback LRU RB-tree traversal per tick so a single empty repair scan
// never walks hundreds of thousands of Host blocks synchronously on the
// scheduler thread, while counting surviving dirty repair candidates separately
// and rotating `repair_scan_resume_epoch_` across ticks so newer repairable
// ancestors behind thousands of older clean entries are never starved.
constexpr std::size_t kMaxRepairFallbackRawSteps = 16384;
constexpr std::size_t kMaxRepairFallbackCandidates = 512;

// Maintain a Host clean reserve bounded by the configured write credits, in
// whole LCM parents. `max_write_host_blocks` counts blocks in the densest
// group (`SchedulerConfig::HostBlockCapacity`), so divide by the densest Host
// packing with ceiling division so any positive budget reserves at least one
// whole parent (never a fractional target that a single group-bound hole could
// appear to satisfy).
std::int32_t HostCleanReserveTargetParents(const CacheStore& store, const BlockPool& host_pool,
                                           const DiskConfig& config) {
    std::int32_t max_packing = 1;
    for (const auto& group : store.Groups()) {
        max_packing = std::max(max_packing, host_pool.Packing(group.Id()));
    }
    const std::int32_t reserve_blocks =
        config.clean_reserve_host_blocks > 0 ? config.clean_reserve_host_blocks : config.max_write_host_blocks;
    const std::int32_t by_reserve = CeilDiv(reserve_blocks, max_packing);
    const std::int32_t usable_parents =
        std::max<std::int32_t>(0, host_pool.NumLcmBlocks() - host_pool.RetractionParentReserve());
    return std::min(usable_parents, by_reserve);
}

bool MetadataIsCleanable(const PrefixCacheIndex::CachedBlockMetadata& metadata) {
    return !metadata.demoted && !(metadata.session && metadata.session->demoted);
}

constexpr std::uint32_t kMaxConsecutiveWriteFailures = 3;
constexpr std::uint32_t kInitialWriteBackoffTicks = 8;
constexpr std::uint32_t kMaxWriteBackoffTicks = 256;
constexpr std::uint32_t kInitialIdleScanBackoffTicks = 8;
constexpr std::uint32_t kMaxIdleScanBackoffTicks = 256;
// After this many consecutive signal-triggered wakeups that still produce zero
// placements, enforce the exponential tick cooldown unconditionally so
// continuous churn of un-cleanable blocks cannot defeat backoff.
constexpr std::uint32_t kMaxImmediateEmptyWakeups = 3;

struct PlannedBranch {
    std::optional<ContentHash> tip_hash;
    std::int32_t tip_boundary_tokens{0};
    std::int32_t tip_tail_tokens{0};
    // True when this branch repairs lost ancestor rows beneath an already
    // published Disk tip/checkpoint whose Disk entries must stay pinned during
    // AcquireDiskBlocksPrefix and validated through ACK.
    bool is_repair{false};
    bool tip_has_existing_state{false};
    std::vector<std::pair<std::int32_t, CacheKey>> rows;
    std::vector<std::pair<std::int32_t, CacheKey>> disk_deps;
    std::vector<std::pair<std::int32_t, CacheKey>> device_deps;
};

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

}  // namespace

void DiskConfig::Validate() const {
    if (max_blocks_per_operation <= 0 || max_blocks_per_operation > (1 << 20)) {
        throw std::invalid_argument("Disk tier max_blocks_per_operation must be in [1, 1048576]");
    }
    if (max_operations <= 0 || max_host_blocks <= 0 || max_write_host_blocks <= 0 || max_queued_cleanings <= 0 ||
        min_prefetch_tokens <= 0 || wait_timeout_us <= 0 || ready_timeout_us <= 0) {
        throw std::invalid_argument("Disk tier limits and deadlines must be positive");
    }
    if (max_write_host_blocks > max_host_blocks) {
        throw std::invalid_argument("Disk tier write credits must not exceed its Host credits");
    }
    if (min_clean_tokens < 0) {
        throw std::invalid_argument("Disk tier min_clean_tokens must be non-negative");
    }
    if (clean_reserve_host_blocks < 0) {
        throw std::invalid_argument("Disk tier clean_reserve_host_blocks must be non-negative");
    }
}

DiskTransferManager::DiskTransferManager(CacheCoordinator& coordinator, DiskConfig config)
    : coordinator_{coordinator}, config_{config} {
    config_.Validate();
    FatalCheck(coordinator_.Disk().HasPool(), "the Disk tier's transfers need a Disk pool");
    coordinator_.Store().ConfigureDiskCleaningAdmission(config_.min_clean_tokens);
}

DiskTransferManager::CleaningWakeState DiskTransferManager::captureCleaningWakeState() const {
    const CacheStore& store = coordinator_.Store();
    const BlockPool* host_pool = store.HostPool();
    const BlockPool* disk_pool = store.DiskPool();
    CleaningWakeState state{
        .qualifying_host_inserts = store.QualifyingHostInserts(),
        .repair_host_inserts = store.RepairHostInserts(),
        .pending_host_keys = store.PendingHostKeys().size(),
        .pending_host_key_settlements = store.PendingHostKeySettlements(),
    };
    const bool hybrid = store.NumStateGroups() > 0;
    for (const auto& group : store.Groups()) {
        if (disk_pool != nullptr) {
            state.disk_membership += group.Index().Membership(*disk_pool);
        }
        if (host_pool != nullptr && (store.UsesGds() || !hybrid || store.GroupIsState(group.Id()))) {
            state.qualifying_first_acquires += group.Index().QualifyingFirstAcquires(*host_pool);
            state.qualifying_undemotions += group.Index().QualifyingUndemotions(*host_pool);
        }
    }
    return state;
}

bool DiskTransferManager::cleaningWakeStateChanged() const {
    const CleaningWakeState cur = captureCleaningWakeState();
    const CleaningWakeState& prev = last_empty_scan_wake_;
    if (cur.disk_membership != prev.disk_membership || cur.repair_host_inserts != prev.repair_host_inserts ||
        cur.qualifying_undemotions != prev.qualifying_undemotions) {
        return true;
    }
    if (!config_.require_reuse_for_cleaning && cur.qualifying_host_inserts != prev.qualifying_host_inserts) {
        return true;
    }
    if (config_.require_reuse_for_cleaning && cur.qualifying_first_acquires != prev.qualifying_first_acquires) {
        return true;
    }
    if (prev.pending_host_keys > 0 && cur.pending_host_key_settlements != prev.pending_host_key_settlements) {
        return true;
    }
    return false;
}

void DiskTransferManager::resetIdleScanBackoff() noexcept {
    consecutive_empty_scans_ = 0;
    consecutive_empty_wakeups_ = 0;
    idle_scan_backoff_ticks_ = 0;
    repair_scan_resume_epoch_.reset();
}

std::uint64_t DiskTransferManager::nextId() {
    if (next_id_ == std::numeric_limits<std::uint64_t>::max()) {
        throw std::overflow_error("Disk operation ids exhausted");
    }
    return next_id_++;
}

bool DiskTransferManager::HasProgressPending() const {
    return std::ranges::any_of(operations_,
                               [](const auto& entry) { return !entry.second.completed && !entry.second.quarantined; });
}

bool DiskTransferManager::HasCurrentPending() const {
    return std::ranges::any_of(operations_, [](const auto& entry) { return !entry.second.quarantined; });
}

std::size_t DiskTransferManager::NumHeldHostBlocks() const {
    return heldHostBlocks(DiskOpKind::kRead) + heldHostBlocks(DiskOpKind::kWrite);
}

std::size_t DiskTransferManager::numOperations(DiskOpKind kind) const {
    std::size_t count = 0;
    for (const auto& [id, ticket] : operations_) {
        if (ticket.kind == kind) ++count;
    }
    return count;
}

bool DiskTransferManager::HasReadCredits() const {
    return !disabled_ && operations_.size() < static_cast<std::size_t>(config_.max_operations) &&
           NumHeldHostBlocks() < static_cast<std::size_t>(config_.max_host_blocks);
}

std::size_t DiskTransferManager::heldHostBlocks(DiskOpKind kind) const {
    std::size_t count = 0;
    for (const auto& [id, ticket] : operations_) {
        if (ticket.kind == kind) count += ticket.host_blocks.size() + ticket.cleaning_sources.size();
    }
    return count;
}

std::vector<const CacheBlockRef*> DiskTransferManager::HeldHostBlockRefs() const {
    std::vector<const CacheBlockRef*> refs;
    for (const auto& [id, ticket] : operations_) {
        for (const auto& source : ticket.cleaning_sources) {
            if (source) refs.push_back(&source.Block());
        }
        for (const CacheBlockRef& block : ticket.host_blocks) {
            if (block) refs.push_back(&block);
        }
    }
    return refs;
}

std::vector<const CacheBlockRef*> DiskTransferManager::HeldDiskBlockRefs() const {
    std::vector<const CacheBlockRef*> refs;
    for (const auto& [id, ticket] : operations_) {
        for (const auto& block : ticket.disk_blocks) {
            if (block) refs.push_back(&block);
        }
        for (const Ticket::Branch& branch : ticket.branches) {
            for (const auto& block : branch.disk_dependencies) {
                if (block) refs.push_back(&block);
            }
        }
    }
    return refs;
}

bool DiskTransferManager::Completed(std::uint64_t id) const {
    const auto it = operations_.find(id);
    return it == operations_.end() || it->second.completed;
}

DiskOperation DiskTransferManager::command(std::uint64_t id, const Ticket& ticket) const {
    DiskOperation op{.kind = ticket.kind, .op_id = id};
    for (std::size_t i = 0; i < ticket.keys.size(); ++i) {
        const auto group = static_cast<std::int32_t>(ticket.keys[i].group_id);
        const GroupAllocator& allocator = coordinator_.Allocator(group);
        const auto& host =
            ticket.kind == DiskOpKind::kWrite ? ticket.cleaning_sources[i].Block() : ticket.host_blocks[i];
        _assert(allocator.BucketOf(host->Location()) == allocator.BucketOf(ticket.disk_blocks[i]->Location()),
                "a Disk operation pairs blocks of different owners");
        op.group_ids.push_back(ticket.keys[i].group_id);
        op.host_blocks.push_back(allocator.ResolveCacheBlockId(*host));
        op.disk_blocks.push_back(allocator.ResolveCacheBlockId(*ticket.disk_blocks[i]));
    }
    return op;
}

DiskTransferManager::ReadStartResult DiskTransferManager::TryStartRead(const PromptPrefix& prompt,
                                                                       std::int32_t local_tokens) {
    if (disabled_) return {.retryable = false};
    const std::vector<CacheKey> hits = coordinator_.Disk().PrefixHits(prompt);
    if (hits.empty()) return {.retryable = false};
    // Only report `retryable = true` when Disk actually extends the resumable
    // prefix beyond `local_tokens`; when the Disk keys are already covered on
    // Device/Host or lack a required State checkpoint, no retry can gain tokens.
    if (coordinator_.Storage().ResumableStorageTokens(prompt, hits) <= local_tokens) {
        return {.retryable = false};
    }
    if (!HasReadCredits()) return {.retryable = true};
    const std::size_t held = NumHeldHostBlocks();
    const auto limit = static_cast<std::size_t>(config_.max_host_blocks);
    // The Disk's keys stand in as Host hits for the Host-suffix probe; every
    // key the boundary needs and the Host lacks is then one the Disk holds.
    const std::size_t available_blocks = limit - held;
    const auto max_op_blocks = static_cast<std::size_t>(config_.max_blocks_per_operation);
    StorageReservation reservation =
        coordinator_.Storage().ReserveDiskPrefix(prompt, hits, std::min(available_blocks, max_op_blocks));
    if (reservation.keys.empty() || reservation.num_tokens <= local_tokens) {
        // If Host-block credits were partially consumed by other in-flight
        // operations, let the caller retry once credits return.
        return {.retryable = available_blocks < max_op_blocks && held > 0};
    }
    Ticket ticket{.kind = DiskOpKind::kRead,
                  .keys = std::move(reservation.keys),
                  .host_blocks = std::move(reservation.blocks),
                  .disk_blocks = std::move(reservation.sources),
                  .tail_prior = std::move(reservation.tail_prior),
                  .tail = std::move(reservation.tail),
                  .recovery_metadata = coordinator_.TrackRecoveryMetadata(prompt, reservation.num_tokens)};
    const std::uint64_t id = nextId();
    commands_.push_back(command(id, ticket));
    operations_.emplace(id, std::move(ticket));
    return {.lease = StorageLease{*this, id}, .retryable = false};
}

StorageLease DiskTransferManager::StartRead(const PromptPrefix& prompt) {
    const PrefixProbe local_probe = coordinator_.Prober().ProbePromptPrefix(prompt);
    const std::int32_t local_tokens =
        std::max(local_probe.device.num_common_tokens, local_probe.host.num_common_tokens);
    return TryStartRead(prompt, local_tokens).lease;
}

void DiskTransferManager::QueueCleaning(std::span<const CacheKey>) {
    // Both GDS and LRU discover dirty Host entries from residency, including
    // Disk removals and later reuses; ACK notifications neither schedule writes
    // nor consume queue capacity.
}

void DiskTransferManager::DropCleaning() {}

void DiskTransferManager::Disable() {
    if (disabled_) return;
    disabled_ = true;
    DropCleaning();
    coordinator_.Disk().InvalidateAll();
    // Still in the scheduler's outbox, so no executor can own these blocks.
    for (const DiskOperation& command : commands_) {
        Complete(cache::DiskDone{.op_id = command.op_id, .success = false});
    }
    commands_.clear();
}

void DiskTransferManager::StartCleaning() {
    if (disabled_) return;
    if (write_backoff_ticks_remaining_ > 0) {
        --write_backoff_ticks_remaining_;
        return;
    }
    CacheStore& store = coordinator_.Store();
    const auto max_ops = static_cast<std::size_t>(config_.max_operations);
    std::size_t max_write_ops = std::max<std::size_t>(1, max_ops / 4);
    if (config_.clean_reserve_host_blocks > 0 && numOperations(DiskOpKind::kRead) == 0 && store.HostPool() != nullptr) {
        const std::int64_t usable_parents =
            std::max<std::int64_t>(0, store.HostPool()->NumLcmBlocks() - store.HostPool()->RetractionParentReserve());
        if (static_cast<std::int64_t>(store.HostPool()->NumEffectiveEmptyLcmBlocks()) * 10 < usable_parents) {
            max_write_ops = std::max<std::size_t>(1, max_ops / 2);
        }
    }
    const std::size_t read_reserve = max_ops > 1 ? 1 : 0;
    if (operations_.size() + read_reserve >= max_ops || numOperations(DiskOpKind::kWrite) >= max_write_ops) {
        return;
    }
    const std::size_t held = NumHeldHostBlocks();
    const std::size_t write_held = heldHostBlocks(DiskOpKind::kWrite);
    const auto limit = static_cast<std::size_t>(config_.max_host_blocks);
    const auto write_limit = static_cast<std::size_t>(config_.max_write_host_blocks);
    if (held >= limit || write_held >= write_limit) return;

    const std::size_t credits =
        std::min({limit - held, write_limit - write_held, static_cast<std::size_t>(config_.max_blocks_per_operation)});

    // After an empty scan (e.g., Host filled with entries filtered by
    // `min_clean_tokens`, `require_reuse_for_cleaning`, or demotion), avoid
    // rescanning the entire Host pool on every tick while churn continues.
    // Wake immediately on a genuine Disk/qualifying-Host signal unless
    // consecutive wakeups have repeatedly found nothing to clean (in which
    // case the exponential tick cooldown is enforced unconditionally).
    bool woke_from_signal = false;
    if (idle_scan_backoff_ticks_ > 0) {
        if (consecutive_empty_wakeups_ < kMaxImmediateEmptyWakeups && cleaningWakeStateChanged()) {
            idle_scan_backoff_ticks_ = 0;
            repair_scan_resume_epoch_.reset();
            woke_from_signal = true;
        } else {
            --idle_scan_backoff_ticks_;
            ++idle_scan_skips_;
            return;
        }
    }

    const BlockPool& host_pool = *store.HostPool();
    const BlockPool* disk_pool = store.DiskPool();

    const std::int32_t target = HostCleanReserveTargetParents(store, host_pool, config_);
    const HostCache::CleanReserveReport reserve = coordinator_.Host().CleanReserveStatus(target);
    if (reserve.meets_target || reserve.disk_saturated) {
        resetIdleScanBackoff();
        return;
    }

    std::unordered_set<CacheKey, CacheKeyHash> writing;
    for (const auto& [id, ticket] : operations_) {
        if (ticket.kind == DiskOpKind::kWrite) writing.insert(ticket.keys.begin(), ticket.keys.end());
    }
    const auto dirty = [&](const CacheKey& key) {
        return coordinator_.Host().ContainsHostCachedBlock(key) && !coordinator_.Disk().ContainsDiskCachedBlock(key) &&
               !writing.contains(key) && mayClean(key);
    };

    // Admission filter applied to the branch tip: skips short branches and
    // single-hit cold tails without breaking ancestor chains of qualifying
    // long/reused branches. A skipped tip is rediscovered from residency once
    // it becomes eligible.
    const auto admits_entry = [&](const PrefixCacheIndex::CachedBlockMetadata& meta, const CacheKey& key,
                                  const BoundaryTree::Node& node) -> bool {
        if (config_.min_clean_tokens == 0 && !config_.require_reuse_for_cleaning) return true;
        if (config_.min_clean_tokens > 0) {
            std::int64_t branch_tokens = node.boundary_tokens;
            if (branch_tokens <= 0 && meta.eviction.logical_block_index >= 0) {
                const std::int32_t group_granularity = store.Groups()[key.group_id].Spec().block_granularity;
                const std::int64_t span = group_granularity > 0 ? group_granularity : store.PrefixGranularity();
                branch_tokens = (static_cast<std::int64_t>(meta.eviction.logical_block_index) + 1) * span;
            }
            if (branch_tokens > 0 && branch_tokens < config_.min_clean_tokens) return false;
        }
        return !config_.require_reuse_for_cleaning || meta.eviction.was_acquired;
    };

    // Incremental per-branch placement: pin only the current branch's new Disk
    // prerequisites (never upfront across multiple branches), allocate Disk
    // blocks strictly in prefix order so row-0 failures evict zero Disk
    // entries, and trim dependencies after any mid-branch truncation.
    Ticket ticket{.kind = DiskOpKind::kWrite};
    std::unordered_set<CacheKey, CacheKeyHash> chosen;
    std::unordered_set<CacheKey, CacheKeyHash> pinned_disk_deps;
    std::unordered_set<CacheKey, CacheKeyHash> skipped_keys;
    std::size_t failed_attempts = 0;
    std::size_t reserve_declines = 0;
    bool placed = false;

    enum class PlaceOutcome : std::uint8_t { kPlacedFull, kPlacedPartial, kNoNewRows, kDeclinedByReserve, kFailed };
    const auto try_place_branch = [&](const PlannedBranch& branch) -> PlaceOutcome {
        if (ticket.keys.size() >= credits) return PlaceOutcome::kPlacedPartial;

        std::vector<std::pair<std::int32_t, CacheKey>> new_rows;
        std::vector<std::pair<std::int32_t, CacheKey>> shared_deps;
        std::unordered_set<CacheKey, CacheKeyHash> local_seen;
        std::int32_t max_boundary = 0;
        bool has_state_row = false;
        bool credit_truncated = false;
        const std::size_t remaining = credits - ticket.keys.size();

        for (const auto& [boundary_tokens, key] : branch.rows) {
            if (chosen.contains(key)) {
                shared_deps.emplace_back(boundary_tokens, key);
                continue;
            }
            if (!dirty(key) || !local_seen.insert(key).second) continue;
            if (new_rows.size() >= remaining) {
                credit_truncated = true;
                break;
            }
            new_rows.emplace_back(boundary_tokens, key);
            max_boundary = std::max(max_boundary, boundary_tokens);
            if (store.GroupIsState(key.group_id)) has_state_row = true;
        }
        if (new_rows.empty()) return PlaceOutcome::kNoNewRows;

        const bool repair_branch =
            branch.is_repair || (branch.tip_hash.has_value() && branch.tip_boundary_tokens >= max_boundary &&
                                 std::ranges::any_of(branch.disk_deps, [&](const auto& d) {
                                     return d.second.content_hash == *branch.tip_hash;
                                 }));
        const bool repair_state =
            branch.tip_has_existing_state ||
            (branch.tip_hash.has_value() && branch.tip_boundary_tokens >= max_boundary &&
             std::ranges::any_of(branch.disk_deps, [&](const auto& d) {
                 return d.second.content_hash == *branch.tip_hash && store.GroupIsState(d.second.group_id);
             }));
        const std::int32_t pre_dep_max_boundary = repair_branch && branch.tip_hash.has_value()
                                                      ? std::max(max_boundary, branch.tip_boundary_tokens)
                                                      : max_boundary;
        const bool pre_dep_need_state = has_state_row || repair_state;

        std::vector<std::pair<std::int32_t, CacheKey>> required_published;
        std::vector<std::pair<std::int32_t, CacheKey>> new_disk_dep_specs;
        std::vector<CacheBlockRef> new_disk_pins;
        std::unordered_set<CacheKey, CacheKeyHash> seen_pub_deps;
        for (const auto& [dep_boundary, dep_key] : shared_deps) {
            if (dep_boundary > pre_dep_max_boundary) continue;
            if (!pre_dep_need_state && store.GroupIsState(dep_key.group_id)) continue;
            if (seen_pub_deps.insert(dep_key).second) {
                required_published.emplace_back(dep_boundary, dep_key);
            }
        }
        for (const auto& [dep_boundary, dep_key] : branch.disk_deps) {
            if (dep_boundary > pre_dep_max_boundary) continue;
            if (!pre_dep_need_state && store.GroupIsState(dep_key.group_id)) continue;
            if (!seen_pub_deps.insert(dep_key).second) continue;
            if (chosen.contains(dep_key)) {
                required_published.emplace_back(dep_boundary, dep_key);
                continue;
            }
            if (!pinned_disk_deps.contains(dep_key)) {
                CacheBlockRef pin = coordinator_.Disk().AcquireDiskCachedBlock(dep_key);
                if (!pin) {
                    // An earlier branch placed in this ticket evicted this
                    // prerequisite from Disk; do not pack this branch with it.
                    return PlaceOutcome::kFailed;
                }
                new_disk_dep_specs.emplace_back(dep_boundary, dep_key);
                new_disk_pins.push_back(std::move(pin));
            } else if (!coordinator_.Disk().ContainsDiskCachedBlock(dep_key)) {
                return PlaceOutcome::kFailed;
            }
            required_published.emplace_back(dep_boundary, dep_key);
        }

        std::vector<std::pair<std::int32_t, CacheKey>> required_device;
        std::unordered_set<CacheKey, CacheKeyHash> seen_dev_deps;
        for (const auto& [dep_boundary, dep_key] : branch.device_deps) {
            if (dep_boundary > pre_dep_max_boundary) continue;
            if (!pre_dep_need_state && store.GroupIsState(dep_key.group_id)) continue;
            if (seen_dev_deps.insert(dep_key).second) {
                required_device.emplace_back(dep_boundary, dep_key);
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
        for (const auto& [_, key] : new_rows) {
            auto source = store.Groups()[key.group_id].Index().AcquireCleaningSource(host_pool, key);
            FatalCheck(static_cast<bool>(source), "a dirty Host entry has a block");
            const auto group = static_cast<std::int32_t>(key.group_id);
            groups.push_back(key.group_id);
            // The Disk copy lives in its Host source's bucket (same owner).
            buckets.push_back(coordinator_.Allocator(group).BucketOf(source.Block()->Location()));
            metadata.push_back(
                *store.Groups()[key.group_id].Index().MetadataFor(host_pool, source.Block()->Location()));
            sources.push_back(std::move(source));
        }

        // Never evict a Disk entry backing a counted clean-reserve Host parent
        // (including any multi-State sibling whose Host sibling is in a counted
        // parent) so cleaning only consumes free Disk space or non-reserve victims.
        DiskCache::VictimAvoidPredicate avoid_clean_parent;
        if (disk_pool != nullptr && !reserve.counted_disk_clean_parents.empty()) {
            const bool multi_state = store.NumStateGroups() > 1;
            avoid_clean_parent = [&, multi_state](std::uint32_t gid, CacheBlockLocation disk_loc) {
                const auto vkey = store.Groups()[gid].Index().KeyOf(*disk_pool, disk_loc);
                if (!vkey) return false;
                const auto hentry = store.Groups()[gid].Index().Inspect(host_pool, *vkey);
                if (hentry && reserve.counted_disk_clean_parents.contains(hentry->location.lcm_block_id)) {
                    return true;
                }
                if (multi_state && store.GroupIsState(gid)) {
                    for (std::size_t sg = 0; sg < store.Groups().size(); ++sg) {
                        if (sg == gid || !store.GroupIsState(sg)) continue;
                        const CacheKey skey{
                            .group_id = store.Groups()[sg].Id(), .content_hash = vkey->content_hash, .page_offset = 0};
                        const auto sibling = store.Groups()[sg].Index().Inspect(host_pool, skey);
                        if (sibling && reserve.counted_disk_clean_parents.contains(sibling->location.lcm_block_id)) {
                            return true;
                        }
                    }
                }
                return false;
            };
        }

        DiskCache::DiskAllocationBatch allocation =
            coordinator_.Disk().AcquireDiskBlocksPrefix(groups, buckets, avoid_clean_parent);
        std::size_t kept = 0;
        while (kept < new_rows.size() && allocation.blocks[kept]) {
            ++kept;
        }
        if (kept == 0) {
            return allocation.declined_eviction ? PlaceOutcome::kDeclinedByReserve : PlaceOutcome::kFailed;
        }
        for (std::size_t r = kept; r < new_rows.size(); ++r) {
            skipped_keys.insert(new_rows[r].second);
        }

        const std::size_t first_row = ticket.keys.size();
        std::int32_t max_kept_boundary = 0;
        bool has_kept_state = false;
        bool kept_reaches_tip = false;
        for (std::size_t r = 0; r < kept; ++r) {
            const auto& [boundary_tokens, key] = new_rows[r];
            chosen.insert(key);
            if (branch.tip_hash.has_value() && key.content_hash == *branch.tip_hash) {
                kept_reaches_tip = true;
            }
            ticket.keys.push_back(key);
            ticket.cleaning_sources.push_back(std::move(sources[r]));
            ticket.disk_blocks.push_back(std::move(allocation.blocks[r]));
            ticket.metadata.push_back(metadata[r]);
            max_kept_boundary = std::max(max_kept_boundary, boundary_tokens);
            if (store.GroupIsState(key.group_id)) has_kept_state = true;
        }
        const std::size_t past_end_row = ticket.keys.size();

        const std::int32_t post_dep_max_boundary = repair_branch && branch.tip_hash.has_value()
                                                       ? std::max(max_kept_boundary, branch.tip_boundary_tokens)
                                                       : max_kept_boundary;
        const bool post_dep_need_state = has_kept_state || repair_state;
        Ticket::Branch tb{.first_row = first_row, .past_end_row = past_end_row};
        if (branch.tip_hash.has_value() && branch.tip_tail_tokens > 0 &&
            (kept_reaches_tip || repair_branch || max_kept_boundary < config_.min_clean_tokens ||
             config_.require_reuse_for_cleaning)) {
            tb.required_tail_hash = *branch.tip_hash;
        }
        for (const auto& [dep_boundary, dep_key] : required_published) {
            if (dep_boundary <= post_dep_max_boundary &&
                (post_dep_need_state || !store.GroupIsState(dep_key.group_id))) {
                tb.required_published_deps.push_back(dep_key);
            }
        }
        for (const auto& [dep_boundary, dep_key] : required_device) {
            if (dep_boundary <= post_dep_max_boundary &&
                (post_dep_need_state || !store.GroupIsState(dep_key.group_id))) {
                tb.required_device_deps.push_back(dep_key);
            }
        }
        for (std::size_t d = 0; d < new_disk_dep_specs.size(); ++d) {
            const auto& [dep_boundary, dep_key] = new_disk_dep_specs[d];
            if (dep_boundary <= post_dep_max_boundary &&
                (post_dep_need_state || !store.GroupIsState(dep_key.group_id))) {
                pinned_disk_deps.insert(dep_key);
                tb.disk_dependencies.push_back(std::move(new_disk_pins[d]));
            }
        }
        ticket.branches.push_back(std::move(tb));
        const bool partial = kept < new_rows.size() || credit_truncated || ticket.keys.size() >= credits;
        return partial ? PlaceOutcome::kPlacedPartial : PlaceOutcome::kPlacedFull;
    };

    // Returns true to keep scanning more candidates, false to stop.
    const auto feed_branch = [&](const PlannedBranch& branch) -> bool {
        const PlaceOutcome outcome = try_place_branch(branch);
        switch (outcome) {
            case PlaceOutcome::kNoNewRows:
                return true;
            case PlaceOutcome::kDeclinedByReserve:
                if (placed) {
                    return false;
                }
                ++reserve_declines;
                return reserve_declines < kMaxReserveDeclines;
            case PlaceOutcome::kPlacedFull:
                placed = true;
                return ticket.keys.size() < credits;
            case PlaceOutcome::kPlacedPartial:
                placed = true;
                return false;
            case PlaceOutcome::kFailed:
                for (const auto& [_, key] : branch.rows) {
                    if (!chosen.contains(key) && dirty(key)) {
                        skipped_keys.insert(key);
                    }
                }
                if (placed) {
                    return false;
                }
                ++failed_attempts;
                return failed_attempts < kMaxPlacementAttempts;
        }
        return false;
    };

    if (store.UsesGds()) {
        // Collect ranked GDS candidates first so Planner finishes before any
        // Disk evictions mutate store residency, bounded by write credits and
        // the per-tick placement-failure budget.
        std::vector<PlannedBranch> branches;
        std::unordered_set<CacheKey, CacheKeyHash> planned_keys;
        VisitGdsHostCleaningCandidates(store, coordinator_.Evictor().GdsRanker(), [&](HostCleaningCandidate candidate) {
            // Gate only the recovery point, not its cold ancestor dependencies.
            // A skipped GDS candidate is rediscovered on the next cleaning pass.
            const auto* node = store.Boundaries().Find(candidate.hash);
            if (config_.min_clean_tokens > 0 || config_.require_reuse_for_cleaning) {
                if (node == nullptr) return true;
                const auto qualifies = [&](const CacheKey& key) {
                    if (key.content_hash != candidate.hash) return false;
                    const auto entry = store.Groups()[key.group_id].Index().Inspect(host_pool, key);
                    return entry && admits_entry(entry->metadata, key, *node);
                };
                const bool host_tip = std::ranges::any_of(candidate.keys, qualifies);
                // A published Disk tip already passed cleaning admission.
                // Its new tier-local entry does not inherit was_acquired; it
                // must still allow lost ancestor copies to be cleaned again.
                const bool disk_tip = node->boundary_tokens >= config_.min_clean_tokens &&
                                      std::ranges::any_of(candidate.disk_dependencies, [&](const CacheKey& key) {
                                          return key.content_hash == candidate.hash;
                                      });
                if (!host_tip && !disk_tip) return true;
            }
            if (std::ranges::any_of(candidate.keys, [&](const CacheKey& key) { return !mayClean(key); })) return true;
            // A queued write is not a published prerequisite: its ACK may
            // fail. Retry this closure after the existing write retires.
            if (std::ranges::any_of(candidate.keys, [&](const CacheKey& key) { return writing.contains(key); })) {
                return true;
            }
            // VisitGdsHostCleaningCandidates already yields dirty keys sorted by
            // (boundary_tokens asc, is_state asc, group_id asc, page_offset asc)
            // with pre-resolved boundary_tokens, avoiding O(K log K) hash lookups here.
            PlannedBranch branch{};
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
                if (coordinator_.Disk().ContainsDiskCachedBlock(key)) {
                    branch.disk_deps.emplace_back(boundary_tokens, key);
                    continue;
                }
                if (!dirty(key)) continue;
                branch.rows.emplace_back(boundary_tokens, key);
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
                    branch.disk_deps.emplace_back(boundary_tokens, key);
                }
                branches.push_back(std::move(branch));
            }
            if (planned_keys.size() >= credits && branches.size() >= kMaxPlacementAttempts) {
                return false;
            }
            return true;
        });

        for (const auto& branch : branches) {
            if (!feed_branch(branch)) break;
        }
    } else {
        // LRU write-back cleaning:
        // - For hybrid models (`NumStateGroups() > 0`), rank dirty Host
        //   checkpoints in `planHostSegments` order (aged rank, State epoch,
        //   boundary length), then repair dirty Host history needed by any
        //   qualifying Disk/Device checkpoints.
        // - For KV/SWA-only models (`NumStateGroups() == 0`), walk
        //   `CacheEvictionCandidates` in Host LRU order, with Disk-only tip
        //   repair when length/reuse gating skips a cold ancestor.
        // Every candidate validates its exact `recovery_route.h` `(split,
        // device_tail)` frontier and split Device/Host State prerequisites in
        // amortized O(1) per full-page node + O(window + sink), materializing
        // full chains only for validated branches.
        const std::int32_t page = store.PrefixGranularity();
        std::int32_t expected_closed_blocks = 0;
        for (const std::size_t g : store.RoutingHistoryGroups()) {
            expected_closed_blocks += store.BlocksPerBoundary(static_cast<std::int32_t>(g));
        }
        std::vector<std::size_t> swa_groups;
        std::int64_t max_sink_pages = 0;
        for (const std::size_t g : store.MatchOrder()) {
            if (store.GroupIsState(g) || store.Groups()[g].Matcher().IsPrefixClosed()) continue;
            swa_groups.push_back(g);
            const std::int32_t sink_blocks = store.Groups()[g].Allocator().KeptHeadBlocks();
            if (sink_blocks > 0) {
                const std::int64_t per_page = store.BlocksPerBoundary(static_cast<std::int32_t>(g));
                const std::int64_t pages = CeilDiv(static_cast<std::int64_t>(sink_blocks), per_page);
                max_sink_pages = std::max(max_sink_pages, pages);
            }
        }
        const std::int64_t max_sink_tokens = max_sink_pages * static_cast<std::int64_t>(page);

        enum class HdStatus : std::uint8_t { kDisk, kHostDirty, kBad };
        const auto device_cleanable = [&](std::size_t g, const CacheKey& key, bool is_state) -> bool {
            const auto dev_entry = store.Groups()[g].Index().Inspect(store.DevicePool(), key);
            if (!dev_entry || !MetadataIsCleanable(dev_entry->metadata)) return false;
            if (is_state && dev_entry->metadata.eviction.last_access_epoch == CacheStore::kSupersededAccessEpoch) {
                return false;
            }
            return true;
        };
        const auto host_or_disk_status = [&](std::size_t g, const CacheKey& key, bool is_state,
                                             const BoundaryTree::Node* hint_node = nullptr) -> HdStatus {
            const auto& index = store.Groups()[g].Index();
            if (disk_pool != nullptr && (hint_node == nullptr || hint_node->OnDisk()) &&
                index.Contains(*disk_pool, key)) {
                return HdStatus::kDisk;
            }
            if ((hint_node != nullptr && !hint_node->OnHost()) || writing.contains(key) ||
                store.PendingHostKeys().contains(key) || store.HasReservedHostKey(key)) {
                return HdStatus::kBad;
            }
            const auto host_entry = index.Inspect(host_pool, key);
            if (!host_entry || !MetadataIsCleanable(host_entry->metadata)) {
                return HdStatus::kBad;
            }
            if (is_state && host_entry->metadata.eviction.last_access_epoch == CacheStore::kSupersededAccessEpoch) {
                return HdStatus::kBad;
            }
            return HdStatus::kHostDirty;
        };

        // Per-full-page memoized summary (O(|V|) total across the tick):
        // answers chain validity, Device prefix-closed split, Host/Disk
        // validity in `[split, full)`, dirty presence, and O(1) sink ancestor
        // lookup without re-walking the chain for rejected candidates.
        struct PrefixSummary {
            bool valid_chain{false};
            std::int32_t device_full_split{0};
            std::int32_t max_bad_host_disk_tokens{0};
            std::int32_t max_dirty_full_tokens{0};
            const BoundaryTree::Node* sink_tip{nullptr};
        };
        std::unordered_map<const BoundaryTree::Node*, PrefixSummary> prefix_summaries;

        const auto get_prefix_summary = [&](const BoundaryTree::Node* deepest_full) -> const PrefixSummary& {
            if (const auto it = prefix_summaries.find(deepest_full); it != prefix_summaries.end()) {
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
                if (const auto it = prefix_summaries.find(cur); it != prefix_summaries.end()) {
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
                const std::int32_t expected_tokens = parent_tokens + page;
                if (!running.valid_chain || n->tail_tokens != 0 || n->boundary_tokens != expected_tokens) {
                    running = PrefixSummary{.valid_chain = false};
                } else {
                    bool all_dev = (running.device_full_split == parent_tokens) &&
                                   n->ClosedEntries(BoundaryTree::kDevice) == expected_closed_blocks;
                    const bool all_closed_on_disk =
                        disk_pool != nullptr && n->ClosedEntries(BoundaryTree::kDisk) == expected_closed_blocks;
                    const bool no_closed_on_host_or_disk = expected_closed_blocks > 0 &&
                                                           n->ClosedEntries(BoundaryTree::kDisk) == 0 &&
                                                           n->ClosedEntries(BoundaryTree::kHost) == 0;
                    bool any_bad = no_closed_on_host_or_disk;
                    bool any_dirty = false;
                    const bool need_hd_check = !all_closed_on_disk && !no_closed_on_host_or_disk;
                    if (all_dev || need_hd_check) {
                        for (const std::size_t g : store.RoutingHistoryGroups()) {
                            const std::int32_t per_page = store.BlocksPerBoundary(static_cast<std::int32_t>(g));
                            const auto group_id = store.Groups()[g].Id();
                            for (std::int32_t offset = 0; offset < per_page; ++offset) {
                                const CacheKey key{
                                    .group_id = group_id, .content_hash = n->hash, .page_offset = offset};
                                if (all_dev && !device_cleanable(g, key, /*is_state=*/false)) {
                                    all_dev = false;
                                }
                                if (need_hd_check) {
                                    const HdStatus st = host_or_disk_status(g, key, /*is_state=*/false, n);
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
                    if (max_sink_tokens > 0 && static_cast<std::int64_t>(n->boundary_tokens) <= max_sink_tokens) {
                        running.sink_tip = n;
                    }
                }
                prefix_summaries.emplace(n, running);
            }
            return prefix_summaries.at(deepest_full);
        };

        // Resolve the exact required keys for recovery point `(tip, include_state)`
        // matching `recovery_route.h:59-124`. Rejects dead tails, invalid
        // chains, missing/writing/pending/demoted prerequisites, and branches
        // with no dirty Host key in O(window + sink) + amortized O(1) prefix
        // summary before materializing any full chain.
        const auto resolve_branch = [&](const BoundaryTree::Node& tip,
                                        bool include_state) -> std::optional<PlannedBranch> {
            const std::int32_t tokens = tip.boundary_tokens;
            const std::int32_t tail_tokens = tip.tail_tokens;
            if (tokens <= 0 || tail_tokens < 0 || tail_tokens >= page || (tokens - tail_tokens) % page != 0) {
                return std::nullopt;
            }
            if (tail_tokens > 0 && !store.Boundaries().Tails().Contains(tip.hash)) {
                return std::nullopt;
            }
            const std::int32_t full = tokens - tail_tokens;
            const std::int32_t full_pages = full / page;
            const BoundaryTree::Node* deepest_full = tail_tokens > 0 ? tip.parent : &tip;
            if (full_pages == 0) {
                if (tip.parent != nullptr) return std::nullopt;
            } else if (deepest_full == nullptr) {
                return std::nullopt;
            }

            bool has_dirty_non_full = false;
            if (include_state && tip.StateEntries(BoundaryTree::kDisk) < store.NumStateGroups()) {
                for (const std::size_t g : store.MatchOrder()) {
                    if (!store.GroupIsState(g)) continue;
                    const CacheKey key{.group_id = store.Groups()[g].Id(), .content_hash = tip.hash, .page_offset = 0};
                    const HdStatus st = host_or_disk_status(g, key, /*is_state=*/true, &tip);
                    if (st == HdStatus::kHostDirty) {
                        has_dirty_non_full = true;
                    } else if (st == HdStatus::kBad &&
                               (!tip.OnDevice() || !device_cleanable(g, key, /*is_state=*/true))) {
                        return std::nullopt;
                    }
                }
            }

            const PrefixSummary* full_summary = full_pages > 0 ? &get_prefix_summary(deepest_full) : nullptr;
            if (full_summary != nullptr && (!full_summary->valid_chain || deepest_full->boundary_tokens != full)) {
                return std::nullopt;
            }

            // Collect bounded SWA full-page nodes (window + sink) without walking
            // the full L-page prefix chain.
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
            if (!swa_groups.empty()) {
                swa_ranges.reserve(swa_groups.size());
                for (const std::size_t g : swa_groups) {
                    const auto group_i = static_cast<std::int32_t>(g);
                    const std::int32_t grain = store.Geometry()[g].BlockGranularity();
                    const std::int32_t per_page = store.BlocksPerBoundary(group_i);
                    const CacheStore::BlockRange window = store.SlidingWindowBlocks(group_i, tokens);
                    const CacheStore::BlockRange sink = store.SinkBlocksBelow(group_i, window);
                    swa_ranges.push_back(SwaGroupRanges{
                        .group = g, .grain = grain, .per_page = per_page, .sink = sink, .window = window});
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
                const auto tip_pages = static_cast<std::size_t>(cur->boundary_tokens / page);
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
            // matching `recovery_route.h:64-94`.
            std::int32_t split = full_summary != nullptr ? full_summary->device_full_split : 0;
            for (const auto& sr : swa_ranges) {
                const auto group_id = store.Groups()[sr.group].Id();
                for (const CacheStore::BlockRange range : {sr.sink, sr.window}) {
                    const std::int32_t end = std::min(range.past_end, split / sr.grain);
                    for (std::int32_t b = range.first; b < end; ++b) {
                        const BoundaryTree::Node* bn = swa_node_at(b / sr.per_page);
                        const CacheKey key{
                            .group_id = group_id, .content_hash = bn->hash, .page_offset = b % sr.per_page};
                        if (!device_cleanable(sr.group, key, /*is_state=*/false)) {
                            const auto at = static_cast<std::int64_t>(b) * sr.grain;
                            split = static_cast<std::int32_t>(at - at % page);
                            break;
                        }
                    }
                }
            }

            bool device_tail = (split == full);
            if (tail_tokens > 0 && device_tail) {
                for (const std::size_t g : store.MatchOrder()) {
                    if (store.GroupIsState(g)) continue;
                    const auto group_i = static_cast<std::int32_t>(g);
                    const auto group_id = store.Groups()[g].Id();
                    const std::int32_t first = store.FirstTailBlockNeeded(group_i, tail_tokens);
                    const std::int32_t end = store.TailBlocksFor(group_i, tail_tokens);
                    for (std::int32_t offset = first; offset < end; ++offset) {
                        const CacheKey key{.group_id = group_id, .content_hash = tip.hash, .page_offset = offset};
                        if (!device_cleanable(g, key, /*is_state=*/false)) {
                            device_tail = false;
                            break;
                        }
                    }
                    if (!device_tail) break;
                }
            }

            // O(1) Full KV validation in `[split, full)`.
            if (full_summary != nullptr && full_summary->max_bad_host_disk_tokens > split) {
                return std::nullopt;
            }

            // Validate bounded SWA blocks and tail blocks.
            for (const auto& sr : swa_ranges) {
                const auto group_id = store.Groups()[sr.group].Id();
                const std::int32_t split_blocks = split / sr.grain;
                const std::int32_t full_blocks = full / sr.grain;
                const std::int32_t first_tail_needed =
                    tail_tokens > 0 ? store.FirstTailBlockNeeded(static_cast<std::int32_t>(sr.group), tail_tokens) : 0;
                for (const CacheStore::BlockRange range : {sr.sink, sr.window}) {
                    for (std::int32_t b = range.first; b < range.past_end; ++b) {
                        const BoundaryTree::Node* bn = swa_node_at(b / sr.per_page);
                        const CacheKey key{
                            .group_id = group_id, .content_hash = bn->hash, .page_offset = b % sr.per_page};
                        const bool is_tail_sink = b >= full_blocks && (b - full_blocks) < first_tail_needed;
                        if (device_tail && is_tail_sink && !device_cleanable(sr.group, key, /*is_state=*/false)) {
                            // `recovery_route.h:118` requires tail sink blocks
                            // on Device whenever `device_tail` is true.
                            return std::nullopt;
                        }
                        const HdStatus st = host_or_disk_status(sr.group, key, /*is_state=*/false);
                        if (st == HdStatus::kHostDirty) {
                            has_dirty_non_full = true;
                        } else if (st == HdStatus::kBad) {
                            const bool allow_dev = (b < split_blocks) || (b >= full_blocks && device_tail);
                            if (!allow_dev || !device_cleanable(sr.group, key, /*is_state=*/false)) {
                                return std::nullopt;
                            }
                        }
                    }
                }
            }
            if (tail_tokens > 0) {
                for (const std::size_t g : store.RoutingHistoryGroups()) {
                    const auto group_id = store.Groups()[g].Id();
                    const std::int32_t end = store.TailBlocksFor(static_cast<std::int32_t>(g), tail_tokens);
                    for (std::int32_t offset = 0; offset < end; ++offset) {
                        const CacheKey key{.group_id = group_id, .content_hash = tip.hash, .page_offset = offset};
                        const HdStatus st = host_or_disk_status(g, key, /*is_state=*/false);
                        if (st == HdStatus::kHostDirty) {
                            has_dirty_non_full = true;
                        } else if (st == HdStatus::kBad && (!device_tail || !device_cleanable(g, key, false))) {
                            return std::nullopt;
                        }
                    }
                }
            }

            if (!has_dirty_non_full && (full_summary == nullptr || full_summary->max_dirty_full_tokens == 0)) {
                return std::nullopt;
            }

            // Validated non-empty branch: materialize rows, disk_deps, and
            // device_deps. Derive prerequisite tiers from the resolved recovery
            // route so Disk copies redundant with the Device prefix are tracked
            // as Device prerequisites instead of over-pinning Disk blocks.
            PlannedBranch branch{
                .tip_hash = tip.hash, .tip_boundary_tokens = tip.boundary_tokens, .tip_tail_tokens = tip.tail_tokens};
            const auto emit_key = [&](const BoundaryTree::Node& bn, std::size_t g, const CacheKey& key, bool is_state,
                                      bool supplied_by_device) -> bool {
                const HdStatus st = host_or_disk_status(g, key, is_state);
                const bool is_tip_key = (&bn == &tip);
                if (st == HdStatus::kDisk) {
                    // Keep the tip's own existing Disk entries pinned in
                    // `disk_deps` even when also resident on Device so repair
                    // placement cannot evict the tip it is repairing.
                    if (!is_tip_key && supplied_by_device && device_cleanable(g, key, is_state)) {
                        branch.device_deps.emplace_back(bn.boundary_tokens, key);
                    } else {
                        branch.disk_deps.emplace_back(bn.boundary_tokens, key);
                    }
                } else if (st == HdStatus::kHostDirty) {
                    branch.rows.emplace_back(bn.boundary_tokens, key);
                } else if (device_cleanable(g, key, is_state)) {
                    branch.device_deps.emplace_back(bn.boundary_tokens, key);
                } else {
                    // An earlier branch placed in this tick evicted a Disk-only
                    // prefix entry cached in `prefix_summaries`; reject this
                    // stale branch rather than poisoning the ticket at issue.
                    return false;
                }
                return true;
            };

            bool any_dirty_state = false;
            bool any_existing_state = false;
            if (include_state) {
                for (const std::size_t g : store.MatchOrder()) {
                    if (!store.GroupIsState(g)) continue;
                    const CacheKey key{.group_id = store.Groups()[g].Id(), .content_hash = tip.hash, .page_offset = 0};
                    const HdStatus st = host_or_disk_status(g, key, /*is_state=*/true);
                    if (st == HdStatus::kHostDirty) {
                        any_dirty_state = true;
                    } else {
                        any_existing_state = true;
                    }
                    // Each State group resolves independently on Device vs Disk
                    // in recovery_route.h; avoid pinning a duplicate Disk State
                    // when cleanable Device State already covers it.
                    if (!emit_key(tip, g, key, /*is_state=*/true, /*supplied_by_device=*/true)) return std::nullopt;
                }
            }
            if (full_pages > 0 && !store.RoutingHistoryGroups().empty()) {
                for (const BoundaryTree::Node* bn = deepest_full; bn != nullptr; bn = bn->parent) {
                    const bool on_device_prefix = bn->boundary_tokens <= split;
                    for (const std::size_t g : store.RoutingHistoryGroups()) {
                        const std::int32_t per_page = store.BlocksPerBoundary(static_cast<std::int32_t>(g));
                        const auto group_id = store.Groups()[g].Id();
                        for (std::int32_t offset = 0; offset < per_page; ++offset) {
                            const CacheKey key{.group_id = group_id, .content_hash = bn->hash, .page_offset = offset};
                            if (!emit_key(*bn, g, key, /*is_state=*/false, on_device_prefix)) return std::nullopt;
                        }
                    }
                }
            }
            if (tail_tokens > 0) {
                for (const std::size_t g : store.RoutingHistoryGroups()) {
                    const auto group_id = store.Groups()[g].Id();
                    const std::int32_t end = store.TailBlocksFor(static_cast<std::int32_t>(g), tail_tokens);
                    for (std::int32_t offset = 0; offset < end; ++offset) {
                        const CacheKey key{.group_id = group_id, .content_hash = tip.hash, .page_offset = offset};
                        if (!emit_key(tip, g, key, /*is_state=*/false, device_tail)) return std::nullopt;
                    }
                }
            }
            for (const auto& sr : swa_ranges) {
                const auto group_id = store.Groups()[sr.group].Id();
                const std::int32_t split_blocks = split / sr.grain;
                const std::int32_t full_blocks = full / sr.grain;
                for (const CacheStore::BlockRange range : {sr.sink, sr.window}) {
                    for (std::int32_t b = range.first; b < range.past_end; ++b) {
                        const BoundaryTree::Node* bn = swa_node_at(b / sr.per_page);
                        const CacheKey key{
                            .group_id = group_id, .content_hash = bn->hash, .page_offset = b % sr.per_page};
                        const bool on_device_route = (b < split_blocks) || (b >= full_blocks && device_tail);
                        if (!emit_key(*bn, sr.group, key, /*is_state=*/false, on_device_route)) return std::nullopt;
                    }
                }
            }

            if (branch.rows.empty()) return std::nullopt;
            const auto has_tip_key = [&](const auto& deps) {
                return std::ranges::any_of(deps, [&](const auto& d) { return d.second.content_hash == tip.hash; });
            };
            const bool any_dirty_on_tip = has_tip_key(branch.rows);
            branch.tip_has_existing_state = include_state && !any_dirty_state && any_existing_state;
            branch.is_repair = branch.tip_has_existing_state || has_tip_key(branch.disk_deps) ||
                               (!any_dirty_on_tip && has_tip_key(branch.device_deps));
            std::ranges::sort(branch.rows, [&](const auto& a, const auto& b) {
                return std::tuple{a.first, store.GroupIsState(a.second.group_id), a.second.group_id,
                                  a.second.page_offset} < std::tuple{b.first, store.GroupIsState(b.second.group_id),
                                                                     b.second.group_id, b.second.page_offset};
            });
            return branch;
        };

        const auto is_qualifying_repair_tip = [&](const BoundaryTree::Node& n, bool& out_include_state) -> bool {
            out_include_state = false;
            if (disk_pool == nullptr || n.boundary_tokens <= 0 || n.boundary_tokens < config_.min_clean_tokens) {
                return false;
            }
            if (n.tail_tokens > 0 && !store.Boundaries().Tails().Contains(n.hash)) {
                return false;
            }
            if (store.NumStateGroups() > 0) {
                if (n.StateEntries(BoundaryTree::kDisk) == store.NumStateGroups()) {
                    // Include Disk State in `branch.disk_deps` so Disk placement
                    // pins the repair checkpoint and ACK validates it.
                    out_include_state = true;
                    return true;
                }
                if (n.StateEntries(BoundaryTree::kDisk) == 0 && n.StateEntries(BoundaryTree::kDevice) == 0) {
                    return false;
                }
                const bool disk_checkpoint = n.StateEntries(BoundaryTree::kDisk) > 0;
                for (std::size_t sg = 0; sg < store.Groups().size(); ++sg) {
                    if (!store.GroupIsState(sg)) continue;
                    const CacheKey skey{.group_id = store.Groups()[sg].Id(), .content_hash = n.hash, .page_offset = 0};
                    if (store.Groups()[sg].Index().Contains(*disk_pool, skey)) continue;
                    const auto dev_entry = store.Groups()[sg].Index().Inspect(store.DevicePool(), skey);
                    if (!dev_entry || !MetadataIsCleanable(dev_entry->metadata) ||
                        dev_entry->metadata.eviction.last_access_epoch == CacheStore::kSupersededAccessEpoch) {
                        return false;
                    }
                    if (!disk_checkpoint && !admits_entry(dev_entry->metadata, skey, n)) {
                        return false;
                    }
                }
                out_include_state = true;
                return true;
            }
            if (!n.OnDisk()) return false;
            bool all_on_disk = true;
            store.ForEachBoundaryKey(CacheKey{.content_hash = n.hash}, n.tail_tokens,
                                     [&](std::size_t g, const CacheKey& key) {
                                         if (!all_on_disk) return;
                                         if (!store.Groups()[g].Index().Contains(*disk_pool, key)) {
                                             all_on_disk = false;
                                         }
                                     });
            return all_on_disk;
        };

        // For KV/SWA-only mode, memoize whether a subtree contains any
        // qualifying Disk tip so empty subtrees prune in O(1). Across all
        // repair searches in a tick, `exhausted_repair_subtrees` prunes
        // subtrees whose repair tips have all been visited or proven dead so
        // shared prefixes do not trigger quadratic O(ancestors * subtree) BFS.
        std::unordered_map<const BoundaryTree::Node*, bool> has_disk_tip_cache;
        std::unordered_set<const BoundaryTree::Node*> exhausted_repair_subtrees;
        const auto subtree_has_repair_tip = [&](const BoundaryTree::Node* start) -> bool {
            if (start == nullptr || exhausted_repair_subtrees.contains(start)) return false;
            if (store.NumStateGroups() > 0) {
                return start->checkpoint_boundaries_in_subtree[BoundaryTree::kDisk] > 0 ||
                       start->checkpoint_boundaries_in_subtree[BoundaryTree::kDevice] > 0;
            }
            if (const auto it = has_disk_tip_cache.find(start); it != has_disk_tip_cache.end()) {
                return it->second;
            }
            struct Frame {
                const BoundaryTree::Node* node;
                const BoundaryTree::Node* next_child;
                bool has_tip;
            };
            bool unused_inc = false;
            std::vector<Frame> stack;
            stack.push_back(Frame{start, start->first_child, is_qualifying_repair_tip(*start, unused_inc)});
            while (!stack.empty()) {
                Frame& top = stack.back();
                if (const BoundaryTree::Node* child = top.next_child) {
                    top.next_child = child->next_sibling;
                    if (const auto it = has_disk_tip_cache.find(child); it != has_disk_tip_cache.end()) {
                        top.has_tip = top.has_tip || it->second;
                        continue;
                    }
                    stack.push_back(Frame{child, child->first_child, is_qualifying_repair_tip(*child, unused_inc)});
                    continue;
                }
                const bool found = top.has_tip;
                has_disk_tip_cache.emplace(top.node, found);
                stack.pop_back();
                if (!stack.empty()) stack.back().has_tip = stack.back().has_tip || found;
            }
            return has_disk_tip_cache.at(start);
        };

        std::unordered_set<const BoundaryTree::Node*> visited_tips;
        std::unordered_set<const BoundaryTree::Node*> failed_repair_tips;

        // Shallowest-first search across qualifying Disk/Device recovery tips
        // in `start`'s subtree, continuing past broken or unplaceable shallow
        // tips until one resolves and actually needs `required_key`.
        const auto find_resolvable_repair_branch = [&](const BoundaryTree::Node* start,
                                                       const CacheKey& required_key) -> std::optional<PlannedBranch> {
            if (start == nullptr || !subtree_has_repair_tip(start)) return std::nullopt;
            const auto req_group = static_cast<std::int32_t>(required_key.group_id);
            const bool req_is_swa = !store.GroupIsState(required_key.group_id) &&
                                    !store.Groups()[required_key.group_id].Matcher().IsPrefixClosed();
            std::int32_t req_block_index = 0;
            bool req_is_sink = false;
            if (req_is_swa) {
                const std::int32_t per_page = store.BlocksPerBoundary(req_group);
                const std::int32_t full_pages_before =
                    (start->boundary_tokens - start->tail_tokens) / page - (start->tail_tokens > 0 ? 0 : 1);
                req_block_index = std::max(0, full_pages_before) * per_page + required_key.page_offset;
                req_is_sink = req_block_index < store.Groups()[required_key.group_id].Allocator().KeptHeadBlocks();
            }

            struct QueueItem {
                std::int32_t boundary_tokens;
                std::uint64_t seq;
                const BoundaryTree::Node* node;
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
                    const CacheStore::BlockRange win = store.SlidingWindowBlocks(req_group, n->boundary_tokens);
                    if (win.first > req_block_index) {
                        // Every deeper descendant has an even higher window
                        // start and can never reference `required_key`.
                        any_pruned_or_skipped = true;
                        continue;
                    }
                }
                visited_in_search.push_back(n);
                if (!visited_tips.contains(n) && !failed_repair_tips.contains(n)) {
                    bool include_state = false;
                    if (!is_qualifying_repair_tip(*n, include_state)) {
                        failed_repair_tips.insert(n);
                    } else {
                        auto branch = resolve_branch(*n, include_state);
                        if (!branch) {
                            failed_repair_tips.insert(n);
                        } else if (std::ranges::any_of(branch->rows,
                                                       [&](const auto& row) { return row.second == required_key; })) {
                            visited_tips.insert(n);
                            return branch;
                        } else {
                            any_pruned_or_skipped = true;
                        }
                    }
                }
                for (const BoundaryTree::Node* child = n->first_child; child != nullptr; child = child->next_sibling) {
                    if (subtree_has_repair_tip(child)) {
                        pq.push(QueueItem{child->boundary_tokens, next_seq++, child});
                    }
                }
            }
            if (!any_pruned_or_skipped) {
                exhausted_repair_subtrees.insert(visited_in_search.begin(), visited_in_search.end());
            }
            return std::nullopt;
        };

        // Pre-rank hybrid Host checkpoints in `planHostSegments` order so LRU
        // cleaning prepares the same dirty checkpoints that Host segment
        // write-back will evict first.
        struct HybridCheckpointCandidate {
            const BoundaryTree::Node* node{nullptr};
            bool include_state{true};
            std::uint64_t rank_epoch{0};
            std::int32_t aged_distance{0};
            std::uint64_t aged_epoch{0};
            std::int32_t boundary_tokens{0};
            CacheBlockLocation first_location;
        };
        std::vector<HybridCheckpointCandidate> hybrid_candidates;
        bool has_repairable_state_entries = false;
        if (store.NumStateGroups() > 0) {
            const CheckpointAging aging = coordinator_.History().CheckpointAgingFor(CacheTier::kHost);
            std::unordered_set<const BoundaryTree::Node*> seen_ckpt_nodes;
            for (std::size_t g = 0; g < store.Groups().size(); ++g) {
                if (!store.GroupIsState(g)) continue;
                if ((disk_pool != nullptr && store.Groups()[g].Index().NumEntries(*disk_pool) > 0) ||
                    store.Groups()[g].Index().NumEntries(store.DevicePool()) > 0) {
                    has_repairable_state_entries = true;
                }
                store.Groups()[g].Index().ForEachEntryWithBoundary(
                    host_pool, [&](const CacheKey& key, const PrefixCacheIndex::CachedBlockSnapshot& entry,
                                   const BoundaryTree::Node* bound_node) {
                        if (entry.pinned) return;
                        const BoundaryTree::Node* node =
                            bound_node != nullptr ? bound_node : store.Boundaries().Find(key.content_hash);
                        if (node == nullptr) return;
                        if (config_.min_clean_tokens > 0 && node->boundary_tokens > 0 &&
                            node->boundary_tokens < config_.min_clean_tokens) {
                            return;
                        }
                        if (config_.require_reuse_for_cleaning && !entry.metadata.eviction.was_acquired &&
                            !node->OnDisk()) {
                            return;
                        }
                        if (!seen_ckpt_nodes.insert(node).second) return;
                        if (node->tail_tokens > 0 && !store.Boundaries().Tails().Contains(node->hash)) return;

                        std::uint64_t state_epoch = 0;
                        std::optional<CacheBlockLocation> first_loc;
                        bool any_dirty = false;
                        bool any_uncleanable = false;
                        bool all_dirty_admitted = true;
                        bool any_state_on_disk = false;
                        std::int32_t present_on_any_tier = 0;
                        std::int32_t present_on_disk_or_device = 0;
                        const bool node_on_disk = node->OnDisk();
                        const bool node_on_device = node->OnDevice();
                        for (std::size_t sg = 0; sg < store.Groups().size(); ++sg) {
                            if (!store.GroupIsState(sg)) continue;
                            const CacheKey skey{
                                .group_id = store.Groups()[sg].Id(), .content_hash = node->hash, .page_offset = 0};
                            const auto sentry = store.Groups()[sg].Index().Inspect(host_pool, skey);
                            const bool on_disk = node_on_disk && disk_pool != nullptr &&
                                                 store.Groups()[sg].Index().Contains(*disk_pool, skey);
                            const bool on_device = node_on_device && device_cleanable(sg, skey, /*is_state=*/true);
                            if (on_disk) any_state_on_disk = true;
                            if (on_disk || on_device) ++present_on_disk_or_device;
                            if (sentry || on_disk || on_device) ++present_on_any_tier;
                            if (!sentry) continue;
                            if (!sentry->pinned) {
                                state_epoch = std::max(state_epoch, sentry->metadata.eviction.last_access_epoch);
                                if (!first_loc) {
                                    first_loc = sentry->location;
                                }
                            }
                            if (on_disk) continue;
                            any_dirty = true;
                            if (sentry->pinned || writing.contains(skey) || store.PendingHostKeys().contains(skey) ||
                                store.HasReservedHostKey(skey) || !MetadataIsCleanable(sentry->metadata) ||
                                sentry->metadata.eviction.last_access_epoch == CacheStore::kSupersededAccessEpoch) {
                                any_uncleanable = true;
                            } else if (!admits_entry(sentry->metadata, skey, *node)) {
                                all_dirty_admitted = false;
                            }
                        }
                        if (!first_loc) return;
                        bool include_state = false;
                        if (any_dirty) {
                            if (any_uncleanable || !all_dirty_admitted) return;
                            // Every State group must be covered on Host, Disk,
                            // or Device (matching `recovery_route.h:104-108`).
                            if (present_on_any_tier < store.NumStateGroups()) return;
                            include_state = true;
                        } else if (node->StateEntries(BoundaryTree::kDisk) == store.NumStateGroups() &&
                                   node->boundary_tokens >= config_.min_clean_tokens) {
                            // Host State is already clean on Disk; include Disk
                            // State in `branch.disk_deps` while repairing lost
                            // Disk KV/SWA ancestors underneath it.
                            include_state = true;
                        } else if (any_state_on_disk && present_on_disk_or_device == store.NumStateGroups() &&
                                   node->boundary_tokens >= config_.min_clean_tokens) {
                            include_state = true;
                        } else {
                            return;
                        }

                        std::uint64_t rank_epoch = state_epoch;
                        std::int32_t aged_distance = 0;
                        std::uint64_t aged_epoch = 0;
                        if (aging.tree != nullptr && state_epoch >= aging.cutoff_epoch) {
                            aged_distance = aging.tree->AgedDistance(node->hash, CacheTier::kHost);
                            if (aged_distance != 0) {
                                rank_epoch = aging.cutoff_epoch;
                                aged_epoch = state_epoch;
                            }
                        }
                        hybrid_candidates.push_back(HybridCheckpointCandidate{
                            .node = node,
                            .include_state = include_state,
                            .rank_epoch = rank_epoch,
                            .aged_distance = aged_distance,
                            .aged_epoch = aged_epoch,
                            .boundary_tokens = node->boundary_tokens,
                            .first_location = *first_loc,
                        });
                    });
            }
            std::ranges::sort(hybrid_candidates, [](const auto& a, const auto& b) {
                return std::tuple{a.rank_epoch,
                                  -a.aged_distance,
                                  a.aged_epoch,
                                  a.boundary_tokens,
                                  a.first_location.lcm_block_id,
                                  a.first_location.slot_index} < std::tuple{b.rank_epoch,
                                                                            -b.aged_distance,
                                                                            b.aged_epoch,
                                                                            b.boundary_tokens,
                                                                            b.first_location.lcm_block_id,
                                                                            b.first_location.slot_index};
            });
        }

        bool keep_scanning = true;
        if (store.NumStateGroups() > 0) {
            for (const auto& cand : hybrid_candidates) {
                if (!keep_scanning) break;
                if (!visited_tips.insert(cand.node).second) continue;
                auto branch = resolve_branch(*cand.node, cand.include_state);
                if (!branch) continue;
                keep_scanning = feed_branch(*branch);
            }
            // Repair dirty Host history needed by Disk-only or split
            // Disk/Device checkpoints whose State already left Host. Skip the
            // full-Host LRU scan once a primary write op is already placed for
            // this tick; the next tick will revisit remaining work immediately.
            if (!placed && keep_scanning && has_repairable_state_entries) {
                std::vector<std::uint32_t> history_groups;
                history_groups.reserve(store.Groups().size());
                for (const auto& group : store.Groups()) {
                    if (!store.GroupIsState(group.Id())) {
                        history_groups.push_back(group.Id());
                    }
                }
                std::pmr::monotonic_buffer_resource scratch;
                const CacheEvictionCandidates::LocationSet empty_locations{&scratch};
                CacheEvictionCandidates candidates{store.Groups(), history_groups, host_pool, CheckpointAging{}};
                if (repair_scan_resume_epoch_) {
                    candidates.SeekAfterEpoch(*repair_scan_resume_epoch_);
                }
                std::unordered_set<NodeGroupKey, NodeGroupKeyHash> checked_history;
                std::size_t raw_steps = 0;
                std::size_t repair_candidates = 0;
                std::optional<std::uint64_t> last_seen_epoch;
                std::optional<std::uint64_t> last_completed_epoch;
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
                    if (last_seen_epoch && candidate->last_access_epoch != *last_seen_epoch) {
                        last_completed_epoch = last_seen_epoch;
                    }
                    last_seen_epoch = candidate->last_access_epoch;
                    const auto& index = store.Groups()[candidate->group_id].Index();
                    const BoundaryTree::Node* node = index.BoundaryOf(host_pool, candidate->location);
                    if (node == nullptr || !subtree_has_repair_tip(node)) continue;
                    const auto key = index.KeyOf(host_pool, candidate->location);
                    if (!key || chosen.contains(*key) || writing.contains(*key)) continue;
                    if (node->OnDisk() && disk_pool != nullptr && index.Contains(*disk_pool, *key)) continue;
                    if (!mayClean(*key)) continue;
                    const bool prefix_closed = store.Groups()[key->group_id].Matcher().IsPrefixClosed();
                    const NodeGroupKey dedup_key{
                        .node = node,
                        .group_id = prefix_closed ? std::numeric_limits<std::uint32_t>::max() : key->group_id,
                        .page_offset = prefix_closed ? 0 : key->page_offset,
                    };
                    if (!checked_history.insert(dedup_key).second) continue;
                    ++repair_candidates;
                    while (keep_scanning) {
                        auto branch = find_resolvable_repair_branch(node, *key);
                        if (!branch) break;
                        keep_scanning = feed_branch(*branch);
                        if (placed) break;
                    }
                }
                if (!placed) {
                    if (hit_scan_budget && (last_completed_epoch || last_seen_epoch)) {
                        // Resume strictly after the last fully scanned epoch so
                        // remaining entries in a straddling epoch are never
                        // skipped; fall back to `last_seen_epoch` only when one
                        // epoch alone consumed the entire budget.
                        repair_scan_resume_epoch_ = last_completed_epoch ? *last_completed_epoch : *last_seen_epoch;
                    } else {
                        repair_scan_resume_epoch_.reset();
                    }
                }
            }
        } else {
            const auto node_is_host_tip = [&](const BoundaryTree::Node& node) -> bool {
                if (config_.min_clean_tokens == 0 && !config_.require_reuse_for_cleaning) return true;
                if (node.boundary_tokens < config_.min_clean_tokens) return false;
                if (!config_.require_reuse_for_cleaning) return true;
                bool any_dirty_on_node = false;
                bool all_dirty_reused = true;
                store.ForEachBoundaryKey(
                    CacheKey{.content_hash = node.hash}, node.tail_tokens, [&](std::size_t g, const CacheKey& bkey) {
                        if (!all_dirty_reused) return;
                        const auto entry = store.Groups()[g].Index().Inspect(host_pool, bkey);
                        if (!entry) return;
                        if (disk_pool != nullptr && store.Groups()[g].Index().Contains(*disk_pool, bkey)) {
                            return;
                        }
                        any_dirty_on_node = true;
                        if (!admits_entry(entry->metadata, bkey, node)) all_dirty_reused = false;
                    });
                return any_dirty_on_node && all_dirty_reused;
            };

            std::unordered_set<NodeGroupKey, NodeGroupKeyHash> checked_nodes;
            const auto make_dedup_key = [&](const BoundaryTree::Node* node, const CacheKey& key) {
                const bool prefix_closed = store.Groups()[key.group_id].Matcher().IsPrefixClosed();
                return NodeGroupKey{
                    .node = node,
                    .group_id = prefix_closed ? std::numeric_limits<std::uint32_t>::max() : key.group_id,
                    .page_offset = prefix_closed ? 0 : key.page_offset,
                };
            };

            // Phase 1: Walk Host leaves in `planHostSegments` victim order
            // (peeling clean Host leaves to expose their parents) so KV-only
            // cleaning prepares the actual next Host victim before interior
            // pages blocked behind newer dirty leaves.
            struct LeafCandidate {
                bool is_dirty{false};
                std::uint64_t epoch{0};
                std::int32_t boundary_tokens{0};
                CacheBlockLocation first_location;
                const BoundaryTree::Node* node{nullptr};
                bool operator>(const LeafCandidate& other) const noexcept {
                    return std::tuple{is_dirty, epoch, boundary_tokens, first_location.lcm_block_id,
                                      first_location.slot_index} >
                           std::tuple{other.is_dirty, other.epoch, other.boundary_tokens,
                                      other.first_location.lcm_block_id, other.first_location.slot_index};
                }
            };
            std::priority_queue<LeafCandidate, std::vector<LeafCandidate>, std::greater<>> leaf_pq;
            std::unordered_set<const BoundaryTree::Node*> queued_leaves;
            std::unordered_set<const BoundaryTree::Node*> peeled_leaves;
            const auto try_push_leaf = [&](const BoundaryTree::Node* node) {
                if (node == nullptr || !node->OnHost() || !queued_leaves.insert(node).second) return;
                bool any_entry = false;
                bool any_pinned = false;
                bool any_dirty = false;
                std::uint64_t newest_ep = 0;
                std::optional<CacheBlockLocation> first_loc;
                store.ForEachBoundaryKey(
                    CacheKey{.content_hash = node->hash}, node->tail_tokens, [&](std::size_t g, const CacheKey& bkey) {
                        const auto entry = store.Groups()[g].Index().Inspect(host_pool, bkey);
                        if (!entry) return;
                        any_entry = true;
                        if (entry->pinned) any_pinned = true;
                        newest_ep = std::max(newest_ep, entry->metadata.eviction.last_access_epoch);
                        if (!first_loc) {
                            first_loc = entry->location;
                        }
                        if (disk_pool == nullptr || !store.Groups()[g].Index().Contains(*disk_pool, bkey)) {
                            any_dirty = true;
                        }
                    });
                if (!any_entry || any_pinned || !first_loc) return;
                leaf_pq.push(LeafCandidate{
                    .is_dirty = any_dirty,
                    .epoch = newest_ep,
                    .boundary_tokens = node->boundary_tokens,
                    .first_location = *first_loc,
                    .node = node,
                });
            };
            for (const BoundaryTree::Node* leaf = store.Boundaries().FirstHostLeaf(); leaf != nullptr;
                 leaf = leaf->next_host_leaf) {
                try_push_leaf(leaf);
            }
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
                if (node_is_host_tip(*node)) {
                    if (visited_tips.insert(node).second) {
                        auto branch = resolve_branch(*node, /*include_state=*/false);
                        if (branch) {
                            handled_as_host_tip = true;
                            keep_scanning = feed_branch(*branch);
                        }
                    } else {
                        handled_as_host_tip = true;
                    }
                }
                if (!handled_as_host_tip && keep_scanning) {
                    store.ForEachBoundaryKey(CacheKey{.content_hash = node->hash}, node->tail_tokens,
                                             [&](std::size_t, const CacheKey& bkey) {
                                                 if (!keep_scanning || chosen.contains(bkey) || !dirty(bkey)) return;
                                                 if (!checked_nodes.insert(make_dedup_key(node, bkey)).second) return;
                                                 while (keep_scanning) {
                                                     auto branch = find_resolvable_repair_branch(node, bkey);
                                                     if (!branch) break;
                                                     keep_scanning = feed_branch(*branch);
                                                     if (placed) break;
                                                 }
                                             });
                }
            }

            // Phase 2: Fallback LRU scan for any remaining dirty unpinned
            // entries (e.g., interior entries under pinned leaves or SWA
            // window repairs not reachable from Phase 1).
            if (!placed && keep_scanning) {
                std::pmr::monotonic_buffer_resource scratch;
                const CacheEvictionCandidates::LocationSet empty_locations{&scratch};
                CacheEvictionCandidates candidates{store.Groups(), host_pool, CheckpointAging{}};
                if (repair_scan_resume_epoch_) {
                    candidates.SeekAfterEpoch(*repair_scan_resume_epoch_);
                }
                std::size_t raw_steps = 0;
                std::size_t repair_candidates = 0;
                std::optional<std::uint64_t> last_seen_epoch;
                std::optional<std::uint64_t> last_completed_epoch;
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
                    if (last_seen_epoch && candidate->last_access_epoch != *last_seen_epoch) {
                        last_completed_epoch = last_seen_epoch;
                    }
                    last_seen_epoch = candidate->last_access_epoch;
                    const auto& index = store.Groups()[candidate->group_id].Index();
                    const BoundaryTree::Node* node = index.BoundaryOf(host_pool, candidate->location);
                    const auto key = index.KeyOf(host_pool, candidate->location);
                    if (!key || chosen.contains(*key) || writing.contains(*key)) continue;
                    if (node == nullptr) {
                        node = store.Boundaries().Find(key->content_hash);
                        if (node == nullptr) continue;
                    }
                    if (node->OnDisk() && disk_pool != nullptr && index.Contains(*disk_pool, *key)) continue;
                    if (!mayClean(*key)) continue;
                    if (!checked_nodes.insert(make_dedup_key(node, *key)).second) continue;

                    bool handled_as_host_tip = false;
                    if (node_is_host_tip(*node)) {
                        ++repair_candidates;
                        if (visited_tips.insert(node).second) {
                            auto branch = resolve_branch(*node, /*include_state=*/false);
                            if (branch) {
                                handled_as_host_tip = true;
                                keep_scanning = feed_branch(*branch);
                            }
                        } else {
                            handled_as_host_tip = true;
                        }
                    }
                    if (!handled_as_host_tip && keep_scanning && subtree_has_repair_tip(node)) {
                        ++repair_candidates;
                        // Repair lost Disk ancestors under a qualifying
                        // Disk-only or Host-clean descendant.
                        while (keep_scanning) {
                            auto branch = find_resolvable_repair_branch(node, *key);
                            if (!branch) break;
                            keep_scanning = feed_branch(*branch);
                            if (placed) break;
                        }
                    }
                }
                if (!placed) {
                    if (hit_scan_budget && (last_completed_epoch || last_seen_epoch)) {
                        repair_scan_resume_epoch_ = last_completed_epoch ? *last_completed_epoch : *last_seen_epoch;
                    } else {
                        repair_scan_resume_epoch_.reset();
                    }
                }
            }
        }
    }

    for (const CacheKey& key : chosen) {
        skipped_keys.erase(key);
    }
    dropped_cleanings_ += std::min(skipped_keys.size(), credits);

    if (!placed) {
        if (consecutive_empty_scans_ < std::numeric_limits<std::uint32_t>::max()) {
            ++consecutive_empty_scans_;
        }
        if (woke_from_signal && consecutive_empty_wakeups_ < std::numeric_limits<std::uint32_t>::max()) {
            ++consecutive_empty_wakeups_;
        }
        const std::uint32_t shift = std::min<std::uint32_t>(consecutive_empty_scans_ - 1, 5);
        idle_scan_backoff_ticks_ =
            std::min<std::uint32_t>(kInitialIdleScanBackoffTicks << shift, kMaxIdleScanBackoffTicks);
        last_empty_scan_wake_ = captureCleaningWakeState();
        return;
    }
    resetIdleScanBackoff();

    const std::uint64_t id = nextId();
    commands_.push_back(command(id, ticket));
    operations_.emplace(id, std::move(ticket));
}

void DiskTransferManager::Quarantine(std::uint64_t op_id) {
    const auto it = operations_.find(op_id);
    if (!disabled_ || it == operations_.end() || it->second.completed || it->second.quarantined) {
        throw std::invalid_argument("Disk quarantine requires a disabled tier and an issued operation");
    }
    // The operation will never receive a replica completion. Its buffer
    // references stay owned by this ticket, even after the request detaches.
    Ticket& ticket = it->second;
    ticket.recovery_metadata = {};
    ticket.branches.clear();
    ticket.metadata.clear();
    ticket.quarantined = true;
    has_quarantined_ = true;
}

void DiskTransferManager::Complete(const cache::DiskDone& event) {
    const auto it = operations_.find(event.op_id);
    if (it == operations_.end() || it->second.completed || it->second.quarantined) {
        throw std::invalid_argument("a Disk completion names no pending operation");
    }
    Ticket& ticket = it->second;
    if ((event.success && !event.failed_rows.empty()) ||
        std::ranges::any_of(event.failed_rows, [&](std::size_t row) { return row >= ticket.keys.size(); })) {
        throw std::invalid_argument("a Disk completion has invalid failed rows");
    }
    ticket.completed = true;
    resetIdleScanBackoff();
    if (ticket.kind == DiskOpKind::kRead) {
        if (event.success) {
            read_blocks_ += ticket.keys.size();
            // The Host boundary is atomic: every owner must move every row
            // before publishing Full, SWA and State together with the tail.
            if (!disabled_ && !ticket.detached) {
                for (std::size_t i = 0; i < ticket.keys.size(); ++i) {
                    coordinator_.Host().CacheHostBlock(ticket.host_blocks[i], ticket.keys[i],
                                                       /*inherited_metadata=*/std::nullopt);
                }
                if (ticket.tail) {
                    coordinator_.Host().CacheHostTail(ticket.tail_prior, *ticket.tail);
                }
            } else {
                ticket.host_blocks.clear();
            }
        } else {
            ++failed_reads_;
            spdlog::warn("[Disk] read op_id={} of {} blocks failed, {} confirmed unreadable", event.op_id,
                         ticket.keys.size(), event.failed_rows.size());
            for (const std::size_t i : event.failed_rows)
                coordinator_.Disk().DropUnreadableEntry(ticket.keys[i], ticket.disk_blocks[i]);
            ticket.host_blocks.clear();
        }
        ticket.disk_blocks.clear();
        // A request still holds the published Host entries until its
        // admission acquires them (the Ready hold); one that gave up let go.
        if (ticket.detached) operations_.erase(it);
        return;
    }
    if (event.success) {
        consecutive_write_failures_ = 0;
        write_backoff_ticks_remaining_ = 0;
        written_blocks_ += ticket.keys.size();
        if (!disabled_) {
            const auto* host = coordinator_.Store().HostPool();
            for (const Ticket::Branch& branch : ticket.branches) {
                bool valid = branchDependenciesIndexed(branch);
                for (std::size_t i = branch.first_row; valid && i < branch.past_end_row; ++i) {
                    if (!mayClean(ticket.keys[i])) valid = false;
                }
                if (!valid) {
                    dropped_cleanings_ += branch.past_end_row - branch.first_row;
                    continue;
                }
                for (std::size_t i = branch.first_row; i < branch.past_end_row; ++i) {
                    const auto& key = ticket.keys[i];
                    const auto& index = coordinator_.Store().Groups()[key.group_id].Index();
                    if (index.Find(*host, key) != ticket.cleaning_sources[i].Block()) {
                        // Never skip a vanished history row and publish a later
                        // dependent suffix/State row in the same branch.
                        dropped_cleanings_ += branch.past_end_row - i;
                        break;
                    }
                    // Content is immutable while owned. Inherit a newer use,
                    // rather than resurrecting an older demotion at a late ACK.
                    const auto metadata = index.MetadataFor(*host, ticket.cleaning_sources[i].Block()->Location());
                    coordinator_.Disk().CacheDiskBlock(ticket.disk_blocks[i], key, *metadata);
                }
            }
        } else {
            dropped_cleanings_ += ticket.keys.size();
        }
        operations_.erase(it);
        return;
    }
    ++failed_writes_;
    if (consecutive_write_failures_ < std::numeric_limits<std::uint32_t>::max()) {
        ++consecutive_write_failures_;
    }
    spdlog::warn("[Disk] write op_id={} of {} blocks failed", event.op_id, ticket.keys.size());
    operations_.erase(it);
    if (consecutive_write_failures_ >= kMaxConsecutiveWriteFailures) {
        // Exponential tick cooldown bounds retries under persistent write
        // failures (immune to unrelated Device churn) while still probing
        // periodically for drive recovery on an idle cache.
        const std::uint32_t shift =
            std::min<std::uint32_t>(consecutive_write_failures_ - kMaxConsecutiveWriteFailures, 5);
        write_backoff_ticks_remaining_ =
            std::min<std::uint32_t>(kInitialWriteBackoffTicks << shift, kMaxWriteBackoffTicks);
    }
}

void DiskTransferManager::detach(std::uint64_t id) noexcept {
    const auto it = operations_.find(id);
    FatalCheck(it != operations_.end() && !it->second.detached, "a Disk lease names an attached operation");
    Ticket& ticket = it->second;
    ticket.detached = true;
    resetIdleScanBackoff();
    if (ticket.completed) {
        operations_.erase(it);
        return;
    }
    // Nothing has seen a command still in this scheduler-owned outbox. One
    // already issued keeps its blocks until it retires.
    const auto queued = std::ranges::find_if(commands_, [id](const DiskOperation& op) { return op.op_id == id; });
    if (queued != commands_.end()) {
        commands_.erase(queued);
        operations_.erase(it);
    }
}

std::vector<DiskOperation> DiskTransferManager::TakeCommands() {
    std::vector<DiskOperation> result;
    for (auto& op : commands_) {
        auto& ticket = operations_.at(op.op_id);
        if (ticket.kind == DiskOpKind::kWrite) {
            filterCleaning(ticket);
            if (ticket.keys.empty()) {
                operations_.erase(op.op_id);
                continue;
            }
        }
        result.push_back(std::move(op));
    }
    commands_.clear();
    return result;
}

bool DiskTransferManager::mayClean(const CacheKey& key) const {
    const auto& store = coordinator_.Store();
    const auto entry = store.Groups()[key.group_id].Index().Inspect(*store.HostPool(), key);
    return entry && MetadataIsCleanable(entry->metadata);
}

bool DiskTransferManager::deviceCleanable(const CacheKey& key) const {
    const auto& store = coordinator_.Store();
    const auto entry = store.Groups()[key.group_id].Index().Inspect(store.DevicePool(), key);
    if (!entry || !MetadataIsCleanable(entry->metadata)) return false;
    if (store.GroupIsState(key.group_id) &&
        entry->metadata.eviction.last_access_epoch == CacheStore::kSupersededAccessEpoch) {
        return false;
    }
    return true;
}

bool DiskTransferManager::branchDependenciesIndexed(const Ticket::Branch& branch) const {
    const CacheStore& store = coordinator_.Store();
    if (branch.required_tail_hash && !store.Boundaries().Tails().Contains(*branch.required_tail_hash)) {
        return false;
    }
    if (!std::ranges::all_of(branch.required_published_deps,
                             [&](const CacheKey& key) { return coordinator_.Disk().ContainsDiskCachedBlock(key); })) {
        return false;
    }
    return std::ranges::all_of(branch.required_device_deps, [&](const CacheKey& key) {
        if (store.GroupIsState(key.group_id)) {
            return deviceCleanable(key) || coordinator_.Disk().ContainsDiskCachedBlock(key);
        }
        // History Device prerequisites form the contiguous Device prefix below
        // `split` (and `device_tail`); substituting an individual Disk copy
        // after Device eviction would lower `split` and strand later
        // Device-only pages. Require the planned Device history tier to remain
        // cleanable on Device.
        return deviceCleanable(key);
    });
}

void DiskTransferManager::filterCleaning(Ticket& ticket) {
    const CacheStore& store = coordinator_.Store();
    const bool keys_ok = std::ranges::all_of(ticket.keys, [&](const CacheKey& key) { return mayClean(key); });
    // Pre-existing Disk, Device, and tail dependencies must still be valid
    // before issuing (intra-ticket shared-prefix deps are validated at
    // Complete() after their owning earlier branch publishes).
    std::unordered_set<CacheKey, CacheKeyHash> ticket_keys(ticket.keys.begin(), ticket.keys.end());
    const bool deps_ok = std::ranges::all_of(ticket.branches, [&](const Ticket::Branch& branch) {
        if (branch.required_tail_hash && !store.Boundaries().Tails().Contains(*branch.required_tail_hash)) {
            return false;
        }
        const bool pub_ok = std::ranges::all_of(branch.required_published_deps, [&](const CacheKey& key) {
            return ticket_keys.contains(key) || coordinator_.Disk().ContainsDiskCachedBlock(key);
        });
        if (!pub_ok) return false;
        return std::ranges::all_of(branch.required_device_deps, [&](const CacheKey& key) {
            if (store.GroupIsState(key.group_id)) {
                return ticket_keys.contains(key) || deviceCleanable(key) ||
                       coordinator_.Disk().ContainsDiskCachedBlock(key);
            }
            return deviceCleanable(key);
        });
    });
    if (keys_ok && deps_ok) return;
    // An unissued operation has no external writers. Once issued, Complete
    // suppresses publication but the owning ticket stays until retirement.
    dropped_cleanings_ += ticket.keys.size();
    ticket.keys.clear();
    ticket.cleaning_sources.clear();
    ticket.disk_blocks.clear();
    ticket.branches.clear();
    ticket.metadata.clear();
}

}  // namespace tokenspeed
