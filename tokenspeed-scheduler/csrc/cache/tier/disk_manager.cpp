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
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_set>
#include <utility>

#include <spdlog/spdlog.h>

#include "cache/coordinator/cache_coordinator.h"
#include "cache/coordinator/cleaning_branch.h"
#include "cache/coordinator/cleaning_planner.h"
#include "cache/tier/cleaning_ticket_builder.h"
#include "utils.h"

namespace tokenspeed {
namespace {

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
    return std::min(host_pool.NumLcmBlocks(), by_reserve);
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

void DiskTransferManager::recordEmptyCleaningScan(bool woke_from_signal) {
    if (consecutive_empty_scans_ < std::numeric_limits<std::uint32_t>::max()) {
        ++consecutive_empty_scans_;
    }
    if (woke_from_signal && consecutive_empty_wakeups_ < std::numeric_limits<std::uint32_t>::max()) {
        ++consecutive_empty_wakeups_;
    }
    const std::uint32_t shift = std::min<std::uint32_t>(consecutive_empty_scans_ - 1, 5);
    idle_scan_backoff_ticks_ = std::min<std::uint32_t>(kInitialIdleScanBackoffTicks << shift, kMaxIdleScanBackoffTicks);
    last_empty_scan_wake_ = captureCleaningWakeState();
}

void DiskTransferManager::resetIdleScanBackoff() noexcept {
    consecutive_empty_scans_ = 0;
    consecutive_empty_wakeups_ = 0;
    idle_scan_backoff_ticks_ = 0;
    repair_scan_resume_cursor_.reset();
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
        if (ticket.kind == kind) {
            count += ticket.host_blocks.size() + ticket.cleaning_sources.size() + ticket.warm_host.size();
        }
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
        for (const auto& block : ticket.warm_host) {
            if (block.ref) refs.push_back(&block.ref);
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
        coordinator_.Storage().ReserveDiskPrefix(prompt, hits,
                                                 DiskReadBudget{.available_host_blocks = available_blocks,
                                                                .max_host_blocks = limit,
                                                                .max_transfer_blocks = max_op_blocks,
                                                                .min_tokens = local_tokens});
    if (reservation.keys.empty() || reservation.num_tokens <= local_tokens) {
        // Report a transient shortage only when freeing held Host credits
        // could fit an extending boundary within both the transfer limit and
        // the full Host credit budget.
        const bool transient_host_shortage =
            held > 0 && reservation.min_shortfall_host_blocks > 0 && reservation.min_shortfall_host_blocks <= limit;
        return {.retryable = transient_host_shortage};
    }
    std::vector<std::string> prefix_hashes;
    if (coordinator_.Store().UsesSlru()) {
        const auto full_pages =
            static_cast<std::size_t>(reservation.num_tokens / coordinator_.Store().PrefixGranularity());
        const auto pages = prompt.prefix_hashes.first(std::min(full_pages, prompt.prefix_hashes.size()));
        prefix_hashes.assign(pages.begin(), pages.end());
    }
    Ticket ticket{.kind = DiskOpKind::kRead,
                  .keys = std::move(reservation.keys),
                  .host_blocks = std::move(reservation.blocks),
                  .warm_host = std::move(reservation.warm_host),
                  .prefix_hashes = std::move(prefix_hashes),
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
    last_repair_scan_entries_visited_ = 0;
    if (disabled_) return;
    if (write_backoff_ticks_remaining_ > 0) {
        --write_backoff_ticks_remaining_;
        return;
    }
    const CacheStore& store = coordinator_.Store();
    const auto max_ops = static_cast<std::size_t>(config_.max_operations);
    std::size_t max_write_ops = std::max<std::size_t>(1, max_ops / 4);
    if (config_.clean_reserve_host_blocks > 0 && numOperations(DiskOpKind::kRead) == 0 && store.HostPool() != nullptr &&
        static_cast<std::int64_t>(store.HostPool()->NumEmptyLcmBlocks()) * 10 < store.HostPool()->NumLcmBlocks()) {
        max_write_ops = std::max<std::size_t>(1, max_ops / 2);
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

    // After an empty scan (filtered by min_clean_tokens, require_reuse, or
    // demotion), avoid rescanning Host every tick; wake immediately on genuine
    // Disk/Host signals until repeated empty wakeups trip unconditional backoff.
    bool woke_from_signal = false;
    if (idle_scan_backoff_ticks_ > 0) {
        if (consecutive_empty_wakeups_ < kMaxImmediateEmptyWakeups && cleaningWakeStateChanged()) {
            idle_scan_backoff_ticks_ = 0;
            repair_scan_resume_cursor_.reset();
            woke_from_signal = true;
        } else {
            --idle_scan_backoff_ticks_;
            ++idle_scan_skips_;
            return;
        }
    }

    const std::int32_t target = HostCleanReserveTargetParents(store, *store.HostPool(), config_);
    const HostCache::CleanReserveReport reserve = coordinator_.Host().CleanReserveStatus(target);
    if (reserve.meets_target || reserve.disk_saturated) {
        resetIdleScanBackoff();
        return;
    }

    std::unordered_set<CacheKey, CacheKeyHash> in_flight_writes;
    for (const auto& [id, ticket] : operations_) {
        if (ticket.kind == DiskOpKind::kWrite) in_flight_writes.insert(ticket.keys.begin(), ticket.keys.end());
    }

    const CleaningGates gates{
        .min_clean_tokens = config_.min_clean_tokens,
        .require_reuse_for_cleaning = config_.require_reuse_for_cleaning,
    };
    CleaningTicketBuilder builder{coordinator_, gates, credits, in_flight_writes, reserve.counted_disk_clean_parents};
    const CleaningCandidateQuery query{
        .gates = gates,
        .max_blocks_hint = credits,
        .max_branches_hint = CleaningTicketBuilder::kMaxPlacementAttempts,
        .repair_scan_resume_cursor = repair_scan_resume_cursor_,
    };
    const CleaningScanResult scan = coordinator_.VisitHostCleaningBranches(query, builder);
    repair_scan_resume_cursor_ = scan.next_repair_scan_resume_cursor;
    last_repair_scan_entries_visited_ = scan.repair_fallback_entries_visited;

    CleaningTicketBuilder::Result built = builder.Finish();
    dropped_cleanings_ += built.dropped_cleanings;
    if (!built.ticket) {
        recordEmptyCleaningScan(woke_from_signal);
        return;
    }
    resetIdleScanBackoff();

    Ticket ticket{.kind = DiskOpKind::kWrite,
                  .keys = std::move(built.ticket->keys),
                  .cleaning_sources = std::move(built.ticket->cleaning_sources),
                  .disk_blocks = std::move(built.ticket->disk_blocks),
                  .branches = std::move(built.ticket->branches),
                  .metadata = std::move(built.ticket->metadata)};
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
    ticket.warm_host.clear();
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
                const bool slru_closed_prefix =
                    coordinator_.Store().UsesSlru() && coordinator_.Store().HasPrefixClosedGroups();
                BoundaryTree::Hold publication;
                if (coordinator_.Store().UsesSlru() && (!ticket.prefix_hashes.empty() || ticket.tail)) {
                    publication = coordinator_.Store().Boundaries().LinkPublication(
                        CompletedPages{.prefix_hashes = ticket.prefix_hashes, .tail = ticket.tail});
                }
                if (slru_closed_prefix) {
                    std::vector<std::size_t> order(ticket.keys.size());
                    std::iota(order.begin(), order.end(), std::size_t{0});
                    const BoundaryTree& boundaries = coordinator_.Store().Boundaries();
                    std::ranges::stable_sort(order, [&](std::size_t a, std::size_t b) {
                        const BoundaryTree::Node* na = boundaries.Find(ticket.keys[a].content_hash);
                        const BoundaryTree::Node* nb = boundaries.Find(ticket.keys[b].content_hash);
                        const std::int32_t ta =
                            na != nullptr ? na->boundary_tokens : std::numeric_limits<std::int32_t>::max();
                        const std::int32_t tb =
                            nb != nullptr ? nb->boundary_tokens : std::numeric_limits<std::int32_t>::max();
                        if (ta != tb) {
                            return ta < tb;
                        }
                        const bool ca =
                            coordinator_.Store().Groups()[ticket.keys[a].group_id].Matcher().IsPrefixClosed();
                        const bool cb =
                            coordinator_.Store().Groups()[ticket.keys[b].group_id].Matcher().IsPrefixClosed();
                        return ca && !cb;
                    });
                    CacheStore::PublishBatchContext batch;
                    for (const std::size_t i : order) {
                        if (!coordinator_.Host().CacheHostBlock(ticket.host_blocks[i], ticket.keys[i],
                                                                /*inherited_metadata=*/std::nullopt, &batch)) {
                            ticket.host_blocks[i].reset();
                        }
                    }
                } else {
                    for (std::size_t i = 0; i < ticket.keys.size(); ++i) {
                        coordinator_.Host().CacheHostBlock(ticket.host_blocks[i], ticket.keys[i],
                                                           /*inherited_metadata=*/std::nullopt);
                    }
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
        ticket.warm_host.clear();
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
            const CacheStore& store = coordinator_.Store();
            const auto* host = store.HostPool();
            for (const Ticket::Branch& branch : ticket.branches) {
                bool valid = branchDependenciesIndexed(branch);
                for (std::size_t i = branch.first_row; valid && i < branch.past_end_row; ++i) {
                    if (!IsHostEntryCleanable(store, ticket.keys[i])) valid = false;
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
    ticket.warm_host.clear();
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
            return IsDeviceEntryCleanable(store, key) || coordinator_.Disk().ContainsDiskCachedBlock(key);
        }
        // History Device prerequisites form the contiguous Device prefix below
        // `split` (and `device_tail`); substituting an individual Disk copy
        // after Device eviction would lower `split` and strand later
        // Device-only pages. Require the planned Device history tier to remain
        // cleanable on Device.
        return IsDeviceEntryCleanable(store, key);
    });
}

void DiskTransferManager::filterCleaning(Ticket& ticket) {
    const CacheStore& store = coordinator_.Store();
    const bool keys_ok =
        std::ranges::all_of(ticket.keys, [&](const CacheKey& key) { return IsHostEntryCleanable(store, key); });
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
                return ticket_keys.contains(key) || IsDeviceEntryCleanable(store, key) ||
                       coordinator_.Disk().ContainsDiskCachedBlock(key);
            }
            return IsDeviceEntryCleanable(store, key);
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
