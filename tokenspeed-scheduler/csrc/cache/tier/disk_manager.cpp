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
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <utility>

#include <spdlog/spdlog.h>

#include "cache/coordinator/eviction_candidates.h"
#include "cache/coordinator/gds_tiered.h"
#include "utils.h"

namespace tokenspeed {
namespace {

constexpr std::size_t kMaxPlacementAttempts = 4;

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
    const std::int64_t by_credits =
        (static_cast<std::int64_t>(config.max_write_host_blocks) + max_packing - 1) / max_packing;
    return static_cast<std::int32_t>(std::min<std::int64_t>(host_pool.NumLcmBlocks(), by_credits));
}

// Whether Host already holds at least `target` whole LCM parents that are
// either empty (usable by any group/bucket) or completely occupied by legal,
// unpinned Disk-clean victims under the active eviction policy.
//
// A bound parent stays bound to its group until all of its occupied slots
// leave, so partial clean copies and group-bound holes never count toward a
// pool-wide parent reserve.
// - Under GDS, `FundHost` can release any unpinned Disk-backed Host entry
//   individually (with multi-State sibling consistency).
// - Under LRU write-back, `planHostSegments` only evicts whole `kClean`
//   leaf/checkpoint segments (or an interior checkpoint's State alone when a
//   deeper Host/Device checkpoint keeps its history anchored), never interior
//   Disk-clean KV under a dirty leaf or dirty checkpoint.
bool HostSafeCapacityMeetsTarget(const CacheStore& store, const CacheEvictor& evictor, const BlockPool& host_pool,
                                 const BlockPool* disk_pool, std::int32_t target) {
    const std::int32_t empty_parents = host_pool.NumEmptyLcmBlocks();
    if (empty_parents >= target) return true;
    if (disk_pool == nullptr) return false;

    std::vector<std::int32_t> clean_slots(static_cast<std::size_t>(host_pool.NumLcmBlocks()) + 1, 0);
    std::int32_t clean_parents = 0;
    const auto count_clean_location = [&](CacheBlockLocation loc) {
        const auto idx = static_cast<std::size_t>(loc.lcm_block_id);
        if (++clean_slots[idx] == host_pool.OccupiedCount(loc.lcm_block_id)) {
            ++clean_parents;
            return empty_parents + clean_parents >= target;
        }
        return false;
    };

    if (store.UsesGds()) {
        const bool multi_state = store.NumStateGroups() > 1;
        for (const auto& group : store.Groups()) {
            const bool is_state = store.GroupIsState(group.Id());
            bool met = false;
            group.Index().ForEachEntry(host_pool, [&](const CacheKey& key, const auto& entry) {
                if (met || entry.pinned || !group.Index().Contains(*disk_pool, key)) return;
                if (is_state && multi_state) {
                    bool siblings_clean = true;
                    store.ForEachBoundaryKey(key, 0, [&](std::size_t g, const CacheKey& sibling) {
                        if (!siblings_clean || g == group.Id() || !store.GroupIsState(g)) return;
                        const auto host = store.Groups()[g].Index().Inspect(host_pool, sibling);
                        if (!host) return;
                        if (host->pinned || !store.Groups()[g].Index().Contains(*disk_pool, sibling)) {
                            siblings_clean = false;
                        }
                    });
                    if (!siblings_clean) return;
                }
                if (count_clean_location(entry.location)) met = true;
            });
            if (met) return true;
        }
        return false;
    }

    // LRU write-back: build a bottom-up post-order over every `OnHost()` node
    // via Kahn's algorithm from `FirstHostLeaf()`, then compute clean
    // evictability matching `HostCache::planHostSegments` without sorting or
    // per-node heap allocations.
    if (store.Boundaries().FirstHostLeaf() == nullptr) return false;

    struct LruNodeInfo {
        const BoundaryTree::Node* node{nullptr};
        std::int32_t parent_idx{-1};
        std::int32_t remaining_children{0};
        bool children_all_clean{true};
        std::int32_t dirty_ckpt_children{0};
        const BoundaryTree::Node* first_clean_ckpt_child{nullptr};
        bool has_host_state{false};
        bool all_state_clean{true};
        bool all_history_clean{true};
        bool subtree_clean{false};
        bool exclusive_chain_clean{false};
        std::size_t state_first{0};
        std::size_t state_count{0};
        std::size_t history_first{0};
        std::size_t history_count{0};
    };

    std::vector<LruNodeInfo> nodes;
    std::vector<std::int32_t> order;
    std::vector<CacheBlockLocation> state_locations;
    std::vector<CacheBlockLocation> history_locations;
    std::unordered_map<const BoundaryTree::Node*, std::int32_t> index_of;

    const auto get_or_add = [&](const BoundaryTree::Node* n) -> std::int32_t {
        const auto [it, inserted] = index_of.emplace(n, static_cast<std::int32_t>(nodes.size()));
        if (inserted) {
            nodes.push_back(LruNodeInfo{.node = n, .remaining_children = n->children_on_host});
        }
        return it->second;
    };

    for (const BoundaryTree::Node* leaf = store.Boundaries().FirstHostLeaf(); leaf != nullptr;
         leaf = leaf->next_host_leaf) {
        order.push_back(get_or_add(leaf));
    }

    for (std::size_t q = 0; q < order.size(); ++q) {
        const std::int32_t idx = order[q];
        const BoundaryTree::Node* node = nodes[idx].node;
        const std::size_t st_first = state_locations.size();
        const std::size_t hist_first = history_locations.size();
        bool has_host_state = false;
        bool all_state_clean = true;
        bool all_history_clean = true;
        const bool dead_tail = node->tail_tokens > 0 && !store.Boundaries().Tails().Contains(node->hash);

        if (node->Entries(BoundaryTree::kHost) > 0) {
            store.ForEachBoundaryKey(
                CacheKey{.content_hash = node->hash}, node->tail_tokens, [&](std::size_t g, const CacheKey& key) {
                    const auto entry = store.Groups()[g].Index().Inspect(host_pool, key);
                    if (!entry) return;
                    const bool on_disk = store.Groups()[g].Index().Contains(*disk_pool, key);
                    const bool clean = !dead_tail && !entry->pinned && on_disk;
                    if (store.GroupIsState(g)) {
                        has_host_state = true;
                        all_state_clean = all_state_clean && clean && !evictor.IsDemotedEntry(entry->metadata);
                        state_locations.push_back(entry->location);
                    } else {
                        all_history_clean = all_history_clean && clean;
                        history_locations.push_back(entry->location);
                    }
                });
        }
        if (has_host_state && node->StateEntries(BoundaryTree::kHost) < store.NumStateGroups() &&
            node->checkpoint_boundaries_in_subtree[BoundaryTree::kDevice] == 0) {
            all_state_clean = false;
        }
        const bool no_pending_store =
            node->PendingHostStores() == 0 && (node->parent == nullptr || node->parent->PendingHostStores() == 0);

        auto& cur = nodes[idx];
        cur.has_host_state = has_host_state;
        cur.all_state_clean = all_state_clean;
        cur.all_history_clean = all_history_clean;
        cur.state_first = st_first;
        cur.state_count = state_locations.size() - st_first;
        cur.history_first = hist_first;
        cur.history_count = history_locations.size() - hist_first;
        cur.subtree_clean = no_pending_store && all_state_clean && all_history_clean && cur.children_all_clean;
        const bool subtree_clean = cur.subtree_clean;

        if (node->parent != nullptr && node->parent->OnHost()) {
            const std::int32_t p_idx = get_or_add(node->parent);
            nodes[idx].parent_idx = p_idx;
            auto& parent = nodes[p_idx];
            if (!subtree_clean) parent.children_all_clean = false;
            if (node->checkpoint_boundaries_in_subtree[BoundaryTree::kHost] > 0) {
                if (!subtree_clean) {
                    ++parent.dirty_ckpt_children;
                } else if (parent.first_clean_ckpt_child == nullptr) {
                    parent.first_clean_ckpt_child = node;
                }
            }
            if (--parent.remaining_children == 0) {
                order.push_back(p_idx);
            }
        }
    }

    const bool has_state_groups = store.NumStateGroups() > 0;
    for (auto it = order.rbegin(); it != order.rend(); ++it) {
        auto& info = nodes[*it];
        const BoundaryTree::Node* node = info.node;
        if (!has_state_groups) {
            info.exclusive_chain_clean = info.subtree_clean;
        } else if (info.parent_idx < 0) {
            info.exclusive_chain_clean = info.subtree_clean;
        } else {
            const auto& parent_info = nodes[info.parent_idx];
            const BoundaryTree::Node* parent = parent_info.node;
            if (parent->checkpoint_boundaries_in_subtree[BoundaryTree::kHost] ==
                    node->checkpoint_boundaries_in_subtree[BoundaryTree::kHost] &&
                parent->checkpoint_boundaries_in_subtree[BoundaryTree::kDevice] ==
                    node->checkpoint_boundaries_in_subtree[BoundaryTree::kDevice]) {
                info.exclusive_chain_clean = parent_info.exclusive_chain_clean;
            } else if (!parent_info.exclusive_chain_clean &&
                       parent->checkpoint_boundaries_in_subtree[BoundaryTree::kDevice] == 0 &&
                       !parent->HasCheckpoint(BoundaryTree::kHost) && parent_info.dirty_ckpt_children == 0 &&
                       parent_info.first_clean_ckpt_child == node) {
                // Once every sibling clean branch leaves, this last clean
                // branch would climb into the dirty shared parent and fail
                // `planHostSegments`'s `kClean` check.
                info.exclusive_chain_clean = false;
            } else {
                info.exclusive_chain_clean = info.subtree_clean;
            }
        }

        const bool history_clean = info.exclusive_chain_clean;
        const bool state_clean =
            info.exclusive_chain_clean || (info.has_host_state && info.all_state_clean &&
                                           (node->checkpoint_boundaries_in_subtree[BoundaryTree::kHost] >= 2 ||
                                            node->checkpoint_boundaries_in_subtree[BoundaryTree::kDevice] > 0));

        if (state_clean) {
            for (std::size_t i = 0; i < info.state_count; ++i) {
                if (count_clean_location(state_locations[info.state_first + i])) return true;
            }
        }
        if (history_clean) {
            for (std::size_t i = 0; i < info.history_count; ++i) {
                if (count_clean_location(history_locations[info.history_first + i])) return true;
            }
        }
    }
    return false;
}

bool MetadataIsCleanable(const PrefixCacheIndex::CachedBlockMetadata& metadata) {
    return !metadata.demoted && !(metadata.session && metadata.session->demoted);
}

struct PlannedBranch {
    const BoundaryTree::Node* tip{nullptr};
    std::vector<std::pair<std::int32_t, CacheKey>> rows;
    std::vector<std::pair<std::int32_t, CacheKey>> disk_deps;
};

}  // namespace

void DiskConfig::Validate() const {
    if (max_operations <= 0 || max_blocks_per_operation <= 0 || max_host_blocks <= 0 || max_write_host_blocks <= 0 ||
        max_queued_cleanings <= 0 || min_prefetch_tokens <= 0 || wait_timeout_us <= 0 || ready_timeout_us <= 0) {
        throw std::invalid_argument("Disk tier limits and deadlines must be positive");
    }
    if (max_write_host_blocks > max_host_blocks) {
        throw std::invalid_argument("Disk tier write credits must not exceed its Host credits");
    }
    if (min_clean_tokens < 0) {
        throw std::invalid_argument("Disk tier min_clean_tokens must be non-negative");
    }
}

DiskTransferManager::DiskTransferManager(CacheCoordinator& coordinator, DiskConfig config)
    : coordinator_{coordinator}, config_{config} {
    config_.Validate();
    FatalCheck(coordinator_.Disk().HasPool(), "the Disk tier's transfers need a Disk pool");
}

std::uint64_t DiskTransferManager::nextId() {
    if (next_id_ == std::numeric_limits<std::uint64_t>::max()) {
        throw std::overflow_error("Disk operation ids exhausted");
    }
    return next_id_++;
}

bool DiskTransferManager::HasProgressPending() const {
    return std::ranges::any_of(operations_, [](const auto& entry) { return !entry.second.completed; });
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
    return operations_.size() < static_cast<std::size_t>(config_.max_operations) &&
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

bool DiskTransferManager::Completed(std::uint64_t id) const {
    const auto it = operations_.find(id);
    return it == operations_.end() || it->second.completed;
}

DiskTransferManager::HostStateFingerprint DiskTransferManager::hostStateFingerprint() const {
    const CacheStore& store = coordinator_.Store();
    const BlockPool& host_pool = *store.HostPool();
    std::uint64_t host_index_version = 0;
    for (const auto& group : store.Groups()) {
        host_index_version += group.Index().MutationVersion(host_pool);
    }
    return HostStateFingerprint{
        .host_pool_version = host_pool.MutationVersion(),
        .host_index_version = host_index_version,
        .boundary_version = store.Boundaries().MutationVersion(),
        .checkpoint_version = store.Checkpoints().MutationVersion(),
        .session_version = coordinator_.Sessions().MutationVersion(),
        .num_admissions = coordinator_.History().NumAdmissions(),
        .failed_reads = failed_reads_,
        .failed_writes = failed_writes_,
    };
}

DiskTransferManager::CleaningStateFingerprint DiskTransferManager::cleaningStateFingerprint(
    const HostStateFingerprint& host_fp) const {
    const CacheStore& store = coordinator_.Store();
    const BlockPool* disk_pool = store.DiskPool();
    std::uint64_t disk_index_version = 0;
    if (disk_pool != nullptr) {
        for (const auto& group : store.Groups()) {
            disk_index_version += group.Index().MutationVersion(*disk_pool);
        }
    }
    std::uint64_t device_index_version = 0;
    for (const auto& group : store.Groups()) {
        device_index_version += group.Index().MutationVersion(store.DevicePool());
    }
    return CleaningStateFingerprint{
        .host = host_fp,
        .disk_pool_version = disk_pool != nullptr ? disk_pool->MutationVersion() : 0,
        .disk_index_version = disk_index_version,
        .device_index_version = device_index_version,
        .transfer_version = transfer_version_,
    };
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
    ++transfer_version_;
    idle_fingerprint_.reset();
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

void DiskTransferManager::StartCleaning() {
    CacheStore& store = coordinator_.Store();
    const auto max_ops = static_cast<std::size_t>(config_.max_operations);
    const std::size_t max_write_ops = std::max<std::size_t>(1, max_ops / 4);
    const std::size_t read_reserve = max_ops > 1 ? 1 : 0;
    if (operations_.size() + read_reserve >= max_ops || numOperations(DiskOpKind::kWrite) >= max_write_ops) {
        return;
    }
    const std::size_t held = NumHeldHostBlocks();
    const std::size_t write_held = heldHostBlocks(DiskOpKind::kWrite);
    const auto limit = static_cast<std::size_t>(config_.max_host_blocks);
    const auto write_limit = static_cast<std::size_t>(config_.max_write_host_blocks);
    if (held >= limit || write_held >= write_limit) return;

    const HostStateFingerprint host_fp = hostStateFingerprint();
    if (disk_saturated_host_fingerprint_ && *disk_saturated_host_fingerprint_ == host_fp) {
        return;
    }
    const CleaningStateFingerprint fp = cleaningStateFingerprint(host_fp);
    if (idle_fingerprint_ && *idle_fingerprint_ == fp) {
        return;
    }
    disk_saturated_host_fingerprint_.reset();
    idle_fingerprint_.reset();

    const std::size_t credits =
        std::min({limit - held, write_limit - write_held, static_cast<std::size_t>(config_.max_blocks_per_operation)});

    const BlockPool& host_pool = *store.HostPool();
    const BlockPool* disk_pool = store.DiskPool();
    const std::int32_t target = HostCleanReserveTargetParents(store, host_pool, config_);
    if (HostSafeCapacityMeetsTarget(store, coordinator_.Evictor(), host_pool, disk_pool, target)) {
        idle_fingerprint_ = fp;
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

    // Pack selected branches into a Ticket, pin only the Disk prerequisites of
    // kept rows (after credit and placement truncation), and allocate Disk
    // blocks. Returns false (leaving `out_ticket` empty) when row 0 fails to
    // place.
    const auto place_branches = [&](std::span<const PlannedBranch> branches, Ticket& out_ticket,
                                    std::size_t& dropped_rows, bool& saturated) -> bool {
        out_ticket = Ticket{.kind = DiskOpKind::kWrite};
        dropped_rows = 0;
        saturated = false;
        std::unordered_set<CacheKey, CacheKeyHash> chosen;
        std::vector<std::int32_t> row_boundaries;
        struct BranchDepSpec {
            std::vector<std::pair<std::int32_t, CacheKey>> required_deps;
            std::vector<std::pair<std::int32_t, CacheKey>> disk_deps;
        };
        std::vector<BranchDepSpec> dep_specs;

        for (const PlannedBranch& branch : branches) {
            if (out_ticket.keys.size() >= credits) break;
            const std::size_t first_row = out_ticket.keys.size();
            BranchDepSpec spec;
            bool has_state_row = false;
            std::int32_t max_boundary = 0;
            for (const auto& [boundary_tokens, key] : branch.rows) {
                if (out_ticket.keys.size() >= credits) break;
                if (chosen.contains(key)) {
                    // Shared prefix already selected by an earlier branch in
                    // this ticket: ensure it lands on Disk before publishing
                    // this branch's dependent rows.
                    spec.required_deps.emplace_back(boundary_tokens, key);
                    continue;
                }
                if (!dirty(key)) continue;
                chosen.insert(key);
                out_ticket.keys.push_back(key);
                row_boundaries.push_back(boundary_tokens);
                max_boundary = std::max(max_boundary, boundary_tokens);
                if (store.GroupIsState(key.group_id)) has_state_row = true;
            }
            const std::size_t past_end_row = out_ticket.keys.size();
            if (past_end_row == first_row) continue;

            std::unordered_set<CacheKey, CacheKeyHash> seen_deps;
            for (const auto& [dep_boundary, dep_key] : branch.disk_deps) {
                if (dep_boundary > max_boundary) continue;
                if (!has_state_row && store.GroupIsState(dep_key.group_id)) continue;
                if (!seen_deps.insert(dep_key).second) continue;
                spec.disk_deps.emplace_back(dep_boundary, dep_key);
                spec.required_deps.emplace_back(dep_boundary, dep_key);
            }
            Ticket::Branch tb{.first_row = first_row, .past_end_row = past_end_row};
            for (const auto& [_, dep_key] : spec.required_deps) {
                tb.required_published_deps.push_back(dep_key);
            }
            for (const auto& [_, dep_key] : spec.disk_deps) {
                tb.disk_dependencies.push_back(coordinator_.Disk().AcquireDiskCachedBlock(dep_key));
            }
            out_ticket.branches.push_back(std::move(tb));
            dep_specs.push_back(std::move(spec));
        }

        if (out_ticket.keys.empty()) return false;

        std::vector<std::uint32_t> groups;
        std::vector<std::int32_t> buckets;
        groups.reserve(out_ticket.keys.size());
        buckets.reserve(out_ticket.keys.size());
        for (const CacheKey& key : out_ticket.keys) {
            auto source = store.Groups()[key.group_id].Index().AcquireCleaningSource(host_pool, key);
            FatalCheck(static_cast<bool>(source), "a dirty Host entry has a block");
            const auto group = static_cast<std::int32_t>(key.group_id);
            groups.push_back(key.group_id);
            // The Disk copy lives in its Host source's bucket (same owner).
            buckets.push_back(coordinator_.Allocator(group).BucketOf(source.Block()->Location()));
            out_ticket.metadata.push_back(
                *store.Groups()[key.group_id].Index().MetadataFor(host_pool, source.Block()->Location()));
            out_ticket.cleaning_sources.push_back(std::move(source));
        }

        const std::uint64_t before_host_resident = coordinator_.Evictor().DiskEvictions().lru.host_resident;
        DiskCache::DiskAllocationBatch allocation = coordinator_.Disk().AcquireDiskBlocks(groups, buckets);
        // Keep only the dependency-ordered prefix. A later row may fit another
        // group even when an earlier history row failed to place.
        std::size_t kept = 0;
        for (std::size_t row = 0; row < out_ticket.keys.size(); ++row) {
            if (!allocation.blocks[row]) {
                dropped_rows = out_ticket.keys.size() - row;
                break;
            }
            out_ticket.disk_blocks.push_back(std::move(allocation.blocks[row]));
            ++kept;
        }
        if (kept == 0) {
            out_ticket = Ticket{.kind = DiskOpKind::kWrite};
            return false;
        }
        out_ticket.keys.resize(kept);
        out_ticket.cleaning_sources.resize(kept);
        out_ticket.metadata.resize(kept);
        row_boundaries.resize(kept);

        // Drop unplaced branches and trim Disk dependency pins on any truncated
        // tail branch so Disk eviction is never constrained by rows we did not
        // place.
        while (!out_ticket.branches.empty() && out_ticket.branches.back().first_row >= kept) {
            out_ticket.branches.pop_back();
            dep_specs.pop_back();
        }
        if (!out_ticket.branches.empty() && out_ticket.branches.back().past_end_row > kept) {
            Ticket::Branch& tail_branch = out_ticket.branches.back();
            const BranchDepSpec& spec = dep_specs.back();
            tail_branch.past_end_row = kept;
            std::int32_t max_kept_boundary = 0;
            bool has_kept_state = false;
            for (std::size_t r = tail_branch.first_row; r < kept; ++r) {
                max_kept_boundary = std::max(max_kept_boundary, row_boundaries[r]);
                if (store.GroupIsState(out_ticket.keys[r].group_id)) has_kept_state = true;
            }
            tail_branch.required_published_deps.clear();
            for (const auto& [dep_boundary, dep_key] : spec.required_deps) {
                if (dep_boundary <= max_kept_boundary && (has_kept_state || !store.GroupIsState(dep_key.group_id))) {
                    tail_branch.required_published_deps.push_back(dep_key);
                }
            }
            std::vector<CacheBlockRef> kept_pins;
            for (std::size_t d = 0; d < spec.disk_deps.size(); ++d) {
                const auto& [dep_boundary, dep_key] = spec.disk_deps[d];
                if (dep_boundary <= max_kept_boundary && (has_kept_state || !store.GroupIsState(dep_key.group_id))) {
                    kept_pins.push_back(std::move(tail_branch.disk_dependencies[d]));
                }
            }
            tail_branch.disk_dependencies = std::move(kept_pins);
        }
        saturated = coordinator_.Evictor().DiskEvictions().lru.host_resident > before_host_resident;
        return true;
    };

    Ticket ticket{.kind = DiskOpKind::kWrite};
    std::size_t dropped_rows = 0;
    bool saturated = false;
    bool placed = false;

    if (store.UsesGds()) {
        std::vector<PlannedBranch> branches;
        std::unordered_set<CacheKey, CacheKeyHash> planned_keys;
        VisitGdsHostCleaningCandidates(store, [&](HostCleaningCandidate candidate) {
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
            if (std::ranges::any_of(candidate.keys, [&](const CacheKey& key) { return writing.contains(key); }))
                return true;
            std::ranges::sort(candidate.keys, [&](const CacheKey& a, const CacheKey& b) {
                const auto* an = store.Boundaries().Find(a.content_hash);
                const auto* bn = store.Boundaries().Find(b.content_hash);
                return std::tuple{an->boundary_tokens, store.GroupIsState(a.group_id), a.group_id, a.page_offset} <
                       std::tuple{bn->boundary_tokens, store.GroupIsState(b.group_id), b.group_id, b.page_offset};
            });
            PlannedBranch branch{.tip = node};
            bool added_new = false;
            for (const auto& key : candidate.keys) {
                const auto* bn = store.Boundaries().Find(key.content_hash);
                const std::int32_t boundary_tokens = bn != nullptr ? bn->boundary_tokens : 0;
                if (coordinator_.Disk().ContainsDiskCachedBlock(key)) {
                    branch.disk_deps.emplace_back(boundary_tokens, key);
                    continue;
                }
                if (!dirty(key)) continue;
                branch.rows.emplace_back(boundary_tokens, key);
                if (planned_keys.insert(key).second) added_new = true;
            }
            if (added_new) {
                for (const auto& key : candidate.disk_dependencies) {
                    const auto* bn = store.Boundaries().Find(key.content_hash);
                    branch.disk_deps.emplace_back(bn != nullptr ? bn->boundary_tokens : 0, key);
                }
                branches.push_back(std::move(branch));
            }
            return planned_keys.size() < credits;
        });
        if (!branches.empty()) {
            placed = place_branches(branches, ticket, dropped_rows, saturated);
        }
    } else {
        // LRU write-back cleaning:
        // - For hybrid models (`NumStateGroups() > 0`), rank dirty Host
        //   checkpoints in `planHostSegments` order (aged rank, State epoch,
        //   boundary length), then repair dirty Host history needed by any
        //   qualifying Disk-only checkpoints.
        // - For KV/SWA-only models (`NumStateGroups() == 0`), walk
        //   `CacheEvictionCandidates` in Host LRU order, with Disk-only tip
        //   repair when length/reuse gating skips a cold ancestor.
        // Every candidate resolves its exact `recovery_route.h` prerequisites
        // so State is never published with missing, pending, or demoted history
        // and Disk dependencies pin only required keys of kept rows.
        const std::int32_t page = store.PrefixGranularity();
        std::unordered_map<const BoundaryTree::Node*, bool> prefix_closed_full_ready;
        std::unordered_map<const BoundaryTree::Node*, const BoundaryTree::Node*> min_disk_tip_cache;

        const auto check_prefix_closed_full_pages = [&](const BoundaryTree::Node* deepest_full) -> bool {
            if (!store.HasPrefixClosedGroups() || deepest_full == nullptr) return true;
            std::vector<const BoundaryTree::Node*> to_eval;
            const BoundaryTree::Node* cur = deepest_full;
            bool base_ok = true;
            while (cur != nullptr) {
                if (const auto it = prefix_closed_full_ready.find(cur); it != prefix_closed_full_ready.end()) {
                    base_ok = it->second;
                    break;
                }
                to_eval.push_back(cur);
                cur = cur->parent;
            }
            bool ok = base_ok;
            for (auto it = to_eval.rbegin(); it != to_eval.rend(); ++it) {
                const BoundaryTree::Node* n = *it;
                if (ok) {
                    const std::int32_t expected_tokens = (n->parent == nullptr ? 0 : n->parent->boundary_tokens) + page;
                    if (n->tail_tokens != 0 || n->boundary_tokens != expected_tokens) {
                        ok = false;
                    }
                }
                for (const std::size_t g : store.RoutingHistoryGroups()) {
                    if (!ok) break;
                    const std::int32_t per_page = store.BlocksPerBoundary(static_cast<std::int32_t>(g));
                    const auto group_id = store.Groups()[g].Id();
                    const auto& index = store.Groups()[g].Index();
                    for (std::int32_t offset = 0; offset < per_page; ++offset) {
                        const CacheKey key{.group_id = group_id, .content_hash = n->hash, .page_offset = offset};
                        if (disk_pool != nullptr && index.Contains(*disk_pool, key)) continue;
                        if (writing.contains(key) || store.PendingHostKeys().contains(key) ||
                            store.HasReservedHostKey(key)) {
                            ok = false;
                            break;
                        }
                        const auto host_entry = index.Inspect(host_pool, key);
                        if (host_entry) {
                            if (!MetadataIsCleanable(host_entry->metadata)) {
                                ok = false;
                                break;
                            }
                            continue;
                        }
                        // A cleanable Device entry is part of the live
                        // Device+Disk recovery route (matching recovery_route.h
                        // and GDS); write-back will bring it to Host upon
                        // Device eviction where Disk-tip repair cleans it.
                        const auto dev_entry = index.Inspect(store.DevicePool(), key);
                        if (!dev_entry || !MetadataIsCleanable(dev_entry->metadata)) {
                            ok = false;
                            break;
                        }
                    }
                }
                prefix_closed_full_ready.emplace(n, ok);
            }
            return ok;
        };

        const auto is_qualifying_disk_tip = [&](const BoundaryTree::Node& n) -> bool {
            if (disk_pool == nullptr || n.boundary_tokens <= 0 || n.boundary_tokens < config_.min_clean_tokens ||
                !n.OnDisk()) {
                return false;
            }
            if (store.NumStateGroups() > 0) {
                return n.StateEntries(BoundaryTree::kDisk) == store.NumStateGroups();
            }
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

        // Iterative memoized lookup returning the shallowest qualifying Disk
        // recovery point in `start`'s subtree (minimum `boundary_tokens` is
        // the tightest check for sliding-window coverage), or nullptr if none.
        const auto min_qualifying_disk_tip = [&](const BoundaryTree::Node* start) -> const BoundaryTree::Node* {
            if (disk_pool == nullptr || start == nullptr) return nullptr;
            if (store.NumStateGroups() > 0 && start->checkpoint_boundaries_in_subtree[BoundaryTree::kDisk] == 0) {
                return nullptr;
            }
            if (const auto it = min_disk_tip_cache.find(start); it != min_disk_tip_cache.end()) {
                return it->second;
            }
            const auto better = [](const BoundaryTree::Node* a, const BoundaryTree::Node* b) {
                if (a == nullptr) return b;
                if (b == nullptr) return a;
                return a->boundary_tokens <= b->boundary_tokens ? a : b;
            };
            struct Frame {
                const BoundaryTree::Node* node;
                const BoundaryTree::Node* next_child;
                const BoundaryTree::Node* best;
            };
            std::vector<Frame> stack;
            stack.push_back(Frame{start, start->first_child, is_qualifying_disk_tip(*start) ? start : nullptr});
            while (!stack.empty()) {
                Frame& top = stack.back();
                if (const BoundaryTree::Node* child = top.next_child) {
                    top.next_child = child->next_sibling;
                    if (store.NumStateGroups() > 0 &&
                        child->checkpoint_boundaries_in_subtree[BoundaryTree::kDisk] == 0) {
                        continue;
                    }
                    if (const auto it = min_disk_tip_cache.find(child); it != min_disk_tip_cache.end()) {
                        top.best = better(top.best, it->second);
                        continue;
                    }
                    stack.push_back(Frame{child, child->first_child, is_qualifying_disk_tip(*child) ? child : nullptr});
                    continue;
                }
                const BoundaryTree::Node* best = top.best;
                min_disk_tip_cache.emplace(top.node, best);
                stack.pop_back();
                if (!stack.empty()) {
                    stack.back().best = better(stack.back().best, best);
                }
            }
            return min_disk_tip_cache.at(start);
        };

        // Resolve the exact required keys for recovery point `(tip, include_state)`
        // matching `recovery_route.h:103-140`. Returns nullopt when any required
        // prerequisite is missing, in-flight (write or WriteBack), or demoted, or
        // when no required key is dirty.
        const auto resolve_branch = [&](const BoundaryTree::Node& tip,
                                        bool include_state) -> std::optional<PlannedBranch> {
            const std::int32_t tokens = tip.boundary_tokens;
            const std::int32_t tail_tokens = tip.tail_tokens;
            if (tokens <= 0 || tail_tokens < 0 || tail_tokens >= page || (tokens - tail_tokens) % page != 0) {
                return std::nullopt;
            }
            const std::int32_t full_pages = (tokens - tail_tokens) / page;
            const std::size_t expected_len = static_cast<std::size_t>(full_pages) + (tail_tokens > 0 ? 1u : 0u);
            if (expected_len == 0) return std::nullopt;

            const BoundaryTree::Node* deepest_full = tail_tokens > 0 ? tip.parent : &tip;
            if (full_pages > 0 && !check_prefix_closed_full_pages(deepest_full)) {
                return std::nullopt;
            }

            std::vector<const BoundaryTree::Node*> chain;
            chain.reserve(expected_len);
            for (const BoundaryTree::Node* cur = &tip; cur != nullptr; cur = cur->parent) {
                chain.push_back(cur);
                if (chain.size() > expected_len) return std::nullopt;
            }
            if (chain.size() != expected_len) return std::nullopt;
            std::ranges::reverse(chain);
            if (chain[0]->parent != nullptr) return std::nullopt;
            for (std::int32_t p = 0; p < full_pages; ++p) {
                const BoundaryTree::Node* n = chain[static_cast<std::size_t>(p)];
                if (n->tail_tokens != 0 || n->boundary_tokens != (p + 1) * page) {
                    return std::nullopt;
                }
            }

            PlannedBranch branch{.tip = &tip};
            const auto add_required_key = [&](const BoundaryTree::Node& bn, std::size_t group_index,
                                              const CacheKey& key, bool is_state) -> bool {
                const auto& index = store.Groups()[group_index].Index();
                if (disk_pool != nullptr && index.Contains(*disk_pool, key)) {
                    branch.disk_deps.emplace_back(bn.boundary_tokens, key);
                    return true;
                }
                if (writing.contains(key) || store.PendingHostKeys().contains(key) || store.HasReservedHostKey(key)) {
                    return false;
                }
                const auto host_entry = index.Inspect(host_pool, key);
                if (host_entry) {
                    if (!MetadataIsCleanable(host_entry->metadata)) {
                        return false;
                    }
                    if (is_state &&
                        host_entry->metadata.eviction.last_access_epoch == CacheStore::kSupersededAccessEpoch) {
                        return false;
                    }
                    branch.rows.emplace_back(bn.boundary_tokens, key);
                    return true;
                }
                if (!is_state) {
                    const auto dev_entry = index.Inspect(store.DevicePool(), key);
                    if (dev_entry && MetadataIsCleanable(dev_entry->metadata)) {
                        return true;
                    }
                }
                return false;
            };

            for (const std::size_t g : store.MatchOrder()) {
                const auto group_id = store.Groups()[g].Id();
                if (store.GroupIsState(g)) {
                    if (!include_state) continue;
                    const CacheKey key{.group_id = group_id, .content_hash = tip.hash, .page_offset = 0};
                    if (!add_required_key(tip, g, key, /*is_state=*/true)) return std::nullopt;
                    continue;
                }
                const std::int32_t grain = store.Geometry()[g].BlockGranularity();
                const std::int32_t per_page = store.BlocksPerBoundary(static_cast<std::int32_t>(g));
                std::array<CacheStore::BlockRange, 2> ranges{};
                std::size_t num_ranges = 0;
                if (store.Groups()[g].Matcher().IsPrefixClosed()) {
                    ranges[num_ranges++] =
                        CacheStore::BlockRange{.first = 0, .past_end = tokens / grain + (tokens % grain != 0 ? 1 : 0)};
                } else {
                    const auto window = store.SlidingWindowBlocks(static_cast<std::int32_t>(g), tokens);
                    const auto sink = store.SinkBlocksBelow(static_cast<std::int32_t>(g), window);
                    if (sink.first < sink.past_end) ranges[num_ranges++] = sink;
                    if (window.first < window.past_end) ranges[num_ranges++] = window;
                }
                for (std::size_t r = 0; r < num_ranges; ++r) {
                    for (std::int32_t b = ranges[r].first; b < ranges[r].past_end; ++b) {
                        const std::int32_t page_index = b / per_page;
                        const std::int32_t offset = b % per_page;
                        const BoundaryTree::Node& bn = *chain[static_cast<std::size_t>(page_index)];
                        const CacheKey key{.group_id = group_id, .content_hash = bn.hash, .page_offset = offset};
                        if (!add_required_key(bn, g, key, /*is_state=*/false)) return std::nullopt;
                    }
                }
            }
            if (branch.rows.empty()) return std::nullopt;
            std::ranges::sort(branch.rows, [&](const auto& a, const auto& b) {
                return std::tuple{a.first, store.GroupIsState(a.second.group_id), a.second.group_id,
                                  a.second.page_offset} < std::tuple{b.first, store.GroupIsState(b.second.group_id),
                                                                     b.second.group_id, b.second.page_offset};
            });
            return branch;
        };

        // Pre-rank hybrid Host checkpoints once (outside placement retries) in
        // `planHostSegments` order so LRU cleaning evicts-prepares the same
        // dirty checkpoints that Host segment write-back will evict first.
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
        bool has_disk_state_entries = false;
        if (store.NumStateGroups() > 0) {
            const CheckpointAging aging = coordinator_.History().CheckpointAgingFor(CacheTier::kHost);
            std::unordered_set<const BoundaryTree::Node*> seen_ckpt_nodes;
            for (std::size_t g = 0; g < store.Groups().size(); ++g) {
                if (!store.GroupIsState(g)) continue;
                if (disk_pool != nullptr && store.Groups()[g].Index().NumEntries(*disk_pool) > 0) {
                    has_disk_state_entries = true;
                }
                store.Groups()[g].Index().ForEachEntry(
                    host_pool, [&](const CacheKey& key, const PrefixCacheIndex::CachedBlockSnapshot& entry) {
                        if (entry.pinned) return;
                        const BoundaryTree::Node* node = store.Boundaries().Find(key.content_hash);
                        if (node == nullptr || !seen_ckpt_nodes.insert(node).second) return;
                        std::uint64_t state_epoch = 0;
                        std::optional<CacheBlockLocation> first_loc;
                        bool any_dirty = false;
                        bool any_uncleanable = false;
                        bool all_dirty_admitted = true;
                        std::int32_t present_host_states = 0;
                        for (std::size_t sg = 0; sg < store.Groups().size(); ++sg) {
                            if (!store.GroupIsState(sg)) continue;
                            const CacheKey skey{
                                .group_id = store.Groups()[sg].Id(), .content_hash = node->hash, .page_offset = 0};
                            const auto sentry = store.Groups()[sg].Index().Inspect(host_pool, skey);
                            if (!sentry) continue;
                            ++present_host_states;
                            if (!sentry->pinned) {
                                state_epoch = std::max(state_epoch, sentry->metadata.eviction.last_access_epoch);
                                if (!first_loc ||
                                    std::pair{sentry->location.lcm_block_id, sentry->location.slot_index} <
                                        std::pair{first_loc->lcm_block_id, first_loc->slot_index}) {
                                    first_loc = sentry->location;
                                }
                            }
                            const bool on_disk =
                                disk_pool != nullptr && store.Groups()[sg].Index().Contains(*disk_pool, skey);
                            if (on_disk) continue;
                            any_dirty = true;
                            if (sentry->pinned || !MetadataIsCleanable(sentry->metadata) ||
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
                            // Require all State groups on Host or Disk before
                            // attempting to publish State.
                            if (present_host_states + node->StateEntries(BoundaryTree::kDisk) <
                                store.NumStateGroups()) {
                                return;
                            }
                            include_state = true;
                        } else if (node->StateEntries(BoundaryTree::kDisk) == store.NumStateGroups() &&
                                   node->boundary_tokens >= config_.min_clean_tokens) {
                            // Host State is already clean on Disk; repair any
                            // lost Disk KV/SWA ancestors underneath it.
                            include_state = false;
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

        std::unordered_set<const BoundaryTree::Node*> unplaceable_tips;
        std::size_t first_failed_dropped = 0;

        for (std::size_t attempt = 0; attempt < kMaxPlacementAttempts && !placed; ++attempt) {
            std::vector<PlannedBranch> branches;
            std::unordered_set<CacheKey, CacheKeyHash> planned_keys;
            std::unordered_set<const BoundaryTree::Node*> visited_tips;

            const auto accept_branch = [&](std::optional<PlannedBranch> maybe_branch) {
                if (!maybe_branch) return;
                bool has_new = false;
                for (const auto& [_, key] : maybe_branch->rows) {
                    if (planned_keys.insert(key).second) has_new = true;
                }
                if (has_new) branches.push_back(std::move(*maybe_branch));
            };

            if (store.NumStateGroups() > 0) {
                for (const auto& cand : hybrid_candidates) {
                    if (planned_keys.size() >= credits) break;
                    if (unplaceable_tips.contains(cand.node) || !visited_tips.insert(cand.node).second) continue;
                    accept_branch(resolve_branch(*cand.node, cand.include_state));
                }
                // Repair dirty Host history needed by Disk-only qualifying
                // checkpoints whose State already left Host.
                if (planned_keys.size() < credits && has_disk_state_entries) {
                    std::pmr::monotonic_buffer_resource scratch;
                    const CacheEvictionCandidates::LocationSet empty_locations{&scratch};
                    CacheEvictionCandidates candidates{store.Groups(), host_pool,
                                                       coordinator_.History().CheckpointAgingFor(CacheTier::kHost)};
                    std::unordered_set<const BoundaryTree::Node*> checked_history_nodes;
                    while (planned_keys.size() < credits) {
                        const auto candidate = candidates.Next({}, empty_locations, empty_locations,
                                                               [](CacheBlockLocation) { return false; });
                        if (!candidate) break;
                        if (store.GroupIsState(candidate->group_id)) continue;
                        const auto key =
                            store.Groups()[candidate->group_id].Index().KeyOf(host_pool, candidate->location);
                        if (!key || !dirty(*key) || planned_keys.contains(*key)) continue;
                        const BoundaryTree::Node* node = store.Boundaries().Find(key->content_hash);
                        if (node == nullptr || node->checkpoint_boundaries_in_subtree[BoundaryTree::kDisk] == 0 ||
                            !checked_history_nodes.insert(node).second) {
                            continue;
                        }
                        const BoundaryTree::Node* disk_tip = min_qualifying_disk_tip(node);
                        if (disk_tip == nullptr || unplaceable_tips.contains(disk_tip) ||
                            !visited_tips.insert(disk_tip).second) {
                            continue;
                        }
                        accept_branch(resolve_branch(*disk_tip, /*include_state=*/false));
                    }
                }
            } else {
                std::pmr::monotonic_buffer_resource scratch;
                const CacheEvictionCandidates::LocationSet empty_locations{&scratch};
                CacheEvictionCandidates candidates{store.Groups(), host_pool, CheckpointAging{}};
                std::unordered_set<const BoundaryTree::Node*> checked_nodes;
                while (planned_keys.size() < credits) {
                    const auto candidate =
                        candidates.Next({}, empty_locations, empty_locations, [](CacheBlockLocation) { return false; });
                    if (!candidate) break;
                    const auto key = store.Groups()[candidate->group_id].Index().KeyOf(host_pool, candidate->location);
                    if (!key || !dirty(*key) || planned_keys.contains(*key)) continue;
                    const BoundaryTree::Node* node = store.Boundaries().Find(key->content_hash);
                    if (node == nullptr || !checked_nodes.insert(node).second) continue;

                    const BoundaryTree::Node* target_tip = nullptr;
                    if (config_.min_clean_tokens == 0 && !config_.require_reuse_for_cleaning) {
                        target_tip = node;
                    } else {
                        bool host_tip = node->boundary_tokens >= config_.min_clean_tokens;
                        if (host_tip && config_.require_reuse_for_cleaning) {
                            bool any_dirty_on_node = false;
                            bool all_dirty_reused = true;
                            store.ForEachBoundaryKey(
                                CacheKey{.content_hash = node->hash}, node->tail_tokens,
                                [&](std::size_t g, const CacheKey& bkey) {
                                    if (!all_dirty_reused) return;
                                    const auto entry = store.Groups()[g].Index().Inspect(host_pool, bkey);
                                    if (!entry) return;
                                    if (disk_pool != nullptr && store.Groups()[g].Index().Contains(*disk_pool, bkey)) {
                                        return;
                                    }
                                    any_dirty_on_node = true;
                                    if (!admits_entry(entry->metadata, bkey, *node)) all_dirty_reused = false;
                                });
                            host_tip = any_dirty_on_node && all_dirty_reused;
                        }
                        if (host_tip) {
                            target_tip = node;
                        } else {
                            // Repair lost Disk ancestors under a qualifying
                            // Disk-only or Host-clean descendant.
                            target_tip = min_qualifying_disk_tip(node);
                        }
                    }
                    if (target_tip == nullptr || unplaceable_tips.contains(target_tip) ||
                        !visited_tips.insert(target_tip).second) {
                        continue;
                    }
                    accept_branch(resolve_branch(*target_tip, /*include_state=*/false));
                }
            }

            if (branches.empty()) break;

            std::size_t attempt_dropped = 0;
            if (place_branches(branches, ticket, attempt_dropped, saturated)) {
                dropped_rows = attempt_dropped;
                placed = true;
                break;
            }
            if (attempt == 0) first_failed_dropped = attempt_dropped;
            if (branches.front().tip != nullptr) {
                unplaceable_tips.insert(branches.front().tip);
            } else {
                break;
            }
        }
        if (!placed) {
            dropped_rows = first_failed_dropped;
        }
    }

    dropped_cleanings_ += dropped_rows;
    if (!placed) {
        // Snapshot after temporary Ticket/source/dependency refs are released
        // so the next tick returns in O(1) until Host or Disk state changes.
        idle_fingerprint_ = cleaningStateFingerprint(hostStateFingerprint());
        return;
    }

    ticket.saturated_disk = saturated;
    const std::uint64_t id = nextId();
    commands_.push_back(command(id, ticket));
    operations_.emplace(id, std::move(ticket));
    ++transfer_version_;
    if (saturated) {
        disk_saturated_host_fingerprint_ = hostStateFingerprint();
    }
}

void DiskTransferManager::Complete(const cache::DiskDone& event) {
    const auto it = operations_.find(event.op_id);
    if (it == operations_.end() || it->second.completed) {
        throw std::invalid_argument("a Disk completion names no pending operation");
    }
    Ticket& ticket = it->second;
    ticket.completed = true;
    ++transfer_version_;
    idle_fingerprint_.reset();
    if (ticket.kind == DiskOpKind::kRead) {
        if (event.success) {
            read_blocks_ += ticket.keys.size();
            if (!ticket.detached) {
                for (std::size_t i = 0; i < ticket.keys.size(); ++i) {
                    coordinator_.Host().CacheHostBlock(ticket.host_blocks[i], ticket.keys[i],
                                                       /*inherited_metadata=*/std::nullopt);
                }
                if (ticket.tail) {
                    coordinator_.Host().CacheHostTail(ticket.tail_prior, *ticket.tail);
                }
            }
        } else {
            ++failed_reads_;
            disk_saturated_host_fingerprint_.reset();
            spdlog::warn("[Disk] read op_id={} of {} blocks failed; dropping their Disk entries", event.op_id,
                         ticket.keys.size());
            for (std::size_t i = 0; i < ticket.keys.size(); ++i)
                coordinator_.Disk().DropUnreadableEntry(ticket.keys[i], ticket.disk_blocks[i]);
            ticket.host_blocks.clear();
        }
        ticket.disk_blocks.clear();
        // A request still holds the published Host entries until its
        // admission acquires them (the Ready hold); one that gave up let go.
        if (ticket.detached) operations_.erase(it);
        return;
    }
    const bool was_saturated = ticket.saturated_disk;
    if (event.success) {
        written_blocks_ += ticket.keys.size();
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
        ++failed_writes_;
        disk_saturated_host_fingerprint_.reset();
        spdlog::warn("[Disk] write op_id={} of {} blocks failed", event.op_id, ticket.keys.size());
    }
    operations_.erase(it);
    if (event.success && was_saturated) {
        // Snapshot after publication and source unpinning so Disk saturation
        // with Host-resident copies suppresses idle ping-pong until Host or
        // Disk residency changes externally.
        disk_saturated_host_fingerprint_ = hostStateFingerprint();
    }
}

void DiskTransferManager::detach(std::uint64_t id) noexcept {
    const auto it = operations_.find(id);
    FatalCheck(it != operations_.end() && !it->second.detached, "a Disk lease names an attached operation");
    Ticket& ticket = it->second;
    ticket.detached = true;
    ++transfer_version_;
    idle_fingerprint_.reset();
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
                ++transfer_version_;
                idle_fingerprint_.reset();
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

bool DiskTransferManager::branchDependenciesIndexed(const Ticket::Branch& branch) const {
    return std::ranges::all_of(branch.required_published_deps,
                               [&](const CacheKey& key) { return coordinator_.Disk().ContainsDiskCachedBlock(key); });
}

void DiskTransferManager::filterCleaning(Ticket& ticket) {
    const bool keys_ok = std::ranges::all_of(ticket.keys, [&](const CacheKey& key) { return mayClean(key); });
    // Pre-existing Disk dependencies must still be indexed before issuing
    // (intra-ticket shared-prefix deps are validated at Complete() after their
    // owning earlier branch publishes).
    std::unordered_set<CacheKey, CacheKeyHash> ticket_keys(ticket.keys.begin(), ticket.keys.end());
    const bool deps_ok = std::ranges::all_of(ticket.branches, [&](const Ticket::Branch& branch) {
        return std::ranges::all_of(branch.required_published_deps, [&](const CacheKey& key) {
            return ticket_keys.contains(key) || coordinator_.Disk().ContainsDiskCachedBlock(key);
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
