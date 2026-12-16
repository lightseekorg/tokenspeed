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

#include "scheduler/scheduler.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include <spdlog/spdlog.h>

#include "core/token_container.h"
#include "cache/tier/transfer.h"
#include "core/profile_span.h"
#include "fsm/forward_events.h"
#include "fsm/forward_states.h"
#include "fsm/storage_events.h"
#include "scheduler/capacity_model.h"
#include "scheduler/operations/admission.h"
#include "scheduler/operations/forward.h"
#include "scheduler/operations/group_demands.h"
#include "cache/prefix/prefix_hasher.h"
#include "utils.h"

namespace tokenspeed {

namespace {

std::int32_t hostPoolBlocks(const SchedulerConfig& config) {
    return config.HasHostCache() ? config.host_allocator.NumUsableBlocks() : 0;
}

std::int32_t snapshotPoolBlocks(const SchedulerConfig& config) {
    return config.HasSnapshotPool() ? config.snapshot_allocator.NumUsableBlocks() : 0;
}

std::int32_t diskPoolBlocks(const SchedulerConfig& config) {
    return config.HasDiskCache() ? config.disk_allocator.NumUsableBlocks() : 0;
}

std::vector<std::int32_t> slotsPerParentByGroup(const SchedulerConfig& config) {
    std::vector<std::int32_t> slots_per_group;
    slots_per_group.reserve(config.cache_groups.size());
    for (const CacheGroupConfig& group : config.cache_groups) {
        // Placeholder packing for L1 mapped host groups; CacheStore registers
        // their actual block capacity via RegisterL1MappedHostGroup.
        slots_per_group.push_back(group.l1_mapped_host_pool ? 1 : group.cache_blocks_per_lcm_block);
    }
    return slots_per_group;
}

// config_ is the first member, so routing it through this helper validates the
// configuration before any pool or the coordinator is built off it.
SchedulerConfig validated(SchedulerConfig config) {
    config.Validate();
    return config;
}

// Keep configuration errors ahead of policy selection, as in the original
// constructor. The shared constructor also validates explicitly injected policies.
std::unique_ptr<PrefillPolicy> makeConfiguredPrefillPolicy(const SchedulerConfig& config) {
    config.Validate();
    return MakePrefillPolicy(config.prefill_scheduling_policy.value_or(
                                 config.enable_short_prefill_first ? PrefillSchedulingPolicyKind::kShortPrefillFirst
                                                                   : PrefillSchedulingPolicyKind::kFifo),
                             config.short_prefill_aging);
}

}  // namespace

Scheduler::Scheduler(SchedulerConfig config) : Scheduler(config, makeConfiguredPrefillPolicy(config)) {}

Scheduler::Scheduler(SchedulerConfig config, std::unique_ptr<PrefillPolicy> prefill_policy)
    : config_{validated(std::move(config))},
      checkpoints_{config_.ResolveCheckpoints()},
      prefill_policy_{std::move(prefill_policy)},
      req_pool_allocator_{config_.max_resident_requests},
      decode_slots_{config_.role == Role::kD ? config_.max_batch_size : 0},
      snapshot_slots_{config_.max_retracted_requests},
      block_pool_{config_.device_allocator.NumUsableBlocks(), slotsPerParentByGroup(config_)},
      host_pool_{hostPoolBlocks(config_), config_.host_group_packing},
      snapshot_pool_{snapshotPoolBlocks(config_), config_.host_group_packing},
      disk_pool_{diskPoolBlocks(config_), config_.host_group_packing},
      coordinator_{MakeCoordinator(
          MakeSpecsFromConfig(config_), config_.prefix_granularity, block_pool_, config_.enable_l3_storage,
          hostPoolBlocks(config_) > 0 ? &host_pool_ : nullptr, diskPoolBlocks(config_) > 0 ? &disk_pool_ : nullptr,
          snapshotPoolBlocks(config_) > 0 ? &snapshot_pool_ : nullptr, config_.StreamsDeviceCacheToHost(),
          config_.host_write_policy == SchedulerConfig::HostWritePolicy::kWriteBack,
          config_.CheckpointRetentionRequests(), config_.checkpoint_retention_leaf_distance)},
      tier_transfers_{coordinator_},
      storage_transfers_{config_.enable_l3_storage
                             ? std::make_unique<StorageTransferManager>(coordinator_, *config_.storage_config)
                             : nullptr},
      disk_transfers_{config_.HasDiskCache() ? std::make_unique<DiskTransferManager>(coordinator_, *config_.disk_config)
                                             : nullptr},
      shared_l2_proxy_{config_.shared_l2_config ? std::make_unique<SharedL2Proxy>(coordinator_) : nullptr},
      peer_exports_{config_.peer_config ? std::make_unique<PeerExports>(*config_.peer_config) : nullptr},
      peer_host_landings_{config_.peer_config && config_.role != Role::kD
                              ? std::make_unique<PeerHostLandings>(coordinator_, *config_.peer_config)
                              : nullptr} {
    coordinator_.ConfigureEviction(config_.ResolveEvictionConfig());
    if (!prefill_policy_) throw std::invalid_argument("Scheduler: prefill policy must not be null");
    // config_.Validate() already ran; the body only derives state from it.
    if (shared_l2_proxy_) {
        coordinator_.SetDeviceHitCollection(true);
    }
    cache_group_ids_.reserve(config_.cache_groups.size());
    for (const CacheGroupConfig& group : config_.cache_groups) {
        cache_group_ids_.push_back(group.group_id);
    }
    const CapacityModel capacity{config_};
    max_single_request_tokens_ = capacity.MaxSingleRequestTokens(coordinator_.TotalLcmBlocks());
    max_unbudgeted_request_tokens_ = capacity.MaxUnbudgetedRequestTokens(coordinator_.TotalLcmBlocks());

    if (config_.enable_kv_cache_events) {
        coordinator_.SetCacheMutationSink([this](const CacheKey& key, CacheMutation mutation) {
            _assert(key.namespace_id == kDefaultCacheNamespaceId, "a tracked boundary lies in the default namespace");
            KvEventBoundary* boundary = kv_event_boundaries_.Find(key.content_hash);
            // A Host or Disk block can arrive for a boundary no publication here
            // ever described (for example, an L3 read): without its tokens there
            // is no event yet, so track the undescribed lower-tier boundary until
            // an admitting prompt supplies its tokens or its lower-tier residency
            // disappears.
            if (mutation == CacheMutation::kLowerTierResidency && boundary == nullptr) {
                if (coordinator_.HasLowerTierBoundary(key.content_hash)) {
                    kv_event_undescribed_lower_tier_.insert(key.content_hash);
                } else {
                    kv_event_undescribed_lower_tier_.erase(key.content_hash);
                }
                return;
            }
            FatalCheck(boundary != nullptr, "cache mutation on a KV event boundary with no token descriptor");
            markKvEventBoundaryForReconcile(boundary);
        });
    }

    // Validate requires in-forward checkpoints, and with them prefix caching,
    // outside the D role, which computes no prompt; without a State group
    // there is no checkpoint to demote.
    bool has_state_group = false;
    for (std::int32_t i = 0; i < coordinator_.NumGroups(); ++i) {
        has_state_group = has_state_group || coordinator_.GroupIsState(static_cast<std::size_t>(i));
    }
    if (checkpoints_.retention.demote_superseded && has_state_group) {
        checkpoint_lineage_.emplace();
    }
    // A peer's complete read demotes the holder's copy (PeerExports::Release)
    // through the same marks.
    coordinator_.SetCheckpointDemotion(checkpoint_lineage_.has_value() || peer_exports_ != nullptr);
    if (config_.peer_config) {
        next_peer_lease_ = config_.peer_config->incarnation << 32;
    }

    if (const char* level = std::getenv("SPDLOG_LEVEL")) {
        spdlog::set_level(spdlog::level::from_str(level));
    }
}

Scheduler::~Scheduler() {
    // The sink reads kv_event_boundaries_, which is destroyed before the
    // coordinator and the transfer managers whose in-flight segments release
    // boundary holds (and so report mutations) on their way out.
    coordinator_.SetCacheMutationSink(nullptr);
}

Request* Scheduler::findRequest(const std::string& request_id) {
    const auto it = requests_by_id_.find(request_id);
    return it == requests_by_id_.end() ? nullptr : it->second;
}

bool Scheduler::pdTransferInFlight(const Request& request) const {
    return PdTransferInFlight(config_.role, request);
}

bool Scheduler::PdTransferPinned(const std::string& request_id) const {
    const auto it = requests_by_id_.find(request_id);
    return it != requests_by_id_.end() && pdTransferInFlight(*it->second);
}

std::size_t Scheduler::groupIndex(const std::string& group_id) const {
    const auto it = std::ranges::find(cache_group_ids_, group_id);
    if (it == cache_group_ids_.end()) {
        throw std::out_of_range("Scheduler: unknown cache group '" + group_id + "'");
    }
    return static_cast<std::size_t>(std::distance(cache_group_ids_.begin(), it));
}

std::vector<KvCacheEvent> Scheduler::DrainKvEvents() {
    return DrainKvEventBatch().ToEvents();
}

KvEventBatch Scheduler::DrainKvEventBatch() {
    ProfileSpan profile_span{"Scheduler::DrainKvEventBatch"};
    if (!config_.enable_kv_cache_events) return {};
    for (const auto& hash : coordinator_.RefreshBoundaryRoutes(!disk_transfers_ || !disk_transfers_->Disabled())) {
        if (KvEventBoundary* boundary = kv_event_boundaries_.Find(hash)) {
            markKvEventBoundaryForReconcile(boundary);
        }
    }
    if (kv_event_boundaries_to_reconcile_.empty()) {
        return {};
    }
    kv_event_mutations_.clear();
    kv_event_mutations_.reserve(kv_event_boundaries_to_reconcile_.size());
    // Sample final residency once per boundary after the round's mutations.
    // Projection owns the only sort; its input need not put parents before children.
    for (KvEventBoundary* event_boundary : kv_event_boundaries_to_reconcile_) {
        event_boundary->needs_reconcile = false;
        const auto descriptor_tokens = event_boundary->stored->token_ids.size();
        const auto tail_tokens = descriptor_tokens < static_cast<std::size_t>(config_.prefix_granularity)
                                     ? static_cast<std::int32_t>(descriptor_tokens)
                                     : 0;
        const CacheKey boundary_key{.content_hash = event_boundary->content_hash};
        const auto status = coordinator_.BoundaryEventStatusFor(boundary_key, tail_tokens);
        const std::array<bool, kNumKvEventMedia> publishable{status.device_publishable, status.host_publishable,
                                                             status.disk_publishable};
        if (publishable != event_boundary->published) {
            const bool anywhere = status.device_publishable || status.host_publishable || status.disk_publishable;
            kv_event_mutations_.push_back({.block_hash = event_boundary->stored->block_hash,
                                           .stored = anywhere ? event_boundary->stored : KvEventDescriptorRef{},
                                           .resident = publishable});
        }
        event_boundary->published = publishable;
        if (!status.retains_descriptor) {
            kv_event_boundaries_.ExtractObject(event_boundary->content_hash, *event_boundary);
            releaseBoundarySlot(event_boundary);
        }
    }
    kv_event_boundaries_to_reconcile_.clear();
    KvEventBatch batch = kv_event_prefix_view_.ApplyMutations(kv_event_mutations_);
    // Release descriptor shared_ptrs so evicted descriptors are not kept alive until the next drain.
    kv_event_mutations_.clear();
    return batch;
}

bool Scheduler::ClearL1Cache() {
    return clearCache(false);
}

bool Scheduler::CanClearL1Cache() const {
    return cacheIsClearable(false);
}

bool Scheduler::ClearCache() {
    return clearCache(true);
}

void Scheduler::CancelStorageBackups() {
    if (storage_transfers_) storage_transfers_->CancelBackups();
    if (disk_transfers_) disk_transfers_->DropCleaning();
}

void Scheduler::CancelStorageForClear() {
    for (auto& request : requests_) {
        releaseStorage(*request);
        if (peer_host_landings_) {
            if (const auto* prefetch = request->GetIf<fsm::Prefetching>();
                prefetch != nullptr && prefetch->lease.IssuedBy(*peer_host_landings_)) {
                request->Apply(fsm::FinishPrefetchEvent{std::nullopt});
                request->peer_local_reason = "landing_cache_cleared";
            }
            if (auto* admission = request->AdmissionResourcesPtr();
                admission != nullptr && admission->storage_hold &&
                admission->storage_hold->lease.IssuedBy(*peer_host_landings_)) {
                admission->storage_hold.reset();
                if (admission->peer_landing) {
                    admission->peer_landing->cache_cleared = true;
                }
            }
        }
    }
    CancelStorageBackups();
}

bool Scheduler::CanClearCache() const {
    return cacheIsClearable(true);
}

bool Scheduler::CanPrepareStorageClear() const {
    return canPrepareStorageClear(/*allow_quarantined_disk=*/false);
}

bool Scheduler::StorageNonStorageClearable() const {
    return canPrepareStorageClear(/*allow_quarantined_disk=*/true);
}

bool Scheduler::canPrepareStorageClear(bool allow_quarantined_disk) const {
    if (!allow_quarantined_disk && DiskHasQuarantined()) return false;
    const bool has_pd_transfers = std::ranges::any_of(
        requests_, [this](const std::unique_ptr<Request>& request) { return pdTransferInFlight(*request); });
    if (has_pd_transfers || tier_transfers_.HasAnyInFlight() || RetractedSize() > 0) return false;
    auto storage_refs = storage_transfers_ ? storage_transfers_->HeldBlockRefs() : std::vector<const CacheBlockRef*>{};
    if (disk_transfers_) {
        const auto disk_host_refs = disk_transfers_->HeldHostBlockRefs();
        storage_refs.insert(storage_refs.end(), disk_host_refs.begin(), disk_host_refs.end());
    }
    if (peer_host_landings_) {
        const std::vector<const CacheBlockRef*> peer_refs = peer_host_landings_->HeldHostBlockRefs();
        storage_refs.insert(storage_refs.end(), peer_refs.begin(), peer_refs.end());
    }
    const auto disk_storage_refs =
        disk_transfers_ ? disk_transfers_->HeldDiskBlockRefs() : std::vector<const CacheBlockRef*>{};
    return coordinator_.CacheIsClearableAfterStorageDrain(storage_refs, disk_storage_refs);
}

bool Scheduler::CanClearCacheRetainingStorage() const {
    const bool has_pd_transfers = std::ranges::any_of(
        requests_, [this](const std::unique_ptr<Request>& request) { return pdTransferInFlight(*request); });
    if (has_pd_transfers || tier_transfers_.HasAnyInFlight() || RetractedSize() > 0) return false;
    // Disk operations and peer landings must release their references before
    // clearing. A quarantined Disk ticket can never release its references.
    if ((disk_transfers_ && disk_transfers_->HasPending()) || peerHostLandingsPending()) return false;
    std::vector<const CacheBlockRef*> retained;
    if (storage_transfers_) {
        std::vector<std::uint64_t> leases;
        for (const auto& request : requests_) {
            if (const auto* prefetch = request->GetIf<fsm::Prefetching>(); prefetch && prefetch->lease) {
                leases.push_back(prefetch->lease.OperationId());
            }
            if (const auto* admission = request->AdmissionResourcesPtr(); admission && admission->storage_hold) {
                leases.push_back(admission->storage_hold->lease.OperationId());
            }
            if (const auto* admission = request->AdmissionResourcesPtr(); admission && admission->storage_base_hold) {
                leases.push_back(admission->storage_base_hold->lease.OperationId());
            }
        }
        if (!storage_transfers_->CanRetainForClear(leases)) return false;
        retained = storage_transfers_->HeldBlockRefs();
    }
    return coordinator_.CacheIsClearableRetainingStorage(retained);
}

bool Scheduler::ClearCacheRetainingStorage() {
    if (!CanClearCacheRetainingStorage()) return false;
    CancelStorageForClear();
    if (storage_transfers_) storage_transfers_->RetainForClear();
    coordinator_.ClearCacheRetainingStorage();
    for (auto& request : requests_) {
        if (auto* admission = request->AdmissionResourcesPtr(); admission != nullptr && admission->peer_landing) {
            admission->peer_landing->cache_cleared = true;
        }
    }
    kv_event_undescribed_lower_tier_.clear();
    ++plan_calls_;
    spdlog::info("[Scheduler] flush completed with old storage references retained; remaining L3 capacity available");
    return true;
}

bool Scheduler::cacheIsClearable(bool include_host) const {
    const bool has_pd_transfers = std::ranges::any_of(
        requests_, [this](const std::unique_ptr<Request>& request) { return pdTransferInFlight(*request); });
    const bool has_tier_transfers = tier_transfers_.HasAnyInFlight() || (include_host && StoragePending());
    if (has_pd_transfers || has_tier_transfers || RetractedSize() > 0) {
        return false;
    }
    return coordinator_.CacheIsClearable(include_host);
}

bool Scheduler::clearCache(bool include_host) {
    // A live request's pages are protected by their pins, and the coordinator
    // completes its pin check before mutating anything -- so residency is not
    // this function's business. What IS its business are the writers the pins
    // do not cover: an asynchronous transfer still landing into a cached
    // block would race a clear that succeeded on the pin check alone. And the
    // images the pins do not show: a request suspended with its KV on Host
    // continues from those bytes once restored, so a flush (a weight update)
    // under it would resume old-weight KV under new weights. Its L2 leg is
    // pinned and would refuse the Host clear by itself; its snapshot-pool leg
    // is not indexed anywhere, so the suspended set is checked directly.
    const bool has_pd_transfers = std::ranges::any_of(
        requests_, [this](const std::unique_ptr<Request>& request) { return pdTransferInFlight(*request); });
    const bool has_tier_transfers = tier_transfers_.HasAnyInFlight() || (include_host && StoragePending());
    const std::size_t suspended = RetractedSize();
    if (has_pd_transfers || has_tier_transfers || suspended > 0) {
        spdlog::info("[Scheduler] flush {}cache rejected: pd_transfers={} tier_transfers={} suspended_requests={}",
                     include_host ? "" : "L1 ", has_pd_transfers, has_tier_transfers, suspended);
        return false;
    }
    const bool cleared = include_host ? coordinator_.ClearCache() : coordinator_.ClearDeviceCache();
    if (!cleared) {
        spdlog::info("[Scheduler] flush {}cache rejected: cached blocks are still pinned", include_host ? "" : "L1 ");
        return false;
    }
    ++plan_calls_;
    if (include_host) {
        for (auto& request : requests_) {
            if (auto* admission = request->AdmissionResourcesPtr(); admission != nullptr && admission->peer_landing) {
                admission->peer_landing->cache_cleared = true;
            }
        }
        kv_event_undescribed_lower_tier_.clear();
        if (storage_transfers_) storage_transfers_->ClearMetadata();
    }
    spdlog::info("[Scheduler] flush {}cache completed", include_host ? "" : "L1 ");
    return true;
}

void Scheduler::registerKvEventPrefixPages(Request& request, std::span<const std::string> prefix_hashes,
                                           std::int32_t first_page, std::int32_t past_end_page) {
    if (!config_.enable_kv_cache_events) {
        return;
    }
    _assert(first_page >= 0 && first_page <= past_end_page &&
                static_cast<std::size_t>(past_end_page) <= prefix_hashes.size(),
            "KV event page range is invalid");
    if (first_page == past_end_page) {
        return;
    }
    const auto begin = static_cast<std::size_t>(first_page);
    const auto end = static_cast<std::size_t>(past_end_page);
    kv_event_boundaries_.Reserve(kv_event_boundaries_.size() + (end - begin));

    std::optional<std::uint64_t> prev_hash;
    bool have_prev_hash = (begin == 0);
    if (begin > 0) {
        if (auto cached = request.CachedKvEventBlockHash(begin - 1)) {
            prev_hash = cached;
            have_prev_hash = true;
        } else if (const KvEventBoundary* prev_boundary =
                       kv_event_boundaries_.Find(ContentHash{prefix_hashes[begin - 1]})) {
            FatalCheck(prev_boundary->depth == first_page - 1,
                       "one cache content hash mapped to different KV event blocks");
            prev_hash = prev_boundary->stored->block_hash;
            have_prev_hash = true;
            request.RememberKvEventBlockHash(begin - 1, *prev_hash);
        }
    }

    for (std::size_t i = begin; i < end; ++i) {
        const ContentHash content_hash{prefix_hashes[i]};
        const auto [boundary, inserted] = kv_event_boundaries_.FindOrInsert(content_hash, [&]() -> KvEventBoundary* {
            if (!have_prev_hash) {
                prev_hash = request.KvEventBlockHashes(i).back();
                have_prev_hash = true;
            }
            const std::span<const std::int32_t> tokens = request.TokenSlice(
                static_cast<std::int32_t>(i) * config_.prefix_granularity, config_.prefix_granularity);
            const std::uint64_t block_hash = HashKvBlock(tokens, prev_hash);
            auto descriptor = std::make_shared<const KvEventDescriptor>(
                KvEventDescriptor{.block_hash = block_hash,
                                  .parent_block_hash = prev_hash,
                                  .token_ids = std::vector<std::int32_t>(tokens.begin(), tokens.end()),
                                  .block_size = config_.prefix_granularity});
            return acquireBoundarySlot(content_hash, std::move(descriptor), static_cast<std::int32_t>(i));
        });
        // Deliberate fast path (skipping FNV-1a rehashing on already-registered
        // boundaries): verify chain depth and parent block hash rather than
        // recomputing the block hash over page tokens, relying on cache
        // content-hash uniqueness.
        FatalCheck(boundary->depth == static_cast<std::int32_t>(i) &&
                       (!have_prev_hash || boundary->stored->parent_block_hash == prev_hash),
                   "one cache content hash mapped to different KV event blocks");
        prev_hash = boundary->stored->block_hash;
        have_prev_hash = true;
        request.RememberKvEventBlockHash(i, *prev_hash);
        if (inserted) {
            if (!kv_event_undescribed_lower_tier_.empty()) {
                kv_event_undescribed_lower_tier_.erase(content_hash);
            }
            // The next drain drops the descriptor if the publication never lands.
            markKvEventBoundaryForReconcile(boundary);
        }
    }
}

void Scheduler::registerUndescribedLowerTierKvEventPages(Request& request, std::span<const std::string> prefix_hashes) {
    if (!config_.enable_kv_cache_events || kv_event_undescribed_lower_tier_.empty() || prefix_hashes.empty()) {
        return;
    }
    std::size_t i = 0;
    while (i < prefix_hashes.size()) {
        if (!kv_event_undescribed_lower_tier_.contains(ContentHash{prefix_hashes[i]})) {
            ++i;
            continue;
        }
        const std::size_t run_start = i;
        ++i;
        while (i < prefix_hashes.size() && kv_event_undescribed_lower_tier_.contains(ContentHash{prefix_hashes[i]})) {
            ++i;
        }
        registerKvEventPrefixPages(request, prefix_hashes, static_cast<std::int32_t>(run_start),
                                   static_cast<std::int32_t>(i));
    }
}

void Scheduler::registerKvEventPublication(Request& request, std::span<const std::string> prefix_hashes,
                                           const CompletedPages& completed) {
    if (!config_.enable_kv_cache_events) {
        return;
    }
    // Pages below the new ones keep their descriptors while the request's own
    // published blocks hold them on the Device -- not after a restore brought
    // the request back on unpublished copies -- so the range starts at the
    // first page the publication registers an entry under.
    const auto num_pages = static_cast<std::int32_t>(prefix_hashes.size());
    const std::int32_t first_page = coordinator_.FirstPublishedPage(completed);
    registerKvEventPrefixPages(request, prefix_hashes, first_page, num_pages);
    // A sliding group's sink blocks are registered again under the pages
    // that hold them, below the window's.
    registerKvEventPrefixPages(request, prefix_hashes, 0,
                               std::min(coordinator_.PublishedSinkPages(completed), first_page));
    if (completed.tail) {
        registerKvEventTail(request, prefix_hashes, *completed.tail);
    }
}

std::vector<std::int32_t> Scheduler::kvEventTailsOf(const RetractionImage& image) const {
    std::vector<std::int32_t> tails;
    if (!config_.enable_kv_cache_events) {
        return tails;
    }
    for (const ImageTable& table : image.tables) {
        for (const ImageSlot& slot : table.slots) {
            if (!slot.InHostCache()) {
                continue;
            }
            // A published slot's boundary is on the Device, so it has its
            // descriptor; one with fewer tokens than a page is a tail's.
            const KvEventBoundary* boundary = kv_event_boundaries_.Find(slot.key.content_hash);
            FatalCheck(boundary != nullptr, "an imaged published slot has no KV event descriptor");
            const auto tail_tokens = static_cast<std::int32_t>(boundary->stored->token_ids.size());
            const std::int32_t boundary_pos = boundary->depth * config_.prefix_granularity + tail_tokens;
            if (tail_tokens < config_.prefix_granularity && std::ranges::find(tails, boundary_pos) == tails.end()) {
                tails.push_back(boundary_pos);
            }
        }
    }
    return tails;
}

void Scheduler::registerKvEventRestore(Request& request, std::span<const std::string> prefix_hashes,
                                       std::span<const std::int32_t> tails) {
    if (!config_.enable_kv_cache_events) {
        return;
    }
    registerKvEventPrefixPages(request, prefix_hashes, 0, static_cast<std::int32_t>(prefix_hashes.size()));
    for (const std::int32_t boundary : tails) {
        const auto full_pages = static_cast<std::size_t>(boundary / config_.prefix_granularity);
        _assert(full_pages <= prefix_hashes.size(), "an imaged tail lies inside the request's computed pages");
        const std::span<const std::string> pages = prefix_hashes.first(full_pages);
        const std::optional<TailPublication> tail =
            request.TailPublicationAt(boundary, pages.empty() ? std::string{} : pages.back());
        _assert(tail.has_value(), "an imaged tail lies strictly inside a page");
        registerKvEventTail(request, pages, *tail);
    }
}

void Scheduler::registerKvEventTail(Request& request, std::span<const std::string> prefix_hashes,
                                    const TailPublication& tail) {
    if (!config_.enable_kv_cache_events) {
        return;
    }
    const auto full_pages = static_cast<std::int32_t>(prefix_hashes.size());
    std::optional<std::uint64_t> parent_hash;
    bool have_parent_hash = (full_pages == 0);
    if (full_pages > 0) {
        const auto parent_page = static_cast<std::size_t>(full_pages - 1);
        if (auto cached = request.CachedKvEventBlockHash(parent_page)) {
            parent_hash = cached;
            have_parent_hash = true;
        } else if (const KvEventBoundary* prev_boundary =
                       kv_event_boundaries_.Find(ContentHash{prefix_hashes[parent_page]})) {
            FatalCheck(prev_boundary->depth == full_pages - 1,
                       "one cache content hash mapped to different KV event blocks");
            parent_hash = prev_boundary->stored->block_hash;
            have_parent_hash = true;
            request.RememberKvEventBlockHash(parent_page, *parent_hash);
        }
    }
    const auto [boundary, inserted] = kv_event_boundaries_.FindOrInsert(tail.hash, [&]() -> KvEventBoundary* {
        if (!have_parent_hash) {
            parent_hash = request.KvEventBlockHashes(static_cast<std::size_t>(full_pages)).back();
            have_parent_hash = true;
        }
        const std::span<const std::int32_t> tail_tokens =
            request.TokenSlice(full_pages * config_.prefix_granularity, tail.tail_tokens);
        const auto hash = HashKvBlock(tail_tokens, parent_hash);
        auto descriptor = std::make_shared<const KvEventDescriptor>(
            KvEventDescriptor{.block_hash = hash,
                              .parent_block_hash = parent_hash,
                              .token_ids = std::vector<std::int32_t>(tail_tokens.begin(), tail_tokens.end()),
                              .block_size = config_.prefix_granularity});
        return acquireBoundarySlot(tail.hash, std::move(descriptor), full_pages);
    });
    // Deliberate fast path (skipping FNV-1a rehashing on already-registered
    // tail boundaries): verify chain depth, tail length, and parent block hash
    // rather than recomputing the block hash over tail tokens, relying on cache
    // content-hash uniqueness.
    FatalCheck(boundary->depth == full_pages &&
                   boundary->stored->token_ids.size() == static_cast<std::size_t>(tail.tail_tokens) &&
                   (!have_parent_hash || boundary->stored->parent_block_hash == parent_hash),
               "one cache content hash mapped to different KV event blocks");
    if (inserted) {
        if (!kv_event_undescribed_lower_tier_.empty()) {
            kv_event_undescribed_lower_tier_.erase(tail.hash);
        }
        markKvEventBoundaryForReconcile(boundary);
    }
}

Scheduler::KvEventBoundary* Scheduler::acquireBoundarySlot(const ContentHash& content_hash, KvEventDescriptorRef stored,
                                                           std::int32_t depth) {
    KvEventBoundary* slot = nullptr;
    if (free_kv_event_boundaries_ != nullptr) {
        slot = free_kv_event_boundaries_;
        free_kv_event_boundaries_ = free_kv_event_boundaries_->next_free;
        *slot = KvEventBoundary{};
    } else {
        slot = &kv_event_boundary_storage_.emplace_back();
    }
    slot->content_hash = content_hash;
    slot->stored = std::move(stored);
    slot->depth = depth;
    return slot;
}

void Scheduler::releaseBoundarySlot(KvEventBoundary* boundary) {
    boundary->stored.reset();
    boundary->next_free = free_kv_event_boundaries_;
    free_kv_event_boundaries_ = boundary;
}

void Scheduler::markKvEventBoundaryForReconcile(KvEventBoundary* boundary) {
    if (!boundary->needs_reconcile) {
        boundary->needs_reconcile = true;
        kv_event_boundaries_to_reconcile_.push_back(boundary);
    }
}

void Scheduler::SetCacheEventSink(std::shared_ptr<CacheEventSink> sink) {
    if (submitted_requests_) {
        throw std::logic_error("install the cache event sink before submitting requests");
    }
    req_pool_allocator_.SetEventSink(sink.get());
    cache_event_sink_ = std::move(sink);
}

void Scheduler::validateRequestSpec(const RequestSpec& spec) const {
    const std::int32_t max_token_limit = CapacityModel::MaxRequestTokenLimit(config_);
    if (cache_event_sink_ && spec.admission_id == 0) {
        throw std::invalid_argument("cache events require the control plane admission identity");
    }
    if (spec.tokens.empty()) {
        throw std::invalid_argument("Scheduler: request tokens must be non-empty");
    }
    if (spec.tokens.size() > static_cast<std::size_t>(max_token_limit)) {
        throw std::invalid_argument("Scheduler: prompt exceeds the int32 token limit");
    }
    if (config_.role != Role::kD && config_.max_kv_page_num > 0 &&
        CeilDiv(spec.tokens.size(), static_cast<std::size_t>(config_.prefix_granularity)) >
            static_cast<std::size_t>(config_.max_kv_page_num)) {
        throw std::invalid_argument("Scheduler: prompt exceeds max_kv_page_num");
    }
    if (requests_by_id_.contains(spec.request_id) || admission_reservations_->pending.contains(spec.request_id)) {
        throw std::invalid_argument("Scheduler: duplicate request id '" + spec.request_id + "'");
    }
    if (config_.disable_retraction && spec.max_new_tokens == 0) {
        throw std::invalid_argument("Scheduler: completion admission requires a positive finite output budget");
    }
    if (config_.require_ready_claim && spec.admission_id == 0) {
        throw std::invalid_argument("Scheduler: Ready claims require a nonzero admission identity");
    }
    if (spec.imported_ready && !config_.require_ready_claim) {
        throw std::invalid_argument("Scheduler: a Ready import requires claim-gated execution");
    }
    if (spec.max_new_tokens < 0) {
        throw std::invalid_argument("Scheduler: max_new_tokens must be non-negative");
    }
    if (spec.shared_prefix_tokens.size() > 64 || std::ranges::any_of(spec.shared_prefix_tokens, [&](auto boundary) {
            return boundary <= 0 || static_cast<std::size_t>(boundary) >= spec.tokens.size();
        }))
        throw std::invalid_argument("Scheduler: invalid shared prefix boundaries");
    if (spec.max_cached_prefix_tokens < 0) {
        throw std::invalid_argument("Scheduler: max_cached_prefix_tokens must be non-negative");
    }
    const std::int64_t generation_reserve =
        config_.role == Role::kP ? 0 : std::max<std::int64_t>(spec.max_new_tokens, config_.decode_input_tokens);
    const std::int64_t token_limit = static_cast<std::int64_t>(spec.tokens.size()) + generation_reserve;
    if (token_limit > max_token_limit) {
        throw std::invalid_argument("Scheduler: request token limit " + std::to_string(token_limit) + " exceeds " +
                                    std::to_string(max_token_limit) +
                                    ", the int32 token range less its decode and rounding headroom");
    }
    if (token_limit > max_single_request_tokens_) {
        throw std::invalid_argument("Scheduler: request token limit " + std::to_string(token_limit) +
                                    " exceeds cache capacity " + std::to_string(max_single_request_tokens_));
    }
}

void Scheduler::insertRequests(std::vector<std::unique_ptr<Request>> pending_requests) {
    submitted_requests_ = submitted_requests_ || !pending_requests.empty();
    requests_.reserve(requests_.size() + pending_requests.size());
    for (auto& request : pending_requests) {
        const bool inserted = requests_by_id_.emplace(request->Id(), request.get()).second;
        FatalCheck(inserted, "validated request id became duplicate before insertion");
        requests_.push_back(std::move(request));
    }
}

std::unique_ptr<AdmissionReservation> Scheduler::TryReserveAdmission(const RequestSpec& spec) {
    if (!config_.require_ready_claim || config_.role != Role::kD) {
        throw std::invalid_argument("Scheduler: authoritative admission requires Ready D completion reservations");
    }
    validateRequestSpec(spec);
    refreshCompletionPressure();
    if (req_pool_allocator_.AvailableSlots() == 0 || bootstrap_paused_) return nullptr;
    if (spec.imported_ready) {
        const ReadySupplySnapshot supply = ReadySupply();
        if (ready_import_paused_ || supply.imports >= static_cast<std::size_t>(config_.max_batch_size / 2)) {
            return nullptr;
        }
    }
    auto request = std::make_unique<Request>(
        spec, config_.prefix_granularity,
        config_.role == Role::kD ||
            (config_.role == Role::kP &&
             config_.decode_allocation_policy != SchedulerConfig::DecodeAllocationPolicy::kDeferred));
    ExecutionPlan plan;
    AdmissionFeedback feedback;
    FirstChunkOutcome outcome =
        schedulePrefillFirstChunk(plan, feedback, request.get(), request->PrefillSize(), config_.decode_input_tokens,
                                  std::numeric_limits<std::int64_t>::max(), /*yield_tokens=*/0, /*must_complete=*/true,
                                  FirstChunkPurpose::kReserve);
    if (!outcome.event) return nullptr;
    // Decode prefix matching claims whole cached pages; the peer fills every
    // fresh prompt page. No deferred local copy can outlive an unpinned source.
    FatalCheck(std::ranges::all_of(plan.pages_to_copy, [](const auto& group) { return group.second.empty(); }) &&
                   plan.Operations().empty(),
               "Ready admission preparation must not defer local copy operations");
    request->AdmissionResourcesPtr()->prepared_admission = std::make_unique<PreparedAdmission>(
        PreparedAdmission{std::move(*outcome.event), std::move(plan), outcome.state_prefix_cached});
    return std::unique_ptr<AdmissionReservation>(
        new AdmissionReservation{*this, admission_reservations_, spec, std::move(request)});
}

void Scheduler::SubmitReservedRequest(const RequestSpec& spec, std::unique_ptr<AdmissionReservation> reservation) {
    if (!reservation || reservation->owner_ != this || !reservation->request_ || reservation->spec_ != spec) {
        throw std::invalid_argument("Scheduler: reservation owner or request content does not match");
    }
    if (requests_by_id_.contains(spec.request_id)) {
        throw std::invalid_argument("Scheduler: duplicate request id '" + spec.request_id + "'");
    }
    std::vector<std::unique_ptr<Request>> pending;
    pending.push_back(reservation->TakeRequest());
    insertRequests(std::move(pending));
}

void Scheduler::SubmitRequests(const std::vector<RequestSpec>& request_specs) {
    ProfileSpan profile_span{"Scheduler::SubmitRequests"};
    std::unordered_set<std::string> request_ids;
    request_ids.reserve(request_specs.size());
    for (const RequestSpec& spec : request_specs) {
        validateRequestSpec(spec);
        if (!request_ids.insert(spec.request_id).second) {
            throw std::invalid_argument("Scheduler: duplicate request id '" + spec.request_id + "'");
        }
    }
    if (config_.require_ready_claim) {
        // Legacy callers and internal imports cannot bypass the authority.
        // The batch owns all guards before any request becomes runnable.
        std::vector<std::unique_ptr<AdmissionReservation>> reservations;
        reservations.reserve(request_specs.size());
        for (const RequestSpec& spec : request_specs) {
            auto reservation = TryReserveAdmission(spec);
            if (!reservation) throw AdmissionBusy{};
            reservations.push_back(std::move(reservation));
        }
        std::vector<std::unique_ptr<Request>> pending;
        pending.reserve(reservations.size());
        for (auto& reservation : reservations) pending.push_back(reservation->TakeRequest());
        insertRequests(std::move(pending));
        return;
    }
    std::vector<std::unique_ptr<Request>> pending;
    pending.reserve(request_specs.size());
    for (const RequestSpec& spec : request_specs) {
        auto request = std::make_unique<Request>(
            spec, config_.prefix_granularity,
            config_.role == Role::kD ||
                (config_.role == Role::kP &&
                 config_.decode_allocation_policy != SchedulerConfig::DecodeAllocationPolicy::kDeferred));
        pending.push_back(std::move(request));
    }

    // With prefix caching, every first admission reads the prompt's page
    // hashes (the request keeps them). Hash them in the round the request
    // arrives, not in the prefill round, which admits many long prompts at
    // once. Without it, admission hashes nothing, and neither does this. Only
    // a batch that passed validation is hashed, so a rejected one stays cheap.
    if (!config_.disable_prefix_cache) {
        for (const std::unique_ptr<Request>& request : pending) {
            request->PromptPrefixHashes();
            if (!shared_l2_proxy_ && config_.role != Role::kD) {
                const std::int32_t max_tokens = cacheablePrefixTokens(*request);
                if (max_tokens > 0) {
                    auto* admission = request->AdmissionResourcesPtr();
                    const std::int32_t candidate_prefix_pages =
                        std::max((request->PrefillSize() - 1) / config_.prefix_granularity, 0);
                    admission->prefix_keys =
                        coordinator_.Prober().PreparePrefixKeys(request->PromptPrefixHashes(candidate_prefix_pages));
                    const PromptPrefix prompt{
                        .prefix_hashes = request->PromptPrefixHashes(max_tokens / config_.prefix_granularity),
                        .tokens = request->TokenSlice(0, max_tokens),
                        .max_tokens = max_tokens,
                        .prepared_keys = admission->prefix_keys};
                    const auto probe = coordinator_.Prober().ProbePromptPrefix(prompt);
                    admission->cached_prefix_tokens =
                        std::max(probe.device.num_common_tokens, probe.host.num_common_tokens);
                }
            }
        }
    }
    insertRequests(std::move(pending));
}

std::size_t Scheduler::BootstrappingSize() const {
    return static_cast<std::size_t>(std::ranges::count_if(
        requests_, [](const std::unique_ptr<Request>& request) { return request->AwaitsBootstrap(); }));
}

std::size_t Scheduler::WaitingSize() const {
    return static_cast<std::size_t>(std::ranges::count_if(requests_, [](const std::unique_ptr<Request>& request) {
        return request->IsAnyOf<fsm::Submitted, fsm::Prefetching, fsm::PeerLooking, fsm::Retracted, fsm::Restoring>() &&
               !request->AwaitsBootstrap();
    }));
}

std::size_t Scheduler::RetractedSize() const {
    return static_cast<std::size_t>(std::ranges::count_if(requests_, [](const std::unique_ptr<Request>& request) {
        return request->IsAnyOf<fsm::Retracted, fsm::Restoring>();
    }));
}

std::int64_t Scheduler::PendingPrefillTokens() const {
    std::int64_t tokens = 0;
    for (const auto& request : requests_) {
        if (const auto* admission = request->AdmissionResourcesPtr()) {
            tokens += std::int64_t{request->PrefillSize()} - admission->cached_prefix_tokens;
        } else if (request->Is<fsm::Prefilling>()) {
            tokens += std::int64_t{request->PrefillSize()} - request->NumComputedTokens();
        }
    }
    return tokens;
}

std::size_t Scheduler::DecodingSize() const {
    return static_cast<std::size_t>(std::ranges::count_if(
        requests_, [](const std::unique_ptr<Request>& request) { return request->Is<fsm::Decoding>(); }));
}

std::size_t Scheduler::ReadyWaitingSize() const {
    if (config_.role != Role::kD) {
        return 0;  // Only D requests wait for a separate execution permit.
    }
    return static_cast<std::size_t>(std::ranges::count_if(requests_, [](const std::unique_ptr<Request>& request) {
        return request->Is<fsm::PrefillDone>() && !request->HasDecodeSlot();
    }));
}

std::size_t Scheduler::PrefillSize() const {
    return static_cast<std::size_t>(std::ranges::count_if(requests_, [](const std::unique_ptr<Request>& request) {
        return request->IsAnyOf<fsm::Prefilling, fsm::RemotePrefilling, fsm::PrefillAwaitingResult,
                                fsm::PrefillAwaitingDestination, fsm::PrefillDone>();
    }));
}

std::size_t Scheduler::RunningSize() const {
    return static_cast<std::size_t>(std::ranges::count_if(requests_, [](const std::unique_ptr<Request>& request) {
        return request->IsAnyOf<fsm::Prefilling, fsm::PrefillAwaitingResult, fsm::PrefillAwaitingDestination,
                                fsm::PrefillDone, fsm::Decoding>();
    }));
}

std::size_t Scheduler::AwaitingDestinationSize() const {
    return static_cast<std::size_t>(std::ranges::count_if(requests_, [](const std::unique_ptr<Request>& request) {
        return request->Is<fsm::PrefillAwaitingDestination>();
    }));
}

std::int32_t Scheduler::AwaitingDestinationLcmBlocks() const {
    std::vector<std::span<const BlockTable>> request_tables;
    for (const auto& request : requests_) {
        if (!request->Is<fsm::PrefillAwaitingDestination>()) {
            continue;
        }
        request_tables.emplace_back(request->BlockTablesRef());
    }
    return coordinator_.CountActiveLcmBlocks(request_tables);
}

std::size_t Scheduler::RemotePrefillSize() const {
    return static_cast<std::size_t>(std::ranges::count_if(
        requests_, [](const std::unique_ptr<Request>& request) { return request->Is<fsm::RemotePrefilling>(); }));
}

std::size_t Scheduler::PdTransferSize() const {
    return static_cast<std::size_t>(std::ranges::count_if(
        requests_, [this](const std::unique_ptr<Request>& request) { return pdTransferInFlight(*request); }));
}

std::size_t Scheduler::PrefillInflightSize() const {
    if (config_.role != Role::kP) {
        return 0;
    }
    return static_cast<std::size_t>(std::ranges::count_if(requests_, [](const std::unique_ptr<Request>& request) {
        return request->IsAnyOf<fsm::PrefillDone, fsm::Decoding>();
    }));
}

std::int32_t Scheduler::ActiveLcmBlocks() const {
    const std::int32_t active = coordinator_.NumActiveLcmBlocks();
#ifndef NDEBUG
    // Prepared admissions own real tables even before joining requests_.
    std::vector<std::span<const BlockTable>> request_tables;
    const auto add_tables = [&](const Request& request) {
        if (request.HoldsPages()) request_tables.emplace_back(request.BlockTablesRef());
        const auto* admission = request.AdmissionResourcesPtr();
        if (admission && admission->prepared_admission) {
            request_tables.emplace_back(admission->prepared_admission->event.BlockTables());
        }
    };
    for (const auto& request : requests_) add_tables(*request);
    for (const auto& [id, request] : admission_reservations_->pending) add_tables(*request);
    _assert(active == coordinator_.CountActiveLcmBlocks(request_tables),
            "the tables' active-parent count drifted from their contents");
#endif
    return active;
}

std::int32_t Scheduler::EffectiveAvailableLcmBlocks() const {
    const std::int32_t available = AvailableLcmBlocks();
    const BlockPool& pool = coordinator_.Store().DevicePool();
    const std::int32_t total = coordinator_.TotalLcmBlocks();
    if (!pool.HasL1MappedHostGroups() || total <= 0) {
        return available;
    }
    std::int32_t effective = available;
    for (const std::uint32_t group_id : pool.L1MappedHostGroups()) {
        const std::int64_t group_total = pool.L1MappedHostBlockCount(group_id);
        if (group_total <= 0) {
            continue;
        }
        const auto& index = coordinator_.Store().Groups()[group_id].Index();
        const std::int64_t evictable =
            std::max<std::int64_t>(0, static_cast<std::int64_t>(index.NumEntries(pool)) -
                                          static_cast<std::int64_t>(index.NumPinnedEntries(pool)));
        const std::int64_t group_available = std::min<std::int64_t>(
            group_total, static_cast<std::int64_t>(pool.NumAvailableSlots(group_id)) + evictable);
        const std::int64_t scaled = (group_available * total) / group_total;
        effective = std::min(effective, static_cast<std::int32_t>(std::clamp<std::int64_t>(scaled, 0, total)));
    }
    return effective;
}

std::int32_t Scheduler::EffectiveActiveLcmBlocks() const {
    const std::int32_t active = ActiveLcmBlocks();
    const BlockPool& pool = coordinator_.Store().DevicePool();
    const std::int32_t total = coordinator_.TotalLcmBlocks();
    if (!pool.HasL1MappedHostGroups() || total <= 0) {
        return active;
    }
    std::int32_t effective = active;
    for (const std::uint32_t group_id : pool.L1MappedHostGroups()) {
        const std::int64_t group_total = pool.L1MappedHostBlockCount(group_id);
        const std::int64_t group_active = coordinator_.ActiveL1MappedHostBlocks(group_id);
        if (group_total > 0 && group_active > 0) {
            const std::int64_t scaled = CeilDiv(group_active * total, group_total);
            effective = std::max(effective, static_cast<std::int32_t>(std::min<std::int64_t>(scaled, total)));
        }
    }
    return effective;
}

std::int32_t Scheduler::EffectiveEmptyLcmBlocks() const {
    const std::int32_t empty = EmptyLcmBlocks();
    const BlockPool& pool = coordinator_.Store().DevicePool();
    const std::int32_t total = coordinator_.TotalLcmBlocks();
    if (!pool.HasL1MappedHostGroups() || total <= 0) {
        return empty;
    }
    std::int32_t effective_used = total - empty;
    for (const std::uint32_t group_id : pool.L1MappedHostGroups()) {
        const std::int64_t group_total = pool.L1MappedHostBlockCount(group_id);
        const std::int64_t group_available = pool.NumAvailableSlots(group_id);
        const std::int64_t group_used = std::max<std::int64_t>(0, group_total - group_available);
        if (group_total > 0 && group_used > 0) {
            const std::int64_t scaled = CeilDiv(group_used * total, group_total);
            effective_used = std::max(effective_used, static_cast<std::int32_t>(std::min<std::int64_t>(scaled, total)));
        }
    }
    return total - effective_used;
}

HostCacheStats Scheduler::GetHostCacheStats() const {
    auto policy_stats = coordinator_.GdsStats();
    policy_stats.checkpoint_planned = checkpoint_stats_->planned;
    policy_stats.checkpoint_allocated = checkpoint_stats_->allocated;
    policy_stats.checkpoint_materialized = checkpoint_stats_->materialized;
    policy_stats.checkpoint_published = checkpoint_stats_->published;
    policy_stats.checkpoint_cancelled = checkpoint_stats_->cancelled;
    policy_stats.checkpoint_extra_blocks = checkpoint_stats_->extra_blocks;
    policy_stats.checkpoint_chunk_end_fallbacks = checkpoint_stats_->chunk_end_fallbacks;
    policy_stats.checkpoint_fresh_rejected = checkpoint_stats_->fresh_rejected;
    policy_stats.checkpoint_rejected_extra_blocks = checkpoint_stats_->rejected_extra_blocks;
    policy_stats.checkpoint_rejected_unmeasured = checkpoint_stats_->rejected_unmeasured;
    return HostCacheStats{
        .prefix_hits = prefix_hit_stats_,
        .storage_query_hit_tokens = storage_transfers_ ? storage_transfers_->QueryHitTokens() : std::uint64_t{0},
        .publication_stores = tier_transfers_.WriteBackStatsFor(HostStoreCause::kPublication),
        .finish_stores = tier_transfers_.WriteBackStatsFor(HostStoreCause::kFinish),
        .retraction_stores = tier_transfers_.WriteBackStatsFor(HostStoreCause::kRetraction),
        .eviction_stores = tier_transfers_.WriteBackStatsFor(HostStoreCause::kEviction),
        .prefix_loads = tier_transfers_.PrefixLoadStats(),
        .restore_loads = tier_transfers_.RestoreLoadStats(),
        .host_evictions = coordinator_.Evictor().HostEvictions(),
        .store_candidates_dropped_by_flush = coordinator_.Host().StoreCandidatesDroppedByFlush(),
        .dead_entries_not_written_back = coordinator_.DeadEntriesNotWrittenBack(),
        .demoted_entries_not_written_back = coordinator_.DemotedEntriesNotWrittenBack(),
        .device_evictions = coordinator_.DeviceEvictions(),
        .gds_evictions = policy_stats,
        .lone_compactions = lone_requests_.Compactions(),
        .lone_compaction_moves = lone_requests_.CompactionMoves(),
        .checkpoint_resume_gaps = coordinator_.History().CheckpointResumeGaps(),
    };
}

std::int32_t Scheduler::CacheGroupTotalPages(const std::string& group_id) const {
    return config_.cache_groups[groupIndex(group_id)].total_pages;
}

std::int32_t Scheduler::CacheGroupAvailablePages(const std::string& group_id) const {
    return coordinator_.GroupAvailablePages(static_cast<std::int32_t>(groupIndex(group_id)));
}

std::vector<std::string> Scheduler::PrefixHashesForTokens(const std::vector<std::int32_t>& tokens) const {
    TokenContainer container(tokens);
    std::vector<std::span<const std::int32_t>> prefix_pages =
        container.FullPrefixPages(config_.prefix_granularity, false);
    // The last prompt token is always recomputed. Admission probes the same
    // (n - 1) / prefix_granularity candidate pages.
    const std::int32_t candidate_prefix_pages =
        std::max((static_cast<std::int32_t>(tokens.size()) - 1) / config_.prefix_granularity, 0);
    prefix_pages.resize(std::min(prefix_pages.size(), static_cast<std::size_t>(candidate_prefix_pages)));
    return ComputePrefixHashes(prefix_pages, "");
}

std::int32_t Scheduler::RequestTokenSize(const std::string& id) const {
    const auto it = requests_by_id_.find(id);
    return it == requests_by_id_.end() ? -1 : it->second->TokenSize();
}

bool Scheduler::RequestRetirementPending(const std::string& id, std::uint64_t admission_id) const {
    if (id.empty() || admission_id == 0) return true;
    const auto active = requests_by_id_.find(id);
    if (active != requests_by_id_.end() && active->second->AdmissionId() == admission_id) return true;
    const auto prepared = admission_reservations_->pending.find(id);
    if (prepared != admission_reservations_->pending.end() && prepared->second->AdmissionId() == admission_id) {
        return true;
    }
    return tier_transfers_.RequestRetirementPending(id, admission_id);
}

bool Scheduler::CanAbortBeforeAdmission(const std::string& id) const {
    const auto it = requests_by_id_.find(id);
    if (it == requests_by_id_.end()) return false;
    const Request& request = *it->second;
    if (request.ImportedReady()) {
        // No addresses have been offered until the target's landing plan.
        return request.IsAnyOf<fsm::Bootstrapping, fsm::Submitted>();
    }
    return config_.role == Role::kFused && request.IsAnyOf<fsm::Submitted, fsm::Prefetching, fsm::PeerLooking>();
}

bool Scheduler::IsWaitingForFirstDecode(const std::string& id) const {
    if (config_.role != Role::kD) return false;
    const auto it = requests_by_id_.find(id);
    return it != requests_by_id_.end() && it->second->Is<fsm::PrefillDone>() && it->second->ResultsInFlight() == 0;
}

std::vector<std::int64_t> Scheduler::AdmissionCapacityCurve(std::int32_t token_step) const {
    _assert(token_step > 0, "capacity curve step must be positive");
    CapacityModel model(config_);
    const BlockPool& pool = coordinator_.Store().DevicePool();
    const std::int64_t total = coordinator_.TotalLcmBlocks();
    std::vector<std::int64_t> curve;
    for (std::int64_t tokens = 0; tokens < MaxSingleRequestTokens(); tokens += token_step) {
        const auto upper =
            static_cast<std::int32_t>(std::min<std::int64_t>(tokens + token_step, MaxSingleRequestTokens()));
        const std::vector<std::int64_t> pages = model.SingleRequestGroupPages(upper);
        std::int64_t needed = model.LcmBlocksNeededFor(pages);
        if (pool.HasL1MappedHostGroups() && total > 0) {
            for (const std::uint32_t group_id : pool.L1MappedHostGroups()) {
                const std::int64_t group_total = pool.L1MappedHostBlockCount(group_id);
                if (group_total > 0 && group_id < pages.size() && pages[group_id] > 0) {
                    const std::int64_t scaled = CeilDiv(pages[group_id] * total, group_total);
                    needed = std::max(needed, std::min<std::int64_t>(scaled, total));
                }
            }
        }
        curve.push_back(needed);
    }
    return curve;
}

Scheduler::PrefillGateProbe Scheduler::ProbePrefillGate() const {
    PrefillGateProbe probe{.wants_prefill = false, .has_decode_work = false};
    if (config_.role != Role::kFused) {
        // Only the fused role has both kinds of work to choose between: a P
        // node is all prefill and a D node's prompts are its peer's.
        return probe;
    }
    bool pending_prefill = false;
    bool resident_prefill = false;
    for (const auto& request : requests_) {
        // Storage preparation has not admitted Device pages yet. Resident
        // chunks, however, must be able to consume their own reservations.
        if (request->Is<fsm::Prefilling>()) {
            resident_prefill = true;
        } else if (request->IsAnyOf<fsm::Submitted, fsm::Prefetching>()) {
            pending_prefill = true;
        } else if (request->IsAnyOf<fsm::PrefillDone, fsm::Decoding>()) {
            probe.has_decode_work = true;
        }
    }
    probe.wants_prefill = resident_prefill || (pending_prefill && belowPrefillWatermark());
    return probe;
}

bool Scheduler::belowPrefillWatermark() const {
    const std::int64_t total_pages = coordinator_.TotalLcmBlocks();
    if (total_pages > 0 && static_cast<std::int64_t>(ActiveLcmBlocks()) * 10 > total_pages * 9) {
        return false;
    }
    const BlockPool& pool = coordinator_.Store().DevicePool();
    if (!pool.HasL1MappedHostGroups()) {
        return true;
    }
#ifndef NDEBUG
    std::vector<std::span<const BlockTable>> request_tables;
    request_tables.reserve(requests_.size());
    for (const auto& request : requests_) {
        if (request->HoldsPages()) {
            request_tables.emplace_back(request->BlockTablesRef());
        }
    }
#endif
    for (const std::uint32_t group_id : pool.L1MappedHostGroups()) {
        const std::int64_t group_total = pool.L1MappedHostBlockCount(group_id);
        const std::int64_t active = coordinator_.ActiveL1MappedHostBlocks(group_id);
#ifndef NDEBUG
        _assert(active == coordinator_.CountActiveL1MappedHostBlocks(group_id, request_tables),
                "the tables' active L1 mapped host block count drifted from their contents");
#endif
        if (group_total > 0 && active * 10 > group_total * 9) {
            return false;
        }
    }
    return true;
}

ExecutionPlan Scheduler::NextExecutionPlan(PlanOptions options) {
    ProfileSpan profile_span{"Scheduler::NextExecutionPlan"};
    const auto gds_round_guard = coordinator_.Store().BeginGdsPlanningRound();
    std::vector<WriteBackOperation> write_back_operations = std::exchange(pending_write_back_operations_, {});
    // Dropping a finished request drops what it still holds elsewhere -- its
    // session's registration under its access epoch -- with it.
    std::erase_if(requests_, [this](const auto& request) {
        if (!request->template Is<fsm::Finished>()) {
            return false;
        }
        requests_by_id_.erase(request->Id());
        return true;
    });

    preparePrefetchStage(/*planning_forward=*/true);
    std::vector<Request*> candidates;
    candidates.reserve(requests_.size());
    // During this build the cache guard is exclusive. Offer an answered but
    // unreserved request to normal admission; only a committed local admission
    // revokes the weak grant seen by the peer worker.
    std::vector<std::pair<Request*, std::shared_ptr<fsm::PeerHostGrant>>> local_candidates;
    for (const auto& request : requests_) {
        auto* looking = request->GetIf<fsm::PeerLooking>();
        if (forward_allowed_ && looking && looking->host_grant && looking->host_grant->lookup_answered &&
            !looking->host_grant->landing) {
            local_candidates.emplace_back(request.get(), std::move(looking->host_grant));
            request->Apply(fsm::FinishPeerLookupEvent{std::nullopt});
        }
        // With a shared L2 pool a waiting prompt waits for its lookup to be
        // settled, so a prefix the pool holds is not recomputed.
        if (const auto* waiting = request->GetIf<fsm::Submitted>();
            waiting != nullptr && shared_l2_proxy_ &&
            waiting->admission.shared_l2_lookup_state != fsm::SharedL2LookupState::kSettled) {
            continue;
        }
        if (request->IsAnyOf<fsm::Submitted, fsm::Prefilling, fsm::RemotePrefilling, fsm::PrefillDone, fsm::Decoding,
                             fsm::Retracted>()) {
            candidates.push_back(request.get());
        }
    }
    if (config_.require_ready_claim) {
        // Preserve ordinary decode order. Unallocated imports compete only
        // after already queued P-to-D landings had their chance this round.
        std::stable_partition(candidates.begin(), candidates.end(), [](const Request* request) {
            return !request->ImportedReady() || !request->Is<fsm::Submitted>();
        });
    }
    ++plan_calls_;
    lone_requests_.StartPlan();
    const std::size_t num_live_requests = candidates.size();
    ExecutionPlan plan;
    for (const std::string& group_id : cache_group_ids_) {
        plan.pages_to_zero[group_id];
        plan.pages_to_copy[group_id];
    }
    BuiltOperations built;
    bool builds_work = false;
    if (forward_allowed_) {
        built = buildForwardOperations(plan, std::move(candidates), write_back_operations, options);
        builds_work = !built.forward.empty() || plan.remote_decode.has_value() || plan.remote_prefill.has_value();
        plan.With(ForwardBatch{std::move(built.forward)});
    }
    for (auto& [request, grant] : local_candidates) {
        if (request->Is<fsm::Submitted>()) {
            request->Apply(fsm::StartPeerLookupEvent{grant->lookup.lease, grant->lookup.deadline_us});
            request->GetIf<fsm::PeerLooking>()->host_grant = std::move(grant);
        } else if (request->IsAnyOf<fsm::Prefilling, fsm::PrefillDone>()) {
            plan.peer_local_choices.emplace_back(request->Id(), "local_sufficient");
        }
    }
    // What the build's admissions and restores evicted under the write-back
    // policy goes to the Host in this plan: their pages may already be granted
    // again, so the copy is stream-ordered and the runtime runs it ahead of
    // the plan's page reuse. Every eviction record is taken here, never in a
    // later plan. A no-op with nothing recorded.
    if (auto store = tier_transfers_.StartEvictionStores()) {
        write_back_operations.push_back(std::move(*store));
    }
    // The prefix entries the build's evictions (and everything since the last
    // plan) left dead on both tiers. Nothing is queued unless the Host
    // write-back policy evicts by segments.
    coordinator_.CollectDeadEntries();

    std::vector<SharedL2Operation> shared_l2_operations;
    if (shared_l2_proxy_) {
        // What the build's Device hits used, and what its admissions no
        // longer hold: the lookups they consumed, and the load-backs that
        // landed since the last plan.
        shared_l2_operations = shared_l2_proxy_->NextOperations(coordinator_.TakeDeviceHits());
        // The writes the finishes started pin their sources already: every
        // plan carries them, as it does a finish's Host store, so a round
        // without forwards does not hold them back.
        for (SharedL2WriteOperation& write : std::exchange(finish_shared_l2_writes_, {})) {
            shared_l2_operations.emplace_back(std::move(write));
        }
        if (forward_allowed_ && config_.StreamsDeviceCacheToHost()) {
            // The Host tier is the pool's proxy: the queued publications are
            // written to the pool, a bounded number at a time.
            for (SharedL2WriteOperation& write : tier_transfers_.StartSharedL2Writes(*config_.shared_l2_config)) {
                shared_l2_operations.emplace_back(std::move(write));
            }
        }
    } else if (forward_allowed_ && config_.StreamsDeviceCacheToHost()) {
        // Boundary publications of live requests: their owners hold the pages,
        // and the ticket pins them until the ACK, so the copy stays off the
        // forward's critical path.
        if (auto store =
                tier_transfers_.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication)) {
            write_back_operations.push_back(std::move(*store));
        }
    }

    // Store legs precede loads: the runtime fences page reuse behind the
    // stream-ordered stores. Host-only storage ops keep their own completion
    // protocol; their position does not add ordering against Device copies.
    if (!write_back_operations.empty()) {
        plan.With(CacheOperation{WriteBackBatch{write_back_operations}});
    }
    if (!built.snapshot_stores.empty()) {
        plan.With(CacheOperation{SnapshotStoreBatch{built.snapshot_stores}});
    }
    // The endpoints this plan's retractions published wait for the runtime's
    // commit, which it acknowledges under one fence for the whole plan.
    if (!uncommitted_state_pages_.empty()) {
        plan.state_commit_fence = next_state_commit_fence_++;
        state_commit_fences_.emplace(*plan.state_commit_fence, std::exchange(uncommitted_state_pages_, {}));
    }
    if (!built.load_backs.empty()) {
        plan.With(CacheOperation{LoadBackBatch{built.load_backs}});
    }
    if (!built.snapshot_restores.empty()) {
        plan.With(CacheOperation{SnapshotRestoreBatch{built.snapshot_restores}});
    }
    // Landings into Host and L3/Disk I/O start before admission, in this plan
    // whether or not it forwards.
    const bool has_storage_work = collectPrefetchOperations(plan, /*include_background_io=*/true);
    const bool has_shared_l2_work = !shared_l2_operations.empty();
    for (auto& operation : shared_l2_operations) {
        plan.With(CacheOperation{std::move(operation)});
    }
    trackStalledRounds(num_live_requests,
                       /*plan_is_empty=*/!builds_work && write_back_operations.empty() &&
                           built.snapshot_stores.empty() && !has_storage_work && built.load_backs.empty() &&
                           built.snapshot_restores.empty() && plan.aborts.empty() && !has_shared_l2_work);
    // The no-progress abort (docs/design/scheduler.md §1.4, §2), decided on
    // the diagnostic's own count: at the kNoProgressAbortPlans-th consecutive
    // stalled plan, unless lone-request compaction moved or published
    // something in it, the request the build left blocked for capacity with
    // no other request holding pages is aborted with a reason -- neither
    // eviction nor compaction can ever fund its admission, nor eviction a
    // landed image's restore that claims no cached page, so waiting would
    // last for good. Fused role only: on the P and D roles a Submitted
    // request stuck so has its PD transfer registered, which a scheduler
    // abort does not conclude, so a request stuck there waits behind the
    // warning as before. The abort ends the streak, like any plan carrying
    // an abort: the next request stuck alone is judged on a streak of its
    // own.
    if (config_.role == Role::kFused && stalled_rounds_ >= kNoProgressAbortPlans && !lone_requests_.ActedInPlan() &&
        built.blocked_alone != nullptr) {
        Request& stuck = *built.blocked_alone;
        const bool restore = stuck.Is<fsm::Retracted>();
        const std::string detail = fmt::format(
            "no progress for {} consecutive plans with no other request holding pages: its {} needs Device pages "
            "that {} (device LCM blocks active={}, empty={}, total={}{})",
            stalled_rounds_, restore ? "restore" : "admission",
            restore ? "eviction cannot free even when it claims no cached page"
                    : "neither eviction nor lone-request compaction can free",
            ActiveLcmBlocks(), EmptyLcmBlocks(), coordinator_.TotalLcmBlocks(), l1MappedHostPoolSummary());
        spdlog::warn("[Scheduler] no-progress abort: request {} ({} tokens) -- {}; aborting it", stuck.Id(),
                     stuck.TokenSize(), detail);
        plan.aborts.push_back(SchedulerAbort{
            .request_id = stuck.Id(),
            .reason = AbortReason::kNoProgress,
            .detail = detail,
        });
        stuck.Apply(fsm::AbortEvent{&coordinator_});
        stalled_rounds_ = 0;
    }
    return plan;
}

std::string Scheduler::l1MappedHostPoolSummary() const {
    const BlockPool& pool = coordinator_.Store().DevicePool();
    if (!pool.HasL1MappedHostGroups()) {
        return {};
    }
    std::string out;
    for (const std::uint32_t group_id : pool.L1MappedHostGroups()) {
        out += fmt::format(", l1_mapped_host {}={}/{}", cache_group_ids_[group_id], pool.NumAvailableSlots(group_id),
                           pool.L1MappedHostBlockCount(group_id));
    }
    return out;
}

void Scheduler::preparePrefetchStage(bool planning_forward) {
    // Unbounded per-round prefetch stage (no per-round request budget, matching
    // NextExecutionPlan() semantics): both NextExecutionPlan() and
    // PreparePrefetch() run this exact L3 -> Disk -> Peer sequence.
    if (storage_transfers_) {
        ProfileSpan profile_span{"Scheduler::prepareStorage"};
        for (const auto& request : requests_) prepareStorage(*request);
    }
    if (disk_transfers_) {
        ProfileSpan profile_span{"Scheduler::prepareDisk"};
        for (const auto& request : requests_) prepareDisk(*request);
    }
    if (peer_exports_) {
        ProfileSpan profile_span{"Scheduler::preparePeer"};
        for (const auto& request : requests_) preparePeer(*request, planning_forward);
    }
}

bool Scheduler::collectPrefetchOperations(ExecutionPlan& plan, bool include_background_io) {
    if (!peer_host_fetches_.empty()) {
        if (!include_background_io) {
            coordinator_.CollectDeadEntries();
        }
        for (PeerFetchOperation& fetch : std::exchange(peer_host_fetches_, {})) {
            plan.peer_fetches.push_back(std::move(fetch));
        }
    }
    std::vector<StorageOperation> storage_operations;
    if (storage_transfers_) {
        if (include_background_io) {
            if (storage_allowed_)
                storage_transfers_->StartBackups();
            else
                storage_transfers_->DropBackups();
            storage_transfers_->UpdateRetainedCapacityWarning();
        }
        storage_operations = storage_transfers_->TakeCommands();
    }
    std::vector<DiskOperation> disk_operations;
    if (disk_transfers_) {
        if (include_background_io) {
            // Cleaning copies dirty Host entries to Disk ahead of need; it runs
            // after the build, whose write-backs and evictions it then sees.
            if (storage_allowed_)
                disk_transfers_->StartCleaning();
            else
                disk_transfers_->DropCleaning();
        }
        disk_operations = disk_transfers_->TakeCommands();
        if (include_background_io) {
            // StartCleaning() may evict a last Disk State checkpoint via Disk
            // LRU, leaving checkpoint-less Host History entries dead; collect
            // them in the same round before DrainKvEventBatch reconciles
            // residency.
            coordinator_.CollectDeadEntries();
        }
    }
    const bool has_storage_work = !storage_operations.empty() || !disk_operations.empty();
    for (auto& operation : storage_operations) {
        plan.With(CacheOperation{std::move(operation)});
    }
    for (auto& operation : disk_operations) {
        plan.With(CacheOperation{std::move(operation)});
    }
    return has_storage_work;
}

ExecutionPlan Scheduler::PreparePrefetch() {
    ProfileSpan profile_span{"Scheduler::PreparePrefetch"};
    ExecutionPlan plan;
    if (!storage_transfers_ && !disk_transfers_ && !peer_exports_) {
        return plan;
    }
    const auto gds_round_guard = coordinator_.Store().BeginGdsPlanningRound();
    preparePrefetchStage(/*planning_forward=*/false);
    collectPrefetchOperations(plan, /*include_background_io=*/false);
    return plan;
}

void Scheduler::trackStalledRounds(std::size_t num_live_requests, bool plan_is_empty) {
    // Retained and terminal-unknown storage only protect their own addresses;
    // waiting for them cannot make a blocked request progress.
    const bool stalled = forward_allowed_ && !StorageProgressPending() && num_live_requests > 0 && plan_is_empty &&
                         !tier_transfers_.HasAnyInFlight() &&
                         std::ranges::none_of(requests_, [this](const std::unique_ptr<Request>& request) {
                             return request->ResultsInFlight() > 0 || pdTransferInFlight(*request);
                         });
    if (!stalled) {
        if (stalled_rounds_ >= kStalledRoundsBeforeWarning) {
            spdlog::info("[Scheduler] scheduling resumed after {} stalled rounds", stalled_rounds_);
        }
        stalled_rounds_ = 0;
        return;
    }
    ++stalled_rounds_;
    if (stalled_rounds_ >= kStalledRoundsBeforeWarning &&
        std::has_single_bit(static_cast<std::uint64_t>(stalled_rounds_))) {
        spdlog::warn(
            "[Scheduler] no work scheduled for {} consecutive rounds with {} live requests and nothing in flight "
            "(waiting={}, prefilling={}, decoding={}; device LCM blocks active={}, empty={}, total={}{}); "
            "they cannot progress until a request is aborted (on the fused role a lone request is aborted after {} "
            "such plans)",
            stalled_rounds_, num_live_requests, WaitingSize(), PrefillSize(), DecodingSize(), ActiveLcmBlocks(),
            EmptyLcmBlocks(), coordinator_.TotalLcmBlocks(), l1MappedHostPoolSummary(), kNoProgressAbortPlans);
    }
}

void Scheduler::Advance(const ExecutionEvent& event) {
    ProfileSpan profile_span{"Scheduler::Advance"};
    bool reconcile_storage_prefetches = false;
    for (const auto& item : event.Events()) {
        if (std::holds_alternative<cache::StorageTick>(item)) {
            reconcile_storage_prefetches = true;
        }
        std::visit([this](const auto& inner) { handleEvent(inner); }, item);
    }
    if (reconcile_storage_prefetches) {
        reconcileStoragePrefetches();
    }
    // Finishing is entered and forwards land only here, so this is the one
    // place a finished request can become settleable.
    settleFinishedRequests();
}

}  // namespace tokenspeed
