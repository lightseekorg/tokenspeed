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

// Peer prefix sharing (docs/rfcs/0004-peer-prefix-sharing.md): the holder
// answers lookups, pins and releases from its own cache; the reader asks
// once per prompt, admits a landing for what its holder can add, and either
// keeps the landed prefix or is admitted again from its local hit.

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>

#include <spdlog/spdlog.h>

#include "cache/prefix/prefix_hasher.h"
#include "core/profile_span.h"
#include "fsm/peer_events.h"
#include "fsm/storage_events.h"
#include "scheduler/scheduler.h"

namespace tokenspeed {
namespace {

PreparedPrefixKeys ReusablePreparedKeys(const CacheStore& store, const PreparedPrefixKeys& cached,
                                        std::size_t required_pages) {
    if (!cached || cached->size() != store.Groups().size()) {
        return {};
    }
    for (const auto i : store.MatchOrder()) {
        const auto blocks_per_boundary =
            static_cast<std::size_t>(store.BlocksPerBoundary(static_cast<std::int32_t>(i)));
        if ((*cached)[i].size() / blocks_per_boundary < required_pages) {
            return {};
        }
    }
    return cached;
}

}  // namespace

bool Scheduler::PeerPagesMatch(const cache::PeerLookup& lookup, std::int32_t num_tokens,
                               std::span<const PeerPage> pages) const {
    if (!PeerExports::Matches(coordinator_, lookup, num_tokens, pages)) {
        return false;
    }
    return peerPagesReady(pages);
}

bool Scheduler::peerPagesReady(std::span<const PeerPage> pages) const {
    // A decoded endpoint a retraction published holds its deferred state only
    // after the runtime acknowledged the commit (ExecutionPlan::
    // state_commit_fence); local forwards order behind it, a remote read
    // does not.
    if (std::ranges::any_of(pages, [&](const PeerPage& page) {
            return page.tier == CacheTier::kDevice && awaitsStateCommit(page.group_id, page.block_id);
        })) {
        return false;
    }
    if (!tier_transfers_.HasLoadBacksInFlight()) {
        return true;
    }
    // Local forwards wait on layerwise H2D fences; a remote reader cannot.
    // A PIN may export a load's Device destinations only after every rank
    // acknowledged it. Other Device pages and Host sources remain readable.
    const auto loading = tier_transfers_.LoadBackDestinations();
    return std::ranges::none_of(pages, [&](const PeerPage& page) {
        return page.tier == CacheTier::kDevice &&
               (page.group_id >= loading.size() || loading[page.group_id].contains(page.block_id));
    });
}
bool Scheduler::awaitsStateCommit(std::uint32_t group, std::int32_t page) const {
    const std::pair key{group, page};
    return uncommitted_state_pages_.contains(key) ||
           std::ranges::any_of(state_commit_fences_, [&](const auto& fence) { return fence.second.contains(key); });
}

namespace {

constexpr std::int64_t kMaxPeerDiskWaitUs = 50'000;

}  // namespace

Scheduler::PeerStats Scheduler::GetPeerStats() const {
    PeerStats stats{.frozen_targets = peer_frozen_targets_.size(),
                    .landed_tokens = peer_landed_tokens_,
                    .failed_landings = peer_failed_landings_,
                    .unused_host_landings = peer_unused_host_landings_,
                    .frozen_landings = peer_frozen_landings_};
    for (const auto& lease : peer_frozen_targets_) {
        if (const auto it = peer_target_holds_.find(lease); it != peer_target_holds_.end()) {
            stats.frozen_blocks += it->second.size();
        }
    }
    if (peer_exports_) {
        stats.leases = peer_exports_->NumLeases();
        stats.pinned_blocks = peer_exports_->NumPinnedBlocks();
    }
    if (peer_offer_tickets_) {
        stats.leases += peer_offer_tickets_->NumLeases();
        stats.pinned_blocks += peer_offer_tickets_->NumPinnedBlocks();
    }
    for (const auto& request : requests_) {
        stats.looking_requests += request->Is<fsm::PeerLooking>();
    }
    if (peer_host_landings_) stats.landing_requests += peer_host_landings_->NumLandings();
    return stats;
}

void Scheduler::handleEvent(const cache::PeerTick& event) {
    if (!peer_exports_) throw std::invalid_argument("a peer tick without configured peer sharing");
    if (event.now_us < peer_now_us_) throw std::invalid_argument("the peer clock moved backwards");
    peer_now_us_ = event.now_us;
    if (!event.expire) {
        return;
    }
    // Registered transfers time offers on the protocol thread. An answer can
    // reach all ranks before its deadline while a long forward owns the scheduler.
    const bool protocol_clock = config_.peer_config->versioned_shards || async_host_peer_;
    peer_exports_->Expire(peer_now_us_, protocol_clock);
    std::erase_if(peer_host_grants_, [](const auto& entry) { return entry.second.expired(); });
    for (const auto& request : requests_) {
        if (const auto* looking = request->GetIf<fsm::PeerLooking>();
            looking != nullptr && !protocol_clock && peer_now_us_ >= looking->deadline_us) {
            spdlog::debug("[Peer] rid={} lookup {} unanswered; admitted from the local hit", request->Id(),
                          looking->lease.id);
            request->Apply(fsm::FinishPeerLookupEvent{std::nullopt});
        }
        // A prefix landed into Host is held for the admission on the peer
        // clock; past it the Host keeps it as any other entry.
        auto* admission = request->AdmissionResourcesPtr();
        if (peer_host_landings_ && admission != nullptr && admission->storage_hold &&
            admission->storage_hold->lease.IssuedBy(*peer_host_landings_) &&
            peer_now_us_ >= admission->storage_hold->deadline_us) {
            spdlog::debug("[Peer] rid={} Host landing's ready hold expired before admission", request->Id());
            admission->storage_hold.reset();
            admission->storage_base_hold.reset();
            if (admission->peer_landing) {
                admission->peer_landing->ready_hold_expired = true;
            }
        }
    }
}

void Scheduler::handleEvent(const cache::PeerLookup& event) {
    if (!peer_exports_) throw std::invalid_argument("a peer lookup without configured peer sharing");
    peer_exports_->Lookup(coordinator_, event, peer_now_us_);
}

void Scheduler::handleEvent(const cache::PeerPin& event) {
    if (!peer_exports_) throw std::invalid_argument("a peer pin without configured peer sharing");
    peer_exports_->Pin(coordinator_, event, peer_now_us_, nullptr);
}

void Scheduler::handleEvent(const cache::PeerRelease& event) {
    if (!peer_exports_) throw std::invalid_argument("a peer release without configured peer sharing");
    peer_exports_->Release(coordinator_, event, peer_now_us_);
}

void Scheduler::handleEvent(const cache::PeerLookupAnswered& event) {
    for (const auto& request : requests_) {
        const auto* looking = request->GetIf<fsm::PeerLooking>();
        if (looking == nullptr || looking->lease != event.lease) {
            continue;
        }
        if (async_host_peer_ && looking->host_grant && event.num_tokens > 0) {
            looking->host_grant->lookup_answered = true;
            return;
        }
        request->Apply(fsm::FinishPeerLookupEvent{
            event.num_tokens > 0
                ? std::optional{fsm::PeerHit{
                      .lease = event.lease, .num_tokens = event.num_tokens, .checkpoint = event.checkpoint}}
                : std::nullopt});
        return;
    }
    // The request gave the wait up or ended: the soft pin expires at the holder.
}

void Scheduler::handleEvent(const cache::PeerTargetRetired& event) {
    RetirePeerTarget(event.lease);
}

void Scheduler::handleEvent(const cache::PeerFetchDone& event) {
    if (config_.peer_config && config_.peer_config->versioned_shards) {
        auto attempt = peer_target_attempts_.find(event.request_id);
        if (attempt == peer_target_attempts_.end() || attempt->second != event.lease) return;
        // A frozen landing can publish only a fallback, never readable tokens.
        if (event.frozen && event.num_tokens != 0) return;
        peer_target_attempts_.erase(attempt);
        if (event.frozen) {
            if (peer_target_holds_.contains(event.lease) && peer_frozen_targets_.insert(event.lease).second) {
                ++peer_frozen_landings_;
            }
        } else {
            RetirePeerTarget(event.lease);
        }
    }
    Request* request = findRequest(event.request_id);
    if (peer_host_landings_) {
        const auto* prefetch = request == nullptr ? nullptr : request->GetIf<fsm::Prefetching>();
        const bool waiting = prefetch != nullptr && prefetch->lease.IssuedBy(*peer_host_landings_);
        auto* active = request ? request->GetIf<fsm::PeerLooking>() : nullptr;
        std::optional<fsm::StorageReadyHold> saved_base;
        if (active && active->host_grant && active->host_grant->landing) {
            // Preserve any prior Disk/L3 Ready hold so the peer landing's Ready
            // hold does not clobber it: on success it steps aside into
            // `storage_base_hold`; on failure it is restored to `storage_hold`.
            saved_base = std::exchange(
                active->admission.storage_hold,
                fsm::StorageReadyHold{.lease = std::move(active->host_grant->landing), .deadline_us = peer_now_us_});
        }
        PeerHostLandings::Finished finished;
        if (const std::optional<std::int32_t> landed =
                peer_host_landings_->Finish(event.request_id, event.num_tokens, &finished)) {
            const auto* owner = request ? request->GetIf<fsm::PeerLooking>() : nullptr;
            const bool owns_landing = owner && owner->admission.storage_hold &&
                                      owner->admission.storage_hold->lease.IssuedBy(*peer_host_landings_);
            if (*landed == 0) {
                ++peer_failed_landings_;
            } else if (async_host_peer_ && !owns_landing) {
                ++peer_unused_host_landings_;
            } else {
                peer_landed_tokens_ += static_cast<std::uint64_t>(*landed);
            }
            // A request that let go of the landing has nothing to step.
            auto* looking = request ? request->GetIf<fsm::PeerLooking>() : nullptr;
            if (async_host_peer_ && looking && looking->admission.storage_hold &&
                looking->admission.storage_hold->lease.IssuedBy(*peer_host_landings_)) {
                if (*landed > 0) {
                    looking->admission.storage_hold->deadline_us =
                        PeerDeadline(peer_now_us_, config_.peer_config->host_ready_timeout_us);
                    looking->admission.peer_landing = fsm::PeerLandingOutcome{
                        .begin_tokens = finished.begin_tokens,
                        .end_tokens = finished.end_tokens,
                        .has_tail = finished.has_tail,
                    };
                    if (saved_base) {
                        looking->admission.storage_base_hold = std::move(saved_base);
                    }
                } else {
                    looking->admission.storage_hold = std::move(saved_base);
                }
                request->Apply(fsm::FinishPeerLookupEvent{std::nullopt});
            } else if (waiting) {
                // The landing's hold takes the request's one hold slot. A Ready
                // hold already there covers the prefix the landing extends: it
                // steps aside and lives as long as the landing's hold, or the
                // landed suffix would lose its base to Host eviction.
                std::optional<fsm::StorageReadyHold> base;
                if (*landed > 0) base = std::exchange(request->AdmissionResourcesPtr()->storage_hold, std::nullopt);
                request->Apply(fsm::FinishPrefetchEvent{
                    *landed > 0 ? std::optional{PeerDeadline(peer_now_us_, config_.peer_config->host_ready_timeout_us)}
                                : std::nullopt});
                if (*landed > 0) {
                    request->AdmissionResourcesPtr()->peer_landing = fsm::PeerLandingOutcome{
                        .begin_tokens = finished.begin_tokens,
                        .end_tokens = finished.end_tokens,
                        .has_tail = finished.has_tail,
                    };
                }
                if (base) request->AdmissionResourcesPtr()->storage_base_hold = std::move(base);
            }
            return;
        }
        if (active && saved_base) {
            active->admission.storage_hold = std::move(saved_base);
        }
    }
}

bool Scheduler::EnableAsyncHostPeer() {
    if (!peer_host_landings_) return false;
    async_host_peer_ = true;
    return true;
}

bool Scheduler::ApplyPeerExport(const cache::PeerLookup& event, std::int64_t now_us) {
    peer_exports_->Expire(now_us, /*retain_hard=*/true);
    // A duplicate lookup must not release pages still being read.
    if (peer_exports_->Held(event.lease)) return false;
    peer_exports_->Lookup(coordinator_, event, now_us);
    return peer_exports_->HasLease(event.lease);
}

bool Scheduler::PinPeerOffer(const cache::PeerLookup& checkpoint, const cache::PeerPin& pin, std::int64_t now_us) {
    if (!config_.peer_config || pin.pages.empty() || !peerPagesReady(pin.pages)) return false;
    if (!peer_offer_tickets_) peer_offer_tickets_ = std::make_unique<PeerExports>(*config_.peer_config);
    if (peer_offer_tickets_->HasLease(pin.lease)) return false;
    peer_offer_tickets_->Pin(coordinator_, pin, now_us, &checkpoint);
    return peer_offer_tickets_->Held(pin.lease);
}

bool Scheduler::ClosePeerOffer(const PeerLeaseId& lease, std::int64_t now_us) {
    // Absence is a completed close, including a retry after local release.
    if (!peer_offer_tickets_ || !peer_offer_tickets_->Held(lease)) return true;
    peer_offer_tickets_->Release(coordinator_, cache::PeerRelease{.lease = lease, .demote = false}, now_us);
    return true;
}
void Scheduler::ApplyPeerExport(const cache::PeerPin& event, std::int64_t now_us, const cache::PeerLookup* checkpoint) {
    peer_exports_->Expire(now_us, /*retain_hard=*/true);
    if (!peerPagesReady(event.pages)) return;
    peer_exports_->Pin(coordinator_, event, now_us, checkpoint);
}
void Scheduler::ApplyPeerExport(const cache::PeerRelease& event, std::int64_t now_us) {
    peer_exports_->Release(coordinator_, event, now_us);
}

std::optional<PeerFetchOperation> Scheduler::ReservePeerHost(const PeerLeaseId& lease, std::int32_t num_tokens,
                                                             bool& retry) {
    retry = false;
    if (!async_host_peer_ || !forward_allowed_ || !peer_frozen_targets_.empty()) return std::nullopt;
    const auto it = peer_host_grants_.find(lease);
    if (it == peer_host_grants_.end()) return std::nullopt;
    auto grant = it->second.lock();
    if (!grant || num_tokens <= 0 || num_tokens > grant->lookup.max_tokens ||
        peer_host_landings_->ContainsRequest(grant->lookup.request_id))
        return std::nullopt;
    const auto grain = config_.prefix_granularity;
    const auto num_prefix_pages = static_cast<std::size_t>(num_tokens / grain);
    const auto token_count = static_cast<std::size_t>(num_tokens);
    if (num_prefix_pages > grant->lookup.prefix_hashes.size() || token_count > grant->lookup.tokens.size()) {
        spdlog::warn(
            "ReservePeerHost: declining out-of-range peer offer (lease={}, num_tokens={}, prefix_pages={}, "
            "lookup_hashes={}, lookup_tokens={})",
            lease.id, num_tokens, num_prefix_pages, grant->lookup.prefix_hashes.size(), grant->lookup.tokens.size());
        return std::nullopt;
    }
    const auto hashes = std::span(grant->lookup.prefix_hashes).first(num_prefix_pages);
    const auto tokens = std::span(grant->lookup.tokens).first(token_count);
    std::optional<TailPublication> tail;
    if (auto count = num_tokens % grain) {
        const ContentHash prior = hashes.empty() ? ContentHash{} : ContentHash{hashes.back()};
        tail = TailPublication{.tail_tokens = count, .hash = HashPrefixPage(tokens.last(count), prior)};
    }
    PreparedPrefixKeys prepared_keys;
    if (Request* request = findRequest(grant->lookup.request_id)) {
        if (const auto* admission = request->AdmissionResourcesPtr(); admission != nullptr) {
            prepared_keys = ReusablePreparedKeys(coordinator_.Store(), admission->prefix_keys, hashes.size());
        }
    }
    PromptPrefix prompt{.prefix_hashes = hashes,
                        .tokens = tokens,
                        .max_tokens = num_tokens,
                        .tail = tail,
                        .prepared_keys = prepared_keys,
                        .shared_prefix_tokens = grant->shared_prefix};
    const auto probe = coordinator_.Prober().ProbePromptPrefix(prompt);
    const auto local = std::max(probe.device.num_common_tokens, probe.host.num_common_tokens);
    if (local >= num_tokens) return std::nullopt;
    prompt.prepared_keys = probe.group_keys;
    auto started =
        peer_host_landings_->Start(prompt, grant->lookup.request_id, lease, grant->lookup.holder, local, &retry);
    if (!started) return std::nullopt;
    peer_host_grants_.erase(it);
    if (config_.peer_config->versioned_shards) {
        started->fetch.prefix_hashes.assign(hashes.begin(), hashes.end());
        started->fetch.tokens.assign(tokens.begin(), tokens.end());
        peer_target_attempts_.emplace(started->fetch.request_id, lease);
        peer_target_holds_.emplace(lease, peer_host_landings_->Blocks(started->lease.OperationId()));
    }
    grant->landing = std::move(started->lease);
    return std::move(started->fetch);
}

std::optional<PeerHostLandings::Started> Scheduler::reservePeerHost(Request& request, const fsm::PeerHit& hit,
                                                                    std::optional<TailPublication>& tail) {
    const std::int32_t grain = config_.prefix_granularity;
    const auto hashes = request.PromptPrefixHashes(hit.num_tokens / grain);
    if (const std::int32_t tail_tokens = hit.num_tokens % grain; tail_tokens > 0) {
        const ContentHash prior = hashes.empty() ? ContentHash{} : ContentHash{hashes.back()};
        tail = TailPublication{
            .tail_tokens = tail_tokens,
            .hash = HashPrefixPage(request.TokenSlice(hit.num_tokens - tail_tokens, tail_tokens), prior)};
    }
    PreparedPrefixKeys prepared_keys;
    if (auto* admission = request.AdmissionResourcesPtr(); admission != nullptr) {
        prepared_keys = ReusablePreparedKeys(coordinator_.Store(), admission->prefix_keys, hashes.size());
    }
    PromptPrefix prompt{.prefix_hashes = hashes,
                        .tokens = request.TokenSlice(0, hit.num_tokens),
                        .max_tokens = hit.num_tokens,
                        .tail = tail,
                        .prepared_keys = prepared_keys,
                        .shared_prefix_tokens = request.SharedPrefixTokens()};
    const PrefixProbe probe = coordinator_.Prober().ProbePromptPrefix(prompt);
    const std::int32_t local = std::max(probe.device.num_common_tokens, probe.host.num_common_tokens);
    if (local >= hit.num_tokens) {
        request.peer_local_reason = "local_sufficient";
        return std::nullopt;
    }
    prompt.prepared_keys = probe.group_keys;
    auto landing = peer_host_landings_->Start(prompt, request.Id(), hit.lease, request.PeerHolder(), local);
    if (!landing) request.peer_local_reason = "local_blocked";
    return landing;
}

void Scheduler::startPeerHostLanding(Request& request) {
    auto& admission = request.GetIf<fsm::Submitted>()->admission;
    fsm::PeerHit hit = *std::exchange(admission.peer_hit, std::nullopt);
    std::optional<TailPublication> tail;
    auto started = reservePeerHost(request, hit, tail);
    if (!started) {
        // The local hit grew to the answer, or the Host cannot take the whole
        // answered prefix now: admitted from the local hit; the soft pin
        // lapses at the holder.
        spdlog::debug("[Peer] rid={} Host landing of {} tokens not started; admitted from the local hit", request.Id(),
                      hit.num_tokens);
        return;
    }
    spdlog::debug("[Peer] rid={} lands [{}, {}) from {} into Host ({} blocks)", request.Id(),
                  started->fetch.begin_tokens, hit.num_tokens, request.PeerHolder(),
                  started->fetch.destinations.size());
    if (config_.peer_config->versioned_shards) {
        peer_target_attempts_.emplace(request.Id(), hit.lease);
        peer_target_holds_.emplace(hit.lease, peer_host_landings_->Blocks(started->lease.OperationId()));
        started->fetch.checkpoint = std::move(hit.checkpoint);
        const auto hashes = request.PromptPrefixHashes(hit.num_tokens / config_.prefix_granularity);
        started->fetch.prefix_hashes.assign(hashes.begin(), hashes.end());
        const auto tokens = request.TokenSlice(0, hit.num_tokens);
        started->fetch.tokens.assign(tokens.begin(), tokens.end());
    }
    peer_host_fetches_.push_back(std::move(started->fetch));
    // The runtime always reports the landing (PeerFetchDone), after its
    // answers' deadlines or its quarantine: no soft deadline of its own.
    const auto hashes = request.PromptPrefixHashes(hit.num_tokens / config_.prefix_granularity);
    request.Apply(fsm::StartPrefetchEvent{std::move(started->lease),
                                          std::numeric_limits<std::int64_t>::max(),
                                          {hashes.begin(), hashes.end()},
                                          hit.num_tokens,
                                          std::move(tail)});
}

void Scheduler::preparePeer(Request& request, bool planning_forward) {
    auto* submitted = request.GetIf<fsm::Submitted>();
    if (submitted == nullptr) {
        return;
    }
    if (!peer_frozen_targets_.empty() && !request.PeerHolder().empty()) {
        // A failed read still owns Host blocks and may occupy the reader's
        // transport workers. Do not add landings, including previously answered
        // offers, until TargetRetired releases every frozen target. Normal local
        // admission can use the remaining cache capacity (cache-concepts.md).
        submitted->admission.peer_hit.reset();
        submitted->admission.peer_prepared = true;
        request.peer_local_reason = "local_blocked";
        return;
    }
    // A prompt its holder answered lands into Host before its admission; not
    // while frozen, so a flush or a weight update waits for no new landing.
    if (peer_host_landings_ && submitted->admission.peer_hit && forward_allowed_) {
        startPeerHostLanding(request);
        return;
    }
    if (submitted->admission.peer_prepared) {
        return;
    }
    const PeerConfig& limits = *config_.peer_config;
    const std::string& holder = request.PeerHolder();
    // The D role computes no prompt: what it lacks comes from its PD peer,
    // so it never reads from a holder, whatever the request names.
    const bool self_holder = !holder.empty() && CanonicalPeerEndpoint(holder) == CanonicalPeerEndpoint(limits.name);
    if (holder.empty() || self_holder || config_.role == Role::kD) {
        if (self_holder) request.peer_local_reason = "local_sufficient";
        submitted->admission.peer_prepared = true;
        return;
    }
    // When a request is not being admitted locally right now (either resident
    // slots are full, forwards are frozen, or this is a prefetch-only round
    // while in_flight is saturated) and local Disk is transiently busy with
    // in-flight reads, wait briefly (on the peer clock, independent of round
    // cadence) for `prepareDisk` to claim freed Disk credits before querying
    // the peer holder.
    if (disk_transfers_ && storage_allowed_ && coordinator_.Disk().NumDiskCachedBlocks() > 0 &&
        !submitted->admission.storage_prepared && disk_transfers_->HasProgressPending() &&
        (!forward_allowed_ || !planning_forward || req_pool_allocator_.AvailableSlots() == 0)) {
        const std::int64_t wait_us = std::min(kMaxPeerDiskWaitUs, config_.disk_config->wait_timeout_us);
        if (!submitted->admission.peer_disk_wait_deadline_us) {
            submitted->admission.peer_disk_wait_deadline_us = PeerDeadline(peer_now_us_, wait_us);
        }
        if (peer_now_us_ < *submitted->admission.peer_disk_wait_deadline_us) {
            return;
        }
    }
    submitted->admission.peer_prepared = true;
    const std::int32_t grain = config_.prefix_granularity;
    const std::int32_t max_tokens = cacheablePrefixTokens(request);
    const std::span<const std::string> hashes = request.PromptPrefixHashes(max_tokens / grain);
    const std::span<const std::int32_t> tokens = request.TokenSlice(0, max_tokens);
    auto& cached_keys = submitted->admission.prefix_keys;
    const PreparedPrefixKeys prepared_keys = ReusablePreparedKeys(coordinator_.Store(), cached_keys, hashes.size());
    const PrefixProbe probe =
        coordinator_.Prober().ProbePromptPrefix({.prefix_hashes = hashes,
                                                 .tokens = tokens,
                                                 .max_tokens = max_tokens,
                                                 .prepared_keys = prepared_keys,
                                                 .shared_prefix_tokens = request.SharedPrefixTokens()});
    const auto candidate_prefix_pages = static_cast<std::size_t>(std::max((request.PrefillSize() - 1) / grain, 0));
    if (!prepared_keys && hashes.size() >= candidate_prefix_pages) {
        cached_keys = probe.group_keys;
    }
    const std::int32_t local = std::max(probe.device.num_common_tokens, probe.host.num_common_tokens);
    if (max_tokens - local < limits.min_fetch_tokens) {
        request.peer_local_reason = "local_sufficient";
        return;
    }
    if (static_cast<std::uint32_t>(next_peer_lease_) == std::numeric_limits<std::uint32_t>::max()) {
        request.peer_local_reason = "local_blocked";
        return;
    }
    PeerLeaseId lease{.reader = limits.name, .id = ++next_peer_lease_};
    peer_lookups_.push_back(PeerLookupRequest{.request_id = request.Id(),
                                              .deadline_us = PeerDeadline(peer_now_us_, limits.lookup_timeout_us),
                                              .lease = lease,
                                              .holder = holder,
                                              .prefix_hashes = {hashes.begin(), hashes.end()},
                                              .tokens = {tokens.begin(), tokens.end()},
                                              .max_tokens = max_tokens,
                                              .local_tokens = local});
    spdlog::debug("[Peer] rid={} lookup {} to {} local_tokens={} bound_tokens={}", request.Id(), lease.id, holder,
                  local, max_tokens);
    const bool grant_host = async_host_peer_;
    request.Apply(fsm::StartPeerLookupEvent{lease, PeerDeadline(peer_now_us_, limits.lookup_timeout_us)});
    if (grant_host) {
        const auto shared = request.SharedPrefixTokens();
        auto grant = std::make_shared<fsm::PeerHostGrant>();
        grant->lookup = peer_lookups_.back();
        grant->shared_prefix.assign(shared.begin(), shared.end());
        request.GetIf<fsm::PeerLooking>()->host_grant = grant;
        peer_host_grants_.emplace(lease, grant);
    }
}

}  // namespace tokenspeed
