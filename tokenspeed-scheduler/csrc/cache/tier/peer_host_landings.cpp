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

#include "cache/tier/peer_host_landings.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

#include <spdlog/spdlog.h>

#include "cache/coordinator/cache_coordinator.h"
#include "utils.h"

namespace tokenspeed {

PeerHostLandings::PeerHostLandings(CacheCoordinator& coordinator, const PeerConfig& config)
    : coordinator_{coordinator}, config_{config} {
    FatalCheck(coordinator_.Store().HostPool() != nullptr, "peer Host landings need a Host pool");
    FatalCheck(config_.max_host_landing_bytes > 0, "peer Host landings need a positive byte budget");
}

std::uint64_t PeerHostLandings::nextId() {
    if (next_id_ == std::numeric_limits<std::uint64_t>::max()) {
        throw std::overflow_error("peer Host landing ids exhausted");
    }
    return next_id_++;
}

std::vector<const CacheBlockRef*> PeerHostLandings::HeldHostBlockRefs() const {
    std::vector<const CacheBlockRef*> refs;
    for (const auto& [id, landing] : landings_) {
        for (const auto& block : landing.host_blocks) {
            if (block) refs.push_back(&block);
        }
        for (const auto& block : landing.warm_host) refs.push_back(&block.ref);
    }
    return refs;
}

std::optional<PeerHostLandings::Started> PeerHostLandings::Start(const PromptPrefix& prompt,
                                                                 const std::string& request_id,
                                                                 const PeerLeaseId& lease, const std::string& holder,
                                                                 std::int32_t local_tokens, bool* retry) {
    FatalCheck(!by_request_.contains(request_id), "a request lands into Host once at a time");
    if (retry) *retry = false;
    // The holder answered the boundary whole, so every key it needs stands in
    // as a Host hit: the reservation then gives the keys the Host lacks above
    // the Device's hit blocks, under the same Host-suffix rule as admission.
    const StorageQuery boundary =
        coordinator_.Storage().SharedPrefixKeys(prompt, std::numeric_limits<std::size_t>::max());
    if (boundary.max_tokens != prompt.max_tokens) return std::nullopt;
    const std::vector<std::int64_t> zero(config_.host_rank_count, 0);
    HostLandingBudget budget{config_.max_host_landing_bytes, config_.host_block_bytes, zero, zero};
    // Two live landings can depend on the same warm Host entry, including a
    // published destination still held by its first reader. Count physical
    // blocks, not keys: in-flight writes to the same key are still distinct.
    const auto hold = [&](std::uint32_t group, const CacheBlockRef& ref) {
        if (!ref || !budget.pinned.insert(&*ref).second) return;
        const auto& cache_group = coordinator_.Store().Groups()[group];
        const auto bucket = cache_group.Allocator().BucketOf(ref->Location());
        for (std::size_t rank = bucket; rank < budget.held.size(); rank += cache_group.Spec().shard_count)
            budget.held[rank] += budget.block_bytes[group];
    };
    for (const auto& [id, landing] : landings_) {
        for (std::size_t i = 0; i < landing.host_blocks.size(); ++i)
            hold(landing.keys[i].group_id, landing.host_blocks[i]);
        for (const auto& block : landing.warm_host) hold(block.group, block.ref);
    }
    StorageReservation reservation = coordinator_.Storage().ReserveExactStoragePrefix(prompt, boundary.keys, budget);
    if (reservation.keys.empty()) {
        if (retry) *retry = budget.retry;
        return std::nullopt;
    }

    PeerFetchOperation fetch{.request_id = request_id,
                             .lease = lease,
                             .holder = holder,
                             .begin_tokens = local_tokens,
                             .end_tokens = prompt.max_tokens};
    fetch.destinations.reserve(reservation.keys.size());
    for (std::size_t i = 0; i < reservation.keys.size(); ++i) {
        const std::uint32_t group = reservation.keys[i].group_id;
        fetch.destinations.push_back(PeerPage{
            .group_id = group,
            // A State checkpoint fills the reader's live slot, as the holder
            // lists it.
            .slot = coordinator_.GroupIsState(group) ? kPeerStateSlot : reservation.logical_blocks[i],
            .tier = CacheTier::kHost,
            .block_id =
                coordinator_.Allocator(static_cast<std::int32_t>(group)).ResolveCacheBlockId(*reservation.blocks[i]),
        });
    }
    const std::size_t full_pages =
        static_cast<std::size_t>(reservation.num_tokens / coordinator_.Store().PrefixGranularity());
    const auto landed_hashes = prompt.prefix_hashes.first(std::min(full_pages, prompt.prefix_hashes.size()));
    const std::uint64_t id = nextId();
    landings_.emplace(id,
                      Landing{.request_id = request_id,
                              .begin_tokens = local_tokens,
                              .end_tokens = prompt.max_tokens,
                              .keys = std::move(reservation.keys),
                              .host_blocks = std::move(reservation.blocks),
                              .warm_host = std::move(reservation.warm_host),
                              .prefix_hashes = std::vector<std::string>(landed_hashes.begin(), landed_hashes.end()),
                              .tail_prior = std::move(reservation.tail_prior),
                              .tail = std::move(reservation.tail),
                              .recovery_metadata = coordinator_.TrackRecoveryMetadata(prompt, reservation.num_tokens)});
    by_request_.emplace(request_id, id);
    return Started{.lease = StorageLease{*this, id}, .fetch = std::move(fetch)};
}

bool PeerHostLandings::HasProgressPending() const {
    return std::ranges::any_of(landings_, [](const auto& entry) { return !entry.second.completed; });
}

std::int32_t PeerHostLandings::PublishedPrefixTokens(const StorageLease& lease) const {
    if (!lease.IssuedBy(*this)) return 0;
    const Landing& landing = landings_.at(lease.OperationId());
    // Start requires destinations. A failed Finish discards them.
    return landing.completed && !landing.host_blocks.empty() ? landing.end_tokens : 0;
}

std::optional<std::int32_t> PeerHostLandings::Finish(const std::string& request_id, std::int32_t num_tokens,
                                                     Finished* detail) {
    const auto by = by_request_.find(request_id);
    if (by == by_request_.end()) return std::nullopt;
    const auto it = landings_.find(by->second);
    by_request_.erase(by);
    FatalCheck(it != landings_.end() && !it->second.completed, "a peer Host landing finishes once");
    Landing& landing = it->second;
    landing.completed = true;
    const bool landed = num_tokens == landing.end_tokens;
    const std::int32_t landed_tokens = landed ? landing.end_tokens - landing.begin_tokens : 0;
    if (detail != nullptr) {
        *detail = Finished{.begin_tokens = landing.begin_tokens,
                           .end_tokens = landing.end_tokens,
                           .has_tail = landing.tail.has_value(),
                           .detached = landing.detached};
    }
    if (landed) {
        if (!landing.detached) {
            BoundaryTree::Hold publication;
            if (!landing.prefix_hashes.empty() || landing.tail) {
                publication = coordinator_.Store().Boundaries().LinkPublication(
                    CompletedPages{.prefix_hashes = landing.prefix_hashes, .tail = landing.tail});
            }
            if (coordinator_.Store().UsesSlru() && coordinator_.Store().HasPrefixClosedGroups()) {
                std::vector<std::size_t> order(landing.keys.size());
                std::iota(order.begin(), order.end(), std::size_t{0});
                const BoundaryTree& boundaries = coordinator_.Store().Boundaries();
                std::ranges::stable_sort(order, [&](std::size_t a, std::size_t b) {
                    const BoundaryTree::Node* na = boundaries.Find(landing.keys[a].content_hash);
                    const BoundaryTree::Node* nb = boundaries.Find(landing.keys[b].content_hash);
                    const std::int32_t ta =
                        na != nullptr ? na->boundary_tokens : std::numeric_limits<std::int32_t>::max();
                    const std::int32_t tb =
                        nb != nullptr ? nb->boundary_tokens : std::numeric_limits<std::int32_t>::max();
                    if (ta != tb) {
                        return ta < tb;
                    }
                    const bool ca = coordinator_.Store().Groups()[landing.keys[a].group_id].Matcher().IsPrefixClosed();
                    const bool cb = coordinator_.Store().Groups()[landing.keys[b].group_id].Matcher().IsPrefixClosed();
                    return ca && !cb;
                });
                CacheStore::PublishBatchContext batch;
                for (const std::size_t i : order) {
                    if (!coordinator_.Host().CacheHostBlock(landing.host_blocks[i], landing.keys[i],
                                                            /*inherited_metadata=*/std::nullopt, &batch)) {
                        landing.host_blocks[i].reset();
                    }
                }
            } else {
                for (std::size_t i = 0; i < landing.keys.size(); ++i) {
                    coordinator_.Host().CacheHostBlock(landing.host_blocks[i], landing.keys[i],
                                                       /*inherited_metadata=*/std::nullopt);
                }
            }
            if (landing.tail) coordinator_.Host().CacheHostTail(landing.tail_prior, *landing.tail);
        }
    } else {
        spdlog::debug("[Peer] rid={} Host landing confirmed {} of {} tokens; its blocks go back", request_id,
                      num_tokens, landing.end_tokens);
        landing.warm_host.clear();
        landing.host_blocks.clear();
    }
    // A request still holds the published entries until its admission takes
    // them (the Ready hold); one that let go is done with them.
    if (landing.detached) landings_.erase(it);
    return landed_tokens;
}

void PeerHostLandings::detach(std::uint64_t id) noexcept {
    const auto it = landings_.find(id);
    FatalCheck(it != landings_.end() && !it->second.detached, "a peer Host landing lease names an attached landing");
    it->second.detached = true;
    // A cancelled read can still be writing its destinations. The warm
    // entries are not written and need no retirement fence.
    it->second.warm_host.clear();
    if (it->second.completed) landings_.erase(it);
}

}  // namespace tokenspeed
