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

#include "cache/tier/peer_exports.h"

#include <algorithm>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>

#include <spdlog/spdlog.h>

namespace tokenspeed {
namespace {

PromptPrefix Prompt(std::span<const std::string> prefix_hashes, std::span<const std::int32_t> tokens,
                    std::int32_t max_tokens) {
    return PromptPrefix{.prefix_hashes = prefix_hashes, .tokens = tokens, .max_tokens = max_tokens};
}

// A lookup comes off the wire: one whose prompt does not cover its bound is
// answered with a miss rather than trusted.
bool WellFormed(const cache::PeerLookup& lookup, std::int32_t prefix_granularity) {
    return lookup.max_tokens > 0 && static_cast<std::size_t>(lookup.max_tokens) <= lookup.tokens.size() &&
           lookup.prefix_hashes.size() == static_cast<std::size_t>(lookup.max_tokens / prefix_granularity);
}

}  // namespace

void PeerConfig::Validate() const {
    if (name.empty() || max_leases <= 0 || lookup_timeout_us <= 0 || min_fetch_tokens <= 0) {
        throw std::invalid_argument(
            "peer sharing needs a name and positive max_leases, lookup_timeout_us and min_fetch_tokens");
    }
    const bool host = landing_tier == PeerLandingTier::kHost;
    if (host != (max_host_landing_bytes > 0) || host != (host_ready_timeout_us > 0) || max_host_landing_bytes < 0 ||
        host_ready_timeout_us < 0) {
        throw std::invalid_argument(
            "peer Host landings need a positive Host byte budget and a ready timeout, and Device landings neither");
    }
    // Lease ids count up from incarnation << 32: a wider incarnation would lose
    // the bits that tell two runs of the reader apart.
    if (incarnation == 0 || incarnation > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("a peer incarnation is a nonzero 32-bit value");
    }
}

namespace {

// What a holder lists for `prompt`: its Device and Host hit, or, when
// `include_disk` is set and its Disk tier extends that, the Disk-extended
// listing, whose Disk pages the holder pushes (docs/rfcs/0006-disk-tier.md).
PrefixProber::PrefixListing ListPeerPrefix(const CacheCoordinator& coordinator, const PromptPrefix& prompt,
                                           bool include_disk) {
    PrefixProber::PrefixListing listing =
        coordinator.Prober().ListPrefix(coordinator.Prober().ProbePromptPrefix(prompt));
    if (include_disk && coordinator.Disk().HasPool()) {
        PrefixProber::PrefixListing with_disk =
            coordinator.Storage().ListWithDisk(prompt, coordinator.Disk().PrefixHits(prompt));
        if (with_disk.num_tokens > listing.num_tokens) return with_disk;
    }
    return listing;
}

// The listing's blocks, held and refreshed (CacheCoordinator::ExportPrefix).
CacheCoordinator::PrefixExport ExportPeerPrefix(CacheCoordinator& coordinator, const PromptPrefix& prompt) {
    if (coordinator.Disk().HasPool()) {
        const PrefixProber::PrefixListing listing = ListPeerPrefix(coordinator, prompt, /*include_disk=*/true);
        if (std::ranges::any_of(listing.pages,
                                [](const PrefixProber::ListedPage& page) { return page.tier == CacheTier::kDisk; })) {
            return coordinator.ExportListing(listing);
        }
    }
    return coordinator.ExportPrefix(coordinator.Prober().ProbePromptPrefix(prompt));
}

std::vector<PeerPage> Pages(const PrefixProber::PrefixListing& listing) {
    std::vector<PeerPage> pages;
    pages.reserve(listing.pages.size());
    for (const PrefixProber::ListedPage& page : listing.pages) {
        pages.push_back(PeerPage{.group_id = page.key.group_id,
                                 .slot = page.slot,
                                 .tier = page.tier,
                                 .block_id = page.block_id,
                                 .slot_gen = page.slot_gen});
    }
    return pages;
}

}  // namespace

PeerAnswer PeerExports::AnswerLookup(const CacheCoordinator& coordinator, const cache::PeerLookup& lookup,
                                     bool include_disk) {
    PeerAnswer answer{.lease = lookup.lease};
    if (!WellFormed(lookup, coordinator.PrefixGranularity())) {
        spdlog::warn("[Peer] lookup {}#{} does not cover its bound; answered as a miss", lookup.lease.reader,
                     lookup.lease.id);
        return answer;
    }
    const PrefixProber::PrefixListing listing =
        ListPeerPrefix(coordinator, Prompt(lookup.prefix_hashes, lookup.tokens, lookup.max_tokens), include_disk);
    answer.num_tokens = listing.num_tokens;
    answer.pages = Pages(listing);
    return answer;
}

bool PeerExports::Pin(CacheCoordinator& coordinator, const cache::PeerLookup& checkpoint, const PeerAnswer& answer) {
    if (answer.pages.empty() || !WellFormed(checkpoint, coordinator.PrefixGranularity()) ||
        checkpoint.lease != answer.lease || checkpoint.max_tokens != answer.num_tokens ||
        checkpoint.tokens.size() != static_cast<std::size_t>(answer.num_tokens) ||
        tickets_.size() >= static_cast<std::size_t>(max_leases_) || tickets_.contains(answer.lease)) {
        return false;
    }

    // Reacquire the entire checkpoint before committing a ticket. A stale
    // mapping (including a recycled Disk slot) releases all temporary refs.
    auto exported =
        ExportPeerPrefix(coordinator, Prompt(checkpoint.prefix_hashes, checkpoint.tokens, answer.num_tokens));
    const auto page = [&](const CacheCoordinator::ExportedBlock& block) {
        return PeerPage{
            .group_id = block.key.group_id,
            .slot = block.slot,
            .tier = block.tier,
            .block_id =
                coordinator.Allocator(static_cast<std::int32_t>(block.key.group_id)).ResolveCacheBlockId(*block.block),
            .slot_gen = block.tier == CacheTier::kDisk ? block.block->Generation() : 0,
        };
    };
    if (exported.num_tokens != answer.num_tokens || !std::ranges::equal(exported.blocks, answer.pages, {}, page)) {
        return false;
    }
    Ticket ticket;
    ticket.blocks.reserve(exported.blocks.size());
    for (auto& block : exported.blocks) {
        ticket.holds_device |= block.tier == CacheTier::kDevice;
        ticket.blocks.push_back(std::move(block.block));
    }
    tickets_.emplace(answer.lease, std::move(ticket));
    return true;
}

std::size_t PeerExports::NumPinnedBlocks() const {
    std::size_t pinned = 0;
    for (const auto& [id, ticket] : tickets_) pinned += ticket.blocks.size();
    return pinned;
}

bool PeerExports::HasDevicePins() const {
    return std::ranges::any_of(tickets_, [](const auto& entry) { return entry.second.holds_device; });
}

}  // namespace tokenspeed
