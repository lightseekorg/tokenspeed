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

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include "cache/core/cache_types.h"

namespace tokenspeed {

// Saturating `now_us + lifetime_us` without signed-overflow UB, including when
// `now_us` is negative.
inline std::int64_t PeerDeadline(std::int64_t now_us, std::int64_t lifetime_us) noexcept {
    std::int64_t deadline_us{};
    if (__builtin_add_overflow(now_us, lifetime_us, &deadline_us)) {
        return lifetime_us > 0 ? std::numeric_limits<std::int64_t>::max() : std::numeric_limits<std::int64_t>::min();
    }
    return deadline_us;
}

// Shared by the Rust offer protocol and the scheduler's bounded wait for
// a Device pin. A control deadline never authorizes releasing a ticket.
inline std::int64_t PeerControlDeadline(std::int64_t now_us) noexcept {
    return PeerDeadline(now_us, 2'000'000);
}

// Canonicalize DP0's non-canonical "<host>:<port>/0", "/00", "/+0", etc.
// aliases to "<host>:<port>", matching Rust `u32::parse() == Ok(0)`.
inline std::string_view CanonicalPeerEndpoint(std::string_view endpoint) {
    const std::size_t slash = endpoint.find('/');
    if (slash == 0 || slash == std::string_view::npos) {
        return endpoint;
    }
    std::string_view rank = endpoint.substr(slash + 1);
    if (rank.starts_with('+')) {
        rank.remove_prefix(1);
    }
    if (!rank.empty() && std::ranges::all_of(rank, [](char c) { return c == '0'; })) {
        return endpoint.substr(0, slash);
    }
    return endpoint;
}

// Sharing cached prefixes between engine replicas
// (docs/rfcs/0004-peer-prefix-sharing.md). A reader asks a holder for a
// prefix (lookup), pins what the holder still has (pin), reads it into its
// reserved Host blocks and lets the pin go (release). The holder's scheduler owns
// every pin as lease state; the reader's scheduler owns the landing.

// Readers receive into Host. A decode-only exporter without a Host pool
// may select kDevice to serve its resident history.
enum class PeerLandingTier { kDevice, kHost };

// Validate() rejects zero for required limits, timeouts and incarnation.
struct PeerConfig {
    // The name other replicas address this one by, as the router's holder
    // hint carries it. A lease names its reader by it.
    std::string name;
    // This process's incarnation, which a restart changes: a reader's lease
    // ids count from it, so no lease of a restarted reader meets a holder's
    // lease of the reader it replaced. Nonzero and 32-bit: the ids count up
    // from incarnation << 32.
    std::uint64_t incarnation{0};
    // Maximum number of simultaneously pinned offers on this member.
    std::int32_t max_leases{0};
    // Reader: how long a request waits for a lookup's answer.
    std::int64_t lookup_timeout_us{0};
    // Reader: the smallest extension of the local hit worth a fetch.
    std::int32_t min_fetch_tokens{0};
    // Reader: where landings go.
    PeerLandingTier landing_tier{PeerLandingTier::kDevice};
    // Reader, Host landings: the bytes landings hold per rank, and how
    // long a landed prefix is held for its request's admission. Zero with
    // a Device-only exporter.
    std::int64_t max_host_landing_bytes{0};
    std::int64_t host_ready_timeout_us{0};
    bool versioned_shards{false};
    std::vector<std::int64_t> host_block_bytes;
    std::int32_t host_rank_count{0};
    void Validate() const;
};

// A lease is named by its reader and the reader's own counter.
struct PeerLeaseId {
    std::string reader;
    std::uint64_t id{0};

    bool operator==(const PeerLeaseId&) const = default;
};

struct PeerLeaseIdHash {
    std::size_t operator()(const PeerLeaseId& lease) const noexcept {
        return std::hash<std::string>{}(lease.reader) ^ (std::hash<std::uint64_t>{}(lease.id) * 0x9E3779B97F4A7C15ULL);
    }
};

// One block of a prefix: on the holder, a cached block a pin holds (its tier
// and block id there); on the reader, a reserved destination block (tier kHost).
// `slot` is the block's position in the group's request table, so a holder's
// page and a reader's destination of the same group and slot pair up. A
// State group's checkpoint fills the reader's live slot, 1.
struct PeerPage {
    std::uint32_t group_id{0};
    std::int32_t slot{0};
    CacheTier tier{CacheTier::kDevice};
    std::int32_t block_id{0};
    std::uint64_t slot_gen{0};  // Disk allocation identity.

    bool operator==(const PeerPage&) const = default;
};

// Reader -> holder: a waiting prompt's question, sent once.
struct PeerLookupRequest {
    std::string request_id;
    std::int64_t deadline_us{0};
    PeerLeaseId lease;
    // The holder's name (PeerConfig::name there).
    std::string holder;
    // The chain hashes of the prompt's full pages below max_tokens, and its
    // tokens up to max_tokens, from which the holder hashes tails.
    std::vector<std::string> prefix_hashes;
    std::vector<std::int32_t> tokens;
    std::int32_t max_tokens{0};

    std::int32_t local_tokens{0};

    bool operator==(const PeerLookupRequest&) const = default;
};

// A read-only lookup result. Only an exact PIN acquires the listed pages.
struct PeerAnswer {
    PeerLeaseId lease;
    std::int32_t num_tokens{0};
    std::vector<PeerPage> pages;

    bool operator==(const PeerAnswer&) const = default;
};

// Reader: a Host reservation made before Device admission. Tokens [begin_tokens, end_tokens)
// come from the holder into `destinations`; the runtime pins, reads and
// releases, then reports the boundary it confirmed (PeerFetchDone).
struct PeerFetchOperation {
    std::string request_id;
    PeerLeaseId lease;
    std::string holder;
    std::int32_t begin_tokens{0};
    std::int32_t end_tokens{0};
    std::vector<PeerPage> destinations;
    std::vector<std::uint8_t> checkpoint;
    std::vector<std::string> prefix_hashes;
    std::vector<std::int32_t> tokens;

    bool operator==(const PeerFetchOperation&) const = default;
};

namespace cache {

// The replica's agreed clock advances reader waits, Host ready holds and
// the holder's bounded wait for Device capacity. It never expires a pin.
struct PeerTick {
    std::int64_t now_us{0};
};

// A holder probes the prompt and revalidates the offered checkpoint at PIN.
struct PeerLookup {
    PeerLeaseId lease;
    std::vector<std::string> prefix_hashes;
    std::vector<std::int32_t> tokens;
    std::int32_t max_tokens{0};
};

// Reader: a lookup's answer, and a landing's outcome: the end of the prefix
// every member read in full under a pin the holder confirmed held, or the
// landing's begin when nothing is usable.
struct PeerLookupAnswered {
    PeerLeaseId lease;
    std::int32_t num_tokens{0};
    std::vector<std::uint8_t> checkpoint;
};
struct PeerFetchDone {
    std::string request_id;
    std::int32_t num_tokens{0};
    PeerLeaseId lease;
    bool frozen{false};
};
struct PeerTargetRetired {
    PeerLeaseId lease;
};

}  // namespace cache

}  // namespace tokenspeed
