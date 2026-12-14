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
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <openssl/sha.h>

#include "cache/core/content_hash.h"
#include "cache/core/hex_codec.h"
#include "core/profile_span.h"
#include "utils.h"

namespace tokenspeed {

// Absorb a uint32_t into the hash as 4 little-endian bytes. Encodes the
// length and count prefixes that frame the stream.
inline void Sha256UpdateU32LE(SHA256_CTX& ctx, uint32_t v) {
    uint8_t buf[4] = {
        static_cast<uint8_t>(v),
        static_cast<uint8_t>(v >> 8),
        static_cast<uint8_t>(v >> 16),
        static_cast<uint8_t>(v >> 24),
    };
    SHA256_Update(&ctx, buf, 4);
}

static_assert(std::tuple_size_v<ContentHash::Digest> == SHA256_DIGEST_LENGTH,
              "a prefix page's identity is its SHA-256 digest");
// Every supported platform is little-endian, so the token IDs' in-memory
// bytes are the stream's (HashPrefixPageDigest).
static_assert(std::endian::native == std::endian::little, "prefix hashing assumes a little-endian host");

// Encode a SHA-256 digest as a 64-char lowercase hex string.
inline std::string DigestToHex(const ContentHash::Digest& digest) {
    std::string out(2 * digest.size(), '0');
    WriteLowercaseHex(digest, out.data());
    return out;
}

// extra_keys: per-page list of distinguishing keys (e.g. LoRA name, cache salt);
// the caller encodes each value, this function owns only the framing.
//
// The whole input is prefix-framed -- [prior_len][prior][token_count][tokens]
// [extra_count][extra...] -- so every section is self-delimiting and no two
// distinct (prior, tokens, extra_keys) triples can hash the same byte stream:
// prior_len separates page 0 from a chained page, token_count keeps tokens from
// bleeding into extra_keys, and per-key length prefixes prevent re-splitting.
// Feed order is prior_hash -> tokens -> extra_keys. Token IDs are their
// little-endian 32-bit bytes, which on a little-endian host are the token
// array itself: a page's tokens go in as one SHA update.
inline ContentHash::Digest HashPrefixPageDigest(std::span<const std::int32_t> tokens,
                                                std::span<const uint8_t> prior_bytes,
                                                std::span<const std::string> extra_keys) {
    SHA256_CTX ctx;
    SHA256_Init(&ctx);

    if (prior_bytes.size() == sizeof(ContentHash::Digest)) {
        std::array<uint8_t, 4 + sizeof(ContentHash::Digest) + 4> header;
        const auto prior_len = static_cast<uint32_t>(prior_bytes.size());
        const auto token_count = static_cast<uint32_t>(tokens.size());
        std::memcpy(header.data(), &prior_len, sizeof(prior_len));
        std::memcpy(header.data() + 4, prior_bytes.data(), sizeof(ContentHash::Digest));
        std::memcpy(header.data() + 4 + sizeof(ContentHash::Digest), &token_count, sizeof(token_count));
        SHA256_Update(&ctx, header.data(), header.size());
    } else if (prior_bytes.empty()) {
        std::array<uint8_t, 8> header;
        const uint32_t prior_len = 0;
        const auto token_count = static_cast<uint32_t>(tokens.size());
        std::memcpy(header.data(), &prior_len, sizeof(prior_len));
        std::memcpy(header.data() + 4, &token_count, sizeof(token_count));
        SHA256_Update(&ctx, header.data(), header.size());
    } else {
        Sha256UpdateU32LE(ctx, static_cast<uint32_t>(prior_bytes.size()));
        SHA256_Update(&ctx, prior_bytes.data(), prior_bytes.size());
        Sha256UpdateU32LE(ctx, static_cast<uint32_t>(tokens.size()));
    }
    if (!tokens.empty()) {
        SHA256_Update(&ctx, tokens.data(), tokens.size_bytes());
    }

    // extra_keys is the terminal block, so an empty list can be skipped without
    // ambiguity (a non-empty list always writes a count >= 1 first).
    if (!extra_keys.empty()) {
        Sha256UpdateU32LE(ctx, static_cast<uint32_t>(extra_keys.size()));
        for (const std::string& key : extra_keys) {
            Sha256UpdateU32LE(ctx, static_cast<uint32_t>(key.size()));
            SHA256_Update(&ctx, key.data(), key.size());
        }
    }

    ContentHash::Digest digest;
    SHA256_Final(digest.data(), &ctx);
    return digest;
}

// A page's hash under a prior held as an identity, returned as one. A
// canonical prior chains its 32 bytes directly; an opaque one chains the
// bytes HexToBytes reads from its text, as the text chains below do.
inline ContentHash HashPrefixPage(std::span<const std::int32_t> tokens, const ContentHash& prior) {
    if (const ContentHash::Digest* digest = prior.digest()) {
        return ContentHash{HashPrefixPageDigest(tokens, *digest, {})};
    }
    return ContentHash{HashPrefixPageDigest(tokens, HexToBytes(prior.ToString()), {})};
}

// Appends the hashes of prefix_pages to hashes, chained on the raw seed
// bytes. Later pages chain the raw digest; an empty seed remains distinct
// from a 32-byte all-zero digest.
inline void AppendPrefixHashChain(std::vector<std::string>& hashes,
                                  std::span<const std::span<const std::int32_t>> prefix_pages,
                                  std::span<const uint8_t> seed,
                                  std::span<const std::span<const std::string>> extra_keys_per_page) {
    // Grow as a range insert would: a chain may also be extended a few pages
    // at a time.
    const std::size_t size = hashes.size() + prefix_pages.size();
    if (size > hashes.capacity()) hashes.reserve(std::max(size, 2 * hashes.size()));
    std::span<const uint8_t> current_prior = seed;
    ContentHash::Digest digest;
    for (std::size_t i = 0; i < prefix_pages.size(); ++i) {
        std::span<const std::string> extra =
            (i < extra_keys_per_page.size()) ? extra_keys_per_page[i] : std::span<const std::string>{};
        digest = HashPrefixPageDigest(prefix_pages[i], current_prior, extra);
        hashes.emplace_back(2 * digest.size(), '0');
        WriteLowercaseHex(digest, hashes.back().data());
        current_prior = digest;
    }
}

inline std::vector<std::string> ComputePrefixHashes(
    std::span<const std::span<const std::int32_t>> prefix_pages, std::string_view prior,
    std::span<const std::span<const std::string>> extra_keys_per_page = {}) {
    ProfileSpan profile_span{"ComputePrefixHashes"};
    std::vector<std::string> hashes;
    if (prefix_pages.empty()) return hashes;
    // Decode the caller's seed once, without a heap allocation for empty or canonical hex priors.
    if (prior.empty()) {
        AppendPrefixHashChain(hashes, prefix_pages, {}, extra_keys_per_page);
    } else if (ContentHash::Digest seed; ReadLowercaseHex(prior, seed)) {
        AppendPrefixHashChain(hashes, prefix_pages, seed, extra_keys_per_page);
    } else {
        const auto fallback_seed = HexToBytes(prior);
        AppendPrefixHashChain(hashes, prefix_pages, fallback_seed, extra_keys_per_page);
    }
    return hashes;
}

// Extends hashes, the chain of a token sequence's leading pages, in place by
// next_pages, the pages that follow them. A throw leaves a valid, shorter
// chain (basic guarantee). Profiled as the same hashing phase as
// ComputePrefixHashes, also when there is no page to hash.
inline void ExtendPrefixHashes(std::vector<std::string>& hashes,
                               std::span<const std::span<const std::int32_t>> next_pages) {
    ProfileSpan profile_span{"ComputePrefixHashes"};
    if (next_pages.empty()) return;
    // Decoded before hashes grows: the seed is its own last element.
    if (hashes.empty()) {
        AppendPrefixHashChain(hashes, next_pages, {}, {});
    } else if (ContentHash::Digest seed; ReadLowercaseHex(hashes.back(), seed)) {
        AppendPrefixHashChain(hashes, next_pages, seed, {});
    } else {
        const auto fallback_seed = HexToBytes(hashes.back());
        AppendPrefixHashChain(hashes, next_pages, fallback_seed, {});
    }
}

}  // namespace tokenspeed
