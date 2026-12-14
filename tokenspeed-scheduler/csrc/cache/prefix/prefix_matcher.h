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
#include <cstdint>
#include <span>
#include <unordered_set>

#include "cache/core/block_pool.h"
#include "cache/core/cache_types.h"
#include "cache/prefix/prefix_index.h"
#include "utils.h"

namespace tokenspeed {

inline bool PrefixKeyIsHit(const PrefixCacheIndex& index, const BlockPool& pool, const CacheKey& key,
                           const std::unordered_set<CacheKey, CacheKeyHash>* extra_hits) {
    return index.Contains(pool, key) || (extra_hits != nullptr && extra_hits->contains(key));
}

// Per-attention-kind prefix-match policy. A matcher only reads the group's
// PrefixCacheIndex; it never touches allocation or physical placement.
class PrefixMatcher {
public:
    virtual ~PrefixMatcher() = default;

    // True when every match is a hole-free run from the prefix start, so a
    // shorter boundary always remains valid.
    virtual bool IsPrefixClosed() const = 0;
    // Cached blocks a resumable boundary needs behind it, in group blocks.
    virtual std::int32_t BoundaryLookbackBlocks() const = 0;
    // Probes keys[begin_block, end_block) against the index, capped at keys.size().
    // Both bounds are absolute block indices; end_block is exclusive.
    // probe.hits[i] marks keys[begin_block + i]; holes are 0.
    // extra_hits is the L3 storage index (keys known to exist below Host).
    // Pass nullptr when L3 is unset; omitting it would silently skip L3 hits.
    // The page walk of the probe's aligned phase; a matcher the coordinator
    // judges per candidate boundary alone has no walk.
    virtual GroupPrefixProbe Probe(const PrefixCacheIndex& index, const BlockPool& pool, std::span<const CacheKey> keys,
                                   std::int32_t begin_block, std::int32_t end_block,
                                   const std::unordered_set<CacheKey, CacheKeyHash>* extra_hits) const = 0;
};

// Full attention: a hit is a contiguous run with no holes, so both the device
// and the host lookup walk left-to-right until the first miss.
class FullAttnMatcher : public PrefixMatcher {
public:
    bool IsPrefixClosed() const override { return true; }
    std::int32_t BoundaryLookbackBlocks() const override { return 0; }

    GroupPrefixProbe Probe(const PrefixCacheIndex& index, const BlockPool& pool, std::span<const CacheKey> keys,
                           std::int32_t begin_block, std::int32_t end_block,
                           const std::unordered_set<CacheKey, CacheKeyHash>* extra_hits) const override {
        const std::int32_t bounded_end_block =
            static_cast<std::int32_t>(std::min(keys.size(), static_cast<std::size_t>(std::max(end_block, 0))));
        GroupPrefixProbe probe;
        probe.location_pool = &pool;
        const PrefixCacheIndex::TierLookup tier = index.Lookup(pool);
        if (!tier && extra_hits == nullptr) {
            return probe;
        }
        for (std::int32_t j = begin_block; j < bounded_end_block; ++j) {
            const CacheKey& key = keys[static_cast<std::size_t>(j)];
            const auto location = tier.LocationOf(key);
            if (!location && (extra_hits == nullptr || !extra_hits->contains(key))) {
                break;
            }
            probe.hits.push_back(1);
            probe.locations.push_back(location.value_or(CacheBlockLocation{}));
        }
        return probe;
    }
};

// A State group holds whole recurrent states at the boundaries requests
// published them (prompt end, finish, retraction, a junction cut): one key per
// boundary, no lookback, no run. The coordinator tests each candidate
// boundary's key directly and never walks a State group's pages.
class StateMatcher : public PrefixMatcher {
public:
    bool IsPrefixClosed() const override { return false; }
    std::int32_t BoundaryLookbackBlocks() const override { return 0; }

    GroupPrefixProbe Probe(const PrefixCacheIndex& /*index*/, const BlockPool& /*pool*/,
                           std::span<const CacheKey> /*keys*/, std::int32_t /*begin_block*/, std::int32_t /*end_block*/,
                           const std::unordered_set<CacheKey, CacheKeyHash>* /*extra_hits*/) const override {
        FatalCheck(false, "a State group's boundaries are judged per candidate, never walked");
        return {};
    }
};

// Sliding window: non-closed -- shortening a match can cut its trailing run
// below the window, so match bound-first.
class SwaMatcher : public PrefixMatcher {
public:
    SwaMatcher(std::int32_t block_granularity, std::int32_t sliding_window, std::int32_t sink_tokens)
        : block_granularity_{block_granularity}, sliding_window_{sliding_window}, sink_blocks_{0} {
        _assert(block_granularity > 0, "block_granularity must be > 0");
        _assert(sliding_window > 0, "sliding_window must be > 0");
        _assert(sink_tokens >= 0, "sink_tokens must be non-negative");
        sink_blocks_ = sink_tokens / block_granularity + (sink_tokens % block_granularity != 0);
    }

    bool IsPrefixClosed() const override { return false; }
    std::int32_t BoundaryLookbackBlocks() const override { return blocksNeededToResume(); }

    // Right->left scan for a run backing a resumable boundary; slots left of it stay holes.
    GroupPrefixProbe Probe(const PrefixCacheIndex& index, const BlockPool& pool, std::span<const CacheKey> keys,
                           std::int32_t begin_block, std::int32_t end_block,
                           const std::unordered_set<CacheKey, CacheKeyHash>* extra_hits) const override {
        std::int32_t bounded_end_block =
            static_cast<std::int32_t>(std::min(keys.size(), static_cast<std::size_t>(std::max(end_block, 0))));
        GroupPrefixProbe probe;
        if (begin_block >= bounded_end_block) {
            return probe;
        }
        const PrefixCacheIndex::TierLookup tier = index.Lookup(pool);
        const auto is_hit = [&tier, keys, extra_hits](std::int32_t i) {
            const CacheKey& key = keys[static_cast<std::size_t>(i)];
            return tier.Contains(key) || (extra_hits != nullptr && extra_hits->contains(key));
        };
        // A missing head block rules out every boundary beyond that block.
        // Slots below begin_block are supplied by the preceding tier.
        for (std::int32_t i = begin_block; i < std::min(sink_blocks_, bounded_end_block); ++i) {
            if (!is_hit(i)) {
                bounded_end_block = i;
                break;
            }
        }
        const auto mark_sink = [sink_blocks = sink_blocks_, begin_block, &probe] {
            const auto end = std::min(sink_blocks, begin_block + static_cast<std::int32_t>(probe.hits.size()));
            for (std::int32_t i = begin_block; i < end; ++i) {
                probe.hits[static_cast<std::size_t>(i - begin_block)] = 1;
            }
        };
        // W == 1: no lookback, so every boundary is resumable with no cached block at all.
        if (blocksNeededToResume() == 0) {
            probe.hits.resize(static_cast<std::size_t>(bounded_end_block - begin_block));
            mark_sink();
            return probe;
        }
        const auto [boundary, hits_begin] = findResumableBoundary(is_hit, begin_block, bounded_end_block);
        if (boundary == begin_block) {
            return probe;
        }
        probe.hits.resize(static_cast<std::size_t>(boundary - begin_block));
        for (std::int32_t i = hits_begin; i < boundary; ++i) {
            probe.hits[static_cast<std::size_t>(i - begin_block)] = 1;
        }
        mark_sink();
        return probe;
    }

private:
    // Cached blocks a boundary needs behind it: they cover the window's last (window - 1) tokens.
    std::int32_t blocksNeededToResume() const { return CeilDiv(sliding_window_ - 1, block_granularity_); }

    struct ResumableBoundary {
        std::int32_t boundary;    // == begin_block when no boundary qualifies
        std::int32_t hits_begin;  // probe hits cover [hits_begin, boundary)
    };

    // Core scan shared by device and host lookup: the highest boundary backed by enough
    // consecutive probe hits -- blocksNeededToResume(), or fewer bottoming out at begin_block.
    template <typename Probe>
    ResumableBoundary findResumableBoundary(const Probe& probe, std::int32_t begin_block,
                                            std::int32_t end_block) const {
        const std::int32_t lookback_blocks = blocksNeededToResume();
        for (std::int32_t boundary = end_block; boundary > begin_block;) {
            std::int32_t hits_begin = boundary;
            while (hits_begin > begin_block && probe(hits_begin - 1)) {
                --hits_begin;
                if (boundary - hits_begin >= lookback_blocks) {
                    return {boundary, hits_begin};  // enough blocks behind the boundary
                }
            }
            if (hits_begin == begin_block && hits_begin < boundary) {
                return {boundary, hits_begin};  // fewer, but nothing below begin_block is needed
            }
            // The miss at hits_begin-1 cuts every boundary in (hits_begin-1, boundary] short -- retry below it.
            boundary = hits_begin - 1;
        }
        return {begin_block, begin_block};
    }

    std::int32_t block_granularity_;
    std::int32_t sliding_window_;
    std::int32_t sink_blocks_;
};

}  // namespace tokenspeed
