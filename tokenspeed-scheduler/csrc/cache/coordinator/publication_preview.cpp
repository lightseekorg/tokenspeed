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

#include "cache/coordinator/publication_preview.h"

#include <unordered_set>

#include "cache/coordinator/recovery_route.h"

namespace tokenspeed {
PublicationPreview::PublicationPreview(const CacheStore& store, std::span<const GroupDemand> demands,
                                       const CheckpointPublication& publication) {
    const std::vector<ContentHash> hashes(publication.prefix_hashes.begin(), publication.prefix_hashes.end());
    std::unordered_set<CacheKey, CacheKeyHash> produced;
    const auto add = [&](const CacheKey& key, const CacheBlockRef& block) {
        if (!block) return;  // A sliding window can already contain holes.
        produced.insert(key);
        publications_.push_back({key, CacheTier::kDevice, true});
        protected_.emplace_back(CacheTier::kDevice, block->Location());
        // Publication deduplicates onto this canonical copy during commit.
        if (auto canonical = store.LocationOf(store.DevicePool(), key.group_id, key))
            protected_.emplace_back(CacheTier::kDevice, *canonical);
    };
    for (std::size_t g = 0; g < demands.size(); ++g) {
        for (const auto& range : store.CompletedBlockRanges(g, publication)) {
            const auto blocks = demands[g].table->Blocks();
            for (std::size_t i = 0; i < range.keys.size(); ++i) {
                const auto slot = static_cast<std::size_t>(range.first_cache_block) + i;
                if (slot < blocks.size()) add(range.keys[i], blocks[slot]);
            }
        }
        if (store.GroupIsState(g) && publication.state_checkpoint_pages > 0 &&
            g < publication.state_checkpoint_blocks.size()) {
            add(CacheKey{.group_id = static_cast<std::uint32_t>(g),
                         .content_hash = hashes[publication.state_checkpoint_pages - 1]},
                publication.state_checkpoint_blocks[g]);
        }
    }
    const auto contains = [&](const CacheKey& key, CacheTier tier) {
        if (tier == CacheTier::kDevice && produced.contains(key)) return true;
        const auto* pool = tier == CacheTier::kDevice ? &store.DevicePool() : store.HostPool();
        return pool && store.Groups()[key.group_id].Index().Contains(*pool, key);
    };
    const auto add_point = [&](const ContentHash& hash, std::int32_t tokens) {
        const auto full_pages = tokens / store.PrefixGranularity();
        const auto key_at = [&](std::size_t group, std::int32_t block) {
            if (store.GroupIsState(group))
                return CacheKey{.group_id = static_cast<std::uint32_t>(group), .content_hash = hash};
            const auto per_page = store.BlocksPerBoundary(static_cast<std::int32_t>(group));
            const auto page = block / per_page;
            return CacheKey{.group_id = static_cast<std::uint32_t>(group),
                            .content_hash = page < full_pages ? hashes[page] : hash,
                            .page_offset = block % per_page};
        };
        const auto route =
            ResolveRecoveryRanges(store, tokens, store.HostPool() != nullptr, true,
                                  [&](std::size_t group, std::int32_t first, std::int32_t end, CacheTier tier) {
                                      while (first < end && contains(key_at(group, first), tier)) ++first;
                                      return first;
                                  });
        if (!route) return;  // Incomplete output never becomes a usable fallback.
        points_.push_back(hash);
        for (const auto& range : route->dependencies) {
            const auto& pool =
                range.tier == CacheTier::kDevice ? store.DevicePool() : store.TierPool<CacheTier::kHost>();
            for (auto b = range.first; b < range.past_end; ++b) {
                const auto key = key_at(range.group, b);
                if (auto location = store.LocationOf(pool, range.group, key))
                    protected_.emplace_back(range.tier, *location);
            }
        }
    };
    if (publication.state_checkpoint_pages > 0)
        add_point(hashes[publication.state_checkpoint_pages - 1],
                  CheckedInt32(std::int64_t{publication.state_checkpoint_pages} * store.PrefixGranularity()));
    if (publication.publish_state && (!hashes.empty() || publication.tail))
        add_point(publication.tail ? publication.tail->hash : hashes.back(), CheckedInt32(publication.tokens.size()));
}

}  // namespace tokenspeed
