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
#include <optional>
#include <span>
#include <vector>

#include "cache/coordinator/cache_store.h"

namespace tokenspeed {
struct RecoveryDependency {
    CacheKey key;
    CacheTier tier;
};
struct RecoveryRoute {
    bool device_only;
    std::vector<RecoveryDependency> dependencies;
};
struct RecoveryRange {
    std::size_t group;
    std::int32_t first;
    std::int32_t past_end;
    CacheTier tier;
};
struct RecoveryRanges {
    std::int32_t first_host_page_tokens;
    bool device_only;
    std::vector<RecoveryRange> dependencies;
};

// Consecutive blocks with the same preferred source form a single range.
// The index answers these three interval queries from subtree counts.
enum class RecoveryScan { kDevice, kWithoutDevice, kHost };

template <typename FirstMissing>
std::optional<RecoveryRanges> ResolveRecoveryRanges(const CacheStore& store, std::int32_t tokens, bool allow_host,
                                                    bool include_state, const FirstMissing& first_missing) {
    const auto page = store.PrefixGranularity();
    const auto full = tokens - tokens % page;
    RecoveryRanges result{full, true, {}};
    for (auto group : store.MatchOrder()) {
        const auto state = store.GroupIsState(group);
        if (state && !include_state) continue;
        const auto grain = state ? page : store.Geometry()[group].BlockGranularity();
        const auto window = state ? CacheStore::BlockRange{0, 1}
                            : store.Groups()[group].Matcher().IsPrefixClosed()
                                ? CacheStore::BlockRange{0, tokens / grain + (tokens % grain != 0)}
                                : store.SlidingWindowBlocks(static_cast<std::int32_t>(group), tokens);
        const auto sink =
            state ? CacheStore::BlockRange{0, 0} : store.SinkBlocksBelow(static_cast<std::int32_t>(group), window);
        for (const auto needed : {sink, window}) {
            auto first = needed.first;
            while (first < needed.past_end) {
                auto end = first_missing(group, first, needed.past_end, RecoveryScan::kDevice);
                if (end > first) {
                    result.dependencies.push_back({group, first, end, CacheTier::kDevice});
                } else {
                    if (!allow_host) return std::nullopt;
                    end = first_missing(group, first, needed.past_end, RecoveryScan::kWithoutDevice);
                    if (first_missing(group, first, end, RecoveryScan::kHost) != end) return std::nullopt;
                    result.dependencies.push_back({group, first, end, CacheTier::kHost});
                    result.device_only = false;
                    if (!state) {
                        const auto position = std::int64_t{first} * grain;
                        result.first_host_page_tokens =
                            std::min<std::int64_t>(result.first_host_page_tokens, position - position % page);
                    }
                }
                first = end;
            }
        }
    }
    return result;
}

template <typename Contains>
std::optional<RecoveryRoute> ResolveRecoveryRoute(const CacheStore& store, std::span<const ContentHash> prefix_hashes,
                                                  const ContentHash& hash, std::int32_t tokens, bool allow_host,
                                                  bool include_state, const Contains& contains) {
    const auto full_pages = tokens / store.PrefixGranularity();
    const auto key_at = [&](std::size_t group, std::int32_t block) {
        if (store.GroupIsState(group))
            return CacheKey{.group_id = static_cast<std::uint32_t>(group), .content_hash = hash};
        const auto per_page = store.BlocksPerBoundary(static_cast<std::int32_t>(group));
        const auto page_index = block / per_page;
        return CacheKey{
            .group_id = static_cast<std::uint32_t>(group),
            .content_hash = page_index < full_pages ? prefix_hashes[static_cast<std::size_t>(page_index)] : hash,
            .page_offset = block % per_page};
    };
    const auto ranges = ResolveRecoveryRanges(
        store, tokens, allow_host, include_state,
        [&](std::size_t group, std::int32_t first, std::int32_t end, RecoveryScan scan) {
            const auto tier = scan == RecoveryScan::kHost ? CacheTier::kHost : CacheTier::kDevice;
            while (first < end && contains(key_at(group, first), tier) != (scan == RecoveryScan::kWithoutDevice))
                ++first;
            return first;
        });
    if (!ranges) return std::nullopt;
    RecoveryRoute result{ranges->device_only, {}};
    for (const auto& range : ranges->dependencies)
        for (auto b = range.first; b < range.past_end; ++b)
            result.dependencies.push_back({key_at(range.group, b), range.tier});
    return result;
}
}  // namespace tokenspeed
