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

#include "cache/coordinator/storage_queries.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <limits>
#include "cache/coordinator/recovery_route.h"
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "cache/tier/peer.h"
#include "utils.h"
#include "cache/tier/peer.h"

namespace tokenspeed {

template <typename Visit>
void StorageQueries::forEachStorageDependency(const PrefixProbe::Tier& probe,
                                              std::span<const std::vector<CacheKey>> group_keys,
                                              std::int32_t floor_tokens, const Visit& visit) const {
    for (std::size_t i = 0; i < store_.Groups().size(); ++i) {
        // A State group's hits count from page 0 (PrefixProbe::Tier).
        const auto begin = store_.GroupIsState(i) ? 0
                                                  : floor_tokens / store_.PrefixGranularity() *
                                                        store_.BlocksPerBoundary(static_cast<std::int32_t>(i));
        for (std::size_t j = 0; j < probe.per_group[i].hits.size(); ++j) {
            if (probe.per_group[i].hits[j]) {
                visit(group_keys[i][static_cast<std::size_t>(begin) + j], begin + static_cast<std::int32_t>(j));
            }
        }
        if (!probe.tail) continue;
        const auto& tail = *probe.tail;
        const auto full_blocks =
            probe.full_page_tokens /
            (store_.GroupIsState(i) ? store_.PrefixGranularity() : store_.Geometry()[i].BlockGranularity());
        for (std::size_t j = 0; j < tail.per_group[i].hits.size(); ++j) {
            if (tail.per_group[i].hits[j]) {
                visit(tail.group_keys[i][j], full_blocks + static_cast<std::int32_t>(j));
            }
        }
    }
}

StorageQuery StorageQueries::SharedPrefixKeys(const PromptPrefix& prompt, std::size_t max_keys) const {
    StorageQuery result;
    auto plan = SharedPrefixObjects(prompt, max_keys);
    result.max_tokens = plan.max_tokens;
    result.keys.reserve(plan.objects.size());
    for (auto& object : plan.objects) result.keys.push_back(std::move(object.key));
    return result;
}

StoragePrefixPlan StorageQueries::SharedPrefixObjects(const PromptPrefix& prompt, std::size_t max_keys) const {
    StoragePrefixPlan result;
    if (prompt.max_tokens <= 0) return result;
    const auto full_tokens = prompt.max_tokens / store_.PrefixGranularity() * store_.PrefixGranularity();
    const auto tail_tokens = prompt.max_tokens - full_tokens;
    if (static_cast<std::size_t>(full_tokens / store_.PrefixGranularity()) > prompt.prefix_hashes.size() ||
        (tail_tokens && (!prompt.tail || prompt.tail->tail_tokens != tail_tokens)))
        return result;
    const auto add = [&](CacheKey key, std::int32_t slot) {
        if (result.objects.size() == max_keys) return false;
        result.objects.push_back({std::move(key), slot});
        return true;
    };
    for (const auto i : store_.MatchOrder()) {
        const auto& group = store_.Groups()[i];
        if (store_.GroupIsState(i)) {
            if (prompt.max_tokens % group.Spec().checkpoint_granularity != 0) return {};
            const ContentHash hash =
                tail_tokens ? prompt.tail->hash
                            : ContentHash{prompt.prefix_hashes[full_tokens / store_.PrefixGranularity() - 1]};
            if (!add(CacheKey{.group_id = group.Id(), .content_hash = hash, .page_offset = 0}, kPeerStateSlot)) {
                result.max_tokens = -1;
                return result;
            }
            continue;
        }
        const auto grain = store_.Geometry()[i].BlockGranularity();
        const auto per_prefix = store_.PrefixGranularity() / grain;
        const auto full_blocks = full_tokens / grain;
        std::int32_t first = 0;
        if (!group.Matcher().IsPrefixClosed()) {
            const auto window = store_.SlidingWindowBlocks(static_cast<std::int32_t>(i), prompt.max_tokens);
            first = window.first;
            const auto sink = store_.SinkBlocksBelow(static_cast<std::int32_t>(i), window);
            for (auto block = sink.first; block < std::min(sink.past_end, full_blocks); ++block) {
                if (!add(CacheKey{.group_id = group.Id(),
                                  .content_hash = ContentHash{prompt.prefix_hashes[block / per_prefix]},
                                  .page_offset = block % per_prefix},
                         block)) {
                    result.max_tokens = -1;
                    return result;
                }
            }
        }
        for (auto block = first; block < full_blocks; ++block) {
            if (!add(CacheKey{.group_id = group.Id(),
                              .content_hash = ContentHash{prompt.prefix_hashes[block / per_prefix]},
                              .page_offset = block % per_prefix},
                     block)) {
                result.max_tokens = -1;
                return result;
            }
        }
        if (tail_tokens) {
            const auto keys = store_.TailKeysForGroup(i, prompt.tail->hash, tail_tokens);
            for (std::size_t j = 0; j < keys.size(); ++j) {
                if (full_blocks + static_cast<std::int32_t>(j) < first) continue;
                if (!add(keys[j], full_blocks + static_cast<std::int32_t>(j))) {
                    result.max_tokens = -1;
                    return result;
                }
            }
        }
    }
    result.max_tokens = prompt.max_tokens;
    return result;
}

StoragePrefixPlan StorageQueries::PrefixQueryObjects(const PromptPrefix& prompt) const {
    StoragePrefixPlan out;
    if (prompt.max_tokens <= 0 || prompt.max_tokens % store_.PrefixGranularity() != 0) return out;
    std::vector<std::pair<std::int32_t, StoragePrefixObject>> ordered;
    const auto pages = prompt.max_tokens / store_.PrefixGranularity();
    if (static_cast<std::size_t>(pages) > prompt.prefix_hashes.size()) return out;
    const auto local = prober_.ProbePromptPrefix(prompt);
    const auto floor = std::max(local.device.num_common_tokens, local.host.num_common_tokens);
    const auto present = [&](const CacheKey& key) {
        const auto& index = store_.Groups()[key.group_id].Index();
        return index.Contains(store_.DevicePool(), key) ||
               (store_.HostPool() && index.Contains(*store_.HostPool(), key));
    };
    for (const auto i : store_.MatchOrder()) {
        const auto& group = store_.Groups()[i];
        if (store_.GroupIsState(i)) {
            for (std::int32_t page = 0; page < pages; ++page) {
                const auto boundary = (page + 1) * store_.PrefixGranularity();
                if (boundary <= floor || boundary % group.Spec().checkpoint_granularity != 0) continue;
                ordered.push_back({boundary,
                                   {CacheKey{.group_id = group.Id(),
                                             .content_hash = ContentHash{prompt.prefix_hashes[page]},
                                             .page_offset = 0},
                                    kPeerStateSlot}});
            }
        } else {
            const auto grain = store_.Geometry()[i].BlockGranularity();
            const auto per_page = store_.PrefixGranularity() / grain;
            for (std::int32_t block = 0; block < prompt.max_tokens / grain; ++block) {
                const CacheKey key{.group_id = group.Id(),
                                   .content_hash = ContentHash{prompt.prefix_hashes[block / per_page]},
                                   .page_offset = block % per_page};
                if (present(key)) continue;
                ordered.push_back({(block + 1) * grain, {key, block}});
            }
        }
    }
    // Resolve history holes before probing checkpoints. Within State, prefer
    // the longest boundary; an earlier absent State does not bound later ones.
    std::ranges::stable_sort(ordered, [&](const auto& a, const auto& b) {
        const bool a_state = store_.GroupIsState(a.second.key.group_id);
        const bool b_state = store_.GroupIsState(b.second.key.group_id);
        if (a_state != b_state) return !a_state;
        return a_state ? a.first > b.first : a.first < b.first;
    });
    out.max_tokens = prompt.max_tokens;
    out.objects.reserve(ordered.size());
    for (auto& [boundary, object] : ordered) out.objects.push_back(std::move(object));
    return out;
}

StoragePrefixPlan StorageQueries::ResumablePrefixObjects(const PromptPrefix& prompt, std::span<const CacheKey> hits,
                                                         std::span<const std::uint64_t> sizes,
                                                         std::uint64_t max_bytes) const {
    if (hits.size() != sizes.size()) throw std::invalid_argument("storage hit cost shape mismatch");
    std::unordered_map<CacheKey, std::uint64_t, CacheKeyHash> bytes;
    for (std::size_t i = 0; i < hits.size(); ++i) bytes.emplace(hits[i], sizes[i]);
    const std::unordered_set<CacheKey, CacheKeyHash> external(hits.begin(), hits.end());
    const auto prepared = prober_.ResolvePreparedPrefixKeys(prompt);
    const auto& keys = *prepared;
    const auto contains = [&](const CacheKey& key, CacheTier tier) {
        const auto& index = store_.Groups()[key.group_id].Index();
        if (tier == CacheTier::kDevice) return index.Contains(store_.DevicePool(), key);
        return external.contains(key) || (store_.HostPool() && index.Contains(*store_.HostPool(), key));
    };
    const auto cost = [&](const CacheKey& key) -> std::uint64_t {
        if (store_.HostPool() && store_.Groups()[key.group_id].Index().Contains(*store_.HostPool(), key)) return 0;
        const auto it = bytes.find(key);
        return it == bytes.end() ? 0 : it->second;
    };
    std::vector<std::vector<std::uint64_t>> sums(store_.Groups().size());
    // Summarize holes once. The shared recovery matcher then checks any window
    // interval without rescanning the whole KV prefix for every checkpoint.
    std::vector<std::array<std::vector<std::int32_t>, 2>> missing(store_.Groups().size());
    auto upper = prompt.max_tokens;
    for (const auto group : store_.MatchOrder()) {
        if (store_.GroupIsState(group)) continue;
        const auto grain = store_.Geometry()[group].BlockGranularity();
        bool bounded = false;
        sums[group].push_back(0);
        for (std::int32_t block = 0; block < prompt.max_tokens / grain; ++block) {
            const auto& key = keys[group][block];
            const auto size = cost(key);
            if (size > std::numeric_limits<std::uint64_t>::max() - sums[group].back())
                throw std::overflow_error("storage prefix cost overflow");
            sums[group].push_back(sums[group].back() + size);
            const bool device = contains(key, CacheTier::kDevice);
            const bool host = contains(key, CacheTier::kHost);
            if (!device) missing[group][0].push_back(block);
            if (!host) missing[group][1].push_back(block);
            if (!bounded && !device && !host && store_.Groups()[group].Matcher().IsPrefixClosed()) {
                upper = std::min(upper, block * grain);
                bounded = true;
            }
        }
    }
    StoragePrefixPlan out;
    prober_.ForEachCandidateBoundary(prompt, 0, upper, [&](std::int32_t full, std::int32_t tail, const ContentHash&) {
        if (tail != 0) return true;  // The direct query uses complete prefix pages.
        const ContentHash hash{prompt.prefix_hashes[full / store_.PrefixGranularity() - 1]};
        const auto route = ResolveRecoveryRanges(
            store_, full, true, true, [&](std::size_t group, std::int32_t first, std::int32_t end, CacheTier tier) {
                if (store_.GroupIsState(group)) {
                    const CacheKey key{.group_id = static_cast<std::uint32_t>(group), .content_hash = hash};
                    return contains(key, tier) ? end : first;
                }
                const auto& holes = missing[group][tier == CacheTier::kDevice ? 0 : 1];
                const auto it = std::lower_bound(holes.begin(), holes.end(), first);
                return it == holes.end() ? end : std::min(*it, end);
            });
        if (!route) return true;
        std::uint64_t required = 0;
        for (const auto& range : route->dependencies) {
            if (range.tier == CacheTier::kDevice) continue;
            const auto amount =
                store_.GroupIsState(range.group)
                    ? cost(CacheKey{.group_id = static_cast<std::uint32_t>(range.group), .content_hash = hash})
                    : sums[range.group][range.past_end] - sums[range.group][range.first];
            if (amount > max_bytes - required) return true;
            required += amount;
        }
        out.max_tokens = full;
        for (const auto& range : route->dependencies) {
            if (range.tier == CacheTier::kDevice) continue;
            for (auto block = range.first; block < range.past_end; ++block) {
                const bool state = store_.GroupIsState(range.group);
                const CacheKey key =
                    state ? CacheKey{.group_id = static_cast<std::uint32_t>(range.group), .content_hash = hash}
                          : keys[range.group][block];
                if (store_.HostPool() && store_.Groups()[range.group].Index().Contains(*store_.HostPool(), key))
                    continue;
                out.objects.push_back({key, state ? kPeerStateSlot : block});
            }
        }
        return false;
    });
    return out;
}

StorageQuery StorageQueries::MissingStorageKeys(const PromptPrefix& prompt, std::size_t max_keys) const {
    _assert(prompt.max_tokens >= 0 &&
                static_cast<std::size_t>(prompt.max_tokens / store_.PrefixGranularity()) <= prompt.prefix_hashes.size(),
            "storage query bound exceeds the supplied prefix hashes");
    const PrefixProbe local = prober_.ProbePromptPrefix(prompt);
    StorageQuery query;
    const auto local_tokens = std::max(local.device.num_common_tokens, local.host.num_common_tokens);
    const auto floor = std::max(local.device.full_page_tokens, local.host.full_page_tokens);
    query.max_tokens = local_tokens;
    if (max_keys == 0 || prompt.max_tokens <= local_tokens) return query;
    struct Candidate {
        std::int32_t full_tokens;
        std::int32_t tail_tokens;
        ContentHash hash;
    };
    std::vector<Candidate> candidates;
    prober_.ForEachCandidateBoundary(prompt, floor, prompt.max_tokens,
                                     [&](std::int32_t full_tokens, std::int32_t tail_tokens, const ContentHash& hash) {
                                         if (full_tokens + tail_tokens <= local_tokens) return true;
                                         candidates.push_back({full_tokens, tail_tokens, hash});
                                         return true;
                                     });

    // Temporary assumptions let the ordinary matcher enumerate a complete
    // candidate's Full history, SWA window and endpoint State. They never
    // become published hits or acquire any Host references. They cover every
    // page: the Device decides where a candidate's Host suffix starts, and the
    // matcher consults them only from there on.
    std::unordered_set<CacheKey, CacheKeyHash> possible;
    for (const std::size_t i : store_.MatchOrder()) {
        const auto per_prefix = store_.BlocksPerBoundary(static_cast<std::int32_t>(i));
        const auto end = static_cast<std::size_t>(prompt.max_tokens / store_.PrefixGranularity() * per_prefix);
        for (std::size_t j = 0; j < end; ++j) possible.insert((*local.group_keys)[i][j]);
        for (const auto& candidate : candidates) {
            if (candidate.tail_tokens > 0) {
                for (const auto& key : store_.TailKeysForGroup(i, candidate.hash, candidate.tail_tokens))
                    possible.insert(key);
            }
        }
    }

    // Each candidate above the local hit resumes at the Device's KV prefix
    // plus a Host suffix: only the suffix's keys missing from Host are asked
    // for, never a Device-resident checkpoint or KV page below the split.
    std::unordered_set<CacheKey, CacheKeyHash> selected;
    for (const auto& boundary : candidates) {
        auto candidate = prompt;
        candidate.max_tokens = boundary.full_tokens + boundary.tail_tokens;
        candidate.tail =
            boundary.tail_tokens > 0
                ? std::optional{TailPublication{.tail_tokens = boundary.tail_tokens, .hash = boundary.hash}}
                : std::nullopt;
        const auto suffix = prober_.ProbeHostSuffix(candidate, *local.group_keys, store_.MatchOrder(), local_tokens,
                                                    &possible, local.device);
        const PrefixProbe::Tier& probe = suffix.host;
        _assert(probe.num_common_tokens == candidate.max_tokens, "an optimistic candidate must match completely");
        std::vector<CacheKey> additional;
        std::vector<std::int32_t> additional_tokens;
        std::unordered_set<CacheKey, CacheKeyHash> distinct;
        bool fits = true;
        forEachStorageDependency(
            probe, *local.group_keys, suffix.device.full_page_tokens,
            [&](const CacheKey& key, std::int32_t logical_block) {
                if (!fits || host_.ContainsHostCachedBlock(key) || selected.contains(key) ||
                    !distinct.insert(key).second)
                    return;
                if (additional.size() == max_keys - query.keys.size()) {
                    fits = false;
                    return;
                }
                additional.push_back(key);
                const auto grain = store_.GroupIsState(key.group_id)
                                       ? store_.PrefixGranularity()
                                       : store_.Geometry()[key.group_id].BlockGranularity();
                additional_tokens.push_back(std::min(grain, candidate.max_tokens - logical_block * grain));
            });
        if (!fits) continue;
        query.max_tokens = std::max(query.max_tokens, candidate.max_tokens);
        selected.insert(additional.begin(), additional.end());
        query.keys.insert(query.keys.end(), additional.begin(), additional.end());
        query.key_tokens.insert(query.key_tokens.end(), additional_tokens.begin(), additional_tokens.end());
        if (query.keys.size() == max_keys) break;
    }
    return query;
}

StorageReservation StorageQueries::ReserveStoragePrefix(const PromptPrefix& prompt, std::span<const CacheKey> hits,
                                                        std::size_t max_blocks) {
    return reserveStoragePrefix(prompt, hits, max_blocks, max_blocks, nullptr, nullptr);
}

StorageReservation StorageQueries::ReserveExactStoragePrefix(const PromptPrefix& prompt, std::span<const CacheKey> hits,
                                                             std::size_t available, std::size_t limit, bool& retry) {
    retry = false;
    return reserveStoragePrefix(prompt, hits, available, limit, &retry, nullptr);
}

StorageReservation StorageQueries::ReserveDiskPrefix(const PromptPrefix& prompt, std::span<const CacheKey> hits,
                                                     std::size_t max_blocks) {
    FatalCheck(store_.DiskPool() != nullptr, "Disk prefix reservation requires a Disk pool");
    return reserveStoragePrefix(prompt, hits, max_blocks, max_blocks, nullptr, store_.DiskPool());
}

StorageReservation StorageQueries::reserveStoragePrefix(const PromptPrefix& prompt, std::span<const CacheKey> hits,
                                                        std::size_t max_blocks, std::size_t limit, bool* exact_retry,
                                                        const BlockPool* source_pool) {
    const std::unordered_set<CacheKey, CacheKeyHash> remote(hits.begin(), hits.end());
    // The Device-only probe: the reservation matches the Host suffix (Host and
    // remote) above its boundary again, under the same Host-suffix rule as
    // admission.
    const PreparedPrefixKeys keys = prober_.ResolvePreparedPrefixKeys(prompt);
    const auto& group_keys = *keys;
    const PrefixProbe::Tier device_only =
        prober_.ProbeTier(prompt, group_keys, store_.MatchOrder(), /*claim_partial=*/true);
    auto candidate = prompt;
    StorageReservation result;
    std::vector<CacheBlockRef> warm_blocks;
    std::vector<std::uint32_t> groups;
    std::vector<std::int32_t> buckets;
    while (candidate.max_tokens > device_only.num_common_tokens) {
        // Release rejected candidates' warm pins before the next probe.
        warm_blocks.clear();
        groups.clear();
        buckets.clear();
        result.keys.clear();
        result.logical_blocks.clear();
        result.blocks.clear();
        result.sources.clear();
        result.tail.reset();
        result.tail_prior = ContentHash{};
        const auto suffix = prober_.ProbeHostSuffix(candidate, group_keys, store_.MatchOrder(),
                                                    device_only.num_common_tokens, &remote, device_only);
        const PrefixProbe::Tier& probe = suffix.host;
        if (probe.num_common_tokens <= device_only.num_common_tokens ||
            (exact_retry && probe.num_common_tokens != prompt.max_tokens))
            return {};
        bool missing_source = false;
        const auto pin = [&](const CacheKey& key, std::int32_t logical_block) {
            if (missing_source) return;
            auto ref = store_.AcquireHostCachedBlock(key);
            if (ref) {
                warm_blocks.push_back(std::move(ref));
            } else {
                std::int32_t bucket = logical_block % store_.Groups()[key.group_id].Spec().shard_count;
                if (source_pool != nullptr) {
                    auto source = store_.Groups()[key.group_id].Index().Find(*source_pool, key);
                    if (!source) {
                        missing_source = true;
                        return;
                    }
                    bucket = store_.Groups()[key.group_id].Allocator().BucketOf(source->Location());
                    result.sources.push_back(std::move(source));
                }
                result.keys.push_back(key);
                result.logical_blocks.push_back(logical_block);
                groups.push_back(key.group_id);
                buckets.push_back(bucket);
            }
        };
        // Protect warm dependencies only while allocating destinations. They
        // stay evictable during I/O; ordinary admission matches the cache again.
        forEachStorageDependency(probe, group_keys, suffix.device.full_page_tokens, pin);
        if (missing_source) return {};
        if (probe.tail) {
            result.tail_prior =
                probe.full_page_tokens == 0
                    ? ContentHash{}
                    : ContentHash{prompt.prefix_hashes[probe.full_page_tokens / store_.PrefixGranularity() - 1]};
            result.tail = TailPublication{.tail_tokens = probe.tail->tail_tokens, .hash = probe.tail->hash};
        }
        if (result.keys.empty()) return {};
        const auto needed = result.keys.size() + warm_blocks.size();
        if (exact_retry && needed > limit) return {};
        if (needed <= max_blocks) {
            auto allocation = host_.AcquireHostLanding(groups, buckets);
            if (allocation.stats.allocated == groups.size()) {
                result.num_tokens = probe.num_common_tokens;
                result.blocks = std::move(allocation.blocks);
                return result;
            }
        }
        if (exact_retry) {
            *exact_retry = true;
            return {};
        }
        // Re-run the matcher; a window/state mask cannot be truncated safely.
        candidate.max_tokens = probe.num_common_tokens - 1;
        candidate.tail.reset();
    }
    return {};
}

std::int32_t StorageQueries::ResumableStorageTokens(const PromptPrefix& prompt, std::span<const CacheKey> hits) const {
    if (hits.empty() || prompt.max_tokens <= 0) return 0;
    const std::unordered_set<CacheKey, CacheKeyHash> remote(hits.begin(), hits.end());
    const PreparedPrefixKeys keys = prober_.ResolvePreparedPrefixKeys(prompt);
    const auto& group_keys = *keys;
    const PrefixProbe::Tier device_only =
        prober_.ProbeTier(prompt, group_keys, store_.MatchOrder(), /*claim_partial=*/true);
    const auto suffix = prober_.ProbeHostSuffix(prompt, group_keys, store_.MatchOrder(), device_only.num_common_tokens,
                                                &remote, device_only);
    return std::max(device_only.num_common_tokens, suffix.host.num_common_tokens);
}

PrefixProber::PrefixListing StorageQueries::ListWithDisk(const PromptPrefix& prompt,
                                                         std::span<const CacheKey> disk_hits) const {
    const BlockPool* disk_pool = store_.DiskPool();
    if (disk_pool == nullptr || disk_hits.empty()) return {};
    const std::unordered_set<CacheKey, CacheKeyHash> disk(disk_hits.begin(), disk_hits.end());
    const PreparedPrefixKeys keys = prober_.ResolvePreparedPrefixKeys(prompt);
    const auto& group_keys = *keys;
    const PrefixProbe::Tier device_only =
        prober_.ProbeTier(prompt, group_keys, store_.MatchOrder(), /*claim_partial=*/true);
    // The Disk's keys stand in as Host hits, as for a Disk prefetch.
    const auto suffix = prober_.ProbeHostSuffix(prompt, group_keys, store_.MatchOrder(), device_only.num_common_tokens,
                                                &disk, device_only);
    if (suffix.host.num_common_tokens <= device_only.num_common_tokens) return {};
    PrefixProber::PrefixListing out{.num_tokens = suffix.host.num_common_tokens};
    bool missing = false;
    const auto list = [&](const CacheKey& key, std::int32_t logical_block, bool device_part) {
        const auto& group = store_.Groups()[key.group_id];
        const bool state = store_.GroupIsState(key.group_id);
        // A State group's one checkpoint, the Device's first.
        if (state && std::ranges::any_of(out.pages, [&](const PrefixProber::ListedPage& page) {
                return page.key.group_id == key.group_id;
            })) {
            return;
        }
        std::array<std::pair<const BlockPool*, CacheTier>, 3> tiers{
            std::pair{&store_.DevicePool(), CacheTier::kDevice},
            std::pair{store_.HostPool(), CacheTier::kHost},
            std::pair{disk_pool, CacheTier::kDisk},
        };
        for (const auto& [pool, tier] : tiers) {
            if (pool == nullptr || (device_part && tier != CacheTier::kDevice)) continue;
            if (const auto location = group.Index().LocationOf(*pool, key)) {
                out.pages.push_back(PrefixProber::ListedPage{
                    .key = key,
                    .slot = state ? kPeerStateSlot : logical_block,
                    .tier = tier,
                    .block_id = pool->ResolveCacheBlockId(group.Id(), *location),
                });
                return;
            }
        }
        missing = true;
    };
    // ProbeHostSuffix overwrites suffix.device whenever a longer Host/Disk
    // suffix exists; even when split_tokens == 0 (all KV pages live on Disk),
    // suffix.device.per_group can still hold a Device-resident State checkpoint
    // or Device tail (while pure-KV groups have empty hits when split == 0).
    if (!suffix.device.per_group.empty()) {
        forEachStorageDependency(suffix.device, group_keys, /*floor_tokens=*/0,
                                 [&](const CacheKey& key, std::int32_t block) { list(key, block, true); });
    }
    forEachStorageDependency(suffix.host, group_keys, suffix.device.full_page_tokens,
                             [&](const CacheKey& key, std::int32_t block) { list(key, block, false); });
    // A match is read off the indexes it found the keys in.
    _assert(!missing, "a listed key is on no tier");
    return out;
}

}  // namespace tokenspeed
