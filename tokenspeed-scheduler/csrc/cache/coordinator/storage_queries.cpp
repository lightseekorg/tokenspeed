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
#include <span>
#include <unordered_set>
#include <utility>
#include <vector>

#include "utils.h"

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
    if (prompt.max_tokens <= 0) return result;
    const auto full_tokens = prompt.max_tokens / store_.PrefixGranularity() * store_.PrefixGranularity();
    const auto tail_tokens = prompt.max_tokens - full_tokens;
    if (static_cast<std::size_t>(full_tokens / store_.PrefixGranularity()) > prompt.prefix_hashes.size() ||
        (tail_tokens && (!prompt.tail || prompt.tail->tail_tokens != tail_tokens)))
        return result;
    PreparedPrefixKeys prepared = prompt.prepared_keys;
    const auto full_pages = static_cast<std::size_t>(full_tokens / store_.PrefixGranularity());
    if (prepared != nullptr) {
        bool covers = prepared->size() == store_.Groups().size();
        if (covers) {
            for (const auto i : store_.MatchOrder()) {
                const auto bpb = static_cast<std::size_t>(store_.BlocksPerBoundary(static_cast<std::int32_t>(i)));
                if ((*prepared)[i].size() / bpb < full_pages) {
                    covers = false;
                    break;
                }
            }
        }
        if (!covers) {
            prepared.reset();
        }
    }
    // When prepared_keys is absent or does not cover full_pages, parse each
    // page's ContentHash once instead of once per group.
    std::vector<ContentHash> parsed_hashes;
    if (!prepared) {
        parsed_hashes.reserve(full_pages);
        for (std::size_t p = 0; p < full_pages; ++p) {
            parsed_hashes.emplace_back(prompt.prefix_hashes[p]);
        }
    }
    const auto key_at = [&](std::size_t group_idx, std::uint32_t group_id, std::int32_t block,
                            std::int32_t per_prefix) -> CacheKey {
        if (prepared) {
            return (*prepared)[group_idx][static_cast<std::size_t>(block)];
        }
        return CacheKey{.group_id = group_id,
                        .content_hash = parsed_hashes[static_cast<std::size_t>(block / per_prefix)],
                        .page_offset = block % per_prefix};
    };
    const auto add = [&](CacheKey key) {
        if (result.keys.size() == max_keys) return false;
        result.keys.push_back(std::move(key));
        return true;
    };
    for (const auto i : store_.MatchOrder()) {
        const auto& group = store_.Groups()[i];
        if (store_.GroupIsState(i)) {
            if (prompt.max_tokens % group.Spec().checkpoint_granularity != 0) return {};
            const CacheKey key =
                tail_tokens ? CacheKey{.group_id = group.Id(), .content_hash = prompt.tail->hash, .page_offset = 0}
                            : (prepared ? (*prepared)[i][full_pages - 1]
                                        : CacheKey{.group_id = group.Id(),
                                                   .content_hash = parsed_hashes[full_pages - 1],
                                                   .page_offset = 0});
            if (!add(key)) {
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
                if (!add(key_at(i, group.Id(), block, per_prefix))) {
                    result.max_tokens = -1;
                    return result;
                }
            }
        }
        if (full_blocks > first) {
            const std::size_t needed = static_cast<std::size_t>(full_blocks - first);
            const std::size_t headroom = max_keys - result.keys.size();
            result.keys.reserve(result.keys.size() + std::min(needed, headroom));
        }
        for (auto block = first; block < full_blocks; ++block) {
            if (!add(key_at(i, group.Id(), block, per_prefix))) {
                result.max_tokens = -1;
                return result;
            }
        }
        if (tail_tokens) {
            const auto keys = store_.TailKeysForGroup(i, prompt.tail->hash, tail_tokens);
            for (std::size_t j = 0; j < keys.size(); ++j) {
                if (full_blocks + static_cast<std::int32_t>(j) < first) continue;
                if (!add(keys[j])) {
                    result.max_tokens = -1;
                    return result;
                }
            }
        }
    }
    result.max_tokens = prompt.max_tokens;
    return result;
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
        const auto end = static_cast<std::size_t>(prompt.max_tokens / store_.PrefixGranularity()) *
                         static_cast<std::size_t>(per_prefix);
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
                                                    &possible, local.device, /*assume_remote_hits=*/false);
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
    return reserveStoragePrefix(prompt, hits, max_blocks, nullptr, nullptr, /*assume_remote_hits=*/false);
}

bool HostLandingBudget::Charge(std::uint32_t group, std::int32_t bucket, std::int32_t shards, bool destination) {
    const auto bytes = block_bytes[group];
    for (std::size_t rank = bucket; rank < held.size(); rank += shards) {
        if (bytes > limit - requested[rank]) {
            retry = false;  // This boundary cannot fit even after all other leases retire.
            return false;
        }
        requested[rank] += bytes;
        retry |= requested[rank] > limit - held[rank];
        if (destination) destinations[rank] += bytes;
    }
    return true;
}

StorageReservation StorageQueries::ReserveExactStoragePrefix(const PromptPrefix& prompt, std::span<const CacheKey> hits,
                                                             HostLandingBudget& budget) {
    return reserveStoragePrefix(prompt, hits, std::numeric_limits<std::size_t>::max(), &budget, nullptr, false);
}

StorageReservation StorageQueries::ReserveExactRemotePrefix(const PromptPrefix& prompt, HostLandingBudget& budget) {
    if (prompt.max_tokens <= 0) return {};
    const auto full_tokens = prompt.max_tokens / store_.PrefixGranularity() * store_.PrefixGranularity();
    const auto tail_tokens = prompt.max_tokens - full_tokens;
    if (static_cast<std::size_t>(full_tokens / store_.PrefixGranularity()) > prompt.prefix_hashes.size() ||
        (tail_tokens && (!prompt.tail || prompt.tail->tail_tokens != tail_tokens))) {
        return {};
    }
    for (const auto i : store_.MatchOrder()) {
        if (store_.GroupIsState(i) && prompt.max_tokens % store_.Groups()[i].Spec().checkpoint_granularity != 0) {
            return {};
        }
    }
    return reserveStoragePrefix(prompt, {}, std::numeric_limits<std::size_t>::max(), &budget, nullptr,
                                /*assume_remote_hits=*/true);
}

StorageReservation StorageQueries::ReserveDiskPrefix(const PromptPrefix& prompt, std::span<const CacheKey> hits,
                                                     std::size_t max_blocks) {
    FatalCheck(store_.DiskPool() != nullptr, "Disk prefix reservation requires a Disk pool");
    return reserveStoragePrefix(prompt, hits, max_blocks, nullptr, store_.DiskPool(), false);
}

StorageReservation StorageQueries::reserveStoragePrefix(const PromptPrefix& prompt, std::span<const CacheKey> hits,
                                                        std::size_t max_blocks, HostLandingBudget* budget,
                                                        const BlockPool* source_pool, bool assume_remote_hits) {
    std::unordered_set<CacheKey, CacheKeyHash> remote;
    if (!assume_remote_hits) {
        remote.reserve(hits.size());
        remote.insert(hits.begin(), hits.end());
    }
    const std::unordered_set<CacheKey, CacheKeyHash>* extra_hits = assume_remote_hits ? nullptr : &remote;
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
        const auto suffix =
            prober_.ProbeHostSuffix(candidate, group_keys, store_.MatchOrder(), device_only.num_common_tokens,
                                    extra_hits, device_only, assume_remote_hits);
        const PrefixProbe::Tier& probe = suffix.host;
        if (probe.num_common_tokens <= device_only.num_common_tokens ||
            (budget && probe.num_common_tokens != prompt.max_tokens))
            return {};
        bool unavailable = false;
        const auto pin = [&](const CacheKey& key, std::int32_t logical_block) {
            if (unavailable) return;
            auto ref = store_.AcquireHostCachedBlock(key);
            const auto& cache_group = store_.Groups()[key.group_id];
            const auto shards = cache_group.Spec().shard_count;
            auto bucket = logical_block % shards;
            if (budget && ref) bucket = cache_group.Allocator().BucketOf(ref->Location());
            if (budget && !budget->Charge(key.group_id, bucket, shards, !ref)) {
                unavailable = true;
                return;
            }
            if (ref) {
                warm_blocks.push_back(std::move(ref));
            } else {
                if (source_pool != nullptr) {
                    auto source = store_.Groups()[key.group_id].Index().Find(*source_pool, key);
                    if (!source) {
                        unavailable = true;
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
        if (unavailable) return {};
        if (probe.tail) {
            result.tail_prior =
                probe.full_page_tokens == 0
                    ? ContentHash{}
                    : ContentHash{prompt.prefix_hashes[probe.full_page_tokens / store_.PrefixGranularity() - 1]};
            result.tail = TailPublication{.tail_tokens = probe.tail->tail_tokens, .hash = probe.tail->hash};
        }
        if (result.keys.empty()) return {};
        const auto needed = result.keys.size() + warm_blocks.size();
        if (budget && budget->retry) return {};
        if (needed <= max_blocks) {
            auto allocation = host_.AcquireHostLanding(groups, buckets);
            if (allocation.stats.allocated == groups.size()) {
                result.num_tokens = probe.num_common_tokens;
                result.blocks = std::move(allocation.blocks);
                return result;
            }
        }
        if (budget) {
            budget->retry = true;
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
    std::unordered_set<CacheKey, CacheKeyHash> remote;
    remote.reserve(hits.size());
    remote.insert(hits.begin(), hits.end());
    const PreparedPrefixKeys keys = prober_.ResolvePreparedPrefixKeys(prompt);
    const auto& group_keys = *keys;
    const PrefixProbe::Tier device_only =
        prober_.ProbeTier(prompt, group_keys, store_.MatchOrder(), /*claim_partial=*/true);
    const auto suffix = prober_.ProbeHostSuffix(prompt, group_keys, store_.MatchOrder(), device_only.num_common_tokens,
                                                &remote, device_only, /*assume_remote_hits=*/false);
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
                                                &disk, device_only, /*assume_remote_hits=*/false);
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
            if (const auto* block = group.Index().PeekBlock(*pool, key)) {
                out.pages.push_back(PrefixProber::ListedPage{
                    .key = key,
                    .slot = state ? kPeerStateSlot : logical_block,
                    .tier = tier,
                    .block_id = pool->ResolveCacheBlockId(group.Id(), block->Location()),
                    .slot_gen = tier == CacheTier::kDisk ? block->Generation() : 0,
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
