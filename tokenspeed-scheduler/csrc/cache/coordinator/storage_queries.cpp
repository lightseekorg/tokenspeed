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
#include <limits>
#include <optional>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "cache/coordinator/recovery_route.h"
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
    const auto add = [&](CacheKey key) {
        if (result.keys.size() == max_keys) return false;
        result.keys.push_back(std::move(key));
        return true;
    };
    for (const auto i : store_.MatchOrder()) {
        const auto& group = store_.Groups()[i];
        if (store_.GroupIsState(i)) {
            if (prompt.max_tokens % group.Spec().checkpoint_granularity != 0) return {};
            const ContentHash hash =
                tail_tokens ? prompt.tail->hash
                            : ContentHash{prompt.prefix_hashes[full_tokens / store_.PrefixGranularity() - 1]};
            if (!add(CacheKey{.group_id = group.Id(), .content_hash = hash, .page_offset = 0})) {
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
                                  .page_offset = block % per_prefix})) {
                    result.max_tokens = -1;
                    return result;
                }
            }
        }
        for (auto block = first; block < full_blocks; ++block) {
            if (!add(CacheKey{.group_id = group.Id(),
                              .content_hash = ContentHash{prompt.prefix_hashes[block / per_prefix]},
                              .page_offset = block % per_prefix})) {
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

namespace {

using BlockRange = CacheStore::BlockRange;

// A Host run of full-page blocks shared between successive candidates. The
// split can move either way, but the end (the sink end or the last full page)
// never increases. After selection only blocks below the run can be new.
struct QueryRun {
    BlockRange active;
    std::int32_t covered_from{std::numeric_limits<std::int32_t>::max()};

    template <typename Add, typename Remove>
    void Update(BlockRange required, const Add& add, const Remove& remove) {
        required.past_end = std::min(required.past_end, covered_from);
        if (required.first >= required.past_end) required = {};
        const auto difference = [](BlockRange a, BlockRange b, const auto& visit) {
            for (auto j = a.first; j < std::min(a.past_end, b.first); ++j) visit(j);
            for (auto j = std::max(a.first, b.past_end); j < a.past_end; ++j) visit(j);
        };
        difference(active, required, remove);
        difference(required, active, add);
        active = required;
    }

    BlockRange TakePending() {
        if (active.first < active.past_end) covered_from = active.first;
        return std::exchange(active, {});
    }
};

struct QueryGroup {
    QueryRun sink;
    QueryRun history;
    BlockRange device_prefix;
    BlockRange device_window;

    // The sink starts at zero and the window moves left. Keep their
    // consecutive Device hits separate so neither scan evicts the other's
    // overlap. Once the window reaches zero it includes the sink.
    template <typename Contains>
    std::int32_t FirstWindowMiss(std::int32_t first, std::int32_t past_end, const Contains& contains) {
        auto& hits = first == 0 ? device_prefix : device_window;
        auto block = first;
        while (block < past_end) {
            if (hits.first <= block && block < hits.past_end) {
                block = hits.past_end;
            } else if (contains(block)) {
                ++block;
            } else {
                break;
            }
        }
        hits = {first, block};
        return std::min(block, past_end);
    }
};

struct HostRanges {
    BlockRange sink;
    BlockRange history;
    BlockRange endpoint;  // A State checkpoint or the KV tail.
};

// A key costs one credit across the whole query. Pending keys count the
// blocks that still need them, since different blocks can name the same key.
// A selected key keeps its credit even after all its blocks leave the range.
class QueryKeys {
public:
    explicit QueryKeys(const HostCache& host) : host_{host} {}

    void Add(const CacheKey& key) {
        if (host_.ContainsHostCachedBlock(key)) return;
        const auto [it, inserted] = counts_.try_emplace(key, 1);
        if (!inserted && it->second != kSelected) ++it->second;
    }

    void Remove(const CacheKey& key) {
        const auto it = counts_.find(key);
        if (it == counts_.end() || it->second == kSelected) return;
        --it->second;
        if (it->second == 0) counts_.erase(it);
    }

    bool Fits(std::size_t max_keys) const { return counts_.size() <= max_keys; }

    bool Select(const CacheKey& key) {
        const auto it = counts_.find(key);
        if (it == counts_.end() || it->second == kSelected) return false;
        it->second = kSelected;
        return true;
    }

private:
    static constexpr std::size_t kSelected = 0;
    const HostCache& host_;
    std::unordered_map<CacheKey, std::size_t, CacheKeyHash> counts_;
};

}  // namespace

StorageQuery StorageQueries::MissingStorageKeys(const PromptPrefix& prompt, std::size_t max_keys) const {
    return missingStorageKeysImpl<false>(prompt, max_keys, nullptr);
}

template <bool TrackStats>
StorageQuery StorageQueries::missingStorageKeysImpl(const PromptPrefix& prompt, std::size_t max_keys,
                                                    QueryStats* stats) const {
    _assert(prompt.max_tokens >= 0 &&
                static_cast<std::size_t>(prompt.max_tokens / store_.PrefixGranularity()) <= prompt.prefix_hashes.size(),
            "storage query bound exceeds the supplied prefix hashes");
    const PrefixProbe local = prober_.ProbePromptPrefix(prompt);
    StorageQuery query;
    const auto local_tokens = std::max(local.device.num_common_tokens, local.host.num_common_tokens);
    const auto floor_tokens = std::max(local.device.full_page_tokens, local.host.full_page_tokens);
    query.max_tokens = local_tokens;
    if (max_keys == 0 || prompt.max_tokens <= local_tokens) return query;

    std::vector<QueryGroup> groups(store_.Groups().size());
    std::vector<HostRanges> required(groups.size());
    const auto block_tokens = [&](std::size_t i) {
        return store_.GroupIsState(i) ? store_.PrefixGranularity() : store_.Geometry()[i].BlockGranularity();
    };
    const auto count_visit = [&](std::size_t i) {
        if constexpr (TrackStats) {
            ++stats->key_visits;
            if (store_.Groups()[i].Matcher().IsPrefixClosed()) ++stats->full_visits;
        }
    };
    const auto page_key = [&](std::size_t i, std::int32_t block) -> const CacheKey& {
        count_visit(i);
        return (*local.group_keys)[i][block];
    };

    QueryKeys missing(host_);
    const auto visit = [&](std::int32_t full_tokens, std::int32_t tail_tokens, const ContentHash& hash) {
        const auto boundary_tokens = full_tokens + tail_tokens;
        if (boundary_tokens <= local_tokens) return true;
        if constexpr (TrackStats) ++stats->candidates;
        const auto checkpoint_page = (boundary_tokens - 1) / store_.PrefixGranularity();
        const auto key_at = [&](std::size_t i, std::int32_t block) {
            const auto full_blocks = full_tokens / block_tokens(i);
            if (block < full_blocks) return page_key(i, block);
            count_visit(i);
            return CacheKey{
                .group_id = store_.Groups()[i].Id(), .content_hash = hash, .page_offset = block - full_blocks};
        };
        // Optimistically supply the entire Host suffix. ResolveRecoveryRanges
        // still chooses the actual Device prefix, whole KV tail and checkpoints.
        const auto first_missing = [&](std::size_t i, std::int32_t first, std::int32_t end, CacheTier tier) {
            if (tier == CacheTier::kHost || first == end) return end;
            const auto& group = store_.Groups()[i];
            const auto on_device = [&](std::int32_t block) {
                return group.Index().Contains(store_.DevicePool(), key_at(i, block));
            };
            if (store_.GroupIsState(i)) return on_device(checkpoint_page) ? end : first;
            if (first >= full_tokens / block_tokens(i)) {
                while (first < end && on_device(first)) ++first;
                return first;
            }
            // Every closed group shares the aligned bound from the local probe.
            if (group.Matcher().IsPrefixClosed()) return std::min(end, local.device.closed_kv_tokens / block_tokens(i));
            return groups[i].FirstWindowMiss(first, end, on_device);
        };
        const auto route =
            ResolveRecoveryRanges(store_, boundary_tokens, /*allow_host=*/true, /*include_state=*/true, first_missing);
        _assert(route.has_value(), "an optimistic candidate must match completely");
        std::ranges::fill(required, HostRanges{});
        for (const auto& range : route->dependencies) {
            if (range.tier != CacheTier::kHost) continue;
            const auto i = range.group;
            const auto full_blocks = full_tokens / block_tokens(i);
            if (store_.GroupIsState(i)) {
                required[i].endpoint = {checkpoint_page, checkpoint_page + 1};
            } else if (range.first >= full_blocks) {
                required[i].endpoint = {range.first, range.past_end};
            } else if (range.past_end == full_blocks) {
                required[i].history = {range.first, range.past_end};
            } else {
                required[i].sink = {range.first, range.past_end};
            }
        }

        for (std::size_t i = 0; i < groups.size(); ++i) {
            // Departing blocks can lie past this candidate's full pages.
            // Always use the prepared page key, even beside a new tail.
            const auto enter = [&](std::int32_t j) { missing.Add(page_key(i, j)); };
            const auto leave = [&](std::int32_t j) { missing.Remove(page_key(i, j)); };
            groups[i].sink.Update(required[i].sink, enter, leave);
            groups[i].history.Update(required[i].history, enter, leave);
            const auto endpoint = required[i].endpoint;
            for (auto j = endpoint.first; j < endpoint.past_end; ++j) missing.Add(key_at(i, j));
        }

        if (!missing.Fits(max_keys)) {
            // Only the endpoint expires. The next Update retains the
            // overlap with this candidate's unselected history.
            for (std::size_t i = 0; i < groups.size(); ++i) {
                const auto endpoint = required[i].endpoint;
                for (auto j = endpoint.first; j < endpoint.past_end; ++j) missing.Remove(key_at(i, j));
            }
            return true;
        }

        // Emit in group/block order, independent of the matcher's order.
        for (std::size_t i = 0; i < groups.size(); ++i) {
            const auto emit = [&](BlockRange range) {
                for (auto j = range.first; j < range.past_end; ++j) {
                    const auto key = key_at(i, j);
                    if (!missing.Select(key)) continue;
                    query.keys.push_back(key);
                    // Every block starts strictly below the int32 token bound.
                    query.key_tokens.push_back(std::min(block_tokens(i), boundary_tokens - j * block_tokens(i)));
                }
            };
            emit(groups[i].sink.TakePending());
            emit(groups[i].history.TakePending());
            emit(required[i].endpoint);
        }
        query.max_tokens = std::max(query.max_tokens, boundary_tokens);
        return query.keys.size() < max_keys;
    };
    prober_.ForEachCandidateBoundary(prompt, floor_tokens, prompt.max_tokens, visit);
    return query;
}

#ifdef TOKENSPEED_SCHEDULER_TESTING
template StorageQuery StorageQueries::missingStorageKeysImpl<true>(const PromptPrefix&, std::size_t, QueryStats*) const;
#endif

StorageReservation StorageQueries::ReserveStoragePrefix(const PromptPrefix& prompt, std::span<const CacheKey> hits,
                                                        std::size_t max_blocks) {
    return reserveStoragePrefix(prompt, hits, max_blocks, nullptr, nullptr);
}

bool HostLandingBudget::Charge(std::uint32_t group, std::int32_t bucket, std::int32_t shards, const CacheBlock* warm) {
    const bool shared = warm && pinned.erase(warm) != 0;
    const auto bytes = block_bytes[group];
    for (std::size_t rank = bucket; rank < held.size(); rank += shards) {
        if (bytes > limit - requested[rank]) {
            retry = false;  // This boundary cannot fit even after all other leases retire.
            return false;
        }
        // Count the entire boundary for the standalone fit test. Transfer
        // shared credit out of held so the union charges this block once.
        if (shared) held[rank] -= bytes;
        requested[rank] += bytes;
        retry |= requested[rank] > limit - held[rank];
    }
    return true;
}

StorageReservation StorageQueries::ReserveExactStoragePrefix(const PromptPrefix& prompt, std::span<const CacheKey> hits,
                                                             HostLandingBudget& budget) {
    return reserveStoragePrefix(prompt, hits, std::numeric_limits<std::size_t>::max(), &budget, nullptr);
}

StorageReservation StorageQueries::ReserveDiskPrefix(const PromptPrefix& prompt, std::span<const CacheKey> hits,
                                                     std::size_t max_blocks) {
    FatalCheck(store_.DiskPool() != nullptr, "Disk prefix reservation requires a Disk pool");
    return reserveStoragePrefix(prompt, hits, max_blocks, nullptr, store_.DiskPool());
}

StorageReservation StorageQueries::reserveStoragePrefix(const PromptPrefix& prompt, std::span<const CacheKey> hits,
                                                        std::size_t max_blocks, HostLandingBudget* budget,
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
    std::vector<WarmHostBlock> warm_blocks;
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
            if (budget && !budget->Charge(key.group_id, bucket, shards, ref ? &*ref : nullptr)) {
                unavailable = true;
                return;
            }
            if (ref) {
                warm_blocks.push_back({key.group_id, std::move(ref)});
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
        // Protect local dependencies during allocation. An exact peer read
        // also needs these entries until admission claims the completed hit.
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
                if (budget) result.warm_host = std::move(warm_blocks);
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
