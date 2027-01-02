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
                                                    &possible, local.device);
        const PrefixProbe::Tier& probe = suffix.host;
        _assert(probe.num_common_tokens == candidate.max_tokens, "an optimistic candidate must match completely");
        std::vector<CacheKey> additional;
        std::vector<std::int32_t> additional_tokens;
        std::unordered_set<CacheKey, CacheKeyHash> distinct;
        bool fits = true;
        const auto visit_missing = [&](const CacheKey& key, std::int32_t logical_block) {
            if (!fits || host_.ContainsHostCachedBlock(key) || selected.contains(key) || !distinct.insert(key).second) {
                return;
            }
            if (additional.size() == max_keys - query.keys.size()) {
                fits = false;
                return;
            }
            additional.push_back(key);
            const auto grain = store_.GroupIsState(key.group_id) ? store_.PrefixGranularity()
                                                                 : store_.Geometry()[key.group_id].BlockGranularity();
            additional_tokens.push_back(std::min(grain, candidate.max_tokens - logical_block * grain));
        };
        if (store_.UsesSlru() && store_.HasPrefixClosedGroups() && !store_.WritesBackEvictions() &&
            suffix.device.full_page_tokens > 0) {
            const std::int32_t dev_pages = suffix.device.full_page_tokens / store_.PrefixGranularity();
            for (const std::size_t i : store_.MatchOrder()) {
                if (!store_.Groups()[i].Matcher().IsPrefixClosed()) continue;
                const std::int32_t blocks = dev_pages * store_.BlocksPerBoundary(static_cast<std::int32_t>(i));
                for (std::int32_t b = 0; b < blocks; ++b) {
                    visit_missing((*local.group_keys)[i][static_cast<std::size_t>(b)], b);
                }
            }
        }
        forEachStorageDependency(probe, *local.group_keys, suffix.device.full_page_tokens, visit_missing);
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
    return reserveStoragePrefix(prompt, hits, max_blocks, max_blocks, max_blocks, /*min_tokens=*/0, nullptr, nullptr);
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
    constexpr std::size_t kUnlimited = std::numeric_limits<std::size_t>::max();
    return reserveStoragePrefix(prompt, hits, kUnlimited, kUnlimited, kUnlimited, /*min_tokens=*/0, &budget, nullptr);
}

StorageReservation StorageQueries::ReserveDiskPrefix(const PromptPrefix& prompt, std::span<const CacheKey> hits,
                                                     DiskReadBudget budget) {
    FatalCheck(store_.DiskPool() != nullptr, "Disk prefix reservation requires a Disk pool");
    FatalCheck(budget.available_host_blocks <= budget.max_host_blocks,
               "available Disk Host credits must not exceed the full Host credit limit");
    return reserveStoragePrefix(prompt, hits, budget.available_host_blocks, budget.max_host_blocks,
                                budget.max_transfer_blocks, budget.min_tokens, nullptr, store_.DiskPool());
}

StorageReservation StorageQueries::reserveStoragePrefix(const PromptPrefix& prompt, std::span<const CacheKey> hits,
                                                        std::size_t available_host_blocks, std::size_t max_host_blocks,
                                                        std::size_t max_transfer_blocks, std::int32_t min_tokens,
                                                        HostLandingBudget* budget, const BlockPool* source_pool) {
    const std::unordered_set<CacheKey, CacheKeyHash> remote(hits.begin(), hits.end());
    // The Device-only probe: the reservation matches the Host suffix (Host and
    // remote) above its boundary again, under the same Host-suffix rule as
    // admission.
    const PreparedPrefixKeys keys = prober_.ResolvePreparedPrefixKeys(prompt);
    const auto& group_keys = *keys;
    const PrefixProbe::Tier device_only =
        prober_.ProbeTier(prompt, group_keys, store_.MatchOrder(), /*claim_partial=*/true);
    const std::int32_t floor_tokens = std::max(device_only.num_common_tokens, min_tokens);
    auto candidate = prompt;
    StorageReservation result;
    std::vector<WarmHostBlock> warm_blocks;
    std::vector<std::uint32_t> groups;
    std::vector<std::int32_t> buckets;
    const bool enforce_slru_prefix = store_.UsesSlru() && store_.HasPrefixClosedGroups();
    // When every group is prefix-closed (pure full-attention, no sliding
    // window or State checkpoint), the Device split `device_only.full_page_tokens`
    // is invariant across shorter candidate boundaries, so we can bound retries
    // directly from the remaining budget instead of stepping down one page at
    // a time.
    const bool fixed_closed_split =
        std::ranges::all_of(store_.Groups(), [](const CacheGroup& g) { return g.Matcher().IsPrefixClosed(); });
    std::size_t min_shortfall_host_blocks = 0;
    std::size_t probe_iterations = 0;
    const auto finish_empty = [&]() {
        StorageReservation empty;
        empty.min_shortfall_host_blocks = min_shortfall_host_blocks;
        empty.probe_iterations = probe_iterations;
        return empty;
    };
    while (candidate.max_tokens > floor_tokens) {
        ++probe_iterations;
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
            prober_.ProbeHostSuffix(candidate, group_keys, store_.MatchOrder(), floor_tokens, &remote, device_only);
        const PrefixProbe::Tier& probe = suffix.host;
        if (probe.num_common_tokens <= floor_tokens || (budget && probe.num_common_tokens != prompt.max_tokens))
            return finish_empty();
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
        // Protect local dependencies during allocation. Under Host SLRU with
        // prefix-closed groups, also pin resident Host closed ancestors below
        // the Device split (and in write-through, fetch any missing Host closed
        // ancestor from `remote`) so the read never lands an orphaned suffix.
        std::vector<WarmHostBlock> prefix_warm_blocks;
        if (enforce_slru_prefix && suffix.device.full_page_tokens > 0) {
            const std::int32_t dev_pages = suffix.device.full_page_tokens / store_.PrefixGranularity();
            const auto pin_resident_closed_key = [&](std::size_t g, const CacheKey& key) -> bool {
                auto ref = store_.AcquireHostCachedBlock(key);
                if (!ref) {
                    return false;
                }
                if (budget) {
                    const auto& cache_group = store_.Groups()[g];
                    const auto bucket = cache_group.Allocator().BucketOf(ref->Location());
                    if (!budget->Charge(static_cast<std::uint32_t>(g), bucket, cache_group.Spec().shard_count, &*ref)) {
                        unavailable = true;
                        return false;
                    }
                }
                prefix_warm_blocks.push_back({static_cast<std::uint32_t>(g), std::move(ref)});
                return true;
            };
            if (!store_.WritesBackEvictions()) {
                // Under write-through, strict Host prefix closure prevents any
                // ancestor below a pinned complete closed boundary from being
                // evicted from Host, so pinning only the deepest complete
                // resident boundary protects the entire prefix below it with
                // O(1) pins instead of pinning every prefix page.
                std::int32_t deepest_complete_page = -1;
                for (std::int32_t p = dev_pages - 1; p >= 0; --p) {
                    bool all_on_host = true;
                    for (const std::size_t i : store_.MatchOrder()) {
                        if (!store_.Groups()[i].Matcher().IsPrefixClosed()) continue;
                        const auto bpb =
                            static_cast<std::size_t>(store_.BlocksPerBoundary(static_cast<std::int32_t>(i)));
                        const auto page_base = static_cast<std::size_t>(p) * bpb;
                        for (std::size_t off = 0; off < bpb; ++off) {
                            const CacheKey& key = group_keys[i][page_base + off];
                            if (!store_.Groups()[i].Index().Contains(*store_.HostPool(), key)) {
                                all_on_host = false;
                                break;
                            }
                        }
                        if (!all_on_host) break;
                    }
                    if (all_on_host) {
                        deepest_complete_page = p;
                        break;
                    }
                }
                if (deepest_complete_page >= 0) {
                    for (const std::size_t i : store_.MatchOrder()) {
                        if (unavailable) break;
                        if (!store_.Groups()[i].Matcher().IsPrefixClosed()) continue;
                        const auto bpb =
                            static_cast<std::size_t>(store_.BlocksPerBoundary(static_cast<std::int32_t>(i)));
                        const auto page_base = static_cast<std::size_t>(deepest_complete_page) * bpb;
                        for (std::size_t off = 0; off < bpb; ++off) {
                            const CacheKey& key = group_keys[i][page_base + off];
                            if (!pin_resident_closed_key(i, key)) {
                                unavailable = true;
                                break;
                            }
                        }
                    }
                }
                for (std::int32_t p = deepest_complete_page + 1; p < dev_pages && !unavailable; ++p) {
                    for (const std::size_t i : store_.MatchOrder()) {
                        if (unavailable) break;
                        if (!store_.Groups()[i].Matcher().IsPrefixClosed()) continue;
                        const std::int32_t bpb = store_.BlocksPerBoundary(static_cast<std::int32_t>(i));
                        for (std::int32_t off = 0; off < bpb; ++off) {
                            const std::int32_t b = p * bpb + off;
                            const CacheKey& key = group_keys[i][static_cast<std::size_t>(b)];
                            if (!store_.Groups()[i].Index().Contains(*store_.HostPool(), key) &&
                                !remote.contains(key)) {
                                unavailable = true;
                                break;
                            }
                            pin(key, b);
                        }
                    }
                }
            } else {
                // Under write-back, Device-covered Host ancestors can be
                // evicted independently of Host children, so pin every resident
                // Host closed ancestor below the split and count those pins
                // against `max_blocks` below.
                for (const std::size_t i : store_.MatchOrder()) {
                    if (unavailable) break;
                    if (!store_.Groups()[i].Matcher().IsPrefixClosed()) continue;
                    const std::int32_t blocks = dev_pages * store_.BlocksPerBoundary(static_cast<std::int32_t>(i));
                    for (std::int32_t b = 0; b < blocks; ++b) {
                        const CacheKey& key = group_keys[i][static_cast<std::size_t>(b)];
                        pin_resident_closed_key(i, key);
                        if (unavailable) break;
                    }
                }
            }
        }
        if (unavailable) return finish_empty();
        const std::size_t prefix_host_pins = prefix_warm_blocks.size() + warm_blocks.size() + result.keys.size();
        const std::size_t prefix_transfer_keys = result.keys.size();
        const bool retry_probe_only = fixed_closed_split && !budget && prefix_host_pins >= available_host_blocks;
        if (fixed_closed_split && !budget) {
            if (prefix_host_pins >= max_host_blocks || prefix_transfer_keys > max_transfer_blocks) {
                return finish_empty();
            }
        }
        forEachStorageDependency(probe, group_keys, suffix.device.full_page_tokens, pin);
        if (unavailable) return finish_empty();
        if (probe.tail) {
            result.tail_prior =
                probe.full_page_tokens == 0
                    ? ContentHash{}
                    : ContentHash{prompt.prefix_hashes[probe.full_page_tokens / store_.PrefixGranularity() - 1]};
            result.tail = TailPublication{.tail_tokens = probe.tail->tail_tokens, .hash = probe.tail->hash};
        }
        if (result.keys.empty()) return finish_empty();
        const auto needed_host = result.keys.size() + warm_blocks.size() + prefix_warm_blocks.size();
        const auto transfer_rows = result.keys.size();
        if (budget && budget->retry) return finish_empty();
        if (needed_host > available_host_blocks && transfer_rows <= max_transfer_blocks) {
            if (min_shortfall_host_blocks == 0 || needed_host < min_shortfall_host_blocks) {
                min_shortfall_host_blocks = needed_host;
            }
            if (retry_probe_only && needed_host <= max_host_blocks) {
                return finish_empty();
            }
        }
        if (needed_host <= available_host_blocks && transfer_rows <= max_transfer_blocks) {
            auto allocation = host_.AcquireHostLanding(groups, buckets);
            if (allocation.stats.allocated == groups.size()) {
                result.num_tokens = probe.num_common_tokens;
                result.blocks = std::move(allocation.blocks);
                result.probe_iterations = probe_iterations;
                if (budget || enforce_slru_prefix) {
                    result.warm_host = std::move(warm_blocks);
                    result.warm_host.insert(result.warm_host.end(), std::make_move_iterator(prefix_warm_blocks.begin()),
                                            std::make_move_iterator(prefix_warm_blocks.end()));
                }
                return result;
            }
        }
        if (budget) {
            budget->retry = true;
            return finish_empty();
        }
        std::int32_t next_max_tokens = probe.num_common_tokens - 1;
        if (fixed_closed_split && !budget) {
            const std::int32_t gran = store_.PrefixGranularity();
            const std::int32_t split_pages = suffix.device.full_page_tokens / gran;
            const std::int32_t closed_bpb = store_.NumClosedBoundaryKeys(/*tail_tokens=*/0);
            // If held credits reduced `available_host_blocks` below the full
            // `max_host_blocks` limit and we have not yet confirmed whether an
            // extending boundary fits `max_host_blocks`, cap to `max_host_blocks`
            // first so we never jump past a retryable boundary.
            const bool need_retry_check =
                available_host_blocks < max_host_blocks &&
                (min_shortfall_host_blocks == 0 || min_shortfall_host_blocks > max_host_blocks);
            const std::size_t target_host_blocks = need_retry_check ? max_host_blocks : available_host_blocks;
            if (needed_host > target_host_blocks && closed_bpb > 0) {
                if (prefix_host_pins >= target_host_blocks) {
                    return finish_empty();
                }
                const std::size_t rem_host = target_host_blocks - prefix_host_pins;
                const auto bpb = static_cast<std::size_t>(closed_bpb);
                const std::size_t max_suffix_pages =
                    std::min(rem_host / bpb, static_cast<std::size_t>(probe.num_common_tokens / gran));
                const bool tail_can_fit = (rem_host % bpb) > 0;
                const std::int64_t capped_tokens =
                    (static_cast<std::int64_t>(split_pages) + static_cast<std::int64_t>(max_suffix_pages)) *
                        static_cast<std::int64_t>(gran) +
                    (tail_can_fit ? static_cast<std::int64_t>(gran) - 1 : 0);
                if (capped_tokens <= static_cast<std::int64_t>(floor_tokens)) {
                    return finish_empty();
                }
                if (capped_tokens < static_cast<std::int64_t>(next_max_tokens)) {
                    next_max_tokens = static_cast<std::int32_t>(capped_tokens);
                }
            }
            if (transfer_rows > max_transfer_blocks) {
                const std::int32_t full_pages = probe.full_page_tokens / gran;
                const std::int32_t num_full_suffix_pages = full_pages - split_pages;
                if (num_full_suffix_pages > 0) {
                    std::vector<std::size_t> page_transfers(static_cast<std::size_t>(num_full_suffix_pages), 0);
                    for (std::size_t k = prefix_transfer_keys; k < result.keys.size(); ++k) {
                        const std::int32_t bpb =
                            store_.BlocksPerBoundary(static_cast<std::int32_t>(result.keys[k].group_id));
                        const std::int32_t page = result.logical_blocks[k] / bpb;
                        if (page >= split_pages && page < full_pages) {
                            ++page_transfers[static_cast<std::size_t>(page - split_pages)];
                        }
                    }
                    std::size_t cum_transfers = prefix_transfer_keys;
                    for (std::size_t p = 0; p < page_transfers.size(); ++p) {
                        cum_transfers += page_transfers[p];
                        if (cum_transfers > max_transfer_blocks) {
                            const std::int64_t overflow_page =
                                static_cast<std::int64_t>(split_pages) + static_cast<std::int64_t>(p);
                            // Allow shorter published tails inside the first
                            // unaffordable page up to its last sub-page token.
                            const std::int64_t capped_tokens =
                                (overflow_page + 1) * static_cast<std::int64_t>(gran) - 1;
                            if (capped_tokens <= static_cast<std::int64_t>(floor_tokens)) {
                                return finish_empty();
                            }
                            if (capped_tokens < static_cast<std::int64_t>(next_max_tokens)) {
                                next_max_tokens = static_cast<std::int32_t>(capped_tokens);
                            }
                            break;
                        }
                    }
                }
            }
        }
        // Re-run the matcher; a window/state mask cannot be truncated safely.
        candidate.max_tokens = next_max_tokens;
        candidate.tail.reset();
    }
    return finish_empty();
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
