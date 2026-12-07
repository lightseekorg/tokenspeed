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

#include "scheduler/kv_cache_events.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace tokenspeed {
namespace {

constexpr std::uint64_t kFnvOffsetBasis = 14695981039346656037ull;
constexpr std::uint64_t kFnvPrime = 1099511628211ull;

void MixByte(std::uint64_t& hash, std::uint8_t byte) {
    hash ^= byte;
    hash *= kFnvPrime;
}

void MixUint64(std::uint64_t& hash, std::uint64_t value) {
    for (std::size_t i = 0; i < sizeof(value); ++i) {
        MixByte(hash, static_cast<std::uint8_t>((value >> (i * 8)) & 0xffu));
    }
}

void MixInt32(std::uint64_t& hash, std::int32_t value) {
    const auto raw = static_cast<std::uint32_t>(value);
    for (std::size_t i = 0; i < sizeof(raw); ++i) {
        MixByte(hash, static_cast<std::uint8_t>((raw >> (i * 8)) & 0xffu));
    }
}

}  // namespace

std::uint64_t HashKvBlock(std::span<const std::int32_t> token_ids, std::optional<std::uint64_t> parent_hash) {
    std::uint64_t hash = kFnvOffsetBasis;
    MixByte(hash, parent_hash.has_value() ? 1 : 0);
    if (parent_hash.has_value()) {
        MixUint64(hash, *parent_hash);
    }
    MixUint64(hash, static_cast<std::uint64_t>(token_ids.size()));
    for (std::int32_t token_id : token_ids) {
        MixInt32(hash, token_id);
    }
    return hash;
}

void KvEventPrefixView::Prune(std::uint64_t hash) {
    while (true) {
        const auto it = nodes_.find(hash);
        if (it == nodes_.end() || it->second.descriptor || !it->second.children.empty()) return;
        const auto parent = it->second.parent;
        nodes_.erase(it);
        if (!parent) return;
        nodes_.at(*parent).children.erase(hash);
        hash = *parent;
    }
}

std::vector<KvCacheEvent> KvEventPrefixView::Apply(std::vector<KvCacheEvent> events) {
    std::vector<KvEventMutation> mutations;
    mutations.reserve(events.size());
    for (auto& event : events) {
        if (auto* stored = std::get_if<KvBlockStoredEvent>(&event)) {
            if (stored->block_hashes.size() != 1) {
                throw std::invalid_argument("routing residency events must describe one boundary");
            }
            const auto hash = stored->block_hashes.front();
            if (stored->medium != KvEventMedium::kDevice) {
                throw std::invalid_argument("routing residency events describe the Device");
            }
            mutations.push_back({.block_hash = hash,
                                 .stored = std::make_shared<const KvEventDescriptor>(
                                     KvEventDescriptor{.block_hash = hash,
                                                       .parent_block_hash = stored->parent_block_hash,
                                                       .token_ids = std::move(stored->token_ids),
                                                       .block_size = stored->block_size}),
                                 .resident = {true, false}});
        } else {
            for (const auto hash : std::get<KvBlockRemovedEvent>(event).block_hashes) {
                mutations.push_back({.block_hash = hash, .stored = {}, .resident = {}});
            }
        }
    }
    return ApplyMutations(mutations).ToEvents();
}

KvEventBatch KvEventPrefixView::ApplyMutations(std::span<const KvEventMutation> mutations) {
    return applyMutationsImpl<false>(mutations, nullptr);
}

KvEventBatch KvEventPrefixView::applyMutationsForTest(std::span<const KvEventMutation> mutations, ApplyStats& stats) {
    stats = {};
    return applyMutationsImpl<true>(mutations, &stats);
}

template <bool TrackStats>
KvEventBatch KvEventPrefixView::applyMutationsImpl(std::span<const KvEventMutation> mutations, ApplyStats* stats) {
    std::vector<std::uint64_t> removed_candidates;
    std::vector<std::uint64_t> updated_order;
    std::unordered_set<std::uint64_t> updated_set;
    updated_order.reserve(mutations.size());
    updated_set.reserve(mutations.size());
    for (const auto& mutation : mutations) {
        const auto hash = mutation.block_hash;
        if (mutation.stored) {
            const auto& stored = *mutation.stored;
            if (stored.block_hash != hash) throw std::invalid_argument("event descriptor hash mismatch");
            auto& node = nodes_[hash];
            if (node.registered && node.parent != stored.parent_block_hash) {
                throw std::invalid_argument("a routing boundary cannot change its parent");
            }
            if (mutation.resident == std::array<bool, kNumKvEventMedia>{}) {
                throw std::invalid_argument("a stored routing boundary must be resident somewhere");
            }
            node.parent = stored.parent_block_hash;
            node.registered = true;
            if (node.parent) nodes_[*node.parent].children.insert(hash);
            node.descriptor = mutation.stored;
            node.resident = mutation.resident;
        } else {
            const auto it = nodes_.find(hash);
            if (it == nodes_.end()) continue;
            it->second.descriptor.reset();
            it->second.resident = {};
            removed_candidates.push_back(hash);
        }
        if (updated_set.insert(hash).second) updated_order.push_back(hash);
    }
    // Start at mutated nodes whose immediate parent did not mutate. A
    // visibility change can reach one of these nodes again through an
    // unchanged parent, so emit only the net change after propagation.
    std::unordered_map<std::uint64_t, std::vector<std::uint64_t>> updated_children;
    std::vector<std::uint64_t> pending;
    for (const auto hash : updated_order) {
        const auto parent = nodes_.at(hash).parent;
        if (parent && updated_set.contains(*parent)) {
            updated_children[*parent].push_back(hash);
        } else {
            pending.push_back(hash);
        }
    }

    // Device requires a Device parent. Host and Disk accept a visible parent
    // on any tier, including a cross-tier prefix that leads to a Disk suffix.
    constexpr auto kDevice = static_cast<std::size_t>(KvEventMedium::kDevice);
    constexpr auto kHost = static_cast<std::size_t>(KvEventMedium::kHost);
    constexpr auto kDisk = static_cast<std::size_t>(KvEventMedium::kDisk);
    const auto visible_anywhere = [](const auto& visible) { return std::ranges::any_of(visible, std::identity{}); };
    std::unordered_map<std::uint64_t, std::pair<std::array<bool, kNumKvEventMedia>, std::int32_t>> initial_state;
    while (!pending.empty()) {
        const auto hash = pending.back();
        pending.pop_back();
        if constexpr (TrackStats) ++stats->visited_nodes;
        auto& node = nodes_.at(hash);
        const Node* parent = node.parent ? &nodes_.at(*node.parent) : nullptr;
        const bool parent_visible = parent == nullptr || visible_anywhere(parent->visible);
        const auto prev_visible = node.visible;
        const auto prev_depth = node.depth;
        initial_state.try_emplace(hash, prev_visible, prev_depth);
        node.visible = {
            node.resident[kDevice] && (parent == nullptr || parent->visible[kDevice]),
            node.resident[kHost] && parent_visible,
            node.resident[kDisk] && parent_visible,
        };
        if (visible_anywhere(node.visible)) {
            node.depth = parent == nullptr ? 0 : parent->depth + 1;
        }
        const bool propagate_all = node.visible[kDevice] != prev_visible[kDevice] ||
                                   visible_anywhere(node.visible) != visible_anywhere(prev_visible) ||
                                   (visible_anywhere(node.visible) && node.depth != prev_depth);
        if (propagate_all) {
            pending.insert(pending.end(), node.children.begin(), node.children.end());
        } else if (const auto children = updated_children.find(hash); children != updated_children.end()) {
            pending.insert(pending.end(), children->second.begin(), children->second.end());
        }
    }
    std::vector<std::tuple<std::int32_t, std::uint8_t, std::uint64_t>> removed, stored;
    std::size_t token_count = 0;
    for (const auto& [hash, state] : initial_state) {
        const auto& [was_visible, was_depth] = state;
        const auto& node = nodes_.at(hash);
        for (std::size_t medium = 0; medium < kNumKvEventMedia; ++medium) {
            if (was_visible[medium] == node.visible[medium]) continue;
            if (node.visible[medium]) {
                stored.emplace_back(node.depth, static_cast<std::uint8_t>(medium), hash);
                const auto count = node.descriptor->token_ids.size();
                if (count > std::numeric_limits<std::size_t>::max() - token_count) {
                    throw std::length_error("KV event token count overflows size_t");
                }
                token_count += count;
            } else {
                removed.emplace_back(was_depth, static_cast<std::uint8_t>(medium), hash);
            }
        }
    }
    // Removals are leaf-first and stores are parent-first.
    std::sort(removed.begin(), removed.end(), std::greater<>());
    std::sort(stored.begin(), stored.end());
    KvEventBatch result;
    const auto count = removed.size() + stored.size();
    result.Reserve(count, count, token_count);
    for (const auto& [depth, medium, hash] : removed) {
        result.Remove(std::span{&hash, 1}, static_cast<KvEventMedium>(medium));
    }
    for (const auto& [depth, medium, hash] : stored) {
        const auto& descriptor = *nodes_.at(hash).descriptor;
        result.Store(std::span{&descriptor.block_hash, 1}, descriptor.parent_block_hash, descriptor.token_ids,
                     descriptor.block_size, static_cast<KvEventMedium>(medium));
    }
    for (const auto hash : removed_candidates) Prune(hash);
    return result;
}

void KvEventBatch::Reserve(std::size_t events, std::size_t hashes, std::size_t tokens) {
    if (events == 0) return;
    if (events == std::numeric_limits<std::size_t>::max()) throw std::length_error("too many KV events");
    stored_.reserve(events);
    media_.reserve(events);
    has_parent_.reserve(events);
    parents_.reserve(events);
    block_sizes_.reserve(events);
    hash_offsets_.reserve(events + 1);
    token_offsets_.reserve(events + 1);
    hashes_.reserve(hashes);
    tokens_.reserve(tokens);
}

void KvEventBatch::Append(bool stored, std::span<const std::uint64_t> hashes, std::optional<std::uint64_t> parent,
                          std::span<const std::int32_t> tokens, std::int32_t block_size, KvEventMedium medium) {
    if (stored_.empty()) {
        hash_offsets_.push_back(0);
        token_offsets_.push_back(0);
    }
    stored_.push_back(stored);
    media_.push_back(static_cast<std::uint8_t>(medium));
    has_parent_.push_back(parent.has_value());
    parents_.push_back(parent.value_or(0));
    block_sizes_.push_back(block_size);
    hashes_.insert(hashes_.end(), hashes.begin(), hashes.end());
    tokens_.insert(tokens_.end(), tokens.begin(), tokens.end());
    hash_offsets_.push_back(hashes_.size());
    token_offsets_.push_back(tokens_.size());
}

void KvEventBatch::Store(std::span<const std::uint64_t> hashes, std::optional<std::uint64_t> parent,
                         std::span<const std::int32_t> tokens, std::int32_t block_size, KvEventMedium medium) {
    Append(true, hashes, parent, tokens, block_size, medium);
}
void KvEventBatch::Remove(std::span<const std::uint64_t> hashes, KvEventMedium medium) {
    Append(false, hashes, std::nullopt, {}, 0, medium);
}

std::size_t KvEventBatch::ByteSize() const noexcept {
    return stored_.size() * sizeof(std::uint8_t) + media_.size() * sizeof(std::uint8_t) +
           has_parent_.size() * sizeof(std::uint8_t) + parents_.size() * sizeof(std::uint64_t) +
           block_sizes_.size() * sizeof(std::int32_t) + hash_offsets_.size() * sizeof(std::size_t) +
           token_offsets_.size() * sizeof(std::size_t) + hashes_.size() * sizeof(std::uint64_t) +
           tokens_.size() * sizeof(std::int32_t);
}

KvEventBatch KvEventBatch::FromEvents(std::span<const KvCacheEvent> events) {
    KvEventBatch result;
    for (const auto& event : events) {
        if (const auto* stored = std::get_if<KvBlockStoredEvent>(&event)) {
            result.Store(stored->block_hashes, stored->parent_block_hash, stored->token_ids, stored->block_size,
                         stored->medium);
        } else {
            const auto& removed = std::get<KvBlockRemovedEvent>(event);
            result.Remove(removed.block_hashes, removed.medium);
        }
    }
    return result;
}

std::vector<KvCacheEvent> KvEventBatch::ToEvents() const {
    std::vector<KvCacheEvent> result;
    result.reserve(Size());
    for (std::size_t i = 0; i < Size(); ++i) {
        std::vector<std::uint64_t> hashes(hashes_.begin() + hash_offsets_[i], hashes_.begin() + hash_offsets_[i + 1]);
        if (stored_[i]) {
            result.emplace_back(KvBlockStoredEvent{
                .block_hashes = std::move(hashes),
                .parent_block_hash = has_parent_[i] ? std::optional{parents_[i]} : std::nullopt,
                .token_ids = {tokens_.begin() + token_offsets_[i], tokens_.begin() + token_offsets_[i + 1]},
                .block_size = block_sizes_[i],
                .medium = static_cast<KvEventMedium>(media_[i])});
        } else {
            result.emplace_back(KvBlockRemovedEvent{.block_hashes = std::move(hashes),
                                                    .medium = static_cast<KvEventMedium>(media_[i])});
        }
    }
    return result;
}

}  // namespace tokenspeed
