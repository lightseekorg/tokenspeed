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
constexpr std::uint8_t kDeviceBit = 1u << static_cast<std::size_t>(KvEventMedium::kDevice);
constexpr std::uint8_t kHostBit = 1u << static_cast<std::size_t>(KvEventMedium::kHost);
constexpr std::uint8_t kDiskBit = 1u << static_cast<std::size_t>(KvEventMedium::kDisk);
constexpr std::uint8_t kLowerMediaBits = static_cast<std::uint8_t>(kHostBit | kDiskBit);

std::uint8_t residentMask(const std::array<bool, kNumKvEventMedia>& resident) noexcept {
    std::uint8_t mask = 0;
    if (resident[static_cast<std::size_t>(KvEventMedium::kDevice)]) mask |= kDeviceBit;
    if (resident[static_cast<std::size_t>(KvEventMedium::kHost)]) mask |= kHostBit;
    if (resident[static_cast<std::size_t>(KvEventMedium::kDisk)]) mask |= kDiskBit;
    return mask;
}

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

// Moving std::deque<Node> allocates a replacement map in libstdc++ 13.
// NOLINTNEXTLINE(performance-noexcept-move-constructor)
KvEventPrefixView::KvEventPrefixView(KvEventPrefixView&& other) noexcept(false)
    : node_storage_{std::move(other.node_storage_)},
      free_nodes_{std::exchange(other.free_nodes_, nullptr)},
      nodes_{std::move(other.nodes_)},
      round_{std::exchange(other.round_, 0)},
      removed_candidates_{std::move(other.removed_candidates_)},
      updated_order_{std::move(other.updated_order_)},
      pending_{std::move(other.pending_)},
      visited_{std::move(other.visited_)},
      removed_{std::move(other.removed_)},
      stored_{std::move(other.stored_)},
      bucket_scratch_{std::move(other.bucket_scratch_)},
      bucket_counts_{std::move(other.bucket_counts_)} {}

KvEventPrefixView& KvEventPrefixView::operator=(KvEventPrefixView&& other) noexcept {
    if (this != &other) {
        nodes_ = FlatPointerIndex<Node*, std::uint64_t, NodeHashOf, HashU64>{nullptr};
        node_storage_ = std::move(other.node_storage_);
        other.node_storage_.clear();
        free_nodes_ = std::exchange(other.free_nodes_, nullptr);
        nodes_ = std::move(other.nodes_);
        round_ = std::exchange(other.round_, 0);
        removed_candidates_ = std::move(other.removed_candidates_);
        updated_order_ = std::move(other.updated_order_);
        pending_ = std::move(other.pending_);
        visited_ = std::move(other.visited_);
        removed_ = std::move(other.removed_);
        stored_ = std::move(other.stored_);
        bucket_scratch_ = std::move(other.bucket_scratch_);
        bucket_counts_ = std::move(other.bucket_counts_);
    }
    return *this;
}

KvEventPrefixView::Node* KvEventPrefixView::findOrCreateNode(std::uint64_t hash) {
    return nodes_
        .FindOrInsert(hash,
                      [this, hash]() -> Node* {
                          Node* node = nullptr;
                          if (free_nodes_ != nullptr) {
                              node = free_nodes_;
                              free_nodes_ = free_nodes_->next_free;
                              *node = Node{};
                          } else {
                              node = &node_storage_.emplace_back();
                          }
                          node->hash = hash;
                          return node;
                      })
        .first;
}

void KvEventPrefixView::linkChild(Node* parent, Node* child) noexcept {
    child->parent_ptr = parent;
    child->prev_sibling = nullptr;
    child->next_sibling = parent->first_child;
    if (parent->first_child != nullptr) {
        parent->first_child->prev_sibling = child;
    }
    parent->first_child = child;
}

void KvEventPrefixView::unlinkChild(Node* parent, Node* child) noexcept {
    if (child->prev_sibling != nullptr) {
        child->prev_sibling->next_sibling = child->next_sibling;
    } else {
        parent->first_child = child->next_sibling;
    }
    if (child->next_sibling != nullptr) {
        child->next_sibling->prev_sibling = child->prev_sibling;
    }
    child->parent_ptr = nullptr;
    child->prev_sibling = nullptr;
    child->next_sibling = nullptr;
}

void KvEventPrefixView::prune(std::uint64_t hash) {
    Node* node = nodes_.Find(hash);
    while (node != nullptr && !node->descriptor && node->first_child == nullptr) {
        Node* parent = node->parent_ptr;
        if (parent != nullptr) {
            unlinkChild(parent, node);
        }
        nodes_.ExtractObject(node->hash, *node);
        node->descriptor.reset();
        node->next_free = free_nodes_;
        free_nodes_ = node;
        node = parent;
    }
}

void KvEventPrefixView::sortPending(std::vector<PendingEvent>& events, bool descending) {
    if (events.size() <= 1) return;
    const auto sort_by_hash = [&](std::vector<PendingEvent>::iterator first, std::vector<PendingEvent>::iterator last) {
        if (descending) {
            std::sort(first, last, [](const PendingEvent& a, const PendingEvent& b) { return a.hash > b.hash; });
        } else {
            std::sort(first, last, [](const PendingEvent& a, const PendingEvent& b) { return a.hash < b.hash; });
        }
    };
    const auto sort_full = [&]() {
        if (descending) {
            std::sort(events.begin(), events.end(), [](const PendingEvent& a, const PendingEvent& b) {
                return std::tie(a.depth, a.medium, a.hash) > std::tie(b.depth, b.medium, b.hash);
            });
        } else {
            std::sort(events.begin(), events.end(), [](const PendingEvent& a, const PendingEvent& b) {
                return std::tie(a.depth, a.medium, a.hash) < std::tie(b.depth, b.medium, b.hash);
            });
        }
    };

    bool use_bucket_sort = false;
    std::int32_t min_depth = 0;
    std::size_t num_buckets = 0;
    if (events.size() > 64) {
        min_depth = events.front().depth;
        std::int32_t max_depth = min_depth;
        const std::uint8_t first_medium = events.front().medium;
        bool all_same_bucket = true;
        for (const PendingEvent& ev : events) {
            if (ev.depth < min_depth) min_depth = ev.depth;
            if (ev.depth > max_depth) max_depth = ev.depth;
            if (ev.depth != events.front().depth || ev.medium != first_medium) {
                all_same_bucket = false;
            }
        }
        if (all_same_bucket) {
            // Wide single-bucket batches (e.g. many independent roots at depth 0)
            // gain nothing from counting/scattering; sort by hash directly in place.
            sort_by_hash(events.begin(), events.end());
            return;
        }
        if (min_depth >= 0) {
            const std::int64_t depth_span =
                static_cast<std::int64_t>(max_depth) - static_cast<std::int64_t>(min_depth) + 1;
            const std::size_t max_buckets = events.size() <= (std::numeric_limits<std::size_t>::max() - 1) / 4
                                                ? events.size() * 4
                                                : (std::numeric_limits<std::size_t>::max() - 1);
            if (depth_span >= 1 && static_cast<std::uint64_t>(depth_span) <= max_buckets / kNumKvEventMedia) {
                num_buckets = static_cast<std::size_t>(depth_span) * kNumKvEventMedia;
                use_bucket_sort = true;
            }
        }
    }
    if (!use_bucket_sort) {
        sort_full();
        return;
    }
    bucket_counts_.assign(num_buckets + 1, 0);
    const auto bucket_of = [min_depth, num_buckets, descending](const PendingEvent& ev) noexcept -> std::size_t {
        const std::size_t asc =
            static_cast<std::size_t>(static_cast<std::int64_t>(ev.depth) - static_cast<std::int64_t>(min_depth)) *
                kNumKvEventMedia +
            ev.medium;
        return descending ? (num_buckets - 1 - asc) : asc;
    };
    for (const PendingEvent& ev : events) {
        ++bucket_counts_[bucket_of(ev) + 1];
    }
    std::size_t max_bucket_size = 0;
    std::size_t non_empty_buckets = 0;
    for (std::size_t b = 1; b <= num_buckets; ++b) {
        const std::size_t count = bucket_counts_[b];
        if (count > 0) {
            ++non_empty_buckets;
            if (count > max_bucket_size) max_bucket_size = count;
        }
    }
    if (non_empty_buckets <= 1) {
        sort_by_hash(events.begin(), events.end());
        return;
    }
    if (max_bucket_size > events.size() - events.size() / 4) {
        // Heavily skewed distribution where one bucket dominates: bypass
        // scratch allocation/scatter and sort in place.
        sort_full();
        return;
    }
    for (std::size_t b = 1; b <= num_buckets; ++b) {
        bucket_counts_[b] += bucket_counts_[b - 1];
    }
    bucket_scratch_.resize(events.size());
    for (const PendingEvent& ev : events) {
        const std::size_t b = bucket_of(ev);
        bucket_scratch_[bucket_counts_[b]++] = ev;
    }
    std::size_t begin = 0;
    for (std::size_t b = 0; b < num_buckets; ++b) {
        const std::size_t end = bucket_counts_[b];
        if (end - begin > 1) {
            sort_by_hash(bucket_scratch_.begin() + static_cast<std::ptrdiff_t>(begin),
                         bucket_scratch_.begin() + static_cast<std::ptrdiff_t>(end));
        }
        begin = end;
    }
    events.swap(bucket_scratch_);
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
    if (mutations.empty()) return {};
    // A wrapped generation must not alias one retained by a live node.
    if (round_ == std::numeric_limits<std::uint64_t>::max()) {
        for (Node& node : node_storage_) {
            node.updated_round = 0;
            node.visited_round = 0;
            node.updated_child_round = 0;
        }
        round_ = 0;
    }
    ++round_;
    removed_candidates_.clear();
    updated_order_.clear();
    pending_.clear();
    visited_.clear();
    removed_.clear();
    stored_.clear();
    if (mutations.size() > 64) {
        std::size_t store_count = 0;
        for (const auto& mutation : mutations) {
            if (mutation.stored) ++store_count;
        }
        if (store_count > 0) {
            // Each stored mutation can insert both its own node and an unseen
            // placeholder parent node via findOrCreateNode(parent_hash).
            const std::size_t current_size = nodes_.size();
            const std::size_t max_size = std::numeric_limits<std::size_t>::max();
            if (store_count <= max_size / 2 && current_size <= max_size - 2 * store_count) {
                nodes_.Reserve(current_size + 2 * store_count);
            }
        }
        updated_order_.reserve(mutations.size());
    }

    for (const auto& mutation : mutations) {
        const auto hash = mutation.block_hash;
        Node* node_ptr = nullptr;
        if (mutation.stored) {
            const auto& stored = *mutation.stored;
            if (stored.block_hash != hash) throw std::invalid_argument("event descriptor hash mismatch");
            if (stored.parent_block_hash == hash) {
                throw std::invalid_argument("a routing boundary cannot be its own parent");
            }
            const std::uint8_t mask = residentMask(mutation.resident);
            if (mask == 0) {
                throw std::invalid_argument("a stored routing boundary must be resident somewhere");
            }
            Node* node = findOrCreateNode(hash);
            if (node->registered && (node->has_parent != stored.parent_block_hash.has_value() ||
                                     (node->has_parent && node->parent_hash != *stored.parent_block_hash))) {
                throw std::invalid_argument("a routing boundary cannot change its parent");
            }
            if (!node->registered) {
                node->registered = true;
                node->has_parent = stored.parent_block_hash.has_value();
                if (node->has_parent) {
                    node->parent_hash = *stored.parent_block_hash;
                    Node* parent = findOrCreateNode(node->parent_hash);
                    linkChild(parent, node);
                }
            }
            node->descriptor = mutation.stored;
            node->resident_mask = mask;
            node_ptr = node;
        } else {
            Node* node = nodes_.Find(hash);
            if (node == nullptr) continue;
            node->descriptor.reset();
            node->resident_mask = 0;
            removed_candidates_.push_back(hash);
            node_ptr = node;
        }
        if (node_ptr->updated_round != round_) {
            node_ptr->updated_round = round_;
            updated_order_.push_back(node_ptr);
        }
    }

    // Start at mutated nodes whose immediate parent did not mutate. Link
    // mutated children onto their mutated parent via an intrusive per-round
    // list so unchanged-parent propagation still reaches them without a map.
    for (Node* node : updated_order_) {
        Node* parent = node->parent_ptr;
        if (parent != nullptr && parent->updated_round == round_) {
            if (parent->updated_child_round != round_) {
                parent->updated_child_round = round_;
                parent->first_updated_child = nullptr;
            }
            node->next_updated_sibling = parent->first_updated_child;
            parent->first_updated_child = node;
        } else {
            pending_.push_back(node);
        }
    }

    // Device requires a Device parent. Host and Disk accept a visible parent
    // on any tier, including a cross-tier prefix that leads to a Disk suffix.
    while (!pending_.empty()) {
        Node* node = pending_.back();
        pending_.pop_back();
        if constexpr (TrackStats) ++stats->visited_nodes;
        const Node* parent = node->parent_ptr;
        const std::uint8_t prev_visible = node->visible_mask;
        const std::int32_t prev_depth = node->depth;
        if (node->visited_round != round_) {
            node->visited_round = round_;
            node->was_visible_mask = prev_visible;
            node->was_depth = prev_depth;
            visited_.push_back(node);
        }
        const std::uint8_t dev_allowed =
            (parent == nullptr || (parent->visible_mask & kDeviceBit) != 0) ? kDeviceBit : 0;
        const std::uint8_t lower_allowed = (parent == nullptr || parent->visible_mask != 0) ? kLowerMediaBits : 0;
        const std::uint8_t next_visible =
            static_cast<std::uint8_t>(node->resident_mask & (dev_allowed | lower_allowed));
        node->visible_mask = next_visible;
        if (next_visible != 0) {
            node->depth = parent == nullptr ? 0 : parent->depth + 1;
        }
        const bool propagate_all = ((next_visible ^ prev_visible) & kDeviceBit) != 0 ||
                                   (next_visible != 0) != (prev_visible != 0) ||
                                   (next_visible != 0 && node->depth != prev_depth);
        if (propagate_all) {
            for (Node* child = node->first_child; child != nullptr; child = child->next_sibling) {
                pending_.push_back(child);
            }
        } else if (node->updated_child_round == round_) {
            for (Node* child = node->first_updated_child; child != nullptr; child = child->next_updated_sibling) {
                pending_.push_back(child);
            }
        }
    }

    // (depth, medium, hash): removals leaf-first, stores parent-first, so a
    // consumer always knows a stored boundary's parent on its medium.
    std::size_t token_count = 0;
    for (const Node* node : visited_) {
        const std::uint8_t diff = static_cast<std::uint8_t>(node->was_visible_mask ^ node->visible_mask);
        if (diff == 0) continue;
        for (std::size_t medium = 0; medium < kNumKvEventMedia; ++medium) {
            const std::uint8_t bit = static_cast<std::uint8_t>(1u << medium);
            if ((diff & bit) == 0) continue;
            if ((node->visible_mask & bit) != 0) {
                const KvEventDescriptor* descriptor = node->descriptor.get();
                stored_.push_back(PendingEvent{.depth = node->depth,
                                               .medium = static_cast<std::uint8_t>(medium),
                                               .hash = node->hash,
                                               .descriptor = descriptor});
                const auto count = descriptor->token_ids.size();
                if (count > std::numeric_limits<std::size_t>::max() - token_count) {
                    throw std::length_error("KV event token count overflows size_t");
                }
                token_count += count;
            } else {
                removed_.push_back(PendingEvent{.depth = node->was_depth,
                                                .medium = static_cast<std::uint8_t>(medium),
                                                .hash = node->hash,
                                                .descriptor = nullptr});
            }
        }
    }
    sortPending(removed_, /*descending=*/true);
    sortPending(stored_, /*descending=*/false);

    KvEventBatch result;
    const auto count = removed_.size() + stored_.size();
    result.Reserve(count, count, token_count);
    for (const PendingEvent& ev : removed_) {
        result.RemoveSingle(ev.hash, static_cast<KvEventMedium>(ev.medium));
    }
    for (const PendingEvent& ev : stored_) {
        const KvEventDescriptor& descriptor = *ev.descriptor;
        result.StoreSingle(descriptor.block_hash, descriptor.parent_block_hash, descriptor.token_ids,
                           descriptor.block_size, static_cast<KvEventMedium>(ev.medium));
    }
    // Release Node* and descriptor references from reused buffers before prune recycles nodes.
    updated_order_.clear();
    pending_.clear();
    visited_.clear();
    stored_.clear();
    removed_.clear();
    bucket_scratch_.clear();
    for (const auto hash : removed_candidates_) prune(hash);
    removed_candidates_.clear();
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
void KvEventBatch::StoreSingle(std::uint64_t hash, std::optional<std::uint64_t> parent,
                               std::span<const std::int32_t> tokens, std::int32_t block_size, KvEventMedium medium) {
    if (stored_.empty()) {
        hash_offsets_.push_back(0);
        token_offsets_.push_back(0);
    }
    stored_.push_back(1);
    media_.push_back(static_cast<std::uint8_t>(medium));
    has_parent_.push_back(parent.has_value());
    parents_.push_back(parent.value_or(0));
    block_sizes_.push_back(block_size);
    hashes_.push_back(hash);
    tokens_.insert(tokens_.end(), tokens.begin(), tokens.end());
    hash_offsets_.push_back(hashes_.size());
    token_offsets_.push_back(tokens_.size());
}
void KvEventBatch::Remove(std::span<const std::uint64_t> hashes, KvEventMedium medium) {
    Append(false, hashes, std::nullopt, {}, 0, medium);
}
void KvEventBatch::RemoveSingle(std::uint64_t hash, KvEventMedium medium) {
    if (stored_.empty()) {
        hash_offsets_.push_back(0);
        token_offsets_.push_back(0);
    }
    stored_.push_back(0);
    media_.push_back(static_cast<std::uint8_t>(medium));
    has_parent_.push_back(0);
    parents_.push_back(0);
    block_sizes_.push_back(0);
    hashes_.push_back(hash);
    hash_offsets_.push_back(hashes_.size());
    token_offsets_.push_back(tokens_.size());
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
