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

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <variant>
#include <vector>

#include "cache/prefix/flat_pointer_index.h"

namespace tokenspeed {

// The memory an event concerns: the GPU cache, the pinned Host cache (Host
// L2), or the Disk tier (docs/rfcs/0006-disk-tier.md). A consumer reading no
// medium takes the Device.
enum class KvEventMedium : std::uint8_t { kDevice = 0, kHost = 1, kDisk = 2 };
inline constexpr std::size_t kNumKvEventMedia = 3;

// Sentinel in KvEventBatch::GroupIndices() indicating an ungrouped (flat) event.
inline constexpr std::uint32_t kNoKvEventGroup = std::numeric_limits<std::uint32_t>::max();

// Canonical vLLM / SMG KV cache group attention spec kind.
enum class KvEventSpecKind : std::uint8_t {
    kNone = 0,
    kFullAttention = 1,
    kMlaAttention = 2,
    kSlidingWindow = 3,
    kSlidingWindowMla = 4,
    kMamba = 5,
};

inline constexpr bool KvEventSpecKindIsMain(KvEventSpecKind kind) noexcept {
    return kind == KvEventSpecKind::kFullAttention || kind == KvEventSpecKind::kMlaAttention;
}

// Dependency ordering rank across cache group kinds:
// Stored emits ascending (Main -> SlidingWindow -> Mamba);
// Removed emits descending (Mamba -> SlidingWindow -> Main).
inline constexpr std::uint8_t KvEventSpecKindRank(KvEventSpecKind kind) noexcept {
    switch (kind) {
        case KvEventSpecKind::kFullAttention:
        case KvEventSpecKind::kMlaAttention:
            return 0;
        case KvEventSpecKind::kSlidingWindow:
        case KvEventSpecKind::kSlidingWindowMla:
            return 1;
        case KvEventSpecKind::kMamba:
            return 2;
        case KvEventSpecKind::kNone:
            return 3;
    }
    return 3;
}

// Per-group metadata for opt-in per-group KV events.
struct KvEventGroupSpec {
    std::uint32_t group_idx{0};
    KvEventSpecKind spec_kind{KvEventSpecKind::kFullAttention};
    // Positive window size in tokens for sliding-window groups; 0 otherwise.
    std::uint32_t sliding_window{0};
};

struct KvBlockStoredEvent {
    std::vector<std::uint64_t> block_hashes;
    std::optional<std::uint64_t> parent_block_hash;
    std::vector<std::int32_t> token_ids;
    std::int32_t block_size;
    KvEventMedium medium{KvEventMedium::kDevice};
    std::optional<std::uint32_t> group_idx{};
    KvEventSpecKind spec_kind{KvEventSpecKind::kNone};
    std::optional<std::uint32_t> sliding_window{};
};

struct KvBlockRemovedEvent {
    std::vector<std::uint64_t> block_hashes;
    KvEventMedium medium{KvEventMedium::kDevice};
    std::optional<std::uint32_t> group_idx{};
};

using KvCacheEvent = std::variant<KvBlockStoredEvent, KvBlockRemovedEvent>;

// One immutable scheduler boundary. The scheduler and routing view share its
// descriptor; neither owns a second token/hash vector for the same boundary.
struct KvEventDescriptor {
    std::uint64_t block_hash;
    std::optional<std::uint64_t> parent_block_hash;
    std::vector<std::int32_t> token_ids;
    std::int32_t block_size;
};
using KvEventDescriptorRef = std::shared_ptr<const KvEventDescriptor>;

struct KvEventMutation {
    std::uint64_t block_hash;
    // Null means that this boundary is no longer publishable on any medium.
    KvEventDescriptorRef stored;
    // Where it is publishable: every routing history group caches it there.
    // At least one is set exactly when `stored` is set.
    std::array<bool, kNumKvEventMedia> resident{};
};

struct KvEventGroupMutation {
    std::uint64_t block_hash;
    // Null when this boundary is no longer resident in any group on any medium.
    KvEventDescriptorRef stored;
    // Exact prefix page index (0 for page 0, full_pages for a tail).
    std::int32_t depth{0};
    // Bit i is set when cache group i holds this boundary on that medium.
    std::array<std::uint64_t, kNumKvEventMedia> resident_bits{};
};

// An independent, owned snapshot. Offsets address contiguous columns, so moving
// a batch across the engine bridge never allocates per-event vectors. It holds
// no descriptor, cache block, request, or scheduler reference.
class KvEventBatch {
public:
    std::size_t Size() const noexcept { return stored_.size(); }
    bool Empty() const noexcept { return stored_.empty(); }
    bool HasGroupMetadata() const noexcept { return !group_indices_.empty(); }
    std::size_t ByteSize() const noexcept;
    void Reserve(std::size_t events, std::size_t hashes, std::size_t tokens);
    void ReserveWithGroups(std::size_t events, std::size_t hashes, std::size_t tokens);
    void Store(std::span<const std::uint64_t> hashes, std::optional<std::uint64_t> parent,
               std::span<const std::int32_t> tokens, std::int32_t block_size, KvEventMedium medium);
    void StoreGrouped(std::span<const std::uint64_t> hashes, std::optional<std::uint64_t> parent,
                      std::span<const std::int32_t> tokens, std::int32_t block_size, KvEventMedium medium,
                      std::uint32_t group_idx, KvEventSpecKind spec_kind, std::uint32_t sliding_window);
    void StoreSingle(std::uint64_t hash, std::optional<std::uint64_t> parent, std::span<const std::int32_t> tokens,
                     std::int32_t block_size, KvEventMedium medium);
    void StoreSingleGrouped(std::uint64_t hash, std::optional<std::uint64_t> parent,
                            std::span<const std::int32_t> tokens, std::int32_t block_size, KvEventMedium medium,
                            std::uint32_t group_idx, KvEventSpecKind spec_kind, std::uint32_t sliding_window);
    void Remove(std::span<const std::uint64_t> hashes, KvEventMedium medium);
    void RemoveGrouped(std::span<const std::uint64_t> hashes, KvEventMedium medium, std::uint32_t group_idx);
    void RemoveSingle(std::uint64_t hash, KvEventMedium medium);
    void RemoveSingleGrouped(std::uint64_t hash, KvEventMedium medium, std::uint32_t group_idx);
    // Compatibility at the Python/diagnostic boundary; the engine consumes
    // the columns directly. All event forms, including multi-hash events,
    // retain the existing wire representation.
    static KvEventBatch FromEvents(std::span<const KvCacheEvent> events);
    std::vector<KvCacheEvent> ToEvents() const;

    std::span<const std::uint8_t> Stored() const noexcept { return stored_; }
    std::span<const std::uint8_t> HasParent() const noexcept { return has_parent_; }
    std::span<const std::uint64_t> Parents() const noexcept { return parents_; }
    std::span<const std::int32_t> BlockSizes() const noexcept { return block_sizes_; }
    std::span<const std::size_t> HashOffsets() const noexcept { return hash_offsets_; }
    std::span<const std::size_t> TokenOffsets() const noexcept { return token_offsets_; }
    std::span<const std::uint64_t> Hashes() const noexcept { return hashes_; }
    std::span<const std::int32_t> Tokens() const noexcept { return tokens_; }
    // KvEventMedium values, one per event.
    std::span<const std::uint8_t> Media() const noexcept { return media_; }
    // Empty for flat batches; otherwise one entry per event (kNoKvEventGroup if ungrouped).
    std::span<const std::uint32_t> GroupIndices() const noexcept { return group_indices_; }
    // Empty for flat batches; otherwise KvEventSpecKind values, one per event.
    std::span<const std::uint8_t> SpecKinds() const noexcept { return spec_kinds_; }
    // Empty for flat batches; otherwise sliding window in tokens (0 when unset), one per event.
    std::span<const std::uint32_t> SlidingWindows() const noexcept { return sliding_windows_; }

private:
    void ensureGroupColumns(std::size_t prior_events);
    void Append(bool stored, std::span<const std::uint64_t> hashes, std::optional<std::uint64_t> parent,
                std::span<const std::int32_t> tokens, std::int32_t block_size, KvEventMedium medium,
                std::uint32_t group_idx, KvEventSpecKind spec_kind, std::uint32_t sliding_window);
    std::vector<std::uint8_t> stored_;
    std::vector<std::uint8_t> media_;
    std::vector<std::uint8_t> has_parent_;
    std::vector<std::uint64_t> parents_;
    std::vector<std::int32_t> block_sizes_;
    std::vector<std::size_t> hash_offsets_;
    std::vector<std::size_t> token_offsets_;
    std::vector<std::uint64_t> hashes_;
    std::vector<std::int32_t> tokens_;
    // Lazily populated only when a batch carries at least one grouped event.
    std::vector<std::uint32_t> group_indices_;
    std::vector<std::uint8_t> spec_kinds_;
    std::vector<std::uint32_t> sliding_windows_;
};

struct KvEventPrefixViewTestAccess;

// Projects per-boundary residency onto prefix-closed routing views, one per
// medium. A Device boundary is out when its parent is out on the Device, as
// before Host events existed. A Host or Disk boundary is out when its parent
// is out on any medium: under write-back the tiers hold complementary parts
// of a prefix, and a router continues a match into a lower tier from wherever
// the parent is. This owns only event metadata, never cache blocks or
// eviction decisions.
class KvEventPrefixView {
public:
    KvEventPrefixView() = default;
    KvEventPrefixView(const KvEventPrefixView&) = delete;
    KvEventPrefixView& operator=(const KvEventPrefixView&) = delete;
    // Moving std::deque<Node> allocates a replacement map in libstdc++ 13.
    KvEventPrefixView(KvEventPrefixView&& other) noexcept(false);
    KvEventPrefixView& operator=(KvEventPrefixView&& other) noexcept;

    // One ordering point: removals leaf-first, stores parent-first. Mutations
    // may arrive in any order, including children before missing parents.
    KvEventBatch ApplyMutations(std::span<const KvEventMutation> mutations);
    std::vector<KvCacheEvent> Apply(std::vector<KvCacheEvent> events);

private:
    friend struct KvEventPrefixViewTestAccess;

    struct ApplyStats {
        std::size_t visited_nodes{0};
    };
    template <bool TrackStats>
    KvEventBatch applyMutationsImpl(std::span<const KvEventMutation> mutations, ApplyStats* stats);

    struct Node {
        std::uint64_t hash{0};
        // Set while the boundary is resident on any medium.
        KvEventDescriptorRef descriptor;
        Node* parent_ptr{nullptr};
        Node* first_child{nullptr};
        Node* prev_sibling{nullptr};
        Node* next_sibling{nullptr};
        Node* next_free{nullptr};
        // Per-round intrusive singly-linked list of mutated children under this
        // node when both parent and child mutate in the same batch.
        Node* first_updated_child{nullptr};
        Node* next_updated_sibling{nullptr};
        std::uint64_t parent_hash{0};
        std::uint64_t updated_round{0};
        std::uint64_t visited_round{0};
        std::uint64_t updated_child_round{0};
        std::int32_t depth{0};
        std::int32_t was_depth{0};
        std::uint8_t resident_mask{0};
        std::uint8_t visible_mask{0};
        std::uint8_t was_visible_mask{0};
        bool registered{false};
        bool has_parent{false};
    };
    struct NodeHashOf {
        std::uint64_t operator()(const Node* node) const noexcept { return node->hash; }
    };
    struct HashU64 {
        // Already applies a 64-bit Murmur3 finalizer across all bits.
        struct is_avalanching {};
        std::size_t operator()(std::uint64_t key) const noexcept {
            key ^= key >> 33;
            key *= 0xff51afd7ed558ccdull;
            key ^= key >> 33;
            return static_cast<std::size_t>(key);
        }
    };
    static_assert(kIsAvalanchingHash<HashU64>);
    struct PendingEvent {
        std::int32_t depth{0};
        std::uint8_t medium{0};
        std::uint64_t hash{0};
        const KvEventDescriptor* descriptor{nullptr};
    };

    Node* findOrCreateNode(std::uint64_t hash);
    static void linkChild(Node* parent, Node* child) noexcept;
    static void unlinkChild(Node* parent, Node* child) noexcept;
    void prune(std::uint64_t hash);
    void sortPending(std::vector<PendingEvent>& events, bool descending);

    // Declared before `nodes_` so the index is destroyed before its nodes.
    std::deque<Node> node_storage_;
    Node* free_nodes_{nullptr};
    FlatPointerIndex<Node*, std::uint64_t, NodeHashOf, HashU64> nodes_{nullptr};
    std::uint64_t round_{0};
    // Reused scratch buffers avoid per-round hash tables and heap allocations.
    std::vector<std::uint64_t> removed_candidates_;
    std::vector<Node*> updated_order_;
    std::vector<Node*> pending_;
    std::vector<Node*> visited_;
    std::vector<PendingEvent> removed_;
    std::vector<PendingEvent> stored_;
    std::vector<PendingEvent> bucket_scratch_;
    std::vector<std::size_t> bucket_counts_;
};

// Per-cache-group routing visibility projection for opt-in hybrid / non-Full
// KV-cache events (`SchedulerConfig::per_group_events`).
//
// Main (`full_attention` / `mla_attention`) groups are strictly prefix-closed
// (Device requires a Device parent; Host/Disk accept any visible parent), so
// evicting a middle block withdraws its descendants and restoring it
// republishes them parent-first. When at least one main group exists, non-main
// groups (`sliding_window` / `mamba`) gate RAM (`Device`/`Host`) visibility on
// every main group holding the boundary visibly in RAM (`Device | Host`) and
// `Disk` visibility on any tier, keeping non-main residency in lockstep across
// ancestor hole evictions without suppressing sliding windows or sparse
// recurrent checkpoints. Layouts without a main group (`State`-only,
// `SWA`-only, `State+SWA`) project each group's physical residency by prefix
// depth, emitting `parent_block_hash = nullopt` when the parent is absent in
// that group and withdrawing/re-anchoring descendants cleanly across hole
// evictions and restores.
class PerGroupKvEventView {
public:
    explicit PerGroupKvEventView(std::span<const KvEventGroupSpec> groups);
    PerGroupKvEventView(const PerGroupKvEventView&) = delete;
    PerGroupKvEventView& operator=(const PerGroupKvEventView&) = delete;
    PerGroupKvEventView(PerGroupKvEventView&&) = delete;
    PerGroupKvEventView& operator=(PerGroupKvEventView&&) = delete;

    // One ordering point: removals leaf-first (non-main before main at each
    // depth), stores parent-first (main before non-main at each depth).
    KvEventBatch ApplyMutations(std::span<const KvEventGroupMutation> mutations);

private:
    static constexpr std::size_t kMaxGroups = 64;

    struct Node {
        std::uint64_t hash{0};
        // Set while the boundary is resident in any group on any medium.
        KvEventDescriptorRef descriptor;
        Node* parent_ptr{nullptr};
        Node* first_child{nullptr};
        Node* prev_sibling{nullptr};
        Node* next_sibling{nullptr};
        Node* next_free{nullptr};
        Node* first_updated_child{nullptr};
        Node* next_updated_sibling{nullptr};
        std::uint64_t parent_hash{0};
        std::uint64_t updated_round{0};
        std::uint64_t visited_round{0};
        std::uint64_t updated_child_round{0};
        std::int32_t depth{0};
        std::array<std::uint64_t, kNumKvEventMedia> resident_bits{};
        std::array<std::uint64_t, kNumKvEventMedia> visible_bits{};
        std::array<std::uint64_t, kNumKvEventMedia> was_visible_bits{};
        // Used when `main_mask_ == 0`: whether the published event on each
        // (group, medium) attached to `parent_ptr`, and transient per-round
        // re-anchor propagation bits when an ancestor detaches or reattaches.
        std::array<std::uint64_t, kNumKvEventMedia> with_parent_bits{};
        std::array<std::uint64_t, kNumKvEventMedia> was_with_parent_bits{};
        std::array<std::uint64_t, kNumKvEventMedia> reanchor_bits{};
        bool registered{false};
        bool has_parent{false};
    };
    struct NodeHashOf {
        std::uint64_t operator()(const Node* node) const noexcept { return node->hash; }
    };
    struct HashU64 {
        struct is_avalanching {};
        std::size_t operator()(std::uint64_t key) const noexcept {
            key ^= key >> 33;
            key *= 0xff51afd7ed558ccdull;
            key ^= key >> 33;
            return static_cast<std::size_t>(key);
        }
    };
    static_assert(kIsAvalanchingHash<HashU64>);
    struct PendingEvent {
        std::int32_t depth{0};
        std::uint8_t spec_rank{0};
        bool emit_parent{false};
        std::uint32_t group_idx{0};
        std::uint8_t medium{0};
        std::uint64_t hash{0};
        const KvEventDescriptor* descriptor{nullptr};
    };

    Node* findOrCreateNode(std::uint64_t hash);
    static void linkChild(Node* parent, Node* child) noexcept;
    static void unlinkChild(Node* parent, Node* child) noexcept;
    void prune(std::uint64_t hash);

    std::array<KvEventGroupSpec, kMaxGroups> group_specs_{};
    std::uint64_t main_mask_{0};
    std::uint64_t non_main_mask_{0};
    std::uint64_t active_mask_{0};
    // Declared before `nodes_` so the index is destroyed before its nodes.
    std::deque<Node> node_storage_;
    Node* free_nodes_{nullptr};
    FlatPointerIndex<Node*, std::uint64_t, NodeHashOf, HashU64> nodes_{nullptr};
    std::uint64_t round_{0};
    std::vector<std::uint64_t> removed_candidates_;
    std::vector<Node*> updated_order_;
    std::vector<Node*> pending_;
    std::vector<Node*> visited_;
    std::vector<PendingEvent> removed_;
    std::vector<PendingEvent> stored_;
};

std::uint64_t HashKvBlock(std::span<const std::int32_t> token_ids, std::optional<std::uint64_t> parent_hash);

}  // namespace tokenspeed
