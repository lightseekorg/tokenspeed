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

#include "cache/core/checkpoint_lifecycle.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "cache/core/block_table.h"
#include "cache/core/cache_config.h"
#include "cache/core/content_hash.h"
#include "utils.h"

namespace tokenspeed {

// Where a published boundary came from: an interior chunk end or decode
// step (kChunk), or a point the owner stopped at -- prompt end, finish,
// retraction, a junction cut (kEndpoint). Eviction ranks an unproven kChunk
// boundary of a non-closed group behind the rest. The declaration order
// ranks the kinds: a block republished at a later point keeps the higher one.
enum class CacheBoundaryKind { kChunk, kEndpoint };

// The tiers a prefix cache entry lives on: Device L1, Host L2 and the local
// SSD (docs/rfcs/0006-disk-tier.md), which feeds only Host.
enum class CacheTier { kDevice, kHost, kDisk };
inline constexpr std::size_t kNumCacheTiers = 3;

// Peer prefix sharing pairs holder pages and reader destinations by
// (group_id, slot). A State group's checkpoint fills the reader's live slot, 1.
inline constexpr std::int32_t kPeerStateSlot = 1;

// Physical releases since pool construction, independent of cache identity.
// Dropping one reference does not release a slot until its last owner leaves.
struct CacheReleaseStats {
    std::uint32_t group_id;
    CacheTier tier;
    std::uint64_t child_slots;
    std::uint64_t parents;
};

// The most new-request admissions an aged State checkpoint may rank behind
// (SchedulerConfig::checkpoint_retention_requests).
inline constexpr std::int64_t kMaxCheckpointRetentionRequests{std::int64_t{1} << 20};
// Checkpoint distances from here on rank alike (CheckpointTree).
inline constexpr std::int32_t kMaxCheckpointDistance{5};

using CacheNamespaceId = std::uint32_t;

inline constexpr CacheNamespaceId kDefaultCacheNamespaceId = 0;

struct CacheKey {
    CacheNamespaceId namespace_id{kDefaultCacheNamespaceId};
    std::uint32_t group_id{0};
    ContentHash content_hash{};
    // Ordinal of this group's page within the enclosing prefix page (the
    // prefix_granularity-token span covered by one content hash), NOT a
    // token/byte offset inside a page.
    std::int32_t page_offset{0};

    bool operator==(const CacheKey&) const noexcept = default;
};

struct CacheKeyHash {
    // Mixes the full 64-bit string hash of the SHA-256 content_hash into every bit.
    struct is_avalanching {};
    // Hashing the content digest is not a cheap integer operation. Without
    // noexcept, libstdc++ retains each node's hash instead of recomputing it
    // while traversing a bucket or erasing an entry.
    std::size_t operator()(const CacheKey& key) const {
        std::size_t hash = std::hash<CacheNamespaceId>{}(key.namespace_id);
        const std::size_t group_hash = std::hash<std::uint32_t>{}(key.group_id);
        hash ^= group_hash + 0x9e3779b9U + (hash << 6U) + (hash >> 2U);
        const std::size_t content_hash = std::hash<ContentHash>{}(key.content_hash);
        hash ^= content_hash + 0x9e3779b9U + (hash << 6U) + (hash >> 2U);
        const std::size_t offset_hash = std::hash<std::int32_t>{}(key.page_offset);
        return hash ^ (offset_hash + 0x9e3779b9U + (hash << 6U) + (hash >> 2U));
    }
};

// Immutable keys expanded for one prompt and one coordinator's group geometry.
// These carry no residency or ownership information; every retry still probes
// the current cache indexes. Sharing keeps a pending probe valid when its
// request drops the prepared keys after successful admission. A replayable
// group, which is never matched, has none.
using PreparedPrefixKeys = std::shared_ptr<const std::vector<std::vector<CacheKey>>>;

struct CacheGroupSpec {
    AttnKind attn_kind{AttnKind::kFull};
    // Only kSlidingWindow uses this value.
    std::int32_t sliding_window{0};
    // kSlidingWindow only: leading tokens that stay resident beside the
    // window (CacheGroupConfig::sink_tokens); 0 without a sink.
    std::int32_t sink_tokens{0};
    // A kSlidingWindow group regenerated by bounded replay
    // (CacheGroupConfig::replayable): the coordinator keeps it out of prefix
    // matching and publication, and the scheduler re-feeds its sliding_window
    // before a prefix hit. False is an ordinary cached window.
    bool replayable{false};
    // Number of this group's virtual CacheBlocks per LCM block (physical
    // packing times shard_count). It affects placement only, not the
    // scheduler-wide prefix granularity.
    std::int32_t cache_blocks_per_lcm_block{1};
    // Tokens represented by one CacheBlock of a History group: a positive
    // divisor of the coordinator-wide prefix granularity. A State group has
    // no token span (its two slots hold whole recurrent states) and carries 0.
    std::int32_t block_granularity{0};
    // Cyclic owners of the virtual blocks; must divide cache_blocks_per_lcm_block.
    std::int32_t shard_count{1};
    // State checkpoints may only be reused/published at multiples of this
    // token count and must be produced by prefill. 1 preserves arbitrary
    // natural checkpoints, including decode endpoints. No row span.
    std::int32_t checkpoint_granularity{1};
    // Usable blocks of the L1 mapped host pool excluding null block 0, or 0
    // for shared LCM placement.
    std::int32_t l1_mapped_host_blocks{0};
};

// How a group's table grows in one admission. The two shapes use different
// reference frames, which is why they are two types rather than one count.
//
// DenseGrowth appends to the table's current fill: num_tokens more tokens
// beyond what the table already holds, relative to its available capacity.
struct DenseGrowth {
    std::int32_t num_tokens{0};

    bool operator==(const DenseGrowth&) const noexcept = default;
};

// SparseSuffix is absolute in token space: the table's logical length becomes
// the blocks covering extent_tokens, but only slots from first_block on are
// materialized alongside the leading head_blocks; the gap stays null, preserving absolute slot
// positions. Decode-side PD lands the peer's retained sliding tail this way;
// a replayable group is regenerated from the replay window's first token.
struct SparseSuffix {
    std::int32_t extent_tokens{0};
    std::int32_t first_block{0};
    // Leading slots retained beside the suffix (attention sink); overlap is counted once.
    std::int32_t head_blocks{0};

    bool operator==(const SparseSuffix&) const noexcept = default;
};

// A State group's table is two slots with fixed roles: slot 0 the checkpoint
// the next forward reads (null when starting from the zero state or evolving
// slot 1 in place), slot 1 the live block it writes. A forward reads slot 0
// when it holds a block and slot 1 otherwise (or the zero state when the
// request has no history), and always writes slot 1. Steady-state execution
// (cold-start prefill, non-publishing intermediate prefill chunks, and
// decode) holds only one block (slot 1); slot 0 is populated transiently when
// resuming a prefix hit or rotating to publish a checkpoint, and a rotation
// degrades to kRelease (skipping State publication) when the pool has no
// spare block. Each admission names the step the table takes.
struct StateStep {
    enum class Kind {
        // A first local/peer prefill chunk, a chunk end publishing a State
        // checkpoint, or the fused role's first decode publishing its prompt
        // end: slot 0 is released (the index keeps it when published), slot 1
        // moves to slot 0, and a fresh block becomes slot 1. On an empty table
        // slot 0 is the claimed/loaded checkpoint or null (cold start from the
        // zero state) and slot 1 is fresh.
        kRotate,
        // A non-publishing intermediate prefill chunk, a later decode step, or
        // a step whose optional State publication was skipped for capacity:
        // slot 0 is released and slot 1 is written in place.
        kRelease,
        // Nothing moves: the D role's first decode reads what landed or was
        // claimed; a restore rebuilt the shape already.
        kKeep,
        // The D role's remote landing, on an empty table: slot 0 the claimed
        // prompt-end checkpoint or null (nothing here reads a zero state),
        // slot 1 a fresh block the peer's transfer fills whole, so it is not
        // listed for zeroing (a claimed checkpoint is copied into it instead).
        kLand,
    };
    Kind kind{Kind::kKeep};
    // A prefill chunk (kRotate or kRelease) that also writes the state at a
    // page boundary inside it (SchedulerConfig::state_checkpoint_in_forward):
    // one more fresh block, held outside the two-slot table until the
    // request's next publication point publishes it
    // (AdmissionResult::state_checkpoint_blocks).
    bool checkpoint{false};

    bool operator==(const StateStep&) const noexcept = default;
};

using GroupExtent = std::variant<DenseGrowth, SparseSuffix, StateStep>;

// Per-group capacity a request asks for in one admission: what this group
// needs beyond what its table already holds. reserve_tokens is room beyond
// the extent, held for the round after, under either growth shape. The
// request owns table.
struct GroupDemand {
    BlockTable* table{nullptr};
    GroupExtent extent{DenseGrowth{}};
    std::int32_t reserve_tokens{0};
    // The D role's remote landing: the peer's transfer fills this group's
    // blocks whole up to this absolute token count (the prompt end), so a
    // fresh block of a DenseGrowth that ends at or below it is left out of
    // AdmissionResult::new_page_ids like a copy destination. The block
    // holding the prompt end when it is not block-aligned, and the reserve
    // blocks beyond, are zeroed as usual. 0 everywhere else.
    std::int32_t landed_tokens{0};
};

// A publication point that is not page-aligned: the partial page holding rows
// [kP, T) of the request's tokens, published under hash@T so a later prompt
// sharing exactly those tokens resumes at T instead of at kP.
struct TailPublication {
    // T mod prefix_granularity, in (0, P).
    std::int32_t tail_tokens{0};
    // HashPrefixPage(tokens[kP, T), prior) with prior = the chain hash of
    // page k - 1 (prefix_hashes.back(), or "" for k = 0).
    ContentHash hash{};

    bool operator==(const TailPublication&) const = default;
};

// What the owner of a published partial page does with its blocks of that
// page after the publication.
enum class OwnerTail {
    // The frontier is final (finish, retraction): the blocks are published in
    // place.
    kFinal,
    // The owner keeps writing past the point (a prompt end followed by
    // decode): its blocks are registered without taking another request's
    // canonical block into the table, and the admission moves off every one
    // it registered into the copy-in block the request holds for its slot,
    // copying the published bytes into it.
    kCopiedIn,
    // The owner keeps writing past a point whose KV is cached already (a
    // chunk end cut at a junction): its blocks stay unpublished, and only the
    // State groups publish, under the tail's hash.
    kKept,
};

// What a request completed since the coordinator last saw it, ready to
// publish. prefix_hashes is the request's cumulative completed prefix-page
// history; the pages from first_new_prefix_page on are the new ones. The
// struct exists only when there is something to publish: a non-empty page
// range, a tail, or a state checkpoint. The request owns the storage behind
// the spans.
struct CheckpointPublication {
    // The completed tokens, which order checkpoints inside a page.
    std::span<const std::int32_t> tokens{};
    std::span<const std::string> prefix_hashes{};
    std::int32_t first_new_prefix_page{0};
    // The partial page at this publication point, absent when the point is
    // page-aligned (T = prefix_hashes.size() * P).
    std::optional<TailPublication> tail{};
    // What the owner does with its blocks of the tail. Only an admission may
    // publish anything but kFinal: the copy-in spends blocks the request
    // holds (CacheCoordinator::Admit).
    OwnerTail owner_tail{OwnerTail::kFinal};
    // A transfer still reads the original physical pages: publish references
    // through a copy, without redirecting the owner to canonical blocks.
    bool preserve_source_blocks{false};
    // This point is a natural checkpoint of the recurrent state (prompt end,
    // finish, retraction, a junction-cut chunk end): every State group
    // publishes the block the forward that ended here wrote (state_slot)
    // under the point's hash (the chain hash when aligned, the tail hash
    // otherwise). Ordinary chunk ends and decode steps publish no state.
    bool publish_state{false};
    // The State slot holding that block: slot 1, unless the first decode
    // rotated it into slot 0 and kept no token, having run as a padding row
    // behind a finish at the prompt end (CacheProgress::prompt_end_rotated).
    std::int32_t state_slot{1};
    // An in-forward State checkpoint an earlier forward wrote at the page
    // boundary prefix_hashes[state_checkpoint_pages - 1]: every State group
    // publishes its block from state_checkpoint_blocks (indexed by group, null
    // elsewhere) under that page's chain hash, and a sliding window published
    // behind that boundary is an endpoint's regardless of boundary_kind. Zero
    // pages means none.
    std::int32_t state_checkpoint_pages{0};
    std::span<CacheBlockRef> state_checkpoint_blocks{};
    std::shared_ptr<CheckpointLifecycle> checkpoint_lifecycle;
    // Which kind of boundary the publication ends on (eviction provenance).
    CacheBoundaryKind boundary_kind{CacheBoundaryKind::kChunk};
    // Prefill streams newly published history and state to Host. Decode
    // leaves this false; only sliding windows keep streaming.
    bool stream_completed_to_host{false};
};

// Existing runtime/cache adapter. The descriptor contains completed views;
// neither constructing it nor submitting it performs producer computation.
using CompletedPages = CheckpointPublication;

// Per-request facts about the past that ride along with one admission:
// what the request has computed since the coordinator's previous transaction
// for it. Publication and retention consume this; capacity planning consumes
// the per-group GroupDemand. Publication happens inside the admission rather
// than at result landing because "completed" is defined in scheduled stream
// order for prefill and in landed order for decode, and the next admission is
// the first point after both; keeping it inside the transaction also makes a
// failed (and same-round retried) admission side-effect free and orders it
// before retention reclaims the slots it publishes.
struct RequestProgress {
    // Absent when no new prefix page completed since the previous admission.
    std::optional<CompletedPages> completed_pages{};
    // Tokens computed so far, driving each group's retention. Absent on a
    // request's first admission, whose tables hold nothing to reclaim.
    // Required whenever completed_pages is present.
    std::optional<std::int32_t> num_computed_tokens{};
};

struct PrefixMatch {
    std::vector<CacheBlockRef> blocks{};

    std::int32_t NumHitBlocks() const {
        std::int32_t count = 0;
        for (const CacheBlockRef& block_ref : blocks) {
            count += block_ref ? 1 : 0;
        }
        return count;
    }
};

// Non-owning match shape. A nonzero slot is acquired only after the coordinator
// converges every group to the final common boundary.
struct GroupPrefixProbe {
    std::vector<std::uint8_t> hits{};
    // Optional physical lookup hints: where the probe found each hit. Hints
    // only, owning no block or entry pointer: nothing keeps them in step with
    // hits once the coordinator rewrites hits, and consumers recheck the pool
    // and complete key against the live location index, falling back to key
    // lookup on a mismatch (after relocation, slot reuse or such a rewrite).
    // Tail/State/L3-only shapes may have no location hints.
    const BlockPool* location_pool{nullptr};
    std::vector<CacheBlockLocation> locations{};
};

// Pinned source/destination blocks for one asynchronous cache transfer. A
// keyed transfer (a restore's Host L2 row) republishes its destination at the
// ACK under `key`, with the logical block index and boundary kind the entry
// had before the retraction; an unkeyed one publishes nothing.
struct BlockTransfer {
    std::uint32_t group_id{0};
    CacheBlockRef source;
    CacheBlockRef destination;
    CacheKey key{};
    std::int32_t logical_block_index{-1};
    CacheBoundaryKind boundary_kind{CacheBoundaryKind::kChunk};
};

// A Host L2 entry a store's ACK published: the key and the block that is now
// canonical for it -- the ticket's own block, or an existing entry the index
// redirected the publication to (an L3 prefetch of the same key may have
// landed first). Whoever pinned the ticket's block for that key follows it.
struct HostPublication {
    CacheKey key;
    CacheBlockRef block;
    // The write-back operation id that settled this publication (0 when not
    // associated with a write-back op).
    std::uint32_t op_id{0};
};

// The lifetime of one asynchronous store op: the transfer manager's record of
// the op holds the only owning reference, from the op's start to its ACK.
struct StoreInFlight {};

// One store op a waiter needs landed -- a retraction image waits for the
// stores that copy or publish its Host slots, an eviction write-back segment
// for those that carry its members. The id routes the op's publications to
// the waiter; whether the op landed is read off the weak reference, which
// expires with the op's record at the ACK, so no ACK has to find and update
// its waiters.
struct StoreWait {
    std::uint32_t op_id{0};
    std::weak_ptr<const StoreInFlight> in_flight;

    bool Landed() const { return in_flight.expired(); }
};

// One imaged block of a retracted request's table: the logical slot it sat
// in and the Host block that holds its bytes. A slot whose Device block was
// a published prefix entry rides Host L2 as that entry (key set; the image
// pins the entry until the restore lands); every other slot -- the unaligned
// tail page, unpublished pages, groups that never publish -- rides the
// request-private snapshot pool (key empty). Either way the Host block is in
// the same bucket (slot % shard_count) as the Device block it images, so
// under page-cyclic sharding the rank that owns the Device page owns the
// Host page too; a restore reads the bucket back off this reference.
struct ImageSlot {
    std::int32_t slot_index{0};
    CacheBlockRef block;
    CacheKey key{};
    // How the Device entry was published before the retraction (a published
    // slot only): the restore republishes its destination the same way, so
    // eviction ranks it as it did the original.
    std::int32_t logical_block_index{-1};
    CacheBoundaryKind boundary_kind{CacheBoundaryKind::kChunk};

    bool InHostCache() const noexcept { return !key.content_hash.empty(); }
};

// One cache group's table as it stood at retraction, truncated to the slots
// that hold computed data: the restore rebuilds exactly this shape (block
// count, null holes, unconsumed tail capacity, reclaimed prefix) with fresh
// Device blocks and re-reserves whatever lay beyond.
struct ImageTable {
    std::int32_t num_blocks{0};
    std::int32_t reclaimed_prefix_blocks{0};
    std::int32_t available_tokens{0};
    std::vector<ImageSlot> slots;  // ascending slot_index
};

// A retracted request's KV image: one ImageTable per cache group. The
// references are what keeps the Host blocks for the request -- a snapshot
// block's only owner, a Host L2 entry's pin -- and dropping the image
// releases both.
struct RetractionImage {
    std::vector<ImageTable> tables;

    // Re-points every L2 slot whose key one of `published` names to the block
    // now canonical for it. A slot pinned on a store ticket's block follows
    // the ACK's redirect this way, so the image never holds an unindexed Host
    // block; the old block's last reference drops here.
    void FollowPublished(std::span<const HostPublication> published) {
        if (published.empty()) {
            return;
        }
        if (published.size() <= 8) {
            for (ImageTable& table : tables) {
                for (ImageSlot& slot : table.slots) {
                    if (!slot.InHostCache()) {
                        continue;
                    }
                    for (const HostPublication& entry : published) {
                        if (entry.key == slot.key && entry.block != slot.block) {
                            slot.block = entry.block;
                        }
                    }
                }
            }
            return;
        }
        std::unordered_map<CacheKey, const CacheBlockRef*, CacheKeyHash> by_key;
        by_key.reserve(published.size());
        for (const HostPublication& entry : published) {
            by_key[entry.key] = &entry.block;
        }
        for (ImageTable& table : tables) {
            for (ImageSlot& slot : table.slots) {
                if (!slot.InHostCache()) {
                    continue;
                }
                const auto it = by_key.find(slot.key);
                if (it != by_key.end() && *it->second != slot.block) {
                    slot.block = *it->second;
                }
            }
        }
    }
};

}  // namespace tokenspeed
