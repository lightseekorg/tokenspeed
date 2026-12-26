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
#include "cache/coordinator/eviction_policy.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>

#include "cache/tier/disk.h"
#include "cache/tier/peer.h"
#include "cache/tier/shared_l2.h"
#include "cache/tier/storage.h"
#include <vector>

#include "cache/core/host_tail_pool.h"
#include "cache/core/cache_config.h"
#include "utils.h"

namespace tokenspeed {

enum class ShortPrefillAging : std::uint8_t { kBypass, kWaitRounds, kDisabled, kWaitTime };

// Resolved once after startup validation. Legacy binding fields below remain
// input adapters; production, publication and retention consume these contracts.
struct CheckpointProductionConfig {
    bool in_forward;
};
struct CheckpointPublicationRules {
    bool filter_covered_endpoints;
    bool drop_short_prompt_end;
};
struct CheckpointRetentionHints {
    bool demote_superseded;
};
struct CheckpointConfig {
    CheckpointProductionConfig production;
    CheckpointPublicationRules publication;
    CheckpointRetentionHints retention;
};

enum class PrefillSchedulingPolicyKind : std::uint8_t { kFifo, kShortPrefillFirst };

struct SchedulerConfig {
    CheckpointConfig ResolveCheckpoints() const;
    std::int32_t prefix_granularity{};
    struct AllocatorConfig {
        // Page 0 is the null placeholder, so usable = total - 1. Validate
        // rejects a negative total_pages, which could wrap this.
        std::int32_t total_pages{};
        std::int32_t NumUsableBlocks() const { return total_pages - 1; }
    };
    AllocatorConfig host_allocator;
    AllocatorConfig device_allocator;
    // The local SSD tier below Host (docs/rfcs/0006-disk-tier.md), packed like
    // the Host (host_group_packing). total_pages <= 1 means no Disk tier;
    // anything above it requires disk_config, a Host cache and the
    // write-back policy.
    AllocatorConfig disk_allocator;
    std::optional<DiskConfig> disk_config;
    // The request-private pool a retracted request's image tail lives in
    // (the unaligned tail pages, groups that never publish, and -- with no
    // Host cache -- the whole image). Never prefix-indexed, never evicted.
    // Required: total_pages == 1 (the null page alone) means the engine never
    // retracts; anything above it enables retraction on the fused and D roles.
    AllocatorConfig snapshot_allocator;
    // Slot-state blob slots in the runtime's arena, hence the most requests
    // that can be retracted at once. Required with a snapshot pool above the
    // null page, and 0 without one.
    std::int32_t max_retracted_requests{};
    // Test knob: every |N| plans the fused/D grammar retracts the oldest
    // quiescent Decoding request (N > 0) or the one Prefilling request
    // between its chunks (N < 0), bypassing ReserveCoversGeneration but not
    // the image-fit refusal. 0 is off; non-zero requires a snapshot pool;
    // INT32_MIN, with no magnitude in int32, is rejected.
    // Lives here so every mirrored rank decides identically.
    std::int32_t debug_force_retraction_interval{0};
    // Optional bound on successful debug-forced retractions per Request.
    // Omission preserves unlimited forcing. A supplied value must be positive
    // and requires a nonzero interval; ordinary capacity recovery ignores it.
    std::optional<std::int32_t> debug_force_retraction_max_per_request;

    std::vector<CacheGroupConfig> cache_groups{};
    std::optional<HostTailConfig> host_tails;
    // Virtual children per compact Host parent for L2, host-primary groups,
    // Disk, and unified snapshots. Required when any Host pool exists; no
    // capacity is reserved by group.
    std::vector<std::int32_t> host_group_packing{};
    // An empty override means the snapshot pool shares the compact layout.
    // Encoded prefix blocks and raw snapshot blocks can have different sizes.
    std::vector<std::int32_t> snapshot_group_packing{};
    // Empty HostPool parents reserved strictly for Retraction snapshots (never
    // consumed by normal admissions or L2 write-backs). 0 disables reservation.
    std::int32_t retraction_parent_reserve{0};
    // Proactive soft-watermark retraction: when > 0 on fused or D roles with
    // retraction snapshots enabled, triggers a deferred-free async retraction
    // (`source_pinned = true`) whenever Device reclaimable parents (empty +
    // fully evictable) drop to or below this headroom. 0 disables it.
    std::int32_t async_retract_device_headroom_parents{0};
    // Pages a primary_tier=Host request must reach before graduating from
    // tier-0 shared partial parents to dedicated tier-1 Request-Affinity
    // parents in HostPool.
    std::int32_t host_affinity_threshold_pages{32};

    const std::vector<std::int32_t>& SnapshotGroupPacking() const {
        return snapshot_group_packing.empty() ? host_group_packing : snapshot_group_packing;
    }

    bool HasHostPrimaryGroups() const {
        return std::ranges::any_of(
            cache_groups, [](const CacheGroupConfig& group) { return group.primary_tier == CacheTier::kHost; });
    }
    bool HasHostCache() const { return !disable_l2_cache && host_allocator.total_pages > 1; }
    bool HasHostPool() const { return HasHostCache() || (HasHostPrimaryGroups() && host_allocator.total_pages > 1); }
    bool HasDiskCache() const { return disk_allocator.total_pages > 1; }
    bool HasSnapshotPool() const { return snapshot_allocator.total_pages > 1; }
    // Unified HostPool backs private retraction snapshots (no separate static
    // snapshot_pool_ needed) when snapshot_allocator is at the null page and
    // max_retracted_requests > 0, with either Host-primary groups or a local
    // Host L2 cache (excluding shared_l2_config and host_tails).
    bool UsesUnifiedHostSnapshotPool() const {
        if (snapshot_allocator.NumUsableBlocks() != 0 || max_retracted_requests <= 0 || shared_l2_config.has_value() ||
            host_tails.has_value()) {
            return false;
        }
        return (HasHostPrimaryGroups() && HasHostPool()) || HasHostCache();
    }
    bool HasRetractionSnapshots() const { return HasSnapshotPool() || UsesUnifiedHostSnapshotPool(); }
    // The Host pool's blocks in its densest group: its usable non-reserved
    // parents times the largest host_group_packing. The bound on the Host
    // credits of L3 and the Disk tier, which count blocks in any group:
    // a hybrid model's read holds every KV page under the State checkpoint it
    // reaches.
    std::int64_t HostBlockCapacity() const {
        const std::int64_t densest_packing =
            host_group_packing.empty() ? 1 : *std::ranges::max_element(host_group_packing);
        const std::int64_t usable_parents =
            std::max<std::int64_t>(0, std::int64_t{host_allocator.NumUsableBlocks()} - retraction_parent_reserve);
        return usable_parents * densest_packing;
    }

    // What feeds Host L2 from ordinary Device prefix entries; required with a
    // Host tier (Validate says where kWriteBack may run).
    //   kWriteThrough  published entries stream to Host at chunk ends, the
    //                  prompt end and finish.
    //   kWriteBack     nothing streams at publication: what an admission
    //                  or a restore evicts is written back to Host in the
    //                  same plan, by whole segments.
    enum class HostWritePolicy : std::uint8_t { kUnspecified, kWriteThrough, kWriteBack };
    HostWritePolicy host_write_policy{HostWritePolicy::kUnspecified};

    // Under write-through the D role streams no ordinary Device cache entry
    // to Host: it would copy every landed prompt. Under write-back it writes
    // back what its admissions evict, as every role does, and its remote
    // admission loads a Host hit below the landing (ProbeDecodePrefix).
    bool StreamsDeviceCacheToHost() const {
        return HasHostCache() && role != Role::kD && host_write_policy == HostWritePolicy::kWriteThrough;
    }

    // Whether the pinned Host stores of a local Host L2 exist, and with them
    // the hold below: write-through streaming without a shared L2 pool (whose
    // writes keep their own bound).
    bool HoldsPinnedHostStores() const { return StreamsDeviceCacheToHost() && !shared_l2_config; }

    // How long a pinned Host store (a write-through publication or finish,
    // StoreSourceGuard::kPinnedUntilAck) may wait in the scheduler before a
    // plan carries it (docs/design/scheduler.md §2). A decode-only plan
    // holds it back, since a launched copy costs the decode step a fixed
    // amount whatever its size; the next plan that already carries cache work
    // or an extend, or has no forward, emits every held store in one batch.
    // Both 0 emits every store in the plan that started it; otherwise both
    // positive, on the fused role only (every prefill-role plan extends or
    // has no forward, so it holds nothing). Required when
    // HoldsPinnedHostStores; elsewhere unset or both 0 (the server passes 0
    // and 0 whenever it streams write-through, even to an engine without
    // Host pages). Negative caps are refused everywhere:
    //   host_store_hold_max_plans   a held store goes out at the latest this
    //                               many plans after the plan that started it
    //                               (a finish's store counts from the plan
    //                               before the finish settles).
    //   host_store_hold_max_blocks  the plan whose held stores reach this many
    //                               transfers (Device pages pinned) emits them.
    std::optional<std::int32_t> host_store_hold_max_plans;
    std::optional<std::int32_t> host_store_hold_max_blocks;

    // Whether a request's completed pages are published into the Device index
    // as it computes and when it finishes, for later admissions to match.
    // Without prefix caching no admission matches either tier or prefetches
    // from L3, so a published page would only hold its block until an
    // allocation evicted it, and a Host copy of it would never be read. A
    // retraction publishes its victim regardless; with a Host cache the
    // image's L2 leg is built from that publication.
    bool PublishesCompletedPages() const { return !disable_prefix_cache; }

    std::int32_t max_scheduled_tokens{};
    // Sum of ceil((cached prefix + this chunk) / prefix_granularity) across
    // all local prefill requests in one batch. Zero leaves this unbounded.
    std::int32_t max_kv_page_num{0};
    std::int32_t max_batch_size{};
    // Real request-pool rows, independently of the execution batch limit.
    std::int32_t max_resident_requests{};
    std::int32_t decode_input_tokens{1};
    // Number of scheduler iterations that may be dispatched before the
    // accepted decode length is committed. The current event loop supports
    // only the non-overlapped (0) and one-step-overlapped (1) contracts.
    std::int32_t overlap_schedule_depth{0};
    bool disable_l2_cache{false};
    bool enable_l3_storage{false};
    std::optional<StorageConfig> storage_config;
    // A shared L2 pool as the rank's Host L2: the Host allocator then sizes
    // the proxy tier (no bytes; at least the pool's blocks), and published
    // entries are written to the pool as a write-through Host store would be.
    // P and fused roles, replicated groups, never with L3 or a snapshot pool.
    std::optional<SharedL2Config> shared_l2_config;
    // Sharing cached prefixes with other replicas
    // (docs/rfcs/0004-peer-prefix-sharing.md); absent turns it off.
    std::optional<PeerConfig> peer_config;
    // Device residency events require at least one continuous Full/history group.
    bool enable_kv_cache_events{false};
    bool enable_mixed_prefill_decode{false};
    // Fused role only: decode rounds owed after a local prefill round
    // (docs/design/scheduler.md §3.3). 0 is off.
    std::int32_t prefill_decode_interval{0};
    // Fused role only: decode rounds every local prefill round owes even
    // while an overdue prompt suspends the interval (§3.3). 0 is off.
    std::int32_t prefill_decode_min_interval{0};
    // With prefill_decode_interval: the most prefill rounds that may run back
    // to back while an overdue prompt suspends the interval; the round that
    // reaches it owes the decodes the whole interval again, overdue prompts
    // or not, and every prompt's held-back count restarts when one of its
    // chunks runs (docs/design/scheduler.md §3.3). 0 keeps the unbounded
    // suspension.
    std::int32_t max_consecutive_prefill_rounds{0};
    // With max_consecutive_prefill_rounds: a round owes the decode rounds of
    // prefill_decode_interval and prefill_decode_min_interval only while at
    // least this many requests are ready to decode (PrefillDone or Decoding)
    // before it. With fewer, the intervals are waived, but a run of
    // back-to-back prefill rounds that hold a decode back still ends at the
    // cap and the next round decodes (docs/design/scheduler.md §3.3). 0
    // always owes them.
    std::int32_t prefill_interval_min_decoding{0};
    // Explicit selector. Omission preserves the legacy boolean below.
    std::optional<PrefillSchedulingPolicyKind> prefill_scheduling_policy;
    // Legacy selector, used only when prefill_scheduling_policy is absent.
    // P and fused roles: rank new local prefills by work after Device/Host
    // prefix reuse, keeping resident chunks first. Off preserves submission order.
    // See docs/design/scheduler.md section 1.1.
    bool enable_short_prefill_first{false};
    ShortPrefillAging short_prefill_aging{ShortPrefillAging::kBypass};
    std::int32_t short_prefill_wait_seconds{0};

    // The P and D roles ARE the cache-transfer PD protocol: there is no
    // disaggregated deployment without it, so everything PD-specific
    // (transfer pins, destination layouts, transfer_policy validation) keys
    // on the role directly.
    Role role{Role::kFused};
    // What the Decode destination gates on the P role; refused elsewhere
    // (Validate), and absent there it is kEarly.
    //   kEarly     pd::BootstrappedEvent says every Decode rank allocated the
    //              destination, so a prompt computes with its destination
    //              allocated.
    //   kDeferred  a prompt is submitted without waiting for Decode. The
    //              destination has its own event,
    //              pd::DestinationReadyEvent. A prompt computed before it
    //              waits in PrefillAwaitingDestination, and its KV is sent
    //              once it arrived.
    enum class DecodeAllocationPolicy : std::uint8_t { kEarly, kDeferred };
    std::optional<DecodeAllocationPolicy> decode_allocation_policy;

    bool disable_prefix_cache{false};
    // Minimum prompt tail that must be recomputed after a prefix-cache hit.
    // Zero preserves the default logits contract, which already recomputes at
    // least the final prompt token. The effective hit is page-aligned down.
    std::int32_t prefix_replay_tokens{0};
    // Write a reusable State checkpoint inside the prefill forward that spans
    // the page boundary before a long prompt's replay tail
    // (PrefillStateCheckpointTokens), without cutting a chunk there: that
    // forward holds one more block per State group, and the request's next
    // publication point publishes it under the boundary's page hash. The
    // runtime writes the state at ForwardBatch::extend_state_checkpoint_lens
    // into the third entry of every State group's row. The State checkpoints,
    // and their KV tails, that a next turn re-rendering the end of the
    // previous prompt and its reply cannot resume at are then skipped: a
    // prompt end that checkpoint covers (P and fused roles) and a fused finish
    // past the prompt end are published like chunk ends
    // (docs/design/scheduler.md §1.2). A model without State groups is
    // unaffected. Requires prefix caching, except on the D role, which never
    // computes a prompt and publishes as ever.
    bool state_checkpoint_in_forward{false};
    // P role, with state_checkpoint_in_forward: the finish of a prompt too
    // short for the in-forward checkpoint (PrefillStateCheckpointTokens is 0:
    // by default a prompt within one chunk budget) whose end lies inside a
    // page publishes like a chunk end -- its full pages, no KV tail and no
    // State checkpoint -- and marks no input superseded. A next turn that
    // re-renders the end of the prompt cannot resume at that tail; a longer
    // prompt that repeats the whole prompt resumes at an earlier checkpoint
    // instead. A page-aligned prompt end, a prompt long enough for the
    // in-forward checkpoint and a model without State groups are unaffected
    // (docs/design/scheduler.md §1.2). The other roles refuse it. The fused
    // role keeps its short prompt ends because this is a P-role policy,
    // chosen from PD measurements; the same case exists at the fused first
    // decode, and applying the drop there is a possible follow-up.
    bool drop_short_prompt_end_checkpoints{false};
    // A finish that publishes an in-forward State checkpoint past the one it
    // resumed from, itself an in-forward checkpoint whose request resumed from
    // an earlier one, demotes that earlier one -- two turns back on the
    // conversation -- unless another request shares it: its State entries and
    // the sliding-window blocks behind it are dated back, so both tiers evict
    // them early, and no new store or eviction write-back copies them to the
    // Host (docs/design/scheduler.md §1.2).
    // Requires state_checkpoint_in_forward, except on the D role, where it has
    // no effect; so does a model without State groups.
    bool demote_superseded_state_checkpoints{false};
    // Under cache pressure, a State checkpoint more than
    // checkpoint_retention_leaf_distance from the newest checkpoint on its
    // branch ranks as if last used this many new requests ago, or at its own
    // use when older: so it leaves before the entries used since, while entries
    // unused for longer leave first. 0 ranks every entry by its own use. Unset
    // means 16 * max_batch_size; at most kMaxCheckpointRetentionRequests.
    std::optional<std::int64_t> checkpoint_retention_requests;
    std::string prefix_cache_evict_policy{"lru"};
    // Set both the target occupancy and the fraction of the free capacity
    // deficit to recover per round. Omit both for demand-driven eviction only.
    std::optional<double> kv_cache_proactive_eviction_watermark;
    std::optional<double> kv_cache_proactive_eviction_fraction;
    bool evict_host_tail_checkpoints_first{false};
    std::optional<std::array<double, 2>> prefix_cache_gds_prefill_cost;
    std::vector<double> prefix_cache_gds_disk_block_costs;
    PrefixCacheEvictionConfig ResolveEvictionConfig() const;
    // Checkpoints within this many later requests of the newest on their
    // branch rank as it does: 0 only the newest request's, 1 the previous
    // turn's too. Below CheckpointTree::kMaxDistance.
    std::int32_t checkpoint_retention_leaf_distance{0};
    std::int64_t CheckpointRetentionRequests() const {
        return checkpoint_retention_requests.value_or(
            std::min<std::int64_t>(std::int64_t{16} * max_batch_size, kMaxCheckpointRetentionRequests));
    }
    // P role: the room, in tokens, a local prefill chunk that cannot finish
    // its prompt this round makes for bootstrapped prompts waiting behind it
    // that fit whole, so they run complete in the same forward: the chunk
    // ends on an earlier page and gives up fewer than this plus one page
    // (docs/design/scheduler.md §1.1). A chunk yields only while such prompts
    // wait, and only what they take. 0 (the default) is off: no chunk gives
    // way; at most half of max_scheduled_tokens, so a long prompt keeps about
    // half of every round or more. The budget a P-role chunk leaves on its
    // own goes to bootstrapped prompts that fit whole in it whatever this
    // value (§1.1).
    std::int32_t prefill_chunk_yield_tokens{0};
    // P role: the most rounds in which one prompt's chunk gives way
    // (prefill_chunk_yield_tokens); afterwards its chunks are cut only as
    // they would be without the yield (docs/design/scheduler.md §1.1).
    // Positive when prefill_chunk_yield_tokens is; the default leaves it
    // unbounded.
    std::int32_t prefill_chunk_yield_max_rounds{std::numeric_limits<std::int32_t>::max()};
    // D role: maximum Submitted prompts admitted remotely into plan.remote_prefill
    // in one scheduling round (default 1; positive, > 1 for D role only).
    std::int32_t max_remote_admissions_per_round{1};

    // The single validation entry point for a scheduler configuration: every
    // scheduler scalar, every group's own invariants, and the cross-checks
    // between them. Throws std::invalid_argument on the first violation.
    //
    // The Scheduler runs this before constructing any member, because the pools
    // and the cache coordinator assert on the same fields and their assertions
    // would otherwise preempt these diagnostics.
    void Validate() const;
    // The subset of Validate() the CapacityModel needs: every field it reads
    // to size a pool, none of the page counts that describe a sized one.
    void ValidateCapacityInputs() const;
};

}  // namespace tokenspeed
