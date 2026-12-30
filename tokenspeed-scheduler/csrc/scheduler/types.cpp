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

#include "scheduler/types.h"
#include "cache/coordinator/eviction_policy.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace tokenspeed {

namespace {

void validateGroupCapacityInputs(const SchedulerConfig& config, const CacheGroupConfig& group) {
    group.ValidateCapacityInputs();
    const std::string where = "Cache group '" + group.group_id + "': ";
    if (group.attn_kind != AttnKind::kState && config.prefix_granularity % group.block_granularity != 0) {
        throw std::invalid_argument(where + "block_granularity must divide the scheduler prefix_granularity");
    }
    if (group.checkpoint_granularity > 1 && (group.checkpoint_granularity % config.prefix_granularity != 0 ||
                                             config.max_scheduled_tokens < group.checkpoint_granularity)) {
        throw std::invalid_argument(where +
                                    "checkpoint_granularity must be a multiple of prefix_granularity "
                                    "and fit max_scheduled_tokens");
    }
    if (config.role == Role::kFused) {
        return;
    }
    // A group's transfer policy is dictated by the destination layout the
    // scheduler builds for it, so it cannot be chosen independently.
    const CacheTransferPolicy expected =
        group.attn_kind == AttnKind::kState ? CacheTransferPolicy::LatestSnapshot : CacheTransferPolicy::FullSuffix;
    if (group.transfer_policy == CacheTransferPolicy::Unspecified) {
        throw std::invalid_argument(where + "PD cache requires an explicit transfer_policy");
    }
    if (group.transfer_policy != expected) {
        throw std::invalid_argument(where + "transfer_policy does not match its scheduler destination layout");
    }
}

}  // namespace

CheckpointConfig SchedulerConfig::ResolveCheckpoints() const {
    const bool produces = state_checkpoint_in_forward && role != Role::kD && !disable_prefix_cache;
    return {
        .production = {.in_forward = produces},
        .publication = {.filter_covered_endpoints = produces,
                        .drop_short_prompt_end = drop_short_prompt_end_checkpoints},
        .retention = {.demote_superseded = demote_superseded_state_checkpoints && role != Role::kD &&
                                           prefix_cache_evict_policy == "lru"},
    };
}

PrefixCacheEvictionConfig SchedulerConfig::ResolveEvictionConfig() const {
    std::optional<PrefillCost> cost;
    if (prefix_cache_gds_prefill_cost) {
        cost = PrefillCost{(*prefix_cache_gds_prefill_cost)[0], (*prefix_cache_gds_prefill_cost)[1]};
    }
    auto eviction = PrefixCacheEvictionConfig::Parse(prefix_cache_evict_policy, cost);
    eviction.disk_block_costs = prefix_cache_gds_disk_block_costs;
    eviction.evict_host_tail_checkpoints_first = evict_host_tail_checkpoints_first;
    eviction.Validate();
    if (eviction.policy == PrefixCacheEvictionConfig::Policy::kGds &&
        (HasDiskCache() ? eviction.disk_block_costs.size() != cache_groups.size() : !eviction.disk_block_costs.empty()))
        throw std::invalid_argument("Scheduler: GDS Disk requires explicit per-group read costs, only with Disk");
    return eviction;
}

void SchedulerConfig::Validate() const {
    const auto eviction = ResolveEvictionConfig();
    if (host_tails) {
        const auto& tails = *host_tails;
        if (tails.group >= cache_groups.size() || tails.parts <= 0 || tails.tail_slots_per_parent <= 0)
            throw std::invalid_argument("Scheduler: invalid Host tail group or packing");
        // Remote writers and joint GDS placements do not carry tail reservations.
        if (host_write_policy != HostWritePolicy::kWriteBack || HasDiskCache() || peer_config || shared_l2_config ||
            eviction.policy == PrefixCacheEvictionConfig::Policy::kGds || HasHostPrimaryGroups() ||
            cache_groups[tails.group].shard_count != 1 || cache_groups[tails.group].attn_kind != AttnKind::kFull)
            throw std::invalid_argument("Scheduler: Host tails require local unsharded full KV with LRU write-back");
        if (HasSnapshotPool() && snapshot_group_packing.empty())
            throw std::invalid_argument("Scheduler: Host tails require explicit raw snapshot packing");
    }
    if (evict_host_tail_checkpoints_first && host_write_policy != HostWritePolicy::kWriteBack) {
        throw std::invalid_argument("--kvstore-evict-tail-checkpoints-first requires write_back");
    }
    const bool has_host_primary = HasHostPrimaryGroups();
    if (eviction.policy == PrefixCacheEvictionConfig::Policy::kGds || evict_host_tail_checkpoints_first) {
        if (has_host_primary) {
            throw std::invalid_argument(
                evict_host_tail_checkpoints_first
                    ? "Scheduler: primary_tier=Host is not supported with --kvstore-evict-tail-checkpoints-first"
                    : "Scheduler: primary_tier=Host is not supported with GDS eviction");
        }
        if (UsesUnifiedHostSnapshotPool()) {
            throw std::invalid_argument(
                evict_host_tail_checkpoints_first
                    ? "Scheduler: unified Host snapshot pool is not supported with "
                      "--kvstore-evict-tail-checkpoints-first"
                    : "Scheduler: unified Host snapshot pool is not supported with GDS eviction");
        }
        const std::string policy = evict_host_tail_checkpoints_first ? "--kvstore-evict-tail-checkpoints-first" : "gds";
        if (disable_prefix_cache) throw std::invalid_argument("Scheduler: " + policy + " requires prefix caching");
        if (std::ranges::none_of(cache_groups, [](const auto& group) {
                return group.attn_kind == AttnKind::kState && !group.replayable;
            })) {
            throw std::invalid_argument("Scheduler: " + policy + " requires a cacheable State group");
        }
    }
    if (has_host_primary && peer_config.has_value()) {
        throw std::invalid_argument("Scheduler: primary_tier=Host is not supported with peer prefix sharing");
    }
    if (has_host_primary && shared_l2_config.has_value()) {
        throw std::invalid_argument("Scheduler: primary_tier=Host is not supported with shared L2");
    }
    if (has_host_primary && (enable_l3_storage || storage_config.has_value())) {
        throw std::invalid_argument("Scheduler: primary_tier=Host is not supported with L3 storage");
    }
    if (has_host_primary && (HasDiskCache() || disk_config.has_value())) {
        throw std::invalid_argument("Scheduler: primary_tier=Host is not supported with disk cache");
    }
    if (has_host_primary && host_allocator.total_pages <= 1) {
        throw std::invalid_argument("Scheduler: primary_tier=Host cache groups require host_allocator.total_pages > 1");
    }
    if (retraction_parent_reserve < 0) {
        throw std::invalid_argument("Scheduler: retraction_parent_reserve must be >= 0");
    }
    if (host_affinity_threshold_pages < 1) {
        throw std::invalid_argument("Scheduler: host_affinity_threshold_pages must be >= 1");
    }
    if (retraction_parent_reserve > 0) {
        if (!HasHostPool()) {
            throw std::invalid_argument("Scheduler: retraction_parent_reserve requires a Host pool");
        }
        if (retraction_parent_reserve >= host_allocator.NumUsableBlocks()) {
            throw std::invalid_argument(
                "Scheduler: retraction_parent_reserve must leave at least one usable Host parent");
        }
    }
    ValidateCapacityInputs();
    if (prefill_scheduling_policy) {
        if (enable_short_prefill_first) {
            throw std::invalid_argument(
                "Scheduler: prefill_scheduling_policy conflicts with enable_short_prefill_first");
        }
        switch (*prefill_scheduling_policy) {
            case PrefillSchedulingPolicyKind::kFifo:
            case PrefillSchedulingPolicyKind::kShortPrefillFirst:
                break;
            default:
                throw std::invalid_argument("Scheduler: prefill_scheduling_policy must be fifo or short-prefill-first");
        }
    }
    if (max_kv_page_num < 0) {
        throw std::invalid_argument("Scheduler: max_kv_page_num must be >= 0");
    }
    const auto watermark = kv_cache_proactive_eviction_watermark;
    const auto fraction = kv_cache_proactive_eviction_fraction;
    if (watermark.has_value() != fraction.has_value()) {
        throw std::invalid_argument(
            "Scheduler: kv_cache_proactive_eviction_watermark and "
            "kv_cache_proactive_eviction_fraction must be set together");
    }
    if (watermark && !(*watermark > 0 && *watermark < 1)) {
        throw std::invalid_argument("Scheduler: kv_cache_proactive_eviction_watermark must be in (0, 1)");
    }
    if (fraction && !(*fraction > 0 && *fraction <= 1)) {
        throw std::invalid_argument("Scheduler: kv_cache_proactive_eviction_fraction must be in (0, 1]");
    }
    if (watermark && disable_prefix_cache) {
        throw std::invalid_argument("Scheduler: proactive eviction requires prefix caching");
    }
    // Absent on the P role it is kEarly: what a caller built before the policy existed sends.
    if (role != Role::kP && decode_allocation_policy) {
        throw std::invalid_argument(
            "Scheduler: decode_allocation_policy (--disaggregation-decode-allocation-policy) is for the P role only");
    }
    if (device_allocator.total_pages <= 1) {
        throw std::invalid_argument("Scheduler: device cache must contain a null page and usable capacity");
    }
    // 0 or 1 is no Host pool; a negative count is no pool size at all.
    if (host_allocator.total_pages < 0) {
        throw std::invalid_argument("Scheduler: host_allocator.total_pages (num_host_pages) must be >= 0");
    }
    for (const CacheGroupConfig& group : cache_groups) {
        group.Validate();
        // A grain only shapes where the checkpoint lands; the capability to write it stays a hard requirement, so
        // an aligned group never schedules a checkpoint its consumer cannot fill.
        if (role != Role::kD && group.checkpoint_granularity > 1 && !state_checkpoint_in_forward) {
            throw std::invalid_argument(
                "Scheduler: a State group with checkpoint_granularity > 1 requires state_checkpoint_in_forward");
        }
    }
    if (enable_kv_cache_events && std::none_of(cache_groups.begin(), cache_groups.end(),
                                               [](const auto& group) { return group.attn_kind == AttnKind::kFull; })) {
        throw std::invalid_argument(
            "Scheduler: KV cache events require a continuous Full/history cache group; "
            "State-only, SWA-only, and State + SWA layouts are unsupported. "
            "Disable enable_kv_cache_events to use these layouts without KV event routing.");
    }
    if (prefix_replay_tokens < 0) {
        throw std::invalid_argument("Scheduler: prefix_replay_tokens must be >= 0");
    }
    if (state_checkpoint_in_forward && disable_prefix_cache && role != Role::kD) {
        throw std::invalid_argument("Scheduler: state_checkpoint_in_forward requires prefix caching");
    }
    if (drop_short_prompt_end_checkpoints && role != Role::kP) {
        throw std::invalid_argument("Scheduler: drop_short_prompt_end_checkpoints applies to the P role only");
    }
    if (drop_short_prompt_end_checkpoints && !state_checkpoint_in_forward) {
        throw std::invalid_argument(
            "Scheduler: drop_short_prompt_end_checkpoints requires state_checkpoint_in_forward");
    }
    // Only in-forward checkpoints are ever demoted.
    if (demote_superseded_state_checkpoints && !state_checkpoint_in_forward && role != Role::kD) {
        throw std::invalid_argument(
            "Scheduler: demote_superseded_state_checkpoints requires state_checkpoint_in_forward");
    }
    if (short_prefill_aging != ShortPrefillAging::kBypass && !enable_short_prefill_first &&
        prefill_scheduling_policy != PrefillSchedulingPolicyKind::kShortPrefillFirst) {
        throw std::invalid_argument(
            "Scheduler: non-default --short-prefill-aging requires short-prefill-first scheduling");
    }
    if (short_prefill_aging == ShortPrefillAging::kWaitTime) {
        if (short_prefill_wait_seconds <= 0) {
            throw std::invalid_argument("Scheduler: wait-time requires positive short_prefill_wait_seconds");
        }
    } else if (short_prefill_wait_seconds != 0) {
        throw std::invalid_argument("Scheduler: short_prefill_wait_seconds requires wait-time aging");
    }
    if (prefill_chunk_yield_tokens < 0) {
        throw std::invalid_argument(
            "Scheduler: prefill_chunk_yield_tokens (--prefill-chunk-yield-tokens) must be >= 0");
    }
    // The fused role retracts the largest incomplete prefill first, which a
    // carried prompt could make the yielding request itself; the D role
    // computes no prompt.
    if (prefill_chunk_yield_tokens > 0 && role != Role::kP) {
        throw std::invalid_argument(
            "Scheduler: prefill_chunk_yield_tokens (--prefill-chunk-yield-tokens) is for the P role only");
    }
    if (prefill_chunk_yield_tokens > max_scheduled_tokens / 2) {
        throw std::invalid_argument(
            "Scheduler: prefill_chunk_yield_tokens (--prefill-chunk-yield-tokens) must be at most half of "
            "max_scheduled_tokens (--chunked-prefill-size)");
    }
    // The default leaves the yield unbounded, as before the bound existed.
    if (prefill_chunk_yield_tokens > 0 && prefill_chunk_yield_max_rounds <= 0) {
        throw std::invalid_argument(
            "Scheduler: prefill_chunk_yield_max_rounds must be positive when prefill_chunk_yield_tokens is positive");
    }
    if (max_remote_admissions_per_round <= 0) {
        throw std::invalid_argument("Scheduler: max_remote_admissions_per_round must be positive");
    }
    if (max_remote_admissions_per_round > 1 && role != Role::kD) {
        throw std::invalid_argument("Scheduler: max_remote_admissions_per_round > 1 applies to the D role only");
    }
    if (!enable_l3_storage && storage_config) {
        throw std::invalid_argument("StorageConfig requires L3 storage to be enabled");
    }
    if (enable_l3_storage) {
        if (!storage_config) throw std::invalid_argument("L3 requires an explicit StorageConfig");
        storage_config->Validate();
        if (storage_config->max_host_blocks > HostBlockCapacity()) {
            throw std::invalid_argument(
                "L3 Host credits must not exceed the usable Host parents times the densest Host packing");
        }
    }
    if (peer_config) {
        peer_config->Validate();
        // A holder exports what it caches, and a reader lands a prefix it
        // caches next. The D role holds (the history it decoded) but never
        // reads: its prompts come from its PD peer. A page-sharded group's
        // pages are not whole on one rank.
        if (disable_prefix_cache) {
            throw std::invalid_argument("Scheduler: peer prefix sharing needs prefix caching");
        }
        if (std::ranges::any_of(cache_groups, [](const CacheGroupConfig& group) { return group.shard_count != 1; })) {
            const bool supported =
                peer_config->versioned_shards && std::ranges::all_of(cache_groups, [](const CacheGroupConfig& group) {
                    return (group.attn_kind == AttnKind::kFull && group.shard_count >= 1) ||
                           ((group.attn_kind == AttnKind::kState || group.attn_kind == AttnKind::kSlidingWindow) &&
                            group.shard_count == 1);
                });
            if (!supported)
                throw std::invalid_argument("Scheduler: unsupported cache group layout for registered peer sharing");
        }
        // A replayable group is never cached, so no holder exports the
        // suffix a landed prefix would have to replay.
        if (std::ranges::any_of(cache_groups, [](const CacheGroupConfig& group) { return group.replayable; })) {
            throw std::invalid_argument("Scheduler: peer prefix sharing excludes replayable cache groups");
        }
        if (enable_l3_storage) {
            throw std::invalid_argument("Scheduler: peer prefix sharing excludes L3 storage");
        }
        if (role != Role::kD) {
            if (peer_config->landing_tier != PeerLandingTier::kHost) {
                throw std::invalid_argument(
                    "Scheduler: peer prefix readers require Host landing before Device admission");
            }
            if (!HasHostCache()) {
                throw std::invalid_argument("Scheduler: peer Host landings need a Host L2 cache");
            }
            if (peer_config->host_block_bytes.size() != cache_groups.size() || peer_config->host_rank_count <= 0) {
                throw std::invalid_argument(
                    "Scheduler: peer landing requires Host block bytes for every group and a positive rank count");
            }
            for (std::size_t i = 0; i < cache_groups.size(); ++i) {
                const auto shards = cache_groups[i].shard_count;
                if (peer_config->host_block_bytes[i] <= 0 || shards <= 0 || peer_config->host_rank_count % shards != 0)
                    throw std::invalid_argument("Scheduler: invalid peer Host block size or shard geometry");
            }
        }
    }
    if (enable_l3_storage && !HasHostCache()) {
        throw std::invalid_argument("Scheduler: L3 storage requires Host L2 cache");
    }
    if (disk_allocator.total_pages < 0) {
        throw std::invalid_argument("Scheduler: disk_allocator.total_pages must be non-negative");
    }
    if (HasDiskCache() != disk_config.has_value()) {
        throw std::invalid_argument(
            "Scheduler: a Disk tier (disk_allocator above the null page) requires disk_config, and disk_config "
            "requires a Disk tier");
    }
    if (HasDiskCache()) {
        disk_config->Validate();
        // Host writes back to Disk in the background and Disk feeds only Host
        // (docs/rfcs/0006-disk-tier.md).
        if (!HasHostCache() || host_write_policy != HostWritePolicy::kWriteBack) {
            throw std::invalid_argument("Scheduler: a Disk tier requires a Host L2 cache under the write-back policy");
        }
        if (disable_prefix_cache) {
            throw std::invalid_argument("Scheduler: a Disk tier needs prefix caching");
        }
        if (disk_config->max_host_blocks > HostBlockCapacity()) {
            throw std::invalid_argument(
                "Scheduler: Disk tier Host credits must not exceed the usable Host parents times the densest "
                "Host packing");
        }
    }
    if (HasHostCache() && host_write_policy == HostWritePolicy::kUnspecified) {
        throw std::invalid_argument("Scheduler: a Host L2 cache requires an explicit host_write_policy");
    }
    const std::int32_t hold_plans = host_store_hold_max_plans.value_or(0);
    const std::int32_t hold_blocks = host_store_hold_max_blocks.value_or(0);
    if (hold_plans < 0 || hold_blocks < 0) {
        throw std::invalid_argument(
            "Scheduler: host_store_hold_max_plans and host_store_hold_max_blocks (--kvstore-store-hold-max-plans, "
            "--kvstore-store-hold-max-blocks) must not be negative; got " +
            std::to_string(hold_plans) + " and " + std::to_string(hold_blocks));
    }
    if (HoldsPinnedHostStores()) {
        if (!host_store_hold_max_plans || !host_store_hold_max_blocks) {
            throw std::invalid_argument(
                "Scheduler: write-through streaming to a local Host L2 requires explicit host_store_hold_max_plans "
                "and host_store_hold_max_blocks (--kvstore-store-hold-max-plans, --kvstore-store-hold-max-blocks; "
                "both 0 emits every store at once)");
        }
        if ((hold_plans == 0) != (hold_blocks == 0)) {
            throw std::invalid_argument(
                "Scheduler: host_store_hold_max_plans and host_store_hold_max_blocks (--kvstore-store-hold-max-plans, "
                "--kvstore-store-hold-max-blocks) must be both 0 (no hold) or both positive; got " +
                std::to_string(hold_plans) + " and " + std::to_string(hold_blocks));
        }
    }
    // Both 0 means no hold, which is valid on every tier and role: the server
    // passes 0 and 0 when it streams write-through, even if this engine has
    // no Host pages. A prefill-role plan always extends or has no forward,
    // so it would emit every store at once whatever the caps.
    if ((hold_plans > 0 || hold_blocks > 0) && !(HoldsPinnedHostStores() && role == Role::kFused)) {
        throw std::invalid_argument(
            "Scheduler: positive host_store_hold_max_plans and host_store_hold_max_blocks "
            "(--kvstore-store-hold-max-plans, --kvstore-store-hold-max-blocks) apply only to write-through streaming "
            "to a local Host L2 on the fused role");
    }
    if (shared_l2_config) {
        shared_l2_config->Validate();
        // A lookup asks for a prompt's cacheable prefix, and a write stores
        // what prefix caching publishes.
        if (disable_prefix_cache) {
            throw std::invalid_argument("Scheduler: shared L2 requires prefix caching");
        }
        if (enable_l3_storage) {
            throw std::invalid_argument("Scheduler: shared L2 excludes L3 storage");
        }
        if (!HasHostCache()) {
            throw std::invalid_argument("Scheduler: shared L2 requires a Host L2 cache");
        }
        if (role == Role::kD) {
            throw std::invalid_argument("Scheduler: the decode role does not use shared L2");
        }
        // The pool is written from the publication store queue. An eviction
        // write-back must precede the page's reuse in its own plan, which a
        // remote write cannot.
        if (host_write_policy != HostWritePolicy::kWriteThrough) {
            throw std::invalid_argument("Scheduler: shared L2 requires host_write_policy WriteThrough");
        }
        // A retraction image's L2 leg would write into the proxy, which holds
        // no bytes.
        if (HasRetractionSnapshots()) {
            throw std::invalid_argument(
                "Scheduler: shared L2 ranks never retract and take no snapshot pool (--retraction-snapshot-host-gb "
                "must be 0)");
        }
        // A peer holder would export the proxy's Host entries, which hold no
        // bytes for the reader.
        if (peer_config) {
            throw std::invalid_argument("Scheduler: shared L2 excludes peer prefix sharing");
        }
        for (const CacheGroupConfig& group : cache_groups) {
            if (group.shard_count != 1) {
                throw std::invalid_argument("Scheduler: shared L2 requires replicated groups");
            }
        }
    }
    // Write-back needs no KV-parallel check: each Host block takes its Device
    // block's bucket (docs/design/scheduler.md §5).
    //
    // Device copies read their sources before any copy in the plan overwrites
    // those bytes, including when another group reuses the same LCM block.
    if (host_write_policy == HostWritePolicy::kWriteBack) {
        if (!HasHostCache()) {
            throw std::invalid_argument("Scheduler: host_write_policy WriteBack requires a Host L2 cache");
        }
        if (enable_l3_storage) {
            throw std::invalid_argument("Scheduler: host_write_policy WriteBack excludes L3 storage");
        }
        // BoundaryTree::Node::written_back_group_bits keeps one bit per group.
        if (cache_groups.size() > 64) {
            throw std::invalid_argument("Scheduler: host_write_policy WriteBack supports at most 64 cache groups");
        }
    }
    // The snapshot pool is stated explicitly on every role: the null page
    // alone (and no slots) says "never retract", anything more needs slots.
    // The messages name the binding field and the server arg that sets it,
    // because the runtime surfaces them verbatim at startup.
    if (snapshot_allocator.total_pages < 1) {
        throw std::invalid_argument(
            "Scheduler: snapshot_allocator.total_pages (num_snapshot_pages, from --retraction-snapshot-host-gb) "
            "must include the null page: 1 means the engine never retracts");
    }
    if (max_retracted_requests < 0) {
        throw std::invalid_argument(
            "Scheduler: max_retracted_requests (--retraction-snapshot-max-requests) must be >= 0");
    }
    if (HasRetractionSnapshots() != (max_retracted_requests > 0)) {
        throw std::invalid_argument(
            "Scheduler: a snapshot pool above the null page (num_snapshot_pages > 1, from "
            "--retraction-snapshot-host-gb) requires max_retracted_requests > 0 "
            "(--retraction-snapshot-max-requests), and max_retracted_requests > 0 requires a snapshot pool");
    }
    if (role == Role::kP && HasRetractionSnapshots()) {
        throw std::invalid_argument(
            "Scheduler: the P role never retracts and takes no snapshot pool (--retraction-snapshot-host-gb "
            "must be 0 on the prefill role)");
    }
    // The knob retracts through the same path capacity pressure uses, and
    // that path needs somewhere to put the image.
    // Its magnitude is the period; INT32_MIN has none in int32.
    if (debug_force_retraction_interval == std::numeric_limits<std::int32_t>::min()) {
        throw std::invalid_argument(
            "Scheduler: debug_force_retraction_interval (--debug-force-retraction-interval) must be in "
            "[-INT32_MAX, INT32_MAX]");
    }
    if (debug_force_retraction_interval != 0 && !HasRetractionSnapshots()) {
        throw std::invalid_argument(
            "Scheduler: debug_force_retraction_interval (--debug-force-retraction-interval) requires a snapshot "
            "pool (--retraction-snapshot-host-gb > 0): without one nothing can be retracted");
    }
    if (debug_force_retraction_max_per_request &&
        (*debug_force_retraction_max_per_request <= 0 || debug_force_retraction_interval == 0)) {
        throw std::invalid_argument(
            "Scheduler: debug_force_retraction_max_per_request (--debug-force-retraction-max-per-request) "
            "must be positive and requires a nonzero --debug-force-retraction-interval");
    }
    if (async_retract_device_headroom_parents < 0) {
        throw std::invalid_argument("Scheduler: async_retract_device_headroom_parents must be >= 0");
    }
    if (async_retract_device_headroom_parents > 0) {
        if (!HasRetractionSnapshots()) {
            throw std::invalid_argument(
                "Scheduler: async_retract_device_headroom_parents requires retraction snapshots to be enabled");
        }
        if (async_retract_device_headroom_parents >= device_allocator.NumUsableBlocks()) {
            throw std::invalid_argument(
                "Scheduler: async_retract_device_headroom_parents must be less than usable Device LCM blocks");
        }
    }
    if (prefill_decode_interval < 0) {
        throw std::invalid_argument("Scheduler: prefill_decode_interval (--prefill-decode-interval) must be >= 0");
    }
    if (prefill_decode_min_interval < 0) {
        throw std::invalid_argument(
            "Scheduler: prefill_decode_min_interval (--prefill-decode-min-interval) must be >= 0");
    }
    // Only the fused role runs local prefill rounds and decodes on one engine.
    if (prefill_decode_interval != 0 && role != Role::kFused) {
        throw std::invalid_argument(
            "Scheduler: prefill_decode_interval (--prefill-decode-interval) applies to the fused role only: a P "
            "node runs no decodes and a D node no local prefill");
    }
    if (prefill_decode_min_interval != 0 && role != Role::kFused) {
        throw std::invalid_argument(
            "Scheduler: prefill_decode_min_interval (--prefill-decode-min-interval) applies to the fused role only: "
            "a P node runs no decodes and a D node no local prefill");
    }
    if (max_consecutive_prefill_rounds < 0) {
        throw std::invalid_argument(
            "Scheduler: max_consecutive_prefill_rounds (--max-consecutive-prefill-rounds) must be >= 0");
    }
    // The cap bounds how long an overdue prompt may suspend the interval:
    // without an interval there is nothing to suspend.
    if (max_consecutive_prefill_rounds != 0 && prefill_decode_interval == 0) {
        throw std::invalid_argument(
            "Scheduler: max_consecutive_prefill_rounds (--max-consecutive-prefill-rounds) requires "
            "prefill_decode_interval (--prefill-decode-interval) > 0");
    }
    if (prefill_interval_min_decoding < 0) {
        throw std::invalid_argument(
            "Scheduler: prefill_interval_min_decoding (--prefill-interval-min-decoding) must be >= 0");
    }
    if (prefill_interval_min_decoding != 0 && role != Role::kFused) {
        throw std::invalid_argument(
            "Scheduler: prefill_interval_min_decoding (--prefill-interval-min-decoding) applies to the fused role "
            "only: a P node runs no decodes and a D node no local prefill");
    }
    // Below the threshold the cap is what bounds how long running decodes
    // stall, so the threshold needs one (and the cap needs the interval).
    if (prefill_interval_min_decoding != 0 && max_consecutive_prefill_rounds == 0) {
        throw std::invalid_argument(
            "Scheduler: prefill_interval_min_decoding (--prefill-interval-min-decoding) requires "
            "max_consecutive_prefill_rounds (--max-consecutive-prefill-rounds) > 0");
    }
    if (!snapshot_group_packing.empty() && !HasSnapshotPool()) {
        throw std::invalid_argument("Scheduler: snapshot packing requires a snapshot pool");
    }
    const auto validate_packing = [&](const auto& packing, std::int64_t parents) {
        if (packing.size() != cache_groups.size()) {
            throw std::invalid_argument("Scheduler: Host pools require explicit packing for every cache group");
        }
        for (std::size_t i = 0; i < cache_groups.size(); ++i) {
            if (packing[i] <= 0 || packing[i] % cache_groups[i].shard_count != 0) {
                throw std::invalid_argument("Scheduler: Host packing must be positive and divisible by shard_count");
            }
            if (parents * packing[i] > std::numeric_limits<std::int32_t>::max()) {
                throw std::invalid_argument("Scheduler: Host cache block ids exceed int32 range");
            }
        }
    };
    if (HasHostPool() || HasSnapshotPool()) {
        validate_packing(host_group_packing,
                         std::max(host_allocator.NumUsableBlocks(), disk_allocator.NumUsableBlocks()));
        if (HasSnapshotPool()) validate_packing(SnapshotGroupPacking(), snapshot_allocator.NumUsableBlocks());
    } else if (!host_group_packing.empty()) {
        throw std::invalid_argument("Scheduler: Host packing requires a Host or snapshot pool");
    }
    if (has_host_primary) {
        const std::int64_t usable_host_parents = host_allocator.NumUsableBlocks();
        for (std::size_t i = 0; i < cache_groups.size(); ++i) {
            if (cache_groups[i].primary_tier != CacheTier::kHost) continue;
            const std::int64_t required_pages =
                std::int64_t{1} + usable_host_parents * static_cast<std::int64_t>(host_group_packing[i]);
            if (static_cast<std::int64_t>(cache_groups[i].total_pages) < required_pages) {
                throw std::invalid_argument("Cache group '" + cache_groups[i].group_id +
                                            "': primary_tier=Host total_pages must cover null plus usable Host "
                                            "parents times host_group_packing");
            }
        }
    }
}

void SchedulerConfig::ValidateCapacityInputs() const {
    if (prefix_granularity <= 0) {
        throw std::invalid_argument("Scheduler: prefix_granularity must be > 0");
    }
    if (cache_groups.empty()) {
        throw std::invalid_argument("Scheduler: at least one cache group is required");
    }
    if (max_batch_size < 0) {
        throw std::invalid_argument("Scheduler: max_batch_size must be >= 0");
    }
    if (max_resident_requests < max_batch_size ||
        max_resident_requests > std::numeric_limits<std::int32_t>::max() - 2) {
        throw std::invalid_argument(
            "Scheduler: max_resident_requests must cover max_batch_size and leave room for null and padding rows");
    }
    if (role != Role::kD && max_resident_requests != max_batch_size) {
        throw std::invalid_argument("Scheduler: extra resident requests require the decode role");
    }
    if (checkpoint_retention_requests &&
        (*checkpoint_retention_requests < 0 || *checkpoint_retention_requests > kMaxCheckpointRetentionRequests)) {
        throw std::invalid_argument("Scheduler: checkpoint_retention_requests must be in [0, " +
                                    std::to_string(kMaxCheckpointRetentionRequests) + "]");
    }
    if (checkpoint_retention_leaf_distance < 0 || checkpoint_retention_leaf_distance >= kMaxCheckpointDistance) {
        throw std::invalid_argument("Scheduler: checkpoint_retention_leaf_distance must be in [0, " +
                                    std::to_string(kMaxCheckpointDistance - 1) + "]");
    }
    if (decode_input_tokens < 0) {
        throw std::invalid_argument("Scheduler: decode_input_tokens must be >= 0");
    }
    if (max_scheduled_tokens <= 0) {
        throw std::invalid_argument("Scheduler: max_scheduled_tokens must be > 0");
    }
    if (overlap_schedule_depth < 0 || overlap_schedule_depth > 1) {
        throw std::invalid_argument("Scheduler: overlap_schedule_depth must be 0 or 1");
    }
    if (overlap_schedule_depth > 0 && decode_input_tokens == 0) {
        throw std::invalid_argument("Scheduler: overlapped decode requires decode_input_tokens > 0");
    }
    std::int32_t replay_window_tokens = 0;
    std::int32_t checkpoint_granularity = 1;
    for (const CacheGroupConfig& group : cache_groups) {
        validateGroupCapacityInputs(*this, group);
        if (group.checkpoint_granularity > 1) {
            if (checkpoint_granularity != 1 && checkpoint_granularity != group.checkpoint_granularity) {
                throw std::invalid_argument("restricted State groups must use the same checkpoint_granularity");
            }
            checkpoint_granularity = group.checkpoint_granularity;
        }
        if (group.replayable) {
            replay_window_tokens = std::max(replay_window_tokens, *group.sliding_window_tokens);
        }
        if (group.sink_tokens > 0 && *group.sliding_window_tokens < prefix_granularity) {
            // The window then needs every block of a tail, so a tail in the
            // sink's page holds the sink blocks too (CacheCoordinator).
            throw std::invalid_argument("Cache group '" + group.group_id +
                                        "': a group with sink_tokens needs sliding_window_tokens >= "
                                        "prefix_granularity");
        }
    }
    if (replay_window_tokens > 0 && checkpoint_granularity > 1) {
        throw std::invalid_argument("aligned State checkpoints do not support bounded replay groups");
    }
    if (replay_window_tokens > 0) {
        // A prefix hit re-feeds up to one replay window and must still carry
        // the prompt's final window whole, or at least a prefix page of new
        // tokens when the window is smaller than a page.
        if (max_scheduled_tokens <
            std::int64_t{replay_window_tokens} + std::max(replay_window_tokens, prefix_granularity)) {
            throw std::invalid_argument(
                "Scheduler: max_scheduled_tokens must cover the replayable groups' largest sliding_window_tokens "
                "plus max(that window, prefix_granularity)");
        }
    }
}

}  // namespace tokenspeed
