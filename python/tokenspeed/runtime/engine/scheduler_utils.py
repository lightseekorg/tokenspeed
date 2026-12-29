# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""What the data plane and the rank setup read off the C++ scheduler: its
config, its cache geometry and groups, the cache ops a plan carries and
their acknowledgments, and the block tables a forward reads."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np
import torch
from tokenspeed_engine.scheduler import (
    Cache,
    CacheGroupConfig,
    CacheTier,
    DiskConfig,
    SchedulerConfig,
    SharedL2Config,
    StorageConfig,
)

from tokenspeed.runtime.cache.transfer.ops import (
    CacheTransfer,
    HostTier,
    PrefixLoadOp,
    PrefixLoadTelemetry,
    RestoreOp,
    RestoreTelemetry,
    SnapshotOp,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.cache_runtime import (
    require_positive_int,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.scheduler_bridge import (
    cache_group_config,
    scheduler_role,
)

# The data plane reports Host cache and state commit ACKs as ``(kind, op_id)``.
_CACHE_EVENT_TYPES = frozenset(
    {
        "WriteBackDoneEvent",
        "LoadBackDoneEvent",
        "SnapshotDoneEvent",
        "RestoreDoneEvent",
        "StateCommitDoneEvent",
    }
)
# make_config's host_write_policy names; ServerArgs validates the flag.
_HOST_WRITE_POLICIES = {
    "write_through": SchedulerConfig.HostWritePolicy.WriteThrough,
    "write_back": SchedulerConfig.HostWritePolicy.WriteBack,
}
# make_config's decode_allocation_policy names; ServerArgs validates the flag
# and SchedulerConfig::Validate the role it is given on.
_DECODE_ALLOCATION_POLICIES = {
    "early": SchedulerConfig.DecodeAllocationPolicy.Early,
    "deferred": SchedulerConfig.DecodeAllocationPolicy.Deferred,
}

# Whether this engine wheel's scheduler has the Host store hold. An older wheel
# has no hold fields (and holds nothing); its nanobind SchedulerConfig refuses
# new attributes.
_BINDING_HOLDS_HOST_STORES = hasattr(SchedulerConfig, "host_store_hold_max_plans")


def set_store_hold_caps(
    cfg: Any,
    max_plans: int | None,
    max_blocks: int | None,
    *,
    binding_holds: bool,
) -> None:
    """Pass the Host store hold's caps (``ServerArgs.store_hold_caps``) to a
    scheduler config.

    Args:
        cfg: the ``SchedulerConfig`` being built.
        max_plans, max_blocks: the caps, or None for each where no pinned Host
            store exists (Validate accepts none, or 0 and 0, there and refuses
            positive caps).
        binding_holds: whether ``cfg``'s binding has the hold fields. Without
            them no cap is set, which holds nothing as 0 and 0 would; positive
            caps raise instead of being dropped.
    """
    if not binding_holds:
        if (max_plans, max_blocks) not in ((None, None), (0, 0)):
            raise ValueError(
                "this tokenspeed-engine build has no Host store hold; "
                "--kvstore-store-hold-max-plans and --kvstore-store-hold-max-blocks "
                "need a newer engine"
            )
        return
    if max_plans is not None:
        cfg.host_store_hold_max_plans = max_plans
    if max_blocks is not None:
        cfg.host_store_hold_max_blocks = max_blocks


def engram_context_len(text_config) -> int:
    """Select caller-owned Engram inputs, not Qwen4's LCM-owned PLE state."""
    if not getattr(text_config, "engram_layer_ids", ()):
        return 0
    if getattr(text_config, "ngram_context_len", None) != 3:
        raise ValueError("Engram requires hf_text_config.ngram_context_len = 3")
    return text_config.ngram_context_len


@dataclass(frozen=True)
class SchedulerCacheGeometry:
    prefix_granularity: int
    num_device_pages: int
    num_usable_pages: int
    token_capacity: int


def scheduler_cache_geometry_from_pool(pool: Any) -> SchedulerCacheGeometry:
    """Project the arena's published contract onto scheduler page counts.

    The contract is the only source: the arena publishes it for every pool,
    so there is no pool-side copy to prefer and no server-args fallback to
    reconcile against.
    """
    contract = pool.arena.runtime_contract
    num_lcm_blocks = require_positive_int(
        "contract.num_lcm_blocks", contract.num_lcm_blocks
    )
    return SchedulerCacheGeometry(
        prefix_granularity=contract.prefix_granularity,
        # Parent 0 is reserved as the null LCM block.
        num_device_pages=num_lcm_blocks + 1,
        num_usable_pages=num_lcm_blocks,
        token_capacity=contract.token_capacity,
    )


def make_config(
    num_device_pages: int,
    max_scheduled_tokens: int,
    max_batch_size: int,
    prefix_granularity: int,
    num_host_pages: int,
    disable_l2_cache: bool,
    enable_l3_storage: bool,
    role: str,
    *,
    prefix_cache_evict_policy: str,
    evict_host_tail_checkpoints_first: bool,
    prefix_cache_gds_prefill_cost: Sequence[float] | None,
    prefix_cache_gds_disk_block_costs: Sequence[float],
    max_resident_requests: int,
    num_snapshot_pages: int,
    host_group_packing: Sequence[int],
    max_retracted_requests: int,
    storage_config: StorageConfig | None,
    num_disk_pages: int,
    disk_config: DiskConfig | None,
    host_write_policy: str,
    host_store_hold_max_plans: int | None,
    host_store_hold_max_blocks: int | None,
    prefill_decode_interval: int,
    prefill_decode_min_interval: int,
    max_consecutive_prefill_rounds: int,
    prefill_interval_min_decoding: int,
    decode_allocation_policy: str | None = None,
    debug_force_retraction_interval: int = 0,
    debug_force_retraction_max_per_request: int | None = None,
    enable_kv_cache_events: bool = False,
    decode_input_tokens: int = 1,
    overlap_schedule_depth: int = 0,
    disable_prefix_cache: bool = False,
    cache_groups: Sequence[CacheGroupConfig] | None = None,
    enable_mixed_prefill_decode: bool = False,
    enable_short_prefill_first: bool = False,
    prefill_scheduling_policy: str | None = None,
    prefix_replay_tokens: int = 0,
    state_checkpoint_in_forward: bool = False,
    demote_superseded_state_checkpoints: bool = False,
    drop_short_prompt_end_checkpoints: bool = False,
    max_kv_page_num: int = 0,
    checkpoint_retention_requests: int | None = None,
    checkpoint_retention_leaf_distance: int | None = None,
    prefill_chunk_yield_tokens: int = 0,
    kv_cache_proactive_eviction_watermark: float | None = None,
    kv_cache_proactive_eviction_fraction: float | None = None,
    shared_l2_config: SharedL2Config | None = None,
    retraction_parent_reserve: int = 0,
    async_retract_device_headroom_parents: int = 0,
    host_affinity_threshold_pages: int = 32,
) -> SchedulerConfig:
    """Build the C++ scheduler's configuration.

    Args:
        num_device_pages: Device LCM blocks including the null page.
        max_scheduled_tokens: Per-step prefill token budget.
        enable_short_prefill_first: Legacy selector temporarily retained for
            compatibility. New callers should select "short-prefill-first"
            with prefill_scheduling_policy; existing callers should migrate.
            With no explicit selection, False preserves submission order.
        prefill_scheduling_policy: Explicit "fifo" or "short-prefill-first"
            selection. None preserves enable_short_prefill_first and does not
            require a scheduler wheel that supports the explicit selector.
            Cannot be combined with enable_short_prefill_first=True.
        max_batch_size: Per-rank batch slots -- the most requests this rank
            runs at once (``--max-num-seqs`` over the attention-DP ranks).
        max_resident_requests: Per-rank requests that may own a request slot,
            including requests waiting for remote KV or their first decode.
        prefix_granularity: Prefix-hash page size in tokens.
        num_host_pages: Host L2 LCM blocks including the null page; 0 without
            the L2 tier.
        disable_l2_cache: No Host L2 tier.
        enable_l3_storage: An L3 store backs the L2 tier.
        role: ``server_args.disaggregation_mode``.
        num_snapshot_pages: The retraction snapshot pool's LCM blocks
            including the null page (``DeviceSpecs.num_snapshot_pages``).
            Required on every role: 1 -- the null page alone -- means no
            image can be taken, so a capacity-blocked round aborts the newest
            resident instead of suspending anyone; more enables suspend and
            restore on the fused and decode roles (the prefill role refuses a
            pool).
        host_group_packing: Virtual children per compact Host parent in
            scheduler group order; empty when both Host pools are absent.
        max_retracted_requests: Slot-state arena rows, hence the most
            requests suspended at once; positive exactly when a pool exists.
            A victim whose image does not fit the Host (L2 pins, pool, rows)
            is aborted by the scheduler instead of imaged.
        storage_config: Explicit asynchronous L3 budgets, or None without L3.
        num_disk_pages: The Disk tier's LCM blocks including the null page;
            0 without the tier (``docs/rfcs/0006-disk-tier.md``).
        disk_config: The Disk tier's limits (``cache/disk.py``), present
            exactly with the tier.
        host_write_policy: ``--kvstore-write-policy``: ``"write_through"``
            streams published entries to Host (at chunk ends, the prompt end
            and finish); ``"write_back"`` writes back what an admission or a
            restore evicts, in the same plan (``SchedulerConfig::Validate``
            refuses it where it cannot run). Required on every role; without a
            Host tier write_through has no effect, and the decode role's Host
            tier holds retraction images only.
        host_store_hold_max_plans: The Host store hold
            (``ServerArgs.store_hold_caps``): the most plans a write-through
            Host store may wait for a plan that carries other cache work.
            Required where write-through streams to a local Host L2 (fused
            and prefill roles; 0 holds nothing), and positive on the fused
            role only. Elsewhere None or 0 (with a block cap of 0):
            ``SchedulerConfig::Validate`` refuses positive caps there.
        host_store_hold_max_blocks: With host_store_hold_max_plans, the most
            block transfers (Device pages pinned) held stores may copy before
            a plan emits them all.
        evict_host_tail_checkpoints_first: With local LRU write-back, evict
            dirty Host-only partial-page State checkpoints before other dirty entries.
        kv_cache_proactive_eviction_watermark: Target KV occupancy. Set together
            with the fraction or omit both to disable proactive eviction.
        kv_cache_proactive_eviction_fraction: Fraction of the headroom deficit
            to reclaim each round.
        prefill_decode_interval: ``--prefill-decode-interval``: decode rounds
            owed to the running decodes after each round that schedules a
            prefill chunk, unless no decode can run, and the most rounds it
            holds any one prompt back in total; 0 is off. Fused role only.
        prefill_decode_min_interval: ``--prefill-decode-min-interval``:
            decode rounds owed after each round that schedules a prefill
            chunk, unless no decode can run, even while an overdue prompt
            suspends the interval; 0 is off. Fused role only.
        max_consecutive_prefill_rounds: ``--max-consecutive-prefill-rounds``:
            with the interval, the most back-to-back prefill rounds that
            hold a decode back while an overdue prompt suspends it; the round
            that reaches it owes the decodes the whole interval again, and a
            prompt's held-back count restarts whenever one of its chunks
            runs. 0 keeps the unbounded suspension. Fused role only.
        prefill_interval_min_decoding: ``--prefill-interval-min-decoding``:
            a round owes the intervals' decode rounds only while at least
            this many requests are ready to decode; below it,
            max_consecutive_prefill_rounds back-to-back prefill rounds that
            hold a decode back are still followed by one decode round. 0
            always owes them. Fused role only.
        decode_allocation_policy:
            ``--disaggregation-decode-allocation-policy``, a prefill-role
            setting and None on every other role: ``"early"``, which None is
            on the prefill role, admits a prompt once its Decode destination
            is allocated; ``"deferred"`` admits it without waiting for the
            destination and holds only its KV transfer for it.
        debug_force_retraction_interval: ``--debug-force-retraction-interval``:
            0 is off; every ``|N|`` plans the scheduler retracts the oldest
            quiescent Decoding (``N > 0``) or Prefilling (``N < 0``) request
            without capacity pressure. A test knob, never set in serving.
        debug_force_retraction_max_per_request: Optional positive bound on
            successfully imaged forced retractions per admission. None preserves
            unlimited forcing; capacity recovery does not consult this bound.
        enable_kv_cache_events: Publish KV cache events.
        decode_input_tokens: Verify width per decode step.
        overlap_schedule_depth: Dispatched-but-uncommitted plans allowed.
        disable_prefix_cache: No prefix matching at admission. Computed
            pages are then published only for a retraction's image, so a
            finished request's pages return to the pool.
        cache_groups: The arena's scheduler group configs.
        enable_mixed_prefill_decode: Mixed prefill/decode batches.
        prefix_replay_tokens: Prompt tail recomputed after a prefix hit.
        state_checkpoint_in_forward:
            ``--enable-state-checkpoint-in-forward``: the prefill forward that
            spans a long prompt's last prefix-page boundary before its replay
            tail also writes the State checkpoint there, and no KV tail and no
            State checkpoint is published at a prompt end that checkpoint
            covers (prefill and fused roles) or at a fused finish past the
            prompt end. Requires prefix caching.
        demote_superseded_state_checkpoints:
            On with ``--enable-state-checkpoint-in-forward``: a finish that
            publishes an in-forward State checkpoint demotes the one its
            conversation published two turns back, unless another request
            shares it. Requires ``state_checkpoint_in_forward`` outside the
            decode role.
        drop_short_prompt_end_checkpoints:
            On a prefill server with ``--enable-state-checkpoint-in-forward``:
            when a prompt is too short for the in-forward checkpoint and
            ends inside a page, no KV tail and no State checkpoint is
            published at its end. Requires ``state_checkpoint_in_forward``
            and the prefill role.
        max_kv_page_num: Per-local-prefill-batch budget for the sum of
            ``ceil((cached prefix + current chunk) / prefix_granularity)``
            across requests. 0 leaves the budget unbounded. Derived from
            ``--chunk-prefill-kv-size``.
        checkpoint_retention_requests: ``--checkpoint-retention-requests``:
            under cache pressure a hybrid model's State checkpoint that a later
            request's checkpoint extends ranks as if last used this many new
            requests ago (0 ranks every cache entry by its own use). None keeps the
            scheduler's default, 16 times ``max_batch_size``, which is
            ``--max-num-seqs`` per attention-DP rank.
        checkpoint_retention_leaf_distance:
            ``--checkpoint-retention-leaf-distance``: checkpoints within this
            many later requests of the newest on their branch rank as it does. None keeps the
            scheduler's default, 0.
        prefill_chunk_yield_tokens:
            ``--prefill-chunk-yield-tokens``: the most tokens a prefill chunk
            that cannot finish its prompt gives up, page-aligned, so that
            bootstrapped prompts waiting behind it that fit whole run in the
            same forward. 0 is off: no chunk gives way; the prefill role only,
            at most half of ``max_scheduled_tokens``
            (``SchedulerConfig::Validate`` refuses it elsewhere). The prefill
            role fills the budget a chunk leaves on its own whatever this
            value (docs/design/scheduler.md section 1.1).
        shared_l2_config: With a shared L2 pool as the Host tier
            (``--shared-l2-config``), the scheduler's limits on its writes, a
            ``SharedL2Config``: the Host pages are then the pool's proxy and
            hold no bytes. None without a pool.
        retraction_parent_reserve: Host parent pages reserved for retraction
            snapshots inside a unified Host pool.
        async_retract_device_headroom_parents: Device parent headroom kept free
            for proactive asynchronous source-pinned retractions (0 disables).
        host_affinity_threshold_pages: Pages a ``primary_tier=Host`` request
            must reach before graduating from shared tier-0 partial parents to
            dedicated tier-1 Request-Affinity parents in unified HostPool.
    """
    if prefill_scheduling_policy is not None and enable_short_prefill_first:
        raise ValueError(
            "--prefill-scheduling-policy cannot be combined with "
            "--enable-short-prefill-first; choose one prefill policy"
        )
    if not 0 <= prefix_replay_tokens <= (1 << 31) - 1:
        raise ValueError(
            "prefix_replay_tokens must fit a non-negative int32; "
            f"got {prefix_replay_tokens}."
        )
    if num_snapshot_pages < 1:
        raise ValueError(
            "num_snapshot_pages must include the null page (1 = no pool); "
            f"got {num_snapshot_pages}."
        )
    has_host_primary = bool(
        cache_groups and any(g.primary_tier == CacheTier.Host for g in cache_groups)
    )
    has_host_cache = (not disable_l2_cache) and num_host_pages > 1
    has_host_pool = has_host_cache or (has_host_primary and num_host_pages > 1)
    uses_unified_host_snapshots = (
        num_snapshot_pages == 1
        and max_retracted_requests > 0
        and shared_l2_config is None
        and ((has_host_primary and has_host_pool) or has_host_cache)
    )
    if not uses_unified_host_snapshots and (num_snapshot_pages > 1) != (
        max_retracted_requests > 0
    ):
        raise ValueError(
            "a retraction snapshot pool and its slot-state rows go together; got "
            f"num_snapshot_pages={num_snapshot_pages}, "
            f"max_retracted_requests={max_retracted_requests}."
        )
    for name, value, minimum, label in (
        (
            "async_retract_device_headroom_parents",
            async_retract_device_headroom_parents,
            0,
            "non-negative",
        ),
        (
            "host_affinity_threshold_pages",
            host_affinity_threshold_pages,
            1,
            "positive",
        ),
    ):
        if type(value) is not int or not minimum <= value <= (1 << 31) - 1:
            raise ValueError(f"{name} must fit a {label} int32; got {value!r}.")
    if (storage_config is not None) != enable_l3_storage:
        raise ValueError("storage_config is required exactly when L3 is enabled")
    if prefill_chunk_yield_tokens < 0:
        raise ValueError(
            "prefill_chunk_yield_tokens must be non-negative; "
            f"got {prefill_chunk_yield_tokens}."
        )
    cfg = SchedulerConfig()
    cfg.num_device_pages = num_device_pages
    cfg.max_scheduled_tokens = max_scheduled_tokens
    if max_kv_page_num:
        cfg.max_kv_page_num = max_kv_page_num
    cfg.max_batch_size = max_batch_size
    cfg.max_resident_requests = max_resident_requests
    cfg.prefix_granularity = prefix_granularity

    cfg.num_host_pages = num_host_pages
    cfg.num_snapshot_pages = num_snapshot_pages
    cfg.host_group_packing = list(host_group_packing)
    cfg.retraction_parent_reserve = retraction_parent_reserve
    cfg.async_retract_device_headroom_parents = async_retract_device_headroom_parents
    cfg.host_affinity_threshold_pages = host_affinity_threshold_pages
    cfg.max_retracted_requests = max_retracted_requests
    cfg.debug_force_retraction_interval = debug_force_retraction_interval
    cfg.debug_force_retraction_max_per_request = debug_force_retraction_max_per_request
    cfg.storage_config = storage_config
    cfg.enable_l3_storage = enable_l3_storage
    if (disk_config is not None) != (num_disk_pages > 1):
        raise ValueError("disk_config is required exactly with a Disk tier")
    cfg.num_disk_pages = num_disk_pages
    cfg.disk_config = disk_config
    cfg.enable_kv_cache_events = enable_kv_cache_events

    cfg.role = scheduler_role(role)
    if decode_allocation_policy is not None:
        cfg.decode_allocation_policy = _DECODE_ALLOCATION_POLICIES[
            decode_allocation_policy
        ]
    cfg.decode_input_tokens = decode_input_tokens
    cfg.overlap_schedule_depth = overlap_schedule_depth
    cfg.disable_prefix_cache = disable_prefix_cache
    cfg.prefix_replay_tokens = prefix_replay_tokens
    # Leave optional features at the binding's defaults on older engines.
    # Explicit opt-ins still raise if the installed binding cannot support them.
    if state_checkpoint_in_forward:
        cfg.state_checkpoint_in_forward = True
    if demote_superseded_state_checkpoints:
        cfg.demote_superseded_state_checkpoints = True
    if drop_short_prompt_end_checkpoints:
        cfg.drop_short_prompt_end_checkpoints = True
    if prefix_cache_evict_policy != "lru":
        cfg.prefix_cache_evict_policy = prefix_cache_evict_policy
    if kv_cache_proactive_eviction_watermark is not None:
        cfg.kv_cache_proactive_eviction_watermark = (
            kv_cache_proactive_eviction_watermark
        )
    if kv_cache_proactive_eviction_fraction is not None:
        cfg.kv_cache_proactive_eviction_fraction = kv_cache_proactive_eviction_fraction
    if evict_host_tail_checkpoints_first:
        cfg.evict_host_tail_checkpoints_first = True
    if prefix_cache_gds_prefill_cost is not None:
        cfg.prefix_cache_gds_prefill_cost = prefix_cache_gds_prefill_cost
    if prefix_cache_gds_disk_block_costs:
        cfg.prefix_cache_gds_disk_block_costs = list(prefix_cache_gds_disk_block_costs)
    if checkpoint_retention_requests is not None:
        # Set only when given, as above: an older scheduler wheel keeps its
        # plain LRU by default and refuses an explicit value.
        cfg.checkpoint_retention_requests = checkpoint_retention_requests
    if checkpoint_retention_leaf_distance is not None:
        cfg.checkpoint_retention_leaf_distance = checkpoint_retention_leaf_distance
    if prefill_chunk_yield_tokens:
        # Set only when on, for the same reason.
        cfg.prefill_chunk_yield_tokens = prefill_chunk_yield_tokens
    if shared_l2_config is not None:
        # Likewise set only with a pool.
        cfg.shared_l2_config = shared_l2_config
    cfg.disable_l2_cache = disable_l2_cache
    cfg.host_write_policy = _HOST_WRITE_POLICIES[host_write_policy]
    set_store_hold_caps(
        cfg,
        host_store_hold_max_plans,
        host_store_hold_max_blocks,
        binding_holds=_BINDING_HOLDS_HOST_STORES,
    )

    cfg.enable_mixed_prefill_decode = enable_mixed_prefill_decode
    if prefill_decode_interval:
        # Set only when on, like state_checkpoint_in_forward: a scheduler
        # wheel without the field still runs the default.
        cfg.prefill_decode_interval = prefill_decode_interval
    if prefill_decode_min_interval:
        # Set only when on, for the same reason.
        cfg.prefill_decode_min_interval = prefill_decode_min_interval
    if max_consecutive_prefill_rounds:
        # Set only when on, for the same reason.
        cfg.max_consecutive_prefill_rounds = max_consecutive_prefill_rounds
    if prefill_interval_min_decoding:
        # Set only when on, for the same reason.
        cfg.prefill_interval_min_decoding = prefill_interval_min_decoding
    if prefill_scheduling_policy is not None:
        # Resolve only an explicit selection: older wheels keep their default
        # and legacy flag behavior, but must reject an unsupported new choice.
        policies = {
            "fifo": SchedulerConfig.PrefillSchedulingPolicy.Fifo,
            "short-prefill-first": SchedulerConfig.PrefillSchedulingPolicy.ShortPrefillFirst,
        }
        cfg.prefill_scheduling_policy = policies[prefill_scheduling_policy]
    if enable_short_prefill_first:
        # Older scheduler wheels retain FIFO and reject an explicit opt-in.
        cfg.enable_short_prefill_first = True
    if cache_groups:
        cfg.cache_groups = list(cache_groups)
    return cfg


def pool_to_cache_groups(pool: Any) -> list:
    """Convert a cache's published contract into scheduler group configs."""
    # The arena is the sole publisher, so there is exactly one source here --
    # no fallback to pool-side copies of the same specs.
    contract = pool.arena.runtime_contract
    counts = contract.virtual_block_counts
    packing = contract.virtual_packing
    return [
        cache_group_config(
            spec,
            total_pages=counts[spec.group_id],
            cache_blocks_per_lcm_block=packing[spec.group_id],
            primary_tier=(
                CacheTier.Host
                if spec.group_id in contract.independent_group_ids
                else CacheTier.Device
            ),
        )
        for spec in contract.group_specs
    ]


def should_use_overlap_schedule(
    *,
    disable_overlap_schedule: bool,
    disaggregation_mode: str,
) -> bool:
    """Return whether the runtime runs the overlap schedule: a decode step
    dispatched before the previous one commits, with decode KV reserved for
    it (``overlap_schedule_depth``)."""

    if disable_overlap_schedule:
        return False
    if disaggregation_mode in ("prefill", "encode"):
        # The prefill role never decodes locally, so it has no decode step to
        # run ahead or reserve KV for; its chunks still run ahead of their
        # commits (resolve_in_flight_depth). Encode has no LM loop.
        return False
    return True


def resolve_in_flight_depth(
    *,
    disable_overlap_schedule: bool,
    disaggregation_mode: str,
    pp_size: int,
) -> int:
    """Return the event loop's in-flight depth: how many dispatched forwards
    may await commit at once (``docs/design/event-loop.md``, Principle 4).

    ``pp_size`` under pipeline parallelism, where the prefill chunk pipeline
    keeps one forward per stage in flight. At PP=1, 0 with
    ``disable_overlap_schedule`` (each forward commits in the round that
    dispatched it) or on an encode rank, which has no LM loop; otherwise 1:
    the control plane plans the next round, commits the previous forward and
    polls transfers while the GPU runs the dispatched one. On a role that
    decodes that is the overlap schedule. The prefill role runs ahead without
    it (``should_use_overlap_schedule``): its chunks need no decode KV
    reserved, and the scheduler holds a prompt's remote decode until the
    final chunk's result has landed.

    Args:
        disable_overlap_schedule: ``--disable-overlap-schedule``.
        disaggregation_mode: ``--disaggregation-mode``.
        pp_size: Pipeline-parallel stages.

    Returns:
        The in-flight depth.
    """
    if pp_size > 1:
        return pp_size
    if disable_overlap_schedule or disaggregation_mode == "encode":
        return 0
    return 1


def resolve_dspark_prefix_replay_tokens(
    *,
    speculative_algorithm: str | None,
    enable_prefix_caching: bool,
    has_host_tier: bool,
    disaggregation_mode: str,
    draft_model_path_use_base: bool,
    draft_model_config: Any | None,
) -> int:
    """Resolve the prompt tail needed to rebuild DSpark runtime state.

    A same-checkpoint DSpark draft advertises the requirement through its
    draft ``ModelConfig``; DeepSeek V4.1 advertises zero because its windows
    are cache resident. Same-checkpoint DSpark configurations without that
    capability remain fail-closed. External generic DSpark configurations
    keep their existing scheduler behavior until they advertise an
    equivalent contract. ``has_host_tier`` says whether the scheduler has a
    Host tier: the local Host L2, or a shared L2 pool in its place
    (``ServerArgs.has_host_tier``).
    """

    if speculative_algorithm != "DSPARK":
        return 0
    if draft_model_config is None:
        raise ValueError("DSPARK requires a resolved draft model configuration.")

    replay_tokens = getattr(draft_model_config, "dspark_prefix_replay_tokens", None)
    if replay_tokens is None:
        if draft_model_path_use_base:
            raise ValueError(
                "DSPARK same-checkpoint decoding requires a draft model that "
                "advertises captured-context replay support."
            )
        return 0

    replay_tokens = int(replay_tokens)
    if not 0 <= replay_tokens <= (1 << 31) - 1:
        raise ValueError(
            "DSPARK captured-context replay requirement must fit a non-negative "
            f"int32; got {replay_tokens}."
        )
    if replay_tokens == 0:
        # The draft's context lives in the KV cache and follows the prefix.
        return 0
    # A drafter-private context cannot be restored from the host tier, with or
    # without prefix reuse.
    if has_host_tier:
        raise ValueError(
            "DSPARK captured-context replay does not support KVStore or a "
            "shared L2 pool; use --disable-kvstore without --shared-l2-config."
        )
    if not enable_prefix_caching:
        return 0
    if disaggregation_mode != "null":
        raise ValueError(
            "DSPARK captured-context replay does not support disaggregated "
            f"serving; got role {disaggregation_mode!r}."
        )
    return replay_tokens


def cache_event_to_payload(event) -> dict:
    """A cache ACK as the payload the host's data plane reports
    (``HostDataPlane.poll_cache_events``).

    ``(kind, op_id)`` identifies a completed Host copy or state commit fence.
    """
    kind = type(event).__name__
    if kind not in _CACHE_EVENT_TYPES:
        raise ValueError(f"Unsupported cache event type: {kind}")
    payload = {
        "kind": kind,
        "op_id": int(event.op_id),
    }
    return payload


def _check_batch_rows(op, columns: Sequence[Sequence]) -> int:
    """The row count of a wire batch whose per-op columns must all agree."""
    lengths = {len(column) for column in columns}
    if len(lengths) != 1:
        raise ValueError(
            f"ragged {type(op).__name__} batch: column lengths {sorted(lengths)}"
        )
    return lengths.pop()


def _wire_transfers(
    op_id: int,
    groups: Sequence[int],
    sources: Sequence[int],
    destinations: Sequence[int],
    hashes: Sequence[str] | None,
    offsets: Sequence[int] | None,
) -> tuple[CacheTransfer, ...]:
    """One op's rows of a wire batch as ``CacheTransfer`` values."""
    if hashes is None:
        hashes = [""] * len(groups)
        offsets = [0] * len(groups)
    if not (
        len(groups) == len(sources) == len(destinations) == len(hashes) == len(offsets)
    ):
        raise ValueError(f"ragged cache operation {op_id}")
    return tuple(
        CacheTransfer(
            group_id=int(group),
            source_page=int(source),
            destination_page=int(destination),
            content_hash=str(content_hash),
            page_offset=int(page_offset),
        )
        for group, source, destination, content_hash, page_offset in zip(
            groups, sources, destinations, hashes, offsets
        )
    )


def _snapshot_batch_columns(op) -> tuple[Sequence, ...]:
    return (
        op.op_ids,
        op.request_ids,
        op.request_pool_indices,
        op.snapshot_slots,
        op.group_ids,
        op.src_pages,
        op.dst_pages,
    )


def snapshot_ops_from_wire(
    op, *, request_admission: Callable[[str], int]
) -> list[SnapshotOp]:
    """One ``SnapshotOp`` per request of a ``Cache.SnapshotOp`` batch."""
    rows = _check_batch_rows(op, _snapshot_batch_columns(op) + (op.source_pinned,))
    return [
        SnapshotOp(
            op_id=int(op.op_ids[i]),
            request_id=str(op.request_ids[i]),
            admission_id=request_admission(str(op.request_ids[i])),
            request_pool_index=int(op.request_pool_indices[i]),
            snapshot_slot=int(op.snapshot_slots[i]),
            transfers=_wire_transfers(
                int(op.op_ids[i]),
                op.group_ids[i],
                op.src_pages[i],
                op.dst_pages[i],
                None,
                None,
            ),
            source_pinned=bool(op.source_pinned[i]),
        )
        for i in range(rows)
    ]


def restore_ops_from_wire(
    op, *, request_admission: Callable[[str], int], record_observations: bool = False
) -> list[RestoreOp]:
    """One ``RestoreOp`` per request of a ``Cache.RestoreOp`` batch."""
    rows = _check_batch_rows(
        op,
        _snapshot_batch_columns(op)
        + (op.content_hashes, op.page_offsets, op.source_tiers)
        + ((op.telemetry,) if record_observations else ()),
    )
    ops = []
    for i in range(rows):
        transfers = _wire_transfers(
            int(op.op_ids[i]),
            op.group_ids[i],
            op.src_pages[i],
            op.dst_pages[i],
            op.content_hashes[i],
            op.page_offsets[i],
        )
        tiers = tuple(HostTier(int(tier)) for tier in op.source_tiers[i])
        if len(tiers) != len(transfers):
            raise ValueError(f"ragged cache operation {op.op_ids[i]}")
        telemetry = None
        if record_observations:
            value = op.telemetry[i]
            telemetry = RestoreTelemetry(
                admission_id=int(value.admission_id),
                op_generation=int(value.op_generation),
                previous_slot=int(value.previous_slot),
                previous_slot_generation=int(value.previous_slot_generation),
                slot_generation=int(value.slot_generation),
                slot_previous_admission_id=int(value.slot_previous_admission_id),
                restore_sequence=int(value.restore_sequence),
                committed_tokens=int(value.committed_tokens),
                computed_tokens=int(value.computed_tokens),
                prompt_tokens=int(value.prompt_tokens),
            )
            if telemetry.admission_id <= 0:
                raise ValueError(
                    "An observed restore requires a native admission identity"
                )
        ops.append(
            RestoreOp(
                op_id=int(op.op_ids[i]),
                request_id=str(op.request_ids[i]),
                admission_id=(
                    telemetry.admission_id
                    if telemetry is not None
                    else request_admission(str(op.request_ids[i]))
                ),
                request_pool_index=int(op.request_pool_indices[i]),
                snapshot_slot=int(op.snapshot_slots[i]),
                transfers=transfers,
                source_tier=tiers,
                telemetry=telemetry,
            )
        )
    return ops


def prefix_load_ops_from_wire(op: Cache.LoadBackOp) -> list[PrefixLoadOp]:
    """Freeze observed prefix-load identity with its actual operation rows."""
    count = _check_batch_rows(
        op,
        (
            op.op_ids,
            op.request_ids,
            op.telemetry,
            op.group_ids,
            op.src_pages,
            op.dst_pages,
            op.content_hashes,
            op.page_offsets,
        ),
    )
    result = []
    for index in range(count):
        value = op.telemetry[index]
        telemetry = PrefixLoadTelemetry(
            admission_id=int(value.admission_id),
            op_generation=int(value.op_generation),
            request_pool_index=int(value.request_pool_index),
            slot_generation=int(value.slot_generation),
        )
        if telemetry.admission_id <= 0:
            raise ValueError(
                "An observed prefix load requires a native admission identity"
            )
        result.append(
            PrefixLoadOp(
                op_id=int(op.op_ids[index]),
                request_id=str(op.request_ids[index]),
                telemetry=telemetry,
                transfers=_wire_transfers(
                    int(op.op_ids[index]),
                    op.group_ids[index],
                    op.src_pages[index],
                    op.dst_pages[index],
                    op.content_hashes[index],
                    op.page_offsets[index],
                ),
            )
        )
    return result


def is_device_cache_op(operation) -> bool:
    """Whether an adapted operation belongs to the GPU copy executor."""
    return isinstance(
        operation,
        (Cache.WriteBackOp, Cache.LoadBackOp, PrefixLoadOp, SnapshotOp, RestoreOp),
    )


class CacheOperations(NamedTuple):
    """One validated plan snapshot, partitioned by its execution owner.

    Each tuple keeps the plan's order. It defines no ordering between Host
    storage I/O and Device copies; tickets and completions express dependencies.
    """

    device: tuple[
        Cache.WriteBackOp | Cache.LoadBackOp | PrefixLoadOp | SnapshotOp | RestoreOp,
        ...,
    ]
    storage: tuple[
        Cache.StorageQueryOp
        | Cache.StorageGetOp
        | Cache.StoragePutOp
        | Cache.StorageCancelOp
        | Cache.DiskOp,
        ...,
    ]


def cache_ops_from_plan(
    execution_plan,
    *,
    request_admission: Callable[[str], int],
    record_observations: bool = False,
) -> CacheOperations:
    """Read and validate every cache op once before any owner submits work.

    L2 wire batches pass through; snapshot/restore batches become per-request
    operations. Host-only QUERY/GET/PUT/Cancel descriptors and Disk
    operations go to the storage tuple: the engine host's L3 and Disk
    executors run them. A shared L2 pool's write, release and touch ops are
    left out: the engine host's loop reads them from the plan and hands them
    to the pool's client. Unknown kinds fail the whole conversion without
    partial submission.

    ``request_admission`` resolves each snapshot/restore request while the
    plan is adapted. The resulting op holds the identity, never a late lookup
    of an external ID that another admission could reuse. Opt-in
    ``record_observations`` instead requires native immutable restore/prefix
    telemetry; it never recovers that identity from a later request lookup.
    """
    device: list = []
    storage: list = []
    for op in execution_plan.cache:
        if isinstance(op, Cache.LoadBackOp) and record_observations:
            device.extend(prefix_load_ops_from_wire(op))
        elif isinstance(op, (Cache.WriteBackOp, Cache.LoadBackOp)):
            device.append(op)
        elif isinstance(op, Cache.SnapshotOp):
            device.extend(
                snapshot_ops_from_wire(op, request_admission=request_admission)
            )
        elif isinstance(op, Cache.RestoreOp):
            device.extend(
                restore_ops_from_wire(
                    op,
                    request_admission=request_admission,
                    record_observations=record_observations,
                )
            )
        elif isinstance(
            op,
            (
                Cache.StorageQueryOp,
                Cache.StorageGetOp,
                Cache.StoragePutOp,
                Cache.StorageCancelOp,
                Cache.DiskOp,
            ),
        ):
            storage.append(op)
        elif isinstance(
            op,
            (
                Cache.SharedL2ReleaseOp,
                Cache.SharedL2WriteOp,
                Cache.SharedL2TouchOp,
            ),
        ):
            # The engine host's loop hands a plan's shared L2 ops to the
            # pool's client.
            continue
        else:
            raise TypeError(f"unsupported cache op kind: {type(op).__name__}")
    return CacheOperations(tuple(device), tuple(storage))


class CompactWindowTable(NamedTuple):
    """One cache group's unexpanded scheduler window on the target device.

    Attributes:
        windows: ``[rows, width]`` int32 page IDs for each row's active
            column window ``[first_cols[r], first_cols[r] + width)``.
        first_cols: ``[rows]`` int32 starting column index per row.
        columns: Logical absolute column width reported by the scheduler.
    """

    windows: torch.Tensor
    first_cols: torch.Tensor
    columns: int


class SlotBlockTable(NamedTuple):
    """One cache group's incrementally updated slot-indexed GPU page table.

    Attributes:
        slot_table: Persistent ``[num_slots, max_cols]`` int32 device table.
        row_slots: ``[rows]`` int32 request slot index per batch row.
        row_pages: ``[rows]`` int32 valid page count per batch row.
        columns: Logical absolute column width reported by the scheduler.
    """

    slot_table: torch.Tensor
    row_slots: torch.Tensor
    row_pages: torch.Tensor
    columns: int


class PackedBlockTables(NamedTuple):
    """One batch's per-group block tables, uploaded once.

    Attributes:
        tables: Per-group int32 views into the one device storage.
        tables_cpu: The same tables as views into one pinned host copy, for
            planning that must not wait on the device; empty unless asked for.
        spans: Per-group ``(released, pages)`` bounds from the same scheduler read.
        compact_windows: Unexpanded per-group windows for groups listed in
            ``compact_group_ids``, sharing the same H2D upload buffer.
    """

    tables: dict[str, torch.Tensor]
    tables_cpu: dict[str, torch.Tensor]
    spans: dict[str, np.ndarray]
    compact_windows: dict[str, CompactWindowTable]


def block_tables_from_forward_op(
    forward_op: Any,
    device: "torch.device | str",
    *,
    num_reqs: int | None = None,
    expected_group_ids: tuple[str, ...] | None = None,
    max_page_id: int | None = None,
    max_page_ids: Mapping[str, int] | None = None,
) -> dict[str, torch.Tensor]:
    """The device tables of :func:`packed_block_tables_from_forward_op`."""
    return packed_block_tables_from_forward_op(
        forward_op,
        device,
        host_tables=False,
        num_reqs=num_reqs,
        expected_group_ids=expected_group_ids,
        max_page_id=max_page_id,
        max_page_ids=max_page_ids,
    ).tables


def packed_block_tables_from_forward_op(
    forward_op: Any,
    device: "torch.device | str",
    *,
    host_tables: bool,
    num_reqs: int | None = None,
    expected_group_ids: tuple[str, ...] | None = None,
    max_page_id: int | None = None,
    max_page_ids: Mapping[str, int] | None = None,
    compact_group_ids: frozenset[str] = frozenset(),
    skip_group_ids: frozenset[str] = frozenset(),
) -> PackedBlockTables:
    """Bridge the per-group block tables to GPU int32 tensors.

    Preserves absolute page indices, null holes (0), and ragged-row padding
    (-1). Groups listed in ``compact_group_ids`` stay in compact window form
    (``CompactWindowTable``) inside the same single H2D upload rather than
    being expanded to full absolute column widths. All other groups occupy
    one shared packed storage.

    When every dense group's window covers its absolute width, the upload
    already contains the final rows and needs no expansion.
    On Ascend 950, decode uploads compact windows when the transfer savings
    amortize expansion. Ascend uses the absolute upload for host mirrors and
    small savings. Other Ascend devices always use the absolute upload.
    In the compact path all groups ride one H2D copy and one kernel
    rebuilds the expanded groups into one device storage; the returned
    per-group views share it, which is the precondition of the routers'
    one-launch fill of every group (``GroupTableStacks.fill``). Per-group
    uploads would fail its same-storage check and fall back to one launch per
    group. The copy carries the scheduler's compact row windows
    (``block_table_windows``) and their absolute spans
    (``block_table_spans``). The expansion fills omitted columns with null
    holes before the window and padding after it. With ``host_tables`` the
    tables are also rebuilt in pinned host memory, so a backend planning an
    extend from them reads them without a D2H sync.

    Structural contract checks run whenever bounds or expected groups are
    supplied. Every page ID is scanned against the bounds, and every row
    against its span, when they are supplied; at long contexts the scan
    costs more than the packing, so callers pass bounds only when they mean
    to scan (``CacheBatchMetadata.from_forward_op``'s ``validate_page_ids``).

    Args:
        forward_op: Scheduler forward operation exporting CPU NumPy row windows,
            absolute column counts, and row spans.
        device: Destination device for the packed tensor.
        host_tables: Also return the tables in host memory (``tables_cpu``).
        num_reqs: Optional expected row count for every group.
        expected_group_ids: Optional pack order and exact key set; the
            packed buffer and the returned views follow it.
        max_page_id: Optional common inclusive upper bound for page IDs.
        max_page_ids: Optional per-group inclusive upper bounds.
        compact_group_ids: Optional group IDs to return as unexpanded
            ``CompactWindowTable`` views instead of dense expanded tables.
            Cannot be combined with ``host_tables=True``.
        skip_group_ids: Optional cache group IDs already updated incrementally
            outside this upload. Cannot overlap ``compact_group_ids`` or be
            combined with ``host_tables=True``.

    Returns:
        Device and (with ``host_tables``) host per-group tensor views in
        ``expected_group_ids`` order when supplied, otherwise preserving
        producer order, together with row spans and any compact windows.

    Raises:
        ValueError: If strict contract validation or a row span fails before
            device transfer.
    """
    if max_page_id is not None and max_page_ids is not None:
        raise ValueError("pass max_page_id or max_page_ids, not both")
    if compact_group_ids and host_tables:
        raise ValueError("compact_group_ids cannot be combined with host_tables")
    if skip_group_ids and host_tables:
        raise ValueError("skip_group_ids cannot be combined with host_tables")
    if skip_group_ids & compact_group_ids:
        raise ValueError("skip_group_ids cannot overlap compact_group_ids")
    strict_validation = (
        expected_group_ids is not None
        or max_page_id is not None
        or max_page_ids is not None
    )
    if strict_validation and num_reqs is not None:
        require_positive_int("num_reqs", num_reqs)
    if expected_group_ids is not None:
        seen_group_ids: set[str] = set()
        duplicate_group_ids: set[str] = set()
        for group_id in expected_group_ids:
            if group_id in seen_group_ids:
                duplicate_group_ids.add(group_id)
            seen_group_ids.add(group_id)
        if duplicate_group_ids:
            raise ValueError(
                f"expected_group_ids contains duplicates: {sorted(duplicate_group_ids)}"
            )
    window_items = [
        (str(key), array, columns)
        for key, (array, columns) in forward_op.block_table_windows().items()
    ]
    spans_by_id = {
        str(key): spans for key, spans in forward_op.block_table_spans().items()
    }
    if strict_validation:
        normalized_group_ids: set[str] = set()
        collided_ids: set[str] = set()
        for group_id, _, _ in window_items:
            if group_id in normalized_group_ids:
                collided_ids.add(group_id)
            normalized_group_ids.add(group_id)
        if collided_ids:
            raise ValueError(
                "cache group keys collide after string normalization: "
                f"{sorted(collided_ids)}"
            )
    if expected_group_ids is not None:
        windows_by_id = {item[0]: item for item in window_items}
        actual = set(windows_by_id)
        expected = set(expected_group_ids)
        if actual != expected:
            raise ValueError(
                f"cache group keys disagree: missing={sorted(expected - actual)} "
                f"extra={sorted(actual - expected)}"
            )
        ordered_items = [windows_by_id[group_id] for group_id in expected_group_ids]
    else:
        ordered_items = window_items
    if compact_group_ids:
        unknown_compact = compact_group_ids - {key for key, _, _ in ordered_items}
        if unknown_compact:
            raise ValueError(
                "compact_group_ids contains unknown cache groups: "
                f"{sorted(unknown_compact)}"
            )
    if skip_group_ids:
        unknown_skip = skip_group_ids - {key for key, _, _ in ordered_items}
        if unknown_skip:
            raise ValueError(
                f"skip_group_ids contains unknown cache groups: {sorted(unknown_skip)}"
            )
        ordered_items = [
            item for item in ordered_items if item[0] not in skip_group_ids
        ]
    if strict_validation:
        for group_id, arr, _ in ordered_items:
            if not isinstance(arr, np.ndarray):
                raise ValueError(f"cache group {group_id!r} must be a NumPy array")
            if arr.dtype != np.int32:
                raise ValueError(f"cache group {group_id!r} must use int32")
            if arr.ndim != 2:
                raise ValueError(f"cache group {group_id!r} has invalid shape")
            if arr.shape[0] == 0:
                raise ValueError(f"cache group {group_id!r} has zero rows")
            # rows-vs-num_reqs is checked once in the packing loop below.
            group_max_page_id = (
                max_page_ids.get(group_id) if max_page_ids is not None else max_page_id
            )
            if max_page_ids is not None and group_max_page_id is None:
                raise ValueError(f"max_page_ids is missing cache group {group_id!r}")
            if group_max_page_id is not None:
                if group_max_page_id < -1:
                    raise ValueError(
                        f"cache group {group_id!r} has an invalid page ID bound"
                    )
                invalid = (arr < -1) | (arr > group_max_page_id)
                if bool(invalid.any()):
                    raise ValueError(
                        f"cache group {group_id!r} contains a page ID outside "
                        f"-1..{group_max_page_id}"
                    )
    device = torch.device(device) if isinstance(device, str) else device
    out: dict[str, torch.Tensor] = {}
    out_cpu: dict[str, torch.Tensor] = {}
    compact_out: dict[str, CompactWindowTable] = {}
    # (key, window, absolute columns, offset in packed storage, row starts)
    packable: list[tuple[str, np.ndarray, int, int, np.ndarray]] = []
    # (key, window, absolute columns, row starts)
    compact_items: list[tuple[str, np.ndarray, int, np.ndarray]] = []
    empty_groups: list[tuple[str, int]] = []
    empty_compact: list[tuple[str, int]] = []
    total = 0
    for key, arr, columns in ordered_items:
        if num_reqs is not None and arr.shape[0] != num_reqs:
            raise ValueError(
                f"block_table_windows[{key}] has {arr.shape[0]} rows "
                f"but forward op reported num_reqs={num_reqs}"
            )
        if arr.shape[0] == 0:
            continue
        if type(columns) is not int or columns < 0 or arr.shape[1] > columns:
            raise ValueError(f"cache group {key!r} has invalid absolute columns")
        if strict_validation and columns == 0:
            raise ValueError(f"cache group {key!r} has zero width")
        spans = spans_by_id.get(key)
        if (
            not isinstance(spans, np.ndarray)
            or spans.dtype != np.int32
            or spans.shape != (arr.shape[0], 2)
        ):
            raise ValueError(f"block_table_spans[{key}] must be int32 [rows, 2]")
        released, pages = spans[:, 0], spans[:, 1]
        if bool(((released < 0) | (released > pages) | (pages > columns)).any()):
            raise ValueError(f"block_table_spans[{key}] exceeds its table")
        width = arr.shape[1]
        if bool(((pages - released) > width).any()):
            raise ValueError(f"block_table_windows[{key}] omits live entries")
        first = np.maximum(pages.astype(np.int64) - width, 0)
        if max_page_id is not None or max_page_ids is not None:
            maximum = max_page_ids[key] if max_page_ids is not None else max_page_id
            if maximum < 0 and bool((released > 0).any()):
                raise ValueError(
                    f"cache group {key!r} contains a page ID outside -1..{maximum}"
                )
            column = first[:, None] + np.arange(width)[None, :]
            if bool(
                (arr[column < released[:, None]] != 0).any()
                or (arr[column >= pages[:, None]] != -1).any()
            ):
                raise ValueError(
                    f"cache group {key!r} holds entries outside its row spans"
                )
        if columns == 0:
            # Kept out of the pack: CacheBatchMetadata rejects a zero-width table.
            if key in compact_group_ids:
                empty_compact.append((key, arr.shape[0]))
            else:
                empty_groups.append((key, arr.shape[0]))
            continue
        if key in compact_group_ids:
            compact_items.append((key, arr, columns, first))
            continue
        if total + arr.shape[0] * columns >= 1 << 31:
            raise ValueError("block tables beyond 2**31 entries need int64 row fields")
        packable.append((key, arr, columns, total, first))
        total += arr.shape[0] * columns
    for key, rows in empty_groups:
        out[key] = torch.empty((rows, 0), dtype=torch.int32, device=device)
        if host_tables:
            out_cpu[key] = torch.empty((rows, 0), dtype=torch.int32)
    for key, rows in empty_compact:
        compact_out[key] = CompactWindowTable(
            windows=torch.empty((rows, 0), dtype=torch.int32, device=device),
            first_cols=torch.zeros((rows,), dtype=torch.int32, device=device),
            columns=0,
        )
    if not packable and not compact_items:
        return PackedBlockTables(out, out_cpu, spans_by_id, compact_out)
    pin_memory = device.type in ("cuda", "npu")
    from tokenspeed_kernel.ops.metadata import uses_compact_block_table_upload

    if packable and uses_compact_block_table_upload(
        device,
        host_tables=host_tables,
        absolute_entries=total,
        window_shapes=(arr.shape for _, arr, _, _, _ in packable),
    ):
        packed, uploaded_compact = _expand_packed_windows(
            packable, compact_items, total, device, pin_memory
        )
        compact_out.update(uploaded_compact)
        if host_tables:
            staged = _stage_packed_tables(packable, total, pin_memory=pin_memory)
    else:
        staged, compact_offsets = _stage_packed_tables_with_compact(
            packable, compact_items, total, pin_memory=pin_memory
        )
        # Keep the host mirror independent of in-place state row padding,
        # even when the destination device is also CPU.
        packed = staged.to(device, non_blocking=True, copy=host_tables)
        for key, fc_off, win_off, rows, width, columns in compact_offsets:
            compact_out[key] = CompactWindowTable(
                windows=packed[win_off : win_off + rows * width].view(rows, width),
                first_cols=packed[fc_off : fc_off + rows],
                columns=columns,
            )
    if host_tables:
        for key, arr, columns, offset, _ in packable:
            shape = (arr.shape[0], columns)
            size = shape[0] * shape[1]
            out_cpu[key] = staged[offset : offset + size].view(shape)
    for key, arr, columns, offset, _ in packable:
        shape = (arr.shape[0], columns)
        size = shape[0] * shape[1]
        out[key] = packed[offset : offset + size].view(shape)
    return PackedBlockTables(out, out_cpu, spans_by_id, compact_out)


def _stage_packed_tables(packable, total: int, *, pin_memory: bool) -> torch.Tensor:
    staged, _ = _stage_packed_tables_with_compact(
        packable, (), total, pin_memory=pin_memory
    )
    return staged


def _stage_packed_tables_with_compact(
    packable, compact_items, total: int, *, pin_memory: bool
) -> tuple[torch.Tensor, list[tuple[str, int, int, int, int, int]]]:
    compact_entries = sum(arr.shape[0] + arr.size for _, arr, _, _ in compact_items)
    staged = torch.empty(
        total + compact_entries, dtype=torch.int32, pin_memory=pin_memory
    )
    staged_np = staged.numpy()
    for _, arr, columns, offset, first in packable:
        rows, width = arr.shape
        shape = (rows, columns)
        size = rows * columns
        host = staged_np[offset : offset + size].reshape(shape)
        if width == columns:
            np.copyto(host, arr)
        elif rows == 1:
            start = int(first[0])
            host[:, :start] = 0
            host[:, start : start + width] = arr
            host[:, start + width :] = -1
        else:
            # Write each slice once, including long null prefixes, without
            # broadcasting a table-sized temporary on the decode thread.
            for destination, source, start_raw in zip(host, arr, first, strict=True):
                start = int(start_raw)
                destination[:start] = 0
                destination[start : start + width] = source
                destination[start + width :] = -1
    cursor = total
    compact_offsets: list[tuple[str, int, int, int, int, int]] = []
    for key, arr, columns, first in compact_items:
        rows, width = arr.shape
        fc_off = cursor
        staged_np[fc_off : fc_off + rows] = first
        cursor += rows
        win_off = cursor
        if arr.size:
            np.copyto(
                staged_np[win_off : win_off + arr.size].reshape(rows, width),
                arr,
            )
            cursor += arr.size
        compact_offsets.append((key, fc_off, win_off, rows, width, columns))
    return staged, compact_offsets


def _expand_packed_windows(packable, compact_items, total, device, pin_memory):
    from tokenspeed_kernel.ops.metadata import (
        BLOCK_TABLE_ROW_FIELDS,
        expand_block_table_rows,
    )

    num_rows = sum(arr.shape[0] for _, arr, _, _, _ in packable)
    fields = num_rows * BLOCK_TABLE_ROW_FIELDS
    num_values = sum(arr.size for _, arr, _, _, _ in packable)
    compact_entries = sum(arr.shape[0] + arr.size for _, arr, _, _ in compact_items)
    # Fresh pinned stages per step (event-fenced; reuse races overlap).
    # arr is a read-only zero-copy view over the C++ buffer; np.copyto
    # reads it into our own writable pinned tensors (never writes back).
    upload = torch.empty(
        fields + num_values + compact_entries,
        dtype=torch.int32,
        pin_memory=pin_memory,
    )
    upload_np = upload.numpy()
    row_fields = upload_np[:fields].reshape(num_rows, BLOCK_TABLE_ROW_FIELDS)
    values = upload_np[fields : fields + num_values]
    row_at = value_at = 0
    for _, arr, columns, offset, first in packable:
        rows, width = arr.shape
        # (offset, width, start, end, source): expand_block_table_rows' fields.
        group_fields = row_fields[row_at : row_at + rows]
        group_fields[:, 0] = offset + np.arange(rows) * columns
        group_fields[:, 1] = columns
        group_fields[:, 2] = first
        group_fields[:, 3] = first + width
        group_fields[:, 4] = value_at + np.arange(rows) * width
        windows = values[value_at : value_at + rows * width].reshape(rows, width)
        np.copyto(windows, arr)
        row_at += rows
        value_at += rows * width
    cursor = fields + num_values
    compact_offsets: list[tuple[str, int, int, int, int, int]] = []
    for key, arr, columns, first in compact_items:
        rows, width = arr.shape
        fc_off = cursor
        upload_np[fc_off : fc_off + rows] = first
        cursor += rows
        win_off = cursor
        if arr.size:
            np.copyto(
                upload_np[win_off : win_off + arr.size].reshape(rows, width),
                arr,
            )
            cursor += arr.size
        compact_offsets.append((key, fc_off, win_off, rows, width, columns))
    upload = upload.to(device, non_blocking=True)
    packed = torch.empty(total, dtype=torch.int32, device=device)
    expand_block_table_rows(
        upload[:fields].view(num_rows, BLOCK_TABLE_ROW_FIELDS),
        upload[fields : fields + num_values],
        packed,
    )
    compact_out: dict[str, CompactWindowTable] = {}
    for key, fc_off, win_off, rows, width, columns in compact_offsets:
        compact_out[key] = CompactWindowTable(
            windows=upload[win_off : win_off + rows * width].view(rows, width),
            first_cols=upload[fc_off : fc_off + rows],
            columns=columns,
        )
    return packed, compact_out


def _classify_param(name: str) -> str:
    """Bucket a parameter/buffer name into a weight group for the memory
    summary. Names follow the Kimi-K3 / DeepSeek module layout."""
    if ".engram." in name:
        return "engram_weights"
    if "self_attn" in name or ".attn." in name or "kv_a" in name or "q_a" in name:
        return "attention_weights"
    if (
        "experts" in name
        or "block_sparse_moe" in name
        or "routed_expert" in name
        or "gate" in name
    ) and "shared_experts" not in name:
        return "moe_weights"
    if (
        "mlp" in name
        or "shared_experts" in name
        or "down_proj" in name
        or "up_proj" in name
        or "gate_proj" in name
    ):
        return "dense_mlp_weights"
    return "other_weights"


def _kv_pool_bytes(*pools) -> int:
    """Best-effort total KV-buffer bytes across the given pools, deduped.

    Target and draft are two compute views of the ONE arena (draft KV lives
    in the target's arena), so counting both naively would double the KV.
    Dedupe by arena identity -- the allocation each view reports on.

    Arena-backed pools report actual device allocations, including residency
    workspace and excluding authoritative host history. Legacy pools may
    report nested numeric totals.
    """
    from tokenspeed.runtime.layers.attention.kv_cache.arena import CacheArena

    seen: set[int] = set()
    total = 0
    for pool in pools:
        if pool is None:
            continue
        arena = getattr(pool, "arena", pool)
        if id(arena) in seen:
            continue
        seen.add(id(arena))
        if isinstance(arena, CacheArena):
            total += arena.allocated_device_bytes
            continue
        getter = getattr(pool, "get_kv_size_bytes", None)
        if getter is None:
            continue
        try:
            result = getter()
        except Exception:
            continue

        def _sum(x):
            if isinstance(x, (int, float)):
                return int(x)
            if isinstance(x, (tuple, list)):
                return sum(_sum(e) for e in x)
            return 0

        total += _sum(result)
    return total


def log_gpu_memory_summary(
    model,
    gpu_id: int,
    rank: int,
    logger,
    draft_model=None,
    kv_pool=None,
    draft_kv_pool=None,
    device: str = "cuda",
    *,
    host_backed_parameter_ids: set[int],
) -> None:
    """Log a per-rank accelerator memory breakdown after cache allocation.

    Weight groups are summed from the model's parameters and buffers (deduped
    by storage pointer). host_backed_parameter_ids identifies parameters
    backed by host memory, including CUDA views into mapped host-NUMA tables.
    The draft model is summed separately. KV cache, graph allocations, and
    non-torch allocations are derived from the selected device's allocator
    and driver views. Best-effort: never raises into startup.
    """
    try:
        GB = 1024**3
        device_type = torch.device(device).type
        device_module = torch.get_device_module(device_type)
        groups = {
            "attention_weights": 0,
            "moe_weights": 0,
            "dense_mlp_weights": 0,
            "engram_weights": 0,
            "other_weights": 0,
        }
        seen: set[int] = set()

        vmm_bytes = 0

        def _accumulate(name, tensor, sink):
            nonlocal vmm_bytes
            if tensor is None or tensor.device.type != device_type:
                return
            if id(tensor) in host_backed_parameter_ids:
                return
            ptr = tensor.data_ptr()
            if ptr in seen:
                return
            seen.add(ptr)
            physical_bytes = getattr(tensor, "engram_vmm_bytes", None)
            if physical_bytes is None:
                sink[_classify_param(name)] += tensor.numel() * tensor.element_size()
            else:
                sink[_classify_param(name)] += physical_bytes
                vmm_bytes += physical_bytes

        for n, p in model.named_parameters():
            _accumulate(n, p, groups)
        for n, b in model.named_buffers():
            _accumulate(n, b, groups)

        weights_total = sum(groups.values()) / GB

        # Draft model (MTP / DSpark) weights, deduped against target: shared
        # tensors (e.g. embed/lm_head lent from the target) are already in
        # ``seen`` and won't be double-counted.
        draft_total = 0
        if draft_model is not None:
            draft_sink = {k: 0 for k in groups}
            for n, p in draft_model.named_parameters():
                _accumulate(n, p, draft_sink)
            for n, b in draft_model.named_buffers():
                _accumulate(n, b, draft_sink)
            draft_total = sum(draft_sink.values())
        draft_gb = draft_total / GB

        free_bytes, total_bytes = device_module.mem_get_info(gpu_id)
        allocated = device_module.memory_allocated(gpu_id) / GB
        reserved = device_module.memory_reserved(gpu_id) / GB
        device_total = total_bytes / GB
        device_free = free_bytes / GB
        device_used = device_total - device_free
        # KV pool bytes read straight from the pool buffers. Draft KV lives in
        # the target's merged arena (its pool is a view), so dedupe to count once.
        kv_cache_gb = _kv_pool_bytes(kv_pool, draft_kv_pool) / GB
        # Allocated beyond the classified target+draft weights and the KV pool is
        # activations + captured-graph private pools; non-torch is
        # context/NCCL/DeepEP.
        vmm_gb = vmm_bytes / GB
        torch_weights = weights_total + draft_gb - vmm_gb
        activations_and_graphs = max(0.0, allocated - torch_weights - kv_cache_gb)
        non_torch = max(0.0, device_used - reserved - vmm_gb)

        rows = [
            ("Attention weights", groups["attention_weights"] / GB),
            ("MoE weights", groups["moe_weights"] / GB),
            ("Dense/MLP weights", groups["dense_mlp_weights"] / GB),
            ("Other weights (embed/head/norm)", groups["other_weights"] / GB),
        ]
        # Engram tables are only listed when resident on the device; with
        # --engram-host-table they live in host memory and are not counted.
        if groups["engram_weights"]:
            rows.append(("Engram weights (tables/wkv)", groups["engram_weights"] / GB))
        if draft_model is not None:
            rows.append(("Draft model weights", draft_gb))
        rows += [
            ("KV cache", kv_cache_gb),
            ("Activations + device graphs", activations_and_graphs),
            ("Torch allocated (total)", allocated),
            ("Torch reserved (allocator pool)", reserved),
            ("Non-torch (context/collectives)", non_torch),
            ("Device used (driver view)", device_used),
            ("Device free", device_free),
            ("Device total", device_total),
        ]
        name_width = max(len(n) for n, _ in rows)
        sep = "+" + "-" * (name_width + 2) + "+" + "-" * 12 + "+"
        lines = [
            f"Device memory summary (rank {rank}, {device_type} {gpu_id}, GB):",
            sep,
            f"| {'Component'.ljust(name_width)} | {'GB'.rjust(10)} |",
            sep,
        ]
        for n, v in rows:
            lines.append(f"| {n.ljust(name_width)} | {v:10.2f} |")
        lines.append(sep)
        logger.info("\n".join(lines))
    except Exception:
        logger.warning("Failed to log GPU memory summary", exc_info=True)
