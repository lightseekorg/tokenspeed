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

"""The recipes' side of the scheduler contract.

Two things cross here. A :class:`CacheGroupSpec` becomes the
``CacheGroupConfig`` the C++ scheduler reads -- the one conversion, whether
the pool is being sized or has been built. And the scheduler's
``CapacityModel`` answers how many pages the configured concurrency needs,
so a recipe sizes its pool with the same per-request working-set model the
Scheduler later bounds requests with. Neither side restates the other's
formula.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from tokenspeed_engine.scheduler import (
    AttnKind,
    CacheGroupConfig,
    CacheTier,
    CacheTransferPolicy,
    CapacityModel,
    SchedulerConfig,
)

from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import CacheGroupSpec

# Spec vocabulary -> scheduler enum.
_ATTN_KIND_MAP = {
    "full_history": AttnKind.Full,
    "sliding_window": AttnKind.SlidingWindow,
    "state": AttnKind.State,
}
_TRANSFER_POLICY_MAP = {
    "full_suffix": CacheTransferPolicy.FullSuffix,
    "latest_snapshot": CacheTransferPolicy.LatestSnapshot,
}
_ROLE_MAP = {
    "prefill": SchedulerConfig.Role.P,
    "decode": SchedulerConfig.Role.D,
}


def scheduler_role(disaggregation_mode: str) -> SchedulerConfig.Role:
    """The scheduler role a server disaggregation mode selects.

    ``prefill`` and ``decode`` are the two halves of the cache-transfer PD
    protocol; every other mode runs the fused scheduler.
    """
    return _ROLE_MAP.get(disaggregation_mode, SchedulerConfig.Role.Fused)


def cache_group_config(
    spec: CacheGroupSpec,
    *,
    total_pages: int,
    cache_blocks_per_lcm_block: int,
    primary_tier: CacheTier = CacheTier.Device,
) -> CacheGroupConfig:
    """One spec as the scheduler reads it.

    Args:
        spec: The recipe's declaration.
        total_pages: Virtual block count including the null block, as the
            runtime contract publishes it -- or 0 while the pool is still
            being sized; the parent calculation needs no page bound.
        cache_blocks_per_lcm_block: Virtual packing (physical packing times
            ``spec.shard_count``).
        primary_tier: Primary storage tier for this cache group (``Device`` or
            ``Host``).

    Raises:
        ValueError: A kind or transfer policy the scheduler has no enum for.
        RuntimeError: Sink retention is requested from an older scheduler build.
    """
    attn_kind = _ATTN_KIND_MAP.get(spec.attn_kind)
    if attn_kind is None:
        raise ValueError(
            f"cache_group_config: unsupported kind {spec.attn_kind!r} "
            f"for group {spec.group_id!r}"
        )
    # The row-geometry shape stops here: the scheduler only learns how many
    # tokens one block-table slot of a history group spans. A state group's
    # blocks cover no span; the scheduler reads 0 as "no span" and rejects
    # anything else for a State group.
    kwargs = dict(
        group_id=spec.group_id,
        block_granularity=(
            int(spec.block_granularity) if spec.attn_kind != "state" else 0
        ),
        total_pages=int(total_pages),
        attn_kind=attn_kind,
        cache_blocks_per_lcm_block=int(cache_blocks_per_lcm_block),
        shard_count=spec.shard_count,
        checkpoint_granularity=spec.checkpoint_granularity or 1,
    )
    if spec.transfer_policy is not None:
        mapped_policy = _TRANSFER_POLICY_MAP.get(spec.transfer_policy)
        if mapped_policy is None:
            raise ValueError(
                "cache_group_config: unsupported transfer policy "
                f"{spec.transfer_policy!r} for group {spec.group_id!r}"
            )
        kwargs["transfer_policy"] = mapped_policy
    if spec.attn_kind == "sliding_window":
        kwargs["sliding_window_tokens"] = int(spec.sliding_window_tokens)
    # Always stated, False included: a group silently left cached when its
    # recipe declared it replayable would change what the prefix hit means.
    kwargs["replayable"] = bool(spec.replayable)
    if primary_tier != CacheTier.Device:
        kwargs["primary_tier"] = primary_tier
    config = CacheGroupConfig(**kwargs)
    if spec.sink_tokens:
        try:
            config.sink_tokens = spec.sink_tokens
        except AttributeError as error:
            raise RuntimeError(
                "SWA sink retention requires tokenspeed-scheduler with sink_tokens "
                "support; rebuild tokenspeed-scheduler from the matching source."
            ) from error
    return config


@dataclass(frozen=True)
class SchedulerLimits:
    """The scheduler-side inputs a recipe sizes its pool against.

    Read once from the server and attention configs so per-group demand and
    the capacity search cannot size against different numbers, then handed
    to the ``CapacityModel`` field for field.
    """

    role: SchedulerConfig.Role
    max_batch_size: int
    max_resident_requests: int
    max_scheduled_tokens: int
    max_context_len: int
    decode_input_tokens: int
    overlap_schedule_depth: int
    disable_prefix_cache: bool


def capacity_model(
    specs: Sequence[CacheGroupSpec],
    *,
    prefix_granularity: int,
    virtual_packing: Mapping[str, int],
    limits: SchedulerLimits,
    independent_group_ids: tuple[str, ...] = (),
) -> CapacityModel:
    """The scheduler's capacity model over these groups, before any pool exists.

    Group results index like ``specs``. The model validates the sizing
    inputs it reads and raises ``ValueError`` for the same violations the
    Scheduler would later reject.

    Args:
        specs: The recipe's declarations, in declaration order.
        prefix_granularity: The scheduler prefix domain the layout was packed
            for.
        virtual_packing: Virtual children per LCM block by group id.
        limits: The concurrency and reserve widths to size for.
        independent_group_ids: Groups excluded from shared parent sizing.
    """
    config = SchedulerConfig()
    config.role = limits.role
    config.prefix_granularity = prefix_granularity
    config.max_scheduled_tokens = limits.max_scheduled_tokens
    config.max_batch_size = limits.max_batch_size
    config.max_resident_requests = limits.max_resident_requests
    config.decode_input_tokens = limits.decode_input_tokens
    config.overlap_schedule_depth = limits.overlap_schedule_depth
    config.disable_prefix_cache = limits.disable_prefix_cache
    config.cache_groups = [
        cache_group_config(
            spec,
            total_pages=0,
            cache_blocks_per_lcm_block=virtual_packing[spec.group_id],
            primary_tier=(
                CacheTier.Host
                if spec.group_id in independent_group_ids
                else CacheTier.Device
            ),
        )
        for spec in specs
    ]
    return CapacityModel(config)


__all__ = [
    "SchedulerLimits",
    "cache_group_config",
    "capacity_model",
    "scheduler_role",
]
