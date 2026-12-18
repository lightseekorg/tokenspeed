# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0.
# Modified for TokenSpeed Kimi prefill. See the adjacent NOTICE.

"""Bind serving shortlist tactics to contiguous prefill plans."""

from __future__ import annotations

from dataclasses import dataclass, replace

from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._vendor.prims_ts import (
    attn_score_prefill_binding as prefill_binding,
)
from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._vendor.prims_ts.attn_score_config import (
    AttnScoreConfig,
    TacticRejected,
)
from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._vendor.prims_ts.attn_score_tactics import (
    AttnScoreTactic,
    CandidatePlan,
)


@dataclass(frozen=True, kw_only=True)
class BindingShape:
    """The FP8/FP32 scoring ABI and exact prepared capacity of either phase."""

    # Device architecture used to resolve offers.
    arch: str
    # Elements per query or key head.
    head_dim: int
    # Query heads per row.
    heads: int
    # Prepared compressed-key capacity.
    keys: int
    # Score reduction arithmetic contract.
    math_mode: str
    # SM count used by the scheduler.
    num_sms: int
    # Total logical query rows.
    rows: int
    # Selected keys per row.
    top_k: int

    def band(self, *, next_n=None, qkv_dtype="fp8", allow_outside=False):
        from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._vendor.prims_ts.attn_score_shortlists import (
            serving_key,
        )

        return serving_key(
            self.arch,
            self.heads,
            self.head_dim,
            self.keys,
            rows=self.rows,
            sms=self.num_sms,
            top_k=self.top_k,
            math_mode=self.math_mode,
            next_n=next_n,
            qkv_dtype=qkv_dtype,
            allow_outside=allow_outside,
        )


@dataclass(frozen=True)
class PrefillBinding:
    """The prepared prefill dispatch that table offers bind against."""

    # NOTE: must sort field names alphabetically; each must write comment under 2 lines x 100 chars.

    # Target AttnScoreArch of the binding.
    arch: object
    # Candidate records per query row in the publication arena.
    capacity: int
    # Query heads per token.
    heads: int
    # Default (K2 config, plan) pair; sparse table offer fields resolve on top of it.
    incumbent: tuple
    # Compressed keys of the prefill context.
    keys: int
    # Score math policy, e.g. relu_fast or relu_strict.
    math_mode: str
    # Upper bound on KV partitions of the candidate publication.
    max_partitions: int
    # Query rows in the prefill chunk.
    rows: int
    # Selected keys per query row.
    top_k: int


@dataclass(frozen=True)
class ResolvedPrefillPlan:
    """One prefill offer bound through the wrapper's table binder."""

    # NOTE: must sort field names alphabetically; each must write comment under 2 lines x 100 chars.

    # Resolved K2 candidate scorer config.
    k2: object
    # Bound prefill candidate plan: publication, KV split and tactic.
    plan: object

    @property
    def kernel_names(self):
        from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._vendor.prims_ts.attn_score_shortlists import (
            resolved_kernel_names,
        )

        return resolved_kernel_names(k2=self.k2)


def prefill_binding_for(
    arch, *, heads, rows, keys, top_k, math_mode, compression_ratio, capacity=None
):
    """Prepare the standalone FP8 prefill dispatch at a benchmark shape."""
    capacity = capacity or prefill_binding.prefill_capacity(heads, top_k, keys)
    limit = 4 * prefill_binding.default_split(
        heads, rows, arch.num_sms, math_mode, arch.name
    )
    incumbent = prefill_dispatch_config(
        heads,
        rows,
        keys,
        arch.num_sms,
        capacity,
        math_mode,
        arch,
        top_k,
        compression_ratio=compression_ratio,
        max_partitions=limit,
    )
    return PrefillBinding(
        arch=arch,
        heads=heads,
        rows=rows,
        keys=keys,
        top_k=top_k,
        math_mode=math_mode,
        capacity=capacity,
        max_partitions=limit,
        incumbent=incumbent,
    )


def prefill_offers(binding):
    """The band's packaged offers in rank order; none outside the envelope."""
    from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._vendor.prims_ts.attn_score_shortlists import (
        shortlist,
    )

    shape = BindingShape(
        arch=binding.arch.name,
        num_sms=binding.arch.num_sms,
        heads=binding.heads,
        head_dim=128,
        rows=binding.rows,
        keys=binding.keys,
        top_k=binding.top_k,
        math_mode=binding.math_mode,
    )
    return shortlist(shape.band(allow_outside=True))


def resolve_prefill_plan(binding, *, index=0, records=None):
    """Bind one prefill offer with the binder the public wrapper uses."""
    choices = table_prefill_choices(
        binding.arch,
        heads=binding.heads,
        rows=binding.rows,
        keys=binding.keys,
        top_k=binding.top_k,
        math_mode=binding.math_mode,
        capacity=binding.capacity,
        pdl=True,
        max_partitions=binding.max_partitions,
        incumbent=binding.incumbent,
        records=records,
        indices=(index,),
    )
    if not choices:
        raise TacticRejected("prefill offer does not bind to this workload")
    plan, (_, cfg) = next(iter(choices.items()))
    return ResolvedPrefillPlan(plan=plan, k2=cfg)


def k2_matches_incumbent(cfg, fields):
    """Match explicit K2 geometry fields against the fully resolved incumbent.

    Work-item length is a launch override. Both binders can preserve the
    incumbent geometry while applying it.
    """
    return all(
        value
        == getattr(cfg, "has_store_wg" if name == "store_warpgroup" else name, ...)
        for name, value in fields.items()
        if name != "kv_per_work_item"
    )


_PREFILL_RELU_RATIO_FIELDS = (
    "relu_alu_count",
    "relu_alu_period",
    "relu_alu_slot_period",
)


def prefill_mixed_incumbent(cfg, incumbent, work_item, incumbent_work_item):
    """Return the mixed kernel when the FMA-only offer reuses the incumbent."""
    if not cfg.relu_alu_count or work_item != incumbent_work_item:
        return None
    ratio = {name: getattr(incumbent, name) for name in _PREFILL_RELU_RATIO_FIELDS}
    return cfg if replace(cfg, **ratio) == incumbent else None


def table_prefill_choices(
    arch,
    *,
    heads,
    rows,
    keys,
    top_k,
    math_mode,
    capacity,
    pdl,
    max_partitions,
    qkv_dtype="fp8",
    num_sms=None,
    incumbent=None,
    indices=None,
    allow_outside=False,
    sampler_identity=None,
    records=None,
):
    from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._vendor.prims_ts.attn_score_shortlists import (
        shortlist,
    )
    from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._vendor.prims_ts.sample.attn_score_tactics import (
        SamplerTactic,
    )

    num_sms = num_sms or arch.num_sms
    shape = BindingShape(
        arch=arch.name,
        num_sms=num_sms,
        heads=heads,
        head_dim=128,
        rows=rows,
        keys=keys,
        top_k=top_k,
        math_mode=math_mode,
    )
    tactics = (
        shortlist(shape.band(qkv_dtype=qkv_dtype, allow_outside=allow_outside))
        if records is None
        else records
    )
    if not tactics:
        return {}
    if incumbent is None:
        incumbent = prefill_dispatch_config(
            heads,
            rows,
            keys,
            num_sms,
            capacity,
            math_mode,
            arch,
            top_k,
            max_partitions=max_partitions,
            pdl=pdl,
            qkv_dtype=qkv_dtype,
        )
    base, baseline_plan = incumbent

    def bind(record):
        sampler = None
        if options := record.get("k1_sample"):
            sampler = SamplerTactic(backend="primsts", **options)
            sampler.validate_backend("prefill")
        fields = dict(record.get("k2_candidate", {}))
        ratio = {}
        for name in _PREFILL_RELU_RATIO_FIELDS:
            value = fields.pop(name, None)
            if value is not None:
                ratio[name] = value
        override = fields.get("kv_per_work_item")
        if k2_matches_incumbent(base, fields):
            choice, cfg = baseline_plan, base
            if override is not None:
                choice = replace(
                    choice, kv_per_work_item=cfg.work_item_length(override)
                )
        else:
            choice, cfg = bind_prefill_offer(
                arch,
                AttnScoreTactic(**fields),
                heads=heads,
                rows=rows,
                keys=keys,
                top_k=top_k,
                math_mode=math_mode,
                capacity=capacity,
                pdl=pdl,
                max_partitions=max_partitions,
                qkv_dtype=qkv_dtype,
                num_sms=num_sms,
            )
        if any(getattr(cfg, name) != value for name, value in ratio.items()):
            cfg = replace(cfg, **ratio)
            choice = replace(choice, tactic=replace(choice.tactic, **ratio))
        return replace(choice, sampler=sampler), cfg

    def identify(choice):
        return (
            choice.sampler
            if sampler_identity is None
            else sampler_identity(choice.sampler)
        )

    choices = {}
    for index, record in enumerate(tactics):
        if indices is not None and index not in indices:
            continue
        try:
            choice, cfg = bind(record)
            sampler = identify(choice)
        except TacticRejected:
            # The first tactic that binds this shape serves it.
            continue
        # Sparse stage and launch fields can resolve to the same pair on this shape.
        identity = (
            cfg,
            choice.partitions,
            choice.raw_segments,
            choice.kv_per_work_item,
            sampler,
        )
        choices.setdefault(identity, (choice, (index, cfg)))
    if not choices and indices is None:
        raise TacticRejected("no shortlist tactic binds this prefill shape")
    return dict(choices.values())


def bind_prefill_offer(
    arch,
    tactic,
    *,
    heads,
    rows,
    keys,
    top_k,
    math_mode,
    capacity,
    pdl,
    max_partitions,
    qkv_dtype="fp8",
    num_sms=None,
):
    """Bind an alternate against the prepared publication and selector ABI."""
    num_sms = num_sms or arch.num_sms
    if tactic.tile_q is None:
        tactic = replace(
            tactic,
            tile_q=prefill_binding.candidate_tile(
                heads, rows, num_sms, math_mode=math_mode, arch=arch.name, tactic=tactic
            ),
        )
    streams = tactic.epi_wg_kv or 1
    pooled = tactic.store_warpgroup is True
    split = prefill_binding.kv_parts(rows, tactic.tile_q, num_sms)
    if not pooled:
        split = 1 if streams > 1 else min(split, max_partitions // 4)
    plan = CandidatePlan(
        epi_wg_kv=streams,
        split_kv=split,
        publication="pooled" if pooled else "banked",
        query_columns=tactic.tile_q * heads if pooled else None,
        tactic=replace(tactic, epi_wg_kv=None),
    )
    if plan.partitions > max_partitions:
        raise TacticRejected(
            "prefill geometry exceeds the prepared selector partitions"
        )
    cfg = (
        pooled_prefill_config(plan, heads, 128, math_mode, pdl)
        if pooled
        else prefill_candidate_kernel(
            heads,
            rows,
            num_sms,
            capacity,
            math_mode,
            arch,
            split_kv=split,
            tactic=tactic,
            pdl=pdl,
            keys=keys,
            top_k=top_k,
            qkv_dtype=qkv_dtype,
        ).cfg
    )
    cfg.candidate_buffers(rows, capacity)
    unit = prefill_binding.work_item_length(cfg, rows, num_sms, arch.name, tactic)
    return replace(plan, kv_per_work_item=unit), cfg


def _validate_prefill_stage_pair(split_kv):
    """Keep publication within the selector's eight-header contract."""
    if split_kv not in (1, 2):
        raise TacticRejected("banked publication requires one or two logical splits")


def prefill_dispatch_config(
    heads,
    rows,
    keys,
    num_sms,
    capacity,
    math_mode,
    arch,
    top_k,
    *,
    max_partitions=None,
    pdl=True,
    batch=1,
    compression_ratio=4,
    offline=True,
    qkv_dtype="fp8",
):
    """Resolve the offline public prefill plan and its candidate configuration."""
    split = prefill_binding.default_split(heads, rows, num_sms, math_mode, arch.name)
    limit = max_partitions or 4 * split
    plan = prefill_binding.default_plan(split, limit)
    if plan.publication == "pooled":
        cfg = pooled_prefill_config(plan, heads, 128, math_mode, pdl)
    else:
        tactic = replace(
            plan.tactic,
            epi_wg_kv=plan.epi_wg_kv if plan.epi_wg_kv > 1 else None,
            **({"store_warpgroup": False} if plan.epi_wg_kv > 1 else {}),
        )
        cfg = prefill_candidate_kernel(
            heads,
            rows,
            num_sms,
            capacity,
            math_mode,
            arch,
            split_kv=plan.split_kv,
            tactic=tactic,
            pdl=pdl,
            keys=keys,
            top_k=top_k,
            qkv_dtype=qkv_dtype,
            prefer_eager=offline,
        ).cfg
        plan = prefill_binding.resolved_drain(plan, cfg)
    return cfg, replace(
        plan,
        kv_per_work_item=prefill_binding.work_item_length(
            cfg, rows, num_sms, arch.name, plan.tactic
        ),
    )


def prefill_candidate_kernel(
    heads,
    rows,
    num_sms,
    capacity,
    math_mode,
    arch,
    *,
    split_kv=1,
    tile_q=None,
    tactic=None,
    pdl=True,
    keys=None,
    top_k=None,
    qkv_dtype=None,
    prefer_eager=False,
    packed_kv_origin=False,
):
    """Resolve the public banked prefill kernel without compiling or allocating."""
    from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._vendor.prims_ts.attn_score_kernel import (
        PrimsTSFP8MQASelectiveLogitsKernel,
    )

    m, sms = rows, num_sms
    tile = (
        prefill_binding.candidate_tile(
            heads,
            m,
            sms,
            math_mode=math_mode,
            arch=arch.name,
            tactic=tactic,
        )
        if tile_q is None
        else tile_q
    )
    streams = 1 if tactic is None or tactic.epi_wg_kv is None else tactic.epi_wg_kv
    tiling, tactic = prefill_binding.banked_tiling(
        heads, m, sms, math_mode, arch, tile, streams, tactic
    )
    if streams > 1:
        if split_kv != 1 or tactic.store_warpgroup is not False:
            raise TacticRejected(
                "direct KV streams require one physical split and no store warpgroup"
            )
        tiling = prefill_binding.stream_tiling(tiling, arch, tile, heads, streams)
    _validate_prefill_stage_pair(split_kv * streams)
    banks = 4 * split_kv * streams
    kernel = PrimsTSFP8MQASelectiveLogitsKernel(
        num_heads=heads,
        head_dim=128,
        phys_block_kv=0,
        num_sms=sms,
        capacity=capacity,
        split_kv=split_kv,
        num_count_segments=banks,
        count_segment_span=32,
        candidate_uses_causal_bounds=False,
        math_mode=math_mode,
        tiling=tiling,
        sched_mode="clc" if split_kv == 2 else "grid_stride",
        banked_candidates=True,
        arch=arch,
        pdl=pdl,
        tactic=tactic,
    )
    _validate_prefill_stage_pair(kernel.cfg.selector_kv_parts)
    cfg = kernel.cfg
    drain = prefill_binding.eager_drain(
        cfg,
        arch=arch,
        qkv_dtype=qkv_dtype,
        keys=keys,
        top_k=top_k,
        tactic=tactic,
        prefer_eager=prefer_eager,
    )
    if drain is not None:
        cfg = replace(cfg, **drain)
        kernel = type(kernel).from_config(cfg, sms)
    if prefill_binding.paired_append(
        cfg,
        arch=arch,
        qkv_dtype=qkv_dtype,
        keys=keys,
        top_k=top_k,
        tactic=tactic,
        capacity=capacity,
    ):
        kernel = type(kernel).from_config(replace(cfg, skip_popc=True), sms)
    if packed_kv_origin:
        kernel = type(kernel).from_config(
            replace(kernel.cfg, packed_kv_origin=True), sms
        )
    return kernel


def pooled_prefill_config(plan, heads, head_dim, math_mode, pdl):
    """Resolve the pooled store layout independently of the banked default."""
    if plan.publication != "pooled" or plan.query_columns % heads:
        raise TacticRejected("pooled query columns must contain whole query rows")
    cfg = AttnScoreConfig(
        num_heads=heads,
        head_dim=head_dim,
        page_size=0,
        tile_q=plan.query_columns // heads,
        epi_wg_kv=plan.epi_wg_kv,
        banked_candidates=False,
        count_segment_span=128,
        split_kv=plan.split_kv,
        causal_bounds=False,
        math_mode=math_mode,
        pdl=pdl,
        **prefill_binding.pooled_options(plan, heads),
    )
    cfg = plan.tactic.apply_to_config(cfg)
    if cfg.num_count_segments != plan.raw_segments:
        raise TacticRejected(
            f"pooled layout derives {cfg.num_count_segments} count segments; "
            f"the plan's buffers hold {plan.raw_segments}"
        )
    return cfg
