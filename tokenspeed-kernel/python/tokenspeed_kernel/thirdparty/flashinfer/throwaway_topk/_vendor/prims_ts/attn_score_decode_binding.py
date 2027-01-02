# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0.
# Modified for TokenSpeed Kimi prefill. See the adjacent NOTICE.

"""Sampler geometry shared by the prefill stages."""

import dataclasses

from cutlass.cute.arch import WARP_SIZE, WARPS_PER_WARPGROUP
from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._vendor.prims_ts.attn_score_config import (
    AttnScoreArchitectures,
    TacticRejected,
    is_sm100_family,
)
from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._vendor.prims_ts.attn_score_math import (
    ATTN_SCORE_TILING,
)

_NARROW_MAX_CTAS_ITEMS_PER_SHARD = 2


def max_ctas_proposal_warps(tactic, capacity):
    from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._vendor.prims_ts.sample.attn_score_config import (
        _MAX_REFERENCE_PROPOSAL_WARPS,
        _PROPOSAL_CACHED_SCORES_PER_THREAD,
    )
    from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._vendor.prims_ts.sample.attn_score_sample_max_ctas_kernel import (
        _REFERENCE_PROPOSAL_SCORE_VECTOR,
    )

    warps = tactic.proposal_warps or WARPS_PER_WARPGROUP
    if tactic.proposal != "reference":
        return warps
    draws_per_warp = WARP_SIZE * _PROPOSAL_CACHED_SCORES_PER_THREAD
    narrow_cache = WARPS_PER_WARPGROUP * draws_per_warp
    can_widen = (
        tactic.pdl_trigger in (None, "early", "score_complete")
        and narrow_cache <= capacity <= _MAX_REFERENCE_PROPOSAL_WARPS * draws_per_warp
    )
    if can_widen and capacity > narrow_cache and tactic.proposal_warps is None:
        # The adaptive histogram keeps each lane's vectors across the
        # CTA extrema reduction, then combines one histogram per warpgroup.
        warps = capacity // draws_per_warp
    if warps > WARPS_PER_WARPGROUP and (
        not can_widen
        or capacity > warps * draws_per_warp
        or capacity % (warps * WARP_SIZE * _REFERENCE_PROPOSAL_SCORE_VECTOR)
    ):
        raise TacticRejected(
            "wide reference proposals require overlapping parallel sampling "
            "and a score plane that fits the register cache"
        )
    return warps


def share_draws(tactic, next_n):
    return next_n > 1 and tactic.row_aligned and not tactic.score_tile_extrema


def max_ctas_query_tile(tactic, heads, next_n, smem_capacity):
    from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._vendor.prims_ts.sample.attn_score_config import (
        SampleConfigMaxCtas,
    )

    if tactic.tile_q is not None:
        return tactic.tile_q
    tile_q = SampleConfigMaxCtas.query_group_size(heads, next_n)
    columns = SampleConfigMaxCtas.padded_heads(heads)
    mma_n = tile_q * columns
    kv_stages = tactic.num_kv_stages or 1
    umma_stages = tactic.num_umma_stages or 1
    if mma_n * umma_stages > 512 or not SampleConfigMaxCtas.shared_tiles_fit(
        next_n,
        tile_q,
        mma_n,
        kv_stages,
        umma_stages,
        smem_capacity,
        query_columns=columns,
    ):
        return None
    return tile_q


def shared_sample_bounds(
    tactic,
    capacity,
    *,
    arch,
    math_mode,
    next_n,
    rows,
    score_rows,
    slots,
    sms,
    request_aligned,
):
    # Reuse bounds across tiles after an unrolled scan over query rows.
    min_window_tiles, max_bound_rows = 2, 8
    # Start the proposal after scoring when each grid fills an SM wave.
    return (
        is_sm100_family(arch)
        and math_mode == "relu_fast"
        and request_aligned
        and next_n <= max_bound_rows
        and tactic.tma_gather
        and tactic.proposal == "reference"
        and tactic.pdl_trigger is None
        and min(rows, slots) >= sms
        and capacity // ATTN_SCORE_TILING.mma_m
        >= min_window_tiles * (slots // score_rows)
    )


def cache_reference_proposal(tactic, rows, sms, capacity):
    from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._vendor.prims_ts.sample.attn_score_config import (
        _PROPOSAL_CACHED_SCORES_PER_THREAD,
    )
    from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._vendor.prims_ts.sample.attn_score_sample_max_ctas_kernel import (
        _REFERENCE_PROPOSAL_THREADS,
    )

    # Each reference proposal CTA caches one row's scores across its
    # extrema reduction when the grid fits in one SM wave.
    return (
        tactic.proposal == "reference"
        and rows <= sms
        and capacity <= _PROPOSAL_CACHED_SCORES_PER_THREAD * _REFERENCE_PROPOSAL_THREADS
    )


def max_ctas_slots(
    rows, score_rows, *, capacity, sms, tactic, balanced, request_aligned
):
    tiles_per_row = capacity // ATTN_SCORE_TILING.mma_m
    score_slots = _parallel_sampler_slots(
        score_rows, tiles_per_row, sms, balanced=balanced
    )
    if tactic.ctas_per_sm is not None:
        score_slots = min(tactic.ctas_per_sm * sms, score_rows * tiles_per_row)
    if tactic.cta_shards is not None:
        score_slots = score_rows * min(tactic.cta_shards, tiles_per_row)
    options = {"num_sms": sms, "_score_slots": score_slots}
    slots = options["_score_slots"] or max(1, sms // score_rows) * score_rows
    if request_aligned:
        slots = max(1, slots // score_rows) * score_rows
    umma = tactic.num_umma_stages or (1 if request_aligned else 2)
    keys = tactic.num_kv_stages or (umma if options["_score_slots"] is None else 1)
    return options, slots, umma, keys


def pipeline_sampler_grid(tactic, capacity, *, rows, sms, work_item_tokens):
    sample_units = (capacity + work_item_tokens - 1) // work_item_tokens
    grid = min((tactic.ctas_per_sm or 2) * sms, rows * sample_units)
    if tactic.cta_shards is not None:
        grid = rows * min(tactic.cta_shards, sample_units)
    return grid


def _wide_reference_fits_candidate(candidate, warps):
    from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._vendor.prims_ts.sample.attn_score_sample_max_ctas_kernel import (
        _WIDE_REFERENCE_PROPOSAL_REGISTER_CAP,
    )

    # A single-MMA stage uses the shorter drain sequence in SASS. Apply
    # the co-residency register budget only to the multi-MMA stage path.
    if not candidate.cfg.pdl or candidate.cfg.tile_kv <= ATTN_SCORE_TILING.mma_m:
        return True
    granularity = AttnScoreArchitectures.default.register_granularity
    bound = max(candidate.threads, candidate.launch_thread_bound[0])
    register_cap = candidate.ptxas_max_registers
    if register_cap is None:
        register_cap = (
            AttnScoreArchitectures.default.registers_per_sm // bound // granularity
        ) * granularity
    rounded = ((register_cap + granularity - 1) // granularity) * granularity
    proposal_registers = warps * WARP_SIZE * _WIDE_REFERENCE_PROPOSAL_REGISTER_CAP
    return (
        candidate.threads * rounded + proposal_registers
        <= AttnScoreArchitectures.default.registers_per_sm
    )


def _co_resident_reference_proposal(
    tactic, capacity, candidate, *, rows, next_n, num_sms
):
    from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._vendor.prims_ts.sample.attn_score_config import (
        _PROPOSAL_CACHED_SCORES_PER_THREAD,
    )
    from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._vendor.prims_ts.sample.attn_score_sample_max_ctas_kernel import (
        _REFERENCE_PROPOSAL_THREADS,
    )

    if tactic.implementation != "max_ctas" or tactic.proposal_warps is not None:
        return tactic
    score_tiles = capacity // ATTN_SCORE_TILING.mma_m
    static_row_wave = (
        tactic.cta_shards == score_tiles and rows * (score_tiles + 1) <= num_sms
    )
    # Two warpgroups halve the cached draws per lane. Keep the wider
    # proposal to two waves so the extra warps do not grow with batch size.
    # A single-query or static per-row scorer also feeds independent proposals.
    if (
        tactic.proposal == "reference"
        and tactic.pdl_trigger in (None, "early", "score_complete")
        and (next_n == 1 or tactic.row_aligned or static_row_wave)
        and not tactic.score_tile_extrema
        and capacity == _REFERENCE_PROPOSAL_THREADS * _PROPOSAL_CACHED_SCORES_PER_THREAD
        and rows <= 2 * num_sms
    ):
        tactic = dataclasses.replace(tactic, proposal_warps=2 * WARPS_PER_WARPGROUP)
    if not candidate.cfg.pdl or candidate.cfg.tile_kv <= ATTN_SCORE_TILING.mma_m:
        return tactic
    warps = max_ctas_proposal_warps(tactic, capacity)
    if warps != WARPS_PER_WARPGROUP and not _wide_reference_fits_candidate(
        candidate, warps
    ):
        return dataclasses.replace(tactic, proposal_warps=WARPS_PER_WARPGROUP)
    return tactic


def _parallel_sampler_slots(rows, tiles_per_row, sms, *, balanced=False, ctas_per_sm=4):
    # Split multi-row sample tiles across CTAs and cap the grid by the work.
    # Keep one row on its row-aligned grid, which already gives one tile per CTA.
    if balanced and 1 < rows < sms and tiles_per_row >= 2:
        return min(ctas_per_sm * sms, rows * tiles_per_row)
    return None
