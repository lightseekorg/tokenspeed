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

"""Host-side tuning and configuration selection for MXFP4 expert GEMMs."""

from __future__ import annotations

from typing import NamedTuple

import torch
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused._common import (
    _CDNA4_NUM_CUS,
    _CDNA4_NUM_XCDS,
    _GLUON_DOT_N_LANE,
    _NON_K_PRESHUFFLE_BLOCK_SIZE,
    _PERSISTENT_OVERSUBSCRIBE,
    _SWIZZLE_K_S_INNER,
    _TCP_INFLIGHT_CAP_BYTES,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.prefill_stage1 import (
    B_LAYOUT_GDOT128,
    weights_read_once,
)


class _GroupedMoEConfig(NamedTuple):
    """Sorting and stage-1 settings; both GEMMs share ``block_m``.

    ``wide_tiles`` runs E2M1 package prefill on the wide tiles: stage 1's
    64- or 128-row x 128-output tile and, in reduce mode on 64-row sort
    blocks, stage 2's 64 x 256 x 256 tile. Both keep every output element's
    K order, so they write the bits the general kernels write. The grouped
    and sorted tables request wide tiles. Each launch also checks eligibility
    with ``_stage1_wide_tile`` or ``_stage2_wide_tile``.
    """

    block_m: int
    stage1_num_warps: int
    use_minimum_route_chunks: bool
    runtime_rows: bool
    wide_tiles: bool
    # Both warmup enumerators key on this configuration, including the
    # cache policy even when the tile stays the same across its boundary.
    weight_nt: bool = False


# Finalized package prefill (precomputed routes, E2M1 activations), same key
# and entries; rows outside every range keep the density-based fallback.
_GROUPED_FINALIZE_MOE_CONFIGS = {
    # DeepSeek-V4.1 at TP4: the target MoE (384 experts, top-6) and the
    # DSpark draft MoE (128 experts, top-3). Four stage-1 warps on 32-row
    # tiles beat the fallback's one-warp 16- and 32-row tiles at 10-896 rows
    # on recorded decode routes.
    **{
        (5120, 576, 768, experts, experts, top_k): (
            (
                9,
                max_rows,
                _GroupedMoEConfig(
                    32,
                    4,
                    use_minimum_route_chunks=False,
                    runtime_rows=False,
                    wide_tiles=False,
                ),
            ),
        )
        for experts, top_k, max_rows in ((384, 6, 2048), (128, 3, 1024))
    },
}


def _stage1_wide_tile(
    wide_tiles: bool,
    block_m: int,
    hidden_dim: int,
    inter_dim: int,
    activation_format: str,
    b_layout: int,
    input_sorted: bool,
) -> bool:
    """Whether stage 1 takes its wide tile: the configuration asks for it and
    the call fits the tile (E2M1 rows from token order, GDOT128 weights, the
    sort block and shape). Other calls keep the general kernel."""
    return (
        wide_tiles
        and activation_format == "e2m1"
        and b_layout == B_LAYOUT_GDOT128.value
        and not input_sorted
        and block_m in (64, 128)
        and hidden_dim % 256 == 0
        and hidden_dim >= 512
        and inter_dim % 128 == 0
    )


def _stage2_wide_tile(
    wide_tiles: bool,
    block_m: int,
    out_dim: int,
    k: int,
    activation_format: str,
    b_layout: int,
    reduces: bool,
) -> bool:
    """Whether stage 2 (``out_dim`` columns, ``k``-wide rows) takes its wide
    tile: the configuration asks for it, in reduce mode on 64-row sort
    blocks over GDOT128 weights. Other calls keep the general kernel."""
    return (
        wide_tiles
        and reduces
        and block_m == 64
        and activation_format == "e2m1"
        and b_layout == B_LAYOUT_GDOT128.value
        and out_dim % 256 == 0
        and k % 256 == 0
        and k >= 512
    )


# Key: hidden width, intermediate width, padded W2 K, local/global experts, top-k.
# Entries: inclusive row bounds and the shared sorting/GEMM configuration.
_GROUPED_MOE_CONFIGS = {
    (4096, 4096, 4096, local_experts, 256, 8): (
        (
            49,
            128,
            _GroupedMoEConfig(
                32,
                4,
                use_minimum_route_chunks=True,
                runtime_rows=False,
                wide_tiles=False,
            ),
        ),
        (
            129,
            191,
            _GroupedMoEConfig(
                32,
                4,
                use_minimum_route_chunks=False,
                runtime_rows=True,
                wide_tiles=False,
            ),
        ),
        # 64-row blocks on the wide tiles. Measured faster than the general
        # tiles from 3k to 24k rows (one EP rank, served facade) and checked
        # at 192-2k and 32k-64k rows (see the MoE README). Through 256 rows
        # most deferred plans take route tiles before this table. The upper
        # bound is the stage-1 launcher's: token-order E2M1 rows of 2,048
        # bytes must span less than 2^31 bytes.
        (
            192,
            (1 << 31) // (4096 // 2) - 1,
            _GroupedMoEConfig(
                64,
                2,
                use_minimum_route_chunks=False,
                runtime_rows=False,
                wide_tiles=True,
            ),
        ),
    )
    for local_experts in (32, 64)
}

# Sorted prefill keyed by hidden width, local intermediate width, experts, top-k.
# TP8 gathers eight 512-column slices before down. The ordinary deferred
# path has the same gate/up shape but only a 512-wide down K.
_SORTED_MOE_CONFIGS = {
    # On one MI355X the projection pair ran faster on recorded routes at
    # 2049, 2062, 3072, 4096, 4097, 6144 and 8192 rows. Start where the
    # density heuristic switches to 128-row sort blocks. Below that boundary
    # the gains varied by layer, including a regression at 1536 rows.
    # The gain depends on routing. At 4096 rows one synthetic distribution
    # cut padding by only 192 slots and took 10.6% longer including the sort.
    (4096, 512, 256, 8): (
        (
            2049,
            8192,
            _GroupedMoEConfig(
                64,
                2,
                use_minimum_route_chunks=False,
                runtime_rows=False,
                wide_tiles=True,
            ),
        ),
    ),
}

# On the deferred EP4 wide GDOT128 path, one histogram with nine 256-route
# scatter programs saved 4.04 us per layer (2.19%) through the owner reduction
# on MI355X. This covers up to 36 eight-token verify blocks. At 289 rows a
# tenth scatter program competes for the same atomic counters. Keep that
# unmeasured schedule and other GEMM layouts on their existing sort.
# Key: hidden, intermediate, local/global experts, top-k.
_LOCAL_ROUTE_MAP_ROWS = {(4096, 4096, 64, 256, 8): range(257, 289)}

# Muse Spark's concentrated routing reuses one expert across several 32-row
# groups. From 192 rows the wide GEMMs can share each weight tile across 64
# rows. Keep route tiles for generic plans where uniform traffic favors them.
_CONCENTRATED_WIDE_ROWS = {(4096, 4096, 64, 256, 8): range(192, 257)}

# SiTU package prefill, same key and entries; rows outside every range keep the
# density-based fallback.
_GROUPED_SITU_MOE_CONFIGS = {
    # Kimi K3.1 at TP8. Four stage-1 warps beat fewer at 32- and 64-row
    # tiles, and 64-row tiles beat 128-row tiles while their padding is the
    # larger cost.
    (3584, 384, 512, 896, 896, 16): (
        (
            449,
            1792,
            _GroupedMoEConfig(
                32,
                4,
                use_minimum_route_chunks=False,
                runtime_rows=False,
                wide_tiles=False,
            ),
        ),
        (
            1793,
            16384,
            _GroupedMoEConfig(
                64,
                4,
                use_minimum_route_chunks=False,
                runtime_rows=False,
                wide_tiles=False,
            ),
        ),
    ),
}


class _RouteTileStage(NamedTuple):
    """Tile widths, prefetch depth, wave count and scale loads for one GEMM.

    ``block_n`` and ``block_k`` are the output and K tile widths.
    ``prefetch_tiles`` (``PREFETCH_TILES``) is how many K tiles' loads it
    keeps in flight ahead of the MFMA. ``num_warps`` is the launch's
    ``num_warps``, which on gfx950 counts waves (wavefronts) per program.
    ``pair_scales`` lets each lane read both weight scales for a 256-wide
    K tile in one aligned word. Byte-offset panels use separate loads.
    """

    block_n: int
    block_k: int
    prefetch_tiles: int
    num_warps: int
    pair_scales: bool


class _RouteTileConfig(NamedTuple):
    """Route-tiled A4W4 expert schedule (deferred, token/slot-order outputs).

    ``route_capacity`` bounds the call's row count. Stage 1 groups the routes
    by expert straight from the top-k IDs, in tiles of at most ``block_m``
    routes (a token's top-k expert IDs are distinct, so an expert gets at most
    one route per row, and at most ``route_capacity / block_m`` tiles). It is a
    compile-time bound that sizes the grouping, so it is bucketed to powers of
    two. ``block_m`` is the route tile's row count, the MFMA M of both stages
    (``BLOCK_M``): each tile reads its expert's weight slice once, so larger
    tiles mean fewer weight reads for experts with many routes. It does not
    change any row's K order, so results are bitwise identical across values.
    ``pack_members`` selects a prefix scan over 16-slot runs for stage 1
    when it groups routes directly from the top-k IDs. With aligned weight
    scales, ``single_job`` assigns at most one gate/up tile to each program.
    On pregrouped routes, ``cache_repeated`` lets stage 1 cache gate and up
    weights that more than one group reads. Each choice is fixed per table
    entry at server start.
    """

    route_capacity: int
    stage1: _RouteTileStage
    stage2: _RouteTileStage
    block_m: int
    pack_members: bool
    single_job: bool
    cache_repeated: bool


_WIDE_STAGE1 = _RouteTileStage(128, 256, 1, 4, pair_scales=False)
# At EP1, overlapping the next K tile's loads did not help at 17-128 rows,
# so pipelining is off. Load the scales for the two 128-wide MFMA steps
# together from one word per lane.
_EP1_STAGE = _RouteTileStage(128, 256, 0, 4, pair_scales=True)
_EP1_STAGE2 = _RouteTileStage(128, 256, 0, 1, pair_scales=True)
# Grouping routes in the GEMMs leaves one program per expert and 64-column
# slice, fewer than one per route, so each keeps up to eight K tiles of loads
# in flight to keep HBM busy.
_ID_GROUPS_STAGE = _RouteTileStage(64, 128, 8, 4, pair_scales=False)
# At EP1, 128-column stage 2 tiles (four K tiles each) beat 64-column tiles
# at 14-16 rows.
_EP1_ID_STAGE2 = _RouteTileStage(128, 128, 8, 4, pair_scales=False)

# Key: hidden width, intermediate width, local experts, global experts, top-k.
# Entries: inclusive row bounds and the route-tile schedule. Rows outside every
# entry fall through to the direct decode or grouped (staged package) path,
# which produce bitwise-identical results.
#
# Measured on MI355X against the direct decode or staged package path: one MoE
# layer per call in graph replay, rotating over four weight copies so weights
# come from HBM. The 17+ row entries used uniform and Zipf(1.0) expert routing,
# three random routing samples each; each upper row bound is the largest
# power-of-two route capacity below the row count from which samples are
# consistently slower than the package path, isolated outliers noted per entry.
# The <= 16 row entries (routes grouped from the top-k IDs) used top-k IDs
# recorded in serving (speculative verify and plain decode, busiest EP8 rank)
# and uniform routing, three samples each.
#
# EP8 (32 local experts), 4-16 rows: faster than the separate route grouping
# kernels it replaced, with verify and with plain decode routing. The
# EP4 4-16 row entries were not re-measured.
_ID_ROUTE_TILES = (
    (
        4,
        16,
        _RouteTileConfig(
            16,
            _ID_GROUPS_STAGE,
            _ID_GROUPS_STAGE,
            block_m=16,
            pack_members=False,
            single_job=False,
            cache_repeated=False,
        ),
    ),
)
# EP8 (32 local experts), 49-256 rows: faster than the staged package with
# uniform and Zipf routing, except one very skewed 224-row sample. Zipf
# samples are slower from 384 rows, so the bound is 256. EP8 17-64 rows:
# faster than a 64-column stage 1 / 16-column stage 2 schedule over four
# samples; in the down projection (stage 2), a 256-wide K tile is about as
# fast as a 128-wide one at 49-64 rows.
_EP_ROUTE_TILES = _ID_ROUTE_TILES + (
    (
        17,
        64,
        _RouteTileConfig(
            64,
            _WIDE_STAGE1,
            _RouteTileStage(64, 256, 1, 1, pair_scales=False),
            block_m=16,
            pack_members=False,
            single_job=False,
            cache_repeated=False,
        ),
    ),
    (
        65,
        128,
        _RouteTileConfig(
            128,
            _WIDE_STAGE1,
            _RouteTileStage(64, 128, 1, 1, pair_scales=False),
            block_m=16,
            pack_members=False,
            single_job=False,
            cache_repeated=False,
        ),
    ),
    # More routes per expert favor the longer down-projection K tile.
    # Keep streaming gate/up weights on EP8 with 16-route tiles. The
    # reuse measurement below covers only EP4 with 32-route tiles.
    (
        129,
        256,
        _RouteTileConfig(
            256,
            _WIDE_STAGE1,
            _RouteTileStage(64, 256, 1, 1, pair_scales=False),
            block_m=16,
            pack_members=False,
            single_job=False,
            cache_repeated=False,
        ),
    ),
)
# At 17-256 rows EP4 reads twice as many gate/up columns per program as
# EP8. At 56-128 rows, popular experts in captured verification traffic
# often fill several 16-route tiles. A full 32-route tile reads the weights
# once for twice as many routes. The down projection takes 64 columns per
# program and 256 K elements per iteration to keep enough programs active.
# On MI355X this cut mean time through the routed sum and all-reduce for
# captured top-k IDs at 56, 64, 80 and 96 rows. Uniform and Zipf controls
# were up to 3% slower per row count on average with just the tile changes.
_EP4_WIDE_STAGE1 = _RouteTileStage(256, 256, 1, 4, pair_scales=True)
_EP4_VERIFY_STAGE2 = _RouteTileStage(64, 256, 1, 1, pair_scales=True)
_EP4_ROUTE_TILES = _ID_ROUTE_TILES + (
    (
        17,
        55,
        _RouteTileConfig(
            64,
            _RouteTileStage(256, 256, 1, 4, pair_scales=False),
            _RouteTileStage(128, 128, 1, 1, pair_scales=False),
            block_m=16,
            pack_members=False,
            single_job=False,
            cache_repeated=False,
        ),
    ),
    # Packing the lookup saved 1.07–2.19% at 56–128 rows on these 32-route
    # tiles. It slowed the earlier 16-route EP4 tiles at 56 and 64 rows.
    (
        56,
        64,
        _RouteTileConfig(
            64,
            _EP4_WIDE_STAGE1,
            _EP4_VERIFY_STAGE2,
            block_m=32,
            pack_members=True,
            single_job=True,
            cache_repeated=False,
        ),
    ),
    (
        65,
        128,
        _RouteTileConfig(
            128,
            _EP4_WIDE_STAGE1,
            _EP4_VERIFY_STAGE2,
            block_m=32,
            pack_members=True,
            single_job=True,
            cache_repeated=False,
        ),
    ),
    # Use 32-route tiles to reduce repeated weight reads for popular experts.
    # With paired scale loads, caching gate/up weights across groups saved 2.29%
    # through reduction at 136 and 160 rows on recorded Muse Spark routes
    # (four MI355X GPUs). Eligible Muse Spark calls at 192-256 rows use wide
    # tiles instead.
    (
        129,
        256,
        _RouteTileConfig(
            256,
            _EP4_WIDE_STAGE1,
            _RouteTileStage(128, 128, 1, 1, pair_scales=False),
            block_m=32,
            pack_members=False,
            single_job=False,
            cache_repeated=True,
        ),
    ),
)
_ROUTE_TILE_CONFIGS = {
    (4096, 4096, 32, 256, 8): _EP_ROUTE_TILES,
    (4096, 4096, 64, 256, 8): _EP4_ROUTE_TILES,
    # EP1 (TP8 intermediate shard), 10-16 rows: grouping the routes from the
    # top-k IDs beats the direct decode on recorded verify and plain decode
    # routing, except a few plain decode samples with many distinct experts.
    # At 6-8 rows plain decode routing loses, so the direct decode keeps
    # them. 17-128 rows: faster than the staged package; with uniform and
    # Zipf routing it breaks even at 160 rows.
    (4096, 512, 256, 256, 8): (
        (
            10,
            16,
            _RouteTileConfig(
                16,
                _ID_GROUPS_STAGE,
                _EP1_ID_STAGE2,
                block_m=16,
                pack_members=False,
                single_job=False,
                cache_repeated=False,
            ),
        ),
        # Stage 1's grouping cost grows with the route capacity, so 17-32
        # rows take a 32-route capacity.
        (
            17,
            32,
            _RouteTileConfig(
                32,
                _EP1_STAGE,
                _EP1_STAGE2,
                block_m=16,
                pack_members=True,
                single_job=False,
                cache_repeated=False,
            ),
        ),
        (
            33,
            64,
            _RouteTileConfig(
                64,
                _EP1_STAGE,
                _EP1_STAGE2,
                block_m=16,
                pack_members=True,
                single_job=False,
                cache_repeated=False,
            ),
        ),
        (
            65,
            128,
            _RouteTileConfig(
                128,
                _EP1_STAGE,
                _EP1_STAGE2,
                block_m=16,
                pack_members=True,
                single_job=False,
                cache_repeated=False,
            ),
        ),
    ),
}
assert all(
    config.route_capacity & (config.route_capacity - 1) == 0
    and config.block_m in (16, 32)
    and config.block_m <= config.route_capacity
    and config.route_capacity >= max_rows
    and (
        not config.single_job
        or (
            config.pack_members
            and config.block_m == 32
            and config.route_capacity <= 128
            and config.stage1.pair_scales
            and config.stage1.block_n == 256
            and config.stage1.block_k == 256
            and config.stage1.num_warps == 4
        )
    )
    and all(
        not stage.pair_scales or stage.block_k == 256
        for stage in (config.stage1, config.stage2)
    )
    for entries in _ROUTE_TILE_CONFIGS.values()
    for _, max_rows, config in entries
)

# Key: hidden width, intermediate width, local experts, global experts, top-k.
# K tiles of loads the direct decode stage 1 (one program per route and
# 64-column slice) keeps in flight ahead of its MFMA. Shapes without an entry
# load one K tile at a time (0).
_DIRECT_STAGE1_PREFETCH_TILES = {
    # EP1 (TP8 intermediate shard). Measured on MI355X with both MoE stages
    # in graph replay over four cold weight copies at 1-12 rows; depths 1-4
    # were slower than 8. The EP8 shard showed no consistent gain at any
    # depth, so it keeps 0.
    (4096, 512, 256, 256, 8): 8,
}


def _select_direct_stage1_prefetch_tiles(
    *,
    hidden_dim: int,
    inter_dim: int,
    num_local_experts: int,
    num_experts: int | None,
    top_k: int,
) -> int:
    """Return the direct decode stage 1's ``PREFETCH_TILES`` for this shape."""
    shape = (hidden_dim, inter_dim, num_local_experts, num_experts, top_k)
    return _DIRECT_STAGE1_PREFETCH_TILES.get(shape, 0)


# Key: hidden width, intermediate width, local experts, global experts, top-k.
# Entries: inclusive row bounds and the deferred direct decode stage 2's
# BLOCK_N (columns per program; one route per program). Rows outside every
# entry keep the default. Wider tiles give each program more weight columns
# to stream per route.
_DIRECT_STAGE2_DEFERRED_BLOCK_N = {
    # EP1 (TP8 intermediate shard). Measured on MI355X against 16 columns
    # with both MoE stages in graph replay over four cold weight copies and
    # recorded verify and plain decode routing. 1-2 rows keep 16: wider
    # tiles were slower there.
    (4096, 512, 256, 256, 8): ((3, 5, 32), (6, 9, 64)),
}


def _select_direct_stage2_deferred_block_n(
    num_tokens: int,
    *,
    hidden_dim: int,
    inter_dim: int,
    num_local_experts: int,
    num_experts: int | None,
    top_k: int,
) -> int | None:
    """Return the deferred direct decode stage 2's ``BLOCK_N`` for this shape
    and row count, or None for the default."""
    shape = (hidden_dim, inter_dim, num_local_experts, num_experts, top_k)
    for min_rows, max_rows, block_n in _DIRECT_STAGE2_DEFERRED_BLOCK_N.get(shape, ()):
        if min_rows <= num_tokens <= max_rows:
            return block_n
    return None


# Largest row count any route-tile entry serves; callers that do not want
# route tiles pass 0 instead.
_ROUTE_TILE_MAX_M = max(
    max_rows for entries in _ROUTE_TILE_CONFIGS.values() for _, max_rows, _ in entries
)


# Key: hidden width, intermediate width, local experts, global experts, top-k.
# Entries: inclusive row bounds and how many route-tile stage-2 jobs (route
# groups x output tiles) still get one program each; past it, the persistent
# programs loop over the jobs. Rows outside every entry keep the persistent
# programs. One program a job removes the tail where a few persistent programs
# run a second job alone after the rest finish.
_ROUTE_TILE_STAGE2_SINGLE_ROUND_JOBS = {
    # With 64 columns per program, 3072 programs cover up to 48 groups
    # in one round. The same limit for both capacities lets 56-128 rows
    # share one down-projection specialization.
    (4096, 4096, 64, 256, 8): ((56, 128, 3072),),
}


def _select_route_tile_stage2_single_round_jobs(
    num_tokens: int,
    *,
    hidden_dim: int,
    inter_dim: int,
    num_local_experts: int,
    num_experts: int,
    top_k: int,
) -> int:
    """Return the route-tile stage 2's one-program-a-job bound in jobs, or 0."""
    shape = (hidden_dim, inter_dim, num_local_experts, num_experts, top_k)
    for min_rows, max_rows, jobs in _ROUTE_TILE_STAGE2_SINGLE_ROUND_JOBS.get(shape, ()):
        if min_rows <= num_tokens <= max_rows:
            return jobs
    return 0


def _select_route_tile_config(
    num_tokens: int,
    *,
    hidden_dim: int,
    inter_dim: int,
    num_local_experts: int,
    num_experts: int,
    top_k: int,
) -> _RouteTileConfig | None:
    """Return the route-tile schedule for this shape and row count, if any."""
    shape = (hidden_dim, inter_dim, num_local_experts, num_experts, top_k)
    for min_rows, max_rows, config in _ROUTE_TILE_CONFIGS.get(shape, ()):
        if min_rows <= num_tokens <= max_rows:
            return config
    return None


def _select_grouped_moe_block_m(
    num_tokens: int,
    top_k: int,
    num_experts: int,
) -> int:
    """Limit per-expert padding for sparse routes without shrinking dense tiles."""
    routed_rows = num_tokens * top_k
    if routed_rows <= 8 * num_experts:
        return 16
    if routed_rows <= 32 * num_experts:
        return 32
    if routed_rows <= 64 * num_experts:
        return 64
    # Lower padding outweighs 128-row tile reuse at these route densities.
    if 128 * num_experts < routed_rows <= 320 * num_experts:
        return 64
    return 128


def _select_grouped_moe_config(
    num_tokens: int,
    *,
    hidden_dim: int,
    inter_dim: int,
    stage2_k: int,
    num_local_experts: int,
    num_experts: int,
    top_k: int,
    activation_format: str,
    do_finalize: bool,
    precomputed_routes: bool,
    swiglu_args: tuple[float, float, float],
    situ_linear_beta: float | None,
) -> _GroupedMoEConfig:
    """Select shape-tuned tiles and sorting, retaining density-based fallbacks."""
    shape = (
        hidden_dim,
        inter_dim,
        stage2_k,
        num_local_experts,
        num_experts,
        top_k,
    )
    table = {}
    if activation_format == "e2m1" and precomputed_routes:
        if (
            not do_finalize
            and swiglu_args == (1.0, 0.0, 0.0)
            and situ_linear_beta is None
        ):
            table = _GROUPED_MOE_CONFIGS
        elif situ_linear_beta is not None:
            table = _GROUPED_SITU_MOE_CONFIGS
        elif do_finalize:
            table = _GROUPED_FINALIZE_MOE_CONFIGS
    for min_rows, max_rows, config in table.get(shape, ()):
        if min_rows <= num_tokens <= max_rows:
            break
    else:
        if activation_format == "e4m3":
            block_m = 32 if num_tokens <= 2048 else 64
            warps = 8
        else:
            block_m = _select_grouped_moe_block_m(num_tokens, top_k, num_experts)
            warps = max(1, block_m // 32)
        config = _GroupedMoEConfig(
            block_m,
            warps,
            use_minimum_route_chunks=False,
            runtime_rows=False,
            wide_tiles=False,
        )
    # The sort drops nonlocal routes on EP ranks. Estimate density before
    # filtering, using global routes and global experts for both stages.
    return config._replace(
        weight_nt=weights_read_once(num_tokens, top_k, num_experts, config.block_m)
    )


def _select_sorted_moe_config(
    rows: int,
    *,
    hidden_dim: int,
    inter_dim: int,
    num_experts: int,
    top_k: int,
    swiglu_args: tuple[float, float, float],
) -> _GroupedMoEConfig:
    """Choose the shared sort and GEMM tiles for the two sorted calls."""
    if swiglu_args == (1.0, 0.0, 0.0):
        shape = (hidden_dim, inter_dim, num_experts, top_k)
        for min_rows, max_rows, config in _SORTED_MOE_CONFIGS.get(shape, ()):
            if min_rows <= rows <= max_rows:
                return config
    return _select_grouped_moe_config(
        rows,
        hidden_dim=hidden_dim,
        inter_dim=inter_dim,
        stage2_k=inter_dim,
        num_local_experts=num_experts,
        num_experts=num_experts,
        top_k=top_k,
        activation_format="e2m1",
        do_finalize=False,
        precomputed_routes=True,
        swiglu_args=swiglu_args,
        situ_linear_beta=None,
    )


def package_prefill_row_families(
    min_rows: int,
    max_rows: int,
    *,
    hidden_dim: int,
    inter_dim: int,
    num_experts: int,
    top_k: int,
    swiglu_args: tuple[float, float, float],
) -> list[int]:
    """One token count per package-prefill compilation in ``[min_rows, max_rows]``.

    Covers all-local experts with precomputed routes and E2M1 activations, as
    the sorted gate/up and down halves run them. Compile-time values follow
    the grouped configuration, the sort's route tile width, and the divisibility
    by 16 that Triton keys on for the runtime route count. The configuration
    includes the row-dependent weight cache policy for both GEMMs.
    """
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.moe_sorting import route_chunks

    first_rows: dict[tuple, int] = {}
    for rows in range(min_rows, max_rows + 1):
        config = _select_sorted_moe_config(
            rows,
            hidden_dim=hidden_dim,
            inter_dim=inter_dim,
            num_experts=num_experts,
            top_k=top_k,
            swiglu_args=swiglu_args,
        )
        _, _, route_tile = route_chunks(
            rows * top_k,
            num_experts,
            use_minimum_route_chunks=config.use_minimum_route_chunks,
            runtime_rows=config.runtime_rows,
        )
        key = (config, route_tile, rows * top_k % 16 == 0)
        first_rows.setdefault(key, rows)
    return sorted(first_rows.values())


def _effective_scale_load_mode(
    mode: str,
    block_m: int,
    block_n: int,
    block_k: int,
    scale_block: int,
    has_x_scale: bool,
    has_w_scale: bool,
) -> str:
    if mode != "swizzle":
        return mode
    # CDNA4MXScaleLayout requires BLOCK_K_S >= 8 and BLOCK_{M,N} %
    # 32 == 0 when the corresponding scale is present. Hard-assert
    # (no fallback) -- the input scale tensor is already in the
    # upstream swizzled storage.
    bk_s = block_k // scale_block
    assert bk_s >= _SWIZZLE_K_S_INNER, (
        f"swizzle requires BLOCK_K // SCALE_BLOCK >= "
        f"{_SWIZZLE_K_S_INNER} (got BLOCK_K={block_k}, "
        f"SCALE_BLOCK={scale_block} -> BLOCK_K_S={bk_s}). Bump "
        f"BLOCK_K to >= {_SWIZZLE_K_S_INNER * scale_block}."
    )
    if has_x_scale:
        assert block_m % _NON_K_PRESHUFFLE_BLOCK_SIZE == 0, (
            f"swizzle requires BLOCK_M % "
            f"{_NON_K_PRESHUFFLE_BLOCK_SIZE} == 0 when x_scale is "
            f"present (got BLOCK_M={block_m})."
        )
    if has_w_scale:
        assert block_n % _NON_K_PRESHUFFLE_BLOCK_SIZE == 0, (
            f"swizzle requires BLOCK_N % "
            f"{_NON_K_PRESHUFFLE_BLOCK_SIZE} == 0 when w_scale is "
            f"present (got BLOCK_N={block_n})."
        )
    return "swizzle"


# CDNA4 MFMA scaled = 16x16x128.
_MFMA_SCALED_K = 128


_MFMA_M = 16


def _round_up_int(x: int, m: int) -> int:
    return ((x + m - 1) // m) * m


def _clamp_block_m(block_m: int, M: int) -> int:
    target = max(_MFMA_M, min(block_m, _round_up_int(M, _MFMA_M)))
    return 1 << (target.bit_length() - 1)


def _ragged_slice_size(a_ragged_metadata, M: int) -> int | None:
    """Per-expert M hint for autotune (mirrors upstream
    ``opt_flags_amd``'s formula). Returns ``None`` on no metadata."""
    if a_ragged_metadata is None:
        return None
    expected = getattr(a_ragged_metadata, "expected_slice_size", None)
    if expected is not None:
        return int(expected)
    try:
        n_slices = int(a_ragged_metadata.slice_sizes.shape[0])
    except (AttributeError, IndexError):
        return None
    return max(1, M // max(1, n_slices))


def _autotune_block(
    M: int,
    N: int,
    K: int,
    *,
    do_swiglu: bool = False,
    x_format: str = "e2m1",
    scale_load_mode: str = "transpose",
    slice_size: int | None = None,
    block_m: int | None = None,
    block_n: int | None = None,
    block_k: int | None = None,
    use_slice_n: bool | None = None,
    large_slice_size: int | None = None,
    large_m: int | None = None,
) -> tuple[int, int, int, int, bool | None, bool]:
    """Pick the scaled-MFMA tile route.

    Sweep-tuned on gpt-oss-120b (H=I=2880, E=128, top_k=4) at MI355.
    Tiers off logical ``M`` and the per-expert ``slice_size`` hint;
    ``BLOCK_K`` must be a multiple of 128 (MFMA 16x16x128).
    """
    is_fp8 = x_format == "e4m3"
    if slice_size is not None and slice_size <= 16:
        # tinny ragged decode
        bm, bn, bk, nw = 64, 128, 256, 4
    elif slice_size is not None and slice_size <= 64 and M <= 8192:
        # mid ragged decode
        bm, bn, bk, nw = 64, 128, 256, 4
    elif M <= 512:
        bm, bn, bk, nw = 64, 128, 512, 8
    elif is_fp8:
        # fp8 X is 1 byte/elem (lower VGPR pressure); prefill promotes
        # to (128, 256, 256, NW=4) -- sliceMN sweet spot for dispatch.
        if M <= 8192:
            # combine + preshuffled W requires NW=4 (LinearLayout bases);
            # dispatch tolerates NW=8 since OUT_BLOCK_N halving sidesteps
            # the BN=256 / SLICE_N constraint at the BN=256 tile.
            bm, bn, bk, nw = (64, 256, 128, 8) if do_swiglu else (64, 256, 128, 4)
        elif do_swiglu:
            # Preshuffled dispatch may lower BM in the launcher so BN=256 can
            # use SliceN over two 128-wide packed half-tiles.
            bm, bn, bk, nw = 128, 256, 128, 4
        else:
            # combine path: keep BN=256 throughput but force BM<=64
            # so ``_resolve_use_slice_n`` enables USE_SLICE_N=True
            # (half-tile path), which the preshuffled-W static_assert
            # explicitly accepts. NW=4 also required.
            bm, bn, bk, nw = 64, 256, 128, 4
    else:
        # mxfp4 X dequant adds VGPR pressure; same sliceMN sweet spot
        # at the prefill tier.
        if M <= 8192:
            bm, bn, bk, nw = 64, 256, 256, 4
        elif do_swiglu:
            bm, bn, bk, nw = 128, 256, 256, 4
        else:
            bm, bn, bk, nw = 64, 256, 256, 4
    # Clamp tile to actual shape (avoid over-tile + NaN-padded
    # reduction on tiny test shapes).
    bm = _clamp_block_m(bm, M)
    bn = max(_MFMA_M, min(bn, _round_up_int(N, _MFMA_M)))
    bk = max(_MFMA_SCALED_K, min(bk, _round_up_int(K, _MFMA_SCALED_K)))
    # Swizzle unswizzle reshape requires BLOCK_K_S >= 8 (= BLOCK_K
    # >= 256 with SCALE_BLOCK=32).
    if scale_load_mode == "swizzle":
        bk = max(bk, 256)
        bk = min(bk, _round_up_int(K, _MFMA_SCALED_K))

    requested_block_m = block_m
    requested_block_n = block_n
    block_m = block_m or bm
    block_n = block_n or bn
    block_k = block_k or bk

    use_small_m = (
        requested_block_m is None
        and slice_size is not None
        and slice_size < 16
        and 1024 <= M < 2048
    )
    use_medium_m = (
        requested_block_m is None
        and slice_size is not None
        and slice_size <= 16
        and 2048 <= M < 4096
    )
    use_large_m = (
        requested_block_m is None
        and slice_size is not None
        and large_slice_size is not None
        and large_m is not None
        and slice_size >= large_slice_size
        and M >= large_m
    )
    if use_small_m:
        block_m = 16
    elif use_medium_m:
        block_m = 32
    elif use_large_m:
        block_m = 128
        if use_slice_n is None:
            use_slice_n = True

    if requested_block_n is None and block_n == 128 and N >= 256:
        # The tuned prefill route consumes a 256-wide execution tile through the
        # SliceN pipeline.  Preshuffled W reads two 128-wide packed half-tiles;
        # non-preshuffled W reads the same two half-tiles from the normal LDS
        # layout, keeping the compute schedule aligned across both variants.
        block_n = 256

    if block_n == 256 and block_m > 64 and not use_large_m:
        block_m = 64

    if (
        requested_block_m is None
        and scale_load_mode == "swizzle"
        and x_format == "e2m1"
        and block_m < _NON_K_PRESHUFFLE_BLOCK_SIZE
    ):
        block_m = _NON_K_PRESHUFFLE_BLOCK_SIZE

    return block_m, block_n, block_k, nw, use_slice_n, use_small_m


def _autotune_pid_swizzle(
    num_tiles_total: int,
    grid_m_padded: int,
    block_m: int,
) -> tuple[int, int]:
    if num_tiles_total < 256:
        return 1, 1
    if block_m < 32:
        return 1, 1
    if grid_m_padded >= 8 and grid_m_padded % 4 == 0:
        group_m = 4
    elif grid_m_padded >= 2 and grid_m_padded % 2 == 0:
        group_m = 2
    else:
        group_m = 1
    xcd_swizzle = _CDNA4_NUM_XCDS if num_tiles_total % _CDNA4_NUM_XCDS == 0 else 1
    return group_m, xcd_swizzle


_LaunchTuning = tuple[int | None, int | None, bool | None, bool]


def _default_prefill_launch_tuning() -> _LaunchTuning:
    return 1, None, None, False


def _dispatch_prefill_launch_tuning(m: int) -> _LaunchTuning:
    if m <= 1024:
        return 1, _CDNA4_NUM_XCDS, None, False
    if m <= 2048:
        return 1, 4, None, False
    if m <= 4096:
        return 1, _CDNA4_NUM_XCDS, True, False
    return _default_prefill_launch_tuning()


def _combine_prefill_launch_tuning(m: int) -> _LaunchTuning:
    if m <= 1024:
        return 1, _CDNA4_NUM_XCDS, None, False
    if m <= 2048:
        return 1, 4, None, False
    if m <= 4096:
        return 1, _CDNA4_NUM_XCDS, True, False
    if m < 16384:
        return 1, 4, None, False
    return 1, 4, None, True


def _prefill_launch_tuning(
    op: str,
    *,
    m: int,
    use_slice_mn: bool,
) -> _LaunchTuning:
    if use_slice_mn:
        return _default_prefill_launch_tuning()

    if op == "dispatch":
        return _dispatch_prefill_launch_tuning(m)
    if op == "combine":
        return _combine_prefill_launch_tuning(m)
    return _default_prefill_launch_tuning()


def _persistent_grid_size(num_tiles_total: int) -> int:
    if num_tiles_total <= 0:
        return 1
    return max(1, min(num_tiles_total, _CDNA4_NUM_CUS * _PERSISTENT_OVERSUBSCRIBE))


def _needs_scale_lds(
    x_format: str, has_x_block_scale: bool, has_w_block_scale: bool
) -> bool:
    return (has_x_block_scale and x_format == "e2m1") or has_w_block_scale


def _can_use_slice_n(
    bm: int,
    bn: int,
    *,
    scale_load_mode: str,
    x_format: str,
    has_x_block_scale: bool,
    has_w_block_scale: bool,
) -> bool:
    if bn < 256 or bm < 16 or (bn // 2) % 64 != 0:
        return False
    if _needs_scale_lds(x_format, has_x_block_scale, has_w_block_scale):
        return scale_load_mode == "swizzle"
    return True


def _resolve_use_slice_n(
    use_slice_n: bool | None,
    bm: int,
    bn: int,
    *,
    scale_load_mode: str,
    x_format: str,
    has_x_block_scale: bool,
    has_w_block_scale: bool,
    bk: int,
) -> bool:
    if use_slice_n is not None:
        enabled = bool(use_slice_n)
    else:
        w_bytes = (bn * bk) // 2
        enabled = bn >= 256 and bm <= 64 and w_bytes >= _TCP_INFLIGHT_CAP_BYTES
    return enabled and _can_use_slice_n(
        bm,
        bn,
        scale_load_mode=scale_load_mode,
        x_format=x_format,
        has_x_block_scale=has_x_block_scale,
        has_w_block_scale=has_w_block_scale,
    )


def _can_use_slice_mn(
    bm: int,
    bn: int,
    *,
    num_buffers: int,
    scale_load_mode: str,
    x_format: str,
    has_x_block_scale: bool,
    has_w_block_scale: bool,
) -> bool:
    if bm < 128 or bn < 128:
        return False
    if (bm // 2) % 64 != 0 or (bn // 2) % 64 != 0:
        return False
    if num_buffers < 2:
        return False
    if _needs_scale_lds(x_format, has_x_block_scale, has_w_block_scale):
        return scale_load_mode == "swizzle"
    return True


def _resolve_use_slice_mn(
    use_slice_mn: bool | None,
    bm: int,
    bn: int,
    *,
    num_buffers: int,
    scale_load_mode: str,
    x_format: str,
    has_x_block_scale: bool,
    has_w_block_scale: bool,
    use_slice_n: bool = False,
    bk: int,
) -> bool:
    if use_slice_n:
        return False
    if use_slice_mn is not None:
        enabled = bool(use_slice_mn)
    else:
        w_bytes = (bn * bk) // 2 if x_format == "e2m1" else bn * bk
        enabled = bm >= 128 and bn >= 128 and w_bytes >= 16 * 1024 and (bm + bn) >= 384
    return enabled and _can_use_slice_mn(
        bm,
        bn,
        num_buffers=num_buffers,
        scale_load_mode=scale_load_mode,
        x_format=x_format,
        has_x_block_scale=has_x_block_scale,
        has_w_block_scale=has_w_block_scale,
    )


def _preshuffled_layout_block_n(w: torch.Tensor) -> int:
    block_n = int(getattr(w, "gluon_dot_block_n", 128))
    if block_n <= 0 or block_n % _GLUON_DOT_N_LANE != 0:
        raise ValueError(
            f"invalid preshuffled Gluon W layout block_n={block_n}; "
            f"expected a positive multiple of {_GLUON_DOT_N_LANE}"
        )
    return block_n


def _align_block_n_to_preshuffled_layout(
    w: torch.Tensor,
    *,
    block_m: int,
    block_n: int,
    block_k: int,
    scale_load_mode: str,
    x_format: str,
    has_x_block_scale: bool,
    has_w_block_scale: bool,
    use_slice_mn: bool | None,
    use_slice_n: bool | None,
) -> tuple[int, bool, bool | None]:
    """Constrain the execution tile to the host-preshuffled W layout.

    The current preshuffled kernel supports the 128-wide packed layout. A
    256-wide execution tile is still legal by consuming two adjacent 128-wide
    packed half-tiles through USE_SLICE_N.
    """
    packed_block_n = _preshuffled_layout_block_n(w)
    if packed_block_n != 128:
        raise ValueError(
            f"preshuffled Gluon W layout block_n={packed_block_n} is not "
            "supported by the current preshuffled W load layout"
        )

    # USE_SLICE_MN is not wired for the preshuffled W descriptor.
    use_slice_mn = False

    if block_n == packed_block_n:
        return block_n, use_slice_mn, use_slice_n

    auto_slice_n = (
        block_n >= 256
        and block_m <= 64
        and ((block_n * block_k) // 2) >= _TCP_INFLIGHT_CAP_BYTES
    )
    wants_slice_n = use_slice_n is True or (use_slice_n is None and auto_slice_n)
    can_use_slice_n = wants_slice_n and _can_use_slice_n(
        block_m,
        block_n,
        scale_load_mode=scale_load_mode,
        x_format=x_format,
        has_x_block_scale=has_x_block_scale,
        has_w_block_scale=has_w_block_scale,
    )

    if block_n == 2 * packed_block_n and can_use_slice_n:
        return block_n, use_slice_mn, use_slice_n

    return packed_block_n, use_slice_mn, False


def _resolve_prefill_slice_modes(
    *,
    use_slice_mn: bool | None,
    use_slice_n: bool | None,
    block_m: int,
    block_n: int,
    block_k: int,
    num_buffers: int,
    scale_load_mode: str,
    x_format: str,
    has_x_block_scale: bool,
    has_w_block_scale: bool,
) -> tuple[bool, bool]:
    if use_slice_mn is True:
        use_slice_mn_resolved = _resolve_use_slice_mn(
            True,
            block_m,
            block_n,
            num_buffers=num_buffers,
            scale_load_mode=scale_load_mode,
            x_format=x_format,
            has_x_block_scale=has_x_block_scale,
            has_w_block_scale=has_w_block_scale,
            bk=block_k,
        )
        if use_slice_mn_resolved:
            return True, False

    use_slice_n_resolved = _resolve_use_slice_n(
        use_slice_n,
        block_m,
        block_n,
        scale_load_mode=scale_load_mode,
        x_format=x_format,
        has_x_block_scale=has_x_block_scale,
        has_w_block_scale=has_w_block_scale,
        bk=block_k,
    )
    use_slice_mn_resolved = _resolve_use_slice_mn(
        use_slice_mn,
        block_m,
        block_n,
        num_buffers=num_buffers,
        scale_load_mode=scale_load_mode,
        x_format=x_format,
        has_x_block_scale=has_x_block_scale,
        has_w_block_scale=has_w_block_scale,
        use_slice_n=use_slice_n_resolved,
        bk=block_k,
    )
    return use_slice_mn_resolved, use_slice_n_resolved


def _is_single_k_tile(k: int, block_k: int) -> bool:
    """Whether the K reduction fits in a single BLOCK_K tile (K_ITERS == 1).

    The SliceN and pipelined schedules are double-buffered and require at least
    two K tiles; a single tile has no dedicated SliceN path, so such shapes must
    run on the full-N decode schedule instead.
    """
    return (k + block_k - 1) // block_k == 1
