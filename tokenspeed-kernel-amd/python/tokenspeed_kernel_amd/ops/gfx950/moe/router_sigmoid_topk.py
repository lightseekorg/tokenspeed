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

"""Fused BF16 router GEMV and sigmoid-bias top-k for gfx950 decode.

One launch replaces the router GEMM (two hipBLASLt kernels for decode-sized
batches) and the top-k kernel of DeepSeek-V3-style ``noaux_tc`` routing with
one expert group. Programs enumerate ``(16-token tile, K split, expert
tile)``; each multiplies its BF16 weight slice with the tile's activations
on MFMA and writes an FP32 partial. The last program to finish a token tile
(an arrival counter, as in the gfx950 split-K GEMMs) sums the partials in
split order, rounds the logits to BF16 as the separate GEMM does, and
selects the tile's experts.

Numerics follow the torch reference on BF16 logits: ``sigmoid`` rounded to
BF16, selection by ``score + correction_bias`` in FP32 with ties to the
lower expert id, and the selected BF16 scores normalized and scaled in BF16
(the semantics of ``_sigmoid_bias_topk_route_gluon_kernel``).
"""

from __future__ import annotations

import functools

import torch
from tokenspeed_kernel_amd._extern import extern_compile_options, wait_vmem
from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.mxfp4_gemm import (
    A4W4PreparedRouting,
    _group_routes_one_program,
    _quantize_rows_program,
)

cdna4 = gl.amd.cdna4

__all__ = [
    "ROUTER_TOPK_MAX_EXPERTS",
    "ROUTER_TOPK_MAX_TOKENS",
    "gluon_router_sigmoid_bias_topk_num_counters_gfx950",
    "launch_gluon_router_sigmoid_bias_topk_gfx950",
]

# Rows of one MFMA tile; a token tile uses its first ``num_warps`` rows.
_MFMA_M = gl.constexpr(16)
# Tile of a prepared launch's quantization programs (as the A4W4 prep's).
_QUANT_BLOCK_M = gl.constexpr(16)
_QUANT_BLOCK_K = gl.constexpr(512)


@gluon.jit
def _max_unique_key_rows(keys):
    """Per-row max of ``[rows, lanes]`` 64-bit keys with distinct low words.

    Two 32-bit maxima (the high words, then the low words of the lanes that
    hold the highest) pick the same key as a 64-bit max with cheaper steps.
    """
    high = (keys >> 32).to(gl.uint32)
    best_high = gl.max(high, axis=1, keep_dims=True)
    low = gl.where(high == best_high, keys.to(gl.uint32), 0)
    best_low = gl.max(low, axis=1, keep_dims=True)
    return (best_high.to(gl.uint64) << 32) | best_low.to(gl.uint64)


@gluon.constexpr_function
def _lane_vector(experts):
    """Consecutive experts a routing lane owns per group: the largest power of
    two dividing ``ceil(E / 64)``, so the groups cover ``E`` without padding."""
    per_lane = triton.cdiv(experts, 64)
    return per_lane & -per_lane


@gluon.jit
def _route_tile_topk(
    tile_ptr,
    m_tile,
    bias_ptr,
    topk_ids_ptr,
    topk_weights_ptr,
    M,
    E: gl.constexpr,
    TOP_K: gl.constexpr,
    TKP: gl.constexpr,
    SPLIT: gl.constexpr,
    NORMALIZE: gl.constexpr,
    SCALE: gl.constexpr,
):
    """Reduce a token tile's FP32 partials and select ``TOP_K`` experts per row.

    A tournament over per-lane candidates: each lane of a row's wave owns
    ``ceil(E / 64)`` experts, ``V`` consecutive ones (one vector load per
    split) in each of ``G`` groups of ``64 * V`` (``V`` a power of two, so
    any ``E`` fills the lanes evenly). A selection round is the lane's max
    over its keys (with one group, the head of the keys sorted once) and one
    cross-lane max of one key per lane; the winning key then drops out. A
    key packs the order-preserving bits of ``score + bias`` (high word) over
    the inverted expert id and the BF16 score (low word): the max picks the
    largest choice, ties go to the lower id, and the winner carries its
    score.
    """
    NUM_WARPS: gl.constexpr = gl.num_warps()
    V: gl.constexpr = _lane_vector(E)
    G: gl.constexpr = (E + 64 * V - 1) // (64 * V)
    l3: gl.constexpr = gl.BlockedLayout(
        [1, 1, V], [1, 64, 1], [NUM_WARPS, 1, 1], [2, 1, 0]
    )
    lanes_l: gl.constexpr = gl.SliceLayout(2, l3)
    row = gl.arange(0, NUM_WARPS, layout=gl.SliceLayout(1, lanes_l))
    lane = gl.arange(0, 64, layout=gl.SliceLayout(0, lanes_l))
    v = gl.arange(0, V, layout=gl.SliceLayout(0, gl.SliceLayout(1, l3)))
    row_live = (m_tile * NUM_WARPS + row < M)[:, None, None]
    keys = ()
    for g in gl.static_range(G):
        expert = (g * 64 + lane[None, :, None]) * V + v[None, None, :]
        live = row_live & (expert < E)
        offsets = row[:, None, None] * E + expert
        # Sum in split order, not arrival order; ".cv" skips stale caches.
        logits = cdna4.buffer_load(tile_ptr, offsets, mask=live, other=0.0, cache=".cv")
        for s in gl.static_range(1, SPLIT):
            logits += cdna4.buffer_load(
                tile_ptr + s * (NUM_WARPS * E),
                offsets,
                mask=live,
                other=0.0,
                cache=".cv",
            )
        # The separate GEMM returns BF16 logits; sigmoid scores round to BF16
        # too.
        logits = logits.to(gl.bfloat16).to(gl.float32)
        scores = gl.fdiv(1.0, 1.0 + gl.exp(-logits)).to(gl.bfloat16)
        bias = gl.load(bias_ptr + expert, mask=expert < E, other=0.0).to(gl.float32)
        choice_bits = (scores.to(gl.float32) + bias).to(gl.uint32, bitcast=True)
        choice_bits ^= gl.where(
            (choice_bits & 0x80000000) != 0, 0xFFFFFFFF, 0x80000000
        ).to(gl.uint32)
        low = ((E - 1 - expert).to(gl.uint32) << 16) | scores.to(
            gl.uint16, bitcast=True
        ).to(gl.uint32)
        key = (choice_bits.to(gl.uint64) << 32) | low.to(gl.uint64)
        keys += (gl.where(live, key, 0),)

    tcol = gl.arange(0, TKP, layout=gl.SliceLayout(0, lanes_l))[None, :]
    selected = gl.zeros([NUM_WARPS, TKP], gl.uint64, lanes_l)
    if G == 1:
        # One group: sort the lane's keys once into heads, so a round only
        # shifts the winning lane's heads (cheaper than a max over the keys).
        heads = ()
        remaining = keys[0]
        for h in gl.static_range(V):
            head = gl.max(remaining, axis=2)
            heads += (head,)
            if h + 1 < V:
                remaining = gl.where(remaining == head[:, :, None], 0, remaining)
        for r in gl.static_range(TOP_K):
            best = _max_unique_key_rows(heads[0])
            selected = gl.where(tcol == r, best, selected)
            won = heads[0] == best
            shifted = ()
            for h in gl.static_range(V - 1):
                shifted += (gl.where(won, heads[h + 1], heads[h]),)
            shifted += (gl.where(won, 0, heads[V - 1]),)
            heads = shifted
    else:
        for r in gl.static_range(TOP_K):
            lane_best = gl.max(keys[0], axis=2)
            for g in gl.static_range(1, G):
                lane_best = gl.maximum(lane_best, gl.max(keys[g], axis=2))
            best = _max_unique_key_rows(lane_best)
            selected = gl.where(tcol == r, best, selected)
            if r + 1 < TOP_K:
                # Keys are unique, so only the winner's own key drops out.
                remaining = ()
                for g in gl.static_range(G):
                    remaining += (gl.where(keys[g] == best[:, :, None], 0, keys[g]),)
                keys = remaining

    topk_l: gl.constexpr = gl.BlockedLayout([1, 1], [1, 64], [NUM_WARPS, 1], [1, 0])
    selected = gl.convert_layout(selected, topk_l)
    row = gl.arange(0, NUM_WARPS, layout=gl.SliceLayout(1, topk_l))[:, None]
    tcol = gl.arange(0, TKP, layout=gl.SliceLayout(0, topk_l))[None, :]
    out_rows = m_tile * NUM_WARPS + row
    ids = (E - 1 - ((selected >> 16) & 0xFFFF)).to(gl.int32)
    weights = (
        (selected & 0xFFFF).to(gl.uint16).to(gl.bfloat16, bitcast=True).to(gl.float32)
    )
    weights = gl.where(tcol < TOP_K, weights, 0.0)
    if NORMALIZE:
        # BF16 like the reference on BF16 logits: the sum, the division and
        # the scaling each round to BF16.
        denom = gl.sum(weights, axis=1, keep_dims=True).to(gl.bfloat16)
        weights = gl.div_rn(weights, denom.to(gl.float32)).to(gl.bfloat16)
        weights = (weights.to(gl.float32) * SCALE).to(gl.bfloat16).to(gl.float32)
    else:
        weights = (weights * SCALE).to(gl.bfloat16).to(gl.float32)

    out_mask = (out_rows < M) & (tcol < TOP_K)
    out_offsets = out_rows * TOP_K + tcol
    # Written through: a prepared launch's grouping program may run on another
    # XCD and read the ids back in this launch.
    cdna4.buffer_store(ids, topk_ids_ptr, out_offsets, mask=out_mask, cache=".wt")
    gl.store(topk_weights_ptr + out_offsets, weights, mask=out_mask)


def _launch_metadata(grid, kernel, args):
    m = args["M"]
    h = args["H"]
    e = args["E"]
    return {
        "name": kernel.name,
        "flops": 2 * m * h * e,
        "bytes": e * h * 2 + m * h * 2 + m * args["TOP_K"] * 8,
    }


@gluon.jit(launch_metadata=_launch_metadata, do_not_specialize=("M",))
def gluon_router_sigmoid_bias_topk_gfx950(
    x_ptr,
    w_ptr,
    bias_ptr,
    partial_ptr,
    counter_ptr,
    topk_ids_ptr,
    topk_weights_ptr,
    xq_ptr,
    xs_ptr,
    sorted_ids_ptr,
    panel_experts_ptr,
    num_valid_ids_ptr,
    groups_ptr,
    num_groups_ptr,
    M,
    stride_xm,
    H: gl.constexpr,
    E: gl.constexpr,
    TOP_K: gl.constexpr,
    TKP: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NORMALIZE: gl.constexpr,
    SCALE: gl.constexpr,
    PREPARE: gl.constexpr,
    PANEL: gl.constexpr,
    ROUTE_BLOCK: gl.constexpr,
    EXPERT_PAD: gl.constexpr,
    BLOCK_VIEW: gl.constexpr,
):
    """Router logits ``x @ w.T`` and sigmoid-bias top-k in one launch.

    Program ``(token tile, split, expert tile)`` computes the FP32 partial
    logits of a token tile (``num_warps`` tokens) over ``16 * num_warps``
    experts (the last tile may run past ``E``) and ``BLOCK_K`` hidden
    values; the token tile's last program reduces and routes it.
    With ``PREPARE`` the launch also does the A4W4 experts' prep: trailing
    programs quantize the tokens to MXFP4 (as the prep launch does), and
    the last token tile to finish groups every route by expert into
    ``PANEL``-row panels (``_group_routes_one_program``, with its block-sort
    view when ``BLOCK_VIEW``). ``counter_ptr[0]`` counts finished token tiles,
    ``counter_ptr[1 + tile]`` a tile's finished programs.
    """
    NUM_WARPS: gl.constexpr = gl.num_warps()
    E_TILE: gl.constexpr = 16 * NUM_WARPS
    gl.static_assert(H % BLOCK_K == 0)
    E_TILES: gl.constexpr = (E + E_TILE - 1) // E_TILE
    SPLIT: gl.constexpr = H // BLOCK_K
    TILE_PROGRAMS: gl.constexpr = E_TILES * SPLIT

    pid = gl.program_id(0)
    m_tiles = gl.cdiv(M, NUM_WARPS)
    if PREPARE:
        # Quantization programs follow every router program, so nothing in
        # this launch waits behind them.
        if pid >= m_tiles * TILE_PROGRAMS:
            _quantize_rows_program(
                x_ptr,
                xq_ptr,
                xs_ptr,
                pid - m_tiles * TILE_PROGRAMS,
                M,
                stride_xm,
                H,
                _QUANT_BLOCK_M,
                _QUANT_BLOCK_K,
            )
            return
    m_tile = pid // TILE_PROGRAMS
    split = pid % TILE_PROGRAMS // E_TILES
    e_tile = pid % E_TILES

    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[1, NUM_WARPS],
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=8)
    dot_b: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=8)
    k0 = split * BLOCK_K
    bk = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(1, dot_b))[:, None]
    bn = (
        e_tile * E_TILE + gl.arange(0, E_TILE, layout=gl.SliceLayout(0, dot_b))[None, :]
    )
    # The weight has E * H < 2**31 elements (checked on the host).
    if E % E_TILE == 0:
        b = cdna4.buffer_load(w_ptr, bn * H + (k0 + bk))
    else:
        # The last expert tile runs past E: its missing experts read 0 and
        # their partials are not stored.
        b = cdna4.buffer_load(
            w_ptr, bn * H + (k0 + bk), mask=(bk >= 0) & (bn < E), other=0.0
        )
    # A token tile holds one token per wave; its MFMA rows past them are 0.
    ar = gl.arange(0, _MFMA_M, layout=gl.SliceLayout(1, dot_a))[:, None]
    am = m_tile * NUM_WARPS + ar
    ak = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(0, dot_a))[None, :]
    a = gl.load(
        x_ptr + am.to(gl.int64) * stride_xm + (k0 + ak),
        mask=(ar < NUM_WARPS) & (am < M),
        other=0.0,
    )
    acc = cdna4.mfma(a, b, gl.zeros([_MFMA_M, E_TILE], gl.float32, mfma))

    # Partials [token tile, split, num_warps, E] in FP32, written through to
    # memory so the reducing program on another XCD sees them.
    cm = gl.arange(0, _MFMA_M, layout=gl.SliceLayout(1, mfma))[:, None]
    cn = e_tile * E_TILE + gl.arange(0, E_TILE, layout=gl.SliceLayout(0, mfma))[None, :]
    tile_ptr = partial_ptr + m_tile.to(gl.int64) * (SPLIT * NUM_WARPS * E)
    cdna4.buffer_store(
        acc,
        tile_ptr + split * (NUM_WARPS * E),
        cm * E + cn,
        mask=(cm < NUM_WARPS) & (cn < E),
        cache=".wt",
    )
    # Every wave's partial lands before the arrival (see the gfx950 MXFP4
    # linear's split-K publish).
    wait_vmem()
    gl.barrier()
    old = gl.atomic_add(counter_ptr + 1 + m_tile, 1, sem="relaxed", scope="gpu")
    if old == TILE_PROGRAMS - 1:
        _route_tile_topk(
            tile_ptr,
            m_tile,
            bias_ptr,
            topk_ids_ptr,
            topk_weights_ptr,
            M,
            E,
            TOP_K,
            TKP,
            SPLIT,
            NORMALIZE,
            SCALE,
        )
        gl.store(counter_ptr + 1 + m_tile, 0)
        if PREPARE:
            # Every wave's ids land before the tile counts as routed.
            wait_vmem()
            gl.barrier()
            routed = gl.atomic_add(counter_ptr, 1, sem="relaxed", scope="gpu")
            if routed == m_tiles - 1:
                _group_routes_one_program(
                    topk_ids_ptr,
                    sorted_ids_ptr,
                    panel_experts_ptr,
                    num_valid_ids_ptr,
                    groups_ptr,
                    num_groups_ptr,
                    M,
                    E,
                    TOP_K,
                    PANEL,
                    ROUTE_BLOCK // (64 * NUM_WARPS),
                    EXPERT_PAD,
                    BLOCK_VIEW,
                )
                gl.store(counter_ptr, 0)


def gluon_router_sigmoid_bias_topk_num_counters_gfx950(num_tokens: int) -> int:
    """Arrival counters a launch over ``num_tokens`` tokens needs (enough for
    the smallest token tiles of any launch shape)."""
    return 1 + triton.cdiv(num_tokens, _SMALL_TILE_WARPS)


# Tokens this launch routes at most: beyond them the token tiles re-read
# the router weight too often and the GEMM plus top-k kernels win.
ROUTER_TOPK_MAX_TOKENS = 32
# Experts this launch routes at most: a routing lane scans its ceil(E / 64)
# keys every round, and the token tile's last program reads every split's
# partial logits. Measured on MI355X (H 4096): past 512 experts the router
# GEMM plus top-k kernels win at 32 tokens (1024 experts: 13.4 vs 34.7 us),
# the routing spills registers from 2048, and from 4096 the separate kernels
# win at one token too (74.8 vs 106.9 us).
ROUTER_TOPK_MAX_EXPERTS = 512


# Waves (tokens) of the small-batch launch shape's programs.
_SMALL_TILE_WARPS = 4


@functools.cache
def _num_cus(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _launch_shape(
    num_tokens: int, hidden: int, experts: int, num_cus: int
) -> tuple[int, int]:
    """``(block_k, num_warps)`` of a launch.

    A token tile holds one token per wave. Four-wave programs over 512-wide K
    splits read the weight the fewest times per token while all their
    programs run at once on the CUs; past that, eight-wave programs over
    256-wide splits halve the token tiles (measured on MI355X with the
    GLM-5.3 and GLM-5.3-Flash routers: the switch is worth 0.6-1.0 us at
    17-24 tokens either way).
    """
    programs = (
        triton.cdiv(num_tokens, _SMALL_TILE_WARPS)
        * (hidden // 512)
        * triton.cdiv(experts, 16 * _SMALL_TILE_WARPS)
    )
    if programs <= num_cus:
        return 512, _SMALL_TILE_WARPS
    return 256, 8


def launch_gluon_router_sigmoid_bias_topk_gfx950(
    x: torch.Tensor,
    weight: torch.Tensor,
    correction_bias: torch.Tensor,
    top_k: int,
    *,
    routed_scaling_factor: float,
    normalize_topk_weights: bool,
    counters: torch.Tensor,
    prepared: A4W4PreparedRouting | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Route BF16 tokens with a BF16 router and noaux_tc sigmoid-bias top-k.

    Args:
        x: BF16 tokens ``[M, H]`` with unit inner stride.
        weight: BF16 router weight ``[E, H]``, contiguous.
        correction_bias: Selection-only bias ``[E]`` (any float dtype).
        top_k: Experts per token.
        routed_scaling_factor: Scale applied to the selected weights.
        normalize_topk_weights: Whether the selected weights sum to one
            before scaling.
        counters: Zeroed int32 arrival counters, at least
            ``gluon_router_sigmoid_bias_topk_num_counters_gfx950(M)``; the
            launch leaves them zeroed.
        prepared: The A4W4 experts' routing buffers for these tokens, which
            this launch then fills (MXFP4 tokens and the expert grouping, see
            ``prepare_gluon_mxfp4_a4w4_moe_routing_gfx950``) so the experts
            skip their prep launch; or None.

    Returns:
        ``(topk_weights [M, top_k] float32, topk_ids [M, top_k] int32)``.
    """
    num_tokens, hidden = x.shape
    experts = weight.shape[0]
    if num_tokens > ROUTER_TOPK_MAX_TOKENS:
        raise ValueError(
            f"gfx950 router top-k serves at most {ROUTER_TOPK_MAX_TOKENS} tokens"
        )
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise ValueError("gfx950 router top-k requires BF16 tokens and weight")
    if weight.shape[1] != hidden or x.stride(1) != 1 or not weight.is_contiguous():
        raise ValueError("router top-k requires row-major x and a contiguous weight")
    if correction_bias.shape != (experts,) or not correction_bias.is_contiguous():
        raise ValueError("correction_bias must be a contiguous [E] tensor")
    if experts > ROUTER_TOPK_MAX_EXPERTS:
        raise ValueError(
            f"gfx950 router top-k serves at most {ROUTER_TOPK_MAX_EXPERTS} "
            f"experts, got {experts}"
        )
    if experts * hidden >= 1 << 31:
        raise ValueError("router weight exceeds 32-bit buffer offsets")
    if not 0 < top_k <= experts:
        raise ValueError(f"top_k must be in [1, {experts}], got {top_k}")
    if hidden % 512:
        raise ValueError(f"hidden size {hidden} is not a multiple of 512")
    block_k, num_warps = _launch_shape(
        num_tokens, hidden, experts, _num_cus(x.device.index)
    )
    device = x.device
    topk_ids = torch.empty((num_tokens, top_k), dtype=torch.int32, device=device)
    topk_weights = torch.empty((num_tokens, top_k), dtype=torch.float32, device=device)
    if num_tokens == 0:
        return topk_weights, topk_ids
    m_tiles = triton.cdiv(num_tokens, num_warps)
    if (
        counters.dtype != torch.int32
        or counters.device != device
        or counters.numel() < 1 + m_tiles
    ):
        raise ValueError(f"router top-k needs {1 + m_tiles} zeroed int32 counters")
    quant_programs = 0
    route_block = 64 * num_warps
    if prepared is not None:
        if (
            prepared.num_tokens,
            prepared.top_k,
            prepared.num_experts,
            prepared.hidden,
        ) != (num_tokens, top_k, experts, hidden):
            raise ValueError("the prepared A4W4 routing is for another route set")
        quant_programs = triton.cdiv(num_tokens, _QUANT_BLOCK_M.value) * (
            hidden // _QUANT_BLOCK_K.value
        )
        # The grouping program's route chunks fill its waves.
        route_block = max(prepared.route_block, route_block)
    split = hidden // block_k
    partials = torch.empty(
        (m_tiles, split, num_warps, experts), dtype=torch.float32, device=device
    )
    e_tiles = triton.cdiv(experts, 16 * num_warps)
    # Without prepared routing the prep arguments are unused placeholders.
    gluon_router_sigmoid_bias_topk_gfx950[
        (m_tiles * split * e_tiles + quant_programs,)
    ](
        x,
        weight,
        correction_bias,
        partials,
        counters,
        topk_ids,
        topk_weights,
        prepared.xq if prepared is not None else topk_ids,
        prepared.xs if prepared is not None else topk_ids,
        prepared.sorted_ids if prepared is not None else topk_ids,
        prepared.panel_experts if prepared is not None else topk_ids,
        prepared.num_valid_ids if prepared is not None else topk_ids,
        prepared.groups if prepared is not None else topk_ids,
        prepared.num_groups if prepared is not None else topk_ids,
        num_tokens,
        x.stride(0),
        H=hidden,
        E=experts,
        TOP_K=top_k,
        TKP=triton.next_power_of_2(top_k),
        BLOCK_K=block_k,
        NORMALIZE=normalize_topk_weights,
        SCALE=float(routed_scaling_factor),
        PREPARE=prepared is not None,
        PANEL=prepared.panel if prepared is not None else 16,
        ROUTE_BLOCK=route_block,
        EXPERT_PAD=max(64, triton.next_power_of_2(experts)),
        BLOCK_VIEW=prepared.block_view if prepared is not None else False,
        num_warps=num_warps,
        **extern_compile_options(),
    )
    return topk_weights, topk_ids
