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

"""Kimi K3 sigmoid-bias top-16 of 896 experts on gfx1250.

Selects the same routes as the packed Triton kernel
(``tokenspeed_kernel.ops.moe._triton.kimi3_sigmoid_topk``) bit for bit: ids,
FP32 weights and their descending order. Instead of a bitonic top-k over all
1024 padded keys, the 16th largest of 32 group maxima bounds the selection;
the keys that reach it (16 to 64 of them, as a rule) gather in LDS and take
their order from a rank count.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp16.mm import _wmma_tdm_dense_tile

cdna5 = gl.amd.cdna5

__all__ = [
    "kimi3_sigmoid_bias_topk_carries_shared_down_gfx1250",
    "kimi3_sigmoid_bias_topk_gfx1250",
    "kimi3_sigmoid_bias_topk_shared_down_gfx1250",
]

_NUM_EXPERTS = 896
_TOPK = 16
_NUM_WARPS = 4


@gluon.jit
def _kimi3_sigmoid_bias_topk_row(
    row,
    logits,
    correction_bias,
    topk_ids,
    topk_weights,
    logical_to_physical,
    ROUTED_SCALING_FACTOR: gl.constexpr,
    NORMALIZE_TOPK_WEIGHTS: gl.constexpr,
    HAS_DISPATCH_MAP: gl.constexpr,
    PREFILL_ROUNDING: gl.constexpr = False,
):
    """Route one row: the top 16 of 896 ``sigmoid(logit) + bias`` scores,
    lower expert ids first among equal scores, with the unbiased sigmoid
    weights. NaN scores rank as -inf, as in the packed Triton kernel.
    PREFILL_ROUNDING rounds the sigmoids and normalized weights as the
    one-row prefill route (``gluon_sigmoid_bias_topk_gfx1250``) does.

    Each key packs the ordered FP32 score above the inverse expert id, so
    keys are distinct. Each of 32 groups of 32 consecutive keys holds at
    least one key at or above the 16th largest group maximum, so at least 16
    keys reach it, all in the 16 groups above it. Up to CANDIDATES of them
    gather in LDS and count their ranks; more fall back to extracting the
    maximum 16 times.
    """
    PADDED: gl.constexpr = 1024
    GROUPS: gl.constexpr = 32
    GROUP: gl.constexpr = PADDED // GROUPS
    CANDIDATES: gl.constexpr = 64
    WARPS: gl.constexpr = gl.num_warps()
    PER_THREAD: gl.constexpr = PADDED // (32 * WARPS)
    logits += row * 896
    topk_ids += row * 16
    topk_weights += row * 16

    # A thread holds PER_THREAD consecutive experts of one group.
    keys_layout: gl.constexpr = gl.BlockedLayout(
        [1, PER_THREAD], [PER_THREAD, 32 // PER_THREAD], [WARPS, 1], [1, 0]
    )
    expert = (
        gl.arange(0, GROUPS, gl.SliceLayout(1, keys_layout))[:, None] * GROUP
        + gl.arange(0, GROUP, gl.SliceLayout(0, keys_layout))[None, :]
    )
    valid = expert < 896
    all_logits = cdna5.buffer_load(logits, expert, mask=valid, other=-float("inf")).to(
        gl.float32
    )
    if PREFILL_ROUNDING:
        scores = gl.fdiv(1.0, 1.0 + gl.exp(-all_logits))
    else:
        scores = 1 / (1 + gl.exp(-all_logits))
    bias = cdna5.buffer_load(correction_bias, expert, mask=valid, other=0.0).to(
        gl.float32
    )
    choice = scores + bias
    choice = gl.where(valid & (choice == choice), choice, -float("inf"))
    bits = choice.to(gl.uint32, bitcast=True)
    sign = gl.full([GROUPS, GROUP], 0x80000000, gl.uint32, keys_layout)
    every_bit = gl.full([GROUPS, GROUP], 0xFFFFFFFF, gl.uint32, keys_layout)
    ordered = bits ^ gl.where((bits & sign) != 0, every_bit, sign)
    packed = (ordered.to(gl.uint64) << 32) | (PADDED - expert).to(gl.uint64)

    flat: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    vector: gl.constexpr = gl.BlockedLayout([1], [32], [WARPS], [0])
    maxima = gl.allocate_shared_memory(gl.uint64, [GROUPS], flat)
    candidates = gl.allocate_shared_memory(gl.uint64, [2 * CANDIDATES], flat)
    count = gl.allocate_shared_memory(gl.int32, [32], flat)
    top = gl.allocate_shared_memory(gl.uint64, [2 * 16], flat)
    sigmoids = gl.allocate_shared_memory(gl.float32, [PADDED], flat)
    maxima.store(gl.max(packed, axis=1))
    candidates.store(gl.zeros([2 * CANDIDATES], gl.uint64, vector))
    count.store(gl.zeros([32], gl.int32, vector))
    sigmoids.reshape([GROUPS, GROUP]).store(scores)
    gl.barrier()

    rank_layout: gl.constexpr = gl.BlockedLayout([8, 4], [4, 8], [WARPS, 1], [1, 0])
    own = maxima.load(gl.SliceLayout(1, rank_layout))
    every = maxima.load(gl.SliceLayout(0, rank_layout))
    rank = gl.sum((every[None, :] > own[:, None]).to(gl.int32), axis=1)
    threshold = gl.max(gl.where(rank == 15, own, gl.zeros_like(own)), axis=0)

    # One LDS atomic a thread reserves its keys' slots.
    lane_keys = gl.reshape(packed, [32 * WARPS, PER_THREAD])
    lane_flags = (lane_keys >= threshold).to(gl.int32)
    lane_count = gl.sum(lane_flags, axis=1)
    base = count.atomic_scatter_add(
        lane_count, gl.zeros_like(lane_count), 0, mask=lane_count > 0
    )
    slots = base[:, None] + gl.cumsum(lane_flags, axis=1) - lane_flags
    slots = gl.where(
        (lane_flags > 0) & (slots < CANDIDATES), slots, gl.full_like(slots, CANDIDATES)
    )
    flat_keys = gl.reshape(lane_keys, [PADDED])
    candidates.scatter(flat_keys, gl.reshape(slots, [PADDED]), 0)
    gl.barrier()
    reached = gl.max(count.slice(0, 1).load(vector), axis=0)
    if reached <= CANDIDATES:
        # Unfilled slots hold key 0, below every key, so they rank past 16.
        order_layout: gl.constexpr = gl.BlockedLayout(
            [1, CANDIDATES // 4], [8, 4], [WARPS, 1], [1, 0]
        )
        mine = candidates.slice(0, CANDIDATES).load(gl.SliceLayout(1, order_layout))
        others = candidates.slice(0, CANDIDATES).load(gl.SliceLayout(0, order_layout))
        place = gl.sum((others[None, :] > mine[:, None]).to(gl.int32), axis=1)
        top.scatter(mine, gl.where(place < 16, place, gl.full_like(place, 16)), 0)
    else:
        rest = flat_keys
        for position in gl.static_range(16):
            largest = gl.max(rest, axis=0)
            top.slice(position, 1).store(gl.zeros([1], gl.uint64, vector) + largest)
            rest = gl.where(rest == largest, gl.zeros_like(rest), rest)
    gl.barrier()
    selected = top.slice(0, 16).load(vector)

    # The packed kernel's epilogue, in its [16] layout: one weight a lane.
    selected_ids = PADDED - (selected & 0xFFFFFFFF).to(gl.int32)
    selected_weights = sigmoids.gather(selected_ids, 0)
    if NORMALIZE_TOPK_WEIGHTS and PREFILL_ROUNDING:
        denominator = gl.sum(selected_weights, axis=0)
        denominator = gl.where(denominator != 0.0, denominator, 1.0)
        selected_weights = selected_weights * (ROUTED_SCALING_FACTOR / denominator)
    else:
        if NORMALIZE_TOPK_WEIGHTS:
            denominator = gl.sum(selected_weights, axis=0)
            denominator = gl.where(denominator != 0.0, denominator, 1.0)
            selected_weights = selected_weights / denominator
        selected_weights = selected_weights * ROUTED_SCALING_FACTOR
    if HAS_DISPATCH_MAP:
        selected_ids = cdna5.buffer_load(logical_to_physical, selected_ids).to(gl.int32)
    offset = gl.arange(0, 16, vector)
    cdna5.buffer_store(selected_ids, topk_ids, offset)
    cdna5.buffer_store(
        selected_weights.to(topk_weights.dtype.element_ty), topk_weights, offset
    )


@gluon.jit
def _kimi3_sigmoid_bias_topk_gfx1250_kernel(
    logits,
    correction_bias,
    topk_ids,
    topk_weights,
    logical_to_physical,
    ROUTED_SCALING_FACTOR: gl.constexpr,
    NORMALIZE_TOPK_WEIGHTS: gl.constexpr,
    HAS_DISPATCH_MAP: gl.constexpr,
    PREFILL_ROUNDING: gl.constexpr = False,
):
    """One program per row (``_kimi3_sigmoid_bias_topk_row``)."""
    _kimi3_sigmoid_bias_topk_row(
        gl.program_id(0),
        logits,
        correction_bias,
        topk_ids,
        topk_weights,
        logical_to_physical,
        ROUTED_SCALING_FACTOR,
        NORMALIZE_TOPK_WEIGHTS,
        HAS_DISPATCH_MAP,
        PREFILL_ROUNDING,
    )


def kimi3_sigmoid_bias_topk_gfx1250(
    router_logits: torch.Tensor,
    correction_bias: torch.Tensor,
    *,
    routed_scaling_factor: float,
    normalize_topk_weights: bool,
    logical_to_physical_map: torch.Tensor | None = None,
    weights_dtype: torch.dtype = torch.float32,
    out: tuple[torch.Tensor, torch.Tensor] | None = None,
    prefill_rounding: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Route Kimi K3 tokens to their top 16 of 896 experts, one row per CTA.

    Same contract and bits as ``kimi3_sigmoid_bias_topk``; with
    ``prefill_rounding``, the bits of ``gluon_sigmoid_bias_topk_gfx1250``
    instead (same ids and order for finite logits).

    Args:
        router_logits: Contiguous FP32 logits shaped ``[tokens, 896]``.
        correction_bias: Contiguous FP32 selection bias shaped ``[896]``.
        routed_scaling_factor: Scale applied to selected route weights.
        normalize_topk_weights: Normalize selected sigmoid scores when true.
        logical_to_physical_map: Optional contiguous integer map shaped
            ``[896]``; selected logical expert ids are translated to physical
            ids inside the kernel.
        weights_dtype: Output dtype of the route weights (selection and
            normalization run in FP32; the store casts).
        out: Optional contiguous weight and expert-ID output buffers.

    Returns:
        ``(topk_weights, topk_ids)`` shaped ``[tokens, 16]``.
    """
    if (
        router_logits.dim() != 2
        or router_logits.shape[1] != _NUM_EXPERTS
        or not 0 < router_logits.shape[0] <= (2**31 - 1) // _NUM_EXPERTS
        or router_logits.dtype != torch.float32
        or not router_logits.is_cuda
        or not router_logits.is_contiguous()
    ):
        raise ValueError(
            "Kimi K3 top-k requires contiguous GPU FP32 logits [tokens, 896]"
        )
    tokens = router_logits.shape[0]
    if (
        correction_bias.shape != (_NUM_EXPERTS,)
        or correction_bias.dtype != torch.float32
        or correction_bias.device != router_logits.device
        or not correction_bias.is_contiguous()
    ):
        raise ValueError("Kimi K3 top-k requires contiguous colocated FP32 bias [896]")
    if logical_to_physical_map is not None and (
        logical_to_physical_map.shape != (_NUM_EXPERTS,)
        or logical_to_physical_map.dtype not in (torch.int32, torch.int64)
        or logical_to_physical_map.device != router_logits.device
        or not logical_to_physical_map.is_contiguous()
    ):
        raise ValueError(
            "Kimi K3 top-k dispatch map must be a contiguous colocated "
            "int32/int64 [896] tensor"
        )
    if out is None:
        topk_weights = torch.empty(
            (tokens, _TOPK), dtype=weights_dtype, device=router_logits.device
        )
        topk_ids = torch.empty(
            (tokens, _TOPK), dtype=torch.int32, device=router_logits.device
        )
    else:
        topk_weights, topk_ids = out
    _kimi3_sigmoid_bias_topk_gfx1250_kernel[(tokens,)](
        router_logits,
        correction_bias,
        topk_ids,
        topk_weights,
        logical_to_physical_map,
        ROUTED_SCALING_FACTOR=float(routed_scaling_factor),
        NORMALIZE_TOPK_WEIGHTS=normalize_topk_weights,
        HAS_DISPATCH_MAP=logical_to_physical_map is not None,
        PREFILL_ROUNDING=prefill_rounding,
        num_warps=_NUM_WARPS,
    )
    return topk_weights, topk_ids


#: Rows of the fused launch: from two, where the decode router is the regular
#: path's kernel, through the rows measured faster in one launch (MI455X, cold
#: weights, router then K3's 7168 x 768 shared down -> one launch: 8 rows
#: 4.5 -> 2.5 us, 32 rows 5.2 -> 3.1, 64 rows 5.6 -> 4.8, 128 rows 5.5 -> 4.6,
#: 288 rows 7.4 -> 6.8; routing programs ahead of the tiles measured the same).
_SHARED_DOWN_ROWS = (2, 288)


@gluon.jit(do_not_specialize=["tokens"])
def _kimi3_sigmoid_bias_topk_shared_down_gfx1250_kernel(
    logits,
    correction_bias,
    topk_ids,
    topk_weights,
    logical_to_physical,
    a_ptr,
    b_ptr,
    out_ptr,
    stride_am,
    stride_bn,
    stride_om,
    tokens,
    ROUTED_SCALING_FACTOR: gl.constexpr,
    NORMALIZE_TOPK_WEIGHTS: gl.constexpr,
    HAS_DISPATCH_MAP: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    WARP_BASES: gl.constexpr,
    NUM_XCDS: gl.constexpr,
    PARTITIONED: gl.constexpr,
    B_CACHE_MODIFIER: gl.constexpr,
    ROLLED_K: gl.constexpr,
    COLUMN_PROGRAMS: gl.constexpr,
    ROW_TILES: gl.constexpr,
):
    """Route the rows and project the shared experts' down in one launch.

    The two only read the latent input's outputs, so neither waits on the
    other. The first ``COLUMN_PROGRAMS * ROW_TILES`` programs are the dense
    kernel's grid of ``[tokens, K] x [N, K]``, program for program
    (``_wmma_tdm_dense_tile``), so its XCD order holds and every output keeps
    its bits; the programs after them route one row each
    (``_kimi3_sigmoid_bias_topk_row``).
    """
    DOWN_PROGRAMS: gl.constexpr = COLUMN_PROGRAMS * ROW_TILES
    program = gl.program_id(0)
    if program < DOWN_PROGRAMS:
        _wmma_tdm_dense_tile(
            program % COLUMN_PROGRAMS,
            program - program,
            program // COLUMN_PROGRAMS,
            COLUMN_PROGRAMS,
            ROW_TILES,
            a_ptr,
            b_ptr,
            out_ptr,
            stride_am,
            1,
            stride_bn,
            1,
            stride_om,
            1,
            out_ptr,
            stride_om,
            1,
            None,
            None,
            None,
            None,
            0,
            0,
            0,
            None,
            0,
            None,
            0,
            0,
            0,
            ACTUAL_M=tokens,
            N=N,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
            NUM_BUFFERS=NUM_BUFFERS,
            K=K,
            SPLIT_K=1,
            WARP_BASES=WARP_BASES,
            EVEN_N=N % BLOCK_N == 0,
            ADD3=False,
            GROUPS=1,
            GATE=False,
            NUM_XCDS=NUM_XCDS,
            PARTITIONED=PARTITIONED,
            SIGMOID_COLUMNS=False,
            B_CACHE_MODIFIER=B_CACHE_MODIFIER,
            ROLLED_K=ROLLED_K,
        )
    else:
        _kimi3_sigmoid_bias_topk_row(
            program - DOWN_PROGRAMS,
            logits,
            correction_bias,
            topk_ids,
            topk_weights,
            logical_to_physical,
            ROUTED_SCALING_FACTOR,
            NORMALIZE_TOPK_WEIGHTS,
            HAS_DISPATCH_MAP,
            False,
        )


#: ``(rows, K, N)`` -> the dense decode kernel's grid and compile-time tile
#: arguments for that projection, or None when the router's launch cannot
#: carry it. They depend on the shape alone.
_shared_down_plans: dict = {}


def _shared_down_plan(hidden_states, weight, out):
    """The dense decode kernel's grid and tile arguments for this projection,
    or None when it splits K or its tiles are not the router's four warps."""
    from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp16 import mm

    key = (hidden_states.shape[0], hidden_states.shape[1], weight.shape[0])
    if key not in _shared_down_plans:
        captured = []
        try:
            mm.gluon_wmma_tdm_dense_gfx1250(
                hidden_states,
                weight,
                out=out,
                split_k=None,
                tile_launch=lambda *launch: captured.append(launch),
            )
        except ValueError:
            pass
        plan = None
        if captured and captured[0][2]["num_warps"] == _NUM_WARPS:
            grid, _, kwargs = captured[0]
            plan = (grid, kwargs)
        _shared_down_plans[key] = plan
    return _shared_down_plans[key]


def kimi3_sigmoid_bias_topk_carries_shared_down_gfx1250(
    router_logits: torch.Tensor,
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor | None,
) -> bool:
    """Whether ``kimi3_sigmoid_bias_topk_shared_down_gfx1250`` takes this
    projection beside these logits: 2-288 rows of both, contiguous BF16
    ``[rows, K]`` and ``[N, K]`` on the logits' device that the dense decode
    kernel runs unsplit on four-warp tiles, and ``out``, when given, BF16
    ``[rows, N]`` with unit inner stride and non-overlapping rows."""
    from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp16 import mm

    if (
        router_logits.dim() != 2
        or hidden_states.dim() != 2
        or weight.dim() != 2
        or hidden_states.shape[0] != router_logits.shape[0]
        or not _SHARED_DOWN_ROWS[0] <= hidden_states.shape[0] <= _SHARED_DOWN_ROWS[1]
        or hidden_states.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or not hidden_states.is_cuda
        or weight.device != hidden_states.device
        or router_logits.device != hidden_states.device
        or not hidden_states.is_contiguous()
        or not weight.is_contiguous()
        or weight.shape[1] != hidden_states.shape[1]
    ):
        return False
    rows, k = hidden_states.shape
    n = weight.shape[0]
    if not mm.use_gluon_wmma_dense_decode_gfx1250(rows, k, n):
        return False
    if out is not None and not (
        tuple(out.shape) == (rows, n)
        and out.dtype == torch.bfloat16
        and out.device == hidden_states.device
        and out.stride(1) == 1
        and out.stride(0) >= n
    ):
        return False
    return _shared_down_plan(hidden_states, weight, out) is not None


def kimi3_sigmoid_bias_topk_shared_down_gfx1250(
    router_logits: torch.Tensor,
    correction_bias: torch.Tensor,
    *,
    routed_scaling_factor: float,
    normalize_topk_weights: bool,
    shared_down: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None],
    logical_to_physical_map: torch.Tensor | None = None,
    weights_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``kimi3_sigmoid_bias_topk_gfx1250`` and the shared experts' down
    projection in one launch.

    Args:
        router_logits, correction_bias, routed_scaling_factor,
        normalize_topk_weights, logical_to_physical_map, weights_dtype: As
            ``kimi3_sigmoid_bias_topk_gfx1250``.
        shared_down: ``(hidden_states, weight, out)`` that
            ``kimi3_sigmoid_bias_topk_carries_shared_down_gfx1250`` accepts.

    Returns:
        ``(topk_weights, topk_ids, projection)``: the routes of
        ``kimi3_sigmoid_bias_topk_gfx1250`` and ``hidden_states @ weight.T``
        with the bits of ``gluon_wmma_tdm_dense_gfx1250``.
    """
    hidden_states, weight, out = shared_down
    if not kimi3_sigmoid_bias_topk_carries_shared_down_gfx1250(
        router_logits, hidden_states, weight, out
    ):
        raise ValueError("the top-k launch cannot carry this shared down projection")
    tokens = router_logits.shape[0]
    if (
        router_logits.shape[1] != _NUM_EXPERTS
        or router_logits.dtype != torch.float32
        or not router_logits.is_contiguous()
        or correction_bias.shape != (_NUM_EXPERTS,)
        or correction_bias.dtype != torch.float32
        or correction_bias.device != router_logits.device
        or not correction_bias.is_contiguous()
    ):
        raise ValueError(
            "Kimi K3 top-k requires contiguous GPU FP32 logits [tokens, 896] and "
            "a contiguous colocated FP32 bias [896]"
        )
    if logical_to_physical_map is not None and (
        logical_to_physical_map.shape != (_NUM_EXPERTS,)
        or logical_to_physical_map.dtype not in (torch.int32, torch.int64)
        or logical_to_physical_map.device != router_logits.device
        or not logical_to_physical_map.is_contiguous()
    ):
        raise ValueError(
            "Kimi K3 top-k dispatch map must be a contiguous colocated "
            "int32/int64 [896] tensor"
        )
    k = hidden_states.shape[1]
    n = weight.shape[0]
    if out is None:
        out = hidden_states.new_empty((tokens, n))
    (column_programs, _, row_tiles), tile = _shared_down_plan(
        hidden_states, weight, out
    )
    topk_weights = torch.empty(
        (tokens, _TOPK), dtype=weights_dtype, device=router_logits.device
    )
    topk_ids = torch.empty(
        (tokens, _TOPK), dtype=torch.int32, device=router_logits.device
    )
    _kimi3_sigmoid_bias_topk_shared_down_gfx1250_kernel[
        (column_programs * row_tiles + tokens,)
    ](
        router_logits,
        correction_bias,
        topk_ids,
        topk_weights,
        logical_to_physical_map,
        hidden_states,
        weight,
        out,
        hidden_states.stride(0),
        weight.stride(0),
        out.stride(0),
        tokens,
        ROUTED_SCALING_FACTOR=float(routed_scaling_factor),
        NORMALIZE_TOPK_WEIGHTS=normalize_topk_weights,
        HAS_DISPATCH_MAP=logical_to_physical_map is not None,
        N=n,
        K=k,
        BLOCK_M=tile["BLOCK_M"],
        BLOCK_N=tile["BLOCK_N"],
        BLOCK_K=tile["BLOCK_K"],
        NUM_BUFFERS=tile["NUM_BUFFERS"],
        WARP_BASES=tile["WARP_BASES"],
        NUM_XCDS=tile["NUM_XCDS"],
        PARTITIONED=tile["PARTITIONED"],
        B_CACHE_MODIFIER=tile["B_CACHE_MODIFIER"],
        ROLLED_K=tile["ROLLED_K"],
        COLUMN_PROGRAMS=column_programs,
        ROW_TILES=row_tiles,
        num_warps=_NUM_WARPS,
        num_stages=1,
        waves_per_eu=1,
    )
    return topk_weights, topk_ids, out
