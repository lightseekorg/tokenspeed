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

"""Two-pass batch-invariant Triton softmax for large vocabularies."""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.sampling._constants import FUSED_TOPK_TOPP_MAX_K
from tokenspeed_kernel.ops.sampling._deferred_target import (
    DEFERRED_TARGET_MATERIALIZED,
    DEFERRED_TARGET_UNCUT,
    DeferredTargetProbs,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures

_LOG2E = tl.constexpr(1.4426950408889634)
_SOFTMAX_BLOCK = 8192
_DEFERRED_MATERIALIZED = tl.constexpr(DEFERRED_TARGET_MATERIALIZED)
_DEFERRED_UNCUT = tl.constexpr(DEFERRED_TARGET_UNCUT)


@triton.jit(
    do_not_specialize=["tiles"],
    do_not_specialize_on_alignment=["pmax_ptr", "psum_ptr", "tiles"],
)
def _triton_softmax_pass1(
    logits_ptr,
    temp_arr_ptr,
    temp_val,
    skip_top_ks_ptr,
    pmax_ptr,
    psum_ptr,
    vocab_size,
    tiles,
    logits_row_stride,
    has_temp_arr: tl.constexpr,
    has_skip: tl.constexpr,
    write_greedy: tl.constexpr,
    block_size: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    if has_skip:
        if tl.load(skip_top_ks_ptr + row) == 1:
            if write_greedy:
                # Greedy rows use the two existing scratch slots for the
                # tile maximum and its lowest index instead of an exp sum.
                cols = tile * block_size + tl.arange(0, block_size)
                x = tl.load(
                    logits_ptr + row * logits_row_stride + cols.to(tl.int64),
                    mask=cols < vocab_size,
                    other=float("nan"),
                    eviction_policy="evict_first",
                ).to(tl.float32)
                maximum = tl.max(tl.where(x == x, x, -float("inf")), axis=0)
                first = tl.min(tl.where(x == maximum, cols, vocab_size), axis=0)
                off = row * tiles + tile
                tl.store(pmax_ptr + off, maximum)
                tl.store(psum_ptr + off, first.to(tl.float32, bitcast=True))
            if enable_pdl:
                tl.extra.cuda.gdc_launch_dependents()
            return
    if has_temp_arr:
        temp = tl.load(temp_arr_ptr + row).to(tl.float32)
    else:
        temp = temp_val + tl.zeros((), dtype=tl.float32)
    # At zero or underflowed reciprocal temperature, collapse finite logits to
    # 0.0 (exact uniform mass regardless of magnitude) while preserving -inf
    # masks and propagating +inf and NaN.
    raw_inv_t = tl.where(temp == 0.0, 0.0, _LOG2E / temp)
    zero_inv_t = raw_inv_t == 0.0
    inv_t = tl.where(zero_inv_t, 1.0, raw_inv_t)
    cols = tile * block_size + tl.arange(0, block_size)
    mask = cols < vocab_size
    x = tl.load(
        logits_ptr + row * logits_row_stride + cols.to(tl.int64),
        mask=mask,
        other=-float("inf"),
        eviction_policy="evict_first",
    ).to(tl.float32)
    x = tl.where(zero_inv_t & (tl.abs(x) < float("inf")), 0.0, x)
    blk_max = tl.max(x, axis=0)
    blk_exp = tl.where(
        mask & (x != -float("inf")),
        tl.exp2((x - blk_max) * inv_t),
        0.0,
    )
    blk_sum = tl.sum(blk_exp, axis=0)
    # Propagate tile NaNs when tl.max ignores NaN alongside -inf.
    blk_max = tl.where(blk_sum != blk_sum, float("nan"), blk_max)
    off = row * tiles + tile
    tl.store(pmax_ptr + off, blk_max)
    tl.store(psum_ptr + off, blk_sum)
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(
    do_not_specialize=["tiles"],
    do_not_specialize_on_alignment=["pmax_ptr", "psum_ptr", "tiles"],
)
def _triton_softmax_pass2(
    logits_ptr,
    temp_arr_ptr,
    temp_val,
    skip_top_ks_ptr,
    pmax_ptr,
    psum_ptr,
    out_ptr,
    vocab_size,
    tiles,
    logits_row_stride,
    out_row_stride,
    has_temp_arr: tl.constexpr,
    has_skip: tl.constexpr,
    write_greedy: tl.constexpr,
    pad_tiles: tl.constexpr,
    block_size: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    if has_skip:
        if tl.load(skip_top_ks_ptr + row) == 1:
            if write_greedy:
                parts = tl.arange(0, pad_tiles)
                off = row * tiles + parts
                maxima = tl.load(pmax_ptr + off, parts < tiles, -float("inf"))
                first = tl.load(psum_ptr + off, parts < tiles, 0.0).to(
                    tl.int32, bitcast=True
                )
                winners = (parts < tiles) & (maxima == tl.max(maxima, axis=0))
                token = tl.min(tl.where(winners, first, vocab_size), axis=0)
                cols = tile * block_size + tl.arange(0, block_size)
                tl.store(
                    out_ptr + row * out_row_stride + cols.to(tl.int64),
                    (cols == token).to(tl.float32),
                    mask=cols < vocab_size,
                    eviction_policy="evict_first",
                )
            if enable_pdl:
                tl.extra.cuda.gdc_launch_dependents()
            return
    if has_temp_arr:
        temp = tl.load(temp_arr_ptr + row).to(tl.float32)
    else:
        temp = temp_val + tl.zeros((), dtype=tl.float32)
    raw_inv_t = tl.where(temp == 0.0, 0.0, _LOG2E / temp)
    zero_inv_t = raw_inv_t == 0.0
    inv_t = tl.where(zero_inv_t, 1.0, raw_inv_t)

    t_offs = tl.arange(0, pad_tiles)
    t_mask = t_offs < tiles
    row_base = row * tiles
    pm = tl.load(pmax_ptr + row_base + t_offs, mask=t_mask, other=-float("inf"))
    ps = tl.load(psum_ptr + row_base + t_offs, mask=t_mask, other=0.0)
    gmax = tl.max(pm, axis=0)
    gsum = tl.sum(
        tl.where(
            t_mask & (pm != -float("inf")),
            ps * tl.exp2((pm - gmax) * inv_t),
            0.0,
        ),
        axis=0,
    )
    has_mass = (gmax != -float("inf")) & (gsum > 0.0)
    inv_sum = tl.where(has_mass, 1.0 / gsum, float("nan"))

    cols = tile * block_size + tl.arange(0, block_size)
    mask = cols < vocab_size
    x = tl.load(
        logits_ptr + row * logits_row_stride + cols.to(tl.int64),
        mask=mask,
        other=-float("inf"),
        eviction_policy="evict_first",
    ).to(tl.float32)
    x = tl.where(zero_inv_t & (tl.abs(x) < float("inf")), 0.0, x)
    probs = tl.where(
        has_mass,
        tl.where(
            mask & (x != -float("inf")),
            tl.exp2((x - gmax) * inv_t) * inv_sum,
            0.0,
        ),
        float("nan"),
    )
    tl.store(
        out_ptr + row * out_row_stride + cols.to(tl.int64),
        probs,
        mask=mask,
        eviction_policy="evict_first",
    )
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(
    do_not_specialize=["tiles"],
    do_not_specialize_on_alignment=[
        "temp_arr_ptr",
        "top_ks_ptr",
        "top_ps_ptr",
        "pmax_ptr",
        "psum_ptr",
        "row_state_ptr",
        "row_stats_ptr",
        "tiles",
    ],
)
def _triton_softmax_pass2_deferred(
    logits_ptr,
    temp_arr_ptr,
    top_ks_ptr,
    top_ps_ptr,
    pmax_ptr,
    psum_ptr,
    out_ptr,
    row_state_ptr,
    row_stats_ptr,
    vocab_size,
    tiles,
    logits_row_stride,
    out_row_stride,
    max_top_k: tl.constexpr,
    pad_tiles: tl.constexpr,
    block_size: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    """Materialize filtered rows and record compact stats for deferred rows."""
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    top_k = tl.load(top_ks_ptr + row)
    if top_k == 1:
        if tile == 0:
            parts = tl.arange(0, pad_tiles)
            off = row * tiles + parts
            maxima = tl.load(pmax_ptr + off, parts < tiles, -float("inf"))
            first = tl.load(psum_ptr + off, parts < tiles, 0.0).to(
                tl.int32, bitcast=True
            )
            winners = (parts < tiles) & (maxima == tl.max(maxima, axis=0))
            token = tl.min(tl.where(winners, first, vocab_size), axis=0)
            tl.store(row_state_ptr + row, token.to(tl.int32))
        if enable_pdl:
            tl.extra.cuda.gdc_launch_dependents()
        return

    top_p = tl.load(top_ps_ptr + row).to(tl.float32)
    is_uncut = (top_k > max_top_k) & (top_p >= 1.0)
    if is_uncut:
        if tile == 0:
            temp = tl.load(temp_arr_ptr + row).to(tl.float32)
            inv_t = tl.where(temp == 0.0, 0.0, _LOG2E / temp)
            zero_inv_t = inv_t == 0.0
            t_offs = tl.arange(0, pad_tiles)
            t_mask = t_offs < tiles
            row_base = row * tiles
            pm = tl.load(pmax_ptr + row_base + t_offs, mask=t_mask, other=-float("inf"))
            ps = tl.load(psum_ptr + row_base + t_offs, mask=t_mask, other=0.0)
            gmax = tl.max(pm, axis=0)
            gshift = tl.where(zero_inv_t, 0.0, gmax)
            gsum = tl.sum(
                tl.where(
                    t_mask & (pm != -float("inf")),
                    ps * tl.exp2((pm - gshift) * inv_t),
                    0.0,
                ),
                axis=0,
            )
            has_mass = (gmax != -float("inf")) & (gsum > 0.0)
            inv_sum = tl.where(has_mass, 1.0 / gsum, float("nan"))
            stats_base = row * 3
            tl.store(row_stats_ptr + stats_base, gshift)
            tl.store(row_stats_ptr + stats_base + 1, inv_t)
            tl.store(row_stats_ptr + stats_base + 2, inv_sum)
            tl.store(
                row_state_ptr + row,
                tl.zeros((), dtype=tl.int32) + _DEFERRED_UNCUT,
            )
        if enable_pdl:
            tl.extra.cuda.gdc_launch_dependents()
        return

    if tile == 0:
        tl.store(
            row_state_ptr + row,
            tl.zeros((), dtype=tl.int32) + _DEFERRED_MATERIALIZED,
        )
    temp = tl.load(temp_arr_ptr + row).to(tl.float32)
    inv_t = tl.where(temp == 0.0, 0.0, _LOG2E / temp)
    zero_inv_t = inv_t == 0.0

    t_offs = tl.arange(0, pad_tiles)
    t_mask = t_offs < tiles
    row_base = row * tiles
    pm = tl.load(pmax_ptr + row_base + t_offs, mask=t_mask, other=-float("inf"))
    ps = tl.load(psum_ptr + row_base + t_offs, mask=t_mask, other=0.0)
    gmax = tl.max(pm, axis=0)
    gshift = tl.where(zero_inv_t, 0.0, gmax)
    gsum = tl.sum(
        tl.where(
            t_mask & (pm != -float("inf")),
            ps * tl.exp2((pm - gshift) * inv_t),
            0.0,
        ),
        axis=0,
    )
    has_mass = (gmax != -float("inf")) & (gsum > 0.0)
    inv_sum = tl.where(has_mass, 1.0 / gsum, float("nan"))

    cols = tile * block_size + tl.arange(0, block_size)
    mask = cols < vocab_size
    x = tl.load(
        logits_ptr + row * logits_row_stride + cols.to(tl.int64),
        mask=mask,
        other=-float("inf"),
        eviction_policy="evict_first",
    ).to(tl.float32)
    probs = tl.where(
        has_mass,
        tl.where(
            mask & (x != -float("inf")),
            tl.exp2((x - gshift) * inv_t) * inv_sum,
            0.0,
        ),
        float("nan"),
    )
    tl.store(
        out_ptr + row * out_row_stride + cols.to(tl.int64),
        probs,
        mask=mask,
        eviction_policy="evict_first",
    )
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


@register_kernel(
    "sampling",
    "large_vocab_softmax",
    name="triton_large_vocab_softmax",
    solution="triton",
    signatures=format_signatures(
        "logits", "dense", {torch.float16, torch.bfloat16, torch.float32}
    ),
    priority=Priority.PORTABLE,
)
def triton_large_vocab_softmax(
    logits: torch.Tensor,
    output: torch.Tensor,
    *,
    temp_arr: torch.Tensor | None,
    temp_val: float,
    skip_greedy_top_ks: torch.Tensor | None,
    enable_pdl: bool,
    verify_top_ks: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute row-wise FP32 softmax via a batch-invariant two-pass reduction.

    Partial ``[rows, tiles]`` maxima and sums use fresh per-call allocations
    (graph-owned during CUDA graph capture), so concurrent streams never alias
    scratch and no device memory is retained after release.

    Args:
        logits: 2D CUDA tensor ``[rows, vocab]`` in BF16, FP16, or FP32 with
            unit column stride (padded row strides are supported).
        output: Preallocated 2D FP32 CUDA tensor ``[rows, vocab]`` on the
            logits device with unit column stride and non-overlapping rows
            (``stride(0) >= vocab`` when ``rows > 1``), written in place.
        temp_arr: Optional 1D contiguous FP32 per-row temperatures ``[rows]``.
        temp_val: Scalar temperature used when ``temp_arr`` is ``None``.
        skip_greedy_top_ks: Optional 1D contiguous int32 tensor ``[rows]``;
            rows equal to ``1`` are skipped and left untouched in ``output``.
        enable_pdl: Whether to launch with programmatic dependent launch and
            wait on preceding stores before reading inputs.
        verify_top_ks: Alternative int32 limits for verification. Greedy rows
            receive one-hot probabilities at the first non-NaN maximum.
            All-NaN greedy rows have no winner and receive all zeros.

    Returns:
        ``output``, populated with normalized FP32 probabilities for every
        non-skipped row.
    """
    if not logits.is_cuda or logits.ndim != 2 or logits.stride(1) != 1:
        raise ValueError(
            "logits must be a 2D CUDA tensor with unit column stride, "
            f"got device={logits.device}, shape={tuple(logits.shape)}, "
            f"stride={logits.stride()}"
        )
    if logits.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"unsupported logits dtype {logits.dtype}")
    rows, vocab_size = logits.shape
    if (
        not output.is_cuda
        or output.device != logits.device
        or output.dtype != torch.float32
        or output.shape != logits.shape
        or output.stride(1) != 1
        or (rows > 1 and output.stride(0) < vocab_size)
    ):
        raise ValueError(
            "output must be a 2D FP32 CUDA tensor on the logits device with "
            f"shape {tuple(logits.shape)}, unit column stride, and "
            "non-overlapping rows (stride(0) >= vocab for rows > 1); "
            f"got device={output.device}, dtype={output.dtype}, "
            f"shape={tuple(output.shape)}, stride={output.stride()}"
        )
    if temp_arr is not None and (
        not temp_arr.is_cuda
        or temp_arr.device != logits.device
        or temp_arr.dtype != torch.float32
        or temp_arr.ndim != 1
        or not temp_arr.is_contiguous()
        or temp_arr.shape[0] != rows
    ):
        raise ValueError(
            f"temp_arr must be a contiguous 1D FP32 CUDA tensor of length "
            f"{rows} on {logits.device}"
        )
    if verify_top_ks is not None and skip_greedy_top_ks is not None:
        raise ValueError("greedy rows cannot be both skipped and written")
    top_ks = verify_top_ks if verify_top_ks is not None else skip_greedy_top_ks
    if top_ks is not None and (
        not top_ks.is_cuda
        or top_ks.device != logits.device
        or top_ks.dtype != torch.int32
        or top_ks.ndim != 1
        or not top_ks.is_contiguous()
        or top_ks.shape[0] != rows
    ):
        raise ValueError(
            "skip_greedy_top_ks or verify_top_ks must be a contiguous 1D int32 CUDA tensor "
            f"of length {rows} on {logits.device}"
        )
    if rows == 0 or vocab_size == 0:
        return output
    tiles = triton.cdiv(vocab_size, _SOFTMAX_BLOCK)
    pad_tiles = triton.next_power_of_2(tiles)
    has_temp_arr = temp_arr is not None
    has_skip = top_ks is not None
    temp_ptr = temp_arr if has_temp_arr else output
    skip_ptr = top_ks if has_skip else output
    launch_options = {"launch_pdl": True} if enable_pdl else {}

    with torch.cuda.device(logits.device):
        pmax = torch.empty((rows, tiles), dtype=torch.float32, device=logits.device)
        psum = torch.empty((rows, tiles), dtype=torch.float32, device=logits.device)
        _triton_softmax_pass1[(rows, tiles)](
            logits,
            temp_ptr,
            temp_val,
            skip_ptr,
            pmax,
            psum,
            vocab_size,
            tiles,
            logits.stride(0),
            has_temp_arr=has_temp_arr,
            has_skip=has_skip,
            write_greedy=verify_top_ks is not None,
            block_size=_SOFTMAX_BLOCK,
            enable_pdl=enable_pdl,
            num_warps=8,
            **launch_options,
        )
        _triton_softmax_pass2[(rows, tiles)](
            logits,
            temp_ptr,
            temp_val,
            skip_ptr,
            pmax,
            psum,
            output,
            vocab_size,
            tiles,
            logits.stride(0),
            output.stride(0),
            has_temp_arr=has_temp_arr,
            has_skip=has_skip,
            write_greedy=verify_top_ks is not None,
            pad_tiles=pad_tiles,
            block_size=_SOFTMAX_BLOCK,
            enable_pdl=enable_pdl,
            num_warps=8,
            **launch_options,
        )
    return output


@triton.jit(
    do_not_specialize=["vocab_size", "tiles", "top_k"],
    do_not_specialize_on_alignment=[
        "ids_ptr",
        "scores_ptr",
        "pmax_ptr",
        "psum_ptr",
        "vocab_size",
        "tiles",
        "top_k",
    ],
)
def _triton_sparse_softmax_pass1(
    ids_ptr,
    scores_ptr,
    temp_arr_ptr,
    temp_val,
    pmax_ptr,
    psum_ptr,
    vocab_size,
    tiles,
    top_k,
    has_temp_arr: tl.constexpr,
    block_size: tl.constexpr,
    k_block: tl.constexpr,
    vec_size: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    if has_temp_arr:
        temp = tl.load(temp_arr_ptr + row).to(tl.float32)
    else:
        temp = temp_val + tl.zeros((), dtype=tl.float32)
    raw_inv_t = tl.where(temp == 0.0, 0.0, _LOG2E / temp)
    zero_inv_t = raw_inv_t == 0.0
    inv_t = tl.where(zero_inv_t, 1.0, raw_inv_t)

    tile_start = tile * block_size
    tile_end = tl.minimum(tile_start + block_size, vocab_size)
    row_k_base = row * top_k

    hit_count = tl.zeros((), dtype=tl.int32)
    first_hit = top_k + tl.zeros((), dtype=tl.int32)
    for k_start in range(0, top_k, k_block):
        k_offs = k_start + tl.arange(0, k_block)
        k_mask = k_offs < top_k
        cids = tl.load(
            ids_ptr + row_k_base + k_offs.to(tl.int64), mask=k_mask, other=-1
        )
        in_tile = k_mask & (cids >= tile_start) & (cids < tile_end)
        hit_count += tl.sum(in_tile.to(tl.int32), axis=0)
        first_hit = tl.minimum(
            first_hit, tl.min(tl.where(in_tile, k_offs, top_k), axis=0)
        )

    off = row * tiles + tile
    if hit_count == 0:
        blk_max = -float("inf") + tl.zeros((), dtype=tl.float32)
        blk_sum = tl.zeros((), dtype=tl.float32)
    elif hit_count == 1:
        hit_score = tl.load(scores_ptr + row_k_base + first_hit.to(tl.int64)).to(
            tl.float32
        )
        hit_score = tl.where(
            zero_inv_t & (tl.abs(hit_score) < float("inf")), 0.0, hit_score
        )
        blk_max = tl.where(hit_score == hit_score, hit_score, -float("inf"))
        blk_sum = tl.where(
            hit_score != -float("inf"),
            tl.exp2((hit_score - blk_max) * inv_t),
            0.0,
        )
        blk_max = tl.where(blk_sum != blk_sum, float("nan"), blk_max)
    else:
        # Mirror _triton_softmax_pass1's exact [block_size] reduction tree so
        # multi-hit tiles match the dense softmax bit-for-bit. When vocab_size
        # is 16-aligned, dense FP32 loads use sizePerThread=4 across 256
        # threads; permute lane indices so each thread reduces the same items
        # in the same register order.
        idx = tl.arange(0, block_size)
        if vec_size == 1:
            local_cols = idx
        else:
            tid = idx % 256
            reg = idx // 256
            local_cols = (
                (reg // vec_size) * (256 * vec_size) + tid * vec_size + (reg % vec_size)
            )
        cols = tile_start + local_cols
        mask = cols < vocab_size
        x = tl.full((block_size,), -float("inf"), dtype=tl.float32)
        for c in range(0, top_k):
            c64 = c.to(tl.int64)
            cid = tl.load(ids_ptr + row_k_base + c64)
            if (cid >= tile_start) & (cid < tile_end):
                val = tl.load(scores_ptr + row_k_base + c64).to(tl.float32)
                x = tl.where(cols == cid, val, x)
        x = tl.where(zero_inv_t & (tl.abs(x) < float("inf")), 0.0, x)
        blk_max = tl.max(x, axis=0)
        blk_exp = tl.where(
            mask & (x != -float("inf")),
            tl.exp2((x - blk_max) * inv_t),
            0.0,
        )
        blk_sum = tl.sum(blk_exp, axis=0)
        blk_max = tl.where(blk_sum != blk_sum, float("nan"), blk_max)

    tl.store(pmax_ptr + off, blk_max)
    tl.store(psum_ptr + off, blk_sum)
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(
    do_not_specialize=["vocab_size", "tiles", "top_k"],
    do_not_specialize_on_alignment=[
        "ids_ptr",
        "scores_ptr",
        "out_ptr",
        "pmax_ptr",
        "psum_ptr",
        "vocab_size",
        "tiles",
        "top_k",
    ],
)
def _triton_sparse_softmax_pass2(
    ids_ptr,
    scores_ptr,
    temp_arr_ptr,
    temp_val,
    pmax_ptr,
    psum_ptr,
    out_ptr,
    vocab_size,
    tiles,
    top_k,
    has_temp_arr: tl.constexpr,
    pad_tiles: tl.constexpr,
    k_block: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    if has_temp_arr:
        temp = tl.load(temp_arr_ptr + row).to(tl.float32)
    else:
        temp = temp_val + tl.zeros((), dtype=tl.float32)
    raw_inv_t = tl.where(temp == 0.0, 0.0, _LOG2E / temp)
    zero_inv_t = raw_inv_t == 0.0
    inv_t = tl.where(zero_inv_t, 1.0, raw_inv_t)

    t_offs = tl.arange(0, pad_tiles)
    t_mask = t_offs < tiles
    row_base = row * tiles
    pm = tl.load(pmax_ptr + row_base + t_offs, mask=t_mask, other=-float("inf"))
    ps = tl.load(psum_ptr + row_base + t_offs, mask=t_mask, other=0.0)
    gmax = tl.max(pm, axis=0)
    gsum = tl.sum(
        tl.where(
            t_mask & (pm != -float("inf")),
            ps * tl.exp2((pm - gmax) * inv_t),
            0.0,
        ),
        axis=0,
    )
    has_mass = (gmax != -float("inf")) & (gsum > 0.0)
    inv_sum = tl.where(has_mass, 1.0 / gsum, float("nan"))

    row_k_base = row * top_k
    for k_start in range(0, top_k, k_block):
        k_offs = k_start + tl.arange(0, k_block)
        k_mask = k_offs < top_k
        k_addr = row_k_base + k_offs.to(tl.int64)
        cid = tl.load(ids_ptr + k_addr, mask=k_mask, other=-1)
        x = tl.load(scores_ptr + k_addr, mask=k_mask, other=-float("inf")).to(
            tl.float32
        )
        x = tl.where(zero_inv_t & (tl.abs(x) < float("inf")), 0.0, x)
        in_vocab = (cid >= 0) & (cid < vocab_size)
        probs = tl.where(
            has_mass,
            tl.where(
                in_vocab & (x != -float("inf")),
                tl.exp2((x - gmax) * inv_t) * inv_sum,
                0.0,
            ),
            float("nan"),
        )
        tl.store(out_ptr + k_addr, probs, mask=k_mask)
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


@register_kernel(
    "sampling",
    "sparse_large_vocab_softmax",
    name="triton_sparse_large_vocab_softmax",
    solution="triton",
    signatures=format_signatures("scores", "dense", {torch.float32}),
    priority=Priority.PORTABLE,
)
def triton_sparse_large_vocab_softmax(
    ids: torch.Tensor,
    scores: torch.Tensor,
    output: torch.Tensor,
    *,
    vocab_size: int,
    temp_arr: torch.Tensor | None,
    temp_val: float,
    enable_pdl: bool,
) -> torch.Tensor:
    """Sparse candidate softmax matching :func:`triton_large_vocab_softmax` bit-for-bit.

    Normalizes ``[rows, K]`` FP32 candidate scores located at global token
    indices ``ids`` within a ``vocab_size``-wide vocabulary (off-support entries
    are implicitly ``-inf``), reproducing the exact 8,192-token tile layout and
    two-pass ``tl.exp2`` reduction order of :func:`triton_large_vocab_softmax`
    without materializing dense ``[rows, vocab_size]`` logits or probabilities.
    """
    if (
        not ids.is_cuda
        or ids.ndim != 2
        or not ids.is_contiguous()
        or ids.dtype != torch.int32
    ):
        raise ValueError(
            "ids must be a contiguous 2D int32 CUDA tensor, "
            f"got device={ids.device}, dtype={ids.dtype}, shape={tuple(ids.shape)}"
        )
    if (
        not scores.is_cuda
        or scores.device != ids.device
        or scores.ndim != 2
        or not scores.is_contiguous()
        or scores.dtype != torch.float32
        or scores.shape != ids.shape
    ):
        raise ValueError(
            f"scores must be a contiguous 2D FP32 CUDA tensor matching {tuple(ids.shape)} "
            f"on {ids.device}"
        )
    if (
        not output.is_cuda
        or output.device != ids.device
        or output.ndim != 2
        or not output.is_contiguous()
        or output.dtype != torch.float32
        or output.shape != scores.shape
    ):
        raise ValueError(
            f"output must be a contiguous 2D FP32 CUDA tensor matching {tuple(scores.shape)} "
            f"on {ids.device}"
        )
    if vocab_size <= 0:
        raise ValueError(f"vocab_size must be positive, got {vocab_size}")
    rows, top_k = scores.shape
    if temp_arr is not None and (
        not temp_arr.is_cuda
        or temp_arr.device != ids.device
        or temp_arr.dtype != torch.float32
        or temp_arr.ndim != 1
        or not temp_arr.is_contiguous()
        or temp_arr.shape[0] != rows
    ):
        raise ValueError(
            f"temp_arr must be a contiguous 1D FP32 CUDA tensor of length "
            f"{rows} on {ids.device}"
        )
    if rows == 0 or top_k == 0:
        return output
    tiles = triton.cdiv(vocab_size, _SOFTMAX_BLOCK)
    pad_tiles = triton.next_power_of_2(tiles)
    # Match _triton_softmax_pass1's FP32 blocked layout: Triton specializes
    # 16-element-divisible strides/shapes into 128-bit (4xFP32) vector loads.
    vec_size = 4 if vocab_size % 16 == 0 else 1
    has_temp_arr = temp_arr is not None
    temp_ptr = temp_arr if has_temp_arr else output
    launch_options = {"launch_pdl": True} if enable_pdl else {}

    with torch.cuda.device(ids.device):
        pmax = torch.empty((rows, tiles), dtype=torch.float32, device=ids.device)
        psum = torch.empty((rows, tiles), dtype=torch.float32, device=ids.device)
        _triton_sparse_softmax_pass1[(rows, tiles)](
            ids,
            scores,
            temp_ptr,
            temp_val,
            pmax,
            psum,
            vocab_size,
            tiles,
            top_k,
            has_temp_arr=has_temp_arr,
            block_size=_SOFTMAX_BLOCK,
            k_block=64,
            vec_size=vec_size,
            enable_pdl=enable_pdl,
            num_warps=8,
            **launch_options,
        )
        _triton_sparse_softmax_pass2[(rows,)](
            ids,
            scores,
            temp_ptr,
            temp_val,
            pmax,
            psum,
            output,
            vocab_size,
            tiles,
            top_k,
            has_temp_arr=has_temp_arr,
            pad_tiles=pad_tiles,
            k_block=128,
            enable_pdl=enable_pdl,
            num_warps=8,
            **launch_options,
        )
    return output


def _launch_deferred_softmax(
    logits: torch.Tensor,
    output: torch.Tensor,
    *,
    temp_arr: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    enable_pdl: bool,
    materialize_filtered: bool,
) -> tuple[torch.Tensor, DeferredTargetProbs]:
    """Validate inputs and run deferred two-pass large-vocab softmax.

    When ``materialize_filtered`` is True, pass 2 launches across all vocab
    tiles and writes FP32 probabilities into ``output`` in place for filtered
    rows only while tile 0 populates ``DeferredTargetProbs`` descriptors. When
    ``materialize_filtered`` is False, pass 2 launches tile 0 only and leaves
    ``output`` untouched (callers must guarantee every row is greedy or uncut).

    Args:
        logits: 2D CUDA tensor ``[rows, vocab]`` in BF16, FP16, or FP32 with
            unit column stride (padded row strides are supported).
        output: Preallocated 2D FP32 CUDA tensor ``[rows, vocab]`` on the
            logits device with unit column stride and non-overlapping rows.
            Written in place for filtered rows when ``materialize_filtered``
            is True; untouched when False.
        temp_arr: Contiguous 1D FP32 per-row temperatures ``[rows]``.
        top_ks: Contiguous 1D int32 per-row top-k limits ``[rows]``.
        top_ps: Contiguous 1D FP32 per-row top-p thresholds ``[rows]``.
        enable_pdl: Whether to launch with programmatic dependent launch.
        materialize_filtered: Launch all pass-2 tiles to materialize filtered
            rows when True, or launch tile 0 only when False.

    Returns:
        ``(output, deferred)`` with populated ``DeferredTargetProbs``
        descriptors.
    """
    if not logits.is_cuda or logits.ndim != 2 or logits.stride(1) != 1:
        raise ValueError(
            "logits must be a 2D CUDA tensor with unit column stride, "
            f"got device={logits.device}, shape={tuple(logits.shape)}, "
            f"stride={logits.stride()}"
        )
    if logits.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"unsupported logits dtype {logits.dtype}")
    rows, vocab_size = logits.shape
    if (
        not output.is_cuda
        or output.device != logits.device
        or output.dtype != torch.float32
        or output.shape != logits.shape
        or output.stride(1) != 1
        or (rows > 1 and output.stride(0) < vocab_size)
    ):
        raise ValueError(
            "output must be a 2D FP32 CUDA tensor on the logits device with "
            f"shape {tuple(logits.shape)}, unit column stride, and "
            "non-overlapping rows (stride(0) >= vocab for rows > 1); "
            f"got device={output.device}, dtype={output.dtype}, "
            f"shape={tuple(output.shape)}, stride={output.stride()}"
        )
    if (
        not temp_arr.is_cuda
        or temp_arr.device != logits.device
        or temp_arr.dtype != torch.float32
        or temp_arr.ndim != 1
        or not temp_arr.is_contiguous()
        or temp_arr.shape[0] != rows
    ):
        raise ValueError(
            f"temp_arr must be a contiguous 1D FP32 CUDA tensor of length "
            f"{rows} on {logits.device}"
        )
    if (
        not top_ks.is_cuda
        or top_ks.device != logits.device
        or top_ks.dtype != torch.int32
        or top_ks.ndim != 1
        or not top_ks.is_contiguous()
        or top_ks.shape[0] != rows
    ):
        raise ValueError(
            f"top_ks must be a contiguous 1D int32 CUDA tensor of length "
            f"{rows} on {logits.device}"
        )
    if (
        not top_ps.is_cuda
        or top_ps.device != logits.device
        or top_ps.dtype != torch.float32
        or top_ps.ndim != 1
        or not top_ps.is_contiguous()
        or top_ps.shape[0] != rows
    ):
        raise ValueError(
            f"top_ps must be a contiguous 1D FP32 CUDA tensor of length "
            f"{rows} on {logits.device}"
        )

    with torch.cuda.device(logits.device):
        row_state = torch.empty((rows,), dtype=torch.int32, device=logits.device)
        row_stats = torch.empty((rows, 3), dtype=torch.float32, device=logits.device)
        deferred = DeferredTargetProbs(
            logits=logits,
            row_state=row_state,
            row_stats=row_stats,
        )
        if rows == 0 or vocab_size == 0:
            return output, deferred
        tiles = triton.cdiv(vocab_size, _SOFTMAX_BLOCK)
        pad_tiles = triton.next_power_of_2(tiles)
        launch_options = {"launch_pdl": True} if enable_pdl else {}
        pmax = torch.empty((rows, tiles), dtype=torch.float32, device=logits.device)
        psum = torch.empty((rows, tiles), dtype=torch.float32, device=logits.device)
        _triton_softmax_pass1[(rows, tiles)](
            logits,
            temp_arr,
            0.0,
            top_ks,
            pmax,
            psum,
            vocab_size,
            tiles,
            logits.stride(0),
            has_temp_arr=True,
            has_skip=True,
            write_greedy=True,
            block_size=_SOFTMAX_BLOCK,
            enable_pdl=enable_pdl,
            num_warps=8,
            **launch_options,
        )
        pass2_tiles = tiles if materialize_filtered else 1
        _triton_softmax_pass2_deferred[(rows, pass2_tiles)](
            logits,
            temp_arr,
            top_ks,
            top_ps,
            pmax,
            psum,
            output,
            row_state,
            row_stats,
            vocab_size,
            tiles,
            logits.stride(0),
            output.stride(0),
            max_top_k=FUSED_TOPK_TOPP_MAX_K,
            pad_tiles=pad_tiles,
            block_size=_SOFTMAX_BLOCK,
            enable_pdl=enable_pdl,
            num_warps=8,
            **launch_options,
        )
    return output, deferred


@register_kernel(
    "sampling",
    "large_vocab_softmax_deferred",
    name="triton_large_vocab_softmax_deferred",
    solution="triton",
    signatures=format_signatures(
        "logits", "dense", {torch.float16, torch.bfloat16, torch.float32}
    ),
    priority=Priority.PORTABLE,
)
def triton_large_vocab_softmax_deferred(
    logits: torch.Tensor,
    output: torch.Tensor,
    *,
    temp_arr: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    enable_pdl: bool,
) -> tuple[torch.Tensor, DeferredTargetProbs]:
    """Compute deferred large-vocab softmax, materializing filtered rows only.

    Greedy rows (``top_k == 1``) and uncut stochastic rows (``top_k > 128``
    and ``top_p >= 1.0``) leave ``output`` untouched and record compact
    per-row descriptors in ``DeferredTargetProbs`` from tile 0 of pass 2.
    Filtered rows materialize dense FP32 probabilities in ``output`` for
    in-place Top-K/Top-P renormalization. Partial scratch and row descriptors
    are allocated per call so no device memory persists after release.

    Args:
        logits: 2D CUDA tensor ``[rows, vocab]`` in BF16, FP16, or FP32 with
            unit column stride (padded row strides are supported).
        output: Preallocated 2D FP32 CUDA tensor ``[rows, vocab]`` on the
            logits device with unit column stride and non-overlapping rows
            (``stride(0) >= vocab`` when ``rows > 1``), written in place for
            filtered rows only.
        temp_arr: Contiguous 1D FP32 per-row temperatures ``[rows]``.
        top_ks: Contiguous 1D int32 per-row top-k limits ``[rows]``.
        top_ps: Contiguous 1D FP32 per-row top-p thresholds ``[rows]``.
        enable_pdl: Whether to launch with programmatic dependent launch.

    Returns:
        ``(output, deferred)`` where ``output`` holds dense probabilities for
        filtered rows and ``deferred`` holds ``logits``, ``row_state``, and
        ``row_stats`` for on-demand evaluation of uncut and greedy rows.
    """
    return _launch_deferred_softmax(
        logits,
        output,
        temp_arr=temp_arr,
        top_ks=top_ks,
        top_ps=top_ps,
        enable_pdl=enable_pdl,
        materialize_filtered=True,
    )


@register_kernel(
    "sampling",
    "large_vocab_softmax_deferred_uncut",
    name="triton_large_vocab_softmax_deferred_uncut",
    solution="triton",
    signatures=format_signatures(
        "logits", "dense", {torch.float16, torch.bfloat16, torch.float32}
    ),
    priority=Priority.PORTABLE,
)
def triton_large_vocab_softmax_deferred_uncut(
    logits: torch.Tensor,
    output: torch.Tensor,
    *,
    temp_arr: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    enable_pdl: bool,
) -> tuple[torch.Tensor, DeferredTargetProbs]:
    """Compute deferred large-vocab softmax when every row is greedy or uncut.

    Launches only tile 0 per row in pass 2 (recording greedy winners and uncut
    log-sum-exp stats in ``DeferredTargetProbs`` without launching dead tiles
    for filtered-row materialization). Callers must guarantee every row has
    ``top_k == 1`` or ``top_k > 128 and top_p >= 1.0``.

    Args:
        logits: 2D CUDA tensor ``[rows, vocab]`` in BF16, FP16, or FP32 with
            unit column stride (padded row strides are supported).
        output: Preallocated 2D FP32 CUDA tensor ``[rows, vocab]`` on the
            logits device with unit column stride and non-overlapping rows
            (left untouched).
        temp_arr: Contiguous 1D FP32 per-row temperatures ``[rows]``.
        top_ks: Contiguous 1D int32 per-row top-k limits ``[rows]``.
        top_ps: Contiguous 1D FP32 per-row top-p thresholds ``[rows]``.
        enable_pdl: Whether to launch with programmatic dependent launch.

    Returns:
        ``(output, deferred)`` with compact per-row descriptors for every row.
    """
    return _launch_deferred_softmax(
        logits,
        output,
        temp_arr=temp_arr,
        top_ks=top_ks,
        top_ps=top_ps,
        enable_pdl=enable_pdl,
        materialize_filtered=False,
    )
