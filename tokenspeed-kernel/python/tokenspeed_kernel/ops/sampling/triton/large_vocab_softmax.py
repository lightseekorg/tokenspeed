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
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures

_LOG2E = tl.constexpr(1.4426950408889634)
_SOFTMAX_BLOCK = 8192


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
    inv_t = tl.where(temp == 0.0, 0.0, _LOG2E / temp)
    zero_inv_t = inv_t == 0.0
    cols = tile * block_size + tl.arange(0, block_size)
    mask = cols < vocab_size
    x = tl.load(
        logits_ptr + row * logits_row_stride + cols.to(tl.int64),
        mask=mask,
        other=-float("inf"),
        eviction_policy="evict_first",
    ).to(tl.float32)
    blk_max = tl.max(x, axis=0)
    shift = tl.where(zero_inv_t, 0.0, blk_max)
    blk_exp = tl.where(
        mask & ((x != -float("inf")) | zero_inv_t),
        tl.exp2((x - shift) * inv_t),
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
            mask & ((x != -float("inf")) | zero_inv_t),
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
