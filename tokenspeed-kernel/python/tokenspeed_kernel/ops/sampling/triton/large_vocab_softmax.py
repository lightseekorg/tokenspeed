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
_SOFTMAX_BLOCK = 2048


@triton.jit(
    do_not_specialize=["vocab_size", "tiles", "logits_row_stride"],
    do_not_specialize_on_alignment=[
        "pmax_ptr",
        "psum_ptr",
        "vocab_size",
        "tiles",
        "logits_row_stride",
    ],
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
    block_size: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    if has_skip:
        if tl.load(skip_top_ks_ptr + row) == 1:
            if enable_pdl:
                tl.extra.cuda.gdc_launch_dependents()
            return
    tile = tl.program_id(1)
    if has_temp_arr:
        temp = tl.load(temp_arr_ptr + row).to(tl.float32)
    else:
        temp = temp_val + tl.zeros((), dtype=tl.float32)
    inv_t = tl.where(temp == 0.0, 0.0, _LOG2E / temp)
    cols = tile * block_size + tl.arange(0, block_size)
    mask = cols < vocab_size
    x = tl.load(
        logits_ptr + row * logits_row_stride + cols.to(tl.int64),
        mask=mask,
        other=-float("inf"),
    ).to(tl.float32)
    blk_max = tl.max(x, axis=0)
    blk_exp = tl.where(
        mask & (x != -float("inf")) & (blk_max != -float("inf")),
        tl.exp2((x - blk_max) * inv_t),
        0.0,
    )
    blk_sum = tl.sum(blk_exp, axis=0)
    off = row * tiles + tile
    tl.store(pmax_ptr + off, blk_max)
    tl.store(psum_ptr + off, blk_sum)
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(
    do_not_specialize=["vocab_size", "tiles", "logits_row_stride", "out_row_stride"],
    do_not_specialize_on_alignment=[
        "pmax_ptr",
        "psum_ptr",
        "vocab_size",
        "tiles",
        "logits_row_stride",
        "out_row_stride",
    ],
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
    pad_tiles: tl.constexpr,
    block_size: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    if has_skip:
        if tl.load(skip_top_ks_ptr + row) == 1:
            if enable_pdl:
                tl.extra.cuda.gdc_launch_dependents()
            return
    tile = tl.program_id(1)
    if has_temp_arr:
        temp = tl.load(temp_arr_ptr + row).to(tl.float32)
    else:
        temp = temp_val + tl.zeros((), dtype=tl.float32)
    inv_t = tl.where(temp == 0.0, 0.0, _LOG2E / temp)

    t_offs = tl.arange(0, pad_tiles)
    t_mask = t_offs < tiles
    row_base = row * tiles
    pm = tl.load(pmax_ptr + row_base + t_offs, mask=t_mask, other=-float("inf"))
    ps = tl.load(psum_ptr + row_base + t_offs, mask=t_mask, other=0.0)
    gmax = tl.max(pm, axis=0)
    gsum = tl.sum(
        tl.where(
            t_mask & (pm != -float("inf")) & (gmax != -float("inf")),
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
    ).to(tl.float32)
    probs = tl.where(
        has_mass,
        tl.where(
            mask & (x != -float("inf")),
            tl.exp2((x - gmax) * inv_t) * inv_sum,
            0.0,
        ),
        float("nan"),
    )
    tl.store(out_ptr + row * out_row_stride + cols.to(tl.int64), probs, mask=mask)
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
) -> torch.Tensor:
    """Compute row-wise FP32 softmax via a batch-invariant two-pass reduction.

    Partial ``[rows, tiles]`` maxima and sums use fresh per-call allocations
    (graph-owned during CUDA graph capture), so concurrent streams never alias
    scratch and no device memory is retained after release.

    Args:
        logits: 2D CUDA tensor ``[rows, vocab]`` in BF16, FP16, or FP32.
        output: Preallocated FP32 CUDA tensor ``[rows, vocab]`` written in place.
        temp_arr: Optional 1D contiguous FP32 per-row temperatures ``[rows]``.
        temp_val: Scalar temperature used when ``temp_arr`` is ``None``.
        skip_greedy_top_ks: Optional 1D int32 tensor ``[rows]``; rows equal to
            ``1`` are skipped and left untouched in ``output``.
        enable_pdl: Whether to launch with programmatic dependent launch and
            wait on preceding stores before reading inputs.

    Returns:
        ``output``, populated with normalized FP32 probabilities for every
        non-skipped row.
    """
    rows, vocab_size = logits.shape
    if rows == 0:
        return output
    tiles = triton.cdiv(vocab_size, _SOFTMAX_BLOCK)
    pad_tiles = triton.next_power_of_2(tiles)
    has_temp_arr = temp_arr is not None
    has_skip = skip_greedy_top_ks is not None
    temp_ptr = temp_arr if has_temp_arr else output
    skip_ptr = skip_greedy_top_ks if has_skip else output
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
            block_size=_SOFTMAX_BLOCK,
            enable_pdl=enable_pdl,
            num_warps=4,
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
            pad_tiles=pad_tiles,
            block_size=_SOFTMAX_BLOCK,
            enable_pdl=enable_pdl,
            num_warps=4,
            **launch_options,
        )
    return output
