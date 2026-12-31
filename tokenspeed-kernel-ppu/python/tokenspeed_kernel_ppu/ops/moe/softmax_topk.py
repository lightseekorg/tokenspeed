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

"""Compact BF16 router ranking for small PPU batches."""

from __future__ import annotations

import torch
from tokenspeed_kernel_ppu._triton import tl, triton


def select_topk_kernel(logits, topk_pad, block_experts, renormalize, *, wide):
    """Choose compact BF16 ranking when the packed key preserves the full order."""
    if (
        logits.dtype == torch.bfloat16
        and renormalize
        and topk_pad == 8
        and block_experts == 256
        and logits.shape[0] <= 256
    ):
        return compact_softmax_topk_kernel
    return wide


@triton.jit
def _float32_to_ordered_key(value):
    """The FP32 bits as a uint32 that sorts like the float (-0.0 below +0.0)."""
    bits = value.to(tl.uint32, bitcast=True)
    sign = tl.full(bits.shape, 0x80000000, tl.uint32)
    full = tl.full(bits.shape, 0xFFFFFFFF, tl.uint32)
    return bits ^ tl.where((bits & sign) != 0, full, sign)


@triton.jit
def compact_softmax_topk_kernel(
    logits_ptr,
    weights_ptr,
    ids_ptr,
    stride_lm,
    stride_le,
    stride_wm,
    stride_wk,
    stride_im,
    stride_ik,
    NUM_EXPERTS: tl.constexpr,
    BLOCK_EXPERTS: tl.constexpr,
    TOPK: tl.constexpr,
    TOPK_PAD: tl.constexpr,
    RENORMALIZE: tl.constexpr,
    ROUTED_SCALING_FACTOR: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    tl.static_assert(RENORMALIZE and not ENABLE_PDL)
    token = tl.program_id(0).to(tl.int64)
    expert = tl.arange(0, BLOCK_EXPERTS)
    valid = expert < NUM_EXPERTS

    logits = tl.load(
        logits_ptr + token * stride_lm + expert * stride_le,
        mask=valid,
        other=-float("inf"),
    ).to(tl.float32)
    logits = tl.where(logits == 0.0, 0.0, logits)

    # A BF16 value widened to FP32 has 16 zero low bits. The ordered key
    # flips them according to the sign, so they carry no extra rank bits.
    # Use those bits for the same descending tie break as the wide path.
    ordered = _float32_to_ordered_key(logits) & 0xFFFF0000
    packed = ordered | (BLOCK_EXPERTS - expert).to(tl.uint32)
    selected = tl.topk(tl.where(valid, packed, 0).to(tl.uint32), TOPK_PAD, dim=0)
    selected_ids = BLOCK_EXPERTS - (selected & 0xFFFF).to(tl.int32)

    rank = tl.arange(0, TOPK_PAD)
    selected_mask = rank < TOPK
    selected_logits = tl.load(
        logits_ptr + token * stride_lm + selected_ids * stride_le,
        mask=selected_mask,
        other=-float("inf"),
    ).to(tl.float32)

    # softmax(all)[topk] / sum(softmax(all)[topk]) is exactly a softmax
    # over the selected logits; the full-expert denominator cancels.
    max_logit = tl.max(selected_logits, axis=0)
    numerators = tl.where(selected_mask, tl.exp(selected_logits - max_logit), 0.0)

    denominator = tl.sum(numerators, axis=0)
    weights = numerators / denominator
    weights *= ROUTED_SCALING_FACTOR

    tl.store(
        weights_ptr + token * stride_wm + rank * stride_wk,
        weights,
        mask=selected_mask,
    )
    tl.store(
        ids_ptr + token * stride_im + rank * stride_ik,
        selected_ids,
        mask=selected_mask,
    )
