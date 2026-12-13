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

"""Biased-sigmoid top-k with unit-sum scaled weights over FP32 router logits."""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import libdevice, tl, triton
from tokenspeed_kernel.ops.moe._triton.common import _float32_to_ordered_key


@triton.jit
def _precise_sigmoid(x):
    """1 / (1 + exp(-x)) with the libm exponential and IEEE division.

    Launched without FP fusion, this rounds each step as torch.sigmoid does,
    so scores and therefore selections match the unfused reference bitwise.
    """
    return 1.0 / (1.0 + libdevice.exp(-x))


@triton.jit
def _ergo_route_kernel(
    Logits,
    Bias,
    Ids,
    Weights,
    num_tokens,
    logits_stride,
    EXPERTS: tl.constexpr,
    PADDED_EXPERTS: tl.constexpr,
    TOP_K: tl.constexpr,
    SCALING_FACTOR: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """Select TOP_K experts per row by sigmoid(logit) + bias; weight by sigmoid.

    Each program routes BLOCK_T rows. Selection is in descending FP32
    score + bias with the lower expert id winning ties. The selected unbiased
    sigmoid scores are divided by their sum (plus 1e-20), multiplied by
    SCALING_FACTOR and stored in Weights' dtype in selection order.
    """
    rows = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    row_mask = rows < num_tokens
    rows = rows.to(tl.int64)
    expert = tl.arange(0, PADDED_EXPERTS)
    valid = row_mask[:, None] & (expert < EXPERTS)[None, :]
    logits = tl.load(
        Logits + rows[:, None] * logits_stride + expert[None, :],
        mask=valid,
        other=0.0,
    )
    bias = tl.load(Bias + expert, mask=expert < EXPERTS, other=0.0)
    choice = tl.where(valid, _precise_sigmoid(logits) + bias[None, :], -float("inf"))
    # The ordered score above the inverse expert id makes every key unique, so
    # one top-k gives descending scores with the lower id first among ties.
    packed = (_float32_to_ordered_key(choice).to(tl.uint64) << 32) | (
        PADDED_EXPERTS - expert
    ).to(tl.uint64)[None, :]
    selected = tl.topk(packed, TOP_K, dim=1)
    ids = PADDED_EXPERTS - (selected & 0xFFFFFFFF).to(tl.int32)
    # Weights use the unbiased sigmoid of the selected logits (cached reload).
    slot_mask = row_mask[:, None] & (ids < EXPERTS)
    scores = _precise_sigmoid(
        tl.load(Logits + rows[:, None] * logits_stride + ids, mask=slot_mask, other=0.0)
    )
    total = tl.sum(scores, axis=1)
    weights = scores / (total[:, None] + 1e-20) * SCALING_FACTOR
    slot = tl.arange(0, TOP_K)
    out = rows[:, None] * TOP_K + slot[None, :]
    tl.store(Ids + out, ids, mask=row_mask[:, None])
    tl.store(
        Weights + out, weights.to(Weights.dtype.element_ty), mask=row_mask[:, None]
    )


def _rows_per_program(num_tokens: int) -> int:
    """Rows per program: one per row while that fills the GPU, then up to 8."""
    if num_tokens <= 512:
        return 1
    if num_tokens <= 2048:
        return 4
    return 8


def ergo_route(
    router_logits: torch.Tensor,
    router_bias: torch.Tensor,
    *,
    top_k: int,
    routed_scaling_factor: float,
    weights_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Route each token to the top-k experts of its biased sigmoid scores.

    Matches ``ids = (sigmoid(l) + bias).topk(k).indices`` with the lower expert
    id winning exact ties, and ``w = gather(sigmoid(l), ids)`` normalized as
    ``w / (w.sum() + 1e-20) * routed_scaling_factor``, all in FP32 before the
    final cast. IDs are in descending order of the biased score.

    Args:
        router_logits: FP32 logits ``[tokens, experts]`` with unit column stride.
        router_bias: Contiguous FP32 selection bias ``[experts]``.
        top_k: Number of selected experts, a power of two at most ``experts``.
        routed_scaling_factor: Multiplier on the unit-sum weights.
        weights_dtype: Floating-point dtype of the returned weights.

    Returns:
        ``(weights, ids)`` shaped ``[tokens, top_k]`` with ``weights_dtype``
        weights and INT32 global expert ids.
    """
    if (
        router_logits.ndim != 2
        or router_logits.dtype != torch.float32
        or not router_logits.is_cuda
        or router_logits.stride(1) != 1
    ):
        raise ValueError("ergo_route requires GPU FP32 logits [tokens, experts]")
    num_tokens, experts = router_logits.shape
    if (
        router_bias.shape != (experts,)
        or router_bias.dtype != torch.float32
        or router_bias.device != router_logits.device
        or not router_bias.is_contiguous()
    ):
        raise ValueError(
            "ergo_route requires a colocated contiguous FP32 [experts] bias"
        )
    if not 0 < top_k <= experts or top_k & (top_k - 1) or experts > 1024:
        raise ValueError("ergo_route requires a power-of-two top_k <= experts <= 1024")
    if not weights_dtype.is_floating_point:
        raise ValueError("ergo_route weights must be floating point")
    ids = torch.empty(
        (num_tokens, top_k), dtype=torch.int32, device=router_logits.device
    )
    weights = torch.empty(
        (num_tokens, top_k), dtype=weights_dtype, device=router_logits.device
    )
    if num_tokens:
        block_t = _rows_per_program(num_tokens)
        _ergo_route_kernel[(triton.cdiv(num_tokens, block_t),)](
            router_logits,
            router_bias,
            ids,
            weights,
            num_tokens,
            router_logits.stride(0),
            EXPERTS=experts,
            PADDED_EXPERTS=triton.next_power_of_2(experts),
            TOP_K=top_k,
            SCALING_FACTOR=float(routed_scaling_factor),
            BLOCK_T=block_t,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return weights, ids


__all__ = ["ergo_route"]
