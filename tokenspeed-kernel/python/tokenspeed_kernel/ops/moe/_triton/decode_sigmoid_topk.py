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

"""Packed-key biased-sigmoid top-k routing for one decode token."""

from __future__ import annotations

from typing import Literal

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.moe._triton.common import _float32_to_ordered_key

RouterBiasSpace = Literal["logit", "score"]


@triton.jit
def _decode_sigmoid_bias_topk_kernel(
    logits,
    correction_bias,
    logical_to_physical_map,
    topk_ids,
    topk_weights,
    NUM_EXPERTS: tl.constexpr,
    PADDED_EXPERTS: tl.constexpr,
    TOPK: tl.constexpr,
    TOPK_PAD: tl.constexpr,
    ROUTED_SCALING_FACTOR: tl.constexpr,
    NORMALIZE_TOPK_WEIGHTS: tl.constexpr,
    BIAS_ON_LOGITS: tl.constexpr,
    HAS_EXPERT_MAP: tl.constexpr,
):
    expert = tl.arange(0, PADDED_EXPERTS)
    valid = expert < NUM_EXPERTS

    all_logits = tl.load(
        logits + expert,
        mask=valid,
        other=-float("inf"),
    ).to(tl.float32)
    scores = tl.sigmoid(all_logits)
    bias = tl.load(
        correction_bias + expert,
        mask=valid,
        other=0.0,
    ).to(tl.float32)
    raw_choice = (all_logits + bias) if BIAS_ON_LOGITS else (scores + bias)
    choice = tl.where(valid, raw_choice, -float("inf"))

    # Pack the ordered FP32 selection score and inverse expert id. A single
    # bitonic top-k then implements the reference's descending score order and
    # lower-id tie break without sixteen full-row reductions.
    packed = (_float32_to_ordered_key(choice).to(tl.uint64) << 32) | (
        PADDED_EXPERTS - expert
    ).to(tl.uint64)
    # tl.topk takes only power-of-two k: select TOPK_PAD keys and mask ranks
    # past TOPK, whose ids may be padding beyond NUM_EXPERTS.
    selected = tl.topk(packed, TOPK_PAD, dim=0)
    selected_ids = (PADDED_EXPERTS - (selected & 0xFFFFFFFF).to(tl.int32)).to(tl.int32)
    rank = tl.arange(0, TOPK_PAD)
    selected_mask = rank < TOPK

    # Selection uses score+bias, while route weights use the unbiased sigmoid.
    selected_logits = tl.load(
        logits + selected_ids, mask=selected_mask, other=-float("inf")
    ).to(tl.float32)
    selected_weights = tl.where(selected_mask, tl.sigmoid(selected_logits), 0.0)
    if NORMALIZE_TOPK_WEIGHTS:
        denominator = tl.sum(selected_weights, axis=0)
        denominator = tl.where(denominator != 0.0, denominator, 1.0)
        selected_weights /= denominator
    selected_weights *= ROUTED_SCALING_FACTOR

    output_ids = selected_ids
    if HAS_EXPERT_MAP:
        output_ids = tl.load(
            logical_to_physical_map + selected_ids, mask=selected_mask, other=0
        )
    tl.store(topk_ids + rank, output_ids, mask=selected_mask)
    tl.store(topk_weights + rank, selected_weights, mask=selected_mask)


def decode_sigmoid_bias_topk(
    router_logits: torch.Tensor,
    correction_bias: torch.Tensor,
    *,
    topk: int,
    routed_scaling_factor: float,
    normalize_topk_weights: bool,
    bias_space: RouterBiasSpace,
    logical_to_physical_map: torch.Tensor | None = None,
    weights_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Route one decode token using biased sigmoid scores.

    Args:
        router_logits: Contiguous FP32 logits shaped ``[1, experts]``.
        correction_bias: Contiguous FP32 selection bias shaped ``[experts]``.
        topk: Number of selected experts, at most 16.
        routed_scaling_factor: Scale applied to selected route weights.
        normalize_topk_weights: Normalize selected sigmoid scores when true.
        logical_to_physical_map: Optional contiguous INT32 mapping from logical
            router expert ids to physical expert ids.
        weights_dtype: Output dtype for routing weights.
        bias_space: Whether ``correction_bias`` is added in ``"score"`` space
            (``sigmoid(logits) + bias``) or ``"logit"`` space
            (``logits + bias``).

    Returns:
        ``(topk_weights, topk_ids)`` shaped ``[1, topk]`` with ``weights_dtype``
        and INT32 ids.
    """
    if bias_space not in ("logit", "score"):
        raise ValueError(f"bias_space must be 'logit' or 'score', got {bias_space!r}")
    experts = router_logits.shape[1] if router_logits.ndim == 2 else 0
    if (
        router_logits.shape != (1, experts)
        or router_logits.dtype != torch.float32
        or not router_logits.is_cuda
        or not router_logits.is_contiguous()
        or not 0 < topk <= min(experts, 16)
        or experts > 1024
    ):
        raise ValueError(
            "decode sigmoid top-k requires contiguous GPU FP32 logits "
            "[1, experts], experts <= 1024, and topk <= 16"
        )
    if (
        correction_bias.shape != (experts,)
        or correction_bias.dtype != torch.float32
        or correction_bias.device != router_logits.device
        or not correction_bias.is_contiguous()
    ):
        raise ValueError(
            "decode sigmoid top-k requires contiguous colocated FP32 bias [experts]"
        )
    if logical_to_physical_map is not None and (
        logical_to_physical_map.shape != (experts,)
        or logical_to_physical_map.dtype != torch.int32
        or logical_to_physical_map.device != router_logits.device
        or not logical_to_physical_map.is_contiguous()
    ):
        raise ValueError(
            "decode sigmoid top-k expert map must be contiguous colocated INT32"
        )

    topk_ids = torch.empty(
        (1, topk),
        dtype=torch.int32,
        device=router_logits.device,
    )
    topk_weights = torch.empty(
        (1, topk),
        dtype=weights_dtype,
        device=router_logits.device,
    )
    padded_experts = triton.next_power_of_2(experts)
    _decode_sigmoid_bias_topk_kernel[(1,)](
        router_logits,
        correction_bias,
        topk_ids if logical_to_physical_map is None else logical_to_physical_map,
        topk_ids,
        topk_weights,
        NUM_EXPERTS=experts,
        PADDED_EXPERTS=padded_experts,
        TOPK=topk,
        TOPK_PAD=triton.next_power_of_2(topk),
        ROUTED_SCALING_FACTOR=float(routed_scaling_factor),
        NORMALIZE_TOPK_WEIGHTS=normalize_topk_weights,
        BIAS_ON_LOGITS=bias_space == "logit",
        HAS_EXPERT_MAP=logical_to_physical_map is not None,
        num_warps=8,
        num_stages=1,
        waves_per_eu=1,
    )
    return topk_weights, topk_ids


__all__ = ["decode_sigmoid_bias_topk"]
