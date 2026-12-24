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

"""Single-launch softmax top-k routing for NVIDIA, PPU, gfx120x and gfx1250 GPUs."""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.moe._triton.common import _float32_to_ordered_key
from tokenspeed_kernel.platform import Platform


@triton.jit
def _softmax_topk_kernel(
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
    COMPACT_BF16: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    expert = tl.arange(0, BLOCK_EXPERTS)
    valid = expert < NUM_EXPERTS

    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()

    logits = tl.load(
        logits_ptr + token * stride_lm + expert * stride_le,
        mask=valid,
        other=-float("inf"),
    ).to(tl.float32)
    logits = tl.where(logits == 0.0, 0.0, logits)

    # Softmax preserves ordering, so route directly on logits. Packing the
    # ordered FP32 bits with the inverse expert id gives one bitonic top-k and
    # deterministic lowest-id tie breaking.
    if COMPACT_BF16:
        # A BF16 value widened to FP32 has 16 zero low bits. The ordered key
        # flips them according to the sign, so they carry no extra rank bits.
        # Use those bits for the same descending tie break as the wide path.
        ordered = _float32_to_ordered_key(logits) & 0xFFFF0000
        packed = ordered | (BLOCK_EXPERTS - expert).to(tl.uint32)
        selected = tl.topk(tl.where(valid, packed, 0).to(tl.uint32), TOPK_PAD, dim=0)
        selected_ids = BLOCK_EXPERTS - (selected & 0xFFFF).to(tl.int32)
    else:
        packed = (_float32_to_ordered_key(logits).to(tl.uint64) << 32) | (
            BLOCK_EXPERTS - expert
        ).to(tl.uint64)
        packed = tl.where(valid, packed, 0)
        selected = tl.topk(packed, TOPK_PAD, dim=0)
        selected_ids = (BLOCK_EXPERTS - (selected & 0xFFFFFFFF).to(tl.int32)).to(
            tl.int32
        )

    rank = tl.arange(0, TOPK_PAD)
    selected_mask = rank < TOPK
    selected_logits = tl.load(
        logits_ptr + token * stride_lm + selected_ids * stride_le,
        mask=selected_mask,
        other=-float("inf"),
    ).to(tl.float32)

    if RENORMALIZE:
        # softmax(all)[topk] / sum(softmax(all)[topk]) is exactly a softmax
        # over the selected logits; the full-expert denominator cancels.
        max_logit = tl.max(selected_logits, axis=0)
        numerators = tl.where(selected_mask, tl.exp(selected_logits - max_logit), 0.0)
    else:
        max_logit = tl.max(logits, axis=0)
        all_exp = tl.where(valid, tl.exp(logits - max_logit), 0.0)
        numerators = tl.where(selected_mask, tl.exp(selected_logits - max_logit), 0.0)

    denominator = tl.sum(numerators, axis=0) if RENORMALIZE else tl.sum(all_exp, axis=0)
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

    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def triton_softmax_topk(
    *,
    router_logits: torch.Tensor,
    topk: int,
    topk_indices_dtype: torch.dtype,
    renormalize: bool,
    routed_scaling_factor: float,
    enable_pdl: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse softmax, top-k selection, normalization, and route scaling.

    Args:
        router_logits: Router logits shaped ``[tokens, experts]``.
        topk: Number of experts selected per token.
        topk_indices_dtype: Integer dtype for returned expert ids.
        renormalize: Whether to normalize selected weights to sum to one.
        routed_scaling_factor: Scale applied to selected route weights.
        enable_pdl: Whether supported NVIDIA launches may use PDL.

    Returns:
        FP32 route weights and INT32 or INT64 expert ids, each shaped
        ``[tokens, topk]``.
    """
    if (
        router_logits.ndim != 2
        or not router_logits.is_cuda
        or router_logits.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or router_logits.stride(1) != 1
    ):
        raise ValueError(
            "Triton softmax-topk requires 2D CUDA FP16/BF16/FP32 logits "
            "with a contiguous expert dimension"
        )
    tokens, experts = router_logits.shape
    if not 0 < topk <= min(experts, 32):
        raise ValueError(f"topk must be in [1, min({experts}, 32)], got {topk}")
    if experts > 1024:
        raise ValueError(
            f"Triton softmax-topk supports at most 1024 experts, got {experts}"
        )
    if topk_indices_dtype not in (torch.int32, torch.int64):
        raise ValueError("topk_indices_dtype must be torch.int32 or torch.int64")

    weights = torch.empty(
        (tokens, topk), dtype=torch.float32, device=router_logits.device
    )
    ids = torch.empty(
        (tokens, topk), dtype=topk_indices_dtype, device=router_logits.device
    )
    if tokens == 0:
        return weights, ids

    block_experts = triton.next_power_of_2(experts)
    topk_pad = triton.next_power_of_2(topk)
    use_pdl = bool(enable_pdl and Platform.get().is_hopper_plus)
    if block_experts <= 256 and tokens > 256:
        num_warps = 1
    elif block_experts <= 256 and tokens > 128:
        num_warps = 2
    else:
        num_warps = 4

    # Keep the original policy for wide precision, full softmax, large
    # prefill batches and other platforms. Only small PPU router tiles use
    # the narrower ordering key. The selected weights are still FP32.
    compact_bf16 = (
        router_logits.dtype == torch.bfloat16
        and renormalize
        and topk_pad == 8
        and block_experts == 256
        and tokens <= 256
        and Platform.get().is_ppu
    )

    _softmax_topk_kernel[(tokens,)](
        router_logits,
        weights,
        ids,
        router_logits.stride(0),
        router_logits.stride(1),
        weights.stride(0),
        weights.stride(1),
        ids.stride(0),
        ids.stride(1),
        NUM_EXPERTS=experts,
        BLOCK_EXPERTS=block_experts,
        TOPK=topk,
        TOPK_PAD=topk_pad,
        RENORMALIZE=renormalize,
        ROUTED_SCALING_FACTOR=float(routed_scaling_factor),
        ENABLE_PDL=use_pdl,
        COMPACT_BF16=compact_bf16,
        num_warps=num_warps,
        num_stages=1,
        **({"launch_pdl": True} if use_pdl else {}),
    )
    return weights, ids


__all__ = ["triton_softmax_topk"]
