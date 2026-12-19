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

"""Exact BF16-MFMA execution from compact block-scaled FP8 expert weights."""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd.ops.gfx950.moe.fp16.moe_align_device import (
    moe_align_block_size_device,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.fp16.stage1_kernel import (
    invoke_stage1,
    launch_gluon_fp8_channel_stage1_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.fp16.stage2_kernel import invoke_stage2

# The route aligner packs a route's top-k slot into the high byte of a signed
# int32 and its token into the low three.
MAX_TOP_K = 128
_MAX_TOKENS = 2**24 - 1
# Stages 1 and 2 gather token states and activations by 32-bit byte offsets,
_MAX_GATHER_BYTES = 2**31 - 1
# and address a weight within its expert by 32-bit offsets, in either layout.
_MAX_EXPERT_BYTES = 2**31 - 1
# The route aligner compiles a sorter per power-of-two bucket of routed slots.
# Batches under this many routes share its sorter, so a server that decodes
# small batches eagerly compiles none of its own for them.
_MIN_ROUTE_BUCKET = 128


def _select_route_block_size(num_tokens: int, topk: int, num_experts: int) -> int:
    """Choose the routed-row tile from the average rows per expert."""
    routed_rows = num_tokens * topk
    if routed_rows < 2 * num_experts:
        return 16
    if routed_rows < 8 * num_experts:
        return 32
    return 64


def gluon_fp8_block_exact_mfma_moe(
    hidden_states: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    expert_start: int = 0,
    expert_parallel: bool = False,
    *,
    packed_n16k32: bool,
) -> torch.Tensor:
    """Apply block-FP8 experts with BF16-rounded weights and BF16 MFMA.

    Compact weights are dequantized into LDS, preserving the arithmetic of
    materialized BF16 experts while avoiding their extra HBM traffic. A route
    whose expert ID is outside this rank's experts adds zero. Batches past
    the kernels' 32-bit gather offsets run as several launches; an expert
    whose gate/up weight is past their 32-bit weight offsets is refused.

    Args:
        hidden_states: BF16 token states ``[tokens, hidden]``.
        w13: Block-scaled FP8 gate/up expert weights.
        w2: Block-scaled FP8 down expert weights.
        w13_scale: FP32 inverse scales for 128x128 blocks of ``w13``.
        w2_scale: FP32 inverse scales for 128x128 blocks of ``w2``.
        topk_ids: Routed expert IDs ``[tokens, top_k]``, ``top_k`` at most
            :data:`MAX_TOP_K`.
        topk_weights: Route weights ``[tokens, top_k]``.
        expert_start: First global expert ID owned by this rank.
        expert_parallel: Whether routes span experts on multiple ranks.
        packed_n16k32: Whether ``w13`` and ``w2`` are packed into N16/K32
            tiles (``weight_preprocess.pack_fp8_weight_n16k32``).

    Returns:
        Finalized BF16 states ``[tokens, hidden]``.
    """
    fp8_dtypes = (torch.float8_e4m3fn, torch.float8_e4m3fnuz)
    assert hidden_states.dtype == torch.bfloat16
    assert w13.dtype in fp8_dtypes and w2.dtype in fp8_dtypes
    assert w13_scale.dtype == torch.float32 and w2_scale.dtype == torch.float32
    num_tokens, hidden_size = hidden_states.shape
    num_experts, twice_intermediate, weight_hidden = w13.shape
    intermediate_size = twice_intermediate // 2
    assert weight_hidden == hidden_size
    assert w2.shape == (num_experts, hidden_size, intermediate_size)
    assert w13_scale.shape == (
        num_experts,
        twice_intermediate // 128,
        hidden_size // 128,
    )
    assert w2_scale.shape == (
        num_experts,
        hidden_size // 128,
        intermediate_size // 128,
    )
    if twice_intermediate * hidden_size > _MAX_EXPERT_BYTES:
        raise ValueError(
            "exact MFMA addresses an expert's weights by 32-bit offsets; a "
            f"{twice_intermediate} x {hidden_size} gate/up weight is past them"
        )
    top_k = topk_ids.shape[1]
    if top_k > MAX_TOP_K:
        raise ValueError(
            f"exact MFMA takes at most top-{MAX_TOP_K} routes, got {top_k}"
        )
    max_tokens = min(
        _MAX_TOKENS,
        _MAX_GATHER_BYTES // (2 * max(hidden_size, top_k * intermediate_size)),
    )
    if num_tokens > max_tokens:
        return torch.cat(
            [
                gluon_fp8_block_exact_mfma_moe(
                    hidden_states[start : start + max_tokens],
                    w13,
                    w2,
                    w13_scale,
                    w2_scale,
                    topk_ids[start : start + max_tokens],
                    topk_weights[start : start + max_tokens],
                    expert_start,
                    expert_parallel,
                    packed_n16k32=packed_n16k32,
                )
                for start in range(0, num_tokens, max_tokens)
            ]
        )
    topk_ids = topk_ids.to(torch.int32).contiguous()
    topk_weights = topk_weights.to(torch.float32)
    block_m = (
        64
        if expert_parallel
        else _select_route_block_size(num_tokens, topk_ids.shape[1], num_experts)
    )
    sorted_ids, sorted_experts, sorted_weights, num_valid = moe_align_block_size_device(
        topk_ids,
        topk_weights,
        num_experts,
        block_m,
        expert_start=expert_start,
        min_route_bucket=_MIN_ROUTE_BUCKET,
    )
    intermediate = torch.empty(
        (num_tokens * topk_ids.shape[1], intermediate_size),
        dtype=torch.bfloat16,
        device=hidden_states.device,
    )
    invoke_stage1(
        hidden_states,
        w13,
        sorted_ids,
        sorted_experts,
        num_valid,
        intermediate,
        topk_ids.shape[1],
        BLOCK_M=block_m,
        BLOCK_N=64 if block_m == 16 else 128,
        num_xcds=1 if block_m == 16 else 8,
        group_size_m=4 if block_m == 16 else 8,
        split_k=1,
        w1_scale=w13_scale,
        packed_n16k32=packed_n16k32,
    )
    output_factory = torch.zeros if expert_parallel else torch.empty
    output = output_factory(
        (num_tokens, hidden_size), dtype=torch.bfloat16, device=hidden_states.device
    )
    invoke_stage2(
        intermediate,
        w2,
        sorted_ids,
        sorted_experts,
        sorted_weights,
        num_valid,
        output,
        topk_ids.shape[1],
        BLOCK_M=block_m,
        BLOCK_N=64 if block_m == 16 else 128,
        BLOCK_K=128 if block_m == 16 else 64,
        expert_parallel=expert_parallel,
        w2_scale=w2_scale,
        packed_n16k32=packed_n16k32,
        route_ids=topk_ids,
        expert_start=expert_start,
    )
    return output


def prepare_gluon_fp8_channel_gfx950(
    token_codes,
    token_scales,
    w13,
    channel_scales,
    topk_ids,
    topk_weights,
):
    """Group routes and run channel-FP8 FC1 with the existing BF16 pipeline.

    Return BF16 activation plus device routing buffers, so the caller can apply
    its precision-specific route quantizer before launching the down stage.
    This path never selects split-K, warp decode or materialized BF16 weights.
    """
    tokens, _ = token_codes.shape
    experts, twice_intermediate, _ = w13.shape
    topk = topk_ids.shape[1]
    block_m = _select_route_block_size(tokens, topk, experts)
    routing = moe_align_block_size_device(
        topk_ids.to(torch.int32),
        topk_weights,
        experts,
        block_m,
        expert_start=0,
    )
    sorted_ids, sorted_experts, _, num_valid = routing
    activated = torch.zeros(
        (tokens * topk, twice_intermediate // 2),
        dtype=torch.bfloat16,
        device=token_codes.device,
    )
    launch_gluon_fp8_channel_stage1_gfx950(
        token_codes,
        w13,
        token_scales,
        channel_scales,
        sorted_ids,
        sorted_experts,
        num_valid,
        activated,
        topk,
        block_m=block_m,
    )
    return activated, routing, block_m
