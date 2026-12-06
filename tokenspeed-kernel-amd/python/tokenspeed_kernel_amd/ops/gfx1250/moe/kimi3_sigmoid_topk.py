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

cdna5 = gl.amd.cdna5

__all__ = ["kimi3_sigmoid_bias_topk_gfx1250"]

_NUM_EXPERTS = 896
_TOPK = 16
_NUM_WARPS = 4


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
    row = gl.program_id(0)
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
