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

"""Per-expert RMSNorm and weighted sum of expert routes, for gfx950.

The Gluon kernel of ``expert_norm_combine`` (Ergo's routed-expert output
norm). It follows the portable Triton kernel ``_expert_norm_combine``
(``tokenspeed_kernel/ops/moe/_triton/relu2.py``) step for step, so the two
agree bitwise:

* program ``t`` owns token ``t`` and visits its ``TOP_K`` slots in order;
* a slot whose expert is local rounds its route row to BF16, takes the mean
  square in FP32 with the reduction tree of the Triton kernel's layout (eight
  consecutive BF16 or four FP32 columns a lane, as its vectorized row load
  places them), and scales by ``rsqrt(mean + eps)`` and the expert's gain;
* the normalized row rounds to BF16 before its routing weight multiplies it,
  and the products add in slot order into the FP32 sum without FMA
  contraction.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._extern import extern_compile_options, wave_uniform_i32
from tokenspeed_kernel_amd._triton import gl, gluon, triton

__all__ = ["launch_gluon_expert_norm_combine_gfx950"]

_WAVE = 64
_NUM_WARPS = 4


def _launch_metadata(grid, kernel, args):
    """Expose the bytes a launch moves to Proton (an upper bound: every slot
    counted as local)."""
    tokens = grid[0]
    hidden, top_k = args["H"], args["TOP_K"]
    route_bytes = args["Routes"].element_size()
    return {
        "name": kernel.name,
        "bytes": tokens * top_k * hidden * (route_bytes + 4) + tokens * hidden * 4,
    }


def _row_vector(hidden: int, block: int, element_size: int) -> int:
    """Columns a lane holds in the Triton kernel's row layout.

    Triton's coalescing gives each lane a 16-byte vector of the route row,
    limited by the alignment of the row starts (the power of two dividing
    ``hidden``) and by the columns each of the four waves' lanes has.
    """
    return max(
        1,
        min(16 // element_size, hidden & -hidden, block // (_WAVE * _NUM_WARPS)),
    )


@gluon.constexpr_function
def _row_layout(vec):
    """One route row over four waves, ``vec`` consecutive columns a lane:
    the layout the Triton kernel's row load and mean-square reduction use."""
    return gl.BlockedLayout([vec], [_WAVE], [_NUM_WARPS], [0])


@gluon.constexpr_function
def _slot_layout(slots):
    """All of a token's ``slots`` ids or weights in every thread."""
    return gl.BlockedLayout([slots], [_WAVE], [_NUM_WARPS], [0])


@gluon.jit(launch_metadata=_launch_metadata)
def gluon_expert_norm_combine_gfx950(
    Routes,
    Ids,
    Weights,
    Scales,
    Out,
    EPS: gl.constexpr,
    START: gl.constexpr,
    EXPERTS: gl.constexpr,
    H: gl.constexpr,
    TOP_K: gl.constexpr,
    BLOCK: gl.constexpr,
    VEC: gl.constexpr,
    SLOTS: gl.constexpr,
):
    """Program ``t``: the FP32 weighted sum of token ``t``'s local routes.

    Route ``r = t * TOP_K + slot`` indexes a row of Routes and the matching
    entries of the flattened Ids and Weights. Experts outside
    ``[START, START + EXPERTS)`` contribute zero. Row starts advance the base
    pointers in int64; the columns within a row are 32-bit buffer offsets.
    """
    layout: gl.constexpr = _row_layout(VEC)
    token = gl.program_id(0).to(gl.int64)
    col = gl.arange(0, BLOCK, layout=layout)
    total = gl.full([BLOCK], 0, gl.float32, layout)
    # The token's ids and weights load together before its first slot, so
    # the slots do not each wait for a scalar load. Every thread holds all
    # of them; picking one is an in-register select.
    slots = gl.arange(0, SLOTS, layout=_slot_layout(SLOTS))
    ids = gl.load(Ids + token * TOP_K + slots, mask=slots < TOP_K, other=0)
    # BF16 weights widen exactly, as the FP32 product would widen them.
    coefficients = gl.load(
        Weights + token * TOP_K + slots, mask=slots < TOP_K, other=0
    ).to(gl.float32)
    for slot in gl.static_range(TOP_K):
        route = token * TOP_K + slot
        # The expert sets a buffer base, which must be provably wave-uniform.
        expert = (
            wave_uniform_i32(gl.sum(gl.where(slots == slot, ids, 0), 0).to(gl.int32))
            - START
        )
        if (expert >= 0) & (expert < EXPERTS):
            # A TP reduction can supply FP32 partial projections; the full
            # down projection rounds to BF16 before the per-expert RMSNorm.
            row = (
                gl.amd.cdna4.buffer_load(Routes + route * H, col, mask=col < H, other=0)
                .to(gl.bfloat16)
                .to(gl.float32)
            )
            gamma = gl.amd.cdna4.buffer_load(
                Scales + expert.to(gl.int64) * H, col, mask=col < H, other=0
            )
            normalized = (row * gl.rsqrt(gl.sum(row * row, 0) / H + EPS) * gamma).to(
                gl.bfloat16
            )
            # -0.0 is the exact additive identity, so the pick is exact.
            weight = gl.sum(gl.where(slots == slot, coefficients, -0.0), 0)
            total += normalized.to(gl.float32) * weight
    gl.amd.cdna4.buffer_store(total, Out + token * H, col, mask=col < H)


def launch_gluon_expert_norm_combine_gfx950(
    routes: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    scale: torch.Tensor,
    expert_start: int,
    eps: float,
) -> torch.Tensor:
    """Normalize complete expert outputs and sum their weighted contributions.

    Bit for bit the portable Triton ``triton_expert_norm_combine``.

    Args:
        routes: Contiguous BF16 or FP32 down projections [tokens * top_k, hidden].
            Completed FP32 TP sums round to BF16 before normalization.
        ids: Contiguous global int32 or int64 expert IDs [tokens, top_k].
        weights: Contiguous BF16 or FP32 routing coefficients [tokens, top_k].
        scale: Contiguous FP32 RMSNorm gains [experts, hidden]. Row zero
            corresponds to expert_start; IDs outside this table contribute zero.
        expert_start: First global expert ID represented in scale.
        eps: Term added to each route's mean square before normalization.

    Returns:
        FP32 [tokens, hidden] weighted sum over the experts represented on this
        rank.
    """
    if routes.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("expert routes must be BF16 or FP32")
    hidden = scale.size(1)
    block = triton.next_power_of_2(hidden)
    outputs = torch.empty(
        (ids.size(0), hidden), dtype=torch.float32, device=routes.device
    )
    if ids.size(0):
        gluon_expert_norm_combine_gfx950[(ids.size(0),)](
            routes,
            ids,
            weights,
            scale,
            outputs,
            EPS=eps,
            START=expert_start,
            EXPERTS=scale.size(0),
            H=hidden,
            TOP_K=ids.size(1),
            BLOCK=block,
            VEC=_row_vector(hidden, block, routes.element_size()),
            SLOTS=triton.next_power_of_2(ids.size(1)),
            num_warps=_NUM_WARPS,
            # Each product and sum rounds separately, as in the Triton kernel.
            enable_fp_fusion=False,
            **extern_compile_options(),
        )
    return outputs
