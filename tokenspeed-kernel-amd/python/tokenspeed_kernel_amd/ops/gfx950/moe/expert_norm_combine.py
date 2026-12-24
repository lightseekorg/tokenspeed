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

"""Per-expert RMSNorm and weighted sum of expert routes, for gfx950."""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._extern import extern_compile_options, wave_uniform_i32
from tokenspeed_kernel_amd._triton import gl, gluon, triton

__all__ = ["launch_gluon_expert_norm_combine_gfx950"]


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
    entries of the flattened Ids and Weights. The program visits the slots in
    order; a slot whose expert lies in ``[START, START + EXPERTS)``:

    * rounds its route row to BF16 and takes the row's mean square in FP32;
    * scales the row by ``rsqrt(mean + EPS)`` and the expert's gain from
      Scales, then rounds it to BF16;
    * multiplies it by the slot's routing weight and adds the product to the
      FP32 sum.

    Other slots contribute zero. Row starts advance the base pointers in int64;
    the columns within a row are 32-bit buffer offsets.

    The output must match ``triton_expert_norm_combine`` bit for bit, so
    ``layout`` must sum the mean square in the same order as that kernel.
    """
    NUM_WARPS: gl.constexpr = gl.num_warps()
    # One route row over the waves, VEC consecutive columns a lane; the layout
    # also fixes the order in which the mean square is summed.
    layout: gl.constexpr = gl.BlockedLayout([VEC], [64], [NUM_WARPS], [0])
    token = gl.program_id(0).to(gl.int64)
    col = gl.arange(0, BLOCK, layout=layout)
    in_row = col < H
    total = gl.full([BLOCK], 0, gl.float32, layout)
    # Every thread loads all of the token's ids and weights before its first
    # slot, so no slot waits on a scalar load; a slot picks its in registers.
    slots = gl.arange(
        0, SLOTS, layout=gl.BlockedLayout([SLOTS], [64], [NUM_WARPS], [0])
    )
    ids = gl.load(Ids + token * TOP_K + slots, mask=slots < TOP_K, other=0)
    # BF16 weights widen exactly, as the FP32 product would widen them.
    coefficients = gl.load(
        Weights + token * TOP_K + slots, mask=slots < TOP_K, other=0
    ).to(gl.float32)
    for slot in gl.static_range(TOP_K):
        route = token * TOP_K + slot
        # Range-check in the ids' own width before narrowing; the expert sets a
        # buffer base, which must be provably wave-uniform.
        local = gl.sum(gl.where(slots == slot, ids, 0), 0) - START
        expert = wave_uniform_i32(
            gl.where((local >= 0) & (local < EXPERTS), local, -1).to(gl.int32)
        )
        if expert >= 0:
            row = gl.amd.cdna4.buffer_load(
                Routes + route * H, col, mask=in_row, other=0
            )
            # Round to BF16, then compute in FP32: FP32 rows (sums of TP partial
            # projections) round as a complete BF16 projection would.
            row = row.to(gl.bfloat16).to(gl.float32)
            gamma = gl.amd.cdna4.buffer_load(
                Scales + expert.to(gl.int64) * H, col, mask=in_row, other=0
            )
            inv_rms = gl.rsqrt(gl.sum(row * row, 0) / H + EPS)
            normalized = (row * inv_rms * gamma).to(gl.bfloat16)
            # -0.0 is the exact additive identity, so the pick is exact.
            weight = gl.sum(gl.where(slots == slot, coefficients, -0.0), 0)
            total += normalized.to(gl.float32) * weight
    gl.amd.cdna4.buffer_store(total, Out + token * H, col, mask=in_row)


def launch_gluon_expert_norm_combine_gfx950(
    routes: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    scale: torch.Tensor,
    expert_start: int,
    eps: float,
) -> torch.Tensor:
    """Normalize complete expert outputs and sum their weighted contributions.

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
    tokens, hidden = ids.size(0), scale.size(1)
    outputs = torch.empty((tokens, hidden), dtype=torch.float32, device=routes.device)
    if tokens == 0:
        return outputs
    block = triton.next_power_of_2(hidden)
    num_warps = 4
    # A lane's vector: 16 bytes at most, no more than its columns, and at most
    # hidden & -hidden (largest power of 2 dividing hidden), so row starts align.
    lane_columns = max(1, block // (64 * num_warps))
    vec = min(16 // routes.element_size(), hidden & -hidden, lane_columns)
    gluon_expert_norm_combine_gfx950[(tokens,)](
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
        VEC=vec,
        SLOTS=triton.next_power_of_2(ids.size(1)),
        num_warps=num_warps,
        # Each product and sum rounds separately (no FMA contraction).
        enable_fp_fusion=False,
        **extern_compile_options(),
    )
    return outputs
