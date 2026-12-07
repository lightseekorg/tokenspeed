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

"""The router and the expert selection of a DeepSeek V4.1 layer, bit for bit
TokenSpeed's ``gluon_router_sqrt_softplus_topk_gfx950`` at decode.

* router, ``24 x 10`` tasks: experts ``16 b ..`` over K slice ``s`` of 512
  (task ``s * 24 + b``) for every row: one BF16 MFMA chain from zero in K
  order (``gluon_router_sqrt_softplus_topk_gemv_gfx950``'s partial),
  published as FP32 (``lg``).
* topk, a task a row: the logits are the slices' partials added in slice
  order; ``score = sqrt(softplus(logit))`` (the regular kernel's softplus);
  the top 6 of ``score + bias`` (ties to the lower expert); the weights are
  the chosen scores, renormalized and scaled by 1.5. Publishes the experts
  and the FP32 weights (``rt``: 6 experts, then 6 weights).
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import aggregate, gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.monokernel import schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (
    dims,
    moe_input,
    seam,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage, placement

cdna4 = gl.amd.cdna4

EXPERTS = gl.constexpr(dims.EXPERTS)
TOP_K = gl.constexpr(dims.TOP_K)
SCALE = gl.constexpr(dims.ROUTED_SCALE)
SLICE = gl.constexpr(512)  # K of a router partial
BLOCK = gl.constexpr(16)  # experts of a router task


def router_tasks(hidden: int) -> int:
    return (dims.EXPERTS // int(BLOCK)) * (hidden // int(SLICE))


def regions(hidden: int) -> tuple[tuple[str, int], ...]:
    return (
        ("lg", (hidden // int(SLICE)) * dims.EXPERTS),  # FP32 [slice][expert]
        ("rt", 2 * dims.TOP_K),  # experts, then FP32 weights
    )


def stages(bases: dict[str, int], rows: int, hidden: int) -> tuple[Stage, ...]:
    router, topk = placement(bases, ("router", "topk"))
    return (
        Stage(
            "router",
            router_tasks(hidden),
            router,
            reads=("rs", "yw", "yflag"),
            writes=("lg",),
        ),
        Stage("topk", rows, topk, reads=("lg",), writes=("rt",)),
    )


@aggregate
class RouterOps:
    gate_w: gl.tensor  # BF16 [384, H] the router weight, row major
    bias: gl.tensor  # FP32 [384] e_score_correction_bias


@gluon.jit
def router_stage(mb, task, ops, nops, H: gl.constexpr, STAGE: gl.constexpr):
    """Task ``task`` of router, for every row: its slice of the MoE input
    ``x = bf16(y rs w)`` from the seam's ``y`` (as xq computes it, so the
    router does not wait on xq)."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    NW: gl.constexpr = gl.num_warps()
    gl.static_assert(R <= 16 * NW, "a router task's waves hold 16 rows each")
    NB: gl.constexpr = EXPERTS // BLOCK
    s = task // NB
    b = task % NB
    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[NW, 1],
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=8)
    dot_b: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=8)
    k0 = s * SLICE
    bk = gl.arange(0, SLICE, layout=gl.SliceLayout(1, dot_b))[:, None]
    bn = b * BLOCK + gl.arange(0, BLOCK, layout=gl.SliceLayout(0, dot_b))[None, :]
    # The weight tile issues before the poll.
    w = cdna4.buffer_load(ops.gate_w, bn * H + k0 + bk)
    xl: gl.constexpr = gl.BlockedLayout([1, 8], [4, 16], [NW, 1], [1, 0])
    xk = gl.arange(0, SLICE, layout=gl.SliceLayout(0, xl))
    nw = gl.load(nops.norm_w + k0 + xk).to(gl.float32)[None, :]
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    q = gl.arange(0, SLICE // seam.COLUMNS, lanes)
    mb.poll_flags("yflag", s * (SLICE // seam.COLUMNS) + q)
    RP: gl.constexpr = triton.next_power_of_2(R)
    xr = gl.arange(0, RP, layout=gl.SliceLayout(1, xl))
    rs = mb.poll("rs", mb.row_offset(gl.minimum(xr, R - 1))).to(
        gl.float32, bitcast=True
    )
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    # The rows' y of the slice (BF16 pairs as words), then x as xq rounds it.
    # Wave w multiplies rows 16 w .. 16 w + 15: each row's MFMA chain is
    # the regular partial's.
    yw = mb.load_words(
        "yw",
        (2 * mb.row_offset(gl.minimum(xr, R - 1)) + k0 // 2)[:, None]
        + xk[None, :] // 2,
    )
    y = gl.where(
        (xk % 2 == 0)[None, :],
        (yw << 16).to(gl.float32, bitcast=True),
        (yw & -65536).to(gl.float32, bitcast=True),
    )
    x = ((y * rs[:, None]) * nw).to(gl.bfloat16)
    # Through LDS into the MFMA rows; rows past the launch's are not stored.
    x_smem = gl.allocate_shared_memory(
        gl.bfloat16, [16 * NW, SLICE], gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    )
    x_smem.slice(0, RP, 0).store(x)
    gl.barrier()
    a = x_smem.load(dot_a)
    acc = cdna4.mfma(a, w, gl.zeros([16 * NW, BLOCK], gl.float32, mfma))
    out_rows = gl.arange(0, 16 * NW, layout=gl.SliceLayout(1, mfma))[:, None]
    cn = gl.arange(0, BLOCK, layout=gl.SliceLayout(0, mfma))[None, :]
    mb.put(
        "lg",
        mb.row_offset(out_rows) + s * EXPERTS + b * BLOCK + cn,
        acc,
        mask=out_rows < R,
    )
    mb.stamp(STAGE, trace.END)


@gluon.jit
def topk_stage(mb, ops, H: gl.constexpr, STAGE: gl.constexpr):
    """The topk task of the row that ``mb`` views (one wave works)."""
    mb.stamp(STAGE, trace.START)
    SPLIT: gl.constexpr = H // SLICE
    EP: gl.constexpr = triton.next_power_of_2(EXPERTS)
    layout: gl.constexpr = gl.BlockedLayout(
        [1, 1], [1, 64], [1, gl.num_warps()], [1, 0]
    )
    sl = gl.arange(0, triton.next_power_of_2(SPLIT), gl.SliceLayout(1, layout))
    expert2 = gl.arange(0, EP, gl.SliceLayout(0, layout))
    got = mb.poll(
        "lg",
        gl.minimum(sl, SPLIT - 1)[:, None] * EXPERTS
        + gl.minimum(expert2, EXPERTS - 1)[None, :],
    ).to(gl.float32, bitcast=True)
    mb.stamp(STAGE, trace.READY)
    el: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    expert = gl.arange(0, EP, el)
    expert_mask = expert < EXPERTS
    # The slices' partials in slice order, as the regular top-k sums them.
    logits = gl.convert_layout(gl.sum(gl.where(sl[:, None] == 0, got, 0.0), axis=0), el)
    for k in gl.static_range(1, SPLIT):
        logits += gl.convert_layout(
            gl.sum(gl.where(sl[:, None] == k, got, 0.0), axis=0), el
        )
    exp_neg_abs = gl.exp(-gl.abs(logits))
    log1p_series = exp_neg_abs * (
        1.0
        + exp_neg_abs
        * (-0.5 + exp_neg_abs * (1.0 / 3.0 + exp_neg_abs * (-0.25 + exp_neg_abs * 0.2)))
    )
    log1p_exp = gl.where(
        exp_neg_abs < 0.01831563888873418,
        log1p_series,
        gl.log(1.0 + exp_neg_abs),
    )
    stable_softplus = gl.maximum(logits, 0.0) + log1p_exp
    softplus = gl.where(logits > 20.0, logits, stable_softplus)
    scores = gl.sqrt(softplus)
    bias = gl.load(ops.bias + expert, mask=expert_mask, other=0.0)
    choice = gl.where(expert_mask, scores + bias, -float("inf"))
    sentinel = gl.full([EP], EXPERTS, gl.int32, el)
    TKP: gl.constexpr = 8
    topk_lane = gl.arange(0, TKP, el)
    selected_ids = gl.zeros([TKP], gl.int32, el)
    selected_weights = gl.zeros([TKP], gl.float32, el)
    for rank in gl.static_range(TOP_K):
        maximum = gl.max(choice, axis=0)
        selected_id = gl.min(
            gl.where((choice == maximum) & expert_mask, expert, sentinel), axis=0
        )
        weight = gl.sum(gl.where(expert == selected_id, scores, 0.0), axis=0)
        selected_ids = gl.where(topk_lane == rank, selected_id, selected_ids)
        selected_weights = gl.where(topk_lane == rank, weight, selected_weights)
        choice = gl.where(expert == selected_id, -float("inf"), choice)
    denominator = gl.sum(selected_weights, axis=0)
    denominator = gl.maximum(denominator, 1.1754943508222875e-38)
    selected_weights = selected_weights / denominator
    selected_weights = selected_weights * SCALE
    live = topk_lane < TOP_K
    mb.put("rt", topk_lane, selected_ids, mask=live)
    mb.put("rt", TOP_K + topk_lane, selected_weights, mask=live)
    mb.stamp(STAGE, trace.END)
