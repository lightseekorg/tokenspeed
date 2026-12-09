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

* router, the seam's ``y`` times the norm weight against the gate for
  every row, without the row's norm scale (the router does not wait on the
  norm), published as FP32 partials (``lg``):

  * past 16 rows, ``24 x 10`` tasks: experts ``16 b ..`` over K slice ``s``
    of 512 (task ``s * 24 + b``), one BF16 MFMA chain from zero in K order
    (``gluon_router_sqrt_softplus_topk_gemv_gfx950``'s partial);
  * up to 16 rows, ``12 x 5`` tasks: experts ``32 b ..`` over K slice ``s``
    of 1024 (task ``s * 12 + b``), the slice split over the waves (each a
    16-row MFMA chain of its K part), the waves' chains added at the end.
* topk, a task a row: the logits are the slices' partials added in slice
  order, times the row's norm scale; ``score = sqrt(softplus(logit))`` (the
  regular kernel's softplus);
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
# Up to SPLIT_ROWS rows a router task's K splits over the waves (every wave
# a 16-row MFMA of its K part), and a task covers SPLIT_BLOCK experts over
# SPLIT_SLICE of K: 60 tasks, which fit the CTAs free from the wob tasks on
# (``layer.py``).
SPLIT_ROWS = gl.constexpr(16)
SPLIT_SLICE = gl.constexpr(1024)
SPLIT_BLOCK = gl.constexpr(32)


def slice_k(rows: int) -> int:
    """K of a router task's partial."""
    return int(SPLIT_SLICE) if rows <= int(SPLIT_ROWS) else int(SLICE)


@gluon.constexpr_function
def slice_n(rows):
    """Return :func:`slice_k` at compile time.

    :func:`slice_k` at compile time (the JIT scanner refuses a call to a
    plain helper).
    """
    return int(SPLIT_SLICE) if int(rows) <= int(SPLIT_ROWS) else int(SLICE)


def router_tasks(hidden: int, rows: int) -> int:
    block = int(SPLIT_BLOCK) if rows <= int(SPLIT_ROWS) else int(BLOCK)
    return (dims.EXPERTS // block) * (hidden // slice_k(rows))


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
            router_tasks(hidden, rows),
            router,
            reads=("yp",) if rows <= int(SPLIT_ROWS) else ("yw", "yflag"),
            writes=("lg",),
        ),
        Stage("topk", rows, topk, reads=("lg", "rs"), writes=("rt",)),
    )


@aggregate
class RouterOps:
    gate_w: gl.tensor  # BF16 [384, H] the router weight, row major
    bias: gl.tensor  # FP32 [384] e_score_correction_bias


@gluon.jit
def router_stage(mb, task, ops, nops, H: gl.constexpr, STAGE: gl.constexpr):
    """Run task ``task`` of router for every row.

    Task ``task`` of router, for every row: its slice of ``bf16(y w)``
    from the seam's ``y`` (the MoE input without its norm scale, so the
    router waits on neither the norm nor xq) times the gate.
    """
    if schedule.rows(mb.plan) <= SPLIT_ROWS:
        _router_split(mb, task, ops, nops, H, STAGE)
    else:
        _router_rows(mb, task, ops, nops, H, STAGE)


@gluon.jit
def _router_split(mb, task, ops, nops, H: gl.constexpr, STAGE: gl.constexpr):
    """Run :func:`router_stage` up to 16 rows.

    :func:`router_stage` of up to 16 rows: experts ``32 b ..`` over K
    ``1024 s ..`` (task ``s * 12 + b``), the K split over the waves (a rank-3
    MFMA), the waves' chains added at the end.
    """
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    NW: gl.constexpr = gl.num_warps()
    BN: gl.constexpr = SPLIT_BLOCK
    NB: gl.constexpr = EXPERTS // BN
    KC: gl.constexpr = SPLIT_SLICE
    KW: gl.constexpr = KC // NW
    s = task // NB
    b = task % NB
    k0 = s * KC
    m3: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[NW, 1, 1],
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=m3, k_width=8)
    dot_b: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=m3, k_width=8)
    # The weight tile (wave w: K part w) issues before the poll.
    bw = gl.arange(0, NW, layout=gl.SliceLayout(1, gl.SliceLayout(2, dot_b)))
    bk = gl.arange(0, KW, layout=gl.SliceLayout(0, gl.SliceLayout(2, dot_b)))
    bn = gl.arange(0, BN, layout=gl.SliceLayout(0, gl.SliceLayout(1, dot_b)))
    w = cdna4.buffer_load(
        ops.gate_w,
        (b * BN + bn)[None, None, :] * H
        + (k0 + bw * KW)[:, None, None]
        + bk[None, :, None],
    )
    xl: gl.constexpr = gl.BlockedLayout([1, 8], [4, 16], [1, NW], [1, 0])
    xk = gl.arange(0, KC, layout=gl.SliceLayout(0, xl))
    nw = gl.load(nops.norm_w + k0 + xk).to(gl.float32)[None, :]
    RP: gl.constexpr = triton.next_power_of_2(R)
    xr = gl.arange(0, RP, layout=gl.SliceLayout(1, xl))
    # The rows' y of the slice (BF16 pairs as words, tagged).
    yw = mb.poll(
        "yp",
        (mb.row_offset(gl.minimum(xr, R - 1)) + k0 // 2)[:, None] + xk[None, :] // 2,
    )
    mb.stamp(STAGE, trace.READY)
    y = gl.where(
        (xk % 2 == 0)[None, :],
        (yw << 16).to(gl.float32, bitcast=True),
        (yw & -65536).to(gl.float32, bitcast=True),
    )
    x = (y * nw).to(gl.bfloat16)
    # Through LDS into the waves' K parts (rows past the launch's are not
    # stored: their products are not put).
    x_smem = gl.allocate_shared_memory(
        gl.bfloat16, [16, KC], gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    )
    x_smem.slice(0, RP, 0).store(x)
    gl.barrier()
    al: gl.constexpr = gl.BlockedLayout([1, 1, 8], [1, 4, 16], [NW, 1, 1], [2, 1, 0])
    a = gl.convert_layout(
        x_smem.reshape([16, NW, KW]).permute([1, 0, 2]).load(al), dot_a
    )
    acc = cdna4.mfma(a, w, gl.zeros([NW, 16, BN], gl.float32, m3))
    total = gl.sum(acc, axis=0)
    ol: gl.constexpr = gl.SliceLayout(0, m3)
    out_rows = gl.arange(0, 16, layout=gl.SliceLayout(1, ol))[:, None]
    cn = gl.arange(0, BN, layout=gl.SliceLayout(0, ol))[None, :]
    mb.put(
        "lg",
        mb.row_offset(out_rows) + s * EXPERTS + b * BN + cn,
        total,
        mask=out_rows < R,
    )
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _router_rows(mb, task, ops, nops, H: gl.constexpr, STAGE: gl.constexpr):
    """Run :func:`router_stage` past 16 rows.

    :func:`router_stage` past 16 rows: experts ``16 b ..`` over K slice
    ``s`` of 512 (task ``s * 24 + b``), wave ``w`` rows ``16 w ..``.
    """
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
    RP: gl.constexpr = triton.next_power_of_2(R)
    xr = gl.arange(0, RP, layout=gl.SliceLayout(1, xl))
    # The slice's seam tasks' flags, then the rows' y of the slice (BF16
    # pairs as words). Wave w multiplies rows 16 w .. 16 w + 15: each row's
    # MFMA chain is the regular partial's.
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    q = gl.arange(0, SLICE // seam.COLUMNS, lanes)
    mb.poll_flags("yflag", s * (SLICE // seam.COLUMNS) + q)
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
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
    x = (y * nw).to(gl.bfloat16)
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
    SPLIT: gl.constexpr = H // slice_n(schedule.rows(mb.plan))
    EP: gl.constexpr = triton.next_power_of_2(EXPERTS)
    layout: gl.constexpr = gl.BlockedLayout(
        [1, 1], [1, 64], [1, gl.num_warps()], [1, 0]
    )
    sl = gl.arange(0, triton.next_power_of_2(SPLIT), gl.SliceLayout(1, layout))
    expert2 = gl.arange(0, EP, gl.SliceLayout(0, layout))
    el: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    got, rs = mb.poll_many(
        ("lg", "rs"),
        (
            gl.minimum(sl, SPLIT - 1)[:, None] * EXPERTS
            + gl.minimum(expert2, EXPERTS - 1)[None, :],
            gl.zeros([1], gl.int32, el),
        ),
    )
    got = got.to(gl.float32, bitcast=True)
    rs = gl.max(rs.to(gl.float32, bitcast=True), axis=0)
    mb.stamp(STAGE, trace.READY)
    expert = gl.arange(0, EP, el)
    expert_mask = expert < EXPERTS
    # The slices' partials in slice order, as the regular top-k sums them.
    # A thread holds every slice of its experts: no layout change a slice.
    logits = gl.sum(gl.where(sl[:, None] == 0, got, 0.0), axis=0)
    for k in gl.static_range(1, SPLIT):
        logits += gl.sum(gl.where(sl[:, None] == k, got, 0.0), axis=0)
    logits = gl.convert_layout(logits, el) * rs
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
