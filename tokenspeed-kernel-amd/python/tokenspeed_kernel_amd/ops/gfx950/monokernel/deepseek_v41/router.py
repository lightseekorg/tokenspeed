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
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (
    dims,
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


def router_tasks(hidden: int, rows: int, n_experts: int = dims.EXPERTS) -> int:
    block = int(SPLIT_BLOCK) if rows <= int(SPLIT_ROWS) else int(BLOCK)
    return (n_experts // block) * (hidden // slice_k(rows))


def regions(
    hidden: int, n_experts: int = dims.EXPERTS, top_k: int = dims.TOP_K
) -> tuple[tuple[str, int], ...]:
    return (
        ("lg", (hidden // int(SLICE)) * n_experts),  # FP32 [slice][expert]
        ("rt", 2 * top_k),  # experts, then FP32 weights
        ("rtp", 2 * top_k),  # rt from the row's owner (token parallel)
    )


PEERS = ("rtp",)


@gluon.constexpr_function
def rt_region(plan):
    """The routes' region: from the rows' owners in a token-parallel
    launch."""
    return "rtp" if plan.plan.token_parallel else "rt"


def stages(
    bases: dict[str, int], rows: int, hidden: int, n_experts: int = dims.EXPERTS
) -> tuple[Stage, ...]:
    router, topk = placement(bases, ("router", "topk"))
    return (
        Stage(
            "router",
            router_tasks(hidden, rows, n_experts),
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
    if _wow_cleared(mb.plan):
        # woa's zero-sentinel output (wowz), a slice a task: the seam's y
        # that this task polled waited for every wob task, and each wob task
        # polled wowz first.
        ZW: gl.constexpr = schedule.rows(mb.plan) * _wow_row_words(mb.plan)
        TASKS: gl.constexpr = schedule.stage_tasks(mb.plan, "router")
        CH: gl.constexpr = (ZW + TASKS - 1) // TASKS
        zl: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
        zi = gl.arange(0, triton.next_power_of_2(CH), zl)
        mb.rearm_zs("wowz", task * CH + zi, mask=(zi < CH) & (task * CH + zi < ZW))


@gluon.constexpr_function
def _wow_cleared(plan):
    """Whether router zeroes woa's zero-sentinel output (``wowz``)."""
    p = plan.plan
    return p.has_stage("router") and "wowz" in p.stage("router").clears


@gluon.constexpr_function
def _wow_row_words(plan):
    """Words of a row in ``wowz`` (8 rows, ``head.zs_fixed``)."""
    return dict(plan.plan.fixed)["wowz"] * 2 // 8


@gluon.jit
def _router_split(mb, task, ops, nops, H: gl.constexpr, STAGE: gl.constexpr):
    """Run :func:`router_stage` up to 16 rows.

    :func:`router_stage` of up to 16 rows: experts ``32 b ..`` over K
    ``1024 s ..`` (task ``s * 12 + b``), the K split over the waves (a rank-3
    MFMA), the waves' chains added at the end.
    """
    EXPERTS: gl.constexpr = schedule.dims(mb.plan).experts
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
    # The layout of the polled pairs joined (a lane's words' halves next to
    # each other): no conversion past the poll.
    xl: gl.constexpr = gl.BlockedLayout([1, 2], [4, 16], [1, NW], [1, 0])
    xk = gl.arange(0, KC, layout=gl.SliceLayout(0, xl))
    nw = gl.load(nops.norm_w + k0 + xk).to(gl.float32)[None, :]
    RP: gl.constexpr = triton.next_power_of_2(R)
    # The rows' y of the slice (BF16 pairs as words, tagged): a pair a lane.
    pl: gl.constexpr = gl.BlockedLayout([1, 1], [4, 16], [1, NW], [1, 0])
    pr = gl.arange(0, RP, layout=gl.SliceLayout(1, pl))
    pk = gl.arange(0, KC // 2, layout=gl.SliceLayout(0, pl))
    yw = mb.poll(
        "yp",
        (mb.row_offset(gl.minimum(pr, R - 1)) + k0 // 2)[:, None] + pk[None, :],
    )
    mb.stamp(STAGE, trace.READY)
    y = gl.convert_layout(
        gl.reshape(
            gl.join(
                (yw << 16).to(gl.float32, bitcast=True),
                (yw & -65536).to(gl.float32, bitcast=True),
            ),
            [RP, KC],
        ),
        xl,
    )
    x = (y * nw).to(gl.bfloat16)
    # Through LDS into the waves' K parts (rows past the launch's are not
    # stored: their products are not put).
    x_smem = gl.allocate_shared_memory(
        gl.bfloat16, [16, KC], gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    )
    x_smem.slice(0, RP, 0).store(x)
    gl.barrier()
    a = x_smem.reshape([16, NW, KW]).permute([1, 0, 2]).load(dot_a)
    acc = cdna4.mfma(a, w, gl.zeros([NW, 16, BN], gl.float32, m3))
    # The waves' K parts add through LDS (one barrier), a lane an expert of a
    # row, as a pairwise tree; the products put from there.
    p_smem = gl.allocate_shared_memory(
        gl.float32, [NW, 16, BN], gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
    )
    p_smem.store(acc)
    gl.barrier()
    rl: gl.constexpr = gl.BlockedLayout([1, 1, NW], [16, 4, 1], [1, NW, 1], [2, 1, 0])
    p = p_smem.permute([1, 2, 0]).load(rl)
    lo, hi = gl.split(gl.reshape(p, [16, BN, NW // 2, 2]))
    lo, hi = gl.split(gl.reshape(lo + hi, [16, BN, NW // 4, 2]))
    lo, hi = gl.split(lo + hi)
    ol: gl.constexpr = gl.SliceLayout(2, rl)
    total = gl.convert_layout(lo + hi, ol)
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
    EXPERTS: gl.constexpr = schedule.dims(mb.plan).experts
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


@gluon.constexpr_function
def _head_splits(splits):
    return 1 << (int(splits).bit_length() - 1)


@gluon.constexpr_function
def _first_lane_asm(outputs, inputs):
    (first,), (lane,) = outputs
    (key,), (top,) = inputs
    return "\n".join(
        [
            f"v_cmp_eq_u32 vcc, {key}, {top}",
            f"s_ff1_i32_b64 {lane}, vcc",
            f"v_mov_b32 {first}, {lane}",
        ]
    )


@gluon.constexpr_function
def _first_pick_asm(outputs, inputs):
    (lane,), (pick,) = outputs
    (key,), (top,), (ids,) = inputs
    # An SGPR that a VALU wrote (the top, the pick) needs 2 wait states
    # before a VALU reads it.
    return "\n".join(
        [
            "s_nop 1",
            f"v_cmp_eq_u32 vcc, {top}, {key}",
            f"s_ff1_i32_b64 {lane}, vcc",
            f"v_readlane_b32 {pick}, {ids}, {lane}",
            "s_nop 1",
        ]
    )


@gluon.jit
def topk_stage(mb, ops, H: gl.constexpr, STAGE: gl.constexpr):
    """The topk task of the row that ``mb`` views (a wave a group of 64
    experts, then every wave the top-k of the groups' picks)."""
    EXPERTS: gl.constexpr = schedule.dims(mb.plan).experts
    TOP_K: gl.constexpr = schedule.dims(mb.plan).top_k
    mb.stamp(STAGE, trace.START)
    SPLIT: gl.constexpr = H // slice_n(schedule.rows(mb.plan))
    EP: gl.constexpr = triton.next_power_of_2(EXPERTS)
    layout: gl.constexpr = gl.BlockedLayout(
        [1, 1], [1, 64], [1, gl.num_warps()], [1, 0]
    )
    expert2 = gl.arange(0, EP, gl.SliceLayout(0, layout))
    NW: gl.constexpr = gl.num_warps()
    # Groups of 64 experts (the target's 384: 8; the draft's 128: 2).
    NG: gl.constexpr = EP // 64
    gl.static_assert(EP >= 64 and NG <= NW, "a group of 64 experts a wave")
    el: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    # Expert 64 w + l on wave w's lane l (the poll's layout): each wave
    # selects its group's top TOP_K, then every wave the top TOP_K of those.
    w2: gl.constexpr = gl.BlockedLayout([1, 1], [1, 64], [NW, 1], [1, 0])
    ew = gl.arange(0, NG, gl.SliceLayout(1, w2))[:, None]
    el2 = gl.arange(0, 64, gl.SliceLayout(0, w2))[None, :]
    expert = ew * 64 + el2
    expert_mask = expert < EXPERTS
    # The bias loads before the poll (it does not wait for it).
    bias = gl.load(ops.bias + expert, mask=expert_mask, other=0.0)
    SA: gl.constexpr = _head_splits(SPLIT)
    SB: gl.constexpr = triton.next_power_of_2(max(SPLIT - SA, 1))
    sa = gl.arange(0, SA, gl.SliceLayout(1, layout))
    sb = SA + gl.arange(0, SB, gl.SliceLayout(1, layout))
    ecol = gl.minimum(expert2, EXPERTS - 1)[None, :]
    hl = gl.arange(0, 64 * NW, mailbox.lane_layout(NW))
    spin = ((hl // 64 * 64) % EP < EXPERTS).to(gl.int32)
    if SPLIT > SA:
        got, rs, tail = mb.poll_many_waves(
            ("lg", "rs", "lg"),
            (
                sa[:, None] * EXPERTS + ecol,
                gl.zeros([1], gl.int32, el),
                gl.minimum(sb, SPLIT - 1)[:, None] * EXPERTS + ecol,
            ),
            spin,
        )
        tail = tail.to(gl.float32, bitcast=True)
    else:
        got, rs = mb.poll_many_waves(
            ("lg", "rs"),
            (sa[:, None] * EXPERTS + ecol, gl.zeros([1], gl.int32, el)),
            spin,
        )
    got = got.to(gl.float32, bitcast=True)
    rs = gl.max(rs.to(gl.float32, bitcast=True), axis=0)
    mb.stamp(STAGE, trace.READY)
    # The slices' partials in slice order, as the regular top-k sums them.
    # A thread holds every slice of its experts: no layout change a slice.
    logits = gl.sum(gl.where(sa[:, None] == 0, got, 0.0), axis=0)
    for k in gl.static_range(1, SPLIT):
        if k < SA:
            logits += gl.sum(gl.where(sa[:, None] == k, got, 0.0), axis=0)
        else:
            logits += gl.sum(gl.where(sb[:, None] == k, tail, 0.0), axis=0)
    logits = gl.convert_layout(gl.reshape(logits, [NG, 64]), w2) * rs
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
    choice = gl.where(expert_mask, scores + bias, -float("inf"))
    # One max a round: the key orders by choice (its bits made signed-ordered),
    # then by the lower expert.
    bits = choice.to(gl.int32, bitcast=True)
    ordered = bits ^ ((bits >> 31) & 0x7FFFFFFF)
    # A round in 32-bit reductions: the highest choice (its bits made
    # signed-ordered), then the lowest expert of it (a 64-bit key's max
    # shuffled each half through LDS).
    TKP: gl.constexpr = 8
    sl1: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    sl2: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    cm_smem = gl.allocate_shared_memory(gl.int32, [NG, TKP], sl2)
    ce_smem = gl.allocate_shared_memory(gl.int32, [NG, TKP], sl2)
    sc_smem = gl.allocate_shared_memory(gl.float32, [EP], sl1)
    sc_smem.store(gl.reshape(scores, [EP]))
    lowest = -2147483647 - 1
    group = gl.arange(0, NG, gl.SliceLayout(1, w2))
    for rank in gl.static_range(TKP):
        if rank < TOP_K:
            wmax = gl.max(ordered, axis=1)
            first, _ = gl.inline_asm(
                _first_lane_asm,
                ("=v", "=&s", "v", "v,~{vcc},~{scc}"),
                [ordered, wmax],
                [wmax.type, gl.int32],
            )
            wexp = group * 64 + first
            ordered = gl.where(el2 == first[:, None], lowest, ordered)
        else:
            wmax = gl.full([NG], lowest, gl.int32, gl.SliceLayout(1, w2))
            wexp = gl.full([NG], EP, gl.int32, gl.SliceLayout(1, w2))
        cm_smem.slice(rank, 1, 1).store(wmax[:, None])
        ce_smem.slice(rank, 1, 1).store(wexp[:, None])
    gl.barrier()
    fl: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    # Group-major: among equal keys the lanes run in expert order.
    cm = cm_smem.reinterpret(gl.int32, [NG * TKP], sl1).load(fl)
    ce = ce_smem.reinterpret(gl.int32, [NG * TKP], sl1).load(fl)
    cl = gl.arange(0, NG * TKP, fl)
    topk_lane = gl.arange(0, TKP, el)
    selected_ids = gl.zeros([TKP], gl.int32, el)
    for rank in gl.static_range(TOP_K):
        kmax = gl.max(cm, axis=0)
        first, selected_id = gl.inline_asm(
            _first_pick_asm,
            ("=&s", "=&s", "v", "s", "v,~{vcc},~{scc}"),
            [cm, kmax, ce],
            [gl.int32, gl.int32],
        )
        selected_ids = gl.where(topk_lane == rank, selected_id, selected_ids)
        cm = gl.where(cl == first, lowest, cm)
    selected_weights = gl.where(
        topk_lane < TOP_K,
        sc_smem.gather(gl.minimum(selected_ids, EP - 1), axis=0),
        0.0,
    )
    denominator = gl.sum(selected_weights, axis=0)
    denominator = gl.maximum(denominator, 1.1754943508222875e-38)
    selected_weights = selected_weights / denominator
    selected_weights = selected_weights * SCALE
    live = topk_lane < TOP_K
    if schedule.token_parallel(mb.plan):
        # The row's owner (this rank) puts its routes on every rank.
        for p in gl.static_range(schedule.world(mb.plan)):
            mb.put_peer("rtp", p, topk_lane, selected_ids, mask=live)
            mb.put_peer("rtp", p, TOP_K + topk_lane, selected_weights, mask=live)
    else:
        mb.put("rt", topk_lane, selected_ids, mask=live)
        mb.put("rt", TOP_K + topk_lane, selected_weights, mask=live)
    mb.stamp(STAGE, trace.END)
