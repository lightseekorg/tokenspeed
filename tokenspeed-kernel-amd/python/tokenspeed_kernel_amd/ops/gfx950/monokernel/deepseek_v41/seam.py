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

"""The FFN seam of a DeepSeek V4.1 layer: the attention output's all-reduce,
the attention sublayer's hyper-connection post, the FFN sublayer's mixes and
its input collapse (TokenSpeed ``_v41_hc_post_pre`` on gfx950).

A row's attention output ``a`` is the TP ranks' partials of ``wo_b``. With
``A = sum_rank a`` (FP32 in rank order 0, 1, .., rounded once to BF16, the
regular all-reduce's fold) the stages compute:

* ``res'[o] = bf16(post[o] A + sum_i comb[i, o] res[i])``: ``mhc_post``'s
  ``post * x`` and then one FMA a input stream in stream order;
* ``y = bf16(sum_s pre[s] res'[s])``, the FFN input before its norm
  (``mhc_apply_pre``, which rounds the collapse to BF16 before the norm);
* the 24 mixes ``fn . flat(res')`` and ``sum flat(res')^2``, for the FFN
  sublayer's pre / post / comb (``mhc_mixes``: the same sigmoid, softmax
  and Sinkhorn steps, the hardware reciprocal in the Sinkhorn divisions).

Stages:

* aput, 160 tasks (32 columns each, every row): this rank's partial of its
  columns as plain words to every rank's copy of ``apart``, one flag a task.
* seam, 160 tasks (32 columns, every row): polls the four ranks' flags of
  its columns, folds them, applies the post, stores ``res'`` (an output of
  the launch), publishes ``y`` as words under one flag, and puts its
  partial sums of ``y^2``, the 24 mixes and ``res'^2`` (``sp``).
* mix, a task a row: sums the 160 partials in task order and writes the
  FFN sublayer's pre / post / comb mixes (outputs of the launch, read by the
  next layer only).

The MoE input's norm (``rsqrt(mean(y^2) + eps)``) is the partials' sum in
task order; each consumer of ``y`` (``moe_input.py``) sums them itself.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._extern import arithmetic_fence
from tokenspeed_kernel_amd._triton import aggregate, gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.monokernel import schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import dims
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage, placement

cdna4 = gl.amd.cdna4

HC = gl.constexpr(dims.HC)
MIXES = gl.constexpr(dims.MIXES)

COLUMNS = gl.constexpr(32)  # columns of a seam task
# Partial sums a seam task puts a row: y^2, the 24 mixes, then res'^2.
SP = gl.constexpr(2 + MIXES)
SINKHORN_ITERS = gl.constexpr(20)


def tasks(hidden: int) -> int:
    """Seam (and aput) tasks of a hidden row."""
    return hidden // int(COLUMNS)


def regions(hidden: int) -> tuple[tuple[str, int], ...]:
    t = tasks(hidden)
    return (
        # [source rank][H / 2 words] of BF16 partials a row (words)
        ("apart", 4 * hidden // 4),
        ("aflag", 4 * t),  # row 0: flag of rank r's task t at r * tasks + t
        ("yw", hidden // 4),  # y as BF16 words a row
        ("yflag", t),  # row 0: a flag a seam task
        ("sp", t * int(SP)),  # [task][SP] FP32 partial sums a row
    )


PEERS = ("apart", "aflag")
FLAGS = ("aflag",)


def stages(bases: dict[str, int], rows: int, hidden: int) -> tuple[Stage, ...]:
    aput, seam, mix = placement(bases, ("aput", "seam", "mix"))
    t = tasks(hidden)
    return (
        Stage("aput", t, aput, writes=("apart", "aflag")),
        Stage(
            "seam",
            t,
            seam,
            reads=("apart", "aflag"),
            writes=("yw", "yflag", "sp"),
        ),
        Stage("mix", rows, mix, reads=("sp",)),
    )


@aggregate
class SeamOps:
    """The seam's operands (global memory)."""

    attn_part: gl.tensor  # int32 words of this rank's BF16 partial [R, H / 2]
    res: gl.tensor  # BF16 residual [R, 4, H]
    post: gl.tensor  # FP32 [R, 4] the attention sublayer's post
    comb: gl.tensor  # FP32 [R, 4, 4] its comb, [input stream, output stream]
    pre: gl.tensor  # FP32 [R, 4] its pre (the FFN input's collapse)
    fn: gl.tensor  # FP32 [24, 4 H] the FFN mixes' projection
    hc_scale: gl.tensor  # FP32 [3]
    hc_base: gl.tensor  # FP32 [24]
    res_out: gl.tensor  # BF16 [R, 4, H] res'
    pre_out: gl.tensor  # FP32 [R, 4]
    post_out: gl.tensor  # FP32 [R, 4]
    comb_out: gl.tensor  # FP32 [R, 4, 4]


@gluon.constexpr_function
def _cols_layout(num_warps):
    """``[RP, 32]``: 8 consecutive columns a lane, 4 lanes a row."""
    return gl.BlockedLayout([1, 8], [16, 4], [num_warps, 1], [1, 0])


@gluon.constexpr_function
def _mix_layout(num_warps):
    """``[RP, 32 partials, 32 columns]`` for the mixes' broadcast products."""
    return gl.BlockedLayout([1, 1, 8], [1, 16, 4], [num_warps, 1, 1], [2, 1, 0])


@gluon.constexpr_function
def _words_layout(num_warps):
    """``[RP, 16]`` words: 4 consecutive words (8 columns) a lane."""
    return gl.BlockedLayout([1, 4], [16, 4], [num_warps, 1], [1, 0])


@gluon.jit
def _words_to_cols(words):
    """BF16 pair words ``[RP, 16]`` as FP32 ``[RP, 32]`` in column order."""
    lo = (words << 16).to(gl.float32, bitcast=True)
    hi = (words & -65536).to(gl.float32, bitcast=True)
    RP: gl.constexpr = words.shape[0]
    cols = gl.reshape(gl.join(lo, hi), [RP, 32])
    return gl.convert_layout(cols, _cols_layout(gl.num_warps()))


@gluon.jit
def _cols_to_words(values):
    """FP32 ``[RP, 32]`` rounded to BF16, as pair words ``[RP, 16]``."""
    RP: gl.constexpr = values.shape[0]
    pairs: gl.constexpr = gl.BlockedLayout(
        [1, 1, 2], [16, 4, 1], [gl.num_warps(), 1, 1], [2, 1, 0]
    )
    v = gl.convert_layout(gl.reshape(values.to(gl.bfloat16), [RP, 16, 2]), pairs)
    lo, hi = gl.split(v)
    word = lo.to(gl.int16, bitcast=True).to(gl.int32) & 0xFFFF
    word = word | (hi.to(gl.int16, bitcast=True).to(gl.int32) << 16)
    return gl.convert_layout(word, _words_layout(gl.num_warps()))


@gluon.jit
def aput_stage(mb, task, ops, H: gl.constexpr, RANK: gl.constexpr, STAGE: gl.constexpr):
    """Task ``task`` of aput: words ``16 task ..`` of every row's partial to
    every rank's ``apart`` (source ``RANK``), then flag ``RANK * tasks +
    task`` of ``aflag`` on every rank."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    RP: gl.constexpr = triton.next_power_of_2(R)
    W: gl.constexpr = schedule.world(mb.plan)
    T: gl.constexpr = H // COLUMNS
    layout: gl.constexpr = _words_layout(gl.num_warps())
    r = gl.arange(0, RP, gl.SliceLayout(1, layout))
    c = gl.arange(0, 16, gl.SliceLayout(0, layout))
    live = (r < R)[:, None]
    words = cdna4.buffer_load(
        ops.attn_part, (r * (H // 2))[:, None] + (task * 16 + c)[None, :], mask=live
    )
    index = (2 * mb.row_offset(r) + RANK * (H // 2))[:, None] + (task * 16 + c)[None, :]
    for p in gl.static_range(W):
        mb.store_words_peer("apart", p, index, words, mask=live)
    mb.raise_flag_peers("aflag", RANK * T + task)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def seam_stage(mb, task, ops, H: gl.constexpr, STAGE: gl.constexpr):
    """Task ``task`` of seam: columns ``32 task ..`` of every row."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    RP: gl.constexpr = triton.next_power_of_2(R)
    W: gl.constexpr = schedule.world(mb.plan)
    T: gl.constexpr = H // COLUMNS
    cl: gl.constexpr = _cols_layout(gl.num_warps())
    r = gl.arange(0, RP, gl.SliceLayout(1, cl))
    c = task * COLUMNS + gl.arange(0, COLUMNS, gl.SliceLayout(0, cl))
    live = (r < R)[:, None]
    # The inputs of global memory load first: the residual streams, the
    # mixes and the FFN mixes' weights of these columns.
    res = ()
    for s in gl.static_range(HC):
        res += (
            cdna4.buffer_load(
                ops.res, (r * (HC * H) + s * H)[:, None] + c[None, :], mask=live
            ).to(gl.float32),
        )
    rc = gl.minimum(r, R - 1)
    post = ()
    pre = ()
    for s in gl.static_range(HC):
        post += (gl.load(ops.post + rc * HC + s)[:, None],)
        pre += (gl.load(ops.pre + rc * HC + s)[:, None],)
    comb = ()
    for k in gl.static_range(HC * HC):
        comb += (gl.load(ops.comb + rc * (HC * HC) + k)[:, None],)
    # The mixes' weights of these columns, [partial, stream, column]:
    # partial 1 + j is mix j (0 and SP - 1 are the squares).
    ml: gl.constexpr = _mix_layout(gl.num_warps())
    wj = gl.arange(0, 32, gl.SliceLayout(1, gl.SliceLayout(0, ml)))
    wc = task * COLUMNS + gl.arange(
        0, COLUMNS, gl.SliceLayout(0, gl.SliceLayout(0, ml))
    )
    wmix = (wj >= 1) & (wj <= MIXES)
    fn = ()
    for s in gl.static_range(HC):
        fn += (
            gl.load(
                ops.fn
                + (gl.minimum(gl.maximum(wj - 1, 0), MIXES - 1) * (HC * H) + s * H)[
                    :, None
                ]
                + wc[None, :],
                mask=wmix[:, None],
                other=0.0,
            ),
        )
    # Wait for every rank's partial of these columns.
    fl: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    src = gl.arange(0, W, fl)
    mb.poll_flags("aflag", src * T + task)
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    wl: gl.constexpr = _words_layout(gl.num_warps())
    wr = gl.arange(0, RP, gl.SliceLayout(1, wl))
    wc = gl.arange(0, 16, gl.SliceLayout(0, wl))
    total = gl.zeros([RP, COLUMNS], gl.float32, cl)
    for p in gl.static_range(W):
        got = mb.load_words(
            "apart",
            (2 * mb.row_offset(wr) + p * (H // 2))[:, None] + (task * 16 + wc)[None, :],
        )
        # Rank order 0, 1, .. from +0.0, as the regular path's fold.
        total += _words_to_cols(got)
    a = total.to(gl.bfloat16).to(gl.float32)
    # res'[o] = post[o] * a, then an FMA a input stream (mhc_post).
    outs = ()
    for o in gl.static_range(HC):
        v = post[o] * a
        for i in gl.static_range(HC):
            v = gl.fma(comb[i * HC + o], res[i], v)
        outs += (v.to(gl.bfloat16).to(gl.float32),)
    for o in gl.static_range(HC):
        cdna4.buffer_store(
            outs[o].to(gl.bfloat16),
            ops.res_out,
            (r * (HC * H) + o * H)[:, None] + c[None, :],
            mask=live,
        )
    # y = bf16(sum_s pre[s] res'[s]) (mhc_apply_pre's accumulation).
    acc = gl.zeros([RP, COLUMNS], gl.float32, cl)
    for s in gl.static_range(HC):
        # mhc_apply_pre rounds each product before it adds it.
        acc += arithmetic_fence(pre[s] * outs[s])
    y = acc.to(gl.bfloat16).to(gl.float32)
    mb.store_words(
        "yw",
        (2 * mb.row_offset(wr))[:, None] + (task * 16 + wc)[None, :],
        _cols_to_words(y),
        mask=(wr < R)[:, None],
    )
    mb.raise_flag("yflag", task)
    # Partial sums: y^2, the 24 mixes and res'^2, one [RP, 32] tile
    # (partial k of row r), put at once.
    sums = gl.zeros([RP, 32], gl.float32, gl.SliceLayout(2, ml))
    for s in gl.static_range(HC):
        o3 = gl.convert_layout(outs[s], gl.SliceLayout(1, ml))
        sums += gl.sum(o3[:, None, :] * fn[s][None, :, :], axis=2)
    pk = gl.arange(0, 32, gl.SliceLayout(0, gl.SliceLayout(2, ml)))[None, :]
    yy = gl.convert_layout(
        gl.sum(y * y, axis=1), gl.SliceLayout(1, gl.SliceLayout(2, ml))
    )
    sq = gl.zeros([RP], gl.float32, gl.SliceLayout(1, cl))
    for s in gl.static_range(HC):
        sq += gl.sum(outs[s] * outs[s], axis=1)
    sq = gl.convert_layout(sq, gl.SliceLayout(1, gl.SliceLayout(2, ml)))
    sums = gl.where(pk == 0, yy[:, None], sums)
    sums = gl.where(pk == SP - 1, sq[:, None], sums)
    pr = gl.arange(0, RP, gl.SliceLayout(1, gl.SliceLayout(2, ml)))[:, None]
    mb.put(
        "sp",
        mb.row_offset(pr) + task * SP + pk,
        sums,
        mask=(pr < R) & (pk < SP),
    )
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _rcp(x):
    return gl.inline_asm_elementwise(
        "v_rcp_f32 $0, $1", "=v,v", [x], dtype=gl.float32, is_pure=True, pack=1
    )


@gluon.jit
def mix_stage(
    mb,
    row,
    ops,
    H: gl.constexpr,
    RMS_EPS: gl.constexpr,
    HC_EPS: gl.constexpr,
    STAGE: gl.constexpr,
):
    """The mix task of row ``row`` (``mb`` is the row's view): the FFN
    sublayer's pre / post / comb mixes of ``res'``."""
    mb.stamp(STAGE, trace.START)
    T: gl.constexpr = H // COLUMNS
    # [T, 32]: a task's partials a row of the tile, SP of 32 used.
    pl: gl.constexpr = gl.BlockedLayout([1, 1], [2, 32], [gl.num_warps(), 1], [1, 0])
    TP: gl.constexpr = triton.next_power_of_2(T)
    t = gl.arange(0, TP, gl.SliceLayout(1, pl))
    k = gl.arange(0, 32, gl.SliceLayout(0, pl))
    kk = gl.minimum(k, SP - 1)
    tt = gl.minimum(t, T - 1)
    got = mb.poll("sp", tt[:, None] * SP + kk[None, :]).to(gl.float32, bitcast=True)
    got = gl.where((t < T)[:, None], got, 0.0)
    mb.stamp(STAGE, trace.READY)
    # Task order sums (the plan's partials are summed over tasks).
    sums = gl.sum(got, axis=0)  # [32]
    ml: gl.constexpr = gl.BlockedLayout([1, 1], [4, 16], [1, gl.num_warps()], [1, 0])
    sums = gl.convert_layout(sums, gl.SliceLayout(0, ml))
    i = gl.arange(0, 32, gl.SliceLayout(0, ml))
    sq = gl.sum(gl.where(i == SP - 1, sums, 0.0), axis=0)
    inv = gl.rsqrt(sq / (HC * H) + RMS_EPS)
    # The 4x4 tile: head rows 0 (pre) and 1 (post); comb rows 0 .. 3.
    rr = gl.arange(0, 4, gl.SliceLayout(1, ml))[:, None]
    cc = gl.arange(0, 4, gl.SliceLayout(0, ml))[None, :]
    one = rr * 4 + cc
    head = gl.zeros([4, 4], gl.float32, ml)
    comb = gl.zeros([4, 4], gl.float32, ml)
    for j in gl.static_range(MIXES):
        mj = gl.sum(gl.where(i == j + 1, sums, 0.0), axis=0)
        head = gl.where(one == j, mj, head)
        comb = gl.where(one == j - 8, mj, comb)
    scale0 = gl.load(ops.hc_scale)
    scale1 = gl.load(ops.hc_scale + 1)
    scale2 = gl.load(ops.hc_scale + 2)
    head_scale = gl.where(rr == 0, scale0, scale1)
    head_base = gl.load(ops.hc_base + one, mask=rr < 2, other=0.0)
    head = 1.0 / (1.0 + gl.exp(-(head * inv * head_scale + head_base)))
    gl.store(ops.pre_out + row * HC + one, head + HC_EPS, mask=rr == 0)
    gl.store(ops.post_out + row * HC + one - 4, head * 2.0, mask=rr == 1)
    comb = comb * inv * scale2 + gl.load(ops.hc_base + 8 + one)
    row_max = gl.max(comb, axis=1)
    comb = gl.exp(comb - row_max[:, None])
    row_sum = gl.sum(comb, axis=1)
    comb = comb * _rcp(row_sum)[:, None] + HC_EPS
    col_sum = gl.sum(comb, axis=0)
    comb = comb * _rcp(col_sum + HC_EPS)[None, :]
    for _ in gl.static_range(1, SINKHORN_ITERS):
        row_sum = gl.sum(comb, axis=1)
        comb = comb * _rcp(row_sum + HC_EPS)[:, None]
        col_sum = gl.sum(comb, axis=0)
        comb = comb * _rcp(col_sum + HC_EPS)[None, :]
    gl.store(ops.comb_out + row * (HC * HC) + one, comb)
    mb.stamp(STAGE, trace.END)
