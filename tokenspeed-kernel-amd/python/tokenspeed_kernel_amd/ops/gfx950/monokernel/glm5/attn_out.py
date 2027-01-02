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
"""The output projection of the attention launch and its all-reduce.

One stage, ``o``, of a task a CTA: ``hidden / 256`` columns of ``o_proj`` (FP8,
block-128 scales) of every row. The task pushes its BF16 partial to the same
CTA of every rank (``words.py``), sums the partials it receives in FP32 in
rank order, rounds the sum to BF16, and adds the residual, which is the layer
input: the all-reduce and residual add of the regular path. No other CTA joins
the columns.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import aggregate, gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5 import (
    attn_proj,
    attn_words,
    dims,
    words,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage

cdna4 = gl.amd.cdna4

SPAN = gl.constexpr(32)  # MFMA columns of a task; dims.tile of them are real
ROW_WORDS = gl.constexpr(8)  # words of a row's SPAN columns


def peer_regions(d: dims.Dims) -> tuple[tuple[str, int], ...]:
    """Words of one copy of the peer regions: ``[CTA][source rank][row][6]``."""
    return (("apart", dims.GRID * d.world * dims.MAX_ROWS * (d.tile // 4)),)


def stages(base: dict[str, int]) -> tuple[Stage, ...]:
    return (Stage("o", dims.GRID, base["o"], reads=("val",)),)


@aggregate
class OutOps:
    """Operands of the output projection (global memory)."""

    x: gl.tensor  # BF16 [R, hidden] the layer input: the residual
    w_o: gl.tensor  # E4M3 [hidden, attn]
    s_o: gl.tensor  # FP32 [hidden / 128, attn / 128]
    out: gl.tensor  # BF16 [R, hidden] the launch's output, not normed


@gluon.jit
def clear_peers(wbuf, first, stride, copy, plan: gl.constexpr):
    """Zero the words this CTA reads from the other ranks in the launch's
    other copy, for the most rows a launch has."""
    W: gl.constexpr = schedule.world(plan)
    NW: gl.constexpr = gl.num_warps()
    WORDS: gl.constexpr = _rank_words(plan)
    lay: gl.constexpr = gl.BlockedLayout([1, 2], [1, 64], [NW, 1], [1, 0])
    p = gl.arange(0, NW, gl.SliceLayout(1, lay))[:, None]
    i = gl.arange(0, 128, gl.SliceLayout(0, lay))[None, :]
    gl.static_assert(WORDS <= 128)
    at = first + (1 - copy) * stride + (gl.program_id(0) * W + p) * WORDS + i
    words.clear(wbuf, at, (p < W) & (i < WORDS))


@gluon.jit
def o_weights(task, active, ops, P: gl.constexpr):
    D: gl.constexpr = schedule.dims(P)
    return attn_proj.fp8_weights(
        ops.w_o, ops.s_o, task * D.tile, 0, active, D.attn, D.attn, SPAN, D.tile,
        attn_proj.KS,
    )  # fmt: skip


@gluon.jit
def _own_columns(P: gl.constexpr):
    """``(m, o, live)`` of a task's columns of every row, ``[rows, ROW_WORDS]``
    words that each wave holds whole: the row, the word, and which exist."""
    R: gl.constexpr = schedule.rows(P)
    RP: gl.constexpr = triton.next_power_of_2(R)
    ol: gl.constexpr = attn_words.wave_copy(RP, ROW_WORDS, 1)
    m = gl.arange(0, RP, gl.SliceLayout(1, ol))[:, None]
    o = gl.arange(0, ROW_WORDS, gl.SliceLayout(0, ol))[None, :]
    return m, o, (m < R) & (o < schedule.dims(P).tile // 4)


@gluon.jit
def _exchange(task, first, stride, copy, P: gl.constexpr):
    """``(p, at, live)`` of the exchange with the other ranks, in which wave
    ``p`` serves rank ``p``: word ``at + s * _rank_words`` holds rank ``s``'s
    partial of the task's ``[rows, ROW_WORDS]``."""
    D: gl.constexpr = schedule.dims(P)
    TW: gl.constexpr = D.tile // 4
    R: gl.constexpr = schedule.rows(P)
    RP: gl.constexpr = triton.next_power_of_2(R)
    NW: gl.constexpr = gl.num_warps()
    pl: gl.constexpr = _peer_layout(NW)
    p = gl.arange(0, NW, gl.SliceLayout(1, gl.SliceLayout(2, pl)))[:, None, None]
    r = gl.arange(0, RP, gl.SliceLayout(0, gl.SliceLayout(2, pl)))[None, :, None]
    o = gl.arange(0, ROW_WORDS, gl.SliceLayout(0, gl.SliceLayout(1, pl)))[None, None, :]
    tile = first + copy * stride + task * D.world * _rank_words(P)
    at = tile + gl.minimum(r, R - 1) * TW + gl.minimum(o, TW - 1)
    return p, at, (p < D.world) & (r < R) & (o < TW)


@gluon.constexpr_function
def _peer_layout(num_warps):
    return gl.BlockedLayout([1, 1, 1], [1, 8, 8], [num_warps, 1, 1], [2, 1, 0])


@gluon.constexpr_function
def _rank_words(plan):
    """Words between two ranks' partials of a task."""
    return dims.MAX_ROWS * (schedule.dims(plan).tile // 4)


# The stage is four functions, so that a kernel with more work of its own can
# put that work between them.


@gluon.jit
def o_receive(mb, local, task, ops, STAGE: gl.constexpr):
    """The value rows of every head, in words, and the residual of the task's
    columns."""
    mb.stamp(STAGE, trace.START)
    P: gl.constexpr = mb.plan
    D: gl.constexpr = schedule.dims(P)
    R: gl.constexpr = schedule.rows(P)
    GROUPS: gl.constexpr = D.attn // attn_proj.GROUP
    m, o, live = _own_columns(P)
    x_ptr = attn_proj.as_words(ops.x + task * D.tile)
    residual = cdna4.buffer_load(x_ptr, m * (D.hidden // 4) + o, mask=live)
    RS: gl.constexpr = attn_proj.row_step(R)
    lay: gl.constexpr = attn_proj.group_layout(
        gl.num_warps(), GROUPS, 2 * attn_proj.KS, RS, 1
    )
    group, r, c = attn_proj.group_index(lay, GROUPS, RS)
    at = ()
    for p in gl.static_range(attn_proj.row_parts(R)):
        row = gl.minimum(p * RS + r, R - 1)
        at += (local.at(P, "val", row, group * attn_proj.GROUP_WORDS + c),)
    values = local.poll(mb, at, words.everyone())
    mb.stamp(STAGE, trace.READY)
    return values, residual


@gluon.jit
def o_send(mb, task, values, ws, first, stride, copy, RANK: gl.constexpr, STAGE: gl.constexpr,):  # fmt: skip
    """This rank's partial of columns ``tile x task ..`` of every row, sent to
    the same CTA of every rank. Returns it in FP32, ``[rows, SPAN]`` in
    ``attn_words.wave_copy``, before its rounding to BF16."""
    P: gl.constexpr = mb.plan
    D: gl.constexpr = schedule.dims(P)
    RP: gl.constexpr = triton.next_power_of_2(schedule.rows(P))
    NW: gl.constexpr = gl.num_warps()
    GROUPS: gl.constexpr = D.attn // attn_proj.GROUP
    parts = ()
    for p in gl.static_range(len(values)):
        parts += (attn_words.unpack_bf16(values[p]),)
    staged = attn_proj.stage_rows(parts, GROUPS, attn_proj.row_step(schedule.rows(P)))
    gl.barrier()
    acc = attn_proj.fp8_product(staged, ws, SPAN, attn_proj.KS)
    partial = attn_proj.sum_slices(acc, RP)
    part = attn_words.word_bf16(attn_words.columns4(partial))
    # Wave p sends the whole tile to rank p.
    p, at, live = _exchange(task, first, stride, copy, P)
    pl: gl.constexpr = _peer_layout(NW)
    mine = gl.convert_layout(part, gl.SliceLayout(0, pl), assert_trivial=True)
    ptrs = mb.peers.translate_lanes(
        mb.scratch + (at + RANK * _rank_words(P) + p * 0),
        gl.minimum(p, D.world - 1) + at * 0,
    )
    words.store(ptrs, mine[None, :, :] + (p * 0).to(gl.int64), live, "sys")
    mb.stamp(STAGE, trace.COMPUTED)
    return partial


@gluon.jit
def o_reduce(mb, task, residual, first, stride, copy):
    """The task's columns of the output rows, the ranks' sum plus the
    ``residual``: BF16 words in the layout of :func:`_own_columns`."""
    P: gl.constexpr = mb.plan
    W: gl.constexpr = schedule.world(P)
    RP: gl.constexpr = triton.next_power_of_2(schedule.rows(P))
    NW: gl.constexpr = gl.num_warps()
    p, at, _ = _exchange(task, first, stride, copy, P)
    at += gl.minimum(p, W - 1) * _rank_words(P)
    lane = gl.arange(0, 64 * NW, mailbox.lane_layout(NW))
    spin = (lane // 64 < W).to(gl.int32)
    theirs = words.poll(mb, mb.scratch, (at,), spin, "sys")[0]
    smem_in = gl.allocate_shared_memory(
        gl.int64, [NW * RP, ROW_WORDS], gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0])
    )
    smem_in.store(gl.reshape(theirs, [NW * RP, ROW_WORDS]))
    gl.barrier()
    ol: gl.constexpr = attn_words.wave_copy(RP, ROW_WORDS, 1)
    total = attn_words.unpack_bf16(smem_in.slice(0, RP, dim=0).load(ol))
    for q in gl.static_range(W - 1):
        v = attn_words.unpack_bf16(smem_in.slice((q + 1) * RP, RP, dim=0).load(ol))
        total = (total[0] + v[0], total[1] + v[1], total[2] + v[2], total[3] + v[3])
    res = attn_words.unpack_bf16(residual)
    done = ()
    for j in gl.static_range(4):
        done += (total[j].to(gl.bfloat16).to(gl.float32) + res[j],)
    return attn_words.word_bf16(done)


@gluon.jit
def o_store(mb, task, rows, ops, STAGE: gl.constexpr):
    """Store the words of :func:`o_reduce` into the output rows."""
    P: gl.constexpr = mb.plan
    D: gl.constexpr = schedule.dims(P)
    m, o, live = _own_columns(P)
    out = attn_proj.as_words(ops.out + task * D.tile)
    gl.store(out + (m * (D.hidden // 4) + o), rows, mask=live)
    mb.stamp(STAGE, trace.END)


__all__ = [
    "OutOps",
    "clear_peers",
    "o_receive",
    "o_reduce",
    "o_send",
    "o_store",
    "o_weights",
    "peer_regions",
    "stages",
]
