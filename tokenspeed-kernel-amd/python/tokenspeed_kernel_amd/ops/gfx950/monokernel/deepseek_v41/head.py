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

"""The attention's output projections at the head of a DeepSeek V4.1 FFN
launch: from the attention output to this rank's ``wo_b`` partial at every
rank (``aput``'s output), bit for bit TokenSpeed's gfx950 decode path
(``grouped_bf16_projection_quantize_fp8``, then the MXFP8 decode GEMM).

* woa, ``groups x (1024 / 32) x 4`` tasks: ``wo_a`` for 32 of a group's
  output columns over one of the grouped decode GEMM's 4 K splits (1024
  values) for every row: one BF16 MFMA chain in K order. Puts the split's
  FP32 partials (``woap``).
* woq, ``groups 1024 / 32`` tasks: a 32-column group's splits added in split
  order, rounded to BF16, and quantized to group-32 E4M3 with a UE8M0
  exponent (the GEMM's quantizing epilogue), stored as words under one flag
  a task (``wow``).
* wob, ``H / 32`` tasks: ``wo_b`` for 32 output columns over its one K split
  for every row (``shared.py``'s group chain), rounded to BF16, to every
  rank's ``apart`` under ``aflag`` as aput puts the partial.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import aggregate, gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mx, schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (
    core,
    moe_input,
    seam,
    shared,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage, placement

cdna4 = gl.amd.cdna4

O_RANK = gl.constexpr(1024)  # output columns of a wo_a group
GROUP_K = gl.constexpr(4096)  # input of a wo_a group: 8 heads of 512
WOA_SPLITS = gl.constexpr(4)
COLUMNS = gl.constexpr(32)


def groups(world: int) -> int:
    return 8 // world


def wow_words(world: int) -> int:
    """Words of a row's ``wow``: the E4M3 codes, then a word an exponent."""
    width = groups(world) * int(O_RANK)
    return width // 4 + width // 32


def regions(world: int) -> tuple[tuple[str, int], ...]:
    width = groups(world) * int(O_RANK)
    return (
        ("woap", int(WOA_SPLITS) * width),  # FP32 [split][column]
        ("wow", -(-wow_words(world) // 2)),  # words
        ("woqf", width // int(COLUMNS)),  # row 0: a flag a woq task
    )


def stages(
    bases: dict[str, int], rows: int, hidden: int, world: int
) -> tuple[Stage, ...]:
    woa, woq, wob = placement(bases, ("woa", "woq", "wob"))
    width = groups(world) * int(O_RANK)
    return (
        Stage("woa", int(WOA_SPLITS) * width // int(COLUMNS), woa, writes=("woap",)),
        Stage(
            "woq",
            width // int(COLUMNS),
            woq,
            reads=("woap",),
            writes=("wow", "woqf"),
        ),
        Stage(
            "wob",
            hidden // int(COLUMNS),
            wob,
            reads=("wow", "woqf"),
            writes=("apart", "aflag"),
        ),
    )


@aggregate
class HeadOps:
    attn: gl.tensor  # BF16 [R, heads, 512] the attention output
    attn_row: gl.tensor | gl.constexpr  # elements between rows of attn
    woa: gl.tensor  # BF16 [groups, 1024, 4096]
    wob: gl.tensor  # E4M3 [H, groups 1024]
    wob_s: gl.tensor  # UE8M0 [H, groups 1024 / 32]


@gluon.constexpr_function
def _bf16_layout(num_warps):
    return gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[1, num_warps],
    )


@gluon.jit
def woa_stage(mb, task, ops, FROM_CORE: gl.constexpr, STAGE: gl.constexpr):
    """Task ``task`` of woa: split ``task % 4`` of a group's columns ``32
    (task // 4 % 32) ..`` (group ``task // 128``) for every row. With
    ``FROM_CORE`` its input is the attention core's output (``core.py``'s
    ``xo``), else ``ops.attn``."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    NW: gl.constexpr = gl.num_warps()
    KS: gl.constexpr = GROUP_K // WOA_SPLITS
    BLOCKS: gl.constexpr = O_RANK // COLUMNS
    s = task % WOA_SPLITS
    cb = task // WOA_SPLITS % BLOCKS
    g = task // (WOA_SPLITS * BLOCKS)
    mfma: gl.constexpr = _bf16_layout(NW)
    dot_a: gl.constexpr = gl.DotOperandLayout(0, mfma, 8)
    dot_b: gl.constexpr = gl.DotOperandLayout(1, mfma, 8)
    bk = gl.arange(0, KS, gl.SliceLayout(1, dot_b))[:, None]
    bn = gl.arange(0, COLUMNS, gl.SliceLayout(0, dot_b))[None, :]
    row0 = g.to(gl.int64) * O_RANK + cb * COLUMNS
    b = cdna4.buffer_load(ops.woa + row0 * GROUP_K, bn * GROUP_K + s * KS + bk)
    ak = gl.arange(0, KS, gl.SliceLayout(0, dot_a))[None, :]
    am = gl.arange(0, 16, gl.SliceLayout(1, dot_a))[:, None]
    cm = gl.arange(0, 16, gl.SliceLayout(1, mfma))[:, None]
    cn = gl.arange(0, COLUMNS, gl.SliceLayout(0, mfma))[None, :]
    col = g * O_RANK + cb * COLUMNS + cn
    width: gl.constexpr = O_RANK * (8 // schedule.dims(mb.plan).world)
    if FROM_CORE:
        core.wait_output(mb, R, 64 // schedule.dims(mb.plan).world)
        xo = mb._words("xo").to(gl.pointer_type(gl.bfloat16), bitcast=True)
    for t in gl.static_range((R + 15) // 16):
        rows = t * 16 + am
        if FROM_CORE:
            a = cdna4.buffer_load(
                xo,
                4 * mb.row_offset(rows) + g * GROUP_K + s * KS + ak,
                mask=(rows < R) & (ak < KS),
                other=0.0,
                cache=".cv",
            )
        else:
            a = cdna4.buffer_load(
                ops.attn,
                rows * ops.attn_row + g * GROUP_K + s * KS + ak,
                mask=rows < R,
                other=0.0,
            )
        acc = cdna4.mfma(a, b, gl.zeros([16, COLUMNS], gl.float32, mfma))
        out_rows = t * 16 + cm
        mb.put(
            "woap",
            mb.row_offset(out_rows) + s * width + col,
            acc,
            mask=out_rows < R,
        )
    mb.stamp(STAGE, trace.END)


@gluon.jit
def woq_stage(mb, task, STAGE: gl.constexpr):
    """Task ``task`` of woq: columns ``32 task ..`` of wo_a's output."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    RP: gl.constexpr = triton.next_power_of_2(R)
    width: gl.constexpr = O_RANK * (8 // schedule.dims(mb.plan).world)
    gl_: gl.constexpr = moe_input._group_layout(gl.num_warps())
    r = gl.arange(0, RP, gl.SliceLayout(1, gl_))[:, None]
    c = task * COLUMNS + gl.arange(0, COLUMNS, gl.SliceLayout(0, gl_))[None, :]
    base = mb.row_offset(r) + c
    acc = mb.poll("woap", base).to(gl.float32, bitcast=True)
    for k in gl.static_range(1, WOA_SPLITS):
        acc += mb.poll("woap", base + k * width).to(gl.float32, bitcast=True)
    mb.stamp(STAGE, trace.READY)
    codes, e = moe_input._quantize_e4m3(acc.to(gl.bfloat16).to(gl.float32))
    words = mx.pack_bytes(codes)  # [RP, 8]
    wl: gl.constexpr = gl.BlockedLayout([1, 2], [16, 4], [gl.num_warps(), 1], [1, 0])
    words = gl.convert_layout(words, wl)
    wr = gl.arange(0, RP, gl.SliceLayout(1, wl))
    wj = gl.arange(0, 8, gl.SliceLayout(0, wl))
    mb.store_words(
        "wow",
        (2 * mb.row_offset(wr) + task * 8)[:, None] + wj[None, :],
        words,
        mask=(wr < R)[:, None],
    )
    el: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    e = gl.convert_layout(e, el)
    er = gl.arange(0, RP, el)
    mb.store_words("wow", 2 * mb.row_offset(er) + width // 4 + task, e, mask=er < R)
    mb.raise_flag("woqf", task)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def wob_stage(mb, task, ops, H: gl.constexpr, RANK: gl.constexpr, STAGE: gl.constexpr):
    """Task ``task`` of wob: output columns ``32 task ..`` for every row, to
    every rank's ``apart`` (aput's task ``task``)."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    NW: gl.constexpr = gl.num_warps()
    W: gl.constexpr = schedule.world(mb.plan)
    K: gl.constexpr = O_RANK * (8 // schedule.dims(mb.plan).world)
    mfma: gl.constexpr = shared._mfma_layout(NW)
    dot_b: gl.constexpr = gl.DotOperandLayout(1, mfma, 8)
    bk = gl.arange(0, 32, gl.SliceLayout(1, dot_b))[:, None]
    bn = task * COLUMNS + gl.arange(0, COLUMNS, gl.SliceLayout(0, dot_b))[None, :]
    sbn = task * COLUMNS + gl.arange(0, COLUMNS, gl.SliceLayout(0, mfma))
    wts = shared._issue_groups(
        ops.wob, bn * K + bk, ops.wob_s, sbn * (K // 32), COLUMNS, K // 32
    )
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    mb.poll_flags("woqf", gl.arange(0, K // 32, lanes))
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    ww = mb._words("wow").to(gl.pointer_type(gl.uint8), bitcast=True)
    sam = gl.arange(0, 16, gl.SliceLayout(1, mfma))
    T: gl.constexpr = H // COLUMNS
    wl: gl.constexpr = seam._words_layout(NW)
    for t in gl.static_range((R + 15) // 16):
        rows = t * 16 + sam
        row_word = 2 * mb.row_offset(rows)
        a_smem, s_smem = shared._stage_groups(
            ww,
            4 * row_word,
            0,
            4 * (row_word + K // 4),
            rows < R,
            4,
            K // 32,
        )
        acc = shared._group_chain(
            a_smem, s_smem, wts, gl.zeros([16, COLUMNS], gl.float32, mfma)
        )
        words = gl.convert_layout(shared.pair_words(acc), wl)  # [16, 16]
        wr = t * 16 + gl.arange(0, 16, gl.SliceLayout(1, wl))
        wc = gl.arange(0, 16, gl.SliceLayout(0, wl))
        index = (2 * mb.row_offset(wr) + RANK * (H // 2))[:, None] + (task * 16 + wc)[
            None, :
        ]
        for p in gl.static_range(W):
            mb.store_words_peer("apart", p, index, words, mask=(wr < R)[:, None])
    mb.raise_flag_peers("aflag", RANK * T + task)
    mb.stamp(STAGE, trace.END)
