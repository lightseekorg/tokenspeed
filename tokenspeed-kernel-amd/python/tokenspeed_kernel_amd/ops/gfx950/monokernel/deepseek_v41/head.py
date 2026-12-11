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

"""The attention output projections of a DeepSeek V4.1 FFN launch.

The attention's output projections at the head of a DeepSeek V4.1 FFN
launch: from the attention output to this rank's ``wo_b`` partial at every
rank (``aput``'s output), as TokenSpeed's gfx950 decode path computes it
(``grouped_bf16_projection_quantize_fp8``, then the MXFP8 decode GEMM):
``woa``'s codes bit for bit, ``wob``'s sums within the GEMM's rounding
(another order).

* woa, ``groups x (1024 / 32)`` tasks times :func:`row_tiles`: ``wo_a`` for
  32 of a group's output columns of one 16-row tile: the grouped decode
  GEMM's 4 K splits (1024 values)
  on four warp groups, one BF16 MFMA chain each in K order, added in split
  order through LDS, rounded to BF16 and quantized to group-32 E4M3 with a
  UE8M0 exponent (the GEMM's quantizing epilogue), stored as words under one
  flag a task (``wow``, ``woqf``).
* wob, ``H / wob_columns`` tasks (32 columns up to 8 rows, else 64) times
  :func:`row_tiles`: ``wo_b`` for those output columns of one 16-row tile
  (``shared.py``'s scaled E4M3 chain), rounded to BF16, to every rank's
  ``apart`` under ``aflag`` (a flag a 32 columns, a set a tile) as aput
  puts the partial.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import aggregate, gl, gluon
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


def wob_columns(rows: int) -> int:
    """Return the output columns of a wob task.

    Output columns of a wob task: 32 up to 8 rows (more, smaller tasks
    finish sooner), else 64 (fewer tasks over the wider rows).
    """
    return 32 if rows <= 8 else 64


@gluon.constexpr_function
def wob_n(rows):
    """Return :func:`wob_columns` at compile time.

    :func:`wob_columns` at compile time (the JIT scanner refuses a call to
    a plain helper).
    """
    return 32 if int(rows) <= 8 else 64


# 16-row tiles of a launch at most (48 rows): past 16 rows a woa or wob task
# takes one tile of its columns, so the tiles run on CTAs side by side.
MAX_TILES = seam.MAX_TILES


def row_tiles(rows: int) -> int:
    """16-row tiles of the woa and wob tasks: a task's own past 16 rows."""
    return -(-rows // 16)


@gluon.constexpr_function
def tiles_n(rows):
    """:func:`row_tiles` at compile time."""
    return -(-int(rows) // 16)


def groups(world: int) -> int:
    return 8 // world


def wow_words(world: int) -> int:
    """Words of a row's ``wow``: the E4M3 codes, then a word an exponent."""
    width = groups(world) * int(O_RANK)
    return width // 4 + width // 32


def regions(world: int) -> tuple[tuple[str, int], ...]:
    width = groups(world) * int(O_RANK)
    return (
        ("wow", -(-wow_words(world) // 2)),  # words
        # row 0: a flag a woa task (tile t's at t width / 32 ..)
        ("woqf", width // int(COLUMNS) * int(MAX_TILES)),
    )


def stages(
    bases: dict[str, int], rows: int, hidden: int, world: int
) -> tuple[Stage, ...]:
    woa, wob = placement(bases, ("woa", "wob"))
    width = groups(world) * int(O_RANK)
    return (
        Stage(
            "woa",
            width // int(COLUMNS) * row_tiles(rows),
            woa,
            writes=("wow", "woqf"),
        ),
        Stage(
            "wob",
            hidden // wob_columns(rows) * row_tiles(rows),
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


@gluon.constexpr_function
def _split_layout(num_warps):
    """Return the rank-3 BF16 MFMA layout of a woa task.

    Rank-3 BF16 MFMA layout of a woa task: a warp group a K split, the
    rest of its warps over the 32 columns.
    """
    return gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[WOA_SPLITS, 1, num_warps // WOA_SPLITS],
    )


@gluon.jit
def woa_stage(mb, task, ops, FROM_CORE: gl.constexpr, STAGE: gl.constexpr):
    """Run task ``task`` of woa: 32 columns of a group.

    Task ``task`` of woa: a group's columns ``32 (c % 32) ..`` (group
    ``c // 32``) of 16-row tile ``task // C`` (``c = task % C``, ``C`` the
    tasks of a tile). With ``FROM_CORE`` its input is the attention core's
    output (``core.py``'s ``xo``), else ``ops.attn``.
    """
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    NW: gl.constexpr = gl.num_warps()
    S: gl.constexpr = WOA_SPLITS
    KS: gl.constexpr = GROUP_K // WOA_SPLITS
    BLOCKS: gl.constexpr = O_RANK // COLUMNS
    C: gl.constexpr = schedule.stage_tasks(mb.plan, "woa") // tiles_n(R)
    tile = task // C
    c = task % C
    cb = c % BLOCKS
    g = c // BLOCKS
    m3: gl.constexpr = _split_layout(NW)
    dot_a: gl.constexpr = gl.DotOperandLayout(0, m3, 8)
    dot_b: gl.constexpr = gl.DotOperandLayout(1, m3, 8)
    bs = gl.arange(0, S, gl.SliceLayout(1, gl.SliceLayout(2, dot_b)))[:, None, None]
    bk = gl.arange(0, KS, gl.SliceLayout(0, gl.SliceLayout(2, dot_b)))[None, :, None]
    bn = gl.arange(0, COLUMNS, gl.SliceLayout(0, gl.SliceLayout(1, dot_b)))[
        None, None, :
    ]
    row0 = g.to(gl.int64) * O_RANK + cb * COLUMNS
    # The weights issue before the wait on the attention output.
    b = cdna4.buffer_load(ops.woa + row0 * GROUP_K, bn * GROUP_K + bs * KS + bk)
    as_ = gl.arange(0, S, gl.SliceLayout(1, gl.SliceLayout(2, dot_a)))[:, None, None]
    am = gl.arange(0, 16, gl.SliceLayout(0, gl.SliceLayout(2, dot_a)))[None, :, None]
    ak = gl.arange(0, KS, gl.SliceLayout(0, gl.SliceLayout(1, dot_a)))[None, None, :]
    width: gl.constexpr = O_RANK * (8 // schedule.dims(mb.plan).world)
    if FROM_CORE:
        core.wait_output(mb, R, 64 // schedule.dims(mb.plan).world)
        xo = mb._words("xo").to(gl.pointer_type(gl.bfloat16), bitcast=True)
    else:
        gl.barrier()
    mb.stamp(STAGE, trace.READY)
    flat3: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
    p_smem = gl.allocate_shared_memory(gl.float32, [S, 16, COLUMNS], flat3)
    pl: gl.constexpr = gl.BlockedLayout([1, 1, 4], [16, 4, 1], [1, NW, 1], [2, 1, 0])
    gl_: gl.constexpr = moe_input._group_layout(NW)
    wl: gl.constexpr = gl.BlockedLayout([1, 2], [16, 4], [NW, 1], [1, 0])
    el: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    rows = tile * 16 + am
    if FROM_CORE:
        a = cdna4.buffer_load(
            xo,
            4 * mb.row_offset(rows) + g * GROUP_K + as_ * KS + ak,
            mask=(rows < R) & (ak < KS) & (as_ < S),
            other=0.0,
            cache=".cv",
        )
    else:
        a = cdna4.buffer_load(
            ops.attn,
            rows * ops.attn_row + g * GROUP_K + as_ * KS + ak,
            mask=(rows < R) & (ak < KS) & (as_ < S),
            other=0.0,
        )
    parts = cdna4.mfma(a, b, gl.zeros([S, 16, COLUMNS], gl.float32, m3))
    p_smem.store(parts)
    gl.barrier()
    # [16, 32, S] -> the splits, added in split order (the regular fold).
    p = p_smem.permute([1, 2, 0]).load(pl)
    even, odd = gl.split(gl.reshape(p, [16, COLUMNS, 2, 2]))
    s0, s2 = gl.split(even)
    s1, s3 = gl.split(odd)
    acc = gl.convert_layout(((s0 + s1) + s2) + s3, gl_)
    codes, e = moe_input._quantize_e4m3(acc.to(gl.bfloat16).to(gl.float32))
    words = gl.convert_layout(mx.pack_bytes(codes), wl)  # [16, 8]
    wr = tile * 16 + gl.arange(0, 16, gl.SliceLayout(1, wl))
    wj = gl.arange(0, 8, gl.SliceLayout(0, wl))
    mb.store_words(
        "wow",
        (2 * mb.row_offset(wr) + c * 8)[:, None] + wj[None, :],
        words,
        mask=(wr < R)[:, None],
    )
    e = gl.convert_layout(e, el)
    er = tile * 16 + gl.arange(0, 16, el)
    mb.store_words("wow", 2 * mb.row_offset(er) + width // 4 + c, e, mask=er < R)
    mb.raise_flag("woqf", task)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def wob_stage(mb, task, ops, H: gl.constexpr, RANK: gl.constexpr, STAGE: gl.constexpr):
    """Run task ``task`` of wob: a tile's output columns.

    Task ``task`` of wob: output columns ``N c ..`` (:func:`wob_columns`)
    of 16-row tile ``task // C`` (``c = task % C``, ``C`` the tasks of a
    tile), to every rank's ``apart``.
    """
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    NW: gl.constexpr = gl.num_warps()
    W: gl.constexpr = schedule.world(mb.plan)
    K: gl.constexpr = O_RANK * (8 // schedule.dims(mb.plan).world)
    mfma: gl.constexpr = shared._mfma_layout(NW)
    N: gl.constexpr = wob_n(R)
    C: gl.constexpr = H // N
    tile = task // C
    c = task % C
    sbn = c * N + gl.arange(0, N, gl.SliceLayout(0, mfma))
    wts = shared._issue_groups(ops.wob, sbn * K, ops.wob_s, sbn * (K // 32), N, K // 32)
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    # The woa tasks of this tile.
    mb.poll_flags("woqf", tile * (K // 32) + gl.arange(0, K // 32, lanes))
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    ww = mb._words("wow").to(gl.pointer_type(gl.uint8), bitcast=True)
    sam = gl.arange(0, 16, gl.SliceLayout(1, mfma))
    T: gl.constexpr = H // COLUMNS
    wl: gl.constexpr = gl.BlockedLayout([1, 1], [2, 32], [NW, 1], [1, 0])
    rows = tile * 16 + sam
    row_word = 2 * mb.row_offset(rows)
    a_smem, s_smem = shared._stage_groups(
        ww,
        4 * row_word,
        0,
        4 * (row_word + K // 4),
        rows < R,
        4,
        K // 32,
        ".cv",
    )
    acc = shared._group_chain(a_smem, s_smem, wts, gl.zeros([16, N], gl.float32, mfma))
    mb.stamp(STAGE, trace.COMPUTED)
    words = gl.convert_layout(shared.pair_words(acc), wl)  # [16, N / 2]
    wr = tile * 16 + gl.arange(0, 16, gl.SliceLayout(1, wl))
    wc = gl.arange(0, N // 2, gl.SliceLayout(0, wl))
    if R <= seam.PAIR_ROWS:
        row = mb.row_offset(wr) + RANK * (H // 2)
        index = row[:, None] + (c * (N // 2) + wc)[None, :]
        for p in gl.static_range(W):
            mb.put_peer("apart", p, index, words, mask=(wr < R)[:, None])
    else:
        row = 2 * mb.row_offset(wr) + RANK * (H // 2)
        index = row[:, None] + (c * (N // 2) + wc)[None, :]
        for p in gl.static_range(W):
            mb.store_words_peer("apart", p, index, words, mask=(wr < R)[:, None])
    if R > seam.PAIR_ROWS:
        # Tile t's flags at t * MAX_WORLD T .. (seam.py).
        for j in gl.static_range(N // COLUMNS):
            mb.raise_flag_peers(
                "aflag",
                tile * (seam.MAX_WORLD * T) + RANK * T + c * (N // COLUMNS) + j,
            )
    mb.stamp(STAGE, trace.END)
