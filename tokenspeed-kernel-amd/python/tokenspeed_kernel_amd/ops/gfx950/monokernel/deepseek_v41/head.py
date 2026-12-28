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
rank (``aput``'s output), in the checkpoint's FP8 as the reference computes
it: the attention output rounded to group-32 E4M3 (the attention core's
``xo8``, or here from a BF16 output), times ``wo_a``'s E4M3 codes and
UE8M0 group exponents, then the MXFP8 decode GEMM: the sums within the
GEMMs' rounding.

* woa, ``groups x (1024 / 32)`` tasks times :func:`row_tiles`: ``wo_a`` for
  32 of a group's output columns of one 16-row tile: scaled E4M3 MFMAs on
  four K-split warp-group chains (``shared.py``), added in split order,
  rounded to BF16 and quantized to group-32 E4M3 with a UE8M0 exponent,
  stored as words under one flag a task (``wow``, ``woqf``).
* wob, ``H / WOB_COLUMNS`` tasks times
  :func:`row_tiles`: ``wo_b`` for those output columns of one 16-row tile
  (``shared.py``'s scaled E4M3 chain), rounded to BF16, to every rank's
  ``apart`` under ``aflag`` (a flag a 32 columns, a set a tile) as aput
  puts the partial.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import aggregate, gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, mx, schedule, trace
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
COLUMNS = gl.constexpr(32)
# Output columns of a wob task: 80 tasks a tile (H 5120), so the seam's tasks
# run on other CTAs than wob's.
WOB_COLUMNS = gl.constexpr(64)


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
        # Up to 8 rows ``wow`` as tagged pairs (wob polls them: no flag).
        ("wowp", wow_words(world)),
        # row 0: a flag a woa task (tile t's at t width / 32 ..)
        ("woqf", width // int(COLUMNS) * int(MAX_TILES)),
    )


@gluon.constexpr_function
def wow_zs_row(world):
    """Words of a row in ``wowz``: woa's code words, then an exponent a
    word (``wowp``'s layout)."""
    width = 8 // world * int(O_RANK)  # groups(world) wo_a groups
    return width // 4 + width // 32


def zs_fixed(world: int) -> tuple[tuple[str, int], ...]:
    """woa's output as zero-sentinel words of 8 rows (``core.att_zs``)."""
    return (("wowz", 8 * wow_zs_row(world) // 2),)


@gluon.constexpr_function
def _wow_zs(plan):
    """Whether woa stores its output as zero-sentinel words (``wowz``,
    zeroed by router) rather than tagged pairs (``wowp``)."""
    p = plan.plan
    return p.has_stage("woa") and "wowz" in p.stage("woa").writes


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
            writes=("wow", "woqf", "wowp"),
        ),
        Stage(
            "wob",
            hidden // int(WOB_COLUMNS) * row_tiles(rows),
            wob,
            reads=("wow", "woqf", "wowp"),
            writes=("apart", "aflag"),
        ),
    )


@aggregate
class HeadOps:
    attn: gl.tensor  # BF16 [R, heads, 512] the attention output
    attn_row: gl.tensor | gl.constexpr  # elements between rows of attn
    woa: gl.tensor  # E4M3 [groups, 1024, 4096]
    woa_s: gl.tensor  # UE8M0 [groups, 1024, 128]
    wob: gl.tensor  # E4M3 [H, groups 1024]
    wob_s: gl.tensor  # UE8M0 [H, groups 1024 / 32]


@gluon.jit
def _quantize_input(ops, tile, g, R: gl.constexpr):
    """Group ``g``'s BF16 attention output (``ops.attn``) of 16-row tile
    ``tile`` as group-32 E4M3 in LDS, as ``shared.stage_steps`` lays it out
    (rows past ``R`` zero)."""
    NW: gl.constexpr = gl.num_warps()
    GROUPS: gl.constexpr = GROUP_K // 32
    SP: gl.constexpr = GROUPS // 4
    CH: gl.constexpr = 4  # K steps (of 128) a pass
    gq: gl.constexpr = moe_input._group_layout(NW)
    a_smem, s_smem = shared.step_buffers(SP)
    gi = gl.arange(0, 16 * CH * 4, gl.SliceLayout(1, gq))
    gk = gl.arange(0, 32, gl.SliceLayout(0, gq))
    rows = tile * 16 + gi // (CH * 4)
    for c in gl.static_range(SP // CH):
        grp = c * CH * 4 + gi % (CH * 4)
        x = gl.load(
            ops.attn
            + (rows * ops.attn_row + g * GROUP_K + grp * 32)[:, None]
            + gk[None, :],
            mask=(rows < R)[:, None],
            other=0.0,
        )
        codes, e = moe_input._quantize_e4m3(x.to(gl.float32))
        a_smem.slice(c * CH, CH, 0).store(
            gl.permute(
                gl.reshape(codes.to(gl.uint8, bitcast=True), [16, CH, 128]), [1, 0, 2]
            )
        )
        s_smem.slice(c * CH, CH, 0).store(
            gl.permute(gl.reshape(e.to(gl.uint8), [16, CH, 4]), [1, 0, 2])
        )
    gl.barrier()
    return a_smem, s_smem


@gluon.jit
def woa_stage(mb, task, ops, FROM_CORE: gl.constexpr, STAGE: gl.constexpr):
    """Run task ``task`` of woa: 32 columns of a group.

    Task ``task`` of woa: a group's columns ``32 (c % 32) ..`` (group
    ``c // 32``) of 16-row tile ``task // C`` (``c = task % C``, ``C`` the
    tasks of a tile). With ``FROM_CORE`` its input is the attention core's
    E4M3 output (``core.py``'s ``xo8``), else ``ops.attn`` rounded here.
    """
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    NW: gl.constexpr = gl.num_warps()
    GROUPS: gl.constexpr = GROUP_K // 32
    BLOCKS: gl.constexpr = O_RANK // COLUMNS
    C: gl.constexpr = schedule.stage_tasks(mb.plan, "woa") // tiles_n(R)
    tile = task // C
    c = task % C
    cb = c % BLOCKS
    g = c // BLOCKS
    mfma: gl.constexpr = shared._mfma_layout(NW)
    sbn = g * O_RANK + cb * COLUMNS + gl.arange(0, COLUMNS, gl.SliceLayout(0, mfma))
    # The weights issue before the wait on the attention output.
    wts = shared._issue_groups(
        ops.woa, sbn * GROUP_K, ops.woa_s, sbn * GROUPS, COLUMNS, GROUPS
    )
    width: gl.constexpr = O_RANK * (8 // schedule.dims(mb.plan).world)
    if FROM_CORE and R <= 8:
        # One atc task's flag throttles the poll; then the group's tagged
        # pairs (core.atc_stage) straight into LDS.
        HB: gl.constexpr = 64 // schedule.dims(mb.plan).world // core.BLOCK_H
        DB: gl.constexpr = schedule.stage_tasks(mb.plan, "atc") // (R * HB)
        hl = gl.arange(0, 64 * NW, mailbox.lane_layout(NW))
        mb.pre_poll("xof", mb.row_offset(R - 1 + hl * 0) + HB * DB - 1)
        mb.stamp(STAGE, trace.READY)
        if core.xo_zs(mb.plan):
            # Zero-sentinel words (core.att_zs): wob zeroes them.
            a_smem, s_smem = shared.poll_steps(
                mb,
                "xoz",
                GROUP_K // 4,
                GROUPS,
                False,
                g * core.XO8P_GROUP,
                core.xo_zs_row(schedule.world(mb.plan)),
            )
        else:
            a_smem, s_smem = shared.poll_steps(
                mb, "xo8p", GROUP_K // 4, GROUPS, False, g * core.XO8P_GROUP
            )
    elif FROM_CORE:
        HEADS: gl.constexpr = 64 // schedule.dims(mb.plan).world
        core.wait_output(mb, R, HEADS)
        mb.stamp(STAGE, trace.READY)
        a_smem, s_smem = shared.stage_tile(
            mb,
            mb._words("xo8"),
            tile,
            g * GROUP_K,
            HEADS * core.HEAD_DIM + g * GROUPS,
            1,
            GROUPS,
            ".cv",
        )
    else:
        mb.stamp(STAGE, trace.READY)
        a_smem, s_smem = _quantize_input(ops, tile, g, R)
    gl_: gl.constexpr = moe_input._group_layout(NW)
    if FROM_CORE:
        # The chains' sum straight into the group layout (one LDS pass).
        acc = gl.convert_layout(shared._chain_sum_groups(a_smem, s_smem, wts), gl_)
    else:
        acc = shared._group_chain(
            a_smem, s_smem, wts, gl.zeros([16, COLUMNS], gl.float32, mfma)
        )
        acc = gl.convert_layout(acc, gl_)
    codes, e = moe_input._quantize_e4m3(acc.to(gl.bfloat16).to(gl.float32))
    # The words and exponents publish from the quantization's layouts.
    words = mx.pack_bytes(codes)  # [16, 8]
    wl: gl.constexpr = words.type.layout
    wr = tile * 16 + gl.arange(0, 16, gl.SliceLayout(1, wl))
    wj = gl.arange(0, 8, gl.SliceLayout(0, wl))
    el: gl.constexpr = e.type.layout
    er = tile * 16 + gl.arange(0, 16, el)
    if _wow_zs(mb.plan):
        # Zero-sentinel words (core.att_zs): wob polls them, router zeroes
        # them.
        ZW: gl.constexpr = wow_zs_row(schedule.world(mb.plan))
        mb.store_zs(
            "wowz",
            (wr * ZW + c * 8)[:, None] + wj[None, :],
            words,
            mask=(wr < R)[:, None],
        )
        mb.store_zs("wowz", er * ZW + width // 4 + c, e, mask=er < R)
    elif R > 1 and R <= 8:
        # Tagged pairs: wob polls them (shared.poll_steps).
        mb.put(
            "wowp",
            (mb.row_offset(wr) + c * 8)[:, None] + wj[None, :],
            words,
            mask=(wr < R)[:, None],
        )
        mb.put("wowp", mb.row_offset(er) + width // 4 + c, e, mask=er < R)
    else:
        mb.store_words(
            "wow",
            (2 * mb.row_offset(wr) + c * 8)[:, None] + wj[None, :],
            words,
            mask=(wr < R)[:, None],
        )
        mb.store_words("wow", 2 * mb.row_offset(er) + width // 4 + c, e, mask=er < R)
        mb.raise_flag("woqf", task)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def wob_stage(mb, task, ops, H: gl.constexpr, RANK: gl.constexpr, STAGE: gl.constexpr):
    """Run task ``task`` of wob: a tile's output columns.

    Task ``task`` of wob: output columns ``N c ..`` (``N`` = ``WOB_COLUMNS``)
    of 16-row tile ``task // C`` (``c = task % C``, ``C`` the tasks of a
    tile), to every rank's ``apart``.
    """
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    NW: gl.constexpr = gl.num_warps()
    W: gl.constexpr = schedule.world(mb.plan)
    K: gl.constexpr = O_RANK * (8 // schedule.dims(mb.plan).world)
    mfma: gl.constexpr = shared._mfma_layout(NW)
    N: gl.constexpr = WOB_COLUMNS
    C: gl.constexpr = H // N
    tile = task // C
    c = task % C
    sbn = c * N + gl.arange(0, N, gl.SliceLayout(0, mfma))
    wts = shared._issue_groups(ops.wob, sbn * K, ops.wob_s, sbn * (K // 32), N, K // 32)
    T: gl.constexpr = H // COLUMNS
    wl: gl.constexpr = gl.BlockedLayout([1, 1], [2, 32], [NW, 1], [1, 0])
    if _wow_zs(mb.plan):
        # Zero-sentinel words (core.att_zs): every wave polls one task's
        # exponent word of the last row first (one request a wave), then
        # every woa task's words in one poll.
        ZW: gl.constexpr = wow_zs_row(W)
        hl = gl.arange(0, 64 * NW, mailbox.lane_layout(NW))
        mb.poll_mixed(("wowz",), ((R - 1) * ZW + K // 4 + hl * 0,))
        a_smem, s_smem = shared.poll_steps(mb, "wowz", K // 4, K // 32, False, 0, ZW)
        mb.stamp(STAGE, trace.READY)
    elif R > 1 and R <= 8:
        # Every woa task's pairs in one poll (it spins), after wave 0 saw
        # one task's last pair (its exponent of the last row): the woa tasks
        # end together, and the poll throttles until then.
        hl = gl.arange(0, 64 * NW, mailbox.lane_layout(NW))
        mb.pre_poll("wowp", mb.row_offset(R - 1 + hl * 0) + K // 4 + hl * 0)
        a_smem, s_smem = shared.poll_steps(mb, "wowp", K // 4, K // 32, False)
        mb.stamp(STAGE, trace.READY)
    else:
        lanes: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
        # The woa tasks of this tile.
        mb.poll_flags("woqf", tile * (K // 32) + gl.arange(0, K // 32, lanes))
        gl.barrier()
        mb.stamp(STAGE, trace.READY)
        a_smem, s_smem = shared.stage_tile(
            mb, mb._words("wow"), tile, 0, K, 4, K // 32, ".cv"
        )
    # The chains' sum straight to pair words (one LDS pass).
    words = shared._chain_pair_words(a_smem, s_smem, wts, wl)  # [16, N / 2]
    mb.stamp(STAGE, trace.COMPUTED)
    wr = tile * 16 + gl.arange(0, 16, gl.SliceLayout(1, wl))
    wc = gl.arange(0, N // 2, gl.SliceLayout(0, wl))
    if schedule.token_parallel(mb.plan):
        # A row's partial to its owner alone (tagged pairs: its seam polls
        # them).
        O: gl.constexpr = schedule.owner_rows(mb.plan)
        row = mb.row_offset(wr) + RANK * (H // 2)
        index = row[:, None] + (c * (N // 2) + wc)[None, :]
        mb.put_lanes(
            "apart",
            (wr // O)[:, None] + index * 0,
            index,
            words,
            mask=(wr < R)[:, None],
        )
    elif R <= seam.PAIR_ROWS:
        row = mb.row_offset(wr) + RANK * (H // 2)
        index = row[:, None] + (c * (N // 2) + wc)[None, :]
        for p in gl.static_range(W):
            mb.put_peer("apart", p, index, words, mask=(wr < R)[:, None])
    else:
        row = 2 * mb.row_offset(wr) + RANK * (H // 2)
        index = row[:, None] + (c * (N // 2) + wc)[None, :]
        for p in gl.static_range(W):
            mb.store_words_peer("apart", p, index, words, mask=(wr < R)[:, None])
    if R > seam.PAIR_ROWS and not schedule.token_parallel(mb.plan):
        # Tile t's flags at t * MAX_WORLD T .. (seam.py).
        for j in gl.static_range(N // COLUMNS):
            mb.raise_flag_peers(
                "aflag",
                tile * (seam.MAX_WORLD * T) + RANK * T + c * (N // COLUMNS) + j,
            )
    if core.xo_zs(mb.plan):
        # wo_a's zero-sentinel input (xoz), a slice a task: this task's poll
        # saw every woa task's output, which each put past its poll of it.
        XW: gl.constexpr = R * core.xo_zs_row(W)
        TASKS: gl.constexpr = schedule.stage_tasks(mb.plan, "wob")
        CH: gl.constexpr = (XW + TASKS - 1) // TASKS
        zl: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
        zi = gl.arange(0, triton.next_power_of_2(CH), zl)
        mb.rearm_zs("xoz", task * CH + zi, mask=(zi < CH) & (task * CH + zi < XW))
    mb.stamp(STAGE, trace.END)
