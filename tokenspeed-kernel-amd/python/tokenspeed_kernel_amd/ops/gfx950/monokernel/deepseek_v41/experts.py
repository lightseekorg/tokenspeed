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

"""The routed MXFP4 experts of a DeepSeek V4.1 layer and the MoE output's
all-reduce, bit for bit TokenSpeed's gfx950 A4W4 slot-parallel direct decode
(``decode_stage1`` / ``decode_stage2``) and the regular all-reduce fold.

Every rank holds its ``inter`` of each expert's intermediate columns (MoE TP,
EP 1). The stages read the regular path's gdot128-shuffled weights and
CDNA4-swizzled scales in place, through the regular kernels' tile loaders.

* up, ``rows x 6 x (2 inter / N)`` tasks: route ``k`` of row ``r``, N of
  the interleaved gate / up columns (:func:`up_columns`: 64 for one row,
  else 128). One scaled-MFMA chain over the 40 K tiles in order
  (``decode_stage1``'s), then SwiGLU and the MXFP4 quantization of the N / 2
  intermediate values (its epilogue). Stores the E2M1 bytes and the
  exponents as words under one flag (``hw``).
* down, below ``EXPERT_DOWN_ROWS`` rows, ``rows x (H / N)`` tasks: ``N``
  output columns of row ``r`` (:func:`down_columns`: 64 for one row, else
  128), a flag a 64. Each route's chain over the intermediate's K tiles,
  rounded to BF16 and times the route weight rounded to BF16, added in
  route order (``decode_stage2``'s slot-parallel finalize), rounded to
  BF16: this rank's routed partial of the MoE output, to every rank's
  ``mpart`` with one flag a 64 columns (a 128-column task raises two).
* down, from ``EXPERT_DOWN_ROWS`` rows (expert-major), a task a unit of
  up's pick table (up to 16 picks of one expert) x ``DOWN_SUB`` blocks of
  ``DY_N`` columns: the expert's weight tiles stream once for all its
  picks, the task waits only on its picks' up flags. Each pick's route
  output (BF16 times the BF16 route weight) goes to ``dy`` under a flag
  (``dyflag``).
* dcb, ``rows x (H / (DY_N x DOWN_SUB))`` tasks (expert-major down only):
  a row's routes summed in route order in FP32 from ``dy``, rounded to
  BF16: the routed partial, to every rank's ``mpart`` with the flags as
  the row-major down's. It runs before red or join.
* red, ``H / 64`` tasks: each rank's routed partial plus its shared expert
  output (``shared.py``'s ``spart``, ``torch.add``'s rounding), folded in
  rank order (FP32, rounded once) for every row: the launch's output.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._extern import wave_uniform_i32
from tokenspeed_kernel_amd._triton import aggregate, gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.decode_common import (
    _direct_mxfp4_load_weight_tile,
    _direct_mxfp4_mfma,
    _direct_mxfp4_mfma_layouts,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.decode_stage1 import (
    _direct_swiglu_reduce,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.quantize_gluon import (
    _mxfp4_quantize_tile,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mx, schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (
    dims,
    moe_input,
    seam,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage, placement

TOP_K = gl.constexpr(dims.TOP_K)
LIMIT = gl.constexpr(dims.SWIGLU_LIMIT)
M_DUP = gl.constexpr(4)  # MFMA rows: the route's row in each
DOWN_N = gl.constexpr(64)  # output columns of a red task (a flag of down's)
KP = gl.constexpr(64)  # packed bytes of a K tile (128 values)
KS = gl.constexpr(4)  # scale groups of a K tile
# Prefetched K tiles of an up task's weights.
UP_DEPTH = gl.constexpr(10)
# Prefetched weight tiles of a down task (its routes' chains in order).
DOWN_DEPTH = gl.constexpr(10)
# Output columns of an expert-major down block (a unit's picks), and the
# blocks of a task: a task's polls and staged picks serve all its blocks.
DY_N = gl.constexpr(128)
DOWN_SUB = gl.constexpr(5)
# Rows from which down runs expert-major (five requests' DSpark verify
# blocks): a task a unit of picks of one expert, its weights streamed once
# for them, each pick's output to dy; a combine (dcb) then sums a row's
# picks. Fewer rows run a task a row, which streams the weights of all the
# row's routes: with few picks an expert, the units save few weight reads
# and the combine costs more than they save.
EXPERT_DOWN_ROWS = 30


def up_columns(rows: int) -> int:
    """Interleaved gate / up columns of an up task: 64 for one row (more
    tasks for the grid), else 128 (every wave a 16-column tile)."""
    return 64 if rows == 1 else 128


@gluon.constexpr_function
def up_n(rows):
    """:func:`up_columns` at compile time (the JIT scanner refuses a call to
    a plain helper)."""
    return 64 if int(rows) == 1 else 128


def down_columns(rows: int) -> int:
    """Return the output columns of a down task.

    Output columns of a down task: 64 for one row (more tasks for the
    grid), else 128 (every wave a 16-column tile; fewer rounds).
    """
    return 64 if rows == 1 else 128


@gluon.constexpr_function
def down_n(rows):
    """:func:`down_columns` at compile time."""
    return 64 if int(rows) == 1 else 128


def up_blocks(inter: int, rows: int) -> int:
    return 2 * inter // up_columns(rows)


def expert_down(rows: int, hidden: int) -> bool:
    """Whether down runs expert-major (``EXPERT_DOWN_ROWS``): its tasks
    cover the hidden columns in blocks of ``DOWN_SUB`` x ``DY_N``."""
    return rows >= EXPERT_DOWN_ROWS and hidden % (int(DY_N) * int(DOWN_SUB)) == 0


def chain_words(inter: int) -> int:
    """Words of a route's intermediate in ``hw``: the E2M1 bytes, then a
    word an exponent."""
    return inter // 8 + inter // 32


def regions(hidden: int, inter: int) -> tuple[tuple[str, int], ...]:
    return (
        ("hw", -(-dims.TOP_K * chain_words(inter) // 2)),  # words
        # A flag an up task, sized for the narrowest tasks: every plan lays
        # the scratch out alike.
        ("hflag", dims.TOP_K * up_blocks(inter, 1)),
        # [source rank][H / 2 words] (words)
        ("mpart", int(seam.MAX_WORLD) * hidden // 4),
        # [source rank][64 columns]: a down task raises one flag a 64 columns.
        ("mflag", int(seam.MAX_WORLD) * (hidden // int(DOWN_N))),
        # [route][H / 2 words]: a pick's BF16 down output (expert-major).
        ("dy", dims.TOP_K * hidden // 4),
        # [route][down task block]: a flag an expert-major down task's pick.
        ("dyflag", dims.TOP_K * (hidden // (int(DY_N) * int(DOWN_SUB)))),
    )


PEERS = ("mpart", "mflag")
FLAGS = ("mflag",)


def stages(
    bases: dict[str, int], rows: int, hidden: int, inter: int
) -> tuple[Stage, ...]:
    up, down, dcb, red = placement(bases, ("up", "down", "dcb", "red"))
    if expert_down(rows, hidden):
        downs = (
            # A task a (unit of picks, DOWN_SUB DY_N columns); units as
            # up's, at most a unit a pick.
            Stage(
                "down",
                rows * dims.TOP_K * (hidden // (int(DY_N) * int(DOWN_SUB))),
                down,
                reads=("rt", "hw", "hflag"),
                writes=("dy", "dyflag"),
            ),
            Stage(
                "dcb",
                rows * (hidden // (int(DY_N) * int(DOWN_SUB))),
                dcb,
                reads=("dy", "dyflag"),
                writes=("mpart", "mflag"),
            ),
        )
    else:
        downs = (
            Stage(
                "down",
                rows * (hidden // down_columns(rows)),
                down,
                reads=("rt", "hw", "hflag"),
                writes=("mpart", "mflag"),
            ),
        )
    return (
        Stage(
            "up",
            rows * dims.TOP_K * up_blocks(inter, rows),
            up,
            reads=("rt", "xw", "xflag"),
            writes=("hw", "hflag"),
        ),
        *downs,
        Stage(
            "red",
            hidden // int(DOWN_N),
            red,
            reads=("mpart", "mflag", "spart", "sflag"),
        ),
    )


@aggregate
class ExpertOps:
    w13: gl.tensor  # uint8 [E, H / 2, 2 inter] gdot128-shuffled
    w13_scale: gl.tensor  # uint8 CDNA4-swizzled [E, ., .]
    w2: gl.tensor  # uint8 [E, inter / 2 (padded), H] gdot128-shuffled
    w2_scale: gl.tensor  # uint8 CDNA4-swizzled
    x_out: gl.tensor  # BF16 [R, H] the launch's output
    w13_stride_e: gl.tensor | gl.constexpr  # bytes between experts of w13
    w13s_stride_e: gl.tensor | gl.constexpr
    w13s_stride_lin: gl.tensor | gl.constexpr
    w13s_stride_nb: gl.tensor | gl.constexpr
    w2_stride_e: gl.tensor | gl.constexpr
    w2s_stride_e: gl.tensor | gl.constexpr
    w2s_stride_lin: gl.tensor | gl.constexpr
    w2s_stride_nb: gl.tensor | gl.constexpr


@gluon.jit
def _stage_tiles(
    ptr,
    code0,
    scale0,
    TILES: gl.constexpr,
    TPR: gl.constexpr,
    ROUTE_BYTES: gl.constexpr,
    SCALE_STRIDE: gl.constexpr,
    K_BYTES: gl.constexpr,
    K_SCALES: gl.constexpr,
):
    """Copy ``TILES`` MXFP4 K tiles into LDS, past the caches, in one round
    trip, each repeated on the ``M_DUP`` MFMA rows. Tile ``i`` is K tile
    ``i % TPR`` of route ``i // TPR``: its 64 bytes at ``code0 + route *
    ROUTE_BYTES + 64 kt``, its 4 exponents ``SCALE_STRIDE`` bytes apart from
    ``scale0 + route * ROUTE_BYTES + 4 kt SCALE_STRIDE``. Bytes past a
    route's ``K_BYTES`` (exponents past ``K_SCALES``) read as 0 (127).
    Returns the ``[TP M_DUP, 64]`` and ``[TP M_DUP, 4]`` descriptors: tile
    ``i`` is rows ``M_DUP i ..`` (``slice``)."""
    TP: gl.constexpr = triton.next_power_of_2(TILES)
    NW: gl.constexpr = gl.num_warps()
    # Each byte loads once; the MFMA rows' copies are made in registers.
    l2: gl.constexpr = gl.BlockedLayout([1, 16], [16, 4], [NW, 1], [1, 0])
    t2 = gl.arange(0, TP, gl.SliceLayout(1, l2))[:, None]
    j2 = gl.arange(0, KP, gl.SliceLayout(0, l2))[None, :]
    kb = (t2 % TPR) * KP + j2
    codes = gl.amd.cdna4.buffer_load(
        ptr,
        code0 + (t2 // TPR) * ROUTE_BYTES + kb,
        mask=(t2 < TILES) & (kb < K_BYTES),
        other=0,
        cache=".cv",
    )
    l3: gl.constexpr = gl.BlockedLayout([1, 1, 16], [16, 1, 4], [NW, 1, 1], [2, 1, 0])
    codes = gl.convert_layout(codes, gl.SliceLayout(1, l3))
    codes, _ = gl.broadcast(
        gl.expand_dims(codes, 1), gl.zeros([TP, M_DUP, KP], gl.uint8, l3)
    )
    ls2: gl.constexpr = gl.BlockedLayout([1, 4], [64, 1], [NW, 1], [1, 0])
    ts = gl.arange(0, TP, gl.SliceLayout(1, ls2))[:, None]
    js = gl.arange(0, KS, gl.SliceLayout(0, ls2))[None, :]
    ks = (ts % TPR) * KS + js
    scales = gl.amd.cdna4.buffer_load(
        ptr,
        scale0 + (ts // TPR) * ROUTE_BYTES + ks * SCALE_STRIDE,
        mask=(ts < TILES) & (ks < K_SCALES),
        other=127,
        cache=".cv",
    )
    ls: gl.constexpr = gl.BlockedLayout([1, 1, 4], [16, 4, 1], [NW, 1, 1], [2, 1, 0])
    scales = gl.convert_layout(scales, gl.SliceLayout(1, ls))
    scales, _ = gl.broadcast(
        gl.expand_dims(scales, 1), gl.zeros([TP, M_DUP, KS], gl.uint8, ls)
    )
    flat2: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    a_smem = gl.allocate_shared_memory(gl.uint8, [TP * M_DUP, KP], flat2)
    s_smem = gl.allocate_shared_memory(gl.uint8, [TP * M_DUP, KS], flat2)
    a_smem.store(gl.reshape(codes, [TP * M_DUP, KP]))
    s_smem.store(gl.reshape(scales, [TP * M_DUP, KS]))
    gl.barrier()
    return a_smem, s_smem


@gluon.jit
def _route(mb, k):
    """Row ``mb``'s route ``k``: its expert (wave-uniform) and FP32 weight."""
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    i = gl.arange(0, 2, lanes)
    got = mb.poll("rt", k + i * TOP_K)
    expert = gl.sum(gl.where(i == 0, got, 0), axis=0)
    weight = gl.sum(gl.where(i == 1, got, 0), axis=0).to(gl.float32, bitcast=True)
    return wave_uniform_i32(expert), weight


@gluon.constexpr_function
def up_rows(rows):
    """MFMA rows of a multi-row up task: every row's pick of one expert."""
    return 8 if int(rows) <= 8 else 16


@gluon.jit
def pick_table(mb):
    """Build the launch's units of picks once a CTA.

    The launch's picks (row-major, route-minor) as units of ``M`` picks of
    one expert (:func:`up_rows`), for all the CTA's up tasks. Pick ``p``'s
    code is ``M u + j``: place ``j`` of unit ``u`` (units in leading-pick
    order; an expert with more than ``M`` picks has a unit for each ``M`` of
    them), -1 past the picks; its expert is ``expert_smem[p]``.

    Args:
        mb: The launch's mailbox. Its plan gives the rows; the router's
            ``rt`` region holds each row's ``TOP_K`` expert picks, which
            this polls.

    Returns:
        ``(code_smem, expert_smem, units)``: the shared-memory int32 arrays
        of the picks' codes and experts (one entry a pick, padded to a power
        of two), and ``units``, the total number of live units.
    """
    R: gl.constexpr = schedule.rows(mb.plan)
    M: gl.constexpr = up_rows(R)
    P: gl.constexpr = R * TOP_K
    PP: gl.constexpr = triton.next_power_of_2(P)
    NW: gl.constexpr = gl.num_warps()
    l2: gl.constexpr = gl.BlockedLayout([1, 1], [8, 8], [NW, 1], [1, 0])
    cl: gl.constexpr = gl.SliceLayout(0, l2)
    sl: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    p = gl.arange(0, PP, gl.SliceLayout(1, l2))
    got = mb.poll("rt", mb.row_offset(gl.minimum(p // TOP_K, R - 1)) + p % TOP_K)
    ep = gl.where(p < P, got, -1 - p)
    # The pairwise passes run over chunks of QC columns from LDS: a [PP, PP]
    # pass held PP / 512 x PP values a thread (512 at 48 rows) and spilled.
    QC: gl.constexpr = 64 if PP > 64 else PP
    ep_smem = gl.allocate_shared_memory(gl.int32, [PP], sl)
    ep_smem.store(ep)
    gl.barrier()
    # A pick's rank among its expert's picks; a unit's lead has rank M i.
    rank = gl.zeros([PP], gl.int32, gl.SliceLayout(1, l2))
    for c in gl.static_range(PP // QC):
        q = c * QC + gl.arange(0, QC, cl)
        eq = ep_smem.slice(c * QC, QC).load(cl)
        same = (ep[:, None] == eq[None, :]) & (q[None, :] < p[:, None])
        rank += gl.sum(gl.where(same, 1, 0), axis=1)
    lead = ((rank % M == 0) & (p < P)).to(gl.int32)
    lead_smem = gl.allocate_shared_memory(gl.int32, [PP], sl)
    rank_smem = gl.allocate_shared_memory(gl.int32, [PP], sl)
    lead_smem.store(lead)
    rank_smem.store(rank)
    gl.barrier()
    # A lead's place among the leads.
    first = gl.zeros([PP], gl.int32, gl.SliceLayout(1, l2))
    for c in gl.static_range(PP // QC):
        q = c * QC + gl.arange(0, QC, cl)
        lq = lead_smem.slice(c * QC, QC).load(cl)
        first += gl.sum(gl.where(q[None, :] < p[:, None], lq[None, :], 0), axis=1)
    first_smem = gl.allocate_shared_memory(gl.int32, [PP], sl)
    first_smem.store(first)
    gl.barrier()
    # A pick's unit: its unit's lead's place.
    unit = gl.zeros([PP], gl.int32, gl.SliceLayout(1, l2))
    for c in gl.static_range(PP // QC):
        eq = ep_smem.slice(c * QC, QC).load(cl)
        lq = lead_smem.slice(c * QC, QC).load(cl)
        rq = rank_smem.slice(c * QC, QC).load(cl)
        fq = first_smem.slice(c * QC, QC).load(cl)
        mine = (
            (ep[:, None] == eq[None, :])
            & (lq[None, :] > 0)
            & (rq[None, :] == (rank - rank % M)[:, None])
        )
        unit += gl.sum(gl.where(mine, fq[None, :], 0), axis=1)
    code = gl.where(p < P, unit * M + rank % M, -1)
    code_smem = gl.allocate_shared_memory(gl.int32, [PP], sl)
    expert_smem = gl.allocate_shared_memory(gl.int32, [PP], sl)
    code_smem.store(code)
    expert_smem.store(ep)
    gl.barrier()
    return code_smem, expert_smem, gl.sum(lead, axis=0)


@gluon.jit
def _unit_picks(table, u, M: gl.constexpr):
    """Return unit ``u`` of :func:`pick_table`.

    Returns ``(active, expert, rows, routes, live)``, the last three
    ``[M]``.
    """
    code_smem, expert_smem, units = table
    PP: gl.constexpr = code_smem.shape[0]
    NW: gl.constexpr = gl.num_warps()
    lm: gl.constexpr = gl.BlockedLayout([1, 1], [4, 16], [1, NW], [1, 0])
    cl: gl.constexpr = gl.SliceLayout(0, lm)
    code = code_smem.load(cl)
    j = gl.arange(0, M, gl.SliceLayout(1, lm))[:, None]
    pm = gl.arange(0, PP, cl)
    sel = code[None, :] == u * M + j
    rows = gl.sum(gl.where(sel, pm[None, :] // TOP_K, 0), axis=1)
    routes = gl.sum(gl.where(sel, pm[None, :] % TOP_K, 0), axis=1)
    live = gl.sum(gl.where(sel, 1, 0), axis=1) > 0
    expert = gl.max(gl.where(code == u * M, expert_smem.load(cl), 0), axis=0)
    return u < units, wave_uniform_i32(expert), rows, routes, live


@gluon.jit
def live_rounds(table, task, rounds, NB: gl.constexpr, G: gl.constexpr):
    """Cut a CTA's stage rounds to those that reach a unit.

    ``rounds`` cut to the rounds of a CTA's ``task, task + G, ..`` of a
    stage of ``NB`` tasks a unit of :func:`pick_table` that reach a unit.
    """
    units = table[2]
    return gl.minimum(rounds, gl.maximum(units * NB - task + G - 1, 0) // G)


@gluon.jit
def _stage_rows(
    xb,
    row_bytes,
    live,
    code0,
    scale0,
    NKT: gl.constexpr,
    K_SCALES: gl.constexpr,
    K_BYTES: gl.constexpr,
    SCALE_STRIDE: gl.constexpr,
):
    """Copy the MXFP4 K tiles of ``M`` rows (row ``j`` at byte ``row_bytes[j]``
    of ``xb``, its codes from ``code0`` and exponents ``SCALE_STRIDE`` bytes
    apart from ``scale0``) into LDS, past the caches: tile ``kt`` is rows
    ``M kt ..``. Dead rows, bytes past ``K_BYTES`` and exponents past
    ``K_SCALES`` read as 0 (exponent 127)."""
    M: gl.constexpr = row_bytes.shape[0]
    TP: gl.constexpr = triton.next_power_of_2(NKT)
    NW: gl.constexpr = gl.num_warps()
    l3: gl.constexpr = gl.BlockedLayout([1, 1, 16], [16, 1, 4], [NW, 1, 1], [2, 1, 0])
    t3 = gl.arange(0, TP, gl.SliceLayout(1, gl.SliceLayout(2, l3)))[:, None, None]
    b3 = gl.arange(0, KP, gl.SliceLayout(0, gl.SliceLayout(1, l3)))[None, None, :]
    rb3 = gl.convert_layout(row_bytes, gl.SliceLayout(0, gl.SliceLayout(2, l3)))
    lv3 = gl.convert_layout(live, gl.SliceLayout(0, gl.SliceLayout(2, l3)))
    codes = gl.amd.cdna4.buffer_load(
        xb,
        rb3[None, :, None] + code0 + t3 * KP + b3,
        mask=(t3 < NKT) & lv3[None, :, None] & (t3 * KP + b3 < K_BYTES),
        other=0,
        cache=".cv",
    )
    ls: gl.constexpr = gl.BlockedLayout([1, 1, 4], [16, 4, 1], [NW, 1, 1], [2, 1, 0])
    ts = gl.arange(0, TP, gl.SliceLayout(1, gl.SliceLayout(2, ls)))[:, None, None]
    js = gl.arange(0, KS, gl.SliceLayout(0, gl.SliceLayout(1, ls)))[None, None, :]
    rs3 = gl.convert_layout(row_bytes, gl.SliceLayout(0, gl.SliceLayout(2, ls)))
    lvs = gl.convert_layout(live, gl.SliceLayout(0, gl.SliceLayout(2, ls)))
    scales = gl.amd.cdna4.buffer_load(
        xb,
        rs3[None, :, None] + scale0 + (ts * KS + js) * SCALE_STRIDE,
        mask=(ts * KS + js < K_SCALES) & lvs[None, :, None],
        other=127,
        cache=".cv",
    )
    flat2: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    a_smem = gl.allocate_shared_memory(gl.uint8, [TP * M, KP], flat2)
    s_smem = gl.allocate_shared_memory(gl.uint8, [TP * M, KS], flat2)
    a_smem.store(gl.reshape(codes, [TP * M, KP]))
    s_smem.store(gl.reshape(scales, [TP * M, KS]))
    gl.barrier()
    return a_smem, s_smem


@gluon.jit
def up_stage(
    mb, task, ops, H: gl.constexpr, INTER: gl.constexpr, table, STAGE: gl.constexpr
):
    """Run task ``task`` of up.

    ``table`` is the result of :func:`pick_table` for more than one row, and
    None for one row.
    """
    if schedule.rows(mb.plan) > 1:
        _up_stage_slots(mb, task, ops, H, INTER, table, STAGE)
    else:
        _up_stage_route(mb, task, ops, H, INTER, STAGE)


@gluon.jit
def _up_stage_slots(
    mb, task, ops, H: gl.constexpr, INTER: gl.constexpr, table, STAGE: gl.constexpr
):
    """Run task ``task`` of up past one row.

    The task runs unit ``task // NB`` of the launch's experts (``table``,
    :func:`pick_table`), every row of the unit on its own MFMA row (each row
    the chain of a route's task, bit for bit); no work past the last unit.
    """
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    M: gl.constexpr = up_rows(R)
    UP_N: gl.constexpr = up_n(R)
    NB: gl.constexpr = 2 * INTER // UP_N
    u = task // NB
    nb = task % NB
    active, expert, rows, routes, live = _unit_picks(table, u, M)
    if active:
        layouts: gl.constexpr = _direct_mxfp4_mfma_layouts(M, UP_N, KS, gl.num_warps())
        mfma: gl.constexpr = layouts[0]
        dot_a: gl.constexpr = layouts[1]
        dot_b: gl.constexpr = layouts[2]
        a_scale_l: gl.constexpr = layouts[3]
        b_scale_l: gl.constexpr = layouts[4]
        bk = gl.arange(0, KP, gl.SliceLayout(1, dot_b))[:, None]
        bn = gl.arange(0, UP_N, gl.SliceLayout(0, dot_b))[None, :]
        bsn = gl.arange(0, UP_N, gl.SliceLayout(1, b_scale_l))[:, None]
        bsk = gl.arange(0, KS, gl.SliceLayout(0, b_scale_l))[None, :]
        n_cols = nb * UP_N + bn
        n_cols_s = nb * UP_N + bsn
        w_off = expert.to(gl.int64) * ops.w13_stride_e
        s_off = expert.to(gl.int64) * ops.w13s_stride_e
        NKT: gl.constexpr = H // 128
        K_PACKED: gl.constexpr = H // 2
        N_PHYS: gl.constexpr = 2 * INTER
        DEPTH: gl.constexpr = UP_DEPTH
        weights = ()
        for kt in gl.static_range(DEPTH):
            weights += (
                _direct_mxfp4_load_weight_tile(
                    kt,
                    bk,
                    bsk,
                    ops.w13,
                    ops.w13_scale,
                    w_off,
                    s_off,
                    n_cols,
                    n_cols_s,
                    ops.w13s_stride_lin,
                    ops.w13s_stride_nb,
                    N_PHYS,
                    H,
                    2 * INTER,
                    K_PACKED,
                    KP,
                    KS,
                    True,
                    PAIR_SCALES=False,
                    PAIR_N=False,
                ),
            )
        lanes: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
        q = gl.arange(0, triton.next_power_of_2(H // moe_input.COLUMNS), lanes)
        mb.poll_flags("xflag", gl.minimum(q, H // moe_input.COLUMNS - 1))
        gl.barrier()
        mb.stamp(STAGE, trace.READY)
        xb = mb._words("xw").to(gl.pointer_type(gl.uint8), bitcast=True)
        a_smem, s_smem = _stage_rows(
            xb,
            8 * mb.row_offset(rows),
            live,
            4 * moe_input.x4_word(H),
            4 * moe_input.x4s_word(H),
            NKT,
            H // 32,
            K_PACKED,
            1,
        )
        acc = gl.zeros((M, UP_N), dtype=gl.float32, layout=mfma)
        for kt in gl.static_range(NKT):
            if kt + DEPTH < NKT:
                weights += (
                    _direct_mxfp4_load_weight_tile(
                        kt + DEPTH,
                        bk,
                        bsk,
                        ops.w13,
                        ops.w13_scale,
                        w_off,
                        s_off,
                        n_cols,
                        n_cols_s,
                        ops.w13s_stride_lin,
                        ops.w13s_stride_nb,
                        N_PHYS,
                        H,
                        2 * INTER,
                        K_PACKED,
                        KP,
                        KS,
                        True,
                        PAIR_SCALES=False,
                        PAIR_N=False,
                    ),
                )
            a = a_smem.slice(kt * M, M, 0).load(dot_a)
            a_s = s_smem.slice(kt * M, M, 0).load(a_scale_l)
            acc = _direct_mxfp4_mfma(acc, a, weights[kt][0], a_s, weights[kt][1])
        mb.stamp(STAGE, trace.COMPUTED)
        OUT: gl.constexpr = UP_N // 2
        out = _direct_swiglu_reduce(acc, 1.0, LIMIT, 0.0, OUT)
        packed, scale = _mxfp4_quantize_tile(out)
        words = mx.pack_bytes(packed)  # [M, OUT / 8]
        CW: gl.constexpr = INTER // 8 + INTER // 32
        wl: gl.constexpr = gl.BlockedLayout(
            [1, 4], [16, 4], [gl.num_warps(), 1], [1, 0]
        )
        words = gl.convert_layout(words, wl)
        wj = gl.arange(0, OUT // 8, gl.SliceLayout(0, wl))[None, :]
        base = 2 * mb.row_offset(rows) + routes * CW
        wbase = gl.convert_layout(base, gl.SliceLayout(1, wl))[:, None]
        wlive = gl.convert_layout(live, gl.SliceLayout(1, wl))[:, None]
        mb.store_words("hw", wbase + nb * (OUT // 8) + wj, words, mask=wlive)
        sl: gl.constexpr = gl.BlockedLayout(
            [1, 1], [32, 2], [gl.num_warps(), 1], [1, 0]
        )
        scale = gl.convert_layout(scale.to(gl.int32), sl)
        sj = gl.arange(0, OUT // 32, gl.SliceLayout(0, sl))[None, :]
        sbase = gl.convert_layout(base, gl.SliceLayout(1, sl))[:, None]
        slive = gl.convert_layout(live, gl.SliceLayout(1, sl))[:, None]
        mb.store_words(
            "hw", sbase + INTER // 8 + nb * (OUT // 32) + sj, scale, mask=slive
        )
        # A flag a pick: route k's block nb of the pick's row.
        fl: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
        flag = gl.convert_layout(mb.row_offset(rows) + routes * NB + nb, fl)
        flive = gl.convert_layout(live, fl)
        jj = gl.arange(0, M, fl)
        indices = ()
        masks = ()
        for i in gl.static_range(M):
            indices += (gl.sum(gl.where(jj == i, flag, 0), axis=0),)
            masks += (gl.sum(gl.where((jj == i) & flive, 1, 0), axis=0) > 0,)
        mb.raise_flags("hflag", indices, masks)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _up_stage_route(
    mb, task, ops, H: gl.constexpr, INTER: gl.constexpr, STAGE: gl.constexpr
):
    """Task ``task`` of up at one row: a route's block."""
    mb.stamp(STAGE, trace.START)
    UP_N: gl.constexpr = up_n(schedule.rows(mb.plan))
    NB: gl.constexpr = 2 * INTER // UP_N
    chain = task // NB
    nb = task % NB
    r = chain // TOP_K
    k = chain % TOP_K
    mr = mb.row(r)
    layouts: gl.constexpr = _direct_mxfp4_mfma_layouts(M_DUP, UP_N, KS, gl.num_warps())
    mfma: gl.constexpr = layouts[0]
    dot_a: gl.constexpr = layouts[1]
    dot_b: gl.constexpr = layouts[2]
    a_scale_l: gl.constexpr = layouts[3]
    b_scale_l: gl.constexpr = layouts[4]
    bk = gl.arange(0, KP, gl.SliceLayout(1, dot_b))[:, None]
    bn = gl.arange(0, UP_N, gl.SliceLayout(0, dot_b))[None, :]
    bsn = gl.arange(0, UP_N, gl.SliceLayout(1, b_scale_l))[:, None]
    bsk = gl.arange(0, KS, gl.SliceLayout(0, b_scale_l))[None, :]
    n_cols = nb * UP_N + bn
    n_cols_s = nb * UP_N + bsn
    expert, _ = _route(mr, k)
    w_off = expert.to(gl.int64) * ops.w13_stride_e
    s_off = expert.to(gl.int64) * ops.w13s_stride_e
    NKT: gl.constexpr = H // 128
    K_PACKED: gl.constexpr = H // 2
    N_PHYS: gl.constexpr = 2 * INTER
    DEPTH: gl.constexpr = UP_DEPTH
    weights = ()
    for kt in gl.static_range(DEPTH):
        weights += (
            _direct_mxfp4_load_weight_tile(
                kt,
                bk,
                bsk,
                ops.w13,
                ops.w13_scale,
                w_off,
                s_off,
                n_cols,
                n_cols_s,
                ops.w13s_stride_lin,
                ops.w13s_stride_nb,
                N_PHYS,
                H,
                2 * INTER,
                K_PACKED,
                KP,
                KS,
                False,
                PAIR_SCALES=False,
                PAIR_N=False,
            ),
        )
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    q = gl.arange(0, triton.next_power_of_2(H // moe_input.COLUMNS), lanes)
    mb.poll_flags("xflag", gl.minimum(q, H // moe_input.COLUMNS - 1))
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    xb = mr._words("xw").to(gl.pointer_type(gl.uint8), bitcast=True)
    a_smem, s_smem = _stage_tiles(
        xb,
        4 * moe_input.x4_word(H),
        4 * moe_input.x4s_word(H),
        NKT,
        NKT,
        0,
        1,
        K_PACKED,
        H // 32,
    )
    acc = gl.zeros((M_DUP, UP_N), dtype=gl.float32, layout=mfma)
    for kt in gl.static_range(NKT):
        if kt + DEPTH < NKT:
            weights += (
                _direct_mxfp4_load_weight_tile(
                    kt + DEPTH,
                    bk,
                    bsk,
                    ops.w13,
                    ops.w13_scale,
                    w_off,
                    s_off,
                    n_cols,
                    n_cols_s,
                    ops.w13s_stride_lin,
                    ops.w13s_stride_nb,
                    N_PHYS,
                    H,
                    2 * INTER,
                    K_PACKED,
                    KP,
                    KS,
                    False,
                    PAIR_SCALES=False,
                    PAIR_N=False,
                ),
            )
        a = a_smem.slice(kt * M_DUP, M_DUP, 0).load(dot_a)
        a_s = s_smem.slice(kt * M_DUP, M_DUP, 0).load(a_scale_l)
        acc = _direct_mxfp4_mfma(acc, a, weights[kt][0], a_s, weights[kt][1])
    mb.stamp(STAGE, trace.COMPUTED)
    OUT: gl.constexpr = UP_N // 2  # intermediate values of the task
    out = _direct_swiglu_reduce(acc, 1.0, LIMIT, 0.0, OUT)
    packed, scale = _mxfp4_quantize_tile(out)
    words = mx.pack_bytes(packed)  # [M_DUP, OUT / 8]
    wl: gl.constexpr = gl.BlockedLayout([1, 4], [16, 4], [gl.num_warps(), 1], [1, 0])
    words = gl.convert_layout(words, wl)
    wr = gl.arange(0, M_DUP, gl.SliceLayout(1, wl))[:, None]
    wj = gl.arange(0, OUT // 8, gl.SliceLayout(0, wl))[None, :]
    CW: gl.constexpr = INTER // 8 + INTER // 32
    mr.store_words("hw", k * CW + nb * (OUT // 8) + wj + wr * 0, words, mask=wr == 0)
    sl: gl.constexpr = gl.BlockedLayout([1, 1], [32, 2], [gl.num_warps(), 1], [1, 0])
    scale = gl.convert_layout(scale.to(gl.int32), sl)
    sr = gl.arange(0, M_DUP, gl.SliceLayout(1, sl))[:, None]
    sj = gl.arange(0, OUT // 32, gl.SliceLayout(0, sl))[None, :]
    mr.store_words(
        "hw", k * CW + INTER // 8 + nb * (OUT // 32) + sj + sr * 0, scale, mask=sr == 0
    )
    mr.raise_flag("hflag", k * NB + nb)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def down_stage(
    mb,
    task,
    ops,
    H: gl.constexpr,
    INTER: gl.constexpr,
    RANK: gl.constexpr,
    STAGE: gl.constexpr,
):
    """Task ``task`` of down."""
    mb.stamp(STAGE, trace.START)
    DN: gl.constexpr = down_n(schedule.rows(mb.plan))
    NB: gl.constexpr = H // DN
    r = task // NB
    cb = task % NB
    mr = mb.row(r)
    layouts: gl.constexpr = _direct_mxfp4_mfma_layouts(M_DUP, DN, KS, gl.num_warps())
    mfma: gl.constexpr = layouts[0]
    dot_a: gl.constexpr = layouts[1]
    dot_b: gl.constexpr = layouts[2]
    a_scale_l: gl.constexpr = layouts[3]
    b_scale_l: gl.constexpr = layouts[4]
    bk = gl.arange(0, KP, gl.SliceLayout(1, dot_b))[:, None]
    bn = gl.arange(0, DN, gl.SliceLayout(0, dot_b))[None, :]
    bsn = gl.arange(0, DN, gl.SliceLayout(1, b_scale_l))[:, None]
    bsk = gl.arange(0, KS, gl.SliceLayout(0, b_scale_l))[None, :]
    n_cols = cb * DN + bn
    n_cols_s = cb * DN + bsn
    K_PACKED: gl.constexpr = INTER // 2
    NKT: gl.constexpr = (K_PACKED + KP - 1) // KP
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    i = gl.arange(0, 2 * 8, lanes)
    got = mr.poll("rt", gl.minimum(i, 2 * TOP_K - 1))
    gates = ()
    w_offs = ()
    s_offs = ()
    for k in gl.static_range(TOP_K):
        expert = wave_uniform_i32(gl.sum(gl.where(i == k, got, 0), axis=0))
        gate = gl.sum(gl.where(i == TOP_K + k, got, 0), axis=0).to(
            gl.float32, bitcast=True
        )
        gates += (gate,)
        w_offs += (expert.to(gl.int64) * ops.w2_stride_e,)
        s_offs += (expert.to(gl.int64) * ops.w2s_stride_e,)
    # The routes' weight tiles stream in chain order, DOWN_DEPTH ahead.
    NT: gl.constexpr = TOP_K * NKT
    tiles = ()
    for p in gl.static_range(DOWN_DEPTH):
        tiles += (
            _direct_mxfp4_load_weight_tile(
                p % NKT,
                bk,
                bsk,
                ops.w2,
                ops.w2_scale,
                w_offs[p // NKT],
                s_offs[p // NKT],
                n_cols,
                n_cols_s,
                ops.w2s_stride_lin,
                ops.w2s_stride_nb,
                H,
                INTER,
                H,
                K_PACKED,
                KP,
                KS,
                False,
                PAIR_SCALES=False,
                PAIR_N=False,
            ),
        )
    NF: gl.constexpr = TOP_K * (2 * INTER // up_n(schedule.rows(mb.plan)))
    f = gl.arange(0, triton.next_power_of_2(NF), lanes)
    mr.poll_flags("hflag", gl.minimum(f, NF - 1))
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    hb = mr._words("hw").to(gl.pointer_type(gl.uint8), bitcast=True)
    CW: gl.constexpr = INTER // 8 + INTER // 32
    # Every route's intermediate tiles, in LDS in one round trip.
    a_smem, s_smem = _stage_tiles(
        hb,
        0,
        4 * (INTER // 8),
        TOP_K * NKT,
        NKT,
        4 * CW,
        4,
        K_PACKED,
        INTER // 32,
    )
    total = gl.zeros((M_DUP, DN), dtype=gl.float32, layout=mfma)
    for k in gl.static_range(TOP_K):
        acc = gl.zeros((M_DUP, DN), dtype=gl.float32, layout=mfma)
        for kt in gl.static_range(NKT):
            if k * NKT + kt + DOWN_DEPTH < NT:
                tiles += (
                    _direct_mxfp4_load_weight_tile(
                        (k * NKT + kt + DOWN_DEPTH) % NKT,
                        bk,
                        bsk,
                        ops.w2,
                        ops.w2_scale,
                        w_offs[(k * NKT + kt + DOWN_DEPTH) // NKT],
                        s_offs[(k * NKT + kt + DOWN_DEPTH) // NKT],
                        n_cols,
                        n_cols_s,
                        ops.w2s_stride_lin,
                        ops.w2s_stride_nb,
                        H,
                        INTER,
                        H,
                        K_PACKED,
                        KP,
                        KS,
                        False,
                        PAIR_SCALES=False,
                        PAIR_N=False,
                    ),
                )
            t = tiles[k * NKT + kt]
            a = a_smem.slice((k * NKT + kt) * M_DUP, M_DUP, 0).load(dot_a)
            a_s = s_smem.slice((k * NKT + kt) * M_DUP, M_DUP, 0).load(a_scale_l)
            acc = _direct_mxfp4_mfma(acc, a, t[0], a_s, t[1])
        partial = acc.to(gl.bfloat16)
        total += (partial * gates[k].to(gl.bfloat16)).to(gl.float32)
    mb.stamp(STAGE, trace.COMPUTED)
    # The routed partial; the fold adds the shared expert's (``spart``).
    word = _row_words(total)
    wl: gl.constexpr = gl.BlockedLayout([1, 1], [1, 64], [gl.num_warps(), 1], [1, 0])
    word = gl.convert_layout(word, wl)
    wr = gl.arange(0, M_DUP, gl.SliceLayout(1, wl))[:, None]
    wc = gl.arange(0, DN // 2, gl.SliceLayout(0, wl))[None, :]
    W: gl.constexpr = schedule.world(mb.plan)
    index = RANK * (H // 2) + cb * (DN // 2) + wc + wr * 0
    for q in gl.static_range(W):
        mr.store_words_peer("mpart", q, index, word, mask=wr == 0)
    # A flag a 64 columns (red's and the join's unit).
    for j in gl.static_range(DN // DOWN_N):
        mr.raise_flag_peers("mflag", RANK * (H // DOWN_N) + cb * (DN // DOWN_N) + j)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _w2_block(ops, w_off, s_off, cb, H: gl.constexpr, INTER: gl.constexpr, layouts):
    """Issue the K tiles of ``w2``'s ``DY_N`` columns ``cb`` of one expert."""
    dot_b: gl.constexpr = layouts[2]
    b_scale_l: gl.constexpr = layouts[4]
    DN: gl.constexpr = DY_N
    bk = gl.arange(0, KP, gl.SliceLayout(1, dot_b))[:, None]
    bn = gl.arange(0, DN, gl.SliceLayout(0, dot_b))[None, :]
    bsn = gl.arange(0, DN, gl.SliceLayout(1, b_scale_l))[:, None]
    bsk = gl.arange(0, KS, gl.SliceLayout(0, b_scale_l))[None, :]
    K_PACKED: gl.constexpr = INTER // 2
    NKT: gl.constexpr = (K_PACKED + KP - 1) // KP
    tiles = ()
    for kt in gl.static_range(NKT):
        tiles += (
            _direct_mxfp4_load_weight_tile(
                kt,
                bk,
                bsk,
                ops.w2,
                ops.w2_scale,
                w_off,
                s_off,
                cb * DN + bn,
                cb * DN + bsn,
                ops.w2s_stride_lin,
                ops.w2s_stride_nb,
                H,
                INTER,
                H,
                K_PACKED,
                KP,
                KS,
                True,
                PAIR_SCALES=False,
                PAIR_N=False,
            ),
        )
    return tiles


@gluon.jit
def down_unit_stage(
    mb, task, ops, H: gl.constexpr, INTER: gl.constexpr, table, STAGE: gl.constexpr
):
    """Run task ``task`` of the expert-major down.

    The task runs ``DOWN_SUB`` blocks of ``DY_N`` columns, block ``task %
    NB`` of them, of unit ``task // NB`` of ``table`` (:func:`pick_table`):
    the expert's weights for them streamed once for every pick of the unit,
    each pick on its own MFMA row, the next block's weights in flight while
    one computes. A pick's output is down's for its route, BF16 times the
    BF16 gate, to ``dy``; a flag a pick then marks the task's columns.
    :func:`dcb_stage` sums a row's routes.
    """
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    M: gl.constexpr = up_rows(R)
    DN: gl.constexpr = DY_N
    NB: gl.constexpr = H // (DN * DOWN_SUB)
    u = task // NB
    tb = task % NB
    active, expert, rows, routes, live = _unit_picks(table, u, M)
    if active:
        layouts: gl.constexpr = _direct_mxfp4_mfma_layouts(M, DN, KS, gl.num_warps())
        mfma: gl.constexpr = layouts[0]
        dot_a: gl.constexpr = layouts[1]
        a_scale_l: gl.constexpr = layouts[3]
        w_off = expert.to(gl.int64) * ops.w2_stride_e
        s_off = expert.to(gl.int64) * ops.w2s_stride_e
        K_PACKED: gl.constexpr = INTER // 2
        NKT: gl.constexpr = (K_PACKED + KP - 1) // KP
        nxt = _w2_block(ops, w_off, s_off, tb * DOWN_SUB, H, INTER, layouts)
        # Every up block of every pick's route (a dead place polls the
        # unit's first pick's, which is live).
        NBU: gl.constexpr = 2 * INTER // up_n(R)
        fl: gl.constexpr = gl.BlockedLayout(
            [1, 1], [4, 16], [gl.num_warps(), 1], [1, 0]
        )
        fs: gl.constexpr = gl.SliceLayout(1, fl)
        fj = gl.arange(0, M, fs)
        fr = gl.convert_layout(rows, fs)
        fk = gl.convert_layout(routes, fs)
        fv = gl.convert_layout(live, fs)
        fr = gl.where(fv, fr, gl.sum(gl.where(fj == 0, fr, 0), axis=0))
        fk = gl.where(fv, fk, gl.sum(gl.where(fj == 0, fk, 0), axis=0))
        fb = gl.arange(0, triton.next_power_of_2(NBU), gl.SliceLayout(0, fl))[None, :]
        mb.poll_flags(
            "hflag",
            (mb.row_offset(fr) + fk * NBU)[:, None] + gl.minimum(fb, NBU - 1),
        )
        gl.barrier()
        mb.stamp(STAGE, trace.READY)
        CW: gl.constexpr = INTER // 8 + INTER // 32
        hb = mb._words("hw").to(gl.pointer_type(gl.uint8), bitcast=True)
        a_smem, s_smem = _stage_rows(
            hb,
            8 * mb.row_offset(rows) + 4 * CW * routes,
            live,
            0,
            4 * (INTER // 8),
            NKT,
            INTER // 32,
            K_PACKED,
            4,
        )
        gate = mb.poll("rt", mb.row_offset(rows) + TOP_K + routes).to(
            gl.float32, bitcast=True
        )
        # down_stage's rounding of a route: BF16, times the BF16 gate.
        g = gl.convert_layout(gate.to(gl.bfloat16), gl.SliceLayout(1, mfma))
        wl: gl.constexpr = gl.BlockedLayout(
            [1, 1], [1, 64], [gl.num_warps(), 1], [1, 0]
        )
        wc = gl.arange(0, DN // 2, gl.SliceLayout(0, wl))[None, :]
        wrow = gl.convert_layout(
            2 * mb.row_offset(rows) + routes * (H // 2), gl.SliceLayout(1, wl)
        )[:, None]
        wlive = gl.convert_layout(live, gl.SliceLayout(1, wl))[:, None]
        for sb in gl.static_range(DOWN_SUB):
            cur = nxt
            cb = tb * DOWN_SUB + sb
            if sb + 1 < DOWN_SUB:
                nxt = _w2_block(ops, w_off, s_off, cb + 1, H, INTER, layouts)
            acc = gl.zeros((M, DN), dtype=gl.float32, layout=mfma)
            for kt in gl.static_range(NKT):
                a = a_smem.slice(kt * M, M, 0).load(dot_a)
                a_s = s_smem.slice(kt * M, M, 0).load(a_scale_l)
                acc = _direct_mxfp4_mfma(acc, a, cur[kt][0], a_s, cur[kt][1])
            y = acc.to(gl.bfloat16) * g[:, None]
            words = gl.convert_layout(_row_words(y.to(gl.float32)), wl)
            mb.store_words("dy", wrow + cb * (DN // 2) + wc, words, mask=wlive)
        mb.stamp(STAGE, trace.COMPUTED)
        # A flag a pick: its route's columns of the task.
        lanes: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
        flag = gl.convert_layout(mb.row_offset(rows) + routes * NB + tb, lanes)
        flive = gl.convert_layout(live, lanes)
        jj = gl.arange(0, M, lanes)
        indices = ()
        masks = ()
        for i in gl.static_range(M):
            indices += (gl.sum(gl.where(jj == i, flag, 0), axis=0),)
            masks += (gl.sum(gl.where((jj == i) & flive, 1, 0), axis=0) > 0,)
        mb.raise_flags("dyflag", indices, masks)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def dcb_stage(mb, task, H: gl.constexpr, RANK: gl.constexpr, STAGE: gl.constexpr):
    """Run task ``task`` of the combine of the expert-major down.

    The ``DOWN_SUB`` blocks of ``DY_N`` columns of down's task block ``task
    % NB`` of row ``task // NB``: the row's routes' outputs (``dy``) summed
    in route order in FP32, as :func:`down_stage` sums them, then pushed to
    every rank as down's routed partial.
    """
    mb.stamp(STAGE, trace.START)
    DN: gl.constexpr = DY_N
    NB: gl.constexpr = H // (DN * DOWN_SUB)
    r = task // NB
    tb = task % NB
    mr = mb.row(r)
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    k = gl.arange(0, triton.next_power_of_2(TOP_K), lanes)
    mr.poll_flags("dyflag", gl.minimum(k, TOP_K - 1) * NB + tb)
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    wl: gl.constexpr = gl.BlockedLayout([1, 1], [1, 64], [gl.num_warps(), 1], [1, 0])
    wr = gl.arange(0, M_DUP, gl.SliceLayout(1, wl))[:, None]
    wc = gl.arange(0, DN // 2, gl.SliceLayout(0, wl))[None, :]
    W: gl.constexpr = schedule.world(mb.plan)
    for sb in gl.static_range(DOWN_SUB):
        cb = tb * DOWN_SUB + sb
        lo = gl.zeros((M_DUP, DN // 2), dtype=gl.float32, layout=wl)
        hi = gl.zeros((M_DUP, DN // 2), dtype=gl.float32, layout=wl)
        for q in gl.static_range(TOP_K):
            got = mr.load_words("dy", q * (H // 2) + cb * (DN // 2) + wc + wr * 0)
            lo += (got << 16).to(gl.float32, bitcast=True)
            hi += (got & -65536).to(gl.float32, bitcast=True)
        word = (lo.to(gl.bfloat16).to(gl.int16, bitcast=True).to(gl.int32) & 0xFFFF) | (
            hi.to(gl.bfloat16).to(gl.int16, bitcast=True).to(gl.int32) << 16
        )
        index = RANK * (H // 2) + cb * (DN // 2) + wc + wr * 0
        for q in gl.static_range(W):
            mr.store_words_peer("mpart", q, index, word, mask=wr == 0)
    # A flag a 64 columns (red's and the join's unit), once every block's
    # stores are out: the first raise waits for them all.
    for j in gl.static_range(DOWN_SUB * DN // DOWN_N):
        mr.raise_flag_peers(
            "mflag", RANK * (H // DOWN_N) + tb * (DOWN_SUB * DN // DOWN_N) + j
        )
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _row_words(values):
    """FP32 ``[M, N]`` rounded to BF16, as pair words ``[M, N / 2]``."""
    M: gl.constexpr = values.shape[0]
    N: gl.constexpr = values.shape[1]
    NW: gl.constexpr = gl.num_warps()
    flat: gl.constexpr = gl.BlockedLayout([1, 2], [16, 4], [NW, 1], [1, 0])
    pairs: gl.constexpr = gl.BlockedLayout([1, 1, 2], [16, 4, 1], [NW, 1, 1], [2, 1, 0])
    v = gl.convert_layout(values.to(gl.bfloat16), flat)
    v = gl.convert_layout(gl.reshape(v, [M, N // 2, 2]), pairs)
    lo, hi = gl.split(v)
    return (lo.to(gl.int16, bitcast=True).to(gl.int32) & 0xFFFF) | (
        hi.to(gl.int16, bitcast=True).to(gl.int32) << 16
    )


@gluon.jit
def red_stage(mb, task, ops, H: gl.constexpr, STAGE: gl.constexpr):
    """Task ``task`` of red: columns ``64 task ..`` of every row."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    RP: gl.constexpr = triton.next_power_of_2(R)
    W: gl.constexpr = schedule.world(mb.plan)
    NB: gl.constexpr = H // DOWN_N
    fl: gl.constexpr = gl.BlockedLayout([1, 1], [16, 4], [gl.num_warps(), 1], [1, 0])
    fr = gl.arange(0, RP, gl.SliceLayout(1, fl))[:, None]
    fs = gl.arange(0, W, gl.SliceLayout(0, fl))[None, :]
    mb.poll_flags("mflag", mb.row_offset(fr) + fs * NB + task)
    # A flag a shd task (64 columns, as red's).
    mb.poll_flags("sflag", fs * NB + task + fr * 0)
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    NWD: gl.constexpr = DOWN_N // 2
    wl: gl.constexpr = gl.BlockedLayout([1, 4], [8, 8], [gl.num_warps(), 1], [1, 0])
    wr = gl.arange(0, RP, gl.SliceLayout(1, wl))
    wc = gl.arange(0, NWD, gl.SliceLayout(0, wl))
    cl: gl.constexpr = gl.BlockedLayout([1, 8], [8, 8], [gl.num_warps(), 1], [1, 0])
    total = gl.zeros([RP, DOWN_N], gl.float32, cl)
    for p in gl.static_range(W):
        at = (2 * mb.row_offset(wr) + p * (H // 2))[:, None] + (task * NWD + wc)[
            None, :
        ]
        got = mb.load_words("mpart", at)
        sgot = mb.load_words("spart", at)
        lo = (got << 16).to(gl.float32, bitcast=True)
        hi = (got & -65536).to(gl.float32, bitcast=True)
        slo = (sgot << 16).to(gl.float32, bitcast=True)
        shi = (sgot & -65536).to(gl.float32, bitcast=True)
        # The rank's routed and shared partials added and rounded (torch.add);
        # rank order 0, 1, .. from +0.0, as the regular path's fold.
        part = gl.join(lo + slo, hi + shi).to(gl.bfloat16).to(gl.float32)
        total += gl.convert_layout(gl.reshape(part, [RP, DOWN_N]), cl)
    r = gl.arange(0, RP, gl.SliceLayout(1, cl))
    c = task * DOWN_N + gl.arange(0, DOWN_N, gl.SliceLayout(0, cl))
    gl.store(
        ops.x_out + (r * H)[:, None] + c[None, :],
        total.to(gl.bfloat16),
        mask=(r < R)[:, None],
    )
    mb.stamp(STAGE, trace.END)
