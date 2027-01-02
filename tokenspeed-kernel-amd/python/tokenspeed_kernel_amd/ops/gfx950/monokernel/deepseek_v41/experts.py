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
  intermediate values (its epilogue). Puts the E2M1 bytes and the
  exponents as tagged pairs, a pair a word (``hw``).
* down, below ``EXPERT_DOWN_ROWS`` rows, ``rows x (H / N)`` tasks: ``N``
  output columns of row ``r`` (:func:`down_columns`: 64 for one row, 256
  from 9 to 16 rows, else 128), a flag a 64. Each route's chain over the intermediate's K tiles,
  rounded to BF16 and times the route weight rounded to BF16, added in
  route order (``decode_stage2``'s slot-parallel finalize), rounded to
  BF16: this rank's routed partial of the MoE output, to every rank's
  ``mpart`` with one flag a 64 columns (a 128-column task raises two).
* down, from ``EXPERT_DOWN_ROWS`` rows (expert-major), a task a unit of
  up's pick table (up to 16 picks of one expert) x ``DOWN_SUB`` blocks of
  ``DY_N`` columns: the expert's weight tiles stream once for all its
  picks, the task polls only its picks' up pairs. Each pick's route
  output (BF16 times the BF16 route weight) goes to ``dy`` as tagged
  pairs.
* dcb, ``rows x (H / (DY_N x DOWN_SUB))`` tasks (expert-major down only):
  a row's routes summed in route order in FP32 from ``dy``'s pairs, rounded to
  BF16: the routed partial, to every rank's ``mpart`` with the flags as
  the row-major down's. It runs before red or join.
* red, ``H / 64`` tasks: each rank's routed partial plus its shared expert
  output (``shared.py``'s ``spart``, ``torch.add``'s rounding), folded in
  rank order (FP32, rounded once) for every row: the launch's output.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._extern import wave_popcount_i64, wave_uniform_i32
from tokenspeed_kernel_amd._triton import aggregate, gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.decode_common import (
    _direct_mxfp4_load_weight_tile,
    _direct_mxfp4_mfma,
    _direct_mxfp4_mfma_layouts,
    _gluon_dot_preshuffled_w_offset,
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
    router,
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
DOWN_SUB = gl.constexpr(8)
# Rows from which down runs expert-major (seven requests' DSpark verify
# blocks): a task a unit of picks of one expert, its weights streamed once
# for them, each pick's output to dy; a combine (dcb) then sums a row's
# picks. Fewer rows run a task a row, which streams the weights of all the
# row's routes: with few picks an expert, the units save few weight reads
# and the combine costs more than they save (36 rows: 198 vs 221 us a
# layer; 42 rows: 203 vs 194). A token-parallel launch's combine puts a
# row's output to its owner alone: expert-major from 24 rows (24 rows
# hot40 142 vs 146 us, 36 rows 173 vs 183).
EXPERT_DOWN_ROWS = 42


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
    grid), 256 from 9 to 16 rows (one round), else 128 (every wave a
    16-column tile; fewer rounds).
    """
    return 64 if rows == 1 else 256 if 8 < rows <= 16 else 128


@gluon.constexpr_function
def down_n(rows):
    """:func:`down_columns` at compile time."""
    return 64 if int(rows) == 1 else 256 if 8 < int(rows) <= 16 else 128


def up_blocks(inter: int, rows: int) -> int:
    return 2 * inter // up_columns(rows)


def expert_down(rows: int, hidden: int, token_parallel: bool = False) -> bool:
    """Whether down runs expert-major (from ``EXPERT_DOWN_ROWS`` rows, 24
    token parallel): its tasks cover the hidden columns in blocks of
    ``DOWN_SUB`` x ``DY_N``."""
    first = 24 if token_parallel else EXPERT_DOWN_ROWS
    return rows >= first and hidden % (int(DY_N) * int(DOWN_SUB)) == 0


def chain_words(inter: int) -> int:
    """Words of a route's intermediate in ``hw``: the E2M1 bytes, then a
    word an exponent."""
    return inter // 8 + inter // 32


def regions(
    hidden: int, inter: int, top_k: int = dims.TOP_K
) -> tuple[tuple[str, int], ...]:
    return (
        # Tagged pairs, a pair a word.
        ("hw", top_k * chain_words(inter)),
        # [source rank][H / 2 words]: tagged pairs up to seam.PAIR_ROWS rows
        # (the join and red poll them), else words under mflag.
        ("mpart", int(seam.MAX_WORLD) * hidden // 2),
        # [source rank][64 columns]: a down task raises one flag a 64 columns.
        ("mflag", int(seam.MAX_WORLD) * (hidden // int(DOWN_N))),
        # [route][H / 2 pairs]: a pick's BF16 down output (expert-major), as
        # tagged pairs.
        ("dy", top_k * hidden // 2),
    )


PEERS = ("mpart", "mflag")
FLAGS = ("mflag",)


def stages(
    bases: dict[str, int],
    rows: int,
    hidden: int,
    inter: int,
    top_k: int = dims.TOP_K,
    token_parallel: bool = False,
) -> tuple[Stage, ...]:
    up, down, dcb, red = placement(bases, ("up", "down", "dcb", "red"))
    if expert_down(rows, hidden, token_parallel):
        downs = (
            # A task a (unit of picks, DOWN_SUB DY_N columns); units as
            # up's, at most a unit a pick.
            Stage(
                "down",
                rows * top_k * (hidden // (int(DY_N) * int(DOWN_SUB))),
                down,
                reads=("rt", "hw"),
                writes=("dy",),
            ),
            Stage(
                "dcb",
                rows * (hidden // (int(DY_N) * int(DOWN_SUB))),
                dcb,
                reads=("dy",) + (("sloc",) if seam.shared_local(rows) else ()),
                writes=("mpart", "mflag"),
            ),
        )
    else:
        downs = (
            Stage(
                "down",
                rows * (hidden // down_columns(rows)),
                down,
                reads=("rt", "hw") + (("sloc",) if seam.shared_local(rows) else ()),
                writes=("mpart", "mflag"),
            ),
        )
    return (
        Stage(
            "up",
            rows * top_k * up_blocks(inter, rows),
            up,
            reads=("rt", "xw", "xflag"),
            writes=("hw",),
        ),
        *downs,
        Stage(
            "red",
            hidden // int(DOWN_N),
            red,
            reads=("mpart", "mflag")
            + (() if seam.shared_local(rows) else ("spart", "sflag")),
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
    route's ``K_BYTES`` (exponents past ``K_SCALES``) read as 0.
    Returns the ``[TP M_DUP, 64]`` and ``[TP M_DUP, 4]`` descriptors: tile
    ``i`` is rows ``M_DUP i ..`` (``slice``)."""
    TP: gl.constexpr = triton.next_power_of_2(TILES)
    NW: gl.constexpr = gl.num_warps()
    # Each byte loads once; the MFMA rows' copies are made in registers.
    l2: gl.constexpr = gl.BlockedLayout([1, 16], [16, 4], [NW, 1], [1, 0])
    t2 = gl.arange(0, TP, gl.SliceLayout(1, l2))[:, None]
    j2 = gl.arange(0, KP, gl.SliceLayout(0, l2))[None, :]
    kb = (t2 % TPR) * KP + j2
    # Both loads in one round trip (masked lanes read 0 from the buffer: no
    # select waits on a load), then the conversions.
    codes = gl.amd.cdna4.buffer_load(
        ptr,
        code0 + (t2 // TPR) * ROUTE_BYTES + kb,
        mask=(t2 < TILES) & (kb < K_BYTES),
        cache=".cv",
    )
    ls2: gl.constexpr = gl.BlockedLayout([1, 4], [64, 1], [NW, 1], [1, 0])
    ts = gl.arange(0, TP, gl.SliceLayout(1, ls2))[:, None]
    js = gl.arange(0, KS, gl.SliceLayout(0, ls2))[None, :]
    ks = (ts % TPR) * KS + js
    scales = gl.amd.cdna4.buffer_load(
        ptr,
        scale0 + (ts // TPR) * ROUTE_BYTES + ks * SCALE_STRIDE,
        mask=(ts < TILES) & (ks < K_SCALES),
        cache=".cv",
    )
    l3: gl.constexpr = gl.BlockedLayout([1, 1, 16], [16, 1, 4], [NW, 1, 1], [2, 1, 0])
    codes = gl.convert_layout(codes, gl.SliceLayout(1, l3))
    codes, _ = gl.broadcast(
        gl.expand_dims(codes, 1), gl.zeros([TP, M_DUP, KP], gl.uint8, l3)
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
def _poll_tiles(
    mb,
    TILES: gl.constexpr,
    TPR: gl.constexpr,
    CW: gl.constexpr,
    K_WORDS: gl.constexpr,
    K_SCALES: gl.constexpr,
):
    """:func:`_stage_tiles` from up's tagged pairs in ``hw``: tile ``i`` is
    K tile ``i % TPR`` of route ``i // TPR``, its code words at pairs ``CW
    route + 16 kt ..`` (``K_WORDS`` a route), its exponents a word each from
    ``CW route + K_WORDS``; both polled in one round trip."""
    TP: gl.constexpr = triton.next_power_of_2(TILES)
    NW: gl.constexpr = gl.num_warps()
    KW: gl.constexpr = KP // 4
    l2: gl.constexpr = gl.BlockedLayout([1, 1], [4, 16], [NW, 1], [1, 0])
    t2 = gl.arange(0, TP, gl.SliceLayout(1, l2))[:, None]
    j2 = gl.arange(0, KW, gl.SliceLayout(0, l2))[None, :]
    kw = (t2 % TPR) * KW + j2
    cvalid = (t2 < TILES) & (kw < K_WORDS)
    cidx = gl.minimum(t2, TILES - 1) // TPR * CW + gl.minimum(kw, K_WORDS - 1)
    ls2: gl.constexpr = gl.BlockedLayout([1, 1], [16, 4], [NW, 1], [1, 0])
    ts = gl.arange(0, TP, gl.SliceLayout(1, ls2))[:, None]
    js = gl.arange(0, KS, gl.SliceLayout(0, ls2))[None, :]
    ks = (ts % TPR) * KS + js
    svalid = (ts < TILES) & (ks < K_SCALES)
    sidx = (
        gl.minimum(ts, TILES - 1) // TPR * CW + K_WORDS + gl.minimum(ks, K_SCALES - 1)
    )
    codes, scales = mb.poll_many(("hw", "hw"), (cidx, sidx))
    codes = gl.where(cvalid, codes, 0)
    scales = gl.where(svalid, scales & 255, 127).to(gl.uint8)
    l3: gl.constexpr = gl.BlockedLayout([1, 1, 1], [4, 1, 16], [NW, 1, 1], [2, 1, 0])
    codes = gl.convert_layout(codes, gl.SliceLayout(1, l3))
    codes, _ = gl.broadcast(
        gl.expand_dims(codes, 1), gl.zeros([TP, M_DUP, KW], gl.int32, l3)
    )
    ls: gl.constexpr = gl.BlockedLayout([1, 1, 4], [16, 4, 1], [NW, 1, 1], [2, 1, 0])
    scales = gl.convert_layout(scales, gl.SliceLayout(1, ls))
    scales, _ = gl.broadcast(
        gl.expand_dims(scales, 1), gl.zeros([TP, M_DUP, KS], gl.uint8, ls)
    )
    flat2: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    w_smem = gl.allocate_shared_memory(gl.int32, [TP * M_DUP, KW], flat2)
    s_smem = gl.allocate_shared_memory(gl.uint8, [TP * M_DUP, KS], flat2)
    w_smem.store(gl.reshape(codes, [TP * M_DUP, KW]))
    s_smem.store(gl.reshape(scales, [TP * M_DUP, KS]))
    gl.barrier()
    return w_smem.reinterpret(gl.uint8, [TP * M_DUP, KP], flat2), s_smem


@gluon.jit
def _poll_rows(
    mb,
    rows,
    routes,
    live,
    NKT: gl.constexpr,
    CW: gl.constexpr,
    K_WORDS: gl.constexpr,
    K_SCALES: gl.constexpr,
    GATES: gl.constexpr,
    gidx,
):
    """:func:`_stage_rows` of a unit's picks from up's tagged pairs in ``hw``:
    pick ``j``'s route at pair ``row_offset(rows[j]) + CW routes[j]``, its
    code words from there (``K_WORDS``), its exponents a word each from
    ``K_WORDS``; polled in one round trip with the picks' gates (``gidx``
    of region ``GATES``). A dead pick polls the first pick's pairs (live)
    and reads as zero. Returns the LDS descriptors and the gates' words."""
    M: gl.constexpr = rows.shape[0]
    TP: gl.constexpr = triton.next_power_of_2(NKT)
    NW: gl.constexpr = gl.num_warps()
    KW: gl.constexpr = KP // 4
    first = mb.row_offset(
        gl.sum(gl.where(gl.arange(0, M, rows.type.layout) == 0, rows, 0), axis=0)
    )
    first += CW * gl.sum(
        gl.where(gl.arange(0, M, rows.type.layout) == 0, routes, 0), axis=0
    )
    base = gl.where(live, mb.row_offset(rows) + CW * routes, first)
    l3: gl.constexpr = gl.BlockedLayout([1, 1, 1], [1, 4, 16], [NW, 1, 1], [2, 1, 0])
    t3 = gl.arange(0, TP, gl.SliceLayout(1, gl.SliceLayout(2, l3)))[:, None, None]
    w3 = gl.arange(0, KW, gl.SliceLayout(0, gl.SliceLayout(1, l3)))[None, None, :]
    b3 = gl.convert_layout(base, gl.SliceLayout(0, gl.SliceLayout(2, l3)))[
        None, :, None
    ]
    v3 = gl.convert_layout(live, gl.SliceLayout(0, gl.SliceLayout(2, l3)))[
        None, :, None
    ]
    kw = t3 * KW + w3
    cvalid = (kw < K_WORDS) & v3
    cidx = b3 + gl.minimum(kw, K_WORDS - 1)
    ls: gl.constexpr = gl.BlockedLayout([1, 1, 4], [16, 4, 1], [NW, 1, 1], [2, 1, 0])
    ts = gl.arange(0, TP, gl.SliceLayout(1, gl.SliceLayout(2, ls)))[:, None, None]
    js = gl.arange(0, KS, gl.SliceLayout(0, gl.SliceLayout(1, ls)))[None, None, :]
    bs = gl.convert_layout(base, gl.SliceLayout(0, gl.SliceLayout(2, ls)))[
        None, :, None
    ]
    vs = gl.convert_layout(live, gl.SliceLayout(0, gl.SliceLayout(2, ls)))[
        None, :, None
    ]
    ks = ts * KS + js
    svalid = (ks < K_SCALES) & vs
    sidx = bs + K_WORDS + gl.minimum(ks, K_SCALES - 1)
    codes, scales, gates = mb.poll_many(("hw", "hw", GATES), (cidx, sidx, gidx))
    codes = gl.where(cvalid, codes, 0)
    scales = gl.where(svalid, scales & 255, 127).to(gl.uint8)
    flat2: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    w_smem = gl.allocate_shared_memory(gl.int32, [TP * M, KW], flat2)
    s_smem = gl.allocate_shared_memory(gl.uint8, [TP * M, KS], flat2)
    w_smem.store(gl.reshape(codes, [TP * M, KW]))
    s_smem.store(gl.reshape(scales, [TP * M, KS]))
    gl.barrier()
    return w_smem.reinterpret(gl.uint8, [TP * M, KP], flat2), s_smem, gates


@gluon.jit
def _route(mb, k):
    """Row ``mb``'s route ``k``: its expert (wave-uniform) and FP32 weight."""
    TOP_K: gl.constexpr = schedule.dims(mb.plan).top_k
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    i = gl.arange(0, 2, lanes)
    got = mb.poll(router.rt_region(mb.plan), k + i * TOP_K)
    expert = gl.sum(gl.where(i == 0, got, 0), axis=0)
    weight = gl.sum(gl.where(i == 1, got, 0), axis=0).to(gl.float32, bitcast=True)
    return wave_uniform_i32(expert), weight


@gluon.constexpr_function
def up_depth(rows):
    """Prefetched K tiles of an up task's weights: more in flight up to 8
    rows (the registers allow it there; the stage streams the experts)."""
    return 20 if int(rows) <= 8 else (14 if int(rows) <= 16 else int(UP_DEPTH))


@gluon.constexpr_function
def up_rows(rows):
    """MFMA rows of a multi-row up task: every row's pick of one expert."""
    return 8 if int(rows) <= 8 else 16


@gluon.jit
def _same(a, b):
    """1 where the int32s ``a`` and ``b`` (broadcast; |a - b| < 46341) are
    equal, else 0, without a compare."""
    d = a - b
    return 1 - gl.minimum(d * d, 1)


@gluon.jit
def _before(a, b):
    """1 where the int32 ``a`` < ``b`` (broadcast), else 0, without a
    compare."""
    return gl.minimum(gl.maximum(b - a, 0), 1)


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
        ``(code_smem, expert_smem, units, unit_smem)``: the shared-memory
        int32 arrays of the picks' codes and experts (one entry a pick,
        padded to a power of two), ``units``, the total number of live
        units, and the units as rows (:func:`_unit_table`).
    """
    TOP_K: gl.constexpr = schedule.dims(mb.plan).top_k
    R: gl.constexpr = schedule.rows(mb.plan)
    M: gl.constexpr = up_rows(R)
    P: gl.constexpr = R * TOP_K
    PP: gl.constexpr = triton.next_power_of_2(P)
    NW: gl.constexpr = gl.num_warps()
    if PP > 64:
        return _pick_table_rows(mb)
    if PP == 64 and R <= M:
        return _pick_table_bits(mb)
    l2: gl.constexpr = gl.BlockedLayout([1, 1], [8, 8], [NW, 1], [1, 0])
    cl: gl.constexpr = gl.SliceLayout(0, l2)
    sl: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    p = gl.arange(0, PP, gl.SliceLayout(1, l2))
    got = mb.poll(
        router.rt_region(mb.plan),
        mb.row_offset(gl.minimum(p // TOP_K, R - 1)) + p % TOP_K,
    )
    ep = gl.where(p < P, got, -1 - p)
    # The pairwise passes run over chunks of QC columns from LDS: a [PP, PP]
    # pass held PP / 512 x PP values a thread (512 at 48 rows) and spilled.
    QC: gl.constexpr = 64 if PP > 64 else PP
    ep_smem = gl.allocate_shared_memory(gl.int32, [PP], sl)
    ep_smem.store(ep)
    gl.barrier()
    # A pick's rank among its expert's picks; a unit's lead has rank M i.
    # The passes count with integer arithmetic (_same, _before): a compare
    # makes a lane mask in an SGPR pair each, and a chunk's 64 a thread
    # spilled.
    rank = gl.zeros([PP], gl.int32, gl.SliceLayout(1, l2))
    for c in gl.static_range(PP // QC):
        q = c * QC + gl.arange(0, QC, cl)
        eq = ep_smem.slice(c * QC, QC).load(cl)
        rank += gl.sum(
            _same(ep[:, None], eq[None, :]) * _before(q[None, :], p[:, None]), axis=1
        )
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
        first += gl.sum(_before(q[None, :], p[:, None]) * lq[None, :], axis=1)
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
        # lq is 0 or 1 (a lead).
        mine = (
            _same(ep[:, None], eq[None, :])
            * lq[None, :]
            * _same(rq[None, :], (rank - rank % M)[:, None])
        )
        unit += gl.sum(mine * fq[None, :], axis=1)
    code = gl.where(p < P, unit * M + rank % M, -1)
    code_smem = gl.allocate_shared_memory(gl.int32, [PP], sl)
    expert_smem = gl.allocate_shared_memory(gl.int32, [PP], sl)
    code_smem.store(code)
    expert_smem.store(ep)
    gl.barrier()
    return (
        code_smem,
        expert_smem,
        gl.sum(lead, axis=0),
        _unit_table(code_smem, expert_smem, M),
    )


@gluon.jit
def _or64(a, b):
    return a | b


@gluon.jit
def _pick_table_bits(mb):
    """:func:`pick_table` for 33 to 64 picks: units in expert order, a
    pick's place its row (a row picks an expert once, and ``M`` covers the
    rows). Every wave holds every pick, one a lane: the picked experts'
    bitmap comes from wave OR reductions and a pick's unit from the bits
    below its expert, with one barrier past the shared-memory stores."""
    TOP_K: gl.constexpr = schedule.dims(mb.plan).top_k
    NE: gl.constexpr = schedule.dims(mb.plan).experts
    R: gl.constexpr = schedule.rows(mb.plan)
    M: gl.constexpr = up_rows(R)
    P: gl.constexpr = R * TOP_K
    NW: gl.constexpr = gl.num_warps()
    gl.static_assert(R <= M, "a pick's row is its place")
    gl.static_assert(NE % 64 == 0, "64 experts a word")
    # A pick a lane, every wave a copy.
    ll: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    p = gl.arange(0, 64, ll)
    got = mb.poll(
        router.rt_region(mb.plan),
        mb.row_offset(gl.minimum(p // TOP_K, R - 1)) + p % TOP_K,
    )
    valid = p < P
    ep = gl.where(valid, got, -1 - p)
    word_of = gl.where(valid, ep >> 6, -1)
    one = gl.full([64], 1, gl.int64, ll) << (ep & 63).to(gl.int64)
    below = gl.zeros([64], gl.int32, ll)
    units = 0
    for k in gl.static_range(NE // 64):
        word = gl.reduce(gl.where(word_of == k, one, 0), 0, _or64)
        n = wave_popcount_i64(word)
        units += n
        below += gl.where(word_of > k, n, 0)
        below += gl.where(word_of == k, wave_popcount_i64(word & (one - 1)), 0)
    code = gl.where(valid, below * M + p // TOP_K, -1)
    sl: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    code_smem = gl.allocate_shared_memory(gl.int32, [64], sl)
    expert_smem = gl.allocate_shared_memory(gl.int32, [64], sl)
    code_smem.store(code)
    expert_smem.store(ep)
    gl.barrier()
    return code_smem, expert_smem, units, _unit_table(code_smem, expert_smem, M)


@gluon.jit
def _pick_table_rows(mb):
    """:func:`pick_table` past 64 picks, units in expert order.

    A pick's rank among its expert's picks is the earlier rows that picked
    the expert (a row picks an expert once): the bits below the pick's row
    in the expert's 64-bit row mask, which LDS atomic adds of the picks'
    row bits build (distinct bits: the same mask on every CTA). An expert's
    units follow from its picks' count (the mask's bits), their first unit
    from a scan.
    """
    TOP_K: gl.constexpr = schedule.dims(mb.plan).top_k
    NE: gl.constexpr = schedule.dims(mb.plan).experts
    R: gl.constexpr = schedule.rows(mb.plan)
    M: gl.constexpr = up_rows(R)
    P: gl.constexpr = R * TOP_K
    PP: gl.constexpr = triton.next_power_of_2(P)
    NW: gl.constexpr = gl.num_warps()
    EB: gl.constexpr = triton.next_power_of_2(NE + 1)
    RP: gl.constexpr = triton.next_power_of_2(R)
    gl.static_assert(R <= 64, "a 64-bit row mask an expert")
    l1: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    # The picks a row in 8 slots (6 used), so a row's are an aligned slice.
    f = gl.arange(0, RP * 8, l1)
    got = mb.poll(
        router.rt_region(mb.plan),
        mb.row_offset(gl.minimum(f // 8, R - 1)) + gl.minimum(f % 8, TOP_K - 1),
    )
    # Past the picks: an expert bin of its own (EXPERTS), never a unit.
    epf = gl.where((f // 8 < R) & (f % 8 < TOP_K), got, NE)
    sl: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    p = gl.arange(0, PP, l1)
    live = p < P
    ep = gl.where(
        live,
        gl.gather(epf, gl.minimum((p // TOP_K) * 8 + p % TOP_K, RP * 8 - 1), axis=0),
        NE,
    )
    # Expert e's row mask: words 2 e (rows 0..31) and 2 e + 1 (32..63).
    row = p // TOP_K
    bits_smem = gl.allocate_shared_memory(gl.int32, [2 * EB], sl)
    bits_smem.store(gl.zeros([2 * EB], gl.int32, l1))
    gl.barrier()
    bits_smem.atomic_scatter_add(
        gl.where(live, 1 << (row % 32), 0), ep * 2 + row // 32, 0
    )
    gl.barrier()
    words = bits_smem.load(l1)
    lo = gl.gather(words, ep * 2, axis=0).to(gl.int64) & 0xFFFFFFFF
    hi = gl.gather(words, ep * 2 + 1, axis=0).to(gl.int64) << 32
    below = (gl.full([PP], 1, gl.int64, l1) << row.to(gl.int64)) - 1
    rank = wave_popcount_i64((hi | lo) & below)
    pairs = gl.reshape(words.to(gl.int64) & 0xFFFFFFFF, [EB, 2])
    count = gl.convert_layout(gl.sum(wave_popcount_i64(pairs), axis=1), l1)
    nunits = gl.where(gl.arange(0, EB, l1) < NE, (count + M - 1) // M, 0)
    first = gl.cumsum(nunits, axis=0) - nunits
    unit = gl.gather(first, ep, axis=0) + rank // M
    code = gl.where(live, unit * M + rank % M, -1)
    code_smem = gl.allocate_shared_memory(gl.int32, [PP], sl)
    expert_smem = gl.allocate_shared_memory(gl.int32, [PP], sl)
    code_smem.store(code)
    expert_smem.store(ep)
    gl.barrier()
    return (
        code_smem,
        expert_smem,
        gl.sum(nunits, axis=0),
        _unit_table(code_smem, expert_smem, M),
    )


@gluon.jit
def _unit_table(code_smem, expert_smem, M: gl.constexpr):
    """The units of :func:`pick_table` as LDS rows of ``M`` words: word
    ``j`` of row ``u`` is ``(expert + 1) << 16 | (pick + 1)`` of the pick at
    place ``j`` of unit ``u``, 0 where the unit has none. Built once a CTA
    (one LDS atomic add a pick), so a unit's picks are one row's load."""
    PP: gl.constexpr = code_smem.shape[0]
    NW: gl.constexpr = gl.num_warps()
    l1: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    sl: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    tab = gl.allocate_shared_memory(gl.int32, [PP * M], sl)
    # Zeroed a thread's word a pass (a whole-table tensor held PP M / (64
    # NW) words a thread).
    ZN: gl.constexpr = min(PP * M, 64 * NW)
    for c in gl.static_range(PP * M // ZN):
        tab.slice(c * ZN, ZN).store(gl.zeros([ZN], gl.int32, l1))
    gl.barrier()
    p = gl.arange(0, PP, l1)
    code = code_smem.load(l1)
    word = ((expert_smem.load(l1) + 1) << 16) | (p + 1)
    tab.atomic_scatter_add(gl.where(code >= 0, word, 0), gl.maximum(code, 0), 0)
    gl.barrier()
    # A row a unit: index(u) views row u (the layout of one row).
    return tab.reinterpret(gl.int32, [PP, M], sl)


@gluon.jit
def _unit_picks(table, u, M: gl.constexpr, TOP_K: gl.constexpr):
    """Return unit ``u`` of :func:`pick_table` (its row of
    :func:`_unit_table`).

    Returns ``(active, expert, rows, routes, live)``, the last three
    ``[M]``. Places without a pick read row 0, route 0.
    """
    units, tab = table[2], table[3]
    PP: gl.constexpr = tab.shape[0]
    NW: gl.constexpr = gl.num_warps()
    lm: gl.constexpr = gl.BlockedLayout([1, 1], [4, 16], [1, NW], [1, 0])
    w = tab.index(gl.minimum(u, PP - 1)).load(gl.SliceLayout(1, lm))
    pick = (w & 0xFFFF) - 1
    live = pick >= 0
    pick = gl.maximum(pick, 0)
    expert = gl.maximum(gl.max(w >> 16, axis=0) - 1, 0)
    return u < units, wave_uniform_i32(expert), pick // TOP_K, pick % TOP_K, live


@gluon.jit
def live_rounds(table, task, rounds, NB: gl.constexpr, G: gl.constexpr):
    """Cut a CTA's stage rounds to those that reach a unit.

    ``rounds`` cut to the rounds of a CTA's ``task, task + G, ..`` of a
    stage of ``NB`` tasks a unit of :func:`pick_table` that reach a unit.
    """
    units = table[2]
    return gl.minimum(rounds, gl.maximum(units * NB - task + G - 1, 0) // G)


@gluon.jit
def after_up(table, NBU: gl.constexpr, first, ntasks, G: gl.constexpr):
    """``(task, rounds)`` of this CTA's tasks of a stage of ``ntasks``
    tasks placed past the live up tasks (``NBU`` a unit of :func:`pick_table`)
    and ``first`` more: the round robin goes on where they end, so the CTAs
    with fewer up tasks take the extra round."""
    start = (table[2] * NBU + first) % G
    task = (gl.program_id(0) + G - start) % G
    return task, gl.maximum(ntasks - task + G - 1, 0) // G


@gluon.jit
def after_start(ups, first, ntasks, G: gl.constexpr):
    """:func:`after_up` from a count of up slots ``ups`` (CTAs ``0 ..`` in
    rounds): the round robin goes on from CTA ``ups + first``."""
    start = (ups + first) % G
    task = (gl.program_id(0) + G - start) % G
    return task, gl.maximum(ntasks - task + G - 1, 0) // G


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
    ``K_SCALES`` read as 0."""
    M: gl.constexpr = row_bytes.shape[0]
    TP: gl.constexpr = triton.next_power_of_2(NKT)
    NW: gl.constexpr = gl.num_warps()
    l3: gl.constexpr = gl.BlockedLayout([1, 1, 16], [16, 1, 4], [NW, 1, 1], [2, 1, 0])
    t3 = gl.arange(0, TP, gl.SliceLayout(1, gl.SliceLayout(2, l3)))[:, None, None]
    b3 = gl.arange(0, KP, gl.SliceLayout(0, gl.SliceLayout(1, l3)))[None, None, :]
    rb3 = gl.convert_layout(row_bytes, gl.SliceLayout(0, gl.SliceLayout(2, l3)))
    lv3 = gl.convert_layout(live, gl.SliceLayout(0, gl.SliceLayout(2, l3)))
    ls: gl.constexpr = gl.BlockedLayout([1, 1, 4], [16, 4, 1], [NW, 1, 1], [2, 1, 0])
    ts = gl.arange(0, TP, gl.SliceLayout(1, gl.SliceLayout(2, ls)))[:, None, None]
    js = gl.arange(0, KS, gl.SliceLayout(0, gl.SliceLayout(1, ls)))[None, None, :]
    rs3 = gl.convert_layout(row_bytes, gl.SliceLayout(0, gl.SliceLayout(2, ls)))
    lvs = gl.convert_layout(live, gl.SliceLayout(0, gl.SliceLayout(2, ls)))
    # Both loads in one round trip: the conversions first, and masked lanes
    # read 0 from the buffer (no select waits on a load).
    codes = gl.amd.cdna4.buffer_load(
        xb,
        rb3[None, :, None] + code0 + t3 * KP + b3,
        mask=(t3 < NKT) & lv3[None, :, None] & (t3 * KP + b3 < K_BYTES),
        cache=".cv",
    )
    scales = gl.amd.cdna4.buffer_load(
        xb,
        rs3[None, :, None] + scale0 + (ts * KS + js) * SCALE_STRIDE,
        mask=(ts * KS + js < K_SCALES) & lvs[None, :, None],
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
        _up_stage_slots(mb, task, ops, H, INTER, table, None, STAGE)
    else:
        _up_stage_route(mb, task, ops, H, INTER, STAGE)


@gluon.jit
def stage_all_rows(mb, H: gl.constexpr):
    """Every row's MoE input in LDS, as :func:`_stage_rows` lays out a
    unit's picks: MFMA row ``r`` is row ``r`` (rows past the launch's
    zero). Up to ``up_rows`` rows a unit is one expert's picks, at most one a
    row, so a unit's MFMA can run on every row; staged once a CTA before
    the routes, for all its up tasks."""
    R: gl.constexpr = schedule.rows(mb.plan)
    M: gl.constexpr = up_rows(R)
    gl.static_assert(R <= M, "one MFMA row a row")
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    q = gl.arange(0, triton.next_power_of_2(H // moe_input.COLUMNS), lanes)
    moe_input.poll_x(mb, gl.minimum(q, H // moe_input.COLUMNS - 1))
    gl.barrier()
    rl: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    r = gl.arange(0, M, rl)
    xb = mb._words(moe_input.xw_region(mb.plan)).to(
        gl.pointer_type(gl.uint8), bitcast=True
    )
    return _stage_rows(
        xb,
        8 * mb.row_offset(gl.minimum(r, R - 1)),
        r < R,
        4 * moe_input.x4_word(H),
        4 * moe_input.x4s_word(H),
        H // 128,
        H // 32,
        H // 2,
        1,
    )


@gluon.jit
def up_stage_lead(
    mb, task, ops, H: gl.constexpr, INTER: gl.constexpr, table, STAGE: gl.constexpr
):
    """A CTA's first up task up to 16 rows: its weight tiles in flight,
    then every row's input staged (:func:`stage_all_rows`' layout), the task
    run on it, and the staging returned for the CTA's later tasks. A task
    past the units loads the last unit's tiles and publishes nothing."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    M: gl.constexpr = up_rows(R)
    gl.static_assert(R <= M, "one MFMA row a row")
    UP_N: gl.constexpr = up_n(R)
    NB: gl.constexpr = 2 * INTER // UP_N
    units = table[2]
    active = task < units * NB
    t = gl.minimum(task, units * NB - 1)
    u = t // NB
    nb = t % NB
    _, expert, rows, routes, live = _unit_picks(
        table, u, M, schedule.dims(mb.plan).top_k
    )
    lm: gl.constexpr = gl.BlockedLayout([1, 1], [4, 16], [1, gl.num_warps()], [1, 0])
    rr = gl.arange(0, M, gl.SliceLayout(1, lm))
    pr = gl.convert_layout(rows, gl.SliceLayout(0, lm))
    pk = gl.convert_layout(routes, gl.SliceLayout(0, lm))
    pv = gl.convert_layout(live, gl.SliceLayout(0, lm))
    hit = (pr[None, :] == rr[:, None]) & pv[None, :]
    routes = gl.sum(gl.where(hit, pk[None, :], 0), axis=1)
    live = gl.sum(gl.where(hit, 1, 0), axis=1) > 0
    rows = rr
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
    DEPTH: gl.constexpr = up_depth(R)
    weights = ()
    for kt in gl.static_range(DEPTH):
        weights += (
            _mx_tile(
                kt,
                bk,
                n_cols,
                n_cols_s,
                bsk,
                ops.w13,
                ops.w13_scale,
                w_off,
                s_off,
                ops.w13s_stride_nb,
                N_PHYS,
                K_PACKED,
                True,
            ),
        )
    xs = stage_all_rows(mb, H)
    mb.stamp(STAGE, trace.READY)
    a_smem, s_smem = xs
    acc = gl.zeros((M, UP_N), dtype=gl.float32, layout=mfma)
    for kt in gl.static_range(NKT):
        if kt + DEPTH < NKT:
            weights += (
                _mx_tile(
                    kt + DEPTH,
                    bk,
                    n_cols,
                    n_cols_s,
                    bsk,
                    ops.w13,
                    ops.w13_scale,
                    w_off,
                    s_off,
                    ops.w13s_stride_nb,
                    N_PHYS,
                    K_PACKED,
                    True,
                ),
            )
        a = a_smem.slice(kt * M, M, 0).load(dot_a)
        a_s = s_smem.slice(kt * M, M, 0).load(a_scale_l)
        b_s = _mx_scale(weights[kt - kt % 2][1], kt, n_cols_s, bsk, H // 32)
        acc = _direct_mxfp4_mfma(acc, a, weights[kt][0], a_s, b_s)
    mb.stamp(STAGE, trace.COMPUTED)
    if active:
        _up_publish(mb, acc, nb, rows, routes, live, INTER, UP_N)
    mb.stamp(STAGE, trace.END)
    return xs


@gluon.jit
def up_stage_rows(
    mb, task, ops, H: gl.constexpr, INTER: gl.constexpr, table, xs, STAGE: gl.constexpr
):
    """:func:`up_stage` with every row's input in LDS (:func:`stage_all_rows`)."""
    _up_stage_slots(mb, task, ops, H, INTER, table, xs, STAGE)


@gluon.constexpr_function
def _up_layout(NW):
    """The up MFMA's products as a blocked layout (a lane 4 columns of a
    row: 2 gate / up pairs; the 16 lanes of a column group 16 rows; a wave
    16 columns)."""
    return gl.BlockedLayout([1, 4], [16, 4], [1, int(NW)], [0, 1])


@gluon.jit
def _up_publish(
    mb,
    acc,
    nb,
    rows,
    routes,
    live,
    INTER: gl.constexpr,
    UP_N: gl.constexpr,
):
    """An up task's SwiGLU and its MXFP4 words (block ``nb`` of ``UP_N``
    columns), put as tagged pairs: down polls them, no flag."""
    ql: gl.constexpr = _up_layout(gl.num_warps())
    _up_put(mb, gl.convert_layout(acc, ql), nb, rows, routes, live, INTER, UP_N)


@gluon.jit
def _up_publish_split(
    mb,
    acc,
    nb,
    rows,
    routes,
    live,
    INTER: gl.constexpr,
    UP_N: gl.constexpr,
):
    """:func:`_up_publish` of a 2-split ``[2, M, UP_N]`` chain: the splits
    add in one LDS pass into :func:`_up_layout`."""
    M: gl.constexpr = acc.shape[1]
    NW: gl.constexpr = gl.num_warps()
    p_smem = gl.allocate_shared_memory(
        gl.float32, [2, M, UP_N], gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
    )
    p_smem.store(acc)
    gl.barrier()
    pl: gl.constexpr = gl.BlockedLayout([1, 4, 2], [16, 4, 1], [1, NW, 1], [2, 0, 1])
    s0, s1 = gl.split(p_smem.permute([1, 2, 0]).load(pl))
    _up_put(mb, s0 + s1, nb, rows, routes, live, INTER, UP_N)


@gluon.jit
def _up_put(
    mb,
    acc,
    nb,
    rows,
    routes,
    live,
    INTER: gl.constexpr,
    UP_N: gl.constexpr,
):
    """:func:`_up_publish` of products in :func:`_up_layout`: the SwiGLU
    there (a lane's pairs), one conversion into the scaled downcast's
    layout, and the words and exponents put from theirs."""
    M: gl.constexpr = acc.shape[0]
    OUT: gl.constexpr = UP_N // 2
    CW: gl.constexpr = INTER // 8 + INTER // 32
    # The rows' word offsets and live bits through LDS: read back in the
    # words' and exponents' layouts past the downcast's conversion (its
    # barrier orders them), not converted there.
    t1: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    base_smem = gl.allocate_shared_memory(gl.int32, [M], t1)
    live_smem = gl.allocate_shared_memory(gl.int32, [M], t1)
    base_smem.store(mb.row_offset(rows) + routes * CW)
    live_smem.store(live.to(gl.int32))
    gate, linear = gl.split(acc.reshape((M, OUT, 2)))
    if LIMIT > 0.0:
        gate = gl.minimum(gate, LIMIT)
        linear = gl.clamp(linear, -LIMIT, LIMIT)
    alpha: gl.constexpr = 1.0
    beta: gl.constexpr = 0.0
    sw = gate / (1.0 + gl.exp(-alpha * gate))
    out = sw * (linear + beta)
    packed, scale = _mxfp4_quantize_tile(out)
    words = mx.pack_bytes(packed)  # [M, OUT / 8]
    wl: gl.constexpr = words.type.layout
    wj = gl.arange(0, OUT // 8, gl.SliceLayout(0, wl))[None, :]
    wbase = base_smem.load(gl.SliceLayout(1, wl))[:, None]
    wlive = live_smem.load(gl.SliceLayout(1, wl))[:, None] != 0
    mb.put("hw", wbase + nb * (OUT // 8) + wj, words, mask=wlive)
    scale = scale.to(gl.int32)
    sl: gl.constexpr = scale.type.layout
    sj = gl.arange(0, OUT // 32, gl.SliceLayout(0, sl))[None, :]
    sbase = base_smem.load(gl.SliceLayout(1, sl))[:, None]
    slive = live_smem.load(gl.SliceLayout(1, sl))[:, None] != 0
    mb.put("hw", sbase + INTER // 8 + nb * (OUT // 32) + sj, scale, mask=slive)


@gluon.jit
def up_stage_half(
    mb,
    task,
    ops,
    H: gl.constexpr,
    INTER: gl.constexpr,
    table,
    xs,
    STAGE: gl.constexpr,
):
    """Task ``task`` of up as 64-column tasks (a 128-column task's halves:
    every task up to 8 rows when they fit the grid, else the tasks past a
    round of the grid from 9 to 16 rows): the warps' two halves take
    alternate K tiles (a batched MFMA), then their sums add. ``xs`` is
    every row's input in LDS (:func:`stage_all_rows`) or None."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    M: gl.constexpr = up_rows(R)
    UP_N: gl.constexpr = 64
    NB: gl.constexpr = 2 * INTER // UP_N
    NW: gl.constexpr = gl.num_warps()
    u = task // NB
    nb = task % NB
    active, expert, rows, routes, live = _unit_picks(
        table, u, M, schedule.dims(mb.plan).top_k
    )
    if xs is not None:
        # MFMA row r is row r: its route of the unit's expert, if any.
        lm: gl.constexpr = gl.BlockedLayout([1, 1], [4, 16], [1, NW], [1, 0])
        rr = gl.arange(0, M, gl.SliceLayout(1, lm))
        pr = gl.convert_layout(rows, gl.SliceLayout(0, lm))
        pk = gl.convert_layout(routes, gl.SliceLayout(0, lm))
        pv = gl.convert_layout(live, gl.SliceLayout(0, lm))
        hit = (pr[None, :] == rr[:, None]) & pv[None, :]
        routes = gl.sum(gl.where(hit, pk[None, :], 0), axis=1)
        live = gl.sum(gl.where(hit, 1, 0), axis=1) > 0
        rows = rr
    if active:
        mfma: gl.constexpr = gl.amd.AMDMFMALayout(
            version=4,
            instr_shape=[16, 16, 128],
            transposed=True,
            warps_per_cta=[2, 1, NW // 2],
        )
        dot_a: gl.constexpr = gl.DotOperandLayout(
            operand_index=0, parent=mfma, k_width=16
        )
        dot_b: gl.constexpr = gl.DotOperandLayout(
            operand_index=1, parent=mfma, k_width=16
        )
        a_scale_l: gl.constexpr = gl.amd.cdna4.get_mfma_scale_layout(dot_a, [2, M, KS])
        b_scale_l: gl.constexpr = gl.amd.cdna4.get_mfma_scale_layout(
            dot_b, [2, UP_N, KS]
        )
        bh = gl.arange(0, 2, gl.SliceLayout(1, gl.SliceLayout(2, dot_b)))[:, None, None]
        bk = (
            bh * KP
            + gl.arange(0, KP, gl.SliceLayout(0, gl.SliceLayout(2, dot_b)))[
                None, :, None
            ]
        )
        bn = gl.arange(0, UP_N, gl.SliceLayout(0, gl.SliceLayout(1, dot_b)))[
            None, None, :
        ]
        sh = gl.arange(0, 2, gl.SliceLayout(1, gl.SliceLayout(2, b_scale_l)))[
            :, None, None
        ]
        sn = gl.arange(0, UP_N, gl.SliceLayout(0, gl.SliceLayout(2, b_scale_l)))[
            None, :, None
        ]
        bsk = (
            sh * KS
            + gl.arange(0, KS, gl.SliceLayout(0, gl.SliceLayout(1, b_scale_l)))[
                None, None, :
            ]
        )
        n_cols = nb * UP_N + bn
        n_cols_s = nb * UP_N + sn
        w_off = expert.to(gl.int64) * ops.w13_stride_e
        s_off = expert.to(gl.int64) * ops.w13s_stride_e
        NKT: gl.constexpr = H // 128
        NS: gl.constexpr = NKT // 2
        gl.static_assert(NKT % 2 == 0)
        DEPTH: gl.constexpr = up_depth(R)
        # Step j: K tiles 2 j (half 0) and 2 j + 1 (half 1).
        weights = ()
        for j in gl.static_range(DEPTH):
            weights += (
                _direct_mxfp4_load_weight_tile(
                    2 * j,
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
                    2 * INTER,
                    H,
                    2 * INTER,
                    H // 2,
                    KP,
                    KS,
                    True,
                    PAIR_SCALES=False,
                    PAIR_N=False,
                ),
            )
        if xs is None:
            lanes: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
            q = gl.arange(0, triton.next_power_of_2(H // moe_input.COLUMNS), lanes)
            moe_input.poll_x(mb, gl.minimum(q, H // moe_input.COLUMNS - 1))
            gl.barrier()
            mb.stamp(STAGE, trace.READY)
            xb = mb._words(moe_input.xw_region(mb.plan)).to(
                gl.pointer_type(gl.uint8), bitcast=True
            )
            a_smem, s_smem = _stage_rows(
                xb,
                8 * mb.row_offset(rows),
                live,
                4 * moe_input.x4_word(H),
                4 * moe_input.x4s_word(H),
                NKT,
                H // 32,
                H // 2,
                1,
            )
        else:
            mb.stamp(STAGE, trace.READY)
            a_smem, s_smem = xs
        l3: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
        acc = gl.zeros((2, M, UP_N), dtype=gl.float32, layout=mfma)
        for j in gl.static_range(NS):
            if j + DEPTH < NS:
                weights += (
                    _direct_mxfp4_load_weight_tile(
                        2 * (j + DEPTH),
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
                        2 * INTER,
                        H,
                        2 * INTER,
                        H // 2,
                        KP,
                        KS,
                        True,
                        PAIR_SCALES=False,
                        PAIR_N=False,
                    ),
                )
            a = (
                a_smem.slice(2 * j * M, 2 * M, 0)
                .reinterpret(gl.uint8, [2, M, KP], l3)
                .load(dot_a)
            )
            a_s = (
                s_smem.slice(2 * j * M, 2 * M, 0)
                .reinterpret(gl.uint8, [2, M, KS], l3)
                .load(a_scale_l)
            )
            acc = _direct_mxfp4_mfma(acc, a, weights[j][0], a_s, weights[j][1])
        mb.stamp(STAGE, trace.COMPUTED)
        _up_publish_split(mb, acc, nb, rows, routes, live, INTER, UP_N)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _mx_tile(
    kt: gl.constexpr,
    bk,
    n_cols,
    n_scale,
    bsk,
    w,
    ws,
    w_off,
    s_off,
    stride_snb,
    N_PHYS: gl.constexpr,
    K_PACKED: gl.constexpr,
    STREAM: gl.constexpr,
    live=True,
):
    """K tile kt of a gdot128-shuffled MXFP4 weight, and for an even kt the
    dword of the two tiles' scales: in the CDNA4 swizzle a lane's scales of
    K tiles 2 c, 2 c + 1 are bytes h, h + 2 of one dword (h its 16-column
    half), a word load for two tiles where a byte load a tile bound the
    stage by issue. Without ``live`` the loads read nothing (zeros)."""
    k_pack = kt * KP + bk
    off = _gluon_dot_preshuffled_w_offset(w_off, k_pack, n_cols, N_PHYS)
    b = gl.amd.cdna4.buffer_load(
        ptr=w,
        offsets=off.to(gl.int32),
        mask=(n_cols < N_PHYS) & (k_pack < K_PACKED) & live,
        cache=".cs" if STREAM else None,
    )
    if kt % 2 == 0:
        word = (
            s_off
            + (n_scale // 32).to(gl.int64) * stride_snb
            + (kt // 2) * 256
            + bsk * 64
            + (n_scale % 16) * 4
        )
        sw = gl.amd.cdna4.buffer_load(
            ptr=ws.to(gl.pointer_type(gl.int32), bitcast=True),
            offsets=(word // 4).to(gl.int32),
            mask=(n_scale < N_PHYS) & live,
        )
    else:
        sw = 0
    return b, sw


@gluon.jit
def _mx_scale(sw, kt: gl.constexpr, n_scale, bsk, K_SCALES: gl.constexpr):
    """Tile kt's scale bytes from :func:`_mx_tile`'s pair dword (127 past
    the K's ``K_SCALES`` groups)."""
    byte = (sw >> (8 * ((n_scale % 32) // 16) + 16 * (kt % 2))) & 255
    return gl.where(kt * KS + bsk < K_SCALES, byte, 127).to(gl.uint8)


@gluon.jit
def _up_stage_slots(
    mb, task, ops, H: gl.constexpr, INTER: gl.constexpr, table, xs, STAGE: gl.constexpr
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
    active, expert, rows, routes, live = _unit_picks(
        table, u, M, schedule.dims(mb.plan).top_k
    )
    if xs is not None:
        # MFMA row r is row r: its route of the unit's expert, if any.
        lm: gl.constexpr = gl.BlockedLayout(
            [1, 1], [4, 16], [1, gl.num_warps()], [1, 0]
        )
        rr = gl.arange(0, M, gl.SliceLayout(1, lm))
        pr = gl.convert_layout(rows, gl.SliceLayout(0, lm))
        pk = gl.convert_layout(routes, gl.SliceLayout(0, lm))
        pv = gl.convert_layout(live, gl.SliceLayout(0, lm))
        hit = (pr[None, :] == rr[:, None]) & pv[None, :]
        routes = gl.sum(gl.where(hit, pk[None, :], 0), axis=1)
        live = gl.sum(gl.where(hit, 1, 0), axis=1) > 0
        rows = rr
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
        DEPTH: gl.constexpr = up_depth(R)
        weights = ()
        for kt in gl.static_range(DEPTH):
            weights += (
                _mx_tile(
                    kt,
                    bk,
                    n_cols,
                    n_cols_s,
                    bsk,
                    ops.w13,
                    ops.w13_scale,
                    w_off,
                    s_off,
                    ops.w13s_stride_nb,
                    N_PHYS,
                    K_PACKED,
                    True,
                ),
            )
        if xs is None:
            lanes: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
            q = gl.arange(0, triton.next_power_of_2(H // moe_input.COLUMNS), lanes)
            moe_input.poll_x(mb, gl.minimum(q, H // moe_input.COLUMNS - 1))
            gl.barrier()
            mb.stamp(STAGE, trace.READY)
            xb = mb._words(moe_input.xw_region(mb.plan)).to(
                gl.pointer_type(gl.uint8), bitcast=True
            )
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
        else:
            mb.stamp(STAGE, trace.READY)
            a_smem, s_smem = xs
        acc = gl.zeros((M, UP_N), dtype=gl.float32, layout=mfma)
        for kt in gl.static_range(NKT):
            if kt + DEPTH < NKT:
                weights += (
                    _mx_tile(
                        kt + DEPTH,
                        bk,
                        n_cols,
                        n_cols_s,
                        bsk,
                        ops.w13,
                        ops.w13_scale,
                        w_off,
                        s_off,
                        ops.w13s_stride_nb,
                        N_PHYS,
                        K_PACKED,
                        True,
                    ),
                )
            a = a_smem.slice(kt * M, M, 0).load(dot_a)
            a_s = s_smem.slice(kt * M, M, 0).load(a_scale_l)
            b_s = _mx_scale(weights[kt - kt % 2][1], kt, n_cols_s, bsk, H // 32)
            acc = _direct_mxfp4_mfma(acc, a, weights[kt][0], a_s, b_s)
        mb.stamp(STAGE, trace.COMPUTED)
        _up_publish(mb, acc, nb, rows, routes, live, INTER, UP_N)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _up_stage_route(
    mb, task, ops, H: gl.constexpr, INTER: gl.constexpr, STAGE: gl.constexpr
):
    """Task ``task`` of up at one row: a route's block."""
    TOP_K: gl.constexpr = schedule.dims(mb.plan).top_k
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
    moe_input.poll_x(mb, gl.minimum(q, H // moe_input.COLUMNS - 1))
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    xb = mr._words(moe_input.xw_region(mr.plan)).to(
        gl.pointer_type(gl.uint8), bitcast=True
    )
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
    sl: gl.constexpr = gl.BlockedLayout([1, 1], [32, 2], [gl.num_warps(), 1], [1, 0])
    scale = gl.convert_layout(scale.to(gl.int32), sl)
    sr = gl.arange(0, M_DUP, gl.SliceLayout(1, sl))[:, None]
    sj = gl.arange(0, OUT // 32, gl.SliceLayout(0, sl))[None, :]
    mr.put("hw", k * CW + nb * (OUT // 8) + wj + wr * 0, words, mask=wr == 0)
    mr.put(
        "hw",
        k * CW + INTER // 8 + nb * (OUT // 32) + sj + sr * 0,
        scale,
        mask=sr == 0,
    )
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
    stash=None,
    jtask=0,
    jlive=False,
    tops=None,
):
    """Task ``task`` of down. With ``stash`` (seam.join_stash), the CTA's
    join task ``jtask``'s inputs load past the weights (the routes' poll
    waits for them) and land in LDS before the partials' puts."""
    TOP_K: gl.constexpr = schedule.dims(mb.plan).top_k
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
    got = mr.poll(router.rt_region(mr.plan), gl.minimum(i, 2 * TOP_K - 1))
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
    # The routes' weight tiles stream in chain order, DDEPTH ahead (the same
    # bytes in flight for wider tasks).
    DDEPTH: gl.constexpr = DOWN_DEPTH if DN <= 128 else DOWN_DEPTH // 2
    NT: gl.constexpr = TOP_K * NKT
    tiles = ()
    for p in gl.static_range(DDEPTH):
        tiles += (
            _mx_tile(
                p % NKT,
                bk,
                n_cols,
                n_cols_s,
                bsk,
                ops.w2,
                ops.w2_scale,
                w_offs[p // NKT],
                s_offs[p // NKT],
                ops.w2s_stride_nb,
                H,
                K_PACKED,
                False,
            ),
        )
    if stash is not None:
        loaded = seam.stash_load(mb, jtask, tops, H, jlive)
    CW: gl.constexpr = INTER // 8 + INTER // 32
    # Every route's intermediate tiles polled as up's tagged pairs into LDS.
    a_smem, s_smem = _poll_tiles(mr, TOP_K * NKT, NKT, CW, INTER // 8, INTER // 32)
    if stash is not None:
        seam.stash_store(stash, loaded)
    mb.stamp(STAGE, trace.READY)
    total = gl.zeros((M_DUP, DN), dtype=gl.float32, layout=mfma)
    for k in gl.static_range(TOP_K):
        acc = gl.zeros((M_DUP, DN), dtype=gl.float32, layout=mfma)
        for kt in gl.static_range(NKT):
            if k * NKT + kt + DDEPTH < NT:
                tiles += (
                    _mx_tile(
                        (k * NKT + kt + DDEPTH) % NKT,
                        bk,
                        n_cols,
                        n_cols_s,
                        bsk,
                        ops.w2,
                        ops.w2_scale,
                        w_offs[(k * NKT + kt + DDEPTH) // NKT],
                        s_offs[(k * NKT + kt + DDEPTH) // NKT],
                        ops.w2s_stride_nb,
                        H,
                        K_PACKED,
                        False,
                    ),
                )
            t = tiles[k * NKT + kt]
            a = a_smem.slice((k * NKT + kt) * M_DUP, M_DUP, 0).load(dot_a)
            a_s = s_smem.slice((k * NKT + kt) * M_DUP, M_DUP, 0).load(a_scale_l)
            b_s = _mx_scale(
                tiles[k * NKT + kt - kt % 2][1], kt, n_cols_s, bsk, INTER // 32
            )
            acc = _direct_mxfp4_mfma(acc, a, t[0], a_s, b_s)
        partial = acc.to(gl.bfloat16)
        total += (partial * gates[k].to(gl.bfloat16)).to(gl.float32)
    if seam.shared_local(schedule.rows(mb.plan)):
        # The shared expert's partial of the task's columns (shd's, on the
        # rank), added as the join added spart (each rounded to BF16, then
        # their sum): the join receives one partial a rank.
        ql: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
        sw = mr.poll("sloc", cb * (DN // 2) + gl.arange(0, DN // 2, ql))
        sh = gl.reshape(
            gl.join(
                (sw << 16).to(gl.float32, bitcast=True),
                (sw & -65536).to(gl.float32, bitcast=True),
            ),
            [DN],
        )
        sh = gl.convert_layout(sh, gl.SliceLayout(0, mfma))
        total = (
            (total.to(gl.bfloat16).to(gl.float32) + sh[None, :])
            .to(gl.bfloat16)
            .to(gl.float32)
        )
    mb.stamp(STAGE, trace.COMPUTED)
    # The routed partial with the shared expert's (seam.shared_local), else
    # the fold adds that (``spart``).
    word = _row_words(total)
    wl: gl.constexpr = gl.BlockedLayout([1, 1], [1, 64], [gl.num_warps(), 1], [1, 0])
    word = gl.convert_layout(word, wl)
    wr = gl.arange(0, M_DUP, gl.SliceLayout(1, wl))[:, None]
    wc = gl.arange(0, DN // 2, gl.SliceLayout(0, wl))[None, :]
    W: gl.constexpr = schedule.world(mb.plan)
    index = RANK * (H // 2) + cb * (DN // 2) + wc + wr * 0
    if schedule.token_parallel(mb.plan):
        # To the row's owner alone (tagged pairs: its join polls them).
        mr.put_peer(
            "mpart", r // schedule.owner_rows(mb.plan), index, word, mask=wr == 0
        )
    elif schedule.rows(mb.plan) <= seam.PAIR_ROWS:
        # Tagged pairs: no flag (its release would wait for the stores).
        for q in gl.static_range(W):
            mr.put_peer("mpart", q, index, word, mask=wr == 0)
    else:
        for q in gl.static_range(W):
            mr.store_words_peer("mpart", q, index, word, mask=wr == 0)
        # A flag a 64 columns (red's and the join's unit).
        for j in gl.static_range(DN // DOWN_N):
            mr.raise_flag_peers("mflag", RANK * (H // DOWN_N) + cb * (DN // DOWN_N) + j)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _w2_block(
    ops, w_off, s_off, cb, H: gl.constexpr, INTER: gl.constexpr, layouts, live=True
):
    """Issue the K tiles of ``w2``'s ``DY_N`` columns ``cb`` of one expert
    (without ``live``, loads that read nothing)."""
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
            _mx_tile(
                kt,
                bk,
                cb * DN + bn,
                cb * DN + bsn,
                bsk,
                ops.w2,
                ops.w2_scale,
                w_off,
                s_off,
                ops.w2s_stride_nb,
                H,
                K_PACKED,
                True,
                live,
            ),
        )
    return tiles


@gluon.jit
def down_unit_stage(
    mb,
    task,
    ops,
    H: gl.constexpr,
    INTER: gl.constexpr,
    table,
    STAGE: gl.constexpr,
    DS: gl.constexpr = DOWN_SUB,
):
    """Run task ``task`` of the expert-major down.

    The task runs ``DOWN_SUB`` blocks of ``DY_N`` columns, block ``task %
    NB`` of them, of unit ``task // NB`` of ``table`` (:func:`pick_table`):
    the expert's weights for them streamed once for every pick of the unit,
    each pick on its own MFMA row, the next block's weights in flight while
    one computes. A pick's output is down's for its route, BF16 times the
    BF16 gate, to ``dy`` as tagged pairs. :func:`dcb_stage` sums a row's
    routes.
    """
    TOP_K: gl.constexpr = schedule.dims(mb.plan).top_k
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    M: gl.constexpr = up_rows(R)
    DN: gl.constexpr = DY_N
    NB: gl.constexpr = H // (DN * DS)
    u = task // NB
    tb = task % NB
    active, expert, rows, routes, live = _unit_picks(
        table, u, M, schedule.dims(mb.plan).top_k
    )
    if active:
        layouts: gl.constexpr = _direct_mxfp4_mfma_layouts(M, DN, KS, gl.num_warps())
        mfma: gl.constexpr = layouts[0]
        dot_a: gl.constexpr = layouts[1]
        a_scale_l: gl.constexpr = layouts[3]
        w_off = expert.to(gl.int64) * ops.w2_stride_e
        s_off = expert.to(gl.int64) * ops.w2s_stride_e
        K_PACKED: gl.constexpr = INTER // 2
        NKT: gl.constexpr = (K_PACKED + KP - 1) // KP
        nxt = _w2_block(ops, w_off, s_off, tb * DS, H, INTER, layouts)
        # Every pick's intermediate polled as up's tagged pairs into LDS.
        CW: gl.constexpr = INTER // 8 + INTER // 32
        a_smem, s_smem, gate = _poll_rows(
            mb,
            rows,
            routes,
            live,
            NKT,
            CW,
            INTER // 8,
            INTER // 32,
            router.rt_region(mb.plan),
            mb.row_offset(rows) + TOP_K + routes,
        )
        mb.stamp(STAGE, trace.READY)
        gate = gate.to(gl.float32, bitcast=True)
        # down_stage's rounding of a route: BF16, times the BF16 gate.
        g = gl.convert_layout(gate.to(gl.bfloat16), gl.SliceLayout(1, mfma))
        # The pair words' places and lanes in the MFMA layout (a lane holds
        # adjacent columns): no exchange between the waves a block.
        cc = gl.arange(0, DN, gl.SliceLayout(0, mfma))[None, :]
        roff = gl.convert_layout(
            mb.row_offset(rows) + routes * (H // 2), gl.SliceLayout(1, mfma)
        )[:, None]
        rlive = gl.convert_layout(live, gl.SliceLayout(1, mfma))[:, None]
        wrow, _ = _pair_split(roff + cc // 2)
        wlive, _ = _pair_split(rlive & (cc >= 0))
        bsl4: gl.constexpr = layouts[4]
        for sb in gl.static_range(DS):
            cur = nxt
            cb = tb * DS + sb
            if sb + 1 < DS:
                nxt = _w2_block(ops, w_off, s_off, cb + 1, H, INTER, layouts)
            acc = gl.zeros((M, DN), dtype=gl.float32, layout=mfma)
            bsn = cb * DN + gl.arange(0, DN, gl.SliceLayout(1, bsl4))[:, None]
            bsk = gl.arange(0, KS, gl.SliceLayout(0, bsl4))[None, :]
            for kt in gl.static_range(NKT):
                a = a_smem.slice(kt * M, M, 0).load(dot_a)
                a_s = s_smem.slice(kt * M, M, 0).load(a_scale_l)
                b_s = _mx_scale(cur[kt - kt % 2][1], kt, bsn, bsk, INTER // 32)
                acc = _direct_mxfp4_mfma(acc, a, cur[kt][0], a_s, b_s)
            y = acc.to(gl.bfloat16) * g[:, None]
            lo, hi = _pair_split(y)
            words = (lo.to(gl.int16, bitcast=True).to(gl.int32) & 0xFFFF) | (
                hi.to(gl.int16, bitcast=True).to(gl.int32) << 16
            )
            mb.put("dy", wrow + cb * (DN // 2), words, mask=wlive)
        mb.stamp(STAGE, trace.COMPUTED)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _add_f32(a, b):
    return a + b


@gluon.jit
def _hosts(c, plan: gl.constexpr, name: gl.constexpr, G: gl.constexpr):
    """1.0 where CTA ``c`` runs a task of stage ``name`` (one round)."""
    base: gl.constexpr = schedule.stage_base(plan, name)
    tasks: gl.constexpr = schedule.stage_tasks(plan, name)
    return (((c + G - base) % G) < tasks).to(gl.float32)


@gluon.jit
def down_balance(plan: gl.constexpr, nup, total, G: gl.constexpr):
    """This CTA's blocks ``[b0, b1)`` of the expert-major down's ``total``
    (unit-major, :func:`down_range_stage`): every CTA's load estimated (us:
    its up tasks of ``nup`` in rounds from CTA 0, the shared expert's and
    the mixes' tasks it runs, then the blocks; serving's costs, ~16 an up
    task and ~2.0 a block) and evened out. Every CTA
    computes the same scan, so the ranges tile the blocks exactly."""
    L: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    # The scan starts at the first CTA of the fewest up tasks: the CTAs
    # free first take the first units (their ups end first); the CTAs of
    # the last round of ups take the last units (they end as those CTAs do).
    lead = nup % G
    c = (gl.arange(0, G, L) + lead) % G
    ups = gl.maximum(nup - c + G - 1, 0) // G
    w = 16.0 * ups.to(gl.float32)
    w += 9.0 * _hosts(c, plan, "shu", G) + 7.0 * _hosts(c, plan, "shd", G)
    if schedule.has_stage(plan, "sha"):
        w += 8.0 * _hosts(c, plan, "sha", G)
    if schedule.has_stage(plan, "mix"):
        w += 5.5 * _hosts(c, plan, "mix", G)
    tf = total.to(gl.float32)
    t = (2.0 * tf + gl.sum(w, axis=0)) / G
    bl = gl.maximum(t - w, 0.0) / 2.0
    incl = gl.associative_scan(bl, 0, _add_f32)
    sc = tf / gl.sum(bl, axis=0)
    # This CTA's position in the scan.
    me = (gl.program_id(0) - lead + G) % G
    pos = gl.arange(0, G, L)
    p0 = gl.sum(gl.where(pos == me - 1, incl, 0.0), axis=0)
    p1 = gl.sum(gl.where(pos == me, incl, 0.0), axis=0)
    b0 = gl.where(me == 0, 0, (p0 * sc + 0.5).to(gl.int32))
    b1 = gl.where(me == G - 1, total, (p1 * sc + 0.5).to(gl.int32))
    return gl.minimum(b0, total), gl.minimum(b1, total)


@gluon.jit
def down_range_stage(
    mb, b0, b1, ops, H: gl.constexpr, INTER: gl.constexpr, table, STAGE: gl.constexpr
):
    """The expert-major down's blocks ``[b0, b1)`` (unit-major,
    :func:`down_balance`): each unit's run of them as :func:`down_unit_stage`
    runs its blocks."""
    NBLK: gl.constexpr = H // DY_N
    M: gl.constexpr = up_rows(schedule.rows(mb.plan))
    layouts: gl.constexpr = _direct_mxfp4_mfma_layouts(M, DY_N, KS, gl.num_warps())
    # The first run's first block; each run issues the next run's first
    # block past its last (not a fill a run).
    u0 = b0 // NBLK
    e0 = _unit_expert(table, u0, M).to(gl.int64)
    nxt = _w2_block(
        ops,
        e0 * ops.w2_stride_e,
        e0 * ops.w2s_stride_e,
        gl.maximum(b0 - u0 * NBLK, 0),
        H,
        INTER,
        layouts,
    )
    for u in range(u0, (b1 + NBLK - 1) // NBLK):
        j0 = gl.maximum(b0 - u * NBLK, 0)
        j1 = gl.minimum(b1 - u * NBLK, NBLK)
        nxt = _down_unit_blocks(
            mb,
            u,
            j0,
            j1,
            ops,
            H,
            INTER,
            table,
            STAGE,
            nxt,
            _unit_expert(table, u + 1, M),
            (u + 1) * NBLK < b1,
        )


@gluon.jit
def _unit_expert(table, u, M: gl.constexpr):
    """The expert of unit ``u`` of :func:`pick_table` (as
    :func:`_unit_picks`)."""
    tab = table[3]
    PP: gl.constexpr = tab.shape[0]
    NW: gl.constexpr = gl.num_warps()
    lm: gl.constexpr = gl.BlockedLayout([1, 1], [4, 16], [1, NW], [1, 0])
    w = tab.index(gl.minimum(u, PP - 1)).load(gl.SliceLayout(1, lm))
    return wave_uniform_i32(gl.maximum(gl.max(w >> 16, axis=0) - 1, 0))


@gluon.jit
def _down_unit_blocks(
    mb,
    u,
    j0,
    j1,
    ops,
    H: gl.constexpr,
    INTER: gl.constexpr,
    table,
    STAGE: gl.constexpr,
    pre,
    en,
    cont,
):
    """Blocks ``j0 .. j1 - 1`` of unit ``u``: :func:`down_unit_stage`'s body
    over a run of blocks (the next block's weights in flight while one
    computes), its first block's weights ``pre`` in flight. Returns the
    weights issued past the run: block 0 of the next unit (expert ``en``)
    when ``cont``."""
    TOP_K: gl.constexpr = schedule.dims(mb.plan).top_k
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    M: gl.constexpr = up_rows(R)
    DN: gl.constexpr = DY_N
    active, expert, rows, routes, live = _unit_picks(table, u, M, TOP_K)
    nxt = pre
    if active & (j0 < j1):
        layouts: gl.constexpr = _direct_mxfp4_mfma_layouts(M, DN, KS, gl.num_warps())
        mfma: gl.constexpr = layouts[0]
        w_off = expert.to(gl.int64) * ops.w2_stride_e
        s_off = expert.to(gl.int64) * ops.w2s_stride_e
        wn_off = en.to(gl.int64) * ops.w2_stride_e
        sn_off = en.to(gl.int64) * ops.w2s_stride_e
        K_PACKED: gl.constexpr = INTER // 2
        NKT: gl.constexpr = (K_PACKED + KP - 1) // KP
        CW: gl.constexpr = INTER // 8 + INTER // 32
        a_smem, s_smem, gate = _poll_rows(
            mb,
            rows,
            routes,
            live,
            NKT,
            CW,
            INTER // 8,
            INTER // 32,
            router.rt_region(mb.plan),
            mb.row_offset(rows) + TOP_K + routes,
        )
        mb.stamp(STAGE, trace.READY)
        gate = gate.to(gl.float32, bitcast=True)
        g = gl.convert_layout(gate.to(gl.bfloat16), gl.SliceLayout(1, mfma))
        # The pair words' places and lanes in the MFMA layout (a lane holds
        # adjacent columns): no exchange between the waves a block.
        cc = gl.arange(0, DN, gl.SliceLayout(0, mfma))[None, :]
        roff = gl.convert_layout(
            mb.row_offset(rows) + routes * (H // 2), gl.SliceLayout(1, mfma)
        )[:, None]
        rlive = gl.convert_layout(live, gl.SliceLayout(1, mfma))[:, None]
        wrow, _ = _pair_split(roff + cc // 2)
        wlive, _ = _pair_split(rlive & (cc >= 0))
        # Two blocks an iteration, ping-pong: a block's registers are dead
        # before its next load, so the loop carries no copy (a copy of
        # registers in flight waits on every load). Past the run the next
        # block is the last again, as loads that read nothing (a load in
        # flight past the run delays the next stage's poll: vmcnt order).
        for cb in range(j0, j1, 2):
            other = _w2_block(
                ops,
                w_off,
                s_off,
                gl.minimum(cb + 1, j1 - 1),
                H,
                INTER,
                layouts,
                cb + 1 < j1,
            )
            _down_block(mb, nxt, cb, a_smem, s_smem, g, wrow, wlive, M, INTER, layouts)
            # Past the run: the next unit's block 0 when the range goes on,
            # else loads that read nothing.
            past = cont & (cb + 2 >= j1)
            nxt = _w2_block(
                ops,
                gl.where(past, wn_off, w_off),
                gl.where(past, sn_off, s_off),
                gl.where(past, 0, gl.minimum(cb + 2, j1 - 1)),
                H,
                INTER,
                layouts,
                past | (cb + 2 < j1),
            )
            if cb + 1 < j1:
                _down_block(
                    mb,
                    other,
                    cb + 1,
                    a_smem,
                    s_smem,
                    g,
                    wrow,
                    wlive,
                    M,
                    INTER,
                    layouts,
                )
        mb.stamp(STAGE, trace.COMPUTED)
    mb.stamp(STAGE, trace.END)
    return nxt


@gluon.jit
def _down_block(
    mb,
    cur,
    cb,
    a_smem,
    s_smem,
    g,
    wrow,
    wlive,
    M: gl.constexpr,
    INTER: gl.constexpr,
    layouts,
):
    """Block ``cb`` of :func:`_down_unit_blocks` (its weights ``cur``): every
    pick's 128 columns, times its gate, to ``dy``."""
    DN: gl.constexpr = DY_N
    mfma: gl.constexpr = layouts[0]
    dot_a: gl.constexpr = layouts[1]
    a_scale_l: gl.constexpr = layouts[3]
    bsl4: gl.constexpr = layouts[4]
    K_PACKED: gl.constexpr = INTER // 2
    NKT: gl.constexpr = (K_PACKED + KP - 1) // KP
    acc = gl.zeros((M, DN), dtype=gl.float32, layout=mfma)
    bsn = cb * DN + gl.arange(0, DN, gl.SliceLayout(1, bsl4))[:, None]
    bsk = gl.arange(0, KS, gl.SliceLayout(0, bsl4))[None, :]
    for kt in gl.static_range(NKT):
        a = a_smem.slice(kt * M, M, 0).load(dot_a)
        a_s = s_smem.slice(kt * M, M, 0).load(a_scale_l)
        b_s = _mx_scale(cur[kt - kt % 2][1], kt, bsn, bsk, INTER // 32)
        acc = _direct_mxfp4_mfma(acc, a, cur[kt][0], a_s, b_s)
    y = acc.to(gl.bfloat16) * g[:, None]
    lo, hi = _pair_split(y)
    words = (lo.to(gl.int16, bitcast=True).to(gl.int32) & 0xFFFF) | (
        hi.to(gl.int16, bitcast=True).to(gl.int32) << 16
    )
    mb.put("dy", wrow + cb * (DN // 2), words, mask=wlive)


@gluon.jit
def dcb_stage(mb, task, H: gl.constexpr, RANK: gl.constexpr, STAGE: gl.constexpr):
    """Run task ``task`` of the combine of the expert-major down.

    The ``DOWN_SUB`` blocks of ``DY_N`` columns of down's task block ``task
    % NB`` of row ``task // NB``: the row's routes' outputs (``dy``'s pairs)
    summed in route order in FP32, as :func:`down_stage` sums them, then
    pushed to every rank as down's routed partial.
    """
    TOP_K: gl.constexpr = schedule.dims(mb.plan).top_k
    mb.stamp(STAGE, trace.START)
    DN: gl.constexpr = DY_N
    NB: gl.constexpr = H // (DN * DOWN_SUB)
    r = task // NB
    tb = task % NB
    mr = mb.row(r)
    # Every route's pairs of the task's words in one round trip, a word's
    # routes on one thread (summed in route order there).
    NWORD: gl.constexpr = DOWN_SUB * DN // 2
    KP2: gl.constexpr = triton.next_power_of_2(TOP_K)
    PER: gl.constexpr = max(NWORD // (64 * gl.num_warps()), 1)
    l2: gl.constexpr = gl.BlockedLayout(
        [KP2, PER], [1, 64], [1, gl.num_warps()], [0, 1]
    )
    wl: gl.constexpr = gl.SliceLayout(0, l2)
    w = tb * NWORD + gl.arange(0, NWORD, wl)
    kk = gl.arange(0, KP2, gl.SliceLayout(1, l2))[:, None]
    didx = gl.minimum(kk, TOP_K - 1) * (H // 2) + w[None, :]
    if seam.shared_local(schedule.rows(mb.plan)):
        # The shared expert's partial (sloc) in the same round trip.
        got, sw = mr.poll_many(("dy", "sloc"), (didx, w))
    else:
        got = mr.poll("dy", didx)
    mb.stamp(STAGE, trace.READY)
    W: gl.constexpr = schedule.world(mb.plan)
    lo = gl.zeros((NWORD,), dtype=gl.float32, layout=wl)
    hi = gl.zeros((NWORD,), dtype=gl.float32, layout=wl)
    for q in gl.static_range(TOP_K):
        g = gl.sum(gl.where(kk == q, got, 0), axis=0)
        lo += (g << 16).to(gl.float32, bitcast=True)
        hi += (g & -65536).to(gl.float32, bitcast=True)
    if seam.shared_local(schedule.rows(mb.plan)):
        # The shared expert's partial (shd's, on the rank), added as the
        # row-major down adds it (each rounded to BF16, then their sum).
        lo = (
            lo.to(gl.bfloat16).to(gl.float32) + (sw << 16).to(gl.float32, bitcast=True)
        ).to(gl.bfloat16)
        hi = (
            hi.to(gl.bfloat16).to(gl.float32)
            + (sw & -65536).to(gl.float32, bitcast=True)
        ).to(gl.bfloat16)
    word = (lo.to(gl.bfloat16).to(gl.int16, bitcast=True).to(gl.int32) & 0xFFFF) | (
        hi.to(gl.bfloat16).to(gl.int16, bitcast=True).to(gl.int32) << 16
    )
    if schedule.token_parallel(mb.plan):
        # To the row's owner alone (tagged pairs: its join polls them).
        mr.put_peer(
            "mpart", r // schedule.owner_rows(mb.plan), RANK * (H // 2) + w, word
        )
    elif schedule.rows(mb.plan) <= seam.PAIR_ROWS:
        # Tagged pairs: no flag (its release would wait for the stores).
        for q in gl.static_range(W):
            mr.put_peer("mpart", q, RANK * (H // 2) + w, word)
    else:
        for q in gl.static_range(W):
            mr.store_words_peer("mpart", q, RANK * (H // 2) + w, word)
        # A flag a 64 columns (red's and the join's unit), once every
        # block's stores are out: the first raise waits for them all.
        for j in gl.static_range(DOWN_SUB * DN // DOWN_N):
            mr.raise_flag_peers(
                "mflag", RANK * (H // DOWN_N) + tb * (DOWN_SUB * DN // DOWN_N) + j
            )
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _pair_split(x):
    """``[M, N]`` as its even and odd columns ``[M, N / 2]``, in place in
    the MFMA layout (a lane holds adjacent columns)."""
    M: gl.constexpr = x.shape[0]
    N: gl.constexpr = x.shape[1]
    return gl.split(gl.reshape(x, [M, N // 2, 2]))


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
    NWD: gl.constexpr = DOWN_N // 2
    wl: gl.constexpr = gl.BlockedLayout([1, 4], [8, 8], [gl.num_warps(), 1], [1, 0])
    wr = gl.arange(0, RP, gl.SliceLayout(1, wl))
    wc = gl.arange(0, NWD, gl.SliceLayout(0, wl))
    PAIRS: gl.constexpr = R <= seam.PAIR_ROWS
    # The down tasks added the shared expert's partial (seam.shared_local).
    SL: gl.constexpr = seam.shared_local(R)
    if PAIRS:
        # The ranks' partials as tagged pairs, one a thread ([W, RP, NWD]
        # flat), then through LDS into the words layout.
        N: gl.constexpr = W * RP * NWD
        pl: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
        f = gl.arange(0, N, pl)
        at = (
            mb.row_offset(f // NWD % RP)
            + f // (RP * NWD) * (H // 2)
            + task * NWD
            + f % NWD
        )
        if SL:
            flat = mb.poll("mpart", at)
            sflat = gl.zeros_like(flat)
        else:
            flat, sflat = mb.poll_many(("mpart", "spart"), (at, at))
        sl2: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
        m_smem = gl.allocate_shared_memory(gl.int32, [W * RP, NWD], sl2)
        s_smem = gl.allocate_shared_memory(gl.int32, [W * RP, NWD], sl2)
        m_smem.store(gl.reshape(flat, [W * RP, NWD]))
        s_smem.store(gl.reshape(sflat, [W * RP, NWD]))
        m_smem = m_smem.reinterpret(gl.int32, [W, RP, NWD], sl2)
        s_smem = s_smem.reinterpret(gl.int32, [W, RP, NWD], sl2)
    else:
        fl: gl.constexpr = gl.BlockedLayout(
            [1, 1], [16, 4], [gl.num_warps(), 1], [1, 0]
        )
        fr = gl.arange(0, RP, gl.SliceLayout(1, fl))[:, None]
        fs = gl.arange(0, W, gl.SliceLayout(0, fl))[None, :]
        mb.poll_flags("mflag", mb.row_offset(fr) + fs * NB + task)
        if not SL:
            # A flag a shd task (64 columns, as red's).
            mb.poll_flags("sflag", fs * NB + task + fr * 0)
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    cl: gl.constexpr = gl.BlockedLayout([1, 8], [8, 8], [gl.num_warps(), 1], [1, 0])
    total = gl.zeros([RP, DOWN_N], gl.float32, cl)
    for p in gl.static_range(W):
        if PAIRS:
            got = m_smem.index(p).load(wl)
            sgot = s_smem.index(p).load(wl)
        else:
            at = (2 * mb.row_offset(wr) + p * (H // 2))[:, None] + (task * NWD + wc)[
                None, :
            ]
            got = mb.load_words("mpart", at)
            if SL:
                sgot = gl.zeros_like(got)
            else:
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
