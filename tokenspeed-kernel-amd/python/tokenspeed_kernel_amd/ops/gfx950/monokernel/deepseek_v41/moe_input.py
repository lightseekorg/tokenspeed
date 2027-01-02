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

"""The MoE input of a DeepSeek V4.1 layer: the FFN norm of the seam's ``y``
and its three encodings.

* nrm, a task a row: ``rs = rsqrt(sum(y^2) / H + eps)`` from the seam's
  partials (``sp``), summed in task order.
* xq, 40 tasks of 128 columns (every row): ``x = bf16(y rs w)``
  (``mhc_apply_pre``'s norm), stored under one flag a task as plain words:
  BF16 ``x`` (no stage reads it since the router computes its own from
  ``y``: the kernel tests check the norm through it), MXFP4 (the routed
  experts' input:
  TokenSpeed's activation quantizer, ``mx.quantize_mxfp4``) and group-32
  E4M3 with UE8M0 exponents (the shared expert's input:
  ``gluon_quantize_fp8_group32_ue8m0_gfx950``'s rounding, the V4.1
  reference quantizer).

A launch with the next layer's boundary (``tail``) also runs xa, 40 tasks
of 128 columns: the next layer's attention input ``bf16(y2 rs2 w)``
(``mhc_apply_pre`` with the attention norm) and its group-32 E4M3 encoding
to global memory, with each task's own nrm of the join's partials (``sp2``).

Word layout of ``xw`` a row (``Layout``): BF16 ``x`` (H / 2 words), the
MXFP4 bytes (H / 8 words) and their exponents (H / 128 words), the E4M3
bytes (H / 4 words) and their exponents (H / 128 words).
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import aggregate, gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mx, schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import seam
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage, placement

cdna4 = gl.amd.cdna4

COLUMNS = gl.constexpr(128)  # columns of an xq task: 4 groups of 32


def xq_tasks(hidden: int) -> int:
    return hidden // int(COLUMNS)


def xw_words(hidden: int) -> int:
    """Words of a row's ``xw``."""
    return hidden // 2 + hidden // 8 + hidden // 128 + hidden // 4 + hidden // 128


# Past XN_ROWS rows xn sums the join's partials for xa.
XN_ROWS = 16


def regions(hidden: int) -> tuple[tuple[str, int], ...]:
    return (
        ("rs", 1),  # FP32 rsqrt of the row's mean square of y
        ("rs2", 1),  # FP32 rsqrt of the row's mean square of the join's y2 (xn)
        # FP32 rsqrt of the row's mean square of the last join's y2 (fmx,
        # for a front whose input is the unnormalized y2 w: fold_plan)
        ("rsx", 1),
        ("xw", xw_words(hidden) // 2),  # words (half the pairs)
        ("xflag", xq_tasks(hidden)),  # row 0: a flag an xq task
        # Token parallel (peer regions): xw from every rank, row 0: a flag an
        # xq task of each rank (rank r's task t at r * tasks + t).
        ("xwp", xw_words(hidden) // 2),
        ("xflp", 4 * xq_tasks(hidden)),
        # The next layer's input codes and their exponents (x8s's bytes) a
        # row from the rows' owners' join (the next launch reads them).
        ("xg", (hidden // 4 + hidden // 128) // 2 + hidden // 4),
        # Row 0: a flag a rank, raised as its next launch starts (its last
        # launch's stores are then in).
        ("xgf", 4),
        ("rsxp", 1),  # rsx from the row's owner (fmx)
    )


# Token parallel peer regions and flags.
PEERS = ("xwp", "xflp", "xg", "xgf", "rsxp")
FLAGS = ("xflp", "xgf")


@gluon.constexpr_function
def xq_tasks_c(H):
    """Return :func:`xq_tasks` at compile time."""
    return int(H) // int(COLUMNS)


@gluon.jit
def poll_x(mb, q):
    """Wait for xq tasks ``q`` (any layout) of every row: with token
    parallel, each rank's (``mb`` the launch's view)."""
    if schedule.token_parallel(mb.plan):
        T: gl.constexpr = xq_tasks_c(schedule.dims(mb.plan).hidden)
        W: gl.constexpr = schedule.world(mb.plan)
        # Every rank's flags in one poll (a poll ends waiting for every load
        # in flight: a poll a rank was a round trip a rank).
        gl.static_assert(W == 1 or W == 2 or W == 4 or W == 8, "W a power of 2")
        if W == 1:
            mb.poll_flags("xflp", q)
        elif W == 2:
            mb.poll_flags("xflp", gl.join(q, T + q))
        elif W == 4:
            mb.poll_flags(
                "xflp", gl.join(gl.join(q, T + q), gl.join(2 * T + q, 3 * T + q))
            )
        else:
            mb.poll_flags(
                "xflp",
                gl.join(
                    gl.join(gl.join(q, T + q), gl.join(2 * T + q, 3 * T + q)),
                    gl.join(
                        gl.join(4 * T + q, 5 * T + q), gl.join(6 * T + q, 7 * T + q)
                    ),
                ),
            )
    else:
        mb.poll_flags("xflag", q)


@gluon.constexpr_function
def xw_region(plan):
    """The region of the MoE input's words: every rank's own rows' in a
    token-parallel launch."""
    return "xwp" if plan.plan.token_parallel else "xw"


@gluon.constexpr_function
def xflag_region(plan):
    return "xflp" if plan.plan.token_parallel else "xflag"


def stages(bases: dict[str, int], rows: int, hidden: int) -> tuple[Stage, ...]:
    nrm, xq = placement(bases, ("nrm", "xq"))
    return (
        Stage("nrm", rows, nrm, reads=("sp",), writes=("rs",)),
        Stage(
            "xq",
            xq_tasks(hidden),
            xq,
            reads=("rs", "yw", "yflag"),
            writes=("xw", "xflag"),
        ),
    )


def tail_stages(bases: dict[str, int], rows: int, hidden: int) -> tuple[Stage, ...]:
    """The xa stage of a launch with the next layer's boundary; past
    ``XN_ROWS`` rows after xn, a task a row that sums the join's partials
    once (every xa task polls its rows' scales, not every partial)."""
    xn, xa = placement(bases, ("xn", "xa"))
    if rows <= XN_ROWS:
        return (Stage("xa", xq_tasks(hidden), xa, reads=("sp2", "yw2", "yflag2")),)
    return (
        Stage("xn", rows, xn, reads=("sp2",), writes=("rs2",)),
        Stage("xa", xq_tasks(hidden), xa, reads=("rs2", "yw2", "yflag2")),
    )


@gluon.constexpr_function
def x16_word(H):
    """Word of ``xw`` where BF16 ``x`` starts."""
    return 0


@gluon.constexpr_function
def x4_word(H):
    """Word where the MXFP4 bytes start."""
    return H // 2


@gluon.constexpr_function
def x4s_word(H):
    """Word where the MXFP4 exponents start."""
    return H // 2 + H // 8


@gluon.constexpr_function
def x8_word(H):
    """Word where the E4M3 bytes start."""
    return H // 2 + H // 8 + H // 128


@gluon.constexpr_function
def x8s_word(H):
    """Word where the E4M3 exponents start."""
    return H // 2 + H // 8 + H // 128 + H // 4


@aggregate
class NormOps:
    norm_w: gl.tensor  # BF16 [H] the FFN norm's weight


@gluon.jit
def nrm_stage(
    mb,
    H: gl.constexpr,
    EPS: gl.constexpr,
    STAGE: gl.constexpr,
    SPR: gl.constexpr = "sp",
    RS: gl.constexpr = "rs",
):
    """The nrm task of the row that ``mb`` views (xn's: ``SPR`` "sp2",
    ``RS`` "rs2")."""
    mb.stamp(STAGE, trace.START)
    T: gl.constexpr = H // seam.COLUMNS
    TP: gl.constexpr = triton.next_power_of_2(T)
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    t = gl.arange(0, TP, lanes)
    got = mb.poll(SPR, gl.minimum(t, T - 1) * seam.SP).to(gl.float32, bitcast=True)
    got = gl.where(t < T, got, 0.0)
    mb.stamp(STAGE, trace.READY)
    rs = gl.rsqrt(gl.sum(got, axis=0) / H + EPS)
    one = gl.arange(0, 1, lanes)
    mb.put(RS, one, gl.full([1], 0.0, gl.float32, lanes) + rs)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def xa_stage(
    mb,
    task,
    tops,
    H: gl.constexpr,
    EPS: gl.constexpr,
    STAGE: gl.constexpr,
    YW: gl.constexpr,
    YFLAG: gl.constexpr,
    SPR: gl.constexpr,
    FLAG: gl.constexpr,
    RS: gl.constexpr = "",
):
    """Task ``task`` of xa: columns ``128 task ..`` of every row's next
    attention input, ``bf16(y2 rs2 w)``, to ``tops.x_out`` and its E4M3
    codes and exponents to ``tops.x8_out`` and ``tops.x8s_out``; ``rs2`` is
    nrm's sum of the join's partials (in the same order). With ``FLAG``
    (the attention front's entry, whose stages read them in the launch) the
    outputs are written through under the task's flag of that region. With
    ``RS`` the rows' scales are xn's in that region."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    RP: gl.constexpr = triton.next_power_of_2(R)
    G: gl.constexpr = RP * 4
    gl_: gl.constexpr = _group_layout(gl.num_warps())
    g = gl.arange(0, G, gl.SliceLayout(1, gl_))
    j = gl.arange(0, 32, gl.SliceLayout(0, gl_))
    gr = g // 4
    col = task * COLUMNS + (g % 4)[:, None] * 32 + j[None, :]
    w = gl.load(tops.norm_w + col).to(gl.float32)
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    q = gl.arange(0, 4, lanes)
    mb.poll_flags(YFLAG, task * 4 + q)
    if RS != "":
        rs = mb.poll(RS, mb.row_offset(gl.minimum(gr, R - 1))).to(
            gl.float32, bitcast=True
        )
    else:
        # The rows' partials of y2^2, a task a lane as nrm's.
        T: gl.constexpr = H // seam.COLUMNS
        TP: gl.constexpr = triton.next_power_of_2(T)
        nl: gl.constexpr = gl.BlockedLayout(
            [1, 1], [1, 64], [1, gl.num_warps()], [1, 0]
        )
        nr = gl.arange(0, RP, gl.SliceLayout(1, nl))
        nt = gl.arange(0, TP, gl.SliceLayout(0, nl))[None, :]
        got = mb.poll(
            SPR,
            mb.row_offset(gl.minimum(nr, R - 1))[:, None]
            + gl.minimum(nt, T - 1) * seam.SP,
        ).to(gl.float32, bitcast=True)
        rs = gl.rsqrt(gl.sum(gl.where(nt < T, got, 0.0), axis=1) / H + EPS)
        rs = gl.reshape(
            gl.broadcast(rs[:, None], gl.zeros([RP, 4], gl.float32, nl))[0], [G]
        )
        rs = gl.convert_layout(rs, gl.SliceLayout(1, gl_))
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    wl: gl.constexpr = gl.BlockedLayout([1, 4], [16, 4], [gl.num_warps(), 1], [1, 0])
    wg = gl.arange(0, G, gl.SliceLayout(1, wl))
    wj = gl.arange(0, 16, gl.SliceLayout(0, wl))
    yw = mb.load_words(
        YW,
        (2 * mb.row_offset(wg // 4) + task * 64 + (wg % 4) * 16)[:, None] + wj[None, :],
    )
    lo = (yw << 16).to(gl.float32, bitcast=True)
    hi = (yw & -65536).to(gl.float32, bitcast=True)
    y = gl.convert_layout(gl.reshape(gl.join(lo, hi), [G, 32]), gl_)
    x = ((y * rs[:, None]) * w).to(gl.bfloat16)
    live = (gr < R)[:, None]
    CACHE: gl.constexpr = seam.out_cache(mb.plan, "" if FLAG is None else ".wt")
    cdna4.buffer_store(x, tops.x_out, (gr * H)[:, None] + col, mask=live, cache=CACHE)
    codes, exponent = _quantize_e4m3(x.to(gl.float32))
    cdna4.buffer_store(
        codes, tops.x8_out, (gr * H)[:, None] + col, mask=live, cache=CACHE
    )
    cdna4.buffer_store(
        exponent.to(gl.uint8),
        tops.x8s_out,
        gr * (H // 32) + task * 4 + g % 4,
        mask=gr < R,
        cache=CACHE,
    )
    if FLAG is not None:
        mb.raise_flag(FLAG, task)
    if schedule.token_parallel(mb.plan):
        # The rows' owner: the next launch's input (codes, exponents and x)
        # to every rank's xg (this launch's copy), as the fold join's.
        xg = (mb.scratch + mb._base("xg")).to(gl.pointer_type(gl.uint8), bitcast=True)
        rb = 8 * mb.row_offset(gr)
        for p in gl.static_range(schedule.world(mb.plan)):
            xp = mb.peers.translate(xg, p)
            cdna4.buffer_store(
                codes.to(gl.uint8, bitcast=True), xp, rb[:, None] + col, mask=live
            )
            cdna4.buffer_store(
                exponent.to(gl.uint8), xp, rb + H + task * 4 + g % 4, mask=gr < R
            )
            cdna4.buffer_store(
                x,
                xp.to(gl.pointer_type(gl.bfloat16), bitcast=True),
                ((rb + H + H // 32) // 2)[:, None] + col,
                mask=live,
            )
    seam.exit_flag(mb, STAGE, task)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def x_rows(mb, x, H: gl.constexpr):
    """The attention input ``x`` of every row and its row stride (elements):
    with the input from the last launch's owners (``xgs``) their copy in
    ``xg`` (after their start flags), else ``x`` itself."""
    if schedule.has_stage(mb.plan, "xgs"):
        W: gl.constexpr = schedule.world(mb.plan)
        fl: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
        f = gl.arange(0, 64, fl)
        mb.poll_flags("xgf", gl.minimum(f, W - 1))
        gl.barrier()
        xg = (
            mb.scratch
            + schedule.region(mb.plan, "xg")
            + (1 - mb.peers.parity) * schedule.peer_copy(mb.plan, "xg")
        )
        ptr = xg.to(gl.pointer_type(gl.uint8), bitcast=True) + (H + H // 32)
        return ptr.to(gl.pointer_type(gl.bfloat16), bitcast=True), _x_stride(mb.plan)
    else:
        return x, H


@gluon.constexpr_function
def _x_stride(plan):
    """BF16 elements between rows' ``xg`` copies."""
    return 4 * plan.plan.row_pairs


@gluon.constexpr_function
def _group_layout(num_warps):
    """``[G, 32]`` groups with 8 consecutive values a lane (the scaled
    downcast's layout)."""
    return gl.BlockedLayout([1, 8], [16, 4], [num_warps, 1], [1, 0])


# The group-32 E4M3 quantization (the join's too, in seam).
_quantize_e4m3 = seam.quantize_e4m3


@gluon.jit
def _pack_exponents(e, G4: gl.constexpr):
    """``[G4 * 4]`` exponent bytes (int32 values) as ``[G4]`` words."""
    b = gl.reshape(e & 255, [G4, 4])
    shift = gl.arange(0, 4, gl.SliceLayout(0, b.type.layout)) * 8
    return gl.sum(b << shift[None, :], axis=1)


@gluon.jit
def _store_x(mb, index, values, mask, ALL: gl.constexpr, RANK: gl.constexpr):
    """Store xq's words: with token parallel to every rank's ``xwp`` (to
    this rank's alone unless ``ALL``), else to ``xw``."""
    if schedule.token_parallel(mb.plan):
        if ALL:
            for p in gl.static_range(schedule.world(mb.plan)):
                mb.store_words_peer("xwp", p, index, values, mask=mask)
        else:
            mb.store_words_peer("xwp", RANK, index, values, mask=mask)
    else:
        mb.store_words("xw", index, values, mask=mask)


@gluon.jit
def xq_stage(
    mb, task, ops, H: gl.constexpr, STAGE: gl.constexpr, RANK: gl.constexpr = 0
):
    """Task ``task`` of xq: columns ``128 task ..`` of every row (with
    token parallel ``mb`` is the view of the rank's own rows: their words go
    to every rank)."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    RP: gl.constexpr = triton.next_power_of_2(R)
    G: gl.constexpr = RP * 4  # groups of 32 of the task's rows
    gl_: gl.constexpr = _group_layout(gl.num_warps())
    g = gl.arange(0, G, gl.SliceLayout(1, gl_))
    j = gl.arange(0, 32, gl.SliceLayout(0, gl_))
    gr = g // 4  # the group's row
    gq = g % 4  # the group's quarter of the task's columns
    col = task * COLUMNS + gq[:, None] * 32 + j[None, :]
    w = gl.load(ops.norm_w + col).to(gl.float32)
    # The seam tasks of these columns, and every row's norm scale.
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    q = gl.arange(0, 4, lanes)
    # The flags and the rows' norm scale in one poll (a poll each was a
    # round trip each).
    got = mb.poll_many(("yflag", "rs"), (task * 4 + q, mb.row_offset(gr)))
    rs = got[1].to(gl.float32, bitcast=True)
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    # y of the rows' groups: 16 words a group.
    wl: gl.constexpr = gl.BlockedLayout([1, 4], [16, 4], [gl.num_warps(), 1], [1, 0])
    wg = gl.arange(0, G, gl.SliceLayout(1, wl))
    wj = gl.arange(0, 16, gl.SliceLayout(0, wl))
    yw = mb.load_words(
        "yw",
        (2 * mb.row_offset(wg // 4) + task * 64 + (wg % 4) * 16)[:, None] + wj[None, :],
    )
    lo = (yw << 16).to(gl.float32, bitcast=True)
    hi = (yw & -65536).to(gl.float32, bitcast=True)
    y = gl.convert_layout(gl.reshape(gl.join(lo, hi), [G, 32]), gl_)
    x = ((y * rs[:, None]) * w).to(gl.bfloat16).to(gl.float32)
    # BF16 x: 16 words a group, from the group layout (a lane's 8 values:
    # 4 words); every format stores from its own layout (no conversion).
    xlo, xhi = gl.split(gl.reshape(x.to(gl.bfloat16), [G, 16, 2]))
    xword = (xlo.to(gl.int16, bitcast=True).to(gl.int32) & 0xFFFF) | (
        xhi.to(gl.int16, bitcast=True).to(gl.int32) << 16
    )
    xg = gl.arange(0, G, gl.SliceLayout(1, xword.type.layout))
    xj = gl.arange(0, 16, gl.SliceLayout(0, xword.type.layout))
    _store_x(
        mb,
        (2 * mb.row_offset(xg // 4) + x16_word(H) + task * 64 + (xg % 4) * 16)[:, None]
        + xj[None, :],
        xword,
        (xg // 4 < R)[:, None],
        False,
        RANK,
    )
    # MXFP4: 16 bytes (4 words) and one exponent byte a group.
    packed, e4 = mx.quantize_mxfp4(x)
    p4 = mx.pack_bytes(packed)  # [G, 4]
    pg = gl.arange(0, G, gl.SliceLayout(1, p4.type.layout))
    pj = gl.arange(0, 4, gl.SliceLayout(0, p4.type.layout))
    _store_x(
        mb,
        (2 * mb.row_offset(pg // 4) + x4_word(H) + task * 16 + (pg % 4) * 4)[:, None]
        + pj[None, :],
        p4,
        (pg // 4 < R)[:, None],
        True,
        RANK,
    )
    # E4M3: 32 bytes (8 words) a group.
    codes, e8 = _quantize_e4m3(x)
    c8 = mx.pack_bytes(codes)  # [G, 8]
    cg = gl.arange(0, G, gl.SliceLayout(1, c8.type.layout))
    cj = gl.arange(0, 8, gl.SliceLayout(0, c8.type.layout))
    _store_x(
        mb,
        (2 * mb.row_offset(cg // 4) + x8_word(H) + task * 32 + (cg % 4) * 8)[:, None]
        + cj[None, :],
        c8,
        (cg // 4 < R)[:, None],
        True,
        RANK,
    )
    # One exponent word a row for each format: the task's 4 groups.
    e4w = _pack_exponents(e4.to(gl.int32), RP)
    e8w = _pack_exponents(e8, RP)
    er = gl.arange(0, RP, e4w.type.layout)
    _store_x(mb, 2 * mb.row_offset(er) + x4s_word(H) + task, e4w, er < R, True, RANK)
    er8 = gl.arange(0, RP, e8w.type.layout)
    _store_x(mb, 2 * mb.row_offset(er8) + x8s_word(H) + task, e8w, er8 < R, True, RANK)
    if schedule.token_parallel(mb.plan):
        # Rank RANK's flag of the task on every rank, at row 0 of the launch
        # (the own rows' view starts at row RANK * R).
        mb.raise_flag_peers(
            "xflp",
            RANK * xq_tasks_c(H) + task - RANK * R * schedule.row_pairs(mb.plan),
        )
    else:
        mb.raise_flag("xflag", task)
    mb.stamp(STAGE, trace.END)
