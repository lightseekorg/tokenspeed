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


def regions(hidden: int) -> tuple[tuple[str, int], ...]:
    return (
        ("rs", 1),  # FP32 rsqrt of the row's mean square of y
        ("xw", xw_words(hidden) // 2),  # words (half the pairs)
        ("xflag", xq_tasks(hidden)),  # row 0: a flag an xq task
    )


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
    """The xa stage of a launch with the next layer's boundary."""
    (xa,) = placement(bases, ("xa",))
    return (Stage("xa", xq_tasks(hidden), xa, reads=("sp2", "yw2", "yflag2")),)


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
def nrm_stage(mb, H: gl.constexpr, EPS: gl.constexpr, STAGE: gl.constexpr):
    """The nrm task of the row that ``mb`` views."""
    mb.stamp(STAGE, trace.START)
    T: gl.constexpr = H // seam.COLUMNS
    TP: gl.constexpr = triton.next_power_of_2(T)
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    t = gl.arange(0, TP, lanes)
    got = mb.poll("sp", gl.minimum(t, T - 1) * seam.SP).to(gl.float32, bitcast=True)
    got = gl.where(t < T, got, 0.0)
    mb.stamp(STAGE, trace.READY)
    rs = gl.rsqrt(gl.sum(got, axis=0) / H + EPS)
    one = gl.arange(0, 1, lanes)
    mb.put("rs", one, gl.full([1], 0.0, gl.float32, lanes) + rs)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def xa_stage(
    mb,
    task,
    tops,
    H: gl.constexpr,
    EPS: gl.constexpr,
    STAGE: gl.constexpr,
    YW: gl.constexpr = "yw2",
    YFLAG: gl.constexpr = "yflag2",
    SPR: gl.constexpr = "sp2",
    FLAG: gl.constexpr = None,
):
    """Task ``task`` of xa: columns ``128 task ..`` of every row's next
    attention input, ``bf16(y2 rs2 w)``, to ``tops.x_out`` and its E4M3
    codes and exponents to ``tops.x8_out`` and ``tops.x8s_out``; ``rs2`` is
    nrm's sum of the join's partials (in the same order). With ``FLAG``
    (the attention front's entry, whose stages read them in the launch) the
    outputs are written through under the task's flag of that region."""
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
    # The rows' partials of y2^2, a task a lane as nrm's.
    T: gl.constexpr = H // seam.COLUMNS
    TP: gl.constexpr = triton.next_power_of_2(T)
    nl: gl.constexpr = gl.BlockedLayout([1, 1], [1, 64], [1, gl.num_warps()], [1, 0])
    nr = gl.arange(0, RP, gl.SliceLayout(1, nl))
    nt = gl.arange(0, TP, gl.SliceLayout(0, nl))[None, :]
    got = mb.poll(
        SPR,
        mb.row_offset(gl.minimum(nr, R - 1))[:, None] + gl.minimum(nt, T - 1) * seam.SP,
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
    CACHE: gl.constexpr = "" if FLAG is None else ".wt"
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
    mb.stamp(STAGE, trace.END)


@gluon.constexpr_function
def _group_layout(num_warps):
    """``[G, 32]`` groups with 8 consecutive values a lane (the scaled
    downcast's layout)."""
    return gl.BlockedLayout([1, 8], [16, 4], [num_warps, 1], [1, 0])


@gluon.jit
def _quantize_e4m3(x):
    """Group-32 E4M3 codes and UE8M0 exponents of FP32 ``x [G, 32]``
    (BF16 values), rounded as ``gluon_quantize_fp8_group32_ue8m0_gfx950``."""
    amax = gl.maximum(gl.max(gl.abs(x), axis=1), 1.0e-4)
    bits = (amax * (1.0 / 448.0)).to(gl.int32, bitcast=True)
    exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(gl.int32)
    inverse = 1.0 / (exponent << 23).to(gl.float32, bitcast=True)
    return (x * inverse[:, None]).to(gl.float8e4nv), exponent


@gluon.jit
def _pack_exponents(e, G4: gl.constexpr):
    """``[G4 * 4]`` exponent bytes (int32 values) as ``[G4]`` words."""
    b = gl.reshape(e & 255, [G4, 4])
    shift = gl.arange(0, 4, gl.SliceLayout(0, b.type.layout)) * 8
    return gl.sum(b << shift[None, :], axis=1)


@gluon.jit
def xq_stage(mb, task, ops, H: gl.constexpr, STAGE: gl.constexpr):
    """Task ``task`` of xq: columns ``128 task ..`` of every row."""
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
    mb.poll_flags("yflag", task * 4 + q)
    rs = mb.poll("rs", mb.row_offset(gr)).to(gl.float32, bitcast=True)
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
    # BF16 x: 16 words a group.
    pairs: gl.constexpr = gl.BlockedLayout(
        [1, 1, 2], [16, 4, 1], [gl.num_warps(), 1, 1], [2, 1, 0]
    )
    xp = gl.convert_layout(gl.reshape(x.to(gl.bfloat16), [G, 16, 2]), pairs)
    xlo, xhi = gl.split(xp)
    xword = (xlo.to(gl.int16, bitcast=True).to(gl.int32) & 0xFFFF) | (
        xhi.to(gl.int16, bitcast=True).to(gl.int32) << 16
    )
    xword = gl.convert_layout(xword, wl)
    wlive = (wg // 4 < R)[:, None]
    wrow = 2 * mb.row_offset(wg // 4)
    mb.store_words(
        "xw",
        (wrow + x16_word(H) + task * 64 + (wg % 4) * 16)[:, None] + wj[None, :],
        xword,
        mask=wlive,
    )
    # MXFP4: 16 bytes (4 words) and one exponent byte a group.
    packed, e4 = mx.quantize_mxfp4(x)
    p4 = mx.pack_bytes(packed)  # [G, 4]
    pl: gl.constexpr = gl.BlockedLayout([1, 1], [16, 4], [gl.num_warps(), 1], [1, 0])
    p4 = gl.convert_layout(p4, pl)
    pg = gl.arange(0, G, gl.SliceLayout(1, pl))
    pj = gl.arange(0, 4, gl.SliceLayout(0, pl))
    mb.store_words(
        "xw",
        (2 * mb.row_offset(pg // 4) + x4_word(H) + task * 16 + (pg % 4) * 4)[:, None]
        + pj[None, :],
        p4,
        mask=(pg // 4 < R)[:, None],
    )
    # E4M3: 32 bytes (8 words) a group.
    codes, e8 = _quantize_e4m3(x)
    c8 = mx.pack_bytes(codes)  # [G, 8]
    cl: gl.constexpr = gl.BlockedLayout([1, 2], [16, 4], [gl.num_warps(), 1], [1, 0])
    c8 = gl.convert_layout(c8, cl)
    cg = gl.arange(0, G, gl.SliceLayout(1, cl))
    cj = gl.arange(0, 8, gl.SliceLayout(0, cl))
    mb.store_words(
        "xw",
        (2 * mb.row_offset(cg // 4) + x8_word(H) + task * 32 + (cg % 4) * 8)[:, None]
        + cj[None, :],
        c8,
        mask=(cg // 4 < R)[:, None],
    )
    # One exponent word a row for each format: the task's 4 groups.
    el: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    e4w = _pack_exponents(gl.convert_layout(e4.to(gl.int32), el), RP)
    e8w = _pack_exponents(gl.convert_layout(e8, el), RP)
    er = gl.arange(0, RP, e4w.type.layout)
    mb.store_words("xw", 2 * mb.row_offset(er) + x4s_word(H) + task, e4w, mask=er < R)
    er8 = gl.arange(0, RP, e8w.type.layout)
    mb.store_words("xw", 2 * mb.row_offset(er8) + x8s_word(H) + task, e8w, mask=er8 < R)
    mb.raise_flag("xflag", task)
    mb.stamp(STAGE, trace.END)
