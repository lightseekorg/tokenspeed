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

"""The shared expert of a DeepSeek V4.1 layer (this rank's ``inter`` columns
of TokenSpeed's MXFP8 ``GatedMLP``), with the arithmetic of the regular
decode GEMM ``gluon_mm_mxfp8_decode_gfx950`` up to the sums' order: each
128-value K step is one scaled E4M3 MFMA (the group exponents applied by
the MFMA). The steps add on K-split warp-group chains, which then add in
order: the sums match the regular GEMM's within its rounding, not bit for
bit.

* shu, ``5 x (2 inter / 32)`` tasks: 32 of the ``[gate | up]`` columns
  over one of the regular GEMM's 5 K splits (1024 values) for every row; a
  wave owns 16 columns. Publishes the split's FP32 partials (``shp``).
* sha, ``inter / 32`` tasks: the splits' partials added in split order and
  rounded to BF16 (the GEMM's output), then ``silu_and_mul`` with the
  SwiGLU limit, rounded to BF16, and quantized to group-32 E4M3 as
  ``silu_and_mul_quantize_fp8_group32`` does. Stores the codes and
  exponents as words under one flag a task (``hsw``).
* shd, ``H / 64`` tasks: the down projection of 64 output columns for every
  row, the K groups in order, rounded to BF16. Stores this rank's partial
  as BF16 words to every rank's ``spart`` and raises the task's flag there
  (``sflag``, a flag a rank's task); the experts' red adds it to the routed
  partial (``experts.py``).
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import aggregate, gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, mx, schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (
    dims,
    moe_input,
    seam,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage, placement

cdna4 = gl.amd.cdna4

SPLITS = gl.constexpr(5)  # the regular GEMM's K splits of the up projection
UP_COLUMNS = gl.constexpr(32)  # gate / up columns of a shu task
ACT_COLUMNS = gl.constexpr(32)  # intermediate columns of a sha task
DOWN_COLUMNS = gl.constexpr(64)  # output columns of a shd task past 8 rows
LIMIT = gl.constexpr(dims.SWIGLU_LIMIT)


def shd_columns(rows: int) -> int:
    """Output columns of a shd task: 128 up to 8 rows (a task a CTA past the
    up tasks, which then start down with the rest), else ``DOWN_COLUMNS``."""
    return 128 if rows <= 8 else int(DOWN_COLUMNS)


@gluon.constexpr_function
def shd_n(rows):
    """:func:`shd_columns` at compile time (the JIT scanner refuses a call
    to a plain helper)."""
    return 128 if int(rows) <= 8 else int(DOWN_COLUMNS)


def shu_splits(rows: int) -> int:
    """K splits of shu: 2 (72 tasks: the CTAs without one start their up
    tasks at the routes)."""
    return 2


@gluon.constexpr_function
def shu_n(rows):
    """:func:`shu_splits` at compile time (the JIT scanner refuses a call to
    a plain helper)."""
    return 2


def up_tasks(inter: int, rows: int) -> int:
    return shu_splits(rows) * (2 * inter // int(UP_COLUMNS))


def hsw_words(inter: int) -> int:
    """Words of a row's ``hsw``: the E4M3 codes, then a word a 32-group."""
    return inter // 4 + inter // 32


def regions(hidden: int, inter: int) -> tuple[tuple[str, int], ...]:
    return (
        ("shp", int(SPLITS) * 2 * inter),  # FP32 [split][gate | up column]
        ("hsw", -(-hsw_words(inter) // 2)),  # words
        ("hflag_s", inter // int(ACT_COLUMNS)),  # row 0: a flag a sha task
        # [source rank][H / 2 words]: the ranks' shared expert outputs (words)
        ("spart", int(seam.MAX_WORLD) * hidden // 2),
        # [H / 2 words]: this rank's shared expert output (seam.shared_local)
        ("sloc", hidden // 2),
        # row 0: [rank][shd task]
        ("sflag", int(seam.MAX_WORLD) * (hidden // int(DOWN_COLUMNS))),
    )


PEERS = ("spart", "sflag")
FLAGS = ("sflag",)


def stages(
    bases: dict[str, int], rows: int, hidden: int, inter: int
) -> tuple[Stage, ...]:
    shu, sha, shd = placement(bases, ("shu", "sha", "shd"))
    return (
        Stage(
            "shu", up_tasks(inter, rows), shu, reads=("xw", "xflag"), writes=("shp",)
        ),
        Stage(
            "sha",
            inter // int(ACT_COLUMNS),
            sha,
            reads=("shp",),
            writes=("hsw", "hflag_s"),
        ),
        Stage(
            "shd",
            hidden // shd_columns(rows),
            shd,
            reads=("hsw", "hflag_s"),
            writes=("sloc",) if seam.shared_local(rows) else ("spart", "sflag"),
        ),
    )


@aggregate
class SharedOps:
    w13: gl.tensor  # E4M3 [2 inter, H]: gate rows, then up rows
    w13_scale: gl.tensor  # UE8M0 [2 inter, H / 32]
    w2: gl.tensor  # E4M3 [H, inter]
    w2_scale: gl.tensor  # UE8M0 [H, inter / 32]


@gluon.constexpr_function
def _mfma_layout(num_warps):
    return gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[1, num_warps],
    )


@gluon.jit
def pair_words(values):
    """FP32 ``values [M, N]`` rounded to BF16, as pair words ``[M, N / 2]``
    (element 0 low)."""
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
def stage_steps(
    codes,
    code_off,
    scales,
    scale_off,
    live,
    SCALE_STRIDE: gl.constexpr,
    GROUPS: gl.constexpr,
    CACHE: gl.constexpr,
):
    """Copy 16 rows' E4M3 groups into LDS past the caches.

    Copy 16 rows' ``GROUPS`` E4M3 groups into LDS, past the caches, in
    one round trip, as K steps of 128 bytes (4 groups): row ``m``'s codes
    from byte ``code_off[m]`` of ``codes``, its exponents ``SCALE_STRIDE``
    bytes apart from byte ``scale_off[m]`` of ``scales`` (rows not ``live``
    and groups past ``GROUPS`` read as zero codes and exponents). Returns
    the ``[SP, 16, 128]`` codes and ``[SP, 16, 4]`` exponents
    (:func:`step_buffers`).
    """
    SP: gl.constexpr = _step_rows(GROUPS)
    NW: gl.constexpr = gl.num_warps()
    codes = codes.to(gl.pointer_type(gl.uint8), bitcast=True)
    scales = scales.to(gl.pointer_type(gl.uint8), bitcast=True)
    l3: gl.constexpr = gl.BlockedLayout([1, 1, 16], [2, 4, 8], [1, NW, 1], [2, 1, 0])
    m3 = gl.arange(0, 16, gl.SliceLayout(1, gl.SliceLayout(2, l3)))[:, None, None]
    t3 = gl.arange(0, SP, gl.SliceLayout(0, gl.SliceLayout(2, l3)))[None, :, None]
    k3 = gl.arange(0, 128, gl.SliceLayout(0, gl.SliceLayout(1, l3)))[None, None, :]
    c3 = gl.convert_layout(code_off, gl.SliceLayout(1, gl.SliceLayout(2, l3)))
    v3 = gl.convert_layout(live, gl.SliceLayout(1, gl.SliceLayout(2, l3)))
    a = cdna4.buffer_load(
        codes,
        c3[:, None, None] + t3 * 128 + k3,
        mask=v3[:, None, None] & (t3 * 128 + k3 < GROUPS * 32) & (m3 >= 0),
        cache=CACHE,
    )
    ls: gl.constexpr = gl.BlockedLayout([1, 1, 4], [16, 4, 1], [1, NW, 1], [2, 1, 0])
    ts = gl.arange(0, SP, gl.SliceLayout(0, gl.SliceLayout(2, ls)))[None, :, None]
    js = gl.arange(0, 4, gl.SliceLayout(0, gl.SliceLayout(1, ls)))[None, None, :]
    cs = gl.convert_layout(scale_off, gl.SliceLayout(1, gl.SliceLayout(2, ls)))
    vs = gl.convert_layout(live, gl.SliceLayout(1, gl.SliceLayout(2, ls)))
    g = ts * 4 + js
    s = cdna4.buffer_load(
        scales,
        cs[:, None, None] + g * SCALE_STRIDE,
        mask=vs[:, None, None] & (g < GROUPS),
        cache=CACHE,
    )
    a_smem, s_smem = step_buffers(SP)
    a_smem.store(gl.permute(a, [1, 0, 2]))
    s_smem.store(gl.permute(s, [1, 0, 2]))
    gl.barrier()
    return a_smem, s_smem


@gluon.jit
def issue_tile(
    mb,
    ptr,
    t,
    col_byte,
    scale_byte,
    SCALE_STRIDE: gl.constexpr,
    GROUPS: gl.constexpr,
    CACHE: gl.constexpr,
):
    """:func:`issue_steps` of 16-row tile ``t`` of the launch: row ``m``'s
    codes from byte ``8 row_offset(16 t + m) + col_byte`` of ``ptr``, its
    exponents from ``8 row_offset(16 t + m) + scale_byte``, for
    :func:`store_steps`. The rows' offsets are made in the loads' layouts
    (no conversion)."""
    R: gl.constexpr = schedule.rows(mb.plan)
    SP: gl.constexpr = _step_rows(GROUPS)
    NW: gl.constexpr = gl.num_warps()
    ptr = ptr.to(gl.pointer_type(gl.uint8), bitcast=True)
    l3: gl.constexpr = gl.BlockedLayout([1, 1, 16], [2, 4, 8], [1, NW, 1], [2, 1, 0])
    r3 = t * 16 + gl.arange(0, 16, gl.SliceLayout(1, gl.SliceLayout(2, l3)))
    m3 = r3[:, None, None]
    t3 = gl.arange(0, SP, gl.SliceLayout(0, gl.SliceLayout(2, l3)))[None, :, None]
    k3 = gl.arange(0, 128, gl.SliceLayout(0, gl.SliceLayout(1, l3)))[None, None, :]
    c3 = 8 * mb.row_offset(r3) + col_byte
    a = cdna4.buffer_load(
        ptr,
        c3[:, None, None] + t3 * 128 + k3,
        mask=(m3 < R) & (t3 * 128 + k3 < GROUPS * 32),
        cache=CACHE,
    )
    ls: gl.constexpr = gl.BlockedLayout([1, 1, 4], [16, 4, 1], [1, NW, 1], [2, 1, 0])
    rs = t * 16 + gl.arange(0, 16, gl.SliceLayout(1, gl.SliceLayout(2, ls)))
    ts = gl.arange(0, SP, gl.SliceLayout(0, gl.SliceLayout(2, ls)))[None, :, None]
    js = gl.arange(0, 4, gl.SliceLayout(0, gl.SliceLayout(1, ls)))[None, None, :]
    cs = 8 * mb.row_offset(rs) + scale_byte
    g = ts * 4 + js
    s = cdna4.buffer_load(
        ptr,
        cs[:, None, None] + g * SCALE_STRIDE,
        mask=(rs < R)[:, None, None] & (g < GROUPS),
        cache=CACHE,
    )
    return a, s


@gluon.jit
def stage_tile(
    mb,
    ptr,
    t,
    col_byte,
    scale_byte,
    SCALE_STRIDE: gl.constexpr,
    GROUPS: gl.constexpr,
    CACHE: gl.constexpr,
):
    """:func:`_stage_groups` of 16-row tile ``t`` of the launch
    (:func:`issue_tile`, :func:`store_steps`)."""
    return store_steps(
        issue_tile(mb, ptr, t, col_byte, scale_byte, SCALE_STRIDE, GROUPS, CACHE),
        GROUPS,
    )


@gluon.jit
def poll_steps(
    mb,
    region: gl.constexpr,
    CODE_WORDS: gl.constexpr,
    GROUPS: gl.constexpr,
    PACKED: gl.constexpr,
    BASE: gl.constexpr = 0,
):
    """Up to 8 rows' E4M3 groups from tagged pairs into the LDS of
    :func:`step_buffers`, from pair ``BASE`` of each row.

    A row's pairs of ``region``: its ``CODE_WORDS`` code words (4 codes a
    word), then its group exponents (4 a word when ``PACKED``, else one a
    word), in one poll. Steps past ``GROUPS`` hold zero codes and exponent
    127; the MFMA rows past 8 hold no rows (their outputs are not stored).
    Returns the codes and exponents (:func:`step_buffers`).
    """
    R: gl.constexpr = schedule.rows(mb.plan)
    gl.static_assert(R <= 8, "poll_steps takes up to 8 rows")
    SP: gl.constexpr = _step_rows(GROUPS)
    NS: gl.constexpr = (GROUPS + 3) // 4
    TS: gl.constexpr = _tail_steps(NS, SP)
    HS: gl.constexpr = SP // 2 if TS else SP
    NW: gl.constexpr = gl.num_warps()
    a_smem, s_smem = step_buffers(SP)
    wl: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[32, 4]], [SP, 16, 32], [2, 1, 0]
    )
    a_words = a_smem.reinterpret(gl.int32, [SP, 16, 32], wl).slice(0, 8, 1)
    # A pair a lane, 64 consecutive pairs a load (coalesced).
    cl: gl.constexpr = gl.BlockedLayout([1, 1, 1], [1, 2, 32], [NW, 1, 1], [2, 1, 0])
    if TS:
        a_words.slice(HS, HS, 0).store(gl.zeros([HS, 8, 32], gl.int32, cl))
        gl.barrier()
    cm = gl.arange(0, 8, gl.SliceLayout(1, gl.SliceLayout(2, cl)))[:, None, None]
    ct = gl.arange(0, HS, gl.SliceLayout(0, gl.SliceLayout(2, cl)))[None, :, None]
    cw = gl.arange(0, 32, gl.SliceLayout(0, gl.SliceLayout(1, cl)))[None, None, :]
    cat = mb.row_offset(cm) + BASE + gl.minimum(ct, NS - 1) * 32 + cw
    # Exponents [8, SP, J]: a word a step (PACKED), else one a group.
    J: gl.constexpr = 1 if PACKED else 4
    el: gl.constexpr = gl.BlockedLayout([1, 1, 1], [1, 16, 4], [NW, 1, 1], [2, 1, 0])
    em = gl.arange(0, 8, gl.SliceLayout(1, gl.SliceLayout(2, el)))[:, None, None]
    et = gl.arange(0, SP, gl.SliceLayout(0, gl.SliceLayout(2, el)))[None, :, None]
    ej = gl.arange(0, J, gl.SliceLayout(0, gl.SliceLayout(1, el)))[None, None, :]
    if PACKED:
        eat = mb.row_offset(em) + BASE + CODE_WORDS + gl.minimum(et, NS - 1) + ej
    else:
        eat = (
            mb.row_offset(em) + BASE + CODE_WORDS + gl.minimum(et * 4 + ej, GROUPS - 1)
        )
    hl = gl.arange(0, 64 * NW, mailbox.lane_layout(NW))
    spin = (hl // 64 < R).to(gl.int32)
    if TS:
        tt = gl.arange(0, TS, gl.SliceLayout(0, gl.SliceLayout(2, cl)))[None, :, None]
        tat = mb.row_offset(cm) + BASE + gl.minimum(HS + tt, NS - 1) * 32 + cw
        codes, exps, tail = mb.poll_many_waves(
            (region, region, region), (cat, eat, tat), spin
        )
        tail = gl.where((cm < R) & (HS + tt < NS), tail, 0)
        a_words.slice(HS, TS, 0).store(gl.permute(tail, [1, 0, 2]))
    else:
        codes, exps = mb.poll_many_waves((region, region), (cat, eat), spin)
    codes = gl.where((cm < R) & (ct < NS), codes, 0)
    a_words.slice(0, HS, 0).store(gl.permute(codes, [1, 0, 2]))
    if PACKED:
        exps = gl.where((em < R) & (et < NS), exps, 0x7F7F7F7F)
        flat3: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
        s_words = s_smem.reinterpret(gl.int32, [SP, 16, 1], flat3)
        s_words.slice(0, 8, 1).store(gl.permute(exps, [1, 0, 2]))
    else:
        exps = gl.where((em < R) & (et * 4 + ej < GROUPS), exps & 0xFF, 127)
        s_smem.slice(0, 8, 1).store(gl.permute(exps.to(gl.uint8), [1, 0, 2]))
    gl.barrier()
    return a_smem, s_smem


@gluon.jit
def step_buffers(SP: gl.constexpr):
    """LDS for ``SP`` K steps of 16 rows: ``[SP, 16, 128]`` E4M3 codes and
    ``[SP, 16, 4]`` exponents. A K step's rows are 16 bytes apart past 128
    (a bank-cycle multiple would put the 16 rows an MFMA reads on the same
    banks)."""
    al: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[128, 16]], [SP, 16, 128], [2, 1, 0]
    )
    flat3: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
    a_smem = gl.allocate_shared_memory(gl.uint8, [SP, 16, 128], al)
    s_smem = gl.allocate_shared_memory(gl.uint8, [SP, 16, 4], flat3)
    return a_smem, s_smem


@gluon.jit
def issue_steps(
    codes,
    code_off,
    scales,
    scale_off,
    live,
    SCALE_STRIDE: gl.constexpr,
    GROUPS: gl.constexpr,
    CACHE: gl.constexpr,
):
    """:func:`stage_steps`' loads into registers (nothing waits), for
    :func:`store_steps`: a task issues every row tile's loads at once. The
    exponents of rows not ``live`` and of groups past ``GROUPS`` read as 0
    (their codes are zero; no select waits on a load)."""
    SP: gl.constexpr = _step_rows(GROUPS)
    NW: gl.constexpr = gl.num_warps()
    codes = codes.to(gl.pointer_type(gl.uint8), bitcast=True)
    scales = scales.to(gl.pointer_type(gl.uint8), bitcast=True)
    l3: gl.constexpr = gl.BlockedLayout([1, 1, 16], [2, 4, 8], [1, NW, 1], [2, 1, 0])
    m3 = gl.arange(0, 16, gl.SliceLayout(1, gl.SliceLayout(2, l3)))[:, None, None]
    t3 = gl.arange(0, SP, gl.SliceLayout(0, gl.SliceLayout(2, l3)))[None, :, None]
    k3 = gl.arange(0, 128, gl.SliceLayout(0, gl.SliceLayout(1, l3)))[None, None, :]
    c3 = gl.convert_layout(code_off, gl.SliceLayout(1, gl.SliceLayout(2, l3)))
    v3 = gl.convert_layout(live, gl.SliceLayout(1, gl.SliceLayout(2, l3)))
    a = cdna4.buffer_load(
        codes,
        c3[:, None, None] + t3 * 128 + k3,
        mask=v3[:, None, None] & (t3 * 128 + k3 < GROUPS * 32) & (m3 >= 0),
        cache=CACHE,
    )
    ls: gl.constexpr = gl.BlockedLayout([1, 1, 4], [16, 4, 1], [1, NW, 1], [2, 1, 0])
    ts = gl.arange(0, SP, gl.SliceLayout(0, gl.SliceLayout(2, ls)))[None, :, None]
    js = gl.arange(0, 4, gl.SliceLayout(0, gl.SliceLayout(1, ls)))[None, None, :]
    cs = gl.convert_layout(scale_off, gl.SliceLayout(1, gl.SliceLayout(2, ls)))
    vs = gl.convert_layout(live, gl.SliceLayout(1, gl.SliceLayout(2, ls)))
    g = ts * 4 + js
    s = cdna4.buffer_load(
        scales,
        cs[:, None, None] + g * SCALE_STRIDE,
        mask=vs[:, None, None] & (g < GROUPS),
        cache=CACHE,
    )
    return a, s


@gluon.jit
def store_steps(loaded, GROUPS: gl.constexpr):
    """:func:`issue_steps`' rows into LDS (:func:`step_buffers`), as
    :func:`stage_steps` returns them."""
    a, s = loaded
    a_smem, s_smem = step_buffers(_step_rows(GROUPS))
    a_smem.store(gl.permute(a, [1, 0, 2]))
    s_smem.store(gl.permute(s, [1, 0, 2]))
    gl.barrier()
    return a_smem, s_smem


@gluon.jit
def _stage_groups(
    ptr,
    row_byte,
    col_byte,
    scale_byte,
    live,
    SCALE_STRIDE: gl.constexpr,
    GROUPS: gl.constexpr,
    CACHE: gl.constexpr,
):
    """Copy 16 rows' E4M3 groups of one buffer into LDS.

    :func:`stage_steps` of one buffer: row ``m``'s codes from byte
    ``row_byte[m] + col_byte``, its exponents from ``scale_byte[m]``
    (``CACHE`` the loads' policy).
    """
    return stage_steps(
        ptr, row_byte + col_byte, ptr, scale_byte, live, SCALE_STRIDE, GROUPS, CACHE
    )


@gluon.constexpr_function
def _step_rows(groups):
    """LDS K steps of a row: a power of two, a multiple of every split."""
    return max(triton.next_power_of_2((int(groups) + 3) // 4), 4)


@gluon.constexpr_function
def _tail_steps(steps, padded):
    half = int(padded) // 2
    if not half < int(steps) < int(padded):
        return 0
    return triton.next_power_of_2(int(steps) - half)


@gluon.constexpr_function
def _split(num_warps, n):
    """Return the K-split warp groups of an ``n``-column task.

    K-split warp groups of an ``n``-column task: every wave owns 16
    columns of one split (no weight load is replicated).
    """
    return int(num_warps) * 16 // int(n)


@gluon.jit
def _issue_groups(
    w,
    w_col,
    ws,
    ws_col,
    N: gl.constexpr,
    GROUPS: gl.constexpr,
    live=True,
    live_n=None,
):
    """Issue every weight load of a projection task; nothing waits here.
    Call it before the task's polls. Column ``n``'s codes are ``32 GROUPS``
    bytes from byte ``w_col[n]`` (a multiple of 16), its exponents
    ``GROUPS`` bytes from ``ws_col[n]`` (any layouts; none past ``live``
    false; ``live_n``, in ``w_col``'s layout, also none for its false
    columns). Returns one ``[S,
    128, N]`` code tile and its ``[S, N, 4]`` exponents a chain step ``i``:
    warp group ``s`` loads K step ``S i + s`` (4 groups); groups past
    ``GROUPS`` read as zero."""
    NW: gl.constexpr = gl.num_warps()
    S: gl.constexpr = _split(NW, N)
    NWV: gl.constexpr = NW // S
    STEPS: gl.constexpr = (GROUPS + 3) // 4
    bl: gl.constexpr = mx.b_layout(S, NWV)
    bsl: gl.constexpr = mx.scale_layout(S, NWV, 1)
    s = gl.arange(0, S, gl.SliceLayout(1, gl.SliceLayout(2, bl)))[:, None, None]
    k = gl.arange(0, 128, gl.SliceLayout(0, gl.SliceLayout(2, bl)))[None, :, None]
    n = gl.convert_layout(w_col, gl.SliceLayout(0, gl.SliceLayout(1, bl)))[
        None, None, :
    ]
    ss = gl.arange(0, S, gl.SliceLayout(1, gl.SliceLayout(2, bsl)))[:, None, None]
    sj = gl.arange(0, 4, gl.SliceLayout(0, gl.SliceLayout(1, bsl)))[None, None, :]
    sn = gl.convert_layout(ws_col, gl.SliceLayout(0, gl.SliceLayout(2, bsl)))[
        None, :, None
    ]
    w = w.to(gl.pointer_type(gl.uint8), bitcast=True)
    ws = ws.to(gl.pointer_type(gl.uint8), bitcast=True)
    code_live = live
    scale_live = live
    if live_n is not None:
        code_live = (
            gl.convert_layout(live_n, gl.SliceLayout(0, gl.SliceLayout(1, bl)))[
                None, None, :
            ]
            & live
        )
        scale_live = (
            gl.convert_layout(live_n, gl.SliceLayout(0, gl.SliceLayout(2, bsl)))[
                None, :, None
            ]
            & live
        )
    codes = ()
    scales = ()
    for i in gl.static_range((STEPS + S - 1) // S):
        kb = (i * S + s) * 128 + k
        codes += (cdna4.buffer_load(w, n + kb, mask=(kb < GROUPS * 32) & code_live),)
        g = (i * S + ss) * 4 + sj
        scales += (cdna4.buffer_load(ws, sn + g, mask=(g < GROUPS) & scale_live),)
    return codes, scales


@gluon.jit
def _group_chain(a_smem, s_smem, wts, acc):
    """Add K steps of scaled E4M3 MFMAs to ``acc``.

    ``acc`` plus the K steps of ``wts`` (:func:`_issue_groups`) times the
    rows in LDS (:func:`stage_steps`): one scaled E4M3 MFMA a step (the
    group exponents applied by the MFMA), summed on its warp group's chain;
    the chains add in order at the end through LDS.
    """
    codes, scales = wts
    S: gl.constexpr = codes[0].shape[0]
    N: gl.constexpr = codes[0].shape[2]
    NWV: gl.constexpr = gl.num_warps() // S
    m3: gl.constexpr = mx.mfma_layout(S, NWV)
    al: gl.constexpr = mx.a_layout(S, NWV)
    sal: gl.constexpr = mx.scale_layout(S, NWV, 0)
    a3 = a_smem
    s3 = s_smem
    chains = gl.zeros([S, 16, N], gl.float32, m3)
    for i in gl.static_range(len(codes)):
        a = a3.slice(i * S, S, 0).load(al)
        a_s = s3.slice(i * S, S, 0).load(sal)
        chains = cdna4.mfma_scaled(
            a.to(gl.float8e4nv, bitcast=True),
            a_s,
            "e4m3",
            codes[i].to(gl.float8e4nv, bitcast=True),
            scales[i],
            "e4m3",
            chains,
        )
    return acc + _sum_splits(chains, acc.type.layout)


@gluon.jit
def load_steps(
    codes,
    code_byte,
    scales,
    scale_byte,
    live,
    SCALE_STRIDE: gl.constexpr,
    GROUPS: gl.constexpr,
    N: gl.constexpr,
    CACHE: gl.constexpr,
):
    """Load 16 rows' E4M3 groups straight into the MFMA operand layout.

    :func:`stage_steps` without LDS: row ``m``'s codes from byte
    ``code_byte[m]`` of ``codes``, its exponents ``SCALE_STRIDE`` bytes
    apart from byte ``scale_byte[m]`` of ``scales``, each wave loading the
    K steps of its split (no barrier). Returns one ``[S, 16, 128]`` code
    tile and its ``[S, 16, 4]`` exponents a chain step of an ``N``-column
    task's weights (:func:`_issue_groups`), for :func:`_group_chain_regs`.
    An ``N`` below 16 times the waves has more than one N wave, each
    loading the rows again: use it for 16-column tasks.
    """
    NW: gl.constexpr = gl.num_warps()
    S: gl.constexpr = _split(NW, N)
    NWV: gl.constexpr = NW // S
    STEPS: gl.constexpr = (GROUPS + 3) // 4
    al: gl.constexpr = mx.a_layout(S, NWV)
    sal: gl.constexpr = mx.scale_layout(S, NWV, 0)
    codes = codes.to(gl.pointer_type(gl.uint8), bitcast=True)
    scales = scales.to(gl.pointer_type(gl.uint8), bitcast=True)
    s3 = gl.arange(0, S, gl.SliceLayout(1, gl.SliceLayout(2, al)))[:, None, None]
    k3 = gl.arange(0, 128, gl.SliceLayout(0, gl.SliceLayout(1, al)))[None, None, :]
    rb = gl.convert_layout(code_byte, gl.SliceLayout(0, gl.SliceLayout(2, al)))
    lv = gl.convert_layout(live, gl.SliceLayout(0, gl.SliceLayout(2, al)))
    ss = gl.arange(0, S, gl.SliceLayout(1, gl.SliceLayout(2, sal)))[:, None, None]
    sj = gl.arange(0, 4, gl.SliceLayout(0, gl.SliceLayout(1, sal)))[None, None, :]
    sb = gl.convert_layout(scale_byte, gl.SliceLayout(0, gl.SliceLayout(2, sal)))
    slv = gl.convert_layout(live, gl.SliceLayout(0, gl.SliceLayout(2, sal)))
    a_tiles = ()
    s_tiles = ()
    for i in gl.static_range((STEPS + S - 1) // S):
        kb = (i * S + s3) * 128 + k3
        a_tiles += (
            cdna4.buffer_load(
                codes,
                rb[None, :, None] + kb,
                mask=lv[None, :, None] & (kb < GROUPS * 32),
                cache=CACHE,
            ),
        )
        g = (i * S + ss) * 4 + sj
        s_tiles += (
            cdna4.buffer_load(
                scales,
                sb[None, :, None] + g * SCALE_STRIDE,
                mask=slv[None, :, None] & (g < GROUPS),
                cache=CACHE,
            ),
        )
    return a_tiles, s_tiles


@gluon.jit
def _group_chain_regs(rows, wts, acc):
    """:func:`_group_chain` of rows in registers (:func:`load_steps`)."""
    a_tiles, s_tiles = rows
    codes, scales = wts
    S: gl.constexpr = codes[0].shape[0]
    N: gl.constexpr = codes[0].shape[2]
    NWV: gl.constexpr = gl.num_warps() // S
    m3: gl.constexpr = mx.mfma_layout(S, NWV)
    chains = gl.zeros([S, 16, N], gl.float32, m3)
    for i in gl.static_range(len(codes)):
        chains = cdna4.mfma_scaled(
            a_tiles[i].to(gl.float8e4nv, bitcast=True),
            s_tiles[i],
            "e4m3",
            codes[i].to(gl.float8e4nv, bitcast=True),
            scales[i],
            "e4m3",
            chains,
        )
    return acc + _sum_splits(chains, acc.type.layout)


@gluon.jit
def _chain_pairs(a_smem, s_smem, wts):
    """:func:`_group_chain` from zero, rounded to BF16, as its ``(even,
    odd)`` columns ``[16, N / 2]`` (``front._pairs``' layout): the K-split
    chains go through LDS once and come back a column pair a lane with
    every split, added in :func:`_sum_splits`' order."""
    codes, scales = wts
    S: gl.constexpr = codes[0].shape[0]
    N: gl.constexpr = codes[0].shape[2]
    NW: gl.constexpr = gl.num_warps()
    NWV: gl.constexpr = NW // S
    m3: gl.constexpr = mx.mfma_layout(S, NWV)
    al: gl.constexpr = mx.a_layout(S, NWV)
    sal: gl.constexpr = mx.scale_layout(S, NWV, 0)
    chains = gl.zeros([S, 16, N], gl.float32, m3)
    for i in gl.static_range(len(codes)):
        a = a_smem.slice(i * S, S, 0).load(al)
        a_s = s_smem.slice(i * S, S, 0).load(sal)
        chains = cdna4.mfma_scaled(
            a.to(gl.float8e4nv, bitcast=True),
            a_s,
            "e4m3",
            codes[i].to(gl.float8e4nv, bitcast=True),
            scales[i],
            "e4m3",
            chains,
        )
    flat3: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
    p_smem = gl.allocate_shared_memory(gl.float32, [S, 16, N], flat3)
    p_smem.store(chains)
    gl.barrier()
    pl: gl.constexpr = gl.BlockedLayout(
        [1, 1, 2, S], [16, 4, 1, 1], [NW, 1, 1, 1], [3, 2, 1, 0]
    )
    p = p_smem.reshape([S, 16, N // 2, 2]).permute([1, 2, 3, 0]).load(pl)
    if S == 1:
        total = gl.reshape(p, [16, N // 2, 2])
    elif S == 2:
        s0, s1 = gl.split(p)
        total = s0 + s1
    elif S == 4:
        even, odd = gl.split(gl.reshape(p, [16, N // 2, 2, 2, 2]))
        s0, s2 = gl.split(even)
        s1, s3 = gl.split(odd)
        total = ((s0 + s1) + s2) + s3
    else:
        gl.static_assert(S == 8, "1, 2, 4 or 8 K splits")
        x0, x1 = gl.split(gl.reshape(p, [16, N // 2, 2, 2, 2, 2]))
        x00, x01 = gl.split(x0)
        x10, x11 = gl.split(x1)
        s0, s4 = gl.split(x00)
        s2, s6 = gl.split(x01)
        s1, s5 = gl.split(x10)
        s3, s7 = gl.split(x11)
        total = ((((((s0 + s1) + s2) + s3) + s4) + s5) + s6) + s7
    even, odd = gl.split(total.to(gl.bfloat16).to(gl.float32))
    # The same placement as front._pair_layout (no data movement).
    ol: gl.constexpr = gl.SliceLayout(
        2, gl.BlockedLayout([1, 1, 2], [16, 4, 1], [NW, 1, 1], [2, 1, 0])
    )
    return gl.convert_layout(even, ol), gl.convert_layout(odd, ol)


@gluon.jit
def _chain_one_split(a_smem, s_smem, wts):
    """:func:`_group_chain` from zero of a task without a K split (``wts``
    from :func:`_issue_groups` with ``S`` 1), every step's operands read from
    LDS before the first MFMA: ``[16, N]`` FP32 in the MFMA's layout, a
    lane 4 consecutive columns of a row (no LDS pass)."""
    codes, scales = wts
    gl.static_assert(codes[0].shape[0] == 1, "a task without a K split")
    N: gl.constexpr = codes[0].shape[2]
    NW: gl.constexpr = gl.num_warps()
    m3: gl.constexpr = mx.mfma_layout(1, NW)
    al: gl.constexpr = mx.a_layout(1, NW)
    sal: gl.constexpr = mx.scale_layout(1, NW, 0)
    a_steps = ()
    s_steps = ()
    for i in gl.static_range(len(codes)):
        a_steps += (a_smem.slice(i, 1, 0).load(al),)
        s_steps += (s_smem.slice(i, 1, 0).load(sal),)
    chain = gl.zeros([1, 16, N], gl.float32, m3)
    for i in gl.static_range(len(codes)):
        chain = cdna4.mfma_scaled(
            a_steps[i].to(gl.float8e4nv, bitcast=True),
            s_steps[i],
            "e4m3",
            codes[i].to(gl.float8e4nv, bitcast=True),
            scales[i],
            "e4m3",
            chain,
        )
    return gl.reshape(chain, [16, N])


@gluon.jit
def pair_sums(wts, T: gl.constexpr):
    """LDS for :func:`chain_pairs_tiles`' K-split chains of ``T`` tiles
    (allocate it before the tiles' rows: it then shares no LDS with them,
    and no barrier orders its stores after their reads)."""
    codes, scales = wts
    S: gl.constexpr = codes[0].shape[0]
    N: gl.constexpr = codes[0].shape[2]
    flat3: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
    bufs = ()
    for t in gl.static_range(T):
        bufs += (gl.allocate_shared_memory(gl.float32, [S, 16, N], flat3),)
    return bufs


@gluon.jit
def store_tiles(loads, GROUPS: gl.constexpr, T: gl.constexpr):
    """:func:`store_steps` of ``T`` tiles' loads (:func:`issue_tile`), each
    into its own LDS, under one barrier."""
    SP: gl.constexpr = _step_rows(GROUPS)
    a_bufs = ()
    s_bufs = ()
    for t in gl.static_range(T):
        a, s = loads[t]
        a_smem, s_smem = step_buffers(SP)
        a_smem.store(gl.permute(a, [1, 0, 2]))
        s_smem.store(gl.permute(s, [1, 0, 2]))
        a_bufs += (a_smem,)
        s_bufs += (s_smem,)
    gl.barrier()
    return a_bufs, s_bufs


@gluon.jit
def chain_pairs_tiles(a_bufs, s_bufs, wts, p_bufs, T: gl.constexpr):
    """:func:`_chain_pairs` of ``T`` tiles (:func:`store_tiles`): every
    tile's chains, then their K splits through ``p_bufs``
    (:func:`pair_sums`) under one barrier. Returns each tile's ``(even,
    odd)``."""
    codes, scales = wts
    S: gl.constexpr = codes[0].shape[0]
    N: gl.constexpr = codes[0].shape[2]
    NW: gl.constexpr = gl.num_warps()
    NWV: gl.constexpr = NW // S
    m3: gl.constexpr = mx.mfma_layout(S, NWV)
    al: gl.constexpr = mx.a_layout(S, NWV)
    sal: gl.constexpr = mx.scale_layout(S, NWV, 0)
    for t in gl.static_range(T):
        chains = gl.zeros([S, 16, N], gl.float32, m3)
        for i in gl.static_range(len(codes)):
            a = a_bufs[t].slice(i * S, S, 0).load(al)
            a_s = s_bufs[t].slice(i * S, S, 0).load(sal)
            chains = cdna4.mfma_scaled(
                a.to(gl.float8e4nv, bitcast=True),
                a_s,
                "e4m3",
                codes[i].to(gl.float8e4nv, bitcast=True),
                scales[i],
                "e4m3",
                chains,
            )
        p_bufs[t].store(chains)
    gl.barrier()
    pl: gl.constexpr = gl.BlockedLayout(
        [1, 1, 2, S], [16, 4, 1, 1], [NW, 1, 1, 1], [3, 2, 1, 0]
    )
    ol: gl.constexpr = gl.SliceLayout(
        2, gl.BlockedLayout([1, 1, 2], [16, 4, 1], [NW, 1, 1], [2, 1, 0])
    )
    outs = ()
    for t in gl.static_range(T):
        p = p_bufs[t].reshape([S, 16, N // 2, 2]).permute([1, 2, 3, 0]).load(pl)
        if S == 1:
            total = gl.reshape(p, [16, N // 2, 2])
        elif S == 2:
            s0, s1 = gl.split(p)
            total = s0 + s1
        else:
            gl.static_assert(S == 4, "1, 2 or 4 K splits")
            even, odd = gl.split(gl.reshape(p, [16, N // 2, 2, 2, 2]))
            s0, s2 = gl.split(even)
            s1, s3 = gl.split(odd)
            total = ((s0 + s1) + s2) + s3
        even, odd = gl.split(total.to(gl.bfloat16).to(gl.float32))
        outs += ((gl.convert_layout(even, ol), gl.convert_layout(odd, ol)),)
    return outs


@gluon.jit
def _chain_pair_words(a_smem, s_smem, wts, wl: gl.constexpr):
    """:func:`_group_chain` from zero, its sum as :func:`pair_words` in
    ``wl`` (a word a lane, ``[16, N / 2]``): the K-split chains go through
    LDS once and come back a column pair a lane with both splits (1 or 2),
    added in order and rounded there (no other layout conversion)."""
    codes, scales = wts
    S: gl.constexpr = codes[0].shape[0]
    N: gl.constexpr = codes[0].shape[2]
    NW: gl.constexpr = gl.num_warps()
    NWV: gl.constexpr = NW // S
    gl.static_assert(S <= 2, "1 or 2 K splits")
    m3: gl.constexpr = mx.mfma_layout(S, NWV)
    al: gl.constexpr = mx.a_layout(S, NWV)
    sal: gl.constexpr = mx.scale_layout(S, NWV, 0)
    # Every step's operands from LDS first, then the MFMAs (no wait a step).
    a_steps = ()
    s_steps = ()
    for i in gl.static_range(len(codes)):
        a_steps += (a_smem.slice(i * S, S, 0).load(al),)
        s_steps += (s_smem.slice(i * S, S, 0).load(sal),)
    chains = gl.zeros([S, 16, N], gl.float32, m3)
    for i in gl.static_range(len(codes)):
        chains = cdna4.mfma_scaled(
            a_steps[i].to(gl.float8e4nv, bitcast=True),
            s_steps[i],
            "e4m3",
            codes[i].to(gl.float8e4nv, bitcast=True),
            scales[i],
            "e4m3",
            chains,
        )
    flat3: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
    p_smem = gl.allocate_shared_memory(gl.float32, [S, 16, N], flat3)
    p_smem.store(chains)
    gl.barrier()
    pl: gl.constexpr = gl.BlockedLayout(
        [1, 1, 2, S], [2, 32, 1, 1], [NW, 1, 1, 1], [3, 2, 1, 0]
    )
    p = p_smem.reshape([S, 16, N // 2, 2]).permute([1, 2, 3, 0]).load(pl)
    if S == 2:
        s0, s1 = gl.split(p)
        total = s0 + s1
    else:
        total = gl.reshape(p, [16, N // 2, 2])
    lo, hi = gl.split(total.to(gl.bfloat16))
    word = (lo.to(gl.int16, bitcast=True).to(gl.int32) & 0xFFFF) | (
        hi.to(gl.int16, bitcast=True).to(gl.int32) << 16
    )
    return gl.convert_layout(word, wl)


@gluon.jit
def _chain_sum_groups(a_smem, s_smem, wts):
    """:func:`_group_chain` from zero, its ``[16, N]`` sum in the group
    layout (8 consecutive columns a lane, 4 lanes a row: the E4M3
    quantization's): the K-split chains go through LDS once and come back
    with every split a lane, added as :func:`_sum_splits` adds them."""
    codes, scales = wts
    S: gl.constexpr = codes[0].shape[0]
    N: gl.constexpr = codes[0].shape[2]
    NW: gl.constexpr = gl.num_warps()
    NWV: gl.constexpr = NW // S
    gl.static_assert(S == 4, "4 K splits")
    m3: gl.constexpr = mx.mfma_layout(S, NWV)
    al: gl.constexpr = mx.a_layout(S, NWV)
    sal: gl.constexpr = mx.scale_layout(S, NWV, 0)
    # Every step's operands from LDS first, then the MFMAs (no wait a step).
    a_steps = ()
    s_steps = ()
    for i in gl.static_range(len(codes)):
        a_steps += (a_smem.slice(i * S, S, 0).load(al),)
        s_steps += (s_smem.slice(i * S, S, 0).load(sal),)
    chains = gl.zeros([S, 16, N], gl.float32, m3)
    for i in gl.static_range(len(codes)):
        chains = cdna4.mfma_scaled(
            a_steps[i].to(gl.float8e4nv, bitcast=True),
            s_steps[i],
            "e4m3",
            codes[i].to(gl.float8e4nv, bitcast=True),
            scales[i],
            "e4m3",
            chains,
        )
    flat3: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
    p_smem = gl.allocate_shared_memory(gl.float32, [S, 16, N], flat3)
    p_smem.store(chains)
    gl.barrier()
    pl: gl.constexpr = gl.BlockedLayout([1, 8, S], [16, 4, 1], [NW, 1, 1], [2, 1, 0])
    p = p_smem.permute([1, 2, 0]).load(pl)
    even, odd = gl.split(gl.reshape(p, [16, N, 2, 2]))
    s0, s2 = gl.split(even)
    s1, s3 = gl.split(odd)
    return ((s0 + s1) + s2) + s3


@gluon.jit
def _sum_splits(chains, layout: gl.constexpr):
    """Sum K-split chains in order.

    ``chains [S, 16, N]`` summed over the splits in order (S 1, 2 or 4), as
    ``[16, N]`` in ``layout``; 8 splits add as a pairwise tree.
    """
    S: gl.constexpr = chains.shape[0]
    N: gl.constexpr = chains.shape[2]
    NW: gl.constexpr = gl.num_warps()
    if S == 1:
        total = gl.reshape(chains, [16, N])
    else:
        flat3: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
        p_smem = gl.allocate_shared_memory(gl.float32, [S, 16, N], flat3)
        p_smem.store(chains)
        gl.barrier()
        pl: gl.constexpr = gl.BlockedLayout(
            [1, 1, S], [16, 4, 1], [1, NW, 1], [2, 1, 0]
        )
        p = p_smem.permute([1, 2, 0]).load(pl)
        if S == 2:
            s0, s1 = gl.split(p)
            total = s0 + s1
        elif S == 4:
            even, odd = gl.split(gl.reshape(p, [16, N, 2, 2]))
            s0, s2 = gl.split(even)
            s1, s3 = gl.split(odd)
            total = ((s0 + s1) + s2) + s3
        else:
            gl.static_assert(S == 8, "1, 2, 4 or 8 splits")
            lo, hi = gl.split(gl.reshape(p, [16, N, 4, 2]))
            lo, hi = gl.split(gl.reshape(lo + hi, [16, N, 2, 2]))
            lo, hi = gl.split(lo + hi)
            total = lo + hi
    return gl.convert_layout(total, layout)


@gluon.constexpr_function
def _split_words_layout(num_warps, steps):
    """Int32 words ``[NW, 16, 32 steps]``: ``steps`` K steps (32 words
    each) of 16 rows a wave, a K split a wave, as the scaled MFMA's A
    operand holds their bytes (:func:`mx.a_layout` with ``NW`` splits of one
    wave): lane ``l`` holds row ``l % 16``, words ``4 (l // 16) ..`` and
    ``16 + 4 (l // 16) ..`` (4 each) of every step."""
    split_bits = int(num_warps).bit_length() - 1
    step_bits = int(steps).bit_length() - 1
    return gl.DistributedLinearLayout(
        reg_bases=[[0, 0, 1], [0, 0, 2], [0, 0, 16]]
        + [[0, 0, 32 << i] for i in range(step_bits)],
        lane_bases=[[0, 1, 0], [0, 2, 0], [0, 4, 0], [0, 8, 0], [0, 0, 4], [0, 0, 8]],
        warp_bases=[[1 << i, 0, 0] for i in range(split_bits)],
        block_bases=[],
        shape=[int(num_warps), 16, 32 * int(steps)],
    )


@gluon.constexpr_function
def _split_exps_layout(num_warps, steps):
    """Exponent words ``[NW, 16, 4 steps]`` of :func:`_split_words_layout`'s
    steps: lane ``l`` holds row ``l % 16``, group ``l // 16`` of every step
    (:func:`mx.scale_layout` of the A operand, a step a register)."""
    split_bits = int(num_warps).bit_length() - 1
    step_bits = int(steps).bit_length() - 1
    return gl.DistributedLinearLayout(
        reg_bases=[[0, 0, 4 << i] for i in range(step_bits)],
        lane_bases=[[0, 1, 0], [0, 2, 0], [0, 4, 0], [0, 8, 0], [0, 0, 1], [0, 0, 2]],
        warp_bases=[[1 << i, 0, 0] for i in range(split_bits)],
        block_bases=[],
        shape=[int(num_warps), 16, 4 * int(steps)],
    )


@gluon.jit
def _split_steps(x, T: gl.constexpr):
    """``x [S, M, W T]`` (a step's ``W`` columns after another, the step
    index in registers) as a tuple of ``T`` ``[S, M, W]``."""
    S: gl.constexpr = x.shape[0]
    M: gl.constexpr = x.shape[1]
    W: gl.constexpr = x.shape[2] // T
    y = gl.permute(gl.reshape(x, [S, M, T, W]), [0, 1, 3, 2])
    if T == 1:
        steps = (gl.reshape(y, [S, M, W]),)
    elif T == 2:
        a, b = gl.split(y)
        steps = (a, b)
    else:
        gl.static_assert(T == 4, "1, 2 or 4 steps a wave")
        lo, hi = gl.split(gl.reshape(y, [S, M, W, 2, 2]))
        a, c = gl.split(lo)
        b, d = gl.split(hi)
        steps = (a, b, c, d)
    return steps


@gluon.jit
def _word_bytes(w):
    """Int32 words ``[S, M, W]`` as their bytes ``[S, M, 4 W]``
    (little-endian, each word's in its own lane, in register order)."""
    S: gl.constexpr = w.shape[0]
    M: gl.constexpr = w.shape[1]
    W: gl.constexpr = w.shape[2]
    b0 = w.to(gl.uint8)
    b1 = (w >> 8).to(gl.uint8)
    b2 = (w >> 16).to(gl.uint8)
    b3 = (w >> 24).to(gl.uint8)
    # q[..., a, b] is byte 2 a + b; a join's new dimension is its fastest
    # register, so the registers hold the bytes in order.
    q = gl.join(gl.join(b0, b2), gl.join(b1, b3))
    return gl.reshape(q, [S, M, 4 * W])


@gluon.jit
def poll_split_chains(mb, region: gl.constexpr, CODE_WORDS: gl.constexpr, BASE, blocks):
    """Up to 8 rows' E4M3 groups from tagged pairs (a row's as
    :func:`poll_steps` reads them, an exponent a word, from pair ``BASE``)
    straight into the A operands of K-split chains, a split a wave:
    ``blocks`` holds 16-column weight blocks (:func:`_issue_groups` with
    ``N`` 16). Every wave polls its own K steps' pairs in the operand's
    layout (no LDS; rows past the launch's hold its last row's), then each block's
    MFMAs. Returns each block's ``[S, 16, 16]`` chains."""
    R: gl.constexpr = schedule.rows(mb.plan)
    gl.static_assert(R <= 8, "poll_split_chains takes up to 8 rows")
    NW: gl.constexpr = gl.num_warps()
    codes0, scales0 = blocks[0]
    S: gl.constexpr = codes0[0].shape[0]
    gl.static_assert(S == NW, "a K split a wave")
    T: gl.constexpr = len(codes0)
    cl: gl.constexpr = _split_words_layout(NW, T)
    cs = gl.arange(0, S, gl.SliceLayout(1, gl.SliceLayout(2, cl)))[:, None, None]
    cm = gl.arange(0, 16, gl.SliceLayout(0, gl.SliceLayout(2, cl)))[None, :, None]
    cw = gl.arange(0, 32 * T, gl.SliceLayout(0, gl.SliceLayout(1, cl)))[None, None, :]
    # Word w of the wave's chain step w // 32: K step S (w // 32) + s.
    cat = mb.row_offset(cm) + BASE + (S * (cw // 32) + cs) * 32 + cw % 32
    el: gl.constexpr = _split_exps_layout(NW, T)
    es = gl.arange(0, S, gl.SliceLayout(1, gl.SliceLayout(2, el)))[:, None, None]
    em = gl.arange(0, 16, gl.SliceLayout(0, gl.SliceLayout(2, el)))[None, :, None]
    ej = gl.arange(0, 4 * T, gl.SliceLayout(0, gl.SliceLayout(1, el)))[None, None, :]
    eat = mb.row_offset(em) + BASE + CODE_WORDS + (S * (ej // 4) + es) * 4 + ej % 4
    # The rows past the launch's hold its last row's (row_offset): their
    # outputs are not stored, and every row's sums and quantization are its
    # own.
    codes, exps = mb.poll_many((region, region), (cat, eat))
    a_steps = _split_steps(codes, T)
    s_steps = _split_steps(exps, T)
    al: gl.constexpr = mx.a_layout(S, 1)
    sal: gl.constexpr = mx.scale_layout(S, 1, 0)
    m3: gl.constexpr = mx.mfma_layout(S, 1)
    # A step's words back in a step's own layout (a register renaming) before
    # their bytes: the bytes then land as the operand holds them (no byte
    # permutes).
    cl1: gl.constexpr = _split_words_layout(NW, 1)
    el1: gl.constexpr = _split_exps_layout(NW, 1)
    chains = ()
    for j in gl.static_range(len(blocks)):
        chains += (gl.zeros([S, 16, 16], gl.float32, m3),)
    for i in gl.static_range(T):
        a = gl.convert_layout(_word_bytes(gl.convert_layout(a_steps[i], cl1)), al)
        a = a.to(gl.float8e4nv, bitcast=True)
        a_s = gl.convert_layout(gl.convert_layout(s_steps[i], el1).to(gl.uint8), sal)
        stepped = ()
        for j in gl.static_range(len(blocks)):
            codes_j, scales_j = blocks[j]
            stepped += (
                cdna4.mfma_scaled(
                    a,
                    a_s,
                    "e4m3",
                    codes_j[i].to(gl.float8e4nv, bitcast=True),
                    scales_j[i],
                    "e4m3",
                    chains[j],
                ),
            )
        chains = stepped
    return chains


@gluon.jit
def sum_split_blocks(chains, layout: gl.constexpr):
    """The K-split chains of :func:`poll_split_chains` (8 splits a block)
    summed over the splits as :func:`_sum_splits` adds 8 (a pairwise tree),
    as ``[16, 16 len(chains)]`` in ``layout``: one LDS pass, every value
    read once."""
    S: gl.constexpr = chains[0].shape[0]
    gl.static_assert(S == 8, "8 K splits")
    NB: gl.constexpr = len(chains)
    N: gl.constexpr = 16 * NB
    NW: gl.constexpr = gl.num_warps()
    flat3: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
    p_smem = gl.allocate_shared_memory(gl.float32, [S, 16, N], flat3)
    for j in gl.static_range(NB):
        p_smem.slice(16 * j, 16, 2).store(chains[j])
    gl.barrier()
    pl: gl.constexpr = gl.BlockedLayout([1, 1, S], [16, 4, 1], [1, NW, 1], [2, 1, 0])
    p = p_smem.permute([1, 2, 0]).load(pl)
    lo, hi = gl.split(gl.reshape(p, [16, N, 4, 2]))
    lo, hi = gl.split(gl.reshape(lo + hi, [16, N, 2, 2]))
    lo, hi = gl.split(lo + hi)
    return gl.convert_layout(lo + hi, layout)


@gluon.jit
def shu_stage(mb, task, ops, H: gl.constexpr, INTER: gl.constexpr, STAGE: gl.constexpr):
    """Task ``task`` of shu: split ``task % S`` of columns ``32 (task // S)
    ..`` of ``[gate | up]`` for every row (``S`` = :func:`shu_splits`)."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    NW: gl.constexpr = gl.num_warps()
    SPL: gl.constexpr = shu_n(R)
    s = task % SPL
    cb = task // SPL
    KS: gl.constexpr = H // SPL
    mfma: gl.constexpr = _mfma_layout(NW)
    sbn = cb * UP_COLUMNS + gl.arange(0, UP_COLUMNS, gl.SliceLayout(0, mfma))
    # The split's weights issue before the poll.
    wts = _issue_groups(
        ops.w13,
        sbn * H + s * KS,
        ops.w13_scale,
        sbn * (H // 32) + s * (KS // 32),
        UP_COLUMNS,
        KS // 32,
    )
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    NQ: gl.constexpr = KS // moe_input.COLUMNS
    q = gl.minimum(gl.arange(0, triton.next_power_of_2(NQ), lanes), NQ - 1)
    moe_input.poll_x(mb, s * NQ + q)
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    x8 = mb._words(moe_input.xw_region(mb.plan)).to(
        gl.pointer_type(gl.uint8), bitcast=True
    )
    cm = gl.arange(0, 16, gl.SliceLayout(1, mfma))[:, None]
    cn = cb * UP_COLUMNS + gl.arange(0, UP_COLUMNS, gl.SliceLayout(0, mfma))[None, :]
    # Two tiles' loads in flight (one round trip, not one a tile): tile t + 2
    # issues once tile t is in LDS (its registers free).
    NT: gl.constexpr = (R + 15) // 16
    NI: gl.constexpr = 2 if NT > 2 else NT
    xs = ()
    for t in gl.static_range(NI):
        xs += (
            issue_tile(
                mb,
                x8,
                t,
                4 * moe_input.x8_word(H) + s * KS,
                4 * moe_input.x8s_word(H) + s * (KS // 32),
                1,
                KS // 32,
                ".cv",
            ),
        )
    for t in gl.static_range(NT):
        a_smem, s_smem = store_steps(xs[t], KS // 32)
        if t + NI < NT:
            xs += (
                issue_tile(
                    mb,
                    x8,
                    t + NI,
                    4 * moe_input.x8_word(H) + s * KS,
                    4 * moe_input.x8s_word(H) + s * (KS // 32),
                    1,
                    KS // 32,
                    ".cv",
                ),
            )
        acc = _group_chain(
            a_smem, s_smem, wts, gl.zeros([16, UP_COLUMNS], gl.float32, mfma)
        )
        out_rows = t * 16 + cm
        mb.put(
            "shp",
            mb.row_offset(out_rows) + s * (2 * INTER) + cn,
            acc,
            mask=out_rows < R,
        )
    mb.stamp(STAGE, trace.END)


@gluon.jit
def sha_stage(mb, task, INTER: gl.constexpr, STAGE: gl.constexpr):
    """Task ``task`` of sha: intermediate columns ``32 task ..`` of every row."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    RP: gl.constexpr = triton.next_power_of_2(R)
    # Up to 16 rows a chunk: a chunk's poll holds at most 8 pairs a thread
    # (a poll of every row held 64 at 48 rows and stalled).
    RC: gl.constexpr = 16 if RP > 16 else RP
    gl_: gl.constexpr = moe_input._group_layout(gl.num_warps())
    # Every split's gate and up partials of a chunk's rows in one poll: [RC,
    # 16 (split, gate / up; 10 used), 32 columns]. Past 8 rows a thread holds
    # its row and column's 16: the splits' sums stay in its registers (lane
    # sums and a layout change a split and gate / up took 24 us at 48 rows).
    if RP > 8:
        pl: gl.constexpr = gl.BlockedLayout(
            [1, 16, 1], [2, 1, 32], [gl.num_warps(), 1, 1], [2, 1, 0]
        )
    else:
        pl: gl.constexpr = gl.BlockedLayout(
            [1, 1, 4], [1, 8, 8], [gl.num_warps(), 1, 1], [2, 1, 0]
        )
    pq = gl.arange(0, 16, gl.SliceLayout(0, gl.SliceLayout(2, pl)))[None, :, None]
    pc = (
        task * ACT_COLUMNS
        + gl.arange(0, ACT_COLUMNS, gl.SliceLayout(0, gl.SliceLayout(1, pl)))[
            None, None, :
        ]
    )
    SPL: gl.constexpr = shu_n(R)
    q = gl.minimum(pq, 2 * SPL - 1)
    # The chunks with rows (a poll a chunk: one past the rows was a round
    # trip for none).
    for c in gl.static_range((R + RC - 1) // RC):
        pr = c * RC + gl.arange(0, RC, gl.SliceLayout(1, gl.SliceLayout(2, pl)))
        pr = gl.minimum(pr, R - 1)[:, None, None]
        got = mb.poll(
            "shp", mb.row_offset(pr) + (q // 2) * (2 * INTER) + (q % 2) * INTER + pc
        ).to(gl.float32, bitcast=True)
        parts = ()
        for k in gl.static_range(2 * SPL):
            parts += (gl.sum(gl.where(pq == k, got, 0.0), axis=1),)
        # The splits in split order (the regular GEMM's fold).
        gate = parts[0]
        up = parts[1]
        for k in gl.static_range(1, SPL):
            gate += parts[2 * k]
            up += parts[2 * k + 1]
        if c == 0:
            mb.stamp(STAGE, trace.READY)
        gate = gate.to(gl.bfloat16).to(gl.float32)
        up = up.to(gl.bfloat16).to(gl.float32)
        gate = gl.minimum(gate, LIMIT)
        up = gl.minimum(gl.maximum(up, -LIMIT), LIMIT)
        h = (gate * (1.0 / (1.0 + gl.exp(-gate))) * up).to(gl.bfloat16).to(gl.float32)
        # One conversion (the SwiGLU in the polled sums' layout).
        h = gl.convert_layout(h, gl_)
        codes, e = moe_input._quantize_e4m3(h)
        # The words and exponents store from the quantization's layouts.
        words = mx.pack_bytes(codes)  # [RC, 8]
        wr = c * RC + gl.arange(0, RC, gl.SliceLayout(1, words.type.layout))
        wj = gl.arange(0, 8, gl.SliceLayout(0, words.type.layout))
        mb.store_words(
            "hsw",
            (2 * mb.row_offset(wr) + task * 8)[:, None] + wj[None, :],
            words,
            mask=(wr < R)[:, None],
        )
        er = c * RC + gl.arange(0, RC, e.type.layout)
        mb.store_words("hsw", 2 * mb.row_offset(er) + INTER // 4 + task, e, mask=er < R)
    mb.raise_flag("hflag_s", task)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def shd_stage(
    mb,
    task,
    ops,
    H: gl.constexpr,
    INTER: gl.constexpr,
    RANK: gl.constexpr,
    STAGE: gl.constexpr,
):
    """Run task ``task`` of shd: ``N`` output columns (:func:`shd_columns`).

    Task ``task`` of shd: output columns ``N task ..`` of every row, this
    rank's partial to every rank's ``spart`` (the fold adds it to the
    rank's routed partial, off the routed experts' path).
    """
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    NW: gl.constexpr = gl.num_warps()
    N: gl.constexpr = shd_n(R)
    mfma: gl.constexpr = _mfma_layout(NW)
    sbn = task * N + gl.arange(0, N, gl.SliceLayout(0, mfma))
    # The weights issue before the poll.
    wts = _issue_groups(
        ops.w2,
        sbn * INTER,
        ops.w2_scale,
        sbn * (INTER // 32),
        N,
        INTER // 32,
    )
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    NF: gl.constexpr = INTER // ACT_COLUMNS
    q = gl.arange(0, triton.next_power_of_2(NF), lanes)
    mb.poll_flags("hflag_s", gl.minimum(q, NF - 1))
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    h8 = mb._words("hsw").to(gl.pointer_type(gl.uint8), bitcast=True)
    # The chains' pair words' own layout (:func:`_chain_pair_words`).
    wl: gl.constexpr = gl.BlockedLayout([1, 1], [2, 32], [NW, 1], [1, 0])
    W: gl.constexpr = schedule.world(mb.plan)
    # Every tile's loads at once (one round trip, not one a tile).
    loads = ()
    for t in gl.static_range((R + 15) // 16):
        loads += (issue_tile(mb, h8, t, 0, INTER, 4, INTER // 32, ".cv"),)
    for t in gl.static_range((R + 15) // 16):
        a_smem, s_smem = store_steps(loads[t], INTER // 32)
        word = _chain_pair_words(a_smem, s_smem, wts, wl)
        wr = t * 16 + gl.arange(0, 16, gl.SliceLayout(1, wl))[:, None]
        wc = gl.arange(0, N // 2, gl.SliceLayout(0, wl))[None, :]
        if seam.shared_local(R):
            # On the rank, for the down tasks to add.
            mb.put(
                "sloc",
                mb.row_offset(wr) + task * (N // 2) + wc,
                word,
                mask=wr < R,
            )
        elif R <= seam.PAIR_ROWS:
            # Tagged pairs: no flag (its release would wait for the stores).
            index = mb.row_offset(wr) + RANK * (H // 2) + task * (N // 2) + wc
            for p in gl.static_range(W):
                mb.put_peer("spart", p, index, word, mask=wr < R)
        else:
            index = 2 * mb.row_offset(wr) + RANK * (H // 2) + task * (N // 2) + wc
            for p in gl.static_range(W):
                mb.store_words_peer("spart", p, index, word, mask=wr < R)
    if R > seam.PAIR_ROWS and not seam.shared_local(R):
        mb.raise_flag_peers("sflag", RANK * (H // N) + task)
    mb.stamp(STAGE, trace.END)
