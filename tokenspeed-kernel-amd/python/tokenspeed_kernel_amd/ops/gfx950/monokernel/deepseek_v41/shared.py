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
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mx, schedule, trace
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
DOWN_COLUMNS = gl.constexpr(64)  # output columns of a shd task
LIMIT = gl.constexpr(dims.SWIGLU_LIMIT)


def up_tasks(inter: int) -> int:
    return int(SPLITS) * (2 * inter // int(UP_COLUMNS))


def hsw_words(inter: int) -> int:
    """Words of a row's ``hsw``: the E4M3 codes, then a word a 32-group."""
    return inter // 4 + inter // 32


def regions(hidden: int, inter: int) -> tuple[tuple[str, int], ...]:
    return (
        ("shp", int(SPLITS) * 2 * inter),  # FP32 [split][gate | up column]
        ("hsw", -(-hsw_words(inter) // 2)),  # words
        ("hflag_s", inter // int(ACT_COLUMNS)),  # row 0: a flag a sha task
        # [source rank][H / 2 words]: the ranks' shared expert outputs (words)
        ("spart", int(seam.MAX_WORLD) * hidden // 4),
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
        Stage("shu", up_tasks(inter), shu, reads=("xw", "xflag"), writes=("shp",)),
        Stage(
            "sha",
            inter // int(ACT_COLUMNS),
            sha,
            reads=("shp",),
            writes=("hsw", "hflag_s"),
        ),
        Stage(
            "shd",
            hidden // int(DOWN_COLUMNS),
            shd,
            reads=("hsw", "hflag_s"),
            writes=("spart", "sflag"),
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
    and groups past ``GROUPS`` read as zero codes, exponent 127). Returns
    the ``[16, SP, 128]`` codes and ``[16, SP, 4]`` exponents.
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
        other=0,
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
        other=127,
        cache=CACHE,
    )
    flat3: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
    a_smem = gl.allocate_shared_memory(gl.uint8, [16, SP, 128], flat3)
    s_smem = gl.allocate_shared_memory(gl.uint8, [16, SP, 4], flat3)
    a_smem.store(a)
    s_smem.store(s)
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
def _split(num_warps, n):
    """Return the K-split warp groups of an ``n``-column task.

    K-split warp groups of an ``n``-column task: every wave owns 16
    columns of one split (no weight load is replicated).
    """
    return int(num_warps) * 16 // int(n)


@gluon.jit
def _issue_groups(w, w_col, ws, ws_col, N: gl.constexpr, GROUPS: gl.constexpr):
    """Issue every weight load of a projection task; nothing waits here.
    Call it before the task's polls. Column ``n``'s codes are ``32 GROUPS``
    bytes from byte ``w_col[n]`` (a multiple of 16), its exponents
    ``GROUPS`` bytes from ``ws_col[n]`` (any layouts). Returns one ``[S,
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
    codes = ()
    scales = ()
    for i in gl.static_range((STEPS + S - 1) // S):
        kb = (i * S + s) * 128 + k
        codes += (cdna4.buffer_load(w, n + kb, mask=kb < GROUPS * 32, other=0),)
        g = (i * S + ss) * 4 + sj
        scales += (cdna4.buffer_load(ws, sn + g, mask=g < GROUPS, other=127),)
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
    a3 = a_smem.permute([1, 0, 2])
    s3 = s_smem.permute([1, 0, 2])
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
def _sum_splits(chains, layout: gl.constexpr):
    """Sum K-split chains in order.

    ``chains [S, 16, N]`` summed over the splits in order (S 2 or 4), as
    ``[16, N]`` in ``layout``.
    """
    S: gl.constexpr = chains.shape[0]
    N: gl.constexpr = chains.shape[2]
    NW: gl.constexpr = gl.num_warps()
    flat3: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
    p_smem = gl.allocate_shared_memory(gl.float32, [S, 16, N], flat3)
    p_smem.store(chains)
    gl.barrier()
    pl: gl.constexpr = gl.BlockedLayout([1, 1, S], [16, 4, 1], [1, NW, 1], [2, 1, 0])
    p = p_smem.permute([1, 2, 0]).load(pl)
    if S == 2:
        s0, s1 = gl.split(p)
        total = s0 + s1
    else:
        even, odd = gl.split(gl.reshape(p, [16, N, 2, 2]))
        s0, s2 = gl.split(even)
        s1, s3 = gl.split(odd)
        total = ((s0 + s1) + s2) + s3
    return gl.convert_layout(total, layout)


@gluon.jit
def shu_stage(mb, task, ops, H: gl.constexpr, INTER: gl.constexpr, STAGE: gl.constexpr):
    """Task ``task`` of shu: split ``task % 5`` of columns ``32 (task // 5)
    ..`` of ``[gate | up]`` for every row."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    NW: gl.constexpr = gl.num_warps()
    s = task % SPLITS
    cb = task // SPLITS
    KS: gl.constexpr = H // SPLITS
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
    q = gl.arange(0, KS // moe_input.COLUMNS, lanes)
    mb.poll_flags("xflag", s * (KS // moe_input.COLUMNS) + q)
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    x8 = mb._words("xw").to(gl.pointer_type(gl.uint8), bitcast=True)
    sam = gl.arange(0, 16, gl.SliceLayout(1, mfma))
    cm = gl.arange(0, 16, gl.SliceLayout(1, mfma))[:, None]
    cn = cb * UP_COLUMNS + gl.arange(0, UP_COLUMNS, gl.SliceLayout(0, mfma))[None, :]
    for t in gl.static_range((R + 15) // 16):
        row_word = 2 * mb.row_offset(t * 16 + sam)
        a_smem, s_smem = _stage_groups(
            x8,
            4 * (row_word + moe_input.x8_word(H)),
            s * KS,
            4 * (row_word + moe_input.x8s_word(H)) + s * (KS // 32),
            t * 16 + sam < R,
            1,
            KS // 32,
            ".cv",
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
    # 16 (split, gate / up; 10 used), 32 columns].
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
    q = gl.minimum(pq, 2 * SPLITS - 1)
    wl: gl.constexpr = gl.BlockedLayout([1, 2], [16, 4], [gl.num_warps(), 1], [1, 0])
    el: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    for c in gl.static_range(RP // RC):
        pr = c * RC + gl.arange(0, RC, gl.SliceLayout(1, gl.SliceLayout(2, pl)))
        pr = gl.minimum(pr, R - 1)[:, None, None]
        got = mb.poll(
            "shp", mb.row_offset(pr) + (q // 2) * (2 * INTER) + (q % 2) * INTER + pc
        ).to(gl.float32, bitcast=True)
        parts = ()
        for k in gl.static_range(2 * SPLITS):
            parts += (
                gl.convert_layout(gl.sum(gl.where(pq == k, got, 0.0), axis=1), gl_),
            )
        # The splits in split order (the regular GEMM's fold).
        gate = parts[0]
        up = parts[1]
        for k in gl.static_range(1, SPLITS):
            gate += parts[2 * k]
            up += parts[2 * k + 1]
        if c == 0:
            mb.stamp(STAGE, trace.READY)
        gate = gate.to(gl.bfloat16).to(gl.float32)
        up = up.to(gl.bfloat16).to(gl.float32)
        gate = gl.minimum(gate, LIMIT)
        up = gl.minimum(gl.maximum(up, -LIMIT), LIMIT)
        h = (gate * (1.0 / (1.0 + gl.exp(-gate))) * up).to(gl.bfloat16).to(gl.float32)
        codes, e = moe_input._quantize_e4m3(h)
        words = mx.pack_bytes(codes)  # [RC, 8]
        words = gl.convert_layout(words, wl)
        wr = c * RC + gl.arange(0, RC, gl.SliceLayout(1, wl))
        wj = gl.arange(0, 8, gl.SliceLayout(0, wl))
        mb.store_words(
            "hsw",
            (2 * mb.row_offset(wr) + task * 8)[:, None] + wj[None, :],
            words,
            mask=(wr < R)[:, None],
        )
        e = gl.convert_layout(e, el)
        er = c * RC + gl.arange(0, RC, el)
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
    """Run task ``task`` of shd: 64 output columns.

    Task ``task`` of shd: output columns ``64 task ..`` of every row, this
    rank's partial to every rank's ``spart`` (the fold adds it to the
    rank's routed partial, off the routed experts' path).
    """
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    NW: gl.constexpr = gl.num_warps()
    mfma: gl.constexpr = _mfma_layout(NW)
    sbn = task * DOWN_COLUMNS + gl.arange(0, DOWN_COLUMNS, gl.SliceLayout(0, mfma))
    # The weights issue before the poll.
    wts = _issue_groups(
        ops.w2,
        sbn * INTER,
        ops.w2_scale,
        sbn * (INTER // 32),
        DOWN_COLUMNS,
        INTER // 32,
    )
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    NF: gl.constexpr = INTER // ACT_COLUMNS
    q = gl.arange(0, triton.next_power_of_2(NF), lanes)
    mb.poll_flags("hflag_s", gl.minimum(q, NF - 1))
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    h8 = mb._words("hsw").to(gl.pointer_type(gl.uint8), bitcast=True)
    sam = gl.arange(0, 16, gl.SliceLayout(1, mfma))
    wl: gl.constexpr = gl.BlockedLayout([1, 1], [4, 16], [NW, 1], [1, 0])
    W: gl.constexpr = schedule.world(mb.plan)
    for t in gl.static_range((R + 15) // 16):
        a_smem, s_smem = _stage_groups(
            h8,
            8 * mb.row_offset(t * 16 + sam),
            0,
            8 * mb.row_offset(t * 16 + sam) + INTER,
            t * 16 + sam < R,
            4,
            INTER // 32,
            ".cv",
        )
        acc = _group_chain(
            a_smem, s_smem, wts, gl.zeros([16, DOWN_COLUMNS], gl.float32, mfma)
        )
        word = pair_words(acc)
        word = gl.convert_layout(word, wl)
        wr = t * 16 + gl.arange(0, 16, gl.SliceLayout(1, wl))[:, None]
        wc = gl.arange(0, DOWN_COLUMNS // 2, gl.SliceLayout(0, wl))[None, :]
        index = (
            2 * mb.row_offset(wr) + RANK * (H // 2) + task * (DOWN_COLUMNS // 2) + wc
        )
        for p in gl.static_range(W):
            mb.store_words_peer("spart", p, index, word, mask=wr < R)
    mb.raise_flag_peers("sflag", RANK * (H // DOWN_COLUMNS) + task)
    mb.stamp(STAGE, trace.END)
