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
decode GEMM ``gluon_mm_mxfp8_decode_gfx950``: each 32-value group is one
BF16 MFMA of the exactly widened E4M3 codes from zero and its two
power-of-two scales multiply the partial exactly. The partials add on four
warp-group chains (every fourth group), which then add in order: the sums
match the regular GEMM's within its rounding, not bit for bit.

* shu, ``5 x (2 inter / 32)`` tasks: 32 of the ``[gate | up]`` columns
  over one of the regular GEMM's 5 K splits (1024 values) for every row; a
  wave owns 16 columns. Publishes the split's FP32 partials (``shp``).
* sha, ``inter / 32`` tasks: the splits' partials added in split order and
  rounded to BF16 (the GEMM's output), then ``silu_and_mul`` with the
  SwiGLU limit, rounded to BF16, and quantized to group-32 E4M3 as
  ``silu_and_mul_quantize_fp8_group32`` does. Stores the codes and
  exponents as words under one flag a task (``hsw``).
* shd, ``H / 32`` tasks: the down projection of 32 output columns for every
  row, the K groups in order, rounded to BF16. Publishes it as BF16 pairs
  (``sd``).
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import aggregate, gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mx, schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import dims, moe_input
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage, placement

cdna4 = gl.amd.cdna4

SPLITS = gl.constexpr(5)  # the regular GEMM's K splits of the up projection
UP_COLUMNS = gl.constexpr(32)  # gate / up columns of a shu task
ACT_COLUMNS = gl.constexpr(32)  # intermediate columns of a sha task
DOWN_COLUMNS = gl.constexpr(32)  # output columns of a shd task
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
        ("sd", hidden // 2),  # BF16 pairs of the shared expert's output
    )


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
            writes=("sd",),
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
def _exp2(e):
    """``2^(e - 127)`` of UE8M0 bytes ``e`` (int32), as FP32."""
    return (e << 23).to(gl.float32, bitcast=True)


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
def _stage_groups(
    ptr,
    row_byte,
    col_byte,
    scale_byte,
    live,
    SCALE_STRIDE: gl.constexpr,
    GROUPS: gl.constexpr,
):
    """Copy the 16 rows' (``live`` of them; the others read as zero)
    ``GROUPS`` 32-byte E4M3 groups (row ``m`` at byte
    ``row_byte[m] + col_byte``) and their exponents (byte ``scale_byte[m] +
    g * SCALE_STRIDE``) into LDS, past the caches, in one round trip.
    Returns the descriptors of the codes ``[GP 16, 32]`` and the exponents
    ``[GP 16]``: group ``g`` is rows ``16 g ..``."""
    GP: gl.constexpr = triton.next_power_of_2(GROUPS)
    NW: gl.constexpr = gl.num_warps()
    l3: gl.constexpr = gl.BlockedLayout([1, 1, 8], [1, 16, 4], [NW, 1, 1], [2, 1, 0])
    g3 = gl.arange(0, GP, gl.SliceLayout(1, gl.SliceLayout(2, l3)))[:, None, None]
    j3 = gl.arange(0, 32, gl.SliceLayout(0, gl.SliceLayout(1, l3)))[None, None, :]
    rb = gl.convert_layout(row_byte, gl.SliceLayout(0, gl.SliceLayout(2, l3)))[
        None, :, None
    ]
    lv = gl.convert_layout(live, gl.SliceLayout(0, gl.SliceLayout(2, l3)))[
        None, :, None
    ]
    codes = cdna4.buffer_load(
        ptr,
        rb + col_byte + g3 * 32 + j3,
        mask=(g3 < GROUPS) & lv,
        other=0,
        cache=".cv",
    )
    l2: gl.constexpr = gl.BlockedLayout([1, 1], [4, 16], [NW, 1], [1, 0])
    g2 = gl.arange(0, GP, gl.SliceLayout(1, l2))[:, None]
    sb = gl.convert_layout(scale_byte, gl.SliceLayout(0, l2))[None, :]
    sl = gl.convert_layout(live, gl.SliceLayout(0, l2))[None, :]
    scales = cdna4.buffer_load(
        ptr, sb + g2 * SCALE_STRIDE, mask=(g2 < GROUPS) & sl, other=127, cache=".cv"
    )
    flat2: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    flat1: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    a_smem = gl.allocate_shared_memory(gl.uint8, [GP * 16, 32], flat2)
    s_smem = gl.allocate_shared_memory(gl.uint8, [GP * 16], flat1)
    a_smem.store(gl.reshape(codes, [GP * 16, 32]))
    s_smem.store(gl.reshape(scales, [GP * 16]))
    gl.barrier()
    return a_smem, s_smem


# K-split warp groups of a projection task: with 32 columns a task, a
# rank-2 MFMA layout would give the 8 warps 4 copies of every weight load;
# instead four warp groups take every fourth scale group each.
SPLIT = gl.constexpr(4)


@gluon.constexpr_function
def _split_layout(num_warps):
    return gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[SPLIT, 1, num_warps // SPLIT],
    )


@gluon.jit
def _issue_groups(w, w_off, ws, ws_col, N: gl.constexpr, GROUPS: gl.constexpr):
    """Issue every weight load of a projection task; nothing waits here.
    Call it before the task's polls. ``w_off [32, N]`` is the byte offset of
    group 0's byte ``k`` of column ``n`` (any layout). Returns the codes of
    groups ``SPLIT i ..`` as one ``[SPLIT, 32, N]`` tile a step ``i`` (warp
    group ``s`` loads group ``SPLIT i + s``; groups past ``GROUPS`` read as
    zero) and the ``[N, GP]`` column exponents: column ``n``'s exponents of
    groups ``0 ..`` are ``GROUPS`` bytes from ``ws_col[n]``, one vector load
    a lane."""
    bl: gl.constexpr = gl.DotOperandLayout(1, _split_layout(gl.num_warps()), 8)
    s = gl.arange(0, SPLIT, gl.SliceLayout(1, gl.SliceLayout(2, bl)))[:, None, None]
    off = gl.convert_layout(w_off, gl.SliceLayout(0, bl))[None, :, :] + s * 32
    codes = ()
    for i in gl.static_range((GROUPS + SPLIT - 1) // SPLIT):
        live = (i * SPLIT + s < GROUPS) & (off >= 0)
        codes += (cdna4.buffer_load(w, off + i * (SPLIT * 32), mask=live, other=0.0),)
    GP: gl.constexpr = triton.next_power_of_2(GROUPS)
    sl: gl.constexpr = gl.BlockedLayout([1, 4], [16, 4], [gl.num_warps(), 1], [1, 0])
    n = gl.arange(0, N, gl.SliceLayout(1, sl))[:, None]
    g = gl.arange(0, GP, gl.SliceLayout(0, sl))[None, :]
    col = gl.convert_layout(ws_col, gl.SliceLayout(1, sl))[:, None]
    scales = cdna4.buffer_load(ws, col + g + n * 0, mask=g < GROUPS, other=127)
    return codes, scales


@gluon.jit
def _group_chain(a_smem, s_smem, wts, acc):
    """``acc`` plus the scale groups of ``wts`` (:func:`_issue_groups`): a
    BF16 MFMA of a group's codes (rows from LDS, :func:`_stage_groups`) from
    zero, times its row and column scales, summed on its warp group's chain
    (every fourth group in K order); the four chains add in order at the end
    through LDS."""
    codes, scales = wts
    N: gl.constexpr = scales.shape[0]
    GP: gl.constexpr = scales.shape[1]
    NW: gl.constexpr = gl.num_warps()
    m3: gl.constexpr = _split_layout(NW)
    dot_a: gl.constexpr = gl.DotOperandLayout(0, m3, 8)
    # The column exponents, group-major in LDS: a step's are one slice.
    flat: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    b_smem = gl.allocate_shared_memory(gl.uint8, [GP, N], flat)
    b_smem.store(gl.permute(scales, [1, 0]))
    gl.barrier()
    a3 = a_smem.reshape([GP, 16, 32])
    chains = gl.zeros([SPLIT, 16, N], gl.float32, m3)
    for i in gl.static_range(len(codes)):
        part = cdna4.mfma(
            a3.slice(i * SPLIT, SPLIT, 0)
            .load(dot_a)
            .to(gl.float8e4nv, bitcast=True)
            .to(gl.bfloat16),
            codes[i].to(gl.float8e4nv, bitcast=True).to(gl.bfloat16),
            gl.zeros([SPLIT, 16, N], gl.float32, m3),
        )
        sa = s_smem.slice(i * SPLIT * 16, SPLIT * 16, 0).load(
            gl.BlockedLayout([1], [64], [NW], [0])
        )
        sa = gl.convert_layout(gl.reshape(sa, [SPLIT, 16]), gl.SliceLayout(2, m3))
        sb = b_smem.slice(i * SPLIT, SPLIT, 0).load(
            gl.BlockedLayout([1, 1], [4, 16], [1, NW], [1, 0])
        )
        sb = gl.convert_layout(sb, gl.SliceLayout(1, m3))
        chains += part * (
            _exp2(sa.to(gl.int32))[:, :, None] * _exp2(sb.to(gl.int32))[:, None, :]
        )
    return acc + _sum_splits(chains, acc.type.layout)


@gluon.jit
def _sum_splits(chains, layout: gl.constexpr):
    """``chains [SPLIT, 16, N]`` summed over the splits in order, as
    ``[16, N]`` in ``layout``."""
    N: gl.constexpr = chains.shape[2]
    NW: gl.constexpr = gl.num_warps()
    flat3: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
    p_smem = gl.allocate_shared_memory(gl.float32, [SPLIT, 16, N], flat3)
    p_smem.store(chains)
    gl.barrier()
    pl: gl.constexpr = gl.BlockedLayout([1, 1, 4], [16, 4, 1], [1, NW, 1], [2, 1, 0])
    p = p_smem.permute([1, 2, 0]).load(pl)
    even, odd = gl.split(gl.reshape(p, [16, N, 2, 2]))
    s0, s2 = gl.split(even)
    s1, s3 = gl.split(odd)
    return gl.convert_layout(((s0 + s1) + s2) + s3, layout)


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
    dot_b: gl.constexpr = gl.DotOperandLayout(1, mfma, 8)
    bk = gl.arange(0, 32, gl.SliceLayout(1, dot_b))[:, None]
    bn = cb * UP_COLUMNS + gl.arange(0, UP_COLUMNS, gl.SliceLayout(0, dot_b))[None, :]
    sbn = cb * UP_COLUMNS + gl.arange(0, UP_COLUMNS, gl.SliceLayout(0, mfma))
    # The split's weights issue before the poll.
    wts = _issue_groups(
        ops.w13,
        bn * H + s * KS + bk,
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
    gl_: gl.constexpr = moe_input._group_layout(gl.num_warps())
    # Every split's gate and up partials of the rows in one poll: [RP, 16
    # (split, gate / up; 10 used), 32 columns].
    pl: gl.constexpr = gl.BlockedLayout(
        [1, 1, 4], [1, 8, 8], [gl.num_warps(), 1, 1], [2, 1, 0]
    )
    pr = gl.arange(0, RP, gl.SliceLayout(1, gl.SliceLayout(2, pl)))[:, None, None]
    pq = gl.arange(0, 16, gl.SliceLayout(0, gl.SliceLayout(2, pl)))[None, :, None]
    pc = (
        task * ACT_COLUMNS
        + gl.arange(0, ACT_COLUMNS, gl.SliceLayout(0, gl.SliceLayout(1, pl)))[
            None, None, :
        ]
    )
    q = gl.minimum(pq, 2 * SPLITS - 1)
    got = mb.poll(
        "shp", mb.row_offset(pr) + (q // 2) * (2 * INTER) + (q % 2) * INTER + pc
    ).to(gl.float32, bitcast=True)
    parts = ()
    for k in gl.static_range(2 * SPLITS):
        parts += (gl.convert_layout(gl.sum(gl.where(pq == k, got, 0.0), axis=1), gl_),)
    # The splits in split order (the regular GEMM's fold).
    gate = parts[0]
    up = parts[1]
    for k in gl.static_range(1, SPLITS):
        gate += parts[2 * k]
        up += parts[2 * k + 1]
    mb.stamp(STAGE, trace.READY)
    gate = gate.to(gl.bfloat16).to(gl.float32)
    up = up.to(gl.bfloat16).to(gl.float32)
    gate = gl.minimum(gate, LIMIT)
    up = gl.minimum(gl.maximum(up, -LIMIT), LIMIT)
    h = (gate * (1.0 / (1.0 + gl.exp(-gate))) * up).to(gl.bfloat16).to(gl.float32)
    codes, e = moe_input._quantize_e4m3(h)
    words = mx.pack_bytes(codes)  # [RP, 8]
    wl: gl.constexpr = gl.BlockedLayout([1, 2], [16, 4], [gl.num_warps(), 1], [1, 0])
    words = gl.convert_layout(words, wl)
    wr = gl.arange(0, RP, gl.SliceLayout(1, wl))
    wj = gl.arange(0, 8, gl.SliceLayout(0, wl))
    mb.store_words(
        "hsw",
        (2 * mb.row_offset(wr) + task * 8)[:, None] + wj[None, :],
        words,
        mask=(wr < R)[:, None],
    )
    el: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    e = gl.convert_layout(e, el)
    er = gl.arange(0, RP, el)
    mb.store_words("hsw", 2 * mb.row_offset(er) + INTER // 4 + task, e, mask=er < R)
    mb.raise_flag("hflag_s", task)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def shd_stage(mb, task, ops, H: gl.constexpr, INTER: gl.constexpr, STAGE: gl.constexpr):
    """Task ``task`` of shd: output columns ``32 task ..`` of every row."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    NW: gl.constexpr = gl.num_warps()
    mfma: gl.constexpr = _mfma_layout(NW)
    dot_b: gl.constexpr = gl.DotOperandLayout(1, mfma, 8)
    bk = gl.arange(0, 32, gl.SliceLayout(1, dot_b))[:, None]
    bn = (
        task * DOWN_COLUMNS
        + gl.arange(0, DOWN_COLUMNS, gl.SliceLayout(0, dot_b))[None, :]
    )
    sbn = task * DOWN_COLUMNS + gl.arange(0, DOWN_COLUMNS, gl.SliceLayout(0, mfma))
    # The weights issue before the poll.
    wts = _issue_groups(
        ops.w2,
        bn * INTER + bk,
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
    for t in gl.static_range((R + 15) // 16):
        a_smem, s_smem = _stage_groups(
            h8,
            8 * mb.row_offset(t * 16 + sam),
            0,
            8 * mb.row_offset(t * 16 + sam) + INTER,
            t * 16 + sam < R,
            4,
            INTER // 32,
        )
        acc = _group_chain(
            a_smem, s_smem, wts, gl.zeros([16, DOWN_COLUMNS], gl.float32, mfma)
        )
        word = pair_words(acc)
        word = gl.convert_layout(word, wl)
        wr = t * 16 + gl.arange(0, 16, gl.SliceLayout(1, wl))[:, None]
        wc = gl.arange(0, DOWN_COLUMNS // 2, gl.SliceLayout(0, wl))[None, :]
        mb.put(
            "sd", mb.row_offset(wr) + task * (DOWN_COLUMNS // 2) + wc, word, mask=wr < R
        )
    mb.stamp(STAGE, trace.END)
