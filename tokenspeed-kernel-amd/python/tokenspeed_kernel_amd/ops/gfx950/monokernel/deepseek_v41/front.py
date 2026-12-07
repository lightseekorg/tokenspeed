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

"""The attention front of a DeepSeek V4.1 layer: from the attention input's
group-32 E4M3 codes (the previous launch's xa) to the rotated query and this
step's SWA rows, as TokenSpeed's gfx950 decode path computes them
(``wq_a_wkv``, ``rmsnorm_quantize_fp8_group32``, ``wq_b`` and
``rope_pad_query_swa_scatter``), up to the order of the two GEMMs' sums
(``shared.py``'s scaled E4M3 chain) and of the two norms' reductions.

* qkv, ``5 x (1792 / 64)`` tasks: ``wq_a_wkv`` for 64 of its ``[q | kv]``
  columns over one of the regular decode GEMM's 5 K splits (1024 values) for
  every row (``shared.py``'s scaled E4M3 chain). Puts
  the split's FP32 partials (``qkvp``).
* qn, a task a row: the q columns' splits added in split order and rounded
  to BF16 (the GEMM's output), the q norm, and its group-32 E4M3 codes and
  UE8M0 exponents, as words under the row's flag (``qw``, ``qflag``) and to
  global memory (the indexer's input).
* kv, a task a row: the kv columns' splits, then ``swa_rope_insert``'s row:
  the kv norm, the RoPE of dims 448.., and group-32 E4M3 at the row's SWA
  slot.
* wqb, ``heads 512 / 32`` tasks: ``wq_b`` for 32 query columns for every
  row (the same chain), rounded to BF16, then ``rope_pad_query``'s RoPE of
  each head's dims 448.., to the query.

An index source's front also projects the indexer's query, as the regular
indexer, ``rope_weights_inplace`` and the scorer's query pack compute it:

* iqb, ``32 x 128 / 32`` tasks: the indexer's ``wq_b`` for 32 columns of a
  head for every row (the same chain), rounded to BF16, the RoPE of the
  head's dims 64.. (rounded to BF16), then the 32 values' MXFP4 group: 16
  bytes of E2M1 codes and a UE8M0 exponent, to the packed query.
* iqw, a task a head: ``weights_proj``'s column of the head for every row
  (FP32 sums of the BF16 attention input), rounded to BF16, scaled, rounded
  to BF16 again, to the scorer's FP32 head weights.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._extern import arithmetic_fence
from tokenspeed_kernel_amd._triton import aggregate, gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mx, schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (
    entry,
    moe_input,
    shared,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage, placement

cdna4 = gl.amd.cdna4

HEADS = gl.constexpr(64)  # query heads of the model; a rank holds HEADS / world
Q_RANK = gl.constexpr(1280)
KV_DIM = gl.constexpr(512)
HEAD_DIM = gl.constexpr(512)
ROPE_DIM = gl.constexpr(64)
QKV = gl.constexpr(1792)
SPLITS = shared.SPLITS
QKV_COLUMNS = gl.constexpr(64)  # columns of a qkv task
COLUMNS = gl.constexpr(32)  # columns of a wqb task
IQ_HEADS = gl.constexpr(32)  # the indexer's heads (replicated on every rank)
IQ_DIM = gl.constexpr(128)
IQ_K = gl.constexpr(512)  # values of an iqw sum step
SWA_GROUP = gl.constexpr(32)  # values of an SWA row's scale group
SWA_SCALE_BYTES = gl.constexpr(16)


def local_heads(world: int) -> int:
    return int(HEADS) // world


def qw_words() -> int:
    """Words of a row's ``qw``: the E4M3 codes, then the exponent bytes."""
    return int(Q_RANK) // 4 + int(Q_RANK) // 128


def regions() -> tuple[tuple[str, int], ...]:
    return (
        ("qkvp", int(SPLITS) * int(QKV)),  # FP32 [split][q | kv column]
        ("qkvw", int(QKV) // 4),  # words: BF16 [q | kv column]
        ("qkvf", int(QKV) // int(QKV_COLUMNS)),  # a flag a column tile (row 0's)
        ("qw", -(-qw_words() // 2)),  # words
        ("qflag", 1),
    )


def stages(
    bases: dict[str, int], rows: int, world: int, entry: bool
) -> tuple[Stage, ...]:
    """The front's stages; with ``entry`` its input is the launch's entry's
    (``entry.py``)."""
    qkv, qn, kv, wqb = placement(bases, ("qkv", "qn", "kv", "wqb"))
    return (
        Stage(
            "qkv",
            int(SPLITS) * int(QKV) // int(QKV_COLUMNS),
            qkv,
            reads=("exf",) if entry else (),
            writes=("qkvp", "qkvw", "qkvf"),
        ),
        Stage("qn", rows, qn, reads=("qkvw", "qkvf"), writes=("qw", "qflag")),
        Stage("kv", rows, kv, reads=("qkvw", "qkvf")),
        Stage(
            "wqb",
            local_heads(world) * int(HEAD_DIM) // int(COLUMNS),
            wqb,
            reads=("qw", "qflag"),
        ),
    )


def index_stages(bases: dict[str, int], entry: bool) -> tuple[Stage, ...]:
    iqb, iqw = placement(bases, ("iqb", "iqw"))
    return (
        Stage(
            "iqb",
            int(IQ_HEADS) * int(IQ_DIM) // int(COLUMNS),
            iqb,
            reads=("qw", "qflag"),
            writes=("iqf",),
        ),
        Stage(
            "iqw", int(IQ_HEADS), iqw, reads=("exf",) if entry else (), writes=("iqf",)
        ),
    )


@aggregate
class IndexOps:
    x: gl.tensor  # BF16 [R, H] the attention input
    wqb: gl.tensor  # E4M3 [32 x 128, 1280] the indexer's wq_b
    wqb_s: gl.tensor  # UE8M0 [32 x 128, 40]
    wp: gl.tensor  # BF16 [32, H] weights_proj
    q_out: gl.tensor  # uint8 [R, 32, 64] the packed query's E2M1 codes
    s_out: gl.tensor  # uint8 [R, 32, 4] its exponents (int32 words, little-endian)
    w_out: gl.tensor  # FP32 [R, 32] the scaled head weights
    SCALE: gl.constexpr  # head_dim ** -0.5 x heads ** -0.5


@aggregate
class FrontOps:
    x8: gl.tensor  # E4M3 [R, H] the attention input's codes
    x8s: gl.tensor  # uint8 [R, H / 32] their UE8M0 exponents
    wqkv: gl.tensor  # E4M3 [1792, H]: wq_a rows, then wkv rows
    wqkv_s: gl.tensor  # UE8M0 [1792, H / 32]
    q_norm: gl.tensor  # BF16 [1280]
    kv_norm: gl.tensor  # BF16 [512]
    wqb: gl.tensor  # E4M3 [heads 512, 1280]
    wqb_s: gl.tensor  # UE8M0 [heads 512, 40]
    positions: gl.tensor  # int64 [R]
    cos_sin: gl.tensor  # FP32 [positions, 64]: 32 cosines, then 32 sines
    slots: gl.tensor  # int64 [R] the rows' SWA slots
    swa: gl.tensor  # uint8 SWA pages of 64 rows: [64, 512] codes, then [64, 16] scales
    q_out: gl.tensor  # BF16 [R, heads, 512] the rotated query
    qc_out: gl.tensor  # E4M3 [R, 1280] the q norm's codes
    qs_out: gl.tensor  # uint8 [R, 40] their exponents


@gluon.jit
def _stage_rows(
    codes,
    scales,
    rows,
    live,
    col0,
    ROW_BYTES: gl.constexpr,
    GROUPS: gl.constexpr,
):
    """:func:`shared._stage_groups` for codes and exponents in two tensors:
    ``GROUPS`` groups from column ``col0`` of 16 rows ``rows`` (``live`` of
    them), row-major ``ROW_BYTES`` codes and ``ROW_BYTES / 32`` exponents a
    row."""
    return shared.stage_steps(
        codes,
        rows * ROW_BYTES + col0,
        scales,
        rows * (ROW_BYTES // 32) + col0 // 32,
        live,
        1,
        GROUPS,
    )


@gluon.jit
def qkv_stage(mb, task, ops, H: gl.constexpr, ENTRY: gl.constexpr, STAGE: gl.constexpr):
    """Task ``task`` of qkv: split ``task % 5`` of columns ``64 (task // 5)
    ..`` of ``[q | kv]`` for every row. Split 0's task adds the other
    splits' partials in split order and publishes the BF16 sums (the GEMM's
    output) under the column tile's flag."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    NW: gl.constexpr = gl.num_warps()
    s = task % SPLITS
    cb = task // SPLITS
    KS: gl.constexpr = H // SPLITS
    mfma: gl.constexpr = shared._mfma_layout(NW)
    sbn = cb * QKV_COLUMNS + gl.arange(0, QKV_COLUMNS, gl.SliceLayout(0, mfma))
    wts = shared._issue_groups(
        ops.wqkv,
        sbn * H + s * KS,
        ops.wqkv_s,
        sbn * (H // 32) + s * (KS // 32),
        QKV_COLUMNS,
        KS // 32,
    )
    if ENTRY:
        # The split's input columns, from the launch's entry (past the
        # caches: shared.stage_steps).
        entry.wait_input(mb, s * (KS // entry.XA_COLUMNS), KS // entry.XA_COLUMNS)
    mb.stamp(STAGE, trace.READY)
    sam = gl.arange(0, 16, gl.SliceLayout(1, mfma))
    cm = gl.arange(0, 16, gl.SliceLayout(1, mfma))[:, None]
    cn = cb * QKV_COLUMNS + gl.arange(0, QKV_COLUMNS, gl.SliceLayout(0, mfma))[None, :]
    for t in gl.static_range((R + 15) // 16):
        rows = t * 16 + sam
        a_smem, s_smem = _stage_rows(
            ops.x8, ops.x8s, gl.minimum(rows, R - 1), rows < R, s * KS, H, KS // 32
        )
        acc = shared._group_chain(
            a_smem, s_smem, wts, gl.zeros([16, QKV_COLUMNS], gl.float32, mfma)
        )
        out_rows = t * 16 + cm
        if s == 0:
            regions: gl.constexpr = ("qkvp",) * (SPLITS - 1)
            indices = ()
            for k in gl.static_range(1, SPLITS):
                indices += (mb.row_offset(out_rows) + k * QKV + cn,)
            got = mb.poll_many(regions, indices)
            for k in gl.static_range(SPLITS - 1):
                acc += got[k].to(gl.float32, bitcast=True)
            even, odd = _pairs(acc.to(gl.bfloat16).to(gl.float32))
            pl: gl.constexpr = _pair_layout(NW)
            wr = t * 16 + gl.arange(0, 16, gl.SliceLayout(1, pl))[:, None]
            wc = gl.arange(0, QKV_COLUMNS // 2, gl.SliceLayout(0, pl))[None, :]
            lo = even.to(gl.bfloat16).to(gl.uint16, bitcast=True).to(gl.int32)
            hi = odd.to(gl.bfloat16).to(gl.uint16, bitcast=True).to(gl.int32)
            mb.store_words(
                "qkvw",
                2 * mb.row_offset(wr) + cb * (QKV_COLUMNS // 2) + wc,
                lo | (hi << 16),
                mask=wr < R,
            )
        else:
            mb.put(
                "qkvp",
                mb.row_offset(out_rows) + s * QKV + cn,
                acc,
                mask=out_rows < R,
            )
    if s == 0:
        mb.raise_flag("qkvf", cb)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _qkv_row(mb, row, col0, N: gl.constexpr):
    """Row ``row``'s ``N`` columns of ``[q | kv]`` from ``col0`` (BF16, the
    GEMM's output), once their column tiles' flags are up, as FP32
    ``[GP, 32]`` in :func:`moe_input._group_layout`: groups past the
    ``N / 32`` (to a power of two ``GP``) are zero."""
    G: gl.constexpr = N // 32
    GP: gl.constexpr = triton.next_power_of_2(G)
    T: gl.constexpr = N // QKV_COLUMNS
    TP: gl.constexpr = triton.next_power_of_2(T)
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    f = gl.arange(0, TP, lanes)
    mb.poll_flags("qkvf", col0 // QKV_COLUMNS + gl.minimum(f, T - 1))
    gl.barrier()
    wl: gl.constexpr = gl.BlockedLayout([1, 4], [16, 4], [gl.num_warps(), 1], [1, 0])
    wg = gl.arange(0, GP, gl.SliceLayout(1, wl))[:, None]
    wj = gl.arange(0, 16, gl.SliceLayout(0, wl))[None, :]
    words = mb.load_words(
        "qkvw", 2 * mb.row_offset(row) + col0 // 2 + gl.minimum(wg, G - 1) * 16 + wj
    )
    lo = (words << 16).to(gl.float32, bitcast=True)
    hi = (words & -65536).to(gl.float32, bitcast=True)
    x = gl.convert_layout(
        gl.reshape(gl.join(lo, hi), [GP, 32]), moe_input._group_layout(gl.num_warps())
    )
    g = gl.arange(0, GP, gl.SliceLayout(1, x.type.layout))[:, None]
    return gl.where(g < G, x, 0.0)


@gluon.jit
def qn_stage(mb, row, ops, EPS: gl.constexpr, STAGE: gl.constexpr):
    """Row ``row`` of qn: ``rmsnorm_quantize_fp8_group32`` of its q."""
    mb.stamp(STAGE, trace.START)
    x = _qkv_row(mb, row, 0, Q_RANK)
    mb.stamp(STAGE, trace.READY)
    gl_: gl.constexpr = moe_input._group_layout(gl.num_warps())
    G: gl.constexpr = Q_RANK // 32
    GP: gl.constexpr = triton.next_power_of_2(G)
    g = gl.arange(0, GP, gl.SliceLayout(1, gl_))
    col = g[:, None] * 32 + gl.arange(0, 32, gl.SliceLayout(0, gl_))[None, :]
    live = (g < G)[:, None]
    w = gl.load(ops.q_norm + col, mask=live, other=0.0).to(gl.float32)
    inv = gl.rsqrt(gl.sum(gl.sum(x * x, axis=1), axis=0) / Q_RANK + EPS)
    normalized = (x * inv * w).to(gl.bfloat16).to(gl.float32)
    codes, exponent = moe_input._quantize_e4m3(normalized)
    gl.store(ops.qc_out + row * Q_RANK + col, codes, mask=live)
    gl.store(ops.qs_out + row * G + g, exponent.to(gl.uint8), mask=g < G)
    words = mx.pack_bytes(codes)  # [GP, 8]
    wl: gl.constexpr = gl.BlockedLayout([1, 2], [16, 4], [gl.num_warps(), 1], [1, 0])
    words = gl.convert_layout(words, wl)
    wg = gl.arange(0, GP, gl.SliceLayout(1, wl))[:, None]
    wj = gl.arange(0, 8, gl.SliceLayout(0, wl))[None, :]
    rw = 2 * mb.row_offset(row)
    mb.store_words("qw", rw + wg * 8 + wj, words, mask=wg < G)
    el: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    e = gl.convert_layout(moe_input._pack_exponents(exponent, GP // 4), el)
    ei = gl.arange(0, GP // 4, el)
    mb.store_words("qw", rw + Q_RANK // 4 + ei, e, mask=ei < G // 4)
    mb.raise_flag("qflag", mb.row_offset(row))
    mb.stamp(STAGE, trace.END)


@gluon.constexpr_function
def _pair_layout(num_warps):
    """The layout :func:`_pairs` returns its halves in."""
    return gl.SliceLayout(
        2, gl.BlockedLayout([1, 1, 2], [16, 4, 1], [num_warps, 1, 1], [2, 1, 0])
    )


@gluon.jit
def _pairs(x):
    """FP32 ``x [M, N]`` as its ``(even, odd)`` columns ``[M, N / 2]``."""
    M: gl.constexpr = x.shape[0]
    N: gl.constexpr = x.shape[1]
    NW: gl.constexpr = gl.num_warps()
    flat: gl.constexpr = gl.BlockedLayout([1, 2], [16, 4], [NW, 1], [1, 0])
    pairs: gl.constexpr = gl.BlockedLayout([1, 1, 2], [16, 4, 1], [NW, 1, 1], [2, 1, 0])
    v = gl.convert_layout(x, flat)
    return gl.split(gl.convert_layout(gl.reshape(v, [M, N // 2, 2]), pairs))


@gluon.jit
def _rope_pairs(even, odd, cs, pair, rope):
    """``even, odd`` (columns ``2 p, 2 p + 1``) after ``_rotate_interleaved``
    where ``rope``: cosine ``cs[pair]``, sine ``cs[32 + pair]``."""
    cosine = gl.load(cs + pair, mask=rope, other=1.0)
    sine = gl.load(cs + ROPE_DIM // 2 + pair, mask=rope, other=0.0)
    lo = gl.where(rope, _rotate(even, odd, cosine, sine, False), even)
    hi = gl.where(rope, _rotate(odd, even, cosine, sine, True), odd)
    return lo, hi


@gluon.jit
def _rotate(value, partner, cosine, sine, odd):
    """``_rotate_interleaved``: an even dim ``v c - p s``, an odd one ``v c + p s``."""
    # Unfused, as the regular kernel's code: an FMA rounds differently.
    first = arithmetic_fence(value * cosine)
    second = arithmetic_fence(partner * sine)
    return gl.where(odd, first + second, first - second)


@gluon.jit
def kv_stage(mb, row, ops, page_stride, pages, EPS: gl.constexpr, STAGE: gl.constexpr):
    """Row ``row`` of kv: ``swa_rope_insert``'s SWA row of its kv, in the
    SWA cache of ``pages`` pages ``page_stride`` bytes apart."""
    mb.stamp(STAGE, trace.START)
    x = _qkv_row(mb, row, Q_RANK, KV_DIM)
    mb.stamp(STAGE, trace.READY)
    G: gl.constexpr = KV_DIM // 32
    gl_: gl.constexpr = moe_input._group_layout(gl.num_warps())
    g = gl.arange(0, G, gl.SliceLayout(1, gl_))[:, None]
    j = gl.arange(0, 32, gl.SliceLayout(0, gl_))[None, :]
    d = g * 32 + j
    w = gl.load(ops.kv_norm + d).to(gl.float32)
    rstd = gl.rsqrt(gl.sum(gl.sum(x * x, axis=1), axis=0) / KV_DIM + EPS)
    normalized = (x * rstd * w).to(gl.bfloat16).to(gl.float32)
    even, odd = _pairs(normalized)
    pg = gl.arange(0, G, gl.SliceLayout(1, even.type.layout))[:, None]
    pp = gl.arange(0, 16, gl.SliceLayout(0, even.type.layout))[None, :]
    dim = pg * 32 + 2 * pp
    position = gl.maximum(gl.load(ops.positions + row), 0)
    lo, hi = _rope_pairs(
        even,
        odd,
        ops.cos_sin + position * ROPE_DIM,
        (dim - (HEAD_DIM - ROPE_DIM)) // 2,
        dim >= HEAD_DIM - ROPE_DIM,
    )
    flat: gl.constexpr = gl.BlockedLayout([1, 2], [16, 4], [gl.num_warps(), 1], [1, 0])
    rotated = (
        gl.convert_layout(
            gl.convert_layout(gl.reshape(gl.join(lo, hi), [G, 32]), flat), gl_
        )
        .to(gl.bfloat16)
        .to(gl.float32)
    )
    amax = gl.maximum(gl.max(gl.abs(rotated), axis=1), 1.0e-4)
    bits = (amax * (1.0 / 448.0)).to(gl.int32, bitcast=True)
    exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(gl.int32)
    scale = (exponent << 23).to(gl.float32, bitcast=True)
    codes = gl.div_rn(rotated, scale[:, None]).to(gl.float8e4nv)
    slot = gl.load(ops.slots + row)
    P: gl.constexpr = 64
    live = (slot >= P) & (slot < pages.to(gl.int64) * P)
    page = gl.maximum(slot, 0) // P
    at = gl.maximum(slot, 0) % P
    base = ops.swa + page * page_stride.to(gl.int64)
    gl.store(base + at * KV_DIM + d, codes.to(gl.uint8, bitcast=True), mask=live)
    gl.store(
        base
        + P * KV_DIM
        + at * SWA_SCALE_BYTES
        + gl.arange(0, G, gl.SliceLayout(1, gl_)),
        exponent.to(gl.uint8),
        mask=live,
    )
    mb.stamp(STAGE, trace.END)


@gluon.jit
def wqb_weights(task, ops):
    """Issue the loads of wqb task ``task``'s weights (for :func:`wqb_stage`)."""
    mfma: gl.constexpr = shared._mfma_layout(gl.num_warps())
    sbn = task * COLUMNS + gl.arange(0, COLUMNS, gl.SliceLayout(0, mfma))
    return shared._issue_groups(
        ops.wqb,
        sbn * Q_RANK,
        ops.wqb_s,
        sbn * (Q_RANK // 32),
        COLUMNS,
        Q_RANK // 32,
    )


@gluon.jit
def wqb_stage(mb, task, ops, wts, STAGE: gl.constexpr):
    """Task ``task`` of wqb: query columns ``32 task ..`` of every row, with
    its weights ``wts`` from :func:`wqb_weights`."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    RP: gl.constexpr = triton.next_power_of_2(R)
    NW: gl.constexpr = gl.num_warps()
    N: gl.constexpr = schedule.dims(mb.plan).world
    QC: gl.constexpr = (HEADS // N) * HEAD_DIM
    mfma: gl.constexpr = shared._mfma_layout(NW)
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    fr = gl.arange(0, RP, lanes)
    mb.poll_flags("qflag", mb.row_offset(fr))
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    qw = mb._words("qw").to(gl.pointer_type(gl.uint8), bitcast=True)
    sam = gl.arange(0, 16, gl.SliceLayout(1, mfma))
    pl: gl.constexpr = _pair_layout(NW)
    for t in gl.static_range((R + 15) // 16):
        rows = t * 16 + sam
        row_word = 2 * mb.row_offset(rows)
        a_smem, s_smem = shared._stage_groups(
            qw,
            4 * row_word,
            0,
            4 * (row_word + Q_RANK // 4),
            rows < R,
            1,
            Q_RANK // 32,
        )
        acc = shared._group_chain(
            a_smem, s_smem, wts, gl.zeros([16, COLUMNS], gl.float32, mfma)
        )
        even, odd = _pairs(acc.to(gl.bfloat16).to(gl.float32))
        r = t * 16 + gl.arange(0, 16, gl.SliceLayout(1, pl))[:, None]
        # An even column of each pair.
        col = (
            task * COLUMNS
            + 2 * gl.arange(0, COLUMNS // 2, gl.SliceLayout(0, pl))[None, :]
        )
        d = col % HEAD_DIM
        position = gl.maximum(gl.load(ops.positions + gl.minimum(r, R - 1)), 0)
        lo, hi = _rope_pairs(
            even,
            odd,
            ops.cos_sin + position * ROPE_DIM,
            (d - (HEAD_DIM - ROPE_DIM)) // 2,
            (d >= HEAD_DIM - ROPE_DIM) & (r < R),
        )
        out = ops.q_out + r * QC + col
        gl.store(out, lo.to(gl.bfloat16), mask=r < R)
        gl.store(out + 1, hi.to(gl.bfloat16), mask=r < R)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def iqb_weights(task, iops):
    """Issue the loads of iqb task ``task``'s weights (for :func:`iqb_stage`)."""
    mfma: gl.constexpr = shared._mfma_layout(gl.num_warps())
    sbn = task * COLUMNS + gl.arange(0, COLUMNS, gl.SliceLayout(0, mfma))
    return shared._issue_groups(
        iops.wqb,
        sbn * Q_RANK,
        iops.wqb_s,
        sbn * (Q_RANK // 32),
        COLUMNS,
        Q_RANK // 32,
    )


@gluon.jit
def _e2m1(x):
    """``_e2m1_encode``: the E2M1 code of ``x`` (nearest, ties to the even
    code), as int32."""
    a = gl.minimum(gl.abs(x), 6.0)
    code = (
        (a > 0.25).to(gl.int32)
        + (a >= 0.75).to(gl.int32)
        + (a > 1.25).to(gl.int32)
        + (a >= 1.75).to(gl.int32)
        + (a > 2.5).to(gl.int32)
        + (a >= 3.5).to(gl.int32)
        + (a > 5.0).to(gl.int32)
    )
    return code | ((x.to(gl.int32, bitcast=True) >> 28) & 8)


@gluon.jit
def iqb_stage(mb, task, ops, iops, wts, STAGE: gl.constexpr):
    """Task ``task`` of iqb: index query columns ``32 task ..`` (group
    ``task % 4`` of head ``task // 4``) of every row, with its weights
    ``wts`` from :func:`iqb_weights`."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    RP: gl.constexpr = triton.next_power_of_2(R)
    NW: gl.constexpr = gl.num_warps()
    mfma: gl.constexpr = shared._mfma_layout(NW)
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    fr = gl.arange(0, RP, lanes)
    mb.poll_flags("qflag", mb.row_offset(fr))
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    qw = mb._words("qw").to(gl.pointer_type(gl.uint8), bitcast=True)
    sam = gl.arange(0, 16, gl.SliceLayout(1, mfma))
    pl: gl.constexpr = _pair_layout(NW)
    head = task // (IQ_DIM // COLUMNS)
    group = task % (IQ_DIM // COLUMNS)
    for t in gl.static_range((R + 15) // 16):
        rows = t * 16 + sam
        row_word = 2 * mb.row_offset(rows)
        a_smem, s_smem = shared._stage_groups(
            qw,
            4 * row_word,
            0,
            4 * (row_word + Q_RANK // 4),
            rows < R,
            1,
            Q_RANK // 32,
        )
        acc = shared._group_chain(
            a_smem, s_smem, wts, gl.zeros([16, COLUMNS], gl.float32, mfma)
        )
        even, odd = _pairs(acc.to(gl.bfloat16).to(gl.float32))
        r = t * 16 + gl.arange(0, 16, gl.SliceLayout(1, pl))[:, None]
        p = gl.arange(0, COLUMNS // 2, gl.SliceLayout(0, pl))[None, :]
        d = group * COLUMNS + 2 * p
        position = gl.maximum(gl.load(ops.positions + gl.minimum(r, R - 1)), 0)
        lo, hi = _rope_pairs(
            even,
            odd,
            ops.cos_sin + position * ROPE_DIM,
            (d - (IQ_DIM - ROPE_DIM)) // 2,
            (d >= IQ_DIM - ROPE_DIM) & (r < R),
        )
        lo = lo.to(gl.bfloat16).to(gl.float32)
        hi = hi.to(gl.bfloat16).to(gl.float32)
        # The scorer's pack: the floored amax times the rounded 1 / 6.
        amax = gl.maximum(gl.max(gl.abs(lo), axis=1), gl.max(gl.abs(hi), axis=1))
        raw = gl.maximum(amax, 6 * 2.0**-126) * (1.0 / 6.0)
        bits = raw.to(gl.int32, bitcast=True)
        exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(gl.int32)
        scale = (exponent << 23).to(gl.float32, bitcast=True)[:, None]
        packed = _e2m1(gl.div_rn(lo, scale)) | (_e2m1(gl.div_rn(hi, scale)) << 4)
        live = r < R
        unit = r * IQ_HEADS + head
        # Write-through: the selection's score tasks read them in this launch.
        cdna4.buffer_store(
            packed.to(gl.uint8),
            iops.q_out,
            (unit * (IQ_DIM // 2) + group * (COLUMNS // 2) + p).to(gl.int32),
            mask=live,
            cache=".wt",
        )
        er = t * 16 + gl.arange(0, 16, gl.SliceLayout(1, pl))
        cdna4.buffer_store(
            exponent.to(gl.uint8),
            iops.s_out,
            ((er * IQ_HEADS + head) * 4 + group).to(gl.int32),
            mask=er < R,
            cache=".wt",
        )
    mb.raise_flag("iqf", task)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def iqw_stage(
    mb, task, iops, H: gl.constexpr, ENTRY: gl.constexpr, STAGE: gl.constexpr
):
    """Task ``task`` of iqw: head ``task``'s weight of every row."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    RP: gl.constexpr = triton.next_power_of_2(R)
    NW: gl.constexpr = gl.num_warps()
    layout: gl.constexpr = gl.BlockedLayout([1, 8], [1, 64], [NW, 1], [1, 0])
    r = gl.arange(0, RP, gl.SliceLayout(1, layout))
    k = gl.arange(0, IQ_K, gl.SliceLayout(0, layout))
    live = (r < R)[:, None]
    if ENTRY:
        # The launch's entry writes the input (``entry.py``'s exa).
        entry.wait_input(mb, 0, H // entry.XA_COLUMNS)
    CACHE: gl.constexpr = ".cv" if ENTRY else ""
    acc = gl.zeros([RP], gl.float32, gl.SliceLayout(1, layout))
    for k0 in range(0, H, IQ_K):
        w = gl.load(iops.wp + task * H + k0 + k).to(gl.float32)
        x = cdna4.buffer_load(
            iops.x,
            r[:, None] * H + k0 + k[None, :],
            mask=live,
            other=0.0,
            cache=CACHE,
        ).to(gl.float32)
        acc += gl.sum(x * w[None, :], axis=1)
    mb.stamp(STAGE, trace.READY)
    weight = acc.to(gl.bfloat16).to(gl.float32)
    weight = (weight * iops.SCALE).to(gl.bfloat16).to(gl.float32)
    cdna4.buffer_store(
        weight, iops.w_out, (r * IQ_HEADS + task).to(gl.int32), mask=r < R, cache=".wt"
    )
    mb.raise_flag("iqf", IQ_HEADS * IQ_DIM // COLUMNS + task)
    mb.stamp(STAGE, trace.END)
