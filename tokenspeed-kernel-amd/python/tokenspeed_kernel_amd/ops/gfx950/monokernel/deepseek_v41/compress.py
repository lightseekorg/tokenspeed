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

"""A KV source's compressor in its decode attention front.

A KV source's compressor in its attention front, ahead of the index
selection that scores its rows, as TokenSpeed's gfx950 decode path writes
them (``DeepseekV41Compressor``, ``compressor_pool``, ``indexer.key``, the
RoPE and ``write_global``'s cache packs):

* cpj, ``N / 32`` tasks: 32 columns of the compressor's BF16 projection
  (``wkv_wgate``, N 1024, at ratio 2; ``wkv``, N 512, rounded to BF16, at
  ratio 1) for every row, four K splits added in order.
* cwr, a task a row: the row's latent (ratio 2: the softmax-gated pool of
  its pair, then the RMSNorm of its BF16 rounding; ratio 1: the RMSNorm of
  its projection), its RoPE'd global row packed into the global cache, and
  its index key (``wk``, the key norm, the RoPE) packed into the index
  cache, at the row's global slot.
* ctl, a task a row (ratio 2): the row's projection into the compressor
  tail at its write slot, once every row's pool has read the tail.

The caches and the projection are stored write-through and read past the
caches, as the selection reads the index keys in the same launch.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._extern import arithmetic_fence
from tokenspeed_kernel_amd._triton import aggregate, gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import entry, front
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41.index import (
    load_cv,
    store_wt,
    wait_rows,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage, placement

cdna4 = gl.amd.cdna4

D = gl.constexpr(512)  # the latent
KD = gl.constexpr(128)  # the index key
COLUMNS = gl.constexpr(32)  # columns of a cpj task
SPLITS = gl.constexpr(4)  # K splits of a cpj task
KS = gl.constexpr(128)  # K values of a split's MFMA step
PAGE = gl.constexpr(64)
GLB_DATA = gl.constexpr(256)  # bytes of a global row's E2M1 values
GLB_SCALES = gl.constexpr(32)  # its E4M3 group scales (16 values a group)
IDX_DATA = gl.constexpr(64)
IDX_SCALES = gl.constexpr(4)
MAX_TASKS = 32


def width(ratio: int) -> int:
    """Columns of the compressor's projection."""
    return 2 * int(D) if ratio == 2 else int(D)


def regions() -> tuple[tuple[str, int], ...]:
    return (
        ("cpf", MAX_TASKS),  # a flag a cpj task (row 0's)
        ("cwf", 1),  # a flag a row's cwr task
    )


def stages(
    bases: dict[str, int], rows: int, ratio: int, entry: bool
) -> tuple[Stage, ...]:
    names = ("cpj", "cwr") + (("ctl",) if ratio == 2 else ())
    at = dict(zip(names, placement({n: bases[n] for n in names}, names), strict=True))
    out = (
        Stage(
            "cpj",
            width(ratio) // int(COLUMNS),
            at["cpj"],
            reads=("exf",) if entry else (),
            writes=("cpf",),
        ),
        Stage("cwr", rows, at["cwr"], reads=("cpf",), writes=("cwf",)),
    )
    if ratio == 2:
        out += (Stage("ctl", rows, at["ctl"], reads=("cwf",)),)
    return out


@aggregate
class CompressOps:
    x: gl.tensor  # BF16 [R, H] the attention input
    w: gl.tensor  # BF16 [N, H] wkv_wgate (ratio 2) or wkv (ratio 1)
    norm: gl.tensor  # BF16 [512] the compressor's norm
    wk: gl.tensor  # BF16 [128, 512] the indexer's key projection
    k_norm: gl.tensor  # BF16 [128]
    proj: gl.tensor  # FP32 [R, N] scratch
    active: gl.tensor  # uint8 [R] a pair ends at the row (ratio 2)
    pair_positions: gl.tensor  # int64 [R] the pair's start (ratio 2), -1 none
    pair_requests: gl.tensor  # int64 [R]
    previous: gl.tensor  # int64 [R] the pair's first row in the launch, else -1
    read_slots: gl.tensor  # int64 [R] the tail slot of the pair's first row
    write_slots: gl.tensor  # int64 [R] the row's tail slot to write, else -1
    tail: gl.tensor  # FP32 [pages, 2, 2, 512] the compressor tail (ratio 2)
    tail_page: gl.tensor | gl.constexpr  # strides of the tail's axes
    tail_row: gl.tensor | gl.constexpr
    tail_kind: gl.tensor | gl.constexpr
    tail_pages: gl.tensor | gl.constexpr
    positions: gl.tensor  # int64 [R] the rows' positions (ratio 1)
    requests: gl.tensor  # int64 [R]
    table: gl.tensor  # int32 [requests, pages] the owner's block table
    table_stride: gl.tensor | gl.constexpr
    table_rows: gl.tensor | gl.constexpr
    table_cols: gl.tensor | gl.constexpr
    pages: gl.tensor | gl.constexpr  # the owner's cache pages
    glb: gl.tensor  # uint8 [pages, 64, 288] the global cache
    glb_page: gl.tensor | gl.constexpr  # bytes between its pages
    idx: gl.tensor  # uint8 [pages, 64, 68] the index cache
    idx_page: gl.tensor | gl.constexpr
    RATIO: gl.constexpr
    EPS: gl.constexpr  # the compressor norm's epsilon
    K_EPS: gl.constexpr  # the key norm's epsilon


@gluon.constexpr_function
def _split_layout(num_warps):
    return gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[SPLITS, 1, num_warps // SPLITS],
    )


@gluon.jit
def cpj_stage(mb, task, ops, H: gl.constexpr, ENTRY: gl.constexpr, STAGE: gl.constexpr):
    """Task ``task`` of cpj: columns ``32 task ..`` of the projection."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    NW: gl.constexpr = gl.num_warps()
    m3: gl.constexpr = _split_layout(NW)
    dot_a: gl.constexpr = gl.DotOperandLayout(0, m3, 8)
    dot_b: gl.constexpr = gl.DotOperandLayout(1, m3, 8)
    N: gl.constexpr = 2 * D if ops.RATIO == 2 else D
    bs = gl.arange(0, SPLITS, gl.SliceLayout(1, gl.SliceLayout(2, dot_b)))[
        :, None, None
    ]
    bk = gl.arange(0, KS, gl.SliceLayout(0, gl.SliceLayout(2, dot_b)))[None, :, None]
    bn = gl.arange(0, COLUMNS, gl.SliceLayout(0, gl.SliceLayout(1, dot_b)))[
        None, None, :
    ]
    as_ = gl.arange(0, SPLITS, gl.SliceLayout(1, gl.SliceLayout(2, dot_a)))[
        :, None, None
    ]
    am = gl.arange(0, 16, gl.SliceLayout(0, gl.SliceLayout(2, dot_a)))[None, :, None]
    ak = gl.arange(0, KS, gl.SliceLayout(0, gl.SliceLayout(1, dot_a)))[None, None, :]
    wrow = ops.w + (task * COLUMNS).to(gl.int64) * H
    flat3: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
    p_smem = gl.allocate_shared_memory(gl.float32, [SPLITS, 16, COLUMNS], flat3)
    pl: gl.constexpr = gl.BlockedLayout([1, 1, 4], [16, 4, 1], [1, NW, 1], [2, 1, 0])
    ol: gl.constexpr = gl.BlockedLayout([1, 1], [16, 4], [1, NW], [1, 0])
    if ENTRY:
        # The launch's entry writes the input (``entry.py``'s exa).
        entry.wait_input(mb, 0, H // entry.XA_COLUMNS)
    CACHE: gl.constexpr = ".cv" if ENTRY else ""
    mb.stamp(STAGE, trace.READY)
    for t in gl.static_range((R + 15) // 16):
        rows = t * 16 + am
        acc = gl.zeros([SPLITS, 16, COLUMNS], gl.float32, m3)
        for k0 in range(0, H, SPLITS * KS):
            b = cdna4.buffer_load(wrow, bn * H + k0 + bs * KS + bk)
            a = cdna4.buffer_load(
                ops.x,
                rows * H + k0 + as_ * KS + ak,
                mask=(rows < R) & (ak < KS) & (as_ < SPLITS),
                other=0.0,
                cache=CACHE,
            )
            acc = cdna4.mfma(a, b, acc)
        if t > 0:
            gl.barrier()
        p_smem.store(acc)
        gl.barrier()
        p = p_smem.permute([1, 2, 0]).load(pl)
        even, odd = gl.split(gl.reshape(p, [16, COLUMNS, 2, 2]))
        s0, s2 = gl.split(even)
        s1, s3 = gl.split(odd)
        out = gl.convert_layout(((s0 + s1) + s2) + s3, ol)
        if ops.RATIO == 1:
            out = out.to(gl.bfloat16).to(gl.float32)
        orow = t * 16 + gl.arange(0, 16, gl.SliceLayout(1, ol))[:, None]
        ocol = task * COLUMNS + gl.arange(0, COLUMNS, gl.SliceLayout(0, ol))[None, :]
        store_wt(ops.proj, orow * N + ocol, out, mask=orow < R)
    mb.raise_flag("cpf", task)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _rms(x, weight, eps: gl.constexpr, n: gl.constexpr):
    """``_rmsnorm_kernel``: ``x`` scaled by its RMS, then by ``weight``."""
    x = x * gl.rsqrt(gl.sum(x * x, axis=0) / n + eps)
    return x * weight


@gluon.jit
def _rope(x, cs, ROPE_FROM: gl.constexpr):
    """Apply the interleaved RoPE to a BF16 row.

    ``x`` (BF16 values, 1-D) with the interleaved RoPE of its dims
    ``ROPE_FROM ..`` (``rope_inplace``), rounded to BF16.
    """
    n: gl.constexpr = x.shape[0]
    pairs: gl.constexpr = gl.BlockedLayout([1, 2], [64, 1], [gl.num_warps(), 1], [1, 0])
    even, odd = gl.split(gl.convert_layout(gl.reshape(x, [n // 2, 2]), pairs))
    p = gl.arange(0, n // 2, gl.SliceLayout(1, pairs))
    rope = 2 * p >= ROPE_FROM
    lo, hi = front._rope_pairs(even, odd, cs, (2 * p - ROPE_FROM) // 2, rope)
    out = gl.reshape(gl.join(lo, hi), [n])
    return gl.convert_layout(out, x.type.layout).to(gl.bfloat16).to(gl.float32)


@gluon.jit
def _slot(ops, position, request):
    """The global slot of the row starting at ``position`` (-1 none)."""
    logical = position // ops.RATIO
    column = logical // PAGE
    valid = (
        (position >= 0)
        & (request >= 0)
        & (request < ops.table_rows)
        & (column < ops.table_cols)
    )
    page = gl.load(
        ops.table + gl.where(valid, request * ops.table_stride + column, 0)
    ).to(gl.int64)
    valid = valid & (page >= 1) & (page < ops.pages)
    return gl.where(valid, page * PAGE + logical % PAGE, -1)


@gluon.jit
def _e2m1(x):
    return front._e2m1(x)


@gluon.jit
def _pack_global(ops, x, slot):
    """Pack a global cache row.

    ``_pack_kernel``'s ``global`` row: 16-value groups, E4M3 scales of the
    floored amax over 6, E2M1 values.
    """
    NW: gl.constexpr = gl.num_warps()
    gl_: gl.constexpr = gl.BlockedLayout([1, 16], [64, 1], [NW, 1], [1, 0])
    g = gl.convert_layout(gl.reshape(x, [D // 16, 16]), gl_)
    amax = gl.max(gl.abs(g), axis=1)
    scale = gl.div_rn(gl.maximum(amax, 6 * 2.0**-9), 6.0).to(gl.float8e4nv)
    sbyte = scale.to(gl.uint8, bitcast=True)
    y = gl.div_rn(g, scale.to(gl.float32)[:, None])
    pl: gl.constexpr = gl.BlockedLayout([1, 8, 2], [64, 1, 1], [NW, 1, 1], [2, 1, 0])
    lo, hi = gl.split(gl.convert_layout(gl.reshape(y, [D // 16, 8, 2]), pl))
    packed = (_e2m1(lo) | (_e2m1(hi) << 4)).to(gl.uint8)
    live = slot >= 0
    base = ops.glb + (gl.maximum(slot, 0) // PAGE) * ops.glb_page
    row = gl.maximum(slot, 0) % PAGE
    pg = gl.arange(0, D // 16, gl.SliceLayout(1, gl.SliceLayout(2, pl)))[:, None]
    pj = gl.arange(0, 8, gl.SliceLayout(0, gl.SliceLayout(2, pl)))[None, :]
    store_wt(base + row * GLB_DATA, pg * 8 + pj, packed, mask=live)
    sg = gl.arange(0, D // 16, gl.SliceLayout(1, gl_))
    store_wt(base + PAGE * GLB_DATA + row * GLB_SCALES, sg, sbyte, mask=live)


@gluon.jit
def _pack_index(ops, x, slot):
    """Pack an index cache row.

    ``_pack_kernel``'s ``index`` row: 32-value groups, UE8M0 exponents of
    the floored amax times the rounded 1 / 6, E2M1 values.
    """
    NW: gl.constexpr = gl.num_warps()
    gl_: gl.constexpr = gl.BlockedLayout([1, 32], [64, 1], [NW, 1], [1, 0])
    g = gl.convert_layout(gl.reshape(x, [KD // 32, 32]), gl_)
    raw = gl.maximum(gl.max(gl.abs(g), axis=1), 6 * 2.0**-126) * (1.0 / 6.0)
    bits = raw.to(gl.int32, bitcast=True)
    exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(gl.int32)
    scale = (exponent << 23).to(gl.float32, bitcast=True)
    y = gl.div_rn(g, scale[:, None])
    pl: gl.constexpr = gl.BlockedLayout([1, 16, 2], [64, 1, 1], [NW, 1, 1], [2, 1, 0])
    lo, hi = gl.split(gl.convert_layout(gl.reshape(y, [KD // 32, 16, 2]), pl))
    packed = (_e2m1(lo) | (_e2m1(hi) << 4)).to(gl.uint8)
    live = slot >= 0
    base = ops.idx + (gl.maximum(slot, 0) // PAGE) * ops.idx_page
    row = gl.maximum(slot, 0) % PAGE
    pg = gl.arange(0, KD // 32, gl.SliceLayout(1, gl.SliceLayout(2, pl)))[:, None]
    pj = gl.arange(0, 16, gl.SliceLayout(0, gl.SliceLayout(2, pl)))[None, :]
    store_wt(base + row * IDX_DATA, pg * 16 + pj, packed, mask=live)
    sg = gl.arange(0, KD // 32, gl.SliceLayout(1, gl_))
    store_wt(
        base + PAGE * IDX_DATA + row * IDX_SCALES, sg, exponent.to(gl.uint8), mask=live
    )


@gluon.jit
def cwr_stage(mb, row, ops, fops, STAGE: gl.constexpr):
    """Write a row's compressed global row and index key.

    Row ``row`` of cwr: its latent, global row and index key, written at
    its global slot.
    """
    mb.stamp(STAGE, trace.START)
    NW: gl.constexpr = gl.num_warps()
    N: gl.constexpr = 2 * D if ops.RATIO == 2 else D
    T: gl.constexpr = N // COLUMNS
    lanes: gl.constexpr = mailbox.lane_layout(NW)
    mb.poll_flags("cpf", gl.minimum(gl.arange(0, 64 * NW, lanes), T - 1))
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    cl: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    ch = gl.arange(0, D, cl)
    w = gl.load(ops.norm + ch).to(gl.float32)
    if ops.RATIO == 2:
        live = gl.load(ops.active + row) != 0
        prev = gl.load(ops.previous + row)
        slot = gl.load(ops.read_slots + row)
        in_cur = live & (prev >= 0) & (prev < schedule.rows(mb.plan))
        in_tail = live & (prev < 0) & (slot >= 2) & (slot < ops.tail_pages * 2)
        pr = gl.maximum(prev, 0)
        old_c = load_cv(ops.proj + pr * N, ch, mask=in_cur, other=0.0)
        old_s = load_cv(ops.proj + pr * N + D, ch, mask=in_cur, other=0.0)
        toff = (
            gl.maximum(slot, 0) // 2 * ops.tail_page
            + gl.maximum(slot, 0) % 2 * ops.tail_row
            + ch
        )
        tail_c = gl.load(ops.tail + toff, mask=in_tail, other=0.0)
        tail_s = gl.load(ops.tail + toff + ops.tail_kind, mask=in_tail, other=0.0)
        old_c = gl.where(in_cur, old_c, tail_c)
        old_s = gl.where(in_cur, old_s, tail_s)
        cur = load_cv(ops.proj + row * N, ch, mask=live, other=0.0)
        sc = load_cv(ops.proj + row * N + D, ch, mask=live, other=0.0)
        m = gl.maximum(old_s, sc)
        oe = gl.exp(old_s - m)
        ne = gl.exp(sc - m)
        den = oe + ne
        pooled = arithmetic_fence(old_c * gl.div_rn(oe, den)) + arithmetic_fence(
            cur * gl.div_rn(ne, den)
        )
        pooled = gl.where(live, pooled, 0.0).to(gl.bfloat16).to(gl.float32)
        latent = _rms(pooled, w, ops.EPS, D).to(gl.bfloat16).to(gl.float32)
        position = gl.load(ops.pair_positions + row)
        request = gl.load(ops.pair_requests + row)
    else:
        x = load_cv(ops.proj + row * N, ch)
        latent = _rms(x, w, ops.EPS, D).to(gl.bfloat16).to(gl.float32)
        position = gl.load(ops.positions + row)
        request = gl.load(ops.requests + row)
    slot = _slot(ops, position.to(gl.int64), request.to(gl.int64))
    cs = fops.cos_sin + gl.maximum(position, 0) * 64
    _pack_global(ops, _rope(latent, cs, D - 64), slot)
    # The index key: wk, its norm and RoPE.
    kl: gl.constexpr = gl.BlockedLayout([1, 8], [8, 8], [NW, 1], [1, 0])
    ko = gl.arange(0, KD, gl.SliceLayout(1, kl))
    kj = gl.arange(0, KD, gl.SliceLayout(0, kl))
    acc = gl.zeros([KD], gl.float32, gl.SliceLayout(1, kl))
    lsm: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    l_smem = gl.allocate_shared_memory(gl.float32, [D], lsm)
    l_smem.store(latent)
    gl.barrier()
    for j0 in gl.static_range(0, D, KD):
        wk = gl.load(ops.wk + ko[:, None] * D + j0 + kj[None, :]).to(gl.float32)
        lj = l_smem.slice(j0, KD).load(gl.SliceLayout(0, kl))
        acc += gl.sum(wk * lj[None, :], axis=1)
    kc: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    key = gl.convert_layout(acc, kc).to(gl.bfloat16).to(gl.float32)
    kw = gl.load(ops.k_norm + gl.arange(0, KD, kc)).to(gl.float32)
    key = _rms(key, kw, ops.K_EPS, KD).to(gl.bfloat16).to(gl.float32)
    _pack_index(ops, _rope(key, cs, KD - 64), slot)
    mb.raise_flag("cwf", mb.row_offset(row))
    mb.stamp(STAGE, trace.END)


@gluon.jit
def ctl_stage(mb, row, ops, STAGE: gl.constexpr):
    """Row ``row`` of ctl: its projection into the compressor tail."""
    mb.stamp(STAGE, trace.START)
    wait_rows(mb, schedule.rows(mb.plan))
    mb.stamp(STAGE, trace.READY)
    cl: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    ch = gl.arange(0, D, cl)
    slot = gl.load(ops.write_slots + row)
    live = (slot >= 0) & (slot < ops.tail_pages * 2)
    base = (
        ops.tail
        + gl.maximum(slot, 0) // 2 * ops.tail_page
        + gl.maximum(slot, 0) % 2 * ops.tail_row
        + ch
    )
    content = load_cv(ops.proj + row * (2 * D), ch)
    scores = load_cv(ops.proj + row * (2 * D) + D, ch)
    gl.store(base, content, mask=live)
    gl.store(base + ops.tail_kind, scores, mask=live)
    mb.stamp(STAGE, trace.END)
