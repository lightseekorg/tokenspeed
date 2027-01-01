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

from tokenspeed_kernel_amd._extern import arithmetic_fence, release_wait_vmem
from tokenspeed_kernel_amd._triton import aggregate, gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (
    entry,
    front,
    moe_input,
)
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
# K splits of the projection: a cpj task one (its steps' weights load at
# once), its partial to proj's split plane; cwr and ctl sum the planes.
KSPLIT = gl.constexpr(5)
# cwr tasks a row up to 12 rows: each pools, norms and packs 64 latent
# channels and sums their part of the index key (past 12 rows one task a
# row: the slices' CTAs delayed the scores).
SLICES = gl.constexpr(8)
MAX_TASKS = 256


def slices(rows: int) -> int:
    """cwr tasks a row."""
    return int(SLICES) if rows <= 12 else 1


def width(ratio: int) -> int:
    """Columns of the compressor's projection."""
    return 2 * int(D) if ratio == 2 else int(D)


def regions() -> tuple[tuple[str, int], ...]:
    return (
        ("cpf", MAX_TASKS),  # a flag a cpj task (row 0's)
        ("cwf", 1),  # a flag a row's cwr slice 0
        ("css", int(SLICES)),  # a row's slices' sums of squares
        ("ckp", int(SLICES) * int(KD)),  # a row's slices' index key partials
    )


def stages(
    bases: dict[str, int], rows: int, ratio: int, entry: bool
) -> tuple[Stage, ...]:
    names = ("cpj", "cwr") + (("ctl",) if ratio == 2 else ())
    at = dict(zip(names, placement({n: bases[n] for n in names}, names)))
    out = (
        Stage(
            "cpj",
            width(ratio) // int(COLUMNS) * int(KSPLIT),
            at["cpj"],
            reads=("exf",) if entry else (),
            writes=("cpf",),
        ),
        # A row's slices read each other's css / ckp (never across rounds:
        # SLICES divides the grid).
        Stage(
            "cwr",
            rows * slices(rows),
            at["cwr"],
            reads=("cpf",),
            writes=("cwf", "css", "ckp"),
        ),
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
    """Task ``task`` of cpj: K split ``task % KSPLIT`` of columns ``32 (task
    // KSPLIT) ..`` of the projection, to split plane ``task % KSPLIT`` of
    ``proj``."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    NW: gl.constexpr = gl.num_warps()
    STEPS: gl.constexpr = H // KSPLIT // (SPLITS * KS)
    gl.static_assert(H == KSPLIT * STEPS * SPLITS * KS)
    m3: gl.constexpr = _split_layout(NW)
    dot_a: gl.constexpr = gl.DotOperandLayout(0, m3, 8)
    dot_b: gl.constexpr = gl.DotOperandLayout(1, m3, 8)
    N: gl.constexpr = 2 * D if ops.RATIO == 2 else D
    ks = task % KSPLIT
    cb = task // KSPLIT
    k0 = ks * (H // KSPLIT)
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
    wrow = ops.w + (cb * COLUMNS).to(gl.int64) * H
    # The split's weights load before the wait on the input.
    bs_ = ()
    for i in gl.static_range(STEPS):
        bs_ += (cdna4.buffer_load(wrow, bn * H + k0 + i * SPLITS * KS + bs * KS + bk),)
    flat3: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
    p_smem = gl.allocate_shared_memory(gl.float32, [SPLITS, 16, COLUMNS], flat3)
    pl: gl.constexpr = gl.BlockedLayout([1, 1, 4], [16, 4, 1], [1, NW, 1], [2, 1, 0])
    ol: gl.constexpr = gl.BlockedLayout([1, 1], [16, 4], [1, NW], [1, 0])
    if ENTRY:
        # The launch's entry writes the input (``entry.py``'s exa).
        entry.wait_input(mb, 0, H // entry.XA_COLUMNS)
    CACHE: gl.constexpr = ".cv" if ENTRY else ""
    xs, xstride = moe_input.x_rows(mb, ops.x, H)
    # With the input the last join's unnormalized y2 w (fold_plan) each
    # partial takes the row's rsqrt (the projection is linear).
    RSX: gl.constexpr = schedule.reads(mb.plan, STAGE, "rsx")
    RSXR: gl.constexpr = "rsxp" if schedule.token_parallel(mb.plan) else "rsx"
    mb.stamp(STAGE, trace.READY)
    for t in gl.static_range((R + 15) // 16):
        rows = t * 16 + am
        acc = gl.zeros([SPLITS, 16, COLUMNS], gl.float32, m3)
        for i in gl.static_range(STEPS):
            a = cdna4.buffer_load(
                xs,
                rows * xstride + k0 + i * SPLITS * KS + as_ * KS + ak,
                mask=(rows < R) & (ak < KS) & (as_ < SPLITS),
                other=0.0,
                cache=CACHE,
            )
            acc = cdna4.mfma(a, bs_[i], acc)
        if t > 0:
            gl.barrier()
        p_smem.store(acc)
        gl.barrier()
        p = p_smem.permute([1, 2, 0]).load(pl)
        even, odd = gl.split(gl.reshape(p, [16, COLUMNS, 2, 2]))
        s0, s2 = gl.split(even)
        s1, s3 = gl.split(odd)
        out = gl.convert_layout(((s0 + s1) + s2) + s3, ol)
        orow = t * 16 + gl.arange(0, 16, gl.SliceLayout(1, ol))[:, None]
        ocol = cb * COLUMNS + gl.arange(0, COLUMNS, gl.SliceLayout(0, ol))[None, :]
        if RSX:
            out = out * mb.poll(RSXR, mb.row_offset(gl.minimum(orow, R - 1))).to(
                gl.float32, bitcast=True
            )
        store_wt(ops.proj, (ks * R + orow) * N + ocol, out, mask=orow < R)
    mb.raise_flag("cpf", task)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _proj(ops, R: gl.constexpr, N: gl.constexpr, row, ch, mask=True):
    """Row ``row``'s projection at columns ``ch``: the sum of its K split
    planes (cpj's partials) in split order."""
    mask = (ch >= 0) & mask
    out = load_cv(ops.proj + row * N, ch, mask=mask, other=0.0)
    for k in gl.static_range(1, KSPLIT):
        out += load_cv(ops.proj + (k * R + row) * N, ch, mask=mask, other=0.0)
    return out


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
def _pack_global(ops, x, slot, g0=0):
    """Pack a global cache row.

    ``_pack_kernel``'s ``global`` row: 16-value groups, E4M3 scales of the
    floored amax over 6, E2M1 values. ``x`` holds the row's groups from
    ``g0``.
    """
    NW: gl.constexpr = gl.num_warps()
    NG: gl.constexpr = x.shape[0] // 16
    # A value pair a lane (a group's 8 pairs on 8 lanes): a lane divides
    # and encodes two values, not a group's 16.
    pl: gl.constexpr = gl.BlockedLayout([1, 1, 2], [8, 8, 1], [NW, 1, 1], [2, 1, 0])
    g = gl.convert_layout(gl.reshape(x, [NG, 8, 2]), pl)
    amax = gl.max(gl.max(gl.abs(g), axis=2), axis=1)
    scale = gl.div_rn(gl.maximum(amax, 6 * 2.0**-9), 6.0).to(gl.float8e4nv)
    sbyte = scale.to(gl.uint8, bitcast=True)
    y = gl.div_rn(g, scale.to(gl.float32)[:, None, None])
    lo, hi = gl.split(y)
    packed = (_e2m1(lo) | (_e2m1(hi) << 4)).to(gl.uint8)
    live = slot >= 0
    base = ops.glb + (gl.maximum(slot, 0) // PAGE) * ops.glb_page
    row = gl.maximum(slot, 0) % PAGE
    gs: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, pl))
    pg = g0 + gl.arange(0, NG, gs)[:, None]
    pj = gl.arange(0, 8, gl.SliceLayout(0, gl.SliceLayout(2, pl)))[None, :]
    store_wt(base + row * GLB_DATA, pg * 8 + pj, packed, mask=live)
    sg = g0 + gl.arange(0, NG, gs)
    store_wt(base + PAGE * GLB_DATA + row * GLB_SCALES, sg, sbyte, mask=live)


@gluon.jit
def _pack_index(ops, x, slot):
    """Pack an index cache row.

    ``_pack_kernel``'s ``index`` row: 32-value groups, UE8M0 exponents of
    the floored amax times the rounded 1 / 6, E2M1 values.
    """
    NW: gl.constexpr = gl.num_warps()
    # A value pair a lane (a group's 16 pairs on 16 lanes): a lane divides
    # and encodes two values, not a group's 32.
    pl: gl.constexpr = gl.BlockedLayout([1, 1, 2], [4, 16, 1], [NW, 1, 1], [2, 1, 0])
    g = gl.convert_layout(gl.reshape(x, [KD // 32, 16, 2]), pl)
    amax = gl.max(gl.max(gl.abs(g), axis=2), axis=1)
    raw = gl.maximum(amax, 6 * 2.0**-126) * (1.0 / 6.0)
    bits = raw.to(gl.int32, bitcast=True)
    exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(gl.int32)
    scale = (exponent << 23).to(gl.float32, bitcast=True)
    y = gl.div_rn(g, scale[:, None, None])
    lo, hi = gl.split(y)
    packed = (_e2m1(lo) | (_e2m1(hi) << 4)).to(gl.uint8)
    live = slot >= 0
    base = ops.idx + (gl.maximum(slot, 0) // PAGE) * ops.idx_page
    row = gl.maximum(slot, 0) % PAGE
    gs: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, pl))
    pg = gl.arange(0, KD // 32, gs)[:, None]
    pj = gl.arange(0, 16, gl.SliceLayout(0, gl.SliceLayout(2, pl)))[None, :]
    store_wt(base + row * IDX_DATA, pg * 16 + pj, packed, mask=live)
    sg = gl.arange(0, KD // 32, gs)
    store_wt(
        base + PAGE * IDX_DATA + row * IDX_SCALES, sg, exponent.to(gl.uint8), mask=live
    )


@gluon.jit
def cwr_stage(mb, task, ops, fops, STAGE: gl.constexpr):
    """Run task ``task`` of cwr: a row (:func:`_cwr_row`) or a slice of one
    (:func:`_cwr_slice`), as :func:`slices` gives."""
    if schedule.stage_tasks(mb.plan, "cwr") == schedule.rows(mb.plan):
        _cwr_row(mb, task, ops, fops, STAGE)
    else:
        _cwr_slice(mb, task, ops, fops, STAGE)


@gluon.jit
def _cwr_row(mb, row, ops, fops, STAGE: gl.constexpr):
    """Row ``row`` of a cwr of one task a row (:func:`cwr_stage`): its
    latent, global row and index key, written at its global slot."""
    mb.stamp(STAGE, trace.START)
    NW: gl.constexpr = gl.num_warps()
    N: gl.constexpr = 2 * D if ops.RATIO == 2 else D
    R: gl.constexpr = schedule.rows(mb.plan)
    T: gl.constexpr = N // COLUMNS * KSPLIT
    # What does not wait for cpj loads before the poll: the norms, the index
    # key's projection, the pair plan, the tail and the slot.
    cl: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    ch = gl.arange(0, D, cl)
    w = gl.load(ops.norm + ch).to(gl.float32)
    kl: gl.constexpr = gl.BlockedLayout([1, 8], [8, 8], [NW, 1], [1, 0])
    ko = gl.arange(0, KD, gl.SliceLayout(1, kl))
    kj = gl.arange(0, KD, gl.SliceLayout(0, kl))
    wks = ()
    for j0 in gl.static_range(0, D, KD):
        wks += (gl.load(ops.wk + ko[:, None] * D + j0 + kj[None, :]),)
    kc: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    kw = gl.load(ops.k_norm + gl.arange(0, KD, kc)).to(gl.float32)
    if ops.RATIO == 2:
        live = gl.load(ops.active + row) != 0
        prev = gl.load(ops.previous + row)
        slot = gl.load(ops.read_slots + row)
        in_cur = live & (prev >= 0) & (prev < R)
        in_tail = live & (prev < 0) & (slot >= 2) & (slot < ops.tail_pages * 2)
        pr = gl.maximum(prev, 0)
        toff = (
            gl.maximum(slot, 0) // 2 * ops.tail_page
            + gl.maximum(slot, 0) % 2 * ops.tail_row
            + ch
        )
        tail_c = gl.load(ops.tail + toff, mask=in_tail, other=0.0)
        tail_s = gl.load(ops.tail + toff + ops.tail_kind, mask=in_tail, other=0.0)
        position = gl.load(ops.pair_positions + row)
        request = gl.load(ops.pair_requests + row)
    else:
        position = gl.load(ops.positions + row)
        request = gl.load(ops.requests + row)
    slot = _slot(ops, position.to(gl.int64), request.to(gl.int64))
    lanes: gl.constexpr = mailbox.lane_layout(NW)
    mb.poll_flags("cpf", gl.minimum(gl.arange(0, 64 * NW, lanes), T - 1))
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    if ops.RATIO == 2:
        old_c = _proj(ops, R, N, pr, ch, in_cur)
        old_s = _proj(ops, R, N, pr, D + ch, in_cur)
        old_c = gl.where(in_cur, old_c, tail_c)
        old_s = gl.where(in_cur, old_s, tail_s)
        cur = _proj(ops, R, N, row, ch, live)
        sc = _proj(ops, R, N, row, D + ch, live)
        m = gl.maximum(old_s, sc)
        oe = gl.exp(old_s - m)
        ne = gl.exp(sc - m)
        den = oe + ne
        pooled = arithmetic_fence(old_c * gl.div_rn(oe, den)) + arithmetic_fence(
            cur * gl.div_rn(ne, den)
        )
        pooled = gl.where(live, pooled, 0.0).to(gl.bfloat16).to(gl.float32)
        latent = _rms(pooled, w, ops.EPS, D).to(gl.bfloat16).to(gl.float32)
    else:
        x = _proj(ops, R, N, row, ch).to(gl.bfloat16).to(gl.float32)
        latent = _rms(x, w, ops.EPS, D).to(gl.bfloat16).to(gl.float32)
    cs = fops.cos_sin + gl.maximum(position, 0) * 64
    _pack_global(ops, _rope(latent, cs, D - 64), slot)
    mb.stamp(STAGE, trace.COMPUTED)
    # The index key: wk, its norm and RoPE.
    acc = gl.zeros([KD], gl.float32, gl.SliceLayout(1, kl))
    lsm: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    l_smem = gl.allocate_shared_memory(gl.float32, [D], lsm)
    l_smem.store(latent)
    gl.barrier()
    for i in gl.static_range(D // KD):
        lj = l_smem.slice(i * KD, KD).load(gl.SliceLayout(0, kl))
        acc += gl.sum(wks[i].to(gl.float32) * lj[None, :], axis=1)
    key = gl.convert_layout(acc, kc).to(gl.bfloat16).to(gl.float32)
    key = _rms(key, kw, ops.K_EPS, KD).to(gl.bfloat16).to(gl.float32)
    _pack_index(ops, _rope(key, cs, KD - 64), slot)
    mb.raise_flag("cwf", mb.row_offset(row))
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _cwr_slice(mb, task, ops, fops, STAGE: gl.constexpr):
    """Write a slice of a row's compressed global row and index key.

    Task ``task`` of cwr: latent channels ``64 p ..`` (slice ``p = task %
    SLICES``) of row ``task // SLICES``, pooled, normed with the row's sum
    of squares (the slices' partials in "css") and packed to the row's
    global slot, and their part of the index key to "ckp". Slice 0 sums the
    parts in slice order, writes the index key and raises the row's flag
    (each slice's global values land before its part).
    """
    mb.stamp(STAGE, trace.START)
    NW: gl.constexpr = gl.num_warps()
    N: gl.constexpr = 2 * D if ops.RATIO == 2 else D
    R: gl.constexpr = schedule.rows(mb.plan)
    T: gl.constexpr = N // COLUMNS * KSPLIT
    SC: gl.constexpr = D // SLICES
    row = task // SLICES
    p = task % SLICES
    mbr = mb.row(row)
    # What does not wait for cpj loads before the poll: the norms, the index
    # key's projection, the pair plan, the tail and the slot.
    cl: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    ch = p * SC + gl.arange(0, SC, cl)
    w = gl.load(ops.norm + ch).to(gl.float32)
    kl: gl.constexpr = gl.BlockedLayout([1, 8], [8, 8], [NW, 1], [1, 0])
    ko = gl.arange(0, KD, gl.SliceLayout(1, kl))
    kj = gl.arange(0, SC, gl.SliceLayout(0, kl))
    wks = gl.load(ops.wk + ko[:, None] * D + p * SC + kj[None, :])
    kc: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    kw = gl.load(ops.k_norm + gl.arange(0, KD, kc)).to(gl.float32)
    if ops.RATIO == 2:
        live = gl.load(ops.active + row) != 0
        prev = gl.load(ops.previous + row)
        slot = gl.load(ops.read_slots + row)
        in_cur = live & (prev >= 0) & (prev < R)
        in_tail = live & (prev < 0) & (slot >= 2) & (slot < ops.tail_pages * 2)
        pr = gl.maximum(prev, 0)
        toff = (
            gl.maximum(slot, 0) // 2 * ops.tail_page
            + gl.maximum(slot, 0) % 2 * ops.tail_row
            + ch
        )
        tail_c = gl.load(ops.tail + toff, mask=in_tail, other=0.0)
        tail_s = gl.load(ops.tail + toff + ops.tail_kind, mask=in_tail, other=0.0)
        position = gl.load(ops.pair_positions + row)
        request = gl.load(ops.pair_requests + row)
    else:
        position = gl.load(ops.positions + row)
        request = gl.load(ops.requests + row)
    slot = _slot(ops, position.to(gl.int64), request.to(gl.int64))
    lanes: gl.constexpr = mailbox.lane_layout(NW)
    mb.poll_flags("cpf", gl.minimum(gl.arange(0, 64 * NW, lanes), T - 1))
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    if ops.RATIO == 2:
        old_c = _proj(ops, R, N, pr, ch, in_cur)
        old_s = _proj(ops, R, N, pr, D + ch, in_cur)
        old_c = gl.where(in_cur, old_c, tail_c)
        old_s = gl.where(in_cur, old_s, tail_s)
        cur = _proj(ops, R, N, row, ch, live)
        sc = _proj(ops, R, N, row, D + ch, live)
        m = gl.maximum(old_s, sc)
        oe = gl.exp(old_s - m)
        ne = gl.exp(sc - m)
        den = oe + ne
        pooled = arithmetic_fence(old_c * gl.div_rn(oe, den)) + arithmetic_fence(
            cur * gl.div_rn(ne, den)
        )
        x = gl.where(live, pooled, 0.0).to(gl.bfloat16).to(gl.float32)
    else:
        x = _proj(ops, R, N, row, ch).to(gl.bfloat16).to(gl.float32)
    # _rms over the row: the slices' sums of squares.
    one = gl.arange(0, 1, cl)
    mbr.put("css", p + one, gl.zeros([1], gl.float32, cl) + gl.sum(x * x, axis=0))
    ss = mbr.poll("css", gl.arange(0, SLICES, cl)).to(gl.float32, bitcast=True)
    x = x * gl.rsqrt(gl.sum(ss, axis=0) / D + ops.EPS)
    latent = (x * w).to(gl.bfloat16).to(gl.float32)
    cs = fops.cos_sin + gl.maximum(position, 0) * 64
    # The RoPE dims (D - 64 ..) are the last slice's.
    roped = gl.where(p == SLICES - 1, _rope(latent, cs, 0), latent)
    _pack_global(ops, roped, slot, p * (SC // 16))
    mb.stamp(STAGE, trace.COMPUTED)
    # The slice's part of the index key (wk's columns of its channels).
    lj = gl.convert_layout(latent, gl.SliceLayout(0, kl))
    part = gl.convert_layout(gl.sum(wks.to(gl.float32) * lj[None, :], axis=1), kc)
    release_wait_vmem()
    mbr.put("ckp", p * KD + gl.arange(0, KD, kc), part)
    if p == 0:
        pl: gl.constexpr = gl.BlockedLayout([1, 1], [1, 64], [1, NW], [1, 0])
        pi = gl.arange(0, SLICES, gl.SliceLayout(1, pl))[:, None] * KD
        pk = gl.arange(0, KD, gl.SliceLayout(0, pl))[None, :]
        parts = mbr.poll("ckp", pi + pk).to(gl.float32, bitcast=True)
        acc = gl.sum(parts, axis=0)
        key = gl.convert_layout(acc, kc).to(gl.bfloat16).to(gl.float32)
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
    R: gl.constexpr = schedule.rows(mb.plan)
    content = _proj(ops, R, 2 * D, row, ch)
    scores = _proj(ops, R, 2 * D, row, D + ch)
    gl.store(base, content, mask=live)
    gl.store(base + ops.tail_kind, scores, mask=live)
    mb.stamp(STAGE, trace.END)
