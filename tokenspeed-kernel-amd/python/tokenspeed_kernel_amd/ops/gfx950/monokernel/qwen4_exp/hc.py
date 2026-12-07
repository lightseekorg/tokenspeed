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

"""Hyper-connection mixer stages (TokenSpeed ``GatedResidualSimple.mix``).

The residual is 4 streams of ``HIDDEN`` values. A mixer turns them into one
sublayer input and 4 inject logits, as TokenSpeed's two-launch mix does:

* ``y_b = bf16(h_b * rsqrt(mean(h_b**2) + eps) * (1 + w_b))`` (Gemma norm per
  stream).
* ``down = bf16(silu(bf16(y @ W_down.T)))`` (``LOWRANK`` values),
  ``inject = y @ W_inj.T``.
* ``mixed = bf16(mean_b(sigmoid(bf16(down @ W_up_b.T)) * y_b))``.

TokenSpeed folds the ``1 / 4`` projection scale into ``W_down`` and ``W_inj``.
The weights are BF16, read in place (``bf16.py``).

Two stages run it:

The plan's dimensions (``dims.Dims``) give the widths: ``HIDDEN`` values a
stream, ``LOWRANK`` low-rank values, ``GROUPS = HIDDEN / 32`` groups of 32
values a stream (Qwen3.8-Flash-Next: 2560, 320, 80; Qwen4-35B-A3B: 2048, 256,
64).

* reduce (A1 / M1), ``LOWRANK / 4 + 8 rows`` tasks. Task ``4 p + b`` runs
  low-rank outputs ``16 p .. 16 p + 15`` over stream ``b`` for every row: one
  16-row block of ``W_down`` over one stream's K (``2 HIDDEN`` bytes a row).
  It publishes the FP32 partial sums. Each weight byte is thus read once for
  all rows. Task ``LOWRANK / 4 + 8 q + 4 h + r`` publishes row ``q``'s
  partial inject logit ``r`` over stream half ``h``. Consumers add the
  partials.
* mix (A2 / M2), ``GROUPS`` tasks. Task ``t`` runs the up projection of
  columns ``32 t .. 32 t + 31`` of every stream (8 blocks, one per wave).
  The task publishes that slice of ``mixed`` as BF16 (for the BF16
  projections) and, for the MLP mixer, as MXFP4 (for the experts).

Every reduce task normalizes the streams that it reads by itself (the norm is
per stream). The tasks of block 0 also publish each stream's inverse RMS for
the mix stage. The mix stage needs only its own columns of the streams. A
stream is a ``[GP, 32]`` tile (``GP``: ``GROUPS`` rounded up to a power of
two) with the groups past ``GROUPS`` masked. Thus a normalized stream sits in
LDS as ``GP`` k-iterations of 32 values, ``GROUPS`` of them used, which the
GEMV reads in place.

The streams come from global memory or from a mailbox region of BF16 pairs.
The attention mixer reads global memory: the previous launch wrote the
streams. The MLP mixer reads a mailbox: the output projection's combine
publishes the streams. ``SRC`` names the region, or is ``""`` for global
memory.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import aggregate, gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.monokernel import (
    bf16,
    mailbox,
    mx,
    schedule,
    trace,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage
from tokenspeed_kernel_amd.ops.gfx950.monokernel.qwen4_exp import dims as _dims
from tokenspeed_kernel_amd.ops.gfx950.monokernel.qwen4_exp.dims import EPS

INJ_TASKS = gl.constexpr(8)  # per row: 4 inject rows x 2 stream halves
# LDS slots of the up projection's k-iterations (Dims.up_kits, at most 16):
# wave w of the mix stage's low-rank poll holds slots 2 w and 2 w + 1.
UP_KP = gl.constexpr(16)


def regions(prefix: str, mxfp4: bool, dims: _dims.Dims) -> tuple[tuple[str, int], ...]:
    """The mailbox regions of the mixer whose region names have the prefix
    ``prefix`` ("a_" attention, "m_" MLP, "f_" final). With ``mxfp4``, the
    mixer also publishes ``mixed`` as MXFP4."""
    names = (
        ("lr", 4 * dims.lowrank),  # y_b @ W_down[:, stream b].T (f32), [4, LOWRANK]
        ("inj", 8),  # inject logits over each stream half (f32), [2, 4]
        ("inv", 4),  # inverse RMS of each stream (f32)
        ("xbf", dims.hidden // 2),  # BF16 pairs of the mixed row
    )
    if mxfp4:
        # The mixed row as MXFP4, for a mixer whose sublayer quantizes its
        # input: its words and its exponents.
        names += (("x4", dims.hidden // 8), ("xe", dims.hidden // 32))
    return tuple((prefix + name, pairs) for name, pairs in names)


def stages(
    prefix: str,
    bases: dict[str, int],
    rows: int,
    reads: tuple[str, ...],
    mxfp4: bool,
    dims: _dims.Dims,
) -> tuple[Stage, ...]:
    """The reduce and mix stages of the mixer whose region names have the
    prefix ``prefix``. ``bases`` names and places the stages (reduce first).
    ``reads`` is the mailbox region of the mixer's input streams, if any.
    With ``mxfp4``, the mix stage also publishes ``mixed`` as MXFP4."""
    if len(bases) != 2:
        raise ValueError(f"a mixer has a reduce and a mix stage, got {tuple(bases)}")
    (reduce_name, reduce_base), (mix_name, mix_base) = bases.items()
    quantized = (prefix + "x4", prefix + "xe") if mxfp4 else ()
    return (
        Stage(
            reduce_name,
            dims.lowrank_tasks + int(INJ_TASKS) * rows,
            reduce_base,
            reads=reads,
            writes=(prefix + "lr", prefix + "inj", prefix + "inv"),
        ),
        Stage(
            mix_name,
            dims.mix_tasks,
            mix_base,
            reads=(prefix + "lr", prefix + "inv") + reads,
            writes=(prefix + "xbf",) + quantized,
        ),
    )


@aggregate
class Streams:
    """A launch's input streams: BF16 ``[rows, ...]`` at ``ptr`` with the
    streams ``stride`` elements apart (see :meth:`element`), or mailbox
    region ``src`` (``""``: global memory). ``hidden`` is a stream's width
    (``Dims.hidden``)."""

    ptr: gl.tensor | gl.constexpr
    stride: gl.tensor | gl.constexpr
    src: gl.constexpr
    hidden: gl.constexpr

    @gluon.jit
    def element(self, r, e):
        """Address of element ``e`` (of ``4 * hidden``) of row ``r``. Rows
        are ``3 * stride + hidden`` elements apart: ``4 * hidden`` for four
        streams, ``hidden`` for one row that stands for all four (stride 0:
        the first layer's input, an embedding)."""
        return self.row_ptr(r) + self.offset(e)

    @gluon.jit
    def row_ptr(self, r):
        """Address of row ``r``'s element 0."""
        return self.ptr + r * (3 * self.stride + self.hidden)

    @gluon.jit
    def offset(self, e):
        """Offset of element ``e`` from its row's element 0."""
        return (e // self.hidden) * self.stride + e % self.hidden

    @gluon.jit
    def row(self, r):
        """These streams as seen by row ``r`` (its row 0)."""
        return Streams(self.element(r, 0), self.stride, self.src, self.hidden)


@aggregate
class Mixer:
    """One mixer's weights (``weights.MixerWeights``)."""

    norm_w: gl.tensor  # raw Gemma norm weight [4 * HIDDEN] (BF16)
    w_down: gl.tensor  # W_down / 4, BF16 [LOWRANK, 4 * HIDDEN] (weights.bf16_tiles)
    w_inj: gl.tensor  # W_inj / 4, BF16 [4, 4 * HIDDEN]
    w_up: gl.tensor  # W_up, BF16 [4 * HIDDEN, LOWRANK] (weights.bf16_tiles)


@gluon.constexpr_function
def stream_layout(num_warps, GP):
    """``[streams, GP, 32]`` (``GP`` groups of 32 values, a power of two):
    the groups over lanes and waves, 4 lanes per 32-value group (8
    consecutive values a lane) at 128 groups, more lanes per group for fewer
    groups."""
    rows = max(1, GP // num_warps)
    lanes = min(rows, 16)
    return gl.BlockedLayout(
        [1, rows // lanes, 32 // (64 // lanes)],
        [1, lanes, 64 // lanes],
        [1, num_warps, 1],
        [2, 1, 0],
    )


@gluon.constexpr_function
def _pair_layout(num_warps, GP):
    """:func:`stream_layout` of ``[streams, GP, 16]`` BF16 pairs."""
    rows = max(1, GP // num_warps)
    lanes = min(rows, 16)
    return gl.BlockedLayout(
        [1, rows // lanes, 16 // (64 // lanes)],
        [1, lanes, 64 // lanes],
        [1, num_warps, 1],
        [2, 1, 0],
    )


@gluon.jit
def _stream_index(first, NS: gl.constexpr, PLAN: gl.constexpr):
    """Element indices ``[NS, GP, 32]`` of ``NS`` streams from stream element
    ``first`` (groups past ``GROUPS`` clamped to a valid group), and the
    group mask."""
    D: gl.constexpr = schedule.dims(PLAN)
    HIDDEN: gl.constexpr = D.hidden
    GROUPS: gl.constexpr = D.groups
    GP: gl.constexpr = D.group_slots
    layout: gl.constexpr = stream_layout(gl.num_warps(), GP)
    s = gl.arange(0, NS, gl.SliceLayout(1, gl.SliceLayout(2, layout)))
    g = gl.arange(0, GP, gl.SliceLayout(0, gl.SliceLayout(2, layout)))
    j = gl.arange(0, 32, gl.SliceLayout(0, gl.SliceLayout(1, layout)))
    g_valid = gl.minimum(g, GROUPS - 1)
    k = (
        first
        + s[:, None, None] * HIDDEN
        + g_valid[None, :, None] * 32
        + j[None, None, :]
    )
    return k, (g < GROUPS)[None, :, None]


@gluon.jit
def _load_streams(ptr, first, NS: gl.constexpr, PLAN: gl.constexpr):
    """BF16 ``[NS, GP, 32]`` streams of ``[4 * HIDDEN]`` values at ``ptr``
    from element ``first``."""
    k, valid = _stream_index(first, NS, PLAN)
    return gl.load(ptr + k, mask=valid, other=0.0)


@gluon.jit
def _load_row_streams(streams, r, first, NS: gl.constexpr, PLAN: gl.constexpr):
    """:func:`_load_streams` of row ``r`` of ``streams``."""
    HIDDEN: gl.constexpr = schedule.dims(PLAN).hidden
    k, valid = _stream_index(first, NS, PLAN)
    # The code adds the terms to the pointer one by one. This order compiles
    # to a faster QSA layer (by about 0.4 us) than the order of Streams.element.
    return gl.load(
        streams.row_ptr(r) + (k // HIDDEN) * streams.stride + k % HIDDEN,
        mask=valid,
        other=0.0,
    )


@gluon.jit
def _reduce_down(mb, task, streams, mixer, P: gl.constexpr, STAGE: gl.constexpr):
    """A low-rank task of :func:`reduce_stage`, for every row."""
    D: gl.constexpr = schedule.dims(mb.plan)
    HIDDEN: gl.constexpr = D.hidden
    WIDTH: gl.constexpr = D.width
    GROUPS: gl.constexpr = D.groups
    R: gl.constexpr = schedule.rows(mb.plan)
    block = task // 4
    stream = task % 4
    first = stream * HIDDEN
    # Global streams load first and the weights load right after. The norm
    # then waits for the streams only (vmcnt counts loads in issue order).
    h_raw = ()
    if streams.src == "":
        for r in gl.static_range(R):
            h_raw += (_load_row_streams(streams, r, first, 1, mb.plan),)
    w_raw = _load_streams(mixer.norm_w, first, 1, mb.plan)
    tiles = bf16.load_weight_tiles(
        mixer.w_down,
        nb0=block,
        K=WIDTH,
        kit0=stream * GROUPS,
        KITS=GROUPS,
        SPLIT=8,
        NW=1,
        GROUP=1,
        GROUP_STRIDE=0,
    )
    gl.amd.hint.sched_barrier()
    # The rows in passes on the same weight tiles (bf16.PASS_ROWS).
    for p in gl.static_range(bf16.row_passes(mb.plan)):
        _reduce_down_rows(
            bf16.pass_mailbox(mb, p),
            h_raw,
            p * bf16.PASS_ROWS,
            w_raw,
            tiles,
            block,
            stream,
            streams.src,
            P,
            STAGE,
            p == 0,
            p == bf16.row_passes(mb.plan) - 1,
        )


@gluon.jit
def _reduce_down_rows(
    mb,
    h_raw,
    FIRST: gl.constexpr,
    w_raw,
    tiles,
    block,
    stream,
    SRC: gl.constexpr,
    P: gl.constexpr,
    STAGE: gl.constexpr,
    HEAD: gl.constexpr,
    LAST: gl.constexpr,
):
    """The rows of one pass of :func:`_reduce_down`: ``mb`` is the pass's
    mailbox, whose row 0 is the launch's row ``FIRST`` (``h_raw`` holds the
    launch's rows). ``HEAD`` / ``LAST``: the launch's first / last pass,
    which stamp the stage's trace points."""
    D: gl.constexpr = schedule.dims(mb.plan)
    HIDDEN: gl.constexpr = D.hidden
    LOWRANK: gl.constexpr = D.lowrank
    DOWN_KP: gl.constexpr = D.group_slots  # a stream's k-iterations in LDS
    R: gl.constexpr = schedule.rows(mb.plan)
    RP: gl.constexpr = triton.next_power_of_2(R)
    first = stream * HIDDEN
    x_smem = gl.allocate_shared_memory(
        gl.bfloat16,
        [RP, DOWN_KP, 32],
        mx._padded_rows([RP, DOWN_KP, 32], DOWN_KP * 32, 16),
    )
    xs = _stream_rows(mb, h_raw, FIRST, SRC, first, 1, R)
    if HEAD:
        mb.stamp(STAGE, trace.READY)
    invs = _inverse_rms_rows(xs, HIDDEN)
    for r in gl.static_range(R):
        inv = invs[r]
        y = xs[r] * inv[:, None, None] * (1.0 + w_raw.to(gl.float32))
        y = y.to(gl.bfloat16).to(gl.float32)
        if block == 0:
            one = gl.arange(0, 1, inv.type.layout)
            mb.row(r).put(P + "inv", stream + one, inv)
        x_smem.slice(r, 1, 0).store(y.to(gl.bfloat16))
    gl.barrier()
    out = bf16.gemv(x_smem, tiles, FIRST=0, ROWS=R)
    if LAST:
        mb.stamp(STAGE, trace.COMPUTED)
    ro = gl.arange(0, out.shape[0], gl.SliceLayout(1, out.type.layout))
    c = gl.arange(0, 16, gl.SliceLayout(0, out.type.layout))
    mb.put(
        P + "lr",
        mb.row_offset(ro)[:, None] + (stream * LOWRANK + block * 16 + c)[None, :],
        out,
        mask=(ro < R)[:, None],
    )


@gluon.jit
def _reduce_inject(mb, task, streams, mixer, P: gl.constexpr, STAGE: gl.constexpr):
    """An inject task of :func:`reduce_stage`: one row."""
    D: gl.constexpr = schedule.dims(mb.plan)
    HIDDEN: gl.constexpr = D.hidden
    WIDTH: gl.constexpr = D.width
    DOWN_TASKS: gl.constexpr = D.lowrank_tasks
    # One row per inject task: the rows' norms run on their own
    # CTAs, not one after another.
    req, local = (task - DOWN_TASKS) // INJ_TASKS, (task - DOWN_TASKS) % INJ_TASKS
    half = local // 4
    row = local % 4
    first = half * (2 * HIDDEN)
    h_raw = ()
    if streams.src == "":
        h_raw = (_load_row_streams(streams, req, first, 2, mb.plan),)
    w_raw = _load_streams(mixer.norm_w, first, 2, mb.plan)
    wi_raw = _load_streams(mixer.w_inj + row * WIDTH, first, 2, mb.plan)
    gl.amd.hint.sched_barrier()
    xs = _stream_rows(mb.row(req), h_raw, 0, streams.src, first, 2, 1)
    mb.stamp(STAGE, trace.READY)
    y, _ = _normalize(xs[0], w_raw, HIDDEN)
    logit = gl.sum(gl.sum(gl.sum(y * wi_raw.to(gl.float32), axis=2), axis=1), axis=0)
    _put_scalar(mb.row(req), P + "inj", half * 4 + row, logit)
    mb.stamp(STAGE, trace.COMPUTED)


@gluon.jit
def _stream_rows(
    mb,
    h_raw,
    FIRST: gl.constexpr,
    SRC: gl.constexpr,
    first,
    NS: gl.constexpr,
    R: gl.constexpr,
):
    """FP32 ``[NS, GP, 32]`` streams from element ``first`` of each of the
    ``R`` rows of ``mb``: the global streams already loaded in ``h_raw``
    (from its entry ``FIRST``), or polled from mailbox ``SRC`` (one poll per
    BF16 pair, the rows in shared round trips)."""
    D: gl.constexpr = schedule.dims(mb.plan)
    HIDDEN: gl.constexpr = D.hidden
    GROUPS: gl.constexpr = D.groups
    GP: gl.constexpr = D.group_slots
    xs = ()
    if SRC == "":
        for r in gl.static_range(R):
            xs += (h_raw[FIRST + r].to(gl.float32),)
    else:
        pl: gl.constexpr = _pair_layout(gl.num_warps(), GP)
        s = gl.arange(0, NS, gl.SliceLayout(1, gl.SliceLayout(2, pl)))
        g = gl.arange(0, GP, gl.SliceLayout(0, gl.SliceLayout(2, pl)))
        j = gl.arange(0, 16, gl.SliceLayout(0, gl.SliceLayout(1, pl)))
        pair = (
            first // 2
            + s[:, None, None] * (HIDDEN // 2)
            + gl.minimum(g, GROUPS - 1)[None, :, None] * 16
            + j[None, None, :]
        )
        words = mb.poll_rows((SRC,), (pair,), R)
        _, valid = _stream_index(first, NS, mb.plan)
        for r in gl.static_range(R):
            lo = (words[r][0] << 16).to(gl.float32, bitcast=True)
            hi = (words[r][0] & -65536).to(gl.float32, bitcast=True)
            x = gl.reshape(gl.join(lo, hi), [NS, GP, 32])
            x = gl.convert_layout(x, stream_layout(gl.num_warps(), GP))
            xs += (gl.where(valid, x, 0.0),)
    return xs


@gluon.jit
def _inverse_rms_rows(xs, HIDDEN: gl.constexpr):
    """The per-stream inverse RMS of each of the streams ``xs`` (a tuple of
    rows of ``HIDDEN`` values), as :func:`_normalize` computes it. Up to 4
    rows share one reduction across waves; more rows take one such
    reduction per 4."""
    R: gl.constexpr = len(xs)
    invs = ()
    for q in gl.static_range((R + 3) // 4):
        invs += _inverse_rms_quad(xs, 4 * q, _quad_rows(R, q), HIDDEN)
    return invs


@gluon.constexpr_function
def _quad_rows(rows, q):
    """Rows of group ``q`` of 4 rows of ``rows``."""
    return min(4, rows - 4 * q)


@gluon.jit
def _inverse_rms_quad(xs, FIRST: gl.constexpr, N: gl.constexpr, HIDDEN: gl.constexpr):
    """:func:`_inverse_rms_rows` of rows ``FIRST .. FIRST + N - 1`` (``N``
    at most 4) of ``xs``, in one reduction across waves."""
    sq = ()
    for r in gl.static_range(N):
        sq += (gl.sum(xs[FIRST + r] * xs[FIRST + r], axis=2),)
    if N == 1:
        sums = (gl.sum(sq[0], axis=1),)
    elif N == 2:
        sums = gl.reduce(sq, 1, _add2)
    elif N == 3:
        sums = gl.reduce(sq, 1, _add3)
    else:
        sums = gl.reduce(sq, 1, _add4)
    invs = ()
    for r in gl.static_range(N):
        invs += (gl.rsqrt(sums[r] * (1.0 / HIDDEN) + EPS),)
    return invs


@gluon.jit
def _add2(a0, a1, b0, b1):
    return a0 + b0, a1 + b1


@gluon.jit
def _add3(a0, a1, a2, b0, b1, b2):
    return a0 + b0, a1 + b1, a2 + b2


@gluon.jit
def _add4(a0, a1, a2, a3, b0, b1, b2, b3):
    return a0 + b0, a1 + b1, a2 + b2, a3 + b3


@gluon.jit
def _normalize(x, w_raw, HIDDEN: gl.constexpr):
    """``(y, inv)``: BF16-rounded normalized streams and per-stream inverse RMS."""
    inv = gl.rsqrt(gl.sum(gl.sum(x * x, axis=2), axis=1) * (1.0 / HIDDEN) + EPS)
    y = x * inv[:, None, None] * (1.0 + w_raw.to(gl.float32))
    return y.to(gl.bfloat16).to(gl.float32), inv


@gluon.jit
def _put_scalar(mb, region: gl.constexpr, index, value):
    layout: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    one = gl.arange(0, 1, layout)
    mb.put(region, index + one, gl.full([1], 0.0, gl.float32, layout) + value)


@gluon.jit
def reduce_stage(mb, task, streams, mixer, P: gl.constexpr, STAGE: gl.constexpr):
    """A1 / M1 task ``task`` of the mixer whose region names have the prefix ``P``,
    for every row of the launch.

    Args:
        mb: The launch's :class:`Mailbox`.
        streams: The mixer's input :class:`Streams`.
        mixer: The mixer's :class:`Mixer` weights.
        P: Region name prefix of the mixer.
        STAGE: Plan name of this stage (for tracing).
    """
    DOWN_TASKS: gl.constexpr = schedule.dims(mb.plan).lowrank_tasks
    mb.stamp(STAGE, trace.START)
    if task < DOWN_TASKS:
        _reduce_down(mb, task, streams, mixer, P, STAGE)
    else:
        _reduce_inject(mb, task, streams, mixer, P, STAGE)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def mix_stage(
    mb,
    task,
    streams,
    mixer,
    P: gl.constexpr,
    out,
    MXFP4: gl.constexpr,
    STAGE: gl.constexpr,
):
    """A2 / M2 task ``task``: columns ``32 task ..`` of ``mixed``, for every
    row of the launch.

    Args:
        streams, mixer, P: As :func:`reduce_stage`.
        out: ``None``, or a BF16 ``[rows, HIDDEN]`` tensor that also receives
            ``mixed`` (the model's final mixer feeds the LM head).
        MXFP4: Whether to publish ``mixed`` as MXFP4 too (the mixer's
            ``stages(mxfp4=True)``).
    """
    D: gl.constexpr = schedule.dims(mb.plan)
    HIDDEN: gl.constexpr = D.hidden
    UP_KITS: gl.constexpr = D.up_kits
    gl.static_assert(UP_KITS <= UP_KP)
    PASSES: gl.constexpr = bf16.row_passes(mb.plan)
    mb.stamp(STAGE, trace.START)
    # Wave v = 2 b + half reads block b * HIDDEN / 16 + 2 task + half. Thus
    # result column n = 32 b + c is column 32 task + c of stream b. The
    # epilogue runs in the GEMV result layout, 4 columns per lane.
    tiles = bf16.load_weight_tiles(
        mixer.w_up,
        nb0=task * 2,
        K=D.lowrank,
        kit0=0,
        KITS=UP_KITS,
        SPLIT=1,
        NW=8,
        GROUP=2,
        GROUP_STRIDE=HIDDEN // 16,
    )
    # The rows in passes on the same weight tiles (bf16.PASS_ROWS).
    for p in gl.static_range(PASSES):
        _mix_rows(
            bf16.pass_mailbox(mb, p),
            task,
            streams.row(p * bf16.PASS_ROWS),
            mixer,
            tiles,
            P,
            _rows_from(out, p * bf16.PASS_ROWS * HIDDEN),
            MXFP4,
            STAGE,
            p == 0,
            p == PASSES - 1,
        )
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _rows_from(out, offset: gl.constexpr):
    """``out`` from element ``offset`` on (``None`` stays ``None``)."""
    if out is None:
        rows = out
    else:
        rows = out + offset
    return rows


@gluon.jit
def _mix_rows(
    mb,
    task,
    streams,
    mixer,
    tiles,
    P: gl.constexpr,
    out,
    MXFP4: gl.constexpr,
    STAGE: gl.constexpr,
    HEAD: gl.constexpr,
    LAST: gl.constexpr,
):
    """The rows of one pass of :func:`mix_stage` on its loaded ``tiles``:
    ``mb``, ``streams`` and ``out`` are the pass's (its first row is their
    row 0). ``HEAD`` / ``LAST``: the launch's first / last pass, which stamp
    the stage's trace points."""
    SRC: gl.constexpr = streams.src
    D: gl.constexpr = schedule.dims(mb.plan)
    HIDDEN: gl.constexpr = D.hidden
    LOWRANK: gl.constexpr = D.lowrank
    UP_KITS: gl.constexpr = D.up_kits
    R: gl.constexpr = schedule.rows(mb.plan)
    RP: gl.constexpr = triton.next_power_of_2(R)
    el: gl.constexpr = bf16.gemv_template(1, 8, RP).type.layout
    r = gl.arange(0, RP, gl.SliceLayout(1, el))
    n = gl.arange(0, 128, gl.SliceLayout(0, el))
    col = (n // 32) * HIDDEN + task * 32 + n % 32
    w_col = gl.load(mixer.norm_w + col).to(gl.float32)[None, :]
    row_ok = (r < R)[:, None]
    if SRC == "":
        h_col = gl.load(
            streams.element(r[:, None], col[None, :]),
            mask=row_ok,
            other=0.0,
        ).to(gl.float32)
    gl.amd.hint.sched_barrier()

    # One poll for every row reads the 4 stream partials of the 320 low-rank
    # sums as [rows, 4, 16 groups, 32]. It also reads the streams' inverse
    # RMS (per column). For streams in a mailbox, it also reads the task's
    # stream columns.
    ql: gl.constexpr = _lowrank_layout(gl.num_warps())
    rq = gl.arange(0, RP, gl.SliceLayout(1, gl.SliceLayout(2, gl.SliceLayout(3, ql))))
    b = gl.arange(0, 4, gl.SliceLayout(0, gl.SliceLayout(2, gl.SliceLayout(3, ql))))
    g = gl.arange(0, 16, gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(3, ql))))
    j = gl.arange(0, 32, gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(2, ql))))
    lowrank = (
        mb.row_offset(rq)[:, None, None, None]
        + (b * LOWRANK)[None, :, None, None]
        + (gl.minimum(g, UP_KITS - 1) * 32)[None, None, :, None]
        + j[None, None, None, :]
    )
    columns = mb.row_offset(r)[:, None]
    indices = (lowrank, columns + (n // 32)[None, :])
    if SRC != "":
        indices = indices + (columns + (col // 2)[None, :],)
    if R > 1:
        # The inverse RMS and the streams are published early: poll them
        # while the low-rank tasks still run. With several rows, 80 CTAs that
        # poll every low-rank pair from the start flood the memory path that
        # the reduce tasks use. One wave first spins on the last pair that
        # each low-rank task publishes.
        if SRC != "":
            early = mb.poll_many((P + "inv", SRC), (indices[1], indices[2]))
        else:
            early = mb.poll_many((P + "inv",), (indices[1],))
        lanes = gl.arange(0, 64 * gl.num_warps(), mailbox.lane_layout(gl.num_warps()))
        mb.row(R - 1).pre_poll(
            P + "lr",
            (lanes % 4) * LOWRANK + gl.minimum(lanes // 4, LOWRANK // 16 - 1) * 16 + 15,
        )
        # Wave w holds groups 2 w and 2 w + 1 (_lowrank_layout). Groups past
        # UP_KITS repeat the last one, and the mix masks them after the
        # SiLU. Thus only the waves with real groups poll: the other waves
        # would load 3 / 8 of the pairs again.
        gl.static_assert(2 * gl.num_warps() == 16, "one copy of the 16 groups")
        lr_waves = (lanes // 64 < (UP_KITS + 1) // 2).to(gl.int32)
        polled = (mb.poll_waves(P + "lr", indices[0], lr_waves),) + early
    else:
        polled = mb.poll_many(_mix_regions(P, SRC), indices)
    if SRC != "":
        h_col = mx.bf16_half(polled[2], col[None, :])
    inv = polled[1].to(gl.float32, bitcast=True)
    y = (h_col * inv * (1.0 + w_col)).to(gl.bfloat16).to(gl.float32)

    # The low-rank activation: the down projection (the sum of the stream
    # partials) and its SiLU, each rounded to BF16.
    lr = gl.sum(polled[0].to(gl.float32, bitcast=True), axis=1)
    lr = mx.silu(lr.to(gl.bfloat16).to(gl.float32))
    gg = gl.arange(0, 16, gl.SliceLayout(0, gl.SliceLayout(2, lr.type.layout)))
    lr = gl.where((gg < UP_KITS)[None, :, None], lr, 0.0)
    rows: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    # Rows end in 32 bytes of padding, so the GEMV's lanes of different rows
    # read different LDS banks (see bf16.load_rows).
    x_smem = gl.allocate_shared_memory(
        gl.bfloat16,
        [RP, UP_KP, 32],
        mx._padded_rows([RP, UP_KP, 32], UP_KP * 32, 16),
    )
    x_smem.store(lr.to(gl.bfloat16))
    gl.barrier()
    if HEAD:
        mb.stamp(STAGE, trace.READY)
    gates = bf16.gemv(x_smem, tiles, FIRST=0, ROWS=R)
    gates = gates.to(gl.bfloat16).to(gl.float32)
    if LAST:
        mb.stamp(STAGE, trace.COMPUTED)

    # One LDS round trip regroups the 4 streams of a column into one lane.
    # The stream mean is then in-thread and lands in the MX block layout.
    weighted = gl.allocate_shared_memory(gl.float32, [RP * 4, 32], rows)
    weighted.store(gl.reshape(y * mx.sigmoid(gates), [RP * 4, 32]))
    gl.barrier()
    cl: gl.constexpr = gl.BlockedLayout(
        [1, 4, 8], [16, 1, 4], [gl.num_warps(), 1, 1], [2, 1, 0]
    )
    mixed = gl.sum(weighted.reshape([RP, 4, 32]).load(cl), axis=1) * 0.25
    mixed = mixed.to(gl.bfloat16).to(gl.float32)
    mx.put_bf16_rows(mb, P + "xbf", task * 16, mixed)
    if MXFP4:
        mx.put_mxfp4_rows(mb, P + "x4", P + "xe", task, mixed)
    if out is not None:
        ol: gl.constexpr = gl.SliceLayout(1, cl)
        ro = gl.arange(0, RP, gl.SliceLayout(1, ol))
        c = gl.arange(0, 32, gl.SliceLayout(0, ol))
        gl.store(
            out + (ro * HIDDEN + task * 32)[:, None] + c[None, :],
            mixed.to(gl.bfloat16),
            mask=(ro < R)[:, None],
        )


@gluon.constexpr_function
def _lowrank_layout(num_warps):
    """``[rows, 4 streams, 16 groups, 32]`` low-rank partial sums, the 4
    partials of a value in one thread."""
    return gl.BlockedLayout(
        [1, 4, 1, 1], [1, 1, 2, 32], [1, 1, num_warps, 1], [3, 2, 1, 0]
    )


@gluon.constexpr_function
def _mix_regions(P, SRC):
    """Regions the mix stage polls: the low-rank sums and inverse RMS, and
    the streams when they come from a mailbox."""
    return (P + "lr", P + "inv") if SRC == "" else (P + "lr", P + "inv", SRC)
