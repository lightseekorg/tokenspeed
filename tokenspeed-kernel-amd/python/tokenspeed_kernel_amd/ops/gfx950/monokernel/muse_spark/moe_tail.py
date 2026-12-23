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

"""Combine, post-expert projection and layer boundary of one Muse Spark rank.

Rank ``r`` owns pooled columns ``512 r ..`` of the expert outputs and hidden
columns ``1024 r ..`` of the residual.

* comb1, comb2, 8 tasks of 64 owned pooled columns per row (same CTAs): the
  rank-order
  sum of the 8 ranks' BF16 route partials (ex2's zero-sentinel words in
  ``rz`` from 2 to 8 rows, its tagged pairs in ``rr`` otherwise), rounded
  to BF16, times the post-expert gain; then each route's RMS norm over all
  4096 columns (one
  exchange of partial sums of squares per route), and the weighted sum of
  the 8 routes (the tree ((0 + 1) + (4 + 5)) + ((2 + 3) + (6 + 7)), not
  the regular path's pick order), rounded to BF16, put into every rank's
  ``cmb``.
* unpool, 64 tasks of 16 owned hidden columns (128 at 8 or 16 rows: each
  column block's rows in two groups, so a task reads half the combined rows
  for the same 128 KiB of weights): the post-expert projection (BF16
  ``[1024, 4096]``) of every whole combined row,
  rounded to BF16 (``p``), and ``y = p`` times the post-FFN gain. For each
  row, a task puts ``p`` (two BF16 values a word: the out tasks apply the
  gain, so ``y`` is the same FP32 product) into every rank's ``ffz``, and
  four partial sums, of ``y^2``, ``(beta y)^2``, ``(alpha h')(beta y)`` and
  ``(alpha h')^2``, into every rank's ``ffzs``: zero-sentinel words, each
  its own ready flag, so the task neither waits for its stores nor raises a
  flag. ``alpha h'`` is in ``ffz`` already: tail2 (attn_tail) put it in the
  middle of the layer. The puts of all 64 tasks to 8 ranks are bound by the
  links between the GPUs: ``p`` goes in 1 word per 2 columns, and ``alpha
  h'`` not at all.
* out, ``PER_ROW`` tasks a row (16, or 8 when the launch ends with qnext),
  each of ``8192 / PER_ROW`` hidden columns: the row's 512 x 4 partial
  sums from every rank's ``ffzs``, summed into the inverse RMS of the
  post-FFN norm (over 8192 columns) and of the next layer's input norm,
  whose sum of squares is the expansion of ``(beta y inv + alpha h')^2`` in
  the four sums; then the residual gate ``h'' = beta y inv + alpha h'`` and
  the next layer's input norm. Each task sums its own row's sums (16 KB)
  itself, rather than reading them from a stage that sums each row once:
  such a stage would add one more handoff at the end of the layer. The
  result is rounded to BF16 and stored as the next attention input, for the
  next launch. Every rank computes the whole row from the ``ffz`` and
  ``ffzs`` of all ranks: putting the owned slice of the result to the other
  ranks instead would add a second exchange to the end of the layer. The
  tasks of a row that cover the rank's owned columns (``PER_ROW / 8``) also
  store ``h''`` (FP32, the launch's residual output), not unpool's CTAs: a
  poll waits for every earlier store of its wave, so after their puts
  unpool's wait for the scales would also wait for those stores. With a
  draft's tap, every task also stores its columns of ``bf16(h'')`` to its
  own rank's tap: each rank computes the whole row the same way, so no rank
  sends its owned columns to the others.

``ffz`` and ``ffzs`` are fixed peer regions (``Plan.fixed``): one copy on
each rank, of ``FFZ_ROWS`` rows at the same words for every row count, of
zero-sentinel words that a zero marks as not yet written. The monokernel
package's ``README.md`` ("Zero-sentinel words") has their rules; this is how
the stages keep them (:func:`stages` names who zeroes what: ``Stage.clears``
of comb2 and out, ``Stage.rearms`` of comb1):

* ``ffz`` (p and ``alpha h'``): one reader a word, an out task, which zeroes
  its words after its publish and a barrier. A writer stores into rank
  ``R``'s copy only after a poll that waited for rank ``R``'s part of the
  same launch (tail2: ``ss1``; unpool: ``cmb``), which starts after rank
  ``R``'s last launch, and so its out tasks, ended.
* ``ffzs`` (the sums): every out task of the row reads every word, so no
  reader can zero them. The comb1 tasks of the row zero them instead, at
  their start, each its share (rank ``task``'s block). The order, for rank
  ``R``'s copy:

  - writer side: ``R``'s comb1 task zeroes its share, waits for the stores
    (vmcnt(0)) and meets its CTA at a barrier, then puts ``ss3``; ``R``'s
    comb2 tasks poll every comb1 task's ``ss3`` of the row, then put their
    columns into every rank ``P``'s ``cmb``; ``P``'s unpool tasks poll
    every rank's columns there, then put their sums into ``R``'s ``ffzs``.
  - reader side: an out task reads the sums only after its spin found its
    ``p`` words in ``ffz``, and every thread of the spin holds a ``p``
    word. A ``p`` word comes from an unpool task that polled ``R``'s
    columns of the row in ``cmb``, so after ``R``'s comb1 tasks zeroed the
    row's sums. ``alpha h'`` proves nothing here: tail2 puts it before
    comb1 runs.

  With ``Plan.standins`` (a test or bench on fewer GPUs) comb1 leaves the
  absent ranks' blocks as the host wrote them. The host also wrote the
  ``p`` words of their columns, so every out task then polls ``R``'s own
  ``cmb`` before the sums: ``R``'s comb2 puts it after every comb1 task's
  ``ss3``.

``rz`` (ex2's route partials from 2 to ``moe_experts.RZ_ROWS`` rows,
moe_experts.zs_partials) is a fixed peer region of the same kind,
``FFZ_ROWS`` rows of ``moe_experts.RZ_ROW_WORDS`` words (the rows past
``RZ_ROWS`` unused), with one reader a word, as ``ffz``:
the comb task of its columns. The task zeroes its words last, after its
``cmb`` puts, with no wait; every wave of the task polled them before
comb1's barrier, so no wave zeroes a word that another still polls. A
writer, rank ``S``'s ex2, stores into rank ``R``'s copy only after the
routes, whose topk waited for every rank's router logits (``lg``,
``lg2``) of the same launch, which rank ``R`` puts after its last launch,
and so its comb tasks, ended. The host writes the absent ranks' words
before each launch that reads ``rz``, as for ``ffz``.

``cmbz`` (comb2's words for unpool at 8 rows, zs_cmb) is a fixed peer
region of the same kind, ``FFZ_ROWS`` rows of ``CMBZ_ROW_WORDS`` words,
read by the row's unpool tasks of the rank: each puts its sums of the row
into ``ffzs`` only after its loads of the row's words, and an out task
zeroes its share of the words only after its poll of all the row's sums
(_ffn_norms) and a barrier of its CTA. A writer, a comb2 task of the next
launch, stores into rank ``R``'s copy only after its poll of every rank's
comb1 ``ss3`` of that launch, which rank ``R`` puts only after its
previous launch, and so its zeroing, ended. Out zeroes ``cmbz`` only when
every rank runs (TP8), where this chain of sums proves that every reader
has loaded the words: a plan with ``Plan.standins`` keeps ``cmb``.
"""

from __future__ import annotations

from tokenspeed_kernel_amd import _extern
from tokenspeed_kernel_amd._extern import arithmetic_fence
from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.monokernel import (
    bf16,
    mailbox,
    mx,
    schedule,
    trace,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.muse_spark import puts
from tokenspeed_kernel_amd.ops.gfx950.monokernel.muse_spark.attn_tail import (
    FFZ_AH_AT,
    FFZ_ROW_WORDS,
    FFZ_ROWS,
    OWNED,
    norm_scales,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.muse_spark.dims import (
    HIDDEN,
    POOLED,
    POST_EPS,
    WORLD,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.muse_spark.moe_experts import (
    OWNED_OUT,
    RZ_ROW_WORDS,
    TOP_K,
    zs_partials,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage, placement

COMB_TASKS = gl.constexpr(8)
COMB_COLS = gl.constexpr(64)
UNPOOL_TASKS = gl.constexpr(64)
UNPOOL_COLS = gl.constexpr(16)
SUMS = gl.constexpr(4)
OUT_TASKS = gl.constexpr(16)
AH_AT = FFZ_AH_AT  # where ``alpha h'`` starts in a row of ``ffz`` (tail2 puts it)
# Words of a row of ``ffzs``: the FP32 sums, [rank][task][sum].
SUMS_WORDS = gl.constexpr(int(WORLD) * int(UNPOOL_TASKS) * int(SUMS))

PEERS = ("ss3", "cmb")
# The fixed peer regions (Plan.fixed) of zero-sentinel words that unpool and
# tail2 hand to the out tasks, FFZ_ROWS rows each (see the module
# docstring): ffz, p and alpha h' (attn_tail.FFZ_ROW_WORDS a row), and
# ffzs, the sums (SUMS_WORDS a row).
FIXED_PEERS = ("ffz", "ffzs")
# And the fixed peer region that ex2 hands to comb1 from 2 to
# moe_experts.RZ_ROWS rows (see the module docstring): rz,
# moe_experts.RZ_ROW_WORDS words a row.
RZ_PEERS = ("rz",)
# And the fixed peer region that comb2 hands to unpool at 8 rows (zs_cmb):
# cmbz, a word a BF16 pair of the combined row.
CMBZ_ROW_WORDS = gl.constexpr(int(POOLED) // 2)
CMBZ_PEERS = ("cmbz",)


@gluon.constexpr_function
def zs_cmb(rows, standins) -> bool:
    """Whether comb2 -> unpool uses zero-sentinel words in fixed peer region
    ``cmbz`` instead of tagged pairs in ``cmb``: at 8 rows only. With ``standins`` (``Plan.standins`` set) every
    row count keeps ``cmb`` (see the module docstring)."""
    return int(rows) == 8 and not standins


def fixed() -> tuple[tuple[str, int], ...]:
    """The fixed regions (``Plan.fixed``) of the MoE tail, in pairs."""
    return tuple(
        (name, int(FFZ_ROWS) * fixed_row_words(name) // 2)
        for name in FIXED_PEERS + RZ_PEERS + CMBZ_PEERS
    )


def fixed_row_words(region: str) -> int:
    """Words of a row of fixed peer region ``region`` (ffz, ffzs, rz or cmbz)."""
    return {
        "ffz": int(FFZ_ROW_WORDS),
        "ffzs": int(SUMS_WORDS),
        "rz": int(RZ_ROW_WORDS),
        "cmbz": int(CMBZ_ROW_WORDS),
    }[region]


def rank_blocks(region: str, size: int) -> tuple[tuple[int, int], ...]:
    """``(start, n)`` of each block of a row of peer region ``region``
    (``size`` pairs a row; words for a fixed peer region) that the ranks
    split in rank order: rank ``r`` writes the ``r``-th ``WORLD``-th of every
    block. ``ffz`` holds two such blocks (``p``, ``alpha h'``); the other
    regions are one block (``ffzs``: rank ``r``'s sums; ``rz``: source rank
    ``r``'s partials)."""
    if region != "ffz":
        return ((0, size),)
    hidden = int(HIDDEN)
    return ((0, hidden // 2), (int(AH_AT), hidden))


def regions() -> tuple[tuple[str, int], ...]:
    """The regions of a row (the fixed ones are :func:`fixed`)."""
    world, k = int(WORLD), int(TOP_K)
    return (
        ("ss3", world * int(COMB_TASKS) * k),  # FP32 [rank][task][route]
        ("cmb", int(POOLED) // 2),  # BF16 pairs of the combined row
        # BF16 words of the next attention input, and a flag per out task:
        # for the next layer's qkvg tasks at the end of the launch (qnext).
        ("anx", int(HIDDEN) // 4),
        ("anxf", int(OUT_TASKS)),
    )


def stages(
    bases: dict[str, int],
    rows: int,
    out_per_row: int,
    publish: bool,
    standins: bool,
) -> tuple[Stage, ...]:
    """Comb1, comb2, unpool and out of ``rows`` token rows, placed by
    ``bases``, with ``out_per_row`` out tasks a row (a divisor of 16 and a
    multiple of 8: a rank's owned columns are whole tasks). With ``publish``
    out also publishes the next attention input for qnext (``anx``). With
    ``standins`` (``Plan.standins`` set) out also reads ``cmb`` (see the
    module docstring)."""
    if out_per_row not in (8, 16):
        raise ValueError(f"out tasks a row: 8 or 16, got {out_per_row}")
    comb, unpool, out = placement(bases, ("comb", "unpool", "out"))
    c, u = int(COMB_TASKS) * rows, int(UNPOOL_TASKS) * unpool_halves(rows)
    cmb = "cmbz" if zs_cmb(rows, standins) else "cmb"
    return (
        Stage(
            "comb1",
            c,
            comb,
            reads=(("rz",) if zs_partials(rows) else ("rr",)) + ("route",),
            writes=("ss3",),
            rearms=("ffzs",),
        ),
        Stage(
            "comb2",
            c,
            comb,
            reads=("ss3",),
            writes=(cmb,),
            clears=("rz",) if zs_partials(rows) else (),
        ),
        Stage("unpool", u, unpool, reads=(cmb, "hp"), writes=FIXED_PEERS),
        Stage(
            "out",
            out_per_row * rows,
            out,
            reads=FIXED_PEERS + ((cmb,) if standins else ()),
            writes=("anx", "anxf") if publish else (),
            clears=("ffz",) + (("cmbz",) if cmb == "cmbz" else ()),
        ),
    )


@gluon.jit
def _put_all(mb, region: gl.constexpr, index, values):
    """Put ``values`` (FP32) at ``index`` of every rank's ``region``."""
    word = values.to(gl.int32, bitcast=True)
    for p in gl.static_range(WORLD):
        puts.put_peer(mb, region, p, index, word)


@gluon.jit
def _bf16_word(lo, hi):
    """FP32 ``lo`` and ``hi`` rounded to BF16, as one int32 pair word
    (``lo`` in the low half), in ``lo``'s layout: ``mx.pack_bf16_pairs``
    builds the same word from a ``[..., 2]`` pair tensor, whose split
    would leave the word in another layout."""
    return (lo.to(gl.bfloat16).to(gl.int16, bitcast=True).to(gl.int32) & 0xFFFF) | (
        hi.to(gl.bfloat16).to(gl.int16, bitcast=True).to(gl.int32) << 16
    )


@gluon.constexpr_function
def comb_layout():
    """Comb's ``[source, route, pair]`` layout (:func:`comb_stages`): the 8
    source ranks in a thread's registers, so the rank-order sum stays in a
    thread; the routes over 2 lanes and 4 waves; the pairs over 32 lanes (2
    waves repeat them)."""
    return gl.BlockedLayout([WORLD, 1, 1], [1, 2, 32], [1, 4, 2], [2, 1, 0])


@gluon.constexpr_function
def routes_in_threads(rows: int) -> bool:
    """Whether comb2 of ``rows`` token rows sums each column's routes in one
    thread (:func:`comb_stages`)."""
    return 1 < int(rows) <= 8


@gluon.jit
def _eights(x):
    """The slices ``x[:, k]``, k = 0 .. 7, of ``x`` ``[n, 8]`` whose 8
    values a row sit in one thread, by three splits (no data moves)."""
    n: gl.constexpr = x.shape[0]
    a, b = gl.split(gl.reshape(x, [n, 4, 2]))  # k = 2i | 2i + 1
    a0, a1 = gl.split(gl.reshape(a, [n, 2, 2]))  # k = 4m | 4m + 2
    b0, b1 = gl.split(gl.reshape(b, [n, 2, 2]))  # k = 4m + 1 | 4m + 3
    x0, x4 = gl.split(a0)
    x2, x6 = gl.split(a1)
    x1, x5 = gl.split(b0)
    x3, x7 = gl.split(b1)
    return x0, x1, x2, x3, x4, x5, x6, x7


@gluon.jit
def _route_sum(t, s):
    """``sum_k t[:, k] s[k]`` of ``t`` ``[n, 8]``, whose 8 routes a row sit
    in one thread, and the scales ``s`` (its slice layout), in the order of
    ``gl.sum`` over routes laid out as in comb2's ``L2`` (route bit 0 on a
    lane bit adds first, then bits 2 and 1 across waves):
    ((p0 + p1) + (p4 + p5)) + ((p2 + p3) + (p6 + p7)). Each product ``p_k``
    is rounded on its own, as there, where it is a value of another lane:
    no add fuses it into an FMA."""
    p0, p1, p2, p3, p4, p5, p6, p7 = _eights(arithmetic_fence(t * s[None, :]))
    return ((p0 + p1) + (p4 + p5)) + ((p2 + p3) + (p6 + p7))


@gluon.jit
def comb_stages(mb, task, pen_gain, RANK: gl.constexpr):
    """Comb1 and comb2 task ``task``: owned pooled columns ``64 (task % 8)
    ..`` of row ``task // 8``.

    Args:
        pen_gain: FP32 ``bf16(w + 1)`` of the post-expert norm, owned columns.
    """
    mb.stamp("comb1", trace.START)
    row, task, _ = schedule.row_task(mb.plan, task, COMB_TASKS)
    launch_mb = mb
    mb = mb.row(row)
    nw: gl.constexpr = gl.num_warps()
    gl.static_assert(nw == 8, "comb lays out 8 waves")
    L3: gl.constexpr = comb_layout()
    src = gl.arange(0, WORLD, gl.SliceLayout(1, gl.SliceLayout(2, L3)))[:, None, None]
    k = gl.arange(0, TOP_K, gl.SliceLayout(0, gl.SliceLayout(2, L3)))[None, :, None]
    j = gl.arange(0, COMB_COLS // 2, gl.SliceLayout(0, gl.SliceLayout(1, L3)))[
        None, None, :
    ]
    L2: gl.constexpr = gl.SliceLayout(0, L3)
    # The gains load before the poll: a load after a poll would start only
    # when the poll returns.
    jj = gl.arange(0, COMB_COLS // 2, gl.SliceLayout(0, L2))
    c = task * COMB_COLS + 2 * jj
    gain_lo = gl.load(pen_gain + c)
    gain_hi = gl.load(pen_gain + c + 1)
    # The row's sums in this rank's ffzs, this task's share: zeroed before
    # the poll, so the stores land during the wait.
    _rearm_sums(launch_mb, row, task)
    # At 8 rows comb1 puts ss3 with one store a wave, where _put_all
    # issues 8 a wave, one a rank. [route, 64] in L2 holds one element a
    # thread: waves 2m and 2m + 1 hold routes 2m and 2m + 1, columns 0 ..
    # 31 and 32 .. 63. Column c puts to rank c // 8, so each wave puts its
    # two routes to 4 ranks, and the 8 lanes of a route and rank put the
    # same pair. The pointers (a select of the rank a lane) are computed
    # before the poll: computed after the barrier, they came between the
    # barrier and the store.
    ONE_STORE: gl.constexpr = schedule.rows(mb.plan) == 8
    if ONE_STORE:
        route = gl.arange(0, TOP_K, gl.SliceLayout(1, L2))[:, None]
        col = gl.arange(0, 64, gl.SliceLayout(0, L2))[None, :]
        z = route * 0 + col * 0
        ss3_ptrs = puts.peer_ptrs(
            mb,
            "ss3",
            col // (64 // WORLD) + z,
            (RANK * COMB_TASKS + task) * TOP_K + route + z,
        )
    at = ((src * TOP_K + k) * OWNED_OUT + task * COMB_COLS) // 2 + j
    ZS: gl.constexpr = zs_partials(schedule.rows(mb.plan))
    if ZS:
        # ex2's zero-sentinel words in rz: the same words, from row ``row``.
        (got,) = launch_mb.poll_mixed(("rz",), (row * RZ_ROW_WORDS + at,))
    else:
        (got,) = mb.poll_many(("rr",), (at,))
    mb.stamp("comb1", trace.READY)
    lo_all = mx.bf16_half(got, 0)
    hi_all = mx.bf16_half(got, 1)
    # The rank order of the regular path's reduction: 0, then 1, ...
    lo = gl.zeros([TOP_K, COMB_COLS // 2], gl.float32, L2)
    hi = gl.zeros([TOP_K, COMB_COLS // 2], gl.float32, L2)
    for p in gl.static_range(WORLD):
        lo += gl.sum(gl.where(src == p, lo_all, 0.0), axis=0)
        hi += gl.sum(gl.where(src == p, hi_all, 0.0), axis=0)
    lo = lo.to(gl.bfloat16).to(gl.float32) * gain_lo[None, :]
    hi = hi.to(gl.bfloat16).to(gl.float32) * gain_hi[None, :]
    ssq = gl.sum(lo * lo + hi * hi, axis=1)  # [8 routes]
    kk = gl.arange(0, TOP_K, gl.SliceLayout(1, L2))
    # Every wave's zeros have landed before any ss3 put: every writer of
    # the sums waits for those puts, through comb2's cmb (the module
    # docstring).
    _extern.release_wait_vmem()
    gl.barrier()
    if ONE_STORE:
        puts.put_ptrs(mb, ss3_ptrs, ssq.to(gl.int32, bitcast=True)[:, None] + z)
    else:
        _put_all(mb, "ss3", (RANK * COMB_TASKS + task) * TOP_K + kk, ssq)
    mb.stamp("comb1", trace.END)

    mb.stamp("comb2", trace.START)
    tl_: gl.constexpr = gl.BlockedLayout([1, 1], [8, 8], [nw, 1], [1, 0])
    rt = gl.arange(0, WORLD * COMB_TASKS, gl.SliceLayout(1, tl_))[:, None]
    kt = gl.arange(0, TOP_K, gl.SliceLayout(0, tl_))[None, :]
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [nw], [0])
    # In L2 each of the two weighted route sums after the poll goes through
    # LDS, with barriers (the routes sit on a lane bit and two wave bits).
    # From 2 to 8 rows the columns' routes move to one thread each before
    # the poll instead, while the other comb tasks' sums arrive, and the sums
    # after it stay in registers, in the same order and rounding.
    IN_THREADS: gl.constexpr = routes_in_threads(schedule.rows(mb.plan))
    if IN_THREADS:
        RT: gl.constexpr = gl.BlockedLayout([1, TOP_K], [64, 1], [nw, 1], [1, 0])
        t_lo = gl.convert_layout(gl.permute(lo, (1, 0)), RT)
        t_hi = gl.convert_layout(gl.permute(hi, (1, 0)), RT)
        # The transposes' LDS reads end here, during the wait: the route
        # weights' sum after the poll then writes LDS with no barrier first.
        gl.barrier()
    got_s, got_w = mb.poll_many(
        ("ss3", "route"), (rt * TOP_K + kt, TOP_K + gl.arange(0, TOP_K, lanes))
    )
    mb.stamp("comb2", trace.READY)
    total = gl.sum(got_s.to(gl.float32, bitcast=True), axis=0)  # [8 routes]
    inv = gl.rsqrt(total / POOLED + POST_EPS)
    if IN_THREADS:
        # The same scales as below (the inverse RMS times the weight, in
        # inv's layout: one route a lane), then all 8 in every thread by a
        # gather within each wave (no LDS).
        s = inv * gl.convert_layout(got_w.to(gl.float32, bitcast=True), inv.type.layout)
        s = gl.gather(s, gl.arange(0, TOP_K, gl.SliceLayout(0, RT)), 0)
        word = gl.convert_layout(
            _bf16_word(_route_sum(t_lo, s), _route_sum(t_hi, s)),
            gl.SliceLayout(0, L2),
        )
    else:
        scale = gl.convert_layout(inv, gl.SliceLayout(1, L2)) * gl.convert_layout(
            got_w.to(gl.float32, bitcast=True), gl.SliceLayout(1, L2)
        )
        out_lo = gl.sum(lo * scale[:, None], axis=0)
        out_hi = gl.sum(hi * scale[:, None], axis=0)
        word = _bf16_word(out_lo, out_hi)
    CMB_ZS: gl.constexpr = zs_cmb(
        schedule.rows(mb.plan), schedule.standin_mask(mb.plan)
    )
    if CMB_ZS:
        at_cmbz = row * CMBZ_ROW_WORDS + (RANK * OWNED_OUT + task * COMB_COLS) // 2 + jj
        for p in gl.static_range(WORLD):
            launch_mb.store_zs_peer("cmbz", p, at_cmbz, word)
    else:
        for p in gl.static_range(WORLD):
            puts.put_peer(
                mb, "cmb", p, (RANK * OWNED_OUT + task * COMB_COLS) // 2 + jj, word
            )
    if ZS:
        _rearm_partials(launch_mb, row, task)
    mb.stamp("comb2", trace.END)


@gluon.jit
def _rearm_partials(launch_mb, row, task):
    """Comb task ``task`` of row ``row``, the one reader of its words of the
    row in this rank's ``rz``: zero them for the next launch's writers
    (``launch_mb``: the launch's mailbox). Last, and with no wait: the next
    task on this CTA waits for them only at its first wait. Every wave
    polled them before comb1's barrier."""
    PAIRS: gl.constexpr = COMB_COLS // 2
    N: gl.constexpr = WORLD * TOP_K * PAIRS
    w = gl.arange(0, N, mailbox.lane_layout(gl.num_warps()))
    # Run w // PAIRS ([source, route]) of PAIRS words, OWNED_OUT // 2 apart.
    at = (w // PAIRS) * (OWNED_OUT // 2) + task * PAIRS + w % PAIRS
    launch_mb.rearm_zs("rz", row * RZ_ROW_WORDS + at)


@gluon.jit
def _rearm_sums(launch_mb, row, task):
    """Comb1 task ``task`` of row ``row``: zero its share of the row's sums
    in this rank's ``ffzs`` (``launch_mb``: the launch's mailbox), rank
    ``task``'s block, which rank ``task``'s unpool tasks fill. No wait here:
    comb1 waits for the stores before its ss3 puts. With ``Plan.standins``
    an absent rank's block keeps what the host wrote."""
    N: gl.constexpr = SUMS_WORDS // COMB_TASKS
    w = gl.arange(0, N, mailbox.lane_layout(gl.num_warps()))
    at = row * SUMS_WORDS + task * N + w
    ABSENT: gl.constexpr = schedule.standin_mask(launch_mb.plan)
    if ABSENT:
        launch_mb.rearm_zs("ffzs", at, mask=(((w * 0 + ABSENT) >> task) & 1) == 0)
    else:
        launch_mb.rearm_zs("ffzs", at)


@gluon.jit
def _ffn_norms(launch_mb, row):
    """The inverse RMS of the post-FFN norm and of the next layer's input
    norm of row ``row``, from every rank's sums in ``ffzs`` (``launch_mb``:
    the launch's mailbox)."""
    (got,) = launch_mb.poll_mixed(("ffzs",), (row * SUMS_WORDS + _ffn_sums_index(),))
    return norm_scales(got)


@gluon.jit
def _ffn_sums_index():
    """The word index of every rank's and task's 4 sums in a row of
    ``ffzs``."""
    nw: gl.constexpr = gl.num_warps()
    sl: gl.constexpr = gl.BlockedLayout([1, SUMS], [64, 1], [nw, 1], [1, 0])
    rt = gl.arange(0, WORLD * UNPOOL_TASKS, gl.SliceLayout(1, sl))[:, None]
    qt = gl.arange(0, SUMS, gl.SliceLayout(0, sl))[None, :]
    return rt * SUMS + qt


@gluon.constexpr_function
def unpool_halves(rows):
    """Row groups of unpool: at 8 or 16 rows, two tasks of each column
    block take half the rows each, so a task reads half the combined rows
    (the read is bytes-bound) with the same weights; the GEMV rows are
    independent, so the values do not change."""
    rows = int(rows)
    return 2 if rows in (8, 16) else 1


@gluon.jit
def unpool_stages(
    mb,
    task,
    w,
    post_gain,
    alpha,
    beta,
    RANK: gl.constexpr,
):
    """Unpool task ``task``: owned hidden columns ``16 (task % 64) ..`` of
    row group ``task // 64`` (:func:`unpool_halves`).

    Args:
        w: This rank's post-expert projection rows, BF16 ``[1024, 4096]``
            (``weights.bf16_tiles``).
        post_gain: FP32 ``bf16(w + 1)`` of the post-FFN norm, all 8192
            columns.
        alpha: FP32 residual-gate coefficient of the FFN, owned columns
            (for the sums: tail2 puts ``alpha h'`` itself).
        beta: FP32 residual-gate coefficient of the FFN, all 8192 columns.
    """
    H: gl.constexpr = unpool_halves(schedule.rows(mb.plan))
    R: gl.constexpr = schedule.rows(mb.plan) // H
    nw: gl.constexpr = gl.num_warps()
    mb.stamp("unpool", trace.START)
    # The task's row group: the mailbox view of its first row.
    first = (task // UNPOOL_TASKS) * R
    launch_mb = mb
    mb = mb.row(first)
    task = task % UNPOOL_TASKS
    tiles = bf16.load_weight_tiles(
        w,
        nb0=task,
        K=POOLED,
        kit0=0,
        KITS=POOLED // 32,
        SPLIT=gl.num_warps(),
        NW=1,
        GROUP=1,
        GROUP_STRIDE=0,
    )
    # The parameters load before the polls: a load after a poll would start
    # only when the poll returns.
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [nw], [0])
    j = gl.arange(0, UNPOOL_COLS // 2, lanes)
    c = task * UNPOOL_COLS + 2 * j
    post_lo = gl.load(post_gain + RANK * OWNED + c)
    post_hi = gl.load(post_gain + RANK * OWNED + c + 1)
    b_lo = gl.load(beta + RANK * OWNED + c)
    b_hi = gl.load(beta + RANK * OWNED + c + 1)
    a_lo = gl.load(alpha + c)
    a_hi = gl.load(alpha + c + 1)
    CMB_ZS: gl.constexpr = zs_cmb(
        schedule.rows(mb.plan), schedule.standin_mask(mb.plan)
    )
    if not CMB_ZS and R > 1:
        # Past one row every wave of many CTAs polls several whole rows:
        # one wave spins on hints first (unthrottled, the flood of polls
        # starves the producers' stores across ranks and the grid livelocks).
        mb.row(R - 1).pre_poll_spread("cmb", POOLED // 2)
    # Every row's h' of the task's pairs, in the epilogue's [row, pair] layout.
    RPP: gl.constexpr = triton.next_power_of_2(R)
    hl: gl.constexpr = gl.SliceLayout(
        1, gl.BlockedLayout([1, 1, 1], [1, 8, 8], [nw, 1, 1], [2, 1, 0])
    )
    hr = gl.arange(0, RPP, gl.SliceLayout(1, hl))[:, None]
    hc = task * UNPOOL_COLS + 2 * gl.arange(0, UNPOOL_COLS // 2, gl.SliceLayout(0, hl))
    if CMB_ZS:
        hat_l = launch_mb.row_offset(first + hr) + hc[None, :]
        x_smem, hp = bf16.load_zs_rows(
            launch_mb, "cmbz", first, 0, POOLED, R, ("hp", "hp"), (hat_l, hat_l + 1)
        )
    else:
        hat = mb.row_offset(hr) + hc[None, :]
        # hp is polled with cmb's first row group, so on the launch's critical
        # path it costs no round trip of its own.
        x_smem, hp = bf16.load_rows(
            mb, "cmb", 0, POOLED, R, ("hp", "hp"), (hat, hat + 1)
        )
    mb.stamp("unpool", trace.READY)
    out = bf16.gemv(x_smem, tiles, FIRST=0, ROWS=R)  # [RP, 16]
    mb.stamp("unpool", trace.COMPUTED)
    RP: gl.constexpr = out.shape[0]
    # split needs a pair's two values in one thread.
    pairs: gl.constexpr = gl.BlockedLayout([1, 2], [1, 64], [nw, 1], [1, 0])
    lo, hi = gl.split(
        gl.reshape(gl.convert_layout(out, pairs), [RP, UNPOOL_COLS // 2, 2])
    )
    # Every row at once: [row, kind, pair], a wave per row. Kind 0 is p (both
    # columns) of the 8 pairs, kind 3 holds the row's 4 sums; the other kinds
    # are masked lanes (alpha h' is in ffz already: tail2 put it). Two
    # stores per peer serve every row: the sums into ffzs, then p into ffz
    # (an out task polls the sums after its p words).
    L3: gl.constexpr = gl.BlockedLayout([1, 1, 1], [1, 8, 8], [nw, 1, 1], [2, 1, 0])
    P2: gl.constexpr = gl.SliceLayout(1, L3)
    r2 = gl.arange(0, RP, gl.SliceLayout(1, P2))[:, None]
    j2 = gl.arange(0, UNPOOL_COLS // 2, gl.SliceLayout(0, P2))[None, :]
    hp_lo = hp[0].to(gl.float32, bitcast=True)
    hp_hi = hp[1].to(gl.float32, bitcast=True)
    p_lo = gl.convert_layout(lo, P2).to(gl.bfloat16).to(gl.float32)
    p_hi = gl.convert_layout(hi, P2).to(gl.bfloat16).to(gl.float32)
    p_word = _bf16_word(p_lo, p_hi).to(gl.float32, bitcast=True)
    y_lo = p_lo * gl.convert_layout(post_lo, gl.SliceLayout(0, P2))[None, :]
    y_hi = p_hi * gl.convert_layout(post_hi, gl.SliceLayout(0, P2))[None, :]
    a2_lo = gl.convert_layout(a_lo, gl.SliceLayout(0, P2))[None, :]
    a2_hi = gl.convert_layout(a_hi, gl.SliceLayout(0, P2))[None, :]
    b2_lo = gl.convert_layout(b_lo, gl.SliceLayout(0, P2))[None, :]
    b2_hi = gl.convert_layout(b_hi, gl.SliceLayout(0, P2))[None, :]
    ah_lo = a2_lo * hp_lo
    ah_hi = a2_hi * hp_hi
    by_lo = b2_lo * y_lo
    by_hi = b2_hi * y_hi
    s_y = gl.sum(y_lo * y_lo + y_hi * y_hi, axis=1)[:, None]
    s_by = gl.sum(by_lo * by_lo + by_hi * by_hi, axis=1)[:, None]
    s_x = gl.sum(ah_lo * by_lo + ah_hi * by_hi, axis=1)[:, None]
    s_ah = gl.sum(ah_lo * ah_lo + ah_hi * ah_hi, axis=1)[:, None]
    sr = gl.where(j2 == 0, s_y, gl.where(j2 == 1, s_by, gl.where(j2 == 2, s_x, s_ah)))
    k = gl.arange(0, 8, gl.SliceLayout(0, gl.SliceLayout(2, L3)))[None, :, None]
    j3 = j2[:, None, :]
    r3 = r2[:, None, :]
    vals = gl.where(k == 0, p_word[:, None, :], sr[:, None, :])
    word = vals.to(gl.int32, bitcast=True)
    col = RANK * OWNED + task * UNPOOL_COLS + 2 * j3
    # The rows past the group's are padding: they take its last row, masked.
    row = first + gl.minimum(r3, R - 1) + k * 0
    p_at = row * FFZ_ROW_WORDS + col // 2
    s_at = row * SUMS_WORDS + (RANK * UNPOOL_TASKS + task) * SUMS + j3
    live = (r3 < R) & (j3 >= 0)
    # Zero-sentinel words: no wait and no flag. A store into rank p's copy
    # comes after the cmb poll, which waited for rank p's comb2 tasks of the
    # launch (the module docstring).
    for p in gl.static_range(WORLD):
        launch_mb.store_zs_peer(
            "ffzs", p, s_at, word, mask=live & (k == 3) & (j3 < SUMS)
        )
        launch_mb.store_zs_peer("ffz", p, p_at, word, mask=live & (k == 0))
    mb.stamp("unpool", trace.END)


@gluon.jit
def out_stage(
    mb,
    task,
    post_gain,
    beta,
    in_gain,
    a_out,
    h_next,
    tap,
    tap_col,
    tap_row,
    RANK: gl.constexpr,
    TAP: gl.constexpr,
    WHOLE_ROWS: gl.constexpr,
    PER_ROW: gl.constexpr,
    PUBLISH: gl.constexpr,
    STAGE: gl.constexpr,
):
    """Out task ``task``: next attention input values ``(8192 / PER_ROW)
    (task % PER_ROW) ..`` of row ``task // PER_ROW`` to ``a_out`` (BF16
    ``[rows, 8192]``), from every rank's ``ffz`` and ``ffzs``. The residual ``h''`` goes
    to ``h_next``: with ``WHOLE_ROWS`` every task stores its columns (each
    rank then holds whole rows, for a next layer on the regular path), else
    the tasks of the rank's owned columns store those. With ``PUBLISH`` the
    task first publishes its values as plain words in ``anx`` and raises
    its flag in ``anxf`` (for qnext: the launch's own CTAs cannot read
    ``a_out``'s plain stores).

    Args:
        post_gain: FP32 ``bf16(w + 1)`` of the post-FFN norm, all 8192
            columns.
        beta: FP32 residual-gate coefficient of the FFN, all 8192 columns.
        in_gain: FP32 ``bf16(w + 1)`` of the next layer's input norm, all
            8192 columns.
        h_next: Where the FP32 residual ``h''`` goes: ``[rows, 8192]`` with
            ``WHOLE_ROWS``, else the owned columns, ``[rows, 1024]``.
        tap, tap_col, tap_row: With ``TAP``, this rank's BF16 buffer that
            gets ``bf16(h'')`` of the task's columns: row ``r``, column ``c``
            (of 8192) at ``tap + r tap_row + tap_col + c``. A draft reads
            this residual (the one entering the next layer) as a tap. Unused
            without ``TAP``.
    """
    mb.stamp(STAGE, trace.START)
    row, task, _ = schedule.row_task(mb.plan, task, PER_ROW)
    launch_mb = mb
    mb = mb.row(row)
    a_out = a_out + row * HIDDEN
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    WORDS: gl.constexpr = out_pairs(PER_ROW)
    i = task * WORDS + gl.arange(0, WORDS, lanes)
    c = 2 * i
    post_lo = gl.load(post_gain + c)
    post_hi = gl.load(post_gain + c + 1)
    b_lo = gl.load(beta + c)
    b_hi = gl.load(beta + c + 1)
    in_lo = gl.load(in_gain + c)
    in_hi = gl.load(in_gain + c + 1)
    # The task's p and alpha h' words of the row in ffz, in one spin, then
    # the row's sums in ffzs. Every thread of the spin holds a p word
    # (out_spin_index), which an unpool task put after it polled this rank's
    # cmb of the launch: once the spin ends, every sums word is this
    # launch's or still zero, never an earlier launch's (the module
    # docstring). The alpha h' words prove nothing there: tail2 put them
    # before this rank's comb1 zeroed the sums.
    p_at, ah_at = out_spin_index(row, i)
    pw, ah_lo, ah_hi = launch_mb.poll_mixed(
        ("ffz", "ffz", "ffz"), (p_at, ah_at, ah_at + 1)
    )
    CMB_ZS: gl.constexpr = zs_cmb(
        schedule.rows(mb.plan), schedule.standin_mask(mb.plan)
    )
    if schedule.standin_mask(mb.plan):
        # The host wrote the absent ranks' p words before the launch: this
        # rank's own cmb pair of the row (comb2 task 0's) carries the order.
        if CMB_ZS:
            launch_mb.poll_mixed(
                ("cmbz",), (row * CMBZ_ROW_WORDS + RANK * (OWNED_OUT // 2) + i * 0,)
            )
        else:
            mb.poll_many(("cmb",), (RANK * (OWNED_OUT // 2) + i * 0,))
    inv, inv2 = _ffn_norms(launch_mb, row)
    mb.stamp(STAGE, trace.READY)
    # y as unpool computed it: the BF16 projection times the gain.
    y_lo = mx.bf16_half(pw, 0) * post_lo
    y_hi = mx.bf16_half(pw, 1) * post_hi
    h_lo = gl.fma(b_lo, y_lo * inv, ah_lo.to(gl.float32, bitcast=True))
    h_hi = gl.fma(b_hi, y_hi * inv, ah_hi.to(gl.float32, bitcast=True))
    word = _bf16_word(h_lo * inv2 * in_lo, h_hi * inv2 * in_hi)
    if PUBLISH:
        # First: raise_flag waits for every earlier store of the wave.
        mb.store_words("anx", i, word)
        puts.raise_flag(mb, "anxf", task)
    gl.store(a_out.to(gl.pointer_type(gl.int32), bitcast=True) + i, word)
    if WHOLE_ROWS:
        # The same arithmetic on every rank as on the owner of the columns:
        # the whole rows match a gather of every rank's owned columns.
        at = h_next + row * HIDDEN + c
        gl.store(at, h_lo)
        gl.store(at + 1, h_hi)
    if not WHOLE_ROWS and task // (PER_ROW // WORLD) == RANK:
        # The owned columns of the residual output.
        at = h_next + row * OWNED + c - RANK * OWNED
        gl.store(at, h_lo)
        gl.store(at + 1, h_hi)
    if TAP:
        # Rounded once to BF16 as the regular capture rounds the FP32 stream.
        # Written through: the draft reads the tap past the caches.
        t_at = tap + row.to(gl.int64) * tap_row + tap_col
        gl.store(
            t_at.to(gl.pointer_type(gl.int32), bitcast=True) + i,
            _bf16_word(h_lo, h_hi),
            cache_modifier=".wt",
        )
    # The task is its words' one reader: once every wave is past the spin,
    # zero them for the next launch's writers. Last, and with no wait: a
    # qnext task may follow on this CTA.
    gl.barrier()
    launch_mb.rearm_zs("ffz", p_at)
    launch_mb.rearm_zs("ffz", ah_at)
    launch_mb.rearm_zs("ffz", ah_at + 1)
    if CMB_ZS:
        CMBZ_PER_OUT: gl.constexpr = int(CMBZ_ROW_WORDS) // int(PER_ROW)
        wl = gl.arange(0, 64 * gl.num_warps(), mailbox.lane_layout(gl.num_warps()))
        col_w = task * CMBZ_PER_OUT + (wl % CMBZ_PER_OUT)
        live_c = wl < CMBZ_PER_OUT
        ABSENT: gl.constexpr = schedule.standin_mask(launch_mb.plan)
        if ABSENT:
            col_rank = col_w // (int(OWNED_OUT) // 2)
            live_c = live_c & ((((wl * 0 + ABSENT) >> col_rank) & 1) == 0)
        launch_mb.rearm_zs("cmbz", row * CMBZ_ROW_WORDS + col_w, mask=live_c)
    mb.stamp(STAGE, trace.END)


@gluon.constexpr_function
def out_pairs(per_row):
    """The column pairs ``i`` of an out task, of ``per_row`` tasks a row:
    task ``t`` of the row serves ``t out_pairs(per_row) ..``, one pair a
    lane; with fewer pairs than lanes, the lanes past them repeat them."""
    return int(HIDDEN) // 2 // int(per_row)


@gluon.jit
def out_spin_index(row, i):
    """The ``ffz`` words of an out task's spin over row ``row``'s pairs
    ``i`` (hidden columns ``2 i``, ``2 i + 1``): its ``p`` words, and its
    ``alpha h'`` words of the even columns (the odd ones follow each). Each
    tensor has ``i``'s layout, so every thread of the spin that holds an
    ``alpha h'`` word holds a ``p`` word too."""
    at = row * FFZ_ROW_WORDS
    return at + i, at + AH_AT + 2 * i
