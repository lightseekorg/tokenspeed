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

"""Attention of one Muse Spark rank: 16 q heads, 2 KV heads.

The launch's rows are the consecutive tokens of one or more requests
(``Plan.chain`` a request): one row a request for decode, ``k + 1`` for a
speculative verify of ``k`` draft tokens. Row ``t`` of a request is its
token at position ``L0 + t``, where ``L0`` is the request's own.

* head, 2 tasks per row: KV head ``g``. The per-head RMS norm of k in FP32
  (gain 1), then interleaved RoPE (GPT-J pairs) on sliding layers, then one
  rounding to the cache's dtype (BF16, or FP8 e4m3 at unit scale, as the
  regular path's prologue writes it); the rotated k and the raw v go to the
  KV cache slot of the row's token.
* attn, ``2 * SPLITS`` tasks a request: KV head ``g``, split ``s``, for every
  row of the request (its length and page table row are its own). A
  task forms the rotated q of its 8 q heads (q gain 5.473) of every row,
  one MFMA row per (row, head), and the launch's k and v itself, as head
  does, from the projection: no handoff between them. It takes the
  launch's k and v from there, not from the cache: a CTA never reads
  another CTA's plain store of the same launch; it rounds them to the
  cache's dtype as head does, so they are the cached values. An FP8 cache's
  keys and values widen to BF16 (exactly) for the BF16 MFMAs, except on a
  full layer at long context (the key groups, from ``LONG_KEYS`` cached
  keys): there q rounds once from FP32 to the cache's FP8, as the regular
  path's prologue does, and scores the cached keys as stored with FP8 MFMAs
  (FP32 sums); P x V stays BF16. Row ``t`` attends keys
  ``max(0, L0 + t - WINDOW + 1) .. L0 + t`` (from 0 on a full layer). The
  splits share the cached keys before ``L0``, ``ceil(n / SPLITS)`` each
  (from the first key that row 0 attends), in chunks of 128 with an online
  base-2 softmax; a ring in LDS keeps two chunks' K and V copying while one
  is computed. On a full layer with 8 token rows from ``LONG_KEYS`` cached
  keys, the warps instead take 16 rows each in two key groups with their own
  softmax state (:func:`_group_loop`), and a BF16 cache's splits are whole
  pages, copied a page at a time. The last split then also takes the
  launch's tokens, as one more chunk. With two splits a task
  (:func:`stages`' ``paired``: a full layer's launch of requests of 8 rows,
  in one round) a task takes the keys of two, ``ceil(n / (SPLITS / 2))``, in
  the key groups at every length (below ``LONG_KEYS`` with BF16 q and per-key
  copies): each group's half of every chunk is a split. Group 1 of the
  request's last task takes the launch's tokens, and the task publishes both
  splits as below, with one wait and one barrier for their two flags. From
  ``WIDE_KEYS`` cached keys such a request has ``SPLITS`` contiguous splits
  again, each in two key groups that the task combines. One request runs one
  a CTA: the attn tasks take the even splits and the attn_wide tasks, on the
  CTAs without an attn task, the odd ones. Two requests have no free CTA, so
  their tasks run two splits each, one after the other
  (:func:`attn_stage`). One request with an FP8 cache has its contiguous
  splits already from ``LONG_SPLIT_KEYS`` cached keys, and no key groups: each
  warp takes 32 keys of a chunk of 256, for every row, and the FP8 q scores
  the launch's own keys too (:func:`_long_split`). A task publishes FP32
  ``acc / l`` and the LSE of the 8 q heads of its KV head of each row (an
  empty split publishes ``-inf``) as plain words, then one flag
  (``Mailbox.store_words`` / ``raise_flag``): at 8 rows a task writes
  64 x 64 values, and tagged pairs would double the stores.
  On a sliding layer, from chains of 3 tokens up to ``ZS_ROWS`` rows
  (:func:`zs_handoff`), it instead stores ``acc / l`` as zero-sentinel
  words, each its own flag (``Mailbox.store_zs``), in the fixed region
  ``part_zs`` (:func:`fixed`), and puts the LSE as tagged pairs: it waits
  for no store, meets no barrier and raises no flag.
* merge, 16 tasks per row, one per q head (past 8 rows 8 tasks per row, 2
  heads of one KV head a task: ``merge_heads``): after the splits' flags,
  the LSE merge of the splits,
  BF16, then the regular path's gated head norm ``bf16(v rsqrt(mean(v^2) +
  eps) sigmoid(gate))``, published in ``z`` for the output projection.
  With zero-sentinel words a task waits once, for its gate pairs, its
  splits' LSE pairs and their words together (``Mailbox.poll_mixed``), and
  after its ``z`` put stores 0 to the words it read (``Stage.clears``),
  so every launch leaves ``part_zs`` zero.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._extern import wave_uniform_i32
from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mx, schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.muse_spark import kv_waves, puts
from tokenspeed_kernel_amd.ops.gfx950.monokernel.muse_spark.dims import (
    GATE_ROW,
    GRID,
    HEAD_DIM,
    K_ROW,
    KV,
    KV_HEADS,
    PAGE,
    Q_HEADS,
    QK_SCALE,
    QKVG,
    V_ROW,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.muse_spark.qkvg import PROJ_WORDS
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage, placement

cdna4 = gl.amd.cdna4

HEAD = HEAD_DIM
GROUP = gl.constexpr(8)  # q heads per KV head
KV_STRIDE = KV  # cache elements a slot: its 2 KV heads
# Keys a chunk, the same for either cache dtype: an FP8 chunk takes half the
# LDS bytes of a BF16 one.
BN = gl.constexpr(128)
# Chunks of K and V in LDS: two in flight while one is computed.
NBUF = gl.constexpr(3)
# Cached keys from which a full layer's splits take the key-group loop
# (_group_loop): below, its whole-page splits and once-a-split combine cost
# more than they save.
LONG_KEYS = gl.constexpr(32768)
# Cached keys from which a request whose attn tasks take two splits each
# (stages' paired) is "wide": it cuts its keys into SPLITS contiguous splits,
# and _group_combine makes one of a split's two key groups. One request then
# runs one split a CTA on the whole grid (attn_task). Below, the CTAs
# that gate and head hold at the launch's start would end their splits last.
# At least LONG_KEYS: only the long path has the wide splits.
WIDE_KEYS = gl.constexpr(163840)
# Cached keys from which one request with an FP8 cache takes _long_split
# (has_long_splits). Below, a split has so few chunks that the key groups end
# sooner: they run in one round on the CTAs that hold no gate or head task. At
# most WIDE_KEYS: such a request has no wide splits in key groups.
LONG_SPLIT_KEYS = gl.constexpr(81920)
# Two requests share splits (attn_stage) only if this many cached keys are
# left between the longer one's half and the shorter one's first round. The
# margin covers the later start of the CTAs that run gate and head, and the
# second round's load of the other request's q.
SHARE_MARGIN = gl.constexpr(20480)
# Chunks (kv_waves.CHUNK) that an odd split of _long_split has less than an
# even one: its CTA runs a gate or head task first and starts about that much
# later. At LONG_SPLIT_KEYS an even split has 3 or 4 chunks, an odd one 1 or 2.
LATE_CHUNKS = gl.constexpr(2)
WINDOW = 2048  # a sliding layer attends the last 2048 positions, its own included
# A sliding layer's attention splits: one a task. A full layer has at least
# twice as many tasks a request (layer.attn_splits), so the attn stage tells
# the two apart (is_sliding).
SLIDING_SPLITS = 16
EPS = gl.constexpr(1e-5)
Q_GAIN = gl.constexpr(5.473006248474121)  # qk_scale_factor as an FP32 norm gain
# _long_split keeps no running softmax maximum (kv_waves.py). A score is at most
# this product, in log2 units: at 64, a million keys' sum of exp2(score) times
# an FP8 v stays below 2^93. FP32 holds 2^127, which leaves room for the FP8
# rounding of q and k.
assert Q_GAIN * HEAD * QK_SCALE < 64
HEAD_TASKS = KV_HEADS
MERGE_TASKS = Q_HEADS
# The most rows of a launch whose attn tasks hand their outputs to the merge
# as zero-sentinel words (zs_handoff): one request's verify of 7 draft
# tokens. fixed() sizes part_zs for them.
ZS_ROWS = 8


def regions(splits: int, zs_splits: int) -> tuple[tuple[str, int], ...]:
    """The regions of a row of launches of up to ``splits`` splits, and of up
    to ``zs_splits`` in launches with zero-sentinel words (:func:`stages`'
    ``zs``). Those put their LSE as tagged pairs in ``lse_zs``, not in
    ``lse``: a plain LSE word that another launch left there can have the
    bits of a later launch's tag, and a poll would take its stale
    neighbour."""
    heads, kv, group, head = int(Q_HEADS), int(KV_HEADS), int(GROUP), int(HEAD)
    return (
        ("part", splits * kv * group * head),  # FP32 words (half the region)
        ("lse", splits * heads // 2),  # FP32 words
        ("lse_zs", zs_splits * heads),  # FP32, tagged pairs
        ("pflag", splits * kv),  # a flag per attn task, in its request's first row
        ("z", heads * head // 2),  # BF16 pairs
    )


# The regions that hold plain words (Plan.words), in every launch. lse_zs
# holds tagged pairs.
WORDS = ("part", "lse")


def fixed(splits: int) -> tuple[tuple[str, int], ...]:
    """The fixed regions (``Plan.fixed``) of launches of up to ``splits``
    splits: ``part_zs``, the attn tasks' ``acc / l`` of up to ``ZS_ROWS``
    rows as zero-sentinel words (two a pair), ``SPLITS * 1024`` words a row
    of a launch of ``SPLITS`` splits."""
    kv, group, head = int(KV_HEADS), int(GROUP), int(HEAD)
    return (("part_zs", ZS_ROWS * splits * kv * group * head // 2),)


def zs_handoff(rows: int, chain: int) -> bool:
    """Whether the attn tasks of a launch of ``rows`` rows (requests of
    ``chain`` tokens) can hand their outputs to the merge as zero-sentinel
    words (:func:`stages`' ``zs``): from chains of 3 tokens, whose MFMA tiles
    of 32 rows or more hold each output in one lane, up to ``ZS_ROWS`` rows,
    the rows that ``part_zs`` holds. ``layer.layer_plan`` uses them on
    sliding layers only."""
    return chain >= 3 and rows <= ZS_ROWS


def stages(
    bases: dict[str, int],
    splits: int,
    rows: int,
    chain: int,
    own: bool,
    merge_heads: int,
    *,
    zs: bool,
    paired: bool,
) -> tuple[Stage, ...]:
    """Head, attn and merge of ``rows`` token rows (requests of ``chain``
    tokens), placed by ``bases``. Head and attn poll the launch's qkvg
    tasks (``own``), or read the projection that the previous launch's
    qnext tasks stored. A merge task takes ``merge_heads`` (1 or 2) q heads
    of one KV head: ``MERGE_TASKS // merge_heads`` tasks a row.

    With ``zs`` (:func:`zs_handoff`) the attn tasks hand their outputs to the
    merge as zero-sentinel words in the fixed region ``part_zs`` and their
    LSE as tagged pairs: the plan then carries :func:`fixed` of ``splits``
    splits or more.

    With ``paired`` an attn task takes two splits of its request's KV head, one
    a key group (:func:`_group_loop`): ``splits / 2`` tasks a request and KV
    head, which hand their outputs on as plain words and flags. A launch of
    one request then also has the ``attn_wide`` stage, as many tasks on the
    CTAs past the attn stage's: from ``WIDE_KEYS`` cached keys
    (``LONG_SPLIT_KEYS`` with an FP8 cache) they take every other split
    (:func:`attn_task`), below they do nothing."""
    if merge_heads not in (1, 2) or int(GROUP) % merge_heads:
        raise ValueError(f"a merge task takes 1 or 2 q heads, got {merge_heads}")
    if zs and not (zs_handoff(rows, chain) and merge_heads == 1):
        # part_zs holds ZS_ROWS rows: a launch of more would index past it.
        raise ValueError(
            "zero-sentinel words: chains of 3 tokens or more, up to "
            f"{ZS_ROWS} rows, one q head a merge task; got {rows} rows of "
            f"{chain}, {merge_heads} heads a merge task"
        )
    if paired and (zs or splits % 2):
        raise ValueError(
            "two splits an attn task: an even split count, plain words and "
            f"flags; got {splits} splits, zero-sentinel words {zs}"
        )
    head, attn, merge = placement(bases, ("head", "attn", "merge"))
    proj = ("qkvg",) if own else ()
    out = ("part_zs", "lse_zs") if zs else ("part", "lse", "pflag")
    tasks = rows // chain * int(KV_HEADS) * splits // (2 if paired else 1)
    wide = ()
    if paired and rows == chain:
        at = (attn + tasks) % GRID
        wide = (Stage("attn_wide", tasks, at, reads=proj, writes=out),)
    return (
        Stage("head", int(HEAD_TASKS) * rows, head, reads=proj),
        Stage("attn", tasks, attn, reads=proj, writes=out),
        *wide,
        Stage(
            "merge",
            int(MERGE_TASKS) // merge_heads * rows,
            merge,
            reads=out + ("gate",),
            writes=("z",),
            clears=("part_zs",) if zs else (),
        ),
    )


@gluon.constexpr_function
def _zs(plan, stage):
    """Whether stage ``stage`` (attn or merge) of ``plan`` hands off through
    zero-sentinel words (:func:`stages`' ``zs``)."""
    st = plan.plan.stage(stage)
    return "part_zs" in st.reads + st.writes


@gluon.constexpr_function
def has_paired_splits(plan, splits):
    """Whether the attn tasks of ``plan`` take two of its ``splits`` splits
    each, one a key group (:func:`stages`' ``paired``)."""
    p = plan.plan
    return 2 * p.stage("attn").tasks == p.rows // p.chain * int(KV_HEADS) * splits


@gluon.constexpr_function
def is_fp8(dtype):
    """Whether a KV cache of element type ``dtype`` is FP8, not BF16."""
    return dtype.primitive_bitwidth == 8


@gluon.constexpr_function
def has_long_splits(plan, splits, fp8):
    """Whether the attn tasks of ``plan`` take :func:`_long_split` from
    ``LONG_SPLIT_KEYS`` cached keys: one request, two splits a task
    (:func:`has_paired_splits`) and an FP8 cache (``fp8``). Two requests have
    no CTA without an attn task and keep the key groups."""
    p = plan.plan
    return fp8 and p.rows == p.chain and has_paired_splits(plan, splits)


@gluon.constexpr_function
def has_two_paired_requests(plan, splits):
    """Whether ``plan`` has two requests whose attn tasks take two splits each
    (:func:`has_paired_splits`)."""
    p = plan.plan
    return p.rows == 2 * p.chain and has_paired_splits(plan, splits)


@gluon.constexpr_function
def is_sliding(plan):
    """Whether ``plan`` is a sliding layer's launch: its attn stage has
    SLIDING_SPLITS tasks a request and KV head. False for a slice of a plan
    without that stage."""
    p = plan.plan
    if not p.has_stage("attn"):
        return False
    tasks = p.rows // p.chain * int(KV_HEADS) * SLIDING_SPLITS
    return p.stage("attn").tasks == tasks


@gluon.constexpr_function
def _zs_row_words(splits):
    """Words of a row in ``part_zs`` at ``splits`` splits."""
    return splits * int(KV_HEADS) * int(GROUP) * int(HEAD)


@gluon.constexpr_function
def _part_zs_fits(plan, splits):
    """Whether ``part_zs`` holds the words of every row of ``plan`` at
    ``splits`` splits."""
    return plan.plan.rows * _zs_row_words(splits) <= 2 * dict(plan.plan.fixed).get(
        "part_zs", 0
    )


@gluon.constexpr_function
def _lse_zs_fits(plan, splits):
    """Whether ``lse_zs`` holds a row's LSE pairs of ``splits`` splits."""
    return splits * int(Q_HEADS) <= dict(plan.plan.regions).get("lse_zs", 0)


@gluon.constexpr_function
def _attn_skips_ctas(plan):
    """Whether some CTAs of ``plan`` run no attn task (fewer tasks than
    CTAs)."""
    return plan.plan.stage("attn").tasks < plan.plan.grid


@gluon.constexpr_function
def _pair_layout(rank, nw):
    """Index layouts of polls of projection pairs: the last axis (half 0
    even, half 0 odd, half 1 even, half 1 odd) in one thread. ``rank`` 2:
    ``[32 pairs, 4]``; 3: ``[16 heads, 32 pairs, 4]``."""
    if rank == 2:
        return gl.BlockedLayout([1, 4], [64, 1], [nw, 1], [1, 0])
    return gl.BlockedLayout([1, 1, 4], [2, 32, 1], [nw, 1, 1], [2, 1, 0])


@gluon.jit
def _pair_index(pair, e, N: gl.constexpr, row0):
    """Partial-sum indices of values ``row0 + 2 pair`` and ``+ 1`` of a
    projection region of ``N`` rows a K half (``e``: the last axis)."""
    return (e // 2) * N + row0 + 2 * pair + e % 2


@gluon.jit
def _pair_values(got, e, AX: gl.constexpr):
    """(even, odd) BF16-rounded values (FP32) from the polled partial sums
    of :func:`_pair_index` (``e``: their last axis ``AX``): half 0 plus
    half 1."""
    x = got.to(gl.float32, bitcast=True)
    lo = gl.sum(gl.where(e % 2 == 0, x, 0.0), axis=AX)
    hi = gl.sum(gl.where(e % 2 == 1, x, 0.0), axis=AX)
    return lo.to(gl.bfloat16).to(gl.float32), hi.to(gl.bfloat16).to(gl.float32)


@gluon.jit
def _norm_rope(lo, hi, gain, cos_sin, pos, j, ROPE: gl.constexpr):
    """Per-head RMS norm over the 64 values (pairs ``j``), then RoPE, in
    FP32."""
    inv = gl.rsqrt(gl.sum(lo * lo + hi * hi, axis=0) / HEAD + EPS)
    lo = lo * inv * gain
    hi = hi * inv * gain
    if ROPE:
        # The row's offset grows with the position: int64.
        rope = cos_sin + pos.to(gl.int64) * HEAD
        c = gl.load(rope + j)
        s = gl.load(rope + HEAD // 2 + j)
        lo, hi = gl.fma(lo, c, -(hi * s)), gl.fma(hi, c, lo * s)
    return lo, hi


@gluon.jit
def head_stage(
    mb,
    task,
    seq_len,
    slot,
    k_cache,
    v_cache,
    cos_sin,
    proj,
    ROPE: gl.constexpr,
    OWN: gl.constexpr,
    STAGE: gl.constexpr,
):
    """Head task ``task``: k head ``task % 2`` of row ``task // 2`` to the KV
    cache. The projection comes from the launch's qkvg tasks (``OWN``), or
    from ``proj`` (int32 ``[rows, PROJ_WORDS]``: the previous launch's
    qnext tasks stored it).

    Args:
        seq_len: int32 ``[rows]``: ``L + 1`` for the row's token at position
            ``L``.
        slot: int32 or int64 ``[rows]``: KV cache slot of the row's token.
        k_cache, v_cache: BF16 or FP8 e4m3 (unit scale) ``[slots, 2, 64]``.
        cos_sin: FP32 ``[positions, 64]``: ``cos`` of the 32 pairs, then ``sin``
            (unused when ``ROPE`` is false).
    """
    kv_dtype: gl.constexpr = k_cache.dtype.element_ty
    mb.stamp(STAGE, trace.START)
    row, g, _ = schedule.row_task(mb.plan, task, HEAD_TASKS)
    mb = mb.row(row)
    pl: gl.constexpr = _pair_layout(2, gl.num_warps())
    j = gl.arange(0, HEAD // 2, gl.SliceLayout(1, pl))
    e = gl.arange(0, 4, gl.SliceLayout(0, pl))[None, :]
    pos = gl.load(seq_len + row) - 1
    slot_at = gl.load(slot + row).to(gl.int64) * KV_STRIDE + 2 * j
    k_at = _pair_index(j[:, None], e, GATE_ROW, K_ROW + g * HEAD)
    v_at = _pair_index(j[:, None], e, GATE_ROW, V_ROW + g * HEAD)
    if OWN:
        kw, vw = mb.poll_many(("qkvg", "qkvg"), (k_at, v_at))
    else:
        kw = gl.load(proj + row * PROJ_WORDS + k_at)
        vw = gl.load(proj + row * PROJ_WORDS + v_at)
    mb.stamp(STAGE, trace.READY)
    lo, hi = _pair_values(kw, e, 1)
    lo, hi = _norm_rope(lo, hi, 1.0, cos_sin, pos, j, ROPE)
    # The cache keeps the rotated k and the raw v, each rounded once.
    at = slot_at + g * HEAD
    gl.store(k_cache + at, lo.to(kv_dtype))
    gl.store(k_cache + at + 1, hi.to(kv_dtype))
    vlo, vhi = _pair_values(vw, e, 1)
    gl.store(v_cache + at, vlo.to(kv_dtype))
    gl.store(v_cache + at + 1, vhi.to(kv_dtype))
    mb.stamp(STAGE, trace.END)


@gluon.constexpr_function
def _layouts(nw, QM):
    """(qk MFMA, pv MFMA, K operand, V load) layouts for ``QM`` MFMA rows.

    With 32 rows or more (3+ token rows) the warps split the rows in two and
    the chunk's keys in ``nw / 2``: the softmax's row max and sum then cross
    half the warps, for keys loaded by two warps each. Splitting the rows in
    four loses more to the duplicated key loads than it gains. One
    or two token rows are 16 MFMA rows, a single row tile."""
    rw = 2 if QM >= 32 else 1
    qk_mma = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[rw, nw // rw],
    )
    pv_mma = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 16],
        transposed=True,
        warps_per_cta=[rw, nw // rw],
    )
    k_layout = gl.DotOperandLayout(1, qk_mma, 8)
    v_load = gl.BlockedLayout([1, 8], [8, 8], [nw, 1], [1, 0])
    return qk_mma, pv_mma, k_layout, v_load


@gluon.constexpr_function
def _copy_layout(nw, bits):
    """Rows of a ``[BN, 64]`` chunk of K or V for the direct-to-LDS copies:
    16 bytes a thread, the widest copy gfx950 has (it has no 8-byte one,
    which 8 FP8 elements would need)."""
    per = 128 // bits
    return gl.BlockedLayout(
        [1, per], [64 // (HEAD // per), HEAD // per], [nw, 1], [1, 0]
    )


@gluon.jit
def _chunk_keys(c0, hi, v_load: gl.constexpr):
    """Key positions of chunk ``c0 ..``, one per row of ``v_load``. Positions
    from ``hi`` repeat the split's last key (or key 0): an async copy leaves
    masked lanes' LDS unwritten, and stale bits could be NaN in V, where
    ``0 * NaN`` would poison the sum. Their scores are masked to -inf."""
    j = c0 + gl.arange(0, BN, gl.SliceLayout(1, v_load))
    return gl.maximum(gl.minimum(j, hi - 1), 0)


@gluon.jit
def _load_pages(table, c0, hi, v_load: gl.constexpr):
    """The pages of chunk ``c0 ..``'s keys.

    A wave's loads, the copies to LDS included, retire in issue order
    (``vmcnt``): reading a page loaded after some chunk's copies would wait
    for those copies too. So the pages load before the copies of the chunk
    ahead of the one they locate, and a chunk's copies wait only for older
    loads. A plain load: a volatile one waited for every outstanding load
    (``vmcnt(0)``) right after it."""
    return gl.load(table + _chunk_keys(c0, hi, v_load) // PAGE)


@gluon.jit
def _issue_kv(
    k_ring, v_ring, slot, page, k_cache, v_cache, g, c0, hi, dv, v_load: gl.constexpr
):
    """Copy chunk ``c0 ..``'s keys and values ``[BN, 64]`` (the cache's dtype)
    at ``page`` (:func:`_load_pages`) into ring slot ``slot``, as one commit
    group, straight to LDS: the compiler's waits for register loads do not
    drain it, so the ring keeps two chunks in flight across the loop."""
    # A chunk past the split's end copies the split's last key again (its
    # scores are masked) instead of skipping its copies: a copy under a branch
    # would make the compiler wait for every outstanding load after it.
    j = _chunk_keys(c0, hi, v_load)
    row = (page.to(gl.int64) * PAGE + j % PAGE) * KV_STRIDE + g * HEAD
    at = row[:, None] + dv[None, :]
    gl.amd.cdna4.async_copy.global_load_to_shared(k_ring.index(slot), k_cache + at)
    gl.amd.cdna4.async_copy.global_load_to_shared(v_ring.index(slot), v_cache + at)
    gl.amd.cdna4.async_copy.commit_group()


@gluon.jit
def softmax_step(
    q, keys, values, valid, m, l, acc, p_layout: gl.constexpr, scale: gl.constexpr
):
    """One chunk of the online base-2 softmax: ``keys [D, N]`` and
    ``values [N, D]`` (an operand layout and LDS), where ``valid [QM, N]``."""
    pv_mma: gl.constexpr = acc.type.layout
    scores = gl.zeros([q.shape[0], keys.shape[1]], gl.float32, valid.type.layout)
    scores = gl.amd.cdna4.mfma(q, keys, scores)
    scores = gl.where(valid, scores * scale, float("-inf"))
    m_new = gl.maximum(m, gl.max(scores, axis=1))
    m_safe = gl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = gl.exp2(m - m_safe)
    p = gl.exp2(scores - m_safe[:, None])
    l = l * alpha + gl.sum(p, axis=1)
    pv = gl.zeros(acc.shape, gl.float32, pv_mma)
    pv = gl.amd.cdna4.mfma(gl.convert_layout(p.to(gl.bfloat16), p_layout), values, pv)
    acc = acc * gl.convert_layout(alpha, gl.SliceLayout(1, pv_mma))[:, None] + pv
    return m_new, l, acc


@gluon.constexpr_function
def _group_layouts(nw):
    """(qk MFMA, pv MFMA) layouts of ``[key group, row, ...]`` tensors for
    :func:`_group_loop`: two key groups (the batch dimension) of ``nw / 2``
    warps, each warp 16 MFMA rows, so a warp's softmax max, sum and
    probabilities stay in the warp: no LDS round trip or barrier a chunk."""
    qk3 = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[2, nw // 2, 1],
    )
    pv3 = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 16],
        transposed=True,
        warps_per_cta=[2, nw // 2, 1],
    )
    return qk3, pv3


@gluon.jit
def _key_quarters(x):
    """``x [G, QM, 64]`` as its four ``[G, QM, 16]`` key quarters, in key
    order. A quarter is one K step of the PV MFMA; the 4 quarters sit in
    each thread's registers, so this only renames registers."""
    G: gl.constexpr = x.shape[0]
    QM: gl.constexpr = x.shape[1]
    y = gl.reshape(
        gl.permute(gl.reshape(x, [G, QM, 4, 16]), [0, 1, 3, 2]), [G, QM, 16, 2, 2]
    )
    even, odd = gl.split(y)  # quarter % 2
    q0, q2 = gl.split(even)  # quarter // 2
    q1, q3 = gl.split(odd)
    return q0, q1, q2, q3


@gluon.jit
def _group_qk(q_w, k_slot, qk3: gl.constexpr, k3: gl.constexpr, FP8QK: gl.constexpr):
    """The QK products ``[G, QM, KW]`` of every key group's own keys: ``q_w``
    times the chunk's keys in LDS ``k_slot [BN, 64]``."""
    G: gl.constexpr = q_w.shape[0]
    QM: gl.constexpr = q_w.shape[1]
    KW: gl.constexpr = BN // G
    keys = k_slot.reshape([G, KW, HEAD]).permute([0, 2, 1]).load(k3)
    if not FP8QK:
        keys = keys.to(gl.bfloat16)  # a BF16 cache's keys as they are
    scores = gl.zeros([G, QM, KW], gl.float32, qk3)
    return gl.amd.cdna4.mfma(q_w, keys, scores)


@gluon.jit
def _group_softmax(scores, valid, m, l, MASK: gl.constexpr):
    """The online softmax of every key group's own keys from their QK
    products ``scores [G, QM, KW]`` (``valid [G, QM, KW]`` used only when
    ``MASK``): the new running max and sum, the probabilities ``p`` and the
    running output's scale ``alpha``. :func:`_group_pv` finishes the step."""
    if MASK:
        scores = gl.where(valid, scores * QK_SCALE, float("-inf"))
    else:
        scores = scores * QK_SCALE
    m_new = gl.maximum(m, gl.max(scores, axis=2))
    m_safe = gl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = gl.exp2(m - m_safe)
    p = gl.exp2(scores - m_safe[:, :, None])
    l = l * alpha + gl.sum(p, axis=2)
    return m_new, l, p, alpha


@gluon.jit
def _group_pv(p, alpha, v_slot, acc, p_layout: gl.constexpr):
    """``acc alpha + p V`` for the values in LDS ``v_slot [G, KW, 64]`` (the
    cache's dtype).

    The values load a K step (16 keys) at a time, each right before its
    MFMA, instead of the whole chunk at once: a quarter of the registers
    hold them. The 4 MFMAs accumulate in key order, as one K = 64 MFMA
    does."""
    pv3: gl.constexpr = acc.type.layout
    v3: gl.constexpr = gl.DotOperandLayout(1, pv3, 4)
    pv = gl.zeros(acc.shape, gl.float32, pv3)
    quarters = _key_quarters(p.to(gl.bfloat16))
    for t in gl.static_range(4):
        values = v_slot.slice(16 * t, 16, dim=1).load(v3).to(gl.bfloat16)
        pv = gl.amd.cdna4.mfma(gl.convert_layout(quarters[t], p_layout), values, pv)
    return acc * gl.convert_layout(alpha, gl.SliceLayout(2, pv3))[:, :, None] + pv


@gluon.constexpr_function
def _k_ring_layout(bits):
    """The K ring's layout. A lane reads 8 dims of one key for the QK MFMA,
    so with 64-byte FP8 rows the lanes of keys ``j``, ``j + 4``, ``j + 8``,
    ``j + 12`` hit the same LDS banks (4-way conflicts). The FP8 rows' 16-byte blocks are
    XOR-swizzled by ``(key // 4) % 4``; the copies place them so. A BF16 row
    is 128 bytes and keeps the plain layout (its whole-page copies)."""
    if bits == 8:
        return gl.SwizzledSharedLayout(16, 4, 4, [1, 0])
    return gl.SwizzledSharedLayout(1, 1, 1, [1, 0])


@gluon.constexpr_function
def _page_copy_layout(nw):
    """A ``[PAGE, 64]`` BF16 tile of one page: 16 bytes a thread."""
    return gl.BlockedLayout([1, 8], [64 // nw, 8], [nw, 1], [1, 0])


@gluon.jit
def _issue_page(ring, cache, page, c, hi, g, offs, half: gl.constexpr, slot):
    """Copy the page of keys ``c .. c + 64`` (entry ``page``) into half
    ``half`` of ring slot ``slot``, through a descriptor at the page: the
    page's address stays in SGPRs and ``offs`` is the same for every page.
    The descriptor ends at key ``hi``, so later keys read as zero (their
    scores are masked) at no cost."""
    # The clamp compiles to a VALU v_med3: back to an SGPR, or every copy
    # would loop over the lanes' descriptors.
    n = wave_uniform_i32(gl.minimum(gl.maximum(hi - c, 0), PAGE))
    at = cache + wave_uniform_i32(page).to(gl.int64) * (PAGE * KV_STRIDE)
    ELEM_BYTES: gl.constexpr = cache.dtype.element_ty.primitive_bitwidth // 8
    desc = cdna4.buffer.make_buffer_descriptor(at, n * (KV_STRIDE * ELEM_BYTES))
    cdna4.buffer.load_to_shared(
        ring.index(slot).slice(half * PAGE, PAGE), desc, offs, soffset=g * HEAD
    )


@gluon.jit
def _issue_chunk(k_ring, v_ring, slot, pa, pb, k_cache, v_cache, g, c0, hi, offs):
    """Chunk ``c0 ..``'s two pages (entries ``pa``, ``pb``) of K and V into
    ring slot ``slot``, as one commit group."""
    _issue_page(k_ring, k_cache, pa, c0, hi, g, offs, 0, slot)
    _issue_page(v_ring, v_cache, pa, c0, hi, g, offs, 0, slot)
    _issue_page(k_ring, k_cache, pb, c0 + PAGE, hi, g, offs, 1, slot)
    _issue_page(v_ring, v_cache, pb, c0 + PAGE, hi, g, offs, 1, slot)
    gl.amd.cdna4.async_copy.commit_group()


@gluon.jit
def _group_loop(
    q,
    q8,
    k_ring,
    v_ring,
    table,
    k_cache,
    v_cache,
    g,
    lo,
    hi,
    pa,
    pb,
    offs,
    pages,
    dv,
    cl: gl.constexpr,
    FP8QK: gl.constexpr,
    PAGES: gl.constexpr,
):
    """A full layer's cached keys ``lo .. hi`` (the ring holds chunks 0 and
    1; ``pa``, ``pb`` (``PAGES``) or ``pages`` locate chunk 2). Key group
    ``w`` takes keys ``KW w ..`` of each chunk with its own softmax state.
    With ``FP8QK`` (an FP8 ring) the products take ``q8``, q rounded once to
    the cache's FP8, and the keys as stored; else BF16 ``q`` and the keys as
    BF16. A BF16 cache's chunks copy a page at a time (``PAGES``, whole-page
    splits); an FP8 page's ``[64, 64]`` tile is half of what 8 warps copy at
    16 bytes a thread, so FP8 keeps the per-key copies. Only the split's
    last chunk is masked. Returns each group's running max, sum and output
    (``[2, QM]``, ``[2, QM]``, ``[2, QM, 64]``): :func:`_group_combine`
    merges them."""
    nw: gl.constexpr = gl.num_warps()
    QM: gl.constexpr = q.shape[0]
    G: gl.constexpr = 2
    KW: gl.constexpr = BN // G
    qk3: gl.constexpr = _group_layouts(nw)[0]
    pv3: gl.constexpr = _group_layouts(nw)[1]
    QKW: gl.constexpr = 16 if FP8QK else 8
    q3l: gl.constexpr = gl.DotOperandLayout(0, qk3, QKW)
    k3: gl.constexpr = gl.DotOperandLayout(1, qk3, QKW)
    p3: gl.constexpr = gl.DotOperandLayout(0, pv3, 4)
    # Every group's copy of q: one conversion, then a broadcast in registers.
    if FP8QK:
        # q rounded once from FP32 to the cache's FP8 (as the regular path's
        # prologue does for an FP8 cache), for FP8 x FP8 products.
        q_w = gl.convert_layout(q8, gl.SliceLayout(0, q3l))
        q_w, _ = gl.broadcast(
            q_w[None, :, :], gl.zeros([G, QM, HEAD], k_ring.dtype, q3l)
        )
    else:
        q_w = gl.convert_layout(q, gl.SliceLayout(0, q3l))
        q_w = q_w[None, :, :] + gl.zeros([G, QM, HEAD], gl.bfloat16, q3l)
    ww = gl.arange(0, G, gl.SliceLayout(1, gl.SliceLayout(2, qk3)))[:, None, None]
    jw = gl.arange(0, KW, gl.SliceLayout(0, gl.SliceLayout(1, qk3)))[None, None, :]
    m_w = gl.full([G, QM], float("-inf"), gl.float32, gl.SliceLayout(2, qk3))
    l_w = gl.zeros([G, QM], gl.float32, gl.SliceLayout(2, qk3))
    acc_w = gl.zeros([G, QM, HEAD], gl.float32, pv3)
    # Chunk 0's QK before the loop (chunks 0 and 1 are in flight). Iteration
    # i then runs chunk i's softmax, chunk i + 1's QK and chunk i's PV, so
    # chunk i + 1's QK MFMAs overlap chunk i's softmax-to-PV chain. Every
    # running state (max, sum, output) still takes the chunks in order.
    gl.amd.cdna4.async_copy.wait_group(1)
    gl.barrier()
    scores = _group_qk(q_w, k_ring.index(0), qk3, k3, FP8QK)
    i = 0
    for c0 in range(lo, hi, BN):
        valid = c0 + ww * KW + jw < hi  # [G, 1, KW]: every row attends every key
        # As attn_stage's loop: every wave is done with the slot the next
        # copy refills (chunk i - 1's: its keys were read for the QK in
        # iteration i - 2, its values by the PV in iteration i - 1), then
        # chunk i + 3's pages and chunk i + 2's copies.
        gl.barrier()
        if PAGES:
            na = kv_waves.page_of(table, c0 + 3 * BN, hi)
            nb = kv_waves.page_of(table, c0 + 3 * BN + PAGE, hi)
            _issue_chunk(
                k_ring,
                v_ring,
                (i + 2) % NBUF,
                pa,
                pb,
                k_cache,
                v_cache,
                g,
                c0 + 2 * BN,
                hi,
                offs,
            )
            pa = na
            pb = nb
        else:
            pages3 = _load_pages(table, c0 + 3 * BN, hi, cl)
            _issue_kv(
                k_ring,
                v_ring,
                (i + 2) % NBUF,
                pages,
                k_cache,
                v_cache,
                g,
                c0 + 2 * BN,
                hi,
                dv,
                cl,
            )
            pages = pages3
        # Only the split's last chunk has keys past its end.
        if c0 + BN > hi:
            m_w, l_w, p, alpha = _group_softmax(scores, valid, m_w, l_w, True)
        else:
            m_w, l_w, p, alpha = _group_softmax(scores, valid, m_w, l_w, False)
        if c0 + BN < hi:
            # Chunk i + 1 has landed once only chunk i + 2's copies are
            # outstanding; every wave sees every wave's copies after the
            # barrier. (lo and hi are uniform: all waves take this branch.)
            gl.amd.cdna4.async_copy.wait_group(1)
            gl.barrier()
            scores = _group_qk(q_w, k_ring.index((i + 1) % NBUF), qk3, k3, FP8QK)
        acc_w = _group_pv(
            p, alpha, v_ring.index(i % NBUF).reshape([G, KW, HEAD]), acc_w, p3
        )
        i += 1
    gl.amd.cdna4.async_copy.wait_group(0)
    return m_w, l_w, acc_w


@gluon.jit
def _group_combine(m_w, l_w, acc_w, m, l, acc):
    """The key groups' states (:func:`_group_loop`) into one: their LSE
    merge, once. Returns the merged running max, sum and output in the
    layouts of ``m``, ``l`` and ``acc`` (which hold no keys yet)."""
    pv3: gl.constexpr = acc_w.type.layout
    m_max = gl.max(m_w, axis=0)
    m_safe = gl.where(m_max == float("-inf"), 0.0, m_max)
    scale = gl.exp2(m_w - m_safe[None, :])
    l_sum = gl.sum(l_w * scale, axis=0)
    acc_w = acc_w * gl.convert_layout(scale, gl.SliceLayout(2, pv3))[:, :, None]
    acc_sum = gl.sum(acc_w, axis=0)
    return (
        gl.convert_layout(m_max, m.type.layout),
        gl.convert_layout(l_sum, l.type.layout),
        gl.convert_layout(acc_sum, acc.type.layout),
    )


@gluon.jit
def _group_own_step(q, cur_k, cur_v, m_w, l_w, acc_w, C: gl.constexpr):
    """The launch's tokens as keys of key group 1 (the request's last split):
    token ``u`` is the key at ``L0 + u``; row ``t`` attends ``u <= t``. One
    step of K = 16 with BF16 ``q``, as the splits without key groups take
    them, against each group's copy of the launch's k and v (``cur_k``,
    ``cur_v`` ``[2 x 16, 64]``). Group 0's keys are all masked: its max and
    sum do not change and its output gains +0.0. Returns the groups'
    states (:func:`_group_loop`) with the step folded in."""
    nw: gl.constexpr = gl.num_warps()
    QM: gl.constexpr = q.shape[0]
    G: gl.constexpr = 2
    KT: gl.constexpr = cur_k.shape[0] // G
    qk3: gl.constexpr = _group_layouts(nw)[0]
    pv3: gl.constexpr = _group_layouts(nw)[1]
    q3l: gl.constexpr = gl.DotOperandLayout(0, qk3, 8)
    q_w = gl.convert_layout(q, gl.SliceLayout(0, q3l))
    q_w = q_w[None, :, :] + gl.zeros([G, QM, HEAD], gl.bfloat16, q3l)
    keys = cur_k.reshape([G, KT, HEAD]).permute([0, 2, 1])
    keys = keys.load(gl.DotOperandLayout(1, qk3, 8))
    scores = gl.zeros([G, QM, KT], gl.float32, qk3)
    scores = gl.amd.cdna4.mfma(q_w, keys, scores)
    w = gl.arange(0, G, gl.SliceLayout(1, gl.SliceLayout(2, qk3)))[:, None, None]
    t = gl.arange(0, QM, gl.SliceLayout(0, gl.SliceLayout(2, qk3)))[None, :, None]
    u = gl.arange(0, KT, gl.SliceLayout(0, gl.SliceLayout(1, qk3)))[None, None, :]
    own = (w == G - 1) & (u <= gl.minimum(t // GROUP, C - 1)) & (u < C)
    m_w, l_w, p, alpha = _group_softmax(scores, own, m_w, l_w, True)
    values = cur_v.reshape([G, KT, HEAD]).load(gl.DotOperandLayout(1, pv3, 4))
    pv = gl.zeros(acc_w.shape, gl.float32, pv3)
    p3: gl.constexpr = gl.DotOperandLayout(0, pv3, 4)
    pv = gl.amd.cdna4.mfma(gl.convert_layout(p.to(gl.bfloat16), p3), values, pv)
    acc_w = acc_w * gl.convert_layout(alpha, gl.SliceLayout(2, pv3))[:, :, None] + pv
    return m_w, l_w, acc_w


@gluon.jit
def _group_publish(
    mb, m_w, l_w, acc_w, base, g, s, C: gl.constexpr, SPLITS: gl.constexpr
):
    """The splits of task ``s`` of two splits a task (key group ``w``'s is
    split ``2 s + w``), as attn_stage publishes a split: FP32 ``acc / l``
    of the 8 q heads of KV head ``g`` of every row of the request (rows from
    ``base``) and their LSE as plain words, then both splits' flags, with
    one wait for the stores and one barrier (branch-free flags up to 8 rows:
    :func:`puts.raise_flags`)."""
    nw: gl.constexpr = gl.num_warps()
    QM: gl.constexpr = acc_w.shape[1]
    qk3: gl.constexpr = _group_layouts(nw)[0]
    pv3: gl.constexpr = _group_layouts(nw)[1]
    l_acc = gl.convert_layout(l_w, gl.SliceLayout(2, pv3))
    out = acc_w / gl.where(l_acc > 0, l_acc, 1.0)[:, :, None]
    lse = gl.where(l_w > 0, m_w + gl.log2(gl.where(l_w > 0, l_w, 1.0)), float("-inf"))
    w = gl.arange(0, 2, gl.SliceLayout(1, gl.SliceLayout(2, pv3)))[:, None, None]
    r = gl.arange(0, QM, gl.SliceLayout(0, gl.SliceLayout(2, pv3)))[None, :, None]
    c = gl.arange(0, HEAD, gl.SliceLayout(0, gl.SliceLayout(1, pv3)))[None, None, :]
    part = (((2 * s + w) * KV_HEADS + g) * GROUP + r % GROUP) * HEAD + c
    mb.store_words(
        "part",
        2 * mb.row_offset(base + r // GROUP) + part,
        out,
        # (w >= 0) and (c >= 0) are always true: they broadcast the row mask
        # to the tile.
        mask=(w >= 0) & (r < C * GROUP) & (c >= 0),
    )
    w2 = gl.arange(0, 2, gl.SliceLayout(1, gl.SliceLayout(2, qk3)))[:, None]
    q2 = gl.arange(0, QM, gl.SliceLayout(0, gl.SliceLayout(2, qk3)))[None, :]
    mb.store_words(
        "lse",
        2 * mb.row_offset(base + q2 // GROUP)
        + (2 * s + w2) * Q_HEADS
        + g * GROUP
        + q2 % GROUP,
        lse,
        mask=(w2 >= 0) & (q2 < C * GROUP),
    )
    f = mb.row_offset(base) + g * SPLITS + 2 * s
    puts.raise_flags(mb, "pflag", (f, f + 1), (True, True))


@gluon.jit
def _publish_split(
    mb,
    m,
    l,
    acc,
    base,
    g,
    s,
    C: gl.constexpr,
    SPLITS: gl.constexpr,
    STAGE: gl.constexpr,
):
    """Split ``s`` of KV head ``g`` from its running max, sum and output:
    FP32 ``acc / l`` of the 8 q heads of every row of the request (rows from
    ``base``) and their LSE, as plain words and the split's flag, or (the
    plan's handoff) as zero-sentinel words and tagged pairs."""
    qk_mma: gl.constexpr = m.type.layout.parent
    pv_mma: gl.constexpr = acc.type.layout
    QM: gl.constexpr = acc.shape[0]
    qi = gl.arange(0, QM, gl.SliceLayout(1, qk_mma))
    l_acc = gl.convert_layout(l, gl.SliceLayout(1, pv_mma))
    out = acc / gl.where(l_acc > 0, l_acc, 1.0)[:, None]
    lse = gl.where(l > 0, m + gl.log2(gl.where(l > 0, l, 1.0)), float("-inf"))
    r = gl.arange(0, QM, gl.SliceLayout(1, pv_mma))
    c = gl.arange(0, HEAD, gl.SliceLayout(0, pv_mma))
    part = ((s * KV_HEADS + g) * GROUP + r[:, None] % GROUP) * HEAD + c[None, :]
    if _zs(mb.plan, STAGE):
        gl.static_assert(
            _part_zs_fits(mb.plan, SPLITS), "part_zs holds ZS_ROWS rows of words"
        )
        gl.static_assert(
            _lse_zs_fits(mb.plan, SPLITS), "lse_zs holds a row's LSE pairs"
        )
        # Zero-sentinel words, each its own flag (row r's start at word
        # r * _zs_row_words(SPLITS)), and the LSE as tagged pairs: no wait
        # for the stores, no barrier, no flag.
        mb.store_zs(
            "part_zs",
            (base + r[:, None] // GROUP) * _zs_row_words(SPLITS) + part,
            out,
            # (c >= 0) is always true: it broadcasts the row mask to the tile.
            mask=(r < C * GROUP)[:, None] & (c >= 0)[None, :],
        )
        puts.put(
            mb,
            "lse_zs",
            mb.row_offset(base + qi // GROUP) + s * Q_HEADS + g * GROUP + qi % GROUP,
            lse,
            mask=qi < C * GROUP,
        )
    else:
        # Plain words (row r's copy starts at word 2 row_offset(r)), then the
        # flag.
        mb.store_words(
            "part",
            2 * mb.row_offset(base + r[:, None] // GROUP) + part,
            out,
            # (c >= 0) is always true: it broadcasts the row mask to the tile.
            mask=(r < C * GROUP)[:, None] & (c >= 0)[None, :],
        )
        mb.store_words(
            "lse",
            2 * mb.row_offset(base + qi // GROUP)
            + s * Q_HEADS
            + g * GROUP
            + qi % GROUP,
            lse,
            mask=qi < C * GROUP,
        )
        puts.raise_flag(mb, "pflag", mb.row_offset(base) + g * SPLITS + s)


@gluon.jit
def _first_chunks(
    k_ring,
    v_ring,
    table,
    k_cache,
    v_cache,
    g,
    lo,
    hi,
    offs,
    dv,
    cl: gl.constexpr,
    PAGES: gl.constexpr,
):
    """Issue the copies of chunks 0 and 1 of the keys ``lo .. hi`` and load
    chunk 2's pages, as :func:`_group_loop` starts from: its ``pa`` and
    ``pb`` (with ``PAGES``) and ``pages``."""
    pa = hi * 0
    pb = hi * 0
    pages = gl.zeros([BN], gl.int32, gl.SliceLayout(1, cl))
    if PAGES:
        p0a = kv_waves.page_of(table, lo, hi)
        p0b = kv_waves.page_of(table, lo + PAGE, hi)
        p1a = kv_waves.page_of(table, lo + BN, hi)
        p1b = kv_waves.page_of(table, lo + BN + PAGE, hi)
        pa = kv_waves.page_of(table, lo + 2 * BN, hi)
        pb = kv_waves.page_of(table, lo + 2 * BN + PAGE, hi)
        _issue_chunk(k_ring, v_ring, 0, p0a, p0b, k_cache, v_cache, g, lo, hi, offs)
        c1 = lo + BN
        _issue_chunk(k_ring, v_ring, 1, p1a, p1b, k_cache, v_cache, g, c1, hi, offs)
    else:
        page0 = _load_pages(table, lo, hi, cl)
        page1 = _load_pages(table, lo + BN, hi, cl)
        pages = _load_pages(table, lo + 2 * BN, hi, cl)
        _issue_kv(k_ring, v_ring, 0, page0, k_cache, v_cache, g, lo, hi, dv, cl)
        _issue_kv(k_ring, v_ring, 1, page1, k_cache, v_cache, g, lo + BN, hi, dv, cl)
    return pa, pb, pages


@gluon.jit
def _ring_keys(
    q,
    k_ring,
    v_ring,
    table,
    k_cache,
    v_cache,
    g,
    lo,
    hi,
    pages,
    dv,
    cl: gl.constexpr,
    row_first,
    m,
    l,
    acc,
    k_layout: gl.constexpr,
    v_layout: gl.constexpr,
    p_layout: gl.constexpr,
):
    """The cached keys ``lo .. hi`` in chunks of ``BN`` through the ring (it
    holds chunks 0 and 1, ``pages`` locates chunk 2), every warp on its share
    of each chunk. Returns ``m``, ``l`` and ``acc`` with the keys folded in."""
    qk_mma: gl.constexpr = row_first.type.layout.parent
    i = 0
    for c0 in range(lo, hi, BN):
        js = c0 + gl.arange(0, BN, gl.SliceLayout(0, qk_mma))
        valid = (js[None, :] < hi) & (js[None, :] >= row_first[:, None])
        # Every wave is done with the slot the next copy refills (chunk
        # i - 1's); then the pages of chunk i + 3 and chunk i + 2's copies
        # (at pages loaded before chunk i + 1's) go before this chunk's math.
        gl.barrier()
        pages3 = _load_pages(table, c0 + 3 * BN, hi, cl)
        _issue_kv(
            k_ring,
            v_ring,
            (i + 2) % NBUF,
            pages,
            k_cache,
            v_cache,
            g,
            c0 + 2 * BN,
            hi,
            dv,
            cl,
        )
        pages = pages3
        # Chunk i's group is complete once at most two are outstanding.
        gl.amd.cdna4.async_copy.wait_group(2)
        gl.barrier()
        keys = k_ring.index(i % NBUF).permute([1, 0]).load(k_layout)
        values = v_ring.index(i % NBUF).load(v_layout)
        m, l, acc = softmax_step(
            q,
            keys.to(gl.bfloat16),
            values.to(gl.bfloat16),
            valid,
            m,
            l,
            acc,
            p_layout,
            QK_SCALE,
        )
        i += 1
    # No copy may still write LDS when the launch moves on.
    gl.amd.cdna4.async_copy.wait_group(0)
    return m, l, acc


@gluon.jit
def _pair_words(
    g, C: gl.constexpr, QM: gl.constexpr, KT: gl.constexpr, nw: gl.constexpr
):
    """The projection pairs of attn_stage's KV head ``g``: q of its 8 heads of
    every row (MFMA row r: token ``q_tok``, words ``q_at``) and the launch's
    k and v (row u: token ``k_tok``, words ``k_at`` and ``v_at``), as
    :func:`_pair_index` numbers them within a token's projection row. ``qp``
    is the pair and ``eq`` the last axis (:func:`_pair_values`). A thread
    holds one pair, 32 lanes a head: the norm sums in head_stage's order."""
    q3: gl.constexpr = _pair_layout(3, nw)
    ql: gl.constexpr = gl.SliceLayout(2, q3)
    qr = gl.arange(0, QM, gl.SliceLayout(1, ql))[:, None]
    qp = gl.arange(0, HEAD // 2, gl.SliceLayout(0, ql))[None, :]
    eq = gl.arange(0, 4, gl.SliceLayout(0, gl.SliceLayout(1, q3)))[None, None, :]
    q_tok = gl.minimum(qr // GROUP, C - 1)
    q_head = qr % GROUP
    kr = gl.arange(0, KT, gl.SliceLayout(1, ql))[:, None]
    k_tok = gl.minimum(kr, C - 1)
    q_at = _pair_index(
        qp[:, :, None], eq, GATE_ROW, ((g * GROUP + q_head) * HEAD)[:, :, None]
    )
    k_at = _pair_index(qp[:, :, None], eq, GATE_ROW, K_ROW + g * HEAD)
    v_at = _pair_index(qp[:, :, None], eq, GATE_ROW, V_ROW + g * HEAD)
    return q_tok, k_tok, qp, eq, q_at, k_at, v_at


@gluon.jit
def _rope_rows(cos_sin, L0, q_tok, k_tok, qp):
    """cos and sin of the q and k pairs of :func:`_pair_words`, from the
    rows of the positions ``L0 + token``."""
    # Row L0's offset grows with the position (int64); the launch's rows
    # past it are in-tile offsets.
    rope = cos_sin + L0.to(gl.int64) * HEAD
    cq = gl.load(rope + q_tok * HEAD + qp)
    sq = gl.load(rope + q_tok * HEAD + HEAD // 2 + qp)
    ck = gl.load(rope + k_tok * HEAD + qp)
    sk = gl.load(rope + k_tok * HEAD + HEAD // 2 + qp)
    return cq, sq, ck, sk


@gluon.jit
def _runs_wide_tasks(n, FP8: gl.constexpr):
    """Whether the ``attn_wide`` tasks of a launch run at ``n`` cached keys
    (``FP8``: of an FP8 cache). attn_task starts the tasks by it, and
    attn_stage cuts the keys of an FP8 cache by it: if the two disagreed, the
    merge would wait for a split that no task publishes. An SGPR, so that the
    stage's CTAs branch on a scalar."""
    start: gl.constexpr = LONG_SPLIT_KEYS if FP8 else WIDE_KEYS
    return wave_uniform_i32((n >= start).to(gl.int32)) != 0


@gluon.jit
def attn_task(plan: gl.constexpr, length, FP8: gl.constexpr):
    """``(task, half, active)`` of attn_stage on this CTA, for a plan with two
    splits a task (:func:`has_paired_splits`). ``length`` is ``seq_len`` of
    the launch's first row. An ``attn_wide`` task (:func:`stages`) is the
    attn task of its index with ``half`` 1, active only from ``WIDE_KEYS``
    cached keys (``LONG_SPLIT_KEYS`` with ``FP8``, an FP8 cache); the attn
    tasks have ``half`` 0."""
    task, active = schedule.stage_task(plan, "attn")
    half = 0
    if schedule.has_stage(plan, "attn_wide"):
        wide_task, on_wide = schedule.stage_task(plan, "attn_wide")
        # A branch: the attn stage's CTAs do not wait for the length here.
        if on_wide:
            task = wide_task
            half = 1
            active = _runs_wide_tasks(length - 1, FP8)
    return task, half, active


@gluon.jit
def paired_lengths(plan: gl.constexpr, seq_len, SPLITS: gl.constexpr):
    """The cached lengths of a launch's two requests when their attn tasks
    take two splits each (:func:`has_paired_splits`), else ``()``."""
    if has_two_paired_requests(plan, SPLITS):
        C: gl.constexpr = schedule.chain(plan)
        return gl.load(seq_len) - 1, gl.load(seq_len + C) - 1
    else:
        return ()


@gluon.jit
def _stamp(mb, half, STAGE: gl.constexpr, point: gl.constexpr):
    """Trace ``point`` of an attn task under ``STAGE``. In a plan with the stage
    ``attn_wide``, a task with ``half`` 1 is of that stage."""
    if not trace.disabled(mb.trace):
        if schedule.has_stage(mb.plan, "attn_wide"):
            if half == 0:
                mb.stamp(STAGE, point)
            else:
                mb.stamp("attn_wide", point)
        else:
            mb.stamp(STAGE, point)


@gluon.jit
def _split_of(task, half):
    """The ``(KV head, split)`` of attn task ``task`` (``half`` 0) or
    attn_wide task ``task`` (``half`` 1) in :func:`_long_split`. Tasks 8
    apart are on one XCD (CTAs go to the 8 XCDs in turn) and take the two KV
    heads of the same keys, whose bytes share cache lines."""
    return task // 8 % KV_HEADS, task // 16 * 16 + task % 8 * 2 + half


@gluon.jit
def _split_keys(n, s, SPLITS: gl.constexpr):
    """The keys ``lo .. hi`` of split ``s`` of ``n`` cached keys in
    :func:`_long_split`: whole chunks (``kv_waves.CHUNK``), the last one
    clipped to ``n``. Splits have equally many, the first ones one more, and
    odd splits ``LATE_CHUNKS`` less."""
    gl.static_assert(
        LONG_SPLIT_KEYS // kv_waves.CHUNK >= SPLITS // 2 * LATE_CHUNKS,
        "an odd split has no chunk to give up",
    )
    chunks = (n + kv_waves.CHUNK - 1) // kv_waves.CHUNK
    chunks += SPLITS // 2 * LATE_CHUNKS
    each = chunks // SPLITS
    more = chunks % SPLITS
    first = s * each + gl.minimum(s, more) - s // 2 * LATE_CHUNKS
    last = first + each + (s < more).to(gl.int32) - s % 2 * LATE_CHUNKS
    lo = wave_uniform_i32(first * kv_waves.CHUNK)
    return lo, wave_uniform_i32(gl.minimum(last * kv_waves.CHUNK, n))


@gluon.jit
def _publish_sums(mb, l, acc, g, s, SPLITS: gl.constexpr):
    """Split ``s`` of KV head ``g`` of a launch of one request from its sums
    ``l [64]`` and ``acc [64, 64]``, which have no running max: the plain
    words and the flag of :func:`_publish_split`. ``acc / l`` takes one
    reciprocal a row."""
    out: gl.constexpr = acc.type.layout
    r = gl.arange(0, kv_waves.ROWS, gl.SliceLayout(1, out))
    c = gl.arange(0, HEAD, gl.SliceLayout(0, out))
    copy = 2 * mb.row_offset(r // GROUP)
    lse = gl.where(l > 0, gl.log2(l), float("-inf"))
    mb.store_words("lse", copy + s * Q_HEADS + g * GROUP + r % GROUP, lse)
    part = copy + ((s * KV_HEADS + g) * GROUP + r % GROUP) * HEAD
    inv = 1.0 / gl.where(l > 0, l, 1.0)
    mb.store_words("part", part[:, None] + c[None, :], acc * inv[:, None])
    puts.raise_flag(mb, "pflag", mb.row_offset(0) + g * SPLITS + s)


@gluon.jit
def _long_split(
    mb,
    task,
    half,
    n,
    table,
    k_cache,
    v_cache,
    proj,
    OWN: gl.constexpr,
    SPLITS: gl.constexpr,
    STAGE: gl.constexpr,
):
    """One split of the ``n >= LONG_SPLIT_KEYS`` cached keys of a launch of
    one request (:func:`has_long_splits`), for every row: that of attn task
    ``task`` (``half`` 0) or of attn_wide task ``task`` (``half`` 1).

    The request has ``SPLITS`` contiguous splits a KV head, one a CTA
    (:func:`_split_of`, :func:`_split_keys`), whose cached keys ``kv_waves``
    takes. q scores all keys, the launch's own included, rounded once from
    FP32 to the cache's FP8, as in the regular path's prologue."""
    C: gl.constexpr = schedule.chain(mb.plan)
    gl.static_assert(C * GROUP == kv_waves.ROWS, "the waves take 64 rows")
    gl.static_assert(SPLITS % 16 == 0, "_split_of takes tasks in groups of 16")
    KT: gl.constexpr = kv_waves.OWN_KEYS
    nw: gl.constexpr = gl.num_warps()
    kv_dtype: gl.constexpr = k_cache.dtype.element_ty
    gl.static_assert(is_fp8(kv_dtype), "kv_waves counts a cached key as KV bytes")
    g, s = _split_of(task, half)
    lo, hi = _split_keys(n, s, SPLITS)
    k_ring, v_ring = kv_waves.ring(kv_dtype)
    # As in _attn_round: the pages and a projection handed on by the launch
    # before load ahead of the copies, and the copies go before the poll.
    pages = kv_waves.first_pages(table, lo, hi)
    q_tok, k_tok, qp, eq, q_at, k_at, v_at = _pair_words(g, C, kv_waves.ROWS, KT, nw)
    if not OWN:
        got_q = gl.load(proj + (q_tok * PROJ_WORDS)[:, :, None] + q_at)
        got_k = gl.load(proj + (k_tok * PROJ_WORDS)[:, :, None] + k_at)
        got_v = gl.load(proj + (k_tok * PROJ_WORDS)[:, :, None] + v_at)
    kv_waves.begin(k_ring, v_ring, pages, k_cache, v_cache, g, lo, hi)
    if OWN:
        got_q, got_k, got_v = mb.poll_many(
            ("qkvg", "qkvg", "qkvg"),
            (
                mb.row_offset(q_tok)[:, :, None] + q_at,
                mb.row_offset(k_tok)[:, :, None] + k_at,
                mb.row_offset(k_tok)[:, :, None] + v_at,
            ),
        )
    _stamp(mb, half, STAGE, trace.READY)
    q_lo, q_hi = _pair_values(got_q, eq, 2)
    inv = gl.rsqrt(gl.sum(q_lo * q_lo + q_hi * q_hi, axis=1) / HEAD + EPS)[:, None]
    q = gl.reshape(
        gl.join(q_lo * inv * Q_GAIN, q_hi * inv * Q_GAIN), [kv_waves.ROWS, HEAD]
    )
    q8 = gl.convert_layout(q.to(kv_dtype), kv_waves.q_layout(nw))
    k_lo, k_hi = _pair_values(got_k, eq, 2)
    inv = gl.rsqrt(gl.sum(k_lo * k_lo + k_hi * k_hi, axis=1) / HEAD + EPS)[:, None]
    v_lo, v_hi = _pair_values(got_v, eq, 2)
    own_k, own_v = kv_waves.store_own(
        gl.reshape(gl.join(k_lo * inv, k_hi * inv), [KT, HEAD]).to(kv_dtype),
        gl.reshape(gl.join(v_lo, v_hi), [KT, HEAD]).to(kv_dtype),
    )
    l_w, acc_w = kv_waves.attend(
        q8, k_ring, v_ring, table, pages, k_cache, v_cache, g, lo, hi
    )
    # The last split of an attn task takes the launch's tokens: the attn_wide
    # tasks start later.
    if s == SPLITS - 2:
        l_w, acc_w = kv_waves.own_step(q8, own_k, own_v, l_w, acc_w, C)
    l, acc = kv_waves.reduce(l_w, acc_w)
    _stamp(mb, half, STAGE, trace.COMPUTED)
    _publish_sums(mb, l, acc, g, s, SPLITS)
    _stamp(mb, half, STAGE, trace.END)


@gluon.jit
def attn_stage(
    mb,
    task,
    half,
    seq_len,
    pair,
    table,
    table_stride,
    k_cache,
    v_cache,
    cos_sin,
    proj,
    ROPE: gl.constexpr,
    OWN: gl.constexpr,
    SPLITS: gl.constexpr,
    LAYER_WINDOW: gl.constexpr,
    STAGE: gl.constexpr,
):
    """Run attn task ``task``: :func:`_attn_round` for each split it takes.

    One request's task takes one round, or :func:`_long_split` from
    ``LONG_SPLIT_KEYS`` cached keys of an FP8 cache (:func:`has_long_splits`).
    With two requests of two splits a task (:func:`has_paired_splits`) the two
    lengths decide which CTA runs which splits, in one of two ways:

    * Each task runs both its splits. The low task IDs take the shorter
      request: their CTAs run gate and head tasks first, so they start later.
    * The requests share: the low task IDs take the longer request. A task
      runs its own even split, then the odd split of the other request if
      that one is wide (``WIDE_KEYS`` cached keys). A request that is not
      wide has both splits in its first round. This way is taken when the
      longer request is wide and half its keys exceed the shorter one's first
      round by ``SHARE_MARGIN``.

    Only the CTA of a split changes. Its keys, its output words and the order
    of its sums do not depend on the other request. They are those of the
    request's own launch, unless that takes :func:`_long_split`.

    Args:
        half: 1 for an ``attn_wide`` task, else 0 (:func:`attn_task`).
        pair: The two cached lengths, or ``()`` (:func:`paired_lengths`).

    :func:`_attn_round` describes the other arguments.
    """
    _stamp(mb, half, STAGE, trace.START)
    FP8: gl.constexpr = is_fp8(k_cache.dtype.element_ty)
    if has_long_splits(mb.plan, SPLITS, FP8):
        gl.static_assert(not ROPE, "_long_split has no RoPE")
        n = gl.load(seq_len) - 1
        if _runs_wide_tasks(n, FP8):
            _long_split(
                mb,
                task,
                half,
                n,
                table,
                k_cache,
                v_cache,
                proj,
                OWN,
                SPLITS,
                STAGE,
            )
        else:
            _attn_round(
                mb,
                task,
                0,  # the attn_wide tasks do nothing here (attn_task)
                False,
                seq_len,
                table,
                table_stride,
                k_cache,
                v_cache,
                cos_sin,
                proj,
                ROPE,
                OWN,
                SPLITS,
                LAYER_WINDOW,
                STAGE,
            )
    elif has_two_paired_requests(mb.plan, SPLITS):
        tasks: gl.constexpr = KV_HEADS * (SPLITS // 2)
        gl.static_assert((tasks & (tasks - 1)) == 0, "one bit is the request")
        n0, n1 = pair
        shorter = gl.minimum(n0, n1)
        longer = gl.maximum(n0, n1)
        # Sharing saves at most half the longer request less the shorter
        # one's first round.
        first = gl.where(shorter >= WIDE_KEYS, shorter // 2, shorter)
        enough = (longer >= WIDE_KEYS) & (longer // 2 - first >= SHARE_MARGIN)
        shared = wave_uniform_i32(enough.to(gl.int32))
        if shared != 0:
            # XOR with ``tasks`` swaps the requests of a task ID.
            task = task ^ gl.where(n0 < n1, tasks, 0)
            peer = gl.where(task < tasks, n1, n0)
            more = (peer >= WIDE_KEYS).to(gl.int32)
            for turn in range(1 + wave_uniform_i32(more)):
                _attn_round(
                    mb,
                    task ^ (turn * tasks),
                    turn,
                    False,
                    seq_len,
                    table,
                    table_stride,
                    k_cache,
                    v_cache,
                    cos_sin,
                    proj,
                    ROPE,
                    OWN,
                    SPLITS,
                    LAYER_WINDOW,
                    STAGE,
                )
        else:
            _attn_round(
                mb,
                task ^ gl.where(n0 > n1, tasks, 0),
                half,
                True,
                seq_len,
                table,
                table_stride,
                k_cache,
                v_cache,
                cos_sin,
                proj,
                ROPE,
                OWN,
                SPLITS,
                LAYER_WINDOW,
                STAGE,
            )
    else:
        _attn_round(
            mb,
            task,
            half,
            False,
            seq_len,
            table,
            table_stride,
            k_cache,
            v_cache,
            cos_sin,
            proj,
            ROPE,
            OWN,
            SPLITS,
            LAYER_WINDOW,
            STAGE,
        )


@gluon.jit
def _attn_round(
    mb,
    task,
    half,
    SERIAL: gl.constexpr,
    seq_len,
    table,
    table_stride,
    k_cache,
    v_cache,
    cos_sin,
    proj,
    ROPE: gl.constexpr,
    OWN: gl.constexpr,
    SPLITS: gl.constexpr,
    LAYER_WINDOW: gl.constexpr,
    STAGE: gl.constexpr,
):
    """Attn task ``task`` = (request ``task // (2 SPLITS)``, KV head, split)
    of every row of the request. The projection comes as head_stage takes
    it (``proj``, ``OWN``).

    With two splits a task (:func:`has_paired_splits`), task ``task`` = (request
    ``task // SPLITS``, KV head, ``s``) takes ``ceil(n / (SPLITS / 2))``
    keys in two key groups (:func:`_group_loop`): group ``w``'s half of
    every chunk is split ``2 s + w``. It publishes both splits
    (:func:`_group_publish`). Group 1 of the request's last task also takes
    the launch's tokens (:func:`_group_own_step`).

    From ``WIDE_KEYS`` cached keys a request with two splits a task instead
    has ``SPLITS`` contiguous splits of ``ceil(n / SPLITS)`` keys, each in
    two key groups that :func:`_group_combine` makes one. The round then takes
    split ``2 s + half``, and with ``SERIAL`` also split ``2 s + 1`` after it.

    Args:
        half: Which of its two splits the round takes from ``WIDE_KEYS`` cached
            keys. Not used below, and 0 without two splits a task.
        SERIAL: Take both splits of a wide request, with ``half`` 0.
        seq_len: int32 ``[rows]``, as head_stage takes it (the request's
            first row's is read).
        table: int32 page tables of the requests, one row each (``PAGE``
            tokens a page), ``table_stride`` apart.
        cos_sin, ROPE: As head_stage takes them.
        LAYER_WINDOW: Attended positions of a sliding layer (``WINDOW``), 0 on
            a full layer.
    """
    C: gl.constexpr = schedule.chain(mb.plan)
    gl.static_assert(C <= 16, "the launch's keys are one chunk of 16")
    # One MFMA row per (row, q head): rows past C * GROUP are zero.
    QM: gl.constexpr = max(16, triton.next_power_of_2(C * GROUP))
    KT: gl.constexpr = 16  # the launch's keys, rows past C zero
    # Two splits a task (has_paired_splits): NT tasks a request's KV head, task s
    # publishing splits 2 s and 2 s + 1.
    PAIRED: gl.constexpr = has_paired_splits(mb.plan, SPLITS)
    NT: gl.constexpr = SPLITS // 2 if PAIRED else SPLITS
    req = task // (KV_HEADS * NT)
    g = task % (KV_HEADS * NT) // NT
    s = task % NT
    # The request's rows and its page table row.
    base = req * C
    table = table + req.to(gl.int64) * table_stride
    nw: gl.constexpr = gl.num_warps()
    qk_mma: gl.constexpr = _layouts(nw, QM)[0]
    pv_mma: gl.constexpr = _layouts(nw, QM)[1]
    k_layout: gl.constexpr = _layouts(nw, QM)[2]
    q_layout: gl.constexpr = gl.DotOperandLayout(0, qk_mma, 8)
    p_layout: gl.constexpr = gl.DotOperandLayout(0, pv_mma, 4)
    v_layout: gl.constexpr = gl.DotOperandLayout(1, pv_mma, 4)

    # Loaded here, not passed in: a task's second round is for the other
    # request, and two lengths would stay in registers over the first.
    L0 = gl.load(seq_len + base) - 1
    # The cached keys of the splits: from row 0's first key, before L0.
    if LAYER_WINDOW == 0:
        first = 0
    else:
        first = gl.maximum(L0 - LAYER_WINDOW + 1, 0)
    per = (L0 - first + NT - 1) // NT
    # Key groups (_group_loop): 16 MFMA rows a warp, so 64 rows (8 token
    # rows) at 8 warps, on a full layer.
    GROUPED: gl.constexpr = (LAYER_WINDOW == 0) and (QM == 16 * (nw // 2))
    gl.static_assert(GROUPED or not PAIRED, "two splits a task: the key groups")
    # A BF16 cache's chunks copy a page at a time (whole-page splits).
    PAGES: gl.constexpr = k_cache.dtype.element_ty.primitive_bitwidth == 16
    # The key groups score an FP8 cache's keys as stored (FP8 MFMAs).
    FP8QK: gl.constexpr = is_fp8(k_cache.dtype.element_ty)
    if GROUPED:
        # A long context takes the key groups (a BF16 cache with whole pages
        # a split, so a chunk is two whole pages). Uniform (an SGPR), so the
        # paths branch on a scalar.
        long = wave_uniform_i32((L0 >= LONG_KEYS).to(gl.int32)) != 0
        if PAIRED:
            gl.static_assert(WIDE_KEYS >= LONG_KEYS, "wide splits: the long path")
            if has_long_splits(mb.plan, SPLITS, FP8QK):
                # attn_stage calls this only below LONG_SPLIT_KEYS.
                gl.static_assert(WIDE_KEYS >= LONG_SPLIT_KEYS, "no wide splits here")
                wide: gl.constexpr = False
            else:
                wide = wave_uniform_i32((L0 >= WIDE_KEYS).to(gl.int32)) != 0
                per = gl.where(wide, (L0 + SPLITS - 1) // SPLITS, per)
        if PAGES:
            per = gl.where(long, (per + PAGE - 1) // PAGE * PAGE, per)
    # The round's run of ``per`` keys: a wide split, else the task's number.
    run = s
    if PAIRED:
        run = gl.where(wide, 2 * s + half, s)
    lo = first + run * per
    hi = gl.minimum(lo + per, L0)
    if GROUPED:
        # In SGPRs: the copies' descriptors derive from them.
        lo = wave_uniform_i32(lo)
        hi = wave_uniform_i32(hi)
    if not OWN:
        # A projection handed on by the launch before, and the RoPE rows, load
        # before the copies: a wait for a load also waits for every load
        # issued before it (vmcnt), so issued after the copies they would
        # hold q's and k's prep until the first two chunks land.
        q_tok, k_tok, qp, eq, q_at, k_at, v_at = _pair_words(g, C, QM, KT, nw)
        got_q = gl.load(proj + ((base + q_tok) * PROJ_WORDS)[:, :, None] + q_at)
        got_k = gl.load(proj + ((base + k_tok) * PROJ_WORDS)[:, :, None] + k_at)
        got_v = gl.load(proj + ((base + k_tok) * PROJ_WORDS)[:, :, None] + v_at)
        if ROPE:
            cq, sq, ck, sk = _rope_rows(cos_sin, L0, q_tok, k_tok, qp)

    # The first two chunks' copies go before the poll: they do not depend on
    # this launch, and they arrive while the projections run.
    kv_dtype: gl.constexpr = k_cache.dtype.element_ty
    plain: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    k_ring = gl.allocate_shared_memory(
        kv_dtype, [NBUF, BN, HEAD], _k_ring_layout(kv_dtype.primitive_bitwidth)
    )
    v_ring = gl.allocate_shared_memory(kv_dtype, [NBUF, BN, HEAD], plain)
    cl: gl.constexpr = _copy_layout(nw, kv_dtype.primitive_bitwidth)
    dv = gl.arange(0, HEAD, gl.SliceLayout(0, cl))
    if GROUPED:
        pcl: gl.constexpr = _page_copy_layout(nw)
        offs = (
            gl.arange(0, PAGE, gl.SliceLayout(1, pcl))[:, None] * KV_STRIDE
            + gl.arange(0, HEAD, gl.SliceLayout(0, pcl))[None, :]
        )
        if PAGES:
            if long:
                pa, pb, pages = _first_chunks(
                    k_ring,
                    v_ring,
                    table,
                    k_cache,
                    v_cache,
                    g,
                    lo,
                    hi,
                    offs,
                    dv,
                    cl,
                    True,
                )
            else:
                pa, pb, pages = _first_chunks(
                    k_ring,
                    v_ring,
                    table,
                    k_cache,
                    v_cache,
                    g,
                    lo,
                    hi,
                    offs,
                    dv,
                    cl,
                    False,
                )
        else:
            pa, pb, pages = _first_chunks(
                k_ring, v_ring, table, k_cache, v_cache, g, lo, hi, offs, dv, cl, False
            )
    else:
        _, _, pages = _first_chunks(
            k_ring, v_ring, table, k_cache, v_cache, g, lo, hi, None, dv, cl, False
        )

    if OWN:
        # q of the 8 heads of every row, and the launch's k and v, from this
        # launch's projection.
        q_tok, k_tok, qp, eq, q_at, k_at, v_at = _pair_words(g, C, QM, KT, nw)
        if ROPE:
            # The RoPE rows load before the poll: a load after a poll would
            # start only when the poll returns.
            cq, sq, ck, sk = _rope_rows(cos_sin, L0, q_tok, k_tok, qp)
        got_q, got_k, got_v = mb.poll_many(
            ("qkvg", "qkvg", "qkvg"),
            (
                mb.row_offset(base + q_tok)[:, :, None] + q_at,
                mb.row_offset(base + k_tok)[:, :, None] + k_at,
                mb.row_offset(base + k_tok)[:, :, None] + v_at,
            ),
        )
    # With two requests a task's trace covers both its rounds: the first READY,
    # the last COMPUTED and the last END.
    if has_two_paired_requests(mb.plan, SPLITS):
        if not trace.disabled(mb.trace):
            if half == 0:
                mb.stamp(STAGE, trace.READY)
    else:
        _stamp(mb, half, STAGE, trace.READY)
    q_lo, q_hi = _pair_values(got_q, eq, 2)
    inv_q = gl.rsqrt(gl.sum(q_lo * q_lo + q_hi * q_hi, axis=1) / HEAD + EPS)[:, None]
    q_lo = q_lo * inv_q * Q_GAIN
    q_hi = q_hi * inv_q * Q_GAIN
    k_lo, k_hi = _pair_values(got_k, eq, 2)
    inv_k = gl.rsqrt(gl.sum(k_lo * k_lo + k_hi * k_hi, axis=1) / HEAD + EPS)[:, None]
    k_lo = k_lo * inv_k
    k_hi = k_hi * inv_k
    if ROPE:
        q_lo, q_hi = gl.fma(q_lo, cq, -(q_hi * sq)), gl.fma(q_hi, cq, q_lo * sq)
        k_lo, k_hi = gl.fma(k_lo, ck, -(k_hi * sk)), gl.fma(k_hi, ck, k_lo * sk)
    q = gl.reshape(gl.join(q_lo, q_hi), [QM, HEAD])
    q = gl.where(
        gl.arange(0, QM, gl.SliceLayout(1, q.type.layout))[:, None] < C * GROUP,
        q,
        0.0,
    )
    q8 = q.to(kv_dtype)  # rounded once from FP32 (an FP8 cache's long path)
    if PAIRED:
        # The launch's k and v as the cache holds them (rounded once to its
        # dtype), a copy for each key group (rows w KT ..): the batch
        # dimension of their MFMAs (_group_own_step). They are stored before
        # q's conversion, whose LDS scratch then lies elsewhere.
        v_lo, v_hi = _pair_values(got_v, eq, 2)
        cur_k = gl.allocate_shared_memory(gl.bfloat16, [2 * KT, HEAD], plain)
        cur_v = gl.allocate_shared_memory(gl.bfloat16, [2 * KT, HEAD], plain)
        kk = gl.reshape(gl.join(k_lo, k_hi), [KT, HEAD]).to(kv_dtype)
        vv = gl.reshape(gl.join(v_lo, v_hi), [KT, HEAD]).to(kv_dtype)
        for w in gl.static_range(2):
            cur_k.slice(w * KT, KT).store(kk.to(gl.bfloat16))
            cur_v.slice(w * KT, KT).store(vv.to(gl.bfloat16))
        # q in the key groups' QK operand layout (one group's slice): one
        # conversion, and none in _group_loop or _group_own_step.
        q3l: gl.constexpr = gl.DotOperandLayout(0, _group_layouts(nw)[0], 8)
        q = gl.convert_layout(q.to(gl.bfloat16), gl.SliceLayout(0, q3l))
    else:
        q = gl.convert_layout(q.to(gl.bfloat16), q_layout)
        v_lo, v_hi = _pair_values(got_v, eq, 2)
        # The launch's k and v as the cache holds them: rounded once to its
        # dtype.
        cur_k = gl.allocate_shared_memory(gl.bfloat16, [KT, HEAD], plain)
        cur_v = gl.allocate_shared_memory(gl.bfloat16, [KT, HEAD], plain)
        cur_k.store(
            gl.reshape(gl.join(k_lo, k_hi), [KT, HEAD]).to(kv_dtype).to(gl.bfloat16)
        )
        cur_v.store(
            gl.reshape(gl.join(v_lo, v_hi), [KT, HEAD]).to(kv_dtype).to(gl.bfloat16)
        )

    # Row t's first attended key (a sliding layer's window).
    qi = gl.arange(0, QM, gl.SliceLayout(1, qk_mma))
    qi_tok = gl.minimum(qi // GROUP, C - 1)
    if LAYER_WINDOW == 0:
        row_first = gl.zeros_like(qi_tok)
    else:
        row_first = L0 + qi_tok - LAYER_WINDOW + 1
    m = gl.full([QM], float("-inf"), gl.float32, gl.SliceLayout(1, qk_mma))
    l = gl.zeros([QM], gl.float32, gl.SliceLayout(1, qk_mma))
    acc = gl.zeros([QM, HEAD], gl.float32, pv_mma)
    if PAIRED:
        # Each key group's keys as a split of its own: from LONG_KEYS with
        # the long path's products and copies, below with BF16 q, the keys
        # as BF16 and per-key copies, as _ring_keys takes them.
        if long:
            m_w, l_w, acc_w = _group_loop(
                q,
                q8,
                k_ring,
                v_ring,
                table,
                k_cache,
                v_cache,
                g,
                lo,
                hi,
                pa,
                pb,
                offs,
                pages,
                dv,
                cl,
                FP8QK,
                PAGES,
            )
        else:
            m_w, l_w, acc_w = _group_loop(
                q,
                q8,
                k_ring,
                v_ring,
                table,
                k_cache,
                v_cache,
                g,
                lo,
                hi,
                pa,
                pb,
                offs,
                pages,
                dv,
                cl,
                False,
                False,
            )
    elif GROUPED:
        if long:
            m_w, l_w, acc_w = _group_loop(
                q,
                q8,
                k_ring,
                v_ring,
                table,
                k_cache,
                v_cache,
                g,
                lo,
                hi,
                pa,
                pb,
                offs,
                pages,
                dv,
                cl,
                FP8QK,
                PAGES,
            )
            m, l, acc = _group_combine(m_w, l_w, acc_w, m, l, acc)
        else:
            m, l, acc = _ring_keys(
                q,
                k_ring,
                v_ring,
                table,
                k_cache,
                v_cache,
                g,
                lo,
                hi,
                pages,
                dv,
                cl,
                row_first,
                m,
                l,
                acc,
                k_layout,
                v_layout,
                p_layout,
            )
    else:
        m, l, acc = _ring_keys(
            q,
            k_ring,
            v_ring,
            table,
            k_cache,
            v_cache,
            g,
            lo,
            hi,
            pages,
            dv,
            cl,
            row_first,
            m,
            l,
            acc,
            k_layout,
            v_layout,
            p_layout,
        )
    # The launch's tokens: token u is the key at L0 + u; row t attends u <= t.
    # Only the last split attends them. On the other splits every score would
    # be masked: the step would keep m and l and add +0.0 to acc, so they skip
    # it (s is uniform: a scalar branch). The barrier stays on every split:
    # the ring's last copies land and its last reads end before any later LDS
    # write (without it the compiler puts one after the branch). cur_k and
    # cur_v are stored on every split, so the handed-on k and v still load
    # before the copies.
    # With two splits a task, the request's last task takes them on key
    # group 1 (its last split).
    gl.barrier()
    if PAIRED:
        if run == gl.where(wide, SPLITS, NT) - 1:
            m_w, l_w, acc_w = _group_own_step(q, cur_k, cur_v, m_w, l_w, acc_w, C)
    elif s == SPLITS - 1:
        u = gl.arange(0, KT, gl.SliceLayout(0, qk_mma))
        own = (u[None, :] <= qi_tok[:, None]) & (u[None, :] < C)
        m, l, acc = softmax_step(
            q,
            cur_k.permute([1, 0]).load(gl.DotOperandLayout(1, qk_mma, 8)),
            cur_v.load(v_layout),
            own,
            m,
            l,
            acc,
            p_layout,
            QK_SCALE,
        )
    _stamp(mb, half, STAGE, trace.COMPUTED)
    if PAIRED:
        if wide:
            if SERIAL:
                # Split 2 s + 1 follows. Its first copies run while split 2 s
                # is published.
                lo = hi
                hi = wave_uniform_i32(gl.minimum(lo + per, L0))
                pa, pb, pages = _first_chunks(
                    k_ring,
                    v_ring,
                    table,
                    k_cache,
                    v_cache,
                    g,
                    lo,
                    hi,
                    offs,
                    dv,
                    cl,
                    PAGES,
                )
            _publish_split(
                mb,
                *_group_combine(m_w, l_w, acc_w, m, l, acc),
                base,
                g,
                run,
                C,
                SPLITS,
                STAGE,
            )
            if SERIAL:
                m_w, l_w, acc_w = _group_loop(
                    q,
                    q8,
                    k_ring,
                    v_ring,
                    table,
                    k_cache,
                    v_cache,
                    g,
                    lo,
                    hi,
                    pa,
                    pb,
                    offs,
                    pages,
                    dv,
                    cl,
                    FP8QK,
                    PAGES,
                )
                gl.barrier()
                if s == NT - 1:
                    m_w, l_w, acc_w = _group_own_step(
                        q, cur_k, cur_v, m_w, l_w, acc_w, C
                    )
                # Replaces the stamp after split 2 s.
                _stamp(mb, half, STAGE, trace.COMPUTED)
                _publish_split(
                    mb,
                    *_group_combine(m_w, l_w, acc_w, m, l, acc),
                    base,
                    g,
                    run + 1,
                    C,
                    SPLITS,
                    STAGE,
                )
        else:
            _group_publish(mb, m_w, l_w, acc_w, base, g, s, C, SPLITS)
    else:
        _publish_split(mb, m, l, acc, base, g, s, C, SPLITS, STAGE)
    _stamp(mb, half, STAGE, trace.END)


@gluon.constexpr_function
def _merge_polls(heads):
    """The regions a merge task polls: its splits' flags, then each head's
    gate words."""
    return ("pflag",) + ("gate",) * heads


@gluon.jit
def merge_stage(mb, task, SPLITS: gl.constexpr, STAGE: gl.constexpr):
    """Merge task ``task``: ``HPT`` consecutive q heads (1, or 2 past 8 rows;
    the plan's task count sets it) of one KV head, of row ``task // (16 /
    HPT)``: the LSE merge, then the gated head norm of the regular path's
    output projection. Each head's loads, sums and ``z`` put are those of a
    task of one head: the result is the same bit for bit.

    With zero-sentinel words (:func:`stages`' ``zs``) the task waits once,
    for its gate pairs, its splits' LSE pairs and their words together, and
    takes the values that wait read: the same bits as the flag and the word
    loads give (a word of all ones reads back as ``mailbox.SENT_NAN``, also
    a NaN). A CTA that ran no attn task starts long before the words land:
    it first waits for its gate pairs alone, so the joint wait does not
    reload every word from the launch's start. After its ``z`` put the task
    stores 0 to the words it read: each thread to the words it alone read,
    after its own use of them."""
    mb.stamp(STAGE, trace.START)
    HPT: gl.constexpr = (
        MERGE_TASKS * schedule.rows(mb.plan) // schedule.stage_tasks(mb.plan, STAGE)
    )
    row, pair, tok = schedule.row_task(mb.plan, task, MERGE_TASKS // HPT)
    # The splits' flags sit in the request's first row (row - tok).
    flag0 = -tok * schedule.row_pairs(mb.plan)
    # The launch's mailbox: a fixed region does not move with the rows.
    launch = mb
    mb = mb.row(row)
    h0 = pair * HPT
    # The task's heads share KV head g (HPT divides GROUP): one set of flags.
    g = h0 // GROUP
    hh = h0 % GROUP
    nw: gl.constexpr = gl.num_warps()
    ml: gl.constexpr = gl.BlockedLayout([1, 1], [2, 32], [nw, 1], [1, 0])
    s = gl.arange(0, SPLITS, gl.SliceLayout(1, ml))
    c = gl.arange(0, HEAD, gl.SliceLayout(0, ml))
    parts = ()
    for j in gl.static_range(HPT):
        parts += (((s[:, None] * KV_HEADS + g) * GROUP + hh + j) * HEAD + c[None, :],)
    gl2: gl.constexpr = gl.BlockedLayout([1, 2], [64, 1], [nw, 1], [1, 0])
    gc = gl.arange(0, HEAD, gl.SliceLayout(1, gl2))[:, None]
    gh = gl.arange(0, 2, gl.SliceLayout(0, gl2))[None, :]
    ZS: gl.constexpr = _zs(mb.plan, STAGE)
    if ZS:
        gl.static_assert(HPT == 1, "zero-sentinel words: one q head a merge task")
        gl.static_assert(
            _part_zs_fits(mb.plan, SPLITS), "part_zs holds ZS_ROWS rows of words"
        )
        gate_at = gh * (QKVG - GATE_ROW) + h0 * HEAD + gc
        words = row * _zs_row_words(SPLITS) + parts[0]
        if _attn_skips_ctas(mb.plan):
            # A CTA that ran no attn task: its gate pairs alone first.
            _, attn_rounds = schedule.stage_rounds(mb.plan, "attn")
            if attn_rounds == 0:
                mb.poll_many(("gate",), (gate_at,))
        ro = launch.row_offset(row)
        got = launch.poll_mixed(
            ("gate", "lse_zs", "part_zs"), (ro + gate_at, ro + s * Q_HEADS + h0, words)
        )
        got_g = (got[0],)
        got_l = (got[1],)
        got_p = (got[2],)
    else:
        # One tagged poll for the flags and every head's gate words: two
        # polls in a row would add a round trip on the merge's critical path.
        polls = (flag0 + g * SPLITS + s,)
        for j in gl.static_range(HPT):
            polls += (gh * (QKVG - GATE_ROW) + (h0 + j) * HEAD + gc,)
        got = mb.poll_many(_merge_polls(HPT), polls)
        # Every split's flag is in: the words load after the poll returned.
        # Every head's loads issue before any math: one round trip for all.
        gl.barrier()
        got_p = ()
        got_l = ()
        for j in gl.static_range(HPT):
            got_p += (mb.load_words("part", parts[j]),)
            got_l += (mb.load_words("lse", s * Q_HEADS + h0 + j),)
        got_g = ()
        for j in gl.static_range(HPT):
            got_g += (got[1 + j],)
    mb.stamp(STAGE, trace.READY)
    zs = ()
    for j in gl.static_range(HPT):
        lse = got_l[j].to(gl.float32, bitcast=True)
        top = gl.max(lse, axis=0)
        w = gl.where(lse == float("-inf"), 0.0, gl.exp2(lse - top))
        p = got_p[j].to(gl.float32, bitcast=True)
        out = gl.sum(p * w[:, None], axis=0) / gl.sum(w, axis=0)
        a = out.to(gl.bfloat16).to(gl.float32)
        inv = gl.rsqrt(gl.sum(a * a, axis=0) / HEAD + EPS)
        gate = gl.sum(got_g[j].to(gl.float32, bitcast=True), axis=1)
        gate = gl.convert_layout(gate.to(gl.bfloat16).to(gl.float32), c.type.layout)
        zs += (a * inv * mx.sigmoid(gate),)
    mb.stamp(STAGE, trace.COMPUTED)
    for j in gl.static_range(HPT):
        puts.put_bf16(mb, "z", (h0 + j) * (HEAD // 2), zs[j])
    if ZS:
        launch.rearm_zs("part_zs", words)
    mb.stamp(STAGE, trace.END)
