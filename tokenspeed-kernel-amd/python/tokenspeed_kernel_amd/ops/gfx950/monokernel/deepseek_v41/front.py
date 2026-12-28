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

"""The attention front of a DeepSeek V4.1 decode layer.

The attention front of a DeepSeek V4.1 layer: from the attention input's
group-32 E4M3 codes (the previous launch's xa) to the rotated query and this
step's SWA rows, as TokenSpeed's gfx950 decode path computes them
(``wq_a_wkv``, ``rmsnorm_quantize_fp8_group32``, ``wq_b`` and
``rope_pad_query_swa_scatter``), up to the order of the two GEMMs' sums
(``shared.py``'s scaled E4M3 chain) and of the two norms' reductions.

* qkv, ``5 x (1792 / 64)`` tasks: ``wq_a_wkv`` for 64 of its ``[q | kv]``
  columns over one of the regular decode GEMM's 5 K splits (1024 values) for
  every row (``shared.py``'s scaled E4M3 chain). Puts the split's FP32
  partials (``qkvp``).
* qn, a task a row: the q columns' splits (polled as they land) added in
  split order and rounded to BF16 (the GEMM's output), the q norm, and its
  group-32 E4M3 codes and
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
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, mx, schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (
    dims,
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
# 16 columns a qkv task, its rows loaded straight into the MFMA operands
# (past 24 rows 32, its rows through LDS: qkv_columns).
QKV_COLUMNS = gl.constexpr(16)  # columns of a qkv task (qkv_columns)
MAX_SPLITS = 4  # K splits of a qkv task at most (qkv_splits)
COLUMNS = gl.constexpr(32)  # columns of a wqb task (from 9 rows) and an iqb task


@gluon.constexpr_function
def qkv_splits(rows):
    """K splits of a qkv task: at one row the whole K a task (no split
    partials for qn and kv to add); past it 2 (every task streams half the
    weights and reads half the rows' input: 224 tasks at TP4); past 24 rows
    4 of twice the columns (:func:`qkv_columns`: a task reads a quarter of
    the rows' input, once into LDS)."""
    if int(rows) == 1:
        return 1
    return 4 if int(rows) > 24 else 2


@gluon.constexpr_function
def qkv_columns(rows):
    """Columns of a qkv task: 16, past 24 rows 32 (:func:`qkv_splits`)."""
    return 32 if int(rows) > 24 else 16


@gluon.constexpr_function
def wqb_early(plan):
    """Whether a CTA issues its wqb task's weights before its qn / kv tasks:
    past 8 rows when they run on CTAs without a qkv task (layer.front_plan:
    past 24 rows; the weights are in before those tasks' releases wait for
    them)."""
    p = plan.plan
    if int(p.rows) <= 8 or not all(p.has_stage(n) for n in ("qkv", "qn", "kv", "wqb")):
        return False
    tasks = p.stage("qkv").tasks
    return p.stage("qn").base >= tasks and p.stage("kv").base >= tasks


@gluon.constexpr_function
def own_rows(plan):
    """qn's rows on this rank in a token-parallel front (its own rows), else
    0 (every row)."""
    if not schedule.has_stage(plan, "qn"):
        return 0
    qn = schedule.stage_tasks(plan, "qn")
    return qn if qn < schedule.rows(plan) else 0


@gluon.constexpr_function
def qkv_rows(plan):
    """Rows a qkv task computes: a token-parallel front's own rows, else
    every row (:func:`qkv_splits` and :func:`qkv_columns` follow them)."""
    return own_rows(plan) or schedule.rows(plan)


@gluon.constexpr_function
def wqb_columns(rows):
    """Columns of a wqb task: 64 up to 8 rows (128 tasks at TP4, so half the
    CTAs run none: the attention core's tasks and kv go there), else 32."""
    return 64 if int(rows) <= 8 else 32


# Columns of a spread wqb task (:func:`wqb_spread`).
SPREAD_COLUMNS = gl.constexpr(16)
# Column slots of a spread CTA's one task (16 a wave of the plain kernel's 8):
# its tasks' columns, the rest loading and storing nothing.
SPREAD_SLOTS = gl.constexpr(128)
# Spread wqb tasks a CTA by its other front task (wqb_spread_runs): the
# attention core's CTAs run one past their keys' loads (core.att_keys), qkv's
# two past qkv (a third's issue held the q poll behind it), qn's and kv's three
# and fmx's four (issued before qn / kv: those run no qkv task; past fmx).
SPREAD_PER = (("att", 1), ("qkv", 2), ("fmx", 4), ("qn", 3), ("kv", 3))


@gluon.constexpr_function
def wqb_spread(plan):
    """Whether wqb runs spread (``layer.layer_plan``'s plain front up to 8
    rows): tasks of :data:`SPREAD_COLUMNS` columns, a few a CTA
    (:func:`wqb_spread_runs`), every task's weights issued before one poll of
    q (:func:`wqb_spread_stage`)."""
    p = plan.plan
    if not p.has_stage("wqb"):
        return False
    columns = 64 // p.dims.world * 512  # the rank's heads x HEAD_DIM
    return p.stage("wqb").tasks * int(SPREAD_COLUMNS) == columns


@gluon.constexpr_function
def wqb_spread_runs(plan):
    """A spread wqb's tasks a CTA, as a flat ``(lo, hi, per, first, ...)``:
    CTAs ``lo .. hi - 1`` run ``per`` tasks each, CTA ``c`` tasks ``first +
    (c - lo) per ..``. A CTA runs :data:`SPREAD_PER`'s count of its first
    listed front task; the CTAs without one share the rest, up to a task a
    wave, then the qkv CTAs one more each."""
    p = plan.plan
    G = p.grid
    T = p.stage("wqb").tasks
    cap = int(SPREAD_SLOTS) // int(SPREAD_COLUMNS)
    per = [0] * G
    for name, count in reversed(SPREAD_PER):
        if p.has_stage(name):
            stage = p.stage(name)
            for t in range(stage.tasks):
                per[(stage.base + t) % G] = count
    free = [c for c in range(G) if per[c] == 0]
    qkv = [c for c in range(G) if per[c] == dict(SPREAD_PER)["qkv"]]
    left = T - sum(per)
    assert left >= 0, "the spread wqb's tasks are fewer than its CTAs' counts"
    for pool in (free, qkv):
        while left > 0 and any(per[c] < cap for c in pool):
            for c in pool:
                if left > 0 and per[c] < cap:
                    per[c] += 1
                    left -= 1
    assert left == 0, "the spread wqb's tasks do not fit a task a wave"
    runs = []
    first = 0
    for c in range(G):
        if runs and runs[-1][1] == c and runs[-1][2] == per[c]:
            runs[-1][1] = c + 1
        else:
            runs.append([c, c + 1, per[c], first])
        first += per[c]
    return tuple(x for run in runs for x in run)


@gluon.jit
def wqb_spread_cta(PLAN: gl.constexpr):
    """``(first, count)``: this CTA's spread wqb tasks
    (:func:`wqb_spread_runs`)."""
    RUNS: gl.constexpr = wqb_spread_runs(PLAN)
    c = gl.program_id(0)
    first = c * 0
    count = c * 0
    for i in gl.static_range(len(RUNS) // 4):
        inside = ((c >= RUNS[4 * i]) & (c < RUNS[4 * i + 1])).to(gl.int32)
        first += inside * (RUNS[4 * i + 3] + (c - RUNS[4 * i]) * RUNS[4 * i + 2])
        count += inside * RUNS[4 * i + 2]
    return first, count


@gluon.jit
def _spread_cols(PLAN: gl.constexpr, first, count, slot):
    """The query columns and liveness of a spread CTA's column slots
    ``slot`` (:data:`SPREAD_SLOTS` a CTA, 16 a task: slot ``j`` is column
    ``j % 16`` of task ``first + j // 16``, live below ``count`` tasks)."""
    T: gl.constexpr = schedule.stage_tasks(PLAN, "wqb")
    k = slot // SPREAD_COLUMNS
    col = gl.minimum(first + k, T - 1) * SPREAD_COLUMNS + slot % SPREAD_COLUMNS
    return col, k < count


@gluon.jit
def wqb_spread_weights(PLAN: gl.constexpr, ops, first, count):
    """Issue the loads of a spread CTA's tasks' weights (:func:`wqb_spread`):
    one task of :data:`SPREAD_SLOTS` column slots, a wave each 16 over the
    whole K (no K split), the slots past its ``count`` tasks loading none."""
    gl.static_assert(
        gl.num_warps() * 16 == SPREAD_SLOTS, "a wave owns 16 slots of a spread task"
    )
    mfma: gl.constexpr = shared._mfma_layout(gl.num_warps())
    slot = gl.arange(0, SPREAD_SLOTS, gl.SliceLayout(0, mfma))
    col, live = _spread_cols(PLAN, first, count, slot)
    return shared._issue_groups(
        ops.wqb,
        col * Q_RANK,
        ops.wqb_s,
        col * (Q_RANK // 32),
        SPREAD_SLOTS,
        Q_RANK // 32,
        True,
        live,
    )


IQ_HEADS = gl.constexpr(32)  # the indexer's heads (replicated on every rank)
IQ_DIM = gl.constexpr(128)
IQ_K = gl.constexpr(512)  # values of an iqw sum step
SWA_SCALE_BYTES = gl.constexpr(16)


def local_heads(world: int) -> int:
    return int(HEADS) // world


def qw_words() -> int:
    """Words of a row's ``qw``: the E4M3 codes, then the exponent bytes."""
    return int(Q_RANK) // 4 + int(Q_RANK) // 128


def regions(world: int) -> tuple[tuple[str, int], ...]:
    return (
        ("qkvp", MAX_SPLITS * int(QKV)),  # FP32 [split][q | kv column]
        ("qw", -(-qw_words() // 2)),  # words
        # Up to 8 rows ``qw`` as tagged pairs too (wqb polls them).
        ("qwp", qw_words()),
        ("qflag", 1),
        # A token-parallel front's qw (qn on the rank's own rows): every
        # rank's rows, from their owners, and their flags.
        ("qwg", -(-qw_words() // 2)),
        ("qgf", 1),
        # Its SWA records (front.kv_stage with PEER): a row's codes, then
        # its exponents, a word a tagged pair.
        ("kvg", int(KV_DIM) // 4 + int(SWA_SCALE_BYTES) // 4),
        ("kvf", 1),  # a flag a row: its SWA record is in the cache
        # The rotated query a row as BF16 pair words, tagged (the core
        # polls them: no flag, no load after).
        ("qp", local_heads(world) * int(HEAD_DIM) // 2),
        # The layer's attention mixes a row (pre, post, comb; fmx or the
        # entry's emx), for the seam of the launch.
        ("amx", int(dims.MIXES)),
    )


def stages(
    bases: dict[str, int], rows: int, world: int, entry: bool, own: int = 0
) -> tuple[Stage, ...]:
    """Return the front's stages.

    The front's stages; with ``entry`` its input is the launch's entry's
    (``entry.py``). With ``own`` (a token-parallel front) the q columns of
    qkv and qn run on the rank's ``own`` rows, and qn puts every rank's
    ``qwg``.
    """
    qkv, qn, kv, wqb = placement(bases, ("qkv", "qn", "kv", "wqb"))
    q_regions = ("qwg", "qgf") if own else ("qw", "qflag", "qwp")
    return (
        (
            Stage(
                "qkv",
                qkv_splits(own or rows) * int(QKV) // qkv_columns(own or rows),
                qkv,
                reads=("exf",) if entry else (),
                writes=("qkvp",),
            ),
            Stage("qn", own or rows, qn, reads=("qkvp",), writes=q_regions),
            Stage(
                "kv",
                own or rows,
                kv,
                reads=("qkvp",),
                writes=("kvf", "kvg") if own else ("kvf",),
            ),
        )
        + (
            (Stage("kvc", rows - own, kv + own, reads=("kvg",), writes=("kvf",)),)
            if own
            else ()
        )
        + (
            Stage(
                "wqb",
                local_heads(world) * int(HEAD_DIM) // wqb_columns(rows),
                wqb,
                reads=q_regions,
                writes=("qp",),
            ),
        )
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
    """Copy 16 rows' E4M3 groups into LDS from two tensors.

    :func:`shared._stage_groups` for codes and exponents in two tensors:
    ``GROUPS`` groups from column ``col0`` of 16 rows ``rows`` (``live`` of
    them), row-major ``ROW_BYTES`` codes and ``ROW_BYTES / 32`` exponents a
    row.
    """
    return shared.stage_steps(
        codes,
        rows * ROW_BYTES + col0,
        scales,
        rows * (ROW_BYTES // 32) + col0 // 32,
        live,
        1,
        GROUPS,
        ".cv",
    )


@gluon.jit
def qkv_stage(
    mb,
    task,
    ops,
    H: gl.constexpr,
    ENTRY: gl.constexpr,
    STAGE: gl.constexpr,
    RANK: gl.constexpr = 0,
    OWN: gl.constexpr = 0,
):
    """Run task ``task`` of qkv: one K split of 16 columns.

    Task ``task`` of qkv: K split ``task % S`` of columns ``16 (task // S)
    ..`` of ``[q | kv]`` for every row (``S`` = :func:`qkv_splits`), as FP32
    partials (qn and kv add the splits: no split waits on another). With
    ``OWN`` (:func:`own_rows`) the q columns' tasks run on the rank's own
    rows alone.
    """
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    NW: gl.constexpr = gl.num_warps()
    SPLITS: gl.constexpr = qkv_splits(qkv_rows(mb.plan))
    QC: gl.constexpr = qkv_columns(qkv_rows(mb.plan))
    s = task % SPLITS
    cb = task // SPLITS
    KS: gl.constexpr = H // SPLITS
    mfma: gl.constexpr = shared._mfma_layout(NW)
    sbn = cb * QC + gl.arange(0, QC, gl.SliceLayout(0, mfma))
    TOKIN: gl.constexpr = schedule.has_stage(mb.plan, "xgs")
    EARLY: gl.constexpr = not ENTRY and not TOKIN
    xs = None
    seen = None
    SK: gl.constexpr = shared._split(NW, QC)
    w_col = gl.convert_layout(
        sbn * H + s * KS,
        gl.SliceLayout(0, gl.SliceLayout(1, mx.b_layout(SK, NW // SK))),
    )
    ws_col = gl.convert_layout(
        sbn * (H // 32) + s * (KS // 32),
        gl.SliceLayout(0, gl.SliceLayout(2, mx.scale_layout(SK, NW // SK, 1))),
    )
    if EARLY:
        ROW0: gl.constexpr = RANK * OWN if OWN > 0 else 0
        NR: gl.constexpr = OWN if OWN > 0 else R
        xs = _qkv_inputs(mb, ops, s, H, ROW0, NR)
        if schedule.reads(mb.plan, "qkv", "rsx"):
            seen = _rsx_seen(mb, ROW0, NR)
        gl.amd.hint.sched_barrier()
    wts = shared._issue_groups(ops.wqkv, w_col, ops.wqkv_s, ws_col, QC, KS // 32)
    if ENTRY:
        # The split's input columns, from the launch's entry (past the
        # caches: shared.stage_steps).
        entry.wait_input(mb, s * (KS // entry.XA_COLUMNS), KS // entry.XA_COLUMNS)
    if TOKIN:
        # Every rank started this launch, so its last launch's join put
        # the rows' codes in this rank's xg (that launch's copy).
        W: gl.constexpr = schedule.world(mb.plan)
        fl: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
        f = gl.arange(0, 64, fl)
        mb.poll_flags("xgf", gl.minimum(f, W - 1))
        gl.barrier()
    mb.stamp(STAGE, trace.READY)
    if OWN > 0:
        _qkv_rows(mb, ops, wts, s, cb, H, RANK * OWN, OWN, xs, seen)
    else:
        _qkv_rows(mb, ops, wts, s, cb, H, 0, R, xs, seen)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _qkv_inputs(mb, ops, s, H: gl.constexpr, ROW0: gl.constexpr, NR: gl.constexpr):
    R: gl.constexpr = schedule.rows(mb.plan)
    NW: gl.constexpr = gl.num_warps()
    SPLITS: gl.constexpr = qkv_splits(qkv_rows(mb.plan))
    QC: gl.constexpr = qkv_columns(qkv_rows(mb.plan))
    KS: gl.constexpr = H // SPLITS
    mfma: gl.constexpr = shared._mfma_layout(NW)
    END: gl.constexpr = ROW0 + NR
    TOKIN: gl.constexpr = schedule.has_stage(mb.plan, "xgs")
    sam = gl.arange(0, 16, gl.SliceLayout(1, mfma))
    SK: gl.constexpr = shared._split(NW, QC)
    RL: gl.constexpr = gl.SliceLayout(0, gl.SliceLayout(2, mx.a_layout(SK, NW // SK)))
    SL: gl.constexpr = gl.SliceLayout(
        0, gl.SliceLayout(2, mx.scale_layout(SK, NW // SK, 0))
    )
    # The rows' offsets are int32 buffer offsets: the launch's rows bound them.
    gl.static_assert(R * H < 2**31, "the rows' input offsets must fit int32")
    # Every tile's input loads at once (one round trip, not one a tile).
    xs = ()
    if TOKIN:
        xg = (
            mb.scratch
            + schedule.region(mb.plan, "xg")
            + (1 - mb.peers.parity) * schedule.peer_copy(mb.plan, "xg")
        )
        x8 = xg.to(gl.pointer_type(ops.x8.dtype.element_ty), bitcast=True)
        x8s = xg.to(gl.pointer_type(ops.x8s.dtype.element_ty), bitcast=True)
    for t in gl.static_range((NR + 15) // 16):
        rows = ROW0 + t * 16 + sam
        rc = gl.minimum(rows, END - 1)
        if QC > 16:
            # Two N waves: the rows once into LDS (shared.issue_steps here,
            # store_steps a tile below), not once a wave.
            if TOKIN:
                # The rows' offsets in the loads' layouts (no conversion).
                xs += (
                    _issue_rows(
                        mb,
                        x8,
                        ROW0 + t * 16,
                        END,
                        s * KS,
                        H + s * (KS // 32),
                        1,
                        KS // 32,
                        ".cv",
                    ),
                )
            else:
                xs += (
                    shared.issue_steps(
                        ops.x8,
                        rc * H + s * KS,
                        ops.x8s,
                        rc * (H // 32) + s * (KS // 32),
                        rows < END,
                        1,
                        KS // 32,
                        "",
                    ),
                )
        elif TOKIN:
            xs += (
                shared.load_steps(
                    x8,
                    8 * mb.row_offset(rc) + s * KS,
                    x8s,
                    8 * mb.row_offset(rc) + H + s * (KS // 32),
                    rows < END,
                    1,
                    KS // 32,
                    QC,
                    ".cv",
                ),
            )
        else:
            ra = ROW0 + t * 16 + gl.arange(0, 16, RL)
            rs = ROW0 + t * 16 + gl.arange(0, 16, SL)
            xs += (
                shared.load_steps(
                    ops.x8,
                    gl.minimum(ra, END - 1) * H + s * KS,
                    ops.x8s,
                    gl.minimum(rs, END - 1) * (H // 32) + s * (KS // 32),
                    ra < END,
                    1,
                    KS // 32,
                    QC,
                    "",
                ),
            )
    return xs


@gluon.jit
def _rsx_seen(mb, ROW0: gl.constexpr, NR: gl.constexpr):
    NW: gl.constexpr = gl.num_warps()
    mfma: gl.constexpr = shared._mfma_layout(NW)
    END: gl.constexpr = ROW0 + NR
    RSXR: gl.constexpr = "rsxp" if schedule.token_parallel(mb.plan) else "rsx"
    sam = gl.arange(0, 16, gl.SliceLayout(1, mfma))
    seen = ()
    for t in gl.static_range((NR + 15) // 16):
        at = mb.row_offset(gl.minimum(ROW0 + t * 16 + sam, END - 1))
        seen += (cdna4.buffer_load(mb.scratch, mb.pairs(RSXR, at), cache=".cv"),)
    return seen


@gluon.jit
def _qkv_rows(
    mb,
    ops,
    wts,
    s,
    cb,
    H: gl.constexpr,
    ROW0: gl.constexpr,
    NR: gl.constexpr,
    xs=None,
    seen=None,
):
    """:func:`qkv_stage`'s rows ``ROW0 .. ROW0 + NR`` of K split ``s``,
    columns ``QC cb ..``."""
    NW: gl.constexpr = gl.num_warps()
    SPLITS: gl.constexpr = qkv_splits(qkv_rows(mb.plan))
    QC: gl.constexpr = qkv_columns(qkv_rows(mb.plan))
    KS: gl.constexpr = H // SPLITS
    mfma: gl.constexpr = shared._mfma_layout(NW)
    END: gl.constexpr = ROW0 + NR
    T: gl.constexpr = (NR + 15) // 16
    sam = gl.arange(0, 16, gl.SliceLayout(1, mfma))
    cm = gl.arange(0, 16, gl.SliceLayout(1, mfma))[:, None]
    cn = cb * QC + gl.arange(0, QC, gl.SliceLayout(0, mfma))[None, :]
    if xs is None:
        xs = _qkv_inputs(mb, ops, s, H, ROW0, NR)
    RSX: gl.constexpr = schedule.reads(mb.plan, "qkv", "rsx")
    SEEN: gl.constexpr = seen is not None
    if RSX:
        # Every tile's rsqrt in one poll (a poll waits for every load in
        # flight: one a tile was a round trip a tile). The input is the last
        # join's unnormalized y2 w (fold_plan): its rows' rsqrt from fmx (with
        # token parallel the row's owner's).
        RSXR: gl.constexpr = "rsxp" if schedule.token_parallel(mb.plan) else "rsx"
        ridx = ()
        for t in gl.static_range(T):
            ridx += (mb.row_offset(gl.minimum(ROW0 + t * 16 + sam, END - 1)),)
        if not SEEN:
            rsxs = mb.poll_many((RSXR,) * T, ridx)
    accs = ()
    for t in gl.static_range(T):
        if QC > 16:
            a_smem, s_smem = shared.store_steps(xs[t], KS // 32)
            accs += (
                shared._group_chain(
                    a_smem, s_smem, wts, gl.zeros([16, QC], gl.float32, mfma)
                ),
            )
        else:
            accs += (
                shared._group_chain_regs(
                    xs[t], wts, gl.zeros([16, QC], gl.float32, mfma)
                ),
            )
    if RSX and SEEN:
        tg = mb.tag.to(gl.int64) & 0xFFFFFFFF
        fresh = 1
        for t in gl.static_range(T):
            fresh = fresh & gl.min(
                (((seen[t] >> 32) & 0xFFFFFFFF) == tg).to(gl.int32), axis=0
            )
        if fresh == 0:
            rsxs = mb.poll_many((RSXR,) * T, ridx)
        else:
            rsxs = ()
            for t in gl.static_range(T):
                rsxs += (mailbox._payload(seen[t]),)
    for t in gl.static_range(T):
        acc = accs[t]
        if RSX:
            acc = acc * rsxs[t].to(gl.float32, bitcast=True)[:, None]
        out_rows = ROW0 + t * 16 + cm
        if _qkv_zs(mb.plan):
            # Zero-sentinel words (core.att_zs): qn polls and zeroes the q
            # columns, kv the kv columns.
            live = out_rows < END
            mb.store_zs(
                "qkqz",
                (out_rows * SPLITS + s) * Q_RANK + cn,
                acc,
                mask=live & (cn < Q_RANK),
            )
            mb.store_zs(
                "qkkz",
                (out_rows * SPLITS + s) * KV_DIM + cn - Q_RANK,
                acc,
                mask=live & (cn >= Q_RANK),
            )
        else:
            mb.put(
                "qkvp",
                mb.row_offset(out_rows) + s * QKV + cn,
                acc,
                mask=out_rows < END,
            )


@gluon.jit
def _issue_rows(
    mb,
    ptr,
    row0,
    END: gl.constexpr,
    col_byte,
    scale_byte,
    SCALE_STRIDE: gl.constexpr,
    GROUPS: gl.constexpr,
    CACHE: gl.constexpr,
):
    """:func:`shared.issue_tile` of the 16 rows from ``row0`` (rows from
    ``END`` masked)."""
    SP: gl.constexpr = shared._step_rows(GROUPS)
    NW: gl.constexpr = gl.num_warps()
    ptr = ptr.to(gl.pointer_type(gl.uint8), bitcast=True)
    l3: gl.constexpr = gl.BlockedLayout([1, 1, 16], [2, 4, 8], [1, NW, 1], [2, 1, 0])
    r3 = row0 + gl.arange(0, 16, gl.SliceLayout(1, gl.SliceLayout(2, l3)))
    m3 = r3[:, None, None]
    t3 = gl.arange(0, SP, gl.SliceLayout(0, gl.SliceLayout(2, l3)))[None, :, None]
    k3 = gl.arange(0, 128, gl.SliceLayout(0, gl.SliceLayout(1, l3)))[None, None, :]
    c3 = 8 * mb.row_offset(r3) + col_byte
    a = cdna4.buffer_load(
        ptr,
        c3[:, None, None] + t3 * 128 + k3,
        mask=(m3 < END) & (t3 * 128 + k3 < GROUPS * 32),
        cache=CACHE,
    )
    ls: gl.constexpr = gl.BlockedLayout([1, 1, 4], [16, 4, 1], [1, NW, 1], [2, 1, 0])
    rs = row0 + gl.arange(0, 16, gl.SliceLayout(1, gl.SliceLayout(2, ls)))
    ts = gl.arange(0, SP, gl.SliceLayout(0, gl.SliceLayout(2, ls)))[None, :, None]
    js = gl.arange(0, 4, gl.SliceLayout(0, gl.SliceLayout(1, ls)))[None, None, :]
    cs = 8 * mb.row_offset(rs) + scale_byte
    g = ts * 4 + js
    sc = cdna4.buffer_load(
        ptr,
        cs[:, None, None] + g * SCALE_STRIDE,
        mask=(rs < END)[:, None, None] & (g < GROUPS),
        cache=CACHE,
    )
    return a, sc


@gluon.jit
def _qkv_row(mb, row, col0, N: gl.constexpr, GROUP: gl.constexpr = True):
    """Add a row's qkv split partials into BF16 columns.

    Row ``row``'s ``N`` columns of ``[q | kv]`` from ``col0``: the qkv
    splits' partials, polled as they land, added in split order and rounded
    to BF16 (the GEMM's output), as FP32 ``[GP, 32]`` in
    :func:`moe_input._group_layout`: groups past the ``N / 32`` (to a power
    of two ``GP``) are zero. Without ``GROUP`` in the poll's layout
    (:func:`_poll_layout`).
    """
    G: gl.constexpr = N // 32
    GP: gl.constexpr = triton.next_power_of_2(G)
    # A pair a column a thread at most (no copies): GP / 16 columns.
    pl: gl.constexpr = _poll_layout(GP, gl.num_warps())
    g = gl.arange(0, GP, gl.SliceLayout(1, pl))[:, None]
    j = gl.arange(0, 32, gl.SliceLayout(0, pl))[None, :]
    SPLITS: gl.constexpr = qkv_splits(qkv_rows(mb.plan))
    if _qkv_zs(mb.plan):
        # Zero-sentinel words (_qkv_rows): the waves past G poll group G - 1
        # (every wave spins), then this row's words are zeroed (each has
        # this task as its one reader).
        REGION: gl.constexpr = "qkqz" if col0 == 0 else "qkkz"
        at = row * (SPLITS * N) + gl.minimum(g, G - 1) * 32 + j
        indices = ()
        for k in gl.static_range(SPLITS):
            indices += (at + k * N,)
        got = mb.poll_mixed((REGION,) * SPLITS, indices)
        # The waves past G poll group G - 1 too: every wave has its words
        # before any zeroes them.
        gl.barrier()
        for k in gl.static_range(SPLITS):
            mb.rearm_zs(REGION, indices[k], mask=(g < G) & (j >= 0))
    else:
        at = mb.row_offset(row) + col0 + gl.minimum(g, G - 1) * 32 + j
        regions: gl.constexpr = ("qkvp",) * SPLITS
        indices = ()
        for k in gl.static_range(SPLITS):
            indices += (at + k * QKV,)
        NW: gl.constexpr = gl.num_warps()
        hl = gl.arange(0, 64 * NW, mailbox.lane_layout(NW))
        got = mb.poll_many_waves(
            regions, indices, ((hl // 64) * (GP // NW) < G).to(gl.int32)
        )
    x = got[0].to(gl.float32, bitcast=True)
    for k in gl.static_range(1, SPLITS):
        x += got[k].to(gl.float32, bitcast=True)
    x = gl.where(g < G, x.to(gl.bfloat16).to(gl.float32), 0.0)
    if GROUP:
        x = gl.convert_layout(x, moe_input._group_layout(gl.num_warps()))
    return x


@gluon.constexpr_function
def _poll_layout(gp, num_warps):
    """``[gp, 32]`` (``gp`` 16 to 128) over the CTA without copies."""
    per = max(int(gp) // 16, 1)
    return gl.BlockedLayout(
        [1, per], [64 // (32 // per), 32 // per], [num_warps, 1], [1, 0]
    )


@gluon.jit
def qn_stage(
    mb, row, ops, EPS: gl.constexpr, STAGE: gl.constexpr, PEER: gl.constexpr = False
):
    """Row ``row`` of qn: ``rmsnorm_quantize_fp8_group32`` of its q. With
    ``PEER`` (a token-parallel front) to every rank's ``qwg``."""
    mb.stamp(STAGE, trace.START)
    G: gl.constexpr = Q_RANK // 32
    GP: gl.constexpr = triton.next_power_of_2(G)
    # In the poll's layout throughout (no conversion past the poll).
    pl: gl.constexpr = _poll_layout(GP, gl.num_warps())
    g = gl.arange(0, GP, gl.SliceLayout(1, pl))
    col = g[:, None] * 32 + gl.arange(0, 32, gl.SliceLayout(0, pl))[None, :]
    live = (g < G)[:, None]
    # Loads that do not wait for the poll issue before it.
    w = gl.load(ops.q_norm + col, mask=live, other=0.0).to(gl.float32)
    x = _qkv_row(mb, row, 0, Q_RANK, False)
    mb.stamp(STAGE, trace.READY)
    inv = gl.rsqrt(gl.sum(gl.sum(x * x, axis=1), axis=0) / Q_RANK + EPS)
    normalized = (x * inv * w).to(gl.bfloat16).to(gl.float32)
    codes, exponent = moe_input._quantize_e4m3(normalized)
    row64 = row.to(gl.int64)
    gl.store(ops.qc_out + row64 * Q_RANK + col, codes, mask=live)
    gl.store(ops.qs_out + row64 * G + g, exponent.to(gl.uint8), mask=g < G)
    words = mx.pack_bytes(codes)  # [GP, 8]
    wg = gl.arange(0, GP, gl.SliceLayout(1, words.type.layout))[:, None]
    wj = gl.arange(0, 8, gl.SliceLayout(0, words.type.layout))[None, :]
    rw = 2 * mb.row_offset(row)
    e = moe_input._pack_exponents(exponent, GP // 4)
    ei = gl.arange(0, GP // 4, e.type.layout)
    if PEER:
        gl.static_assert(
            schedule.rows(mb.plan) > 8, "a token-parallel front is past 8 rows"
        )
        for p in gl.static_range(schedule.world(mb.plan)):
            mb.store_words_peer("qwg", p, rw + wg * 8 + wj, words, mask=wg < G)
            mb.store_words_peer("qwg", p, rw + Q_RANK // 4 + ei, e, mask=ei < G // 4)
        mb.raise_flag_peers("qgf", mb.row_offset(row))
    else:
        mb.store_words("qw", rw + wg * 8 + wj, words, mask=wg < G)
        mb.store_words("qw", rw + Q_RANK // 4 + ei, e, mask=ei < G // 4)
        if _qw_zs(mb.plan):
            # Zero-sentinel words too (core.att_zs): wqb polls them, att
            # zeroes them.
            zw = row * qw_zs_row()
            mb.store_zs("qwz", zw + wg * 8 + wj, words, mask=wg < G)
            mb.store_zs("qwz", zw + Q_RANK // 4 + ei, e, mask=ei < G // 4)
        elif schedule.rows(mb.plan) <= 8:
            # Tagged pairs too: wqb polls them (shared.poll_steps).
            mb.put("qwp", mb.row_offset(row) + wg * 8 + wj, words, mask=wg < G)
            mb.put("qwp", mb.row_offset(row) + Q_RANK // 4 + ei, e, mask=ei < G // 4)
        mb.raise_flag("qflag", mb.row_offset(row))
    mb.stamp(STAGE, trace.END)


@gluon.constexpr_function
def _pair_layout(num_warps):
    """The layout :func:`_pairs` returns its halves in."""
    return gl.SliceLayout(
        2, gl.BlockedLayout([1, 1, 2], [16, 4, 1], [num_warps, 1, 1], [2, 1, 0])
    )


@gluon.jit
def _rope_pairs(even, odd, cs, pair, rope):
    """Rotate interleaved column pairs.

    ``even, odd`` (columns ``2 p, 2 p + 1``) after ``_rotate_interleaved``
    where ``rope``: cosine ``cs[pair]``, sine ``cs[32 + pair]``.
    """
    return _rope_apply(even, odd, _rope_table(cs, pair, rope), rope)


@gluon.jit
def _rope_table(cs, pair, rope):
    """The ``(cosine, sine)`` of :func:`_rope_pairs` (loads only)."""
    cosine = gl.load(cs + pair, mask=rope, other=1.0)
    sine = gl.load(cs + ROPE_DIM // 2 + pair, mask=rope, other=0.0)
    return cosine, sine


@gluon.jit
def _rope_apply(even, odd, table, rope):
    """:func:`_rope_pairs` with its :func:`_rope_table` loaded."""
    cosine, sine = table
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
def kv_stage(
    mb,
    row,
    ops,
    page_stride,
    pages,
    EPS: gl.constexpr,
    STAGE: gl.constexpr,
    FLAG: gl.constexpr = True,
    PEER: gl.constexpr = False,
    RANK: gl.constexpr = 0,
):
    """Write row ``row``'s SWA record.

    Row ``row`` of kv: ``swa_rope_insert``'s SWA row of its kv, in the
    SWA cache of ``pages`` pages ``page_stride`` bytes apart; a row in
    the null page (page 0) writes nothing. A negative ``pages`` is a cache
    of ``-pages`` pages without a null page. Without
    ``FLAG`` the caller raises the row's ``kvf`` later (its stores land
    meanwhile).
    """
    mb.stamp(STAGE, trace.START)
    G: gl.constexpr = KV_DIM // 32
    gl_: gl.constexpr = moe_input._group_layout(gl.num_warps())
    g = gl.arange(0, G, gl.SliceLayout(1, gl_))[:, None]
    j = gl.arange(0, 32, gl.SliceLayout(0, gl_))[None, :]
    d = g * 32 + j
    # Loads that do not wait for the poll issue before it.
    w = gl.load(ops.kv_norm + d).to(gl.float32)
    # The group layout holds the row in every wave (16 groups of 32: 8
    # consecutive columns a lane): the norm's sums stay in the wave and a
    # column pair is in one lane, so the RoPE splits and joins in registers
    # (no LDS round trip, no barrier).
    pd = gl.split(gl.reshape(d, [G, 16, 2]))[0]
    rope = pd >= HEAD_DIM - ROPE_DIM
    position = gl.maximum(gl.load(ops.positions + row), 0)
    table = _rope_table(
        ops.cos_sin + position * ROPE_DIM, (pd - (HEAD_DIM - ROPE_DIM)) // 2, rope
    )
    slot = gl.load(ops.slots + row)
    x = _qkv_row(mb, row, Q_RANK, KV_DIM)
    mb.stamp(STAGE, trace.READY)
    rstd = gl.rsqrt(gl.sum(gl.sum(x * x, axis=1), axis=0) / KV_DIM + EPS)
    normalized = (x * rstd * w).to(gl.bfloat16).to(gl.float32)
    even, odd = gl.split(gl.reshape(normalized, [G, 16, 2]))
    lo, hi = _rope_apply(even, odd, table, rope)
    rotated = gl.convert_layout(
        gl.reshape(gl.join(lo, hi), [G, 32]).to(gl.bfloat16).to(gl.float32), gl_
    )
    amax = gl.maximum(gl.max(gl.abs(rotated), axis=1), 1.0e-4)
    bits = (amax * (1.0 / 448.0)).to(gl.int32, bitcast=True)
    exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(gl.int32)
    scale = (exponent << 23).to(gl.float32, bitcast=True)
    codes = gl.div_rn(rotated, scale[:, None]).to(gl.float8e4nv)
    P: gl.constexpr = 64
    floor = (pages > 0).to(gl.int64) * P
    live = (slot >= floor) & (slot < gl.abs(pages).to(gl.int64) * P)
    page = gl.maximum(slot, 0) // P
    at = gl.maximum(slot, 0) % P
    base = ops.swa + page * page_stride.to(gl.int64)
    # Written through: the launch's attention core reads the record past the
    # caches once the row's flag is up.
    # Buffer stores (a gl.store .wt is volatile: a vmcnt(0) after each); the
    # flag's release waits for them.
    cdna4.buffer_store(
        codes.to(gl.uint8, bitcast=True),
        base,
        (at * KV_DIM + d).to(gl.int32),
        mask=live & (d >= 0),
        cache=".wt",
    )
    ge = gl.arange(0, G, gl.SliceLayout(1, gl_))
    cdna4.buffer_store(
        exponent.to(gl.uint8),
        base,
        (P * KV_DIM + at * SWA_SCALE_BYTES + ge).to(gl.int32),
        mask=live & (ge >= 0),
        cache=".wt",
    )
    if PEER:
        # The record to every other rank's kvg (its kvc writes it there):
        # a word 4 codes, little-endian, as the cache holds them.
        ev, od = gl.split(
            gl.reshape(codes.to(gl.uint8, bitcast=True).to(gl.int32), [G, 16, 2])
        )
        c0, c2 = gl.split(gl.reshape(ev, [G, 8, 2]))
        c1, c3 = gl.split(gl.reshape(od, [G, 8, 2]))
        cw = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24)
        ci = (
            gl.arange(0, G, gl.SliceLayout(1, cw.type.layout))[:, None] * 8
            + gl.arange(0, 8, gl.SliceLayout(0, cw.type.layout))[None, :]
        )
        eg = gl.arange(0, G, exponent.type.layout)
        ew = gl.sum(gl.reshape(exponent << ((eg % 4) * 8), [G // 4, 4]), axis=1)
        ei = KV_DIM // 4 + gl.arange(0, G // 4, ew.type.layout)
        mr = mb.row(row)
        for p in gl.static_range(schedule.world(mb.plan)):
            if p != RANK:
                mr.put_peer("kvg", p, ci, cw)
                mr.put_peer("kvg", p, ei, ew)
    if FLAG:
        mb.raise_flag("kvf", mb.row_offset(row))
    mb.stamp(STAGE, trace.END)


@gluon.jit
def kvc_stage(mb, row, ops, page_stride, pages, STAGE: gl.constexpr):
    """Write a peer's row ``row``'s SWA record (its kv_stage's kvg words)
    into this rank's SWA cache, then raise its kvf."""
    mb.stamp(STAGE, trace.START)
    G: gl.constexpr = KV_DIM // 32
    NW: gl.constexpr = gl.num_warps()
    l2: gl.constexpr = gl.BlockedLayout([1, 1], [8, 8], [NW, 1], [1, 0])
    l1: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    ci = (
        gl.arange(0, G, gl.SliceLayout(1, l2))[:, None] * 8
        + gl.arange(0, 8, gl.SliceLayout(0, l2))[None, :]
    )
    ei = gl.arange(0, G // 4, l1)
    slot = gl.load(ops.slots + row)
    mr = mb.row(row)
    cw = mr.poll("kvg", ci)
    ew = mr.poll("kvg", KV_DIM // 4 + ei)
    mb.stamp(STAGE, trace.READY)
    P: gl.constexpr = 64
    floor = (pages > 0).to(gl.int64) * P
    live = (slot >= floor) & (slot < gl.abs(pages).to(gl.int64) * P)
    page = gl.maximum(slot, 0) // P
    at = gl.maximum(slot, 0) % P
    base = ops.swa + page * page_stride.to(gl.int64)
    cp = (base + at * KV_DIM).to(gl.pointer_type(gl.int32), bitcast=True)
    ep = (base + P * KV_DIM + at * SWA_SCALE_BYTES).to(
        gl.pointer_type(gl.int32), bitcast=True
    )
    cdna4.buffer_store(cw, cp, ci, mask=live & (ci >= 0), cache=".wt")
    cdna4.buffer_store(ew, ep, ei, mask=live & (ei < G // 4), cache=".wt")
    mb.raise_flag("kvf", mb.row_offset(row))
    mb.stamp(STAGE, trace.END)


@gluon.jit
def wqb_weights(task, ops, N: gl.constexpr, live=True):
    """Issue the loads of wqb task ``task``'s weights (``N`` columns,
    :func:`wqb_columns`; none unless ``live``; for :func:`wqb_stage`)."""
    mfma: gl.constexpr = shared._mfma_layout(gl.num_warps())
    sbn = task * N + gl.arange(0, N, gl.SliceLayout(0, mfma))
    return shared._issue_groups(
        ops.wqb,
        sbn * Q_RANK,
        ops.wqb_s,
        sbn * (Q_RANK // 32),
        N,
        Q_RANK // 32,
        live,
    )


@gluon.jit
def wqb_stage(mb, task, ops, wts, STAGE: gl.constexpr, PEER: gl.constexpr = False):
    """Run task ``task`` of wqb: ``wqb_columns`` query columns of every
    row, with its weights ``wts`` from :func:`wqb_weights`."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    COLUMNS: gl.constexpr = wqb_columns(R)
    RP: gl.constexpr = triton.next_power_of_2(R)
    NW: gl.constexpr = gl.num_warps()
    N: gl.constexpr = schedule.dims(mb.plan).world
    QC: gl.constexpr = (HEADS // N) * HEAD_DIM
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    pl: gl.constexpr = _pair_layout(NW)
    # The RoPE tables of every tile load before the poll (they do not wait
    # for it).
    col = (
        task * COLUMNS + 2 * gl.arange(0, COLUMNS // 2, gl.SliceLayout(0, pl))[None, :]
    )
    d = col % HEAD_DIM
    tables = ()
    for t in gl.static_range((R + 15) // 16):
        r = t * 16 + gl.arange(0, 16, gl.SliceLayout(1, pl))[:, None]
        position = gl.maximum(gl.load(ops.positions + gl.minimum(r, R - 1)), 0)
        tables += (
            _rope_table(
                ops.cos_sin + position * ROPE_DIM,
                (d - (HEAD_DIM - ROPE_DIM)) // 2,
                (d >= HEAD_DIM - ROPE_DIM) & (r < R),
            ),
        )
    if R > 8:
        fr = gl.arange(0, RP, lanes)
        if PEER:
            mb.poll_flags("qgf", mb.row_offset(fr))
        else:
            mb.poll_flags("qflag", mb.row_offset(fr))
        gl.barrier()
    else:
        # Up to 8 rows qn's pairs in one poll.
        a_smem, s_smem = shared.poll_steps(mb, "qwp", Q_RANK // 4, Q_RANK // 32, True)
    mb.stamp(STAGE, trace.READY)
    if PEER:
        qw = mb._words("qwg").to(gl.pointer_type(gl.uint8), bitcast=True)
    else:
        qw = mb._words("qw").to(gl.pointer_type(gl.uint8), bitcast=True)
    T: gl.constexpr = (R + 15) // 16
    # Past 24 rows every tile's rows go into LDS under one barrier and their
    # K splits are summed under another (not two a tile); up to 24 rows a
    # tile at a time (24 rows in serving: slower).
    BATCH: gl.constexpr = R > 24
    if R > 8:
        # Every tile's loads at once (one round trip, not one a tile).
        if BATCH:
            p_bufs = shared.pair_sums(wts, T)
        loads = ()
        for t in gl.static_range(T):
            loads += (shared.issue_tile(mb, qw, t, 0, Q_RANK, 1, Q_RANK // 32, ".cv"),)
        if BATCH:
            a_bufs, s_bufs = shared.store_tiles(loads, Q_RANK // 32, T)
            outs = shared.chain_pairs_tiles(a_bufs, s_bufs, wts, p_bufs, T)
    for t in gl.static_range(T):
        if BATCH:
            even, odd = outs[t]
        else:
            if R > 8:
                a_smem, s_smem = shared.store_steps(loads[t], Q_RANK // 32)
            even, odd = shared._chain_pairs(a_smem, s_smem, wts)
        r = t * 16 + gl.arange(0, 16, gl.SliceLayout(1, pl))[:, None]
        lo, hi = _rope_apply(even, odd, tables[t], (d >= HEAD_DIM - ROPE_DIM) & (r < R))
        out = ops.q_out + r.to(gl.int64) * QC + col
        gl.store(out, lo.to(gl.bfloat16), mask=r < R)
        gl.store(out + 1, hi.to(gl.bfloat16), mask=r < R)
        # The launch's attention core polls the pairs themselves.
        word = (lo.to(gl.bfloat16).to(gl.int16, bitcast=True).to(gl.int32) & 0xFFFF) | (
            hi.to(gl.bfloat16).to(gl.int16, bitcast=True).to(gl.int32) << 16
        )
        mb.put("qp", mb.row_offset(r) + col // 2, word, mask=r < R)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def wqb_spread_stage(
    mb, first, count, ops, wts, STAGE: gl.constexpr, PEER: gl.constexpr = False
):
    """Run a spread CTA's ``count`` wqb tasks from ``first``
    (:func:`wqb_spread_cta`; their weights ``wts`` from
    :func:`wqb_spread_weights`): one poll of qn's pairs, one chain of every
    column slot over the whole K, then :func:`wqb_stage`'s RoPE and puts of
    the live columns."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    gl.static_assert(R <= 8, "a spread wqb serves up to 8 rows")
    NW: gl.constexpr = gl.num_warps()
    N: gl.constexpr = schedule.dims(mb.plan).world
    QC: gl.constexpr = (HEADS // N) * HEAD_DIM
    # The chain's column pairs where the MFMA leaves them (a lane 4 columns
    # of a row: shared._chain_one_split), so the epilogue moves no data.
    pairs = gl.reshape(
        gl.zeros(
            [16, SPREAD_SLOTS], gl.float32, gl.SliceLayout(0, mx.mfma_layout(1, NW))
        ),
        [16, SPREAD_SLOTS // 2, 2],
    )
    pl: gl.constexpr = gl.split(pairs)[0].type.layout
    # Each pair's even column slot, its column and liveness.
    slot = 2 * gl.arange(0, SPREAD_SLOTS // 2, gl.SliceLayout(0, pl))[None, :]
    col, live = _spread_cols(mb.plan, first, count, slot)
    d = col % HEAD_DIM
    r = gl.arange(0, 16, gl.SliceLayout(1, pl))[:, None]
    position = gl.maximum(gl.load(ops.positions + gl.minimum(r, R - 1)), 0)
    # The RoPE table loads before the poll (it does not wait for it).
    table = _rope_table(
        ops.cos_sin + position * ROPE_DIM,
        (d - (HEAD_DIM - ROPE_DIM)) // 2,
        (d >= HEAD_DIM - ROPE_DIM) & (r < R) & live,
    )
    if _qw_zs(mb.plan):
        a_smem, s_smem = shared.poll_steps(
            mb, "qwz", Q_RANK // 4, Q_RANK // 32, True, 0, qw_zs_row()
        )
    else:
        a_smem, s_smem = shared.poll_steps(mb, "qwp", Q_RANK // 4, Q_RANK // 32, True)
    mb.stamp(STAGE, trace.READY)
    chain = shared._chain_one_split(a_smem, s_smem, wts)
    even, odd = gl.split(
        gl.reshape(chain.to(gl.bfloat16).to(gl.float32), [16, SPREAD_SLOTS // 2, 2])
    )
    even = gl.convert_layout(even, pl)
    odd = gl.convert_layout(odd, pl)
    lo, hi = _rope_apply(even, odd, table, (d >= HEAD_DIM - ROPE_DIM) & (r < R))
    out = ops.q_out + r.to(gl.int64) * QC + col
    keep_rows = (r < R) & live
    gl.store(out, lo.to(gl.bfloat16), mask=keep_rows)
    gl.store(out + 1, hi.to(gl.bfloat16), mask=keep_rows)
    # The launch's attention core polls the pairs themselves.
    word = (lo.to(gl.bfloat16).to(gl.int16, bitcast=True).to(gl.int32) & 0xFFFF) | (
        hi.to(gl.bfloat16).to(gl.int16, bitcast=True).to(gl.int32) << 16
    )
    if _q_zs(mb.plan):
        # Zero-sentinel words (core.att_zs): att polls them, atc zeroes them.
        mb.store_zs("qz", r * (QC // 2) + col // 2, word, mask=keep_rows)
    else:
        mb.put("qp", mb.row_offset(r) + col // 2, word, mask=keep_rows)
    mb.stamp(STAGE, trace.END)


def zs_fixed() -> tuple[tuple[str, int], ...]:
    """The front's fixed regions of zero-sentinel words (``core.att_zs``):
    qkv's split partials of 8 rows, the q columns (``qkqz``) and the kv
    columns (``qkkz``), each [row][split][column]."""
    splits = 2  # qkv_splits up to 8 rows
    return (
        ("qkqz", 8 * splits * int(Q_RANK) // 2),
        ("qkkz", 8 * splits * int(KV_DIM) // 2),
        ("qwz", 8 * qw_zs_row() // 2),
    )


@gluon.constexpr_function
def qw_zs_row():
    """Words of a row in ``qwz``: qn's code words, then its exponents 4 a
    word (``qwp``'s layout)."""
    return int(Q_RANK) // 4 + int(Q_RANK) // 128


@gluon.constexpr_function
def _qw_zs(plan):
    """Whether qn stores wqb's input as zero-sentinel words (``qwz``,
    zeroed by att) rather than tagged pairs (``qwp``)."""
    p = plan.plan
    return p.has_stage("qn") and "qwz" in p.stage("qn").writes


@gluon.constexpr_function
def _qkv_zs(plan):
    """Whether qkv stores its split partials as zero-sentinel words (qn's
    in ``qkqz``, kv's in ``qkkz``) rather than tagged pairs (``qkvp``)."""
    p = plan.plan
    return p.has_stage("qkv") and "qkqz" in p.stage("qkv").writes


@gluon.constexpr_function
def _q_zs(plan):
    """Whether wqb stores the rotated query as zero-sentinel words in
    ``qz`` (``layer.layer_plan``'s ATT_ZS knob)."""
    p = plan.plan
    return p.has_stage("wqb") and "qz" in p.stage("wqb").writes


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
    """Encode ``x`` as E2M1 codes.

    ``_e2m1_encode``: the E2M1 code of ``x`` (nearest, ties to the even
    code), as int32.
    """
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
    """Run task ``task`` of iqb: 32 index query columns.

    Task ``task`` of iqb: index query columns ``32 task ..`` (group
    ``task % 4`` of head ``task // 4``) of every row, with its weights
    ``wts`` from :func:`iqb_weights`.
    """
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    # The packed query's offsets are int32 buffer offsets: the launch's rows
    # bound them.
    gl.static_assert(
        R * IQ_HEADS * IQ_DIM < 2**31, "the packed query's offsets must fit int32"
    )
    RP: gl.constexpr = triton.next_power_of_2(R)
    NW: gl.constexpr = gl.num_warps()
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    fr = gl.arange(0, RP, lanes)
    mb.poll_flags("qflag", mb.row_offset(fr))
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    qw = mb._words("qw").to(gl.pointer_type(gl.uint8), bitcast=True)
    pl: gl.constexpr = _pair_layout(NW)
    head = task // (IQ_DIM // COLUMNS)
    group = task % (IQ_DIM // COLUMNS)
    for t in gl.static_range((R + 15) // 16):
        a_smem, s_smem = shared.stage_tile(mb, qw, t, 0, Q_RANK, 1, Q_RANK // 32, ".cv")
        even, odd = shared._chain_pairs(a_smem, s_smem, wts)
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
            unit * (IQ_DIM // 2) + group * (COLUMNS // 2) + p,
            mask=live,
            cache=".wt",
        )
        er = t * 16 + gl.arange(0, 16, gl.SliceLayout(1, pl))
        cdna4.buffer_store(
            exponent.to(gl.uint8),
            iops.s_out,
            (er * IQ_HEADS + head) * 4 + group,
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
    # The rows' offsets are int32 buffer offsets: the launch's rows bound them.
    gl.static_assert(R * H < 2**31, "the rows' input offsets must fit int32")
    xs, xstride = moe_input.x_rows(mb, iops.x, H)
    RSX: gl.constexpr = schedule.reads(mb.plan, STAGE, "rsx")
    if RSX:
        # The input is the last join's unnormalized y2 w (fold_plan): the
        # rows' rsqrt from fmx (token parallel, the row's owner's).
        RSXR: gl.constexpr = "rsxp" if schedule.token_parallel(mb.plan) else "rsx"
        rsx = mb.poll(RSXR, mb.row_offset(gl.minimum(r, R - 1))).to(
            gl.float32, bitcast=True
        )
    acc = gl.zeros([RP], gl.float32, gl.SliceLayout(1, layout))
    for k0 in range(0, H, IQ_K):
        w = gl.load(iops.wp + task * H + k0 + k).to(gl.float32)
        x = cdna4.buffer_load(
            xs,
            r[:, None] * xstride + k0 + k[None, :],
            mask=live,
            other=0.0,
            cache=CACHE,
        ).to(gl.float32)
        acc += gl.sum(x * w[None, :], axis=1)
    mb.stamp(STAGE, trace.READY)
    if RSX:
        acc = acc * rsx
    weight = acc.to(gl.bfloat16).to(gl.float32)
    weight = (weight * iops.SCALE).to(gl.bfloat16).to(gl.float32)
    cdna4.buffer_store(weight, iops.w_out, r * IQ_HEADS + task, mask=r < R, cache=".wt")
    mb.raise_flag("iqf", IQ_HEADS * IQ_DIM // COLUMNS + task)
    mb.stamp(STAGE, trace.END)
