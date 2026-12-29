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

"""MXFP4 experts of one Muse Spark rank (8 picks a row).

At TP8 / EP1 every rank holds all 256 experts, each sharded over its
intermediate dimension: the rank's 512 of 4096. The stages read the regular
path's preprocessed weights in place (gdot128-shuffled E2M1 bytes and
CDNA4-swizzled E8M0 scales, as ``decode_stage1`` / ``decode_stage2`` read
them): a second copy of every expert would not fit.

The launch's rows pick ``U`` distinct experts (8 for one row; consecutive
tokens share many). A pick owns its expert when no earlier row picked it;
slot ``i`` is the ``i``-th owning pick in (row, pick) order. Row 0 owns all
its picks, so slot ``i < 8`` is row 0's pick ``i`` at any row count. A task
of lane ``l`` takes slots ``l, l + 8, ...`` (from 5 to 8 rows with 33 to 44
slots another permutation, :func:`_lane_slot`): each expert's weights stream
once for every row that picked it. Row ``r``'s result for slot ``i`` goes to
row ``r``'s entry of the pick that chose that expert, so the combine reads
each row's 8 picks as for one row.

* xq, a task a K quarter of a group of up to 2 rows (:func:`xq_rows`):
  polls the group's whole pooled rows, applies the pre-expert RMS norm, and
  quantizes the quarter to MXFP4 (the regular path's "even" rule), then publishes the
  E2M1 bytes and E8M0 scales as plain words under one flag.
* ex1, 256 tasks. Past KSPLIT_ROWS rows a task sums the whole K of its
  items: an item is 64 of the 1024 interleaved gate / up columns of one
  slot (32 intermediate values, one MXFP4 group), two items a 128-column
  tile, a K quarter of a tile (64 KiB of weights) at a time. Up to 8 rows
  the items are dealt by CTA: CTA ``t`` takes items ``t, t + 256, ..``,
  item ``g`` being item ``g % 16`` of slot ``g // 16`` (:func:`_ex1_items`).
  Past 8 rows they are dealt by lane, the 32 CTAs ``32 l ..`` on lane ``l``
  (as ex2's): CTA ``32 l + j`` takes item ``j % 16`` of the lane's slots
  ``h, h + 2, h + 4, ..`` (``h = j // 16``, :func:`_ex1_whole`). A task
  sums the quarters in K order, each from zero, as exr would, so the result
  is bit-identical to the K split; then it applies SwiGLU (``silu(gate)
  up``) and the regular path's MXFP4 requantization and publishes the
  tile's two items as words (``h1``). Up to KSPLIT_ROWS rows (at most 16
  slots, see there) the 32 tasks of CTAs ``32 l ..`` are lane ``l``'s: a task
  takes 128 columns and a quarter of K of each of the lane's slots (64 KiB
  a slot) and publishes the FP32 partial sums (``p1``) for exr. Either way
  a task issues its first unit's weights once routing names the experts,
  then loads its K (a quarter, or all of it) of every row from xq into LDS,
  one MFMA row each (136 words a row and quarter, not every whole pooled
  row on each of the 256 CTAs).
* exr, up to KSPLIT_ROWS rows only, 64 tasks at one row (lane ``l``, one
  ex1 column block), 256 past it (each lane's slots split over EXR_PARTS
  tasks, one a CTA). For each of its slots, a task polls the 4 K quarters
  of every row that picked the slot's expert, sums them in K order, and
  publishes them in ``h1`` as the whole-K ex1 does, but with a scale word a
  block (:func:`h1_words`). Done once there, an ex2 task reads 72 words a
  row instead of 4096 partials and quantizes nothing:
  polled by all 256 CTAs at once, the partials cost a round trip a row
  bound by the memory-side bandwidth, and each of a lane's 32 ex2 tasks
  would requantize the same rows. Past KSPLIT_ROWS rows exr's stage-wide
  wait (the last ex1 CTA's partials, then exr's own round) is gone: an ex2
  task waits only for the ex1 tasks of its lane's slots, and at 8 rows also
  for those of row 0's first pick (:func:`_ex2_poll_indices_8`).
* ex2, 256 tasks: lane ``l``, 128 of the 4096 output columns over the rank's
  512 intermediate values (32 KiB a slot). A task polls the MXFP4
  intermediates of its lane's first 8 slots at once (every row of each)
  into LDS, its first 4 slots' weights issued before that poll, then runs
  those slots with each slot's weights 4 slots ahead and no poll between
  them. Past one row the gather also keeps each slot's row picks in LDS, so
  a slot reads them in one load rather than a reduction a row. At 8 rows
  each wave takes one real row of the 16-row MFMA result and drops its
  padding row before forming the store. The BF16 partials go to the rank
  that owns those columns, which sums the 8 ranks'
  partials: from 2 to :data:`RZ_ROWS` rows as zero-sentinel words in ``rz``
  (:data:`RZ_ROW_WORDS`), half the bytes, and otherwise as tagged pairs in
  ``rr``.

The slot table (:func:`slots`: each pick's slot, whether it owns its
expert, every row's pick of it) is built once, by one task after the
routing (:func:`slot_table_stage`), and published in ``slt``, with the K
split and past 8 rows (:func:`slot_table`). Up to 8 rows without the K
split every CTA builds it from the routes itself (:func:`ex1_route_slots`,
the stage's own ballots on a pick a lane): its first weights then wait for
the routes and the ballots, not for a stage, its flag and the table's
words. Past 8 rows each CTA
also keeps its lane's slots' experts and row picks in LDS
(:func:`cta_slots`), which ex1 and ex2
read with one load a slot instead of two reductions over the table.

Expert weights cannot load before routing picks the experts. So a CTA runs
the first unit of its ex1 and ex2 tasks in parts: :func:`ex1_poll_routes`
(the first slots' experts and the slot table), :func:`ex1_issue` then
:func:`union_of` with the K split (slot ``l``'s expert is the route's), or
:func:`union_of` then :func:`ex1_issue_tile0` past 8 rows (the tile's
second slot needs the table), or up to 8 rows without the K split
:func:`ex1_route_slots` then :func:`ex1_issue_items`; then
:func:`ex1_prefetch` (the second unit into
LDS), :func:`ex1_xq` (the A operand from xq, while the weights stream),
:func:`ex1_finish`, then :func:`ex2_issue` and :func:`ex2_finish` at ex2's
place in the plan. ex2's first weights issue
after ex1's products: issued with ex1's they sit on ex1's critical path,
and they still arrive before ex2's poll returns. The loads come before the polls: a poll
waits for every earlier load of its wave (``vmcnt`` counts in order), so a
load after a poll would start only when the poll returns. The finish steps
then run the task's other units, one after another.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._extern import (
    wave_ballot_i64,
    wave_mbcnt,
    wave_popcount_i64,
    wave_uniform_i32,
)
from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.decode_common import (
    _cdna4_swizzled_mxfp4_scale_offset,
    _direct_mxfp4_mfma,
    _direct_mxfp4_mfma_layouts,
    _gluon_dot_preshuffled_w_offset,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.quantize_gluon import (
    _mxfp4_quantize_tile,
    _mxfp4_quantize_tile_in_layout,
    scaled_downcast_layout,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, mx, schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.muse_spark import attention, puts
from tokenspeed_kernel_amd.ops.gfx950.monokernel.muse_spark.dims import (
    POOLED,
    PRE_EPS,
    WORLD,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage, placement

TOP_K = gl.constexpr(8)
LANES = gl.constexpr(8)  # slot lanes: the tasks of a column block
INTER = gl.constexpr(512)  # the rank's intermediate values of an expert
W13_N = gl.constexpr(1024)  # interleaved gate / up columns
BLOCK_N = gl.constexpr(128)
M_DUP = gl.constexpr(16)  # MFMA rows; the activation row repeats in each
KSPLIT = gl.constexpr(4)
K_SLICE = gl.constexpr(POOLED // KSPLIT)
NB1 = gl.constexpr(W13_N // BLOCK_N)
NB2 = gl.constexpr(POOLED // BLOCK_N)
EX1_TASKS = gl.constexpr(LANES * NB1 * KSPLIT)
# The CTAs of one ex1 lane (a lane's 8 column blocks x 4 K quarters, or its
# 2 slot halves x 16 items): the same 32 as an ex2 lane's (NB2).
EX1_LANE_TASKS = gl.constexpr(NB1 * KSPLIT)
# An ex1 item past KSPLIT_ROWS rows: 64 of the interleaved gate / up columns
# of one slot over the whole K, so 32 intermediate values, one MXFP4 group.
ITEM_N = gl.constexpr(64)
NB64 = gl.constexpr(W13_N // ITEM_N)
# Up to 8 rows ex1 deals items by CTA (_ex1_items): CTA t runs items t,
# t + EX1_TASKS, .., so one round of items spans EX1_SLOTS slots and a tile
# pairs slots EX1_SLOTS apart.
EX1_SLOTS = gl.constexpr(EX1_TASKS // NB64)
# Up to KSPLIT_ROWS rows ex1 splits K in quarters and exr sums them; past it
# each ex1 task sums the whole K of its items itself (no exr). Up to 2 rows
# (at most 16 slots, 256 items) the whole K gives a busy CTA one item, 128
# KiB, where the split gives every CTA 64 KiB a slot of its lane (one row:
# 8 slots, 64 KiB each). Past it the launch has no exr round, on which every
# ex2 task would wait. At 3 to 8 rows the items are dealt by
# CTA with no slot table stage (_ex1_items, ex1_route_slots): a third item
# runs alone on the CTAs t < 16 (U - 32) (U distinct experts), three K
# quarters in flight, and the first weights go out after the routes and the
# ballots. Dealt by lane, as past 8 rows, the h = 0 CTAs of every lane with
# an odd slot count would run a half-empty tile, and the first weights would
# wait for the slot table.
KSPLIT_ROWS = 2
# The K split only (up to KSPLIT_ROWS rows): past one row each lane's slots
# split over EXR_PARTS exr tasks (a slot of every EXR_PARTS-th round each),
# one task a CTA: an exr task then holds its CTA's ex2 task back by about one
# slot, whatever the slot count. On CTAs 192-255 alone, the lanes there would
# run a round of exr, and when they also had the most slots every ex2 lane
# would wait for it. One row has one slot a lane: one part. A launch that
# ends with qnext splits exr in 2 parts instead (layer.NEXT_BASES).
EXR_PARTS = gl.constexpr(4)
EXR_LANE_TASKS = gl.constexpr(LANES * NB1)  # one part


@gluon.constexpr_function
def h1_words(split_k):
    """Words of an intermediate row in ``h1`` (a pick's): 64 of E2M1 values
    (item c's 32 values at words 4 c .. 4 c + 3), then the scale bytes. With
    the K split (``split_k``: exr in the plan; the layer picks it up to
    KSPLIT_ROWS rows) a word a 128-column block holds its two items' bytes,
    lowest first (72 words): exr writes a whole block. Without it (ex1 sums
    the whole K) a word an item holds its byte (80 words): the two items of
    a block come from different ex1 CTAs, so they cannot share one tagged
    word. With the K split the block word keeps exr's scale put at one word
    a row and ex2's scale poll at 8 words a row (16 without it)."""
    return int(INTER) // 8 + (int(NB1) if split_k else int(NB64))


# h1's room a pick, past the h1_words it holds. The scratch layout (each
# region's offset within its 4 KiB page, and the row stride) affects the
# launch time, and this sizing sets the offsets of the regions after h1 and
# the row stride: change it only with a layer perf A/B.
H1_REGION_WORDS = 256
EX2_TASKS = gl.constexpr(LANES * NB2)  # a 128-column block each
# An ex2 task's first slots (all of them up to 64 distinct experts) are
# gathered in one poll and run unrolled (:func:`ex2_finish`).
EX2_GATHER = gl.constexpr(8)
# Slots whose weights an ex2 task issues before that gather (then one more
# a slot). The gather waits for them anyway (vmcnt counts in order), and it
# waits on the lane's other h1 producers too (the ex1 CTAs of its slots past
# KSPLIT_ROWS rows, exr up to it), so up to 4 slots a lane (32 distinct
# experts) stream while those finish instead of after the gather.
EX2_AHEAD = gl.constexpr(4)
# Past 64 slots up to PAST64_MAX (16 rows), the slots past 64 go by role
# (:func:`_deal_past64`, :func:`_past64_slot`): nibble ``l`` of PAST64_ORDER is lane
# ``l``'s rank ``q``. Ranks 0 .. 2 (lanes 3, 7, 6) run those slots' ex1, slot
# ``64 + q + 3 i`` in table row ``8 + i``, and no second ex2 batch; ranks 3
# .. 6 (lanes 4, 1, 0, 2) run their ex2, slot ``61 + q + 4 i`` in row ``8 +
# i``, in the second batch, and no tail tile; rank 7 (lane 5, whose CTAs
# also run xq) neither. Dealt round robin, a lane with a ninth slot runs a
# tail tile and then a second batch on the same CTAs, the last ex2 to end.
# Past PAST64_MAX a tail lane would need two tail tiles: the slots go round
# robin again.
PAST64_ORDER = gl.constexpr(0x12730645)
PAST64_MAX = gl.constexpr(76)
# From 5 to 8 rows ex1 runs the lone items (slots 32 .. U - 1, slot s on
# CTAs 16 (s - 32) .. 16 (s - 32) + 15, so on lane (s - 32) // 2; see
# EX1_SLOTS). Dealt round robin (slot lane + 8 k), those lanes also take the
# fifth slots, and their ex2 starts only after their own lone tile. With
# LONE_MIN to LONE_MAX slots, _lane_slot gives each of those lanes its own
# lone slots instead, and slots 0 .. 31 to the other lanes.
LONE_MIN = gl.constexpr(33)
LONE_MAX = gl.constexpr(44)
# From 5 to 8 rows the xq tasks run on the CTAs of ex2 lane XQ_LANE
# (layer.ROWS5_8). At 8 rows with LONE_MIN to 38 slots that lane's ex2
# would end last, so in a sliding launch (attention.is_sliding) it gives its
# last slot to another lane (_lane_slot's XQ_GIVES); a full launch keeps the
# deal.
XQ_LANE = gl.constexpr(6)
OWNED_OUT = gl.constexpr(POOLED // WORLD)  # output columns a rank reduces

# Group ``g`` of 32 expert CTAs serves lane ``g``: slot i runs on lane
# i % 8, so when U % 8 != 0 lanes 0 .. U % 8 - 1 carry one slot more.


PEERS = ("rr",)
# From 2 to RZ_ROWS rows ex2 puts its partials into ``rz`` instead of
# ``rr`` (:func:`zs_partials`): the same BF16 pair words, [row][source
# rank][pick][owned column pair], as zero-sentinel words
# (Mailbox.store_zs_peer), 4 bytes instead of an 8-byte tagged pair. ``rz``
# is a fixed peer region (moe_tail.RZ_PEERS) of RZ_ROW_WORDS words a row; a
# word's one reader, the comb task of its columns, zeroes it
# (moe_tail.comb_stages). ``rr`` keeps its place in every row, so no region
# moves with the row count. Past RZ_ROWS rows ex2 keeps ``rr``: at 16 rows
# the zero-sentinel form left the unpool, qnext and out stages waiting for
# every load in flight on entry.
RZ_ROW_WORDS = gl.constexpr(int(WORLD) * int(TOP_K) * int(OWNED_OUT) // 2)
RZ_ROWS = gl.constexpr(8)


@gluon.constexpr_function
def zs_partials(rows) -> bool:
    """Whether ex2 of a launch of ``rows`` rows puts its partials into
    ``rz`` (zero-sentinel words) rather than ``rr``: from 2 to
    :data:`RZ_ROWS` rows."""
    return 1 < int(rows) <= int(RZ_ROWS)


# The slot table (:func:`slot_table_stage`), plain words in row 0 under one
# flag (sltf): a word a pick (its id, slot, whether it owns its expert, the
# slot count), then each pick's row picks ``[pick, row]``. Sized for 16
# rows. Plain words: as tagged pairs, all 256 ex1 CTAs would poll one CTA's
# 2176 pairs.
SLT_PICKS = gl.constexpr(128)
SLT_WORDS = gl.constexpr(128 + 128 * 16)
# The expert input (:func:`xq_stage`): each row's K quarters normed and
# quantized to MXFP4 once, as plain words in the row's copy of xq: a
# quarter's 512 E2M1 bytes (128 words), then its 32 E8M0 scales (8 words).
# An xq task does one K quarter of a group of rows (one poll round trip)
# and raises flag ``quarter * XQ_GROUPS + group`` in row 0 of xqf. ex1 then
# loads 136 words a row and K quarter instead of polling every whole pooled
# row (16 KiB of pairs) on each of its 256 CTAs. A launch's rows split into up to
# XQ_GROUPS groups (:func:`xq_rows`): one row a group up to 8 rows, two at
# 16. An xq task polls its group's whole pooled rows (8 KiB of tagged pairs
# a row) for the norm, so fewer rows a group shorten xq's poll; at 4 rows a
# group the xq CTAs' ex1 falls behind the others at 1 x 8. With one row a
# group at 16 rows, the 64 tasks would wrap onto the heaviest ex1 lanes'
# CTAs.
XQ_QUARTER_WORDS = gl.constexpr(K_SLICE // 8 + K_SLICE // 128)
XQ_GROUPS = gl.constexpr(8)


@gluon.constexpr_function
def xq_rows(rows):
    """Rows of an xq row group in a launch of ``rows`` rows."""
    rp = 1 << (int(rows) - 1).bit_length()
    return max(1, rp // int(XQ_GROUPS))


# The regions that hold plain words (Plan.words).
WORDS = ("slt", "xq")


def regions() -> tuple[tuple[str, int], ...]:
    k, nb1, ks, bn = int(TOP_K), int(NB1), int(KSPLIT), int(BLOCK_N)
    return (
        ("slt", int(SLT_WORDS) // 2),  # words (half the region)
        ("sltf", 1),
        ("xq", int(KSPLIT) * int(XQ_QUARTER_WORDS) // 2),  # words
        ("xqf", int(KSPLIT) * int(XQ_GROUPS)),
        # FP32 [pick][block][K quarter][column] a row: the K split's ex1
        # partials (up to KSPLIT_ROWS rows). Past it no stage writes p1, but
        # it stays, so every row count keeps one scratch layout (see
        # H1_REGION_WORDS: the offsets and the row stride move launch time).
        ("p1", k * nb1 * ks * bn),
        # The MXFP4 intermediate [pick][word] a row (h1_words a pick) in a
        # region of H1_REGION_WORDS a pick (see there).
        ("h1", k * int(H1_REGION_WORDS)),
        (
            "rr",
            int(WORLD) * k * int(OWNED_OUT) // 2,
        ),  # BF16 pairs [source][pick][column] a row
    )


def xq_tasks(rows: int) -> int:
    """The xq tasks of a launch of ``rows``: a K quarter of a row group each."""
    rp = 1 << (rows - 1).bit_length()
    return int(KSPLIT) * (rp // xq_rows(rows))


def slot_table(split_k: bool, rows: int) -> bool:
    """Whether a launch of ``rows`` rows has the slot table stage
    (:func:`slot_table_stage`): with the K split (``split_k``), and past 8
    rows. Up to 8 rows without the K split each ex1 CTA builds the slots
    from the routes itself (:func:`ex1_route_slots`)."""
    return split_k or rows > 8


def stage_names(split_k: bool, rows: int) -> tuple[str, ...]:
    """The expert stages of ``rows`` rows, in plan order: slt only with
    :func:`slot_table`, exr only with the K split."""
    return (
        (("slt",) if slot_table(split_k, rows) else ())
        + ("xq", "ex1")
        + (("exr",) if split_k else ())
        + ("ex2",)
    )


def stages(
    bases: dict[str, int], rows: int, split_k: bool, exr_parts: int | None
) -> tuple[Stage, ...]:
    """The expert stages of ``rows`` token rows, placed by ``bases`` (one
    base each of :func:`stage_names`). With ``split_k`` (the layer's choice
    up to KSPLIT_ROWS rows) ex1 publishes K-quarter partials in ``p1`` and
    exr sums them into ``h1``, each lane's slots split over ``exr_parts``
    exr tasks (1, 2, or EXR_PARTS to spread exr over every CTA); otherwise
    ex1 sums the whole K and writes ``h1`` itself, and ``exr_parts`` must be
    None. Without the slot table stage (:func:`slot_table`) ex1 reads the
    routes alone."""
    if split_k:
        if exr_parts not in (1, 2, int(EXR_PARTS)):
            raise ValueError(f"exr parts: 1, 2 or {int(EXR_PARTS)}, got {exr_parts}")
    elif exr_parts is not None:
        raise ValueError(f"no exr without the K split, got {exr_parts} parts")
    names = stage_names(split_k, rows)
    at = dict(zip(names, placement(bases, names)))
    table = slot_table(split_k, rows)
    ex1_writes = ("p1",) if split_k else ("h1",)
    exr = (
        (
            Stage(
                "exr",
                int(EXR_LANE_TASKS) * exr_parts,
                at["exr"],
                reads=("route", "p1"),
                writes=("h1",),
            ),
        )
        if split_k
        else ()
    )
    return (
        (
            (Stage("slt", 1, at["slt"], reads=("route",), writes=("slt", "sltf")),)
            if table
            else ()
        )
        + (
            Stage("xq", xq_tasks(rows), at["xq"], reads=("cg",), writes=("xq", "xqf")),
            Stage(
                "ex1",
                int(EX1_TASKS),
                at["ex1"],
                reads=(("slt", "sltf") if table else ()) + ("xq", "xqf", "route"),
                writes=ex1_writes,
            ),
        )
        + exr
        + (
            Stage(
                "ex2",
                int(EX2_TASKS),
                at["ex2"],
                reads=("route", "h1"),
                writes=("rz",) if zs_partials(rows) else ("rr",),
            ),
        )
    )


@gluon.constexpr_function
def _pick_layout(NP, num_warps):
    """``[pick, pick]`` of the launch's ``NP`` (row, pick) ids: a lane per
    pick along axis 0 (the waves repeat it), every pick in each thread along
    axis 1."""
    return gl.BlockedLayout([1, NP], [64, 1], [num_warps, 1], [1, 0])


@gluon.jit
def slots(ids):
    """The slots of the launch's picks ``ids [NP]`` (from :func:`ex1_poll_routes`, a
    lane each, rows major). Returns ``(ids, owner, slot, count, table)``:
    the ids, whether each pick owns its expert, and its slot (a lane each),
    the number of slots, and each pick's row picks ``[NP, rows]`` (for row
    ``r``, the pick of ``r`` that chose the same expert, or -1). Only a
    wave's lanes talk.

    It issues no global load: it runs while the first slots' weights
    stream."""
    NP: gl.constexpr = ids.shape[0]
    L2: gl.constexpr = _pick_layout(NP, gl.num_warps())
    ids = gl.convert_layout(ids, gl.SliceLayout(0, L2))
    q = gl.arange(0, NP, gl.SliceLayout(0, L2))[None, :]
    p = gl.arange(0, NP, gl.SliceLayout(1, L2))[:, None]
    mine = gl.convert_layout(ids, gl.SliceLayout(1, L2))[:, None]
    # A pick owns its expert unless an earlier row picked it (a row's picks
    # are distinct).
    seen = (ids[None, :] == mine) & (q // TOP_K < p // TOP_K)
    # A pick a lane; the scan lowers on a plain layout, not on a slice.
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    owner = gl.convert_layout(1 - gl.max(seen.to(gl.int32), axis=1), lanes)
    slot = gl.cumsum(owner, axis=0) - owner
    # Each pick's row picks: for row r, the pick of r that chose the same
    # expert (or -1). A slot then reads its rows' picks in one reduction
    # (:func:`_row_picks`), not one a row.
    RP: gl.constexpr = NP // TOP_K
    same = ids[None, :] == mine
    k = gl.where(same, q % TOP_K, -1)
    table = gl.max(gl.reshape(k, [NP, RP, TOP_K]), axis=2)
    # The ids stay a lane each, not a copy in every thread: the expert steps
    # run at the register limit past one row, and the copies spill.
    return (
        gl.convert_layout(ids, lanes),
        owner,
        slot,
        gl.sum(owner, axis=0),
        table,
    )


@gluon.jit
def slot_table_stage(mb, STAGE: gl.constexpr):
    """The launch's slots (:func:`slots`), once: every row's picks, then
    each pick's word (id, slot, owner, slot count) and row picks as plain
    words in ``slt`` (row 0) under one flag (``sltf``). ex1 polls the flag
    with the pooled rows, then loads the words, instead of building the
    table on every CTA (:func:`union_of`). With the K split and past 8 rows
    only (:func:`slot_table`); otherwise :func:`ex1_route_slots` builds the
    same table on every ex1 CTA."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    RP: gl.constexpr = triton.next_power_of_2(R)
    NP: gl.constexpr = RP * TOP_K
    nw: gl.constexpr = gl.num_warps()
    if NP <= 64:
        # A pick a lane of every wave: the slots by wave ballots.
        pk = gl.arange(0, NP, gl.BlockedLayout([1], [64], [nw], [0]))
        (ids,) = mb.poll_many(
            ("route",), (mb.row_offset(gl.minimum(pk // TOP_K, R - 1)) + pk % TOP_K,)
        )
        mb.stamp(STAGE, trace.READY)
        ids, owner, slot, count, table = _ballot_slots(ids, RP)
    elif NP == 128:
        # Two picks a lane (2 l and 2 l + 1, one row) of every wave.
        pk = gl.arange(0, NP, gl.BlockedLayout([2], [64], [nw], [0]))
        (ids,) = mb.poll_many(
            ("route",), (mb.row_offset(gl.minimum(pk // TOP_K, R - 1)) + pk % TOP_K,)
        )
        mb.stamp(STAGE, trace.READY)
        ids, owner, slot, count, table = _ballot_slots2(ids, RP)
    else:
        pk = gl.arange(0, NP, gl.SliceLayout(1, _pick_layout(NP, nw)))
        (ids,) = mb.poll_many(
            ("route",), (mb.row_offset(gl.minimum(pk // TOP_K, R - 1)) + pk % TOP_K,)
        )
        mb.stamp(STAGE, trace.READY)
        ids, owner, slot, count, table = slots(ids)
    lanes: gl.constexpr = ids.type.layout
    p = gl.arange(0, NP, lanes)
    word = ids | (slot << 8) | (owner << 15) | (count << 16)
    mb.stamp(STAGE, trace.COMPUTED)
    mb.store_words("slt", p, word)
    tl: gl.constexpr = table.type.layout
    tp = gl.arange(0, NP, gl.SliceLayout(1, tl))[:, None]
    tr = gl.arange(0, RP, gl.SliceLayout(0, tl))[None, :]
    mb.store_words("slt", SLT_PICKS + tp * RP + tr, table)
    puts.raise_flag(mb, "sltf", 0)
    mb.stamp(STAGE, trace.END)


@gluon.constexpr_function
def _table_layout(RP, num_warps):
    """``[pick, row]`` of the polled table: a pick's row a thread."""
    return gl.BlockedLayout([1, RP], [64, 1], [num_warps, 1], [1, 0])


@gluon.jit
def union_of(polled):
    """:func:`slots`'s result from the polled slot table (``ex1_poll_routes``)."""
    words, table = polled
    ids = words & 0xFF
    slot = (words >> 8) & 0x7F
    owner = (words >> 15) & 1
    count = gl.max(words >> 16, axis=0)
    return ids, owner, slot, count, table


@gluon.constexpr_function
def _slots_asm(outputs, inputs):
    """:func:`slots` of up to 64 picks (rows of 8) by wave ballots: lane
    ``p`` holds pick ``p``'s id (``NP = 8 len(table)`` picks; lanes past
    them repeat them). For each pick ``q`` (v_readlane), every lane compares
    its id: a hit gives the lane's row-``q // 8`` pick (``q % 8``) and, for a
    lane of a later row, marks its expert as seen in an earlier row. A pick
    owns its expert unless seen; its slot is the owner picks below it
    (v_mbcnt of the owners' ballot), the count all owner picks."""
    (owner,), (slot,), (count,), table = outputs[0:4]
    lane, row, seen, hit, t = (o[0] for o in outputs[4:9])
    (sq,) = outputs[9]
    ((ident,),) = inputs
    RP = len(table)
    NP = RP * 8
    a = [
        # Five independent VALUs precede the first input lane read.
        f"v_mbcnt_lo_u32_b32 {lane}, -1, 0",
        f"v_mbcnt_hi_u32_b32 {lane}, -1, {lane}",
        # Past NP lanes repeat the picks: lane l holds pick l % NP.
        f"v_and_b32 {lane}, {NP - 1}, {lane}",
        f"v_lshrrev_b32 {row}, 3, {lane}",
        f"v_mov_b32 {seen}, 0",
    ]
    # A VALU reads an SGPR that a VALU (v_readlane) wrote only 2 wait states
    # later: pick q + 1's id is read right after pick q's compare, and its
    # two v_cndmask (or more) pass before the next compare.
    a += [f"v_readlane_b32 {sq}, {ident}, 0"]
    a += [f"v_mov_b32 {x}, -1" for x in table]
    for r in range(RP):
        a += [f"v_mov_b32 {hit}, 0"]
        for k in range(8):
            q = r * 8 + k
            a += [f"v_cmp_eq_u32_e32 vcc, {sq}, {ident}"]
            if q + 1 < NP:
                a += [f"v_readlane_b32 {sq}, {ident}, {q + 1}"]
            a += [
                f"v_cndmask_b32_e64 {table[r]}, {table[r]}, {k}, vcc",
                f"v_cndmask_b32_e64 {hit}, {hit}, 1, vcc",
            ]
        # A lane of a later row saw row r's experts.
        a += [
            f"v_cmp_lt_u32_e32 vcc, {r}, {row}",
            f"v_or_b32 {t}, {seen}, {hit}",
            f"v_cndmask_b32_e32 {seen}, {seen}, {t}, vcc",
        ]
    a += [
        f"v_sub_u32 {owner}, 1, {seen}",
        # The owner picks' ballot, of the first NP lanes (the rest repeat).
        f"v_cmp_ne_u32_e32 vcc, 0, {owner}",
    ]
    if NP == 64:
        a += [
            # CDNA4 ISA Table 11: VALU VCC -> mbcnt constant; s_bcnt fills state 2.
            "s_nop 0",
            f"s_bcnt1_i32_b64 {count}, vcc",
            f"v_mbcnt_lo_u32_b32 {slot}, vcc_lo, 0",
            f"v_mbcnt_hi_u32_b32 {slot}, vcc_hi, {slot}",
        ]
    else:
        # A slot counts the owners below its pick: the ballot's bits below
        # l % NP (a mask of the first NP <= 32 lanes).
        a += [
            # VALU -> SALU is interlocked; later VALUs read SALU-written VCC.
            f"s_and_b32 vcc_lo, vcc_lo, {(1 << NP) - 1:#x}",
            f"s_bcnt1_i32_b32 {count}, vcc_lo",
            f"v_bfm_b32 {t}, {lane}, 0",
            f"v_and_b32 {t}, vcc_lo, {t}",
            f"v_bcnt_u32_b32 {slot}, {t}, 0",
        ]
    return "\n".join(a)


@gluon.constexpr_function
def _slots2_rows_asm(outputs, inputs):
    """The table entries of one wave's two rows for 128 picks (16 rows of 8),
    two picks a lane: lane ``l`` holds picks ``2 l`` and ``2 l + 1`` (both of
    row ``l // 4``). Element ``(e, j)`` of a lane is pick ``2 l + e``'s entry
    for row ``2 w + j`` (``w`` the wave): that row's pick (``q % 8``) of the
    same expert, or -1. Each of the rows' 16 picks ``q`` (v_readlane of its
    lane's pick) is compared with both of every lane's picks, in a loop of 4
    passes (row picks ``2 kk`` and ``2 kk + 1`` in pass ``kk``). A row's
    picks are distinct, so at most one pick hits an entry."""
    tab, tmp = outputs[0], outputs[1]
    (sb,), (sl,), (sc,) = outputs[2:5]
    sq = [o[0] for o in outputs[5:9]]
    ident, rows = inputs
    picks = (ident[0], ident[2])  # elements (0, 0) and (1, 0)
    kv = (tmp[0], tmp[1])
    a = [
        # rows[0] holds 2 w in every lane: the wave's first row pick 2 w * 8
        # sits in lane 8 w. CDNA4 ISA Table 11: a VALU write of a VGPR needs one
        # wait state before a lane read of it, and the compiler's write of
        # rows[0] may be the instruction just before this block.
        "s_nop 0",
        f"v_readfirstlane_b32 {sb}, {rows[0]}",
        # VALU -> SALU is interlocked.
        f"s_lshl_b32 {sb}, {sb}, 2",
    ]
    a += [f"v_mov_b32 {x}, -1" for x in tab]
    a += [
        f"v_mov_b32 {kv[0]}, 0",
        f"v_mov_b32 {kv[1]}, 1",
        f"s_mov_b32 {sc}, 0",
        "slots2_${:uid}:",
    ]
    # The pass's 4 row picks (rows 2 w + j, picks 2 kk and 2 kk + 1: lane
    # 8 w + 4 j + kk) are read first, each into its own SGPR: a v_readlane's
    # SGPR may feed a VALU only 2 wait states later, and here every compare
    # comes at least 3 VALU after the read of its pick. The lane selects are
    # SALU-written, which needs no wait.
    a += [f"s_add_u32 {sl}, {sb}, {sc}"]
    for j in range(2):
        if j:
            a += [f"s_add_u32 {sl}, {sl}, 4"]
        for par in range(2):
            a += [f"v_readlane_b32 {sq[2 * j + par]}, {picks[par]}, {sl}"]
    for j in range(2):
        for par in range(2):
            for e in range(2):
                a += [
                    f"v_cmp_eq_u32_e32 vcc, {sq[2 * j + par]}, {picks[e]}",
                    f"v_cndmask_b32_e32 {tab[2 * e + j]}, {tab[2 * e + j]}, {kv[par]}",
                ]
    a += [
        f"v_add_u32 {kv[0]}, 2, {kv[0]}",
        f"v_add_u32 {kv[1]}, 2, {kv[1]}",
        f"s_add_u32 {sc}, {sc}, 1",
        f"s_cmp_lt_u32 {sc}, 4",
        "s_cbranch_scc1 slots2_${:uid}",
    ]
    return "\n".join(a)


@gluon.constexpr_function
def _slots2_rows_constraints():
    """:func:`_slots2_rows_asm`'s constraints, one entry an element: the
    entries and a scratch of 4 a thread, 7 SGPRs, then the picks and rows."""
    return ",".join(["=&v"] * 8 + ["=&s"] * 7 + ["v"] * 8 + ["~{vcc}", "~{scc}"])


@gluon.jit
def _ballot_slots2(ids, RP: gl.constexpr):
    """:func:`slots` of ``ids`` two a lane (128 picks, 16 rows), the rows
    split over the waves: each wave builds its two rows' table entries
    (:func:`_slots2_rows_asm`), a pick's ``seen`` (an earlier row picked its
    expert) is a reduction of the entries across the waves, and the whole
    table goes to every wave in LDS. Every wave then holds the same owner,
    slot and count from wave ballots and the table. Built in every
    wave, the 16 rows would take ~900 VALU instructions a wave.
    Returns the same ``(ids, owner, slot, count, table)``."""
    NP: gl.constexpr = ids.shape[0]
    nw: gl.constexpr = gl.num_warps()
    gl.static_assert(RP == 2 * nw, "two rows a wave")
    # asm: by hand, the compares and ballots take fewer instructions than
    # with the _wave.ll intrinsics.
    # [pick, row]: two picks a lane, two rows a wave.
    la: gl.constexpr = gl.BlockedLayout([2, 2], [64, 1], [1, nw], [1, 0])
    mine = gl.convert_layout(ids, gl.SliceLayout(1, la))[:, None]
    r = gl.arange(0, RP, gl.SliceLayout(0, la))[None, :]
    mine, r = gl.broadcast(mine, r)
    out = gl.inline_asm(
        _slots2_rows_asm,
        _slots2_rows_constraints(),
        [mine, r],
        [mine.type, mine.type] + [gl.int32] * 7,
        is_pure=True,
    )
    entries = out[0]
    p = gl.arange(0, NP, gl.SliceLayout(1, la))[:, None]
    seen = gl.max(gl.where((entries >= 0) & (r < p // TOP_K), 1, 0), axis=1)
    owner = gl.convert_layout(1 - seen, ids.type.layout)
    # Separate the two register elements so each ballot counts one pick per lane.
    pair: gl.constexpr = gl.BlockedLayout([1, 2], [64, 1], [nw, 1], [0, 1])
    owners = gl.reshape(owner, [64, 2])
    owners = gl.convert_layout(owners, pair)
    even, odd = gl.split(owners)
    even_mask = wave_ballot_i64(even)
    odd_mask = wave_ballot_i64(odd)
    below = wave_mbcnt(even_mask) + wave_mbcnt(odd_mask)
    count = wave_popcount_i64(even_mask) + wave_popcount_i64(odd_mask)
    slot = gl.reshape(gl.join(below, below + even), [NP])
    slot = gl.convert_layout(slot, ids.type.layout)
    # Every lane has the same count; select one instead of reducing the wave.
    count = gl.sum(gl.gather(count, gl.full([1], 0, gl.int32, count.type.layout), 0), 0)
    tt: gl.constexpr = gl.BlockedLayout([2, RP], [64, 1], [nw, 1], [1, 0])
    table = gl.convert_layout(entries, tt)
    return ids, owner, slot, count, table


@gluon.constexpr_function
def _table_lanes_layout(RP, num_warps):
    """``[pick, row]`` with a pick's row picks in its lane's registers."""
    return gl.BlockedLayout([1, RP], [64, 1], [num_warps, 1], [1, 0])


@gluon.jit
def _ballot_slots(ids, RP: gl.constexpr):
    """:func:`slots` by :func:`_slots_asm`: ``ids`` a lane each (up to 64
    picks). Returns the same ``(ids, owner, slot, count, table)``."""
    NP: gl.constexpr = ids.shape[0]
    nw: gl.constexpr = gl.num_warps()
    tt: gl.constexpr = gl.distributed_type(
        gl.int32, [NP, RP], _table_lanes_layout(RP, nw)
    )
    # asm: by hand, the compares and ballots take fewer instructions than
    # with the _wave.ll intrinsics.
    out = gl.inline_asm(
        _slots_asm,
        (
            "=&v",
            "=&v",
            "=&s",
            "=&v",
            "=&v",
            "=&v",
            "=&v",
            "=&v",
            "=&v",
            "=&s",
            "v,~{vcc},~{scc}",
        ),
        [ids],
        [
            ids.type,
            ids.type,
            gl.int32,
            tt,
            ids.type,
            ids.type,
            ids.type,
            ids.type,
            ids.type,
            gl.int32,
        ],
        is_pure=True,
    )
    return ids, out[0], out[1], out[2], out[3]


@gluon.constexpr_function
def _lone_deal_rows(plan):
    """Whether a launch of ``plan`` deals ex2 slots by :func:`_lane_slot`:
    5 to 8 rows without the K split. Up to 4 rows there are at most 32
    slots, and past 8 rows the lanes read their slots from the CTA's
    table. With the K split (a plan with exr) ex1 runs no lone items, and
    the lane's first weights go out for the route's slot ``lane`` before
    the table is read (:func:`ex1_poll_routes`), the slot ``lane + 8 k``
    deals first."""
    return 4 < plan.plan.rows <= 8 and not plan.plan.has_stage("exr")


@gluon.jit
def _lane_slot(lane, k, count, XQ_GIVES: gl.constexpr):
    """Ex2 lane ``lane``'s ``k``-th slot (``k`` an integer or a tensor), or a
    value of ``count`` or more past the lane's last slot, as ``lane + 8 k``
    is. From LONE_MIN to LONE_MAX slots (``count``) each of the ``a = (count -
    31) // 2`` lanes that run the lone ex1 items (lanes ``0 .. a - 1``)
    first takes its own two lone slots, ``32 + 2 lane`` and ``33 + 2 lane``;
    slots 0 .. 31 go round robin over the other ``b = 8 - a`` lanes, up to 8
    a lane, and the rest (``b < 4``) round robin over the lone lanes after
    their lone slots. Otherwise slot ``lane + 8 k``. A permutation of the
    slots over the lanes, at most 8 a lane (EX2_GATHER).

    With ``XQ_GIVES`` (at :func:`_xq_slot_rows`), from LONE_MIN to 38 slots (``b``
    5 to 7), lane XQ_LANE gives its last slot, its ``k = 32 // b - 1``, to
    lane ``a + 32 % b`` as that lane's slot ``k + 1``: the round robin's
    first lane of ``32 // b`` slots, not ``32 // b + 1``. Ex2 task ``t``
    computes column block ``t % NB2`` on every lane, so the slot's results
    are the same words at the same places. Only slots ``k >= 3`` move:
    callers of a ``k`` below 3 pass False."""
    k = gl.to_tensor(k)
    on = (count >= LONE_MIN) & (count <= LONE_MAX)
    a = gl.where(on, (count - 31) // 2, 0)  # no lone lanes otherwise
    b = LANES - a
    lone = lane < a
    # Past a lone lane's two lone slots (at most count: 2 a <= count - 31),
    # every lane's slot k is start + k step below cap: slots 8 b .. 31 on
    # the lone lanes, 0 .. 31 on the others (lane + 8 k otherwise).
    start = gl.where(lone, 8 * b - 2 * a + lane, lane - a)
    step = gl.where(lone, a, b)
    cap = gl.where(lone, 32, gl.where(on, gl.minimum(8 * b, 32), 1 << 30))
    s = start + k * step
    past = count
    if XQ_GIVES:
        # Slots 0 .. 31 over b >= 5 lanes: lanes a .. a + r - 1 take 32 // b
        # + 1 of them (r = 32 % b), the others 32 // b. XQ_LANE (not lone,
        # a <= 3) takes XQ_LANE - a + b k, the last XQ_LANE + 24 - r (a + b
        # = 8): its cap drops to that slot. Lane a + r's slot k = 32 // b,
        # r + b k = 32, becomes that slot. As a cap and a value past the
        # last: two compares of s at every caller spilled more SGPRs at 8
        # rows.
        mv = on & (b >= 5)
        r = gl.where(b == 7, 4, 2)
        last = XQ_LANE + 24 - r
        cap = gl.where(mv & (lane == XQ_LANE), last, cap)
        past = gl.where(s == 32, gl.where(mv & (lane == a + r), last, count), count)
    return gl.where(lone & (k < 2), 32 + 2 * lane + k, gl.where(s < cap, s, past))


@gluon.jit
def _ex2_slot(lane, k, count, LONE_DEAL: gl.constexpr, XQ_GIVES: gl.constexpr):
    """Ex2 lane ``lane``'s ``k``-th slot: :func:`_lane_slot` with ``LONE_DEAL``
    (:func:`_lone_deal_rows`) and ``XQ_GIVES`` (:func:`_xq_slot_rows`), else ``lane +
    8 k``; past the lane's last slot a value of ``count`` or more
    (:func:`_slot_expert` gives -1 there)."""
    if LONE_DEAL:
        return _lane_slot(lane, k, count, XQ_GIVES)
    else:
        return lane + k * LANES


@gluon.constexpr_function
def _two_slot_rows(plan):
    """Whether ex2's lanes with at most two slots (:func:`_two_slots`) run
    those two alone (:func:`ex2_finish`): the :func:`_lone_deal_rows` launches of 8
    rows. 5 to 7 rows still run them as S slots."""
    return plan.plan.rows == 8 and not plan.plan.has_stage("exr")


@gluon.constexpr_function
def _xq_slot_rows(plan):
    """Whether ex2 lane XQ_LANE gives its last slot away (:func:`_lane_slot`'s
    ``XQ_GIVES``): the :func:`_two_slot_rows` launches of a sliding layer
    (``attention.is_sliding``)."""
    return _two_slot_rows(plan) and attention.is_sliding(plan)


@gluon.jit
def _two_slots(lane, count):
    """Whether ex2 lane ``lane`` has at most two slots, at
    :func:`_two_slot_rows`: a lane of lone slots (:func:`_lane_slot`) when
    ``count`` is LONE_MIN to 40, where slots 0 .. 31 fit on the other lanes
    (its third slot is ``count`` or more; past 40 it holds one of slots 16 ..
    31). The other lanes have three or more. Below LONE_MIN a lane's third
    slot, ``lane + 16``, can be past ``count`` too: those lanes run S
    slots."""
    return (count >= LONE_MIN) & (_lane_slot(lane, 2, count, False) >= count)


@gluon.jit
def _slot_expert(union, i):
    """The expert of slot ``i``, or -1 past the last slot."""
    ids, owner, slot, _, _ = union
    mine = gl.convert_layout(ids, owner.type.layout)
    return gl.max(gl.where((owner > 0) & (slot == i), mine, -1), axis=0)


@gluon.jit
def _row_picks(union, expert, R: gl.constexpr):
    """The pick of each row that chose ``expert``, or -1: a tuple of ``R``
    scalars. One reduction across the waves gives every thread the whole
    row of the table (:func:`slots`) of the expert's owner pick; the scalars
    then come from the thread's own registers."""
    ids, owner, _, _, table = union
    tl: gl.constexpr = table.type.layout
    mine = gl.convert_layout(ids, gl.SliceLayout(1, tl))
    own = gl.convert_layout(owner, gl.SliceLayout(1, tl))
    hit = ((own > 0) & (mine == expert))[:, None]
    row = gl.max(gl.where(hit, table, -1), axis=0)  # [RP], in every thread
    r = gl.arange(0, table.shape[1], row.type.layout)
    picks = ()
    for i in gl.static_range(R):
        picks += (gl.max(gl.where(r == i, row, -1), axis=0),)
    return picks


@gluon.jit
def _load_b(
    w,
    ws,
    expert,
    stride_we,
    stride_se,
    stride_slin,
    stride_snb,
    n0,
    kt0,
    KT: gl.constexpr,
    N_PHYS: gl.constexpr,
    active=True,
):
    """Issue the B tiles of K tiles ``kt0 ..`` (128 values each) of columns
    ``n0 .. n0 + 127``: ``KT`` (weights, scales) pairs. Nothing loads when
    ``active`` is false or ``expert`` is -1."""
    layouts: gl.constexpr = _direct_mxfp4_mfma_layouts(
        M_DUP, BLOCK_N, 4, gl.num_warps()
    )
    dot_b: gl.constexpr = layouts[2]
    b_scale: gl.constexpr = layouts[4]
    bk = gl.arange(0, 64, gl.SliceLayout(1, dot_b))[:, None]
    bn = n0 + gl.arange(0, BLOCK_N, gl.SliceLayout(0, dot_b))[None, :]
    sn = n0 + gl.arange(0, BLOCK_N, gl.SliceLayout(1, b_scale))[:, None]
    sk = gl.arange(0, 4, gl.SliceLayout(0, b_scale))[None, :]
    on = active & (expert >= 0)
    expert = gl.maximum(expert, 0)
    w_off = expert.to(gl.int64) * stride_we
    s_off = expert.to(gl.int64) * stride_se
    tiles = ()
    for i in gl.static_range(KT):
        kt = kt0 + i
        b = gl.amd.cdna4.buffer_load(
            w,
            _gluon_dot_preshuffled_w_offset(w_off, kt * 64 + bk, bn, N_PHYS).to(
                gl.int32
            ),
            # (bk >= 0) is always true: it broadcasts the scalar ``on`` to
            # the tile's shape (the masks below use the same idiom).
            mask=(bk >= 0) & on,
            # sc0 nt on gfx950: a slot's weights stream once a launch, so
            # they must not evict what the launch reuses from L2 and the
            # memory-side cache (its code, the KV, the warmed next-layer
            # QKVG). The scales stay default: small, and read again.
            cache=".cg",
        )
        s = gl.amd.cdna4.buffer_load(
            ws,
            _cdna4_swizzled_mxfp4_scale_offset(
                s_off, sn, kt * 4 + sk, stride_slin, stride_snb
            ).to(gl.int32),
            mask=(sk >= 0) & on,
        )
        tiles += ((b, s),)
    return tiles


@gluon.jit
def _item_columns(n, ea, eb, c):
    """Expert and w13 column of column ``n`` of a two-item tile: columns
    ``0 .. 63`` are item ``c`` (w13 columns ``64 c ..``) of expert ``ea``,
    columns ``64 ..`` item ``c`` of expert ``eb``."""
    return gl.where(n < ITEM_N, ea, eb), c * ITEM_N + n % ITEM_N


@gluon.jit
def _load_b2(
    w,
    ws,
    ea,
    eb,
    c,
    stride_we,
    stride_se,
    stride_slin,
    stride_snb,
    kt0,
    KT: gl.constexpr,
    active=True,
):
    """:func:`_load_b` of a tile of two items (:func:`_item_columns`) of w13:
    ``KT`` (weights, scales) pairs from K tile ``kt0``. A half whose expert
    is -1 loads nothing, and nothing loads when ``active`` is false."""
    layouts: gl.constexpr = _direct_mxfp4_mfma_layouts(
        M_DUP, BLOCK_N, 4, gl.num_warps()
    )
    dot_b: gl.constexpr = layouts[2]
    b_scale: gl.constexpr = layouts[4]
    bk = gl.arange(0, 64, gl.SliceLayout(1, dot_b))[:, None]
    e, bn = _item_columns(
        gl.arange(0, BLOCK_N, gl.SliceLayout(0, dot_b))[None, :], ea, eb, c
    )
    es, sn = _item_columns(
        gl.arange(0, BLOCK_N, gl.SliceLayout(1, b_scale))[:, None], ea, eb, c
    )
    sk = gl.arange(0, 4, gl.SliceLayout(0, b_scale))[None, :]
    on = active & (e >= 0)
    s_on = active & (es >= 0)
    w_off = gl.maximum(e, 0).to(gl.int64) * stride_we
    s_off = gl.maximum(es, 0).to(gl.int64) * stride_se
    tiles = ()
    for i in gl.static_range(KT):
        kt = kt0 + i
        b = gl.amd.cdna4.buffer_load(
            w,
            _gluon_dot_preshuffled_w_offset(w_off, kt * 64 + bk, bn, W13_N).to(
                gl.int32
            ),
            mask=(bk >= 0) & on,
            cache=".cg",  # as _load_b
        )
        s = gl.amd.cdna4.buffer_load(
            ws,
            _cdna4_swizzled_mxfp4_scale_offset(
                s_off, sn, kt * 4 + sk, stride_slin, stride_snb
            ).to(gl.int32),
            mask=(sk >= 0) & s_on,
        )
        tiles += ((b, s),)
    return tiles


@gluon.jit
def _load_scales2(
    ws, ea, eb, c, stride_se, stride_slin, stride_snb, kt0, KT: gl.constexpr
):
    """:func:`_load_b2`'s scale loads alone (:func:`_load_scales` of a tile
    of two items)."""
    layouts: gl.constexpr = _direct_mxfp4_mfma_layouts(
        M_DUP, BLOCK_N, 4, gl.num_warps()
    )
    b_scale: gl.constexpr = layouts[4]
    es, sn = _item_columns(
        gl.arange(0, BLOCK_N, gl.SliceLayout(1, b_scale))[:, None], ea, eb, c
    )
    sk = gl.arange(0, 4, gl.SliceLayout(0, b_scale))[None, :]
    s_off = gl.maximum(es, 0).to(gl.int64) * stride_se
    scales = ()
    for i in gl.static_range(KT):
        scales += (
            gl.amd.cdna4.buffer_load(
                ws,
                _cdna4_swizzled_mxfp4_scale_offset(
                    s_off, sn, (kt0 + i) * 4 + sk, stride_slin, stride_snb
                ).to(gl.int32),
                mask=(sk >= 0) & (es >= 0),
            ),
        )
    return scales


@gluon.jit
def _load_b2_k2(
    w,
    ws,
    e,
    c,
    stride_we,
    stride_se,
    stride_slin,
    stride_snb,
    kta,
    ktb,
    KT: gl.constexpr,
):
    """A lone item's two K ranges in one tile: columns ``0 .. 63`` item
    ``c`` of expert ``e`` from K tile ``kta``, columns ``64 ..`` the same
    item from K tile ``ktb``, ``KT`` (weights, scales) pairs. Each half is
    that K range's half of :func:`_load_b2`'s tile (only the K start
    differs), so its products are the same bit for bit. Nothing loads when
    ``e`` is -1."""
    layouts: gl.constexpr = _direct_mxfp4_mfma_layouts(
        M_DUP, BLOCK_N, 4, gl.num_warps()
    )
    dot_b: gl.constexpr = layouts[2]
    b_scale: gl.constexpr = layouts[4]
    bk = gl.arange(0, 64, gl.SliceLayout(1, dot_b))[:, None]
    n = gl.arange(0, BLOCK_N, gl.SliceLayout(0, dot_b))[None, :]
    bn = c * ITEM_N + n % ITEM_N
    kb = gl.where(n < ITEM_N, kta, ktb)
    ns = gl.arange(0, BLOCK_N, gl.SliceLayout(1, b_scale))[:, None]
    sn = c * ITEM_N + ns % ITEM_N
    ks = gl.where(ns < ITEM_N, kta, ktb)
    sk = gl.arange(0, 4, gl.SliceLayout(0, b_scale))[None, :]
    on = e >= 0
    w_off = gl.maximum(e, 0).to(gl.int64) * stride_we
    s_off = gl.maximum(e, 0).to(gl.int64) * stride_se
    tiles = ()
    for i in gl.static_range(KT):
        b = gl.amd.cdna4.buffer_load(
            w,
            _gluon_dot_preshuffled_w_offset(w_off, (kb + i) * 64 + bk, bn, W13_N).to(
                gl.int32
            ),
            mask=(bk >= 0) & on,
            cache=".cg",  # as _load_b
        )
        s = gl.amd.cdna4.buffer_load(
            ws,
            _cdna4_swizzled_mxfp4_scale_offset(
                s_off, sn, (ks + i) * 4 + sk, stride_slin, stride_snb
            ).to(gl.int32),
            mask=(sk >= 0) & on,
        )
        tiles += ((b, s),)
    return tiles


@gluon.jit
def _mma_rows(packed_smem, scale_smem, tiles):
    """The MXFP4 product of the LDS A rows and the B ``tiles``: FP32 ``[16,
    128]``, one row per A row."""
    layouts: gl.constexpr = _direct_mxfp4_mfma_layouts(
        M_DUP, BLOCK_N, 4, gl.num_warps()
    )
    mfma: gl.constexpr = layouts[0]
    acc = gl.zeros([M_DUP, BLOCK_N], gl.float32, mfma)
    for i in gl.static_range(len(tiles)):
        a = packed_smem.slice(i * 64, 64, 1).load(layouts[1])
        a_s = scale_smem.slice(i * 4, 4, 1).load(layouts[3])
        acc = _direct_mxfp4_mfma(acc, a, tiles[i][0], a_s, tiles[i][1])
    return acc


@gluon.constexpr_function
def _cg_layout(num_warps):
    """``[rows, K quarter, pair]`` of polled pooled rows."""
    return gl.BlockedLayout([1, 1, 1], [1, 1, 64], [1, 1, num_warps], [2, 1, 0])


@gluon.jit
def _xq_quantize(got, ks, gain_lo, gain_hi):
    """K quarter ``ks`` of the polled pooled rows ``got`` (``[G, KSPLIT,
    K_SLICE / 2]`` BF16 pairs, :func:`_cg_layout`) with each row's
    pre-expert RMS norm, quantized to MXFP4 as the regular path does (BF16
    input, groups of 32 along K). Returns the words: E2M1 ``[G, K_SLICE /
    8]`` and E8M0 scales ``[G, K_SLICE / 128]``.

    Only the G rows quantize: groups are per row, so the bytes are the ones
    of a 16-row MFMA tile would quantize mostly padding rows."""
    G: gl.constexpr = got.shape[0]
    nw: gl.constexpr = gl.num_warps()
    cl: gl.constexpr = _cg_layout(nw)
    q = gl.arange(0, KSPLIT, gl.SliceLayout(0, gl.SliceLayout(2, cl)))[None, :, None]
    lo = mx.bf16_half(got, 0)
    hi = mx.bf16_half(got, 1)
    inv = gl.rsqrt(
        gl.sum(gl.sum(lo * lo + hi * hi, axis=1), axis=1) / POOLED + PRE_EPS
    )[:, None]
    mine = q == ks
    lo = gl.sum(gl.where(mine, lo, 0.0), axis=1) * inv * gain_lo[None, :]
    hi = gl.sum(gl.where(mine, hi, 0.0), axis=1) * inv * gain_hi[None, :]
    x = gl.reshape(gl.join(lo, hi), [G, K_SLICE]).to(gl.bfloat16)
    dl: gl.constexpr = scaled_downcast_layout(G, K_SLICE, nw)
    packed, scales = _mxfp4_quantize_tile_in_layout(gl.convert_layout(x, dl))
    # A word takes 4 consecutive bytes in a thread; the scales come one a
    # thread.
    sl: gl.constexpr = gl.BlockedLayout([1, 4], [8, 8], [nw, 1], [1, 0])
    return _words(packed), _words(gl.convert_layout(scales, sl))


@gluon.constexpr_function
def _words_layout(cols, num_warps):
    """``[row, word]`` of an xq quarter's words (a word a thread)."""
    lanes = min(64, cols)
    return gl.BlockedLayout([1, 1], [64 // lanes, lanes], [num_warps, 1], [1, 0])


@gluon.constexpr_function
def _scale_words_layout(cols, num_warps, rows_major):
    """``[row, word]`` of ex1's A scale words (:func:`ex1_xq`): as
    :func:`_words_layout` for row-major LDS (``rows_major``), else rows
    fastest (16 rows x 4 words a wave), so the word-major store's lane
    offsets are contiguous."""
    if rows_major:
        lanes = min(64, cols)
        return gl.BlockedLayout([1, 1], [64 // lanes, lanes], [num_warps, 1], [1, 0])
    return gl.BlockedLayout([1, 1], [16, 4], [1, num_warps], [0, 1])


@gluon.jit
def xq_stage(mb, task, pre_gain, STAGE: gl.constexpr):
    """xq task ``task``: K quarter ``task % KSPLIT`` of the rows of group
    ``task // KSPLIT`` (``G = xq_rows(R)`` rows), normed and quantized
    by :func:`_xq_quantize`, published as plain words in each row's copy of
    xq under one flag (xqf)."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    G: gl.constexpr = xq_rows(R)
    ks = task % KSPLIT
    grp = task // KSPLIT
    nw: gl.constexpr = gl.num_warps()
    cl: gl.constexpr = _cg_layout(nw)
    gr = gl.arange(0, G, gl.SliceLayout(1, gl.SliceLayout(2, cl)))[:, None, None]
    q = gl.arange(0, KSPLIT, gl.SliceLayout(0, gl.SliceLayout(2, cl)))[None, :, None]
    j = gl.arange(0, K_SLICE // 2, gl.SliceLayout(0, gl.SliceLayout(1, cl)))
    c = ks * K_SLICE + 2 * j
    gain_lo = gl.load(pre_gain + c)
    gain_hi = gl.load(pre_gain + c + 1)
    pair = q * (K_SLICE // 2) + j[None, None, :]
    (got,) = mb.poll_many(("cg",), (mb.row_offset(grp * G + gr) + pair,))
    mb.stamp(STAGE, trace.READY)
    words, scales = _xq_quantize(got, ks, gain_lo, gain_hi)
    mb.stamp(STAGE, trace.COMPUTED)
    wl: gl.constexpr = words.type.layout
    pr = grp * G + gl.arange(0, G, gl.SliceLayout(1, wl))[:, None]
    pw = gl.arange(0, K_SLICE // 8, gl.SliceLayout(0, wl))[None, :]
    mb.store_words(
        "xq",
        2 * mb.row_offset(pr) + ks * XQ_QUARTER_WORDS + pw,
        words,
        mask=(pr < R) & (pw >= 0),
    )
    sl: gl.constexpr = scales.type.layout
    sr = grp * G + gl.arange(0, G, gl.SliceLayout(1, sl))[:, None]
    sw = gl.arange(0, K_SLICE // 128, gl.SliceLayout(0, sl))[None, :]
    mb.store_words(
        "xq",
        2 * mb.row_offset(sr) + ks * XQ_QUARTER_WORDS + K_SLICE // 8 + sw,
        scales,
        mask=(sr < R) & (sw >= 0),
    )
    puts.raise_flag(mb, "xqf", ks * XQ_GROUPS + grp)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def ex1_poll_routes(mb, task, task2, active, STAGE: gl.constexpr):
    """The routes of ex1 task ``task`` (the pooled rows' quantized words come
    from xq, :func:`ex1_xq`) with the slot table stage (:func:`slot_table`):
    the slot table's flag with the experts of the
    first slots of ex1 task ``task`` and ex2 task ``task2``, then the table's
    words. Returns ``(ids, e1, e2)``; the weights can stream from here."""
    if active:
        mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    RP: gl.constexpr = triton.next_power_of_2(R)
    nw: gl.constexpr = gl.num_warps()
    NP: gl.constexpr = RP * TOP_K
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [nw], [0])
    pk = gl.arange(0, NP, lanes)
    # At 16 rows, use all eight waves to load the 128 by 16 table once.
    # Each thread reads four adjacent words. lane_slots gathers from LDS.
    tl: gl.constexpr = (
        gl.BlockedLayout([1, 4], [16, 4], [nw, 1], [1, 0])
        if R == 16 and not schedule.has_stage(mb.plan, "exr")
        else _table_layout(RP, nw)
    )
    tp = gl.arange(0, NP, gl.SliceLayout(1, tl))[:, None]
    tr = gl.arange(0, RP, gl.SliceLayout(0, tl))[None, :]
    i = gl.arange(0, 2, lanes)
    first = gl.where(
        i == 0,
        task // EX1_LANE_TASKS,
        task2 // NB2,
    )
    # One tagged poll for the routes and the table's flag: two polls in a
    # row would add a round trip on ex1's critical path.
    firsts, _ = mb.poll_many(("route", "sltf"), (first, i * 0))
    # The table's flag is in: its words load after the poll returned.
    gl.barrier()
    ids = (mb.load_words("slt", pk), mb.load_words("slt", SLT_PICKS + tp * RP + tr))
    e1 = gl.max(gl.where(i == 0, firsts, -1), axis=0)
    e2 = gl.max(gl.where(i == 1, firsts, -1), axis=0)
    return ids, e1, e2


@gluon.jit
def ex1_route_slots(mb, task2, active, STAGE: gl.constexpr):
    """Without the slot table stage (:func:`slot_table`: up to 8 rows
    without the K split): every row's picks in one poll of ``route``, a pick
    a lane, and their slots by :func:`_ballot_slots` (:func:`_ballot_slots_bits`
    at 8 rows), as :func:`slot_table_stage` polls and builds them, so the
    integers are the ones :func:`union_of` would read, in the same layouts. Returns
    ``(union, e2)``: the slots and the expert of ex2 task ``task2``'s first
    slot (slot ``l < LANES`` is row 0's pick ``l``). The first weights can
    stream from here.

    Only wave 0 polls; the other waves take its picks from LDS after one
    barrier. Every CTA polls here while the attention tail, routing and
    pooling still run: with all 8 waves of all CTAs on the 64 route pairs,
    each retry loaded them 8 times a CTA (the ``sc1`` flood the mailbox
    rules warn of)."""
    if active:
        mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    RP: gl.constexpr = triton.next_power_of_2(R)
    NP: gl.constexpr = RP * TOP_K
    NW: gl.constexpr = gl.num_warps()
    gl.static_assert(NP <= 64, "a pick a lane: up to 8 rows")
    # [wave, pick]: each wave holds every pick, a pick a lane, and stores
    # its own row of the LDS buffer, so the waves that skip the poll (their
    # payloads undefined) never write wave 0's row.
    wl: gl.constexpr = gl.BlockedLayout([1, 1], [1, 64], [NW, 1], [1, 0])
    pw = (
        gl.arange(0, NP, gl.SliceLayout(0, wl))[None, :]
        + gl.arange(0, NW, gl.SliceLayout(1, wl))[:, None] * 0
    )
    lanes = gl.arange(0, 64 * NW, mailbox.lane_layout(NW))
    (got,) = mb.poll_many_waves(
        ("route",),
        (mb.row_offset(gl.minimum(pw // TOP_K, R - 1)) + pw % TOP_K,),
        (lanes < 64).to(gl.int32),
    )
    flat: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    picks = gl.allocate_shared_memory(gl.int32, [NW, NP], flat)
    picks.store(got)
    gl.barrier()
    pl: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    pk = gl.arange(0, NP, pl)
    # The same row-major words, as rows: index(0) is wave 0's row.
    rows: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    ids = picks.reinterpret(gl.int32, [NW, NP], rows).index(0).load(pl)
    union = _ballot_slots_bits(ids) if R == 8 else _ballot_slots(ids, RP)
    if _lone_deal_rows(mb.plan):
        # The lane's first slot (not row 0's pick ``lane`` on a lone slot lane).
        first = _lane_slot(task2 // NB2, 0, union[3], False)
        e2 = (_slot_expert_ballot if R == 8 else _slot_expert)(union, first)
    else:
        e2 = gl.max(gl.where(pk == task2 // NB2, ids, -1), axis=0)
    return union, e2


@gluon.jit
def ex1_xq(mb, task, active, STAGE: gl.constexpr):
    """ex1 task ``task``'s A operand from xq: poll its flags (one a row group
    and K quarter), then load the words of every row into LDS, one MFMA row
    each (rows past the launch's rows repeat its last row, rows past ``RP``
    are zero). With the K split (a plan with exr) the task's K quarter,
    otherwise the whole K (the quarters side by side). Returns the LDS
    (values, scales). The scales are ``[row, byte]``, or with the whole K
    up to 8 rows (:func:`_ex1_items`) word major, ``[word, row, 4 bytes]``
    (:func:`_mma_rows_words`): a row's offset is then 4 bytes a row, not the
    128 of a whole-K row. The lane values of the 128-byte rows are the
    kernel preamble's, so its LLVM CSE keeps them live through attention:
    at 8 rows of a full layer that took the VGPRs past 256 (5 spilled)."""
    R: gl.constexpr = schedule.rows(mb.plan)
    RP: gl.constexpr = triton.next_power_of_2(R)
    NG: gl.constexpr = RP // xq_rows(R)
    SPLIT: gl.constexpr = schedule.has_stage(mb.plan, "exr")
    Q: gl.constexpr = 1 if SPLIT else KSPLIT  # K quarters loaded
    nw: gl.constexpr = gl.num_warps()
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [nw], [0])
    if SPLIT:
        ks = task % KSPLIT
        f = gl.arange(0, XQ_GROUPS, lanes)
        mb.poll_flags("xqf", ks * XQ_GROUPS + gl.minimum(f, NG - 1))
    else:
        f = gl.arange(0, KSPLIT * XQ_GROUPS, lanes)
        mb.poll_flags(
            "xqf", (f // XQ_GROUPS) * XQ_GROUPS + gl.minimum(f % XQ_GROUPS, NG - 1)
        )
    gl.barrier()
    if active:
        mb.stamp(STAGE, trace.READY)
    plain: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    QW: gl.constexpr = K_SLICE // 8  # a quarter's value words
    QS: gl.constexpr = K_SLICE // 128  # a quarter's scale words
    PW: gl.constexpr = Q * QW
    SW: gl.constexpr = Q * QS
    pl: gl.constexpr = _words_layout(PW, nw)
    sl: gl.constexpr = _scale_words_layout(SW, nw, SPLIT or R > 8)
    pr = gl.arange(0, M_DUP, gl.SliceLayout(1, pl))[:, None]
    pw = gl.arange(0, PW, gl.SliceLayout(0, pl))[None, :]
    sr = gl.arange(0, M_DUP, gl.SliceLayout(1, sl))[:, None]
    sw = gl.arange(0, SW, gl.SliceLayout(0, sl))[None, :]
    if SPLIT:
        base = ks * XQ_QUARTER_WORDS
        words = mb.load_words("xq", 2 * mb.row_offset(pr) + base + pw)
        scales = mb.load_words("xq", 2 * mb.row_offset(sr) + base + PW + sw)
    else:
        # Quarter q's words start at q XQ_QUARTER_WORDS, its scales past its
        # QW value words.
        words = mb.load_words(
            "xq", 2 * mb.row_offset(pr) + (pw // QW) * XQ_QUARTER_WORDS + pw % QW
        )
        scales = mb.load_words(
            "xq",
            2 * mb.row_offset(sr) + (sw // QS) * XQ_QUARTER_WORDS + QW + sw % QS,
        )
    # A ds_read_b128 of the MFMA A reads (_mma_rows, _mma_rows_words) reads
    # a 16-byte K column of the 16 rows, 16 lanes a phase. Rows a power of
    # two bytes long put that column of every row in the same 4 of LDS's 64
    # banks (8-way conflicts). From 5 rows on, the rows' 16-byte columns
    # are swizzled by the row (column ^ row % 8), so a phase's 16 lanes take
    # 8 bank groups: 2-way conflicts. (A period of 16 reads from four bases
    # instead of two and spilled 5 VGPRs at 8 rows. Below 5 rows, which have
    # no lone tile, the swizzle only added SGPR spills.)
    PH: gl.constexpr = 8 if RP >= 8 else 1
    swz: gl.constexpr = gl.SwizzledSharedLayout(16, 1, PH, [1, 0])
    p_smem = gl.allocate_shared_memory(gl.uint8, [M_DUP, Q * K_SLICE // 2], swz)
    if SPLIT or R > 8:
        s_smem = gl.allocate_shared_memory(gl.uint8, [M_DUP, Q * K_SLICE // 32], plain)
    else:
        s_smem = gl.allocate_shared_memory(gl.uint8, [SW, M_DUP, 4], plain)
    p_smem.reinterpret(
        gl.int32, [M_DUP, PW], gl.SwizzledSharedLayout(4, 1, PH, [1, 0])
    ).store(gl.where(pr < RP, words, 0))
    if SPLIT or R > 8:
        s_smem.reinterpret(gl.int32, [M_DUP, SW], plain).store(
            gl.where(sr < RP, scales, 0)
        )
    else:
        s_smem.reinterpret(gl.int32, [SW, M_DUP], plain).permute([1, 0]).store(
            gl.where(sr < RP, scales, 0)
        )
    gl.barrier()
    return p_smem, s_smem


# An ex1 B tile in LDS (ex1_prefetch): the K-tile's 8 chunks of 1 KiB (16
# columns each), raw-copied, read back in the MFMA's dot_b layout through
# this byte permutation: offset = (n // 16) 1024 + (k // 16) 256 + (n % 16) 16
# + k % 16 for packed K row k and column n. Bit-identical to _load_b's
# register read of the same tile.
B_TILE_LDS = gl.constexpr(
    gl.SharedLinearLayout(
        offset_bases=[
            [1, 0],
            [2, 0],
            [4, 0],
            [8, 0],
            [0, 1],
            [0, 2],
            [0, 4],
            [0, 8],
            [16, 0],
            [32, 0],
            [0, 16],
            [0, 32],
            [0, 64],
        ]
    )
)
B_TILE_BYTES = gl.constexpr(8192)  # 64 packed K x 128 columns


@gluon.jit
def ex1_prefetch(PLAN: gl.constexpr, task, active, union, first, w13, stride_we):
    """Past one row with the K split, and always without it: copy w13 B
    tiles (not the scales) of ex1 task ``task``'s second unit into LDS, 8
    buffers, ``uint8 [8192]`` a K-tile, while the CTA waits on the routing
    chain for its A operand. Only the first unit's tiles are in flight then
    (in registers: a second there spills past 8 rows).
    With the K split the second unit is the lane's second slot (its expert
    from ``union``); otherwise it is K quarter 1 of the task's first tile,
    whose two experts ``first`` (:func:`ex1_issue_tile0`,
    :func:`ex1_issue_items`) names. With one row
    and the K split a lane has one slot at most (8 picks over 8 lanes):
    nothing loads (a placeholder).

    The copies count in ``vmcnt`` in order, so :func:`ex1_xq`'s poll waits for
    them: by its return they have landed."""
    R: gl.constexpr = schedule.rows(PLAN)
    SPLIT: gl.constexpr = schedule.has_stage(PLAN, "exr")
    nw: gl.constexpr = gl.num_warps()
    KT: gl.constexpr = K_SLICE // 128
    raw: gl.constexpr = gl.BlockedLayout([16], [64], [nw], [0])
    plain: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    if SPLIT and R > 1:
        blk = (task // KSPLIT) % NB1
        ks = task % KSPLIT
        lane = task // EX1_LANE_TASKS
        expert = _slot_expert(union, lane + LANES)
        on = active & (expert >= 0)
        w_off = gl.maximum(expert, 0).to(gl.int64) * stride_we
        i = gl.arange(0, B_TILE_BYTES, raw)
        # The tile's chunks (16 columns each) sit 2 KiB apart.
        chunk = (i // 1024) * 2048 + i % 1024
        out = ()
        for t in gl.static_range(KT):
            smem = gl.allocate_shared_memory(gl.uint8, [B_TILE_BYTES], plain)
            base = _gluon_dot_preshuffled_w_offset(
                w_off, (ks * KT + t) * 64, blk * BLOCK_N, W13_N
            )
            # Each lane's 16 bytes are contiguous and 16-byte aligned: the
            # tile starts at a K row multiple of 64 and a column multiple of
            # 128 (the chunk offsets are multiples of 1 KiB).
            offs = gl.max_contiguous(
                gl.multiple_of((base + chunk).to(gl.int32), 16), 16
            )
            gl.amd.cdna4.async_copy.buffer_load_to_shared(
                smem,
                w13,
                offs,
                mask=on & (i >= 0),
                cache_modifier=".cg",
            )
            out += (smem,)
        gl.amd.cdna4.async_copy.commit_group()
    elif not SPLIT:
        ea, eb, _ = first
        c = task % NB64
        i = gl.arange(0, B_TILE_BYTES, raw)
        # LDS chunks 0 .. 3 (tile columns 0 .. 63) are expert ea's item,
        # chunks 4 .. 7 expert eb's. Item c's 64 columns start at 16-column
        # chunk (c % 2) 4 of the 128-column tile c // 2 (the base below), its
        # chunks 2 KiB apart, each lane's 16 bytes contiguous and 16-byte
        # aligned.
        e = gl.where(i < B_TILE_BYTES // 2, ea, eb)
        on = active & (e >= 0)
        w_off = gl.maximum(e, 0).to(gl.int64) * stride_we
        chunk = ((i // 1024) % 4) * 2048 + i % 1024
        out = ()
        for t in gl.static_range(KT):
            smem = gl.allocate_shared_memory(gl.uint8, [B_TILE_BYTES], plain)
            base = _gluon_dot_preshuffled_w_offset(
                w_off, gl.to_tensor((KT + t) * 64), c * ITEM_N, W13_N
            )
            offs = gl.max_contiguous(
                gl.multiple_of((base + chunk).to(gl.int32), 16), 16
            )
            gl.amd.cdna4.async_copy.buffer_load_to_shared(
                smem,
                w13,
                offs,
                mask=on,
                cache_modifier=".cg",
            )
            out += (smem,)
        gl.amd.cdna4.async_copy.commit_group()
    else:
        out = 0
    return out


@gluon.jit
def _lds_b_tiles(pre, scales):
    """The B tiles of a slot from LDS (``pre``, :func:`ex1_prefetch`) with its
    scales from registers (``scales``, :func:`_load_scales`), as
    :func:`_load_b` returns them."""
    layouts: gl.constexpr = _direct_mxfp4_mfma_layouts(
        M_DUP, BLOCK_N, 4, gl.num_warps()
    )
    dot_b: gl.constexpr = layouts[2]
    tiles = ()
    for t in gl.static_range(len(scales)):
        b = pre[t].reinterpret(gl.uint8, [64, BLOCK_N], B_TILE_LDS).load(dot_b)
        tiles += ((b, scales[t]),)
    return tiles


@gluon.jit
def _load_scales(
    ws, expert, stride_se, stride_slin, stride_snb, n0, kt0, KT: gl.constexpr
):
    """:func:`_load_b`'s scale loads alone: ``KT`` tiles' scales of columns
    ``n0 ..`` from K tile ``kt0``; nothing loads when ``expert`` is -1."""
    layouts: gl.constexpr = _direct_mxfp4_mfma_layouts(
        M_DUP, BLOCK_N, 4, gl.num_warps()
    )
    b_scale: gl.constexpr = layouts[4]
    sn = n0 + gl.arange(0, BLOCK_N, gl.SliceLayout(1, b_scale))[:, None]
    sk = gl.arange(0, 4, gl.SliceLayout(0, b_scale))[None, :]
    on = expert >= 0
    s_off = gl.maximum(expert, 0).to(gl.int64) * stride_se
    scales = ()
    for i in gl.static_range(KT):
        scales += (
            gl.amd.cdna4.buffer_load(
                ws,
                _cdna4_swizzled_mxfp4_scale_offset(
                    s_off, sn, (kt0 + i) * 4 + sk, stride_slin, stride_snb
                ).to(gl.int32),
                mask=(sk >= 0) & on,
            ),
        )
    return scales


@gluon.jit
def ex1_issue(
    task, active, expert, w13, w13s, stride_we, stride_se, stride_slin, stride_snb
):
    """Issue ex1 task ``task``'s w13 loads (column block, K quarter) of
    expert ``expert``; nothing loads when ``active`` is false or ``expert``
    is -1.

    Args:
        w13, w13s: The rank's preprocessed w13 bytes ``[256, 2048, 1024]`` and
            scales (as ``decode_stage1`` takes them), with their strides.
    """
    blk = (task // KSPLIT) % NB1
    ks = task % KSPLIT
    return _load_b(
        w13,
        w13s,
        expert,
        stride_we,
        stride_se,
        stride_slin,
        stride_snb,
        blk * BLOCK_N,
        ks * (K_SLICE // 128),
        K_SLICE // 128,
        W13_N,
        active,
    )


@gluon.jit
def ex1_issue_tile0(
    task,
    active,
    e1,
    union,
    w13,
    w13s,
    stride_we,
    stride_se,
    stride_slin,
    stride_snb,
):
    """Past 8 rows (the whole K with the slot table stage): issue K quarter
    0 of ex1 task ``task``'s first tile (:func:`_ex1_whole`), slots ``h`` and
    ``h + 2`` of its lane (``e1``, the route's expert of slot ``lane``,
    names slot 0). Returns ``(ea, eb, tiles)``: the tile's two experts (-1:
    none) and its B tiles."""
    lane = task // EX1_LANE_TASKS
    h = (task // NB64) % 2
    c = task % NB64
    # h is uniform over the CTA: the h = 0 CTAs skip slot 1's reduction
    # (LDS and a barrier) ahead of their first weights.
    if h == 0:
        ea = e1
    else:
        ea = _slot_expert(union, lane + LANES)
    eb = _slot_expert(union, lane + (h + 2) * LANES)
    tiles = _load_b2(
        w13,
        w13s,
        ea,
        eb,
        c,
        stride_we,
        stride_se,
        stride_slin,
        stride_snb,
        0,
        K_SLICE // 128,
        active,
    )
    return ea, eb, tiles


@gluon.jit
def ex1_issue_items(
    task, active, union, w13, w13s, stride_we, stride_se, stride_slin, stride_snb, R
):
    """Up to 8 rows (``R``, constexpr) without the K split: issue K quarter 0
    of ex1 task ``task``'s first tile (:func:`_ex1_items`), item ``task %
    NB64`` of slots ``task // NB64`` and ``task // NB64 + EX1_SLOTS``.
    Returns ``(ea, eb, tiles)`` as :func:`ex1_issue_tile0`."""
    s = task // NB64
    ea = (_slot_expert_ballot if R == 8 else _slot_expert)(union, s)
    eb = (_slot_expert_ballot if R == 8 else _slot_expert)(union, s + EX1_SLOTS)
    tiles = _load_b2(
        w13,
        w13s,
        ea,
        eb,
        task % NB64,
        stride_we,
        stride_se,
        stride_slin,
        stride_snb,
        0,
        K_SLICE // 128,
        active,
    )
    return ea, eb, tiles


@gluon.constexpr_function
def _p1_layout(num_warps):
    """``[M_DUP, BLOCK_N]`` with a warp's 16 columns of the MFMA tile, a
    row's 16 columns in 16 lanes (4 rows a store)."""
    return gl.BlockedLayout([1, 1], [4, 16], [1, num_warps], [1, 0])


@gluon.jit
def _put_p1(mb, acc, k, blk, ks):
    """Put an ex1 slot's FP32 partials ``acc [M_DUP, BLOCK_N]`` (MFMA layout)
    into ``p1``: MFMA row ``m`` goes to row ``m``'s copy under pick ``k[m]``
    (``k`` in ``SliceLayout(1, _p1_layout)``; -1 skips the row).

    In the MFMA layout a lane holds 4 adjacent columns of a row, so each
    8-byte store writes 4 lanes 32 bytes apart and fills a quarter of every
    segment it touches. :func:`_p1_layout` puts a row's 16 columns of a
    warp in 16 lanes: one store writes 128 contiguous bytes a row. Each
    warp keeps its own columns, but the conversion moves both of a lane's
    column bits from registers to lanes, which Triton lowers through LDS
    with a workgroup barrier rather than lane shuffles.

    A lane holds rows ``i``, ``i + 4``, ``i + 8`` and ``i + 12`` in its 4
    registers (``i`` its lane's row). Up to 8 rows the put has no branch
    around its store (:mod:`puts`); it stores every register it gets, a dead
    one at an out-of-range offset, so with at most 4 rows it gets the first
    register alone (:func:`_p1_first_rows`)."""
    cl: gl.constexpr = _p1_layout(gl.num_warps())
    v = gl.convert_layout(acc, cl)
    m = gl.arange(0, M_DUP, gl.SliceLayout(1, cl))[:, None]
    n = gl.arange(0, BLOCK_N, gl.SliceLayout(0, cl))[None, :]
    at = ((k[:, None] * NB1 + blk) * KSPLIT + ks) * BLOCK_N + n
    if schedule.rows(mb.plan) <= puts.BRANCH_FREE_ROWS:
        index = mb.row_offset(m) + at
        words = v.to(gl.int32, bitcast=True)
        if schedule.rows(mb.plan) <= 4:
            index = _p1_first_rows(index)
            words = _p1_first_rows(words)
            live = _p1_first_rows(k[:, None] + n * 0) >= 0
        else:
            live = (k[:, None] >= 0) & (n >= 0)
        mailbox.put_branch_free(mb, "p1", index, words, mask=live)
    else:
        mb.put(
            "p1",
            mb.row_offset(m) + at,
            v.to(gl.int32, bitcast=True),
            mask=(k[:, None] >= 0) & (n >= 0),
        )


@gluon.jit
def _p1_first_rows(x):
    """Rows 0-3 of ``x [M_DUP, BLOCK_N]`` in :func:`_p1_layout`: a lane's
    first register. This only renames registers (as attention's
    ``_key_quarters``)."""
    N: gl.constexpr = x.shape[1]
    y = gl.reshape(gl.permute(gl.reshape(x, [4, 4, N]), [1, 2, 0]), [4, N, 2, 2])
    y, _ = gl.split(y)  # register % 2 == 0
    y, _ = gl.split(y)  # register // 2 == 0
    return y


@gluon.jit
def _ex1_slot(mb, task, a, tiles, union, expert):
    """Multiply the A rows by one slot's w13 ``tiles`` and publish the FP32
    partial sums of the rows that picked ``expert``."""
    R: gl.constexpr = schedule.rows(mb.plan)
    blk = (task // KSPLIT) % NB1
    ks = task % KSPLIT
    p_smem, s_smem = a
    acc = _mma_rows(p_smem, s_smem, tiles)
    picks = _row_picks(union, expert, R)
    m = gl.arange(0, M_DUP, gl.SliceLayout(1, _p1_layout(gl.num_warps())))
    k = gl.full([M_DUP], -1, gl.int32, m.type.layout)
    for r in gl.static_range(R):
        k = gl.where(m == r, picks[r], k)
    _put_p1(mb, acc, k, blk, ks)


@gluon.jit
def lane_slots(union, lane):
    """Past 8 rows: the expert and the row picks of each of lane ``lane``'s
    slots, from the slot table (``union``), in LDS: ``(experts,
    picks)``, ``int32 [16, 16]`` each, row ``k`` for slot ``lane + 8 k`` (at
    most 8 picks a row make at most 16 slots a lane). A picks row holds each
    row's pick of the slot's expert, or -1 (as :func:`_ex2_gather_lane`); an
    experts row holds the slot's expert in every column, or -1 past the
    lane's last slot.

    Past 8 rows ex1 and ex2 task ``t`` both run on CTA ``t`` with lane
    ``t // 32``, so the CTA builds one table, after :func:`union_of`, for
    both (the whole-K ex1 reads its slots ``h, h + 2, ..`` of it). Per slot
    they then read it with one LDS load: the lookups it replaces
    (:func:`_slot_expert`, :func:`_row_picks`) are reductions over the
    128-pick table a slot. (The K split, which runs only up to KSPLIT_ROWS
    rows in a layer, reads ``union``.)"""
    nw: gl.constexpr = gl.num_warps()
    ids, owner, slot, count, table = union
    NP: gl.constexpr = table.shape[0]
    RP: gl.constexpr = table.shape[1]
    gl.static_assert(RP == M_DUP, "past 8 rows the table has 16 row columns")
    # The [slot, pick] layout below: two slots a wave, the picks over the 64
    # lanes.
    gl.static_assert(M_DUP == 2 * nw, "two slots a wave")
    gl.static_assert(NP % 64 == 0, "the picks fill whole lanes")
    # Each slot has exactly one owner pick, however many rows share its
    # expert: a row picks an expert at most once, and the owner is its pick
    # in the first row that chose it (later rows' picks of it are "seen",
    # see _slots_asm); slots number the owners. So find the owner with one
    # reduction over the picks a slot ([slot, pick]: a slot a wave, two
    # picks a lane) and gather its table row (every row's pick of the
    # expert) from LDS: the same values as a max over the slot's owner
    # picks. Reducing the whole [slot, pick, row] table instead took a DPP
    # max step per row column on every CTA.
    l2: gl.constexpr = gl.BlockedLayout([2, NP // 64], [1, 64], [nw, 1], [1, 0])
    j = gl.arange(0, M_DUP, gl.SliceLayout(1, l2))[:, None]
    p = gl.arange(0, NP, gl.SliceLayout(0, l2))[None, :]
    pl: gl.constexpr = gl.SliceLayout(0, l2)
    hit = (gl.convert_layout(owner, pl)[None, :] > 0) & (
        gl.convert_layout(slot, pl)[None, :] == lane + j * LANES
    )
    owner_pick = gl.max(gl.where(hit, p, -1), axis=1)  # [16]
    expert = gl.max(gl.where(hit, gl.convert_layout(ids, pl)[None, :], -1), axis=1)
    plain: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    table_smem = gl.allocate_shared_memory(gl.int32, [NP, RP], plain)
    table_smem.store(table)
    gl.barrier()
    rl: gl.constexpr = gl.BlockedLayout([1, 1], [4, 16], [nw, 1], [1, 0])
    # A slot without an owner (past the lane's last slot) gathers pick 0's
    # row; ``has`` masks it to -1 below.
    at = gl.convert_layout(gl.maximum(owner_pick, 0), gl.SliceLayout(1, rl))[:, None]
    at = at + gl.zeros([M_DUP, RP], gl.int32, rl)
    got = table_smem.gather(at, 0)  # [16, RP]: row k is slot lane + 8 k's
    has = gl.convert_layout(owner_pick, gl.SliceLayout(1, rl))[:, None] >= 0
    picks = gl.where(has, got, -1)
    experts = gl.convert_layout(expert, gl.SliceLayout(1, rl))[:, None] + gl.zeros(
        [M_DUP, RP], gl.int32, rl
    )
    picks_smem = gl.allocate_shared_memory(gl.int32, [M_DUP, M_DUP], plain)
    experts_smem = gl.allocate_shared_memory(gl.int32, [M_DUP, M_DUP], plain)
    picks_smem.store(picks)
    experts_smem.store(experts)
    gl.barrier()
    # The same row-major words, as rows: index(k) is slot k's row.
    rows: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    return (
        experts_smem.reinterpret(gl.int32, [M_DUP, M_DUP], rows),
        picks_smem.reinterpret(gl.int32, [M_DUP, M_DUP], rows),
    )


@gluon.jit
def cta_slots(PLAN: gl.constexpr, union):
    """Past 8 rows, this CTA's :func:`lane_slots`: ex1 and ex2 task ``t``
    (placed from CTA 0) run on CTA ``t``, lane ``t // 32``. At
    :func:`_two_slot_rows`, :func:`_two_slot_prep` for this CTA's ex2 task.
    Up to 8 rows the stages otherwise look their slots up in ``union``
    themselves (a placeholder). It ends in a barrier, so every CTA calls it,
    outside any task branch."""
    if _two_slot_rows(PLAN):
        table = _two_slot_prep(PLAN, union)
    elif schedule.rows(PLAN) > 8:
        gl.static_assert(
            schedule.stage_base(PLAN, "ex1") == 0
            and schedule.stage_base(PLAN, "ex2") == 0,
            "the slot table serves the lane of CTA t: t // 32",
        )
        # The table is the lane of ex1's task on this CTA; ex2 reads it for
        # its own task's lane, task // NB2: the two must agree.
        gl.static_assert(
            NB2 == EX1_LANE_TASKS and EX1_LANE_TASKS == 2 * NB64,
            "ex1 and ex2 tasks of a CTA must be of one lane",
        )
        table = lane_slots(union, gl.program_id(0) // EX1_LANE_TASKS)
    else:
        table = (0, 0)
    return table


@gluon.jit
def _ex2_poll_indices_8(r, picks):
    """``(row, pick)`` that ex2 polls in ``h1`` for each row ``r`` of a slot:
    the row's own pick, or row 0's first pick when the row did not pick the
    slot's expert (``picks`` is -1). Ex1 (exr with a K split) publishes both.
    The cost: the task also waits for the ex1 tasks of row 0's first pick.

    Nothing uses the product of such a row: the store takes its pick, still
    -1, and drops it. A slot past the last skips its product."""
    return gl.where(picks >= 0, r, 0), gl.maximum(picks, 0)


@gluon.jit
def _two_slot_prep(PLAN: gl.constexpr, union):
    """For this CTA's ex2 lane, if it has at most two slots
    (:func:`_two_slots`): what :func:`_ex2_gather_lane` would compute for
    those two before its poll, in LDS, here while ex1 waits for its A
    operand. Returns the picks and the pair offsets in ``h1``, both
    ``int32 [2, 8]``. A pick of -1 suppresses the store. The poll still
    reads a published pair (:func:`_ex2_poll_indices_8`).
    Other lanes store nothing. Ends in a barrier."""
    R: gl.constexpr = schedule.rows(PLAN)
    RP: gl.constexpr = triton.next_power_of_2(R)
    nw: gl.constexpr = gl.num_warps()
    gl.static_assert(R == 8, "two-slot lanes run at 8 rows")
    H1W: gl.constexpr = h1_words(False)  # no K split at these rows
    task, active = schedule.stage_task(PLAN, "ex2")
    lane = task // NB2
    ids, owner, slot, count, table = union
    plain: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    picks_smem = gl.allocate_shared_memory(gl.int32, [2, RP], plain)
    off_smem = gl.allocate_shared_memory(gl.int32, [2, RP], plain)
    if active & _two_slots(lane, count):
        # The same reduction over picks as in _ex2_gather_lane.
        l3: gl.constexpr = gl.BlockedLayout(
            [1, 1, RP], [1, 64, 1], [nw, 1, 1], [2, 1, 0]
        )
        tl: gl.constexpr = gl.SliceLayout(1, l3)  # [slot, row]
        pl: gl.constexpr = gl.SliceLayout(0, gl.SliceLayout(2, l3))
        j = gl.arange(0, 2, gl.SliceLayout(1, gl.SliceLayout(2, l3)))[:, None, None]
        want = _lane_slot(lane, j, count, False)
        want = gl.where(want < count, want, lane)
        own = gl.convert_layout(owner, pl)[None, :, None]
        mine = gl.convert_layout(slot, pl)[None, :, None]
        t3 = gl.convert_layout(table, gl.SliceLayout(0, l3))[None, :, :]
        picks = gl.max(gl.where((own > 0) & (mine == want), t3, -1), axis=1)
        # A slot past the last polls a real slot but skips its product.
        picks_smem.store(picks)
        r = gl.arange(0, RP, gl.SliceLayout(0, tl))[None, :]
        row, pick = _ex2_poll_indices_8(r, picks)
        off_smem.store(row * schedule.row_pairs(PLAN) + pick * H1W)
    gl.barrier()
    return picks_smem, off_smem


@gluon.jit
def _ex1_pick_rows(union, s, rows_smem, R: gl.constexpr):
    """At :func:`_two_slot_rows`: the row picks of the four slots ``s + j
    EX1_SLOTS`` (``j`` 0 .. 3) of this CTA's ex1 items (:func:`_ex1_items`),
    into ``rows_smem`` (``int32 [4, M_DUP]``). Row ``j`` is what
    :func:`_ex1_picks` builds from :func:`_row_picks` of slot ``s + j
    EX1_SLOTS``'s expert: MFMA row ``m``'s pick, or -1 (a row that did not
    pick it, a row past the launch's, a slot past the last). One reduction
    of the slot table for the four slots, :func:`_two_slot_prep`'s with
    these slots, not one a slot in each epilogue. The integers are the
    same: an expert has one owner pick, and the owner pick of slot ``i`` is
    the one :func:`_row_picks` finds for :func:`_slot_expert`'s expert of
    slot ``i``. A slot past the last has no owner pick, so its row is -1.
    The caller orders the stores before the loads (:func:`_ex1_items`)."""
    _, owner, slot, _, table = union
    NP: gl.constexpr = table.shape[0]
    RP: gl.constexpr = table.shape[1]
    J: gl.constexpr = rows_smem.shape[0]
    nw: gl.constexpr = gl.num_warps()
    gl.static_assert(NP == 64, "a pick a lane in the reduction")
    gl.static_assert(R == RP, "the table's rows are the launch's")
    gl.static_assert(2 * RP == M_DUP, "the picks past the rows are one block")
    l3: gl.constexpr = gl.BlockedLayout([1, 1, RP], [1, 64, 1], [nw, 1, 1], [2, 1, 0])
    pl: gl.constexpr = gl.SliceLayout(0, gl.SliceLayout(2, l3))
    j = gl.arange(0, J, gl.SliceLayout(1, gl.SliceLayout(2, l3)))[:, None, None]
    want = s + j * EX1_SLOTS
    own = gl.convert_layout(owner, pl)[None, :, None]
    mine = gl.convert_layout(slot, pl)[None, :, None]
    t3 = gl.convert_layout(table, gl.SliceLayout(0, l3))[None, :, :]
    picks = gl.max(gl.where((own > 0) & (mine == want), t3, -1), axis=1)
    rows_smem.slice(0, RP, dim=1).store(picks)
    fill: gl.constexpr = gl.BlockedLayout([1, 1], [1, 64], [nw, 1], [1, 0])
    rows_smem.slice(RP, RP, dim=1).store(gl.full([J, RP], -1, gl.int32, fill))


@gluon.jit
def lane_slot_expert(experts_smem, k):
    """The expert of the lane's ``k``-th slot (:func:`lane_slots`), or -1
    (past its last slot, ``k`` 16 or more too): every thread loads the whole
    row, so the max is its own."""
    whole: gl.constexpr = gl.BlockedLayout([M_DUP], [64], [gl.num_warps()], [0])
    k = gl.to_tensor(k)
    row = experts_smem.index(gl.minimum(k, M_DUP - 1)).load(whole)
    return gl.where(k < M_DUP, gl.max(row, axis=0), -1)


@gluon.jit
def _ex2_tail_expert(experts_smem, k):
    """:func:`lane_slot_expert` for ex2's second batch
    (:func:`_ex2_tail_batch`), through the row's min: a value ``v`` below -1
    stands for expert ``-2 - v``. So a row can name an expert to this view
    and -1 to :func:`lane_slot_expert`'s max (ex1's); a row of one value, an
    expert or -1, reads the same in both."""
    whole: gl.constexpr = gl.BlockedLayout([M_DUP], [64], [gl.num_warps()], [0])
    k = gl.to_tensor(k)
    row = experts_smem.index(gl.minimum(k, M_DUP - 1)).load(whole)
    v = gl.min(row, axis=0)
    v = gl.where(v >= -1, v, -2 - v)
    return gl.where(k < M_DUP, v, -1)


@gluon.jit
def _past64_on(count):
    """Whether the slots past 64 go by role (PAST64_ORDER) at ``count`` slots:
    past 64, up to PAST64_MAX."""
    gl.static_assert(LANES * EX2_GATHER == 64, "the first batch holds 64 slots")
    return (count > LANES * EX2_GATHER) & (count <= PAST64_MAX)


@gluon.jit
def _wave_count(count):
    """``count`` (one value in every thread) read once into an SGPR, so a
    branch on it is a scalar branch, with no EXEC mask to save."""
    return wave_uniform_i32(count)


@gluon.jit
def _past64_rank(lane):
    """Lane ``lane``'s rank in PAST64_ORDER."""
    return (PAST64_ORDER >> (4 * lane)) & 7


@gluon.jit
def _past64_slot(lane, i):
    """Under :func:`_past64_on`, the slot of lane ``lane``'s table row ``8 +
    i``: ``64 + q + 3 i`` on a tail lane (rank ``q`` 0 .. 2), ``61 + q + 4
    i`` on a receiver (3 .. 6), and -1, which no slot is, on lane 5 (7). A
    slot at or past the count has no owner, so its row stays empty."""
    q = _past64_rank(lane)
    B: gl.constexpr = LANES * EX2_GATHER
    return gl.where(q < 3, B + q + 3 * i, gl.where(q < 7, B - 3 + q + 4 * i, -1))


@gluon.jit
def _past64_rows(count, lane, EX1: gl.constexpr):
    """Under :func:`_past64_on`, how many of lane ``lane``'s table rows hold a
    slot that its ex1 (``EX1``) or its ex2 runs: 8, plus a tail lane's
    ``(m + 2 - q) // 3`` of the ``m = count - 64`` slots past 64 for ex1, or
    a receiver's ``(m + 6 - q) // 4`` for ex2. No default: ``EX1`` picks the
    stage."""
    q = _past64_rank(lane)
    m = count - LANES * EX2_GATHER
    if EX1:
        n = gl.where(q < 3, (m + 2 - q) // 3, 0)
    else:
        n = gl.where((q >= 3) & (q < 7), (m + 6 - q) >> 2, 0)
    return EX2_GATHER + n


@gluon.jit
def _deal_past64(mb, lane, count, table):
    """Past 8 rows, from 65 to PAST64_MAX slots (``count``): rewrite rows 8 ..
    15 of the CTA's table (``table``, :func:`lane_slots`, lane ``lane``)
    with the lane's slots past 64 by role (:func:`_past64_slot`). A
    receiver's experts row holds -1 in columns 0 .. 7 and ``-2 - e`` in
    columns 8 .. 15 (:func:`_ex2_tail_expert`). The slot table's words load
    again, so only ``count`` stays in registers past :func:`lane_slots`.
    Ends in a barrier."""
    nw: gl.constexpr = gl.num_warps()
    R: gl.constexpr = schedule.rows(mb.plan)
    RP: gl.constexpr = triton.next_power_of_2(R)
    NP: gl.constexpr = RP * TOP_K
    TR: gl.constexpr = M_DUP - EX2_GATHER  # rows 8 .. 15
    gl.static_assert(R > 8 and TR == nw, "past 8 rows: a row a wave")
    gl.static_assert(NP % 64 == 0, "the picks fill whole lanes")
    gl.static_assert(RP == M_DUP, "past 8 rows the table has 16 row columns")
    l2: gl.constexpr = gl.BlockedLayout([1, 1], [1, 64], [nw, 1], [1, 0])
    p = gl.arange(0, NP, gl.SliceLayout(0, l2))
    words = mb.load_words("slt", p)
    ids = (words & 0xFF)[None, :]
    slot = ((words >> 8) & 0x7F)[None, :]
    owner = ((words >> 15) & 1)[None, :]
    i = gl.arange(0, TR, gl.SliceLayout(1, l2))
    want = _past64_slot(lane, i)[:, None]
    expert = gl.max(gl.where((owner > 0) & (slot == want), ids, -1), axis=1)
    at = gl.where(ids == expert[:, None], p[None, :] % TOP_K, -1)
    picks = gl.max(gl.reshape(at, [TR, RP, TOP_K]), axis=2)  # [TR, RP]
    e = expert[:, None] + gl.zeros([TR, M_DUP], gl.int32, l2)
    col = gl.arange(0, M_DUP, gl.SliceLayout(0, l2))[None, :]
    e = gl.where(_past64_rank(lane) >= 3, gl.where(col >= M_DUP // 2, -2 - e, -1), e)
    flat: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    experts_smem = table[0].reinterpret(gl.int32, [M_DUP, M_DUP], flat)
    picks_smem = table[1].reinterpret(gl.int32, [M_DUP, M_DUP], flat)
    experts_smem.slice(EX2_GATHER, TR, dim=0).store(e)
    picks_smem.slice(EX2_GATHER, TR, dim=0).store(picks)
    gl.barrier()


@gluon.jit
def _mma_quarter(p_smem, s_smem, tiles, Q: gl.constexpr):
    """:func:`_mma_rows` of K quarter ``Q`` of a whole-K A operand
    (:func:`ex1_xq`): the product the K split's ex1 task of that quarter
    computes, from zero. Up to 8 rows the scales are word major
    (:func:`_mma_rows_words`)."""
    if len(s_smem.shape) == 3:
        out = _mma_rows_words(
            p_smem.slice(Q * (K_SLICE // 2), K_SLICE // 2, 1),
            s_smem,
            Q * (K_SLICE // 128),
            tiles,
        )
    else:
        out = _mma_rows(
            p_smem.slice(Q * (K_SLICE // 2), K_SLICE // 2, 1),
            s_smem.slice(Q * (K_SLICE // 32), K_SLICE // 32, 1),
            tiles,
        )
    return out


@gluon.jit
def _mma_rows_words(packed_smem, scale_words, W0: gl.constexpr, tiles):
    """:func:`_mma_rows` with word-major scales (``[word, row, 4 bytes]``,
    :func:`ex1_xq` up to 8 rows): K tile ``i``'s scales are word ``W0 +
    i``, the same bytes as :func:`_mma_rows` reads."""
    layouts: gl.constexpr = _direct_mxfp4_mfma_layouts(
        M_DUP, BLOCK_N, 4, gl.num_warps()
    )
    mfma: gl.constexpr = layouts[0]
    acc = gl.zeros([M_DUP, BLOCK_N], gl.float32, mfma)
    for i in gl.static_range(len(tiles)):
        a = packed_smem.slice(i * 64, 64, 1).load(layouts[1])
        a_s = scale_words.index(W0 + i).load(layouts[3])
        acc = _direct_mxfp4_mfma(acc, a, tiles[i][0], a_s, tiles[i][1])
    return acc


@gluon.jit
def _upper_to_lower(acc):
    """``acc`` (``[M_DUP, BLOCK_N]`` FP32) with its columns ``64 ..`` copied
    over ``0 .. 63`` through LDS (columns ``64 ..`` keep theirs): a lone
    item's K range in a tile's upper half (:func:`_load_b2_k2`) moves to
    the item's columns. A copy: the values keep their bits."""
    plain: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    half: gl.constexpr = gl.BlockedLayout([1, 1], [1, 64], [gl.num_warps(), 1], [1, 0])
    buf = gl.allocate_shared_memory(gl.float32, [M_DUP, BLOCK_N], plain)
    buf.store(acc)
    gl.barrier()
    # The load reads columns 64 .. and the store writes 0 .. 63: no barrier
    # between them.
    buf.slice(0, ITEM_N, dim=1).store(buf.slice(ITEM_N, ITEM_N, dim=1).load(half))
    gl.barrier()
    return buf.load(acc.type.layout)


@gluon.jit
def _ex1_expert(table, k):
    """Past 8 rows (:func:`_ex1_whole`): the expert of the CTA's lane's
    ``k``-th slot, or -1 past its last, from the CTA's table
    (:func:`lane_slots`)."""
    return lane_slot_expert(table[0], k)


@gluon.jit
def _ex1_item_rows(k):
    """What :func:`_ex1_picks` needs of the lane's ``k``-th slot past 8 rows
    (:func:`_ex1_whole`): ``k``, its row of the CTA's table. (Up to 8 rows
    :func:`_ex1_items` passes the slot's row picks, :func:`_row_picks`.)"""
    return (gl.to_tensor(k),)


@gluon.jit
def _ex1_picks(
    rows, table, R: gl.constexpr, layout: gl.constexpr, PICKS_IN_LDS: gl.constexpr
):
    """``[M_DUP]`` in ``layout``: MFMA row ``m``'s pick of a slot's expert
    from ``rows`` (past 8 rows :func:`_ex1_item_rows`, up to 8 the slot's
    :func:`_row_picks`; with ``PICKS_IN_LDS``, at :func:`_two_slot_rows`, the slot's
    row of :func:`_ex1_pick_rows` in LDS), or -1 (a row that did not pick
    it, a row past the launch's, or a slot past the last)."""
    m = gl.arange(0, M_DUP, layout)
    if PICKS_IN_LDS:
        # The row holds the -1s already. The load follows the barrier of
        # _mxfp4_quantize_lds, which orders the row's stores (_ex1_items).
        gl.static_assert(R <= 8, "the LDS quantization's barrier orders the rows")
        picks = rows[0].load(layout)
    elif R > 8:
        # A slot past the lane's last has a row of -1; past 16 slots (the
        # second half of the last tile, never a slot) none.
        k = rows[0]
        row = table[1].index(gl.minimum(k, M_DUP - 1)).load(layout)
        picks = gl.where((m < R) & (k < M_DUP), row, -1)
    else:
        picks = gl.full([M_DUP], -1, gl.int32, layout)
        for r in gl.static_range(R):
            picks = gl.where(m == r, rows[r], picks)
    return picks


@gluon.jit
def _mxfp4_quantize_lds(inter):
    """:func:`_mxfp4_quantize_tile` of ``inter`` with its relayout to the
    downcast layout through LDS rows padded by 16 bytes, not
    ``convert_layout``: the same bits (one BF16 rounding, then the same
    quantization). The padded rows' lane offsets are not the kernel
    preamble's, which would stay live through attention (see
    :func:`ex1_xq`)."""
    M: gl.constexpr = inter.shape[0]
    N: gl.constexpr = inter.shape[1]
    dl: gl.constexpr = scaled_downcast_layout(M, N, gl.num_warps())
    pad: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[N, 8]], [M, N], [1, 0]
    )
    buf = gl.allocate_shared_memory(gl.bfloat16, [M, N], pad)
    buf.store(inter.to(gl.bfloat16))
    gl.barrier()
    return _mxfp4_quantize_tile_in_layout(buf.load(dl))


@gluon.jit
def _ex1_epilogue(mb, total, rows_a, rows_b, table, c):
    """SwiGLU (``silu(gate) up``) of a whole-K tile's K sums ``total``
    (``[M_DUP, BLOCK_N]``, :func:`_ex1_whole`, :func:`_ex1_items`) and the
    regular path's MXFP4
    requantization, put into ``h1`` of every row that picked each half's
    expert: item ``c``'s 4 words at word ``4 c`` and its scale byte at word
    ``INTER // 8 + c`` of the row's pick. ``rows_a`` and ``rows_b``: the two
    slots' rows for :func:`_ex1_picks` (at :func:`_two_slot_rows`, LDS rows
    of :func:`_ex1_pick_rows`). The math is exr's: the tile's two halves
    are two whole MXFP4 groups, as exr's block of two items is. Up to 8 rows
    the quantization's relayout goes through padded LDS
    (:func:`_mxfp4_quantize_lds`)."""
    R: gl.constexpr = schedule.rows(mb.plan)
    PICKS_IN_LDS: gl.constexpr = _two_slot_rows(mb.plan)
    H1W: gl.constexpr = h1_words(schedule.has_stage(mb.plan, "exr"))
    gate, up = gl.split(gl.reshape(total, [M_DUP, BLOCK_N // 2, 2]))
    inter = gate / (1.0 + gl.exp(-gate)) * up
    if R > 8:
        packed, scales = _mxfp4_quantize_tile(inter)
    else:
        packed, scales = _mxfp4_quantize_lds(inter)
    words = _words(packed)  # [M_DUP, 8]: half a's 4 words, then half b's
    WI: gl.constexpr = ITEM_N // 16  # words an item
    wl: gl.constexpr = words.type.layout
    m = gl.arange(0, M_DUP, gl.SliceLayout(1, wl))[:, None]
    w = gl.arange(0, 2 * WI, gl.SliceLayout(0, wl))[None, :]
    pick = gl.where(
        w < WI,
        _ex1_picks(rows_a, table, R, gl.SliceLayout(1, wl), PICKS_IN_LDS)[:, None],
        _ex1_picks(rows_b, table, R, gl.SliceLayout(1, wl), PICKS_IN_LDS)[:, None],
    )
    puts.put(
        mb,
        "h1",
        mb.row_offset(m) + pick * H1W + c * WI + w % WI,
        words,
        mask=pick >= 0,
    )
    # [M_DUP, 2]: half a's scale byte, then half b's.
    nw: gl.constexpr = gl.num_warps()
    s2: gl.constexpr = gl.BlockedLayout([1, 2], [64, 1], [nw, 1], [1, 0])
    sv = gl.convert_layout(scales.to(gl.int32), s2)
    ms = gl.arange(0, M_DUP, gl.SliceLayout(1, s2))[:, None]
    half = gl.arange(0, 2, gl.SliceLayout(0, s2))[None, :]
    pick_s = gl.where(
        half == 0,
        _ex1_picks(rows_a, table, R, gl.SliceLayout(1, s2), PICKS_IN_LDS)[:, None],
        _ex1_picks(rows_b, table, R, gl.SliceLayout(1, s2), PICKS_IN_LDS)[:, None],
    )
    puts.put(
        mb,
        "h1",
        mb.row_offset(ms) + pick_s * H1W + INTER // 8 + c,
        sv,
        mask=pick_s >= 0,
    )


@gluon.jit
def _ex1_whole(
    mb,
    task,
    a,
    first,
    pre,
    union,
    table,
    w13,
    w13s,
    stride_we,
    stride_se,
    stride_slin,
    stride_snb,
):
    """Ex1 task ``task`` without the K split past 8 rows (up to 8,
    :func:`_ex1_items`). CTA ``32 l + j`` serves lane
    ``l`` (as ex2's tasks of the CTA): ``h = j // 16``, item ``c = j % 16``.
    Tile ``m`` pairs item ``c`` of the lane's slots ``h + 4 m`` (columns
    ``0 .. 63``) and ``h + 4 m + 2`` (columns ``64 ..``), over the whole K in
    4 units of a K quarter each (64 KiB, as a K-split task's slot); a tile
    runs while its first slot does. Each unit's weights go out before the
    previous unit's product; the epilogue (:func:`_ex1_epilogue`) runs while
    the next tile's first unit streams. ``a``: the whole-K A operand
    (:func:`ex1_xq`); ``first``: tile 0's experts and K quarter 0
    (:func:`ex1_issue_tile0`); ``pre``: tile 0's K quarter 1 in LDS
    (:func:`ex1_prefetch`); ``table``: the CTA's :func:`lane_slots`.

    A slot's item (128 KiB of w13) is the smallest unit a CTA streams, so an
    odd slot count ``S`` on a lane is uneven: its h = 0 CTAs stream ``(S +
    1) / 2`` items, 128 KiB each, where every K-split task streams ``S``
    slots of 64 KiB (5 slots: 384 vs 320 KiB, 7: 512 vs 448). ex2 waits for
    all of its lane's ex1 tasks, so the busiest one sets the time."""
    gl.static_assert(schedule.rows(mb.plan) > 8, "up to 8 rows: _ex1_items")
    KT: gl.constexpr = K_SLICE // 128
    layouts: gl.constexpr = _direct_mxfp4_mfma_layouts(
        M_DUP, BLOCK_N, 4, gl.num_warps()
    )
    mfma: gl.constexpr = layouts[0]
    lane = task // EX1_LANE_TASKS
    h = (task // NB64) % 2
    c = task % NB64
    slots = (union[3] - lane + LANES - 1) // LANES
    # Past 64 slots up to PAST64_MAX the slots past 64 go by role: the deal
    # rewrites table rows 8 .. 15 before tile 0 (tile 1's last unit is the
    # first to read rows 8 + h), and a tail lane's tiles take its slots past
    # 64. A scalar branch on the count in an SGPR: no EXEC mask is saved
    # across the deal.
    if _past64_on(_wave_count(union[3])):
        _deal_past64(mb, gl.program_id(0) // EX1_LANE_TASKS, union[3], table)
        slots = _past64_rows(union[3], lane, True)
    tiles = (slots - h + 3) // 4
    ea, eb, cur = first
    p_smem, s_smem = a
    # Tile 0's K quarter 1 landed in LDS during the A poll (ex1_prefetch), so
    # the wait is free. Every CTA waits, with or without a tile: a masked
    # copy still writes its LDS.
    gl.amd.cdna4.async_copy.wait_group(0)
    gl.barrier()
    # Bit identity with the K split: each K quarter's product starts from
    # zero (as a K-split ex1 task's), and the quarters add to a zero in K
    # order, as exr adds the partials (exr's sum over the 4 quarters adds 3
    # zeros to one, which is exact). Never chain the MFMA accumulator across
    # quarters, nor reorder the adds.
    if tiles > 0:
        # Tile 0, peeled as the K split's slots 0 and 1: quarter 0 from
        # registers, quarter 1 from LDS. Quarter 1's scales go out before
        # quarter 2's weights: vmcnt counts in order, so quarter 1's product
        # waits only on its scales, and quarter 3 goes out while quarter 2
        # still streams (scales issued after quarter 2 would hold quarter
        # 1's product until all of quarter 2 landed, the stream idle until
        # quarter 3's issue).
        scales1 = _load_scales2(
            w13s, ea, eb, c, stride_se, stride_slin, stride_snb, KT, KT
        )
        more = _load_b2(
            w13,
            w13s,
            ea,
            eb,
            c,
            stride_we,
            stride_se,
            stride_slin,
            stride_snb,
            2 * KT,
            KT,
        )
        total = gl.zeros([M_DUP, BLOCK_N], gl.float32, mfma)
        total = total + _mma_quarter(p_smem, s_smem, cur, 0)
        total = total + _mma_quarter(p_smem, s_smem, _lds_b_tiles(pre, scales1), 1)
        last = _load_b2(
            w13,
            w13s,
            ea,
            eb,
            c,
            stride_we,
            stride_se,
            stride_slin,
            stride_snb,
            3 * KT,
            KT,
        )
        total = total + _mma_quarter(p_smem, s_smem, more, 2)
        na = _ex1_expert(table, h + 4)
        nb = _ex1_expert(table, h + 6)
        nxt = _load_b2(
            w13,
            w13s,
            na,
            nb,
            c,
            stride_we,
            stride_se,
            stride_slin,
            stride_snb,
            0,
            KT,
        )
        total = total + _mma_quarter(p_smem, s_smem, last, 3)
        _ex1_epilogue(
            mb,
            total,
            _ex1_item_rows(h),
            _ex1_item_rows(h + 2),
            table,
            c,
        )
        for m in range(1, tiles):
            ea = na
            eb = nb
            cur = nxt
            k = h + 4 * m
            total = gl.zeros([M_DUP, BLOCK_N], gl.float32, mfma)
            for q in gl.static_range(KSPLIT):
                if q + 1 < KSPLIT:
                    following = _load_b2(
                        w13,
                        w13s,
                        ea,
                        eb,
                        c,
                        stride_we,
                        stride_se,
                        stride_slin,
                        stride_snb,
                        (q + 1) * KT,
                        KT,
                    )
                else:
                    # The next tile's first unit (none past the last tile).
                    na = _ex1_expert(table, k + 4)
                    nb = _ex1_expert(table, k + 6)
                    following = _load_b2(
                        w13,
                        w13s,
                        na,
                        nb,
                        c,
                        stride_we,
                        stride_se,
                        stride_slin,
                        stride_snb,
                        0,
                        KT,
                    )
                total = total + _mma_quarter(p_smem, s_smem, cur, q)
                cur = following
            nxt = cur
            _ex1_epilogue(
                mb,
                total,
                _ex1_item_rows(k),
                _ex1_item_rows(k + 2),
                table,
                c,
            )


@gluon.jit
def _ex1_items(
    mb,
    task,
    a,
    first,
    pre,
    union,
    w13,
    w13s,
    stride_we,
    stride_se,
    stride_slin,
    stride_snb,
):
    """Ex1 task ``task`` without the K split up to 8 rows: items dealt by
    CTA. Item ``g`` is item ``g % NB64`` of slot ``g // NB64``, and CTA
    ``t`` runs items ``t, t + EX1_TASKS, ..`` two a tile: tile ``m`` pairs
    item ``c = t % NB64`` of slots ``s + 2 m EX1_SLOTS`` (columns ``0 ..
    63``) and ``s + (2 m + 1) EX1_SLOTS`` (columns ``64 ..``), ``s = t //
    NB64``. Up to 8 rows (at most 64 slots) a CTA has two tiles at most. A
    tile runs over the whole K as in :func:`_ex1_whole`; ``first`` and
    ``pre`` are tile 0's (:func:`ex1_issue_items`, :func:`ex1_prefetch`).

    At ``U`` slots the busiest CTAs stream what :func:`_ex1_whole`'s do (at
    U from 33 to 48: three items on the CTAs ``t < 16 (U - 32)``, two on
    the others), but a third item runs alone in tile 1 (its partner slot is
    past the last), on those CTAs only rather than on the h = 0 CTAs of
    every lane with an odd slot count, and with three K quarters in flight:
    quarters 1 and 3 load as one tile (:func:`_load_b2_k2`), quarter 2 once
    quarter 0's product frees its registers. A half-empty tile streams one
    quarter ahead of its product."""
    R: gl.constexpr = schedule.rows(mb.plan)
    gl.static_assert(R <= 8, "up to 64 slots: two tiles a CTA at most")
    # Up to 4 rows (32 picks, so at most 32 slots) no CTA has a tile 1.
    TILE1: gl.constexpr = triton.next_power_of_2(R) * TOP_K > 2 * EX1_SLOTS
    KT: gl.constexpr = K_SLICE // 128
    layouts: gl.constexpr = _direct_mxfp4_mfma_layouts(
        M_DUP, BLOCK_N, 4, gl.num_warps()
    )
    mfma: gl.constexpr = layouts[0]
    s = task // NB64
    c = task % NB64
    count = union[3]
    ea, eb, cur = first
    p_smem, s_smem = a
    # At 8 rows the epilogues load their slots' row picks from LDS
    # (_ex1_pick_rows), not one _row_picks reduction a slot each. The rows
    # are allocated here, so they never share LDS with tile 0's quarter 1
    # (pre), which quarter 1's product reads after the barrier below.
    PICKS_IN_LDS: gl.constexpr = _two_slot_rows(mb.plan)
    if PICKS_IN_LDS:
        gl.static_assert(TILE1, "two tiles of two slots: four rows")
        plain: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
        rows_smem = gl.allocate_shared_memory(gl.int32, [4, M_DUP], plain)
        # The same row-major words, as rows: index(j) is slot s + j
        # EX1_SLOTS's row.
        flat: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
        slot_rows = rows_smem.reinterpret(gl.int32, [4, M_DUP], flat)
    # Tile 0's K quarter 1 landed in LDS during the A poll (ex1_prefetch), so
    # the wait is free. Every CTA waits, with or without a tile: a masked
    # copy still writes its LDS.
    gl.amd.cdna4.async_copy.wait_group(0)
    gl.barrier()
    # Bit identity with the K split, as in _ex1_whole: each K quarter's
    # product starts from zero, and the quarters add to a zero in K order.
    # Never chain the MFMA accumulator across quarters, nor reorder the adds
    # (the lone tile computes quarter 3 before 2, and adds it last).
    if s < count:
        # Tile 0, as _ex1_whole's: quarter 0 from registers, quarter 1 from
        # LDS, its scales before quarter 2's weights.
        scales1 = _load_scales2(
            w13s, ea, eb, c, stride_se, stride_slin, stride_snb, KT, KT
        )
        more = _load_b2(
            w13,
            w13s,
            ea,
            eb,
            c,
            stride_we,
            stride_se,
            stride_slin,
            stride_snb,
            2 * KT,
            KT,
        )
        total = gl.zeros([M_DUP, BLOCK_N], gl.float32, mfma)
        total = total + _mma_quarter(p_smem, s_smem, cur, 0)
        total = total + _mma_quarter(p_smem, s_smem, _lds_b_tiles(pre, scales1), 1)
        last = _load_b2(
            w13,
            w13s,
            ea,
            eb,
            c,
            stride_we,
            stride_se,
            stride_slin,
            stride_snb,
            3 * KT,
            KT,
        )
        if PICKS_IN_LDS:
            # The four slots' row picks, while quarter 2's weights land: on
            # the CTAs with a tile only, not on every CTA before the xq
            # poll. Visibility: every load of these rows (_ex1_picks) comes
            # after the barrier in _mxfp4_quantize_lds of the tile-0
            # epilogue below, which orders these stores before it. Every
            # wave of the CTA takes this branch (s and count are the CTA's)
            # and reaches that barrier.
            _ex1_pick_rows(union, s, rows_smem, R)
        total = total + _mma_quarter(p_smem, s_smem, more, 2)
        if TILE1:
            na = _slot_expert(union, s + 2 * EX1_SLOTS)
            nb = _slot_expert(union, s + 3 * EX1_SLOTS)
            nxt = _load_b2(
                w13,
                w13s,
                na,
                nb,
                c,
                stride_we,
                stride_se,
                stride_slin,
                stride_snb,
                0,
                KT,
            )
        total = total + _mma_quarter(p_smem, s_smem, last, 3)
        if PICKS_IN_LDS:
            _ex1_epilogue(mb, total, (slot_rows.index(0),), (slot_rows.index(1),), 0, c)
        else:
            _ex1_epilogue(
                mb, total, _row_picks(union, ea, R), _row_picks(union, eb, R), 0, c
            )
        if TILE1:
            if s + 2 * EX1_SLOTS < count:
                acc = gl.zeros([M_DUP, BLOCK_N], gl.float32, mfma)
                if s + 3 * EX1_SLOTS < count:
                    # Two items: each quarter's weights go out before the
                    # previous quarter's product.
                    t = nxt
                    for q in gl.static_range(KSPLIT):
                        if q + 1 < KSPLIT:
                            following = _load_b2(
                                w13,
                                w13s,
                                na,
                                nb,
                                c,
                                stride_we,
                                stride_se,
                                stride_slin,
                                stride_snb,
                                (q + 1) * KT,
                                KT,
                            )
                        acc = acc + _mma_quarter(p_smem, s_smem, t, q)
                        if q + 1 < KSPLIT:
                            t = following
                else:
                    # The lone item (nb is -1): quarter 0 is in nxt; quarters
                    # 1 and 3 go out as one tile now, quarter 2 once quarter
                    # 0's registers are free. Each quarter's product is the
                    # two-item tile's for item a, bit for bit.
                    t13 = _load_b2_k2(
                        w13,
                        w13s,
                        na,
                        c,
                        stride_we,
                        stride_se,
                        stride_slin,
                        stride_snb,
                        KT,
                        3 * KT,
                        KT,
                    )
                    acc = acc + _mma_quarter(p_smem, s_smem, nxt, 0)
                    t2 = _load_b2(
                        w13,
                        w13s,
                        na,
                        nb,
                        c,
                        stride_we,
                        stride_se,
                        stride_slin,
                        stride_snb,
                        2 * KT,
                        KT,
                    )
                    acc = acc + _mma_quarter(p_smem, s_smem, t13, 1)
                    q3 = _upper_to_lower(_mma_quarter(p_smem, s_smem, t13, 3))
                    acc = acc + _mma_quarter(p_smem, s_smem, t2, 2)
                    acc = acc + q3
                if PICKS_IN_LDS:
                    _ex1_epilogue(
                        mb, acc, (slot_rows.index(2),), (slot_rows.index(3),), 0, c
                    )
                else:
                    _ex1_epilogue(
                        mb,
                        acc,
                        _row_picks(union, na, R),
                        _row_picks(union, nb, R),
                        0,
                        c,
                    )


@gluon.jit
def ex1_finish(
    mb,
    task,
    a,
    tiles,
    expert,
    union,
    table,
    pre,
    w13,
    w13s,
    stride_we,
    stride_se,
    stride_slin,
    stride_snb,
    STAGE: gl.constexpr,
):
    """Ex1 task ``task`` after :func:`ex1_xq` (``a``), the first issue
    (``tiles``) and the slots (``union``: :func:`union_of`, or
    :func:`ex1_route_slots`). Without the K split (a plan without exr),
    :func:`_ex1_whole` past 8 rows with ``tiles`` from
    :func:`ex1_issue_tile0`, :func:`_ex1_items` up to 8 with ``tiles`` from
    :func:`ex1_issue_items`. With it, ``tiles`` (:func:`ex1_issue`) are of
    the lane's first slot, ``expert``: multiply and publish the FP32 partial
    sums, then the same for the lane's other slots. ``table``: past 8 rows,
    the CTA's :func:`lane_slots` (the whole-K path reads it); ``pre``: past
    one row, the second unit's B tiles in LDS (:func:`ex1_prefetch`)."""
    lane = task // EX1_LANE_TASKS
    count = union[3]
    R: gl.constexpr = schedule.rows(mb.plan)
    SPLIT: gl.constexpr = schedule.has_stage(mb.plan, "exr")
    if not SPLIT:
        if R > 8:
            _ex1_whole(
                mb,
                task,
                a,
                tiles,
                pre,
                union,
                table,
                w13,
                w13s,
                stride_we,
                stride_se,
                stride_slin,
                stride_snb,
            )
        else:
            _ex1_items(
                mb,
                task,
                a,
                tiles,
                pre,
                union,
                w13,
                w13s,
                stride_we,
                stride_se,
                stride_slin,
                stride_snb,
            )
    elif R > 1:
        # Slot 1's B tiles landed in LDS during the A poll (ex1_prefetch), so
        # the wait is free; its scales load here, and slot 2's tiles go out
        # into registers before slot 0's product. Every CTA's waves see the
        # copies after the barrier.
        gl.amd.cdna4.async_copy.wait_group(0)
        gl.barrier()
        blk = (task // KSPLIT) % NB1
        ks = task % KSPLIT
        following = _slot_expert(union, lane + 2 * LANES)
        more = ex1_issue(
            task,
            True,
            following,
            w13,
            w13s,
            stride_we,
            stride_se,
            stride_slin,
            stride_snb,
        )
        _ex1_slot(mb, task, a, tiles, union, expert)
        if lane + LANES < count:
            # Slot 1's scales load after slot 0's product: not live across it.
            expert1 = _slot_expert(union, lane + LANES)
            second = _load_scales(
                w13s,
                expert1,
                stride_se,
                stride_slin,
                stride_snb,
                blk * BLOCK_N,
                ks * (K_SLICE // 128),
                K_SLICE // 128,
            )
            _ex1_slot(mb, task, a, _lds_b_tiles(pre, second), union, expert1)
        for i in range(lane + 2 * LANES, count, LANES):
            expert = following
            tiles = more
            following = _slot_expert(union, i + LANES)
            more = ex1_issue(
                task,
                True,
                following,
                w13,
                w13s,
                stride_we,
                stride_se,
                stride_slin,
                stride_snb,
            )
            _ex1_slot(mb, task, a, tiles, union, expert)
    else:
        # Each slot's loads go out before the previous slot's product. With
        # one row the loop never runs; it stays there too, since the backend
        # schedules the slot's code around it better than without it.
        following = _slot_expert(union, lane + LANES)
        more = ex1_issue(
            task,
            True,
            following,
            w13,
            w13s,
            stride_we,
            stride_se,
            stride_slin,
            stride_snb,
        )
        _ex1_slot(mb, task, a, tiles, union, expert)
        for i in range(lane + LANES, count, LANES):
            expert = following
            tiles = more
            following = _slot_expert(union, i + LANES)
            more = ex1_issue(
                task,
                True,
                following,
                w13,
                w13s,
                stride_we,
                stride_se,
                stride_slin,
                stride_snb,
            )
            _ex1_slot(mb, task, a, tiles, union, expert)
    mb.stamp(STAGE, trace.COMPUTED)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def ex2_issue(
    mb,
    task,
    active,
    expert,
    w2,
    w2s,
    stride_we,
    stride_se,
    stride_snb,
    STAGE: gl.constexpr,
):
    """Issue ex2 task ``task``'s w2 loads (column block) of expert
    ``expert``; nothing loads (and nothing stamps) when ``active`` is false;
    nothing loads when ``expert`` is -1. Every CTA calls it (Gluon cannot
    carry the tiles out of a branch); :func:`ex2_finish` uses them.

    Args:
        w2, w2s: The rank's preprocessed w2 bytes ``[256, 256, 4096]`` and
            scales, with their strides.
    """
    if active:
        mb.stamp(STAGE, trace.START)
    return _ex2_loads(task, active, expert, w2, w2s, stride_we, stride_se, stride_snb)


@gluon.jit
def _ex2_loads(task, active, expert, w2, w2s, stride_we, stride_se, stride_snb):
    """:func:`ex2_issue`'s loads, without the trace point: the B tiles of the
    slot's four K tiles of w2, columns ``128 n ..`` for CTA block ``n``. Each
    tile is ``(weights, scale words)``; :func:`_ex2_unpack_scales` takes the
    tile's scale bytes from the words.

    The weights are at :func:`_gluon_dot_preshuffled_w_offset`'s addresses:
    256 K of 128 columns are 16384 bytes, the next 256 K are ``NB2`` such
    blocks on. The task's columns are one aligned block, so only the column
    inside it enters the shuffle.

    In :func:`_cdna4_swizzled_mxfp4_scale_offset`'s layout the aligned word
    of scale column ``k`` holds columns ``n`` and ``n + 16`` (bytes 0 and 1)
    and the same two of ``k + 4``, the next K tile (bytes 2 and 3):
    one word load serves two K tiles (``pack_layer`` checks the
    alignment)."""
    gl.static_assert(INTER == 512 and BLOCK_N == 128, "two pairs of K tiles a block")
    layouts: gl.constexpr = _direct_mxfp4_mfma_layouts(
        M_DUP, BLOCK_N, 4, gl.num_warps()
    )
    dot_b: gl.constexpr = layouts[2]
    b_scale: gl.constexpr = layouts[4]
    bk = gl.arange(0, 64, gl.SliceLayout(1, dot_b))[:, None]
    bn = gl.arange(0, BLOCK_N, gl.SliceLayout(0, dot_b))[None, :]
    sn = gl.arange(0, BLOCK_N, gl.SliceLayout(1, b_scale))[:, None]
    sk = gl.arange(0, 4, gl.SliceLayout(0, b_scale))[None, :]
    on = active & (expert >= 0)
    expert = gl.maximum(expert, 0).to(gl.int64)
    blk = task % NB2
    w_off = expert * stride_we + blk * 16384
    # bk % 16 last: the compiler then sees 16 contiguous bytes a lane.
    w_off += (bn // 16) * 2048 + (bk // 16) * 256 + (bn % 16) * 16 + bk % 16
    s_off = expert * stride_se + (blk * (BLOCK_N // 32) + sn // 32) * stride_snb
    s_word = (s_off >> 2) + sn % 16 + sk * 16
    tiles = ()
    for i in gl.static_range(INTER // 128):
        b = gl.amd.cdna4.buffer_load(
            w2,
            (w_off + (i // 2) * (NB2 * 16384) + (i % 2) * 1024).to(gl.int32),
            mask=(bk >= 0) & on,
            cache=".cg",  # as _load_b
        )
        if i % 2 == 0:
            words = gl.amd.cdna4.buffer_load(
                w2s.to(gl.pointer_type(gl.uint32), bitcast=True),
                (s_word + (i // 2) * 64).to(gl.int32),
                mask=(sk >= 0) & on,
            )
        tiles += ((b, words),)
    return tiles


@gluon.jit
def _ex2_unpack_scales(loads):
    """The B tiles of :func:`_ex2_loads` with each K tile's scale bytes in
    place of the words: byte ``n // 16 % 2`` of a word is column ``n``'s, two
    bytes further on the same column's of the next K tile. Called at the
    product, not at the load: a shift there would wait for the scales."""
    b_scale: gl.constexpr = loads[0][1].type.layout
    sn = gl.arange(0, BLOCK_N, gl.SliceLayout(1, b_scale))[:, None]
    byte = sn // 16 % 2
    tiles = ()
    for i in gl.static_range(len(loads)):
        scales = (loads[i][1] >> (8 * byte + 16 * (i % 2))).to(gl.uint8)
        tiles += ((loads[i][0], scales),)
    return tiles


@gluon.jit
def _slot_rows(mb, picks, RP: gl.constexpr, layout: gl.constexpr):
    """``(row, pick, routed)`` ``[RP]`` in ``layout``: each row that picked
    the slot's expert with its pick; the other rows (and the rows past the
    launch's) stand in for the first routed row, so a poll of them reads
    pairs that are published."""
    R: gl.constexpr = schedule.rows(mb.plan)
    i = gl.arange(0, RP, layout)
    pick = gl.full([RP], -1, gl.int32, layout)
    first = gl.to_tensor(-1)
    first_pick = gl.to_tensor(-1)
    for r in gl.static_range(R - 1, -1, -1):
        pick = gl.where(i == r, picks[r], pick)
        first = gl.where(picks[r] >= 0, r, first)
        first_pick = gl.where(picks[r] >= 0, picks[r], first_pick)
    routed = pick >= 0
    return gl.where(routed, i, first), gl.where(routed, pick, first_pick), routed


@gluon.jit
def _words(x):
    """Bytes ``[M, 4 W]`` as little-endian int32 words ``[M, W]``."""
    M: gl.constexpr = x.shape[0]
    W: gl.constexpr = x.shape[1] // 4
    lo, hi = gl.split(gl.reshape(x.to(gl.int32), [M, W, 2, 2]))
    half = lo | (hi << 8)
    lo, hi = gl.split(half)
    return lo | (hi << 16)


@gluon.jit
def exr_stage(mb, task, union, STAGE: gl.constexpr):
    """Exr task ``task`` (slot lane, ex1 column block), with the K split
    only: for each slot of the lane, sum the 4 K quarters of the ex1
    partials of every row that picked the slot's expert, apply SwiGLU
    (``silu(gate) up``) and publish the block's 64 intermediate values a row
    in ``h1``: its two items' words, and one word holding both items' scale
    bytes (:func:`h1_words`). The 32 ex2 tasks of the lane then read 512
    values a row, not 4 partials of 1024 columns each, requantized to
    MXFP4."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    RP: gl.constexpr = triton.next_power_of_2(R)
    nw: gl.constexpr = gl.num_warps()
    H1W: gl.constexpr = h1_words(schedule.has_stage(mb.plan, "exr"))
    PARTS: gl.constexpr = schedule.stage_tasks(mb.plan, STAGE) // EXR_LANE_TASKS
    lane = task // (NB1 * PARTS)
    blk = task // PARTS % NB1
    first = lane + LANES * (task % PARTS)
    count = union[3]
    # [row, K quarter, column]: the K quarters in a lane's registers.
    pl: gl.constexpr = gl.BlockedLayout(
        [1, KSPLIT, 2], [1, 1, 64], [nw, 1, 1], [2, 1, 0]
    )
    rl: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, pl))
    ks = gl.arange(0, KSPLIT, gl.SliceLayout(0, gl.SliceLayout(2, pl)))[None, :, None]
    n = gl.arange(0, BLOCK_N, gl.SliceLayout(0, gl.SliceLayout(1, pl)))[None, None, :]
    for i in range(first, count, LANES * PARTS):
        expert = _slot_expert(union, i)
        picks = _row_picks(union, expert, R)
        row, pick, _ = _slot_rows(mb, picks, RP, rl)
        at = ((pick[:, None, None] * NB1 + blk) * KSPLIT + ks) * BLOCK_N + n
        (got,) = mb.poll_many(("p1",), (mb.row_offset(row[:, None, None]) + at,))
        if i == first:
            mb.stamp(STAGE, trace.READY)
        parts = got.to(gl.float32, bitcast=True)
        # The regular path's order: K quarter 0, then 1, ... (the whole-K
        # ex1 adds its quarters in this order too: _ex1_whole).
        acc = gl.zeros([RP, BLOCK_N], gl.float32, gl.SliceLayout(1, pl))
        for k in gl.static_range(KSPLIT):
            acc += gl.sum(gl.where(ks == k, parts, 0.0), axis=1)
        gate, up = gl.split(gl.reshape(acc, [RP, BLOCK_N // 2, 2]))
        inter = gate / (1.0 + gl.exp(-gate)) * up
        # The regular path's requantization: groups of 32 values, and the
        # block's 64 values are two whole groups.
        packed, scales = _mxfp4_quantize_tile(inter)
        words = _words(packed)
        wl: gl.constexpr = words.type.layout
        row, pick, routed = _slot_rows(mb, picks, RP, gl.SliceLayout(1, wl))
        w = gl.arange(0, BLOCK_N // 16, gl.SliceLayout(0, wl))[None, :]
        puts.put(
            mb,
            "h1",
            mb.row_offset(row[:, None])
            + pick[:, None] * H1W
            + blk * (BLOCK_N // 16)
            + w,
            words,
            mask=routed[:, None] & (w >= 0),
        )
        # The block's 2 items' scale bytes in one word, lowest first.
        pl2: gl.constexpr = gl.BlockedLayout([1, 2], [64, 1], [nw, 1], [1, 0])
        lo, hi = gl.split(gl.convert_layout(scales.to(gl.int32), pl2))
        sl: gl.constexpr = lo.type.layout
        row, pick, routed = _slot_rows(mb, picks, RP, sl)
        puts.put(
            mb,
            "h1",
            mb.row_offset(row) + pick * H1W + INTER // 8 + blk,
            lo | (hi << 8),
            mask=routed,
        )
    mb.stamp(STAGE, trace.COMPUTED)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _ex2_gather_lane(
    mb,
    union,
    slot_picks,
    lane,
    S: gl.constexpr,
    KEEP_PICKS: gl.constexpr,
    K0: gl.constexpr,
):
    """The polls of ex2 lane ``lane``'s first ``S`` slots in one round trip:
    each slot's MXFP4 intermediates in ``h1`` (from the lane's ex1 tasks past
    KSPLIT_ROWS rows, :func:`_ex1_epilogue`, else from exr) of every row that
    picked its expert, MFMA row ``r`` for row ``r``, into
    LDS. Returns the LDS (values ``[S 16, 256]`` and scales ``[S 16, 16]``
    bytes) for :func:`_ex2_compute`, a slot's 16 rows a slice.

    The picks of all ``S`` slots come from one reduction over the slot table
    (``union``), or past 8 rows from the CTA's table (``slot_picks``: the
    picks of :func:`lane_slots`, the same picks; up to 8 rows a placeholder).
    A slot past the lane's last polls slot ``lane``, except with whole K
    at 8 rows, where its wave skips the poll. At 8 rows a row
    without a pick polls row 0's pick 0 (:func:`_ex2_poll_indices_8`).
    At other widths it polls the slot's first routed row and masks the
    result to zero. Past 8 rows the scale polls' offsets and routed flags
    reach the scale layout as one signed value (up to 8 rows three
    conversions are faster). With ``KEEP_PICKS`` (past one row) it also
    returns those picks in LDS, ``int32 [S, 16]``: row ``k`` is the lane's
    ``k``-th slot (``lane + 8 k``, or :func:`_lane_slot`'s from 5 to 8 rows),
    column ``r`` row ``r``'s pick of its expert, or -1 (a row that did not
    pick it, a row past the launch's, or a slot past the lane's last).
    ``K0``: the first slot is the lane's ``K0``-th (past 8 rows,
    :func:`_ex2_tail_batch` gathers slots 8 .. 15)."""
    R: gl.constexpr = schedule.rows(mb.plan)
    RP: gl.constexpr = triton.next_power_of_2(R)
    nw: gl.constexpr = gl.num_warps()
    SPLIT: gl.constexpr = schedule.has_stage(mb.plan, "exr")
    H1W: gl.constexpr = h1_words(SPLIT)
    SW: gl.constexpr = H1W - INTER // 8  # scale words a row: a block's or an item's
    LONE_DEAL: gl.constexpr = _lone_deal_rows(mb.plan)
    XQ_GIVES: gl.constexpr = _xq_slot_rows(mb.plan)
    ids, owner, slot, count, table = union
    # [slot, pick, row]: a slot a wave, a pick a lane, the rows in registers.
    l3: gl.constexpr = gl.BlockedLayout([1, 1, RP], [1, 64, 1], [nw, 1, 1], [2, 1, 0])
    tl: gl.constexpr = gl.SliceLayout(1, l3)  # [slot, row]
    if R > 8:
        # The table's row k is slot lane + 8 k; past the lane's last slot it
        # holds -1, where the reduction below takes the lane's first slot
        # (whose words are published), so those rows take row 0's picks.
        gl.static_assert(RP == M_DUP, "past 8 rows the table has 16 row columns")
        flat: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
        tab = slot_picks.reinterpret(gl.int32, [M_DUP, M_DUP], flat)
        js = gl.arange(0, S, gl.SliceLayout(1, tl))[:, None]
        picks = gl.where(
            lane + (js + K0) * LANES < count,
            tab.slice(K0, S, dim=0).load(tl),
            tab.slice(0, 1, dim=0).load(tl),
        )
    else:
        pl: gl.constexpr = gl.SliceLayout(0, gl.SliceLayout(2, l3))
        j = gl.arange(0, S, gl.SliceLayout(1, gl.SliceLayout(2, l3)))[:, None, None]
        if K0 > 0:
            want = lane + (j + K0) * LANES
        else:
            want = _ex2_slot(lane, j, count, LONE_DEAL, XQ_GIVES)
        want = gl.where(want < count, want, lane)
        own = gl.convert_layout(owner, pl)[None, :, None]
        mine = gl.convert_layout(slot, pl)[None, :, None]
        t3 = gl.convert_layout(table, gl.SliceLayout(0, l3))[None, :, :]
        picks = gl.max(gl.where((own > 0) & (mine == want), t3, -1), axis=1)  # [S, RP]
    if KEEP_PICKS:
        ks = gl.arange(0, S, gl.SliceLayout(1, tl))[:, None]
        plain_p: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
        picks_smem = gl.allocate_shared_memory(gl.int32, [S, M_DUP], plain_p)
        if K0 > 0:
            valid = lane + (ks + K0) * LANES < count
        else:
            valid = _ex2_slot(lane, ks, count, LONE_DEAL, XQ_GIVES) < count
        picks_smem.slice(0, RP, dim=1).store(gl.where(valid, picks, -1))
        # MFMA rows past the launch's rows: no pick. A block's width must be a
        # power of two, so the columns go in blocks [RP, 2 RP), [2 RP, 4 RP),
        # ... up to M_DUP (one block at 8 rows, none at 16).
        fill: gl.constexpr = gl.BlockedLayout([1, 1], [1, 64], [nw, 1], [1, 0])
        for k in gl.static_range(4):  # at most log2(M_DUP) blocks
            # RP << k inline: a constexpr name cannot be reassigned per pass.
            if (RP << k) < M_DUP:
                picks_smem.slice(RP << k, RP << k, dim=1).store(
                    gl.full([S, RP << k], -1, gl.int32, fill)
                )
    r = gl.arange(0, RP, gl.SliceLayout(0, tl))[None, :]
    if R == 8:
        row, pick = _ex2_poll_indices_8(r, picks)
    else:
        routed = picks >= 0
        first = gl.min(gl.where(routed, r, RP), axis=1)[:, None]
        first_pick = gl.max(gl.where(r == first, picks, -1), axis=1)[:, None]
        row = gl.where(routed, r, first)
        pick = gl.where(routed, picks, first_pick)
    wl: gl.constexpr = gl.BlockedLayout([1, 1, 1], [1, 1, 64], [nw, 1, 1], [2, 1, 0])
    sl: gl.constexpr = gl.BlockedLayout(
        [1, 1, SW // 4], [1, 16, 4], [nw, 1, 1], [2, 1, 0]
    )
    v = gl.arange(0, INTER // 8, gl.SliceLayout(0, gl.SliceLayout(1, wl)))
    b = gl.arange(0, SW, gl.SliceLayout(0, gl.SliceLayout(1, sl)))
    row_w = gl.convert_layout(row, gl.SliceLayout(2, wl))[:, :, None]
    pick_w = gl.convert_layout(pick, gl.SliceLayout(2, wl))[:, :, None]
    if RP > 8:
        # The scale polls' offset and the routed flag reach the scale layout
        # as one value, its sign the flag: one layout conversion, not three.
        # Up to 8 rows the three conversions are faster.
        # Every slot has a routed row (count >= TOP_K >= LANES > lane), so
        # the offset is never negative.
        gl.static_assert(TOP_K >= LANES)
        off = mb.row_offset(row) + pick * H1W
        enc_s = gl.convert_layout(
            gl.where(routed, off, -off - 1), gl.SliceLayout(2, sl)
        )[:, :, None]
        got, sc = mb.poll_many(
            ("h1", "h1"),
            (
                mb.row_offset(row_w) + pick_w * H1W + v[None, None, :],
                (gl.where(enc_s >= 0, enc_s, -enc_s - 1) + INTER // 8)
                + b[None, None, :],
            ),
        )
        got = gl.where(
            gl.convert_layout(routed, gl.SliceLayout(2, wl))[:, :, None], got, 0
        )
        sc = gl.where(enc_s >= 0, sc, 0)
    else:
        row_s = gl.convert_layout(row, gl.SliceLayout(2, sl))[:, :, None]
        pick_s = gl.convert_layout(pick, gl.SliceLayout(2, sl))[:, :, None]
        indices = (
            mb.row_offset(row_w) + pick_w * H1W + v[None, None, :],
            mb.row_offset(row_s) + pick_s * H1W + INTER // 8 + b[None, None, :],
        )
        if R == 8 and not SPLIT:
            # Both layouts assign slot k to wave k. ex2_finish skips the
            # product of an absent slot, so no row reads that wave's LDS
            # slice. Use the same slot assignment, including the XQ move.
            gl.static_assert(S == nw and K0 == 0)
            thread = gl.arange(0, 64 * nw, mailbox.lane_layout(nw))
            slot_id = _ex2_slot(lane, thread // 64, count, LONE_DEAL, XQ_GIVES)
            got, sc = mb.poll_many_waves(
                ("h1", "h1"), indices, (slot_id < count).to(gl.int32)
            )
        else:
            got, sc = mb.poll_many(("h1", "h1"), indices)
        if R != 8:
            got = gl.where(
                gl.convert_layout(routed, gl.SliceLayout(2, wl))[:, :, None], got, 0
            )
            sc = gl.where(
                gl.convert_layout(routed, gl.SliceLayout(2, sl))[:, :, None], sc, 0
            )
    # The scale bytes packed 4 a word as the MFMA reads them: word w holds
    # items 4 w .. 4 w + 3, lowest byte first. With the K split a polled word
    # holds a block's two bytes; past it an item's one, paired first.
    if SPLIT:
        lo, hi = gl.split(gl.reshape(sc, [S, RP, INTER // 128, 2]))
    else:
        b0, b1 = gl.split(gl.reshape(sc, [S, RP, NB1, 2]))
        lo, hi = gl.split(gl.reshape(b0 | (b1 << 8), [S, RP, INTER // 128, 2]))
    # Row-major: the [slot, row, word] buffers are read back as [slot * 16 +
    # row, byte], a slot's 16 MFMA rows a slice. A ds_read_b128 phase reads
    # one 16-byte K column of 16 rows, which 256-byte rows put in the same 4
    # of LDS's 64 banks (16-way conflicts). The value rows' 16-byte columns
    # are swizzled by the row (column ^ row % RP), so RP rows take RP bank
    # groups: no conflict at 16 rows, 2-way at 8. The period is RP rows, as
    # the rows past the launch's are stored as slices of their own. The rows
    # stay 256 bytes: padding them held one more VGPR across the layer (VGPR
    # spills at 8 rows). The scale rows (16 bytes) are conflict-free as they are.
    plain3: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
    plain: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    rows3: gl.constexpr = gl.SwizzledSharedLayout(16, 1, RP, [2, 1, 0])
    p_smem = gl.allocate_shared_memory(gl.uint8, [S, M_DUP, INTER // 2], rows3)
    s_smem = gl.allocate_shared_memory(gl.uint8, [S, M_DUP, INTER // 32], plain3)
    p_words = p_smem.reinterpret(
        gl.int32, [S, M_DUP, INTER // 8], gl.SwizzledSharedLayout(4, 1, RP, [2, 1, 0])
    )
    s_words = s_smem.reinterpret(gl.int32, [S, M_DUP, INTER // 128], plain3)
    p_words.slice(0, RP, dim=1).store(got)
    s_words.slice(0, RP, dim=1).store(lo | (hi << 16))
    for k in gl.static_range(4):  # M_DUP = 16 rows
        if (RP << k) < M_DUP:
            p_words.slice(RP << k, RP << k, dim=1).store(
                gl.zeros([S, RP << k, INTER // 8], gl.int32, wl)
            )
            s_words.slice(RP << k, RP << k, dim=1).store(
                gl.zeros([S, RP << k, INTER // 128], gl.int32, sl)
            )
    gl.barrier()
    out = (
        p_smem.reinterpret(
            gl.uint8,
            [S * M_DUP, INTER // 2],
            gl.SwizzledSharedLayout(16, 1, RP, [1, 0]),
        ),
        s_smem.reinterpret(gl.uint8, [S * M_DUP, INTER // 32], plain),
    )
    if KEEP_PICKS:
        out += (picks_smem,)
    return out


@gluon.jit
def _ex2_gather_two(mb, prep):
    """:func:`_ex2_gather_lane` of a lane with at most two slots
    (:func:`_two_slots`), from the h1 offsets that :func:`_two_slot_prep`
    (``prep``) put in LDS. The offsets load straight into the poll's layouts.
    Those put the 8 warps on [slot, row] (2 x 4), so a thread polls 2 rows of
    one slot (8 in the S-slot gather)."""
    R: gl.constexpr = schedule.rows(mb.plan)
    RP: gl.constexpr = triton.next_power_of_2(R)
    nw: gl.constexpr = gl.num_warps()
    gl.static_assert(not schedule.has_stage(mb.plan, "exr"), "no K split here")
    gl.static_assert(2 * RP == M_DUP, "the rows past the launch's are one block")
    S: gl.constexpr = 2
    SW: gl.constexpr = h1_words(False) - INTER // 8  # an item's scale words a row
    _, off_smem = prep
    wl: gl.constexpr = gl.BlockedLayout(
        [1, 1, 1], [1, 1, 64], [2, nw // 2, 1], [2, 1, 0]
    )
    sl: gl.constexpr = gl.BlockedLayout(
        [1, 1, SW // 4], [1, 16, 4], [2, nw // 2, 1], [2, 1, 0]
    )
    v = gl.arange(0, INTER // 8, gl.SliceLayout(0, gl.SliceLayout(1, wl)))
    b = gl.arange(0, SW, gl.SliceLayout(0, gl.SliceLayout(1, sl)))
    off_w = off_smem.load(gl.SliceLayout(2, wl))[:, :, None]
    off_s = off_smem.load(gl.SliceLayout(2, sl))[:, :, None]
    got, sc = mb.poll_many(
        ("h1", "h1"),
        (off_w + v[None, None, :], off_s + INTER // 8 + b[None, None, :]),
    )
    # _ex2_gather_lane's scale pack (an item's byte a word, paired first) and
    # LDS layout (its comments give the reasons): the MFMA must read the same
    # bytes from both gathers.
    b0, b1 = gl.split(gl.reshape(sc, [S, RP, NB1, 2]))
    lo, hi = gl.split(gl.reshape(b0 | (b1 << 8), [S, RP, INTER // 128, 2]))
    plain3: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
    plain: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    rows3: gl.constexpr = gl.SwizzledSharedLayout(16, 1, RP, [2, 1, 0])
    p_smem = gl.allocate_shared_memory(gl.uint8, [S, M_DUP, INTER // 2], rows3)
    s_smem = gl.allocate_shared_memory(gl.uint8, [S, M_DUP, INTER // 32], plain3)
    p_words = p_smem.reinterpret(
        gl.int32, [S, M_DUP, INTER // 8], gl.SwizzledSharedLayout(4, 1, RP, [2, 1, 0])
    )
    s_words = s_smem.reinterpret(gl.int32, [S, M_DUP, INTER // 128], plain3)
    p_words.slice(0, RP, dim=1).store(got)
    s_words.slice(0, RP, dim=1).store(lo | (hi << 16))
    p_words.slice(RP, RP, dim=1).store(gl.zeros([S, RP, INTER // 8], gl.int32, wl))
    s_words.slice(RP, RP, dim=1).store(gl.zeros([S, RP, INTER // 128], gl.int32, sl))
    gl.barrier()
    return (
        p_smem.reinterpret(
            gl.uint8,
            [S * M_DUP, INTER // 2],
            gl.SwizzledSharedLayout(16, 1, RP, [1, 0]),
        ),
        s_smem.reinterpret(gl.uint8, [S * M_DUP, INTER // 32], plain),
    )


@gluon.jit
def _ex2_rz(mb, task):
    """At 8 rows the CTA's base of rz on the owner rank, for every slot of
    the CTA (:func:`_ex2_compute_picked`), computed after the gather so that
    it is not live across it; else None."""
    rz = None
    if schedule.rows(mb.plan) == 8:
        owner = ((task % NB2) * BLOCK_N) // OWNED_OUT
        rz = mb.zs_peer_words("rz", owner)
    return rz


@gluon.jit
def _ex2_compute_picked(mb, task, loads, a, picks_smem, RANK: gl.constexpr, rz):
    """:func:`_ex2_compute` past one row, with the slot's row picks from LDS
    (``picks_smem``, one slot of :func:`_ex2_gather_lane` or the two-slot
    gather). MFMA row ``r`` is row ``r``. At 8 rows ``rz`` is the CTA's
    base of rz on the owner rank, from :func:`_ex2_rz`."""
    loads = _ex2_unpack_scales(loads)
    blk = task % NB2
    p_smem, s_smem = a
    R: gl.constexpr = schedule.rows(mb.plan)
    if R == 8:
        # The store's index before the product, from the picks loaded
        # straight into the store layout (no relayout of the picks), and the
        # rz base from _ex2_rz: after the relayout's barrier only the words'
        # read, their encoding, the stores' addresses and the stores remain.
        # The same words go to the same places as below.
        gl.static_assert(zs_partials(R), "8 rows put zero-sentinel words")
        cl: gl.constexpr = gl.BlockedLayout(
            [1, 1], [1, 64], [gl.num_warps(), 1], [1, 0]
        )
        mm = gl.arange(0, R, gl.SliceLayout(1, cl))[:, None]
        p = gl.arange(0, BLOCK_N // 2, gl.SliceLayout(0, cl))[None, :]
        pick_of = picks_smem.slice(0, R, dim=1).permute([1, 0]).load(cl)
        col = (blk * BLOCK_N) % OWNED_OUT
        at = ((RANK * TOP_K + pick_of) * OWNED_OUT + col) // 2 + p
        index = mm * RZ_ROW_WORDS + at
        # A row with no pick gets word 0x20000000: byte offset 0x80000000 is
        # past the buffer's records, so the store drops it (the store's own
        # mask selects the same offset). With the select here, before the
        # product, the compare runs in the MFMAs' shadow and the store takes
        # no mask.
        index = gl.where(pick_of >= 0, index, 0x20000000)
        acc = _mma_rows(p_smem, s_smem, loads)
        # The index finishes in the MFMAs' shadow: the scheduler would
        # otherwise sink it past the relayout's barriers to the stores.
        gl.amd.hint.sched_barrier()
        out = gl.reshape(acc.to(gl.bfloat16), [M_DUP, BLOCK_N // 2, 2])
        word = gl.convert_layout(mx.pack_bf16_pairs(out), cl)
        # Each wave holds row w and its padding row w + 8. Only w has a pick.
        pair = gl.permute(gl.reshape(word, [2, R, BLOCK_N // 2]), [1, 2, 0])
        halves: gl.constexpr = gl.BlockedLayout(
            [1, 1, 2], [1, 64, 1], [gl.num_warps(), 1, 1], [2, 1, 0]
        )
        useful, _ = gl.split(gl.convert_layout(pair, halves))
        mb.store_zs_words(rz, index, gl.convert_layout(useful, cl))
    else:
        owner = (blk * BLOCK_N) // OWNED_OUT
        acc = _mma_rows(p_smem, s_smem, loads)
        out = gl.reshape(acc.to(gl.bfloat16), [M_DUP, BLOCK_N // 2, 2])
        word = mx.pack_bf16_pairs(out)
        rl: gl.constexpr = gl.BlockedLayout(
            [1, 1], [1, 64], [gl.num_warps(), 1], [1, 0]
        )
        col = (blk * BLOCK_N) % OWNED_OUT
        ZS: gl.constexpr = zs_partials(R)
        if R >= 8:
            # In the accumulator's layout adjacent lanes hold values two apart
            # (rz's 4-byte words 8 bytes apart, rr's 8-byte pairs 16 bytes
            # apart), so each remote store fills half of every segment it
            # touches. Here lane i holds value i of a row: one store writes a
            # row's 64 values contiguously (256 bytes of rz, 512 bytes of rr).
            # The same values go to the same addresses. Below 8 rows the put
            # keeps the accumulator's layout.
            cl: gl.constexpr = gl.BlockedLayout(
                [1, 1], [1, 64], [gl.num_warps(), 1], [1, 0]
            )
            word = gl.convert_layout(word, cl)
            mm = gl.arange(0, M_DUP, gl.SliceLayout(1, cl))[:, None]
            p = gl.arange(0, BLOCK_N // 2, gl.SliceLayout(0, cl))[None, :]
            pick_of = gl.convert_layout(
                gl.reshape(picks_smem.load(rl), [M_DUP]), gl.SliceLayout(1, cl)
            )[:, None]
        else:
            wl: gl.constexpr = word.type.layout
            mm = gl.arange(0, M_DUP, gl.SliceLayout(1, wl))[:, None]
            p = gl.arange(0, BLOCK_N // 2, gl.SliceLayout(0, wl))[None, :]
            pick_of = gl.convert_layout(
                gl.reshape(picks_smem.load(rl), [M_DUP]), gl.SliceLayout(1, wl)
            )[:, None]
        at = ((RANK * TOP_K + pick_of) * OWNED_OUT + col) // 2 + p
        if ZS:
            # Zero-sentinel words in rz (zs_partials): the same words at the
            # same places of row mm, no tag, no wait. None for MFMA rows
            # R .. RP - 1 (R not a power of two): they repeat row R - 1's
            # picks (ex1_route_slots), and no comb task reads or zeroes their
            # words, so a later launch of more rows would take them as its
            # own.
            RP: gl.constexpr = triton.next_power_of_2(R)
            if R == RP:
                mb.store_zs_peer(
                    "rz",
                    owner,
                    mm * RZ_ROW_WORDS + at,
                    word,
                    mask=(pick_of >= 0) & (p >= 0),
                )
            else:
                mb.store_zs_peer(
                    "rz",
                    owner,
                    mm * RZ_ROW_WORDS + at,
                    word,
                    mask=(pick_of >= 0) & (p >= 0) & (mm < R),
                )
        else:
            puts.put_peer(
                mb,
                "rr",
                owner,
                mb.row_offset(mm) + at,
                word,
                mask=(pick_of >= 0) & (p >= 0),
            )


@gluon.jit
def _ex2_compute(mb, task, loads, gathered, RANK: gl.constexpr):
    """One ex2 slot after :func:`_ex2_gather_lane` (one row): the MXFP4 intermediate times
    the slot's w2 ``loads``, the BF16 partials put to the owner rank."""
    R: gl.constexpr = schedule.rows(mb.plan)
    loads = _ex2_unpack_scales(loads)
    blk = task % NB2
    a, picks, order = gathered
    p_smem, s_smem = a
    owner = (blk * BLOCK_N) // OWNED_OUT
    acc = _mma_rows(p_smem, s_smem, loads)
    out = gl.reshape(acc.to(gl.bfloat16), [M_DUP, BLOCK_N // 2, 2])
    word = mx.pack_bf16_pairs(out)
    wl: gl.constexpr = word.type.layout
    mm = gl.arange(0, M_DUP, gl.SliceLayout(1, wl))[:, None]
    p = gl.arange(0, BLOCK_N // 2, gl.SliceLayout(0, wl))[None, :]
    # The row and pick of each MFMA row.
    row_of = gl.full([M_DUP, 1], 0, gl.int32, wl)
    pick_of = gl.full([M_DUP, 1], -1, gl.int32, wl)
    for r in gl.static_range(R):
        mine = (mm == order[r]) & (picks[r] >= 0)
        row_of = gl.where(mine, r, row_of)
        pick_of = gl.where(mine, picks[r], pick_of)
    col = (blk * BLOCK_N) % OWNED_OUT
    at = ((RANK * TOP_K + pick_of) * OWNED_OUT + col) // 2 + p
    puts.put_peer(
        mb,
        "rr",
        owner,
        mb.row_offset(row_of) + at,
        word,
        mask=(pick_of >= 0) & (p >= 0),
    )


@gluon.jit
def _ex2_tail_batch(
    mb,
    task,
    union,
    table,
    lane,
    count,
    w2,
    w2s,
    stride_we,
    stride_se,
    stride_snb,
    S: gl.constexpr,
    A: gl.constexpr,
    RANK: gl.constexpr,
):
    """:func:`ex2_finish`'s second batch past 8 rows: the lane's slots ``S`` ..
    ``2 S - 1`` as its first ``S``, from one gather (:func:`_ex2_gather_lane`
    with ``K0 = S``) and each slot's weights ``A`` slots ahead of its product."""
    tiles = ()
    for k in gl.static_range(A):
        tiles += (
            _ex2_loads(
                task,
                True,
                _ex2_tail_expert(table[0], S + k),
                w2,
                w2s,
                stride_we,
                stride_se,
                stride_snb,
            ),
        )
    p_smem, s_smem, picks_smem = _ex2_gather_lane(mb, union, table[1], lane, S, True, S)
    for k in gl.static_range(S):
        i = lane + (S + k) * LANES
        if k + A < S:
            tiles += (
                _ex2_loads(
                    task,
                    True,
                    _ex2_tail_expert(table[0], S + k + A),
                    w2,
                    w2s,
                    stride_we,
                    stride_se,
                    stride_snb,
                ),
            )
        if i < count:
            a = (
                p_smem.slice(k * M_DUP, M_DUP, dim=0),
                s_smem.slice(k * M_DUP, M_DUP, dim=0),
            )
            _ex2_compute_picked(
                mb, task, tiles[k], a, picks_smem.slice(k, 1, dim=0), RANK, None
            )


@gluon.jit
def ex2_finish(
    mb,
    task,
    loads,
    union,
    table,
    w2,
    w2s,
    stride_we,
    stride_se,
    stride_snb,
    RANK: gl.constexpr,
    STAGE: gl.constexpr,
    SCALAR_C2: gl.constexpr,
):
    """Ex2 task ``task`` after :func:`ex2_issue` (``loads``, of the lane's
    first slot, ``expert``) and :func:`slots` (``union``): the lane's first
    ``EX2_GATHER`` slots from one gather of their intermediates, the first
    ``EX2_AHEAD`` slots' weights issued before the gather and each later
    slot's that many slots ahead of its product; then (past 64 distinct
    experts, so past 8 rows) the lane's other slots, up to ``EX2_GATHER``
    more, in a second batch of the same form (:func:`_ex2_tail_batch`).

    A poll waits for every earlier load of its wave (``vmcnt`` counts in
    order): polled a slot at a time between the slots' weights, each slot
    would pay its weights' latency and a poll round trip, well past their
    stream at 8 rows. The unrolled slots carry no weights
    across a loop, whose copies would wait for the loads in flight.

    At :func:`_two_slot_rows` a lane with at most two slots
    (:func:`_two_slots`) runs those two alone (:func:`_ex2_two_slots`): no
    weights of slots it does not have, and its picks and h1 offsets come from
    :func:`_two_slot_prep`, computed while ex1 waited.

    ``table``: past 8 rows, the CTA's :func:`lane_slots`, which gives the
    slots' experts with one LDS load each; at :func:`_two_slot_rows`, the
    CTA's :func:`_two_slot_prep`."""
    R: gl.constexpr = schedule.rows(mb.plan)
    RP: gl.constexpr = triton.next_power_of_2(R)
    S: gl.constexpr = min(RP, EX2_GATHER)
    A: gl.constexpr = max(2, min(S, EX2_AHEAD))
    lane = task // NB2
    count = union[3]
    TABLE: gl.constexpr = R > 8
    LONE_DEAL: gl.constexpr = _lone_deal_rows(mb.plan)
    TWO_SLOT: gl.constexpr = _two_slot_rows(mb.plan)
    XQ_GIVES: gl.constexpr = _xq_slot_rows(mb.plan)
    # _lane_slot's XQ_GIVES moves no slot k below 3: the unrolled slots take it
    # from k = 3, so its values are live from there (fewer SGPR spills).
    # The weights of the first A slots go out before the gather; at
    # _two_slot_rows every lane issues slot 1's here and the lanes of more
    # slots the rest below.
    ahead = (loads,)
    for k in gl.static_range(1, 2 if TWO_SLOT else A):
        ahead += (
            _ex2_loads(
                task,
                True,
                (
                    lane_slot_expert(table[0], k)
                    if TABLE
                    else _slot_expert(
                        union, _ex2_slot(lane, k, count, LONE_DEAL, XQ_GIVES and k >= 3)
                    )
                ),
                w2,
                w2s,
                stride_we,
                stride_se,
                stride_snb,
            ),
        )
    if TWO_SLOT:
        # Two ifs, the two-slot lane's first: as one if / else the two-slot
        # code can follow a merge with the other branch's weight loads in
        # flight, and its first VGPR writes then wait for them.
        two = _two_slots(lane, count)
        if two:
            _ex2_two_slots(mb, task, lane, count, ahead, table, RANK, STAGE)
        more = not two
    else:
        more = True
    if more:
        # A new name: a runtime branch may not change the type of a tuple.
        tiles = ahead
        for k in gl.static_range(len(ahead), A):
            tiles += (
                _ex2_loads(
                    task,
                    True,
                    (
                        lane_slot_expert(table[0], k)
                        if TABLE
                        else _slot_expert(
                            union,
                            _ex2_slot(lane, k, count, LONE_DEAL, XQ_GIVES and k >= 3),
                        )
                    ),
                    w2,
                    w2s,
                    stride_we,
                    stride_se,
                    stride_snb,
                ),
            )
        if R > 1:
            # Past one row, each slot's row picks come from LDS (kept by the
            # gather from its one reduction): per slot, the R row scalars of
            # _row_picks were R cross-lane reductions.
            p_smem, s_smem, picks_smem = _ex2_gather_lane(
                mb, union, table[1], lane, S, True, 0
            )
        else:
            p_smem, s_smem = _ex2_gather_lane(mb, union, table[1], lane, S, False, 0)
        rz = _ex2_rz(mb, task)
        mb.stamp(STAGE, trace.READY)
        # Only rows that picked this expert publish their MFMA result.
        rows = ()
        for r in gl.static_range(R):
            rows += (r,)
        for k in gl.static_range(S):
            i = _ex2_slot(lane, k, count, LONE_DEAL, XQ_GIVES and k >= 3)
            if k + A < S:
                tiles += (
                    _ex2_loads(
                        task,
                        True,
                        (
                            lane_slot_expert(table[0], k + A)
                            if TABLE
                            else _slot_expert(
                                union,
                                _ex2_slot(lane, k + A, count, LONE_DEAL, XQ_GIVES),
                            )
                        ),
                        w2,
                        w2s,
                        stride_we,
                        stride_se,
                        stride_snb,
                    ),
                )
            if i < count:
                a = (
                    p_smem.slice(k * M_DUP, M_DUP, dim=0),
                    s_smem.slice(k * M_DUP, M_DUP, dim=0),
                )
                if R > 1:
                    _ex2_compute_picked(
                        mb, task, tiles[k], a, picks_smem.slice(k, 1, dim=0), RANK, rz
                    )
                else:
                    picks = _row_picks(union, _slot_expert(union, i), R)
                    _ex2_compute(mb, task, tiles[k], (a, picks, rows), RANK)
        if S < RP:
            # Past 64 distinct experts (more than S slots a lane, so past 8 rows):
            # the lane's slots S .. 2 S - 1 in a second batch, one gather of their
            # intermediates and the same A-ahead weights, instead of a poll round
            # trip and the weights' latency a slot. A lane has at most 2 S slots.
            gl.static_assert(
                TABLE and RP == 2 * S, "the tail batch serves slots S .. 2S-1"
            )
            # Past 64 slots up to PAST64_MAX a receiver's second batch is its rows by
            # role (_deal_past64): c2 reads them as rows of slots lane + 8 k. A
            # tail lane and lane 5 get lane + 64, so A's guard skips them. With
            # SCALAR_C2 (the kernel sets it on full layers) a scalar branch on the
            # count in an SGPR, as in _ex1_whole, skips this up to 64 slots. A
            # sliding layer keeps the select: there a branch changes its SGPR spills.
            c2 = count
            if not schedule.has_stage(mb.plan, "exr"):
                if SCALAR_C2:
                    cs = _wave_count(count)
                    if _past64_on(cs):
                        c2 = lane + _past64_rows(cs, lane, False) * LANES
                else:
                    c2 = gl.where(
                        _past64_on(count),
                        lane + _past64_rows(count, lane, False) * LANES,
                        count,
                    )
            if c2 > lane + S * LANES:
                _ex2_tail_batch(
                    mb,
                    task,
                    (union[0], union[1], union[2], c2, union[4]),
                    table,
                    lane,
                    c2,
                    w2,
                    w2s,
                    stride_we,
                    stride_se,
                    stride_snb,
                    S,
                    A,
                    RANK,
                )
    mb.stamp(STAGE, trace.COMPUTED)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _ex2_two_slots(
    mb, task, lane, count, tiles, prep, RANK: gl.constexpr, STAGE: gl.constexpr
):
    """:func:`ex2_finish` of a lane with at most two slots: one gather of
    both (:func:`_ex2_gather_two`), then each slot's product, its weights
    (``tiles``) issued before the gather. The same picks, A operand bytes,
    weights and product a slot as the S-slot path."""
    p_smem, s_smem = _ex2_gather_two(mb, prep)
    rz = _ex2_rz(mb, task)
    mb.stamp(STAGE, trace.READY)
    for k in gl.static_range(2):
        if _lane_slot(lane, k, count, False) < count:
            a = (
                p_smem.slice(k * M_DUP, M_DUP, dim=0),
                s_smem.slice(k * M_DUP, M_DUP, dim=0),
            )
            _ex2_compute_picked(
                mb, task, tiles[k], a, prep[0].slice(k, 1, dim=0), RANK, rz
            )


@gluon.constexpr_function
def _slots_bits_asm(outputs, inputs):
    """The same-id lane masks of 64 picks (8 rows of 8, ids 0 .. 255) from
    the ids' 8 bits: lane ``p`` holds pick ``p``'s id. For each bit, a
    ballot (v_cmp to VCC) gives the lanes whose id has it set, and a lane
    keeps the lanes whose bit is its own (``s & ~(ballot ^ m)``, ``m`` the
    lane's bit as 0 or -1; one v_bitop3 a half). After the 8 bits
    ``s_lo | s_hi << 32`` holds the lanes with the lane's id. The bits use
    VCC alone, no other SGPR. Also ``e = (1 << 8 row) - 1`` (64-bit), the
    lanes of earlier rows: v_lshl_add_u64 shifts by 0 to 4 only, so a
    v_lshlrev_b64 of 1 shifts, and the add (at shift 0) subtracts 1."""
    (s_lo,), (s_hi,), (e,), (m0,), (m1,), (t,) = outputs
    ((ident,),) = inputs
    m = (m0, m1)
    # e from t = 8 row (lane & 0x38): VALUs that fill wait states below.
    fill = [
        f"v_mbcnt_lo_u32_b32 {t}, -1, 0",
        f"v_mbcnt_hi_u32_b32 {t}, -1, {t}",
        f"v_and_b32 {t}, 0x38, {t}",
        f"v_lshlrev_b64 {e}, {t}, 1",
        f"v_lshl_add_u64 {e}, {e}, 0, -1",
    ]
    a = [f"v_bfe_i32 {m[0]}, {ident}, 0, 1"]
    for b in range(8):
        a += [f"v_cmp_ne_u32_e32 vcc, 0, {m[b % 2]}"]
        # CDNA4 ISA Table 11: a VALU write of VCC, then a VALU that reads it
        # as a constant, needs 2 wait states: the next bit's v_bfe and one
        # of e's VALUs, or an s_nop.
        if b < 7:
            a += [f"v_bfe_i32 {m[1 - b % 2]}, {ident}, {b + 1}, 1"]
            a += [fill.pop(0) if fill else "s_nop 0"]
        else:
            a += ["s_nop 1"]
        # Bit 0 starts the masks (-1 & ~(ballot ^ m)).
        lo, hi = (s_lo, s_hi) if b else (-1, -1)
        a += [
            f"v_bitop3_b32 {s_lo}, {lo}, vcc_lo, {m[b % 2]} bitop3:0x90",
            f"v_bitop3_b32 {s_hi}, {hi}, vcc_hi, {m[b % 2]} bitop3:0x90",
        ]
    return "\n".join(a)


@gluon.constexpr_function
def _slots_owner_asm(outputs, inputs):
    """:func:`slots` from :func:`_slots_bits_asm`'s masks, in 32-bit halves
    (``s`` the lanes with the lane's id, ``e`` the lanes of earlier rows): a
    pick owns its expert unless ``s & e`` has a lane; its slot is the owner
    picks below it (v_mbcnt of the owners' ballot) and the count all owner
    picks, as in :func:`_slots_asm`; its row ``r`` pick is the lowest set
    bit of byte ``r`` of ``s`` (v_ffbl; -1 if none). A row's picks are
    distinct, so a byte has at most one bit."""
    (owner,), (slot,), (count,), table = outputs
    (s_lo,), (s_hi,), (e_lo,), (e_hi,) = inputs
    ffbl = [
        f"v_ffbl_b32_sdwa {x}, {(s_lo, s_hi)[r // 4]} dst_sel:DWORD"
        f" dst_unused:UNUSED_PAD src0_sel:BYTE_{r % 4}"
        for r, x in enumerate(table)
    ]
    a = [
        f"v_and_b32 {owner}, {s_lo}, {e_lo}",
        f"v_and_or_b32 {owner}, {s_hi}, {e_hi}, {owner}",
        # The owner picks' ballot.
        f"v_cmp_eq_u32_e32 vcc, 0, {owner}",
    ]
    # CDNA4 ISA Table 11: a VALU write of VCC, then a VALU that reads it,
    # needs 2 wait states: two v_ffbl.
    a += ffbl[:2]
    a += [
        f"v_cndmask_b32_e64 {owner}, 0, 1, vcc",
        f"v_mbcnt_lo_u32_b32 {slot}, vcc_lo, 0",
        f"v_mbcnt_hi_u32_b32 {slot}, vcc_hi, {slot}",
    ]
    a += ffbl[2:]
    # An SALU last: the caller may read the last v_ffbl's VGPR with a
    # v_readlane, which needs a wait state after its VALU write.
    a += [f"s_bcnt1_i32_b64 {count}, vcc"]
    return "\n".join(a)


@gluon.jit
def _ballot_slots_bits(ids):
    """:func:`slots` of 64 picks (8 rows, ``ids`` a lane each, 0 .. 255) by
    same-id lane masks: :func:`_slots_bits_asm` builds each lane's mask from
    8 id-bit ballots, :func:`_slots_owner_asm` the owners, slots, count and
    row picks from it, where :func:`_ballot_slots` reads and compares all 64
    picks. Returns the same ``(ids, owner, slot, count, table)``."""
    NP: gl.constexpr = ids.shape[0]
    gl.static_assert(NP == 64, "a pick a lane of 8 rows")
    nw: gl.constexpr = gl.num_warps()
    wide: gl.constexpr = gl.distributed_type(gl.int64, [NP], ids.type.layout)
    tt: gl.constexpr = gl.distributed_type(
        gl.int32, [NP, 8], _table_lanes_layout(8, nw)
    )
    # asm: wave ballots and lane masks, as in _ballot_slots, which no
    # compiler-visible operation gives.
    s_lo, s_hi, e, _, _, _ = gl.inline_asm(
        _slots_bits_asm,
        ("=&v", "=&v", "=&v", "=&v", "=&v", "=&v", "v,~{vcc}"),
        [ids],
        [ids.type, ids.type, wide, ids.type, ids.type, ids.type],
        is_pure=True,
    )
    # A 64-bit asm operand has no halves to name: e's halves are its two
    # registers (no instruction).
    out = gl.inline_asm(
        _slots_owner_asm,
        ("=&v", "=&v", "=&s", "=&v", "v", "v", "v", "v,~{vcc},~{scc}"),
        [s_lo, s_hi, e.to(gl.int32), (e >> 32).to(gl.int32)],
        [ids.type, ids.type, gl.int32, tt],
        is_pure=True,
    )
    return ids, out[0], out[1], out[2], out[3]


@gluon.constexpr_function
def _slot_expert_asm(outputs, inputs):
    """Slot ``i``'s expert from the picks' keys ``owner * 128 + slot``: the
    ballot of the lanes whose key is ``i + 128`` holds the owner pick of
    slot ``i`` alone (a non-owner's key is below 64, an owner's 128 or more,
    so an ``i`` of -64 or more matches no non-owner); s_ff1 finds its lane
    and v_readlane reads its id. With no lane (``i`` past the last slot)
    -1. VCC holds the scratch, and ``e`` is written once every input is
    read, so it may take ``i``'s SGPR."""
    ((e,),) = outputs
    (i,), (key,), (ident,) = inputs
    return "\n".join(
        [
            f"s_add_u32 vcc_lo, {i}, 128",
            f"v_cmp_eq_u32_e32 vcc, vcc_lo, {key}",
            # VALU -> SALU is interlocked. s_ff1 leaves SCC.
            "s_cmp_lg_u64 vcc, 0",
            "s_ff1_i32_b64 vcc_lo, vcc",
            # CDNA4 ISA Table 11: a lane select 4 wait states after a VALU
            # write of it. s_ff1 rewrites vcc_lo, but count from v_cmp's
            # write of VCC: s_cmp, s_ff1 and the s_nop. A VGPR read 1 wait
            # state after its VALU write: ident's write is before the block.
            "s_nop 1",
            f"v_readlane_b32 {e}, {ident}, vcc_lo",
            # An SALU last: the caller's loads read e, and a VMEM read of a
            # VALU-written SGPR needs 5 wait states.
            f"s_cselect_b32 {e}, {e}, -1",
        ]
    )


@gluon.jit
def _slot_expert_ballot(union, i):
    """:func:`_slot_expert` of a :func:`_ballot_slots_bits` union (8 rows)
    by a ballot and a lane read (:func:`_slot_expert_asm`), not a max across
    the wave: the expert of slot ``i`` (a scalar, -64 or more), or -1 past
    the last slot."""
    ids, owner, slot, _, _ = union
    mine = gl.convert_layout(ids, owner.type.layout)
    # asm: a ballot, s_ff1 and v_readlane, which no compiler-visible
    # operation gives.
    return gl.inline_asm(
        _slot_expert_asm,
        ("=s", "s", "v", "v,~{vcc},~{scc}"),
        [i, owner * 128 + slot, mine],
        gl.int32,
        is_pure=True,
    )
