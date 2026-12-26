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

"""An index source's top-k selection in its decode attention front.

An index source's top-k selection in its attention front, after the
indexer's query (``front.py``'s iqb and iqw), as TokenSpeed's gfx950 decode
path selects (``index_topk``: the CSA2 scorer, the radix select and, for the
candidate source, the block select; then ``global_slots``):

* isc, ``rows x S`` tasks: every S-th 512-key chunk of a row's scored keys
  (the visible rows of a Full source, the candidate blocks' rows of a
  Reindex source): each key's score, the head weights' sum of the ReLU of
  the MXFP4 query-key products, to the row's logits (-inf where no key).
* isl, ``rows x C`` tasks: the top 512 of a C-th of a row's logits (the
  radix select), as candidates of the row's final select: their logits and
  logical rows.
* ibm, ``rows x C`` tasks (the candidate source): the maxima of a C-th of
  the row's 8-row blocks, the newest finite block forced in.
* ibs, a task a row (the candidate source): the row's best blocks (the
  radix select), position-sorted: the Reindex sources' candidates.
* imr, a task a row: the top 512 of the chunks' candidates, position-sorted,
  and their global cache slots.

Handoffs through global memory are stored write-through and loaded past the
caches (``mailbox.py``), under a flag a task.
"""

from __future__ import annotations

from tokenspeed_kernel_amd import _extern
from tokenspeed_kernel_amd._triton import aggregate, gl, gluon, tl, triton
from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import indexer
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage, placement

cdna4 = gl.amd.cdna4

TOPK = gl.constexpr(512)
HEADS = gl.constexpr(32)  # the indexer's heads
GROUP = gl.constexpr(16)  # heads of an MFMA
PACKED = gl.constexpr(64)  # bytes of a head's MXFP4 query or of a key
SCALES = gl.constexpr(4)  # UE8M0 exponents of a head or key
BLOCK_N = gl.constexpr(512)  # keys of a score step: 64 a warp
CHUNK = gl.constexpr(512)  # keys of a score task's chunk
PAGE_TILES = gl.constexpr(128)  # tiles of an isc task whose pages load at once
PAGE = gl.constexpr(64)  # rows of an index cache page
BLOCK_ROWS = gl.constexpr(8)  # rows of a candidate block
# A KV source's keys the launch's compressor may write: the last of a row's
# visible rows. isc scores them past the caches after the compressor, the
# rest through the caches before it.
FRESH_KEYS = gl.constexpr(64)
# The query's tasks: iqb's 128, then iqw's 32 (``front.py``).
QUERY_TASKS = gl.constexpr(160)
# isl selects a chunk of at most this many columns in registers.
ISL_COLUMNS = gl.constexpr(8192)
# isl tasks a Reindex row (its candidates' 16K rows as four 4096-column
# chunks): imr merges their picks.
REINDEX_CHUNKS = 4
# ibs selects a row of at most this many blocks in registers.
IBS_BLOCKS = gl.constexpr(16384)
MAX_SPLITS = 256


def splits(rows: int) -> int:
    """isc tasks a row: about the grid's CTAs over the rows, at least 8."""
    return max(8, MAX_SPLITS // triton.next_power_of_2(rows))


def chunks(rows: int) -> int:
    """isl and ibm tasks a row (the final select takes 512 picks a chunk)."""
    return min(16, max(8, MAX_SPLITS // triton.next_power_of_2(rows)))


@gluon.constexpr_function
def split_owners(rows: int, chain: int, world: int) -> int:
    """Ranks that split a selection: every rank below the count selects the
    runs ``q`` of ``q % owners == rank`` (:func:`split_run`) and writes their
    outputs to every rank. All ranks from as many requests as ranks, when
    they divide the requests, or past 8 rows from fewer requests than ranks
    whose rows split into a run a rank; up to 8 rows from fewer requests
    than ranks the most ranks whose runs split the rows and a request (6
    rows at TP4: 3 ranks of 2 rows; the rest select nothing); else 1 (each
    rank selects every row)."""
    requests = rows // chain
    if world > 1 and requests >= world and requests % world == 0:
        return world
    if world > 1 and 8 < rows and requests < world and rows % world == 0:
        if chain % (rows // world) == 0:
            return world
    if world > 1 and rows <= 8 and requests < world:
        for owners in range(world, 1, -1):
            if rows % owners == 0 and chain % (rows // owners) == 0:
                return owners
    return 1


@gluon.constexpr_function
def split_run(rows: int, chain: int, owners: int) -> int:
    """Rows of a run of a split selection: a request's (its chain), or with
    fewer requests than owners an owner's share of them."""
    return min(chain, rows // owners)


@gluon.constexpr_function
def selects(plan, rank):
    p = plan.plan
    if not p.has_stage("imr"):
        return True
    owners = p.rows // p.stage("imr").tasks
    return owners == 1 or int(rank) < owners


@gluon.constexpr_function
def may_split(plan):
    """Whether a selection of ``plan``'s rows may come from peer ranks
    (:func:`split_owners`): its readers load it past the caches."""
    p = plan.plan
    return split_owners(p.rows, p.chain, p.world) > 1


def regions() -> tuple[tuple[str, int], ...]:
    return (
        ("iqf", int(QUERY_TASKS)),  # a flag a query task (row 0's)
        ("scf", MAX_SPLITS),  # a flag an isc task of the row
        ("slf", 32),  # a flag an isl task of the row
        ("bmf", 32),  # a flag an ibm task of the row
        ("imf", 1),  # a flag a row: its selection and global slots
    )


def stages(
    bases: dict[str, int],
    rows: int,
    produce: bool,
    fresh: bool,
    group: int,
    reindex: bool,
    owners: int,
    skip: tuple[int, int] | None = None,
) -> tuple[Stage, ...]:
    """Return the selection's stages.

    The selection's stages; isc scores ``group`` rows (a request's,
    sharing their keys) a task. A Reindex source's isl selects
    :data:`REINDEX_CHUNKS` chunks of its candidates' scores a row. With
    ``owners`` > 1 (:func:`split_owners`) a rank's stages serve its
    requests' rows only. With ``skip`` (base, count), isc runs on the CTAs
    past those (busy with the compressor's writes first) only, when that
    keeps nine tenths of its splits.
    """
    rows //= owners
    names = ("isc", "isl", "imr")
    names += ("ibm", "ibs") if produce else ()
    at = dict(zip(names, placement({n: bases[n] for n in names}, names)))
    s, c = splits(rows // group), REINDEX_CHUNKS if reindex else chunks(rows)
    isc_base = at["isc"]
    if skip is not None and 10 * ((MAX_SPLITS - skip[1]) // (rows // group)) >= 9 * s:
        s = (MAX_SPLITS - skip[1]) // (rows // group)
        isc_base = (skip[0] + skip[1]) % MAX_SPLITS
    out = (
        Stage(
            "isc",
            rows // group * s,
            isc_base,
            reads=("iqf", "cwf") if fresh else ("iqf",),
            writes=("scf",),
        ),
    )
    out += (Stage("isl", rows * c, at["isl"], reads=("scf",), writes=("slf",)),)
    if produce:
        out += (
            Stage("ibm", rows * c, at["ibm"], reads=("scf",), writes=("bmf",)),
            Stage("ibs", rows, at["ibs"], reads=("bmf",)),
        )
    return out + (Stage("imr", rows, at["imr"], reads=("slf",), writes=("imf",)),)


@gluon.jit
def load_cv(ptr, offsets, mask=None, other=None):
    """Load ``ptr[offsets]`` past the caches.

    ``ptr[offsets]`` past the caches (a buffer load: a plain load's
    ``.cv`` is volatile, one element at a time).
    """
    return cdna4.buffer_load(
        ptr, offsets.to(gl.int32), mask=mask, other=other, cache=".cv"
    )


@gluon.jit
def _uniform64(x):
    """Wave-uniform int64 ``x`` in SGPRs: a buffer load based on it needs
    no waterfall loop (a reduction's result is not known uniform)."""
    lo = gl.inline_asm(
        "v_readfirstlane_b32 $0, $1",
        ("=s", "v"),
        [x.to(gl.int32)],
        gl.int32,
        is_pure=True,
    )
    hi = gl.inline_asm(
        "v_readfirstlane_b32 $0, $1",
        ("=s", "v"),
        [(x >> 32).to(gl.int32)],
        gl.int32,
        is_pure=True,
    )
    return (hi.to(gl.int64) << 32) | (lo.to(gl.int64) & 0xFFFFFFFF)


@gluon.jit
def store_wt(ptr, offsets, values, mask=None):
    """``ptr[offsets] = values``, written through (a buffer store)."""
    cdna4.buffer_store(values, ptr, offsets.to(gl.int32), mask=mask, cache=".wt")


@gluon.jit
def wait_rows(mb, R: gl.constexpr):
    """Wait for every row's compressor task to write its rows.

    Wait until every row's compressor task (``compress.py``'s cwr) has
    written its rows.
    """
    lanes: gl.constexpr = mailbox.lane_layout(gl.num_warps())
    r = gl.minimum(gl.arange(0, 64 * gl.num_warps(), lanes), R - 1)
    mb.poll_flags("cwf", mb.row_offset(r))
    gl.barrier()


@aggregate
class SelectOps:
    q: gl.tensor  # uint8 [R, 32, 64] the packed query (front's iqb)
    q_scales: gl.tensor  # uint8 [R, 32, 4] its exponents
    weights: gl.tensor  # FP32 [R, 32] the head weights (front's iqw)
    cache: gl.tensor  # uint8 [pages, 64 x 68] the owner's MXFP4 index keys
    page_stride: gl.tensor | gl.constexpr  # bytes between the cache's pages
    num_pages: gl.tensor | gl.constexpr
    table: gl.tensor  # int32 [R, table_width] a row's index cache pages (-1 none)
    table_stride: gl.tensor | gl.constexpr
    table_width: gl.tensor | gl.constexpr
    visible: gl.tensor  # int32 [R] a row's visible index rows
    candidates: gl.tensor  # int32 [R, CAND] a Reindex row's candidate blocks
    cand_stride: gl.tensor | gl.constexpr
    logits: gl.tensor  # FP32 [R, width] scratch
    width: gl.tensor | gl.constexpr  # logits columns (Full: table_width x 64)
    picks: gl.tensor  # FP32 [R, C x 512] scratch: the chunks' picks' logits
    ids: gl.tensor  # int32 [R, C x 512] scratch: their logical rows
    floors: gl.tensor  # FP32 [R, C] scratch: a full chunk's least pick, else -inf
    local: gl.tensor  # int32 [R x C, TOPK_B] scratch: a chunk's picks
    local_lens: gl.tensor  # int32 [R x C]
    rows_out: gl.tensor  # int32 [R, 512] the selected logical rows
    lens_out: gl.tensor  # int32 [R]
    slots_out: gl.tensor  # int32 [R, 512] their global cache slots
    positions: gl.tensor  # int64 [R]
    requests: gl.tensor  # int [R]
    slot_table: gl.tensor  # int32 [requests, pages] the owner's block table
    slot_table_stride: gl.tensor | gl.constexpr
    slot_table_rows: gl.tensor | gl.constexpr
    slot_table_cols: gl.tensor | gl.constexpr
    slot_pages: gl.tensor | gl.constexpr  # the owner's cache pages
    block_max: gl.tensor  # FP32 [R, width / 8] scratch (the candidate source)
    block_count: gl.tensor  # int32 [R] scratch
    blocks_out: gl.tensor  # int32 [R, cand_capacity] the selected blocks
    block_lens: gl.tensor  # int32 [R]
    cand_capacity: gl.tensor | gl.constexpr
    CAND: gl.constexpr  # candidate blocks of a Reindex row, else -1 (Full)
    RATIO: gl.constexpr  # raw tokens a global cache row


@gluon.constexpr_function
def _layouts(num_warps):
    """Return the scores' layouts.

    The scores' layouts: keys (MFMA rows, over the warps) times heads
    (columns), so a lane holds 4 heads of a key and the head sum stays
    mostly in the lane. Returns the scores', the query's, the keys', the
    query exponents' and the key exponents' layouts.
    """
    mfma = cdna4.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 128],
        transposed=True,
        warps_per_cta=[num_warps, 1],
    )
    keys = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=16)
    query = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=16)
    key_scale = cdna4.get_mfma_scale_layout(keys, [BLOCK_N, SCALES])
    query_scale = cdna4.get_mfma_scale_layout(query, [GROUP, SCALES])
    return mfma, query, keys, query_scale, key_scale


@gluon.jit
def _query_raw(ops, row, base: gl.constexpr):
    """Load 16 heads of a row's index query.

    Heads ``base ..`` (16) of row ``row``'s query, past the caches, in
    16-byte vectors: E2M1 values (``[64, 16]``: a head a column),
    exponents and head weights.
    """
    NW: gl.constexpr = gl.num_warps()
    vl: gl.constexpr = gl.BlockedLayout([16, 1], [4, 16], [1, NW], [0, 1])
    dims = gl.arange(0, PACKED, layout=gl.SliceLayout(1, vl))[:, None]
    heads = gl.arange(0, GROUP, layout=gl.SliceLayout(0, vl))[None, :]
    values = load_cv(ops.q + (row * HEADS + base) * PACKED, heads * PACKED + dims)
    sl: gl.constexpr = gl.BlockedLayout([1, 4], [16, 4], [1, NW], [1, 0])
    sh = gl.arange(0, GROUP, layout=gl.SliceLayout(1, sl))[:, None]
    sg = gl.arange(0, SCALES, layout=gl.SliceLayout(0, sl))[None, :]
    scales = load_cv(ops.q_scales + (row * HEADS + base) * SCALES, sh * SCALES + sg)
    wl: gl.constexpr = gl.BlockedLayout([1, 1], [1, 64], [1, NW], [1, 0])
    weights = load_cv(
        ops.weights + row * HEADS + base,
        gl.arange(0, GROUP, layout=gl.SliceLayout(0, wl))[None, :],
    )
    return values, scales, weights  # weights [1, 16]


@gluon.jit
def _query_group(ops, row, base: gl.constexpr, mfma, ql, qsl):
    """:func:`_query_raw` in the MFMA layouts."""
    values, scales, weights = _query_raw(ops, row, base)
    return (
        gl.convert_layout(values, ql),
        gl.convert_layout(scales, qsl),
        _weights_layout(weights, mfma),
    )


@gluon.jit
def _weights_layout(weights, mfma: gl.constexpr):
    """``[1, 16]`` head weights as the scores' head vector."""
    return gl.convert_layout(gl.reshape(weights, [GROUP]), gl.SliceLayout(0, mfma))


@gluon.jit
def _tile_rows(ops, row, start, end, vis, kl):
    """The cache byte offsets of a row's 512 scored keys from ``start``.

    Returns the int64 offsets of keys ``start ..`` of row ``row``'s scored
    keys (their values, their exponents) and which are live, in the keys'
    layout of the MFMA operand (one table lookup a key)."""
    cols = start + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, kl))
    pages, page_rows, valid = indexer._csa2_page_rows(
        cols,
        cols < end,
        ops.table + row * ops.table_stride,
        ops.candidates,
        row,
        0,
        ops.cand_stride,
        ops.num_pages,
        vis,
        PAGE,
        ops.table_width,
        ops.CAND,
    )
    base = pages * ops.page_stride
    return (
        base + page_rows.to(gl.int64) * PACKED,
        base + PAGE * PACKED + page_rows.to(gl.int64) * SCALES,
        valid,
    )


@gluon.jit
def _tile_load(ops, rows, mfma, kl, ksl, CACHE: gl.constexpr):
    """The MXFP4 values and exponents of :func:`_tile_rows`'s keys.

    Returns the keys' values (``[512, 64]``) and exponents, and which are
    live (in the score layout). With ``CACHE`` (past the caches) the buffer
    loads take int32 offsets from a 64-bit base, the tile's lowest live
    byte; a tile whose live bytes span 2 GiB or more (its pages far apart)
    loads them with volatile global loads, element by element."""
    key_at, scale_at, valid = rows
    dims = gl.arange(0, PACKED, layout=gl.SliceLayout(0, kl))[None, :]
    at = key_at[:, None] + dims
    sl: gl.constexpr = gl.SliceLayout(1, ksl)
    sat = (
        gl.convert_layout(scale_at, sl)[:, None]
        + gl.arange(0, SCALES, layout=gl.SliceLayout(0, ksl))[None, :]
    )
    svalid = gl.convert_layout(valid, sl)[:, None]
    if CACHE == "":
        key = gl.load(ops.cache + at, mask=valid[:, None], other=0)
        key_scales = gl.load(ops.cache + sat, mask=svalid, other=127)
    else:
        # A page's exponents follow its values: the span ends at the last
        # live key's exponents.
        hi = gl.max(gl.where(valid, scale_at + SCALES, 0), axis=0)
        lo = _uniform64(gl.minimum(gl.min(gl.where(valid, key_at, hi), axis=0), hi))
        lo = gl.multiple_of(lo, 64)
        if hi - lo <= 2**31 - 1:
            # Keys are 64 bytes apart (pages too), exponents 4: vector loads.
            ko = gl.multiple_of((key_at - lo).to(gl.int32), 64)[:, None] + dims
            so = gl.multiple_of((gl.convert_layout(scale_at, sl) - lo).to(gl.int32), 4)
            so = (
                so[:, None]
                + gl.arange(0, SCALES, layout=gl.SliceLayout(0, ksl))[None, :]
            )
            key = load_cv(ops.cache + lo, ko, mask=valid[:, None], other=0)
            key_scales = load_cv(ops.cache + lo, so, mask=svalid, other=127)
        else:
            key = gl.load(ops.cache + at, mask=valid[:, None], other=0, volatile=True)
            key_scales = gl.load(ops.cache + sat, mask=svalid, other=127, volatile=True)
    return key, key_scales, gl.convert_layout(valid, gl.SliceLayout(1, mfma))


@gluon.jit
def _fresh_load(ops, rows, mfma, kl, ksl):
    """:func:`_tile_load` past the caches of a row's fresh keys (at most
    ``FRESH_KEYS``: two pages). Each page's keys load with int32 offsets
    from its own lowest byte (a page's exponents follow its values), so
    pages far apart need no element-by-element loads."""
    key_at, scale_at, valid = rows
    dims = gl.arange(0, PACKED, layout=gl.SliceLayout(0, kl))[None, :]
    sl: gl.constexpr = gl.SliceLayout(1, ksl)
    far = gl.max(gl.where(valid, key_at, 0), axis=0)
    lo1 = gl.multiple_of(_uniform64(gl.min(gl.where(valid, key_at, far), axis=0)), 64)
    in1 = valid & (key_at >= lo1) & (key_at < lo1 + PAGE * (PACKED + SCALES))
    in2 = valid & ~in1
    lo2 = gl.multiple_of(_uniform64(gl.min(gl.where(in2, key_at, far), axis=0)), 64)
    s1 = gl.convert_layout(in1, sl)[:, None]
    s2 = gl.convert_layout(in2, sl)[:, None]
    # Keys are 64 bytes apart (pages too), exponents 4: vector loads.
    sj = gl.arange(0, SCALES, layout=gl.SliceLayout(0, ksl))[None, :]
    ss = gl.convert_layout(scale_at, sl)
    k1 = load_cv(
        ops.cache + lo1,
        gl.multiple_of((key_at - lo1).to(gl.int32), 64)[:, None] + dims,
        mask=in1[:, None],
        other=0,
    )
    e1 = load_cv(
        ops.cache + lo1,
        gl.multiple_of((ss - lo1).to(gl.int32), 4)[:, None] + sj,
        mask=s1,
        other=127,
    )
    k2 = load_cv(
        ops.cache + lo2,
        gl.multiple_of((key_at - lo2).to(gl.int32), 64)[:, None] + dims,
        mask=in2[:, None],
        other=0,
    )
    e2 = load_cv(
        ops.cache + lo2,
        gl.multiple_of((ss - lo2).to(gl.int32), 4)[:, None] + sj,
        mask=s2,
        other=127,
    )
    key = gl.where(in2[:, None], k2, k1)
    key_scales = gl.where(s2, e2, e1)
    return key, key_scales, gl.convert_layout(valid, gl.SliceLayout(1, mfma))


@gluon.jit
def _tile_keys(ops, row, start, end, vis, mfma, kl, ksl, CACHE: gl.constexpr):
    """Load 512 of a row's scored keys.

    Keys ``start ..`` (512) of row ``row``'s scored keys: their MXFP4
    values and exponents, and which are live (in the score layout).
    """
    return _tile_load(
        ops, _tile_rows(ops, row, start, end, vis, kl), mfma, kl, ksl, CACHE
    )


@gluon.jit
def _score(q0, s0, w0, q1, s1, w1, key, key_scales, mfma: gl.constexpr):
    """Score a key tile against two head groups.

    ``_qtile_score``: the head weights' sum of the ReLU of the products
    (``[512 keys, 16 heads]`` products a head group).
    """
    zero = gl.zeros([BLOCK_N, GROUP], gl.float32, mfma)
    h0 = cdna4.mfma_scaled(
        a=key,
        a_scale=key_scales,
        a_format="e2m1",
        b=q0,
        b_scale=s0,
        b_format="e2m1",
        acc=zero,
    )
    h0 = gl.maximum(h0, 0.0, propagate_nan=tl.PropagateNan.ALL)
    h1 = cdna4.mfma_scaled(
        a=key,
        a_scale=key_scales,
        a_format="e2m1",
        b=q1,
        b_scale=s1,
        b_format="e2m1",
        acc=zero,
    )
    h1 = gl.maximum(h1, 0.0, propagate_nan=tl.PropagateNan.ALL)
    return gl.sum(h0 * w0[None, :] + h1 * w1[None, :], axis=1)


@gluon.jit
def _own_row(mb, local, RANK: gl.constexpr):
    """The row of this rank's index row ``local``: its requests' rows, the
    requests of ``q % owners == RANK`` (all rows without a split)."""
    OWNERS: gl.constexpr = schedule.rows(mb.plan) // schedule.stage_tasks(
        mb.plan, "imr"
    )
    CH: gl.constexpr = run_rows(mb.plan)
    if OWNERS > 1:
        local = ((local // CH) * OWNERS + RANK) * CH + local % CH
    return local


@gluon.jit
def _visible(ops, row):
    return gl.minimum(gl.maximum(gl.load(ops.visible + row), 0), ops.table_width * PAGE)


@gluon.jit
def _scored(ops, vis):
    """Return a row's scored columns.

    A row's scored columns: a Reindex row's candidates' rows; a Full
    row's visible rows to the end of their last 8-row block (the block
    select reads whole blocks).
    """
    if ops.CAND >= 0:
        end = ops.CAND * BLOCK_ROWS
    else:
        end = (vis + BLOCK_ROWS - 1) // BLOCK_ROWS * BLOCK_ROWS
    return gl.minimum(end, ops.width)


@gluon.constexpr_function
def group_rows(plan, cand):
    """Return the rows an isc task scores.

    Rows an isc task scores: a run's (:func:`split_run`: a request's,
    or its owner's share of it) for a Full source, whose rows read the same
    keys; one for a Reindex source.
    """
    return 1 if cand >= 0 else run_rows(plan)


@gluon.constexpr_function
def run_rows(plan):
    """Rows of a run of ``plan``'s selection (:func:`split_run`)."""
    p = plan.plan
    return split_run(p.rows, p.chain, p.rows // schedule._stage_tasks(plan, "imr"))


@gluon.jit
def _load_pages(ops, row, first, S, t0, pages_smem):
    """Load the cache pages of a Full row's isc tiles into LDS.

    The pages of tiles ``t0 ..`` (``PAGE_TILES`` of them; tile ``t`` the 512
    keys from ``first + t S 512``) go to ``pages_smem``: entry ``8 (t - t0)
    + p`` the page of its keys ``64 p ..`` (-1 past the table)."""
    NW: gl.constexpr = gl.num_warps()
    ENTRIES: gl.constexpr = PAGE_TILES * (BLOCK_N // PAGE)
    pl: gl.constexpr = gl.BlockedLayout([ENTRIES // (64 * NW)], [64], [NW], [0])
    e = gl.arange(0, ENTRIES, layout=pl)
    column = (first + (t0 + e // 8) * (S * BLOCK_N)) // PAGE + e % 8
    page = gl.load(
        ops.table + row * ops.table_stride + column,
        mask=column < ops.table_width,
        other=-1,
    )
    gl.barrier()
    pages_smem.store(page)
    gl.barrier()


@gluon.jit
def _tile_rows_lds(ops, pages_smem, t, tile, end, vis, kl):
    """Return a Full row's tile offsets from its pages in LDS.

    :func:`_tile_rows` of a Full row's tile ``t`` (keys ``tile ..``)
    from its pages in ``pages_smem`` (:func:`_load_pages`).
    """
    k = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, kl))
    cols = tile + k
    physical = pages_smem.gather(
        t % PAGE_TILES * (BLOCK_N // PAGE) + k // PAGE, axis=0
    ).to(gl.int64)
    valid = (cols < end) & (cols < vis) & (physical >= 0) & (physical < ops.num_pages)
    base = gl.where(valid, physical, 0) * ops.page_stride
    page_rows = (cols % PAGE).to(gl.int64)
    return (
        base + page_rows * PACKED,
        base + PAGE * PACKED + page_rows * SCALES,
        valid,
    )


@gluon.jit
def isc_stage(
    mb, task, ops, FRESH: gl.constexpr, RANK: gl.constexpr, STAGE: gl.constexpr
):
    """Run task ``task`` of isc: score a group's key chunks.

    Task ``task`` of isc: chunks ``task % S``, ``+ S`` .. of the scored
    keys of the ``G`` rows of group ``task // S``: the keys load once, by
    the group's row of most visible keys, for every row of its request.
    With ``FRESH`` (a KV source, whose compressor writes its rows in this
    launch) the group's last ``G`` tasks score a row's fresh keys each, past
    the caches once the compressor wrote them, and the others the rest. The
    key addresses (and without ``FRESH`` the first keys) load before the wait
    on the query; a tile's keys load under the previous tile's scores.
    """
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    G: gl.constexpr = group_rows(mb.plan, ops.CAND)
    OWN: gl.constexpr = schedule.stage_tasks(mb.plan, "imr")
    S: gl.constexpr = schedule.stage_tasks(mb.plan, "isc") // (OWN // G)
    NW: gl.constexpr = gl.num_warps()
    CACHE: gl.constexpr = ".cv" if FRESH else ""
    FULL: gl.constexpr = ops.CAND < 0
    gl.static_assert(CHUNK == BLOCK_N)
    group = task // S
    flag = task % S
    r0 = _own_row(mb, group * G, RANK)
    layouts: gl.constexpr = _layouts(NW)
    mfma: gl.constexpr = layouts[0]
    sl: gl.constexpr = gl.SliceLayout(1, mfma)
    # The group's rows: their visible and scored keys and whether they read
    # the lead's (the row of most visible keys) keys.
    lead = r0
    lead_vis = _visible(ops, r0)
    limits = ()
    for i in gl.static_range(G):
        vis = _visible(ops, r0 + i)
        limits = limits + ((vis, _scored(ops, vis)),)
        if i > 0:
            lead = gl.where(vis > lead_vis, r0 + i, lead)
            lead_vis = gl.maximum(vis, lead_vis)
    lead_end = _scored(ops, lead_vis)
    # Fewer tiles than tasks: RS subsets of the group's tasks score the same
    # tiles, a subset every RS-th row of the group (a row's scores are a few
    # us of VALU and MFMA work a tile).
    SM: gl.constexpr = S - G if FRESH else S
    RS = gl.minimum(gl.maximum(SM // gl.maximum(gl.cdiv(lead_end, CHUNK), 1), 1), G)
    S2 = SM // RS
    sub = gl.where(flag < SM, flag // S2, RS)
    split = flag % S2
    first = split * CHUNK
    tiles = gl.where(sub < RS, gl.cdiv(gl.maximum(lead_end - first, 0), S2 * CHUNK), 0)
    pl: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    pages_smem = gl.allocate_shared_memory(
        gl.int32, [PAGE_TILES * (BLOCK_N // PAGE)], pl
    )
    if FULL:
        _load_pages(ops, lead, first, S2, 0, pages_smem)
        rows = _tile_rows_lds(ops, pages_smem, 0, first, lead_end, lead_vis, layouts[2])
    else:
        rows = _tile_rows(ops, lead, first, lead_end, lead_vis, layouts[2])
    key, key_scales, live = _tile_load(ops, rows, mfma, layouts[2], layouts[4], "")
    # The keys from fs on are fresh (FRESH): the loop does not store their
    # scores.
    if FRESH:
        fs = lead_vis - FRESH_KEYS
    else:
        fs = lead_end
    lanes: gl.constexpr = mailbox.lane_layout(NW)
    f = gl.minimum(gl.arange(0, 64 * NW, lanes), QUERY_TASKS - 1)
    mb.poll_flags("iqf", f)
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    if tiles > 0:
        # One row's queries in registers; a group's in LDS, loaded a row at a
        # time (their registers would spill).
        ql: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
        wsl: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
        # A head's values contiguous: an MFMA lane reads 16 of them.
        qvl: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0, 1])
        queries = ()
        for i in gl.static_range(G):
            r = r0 + i
            # A row of the lead's request reads the lead's keys.
            same = gl.load(ops.requests + r) == gl.load(ops.requests + lead)
            if G == 1:
                queries = queries + (
                    _query_group(ops, r, 0, mfma, layouts[1], layouts[3])
                    + _query_group(ops, r, GROUP, mfma, layouts[1], layouts[3])
                    + (same,),
                )
            else:
                staged = (same,)
                for h in gl.static_range(2):
                    qv, qsc, qwt = _query_raw(ops, r, h * GROUP)
                    v_smem = gl.allocate_shared_memory(gl.uint8, [PACKED, GROUP], qvl)
                    s_smem = gl.allocate_shared_memory(gl.uint8, [GROUP, SCALES], ql)
                    w_smem = gl.allocate_shared_memory(gl.float32, [GROUP], wsl)
                    v_smem.store(qv)
                    s_smem.store(qsc)
                    w_smem.store(gl.reshape(qwt, [GROUP]))
                    staged = staged + (v_smem, s_smem, w_smem)
                queries = queries + (staged,)
        gl.barrier()
        cols = gl.arange(0, BLOCK_N, layout=sl)
        ol: gl.constexpr = gl.BlockedLayout([4], [64], [NW], [0])
        ocols = gl.arange(0, BLOCK_N, layout=ol)
        tile = first
        for j in range(tiles):
            # The next tile's keys load under this tile's scores.
            step = j + 1
            next_tile = first + step * (S2 * CHUNK)
            next_end = gl.where(step < tiles, lead_end, 0)
            if FULL:
                if (step % PAGE_TILES == 0) & (step < tiles):
                    _load_pages(ops, lead, first, S2, step, pages_smem)
                nrows = _tile_rows_lds(
                    ops, pages_smem, step, next_tile, next_end, lead_vis, layouts[2]
                )
            else:
                nrows = _tile_rows(ops, lead, next_tile, next_end, lead_vis, layouts[2])
            nkey, nkey_scales, nlive = _tile_load(
                ops, nrows, mfma, layouts[2], layouts[4], ""
            )
            for i in gl.static_range(G):
                # A subset scores its rows only.
                if i % RS == sub:
                    r = r0 + i
                    vis, end = limits[i]
                    if G == 1:
                        q0, s0, w0, q1, s1, w1, same = queries[i]
                    else:
                        same, v0, sc0, wt0, v1, sc1, wt1 = queries[i]
                        q0 = v0.load(layouts[1])
                        s0 = sc0.load(layouts[3])
                        w0 = wt0.load(gl.SliceLayout(0, mfma))
                        q1 = v1.load(layouts[1])
                        s1 = sc1.load(layouts[3])
                        w1 = wt1.load(gl.SliceLayout(0, mfma))
                    stop = end
                    if same:
                        row_live = live
                        if FULL:
                            # The lead's live keys past this row's visible rows.
                            row_live = row_live & (tile + cols < vis)
                        scores = _score(q0, s0, w0, q1, s1, w1, key, key_scales, mfma)
                        stop = gl.minimum(stop, fs)
                    else:
                        k2, ks2, row_live = _tile_keys(
                            ops, r, tile, end, vis, mfma, layouts[2], layouts[4], CACHE
                        )
                        scores = _score(q0, s0, w0, q1, s1, w1, k2, ks2, mfma)
                    # One owner a score, in 16-byte stores.
                    store_wt(
                        ops.logits + r.to(gl.int64) * ops.width + tile,
                        cols,
                        gl.where(row_live, scores, -float("inf")),
                        mask=tile + cols < stop,
                    )
            tile = next_tile
            key = nkey
            key_scales = nkey_scales
            live = nlive
    if FRESH:
        if flag >= SM:
            # A row's fresh keys (one tile, or two across a tile's end), past
            # the caches once the compressor wrote them; their addresses and
            # the row's queries before the wait.
            r = r0 + (flag - SM)
            vis = _visible(ops, r)
            end = _scored(ops, vis)
            same = gl.load(ops.requests + r) == gl.load(ops.requests + lead)
            t0 = gl.maximum(fs, 0) // BLOCK_N * BLOCK_N
            if same & (t0 < lead_end):
                p0, ps0, pw0 = _query_group(ops, r, 0, mfma, layouts[1], layouts[3])
                p1, ps1, pw1 = _query_group(ops, r, GROUP, mfma, layouts[1], layouts[3])
                cols = gl.arange(0, BLOCK_N, layout=sl)
                ol2: gl.constexpr = gl.BlockedLayout([4], [64], [NW], [0])
                ocols = gl.arange(0, BLOCK_N, layout=ol2)
                kc = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, layouts[2]))
                ka0, ks0, ok0 = _tile_rows(
                    ops, lead, t0, lead_end, lead_vis, layouts[2]
                )
                t1 = t0 + BLOCK_N
                ka1, ks1, ok1 = _tile_rows(
                    ops, lead, t1, lead_end, lead_vis, layouts[2]
                )
                wait_rows(mb, R)
                mb.stamp(STAGE, trace.COMPUTED)
                fkey, fscales, flive = _fresh_load(
                    ops, (ka0, ks0, ok0 & (t0 + kc >= fs)), mfma, layouts[2], layouts[4]
                )
                row_live = flive
                if FULL:
                    row_live = row_live & (t0 + cols < vis)
                scores = _score(p0, ps0, pw0, p1, ps1, pw1, fkey, fscales, mfma)
                out = gl.convert_layout(gl.where(row_live, scores, -float("inf")), ol2)
                store_wt(
                    ops.logits + r.to(gl.int64) * ops.width + t0,
                    ocols,
                    out,
                    mask=(t0 + ocols < end) & (t0 + ocols >= fs),
                )
                if t1 < lead_end:
                    fkey, fscales, flive = _fresh_load(
                        ops,
                        (ka1, ks1, ok1 & (t1 + kc >= fs)),
                        mfma,
                        layouts[2],
                        layouts[4],
                    )
                    row_live = flive
                    if FULL:
                        row_live = row_live & (t1 + cols < vis)
                    scores = _score(p0, ps0, pw0, p1, ps1, pw1, fkey, fscales, mfma)
                    out = gl.convert_layout(
                        gl.where(row_live, scores, -float("inf")), ol2
                    )
                    store_wt(
                        ops.logits + r.to(gl.int64) * ops.width + t1,
                        ocols,
                        out,
                        mask=(t1 + ocols < end) & (t1 + ocols >= fs),
                    )
    mb.raise_flag("scf", mb.row_offset(r0) + flag)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _wait_scores(mb, ops, row):
    """Wait until every isc task of row ``row``'s group has scored it."""
    G: gl.constexpr = group_rows(mb.plan, ops.CAND)
    OWN: gl.constexpr = schedule.stage_tasks(mb.plan, "imr")
    S: gl.constexpr = schedule.stage_tasks(mb.plan, "isc") // (OWN // G)
    lanes: gl.constexpr = mailbox.lane_layout(gl.num_warps())
    f = gl.minimum(gl.arange(0, 64 * gl.num_warps(), lanes), S - 1)
    mb.poll_flags("scf", mb.row_offset(row // G * G) + f)
    gl.barrier()


@gluon.jit
def _direct(ops, row, N: gl.constexpr):
    """Whether row ``row``'s final select reads its logits: a Full row whose
    scored columns fit the ``N`` picks of its chunks (one select, no chunk
    selects)."""
    if ops.CAND >= 0:
        return False
    return _scored(ops, _visible(ops, row)) <= N


@gluon.jit
def _chunk_width(ops, row, C: gl.constexpr):
    """Return the columns of a row's select chunks.

    Columns of row ``row``'s select chunks: its live logits over ``C``,
    in 256-column steps.
    """
    if ops.CAND >= 0:
        live = ops.CAND * BLOCK_ROWS
    else:
        live = _visible(ops, row)
    return gl.maximum(gl.cdiv(gl.cdiv(live, C), 256) * 256, 256)


@gluon.jit
def isl_stage(mb, task, ops, RANK: gl.constexpr, STAGE: gl.constexpr):
    """Run task ``task`` of isl: the top 512 of a chunk.

    Task ``task`` of isl: the top 512 of chunk ``task % C`` of row ``task
    // C``'s logits, as the row's final select's candidates. A row whose
    scored columns fit the final select's picks (:func:`_direct`) has none:
    imr selects from its logits.
    """
    OWN: gl.constexpr = schedule.stage_tasks(mb.plan, "imr")
    C: gl.constexpr = schedule.stage_tasks(mb.plan, "isl") // OWN
    row = _own_row(mb, task // C, RANK)
    if not _direct(ops, row, C * TOPK):
        _isl_task(mb, task, row, ops, C, STAGE)


@gluon.jit
def _isl_task(mb, task, row, ops, C: gl.constexpr, STAGE: gl.constexpr):
    """:func:`isl_stage`'s select of a chunk of row ``row``."""
    mb.stamp(STAGE, trace.START)
    NW: gl.constexpr = gl.num_warps()
    chunk = task % C
    _wait_scores(mb, ops, row)
    mb.stamp(STAGE, trace.READY)
    cw = _chunk_width(ops, row, C)
    at = row.to(gl.int64) * (C * TOPK) + chunk * TOPK
    if cw <= ISL_COLUMNS:
        # The chunk in registers: one load, a register select.
        L: gl.constexpr = gl.BlockedLayout([ISL_COLUMNS // (64 * NW)], [64], [NW], [0])
        rc = gl.arange(0, ISL_COLUMNS, layout=L)
        rcol = chunk * cw + rc
        rinside = (rc < cw) & (rcol < _scored(ops, _visible(ops, row)))
        rvalue = load_cv(
            ops.logits + row.to(gl.int64) * ops.width,
            rcol,
            mask=rinside,
            other=-float("inf"),
        )
        rlive = rinside & (rvalue > -float("inf"))
        rplace, rcount = _row_top(gl.where(rlive, rvalue, -float("inf")), TOPK)
        mb.stamp(STAGE, trace.COMPUTED)
        # The picks in place order through LDS (each adds its column + 1
        # and its value's bits at its zeroed place: an integer add, as a
        # float add on LDS runs a compare-and-swap loop), then a pick a
        # thread: one coalesced store each, no per-column masked stores.
        OL: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
        hl: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
        col_smem = gl.allocate_shared_memory(gl.int32, [2 * TOPK], hl)
        val_smem = gl.allocate_shared_memory(gl.int32, [2 * TOPK], hl)
        col_smem.slice(0, TOPK).store(gl.zeros([TOPK], gl.int32, OL))
        val_smem.slice(0, TOPK).store(gl.zeros([TOPK], gl.int32, OL))
        gl.barrier()
        rslot = _spare(rplace, TOPK)
        col_smem.atomic_scatter_add(gl.arange(1, ISL_COLUMNS + 1, layout=L), rslot, 0)
        val_smem.atomic_scatter_add(rvalue.to(gl.int32, bitcast=True), rslot, 0)
        gl.barrier()
        rj = gl.arange(0, TOPK, layout=OL)
        rhave = rj < rcount
        rcol = chunk * cw + gl.maximum(col_smem.slice(0, TOPK).load(OL) - 1, 0)
        rval = gl.where(
            rhave,
            val_smem.slice(0, TOPK).load(OL).to(gl.float32, bitcast=True),
            -float("inf"),
        )
        if ops.CAND >= 0:
            rblock = gl.load(
                ops.candidates + row * ops.cand_stride + rcol // BLOCK_ROWS,
                mask=rhave,
                other=-1,
            )
            rlogical = (rblock.to(gl.int64) * BLOCK_ROWS + rcol % BLOCK_ROWS).to(
                gl.int32
            )
        else:
            rlogical = rcol
        store_wt(ops.picks + at, rj, rval)
        store_wt(ops.ids + at, rj, gl.where(rhave, rlogical, -1))
        least = gl.min(gl.where(rhave, rval, float("inf")), axis=0)
        full = rcount == TOPK
    else:
        pid = row.to(gl.int64) * C + chunk
        indexer.select_program(
            pid,
            ops.logits,
            ops.logits,
            ops.visible,
            ops.local,
            ops.local_lens,
            ops.width,
            0,
            TOPK,
            1,
            ops.width,
            TOPK,
            TOPK,
            ops.logits,
            0,
            cw,
            C,
            TOPK,
            False,
            ops.CAND < 0,
            False,
            True,
            11,
            NW,
            512,
            256,
            True,
            ".cv",
            -float("inf"),
            ops.logits,
            False,
        )
        # The select's stores land before another wave reads them back.
        _extern.release_wait_vmem()
        gl.barrier()
        # Gather the picks: their logits and logical rows.
        L: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
        j = gl.arange(0, TOPK, layout=L)
        c = load_cv(ops.local + pid * TOPK, j)
        live = c >= 0
        col = chunk * cw + c
        value = load_cv(
            ops.logits + row.to(gl.int64) * ops.width,
            col,
            mask=live,
            other=-float("inf"),
        )
        if ops.CAND >= 0:
            block = gl.load(
                ops.candidates + row * ops.cand_stride + col // BLOCK_ROWS,
                mask=live,
                other=-1,
            )
            logical = (block.to(gl.int64) * BLOCK_ROWS + col % BLOCK_ROWS).to(gl.int32)
        else:
            logical = col
        store_wt(ops.picks + at, j, gl.where(live, value, -float("inf")))
        store_wt(ops.ids + at, j, gl.where(live, logical, -1))
        # A full chunk's least pick bounds the row's: the row's 512th largest
        # logit is at least it, so the final select drops the picks below.
        least = gl.min(gl.where(live, value, float("inf")), axis=0)
        full = gl.sum(live.to(gl.int32), axis=0) == TOPK
    fl: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    one = gl.arange(0, 1, layout=fl)
    store_wt(
        ops.floors + row * C + chunk,
        one,
        gl.full([1], 0.0, gl.float32, fl) + gl.where(full, least, -float("inf")),
    )
    mb.raise_flag("slf", mb.row_offset(row) + chunk)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _spare(place, B: gl.constexpr):
    """``place``, each -1 replaced by a spare slot past ``B`` (``B`` of
    them), so LDS atomics need no mask (a masked one costs ~9 instructions a
    value to restore its mask). Thread t's value j takes spare (t + 64 j) %
    B: the lanes of an atomic, a lane's next atomic and the waves all take
    other slots (atomics on one address serialize)."""
    N: gl.constexpr = place.shape[0]
    PER: gl.constexpr = N // (64 * gl.num_warps())
    i = gl.arange(0, N, place.type.layout)
    return gl.where(place >= 0, place, B + ((i // PER + 64 * (i % PER)) & (B - 1)))


@gluon.jit
def _hist(hist_smem, digits, B: gl.constexpr, LB: gl.constexpr):
    """The counts of ``digits`` (-1: none) in ``hist_smem``'s first ``B``
    bins: LDS atomic adds (gl.histogram compares every element with every
    bin), a -1 to its lane's spare bin past ``B``."""
    NW: gl.constexpr = gl.num_warps()
    ZL: gl.constexpr = gl.BlockedLayout([B // (64 * NW)], [64], [NW], [0])
    gl.barrier()
    hist_smem.slice(0, B).store(gl.zeros([B], gl.int32, ZL))
    gl.barrier()
    hist_smem.atomic_scatter_add(
        gl.full(digits.shape, 1, gl.int32, digits.type.layout), _spare(digits, B), 0
    )
    gl.barrier()
    return hist_smem.slice(0, B).load(LB)


@gluon.jit
def _hist_masked(hist_smem, digits, mask, LB: gl.constexpr):
    """The counts of ``digits`` where ``mask``, in ``hist_smem``'s bins."""
    B: gl.constexpr = hist_smem.shape[0]
    NW: gl.constexpr = gl.num_warps()
    ZL: gl.constexpr = gl.BlockedLayout([B // (64 * NW)], [64], [NW], [0])
    gl.barrier()
    hist_smem.store(gl.zeros([B], gl.int32, ZL))
    gl.barrier()
    hist_smem.atomic_scatter_add(
        gl.full(digits.shape, 1, gl.int32, digits.type.layout), digits, 0, mask=mask
    )
    gl.barrier()
    return hist_smem.load(LB)


@gluon.jit
def _pivot(hist, bins, need):
    """The largest bin whose count from it up reaches ``need``, the count
    above it, and its count."""
    ge = gl.cumsum(hist, 0, reverse=True)
    pivot = gl.max(gl.where(ge >= need, bins, -1), axis=0)
    above = gl.max(gl.where(ge < need, ge, 0), axis=0)
    return pivot, above, gl.max(gl.where(bins == pivot, hist, 0), axis=0)


@gluon.jit
def _few_ties(values, b1, p1, n1, need, hist_smem):
    """The picks among the ``n1`` values (at most 64) of :func:`_row_top`'s
    sub-bin ``p1``: the ``need`` largest, ties to the lowest columns.

    The sub-bin's order keys and columns go to LDS (slots in column order),
    every wave ranks the 64 slots in registers, and a value is picked when
    it is above the ``need``-th's key, or equal to it at a column no later.
    """
    NW: gl.constexpr = gl.num_warps()
    N: gl.constexpr = values.shape[0]
    PER: gl.constexpr = N // (64 * NW)
    L: gl.constexpr = values.type.layout
    m2 = b1 == p1
    mi = m2.to(gl.int32)
    slot = gl.cumsum(mi, 0) - mi
    i = gl.arange(0, N, L)
    # A lane's spare word past the slots (no masked atomics).
    spare = (i // PER + 64 * (i % PER)) & 63
    EL: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    gl.barrier()
    hist_smem.slice(0, 128).store(gl.zeros([128], gl.int32, EL))
    gl.barrier()
    # Words [0, 64): the keys, [64, 128): the columns, [128, 256): spares.
    hist_smem.atomic_scatter_add(
        gl.where(m2, _order_key(values), 0), gl.where(m2, slot, 128 + spare), 0
    )
    hist_smem.atomic_scatter_add(
        gl.where(m2, i, 0), gl.where(m2, 64 + slot, 192 + spare), 0
    )
    gl.barrier()
    PL: gl.constexpr = gl.BlockedLayout([1, 8], [8, 8], [NW, 1], [1, 0])
    k = hist_smem.slice(0, 64).load(EL)
    col = hist_smem.slice(64, 64).load(EL)
    kr = gl.convert_layout(k, gl.SliceLayout(1, PL))
    kc = gl.convert_layout(k, gl.SliceLayout(0, PL))[None, :]
    er = gl.arange(0, 64, gl.SliceLayout(1, PL))
    ec = gl.arange(0, 64, gl.SliceLayout(0, PL))[None, :]
    beats = (kc > kr[:, None]) | ((kc == kr[:, None]) & (ec < er[:, None]))
    rank = gl.sum((beats & (ec < n1)).to(gl.int32), axis=1)
    last = (rank == need - 1) & (er < n1)
    tk = gl.max(gl.where(last, kr, -2147483648), axis=0)
    tc = gl.max(gl.where(gl.convert_layout(last, EL), col, -1), axis=0)
    key = _order_key(values)
    return (m2 & ((key > tk) | ((key == tk) & (i <= tc)))).to(gl.int32)


@gluon.jit
def _order_key(values):
    """A signed int32 key that orders as the FP32 ``values``."""
    bits = values.to(gl.int32, bitcast=True)
    return gl.where(bits < 0, bits ^ 2147483647, bits)


@gluon.jit
def _sub_bin_ties(values, b1, p1, need, hist_smem):
    """The picks among the values of :func:`_row_top`'s sub-bin ``p1``: the
    ``need`` largest, ties to the lowest columns (an exact radix of three
    digits of the ordered bits)."""
    NW: gl.constexpr = gl.num_warps()
    # Ties: a sub-bin of one value takes its lowest columns.
    smax = gl.max(gl.where(b1 == p1, values, -float("inf")), axis=0)
    smin = gl.min(gl.where(b1 == p1, values, float("inf")), axis=0)
    if smax == smin:
        ti = (b1 == p1).to(gl.int32)
        rsel = gl.where(gl.cumsum(ti, 0) - ti < need, ti, 0)
    else:
        m2 = b1 == p1
        bits = values.to(gl.int32, bitcast=True)
        # The bits of an unsigned key that orders as the values.
        ukey = gl.where(bits < 0, ~bits, bits ^ -2147483648)
        LW: gl.constexpr = gl.BlockedLayout([2048 // (64 * NW)], [64], [NW], [0])
        wb = gl.arange(0, 2048, LW)
        d1 = (ukey >> 21) & 2047
        q1, c1, e1 = _pivot(_hist_masked(hist_smem, d1, m2, LW), wb, need)
        r2 = m2 & (d1 == q1)
        d2 = (ukey >> 10) & 2047
        q2, c2, e2 = _pivot(_hist_masked(hist_smem, d2, r2, LW), wb, need - c1)
        r3 = r2 & (d2 == q2)
        d3 = ukey & 1023
        q3, c3, e3 = _pivot(_hist_masked(hist_smem, d3, r3, LW), wb, need - c1 - c2)
        tie = r3 & (d3 == q3)
        ti = tie.to(gl.int32)
        tie_rank = gl.cumsum(ti, 0) - ti
        rsel = (m2 & (d1 > q1)) | (r2 & (d2 > q2)) | (r3 & (d3 > q3))
        rsel = rsel | (tie & (tie_rank < need - c1 - c2 - c3))
        rsel = rsel.to(gl.int32)
    return rsel


@gluon.jit
def _row_top(values, K, FEW: gl.constexpr = True):
    """Pick a row's top ``K`` values in one CTA.

    ``values`` (FP32, a thread's columns contiguous; -inf where not live):
    the ``min(K, live count)`` largest, ties to the lowest columns. Two
    linear histograms of 512 bins find the K-th largest's bin, then its
    sub-bin (the same scaled position, so both keep the values' order). The
    picks a sub-bin owes are usually all of it; else, with ``FEW`` and at
    most 64 values in it, they are ranked in registers (:func:`_few_ties`),
    or an exact radix select of three digits (11, 11, 10 bits) of the
    ordered bits within it, ties by column. Every pass costs a few
    operations a value: the selects are VALU
    bound (8 waves, a wave64 operation 4 cycles), and the bins are integers
    (-1: out), not masks (a thread's masks spill to VGPR lanes). Returns
    ``(place, count)``: a column's place among the picks (column order; -1:
    not picked) and the picks.
    """
    NW: gl.constexpr = gl.num_warps()
    B: gl.constexpr = 512
    # Every wave holds every bin: the pivots' scans and maxima need no
    # cross-wave round trip.
    LB: gl.constexpr = gl.BlockedLayout([B // 64], [64], [NW], [0])
    bins = gl.arange(0, B, LB)
    hl: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    # The bins and each lane's spare bin; the exact radix's 2048 bins.
    hist_smem = gl.allocate_shared_memory(gl.int32, [2048], hl)
    live = values > -float("inf")
    count = gl.minimum(gl.sum(live.to(gl.int32), axis=0), K)
    finite = live & (values < float("inf"))
    hi = gl.max(gl.where(finite, values, -float("inf")), axis=0)
    lo = gl.min(gl.where(finite, values, float("inf")), axis=0)
    span = hi - lo
    scale = gl.where(span > 0.0, (B - 1.0) / span, 0.0)
    # +inf in the top bin and sub-bin.
    x = gl.where(values < float("inf"), (values - lo) * scale, B - 1.0 / B)
    b0 = gl.minimum(gl.maximum(x, 0.0), B - 1.0).to(gl.int32)
    b0 = gl.where(live, b0, -1)
    p0, above, n0 = _pivot(_hist(hist_smem, b0, B, LB), bins, count)
    b1 = gl.minimum(gl.maximum((x - p0.to(gl.float32)) * B, 0.0), B - 1.0)
    b1 = gl.where(b0 == p0, b1.to(gl.int32), -1)
    p1, a1, n1 = _pivot(_hist(hist_smem, b1, B, LB), bins, count - above)
    above += a1
    need = count - above
    rsel = (b1 == p1).to(gl.int32)
    if n1 > need:
        if FEW:
            if n1 <= 64:
                rsel = _few_ties(values, b1, p1, n1, need, hist_smem)
            else:
                rsel = _sub_bin_ties(values, b1, p1, need, hist_smem)
        else:
            rsel = _sub_bin_ties(values, b1, p1, need, hist_smem)
    pi = ((b0 > p0) | (b1 > p1)).to(gl.int32) | rsel
    return gl.where(pi > 0, gl.cumsum(pi, 0) - pi, -1), count


@gluon.jit
def imr_stage(mb, task, ops, RANK: gl.constexpr, STAGE: gl.constexpr):
    """Run row ``row`` of imr: the final top 512 and its slots.

    Row ``row`` of imr: the top 512 of its chunks' picks (without isl, a
    Reindex row's: of its candidates' scores), position-sorted, and their
    global cache slots. One CTA selects in registers (:func:`_row_top`):
    the chunks' picks and a Reindex row's candidates' scores are 16K at most.
    With ``imf`` a peer region ``mb`` has the :class:`mailbox.Peers`: a split
    selection (:func:`split_owners`) goes to every rank, else to this one.
    """
    mb.stamp(STAGE, trace.START)
    NW: gl.constexpr = gl.num_warps()
    OWN: gl.constexpr = schedule.stage_tasks(mb.plan, "imr")
    OWNERS: gl.constexpr = schedule.rows(mb.plan) // OWN
    PEER: gl.constexpr = schedule.is_peer(mb.plan, "imf")
    row = _own_row(mb, task, RANK)
    MERGE: gl.constexpr = schedule.has_stage(mb.plan, "isl")
    if MERGE:
        C: gl.constexpr = schedule.stage_tasks(mb.plan, "isl") // OWN
        N: gl.constexpr = C * TOPK
    else:
        N: gl.constexpr = ops.CAND * BLOCK_ROWS
    L: gl.constexpr = gl.BlockedLayout([N // (64 * NW)], [64], [NW], [0])
    col = gl.arange(0, N, L)
    lanes: gl.constexpr = mailbox.lane_layout(NW)
    if MERGE:
        direct = _direct(ops, row, N)
        if direct:
            # The row's logits fit: they are the picks.
            _wait_scores(mb, ops, row)
            mb.stamp(STAGE, trace.READY)
            values = load_cv(
                ops.logits + row.to(gl.int64) * ops.width,
                col,
                mask=col < _scored(ops, _visible(ops, row)),
                other=-float("inf"),
            )
            live = values > -float("inf")
        else:
            f = gl.minimum(gl.arange(0, 64 * NW, lanes), C - 1)
            mb.poll_flags("slf", mb.row_offset(row) + f)
            gl.barrier()
            mb.stamp(STAGE, trace.READY)
            fl: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
            CP: gl.constexpr = triton.next_power_of_2(C)
            fc = gl.arange(0, CP, layout=fl)
            floor = gl.max(
                load_cv(ops.floors + row * C, fc, mask=fc < C, other=-float("inf")),
                axis=0,
            )
            values = load_cv(ops.picks + row.to(gl.int64) * N, col)
            live = (values > -float("inf")) & (values >= floor)
    else:
        _wait_scores(mb, ops, row)
        mb.stamp(STAGE, trace.READY)
        values = load_cv(ops.logits + row.to(gl.int64) * ops.width, col)
        live = values > -float("inf")
    # A merge's picks (at most 8192) leave registers to rank a few ties.
    place, count = _row_top(gl.where(live, values, -float("inf")), TOPK, MERGE)
    mb.stamp(STAGE, trace.COMPUTED)
    # The picks' columns in place order, a pick a thread: each adds its
    # column + 1 to its zeroed place in LDS (the stores and gathers below
    # then run once a pick, coalesced, not once a column).
    OL: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    hl: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    sel_smem = gl.allocate_shared_memory(gl.int32, [2 * TOPK], hl)
    sel_smem.slice(0, TOPK).store(gl.zeros([TOPK], gl.int32, OL))
    gl.barrier()
    sel_smem.atomic_scatter_add(col + 1, _spare(place, TOPK), 0)
    gl.barrier()
    j = gl.arange(0, TOPK, layout=OL)
    have = j < count
    c = gl.where(have, sel_smem.slice(0, TOPK).load(OL) - 1, 0)
    if MERGE:
        if direct:
            logical = gl.where(have, c, -1)
        else:
            logical = load_cv(ops.ids + row.to(gl.int64) * N, c, mask=have, other=-1)
    else:
        block = gl.load(
            ops.candidates + row * ops.cand_stride + c // BLOCK_ROWS,
            mask=have,
            other=-1,
        )
        logical = block * BLOCK_ROWS + c % BLOCK_ROWS
    # global_slots: the selected rows' slots in the owner's global cache.
    position = gl.load(ops.positions + row).to(gl.int64)
    request = gl.load(ops.requests + row).to(gl.int64)
    limit = ((position + 1) // ops.RATIO).to(gl.int32)
    column = logical // PAGE
    live_request = (request >= 0) & (request < ops.slot_table_rows)
    valid = (
        have
        & (logical >= 0)
        & (logical < limit)
        & live_request
        & (column < ops.slot_table_cols)
    )
    page = gl.load(
        ops.slot_table + request * ops.slot_table_stride + column,
        mask=valid,
        other=-1,
    )
    valid = valid & (page >= 1) & (page < ops.slot_pages)
    slot = gl.where(valid, page * PAGE + logical % PAGE, -1)
    # Written through: the launch's attention core reads the slots past the
    # caches once the row's flag is up.
    out = row.to(gl.int64) * TOPK
    one = gl.arange(0, 1, layout=OL)
    picked = gl.where(have, logical, -1)
    slot = gl.where(have, slot, -1)
    length = gl.full([1], 0, gl.int32, OL) + count
    if OWNERS > 1 and PEER:
        # A split selection: the row's outputs to every rank (the outputs
        # sit at one heap offset on every rank), then its flags.
        # Buffer stores (a gl.store .wt is volatile: a vmcnt(0) after each);
        # the flag's release waits for them.
        oj = (out + j).to(gl.int32)
        orow = row + one
        for p in gl.static_range(schedule.world(mb.plan)):
            cdna4.buffer_store(
                picked, mb.peers.translate(ops.rows_out, p), oj, cache=".wt"
            )
            cdna4.buffer_store(
                slot, mb.peers.translate(ops.slots_out, p), oj, cache=".wt"
            )
            cdna4.buffer_store(
                length, mb.peers.translate(ops.lens_out, p), orow, cache=".wt"
            )
        mb.raise_flag_peers("imf", mb.row_offset(row))
    else:
        oj = (out + j).to(gl.int32)
        cdna4.buffer_store(picked, ops.rows_out, oj, cache=".wt")
        cdna4.buffer_store(slot, ops.slots_out, oj, cache=".wt")
        cdna4.buffer_store(length, ops.lens_out, row + one, cache=".wt")
        if PEER:
            mb.raise_flag_peer("imf", RANK, mb.row_offset(row))
        else:
            mb.raise_flag("imf", mb.row_offset(row))
    mb.stamp(STAGE, trace.END)


@gluon.jit
def ibm_stage(mb, task, ops, RANK: gl.constexpr, STAGE: gl.constexpr):
    """Run task ``task`` of ibm: block maxima of a row's chunk.

    Task ``task`` of ibm: the maxima of a C-th of row ``task // C``'s
    visible 8-row blocks (``gluon_dsv41_index_block_max_gfx950``).
    """
    mb.stamp(STAGE, trace.START)
    OWN: gl.constexpr = schedule.stage_tasks(mb.plan, "imr")
    C: gl.constexpr = schedule.stage_tasks(mb.plan, "ibm") // OWN
    NW: gl.constexpr = gl.num_warps()
    row = _own_row(mb, task // C, RANK)
    chunk = task % C
    _wait_scores(mb, ops, row)
    mb.stamp(STAGE, trace.READY)
    LB: gl.constexpr = gl.BlockedLayout([1, 8], [64, 1], [NW, 1], [1, 0])
    LO: gl.constexpr = gl.SliceLayout(1, LB)
    BLOCKS: gl.constexpr = 64 * NW
    seen = _visible(ops, row)
    n = gl.minimum(ops.width // BLOCK_ROWS, (seen + BLOCK_ROWS - 1) // BLOCK_ROWS)
    latest = gl.where(seen > 0, (seen - 1) // BLOCK_ROWS, -1)
    per = gl.cdiv(gl.cdiv(n, C), BLOCKS) * BLOCKS
    src = ops.logits + row.to(gl.int64) * ops.width
    dst = ops.block_max + row.to(gl.int64) * (ops.width // BLOCK_ROWS)
    lane = gl.arange(0, BLOCK_ROWS, layout=gl.SliceLayout(0, LB))[None, :]
    for j0 in range(chunk * per, gl.minimum(n, (chunk + 1) * per), BLOCKS):
        block = j0 + gl.arange(0, BLOCKS, layout=LO)
        column = block[:, None] * BLOCK_ROWS + lane
        x = load_cv(src, column, mask=block[:, None] < n, other=-float("inf"))
        x = gl.max(gl.where(column < seen, x, -float("inf")), axis=1)
        x = gl.where((block == latest) & (x > -float("inf")), float("inf"), x)
        store_wt(dst, block, x, mask=block < n)
    mb.raise_flag("bmf", mb.row_offset(row) + chunk)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def ibs_stage(mb, task, ops, RANK: gl.constexpr, STAGE: gl.constexpr):
    """Run row ``row`` of ibs: its best blocks.

    Row ``row`` of ibs: its best ``cand_capacity`` blocks, position-sorted
    (``index_block_select``).
    """
    mb.stamp(STAGE, trace.START)
    OWN: gl.constexpr = schedule.stage_tasks(mb.plan, "imr")
    C: gl.constexpr = schedule.stage_tasks(mb.plan, "ibm") // OWN
    NW: gl.constexpr = gl.num_warps()
    row = _own_row(mb, task, RANK)
    lanes: gl.constexpr = mailbox.lane_layout(NW)
    f = gl.minimum(gl.arange(0, 64 * NW, lanes), C - 1)
    mb.poll_flags("bmf", mb.row_offset(row) + f)
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    nb = ops.width // BLOCK_ROWS
    # The row's block count, for its select (this task's own store).
    seen = _visible(ops, row)
    gl.store(
        ops.block_count + row, gl.minimum(nb, (seen + BLOCK_ROWS - 1) // BLOCK_ROWS)
    )
    n = gl.minimum(nb, (seen + BLOCK_ROWS - 1) // BLOCK_ROWS)
    if n <= IBS_BLOCKS:
        # The row's blocks in registers: one load, a register select.
        L: gl.constexpr = gl.BlockedLayout([IBS_BLOCKS // (64 * NW)], [64], [NW], [0])
        rb = gl.arange(0, IBS_BLOCKS, layout=L)
        rinside = rb < n
        rvalue = load_cv(
            ops.block_max + row.to(gl.int64) * nb,
            rb,
            mask=rinside,
            other=-float("inf"),
        )
        rlive = rinside & (rvalue > -float("inf"))
        rplace, rcount = _row_top(
            gl.where(rlive, rvalue, -float("inf")),
            gl.minimum(ops.cand_capacity, nb),
            False,
        )
        mb.stamp(STAGE, trace.COMPUTED)
        # The picks in place order through LDS (each adds its block + 1 at
        # its zeroed place), then stored a few a thread: no block indices
        # held across the select (they spilled).
        OL: gl.constexpr = gl.BlockedLayout([2048 // (64 * NW)], [64], [NW], [0])
        hl: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
        sel_smem = gl.allocate_shared_memory(gl.int32, [4096], hl)
        sel_smem.slice(0, 2048).store(gl.zeros([2048], gl.int32, OL))
        gl.barrier()
        sel_smem.atomic_scatter_add(
            gl.arange(1, IBS_BLOCKS + 1, layout=L), _spare(rplace, 2048), 0
        )
        gl.barrier()
        rj = gl.arange(0, 2048, layout=OL)
        out = row.to(gl.int64) * ops.cand_capacity
        store_wt(
            ops.blocks_out + out,
            rj,
            gl.where(rj < rcount, sel_smem.slice(0, 2048).load(OL) - 1, -1),
            mask=rj < ops.cand_capacity,
        )
        fl: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
        one = gl.arange(0, 1, layout=fl)
        store_wt(ops.block_lens + row, one, gl.full([1], 0, gl.int32, fl) + rcount)
    else:
        # The store lands before the select's waves load it.
        _extern.release_wait_vmem()
        gl.barrier()
        indexer.select_program(
            row.to(gl.int64),
            ops.block_max,
            ops.block_max,
            ops.block_count,
            ops.blocks_out,
            ops.block_lens,
            nb,
            0,
            ops.cand_capacity,
            1,
            nb,
            ops.cand_capacity,
            gl.minimum(ops.cand_capacity, nb),
            ops.block_max,
            0,
            0,
            1,
            2048,
            False,
            True,
            False,
            False,
            11,
            NW,
            1024,
            256,
            True,
            ".cv",
            -float("inf"),
            ops.logits,
            False,
        )
    mb.stamp(STAGE, trace.END)
