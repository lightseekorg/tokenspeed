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
ROW_BYTES = gl.constexpr(68)
BLOCK_ROWS = gl.constexpr(8)  # rows of a candidate block
# The query's tasks: iqb's 128, then iqw's 32 (``front.py``).
QUERY_TASKS = gl.constexpr(160)
MAX_SPLITS = 256


def splits(rows: int) -> int:
    """isc tasks a row: about the grid's CTAs over the rows, at least 8."""
    return max(8, MAX_SPLITS // triton.next_power_of_2(rows))


def chunks(rows: int) -> int:
    """isl and ibm tasks a row (the final select takes 512 picks a chunk)."""
    return min(32, MAX_SPLITS // triton.next_power_of_2(rows))


def regions() -> tuple[tuple[str, int], ...]:
    return (
        ("iqf", int(QUERY_TASKS)),  # a flag a query task (row 0's)
        ("scf", MAX_SPLITS),  # a flag an isc task of the row
        ("slf", 32),  # a flag an isl task of the row
        ("bmf", 32),  # a flag an ibm task of the row
    )


def stages(
    bases: dict[str, int],
    rows: int,
    produce: bool,
    fresh: bool,
    group: int,
    reindex: bool,
) -> tuple[Stage, ...]:
    """Return the selection's stages.

    The selection's stages; isc scores ``group`` rows (a request's,
    sharing their keys) a task. A Reindex source's imr selects from the
    scores (its candidates' rows fit LDS): no isl.
    """
    names = ("isc", "imr") if reindex else ("isc", "isl", "imr")
    names += ("ibm", "ibs") if produce else ()
    at = dict(zip(names, placement({n: bases[n] for n in names}, names)))
    s, c = splits(rows // group), chunks(rows)
    out = (
        Stage(
            "isc",
            rows // group * s,
            at["isc"],
            reads=("iqf", "cwf") if fresh else ("iqf",),
            writes=("scf",),
        ),
    )
    if reindex:
        return out + (Stage("imr", rows, at["imr"], reads=("scf",)),)
    out += (Stage("isl", rows * c, at["isl"], reads=("scf",), writes=("slf",)),)
    if produce:
        out += (
            Stage("ibm", rows * c, at["ibm"], reads=("scf",), writes=("bmf",)),
            Stage("ibs", rows, at["ibs"], reads=("bmf",)),
        )
    return out + (Stage("imr", rows, at["imr"], reads=("slf",)),)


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
        lo = gl.minimum(gl.min(gl.where(valid, key_at, hi), axis=0), hi)
        if hi - lo <= 2**31 - 1:
            key = load_cv(ops.cache + lo, at - lo, mask=valid[:, None], other=0)
            key_scales = load_cv(ops.cache + lo, sat - lo, mask=svalid, other=127)
        else:
            key = gl.load(ops.cache + at, mask=valid[:, None], other=0, volatile=True)
            key_scales = gl.load(ops.cache + sat, mask=svalid, other=127, volatile=True)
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
    scores = gl.sum(h0 * w0[None, :], axis=1)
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
    return scores + gl.sum(h1 * w1[None, :], axis=1)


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

    Rows an isc task scores: a request's (the plan's chain) for a Full
    source, whose rows read the same keys; one for a Reindex source.
    """
    return 1 if cand >= 0 else plan.plan.chain


@gluon.jit
def _load_pages(ops, row, first, S: gl.constexpr, t0, pages_smem):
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
def isc_stage(mb, task, ops, FRESH: gl.constexpr, STAGE: gl.constexpr):
    """Run task ``task`` of isc: score a group's key chunks.

    Task ``task`` of isc: chunks ``task % S``, ``+ S`` .. of the scored
    keys of the ``G`` rows of group ``task // S``: the keys load once, by
    the group's row of most visible keys, for every row of its request.
    With ``FRESH`` (a KV source, whose compressor writes its rows in this
    launch) it waits for them and reads the keys past the caches. The key
    addresses (and without ``FRESH`` the first keys) load before the wait
    on the query; a tile's keys load under the previous tile's scores.
    """
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    G: gl.constexpr = group_rows(mb.plan, ops.CAND)
    S: gl.constexpr = schedule.stage_tasks(mb.plan, "isc") // (R // G)
    NW: gl.constexpr = gl.num_warps()
    CACHE: gl.constexpr = ".cv" if FRESH else ""
    FULL: gl.constexpr = ops.CAND < 0
    gl.static_assert(CHUNK == BLOCK_N)
    group = task // S
    split = task % S
    r0 = group * G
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
    first = split * CHUNK
    tiles = gl.cdiv(gl.maximum(lead_end - first, 0), S * CHUNK)
    pl: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    pages_smem = gl.allocate_shared_memory(
        gl.int32, [PAGE_TILES * (BLOCK_N // PAGE)], pl
    )
    if FULL:
        _load_pages(ops, lead, first, S, 0, pages_smem)
        rows = _tile_rows_lds(ops, pages_smem, 0, first, lead_end, lead_vis, layouts[2])
    else:
        rows = _tile_rows(ops, lead, first, lead_end, lead_vis, layouts[2])
    if not FRESH:
        key, key_scales, live = _tile_load(
            ops, rows, mfma, layouts[2], layouts[4], CACHE
        )
    lanes: gl.constexpr = mailbox.lane_layout(NW)
    f = gl.minimum(gl.arange(0, 64 * NW, lanes), QUERY_TASKS - 1)
    mb.poll_flags("iqf", f)
    gl.barrier()
    if FRESH:
        wait_rows(mb, R)
        key, key_scales, live = _tile_load(
            ops, rows, mfma, layouts[2], layouts[4], CACHE
        )
    mb.stamp(STAGE, trace.READY)
    if tiles > 0:
        # One row's queries in registers; a group's in LDS, loaded a row at a
        # time (their registers would spill).
        ql: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
        # A head's values contiguous: an MFMA lane reads 16 of them.
        qvl: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0, 1])
        wl: gl.constexpr = gl.BlockedLayout([1, 1], [1, 64], [1, NW], [1, 0])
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
                    w_smem = gl.allocate_shared_memory(gl.float32, [1, GROUP], ql)
                    v_smem.store(qv)
                    s_smem.store(qsc)
                    w_smem.store(qwt)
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
            next_tile = first + step * (S * CHUNK)
            next_end = gl.where(step < tiles, lead_end, 0)
            if FULL:
                if (step % PAGE_TILES == 0) & (step < tiles):
                    _load_pages(ops, lead, first, S, step, pages_smem)
                nrows = _tile_rows_lds(
                    ops, pages_smem, step, next_tile, next_end, lead_vis, layouts[2]
                )
            else:
                nrows = _tile_rows(ops, lead, next_tile, next_end, lead_vis, layouts[2])
            nkey, nkey_scales, nlive = _tile_load(
                ops, nrows, mfma, layouts[2], layouts[4], CACHE
            )
            for i in gl.static_range(G):
                r = r0 + i
                vis, end = limits[i]
                if G == 1:
                    q0, s0, w0, q1, s1, w1, same = queries[i]
                else:
                    same, v0, sc0, wt0, v1, sc1, wt1 = queries[i]
                    q0 = v0.load(layouts[1])
                    s0 = sc0.load(layouts[3])
                    w0 = _weights_layout(wt0.load(wl), mfma)
                    q1 = v1.load(layouts[1])
                    s1 = sc1.load(layouts[3])
                    w1 = _weights_layout(wt1.load(wl), mfma)
                if same:
                    row_live = live
                    if FULL:
                        # The lead's live keys past this row's visible rows.
                        row_live = row_live & (tile + cols < vis)
                    scores = _score(q0, s0, w0, q1, s1, w1, key, key_scales, mfma)
                else:
                    k2, ks2, row_live = _tile_keys(
                        ops, r, tile, end, vis, mfma, layouts[2], layouts[4], CACHE
                    )
                    scores = _score(q0, s0, w0, q1, s1, w1, k2, ks2, mfma)
                # One owner a score, in 16-byte stores.
                out = gl.convert_layout(gl.where(row_live, scores, -float("inf")), ol)
                store_wt(
                    ops.logits + r.to(gl.int64) * ops.width + tile,
                    ocols,
                    out,
                    mask=tile + ocols < end,
                )
            tile = next_tile
            key = nkey
            key_scales = nkey_scales
            live = nlive
    mb.raise_flag("scf", mb.row_offset(r0) + split)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _wait_scores(mb, ops, row):
    """Wait until every isc task of row ``row``'s group has scored it."""
    R: gl.constexpr = schedule.rows(mb.plan)
    G: gl.constexpr = group_rows(mb.plan, ops.CAND)
    S: gl.constexpr = schedule.stage_tasks(mb.plan, "isc") // (R // G)
    lanes: gl.constexpr = mailbox.lane_layout(gl.num_warps())
    f = gl.minimum(gl.arange(0, 64 * gl.num_warps(), lanes), S - 1)
    mb.poll_flags("scf", mb.row_offset(row // G * G) + f)
    gl.barrier()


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
def isl_stage(mb, task, ops, STAGE: gl.constexpr):
    """Run task ``task`` of isl: the top 512 of a chunk.

    Task ``task`` of isl: the top 512 of chunk ``task % C`` of row ``task
    // C``'s logits, as the row's final select's candidates.
    """
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    C: gl.constexpr = schedule.stage_tasks(mb.plan, "isl") // R
    NW: gl.constexpr = gl.num_warps()
    row = task // C
    chunk = task % C
    _wait_scores(mb, ops, row)
    mb.stamp(STAGE, trace.READY)
    cw = _chunk_width(ops, row, C)
    indexer.select_program(
        task.to(gl.int64),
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
    c = load_cv(ops.local + task.to(gl.int64) * TOPK, j)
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
    at = row.to(gl.int64) * (C * TOPK) + chunk * TOPK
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
def _merge_select(mb, row, ops, STAGE: gl.constexpr):
    """Select a Full source row's top 512 from its chunks' picks.

    imr's select of a Full source's row ``row``: the top 512 of its
    chunks' picks (isl's), position-sorted.
    """
    R: gl.constexpr = schedule.rows(mb.plan)
    C: gl.constexpr = schedule.stage_tasks(mb.plan, "isl") // R
    NW: gl.constexpr = gl.num_warps()
    lanes: gl.constexpr = mailbox.lane_layout(NW)
    f = gl.minimum(gl.arange(0, 64 * NW, lanes), C - 1)
    mb.poll_flags("slf", mb.row_offset(row) + f)
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    fl: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    CP: gl.constexpr = triton.next_power_of_2(C)
    fc = gl.arange(0, CP, layout=fl)
    floor = gl.max(
        load_cv(ops.floors + row * C, fc, mask=fc < C, other=-float("inf")), axis=0
    )
    indexer.select_program(
        row.to(gl.int64),
        ops.picks,
        ops.picks,
        ops.picks,
        ops.rows_out,
        ops.lens_out,
        C * TOPK,
        0,
        TOPK,
        0,
        C * TOPK,
        TOPK,
        TOPK,
        ops.ids,
        C * TOPK,
        0,
        1,
        TOPK,
        False,
        False,
        True,
        False,
        11,
        NW,
        512,
        256,
        True,
        ".cv",
        floor,
        ops.logits,
        False,
    )


@gluon.jit
def _cand_select(mb, row, ops, STAGE: gl.constexpr):
    """Select a Reindex source row's top 512 from its candidates.

    imr's select of a Reindex source's row ``row``: the top 512 of its
    candidates' scores (isc's), position-sorted (the candidate blocks
    ascend).
    """
    _wait_scores(mb, ops, row)
    mb.stamp(STAGE, trace.READY)
    indexer.select_program(
        row.to(gl.int64),
        ops.logits,
        ops.candidates,
        ops.visible,
        ops.rows_out,
        ops.lens_out,
        ops.width,
        ops.cand_stride,
        TOPK,
        1,
        ops.CAND * BLOCK_ROWS,
        TOPK,
        TOPK,
        ops.logits,
        0,
        0,
        1,
        TOPK,
        True,
        False,
        False,
        False,
        11,
        gl.num_warps(),
        512,
        256,
        True,
        ".cv",
        -float("inf"),
        ops.logits,
        False,
    )


@gluon.jit
def imr_stage(mb, row, ops, STAGE: gl.constexpr):
    """Run row ``row`` of imr: the final top 512 and its slots.

    Row ``row`` of imr: the top 512 of its chunks' picks (a Reindex
    source's: of its candidates' scores), position-sorted, and their global
    cache slots.
    """
    mb.stamp(STAGE, trace.START)
    NW: gl.constexpr = gl.num_warps()
    if schedule.has_stage(mb.plan, "isl"):
        _merge_select(mb, row, ops, STAGE)
    else:
        _cand_select(mb, row, ops, STAGE)
    # The select's stores land before another wave reads them back.
    _extern.release_wait_vmem()
    gl.barrier()
    # global_slots: the selected rows' slots in the owner's global cache.
    L: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    j = gl.arange(0, TOPK, layout=L)
    logical = load_cv(ops.rows_out + row.to(gl.int64) * TOPK, j).to(gl.int64)
    position = gl.load(ops.positions + row).to(gl.int64)
    request = gl.load(ops.requests + row).to(gl.int64)
    valid = (logical >= 0) & (logical < (position + 1) // ops.RATIO)
    column = logical // PAGE
    valid = (
        valid
        & (request >= 0)
        & (request < ops.slot_table_rows)
        & (column < ops.slot_table_cols)
    )
    page = gl.load(
        ops.slot_table + request * ops.slot_table_stride + column,
        mask=valid,
        other=-1,
    ).to(gl.int64)
    valid = valid & (page >= 1) & (page < ops.slot_pages)
    slot = gl.where(valid, page * PAGE + logical % PAGE, -1)
    gl.store(ops.slots_out + row.to(gl.int64) * TOPK + j, slot.to(gl.int32))
    mb.stamp(STAGE, trace.END)


@gluon.jit
def ibm_stage(mb, task, ops, STAGE: gl.constexpr):
    """Run task ``task`` of ibm: block maxima of a row's chunk.

    Task ``task`` of ibm: the maxima of a C-th of row ``task // C``'s
    visible 8-row blocks (``gluon_dsv41_index_block_max_gfx950``).
    """
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    C: gl.constexpr = schedule.stage_tasks(mb.plan, "ibm") // R
    NW: gl.constexpr = gl.num_warps()
    row = task // C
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
def ibs_stage(mb, row, ops, STAGE: gl.constexpr):
    """Run row ``row`` of ibs: its best blocks.

    Row ``row`` of ibs: its best ``cand_capacity`` blocks, position-sorted
    (``index_block_select``).
    """
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    C: gl.constexpr = schedule.stage_tasks(mb.plan, "ibm") // R
    NW: gl.constexpr = gl.num_warps()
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
