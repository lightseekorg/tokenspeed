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
"""The front and the index selection of a GLM-5.3 indexer layer in one launch.

The stages of ``index_front.py``, then those of ``index_topk.py``, with the
index queries, their scales and the head weights handed over as words. What a
launch of its own would wait for is here before the query is:

* A CTA loads its first page ids at the start, and its first keys after its
  last projection, so that they delay no weight and no latent.
* The absorption runs after the scoring. Only the layer's next launch reads
  the absorbed query, and a score task that starts late holds up the selection.

**New keys.** The keys come into LDS before the launch's own index keys are in
memory, so a task may get the bytes of the time before. The stage ik sends each
key as words too, and the task that the deal gives this key puts them over the
loaded bytes (:meth:`LaunchQueries.renew`). A selector that scores a task's keys
again does the same: memory that another CTA wrote in this launch need not be
visible to it, which holds for the queries as well.
"""

from __future__ import annotations

import functools
from dataclasses import replace

import torch
from tokenspeed_kernel_amd._extern import (
    extern_compile_options,
    wave_ballot_i64,
)
from tokenspeed_kernel_amd._triton import aggregate, gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel import (
    code_warm,
    mailbox,
    schedule,
    trace,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5 import (
    attn_layer,
    attn_proj,
    attn_words,
    dims,
    index_front,
    index_proj,
    index_topk,
    tag,
    topk_score,
    wave_lds,
    words,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5.index_plane import (
    HEADS,
    KEY_DIM,
    PAGE,
    PAGE_BYTES,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5.topk_score import (
    NW,
    RING,
    STEP,
    TASKS,
    group_first,
    group_rows,
    lanes,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5.topk_select import select_stage
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Plan, Stage

# "absorb" is the attention's stage "abs", which here runs after the scoring.
ORDER = (
    *("code", "rms", "qa", "ikw", "kvn", "ik", "qb", "iqb", "iq"),
    *("score", "absorb", "select"),
)
CODE_WORDS = index_proj.CODE_WORDS
IQ_HEADS = index_proj.IQ_HEADS


def _placement(d: dims.Dims, rows: int) -> dict[str, int]:
    """First CTA of each stage. No task of the chain that the query waits for
    shares its CTA with an earlier one that ends late: the RMS stays off the
    CTAs that read the code, and iq off those of the new keys. The absorption
    stays off the CTAs of iq, the last to score, and off the selectors'.

    iq takes a block of CTAs behind the key's stages. The last block of that
    size holds kvn, the RMS and the code's reads. Where qb and iqb fill the
    grid, the key's stages share qb's CTAs, which only the absorption waits
    for. There iq and the absorption stay behind the first CTAs, the
    selectors'."""
    front = index_front.placement(d, rows)
    iq = index_proj.IQ_TASKS
    if index_front.fills_grid(d):
        ikw = int(index_proj.IKW_SLICES) * int(index_proj.IKW_TILES)
        places = {
            "ikw": front["qb"], "ik": front["qb"] + ikw, "iq": 2 * iq, "abs": 3 * iq
        }  # fmt: skip
    else:
        places = {"ik": front["ikw"], "iq": dims.GRID - 2 * iq, "abs": front["iqb"]}
    return front | places | {"rms": dims.GRID - index_front.CODE_TASKS - 1}


@functools.cache
def index_select_plan(d: dims.Dims, rows: int, chain: int) -> Plan:
    """The plan of ``rows`` token rows, requests of ``chain`` tokens each, for
    the shapes that ``index_topk.py`` serves."""
    if rows % chain or not (
        1 <= rows // chain <= index_topk.MAX_REQS and 1 <= chain <= index_topk.MAX_CHAIN
    ):
        raise ValueError(f"no launch for {rows} rows in requests of {chain}")
    base = _placement(d, rows)
    every = index_front.every_stage(d, rows, base) + (
        Stage("score", dims.GRID, 0, reads=("ikey", "iqry", "iqsc")),
        Stage("select", rows, 0, reads=("ikey", "iqry", "iqsc")),
    )
    every = tuple(replace(s, name="absorb") if s.name == "abs" else s for s in every)
    stages, regions = attn_layer.cut(
        every, attn_layer.regions(d) + index_proj.regions(), ORDER
    )
    by_name = {s.name: s for s in stages}
    tasks = index_front.CODE_TASKS
    by_name["code"] = Stage("code", tasks, dims.GRID - tasks)
    return Plan(
        grid=dims.GRID,
        stages=tuple(by_name[name] for name in ORDER),
        regions=regions,
        rows=rows,
        chain=chain,
        dims=d,
    )


@aggregate
class LaunchQueries:
    """The queries and the new keys of this launch, from its words. The other
    source of queries is ``topk_score.MemoryQueries``."""

    mb: object  # mailbox.Mailbox
    local: object  # attn_words.Local
    slots: gl.tensor  # int64 [R] the rows' slots of the plane
    table: gl.tensor  # int32 [requests, table_width] the pages
    table_width: gl.tensor
    queries: object  # LDS of each request's queries, by group
    factors: object  # LDS, FP32 [512]: weight * query scale by row and head
    fresh: object  # LDS, int64 [REQS, 64]: a request's two new keys (new_keys)
    news: object  # which of them exist, two bits a request, from take()

    @gluon.jit
    def _factor_words(self, row, head):
        """The places of the scale and the weight of ``head`` in ``row``."""
        P: gl.constexpr = self.mb.plan
        return (
            index_proj.scale_at(self.local, P, head // IQ_HEADS, row),
            self.local.at(P, "ikey", row, index_proj.KEY_WEIGHTS + head // 2),
        )

    @gluon.jit
    def _factors(self, two, head):
        """Weight * query scale of ``head`` from its two words."""
        s0, s1 = attn_words.unpack_f32(two[0])
        w0, w1 = attn_words.unpack_f32(two[1])
        return gl.where(head % 2 == 0, s0 * w0, s1 * w1)

    @gluon.jit
    def follow(self, f, starts, REQS: gl.constexpr, CHAIN: gl.constexpr):
        """Nothing: all queries are in LDS before the first step."""

    @gluon.jit
    def load(self, r, CHAIN: gl.constexpr):
        """Request ``r``'s ``(MFMA operands, weight * query scale of each
        head)`` by group."""
        GROUPS: gl.constexpr = group_rows(CHAIN)
        dot: gl.constexpr = gl.DotOperandLayout(0, topk_score.score_layout(), 16)
        operands = ()
        factors = ()
        for g in gl.static_range(len(GROUPS)):
            operands += (self.queries[r][g].load(dot),)
            m = gl.arange(
                0, GROUPS[g] * HEADS, gl.SliceLayout(1, topk_score.score_layout())
            )
            first = (r * CHAIN + group_first(CHAIN, g)) * HEADS
            factors += (self.factors.gather(first + m, axis=0),)
        return operands, factors

    @gluon.jit
    def row(self, row):
        """Row ``row``'s query and head weights for a selector that scores."""
        P: gl.constexpr = self.mb.plan
        layout: gl.constexpr = gl.BlockedLayout([1, 1], [4, 16], [NW, 1], [1, 0])
        c = gl.arange(0, CODE_WORDS, gl.SliceLayout(0, layout))[None, :]
        m = gl.arange(0, HEADS, gl.SliceLayout(1, layout))[:, None]
        at = (self.local.at(P, "iqry", row, m * CODE_WORDS + c),)
        got = self.local.poll(self.mb, at, words.everyone())
        query = gl.allocate_shared_memory(
            gl.float8e4nv,
            [HEADS, KEY_DIM],
            gl.SwizzledSharedLayout(16, 1, KEY_DIM // 16, [1, 0]),
        )
        query.store(attn_words.unpack_e4m3(got[0]))
        gl.barrier()
        head = gl.arange(0, HEADS, gl.SliceLayout(1, topk_score.score_layout()))
        got = self.local.poll(self.mb, self._factor_words(row, head), words.everyone())
        dot: gl.constexpr = gl.DotOperandLayout(0, topk_score.score_layout(), 16)
        return query.load(dot), self._factors(got, head)

    @gluon.jit
    def new_keys(self, cta, req, request_keys, CHAIN: gl.constexpr):
        """The new keys that the deal gives to task ``cta``, of request
        ``req`` with ``request_keys`` keys.

        The new keys are the last ``CHAIN``, so they lie in two blocks of the
        deal, and a task has one key in each: the first half of a wave's lanes
        takes the one, the second half the other. Returns the places of
        a lane's word of ``ikey`` (the codes, then the scale), and whether the
        lane's key is there."""
        lane = gl.arange(0, 64 * NW, lanes()) % 64
        first = request_keys - CHAIN
        step, k = _step_of(first // TASKS * TASKS + lane // 32 * TASKS)
        place = topk_score.position(step, k, cta)
        new = (place >= first) & (place < request_keys) & (first >= 0)
        row = req * CHAIN + gl.where(new, place - first, 0)
        c = lane % 32
        c = gl.where(c < CODE_WORDS, c, index_proj.KEY_SCALE)
        at = self.local.at(self.mb.plan, "ikey", row, c)
        # A row whose slot is not this position's stores no key there.
        page = gl.minimum(gl.where(new, place, 0) // PAGE, self.table_width - 1)
        page = gl.load(self.table + req * self.table_width + page).to(gl.int64)
        slot = gl.load(self.slots + row).to(gl.int64)
        return at, new & (slot == page * PAGE + place % PAGE)

    @gluon.jit
    def renew(self, ring, place, cta, req, request_keys, step, CHAIN: gl.constexpr, FETCH: gl.constexpr):  # fmt: skip
        """Put the new keys in step ``step`` of task ``cta`` over the bytes
        that were loaded into place ``place`` of ``ring``. Request ``req`` has
        ``request_keys`` keys. With ``FETCH`` the task is not this CTA's, and
        its keys come from the words."""
        first, _ = _step_of(request_keys - CHAIN)
        if step >= first:
            if FETCH:
                at, new = self.new_keys(cta, req, request_keys, CHAIN)
                got = self.local.poll(self.mb, (at,), words.everyone())
                lane = gl.arange(0, 64 * NW, lanes()) % 64
                wave_lds.store_i64_all(self.fresh, 0, lane, got[0])
                news = _halves(new)
                _put(ring, place, self.fresh, 0, step, request_keys, news, CHAIN)
            else:
                news = self.news[req]
                _put(ring, place, self.fresh, req, step, request_keys, news, CHAIN)


@gluon.jit
def _halves(new):
    """Bit 0 and 1: whether ``new`` holds in the halves of a wave's lanes."""
    lanes_in = wave_ballot_i64(new.to(gl.int32))
    return wave_lds.scalar(((lanes_in & 1) | ((lanes_in >> 31) & 2)).to(gl.int32))


@gluon.jit
def _put(ring, place, fresh, at, step, request_keys, news, CHAIN: gl.constexpr):
    """The keys ``news`` of ``fresh[at]`` (:meth:`LaunchQueries.new_keys`) that
    belong to step ``step`` into place ``place`` of ``ring``."""
    if news != 0:
        gl.barrier()
        lane = gl.arange(0, 64 * NW, lanes())
        c = lane % CODE_WORDS
        for half in gl.static_range(2):
            its, k = _step_of((request_keys - CHAIN) // TASKS * TASKS + half * TASKS)
            if ((news >> half) & 1 != 0) & (its == step):
                codes = wave_lds.load_i64_all(fresh, at * 64 + half * 32, c)
                scale = wave_lds.load_i64_all(
                    fresh, at * 64 + half * 32 + CODE_WORDS, lane * 0
                )
                # A key's 16-byte chunks lie as in topk_score.key_lds().
                chunk = (c // 2) ^ (k % (KEY_DIM // 16))
                k = place * STEP + k
                wave_lds.store_i64_all(
                    ring[0], k * CODE_WORDS, chunk * 2 + c % 2, codes
                )
                wave_lds.store_i32_all(ring[1], k, lane * 0, scale.to(gl.int32))
        gl.barrier()


@gluon.jit
def _take(source, ring, run, REQS: gl.constexpr, CHAIN: gl.constexpr):
    """Wait for all queries and for the task's new keys, and put them into
    LDS: the queries and factors, and the keys over the bytes of the steps
    that are on their way. Returns ``LaunchQueries.news``."""
    P: gl.constexpr = source.mb.plan
    GROUPS: gl.constexpr = group_rows(CHAIN)
    task, lens, starts = run
    lane = gl.arange(0, 64 * NW, lanes())
    row = gl.minimum(lane // HEADS, REQS * CHAIN - 1)
    head = lane % HEADS
    at = source._factor_words(row, head)
    news = ()
    for r in gl.static_range(REQS):
        own, new = source.new_keys(task, r, lens[r], CHAIN)
        at += (own,)
        news += (new,)
    layout: gl.constexpr = gl.BlockedLayout([1, 1], [4, 16], [NW, 1], [1, 0])
    c = gl.arange(0, CODE_WORDS, gl.SliceLayout(0, layout))[None, :]
    for r in gl.static_range(REQS):
        for g in gl.static_range(len(GROUPS)):
            m = gl.arange(0, GROUPS[g] * HEADS, gl.SliceLayout(1, layout))[:, None]
            rows = r * CHAIN + group_first(CHAIN, g) + m // HEADS
            at += (source.local.at(P, "iqry", rows, m % HEADS * CODE_WORDS + c),)
    got = source.local.poll(source.mb, at, words.everyone())
    source.factors.store(source._factors(got, head))
    for r in gl.static_range(REQS):
        wave_lds.store_i64_all(source.fresh, r * 64, lane % 64, got[2 + r])
        for g in gl.static_range(len(GROUPS)):
            codes = attn_words.unpack_e4m3(got[2 + REQS + r * len(GROUPS) + g])
            source.queries[r][g].store(codes)
    gl.barrier()
    bits = ()
    for r in gl.static_range(REQS):
        bits += (_halves(news[r]),)
        if bits[r] != 0:
            gl.amd.cdna4.async_copy.wait_group(0)
            for f in gl.static_range(RING - 1):
                if (f >= starts[r]) & (f < starts[r + 1]):
                    _put(
                        ring, f, source.fresh, r, f - starts[r], lens[r], bits[r], CHAIN
                    )
    return bits


@gluon.jit
def _step_of(place):
    """The step that holds position ``place``, and the position's key in it:
    the inverse of ``topk_score.position`` but for the task."""
    return place // (STEP * TASKS), place // TASKS % STEP


@gluon.jit
def _first_loads(ids, seq_lens, block_table, table_width, task, REQS: gl.constexpr):
    """The first page ids into LDS and the requests' lengths. Returns the
    lengths and a value that a lane gets after its wave's page ids."""
    topk_score.copy_first_ids(ids, task, block_table, table_width, REQS)
    lane = gl.arange(0, 64 * NW, lanes())
    last = gl.load(block_table + gl.minimum(lane, table_width - 1))
    lens = ()
    for r in gl.static_range(REQS):
        lens += (gl.load(seq_lens + r).to(gl.int32),)
    return lens, last


@gluon.jit
def _first_keys(ring, keys, block_table, table_width, task, lens, last, REQS: gl.constexpr):  # fmt: skip
    """The first steps of keys, each a group of copies. Returns the lengths
    and the requests' first steps."""
    # asm: an empty template that takes the register of the wave's last load.
    # A wave's loads complete in the order of issue, so the page ids are in LDS.
    gl.inline_asm("", "=v,0", (last,), gl.int32, is_pure=False)
    lens, starts = topk_score.bounds(lens, table_width, REQS)
    gl.barrier()
    run = (task, lens, starts)
    for f in gl.static_range(RING - 1):
        topk_score.copy_step(keys, block_table, table_width - 1, ring, f, run, REQS)
        gl.amd.cdna4.async_copy.commit_group()
    return lens, starts


def _launch_metadata(grid, kernel, args):
    """The front's weights, and every page of the block tables as if it were
    full: the key counts are on the GPU."""
    rows = args["PLAN"].plan.rows
    pages = args["block_table"].numel()
    chosen = rows * int(index_topk.TOPK) * 4
    return {
        "name": f"{kernel.name} (rows={rows}, pages<={pages})",
        "bytes": index_front.weight_bytes(args["proj_ops"], args["index_ops"])
        + pages * int(PAGE_BYTES)
        + chosen,
    }


@gluon.jit(
    launch_metadata=_launch_metadata,
    do_not_specialize=(
        "kv_slots",
        "turns",
        "plane_slots",
        "index_turns",
        "table_width",
        "out_stride",
        "code_offset",
        "code_quads",
    ),
    # In a batch that also prefills, the decode requests start at any row.
    do_not_specialize_on_alignment=("seq_lens", "block_table", "out", "lens_out"),
)
def gluon_glm5_index_select_gfx950(
    local_words,
    counts,
    topk_words,
    proj_ops,
    index_ops,
    query,
    seq_lens,
    block_table,
    out,
    lens_out,
    kv_slots,
    turns,
    plane_slots,
    index_turns,
    table_width,
    out_stride,
    model_scale,
    trace_buf,
    code_offset,
    code_quads,
    PLAN: gl.constexpr,
    INPUT_EPS: gl.constexpr,
    LATENT_EPS: gl.constexpr,
    KEY_EPS: gl.constexpr,
):
    """The front and the selection of an indexer layer.

    Args:
        local_words: int64 [attn_words.buffer_words(plan)], zero when made.
        counts: int32 [grid] the launch counters (``tag.py``).
        topk_words: int64 [index_topk.WORDS], zero before every launch, which
            leaves them zero.
        proj_ops, index_ops, query, kv_slots, turns, plane_slots, index_turns:
            As for ``index_front.gluon_glm5_index_front_gfx950``.
        seq_lens, block_table, out, lens_out, table_width, out_stride,
            model_scale: As for ``index_topk.gluon_glm5_index_topk_gfx950``.
        trace_buf: None, or int64 [grid, trace.EVENTS, num_warps].
        code_offset, code_quads: This binary's ``code_warm.text_range``.
        PLAN: The plan key (``index_select_plan(...).key``).
        INPUT_EPS, LATENT_EPS, KEY_EPS: The epsilon of the input norm, of the
            two latent norms, and of the index key's norm.
    """
    CHAIN: gl.constexpr = schedule.chain(PLAN)
    REQS: gl.constexpr = schedule.rows(PLAN) // CHAIN
    pops = attn_proj.ProjOps(*proj_ops, kv_slots, turns)
    iops = index_proj.IndexOps(*index_ops, plane_slots, index_turns, KEY_EPS)
    keys = iops.plane.to(gl.pointer_type(gl.float8e4nv), bitcast=True)
    gl.static_assert(schedule.stage_tasks(PLAN, "score") == TASKS)
    task, _ = schedule.stage_task(PLAN, "score")
    ring = topk_score.key_buffers(REQS)
    lens, last = _first_loads(ring[2], seq_lens, block_table, table_width, task, REQS)
    # The order of the other loads is the attention launch's (attn_layer.py).
    qa_in = attn_layer.first_loads(pops, PLAN)
    count = tag.load_count(counts)
    stamps = trace.allocate(trace_buf)
    copy = tag.copy_of(count)
    mb = mailbox.Mailbox(local_words, tag.tag_of(count), PLAN, stamps)
    local = attn_words.Local(local_words, copy)
    attn_layer.attention_stages(
        mb, local, qa_in, pops, iops, None, None, query, 0, 0, code_offset,
        code_quads, None, INPUT_EPS, LATENT_EPS, None,
    )  # fmt: skip
    lens, starts = _first_keys(
        ring, keys, block_table, table_width, task, lens, last, REQS
    )
    gl.amd.hint.sched_barrier()
    t_iq, iq = schedule.stage_task(PLAN, "iq")
    if iq:
        index_proj.iq_stage(mb, local, t_iq, iops, "iq")
    gl.amd.hint.sched_barrier()

    mb.stamp("score", trace.START)
    memory = topk_score.score_buffers()
    topk_score.clear_scores(memory[0])
    sources = (
        mb, local, iops.slots, block_table, table_width,
        topk_score.query_buffers(REQS, CHAIN),
        gl.allocate_shared_memory(gl.float32, [64 * NW], topk_score.flat()),
        gl.allocate_shared_memory(gl.int64, [REQS * 64], topk_score.flat()),
    )  # fmt: skip
    run = (task, lens, starts)
    news = (0,) * REQS
    if starts[REQS] > 0:  # else no key is scored: short requests keep them all
        news = _take(LaunchQueries(*sources, None), ring, run, REQS, CHAIN)
    source = LaunchQueries(*sources, news)
    ranges = gl.allocate_shared_memory(gl.int64, [32], topk_score.flat())
    topk_score.score_requests(
        mb, topk_words, source, keys, block_table, table_width, ring, run, memory,
        model_scale, ranges, REQS, CHAIN,
    )  # fmt: skip
    gl.amd.hint.sched_barrier()
    t_ab, absorbs = schedule.stage_task(PLAN, "absorb")
    if absorbs:
        weights = attn_proj.abs_weights(t_ab, absorbs, pops, PLAN)
        attn_proj.abs_stage(mb, local, t_ab, pops, query, weights, "absorb")
    gl.amd.hint.sched_barrier()
    row, selects = schedule.stage_task(PLAN, "select")
    if selects:
        gl.barrier()
        select_stage(
            mb, topk_words, row, source, keys, block_table, table_width, lens, ranges,
            out, lens_out, out_stride, model_scale, REQS, CHAIN,
        )  # fmt: skip
    tag.store_next(counts, count)
    trace.flush(stamps, trace_buf)


def _call(plan, operands, trace_buf, options):
    """The compiled launch, its arguments and its keyword arguments."""
    (
        local_words, counts, topk_words, proj_ops, index_ops, query, seq_lens,
        block_table, out, lens_out,
    ) = operands  # fmt: skip
    proj = attn_proj.ProjTensors(*proj_ops)
    index = index_proj.IndexTensors(*index_ops)
    plane = index.plane
    if plane.shape[1] != int(PAGE_BYTES) or not plane.is_contiguous():
        raise ValueError(f"index plane pages of {tuple(plane.shape[1:])} bytes")
    if topk_words.dtype != torch.int64 or topk_words.numel() < index_topk.WORDS:
        raise ValueError(f"topk_words must hold {index_topk.WORDS} int64 words")
    if not (block_table.is_contiguous() and 0 < block_table.shape[1]):
        raise ValueError("the block table must be contiguous and hold pages")
    if block_table.shape[1] > index_topk.MAX_PAGES:
        raise ValueError(f"at most {index_topk.MAX_PAGES} pages a request")

    def args(code):
        return (
            local_words, counts, topk_words, proj, index, query, seq_lens, block_table,
            out, lens_out, proj.kv.shape[0], proj.cos_sin.shape[0],
            plane.shape[0] * int(PAGE), index.cos_sin.shape[0],
            block_table.shape[1], out.stride(0),
            float(options["softmax_scale"]), trace_buf, *code,
        )  # fmt: skip

    kwargs = dict(
        PLAN=plan.key,
        INPUT_EPS=options["input_eps"],
        LATENT_EPS=options["latent_eps"],
        KEY_EPS=options["key_eps"],
        num_warps=dims.NUM_WARPS,
        **extern_compile_options(),
    )
    kernel = gluon_glm5_index_select_gfx950.warmup(
        *args((0, 0)), grid=(plan.grid,), **kwargs
    )
    return kernel, args(code_warm.text_range(kernel)), kwargs


def compile_gluon_glm5_index_select_gfx950(
    plan: Plan,
    operands: tuple,
    trace_buf: torch.Tensor | None,
    *,
    softmax_scale: float,
    input_eps: float,
    latent_eps: float,
    key_eps: float,
):
    """Compile the launch that :func:`launch_gluon_glm5_index_select_gfx950`
    runs for the same arguments, run nothing, and return the compiled
    kernel."""
    options = dict(
        softmax_scale=softmax_scale,
        input_eps=input_eps,
        latent_eps=latent_eps,
        key_eps=key_eps,
    )
    return _call(plan, operands, trace_buf, options)[0]


def launch_gluon_glm5_index_select_gfx950(
    plan: Plan,
    operands: tuple,
    trace_buf: torch.Tensor | None,
    *,
    softmax_scale: float,
    input_eps: float,
    latent_eps: float,
    key_eps: float,
):
    """Run one launch and return the compiled kernel.

    Args:
        plan: :func:`index_select_plan` of the row count.
        operands: ``(local_words, counts, topk_words, proj_ops, index_ops,
            query, seq_lens, block_table, out, lens_out)`` of the kernel. The
            words, counts and all tensors up to ``query`` are those of
            ``index_front.launch_gluon_glm5_index_front_gfx950``, the others
            those of ``index_topk.launch_gluon_glm5_index_topk_gfx950``. Row
            ``t`` of a request holds the token at position ``seq_len - chain + t``.
        trace_buf: None, or the kernel's trace buffer.
        softmax_scale: Factor of every score.
        input_eps: The input norm's epsilon.
        latent_eps: The epsilon of the q and kv latent norms.
        key_eps: The epsilon of the index key's LayerNorm.
    """
    options = dict(
        softmax_scale=softmax_scale,
        input_eps=input_eps,
        latent_eps=latent_eps,
        key_eps=key_eps,
    )
    kernel, args, kwargs = _call(plan, operands, trace_buf, options)
    gluon_glm5_index_select_gfx950[(plan.grid,)](*args, **kwargs)
    return kernel


__all__ = [
    "ORDER",
    "LaunchQueries",
    "compile_gluon_glm5_index_select_gfx950",
    "gluon_glm5_index_select_gfx950",
    "index_select_plan",
    "launch_gluon_glm5_index_select_gfx950",
]
