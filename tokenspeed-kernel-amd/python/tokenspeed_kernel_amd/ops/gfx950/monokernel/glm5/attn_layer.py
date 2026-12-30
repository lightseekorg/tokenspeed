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
"""The attention launch of a GLM-5.3 layer: the layer input to the residual
after attention, in one launch of a CTA a CU.

Stages in plan order (each module's docstring has the math):

* ``attn_proj.py``: rms, qa, kvn, qb, abs: the fused latents with the input
  norm, the KV write, q_b, and the absorbed query.
* ``attn_core.py``: core, merge: the sparse core over the given slots, and the
  merge of its splits with w_vc.
* ``attn_out.py``: o: o_proj, its all-reduce and the residual add.

A layer that selects its own slots has the selection between abs and core. Its
stages from the core on are a launch of their own
(:func:`gluon_glm5_attn_back_gfx950`), on the absorbed query of an earlier one.
"""

from __future__ import annotations

import functools
from dataclasses import replace

import torch
from tokenspeed_kernel_amd._extern import extern_compile_options
from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel import (
    code_warm,
    mailbox,
    schedule,
    trace,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5 import (
    attn_core,
    attn_out,
    attn_proj,
    attn_words,
    dims,
    index_proj,
    tag,
    words,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Plan, Stage

ORDER = ("code", "rms", "qa", "kvn", "qb", "abs", "core", "merge", "o")
BACK = ("code", "core", "merge", "o")  # the stages after a layer's selection
# CTAs that first read the launch's code into the L2s (code_warm.py).
CODE_TASKS = 64
# First CTA of the abs stage: its tasks with weights end at the grid's last.
ABS_BASE = dims.GRID - int(attn_proj.ABS_TASKS)


def fitting_qb_tasks(d: dims.Dims, rows: int) -> int:
    """Tasks of 64 columns where they fit beside the core and the abs tasks
    with weights, else of 128."""
    fine = int(attn_proj.QB_SLICES) * d.attn // 64
    room = ABS_BASE - rows * int(attn_core.SPLITS)
    return fine if fine <= room else fine // 2


def placement(d: dims.Dims, rows: int) -> dict[str, int]:
    """First CTA of each stage.

    A CTA can have only so many loads in flight, and a poll waits for those
    before it. So qb, the core and the abs tasks with weights, whose loads all
    go out before the query arrives, share CTAs only where the grid is too
    small: there the core also takes the last of qb's (:func:`_keys_after_qb`).
    The abs tasks without weights wrap around onto the first CTAs.

    From CTA 0 on, the fewest merge tasks share a CTA with the core. Where the
    core shares qb's CTAs, the merge starts after those: a core task that waits
    for qb ends last."""
    qb = fitting_qb_tasks(d, rows)
    core = min(qb, ABS_BASE - rows * int(attn_core.SPLITS))
    return {
        "code": dims.GRID - CODE_TASKS,
        "rms": dims.GRID - 1,
        "qa": 0,
        # After the qa tasks, or on the last CTAs if those are too few.
        "kvn": min(
            int(attn_proj.QA_SLICES) * int(attn_proj.QA_TILES), dims.GRID - rows
        ),
        "qb": 0,
        "abs": ABS_BASE,
        "core": core,
        "merge": 0 if core == qb else qb,
        "o": 0,
    }


def stages(
    d: dims.Dims, rows: int, base: dict[str, int], qb_tasks: int
) -> tuple[Stage, ...]:
    """The stages in :data:`ORDER`, each from CTA ``base[name]`` on
    (:func:`placement`). ``qb_tasks``: the tiles of q_b, its columns in tiles of
    64 or 128 times four K slices (:func:`fitting_qb_tasks`)."""
    by_name = {
        s.name: s
        for s in (Stage("code", CODE_TASKS, base["code"]),)
        + attn_proj.stages(d, rows, base, qb_tasks)
        + attn_core.stages(d, rows, base)
        + attn_out.stages(base)
    }
    return tuple(by_name[name] for name in ORDER)


def regions(d: dims.Dims) -> tuple[tuple[str, int], ...]:
    """The words of a row, each region on whole cache lines of its own: a
    store that writes a part of a line costs far more than one that covers it."""
    line = 16
    each = attn_proj.regions(d) + attn_core.regions(d)
    return tuple((name, (size + line - 1) // line * line) for name, size in each)


def cut(
    every: tuple[Stage, ...],
    row_words: tuple[tuple[str, int], ...],
    names: tuple[str, ...],
) -> tuple[tuple[Stage, ...], tuple[tuple[str, int], ...]]:
    """The stages ``names`` out of ``every`` as a launch of their own, and the
    regions out of ``row_words`` that pass between them. The launch takes what the
    other stages wrote in tensors, and leaves what they read in tensors, so
    neither has a region."""
    kept = tuple(stage for stage in every if stage.name in names)
    read = {name for stage in kept for name in stage.reads}
    passed = read & {name for stage in kept for name in stage.writes}

    def own(of):
        return tuple(name for name in of if name in passed)

    return (
        tuple(replace(s, reads=own(s.reads), writes=own(s.writes)) for s in kept),
        tuple(region for region in row_words if region[0] in passed),
    )


@functools.cache
def attn_plan(d: dims.Dims, rows: int, chain: int) -> Plan:
    """The plan of ``rows`` token rows, requests of ``chain`` tokens each."""
    base = placement(d, rows)
    every = stages(d, rows, base, fitting_qb_tasks(d, rows))
    return _plan(d, rows, chain, every, regions(d))


@functools.cache
def back_plan(d: dims.Dims, rows: int, chain: int) -> Plan:
    """The plan of :func:`gluon_glm5_attn_back_gfx950`."""
    base = placement(d, rows)
    # Only the core comes before the merge here, so the merge starts after it.
    base["merge"] = (base["core"] + rows * int(attn_core.SPLITS)) % dims.GRID
    every = stages(d, rows, base, fitting_qb_tasks(d, rows))
    return _plan(d, rows, chain, *cut(every, regions(d), BACK))


def _plan(d, rows, chain, of, words_of_row) -> Plan:
    if not 1 <= rows <= dims.MAX_ROWS:
        raise ValueError(f"a launch serves 1 to {dims.MAX_ROWS} rows, got {rows}")
    return Plan(
        grid=dims.GRID,
        stages=of,
        regions=words_of_row,
        rows=rows,
        chain=chain,
        world=d.world,
        dims=d,
    )


def peer_table(d: dims.Dims) -> words.WordTable:
    """The peer regions' places in the word buffer on the symmetric heap."""
    return words.WordTable(attn_out.peer_regions(d))


@gluon.constexpr_function
def _keys_after_qb(plan):
    """Whether the core gathers its keys after the qb stage. qb's poll waits
    for every load before it, so on a CTA with both tasks the keys would delay
    the query that all core tasks wait for."""
    both = schedule.has_stage(plan, "qb") and schedule.has_stage(plan, "core")
    return both and schedule.share_ctas(plan, "qb", "core")


@gluon.constexpr_function
def _index_key_after_qb(plan):
    """Whether the index key follows the qb and iqb stages. More waits for
    their columns than for the key, so a CTA with both runs them first."""
    if not schedule.has_stage(plan, "ik"):
        return False
    share = schedule.share_ctas
    return share(plan, "ik", "qb") or share(plan, "ik", "iqb")


@gluon.constexpr_function
def _qb_weights_first(plan):
    """Whether qb's weights go out ahead of the qa stage: where the keys follow
    them, and for 4096 columns or more. Those take twice the weights of 2048 on
    as many CTAs, and would still be on their way when the q latents come.

    Beside the index q_b they follow the qa stage at every width: ahead of it
    they delay the index key's projection, which the same CTAs run."""
    if not schedule.has_stage(plan, "qb") or schedule.has_stage(plan, "iqb"):
        return False
    return _keys_after_qb(plan) or schedule.dims(plan).attn >= 4096


@gluon.jit
def first_loads(pops, PLAN: gl.constexpr):
    """The rows and the weights of this CTA's qa task, which
    :func:`attention_stages` takes. A kernel issues them before anything that
    waits, its count included."""
    got = ()
    if schedule.has_stage(PLAN, "qa"):
        task, active = schedule.stage_task(PLAN, "qa")
        rows = attn_proj.qa_rows(task, active, pops, PLAN)
        got = (rows, attn_proj.qa_weights(task, active, pops, PLAN))
    return got


@gluon.jit
def attention_stages(mb, local, qa_in, pops, iops, cops, oops, query, first, stride, code_offset, code_quads, SCALE: gl.constexpr, INPUT_EPS: gl.constexpr, LATENT_EPS: gl.constexpr, KV_WIDE: gl.constexpr,):  # fmt: skip
    """This CTA's tasks in those stages before ``o`` that ``mb.plan`` has, for
    every kernel that holds them. The kernel itself reads and advances the
    launch's count.

    Args:
        mb: The launch's mailbox. Its buffer has the peer words.
        local: The launch's local words.
        qa_in: :func:`first_loads`.
        pops, iops, cops, oops: The operands, or None where the plan has no
            stage that takes them. ``iops`` are those of an indexer layer's
            index stages (``index_proj.py``).
        query: None when the plan has both abs and core. With one of them,
            the absorbed query E4M3 ``[R, heads, 576]``, which abs writes or
            core reads. Such a core takes the rows' new keys from the cache.
        first, stride, code_offset, code_quads, SCALE, INPUT_EPS, LATENT_EPS,
            KV_WIDE: As for :func:`gluon_glm5_attn_gfx950`.

    Returns:
        The weights of the CTA's ``o`` task for ``attn_out.o_send``, and an
        empty tuple for a plan without ``o``.
    """
    PLAN: gl.constexpr = mb.plan
    A: gl.constexpr = schedule.dims(PLAN).attn
    # A CTA with both a qb and a core task has the most to load. A plan with
    # such CTAs starts qb's weights earlier and the keys and o's weights later.
    SHARED: gl.constexpr = _keys_after_qb(PLAN)
    if schedule.has_stage(PLAN, "qb"):
        t_qb, qb = schedule.stage_task(PLAN, "qb")
        SPAN: gl.constexpr = attn_proj.QB_SLICES * A // schedule.stage_tasks(PLAN, "qb")
    QB_FIRST: gl.constexpr = _qb_weights_first(PLAN)
    if QB_FIRST:
        if qb:
            qb_ws = attn_proj.qb_weights(t_qb, qb, pops.w_qb, pops.s_qb, A, SPAN)
        else:
            qb_ws = attn_proj.no_fp8_weights(
                attn_proj.Q_LORA // attn_proj.QB_SLICES, SPAN, attn_proj.GROUP // SPAN
            )
    # The weights of a CTA's tasks go out in the order their stages need them.
    # A wave's loads complete in the order of issue, so a wait also waits for
    # every load before it, and each load goes out early enough to land before
    # the poll that follows it would end anyway.
    if schedule.has_stage(PLAN, "ikw"):
        t_kw, ikw = schedule.stage_task(PLAN, "ikw")
        kw_rows = index_proj.ikw_rows(t_kw, ikw, pops, PLAN)
        kw_ws = index_proj.ikw_weights(t_kw, ikw, iops, PLAN)
    if schedule.has_stage(PLAN, "code"):
        t_code, code = schedule.stage_task(PLAN, "code")
        if code:
            code_warm.code_warm_stage(
                mb, t_code, schedule.stage_tasks(PLAN, "code"), mb.scratch,
                code_offset, code_quads, "code",
            )  # fmt: skip
    # A scheduling barrier between stages keeps each stage's loads and
    # registers in its own region.
    gl.amd.hint.sched_barrier()
    if schedule.has_stage(PLAN, "qa"):
        t_qa, qa = schedule.stage_task(PLAN, "qa")
        if qa:
            attn_proj.qa_stage(mb, local, t_qa, qa_in[0], qa_in[1], "qa")
        gl.amd.hint.sched_barrier()
    if schedule.has_stage(PLAN, "ikw"):
        if ikw:
            index_proj.ikw_stage(mb, local, t_kw, kw_rows, kw_ws, "ikw")
        gl.amd.hint.sched_barrier()
    # The zeros can follow the first product: they have to land before this
    # CTA sends its part of the output, and the polls before that wait for them.
    if schedule.has_stage(PLAN, "o"):
        attn_out.clear_peers(mb.scratch, first, stride, local.copy, PLAN)
    attn_words.clear_share(local, PLAN)
    if schedule.has_stage(PLAN, "rms"):
        _, rms = schedule.stage_task(PLAN, "rms")
        if rms:
            attn_proj.rms_stage(mb, local, pops, INPUT_EPS, "rms")
    if schedule.has_stage(PLAN, "iqb"):
        # No CTA has a task of both stages, so their weights take the same
        # registers.
        gl.static_assert(not schedule.share_ctas(PLAN, "qb", "iqb"))
        gl.static_assert(SPAN == index_proj.IQB_SPAN)
        t_iqb, iqb = schedule.stage_task(PLAN, "iqb")
        if qb:
            qb_ws = attn_proj.qb_weights(t_qb, qb, pops.w_qb, pops.s_qb, A, SPAN)
        else:
            qb_ws = attn_proj.qb_weights(
                t_iqb, iqb, iops.w_iq, iops.s_iq, index_proj.COLUMNS, SPAN
            )
    elif schedule.has_stage(PLAN, "qb") and not QB_FIRST:
        qb_ws = attn_proj.qb_weights(t_qb, qb, pops.w_qb, pops.s_qb, A, SPAN)
    if schedule.has_stage(PLAN, "abs"):
        t_ab, ab = schedule.stage_task(PLAN, "abs")
        ab_ws = attn_proj.abs_weights(t_ab, ab, pops, PLAN)
    gl.amd.hint.sched_barrier()
    if schedule.has_stage(PLAN, "core"):
        t_core, core = schedule.stage_task(PLAN, "core")
        lds = attn_core.core_buffers()
        if not SHARED:
            if core:
                attn_core.core_gather(mb, t_core, cops, lds, KV_WIDE, "core")
            gl.amd.hint.sched_barrier()
    if schedule.has_stage(PLAN, "kvn"):
        t_kv, kvn = schedule.stage_task(PLAN, "kvn")
        if kvn:
            attn_proj.kvn_stage(mb, local, t_kv, pops, query, LATENT_EPS, "kvn")
        gl.amd.hint.sched_barrier()
    KEY_LAST: gl.constexpr = _index_key_after_qb(PLAN)
    if schedule.has_stage(PLAN, "ik"):
        t_ik, ik = schedule.stage_task(PLAN, "ik")
        if not KEY_LAST:
            if ik:
                index_proj.ik_stage(mb, local, t_ik, iops, "ik")
            gl.amd.hint.sched_barrier()
    if schedule.has_stage(PLAN, "qb"):
        if qb:
            attn_proj.qb_stage(mb, local, t_qb, pops.w_qn, qb_ws, A, SPAN, "qp", "qb")
        gl.amd.hint.sched_barrier()
    if schedule.has_stage(PLAN, "iqb"):
        if iqb:
            attn_proj.qb_stage(
                mb, local, t_iqb, pops.w_qn, qb_ws, index_proj.COLUMNS, SPAN, "iqp",
                "iqb",
            )  # fmt: skip
        gl.amd.hint.sched_barrier()
    if KEY_LAST:
        if ik:
            index_proj.ik_stage(mb, local, t_ik, iops, "ik")
        gl.amd.hint.sched_barrier()
    if SHARED:
        if core:
            attn_core.core_gather(mb, t_core, cops, lds, KV_WIDE, "core")
        gl.amd.hint.sched_barrier()
    if schedule.has_stage(PLAN, "abs"):
        if ab:
            attn_proj.abs_stage(mb, local, t_ab, pops, query, ab_ws, "abs")
        gl.amd.hint.sched_barrier()
    if schedule.has_stage(PLAN, "merge"):
        t_mg, merge = schedule.stage_task(PLAN, "merge")
        mg_ws = attn_core.merge_weights(t_mg, merge, cops, PLAN)
    if schedule.has_stage(PLAN, "o"):
        t_o, o_active = schedule.stage_task(PLAN, "o")
        if SHARED:
            # Behind keys that went out late, o's weights would hold up the
            # core's poll for its query, so they follow the core stage.
            late = qb & core
            if late:
                o_ws = attn_proj.no_fp8_weights(A, attn_out.SPAN, attn_proj.KS)
            else:
                o_ws = attn_out.o_weights(t_o, o_active, oops, PLAN)
        else:
            o_ws = attn_out.o_weights(t_o, o_active, oops, PLAN)
    else:
        o_ws = ()
    gl.amd.hint.sched_barrier()
    if schedule.has_stage(PLAN, "core"):
        if core:
            attn_core.core_stage(mb, local, t_core, cops, query, lds, SCALE, "core")
        gl.amd.hint.sched_barrier()
    if SHARED and schedule.has_stage(PLAN, "o"):
        if late:
            o_ws = attn_out.o_weights(t_o, o_active, oops, PLAN)
        gl.amd.hint.sched_barrier()
    if schedule.has_stage(PLAN, "merge"):
        if merge:
            attn_core.merge_stage(mb, local, t_mg, mg_ws, "merge")
        gl.amd.hint.sched_barrier()
    return o_ws


def launch_metadata(grid, kernel, args):
    """The bytes and FLOPs of the plan's products, the rows and the keys read
    for the most slots a request can select."""
    plan = args["PLAN"].plan
    d, rows = plan.dims, plan.rows
    latents, slots = int(attn_core.LATENT), int(attn_core.TOPK)
    key = int(attn_core.KV_DIM)
    fp8 = d.attn * d.hidden if plan.has_stage("o") else 0
    bf16 = d.attn * latents if plan.has_stage("merge") else 0
    if plan.has_stage("qa"):
        fp8 += d.hidden * int(attn_proj.LATENTS) + int(attn_proj.Q_LORA) * d.attn
        bf16 += d.heads * int(attn_proj.NOPE) * latents
    keys = slots * key if plan.has_stage("core") else 0
    pairs = d.heads * slots * (key + latents) if plan.has_stage("core") else 0
    return {
        "name": kernel.name,
        "flops": 2 * rows * (fp8 + bf16 + pairs),
        "bytes": fp8 + 2 * bf16 + rows * (keys + 4 * d.hidden),
    }


@gluon.jit
def _launch(local_words, wbuf, counts, bases, first, stride, pops, cops, oops, query, trace_buf, code_offset, code_quads, PLAN: gl.constexpr, RANK: gl.constexpr, SCALE: gl.constexpr, INPUT_EPS: gl.constexpr, LATENT_EPS: gl.constexpr, KV_WIDE: gl.constexpr,):  # fmt: skip
    """The body of this module's kernels. ``query``: as for
    :func:`attention_stages`."""
    W: gl.constexpr = schedule.world(PLAN)
    # The launch's count comes after the first rows and weights: only the
    # stores of their product need it. Every wave loads the count, and uses it
    # before the barrier in ``tag.store_next``, so no wave can read the next
    # launch's.
    qa_in = first_loads(pops, PLAN)
    count = tag.load_count(counts)
    table = trace.allocate(trace_buf)
    copy = tag.copy_of(count)
    peers = mailbox.load_peers(bases, RANK, copy, W)
    mb = mailbox.Mailbox(wbuf, tag.tag_of(count), PLAN, table, peers)
    local = attn_words.Local(local_words, copy)
    o_ws = attention_stages(
        mb, local, qa_in, pops, None, cops, oops, query, first, stride, code_offset,
        code_quads, SCALE, INPUT_EPS, LATENT_EPS, KV_WIDE,
    )  # fmt: skip
    if schedule.has_stage(PLAN, "o"):
        t_o, _ = schedule.stage_task(PLAN, "o")
        values, residual = attn_out.o_receive(mb, local, t_o, oops, "o")
        attn_out.o_send(mb, t_o, values, o_ws, first, stride, copy, RANK, "o")
        rows = attn_out.o_reduce(mb, t_o, residual, first, stride, copy)
        attn_out.o_store(mb, t_o, rows, oops, "o")
    tag.store_next(counts, count)
    trace.flush(table, trace_buf)


@gluon.jit(
    launch_metadata=launch_metadata,
    do_not_specialize=(
        "first",
        "stride",
        "kv_slots",
        "turns",
        "code_offset",
        "code_quads",
    ),
)
def gluon_glm5_attn_gfx950(
    local_words,
    wbuf,
    counts,
    bases,
    first,
    stride,
    proj_ops,
    core_ops,
    out_ops,
    kv_slots,
    turns,
    trace_buf,
    code_offset,
    code_quads,
    PLAN: gl.constexpr,
    RANK: gl.constexpr,
    SCALE: gl.constexpr,
    INPUT_EPS: gl.constexpr,
    LATENT_EPS: gl.constexpr,
    KV_WIDE: gl.constexpr,
):
    """One rank's attention launch.

    Args:
        local_words: int64 [attn_words.buffer_words(plan)], zero when made.
        wbuf: int64 peer words on the group's symmetric heap, zero when made.
        counts: int32 [grid] the launch counters (``tag.py``).
        bases: int64 [world] symmetric heap bases of the group.
        first, stride: The place of the ``apart`` region (``peer_table``).
        proj_ops, core_ops: attn_proj.ProjTensors and attn_core.CoreTensors.
        out_ops: The tensors of attn_out.OutOps in order.
        kv_slots, turns: The slots of the cache and the positions of the
            rotary table, the last fields of those operands.
        trace_buf: None, or int64 [grid, trace.EVENTS, num_warps].
        code_offset, code_quads: This binary's ``code_warm.text_range``.
        PLAN: The plan key (``attn_plan(...).key``).
        RANK: This rank in the group.
        SCALE: The softmax scale.
        INPUT_EPS, LATENT_EPS: The epsilon of the input norm, and of the two
            latent norms.
        KV_WIDE: Whether the cache needs 64-bit offsets.
    """
    pops = attn_proj.ProjOps(*proj_ops, kv_slots, turns)
    cops = attn_core.CoreOps(*core_ops, kv_slots)
    oops = attn_out.OutOps(*out_ops)
    _launch(
        local_words, wbuf, counts, bases, first, stride, pops, cops, oops, None,
        trace_buf, code_offset, code_quads, PLAN, RANK, SCALE, INPUT_EPS, LATENT_EPS,
        KV_WIDE,
    )  # fmt: skip


@gluon.jit(
    launch_metadata=launch_metadata,
    do_not_specialize=("first", "stride", "kv_slots", "code_offset", "code_quads"),
)
def gluon_glm5_attn_back_gfx950(
    local_words,
    wbuf,
    counts,
    bases,
    first,
    stride,
    query,
    core_ops,
    out_ops,
    kv_slots,
    trace_buf,
    code_offset,
    code_quads,
    PLAN: gl.constexpr,
    RANK: gl.constexpr,
    SCALE: gl.constexpr,
    KV_WIDE: gl.constexpr,
):
    """One rank's attention launch from the core on (``back_plan``). An
    earlier launch has left the absorbed ``query``, E4M3 ``[R, heads, 576]``,
    and has added the rows' keys to the cache. The other arguments are those
    of :func:`gluon_glm5_attn_gfx950`; the words and the counters are this
    launch's own."""
    cops = attn_core.CoreOps(*core_ops, kv_slots)
    oops = attn_out.OutOps(*out_ops)
    _launch(
        local_words, wbuf, counts, bases, first, stride, None, cops, oops, query,
        trace_buf, code_offset, code_quads, PLAN, RANK, SCALE, None, None, KV_WIDE,
    )  # fmt: skip


def _call(plan, operands, trace_buf, options):
    """The compiled launch, its arguments and its keyword arguments."""
    local_words, wbuf, counts, bases, proj_ops, core_ops, out_ops = operands
    table = peer_table(plan.dims)
    kv_slots, turns = core_ops[0].shape[0], proj_ops[-1].shape[0]
    proj_ops = attn_proj.ProjTensors(*proj_ops)
    core_ops = attn_core.CoreTensors(*core_ops)
    args = (
        local_words, wbuf, counts, bases, table.offset("apart"),
        table.copy_words("apart"), proj_ops, core_ops, out_ops, kv_slots, turns,
        trace_buf,
    )  # fmt: skip
    kwargs = dict(
        INPUT_EPS=options["input_eps"],
        LATENT_EPS=options["latent_eps"],
        **_constants(plan, kv_slots, options),
    )
    return _with_code(gluon_glm5_attn_gfx950, plan, args, kwargs)


def _back_call(plan, operands, trace_buf, options):
    """:func:`_call` of the launch from the core on."""
    local_words, wbuf, counts, bases, query, core_ops, out_ops = operands
    table = peer_table(plan.dims)
    kv_slots = core_ops[0].shape[0]
    core_ops = attn_core.CoreTensors(*core_ops)
    args = (
        local_words, wbuf, counts, bases, table.offset("apart"),
        table.copy_words("apart"), query, core_ops, out_ops, kv_slots, trace_buf,
    )  # fmt: skip
    kwargs = _constants(plan, kv_slots, options)
    return _with_code(gluon_glm5_attn_back_gfx950, plan, args, kwargs)


def _constants(plan, kv_slots, options):
    return dict(
        PLAN=plan.key,
        RANK=options["rank"],
        SCALE=options["softmax_scale"],
        KV_WIDE=attn_core.cache_is_wide(kv_slots),
        num_warps=dims.NUM_WARPS,
        **extern_compile_options(),
    )


def _with_code(kernel, plan, args, kwargs):
    """``args`` with the place of the compiled kernel's code at their end."""
    compiled = kernel.warmup(*args, 0, 0, grid=(plan.grid,), **kwargs)
    code = code_warm.text_range(compiled) if plan.has_stage("code") else (0, 0)
    return compiled, (*args, *code), kwargs


def compile_gluon_glm5_attn_gfx950(
    plan: Plan,
    operands: tuple,
    trace_buf: torch.Tensor | None,
    *,
    rank: int,
    softmax_scale: float,
    input_eps: float,
    latent_eps: float,
):
    """Compile the launch that :func:`launch_gluon_glm5_attn_gfx950` runs for
    the same arguments, run nothing, and return the compiled kernel. A launch
    waits for its peers, so every rank compiles before the first one."""
    options = dict(
        rank=rank,
        softmax_scale=softmax_scale,
        input_eps=input_eps,
        latent_eps=latent_eps,
    )
    return _call(plan, operands, trace_buf, options)[0]


def launch_gluon_glm5_attn_gfx950(
    plan: Plan,
    operands: tuple,
    trace_buf: torch.Tensor | None,
    *,
    rank: int,
    softmax_scale: float,
    input_eps: float,
    latent_eps: float,
) -> None:
    """Run one attention launch on this rank.

    Args:
        plan: :func:`attn_plan` of the row count.
        operands: ``(local_words, wbuf, counts, bases, proj_ops, core_ops,
            out_ops)`` of the kernel. The cache ``[slots, 576]`` is
            ``core_ops[0]`` and the rotary table the last of ``proj_ops``. A
            padding row may have a position or a cache slot outside them.
        trace_buf: None, or the kernel's trace buffer.
        rank: This rank in the group.
        softmax_scale: The attention layer's scale.
        input_eps: The input norm's epsilon.
        latent_eps: The epsilon of the q and kv latent norms.
    """
    options = dict(
        rank=rank,
        softmax_scale=softmax_scale,
        input_eps=input_eps,
        latent_eps=latent_eps,
    )
    _, args, kwargs = _call(plan, operands, trace_buf, options)
    gluon_glm5_attn_gfx950[(plan.grid,)](*args, **kwargs)


def compile_gluon_glm5_attn_back_gfx950(
    plan: Plan,
    operands: tuple,
    trace_buf: torch.Tensor | None,
    *,
    rank: int,
    softmax_scale: float,
):
    """:func:`compile_gluon_glm5_attn_gfx950` for the launch from the core
    on."""
    options = dict(rank=rank, softmax_scale=softmax_scale)
    return _back_call(plan, operands, trace_buf, options)[0]


def launch_gluon_glm5_attn_back_gfx950(
    plan: Plan,
    operands: tuple,
    trace_buf: torch.Tensor | None,
    *,
    rank: int,
    softmax_scale: float,
) -> None:
    """Run one attention launch from the core on.

    Args:
        plan: :func:`back_plan` of the row count.
        operands: ``(local_words, wbuf, counts, bases, query, core_ops,
            out_ops)`` of the kernel.
        trace_buf: None, or the kernel's trace buffer.
        rank: This rank in the group.
        softmax_scale: The attention layer's scale.
    """
    options = dict(rank=rank, softmax_scale=softmax_scale)
    _, args, kwargs = _back_call(plan, operands, trace_buf, options)
    gluon_glm5_attn_back_gfx950[(plan.grid,)](*args, **kwargs)


__all__ = [
    "BACK",
    "ORDER",
    "attention_stages",
    "attn_plan",
    "back_plan",
    "compile_gluon_glm5_attn_back_gfx950",
    "compile_gluon_glm5_attn_gfx950",
    "cut",
    "first_loads",
    "fitting_qb_tasks",
    "gluon_glm5_attn_back_gfx950",
    "gluon_glm5_attn_gfx950",
    "launch_gluon_glm5_attn_back_gfx950",
    "launch_gluon_glm5_attn_gfx950",
    "launch_metadata",
    "peer_table",
    "placement",
    "regions",
    "stages",
]
