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
"""One launch of a GLM-5.3 layer's FFN half (``README.md``).

From the un-normed rows after the attention's all-reduce and residual to the
un-normed input of the next layer: the post-attention norm, the router and its
top 8, the shared and the routed experts, the MoE all-reduce and the residual.
"""

from __future__ import annotations

import functools
from typing import Any

import torch
from tokenspeed_kernel_amd._extern import extern_compile_options
from tokenspeed_kernel_amd._triton import compile_ahead, gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5 import (
    dims,
    ffn_experts,
    ffn_input,
    ffn_reduce,
    ffn_route,
    tag,
    wave_lds,
    words,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5.dims import Dims
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Plan, Stage

GRID = gl.constexpr(dims.GRID)
SHARED_CTAS = gl.constexpr(32)  # CTAs with the shared expert's up tasks
# The word regions of a kernel's ``PLACES``, in order. Only a launch whose rows
# arrive as words has the last one (``ffn_input.row_regions``).
REGIONS = ("lg", "rt", "h", "xq", "mp", "a")


@functools.cache
def word_table(d: Dims) -> words.WordTable:
    """The launch's word buffer, one layout for every row count."""
    return words.WordTable(word_regions(d))


def word_regions(d: Dims) -> tuple[tuple[str, int], ...]:
    """``(name, words)`` of the regions that the stages hand off through."""
    return (
        ffn_route.regions(d.hidden)
        + ffn_experts.regions(d.inter)
        + ffn_input.regions(d.hidden)
        + ffn_reduce.regions(d.hidden, d.world)
    )


@functools.cache
def ffn_plan(d: Dims, rows: int) -> Plan:
    """The launch's plan for ``rows`` token rows.

    The stages hand off through alternating words (``words.py``), which the
    plan does not place: its regions name them, so that the plan checks that
    every stage reads what earlier stages wrote.
    """
    if not 1 <= rows <= dims.MAX_ROWS:
        raise ValueError(f"the FFN launch serves 1 to {dims.MAX_ROWS} rows, not {rows}")
    sup = int(SHARED_CTAS)
    grid = dims.GRID
    routers = ffn_route.router_tasks(d.hidden)
    if routers + rows + sup > grid:
        raise ValueError(f"{d} leaves no CTAs for {rows} row tasks")
    routed = rows * dims.TOP_K * ffn_experts.unit_tasks(d.inter)
    return Plan(
        grid=grid,
        stages=(
            Stage("router", routers, 0, writes=("lg",)),
            Stage("row", rows, grid - sup - rows, writes=("xq",)),
            Stage("sup", sup, grid - sup, reads=("xq",), writes=("h",)),
            Stage("pick", rows, grid - sup - rows, reads=("lg",), writes=("rt",)),
            Stage("up", routed, 0, reads=("rt", "xq"), writes=("h",)),
            Stage("down", grid, 0, reads=("rt", "h"), writes=("mp",)),
            Stage("join", grid, 0, reads=("mp",)),
        ),
        regions=(("lg", 1), ("rt", 1), ("h", 1), ("xq", 1), ("mp", 1)),
        rows=rows,
        chain=1,
        world=d.world,
        peers=("mp",),
        dims=d,
    )


def launch_metadata(grid, kernel, args):
    plan = args["PLAN"].plan
    d, rows = plan.dims, plan.rows
    routes = dims.TOP_K + 1  # of a row, with the shared expert
    # An expert's gate, up and down: 4 bits a weight, and 8 bits of exponent
    # for each 32.
    weights = 3 * d.hidden * d.inter
    expert_bytes = weights // 2 + weights // 32
    # All routes distinct: the most weight a launch reads.
    experts = rows * dims.TOP_K + 1
    gate = 2 * dims.EXPERTS * d.hidden
    return {
        "name": kernel.name,
        "flops": 2 * rows * (dims.EXPERTS * d.hidden + routes * weights),
        "bytes": experts * expert_bytes + gate + 4 * rows * d.hidden,
    }


@gluon.jit
def _run_experts(
    mb,
    ops,
    x_lds,
    partials,
    wbuf,
    HR,
    unit_smem,
    take_smem,
    units,
    R: gl.constexpr,
    H: gl.constexpr,
    INTER: gl.constexpr,
    CHOICE: gl.constexpr,
):
    """:func:`_run_rounds` in the shortest code that holds the launch's
    chunks, from ``ffn_experts.chunk_choices(R)[CHOICE]`` on. Every CTA of the
    launch takes the same branch."""
    CHOICES: gl.constexpr = ffn_experts.chunk_choices(R)
    CHUNKS: gl.constexpr = CHOICES[CHOICE]
    if CHOICE + 1 == len(CHOICES):
        sums = _run_rounds(
            mb, ops, x_lds, partials, wbuf, HR, unit_smem, take_smem, units, R, H, INTER,
            CHUNKS,
        )  # fmt: skip
    else:
        if units - 1 <= CHUNKS * ffn_experts.CHUNK:
            sums = _run_rounds(
                mb, ops, x_lds, partials, wbuf, HR, unit_smem, take_smem, units, R, H,
                INTER, CHUNKS,
            )  # fmt: skip
        else:
            sums = _run_experts(
                mb, ops, x_lds, partials, wbuf, HR, unit_smem, take_smem, units, R, H,
                INTER, CHOICE + 1,
            )  # fmt: skip
    return sums


@gluon.jit
def _run_rounds(
    mb,
    ops,
    x_lds,
    partials,
    wbuf,
    HR,
    unit_smem,
    take_smem,
    units,
    R: gl.constexpr,
    H: gl.constexpr,
    INTER: gl.constexpr,
    CHUNKS: gl.constexpr,
):
    """The routed experts and the shared expert's down part, for a launch of
    at most ``CHUNKS`` down chunks. Returns the waves' running sums
    (``ffn_experts.zero_sums``)."""
    NB: gl.constexpr = ffn_experts.unit_tasks(INTER)
    CHUNK: gl.constexpr = ffn_experts.CHUNK
    t = gl.program_id(0)
    # Up task T is task T % NB of routed unit 1 + T // NB, and round i of CTA t
    # is task t + GRID i. The launch's own rounds and chunks are the last ones
    # of the schedule, on every CTA alike: a chunk then follows its up round by
    # the same steps.
    STEPS: gl.constexpr = ffn_experts.schedule(CHUNKS, INTER)
    ISSUE_UP: gl.constexpr = ffn_experts.ISSUE_UP
    ISSUE_DOWN: gl.constexpr = ffn_experts.ISSUE_DOWN
    ISSUE_H: gl.constexpr = ffn_experts.ISSUE_H
    tasks = (units - 1) * NB
    dead = CHUNKS - (units - 1 + CHUNK - 1) // CHUNK  # chunks
    dead_rounds = dead * ffn_experts.chunk_rounds(INTER)
    wave = wave_lds.wave_index()
    ups = ()
    downs = ()
    reads = ()
    sums = ffn_experts.zero_sums()
    for q in gl.static_range(len(STEPS)):
        gl.amd.hint.sched_barrier()
        if STEPS[q][0] == ISSUE_UP:
            task = t + (STEPS[q][1] - dead_rounds) * GRID
            on = (task >= 0) & (task < tasks)
            unit = 1 + gl.maximum(gl.minimum(task, tasks - 1), 0) // NB
            expert = ffn_route.scalar(unit_smem, unit) & 0xFF
            w = ffn_experts.issue_up(
                ops.w13, ops.w13_scale, expert, t % NB, 1, on, H, INTER
            )
            ups += ((w, unit, on),)
        elif STEPS[q][0] == ffn_experts.RUN_UP:
            w, unit, on = ups[STEPS[q][1]]
            if on:
                ffn_experts.up_task(
                    mb, x_lds, partials, STEPS[q][1] % 2, w, unit, t % NB, take_smem, wbuf,
                    HR, False, R, INTER, "up",
                )  # fmt: skip
        elif STEPS[q][0] == ISSUE_DOWN and STEPS[q][1] < 0:
            downs += (ffn_experts.issue_down_shared(ops, H, INTER),)
        elif STEPS[q][0] == ISSUE_DOWN:
            first = 1 + CHUNK * (STEPS[q][1] - dead)
            downs += (ffn_experts.issue_down(ops, unit_smem, units, first, H, INTER),)
        else:
            # The unit of this wave: of a chunk, or the shared one on wave 7.
            if STEPS[q][1] < 0:
                unit = wave - 7
                on = unit == 0
            else:
                unit = 1 + CHUNK * (STEPS[q][1] - dead) + wave
                on = (unit >= 1) & (unit < units)
            if STEPS[q][0] == ISSUE_H:
                unit = gl.maximum(unit, 0)
                reads += (ffn_experts.issue_h(wbuf, HR, take_smem, unit, on, R, INTER),)
            else:
                w = downs[ffn_experts.issued(STEPS, ISSUE_DOWN, STEPS[q][1])]
                raw = reads[ffn_experts.issued(STEPS, ISSUE_H, STEPS[q][1])]
                if on:
                    sums = ffn_experts.down_unit(
                        mb, sums, w, raw, wbuf, HR, take_smem, unit, R, H, INTER
                    )
    return sums


@gluon.jit
def first_weights(gate, norm, PLAN: gl.constexpr):
    """Issue the weights of this CTA's router task ahead of
    :func:`ffn_stages`, for a launch whose rows are not there yet."""
    H: gl.constexpr = schedule.dims(PLAN).hidden
    R: gl.constexpr = schedule.rows(PLAN)
    t = gl.program_id(0)
    live = t < schedule.stage_tasks(PLAN, "router")
    b = ffn_route.issue_router(t, live, gate, H)
    k0 = ffn_route.first_column(t)
    return b, ffn_input.issue_norm(norm, gl.where(live, k0, 0), ffn_route.SLICE, R)


@gluon.jit
def ffn_stages(
    mb,
    count,
    bases,
    a,
    weights,
    out,
    norm,
    gate,
    bias,
    ops,
    RANK: gl.constexpr,
    PLACES: gl.constexpr,
):
    """The FFN's stages, from the un-normed rows after the attention to the
    next layer's input.

    Args:
        mb: The launch's mailbox; its buffer holds the regions of ``PLACES``.
        count: The launch's count (``tag.load_count``).
        a: BF16 ``[R, H]`` rows, or None: then they arrive as words in the
            region ``a``.
        weights: None, or with ``a`` None the result of
            :func:`first_weights`.
        ops: ``ffn_experts.ExpertOps``.

    The other arguments are those of :func:`gluon_glm5_ffn_gfx950`."""
    PLAN: gl.constexpr = mb.plan
    D: gl.constexpr = schedule.dims(PLAN)
    H: gl.constexpr = D.hidden
    INTER: gl.constexpr = D.inter
    W: gl.constexpr = schedule.world(PLAN)
    R: gl.constexpr = schedule.rows(PLAN)
    # The shared expert's up tasks of a CTA.
    EACH: gl.constexpr = ffn_experts.unit_tasks(INTER) // SHARED_CTAS
    ROUTERS: gl.constexpr = schedule.stage_tasks(PLAN, "router")
    wbuf = mb.scratch
    t = gl.program_id(0)
    x_lds = ffn_input.allocate(ffn_input.padded_rows(R), H)
    partials = ffn_experts.allocate_up()

    # Every CTA starts on work whose weights it knows: a router task, a task
    # of the shared expert, or the grouping of the picks. The loads go out
    # before anything waits, also for the launch count.
    if t < ROUTERS:
        mb.stamp("router", trace.START)
        k0 = ffn_route.first_column(t)
        if a is None:
            b, norms = weights
            A = own_copy(count, place(PLACES, "a"))
            piece = ffn_input.poll_columns(
                mb, wbuf, A, norms, k0, ffn_route.SLICE, R, H
            )
            mb.stamp("router", trace.READY)
        else:
            b = ffn_route.issue_router(t, True, gate, H)
            piece = ffn_input.issue_columns(a, norm, k0, ffn_route.SLICE, R, H)
        LG = own_copy(count, place(PLACES, "lg"))
        ffn_route.router_stage(t, b, piece, wbuf, LG, R)
        mb.stamp("router", trace.END)
        XQ = own_copy(count, place(PLACES, "xq"))
        ffn_input.receive(mb, wbuf, XQ, x_lds, R, H, a is None)
    elif t >= GRID - SHARED_CTAS:
        mb.stamp("sup", trace.START)
        index = t - (GRID - SHARED_CTAS)
        ws = ()
        for k in gl.static_range(EACH):
            ws += (
                ffn_experts.issue_up(
                    ops.sw13, ops.sw13_scale, 0, index + k * SHARED_CTAS, INTER // 16, True, H, INTER,
                ),
            )  # fmt: skip
        XQ = own_copy(count, place(PLACES, "xq"))
        ffn_input.receive(mb, wbuf, XQ, x_lds, R, H, True)
        HR = own_copy(count, place(PLACES, "h"))
        # The last one takes buffer 1: the first routed task takes buffer 0.
        for k in gl.static_range(EACH):
            ffn_experts.up_task(
                mb, x_lds, partials, (k + EACH) % 2, ws[k], 0, index + k * SHARED_CTAS, None, wbuf,
                HR, True, R, INTER, "sup",
            )  # fmt: skip
    else:
        row = t - (GRID - SHARED_CTAS - R)
        if row >= 0:
            # The pick needs the RMS that the row's quantizer takes, and every
            # CTA waits for both.
            if a is None:
                A = own_copy(count, place(PLACES, "a"))
                loaded = ffn_input.poll_row(mb, wbuf, A, norm, row, H)
                mb.stamp("row", trace.READY)
            else:
                loaded = ffn_input.issue_row(a, norm, row, H)
            XQ = own_copy(count, place(PLACES, "xq"))
            scale = ffn_input.row_stage(
                mb, loaded, row, wbuf, XQ, H, ffn_experts.SPLIT, "row"
            )
            LG = own_copy(count, place(PLACES, "lg"))
            RT = own_copy(count, place(PLACES, "rt"))
            ffn_route.pick_stage(mb, row, scale, bias, wbuf, LG, RT, H, "pick")
            ffn_input.receive(mb, wbuf, XQ, x_lds, R, H, False)
        else:
            XQ = own_copy(count, place(PLACES, "xq"))
            ffn_input.receive(mb, wbuf, XQ, x_lds, R, H, True)
    gl.amd.hint.sched_barrier()

    copy = tag.copy_of(count)
    RT = own_copy(count, place(PLACES, "rt"))
    HR = own_copy(count, place(PLACES, "h"))
    MP = own_copy(count, place(PLACES, "mp"))
    peers = mailbox.load_peers(bases, RANK, copy, W)
    # The regions with readers on many CTAs: zero the copy that the launch
    # before used, while this CTA waits for the routes.
    _clear_share(wbuf, copy, place(PLACES, "lg"))
    _clear_share(wbuf, copy, place(PLACES, "rt"))
    _clear_share(wbuf, copy, place(PLACES, "h"))
    _clear_share(wbuf, copy, place(PLACES, "xq"))
    if a is None:
        _clear_share(wbuf, copy, place(PLACES, "a"))
    unit_smem, take_smem = ffn_route.read_table(mb, wbuf, RT, R)
    mb.stamp("up", trace.START)
    units = ffn_route.scalar(unit_smem, 0)
    sums = _run_experts(
        mb, ops, x_lds, partials, wbuf, HR, unit_smem, take_smem, units, R, H, INTER, 0
    )  # fmt: skip
    gl.amd.hint.sched_barrier()
    mb.stamp("down", trace.START)
    WL: gl.constexpr = ffn_reduce.word_layout(gl.num_warps())
    partial = ffn_experts.fold(sums, WL, R, H)
    ffn_reduce.push(peers, wbuf, MP, partial, RANK, R, W, H)
    mb.stamp("down", trace.END)
    mb.stamp("join", trace.START)
    if a is None:
        A = own_copy(count, place(PLACES, "a"))
        residual = ffn_reduce.residual_words(wbuf, A, R, H)
    else:
        residual = ffn_reduce.residual_rows(a, R, H)
    ffn_reduce.pull(mb, wbuf, MP, residual, out, R, W, H, "join")
    mb.stamp("join", trace.END)


@gluon.jit(launch_metadata=launch_metadata)
def gluon_glm5_ffn_gfx950(
    wbuf,
    counts,
    bases,
    a,
    out,
    norm,
    gate,
    bias,
    expert_ops,
    trace_buf,
    stuck_buf,
    PLAN: gl.constexpr,
    RANK: gl.constexpr,
    PLACES: gl.constexpr,
):
    """One rank's FFN launch.

    Args:
        wbuf: int64 words (:func:`word_table`) on the group's symmetric heap,
            zero when made.
        counts: int32 ``[grid]`` launch counter (``tag.py``).
        bases: int64 ``[world]`` symmetric heap bases.
        a: BF16 ``[R, H]`` un-normed rows, also the residual.
        out: BF16 ``[R, H]`` the next layer's un-normed input.
        norm: BF16 ``[H]`` weight of the post-attention norm.
        gate: BF16 ``[256, H]`` router weight.
        bias: FP32 ``[256]`` selection bias.
        expert_ops: The fields of ``ffn_experts.ExpertOps`` in order.
        trace_buf: None, or int64 ``[grid, trace.EVENTS, num_warps]``.
        stuck_buf: None, or the record buffer of stuck polls (``stuck.py``).
        PLAN: The plan key (``ffn_plan(...).key``).
        RANK: This rank in the group.
        PLACES: ``(first word, words of a copy)`` of each of
            :data:`REGIONS` but ``a``.
    """
    table = trace.allocate(trace_buf)
    count = tag.load_count(counts)
    mb = mailbox.Mailbox(wbuf, tag.tag_of(count), PLAN, table, None, stuck_buf)
    ops = ffn_experts.ExpertOps(*expert_ops)
    ffn_stages(mb, count, bases, a, None, out, norm, gate, bias, ops, RANK, PLACES)
    trace.flush(table, trace_buf)
    tag.store_next(counts, count)


@gluon.constexpr_function
def place(places, name):
    """``(first word, words of a copy)`` of region ``name`` in ``PLACES``."""
    return dict(zip(REGIONS, places))[name]


@gluon.jit
def own_copy(count, PLACE: gl.constexpr):
    """First word of launch ``count``'s copy of a region at ``PLACE``."""
    return PLACE[0] + tag.copy_of(count) * PLACE[1]


@gluon.jit
def _clear_share(wbuf, copy, PLACE: gl.constexpr):
    """Zero this CTA's share, in whole cache lines, of the region at ``PLACE``
    in the copy that is not ``copy``."""
    WORDS: gl.constexpr = PLACE[1]
    first = PLACE[0] + (1 - copy) * WORDS
    LANES: gl.constexpr = 64 * gl.num_warps()
    SHARE: gl.constexpr = (WORDS + GRID * 16 - 1) // (GRID * 16) * 16
    lane = gl.arange(0, LANES, mailbox.lane_layout(gl.num_warps()))
    for k in gl.static_range((SHARE + LANES - 1) // LANES):
        own = k * LANES + lane
        at = gl.program_id(0) * SHARE + own
        words.clear(wbuf, first + at, (own < SHARE) & (at < WORDS))


def _kernel_call(
    plan: Plan,
    wbuf: torch.Tensor,
    counts: torch.Tensor,
    bases: torch.Tensor,
    rank: int,
    a: torch.Tensor,
    out: torch.Tensor,
    norm: torch.Tensor,
    gate: torch.Tensor,
    bias: torch.Tensor,
    expert_ops: tuple[torch.Tensor, ...],
    trace_buf: torch.Tensor | None,
    stuck_buf: torch.Tensor | None,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Check a launch's tensors; the kernel's arguments and options."""
    layout = word_table(plan.dims)
    shape = (plan.rows, plan.dims.hidden)
    if wbuf.numel() < layout.words or wbuf.dtype != torch.int64:
        raise ValueError(f"the launch needs {layout.words} int64 words")
    if tuple(a.shape) != shape or tuple(out.shape) != shape:
        raise ValueError(f"the launch takes and gives rows of shape {shape}")
    places = tuple(
        (layout.offset(name), layout.copy_words(name))
        for name in REGIONS
        if name != "a"
    )
    args = (
        wbuf,
        counts,
        bases,
        a,
        out,
        norm,
        gate,
        bias,
        expert_ops,
        trace_buf,
        stuck_buf,
        plan.key,
        rank,
        places,
    )
    return args, {"num_warps": dims.NUM_WARPS, **extern_compile_options()}


def launch_gluon_glm5_ffn_gfx950(
    plan: Plan,
    wbuf: torch.Tensor,
    counts: torch.Tensor,
    bases: torch.Tensor,
    rank: int,
    a: torch.Tensor,
    out: torch.Tensor,
    norm: torch.Tensor,
    gate: torch.Tensor,
    bias: torch.Tensor,
    expert_ops: tuple[torch.Tensor, ...],
    trace_buf: torch.Tensor | None,
    stuck_buf: torch.Tensor | None,
) -> None:
    """Run one FFN launch of ``plan`` (:func:`ffn_plan`) on this rank. The
    arguments are the kernel's."""
    args, options = _kernel_call(
        plan, wbuf, counts, bases, rank, a, out, norm, gate, bias, expert_ops,
        trace_buf, stuck_buf,
    )  # fmt: skip
    gluon_glm5_ffn_gfx950[(plan.grid,)](*args, **options)


def compile_gluon_glm5_ffn_gfx950(
    plan: Plan,
    wbuf: torch.Tensor,
    counts: torch.Tensor,
    bases: torch.Tensor,
    rank: int,
    a: torch.Tensor,
    out: torch.Tensor,
    norm: torch.Tensor,
    gate: torch.Tensor,
    bias: torch.Tensor,
    expert_ops: tuple[torch.Tensor, ...],
    trace_buf: torch.Tensor | None,
    stuck_buf: torch.Tensor | None,
) -> None:
    """Compile and load what :func:`launch_gluon_glm5_ffn_gfx950` launches for
    the same arguments, without launching it: no tensor is read or written.

    A launch polls for the other ranks' words. So every rank compiles every
    plan it will launch, and the ranks synchronize, before the first launch:
    else a rank's launch can wait for a rank that still compiles."""
    args, options = _kernel_call(
        plan, wbuf, counts, bases, rank, a, out, norm, gate, bias, expert_ops,
        trace_buf, stuck_buf,
    )  # fmt: skip
    compile_ahead(gluon_glm5_ffn_gfx950, *args, **options)


__all__ = [
    "REGIONS",
    "compile_gluon_glm5_ffn_gfx950",
    "ffn_plan",
    "ffn_stages",
    "first_weights",
    "gluon_glm5_ffn_gfx950",
    "launch_gluon_glm5_ffn_gfx950",
    "launch_metadata",
    "own_copy",
    "place",
    "word_regions",
    "word_table",
]
