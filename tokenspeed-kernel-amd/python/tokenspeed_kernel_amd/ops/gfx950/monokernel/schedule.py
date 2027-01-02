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

"""The device-side view of a launch's :class:`plan.Plan`: its sizes, and
which tasks of each stage this CTA runs.

Every function takes the kernel's ``PLAN`` (a :class:`plan.PlanKey`). Each
result resolves at compile time, except the task indices, which follow from
the CTA's program id.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel import trace


@gluon.constexpr_function
def grid(plan):
    """CTAs of a launch."""
    return plan.plan.grid


@gluon.constexpr_function
def rows(plan):
    """Token rows a launch serves (``Plan.rows``)."""
    return plan.plan.rows


@gluon.constexpr_function
def token_parallel(plan):
    """Whether each rank runs the per-row stages on its own rows."""
    return plan.plan.token_parallel


@gluon.constexpr_function
def owner_rows(plan):
    """Rows a rank owns in a token-parallel launch (``plan`` the launch's
    plan), else the launch's rows."""
    p = plan.plan
    return p.rows // p.world if p.token_parallel else p.rows


@gluon.constexpr_function
def own_plan(plan):
    """The plan of a rank's own rows (a mailbox of it at the rank's first
    row addresses them), or ``plan`` itself without token parallel."""
    p = plan.plan
    return p.with_rows(p.rows // p.world).key if p.token_parallel else plan


@gluon.constexpr_function
def poll_check(plan):
    """Retries between tagged-poll clock checks."""
    return plan.plan.poll_check


@gluon.constexpr_function
def poll_timeout_shift(plan):
    """Shift of the poll timeout's fixed mantissa
    (``plan.POLL_TIMEOUT_MANTISSA``), in 100 MHz ticks."""
    return plan.plan.poll_timeout_shift


@gluon.constexpr_function
def flag_poll_loop(plan):
    """Whether ``Mailbox.poll_flags`` waits in the tagged polls' asm loop
    (``Plan.flag_poll_loop``), else in ``gl.atomic_poll``."""
    return plan.plan.flag_poll_loop


@gluon.constexpr_function
def standin_mask(plan):
    """The ranks the host stands in for (``Plan.standins``) as a bit mask,
    bit ``r`` for rank ``r``: 0 in serving."""
    return sum(1 << r for r in plan.plan.standins)


@gluon.constexpr_function
def chain(plan):
    """Consecutive rows that are one request's tokens (``Plan.chain``)."""
    return plan.plan.chain


@gluon.constexpr_function
def dims(plan):
    """The model's dimensions of the plan (``Plan.dims``)."""
    return plan.plan.dims


@gluon.constexpr_function
def row_pairs(plan):
    """Mailbox pairs between two rows' copies of a region."""
    return plan.plan.row_pairs


@gluon.constexpr_function
def region(plan, name):
    """Pair offset of row 0 of mailbox region ``name``."""
    return plan.plan.offset(name)


@gluon.constexpr_function
def world(plan):
    """Ranks that run the plan together (``Plan.world``)."""
    return plan.plan.world


@gluon.constexpr_function
def is_peer(plan, name):
    """Whether other ranks write mailbox region ``name``."""
    return plan.plan.is_peer(name)


@gluon.constexpr_function
def is_flag(plan, name):
    """Whether peer region ``name`` holds flags (``Plan.flags``)."""
    return plan.plan.is_flag(name)


@gluon.constexpr_function
def is_fixed(plan, name):
    """Whether mailbox region ``name`` is fixed (``Plan.fixed``): one copy at
    the same pair offset for every row count."""
    return plan.plan.is_fixed(name)


@gluon.constexpr_function
def may_hold(plan, name, word_format):
    """Whether an access to region ``name`` in ``word_format`` agrees with
    the plan (``Plan.word_format``): so does any on a region whose format
    the plan does not declare."""
    return plan.plan.word_format(name) in (None, word_format)


@gluon.constexpr_function
def is_zeroed(plan, name):
    """Whether a stage of the plan zeroes fixed region ``name``'s words
    (``Plan.is_zeroed``)."""
    return plan.plan.is_zeroed(name)


@gluon.constexpr_function
def peer_copy(plan, name):
    """Pairs between the two copies of peer region ``name``."""
    return plan.plan.peer_copy(name)


@gluon.constexpr_function
def put_reach_fits(plan, name):
    """Whether a branch-free put reaches every pair of region ``name``
    (``Plan.put_reach_fits``)."""
    return plan.plan.put_reach_fits(name)


@gluon.constexpr_function
def has_stage(plan, name):
    """Whether the plan has stage ``name``."""
    return plan.plan.has_stage(name)


@gluon.constexpr_function
def reads(plan, stage, region):
    """Whether stage ``stage`` of the plan reads region ``region``."""
    return plan.plan.has_stage(stage) and region in plan.plan.stage(stage).reads


@gluon.constexpr_function
def writes(plan, stage, region):
    """Whether stage ``stage`` of the plan writes region ``region``."""
    return plan.plan.has_stage(stage) and region in plan.plan.stage(stage).writes


@gluon.constexpr_function
def stage_event(plan, name, point):
    """Trace slot of ``point`` (``trace.START`` .. ``trace.END``)
    of stage ``name``."""
    index = [stage.name for stage in plan.plan.stages].index(name)
    assert 4 * index + point < trace.EVENTS
    return 4 * index + point


@gluon.constexpr_function
def _stage_base(plan, name):
    return plan.plan.stage(name).base


@gluon.constexpr_function
def _stage_tasks(plan, name):
    return plan.plan.stage(name).tasks


@gluon.constexpr_function
def stage_base(plan, name):
    """The CTA that runs task 0 of stage ``name``."""
    return _stage_base(plan, name)


@gluon.constexpr_function
def stage_tasks(plan, name):
    """The number of tasks of stage ``name``."""
    return _stage_tasks(plan, name)


@gluon.constexpr_function
def share_ctas(plan, first, second):
    """Whether some CTA hosts a task of both stages. A kernel may run a stage
    ahead of an earlier one that it waits for only if they share no CTA."""
    grid = plan.plan.grid
    ctas = [
        {(stage.base + i) % grid for i in range(stage.tasks)}
        for stage in (plan.plan.stage(first), plan.plan.stage(second))
    ]
    return not ctas[0].isdisjoint(ctas[1])


@gluon.constexpr_function
def share_rounds(plan, once, rounds):
    """Whether some CTA hosts a task of ``once`` and two or more of
    ``rounds``, a stage of more tasks than CTAs."""
    grid = plan.plan.grid
    a, b = plan.plan.stage(once), plan.plan.stage(rounds)
    more = {(b.base + i) % grid for i in range(max(b.tasks - grid, 0))}
    return not more.isdisjoint((a.base + i) % grid for i in range(a.tasks))


@gluon.jit
def stage_task(plan: gl.constexpr, name: gl.constexpr):
    """``(task, active)``: this CTA's task of stage ``name``, a stage of at
    most ``grid`` tasks (one round, see :func:`stage_rounds`)."""
    base: gl.constexpr = _stage_base(plan, name)
    tasks: gl.constexpr = _stage_tasks(plan, name)
    G: gl.constexpr = grid(plan)
    gl.static_assert(tasks <= G, "a stage of more tasks than CTAs runs in rounds")
    task = (gl.program_id(0) + G - base) % G
    return task, task < tasks


@gluon.jit
def stage_rounds(plan: gl.constexpr, name: gl.constexpr):
    """``(task, rounds)``: this CTA runs tasks ``task + i * grid`` of stage
    ``name`` for ``i < rounds`` (0 rounds when it has no task)."""
    base: gl.constexpr = _stage_base(plan, name)
    tasks: gl.constexpr = _stage_tasks(plan, name)
    G: gl.constexpr = grid(plan)
    task = (gl.program_id(0) + G - base) % G
    return task, (tasks - task + G - 1) // G


@gluon.jit
def row_task(plan: gl.constexpr, task, PER_ROW: gl.constexpr):
    """``(row, task, tok)`` of task ``task`` of a stage that runs ``PER_ROW``
    tasks per row: the row, the task within it, and the row's token index in
    its request."""
    row = task // PER_ROW
    return row, task % PER_ROW, row % chain(plan)


@gluon.jit
def head_sleep(
    plan: gl.constexpr, first: gl.constexpr, second: gl.constexpr, units: gl.constexpr
):
    """Delay CTAs with no task in stage ``first`` or ``second`` by ``units``
    ``s_sleep`` units (64 clocks each).

    The first stages of a launch are its critical path. Every other CTA
    issues the later stages' weight streams at once, and these streams would
    compete with the loads of the first stages.
    """
    _, a = stage_rounds(plan, first)
    _, b = stage_rounds(plan, second)
    if not ((a > 0) or (b > 0)):
        for i in gl.static_range(units // 127):
            gl.inline_asm("s_sleep 127")
        if units % 127:
            gl.inline_asm(f"s_sleep {units % 127}")


__all__ = [
    "chain",
    "dims",
    "flag_poll_loop",
    "grid",
    "has_stage",
    "head_sleep",
    "is_fixed",
    "is_flag",
    "is_peer",
    "is_zeroed",
    "may_hold",
    "peer_copy",
    "poll_check",
    "poll_timeout_shift",
    "put_reach_fits",
    "region",
    "row_pairs",
    "row_task",
    "rows",
    "share_ctas",
    "share_rounds",
    "stage_base",
    "stage_event",
    "stage_rounds",
    "stage_task",
    "stage_tasks",
    "standin_mask",
    "world",
]
