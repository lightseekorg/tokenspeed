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

"""The routed experts' stages of a DeepSeek V4.1 decode launch (up, the
shared expert's down, down and dcb), one schedule for the plain kernel
(``plain.py``) and the layer kernel (``layer.py``)."""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel import schedule
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (
    experts,
    seam,
    shared,
)


@gluon.jit
def routed_stages(
    mb,
    PLAN: gl.constexpr,
    eops,
    sops,
    H: gl.constexpr,
    INTER: gl.constexpr,
    RANK: gl.constexpr,
    stash=None,
    jtask=0,
    jlive=False,
    tops=None,
):
    """The up, shd and down (or down and dcb) stages of a launch's plan
    ``PLAN``, with the up tasks' placement and shapes by its rows."""
    G: gl.constexpr = schedule.grid(PLAN)
    task, rounds = schedule.stage_rounds(PLAN, "up")
    if schedule.rows(PLAN) > 1:
        # Up to 16 rows every row's input stages once a CTA, in its first up
        # task past its first weight tiles (up_stage_lead): the weights wait
        # on the routes alone.
        picks = experts.pick_table(mb)
        rounds = experts.live_rounds(
            picks, task, rounds, 2 * INTER // experts.up_n(schedule.rows(PLAN)), G
        )
    else:
        picks = None
    # Up to 8 rows shd's tasks run on the CTAs past the up tasks (up to 3
    # each, from when sha is done) when they are enough, else one a CTA from
    # its base after up.
    SHD_SPLIT: gl.constexpr = (
        schedule.has_stage(PLAN, "shd")
        and schedule.rows(PLAN) > 1
        and schedule.rows(PLAN) <= 8
    )
    NSH: gl.constexpr = H // shared.shd_n(schedule.rows(PLAN))
    # With the shared partial on the rank (seam.shared_local) the down tasks
    # add it: shd runs before them; else past the CTA's down task, or before
    # it on a CTA without an up task (SHD_SPLIT).
    SHD_EARLY: gl.constexpr = seam.shared_local(schedule.rows(PLAN))
    shd_free = False
    shc = 0
    nfree = 1
    # Up to 8 rows the up tasks run as 64-column halves when twice their
    # count fits the grid (a CTA streams half the bytes).
    HALVES: gl.constexpr = schedule.rows(PLAN) > 1 and schedule.rows(PLAN) <= 8
    halves = False
    if HALVES:
        halves = (
            2 * picks[2] * (2 * INTER // experts.up_n(schedule.rows(PLAN)))
            + H // shared.shd_n(schedule.rows(PLAN))
            <= G
        )
    if SHD_SPLIT:
        nup = picks[2] * (2 * INTER // experts.up_n(schedule.rows(PLAN)))
        if halves:
            nup = 2 * nup
        nfree = gl.maximum(G - nup, 1)
        shc = gl.program_id(0) - nup
        shd_free = 3 * (G - nup) >= NSH
        # On the CTAs without an up task shd runs before their down task (it
        # ends before the up tasks' outputs land).
        if shd_free & (shc >= 0):
            for j in range(3):
                if shc + nfree * j < NSH:
                    shared.shd_stage(mb, shc + nfree * j, sops, H, INTER, RANK, "shd")
    allh = False
    if schedule.rows(PLAN) > 8 and schedule.rows(PLAN) <= 16:
        # One round of the full tasks, then the rest as 64-column halves on
        # twice as many CTAs (a CTA's second full task streamed its bytes
        # again after the first).
        NBF: gl.constexpr = 2 * INTER // experts.up_n(schedule.rows(PLAN))
        nfull = picks[2] * NBF
        nhalf = 2 * gl.maximum(nfull - G, 0)
        # The DSpark draft (top 3: few units) runs every task as 64-column
        # halves on twice the CTAs when they fit the grid (a CTA streams
        # half the bytes; the full tasks left half the CTAs without one).
        if schedule.dims(PLAN).top_k <= 3:
            allh = 2 * nfull <= G
        if allh:
            if task < 2 * nfull:
                xs = experts.stage_all_rows(mb, H)
                experts.up_stage_half(mb, task, eops, H, INTER, picks, xs, "up")
        # A CTA past the full tasks (then no halves) runs none: its shd and
        # down start without a lead task's ~15 us of unused weights.
        elif task < nfull:
            xs = experts.up_stage_lead(mb, task, eops, H, INTER, picks, "up")
            for hidx in range(task, nhalf, G):
                f = G + hidx // 2
                experts.up_stage_half(
                    mb,
                    (f // NBF) * (2 * NBF) + 2 * (f % NBF) + hidx % 2,
                    eops,
                    H,
                    INTER,
                    picks,
                    xs,
                    "up",
                )
    elif HALVES:
        if halves:
            # Only a CTA with a half stages the rows (on one without, past
            # its shd tasks, the poll waited for their peer puts' acks).
            if task < 2 * picks[2] * (2 * INTER // experts.up_n(schedule.rows(PLAN))):
                xs = experts.stage_all_rows(mb, H)
                experts.up_stage_half(mb, task, eops, H, INTER, picks, xs, "up")
        elif rounds > 0:
            # One round of the full tasks, then the rest as 64-column halves
            # on twice as many CTAs (a CTA's second full task streamed its
            # bytes again: 2 x 128 columns where the halves stream 192).
            NBH: gl.constexpr = 2 * INTER // experts.up_n(schedule.rows(PLAN))
            xs = experts.up_stage_lead(mb, task, eops, H, INTER, picks, "up")
            nhalf8 = 2 * gl.maximum(picks[2] * NBH - G, 0)
            for hidx in range(task, nhalf8, G):
                f = G + hidx // 2
                experts.up_stage_half(
                    mb,
                    (f // NBH) * (2 * NBH) + 2 * (f % NBH) + hidx % 2,
                    eops,
                    H,
                    INTER,
                    picks,
                    xs,
                    "up",
                )
    elif schedule.rows(PLAN) > 16 and schedule.rows(PLAN) <= 32:
        # One round of the full tasks, then the rest as 64-column halves on
        # twice as many CTAs (each stages its unit's rows) when they fit a
        # round, else in full rounds (halves past a round staged their rows
        # again a round: +18 us at 24 rows random).
        NBF2: gl.constexpr = 2 * INTER // experts.up_n(schedule.rows(PLAN))
        nfull2 = picks[2] * NBF2
        if task < nfull2:
            experts.up_stage(mb, task, eops, H, INTER, picks, "up")
        nhalf2 = 2 * gl.maximum(nfull2 - G, 0)
        if nhalf2 <= G:
            if task < nhalf2:
                f = G + task // 2
                experts.up_stage_half(
                    mb,
                    (f // NBF2) * (2 * NBF2) + 2 * (f % NBF2) + task % 2,
                    eops,
                    H,
                    INTER,
                    picks,
                    None,
                    "up",
                )
        else:
            for i in range(1, rounds):
                experts.up_stage(mb, task + i * G, eops, H, INTER, picks, "up")
    else:
        for i in range(rounds):
            experts.up_stage(mb, task + i * G, eops, H, INTER, picks, "up")
    gl.amd.hint.sched_barrier()
    if SHD_EARLY and schedule.has_stage(PLAN, "shd"):
        task, active = schedule.stage_task(PLAN, "shd")
        if active & (not shd_free):
            shared.shd_stage(mb, task, sops, H, INTER, RANK, "shd")
    gl.amd.hint.sched_barrier()
    if schedule.has_stage(PLAN, "dcb"):
        # The down tasks go on where the live up tasks end (the CTAs with
        # fewer up tasks take the extra round), dcb's past them.
        NBU: gl.constexpr = 2 * INTER // experts.up_n(schedule.rows(PLAN))
        NBD: gl.constexpr = H // (experts.DY_N * experts.DOWN_SUB)
        # The round robin goes on where the up tasks end: past the halves
        # (on CTAs 0 ..) when they ran.
        ups = picks[2] * NBU
        if schedule.rows(PLAN) > 8 and schedule.rows(PLAN) <= 16:
            if schedule.dims(PLAN).top_k <= 3:
                ups = gl.where(allh, 2 * ups, ups)
        if schedule.rows(PLAN) > 16 and schedule.rows(PLAN) <= 32:
            ups = gl.where((nhalf2 > 0) & (nhalf2 <= G), nhalf2, ups)
        if schedule.rows(PLAN) > 32:
            # Every CTA a load-balanced run of the units' blocks.
            b0, b1 = experts.down_balance(
                PLAN, picks[2] * NBU, picks[2] * (H // experts.DY_N), G
            )
            experts.down_range_stage(mb, b0, b1, eops, H, INTER, picks, "down")
        else:
            # Tasks of 4 blocks when they fit one round (few units: twice the
            # CTAs stream), else of DOWN_SUB.
            NBD4: gl.constexpr = H // (experts.DY_N * 4)
            ndown = gl.where(picks[2] * NBD4 <= G, picks[2] * NBD4, picks[2] * NBD)
            if picks[2] * NBD4 <= G:
                task, rounds = experts.after_start(ups, 0, picks[2] * NBD4, G)
                for i in range(rounds):
                    experts.down_unit_stage(
                        mb, task + i * G, eops, H, INTER, picks, "down", 4
                    )
            else:
                task, rounds = experts.after_start(ups, 0, picks[2] * NBD, G)
                for i in range(rounds):
                    experts.down_unit_stage(
                        mb, task + i * G, eops, H, INTER, picks, "down"
                    )
        gl.amd.hint.sched_barrier()
        if schedule.rows(PLAN) > 32:
            ndown = picks[2] * NBD
        task, rounds = experts.after_start(
            ups, ndown, schedule.stage_tasks(PLAN, "dcb"), G
        )
        for i in range(rounds):
            experts.dcb_stage(mb, task + i * G, H, RANK, "dcb")
    elif schedule.has_stage(PLAN, "down"):
        task, rounds = schedule.stage_rounds(PLAN, "down")
        for i in range(rounds):
            experts.down_stage(
                mb,
                task + i * G,
                eops,
                H,
                INTER,
                RANK,
                "down",
                stash,
                jtask,
                jlive,
                tops,
            )
    gl.amd.hint.sched_barrier()
    if (not SHD_EARLY) and schedule.has_stage(PLAN, "shd"):
        # Past the CTA's down task (the join adds the shared partial).
        task, active = schedule.stage_task(PLAN, "shd")
        if active & (not shd_free):
            shared.shd_stage(mb, task, sops, H, INTER, RANK, "shd")
    gl.amd.hint.sched_barrier()
