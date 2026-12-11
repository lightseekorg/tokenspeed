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

"""The FFN launch of a DeepSeek V4.1 decode layer: from the attention's
unreduced output to the MoE output, all-reduced, as one persistent launch
a TP rank.

Stages in plan order (each module's docstring gives the math):

* ``seam.py``: aput, seam, mix: the attention all-reduce, the attention
  sublayer's post, the FFN sublayer's mixes and input collapse.
* ``moe_input.py``: nrm, xq: the FFN norm and the MoE input's encodings.
* ``router.py``: router, topk: the router logits and the expert selection.
* ``shared.py``: shu, sha, shd: the shared expert.
* ``experts.py``: up, down, red: the routed experts, the MoE output and its
  all-reduce (the launch's output).

A launch with the next layer's boundary (``tail``) replaces red with the
join (``seam.py``: the MoE all-reduce, the FFN sublayer's post and the next
attention input's collapse) and xa (``moe_input.py``: the next attention
input); the next layer's front computes its attention mixes (fmx).
Its outputs are the next layer's attention inputs; the MoE output is not.

The peer regions' copy of a launch is ``parity``, which alternates from one
launch to the next on every rank.
"""

from __future__ import annotations

import functools

import torch
from tokenspeed_kernel_amd._extern import extern_compile_options
from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (
    compress,
    core,
    engram,
    entry,
    experts,
    front,
    head,
    index,
    moe_input,
    router,
    seam,
    shared,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41.dims import Dims
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Plan, Stage

GRID = 256
NUM_WARPS = 8
# Token rows of a launch at most: 8 requests of a DSpark verify of 5 drafts.
MAX_ROWS = 48
# Token rows of a launch that writes the next layer's Engram at most.
ENGRAM_MAX_ROWS = 32
RMS_EPS = 1e-20  # the checkpoint's rms_norm_eps
HC_EPS = 1e-6
_RMS_EPS = gl.constexpr(RMS_EPS)  # the device copies
_HC_EPS = gl.constexpr(HC_EPS)

# The stages in plan order: every CTA walks them in this order, so a stage
# that waits on a late input must not come before work its CTAs could run
# sooner. The shared expert's projection streams while the router and top-k
# run; the expert stages come before the shared expert's down projection,
# which waits on its SiLU stage; the mixes (an output only) come last.
ORDER = (
    "aput",
    "seam",
    "nrm",
    "router",
    "xq",
    "shu",
    "topk",
    "sha",
    "up",
    "shd",
    "down",
    "dcb",
    "red",
    "mix",
)

# A launch with the next layer's boundary: mix runs while the CTAs wait on
# the routes (the join reads its outputs), and the tail replaces red.
ORDER_TAIL = (
    "aput",
    "seam",
    "nrm",
    "router",
    "xq",
    "shu",
    "topk",
    "mix",
    "sha",
    "up",
    "shd",
    "down",
    "dcb",
    "join",
    "xa",
)

# A launch whose next layer writes an Engram first ends with that write and
# the next layer's attention entry (``engram.py``, ``entry.py``) in place of
# xa.
ORDER_ENGRAM = ORDER_TAIL[:-2] + ("egt", "join", "ewk", "egg", "ent", "exa", "emx")

BASES = {
    "aput": 0,
    "seam": 112,
    "nrm": 0,
    "xq": 200,
    "router": 0,
    "shu": 211,
    # On CTAs that run no shu task before it: the routes are on the
    # experts' critical path.
    "topk": 140,
    # Past the up tasks' CTAs: its poll of the shared expert's partials (all
    # rows) would hold their up tasks back.
    "sha": 238,
    "up": 0,
    # Past the CTAs of the routed up tasks (a launch's experts come first):
    # the routed down tasks there do not wait behind it.
    "shd": 176,
    "down": 0,
    # The expert-major down's combine (from EXPERT_DOWN_ROWS).
    "dcb": 0,
    "red": 96,
    "mix": 200,
    # A join task on its seam task's CTA (it reads back that task's res').
    "join": 112,
    # The attention core and output projections, in place of aput.
    "att": 0,
    "atc": 128,
    "woa": 192,
    "wob": 32,
    "xa": 40,
    "egt": 0,
    "ewk": 0,
    "egg": 200,
    "ent": 0,
    "exa": 160,
    "emx": 230,
}


@functools.cache
def ffn_plan(
    dims: Dims,
    rows: int,
    chain: int,
    tail: bool,
    proj: bool,
    core_widths: tuple[int, int] | None,
    engram_tail: bool,
) -> Plan:
    """The FFN launch's plan for ``rows`` token rows of requests of
    ``chain`` tokens (1 for decode, ``k + 1`` for a verify of ``k``), with
    the next layer's boundary when ``tail``, and starting from the
    attention output (wo_a and wo_b in place of aput) when ``proj``. With
    ``core_widths`` (the SWA window's and the top-k's widths; needs
    ``proj``) it starts from the rotated query: the attention core runs
    first (``core.py``), the layer's second launch. With ``engram_tail``
    (needs ``tail``) the next layer's Engram write runs before its boundary
    (``engram.py``)."""
    if engram_tail and (not tail or rows > ENGRAM_MAX_ROWS):
        raise ValueError(
            f"the Engram write ends a launch of up to {ENGRAM_MAX_ROWS} rows "
            "with the next boundary"
        )
    if core_widths is not None and not proj:
        raise ValueError("the attention core feeds the output projections")
    if dims.world > int(seam.MAX_WORLD):
        raise ValueError(
            f"the FFN launch's peer regions hold {int(seam.MAX_WORLD)} ranks, "
            f"got {dims.world}"
        )
    if not 1 <= rows <= MAX_ROWS or rows % chain:
        raise ValueError(
            f"a launch serves 1 to {MAX_ROWS} rows of requests of {chain}, got {rows}"
        )
    H = dims.hidden
    regions = (
        seam.regions(H)
        + moe_input.regions(H)
        + router.regions(H)
        + shared.regions(H, dims.inter)
        + experts.regions(H, dims.inter)
        # Every FFN launch lays the mailbox out alike, with or without the
        # attention core and projections: consecutive launches share the
        # buffer, and the peer regions' two copies keep a rank a launch
        # ahead off a slower rank's copy only within one layout.
        + head.regions(dims.world)
        + core.regions(dims.world, core.MAX_TILES)
        + engram.regions(H)
        + entry.regions(H)
    )
    if core_widths is not None and core.tiles(*core_widths) > core.MAX_TILES:
        raise ValueError(f"the attention core serves {core.MAX_TILES} key tiles")

    def bases(*names):
        return {k: BASES[k] for k in names}

    by_name = {
        stage.name: stage
        for stage in (
            seam.stages(bases("aput", "seam", "mix"), rows, H)
            + moe_input.stages(bases("nrm", "xq"), rows, H)
            + router.stages(
                # Up to SPLIT_ROWS rows the router tasks run on CTAs 16..75:
                # past the seam's wrapped tasks on CTAs 0..15 (160 from base
                # 112). Some of these CTAs hold wob tasks too, but a CTA runs
                # its wob task before its router task, so they are free by
                # the time the seam's y pairs land.
                (
                    {**bases("router", "topk"), "router": 16}
                    if rows <= int(router.SPLIT_ROWS)
                    else bases("router", "topk")
                ),
                rows,
                H,
            )
            + shared.stages(bases("shu", "sha", "shd"), rows, H, dims.inter)
            + experts.stages(bases("up", "down", "dcb", "red"), rows, H, dims.inter)
            + seam.tail_stages(bases("join"), rows, H)
            + moe_input.tail_stages(bases("xa"), rows, H)
            + head.stages(bases("woa", "wob"), rows, H, dims.world)
            + engram.stages(bases("egt", "ewk", "egg"), rows, H, dims.world)
            + entry.stages(bases("ent", "exa", "emx"), rows, H, ("egr", "fmx"))
            + (
                core.stages(
                    bases("att", "atc"), rows, dims.world, core.tiles(*core_widths)
                )
                if core_widths
                else ()
            )
        )
    }
    order = (ORDER_ENGRAM if engram_tail else ORDER_TAIL) if tail else ORDER
    if proj:
        # woa and wob run one round of tasks (at TP2 past 32 rows woa has 384).
        for name in ("woa", "wob"):
            if by_name[name].tasks > GRID:
                raise ValueError(
                    f"{name} runs one round of {GRID} tasks, got "
                    f"{by_name[name].tasks} at {rows} rows and TP{dims.world}"
                )
        order = ("woa", "wob") + order[1:]
    if core_widths:
        order = ("att", "atc") + order
    # dcb runs only with the expert-major down; every other stage is required.
    stages = tuple(by_name[name] for name in order if name != "dcb" or name in by_name)
    return Plan(
        grid=GRID,
        stages=stages,
        regions=regions,
        rows=rows,
        chain=chain,
        world=dims.world,
        peers=seam.PEERS + shared.PEERS + experts.PEERS + engram.PEERS,
        flags=seam.FLAGS + shared.FLAGS + experts.FLAGS + engram.FLAGS,
        dims=dims,
    )


# ``layer`` and ``parity`` are runtime values: one binary serves every layer
# and both peer copies (an integer argument of 1 would otherwise specialize).
@gluon.jit(do_not_specialize=["layer", "parity"])
def gluon_deepseek_v41_ffn_gfx950(
    scratch,
    step,
    layer,
    bases,
    parity,
    seam_ops,
    norm_ops,
    router_ops,
    shared_ops,
    expert_ops,
    tail_ops,
    head_ops,
    core_ops,
    engram_ops,
    trace_buf,
    PLAN: gl.constexpr,
    RANK: gl.constexpr,
    RMS_EPS_C: gl.constexpr,
    HC_EPS_C: gl.constexpr,
    CORE_DIMS: gl.constexpr = (0, 0, 0.0),
    ENGRAM_EPS: gl.constexpr = 0.0,
):
    """One rank's FFN launch: every CTA runs its tasks of each stage in
    plan order, and the stages pass data through the mailbox.

    Args:
        scratch: int64 mailbox pairs on the group's symmetric heap. Peer
            ranks write their partials into it; nothing clears it.
        step: int32 [1] device step counter; with layer, it tags this
            launch's mailbox flags.
        layer: The layer slot of the launch tag.
        bases: int64 [world] symmetric heap bases of the group.
        parity: The peer regions' copy of this launch (0 or 1).
        seam_ops, norm_ops, router_ops, shared_ops, expert_ops: The fields of
            seam.SeamOps, moe_input.NormOps, router.RouterOps,
            shared.SharedOps and experts.ExpertOps in order. The launch
            writes the seam outputs (the streams after the attention post
            and the FFN mixes) and the experts' output (the MoE output,
            all-reduced).
        tail_ops: seam.TailOps's fields in order: the next layer's boundary
            the launch ends with when the plan has it (``tail``); placeholders
            (unread) otherwise.
        head_ops: head.HeadOps's fields in order: the attention output and
            the output projections when the plan starts from it (``proj``);
            placeholders (unread) otherwise.
        core_ops: core.CoreOps's tensor and stride fields in order (its
            constants are CORE_DIMS) when the plan starts from the rotated
            query (``core_widths``: the att and atc stages); a placeholder
            otherwise.
        engram_ops: engram.EngramOps's fields in order but the epsilon
            (ENGRAM_EPS) when the plan ends with the next layer's Engram
            write (``engram_tail``); a placeholder otherwise.
        trace_buf: None, or int64 [grid, trace.EVENTS, num_warps] stage
            timestamps.
        PLAN: The plan key (ffn_plan(...).key): the stages, their tasks
            and the mailbox layout.
        RANK: This rank in the group.
        RMS_EPS_C: The RMSNorm epsilon.
        HC_EPS_C: The mHC epsilon.
        CORE_DIMS: With the attention core, (SWA window width, top-k global
            width, softmax scale): the window's slots a row (128), the
            global rows a row (512, or 0 for a layer that attends only its
            window) and the scale of the query-key products; unread
            otherwise.
        ENGRAM_EPS: With the Engram write, the epsilon of its gate's RMS
            norms of the stream and the key (added to their mean squares);
            unread otherwise.
    """
    D: gl.constexpr = schedule.dims(PLAN)
    H: gl.constexpr = D.hidden
    W: gl.constexpr = schedule.world(PLAN)
    table = trace.allocate(trace_buf)
    peers = mailbox.load_peers(bases, RANK, parity, W)
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, layer), PLAN, table, peers)
    ops = seam.SeamOps(*seam_ops)
    nops = moe_input.NormOps(*norm_ops)
    rops = router.RouterOps(*router_ops)
    sops = shared.SharedOps(*shared_ops)
    eops = experts.ExpertOps(*expert_ops)
    tops = seam.TailOps(*tail_ops)
    hops = head.HeadOps(*head_ops)
    G: gl.constexpr = schedule.grid(PLAN)
    CORE: gl.constexpr = schedule.has_stage(PLAN, "att")
    if CORE:
        cops = core.CoreOps(*core_ops, CORE_DIMS[0], CORE_DIMS[1], CORE_DIMS[2])
        task, rounds = schedule.stage_rounds(PLAN, "att")
        for i in range(rounds):
            core.att_stage(mb, task + i * G, cops, "att")
        gl.amd.hint.sched_barrier()
        task, rounds = schedule.stage_rounds(PLAN, "atc")
        for i in range(rounds):
            core.atc_stage(mb, task + i * G, cops, "atc")
        gl.amd.hint.sched_barrier()
    # A scheduling barrier between stages keeps each stage's loads and
    # registers in its own region: without them the scheduler interleaved
    # stages' code and the whole kernel spilled.
    INTER: gl.constexpr = D.inter
    if schedule.has_stage(PLAN, "woa"):
        task, active = schedule.stage_task(PLAN, "woa")
        if active:
            head.woa_stage(mb, task, hops, CORE, "woa")
        gl.amd.hint.sched_barrier()
        task, active = schedule.stage_task(PLAN, "wob")
        if active:
            head.wob_stage(mb, task, hops, H, RANK, "wob")
    gl.amd.hint.sched_barrier()
    if schedule.has_stage(PLAN, "aput"):
        task, active = schedule.stage_task(PLAN, "aput")
        if active:
            seam.aput_stage(mb, task, ops, H, RANK, "aput")
    gl.amd.hint.sched_barrier()
    if schedule.has_stage(PLAN, "seam"):
        task, active = schedule.stage_task(PLAN, "seam")
        if active:
            seam.seam_stage(mb, task, ops, H, "seam", False, "")
    gl.amd.hint.sched_barrier()
    if schedule.has_stage(PLAN, "nrm"):
        task, active = schedule.stage_task(PLAN, "nrm")
        if active:
            moe_input.nrm_stage(mb.row(task), H, RMS_EPS_C, "nrm")
    gl.amd.hint.sched_barrier()
    if schedule.has_stage(PLAN, "router"):
        task, active = schedule.stage_task(PLAN, "router")
        if active:
            router.router_stage(mb, task, rops, nops, H, "router")
    gl.amd.hint.sched_barrier()
    if schedule.has_stage(PLAN, "xq"):
        task, active = schedule.stage_task(PLAN, "xq")
        if active:
            moe_input.xq_stage(mb, task, nops, H, "xq")
    gl.amd.hint.sched_barrier()
    if schedule.has_stage(PLAN, "shu"):
        task, rounds = schedule.stage_rounds(PLAN, "shu")
        for i in range(rounds):
            shared.shu_stage(mb, task + i * G, sops, H, INTER, "shu")
    gl.amd.hint.sched_barrier()
    if schedule.has_stage(PLAN, "topk"):
        task, active = schedule.stage_task(PLAN, "topk")
        if active:
            router.topk_stage(mb.row(task), rops, H, "topk")
    gl.amd.hint.sched_barrier()
    if schedule.has_stage(PLAN, "join"):
        # A tail plan runs mix here (ORDER_TAIL), publishing for the join.
        if schedule.has_stage(PLAN, "mix"):
            task, active = schedule.stage_task(PLAN, "mix")
            if active:
                seam.mix_stage(
                    mb.row(task),
                    task,
                    ops,
                    H,
                    RMS_EPS_C,
                    HC_EPS_C,
                    "mix",
                    "sp",
                    True,
                    False,
                )
    gl.amd.hint.sched_barrier()
    if schedule.has_stage(PLAN, "sha"):
        task, active = schedule.stage_task(PLAN, "sha")
        if active:
            shared.sha_stage(mb, task, INTER, "sha")
    gl.amd.hint.sched_barrier()
    if schedule.has_stage(PLAN, "up"):
        task, rounds = schedule.stage_rounds(PLAN, "up")
        if schedule.rows(PLAN) > 1:
            picks = experts.pick_table(mb)
            rounds = experts.live_rounds(
                picks, task, rounds, 2 * INTER // experts.up_n(schedule.rows(PLAN)), G
            )
        else:
            picks = None
        for i in range(rounds):
            experts.up_stage(mb, task + i * G, eops, H, INTER, picks, "up")
    gl.amd.hint.sched_barrier()
    if schedule.has_stage(PLAN, "shd"):
        task, active = schedule.stage_task(PLAN, "shd")
        if active:
            shared.shd_stage(mb, task, sops, H, INTER, RANK, "shd")
    gl.amd.hint.sched_barrier()
    if schedule.has_stage(PLAN, "dcb"):
        task, rounds = schedule.stage_rounds(PLAN, "down")
        rounds = experts.live_rounds(
            picks, task, rounds, H // (experts.DY_N * experts.DOWN_SUB), G
        )
        for i in range(rounds):
            experts.down_unit_stage(mb, task + i * G, eops, H, INTER, picks, "down")
        gl.amd.hint.sched_barrier()
        task, rounds = schedule.stage_rounds(PLAN, "dcb")
        for i in range(rounds):
            experts.dcb_stage(mb, task + i * G, H, RANK, "dcb")
    elif schedule.has_stage(PLAN, "down"):
        task, rounds = schedule.stage_rounds(PLAN, "down")
        for i in range(rounds):
            experts.down_stage(mb, task + i * G, eops, H, INTER, RANK, "down")
    gl.amd.hint.sched_barrier()
    if schedule.has_stage(PLAN, "red"):
        task, active = schedule.stage_task(PLAN, "red")
        if active:
            experts.red_stage(mb, task, eops, H, "red")
    gl.amd.hint.sched_barrier()
    if schedule.has_stage(PLAN, "egt"):
        # The Engram's gather needs no FFN result: it runs first.
        gops = engram.EngramOps(*engram_ops, ENGRAM_EPS)
        task, rounds = schedule.stage_rounds(PLAN, "egt")
        for i in range(rounds):
            engram.egt_stage(mb, task + i * G, gops, RANK, "egt")
        gl.amd.hint.sched_barrier()
        task, active = schedule.stage_task(PLAN, "join")
        if active:
            seam.seam_stage(mb, task, tops, H, "join", True, ".wt")
        gl.amd.hint.sched_barrier()
        task, rounds = schedule.stage_rounds(PLAN, "ewk")
        for i in range(rounds):
            engram.ewk_stage(mb, task + i * G, gops, H, RANK, "ewk")
        gl.amd.hint.sched_barrier()
        task, rounds = schedule.stage_rounds(PLAN, "egg")
        for i in range(rounds):
            engram.egg_stage(mb, task + i * G, gops, H, "egg")
        gl.amd.hint.sched_barrier()
        # The next layer's attention entry, from the Engram's streams.
        nops = entry.EntryOps(
            tops.res_out,
            tops.pre_out,
            tops.fn,
            tops.hc_scale,
            tops.hc_base,
            tops.norm_w,
            tops.pre_out,
            tops.post_out,
            tops.comb_out,
            tops.x_out,
            tops.x8_out,
            tops.x8s_out,
        )
        task, active = schedule.stage_task(PLAN, "ent")
        if active:
            entry.ent_stage(mb, task, nops, H, True, "ent")
        gl.amd.hint.sched_barrier()
        task, active = schedule.stage_task(PLAN, "exa")
        if active:
            moe_input.xa_stage(
                mb, task, nops, H, RMS_EPS_C, "exa", "eyw", "eyf", "esp", "exf"
            )
        gl.amd.hint.sched_barrier()
        task, active = schedule.stage_task(PLAN, "emx")
        if active:
            seam.mix_stage(
                mb.row(task),
                task,
                nops,
                H,
                RMS_EPS_C,
                HC_EPS_C,
                "emx",
                "esp",
                False,
                False,
            )
    elif schedule.has_stage(PLAN, "join"):
        task, active = schedule.stage_task(PLAN, "join")
        if active:
            seam.seam_stage(mb, task, tops, H, "join", True, "")
        gl.amd.hint.sched_barrier()
        task, active = schedule.stage_task(PLAN, "xa")
        if active:
            moe_input.xa_stage(
                mb, task, tops, H, RMS_EPS_C, "xa", "yw2", "yflag2", "sp2", None
            )
    elif schedule.has_stage(PLAN, "mix"):
        task, active = schedule.stage_task(PLAN, "mix")
        if active:
            seam.mix_stage(
                mb.row(task),
                task,
                ops,
                H,
                RMS_EPS_C,
                HC_EPS_C,
                "mix",
                "sp",
                False,
                False,
            )
    trace.flush(table, trace_buf)


def unread_tail_ops(seam_ops: tuple, norm_ops: tuple) -> tuple:
    """``tail_ops`` for a plan without the next layer's boundary (unread)."""
    res, fn, scale, base = seam_ops[1], seam_ops[5], seam_ops[6], seam_ops[7]
    return (
        *(res, fn, scale, base, norm_ops[0], res, *seam_ops[9:]),
        *(res, res, res, res, res),
    )


def unread_head_ops(seam_ops: tuple) -> tuple:
    """``head_ops`` for a plan that starts from aput (unread)."""
    part = seam_ops[0]
    return (part, 0, part, part, part)


def launch_gluon_deepseek_v41_ffn_gfx950(
    plan: Plan,
    scratch: torch.Tensor,
    step: torch.Tensor,
    layer: int,
    bases: torch.Tensor,
    parity: int,
    rank: int,
    seam_ops: tuple,
    norm_ops: tuple,
    router_ops: tuple,
    shared_ops: tuple,
    expert_ops: tuple,
    trace_buf: torch.Tensor | None,
    tail_ops: tuple | None = None,
    head_ops: tuple | None = None,
    core_ops: tuple | None = None,
    engram_ops: tuple | None = None,
) -> None:
    """Run one FFN launch of ``plan`` on this rank.

    Args:
        plan: The FFN launch plan returned by ``ffn_plan``.
        scratch: int64 mailbox pairs on the group's symmetric heap, at least
            ``plan.scratch_pairs``.
        step: int32 ``[1]`` device step counter.
        layer: The layer slot of the launch tag (``< plan.LAYER_SLOTS``).
        bases: int64 ``[world]`` symmetric heap bases (``IrisGroup.bases``).
        parity: The peer regions' copy of this launch (0 or 1); it alternates
            from one launch to the next on every rank.
        rank: This rank in the TP group.
        seam_ops: ``seam.SeamOps``'s fields in order.
        norm_ops: ``moe_input.NormOps``'s fields in order.
        router_ops: ``router.RouterOps``'s fields in order.
        shared_ops: ``shared.SharedOps``'s fields in order.
        expert_ops: ``experts.ExpertOps``'s fields in order.
        trace_buf: None, or int64 ``[grid, trace.EVENTS, num_warps]``.
        tail_ops: ``seam.TailOps``'s fields in order, for a plan with the
            next layer's boundary; None for another plan.
        head_ops: ``head.HeadOps``'s fields in order, for a plan that starts
            from the attention output (``proj``); None for another plan.
        core_ops: ``core.CoreOps``'s fields in order (the last three, its
            constants, become compile-time), for a plan that starts from the
            rotated query (``core_widths``); None for another plan.
        engram_ops: ``engram.EngramOps``'s fields in order (the last, its
            epsilon, becomes compile-time), for a plan with the next layer's
            Engram write (``engram_tail``); None for another plan.
    """
    engram_eps = 0.0
    if engram_ops is None:
        engram_ops = (scratch,)
    else:
        engram_ops, engram_eps = engram_ops[:-1], engram_ops[-1]
    if tail_ops is None:
        tail_ops = unread_tail_ops(seam_ops, norm_ops)
    if head_ops is None:
        head_ops = unread_head_ops(seam_ops)
    core_dims = (0, 0, 0.0)
    if core_ops is None:
        core_ops = (scratch,)
    else:
        core_ops, core_dims = core_ops[:-3], tuple(core_ops[-3:])
    gluon_deepseek_v41_ffn_gfx950[(plan.grid,)](
        scratch,
        step,
        layer,
        bases,
        parity,
        seam_ops,
        norm_ops,
        router_ops,
        shared_ops,
        expert_ops,
        tail_ops,
        head_ops,
        core_ops,
        engram_ops,
        trace_buf,
        plan.key,
        rank,
        RMS_EPS,
        HC_EPS,
        core_dims,
        engram_eps,
        num_warps=NUM_WARPS,
        **extern_compile_options(),
    )


# The attention front (a layer's first launch): qkv on CTAs 0..139, the
# norms on CTAs past them, so they and the wq_b weights start at once. An
# index source's front adds the indexer's query (its weights on CTAs
# 64..95, its projection past wqb on CTAs 128..255) and the top-k
# selection: the scores and the chunks' selects on every CTA, the candidate
# source's block select and the final selects past them.
# A KV source's front runs its compressor first: the projection on CTAs
# 96..127 (no wait), a row's pool and cache writes on CTAs 232.., the tail
# writes on CTAs 200...
FRONT_ORDER = (
    "qkv",
    "qn",
    "kv",
    "iqw",
    "cpj",
    "wqb",
    "iqb",
    "cwr",
    "ctl",
    "isc",
    "isl",
    "ibm",
    "ibs",
    "imr",
)
FRONT_BASES = {"qkv": 0, "qn": 144, "kv": 196, "wqb": 0}
INDEX_BASES = {"iqb": 128, "iqw": 64}
COMPRESS_BASES = {"cpj": 96, "cwr": 232, "ctl": 200}
# A front from the residual streams (``entry.py``) runs its entry first: the
# collapse on CTAs 0..159, the input on 160..199, the mixes past them.
ENTRY_BASES = {"ent": 0, "exa": 160, "emx": 200}
SELECT_BASES = {"isc": 0, "isl": 0, "imr": 224}
PRODUCE_BASES = {**SELECT_BASES, "ibm": 128, "ibs": 192}
# The selections an index source's front runs: a Full source scores its
# visible rows, the candidate source (``produce``) also selects the Reindex
# sources' candidate blocks, a Reindex source scores its candidates.
SELECTS = (None, "full", "produce", "reindex")


@functools.cache
def front_plan(
    dims: Dims,
    rows: int,
    chain: int,
    select: str | None,
    compress_ratio: int,
    entered: bool,
    mixes: bool,
) -> Plan:
    """Return the attention front's plan.

    The attention front's plan for ``rows`` token rows of requests of
    ``chain`` tokens; for an index source (``select`` one of ``SELECTS``)
    with the indexer's query and the top-k selection, for a KV source
    (``compress_ratio`` 1 or 2, else 0) with its compressor first; with
    ``entered``, from the residual streams (the attention entry first);
    with ``mixes``, the layer's attention mixes from the previous launch's
    join partials first (fmx, on CTAs that wait on qn otherwise). It
    exchanges nothing with other ranks.

    Args:
        dims: One rank's layer dimensions (its ``world`` sets the local
            heads).
        rows: Token rows of the launch, 1 to ``MAX_ROWS``.
        chain: Tokens of a request; ``rows`` is a multiple of it.
        select: The selection of an index source: "full" (score the
            visible rows), "produce" (also emit candidate blocks for later
            sources) or "reindex" (score the supplied candidate blocks);
            None for a layer without one.
        compress_ratio: A KV source's compressor ratio, 1 or 2 (with
            ``select`` "full" or "produce"); 0 without a compressor.
        entered: Whether the front starts from the residual streams.
        mixes: Whether the front computes the attention mixes from the
            previous launch's join partials (not with ``entered``).

    Returns:
        The plan.

    Raises:
        ValueError: The arguments are not a supported front.
    """
    if mixes and entered:
        raise ValueError("an entered front computes its mixes in its entry")
    if not 1 <= rows <= MAX_ROWS or rows % chain:
        raise ValueError(
            f"a launch serves 1 to {MAX_ROWS} rows of requests of {chain}, got {rows}"
        )
    if select not in SELECTS:
        raise ValueError(f"select must be one of {SELECTS}, got {select}")
    if compress_ratio and select not in ("full", "produce"):
        raise ValueError("a KV source's front runs its index source's selection")
    stages = ()
    regions = front.regions()
    if mixes:
        stages += (Stage("fmx", rows, 224),)
    if entered:
        stages += entry.stages(ENTRY_BASES, rows, dims.hidden, ())
        regions += entry.regions(dims.hidden)
    stages += front.stages(FRONT_BASES, rows, dims.world, entered)
    if select is not None:
        produce = select == "produce"
        stages += front.index_stages(INDEX_BASES, entered)
        if compress_ratio:
            stages += compress.stages(COMPRESS_BASES, rows, compress_ratio, entered)
            regions += compress.regions()
        stages += index.stages(
            PRODUCE_BASES if produce else SELECT_BASES,
            rows,
            produce,
            compress_ratio > 0,
            1 if select == "reindex" else chain,
            select == "reindex",
        )
        regions += index.regions()
    return Plan(
        grid=GRID,
        stages=stages,
        regions=regions,
        rows=rows,
        chain=chain,
        world=1,
        dims=dims,
    )


@gluon.jit(do_not_specialize=["layer", "swa_page_stride", "swa_pages"])
def gluon_deepseek_v41_front_gfx950(
    scratch,
    step,
    layer,
    front_ops,
    index_ops,
    select_ops,
    compress_ops,
    entry_ops,
    mix_ops,
    swa_page_stride,
    swa_pages,
    trace_buf,
    PLAN: gl.constexpr,
    Q_EPS: gl.constexpr,
    KV_EPS: gl.constexpr,
    IQ_SCALE: gl.constexpr,
    SELECT_DIMS: gl.constexpr,
    COMPRESS_DIMS: gl.constexpr,
):
    """Run a decoder layer's attention front at decode.

    A decoder layer's attention front at decode, one CTA a grid slot
    (``launch_gluon_deepseek_v41_front_gfx950`` launches it): with the plan's
    stages, the attention mixes from the previous launch's join partials
    (fmx), the entry from the residual streams (ent, exa, emx), the q and kv
    projections and norms, the rotated query and the step's SWA records, and
    for an index source the indexer's query, the KV compressor's rows and
    the top-k selection.

    Args:
        scratch: int64 mailbox pairs, at least the plan's scratch_pairs.
        step: int32 [1] device step counter (the launch tag's step).
        layer: The layer slot of the launch tag.
        front_ops: front.FrontOps's fields in order.
        index_ops: front.IndexOps's fields but SCALE (IQ_SCALE) in order
            when the plan projects the indexer's query; a placeholder
            (unread) otherwise.
        select_ops: index.SelectOps's fields but CAND and RATIO
            (SELECT_DIMS) when the plan selects; a placeholder otherwise.
        compress_ops: compress.CompressOps's fields but RATIO, EPS and K_EPS
            (COMPRESS_DIMS) when the plan runs the compressor; a placeholder
            otherwise.
        entry_ops: entry.EntryOps's fields in order when the plan starts
            from the residual streams; a placeholder otherwise.
        mix_ops: seam.MixOps's fields in order when the plan computes the
            attention mixes (fmx); a placeholder otherwise.
        swa_page_stride: Bytes between pages of the SWA cache.
        swa_pages: Pages of the SWA cache.
        trace_buf: None, or int64 [grid, trace.EVENTS, num_warps] stage
            timestamps.
        PLAN: The plan key (front_plan(...).key): the stages, their tasks
            and the mailbox layout.
        Q_EPS: The q norm's epsilon.
        KV_EPS: The kv norm's epsilon.
        IQ_SCALE: The indexer's head weight scale; unread without the
            indexer's query.
        SELECT_DIMS: index.SelectOps's (CAND, RATIO): the candidate blocks
            a Reindex row (-1 for a Full source) and the global cache's
            ratio; unread without the selection.
        COMPRESS_DIMS: compress.CompressOps's (RATIO, EPS, K_EPS): the
            compressor's ratio, its norm's epsilon and the key norm's
            epsilon; unread without the compressor.
    """
    H: gl.constexpr = schedule.dims(PLAN).hidden
    G: gl.constexpr = schedule.grid(PLAN)
    table = trace.allocate(trace_buf)
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, layer), PLAN, table)
    ops = front.FrontOps(*front_ops)
    if schedule.has_stage(PLAN, "fmx"):
        task, active = schedule.stage_task(PLAN, "fmx")
        if active:
            seam.mix_stage(
                mb.row(task),
                task,
                seam.MixOps(*mix_ops),
                H,
                _RMS_EPS,
                _HC_EPS,
                "fmx",
                "sp",
                False,
                True,
            )
        gl.amd.hint.sched_barrier()
    ENTRY: gl.constexpr = schedule.has_stage(PLAN, "ent")
    if ENTRY:
        eops = entry.EntryOps(*entry_ops)
        task, active = schedule.stage_task(PLAN, "ent")
        if active:
            entry.ent_stage(mb, task, eops, H, False, "ent")
        gl.amd.hint.sched_barrier()
        task, active = schedule.stage_task(PLAN, "exa")
        if active:
            moe_input.xa_stage(
                mb, task, eops, H, _RMS_EPS, "exa", "eyw", "eyf", "esp", "exf"
            )
        gl.amd.hint.sched_barrier()
        task, active = schedule.stage_task(PLAN, "emx")
        if active:
            seam.mix_stage(
                mb.row(task),
                task,
                eops,
                H,
                _RMS_EPS,
                _HC_EPS,
                "emx",
                "esp",
                False,
                False,
            )
        gl.amd.hint.sched_barrier()
    if schedule.has_stage(PLAN, "qkv"):
        task, rounds = schedule.stage_rounds(PLAN, "qkv")
        for i in range(rounds):
            front.qkv_stage(mb, task + i * G, ops, H, ENTRY, "qkv")
    gl.amd.hint.sched_barrier()
    # The wqb weights of the CTA's first wqb task load past its qkv task
    # (from the start on a CTA without one), under its q / kv norms and the
    # wait on every row's q. Past one round (TP2) a task loads its own.
    # (A plan without wqb is a test's stage subset.)
    WQB_ON: gl.constexpr = schedule.has_stage(PLAN, "wqb")
    if WQB_ON:
        WQB: gl.constexpr = schedule.stage_tasks(PLAN, "wqb")
        wqb_task, wqb_rounds = schedule.stage_rounds(PLAN, "wqb")
        wqb_wts = front.wqb_weights(gl.minimum(wqb_task, WQB - 1), ops)
    if schedule.has_stage(PLAN, "qn"):
        task, active = schedule.stage_task(PLAN, "qn")
        if active:
            front.qn_stage(mb, task, ops, Q_EPS, "qn")
    gl.amd.hint.sched_barrier()
    if schedule.has_stage(PLAN, "kv"):
        task, active = schedule.stage_task(PLAN, "kv")
        if active:
            front.kv_stage(mb, task, ops, swa_page_stride, swa_pages, KV_EPS, "kv")
    gl.amd.hint.sched_barrier()
    if schedule.has_stage(PLAN, "iqw"):
        iops = front.IndexOps(*index_ops, IQ_SCALE)
        task, active = schedule.stage_task(PLAN, "iqw")
        if active:
            front.iqw_stage(mb, task, iops, H, ENTRY, "iqw")
        gl.amd.hint.sched_barrier()
    if schedule.has_stage(PLAN, "cpj"):
        cmp_ops = compress.CompressOps(
            *compress_ops, COMPRESS_DIMS[0], COMPRESS_DIMS[1], COMPRESS_DIMS[2]
        )
        task, active = schedule.stage_task(PLAN, "cpj")
        if active:
            compress.cpj_stage(mb, task, cmp_ops, H, ENTRY, "cpj")
        gl.amd.hint.sched_barrier()
    if WQB_ON:
        if wqb_rounds > 0:
            front.wqb_stage(mb, wqb_task, ops, wqb_wts, "wqb")
        if WQB > G:
            for i in range(1, wqb_rounds):
                gl.amd.hint.sched_barrier()
                task = wqb_task + i * G
                front.wqb_stage(mb, task, ops, front.wqb_weights(task, ops), "wqb")
    if schedule.has_stage(PLAN, "iqb"):
        gl.amd.hint.sched_barrier()
        task, active = schedule.stage_task(PLAN, "iqb")
        if active:
            front.iqb_stage(mb, task, ops, iops, front.iqb_weights(task, iops), "iqb")
    if schedule.has_stage(PLAN, "cwr"):
        gl.amd.hint.sched_barrier()
        task, active = schedule.stage_task(PLAN, "cwr")
        if active:
            compress.cwr_stage(mb, task, cmp_ops, ops, "cwr")
        if schedule.has_stage(PLAN, "ctl"):
            gl.amd.hint.sched_barrier()
            task, active = schedule.stage_task(PLAN, "ctl")
            if active:
                compress.ctl_stage(mb, task, cmp_ops, "ctl")
    if schedule.has_stage(PLAN, "isc"):
        sops = index.SelectOps(*select_ops, SELECT_DIMS[0], SELECT_DIMS[1])
        gl.amd.hint.sched_barrier()
        # Past 32 rows of one-row groups isc takes two rounds (8 tasks a row).
        task, rounds = schedule.stage_rounds(PLAN, "isc")
        for i in range(rounds):
            index.isc_stage(
                mb,
                task + i * schedule.grid(PLAN),
                sops,
                schedule.has_stage(PLAN, "cwr"),
                "isc",
            )
        gl.amd.hint.sched_barrier()
        if schedule.has_stage(PLAN, "isl"):
            task, active = schedule.stage_task(PLAN, "isl")
            if active:
                index.isl_stage(mb, task, sops, "isl")
        if schedule.has_stage(PLAN, "ibm"):
            gl.amd.hint.sched_barrier()
            task, active = schedule.stage_task(PLAN, "ibm")
            if active:
                index.ibm_stage(mb, task, sops, "ibm")
            gl.amd.hint.sched_barrier()
            task, active = schedule.stage_task(PLAN, "ibs")
            if active:
                index.ibs_stage(mb, task, sops, "ibs")
        gl.amd.hint.sched_barrier()
        task, active = schedule.stage_task(PLAN, "imr")
        if active:
            index.imr_stage(mb, task, sops, "imr")
    trace.flush(table, trace_buf)


def launch_gluon_deepseek_v41_front_gfx950(
    plan: Plan,
    scratch: torch.Tensor,
    step: torch.Tensor,
    layer: int,
    front_ops: tuple,
    index_ops: tuple | None,
    select_ops: tuple | None,
    compress_ops: tuple | None,
    entry_ops: tuple | None,
    swa_page_stride: int,
    swa_pages: int,
    q_eps: float,
    kv_eps: float,
    iq_scale: float,
    select_dims: tuple[int, int],
    compress_dims: tuple[int, float, float],
    trace_buf: torch.Tensor | None,
    mix_ops: tuple | None,
) -> None:
    """Run one attention front launch of ``plan`` on this rank.

    Args:
        plan: The front's plan returned by ``front_plan``.
        scratch: int64 mailbox pairs, at least ``plan.scratch_pairs``; one
            buffer serves every layer's front (the tag tells launches apart).
        step: int32 ``[1]`` device step counter.
        layer: The layer slot of the launch tag (``< plan.LAYER_SLOTS``).
        front_ops: ``front.FrontOps``'s fields in order.
        index_ops: ``front.IndexOps``'s tensor fields in order for a plan
            with the indexer's query, else None.
        select_ops: ``index.SelectOps``'s fields but the last two, in
            order, for a plan with the selection, else None.
        compress_ops: ``compress.CompressOps``'s fields but the last three,
            in order, for a plan with the compressor, else None.
        entry_ops: ``entry.EntryOps``'s fields in order for a plan from the
            residual streams (``front_ops``'s input codes are its outputs),
            else None.
        swa_page_stride: Bytes between pages of the SWA cache (``front_ops``'s
            ``swa``).
        swa_pages: Pages of the SWA cache.
        q_eps: The q norm's epsilon.
        kv_eps: The kv norm's epsilon.
        iq_scale: The indexer's head weight scale (with ``index_ops``).
        select_dims: ``index.SelectOps``'s ``(CAND, RATIO)``.
        compress_dims: ``compress.CompressOps``'s ``(RATIO, EPS, K_EPS)``.
        trace_buf: None, or int64 ``[grid, trace.EVENTS, num_warps]``.
        mix_ops: ``seam.MixOps``'s fields in order for a plan with the mixes
            (``mixes``), else None.
    """
    gluon_deepseek_v41_front_gfx950[(plan.grid,)](
        scratch,
        step,
        layer,
        front_ops,
        index_ops if index_ops is not None else (scratch,),
        select_ops if select_ops is not None else (scratch,),
        compress_ops if compress_ops is not None else (scratch,),
        entry_ops if entry_ops is not None else (scratch,),
        mix_ops if mix_ops is not None else (scratch,),
        swa_page_stride,
        swa_pages,
        trace_buf,
        plan.key,
        q_eps,
        kv_eps,
        iq_scale,
        select_dims,
        compress_dims,
        num_warps=NUM_WARPS,
        **extern_compile_options(),
    )
