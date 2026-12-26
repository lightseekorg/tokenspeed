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

"""The FFN launch of a GLM-5.3-Flash layer: from the attention's unreduced
``o_proj`` output to the layer's output streams (and with a tail the next
layer's attention input), as one persistent launch a TP rank.

Stages in plan order (each module's docstring gives the math):

* ``seam.py``: aput, seam: the attention all-reduce, the attention
  sublayer's post and the FFN mixes' partial sums.
* ``entry.py``: ent, a task a row: the FFN mixes, input collapse, norm and
  the FFN input (a MoE layer's as BF16 words and MXFP4, a dense layer's as
  E4M3 codes).
* A MoE layer's ``router.py``: router, topk; ``experts.py``: up, down, cmb:
  the routed and shared experts and this rank's MoE partial.
* A dense layer's (0-2) ``dense.py``: dup, ddn: the dense MLP and this
  rank's partial.
* ``seam.py``: join: the FFN output's all-reduce and the FFN sublayer's
  post (the launch's output streams); with a tail ``entry.py``'s ent2: the
  next layer's attention mixes, input and its E4M3 codes.
* ``dsa.py`` (a DSA tail, before a DSA layer): dqa, dik, dqb, diq, dqn,
  dap, dih, dabs: the next layer's DSA attention front, to the sparse
  core's query and the indexer's query, with the layer's MLA and KPool
  writes.

The peer regions' copy of a launch is ``parity``, which alternates from one
launch to the next on every rank.
"""

from __future__ import annotations

import functools
from dataclasses import replace

import torch
from tokenspeed_kernel_amd._extern import extern_compile_options
from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm53_flash import (
    dense,
    dsa,
    entry,
    experts,
    router,
    seam,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm53_flash.dims import Dims
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Plan

GRID = 256
NUM_WARPS = 8
# Token rows of a launch at most: 8 requests of an MTP verify of 5 drafts.
MAX_ROWS = 48
assert int(seam.MPZ_ROWS) == MAX_ROWS

# Every CTA walks the stages in this order: a MoE layer's FFN stages or a
# dense layer's between the entry and the join, then a tail's.
MOE_STAGES = ("router", "topk", "up", "down", "cmb")
ORDER = ("aput", "seam", "ent") + MOE_STAGES + ("join",)
ORDER_TAIL = ORDER + ("ent2",)
ORDER_DSA = ORDER_TAIL + dsa.STAGES

BASES = {
    # A seam task runs on its aput task's CTA, the first CTAs a launch
    # dispatches; its join task (which reads back its res') too.
    "aput": 0,
    "seam": 0,
    "ent": 128,
    # Past the entries' CTAs: their weights load while the entries run.
    "router": 192,
    "topk": 64,
    "up": 0,
    # Past most up tasks' CTAs: a down task's weights load while up runs.
    "down": 128,
    "cmb": 0,
    # A dense layer's: the gate/up tasks past the entries' CTAs (their
    # weights load while the seam and the entries run), then on the seam's
    # first CTAs; the down tasks on the seam's other CTAs.
    "dup": 140,
    "ddn": 76,
    "join": 0,
    "ent2": 128,
    # Past the join's and ent2's CTAs, whose earlier tasks end late: the
    # projections' weights stream while the join and the entries run.
    "dqa": 134,
    "dik": 198,
    # The index query and q_b on the join's CTAs: their weights load while
    # the entries and dqa run. The rest on CTAs with no projection task.
    "diq": 0,
    "dqb": 64,
    "dqn": 207,
    "dap": 216,
    "dih": 224,
    # Every CTA: a head's tasks wait on its q_b columns.
    "dabs": 0,
}


@functools.cache
def ffn_plan(
    dims: Dims,
    rows: int,
    tail: bool,
    dsa_dims: dsa.DsaDims | None,
    dense_dims: dense.DenseDims | None,
) -> Plan:
    """The FFN launch's plan for ``rows`` token rows, ending with the next
    layer's attention input when ``tail``; with ``dsa_dims`` (a tail, None
    for none) the next layer's DSA attention front. With ``dense_dims`` (a
    dense layer's, ``dense.dense_dims`` at ``rows``; None for a MoE
    layer's) the dense MLP runs in place of the router and the experts.
    The FFN half keeps no per-request state, so a verify's rows are plain
    rows (``chain`` 1); a DSA tail reads ``rows / tokens`` requests."""
    if dsa_dims is not None:
        if not tail:
            raise ValueError("a DSA tail follows the next layer's entry")
        dsa.check(dims.hidden, dsa_dims, rows, GRID)
        dims = replace(dims, dsa=dsa_dims)
    if dense_dims is not None:
        dense.check(dims.hidden, dense_dims, rows, GRID)
        dims = replace(dims, dense=dense_dims)
    if not 1 <= rows <= MAX_ROWS:
        raise ValueError(f"a launch serves 1 to {MAX_ROWS} rows, got {rows}")
    if dims.world > int(seam.MAX_WORLD):
        raise ValueError(
            f"the FFN launch's peer regions hold {int(seam.MAX_WORLD)} ranks, "
            f"got {dims.world}"
        )
    H, inter = dims.hidden, dims.inter
    regions = (
        seam.regions(H)
        + entry.regions(H)
        + router.regions(H)
        + experts.regions(H, inter)
        # Every plan holds the dense layers' and the tail's regions:
        # consecutive launches share one mailbox layout (the peer regions'
        # rows sit row_pairs apart).
        + dense.regions()
        + dsa.regions()
    )

    def bases(*names):
        return {k: BASES[k] for k in names}

    by_name = {
        stage.name: stage
        for stage in (
            seam.stages(bases("aput", "seam"), rows, H)
            + entry.stages(bases("ent"), rows, H, dense_dims is not None)
            + (
                dense.stages(bases(*dense.STAGES), rows, H, dense_dims)
                if dense_dims is not None
                else router.stages(bases("router", "topk"), rows, H)
                + experts.stages(bases("up", "down", "cmb"), rows, H, inter)
            )
            + seam.join_stages(bases("join"), rows, H, tail)
            + (
                entry.tail_stages(bases("ent2"), rows, H, dsa_dims is not None)
                if tail
                else ()
            )
            + (
                dsa.stages(bases(*dsa.STAGES), rows, dsa_dims)
                if dsa_dims is not None
                else ()
            )
        )
    }
    order = ORDER_DSA if dsa_dims is not None else ORDER_TAIL if tail else ORDER
    if dense_dims is not None:
        order = tuple(
            stage
            for name in order
            for stage in (dense.STAGES if name == "router" else (name,))
            if stage not in MOE_STAGES
        )
    fixed = seam.fixed(H)
    # The fixed regions sit past the rows of the widest launch, so that every
    # launch sharing the scratch finds them at one offset.
    row_pairs = Plan(
        grid=GRID,
        stages=(),
        regions=regions,
        rows=1,
        chain=1,
        world=dims.world,
        peers=tuple(r for r in seam.PEERS if r not in dict(fixed)),
        flags=seam.FLAGS,
    ).row_pairs
    plan = Plan(
        grid=GRID,
        stages=tuple(by_name[name] for name in order),
        regions=regions,
        rows=rows,
        chain=1,
        world=dims.world,
        peers=seam.PEERS,
        flags=seam.FLAGS,
        dims=dims,
        fixed=fixed,
        fixed_base=MAX_ROWS * row_pairs,
    )
    # The kernel's mailbox and workspace offsets are 32-bit byte offsets.
    if plan.scratch_pairs * 8 >= 1 << 31:
        raise ValueError("the FFN launch's mailbox exceeds 32-bit byte offsets")
    return plan


# ``layer`` and ``parity`` are runtime values: one binary serves every layer
# and both peer copies (the DSA tail's cache scalars are a namedtuple that
# never specializes, ``dsa.CacheScalars``).
@gluon.jit(do_not_specialize=["layer", "parity"])
def gluon_glm53_flash_ffn_gfx950(
    scratch,
    step,
    layer,
    bases,
    parity,
    seam_ops,
    entry_ops,
    router_ops,
    expert_ops,
    dense_ops,
    join_ops,
    tail_ops,
    dsa_ops,
    dsa_scalars,
    trace_buf,
    PLAN: gl.constexpr,
    RANK: gl.constexpr,
    HC_RMS_EPS: gl.constexpr,
    HC_EPS: gl.constexpr,
    NORM_EPS: gl.constexpr,
    TAIL_NORM_EPS: gl.constexpr,
    DSA_NORM_EPS: gl.constexpr,
):
    """One rank's FFN launch: every CTA runs its tasks of each stage in plan
    order, and the stages pass data through the mailbox.

    Args:
        scratch: int64 mailbox pairs on the group's symmetric heap.
        step: int32 [1] device step counter; with layer, it tags the
            launch's mailbox writes.
        layer: The layer slot of the launch tag.
        bases: int64 [world] symmetric heap bases of the group.
        parity: The peer regions' copy of this launch (0 or 1).
        seam_ops, entry_ops, router_ops, expert_ops, dense_ops, join_ops,
            tail_ops: The fields of seam.SeamOps, entry.EntryOps (the FFN
            sublayer's), router.RouterOps and experts.ExpertOps (read by a
            MoE layer's plan), dense.DenseOps (read by a dense layer's),
            seam.JoinOps and entry.EntryOps (the next layer's attention
            sublayer's, read with a tail) in order.
        dsa_ops, dsa_scalars: The fields of dsa.DsaOps and the MLA cache's
            strides (read with a DSA tail; ``dsa.cache_scalars``).
        trace_buf: None, or int64 [grid, trace.EVENTS, num_warps].
        PLAN: The plan key (``ffn_plan(...).key``).
        RANK: This rank in the group.
        HC_RMS_EPS: The mHC mixes' RMS epsilon.
        HC_EPS: The mHC epsilon.
        NORM_EPS: The FFN norm's epsilon.
        TAIL_NORM_EPS: The next layer's attention norm's epsilon (a tail).
        DSA_NORM_EPS: The next layer's q and kv latent norms' epsilon (a DSA
            tail).
    """
    D: gl.constexpr = schedule.dims(PLAN)
    H: gl.constexpr = D.hidden
    INTER: gl.constexpr = D.inter
    W: gl.constexpr = schedule.world(PLAN)
    G: gl.constexpr = schedule.grid(PLAN)
    table = trace.allocate(trace_buf)
    peers = mailbox.load_peers(bases, RANK, parity, W)
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, layer), PLAN, table, peers)
    ops = seam.SeamOps(*seam_ops)
    fops = entry.EntryOps(*entry_ops)
    rops = router.RouterOps(*router_ops)
    eops = experts.ExpertOps(*expert_ops)
    jops = seam.JoinOps(*join_ops)
    TAIL: gl.constexpr = schedule.has_stage(PLAN, "ent2")
    DSA: gl.constexpr = schedule.has_stage(PLAN, "dqa")
    DENSE: gl.constexpr = schedule.has_stage(PLAN, "dup")
    # A scheduling barrier between stages keeps each stage's loads and
    # registers in its own region.
    task, active = schedule.stage_task(PLAN, "aput")
    if active:
        seam.aput_stage(mb, task, ops, H, RANK, "aput")
    gl.amd.hint.sched_barrier()
    task, active = schedule.stage_task(PLAN, "seam")
    if active:
        seam.seam_stage(mb, task, ops, H, "seam")
    gl.amd.hint.sched_barrier()
    if DENSE:
        nops = dense.DenseOps(*dense_ops)
        task, active = schedule.stage_task(PLAN, "ent")
        if active:
            entry.entry_stage(
                mb,
                task,
                fops,
                H,
                HC_RMS_EPS,
                HC_EPS,
                NORM_EPS,
                "ent",
                "sp",
                True,
                "fp8",
                "xflag",
            )
        gl.amd.hint.sched_barrier()
        task, active = schedule.stage_task(PLAN, "dup")
        if active:
            dense.dup_stage(mb, task, nops, fops.q_out, fops.s_out, H, "dup")
        gl.amd.hint.sched_barrier()
        task, active = schedule.stage_task(PLAN, "ddn")
        if active:
            dense.ddn_stage(mb, task, nops, H, RANK, "ddn")
    else:
        task, active = schedule.stage_task(PLAN, "ent")
        if active:
            entry.entry_stage(
                mb,
                task,
                fops,
                H,
                HC_RMS_EPS,
                HC_EPS,
                NORM_EPS,
                "ent",
                "sp",
                True,
                "mxfp4",
                "xflag",
            )
        gl.amd.hint.sched_barrier()
        task, active = schedule.stage_task(PLAN, "router")
        if active:
            router.router_stage(mb, task, rops, H, "router")
        gl.amd.hint.sched_barrier()
        task, active = schedule.stage_task(PLAN, "topk")
        if active:
            router.topk_stage(mb.row(task), rops, H, "topk")
        gl.amd.hint.sched_barrier()
        picks = experts.pick_table(mb)
        experts.expert_tasks(mb, eops, fops.q_out, fops.s_out, H, INTER, picks)
        gl.amd.hint.sched_barrier()
        task, rounds = schedule.stage_rounds(PLAN, "cmb")
        for i in range(rounds):
            experts.cmb_stage(mb, task + i * G, eops, H, RANK, "cmb")
    gl.amd.hint.sched_barrier()
    task, active = schedule.stage_task(PLAN, "join")
    if active:
        seam.join_stage(mb, task, ops, jops, H, "join", TAIL)
    if TAIL:
        gl.amd.hint.sched_barrier()
        tops = entry.EntryOps(*tail_ops)
        task, active = schedule.stage_task(PLAN, "ent2")
        if active:
            entry.entry_stage(
                mb,
                task,
                tops,
                H,
                HC_RMS_EPS,
                HC_EPS,
                TAIL_NORM_EPS,
                "ent2",
                "sp2",
                False,
                "fp8",
                "axflag" if DSA else "",
            )
    if DSA:
        dops = dsa.DsaOps(*dsa_ops)
        gl.amd.hint.sched_barrier()
        task, active = schedule.stage_task(PLAN, "dqa")
        if active:
            dsa.dqa_stage(mb, task, dops, tops.q_out, tops.s_out, H, "dqa")
        gl.amd.hint.sched_barrier()
        task, active = schedule.stage_task(PLAN, "dik")
        if active:
            dsa.dik_stage(mb, task, dops, tops.x_out, H, "dik")
        gl.amd.hint.sched_barrier()
        task, active = schedule.stage_task(PLAN, "dqb")
        if active:
            dsa.dqb_stage(mb, task, dops, DSA_NORM_EPS, "dqb")
        gl.amd.hint.sched_barrier()
        task, active = schedule.stage_task(PLAN, "diq")
        if active:
            dsa.diq_stage(mb, task, dops, DSA_NORM_EPS, "diq")
        gl.amd.hint.sched_barrier()
        task, active = schedule.stage_task(PLAN, "dqn")
        if active:
            dsa.dqn_stage(mb, task, dops, dsa_scalars, DSA_NORM_EPS, "dqn")
        gl.amd.hint.sched_barrier()
        task, active = schedule.stage_task(PLAN, "dap")
        if active:
            dsa.dap_stage(mb, task, dops, dsa_scalars, "dap")
        gl.amd.hint.sched_barrier()
        task, active = schedule.stage_task(PLAN, "dih")
        if active:
            dsa.dih_stage(mb, task, dops, "dih")
        gl.amd.hint.sched_barrier()
        task, active = schedule.stage_task(PLAN, "dabs")
        if active:
            dsa.dabs_stage(mb, task, dops, "dabs")
    trace.flush(table, trace_buf)


def launch_gluon_glm53_flash_ffn_gfx950(
    plan: Plan,
    scratch: torch.Tensor,
    step: torch.Tensor,
    layer: int,
    bases: torch.Tensor,
    parity: int,
    rank: int,
    seam_ops: tuple,
    entry_ops: tuple,
    router_ops: tuple,
    expert_ops: tuple,
    dense_ops: tuple,
    join_ops: tuple,
    tail_ops: tuple,
    dsa_ops: tuple,
    dsa_scalars: tuple,
    trace_buf: torch.Tensor | None,
    eps: tuple[float, float, float, float, float],
) -> None:
    """Run one FFN launch of ``plan`` on this rank.

    Args:
        plan: The plan returned by ``ffn_plan``.
        scratch: int64 mailbox pairs on the group's symmetric heap, at least
            ``plan.scratch_pairs``.
        step: int32 ``[1]`` device step counter.
        layer: The layer slot of the launch tag (``< mailbox.LAYER_SLOTS``).
        bases: int64 ``[world]`` symmetric heap bases.
        parity: The peer regions' copy of this launch (0 or 1).
        rank: This rank in the TP group.
        seam_ops, entry_ops, router_ops, expert_ops, dense_ops, join_ops,
            tail_ops: the operand bundles' fields in order (``router_ops``
            and ``expert_ops`` read only by a MoE layer's plan,
            ``dense_ops`` only by a dense layer's, ``tail_ops`` only by a
            plan with a tail; any tensors of the right count otherwise).
        dsa_ops, dsa_scalars: ``dsa.DsaOps``' fields and the MLA cache's
            strides (``dsa.cache_scalars``), read only by a plan with a DSA
            tail (``dsa.placeholders`` otherwise).
        trace_buf: None, or int64 ``[grid, trace.EVENTS, num_warps]``.
        eps: The mHC RMS epsilon, the mHC epsilon, the FFN norm's epsilon,
            the next layer's attention norm's epsilon and its latent norms'
            epsilon (a DSA tail's).
    """
    if scratch.numel() < plan.scratch_pairs or scratch.dtype != torch.int64:
        raise ValueError(f"the launch needs {plan.scratch_pairs} int64 scratch pairs")
    gluon_glm53_flash_ffn_gfx950[(plan.grid,)](
        scratch,
        step,
        layer,
        bases,
        parity,
        seam_ops,
        entry_ops,
        router_ops,
        expert_ops,
        dense_ops,
        join_ops,
        tail_ops,
        dsa_ops,
        dsa_scalars,
        trace_buf,
        plan.key,
        rank,
        *eps,
        **launch_options(),
    )


def launch_options() -> dict:
    """The launch's compile options (a compile ahead passes them too)."""
    return {"num_warps": NUM_WARPS, **extern_compile_options()}
