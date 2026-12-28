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

"""A plain decoder layer of DeepSeek V4.1 decode as one launch a TP rank.

A plain layer has no indexer and no compressor, starts from the previous
launch's joined boundary and ends with the next layer's boundary (no Engram
write): its front (fmx when the previous launch left it the mixes, qkv, the
q / kv norms, wq_b), the attention core, the output projections, the FFN
half and the join. The stages are ``layer.py``'s, in one fixed sequence:
this kernel is the place for the plain layer's own schedule and stages.
The arguments and the mailbox layout are ``gluon_deepseek_v41_layer_gfx950``'s
(``layer.launch_gluon_deepseek_v41_layer_gfx950`` with this kernel).
"""

from __future__ import annotations

import functools

from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (
    core,
    experts,
    front,
    head,
    layer,
    moe_input,
    routed,
    router,
    seam,
    shared,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41.dims import Dims
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Plan


@functools.cache
def plain_plan(
    dims: Dims,
    rows: int,
    chain: int,
    mixes: bool,
    core_widths: tuple[int, int],
    fold_in: bool = False,
    fold_out: bool = False,
    token_parallel: bool = False,
    token_input: bool = False,
    token_exit: int = 0,
) -> Plan:
    """Return a plain layer's plan (``layer.layer_plan`` without a selection,
    compressor, entry or Engram write, with the next layer's boundary;
    ``layer.fold_plan``'s folds)."""
    return layer.fold_plan(
        layer.layer_plan(
            dims,
            rows,
            chain,
            None,
            0,
            False,
            mixes,
            True,
            False,
            core_widths,
            False,
            token_parallel,
            token_input,
            token_exit,
        ),
        fold_in,
        fold_out,
    )


@gluon.jit
def _front(
    mb,
    mbo,
    PLAN: gl.constexpr,
    RANK: gl.constexpr,
    OPS: gl.constexpr,
    front_ops,
    mix_ops,
    swa_page_stride,
    swa_pages,
    Q_EPS: gl.constexpr,
    KV_EPS: gl.constexpr,
):
    H: gl.constexpr = schedule.dims(PLAN).hidden
    G: gl.constexpr = schedule.grid(PLAN)
    ops = front.FrontOps(*layer._args(front_ops, OPS[0]))
    if schedule.has_stage(PLAN, "xgs"):
        # This rank started the launch: its last launch's stores are in.
        task, active = schedule.stage_task(PLAN, "xgs")
        if active:
            mb.stamp("xgs", trace.START)
            mb.raise_flag_peers("xgf", RANK)
            mb.stamp("xgs", trace.END)
        gl.amd.hint.sched_barrier()
    if schedule.has_stage(PLAN, "fmx"):
        task, active = schedule.stage_task(PLAN, "fmx")
        if active:
            seam.mix_stage(
                mbo.row(task),
                task,
                seam.MixOps(*layer._args(mix_ops, OPS[5])),
                H,
                layer._RMS_EPS,
                layer._HC_EPS,
                "fmx",
                "sp",
                "amx",
                True,
            )
        gl.amd.hint.sched_barrier()
    OWN: gl.constexpr = front.own_rows(PLAN)
    task, rounds = schedule.stage_rounds(PLAN, "qkv")
    for i in range(rounds):
        front.qkv_stage(mb, task + i * G, ops, H, False, "qkv", RANK, OWN)
    gl.amd.hint.sched_barrier()
    WQB: gl.constexpr = schedule.stage_tasks(PLAN, "wqb")
    wqb_task, wqb_rounds = schedule.stage_rounds(PLAN, "wqb")
    # With qn and kv on CTAs without a qkv task their wqb weights issue
    # first (front.wqb_early).
    WQB_EARLY: gl.constexpr = front.wqb_early(PLAN)
    if WQB_EARLY:
        wqb_wts = front.wqb_weights(
            gl.minimum(wqb_task, WQB - 1),
            ops,
            front.wqb_columns(schedule.rows(PLAN)),
            wqb_rounds > 0,
        )
    SPREAD: gl.constexpr = front.wqb_spread(PLAN)
    if SPREAD:
        # The spread tasks' weights (front.wqb_spread_weights) past the CTA's
        # qkv task and before its qn / kv task (up to 8 rows those CTAs run no
        # qkv task: their weights land before their polls). An attention core
        # CTA runs its task in _ffn, past its keys' loads (core.att_keys).
        sp_first, sp_count = front.wqb_spread_cta(PLAN)
        _, att_here = schedule.stage_task(PLAN, "att")
        sp_count = sp_count * (1 - att_here.to(gl.int32))
        sp_wts = front.wqb_spread_weights(PLAN, ops, sp_first, sp_count)
    task, active = schedule.stage_task(PLAN, "qn")
    if active:
        front.qn_stage(mb, RANK * OWN + task, ops, Q_EPS, "qn", OWN > 0)
    gl.amd.hint.sched_barrier()
    # kv's CTAs raise its flag past their wqb task: the release would wait
    # for the SWA record's stores (1.5-2 us under load), and that wqb task
    # ended the last.
    kv_task, kv_active = schedule.stage_task(PLAN, "kv")
    kv_row = RANK * OWN + kv_task
    if kv_active:
        front.kv_stage(
            mb,
            kv_row,
            ops,
            swa_page_stride,
            swa_pages,
            KV_EPS,
            "kv",
            False,
            OWN > 0,
            RANK,
        )
    gl.amd.hint.sched_barrier()
    # The wqb weights of the CTA's first wqb task load past its qkv, qn and
    # kv tasks, under the wait on every row's q: issued before qn / kv (their
    # CTAs run qkv and wqb tasks past 8 rows), their issue held those tasks
    # ~2.5 us. A CTA without a wqb task loads none (up to 8 rows half the
    # CTAs).
    if SPREAD:
        if sp_count > 0:
            front.wqb_spread_stage(mb, sp_first, sp_count, ops, sp_wts, "wqb", OWN > 0)
    else:
        if not WQB_EARLY:
            wqb_wts = front.wqb_weights(
                gl.minimum(wqb_task, WQB - 1),
                ops,
                front.wqb_columns(schedule.rows(PLAN)),
                wqb_rounds > 0,
            )
        if wqb_rounds > 0:
            front.wqb_stage(mb, wqb_task, ops, wqb_wts, "wqb", OWN > 0)
    if kv_active:
        mb.raise_flag("kvf", mb.row_offset(kv_row))
    gl.amd.hint.sched_barrier()
    if schedule.has_stage(PLAN, "kvc"):
        # The peers' rows' SWA records, from their owners' kv, past the
        # CTA's wqb task (its flag at once: the attention waits for it).
        task, active = schedule.stage_task(PLAN, "kvc")
        if active:
            front.kvc_stage(
                mb,
                gl.where(task >= RANK * OWN, task + OWN, task),
                ops,
                swa_page_stride,
                swa_pages,
                "kvc",
            )
        gl.amd.hint.sched_barrier()
    if WQB > G and not SPREAD:
        for i in range(1, wqb_rounds):
            gl.amd.hint.sched_barrier()
            task = wqb_task + i * G
            front.wqb_stage(
                mb,
                task,
                ops,
                front.wqb_weights(task, ops, front.wqb_columns(schedule.rows(PLAN))),
                "wqb",
                OWN > 0,
            )


@gluon.jit
def _ffn(
    mb,
    mbo,
    PLAN: gl.constexpr,
    OPS: gl.constexpr,
    RANK: gl.constexpr,
    seam_ops,
    norm_ops,
    router_ops,
    shared_ops,
    expert_ops,
    tail_ops,
    head_ops,
    core_ops,
    CORE_DIMS: gl.constexpr,
    front_ops,
):
    D: gl.constexpr = schedule.dims(PLAN)
    H: gl.constexpr = D.hidden
    INTER: gl.constexpr = D.inter
    G: gl.constexpr = schedule.grid(PLAN)
    ops = seam.SeamOps(*layer._args(seam_ops, OPS[6]))
    nops = moe_input.NormOps(*layer._args(norm_ops, OPS[7]))
    rops = router.RouterOps(*layer._args(router_ops, OPS[8]))
    sops = shared.SharedOps(*layer._args(shared_ops, OPS[9]))
    eops = experts.ExpertOps(*layer._args(expert_ops, OPS[10]))
    tops = seam.TailOps(*layer._args(tail_ops, OPS[11]))
    hops = head.HeadOps(*layer._args(head_ops, OPS[12]))
    cops = core.CoreOps(
        *layer._args(core_ops, OPS[13]), CORE_DIMS[0], CORE_DIMS[1], CORE_DIMS[2]
    )
    if front.wqb_spread(PLAN):
        # An attention core CTA's spread wqb task (front.wqb_spread_runs: one)
        # with its att task's keys' loads issued before the query's poll
        # (core.att_keys), then att with those keys: they land before the
        # query.
        gl.static_assert(
            schedule.stage_tasks(PLAN, "att") <= G, "an att task a CTA up to 8 rows"
        )
        task, active = schedule.stage_task(PLAN, "att")
        if active:
            # The keys' lengths and slots (one round trip), the wq_b weights,
            # then the keys' rows: in that order the rows' wait on the slots
            # does not wait for the weights (loads return in order).
            index = core.att_keys_index(mb, task, cops)
            gl.amd.hint.sched_barrier()
            fops = front.FrontOps(*layer._args(front_ops, OPS[0]))
            sp_first, sp_count = front.wqb_spread_cta(PLAN)
            sp_wts = front.wqb_spread_weights(PLAN, fops, sp_first, sp_count)
            gl.amd.hint.sched_barrier()
            keys = core.att_keys(mb, task, cops, index)
            gl.amd.hint.sched_barrier()
            front.wqb_spread_stage(
                mb, sp_first, sp_count, fops, sp_wts, "wqb", front.own_rows(PLAN) > 0
            )
            core.att_stage(mb, task, cops, "att", keys=keys)
    else:
        task, rounds = schedule.stage_rounds(PLAN, "att")
        for i in range(rounds):
            core.att_stage(mb, task + i * G, cops, "att")
    gl.amd.hint.sched_barrier()
    task, rounds = schedule.stage_rounds(PLAN, "atc")
    for i in range(rounds):
        core.atc_stage(mb, task + i * G, cops, "atc")
    gl.amd.hint.sched_barrier()
    task, active = schedule.stage_task(PLAN, "woa")
    if active:
        head.woa_stage(mb, task, hops, True, "woa")
    gl.amd.hint.sched_barrier()
    # Up to 16 rows the seam's inputs that wait for nothing of its stage
    # (the streams, the attention mixes, the mix weights) load before the
    # CTA's wob task (past 16 rows they would spill).
    SEAM: gl.constexpr = schedule.stage_tasks(PLAN, "seam")
    seam_task, seam_active = schedule.stage_task(PLAN, "seam")
    seam_in = None
    if schedule.owner_rows(PLAN) <= 16:
        seam_in = seam.seam_inputs(
            mbo,
            gl.minimum(seam_task, SEAM - 1),
            ops,
            H,
            False,
            layer._mix_region(PLAN),
        )
    task, active = schedule.stage_task(PLAN, "wob")
    if active:
        head.wob_stage(mb, task, hops, H, RANK, "wob")
    gl.amd.hint.sched_barrier()
    # A runtime-true branch around seam: the join runs on seam's CTAs with
    # the same index and address arithmetic (layer.py).
    if gl.program_id(0) < G:
        if seam_active:
            seam.seam_stage(
                mbo,
                seam_task,
                ops,
                H,
                "seam",
                False,
                "",
                layer._mix_region(PLAN),
                seam_in,
            )
    gl.amd.hint.sched_barrier()
    task, active = schedule.stage_task(PLAN, "nrm")
    if active:
        moe_input.nrm_stage(mbo.row(task), H, layer._RMS_EPS, "nrm")
    gl.amd.hint.sched_barrier()
    task, active = schedule.stage_task(PLAN, "router")
    if active:
        router.router_stage(mbo, task, rops, nops, H, "router")
    gl.amd.hint.sched_barrier()
    task, active = schedule.stage_task(PLAN, "xq")
    if active:
        moe_input.xq_stage(mbo, task, nops, H, "xq", RANK)
    gl.amd.hint.sched_barrier()
    task, rounds = schedule.stage_rounds(PLAN, "shu")
    for i in range(rounds):
        shared.shu_stage(mb, task + i * G, sops, H, INTER, "shu")
    gl.amd.hint.sched_barrier()
    task, active = schedule.stage_task(PLAN, "topk")
    if active:
        router.topk_stage(mbo.row(task), rops, H, "topk")
    gl.amd.hint.sched_barrier()
    task, active = schedule.stage_task(PLAN, "mix")
    if active:
        seam.mix_stage(
            mbo.row(task),
            task,
            ops,
            H,
            layer._RMS_EPS,
            layer._HC_EPS,
            "mix",
            "sp",
            "fmx",
            False,
        )
    gl.amd.hint.sched_barrier()
    task, active = schedule.stage_task(PLAN, "sha")
    if active:
        shared.sha_stage(mb, task, INTER, "sha")
    gl.amd.hint.sched_barrier()
    # Up to 8 rows at TP4 the join's inputs go to LDS before the CTA's down
    # task puts its partials (seam.join_stash): its loads would wait for
    # those puts.
    JST: gl.constexpr = (
        schedule.rows(PLAN) <= 8
        and schedule.world(PLAN) == 4
        and not schedule.token_parallel(PLAN)
        and schedule.has_stage(PLAN, "down")
        and schedule.has_stage(PLAN, "join")
    )
    jtask, jactive = schedule.stage_task(PLAN, "join")
    stash = None
    if JST:
        stash = seam.join_stash(mbo)
    routed.routed_stages(
        mb, PLAN, eops, sops, H, INTER, RANK, stash, jtask, jactive, tops
    )
    gl.amd.hint.sched_barrier()
    if JST:
        _, drounds = schedule.stage_rounds(PLAN, "down")
        if drounds == 0:
            seam.stash_store(stash, seam.stash_load(mbo, jtask, tops, H, jactive))
    if jactive:
        seam.seam_stage(mbo, jtask, tops, H, "join", True, "", "", None, stash)
    gl.amd.hint.sched_barrier()
    if schedule.has_stage(PLAN, "xn"):
        task, active = schedule.stage_task(PLAN, "xn")
        if active:
            moe_input.nrm_stage(mbo.row(task), H, layer._RMS_EPS, "xn", "sp2", "rs2")
        gl.amd.hint.sched_barrier()
    if schedule.has_stage(PLAN, "xa"):
        task, active = schedule.stage_task(PLAN, "xa")
        if active:
            moe_input.xa_stage(
                mbo,
                task,
                tops,
                H,
                layer._RMS_EPS,
                "xa",
                "yw2",
                "yflag2",
                "sp2",
                None,
                "rs2" if schedule.has_stage(PLAN, "xn") else "",
            )
    if schedule.has_stage(PLAN, "xex"):
        gl.amd.hint.sched_barrier()
        task, rounds = schedule.stage_rounds(PLAN, "xex")
        for i in range(rounds):
            seam.xex_stage(mb, task + i * G, tops, H, RANK, "xex")
    if schedule.has_stage(PLAN, "xet"):
        gl.amd.hint.sched_barrier()
        task, rounds = schedule.stage_rounds(PLAN, "xet")
        for i in range(rounds):
            seam.xex_stage(mb, task + i * G, tops, H, RANK, "xet")
    if schedule.has_stage(PLAN, "xey"):
        gl.amd.hint.sched_barrier()
        task, rounds = schedule.stage_rounds(PLAN, "xey")
        for i in range(rounds):
            seam.xex_stage(mb, task + i * G, tops, H, RANK, "xey")


# As gluon_deepseek_v41_layer_gfx950: one binary serves every layer and both
# peer copies.
@gluon.jit(do_not_specialize=["layer", "parity", "swa_page_stride", "swa_pages"])
def gluon_deepseek_v41_plain_gfx950(
    scratch,
    step,
    layer,
    bases,
    parity,
    front_ops,
    index_ops,
    select_ops,
    compress_ops,
    entry_ops,
    mix_ops,
    swa_page_stride,
    swa_pages,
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
    OPS: gl.constexpr,
    Q_EPS: gl.constexpr,
    KV_EPS: gl.constexpr,
    IQ_SCALE: gl.constexpr,
    SELECT_DIMS: gl.constexpr,
    COMPRESS_DIMS: gl.constexpr,
    CORE_DIMS: gl.constexpr,
    ENGRAM_EPS: gl.constexpr,
):
    """One rank's launch of a plain layer's ``PLAN`` (``plain_plan``). The
    arguments are ``gluon_deepseek_v41_layer_gfx950``'s; the index, select,
    compress, entry and Engram groups are unread."""
    table = trace.allocate(trace_buf)
    W: gl.constexpr = schedule.world(PLAN)
    # One CTA an XCD (the last 8) reads the code into its XCD's L2: a layer's
    # weights streamed through it since the last launch.
    if gl.program_id(0) >= gl.num_programs(0) - 8:
        mailbox.warm_code(128 * 1024)
    tag = mailbox.launch_tag(step, layer)
    TOKPAR: gl.constexpr = schedule.token_parallel(PLAN)
    if TOKPAR:
        peers = mailbox.load_peers(bases, RANK, parity, W)
        mb = mailbox.Mailbox(scratch, tag, PLAN, table, peers)
        # The view of the rank's own rows (the per-row stages').
        mbo = mailbox.Mailbox(
            scratch + RANK * schedule.owner_rows(PLAN) * schedule.row_pairs(PLAN),
            tag,
            schedule.own_plan(PLAN),
            table,
            peers,
        )
        # A runtime-true branch around the front, as in the layer kernel.
        if layer < 1 << 30:
            _front(
                mb,
                mbo,
                PLAN,
                RANK,
                OPS,
                front_ops,
                mix_ops,
                swa_page_stride,
                swa_pages,
                Q_EPS,
                KV_EPS,
            )
    else:
        if layer < 1 << 30:
            fmb = mailbox.Mailbox(scratch, tag, PLAN, table)
            _front(
                fmb,
                fmb,
                PLAN,
                RANK,
                OPS,
                front_ops,
                mix_ops,
                swa_page_stride,
                swa_pages,
                Q_EPS,
                KV_EPS,
            )
        gl.amd.hint.sched_barrier()
        if W > 1:
            peers = mailbox.load_peers(bases, RANK, parity, W)
            mb = mailbox.Mailbox(scratch, tag, PLAN, table, peers)
        else:
            mb = mailbox.Mailbox(scratch, tag, PLAN, table)
        mbo = mb
    gl.amd.hint.sched_barrier()
    _ffn(
        mb,
        mbo,
        PLAN,
        OPS,
        RANK,
        seam_ops,
        norm_ops,
        router_ops,
        shared_ops,
        expert_ops,
        tail_ops,
        head_ops,
        core_ops,
        CORE_DIMS,
        front_ops,
    )
    trace.flush(table, trace_buf)
    if schedule.has_stage(PLAN, "adv"):
        _advance_step(step, schedule.grid(PLAN))


@gluon.jit
def _advance_step(step, G: gl.constexpr):
    """Move ``step[0]`` on once every CTA of the launch is done: each CTA
    counts itself in ``step[1]`` (0 between launches), and the last one
    resets the count and increments the step. Every CTA read the step when
    it began (the barrier covers the CTA's warps), so the launch's tag
    stays the same. The count is relaxed: the next launch sees the step
    past the kernel boundary, and an acquire-release here wrote back and
    invalidated each finished CTA's L2 under the CTAs still running."""
    gl.barrier()
    done = gl.atomic_add(step + 1, 1, sem="relaxed", scope="gpu")
    if done == G - 1:
        gl.store(step + 1, 0)
        gl.store(step, gl.load(step) + 1)
