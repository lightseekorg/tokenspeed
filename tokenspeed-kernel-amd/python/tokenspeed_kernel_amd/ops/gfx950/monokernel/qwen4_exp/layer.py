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

"""One Qwen4-Exp decoder layer (Qwen3.8-Flash-Next, Qwen4-35B-A3B, ...) as one
launch, for 1 to ``MAX_ROWS`` token rows (decode, or the chained rows of a
speculative verify: ``Plan.chain``; a QSA layer's prefix launch, which ends
after Q2, takes ``PREFIX_MAX_ROWS``). A plan carries the layer's dimensions
(``Plan.dims``, ``dims.py``), so each geometry compiles its own launches.

Both layer kinds share the hyper-connection mixers (hc.py), the output
projection and residual combine (out_proj.py) and the MoE (moe.py):

    Gated DeltaNet layer:  [p1 p2] a1 a2 | b1 b3 (gdn.py)                | c1 | m1 m2 m3 m4 m5
    QSA attention layer:   a1 a2 | q1 q2 q3 q4 q5 q6 (qsa.py) | c1 | m1 m2 m3 m4 m5 [f1 f2]

``p1 p2`` are the PLE stages of the layers that have one (ple.py). ``f1 f2``
are the final mixer of the model, which the launch of the last layer also runs.

A launch reads the input streams ``h_in`` and writes the output streams
``h_out`` (both BF16 ``[rows, 4 * hidden]``). It also updates the caches of
the layer: the GDN conv and SSM state, the PLE state, or the KV cache and the
QSA indexer caches. In a verify, it also updates the verify scratch and
staging of TokenSpeed.

Placement: every CTA walks the stages in order. A task issues its weight loads
before it polls its inputs. So the weights of a stage stream while the stages
before it compute, but only on CTAs that finished their earlier tasks. The
stage bases put each stage on CTAs that are free early. For example, M1
shares the CTAs of A1, which finish long before the MLP half starts.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import torch
from tokenspeed_kernel_amd._extern import extern_compile_options
from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel import (
    mailbox,
    schedule,
    trace,
    warm,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import LAYER_SLOTS, Plan, Stage
from tokenspeed_kernel_amd.ops.gfx950.monokernel.qwen4_exp import dims as _dims
from tokenspeed_kernel_amd.ops.gfx950.monokernel.qwen4_exp import (
    gdn,
    hc,
    moe,
    moe_bf16,
    out_proj,
    ple,
    qsa,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.qwen4_exp.weights import (
    DeltaLayerWeights,
    MoeBf16Weights,
    QsaLayerWeights,
)

GRID = 256
NUM_WARPS = 8
# s_sleep units (64 clocks each) CTAs without a mixer task wait at the start.
HEAD_SLEEP = gl.constexpr(32)
# C1's first CTA: C1 runs on CTAs C1_BASE .. C1_BASE + hidden / 16 - 1. A
# Gated DeltaNet layer whose B3 takes other CTAs than B1's moves it
# (delta_plan).
C1_BASE = 96
# The routed and shared experts' formats a plan supports: MXFP4 weights and
# activations (moe.py) or BF16 (moe_bf16.py).
EXPERTS = ("mxfp4", "bf16")
# The KV cache dtypes the QSA layer reads and writes: BF16, or FP8 E4M3 at
# unit scale (the regular QSA path's FP8 cache, which takes no KV scales).
KV_DTYPES = (torch.bfloat16, torch.float8_e4m3fn)
# Past 2 rows, a Gated DeltaNet layer's CTAs 0 .. WARM_TASKS - 1 warm the
# next launch's late first-projection weights (warm.py) before C1. They are
# idle from B1's end to the MoE once M1 starts after them.
WARM_TASKS = 28


def _mix_base(dims: _dims.Dims) -> int:
    """The base of a mixer's mix stage (A2), on the grid's last CTAs. The
    first projection (B1 or Q1) fills the grid from the low CTAs, so it has
    as few tasks as the geometry allows on A2's CTAs, where it would start
    only after A2."""
    return GRID - dims.mix_tasks


def _up_base(dims: _dims.Dims, down_base: int) -> int:
    """The base of the MXFP4 M4 for M5 at ``down_base``: CTA 93 (its routed
    tasks then cover M5's CTAs), or later where the shared expert's tasks,
    which follow the routed ones and end last, would else take CTAs with an
    M5 task and delay it."""
    return max(93, down_base + dims.column_tasks - dims.top_k * dims.rank_blocks)


def _tail(
    src: tuple[str, ...],
    final: bool,
    rows: int,
    experts: str,
    warm_next: bool,
    out_base: int,
    dims: _dims.Dims,
) -> tuple[Stage, ...]:
    """The output projection (C1, at CTA ``out_base``), the MLP mixer and the
    MoE. ``src`` names the mailbox region of the input streams, if any.
    ``experts`` is the experts' format (:data:`EXPERTS`). With ``warm_next``,
    warm tasks (``w1``) run first, and M1 starts after their CTAs.

    With ``final``, the model's final mixer runs after the MoE on the output
    streams (M5 also publishes them in region ``h``), on CTAs that are idle
    then, and writes the LM head's input.
    """
    final_mixer = (
        hc.stages("f_", {"f1": 57, "f2": 0}, rows, ("h",), False, dims) if final else ()
    )
    if experts not in EXPERTS:
        raise ValueError(f"experts must be one of {EXPERTS}, got {experts!r}")
    mxfp4 = experts == "mxfp4"
    return (
        *((Stage("w1", WARM_TASKS, 0),) if warm_next else ()),
        *out_proj.stages({"c1": out_base}, "a_", src, dims),
        # The MLP mixer also publishes its row as MXFP4 for MXFP4 experts.
        *hc.stages(
            "m_",
            {"m1": WARM_TASKS if warm_next else 0, "m2": 176},
            rows,
            ("w",),
            mxfp4,
            dims,
        ),
        *(moe if mxfp4 else moe_bf16).stages(
            # M5 first takes the CTAs after M4's: their M5 weights stream
            # while M4 runs. The shared expert's M4 tasks take none of M5's
            # (_up_base).
            (
                {"m3": 28, "m4s": 240, "m4": _up_base(dims, 96), "m5": 96}
                if mxfp4
                else {"m3": 28, "m4": 93, "m5": 96}
            ),
            rows,
            "m_",
            "w",
            ("h",) if final else (),
            dims,
        ),
        *final_mixer,
    )


def _regions(attention, final: bool, experts: str, dims: _dims.Dims):
    mxfp4 = experts == "mxfp4"
    final_regions = (
        hc.regions("f_", False, dims) + (("h", dims.width // 2),) if final else ()
    )
    return (
        hc.regions("a_", False, dims)
        + attention
        + out_proj.regions(dims)
        + hc.regions("m_", mxfp4, dims)
        + (moe.regions(dims) if mxfp4 else moe_bf16.regions(dims))
        + final_regions
    )


def experts_format(weights: DeltaLayerWeights | QsaLayerWeights) -> str:
    """The format (:data:`EXPERTS`) of a packed layer's experts."""
    return "bf16" if isinstance(weights.moe, MoeBf16Weights) else "mxfp4"


@functools.cache
def delta_plan(
    dims: _dims.DeltaDims, with_ple: bool, rows: int, chain: int, experts: str
) -> Plan:
    """The plan of a Gated DeltaNet layer of dimensions ``dims`` for ``rows``
    token rows, ``chain`` consecutive rows per request (``Plan.chain``), with
    ``experts`` in the format :data:`EXPERTS` names.

    With ``with_ple``, the PLE stages (ple.py) first turn the input streams
    into the streams the rest of the layer reads (mailbox region ``ph``).
    """
    src = ("ph",) if with_ple else ()
    # Where B1 leaves CTAs free, B3 takes them: past 2 rows it does not share
    # B1's loads, and on a CTA with a B1 task its state loads would start
    # only after that task. C1 then takes the CTAs before B3's, since on
    # B3's its weights would stream only after B3.
    spare = dims.proj_tasks + dims.value_heads <= GRID
    b3_base = dims.proj_tasks if spare else 28
    c1_base = (b3_base - dims.column_tasks) % GRID if spare else C1_BASE
    stages = (
        # P2 takes CTAs without an A1 task where it can: A1's loads then
        # need not wait behind P2's.
        *(ple.stages({"p1": 0, "p2": 96}, rows, dims) if with_ple else ()),
        *hc.stages("a_", {"a1": 0, "a2": _mix_base(dims)}, rows, src, False, dims),
        # B1's slots map to its tasks so that the z tasks avoid A2's CTAs
        # (gdn.Z_FIRST).
        *gdn.stages({"b1": 0, "b3": b3_base}, rows, chain, "a_", dims),
        # Past 2 rows, the layer warms the next one's weights (WARM_TASKS).
        *_tail(src, False, rows, experts, rows > 2, c1_base, dims),
    )
    regions = _regions(gdn.regions(dims), False, experts, dims) + (
        ple.regions(dims) if with_ple else ()
    )
    return Plan(
        grid=GRID,
        stages=stages,
        regions=regions,
        rows=rows,
        chain=chain,
        dims=dims,
    )


@functools.cache
def qsa_plan(
    dims: _dims.QsaDims, final: bool, rows: int, chain: int, experts: str, prefix: bool
) -> Plan:
    """The plan of a QSA full-attention layer of dimensions ``dims`` for
    ``rows`` token rows, ``chain`` per request (``Plan.chain``), with
    ``experts`` in the format :data:`EXPERTS` names. With ``final``, the final mixer of the model runs
    after the layer (see :func:`_tail`).

    With ``prefix`` (the prefix launch of an MTP draft's first step), the
    plan runs the stages up to Q2 only: every row writes its K / V and, when
    accepted, its index key (``launch_gluon_qwen4_exp_qsa_layer_gfx950``).
    Such a plan serves ``PREFIX_MAX_ROWS`` rows: the mixer and Q1 run the
    rows in passes of ``bf16.PASS_ROWS``, and Q2 its tasks in rounds.
    """
    mixer = hc.stages("a_", {"a1": 0, "a2": _mix_base(dims)}, rows, (), False, dims)
    if prefix:
        # The prefix plan holds only its own stages' regions: a row of them
        # is a few thousand pairs, where a decode row also holds the block
        # scores of the longest context. So PREFIX_MAX_ROWS rows of a prefix
        # launch fit the scratch of the decode launches.
        return Plan(
            grid=GRID,
            stages=(*mixer, *qsa.write_stages({"q1": 28, "q2": 200}, rows, "a_", dims)),
            regions=hc.regions("a_", False, dims) + qsa.write_regions(dims),
            rows=rows,
            chain=chain,
            dims=dims,
        )
    # Q6 takes the CTAs before C1's, and wraps to those after C1's when it
    # runs more rows of tasks at once than fit there (qsa.merge_rows): C1's
    # weights then stream while Q6 runs.
    merges = dims.merge_tasks * qsa.merge_rows(dims, rows)
    assert dims.merge_tasks * qsa.MERGE_ROWS <= C1_BASE
    assert merges <= GRID - dims.column_tasks
    attention = qsa.stages(
        {
            "q1": 28,
            "q2": 200,
            "q3": 0,
            "q4": 20,
            "q5": 68,
            "q6": (C1_BASE - max(merges, C1_BASE)) % GRID,
        },
        rows,
        chain,
        "a_",
        dims,
    )
    tail = _tail((), final, rows, experts, False, C1_BASE, dims)
    return Plan(
        grid=GRID,
        stages=(*mixer, *attention, *tail),
        regions=_regions(qsa.regions(dims), final, experts, dims),
        rows=rows,
        chain=chain,
        dims=dims,
    )


@gluon.constexpr_function
def _stream_src(plan):
    """Where the attention half reads the layer's streams: the PLE stages'
    region ``ph``, or "" for the global input."""
    return "ph" if plan.plan.has_stage("p1") else ""


@gluon.constexpr_function
def _hidden(plan):
    """A stream's width (``Dims.hidden``)."""
    return plan.plan.dims.hidden


@gluon.constexpr_function
def _value_heads(plan):
    """A Gated DeltaNet layer's value heads."""
    return plan.plan.dims.value_heads


# (Compile-time functions read no plain Python function: these repeat
# ple.conv_tasks and qsa.prologue_tasks.)
@gluon.constexpr_function
def _conv_tasks(plan):
    """P2's tasks a row (``ple.conv_tasks``)."""
    return plan.plan.dims.width // (int(ple.CHUNK) * int(ple.PASSES))


@gluon.constexpr_function
def _prologue_tasks(plan):
    """Q2's tasks a row (``qsa.prologue_tasks``)."""
    return plan.plan.dims.heads + int(qsa.KV_HEADS) + int(qsa.IDX_HEADS) + 1


@gluon.constexpr_function
def _select_chunks(plan):
    """Q4's tasks a row (``QsaDims.select_chunks``)."""
    return plan.plan.dims.select_chunks


@gluon.constexpr_function
def _merge_tasks(plan):
    """Q6's tasks a row (``QsaDims.merge_tasks``)."""
    return plan.plan.dims.merge_tasks


@gluon.constexpr_function
def _max_rounds(plan, name):
    """The most rounds a CTA runs of stage ``name``."""
    return -(-plan.plan.stage(name).tasks // plan.plan.grid)


@gluon.constexpr_function
def _stage_name(plan, index):
    return plan.plan.stages[index].name


@gluon.jit
def _attention_mixer(mb, streams, mixer, PLAN: gl.constexpr):
    task, active = schedule.stage_task(PLAN, "a1")
    if active:
        hc.reduce_stage(mb, task, streams, mixer, "a_", "a1")
    task, active = schedule.stage_task(PLAN, "a2")
    if active:
        hc.mix_stage(mb, task, streams, mixer, "a_", None, False, "a2")


@gluon.constexpr_function
def _bf16_experts(plan):
    """Whether the plan's experts are BF16 (``moe_bf16.py``)."""
    return any(name == "dnb" for name, _ in plan.plan.regions)


@gluon.constexpr_function
def _mxfp4_experts(plan):
    """Whether the plan's experts are MXFP4 (``moe.py``)."""
    return not _bf16_experts(plan)


@gluon.jit
def _expert_weights(experts, PLAN: gl.constexpr):
    """The MoE operand bundle of the plan's expert format."""
    if _bf16_experts(PLAN):
        weights = moe_bf16.Weights(*experts)
    else:
        weights = moe.Weights(*experts)
    return weights


@gluon.jit
def _expert_stages(mb, h_out, experts, OUT: gl.constexpr, PLAN: gl.constexpr):
    """M4 and M5. With MXFP4 experts, a CTA with a task of each runs them as
    one helper, which issues the M5 weight loads before M4 ends."""
    if _bf16_experts(PLAN):
        first, rounds = schedule.stage_rounds(PLAN, "m4")
        for i in range(rounds):
            moe_bf16.up_stage(mb, first + i * schedule.grid(PLAN), experts, "m_")
        task, active = schedule.stage_task(PLAN, "m5")
        if active:
            moe_bf16.down_stage(mb, task, experts, h_out, "m_", "w", OUT)
    else:
        _mxfp4_expert_stages(mb, h_out, experts, OUT, PLAN)


@gluon.jit
def _mxfp4_expert_stages(mb, h_out, experts, OUT: gl.constexpr, PLAN: gl.constexpr):
    if schedule.has_stage(PLAN, "m4s"):
        shared_task, shared_active = schedule.stage_task(PLAN, "m4s")
        if shared_active:
            moe.shared_up_stage(mb, shared_task, experts, "m_")
    up_task, up_active = schedule.stage_task(PLAN, "m4")
    down_task, down_active = schedule.stage_task(PLAN, "m5")
    if up_active & down_active & moe.fused(PLAN):
        moe.up_down_stage(mb, up_task, down_task, experts, h_out, "m_", "m_", "w", OUT)
    else:
        if up_active:
            moe.up_stage(mb, up_task, experts, "m_")
        if down_active:
            moe.down_stage(mb, down_task, experts, h_out, "m_", "w", OUT)


@gluon.jit
def _tail_stages(
    mb,
    streams,
    h_out,
    out_w,
    mlp_mixer,
    experts,
    final_mixer,
    mixed_out,
    warm_ptr,
    warm_quads,
    PLAN: gl.constexpr,
):
    """The stages of :func:`_tail` (``streams``: the layer's input).
    The function reads ``final_mixer`` (the operand of ``hc.Mixer``) and
    ``mixed_out`` only when ``PLAN`` has the final mixer, and the
    ``4 * warm_quads`` int32 words at ``warm_ptr`` only when it has the
    warm tasks."""
    OUT: gl.constexpr = "h" if schedule.has_stage(PLAN, "f1") else ""
    if schedule.has_stage(PLAN, "w1"):
        task, active = schedule.stage_task(PLAN, "w1")
        if active:
            warm.warm_stage(
                mb,
                task,
                warm_ptr,
                warm_quads,
                schedule.stage_tasks(PLAN, "w1"),
                "w1",
            )
    task, active = schedule.stage_task(PLAN, "c1")
    if active:
        out_proj.out_stage(mb, task, out_w, streams, "", "a_", "c1")
    # The MLP mixer reads the streams that C1 publishes.
    mlp_in = hc.Streams(streams.ptr, streams.stride, "w", streams.hidden)
    task, active = schedule.stage_task(PLAN, "m1")
    if active:
        hc.reduce_stage(mb, task, mlp_in, mlp_mixer, "m_", "m1")
    task, active = schedule.stage_task(PLAN, "m2")
    if active:
        hc.mix_stage(
            mb, task, mlp_in, mlp_mixer, "m_", None, _mxfp4_experts(PLAN), "m2"
        )
    task, active = schedule.stage_task(PLAN, "m3")
    if active:
        moe.router_stage(mb, task, experts, "m_", "m3")
    _expert_stages(mb, h_out, experts, OUT, PLAN)
    if schedule.has_stage(PLAN, "f1"):
        # The final mixer reads the output streams that M5 publishes.
        final_in = hc.Streams(h_out, _hidden(PLAN), "h", _hidden(PLAN))
        final = hc.Mixer(*final_mixer)
        task, active = schedule.stage_task(PLAN, "f1")
        if active:
            hc.reduce_stage(mb, task, final_in, final, "f_", "f1")
        task, active = schedule.stage_task(PLAN, "f2")
        if active:
            hc.mix_stage(mb, task, final_in, final, "f_", mixed_out, False, "f2")


@gluon.jit
def _ple_stages(mb, h_in, h_stride, weights, step, PLAN: gl.constexpr):
    """P1 and P2 (P2 runs one row per task, on that row's operands)."""
    task, active = schedule.stage_task(PLAN, "p1")
    if active:
        ple.projection_stage(mb, task, weights, step, "p1")
    streams = hc.Streams(h_in, h_stride, "", _hidden(PLAN))
    first, rounds = schedule.stage_rounds(PLAN, "p2")
    for i in range(rounds):
        row, task, tok = schedule.row_task(
            PLAN, first + i * schedule.grid(PLAN), _conv_tasks(PLAN)
        )
        ple.conv_stage(
            mb.row(row),
            task,
            tok,
            streams.row(row),
            weights,
            step.row(row, schedule.chain(PLAN)),
            "p2",
        )


@gluon.jit
def _delta_stages(mb, weights, state, PLAN: gl.constexpr):
    VALUE_HEADS: gl.constexpr = _value_heads(PLAN)
    b1_task, b1_active = schedule.stage_task(PLAN, "b1")
    # B3 runs one task per (request, value head), in rounds past the grid
    # (decode steps of more than 5 rows).
    b3_first, b3_rounds = schedule.stage_rounds(PLAN, "b3")
    # A CTA with a B1 and a B3 task loads the recurrent state of its first
    # B3 task with B1's weights (projection_recurrence_stage). Past two rows
    # the state's registers next to B1's would spill, so B3 then loads its
    # own state.
    fused = (b3_rounds > 0) & (schedule.rows(PLAN) <= 2)
    if b1_active:
        if fused:
            gdn.projection_recurrence_stage(
                mb,
                b1_task,
                b3_first // VALUE_HEADS,
                b3_first % VALUE_HEADS,
                weights,
                state,
                "a_",
            )
        else:
            gdn.projection_stage(mb, b1_task, weights, state, "a_", "b1")
    # The rounds unroll, as Q5's (see _attention_stages).
    for i in gl.static_range(_max_rounds(PLAN, "b3")):
        b3_task = b3_first + i * schedule.grid(PLAN)
        if (i < b3_rounds) & ((i > 0) | ~(b1_active & fused)):
            gdn.recurrence_stage(
                mb,
                b3_task // VALUE_HEADS,
                b3_task % VALUE_HEADS,
                weights,
                state,
                "b3",
            )


# The warm word counts differ between the next layers' kinds (and are 0 for the last
# one): a runtime value, not a specialization.
@gluon.jit(do_not_specialize=("warm_quads",))
def gluon_qwen4_exp_delta_layer_gfx950(
    scratch,
    step,
    layer,
    h_in,
    h_stride,
    h_out,
    attn_mixer,
    gdn_weights,
    gdn_state,
    out_w,
    mlp_mixer,
    experts,
    ple_weights,
    ple_step,
    warm_ptr,
    warm_quads,
    trace_buf,
    PLAN: gl.constexpr,
):
    """One step of a Gated DeltaNet layer (see the module docstring).

    The tuple operands hold the fields of ``hc.Mixer`` (``attn_mixer``,
    ``mlp_mixer``), ``gdn.Weights``, ``gdn.State``, ``moe.Weights``
    (``experts``), ``ple.Weights`` and ``ple.Step``. The PLE operands are
    ``None`` unless ``PLAN`` has the PLE stages. The warm tasks read the
    ``4 * warm_quads`` int32 words at ``warm_ptr`` (0: none).
    """
    table = trace.allocate(trace_buf)
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, layer), PLAN, table)
    streams = hc.Streams(h_in, h_stride, _stream_src(PLAN), _hidden(PLAN))
    schedule.head_sleep(PLAN, _stage_name(PLAN, 0), _stage_name(PLAN, 1), HEAD_SLEEP)
    if schedule.has_stage(PLAN, "p1"):
        _ple_stages(
            mb, h_in, h_stride, ple.Weights(*ple_weights), ple.Step(*ple_step), PLAN
        )
    _attention_mixer(mb, streams, hc.Mixer(*attn_mixer), PLAN)
    _delta_stages(mb, gdn.Weights(*gdn_weights), gdn.State(*gdn_state), PLAN)
    if schedule.has_stage(PLAN, "p1"):
        # B1 depends on every P1 task, so no read of the input context page
        # (which can be the output page) is still pending.
        task, active = schedule.stage_task(PLAN, "b1")
        if task == 0:
            weights = ple.Weights(*ple_weights)
            step_ops = ple.Step(*ple_step)
            for r in gl.static_range(schedule.rows(PLAN)):
                ple.write_context(
                    weights,
                    step_ops.row(r, schedule.chain(PLAN)),
                    r % schedule.chain(PLAN),
                )
    _tail_stages(
        mb,
        streams,
        h_out,
        out_w,
        hc.Mixer(*mlp_mixer),
        _expert_weights(experts, PLAN),
        None,
        None,
        warm_ptr,
        warm_quads,
        PLAN,
    )
    trace.flush(table, trace_buf)


@gluon.jit
def _prologue(mb, weights, cache, PLAN: gl.constexpr):
    """This CTA's Q2 tasks, if any."""
    CHAIN: gl.constexpr = schedule.chain(PLAN)
    # A prefix launch of more rows than Q2's tasks fit the grid runs them in
    # rounds (Q2 reads Q1's region only). The rounds unroll: one round is
    # the code of a stage of one task a CTA.
    first, rounds = schedule.stage_rounds(PLAN, "q2")
    for i in gl.static_range(_max_rounds(PLAN, "q2")):
        if i < rounds:
            row, task, tok = schedule.row_task(
                PLAN, first + i * schedule.grid(PLAN), _prologue_tasks(PLAN)
            )
            qsa.prologue_stage(
                mb.row(row), task, tok, weights, cache.row(row, CHAIN), "q2"
            )


@gluon.jit
def _attention_task(task, PAIRS: gl.constexpr, CHAIN: gl.constexpr):
    """``(row, task of the row, token of its request)`` of Q5 task ``task``
    of a plan of ``PAIRS`` (row, KV head) pairs."""
    pair = task % PAIRS
    row = pair // qsa.KV_HEADS
    split = (pair % qsa.KV_HEADS) * qsa.SPLITS + task // PAIRS
    return row, split, row % CHAIN


@gluon.jit
def _attention_stages(mb, cache, PLAN: gl.constexpr):
    """Q3 (a run of the launch's blocks per task), then Q4-Q6, one row per
    task, on the operands of that row."""
    G: gl.constexpr = schedule.grid(PLAN)
    CHAIN: gl.constexpr = schedule.chain(PLAN)
    task, active = schedule.stage_task(PLAN, "q3")
    if active:
        qsa.score_stage(mb, task, cache, "q3")
    task, active = schedule.stage_task(PLAN, "q4")
    if active:
        row, chunk, _ = schedule.row_task(PLAN, task, _select_chunks(PLAN))
        qsa.topk_stage(mb.row(row), chunk, cache.row(row, CHAIN).length(), "q4")
    # The tasks are split-major: the used splits (the low ones) of every
    # row take the first CTAs of Q5, whose Q1 tasks end early. Past 4 rows,
    # the tasks run in rounds; the later rounds hold the high splits, which
    # attend tokens only for the longest top-k selections.
    # The rounds unroll: a loop keeps the values that later stages read live
    # across Q5's registers, and they spilled.
    PAIRS: gl.constexpr = schedule.stage_tasks(PLAN, "q5") // qsa.SPLITS
    first, rounds = schedule.stage_rounds(PLAN, "q5")
    ROUNDS: gl.constexpr = _max_rounds(PLAN, "q5")
    if ROUNDS == 2:
        # Both rounds' tasks in one call: the gathers of the second issue
        # with those of the first.
        row, split, tok = _attention_task(first, PAIRS, CHAIN)
        if rounds == 2:
            row_b, split_b, _ = _attention_task(first + G, PAIRS, CHAIN)
            if (row_b == row) & (split_b // qsa.SPLITS == split // qsa.SPLITS):
                qsa.attention_stage_pair(
                    mb.row(row), split, split_b, tok, cache.row(row, CHAIN), CHAIN, "q5"
                )
            else:
                qsa.attention_stage(
                    mb.row(row), split, tok, cache.row(row, CHAIN), CHAIN, "q5"
                )
                qsa.attention_stage(
                    mb.row(row_b),
                    split_b,
                    row_b % CHAIN,
                    cache.row(row_b, CHAIN),
                    CHAIN,
                    "q5",
                )
        elif rounds == 1:
            qsa.attention_stage(
                mb.row(row), split, tok, cache.row(row, CHAIN), CHAIN, "q5"
            )
    else:
        for i in gl.static_range(ROUNDS):
            if i < rounds:
                row, split, tok = _attention_task(first + i * G, PAIRS, CHAIN)
                qsa.attention_stage(
                    mb.row(row), split, tok, cache.row(row, CHAIN), CHAIN, "q5"
                )
    task, active = schedule.stage_task(PLAN, "q6")
    if active:
        # Task t merges tasks t, t + TASKS, ... of the attended rows.
        TASKS: gl.constexpr = schedule.stage_tasks(PLAN, "q6")
        MERGES: gl.constexpr = _merge_tasks(PLAN) * (
            schedule.stage_tasks(PLAN, "q5") // qsa.ATTN_TASKS
        )
        for j in gl.static_range((MERGES + TASKS - 1) // TASKS):
            index = task + j * TASKS
            if index < MERGES:
                row, merge, _ = schedule.row_task(PLAN, index, _merge_tasks(PLAN))
                qsa.merge_stage(mb.row(row), merge, cache.row(row, CHAIN), "q6")


@gluon.jit
def gluon_qwen4_exp_qsa_layer_gfx950(
    scratch,
    step,
    layer,
    h_in,
    h_stride,
    h_out,
    attn_mixer,
    qsa_weights,
    cache,
    out_w,
    mlp_mixer,
    experts,
    final_mixer,
    mixed_out,
    trace_buf,
    PLAN: gl.constexpr,
    ADVANCE: gl.constexpr,
):
    """One step of a QSA attention layer (see the module docstring).

    The tuple operands hold the fields of ``hc.Mixer`` (``attn_mixer``,
    ``mlp_mixer``, ``final_mixer``), ``qsa.Weights``, ``qsa.Cache`` and
    ``moe.Weights`` (``experts``). ``final_mixer`` and ``mixed_out`` are
    ``None`` unless ``PLAN`` has the final mixer of the model. A prefix
    plan (:func:`qsa_plan`) ends after Q2. With ``ADVANCE``, the launch
    moves the step on (:func:`_advance_step`).
    """
    table = trace.allocate(trace_buf)
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, layer), PLAN, table)
    streams = hc.Streams(h_in, h_stride, "", _hidden(PLAN))
    weights = qsa.Weights(*qsa_weights)
    cache = qsa.Cache(*cache)
    schedule.head_sleep(PLAN, "a1", "a2", HEAD_SLEEP)
    _attention_mixer(mb, streams, hc.Mixer(*attn_mixer), PLAN)
    task, active = schedule.stage_task(PLAN, "q1")
    if active:
        qsa.projection_stage(mb, task, weights, "a_", "q1")
    _prologue(mb, weights, cache, PLAN)
    if schedule.has_stage(PLAN, "q3"):
        _attention_stages(mb, cache, PLAN)
        _tail_stages(
            mb,
            streams,
            h_out,
            out_w,
            hc.Mixer(*mlp_mixer),
            _expert_weights(experts, PLAN),
            final_mixer,
            mixed_out,
            None,
            0,
            PLAN,
        )
    trace.flush(table, trace_buf)
    if ADVANCE:
        _advance_step(step, schedule.grid(PLAN))


@gluon.jit
def _advance_step(step, G: gl.constexpr):
    """Move ``step[0]`` on once every CTA of the launch is done: each CTA
    counts itself in ``step[1]``, and the last one resets the count and
    increments the step. Every CTA read the step when it began (the barrier
    covers the CTA's warps), so the launch's tag stays the same."""
    gl.barrier()
    done = gl.atomic_add(step + 1, 1, sem="acq_rel", scope="gpu")
    if done == G - 1:
        gl.store(step + 1, 0)
        gl.store(step, gl.load(step) + 1)


def late_weights(weights: DeltaLayerWeights | QsaLayerWeights) -> torch.Tensor | None:
    """The weights of a layer's first projection (B1 or Q1) that its launch
    reads last, as int32 words: those of the tasks on A2's CTAs, which start
    after A2. The previous launch can warm them (``warm`` of
    :func:`launch_gluon_qwen4_exp_delta_layer_gfx950`). For Q1, these are its
    ``qkv_proj`` tasks there (the index projection's few tasks are left out).
    None when no such task runs on A2's CTAs.
    """
    delta = isinstance(weights, DeltaLayerWeights)
    dims = weights.dims
    plan = (
        delta_plan(dims, False, MAX_ROWS, MAX_ROWS, "mxfp4")
        if delta
        else qsa_plan(dims, False, MAX_ROWS, MAX_ROWS, "mxfp4", False)
    )
    a2, first = plan.stage("a2"), plan.stage("b1" if delta else "q1")
    ctas = {(a2.base + t) % plan.grid for t in range(a2.tasks)}
    slots = [t for t in range(first.tasks) if (first.base + t) % plan.grid in ctas]
    if delta:
        tasks = sorted(gdn.slot_work_host(t, dims) for t in slots)
        w, rows = weights.qkvzba, int(gdn.ROWS)
    else:
        tasks = [t for t in slots if t < dims.qkv_tasks]
        w, rows = weights.qkv_w, int(qsa.ROWS)
    if not tasks:
        return None
    if tasks != list(range(tasks[0], tasks[-1] + 1)):
        raise AssertionError("the late tasks' weights must be contiguous")
    return w[tasks[0] * rows : (tasks[-1] + 1) * rows].reshape(-1).view(torch.int32)


# Rows one launch serves: the GEMVs carry the rows in the MFMA rows (at
# most 16), and the per-row stages' tasks fit the grid in a few rounds. The
# MoE routing takes one wave per row (moe.routing), which bounds it at the
# CTA's waves.
MAX_ROWS = 8
# Rows a prefix launch serves (qsa_plan with ``prefix``): its stages are the
# mixer and Q1, whose GEMVs carry the rows in the 16 MFMA rows, and Q2,
# whose tasks run in rounds. None of the stages that bound MAX_ROWS runs.
PREFIX_MAX_ROWS = 16


def _rows(h: torch.Tensor, limit: int) -> int:
    rows = h.shape[0] if h.dim() == 2 else 0
    if not 1 <= rows <= limit:
        raise ValueError(f"a launch serves 1 to {limit} rows, got {rows}")
    return rows


def _check_streams(
    h: torch.Tensor,
    h_out: torch.Tensor | None,
    scratch: torch.Tensor,
    plan: Plan,
    out_rows: int,
) -> None:
    """``h`` has the plan's rows, ``h_out`` (None: a launch without
    output) ``out_rows`` rows."""
    width, hidden = plan.dims.width, plan.dims.hidden
    tensors = (("h", h, plan.rows, (width, hidden)),)
    if h_out is not None:
        tensors += (("h_out", h_out, out_rows, (width,)),)
    for name, t, n, widths in tensors:
        if (
            t.dtype != torch.bfloat16
            or t.dim() != 2
            or t.shape[0] != n
            or t.shape[1] not in widths
            or (not t.is_contiguous())
        ):
            raise ValueError(f"{name} must be contiguous BF16 [{n}, {widths}]")
    if h_out is not None and h.data_ptr() == h_out.data_ptr():
        raise ValueError("h_out must not alias h: late stages still read h")
    if scratch.dtype != torch.int64 or scratch.numel() < plan.scratch_pairs:
        raise ValueError(f"scratch needs {plan.scratch_pairs} int64 pairs")


def _check_layer(layer: int) -> None:
    """A launch tag's layer slot (``plan.launch_tag``): a launch of another
    slot never matches it."""
    if not 0 <= layer < LAYER_SLOTS:
        raise ValueError(f"layer slot {layer} is not in [0, {LAYER_SLOTS})")


def _check_rows(plan: Plan, **operands: torch.Tensor) -> None:
    """Per-row operands hold one entry (or table row) per row."""
    for name, t in operands.items():
        if t.shape[0] != plan.rows:
            raise ValueError(f"{name} needs {plan.rows} rows, got {tuple(t.shape)}")


def _check_requests(plan: Plan, **operands: torch.Tensor) -> None:
    """Per-request operands hold one entry (or table row) per request
    (``plan.chain`` rows)."""
    requests = plan.rows // plan.chain
    for name, t in operands.items():
        if t.shape[0] != requests:
            raise ValueError(f"{name} needs {requests} requests, got {tuple(t.shape)}")


def _stream_stride(h: torch.Tensor, hidden: int) -> int:
    """Elements between the input streams of width ``hidden``: 0 when ``h``
    is one row that stands for all four (``hc.Streams.stride``)."""
    return 0 if h.shape[-1] == hidden else hidden


@dataclass(frozen=True)
class PleStep:
    """The PLE block's per-step operands (``ple.Step``)."""

    token: torch.Tensor  # int [rows]: each row's token
    context: torch.Tensor  # int64 context pool [pages, 2] (oldest first)
    conv_state: torch.Tensor  # conv state pool [pages, 4 * hidden, 9]
    page_in: torch.Tensor  # int32 [requests]: each request's input page
    # int32 [rows]: decode cache pages or verify scratch rows. Verify uses
    # r * (chain + 1) + 1 + t for request r and token t, leaving the first
    # row of each request for the carried conv state. Nonpositive means skip.
    page_out: torch.Tensor
    context_out: torch.Tensor  # int64 [*, 2]: the context pool or scratch
    conv_out: torch.Tensor  # [*, 4 * hidden, 9]: the conv pool or scratch

    def kernel_args(self) -> tuple:
        """The kernel operand of ``ple.Step``."""
        return (
            self.token,
            self.page_in,
            self.page_out,
            self.context,
            self.context.stride(0),
            self.conv_state,
            self.conv_state.stride(0),
            self.context_out,
            self.context_out.stride(0),
            self.conv_out,
            self.conv_out.stride(0),
        )


def launch_gluon_qwen4_exp_delta_layer_gfx950(
    h: torch.Tensor,
    h_out: torch.Tensor,
    weights: DeltaLayerWeights,
    *,
    chain: int,
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    state_in: torch.Tensor,
    state_out: torch.Tensor,
    conv_out: torch.Tensor,
    conv_out_rows: torch.Tensor,
    replay: torch.Tensor | None,
    scratch: torch.Tensor,
    step: torch.Tensor,
    layer: int,
    trace_buf: torch.Tensor | None,
    ple_step: PleStep | None,
    warm: torch.Tensor | None,
) -> None:
    """Run one Gated DeltaNet layer for ``rows`` (1 to ``MAX_ROWS``) token
    rows: ``chain`` consecutive tokens per request (1 for decode, ``k + 1``
    for a speculative verify, whose tokens chain the conv window and the
    recurrent state from row to row).

    Args:
        h: Input streams, BF16 ``[rows, 4 * hidden]``, or ``[rows, hidden]``:
            one row per request that stands for all four streams (the first
            layer's embedding).
        h_out: Output streams, BF16 ``[rows, 4 * hidden]`` (may not alias ``h``).
        weights: The layer (``pack_delta_layer``).
        conv_state: Conv state pool ``[pages, QKV, 3]`` BF16. Pages may be
            strided. The inner planes must be dense.
        ssm_state: SSM state pool ``[pages, VALUE_HEADS, V, K]`` FP32. The same
            rule applies.
        state_in, state_out: int32 ``[requests]``: each request's input and
            output page (-1 for a padding request). The state after its last
            token goes to the output page (a verify passes -1: the launch
            writes no state).
        conv_out, conv_out_rows: Where each row's conv window after its
            token goes: ``[QKV, 3]`` at row ``conv_out_rows[row]`` (int32
            ``[rows]``, -1: none) of ``conv_out`` (``[*, QKV, 3]`` BF16, dense
            planes). In decode, these are ``conv_state`` and ``state_out``. In
            a verify, they are the verify scratch rows.
        replay: ``None``, or the layer's TokenSpeed replay payload ``[>= rows,
            QKV - KEY + 2 * VALUE_HEADS]`` (model dtype) that a verify fills
            with each row's ``[k | v | a | b]``.
        scratch: Mailbox scratch, int64, at least ``delta_plan().scratch_pairs``.
            All layers of a step share it. It needs no clearing.
        step: int32 ``[1]``, a counter that changes before every step. With
            ``layer`` (``< plan.LAYER_SLOTS``) it tags this launch's mailbox
            writes, so no write of an earlier launch can satisfy a poll.
        layer: The decoder layer index.
        trace_buf: Optional int64 ``[GRID, trace.EVENTS, NUM_WARPS]`` stage timestamps.
        ple_step: The PLE block's per-step operands, exactly when ``weights``
            has a PLE block.
        warm: None, or int32 words that the next launch reads late
            (:func:`late_weights` of its layer). Past 2 rows, the launch
            reads them into the memory-side cache (``warm.py``). The words
            stay unchanged.
    """
    if (weights.ple is None) != (ple_step is None):
        raise ValueError("ple_step must be given exactly for a layer with PLE")
    if warm is not None and (
        warm.dtype != torch.int32
        or warm.dim() != 1
        or not warm.is_contiguous()
        or warm.numel() % 4
    ):
        raise ValueError("warm must be contiguous int32 words, 4 at a time")
    _check_layer(layer)
    dims = weights.dims
    plan = delta_plan(
        dims,
        weights.ple is not None,
        _rows(h, MAX_ROWS),
        chain,
        experts_format(weights),
    )
    _check_streams(h, h_out, scratch, plan, plan.rows)
    _check_rows(plan, conv_out_rows=conv_out_rows)
    _check_requests(plan, state_in=state_in, state_out=state_out)
    if (
        tuple(conv_state.stride()[1:]) != (3, 1)
        or tuple(conv_out.stride()[1:]) != (3, 1)
        or ssm_state.stride(-1) != 1
    ):
        raise ValueError("state pages must hold dense planes")
    width = dims.qkv - dims.key_dim + 2 * dims.value_heads
    if replay is not None and (
        replay.shape[0] < plan.rows
        or replay.shape[-1] != width
        or replay.stride(-1) != 1
    ):
        raise ValueError(
            f"replay payload needs [>= {plan.rows}, {width}], got {tuple(replay.shape)}"
        )
    if ple_step is not None:
        state = int(ple.STATE)
        if tuple(ple_step.conv_state.stride()[1:]) != (state, 1) or tuple(
            ple_step.conv_out.stride()[1:]
        ) != (state, 1):
            raise ValueError("PLE conv state pages must be dense")
        if ple_step.context.stride(-1) != 1 or ple_step.context_out.stride(-1) != 1:
            raise ValueError("PLE context pages must be dense")
        _check_rows(plan, token=ple_step.token, page_out=ple_step.page_out)
        _check_requests(plan, page_in=ple_step.page_in)
    gdn_state = (
        conv_state,
        conv_state.stride(0),
        conv_out,
        conv_out_rows,
        conv_out.stride(0),
        ssm_state,
        ssm_state.stride(0),
        replay,
        0 if replay is None else replay.stride(0),
        state_in,
        state_out,
    )
    gluon_qwen4_exp_delta_layer_gfx950[(plan.grid,)](
        scratch,
        step,
        layer,
        h,
        _stream_stride(h, dims.hidden),
        h_out,
        weights.attn_mixer.kernel_args(),
        weights.gdn_args(),
        gdn_state,
        weights.out_args(),
        weights.mlp_mixer.kernel_args(),
        weights.moe.kernel_args(),
        None if ple_step is None else weights.ple.kernel_args(),
        None if ple_step is None else ple_step.kernel_args(),
        # Without warm words, the warm tasks read none (any int32 pointer).
        step if warm is None else warm,
        0 if warm is None else warm.numel() // 4,
        trace_buf,
        plan.key,
        num_warps=NUM_WARPS,
        # The device library of _extern.wave_uniform_i32 (moe.py).
        **extern_compile_options(),
    )


def launch_gluon_qwen4_exp_qsa_layer_gfx950(
    h: torch.Tensor,
    h_out: torch.Tensor,
    weights: QsaLayerWeights,
    *,
    chain: int,
    cos_sin: torch.Tensor,
    positions: torch.Tensor,
    seq_len: torch.Tensor,
    full_table: torch.Tensor,
    page_size: int,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    qsa_table: torch.Tensor,
    recent_table: torch.Tensor,
    compressed: torch.Tensor,
    raw_key: torch.Tensor,
    rope_position: torch.Tensor,
    staging: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
    draft: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
    accepted: torch.Tensor | None,
    scratch: torch.Tensor,
    step: torch.Tensor,
    layer: int,
    mixed_out: torch.Tensor | None,
    advance_step: bool,
    trace_buf: torch.Tensor | None,
) -> None:
    """Run one QSA attention layer for ``rows`` (1 to ``MAX_ROWS``, a prefix
    launch 1 to ``PREFIX_MAX_ROWS``) token rows, ``chain`` consecutive tokens
    per request (1 for decode, ``k + 1`` for a speculative verify). See the
    launcher of the delta layer.

    Args:
        h, h_out, scratch, step, layer, trace_buf: As in
            :func:`launch_gluon_qwen4_exp_delta_layer_gfx950`.
        weights: The layer (``pack_qsa_layer``).
        cos_sin: The rotary cache, FP32 ``[max_position, 64]``.
        positions: int64 ``[3, rows]`` MRoPE positions of each row's token.
        seq_len: int32 ``[requests]``: ``L + 1`` for a request's last token
            at ``L``. Token ``t`` of a request's ``chain`` rows sits at
            ``L - chain + 1 + t`` (TokenSpeed's verify layout).
        full_table, page_size: The requests' KV page tables (int32
            ``[requests, pages]``) and the page size in tokens.
        k_cache, v_cache: ``[slots, KV_HEADS, HEAD]`` BF16 or unit-scale FP8
            E4M3 (both the same dtype), token rows dense.
        qsa_table, recent_table: The requests' compressed-key (256 tokens a
            page) and recent-ring (64 tokens a page) page tables,
            ``[requests, pages]``.
        compressed: ``[pages, 64, 1, IDX_DIM]`` BF16 compressed keys.
        raw_key: ``[pages, 4, 1, IDX_DIM]`` BF16 raw index keys.
        rope_position: ``[pages, 3]`` int64 group-start positions.
        staging: None in decode (the index keys go to the recent ring). In a
            verify, the TokenSpeed ``QSAVerifyState`` rows ``(raw keys [>= rows,
            IDX_DIM] of this layer, positions [>= rows, 3] int64, logical
            positions [>= rows] int64, recent locations [>= rows] int64)``,
            which the launch writes instead of the ring (TokenSpeed commits the
            accepted ones).
        draft: None, or in an MTP draft step (``chain`` 1, one row per
            request) the requests' QSA draft scratch ``(raw keys [rows, 4, 1,
            IDX_DIM] BF16, group-start positions [rows, 3] int64, position
            tags [rows, 4] int64)``, which the launch writes instead of the
            ring. Compression reads a member from it where its tag matches.
        accepted: None, or for the prefix launch of an MTP draft's first
            step (the requests' ``chain`` verified tokens each, no staging)
            the requests' int32 accepted lengths ``[requests]``. The launch
            then runs the layer up to Q2 only (:func:`qsa_plan`): every row
            writes its K / V, and a row before its request's accepted length
            also its index key and the compressed key it completes. A row at
            or past it is a rejected token. A row before its request's first
            token (the rows of a padded request of length 1 and page 0, as a
            decode graph of a larger batch has) writes slot 0 of the KV
            cache only, no request's. The step then runs each
            request's live row (the last accepted token's) as an ordinary
            one-row decode launch, which reads the other rows' entries from
            the caches. ``h_out`` and ``mixed_out`` are then ``None``.
        mixed_out: The model's final mixer output, BF16 ``[rows, HIDDEN]``,
            when ``weights`` has the final mixer (the last layer) and the
            launch is no prefix launch. Else ``None``.
        advance_step: Whether the launch moves the step on when it ends (the
            last launch of a forward): ``step`` is then int32 ``[2]``, the
            step and a count that is 0 between launches.
    """
    final = weights.final_mixer is not None
    dims = weights.dims
    if advance_step and (
        step.dtype != torch.int32 or step.numel() < 2 or not step.is_contiguous()
    ):
        raise ValueError("advance_step needs step as int32 [step, count]")
    prefix = accepted is not None
    rows = _rows(h, PREFIX_MAX_ROWS if prefix else MAX_ROWS)
    if prefix and (h_out is not None or mixed_out is not None or advance_step):
        raise ValueError("a prefix launch has no output and moves no step")
    if (final and not prefix) != (mixed_out is not None):
        raise ValueError("mixed_out must be given exactly when the final mixer runs")
    if mixed_out is not None and (
        mixed_out.dtype != torch.bfloat16
        or tuple(mixed_out.shape) != (rows, dims.hidden)
        or not mixed_out.is_contiguous()
    ):
        raise ValueError(f"mixed_out must be contiguous BF16 [{rows}, {dims.hidden}]")
    _check_layer(layer)
    plan = qsa_plan(dims, final, rows, chain, experts_format(weights), prefix)
    if staging is not None:
        token_k, staged_positions, logical, recent = staging
        if (
            token_k.shape[0] < rows
            or token_k.stride(0) != int(qsa.IDX_DIM)
            or staged_positions.stride(0) != 3
            or logical.dtype != torch.int64
            or recent.dtype != torch.int64
        ):
            raise ValueError("staging needs dense rows of QSAVerifyState")
    if draft is not None:
        draft_k, draft_positions, draft_logical = draft
        if chain != 1 or staging is not None:
            raise ValueError("a draft step is one row per request, without staging")
        if (
            tuple(draft_k.shape) != (rows, int(qsa.COMPRESS), 1, int(qsa.IDX_DIM))
            or tuple(draft_positions.shape) != (rows, 3)
            or tuple(draft_logical.shape) != (rows, int(qsa.COMPRESS))
            or draft_positions.dtype != torch.int64
            or draft_logical.dtype != torch.int64
            or not all(
                t.is_contiguous() for t in (draft_k, draft_positions, draft_logical)
            )
        ):
            raise ValueError("draft needs the dense QSA draft scratch of the rows")
    if accepted is not None and (
        staging is not None
        or draft is not None
        or accepted.dtype != torch.int32
        or tuple(accepted.shape) != (rows // chain,)
    ):
        raise ValueError("accepted needs int32 [requests], without staging or draft")
    _check_streams(h, h_out, scratch, plan, rows)
    _check_rows(plan, positions=positions.T)
    _check_requests(
        plan,
        seq_len=seq_len,
        full_table=full_table,
        qsa_table=qsa_table,
        recent_table=recent_table,
    )
    head, idx = int(qsa.HEAD), int(qsa.IDX_DIM)
    for name, t, inner in (
        ("k_cache", k_cache, (head, 1)),
        ("v_cache", v_cache, (head, 1)),
        ("compressed", compressed, (idx, idx, 1)),
        ("raw_key", raw_key, (idx, idx, 1)),
        ("rope_position", rope_position, (1,)),
    ):
        if tuple(t.stride()[1:]) != inner:
            raise ValueError(f"{name} pages must be dense, got strides {t.stride()}")
    if k_cache.stride(0) != v_cache.stride(0):
        raise ValueError("k_cache and v_cache must share the slot stride")
    if k_cache.dtype not in KV_DTYPES or v_cache.dtype != k_cache.dtype:
        raise ValueError(
            f"k_cache and v_cache must both be one of {KV_DTYPES}, got "
            f"{k_cache.dtype} and {v_cache.dtype}"
        )
    cache = (
        cos_sin,
        positions,
        positions.stride(0),
        seq_len,
        full_table,
        full_table.stride(0),
        page_size,
        k_cache,
        v_cache,
        k_cache.stride(0),
        qsa_table,
        qsa_table.stride(0),
        recent_table,
        recent_table.stride(0),
        compressed,
        compressed.stride(0),
        raw_key,
        raw_key.stride(0),
        rope_position,
        rope_position.stride(0),
        *(staging if staging is not None else (None,) * 4),
        *(draft if draft is not None else (None,) * 3),
        accepted,
        0,  # seq_offset: Cache.row sets each row's offset
    )
    gluon_qwen4_exp_qsa_layer_gfx950[(plan.grid,)](
        scratch,
        step,
        layer,
        h,
        _stream_stride(h, dims.hidden),
        # A prefix launch writes no streams: any BF16 pointer stands for them.
        h if h_out is None else h_out,
        weights.attn_mixer.kernel_args(),
        weights.qsa_args(),
        cache,
        weights.out_args(),
        weights.mlp_mixer.kernel_args(),
        weights.moe.kernel_args(),
        weights.final_mixer.kernel_args() if final else None,
        mixed_out,
        trace_buf,
        plan.key,
        advance_step,
        num_warps=NUM_WARPS,
        # The device library of _extern.wave_uniform_i32 (moe.py).
        **extern_compile_options(),
    )


__all__ = [
    "GRID",
    "MAX_ROWS",
    "NUM_WARPS",
    "PREFIX_MAX_ROWS",
    "PleStep",
    "delta_plan",
    "experts_format",
    "gluon_qwen4_exp_delta_layer_gfx950",
    "gluon_qwen4_exp_qsa_layer_gfx950",
    "launch_gluon_qwen4_exp_delta_layer_gfx950",
    "launch_gluon_qwen4_exp_qsa_layer_gfx950",
    "qsa_plan",
]
