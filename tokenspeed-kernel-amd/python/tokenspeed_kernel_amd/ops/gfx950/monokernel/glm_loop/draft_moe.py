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


"""The MTP draft's routed and shared expert FFN, for given top-k ids.

The draft runs the regular router, whose sum order the router stage of
``moe_ffn`` does not keep. The other stages, their buffers and their arithmetic
are those of ``moe_ffn``.
"""

from __future__ import annotations

from dataclasses import replace

import torch
from tokenspeed_kernel_amd._extern import extern_compile_options, wait_vmem
from tokenspeed_kernel_amd._triton import aggregate, compile_ahead, gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm_loop import (
    dims,
    moe_ffn,
    moe_mlp,
    routed_mlp,
    routed_up,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm_loop.dims import (
    _BK,
    _BM,
    _BN,
    _E,
    _H,
    _I,
    _TOP,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Plan

_ROUTED_KEYS = ("hidden", "ids", "gamma", "w13", "w13_scale", "w2", "w2_scale")
_SHARED_KEYS = ("shared_w13", "shared_w13_scale", "shared_w2", "shared_w2_scale")
INPUT_KEYS = _ROUTED_KEYS + _SHARED_KEYS
NUM_WARPS = moe_ffn.NUM_WARPS


def draft_moe_plan(
    rows: int, *, poll_timeout_shift: int | None, test_outputs: bool
) -> Plan:
    """Return ``moe_ffn_plan`` without its router and top-k stages."""
    ffn = moe_ffn.moe_ffn_plan(
        rows, poll_timeout_shift=poll_timeout_shift, test_outputs=test_outputs
    )
    return replace(
        ffn,
        # The experts are inputs, so routed_up waits for nothing.
        stages=tuple(
            replace(stage, reads=()) if stage.name == "routed_up" else stage
            for stage in ffn.stages
            if stage.name not in ("router", "topk")
        ),
        regions=tuple(r for r in ffn.regions if r[0] not in ("logits", "choice")),
    )


@aggregate
class _Inputs:
    hidden: gl.tensor
    ids: gl.tensor
    gamma: gl.tensor
    w13: gl.tensor
    w13_scale: gl.tensor


@gluon.jit
def _route_table(ops, R: gl.constexpr):
    lanes: gl.constexpr = mailbox.lane_layout(gl.num_warps())
    # The pairs have the layout that the top-k stage of moe_ffn publishes.
    lane = gl.arange(0, _BM * 2 * _TOP, lanes)
    pick = lane // 2
    ids = gl.load(ops.ids + pick, pick < R * _TOP, other=-1)
    gamma = gl.load(ops.gamma + pick, pick < R * _TOP, other=0.0)
    bits = gl.where(lane % 2 == 0, ids, gamma.to(gl.int32, bitcast=True))
    return moe_ffn._count_routes(bits, R)


def _launch_metadata(grid, kernel, args):
    return {"name": f"{kernel.name} (rows={args['PLAN'].plan.rows})"}


@gluon.jit(launch_metadata=_launch_metadata)
def gluon_glm_loop_draft_moe_gfx950(
    scratch,
    steps,
    inputs,
    offsets: gl.constexpr,
    ticks,
    stuck,
    weights,
    storage,
    splits,
    PLAN: gl.constexpr,
):
    counter = steps + gl.program_id(0)
    step = gl.load(counter, cache_modifier=".cv").to(gl.uint32)
    # All four waves must read this step before lane zero advances it.
    wait_vmem()
    gl.barrier()
    gl.store(counter, mailbox.next_count(step).to(gl.int32), cache_modifier=".wt")
    outputs = moe_mlp._output_views(storage, offsets)
    ops = _Inputs(*inputs[:5])
    out = routed_up._Outputs(*outputs[:6])
    down = routed_mlp._Down(inputs[5], inputs[6], outputs[6], outputs[7])
    stamps = trace.allocate(ticks)
    mb = mailbox.Mailbox(scratch, mailbox.count_tag(step), PLAN, stamps, None, stuck)
    R: gl.constexpr = schedule.rows(PLAN)
    tiles_n: gl.constexpr = 2 * _I // _BN
    gl.static_assert(_H % _BK == 0 and _BN == 2 * 32 and _I % 32 == 0)
    gl.static_assert(R <= _BM and schedule.grid(PLAN) % tiles_n == 0)
    rings = routed_mlp._rings()
    shared = moe_mlp._Shared(*weights, *outputs[8:], splits)
    part, projecting = schedule.stage_task(PLAN, "shared_up")
    if projecting:
        moe_mlp._shared_up(mb, part, shared, ops.hidden, rings[2], R)
    column, reducing = schedule.stage_task(PLAN, "shared_reduce")
    if reducing:
        moe_mlp._shared_reduce(mb, column, shared, R)
    # The plan places shared_down and fold on exactly the same CTAs.
    n, folding = schedule.stage_task(PLAN, "shared_down")
    sd = gl.zeros((_BM, _BN), gl.bfloat16, moe_mlp._OUT)
    if folding:
        sd = moe_mlp._shared_down(mb, n, shared, rings[2], R)
    task, _ = schedule.stage_task(PLAN, "routed_up")
    mb.stamp("routed_up", trace.START)
    local, counts, end, total, choices = _route_table(ops, R)
    gl.static_assert(_I == 2 * 128 and _H == moe_mlp._SPLITS * 6 * 128)
    gl.static_assert(_I == _BK and (_H // _BK) % 2 == 0)
    grid: gl.constexpr = schedule.grid(PLAN)
    # Up to eight rows no CTA has a second up tile, so a CTA keeps one expert.
    single_pass: gl.constexpr = R * _TOP * tiles_n <= grid
    u, rank, start, stop = routed_mlp._chunk(task, total, grid, single_pass)
    down_expert = routed_mlp._expert(end, u)
    if task >= total * tiles_n:
        routed_mlp._issue_down(rings, down, 0, down_expert, start)
        gl.amd.cdna4.async_copy.commit_group()
    mb.stamp("routed_up", trace.READY)
    if single_pass:
        if rank < tiles_n:
            tile = u * tiles_n + rank
            down_route = routed_mlp._up_tile(
                mb,
                rings,
                ops,
                out,
                local,
                choices,
                down_expert,
                tile,
                True,
                down,
                down_expert,
                start,
                R,
            )
        else:
            down_route = routed_up._routes(local, down_expert).to(gl.int64)
    else:
        tile = task
        while tile < total * tiles_n:
            expert = routed_mlp._expert(end, tile // tiles_n)
            last = tile + grid >= total * tiles_n
            routed_mlp._up_tile(
                mb,
                rings,
                ops,
                out,
                local,
                choices,
                expert,
                tile,
                last,
                down,
                down_expert,
                start,
                R,
            )
            tile += grid
    mb.stamp("routed_up", trace.COMPUTED)
    SAVE: gl.constexpr = schedule.has_stage(PLAN, "act")
    if SAVE:
        if task == 0:
            gl.store(out.counts + gl.arange(0, _E, counts.type.layout), counts)
    mb.stamp("routed_up", trace.END)
    if SAVE:
        chunk, active = schedule.stage_task(PLAN, "act")
        if active:
            mb.stamp("act", trace.START)
            routed_up._activation_output(chunk, ops, out)
            mb.stamp("act", trace.END)
    if not single_pass:
        down_route = routed_up._routes(local, down_expert).to(gl.int64)
    routed_mlp._down_chunk(mb, rings, down, down_route, u, start, stop, down_expert, R)
    if folding:
        moe_mlp._fold(mb, down, n, total, sd, shared.partial, R)
    trace.flush(stamps, ticks)


def launch_gluon_glm_loop_draft_moe_gfx950(
    plan: Plan,
    buffers: moe_ffn.MoeFfnBuffers,
    inputs: dict,
    *,
    ticks: torch.Tensor | None,
    stuck: torch.Tensor | None,
) -> torch.Tensor:
    """Launch one rank and return its BF16 partial ``[rows, 6144]`` in ``buffers``.

    Args:
        plan: draft_moe_plan for this row count.
        buffers: Single-stream buffers allocated for this plan.
        inputs: The inputs of ``moe_ffn``'s launch, with the regular router's
            int32 top-k ids, distinct in each row, and FP32 gamma in place of
            the router weights.
        ticks: Optional int64 trace [grid, trace.EVENTS, NUM_WARPS].
        stuck: Optional framework stuck-poll record buffer.
    """
    args, options = _draft_moe_call(plan, buffers, inputs, ticks, stuck)
    gluon_glm_loop_draft_moe_gfx950[(plan.grid,)](*args, **options)
    return buffers.outputs["partial"]


def compile_gluon_glm_loop_draft_moe_gfx950(
    plan: Plan, buffers: moe_ffn.MoeFfnBuffers, inputs: dict
) -> None:
    """Compile and load the binary of the launch with these arguments."""
    args, options = _draft_moe_call(plan, buffers, inputs, None, None)
    compile_ahead(gluon_glm_loop_draft_moe_gfx950, *args, **options)


def _draft_moe_call(plan, buffers, inputs, ticks, stuck):
    """Check a launch. Return its arguments and compile options."""
    r, h, i, e = plan.rows, dims.HIDDEN, dims.ROUTED_INTER, dims.EXPERTS
    if plan != draft_moe_plan(
        r,
        poll_timeout_shift=plan.poll_timeout_shift,
        test_outputs=plan.has_stage("act"),
    ):
        raise ValueError("expected a complete draft_moe_plan")
    if inputs.keys() != set(INPUT_KEYS):
        raise ValueError(f"expected input keys {INPUT_KEYS}")
    f8, u8 = torch.float8_e4m3fn, torch.uint8
    specs = dict(
        hidden=(inputs["hidden"], (r, h), torch.bfloat16),
        ids=(inputs["ids"], (r, dims.TOP_K), torch.int32),
        gamma=(inputs["gamma"], (r, dims.TOP_K), torch.float32),
        w13=(inputs["w13"], (e, 2 * i, h), f8),
        w13_scale=(inputs["w13_scale"], (e, 2 * i, h // 32), u8),
        w2=(inputs["w2"], (e, h, i), f8),
        w2_scale=(inputs["w2_scale"], (e, h, i // 32), u8),
        shared_w13=(inputs["shared_w13"], (2 * i, h), f8),
        shared_w13_scale=(inputs["shared_w13_scale"], (2 * i, h // 32), u8),
        shared_w2=(inputs["shared_w2"], (h, i), f8),
        shared_w2_scale=(inputs["shared_w2_scale"], (h, i // 32), u8),
        scratch=(buffers.scratch, (plan.scratch_pairs,), torch.int64),
        steps=(buffers.steps, (plan.grid,), torch.int32),
        storage=(buffers.storage, (sum(moe_mlp._output_sizes(r)),), u8),
        splits=(buffers.splits, (int(moe_mlp._SPLITS), r, 2 * i), torch.float32),
    )
    if ticks is not None:
        shape = (plan.grid, int(trace.EVENTS), NUM_WARPS)
        specs["ticks"] = (ticks, shape, torch.int64)
    if stuck is not None:
        shape = (plan.grid * NUM_WARPS + 1, mailbox.STUCK_WORDS)
        specs["stuck"] = (stuck, shape, torch.int64)
    device = buffers.storage.device
    for name, (value, shape, dtype) in specs.items():
        # The host reads the stuck records while the launch runs.
        placed = name == "stuck" or value.device == device
        if (
            value.shape != shape
            or value.dtype != dtype
            or not placed
            or not value.is_contiguous()
        ):
            raise ValueError(f"expected contiguous {name} {shape} {dtype} on {device}")
    args = (
        buffers.scratch,
        buffers.steps,
        tuple(inputs[k] for k in _ROUTED_KEYS),
        moe_mlp._output_offsets(r),
        ticks,
        stuck,
        tuple(inputs[k] for k in _SHARED_KEYS),
        buffers.storage,
        buffers.splits,
        plan.key,
    )
    options = dict(
        num_warps=NUM_WARPS,
        num_stages=2,
        enable_fp_fusion=False,
        **extern_compile_options(),
    )
    return args, options
