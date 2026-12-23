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
from tokenspeed_kernel_amd._triton import aggregate, gl, gluon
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
_COLUMNS = routed_mlp._COLUMNS


def draft_moe_plan(rows: int, *, poll_timeout_shift: int | None) -> Plan:
    """Return ``moe_ffn_plan`` without its router and top-k stages."""
    ffn = moe_ffn.moe_ffn_plan(rows, poll_timeout_shift=poll_timeout_shift)
    return replace(
        ffn,
        # The experts are inputs, so routed_up starts first and waits for nothing.
        stages=(
            replace(ffn.stage("routed_up"), reads=()),
            ffn.stage("act"),
            ffn.stage("shared_up"),
            ffn.stage("shared_reduce"),
            ffn.stage("shared_down"),
            ffn.stage("down"),
            ffn.stage("fold"),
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
def _route_table(ids, R: gl.constexpr):
    layout: gl.constexpr = gl.BlockedLayout([1, 1], [8, 8], [gl.num_warps(), 1], [1, 0])
    row = gl.arange(0, _BM, gl.SliceLayout(1, layout))
    pick = gl.arange(0, _TOP, gl.SliceLayout(0, layout))
    at = row[:, None] * _TOP + pick[None, :]
    local = gl.load(ids + at, row[:, None] < R, other=-1)
    flat = gl.reshape(local, [_BM * _TOP])
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    counts = gl.histogram(flat, _E, mask=flat >= 0, layout=lanes)
    # Top-k ids are distinct within each row. Even a fully shared expert
    # fits in one M tile, so the scan counts nonempty experts.
    live = (counts > 0).to(gl.int32)
    return local, counts, gl.cumsum(live, 0), gl.sum(live, 0)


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
    out = routed_up._Outputs(*outputs[:9])
    down = routed_mlp._Down(inputs[5], inputs[6], outputs[9], outputs[10])
    stamps = trace.allocate(ticks)
    mb = mailbox.Mailbox(scratch, mailbox.count_tag(step), PLAN, stamps, None, stuck)
    R: gl.constexpr = schedule.rows(PLAN)
    tiles_n: gl.constexpr = 2 * _I // _BN
    gl.static_assert(_H % _BK == 0 and _BN == 2 * 32 and _I % 32 == 0)
    gl.static_assert(R <= _BM and schedule.grid(PLAN) % tiles_n == 0)
    task, _ = schedule.stage_task(PLAN, "routed_up")
    mb.stamp("routed_up", trace.START)
    local, counts, end, total = _route_table(ops.ids, R)
    rings = routed_mlp._rings()
    gl.static_assert(_I == 2 * 128 and _H == moe_mlp._SPLITS * 6 * 128)
    gl.static_assert(_I == _BK and (_H // _BK) % 2 == 0)
    start, stop = routed_mlp._chunk(task, total * _COLUMNS, schedule.grid(PLAN))
    first_expert = routed_mlp._expert(end, start // _COLUMNS)
    if task >= total * tiles_n:
        routed_mlp._issue_down(rings, down, 0, first_expert, start % _COLUMNS)
        gl.amd.cdna4.async_copy.commit_group()
    # The grid is a multiple of tiles_n. Later rounds retain the column.
    block = task % tiles_n
    tile = task
    mb.stamp("routed_up", trace.READY)
    while tile < total * tiles_n:
        expert = routed_mlp._expert(end, tile // tiles_n)
        w_at, s_at = routed_mlp._issue_up(rings, ops, expert, block)
        route = routed_up._routes(local, expert).to(gl.int64)
        gamma = gl.load(ops.gamma + route, route >= 0, other=0.0)
        x_at, x_mask = routed_mlp._row_addresses(
            ops.hidden, (route // _TOP) * _H, route >= 0
        )
        count = gl.sum((route >= 0).to(gl.int32), 0)
        acc = routed_mlp._dot(
            rings,
            w_at,
            s_at,
            x_at,
            x_mask,
            count,
            tile + schedule.grid(PLAN) >= total * tiles_n,
            down,
            first_expert,
            start % _COLUMNS,
        )
        if block == 0:
            slot = gl.arange(0, _BM, route.type.layout)
            gl.store(
                out.routes + expert.to(gl.int64) * (R * _TOP) + slot, route, route >= 0
            )
        routed_mlp._epilogue(out, route, gamma, acc, block)
        mb.raise_flag("mid_ready", tile)
        tile += schedule.grid(PLAN)
    mb.stamp("routed_up", trace.COMPUTED)
    if task == 0:
        gl.store(out.counts + gl.arange(0, _E, counts.type.layout), counts)
    mb.stamp("routed_up", trace.END)
    chunk, active = schedule.stage_task(PLAN, "act")
    if active:
        mb.stamp("act", trace.START)
        routed_up._activation_output(chunk, ops, out)
        mb.stamp("act", trace.END)
    shared = moe_mlp._Shared(*weights, *outputs[11:], splits)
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
    routed_mlp._down_chunk(
        mb, rings, down, out.mid, local, end, start, stop, first_expert, R
    )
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
    r, h, i, e = plan.rows, dims.HIDDEN, dims.ROUTED_INTER, dims.EXPERTS
    if plan != draft_moe_plan(r, poll_timeout_shift=plan.poll_timeout_shift):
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
    gluon_glm_loop_draft_moe_gfx950[(plan.grid,)](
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
        num_warps=NUM_WARPS,
        num_stages=2,
        enable_fp_fusion=False,
        **extern_compile_options(),
    )
    return buffers.outputs["partial"]
