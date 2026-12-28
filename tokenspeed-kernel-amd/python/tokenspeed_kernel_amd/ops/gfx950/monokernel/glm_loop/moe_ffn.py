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


"""Single-rank router, top-k and routed and shared expert FFN."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from tokenspeed_kernel_amd._extern import extern_compile_options, wait_vmem
from tokenspeed_kernel_amd._triton import aggregate, gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm_loop import (
    dims,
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
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import (
    DEFAULT_POLL_TIMEOUT_SHIFT,
    Plan,
    Stage,
)

_ROUTED_KEYS = (
    "hidden",
    "router_weight",
    "router_bias",
    "w13",
    "w13_scale",
    "w2",
    "w2_scale",
)
_SHARED_KEYS = ("shared_w13", "shared_w13_scale", "shared_w2", "shared_w2_scale")
INPUT_KEYS = _ROUTED_KEYS + _SHARED_KEYS
OUTPUT_KEYS = ("logits", "ids", "gamma") + moe_mlp.OUTPUT_KEYS
NUM_WARPS = 4
ROUTER_FP32_DEPTH: int = 24 + 6 + 2
_SPLITS = moe_mlp._SPLITS
_OUT = moe_mlp._OUT
_COLUMNS = routed_mlp._COLUMNS


def moe_ffn_plan(
    rows: int, *, poll_timeout_shift: int | None, test_outputs: bool
) -> Plan:
    """Return the FFN plan for 1..16 rows. None uses the production timeout.

    With test_outputs the plan has the stage act, and the launch also writes the
    outputs that only tests read. Without it, only partial is valid.
    """
    if not 1 <= rows <= 16:
        raise ValueError(f"expected 1..16 rows, got {rows}")
    grid = 512
    chunks = rows * dims.HIDDEN // int(_BK)
    columns = int(_COLUMNS)
    picks = rows * dims.TOP_K
    tiles = int(moe_mlp._TILES)
    splits = tiles * int(_SPLITS)
    # High CTA ids have the fewest routed tiles, so they take the other stages.
    # The shared stages have CTAs of their own and run while topk waits for logits.
    shared_down_base = grid - columns
    shared_reduce_base = shared_down_base - tiles
    return Plan(
        grid=grid,
        stages=(
            Stage("router", dims.EXPERTS, 0, writes=("logits",)),
            Stage(
                "shared_up", splits, shared_reduce_base - splits, writes=("su_part",)
            ),
            Stage(
                "topk",
                (rows + NUM_WARPS - 1) // NUM_WARPS,
                dims.EXPERTS,
                reads=("logits",),
                writes=("choice",),
            ),
            Stage(
                "shared_reduce",
                tiles,
                shared_reduce_base,
                reads=("su_part",),
                writes=("su_ready",),
            ),
            Stage("shared_down", columns, shared_down_base, reads=("su_ready",)),
            Stage("routed_up", grid, 0, reads=("choice",), writes=("mid_pairs",)),
            *((Stage("act", chunks, grid - chunks),) if test_outputs else ()),
            Stage("down", grid, 0, reads=("mid_pairs",), writes=("down_ready",)),
            Stage("fold", columns, shared_down_base, reads=("down_ready",)),
        ),
        # The down flags describe whole expert tiles across all tokens. They use
        # row zero's copy, sized for the case where every pick is another expert.
        # mid_pairs holds BF16 pairs: by expert ordinal, and by its compact rows.
        regions=(
            ("logits", dims.EXPERTS),
            ("choice", 2 * dims.TOP_K),
            ("mid_pairs", picks * (dims.ROUTED_INTER // 2)),
            ("down_ready", columns * picks),
            ("su_part", splits),
            ("su_ready", tiles),
        ),
        rows=rows,
        chain=1,
        poll_timeout_shift=(
            DEFAULT_POLL_TIMEOUT_SHIFT
            if poll_timeout_shift is None
            else poll_timeout_shift
        ),
    )


@dataclass(frozen=True)
class MoeFfnBuffers:
    """One stream's outputs, tagged scratch, CTA steps and split-K workspace."""

    outputs: dict[str, torch.Tensor]
    scratch: torch.Tensor
    steps: torch.Tensor
    storage: torch.Tensor
    splits: torch.Tensor

    @classmethod
    def allocate(cls, plan: Plan, device: torch.device) -> MoeFfnBuffers:
        """Allocate reusable FFN buffers for plan on device."""
        r = plan.rows
        outputs = dict(
            logits=torch.empty((r, dims.EXPERTS), device=device, dtype=torch.float32),
            ids=torch.empty((r, dims.TOP_K), device=device, dtype=torch.int32),
            gamma=torch.empty((r, dims.TOP_K), device=device, dtype=torch.float32),
        )
        # A single pointer for the other outputs keeps the kernel arguments from
        # spilling scalar registers while the routed up loop is active.
        sizes = moe_mlp._output_sizes(r)
        storage = torch.empty(sum(sizes), device=device, dtype=torch.uint8)
        for name, buf, (shape, dtype) in zip(
            moe_mlp.OUTPUT_KEYS,
            storage.split(sizes),
            moe_mlp._output_specs(r),
            strict=True,
        ):
            outputs[name] = buf.view(dtype)[: math.prod(shape)].view(shape)
        return cls(
            outputs,
            torch.zeros(plan.scratch_pairs, device=device, dtype=torch.int64),
            torch.zeros(plan.grid, device=device, dtype=torch.int32),
            storage,
            torch.empty(
                (int(_SPLITS), r, 2 * dims.SHARED_INTER),
                device=device,
                dtype=torch.float32,
            ),
        )


@aggregate
class _Inputs:
    hidden: gl.tensor
    router_weight: gl.tensor
    router_bias: gl.tensor
    w13: gl.tensor
    w13_scale: gl.tensor


@gluon.jit
def _unpack(values):
    # One vector load gives each lane eight consecutive K values.
    rows: gl.constexpr = values.shape[0]
    even, odd = gl.split(gl.reshape(values, [rows, 256, 2, 2, 2]))
    a, c = gl.split(even)
    b, d = gl.split(odd)
    a0, a4 = gl.split(a)
    a1, a5 = gl.split(b)
    a2, a6 = gl.split(c)
    a3, a7 = gl.split(d)
    return a0, a1, a2, a3, a4, a5, a6, a7


@gluon.jit
def _start(scratch, counter, PLAN: gl.constexpr, stamps, stuck):
    step = gl.load(counter, cache_modifier=".cv").to(gl.uint32)
    # All four waves must read this step before lane zero advances it.
    wait_vmem()
    gl.barrier()
    return step, mailbox.Mailbox(
        scratch, mailbox.count_tag(step), PLAN, stamps, None, stuck
    )


@gluon.jit
def _router(expert, ops, scratch, counter, PLAN: gl.constexpr, stamps, stuck):
    trace.stamp(stamps, schedule.stage_event(PLAN, "router", trace.START))
    R: gl.constexpr = schedule.rows(PLAN)
    gl.static_assert(_H == 256 * 24 and _E * _H * 2 < 2**31)
    RP: gl.constexpr = triton.next_power_of_2(R)
    layout: gl.constexpr = gl.BlockedLayout([1, 8], [1, 64], [1, 4], [1, 0])
    row = gl.arange(0, RP, gl.SliceLayout(1, layout))
    col = gl.arange(0, 2048, gl.SliceLayout(0, layout))
    # Three vector loads per lane cover a contiguous 24-element slice.
    k = col // 8 * 24 + col % 8
    weights = ()
    inputs = ()
    for j in gl.static_range(3):
        at = k[None, :] + j * 8
        weights += (gl.amd.cdna4.buffer_load(ops.router_weight, expert * _H + at),)
        inputs += (
            gl.amd.cdna4.buffer_load(
                ops.hidden, row[:, None] * _H + at, mask=(row < R)[:, None], other=0.0
            ),
        )
    gl.amd.hint.sched_barrier()
    step, mb = _start(scratch, counter, PLAN, stamps, stuck)
    # Keep the compiler from delaying the counter read until after the FMAs.
    gl.amd.hint.sched_barrier()
    mb.stamp("router", trace.READY)
    for j in gl.static_range(3):
        w = _unpack(weights[j])
        x = _unpack(inputs[j])
        if j == 0:
            acc = gl.zeros((RP, 256), gl.float32, x[0].type.layout)
        for i in gl.static_range(8):
            acc = gl.fma(x[i].to(gl.float32), w[i].to(gl.float32), acc)
    logits = gl.sum(acc, 1)
    mb.stamp("router", trace.COMPUTED)
    rows = gl.arange(0, RP, logits.type.layout)
    mb.put("logits", mb.row_offset(rows) + expert, logits, rows < R)
    mb.stamp("router", trace.END)
    return step, mb


@gluon.constexpr_function
def _first_match(outputs, inputs):
    # Register j holds expert 64*j + lane. An empty mask gives UINT_MAX
    # from s_ff1 and stays UINT_MAX when we OR in the register bits.
    (winner,), (mask,), (first,), (candidate,) = outputs
    keys, (best,) = inputs
    code = []
    for j, key in enumerate(keys):
        code.append(f"v_cmp_eq_u32_e64 {mask}, {key}, {best}")
        if j == 0:
            code.append(f"s_ff1_i32_b64 {first}, {mask}")
        else:
            code.extend(
                [
                    f"s_ff1_i32_b64 {candidate}, {mask}",
                    f"s_or_b32 {candidate}, {candidate}, {64 * j}",
                    f"s_min_u32 {first}, {first}, {candidate}",
                ]
            )
    code.append(f"v_mov_b32 {winner}, {first}")
    return "\n".join(code)


@gluon.jit
def _select(logits, bias, R: gl.constexpr):
    layout: gl.constexpr = logits.type.layout
    expert = gl.arange(0, _E, gl.SliceLayout(0, layout))[None, :]
    score = gl.fdiv(1.0, 1.0 + gl.exp(-logits))
    hi = (score + bias).to(gl.uint32, bitcast=True)
    hi ^= gl.where((hi & 0x80000000) != 0, 0xFFFFFFFF, 0x80000000).to(gl.uint32)
    slot = gl.arange(0, _TOP, gl.SliceLayout(0, layout))[None, :]
    ids = gl.zeros((logits.shape[0], _TOP), gl.int32, layout)
    for k in gl.static_range(_TOP):
        best = gl.max(hi, 1)
        # Gluon has no first-set-bit operation. Use lane masks to avoid
        # a second wave reduction for the lowest id at the maximum.
        winner, _, _, _ = gl.inline_asm(
            _first_match,
            ("=&v", "=&s", "=&s", "=&s", "v", "v,~{scc}"),
            (hi, best),
            (best.type.with_element_ty(gl.int32), gl.int64, gl.int32, gl.int32),
            is_pure=True,
        )
        ids = gl.where(slot == k, winner[:, None], ids)
        hi = gl.where(expert == winner[:, None], 0, hi)
    weights = gl.gather(score, ids, 1)
    denominator = gl.sum(weights, 1)
    denom = gl.where(denominator != 0.0, denominator, 1.0)[:, None]
    if R == 1:
        # The single-token Triton specialization divides before scaling.
        return ids, (weights / denom) * 2.5
    else:
        return ids, weights * (2.5 / denom)


@gluon.jit
def _topk(mb, task, bias, results, R: gl.constexpr):
    mb.stamp("topk", trace.START)
    waves: gl.constexpr = gl.num_warps()
    layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 64], [waves, 1], [1, 0])
    row = task * waves + gl.arange(0, waves, gl.SliceLayout(1, layout))
    expert = gl.arange(0, _E, gl.SliceLayout(0, layout))
    lanes = gl.arange(0, 64 * waves, mailbox.lane_layout(waves))
    active = (task * waves + lanes // 64 < R).to(gl.int32)
    # Let the poll's wait cover the independent bias loads.
    choice_bias = gl.load(bias + expert)
    gl.amd.hint.sched_barrier()
    bits = mb.poll_waves(
        "logits", mb.row_offset(row)[:, None] + expert[None, :], active
    )
    mb.stamp("topk", trace.READY)
    logits = bits.to(gl.float32, bitcast=True)
    ids, gamma = _select(logits, choice_bias[None, :], R)
    gl.amd.hint.sched_barrier()
    mb.stamp("topk", trace.COMPUTED)
    slot = gl.arange(0, _TOP, gl.SliceLayout(0, layout))
    live = (row < R)[:, None]
    pair = mb.row_offset(row)[:, None] + 2 * slot[None, :]
    mb.put("choice", pair, ids, live)
    mb.put("choice", pair + 1, gamma, live)
    at = row[:, None] * _TOP + slot[None, :]
    if schedule.has_stage(mb.plan, "act"):
        gl.store(results[0] + row[:, None] * _E + expert[None, :], logits, live)
        gl.store(results[1] + at, ids, live)
        gl.store(results[2] + at, gamma, live)
    mb.stamp("topk", trace.END)


@gluon.jit
def _count_routes(bits, R: gl.constexpr):
    """Keep the interleaved id and gamma pairs in LDS and count each expert."""
    lanes: gl.constexpr = bits.type.layout
    choices = gl.allocate_shared_memory(
        gl.int32, [_BM * 2 * _TOP], gl.SwizzledSharedLayout(1, 1, 1, [0]), bits
    )
    gl.barrier()
    pick = gl.arange(0, _BM * _TOP, lanes)
    flat = gl.where(pick < R * _TOP, choices.gather(2 * pick, 0), -1)
    local = gl.reshape(flat, [_BM, _TOP])
    counts = gl.histogram(flat, _E, mask=flat >= 0, layout=lanes)
    live = (counts > 0).to(gl.int32)
    return local, counts, gl.cumsum(live, 0), gl.sum(live, 0), choices


@gluon.jit
def _route_table(mb, R: gl.constexpr):
    lanes: gl.constexpr = mailbox.lane_layout(gl.num_warps())
    # A wave reads four rows of interleaved id and gamma pairs.
    lane = gl.arange(0, _BM * 2 * _TOP, lanes)
    token = lane // (2 * _TOP)
    spin = (lane // 64 < (R + 3) // 4).to(gl.int32)
    bits = mb.poll_waves("choice", mb.row_offset(token) + lane % (2 * _TOP), spin)
    # START records choice readiness. READY still marks the first tile.
    mb.stamp("routed_up", trace.START)
    return _count_routes(bits, R)


def _launch_metadata(grid, kernel, args):
    return {"name": f"{kernel.name} (rows={args['PLAN'].plan.rows})"}


@gluon.jit(launch_metadata=_launch_metadata)
def gluon_glm_loop_moe_ffn_gfx950(
    scratch,
    steps,
    inputs,
    offsets: gl.constexpr,
    ticks,
    stuck,
    weights,
    results,
    storage,
    splits,
    PLAN: gl.constexpr,
):
    outputs = moe_mlp._output_views(storage, offsets)
    ops = _Inputs(*inputs[:5])
    out = routed_up._Outputs(*outputs[:6])
    down = routed_mlp._Down(inputs[5], inputs[6], outputs[6], outputs[7])
    stamps = trace.allocate(ticks)
    R: gl.constexpr = schedule.rows(PLAN)
    tiles_n: gl.constexpr = 2 * _I // _BN
    gl.static_assert(_H % _BK == 0 and _BN == 2 * 32 and _I % 32 == 0)
    gl.static_assert(R <= _BM and schedule.grid(PLAN) % tiles_n == 0)
    expert, routing = schedule.stage_task(PLAN, "router")
    counter = steps + gl.program_id(0)
    if routing:
        step, mb = _router(expert, ops, scratch, counter, PLAN, stamps, stuck)
    else:
        step, mb = _start(scratch, counter, PLAN, stamps, stuck)
    # The write-through store drains VMEM. Publish logits before it.
    gl.store(counter, mailbox.next_count(step).to(gl.int32), cache_modifier=".wt")
    rings = routed_mlp._rings()
    shared = moe_mlp._Shared(*weights, *outputs[8:], splits)
    part, projecting = schedule.stage_task(PLAN, "shared_up")
    if projecting:
        moe_mlp._shared_up(mb, part, shared, ops.hidden, rings[2], R)
    group, selecting = schedule.stage_task(PLAN, "topk")
    if selecting:
        _topk(mb, group, ops.router_bias, results, R)
    column, reducing = schedule.stage_task(PLAN, "shared_reduce")
    if reducing:
        moe_mlp._shared_reduce(mb, column, shared, R)
    # The plan places shared_down and fold on exactly the same CTAs.
    n, folding = schedule.stage_task(PLAN, "shared_down")
    sd = gl.zeros((_BM, _BN), gl.bfloat16, _OUT)
    if folding:
        sd = moe_mlp._shared_down(mb, n, shared, rings[2], R)
    task, _ = schedule.stage_task(PLAN, "routed_up")
    local, counts, end, total, choices = _route_table(mb, R)
    gl.static_assert(_I == 2 * 128 and _H == _SPLITS * 6 * 128)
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


def launch_gluon_glm_loop_moe_ffn_gfx950(
    plan: Plan,
    buffers: MoeFfnBuffers,
    inputs: dict,
    *,
    routed_scaling_factor: float,
    renormalize: bool,
    ticks: torch.Tensor | None,
    stuck: torch.Tensor | None,
) -> dict:
    """Launch one rank and return its outputs in regular layouts: all OUTPUT_KEYS
    when the plan has test outputs, else only partial.

    Args:
        plan: moe_ffn_plan for this row count.
        buffers: Single-stream outputs allocated for this plan.
        inputs: Contiguous hidden BF16, BF16 router_weight [256, 6144], FP32
            router_bias [256], interleaved E4M3 w13 and its group-32 UE8M0 w13_scale,
            E4M3 down weights w2 and their group-32 UE8M0 w2_scale.
            w13 and w13_scale are in ops.moe.gluon.tile_w13 order.
            Shared weights use stacked gate then up rows and canonical
            UE8M0 scales for both projections.
        routed_scaling_factor: Model routing multiplier (2.5).
        renormalize: Must be True for this model.
        ticks: Optional int64 trace [grid, trace.EVENTS, NUM_WARPS].
        stuck: Optional framework stuck-poll record buffer.
    """
    if routed_scaling_factor != 2.5 or renormalize is not True:
        raise ValueError("expected routed_scaling_factor=2.5 and renormalize=True")
    r, h, i, e = plan.rows, dims.HIDDEN, dims.ROUTED_INTER, dims.EXPERTS
    specs = (
        ((r, h), torch.bfloat16),
        ((e, h), torch.bfloat16),
        ((e,), torch.float32),
        ((e, 2 * i, h), torch.float8_e4m3fn),
        ((e, 2 * i, h // 32), torch.uint8),
        ((e, h, i), torch.float8_e4m3fn),
        ((e, h, i // 32), torch.uint8),
        ((2 * i, h), torch.float8_e4m3fn),
        ((2 * i, h // 32), torch.uint8),
        ((h, i), torch.float8_e4m3fn),
        ((h, i // 32), torch.uint8),
    )
    test_outputs = plan.has_stage("act")
    if plan != moe_ffn_plan(
        r, poll_timeout_shift=plan.poll_timeout_shift, test_outputs=test_outputs
    ):
        raise ValueError("expected a complete moe_ffn_plan")
    if inputs.keys() != set(INPUT_KEYS):
        raise ValueError(f"expected input keys {INPUT_KEYS}")
    if buffers.outputs["act"].shape != (r, h):
        raise ValueError("output buffers must match the plan's rows")
    device = buffers.outputs["act"].device
    result_specs = (
        ((r, e), torch.float32),
        ((r, dims.TOP_K), torch.int32),
        ((r, dims.TOP_K), torch.float32),
    )
    for name, (shape, dtype) in zip(
        INPUT_KEYS + OUTPUT_KEYS[:3], specs + result_specs, strict=True
    ):
        value = inputs[name] if name in inputs else buffers.outputs[name]
        if (
            value.shape != shape
            or value.dtype != dtype
            or value.device != device
            or not value.is_contiguous()
        ):
            raise ValueError(f"expected contiguous {name} {shape} {dtype} on {device}")
    if (
        buffers.scratch.shape != (plan.scratch_pairs,)
        or buffers.scratch.dtype != torch.int64
        or buffers.storage.shape != (sum(moe_mlp._output_sizes(r)),)
        or buffers.storage.dtype != torch.uint8
        or buffers.splits.shape != (int(_SPLITS), r, 2 * i)
        or buffers.splits.dtype != torch.float32
        or buffers.steps.shape != (plan.grid,)
        or buffers.steps.dtype != torch.int32
        or any(
            t.device != device or not t.is_contiguous()
            for t in (buffers.scratch, buffers.steps, buffers.storage, buffers.splits)
        )
    ):
        raise ValueError(
            "output storage, scratch and step counters must match the plan"
        )
    if stuck is not None and (
        stuck.shape != (plan.grid * NUM_WARPS + 1, mailbox.STUCK_WORDS)
        or stuck.dtype != torch.int64
        or not stuck.is_contiguous()
    ):
        raise ValueError("stuck records must match the plan grid and wave count")
    if ticks is not None and (
        ticks.shape != (plan.grid, int(trace.EVENTS), NUM_WARPS)
        or ticks.dtype != torch.int64
        or ticks.device != device
        or not ticks.is_contiguous()
    ):
        raise ValueError("trace must match the plan grid and wave count")
    gluon_glm_loop_moe_ffn_gfx950[(plan.grid,)](
        buffers.scratch,
        buffers.steps,
        tuple(inputs[k] for k in _ROUTED_KEYS),
        moe_mlp._output_offsets(r),
        ticks,
        stuck,
        tuple(inputs[k] for k in _SHARED_KEYS),
        tuple(buffers.outputs[k] for k in OUTPUT_KEYS[:3]),
        buffers.storage,
        buffers.splits,
        plan.key,
        num_warps=NUM_WARPS,
        num_stages=2,
        enable_fp_fusion=False,
        **extern_compile_options(),
        # All 512 CTAs poll, so each CU must hold two: at most 256 VGPRs. The
        # production build fits on its own, and the cap would reschedule it.
        # The trace stamps and stuck records need the cap to fit.
        **({} if ticks is None and stuck is None else {"waves_per_eu": 2}),
    )
    return buffers.outputs if test_outputs else {"partial": buffers.outputs["partial"]}
