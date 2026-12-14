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


"""Kimi-K3.1 TP8 MoE stages in one persistent gfx1250 launch.

For now the launch holds the routed experts (``experts.up`` and
``experts.down``) of up to 16 token rows: from the routed input rows and the
rows' top-k ids to the down's route rows, as the regular route-free gate/up
and down launches give them.
"""

from __future__ import annotations

import functools

import torch

from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.monokernel import schedule
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Plan
from tokenspeed_kernel_amd.ops.gfx1250.monokernel import mailbox
from tokenspeed_kernel_amd.ops.gfx1250.monokernel.kimi_k31 import experts

# Tags of one decode step: every MoE layer has a slot, so the layers share one
# mailbox buffer and one step counter that the step advances once.
LAYER_SLOTS = gl.constexpr(128)


@gluon.jit
def _launch_tag(step_ptr, layer):
    return gl.load(step_ptr) * LAYER_SLOTS + layer + 1


@functools.cache
def experts_plan(
    rows: int,
    grid: int,
    down_tiles: int,
    only: tuple | None = None,
    down_block_n: int = 128,
    down_base: int = 0,
) -> Plan:
    """The experts-only plan: ``up`` from CTA 0, ``down`` after it (``only``:
    a slice of it, for tests and benches)."""
    plan = Plan(
        grid=grid,
        stages=experts.stages(
            {"up": 0, "down": down_base}, rows, down_tiles, down_block_n
        ),
        regions=experts.REGIONS,
        rows=rows,
        chain=1,
    )
    return plan if only is None else plan.only(only)


@gluon.jit
def _down_task(box, task, Y2, stride_y2_m, X2GlobalScale, W2, stride_w2_e, stride_w2_k,
               stride_w2_n, W2MxScale, stride_w2_mx_e, stride_w2_mx_k, stride_w2_mx_n, B2,
               stride_b2_e, TopkIds, T, N2: gl.constexpr, K2: gl.constexpr, TOPK: gl.constexpr,
               N_EXPTS_TOT: gl.constexpr, DOWN_BLOCK_K: gl.constexpr,
               DOWN_NUM_BUFFERS: gl.constexpr, DOWN_N_TILES: gl.constexpr,
               DOWN_W_KPLANE_ROWS: gl.constexpr, NUM_WARPS: gl.constexpr,
               DOWN_W_CACHE_MODIFIER: gl.constexpr, X_CACHE: gl.constexpr,
               DOWN_BLOCK_N: gl.constexpr, MASK_ROWS: gl.constexpr):
    """One task of stage ``down``: route ``task // GD``, N tiles of chunk
    ``task % GD``; only an expert's first route works."""
    # DOWN_N_TILES counts the route's tasks here: its N tiles go to them in
    # runs that differ by at most one tile.
    GD: gl.constexpr = DOWN_N_TILES
    TILES: gl.constexpr = (N2 + DOWN_BLOCK_N - 1) // DOWN_BLOCK_N
    RUN: gl.constexpr = TILES // GD
    EXTRA: gl.constexpr = TILES % GD
    MAX_RUN: gl.constexpr = RUN + (1 if EXTRA else 0)
    # As stage up's tasks: a route's tasks share task % 8, so its XCD.
    route = task // (8 * GD) * 8 + task % 8
    pid_n = task % (8 * GD) // 8
    n_tile0 = pid_n * RUN + gl.minimum(pid_n, EXTRA)
    n_tiles = RUN + (pid_n < EXTRA).to(gl.int32)
    BLOCK_M: gl.constexpr = 16
    ROUTE_LAYOUT: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
    routes = gl.arange(0, BLOCK_M * TOPK, ROUTE_LAYOUT)
    ids = gl.load(TopkIds + routes, mask=routes < T * TOPK, other=-1)
    expt_id = gl.load(TopkIds + route)
    earlier = gl.max(((routes < route) & (ids == expt_id)).to(gl.int32), axis=0)
    if (route < T * TOPK) & (earlier == 0) & (expt_id >= 0) & (expt_id < N_EXPTS_TOT):
        experts.down_chunk(
            box, route, Y2, stride_y2_m, X2GlobalScale, W2, stride_w2_e, stride_w2_k,
            stride_w2_n, W2MxScale, stride_w2_mx_e, stride_w2_mx_k, stride_w2_mx_n, B2,
            stride_b2_e, TopkIds, T, expt_id, n_tile0, n_tiles, N2, K2, TOPK, N_EXPTS_TOT,
            DOWN_BLOCK_N, DOWN_BLOCK_K, DOWN_NUM_BUFFERS, MAX_RUN, DOWN_W_KPLANE_ROWS, gl.int16,
            NUM_WARPS, DOWN_W_CACHE_MODIFIER, X_CACHE, MASK_ROWS,
        )


@gluon.jit(do_not_specialize=["T", "layer"])
def gluon_kimi_k31_experts_gfx1250(
    scratch, step, layer, fail, trace_buf,
    YGlobalScale, X, stride_x_m, XGlobalScale, W, stride_w_e, stride_w_k, stride_w_n,
    WMxScale, stride_w_mx_e, stride_w_mx_k, stride_w_mx_n, B, stride_b_e, TopkIds, T,
    Y2, stride_y2_m, X2GlobalScale, W2, stride_w2_e, stride_w2_k, stride_w2_n, W2MxScale,
    stride_w2_mx_e, stride_w2_mx_k, stride_w2_mx_n, B2, stride_b2_e,
    N: gl.constexpr, K: gl.constexpr, TOPK: gl.constexpr, N_EXPTS_TOT: gl.constexpr,
    DO_SWIGLU: gl.constexpr, SWIGLU_ALPHA: gl.constexpr, SWIGLU_LIMIT: gl.constexpr,
    SWIGLU_BETA: gl.constexpr, DO_SITU: gl.constexpr, SITU_BETA: gl.constexpr,
    SITU_LINEAR_BETA: gl.constexpr, EXACT_ACTIVATION: gl.constexpr, BLOCK_K: gl.constexpr,
    NUM_BUFFERS: gl.constexpr, W_CACHE_MODIFIER: gl.constexpr, X_ROWS: gl.constexpr,
    X_IN_PLACE: gl.constexpr, W_KPLANE_ROWS: gl.constexpr, W_PAD_INTERVAL: gl.constexpr,
    N2: gl.constexpr, DOWN_BLOCK_K: gl.constexpr, DOWN_NUM_BUFFERS: gl.constexpr,
    DOWN_N_TILES: gl.constexpr, DOWN_W_KPLANE_ROWS: gl.constexpr,
    DOWN_W_CACHE_MODIFIER: gl.constexpr, PLAN: gl.constexpr, UP_PUBLISH: gl.constexpr = 2,
    DOWN_X_CACHE: gl.constexpr = ".cv", DOWN_BLOCK_N: gl.constexpr = 128,
):
    box = mailbox.Mailbox(scratch, _launch_tag(step, layer), PLAN, trace_buf, fail)
    G: gl.constexpr = schedule.grid(PLAN)
    if schedule.has_stage(PLAN, "up"):
        task, rounds = schedule.stage_rounds(PLAN, "up")
        for i in range(rounds):
            experts.up_task(
                box, task + i * G, YGlobalScale, X, stride_x_m, XGlobalScale, W, stride_w_e,
                stride_w_k, stride_w_n, WMxScale, stride_w_mx_e, stride_w_mx_k, stride_w_mx_n, B,
                stride_b_e, TopkIds, T, N, K, TOPK, N_EXPTS_TOT, DO_SWIGLU, SWIGLU_ALPHA,
                SWIGLU_LIMIT, SWIGLU_BETA, DO_SITU, SITU_BETA, SITU_LINEAR_BETA, EXACT_ACTIVATION,
                BLOCK_K, NUM_BUFFERS, W_CACHE_MODIFIER, X_ROWS, X_IN_PLACE, W_KPLANE_ROWS,
                W_PAD_INTERVAL, UP_PUBLISH,
            )
    if schedule.has_stage(PLAN, "down"):
        task, rounds = schedule.stage_rounds(PLAN, "down")
        for i in range(rounds):
            _down_task(
                box, task + i * G, Y2, stride_y2_m, X2GlobalScale, W2, stride_w2_e, stride_w2_k,
                stride_w2_n, W2MxScale, stride_w2_mx_e, stride_w2_mx_k, stride_w2_mx_n, B2,
                stride_b2_e, TopkIds, T, N2, N // 2, TOPK, N_EXPTS_TOT, DOWN_BLOCK_K,
                DOWN_NUM_BUFFERS, DOWN_N_TILES, DOWN_W_KPLANE_ROWS, 8, DOWN_W_CACHE_MODIFIER,
                DOWN_X_CACHE, DOWN_BLOCK_N, UP_PUBLISH == 8,
            )


_state: dict = {}


def launch_gluon_kimi_k31_experts_gfx1250(
    x, w, w_mx_scale, bias, topk_ids, *, x_global_scale, y_global_scale, activation,
    exact_activation, block_k=256, num_buffers=3, x_in_place=False, w2, w2_mx_scale, b2,
    x2_global_scale, out_dtype, step, programs_per_cu=3, down_tiles=2, only=None,
    trace_buf=None, fit_grid=True, publish=None, x_cache=None, down_buffers=None,
    down_block_n=128, dedicated=True, layer=0,
):
    """The routed experts of up to 16 rows in one launch; returns the down's
    ``(rows * top_k, N2)`` route rows, as the regular route-free down.
    ``step`` is the decode step's counter (int32 [1], advanced once a step)
    and ``layer`` this launch's slot in the step (below 128)."""
    from tokenspeed_kernel_amd.ops.gfx1250.moe.mxfp4 import fused as _f
    from tokenspeed_kernel_amd.ops.gfx1250.moe.mxfp4 import warp_pipelined as _wpl

    from os import environ as _env

    tokens, k = map(int, x.shape)
    n = _wpl._check_weight(w, w_mx_scale, k)
    top_k = int(topk_ids.shape[1])
    if top_k != experts.TOPK or n != 128 * experts.UP_TILES or not 0 < tokens <= 16:
        raise ValueError("the Kimi-K3.1 TP8 experts stage takes 1-16 rows of top-16 over 768 columns")
    kplane_rows = int(getattr(w, "kplane_rows", 0))
    w_pad_interval = 512 if kplane_rows and x_in_place and num_buffers == 2 else 256
    w2r = _f._raw(w2)
    s2 = _f._raw(w2_mx_scale)
    k2 = n // 2
    tiles = _f.decode_tile_config(k2)
    n2 = int(w2r.shape[-1])
    rows = tokens * top_k
    y2 = torch.empty((rows, n2), device=x.device, dtype=out_dtype)
    cus = torch.cuda.get_device_properties(x.device).multi_processor_count
    grid = cus * programs_per_cu
    down_base = 0
    if fit_grid:
        full = experts_plan(tokens, grid, down_tiles, None, down_block_n)
        up_tasks, down_tasks = (stage.tasks for stage in full.stages)
        if dedicated:
            # The down tasks take the CTAs after the up tasks' while those
            # last: such a CTA has its weights loading before its expert's
            # gate/up rows exist. (Task counts are multiples of 8.)
            grid = min(grid, up_tasks + down_tasks)
            down_base = up_tasks % grid
        else:
            # No more CTAs than the larger stage has tasks.
            grid = min(grid, max(up_tasks, down_tasks))
    plan = experts_plan(tokens, grid, down_tiles, only, down_block_n, down_base)
    key = (x.device, plan.scratch_pairs)
    if key not in _state:
        _state[key] = (
            torch.zeros(plan.scratch_pairs, dtype=torch.int64, device=x.device),
            torch.zeros(1, dtype=torch.int32, device=x.device),
        )
    scratch, fail = _state[key]
    gluon_kimi_k31_experts_gfx1250[(plan.grid,)](
        scratch, step, int(layer), fail, trace_buf,
        y_global_scale, x, x.stride(0), x_global_scale, w, *w.stride(), w_mx_scale,
        *w_mx_scale.stride(), bias, None if bias is None else bias.stride(0), topk_ids, tokens,
        y2, y2.stride(0), _f._as_scalar_scale(x2_global_scale, "x_global_scale", x.device),
        w2r, *w2r.stride(), s2, *s2.stride(), b2, 0 if b2 is None else b2.stride(0),
        N=n, K=k, TOPK=top_k, N_EXPTS_TOT=int(w.shape[0]),
        DO_SWIGLU=activation.do_swiglu, SWIGLU_ALPHA=activation.swiglu_alpha,
        SWIGLU_LIMIT=activation.swiglu_limit, SWIGLU_BETA=activation.swiglu_beta,
        DO_SITU=activation.do_situ, SITU_BETA=activation.situ_beta,
        SITU_LINEAR_BETA=activation.situ_linear_beta, EXACT_ACTIVATION=exact_activation,
        BLOCK_K=block_k, NUM_BUFFERS=num_buffers,
        W_CACHE_MODIFIER=_wpl.DECODE_TILES.w_cache_modifier,
        X_ROWS=8 if tokens <= 8 else 16, X_IN_PLACE=x_in_place, W_KPLANE_ROWS=kplane_rows,
        W_PAD_INTERVAL=w_pad_interval,
        N2=n2, DOWN_BLOCK_K=tiles["block_k"],
        DOWN_NUM_BUFFERS=(
            int(_env.get("TS_MK_DOWN_NB", tiles["num_buffers"]))
            if down_buffers is None
            else down_buffers
        ),
        DOWN_N_TILES=down_tiles, DOWN_W_KPLANE_ROWS=int(getattr(w2r, "kplane_rows", 0)),
        DOWN_W_CACHE_MODIFIER=_f._decode_w_cache_modifier(int(w2r.shape[0]), k2, n2, rows),
        PLAN=plan.key,
        UP_PUBLISH=int(_env.get("TS_MK_PUBLISH", "7") if publish is None else publish),
        DOWN_X_CACHE=_env.get("TS_MK_XCACHE", ".cg") if x_cache is None else x_cache,
        DOWN_BLOCK_N=down_block_n,
        num_warps=8,
    )
    return y2
