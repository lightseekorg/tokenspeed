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


"""Kimi-K3.1 TP8 routed experts as monokernel stages on gfx1250.

``up`` runs the route-free decode gate/up (``gluon_moe_decode_routes_gate_up_gfx1250``)
one (route, N tile) per task and ``down`` the route-free down
(``_matmul_decode_routes``) one (route, pair of N tiles) per task, with the
same math, so a launch's down rows equal the regular launches' bit for bit.
An expert's first route does the work for every token that picked it.

Between them, each expert's gate/up rows travel as one 16-row tile in the
``inter`` region of its first route's row (all token rows, zeros for the
tokens that did not pick it), published under one ``upf`` flag per N tile.
The down stage reads the tile with TDM loads past the caches: the regular
down's row gather has no cache control.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx1250.moe.mxfp4 import decode as _d
from tokenspeed_kernel_amd.ops.gfx1250.monokernel import trace as _mk_trace
from tokenspeed_kernel_amd.ops.gfx1250.moe.mxfp4 import decode_warp_pipelined as _wp

# The two kernels' device helpers, by their own names; the down's two helpers
# that share a name with the gate/up's keep the down kernel's under _d_.
globals().update({n: getattr(_d, n) for n in dir(_d) if not n.startswith("__")})
globals().update({n: getattr(_wp, n) for n in dir(_wp) if not n.startswith("__")})
_d_get_blocked_layout = _d.get_blocked_layout
_d_get_scaled_dot_format_string = _d.get_scaled_dot_format_string

TOPK = 16
UP_TILES = 6  # 768 interleaved gate/up columns, 128 a tile
INTER_PAIRS = TOPK * 16 * 384 // 8  # a row's 16 routes' 16 x 384-byte tiles
REGIONS = (("inter", INTER_PAIRS), ("upf", TOPK * UP_TILES))


def stages(bases, rows, down_chunks, down_block_n=128):
    """Stages ``up`` and ``down`` for ``rows`` token rows (``bases`` maps each
    to its first CTA)."""
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage

    # The down's N tiles of a route in down_chunks tasks of nearly equal size.
    down_tasks = down_chunks
    # Whole groups of 8 routes (see up_task): the grid holds both stages'
    # tasks of a route on one XCD.
    routes = -(-rows * TOPK // 8) * 8
    return (
        Stage("up", routes * UP_TILES, bases["up"], writes=("inter", "upf")),
        Stage(
            "down",
            routes * down_tasks,
            bases["down"],
            reads=("inter", "upf"),
        ),
    )


@gluon.jit
def _issue_x_tile(
    x_desc, x_buffer, load_idx, pred, ksteps, BLOCK_K: gl.constexpr, CACHE: gl.constexpr = ".cv"
):
    """``_issue_x_loads`` of a contiguous tile, past the caches: another CTA
    of this launch wrote it, and an earlier step's line may sit in L2."""
    NB: gl.constexpr = x_buffer.shape[0]
    if ksteps is None:
        k_idx = load_idx
    else:
        k_idx = load_idx % ksteps
    gl.amd.cdna5.tdm.async_load(
        x_desc,
        [0, k_idx * BLOCK_K],
        x_buffer.index(load_idx % NB),
        pred=pred,
        cache_modifier=CACHE,
    )


@gluon.jit
def down_chunk(
    box,
    route,
    Y,
    stride_y_m,
    XGlobalScale,
    W,
    stride_w_e,
    stride_w_k,
    stride_w_n,
    WMxScale,
    stride_w_mx_e,
    stride_w_mx_k,
    stride_w_mx_n,
    B,
    stride_b_e,
    TopkIds,
    T,
    expt_id,
    n_tile0,
    n_tiles,
    N: gl.constexpr,
    K: gl.constexpr,
    TOPK: gl.constexpr,
    N_EXPTS_TOT: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    N_TILES: gl.constexpr,
    W_KPLANE_ROWS: gl.constexpr,
    INDEX_TYPE: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    W_CACHE_MODIFIER: gl.constexpr,
    X_CACHE: gl.constexpr = ".cv",
    MASK_ROWS: gl.constexpr = False,
):
    """The route-free down GEMM's N tiles ``[n_tile0, n_tile0 + n_tiles)``
    (``n_tiles <= N_TILES``)
    of one expert (``_matmul_decode_routes``'s body, the same math), whose
    first route is ``route``: its weight loads go out first, then it waits for
    the expert's ``up`` flags and reads the expert's ``inter`` tile past the
    caches instead of gathering route rows."""
    gl.static_assert(TOPK <= 32)
    gl.static_assert(N_TILES > 1, "the prototype takes the multi-tile down path")
    BLOCK_M: gl.constexpr = 16
    cfg = MoEConfig(
        BLOCK_M,
        BLOCK_N,
        BLOCK_K,
        "e4m3",
        _d_get_scaled_dot_format_string(W.dtype.element_ty),
        SCALE_BLOCK=32,
        NUM_BUFFERS=NUM_BUFFERS,
        W_TRANSPOSE=True,
        WITH_X_MX_SCALE=False,
        WITH_W_MX_SCALE=True,
        SCALE_PRESHUFFLE=True,
        index_type=INDEX_TYPE,
        PARTIAL_TDM=False,
        NUM_SUBTILES=(1, 1, 1),
        EVEN_K=K % BLOCK_K == 0,
        USE_GATHER=False,
        NUM_WARPS=NUM_WARPS,
        W_KPLANE_ROWS=W_KPLANE_ROWS,
    )
    box.stamp("down", _mk_trace.START)
    rows_total = T * TOPK
    expt_id = expt_id.to(gl.int64)

    if N_TILES > 1:
        ksteps = gl.cdiv(K, BLOCK_K)
        num_loads = n_tiles * ksteps
    else:
        ksteps = None
    w_desc, w_scale_desc = _create_w_descriptor(
        cfg,
        W + expt_id * stride_w_e,
        WMxScale + expt_id * stride_w_mx_e,
        n_tile0 * BLOCK_N * stride_w_n,
        n_tile0 * cfg.BLOCK_N_PRESHUFFLED * stride_w_mx_n,
        (N - n_tile0 * BLOCK_N).to(gl.int32),
        K,
        stride_w_k,
        stride_w_n,
        stride_w_mx_n,
        stride_w_mx_k,
    )
    w_buffer, w_scale_buffer = _allocate_w_buffers(cfg, w_desc)
    for i in gl.static_range(NUM_BUFFERS - 1):
        if N_TILES > 1:
            _issue_w_loads(
                cfg,
                w_desc,
                w_scale_desc,
                w_buffer,
                w_scale_buffer,
                i,
                (i < num_loads).to(gl.int32),
                ksteps,
                cache_modifier=W_CACHE_MODIFIER,
            )
        else:
            _issue_w_loads(
                cfg,
                w_desc,
                w_scale_desc,
                w_buffer,
                w_scale_buffer,
                i,
                1,
                cache_modifier=W_CACHE_MODIFIER,
            )

    _mk_trace.stamp(box.trace, 9)
    # The expert's gate/up tiles: every up task of its first route.
    UP_TILES: gl.constexpr = (2 * K + 127) // 128
    row_box = box.row(route // TOPK)
    slot_k = route % TOPK
    FLAG_LAYOUT: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
    row_box.poll_flags(
        "upf",
        slot_k * UP_TILES + gl.minimum(gl.arange(0, 8, FLAG_LAYOUT), UP_TILES - 1),
    )
    box.stamp("down", _mk_trace.READY)
    X = (row_box.scratch + row_box._base("inter")).to(
        gl.pointer_type(gl.float8e4nv), bitcast=True
    ) + slot_k * (BLOCK_M * K)
    # Row t of the tile is token t, read from its first route to the expert;
    # tokens that did not select it read one row past X (zeros).
    MATCH_LAYOUT: gl.constexpr = gl.BlockedLayout(
        [1, 1], [32 // TOPK, TOPK], [NUM_WARPS, 1], [1, 0]
    )
    tokens = gl.arange(0, BLOCK_M, gl.SliceLayout(1, MATCH_LAYOUT))
    slots = gl.arange(0, TOPK, gl.SliceLayout(0, MATCH_LAYOUT))
    token_ids = gl.load(
        TopkIds + tokens[:, None] * TOPK + slots[None, :],
        mask=(tokens < T)[:, None],
        other=-1,
    )
    match = token_ids == expt_id.to(gl.int32)
    first_slot = gl.min(gl.where(match, slots[None, :], TOPK), axis=1)
    repeats = gl.max(gl.sum(match.to(gl.int32), axis=1), axis=0)
    if MASK_ROWS:
        picked = (
            gl.convert_layout(
                (first_slot < TOPK).to(gl.int32), gl.SliceLayout(1, cfg.dot_layout_x)
            )
            != 0
        )
    first_route = gl.where(first_slot < TOPK, tokens * TOPK + first_slot, rows_total)
    IDX_LAYOUT: gl.constexpr = _tdm_index_layout(BLOCK_M, cfg.NUM_WARPS)
    gathered_m = gl.convert_layout(first_route, IDX_LAYOUT).to(cfg.index_type)
    x_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
        base=X,
        shape=(BLOCK_M, K),
        strides=(K, 1),
        block_shape=(BLOCK_M, BLOCK_K),
        layout=cfg.shared_layout_x,
    )
    x_buffer, x_scale_buffer = _allocate_x_buffers(cfg, x_desc)
    for i in gl.static_range(NUM_BUFFERS - 1):
        if N_TILES > 1:
            _issue_x_tile(
                x_desc,
                x_buffer,
                i,
                (i < num_loads).to(gl.int32),
                ksteps,
                BLOCK_K,
                X_CACHE,
            )
        else:
            _issue_x_tile(x_desc, x_buffer, i, 1, None, BLOCK_K, X_CACHE)

    pgm = MoEPipelinedProgram(
        cfg,
        x_buffer,
        w_buffer,
        x_scale_buffer,
        w_scale_buffer,
        x_desc,
        w_desc,
        gl.constexpr(0),
        w_scale_desc,
        gathered_m,
        gl.to_tensor(0),
    )
    if N_TILES > 1:
        DST_LAYOUT: gl.constexpr = gl.SliceLayout(
            1, _d_get_blocked_layout([BLOCK_M, BLOCK_N], Y.dtype, cfg.NUM_WARPS)
        )
        dst_rows = gl.convert_layout(first_route, DST_LAYOUT)
        NB: gl.constexpr = NUM_BUFFERS
        # X, W and the W scales are separate TDM ops.
        LOADS: gl.constexpr = 3
        acc = gl.zeros((BLOCK_M, BLOCK_N), dtype=gl.float32, layout=cfg.acc_layout)
        for i in gl.static_range(NB - 2):
            if i < num_loads:
                pred = (i + NB - 1 < num_loads).to(gl.int32)
                _issue_x_tile(
                    x_desc,
                    x_buffer,
                    i + NB - 1,
                    pred,
                    ksteps,
                    BLOCK_K,
                    X_CACHE,
                )
                _issue_w_loads(
                    cfg,
                    w_desc,
                    w_scale_desc,
                    w_buffer,
                    w_scale_buffer,
                    i + NB - 1,
                    pred,
                    ksteps,
                    cache_modifier=W_CACHE_MODIFIER,
                )
                gl.amd.cdna5.tdm.async_wait((NB - 2 - i) * 1 + (i + 1) * LOADS)
                x, w, scale_x, scale_w = pgm.issue_local_loads(i)
                if MASK_ROWS:
                    x = gl.where(picked[:, None], x, gl.zeros_like(x))
                acc = pgm.wmma(x, scale_x, w, scale_w, acc)
                if i % ksteps == ksteps - 1:
                    acc = _store_route_tile(
                        acc,
                        cfg,
                        n_tile0 + i // ksteps,
                        Y,
                        stride_y_m,
                        XGlobalScale,
                        B,
                        stride_b_e,
                        expt_id,
                        N,
                        dst_rows,
                        rows_total,
                        repeats,
                        match,
                        slots,
                        TOPK,
                    )
        LOOP_START: gl.constexpr = NB - 2 if NB > 2 else 0
        for i in range(LOOP_START, num_loads):
            pred = (i + NB - 1 < num_loads).to(gl.int32)
            _issue_x_tile(
                x_desc,
                x_buffer,
                i + NB - 1,
                pred,
                ksteps,
                BLOCK_K,
                X_CACHE,
            )
            _issue_w_loads(
                cfg,
                w_desc,
                w_scale_desc,
                w_buffer,
                w_scale_buffer,
                i + NB - 1,
                pred,
                ksteps,
                cache_modifier=W_CACHE_MODIFIER,
            )
            gl.amd.cdna5.tdm.async_wait((NB - 1) * LOADS)
            x, w, scale_x, scale_w = pgm.issue_local_loads(i)
            if MASK_ROWS:
                x = gl.where(picked[:, None], x, gl.zeros_like(x))
            acc = pgm.wmma(x, scale_x, w, scale_w, acc)
            if i % ksteps == ksteps - 1:
                acc = _store_route_tile(
                    acc,
                    cfg,
                    n_tile0 + i // ksteps,
                    Y,
                    stride_y_m,
                    XGlobalScale,
                    B,
                    stride_b_e,
                    expt_id,
                    N,
                    dst_rows,
                    rows_total,
                    repeats,
                    match,
                    slots,
                    TOPK,
                )
        box.stamp("down", _mk_trace.END)
        return



@gluon.jit
def up_task(
    box,
    task,

    YGlobalScale,
    X,
    stride_x_m,
    XGlobalScale,
    W,
    stride_w_e,
    stride_w_k,
    stride_w_n,
    WMxScale,
    stride_w_mx_e,
    stride_w_mx_k,
    stride_w_mx_n,
    B,
    stride_b_e,
    TopkIds,
    T,
    N: gl.constexpr,
    K: gl.constexpr,
    TOPK: gl.constexpr,
    N_EXPTS_TOT: gl.constexpr,
    DO_SWIGLU: gl.constexpr,
    SWIGLU_ALPHA: gl.constexpr,
    SWIGLU_LIMIT: gl.constexpr,
    SWIGLU_BETA: gl.constexpr,
    DO_SITU: gl.constexpr,
    SITU_BETA: gl.constexpr,
    SITU_LINEAR_BETA: gl.constexpr,
    EXACT_ACTIVATION: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    W_CACHE_MODIFIER: gl.constexpr,
    X_ROWS: gl.constexpr = 16,
    X_IN_PLACE: gl.constexpr = False,
    W_KPLANE_ROWS: gl.constexpr = 0,
    W_PAD_INTERVAL: gl.constexpr = 256,
    PUBLISH: gl.constexpr = 2,
):
    """One task of stage ``up``: route ``task // grid_n``'s N tile
    ``task % grid_n`` of ``gluon_moe_decode_routes_gate_up_gfx1250``, the same
    math. An expert's first route computes its rows for every token; the tile
    goes to that route's ``inter`` copy as all 16 token rows (zeros for the
    tokens that did not pick the expert, as the regular down's gather reads
    them), under one flag of ``upf``."""
    NUM_WARPS: gl.constexpr = 8
    BLOCK_M: gl.constexpr = 16
    BLOCK_N: gl.constexpr = 128
    OUT_BLOCK_N: gl.constexpr = BLOCK_N // 2
    NB: gl.constexpr = NUM_BUFFERS
    gl.static_assert(gl.num_ctas() == 1)
    gl.static_assert(K % BLOCK_K == 0 and BLOCK_K % 128 == 0)
    gl.static_assert(K // BLOCK_K >= NB - 1 and NB >= 2)
    gl.static_assert(TOPK <= 32 and (X_ROWS == 8 or X_ROWS == 16))
    gl.static_assert(not X_IN_PLACE or X_ROWS == BLOCK_M)
    cfg = WarpPipelineConfig(
        BLOCK_M,
        BLOCK_N,
        BLOCK_K,
        "e4m3",
        get_scaled_dot_format_string(W.dtype.element_ty),
        NUM_BUFFERS=NB,
        index_type=gl.int16,
        NUM_SUBTILES=(1, 1, BLOCK_K // 128),
        USE_GATHER=True,
        NUM_WARPS=NUM_WARPS,
        RESOLVE_PARTITION_CONFLICTS=False,
        W_CACHE_MODIFIER=W_CACHE_MODIFIER,
    )
    grid_n: gl.constexpr = (N + BLOCK_N - 1) // BLOCK_N
    # Tasks of 8 routes interleave: task (g, n, r8) is route 8 g + r8's N tile
    # n, so all of a route's tasks share task % 8, and with grid % 8 == 0
    # (programs go to XCDs round robin) one XCD's L2.
    route = task // (8 * grid_n) * 8 + task % 8
    pid_n = task % (8 * grid_n) // 8
    if route >= T * TOPK:
        return
    row_box = box.row(route // TOPK)
    slot_k = route % TOPK
    TILE_BYTES: gl.constexpr = BLOCK_M * (N // 2)
    Y = (row_box.scratch + row_box._base("inter")).to(
        gl.pointer_type(gl.float8e4nv), bitcast=True
    ) + slot_k * TILE_BYTES
    ROUTE_LAYOUT: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
    routes = gl.arange(0, BLOCK_M * TOPK, ROUTE_LAYOUT)
    ids = gl.load(TopkIds + routes, mask=routes < T * TOPK, other=-1)
    expt_id = gl.load(TopkIds + route)
    # Only an expert's first route computes it, for every token at once.
    earlier = gl.max(((routes < route) & (ids == expt_id)).to(gl.int32), axis=0)
    if (earlier != 0) | (expt_id < 0) | (expt_id >= N_EXPTS_TOT):
        return

    box.stamp("up", _mk_trace.START)
    w_tile = W + expt_id.to(gl.int64) * stride_w_e + pid_n * BLOCK_N * stride_w_n
    W_PLANES: gl.constexpr = BLOCK_K // 128 if W_KPLANE_ROWS else 0
    if W_KPLANE_ROWS:
        gl.static_assert(N % BLOCK_N == 0)
        w_desc = _kplane_w_descriptor(
            cfg, w_tile, K, W_KPLANE_ROWS * stride_w_n, W_PAD_INTERVAL
        )
        w_buffer = gl.allocate_shared_memory(
            W.dtype.element_ty,
            [NB, W_PLANES, BLOCK_N * 64],
            _kplane_w_layout(BLOCK_N, W_PLANES, W_PAD_INTERVAL),
        )
    else:
        w_desc = tdm.make_tensor_descriptor(
            base=w_tile,
            shape=(N - pid_n * BLOCK_N, K // cfg.DIV_FACTOR_W),
            strides=(stride_w_n, stride_w_k),
            block_shape=(BLOCK_N, BLOCK_K // cfg.DIV_FACTOR_W),
            layout=cfg.shared_layout_w,
        )
        w_buffer = gl.allocate_shared_memory(
            W.dtype.element_ty,
            [NB, BLOCK_N, BLOCK_K // cfg.DIV_FACTOR_W],
            cfg.shared_layout_w,
        )
    # The preshuffled scales are padded to whole 128-row groups and to a
    # multiple of four K scales; the descriptor covers that padding.
    k_scale_padded: gl.constexpr = (
        (K // cfg.SCALE_BLOCK + cfg.SCALE_KWIDTH - 1)
        // cfg.SCALE_KWIDTH
        * cfg.SCALE_KWIDTH
    )
    w_scale_desc = tdm.make_tensor_descriptor(
        base=WMxScale
        + expt_id.to(gl.int64) * stride_w_mx_e
        + pid_n * cfg.BLOCK_N_PRESHUFFLED * stride_w_mx_n,
        shape=(
            gl.cdiv(N - pid_n * BLOCK_N, cfg.PRESHUFFLE_FACTOR),
            k_scale_padded * cfg.PRESHUFFLE_FACTOR,
        ),
        strides=(stride_w_mx_n, stride_w_mx_k),
        block_shape=(cfg.BLOCK_N_PRESHUFFLED, cfg.BLOCK_K_SCALE_PRESHUFFLED),
        layout=cfg.shared_layout_w_scale,
    )
    w_scale_buffer = gl.allocate_shared_memory(
        gl.uint8,
        [NB, cfg.BLOCK_N_PRESHUFFLED, cfg.BLOCK_K_SCALE_PRESHUFFLED],
        cfg.shared_layout_w_scale,
    )
    # The weights depend only on the expert: start streaming them first.
    for slot in gl.static_range(NB - 1):
        _route_issue_w(
            cfg, w_desc, w_scale_desc, w_buffer, w_scale_buffer, slot, slot, 1, W_PLANES
        )

    # Route slot of each token to this expert.
    MATCH_LAYOUT: gl.constexpr = gl.BlockedLayout(
        [1, 1], [32 // TOPK, TOPK], [NUM_WARPS, 1], [1, 0]
    )
    tokens = gl.arange(0, BLOCK_M, gl.SliceLayout(1, MATCH_LAYOUT))
    slots = gl.arange(0, TOPK, gl.SliceLayout(0, MATCH_LAYOUT))
    token_ids = gl.load(
        TopkIds + tokens[:, None] * TOPK + slots[None, :],
        mask=(tokens < T)[:, None],
        other=-1,
    )
    match = token_ids == expt_id
    first_slot = gl.min(gl.where(match, slots[None, :], TOPK), axis=1)
    repeats = gl.max(gl.sum(match.to(gl.int32), axis=1), axis=0)
    # Tokens that did not select the expert gather one row past X (zeros).
    IDX_LAYOUT: gl.constexpr = gl.SliceLayout(
        0, get_tdm_gather_scatter_idx_layout(X_ROWS, NUM_WARPS)
    )
    if X_ROWS == BLOCK_M:
        gathered = gl.where(first_slot < TOPK, tokens, T)
    else:
        x_tokens = gl.arange(0, X_ROWS, gl.SliceLayout(1, MATCH_LAYOUT))
        x_match = (
            gl.load(
                TopkIds + x_tokens[:, None] * TOPK + slots[None, :],
                mask=(x_tokens < T)[:, None],
                other=-1,
            )
            == expt_id
        )
        gathered = gl.where(gl.max(x_match.to(gl.int32), axis=1) != 0, x_tokens, T)
    gathered_m = gl.convert_layout(gathered, IDX_LAYOUT).to(cfg.index_type)
    X_LAYOUT: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[BLOCK_K, 8]], [X_ROWS, BLOCK_K], [1, 0]
    )
    x_desc = tdm.make_tensor_descriptor(
        base=X,
        shape=(T, K),
        strides=(stride_x_m, 1),
        block_shape=(X_ROWS, BLOCK_K),
        layout=X_LAYOUT,
    )
    x_buffer = gl.allocate_shared_memory(
        X.dtype.element_ty, [NB, X_ROWS, BLOCK_K], X_LAYOUT
    )
    for slot in gl.static_range(NB - 1):
        _route_issue_x(cfg, x_desc, x_buffer, gathered_m, slot, slot, 1)
    if X_IN_PLACE:
        # E4M3 row t of a slot is the first half of its BF16 row t: a view
        # padded as the ring is keeps the rows on a 528 B stride, four banks
        # apart, and frees the tile's 4 KB (three-slot programs: four per CU).
        X_FP8_LAYOUT: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
            [[2 * BLOCK_K, 16]], [X_ROWS, 2 * BLOCK_K], [1, 0]
        )
        x_fp8 = x_buffer.reinterpret(
            gl.float8e4nv, [NB, X_ROWS, 2 * BLOCK_K], X_FP8_LAYOUT
        )
    else:
        # The E4M3 rows of the K tile being multiplied, in the routed launch's
        # X layout.
        x_fp8 = gl.allocate_shared_memory(
            gl.float8e4nv, [BLOCK_M, BLOCK_K], cfg.shared_layout_x
        )

    box.stamp("up", _mk_trace.READY)
    x_scale = load_scale(XGlobalScale)
    if XGlobalScale is None:
        inv_x_scale = gl.to_tensor(1.0)
    else:
        inv_x_scale = 1.0 / gl.load(XGlobalScale).to(gl.float32)
    acc = gl.zeros((BLOCK_M, BLOCK_N), dtype=gl.float32, layout=cfg.acc_layout)
    k_tiles: gl.constexpr = K // BLOCK_K
    # The prologue issued every W tile before the rows, so until the refills
    # take over, K tile t waits on NB - 2 - t row gathers and t refill pairs.
    for k_tile in gl.static_range(NB - 2):
        tdm.async_wait(NB - 2 + k_tile)
        acc = _route_step(
            cfg,
            x_desc,
            w_desc,
            w_scale_desc,
            x_buffer,
            x_fp8,
            w_buffer,
            w_scale_buffer,
            gathered_m,
            k_tile,
            k_tiles,
            inv_x_scale,
            acc,
            W_PLANES,
        )
    for k_tile in range(NB - 2, k_tiles):
        # Two TDM ops per later K tile, predicated-off refills included.
        tdm.async_wait(2 * (NB - 2))
        acc = _route_step(
            cfg,
            x_desc,
            w_desc,
            w_scale_desc,
            x_buffer,
            x_fp8,
            w_buffer,
            w_scale_buffer,
            gathered_m,
            k_tile,
            k_tiles,
            inv_x_scale,
            acc,
            W_PLANES,
        )
    tdm.async_wait(0)

    bias = load_bias(cfg, B, stride_b_e, expt_id, pid_n, N, 0, BLOCK_N)
    out = _epilogue_math(
        acc,
        bias,
        x_scale,
        1.0 / load_scale(YGlobalScale),
        Y.dtype.element_ty,
        DO_SWIGLU,
        SWIGLU_ALPHA,
        SWIGLU_LIMIT,
        SWIGLU_BETA,
        DO_SITU,
        SITU_BETA,
        SITU_LINEAR_BETA,
        EXACT_ACTIVATION,
    )
    BLOCKED_LAYOUT_Y: gl.constexpr = get_blocked_layout(
        [BLOCK_M, OUT_BLOCK_N], Y.dtype, NUM_WARPS, max_vector_bytes=16
    )
    out = gl.convert_layout(out, BLOCKED_LAYOUT_Y)
    rows = gl.arange(0, BLOCK_M, gl.SliceLayout(1, BLOCKED_LAYOUT_Y))
    cols = OUT_BLOCK_N * pid_n + gl.arange(
        0, OUT_BLOCK_N, gl.SliceLayout(0, BLOCKED_LAYOUT_Y)
    )
    col_mask = (cols < N // 2)[None, :]
    first = gl.convert_layout(first_slot, gl.SliceLayout(1, BLOCKED_LAYOUT_Y))
    # Every token row: a token that did not pick the expert reads zeros.
    box.stamp("up", _mk_trace.COMPUTED)
    if PUBLISH == 3:
        # timing probe: a plain cached store (another XCD may not see it)
        gl.store(
            Y + rows[:, None] * (N // 2) + cols[None, :],
            gl.where((first < TOPK)[:, None], out, gl.zeros_like(out)),
            mask=(rows < BLOCK_M)[:, None] & col_mask,
        )
    elif PUBLISH == 4:
        # timing probe: write-through, only the rows of tokens that picked it
        gl.store(
            Y + rows[:, None] * (N // 2) + cols[None, :],
            out,
            mask=(first < TOPK)[:, None] & col_mask,
            cache_modifier=".wt",
        )
    elif PUBLISH >= 1 and PUBLISH != 7 and PUBLISH != 8:
        gl.store(
            Y + rows[:, None] * (N // 2) + cols[None, :],
            gl.where((first < TOPK)[:, None], out, gl.zeros_like(out)),
            mask=(rows < BLOCK_M)[:, None] & col_mask,
            cache_modifier=".wt",
        )
    if PUBLISH == 7:
        # Device-scope stores (as the latent input's shared partials): another
        # XCD reads them past its L2 once the flag is up.
        gl.amd.cdna5.buffer_store(
            gl.where((first < TOPK)[:, None], out, gl.zeros_like(out)),
            Y,
            (rows[:, None] * (N // 2) + cols[None, :]).to(gl.int32),
            mask=(rows < BLOCK_M)[:, None] & col_mask,
            cache=".cg",
        )
    if PUBLISH == 8:
        # Only the rows of the tokens that picked the expert: the down stage
        # zeroes the others after its load (MASK_ROWS), as the regular down's
        # gather reads them.
        gl.amd.cdna5.buffer_store(
            out,
            Y,
            (rows[:, None] * (N // 2) + cols[None, :]).to(gl.int32),
            mask=(first < TOPK)[:, None] & col_mask,
            cache=".cg",
        )
    _mk_trace.stamp(box.trace, 8)
    if PUBLISH == 2 or PUBLISH == 7 or PUBLISH == 8:
        row_box.raise_flag("upf", slot_k * grid_n + pid_n)
    if PUBLISH == 6:
        # plain cached stores: the down tasks of this route run on this XCD
        gl.store(
            Y + rows[:, None] * (N // 2) + cols[None, :],
            gl.where((first < TOPK)[:, None], out, gl.zeros_like(out)),
            mask=(rows < BLOCK_M)[:, None] & col_mask,
        )
        row_box.raise_flag("upf", slot_k * grid_n + pid_n)
    if PUBLISH == 5:
        # plain cached stores, published by a device-scope release
        gl.store(
            Y + rows[:, None] * (N // 2) + cols[None, :],
            gl.where((first < TOPK)[:, None], out, gl.zeros_like(out)),
            mask=(rows < BLOCK_M)[:, None] & col_mask,
        )
        row_box.release_flag("upf", slot_k * grid_n + pid_n)
    box.stamp("up", _mk_trace.END)
