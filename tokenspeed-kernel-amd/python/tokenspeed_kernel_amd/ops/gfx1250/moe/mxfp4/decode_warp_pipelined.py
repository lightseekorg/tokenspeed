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

"""Persistent small-M (decode) FP8 x MXFP4 MoE GEMM for both projections.

With ``GatherIndx`` the kernel runs the gate/up GEMM: it gathers token rows
and stores the activation output as expert-sorted rows. Without it, it runs
the down GEMM over expert-sorted rows and writes each row to the route's
output row ``WriteBackIndx[r]``.

Each program walks tiles ``pid, pid + nprog, ...`` with a NUM_BUFFERS-slot
LDS ring allocated once. Within a tile, step t consumes K tile t and refills
the slot of step t - 1 with K tile t + NUM_BUFFERS - 1; with WARP_PIPELINE,
warps 4-7 run one stage behind warps 0-3, so one group reads LDS while the
other issues WMMAs. Once a tile's K loop has drained, the next tile's first
NUM_BUFFERS - 1 K tiles are issued before the epilogue, so their latency hides
under it. Outputs are stored from registers, which keeps the tensor counter
to ring loads only; with ASYNC_STORE (down GEMM) the output tile is staged in
LDS and copied out asynchronously, and the copies drain under the next tile's
K loop.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import aggregate, gl, gluon, tl
from tokenspeed_kernel_amd.ops.gfx1250.moe.mxfp4._common import (
    _situ_gfx1250,
    _swiglu_gfx1250,
    compute_offsets,
    compute_pids,
    get_scaled_dot_format_string,
)
from tokenspeed_kernel_amd.ops.gfx1250.moe.mxfp4._warp_pipeline_common import (
    RingProgram,
    WarpPipelineConfig,
    allocate_ring,
    create_descriptors,
    epilogue_math,
    get_blocked_layout,
    get_tdm_gather_scatter_idx_layout,
    load_bias,
    load_scale,
    load_w_scale_slice,
    warp_pipeline_launch_metadata,
    wmma_scaled,
)

tdm = gl.amd.cdna5.tdm
async_copy = gl.amd.cdna5.async_copy

ALL_WARPS = 0xFF


@aggregate
class DecodeSched:
    """Warp-pipeline switch and the TDM producer warps of one K tile.

    The down GEMM copies X, the W scales and W (masks in that order); the
    gate/up GEMM gathers X and copies the W scales and W (masks in that order,
    then optionally the number of gather warps, 4 or 8). ALL_WARPS spreads a
    copy over every warp. Copies with disjoint masks share one fused TDM op:
    all of them when possible, else (down) X with the scales while W gets its
    own op; the rest are separate ops. With the warp pipeline every producer
    must be in the leading group (warps 0-3): a TDM wait covers only the
    executing warp's own copies, and warps 4-7 reach their wait one stage
    after warps 0-3 start reading a slot.
    """

    WARP_PIPELINE: gl.constexpr
    X_MASK: gl.constexpr
    W_SCALE_MASK: gl.constexpr
    W_MASK: gl.constexpr
    # "all": one fused op; "x_scale": X and the scales fused, W alone;
    # "none": one op per copy.
    FUSION: gl.constexpr
    GATHER_WARPS: gl.constexpr
    OPS_PER_K_TILE: gl.constexpr
    # K planes per K tile of K-plane weights, or 0 for N-major weights.
    W_PLANES: gl.constexpr

    @gluon.constexpr_function
    def __init__(self, WARP_PIPELINE, USE_GATHER, TDM_MASKS, W_PLANES=0):
        def disjoint(*masks):
            return ALL_WARPS not in masks and all(
                a & b == 0 for i, a in enumerate(masks) for b in masks[i + 1 :]
            )

        gather_warps = 0
        if USE_GATHER:
            # W scales on warps 2-3 and W on warps 0-1.
            masks = tuple(TDM_MASKS or (0b00001100, 0b00000011))
            gather_warps = masks[2] if len(masks) > 2 else 4
            x_mask = None
            w_scale_mask, w_mask = masks[:2]
            fusion = "all" if disjoint(w_scale_mask, w_mask) else "none"
            ops = 1 + (1 if fusion == "all" else 2)
            producers = [w_scale_mask, w_mask, (1 << gather_warps) - 1]
        else:
            # X on warp 0, the scales on warp 1, W on warps 2-3.
            x_mask, w_scale_mask, w_mask = TDM_MASKS or (
                0b00000001,
                0b00000010,
                0b00001100,
            )
            if disjoint(x_mask, w_scale_mask, w_mask):
                fusion, ops = "all", 1
            elif disjoint(x_mask, w_scale_mask):
                fusion, ops = "x_scale", 2
            else:
                fusion, ops = "none", 3
            producers = [x_mask, w_scale_mask, w_mask]
        assert gather_warps in (0, 4, 8)
        if WARP_PIPELINE:
            assert all(m & ~0x0F == 0 for m in producers), "producers must be warps 0-3"
        self.WARP_PIPELINE = gl.constexpr(WARP_PIPELINE)
        self.X_MASK = gl.constexpr(None if x_mask == ALL_WARPS else x_mask)
        self.W_SCALE_MASK = gl.constexpr(
            None if w_scale_mask == ALL_WARPS else w_scale_mask
        )
        self.W_MASK = gl.constexpr(None if w_mask == ALL_WARPS else w_mask)
        self.FUSION = gl.constexpr(fusion)
        self.GATHER_WARPS = gl.constexpr(gather_warps)
        self.OPS_PER_K_TILE = gl.constexpr(ops)
        self.W_PLANES = gl.constexpr(W_PLANES)


@gluon.jit
def _issue_k_tile(pgm, sched, load_idx, slot, pred=1):
    """Issue K tile ``load_idx`` into ring slot ``slot``; ``pred`` = 0 issues
    ops that move no data."""
    cfg = pgm.cfg
    block_k_packed_w: gl.constexpr = cfg.BLOCK_K // cfg.DIV_FACTOR_W
    x_desc = tdm.update_tensor_descriptor(
        pgm.x_desc,
        add_offsets=[0, pgm.off_k_x + load_idx * cfg.BLOCK_K],
        pred=pred,
        clamp_bounds=True,
    )
    if sched.W_PLANES:
        w_offsets = [load_idx * sched.W_PLANES, 0]
    else:
        w_offsets = [0, load_idx * block_k_packed_w]
    w_desc = tdm.update_tensor_descriptor(
        pgm.w_desc,
        add_offsets=w_offsets,
        pred=pred,
        clamp_bounds=True,
    )
    w_scale_desc = tdm.update_tensor_descriptor(
        pgm.w_scale_desc,
        add_offsets=[0, load_idx * cfg.BLOCK_K_SCALE_PRESHUFFLED],
        pred=pred,
        clamp_bounds=True,
    )
    x_dest = pgm.x_buffer.index(slot)
    w_dest = pgm.w_buffer.index(slot)
    w_scale_dest = pgm.w_scale_buffer.index(slot)
    if cfg.USE_GATHER:
        tdm.async_gather(x_desc, pgm.gathered_m, x_dest)
        if sched.FUSION == "all":
            tdm.async_load_fused(
                [
                    (w_scale_desc, w_scale_dest, sched.W_SCALE_MASK),
                    (w_desc, w_dest, sched.W_MASK),
                ],
                cache_modifier=cfg.W_CACHE_MODIFIER,
            )
        else:
            tdm.async_load(
                w_scale_desc,
                dest=w_scale_dest,
                warp_used_hint=sched.W_SCALE_MASK,
                cache_modifier=cfg.W_CACHE_MODIFIER,
            )
            tdm.async_load(
                w_desc,
                dest=w_dest,
                warp_used_hint=sched.W_MASK,
                cache_modifier=cfg.W_CACHE_MODIFIER,
            )
    else:
        if sched.FUSION == "all":
            tdm.async_load_fused(
                [
                    (x_desc, x_dest, sched.X_MASK),
                    (w_scale_desc, w_scale_dest, sched.W_SCALE_MASK),
                    (w_desc, w_dest, sched.W_MASK),
                ],
                cache_modifier=cfg.W_CACHE_MODIFIER,
            )
        elif sched.FUSION == "x_scale":
            tdm.async_load_fused(
                [
                    (x_desc, x_dest, sched.X_MASK),
                    (w_scale_desc, w_scale_dest, sched.W_SCALE_MASK),
                ],
                cache_modifier=cfg.W_CACHE_MODIFIER,
            )
            tdm.async_load(
                w_desc,
                dest=w_dest,
                warp_used_hint=sched.W_MASK,
                cache_modifier=cfg.W_CACHE_MODIFIER,
            )
        else:
            tdm.async_load(x_desc, dest=x_dest, warp_used_hint=sched.X_MASK)
            tdm.async_load(
                w_scale_desc,
                dest=w_scale_dest,
                warp_used_hint=sched.W_SCALE_MASK,
                cache_modifier=cfg.W_CACHE_MODIFIER,
            )
            tdm.async_load(
                w_desc,
                dest=w_dest,
                warp_used_hint=sched.W_MASK,
                cache_modifier=cfg.W_CACHE_MODIFIER,
            )


@gluon.jit
def _wait_k_tiles(sched, num_tiles: gl.constexpr):
    """Wait until at most ``num_tiles`` K tiles are in flight."""
    tdm.async_wait(num_tiles * sched.OPS_PER_K_TILE)


@gluon.jit
def _tdm_prefetch(pgm, sched, pred=1):
    """Issue a tile's leading K tiles 0 .. NUM_BUFFERS - 2 into the slots of
    the same index."""
    for slot in gl.static_range(pgm.cfg.NUM_BUFFERS - 1):
        _issue_k_tile(pgm, sched, slot, slot, pred)


@gluon.jit
def _load_k_sub(pgm, slot, k_idx: gl.constexpr, W_PLANES: gl.constexpr = 0):
    """Read one K subtile of a ring slot: X, the W scales, then W.

    With ``W_PLANES``, the slot holds that many K planes of W and each K
    subtile is one plane.
    """
    cfg = pgm.cfg
    sub_k: gl.constexpr = cfg.BLOCK_K // cfg.NUM_SUBTILES_K
    x = (
        pgm.x_buffer.index(slot)
        .slice(k_idx * sub_k, sub_k, 1)
        .load(layout=cfg.dot_layout_x)
    )
    w_scale = load_w_scale_slice(
        cfg, pgm.w_scale_buffer.index(slot), k_idx * sub_k, sub_k, 0, cfg.BLOCK_N
    )
    w = (
        _kplane_w_sub(cfg, pgm.w_buffer.index(slot), k_idx, W_PLANES)
        .permute([1, 0])
        .load(layout=cfg.dot_layout_w)
    )
    return x, w, w_scale


@gluon.constexpr_function
def _kplane_w_layout(block_n, w_planes, pad_interval=256):
    """LDS layout of one ring slot of K-plane W: each plane keeps the padded
    ``[block_n, 64]``-byte image of the decode down GEMM's K-plane tiles,
    16 bytes of padding every ``pad_interval`` bytes."""
    return gl.PaddedSharedLayout.with_identity_for(
        [[pad_interval, 16]], [w_planes, block_n * 64], [1, 0]
    )


@gluon.jit
def _kplane_w_descriptor(
    cfg, w_tile, K, plane_stride, PAD_INTERVAL: gl.constexpr = 256
):
    """W of one N tile in 64-byte K planes, from ``w_tile``, its first row
    in the first plane. The tile's rows of a plane are one contiguous run, so
    K tile t is runs ``t * W_PLANES ..`` of ``[K // 128, BLOCK_N * 64]``,
    ``plane_stride`` bytes apart; it stays 2-D to fuse with the scale load."""
    W_PLANES: gl.constexpr = cfg.BLOCK_K // 128
    return tdm.make_tensor_descriptor(
        base=w_tile,
        shape=(K // 128, cfg.BLOCK_N * 64),
        strides=(plane_stride, 1),
        block_shape=(W_PLANES, cfg.BLOCK_N * 64),
        layout=_kplane_w_layout(cfg.BLOCK_N, W_PLANES, PAD_INTERVAL),
    )


@gluon.jit
def _allocate_kplane_ring(
    cfg, x_dtype: gl.constexpr, w_dtype: gl.constexpr, W_PLANES: gl.constexpr
):
    """``allocate_ring`` for K-plane W: a slot holds W_PLANES plane runs."""
    x_buffer = gl.allocate_shared_memory(
        x_dtype, [cfg.NUM_BUFFERS, cfg.BLOCK_M, cfg.BLOCK_K], cfg.shared_layout_x
    )
    w_buffer = gl.allocate_shared_memory(
        w_dtype,
        [cfg.NUM_BUFFERS, W_PLANES, cfg.BLOCK_N * 64],
        _kplane_w_layout(cfg.BLOCK_N, W_PLANES),
    )
    w_scale_buffer = gl.allocate_shared_memory(
        gl.uint8,
        [cfg.NUM_BUFFERS, cfg.BLOCK_N_PRESHUFFLED, cfg.BLOCK_K_SCALE_PRESHUFFLED],
        cfg.shared_layout_w_scale,
    )
    return x_buffer, w_buffer, w_scale_buffer


@gluon.jit
def _kplane_w_sub(cfg, w_slot, k_idx: gl.constexpr, W_PLANES: gl.constexpr):
    """K subtile ``k_idx`` of one ring slot of W, as ``[BLOCK_N, sub_k / 2]``."""
    sub_k: gl.constexpr = cfg.BLOCK_K // cfg.NUM_SUBTILES_K
    if W_PLANES:
        gl.static_assert(W_PLANES == cfg.NUM_SUBTILES_K)
        return w_slot.reshape(
            (W_PLANES * cfg.BLOCK_N, sub_k // cfg.DIV_FACTOR_W)
        ).slice(k_idx * cfg.BLOCK_N, cfg.BLOCK_N, 0)
    else:
        return w_slot.slice(
            k_idx * sub_k // cfg.DIV_FACTOR_W, sub_k // cfg.DIV_FACTOR_W, 1
        )


@gluon.jit
def _consume_and_refill(
    pgm, slot: gl.constexpr, refill_slot: gl.constexpr, refill_idx, acc, sched
):
    """Refill ``refill_slot`` with K tile ``refill_idx`` and consume ``slot``.

    Two stages per K subtile, load -> compute; the refill joins the first
    load. ``refill_slot`` is the slot the previous step consumed.
    """
    cfg = pgm.cfg
    _wait_k_tiles(sched, cfg.NUM_BUFFERS - 2)
    for k_idx in gl.static_range(cfg.NUM_SUBTILES_K):
        if sched.WARP_PIPELINE:
            with gl.amd.warp_pipeline_stage("decode_load"):
                if k_idx == 0:
                    _issue_k_tile(pgm, sched, refill_idx, refill_slot)
                x, w, w_scale = _load_k_sub(pgm, slot, k_idx, sched.W_PLANES)
            with gl.amd.warp_pipeline_stage("decode_compute"):
                acc = wmma_scaled(cfg, x, w, w_scale, acc)
        else:
            if k_idx == 0:
                _issue_k_tile(pgm, sched, refill_idx, refill_slot)
            x, w, w_scale = _load_k_sub(pgm, slot, k_idx, sched.W_PLANES)
            acc = wmma_scaled(cfg, x, w, w_scale, acc)
    return acc


@gluon.jit
def _consume_tail(pgm, slot, acc, sched):
    """Consume one resident K tile without refilling its slot."""
    cfg = pgm.cfg
    for k_idx in gl.static_range(cfg.NUM_SUBTILES_K):
        if sched.WARP_PIPELINE:
            with gl.amd.warp_pipeline_stage("decode_tail_load"):
                x, w, w_scale = _load_k_sub(pgm, slot, k_idx, sched.W_PLANES)
            with gl.amd.warp_pipeline_stage("decode_tail_compute"):
                acc = wmma_scaled(cfg, x, w, w_scale, acc)
        else:
            x, w, w_scale = _load_k_sub(pgm, slot, k_idx, sched.W_PLANES)
            acc = wmma_scaled(cfg, x, w, w_scale, acc)
    return acc


@gluon.jit
def _k_loop_bounds(cfg, loop_k):
    """Refilling steps of the steady loop and its whole ring-size rounds.

    Step t consumes K tile t and issues K tile t + NUM_BUFFERS - 1.
    """
    iter_max = gl.cdiv(loop_k, cfg.BLOCK_K)
    gl.assume(iter_max >= cfg.NUM_BUFFERS)
    num_steps = iter_max - cfg.NUM_BUFFERS + 1
    return num_steps, num_steps // cfg.NUM_BUFFERS


@gluon.jit
def _k_loop_steady(pgm, loop_k, sched):
    """The refilling K loop of one output tile; the caller already issued K
    tiles 0 .. NUM_BUFFERS - 2."""
    cfg = pgm.cfg
    num_buffers: gl.constexpr = cfg.NUM_BUFFERS
    num_steps, num_rounds = _k_loop_bounds(cfg, loop_k)
    acc = gl.zeros((cfg.BLOCK_M, cfg.BLOCK_N), dtype=gl.float32, layout=cfg.acc_layout)
    # Unroll by the ring size so every slot index is a compile-time constant.
    for round_idx in range(0, num_rounds):
        for slot in gl.static_range(num_buffers):
            acc = _consume_and_refill(
                pgm,
                slot,
                (slot + num_buffers - 1) % num_buffers,
                round_idx * num_buffers + slot + num_buffers - 1,
                acc,
                sched,
            )
    # Remainder steps start at a multiple of the ring size, so their slots are
    # constants too; one-trip loops keep stage borders in loops.
    n_full = num_rounds * num_buffers
    for slot in gl.static_range(num_buffers - 1):
        for _ in range(gl.minimum(gl.maximum(num_steps - n_full - slot, 0), 1)):
            acc = _consume_and_refill(
                pgm,
                slot,
                (slot + num_buffers - 1) % num_buffers,
                n_full + slot + num_buffers - 1,
                acc,
                sched,
            )
    # Retire the first drained K tile.
    _wait_k_tiles(sched, num_buffers - 2)
    return acc


@gluon.jit
def _k_loop_tail(pgm, loop_k, acc, sched):
    """Drain the last NUM_BUFFERS - 1 K tiles.

    Flat pipeline stages are illegal directly inside a loop; the tile loop
    wraps this call in a one-trip loop.
    """
    cfg = pgm.cfg
    num_buffers: gl.constexpr = cfg.NUM_BUFFERS
    num_steps, _ = _k_loop_bounds(cfg, loop_k)
    for drain_idx in gl.static_range(num_buffers - 1):
        acc = _consume_tail(pgm, (num_steps + drain_idx) % num_buffers, acc, sched)
        if drain_idx < num_buffers - 2:
            _wait_k_tiles(sched, num_buffers - 3 - drain_idx)
    return acc


@gluon.jit
def _tile_setup(
    cfg,
    tile_id,
    unpadded_m,
    total_tiles,
    grid_n,
    X,
    stride_x_m,
    stride_x_k,
    W,
    stride_w_e,
    stride_w_k,
    stride_w_n,
    WMxScale,
    stride_w_mx_e,
    stride_w_mx_k,
    stride_w_mx_n,
    M,
    N,
    K,
    GatherIndx,
    XSliceSizes,
    XSliceOffs,
    XBlockOffs,
    XBlockSchedule,
    X_SLICE_SIZES_DIVISIBILITY: gl.constexpr,
    XCD_SWIZZLE: gl.constexpr,
    GROUP_M: gl.constexpr,
    address_index_type: gl.constexpr,
    W_KPLANE_ROWS: gl.constexpr = 0,
):
    """Coordinates and TDM descriptors of one output tile."""
    pid_s, pid_m, pid_n, pid_k = compute_pids(
        tile_id, unpadded_m, grid_n, total_tiles, XCD_SWIZZLE, GROUP_M, 1
    )
    expt_id, _, _, start_m, _, off_m, off_k_x, _ = compute_offsets(
        pid_s,
        pid_m,
        pid_k,
        XBlockSchedule,
        XSliceOffs,
        XBlockOffs,
        X_SLICE_SIZES_DIVISIBILITY,
        None,
        None,
        1,
        "M",
        cfg.BLOCK_M,
        cfg.BLOCK_K,
        cfg.BLOCK_K // cfg.DIV_FACTOR_W,
        1,
    )
    eM = gl.multiple_of(gl.load(XSliceSizes + expt_id), X_SLICE_SIZES_DIVISIBILITY)

    expt_id, off_m = expt_id.to(address_index_type), off_m.to(address_index_type)
    start_m = start_m.to(address_index_type)
    pid_n = pid_n.to(address_index_type)

    X_ptr = X
    if not cfg.USE_GATHER:
        X_ptr += start_m * stride_x_m
    x_desc, w_desc, w_scale_desc, gathered_m = create_descriptors(
        cfg,
        X_ptr,
        W + expt_id * stride_w_e,
        WMxScale + expt_id * stride_w_mx_e,
        off_m,
        pid_n * cfg.BLOCK_N * stride_w_n,
        pid_n * cfg.BLOCK_N_PRESHUFFLED * stride_w_mx_n,
        M,
        eM,
        (N - pid_n * cfg.BLOCK_N).to(gl.int32),
        K,
        stride_x_m,
        stride_x_k,
        stride_w_k,
        stride_w_n,
        stride_w_mx_n,
        stride_w_mx_k,
        GatherIndx,
        start_m,
    )
    if W_KPLANE_ROWS:
        w_desc = _kplane_w_descriptor(
            cfg,
            W + expt_id * stride_w_e + pid_n * cfg.BLOCK_N * stride_w_n,
            K,
            W_KPLANE_ROWS * stride_w_n,
        )
    return (
        expt_id,
        start_m,
        off_m,
        off_k_x,
        pid_n,
        eM,
        x_desc,
        w_desc,
        w_scale_desc,
        gathered_m,
    )


@gluon.jit
def _epilogue_math(
    acc,
    bias,
    x_scale,
    y_scale_inv,
    out_dtype: gl.constexpr,
    DO_SWIGLU: gl.constexpr,
    SWIGLU_ALPHA: gl.constexpr,
    SWIGLU_LIMIT: gl.constexpr,
    SWIGLU_BETA: gl.constexpr,
    DO_SITU: gl.constexpr,
    SITU_BETA: gl.constexpr,
    SITU_LINEAR_BETA: gl.constexpr,
    EXACT_ACTIVATION: gl.constexpr,
):
    """``epilogue_math``, or with ``EXACT_ACTIVATION`` the A8W4 decode GEMM's
    epilogue: the scale and the bias applied by two roundings and the exactly
    divided gate activation, which gives that kernel's output bits."""
    if not EXACT_ACTIVATION:
        return epilogue_math(
            acc,
            bias,
            x_scale,
            y_scale_inv,
            out_dtype,
            DO_SWIGLU,
            SWIGLU_ALPHA,
            SWIGLU_LIMIT,
            SWIGLU_BETA,
            DO_SITU,
            SITU_BETA,
            SITU_LINEAR_BETA,
        )
    gl.static_assert(not (DO_SWIGLU and DO_SITU))
    acc = acc * x_scale
    acc = acc + bias[None, :]
    if DO_SITU:
        out = _situ_gfx1250(acc, SITU_BETA, SITU_LINEAR_BETA)
    elif DO_SWIGLU:
        out = _swiglu_gfx1250(acc, SWIGLU_ALPHA, SWIGLU_LIMIT, SWIGLU_BETA)
    else:
        out = acc
    out *= y_scale_inv
    return out.to(out_dtype)


@gluon.jit
def _load_dst_rows(
    WriteBackIndx,
    start_m,
    off_m,
    eM,
    writeback_size,
    BLOCK_M: gl.constexpr,
    ROW_LAYOUT: gl.constexpr,
):
    """Destination rows of one output tile; -1 marks rows not to store."""
    rows = gl.arange(0, BLOCK_M, ROW_LAYOUT)
    in_bounds = (off_m + rows < eM) & (start_m + off_m + rows < writeback_size)
    return gl.load(WriteBackIndx + start_m + off_m + rows, mask=in_bounds, other=-1)


@gluon.jit
def _compute_decode_tile(pgm, sched, K, off_k_x, B, stride_b_e, expt_id, pid_n, N):
    loop_k = K - off_k_x
    acc = _k_loop_steady(pgm, loop_k, sched)
    bias = load_bias(pgm.cfg, B, stride_b_e, expt_id, pid_n, N, 0, pgm.cfg.BLOCK_N)
    # The warp-pipeline pass would merge drain stages placed directly
    # in the tile loop into one pipelined body; a one-trip loop with a
    # runtime bound keeps them a flat drain.
    for _ in range(gl.minimum(gl.cdiv(loop_k, pgm.cfg.BLOCK_K), 1)):
        acc = _k_loop_tail(pgm, loop_k, acc, sched)
    return acc, bias


# Token and routed-row counts, and the routing buffers whose alignment follows
# them, vary per batch; specializing on them would recompile while serving.
_PER_BATCH_ARGS = [
    "M",
    "num_rows",
    "writeback_size",
    "GatherIndx",
    "WriteBackIndx",
    "XSliceSizes",
    "XSliceOffs",
    "XBlockOffs",
    "XBlockSchedule",
]


@gluon.jit(
    launch_metadata=warp_pipeline_launch_metadata, do_not_specialize=_PER_BATCH_ARGS
)
def gluon_moe_decode_warp_pipelined_gfx1250(
    Y,
    stride_y_m,
    stride_y_n,
    YGlobalScale,
    X,
    stride_x_m,
    stride_x_k,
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
    M,
    N,
    K,
    num_rows,
    GatherIndx: tl.const,
    WriteBackIndx: tl.const,
    writeback_size,
    XSliceSizes: tl.const,
    XSliceOffs: tl.const,
    XBlockOffs: tl.const,
    XBlockSchedule: tl.const,
    X_SLICE_SIZES_DIVISIBILITY: gl.constexpr,
    grid_n,
    DO_SWIGLU: gl.constexpr,
    SWIGLU_ALPHA: gl.constexpr,
    SWIGLU_LIMIT: gl.constexpr,
    SWIGLU_BETA: gl.constexpr,
    DO_SITU: gl.constexpr,
    SITU_BETA: gl.constexpr,
    SITU_LINEAR_BETA: gl.constexpr,
    ACTIVATION_REDUCTION_N: gl.constexpr,
    N_EXPTS_TOT: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    GROUP_M: gl.constexpr,
    XCD_SWIZZLE: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    NUM_K_SUBTILES: gl.constexpr,
    WARP_PIPELINE: gl.constexpr,
    TDM_MASKS: gl.constexpr,
    W_PARTITION: gl.constexpr,
    X_PARTITION: gl.constexpr,
    ASYNC_STORE: gl.constexpr,
    W_CACHE_MODIFIER: gl.constexpr,
    INDEX_TYPE: gl.constexpr,
    UPCAST_INDICES: gl.constexpr,
    EXACT_ACTIVATION: gl.constexpr = False,
    W_KPLANE_ROWS: gl.constexpr = 0,
):
    """Persistent decode kernel for the gate/up (gather) or down GEMM.

    With W_KPLANE_ROWS, W is in 64-byte K planes of that many rows and every
    128-wide K subtile is one plane (NUM_K_SUBTILES = BLOCK_K // 128).
    """
    NUM_WARPS: gl.constexpr = 8
    gl.static_assert(gl.num_ctas() == 1)
    USE_GATHER: gl.constexpr = GatherIndx is not None
    # The gate/up GEMM stores expert-sorted rows; the down GEMM writes each
    # row to its route's output row.
    gl.static_assert((WriteBackIndx is None) == USE_GATHER)
    gl.static_assert(not ASYNC_STORE or not USE_GATHER)
    DTYPE_X: gl.constexpr = get_scaled_dot_format_string(X.dtype.element_ty)
    DTYPE_W: gl.constexpr = get_scaled_dot_format_string(W.dtype.element_ty)
    address_index_type: gl.constexpr = gl.int64 if UPCAST_INDICES else gl.int32
    OUT_BLOCK_N: gl.constexpr = BLOCK_N // ACTIVATION_REDUCTION_N

    unpadded_m = gl.load(XBlockOffs + N_EXPTS_TOT)
    gl.assume(unpadded_m >= 0)
    total_tiles = unpadded_m * grid_n

    W_PLANES: gl.constexpr = BLOCK_K // 128 if W_KPLANE_ROWS else 0
    sched = DecodeSched(WARP_PIPELINE, USE_GATHER, TDM_MASKS, W_PLANES)
    cfg = WarpPipelineConfig(
        BLOCK_M,
        BLOCK_N,
        BLOCK_K,
        DTYPE_X,
        DTYPE_W,
        NUM_BUFFERS=NUM_BUFFERS,
        index_type=INDEX_TYPE,
        NUM_SUBTILES=(1, 1, NUM_K_SUBTILES),
        USE_GATHER=USE_GATHER,
        NUM_WARPS=NUM_WARPS,
        RESOLVE_PARTITION_CONFLICTS=False,
        GATHER_PRODUCER_WARPS=sched.GATHER_WARPS,
        W_CACHE_MODIFIER=W_CACHE_MODIFIER,
        DECODE_W_PARTITION=W_PARTITION,
        DECODE_X_PARTITION=X_PARTITION,
    )
    BLOCKED_LAYOUT_Y: gl.constexpr = get_blocked_layout(
        [BLOCK_M, OUT_BLOCK_N], Y.dtype, NUM_WARPS, max_vector_bytes=16
    )

    pid = gl.program_id(0)
    nprog = gl.num_programs(0)
    if W_KPLANE_ROWS:
        x_buffer, w_buffer, w_scale_buffer = _allocate_kplane_ring(
            cfg, X.dtype.element_ty, W.dtype.element_ty, W_PLANES
        )
    else:
        x_buffer, w_buffer, w_scale_buffer = allocate_ring(
            cfg, X.dtype.element_ty, W.dtype.element_ty
        )
    ELEM_BYTES: gl.constexpr = Y.dtype.element_ty.primitive_bitwidth // 8
    if ASYNC_STORE:
        # 16 bytes per lane: 256 lanes cover the 16 x 128 tile once, and each
        # half-wave reads two whole rows, one per half of the banks.
        COPY_LAYOUT: gl.constexpr = gl.BlockedLayout(
            [1, 16 // ELEM_BYTES], [2, 16], [NUM_WARPS, 1], [1, 0]
        )
        gl.static_assert(BLOCK_M == 16 and OUT_BLOCK_N * ELEM_BYTES == 256)
        out_smem = gl.allocate_shared_memory(
            Y.dtype.element_ty,
            [BLOCK_M, OUT_BLOCK_N],
            gl.SwizzledSharedLayout(1, 1, 1, [1, 0]),
        )
        # Rows without a destination are masked; the copy needs no mask when
        # every row of a tile has one and the rows are 16-byte aligned.
        aligned_rows = (stride_y_n == 1) & ((stride_y_m * ELEM_BYTES) % 16 == 0)
        COPY_ROW_LAYOUT: gl.constexpr = gl.SliceLayout(1, COPY_LAYOUT)
        COPY_COL_LAYOUT: gl.constexpr = gl.SliceLayout(0, COPY_LAYOUT)

    if pid < total_tiles:
        x_scale = load_scale(XGlobalScale)
        y_scale_inv = 1.0 / load_scale(YGlobalScale)
        (
            expt_id,
            start_m,
            off_m,
            off_k_x,
            pid_n,
            eM,
            x_desc,
            w_desc,
            w_scale_desc,
            gathered_m,
        ) = _tile_setup(
            cfg,
            pid,
            unpadded_m,
            total_tiles,
            grid_n,
            X,
            stride_x_m,
            stride_x_k,
            W,
            stride_w_e,
            stride_w_k,
            stride_w_n,
            WMxScale,
            stride_w_mx_e,
            stride_w_mx_k,
            stride_w_mx_n,
            M,
            N,
            K,
            GatherIndx,
            XSliceSizes,
            XSliceOffs,
            XBlockOffs,
            XBlockSchedule,
            X_SLICE_SIZES_DIVISIBILITY,
            XCD_SWIZZLE,
            GROUP_M,
            address_index_type,
            W_KPLANE_ROWS,
        )
        pgm = RingProgram(
            cfg,
            x_buffer,
            w_buffer,
            w_scale_buffer,
            x_desc,
            w_desc,
            w_scale_desc,
            gathered_m,
            off_k_x,
        )
        _tdm_prefetch(pgm, sched)

        if ASYNC_STORE:
            # Later tiles get their destination rows from the previous epilogue.
            dst_rows = _load_dst_rows(
                WriteBackIndx,
                start_m,
                off_m,
                eM,
                writeback_size,
                BLOCK_M,
                COPY_ROW_LAYOUT,
            )
        # On the K-plane SiTU gate, overlap the next expert's routing
        # metadata reads with this tile's K loop. The descriptors do not
        # touch the ring, which stays live until the tail completes.
        EARLY_SETUP: gl.constexpr = (
            USE_GATHER
            and EXACT_ACTIVATION
            and DO_SITU
            and N_EXPTS_TOT == 896
            and W_KPLANE_ROWS == 768
            and BLOCK_K == 512
            and not WARP_PIPELINE
        )
        for tile in range(pid, total_tiles, nprog):
            if not EARLY_SETUP:
                acc, bias = _compute_decode_tile(
                    pgm, sched, K, off_k_x, B, stride_b_e, expt_id, pid_n, N
                )

            next_tile = tile + nprog
            (
                n_expt_id,
                n_start_m,
                n_off_m,
                n_off_k_x,
                n_pid_n,
                n_eM,
                n_x_desc,
                n_w_desc,
                n_w_scale_desc,
                n_gathered_m,
            ) = _tile_setup(
                cfg,
                gl.minimum(next_tile, total_tiles - 1),
                unpadded_m,
                total_tiles,
                grid_n,
                X,
                stride_x_m,
                stride_x_k,
                W,
                stride_w_e,
                stride_w_k,
                stride_w_n,
                WMxScale,
                stride_w_mx_e,
                stride_w_mx_k,
                stride_w_mx_n,
                M,
                N,
                K,
                GatherIndx,
                XSliceSizes,
                XSliceOffs,
                XBlockOffs,
                XBlockSchedule,
                X_SLICE_SIZES_DIVISIBILITY,
                XCD_SWIZZLE,
                GROUP_M,
                address_index_type,
                W_KPLANE_ROWS,
            )
            if EARLY_SETUP:
                acc, bias = _compute_decode_tile(
                    pgm, sched, K, off_k_x, B, stride_b_e, expt_id, pid_n, N
                )

            # Issue the next tile's leading K tiles into the drained ring so
            # their latency hides under this tile's epilogue. Predicated
            # rather than branched: TDM ops under scf.if make the wait-count
            # analysis walk every path combination across the tile loop.
            next_pgm = RingProgram(
                cfg,
                x_buffer,
                w_buffer,
                w_scale_buffer,
                n_x_desc,
                n_w_desc,
                n_w_scale_desc,
                n_gathered_m,
                n_off_k_x,
            )
            _tdm_prefetch(next_pgm, sched, (next_tile < total_tiles).to(gl.int32))
            # Keep the epilogue math below the issue; LLVM otherwise sinks the
            # TDM ops past it and the loads no longer overlap the epilogue.
            gl.amd.hint.sched_barrier()

            out = _epilogue_math(
                acc,
                bias,
                x_scale,
                y_scale_inv,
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
            if ASYNC_STORE:
                row_mask = dst_rows != -1
                cols = (OUT_BLOCK_N * pid_n).to(address_index_type) + gl.arange(
                    0, OUT_BLOCK_N, COPY_COL_LAYOUT
                )
                y_ptrs = (
                    Y
                    + gl.maximum(dst_rows, 0).to(address_index_type)[:, None]
                    * stride_y_m
                    + cols[None, :] * stride_y_n
                )
                # The previous tile's copies were issued a whole K loop ago;
                # they must be done before the staging tile is reused.
                if tile != pid:
                    async_copy.wait_group(0)
                # Stage straight from the accumulator layout.
                out_smem.store(out)
                all_rows = gl.min(row_mask.to(gl.int32), axis=0) != 0
                # Apply the contiguity hint at the pointers' definition: on a
                # helper's argument it is dropped and the copy uses byte stores.
                if aligned_rows & all_rows:
                    async_copy.shared_to_global(
                        gl.max_contiguous(
                            gl.multiple_of(y_ptrs, [1, 16 // ELEM_BYTES]),
                            [1, 16 // ELEM_BYTES],
                        ),
                        out_smem,
                    )
                else:
                    async_copy.shared_to_global(
                        y_ptrs, out_smem, mask=row_mask[:, None]
                    )
                async_copy.commit_group()
                dst_rows = _load_dst_rows(
                    WriteBackIndx,
                    n_start_m,
                    n_off_m,
                    n_eM,
                    writeback_size,
                    BLOCK_M,
                    COPY_ROW_LAYOUT,
                )
            else:
                out = gl.convert_layout(out, BLOCKED_LAYOUT_Y)
                rows = gl.arange(0, BLOCK_M, gl.SliceLayout(1, BLOCKED_LAYOUT_Y))
                cols = (OUT_BLOCK_N * pid_n).to(address_index_type) + gl.arange(
                    0, OUT_BLOCK_N, gl.SliceLayout(0, BLOCKED_LAYOUT_Y)
                )
                if USE_GATHER:
                    # A TDM store would share the tensor counter with the next
                    # tile's prefetched loads, so their waits would also wait
                    # for it.
                    dst = start_m + off_m + rows.to(address_index_type)
                    row_mask = off_m + rows < eM
                else:
                    dst_rows = _load_dst_rows(
                        WriteBackIndx,
                        start_m,
                        off_m,
                        eM,
                        writeback_size,
                        BLOCK_M,
                        gl.SliceLayout(1, BLOCKED_LAYOUT_Y),
                    )
                    row_mask = dst_rows != -1
                    dst = dst_rows.to(address_index_type)
                y_ptrs = Y + dst[:, None] * stride_y_m + cols[None, :] * stride_y_n
                gl.store(
                    y_ptrs,
                    out,
                    mask=row_mask[:, None]
                    & (cols < N // ACTIVATION_REDUCTION_N)[None, :],
                )

            pgm = next_pgm
            expt_id, start_m, off_m, off_k_x, pid_n, eM = (
                n_expt_id,
                n_start_m,
                n_off_m,
                n_off_k_x,
                n_pid_n,
                n_eM,
            )
        # The last tile's predicated-off prefetch is still counted.
        tdm.async_wait(0)
        if ASYNC_STORE:
            async_copy.wait_group(0)
    x_buffer._keep_alive()
    w_buffer._keep_alive()
    w_scale_buffer._keep_alive()


@gluon.jit
def _route_issue_w(
    cfg,
    w_desc,
    w_scale_desc,
    w_buffer,
    w_scale_buffer,
    k_tile,
    slot,
    pred,
    W_PLANES: gl.constexpr = 0,
):
    """Issue K tile ``k_tile`` of W and its scales into ``slot`` as one fused op.

    With ``W_PLANES``, W is in K planes and a K tile is ``W_PLANES`` of them.
    """
    if W_PLANES:
        w_desc_k = tdm.update_tensor_descriptor(
            w_desc,
            add_offsets=[k_tile * W_PLANES, 0],
            pred=pred,
            clamp_bounds=True,
        )
    else:
        w_desc_k = tdm.update_tensor_descriptor(
            w_desc,
            add_offsets=[0, k_tile * (cfg.BLOCK_K // cfg.DIV_FACTOR_W)],
            pred=pred,
            clamp_bounds=True,
        )
    w_scale_desc_k = tdm.update_tensor_descriptor(
        w_scale_desc,
        add_offsets=[0, k_tile * cfg.BLOCK_K_SCALE_PRESHUFFLED],
        pred=pred,
        clamp_bounds=True,
    )
    tdm.async_load_fused(
        [
            (w_desc_k, w_buffer.index(slot), 0b00001111),
            (w_scale_desc_k, w_scale_buffer.index(slot), 0b11110000),
        ],
        cache_modifier=cfg.W_CACHE_MODIFIER,
    )


@gluon.jit
def _route_issue_x(cfg, x_desc, x_buffer, gathered_m, k_tile, slot, pred):
    """Gather K tile ``k_tile`` of the token rows into ``slot``."""
    x_desc_k = tdm.update_tensor_descriptor(
        x_desc, add_offsets=[0, k_tile * cfg.BLOCK_K], pred=pred, clamp_bounds=True
    )
    tdm.async_gather(x_desc_k, gathered_m, x_buffer.index(slot))


@gluon.jit
def _route_step(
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
    k_tiles: gl.constexpr,
    inv_x_scale,
    acc,
    W_PLANES: gl.constexpr = 0,
):
    """Refill the slot the previous step read with K tile ``k_tile +
    NUM_BUFFERS - 1``, cast this K tile's token rows to E4M3 once, as the
    routing launch would have (``x / x_global_scale``), and accumulate it.

    ``x_fp8`` is the E4M3 tile, or an E4M3 view of the whole ring with twice
    the row width, whose rows' first halves hold a slot's cast rows."""
    refill = k_tile + cfg.NUM_BUFFERS - 1
    pred = (refill < k_tiles).to(gl.int32)
    _route_issue_w(
        cfg,
        w_desc,
        w_scale_desc,
        w_buffer,
        w_scale_buffer,
        refill,
        refill % cfg.NUM_BUFFERS,
        pred,
        W_PLANES,
    )
    _route_issue_x(
        cfg, x_desc, x_buffer, gathered_m, refill, refill % cfg.NUM_BUFFERS, pred
    )
    slot = k_tile % cfg.NUM_BUFFERS
    if x_fp8 is None:
        # Projection already wrote the token rows in the WMMA input format.
        x_tile = x_buffer.index(slot)
    else:
        CAST_LAYOUT: gl.constexpr = gl.BlockedLayout(
            [1, 8], [1, 32], [cfg.NUM_WARPS, 1], [1, 0]
        )
        rows = x_buffer.index(slot).load(CAST_LAYOUT)
        if len(x_fp8.shape) == 3:
            x_tile = x_fp8.index(slot).slice(0, cfg.BLOCK_K, 1)
        else:
            x_tile = x_fp8
        x_tile.slice(0, x_buffer.shape[1], 0).store(
            (rows.to(gl.float32) * inv_x_scale).to(gl.float8e4nv)
        )
    sub_k: gl.constexpr = cfg.BLOCK_K // cfg.NUM_SUBTILES_K
    for k_idx in gl.static_range(cfg.NUM_SUBTILES_K):
        x = x_tile.slice(k_idx * sub_k, sub_k, 1).load(layout=cfg.dot_layout_x)
        w_scale = load_w_scale_slice(
            cfg, w_scale_buffer.index(slot), k_idx * sub_k, sub_k, 0, cfg.BLOCK_N
        )
        w = (
            _kplane_w_sub(cfg, w_buffer.index(slot), k_idx, W_PLANES)
            .permute([1, 0])
            .load(layout=cfg.dot_layout_w)
        )
        acc = wmma_scaled(cfg, x, w, w_scale, acc)
    return acc


@gluon.jit
def _route_match_slots(
    TopkIds,
    expt_id,
    T,
    BLOCK_M: gl.constexpr,
    TOPK: gl.constexpr,
    MATCH_LAYOUT: gl.constexpr,
    PACK_SLOTS: gl.constexpr = False,
):
    tokens = gl.arange(0, BLOCK_M, gl.SliceLayout(1, MATCH_LAYOUT))
    slots = gl.arange(0, TOPK, gl.SliceLayout(0, MATCH_LAYOUT))
    token_ids = gl.load(
        TopkIds + tokens[:, None] * TOPK + slots[None, :],
        mask=(tokens < T)[:, None],
        other=-1,
    )
    match = token_ids == expt_id
    if PACK_SLOTS:
        gl.static_assert(TOPK == 16)
        # One bit per matching slot. The isolated low bit is an exact power
        # of two in FP32, so its exponent gives the first matching slot.
        bits = gl.sum(gl.where(match, 1 << slots[None, :], 0), axis=1)
        low = bits & (-bits)
        exponent = (low.to(gl.float32).to(gl.int32, bitcast=True) >> 23) - 127
        first_slot = gl.where(bits != 0, exponent, TOPK)
        # Clearing that bit leaves a nonzero mask only for repeated experts.
        remaining = gl.max(bits & (bits - 1), axis=0)
        matches = bits
        repeated = remaining != 0
    else:
        matches = match
        first_slot = gl.min(gl.where(match, slots[None, :], TOPK), axis=1)
        repeated = gl.max(gl.sum(match.to(gl.int32), axis=1), axis=0) > 1
    return tokens, slots, matches, first_slot, repeated


@gluon.jit(do_not_specialize=["T"])
def gluon_moe_decode_routes_gate_up_gfx1250(
    Y,
    stride_y_m,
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
    GATHER_ALL_ROWS: gl.constexpr = False,
):
    """Gate/up GEMM of up to X_ROWS (8 or 16) tokens straight from their
    top-k ids.

    Program (route r, N tile) takes the expert of route r and exits unless r
    is that expert's first route; with X_ROWS 16 the programs take the
    routes last to first. Row t of its tile holds token t, cast from BF16
    or FP16 to E4M3 before the WMMA. Rows that skipped this expert normally
    gather zeros. GATHER_ALL_ROWS reads the full input tile instead. Only
    matching routes are stored, in route order, ``[T * TOPK, N // 2]``. Rows,
    weights and numerics are those of the routed launch, so each route row
    has the bits of the expert-sorted row it would write. With X_ROWS 8 the
    ring holds 8 token rows; WMMA rows 8-15 are never stored. With
    X_IN_PLACE (X_ROWS 16) the E4M3 rows go to the ring slot they were read
    from rather than to a separate tile. With W_KPLANE_ROWS, W is stored one
    128-wide K step per plane of that many rows (kplane_mxfp4_weight_gfx1250
    with 64-byte planes), and each K tile loads its BLOCK_K // 128 planes as
    one 3-D TDM tile, padded in LDS every W_PAD_INTERVAL bytes.
    """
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
    pid = gl.program_id(0)
    if X_ROWS == BLOCK_M:
        # Past 8 tokens the programs outgrow the resident slots. An expert's
        # repeat routes exit at once and are mostly later tokens': taken
        # first, they free their slots for the programs that compute.
        route = T * TOPK - 1 - pid // grid_n
        pid_n = pid % grid_n
    else:
        route = pid // grid_n
        pid_n = pid - route * grid_n

    PRECAST: gl.constexpr = X.dtype.element_ty == gl.float8e4nv
    ROUTE_LAYOUT: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
    if PRECAST and GATHER_ALL_ROWS and X_ROWS == 8 and TOPK == 16:
        # All eight rows are live. Only their 128 slots can contain an
        # earlier route to this expert.
        routes = gl.arange(0, X_ROWS * TOPK, ROUTE_LAYOUT)
        ids = gl.load(TopkIds + routes)
    else:
        routes = gl.arange(0, BLOCK_M * TOPK, ROUTE_LAYOUT)
        ids = gl.load(TopkIds + routes, mask=routes < T * TOPK, other=-1)
    expt_id = gl.load(TopkIds + route)
    # Only an expert's first route computes it, for every token at once.
    earlier = gl.max(((routes < route) & (ids == expt_id)).to(gl.int32), axis=0)
    if (earlier != 0) | (expt_id < 0) | (expt_id >= N_EXPTS_TOT):
        return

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
    PACK_SLOTS: gl.constexpr = PRECAST and TOPK == 16
    RING_ROWS: gl.constexpr = BLOCK_M if PRECAST else X_ROWS
    if PRECAST:
        gl.static_assert(GATHER_ALL_ROWS and X_ROWS == 8 and not X_IN_PLACE)
        # The descriptor zero-fills rows 8..15. Only the first eight are stored.
        IDX_LAYOUT: gl.constexpr = gl.SliceLayout(
            0, get_tdm_gather_scatter_idx_layout(BLOCK_M, NUM_WARPS)
        )
        fixed = gl.arange(0, BLOCK_M, IDX_LAYOUT)
        gathered_m = gl.where(fixed < X_ROWS, fixed, T).to(cfg.index_type)
        X_LAYOUT: gl.constexpr = cfg.shared_layout_x
    else:
        tokens, slots, match, first_slot, repeats = _route_match_slots(
            TopkIds, expt_id, T, BLOCK_M, TOPK, MATCH_LAYOUT
        )
        # Masked gathers skip tokens that did not select this expert.
        IDX_LAYOUT: gl.constexpr = gl.SliceLayout(
            0, get_tdm_gather_scatter_idx_layout(X_ROWS, NUM_WARPS)
        )
        if GATHER_ALL_ROWS:
            # All eight input rows are valid. Issue their loads independently of
            # the route lookup. The store mask still uses the expert matches.
            gl.static_assert(X_ROWS == 8)
            gathered = gl.arange(0, X_ROWS, IDX_LAYOUT)
        elif X_ROWS == BLOCK_M:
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
        block_shape=(RING_ROWS, BLOCK_K),
        layout=X_LAYOUT,
    )
    x_buffer = gl.allocate_shared_memory(
        X.dtype.element_ty, [NB, RING_ROWS, BLOCK_K], X_LAYOUT
    )
    for slot in gl.static_range(NB - 1):
        _route_issue_x(cfg, x_desc, x_buffer, gathered_m, slot, slot, 1)
    if PRECAST:
        # All input rows are known. Match output slots while the loads run.
        tokens, slots, match, first_slot, repeats = _route_match_slots(
            TopkIds, expt_id, T, BLOCK_M, TOPK, MATCH_LAYOUT, PACK_SLOTS
        )
        x_fp8 = None
    elif X_IN_PLACE:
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

    x_scale = load_scale(XGlobalScale)
    if PRECAST or XGlobalScale is None:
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
    gl.store(
        Y + (rows * TOPK + first).to(gl.int64)[:, None] * stride_y_m + cols[None, :],
        out,
        mask=(first < TOPK)[:, None] & col_mask,
    )
    if repeats:
        # A token that selected the expert in more than one slot.
        for other in range(TOPK):
            if PACK_SLOTS:
                again = (match >> other) & 1
            else:
                again = gl.max(
                    gl.where(slots[None, :] == other, match.to(gl.int32), 0), axis=1
                )
            again = gl.convert_layout(again, gl.SliceLayout(1, BLOCKED_LAYOUT_Y))
            gl.store(
                Y
                + (rows * TOPK + other).to(gl.int64)[:, None] * stride_y_m
                + cols[None, :],
                out,
                mask=((again != 0) & (first != other))[:, None] & col_mask,
            )
