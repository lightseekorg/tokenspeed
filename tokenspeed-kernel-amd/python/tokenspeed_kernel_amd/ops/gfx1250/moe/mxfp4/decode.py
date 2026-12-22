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


from __future__ import annotations

import torch
from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx1250.moe.mxfp4._common import (
    MoEConfig,
    MoEPipelinedProgram,
    _enforce_wave_uniform_i32,
    _situ_gfx1250,
    _swiglu_gfx1250,
    compute_pids,
    get_blocked_layout,
    get_scaled_dot_format_string,
    get_tdm_gather_scatter_idx_layout,
    make_kplane_w_descriptor,
    partial_tdm_warp_hint,
    reverse_tdm_warp_used_hint,
)
from tokenspeed_kernel_amd.ops.gfx1250.moe.mxfp4.quantize import (
    store_mxfp4_tile_gfx1250,
)

# Reduction length from which the decode tile streams 256-byte weight rows.
_DECODE_LONG_K = 2048


def decode_tile_config(k: int) -> dict[str, int]:
    """Return the decode tile for a projection with reduction length ``k``.

    Decode streams each touched expert's weights once, so the tile is chosen
    for HBM streaming rather than reuse. 128-column tiles give a single-token
    step enough programs to occupy the device. A long K reads 256-byte MXFP4
    row segments (``block_k=512``), which keeps more bytes in flight per TDM
    operation. A short K uses ``block_k=128`` so the three buffers hold the
    whole reduction in a small LDS footprint, letting more programs stay
    resident to hide each program's fixed latency.
    """
    return {
        "block_n": 128,
        "block_k": 512 if k >= _DECODE_LONG_K else 128,
        "num_buffers": 3,
        "num_warps": 4,
    }


def _decode_launch_metadata(grid, kernel, args):
    """Report routed-row work and modeled traffic to Proton.

    The number of distinct experts is only known on the device, so the weight
    traffic assumes every routed row selects its own expert, capped at the
    expert count. That bound is exact for a single-token step and an
    over-estimate once rows share experts.
    """
    m, n, k = args["M"], args["N"], args["K"]
    experts = min(m, args["N_EXPTS_TOT"])

    def row_bytes(values, scales):
        # uint8 operands pack two e2m1 values per byte; E8M0 scales add one
        # byte per SCALE_BLOCK values.
        packed = values.dtype == torch.uint8
        data = k // 2 if packed else k * values.element_size()
        return data + (k // args["SCALE_BLOCK"] if scales is not None else 0)

    w_bytes = n * row_bytes(args["W"], args["WMxScale"])
    x_bytes = m * row_bytes(args["X"], args["XMxScale"])
    y_values = m * (n // args["ACTIVATION_REDUCTION_N"])
    if args["YMxScale"] is None:
        y_bytes = y_values * args["Y"].element_size()
    else:
        y_bytes = y_values // 2 + y_values // args["SCALE_BLOCK"]
    return {
        "name": f"{kernel.name} [M={m}, N={n}, K={k}]",
        "flops8": 2 * m * n * k,
        "bytes": experts * w_bytes + x_bytes * args["grid_n"] + y_bytes,
    }


@gluon.constexpr_function
def _tdm_index_layout(num_indices, num_warps):
    """Layout of the row indices a TDM gather or scatter consumes."""
    IDX_BASE_LAYOUT = get_tdm_gather_scatter_idx_layout(num_indices, num_warps)
    return gl.SliceLayout(0, IDX_BASE_LAYOUT)


@gluon.jit
def _create_w_descriptor(
    cfg: MoEConfig,
    w_ptr,
    w_scale_ptr,
    w_offs,
    w_scale_offs,
    N,
    K,
    stride_wk,
    stride_wn,
    stride_w_scale_n,
    stride_w_scale_k,
):
    gl.static_assert(cfg.W_TRANSPOSE, "decode kernel expects N-major weights")
    if cfg.W_KPLANE_ROWS:
        w_desc = make_kplane_w_descriptor(cfg, w_ptr + w_offs, N, K)
    else:
        w_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
            base=w_ptr + w_offs,
            shape=(N, K // cfg.DIV_FACTOR_W),
            strides=(stride_wn, stride_wk),
            block_shape=(cfg.BLOCK_N, cfg.BLOCK_K // cfg.DIV_FACTOR_W),
            layout=cfg.shared_layout_w,
        )
    if cfg.WITH_W_MX_SCALE:
        PRESHUFFLE_FACTOR: gl.constexpr = cfg.PRESHUFFLE_FACTOR
        SCALE_BLOCK: gl.constexpr = cfg.SCALE_BLOCK
        SCALE_KWIDTH: gl.constexpr = cfg.SCALE_KWIDTH
        # The padded shape makes TDM load all of the preshuffled scales.
        N_PADDED = (N + PRESHUFFLE_FACTOR - 1) // PRESHUFFLE_FACTOR * PRESHUFFLE_FACTOR
        K_SCALE = (K + SCALE_BLOCK - 1) // SCALE_BLOCK
        K_SCALE_PADDED = (K_SCALE + SCALE_KWIDTH - 1) // SCALE_KWIDTH * SCALE_KWIDTH
        w_scale_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
            base=w_scale_ptr + w_scale_offs,
            shape=(N_PADDED // PRESHUFFLE_FACTOR, K_SCALE_PADDED * PRESHUFFLE_FACTOR),
            strides=(stride_w_scale_n, stride_w_scale_k),
            block_shape=(cfg.BLOCK_N_PRESHUFFLED, cfg.BLOCK_K_SCALE_PRESHUFFLED),
            layout=cfg.shared_layout_w_scale,
        )
    else:
        w_scale_desc = gl.constexpr(0)
    return w_desc, w_scale_desc


@gluon.jit
def _create_x_descriptor(
    cfg: MoEConfig,
    x_ptr,
    x_scale_ptr,
    off_m,
    M,
    K,
    stride_xm,
    stride_xk,
    stride_x_scale_m,
    stride_x_scale_k,
    GatherIndx,
    start_m,
):
    SCALE_BLOCK: gl.constexpr = cfg.SCALE_BLOCK
    if cfg.USE_GATHER:
        IDX_LAYOUT: gl.constexpr = _tdm_index_layout(cfg.BLOCK_M, cfg.NUM_WARPS)
        offs_m_gather = off_m + gl.arange(0, cfg.BLOCK_M, IDX_LAYOUT)
        gathered_m = gl.load(
            GatherIndx + start_m + offs_m_gather,
            mask=start_m + offs_m_gather < M,
            other=0,
        ).to(cfg.index_type)
        x_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
            base=x_ptr,
            shape=(M, K // cfg.DIV_FACTOR_X),
            strides=(stride_xm, stride_xk),
            block_shape=(cfg.BLOCK_M, cfg.BLOCK_K // cfg.DIV_FACTOR_X),
            layout=cfg.shared_layout_x,
        )
        if cfg.WITH_X_MX_SCALE:
            x_scale_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
                base=x_scale_ptr,
                shape=(M, K // SCALE_BLOCK),
                strides=(stride_x_scale_m, stride_x_scale_k),
                block_shape=(cfg.BLOCK_M, cfg.BLOCK_K // SCALE_BLOCK),
                layout=cfg.shared_layout_x_scale,
            )
        else:
            x_scale_desc = gl.constexpr(0)
    else:
        gathered_m = gl.constexpr(0)
        x_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
            base=x_ptr + off_m * stride_xm,
            shape=(M, K // cfg.DIV_FACTOR_X),
            strides=(stride_xm, stride_xk),
            block_shape=(cfg.BLOCK_M, cfg.BLOCK_K // cfg.DIV_FACTOR_X),
            layout=cfg.shared_layout_x,
        )
        if cfg.WITH_X_MX_SCALE:
            x_scale_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
                base=x_scale_ptr + off_m * stride_x_scale_m,
                shape=(M, K // SCALE_BLOCK),
                strides=(stride_x_scale_m, stride_x_scale_k),
                block_shape=(cfg.BLOCK_M, cfg.BLOCK_K // SCALE_BLOCK),
                layout=cfg.shared_layout_x_scale,
            )
        else:
            x_scale_desc = gl.constexpr(0)
    return x_desc, x_scale_desc, gathered_m


@gluon.jit
def _allocate_w_buffers(cfg: MoEConfig, w_desc, EXTRA_W: gl.constexpr = False):
    slots: gl.constexpr = cfg.NUM_BUFFERS + (1 if EXTRA_W else 0)
    w_buffer = gl.allocate_shared_memory(
        w_desc.dtype,
        shape=[slots, cfg.BLOCK_N, cfg.BLOCK_K // cfg.DIV_FACTOR_W],
        layout=cfg.shared_layout_w,
    )
    if cfg.WITH_W_MX_SCALE:
        w_scale_buffer = gl.allocate_shared_memory(
            gl.uint8,
            shape=[
                slots,
                cfg.BLOCK_N_PRESHUFFLED,
                cfg.BLOCK_K_SCALE_PRESHUFFLED,
            ],
            layout=cfg.shared_layout_w_scale,
        )
    else:
        w_scale_buffer = gl.constexpr(0)
    return w_buffer, w_scale_buffer


@gluon.jit
def _allocate_x_buffers(cfg: MoEConfig, x_desc):
    x_buffer = gl.allocate_shared_memory(
        x_desc.dtype,
        shape=[cfg.NUM_BUFFERS, cfg.BLOCK_M, cfg.BLOCK_K // cfg.DIV_FACTOR_X],
        layout=cfg.shared_layout_x,
    )
    if cfg.WITH_X_MX_SCALE:
        x_scale_buffer = gl.allocate_shared_memory(
            gl.uint8,
            shape=[cfg.NUM_BUFFERS, cfg.BLOCK_M, cfg.BLOCK_K // cfg.SCALE_BLOCK],
            layout=cfg.shared_layout_x_scale,
        )
    else:
        x_scale_buffer = gl.constexpr(0)
    return x_buffer, x_scale_buffer


@gluon.constexpr_function
def _reversed_partial_tdm_hint(num_warps):
    return reverse_tdm_warp_used_hint(partial_tdm_warp_hint(num_warps), num_warps)


@gluon.jit
def _issue_w_loads(
    cfg: MoEConfig,
    w_desc,
    w_scale_desc,
    w_buffer,
    w_scale_buffer,
    load_idx,
    pred,
    ksteps=None,
    cache_modifier: gl.constexpr = "",
):
    buf = load_idx % w_buffer.shape[0]
    # With ksteps, load_idx walks the K steps of consecutive N tiles.
    if ksteps is None:
        tile = 0
        k_idx = load_idx
    else:
        tile = load_idx // ksteps
        k_idx = load_idx - tile * ksteps
    if cfg.W_KPLANE_ROWS:
        w_offsets = [k_idx * cfg.W_KPLANE_ROWS + tile * cfg.BLOCK_N, 0]
    else:
        w_offsets = [tile * cfg.BLOCK_N, k_idx * (cfg.BLOCK_K // cfg.DIV_FACTOR_W)]
    w_scale_offsets = [
        tile * cfg.BLOCK_N_PRESHUFFLED,
        k_idx * cfg.BLOCK_K_SCALE_PRESHUFFLED,
    ]
    # Decode issues the weights before the activation rows are known, so
    # partial TDM pairs each weight load with its scale load: half the warps
    # carry each, as one fused operation.
    FUSE: gl.constexpr = cfg.FUSE_X_W or cfg.FUSE_W_W_SCALE
    if FUSE:
        W_HINT: gl.constexpr = partial_tdm_warp_hint(cfg.NUM_WARPS)
        W_SCALE_HINT: gl.constexpr = _reversed_partial_tdm_hint(cfg.NUM_WARPS)
        gl.amd.cdna5.tdm.async_load_fused(
            [
                (
                    gl.amd.cdna5.tdm.update_tensor_descriptor(
                        w_desc, add_offsets=w_offsets, pred=pred, clamp_bounds=True
                    ),
                    w_buffer.index(buf),
                    W_HINT,
                ),
                (
                    gl.amd.cdna5.tdm.update_tensor_descriptor(
                        w_scale_desc,
                        add_offsets=w_scale_offsets,
                        pred=pred,
                        clamp_bounds=True,
                    ),
                    w_scale_buffer.index(buf),
                    W_SCALE_HINT,
                ),
            ],
            cache_modifier=cache_modifier,
        )
    else:
        gl.amd.cdna5.tdm.async_load(
            w_desc,
            w_offsets,
            w_buffer.index(buf),
            pred=pred,
            cache_modifier=cache_modifier,
        )
        if cfg.WITH_W_MX_SCALE:
            gl.amd.cdna5.tdm.async_load(
                w_scale_desc,
                w_scale_offsets,
                w_scale_buffer.index(buf),
                pred=pred,
                cache_modifier=cache_modifier,
            )


@gluon.jit
def _issue_x_loads(
    cfg: MoEConfig,
    x_desc,
    x_scale_desc,
    x_buffer,
    x_scale_buffer,
    gathered_m,
    load_idx,
    pred,
    ksteps=None,
):
    buf = load_idx % cfg.NUM_BUFFERS
    if ksteps is None:
        k_idx = load_idx
    else:
        k_idx = load_idx % ksteps
    BLOCK_K_PACKED_X: gl.constexpr = cfg.BLOCK_K // cfg.DIV_FACTOR_X
    if cfg.USE_GATHER:
        x_desc_k = gl.amd.cdna5.tdm.update_tensor_descriptor(
            x_desc,
            add_offsets=[0, k_idx * BLOCK_K_PACKED_X],
            pred=pred,
            clamp_bounds=True,
        )
        gl.amd.cdna5.tdm.async_gather(x_desc_k, gathered_m, x_buffer.index(buf))
    else:
        gl.amd.cdna5.tdm.async_load(
            x_desc, [0, k_idx * BLOCK_K_PACKED_X], x_buffer.index(buf), pred=pred
        )
    if cfg.WITH_X_MX_SCALE:
        if cfg.USE_GATHER:
            x_scale_desc_k = gl.amd.cdna5.tdm.update_tensor_descriptor(
                x_scale_desc,
                add_offsets=[0, k_idx * (cfg.BLOCK_K // cfg.SCALE_BLOCK)],
                pred=pred,
                clamp_bounds=True,
            )
            gl.amd.cdna5.tdm.async_gather(
                x_scale_desc_k, gathered_m, x_scale_buffer.index(buf)
            )
        else:
            gl.amd.cdna5.tdm.async_load(
                x_scale_desc,
                [0, k_idx * (cfg.BLOCK_K // cfg.SCALE_BLOCK)],
                x_scale_buffer.index(buf),
                pred=pred,
            )


@gluon.jit
def _decode_pipeline(pgm: MoEPipelinedProgram, K, W_CACHE_MODIFIER: gl.constexpr = ""):
    """Run the K loop after the prologue issued every weight load first.

    The prologue issues W(0..NB-2) and then X(0..NB-2); each loop iteration
    issues X then W for NB-1 steps ahead. Only the first NB-2 iterations see a
    different number of later TDM operations, so they are peeled with their
    own wait counts.
    """
    cfg = pgm.cfg
    NB: gl.constexpr = cfg.NUM_BUFFERS
    NX: gl.constexpr = 2 if cfg.WITH_X_MX_SCALE else 1
    # Partial TDM fuses each weight load with its scale load.
    FUSE_W: gl.constexpr = cfg.FUSE_X_W or cfg.FUSE_W_W_SCALE
    NW: gl.constexpr = 1 if FUSE_W or not cfg.WITH_W_MX_SCALE else 2
    LOADS: gl.constexpr = NX + NW

    accumulator = gl.zeros(
        (cfg.BLOCK_M, cfg.BLOCK_N), dtype=gl.float32, layout=cfg.acc_layout
    )
    loop_ub = gl.cdiv(K, cfg.BLOCK_K)
    gl.assume(loop_ub > 0)
    for i in gl.static_range(NB - 2):
        if i < loop_ub:
            pred = (i + NB - 1 < loop_ub).to(gl.int32)
            _issue_x_loads(
                cfg,
                pgm.x_desc,
                pgm.x_scale_desc,
                pgm.x_buffer,
                pgm.x_scale_buffer,
                pgm.gathered_m,
                i + NB - 1,
                pred,
            )
            _issue_w_loads(
                cfg,
                pgm.w_desc,
                pgm.w_scale_desc,
                pgm.w_buffer,
                pgm.w_scale_buffer,
                i + NB - 1,
                pred,
                cache_modifier=W_CACHE_MODIFIER,
            )
            gl.amd.cdna5.tdm.async_wait((NB - 2 - i) * NX + (i + 1) * LOADS)
            x, w, scale_x, scale_w = pgm.issue_local_loads(i)
            accumulator = pgm.wmma(x, scale_x, w, scale_w, accumulator)
    LOOP_START: gl.constexpr = NB - 2 if NB > 2 else 0
    for i in range(LOOP_START, loop_ub):
        pred = (i + NB - 1 < loop_ub).to(gl.int32)
        _issue_x_loads(
            cfg,
            pgm.x_desc,
            pgm.x_scale_desc,
            pgm.x_buffer,
            pgm.x_scale_buffer,
            pgm.gathered_m,
            i + NB - 1,
            pred,
        )
        _issue_w_loads(
            cfg,
            pgm.w_desc,
            pgm.w_scale_desc,
            pgm.w_buffer,
            pgm.w_scale_buffer,
            i + NB - 1,
            pred,
            cache_modifier=W_CACHE_MODIFIER,
        )
        gl.amd.cdna5.tdm.async_wait((NB - 1) * LOADS)
        x, w, scale_x, scale_w = pgm.issue_local_loads(i)
        accumulator = pgm.wmma(x, scale_x, w, scale_w, accumulator)
    return accumulator


@gluon.jit
def _store_decode_tile(
    acc,
    cfg: MoEConfig,
    n_tile,
    Y,
    stride_y_m,
    stride_y_n,
    YGlobalScale,
    XGlobalScale,
    B,
    stride_b_e,
    expt_id,
    N,
    yN,
    dst_rows,
    writeback_size,
    row_start,
    rows_left,
    DO_SWIGLU: gl.constexpr,
    SWIGLU_ALPHA: gl.constexpr,
    SWIGLU_LIMIT: gl.constexpr,
    SWIGLU_BETA: gl.constexpr,
    DO_SITU: gl.constexpr,
    SITU_BETA: gl.constexpr,
    SITU_LINEAR_BETA: gl.constexpr,
    ACTIVATION_REDUCTION_N: gl.constexpr,
    Y_CACHE_MODIFIER: gl.constexpr = "",
):
    """Finish one N tile of a multi-tile decode program with register stores.

    A TDM store would add an outstanding operation to the ring the next tile's
    loads are already using, which the ring's wait counts do not track.
    """
    BLOCK_M: gl.constexpr = cfg.BLOCK_M
    BLOCK_N: gl.constexpr = cfg.BLOCK_N
    OUT_BLOCK_N: gl.constexpr = BLOCK_N // ACTIVATION_REDUCTION_N
    if XGlobalScale is not None and not cfg.WITH_X_MX_SCALE:
        acc *= gl.load(XGlobalScale).to(gl.float32)
    if B is not None:
        BIAS_LAYOUT: gl.constexpr = get_blocked_layout(
            [BLOCK_N], B.dtype, cfg.NUM_WARPS, 1
        )
        offs_bias_n = BLOCK_N * n_tile + gl.arange(0, BLOCK_N, BIAS_LAYOUT)
        bias = gl.load(
            B + expt_id * stride_b_e + offs_bias_n, mask=offs_bias_n < N, other=0
        )
        bias = gl.convert_layout(bias, gl.SliceLayout(0, cfg.acc_layout))
        acc += bias[None, :].to(gl.float32)
    gl.static_assert(
        not (DO_SWIGLU and DO_SITU),
        "SwiGLU and SiTU cannot both be enabled",
    )
    if DO_SITU:
        out = _situ_gfx1250(acc, SITU_BETA, SITU_LINEAR_BETA)
    elif DO_SWIGLU:
        out = _swiglu_gfx1250(acc, SWIGLU_ALPHA, SWIGLU_LIMIT, SWIGLU_BETA)
    else:
        gl.static_assert(
            ACTIVATION_REDUCTION_N == 1,
            "Activation reduction must be 1 if no activation fn is provided",
        )
        out = acc
    if YGlobalScale is not None:
        out = out * (1.0 / gl.load(YGlobalScale).to(gl.float32))
    Y_LAYOUT: gl.constexpr = get_blocked_layout(
        [BLOCK_M, OUT_BLOCK_N], Y.dtype, cfg.NUM_WARPS
    )
    out = gl.convert_layout(out.to(Y.dtype.element_ty), Y_LAYOUT)
    offs_m = gl.arange(0, BLOCK_M, gl.SliceLayout(1, Y_LAYOUT))
    offs_n = OUT_BLOCK_N * n_tile + gl.arange(
        0, OUT_BLOCK_N, gl.SliceLayout(0, Y_LAYOUT)
    )
    if dst_rows is not None:
        rows = gl.convert_layout(dst_rows, gl.SliceLayout(1, Y_LAYOUT))
        row_mask = rows < writeback_size
    else:
        rows = row_start + offs_m
        row_mask = offs_m < rows_left
    gl.store(
        Y + rows.to(gl.int64)[:, None] * stride_y_m + offs_n[None, :] * stride_y_n,
        out,
        mask=row_mask[:, None] & (offs_n[None, :] < yN),
        cache_modifier=Y_CACHE_MODIFIER,
    )


@gluon.jit
def _reuse_x_step(
    pgm: MoEPipelinedProgram,
    acc,
    i: gl.constexpr,
    steps: gl.constexpr,
    W_CACHE_MODIFIER: gl.constexpr,
):
    # Three K steps fit the entire activation in the three ring slots.
    # Each W transfer loads the weights and their scales. Only W rotates.
    lead: gl.constexpr = pgm.w_buffer.shape[0] - 1
    cfg = pgm.cfg
    gl.static_assert(cfg.NUM_BUFFERS == 3)
    gl.static_assert(not cfg.FUSE_X_W and not cfg.FUSE_W_W_SCALE)
    gl.static_assert(not cfg.WITH_X_MX_SCALE and cfg.WITH_W_MX_SCALE)
    if i + lead < steps:
        _issue_w_loads(
            cfg,
            pgm.w_desc,
            pgm.w_scale_desc,
            pgm.w_buffer,
            pgm.w_scale_buffer,
            i + lead,
            1,
            3,
            cache_modifier=W_CACHE_MODIFIER,
        )
    # At step one, X2 also follows X1. Each later step waits for the
    # current W pair, leaving only the prefetched pairs outstanding.
    if i == 1:
        gl.amd.cdna5.tdm.async_wait(1 + 2 * lead)
    elif i + lead < steps:
        gl.amd.cdna5.tdm.async_wait(2 * lead)
    else:
        gl.amd.cdna5.tdm.async_wait(2 * (steps - 1 - i))
    x, w, scale_x, scale_w = pgm.issue_local_loads(i)
    return pgm.wmma(x, scale_x, w, scale_w, acc)


@gluon.jit(launch_metadata=_decode_launch_metadata)
def _matmul_decode(
    Y,
    stride_y_k,
    stride_y_z,
    stride_y_m,
    stride_y_n,
    YGlobalScale,
    YMxScale,
    stride_y_mx_m,
    XGlobalScale,
    X,
    stride_x_z,
    stride_x_m,
    stride_x_k,
    XMxScale,
    stride_x_mx_z,
    stride_x_mx_m,
    stride_x_mx_k,
    W,
    stride_w_e,
    stride_w_k,
    stride_w_n,
    W_TRANSPOSE: gl.constexpr,
    WMxScale,
    stride_w_mx_e,
    stride_w_mx_k,
    stride_w_mx_n,
    B,
    stride_b_e,  # Bias
    M,
    N,
    K,
    KW,  # shapes
    GatherIndx,
    WriteBackIndx,
    writeback_size,
    RAGGED_DIMENSION: gl.constexpr,  #
    XSliceSizes,
    XSliceOffs,
    XBlockOffs,
    XBlockSchedule,
    X_EXPECTED_SLICE_SIZE: gl.constexpr,
    X_SLICE_SIZES_DIVISIBILITY: gl.constexpr,  #
    WSliceSizes,
    WSliceOffs,
    WBlockOffs,
    WBlockSchedule,
    W_EXPECTED_SLICE_SIZE: gl.constexpr,
    _W_SLICE_SIZES_DIVISIBILITY: gl.constexpr,  #
    # true grid size
    batch_size,
    grid_m,
    grid_n,
    DO_SWIGLU: gl.constexpr,
    SWIGLU_ALPHA: gl.constexpr,
    SWIGLU_LIMIT: gl.constexpr,
    SWIGLU_BETA: gl.constexpr,
    DO_SITU: gl.constexpr,
    SITU_BETA: gl.constexpr,
    SITU_LINEAR_BETA: gl.constexpr,
    ACTIVATION_REDUCTION_N: gl.constexpr,
    # MoE config
    N_EXPTS_TOT: gl.constexpr,
    # optimization config
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,  #
    GROUP_M: gl.constexpr,
    XCD_SWIZZLE: gl.constexpr,
    SWIZZLE_MX_SCALE: gl.constexpr,
    EVEN_K: gl.constexpr,
    REUSE_X: gl.constexpr,
    INDEX_TYPE: gl.constexpr,
    UPCAST_INDICES: gl.constexpr = False,
    NUM_BUFFERS: gl.constexpr = 2,
    SCALE_BLOCK: gl.constexpr = 32,
    SCHEDULE: gl.constexpr = "baseline",
    PINGPONG: gl.constexpr = False,
    NUM_WARPS: gl.constexpr = 4,
    PARTIAL_TDM: gl.constexpr = False,
    N_TILES: gl.constexpr = 1,
    W_KPLANE_ROWS: gl.constexpr = 0,
    W_CACHE_MODIFIER: gl.constexpr = "",
    Y_CACHE_MODIFIER: gl.constexpr = "",
    EXTRA_W: gl.constexpr = False,
):
    gl.static_assert(not EXTRA_W or REUSE_X)
    # Decode is a small-M, M-ragged MoE GEMM with a fixed baseline schedule.
    gl.static_assert(
        RAGGED_DIMENSION == "M",
        "decode kernel only supports M-ragged MoE GEMMs",
    )
    gl.static_assert(
        SCHEDULE == "baseline",
        "decode kernel does not have schedule variants",
    )
    gl.static_assert(
        not PINGPONG,
        "decode kernel does not have a ping-pong variant",
    )
    gl.static_assert(
        _W_SLICE_SIZES_DIVISIBILITY is None,
        "decode kernel does not support K-ragged weights",
    )
    gl.static_assert(
        not PARTIAL_TDM or WMxScale is not None,
        "decode partial TDM fuses weight loads with their scale loads",
    )
    SPLIT_K: gl.constexpr = 1

    DTYPE_X: gl.constexpr = get_scaled_dot_format_string(X.dtype.element_ty)
    DTYPE_W: gl.constexpr = get_scaled_dot_format_string(W.dtype.element_ty)

    # Width of pointer arithmetic only; TDM row indices use INDEX_TYPE.
    address_index_type: gl.constexpr = gl.int64 if UPCAST_INDICES else gl.int32
    USE_GATHER: gl.constexpr = GatherIndx is not None

    SCALE_PRESHUFFLE: gl.constexpr = (
        SWIZZLE_MX_SCALE is not None and SWIZZLE_MX_SCALE != "STRIDED"
    )

    WITH_X_MX_SCALE: gl.constexpr = XMxScale is not None
    WITH_W_MX_SCALE: gl.constexpr = WMxScale is not None

    NUM_SUBTILES: gl.constexpr = (1, 1, 1)

    cfg = MoEConfig(
        BLOCK_M,
        BLOCK_N,
        BLOCK_K,
        DTYPE_X,
        DTYPE_W,
        SCALE_BLOCK=SCALE_BLOCK,
        NUM_BUFFERS=NUM_BUFFERS,
        W_TRANSPOSE=W_TRANSPOSE,
        WITH_X_MX_SCALE=WITH_X_MX_SCALE,
        WITH_W_MX_SCALE=WITH_W_MX_SCALE,
        SCALE_PRESHUFFLE=SCALE_PRESHUFFLE,
        index_type=INDEX_TYPE,
        PARTIAL_TDM=PARTIAL_TDM,
        NUM_SUBTILES=NUM_SUBTILES,
        EVEN_K=EVEN_K,
        USE_GATHER=USE_GATHER,
        NUM_WARPS=NUM_WARPS,
        W_KPLANE_ROWS=W_KPLANE_ROWS,
    )

    OUT_BLOCK_N: gl.constexpr = BLOCK_N // ACTIVATION_REDUCTION_N
    yN = N // ACTIVATION_REDUCTION_N

    pid = gl.program_id(0)
    # Map over the padded grid so the tile does not wait on the active block
    # count; padding blocks carry a -1 schedule entry and exit here.
    if REUSE_X and GROUP_M == 8 and XCD_SWIZZLE == 1:
        gl.static_assert(BLOCK_N == 128 and N_TILES == 4 and SPLIT_K == 1)
        # The reuse path covers 3584 columns with four 128-column tiles per
        # program. Each full group has eight M blocks and seven N blocks.
        # Keep the same mapping as _swizzle2d for the final partial group.
        base_m = pid // 56 * 8
        if base_m + 8 <= grid_m:
            pid_m = base_m + (pid & 7)
            pid_n = (pid // 8) % 7
        else:
            height = grid_m - base_m
            gl.assume(height >= 1)
            pid_m = base_m + pid % height
            pid_n = (pid % 56) // height
    else:
        _, pid_m, pid_n, _ = compute_pids(
            pid, grid_m, grid_n, grid_m * grid_n, XCD_SWIZZLE, GROUP_M, SPLIT_K
        )
    block_schedule = gl.load(XBlockSchedule + pid_m)
    if block_schedule == -1:
        return
    expt_id = block_schedule & 0x0000FFFF
    off_m = BLOCK_M * (block_schedule >> 16)

    expt_id, off_m = expt_id.to(address_index_type), off_m.to(address_index_type)
    pid_n = pid_n.to(address_index_type)

    # A program covers N_TILES consecutive N tiles; its loads walk their K
    # steps back to back so the ring never drains between tiles.
    n_tile0 = pid_n * N_TILES
    if N_TILES > 1:
        ksteps = gl.cdiv(K, BLOCK_K)
        num_loads = gl.minimum(gl.cdiv(N, BLOCK_N) - n_tile0, N_TILES) * ksteps
    else:
        ksteps = None

    # The weight tiles depend only on the expert, so start streaming them
    # before the row metadata and gather indices arrive.
    W_ptr = W + expt_id * stride_w_e
    w_offs = n_tile0 * BLOCK_N * stride_w_n
    if cfg.WITH_W_MX_SCALE:
        WMxScale_ptr = WMxScale + expt_id * stride_w_mx_e
        w_scale_offs = n_tile0 * cfg.BLOCK_N_PRESHUFFLED * stride_w_mx_n
    else:
        WMxScale_ptr = WMxScale
        w_scale_offs = 0
    w_desc, w_scale_desc = _create_w_descriptor(
        cfg,
        W_ptr,
        WMxScale_ptr,
        w_offs,
        w_scale_offs,
        # The weight descriptors start at this N tile, so their bounds must too.
        (N - n_tile0 * BLOCK_N).to(gl.int32),
        K,
        stride_w_k,
        stride_w_n,
        stride_w_mx_n,
        stride_w_mx_k,
    )
    w_buffer, w_scale_buffer = _allocate_w_buffers(cfg, w_desc, EXTRA_W)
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

    start_m = gl.load(XSliceOffs + expt_id).to(address_index_type)
    eM = gl.multiple_of(gl.load(XSliceSizes + expt_id), X_SLICE_SIZES_DIVISIBILITY)

    X_ptr = X
    if not cfg.USE_GATHER:
        X_ptr += start_m * stride_x_m
    if cfg.WITH_X_MX_SCALE:
        XMxScale_ptr = XMxScale
        if not cfg.USE_GATHER:
            XMxScale_ptr += start_m * stride_x_mx_m
    else:
        XMxScale_ptr = XMxScale

    descriptor_m = M
    if not cfg.USE_GATHER:
        # Rows left in this expert fit i32 even when the weight slab needs the
        # wide index type.
        descriptor_m = (eM - off_m).to(gl.int32)
    x_desc, x_scale_desc, gathered_m = _create_x_descriptor(
        cfg,
        X_ptr,
        XMxScale_ptr,
        off_m,
        descriptor_m,
        K,
        stride_x_m,
        stride_x_k,
        stride_x_mx_m,
        stride_x_mx_k,
        GatherIndx,
        start_m,
    )
    x_buffer, x_scale_buffer = _allocate_x_buffers(cfg, x_desc)
    for i in gl.static_range(NUM_BUFFERS - 1):
        if N_TILES > 1:
            _issue_x_loads(
                cfg,
                x_desc,
                x_scale_desc,
                x_buffer,
                x_scale_buffer,
                gathered_m,
                i,
                (i < num_loads).to(gl.int32),
                ksteps,
            )
        else:
            _issue_x_loads(
                cfg, x_desc, x_scale_desc, x_buffer, x_scale_buffer, gathered_m, i, 1
            )

    if WriteBackIndx is not None:
        # Fetch the scatter rows now; their latency hides behind the K loop.
        IDX_LAYOUT: gl.constexpr = _tdm_index_layout(BLOCK_M, cfg.NUM_WARPS)
        idx_offs = gl.arange(0, BLOCK_M, IDX_LAYOUT)
        idx_mask = (off_m + idx_offs < eM) & (
            start_m + off_m + idx_offs < writeback_size
        )
        dst_rows = gl.load(
            WriteBackIndx + start_m + off_m + idx_offs,
            mask=idx_mask,
            other=writeback_size,
        )
        dst_row_indices = dst_rows.to(cfg.index_type)
    else:
        dst_rows = None

    pgm = MoEPipelinedProgram(
        cfg,
        x_buffer,
        w_buffer,
        x_scale_buffer,
        w_scale_buffer,
        x_desc,
        w_desc,
        x_scale_desc,
        w_scale_desc,
        gathered_m,
        gl.to_tensor(0),
    )
    if N_TILES > 1:
        gl.static_assert(YMxScale is None, "multi-tile decode has no MXFP4 output")
        NB: gl.constexpr = NUM_BUFFERS
        NX: gl.constexpr = 2 if cfg.WITH_X_MX_SCALE else 1
        FUSE_W: gl.constexpr = cfg.FUSE_X_W or cfg.FUSE_W_W_SCALE
        NW: gl.constexpr = 1 if FUSE_W or not cfg.WITH_W_MX_SCALE else 2
        LOADS: gl.constexpr = NX + NW
        acc = gl.zeros((BLOCK_M, BLOCK_N), dtype=gl.float32, layout=cfg.acc_layout)
        # Same issue order and wait counts as _decode_pipeline, over the
        # flattened (tile, K step) loads.
        for i in gl.static_range(NB - 2):
            if i < num_loads:
                pred = (i + NB - 1 < num_loads).to(gl.int32)
                _issue_x_loads(
                    cfg,
                    x_desc,
                    x_scale_desc,
                    x_buffer,
                    x_scale_buffer,
                    gathered_m,
                    i + NB - 1,
                    pred,
                    ksteps,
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
                if EXTRA_W:
                    # W0 W1 X0 X1 X2 W2 W3. Once X0 is ready, X1, X2 and
                    # the two remaining weight/scale pairs can still be in flight.
                    _issue_w_loads(
                        cfg,
                        w_desc,
                        w_scale_desc,
                        w_buffer,
                        w_scale_buffer,
                        3,
                        (3 < num_loads).to(gl.int32),
                        3,
                        cache_modifier=W_CACHE_MODIFIER,
                    )
                    gl.amd.cdna5.tdm.async_wait(6)
                else:
                    gl.amd.cdna5.tdm.async_wait((NB - 2 - i) * NX + (i + 1) * LOADS)
                x, w, scale_x, scale_w = pgm.issue_local_loads(i)
                acc = pgm.wmma(x, scale_x, w, scale_w, acc)
                if i % ksteps == ksteps - 1:
                    _store_decode_tile(
                        acc,
                        cfg,
                        n_tile0 + i // ksteps,
                        Y,
                        stride_y_m,
                        stride_y_n,
                        YGlobalScale,
                        XGlobalScale,
                        B,
                        stride_b_e,
                        expt_id,
                        N,
                        yN,
                        dst_rows,
                        writeback_size,
                        start_m + off_m,
                        eM - off_m,
                        DO_SWIGLU,
                        SWIGLU_ALPHA,
                        SWIGLU_LIMIT,
                        SWIGLU_BETA,
                        DO_SITU,
                        SITU_BETA,
                        SITU_LINEAR_BETA,
                        ACTIVATION_REDUCTION_N,
                        Y_CACHE_MODIFIER,
                    )
                    acc = gl.zeros(
                        (BLOCK_M, BLOCK_N), dtype=gl.float32, layout=cfg.acc_layout
                    )
        if REUSE_X:
            gl.static_assert(N_TILES == 4 and BLOCK_K == 128)
            gl.static_assert(BLOCK_N == 128 and W_KPLANE_ROWS == 3584)
            for i in gl.static_range(1, 12):
                acc = _reuse_x_step(pgm, acc, i, 12, W_CACHE_MODIFIER)
                if i % 3 == 2:
                    _store_decode_tile(
                        acc,
                        cfg,
                        n_tile0 + i // 3,
                        Y,
                        stride_y_m,
                        stride_y_n,
                        YGlobalScale,
                        XGlobalScale,
                        B,
                        stride_b_e,
                        expt_id,
                        N,
                        yN,
                        dst_rows,
                        writeback_size,
                        start_m + off_m,
                        eM - off_m,
                        DO_SWIGLU,
                        SWIGLU_ALPHA,
                        SWIGLU_LIMIT,
                        SWIGLU_BETA,
                        DO_SITU,
                        SITU_BETA,
                        SITU_LINEAR_BETA,
                        ACTIVATION_REDUCTION_N,
                        Y_CACHE_MODIFIER,
                    )
                    acc = gl.zeros(
                        (BLOCK_M, BLOCK_N), dtype=gl.float32, layout=cfg.acc_layout
                    )
            return
        LOOP_START: gl.constexpr = NB - 2 if NB > 2 else 0
        for i in range(LOOP_START, num_loads):
            pred = (i + NB - 1 < num_loads).to(gl.int32)
            _issue_x_loads(
                cfg,
                x_desc,
                x_scale_desc,
                x_buffer,
                x_scale_buffer,
                gathered_m,
                i + NB - 1,
                pred,
                ksteps,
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
            acc = pgm.wmma(x, scale_x, w, scale_w, acc)
            if i % ksteps == ksteps - 1:
                _store_decode_tile(
                    acc,
                    cfg,
                    n_tile0 + i // ksteps,
                    Y,
                    stride_y_m,
                    stride_y_n,
                    YGlobalScale,
                    XGlobalScale,
                    B,
                    stride_b_e,
                    expt_id,
                    N,
                    yN,
                    dst_rows,
                    writeback_size,
                    start_m + off_m,
                    eM - off_m,
                    DO_SWIGLU,
                    SWIGLU_ALPHA,
                    SWIGLU_LIMIT,
                    SWIGLU_BETA,
                    DO_SITU,
                    SITU_BETA,
                    SITU_LINEAR_BETA,
                    ACTIVATION_REDUCTION_N,
                    Y_CACHE_MODIFIER,
                )
                acc = gl.zeros(
                    (BLOCK_M, BLOCK_N), dtype=gl.float32, layout=cfg.acc_layout
                )
        return
    acc = _decode_pipeline(pgm, K, W_CACHE_MODIFIER)
    Y_ptr = Y
    if XGlobalScale is not None and not cfg.WITH_X_MX_SCALE:
        acc *= gl.load(XGlobalScale).to(gl.float32)

    # bias
    b_dtype = B.dtype if B is not None else gl.float32
    BLOCKED_LAYOUT_BIAS: gl.constexpr = get_blocked_layout(
        [BLOCK_N], b_dtype, cfg.NUM_WARPS, 1
    )
    offs_bias_n = BLOCK_N * pid_n + gl.arange(0, BLOCK_N, BLOCKED_LAYOUT_BIAS)
    mask_bias_n = offs_bias_n < N
    if B is not None:
        BPtrs = B + expt_id * stride_b_e + offs_bias_n
        bias = gl.load(BPtrs, mask=mask_bias_n, other=0)
    else:
        bias = gl.full([BLOCK_N], 0, dtype=gl.float32, layout=BLOCKED_LAYOUT_BIAS)

    bias = gl.convert_layout(bias, gl.SliceLayout(0, cfg.acc_layout))
    acc += bias[None, :]

    gl.static_assert(
        not (DO_SWIGLU and DO_SITU),
        "SwiGLU and SiTU cannot both be enabled",
    )
    if DO_SITU:
        out = _situ_gfx1250(acc, SITU_BETA, SITU_LINEAR_BETA)
        gl.static_assert(
            out.shape[1] == OUT_BLOCK_N,
            f"Activation fn out.shape[1] ({out.shape[1]}) doesn't match computed OUT_BLOCK_N ({OUT_BLOCK_N})",
        )
    elif DO_SWIGLU:
        out = _swiglu_gfx1250(acc, SWIGLU_ALPHA, SWIGLU_LIMIT, SWIGLU_BETA)
        gl.static_assert(
            out.shape[1] == OUT_BLOCK_N,
            f"Activation fn out.shape[1] ({out.shape[1]}) doesn't match computed OUT_BLOCK_N ({OUT_BLOCK_N})",
        )
    else:
        out = acc
        gl.static_assert(
            ACTIVATION_REDUCTION_N == 1,
            "Activation reduction must be 1 if no activation fn is provided",
        )

    if YMxScale is not None:
        gl.static_assert(
            WriteBackIndx is None and YGlobalScale is None,
            "MXFP4 output supports neither scatter nor a global output scale",
        )
        store_mxfp4_tile_gfx1250(
            out,
            Y_ptr,
            stride_y_m,
            YMxScale,
            stride_y_mx_m,
            start_m + off_m,
            eM - off_m,
            OUT_BLOCK_N * pid_n,
            yN,
            cfg.NUM_WARPS,
        )
        return

    BLOCKED_LAYOUT_Y: gl.constexpr = get_blocked_layout(
        [BLOCK_M, OUT_BLOCK_N], Y.dtype, cfg.NUM_WARPS
    )
    if YGlobalScale is not None:
        out = out * (1.0 / gl.load(YGlobalScale).to(gl.float32))
    out = out.to(Y.dtype.element_ty)
    out = gl.convert_layout(out, BLOCKED_LAYOUT_Y)

    OUTPUT_SHARED_LAYOUT: gl.constexpr = gl.SwizzledSharedLayout(
        vec=1, per_phase=1, max_phase=1, order=[1, 0]
    )
    out_smem = gl.allocate_shared_memory(
        Y.dtype.element_ty, (BLOCK_M, OUT_BLOCK_N), OUTPUT_SHARED_LAYOUT
    )
    out_smem.store(out)

    if WriteBackIndx is not None:
        y_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
            base=Y_ptr,
            shape=(writeback_size, yN),
            strides=(stride_y_m, stride_y_n),
            block_shape=(BLOCK_M, OUT_BLOCK_N),
            layout=OUTPUT_SHARED_LAYOUT,
        )

        # TDM descriptor offsets do not support i64
        col_offset = OUT_BLOCK_N * _enforce_wave_uniform_i32(pid_n.to(gl.int32))
        y_desc_s = gl.amd.cdna5.tdm.update_tensor_descriptor(
            y_desc, add_offsets=[0, col_offset], clamp_bounds=True
        )
        gl.amd.cdna5.tdm.async_scatter(y_desc_s, dst_row_indices, out_smem)
        gl.amd.cdna5.tdm.async_wait(0)
    else:
        y_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
            base=Y_ptr + start_m * stride_y_m,
            shape=(eM, yN),
            strides=(stride_y_m, stride_y_n),
            block_shape=(BLOCK_M, OUT_BLOCK_N),
            layout=OUTPUT_SHARED_LAYOUT,
        )
        # TDM descriptor offsets do not support i64
        gl.amd.cdna5.tdm.async_store(
            y_desc,
            [off_m.to(gl.int32), (OUT_BLOCK_N * pid_n).to(gl.int32)],
            out_smem,
            cache_modifier=Y_CACHE_MODIFIER,
        )
        gl.amd.cdna5.tdm.async_wait(0)


@gluon.jit(do_not_specialize=["T"])
def _matmul_decode_routes(
    Y,
    stride_y_m,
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
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    N_TILES: gl.constexpr,
    W_KPLANE_ROWS: gl.constexpr,
    INDEX_TYPE: gl.constexpr,
    REUSE_X: gl.constexpr,
    NUM_WARPS: gl.constexpr = 4,
    W_CACHE_MODIFIER: gl.constexpr = "",
):
    """``_matmul_decode`` for the down GEMM of up to 16 tokens, taking each
    expert's rows from the top-k ids instead of a routing launch.

    X and Y are in route order (row ``t * TOPK + k`` is token t's k-th
    route). Program (route r, N tiles) takes the expert of route r and exits
    unless r is that expert's first route; its 16 rows are the tokens, each
    gathered from its route to the expert and written back to every route of
    that token to the expert. A row's math is the routed launch's, so every
    output row has the bits the routed down GEMM writes for that route.
    """
    gl.static_assert(TOPK <= 32)
    BLOCK_M: gl.constexpr = 16
    cfg = MoEConfig(
        BLOCK_M,
        BLOCK_N,
        BLOCK_K,
        get_scaled_dot_format_string(X.dtype.element_ty),
        get_scaled_dot_format_string(W.dtype.element_ty),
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
        USE_GATHER=True,
        NUM_WARPS=NUM_WARPS,
        W_KPLANE_ROWS=W_KPLANE_ROWS,
    )
    rows_total = T * TOPK
    grid_n: gl.constexpr = ((N + BLOCK_N - 1) // BLOCK_N + N_TILES - 1) // N_TILES
    pid = gl.program_id(0)
    route = pid // grid_n
    pid_n = pid - route * grid_n

    ROUTE_LAYOUT: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
    routes = gl.arange(0, BLOCK_M * TOPK, ROUTE_LAYOUT)
    ids = gl.load(TopkIds + routes, mask=routes < rows_total, other=-1)
    expt_id = gl.load(TopkIds + route)
    earlier = gl.max(((routes < route) & (ids == expt_id)).to(gl.int32), axis=0)
    if (earlier != 0) | (expt_id < 0) | (expt_id >= N_EXPTS_TOT):
        return
    expt_id = expt_id.to(gl.int64)

    n_tile0 = pid_n * N_TILES
    if N_TILES > 1:
        ksteps = gl.cdiv(K, BLOCK_K)
        num_loads = gl.minimum(gl.cdiv(N, BLOCK_N) - n_tile0, N_TILES) * ksteps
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

    # Row t of the tile is token t, read from its first route to the expert;
    # tokens that did not select it read one row past X (zeros).
    MATCH_LAYOUT: gl.constexpr = gl.BlockedLayout(
        [1, 1], [32 // TOPK, TOPK], [NUM_WARPS, 1], [1, 0]
    )
    tokens = gl.arange(0, BLOCK_M, gl.SliceLayout(1, MATCH_LAYOUT))
    slots = gl.arange(0, TOPK, gl.SliceLayout(0, MATCH_LAYOUT))
    if REUSE_X:
        # The paired down tiles already read every route to find the first
        # owner. Keep those masked IDs in registers for the per-token match.
        token_ids = gl.convert_layout(gl.reshape(ids, [BLOCK_M, TOPK]), MATCH_LAYOUT)
    else:
        token_ids = gl.load(
            TopkIds + tokens[:, None] * TOPK + slots[None, :],
            mask=(tokens < T)[:, None],
            other=-1,
        )
    match = token_ids == expt_id.to(gl.int32)
    first_slot = gl.min(gl.where(match, slots[None, :], TOPK), axis=1)
    repeats = gl.max(gl.sum(match.to(gl.int32), axis=1), axis=0)
    first_route = gl.where(first_slot < TOPK, tokens * TOPK + first_slot, rows_total)
    IDX_LAYOUT: gl.constexpr = _tdm_index_layout(BLOCK_M, cfg.NUM_WARPS)
    gathered_m = gl.convert_layout(first_route, IDX_LAYOUT).to(cfg.index_type)
    x_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
        base=X,
        shape=(rows_total, K // cfg.DIV_FACTOR_X),
        strides=(stride_x_m, 1),
        block_shape=(BLOCK_M, BLOCK_K // cfg.DIV_FACTOR_X),
        layout=cfg.shared_layout_x,
    )
    x_buffer, x_scale_buffer = _allocate_x_buffers(cfg, x_desc)
    for i in gl.static_range(NUM_BUFFERS - 1):
        if N_TILES > 1:
            _issue_x_loads(
                cfg,
                x_desc,
                gl.constexpr(0),
                x_buffer,
                x_scale_buffer,
                gathered_m,
                i,
                (i < num_loads).to(gl.int32),
                ksteps,
            )
        else:
            _issue_x_loads(
                cfg, x_desc, gl.constexpr(0), x_buffer, x_scale_buffer, gathered_m, i, 1
            )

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
            1, get_blocked_layout([BLOCK_M, BLOCK_N], Y.dtype, cfg.NUM_WARPS)
        )
        dst_rows = gl.convert_layout(first_route, DST_LAYOUT)
        NB: gl.constexpr = NUM_BUFFERS
        # X, W and the W scales are separate TDM ops.
        LOADS: gl.constexpr = 3
        acc = gl.zeros((BLOCK_M, BLOCK_N), dtype=gl.float32, layout=cfg.acc_layout)
        for i in gl.static_range(NB - 2):
            if i < num_loads:
                pred = (i + NB - 1 < num_loads).to(gl.int32)
                _issue_x_loads(
                    cfg,
                    x_desc,
                    gl.constexpr(0),
                    x_buffer,
                    x_scale_buffer,
                    gathered_m,
                    i + NB - 1,
                    pred,
                    ksteps,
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
        if REUSE_X:
            gl.static_assert(NUM_BUFFERS == 3 and K == 3 * BLOCK_K)
            gl.static_assert(N_TILES == 2 and N % (2 * BLOCK_N) == 0)
            for i in gl.static_range(1, 6):
                acc = _reuse_x_step(pgm, acc, i, 6, W_CACHE_MODIFIER)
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
            return
        LOOP_START: gl.constexpr = NB - 2 if NB > 2 else 0
        for i in range(LOOP_START, num_loads):
            pred = (i + NB - 1 < num_loads).to(gl.int32)
            _issue_x_loads(
                cfg,
                x_desc,
                gl.constexpr(0),
                x_buffer,
                x_scale_buffer,
                gathered_m,
                i + NB - 1,
                pred,
                ksteps,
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
        return
    acc = _decode_pipeline(pgm, K, W_CACHE_MODIFIER)
    if XGlobalScale is not None:
        acc *= gl.load(XGlobalScale).to(gl.float32)
    BLOCKED_LAYOUT_BIAS: gl.constexpr = get_blocked_layout(
        [BLOCK_N], gl.float32 if B is None else B.dtype, cfg.NUM_WARPS, 1
    )
    offs_bias_n = BLOCK_N * pid_n + gl.arange(0, BLOCK_N, BLOCKED_LAYOUT_BIAS)
    if B is not None:
        bias = gl.load(
            B + expt_id * stride_b_e + offs_bias_n, mask=offs_bias_n < N, other=0
        )
    else:
        bias = gl.full([BLOCK_N], 0, dtype=gl.float32, layout=BLOCKED_LAYOUT_BIAS)
    bias = gl.convert_layout(bias, gl.SliceLayout(0, cfg.acc_layout))
    acc += bias[None, :]
    BLOCKED_LAYOUT_Y: gl.constexpr = get_blocked_layout(
        [BLOCK_M, BLOCK_N], Y.dtype, cfg.NUM_WARPS
    )
    out = gl.convert_layout(acc.to(Y.dtype.element_ty), BLOCKED_LAYOUT_Y)
    OUTPUT_SHARED_LAYOUT: gl.constexpr = gl.SwizzledSharedLayout(
        vec=1, per_phase=1, max_phase=1, order=[1, 0]
    )
    out_smem = gl.allocate_shared_memory(
        Y.dtype.element_ty, (BLOCK_M, BLOCK_N), OUTPUT_SHARED_LAYOUT
    )
    out_smem.store(out)
    y_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
        base=Y,
        shape=(rows_total, N),
        strides=(stride_y_m, 1),
        block_shape=(BLOCK_M, BLOCK_N),
        layout=OUTPUT_SHARED_LAYOUT,
    )
    y_desc = gl.amd.cdna5.tdm.update_tensor_descriptor(
        y_desc,
        add_offsets=[0, BLOCK_N * _enforce_wave_uniform_i32(pid_n.to(gl.int32))],
        clamp_bounds=True,
    )
    gl.amd.cdna5.tdm.async_scatter(y_desc, gathered_m, out_smem)
    gl.amd.cdna5.tdm.async_wait(0)
    if repeats > 1:
        # A token that selected the expert in more than one slot.
        for other in range(TOPK):
            again = gl.max(
                gl.where(slots[None, :] == other, match.to(gl.int32), 0), axis=1
            )
            again_route = gl.where(
                (again != 0) & (first_slot != other), tokens * TOPK + other, rows_total
            )
            gl.amd.cdna5.tdm.async_scatter(
                y_desc,
                gl.convert_layout(again_route, IDX_LAYOUT).to(cfg.index_type),
                out_smem,
            )
            gl.amd.cdna5.tdm.async_wait(0)


@gluon.jit
def _store_route_tile(
    acc,
    cfg: MoEConfig,
    n_tile,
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
    TOPK: gl.constexpr,
):
    """``_store_decode_tile`` of a down tile to the routes of its tokens;
    returns a zeroed accumulator for the next tile."""
    _store_decode_tile(
        acc,
        cfg,
        n_tile,
        Y,
        stride_y_m,
        1,
        None,
        XGlobalScale,
        B,
        stride_b_e,
        expt_id,
        N,
        N,
        dst_rows,
        rows_total,
        0,
        0,
        False,
        0.0,
        0.0,
        0.0,
        False,
        0.0,
        0.0,
        1,
    )
    if repeats > 1:
        tokens = gl.arange(0, cfg.BLOCK_M, gl.SliceLayout(1, match.type.layout))
        first_slot = gl.min(gl.where(match, slots[None, :], TOPK), axis=1)
        for other in range(TOPK):
            again = gl.max(
                gl.where(slots[None, :] == other, match.to(gl.int32), 0), axis=1
            )
            again_route = gl.where(
                (again != 0) & (first_slot != other), tokens * TOPK + other, rows_total
            )
            _store_decode_tile(
                acc,
                cfg,
                n_tile,
                Y,
                stride_y_m,
                1,
                None,
                XGlobalScale,
                B,
                stride_b_e,
                expt_id,
                N,
                N,
                gl.convert_layout(again_route, dst_rows.type.layout),
                rows_total,
                0,
                0,
                False,
                0.0,
                0.0,
                0.0,
                False,
                0.0,
                0.0,
                1,
            )
    return gl.zeros((cfg.BLOCK_M, cfg.BLOCK_N), dtype=gl.float32, layout=cfg.acc_layout)
