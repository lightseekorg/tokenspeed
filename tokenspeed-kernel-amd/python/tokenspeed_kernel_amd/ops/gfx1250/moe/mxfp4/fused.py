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

import math
from dataclasses import dataclass
from typing import Any, Optional

import torch
from tokenspeed_kernel_amd._triton import (
    aggregate,
    gl,
    gluon,
    tl,
    triton,
)
from tokenspeed_kernel_amd.ops.gfx1250.moe._common import (
    FP4,
    FnSpecs,
    FusedActivation,
    RaggedTensorMetadata,
    Storage,
    Tensor,
    make_ragged_tensor_metadata,
    swiglu_fn,
    wrap_torch_tensor,
)
from tokenspeed_kernel_amd.ops.gfx1250.moe.mxfp4._common import (
    MoEConfig,
    MoEPipelinedProgram,
    MoEProgramBase,
    _enforce_wave_uniform_i32,
    _situ_gfx1250,
    _swiglu_gfx1250,
    _xcd_swizzle,
    composition,
    compute_offsets,
    compute_pids,
    create_descriptor,
    get_blocked_layout,
    get_scaled_dot_format_string,
    get_tdm_gather_scatter_idx_layout,
    ragged_metadata_fields,
)
from tokenspeed_kernel_amd.ops.gfx1250.moe.mxfp4.decode import (
    _matmul_decode,
    _matmul_decode_routes,
    decode_tile_config,
)
from tokenspeed_kernel_amd.ops.gfx1250.moe.mxfp4.quantize import (
    _SCALE_ROW_ALIGN,
    MXFP4_BLOCK,
    empty_mxfp4_activation_scale,
    launch_triton_quantize_mxfp4_activation_gfx1250,
    quantize_fp8_rows_tile_gfx1250,
    quantize_mxfp4_rows_tile_gfx1250,
    store_mxfp4_tile_gfx1250,
)


@dataclass
class PrecisionConfig:
    """Minimal precision config accepted by the gfx1250 MoE wrapper."""

    a_mx_scale: torch.Tensor | Tensor | None = None
    b_mx_scale: torch.Tensor | Tensor | None = None
    out_dtype: torch.dtype | None = None


@dataclass
class _OptFlags:
    block_m: int
    block_n: int
    block_k: int
    group_m: int = 8
    xcd_swizzle: int = 1
    split_k: int = 1


@dataclass(frozen=True)
class _NamedScaleLayout:
    name: str


@composition
@aggregate
class MoESliceKProgram:
    base: MoEProgramBase

    cfg: MoEConfig
    x_buffer: gl.shared_memory_descriptor
    w_buffer: gl.shared_memory_descriptor
    x_scale_buffer: gl.shared_memory_descriptor | gl.constexpr
    w_scale_buffer: gl.shared_memory_descriptor | gl.constexpr

    x_desc: gl.amd.cdna5.tdm.tensor_descriptor
    w_desc: gl.amd.cdna5.tdm.tensor_descriptor
    x_scale_desc: gl.amd.cdna5.tdm.tensor_descriptor | gl.constexpr
    w_scale_desc: gl.amd.cdna5.tdm.tensor_descriptor | gl.constexpr

    gathered_m: gl.tensor | gl.constexpr
    off_k_x: gl.tensor

    @gluon.constexpr_function
    def __init__(
        self,
        cfg: MoEConfig,
        x_buffer,
        w_buffer,
        x_scale_buffer,
        w_scale_buffer,
        x_desc,
        w_desc,
        x_scale_desc,
        w_scale_desc,
        gathered_m,
        off_k_x,
    ):
        self.cfg = cfg
        self.x_buffer = x_buffer
        self.w_buffer = w_buffer
        self.x_scale_buffer = x_scale_buffer if cfg.WITH_X_MX_SCALE else gl.constexpr(0)
        self.w_scale_buffer = w_scale_buffer if cfg.WITH_W_MX_SCALE else gl.constexpr(0)
        self.x_desc = x_desc
        self.w_desc = w_desc
        self.x_scale_desc = x_scale_desc if cfg.WITH_X_MX_SCALE else gl.constexpr(0)
        self.w_scale_desc = w_scale_desc if cfg.WITH_W_MX_SCALE else gl.constexpr(0)
        self.gathered_m = gathered_m
        self.off_k_x = off_k_x

        self.base = MoEProgramBase()

    @gluon.jit
    def initialize(
        cfg: MoEConfig, x_desc, w_desc, x_scale_desc, w_scale_desc, gathered_m, off_k_x
    ):
        NUM_BUFFERS: gl.constexpr = cfg.NUM_BUFFERS
        BLOCK_K_PACKED_X: gl.constexpr = cfg.BLOCK_K // cfg.DIV_FACTOR_X
        BLOCK_K_PACKED_W: gl.constexpr = cfg.BLOCK_K // cfg.DIV_FACTOR_W

        x_buffer = gl.allocate_shared_memory(
            x_desc.dtype,
            shape=[NUM_BUFFERS, cfg.BLOCK_M, BLOCK_K_PACKED_X],
            layout=cfg.shared_layout_x,
        )
        w_buffer = gl.allocate_shared_memory(
            w_desc.dtype,
            shape=(
                [NUM_BUFFERS, cfg.BLOCK_N, BLOCK_K_PACKED_W]
                if cfg.W_TRANSPOSE
                else [NUM_BUFFERS, BLOCK_K_PACKED_W, cfg.BLOCK_N]
            ),
            layout=cfg.shared_layout_w,
        )

        if cfg.WITH_X_MX_SCALE:
            x_scale_buffer = gl.allocate_shared_memory(
                gl.uint8,
                shape=[NUM_BUFFERS, cfg.BLOCK_M, cfg.BLOCK_K // cfg.SCALE_BLOCK],
                layout=cfg.shared_layout_x_scale,
            )
        else:
            x_scale_buffer = gl.constexpr(0)

        if cfg.WITH_W_MX_SCALE:
            w_scale_buffer = gl.allocate_shared_memory(
                gl.uint8,
                shape=[
                    NUM_BUFFERS,
                    cfg.BLOCK_N_PRESHUFFLED,
                    cfg.BLOCK_K_SCALE_PRESHUFFLED,
                ],
                layout=cfg.shared_layout_w_scale,
            )
        else:
            w_scale_buffer = gl.constexpr(0)

        return MoESliceKProgram(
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
            off_k_x,
        )

    @gluon.jit
    def issue_subtile_local_loads(self, wmma_idx, subtile_start_idx: gl.constexpr):
        cfg = self.cfg
        NUM_SUBTILES_K: gl.constexpr = cfg.NUM_SUBTILES[2]
        SUBTILE_LEN: gl.constexpr = cfg.BLOCK_K // NUM_SUBTILES_K
        BLOCK_K_SCALE: gl.constexpr = cfg.BLOCK_K // cfg.SCALE_BLOCK
        SUBTILE_LEN_SCALE: gl.constexpr = SUBTILE_LEN // cfg.SCALE_BLOCK
        subtile_start: gl.constexpr = subtile_start_idx * SUBTILE_LEN

        x = (
            self.x_buffer.index(wmma_idx % cfg.NUM_BUFFERS)
            .slice(
                subtile_start // cfg.DIV_FACTOR_X, SUBTILE_LEN // cfg.DIV_FACTOR_X, 1
            )
            .load(layout=cfg.dot_layout_x)
        )

        if cfg.W_TRANSPOSE:
            w = (
                self.w_buffer.index(wmma_idx % cfg.NUM_BUFFERS)
                .slice(
                    subtile_start // cfg.DIV_FACTOR_W,
                    SUBTILE_LEN // cfg.DIV_FACTOR_W,
                    1,
                )
                .permute([1, 0])
                .load(layout=cfg.dot_layout_w)
            )
        else:
            w = (
                self.w_buffer.index(wmma_idx % cfg.NUM_BUFFERS)
                .slice(
                    subtile_start // cfg.DIV_FACTOR_W,
                    SUBTILE_LEN // cfg.DIV_FACTOR_W,
                    0,
                )
                .load(layout=cfg.dot_layout_w)
            )

        if cfg.WITH_X_MX_SCALE:
            x_scale_buffer_slice = self.x_scale_buffer.index(wmma_idx % cfg.NUM_BUFFERS)
            x_scale_buffer_slice = x_scale_buffer_slice.slice(
                subtile_start // cfg.SCALE_BLOCK, SUBTILE_LEN_SCALE, 1
            )
            scale_x = x_scale_buffer_slice.load(layout=cfg.layout_x_scale)
        else:
            scale_x = 0
            scale_x = scale_x.to(gl.uint8)

        if cfg.WITH_W_MX_SCALE:
            w_scale_buffer_slice = self.w_scale_buffer.index(wmma_idx % cfg.NUM_BUFFERS)
            if cfg.SCALE_PRESHUFFLE:
                w_scale_buffer_slice = (
                    w_scale_buffer_slice.reshape(
                        (
                            cfg.BLOCK_N_PRESHUFFLED,
                            BLOCK_K_SCALE // cfg.SCALE_KWIDTH,
                            cfg.PRESHUFFLE_FACTOR // 4,
                            4,
                            cfg.SCALE_KWIDTH,
                        )
                    )
                    .permute((0, 3, 2, 1, 4))
                    .reshape((cfg.BLOCK_N, BLOCK_K_SCALE))
                )
            w_scale_buffer_slice = w_scale_buffer_slice.slice(
                subtile_start // cfg.SCALE_BLOCK, SUBTILE_LEN_SCALE, 1
            )
            scale_w = w_scale_buffer_slice.load(layout=cfg.layout_w_scale)
        else:
            scale_w = 0
            scale_w = scale_w.to(gl.uint8)

        return x, w, scale_x, scale_w

    @gluon.jit
    def pipeline(self, loop_k):
        cfg = self.cfg
        load_idx = 0
        wmma_idx = 0

        # prologue
        # iter 0
        load_idx = self.issue_global_loads(load_idx)

        # iter 1
        load_idx = self.issue_global_loads(load_idx)
        self.async_wait(cfg.NUM_BUFFERS - 1)

        # iter 0
        x0, w0, scale_x0, scale_w0 = self.issue_subtile_local_loads(wmma_idx, 0)

        accumulator = gl.zeros(
            (cfg.BLOCK_M, cfg.BLOCK_N), dtype=gl.float32, layout=cfg.acc_layout
        )
        loop_ub = gl.cdiv(loop_k, cfg.BLOCK_K) - 1
        for _ in range(0, loop_ub - 1):
            # iter i
            accumulator = self.wmma(x0, scale_x0, w0, scale_w0, accumulator)
            # iter i
            x1, w1, scale_x1, scale_w1 = self.issue_subtile_local_loads(wmma_idx, 1)
            wmma_idx += 1
            # iter i + 2
            load_idx = self.issue_global_loads(load_idx)
            # iter i
            accumulator = self.wmma(x1, scale_x1, w1, scale_w1, accumulator)
            # iter i + 1
            self.async_wait(cfg.NUM_BUFFERS - 1)
            x0, w0, scale_x0, scale_w0 = self.issue_subtile_local_loads(wmma_idx, 0)

        # epilogue
        accumulator = self.wmma(x0, scale_x0, w0, scale_w0, accumulator)
        x1, w1, scale_x1, scale_w1 = self.issue_subtile_local_loads(wmma_idx, 1)
        wmma_idx += 1
        accumulator = self.wmma(x1, scale_x1, w1, scale_w1, accumulator)

        self.async_wait(0)
        x0, w0, scale_x0, scale_w0 = self.issue_subtile_local_loads(wmma_idx, 0)
        accumulator = self.wmma(x0, scale_x0, w0, scale_w0, accumulator)
        x1, w1, scale_x1, scale_w1 = self.issue_subtile_local_loads(wmma_idx, 1)
        wmma_idx += 1
        accumulator = self.wmma(x1, scale_x1, w1, scale_w1, accumulator)

        return accumulator

    @gluon.jit
    def warp_pipeline(self, loop_k):
        cfg = self.cfg
        load_idx = 0
        wmma_idx = 0
        gl.static_assert(cfg.NUM_BUFFERS == 3)

        # prologue
        for _ in gl.static_range(cfg.NUM_BUFFERS - 1):
            load_idx = self.issue_global_loads(load_idx)

        accumulator = gl.zeros(
            (cfg.BLOCK_M, cfg.BLOCK_N), dtype=gl.float32, layout=cfg.acc_layout
        )
        loop_ub = gl.cdiv(loop_k, cfg.BLOCK_K) - (cfg.NUM_BUFFERS - 1)
        gl.assume(loop_ub >= 0)
        self.async_wait(cfg.NUM_BUFFERS - 2)
        for _ in range(0, loop_ub):
            with gl.amd.warp_pipeline_stage("lds0", priority=1):
                x0, w0, scale_x0, scale_w0 = self.issue_subtile_local_loads(wmma_idx, 0)

            self.async_wait(cfg.NUM_BUFFERS - 3)
            with gl.amd.warp_pipeline_stage("tdm+wmma+lds1", priority=0):
                load_idx = self.issue_global_loads(load_idx)
                accumulator = self.wmma(x0, scale_x0, w0, scale_w0, accumulator)
                x1, w1, scale_x1, scale_w1 = self.issue_subtile_local_loads(wmma_idx, 1)
                wmma_idx += 1
                accumulator = self.wmma(x1, scale_x1, w1, scale_w1, accumulator)

        # epilogue
        for i in gl.static_range(cfg.NUM_BUFFERS - 1):
            self.async_wait(cfg.NUM_BUFFERS - 1 - i)
            x0, w0, scale_x0, scale_w0 = self.issue_subtile_local_loads(wmma_idx, 0)
            accumulator = self.wmma(x0, scale_x0, w0, scale_w0, accumulator)
            x1, w1, scale_x1, scale_w1 = self.issue_subtile_local_loads(wmma_idx, 1)
            accumulator = self.wmma(x1, scale_x1, w1, scale_w1, accumulator)
            wmma_idx += 1

        return accumulator


@composition
@aggregate
class MoESliceNKProgram:
    base: MoEProgramBase

    cfg: MoEConfig
    x_buffer: gl.shared_memory_descriptor
    w_buffer: gl.shared_memory_descriptor
    x_scale_buffer: gl.shared_memory_descriptor | gl.constexpr
    w_scale_buffer: gl.shared_memory_descriptor | gl.constexpr

    x_desc: gl.amd.cdna5.tdm.tensor_descriptor
    w_desc: gl.amd.cdna5.tdm.tensor_descriptor
    x_scale_desc: gl.amd.cdna5.tdm.tensor_descriptor | gl.constexpr
    w_scale_desc: gl.amd.cdna5.tdm.tensor_descriptor | gl.constexpr

    gathered_m: gl.tensor | gl.constexpr
    off_k_x: gl.tensor

    @gluon.constexpr_function
    def __init__(
        self,
        cfg: MoEConfig,
        x_buffer,
        w_buffer,
        x_scale_buffer,
        w_scale_buffer,
        x_desc,
        w_desc,
        x_scale_desc,
        w_scale_desc,
        gathered_m,
        off_k_x,
    ):
        self.cfg = cfg
        self.x_buffer = x_buffer
        self.w_buffer = w_buffer
        self.x_scale_buffer = x_scale_buffer if cfg.WITH_X_MX_SCALE else gl.constexpr(0)
        self.w_scale_buffer = w_scale_buffer if cfg.WITH_W_MX_SCALE else gl.constexpr(0)
        self.x_desc = x_desc
        self.w_desc = w_desc
        self.x_scale_desc = x_scale_desc if cfg.WITH_X_MX_SCALE else gl.constexpr(0)
        self.w_scale_desc = w_scale_desc if cfg.WITH_W_MX_SCALE else gl.constexpr(0)
        self.gathered_m = gathered_m
        self.off_k_x = off_k_x

        self.base = MoEProgramBase()

    @gluon.jit
    def initialize(
        cfg: MoEConfig, x_desc, w_desc, x_scale_desc, w_scale_desc, gathered_m, off_k_x
    ):
        NUM_BUFFERS: gl.constexpr = cfg.NUM_BUFFERS
        BLOCK_K_PACKED_X: gl.constexpr = cfg.BLOCK_K // cfg.DIV_FACTOR_X
        BLOCK_K_PACKED_W: gl.constexpr = cfg.BLOCK_K // cfg.DIV_FACTOR_W

        x_buffer = gl.allocate_shared_memory(
            x_desc.dtype,
            shape=[NUM_BUFFERS, cfg.BLOCK_M, BLOCK_K_PACKED_X],
            layout=cfg.shared_layout_x,
        )
        w_buffer = gl.allocate_shared_memory(
            w_desc.dtype,
            shape=(
                [NUM_BUFFERS, cfg.BLOCK_N, BLOCK_K_PACKED_W]
                if cfg.W_TRANSPOSE
                else [NUM_BUFFERS, BLOCK_K_PACKED_W, cfg.BLOCK_N]
            ),
            layout=cfg.shared_layout_w,
        )

        if cfg.WITH_X_MX_SCALE:
            x_scale_buffer = gl.allocate_shared_memory(
                gl.uint8,
                shape=[NUM_BUFFERS, cfg.BLOCK_M, cfg.BLOCK_K // cfg.SCALE_BLOCK],
                layout=cfg.shared_layout_x_scale,
            )
        else:
            x_scale_buffer = gl.constexpr(0)

        if cfg.WITH_W_MX_SCALE:
            w_scale_buffer = gl.allocate_shared_memory(
                gl.uint8,
                shape=[
                    NUM_BUFFERS,
                    cfg.BLOCK_N_PRESHUFFLED,
                    cfg.BLOCK_K_SCALE_PRESHUFFLED,
                ],
                layout=cfg.shared_layout_w_scale,
            )
        else:
            w_scale_buffer = gl.constexpr(0)

        return MoESliceNKProgram(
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
            off_k_x,
        )

    @gluon.jit
    def issue_global_load_x(self, load_idx, pred=1):
        cfg = self.cfg
        BLOCK_K_PACKED_X: gl.constexpr = cfg.BLOCK_K // cfg.DIV_FACTOR_X
        BLOCK_K_SCALE: gl.constexpr = cfg.BLOCK_K // cfg.SCALE_BLOCK

        if cfg.USE_GATHER:
            col_offset_x = self.off_k_x + load_idx * BLOCK_K_PACKED_X
            x_desc_k = gl.amd.cdna5.tdm.update_tensor_descriptor(
                self.x_desc, add_offsets=[0, col_offset_x], pred=pred, clamp_bounds=True
            )
            gl.amd.cdna5.tdm.async_gather(
                x_desc_k,
                self.gathered_m,
                self.x_buffer.index(load_idx % cfg.NUM_BUFFERS),
            )
        else:
            gl.amd.cdna5.tdm.async_load(
                self.x_desc,
                [0, load_idx * BLOCK_K_PACKED_X],
                self.x_buffer.index(load_idx % cfg.NUM_BUFFERS),
                pred=pred,
            )

        if cfg.WITH_X_MX_SCALE:
            if cfg.USE_GATHER:
                col_offset_x_scale = (
                    self.off_k_x * cfg.DIV_FACTOR_X // cfg.SCALE_BLOCK
                    + load_idx * BLOCK_K_SCALE
                )
                x_scale_desc_k = gl.amd.cdna5.tdm.update_tensor_descriptor(
                    self.x_scale_desc,
                    add_offsets=[0, col_offset_x_scale],
                    pred=pred,
                    clamp_bounds=True,
                )
                gl.amd.cdna5.tdm.async_gather(
                    x_scale_desc_k,
                    self.gathered_m,
                    self.x_scale_buffer.index(load_idx % cfg.NUM_BUFFERS),
                )
            else:
                gl.amd.cdna5.tdm.async_load(
                    self.x_scale_desc,
                    [0, load_idx * BLOCK_K_SCALE],
                    self.x_scale_buffer.index(load_idx % cfg.NUM_BUFFERS),
                    pred=pred,
                )
        return load_idx + 1

    @gluon.jit
    def issue_global_load_w(self, load_idx, pred=1):
        cfg = self.cfg
        BLOCK_K_PACKED_W: gl.constexpr = cfg.BLOCK_K // cfg.DIV_FACTOR_W

        if cfg.W_TRANSPOSE:
            gl.amd.cdna5.tdm.async_load(
                self.w_desc,
                [0, load_idx * BLOCK_K_PACKED_W],
                self.w_buffer.index(load_idx % cfg.NUM_BUFFERS),
                pred=pred,
            )
        else:
            gl.amd.cdna5.tdm.async_load(
                self.w_desc,
                [load_idx * BLOCK_K_PACKED_W, 0],
                self.w_buffer.index(load_idx % cfg.NUM_BUFFERS),
                pred=pred,
            )

        if cfg.WITH_W_MX_SCALE:
            gl.amd.cdna5.tdm.async_load(
                self.w_scale_desc,
                [0, load_idx * cfg.BLOCK_K_SCALE_PRESHUFFLED],
                self.w_scale_buffer.index(load_idx % cfg.NUM_BUFFERS),
                pred=pred,
            )
        return load_idx + 1

    @gluon.jit
    def issue_local_load_x(self, wmma_idx, subtile_start_idx: gl.constexpr):
        cfg = self.cfg
        NUM_SUBTILES_K: gl.constexpr = cfg.NUM_SUBTILES[2]
        SUBTILE_LEN: gl.constexpr = cfg.BLOCK_K // NUM_SUBTILES_K
        subtile_start: gl.constexpr = subtile_start_idx * SUBTILE_LEN

        x = (
            self.x_buffer.index(wmma_idx % cfg.NUM_BUFFERS)
            .slice(
                subtile_start // cfg.DIV_FACTOR_X, SUBTILE_LEN // cfg.DIV_FACTOR_X, 1
            )
            .load(layout=cfg.dot_layout_x)
        )

        if cfg.WITH_X_MX_SCALE:
            x_scale_buffer_slice = self.x_scale_buffer.index(wmma_idx % cfg.NUM_BUFFERS)
            x_scale_buffer_slice = x_scale_buffer_slice.slice(
                subtile_start // cfg.SCALE_BLOCK, SUBTILE_LEN // cfg.SCALE_BLOCK, 1
            )
            scale_x = x_scale_buffer_slice.load(layout=cfg.layout_x_scale)
        else:
            scale_x = 0
            scale_x = scale_x.to(gl.uint8)
        return x, scale_x

    @gluon.jit
    def issue_local_load_w(
        self,
        wmma_idx,
        subtile_start_idx_k: gl.constexpr,
        subtile_start_idx_n: gl.constexpr,
    ):
        cfg = self.cfg
        NUM_SUBTILES_N: gl.constexpr = cfg.NUM_SUBTILES[1]
        NUM_SUBTILES_K: gl.constexpr = cfg.NUM_SUBTILES[2]
        SUBTILE_LEN_K: gl.constexpr = cfg.BLOCK_K // NUM_SUBTILES_K
        SUBTILE_LEN_N: gl.constexpr = cfg.BLOCK_N // NUM_SUBTILES_N
        BLOCK_K_SCALE: gl.constexpr = cfg.BLOCK_K // cfg.SCALE_BLOCK
        subtile_start_k: gl.constexpr = subtile_start_idx_k * SUBTILE_LEN_K
        subtile_start_n: gl.constexpr = subtile_start_idx_n * SUBTILE_LEN_N

        if cfg.W_TRANSPOSE:
            w = (
                self.w_buffer.index(wmma_idx % cfg.NUM_BUFFERS)
                .slice(subtile_start_n, SUBTILE_LEN_N, 0)
                .slice(
                    subtile_start_k // cfg.DIV_FACTOR_W,
                    SUBTILE_LEN_K // cfg.DIV_FACTOR_W,
                    1,
                )
                .permute([1, 0])
                .load(layout=cfg.dot_layout_w)
            )
        else:
            w = (
                self.w_buffer.index(wmma_idx % cfg.NUM_BUFFERS)
                .slice(
                    subtile_start_k // cfg.DIV_FACTOR_W,
                    SUBTILE_LEN_K // cfg.DIV_FACTOR_W,
                    0,
                )
                .slice(subtile_start_n, SUBTILE_LEN_N, 1)
                .load(layout=cfg.dot_layout_w)
            )

        w_scale_buffer_slice = self.w_scale_buffer.index(wmma_idx % cfg.NUM_BUFFERS)
        if cfg.SCALE_PRESHUFFLE:
            w_scale_buffer_slice = (
                w_scale_buffer_slice.reshape(
                    (
                        cfg.BLOCK_N_PRESHUFFLED,
                        BLOCK_K_SCALE // cfg.SCALE_KWIDTH,
                        cfg.PRESHUFFLE_FACTOR // 4,
                        4,
                        cfg.SCALE_KWIDTH,
                    )
                )
                .permute((0, 3, 2, 1, 4))
                .reshape((cfg.BLOCK_N, BLOCK_K_SCALE))
            )
        w_scale_buffer_slice = w_scale_buffer_slice.slice(
            subtile_start_n, SUBTILE_LEN_N, 0
        ).slice(subtile_start_k // cfg.SCALE_BLOCK, SUBTILE_LEN_K // cfg.SCALE_BLOCK, 1)
        scale_w = w_scale_buffer_slice.load(layout=cfg.layout_w_scale)
        return w, scale_w

    @gluon.jit
    def pipeline(self, loop_k):
        cfg = self.cfg
        load_x_idx = 0
        load_w_idx = 0
        wmma_idx = 0

        # prologue: iter 0
        load_x_idx = self.issue_global_load_x(load_x_idx)
        load_w_idx = self.issue_global_load_w(load_w_idx)

        self.async_wait(0)
        x0, scale_x0 = self.issue_local_load_x(wmma_idx, 0)
        w00, scale_w00 = self.issue_local_load_w(wmma_idx, 0, 0)

        NUM_SUBTILES_M: gl.constexpr = cfg.NUM_SUBTILES[0]
        NUM_SUBTILES_N: gl.constexpr = cfg.NUM_SUBTILES[1]
        c0 = gl.zeros(
            (cfg.BLOCK_M // NUM_SUBTILES_M, cfg.BLOCK_N // NUM_SUBTILES_N),
            dtype=gl.float32,
            layout=cfg.acc_layout,
        )
        c1 = gl.zeros(
            (cfg.BLOCK_M // NUM_SUBTILES_M, cfg.BLOCK_N // NUM_SUBTILES_N),
            dtype=gl.float32,
            layout=cfg.acc_layout,
        )

        loop_ub = gl.cdiv(loop_k, cfg.BLOCK_K)
        epilogue_lb = loop_ub - (cfg.NUM_BUFFERS - 1)
        gl.assume(loop_ub > 0)

        for i in range(0, loop_ub):
            pred = i - epilogue_lb
            pred = (pred >> 31) & 1

            # iter i + 1
            load_x_idx = self.issue_global_load_x(load_x_idx, pred=pred)
            load_w_idx = self.issue_global_load_w(load_w_idx, pred=pred)

            # iter i
            c0 = self.wmma(x0, scale_x0, w00, scale_w00, c0)
            w01, scale_w01 = self.issue_local_load_w(wmma_idx, 0, 1)

            c1 = self.wmma(x0, scale_x0, w01, scale_w01, c1)
            x1, scale_x1 = self.issue_local_load_x(wmma_idx, 1)
            w10, scale_w10 = self.issue_local_load_w(wmma_idx, 1, 0)

            c0 = self.wmma(x1, scale_x1, w10, scale_w10, c0)
            w11, scale_w11 = self.issue_local_load_w(wmma_idx, 1, 1)

            wmma_idx += 1
            c1 = self.wmma(x1, scale_x1, w11, scale_w11, c1)

            # iter i + 1
            self.async_wait(0)
            x0, scale_x0 = self.issue_local_load_x(wmma_idx, 0)
            w00, scale_w00 = self.issue_local_load_w(wmma_idx, 0, 0)

        accumulator = gl.join(c0, c1)
        accumulator = accumulator.permute(0, 2, 1).reshape((cfg.BLOCK_M, cfg.BLOCK_N))
        accumulator = gl.convert_layout(
            accumulator, cfg.acc_layout, assert_trivial=True
        )

        return accumulator


def _matmul_launch_metadata(grid, kernel, args):
    """Report the routed GEMM's work and modeled traffic to Proton.

    ``bytes`` counts each operand once: the routed activation rows, every
    expert's packed weights and scales, and the output rows. Re-reads of an
    activation or weight tile by other tiles are left to the cache and not
    counted.
    """
    m, n, k = args["M"], args["N"], args["K"]
    x, w, y = args["X"], args["W"], args["Y"]
    # Packed MXFP4 holds two values per byte.
    x_bytes = m * k * x.element_size() // (2 if x.dtype == torch.uint8 else 1)
    w_bytes = w.numel() * w.element_size()
    if args["WMxScale"] is not None:
        w_values = w.numel() * (2 if w.dtype == torch.uint8 else 1)
        w_bytes += w_values // args["SCALE_BLOCK"]
    y_values = m * (n // args["ACTIVATION_REDUCTION_N"])
    if args["YMxScale"] is None:
        y_bytes = y_values * y.element_size()
    else:
        y_bytes = y_values // 2 + y_values // args["SCALE_BLOCK"]
    return {
        "name": f"{kernel.name} [M={m}, N={n}, K={k}]",
        "flops8": 2 * m * n * k,
        "bytes": x_bytes + w_bytes + y_bytes,
    }


@gluon.jit(launch_metadata=_matmul_launch_metadata)
def _matmul(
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
    INDEX_TYPE: gl.constexpr,
    HALF_TAIL: gl.constexpr,
    UPCAST_INDICES: gl.constexpr = False,
    NUM_BUFFERS: gl.constexpr = 2,
    SCALE_BLOCK: gl.constexpr = 32,
    SCHEDULE: gl.constexpr = "baseline",
    PINGPONG: gl.constexpr = False,
    NUM_WARPS: gl.constexpr = 4,
    PARTIAL_TDM: gl.constexpr = False,
    W_KPLANE_ROWS: gl.constexpr = 0,
    W_CACHE_MODIFIER: gl.constexpr = "",
    GATHER_SHIFT: gl.constexpr = 0,
    DRAIN_THREE_TILES: gl.constexpr = False,
):
    gl.static_assert(RAGGED_DIMENSION is None or RAGGED_DIMENSION == "M")
    gl.static_assert(
        not W_KPLANE_ROWS or (SCHEDULE == "baseline" and not PINGPONG),
        "K-plane weights use the baseline schedule",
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

    if SCHEDULE == "sliceNK":
        NUM_SUBTILES: gl.constexpr = (1, 2, 2)
    elif SCHEDULE == "sliceK":
        NUM_SUBTILES: gl.constexpr = (1, 1, 2)
    else:
        gl.static_assert(SCHEDULE == "baseline")
        NUM_SUBTILES: gl.constexpr = (1, 1, 1)

    PACKED_BLOCK_K_W: gl.constexpr = BLOCK_K // (2 if DTYPE_W == "e2m1" else 1)

    if _W_SLICE_SIZES_DIVISIBILITY is None:
        W_SLICE_SIZES_DIVISIBILITY: gl.constexpr = 1
    else:
        if PACKED_BLOCK_K_W > BLOCK_K:
            W_SLICE_SIZES_DIVISIBILITY: gl.constexpr = _W_SLICE_SIZES_DIVISIBILITY * (
                PACKED_BLOCK_K_W // BLOCK_K
            )
        else:
            W_SLICE_SIZES_DIVISIBILITY: gl.constexpr = _W_SLICE_SIZES_DIVISIBILITY // (
                BLOCK_K // PACKED_BLOCK_K_W
            )

    OUT_BLOCK_N: gl.constexpr = BLOCK_N // ACTIVATION_REDUCTION_N
    yN = N // ACTIVATION_REDUCTION_N

    pid = gl.program_id(0)
    if RAGGED_DIMENSION == "M":
        padding_m = grid_m - gl.load(XBlockOffs + N_EXPTS_TOT)
    else:
        padding_m: gl.constexpr = 0

    unpadded_m = grid_m - padding_m
    gl.assume(unpadded_m >= 0)
    total_actual_tiles = batch_size * unpadded_m * grid_n * SPLIT_K

    if padding_m > 0 and pid >= total_actual_tiles:
        return

    pid_s, pid_m, pid_n, pid_k = compute_pids(
        pid, unpadded_m, grid_n, total_actual_tiles, XCD_SWIZZLE, GROUP_M, SPLIT_K
    )

    expt_id, start_z, start_z_out, start_m, _, off_m, off_k_x, off_k_w = (
        compute_offsets(
            pid_s,
            pid_m,
            pid_k,
            XBlockSchedule,
            XSliceOffs,
            XBlockOffs,
            X_SLICE_SIZES_DIVISIBILITY,
            WBlockSchedule,
            WSliceOffs,
            W_SLICE_SIZES_DIVISIBILITY,
            RAGGED_DIMENSION,
            BLOCK_M,
            BLOCK_K,
            PACKED_BLOCK_K_W,
            SPLIT_K,
        )
    )
    if X_SLICE_SIZES_DIVISIBILITY is not None:
        off_k_x = off_k_x // X_SLICE_SIZES_DIVISIBILITY * X_SLICE_SIZES_DIVISIBILITY
    if W_SLICE_SIZES_DIVISIBILITY is not None:
        off_k_w = off_k_w // W_SLICE_SIZES_DIVISIBILITY * W_SLICE_SIZES_DIVISIBILITY

    if RAGGED_DIMENSION == "M":
        eM = gl.multiple_of(gl.load(XSliceSizes + expt_id), X_SLICE_SIZES_DIVISIBILITY)
    else:
        eM = M

    # The route schedule always uses BLOCK_M. The shorter tile starts at
    # the same row and covers every remaining row of this expert. Keep the
    # choice uniform across the program and leave the K reduction intact.
    gl.static_assert(not HALF_TAIL or (BLOCK_M == 64 and RAGGED_DIMENSION == "M"))
    for tile_m in gl.static_range(32 if HALF_TAIL else BLOCK_M, BLOCK_M + 1, 32):
        if tile_m == BLOCK_M or eM - off_m <= tile_m:
            cfg = MoEConfig(
                tile_m,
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
                W_CACHE_MODIFIER=W_CACHE_MODIFIER,
            )

            expt_id, off_m = expt_id.to(address_index_type), off_m.to(
                address_index_type
            )
            start_m, start_z = start_m.to(address_index_type), start_z.to(
                address_index_type
            )
            pid_n, pid_k = pid_n.to(address_index_type), pid_k.to(address_index_type)

            X_ptr = X + start_z * stride_x_z
            if not cfg.USE_GATHER:
                X_ptr += start_m * stride_x_m

            W_ptr = W + expt_id * stride_w_e
            w_offs = pid_n * BLOCK_N * stride_w_n

            if cfg.WITH_X_MX_SCALE:
                XMxScale_ptr = XMxScale + start_z.to(address_index_type) * stride_x_mx_z
                if not cfg.USE_GATHER:
                    XMxScale_ptr += start_m * stride_x_mx_m
            else:
                XMxScale_ptr = XMxScale

            if cfg.WITH_W_MX_SCALE:
                WMxScale_ptr = WMxScale + expt_id * stride_w_mx_e
                w_scale_offs = pid_n * cfg.BLOCK_N_PRESHUFFLED * stride_w_mx_n
            else:
                WMxScale_ptr = WMxScale
                w_scale_offs = 0

            descriptor_m = M
            if not cfg.USE_GATHER:
                # Rows left in this expert fit i32 even when the weight slab needs the
                # wide index type.
                descriptor_m = (eM - off_m).to(gl.int32)
            # The weight descriptors start at this N tile, so their bounds must too.
            descriptor_n = (N - pid_n * BLOCK_N).to(gl.int32)
            x_desc, w_desc, x_scale_desc, w_scale_desc, gathered_m = create_descriptor(
                cfg,
                X_ptr,
                W_ptr,
                XMxScale_ptr,
                WMxScale_ptr,
                off_m,
                off_k_x,
                w_offs,
                w_scale_offs,
                descriptor_m,
                descriptor_n,
                K,
                stride_x_m,
                stride_x_k,
                stride_w_k,
                stride_w_n,
                stride_x_mx_m,
                stride_x_mx_k,
                stride_w_mx_n,
                stride_w_mx_k,
                GatherIndx,
                start_m,
                GATHER_SHIFT,
            )

            Y_ptr = Y + start_z_out.to(address_index_type) * stride_y_z

            if SCHEDULE == "sliceNK":
                pgm = MoESliceNKProgram.initialize(
                    cfg,
                    x_desc,
                    w_desc,
                    x_scale_desc,
                    w_scale_desc,
                    gathered_m,
                    off_k_x // cfg.DIV_FACTOR_X,
                )
            elif SCHEDULE == "sliceK":
                pgm = MoESliceKProgram.initialize(
                    cfg,
                    x_desc,
                    w_desc,
                    x_scale_desc,
                    w_scale_desc,
                    gathered_m,
                    off_k_x // cfg.DIV_FACTOR_X,
                )
            else:
                pgm = MoEPipelinedProgram.initialize(
                    cfg,
                    x_desc,
                    w_desc,
                    x_scale_desc,
                    w_scale_desc,
                    gathered_m,
                    off_k_x // cfg.DIV_FACTOR_X,
                )

            if WriteBackIndx is not None:
                # Fetch the scatter rows while the K loop can hide their latency.
                IDX_BASE_LAYOUT: gl.constexpr = get_tdm_gather_scatter_idx_layout(
                    tile_m, cfg.NUM_WARPS
                )
                IDX_LAYOUT: gl.constexpr = gl.SliceLayout(0, IDX_BASE_LAYOUT)

                idx_offs = gl.arange(0, tile_m, IDX_LAYOUT)
                idx_mask = (off_m + idx_offs < eM) & (
                    start_m + off_m + idx_offs < writeback_size
                )
                dst_row_indices = gl.load(
                    WriteBackIndx + start_m + off_m + idx_offs,
                    mask=idx_mask,
                    other=writeback_size,
                ).to(cfg.index_type)

            loop_k = K - off_k_x
            if PINGPONG:
                acc = pgm.warp_pipeline(loop_k)
            else:
                if DRAIN_THREE_TILES:
                    gl.static_assert(
                        BLOCK_K == 128 and BLOCK_N == 256 and BLOCK_M == 64
                    )
                    gl.static_assert(
                        NUM_BUFFERS == 3 and SCHEDULE == "baseline" and not PARTIAL_TDM
                    )
                    gl.static_assert(N_EXPTS_TOT == 896 and GatherIndx is None)
                    # All three K tiles fit in flight. Drain them in order without
                    # issuing two more predicated-off transfers at the tail.
                    cursor = 0
                    for q in gl.static_range(3):
                        cursor = pgm.issue_global_loads(cursor)
                    acc = gl.zeros(
                        (cfg.BLOCK_M, cfg.BLOCK_N),
                        dtype=gl.float32,
                        layout=cfg.acc_layout,
                    )
                    for q in gl.static_range(3):
                        pgm.async_wait(2 - q)
                        tile_x, tile_w, sx, sw = pgm.issue_local_loads(q)
                        acc = pgm.wmma(tile_x, sx, tile_w, sw, acc)
                else:
                    acc = pgm.pipeline(loop_k)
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
                if pid_k == 0:
                    bias = gl.load(BPtrs, mask=mask_bias_n, other=0)
                else:
                    bias = gl.full(
                        [BLOCK_N], 0, dtype=gl.float32, layout=BLOCKED_LAYOUT_BIAS
                    )
            else:
                bias = gl.full(
                    [BLOCK_N], 0, dtype=gl.float32, layout=BLOCKED_LAYOUT_BIAS
                )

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

            if YGlobalScale is not None:
                out = out * (1.0 / gl.load(YGlobalScale).to(gl.float32))
            out = out.to(Y.dtype.element_ty)
            # K-plane tiles can stage the result directly from the accumulator layout.
            # Converting to a blocked layout adds an LDS round trip and barriers.
            if not W_KPLANE_ROWS:
                BLOCKED_LAYOUT_Y: gl.constexpr = get_blocked_layout(
                    [tile_m, OUT_BLOCK_N], Y.dtype, cfg.NUM_WARPS
                )
                out = gl.convert_layout(out, BLOCKED_LAYOUT_Y)

            OUTPUT_SHARED_LAYOUT: gl.constexpr = (
                gl.PaddedSharedLayout.with_identity_for(
                    [[OUT_BLOCK_N, 4]], [tile_m, OUT_BLOCK_N], [1, 0]
                )
            )
            out_smem = gl.allocate_shared_memory(
                Y.dtype.element_ty, (tile_m, OUT_BLOCK_N), OUTPUT_SHARED_LAYOUT
            )
            out_smem.store(out)

            if WriteBackIndx is not None:
                y_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
                    base=Y_ptr,
                    shape=(writeback_size, yN),
                    strides=(stride_y_m, stride_y_n),
                    block_shape=(tile_m, OUT_BLOCK_N),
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
                    block_shape=(tile_m, OUT_BLOCK_N),
                    layout=OUTPUT_SHARED_LAYOUT,
                )
                # TDM descriptor offsets do not support i64
                gl.amd.cdna5.tdm.async_store(
                    y_desc,
                    [off_m.to(gl.int32), (OUT_BLOCK_N * pid_n).to(gl.int32)],
                    out_smem,
                )
                gl.amd.cdna5.tdm.async_wait(0)
            return


def _can_overflow_int32(tensor: Any) -> bool:
    if tensor is None:
        return False
    data = tensor.storage.data if isinstance(tensor, Tensor) else tensor
    shape = data.shape
    strides = data.stride()
    offset = 0
    for dim, stride in zip(shape, strides):
        offset += (dim - 1) * stride
    return offset > (1 << 31) - 1


def should_upcast_indices(*args: Any) -> bool:
    return any(_can_overflow_int32(arg) for arg in args if arg is not None)


def _canonicalize_storage(storage: Storage, out_ndim: int):
    assert out_ndim >= storage.data.ndim
    new_shape = [1] * (out_ndim - storage.data.ndim) + list(storage.data.shape)
    new_stride = [0] * (out_ndim - storage.data.ndim) + list(storage.data.stride())
    data = storage.data.as_strided(new_shape, new_stride)
    return Storage(data, storage.layout)


def _as_tensor(
    obj: torch.Tensor | Tensor | None, *, dtype: Any | None = None
) -> Tensor | None:
    if obj is None or isinstance(obj, Tensor):
        return obj
    return wrap_torch_tensor(obj, dtype=dtype)


def _mark_scale_preshuffled(scale: Tensor | None, enabled: bool) -> Tensor | None:
    if scale is not None and enabled:
        scale.storage.layout = _NamedScaleLayout("GFX1250_SCALE")
    return scale


def _as_scalar_scale(
    scale: torch.Tensor | float | None,
    name: str,
    device: torch.device,
) -> torch.Tensor | None:
    """Normalize a scalar scale argument to a one-element fp32 device tensor."""
    if scale is None:
        return None
    if isinstance(scale, torch.Tensor):
        if scale.numel() != 1:
            raise ValueError(f"{name} must be scalar")
        return scale.to(device=device, dtype=torch.float32).contiguous()
    return torch.tensor([float(scale)], device=device, dtype=torch.float32)


def _activation_config(fused_activation: FusedActivation | None):
    if fused_activation is None:
        return False, 0.0, 0.0, 0.0, False, 0.0, 0.0, 1
    specs = fused_activation.specs
    if specs.name == FnSpecs.default().name:
        return False, 0.0, 0.0, 0.0, False, 0.0, 0.0, 1
    if specs.name == "situ":
        if len(fused_activation.fn_args) < 2:
            raise ValueError("SiTU activation requires beta and linear_beta")
        situ_beta = float(fused_activation.fn_args[0])
        situ_linear_beta = float(fused_activation.fn_args[1])
        if situ_beta <= 0.0 or situ_linear_beta <= 0.0:
            raise ValueError("SiTU beta and linear_beta must be positive")
        return (
            False,
            0.0,
            0.0,
            0.0,
            True,
            situ_beta,
            situ_linear_beta,
            int(specs.reduction_n),
        )
    if specs.name != "swiglu":
        raise NotImplementedError(
            "gfx1250 MoE only supports no activation, SwiGLU, or SiTU, "
            f"got {specs.name!r}"
        )
    if len(fused_activation.fn_args) < 2:
        raise ValueError("SwiGLU activation requires at least alpha and limit")
    alpha = float(fused_activation.fn_args[0])
    limit = float(fused_activation.fn_args[1])
    beta = (
        float(fused_activation.fn_args[2])
        if len(fused_activation.fn_args) >= 3
        else 1.0
    )
    return True, alpha, limit, beta, False, 0.0, 0.0, int(specs.reduction_n)


def _validate_schedule(
    *,
    schedule: str,
    pingpong: bool,
    num_buffers: int,
    block_n: int,
    block_k: int,
    num_warps: int,
) -> None:
    if schedule not in ("baseline", "sliceK", "sliceNK"):
        raise ValueError(
            f"schedule must be 'baseline', 'sliceK', or 'sliceNK', got {schedule!r}"
        )
    if schedule == "sliceNK":
        if block_k < 256 or block_n < 256:
            raise ValueError("sliceNK requires block_k >= 256 and block_n >= 256")
        if pingpong or num_buffers != 2:
            raise ValueError("sliceNK supports only num_buffers=2 and pingpong=False")
    if schedule == "sliceK":
        if block_k < 256:
            raise ValueError("sliceK requires block_k >= 256")
        if num_buffers not in (2, 3):
            raise ValueError("sliceK supports only num_buffers 2 or 3")
    if pingpong:
        if num_warps != 8:
            raise ValueError("pingpong requires num_warps=8")
        if schedule not in ("baseline", "sliceK"):
            raise ValueError("pingpong supports only baseline and sliceK schedules")
        if num_buffers != 3:
            raise ValueError("pingpong requires num_buffers=3")


def _resolve_block_m(
    decode: bool,
    m: int,
    num_experts: int | None,
) -> int:
    """Use stage defaults for prefill and expert occupancy for decode."""
    if not decode:
        return 64
    rows_per_expert = max(1, m // num_experts)
    return max(16, min(triton.next_power_of_2(rows_per_expert), 128))


# TDM zero-extends 16-bit indices when packing them (TDMUtility.cpp), so gl.int16
# names the width only and the field spans the full unsigned range.
_UINT16_MAX = (1 << 16) - 1


def select_tdm_index_width_bits(
    *,
    gather_input_rows: int | None,
    scatter_writeback_rows: int | None,
) -> int:
    """Return the narrowest TDM index width, in bits, that fits every index.
    Both directions share one index field, so the width must hold the largest
    value either emits.

    The two largest values differ by one. A gather emits row ordinals, so its
    largest is ``gather_input_rows - 1``. A scatter's masked-off lanes emit
    ``scatter_writeback_rows`` itself, one row past the last.
    """
    if gather_input_rows is None and scatter_writeback_rows is None:
        return 32
    if gather_input_rows is not None and gather_input_rows - 1 > _UINT16_MAX:
        return 32
    if scatter_writeback_rows is not None and scatter_writeback_rows > _UINT16_MAX:
        return 32
    return 16


def get_tdm_index_type(
    a: Tensor,
    gather_indx: torch.Tensor | None,
    scatter_indx: torch.Tensor | None,
) -> gl.dtype:
    """Pick the TDM gather/scatter index type for this launch."""
    gather_input_rows = None if gather_indx is None else int(a.shape_max[-2])
    scatter_writeback_rows = (
        None if scatter_indx is None else int(scatter_indx.shape[0])
    )
    width_bits = select_tdm_index_width_bits(
        gather_input_rows=gather_input_rows,
        scatter_writeback_rows=scatter_writeback_rows,
    )
    return gl.int16 if width_bits == 16 else gl.int32


def matmul(
    a,
    b,
    bias,
    a_ragged_metadata: RaggedTensorMetadata | None = None,
    b_ragged_metadata: RaggedTensorMetadata | None = None,
    gather_indx: torch.Tensor | None = None,
    scatter_indx: torch.Tensor | None = None,
    precision_config: PrecisionConfig | None = None,
    fused_activation: FusedActivation | None = None,
    *,
    x_global_scale: torch.Tensor | float | None = None,
    y_global_scale: torch.Tensor | float | None = None,
    y_mx_scale: torch.Tensor | None = None,
    num_buffers: int = 2,
    scale_block: int = 32,
    block_m: int,
    block_n: int = 128,
    block_k: int = 256,
    group_m: int = 8,
    xcd_swizzle: int = 1,
    w_transpose: bool = True,
    scale_preshuffle: bool | None = None,
    schedule: str = "baseline",
    pingpong: bool = False,
    num_warps: int = 4,
    decode: bool = False,
    partial_tdm: bool,
    n_tiles: int = 1,
):
    """Run the gfx1250 Gluon MoE matmul kernel.

    Args:
        a: Dense or expert-routed activation tensor. FP8 tensors should use a
            torch float8 dtype; MXFP4 tensors should use packed ``torch.uint8``.
        b: Expert weight tensor in ``(E, K_packed, N)`` or dense ``(K_packed, N)``
            layout. Packed MXFP4 weights use ``torch.uint8`` storage.
        bias: Optional expert bias tensor with shape ``(E, N)`` or ``(N,)``.
        a_ragged_metadata: Expert-row metadata for routed dispatch/combine.
        b_ragged_metadata: Reserved for K-ragged weights; currently unsupported.
        gather_indx: Optional source row indices for dispatch.
        scatter_indx: Optional destination row indices for combine writeback.
        precision_config: MX scale/output dtype configuration.
        x_global_scale: Optional scalar activation dequantization scale.
        y_global_scale: Optional scalar scale the result is divided by before
            it is cast to the output dtype. Combined with an FP8 ``out_dtype``
            this quantizes the result in the epilogue, so a chained matmul can
            consume it without a separate quantize pass.
        y_mx_scale: Optional uint8 ``(rows, N_out // 32)`` buffer. When given,
            the result is written as packed MXFP4 (``N_out // 2`` bytes per
            row) with its e8m0 block scales here, quantized from the FP32
            result with the math of
            ``launch_triton_quantize_mxfp4_activation_gfx1250``.
        fused_activation: Optional SwiGLU or SiTU activation descriptor.
        block_m: Concrete row tile resolved by the caller.
        decode: Select the small-M, M-ragged decode kernel.
        partial_tdm: Split each TDM descriptor load across half the warps so a
            pair of operand loads issues as one fused TDM operation. Requires
            4 or 8 warps. The decode kernel pairs each weight load with its
            scale load instead, and requires weight scales.

    Returns:
        ``(output, kernel)`` where ``kernel`` is the Triton/Gluon launch object.
    """
    if b_ragged_metadata is not None:
        raise NotImplementedError(
            "gfx1250 MoE matmul does not support K-ragged weights"
        )
    if decode:
        schedule = "baseline"
        pingpong = False
    _validate_schedule(
        schedule=schedule,
        pingpong=pingpong,
        num_buffers=num_buffers,
        block_n=block_n,
        block_k=block_k,
        num_warps=num_warps,
    )
    if partial_tdm and num_warps not in (4, 8):
        raise ValueError(f"partial_tdm requires 4 or 8 warps, got {num_warps}")

    if precision_config is None:
        precision_config = PrecisionConfig()
    fused_activation = fused_activation or FusedActivation(FnSpecs.default(), tuple())
    (
        do_swiglu,
        swiglu_alpha,
        swiglu_limit,
        swiglu_beta,
        do_situ,
        situ_beta,
        situ_linear_beta,
        activation_reduction_n,
    ) = _activation_config(fused_activation)

    a_torch = a.storage.data if isinstance(a, Tensor) else a
    b_torch = b.storage.data if isinstance(b, Tensor) else b
    # Set by kplane_mxfp4_weight_gfx1250 on weights stored one K step per plane.
    kplane_rows = int(getattr(b_torch, "kplane_rows", 0))
    is_input_batched = a_torch.ndim == 3
    has_scatter = scatter_indx is not None
    is_a_ragged = a_ragged_metadata is not None
    ragged_dimension = "M" if is_a_ragged else None
    if decode and is_input_batched:
        raise ValueError("decode kernel does not support dense-batched matmul")

    M = int(a_torch.shape[-2] if gather_indx is None else gather_indx.shape[0])
    K = int(a_torch.shape[-1])
    K_W, N = map(int, b_torch.shape[-2:])
    if a_torch.dtype == torch.uint8:
        K *= 2
    if b_torch.dtype == torch.uint8:
        K_W *= 2
    if K != K_W:
        raise ValueError(f"K mismatch: activation K={K} vs weight K={K_W}")

    out_dtype = precision_config.out_dtype or (
        a_torch.dtype if a_torch.dtype.is_floating_point else torch.bfloat16
    )

    if not isinstance(a, Tensor):
        a = wrap_torch_tensor(a, dtype=a_torch.dtype)
    if not isinstance(b, Tensor):
        if b_torch.stride(-2) != 1:
            b_torch = b_torch.transpose(-1, -2).contiguous().transpose(-1, -2)
            b = b_torch
        b_dtype = FP4 if b_torch.dtype == torch.uint8 else b_torch.dtype
        b = wrap_torch_tensor(b, dtype=b_dtype)

    index_type = get_tdm_index_type(a, gather_indx, scatter_indx)

    a_scale = _as_tensor(precision_config.a_mx_scale)
    b_scale = _as_tensor(precision_config.b_mx_scale)
    if a_scale is not None:
        a_scale.storage.data = a_scale.storage.data.view(torch.uint8)
        a_scale.dtype = torch.uint8
    if b_scale is not None:
        b_scale.storage.data = b_scale.storage.data.view(torch.uint8)
        b_scale.dtype = torch.uint8
    if scale_preshuffle is None:
        scale_preshuffle = False
    a_scale = _mark_scale_preshuffled(a_scale, bool(scale_preshuffle))
    b_scale = _mark_scale_preshuffled(b_scale, bool(scale_preshuffle))

    batch_size = b.shape[0] if ragged_dimension is None and b.ndim == 3 else 1
    opt_flags = _OptFlags(
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        group_m=group_m,
        xcd_swizzle=xcd_swizzle,
    )

    expt_data_w = (None,) * 6
    expt_data_x = (
        (None,) * 6
        if ragged_dimension is None
        else ragged_metadata_fields(a_ragged_metadata, block_m)
    )

    y_rows = int(scatter_indx.shape[0] if scatter_indx is not None else M)
    y_cols = N // activation_reduction_n
    if y_mx_scale is not None:
        out_block_n = block_n // activation_reduction_n
        if has_scatter or batch_size != 1 or y_global_scale is not None:
            raise ValueError(
                "MXFP4 output supports neither scatter, batching, nor y_global_scale"
            )
        if y_cols % MXFP4_BLOCK or out_block_n % MXFP4_BLOCK:
            raise ValueError(
                f"MXFP4 output needs {MXFP4_BLOCK}-aligned columns and tiles, got "
                f"{y_cols} columns in {out_block_n}-column tiles"
            )
        if (
            y_mx_scale.dtype != torch.uint8
            or tuple(y_mx_scale.shape) != (y_rows, y_cols // MXFP4_BLOCK)
            or y_mx_scale.stride(1) != 1
        ):
            raise ValueError(
                "y_mx_scale must be a uint8 (rows, N_out // 32) tensor with unit "
                f"column stride, got {y_mx_scale.dtype} {tuple(y_mx_scale.shape)}"
            )
        out_dtype = torch.uint8
        y_cols //= 2
    out_base = torch.empty(
        (batch_size, y_rows, y_cols), device=a.device, dtype=out_dtype
    )
    out_matmul = out_base[None, :, :, :]
    if has_scatter:
        c_view = out_matmul.view(math.prod(out_matmul.shape[:-1]), out_matmul.shape[-1])
    else:
        c_view = out_matmul.view(
            math.prod(out_matmul.shape[:-2]), *out_matmul.shape[-2:]
        )
    c = wrap_torch_tensor(c_view)

    grid_m = triton.cdiv(M, opt_flags.block_m)
    if ragged_dimension == "M":
        grid_m = a_ragged_metadata.n_blocks(
            a_ragged_metadata.n_slices, M, opt_flags.block_m
        )
    if n_tiles != 1 and (not decode or y_mx_scale is not None):
        raise ValueError("n_tiles > 1 needs the decode kernel without MXFP4 output")
    if kplane_rows:
        plane_bytes = int(b_torch.kplane_bytes)
        if (
            kplane_rows != N
            or plane_bytes != block_k // (2 if b_torch.dtype == torch.uint8 else 1)
            or K % block_k
            or N % block_n
            or schedule != "baseline"
            or pingpong
        ):
            raise ValueError(
                f"K-plane weights with {plane_bytes}-byte planes of {kplane_rows} "
                f"rows need block_k covering one plane, whole K and N tiles and the "
                f"baseline schedule; got N={N}, K={K}, block_n={block_n}, "
                f"block_k={block_k}, schedule={schedule}, pingpong={pingpong}"
            )
    n_valid_slices = (
        a_ragged_metadata.n_slices if ragged_dimension == "M" else batch_size
    )

    # Reuse one three-slot activation ring across four column tiles.
    # For 30 and 36 rows, widen the two-tile schedule only on this path.
    reuse_x = (
        decode
        and (n_tiles == 4 or (n_tiles == 2 and M in (30 * 16, 36 * 16)))
        and (3 * 6 * 16 <= M <= 21 * 6 * 16 or 42 * 6 * 16 <= M <= 48 * 6 * 16)
        and M % (6 * 16) == 0
        and K == 384
        and N == 3584
        and kplane_rows == N
        and n_valid_slices == 896
        and block_m == 16
        and block_k == block_n == 128
        and num_buffers == 3
        and num_warps == 4
        and not partial_tdm
        and gather_indx is None
        and has_scatter
        and y_rows == M
        and activation_reduction_n == 1
        and bias is None
        and a_scale is None
        and b_scale is not None
        and a_torch.dtype == torch.float8_e4m3fn
        and out_dtype == torch.bfloat16
    )
    if reuse_x:
        n_tiles = 4
    grid_n = triton.cdiv(triton.cdiv(N, opt_flags.block_n), n_tiles)
    grid = grid_m * grid_n * batch_size

    a_storage = _canonicalize_storage(a.storage, 3)
    b_storage = _canonicalize_storage(b.storage, 3)
    c_storage = _canonicalize_storage(c.storage, 3)

    a_strides = [0] * (3 - a_storage.data.ndim) + list(a_storage.data.stride())
    a_scale_strides = a_scale.stride() if a_scale is not None else (None, None, None)
    a_scale_strides = (0,) * (3 - len(a_scale_strides)) + tuple(a_scale_strides)
    b_scale_strides = b_scale.stride() if b_scale is not None else (None, None, None)
    b_scale_strides = (0,) * (3 - len(b_scale_strides)) + tuple(b_scale_strides)
    bias_stride = None if bias is None else bias.stride(0)

    swizzle_mx_scale = None if b_scale is None else b_scale.storage.layout.name
    x_global_scale = _as_scalar_scale(x_global_scale, "x_global_scale", a.device)
    y_global_scale = _as_scalar_scale(y_global_scale, "y_global_scale", a.device)

    target_kernel = _matmul_decode if decode else _matmul
    kernel = target_kernel[(grid,)](
        c_storage.data,
        *out_matmul.stride(),
        y_global_scale,
        y_mx_scale,
        None if y_mx_scale is None else y_mx_scale.stride(0),
        x_global_scale,
        a_storage.data,
        *a_strides,
        a_scale,
        *a_scale_strides,
        b_storage.data,
        *b_storage.data.stride(),
        w_transpose,
        b_scale,
        *b_scale_strides,
        bias,
        bias_stride,
        M,
        N,
        K,
        K_W,
        gather_indx,
        scatter_indx,
        None if scatter_indx is None else scatter_indx.shape[0],
        ragged_dimension,
        *expt_data_x,
        *expt_data_w,
        batch_size,
        grid_m,
        grid_n,
        do_swiglu,
        swiglu_alpha,
        swiglu_limit,
        swiglu_beta,
        do_situ,
        situ_beta,
        situ_linear_beta,
        activation_reduction_n,
        n_valid_slices,
        opt_flags.block_m,
        opt_flags.block_n,
        opt_flags.block_k,
        opt_flags.group_m,
        opt_flags.xcd_swizzle,
        SWIZZLE_MX_SCALE=swizzle_mx_scale,
        EVEN_K=(K % opt_flags.block_k == 0),
        UPCAST_INDICES=should_upcast_indices(a, b, out_matmul),
        INDEX_TYPE=index_type,
        NUM_BUFFERS=num_buffers,
        SCALE_BLOCK=scale_block,
        SCHEDULE=schedule,
        PINGPONG=pingpong,
        NUM_WARPS=num_warps,
        PARTIAL_TDM=partial_tdm,
        **(
            {
                "N_TILES": n_tiles,
                "REUSE_X": reuse_x,
                # A fourth weight slot hides latency for intermediate batches.
                # Keep the three activation slots and the existing tile shape.
                "EXTRA_W": reuse_x and 48 * 16 <= M <= 90 * 16,
                "W_CACHE_MODIFIER": _decode_w_cache_modifier(
                    int(b_torch.shape[0]) if b_torch.ndim == 3 else 1, K, N, M
                ),
                "Y_CACHE_MODIFIER": _decode_y_cache_modifier(
                    int(b_torch.shape[0]) if b_torch.ndim == 3 else 1, K, N, M
                ),
            }
            if decode
            else {"HALF_TAIL": False}
        ),
        W_KPLANE_ROWS=kplane_rows,
        num_warps=num_warps,
    )
    out_final = c_storage.data
    if not is_input_batched:
        out_final = out_final.squeeze(0)
    return out_final, kernel


def _adapt_index(obj: Any | None, attr: str) -> Any | None:
    if obj is None or hasattr(obj, attr):
        return obj
    if isinstance(obj, torch.Tensor):
        return type("IndxAdapter", (), {attr: obj})()
    return obj


def _index_tensor(obj: Any | None, attr: str) -> torch.Tensor | None:
    if obj is None:
        return None
    return getattr(obj, attr) if hasattr(obj, attr) else obj


def gluon_mxfp_combine(
    x: torch.Tensor,
    w: torch.Tensor,
    w_scale: torch.Tensor,
    *,
    x_scale: torch.Tensor | None = None,
    x_format: str = "e2m1",
    x_global_scale: torch.Tensor | float = 1.0,
    bias: torch.Tensor | None,
    a_ragged_metadata,
    scatter_indx,
    gate_scal: torch.Tensor | None = None,
    n_tokens: int | None = None,
    n_expts_act: int | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    block_m: int | None = None,
    block_n: int = 256,
    block_k: int = 256,
    num_warps: int = 4,
    num_buffers: int = 3,
    xcd_swizzle: int = 1,
    group_m: int = 8,
    use_warp_pipeline: bool | None = None,
    use_slice_mn: bool | None = None,
    use_slice_n: bool | None = None,
    scale_load_mode: str = "transpose",
    w_transpose: bool = True,
    persistent: bool | None = None,
    num_ctas: int | None = None,
    w_preshuffle: bool = False,
    x_scale_ragged_padded: bool = False,
    decode: bool = False,
    partial_tdm: bool,
    n_tiles: int = 1,
) -> torch.Tensor:
    """Combine GEMM using the gfx1250 Gluon MoE kernel."""
    del use_warp_pipeline, use_slice_mn, use_slice_n
    del persistent, num_ctas, w_preshuffle, x_scale_ragged_padded
    if gate_scal is not None:
        raise NotImplementedError(
            "gfx1250 source kernel does not apply route gate scaling"
        )
    if x_format == "e2m1" and x_scale is None:
        raise ValueError("x_scale is required for e2m1/MXFP4 activation input")
    if x_format != "e2m1" and x_scale is not None:
        raise ValueError("x_scale is only supported for e2m1/MXFP4 activation input")
    scatter_tensor = _index_tensor(scatter_indx, "dst_indx")
    num_experts = None if a_ragged_metadata is None else a_ragged_metadata.n_slices
    if block_m is None:
        block_m = _resolve_block_m(decode, int(x.shape[-2]), num_experts)
    precision = PrecisionConfig(
        out_dtype=out_dtype,
        a_mx_scale=x_scale,
        b_mx_scale=w_scale,
    )
    out, _ = matmul(
        x,
        w,
        bias,
        a_ragged_metadata=a_ragged_metadata,
        scatter_indx=scatter_tensor,
        precision_config=precision,
        x_global_scale=x_global_scale,
        scale_preshuffle=(scale_load_mode == "swizzle"),
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        num_warps=num_warps,
        num_buffers=num_buffers,
        xcd_swizzle=xcd_swizzle,
        group_m=group_m,
        w_transpose=w_transpose,
        decode=decode,
        partial_tdm=partial_tdm,
        n_tiles=n_tiles,
    )
    if n_expts_act is not None and int(n_expts_act) > 1:
        if n_tokens is None:
            if out.shape[0] % int(n_expts_act) != 0:
                raise ValueError(
                    "n_tokens is required when output rows are not divisible by n_expts_act"
                )
            n_tokens = out.shape[0] // int(n_expts_act)
        out = out.view(int(n_tokens), int(n_expts_act), out.shape[-1]).sum(dim=1)
    return out


def _has_prefill_weight_launch(w: Any) -> bool:
    """Whether ``matmul`` takes ``w`` as it is: an FP4 expert weight with
    unit K stride, which :class:`_PrefillWeightLaunch` describes."""
    return (
        isinstance(w, torch.Tensor)
        and w.dtype == torch.uint8
        and w.ndim == 3
        and w.stride(-2) == 1
    )


class _PrefillWeightLaunch:
    """The weight's part of ``matmul``'s launch with a preshuffled scale.

    ``matmul`` wraps the weight and its scale anew on every call, which costs
    the host on every prefill launch. This part is built by the same steps
    once, kept on the weight tensor, and holds no reference to the weight.
    """

    def __init__(self, w: torch.Tensor, w_scale: torch.Tensor | Tensor) -> None:
        b = wrap_torch_tensor(w, dtype=FP4)
        self.w_scale = w_scale
        self.strides = tuple(_canonicalize_storage(b.storage, 3).data.stride())
        self.k = int(w.shape[-2]) * 2
        self.n = int(w.shape[-1])
        self.kplane_rows = int(getattr(w, "kplane_rows", 0))
        self.kplane_bytes = int(getattr(w, "kplane_bytes", 0))
        scale = _as_tensor(w_scale)
        scale.storage.data = scale.storage.data.view(torch.uint8)
        scale.dtype = torch.uint8
        self.scale = _mark_scale_preshuffled(scale, True)
        scale_strides = tuple(scale.stride())
        self.scale_strides = (0,) * (3 - len(scale_strides)) + scale_strides
        self.swizzle = scale.storage.layout.name
        self.upcast = should_upcast_indices(b)


def _prefill_weight_launch(
    w: torch.Tensor, w_scale: torch.Tensor | Tensor
) -> _PrefillWeightLaunch:
    launch = getattr(w, "_gfx1250_prefill_launch", None)
    if launch is None or launch.w_scale is not w_scale:
        launch = _PrefillWeightLaunch(w, w_scale)
        w._gfx1250_prefill_launch = launch
    return launch


# Prefill GEMMs launched by _launch_prefill_matmul, as (experts, K, N) of their
# weights, that load the weights non-temporally (".cs") from the given number
# of routed rows on: Kimi K3 TP8 gate/up and down.
_PREFILL_STREAMED_WEIGHTS: dict[tuple[int, int, int], int] = {
    (896, 3584, 768): 1792 * 16,
    (896, 384, 3584): 1792 * 16,
}

# From this many routed rows the cached prefill gate/up gathers its X rows
# through the route rows >> log2(top_k) and the staged route skips writing
# the gather rows.
_PREFILL_GATHER_SHIFT_MIN_ROWS = 4096 * 16


def _prefill_w_cache_modifier(num_experts: int, k: int, n: int, rows: int) -> str:
    min_rows = _PREFILL_STREAMED_WEIGHTS.get((num_experts, k, n))
    return ".cs" if min_rows is not None and rows >= min_rows else ""


def _launch_prefill_matmul(
    x: torch.Tensor,
    w: torch.Tensor,
    w_scale: torch.Tensor | Tensor,
    a_ragged_metadata: RaggedTensorMetadata,
    *,
    gather_indx: torch.Tensor | None = None,
    scatter_indx: torch.Tensor | None = None,
    fused_activation: FusedActivation | None = None,
    x_global_scale: torch.Tensor | float | None,
    y_global_scale: torch.Tensor | float | None = None,
    out_dtype: torch.dtype | None,
    block_m: int | None,
    block_n: int,
    block_k: int,
    num_warps: int,
    num_buffers: int,
    xcd_swizzle: int,
    group_m: int = 8,
    gather_shift: int = 0,
) -> torch.Tensor:
    """The launch ``matmul`` makes for a ragged prefill GEMM of a 2-D ``x``
    with an FP4 ``w`` (see :func:`_has_prefill_weight_launch`), a preshuffled
    ``w_scale``, no bias and the baseline schedule. Only the arguments that
    change per call are built here, which keeps the host's work per launch
    small. With ``gather_shift``,
    output row ``i`` gathers X row ``gather_indx[i] >> gather_shift``, which
    ``matmul`` does not offer."""
    weight = _prefill_weight_launch(w, w_scale)
    (
        do_swiglu,
        swiglu_alpha,
        swiglu_limit,
        swiglu_beta,
        do_situ,
        situ_beta,
        situ_linear_beta,
        activation_reduction_n,
    ) = _activation_config(fused_activation)
    gather_indx = _index_tensor(gather_indx, "src_indx")
    scatter_indx = _index_tensor(scatter_indx, "dst_indx")
    M = int(x.shape[-2] if gather_indx is None else gather_indx.shape[0])
    K = int(x.shape[-1])
    N = weight.n
    if K != weight.k:
        raise ValueError(f"K mismatch: activation K={K} vs weight K={weight.k}")
    if weight.kplane_rows and (
        weight.kplane_rows != N
        or weight.kplane_bytes != block_k // 2
        or K % block_k
        or N % block_n
    ):
        raise ValueError(
            f"K-plane weights with {weight.kplane_bytes}-byte planes of "
            f"{weight.kplane_rows} rows need block_k covering one plane and whole "
            f"K and N tiles; got N={N}, K={K}, block_n={block_n}, block_k={block_k}"
        )
    n_slices = a_ragged_metadata.n_slices
    if block_m is None:
        block_m = _resolve_block_m(False, M, n_slices)
    if out_dtype is None:
        out_dtype = x.dtype if x.dtype.is_floating_point else torch.bfloat16
    y_rows = int(scatter_indx.shape[0] if scatter_indx is not None else M)
    out_base = torch.empty(
        (1, y_rows, N // activation_reduction_n), device=x.device, dtype=out_dtype
    )
    out_matmul = out_base[None, :, :, :]
    grid_m = a_ragged_metadata.n_blocks(n_slices, M, block_m)
    grid_n = triton.cdiv(N, block_n)
    index_bits = select_tdm_index_width_bits(
        gather_input_rows=None if gather_indx is None else int(x.shape[-2]),
        scatter_writeback_rows=None if scatter_indx is None else y_rows,
    )
    w_cache_modifier = _prefill_w_cache_modifier(int(w.shape[0]), K, N, M)
    _matmul[(grid_m * grid_n,)](
        out_base,
        *out_matmul.stride(),
        _as_scalar_scale(y_global_scale, "y_global_scale", x.device),
        None,
        None,
        _as_scalar_scale(x_global_scale, "x_global_scale", x.device),
        x,
        0,
        *x.stride(),
        None,
        None,
        None,
        None,
        w,
        *weight.strides,
        True,
        weight.scale,
        *weight.scale_strides,
        None,
        None,
        M,
        N,
        K,
        K,
        gather_indx,
        scatter_indx,
        None if scatter_indx is None else scatter_indx.shape[0],
        "M",
        *ragged_metadata_fields(a_ragged_metadata, block_m),
        *(None,) * 6,
        1,
        grid_m,
        grid_n,
        do_swiglu,
        swiglu_alpha,
        swiglu_limit,
        swiglu_beta,
        do_situ,
        situ_beta,
        situ_linear_beta,
        activation_reduction_n,
        n_slices,
        block_m,
        block_n,
        block_k,
        group_m,
        xcd_swizzle,
        SWIZZLE_MX_SCALE=weight.swizzle,
        HALF_TAIL=(
            n_slices == 896
            and block_m == 64
            and block_n == 256
            and block_k == 128
            and num_warps == 4
            and (K, N) in ((3584, 768), (384, 3584))
        ),
        EVEN_K=(K % block_k == 0),
        UPCAST_INDICES=weight.upcast or should_upcast_indices(x, out_matmul),
        INDEX_TYPE=gl.int16 if index_bits == 16 else gl.int32,
        NUM_BUFFERS=num_buffers,
        SCALE_BLOCK=32,
        SCHEDULE="baseline",
        PINGPONG=False,
        NUM_WARPS=num_warps,
        PARTIAL_TDM=False,
        W_KPLANE_ROWS=weight.kplane_rows,
        DRAIN_THREE_TILES=(
            M >= _PREFILL_GATHER_SHIFT_MIN_ROWS
            and (K, N) == (384, 3584)
            and scatter_indx is not None
            and gather_indx is None
            and n_slices == 896
            and (block_m, block_n, block_k, num_warps, num_buffers)
            == (64, 256, 128, 4, 3)
            and weight.kplane_rows == N
            and x.dtype == torch.float8_e4m3fn
        ),
        num_warps=num_warps,
        **({"W_CACHE_MODIFIER": w_cache_modifier} if w_cache_modifier else {}),
        **({"GATHER_SHIFT": gather_shift} if gather_shift else {}),
    )
    return out_base[0]


@triton.jit
def _fp8_quantize_kernel(
    x_ptr,
    out_ptr,
    scale,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_SCALE_TENSOR: tl.constexpr,
):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask).to(tl.float32)
    if HAS_SCALE:
        if HAS_SCALE_TENSOR:
            scale = tl.load(scale)
        x = x * (1.0 / scale)
    tl.store(out_ptr + offsets, x.to(tl.float8e4nv), mask=mask)


def _quantize_fp8_activation(
    x: torch.Tensor,
    scale: torch.Tensor | None,
) -> torch.Tensor:
    if x.dtype is torch.float8_e4m3fn:
        return x.contiguous()
    if x.dtype not in (torch.bfloat16, torch.float16):
        raise TypeError(f"gfx1250 FP8 path expects bf16/fp16/fp8 input, got {x.dtype}")
    x = x.contiguous()
    if isinstance(scale, torch.Tensor):
        if scale.numel() != 1:
            raise ValueError("FP8 activation scale must be scalar")
        scale = scale.contiguous()
    out = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    block_size = 4096
    _fp8_quantize_kernel[(triton.cdiv(x.numel(), block_size),)](
        x,
        out,
        1.0 if scale is None else scale,
        x.numel(),
        BLOCK_SIZE=block_size,
        HAS_SCALE=scale is not None,
        HAS_SCALE_TENSOR=isinstance(scale, torch.Tensor),
    )
    return out


_ROUTE_NB = len(RaggedTensorMetadata.block_sizes())
_ROUTE_GL_DTYPE = {
    torch.float16: gl.float16,
    torch.bfloat16: gl.bfloat16,
    torch.float32: gl.float32,
}


def _route_next_pow2(value: int) -> int:
    return 1 << (max(1, value) - 1).bit_length()


@gluon.jit
def _precomputed_topk_route_m1_canonical_gfx1250_kernel(
    topk_ids_ptr,
    topk_weights_ptr,
    slice_sizes_ptr,
    slice_offsets_ptr,
    block_offsets_ptr,
    block_schedule_ptr,
    gather_indices_ptr,
    scatter_indices_ptr,
    gate_scale_ptr,
    stride_ik,
    stride_wk,
    E: gl.constexpr,
    TOPK: gl.constexpr,
    GP: gl.constexpr,
    EP: gl.constexpr,
    MAX_BLOCKS: gl.constexpr,
    MAX_BLOCKS_POW2: gl.constexpr,
    NB: gl.constexpr,
    OUTPUT_DTYPE: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    stride_bo: gl.constexpr,
    stride_bs: gl.constexpr,
):
    """Build canonical metadata for valid unique M=1 routes and TOPK<=16."""
    expert_layout: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
    gate_layout: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
    block_layout: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])

    gate = gl.arange(0, GP, layout=gate_layout)
    gate_mask = gate < TOPK
    expert = gl.load(
        topk_ids_ptr + gate * stride_ik,
        mask=gate_mask,
        other=0,
    ).to(gl.int32)
    weight = gl.load(
        topk_weights_ptr + gate * stride_wk,
        mask=gate_mask,
        other=0.0,
    )

    expert_offset = gl.arange(0, EP, layout=expert_layout)
    expert_mask = expert_offset < E

    # Valid top-k output contains one row per selected expert. Counting those
    # rows directly avoids an expert-wide prefix scan and rank atomics.
    histogram = gl.zeros([EP], dtype=gl.int32, layout=expert_layout)
    exclusive = gl.zeros([EP], dtype=gl.int32, layout=expert_layout)
    for candidate in gl.static_range(TOPK):
        candidate_expert = gl.load(topk_ids_ptr + candidate * stride_ik).to(gl.int32)
        histogram += gl.where(
            candidate_expert == expert_offset,
            1,
            0,
        )
        exclusive += gl.where(
            candidate_expert < expert_offset,
            1,
            0,
        )

    inclusive = exclusive + histogram
    last_expert = expert_offset == (E - 1)
    gl.store(slice_sizes_ptr + expert_offset, histogram, mask=expert_mask)
    gl.store(slice_offsets_ptr + expert_offset, exclusive, mask=expert_mask)
    gl.store(
        slice_offsets_ptr + expert_offset + 1,
        inclusive,
        mask=expert_mask & last_expert,
    )

    expert_blocks = (histogram > 0).to(gl.int32)
    block_exclusive = exclusive
    block_inclusive = block_exclusive + expert_blocks
    active_blocks = gl.sum(expert_blocks, axis=0)
    block = gl.arange(0, MAX_BLOCKS_POW2, layout=block_layout)
    block_mask = block < MAX_BLOCKS
    for block_size_index in gl.static_range(NB):
        gl.store(
            block_offsets_ptr + block_size_index * stride_bo + expert_offset,
            block_exclusive,
            mask=expert_mask,
        )
        gl.store(
            block_offsets_ptr + block_size_index * stride_bo + expert_offset + 1,
            block_inclusive,
            mask=expert_mask & last_expert,
        )
        gl.store(
            block_schedule_ptr + block_size_index * stride_bs + block,
            -1,
            mask=block_mask & (block >= active_blocks),
        )
        gl.store(
            block_schedule_ptr + block_size_index * stride_bs + block_exclusive,
            expert_offset,
            mask=(histogram > 0) & expert_mask,
        )

    position = gl.gather(exclusive, expert, axis=0)
    gl.store(gather_indices_ptr + position, 0, mask=gate_mask)
    gl.store(scatter_indices_ptr + position, gate.to(gl.int32), mask=gate_mask)
    gl.store(
        gate_scale_ptr + position,
        weight.to(OUTPUT_DTYPE),
        mask=gate_mask,
    )


@gluon.jit
def _sum_and_max(sum_a, max_a, sum_b, max_b):
    return sum_a + sum_b, gl.maximum(max_a, max_b)


def _small_route_launch_metadata(grid, kernel, args):
    gates = args["M"] * args["TOPK"]
    programs = grid[0]
    experts = args["E"]
    nb = args["NB"]
    quant_bytes = 0
    if args["x_ptr"] is not None:
        values = args["M"] * args["QUANT_K"]
        programs -= triton.cdiv(args["M"], args["QUANT_BLOCK_M"]) * triton.cdiv(
            args["QUANT_K"], args["QUANT_BLOCK_K"]
        )
        quant_bytes = values * args["x_ptr"].element_size() + values // 2 + values // 32
    return {
        "name": f"{kernel.name} [G={gates}, programs={programs}]",
        # Every routing program reads all ids; outputs are the slice
        # sizes/offsets, block offsets and schedules, and the gather/scatter/
        # gate rows.
        "bytes": programs * gates * 4
        + gates * 4
        + (2 * experts + 1) * 4
        + nb * ((experts + 1) + args["MAX_BLOCKS"]) * 4
        + gates * (4 + 4 + args["gate_scale_ptr"].element_size())
        + quant_bytes,
    }


@gluon.jit(
    launch_metadata=_small_route_launch_metadata,
    do_not_specialize=["M", "MAX_BLOCKS", "stride_bs"],
)
def _precomputed_topk_route_small_m_gfx1250_kernel(
    topk_ids_ptr,
    topk_weights_ptr,
    slice_sizes_ptr,
    slice_offsets_ptr,
    block_offsets_ptr,
    block_schedule_ptr,
    gather_indices_ptr,
    scatter_indices_ptr,
    gate_scale_ptr,
    M,
    MAX_BLOCKS,
    stride_bs,
    E: gl.constexpr,
    TOPK: gl.constexpr,
    GP: gl.constexpr,
    EP: gl.constexpr,
    CH: gl.constexpr,
    MAX_BLOCKS_POW2: gl.constexpr,
    NB: gl.constexpr,
    OUTPUT_DTYPE: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    stride_bo: gl.constexpr,
    x_ptr=None,
    stride_x=0,
    q_ptr=None,
    stride_q=0,
    q_scale_ptr=None,
    stride_q_scale=0,
    QUANT_K: gl.constexpr = 0,
    QUANT_BLOCK_M: gl.constexpr = 8,
    QUANT_BLOCK_K: gl.constexpr = 512,
    QUANT_FP8: gl.constexpr = False,
    fp8_scale_ptr=None,
):
    """Stable counting sort of contiguous ``[M, TOPK]`` ids by expert.

    Program ``p < cdiv(G, CH)`` places rows ``[p * CH, (p + 1) * CH)`` at
    (rows of lower experts) + (same-expert rows in earlier chunks) +
    (same-expert rows earlier in this chunk). The ``NB`` trailing programs
    write the slice and block metadata, one block size each. Every program
    builds the full expert histogram itself, so no program waits on another.
    M, MAX_BLOCKS and the schedule stride follow the batch and stay runtime
    values; the power-of-two extents GP and MAX_BLOCKS_POW2 select a binary.

    With ``x_ptr``, programs past those quantize the ``[M, QUANT_K]`` MoE
    input to MXFP4, or with ``QUANT_FP8`` to FP8 divided by the scalar at
    ``fp8_scale_ptr`` (one when absent), one ``QUANT_BLOCK_M x QUANT_BLOCK_K``
    tile each, on CUs the routing programs leave idle.
    """
    # G is a multiple of TOPK, which keeps the masked id loads vectorized.
    G = M * TOPK
    pid = gl.program_id(0)
    n_chunks = gl.cdiv(G, CH)
    if x_ptr is not None:
        quant_tile = pid - n_chunks - NB
        if quant_tile >= 0:
            if QUANT_FP8:
                if fp8_scale_ptr is not None:
                    inv_scale = 1.0 / gl.load(fp8_scale_ptr).to(gl.float32)
                else:
                    inv_scale = gl.to_tensor(1.0)
                quantize_fp8_rows_tile_gfx1250(
                    x_ptr,
                    stride_x,
                    q_ptr,
                    stride_q,
                    inv_scale,
                    M,
                    quant_tile,
                    QUANT_K,
                    QUANT_BLOCK_M,
                    QUANT_BLOCK_K,
                    NUM_WARPS,
                )
            else:
                quantize_mxfp4_rows_tile_gfx1250(
                    x_ptr,
                    stride_x,
                    q_ptr,
                    stride_q,
                    q_scale_ptr,
                    stride_q_scale,
                    M,
                    quant_tile,
                    QUANT_K,
                    QUANT_BLOCK_M,
                    QUANT_BLOCK_K,
                    NUM_WARPS,
                )
            return
    start = pid * CH
    gate_layout: gl.constexpr = gl.BlockedLayout(
        [GP // (32 * NUM_WARPS)], [32], [NUM_WARPS], [0]
    )
    expert_layout: gl.constexpr = gl.BlockedLayout(
        [EP // (32 * NUM_WARPS)], [32], [NUM_WARPS], [0]
    )
    # [CH, CH] rank tile: rows across lanes, columns split across warps, so
    # each thread compares only CH * CH / (32 * NUM_WARPS) pairs.
    rank_layout: gl.constexpr = gl.BlockedLayout(
        [CH // 32, CH // NUM_WARPS], [32, 1], [1, NUM_WARPS], [1, 0]
    )
    row_layout: gl.constexpr = gl.SliceLayout(1, rank_layout)
    col_layout: gl.constexpr = gl.SliceLayout(0, rank_layout)
    shared_layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])

    # Issue every global load up front; the chunk loads do not depend on the
    # histogram.
    is_chunk = pid < n_chunks
    gate = gl.arange(0, GP, layout=gate_layout)
    gate_mask = gate < G
    ids = gl.load(topk_ids_ptr + gate, mask=gate_mask, other=E)
    row = start + gl.arange(0, CH, layout=row_layout)
    row_mask = row < G
    row_ids = gl.load(topk_ids_ptr + row, mask=row_mask & is_chunk, other=E)
    row_weights = gl.load(topk_weights_ptr + row, mask=row_mask & is_chunk, other=0.0)

    # Invalid ids count in bin E, after every expert. Padding lanes are masked
    # off: aimed at one spare bin, their atomics serialized on its address.
    key = gl.where((ids >= 0) & (ids < E), ids, E)
    # One LDS atomic per row builds both histograms: the low 16 bits count all
    # rows of an expert, the high 16 bits those before this chunk (G < 2^15).
    increment = gl.where(gate < start, 65537, 1)
    counts_smem = gl.allocate_shared_memory(
        gl.int32,
        [EP],
        shared_layout,
        gl.zeros([EP], gl.int32, layout=expert_layout),
    )
    counts_smem.atomic_scatter_add(increment, key, axis=0, mask=gate_mask)
    counts = counts_smem.load(expert_layout)
    histogram = counts & 0xFFFF
    exclusive = gl.cumsum(histogram, 0) - histogram
    expert = gl.arange(0, EP, layout=expert_layout)

    if is_chunk:
        row_key = gl.where((row_ids >= 0) & (row_ids < E), row_ids, E)
        # Every lane needs every key of the chunk; an LDS broadcast avoids a
        # uniform global load per column.
        col_key = gl.convert_layout(row_key, col_layout)
        col = start + gl.arange(0, CH, layout=col_layout)
        # Rows past G carry key E and sort after every real row, so they need
        # no mask in the rank.
        earlier = gl.expand_dims(col, 0) < gl.expand_dims(row, 1)
        same = gl.expand_dims(col_key, 0) == gl.expand_dims(row_key, 1)
        rank = gl.sum((same & earlier).to(gl.int32), axis=1)
        # One LDS round trip looks up each row's base in its own layout.
        base_smem = gl.allocate_shared_memory(
            gl.int32, [EP], shared_layout, exclusive + (counts >> 16)
        )
        position = base_smem.gather(row_key, axis=0) + rank
        weight = gl.where(row_key < E, row_weights, 0.0)
        gl.store(gather_indices_ptr + position, row // TOPK, mask=row_mask)
        gl.store(scatter_indices_ptr + position, row, mask=row_mask)
        gl.store(gate_scale_ptr + position, weight.to(OUTPUT_DTYPE), mask=row_mask)
    else:
        block_size_index = pid - n_chunks
        if block_size_index == 0:
            gl.store(slice_sizes_ptr + expert, histogram, mask=expert < E)
            # Bin E is the invalid-id bin, so exclusive[E] is the valid total.
            # Storing it apart keeps the expert-range store vectorized.
            gl.store(slice_offsets_ptr + expert, exclusive, mask=expert < E)
            gl.store(slice_offsets_ptr + expert, exclusive, mask=expert == E)
        log2_block = 4 + block_size_index
        expert_blocks = gl.where(
            expert < E, (histogram + ((1 << log2_block) - 1)) >> log2_block, 0
        )
        block_exclusive = gl.cumsum(expert_blocks, 0) - expert_blocks
        active_blocks, max_expert_blocks = gl.reduce(
            (expert_blocks, expert_blocks), 0, _sum_and_max
        )
        block_offsets = block_offsets_ptr + block_size_index * stride_bo + expert
        gl.store(block_offsets, block_exclusive, mask=expert < E)
        gl.store(block_offsets, block_exclusive, mask=expert == E)
        block_layout: gl.constexpr = gl.BlockedLayout(
            [MAX_BLOCKS_POW2 // (32 * NUM_WARPS)], [32], [NUM_WARPS], [0]
        )
        block = gl.arange(0, MAX_BLOCKS_POW2, layout=block_layout)
        gl.store(
            block_schedule_ptr + block_size_index * stride_bs + block,
            gl.full([MAX_BLOCKS_POW2], -1, gl.int32, layout=block_layout),
            mask=(block < MAX_BLOCKS) & (block >= active_blocks),
        )
        # Schedule entry (block << 16) | expert for each block of each expert.
        for expert_block in range(0, max_expert_blocks):
            gl.store(
                block_schedule_ptr
                + block_size_index * stride_bs
                + block_exclusive
                + expert_block,
                (expert_block << 16) | expert,
                mask=expert_block < expert_blocks,
            )


# The histogram packs two counts of up to G into each int32, so G < 2^15.
_SMALL_ROUTE_MAX_GATES = (1 << 15) - 1
# Lower limits for the FP8 route in graph captures by (experts, top-k), above
# which the staged route's three launches take over, the cast riding the
# first. Eager calls keep the one launch: the host bounds them, and the
# staged route's two more launches cost it more.
_FP8_GRAPH_SMALL_ROUTE_MAX_GATES = {(896, 16): 1024 * 16}
_SMALL_ROUTE_NUM_WARPS = 4
# Rows per placement program. Every program rebuilds the full histogram, while
# the in-chunk rank costs CHUNK^2 compares; 64 rows measured fastest from 4 to
# 64 tokens, and 32 rows only added programs.
_SMALL_ROUTE_CHUNK = 64
# MoE-input tile per quantize program riding on the small route.
_SMALL_ROUTE_QUANT_BLOCK_M = 8
_SMALL_ROUTE_QUANT_BLOCK_K = 512


def _precomputed_topk_route_small_m_gfx1250(
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    num_experts: int,
    quantize_into: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    quantize_fp8_into: (
        tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None
    ) = None,
) -> tuple[
    RaggedTensorMetadata,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Route a small batch, optionally quantizing the MoE input in the launch.

    ``quantize_into`` is ``(x, packed, scale)`` for MXFP4 activations and
    ``quantize_fp8_into`` is ``(x, out, act_scale)`` for FP8 activations
    divided by the scalar ``act_scale`` tensor (or not scaled when ``None``).
    """
    if quantize_into is not None and quantize_fp8_into is not None:
        raise ValueError("choose one of quantize_into and quantize_fp8_into")
    if (
        topk_ids.ndim != 2
        or topk_weights.shape != topk_ids.shape
        or topk_weights.dtype not in _ROUTE_GL_DTYPE
        or not topk_ids.is_cuda
        or topk_weights.device != topk_ids.device
    ):
        raise ValueError("unsupported gfx1250 small-M precomputed route")
    tokens, topk = map(int, topk_ids.shape)
    gates = tokens * topk
    if not (tokens >= 1 and 0 < topk <= num_experts <= 1024):
        raise ValueError("unsupported gfx1250 small-M route shape")
    if gates > _SMALL_ROUTE_MAX_GATES:
        raise ValueError(
            f"gfx1250 small-M route supports at most {_SMALL_ROUTE_MAX_GATES} rows"
        )
    if topk_ids.dtype != torch.int32:
        topk_ids = topk_ids.to(torch.int32)
    topk_ids = topk_ids.contiguous()
    topk_weights = topk_weights.contiguous()

    device = topk_ids.device
    slice_sizes = torch.empty(num_experts, dtype=torch.int32, device=device)
    slice_offsets = torch.empty(num_experts + 1, dtype=torch.int32, device=device)
    block_offsets = torch.empty(
        _ROUTE_NB,
        num_experts + 1,
        dtype=torch.int32,
        device=device,
    )
    max_blocks = RaggedTensorMetadata.max_n_blocks(num_experts, gates)
    block_schedule = torch.empty(
        _ROUTE_NB,
        max_blocks,
        dtype=torch.int32,
        device=device,
    )
    gather_indices = torch.empty(gates, dtype=torch.int32, device=device)
    scatter_indices = torch.empty(gates, dtype=torch.int32, device=device)
    gate_scale = torch.empty(gates, dtype=topk_weights.dtype, device=device)
    quant_args = {}
    quant_programs = 0
    if quantize_into is not None:
        x, packed, scale = quantize_into
        quant_k = int(x.shape[1])
        quant_programs = triton.cdiv(tokens, _SMALL_ROUTE_QUANT_BLOCK_M) * triton.cdiv(
            quant_k, _SMALL_ROUTE_QUANT_BLOCK_K
        )
        quant_args = dict(
            x_ptr=x,
            stride_x=x.stride(0),
            q_ptr=packed,
            stride_q=packed.stride(0),
            q_scale_ptr=scale,
            stride_q_scale=scale.stride(0),
            QUANT_K=quant_k,
            QUANT_BLOCK_M=_SMALL_ROUTE_QUANT_BLOCK_M,
            QUANT_BLOCK_K=_SMALL_ROUTE_QUANT_BLOCK_K,
        )
    elif quantize_fp8_into is not None:
        x, out, act_scale = quantize_fp8_into
        quant_k = int(x.shape[1])
        quant_programs = triton.cdiv(tokens, _SMALL_ROUTE_QUANT_BLOCK_M) * triton.cdiv(
            quant_k, _SMALL_ROUTE_QUANT_BLOCK_K
        )
        quant_args = dict(
            x_ptr=x,
            stride_x=x.stride(0),
            q_ptr=out,
            stride_q=out.stride(0),
            QUANT_K=quant_k,
            QUANT_BLOCK_M=_SMALL_ROUTE_QUANT_BLOCK_M,
            QUANT_BLOCK_K=_SMALL_ROUTE_QUANT_BLOCK_K,
            QUANT_FP8=True,
            fp8_scale_ptr=act_scale,
        )
    if (
        tokens == 1
        and topk <= 16
        and quantize_into is None
        and quantize_fp8_into is None
    ):
        num_warps = 8
        _precomputed_topk_route_m1_canonical_gfx1250_kernel[(1,)](
            topk_ids,
            topk_weights,
            slice_sizes,
            slice_offsets,
            block_offsets,
            block_schedule,
            gather_indices,
            scatter_indices,
            gate_scale,
            topk_ids.stride(1),
            topk_weights.stride(1),
            E=num_experts,
            TOPK=topk,
            GP=_route_next_pow2(gates),
            EP=_route_next_pow2(num_experts),
            MAX_BLOCKS=max_blocks,
            MAX_BLOCKS_POW2=_route_next_pow2(max_blocks),
            NB=_ROUTE_NB,
            OUTPUT_DTYPE=_ROUTE_GL_DTYPE[topk_weights.dtype],
            NUM_WARPS=num_warps,
            stride_bo=block_offsets.stride(0),
            stride_bs=block_schedule.stride(0),
            num_warps=num_warps,
        )
    else:
        num_warps = _SMALL_ROUTE_NUM_WARPS
        lanes = 32 * num_warps
        _precomputed_topk_route_small_m_gfx1250_kernel[
            (triton.cdiv(gates, _SMALL_ROUTE_CHUNK) + _ROUTE_NB + quant_programs,)
        ](
            topk_ids,
            topk_weights,
            slice_sizes,
            slice_offsets,
            block_offsets,
            block_schedule,
            gather_indices,
            scatter_indices,
            gate_scale,
            M=tokens,
            MAX_BLOCKS=max_blocks,
            stride_bs=block_schedule.stride(0),
            E=num_experts,
            TOPK=topk,
            GP=max(_route_next_pow2(gates), lanes),
            # Bin E collects invalid ids.
            EP=max(_route_next_pow2(num_experts + 1), lanes),
            CH=_SMALL_ROUTE_CHUNK,
            MAX_BLOCKS_POW2=max(_route_next_pow2(max_blocks), lanes),
            NB=_ROUTE_NB,
            OUTPUT_DTYPE=_ROUTE_GL_DTYPE[topk_weights.dtype],
            NUM_WARPS=num_warps,
            stride_bo=block_offsets.stride(0),
            num_warps=num_warps,
            **quant_args,
        )
    ragged_metadata = RaggedTensorMetadata(
        slice_sizes,
        slice_offsets,
        block_offsets,
        block_schedule,
    )
    return ragged_metadata, gather_indices, scatter_indices, gate_scale


# The staged route counts each chunk of gates into one row of a per-chunk
# expert histogram, scans the rows per expert, then places every gate at
# (rows of lower experts) + (same-expert rows in earlier chunks) +
# (same-expert rows earlier in its chunk). 1024-gate chunks keep the table a
# few dozen rows deep at prefill batches, so one scan step covers it, while
# 128-gate placing programs rank their gates in one compare tile. Placing
# costs little besides its scattered output stores.
_LARGE_ROUTE_CHUNK = 1024
_LARGE_ROUTE_PLACE_CHUNK = 128
_LARGE_ROUTE_PLACE_STEPS = 1
_LARGE_ROUTE_NUM_WARPS = 8
_LARGE_ROUTE_SCAN_EXPERTS = 32
_LARGE_ROUTE_SCAN_ROWS = 128
_LARGE_ROUTE_SCAN_NUM_WARPS = 4
# Programs per block size writing the schedule, and the XCDs whose L2s the
# placing programs' contiguous segment runs are spread over.
_LARGE_ROUTE_SCHEDULE_PROGRAMS = 8
_LARGE_ROUTE_XCD_SWIZZLE = 8
# MoE-input tile per quantize program riding on the staged route's count launch;
# the FP8 cast takes 32-row tiles (a quarter of the programs).
_LARGE_ROUTE_QUANT_BLOCK_M = 8
_LARGE_ROUTE_FP8_QUANT_BLOCK_M = 32
_LARGE_ROUTE_QUANT_BLOCK_K = 512


@gluon.jit(do_not_specialize=["G", "NUM_CHUNKS", "M"])
def _precomputed_topk_route_large_count_gfx1250_kernel(
    topk_ids_ptr,
    chunk_counts_ptr,
    G,
    NUM_CHUNKS,
    E: gl.constexpr,
    EP: gl.constexpr,
    CH: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    M=0,
    x_ptr=None,
    stride_x=0,
    q_ptr=None,
    stride_q=0,
    q_scale_ptr=None,
    stride_q_scale=0,
    QUANT_K: gl.constexpr = 0,
    QUANT_BLOCK_M: gl.constexpr = 8,
    QUANT_BLOCK_K: gl.constexpr = 512,
    QUANT_FP8: gl.constexpr = False,
    fp8_scale_ptr=None,
    live_rows=None,
):
    """Count each ``CH``-gate chunk's routes per expert into one table row.

    Row ``c`` of ``chunk_counts`` has ``E + 1`` columns: chunk ``c``'s count
    of each expert, then of its invalid ids. With ``x_ptr``, programs past
    the chunks quantize the ``[M, QUANT_K]`` MoE input to MXFP4, or with
    ``QUANT_FP8`` to FP8 divided by the scalar at ``fp8_scale_ptr`` (one when
    absent), one ``QUANT_BLOCK_M x QUANT_BLOCK_K`` tile each.
    """
    pid = gl.program_id(0)
    if x_ptr is not None:
        quant_tile = pid - NUM_CHUNKS
        if quant_tile >= 0:
            if QUANT_FP8:
                if fp8_scale_ptr is not None:
                    inv_scale = 1.0 / gl.load(fp8_scale_ptr).to(gl.float32)
                else:
                    inv_scale = gl.to_tensor(1.0)
                quantize_fp8_rows_tile_gfx1250(
                    x_ptr,
                    stride_x,
                    q_ptr,
                    stride_q,
                    inv_scale,
                    M,
                    quant_tile,
                    QUANT_K,
                    QUANT_BLOCK_M,
                    QUANT_BLOCK_K,
                    NUM_WARPS,
                )
            else:
                quantize_mxfp4_rows_tile_gfx1250(
                    x_ptr,
                    stride_x,
                    q_ptr,
                    stride_q,
                    q_scale_ptr,
                    stride_q_scale,
                    M,
                    quant_tile,
                    QUANT_K,
                    QUANT_BLOCK_M,
                    QUANT_BLOCK_K,
                    NUM_WARPS,
                )
            return
    gate_layout: gl.constexpr = gl.BlockedLayout(
        [CH // (32 * NUM_WARPS)], [32], [NUM_WARPS], [0]
    )
    expert_layout: gl.constexpr = gl.BlockedLayout(
        [EP // (32 * NUM_WARPS)], [32], [NUM_WARPS], [0]
    )
    shared_layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    gate = pid * CH + gl.arange(0, CH, layout=gate_layout)
    gate_mask = gate < G
    ids = gl.load(topk_ids_ptr + gate, mask=gate_mask, other=E)
    if live_rows is not None:
        # Start reading the IDs without waiting for the device count.
        gate_mask = gate_mask & ((gate // 16) < gl.load(live_rows))
    key = gl.where((ids >= 0) & (ids < E), ids, E)
    counts_smem = gl.allocate_shared_memory(
        gl.int32,
        [EP],
        shared_layout,
        gl.zeros([EP], gl.int32, layout=expert_layout),
    )
    counts_smem.atomic_scatter_add(
        gl.full([CH], 1, gl.int32, layout=gate_layout), key, axis=0, mask=gate_mask
    )
    expert = gl.arange(0, EP, layout=expert_layout)
    gl.store(
        chunk_counts_ptr + pid * (E + 1) + expert,
        counts_smem.load(expert_layout),
        mask=expert <= E,
    )


@gluon.jit(do_not_specialize=["NUM_CHUNKS"])
def _precomputed_topk_route_large_scan_gfx1250_kernel(
    chunk_counts_ptr,
    expert_totals_ptr,
    NUM_CHUNKS,
    E: gl.constexpr,
    ROWS: gl.constexpr,
    EXPERT_BLOCK: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    """Turn the chunk counts into exclusive per-expert chunk offsets in place
    and total each column over all chunks."""
    # Adjacent lanes cover adjacent columns of the row-major count table.
    layout: gl.constexpr = gl.BlockedLayout(
        [1, 1], [32 // EXPERT_BLOCK, EXPERT_BLOCK], [NUM_WARPS, 1], [1, 0]
    )
    rows = gl.arange(0, ROWS, layout=gl.SliceLayout(1, layout))
    experts = gl.program_id(0) * EXPERT_BLOCK + gl.arange(
        0, EXPERT_BLOCK, layout=gl.SliceLayout(0, layout)
    )
    expert_mask = experts <= E
    carry = gl.zeros([EXPERT_BLOCK], gl.int32, layout=gl.SliceLayout(0, layout))
    for row_start in range(0, NUM_CHUNKS, ROWS):
        row = row_start + rows
        mask = (row < NUM_CHUNKS)[:, None] & expert_mask[None, :]
        offsets = row[:, None] * (E + 1) + experts[None, :]
        counts = gl.load(chunk_counts_ptr + offsets, mask=mask, other=0)
        exclusive = gl.cumsum(counts, 0) - counts + carry[None, :]
        gl.store(chunk_counts_ptr + offsets, exclusive, mask=mask)
        carry += gl.sum(counts, 0)
    gl.store(expert_totals_ptr + experts, carry, mask=expert_mask)


@gluon.jit(do_not_specialize=["G", "MAX_BLOCKS", "stride_bs"])
def _precomputed_topk_route_large_place_gfx1250_kernel(
    topk_ids_ptr,
    topk_weights_ptr,
    chunk_counts_ptr,
    expert_totals_ptr,
    slice_sizes_ptr,
    slice_offsets_ptr,
    block_offsets_ptr,
    block_schedule_ptr,
    gather_indices_ptr,
    scatter_indices_ptr,
    gate_scale_ptr,
    G,
    MAX_BLOCKS,
    stride_bs,
    E: gl.constexpr,
    TOPK: gl.constexpr,
    EP: gl.constexpr,
    LOG2_EP: gl.constexpr,
    CH: gl.constexpr,
    PCH: gl.constexpr,
    STEPS: gl.constexpr,
    NB: gl.constexpr,
    SCHEDULE_PROGRAMS: gl.constexpr,
    XCD_SWIZZLE: gl.constexpr,
    OUTPUT_DTYPE: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    stride_bo: gl.constexpr,
    live_rows=None,
):
    """Place every gate at its expert-sorted row and write the slice metadata.

    Each of the ``cdiv(G, STEPS * PCH)`` placing programs takes ``STEPS``
    steps of ``PCH`` consecutive gates and puts each gate at (rows of lower
    experts) + (same-expert rows in earlier chunks) + (same-expert rows
    earlier in its chunk), so rows of an expert keep gate order. Invalid ids
    count in column E and fill the rows after every expert; tail row ``r``
    gets gather 0, scatter ``r`` and weight 0. Without ``gate_scale_ptr`` no
    weights are written, and without ``gather_indices_ptr`` no gather rows (a
    valid row's gather is its scatter // TOPK). The ``NB * SCHEDULE_PROGRAMS``
    trailing programs write the slice and block metadata, each a contiguous
    share of one block size's schedule.
    """
    SEG: gl.constexpr = STEPS * PCH
    gl.static_assert(CH % SEG == 0)
    pid = gl.program_id(0)
    n_place = gl.cdiv(G, SEG)
    expert_layout: gl.constexpr = gl.BlockedLayout(
        [EP // (32 * NUM_WARPS)], [32], [NUM_WARPS], [0]
    )
    gate_layout: gl.constexpr = gl.BlockedLayout(
        [CH // (32 * NUM_WARPS)], [32], [NUM_WARPS], [0]
    )
    # [PCH, PCH] rank tile: rows across lanes, columns split across warps.
    rank_layout: gl.constexpr = gl.BlockedLayout(
        [PCH // 32, PCH // NUM_WARPS], [32, 1], [1, NUM_WARPS], [1, 0]
    )
    row_layout: gl.constexpr = gl.SliceLayout(1, rank_layout)
    col_layout: gl.constexpr = gl.SliceLayout(0, rank_layout)
    FILL: gl.constexpr = 4 * 32 * NUM_WARPS
    fill_layout: gl.constexpr = gl.BlockedLayout([4], [32], [NUM_WARPS], [0])
    shared_layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    expert = gl.arange(0, EP, layout=expert_layout)
    totals = gl.load(expert_totals_ptr + expert, mask=expert <= E, other=0)
    exclusive = gl.cumsum(totals, 0) - totals
    if pid < n_place:
        # Consecutive segments on one XCD write neighbouring rows of each
        # expert, so the scattered stores fill whole lines of one L2.
        start = _xcd_swizzle(pid, n_place, XCD_SWIZZLE) * SEG
        valid_gates = G
        if live_rows is not None:
            valid_gates = TOPK * gl.maximum(
                0, gl.minimum(G // TOPK, gl.load(live_rows))
            )
        chunk = start // CH
        chunk_offset = gl.load(
            chunk_counts_ptr + chunk * (E + 1) + expert, mask=expert <= E, other=0
        )
        if SEG < CH:
            prior = chunk * CH + gl.arange(0, CH, layout=gate_layout)
            prior_mask = prior < start
            prior_ids = gl.load(topk_ids_ptr + prior, mask=prior_mask, other=E)
        # One row of keys and weights per step. Rows past G carry key E and
        # sort after every real row, so they need no mask in the rank.
        local_row = gl.arange(0, PCH, layout=row_layout)
        key_smem = gl.allocate_shared_memory(gl.int32, [STEPS, PCH], shared_layout)
        if gate_scale_ptr is not None:
            weight_smem = gl.allocate_shared_memory(
                topk_weights_ptr.dtype.element_ty, [STEPS, PCH], shared_layout
            )
        for step in gl.static_range(STEPS):
            row = start + step * PCH + local_row
            ids = gl.load(topk_ids_ptr + row, mask=row < G, other=E)
            key_smem.index(step).store(gl.where((ids >= 0) & (ids < E), ids, E))
            if gate_scale_ptr is not None:
                weight_smem.index(step).store(
                    gl.load(topk_weights_ptr + row, mask=row < G, other=0.0)
                )

        # Each program's rows are ordered. Trailing filler IDs cannot
        # contribute to the rank of an earlier valid row. Do not use
        # those IDs for metadata or allow stores outside the live prefix.
        if live_rows is not None:
            # A partial final expert tile can gather past its last live
            # gate up to the padded allocation. Initialize those indices
            # on every replay, including the implicit gather via scatter.
            if start + SEG > valid_gates:
                for step in gl.static_range(STEPS):
                    row = start + step * PCH + local_row
                    tail = (row >= valid_gates) & (row < G)
                    if gather_indices_ptr is not None:
                        gl.store(gather_indices_ptr + row, 0, mask=tail)
                    else:
                        gl.store(scatter_indices_ptr + row, 0, mask=tail)
            if start >= valid_gates:
                return
        # Each expert's first row for this program: its slice start, the rows
        # of earlier chunks, then those of earlier gates in this chunk.
        base_smem = gl.allocate_shared_memory(
            gl.int32, [EP], shared_layout, exclusive + chunk_offset
        )
        if SEG < CH:
            prior_key = gl.where((prior_ids >= 0) & (prior_ids < E), prior_ids, E)
            base_smem.atomic_scatter_add(
                gl.full([CH], 1, gl.int32, layout=gate_layout),
                prior_key,
                axis=0,
                mask=prior_mask,
            )
        # Positions stay in LDS until every step is ranked: a barrier after a
        # global store would wait for the store to complete.
        position_smem = gl.allocate_shared_memory(gl.int32, [STEPS, PCH], shared_layout)
        earlier = gl.expand_dims(gl.arange(0, PCH, layout=col_layout), 0) < (
            gl.expand_dims(local_row, 1)
        )
        for step in range(STEPS):
            row_key = key_smem.index(step).load(row_layout)
            col_key = key_smem.index(step).load(col_layout)
            same = gl.expand_dims(col_key, 0) == gl.expand_dims(row_key, 1)
            rank = gl.sum((same & earlier).to(gl.int32), axis=1)
            position_smem.index(step).store(base_smem.gather(row_key, axis=0) + rank)
            base_smem.atomic_scatter_add(
                gl.full([PCH], 1, gl.int32, layout=row_layout),
                row_key,
                axis=0,
                mask=start + step * PCH + local_row < valid_gates,
            )
        for step in range(STEPS):
            row = start + step * PCH + local_row
            row_mask = row < valid_gates
            row_key = key_smem.index(step).load(row_layout)
            position = position_smem.index(step).load(row_layout)
            valid = row_key < E
            if gather_indices_ptr is not None:
                gl.store(
                    gather_indices_ptr + position,
                    gl.where(valid, row // TOPK, 0),
                    mask=row_mask,
                )
            gl.store(
                scatter_indices_ptr + position,
                gl.where(valid, row, position),
                mask=row_mask,
            )
            if gate_scale_ptr is not None:
                gl.store(
                    gate_scale_ptr + position,
                    gl.where(valid, weight_smem.index(step).load(row_layout), 0.0).to(
                        OUTPUT_DTYPE
                    ),
                    mask=row_mask,
                )
    else:
        block_size_index = (pid - n_place) // SCHEDULE_PROGRAMS
        share = (pid - n_place) % SCHEDULE_PROGRAMS
        log2_block = 4 + block_size_index
        expert_blocks = gl.where(
            expert < E, (totals + ((1 << log2_block) - 1)) >> log2_block, 0
        )
        block_exclusive = gl.cumsum(expert_blocks, 0) - expert_blocks
        if share == 0:
            if block_size_index == 0:
                gl.store(slice_sizes_ptr + expert, totals, mask=expert < E)
                # Column E's exclusive offset is the valid total. Storing it
                # apart keeps the expert-range store vectorized.
                gl.store(slice_offsets_ptr + expert, exclusive, mask=expert < E)
                gl.store(slice_offsets_ptr + expert, exclusive, mask=expert == E)
            block_offsets = block_offsets_ptr + block_size_index * stride_bo + expert
            gl.store(block_offsets, block_exclusive, mask=expert < E)
            gl.store(block_offsets, block_exclusive, mask=expert == E)
        # Schedule entry b is (block << 16) | expert of the last expert whose
        # first block is at most b, or -1 past the active blocks. Column E's
        # offset is the active block count; padding columns never match.
        first_block_smem = gl.allocate_shared_memory(
            gl.int32,
            [EP],
            shared_layout,
            gl.where(expert <= E, block_exclusive, 0x7FFFFFFF),
        )
        active_blocks = gl.sum(expert_blocks, 0)
        schedule_ptr = block_schedule_ptr + block_size_index * stride_bs
        span = gl.cdiv(MAX_BLOCKS, SCHEDULE_PROGRAMS)
        span_end = gl.minimum(span * (share + 1), MAX_BLOCKS)
        fill = gl.arange(0, FILL, layout=fill_layout)
        for fill_start in range(span * share, span_end, FILL):
            block = fill_start + fill
            # Upper bound of block among the first blocks, by bisection.
            count = gl.zeros([FILL], gl.int32, layout=fill_layout)
            for step in gl.static_range(LOG2_EP):
                probe = count + (1 << (LOG2_EP - 1 - step))
                first = first_block_smem.gather(probe - 1, axis=0)
                count = gl.where(first <= block, probe, count)
            owner = count - 1
            first = first_block_smem.gather(owner, axis=0)
            gl.store(
                schedule_ptr + block,
                gl.where(block < active_blocks, ((block - first) << 16) | owner, -1),
                mask=block < span_end,
            )


def _precomputed_topk_route_large_m_gfx1250(
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    num_experts: int,
    quantize_into: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    quantize_fp8_into: (
        tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None
    ) = None,
    gate_scale: bool = True,
    gather: bool = True,
    live_rows: torch.Tensor | None = None,
) -> tuple[
    RaggedTensorMetadata,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor | None,
]:
    """Route a large batch in three launches, optionally quantizing the MoE
    input in the first.

    ``quantize_into`` is ``(x, packed, scale)`` for MXFP4 activations and
    ``quantize_fp8_into`` is ``(x, out, act_scale)`` for FP8 activations
    divided by the scalar ``act_scale`` tensor (or not scaled when ``None``).
    Without ``gate_scale`` the route weights are not gathered and ``None``
    takes their place; without ``gather`` neither are the gather rows (a
    valid row's is its scatter row // top-k).
    """
    if quantize_into is not None and quantize_fp8_into is not None:
        raise ValueError("choose one of quantize_into and quantize_fp8_into")
    if (
        topk_ids.ndim != 2
        or topk_weights.shape != topk_ids.shape
        or topk_weights.dtype not in _ROUTE_GL_DTYPE
        or not topk_ids.is_cuda
        or topk_weights.device != topk_ids.device
    ):
        raise ValueError("unsupported gfx1250 large-M precomputed route")
    tokens, topk = map(int, topk_ids.shape)
    if not (tokens > 16 and 0 < topk <= 16 and 1 <= num_experts <= 1024):
        raise ValueError("unsupported gfx1250 large-M route shape")
    if topk_ids.dtype != torch.int32:
        topk_ids = topk_ids.to(torch.int32)
    topk_ids = topk_ids.contiguous()
    topk_weights = topk_weights.contiguous()

    gates = tokens * topk
    num_chunks = triton.cdiv(gates, _LARGE_ROUTE_CHUNK)
    device = topk_ids.device
    slice_sizes = torch.empty(num_experts, dtype=torch.int32, device=device)
    slice_offsets = torch.empty(num_experts + 1, dtype=torch.int32, device=device)
    block_offsets = torch.empty(
        _ROUTE_NB,
        num_experts + 1,
        dtype=torch.int32,
        device=device,
    )
    max_blocks = RaggedTensorMetadata.max_n_blocks(num_experts, gates)
    block_schedule = torch.empty(
        _ROUTE_NB,
        max_blocks,
        dtype=torch.int32,
        device=device,
    )
    gather_indices = (
        torch.empty(gates, dtype=torch.int32, device=device) if gather else None
    )
    scatter_indices = torch.empty(gates, dtype=torch.int32, device=device)
    gate_scale = (
        torch.empty(gates, dtype=topk_weights.dtype, device=device)
        if gate_scale
        else None
    )
    chunk_counts = torch.empty(
        num_chunks, num_experts + 1, dtype=torch.int32, device=device
    )
    expert_totals = torch.empty(num_experts + 1, dtype=torch.int32, device=device)
    lanes = 32 * _LARGE_ROUTE_NUM_WARPS
    # Column E collects invalid ids.
    expert_pad = max(_route_next_pow2(num_experts + 1), lanes)

    quant_args = {}
    quant_programs = 0
    quantize = quantize_into if quantize_into is not None else quantize_fp8_into
    if quantize is not None:
        x, out = quantize[0], quantize[1]
        quant_k = int(x.shape[1])
        quant_block_m = (
            _LARGE_ROUTE_QUANT_BLOCK_M
            if quantize_into is not None
            else _LARGE_ROUTE_FP8_QUANT_BLOCK_M
        )
        quant_programs = triton.cdiv(tokens, quant_block_m) * triton.cdiv(
            quant_k, _LARGE_ROUTE_QUANT_BLOCK_K
        )
        quant_args = dict(
            x_ptr=x,
            stride_x=x.stride(0),
            q_ptr=out,
            stride_q=out.stride(0),
            QUANT_K=quant_k,
            QUANT_BLOCK_M=quant_block_m,
            QUANT_BLOCK_K=_LARGE_ROUTE_QUANT_BLOCK_K,
        )
        if quantize_into is not None:
            scale = quantize_into[2]
            quant_args.update(q_scale_ptr=scale, stride_q_scale=scale.stride(0))
        else:
            quant_args.update(QUANT_FP8=True, fp8_scale_ptr=quantize_fp8_into[2])

    _precomputed_topk_route_large_count_gfx1250_kernel[(num_chunks + quant_programs,)](
        topk_ids,
        chunk_counts,
        G=gates,
        NUM_CHUNKS=num_chunks,
        E=num_experts,
        EP=expert_pad,
        CH=_LARGE_ROUTE_CHUNK,
        live_rows=live_rows,
        NUM_WARPS=_LARGE_ROUTE_NUM_WARPS,
        M=tokens,
        num_warps=_LARGE_ROUTE_NUM_WARPS,
        **quant_args,
    )
    _precomputed_topk_route_large_scan_gfx1250_kernel[
        (triton.cdiv(num_experts + 1, _LARGE_ROUTE_SCAN_EXPERTS),)
    ](
        chunk_counts,
        expert_totals,
        NUM_CHUNKS=num_chunks,
        E=num_experts,
        ROWS=_LARGE_ROUTE_SCAN_ROWS,
        EXPERT_BLOCK=_LARGE_ROUTE_SCAN_EXPERTS,
        NUM_WARPS=_LARGE_ROUTE_SCAN_NUM_WARPS,
        num_warps=_LARGE_ROUTE_SCAN_NUM_WARPS,
    )
    _precomputed_topk_route_large_place_gfx1250_kernel[
        (
            triton.cdiv(gates, _LARGE_ROUTE_PLACE_CHUNK * _LARGE_ROUTE_PLACE_STEPS)
            + _ROUTE_NB * _LARGE_ROUTE_SCHEDULE_PROGRAMS,
        )
    ](
        topk_ids,
        topk_weights,
        chunk_counts,
        expert_totals,
        slice_sizes,
        slice_offsets,
        block_offsets,
        block_schedule,
        gather_indices,
        scatter_indices,
        gate_scale,
        G=gates,
        MAX_BLOCKS=max_blocks,
        live_rows=live_rows,
        stride_bs=block_schedule.stride(0),
        E=num_experts,
        TOPK=topk,
        EP=expert_pad,
        LOG2_EP=expert_pad.bit_length() - 1,
        CH=_LARGE_ROUTE_CHUNK,
        PCH=_LARGE_ROUTE_PLACE_CHUNK,
        STEPS=_LARGE_ROUTE_PLACE_STEPS,
        NB=_ROUTE_NB,
        SCHEDULE_PROGRAMS=_LARGE_ROUTE_SCHEDULE_PROGRAMS,
        XCD_SWIZZLE=_LARGE_ROUTE_XCD_SWIZZLE,
        OUTPUT_DTYPE=_ROUTE_GL_DTYPE[topk_weights.dtype],
        NUM_WARPS=_LARGE_ROUTE_NUM_WARPS,
        stride_bo=block_offsets.stride(0),
        num_warps=_LARGE_ROUTE_NUM_WARPS,
    )

    ragged_metadata = RaggedTensorMetadata(
        slice_sizes,
        slice_offsets,
        block_offsets,
        block_schedule,
    )
    return ragged_metadata, gather_indices, scatter_indices, gate_scale


@gluon.jit
def _topk_route_is_valid_gfx1250(
    topk_ids_ptr,
    pid_m,
    slot,
    stride_im,
    stride_ik,
    E: gl.constexpr,
    HAS_TOPK_IDS: gl.constexpr,
):
    if HAS_TOPK_IDS:
        expert = gl.load(
            topk_ids_ptr + pid_m.to(gl.int64) * stride_im + slot * stride_ik
        ).to(gl.int32)
        return (expert >= 0) & (expert < E)
    return pid_m >= 0


@gluon.jit
def _weighted_topk_reduce_gfx1250_kernel(
    flat_ptr,
    weights_ptr,
    topk_ids_ptr,
    output_ptr,
    M,
    N,
    stride_fm,
    stride_fn,
    stride_wm,
    stride_wk,
    stride_im,
    stride_ik,
    stride_om,
    stride_on,
    E: gl.constexpr,
    HAS_TOPK_IDS: gl.constexpr,
    TOPK: gl.constexpr,
    BLOCK_N: gl.constexpr,
    live_rows=None,
):
    pid = gl.program_id(0)
    num_pid_n = gl.cdiv(N, BLOCK_N)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n
    layout: gl.constexpr = gl.BlockedLayout([BLOCK_N // 32], [32], [1], [0])
    offsets_n = pid_n * BLOCK_N + gl.arange(0, BLOCK_N, layout=layout)
    mask = (pid_m < M) & (offsets_n < N)
    accumulator = gl.zeros([BLOCK_N], gl.float32, layout=layout)
    if live_rows is not None:
        if pid_m >= gl.load(live_rows):
            # No expert produced slot rows for this token.
            gl.amd.cdna5.buffer_store(
                accumulator.to(output_ptr.dtype.element_ty),
                output_ptr,
                (
                    pid_m.to(gl.int64) * stride_om + offsets_n.to(gl.int64) * stride_on
                ).to(gl.int32),
                mask=mask,
            )
            return
    for slot in gl.static_range(TOPK):
        route_valid = _topk_route_is_valid_gfx1250(
            topk_ids_ptr,
            pid_m,
            slot,
            stride_im,
            stride_ik,
            E,
            HAS_TOPK_IDS,
        )
        weight = gl.load(
            weights_ptr + pid_m.to(gl.int64) * stride_wm + slot * stride_wk
        ).to(gl.float32)
        weight = gl.where(route_valid, weight, 0.0)
        values = gl.amd.cdna5.buffer_load(
            flat_ptr,
            (
                (pid_m.to(gl.int64) * TOPK + slot) * stride_fm
                + offsets_n.to(gl.int64) * stride_fn
            ).to(gl.int32),
            mask=mask & route_valid,
            other=0.0,
        ).to(gl.float32)
        accumulator += values * weight
    gl.amd.cdna5.buffer_store(
        accumulator.to(output_ptr.dtype.element_ty),
        output_ptr,
        (pid_m.to(gl.int64) * stride_om + offsets_n.to(gl.int64) * stride_on).to(
            gl.int32
        ),
        mask=mask,
    )


def _weighted_topk_reduce_gfx1250(
    flat: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    topk_ids: torch.Tensor | None = None,
    num_experts: int | None = None,
    out: torch.Tensor | None,
    out_dtype: torch.dtype,
    live_rows: torch.Tensor | None = None,
) -> torch.Tensor:
    return _launch_weighted_topk_reduce_gfx1250(
        flat,
        topk_weights,
        block_n=128 if live_rows is not None else 256,
        topk_ids=topk_ids,
        num_experts=num_experts,
        out=out,
        out_dtype=out_dtype,
        live_rows=live_rows,
    )


def _check_live_reduction_span(matrix: torch.Tensor) -> None:
    # The reduction narrows element offsets for buffer loads and stores.
    # Bound the byte span as well, including any gaps in the caller's output.
    span = (matrix.shape[0] - 1) * matrix.stride(0) + matrix.shape[1]
    if span * matrix.element_size() > 2**31:
        raise ValueError("live-row reduction exceeds 32-bit buffer offsets")


def _launch_weighted_topk_reduce_gfx1250(
    flat: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    block_n: int,
    topk_ids: torch.Tensor | None = None,
    num_experts: int | None = None,
    out: torch.Tensor | None,
    out_dtype: torch.dtype,
    live_rows: torch.Tensor | None = None,
) -> torch.Tensor:
    if flat.ndim != 2 or topk_weights.ndim != 2:
        raise ValueError("weighted top-k reduction requires rank-2 inputs")
    tokens, topk = topk_weights.shape
    if tokens <= 0 or topk <= 0:
        raise ValueError("weighted top-k reduction requires tokens and routes")
    if flat.shape[0] != tokens * topk:
        raise ValueError("flat expert rows must equal tokens * top-k")
    if topk_ids is not None:
        if (
            topk_ids.shape != topk_weights.shape
            or topk_ids.device != flat.device
            or topk_ids.dtype != torch.int32
            or topk_ids.stride(1) != 1
            or num_experts is None
            or num_experts <= 0
        ):
            raise ValueError(
                "topk_ids must be contiguous int32 weights-shaped routes with "
                "a positive num_experts"
            )
    if (
        not flat.is_cuda
        or topk_weights.device != flat.device
        or flat.stride(1) != 1
        or topk_weights.stride(1) != 1
    ):
        raise ValueError(
            "weighted top-k inputs must be colocated GPU tensors with contiguous rows"
        )
    output_shape = (tokens, flat.shape[1])
    if out is None:
        out = torch.empty(output_shape, device=flat.device, dtype=out_dtype)
    elif (
        out.shape != output_shape
        or out.dtype != out_dtype
        or out.device != flat.device
        or out.stride(-1) != 1
    ):
        raise ValueError(
            "gfx1250 weighted top-k output must be a row-contiguous view with the "
            "requested shape, dtype, and device"
        )

    if live_rows is not None:
        _check_live_reduction_span(flat)
        _check_live_reduction_span(out)
    grid = tokens * triton.cdiv(flat.shape[1], block_n)
    _weighted_topk_reduce_gfx1250_kernel[(grid,)](
        flat,
        topk_weights,
        topk_ids,
        out,
        tokens,
        flat.shape[1],
        flat.stride(0),
        flat.stride(1),
        topk_weights.stride(0),
        topk_weights.stride(1),
        0 if topk_ids is None else topk_ids.stride(0),
        0 if topk_ids is None else topk_ids.stride(1),
        out.stride(0),
        out.stride(1),
        E=0 if num_experts is None else num_experts,
        HAS_TOPK_IDS=topk_ids is not None,
        TOPK=topk,
        BLOCK_N=block_n,
        live_rows=live_rows,
        num_warps=1,
    )
    return out


def _route_from_topk(
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    num_experts: int,
    dtype: torch.dtype | None = None,
) -> tuple[
    RaggedTensorMetadata,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    flat_ids = topk_ids.reshape(-1).to(torch.long)
    valid = (flat_ids >= 0) & (flat_ids < num_experts)
    safe_ids = torch.where(valid, flat_ids, flat_ids.new_zeros(()))
    sort_order = torch.argsort(safe_ids, stable=True)

    top_k = topk_ids.shape[1]
    gather_indx = (sort_order // top_k).to(torch.int32)
    scatter_indx = sort_order.to(torch.int32)
    gate_scal = topk_weights.reshape(-1)[sort_order]
    gate_scal = torch.where(valid[sort_order], gate_scal, torch.zeros_like(gate_scal))
    if dtype is not None and gate_scal.dtype != dtype:
        gate_scal = gate_scal.to(dtype)

    col_sum = torch.zeros((num_experts,), dtype=torch.int32, device=safe_ids.device)
    col_sum.scatter_add_(0, safe_ids, valid.to(torch.int32))
    ragged_metadata = make_ragged_tensor_metadata(col_sum, int(sort_order.numel()))
    return ragged_metadata, gather_indx, scatter_indx, gate_scal


def _uses_small_route(topk_ids: torch.Tensor, num_experts: int) -> bool:
    return (
        0 < topk_ids.shape[0]
        and topk_ids.numel() <= _SMALL_ROUTE_MAX_GATES
        and num_experts <= 1024
    )


def _uses_staged_route(topk_ids: torch.Tensor, num_experts: int) -> bool:
    return (
        topk_ids.shape[0] > 16
        and 0 < topk_ids.shape[1] <= 16
        and 1 <= num_experts <= 1024
    )


def _precomputed_topk_route_mxfp4(
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    num_experts: int,
    hidden_states: torch.Tensor,
    gate_scale: bool = True,
):
    """Route and quantize the MoE input to MXFP4.

    Returns the ``_precomputed_topk_route`` tuple followed by the packed
    values and scales of ``launch_triton_quantize_mxfp4_activation_gfx1250``.
    Multi-token routes quantize in extra programs of a routing launch: the
    one-launch route up to its gate limit, then the staged route's count
    launch. Other batches launch the standalone quantizer. Without
    ``gate_scale`` the staged route returns ``None`` for the route weights.
    """
    tokens, k = map(int, hidden_states.shape)
    if (
        tokens > 1
        and hidden_states.dtype in (torch.bfloat16, torch.float16)
        and hidden_states.stride(1) == 1
        and k % MXFP4_BLOCK == 0
    ):
        route_kwargs = {}
        if _uses_small_route(topk_ids, num_experts):
            route_fn = _precomputed_topk_route_small_m_gfx1250
        elif _uses_staged_route(topk_ids, num_experts):
            route_fn = _precomputed_topk_route_large_m_gfx1250
            route_kwargs = dict(gate_scale=gate_scale)
        else:
            route_fn = None
        if route_fn is not None:
            packed = torch.empty(
                (tokens, k // 2), dtype=torch.uint8, device=hidden_states.device
            )
            scale = empty_mxfp4_activation_scale(tokens, k, hidden_states.device)
            route = route_fn(
                topk_weights,
                topk_ids,
                num_experts,
                quantize_into=(hidden_states, packed, scale),
                **route_kwargs,
            )
            return (*route, packed, scale)
    route = _precomputed_topk_route(topk_weights, topk_ids, num_experts)
    return (*route, *launch_triton_quantize_mxfp4_activation_gfx1250(hidden_states))


def _precomputed_topk_route_fp8(
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    num_experts: int,
    hidden_states: torch.Tensor,
    act_scale: torch.Tensor | None,
    gate_scale: bool = True,
    gather: bool = True,
    live_rows: torch.Tensor | None = None,
):
    """Route and cast the MoE input to FP8 E4M3 divided by ``act_scale``.

    Returns the ``_precomputed_topk_route`` tuple followed by the FP8 input.
    Multi-token batches cast in spare programs of a routing launch: the
    one-launch route up to its gate limit (in graph captures, up to the
    lower limits of ``_FP8_GRAPH_SMALL_ROUTE_MAX_GATES``), then the staged
    route's count launch. Other batches launch the standalone cast. Without
    ``gate_scale`` the staged route skips the route weights and returns
    ``None`` for them, and without ``gather`` likewise the gather rows.
    """
    if (
        hidden_states.shape[0] > 1
        and hidden_states.dtype in (torch.bfloat16, torch.float16)
        and hidden_states.stride(1) == 1
        and (act_scale is None or isinstance(act_scale, torch.Tensor))
    ):
        route_kwargs = {}
        max_small_gates = _SMALL_ROUTE_MAX_GATES
        if torch.cuda.is_current_stream_capturing():
            max_small_gates = _FP8_GRAPH_SMALL_ROUTE_MAX_GATES.get(
                (num_experts, int(topk_ids.shape[-1])), max_small_gates
            )
        if (
            _uses_small_route(topk_ids, num_experts)
            and live_rows is None
            and topk_ids.numel() <= max_small_gates
        ):
            route_fn = _precomputed_topk_route_small_m_gfx1250
        elif _uses_staged_route(topk_ids, num_experts):
            route_fn = _precomputed_topk_route_large_m_gfx1250
            route_kwargs = dict(gate_scale=gate_scale, gather=gather)
            if live_rows is not None:
                route_kwargs["live_rows"] = live_rows
        else:
            route_fn = None
        if route_fn is not None:
            x_fp8 = torch.empty_like(hidden_states, dtype=torch.float8_e4m3fn)
            route = route_fn(
                topk_weights,
                topk_ids,
                num_experts,
                quantize_fp8_into=(hidden_states, x_fp8, act_scale),
                **route_kwargs,
            )
            return (*route, x_fp8)
    route = _precomputed_topk_route(topk_weights, topk_ids, num_experts)
    return (*route, _quantize_fp8_activation(hidden_states, act_scale))


def _precomputed_topk_route(
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    num_experts: int,
):
    if _uses_small_route(topk_ids, num_experts):
        return _precomputed_topk_route_small_m_gfx1250(
            topk_weights,
            topk_ids,
            num_experts,
        )
    if _uses_staged_route(topk_ids, num_experts):
        return _precomputed_topk_route_large_m_gfx1250(
            topk_weights,
            topk_ids,
            num_experts,
        )
    return _route_from_topk(
        topk_weights,
        topk_ids,
        num_experts,
        dtype=topk_weights.dtype,
    )


# Prefill tiles for FP8 activations, measured at 8192-token chunks, 896
# experts, top-16, so ~146 rows per expert. Neither GEMM saturates WMMA,
# TDM, LDS or HBM; each program runs its load, LDS and WMMA phases mostly back
# to back, so the tiles are chosen for how many programs stay resident and
# how well they share L2.
# - gate/up (K=3584): with four warps each wave needs ~560 VGPRs, so a WGP
#   holds one program. Eight warps need ~170 VGPRs each, and two programs fit
#   in LDS, putting four waves on each SIMD.
# - down (K=384): 128-wide K steps cover K exactly, where 256-wide steps
#   spend a quarter of the WMMAs on zero padding, and halve the operand ring
#   so four programs fit in LDS.
# - Workgroups are dispatched round-robin over the XCDs. xcd_swizzle=8 gives
#   each XCD a contiguous run of tiles, so the M tiles reading one expert's
#   weights and the N tiles reading one activation tile share an L2.
_PREFILL_GATE_UP_TILES = {
    "block_n": 256,
    "block_k": 256,
    "num_warps": 8,
    "num_buffers": 3,
    "xcd_swizzle": 8,
}
_PREFILL_DOWN_TILES = {
    "block_n": 256,
    "block_k": 128,
    "num_warps": 4,
    "num_buffers": 3,
    "xcd_swizzle": 8,
}
# Updates of those tiles by (experts, hidden, intermediate per partition,
# top-k, SiTU): the gate/up and down updates, and the routed rows per expert
# below which the down and the gate/up projections take 32-row tiles. Kimi K3
# TP8: one M tile per swizzle group (GROUP_M 1) runs an expert's N tiles back
# to back on one XCD, and four gate/up warps (32x128 per warp instead of
# 32x64) need fewer LDS operand reads per WMMA.
_PREFILL_FP8_SHAPE_TILES = {
    (896, 3584, 384, 16, True): (
        {"group_m": 1, "num_warps": 4},
        {"group_m": 1},
        24,
        28,
    ),
}

# MXFP4 activations (A4W4) take eight warps, a two-buffer ring and the XCD
# swizzle for both projections, and 128-column gate/up tiles. Against the
# four-warp, three-buffer 256-column tile both projections used before, each
# step added in that order measured faster or even. From there a third buffer,
# four warps, 128-wide K steps, 32- or 128-row tiles, a narrower swizzle and
# other down widths all measured slower or even.
_PREFILL_MXFP4_ACTIVATION_GATE_UP_TILES = {
    "block_n": 128,
    "block_k": 256,
    "num_warps": 8,
    "num_buffers": 2,
    "xcd_swizzle": 8,
}
_PREFILL_MXFP4_ACTIVATION_DOWN_TILES = {
    "block_n": 256,
    "block_k": 256,
    "num_warps": 8,
    "num_buffers": 2,
    "xcd_swizzle": 8,
}

# Programs per CU from which a decode down projection pairs its N tiles. Many
# experts with a row or two each launch tens of 26 KB programs per CU; one
# program streaming two N tiles through one TDM ring measured 35.0 -> 31.8 us
# at 16 Kimi K3 requests, while a single request has too few programs to pair.
_DECODE_PAIR_N_TILES_PROGRAMS_PER_CU = 16

# N tiles per decode down program by batch size, per shape (Kimi K3 TP8).
# Key: (experts, hidden, intermediate per partition, top-k).
_DECODE_DOWN_N_TILES: dict[
    tuple[int, int, int, int], tuple[tuple[int, int, int], ...]
] = {
    (896, 3584, 384, 16): (
        (1, 4, 1),
        (5, 8, 2),
        (9, 24, 4),
        (25, 40, 2),
        (41, 1 << 30, 4),
    ),
}

# Decode GEMMs, as (experts, K, N) of their weights, that stream the weights
# with non-temporal (".cs") loads from the given number of rows (routes) on:
# each expert's weights are read once, and caching them evicts the activation
# rows that every program rereads. Kimi K3 TP8 gate/up and down.
_DECODE_STREAMED_WEIGHTS: dict[tuple[int, int, int], int] = {
    (896, 3584, 768): 1,
    (896, 384, 3584): 7 * 16,
}


def _decode_w_cache_modifier(num_experts: int, k: int, n: int, rows: int) -> str:
    min_rows = _DECODE_STREAMED_WEIGHTS.get((num_experts, k, n))
    return ".cs" if min_rows is not None and rows >= min_rows else ""


# Decode GEMMs, as (experts, K, N) of their weights, that store their output
# rows non-temporally (".cs") from the given number of rows on. The Kimi K3
# TP8 down writes 15 MB or more of route rows there, read once by the weighted
# sum.
_DECODE_STREAMED_OUTPUTS: dict[tuple[int, int, int], int] = {
    (896, 384, 3584): 138 * 16,
}


def _decode_y_cache_modifier(num_experts: int, k: int, n: int, rows: int) -> str:
    min_rows = _DECODE_STREAMED_OUTPUTS.get((num_experts, k, n))
    return ".cs" if min_rows is not None and rows >= min_rows else ""


def _decode_down_n_tiles(
    rows: int,
    num_experts: int,
    n: int,
    block_n: int,
    device: torch.device,
    k: int | None = None,
    top_k: int | None = None,
) -> int:
    if k is not None and top_k:
        for lo, hi, n_tiles in _DECODE_DOWN_N_TILES.get((num_experts, n, k, top_k), ()):
            if lo <= rows // top_k <= hi:
                return n_tiles
    block_m = _resolve_block_m(True, rows, num_experts)
    n_tiles = triton.cdiv(n, block_n)
    programs = RaggedTensorMetadata.n_blocks(num_experts, rows, block_m) * n_tiles
    cus = torch.cuda.get_device_properties(device).multi_processor_count
    if n_tiles % 2 == 0 and programs >= _DECODE_PAIR_N_TILES_PROGRAMS_PER_CU * cus:
        return 2
    return 1


def _launch_decode_routes_down(
    x: torch.Tensor,
    w: torch.Tensor,
    w_mx_scale: torch.Tensor,
    bias: torch.Tensor | None,
    topk_ids: torch.Tensor,
    *,
    x_global_scale: torch.Tensor | None,
    out_dtype: torch.dtype,
    n_tiles: int,
) -> torch.Tensor:
    """Decode down GEMM of up to 16 tokens' route-ordered rows, read straight
    from their top-k ids; returns ``(rows, N)`` in route order, as the routed
    down GEMM scatters it."""
    tokens, top_k = map(int, topk_ids.shape)
    rows, k = map(int, x.shape)
    if rows != tokens * top_k or x.dtype != torch.float8_e4m3fn or x.stride(1) != 1:
        raise ValueError("x must be the K-contiguous E4M3 rows of every route")
    if not 0 < tokens <= 16:
        raise ValueError(f"the route-major down takes 1 to 16 tokens, got {tokens}")
    tiles = decode_tile_config(k)
    block_n, block_k = tiles["block_n"], tiles["block_k"]
    kplane_rows = int(getattr(w, "kplane_rows", 0))
    n = int(w.shape[-1])
    if kplane_rows and (
        kplane_rows != n
        or int(w.kplane_bytes) != block_k // 2
        or k % block_k
        or n % block_n
    ):
        raise ValueError("K-plane down weights must hold one decode K step per plane")
    w_mx_scale = _raw(w_mx_scale)
    y = torch.empty((rows, n), device=x.device, dtype=out_dtype)
    grid_n = triton.cdiv(triton.cdiv(n, block_n), n_tiles)
    _matmul_decode_routes[(rows * grid_n,)](
        y,
        y.stride(0),
        x,
        x.stride(0),
        _as_scalar_scale(x_global_scale, "x_global_scale", x.device),
        w,
        *w.stride(),
        w_mx_scale,
        *w_mx_scale.stride(),
        bias,
        None if bias is None else bias.stride(0),
        topk_ids,
        tokens,
        N=n,
        K=k,
        TOPK=top_k,
        N_EXPTS_TOT=int(w.shape[0]),
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        NUM_BUFFERS=tiles["num_buffers"],
        N_TILES=n_tiles,
        W_KPLANE_ROWS=kplane_rows,
        INDEX_TYPE=gl.int16 if rows <= _UINT16_MAX else gl.int32,
        NUM_WARPS=tiles["num_warps"],
        W_CACHE_MODIFIER=_decode_w_cache_modifier(int(w.shape[0]), k, n, rows),
        REUSE_X=(
            tokens == 8
            and n_tiles == 2
            and kplane_rows == n
            and bias is None
            and top_k == 16
            and k == 384
            and n == 3584
            and int(w.shape[0]) == 896
            and out_dtype == torch.bfloat16
        ),
        num_warps=tiles["num_warps"],
    )
    return y


# Batch sizes at which the decode MoE uses GEMMs that read each expert's rows
# straight from the top-k ids, without the routing launch, and the gate/up K
# tile and ring depth and the down N tiles of those GEMMs. Casting the token
# rows to E4M3 in their ring slots fits four three-slot programs per CU
# instead of three; at 16 tokens two in-place slots with their W padded every
# 512 bytes fit six per CU, so every program runs in one wave.
# Key: (experts, hidden, intermediate per partition, top-k, SiTU activation,
# K-plane gate/up weights); entries (first tokens, last tokens, gate/up K
# tile, ring slots, down N tiles, E4M3 cast in place).
_ROUTE_FREE_DECODE: dict[
    tuple[int, int, int, int, bool, bool],
    tuple[tuple[int, int, int, int, int, bool], ...],
] = {
    (896, 3584, 384, 16, True, False): (
        (1, 4, 256, 4, 1, False),
        (5, 6, 256, 4, 2, False),
        (7, 8, 256, 3, 2, False),
    ),
    (896, 3584, 384, 16, True, True): (
        (1, 1, 512, 4, 1, False),
        (2, 5, 512, 3, 1, False),
        (6, 8, 256, 4, 2, False),
        (9, 10, 256, 3, 2, True),
        (11, 12, 256, 3, 4, True),
        (13, 15, 256, 2, 4, False),
        (16, 16, 256, 2, 4, True),
    ),
}


def _route_free_decode_moe(
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
    *,
    projected_fp8: torch.Tensor | None = None,
    w13_mx_scale: torch.Tensor,
    w2_mx_scale: torch.Tensor,
    w13_bias: torch.Tensor | None,
    w2_bias: torch.Tensor | None,
    activation: str,
    swiglu_alpha: float,
    swiglu_limit: float,
    swiglu_beta: float,
    situ_beta: float,
    situ_linear_beta: float,
    out_dtype: torch.dtype,
    out: torch.Tensor | None,
    allow_weighted_slots: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None:
    """The FP8-activation decode MoE without its routing launch at the batch
    sizes ``_ROUTE_FREE_DECODE`` lists, else None. Each GEMM row has the bits
    of the routed launch's, so the output does too."""
    w13_raw = _raw(w13_weight)
    tokens, top_k = map(int, topk_ids.shape)
    shape = (
        int(w13_raw.shape[0]),
        int(hidden_states.shape[-1]),
        int(w13_raw.shape[-1]) // 2,
        top_k,
        activation == "situ",
    )
    kplane = bool(getattr(w13_raw, "kplane_bytes", 0))
    tiles = [
        (block_k, buffers, n_tiles, x_in_place)
        for lo, hi, block_k, buffers, n_tiles, x_in_place in _ROUTE_FREE_DECODE.get(
            (*shape, kplane), ()
        )
        if lo <= tokens <= hi
    ]
    if (
        not tiles
        or hidden_states.ndim != 2
        or hidden_states.dtype not in (torch.bfloat16, torch.float16)
        or hidden_states.stride(1) != 1
    ):
        return None
    block_k, num_buffers, n_tiles, x_in_place = tiles[0]
    # Imported here because warp_pipelined imports this module.
    from tokenspeed_kernel_amd.ops.gfx1250.moe.mxfp4 import warp_pipelined

    # The routed launch divides the gate activation approximately only where
    # its warp-pipelined kernel took over from A8W4.
    approximate, _ = warp_pipelined.select_warp_pipelined_gemms(*shape, tokens)
    intermediate = warp_pipelined.launch_gluon_moe_decode_routes_gate_up_gfx1250(
        hidden_states,
        w13_raw,
        _raw(w13_mx_scale),
        w13_bias,
        topk_ids,
        projected_fp8=projected_fp8,
        x_global_scale=getattr(w13_weight, "act_scale", None),
        y_global_scale=getattr(w2_weight, "act_scale", None),
        activation=warp_pipelined.make_activation(
            activation,
            swiglu_alpha=swiglu_alpha,
            swiglu_limit=swiglu_limit,
            swiglu_beta=swiglu_beta,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
        ),
        exact_activation=not approximate,
        block_k=block_k,
        num_buffers=num_buffers,
        x_in_place=x_in_place,
    )
    flat = _launch_decode_routes_down(
        intermediate,
        _raw(w2_weight),
        w2_mx_scale,
        w2_bias,
        topk_ids,
        x_global_scale=getattr(w2_weight, "act_scale", None),
        out_dtype=out_dtype,
        n_tiles=n_tiles,
    )
    if (
        allow_weighted_slots
        and tokens <= 8
        and shape == (896, 3584, 384, 16, True)
        and flat.dtype == torch.bfloat16
        and flat.shape == (tokens * 16, 3584)
        and flat.is_contiguous()
    ):
        return flat, topk_weights
    # Paired down tiles at eight rows populate 224 waves in the final
    # reduction with 128 columns per wave, up from 112 with 256 columns.
    narrow = tokens == 8 and n_tiles == 2 and out_dtype == torch.bfloat16
    return _launch_weighted_topk_reduce_gfx1250(
        flat,
        topk_weights,
        block_n=128 if narrow else 256,
        out=out,
        out_dtype=out_dtype,
    )


# Row pitch in bytes of the scales the decode GEMM epilogue writes. Every
# N tile stores a few bytes into each row; with packed 18-byte rows those
# partial writes pile onto the same lines and cost the HBM-bound decode GEMM
# a microsecond at 16 requests. Prefill measured best with packed rows.
_DECODE_EPILOGUE_SCALE_ROW_ALIGN = 256


def _raw(tensor: torch.Tensor | Tensor) -> torch.Tensor:
    return tensor.storage.data if isinstance(tensor, Tensor) else tensor


def gluon_mxfp_precomputed_mxfp4_fused_moe(
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
    *,
    projected_fp8: torch.Tensor | None = None,
    w13_mx_scale: torch.Tensor,
    w2_mx_scale: torch.Tensor,
    activation_dtype: str,
    w13_bias: Optional[torch.Tensor] = None,
    w2_bias: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    activation: str = "swiglu",
    swiglu_alpha: float = 1.702,
    swiglu_limit: float = 7.0,
    swiglu_beta: float = 1.0,
    situ_beta: float = 4.0,
    situ_linear_beta: float = 25.0,
    decode: bool = False,
    block_m: int | None = None,
    out: torch.Tensor | None = None,
    partial_tdm: bool = False,
    live_rows: torch.Tensor | None = None,
    allow_weighted_slots: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Dispatch + combine for gfx1250 MXFP4-weight MoE with precomputed top-k.

    Args:
        projected_fp8: Optional unscaled E4M3 copy of eight BF16 gate input rows.
        hidden_states: Token activations in bf16/fp16/fp8, shaped
            ``(n_tokens, hidden_size)``. The MXFP4 path takes bf16/fp16 only.
        topk_weights: Route weights, shaped ``(n_tokens, top_k)``.
        topk_ids: Expert ids, shaped ``(n_tokens, top_k)``.
        w13_weight: gfx1250-preprocessed interleaved gate/up expert weight.
        w2_weight: gfx1250-preprocessed down-projection expert weight.
        w13_mx_scale: gfx1250-swizzled MXFP4 scale for ``w13_weight``.
        w2_mx_scale: gfx1250-swizzled MXFP4 scale for ``w2_weight``.
        activation_dtype: ``"fp8"`` feeds both projections FP8 activations
            with the weights' static per-tensor scales. ``"mxfp4"`` quantizes
            the input and the BF16 intermediate to MXFP4 with dynamic
            per-32-value e8m0 scales.
        w13_bias: Optional expert bias for the gate/up projection.
        w2_bias: Optional expert bias for the down projection.
        out_dtype: Final output dtype.
        activation: Fused gate activation, either ``"swiglu"``/``"silu"`` or
            ``"situ"``.
        swiglu_alpha: SwiGLU gate scale.
        swiglu_limit: Optional SwiGLU clamp limit; ``0`` disables clamping.
        swiglu_beta: SwiGLU linear branch offset.
        situ_beta: SiTU gate clamp.
        situ_linear_beta: SiTU linear-branch clamp.
        decode: Select the small-M decode kernel for both MoE projections.
            With FP8 activations, each projection runs on the warp-pipelined
            kernels instead where ``select_warp_pipelined_gemms`` measured
            them more than 10% faster.
        block_m: Optional row-tile override; unset values resolve per projection.
        out: Optional destination tensor for the finalized expert output.
        partial_tdm: Fuse each projection's operand loads into one TDM
            operation issued by half the warps.
        live_rows: Optional device count of the prefix to route in a padded
            FP8 prefill. The caller guarantees zero outputs for the suffix.

    Returns:
        With allow_weighted_slots, eligible decode shapes may return the
        unweighted expert rows and FP32 weights. Otherwise a tensor shaped ``(n_tokens, hidden_size)``.
    """
    if activation_dtype not in ("fp8", "mxfp4"):
        raise ValueError(
            "gfx1250 Gluon MXFP4 MoE supports activation_dtype 'fp8' or "
            f"'mxfp4', got {activation_dtype!r}"
        )
    if topk_ids.ndim != 2:
        raise ValueError(f"topk_ids must be rank-2, got {tuple(topk_ids.shape)}")
    if topk_weights.shape != topk_ids.shape:
        raise ValueError(
            "topk_weights and topk_ids must have the same shape, got "
            f"{tuple(topk_weights.shape)} and {tuple(topk_ids.shape)}"
        )

    w13_raw = w13_weight.storage.data if isinstance(w13_weight, Tensor) else w13_weight
    if not isinstance(w13_raw, torch.Tensor) or w13_raw.ndim != 3:
        raise ValueError("w13_weight must expose a rank-3 expert weight tensor")
    num_experts = int(w13_raw.shape[0])
    if num_experts <= 0:
        raise ValueError(f"num_experts must be positive, got {num_experts}")
    if live_rows is not None and (
        decode
        or activation_dtype != "fp8"
        or activation != "situ"
        or num_experts != 896
        or topk_ids.shape != (hidden_states.shape[0], 16)
        or hidden_states.shape[0] not in (1536, 2048, 3072)
        or hidden_states.shape[1] != 3584
        or hidden_states.dtype != torch.bfloat16
        or hidden_states.stride(1) != 1
        or w13_bias is not None
        or w2_bias is not None
        or live_rows.device != hidden_states.device
        or live_rows.dtype != torch.int32
        or live_rows.numel() != 1
        or not _uses_staged_route(topk_ids, num_experts)
        or not (
            getattr(w13_weight, "act_scale", None) is None
            or isinstance(w13_weight.act_scale, torch.Tensor)
        )
    ):
        raise ValueError(
            "live rows require a device int32 count and staged SiTU prefill"
        )
    # Set by kplane_mxfp4_weight_gfx1250 on gate/up weights stored in K planes.
    w13_plane_bytes = int(getattr(w13_raw, "kplane_bytes", 0))

    topk_ids = topk_ids.to(device=hidden_states.device, dtype=torch.int32).contiguous()
    topk_weights = topk_weights.to(
        device=hidden_states.device, dtype=torch.float32
    ).contiguous()

    if (
        activation_dtype == "fp8"
        and decode
        and block_m is None
        and not partial_tdm
        and 0 < topk_ids.numel() <= 16 * num_experts
    ):
        route_free = _route_free_decode_moe(
            hidden_states,
            topk_weights,
            topk_ids,
            w13_weight,
            w2_weight,
            projected_fp8=projected_fp8,
            w13_mx_scale=w13_mx_scale,
            w2_mx_scale=w2_mx_scale,
            w13_bias=w13_bias,
            w2_bias=w2_bias,
            activation=activation,
            swiglu_alpha=swiglu_alpha,
            swiglu_limit=swiglu_limit,
            swiglu_beta=swiglu_beta,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            out_dtype=out_dtype,
            out=out,
            allow_weighted_slots=allow_weighted_slots,
        )
        if route_free is not None:
            return route_free

    if activation == "situ":
        fused_activation = FusedActivation(
            FnSpecs("situ", None, ("beta", "linear_beta"), reduction_n=2),
            (float(situ_beta), float(situ_linear_beta)),
        )
    elif activation == "silu":
        fused_activation = FusedActivation(
            FnSpecs("swiglu", swiglu_fn, ("alpha", "limit", "beta"), reduction_n=2),
            (1.0, 0.0, 0.0),
        )
    elif activation == "swiglu":
        fused_activation = FusedActivation(
            FnSpecs("swiglu", swiglu_fn, ("alpha", "limit", "beta"), reduction_n=2),
            (float(swiglu_alpha), float(swiglu_limit), float(swiglu_beta)),
        )
    else:
        raise ValueError(
            "gfx1250 Gluon MXFP4 MoE supports activation 'silu', "
            f"'swiglu', or 'situ', got {activation!r}"
        )
    gate_up_block_m = down_block_m = block_m
    cached_weight_launch = False
    if decode:
        gate_up_tiles = decode_tile_config(int(hidden_states.shape[-1]))
        # The down projection reduces over the activation's half of W13's N.
        down_tiles = decode_tile_config(int(w13_raw.shape[-1]) // 2)
        if activation_dtype == "fp8":
            # Pairing is tuned on FP8 activations; MXFP4 keeps one tile.
            w2_raw = (
                w2_weight.storage.data if isinstance(w2_weight, Tensor) else w2_weight
            )
            down_tiles["n_tiles"] = _decode_down_n_tiles(
                int(topk_ids.numel()),
                num_experts,
                int(w2_raw.shape[-1]),
                down_tiles["block_n"],
                hidden_states.device,
                k=int(w13_raw.shape[-1]) // 2,
                top_k=int(topk_ids.shape[1]),
            )
    else:
        if activation_dtype == "fp8":
            gate_up_tiles = _PREFILL_GATE_UP_TILES
            down_tiles = _PREFILL_DOWN_TILES
            shape_tiles = _PREFILL_FP8_SHAPE_TILES.get(
                (
                    num_experts,
                    int(hidden_states.shape[-1]),
                    int(w13_raw.shape[-1]) // 2,
                    int(topk_ids.shape[1]),
                    activation == "situ",
                )
            )
            if shape_tiles is not None:
                gate_up_update, down_update, small_down_rows, small_gate_up_rows = (
                    shape_tiles
                )
                gate_up_tiles = {**gate_up_tiles, **gate_up_update}
                down_tiles = {**down_tiles, **down_update}
                if block_m is None:
                    if topk_ids.numel() < small_down_rows * num_experts:
                        down_block_m = 32
                    if topk_ids.numel() < small_gate_up_rows * num_experts:
                        gate_up_block_m = 32
                # These shapes launch their prefill GEMMs from the weights'
                # cached part of the launch, which saves host time per call.
                cached_weight_launch = (
                    block_m is None
                    and not partial_tdm
                    and w13_bias is None
                    and w2_bias is None
                    and _has_prefill_weight_launch(w13_weight)
                    and _has_prefill_weight_launch(w2_weight)
                )
        else:
            gate_up_tiles = _PREFILL_MXFP4_ACTIVATION_GATE_UP_TILES
            down_tiles = _PREFILL_MXFP4_ACTIVATION_DOWN_TILES
    if w13_plane_bytes:
        # The A8W4 and A4W4 GEMMs step K-plane weights one plane at a time.
        gate_up_tiles = {**gate_up_tiles, "block_k": 2 * w13_plane_bytes}
    launch = dict(block_m=block_m, decode=decode, partial_tdm=partial_tdm)
    use_wp_gate_up = use_wp_down = exact_wp_gate_up = False
    # Pinned tiles or a decode choice other than the measured one select the
    # A8W4 kernels as given.
    tokens, top_k = map(int, topk_ids.shape)
    measured_decode = 0 < tokens * top_k <= 16 * num_experts
    if (
        activation_dtype == "fp8"
        and block_m is None
        and not partial_tdm
        and decode == measured_decode
    ):
        # Imported here because warp_pipelined imports this module.
        from tokenspeed_kernel_amd.ops.gfx1250.moe.mxfp4 import warp_pipelined

        use_wp_gate_up, use_wp_down = warp_pipelined.select_warp_pipelined_gemms(
            num_experts,
            int(hidden_states.shape[-1]),
            int(w13_raw.shape[-1]) // 2,
            top_k,
            activation == "situ",
            tokens,
        )
        # One plane per K step is slow for a decode gate/up; the
        # warp-pipelined kernel loads a K tile's planes together and, with
        # the exact activation, writes the A8W4 kernel's bits.
        exact_wp_gate_up = decode and bool(w13_plane_bytes) and not use_wp_gate_up
    # A route row is token * top_k + slot, so >> log2(top_k) is its token.
    gather_shift = (
        top_k.bit_length() - 1
        if cached_weight_launch
        and not (use_wp_gate_up or exact_wp_gate_up)
        and top_k & (top_k - 1) == 0
        and topk_ids.numel() >= _PREFILL_GATHER_SHIFT_MIN_ROWS
        else 0
    )
    if activation_dtype == "mxfp4":
        (
            ragged_metadata,
            gather_indx,
            scatter_indx,
            _gate_scal,
            x_mxfp4,
            x_mx_scale,
        ) = _precomputed_topk_route_mxfp4(
            topk_weights, topk_ids, num_experts, hidden_states, gate_scale=False
        )
    else:
        ragged_metadata, gather_indx, scatter_indx, _gate_scal, x_fp8 = (
            _precomputed_topk_route_fp8(
                topk_weights,
                topk_ids,
                num_experts,
                hidden_states,
                getattr(w13_weight, "act_scale", None),
                gate_scale=False,
                gather=not gather_shift,
                live_rows=live_rows,
            )
        )
    if activation_dtype == "mxfp4":
        intermediate, intermediate_mx_scale = gluon_mxfp_ragged_matmul(
            x_mxfp4,
            w13_weight,
            w13_bias,
            w_mx_scale=w13_mx_scale,
            x_mx_scale=x_mx_scale,
            x_format="e2m1",
            a_ragged_metadata=ragged_metadata,
            gather_indx=gather_indx,
            fused_activation=fused_activation,
            scale_preshuffle=True,
            mxfp4_output=True,
            **gate_up_tiles,
            **launch,
        )
        stage2_kwargs = dict(
            x_scale=intermediate_mx_scale, x_format="e2m1", x_global_scale=None
        )
    else:
        # The second matmul wants its activation in FP8, so the first one
        # divides by that scale and casts in its epilogue. Quantizing
        # separately would re-read and rewrite the whole intermediate for no
        # other reason.
        if use_wp_gate_up or exact_wp_gate_up:
            intermediate = warp_pipelined.launch_warp_pipelined_gate_up(
                x_fp8,
                w13_raw,
                _raw(w13_mx_scale),
                w13_bias,
                ragged_metadata,
                gather_indx,
                x_global_scale=w13_weight.act_scale,
                y_global_scale=w2_weight.act_scale,
                activation=warp_pipelined.make_activation(
                    activation,
                    swiglu_alpha=swiglu_alpha,
                    swiglu_limit=swiglu_limit,
                    swiglu_beta=swiglu_beta,
                    situ_beta=situ_beta,
                    situ_linear_beta=situ_linear_beta,
                ),
                decode=decode,
                exact_activation=exact_wp_gate_up,
            )
        elif cached_weight_launch:
            intermediate = _launch_prefill_matmul(
                x_fp8,
                w13_weight,
                w13_mx_scale,
                ragged_metadata,
                gather_indx=scatter_indx if gather_indx is None else gather_indx,
                gather_shift=gather_shift if gather_indx is None else 0,
                fused_activation=fused_activation,
                x_global_scale=w13_weight.act_scale,
                y_global_scale=w2_weight.act_scale,
                out_dtype=torch.float8_e4m3fn,
                block_m=gate_up_block_m,
                **gate_up_tiles,
            )
        else:
            intermediate = gluon_mxfp_ragged_matmul(
                x_fp8,
                w13_weight,
                w13_bias,
                w_mx_scale=w13_mx_scale,
                x_format="e4m3",
                x_global_scale=w13_weight.act_scale,
                y_global_scale=w2_weight.act_scale,
                a_ragged_metadata=ragged_metadata,
                gather_indx=gather_indx,
                out_dtype=torch.float8_e4m3fn,
                fused_activation=fused_activation,
                scale_preshuffle=True,
                **gate_up_tiles,
                **{**launch, "block_m": gate_up_block_m},
            )
        stage2_kwargs = dict(x_format="e4m3", x_global_scale=w2_weight.act_scale)
    if use_wp_down:
        flat = warp_pipelined.launch_warp_pipelined_down(
            intermediate,
            _raw(w2_weight),
            _raw(w2_mx_scale),
            w2_bias,
            ragged_metadata,
            scatter_indx,
            x_global_scale=w2_weight.act_scale,
            out_dtype=out_dtype,
            decode=decode,
        )
    elif cached_weight_launch:
        flat = _launch_prefill_matmul(
            intermediate,
            w2_weight,
            w2_mx_scale,
            ragged_metadata,
            scatter_indx=scatter_indx,
            x_global_scale=w2_weight.act_scale,
            out_dtype=out_dtype,
            block_m=down_block_m,
            **down_tiles,
        )
    else:
        flat = gluon_mxfp_combine(
            intermediate,
            w2_weight,
            w2_mx_scale,
            **stage2_kwargs,
            bias=w2_bias,
            a_ragged_metadata=ragged_metadata,
            scatter_indx=scatter_indx,
            out_dtype=out_dtype,
            **down_tiles,
            scale_load_mode="swizzle",
            **{**launch, "block_m": down_block_m},
        )
    if (
        allow_weighted_slots
        and decode
        and activation_dtype == "fp8"
        and activation == "situ"
        and live_rows is None
        and not partial_tdm
        and 30 <= tokens <= 126
        and tokens % 6 == 0
        and num_experts == 896
        and top_k == 16
        and hidden_states.shape == (tokens, 3584)
        and int(w13_raw.shape[-1]) == 768
        and flat.shape == (tokens * 16, 3584)
        and flat.dtype == torch.bfloat16
        and flat.is_contiguous()
        and topk_weights.shape == (tokens, 16)
        and topk_weights.dtype == torch.float32
        and topk_weights.is_contiguous()
        and topk_weights.device == flat.device
    ):
        return flat, topk_weights
    return _weighted_topk_reduce_gfx1250(
        flat,
        topk_weights,
        # Serving top-k is valid by construction. Invalid-ID masking stays on
        # the public reduce helper; applying it to every prefill token made
        # C1/C16 prefill substantially slower than the last accepted gate.
        out=out,
        out_dtype=out_dtype,
        live_rows=live_rows,
    )


def gluon_mxfp_ragged_matmul(
    x: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    w_mx_scale: torch.Tensor,
    x_global_scale: torch.Tensor | float | None = None,
    y_global_scale: torch.Tensor | float | None = None,
    x_mx_scale: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    x_format: str = "e4m3",
    a_ragged_metadata=None,
    gather_indx=None,
    scatter_indx=None,
    fused_activation=None,
    n_tokens=None,
    n_expts_act=None,
    mxfp4_output: bool = False,
    **extra_kwargs,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Tokenspeed-style wrapper around ``matmul`` for routed MoE calls.

    With ``mxfp4_output`` the result is returned as ``(packed, scale)``, laid
    out like ``launch_triton_quantize_mxfp4_activation_gfx1250`` output.
    """
    if out_dtype is None:
        out_dtype = x.dtype if x.dtype.is_floating_point else torch.bfloat16
    gather_indx = _adapt_index(gather_indx, "src_indx")
    scatter_indx = _adapt_index(scatter_indx, "dst_indx")
    scale_preshuffle = bool(extra_kwargs.pop("scale_preshuffle", False))
    scale_load_mode = "swizzle" if scale_preshuffle else "transpose"
    extra_kwargs.pop("scale_load_mode", None)
    w_transpose = bool(extra_kwargs.pop("w_transpose", True))
    extra_kwargs.pop("w_preshuffle", None)
    gate_scal = extra_kwargs.pop("gammas", None)
    gate_scal = extra_kwargs.pop("gate_scal", gate_scal)
    allowed = {
        "num_buffers",
        "scale_block",
        "block_m",
        "block_n",
        "block_k",
        "group_m",
        "xcd_swizzle",
        "schedule",
        "pingpong",
        "num_warps",
        "decode",
        "partial_tdm",
        "n_tiles",
    }
    launch_kwargs = {k: extra_kwargs.pop(k) for k in list(extra_kwargs) if k in allowed}
    launch_kwargs.setdefault("partial_tdm", False)
    combine_launch_kwargs = {
        k: v
        for k, v in launch_kwargs.items()
        if k
        in {
            "block_m",
            "block_n",
            "block_k",
            "num_buffers",
            "num_warps",
            "xcd_swizzle",
            "group_m",
            "decode",
            "partial_tdm",
            "n_tiles",
        }
    }
    unsupported = sorted(extra_kwargs)
    if unsupported:
        raise TypeError(f"unsupported gfx1250 MoE keyword(s): {unsupported}")

    if scatter_indx is not None and gather_indx is None:
        if y_global_scale is not None:
            raise ValueError("y_global_scale is not supported on the combine path")
        if mxfp4_output:
            raise ValueError("mxfp4_output is not supported on the combine path")
        return gluon_mxfp_combine(
            x,
            w,
            w_mx_scale,
            x_scale=x_mx_scale,
            x_format=x_format,
            x_global_scale=x_global_scale,
            bias=bias,
            a_ragged_metadata=a_ragged_metadata,
            scatter_indx=scatter_indx,
            gate_scal=gate_scal,
            n_tokens=n_tokens,
            n_expts_act=n_expts_act,
            out_dtype=out_dtype,
            scale_load_mode=scale_load_mode,
            w_transpose=w_transpose,
            **combine_launch_kwargs,
        )
    if fused_activation is not None:
        if x_format == "e2m1" and x_mx_scale is None:
            raise ValueError("x_mx_scale is required for e2m1/MXFP4 activation input")
        if x_format != "e2m1" and x_mx_scale is not None:
            raise ValueError(
                "x_mx_scale is only supported for e2m1/MXFP4 activation input"
            )
        launch_kwargs.setdefault("block_n", 256)
        launch_kwargs.setdefault("block_k", 256)
        launch_kwargs.setdefault("num_warps", 4)
        launch_kwargs.setdefault("num_buffers", 3)
    precision = PrecisionConfig(
        out_dtype=out_dtype, a_mx_scale=x_mx_scale, b_mx_scale=w_mx_scale
    )
    gather_tensor = _index_tensor(gather_indx, "src_indx")
    decode = bool(launch_kwargs.pop("decode", False))
    partial_tdm = bool(launch_kwargs.pop("partial_tdm", False))
    m = int(x.shape[-2] if gather_tensor is None else gather_tensor.shape[0])
    num_experts = None if a_ragged_metadata is None else a_ragged_metadata.n_slices
    block_m = launch_kwargs.pop("block_m", None)
    if block_m is None:
        block_m = _resolve_block_m(decode, m, num_experts)
    y_mx_scale = None
    if mxfp4_output:
        w_torch = w.storage.data if isinstance(w, Tensor) else w
        reduction_n = (
            1 if fused_activation is None else _activation_config(fused_activation)[-1]
        )
        y_mx_scale = empty_mxfp4_activation_scale(
            m,
            int(w_torch.shape[-1]) // reduction_n,
            x.device,
            _DECODE_EPILOGUE_SCALE_ROW_ALIGN if decode else _SCALE_ROW_ALIGN,
        )
    out, _ = matmul(
        x,
        w,
        bias,
        a_ragged_metadata=a_ragged_metadata,
        gather_indx=gather_tensor,
        scatter_indx=_index_tensor(scatter_indx, "dst_indx"),
        precision_config=precision,
        fused_activation=fused_activation,
        block_m=block_m,
        x_global_scale=x_global_scale,
        y_global_scale=y_global_scale,
        y_mx_scale=y_mx_scale,
        scale_preshuffle=scale_preshuffle,
        w_transpose=w_transpose,
        decode=decode,
        partial_tdm=partial_tdm,
        **launch_kwargs,
    )
    if mxfp4_output:
        return out, y_mx_scale
    return out


__all__ = [
    "PrecisionConfig",
    "gluon_mxfp_combine",
    "gluon_mxfp_precomputed_mxfp4_fused_moe",
    "gluon_mxfp_ragged_matmul",
]
